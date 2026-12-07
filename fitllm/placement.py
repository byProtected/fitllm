"""VRAM / UMA / RAM placement and KV cache planner for GGUF models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from .gguf import GgufSummary
from .hardware import HardwareProfile, HardwareTier


@dataclass
class KvConfig:
    cache_type_k: str
    cache_type_v: str
    context_size: int
    estimated_kv_gb: float
    prefer_turboquant_binary: bool


@dataclass
class SplitPlacement:
    engine_kind: str  # llama_cuda | llama_rocm | llama_vulkan | llama_cpu | turboquant | ik_llama
    device_flags: List[str]
    override_tensors: List[str]
    moe_cache_mib: int
    vram_used_gb: float
    ram_used_gb: float
    nvme_spill_gb: float
    kv_config: KvConfig
    speculative_flags: List[str]
    env_vars: Dict[str, str]
    notes: List[str]
    moe_cache_cpu_share: float = 0.0
    load_mode: str = "auto"
    lazy_mode: str = "auto"
    decode_threads: int = 0
    batch_threads: int = 0
    poll_level: int = -1
    poll_batch: int = -1
    prio_level: int = 0
    decode_cpu_mask: str = ""
    batch_cpu_mask: str = ""
    batch_size: int = 2048
    ubatch_size: int = 512
    runtime_repack: bool = False


_KV_BYTES_PER_ELEM: Dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q5_0": 0.6875,
    "q4_0": 0.5625,
    "turbo4": 0.52,
    "turbo3": 0.40,
    "turbo2": 0.28,
}


def estimate_kv_bytes(summary: GgufSummary, ctx: int, kv_type_k: str, kv_type_v: str) -> float:
    layers = max(1, summary.block_count)
    if summary.kv_lora_rank > 0:
        latent_elems = layers * (summary.kv_lora_rank + 64) * ctx
        total_b = latent_elems * _KV_BYTES_PER_ELEM.get(kv_type_k, 1.0)
        return round(total_b / (1024 ** 3), 2)

    fallback_dim = (summary.embedding_length // summary.head_count) if summary.head_count > 0 and summary.embedding_length > 0 else 128
    key_dim = summary.key_length if summary.key_length > 0 else fallback_dim
    val_dim = summary.value_length if summary.value_length > 0 else key_dim
    kv_heads = max(1, summary.head_count_kv)
    base = layers * kv_heads * ctx
    total_b = base * (
        key_dim * _KV_BYTES_PER_ELEM.get(kv_type_k, 1.0)
        + val_dim * _KV_BYTES_PER_ELEM.get(kv_type_v, 1.0)
    )
    return round(total_b / (1024 ** 3), 2)


def _compress_layer_indices(indices: List[int]) -> str:
    return "|".join(str(i) for i in sorted(indices)) if indices else ""


def _vram_compute_overhead_gb(summary: GgufSummary, ctx: int) -> float:
    return round(max(0.80, 0.65 + (ctx / 32768.0) * 0.35 + (summary.embedding_length / 8192.0) * 0.25), 2)


def plan_gguf_runtime(
    hw: HardwareProfile,
    summary: GgufSummary,
    target_ctx: int = 8192,
    prefer_turboquant: bool = False,
    has_turboquant_bin: bool = False,
    has_ik_llama_bin: bool = False,
    has_cuda_bin: bool = False,
    has_rocm_bin: bool = False,
    has_cpu_bin: bool = False,
) -> SplitPlacement:
    os_headroom = 4.5 if hw.os_name == "Windows" else 2.0
    usable_ram_gb = max(2.0, hw.ram_total_gb - os_headroom)
    has_cuda = any("cuda" in g.api_backends for g in hw.gpus)
    has_rocm = any("rocm" in g.api_backends for g in hw.gpus)
    has_vulkan = any("vulkan" in g.api_backends for g in hw.gpus)
    has_metal = any("metal" in g.api_backends for g in hw.gpus)

    discrete_vram_gb = max((g.vram_mb for g in hw.gpus if g.device_type == "discrete"), default=0) / 1024.0
    uma_vram_gb = max((g.vram_mb for g in hw.gpus if g.device_type == "integrated" and g.uma), default=0) / 1024.0

    notes: List[str] = []
    env_vars: Dict[str, str] = {}
    device_flags: List[str] = []
    override_tensors: List[str] = []
    moe_cache_mib = 0
    moe_cache_cpu_share = 0.0

    ctx = min(target_ctx, summary.context_length or target_ctx)
    is_kt_quant = "_KT" in summary.dominant_type or "_KS" in summary.dominant_type
    supports_tq = summary.architecture != "qwen4exp"

    vram_overhead = _vram_compute_overhead_gb(summary, ctx)
    free_discrete = max(0.5, discrete_vram_gb - vram_overhead) if discrete_vram_gb > 0 else 0.0
    kv_q4_est = estimate_kv_bytes(summary, ctx, "q4_0", "q4_0")
    kv_t3_est = estimate_kv_bytes(summary, ctx, "turbo3", "turbo3")
    tq_fits_vram_better = (
        has_turboquant_bin
        and supports_tq
        and discrete_vram_gb > 0
        and (summary.total_gb + kv_q4_est > free_discrete)
        and (summary.total_gb + kv_t3_est <= free_discrete)
    )

    if is_kt_quant and has_ik_llama_bin:
        engine_kind = "ik_llama"
    elif hw.tier == HardwareTier.CPU_RAM_ONLY:
        if has_ik_llama_bin and not prefer_turboquant:
            engine_kind = "ik_llama"
        elif has_turboquant_bin and supports_tq and (prefer_turboquant or not has_cpu_bin):
            engine_kind = "turboquant"
        elif has_cpu_bin:
            engine_kind = "llama_cpu"
        elif has_ik_llama_bin:
            engine_kind = "ik_llama"
        elif has_turboquant_bin and supports_tq:
            engine_kind = "turboquant"
        else:
            engine_kind = "llama_vulkan"
    elif (prefer_turboquant or tq_fits_vram_better) and has_turboquant_bin and supports_tq:
        engine_kind = "turboquant"
    elif has_cuda and has_cuda_bin:
        engine_kind = "llama_cuda"
    elif has_rocm and has_rocm_bin:
        engine_kind = "llama_rocm"
    elif has_vulkan or has_cuda:
        engine_kind = "llama_vulkan"
    elif has_ik_llama_bin:
        engine_kind = "ik_llama"
    elif has_turboquant_bin and supports_tq:
        engine_kind = "turboquant"
    elif has_cpu_bin:
        engine_kind = "llama_cpu"
    else:
        engine_kind = "llama_vulkan"

    if engine_kind == "turboquant":
        if hw.tier in (HardwareTier.DGPU_HIGH_VRAM, HardwareTier.DGPU_LOW_VRAM):
            kv_t44 = estimate_kv_bytes(summary, ctx, "turbo4", "turbo4")
            kv_t43 = estimate_kv_bytes(summary, ctx, "turbo4", "turbo3")
            if summary.total_gb + kv_t44 <= free_discrete:
                kv_k, kv_v = "turbo4", "turbo4"
            elif summary.total_gb + kv_t43 <= free_discrete:
                kv_k, kv_v = "turbo4", "turbo3"
            else:
                kv_k, kv_v = "turbo3", "turbo3"
        elif hw.tier == HardwareTier.CPU_RAM_ONLY:
            kv_k, kv_v = ("turbo3", "turbo3") if summary.total_gb <= usable_ram_gb * 0.7 else ("turbo2", "turbo2")
        else:
            kv_k, kv_v = ("turbo4", "turbo3") if summary.total_gb <= usable_ram_gb * 0.55 else ("turbo3", "turbo3")
    else:
        budget_for_kv = discrete_vram_gb if discrete_vram_gb > 0 else usable_ram_gb
        kv_q8 = estimate_kv_bytes(summary, ctx, "q8_0", "q8_0")
        kv_q8_5 = estimate_kv_bytes(summary, ctx, "q8_0", "q5_0")
        if summary.total_gb + kv_q8 <= budget_for_kv * 0.90:
            kv_k, kv_v = "q8_0", "q8_0"
        elif summary.total_gb + kv_q8_5 <= budget_for_kv * 0.93:
            kv_k, kv_v = "q8_0", "q5_0"
        else:
            kv_k, kv_v = "q4_0", "q4_0"

    kv_gb = estimate_kv_bytes(summary, ctx, kv_k, kv_v)
    kv_cfg = KvConfig(
        cache_type_k=kv_k,
        cache_type_v=kv_v,
        context_size=ctx,
        estimated_kv_gb=kv_gb,
        prefer_turboquant_binary=(engine_kind == "turboquant"),
    )

    critical_gb = round((summary.critical_bytes + summary.shared_exp_bytes) / (1024 ** 3), 2)
    engram_gb = round(summary.engram_bytes / (1024 ** 3), 2)
    total_with_kv = round(summary.total_gb + kv_gb, 2)

    vram_used = 0.0
    ram_used = 0.0
    nvme_spill = 0.0

    gpu_capable_engine = engine_kind in ("llama_cuda", "llama_rocm", "llama_vulkan", "turboquant", "ik_llama")
    if hw.tier in (HardwareTier.DGPU_HIGH_VRAM, HardwareTier.DGPU_LOW_VRAM) and gpu_capable_engine:
        free_vram = free_discrete
        if total_with_kv <= free_vram:
            device_flags.extend(["-ngl", "999"])
            vram_used = total_with_kv
            notes.append(f"Full VRAM placement ({vram_used} GB <= {round(free_vram, 1)} GB free VRAM)")
        elif critical_gb + kv_gb <= free_vram and (summary.is_moe or engram_gb > 0):
            if engram_gb > 0:
                override_tensors.append(r".*(per_layer_token_embd|ple_key|ple_value|engram|ngram_embd).*\.weight=CPU")
                notes.append(f"Offloaded {engram_gb} GB lookup table to CPU/mmap")
            device_flags.extend(["-ngl", "999"])
            rem_vram_b = int((free_vram - critical_gb - kv_gb) * (1024 ** 3))
            per_layer_exps: Dict[int, int] = {}
            for t in summary.tensors:
                if t.role == "routed_exp" and t.layer_idx is not None:
                    per_layer_exps[t.layer_idx] = per_layer_exps.get(t.layer_idx, 0) + t.size_bytes
            cpu_layers: List[int] = []
            gpu_layers_b = 0
            for l in sorted(per_layer_exps.keys()):
                sz = per_layer_exps[l]
                if gpu_layers_b + sz <= rem_vram_b:
                    gpu_layers_b += sz
                else:
                    cpu_layers.append(l)
            if cpu_layers:
                if len(cpu_layers) == len(per_layer_exps):
                    override_tensors.append(r".*\.ffn_.*_exps\.weight=CPU")
                else:
                    pat = _compress_layer_indices(cpu_layers)
                    override_tensors.append(rf"blk\.({pat})\.ffn_.*_exps\.weight=CPU")
                leftover_mb = int(max(0, (rem_vram_b - gpu_layers_b)) / (1024 * 1024))
                if leftover_mb >= 256 and engine_kind in ("llama_cuda", "llama_rocm", "llama_vulkan", "ik_llama"):
                    moe_cache_mib = min(4096, leftover_mb)
                    moe_cache_cpu_share = 0.35
            vram_used = round(critical_gb + kv_gb + gpu_layers_b / (1024 ** 3), 2)
            ram_used = round(min(usable_ram_gb, total_with_kv - vram_used), 2)
            nvme_spill = max(0.0, round(total_with_kv - vram_used - usable_ram_gb, 2))
            notes.append(
                f"Hybrid VRAM+CPU MoE split: attention/shared/KV + {len(per_layer_exps) - len(cpu_layers)}/{len(per_layer_exps)} "
                f"expert layers in VRAM ({vram_used} GB), {len(cpu_layers)} layers on CPU"
            )
        elif summary.is_moe:
            if engram_gb > 0:
                override_tensors.append(r".*(per_layer_token_embd|ple_key|ple_value|engram|ngram_embd).*\.weight=CPU")
            override_tensors.append(r".*\.ffn_.*_exps\.weight=CPU")
            attn_ratio = min(0.95, free_vram / max(0.1, critical_gb + kv_gb))
            ngl = max(1, int((summary.block_count or 32) * attn_ratio))
            device_flags.extend(["-ngl", str(ngl)])
            vram_used = round(free_vram, 2)
            ram_used = round(min(usable_ram_gb, total_with_kv - vram_used), 2)
            nvme_spill = max(0.0, round(total_with_kv - vram_used - usable_ram_gb, 2))
            notes.append(f"Attention-only GPU split: -ngl {ngl}/{summary.block_count}, all routed experts on CPU")
        else:
            ratio = min(0.95, free_vram / max(0.1, total_with_kv))
            ngl = max(1, int((summary.block_count or 32) * ratio))
            device_flags.extend(["-ngl", str(ngl)])
            vram_used = round(free_vram, 2)
            ram_used = round(min(usable_ram_gb, total_with_kv - vram_used), 2)
            nvme_spill = max(0.0, round(total_with_kv - vram_used - usable_ram_gb, 2))
            notes.append(f"Partial GPU offload: -ngl {ngl}/{summary.block_count} in VRAM")

    elif hw.tier == HardwareTier.IGPU_UMA and has_metal and engine_kind in ("llama_vulkan", "turboquant"):
        if total_with_kv <= uma_vram_gb:
            device_flags.extend(["-ngl", "999"])
            vram_used = total_with_kv
            notes.append(f"Metal unified memory offload (~{vram_used} GB)")
        elif total_with_kv <= usable_ram_gb:
            ratio = min(0.95, uma_vram_gb / max(0.1, total_with_kv))
            ngl = max(1, int((summary.block_count or 32) * ratio))
            device_flags.extend(["-ngl", str(ngl)])
            vram_used = round(uma_vram_gb, 2)
            ram_used = round(max(0.0, total_with_kv - vram_used), 2)
            notes.append(f"Metal partial offload: -ngl {ngl}/{summary.block_count}")
        else:
            device_flags.extend(["-ngl", "0"])
            ram_used = round(min(usable_ram_gb, total_with_kv), 2)
            nvme_spill = max(0.0, round(total_with_kv - usable_ram_gb, 2))

    elif hw.tier == HardwareTier.IGPU_UMA and engine_kind in ("llama_vulkan", "turboquant"):
        active_gpu_gb = max(0.5, total_with_kv - engram_gb)
        safe_uma_cap = min(6.0, uma_vram_gb * 0.5)
        if active_gpu_gb <= safe_uma_cap:
            if engram_gb > 0:
                override_tensors.append(r".*(per_layer_token_embd|ple_key|ple_value|engram|ngram_embd).*\.weight=CPU")
                notes.append(f"Offloaded {engram_gb} GB lookup table to CPU/mmap")
            env_vars["GGML_VK_VISIBLE_DEVICES"] = "0"
            device_flags.extend(["--device", "Vulkan0", "-ngl", "999"])
            vram_used = round(active_gpu_gb, 2)
            ram_used = round(min(usable_ram_gb, total_with_kv), 2)
            notes.append(f"iGPU UMA offload (~{vram_used} GB on Vulkan0)")
        else:
            env_vars["GGML_VK_VISIBLE_DEVICES"] = "none"
            device_flags.extend(["-ngl", "0"])
            vram_used = 0.0
            ram_used = round(min(usable_ram_gb, total_with_kv), 2)
            notes.append(f"CPU UMA path (-ngl 0): active footprint {round(active_gpu_gb, 1)} GB exceeds safe iGPU share")
        nvme_spill = max(0.0, round(total_with_kv - usable_ram_gb, 2))

    else:
        device_flags.extend(["-ngl", "0"])
        if engine_kind == "ik_llama" and summary.is_moe and hw.gpus:
            moe_cache_mib = min(4096, max(512, int(max(g.vram_mb for g in hw.gpus) * 0.3)))
            moe_cache_cpu_share = 0.35
        ram_used = round(min(usable_ram_gb, total_with_kv), 2)
        nvme_spill = max(0.0, round(total_with_kv - usable_ram_gb, 2))
        notes.append(f"CPU SIMD path ({engine_kind}), {hw.cpu.physical_cores} physical cores")

    if nvme_spill > 0:
        notes.append(f"Exceeds physical memory by ~{nvme_spill} GB; mmap + fit_nvme adaptive prefetch active")

    if hw.cpu.optimal_decode_threads > 0:
        decode_threads = hw.cpu.optimal_decode_threads
    elif hw.tier in (HardwareTier.IGPU_UMA, HardwareTier.CPU_RAM_ONLY):
        decode_threads = min(6, max(2, hw.cpu.physical_cores))
    else:
        decode_threads = min(8, max(2, hw.cpu.physical_cores))
    batch_threads = max(decode_threads, hw.cpu.physical_cores)

    pure_cpu_path = device_flags == ["-ngl", "0"]
    is_cpu_execution = pure_cpu_path or bool(override_tensors)
    poll_level = 100 if pure_cpu_path else (60 if is_cpu_execution else -1)
    poll_batch = 1 if is_cpu_execution else -1
    prio_level = 2 if is_cpu_execution else 0
    runtime_repack = (engine_kind == "ik_llama" and pure_cpu_path and not override_tensors)
    decode_cpu_mask = hw.cpu.decode_cpu_mask if is_cpu_execution else ""
    batch_cpu_mask = hw.cpu.batch_cpu_mask if is_cpu_execution else ""

    if nvme_spill > 0:
        batch_size, ubatch_size = 512, 256
    elif is_cpu_execution or hw.tier == HardwareTier.IGPU_UMA:
        batch_size, ubatch_size = 1024, 512
    else:
        batch_size, ubatch_size = 2048, 1024

    if nvme_spill > 0:
        load_mode = "mmap"
    elif is_cpu_execution and ram_used > 0 and (ram_used + kv_gb) <= usable_ram_gb * 0.75:
        load_mode = "mmap+mlock"
    else:
        load_mode = "auto"

    lazy_mode = "on" if (engram_gb > 0 and (nvme_spill > 0 or total_with_kv > usable_ram_gb * 0.85)) else "auto"

    spec_flags: List[str] = []
    if engine_kind in ("llama_cuda", "llama_rocm", "llama_vulkan", "llama_cpu", "turboquant"):
        mtp_candidates = sorted(Path(summary.files[0]).parent.glob("mtp-*.gguf")) if summary.files else []
        mtp_gb = (mtp_candidates[0].stat().st_size / (1024 ** 3)) if mtp_candidates and mtp_candidates[0].exists() else 0.0
        fits_vram_with_mtp = discrete_vram_gb >= (total_with_kv + mtp_gb + vram_overhead)
        fits_ram_with_mtp = (total_with_kv + mtp_gb) <= (usable_ram_gb * 0.88)
        if mtp_candidates and (fits_vram_with_mtp or fits_ram_with_mtp):
            draft_ngl = "0" if pure_cpu_path else "99"
            draft_threads = str(decode_threads)
            spec_flags = [
                "--spec-type", "draft-mtp",
                "-md", str(mtp_candidates[0]),
                "--spec-draft-ngl", draft_ngl,
                "-td", draft_threads,
                "-ctkd", "q8_0",
                "-ctvd", "q8_0",
            ]
            notes.append(f"Enabled draft-mtp ({mtp_candidates[0].name}, ngl={draft_ngl})")
        else:
            spec_flags = [
                "--spec-type", "ngram-simple",
                "--spec-ngram-simple-size-n", "12",
                "--spec-ngram-simple-size-m", "48",
                "--spec-ngram-simple-min-hits", "2",
            ]
            if mtp_candidates:
                notes.append(f"Skipped {round(mtp_gb, 2)} GB MTP draft under tight memory; using ngram-simple")

    return SplitPlacement(
        engine_kind=engine_kind,
        device_flags=device_flags,
        override_tensors=override_tensors,
        moe_cache_mib=moe_cache_mib,
        vram_used_gb=vram_used,
        ram_used_gb=ram_used,
        nvme_spill_gb=nvme_spill,
        kv_config=kv_cfg,
        speculative_flags=spec_flags,
        env_vars=env_vars,
        notes=notes,
        moe_cache_cpu_share=moe_cache_cpu_share,
        load_mode=load_mode,
        lazy_mode=lazy_mode,
        decode_threads=decode_threads,
        batch_threads=batch_threads,
        poll_level=poll_level,
        poll_batch=poll_batch,
        prio_level=prio_level,
        decode_cpu_mask=decode_cpu_mask,
        batch_cpu_mask=batch_cpu_mask,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        runtime_repack=runtime_repack,
    )
