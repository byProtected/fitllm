"""Model preparation, server command construction, and process launcher."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from .gguf import build_quant_plan, export_nvme_index, inspect_gguf
from .hardware import HardwareProfile, HardwareTier, probe_hardware
from .placement import plan_gguf_runtime
from .sysmon import spawn_monitor_window

ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT_DIR / "bin"


def _bin_name(stem: str) -> str:
    return f"{stem}.exe" if os.name == "nt" else stem


def find_binaries() -> Dict[str, Dict[str, Optional[Path]]]:
    def _pick(*candidates: Path) -> Optional[Path]:
        for c in candidates:
            if c.exists():
                return c
        return None

    def _find_in_pack(pack_dir: Path, *stems: str) -> Optional[Path]:
        for stem in stems:
            exact = pack_dir / _bin_name(stem)
            if exact.exists():
                return exact
            if pack_dir.exists():
                for hit in pack_dir.rglob(_bin_name(stem)):
                    if hit.is_file():
                        return hit
        return None

    b_srv = _bin_name("llama-server")
    b_qnt = _bin_name("llama-quantize")
    b_cli = _bin_name("llama-cli")
    b_bnc = _bin_name("llama-bench")

    return {
        "llama_cuda": {
            "server": _find_in_pack(BIN_DIR / "llama_cuda", "llama-server"),
            "quantize": _find_in_pack(BIN_DIR / "llama_cuda", "llama-quantize"),
        },
        "llama_rocm": {
            "server": _find_in_pack(BIN_DIR / "llama_rocm", "llama-server"),
            "quantize": _find_in_pack(BIN_DIR / "llama_rocm", "llama-quantize"),
        },
        "llama_vulkan": {
            "server": _find_in_pack(BIN_DIR / "llama_vulkan", "llama-server"),
            "quantize": _find_in_pack(BIN_DIR / "llama_vulkan", "llama-quantize"),
            "cli": _find_in_pack(BIN_DIR / "llama_vulkan", "llama-cli"),
            "bench": _find_in_pack(BIN_DIR / "llama_vulkan", "llama-bench"),
        },
        "llama_cpu": {
            "server": _find_in_pack(BIN_DIR / "llama_cpu", "llama-server"),
            "quantize": _find_in_pack(BIN_DIR / "llama_cpu", "llama-quantize"),
        },
        "turboquant": {
            "server": _find_in_pack(BIN_DIR / "turboquant", "llama-server")
            or _pick(ROOT_DIR / "build" / "turboquant" / "bin" / b_srv),
            "quantize": _find_in_pack(BIN_DIR / "turboquant", "llama-quantize")
            or _pick(ROOT_DIR / "build" / "turboquant" / "bin" / b_qnt),
        },
        "ik_llama": {
            "server": _find_in_pack(BIN_DIR / "ik_llama", "llama-server", "server")
            or _pick(ROOT_DIR / "build" / "ik_llama" / "bin" / b_srv, ROOT_DIR / "build" / "ik_llama" / "bin" / _bin_name("server")),
            "quantize": _find_in_pack(BIN_DIR / "ik_llama", "llama-quantize", "quantize")
            or _pick(ROOT_DIR / "build" / "ik_llama" / "bin" / b_qnt, ROOT_DIR / "build" / "ik_llama" / "bin" / _bin_name("quantize")),
            "bench": _find_in_pack(BIN_DIR / "ik_llama", "llama-bench")
            or _pick(ROOT_DIR / "build" / "ik_llama" / "bin" / b_bnc),
            "cli": _find_in_pack(BIN_DIR / "ik_llama", "llama-cli")
            or _pick(ROOT_DIR / "build" / "ik_llama" / "bin" / b_cli),
        },
        "prefetch": {
            "exe": _pick(BIN_DIR / _bin_name("fit_nvme")),
        },
        "rust": {
            "nvme": _pick(BIN_DIR / _bin_name("fit_nvme")),
            "sysmon": _pick(BIN_DIR / _bin_name("fit_sysmon")),
            "grep": _pick(BIN_DIR / _bin_name("fit_grep")),
        },
        "cpp": {
            "probe": _pick(BIN_DIR / _bin_name("fit_probe")),
        },
    }


def prepare_model(
    gguf_path: str | Path,
    target_ctx: int = 8192,
    apply_requant: bool = False,
    target_budget_gb: float = 0.0,
    prefer_turboquant: bool = False,
    imatrix_path: str | Path | None = None,
    allow_extreme_quant: bool = False,
) -> dict:
    hw = probe_hardware(str(Path(gguf_path).parent))
    summary = inspect_gguf(gguf_path)
    bins = find_binaries()

    os_headroom = 4.5 if hw.os_name == "Windows" else 2.0
    usable_ram = max(2.0, hw.ram_total_gb - os_headroom)
    vram_gb = max((g.vram_mb for g in hw.gpus if g.device_type == "discrete"), default=0) / 1024.0
    if target_budget_gb > 0:
        auto_budget = target_budget_gb
    elif summary.is_moe and vram_gb < 16:
        auto_budget = usable_ram * 0.82 + max(0.0, vram_gb - 1.5)
    else:
        auto_budget = (vram_gb - 1.0) if vram_gb >= 6 else (usable_ram * 0.82)

    qplan = build_quant_plan(
        summary,
        auto_budget,
        for_ik_llama=(bins["ik_llama"]["server"] is not None),
        allow_extreme_quant=allow_extreme_quant,
    )
    final_gguf = Path(summary.files[0])

    if apply_requant:
        qbin = bins["ik_llama"]["quantize"] or bins["llama_vulkan"]["quantize"] or bins["turboquant"]["quantize"] or bins["llama_cpu"]["quantize"]
        if not qbin:
            raise FileNotFoundError("llama-quantize not found in bin/")
        rules_file = final_gguf.with_suffix(".fit_tensor_rules.txt")
        rules_file.write_text("\n".join(qplan.tensor_rules) + "\n", encoding="utf-8")
        out_gguf = final_gguf.with_name(f"{final_gguf.stem}.fitopt-{qplan.base_quant}.gguf")
        threads = str(max(2, hw.cpu.physical_cores))

        imatrix = Path(imatrix_path) if imatrix_path else None
        if imatrix is None:
            for cand in (final_gguf.with_suffix(".imatrix"), final_gguf.parent / "imatrix.dat"):
                if cand.exists():
                    imatrix = cand
                    break

        qcmd = [str(qbin), "--allow-requantize", "--tensor-type-file", str(rules_file)]
        if imatrix and imatrix.exists():
            qcmd.extend(["--imatrix", str(imatrix)])
        qcmd.extend([str(final_gguf), str(out_gguf), qplan.base_quant, threads])
        subprocess.run(qcmd, check=True)
        final_gguf = out_gguf
        summary = inspect_gguf(final_gguf)

    placement = plan_gguf_runtime(
        hw,
        summary,
        target_ctx=target_ctx,
        prefer_turboquant=prefer_turboquant,
        has_turboquant_bin=bins["turboquant"]["server"] is not None,
        has_ik_llama_bin=bins["ik_llama"]["server"] is not None,
        has_cuda_bin=bins["llama_cuda"]["server"] is not None,
        has_rocm_bin=bins["llama_rocm"]["server"] is not None,
        has_cpu_bin=bins["llama_cpu"]["server"] is not None,
    )

    idx_file = final_gguf.with_suffix(".fitidx.json")
    nvme_bin = bins.get("rust", {}).get("nvme")
    if nvme_bin:
        subprocess.run([str(nvme_bin), "index", str(final_gguf), str(idx_file)], check=True, stdout=subprocess.DEVNULL)
    else:
        export_nvme_index(summary, idx_file)

    src_stat = Path(summary.files[0]).stat()
    plan_payload = {
        "model_path": str(final_gguf),
        "source_path": str(Path(summary.files[0])),
        "source_size": src_stat.st_size,
        "source_mtime_ns": src_stat.st_mtime_ns,
        "prefer_turboquant": prefer_turboquant,
        "index_path": str(idx_file),
        "shards": summary.files,
        "architecture": summary.architecture,
        "model_name": summary.model_name,
        "is_moe": summary.is_moe,
        "dominant_type": summary.dominant_type,
        "total_gb": summary.total_gb,
        "hardware_tier": hw.tier.value,
        "engine_kind": placement.engine_kind,
        "device_flags": placement.device_flags,
        "override_tensors": placement.override_tensors,
        "moe_cache_mib": placement.moe_cache_mib,
        "moe_cache_cpu_share": placement.moe_cache_cpu_share,
        "load_mode": placement.load_mode,
        "lazy_mode": placement.lazy_mode,
        "decode_threads": placement.decode_threads,
        "batch_threads": placement.batch_threads,
        "poll_level": placement.poll_level,
        "poll_batch": placement.poll_batch,
        "prio_level": placement.prio_level,
        "decode_cpu_mask": placement.decode_cpu_mask,
        "batch_cpu_mask": placement.batch_cpu_mask,
        "batch_size": placement.batch_size,
        "ubatch_size": placement.ubatch_size,
        "runtime_repack": placement.runtime_repack,
        "kv_cache": {
            "k": placement.kv_config.cache_type_k,
            "v": placement.kv_config.cache_type_v,
            "ctx": placement.kv_config.context_size,
            "est_gb": placement.kv_config.estimated_kv_gb,
        },
        "speculative_flags": placement.speculative_flags,
        "env_vars": placement.env_vars,
        "vram_used_gb": placement.vram_used_gb,
        "ram_used_gb": placement.ram_used_gb,
        "nvme_spill_gb": placement.nvme_spill_gb,
        "notes": placement.notes,
        "quant_plan": {
            "base_quant": qplan.base_quant,
            "predicted_total_gb": qplan.predicted_total_gb,
            "can_requantize_cleanly": qplan.can_requantize_cleanly,
            "note": qplan.note,
        },
    }
    plan_file = final_gguf.with_suffix(".fitplan.json")
    plan_file.write_text(json.dumps(plan_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan_payload


def load_or_prepare_plan(
    gguf_path: str | Path,
    target_ctx: int = 8192,
    prefer_turboquant: bool = False,
) -> dict:
    p = Path(gguf_path)
    plan_file = p.with_suffix(".fitplan.json")
    if plan_file.exists():
        try:
            plan = json.loads(plan_file.read_text(encoding="utf-8"))
            bins = find_binaries()
            kind = plan.get("engine_kind", "")
            st = p.stat() if p.exists() else None
            stale = (
                plan.get("kv_cache", {}).get("ctx") != target_ctx
                or bool(plan.get("prefer_turboquant", False)) != bool(prefer_turboquant)
                or not Path(plan.get("model_path", "")).exists()
                or (st is not None and plan.get("source_size") not in (None, st.st_size))
                or (st is not None and plan.get("source_mtime_ns") not in (None, st.st_mtime_ns))
                or (kind == "llama_vulkan" and bins["llama_cuda"]["server"] is not None)
                or (prefer_turboquant and kind != "turboquant" and bins["turboquant"]["server"] is not None)
            )
            if not stale:
                return plan
        except Exception:
            pass
    return prepare_model(p, target_ctx=target_ctx, prefer_turboquant=prefer_turboquant)


def build_server_command(
    plan: dict,
    host: str = "127.0.0.1",
    port: int = 8080,
    hw: Optional[HardwareProfile] = None,
    reasoning_budget: int = -1,
) -> tuple[List[str], Dict[str, str]]:
    bins = find_binaries()
    kind = plan["engine_kind"]
    server_exe = (
        bins.get(kind, {}).get("server")
        or bins["llama_vulkan"]["server"]
        or bins["llama_cpu"]["server"]
        or bins["turboquant"]["server"]
        or bins["ik_llama"]["server"]
    )
    if not server_exe:
        raise FileNotFoundError(
            f"No server binary found under {BIN_DIR}. Run 'python -m fitllm.cli setup' first."
        )

    if plan.get("decode_threads") and plan.get("batch_threads"):
        threads = int(plan["decode_threads"])
        batch_threads = int(plan["batch_threads"])
    else:
        hw = hw or probe_hardware(str(Path(plan["model_path"]).parent))
        threads = hw.cpu.optimal_decode_threads or (
            min(6, max(2, hw.cpu.physical_cores))
            if hw.tier in (HardwareTier.IGPU_UMA, HardwareTier.CPU_RAM_ONLY)
            else min(8, max(2, hw.cpu.physical_cores))
        )
        batch_threads = max(threads, hw.cpu.physical_cores)
    cmd: List[str] = [
        str(server_exe),
        "-m",
        plan["model_path"],
        "--host",
        host,
        "--port",
        str(port),
        "-t",
        str(threads),
        "-tb",
        str(batch_threads),
        "-c",
        str(plan["kv_cache"]["ctx"]),
        "-fa",
        "on",
        "-ctk",
        plan["kv_cache"]["k"],
        "-ctv",
        plan["kv_cache"]["v"],
    ]
    cmd.extend(plan["device_flags"])

    if plan.get("override_tensors"):
        cmd.extend(["-ot", ",".join(plan["override_tensors"])])

    is_upstream_llama = kind in ("llama_vulkan", "llama_cuda", "llama_rocm", "llama_cpu")
    is_llama_family = is_upstream_llama or kind == "turboquant"
    if is_llama_family:
        if plan.get("decode_cpu_mask"):
            cmd.extend(["-C", str(plan["decode_cpu_mask"]), "--cpu-strict", "1"])
        if plan.get("batch_cpu_mask"):
            cmd.extend(["-Cb", str(plan["batch_cpu_mask"])])
        if int(plan.get("poll_level", -1)) >= 0:
            cmd.extend(["--poll", str(plan["poll_level"])])
        if int(plan.get("poll_batch", -1)) >= 0:
            cmd.extend(["--poll-batch", str(plan["poll_batch"])])
        if int(plan.get("prio_level", 0)) != 0:
            cmd.extend(["--prio", str(plan["prio_level"])])

    if is_upstream_llama:
        cmd.append("-kvu")
        load_mode = plan.get("load_mode", "auto")
        if load_mode and load_mode != "auto":
            cmd.extend(["-lm", str(load_mode)])
        lazy_mode = plan.get("lazy_mode", "auto")
        if lazy_mode and lazy_mode != "auto":
            cmd.extend(["-lzm", str(lazy_mode)])

    if plan.get("moe_cache_mib", 0) > 0 and kind in ("ik_llama", "llama_vulkan", "llama_cuda", "llama_rocm"):
        cmd.extend(["--moe-cache-mib", str(plan["moe_cache_mib"])])
        if float(plan.get("moe_cache_cpu_share", 0.0)) > 0.0:
            cmd.extend(["--moe-cache-cpu-share", str(plan["moe_cache_cpu_share"])])
    if kind == "ik_llama":
        if plan.get("is_moe"):
            cmd.extend(["--prefetch-experts", "--prefetch-experts-threads", str(max(2, min(6, threads)))])
        if plan.get("runtime_repack"):
            cmd.append("-rtr")
    if reasoning_budget >= 0 and is_llama_family:
        cmd.extend(["--reasoning-budget", str(reasoning_budget)])

    b_sz = int(plan.get("batch_size") or (512 if plan.get("nvme_spill_gb", 0.0) > 0 else 2048))
    ub_sz = int(plan.get("ubatch_size") or (256 if plan.get("nvme_spill_gb", 0.0) > 0 else 512))
    cmd.extend(["-b", str(b_sz), "-ub", str(ub_sz)])

    cmd.extend(plan.get("speculative_flags", []))

    env = os.environ.copy()
    for k, v in plan.get("env_vars", {}).items():
        env[k] = v
    return cmd, env


def start_prefetch_worker(plan: dict, server_pid: int, bins: dict | None = None) -> Optional[subprocess.Popen]:
    bins = bins or find_binaries()
    exe = bins.get("prefetch", {}).get("exe")
    if not exe:
        return None
    spill = float(plan.get("nvme_spill_gb", 0.0))
    ram_used = float(plan.get("ram_used_gb", 0.0))
    if spill <= 0.0 and ram_used <= 0.0:
        return None

    idx_path = plan.get("index_path", "")
    if idx_path and Path(idx_path).exists():
        pf_args = ["--index", idx_path]
    else:
        pf_args = ["--chunk-mb", "64", *plan["shards"]]

    if spill > 0.0:
        pf_cmd = [str(exe), "--threads", "4", "--interval-ms", "750", "--parent-pid", str(server_pid), *pf_args]
    else:
        pf_cmd = [str(exe), "--once", "--threads", "4", *pf_args]
    return subprocess.Popen(pf_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def launch_model(
    gguf_path: str | Path,
    port: int = 8080,
    target_ctx: int = 8192,
    prefer_turboquant: bool = False,
    smoke_prompt: str = "",
    open_monitor: bool = True,
    reasoning_budget: int = -1,
) -> int:
    p = Path(gguf_path)
    plan = load_or_prepare_plan(p, target_ctx=target_ctx, prefer_turboquant=prefer_turboquant)

    cmd, env = build_server_command(plan, port=port, reasoning_budget=reasoning_budget)
    bins = find_binaries()

    print(f"[fitllm] Engine  : {cmd[0]}")
    print(f"[fitllm] Model   : {plan['model_name']} ({plan['dominant_type']}, {plan['total_gb']} GB)")
    print(f"[fitllm] Memory  : VRAM ~{plan['vram_used_gb']} GB | RAM ~{plan['ram_used_gb']} GB | NVMe spill ~{plan['nvme_spill_gb']} GB")
    print(f"[fitllm] KV Cache: K={plan['kv_cache']['k']} V={plan['kv_cache']['v']} ctx={plan['kv_cache']['ctx']} (~{plan['kv_cache']['est_gb']} GB)")
    for n in plan.get("notes", []):
        print(f"[fitllm] Note    : {n}")

    prefetch_proc = None
    server_proc = subprocess.Popen(cmd, env=env)
    try:
        watched_pids = [server_proc.pid]
        prefetch_proc = start_prefetch_worker(plan, server_proc.pid, bins=bins)
        if prefetch_proc is not None and plan.get("nvme_spill_gb", 0.0) > 0:
            watched_pids.append(prefetch_proc.pid)

        if open_monitor and not smoke_prompt:
            spawn_monitor_window(watched_pids, plan["model_name"], port=port)

        if smoke_prompt:
            url_health = f"http://127.0.0.1:{port}/health"
            ready = False
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(600):
                if server_proc.poll() is not None:
                    break
                try:
                    with opener.open(url_health, timeout=1.0) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                print("[fitllm] Server exited before becoming ready.")
                return server_proc.returncode or 1

            payload = json.dumps({
                "model": plan["model_name"],
                "messages": [{"role": "user", "content": smoke_prompt}],
                "max_tokens": 64,
                "temperature": 0.2,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with opener.open(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            usage = data.get("usage", {})
            comp_toks = usage.get("completion_tokens", 0)
            timings = data.get("timings", {})
            tps = timings.get("predicted_per_second") or round(comp_toks / max(0.01, dt), 2)
            text = data["choices"][0]["message"]["content"]
            print(f"[fitllm] Reply ({comp_toks} toks in {dt:.2f}s, {tps} tok/s): {text}")
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=5)
            return 0

        print(f"[fitllm] OpenAI API live at http://127.0.0.1:{port}/v1 (Ctrl+C to stop)")
        return server_proc.wait()
    except KeyboardInterrupt:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait(timeout=5)
        return 0
    finally:
        if prefetch_proc and prefetch_proc.poll() is None:
            prefetch_proc.terminate()
