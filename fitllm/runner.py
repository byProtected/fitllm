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
        "turboquant": {
            "server": _pick(BIN_DIR / "turboquant" / b_srv, ROOT_DIR / "build" / "turboquant" / "bin" / b_srv),
            "quantize": _pick(BIN_DIR / "turboquant" / b_qnt, ROOT_DIR / "build" / "turboquant" / "bin" / b_qnt),
        },
        "ik_llama": {
            "server": _pick(
                BIN_DIR / "ik_llama" / b_srv,
                BIN_DIR / "ik_llama" / _bin_name("server"),
                ROOT_DIR / "build" / "ik_llama" / "bin" / b_srv,
                ROOT_DIR / "build" / "ik_llama" / "bin" / _bin_name("server"),
            ),
            "quantize": _pick(
                BIN_DIR / "ik_llama" / b_qnt,
                BIN_DIR / "ik_llama" / _bin_name("quantize"),
                ROOT_DIR / "build" / "ik_llama" / "bin" / b_qnt,
                ROOT_DIR / "build" / "ik_llama" / "bin" / _bin_name("quantize"),
            ),
            "bench": _pick(BIN_DIR / "ik_llama" / b_bnc, ROOT_DIR / "build" / "ik_llama" / "bin" / b_bnc),
            "cli": _pick(BIN_DIR / "ik_llama" / b_cli, ROOT_DIR / "build" / "ik_llama" / "bin" / b_cli),
        },
        "prefetch": {
            "exe": _pick(BIN_DIR / _bin_name("fit_nvme")),
        },
        "rust": {
            "nvme": _pick(BIN_DIR / _bin_name("fit_nvme")),
            "sysmon": _pick(BIN_DIR / _bin_name("fit_sysmon")),
            "grep": _pick(BIN_DIR / _bin_name("fit_grep")),
        },
    }


def prepare_model(
    gguf_path: str | Path,
    target_ctx: int = 8192,
    apply_requant: bool = False,
    target_budget_gb: float = 0.0,
    prefer_turboquant: bool = False,
) -> dict:
    hw = probe_hardware(str(Path(gguf_path).parent))
    summary = inspect_gguf(gguf_path)
    bins = find_binaries()

    os_headroom = 4.5 if hw.os_name == "Windows" else 2.0
    usable_ram = max(2.0, hw.ram_total_gb - os_headroom)
    vram_gb = max((g.vram_mb for g in hw.gpus if g.device_type == "discrete"), default=0) / 1024.0
    auto_budget = target_budget_gb or (vram_gb - 1.0 if vram_gb >= 6 else usable_ram * 0.82)

    qplan = build_quant_plan(summary, auto_budget)
    final_gguf = Path(summary.files[0])

    if apply_requant:
        qbin = bins["llama_vulkan"]["quantize"] or bins["turboquant"]["quantize"]
        if not qbin:
            raise FileNotFoundError("llama-quantize not found in bin/")
        rules_file = final_gguf.with_suffix(".fit_tensor_rules.txt")
        rules_file.write_text("\n".join(qplan.tensor_rules) + "\n", encoding="utf-8")
        out_gguf = final_gguf.with_name(f"{final_gguf.stem}.fitopt-{qplan.base_quant}.gguf")
        threads = str(max(2, hw.cpu.physical_cores))
        subprocess.run(
            [
                str(qbin),
                "--allow-requantize",
                "--tensor-type-file",
                str(rules_file),
                str(final_gguf),
                str(out_gguf),
                qplan.base_quant,
                threads,
            ],
            check=True,
        )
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
    )

    idx_file = final_gguf.with_suffix(".fitidx.json")
    nvme_bin = bins.get("rust", {}).get("nvme")
    if nvme_bin:
        subprocess.run([str(nvme_bin), "index", str(final_gguf), str(idx_file)], check=True, stdout=subprocess.DEVNULL)
    else:
        export_nvme_index(summary, idx_file)

    plan_payload = {
        "model_path": str(final_gguf),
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


def build_server_command(
    plan: dict,
    host: str = "127.0.0.1",
    port: int = 8080,
    hw: Optional[HardwareProfile] = None,
    reasoning_budget: int = -1,
) -> tuple[List[str], Dict[str, str]]:
    hw = hw or probe_hardware(str(Path(plan["model_path"]).parent))
    bins = find_binaries()
    kind = plan["engine_kind"]
    server_exe = (
        bins.get(kind, {}).get("server")
        or bins["llama_vulkan"]["server"]
        or bins["turboquant"]["server"]
        or bins["ik_llama"]["server"]
    )
    if not server_exe:
        raise FileNotFoundError(
            f"No server binary found under {BIN_DIR}. Run 'python -m fitllm.cli setup' first."
        )

    threads = (
        min(6, max(2, hw.cpu.physical_cores))
        if hw.tier in (HardwareTier.IGPU_UMA, HardwareTier.CPU_RAM_ONLY)
        else min(8, max(2, hw.cpu.physical_cores))
    )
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

    if plan.get("moe_cache_mib", 0) > 0 and kind == "ik_llama":
        cmd.extend(["--moe-cache-mib", str(plan["moe_cache_mib"])])
    if kind == "ik_llama" and plan.get("is_moe"):
        cmd.extend(["--prefetch-experts", "--prefetch-experts-threads", str(max(2, min(6, threads)))])
    if reasoning_budget >= 0 and kind in ("llama_vulkan", "llama_cuda", "llama_rocm"):
        cmd.extend(["--reasoning-budget", str(reasoning_budget)])

    if plan.get("nvme_spill_gb", 0.0) > 0:
        cmd.extend(["-b", "512", "-ub", "256"])
    else:
        cmd.extend(["-b", "2048", "-ub", "512"])

    cmd.extend(plan.get("speculative_flags", []))

    env = os.environ.copy()
    for k, v in plan.get("env_vars", {}).items():
        env[k] = v
    return cmd, env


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
    plan_file = p.with_suffix(".fitplan.json")
    if plan_file.exists():
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        if plan.get("kv_cache", {}).get("ctx") != target_ctx:
            plan = prepare_model(p, target_ctx=target_ctx, prefer_turboquant=prefer_turboquant)
    else:
        plan = prepare_model(p, target_ctx=target_ctx, prefer_turboquant=prefer_turboquant)

    hw = probe_hardware(str(p.parent))
    cmd, env = build_server_command(plan, port=port, hw=hw, reasoning_budget=reasoning_budget)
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
        if plan.get("nvme_spill_gb", 0.0) > 0 and bins["prefetch"]["exe"]:
            idx_path = plan.get("index_path", "")
            if idx_path and Path(idx_path).exists():
                pf_cmd = [
                    str(bins["prefetch"]["exe"]),
                    "--index", idx_path,
                    "--threads", "4",
                    "--interval-ms", "750",
                    "--parent-pid", str(server_proc.pid),
                ]
            else:
                pf_cmd = [
                    str(bins["prefetch"]["exe"]),
                    "--chunk-mb", "64",
                    "--threads", "4",
                    "--interval-ms", "500",
                    "--parent-pid", str(server_proc.pid),
                    *plan["shards"],
                ]
            prefetch_proc = subprocess.Popen(pf_cmd)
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
            server_proc.wait(timeout=10)
            return 0

        print(f"[fitllm] OpenAI API live at http://127.0.0.1:{port}/v1 (Ctrl+C to stop)")
        return server_proc.wait()
    except KeyboardInterrupt:
        server_proc.terminate()
        server_proc.wait(timeout=10)
        return 0
    finally:
        if prefetch_proc and prefetch_proc.poll() is None:
            prefetch_proc.terminate()
