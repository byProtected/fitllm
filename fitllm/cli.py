"""CLI entrypoint for fitllm."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .gguf import build_quant_plan, inspect_gguf
from .hardware import probe_hardware
from .hf import download_quant_group
from .runner import find_binaries, launch_model, prepare_model
from .runtime import setup_all, sync_runtimes


def _cmd_probe(args: argparse.Namespace) -> int:
    hw = probe_hardware(args.path)
    if args.json:
        print(hw.to_json())
        return 0

    print(f"OS          : {hw.os_name}")
    print(f"Tier        : {hw.tier.value}")
    print(f"CPU         : {hw.cpu.name} ({hw.cpu.physical_cores}C/{hw.cpu.logical_cores}T)")
    print(f"CPU ISA     : {', '.join(hw.cpu.isa_flags) or 'baseline'}")
    if hw.cpu.mem_bandwidth_gbs > 0:
        mask_info = f", mask={hw.cpu.decode_cpu_mask}/{hw.cpu.batch_cpu_mask}" if hw.cpu.decode_cpu_mask else ""
        print(f"Memory BW   : {hw.cpu.mem_bandwidth_gbs} GB/s (opt decode threads={hw.cpu.optimal_decode_threads}{mask_info})")
    print(f"RAM         : {hw.ram_total_gb} GB total / {hw.ram_available_gb} GB free")
    for idx, g in enumerate(hw.gpus):
        uma_tag = " [UMA]" if g.uma else ""
        print(f"GPU[{idx}]      : {g.name} ({g.device_type}, ~{g.vram_mb} MB{uma_tag}, backends: {','.join(g.api_backends)})")
    if hw.has_npu:
        print(f"NPU         : {hw.npu_name}")
    print(f"Storage     : {hw.storage.bus_type} ({hw.storage.free_gb} GB free at {hw.storage.path})")
    ready_tools = [k for k, v in hw.toolchains.items() if v]
    print(f"Toolchains  : {', '.join(ready_tools)}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    s = inspect_gguf(args.gguf)
    print(f"Model      : {s.model_name} (arch={s.architecture}, moe={s.is_moe})")
    print(f"Shards     : {len(s.files)} file(s), total={s.total_gb} GB, quant={s.dominant_type}")
    print(f"Layers/Ctx : {s.block_count} layers | ctx={s.context_length} | kv_heads={s.head_count_kv}")
    if s.is_moe:
        print(f"MoE Layout : {s.expert_count} experts (active {s.expert_used_count}/tok)")
    crit_gb = round(s.critical_bytes / (1024 ** 3), 2)
    sh_gb = round(s.shared_exp_bytes / (1024 ** 3), 2)
    rt_gb = round(s.routed_exp_bytes / (1024 ** 3), 2)
    en_gb = round(s.engram_bytes / (1024 ** 3), 2)
    print(f"Breakdown  : critical={crit_gb} GB | shared_exp={sh_gb} GB | routed_exps={rt_gb} GB | engram_ple={en_gb} GB")
    if args.budget_gb >= 0:
        qplan = build_quant_plan(s, args.budget_gb)
        print(f"Quant Plan : base={qplan.base_quant} -> est ~{qplan.predicted_total_gb} GB (crit={qplan.predicted_critical_gb} + routed={qplan.predicted_routed_gb})")
        print(f"Note       : {qplan.note}")
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    plan = prepare_model(
        args.gguf,
        target_ctx=args.ctx,
        apply_requant=args.requant,
        target_budget_gb=args.budget_gb,
        prefer_turboquant=args.turboquant,
        imatrix_path=args.imatrix or None,
        allow_extreme_quant=args.extreme,
    )
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    rb = 0 if args.fast else args.reasoning_budget
    return launch_model(
        args.gguf,
        port=args.port,
        target_ctx=args.ctx,
        prefer_turboquant=args.turboquant,
        smoke_prompt=args.smoke,
        open_monitor=not args.no_monitor,
        reasoning_budget=rb,
    )


def _cmd_download(args: argparse.Namespace) -> int:
    paths = download_quant_group(args.repo, args.pattern, Path(args.dest))
    print(f"Downloaded {len(paths)} file(s): {[str(p) for p in paths]}")
    return 0


def _cmd_runtime(args: argparse.Namespace) -> int:
    bins = find_binaries()
    for group, items in bins.items():
        status = {k: (str(v) if v else "MISSING") for k, v in items.items()}
        print(f"[{group}] {status}")
    return 0


def _cmd_runtime_sync(args: argparse.Namespace) -> int:
    for k, v in sync_runtimes(include_all=args.all).items():
        print(f"{k}: {v}")
    return 0


def _cmd_setup(args: argparse.Namespace) -> int:
    for k, v in setup_all(include_all_runtimes=args.all, include_ik_llama=args.ik_llama).items():
        print(f"{k}: {v}")
    return 0


def _cmd_repack(args: argparse.Namespace) -> int:
    bins = find_binaries()
    nvme_bin = bins.get("rust", {}).get("nvme")
    if not nvme_bin:
        print("fit_nvme not built in bin/", file=sys.stderr)
        return 1
    cmd = [str(nvme_bin), "repack", args.src, args.dst]
    if args.hot_gb > 0:
        cmd.extend(["--hot-gb", str(args.hot_gb)])
    subprocess.run(cmd, check=True)
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    from fitagent.cli import main as agent_main

    forwarded: list[str] = ["--workspace", args.workspace, "--ctx", str(args.ctx)]
    if args.gguf:
        forwarded.extend(["--gguf", args.gguf])
    if args.api_base:
        forwarded.extend(["--api-base", args.api_base])
    if args.model:
        forwarded.extend(["--model", args.model])
    if args.turboquant:
        forwarded.append("--turboquant")
    if args.fast:
        forwarded.append("--fast")
    if args.reasoning_budget >= 0:
        forwarded.extend(["--reasoning-budget", str(args.reasoning_budget)])
    if args.task:
        forwarded.extend(["--task", args.task])
    return agent_main(forwarded)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fitllm", description="Local GGUF runner and MoE split planner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Inspect local CPU/RAM/GPU/NPU/storage")
    p_probe.add_argument("--path", default=".", help="Path for storage check")
    p_probe.add_argument("--json", action="store_true", help="Output JSON")
    p_probe.set_defaults(func=_cmd_probe)

    p_insp = sub.add_parser("inspect", help="Inspect GGUF layout and tensor size breakdown")
    p_insp.add_argument("gguf", help="Path to .gguf (or first shard -00001-of-0000N.gguf)")
    p_insp.add_argument("--budget-gb", type=float, default=16.0, help="Target memory budget in GB")
    p_insp.set_defaults(func=_cmd_inspect)

    p_prep = sub.add_parser("prepare", help="Inspect GGUF, optionally requantize, and write .fitplan.json")
    p_prep.add_argument("gguf", help="Path to .gguf")
    p_prep.add_argument("--ctx", type=int, default=8192, help="Context size")
    p_prep.add_argument("--requant", action="store_true", help="Run llama-quantize with per-tensor rules")
    p_prep.add_argument("--budget-gb", type=float, default=0.0, help="Target budget in GB (0 = auto)")
    p_prep.add_argument("--turboquant", action="store_true", help="Prefer TurboQuant KV engine")
    p_prep.add_argument("--imatrix", default="", help="Optional importance matrix (.imatrix / .dat) for requantization")
    p_prep.add_argument("--extreme", action="store_true", help="Allow <2-bit IQ1 quant tiers when budget is ultra-tight")
    p_prep.set_defaults(func=_cmd_prepare)

    p_run = sub.add_parser("run", help="Launch OpenAI-compatible server for a GGUF model")
    p_run.add_argument("gguf", help="Path to .gguf")
    p_run.add_argument("--port", type=int, default=8080, help="HTTP server port")
    p_run.add_argument("--ctx", type=int, default=8192, help="Context size")
    p_run.add_argument("--turboquant", action="store_true", help="Prefer TurboQuant KV engine")
    p_run.add_argument("--fast", action="store_true", help="Disable thinking tokens (--reasoning-budget 0)")
    p_run.add_argument("--reasoning-budget", type=int, default=-1, help="Thinking token budget (-1=auto, 0=off, N=cap)")
    p_run.add_argument("--smoke", default="", help="Send a single prompt, print tok/s, and exit")
    p_run.add_argument("--no-monitor", action="store_true", help="Disable separate system monitor window")
    p_run.set_defaults(func=_cmd_run)

    p_dl = sub.add_parser("download", help="Download a GGUF quant group from Hugging Face")
    p_dl.add_argument("repo", help="HF repo id, e.g. unsloth/Qwen3-30B-A3B-GGUF")
    p_dl.add_argument("pattern", help="Filename/folder filter, e.g. Q4_K_M")
    p_dl.add_argument("--dest", default=str(Path(__file__).resolve().parent.parent / "models"), help="Target directory")
    p_dl.set_defaults(func=_cmd_download)

    p_rt = sub.add_parser("runtime", help="Show detected native binaries in bin/")
    p_rt.set_defaults(func=_cmd_runtime)

    p_rts = sub.add_parser("runtime-sync", help="Download llama.cpp binaries for this host")
    p_rts.add_argument("--all", action="store_true", help="Download all platform backends")
    p_rts.set_defaults(func=_cmd_runtime_sync)

    p_set = sub.add_parser("setup", help="Build C++/Rust tools into bin/ and download runtime binaries")
    p_set.add_argument("--all", action="store_true", help="Download all runtime backends")
    p_set.add_argument("--ik-llama", action="store_true", help="Clone and build ik_llama.cpp into bin/ik_llama")
    p_set.set_defaults(func=_cmd_setup)

    p_rep = sub.add_parser("repack", help="Reorder GGUF into 4KB-aligned hot-first layout via fit_nvme")
    p_rep.add_argument("src", help="Input .gguf")
    p_rep.add_argument("dst", help="Output .gguf")
    p_rep.add_argument("--hot-gb", type=float, default=0.0, help="Optional RAM budget (GB) for hot/cold split")
    p_rep.set_defaults(func=_cmd_repack)

    p_ag = sub.add_parser("agent", help="Launch CLI coding agent")
    p_ag.add_argument("--gguf", default="", help="Optional .gguf to auto-launch")
    p_ag.add_argument("--api-base", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible /v1 URL")
    p_ag.add_argument("--model", default="local-model", help="Model name")
    p_ag.add_argument("--workspace", default=".", help="Working directory")
    p_ag.add_argument("--ctx", type=int, default=16384, help="Context size")
    p_ag.add_argument("--turboquant", action="store_true", help="Prefer TurboQuant KV engine")
    p_ag.add_argument("--fast", action="store_true", help="Disable thinking tokens")
    p_ag.add_argument("--reasoning-budget", type=int, default=-1, help="Thinking token budget (-1=auto, 0=off, N=cap)")
    p_ag.add_argument("--task", default="", help="Single-shot prompt")
    p_ag.set_defaults(func=_cmd_agent)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
