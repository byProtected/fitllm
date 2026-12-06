"""CLI entrypoint for fitagent."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

from fitllm.hardware import probe_hardware
from fitllm.runner import build_server_command, find_binaries, prepare_model
from fitllm.sysmon import spawn_monitor_window

from .client import LlmClient
from .loop import AgentSession


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, proc: subprocess.Popen, timeout_s: int = 420) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with opener.open(url, timeout=1.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fitagent", description="CLI coding agent over local GGUF or OpenAI API")
    parser.add_argument("--gguf", default="", help="Local .gguf model to auto-launch")
    parser.add_argument("--api-base", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible /v1 base URL")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "sk-local"), help="API key")
    parser.add_argument("--model", default="local-model", help="Model name")
    parser.add_argument("--workspace", default=".", help="Working directory")
    parser.add_argument("--ctx", type=int, default=16384, help="Context size when launching --gguf")
    parser.add_argument("--turboquant", action="store_true", help="Prefer TurboQuant KV engine")
    parser.add_argument("--task", default="", help="Single-shot prompt (omit for interactive REPL)")
    parser.add_argument("--fast", action="store_true", help="Disable thinking tokens (--reasoning-budget 0)")
    parser.add_argument("--reasoning-budget", type=int, default=-1, help="Thinking token budget (-1=auto, 0=off, N=cap)")
    parser.add_argument("--max-steps", type=int, default=24, help="Max tool iterations per turn")
    parser.add_argument("--no-monitor", action="store_true", help="Disable separate system monitor window")
    args = parser.parse_args(argv)
    eff_budget = 0 if args.fast else args.reasoning_budget

    server_proc: Optional[subprocess.Popen] = None
    prefetch_proc: Optional[subprocess.Popen] = None
    srv_log_f = None
    api_base = args.api_base
    model_name = args.model

    try:
        if args.gguf:
            port = _free_port()
            gguf_p = Path(args.gguf)
            plan_file = gguf_p.with_suffix(".fitplan.json")
            if plan_file.exists():
                plan = json.loads(plan_file.read_text(encoding="utf-8"))
                if plan.get("kv_cache", {}).get("ctx") != args.ctx:
                    plan = prepare_model(gguf_p, target_ctx=args.ctx, prefer_turboquant=args.turboquant)
            else:
                plan = prepare_model(gguf_p, target_ctx=args.ctx, prefer_turboquant=args.turboquant)
            hw = probe_hardware(str(gguf_p.parent))
            cmd, env = build_server_command(plan, port=port, hw=hw, reasoning_budget=eff_budget)
            bins = find_binaries()
            log_dir = Path(__file__).resolve().parent.parent / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            srv_log_f = (log_dir / "llama_server.log").open("w", encoding="utf-8", errors="replace")
            print(f"[fitagent] launching {plan['model_name']} via {plan['engine_kind']} on :{port} (~{plan['total_gb']} GB)...")
            server_proc = subprocess.Popen(cmd, env=env, stdout=srv_log_f, stderr=subprocess.STDOUT)
            watched_pids = [server_proc.pid]
            if plan.get("nvme_spill_gb", 0.0) > 0 and bins["prefetch"]["exe"]:
                idx_path = plan.get("index_path", "")
                pf_args = ["--index", idx_path] if idx_path and Path(idx_path).exists() else list(plan["shards"])
                prefetch_proc = subprocess.Popen(
                    [str(bins["prefetch"]["exe"]), "--threads", "4", "--interval-ms", "750", "--parent-pid", str(server_proc.pid), *pf_args],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                watched_pids.append(prefetch_proc.pid)
            if not args.no_monitor:
                spawn_monitor_window(watched_pids, plan["model_name"], port=port)
            if not _wait_health(port, server_proc):
                print("[fitagent] model server failed to start.", file=sys.stderr)
                return 1
            api_base = f"http://127.0.0.1:{port}/v1"
            model_name = plan["model_name"]

        client = LlmClient(
            api_base=api_base,
            model=model_name,
            api_key=args.api_key,
            enable_thinking=(eff_budget != 0),
        )
        session = AgentSession(client=client, workspace=args.workspace, max_steps=args.max_steps)

        if args.task:
            session.run_turn(args.task)
            return 0

        print(f"fitagent ready | workspace={Path(args.workspace).resolve()} | api={api_base} | model={model_name}")
        print("Commands: /files, /think, /exit")
        session.ui.render_status_bar()
        while True:
            try:
                user_in = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_in:
                continue
            if user_in in ("/exit", "/quit"):
                break
            if user_in == "/think":
                client.enable_thinking = not client.enable_thinking
                print(f"[fitagent] thinking={'ON' if client.enable_thinking else 'OFF'}")
                continue
            if user_in == "/files":
                t = session.tracker
                print("Created   :", t.created_files)
                print("Edited    :", t.edited_files)
                print("Downloaded:", t.downloaded_files)
                print("Read      :", t.read_files)
                continue
            session.run_turn(user_in)
        return 0
    finally:
        if prefetch_proc and prefetch_proc.poll() is None:
            prefetch_proc.terminate()
        if server_proc and server_proc.poll() is None:
            server_proc.terminate()
            server_proc.wait(timeout=10)
        if srv_log_f is not None:
            srv_log_f.close()


if __name__ == "__main__":
    raise SystemExit(main())
