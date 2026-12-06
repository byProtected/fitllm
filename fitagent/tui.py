"""ANSI terminal status bar and streaming output."""

from __future__ import annotations

import ctypes
import os
import sys
from typing import List

from .tools import SessionTracker


def enable_vt_mode() -> None:
    if os.name != "nt":
        return
    try:
        k32 = ctypes.windll.kernel32
        handle = k32.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        if k32.GetConsoleMode(handle, ctypes.byref(mode)):
            k32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


class ConsoleUI:
    CYAN = "\x1b[36m"
    GREEN = "\x1b[32m"
    YELLOW = "\x1b[33m"
    RED = "\x1b[31m"
    DIM = "\x1b[2m"
    BOLD = "\x1b[1m"
    RESET = "\x1b[0m"

    def __init__(self, model_name: str, api_base: str, tracker: SessionTracker) -> None:
        enable_vt_mode()
        self.model_name = model_name
        self.api_base = api_base
        self.tracker = tracker
        self.last_tps: float = 0.0
        self.live_tps: float = 0.0
        self.total_tokens: int = 0
        self.is_tty = sys.stdout.isatty()

    def set_title(self, state: str, tps: float) -> None:
        if self.is_tty:
            sys.stdout.write(f"\x1b]0;fitagent | {self.model_name} | {tps:.1f} tok/s | {state}\x07")
            sys.stdout.flush()

    def render_status_bar(self) -> None:
        created = [os.path.basename(p) for p in self.tracker.created_files[-4:]]
        edited = [os.path.basename(p) for p in self.tracker.edited_files[-4:]]
        dl = [os.path.basename(p) for p in self.tracker.downloaded_files[-3:]]
        files_summary_parts: List[str] = []
        if created:
            files_summary_parts.append(f"+created:{','.join(created)}")
        if edited:
            files_summary_parts.append(f"~edited:{','.join(edited)}")
        if dl:
            files_summary_parts.append(f"dl:{','.join(dl)}")
        if not files_summary_parts:
            files_summary_parts.append(f"read:{len(self.tracker.read_files)} clean")

        line = (
            f"{self.CYAN}[fitagent]{self.RESET} "
            f"{self.BOLD}model={self.model_name}{self.RESET} | "
            f"{self.GREEN}{self.last_tps:.1f} tok/s{self.RESET} (tot={self.total_tokens}) | "
            f"{self.YELLOW}{self.tracker.current_action}{self.RESET} | "
            f"{self.DIM}{' '.join(files_summary_parts)}{self.RESET}"
        )
        print(line)
        self.set_title(self.tracker.current_action, self.last_tps)

    def set_action(self, action: str) -> None:
        self.tracker.current_action = action
        self.set_title(action, self.live_tps or self.last_tps)

    def on_stream_token(self, piece: str, live_tps: float, count: int) -> None:
        self.live_tps = live_tps
        if count % 4 == 1:
            self.set_title("streaming", live_tps)
        sys.stdout.write(piece)
        sys.stdout.flush()

    def finish_stream(self, tokens: int, tps: float, model_reported: str) -> None:
        if model_reported:
            if "\\" in model_reported or "/" in model_reported or model_reported.lower().endswith(".gguf"):
                model_reported = os.path.basename(model_reported).removesuffix(".gguf")
            self.model_name = model_reported
        self.last_tps = tps
        self.live_tps = tps
        self.total_tokens += tokens
        print()
        self.tracker.current_action = "idle"
        self.render_status_bar()

    def log_tool(self, tool_name: str, preview: str) -> None:
        self.set_action(f"tool:{tool_name}")
        print(f"{self.YELLOW}[TOOL -> {tool_name}]{self.RESET} {self.DIM}{preview[:160]}{self.RESET}")

    def log_tool_result(self, tool_name: str, result: str) -> None:
        first_line = (result.splitlines() or [""])[0][:160]
        color = self.RED if result.startswith("[POLICY BLOCKED]") or result.startswith("[error]") else self.GREEN
        print(f"{color}[<- {tool_name}]{self.RESET} {first_line}")
        self.render_status_bar()

    def confirm_network(self, reason: str) -> bool:
        print(f"\n{self.RED}[POLICY CHECK]{self.RESET} {reason}")
        try:
            ans = input("Allow this external upload/POST? [y/N]: ").strip().lower()
            return ans in ("y", "yes", "д", "да")
        except EOFError:
            return False
