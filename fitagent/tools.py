"""Agent filesystem, shell, and web tools."""

from __future__ import annotations

import html
import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .policy import PolicyViolation, check_network_send, check_path_modify, check_shell_command


@dataclass
class SessionTracker:
    current_action: str = "idle"
    read_files: List[str] = field(default_factory=list)
    created_files: List[str] = field(default_factory=list)
    edited_files: List[str] = field(default_factory=list)
    downloaded_files: List[str] = field(default_factory=list)
    commands_run: int = 0

    def mark(self, bucket: List[str], path: str) -> None:
        norm = str(Path(path).resolve()) if Path(path).exists() else str(path)
        if norm not in bucket:
            bucket.append(norm)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self.parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip = False
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            txt = data.strip()
            if txt:
                self.parts.append(txt + " ")


TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a text file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 300},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean", "default": True},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring inside an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and folders in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "recursive": {"type": "boolean", "default": False},
                    "max_entries": {"type": "integer", "default": 100},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search text/regex across files in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "max_hits": {"type": "integer", "default": 40},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_powershell",
            "description": "Execute a PowerShell command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string", "default": "."},
                    "timeout": {"type": "integer", "default": 120},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cmd",
            "description": "Execute a Windows cmd.exe command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string", "default": "."},
                    "timeout": {"type": "integer", "default": 120},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a POSIX shell command (sh -c on Linux/macOS or PowerShell fallback).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string", "default": "."},
                    "timeout": {"type": "integer", "default": 120},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web and return top URLs and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 6},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch readable text from a URL (GET only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 10000},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "download_file",
            "description": "Download a file from a URL to disk (GET only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "dest_path": {"type": "string"},
                },
                "required": ["url", "dest_path"],
            },
        },
    },
]


class ToolExecutor:
    def __init__(
        self,
        workspace: str | Path = ".",
        tracker: Optional[SessionTracker] = None,
        confirm_network_cb: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.tracker = tracker or SessionTracker()
        self.confirm_network_cb = confirm_network_cb

    def _resolve(self, p: str) -> Path:
        cand = Path(p).expanduser()
        return cand if cand.is_absolute() else (self.workspace / cand)

    def execute(self, name: str, args: Dict[str, Any]) -> str:
        try:
            fn = getattr(self, f"_tool_{name}", None)
            if fn is None:
                return f"[error] Unknown tool: {name}"
            return str(fn(**args))
        except PolicyViolation as pv:
            return f"[POLICY BLOCKED] {pv}"
        except Exception as exc:
            return f"[error] {type(exc).__name__}: {exc}"

    def _tool_read_file(self, path: str, start_line: int = 1, end_line: int = 300) -> str:
        p = self._resolve(path)
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(start_line))
        e = min(len(lines), int(end_line))
        self.tracker.mark(self.tracker.read_files, str(p))
        numbered = [f"{i}: {lines[i - 1]}" for i in range(s, e + 1)]
        return f"[{p} lines {s}-{e} of {len(lines)}]\n" + "\n".join(numbered)

    def _tool_write_file(self, path: str, content: str, overwrite: bool = True) -> str:
        p = self._resolve(path)
        check_path_modify(p, "write")
        existed = p.exists()
        if existed and not overwrite:
            return f"[error] File exists and overwrite=False: {p}"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        self.tracker.mark(self.tracker.edited_files if existed else self.tracker.created_files, str(p))
        return f"ok: wrote {len(content)} chars to {p}"

    def _tool_edit_file(self, path: str, target: str, replacement: str) -> str:
        p = self._resolve(path)
        check_path_modify(p, "edit")
        text = p.read_text(encoding="utf-8")
        count = text.count(target)
        if count == 0:
            return f"[error] Target snippet not found in {p}"
        if count > 1:
            return f"[error] Target snippet matched {count} times; provide more surrounding context"
        p.write_text(text.replace(target, replacement, 1), encoding="utf-8")
        self.tracker.mark(self.tracker.edited_files, str(p))
        return f"ok: edited {p}"

    def _tool_list_dir(self, path: str = ".", recursive: bool = False, max_entries: int = 100) -> str:
        p = self._resolve(path)
        entries: List[str] = []
        it = p.rglob("*") if recursive else p.iterdir()
        for item in it:
            if any(skip in item.parts for skip in (".git", "node_modules", "build", "target")):
                continue
            tag = "DIR " if item.is_dir() else f"{item.stat().st_size:>9}B"
            entries.append(f"{tag}  {item.relative_to(p) if recursive else item.name}")
            if len(entries) >= max_entries:
                entries.append("... (truncated)")
                break
        return "\n".join(entries) or "(empty)"

    def _tool_search_text(self, pattern: str, path: str = ".", max_hits: int = 40) -> str:
        p = self._resolve(path)
        grep_bin = "fit_grep.exe" if os.name == "nt" else "fit_grep"
        rust_grep = Path(__file__).resolve().parent.parent / "bin" / grep_bin
        if rust_grep.exists() and not any(ch in pattern for ch in (".*", "\\", "[", "(", "|", "^", "$", "+", "?", "{")):
            try:
                proc = subprocess.run(
                    [str(rust_grep), pattern, str(p), str(int(max_hits))],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                )
                if proc.returncode == 0:
                    return proc.stdout.strip() or "(no matches)"
            except Exception:
                pass
        rx = re.compile(pattern, re.IGNORECASE)
        hits: List[str] = []
        files = [p] if p.is_file() else list(p.rglob("*"))
        for f in files:
            if not f.is_file() or f.stat().st_size > 2 * 1024 * 1024:
                continue
            if any(skip in f.parts for skip in (".git", "build", "target", "__pycache__")):
                continue
            try:
                for idx, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{f}:{idx}: {line[:180]}")
                        if len(hits) >= max_hits:
                            return "\n".join(hits)
            except Exception:
                continue
        return "\n".join(hits) or "(no matches)"

    def _run_shell(self, argv: List[str], cwd: str, timeout: int) -> str:
        work_dir = self._resolve(cwd)
        self.tracker.commands_run += 1
        proc = subprocess.run(
            argv,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        out = (proc.stdout or "") + ("\n[stderr]\n" + proc.stderr if proc.stderr else "")
        if len(out) > 12000:
            out = out[:6000] + "\n...[truncated]...\n" + out[-5000:]
        return f"exit_code={proc.returncode}\n{out.strip()}"

    def _tool_run_powershell(self, command: str, cwd: str = ".", timeout: int = 120) -> str:
        check_shell_command(command, confirm_network_cb=self.confirm_network_cb)
        return self._run_shell(["powershell", "-NoProfile", "-Command", command], cwd=cwd, timeout=timeout)

    def _tool_run_cmd(self, command: str, cwd: str = ".", timeout: int = 120) -> str:
        check_shell_command(command, confirm_network_cb=self.confirm_network_cb)
        return self._run_shell(["cmd", "/c", command], cwd=cwd, timeout=timeout)

    def _tool_run_shell(self, command: str, cwd: str = ".", timeout: int = 120) -> str:
        check_shell_command(command, confirm_network_cb=self.confirm_network_cb)
        if os.name == "nt":
            return self._run_shell(["powershell", "-NoProfile", "-Command", command], cwd=cwd, timeout=timeout)
        return self._run_shell(["/bin/sh", "-c", command], cwd=cwd, timeout=timeout)

    def _tool_web_search(self, query: str, max_results: int = 6) -> str:
        q = urllib.parse.quote_plus(query)
        url = f"https://html.duckduckgo.com/html/?q={q}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8", errors="replace")

        results: List[str] = []
        blocks = re.findall(
            r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>.*?'
            r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
            body,
            flags=re.S | re.I,
        )
        for href, title_html, snip_html in blocks[:max_results]:
            parsed = urllib.parse.urlparse(html.unescape(href))
            qs = urllib.parse.parse_qs(parsed.query)
            clean_url = qs.get("uddg", [html.unescape(href)])[0]
            title = re.sub(r"<[^>]+>", "", html.unescape(title_html)).strip()
            snip = re.sub(r"<[^>]+>", "", html.unescape(snip_html)).strip()
            results.append(f"- {title}\n  {clean_url}\n  {snip}")

        if not results:
            api_url = f"https://api.duckduckgo.com/?q={q}&format=json&no_html=1"
            with urllib.request.urlopen(api_url, timeout=15) as r2:
                data = json.loads(r2.read().decode("utf-8", errors="replace"))
            if data.get("AbstractText"):
                results.append(f"- {data.get('Heading', query)}\n  {data.get('AbstractURL', '')}\n  {data['AbstractText']}")
            for rel in data.get("RelatedTopics", [])[:max_results]:
                if isinstance(rel, dict) and rel.get("Text"):
                    results.append(f"- {rel['Text']} ({rel.get('FirstURL', '')})")
        return "\n".join(results) or "(no search results)"

    def _tool_fetch_url(self, url: str, max_chars: int = 10000) -> str:
        check_network_send(url, method="GET")
        req = urllib.request.Request(url, headers={"User-Agent": "fitagent/0.2"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parser = _TextExtractor()
        parser.feed(raw)
        txt = re.sub(r"\n{3,}", "\n\n", "".join(parser.parts)).strip()
        return txt[:max_chars]

    def _tool_download_file(self, url: str, dest_path: str) -> str:
        check_network_send(url, method="GET")
        p = self._resolve(dest_path)
        check_path_modify(p, "download")
        p.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "fitagent/0.2"})
        total = 0
        with urllib.request.urlopen(req, timeout=120) as resp, p.open("wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                total += len(chunk)
        self.tracker.mark(self.tracker.downloaded_files, str(p))
        return f"ok: downloaded {round(total / (1024 * 1024), 2)} MB -> {p}"
