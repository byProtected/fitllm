"""Path, shell, and outbound network safety checks."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse


class PolicyViolation(PermissionError):
    pass


_SYSTEM_PREFIXES = (
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
    r"c:\programdata\microsoft",
    r"c:\recovery",
    r"c:\system volume information",
    "/bin",
    "/sbin",
    "/usr",
    "/etc",
    "/boot",
    "/lib",
    "/lib64",
    "/sys",
    "/proc",
)

_DESTRUCTIVE_CMD_PATTERNS = [
    re.compile(r"\bformat(\.com|\.exe)?\s+[a-z]:", re.I),
    re.compile(r"\bdiskpart\b", re.I),
    re.compile(r"\bbcdedit\b", re.I),
    re.compile(r"\bvssadmin\s+delete\b", re.I),
    re.compile(r"\bcipher\s+/w:", re.I),
    re.compile(r"\b(rm|del|erase|rmdir|rd|remove-item|ri)\b.*(\b[a-z]:\\(windows|program files|recovery)\b|\b[a-z]:\\\s*$|/\s*$|--no-preserve-root)", re.I),
    re.compile(r"\breg\s+delete\s+hklm\\(system|software\\microsoft\\windows)", re.I),
    re.compile(r"\btakeown\b.*\\windows\\", re.I),
    re.compile(r"\bicacls\b.*\\windows\\", re.I),
    re.compile(r"\bshutdown\b", re.I),
]

_EXFIL_CMD_PATTERNS = [
    re.compile(r"\bcurl(\.exe)?\b.*(\s-(f|F|T|d)\b|--form|--upload-file|--data-binary|--data-raw|-X\s*(POST|PUT|PATCH))", re.I),
    re.compile(r"\b(invoke-webrequest|iwr|invoke-restmethod|irm)\b.*(-method\s*(post|put|patch)|-infile\b|-body\b)", re.I),
    re.compile(r"\b(scp|sftp|nc|ncat|ftp)\b", re.I),
    re.compile(r"requests\.(post|put|patch)\(", re.I),
    re.compile(r"urllib\.request\.Request\([^)]*method\s*=\s*['\"](POST|PUT|PATCH)", re.I),
]


def _norm_path(p: str | Path) -> str:
    try:
        resolved = str(Path(p).expanduser().resolve())
    except Exception:
        resolved = os.path.abspath(str(p))
    return resolved.rstrip("\\/").lower()


def check_path_modify(path: str | Path, action: str = "modify") -> None:
    norm = _norm_path(path)
    if len(norm) <= 3 and (norm.endswith(":") or norm == ""):
        raise PolicyViolation(f"Blocked {action} on root path: {path}")
    for prefix in _SYSTEM_PREFIXES:
        if norm == prefix or norm.startswith(prefix + "\\") or norm.startswith(prefix + "/"):
            raise PolicyViolation(f"Blocked {action} inside protected OS path: {path}")


def is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def check_network_send(
    url: str,
    method: str = "GET",
    confirm_cb: Optional[Callable[[str], bool]] = None,
) -> None:
    m = method.upper()
    if m in ("GET", "HEAD") or is_local_url(url):
        return
    reason = f"Outbound {m} request to external host: {url}"
    if confirm_cb and confirm_cb(reason):
        return
    raise PolicyViolation(f"Blocked outbound network request: {reason}")


def check_shell_command(
    command: str,
    confirm_network_cb: Optional[Callable[[str], bool]] = None,
) -> None:
    for pat in _DESTRUCTIVE_CMD_PATTERNS:
        if pat.search(command):
            raise PolicyViolation(f"Blocked destructive command matching '{pat.pattern}'")

    for pat in _EXFIL_CMD_PATTERNS:
        if pat.search(command):
            if ("127.0.0.1" in command or "localhost" in command) and "http" in command.lower():
                continue
            reason = f"Command sends data externally: {command[:140]}"
            if confirm_network_cb and confirm_network_cb(reason):
                continue
            raise PolicyViolation(f"Blocked outbound network command: {reason}")
