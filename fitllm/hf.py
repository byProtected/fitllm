"""Resumable Hugging Face GGUF downloader."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import List


def list_repo_ggufs(repo_id: str) -> List[tuple[str, int]]:
    url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "fitllm-hf/0.2"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out: List[tuple[str, int]] = []
    for s in data.get("siblings", []):
        fn = str(s.get("rfilename", ""))
        sz = int(s.get("size") or 0)
        if fn.endswith(".gguf") and sz > 0:
            out.append((fn, sz))
    return out


def download_hf_file(repo_id: str, rfilename: str, dest_dir: Path) -> Path:
    dest_path = dest_dir / Path(rfilename).name
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    dest_dir.mkdir(parents=True, exist_ok=True)

    url = f"https://huggingface.co/{repo_id}/resolve/main/{rfilename}?download=true"
    existing = part_path.stat().st_size if part_path.exists() else 0

    if dest_path.exists():
        req_head = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "fitllm-hf/0.2"})
        try:
            with urllib.request.urlopen(req_head, timeout=20) as r:
                expected = int(r.headers.get("Content-Length") or 0)
            if expected == 0 or dest_path.stat().st_size == expected:
                print(f"[hf] already complete: {dest_path}")
                return dest_path
        except Exception:
            return dest_path

    headers = {"User-Agent": "fitllm-hf/0.2"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if existing > 0 and status != 206:
            existing = 0
        total_rem = int(resp.headers.get("Content-Length") or 0)
        total_size = existing + total_rem
        mode = "ab" if existing > 0 and status == 206 else "wb"
        downloaded = existing
        t0 = time.perf_counter()
        last_print = 0.0

        with part_path.open(mode) as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                now = time.perf_counter()
                if now - last_print >= 1.0:
                    elapsed = max(0.1, now - t0)
                    speed_mbs = (downloaded - existing) / (elapsed * 1024 * 1024)
                    pct = (downloaded / total_size * 100.0) if total_size else 0.0
                    eta_s = int((total_size - downloaded) / max(1.0, speed_mbs * 1024 * 1024)) if total_size else 0
                    print(
                        f"\r[hf] {dest_path.name}: {downloaded/(1024**3):.2f}/{total_size/(1024**3):.2f} GB "
                        f"({pct:.1f}%) @ {speed_mbs:.1f} MB/s ETA {eta_s}s   ",
                        end="",
                        flush=True,
                    )
                    last_print = now

    print(f"\n[hf] finished: {dest_path}")
    if dest_path.exists():
        dest_path.unlink()
    part_path.rename(dest_path)
    return dest_path


def download_quant_group(repo_id: str, pattern: str, dest_dir: Path) -> List[Path]:
    files = list_repo_ggufs(repo_id)
    matches = sorted(fn for fn, _ in files if pattern.lower() in fn.lower())
    if not matches:
        raise FileNotFoundError(f"No GGUF matching '{pattern}' in {repo_id}")
    return [download_hf_file(repo_id, fn, dest_dir) for fn in matches]
