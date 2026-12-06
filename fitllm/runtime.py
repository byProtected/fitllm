"""Rust tool builder and llama.cpp release binary downloader."""

from __future__ import annotations

import os
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

from .hardware import HardwareProfile, probe_hardware

LLAMA_TAG = "b13024"
BASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT_DIR / "bin"
RUST_DIR = ROOT_DIR / "native" / "rust"


def required_backends(hw: HardwareProfile) -> List[str]:
    packs: List[str] = ["llama_vulkan"]
    vendors = {g.vendor for g in hw.gpus}
    types = {g.device_type for g in hw.gpus}
    if "nvidia" in vendors and "discrete" in types:
        packs.insert(0, "llama_cuda")
    elif "amd" in vendors and "discrete" in types and hw.os_name != "Darwin":
        packs.insert(0, "llama_rocm")
    if hw.os_name != "Darwin" and ("intel" in vendors or "intel" in hw.cpu.name.lower()):
        packs.append("llama_openvino")
    return packs


def _asset_urls(os_name: str, arch: str) -> Dict[str, List[str]]:
    is_arm = arch in ("arm64", "aarch64")
    if os_name == "Windows":
        if is_arm:
            return {
                "llama_vulkan": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-vulkan-arm64.zip"],
                "llama_cuda": [
                    f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-cuda-13.5-arm64.zip",
                    f"{BASE_URL}/cudart-llama-bin-win-cuda-13.5-arm64.zip",
                ],
            }
        return {
            "llama_vulkan": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip"],
            "llama_cuda": [
                f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip",
                f"{BASE_URL}/cudart-llama-bin-win-cuda-12.4-x64.zip",
            ],
            "llama_rocm": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-rocm-10.0-x64.zip"],
            "llama_openvino": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-openvino-2026.5-x64.zip"],
        }

    if os_name == "Darwin":
        tag_arch = "arm64" if is_arm else "x64"
        return {
            "llama_vulkan": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-macos-{tag_arch}.tar.gz"],
        }

    if is_arm:
        return {
            "llama_vulkan": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-vulkan-arm64.tar.gz"],
            "llama_cuda": [
                f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-13.5-arm64.tar.gz",
                f"{BASE_URL}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-13.5-arm64.tar.gz",
            ],
        }
    return {
        "llama_vulkan": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-vulkan-x64.tar.gz"],
        "llama_cuda": [
            f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
            f"{BASE_URL}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        ],
        "llama_rocm": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-rocm-10.0-x64.tar.gz"],
        "llama_openvino": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-openvino-2026.5-x64.tar.gz"],
    }


def _download_and_extract(url: str, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    archive = target_dir / ("pkg.tar.gz" if url.endswith(".tar.gz") else "pkg.zip")
    req = urllib.request.Request(url, headers={"User-Agent": "fitllm-runtime/0.2"})
    with urllib.request.urlopen(req, timeout=180) as resp, archive.open("wb") as out:
        shutil.copyfileobj(resp, out)

    if archive.suffix == ".gz":
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(target_dir, filter="data")
    else:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target_dir)
    archive.unlink(missing_ok=True)

    if os.name != "nt":
        for p in target_dir.rglob("*"):
            if p.is_file() and (p.name.startswith("llama-") or p.name.startswith("ggml-")):
                try:
                    p.chmod(p.stat().st_mode | 0o111)
                except OSError:
                    pass


def sync_runtimes(hw: HardwareProfile | None = None, include_all: bool = False) -> Dict[str, str]:
    hw = hw or probe_hardware(".")
    asset_map = _asset_urls(hw.os_name, hw.cpu.arch)
    packs = list(asset_map.keys()) if include_all else [p for p in required_backends(hw) if p in asset_map]
    results: Dict[str, str] = {}
    srv_name = "llama-server.exe" if hw.os_name == "Windows" else "llama-server"

    for pack in packs:
        dst = BIN_DIR / pack
        if dst.exists() and any(dst.rglob(srv_name)):
            results[pack] = f"already_installed ({dst})"
            continue
        urls = asset_map.get(pack, [])
        try:
            for u in urls:
                _download_and_extract(u, dst)
            results[pack] = f"installed -> {dst}"
        except Exception as exc:
            results[pack] = f"error: {exc}"
    return results


def build_rust_tools() -> Dict[str, str]:
    if not shutil.which("cargo"):
        return {"rust": "skipped (cargo not found on PATH)"}
    if not (RUST_DIR / "Cargo.toml").exists():
        return {"rust": f"error: Cargo.toml missing in {RUST_DIR}"}

    proc = subprocess.run(
        ["cargo", "build", "--release"],
        cwd=str(RUST_DIR),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return {"rust": f"error: cargo build failed:\n{proc.stderr.strip()}"}

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if os.name == "nt" else ""
    rel_dir = RUST_DIR / "target" / "release"
    built = []
    for tool in ("fit_nvme", "fit_sysmon", "fit_grep"):
        src = rel_dir / f"{tool}{ext}"
        if src.exists():
            dst = BIN_DIR / f"{tool}{ext}"
            shutil.copy2(src, dst)
            built.append(dst.name)
    return {"rust": f"built -> {', '.join(built)} in {BIN_DIR}"}


def setup_all(include_all_runtimes: bool = False) -> Dict[str, str]:
    hw = probe_hardware(".")
    out = build_rust_tools()
    out.update(sync_runtimes(hw=hw, include_all=include_all_runtimes))
    return out
