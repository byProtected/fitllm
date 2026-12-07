"""Rust/C++ native tool builder and inference runtime downloader."""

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
TURBOQUANT_TAG = "tqp-v0.4.0"
TURBOQUANT_BASE = f"https://github.com/TheTom/llama-cpp-turboquant/releases/download/{TURBOQUANT_TAG}"
IK_LLAMA_REPO = "https://github.com/ikawrakow/ik_llama.cpp.git"

ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT_DIR / "bin"
RUST_DIR = ROOT_DIR / "native" / "rust"
CPP_DIR = ROOT_DIR / "native" / "cpp"


def required_backends(hw: HardwareProfile, include_turboquant: bool = True) -> List[str]:
    packs: List[str] = ["llama_vulkan"]
    vendors = {g.vendor for g in hw.gpus}
    types = {g.device_type for g in hw.gpus}
    if not hw.gpus:
        packs.append("llama_cpu")
    if "nvidia" in vendors and "discrete" in types:
        packs.insert(0, "llama_cuda")
    elif "amd" in vendors and "discrete" in types and hw.os_name != "Darwin":
        packs.insert(0, "llama_rocm")
    if hw.os_name != "Darwin" and ("intel" in vendors or "intel" in hw.cpu.name.lower()):
        packs.append("llama_openvino")
    if include_turboquant:
        packs.append("turboquant")
    return packs


def _asset_urls(os_name: str, arch: str) -> Dict[str, List[str]]:
    is_arm = arch in ("arm64", "aarch64")
    if os_name == "Windows":
        if is_arm:
            return {
                "llama_vulkan": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-vulkan-arm64.zip"],
                "llama_cpu": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-cpu-arm64.zip"],
                "llama_cuda": [
                    f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-cuda-13.5-arm64.zip",
                    f"{BASE_URL}/cudart-llama-bin-win-cuda-13.5-arm64.zip",
                ],
            }
        return {
            "llama_vulkan": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip"],
            "llama_cpu": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-cpu-x64.zip"],
            "llama_cuda": [
                f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip",
                f"{BASE_URL}/cudart-llama-bin-win-cuda-12.4-x64.zip",
            ],
            "llama_rocm": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-rocm-10.0-x64.zip"],
            "llama_openvino": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-win-openvino-2026.5-x64.zip"],
            "turboquant": [
                f"{TURBOQUANT_BASE}/turboquant-plus-{TURBOQUANT_TAG}-windows-x64-cuda12.4.zip",
                f"{BASE_URL}/cudart-llama-bin-win-cuda-12.4-x64.zip",
            ],
        }

    if os_name == "Darwin":
        tag_arch = "arm64" if is_arm else "x64"
        out: Dict[str, List[str]] = {
            "llama_vulkan": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-macos-{tag_arch}.tar.gz"],
        }
        if is_arm:
            out["turboquant"] = [f"{TURBOQUANT_BASE}/turboquant-plus-{TURBOQUANT_TAG}-macos-arm64-metal.tar.gz"]
        return out

    if is_arm:
        return {
            "llama_vulkan": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-vulkan-arm64.tar.gz"],
            "llama_cpu": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-arm64.tar.gz"],
            "llama_cuda": [
                f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-13.5-arm64.tar.gz",
                f"{BASE_URL}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-13.5-arm64.tar.gz",
            ],
        }
    return {
        "llama_vulkan": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-vulkan-x64.tar.gz"],
        "llama_cpu": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"],
        "llama_cuda": [
            f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
            f"{BASE_URL}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        ],
        "llama_rocm": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-rocm-10.0-x64.tar.gz"],
        "llama_openvino": [f"{BASE_URL}/llama-{LLAMA_TAG}-bin-ubuntu-openvino-2026.5-x64.tar.gz"],
        "turboquant": [
            f"{TURBOQUANT_BASE}/turboquant-plus-{TURBOQUANT_TAG}-linux-x64-vulkan.tar.gz",
            f"{TURBOQUANT_BASE}/turboquant-plus-{TURBOQUANT_TAG}-linux-x64-cpu.tar.gz",
        ],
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


def sync_runtimes(
    hw: HardwareProfile | None = None,
    include_all: bool = False,
    include_turboquant: bool = True,
) -> Dict[str, str]:
    hw = hw or probe_hardware(".")
    asset_map = _asset_urls(hw.os_name, hw.cpu.arch)
    packs = list(asset_map.keys()) if include_all else [
        p for p in required_backends(hw, include_turboquant=include_turboquant) if p in asset_map
    ]
    results: Dict[str, str] = {}
    srv_name = "llama-server.exe" if hw.os_name == "Windows" else "llama-server"

    for pack in packs:
        if pack == "turboquant" and hw.os_name == "Windows" and not any(g.vendor == "nvidia" for g in hw.gpus):
            if not include_all:
                results[pack] = "skipped (Windows prebuilt turboquant requires NVIDIA CUDA)"
                continue
        dst = BIN_DIR / pack
        marker = dst / ".fit_complete"
        has_cudart = pack not in ("llama_cuda", "turboquant") or any(dst.rglob("cudart*")) or any(dst.rglob("libcudart*"))
        if dst.exists() and any(dst.rglob(srv_name)) and (marker.exists() or has_cudart):
            results[pack] = f"already_installed ({dst})"
            continue
        urls = asset_map.get(pack, [])
        try:
            for u in urls:
                _download_and_extract(u, dst)
            marker.write_text(TURBOQUANT_TAG if pack == "turboquant" else LLAMA_TAG, encoding="utf-8")
            results[pack] = f"installed -> {dst}"
        except Exception as exc:
            results[pack] = f"error: {exc}"
    return results


def build_ik_llama(hw: HardwareProfile | None = None) -> str:
    hw = hw or probe_hardware(".")
    if not (shutil.which("git") and shutil.which("cmake")):
        return "skipped (git and cmake required to build ik_llama.cpp)"
    src_dir = ROOT_DIR / "build" / "ik_llama_src"
    bld_dir = ROOT_DIR / "build" / "ik_llama"
    out_dir = BIN_DIR / "ik_llama"
    srv_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    if any(out_dir.rglob(srv_name)):
        return f"already_installed ({out_dir})"

    try:
        if not src_dir.exists():
            src_dir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--depth", "1", IK_LLAMA_REPO, str(src_dir)], check=True)
        cmake_args = ["cmake", "-S", str(src_dir), "-B", str(bld_dir), "-DCMAKE_BUILD_TYPE=Release"]
        if shutil.which("ninja"):
            cmake_args.extend(["-G", "Ninja"])
        has_nv = any(g.vendor == "nvidia" and g.device_type == "discrete" for g in hw.gpus) and shutil.which("nvcc")
        if has_nv:
            cmake_args.append("-DGGML_CUDA=ON")
        subprocess.run(cmake_args, check=True)
        subprocess.run(
            ["cmake", "--build", str(bld_dir), "--config", "Release", "--target", "llama-server", "llama-quantize", "-j"],
            check=True,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in bld_dir.rglob("*"):
            if p.is_file() and p.name in (srv_name, "llama-quantize.exe", "llama-quantize", "server.exe", "server"):
                shutil.copy2(p, out_dir / p.name)
            elif p.is_file() and p.suffix.lower() in (".dll", ".so", ".dylib"):
                shutil.copy2(p, out_dir / p.name)
        return f"built -> {out_dir}"
    except Exception as exc:
        return f"error: {exc}"


def build_cpp_tools() -> Dict[str, str]:
    src = CPP_DIR / "fit_probe.cpp"
    if not src.exists():
        return {"cpp": "skipped (fit_probe.cpp missing)"}
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if os.name == "nt" else ""
    dst = BIN_DIR / f"fit_probe{ext}"

    for cc in ("clang++", "g++"):
        if shutil.which(cc):
            cmd = [cc, "-std=c++20", "-O3", "-pthread"]
            if os.name == "nt":
                cmd.append("-static")
            cmd.extend([str(src), "-o", str(dst)])
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                return {"cpp": f"built -> {dst.name} ({cc}) in {BIN_DIR}"}
    if os.name == "nt" and shutil.which("cl"):
        proc = subprocess.run(
            ["cl", "/std:c++20", "/O2", "/EHsc", str(src), f"/Fe:{dst}"],
            cwd=str(BIN_DIR),
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return {"cpp": f"built -> {dst.name} (cl) in {BIN_DIR}"}
    return {"cpp": "skipped (no C++20 compiler found on PATH)"}


def build_rust_tools() -> Dict[str, str]:
    if not shutil.which("cargo"):
        return {"rust": "skipped (cargo not found on PATH)"}
    if not (RUST_DIR / "Cargo.toml").exists():
        return {"rust": f"error: Cargo.toml missing in {RUST_DIR}"}

    target_triple = None
    proc = subprocess.run(
        ["cargo", "build", "--release"],
        cwd=str(RUST_DIR),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and os.name == "nt" and ("-lgcc" in proc.stderr or "gnullvm" in proc.stderr):
        target_triple = "x86_64-pc-windows-gnullvm"
        if shutil.which("rustup"):
            subprocess.run(["rustup", "target", "add", target_triple], capture_output=True, text=True)
        proc = subprocess.run(
            ["cargo", "build", "--release", "--target", target_triple],
            cwd=str(RUST_DIR),
            capture_output=True,
            text=True,
        )

    if proc.returncode != 0:
        return {"rust": f"error: cargo build failed:\n{proc.stderr.strip()}"}

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if os.name == "nt" else ""
    rel_dir = (RUST_DIR / "target" / target_triple / "release") if target_triple else (RUST_DIR / "target" / "release")
    built = []
    for tool in ("fit_nvme", "fit_sysmon", "fit_grep"):
        src = rel_dir / f"{tool}{ext}"
        if src.exists():
            dst = BIN_DIR / f"{tool}{ext}"
            shutil.copy2(src, dst)
            built.append(dst.name)
    return {"rust": f"built -> {', '.join(built)} in {BIN_DIR}"}


def setup_all(include_all_runtimes: bool = False, include_ik_llama: bool = False) -> Dict[str, str]:
    hw = probe_hardware(".")
    out = build_cpp_tools()
    out.update(build_rust_tools())
    out.update(sync_runtimes(hw=hw, include_all=include_all_runtimes))
    if include_ik_llama:
        out["ik_llama"] = build_ik_llama(hw=hw)
    return out
