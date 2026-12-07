"""Host CPU, RAM, GPU, NPU, storage, and toolchain detection."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional


class HardwareTier(str, Enum):
    DGPU_LOW_VRAM = "dgpu_low_vram"
    DGPU_HIGH_VRAM = "dgpu_high_vram"
    IGPU_UMA = "igpu_uma"
    CPU_RAM_ONLY = "cpu_ram_only"


@dataclass
class GpuDevice:
    name: str
    vendor: str
    device_type: str  # discrete | integrated | virtual | unknown
    vram_mb: int
    api_backends: List[str] = field(default_factory=list)
    uma: bool = False


@dataclass
class CpuInfo:
    name: str
    arch: str
    physical_cores: int
    logical_cores: int
    isa_flags: List[str] = field(default_factory=list)
    mem_bandwidth_gbs: float = 0.0
    optimal_decode_threads: int = 0
    decode_cpu_mask: str = ""
    batch_cpu_mask: str = ""


@dataclass
class StorageInfo:
    path: str
    free_gb: float
    bus_type: str  # NVMe | SSD | HDD | Unknown


@dataclass
class HardwareProfile:
    os_name: str
    cpu: CpuInfo
    ram_total_gb: float
    ram_available_gb: float
    gpus: List[GpuDevice]
    has_npu: bool
    npu_name: str
    storage: StorageInfo
    tier: HardwareTier
    toolchains: dict[str, Optional[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["tier"] = self.tier.value
        return data

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


def _run_powershell(script: str, timeout: int = 8) -> str:
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.stdout.strip()
    except Exception:
        return ""


def _probe_ram_windows() -> tuple[float, float]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    gb = 1024 ** 3
    return round(stat.ullTotalPhys / gb, 2), round(stat.ullAvailPhys / gb, 2)


def _probe_ram_posix() -> tuple[float, float]:
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        vals = {}
        for line in meminfo.splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                kb = int(parts[1].strip().split()[0])
                vals[parts[0]] = kb / (1024 * 1024)
        total = round(vals.get("MemTotal", 0.0), 2)
        avail = round(vals.get("MemAvailable", total * 0.5), 2)
        return total, avail
    except Exception:
        return 0.0, 0.0


def _infer_isa_windows(cpu_name: str) -> List[str]:
    flags: List[str] = []
    pf_avx2 = 40
    pf_avx512f = 41
    k32 = ctypes.windll.kernel32
    try:
        if k32.IsProcessorFeaturePresent(pf_avx2):
            flags.append("avx2")
        if k32.IsProcessorFeaturePresent(pf_avx512f):
            flags.append("avx512f")
    except Exception:
        pass

    lower = cpu_name.lower()
    if any(tag in lower for tag in ("core(tm) ultra", "12th", "13th", "14th")):
        if "avx2" not in flags:
            flags.append("avx2")
        flags.append("avx_vnni")
    if "ryzen" in lower and (re.search(r"\b[789]\d{3}", lower) or "ai " in lower):
        if "avx2" not in flags:
            flags.append("avx2")
        if "avx512f" not in flags:
            flags.append("avx512f")
        flags.append("avx512_vnni")
    if "xeon" in lower and any(gen in lower for gen in ("4th", "5th", "emerald", "sapphire")):
        flags.append("amx")
    return sorted(set(flags))


def _probe_cpu() -> CpuInfo:
    sys_name = platform.system()
    arch = platform.machine().lower()
    logical = os.cpu_count() or 4
    physical = max(1, logical // 2)
    name = platform.processor() or arch
    isa: List[str] = []
    mem_bw_gbs = 0.0
    opt_decode_threads = 0
    decode_mask = ""
    batch_mask = ""

    if sys_name == "Windows":
        out = _run_powershell(
            "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress"
        )
        if out:
            try:
                raw = json.loads(out)
                if isinstance(raw, list):
                    raw = raw[0]
                name = str(raw.get("Name", name)).strip()
                physical = int(raw.get("NumberOfCores", physical))
                logical = int(raw.get("NumberOfLogicalProcessors", logical))
            except Exception:
                pass
        isa = _infer_isa_windows(name)
    elif sys_name == "Darwin":
        try:
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=3).stdout.strip() or name
            phys_s = subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True, timeout=3).stdout.strip()
            if phys_s.isdigit():
                physical = int(phys_s)
        except Exception:
            pass
        if "arm" in arch or "aarch64" in arch:
            isa.append("asimd")
    else:
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            cores_seen = set()
            cur_phys = "0"
            for line in cpuinfo.splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    name = line.split(":", 1)[1].strip()
                elif line.lower().startswith("physical id") and ":" in line:
                    cur_phys = line.split(":", 1)[1].strip()
                elif line.lower().startswith("core id") and ":" in line:
                    cores_seen.add((cur_phys, line.split(":", 1)[1].strip()))
                elif line.lower().startswith("flags") and ":" in line and not isa:
                    raw_flags = set(line.split(":", 1)[1].split())
                    for key in ("avx2", "avx_vnni", "avx512f", "avx512_vnni", "amx_bf16", "amx_int8", "asimd"):
                        if key in raw_flags:
                            isa.append("amx" if key.startswith("amx") else key)
            if cores_seen:
                physical = len(cores_seen)
        except Exception:
            pass

    probe_name = "fit_probe.exe" if sys_name == "Windows" else "fit_probe"
    probe_bin = Path(__file__).resolve().parent.parent / "bin" / probe_name
    if probe_bin.exists():
        try:
            pout = subprocess.run([str(probe_bin)], capture_output=True, text=True, timeout=4).stdout.strip()
            if pout:
                pdata = json.loads(pout)
                physical = int(pdata.get("physical_cores") or physical)
                logical = int(pdata.get("logical_cores") or logical)
                if pdata.get("isa"):
                    isa = list(set(isa) | set(pdata["isa"]))
                mem_bw_gbs = float(pdata.get("mem_bw_gbs") or 0.0)
                opt_decode_threads = int(pdata.get("optimal_decode_threads") or 0)
                decode_mask = str(pdata.get("decode_cpu_mask") or "")
                batch_mask = str(pdata.get("batch_cpu_mask") or "")
        except Exception:
            pass

    return CpuInfo(
        name=name,
        arch=arch,
        physical_cores=physical,
        logical_cores=logical,
        isa_flags=sorted(set(isa)),
        mem_bandwidth_gbs=mem_bw_gbs,
        optimal_decode_threads=opt_decode_threads,
        decode_cpu_mask=decode_mask,
        batch_cpu_mask=batch_mask,
    )


def _query_win_registry_vram_mb() -> dict[str, int]:
    """Read 64-bit DXGK HardwareInformation.qwMemorySize to avoid WMI's 4 GB 32-bit cap."""
    out: dict[str, int] = {}
    if platform.system() != "Windows":
        return out
    try:
        import winreg

        cls_path = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, cls_path) as root:
            idx = 0
            while True:
                try:
                    sub = winreg.EnumKey(root, idx)
                    idx += 1
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub) as sk:
                        desc, _ = winreg.QueryValueEx(sk, "DriverDesc")
                        qw, _ = winreg.QueryValueEx(sk, "HardwareInformation.qwMemorySize")
                        if isinstance(qw, int) and qw > 0:
                            key = str(desc).strip().lower()
                            out[key] = max(out.get(key, 0), qw // (1024 * 1024))
                except OSError:
                    continue
    except Exception:
        pass
    return out


def _query_nvidia_smi_vram_mb() -> dict[str, int]:
    out: dict[str, int] = {}
    if not shutil.which("nvidia-smi"):
        return out
    try:
        raw = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        for line in raw.splitlines():
            if "," not in line:
                continue
            name, mem = [x.strip() for x in line.split(",", 1)]
            if mem.isdigit():
                out[name.lower()] = int(mem)
    except Exception:
        pass
    return out


def _probe_gpus_windows(ram_total_gb: float) -> tuple[List[GpuDevice], bool, str]:
    gpus: List[GpuDevice] = []
    has_npu = False
    npu_name = ""

    vulkan_devices: dict[str, str] = {}
    if shutil.which("vulkaninfo"):
        try:
            vout = subprocess.run(
                ["vulkaninfo", "--summary"],
                capture_output=True,
                text=True,
                timeout=6,
            ).stdout
            cur_type = ""
            for line in vout.splitlines():
                s = line.strip()
                if s.startswith("deviceType"):
                    cur_type = s.split("=", 1)[1].strip()
                elif s.startswith("deviceName"):
                    cur_name = s.split("=", 1)[1].strip()
                    vulkan_devices[cur_name.lower()] = cur_type
        except Exception:
            pass

    reg_vram = _query_win_registry_vram_mb()
    nv_vram = _query_nvidia_smi_vram_mb()

    out = _run_powershell(
        "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,PNPDeviceID | ConvertTo-Json -Compress"
    )
    if out:
        try:
            items = json.loads(out)
            if isinstance(items, dict):
                items = [items]
            for item in items:
                name = str(item.get("Name", "Unknown GPU")).strip()
                lname = name.lower()
                raw_ram = int(item.get("AdapterRAM") or 0)
                if raw_ram < 0:
                    raw_ram &= 0xFFFFFFFF
                vram_mb = raw_ram // (1024 * 1024)
                if lname in reg_vram:
                    vram_mb = max(vram_mb, reg_vram[lname])
                else:
                    for k, mb in reg_vram.items():
                        if k in lname or lname in k:
                            vram_mb = max(vram_mb, mb)
                for k, mb in nv_vram.items():
                    if k in lname or lname in k:
                        vram_mb = max(vram_mb, mb)

                vendor = "unknown"
                if "nvidia" in lname:
                    vendor = "nvidia"
                elif "intel" in lname:
                    vendor = "intel"
                elif "amd" in lname or "radeon" in lname:
                    vendor = "amd"

                vk_type = vulkan_devices.get(lname, "")
                if not vk_type and vulkan_devices:
                    for k, vt in vulkan_devices.items():
                        if k in lname or lname in k:
                            vk_type = vt
                            break
                is_igpu = (
                    "INTEGRATED_GPU" in vk_type
                    or (vendor == "intel" and "arc(tm) graphics" in lname and not any(t in lname for t in ("a3", "a5", "a7", "b5")))
                    or ("uhd" in lname)
                    or ("iris" in lname)
                    or ("radeon(tm) graphics" in lname)
                )
                dev_type = "integrated" if is_igpu else ("virtual" if "microsoft" in lname or "parsec" in lname else "discrete")
                if dev_type == "virtual":
                    continue

                backends: List[str] = []
                if vk_type or (not vulkan_devices and shutil.which("vulkaninfo")):
                    backends.append("vulkan")
                if vendor == "nvidia":
                    backends.append("cuda")
                elif vendor == "amd":
                    backends.append("rocm")
                elif vendor == "intel":
                    backends.extend(["openvino", "sycl"])

                uma = dev_type == "integrated"
                if uma and ram_total_gb > 0:
                    vram_mb = max(vram_mb, int(ram_total_gb * 1024 * 0.5))

                gpus.append(
                    GpuDevice(
                        name=name,
                        vendor=vendor,
                        device_type=dev_type,
                        vram_mb=vram_mb,
                        api_backends=sorted(set(backends)),
                        uma=uma,
                    )
                )
        except Exception:
            pass

    npu_out = _run_powershell(
        "Get-CimInstance Win32_PnPEntity | Where-Object { $_.Name -match '\\bNPU\\b|AI Boost|NPU Compute|XDNA' } | Select-Object -First 1 -ExpandProperty Name"
    )
    if npu_out:
        has_npu = True
        npu_name = npu_out.strip()

    return gpus, has_npu, npu_name


def _probe_storage(target_path: str) -> StorageInfo:
    resolved = Path(target_path).resolve()
    probe_dir = resolved if resolved.is_dir() else resolved.parent
    if not probe_dir.exists():
        probe_dir = Path(".").resolve()
    usage = shutil.disk_usage(probe_dir)
    free_gb = round(usage.free / (1024 ** 3), 2)
    bus = "Unknown"
    sys_name = platform.system()
    if sys_name == "Windows":
        drive_letter = probe_dir.drive.rstrip(":")
        out = _run_powershell(
            f"$p = Get-Partition -DriveLetter '{drive_letter}' -ErrorAction SilentlyContinue; "
            "$d = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq $p.DiskNumber } | Select-Object -First 1 MediaType,BusType; "
            "if ($d) { \"$($d.BusType)|$($d.MediaType)\" }"
        )
        if out:
            if "NVMe" in out:
                bus = "NVMe"
            elif "SSD" in out:
                bus = "SSD"
            elif "HDD" in out:
                bus = "HDD"
    elif sys_name == "Linux":
        try:
            best_mp = ""
            best_dev = ""
            probe_s = str(probe_dir)
            for line in Path("/proc/mounts").read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].startswith("/dev/"):
                    mp = parts[1]
                    if probe_s == mp or probe_s.startswith(mp.rstrip("/") + "/") or mp == "/":
                        if len(mp) > len(best_mp):
                            best_mp = mp
                            best_dev = os.path.realpath(parts[0])
            bname = Path(best_dev).name
            if bname.startswith("nvme"):
                bus = "NVMe"
            elif bname:
                base_blk = re.sub(r"p?\d+$", "", bname)
                rot_path = Path(f"/sys/block/{base_blk}/queue/rotational")
                if rot_path.exists():
                    bus = "HDD" if rot_path.read_text().strip() == "1" else "SSD"
        except Exception:
            pass
    elif sys_name == "Darwin":
        try:
            out = subprocess.run(["diskutil", "info", str(probe_dir)], capture_output=True, text=True, timeout=4).stdout
            low = out.lower()
            if "nvme" in low or "apple fabric" in low:
                bus = "NVMe"
            elif "solid state" in low:
                bus = "SSD"
            elif "rotational" in low:
                bus = "HDD"
        except Exception:
            pass
    return StorageInfo(path=str(resolved), free_gb=free_gb, bus_type=bus)


def _probe_toolchains() -> dict[str, Optional[str]]:
    tools = ["git", "python", "pip", "cmake", "ninja", "cl", "clang", "gcc", "g++", "cargo", "nvcc", "vulkaninfo"]
    found: dict[str, Optional[str]] = {t: shutil.which(t) for t in tools}
    if platform.system() == "Windows" and not found["cl"]:
        vs_base = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")
        if vs_base.exists():
            found["vs2022_vcvars64"] = str(vs_base)
    return found


def classify_tier(gpus: List[GpuDevice]) -> HardwareTier:
    discrete = [g for g in gpus if g.device_type == "discrete"]
    if discrete:
        max_vram = max(g.vram_mb for g in discrete)
        return HardwareTier.DGPU_HIGH_VRAM if max_vram >= 15360 else HardwareTier.DGPU_LOW_VRAM
    if any(g.device_type == "integrated" for g in gpus):
        return HardwareTier.IGPU_UMA
    return HardwareTier.CPU_RAM_ONLY


def _probe_gpus_posix(ram_total_gb: float) -> tuple[List[GpuDevice], bool, str]:
    gpus: List[GpuDevice] = []
    for name, mb in _query_nvidia_smi_vram_mb().items():
        backends = ["cuda"] + (["vulkan"] if shutil.which("vulkaninfo") else [])
        gpus.append(GpuDevice(name=name.title(), vendor="nvidia", device_type="discrete", vram_mb=mb, api_backends=backends, uma=False))

    if not gpus and platform.system() == "Darwin":
        gpus.append(
            GpuDevice(
                name="Apple Silicon GPU",
                vendor="apple",
                device_type="integrated",
                vram_mb=max(4096, int(ram_total_gb * 1024 * 0.75)),
                api_backends=["metal"],
                uma=True,
            )
        )
    elif not gpus and shutil.which("vulkaninfo"):
        try:
            vout = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=6).stdout
            cur_type = ""
            for line in vout.splitlines():
                s = line.strip()
                if s.startswith("deviceType"):
                    cur_type = s.split("=", 1)[1].strip()
                elif s.startswith("deviceName"):
                    cur_name = s.split("=", 1)[1].strip()
                    if "llvmpipe" in cur_name.lower():
                        continue
                    is_igpu = "INTEGRATED" in cur_type
                    lname = cur_name.lower()
                    vendor = "amd" if ("amd" in lname or "radeon" in lname) else ("intel" if "intel" in lname else "unknown")
                    backends = ["vulkan"] + (["rocm"] if vendor == "amd" and not is_igpu else [])
                    vmb = int(ram_total_gb * 1024 * 0.5) if is_igpu else 8192
                    gpus.append(GpuDevice(name=cur_name, vendor=vendor, device_type="integrated" if is_igpu else "discrete", vram_mb=vmb, api_backends=backends, uma=is_igpu))
        except Exception:
            pass
    return gpus, False, ""


def probe_hardware(workspace_path: str = ".") -> HardwareProfile:
    os_name = platform.system()
    if os_name == "Windows":
        ram_total, ram_avail = _probe_ram_windows()
        gpus, has_npu, npu_name = _probe_gpus_windows(ram_total)
    else:
        ram_total, ram_avail = _probe_ram_posix()
        gpus, has_npu, npu_name = _probe_gpus_posix(ram_total)

    return HardwareProfile(
        os_name=os_name,
        cpu=_probe_cpu(),
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        gpus=gpus,
        has_npu=has_npu,
        npu_name=npu_name,
        storage=_probe_storage(workspace_path),
        tier=classify_tier(gpus),
        toolchains=_probe_toolchains(),
    )
