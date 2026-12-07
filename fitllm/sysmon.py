"""Console system & process monitor fallback (used if fit_sysmon is not built)."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wt.DWORD), ("dwHighDateTime", wt.DWORD)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD),
        ("dwMemoryLoad", wt.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _ft_to_int(ft: FILETIME) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def _get_sys_times() -> Tuple[int, int, int]:
    if os.name != "nt":
        try:
            line = Path("/proc/stat").read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            nums = [int(x) for x in line.split()[1:]]
            if len(nums) >= 4:
                idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
                total = sum(nums)
                return idle, total, 0
        except Exception:
            pass
        return 0, 1, 0
    idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    return _ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user)


def _get_ram_info() -> Tuple[float, float, float]:
    if os.name != "nt":
        try:
            vals: Dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    vals[k.strip()] = int(v.strip().split()[0])
            tot = vals.get("MemTotal", 0) / (1024 * 1024)
            avail = vals.get("MemAvailable", 0) / (1024 * 1024)
            used = max(0.0, tot - avail)
            pct = (used / tot * 100.0) if tot > 0 else 0.0
            return used, tot, pct
        except Exception:
            return 0.0, 0.0, 0.0
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    gb = 1024 ** 3
    total = st.ullTotalPhys / gb
    avail = st.ullAvailPhys / gb
    return total - avail, total, float(st.dwMemoryLoad)


def _get_proc_stats(pid: int) -> Optional[Tuple[int, float, int, int]]:
    if os.name != "nt":
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
            fields = stat[stat.rfind(")") + 2 :].split()
            cpu_ticks = int(fields[11]) + int(fields[12])
            ram_gb = (int(fields[21]) * 4096) / (1024 ** 3)
            r_b, w_b = 0, 0
            io_p = Path(f"/proc/{pid}/io")
            if io_p.exists():
                for line in io_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("read_bytes:"):
                        r_b = int(line.split(":", 1)[1].strip())
                    elif line.startswith("write_bytes:"):
                        w_b = int(line.split(":", 1)[1].strip())
            return cpu_ticks, ram_gb, r_b, w_b
        except Exception:
            return None
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    h = k32.OpenProcess(0x0400 | 0x0010, False, pid)
    if not h:
        h = k32.OpenProcess(0x1000, False, pid)
    if not h:
        return None
    try:
        c_ft, e_ft, k_ft, u_ft = FILETIME(), FILETIME(), FILETIME(), FILETIME()
        cpu_ticks = 0
        if k32.GetProcessTimes(h, ctypes.byref(c_ft), ctypes.byref(e_ft), ctypes.byref(k_ft), ctypes.byref(u_ft)):
            cpu_ticks = _ft_to_int(k_ft) + _ft_to_int(u_ft)

        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        ram_bytes = 0
        if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            ram_bytes = max(pmc.WorkingSetSize, pmc.PrivateUsage)

        io = IO_COUNTERS()
        r_b, w_b = 0, 0
        if k32.GetProcessIoCounters(h, ctypes.byref(io)):
            r_b = io.ReadTransferCount
            w_b = io.WriteTransferCount
        return cpu_ticks, ram_bytes / (1024 ** 3), r_b, w_b
    finally:
        k32.CloseHandle(h)


def _poll_disk_and_gpu_ps() -> Tuple[float, float, float, float]:
    if os.name != "nt":
        return 0.0, 0.0, 0.0, 0.0
    script = (
        "$d = Get-Counter '\\PhysicalDisk(_Total)\\Disk Read Bytes/sec','\\PhysicalDisk(_Total)\\Disk Write Bytes/sec','\\PhysicalDisk(_Total)\\% Disk Time' -ErrorAction SilentlyContinue; "
        "$g = (Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object -Property CookedValue -Sum; "
        "$vals = @($d.CounterSamples | ForEach-Object { [math]::Round($_.CookedValue, 2) }); "
        "$gpu = if ($g) { [math]::Round([math]::Min(100, $g.Sum), 1) } else { 0 }; "
        "Write-Output (\"$($vals[0])|$($vals[1])|$($vals[2])|$gpu\")"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout.strip()
        parts = out.split("|")
        if len(parts) == 4:
            return (
                float(parts[0]) / (1024 * 1024),
                float(parts[1]) / (1024 * 1024),
                min(100.0, float(parts[2])),
                float(parts[3]),
            )
    except Exception:
        pass
    return 0.0, 0.0, 0.0, 0.0


def _bar(pct: float, width: int = 20) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round((pct / 100.0) * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def _enable_vt() -> None:
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            h = k32.GetStdHandle(-11)
            m = ctypes.c_ulong()
            if k32.GetConsoleMode(h, ctypes.byref(m)):
                k32.SetConsoleMode(h, m.value | 0x0004)
        except Exception:
            pass


def _query_server_status(port: int) -> str:
    if port <= 0:
        return "n/a"
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.8) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
            return str(d.get("status", "ok"))
    except Exception:
        return "starting/offline"


def run_monitor(pids: List[int], model_name: str, port: int = 8080, interval_s: float = 1.0, once: bool = False) -> int:
    _enable_vt()
    if os.name == "nt":
        os.system("title fitllm System Monitor")
        os.system("mode con: cols=78 lines=22")

    n_cores = os.cpu_count() or 1
    prev_idle, prev_kern, prev_user = _get_sys_times()
    prev_proc_cpu: Dict[int, int] = {}
    prev_proc_io: Dict[int, Tuple[int, int]] = {}
    prev_t = time.perf_counter()

    for p in pids:
        st = _get_proc_stats(p)
        if st:
            prev_proc_cpu[p] = st[0]
            prev_proc_io[p] = (st[2], st[3])

    try:
        while True:
            time.sleep(interval_s)
            now_t = time.perf_counter()
            dt = max(0.1, now_t - prev_t)
            prev_t = now_t

            idle, kern, user = _get_sys_times()
            d_idle = max(0, idle - prev_idle)
            d_tot = max(1, (kern - prev_kern) + (user - prev_user))
            prev_idle, prev_kern, prev_user = idle, kern, user
            sys_cpu_pct = max(0.0, min(100.0, (1.0 - d_idle / d_tot) * 100.0))

            ram_used, ram_total, ram_pct = _get_ram_info()
            disk_r_mb, disk_w_mb, disk_pct, gpu_pct = _poll_disk_and_gpu_ps()

            mod_cpu_pct = 0.0
            mod_ram_gb = 0.0
            mod_io_r_mbs = 0.0
            mod_io_w_mbs = 0.0
            alive_pids = 0

            for p in pids:
                st = _get_proc_stats(p)
                if not st:
                    continue
                alive_pids += 1
                cpu_t, p_ram_gb, r_b, w_b = st
                mod_ram_gb += p_ram_gb
                if p in prev_proc_cpu:
                    d_cpu = max(0, cpu_t - prev_proc_cpu[p])
                    ticks_per_sec = 1e7 if os.name == "nt" else 100.0
                    mod_cpu_pct += (d_cpu / (dt * ticks_per_sec * n_cores)) * 100.0
                if p in prev_proc_io:
                    pr, pw = prev_proc_io[p]
                    mod_io_r_mbs += max(0, r_b - pr) / (dt * 1024 * 1024)
                    mod_io_w_mbs += max(0, w_b - pw) / (dt * 1024 * 1024)
                prev_proc_cpu[p] = cpu_t
                prev_proc_io[p] = (r_b, w_b)

            mod_ram_pct = (mod_ram_gb / max(0.1, ram_total)) * 100.0
            srv_status = _query_server_status(port)

            lines = [
                "\x1b[2J\x1b[H",
                f"\x1b[36m=== fitllm System Monitor ===\x1b[0m  [{time.strftime('%H:%M:%S')}]",
                f"Model : \x1b[1m{model_name}\x1b[0m | API :{port} ({srv_status}) | Procs: {alive_pids}/{len(pids)}",
                "",
                "\x1b[33m--- TOTAL PC LOAD ---\x1b[0m",
                f"CPU   : {_bar(sys_cpu_pct)} {sys_cpu_pct:5.1f}%  ({n_cores} threads)",
                f"RAM   : {_bar(ram_pct)} {ram_pct:5.1f}%  ({ram_used:5.2f} / {ram_total:5.2f} GB)",
                f"iGPU  : {_bar(gpu_pct)} {gpu_pct:5.1f}%",
                f"Disk  : {_bar(disk_pct)} {disk_pct:5.1f}%  (R {disk_r_mb:5.1f} MB/s | W {disk_w_mb:5.1f} MB/s)",
                "",
                "\x1b[32m--- MODEL SHARE ---\x1b[0m",
                f"CPU   : {_bar(mod_cpu_pct)} {mod_cpu_pct:5.1f}%",
                f"RAM   : {_bar(mod_ram_pct)} {mod_ram_pct:5.1f}%  ({mod_ram_gb:5.2f} / {ram_total:5.2f} GB)",
                f"DiskIO: R {mod_io_r_mbs:5.1f} MB/s | W {mod_io_w_mbs:5.1f} MB/s",
                "",
                "\x1b[2mCtrl+C to close monitor window.\x1b[0m",
            ]
            sys.stdout.write("\n".join(lines))
            sys.stdout.flush()

            if once:
                break
            if pids and alive_pids == 0:
                print("\n[sysmon] Watched model process exited.")
                time.sleep(2)
                break
    except KeyboardInterrupt:
        return 0
    return 0


def spawn_monitor_window(pids: List[int], model_name: str, port: int = 8080) -> Optional[subprocess.Popen]:
    pid_args = [str(p) for p in pids if p > 0]
    exe_name = "fit_sysmon.exe" if os.name == "nt" else "fit_sysmon"
    rust_sysmon = Path(__file__).resolve().parent.parent / "bin" / exe_name
    if rust_sysmon.exists():
        cmd = [str(rust_sysmon), "--model", model_name, "--port", str(port)]
    else:
        cmd = [sys.executable, "-m", "fitllm.sysmon", "--model", model_name, "--port", str(port)]
    if pid_args:
        cmd.extend(["--pids", *pid_args])
    flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
    return subprocess.Popen(cmd, creationflags=flags)


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="fitllm-sysmon")
    p.add_argument("--pids", nargs="*", type=int, default=[])
    p.add_argument("--model", default="local-model")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--once", action="store_true")
    args = p.parse_args(argv)
    return run_monitor(args.pids, args.model, port=args.port, interval_s=args.interval, once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())
