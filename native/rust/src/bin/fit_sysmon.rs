use std::collections::HashMap;
use std::env;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Default)]
struct SysCpuSample {
    idle: u64,
    total: u64,
}

#[derive(Clone, Copy, Default)]
struct ProcSample {
    cpu_ticks: u64, // 100ns units on Windows, ms/ns normalized on Unix
    ram_bytes: u64,
    io_read: u64,
    io_write: u64,
}

#[derive(Clone, Copy, Default)]
struct IoRateSample {
    disk_read_mbs: f64,
    disk_write_mbs: f64,
    disk_pct: f64,
    gpu_pct: f64,
}

#[cfg(windows)]
mod plat {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_ext_virtual: u64,
    }

    #[repr(C)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged: usize,
        quota_paged: usize,
        quota_peak_non_paged: usize,
        quota_non_paged: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_ops: u64,
        write_ops: u64,
        other_ops: u64,
        read_bytes: u64,
        write_bytes: u64,
        other_bytes: u64,
    }

    #[repr(C)]
    struct PdhFmtCounterValue {
        c_status: u32,
        double_value: f64,
    }

    #[repr(C)]
    struct PdhFmtCounterValueItemW {
        sz_name: *mut u16,
        fmt_value: PdhFmtCounterValue,
    }

    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const PROCESS_QUERY_INFORMATION: u32 = 0x0400;
    const PROCESS_VM_READ: u32 = 0x0010;
    const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
    const PDH_MORE_DATA: u32 = 0x8000_07D2;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;

    type K32GetProcessMemoryInfoFn =
        unsafe extern "system" fn(isize, *mut ProcessMemoryCountersEx, u32) -> i32;
    type PdhOpenQueryWFn = unsafe extern "system" fn(*const u16, usize, *mut isize) -> u32;
    type PdhAddEnglishCounterWFn =
        unsafe extern "system" fn(isize, *const u16, usize, *mut isize) -> u32;
    type PdhCollectQueryDataFn = unsafe extern "system" fn(isize) -> u32;
    type PdhGetFormattedCounterValueFn =
        unsafe extern "system" fn(isize, u32, *mut u32, *mut PdhFmtCounterValue) -> u32;
    type PdhGetFormattedCounterArrayWFn =
        unsafe extern "system" fn(isize, u32, *mut u32, *mut u32, *mut PdhFmtCounterValueItemW) -> u32;
    type PdhCloseQueryFn = unsafe extern "system" fn(isize) -> u32;

    extern "system" {
        fn GetSystemTimes(
            idle: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> isize;
        fn CloseHandle(h: isize) -> i32;
        fn GetProcessTimes(
            h: isize,
            c: *mut FileTime,
            e: *mut FileTime,
            k: *mut FileTime,
            u: *mut FileTime,
        ) -> i32;
        fn GetProcessIoCounters(h: isize, io: *mut IoCounters) -> i32;
        fn GetStdHandle(n: u32) -> isize;
        fn GetConsoleMode(h: isize, mode: *mut u32) -> i32;
        fn SetConsoleMode(h: isize, mode: u32) -> i32;
        fn SetConsoleTitleW(title: *const u16) -> i32;
        fn GetModuleHandleA(name: *const u8) -> isize;
        fn LoadLibraryA(name: *const u8) -> isize;
        fn GetProcAddress(h: isize, name: *const u8) -> *const c_void;
    }

    fn ft_u64(ft: FileTime) -> u64 {
        ((ft.high as u64) << 32) | (ft.low as u64)
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn setup_console(title: &str) {
        unsafe {
            let h = GetStdHandle(STD_OUTPUT_HANDLE);
            let mut mode = 0u32;
            if GetConsoleMode(h, &mut mode) != 0 {
                SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
            }
            let w = to_wide(title);
            SetConsoleTitleW(w.as_ptr());
        }
    }

    pub fn sys_cpu_sample() -> SysCpuSample {
        let mut idle = FileTime::default();
        let mut kern = FileTime::default();
        let mut user = FileTime::default();
        unsafe {
            if GetSystemTimes(&mut idle, &mut kern, &mut user) == 0 {
                return SysCpuSample::default();
            }
        }
        let i = ft_u64(idle);
        let k = ft_u64(kern);
        let u = ft_u64(user);
        SysCpuSample {
            idle: i,
            total: k.saturating_add(u),
        }
    }

    pub fn ram_info_gb() -> (f64, f64, f64) {
        let mut st = unsafe { std::mem::zeroed::<MemoryStatusEx>() };
        st.length = std::mem::size_of::<MemoryStatusEx>() as u32;
        unsafe {
            if GlobalMemoryStatusEx(&mut st) == 0 {
                return (0.0, 0.0, 0.0);
            }
        }
        let gb = (1024u64 * 1024 * 1024) as f64;
        let tot = st.total_phys as f64 / gb;
        let avail = st.avail_phys as f64 / gb;
        ((tot - avail).max(0.0), tot, st.memory_load as f64)
    }

    fn get_mem_info_fn() -> Option<K32GetProcessMemoryInfoFn> {
        unsafe {
            let k32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
            if k32 != 0 {
                let p = GetProcAddress(k32, b"K32GetProcessMemoryInfo\0".as_ptr());
                if !p.is_null() {
                    return Some(std::mem::transmute::<*const c_void, K32GetProcessMemoryInfoFn>(p));
                }
            }
            let psapi = LoadLibraryA(b"psapi.dll\0".as_ptr());
            if psapi != 0 {
                let p = GetProcAddress(psapi, b"GetProcessMemoryInfo\0".as_ptr());
                if !p.is_null() {
                    return Some(std::mem::transmute::<*const c_void, K32GetProcessMemoryInfoFn>(p));
                }
            }
        }
        None
    }

    pub fn proc_sample(pid: u32) -> Option<ProcSample> {
        unsafe {
            let mut h = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, pid);
            if h == 0 {
                h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            }
            if h == 0 {
                return None;
            }
            let mut c = FileTime::default();
            let mut e = FileTime::default();
            let mut k = FileTime::default();
            let mut u = FileTime::default();
            let mut cpu_ticks = 0u64;
            if GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) != 0 {
                cpu_ticks = ft_u64(k).saturating_add(ft_u64(u));
            }
            let mut ram_bytes = 0u64;
            if let Some(mem_fn) = get_mem_info_fn() {
                let mut pmc = std::mem::zeroed::<ProcessMemoryCountersEx>();
                pmc.cb = std::mem::size_of::<ProcessMemoryCountersEx>() as u32;
                if mem_fn(h, &mut pmc, pmc.cb) != 0 {
                    ram_bytes = (pmc.working_set.max(pmc.private_usage)) as u64;
                }
            }
            let mut io = IoCounters::default();
            let mut r_b = 0u64;
            let mut w_b = 0u64;
            if GetProcessIoCounters(h, &mut io) != 0 {
                r_b = io.read_bytes;
                w_b = io.write_bytes;
            }
            CloseHandle(h);
            Some(ProcSample {
                cpu_ticks,
                ram_bytes,
                io_read: r_b,
                io_write: w_b,
            })
        }
    }

    pub struct PdhSampler {
        query: isize,
        c_read: isize,
        c_write: isize,
        c_time: isize,
        c_gpu: isize,
        collect: Option<PdhCollectQueryDataFn>,
        get_val: Option<PdhGetFormattedCounterValueFn>,
        get_arr: Option<PdhGetFormattedCounterArrayWFn>,
        close: Option<PdhCloseQueryFn>,
    }

    impl PdhSampler {
        pub fn new() -> Self {
            let mut s = Self {
                query: 0,
                c_read: 0,
                c_write: 0,
                c_time: 0,
                c_gpu: 0,
                collect: None,
                get_val: None,
                get_arr: None,
                close: None,
            };
            unsafe {
                let pdh = LoadLibraryA(b"pdh.dll\0".as_ptr());
                if pdh == 0 {
                    return s;
                }
                let p_open = GetProcAddress(pdh, b"PdhOpenQueryW\0".as_ptr());
                let p_add = GetProcAddress(pdh, b"PdhAddEnglishCounterW\0".as_ptr());
                let p_col = GetProcAddress(pdh, b"PdhCollectQueryData\0".as_ptr());
                let p_val = GetProcAddress(pdh, b"PdhGetFormattedCounterValue\0".as_ptr());
                let p_arr = GetProcAddress(pdh, b"PdhGetFormattedCounterArrayW\0".as_ptr());
                let p_cls = GetProcAddress(pdh, b"PdhCloseQuery\0".as_ptr());
                if p_open.is_null() || p_add.is_null() || p_col.is_null() || p_val.is_null() {
                    return s;
                }
                let f_open: PdhOpenQueryWFn = std::mem::transmute(p_open);
                let f_add: PdhAddEnglishCounterWFn = std::mem::transmute(p_add);
                let f_col: PdhCollectQueryDataFn = std::mem::transmute(p_col);
                s.collect = Some(f_col);
                s.get_val = Some(std::mem::transmute(p_val));
                if !p_arr.is_null() {
                    s.get_arr = Some(std::mem::transmute(p_arr));
                }
                if !p_cls.is_null() {
                    s.close = Some(std::mem::transmute(p_cls));
                }
                let mut q = 0isize;
                if f_open(ptr::null(), 0, &mut q) == 0 {
                    s.query = q;
                    let w_r = to_wide(r"\PhysicalDisk(_Total)\Disk Read Bytes/sec");
                    let w_w = to_wide(r"\PhysicalDisk(_Total)\Disk Write Bytes/sec");
                    let w_t = to_wide(r"\PhysicalDisk(_Total)\% Disk Time");
                    let w_g = to_wide(r"\GPU Engine(*)\Utilization Percentage");
                    let _ = f_add(q, w_r.as_ptr(), 0, &mut s.c_read);
                    let _ = f_add(q, w_w.as_ptr(), 0, &mut s.c_write);
                    let _ = f_add(q, w_t.as_ptr(), 0, &mut s.c_time);
                    let _ = f_add(q, w_g.as_ptr(), 0, &mut s.c_gpu);
                    let _ = f_col(q);
                }
            }
            s
        }

        pub fn poll(&self) -> IoRateSample {
            let mut out = IoRateSample::default();
            if self.query == 0 {
                return out;
            }
            let Some(f_col) = self.collect else {
                return out;
            };
            let Some(f_val) = self.get_val else {
                return out;
            };
            unsafe {
                if f_col(self.query) != 0 {
                    return out;
                }
                let mut v = PdhFmtCounterValue {
                    c_status: 0,
                    double_value: 0.0,
                };
                if self.c_read != 0 && f_val(self.c_read, PDH_FMT_DOUBLE, ptr::null_mut(), &mut v) == 0 {
                    out.disk_read_mbs = (v.double_value / (1024.0 * 1024.0)).max(0.0);
                }
                if self.c_write != 0 && f_val(self.c_write, PDH_FMT_DOUBLE, ptr::null_mut(), &mut v) == 0 {
                    out.disk_write_mbs = (v.double_value / (1024.0 * 1024.0)).max(0.0);
                }
                if self.c_time != 0 && f_val(self.c_time, PDH_FMT_DOUBLE, ptr::null_mut(), &mut v) == 0 {
                    out.disk_pct = v.double_value.clamp(0.0, 100.0);
                }
                if self.c_gpu != 0 {
                    if let Some(f_arr) = self.get_arr {
                        let mut buf_sz = 0u32;
                        let mut cnt = 0u32;
                        let st = f_arr(self.c_gpu, PDH_FMT_DOUBLE, &mut buf_sz, &mut cnt, ptr::null_mut());
                        if st == PDH_MORE_DATA && buf_sz > 0 {
                            let cap = (buf_sz as usize).div_ceil(std::mem::size_of::<PdhFmtCounterValueItemW>());
                            let mut items: Vec<PdhFmtCounterValueItemW> = Vec::with_capacity(cap + 1);
                            let ptr_items = items.as_mut_ptr();
                            if f_arr(self.c_gpu, PDH_FMT_DOUBLE, &mut buf_sz, &mut cnt, ptr_items) == 0 {
                                let slice = std::slice::from_raw_parts(ptr_items, cnt as usize);
                                let mut sum = 0.0f64;
                                for it in slice {
                                    if it.fmt_value.c_status <= 1 {
                                        sum += it.fmt_value.double_value;
                                    }
                                }
                                out.gpu_pct = sum.clamp(0.0, 100.0);
                            }
                        }
                    }
                }
            }
            out
        }
    }

    impl Drop for PdhSampler {
        fn drop(&mut self) {
            if self.query != 0 {
                if let Some(f_cls) = self.close {
                    unsafe {
                        f_cls(self.query);
                    }
                }
            }
        }
    }

    pub fn proc_ticks_per_sec(n_cores: usize) -> f64 {
        1e7 * (n_cores.max(1) as f64)
    }
}

#[cfg(unix)]
mod plat {
    use super::*;
    use std::fs;

    pub fn setup_console(_title: &str) {}

    pub fn sys_cpu_sample() -> SysCpuSample {
        let Ok(txt) = fs::read_to_string("/proc/stat") else {
            return SysCpuSample::default();
        };
        if let Some(line) = txt.lines().next() {
            let nums: Vec<u64> = line
                .split_whitespace()
                .skip(1)
                .filter_map(|s| s.parse::<u64>().ok())
                .collect();
            if nums.len() >= 4 {
                let idle = nums[3] + nums.get(4).copied().unwrap_or(0);
                let total: u64 = nums.iter().sum();
                return SysCpuSample { idle, total };
            }
        }
        SysCpuSample::default()
    }

    pub fn ram_info_gb() -> (f64, f64, f64) {
        let Ok(txt) = fs::read_to_string("/proc/meminfo") else {
            return (0.0, 0.0, 0.0);
        };
        let mut tot_kb = 0u64;
        let mut avail_kb = 0u64;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                tot_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            }
        }
        let tot = tot_kb as f64 / (1024.0 * 1024.0);
        let avail = avail_kb as f64 / (1024.0 * 1024.0);
        let used = (tot - avail).max(0.0);
        let pct = if tot > 0.0 { (used / tot) * 100.0 } else { 0.0 };
        (used, tot, pct)
    }

    pub fn proc_sample(pid: u32) -> Option<ProcSample> {
        let stat = fs::read_to_string(format!("/proc/{}/stat", pid)).ok()?;
        let rparen = stat.rfind(')')?;
        let fields: Vec<&str> = stat[rparen + 2..].split_whitespace().collect();
        if fields.len() <= 21 {
            return None;
        }
        let utime: u64 = fields[11].parse().unwrap_or(0);
        let stime: u64 = fields[12].parse().unwrap_or(0);
        let rss_pages: u64 = fields[21].parse().unwrap_or(0);
        let mut r_b = 0u64;
        let mut w_b = 0u64;
        if let Ok(io_txt) = fs::read_to_string(format!("/proc/{}/io", pid)) {
            for l in io_txt.lines() {
                if let Some(v) = l.strip_prefix("read_bytes:") {
                    r_b = v.trim().parse().unwrap_or(0);
                } else if let Some(v) = l.strip_prefix("write_bytes:") {
                    w_b = v.trim().parse().unwrap_or(0);
                }
            }
        }
        Some(ProcSample {
            cpu_ticks: utime + stime,
            ram_bytes: rss_pages * 4096,
            io_read: r_b,
            io_write: w_b,
        })
    }

    pub struct PdhSampler {
        prev_r_sectors: std::cell::Cell<u64>,
        prev_w_sectors: std::cell::Cell<u64>,
        prev_io_ms: std::cell::Cell<u64>,
        prev_t: std::cell::Cell<Instant>,
    }

    impl PdhSampler {
        pub fn new() -> Self {
            let (r, w, io_ms) = Self::read_diskstats();
            Self {
                prev_r_sectors: std::cell::Cell::new(r),
                prev_w_sectors: std::cell::Cell::new(w),
                prev_io_ms: std::cell::Cell::new(io_ms),
                prev_t: std::cell::Cell::new(Instant::now()),
            }
        }

        fn read_diskstats() -> (u64, u64, u64) {
            let Ok(txt) = fs::read_to_string("/proc/diskstats") else {
                return (0, 0, 0);
            };
            let mut r = 0u64;
            let mut w = 0u64;
            let mut ms = 0u64;
            for line in txt.lines() {
                let p: Vec<&str> = line.split_whitespace().collect();
                if p.len() >= 13 {
                    let name = p[2];
                    if name.starts_with("nvme") && name.contains('p') {
                        continue;
                    }
                    if name.starts_with("sd") && name.chars().last().is_some_and(|c| c.is_ascii_digit()) {
                        continue;
                    }
                    if name.starts_with("loop") || name.starts_with("ram") {
                        continue;
                    }
                    r += p[5].parse::<u64>().unwrap_or(0);
                    w += p[9].parse::<u64>().unwrap_or(0);
                    ms += p[12].parse::<u64>().unwrap_or(0);
                }
            }
            (r, w, ms)
        }

        pub fn poll(&self) -> IoRateSample {
            let now = Instant::now();
            let dt = now.duration_since(self.prev_t.get()).as_secs_f64().max(0.05);
            self.prev_t.set(now);
            let (r, w, ms) = Self::read_diskstats();
            let dr = r.saturating_sub(self.prev_r_sectors.replace(r)) as f64 * 512.0;
            let dw = w.saturating_sub(self.prev_w_sectors.replace(w)) as f64 * 512.0;
            let dms = ms.saturating_sub(self.prev_io_ms.replace(ms)) as f64;
            IoRateSample {
                disk_read_mbs: dr / (dt * 1024.0 * 1024.0),
                disk_write_mbs: dw / (dt * 1024.0 * 1024.0),
                disk_pct: ((dms / (dt * 1000.0)) * 100.0).clamp(0.0, 100.0),
                gpu_pct: 0.0,
            }
        }
    }

    pub fn proc_ticks_per_sec(n_cores: usize) -> f64 {
        100.0 * (n_cores.max(1) as f64)
    }
}

fn bar(pct: f64, width: usize) -> String {
    let p = pct.clamp(0.0, 100.0);
    let filled = ((p / 100.0) * width as f64).round() as usize;
    let empty = width.saturating_sub(filled);
    format!("[{}{}]", "#".repeat(filled), "-".repeat(empty))
}

fn query_server_status(port: u16) -> String {
    if port == 0 {
        return "n/a".to_string();
    }
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(400)) else {
        return "starting/offline".to_string();
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(400)));
    let req = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return "starting/offline".to_string();
    }
    let mut buf = [0u8; 2048];
    let n = stream.read(&mut buf).unwrap_or(0);
    if n == 0 {
        return "starting/offline".to_string();
    }
    let txt = String::from_utf8_lossy(&buf[..n]);
    if let Some(pos) = txt.find("\"status\"") {
        let tail = &txt[pos + 8..];
        if let Some(q1) = tail.find('"') {
            if let Some(q2) = tail[q1 + 1..].find('"') {
                return tail[q1 + 1..q1 + 1 + q2].to_string();
            }
        }
    }
    if txt.starts_with("HTTP/1.1 200") || txt.starts_with("HTTP/1.0 200") {
        "ok".to_string()
    } else {
        "starting/offline".to_string()
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut pids: Vec<u32> = Vec::new();
    let mut model_name = String::from("local-model");
    let mut port: u16 = 8080;
    let mut interval_ms: u64 = 1000;
    let mut once = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--pids" => {
                i += 1;
                while i < args.len() && !args[i].starts_with('-') {
                    if let Ok(p) = args[i].parse::<u32>() {
                        pids.push(p);
                    }
                    i += 1;
                }
            }
            "--model" if i + 1 < args.len() => {
                model_name = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse::<u16>().unwrap_or(8080);
                i += 2;
            }
            "--interval" if i + 1 < args.len() => {
                if let Ok(s) = args[i + 1].parse::<f64>() {
                    interval_ms = (s * 1000.0).round().max(50.0) as u64;
                }
                i += 2;
            }
            "--interval-ms" if i + 1 < args.len() => {
                interval_ms = args[i + 1].parse::<u64>().unwrap_or(1000).max(50);
                i += 2;
            }
            "--once" => {
                once = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    plat::setup_console("fitllm System Monitor");
    let n_cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let pdh = plat::PdhSampler::new();
    let mut prev_sys = plat::sys_cpu_sample();
    let mut prev_procs: HashMap<u32, ProcSample> = HashMap::new();
    for &pid in &pids {
        if let Some(s) = plat::proc_sample(pid) {
            prev_procs.insert(pid, s);
        }
    }
    let mut prev_t = Instant::now();
    let stdout = io::stdout();

    loop {
        thread::sleep(Duration::from_millis(interval_ms));
        let now_t = Instant::now();
        let dt = now_t.duration_since(prev_t).as_secs_f64().max(0.05);
        prev_t = now_t;

        let cur_sys = plat::sys_cpu_sample();
        let d_idle = cur_sys.idle.saturating_sub(prev_sys.idle) as f64;
        let d_tot = cur_sys.total.saturating_sub(prev_sys.total).max(1) as f64;
        prev_sys = cur_sys;
        let sys_cpu_pct = ((1.0 - d_idle / d_tot) * 100.0).clamp(0.0, 100.0);

        let (ram_used, ram_total, ram_pct) = plat::ram_info_gb();
        let io_rates = pdh.poll();

        let mut mod_cpu_pct = 0.0f64;
        let mut mod_ram_gb = 0.0f64;
        let mut mod_io_r = 0.0f64;
        let mut mod_io_w = 0.0f64;
        let mut alive = 0usize;

        for &pid in &pids {
            let Some(st) = plat::proc_sample(pid) else {
                continue;
            };
            alive += 1;
            mod_ram_gb += st.ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            if let Some(prev) = prev_procs.get(&pid) {
                let d_cpu = st.cpu_ticks.saturating_sub(prev.cpu_ticks) as f64;
                mod_cpu_pct += (d_cpu / (dt * plat::proc_ticks_per_sec(n_cores))) * 100.0;
                let dr = st.io_read.saturating_sub(prev.io_read) as f64;
                let dw = st.io_write.saturating_sub(prev.io_write) as f64;
                mod_io_r += dr / (dt * 1024.0 * 1024.0);
                mod_io_w += dw / (dt * 1024.0 * 1024.0);
            }
            prev_procs.insert(pid, st);
        }

        let mod_ram_pct = (mod_ram_gb / ram_total.max(0.1)) * 100.0;
        let srv_status = if once {
            "n/a".to_string()
        } else {
            query_server_status(port)
        };

        let mut lock = stdout.lock();
        if !once {
            let _ = write!(lock, "\x1b[2J\x1b[H");
        }
        let _ = writeln!(lock, "\x1b[36m=== fitllm System Monitor ===\x1b[0m");
        let _ = writeln!(
            lock,
            "Model : \x1b[1m{}\x1b[0m | API :{} ({}) | Procs: {}/{}",
            model_name, port, srv_status, alive, pids.len()
        );
        let _ = writeln!(lock);
        let _ = writeln!(lock, "\x1b[33m--- TOTAL PC LOAD ---\x1b[0m");
        let _ = writeln!(
            lock,
            "CPU   : {} {:5.1}%  ({} threads)",
            bar(sys_cpu_pct, 20),
            sys_cpu_pct,
            n_cores
        );
        let _ = writeln!(
            lock,
            "RAM   : {} {:5.1}%  ({:5.2} / {:5.2} GB)",
            bar(ram_pct, 20),
            ram_pct,
            ram_used,
            ram_total
        );
        let _ = writeln!(
            lock,
            "iGPU  : {} {:5.1}%",
            bar(io_rates.gpu_pct, 20),
            io_rates.gpu_pct
        );
        let _ = writeln!(
            lock,
            "Disk  : {} {:5.1}%  (R {:5.1} MB/s | W {:5.1} MB/s)",
            bar(io_rates.disk_pct, 20),
            io_rates.disk_pct,
            io_rates.disk_read_mbs,
            io_rates.disk_write_mbs
        );
        let _ = writeln!(lock);
        let _ = writeln!(lock, "\x1b[32m--- MODEL SHARE ---\x1b[0m");
        let _ = writeln!(lock, "CPU   : {} {:5.1}%", bar(mod_cpu_pct, 20), mod_cpu_pct);
        let _ = writeln!(
            lock,
            "RAM   : {} {:5.1}%  ({:5.2} / {:5.2} GB)",
            bar(mod_ram_pct, 20),
            mod_ram_pct,
            mod_ram_gb,
            ram_total
        );
        let _ = writeln!(
            lock,
            "DiskIO: R {:5.1} MB/s | W {:5.1} MB/s",
            mod_io_r, mod_io_w
        );
        let _ = writeln!(lock);
        let _ = writeln!(lock, "\x1b[2mCtrl+C to close monitor window.\x1b[0m");
        let _ = lock.flush();

        if once {
            break;
        }
        if !pids.is_empty() && alive == 0 {
            let _ = writeln!(io::stdout(), "\n[sysmon] Watched model process exited.");
            thread::sleep(Duration::from_secs(2));
            break;
        }
    }
}
