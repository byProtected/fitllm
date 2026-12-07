use std::env;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use fit_rust::gguf::{export_nvme_index, format_inspect_summary, parse_gguf, repack_hot_first};

#[derive(Clone, Copy)]
struct WarmRange {
    shard_idx: usize,
    offset: u64,
    length: u64,
    tier: u8,
}

struct WarmPlan {
    shards: Vec<PathBuf>,
    ranges: Vec<WarmRange>,
    zone_mode: bool,
}

fn unescape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('\\') => out.push('\\'),
            Some('"') => out.push('"'),
            Some('/') => out.push('/'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('u') => {
                let mut hex = String::with_capacity(4);
                for _ in 0..4 {
                    if let Some(h) = chars.next() {
                        hex.push(h);
                    }
                }
                if let Ok(code) = u32::from_str_radix(&hex, 16) {
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                }
            }
            Some(other) => out.push(other),
            None => break,
        }
    }
    out
}

fn find_json_key_span(src: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{}\"", key);
    let mut i = 0usize;
    let bytes = src.as_bytes();
    while let Some(pos) = src[i..].find(&pat) {
        let abs = i + pos + pat.len();
        let mut j = abs;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if j < bytes.len() && bytes[j] == b':' {
            j += 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            return Some(j);
        }
        i = abs;
    }
    None
}

fn extract_bracket_block(src: &str, start: usize) -> Option<&str> {
    let b = src.as_bytes();
    if start >= b.len() || b[start] != b'[' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for idx in start..b.len() {
        let ch = b[idx];
        if in_str {
            if esc {
                esc = false;
            } else if ch == b'\\' {
                esc = true;
            } else if ch == b'"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            b'"' => in_str = true,
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&src[start + 1..idx]);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_u64_field(obj: &str, key: &str) -> Option<u64> {
    let pos = find_json_key_span(obj, key)?;
    let tail = &obj[pos..];
    let end = tail
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(tail.len());
    tail[..end].parse::<u64>().ok()
}

fn load_index_plan(idx_path: &Path) -> io::Result<WarmPlan> {
    let raw = fs::read_to_string(idx_path)?;
    let shards_start = find_json_key_span(&raw, "shards")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing shards in index"))?;
    let shards_block = extract_bracket_block(&raw, shards_start)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid shards array"))?;

    let mut shards = Vec::new();
    let sb = shards_block.as_bytes();
    let mut i = 0usize;
    while i < sb.len() {
        if sb[i] == b'"' {
            i += 1;
            let start = i;
            let mut esc = false;
            while i < sb.len() {
                if esc {
                    esc = false;
                } else if sb[i] == b'\\' {
                    esc = true;
                } else if sb[i] == b'"' {
                    break;
                }
                i += 1;
            }
            shards.push(PathBuf::from(unescape_json_str(&shards_block[start..i])));
        }
        i += 1;
    }

    let mut ranges = Vec::new();
    if let Some(hr_start) = find_json_key_span(&raw, "hot_ranges") {
        if let Some(hr_block) = extract_bracket_block(&raw, hr_start) {
            let hb = hr_block.as_bytes();
            let mut idx = 0usize;
            while idx < hb.len() {
                if hb[idx] == b'{' {
                    let obj_start = idx;
                    let mut depth = 0i32;
                    let mut in_str = false;
                    let mut esc = false;
                    while idx < hb.len() {
                        let ch = hb[idx];
                        if in_str {
                            if esc {
                                esc = false;
                            } else if ch == b'\\' {
                                esc = true;
                            } else if ch == b'"' {
                                in_str = false;
                            }
                        } else {
                            match ch {
                                b'"' => in_str = true,
                                b'{' => depth += 1,
                                b'}' => {
                                    depth -= 1;
                                    if depth == 0 {
                                        let obj = &hr_block[obj_start..=idx];
                                        if let (Some(sh), Some(off), Some(len)) = (
                                            parse_u64_field(obj, "shard"),
                                            parse_u64_field(obj, "offset"),
                                            parse_u64_field(obj, "length"),
                                        ) {
                                            let tier = parse_u64_field(obj, "tier").unwrap_or(0) as u8;
                                            if len > 0 && (sh as usize) < shards.len() {
                                                ranges.push(WarmRange {
                                                    shard_idx: sh as usize,
                                                    offset: off,
                                                    length: len,
                                                    tier,
                                                });
                                            }
                                        }
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                        idx += 1;
                    }
                }
                idx += 1;
            }
        }
    }

    ranges.sort_by_key(|r| (r.tier, r.shard_idx, r.offset));
    Ok(WarmPlan {
        shards,
        ranges,
        zone_mode: true,
    })
}

fn build_chunk_plan(paths: Vec<PathBuf>, chunk_mb: usize) -> io::Result<WarmPlan> {
    let chunk_bytes = (chunk_mb.max(1) as u64) * 1024 * 1024;
    let mut ranges = Vec::new();
    for (s_idx, p) in paths.iter().enumerate() {
        let len = fs::metadata(p)?.len();
        if len == 0 {
            continue;
        }
        let mut off = 0u64;
        while off < len {
            let cur = (len - off).min(chunk_bytes);
            ranges.push(WarmRange {
                shard_idx: s_idx,
                offset: off,
                length: cur,
                tier: 0,
            });
            off += cur;
        }
    }
    Ok(WarmPlan {
        shards: paths,
        ranges,
        zone_mode: false,
    })
}

#[cfg(windows)]
mod plat {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct SystemInfo {
        arch_or_oem: u32,
        page_size: u32,
        min_addr: *mut c_void,
        max_addr: *mut c_void,
        active_proc_mask: usize,
        num_procs: u32,
        proc_type: u32,
        alloc_granularity: u32,
        proc_level: u16,
        proc_rev: u16,
    }

    #[repr(C)]
    struct MemoryRangeEntry {
        virtual_address: *mut c_void,
        number_of_bytes: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WsExInfo {
        virtual_address: *mut c_void,
        virtual_attributes: usize,
    }

    type PrefetchFn = unsafe extern "system" fn(isize, usize, *mut MemoryRangeEntry, u32) -> i32;
    type QueryWsExFn = unsafe extern "system" fn(isize, *mut WsExInfo, u32) -> i32;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const WAIT_OBJECT_0: u32 = 0;
    const ERROR_INVALID_PARAMETER: u32 = 87;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    const THREAD_MODE_BACKGROUND_BEGIN: u32 = 0x0001_0000;
    const THREAD_MODE_BACKGROUND_END: u32 = 0x0002_0000;

    extern "system" {
        fn GetSystemInfo(lpSystemInfo: *mut SystemInfo);
        fn GetCurrentProcess() -> isize;
        fn GetCurrentThread() -> isize;
        fn SetPriorityClass(hProcess: isize, dwPriorityClass: u32) -> i32;
        fn SetThreadPriority(hThread: isize, nPriority: u32) -> i32;
        fn GetModuleHandleA(lpModuleName: *const u8) -> isize;
        fn LoadLibraryA(lpModuleName: *const u8) -> isize;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
        fn CreateFileMappingW(
            hFile: isize,
            lpAttrs: *const c_void,
            flProtect: u32,
            dwMaxHigh: u32,
            dwMaxLow: u32,
            lpName: *const u16,
        ) -> isize;
        fn MapViewOfFile(
            hMap: isize,
            dwDesiredAccess: u32,
            dwOffHigh: u32,
            dwOffLow: u32,
            dwBytes: usize,
        ) -> *mut u8;
        fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        fn CloseHandle(hObject: isize) -> i32;
        fn OpenProcess(dwDesiredAccess: u32, bInheritHandle: i32, dwProcessId: u32) -> isize;
        fn WaitForSingleObject(hHandle: isize, dwMilliseconds: u32) -> u32;
        fn GetLastError() -> u32;
    }

    pub struct MappedShard {
        _file: File,
        mapping: isize,
        size: u64,
    }

    unsafe impl Send for MappedShard {}
    unsafe impl Sync for MappedShard {}

    impl MappedShard {
        pub fn open(path: &Path) -> io::Result<Self> {
            let file = File::open(path)?;
            let size = file.metadata()?.len();
            if size == 0 {
                return Ok(Self {
                    _file: file,
                    mapping: 0,
                    size: 0,
                });
            }
            let h = file.as_raw_handle() as isize;
            let mapping = unsafe { CreateFileMappingW(h, ptr::null(), PAGE_READONLY, 0, 0, ptr::null()) };
            if mapping == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                _file: file,
                mapping,
                size,
            })
        }
    }

    impl Drop for MappedShard {
        fn drop(&mut self) {
            if self.mapping != 0 {
                unsafe {
                    CloseHandle(self.mapping);
                }
            }
        }
    }

    pub fn set_background_io(enable: bool) {
        unsafe {
            let _ = SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
            let mode = if enable {
                THREAD_MODE_BACKGROUND_BEGIN
            } else {
                THREAD_MODE_BACKGROUND_END
            };
            let _ = SetThreadPriority(GetCurrentThread(), mode);
        }
    }

    fn alloc_granularity() -> u64 {
        unsafe {
            let mut si = std::mem::zeroed::<SystemInfo>();
            GetSystemInfo(&mut si);
            (si.alloc_granularity as u64).max(4096)
        }
    }

    fn load_prefetch_fn() -> Option<PrefetchFn> {
        unsafe {
            let k32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
            if k32 == 0 {
                return None;
            }
            let p = GetProcAddress(k32, b"PrefetchVirtualMemory\0".as_ptr());
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*const c_void, PrefetchFn>(p))
            }
        }
    }

    fn load_query_ws_fn() -> Option<QueryWsExFn> {
        unsafe {
            let k32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
            if k32 != 0 {
                let p = GetProcAddress(k32, b"K32QueryWorkingSetEx\0".as_ptr());
                if !p.is_null() {
                    return Some(std::mem::transmute::<*const c_void, QueryWsExFn>(p));
                }
            }
            let psapi = LoadLibraryA(b"psapi.dll\0".as_ptr());
            if psapi != 0 {
                let p = GetProcAddress(psapi, b"QueryWorkingSetEx\0".as_ptr());
                if !p.is_null() {
                    return Some(std::mem::transmute::<*const c_void, QueryWsExFn>(p));
                }
            }
            None
        }
    }

    fn sample_residency_ratio(view: *mut u8, len: usize, qws: Option<QueryWsExFn>) -> f64 {
        let Some(f_qws) = qws else {
            return 0.0;
        };
        if len < 4096 {
            return 0.0;
        }
        let max_samples = 64usize;
        let total_pages = (len / 4096).max(1);
        let step_pages = (total_pages / max_samples).max(1);
        let mut entries = Vec::with_capacity(max_samples);
        let mut p = 0usize;
        while p < len && entries.len() < max_samples {
            entries.push(WsExInfo {
                virtual_address: unsafe { view.add(p) as *mut c_void },
                virtual_attributes: 0,
            });
            p += step_pages * 4096;
        }
        if entries.is_empty() {
            return 0.0;
        }
        let sz = (entries.len() * std::mem::size_of::<WsExInfo>()) as u32;
        let ok = unsafe { f_qws(GetCurrentProcess(), entries.as_mut_ptr(), sz) != 0 };
        if !ok {
            return 0.0;
        }
        let valid = entries.iter().filter(|e| (e.virtual_attributes & 1) != 0).count();
        valid as f64 / entries.len() as f64
    }

    pub fn warm_range(shard: &MappedShard, offset: u64, length: u64, check_resident: bool) -> (usize, bool) {
        if shard.mapping == 0 || shard.size == 0 || offset >= shard.size || length == 0 {
            return (0, true);
        }
        let gran = alloc_granularity();
        let end = (offset.saturating_add(length)).min(shard.size);
        let prefetch = load_prefetch_fn();
        let qws = if check_resident { load_query_ws_fn() } else { None };
        let window_cap: u64 = 128 * 1024 * 1024;
        let mut cur = offset;
        let mut touched = 0usize;
        let mut skipped = true;

        while cur < end {
            let aligned = (cur / gran) * gran;
            let delta = (cur - aligned) as usize;
            let req_end = end.min(aligned + window_cap);
            let map_bytes = (req_end - aligned) as usize;
            let off_hi = (aligned >> 32) as u32;
            let off_lo = (aligned & 0xFFFF_FFFF) as u32;

            let view = unsafe { MapViewOfFile(shard.mapping, FILE_MAP_READ, off_hi, off_lo, map_bytes) };
            if view.is_null() {
                cur = req_end;
                continue;
            }

            let target_ptr = unsafe { view.add(delta) };
            let target_len = map_bytes.saturating_sub(delta);

            if check_resident && sample_residency_ratio(target_ptr, target_len, qws) >= 0.90 {
                unsafe {
                    UnmapViewOfFile(view as *const c_void);
                }
                cur = req_end;
                continue;
            }
            skipped = false;

            let mut ok = false;
            if let Some(pf) = prefetch {
                let mut entry = MemoryRangeEntry {
                    virtual_address: target_ptr as *mut c_void,
                    number_of_bytes: target_len,
                };
                ok = unsafe { pf(GetCurrentProcess(), 1, &mut entry, 0) != 0 };
            }
            if !ok {
                let mut p = 0usize;
                while p < target_len {
                    unsafe {
                        let _ = ptr::read_volatile(target_ptr.add(p));
                    }
                    p += 4096;
                }
            }
            touched += target_len;
            unsafe {
                UnmapViewOfFile(view as *const c_void);
            }
            cur = req_end;
        }
        (touched, skipped)
    }

    pub fn is_process_alive(pid: u32) -> bool {
        unsafe {
            let h = OpenProcess(SYNCHRONIZE, 0, pid);
            if h == 0 {
                return GetLastError() != ERROR_INVALID_PARAMETER;
            }
            let st = WaitForSingleObject(h, 0);
            CloseHandle(h);
            st != WAIT_OBJECT_0
        }
    }
}

#[cfg(unix)]
mod plat {
    use super::*;
    use std::ffi::c_void;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_SHARED: i32 = 1;
    const POSIX_MADV_WILLNEED: i32 = 3;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn posix_madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        fn mincore(addr: *mut c_void, len: usize, vec: *mut u8) -> i32;
        fn sysconf(name: i32) -> isize;
        fn kill(pid: i32, sig: i32) -> i32;
        fn nice(inc: i32) -> i32;
    }

    pub struct MappedShard {
        file: File,
        size: u64,
    }

    impl MappedShard {
        pub fn open(path: &Path) -> io::Result<Self> {
            let file = File::open(path)?;
            let size = file.metadata()?.len();
            Ok(Self { file, size })
        }
    }

    pub fn set_background_io(enable: bool) {
        if enable {
            unsafe {
                let _ = nice(10);
            }
        }
    }

    fn page_size() -> u64 {
        #[cfg(target_os = "macos")]
        const SC_PAGESIZE: i32 = 29;
        #[cfg(not(target_os = "macos"))]
        const SC_PAGESIZE: i32 = 30;
        let ps = unsafe { sysconf(SC_PAGESIZE) };
        if ps > 0 { ps as u64 } else { 4096 }
    }

    pub fn warm_range(shard: &MappedShard, offset: u64, length: u64, check_resident: bool) -> (usize, bool) {
        if shard.size == 0 || offset >= shard.size || length == 0 {
            return (0, true);
        }
        let pg = page_size();
        let end = offset.saturating_add(length).min(shard.size);
        let window_cap: u64 = 128 * 1024 * 1024;
        let mut cur = offset;
        let mut touched = 0usize;
        let mut skipped = true;

        while cur < end {
            let aligned = (cur / pg) * pg;
            let delta = (cur - aligned) as usize;
            let req_end = end.min(aligned + window_cap);
            let map_bytes = (req_end - aligned) as usize;
            let ptr = unsafe {
                mmap(
                    ptr::null_mut(),
                    map_bytes,
                    PROT_READ,
                    MAP_SHARED,
                    shard.file.as_raw_fd(),
                    aligned as i64,
                )
            };
            if ptr == usize::MAX as *mut c_void {
                cur = req_end;
                continue;
            }
            if check_resident && map_bytes >= pg as usize {
                let pages = map_bytes.div_ceil(pg as usize);
                let mut vec = vec![0u8; pages];
                if unsafe { mincore(ptr, map_bytes, vec.as_mut_ptr()) } == 0 {
                    let res = vec.iter().filter(|&&b| (b & 1) != 0).count();
                    if res as f64 / pages.max(1) as f64 >= 0.90 {
                        unsafe {
                            munmap(ptr, map_bytes);
                        }
                        cur = req_end;
                        continue;
                    }
                }
            }
            skipped = false;
            let target_ptr = unsafe { (ptr as *const u8).add(delta) };
            let target_len = map_bytes.saturating_sub(delta);
            unsafe {
                posix_madvise(target_ptr as *mut c_void, target_len, POSIX_MADV_WILLNEED);
                munmap(ptr, map_bytes);
            }
            touched += target_len;
            cur = req_end;
        }
        (touched, skipped)
    }

    pub fn is_process_alive(pid: u32) -> bool {
        let rc = unsafe { kill(pid as i32, 0) };
        if rc == 0 {
            return true;
        }
        io::Error::last_os_error().raw_os_error() != Some(3)
    }
}

fn warm_pass(shards: &[plat::MappedShard], ranges: &[WarmRange], threads: usize, check_resident: bool) -> (usize, usize) {
    if ranges.is_empty() {
        return (0, 0);
    }
    let workers = threads.max(1).min(ranges.len());
    let next_idx = AtomicUsize::new(0);
    let total_bytes = AtomicUsize::new(0);
    let warmed_ranges = AtomicUsize::new(0);

    thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                plat::set_background_io(true);
                let mut local_b = 0usize;
                let mut local_w = 0usize;
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= ranges.len() {
                        break;
                    }
                    let r = ranges[i];
                    if let Some(sh) = shards.get(r.shard_idx) {
                        let (b, skipped) = plat::warm_range(sh, r.offset, r.length, check_resident);
                        local_b += b;
                        if !skipped {
                            local_w += 1;
                        }
                    }
                }
                plat::set_background_io(false);
                total_bytes.fetch_add(local_b, Ordering::Relaxed);
                warmed_ranges.fetch_add(local_w, Ordering::Relaxed);
            });
        }
    });

    (total_bytes.load(Ordering::Relaxed), warmed_ranges.load(Ordering::Relaxed))
}

fn run_inspect(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("usage: fit_nvme inspect <model.gguf>");
        return 2;
    }
    let src = Path::new(&args[0]);
    match parse_gguf(src) {
        Ok(m) => {
            println!("{}", format_inspect_summary(&m));
            0
        }
        Err(e) => {
            eprintln!("[fit_nvme] inspect error: {}", e);
            1
        }
    }
}

fn run_index(args: &[String]) -> i32 {
    if args.len() < 2 {
        eprintln!("usage: fit_nvme index <src.gguf> <out.fitidx.json>");
        return 2;
    }
    let src = Path::new(&args[0]);
    let dst = Path::new(&args[1]);
    match parse_gguf(src).and_then(|m| export_nvme_index(&m, dst)) {
        Ok(()) => {
            println!("[fit_nvme] indexed {} -> {}", src.display(), dst.display());
            0
        }
        Err(e) => {
            eprintln!("[fit_nvme] index error: {}", e);
            1
        }
    }
}

fn run_repack(args: &[String]) -> i32 {
    let mut pos = Vec::new();
    let mut hot_gb: Option<f64> = None;
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--hot-gb" && i + 1 < args.len() {
            match args[i + 1].parse::<f64>() {
                Ok(v) if v > 0.0 => hot_gb = Some(v),
                _ => {
                    eprintln!("[fit_nvme] invalid --hot-gb value: {}", args[i + 1]);
                    return 2;
                }
            }
            i += 2;
            continue;
        }
        pos.push(&args[i]);
        i += 1;
    }
    if pos.len() < 2 {
        eprintln!("usage: fit_nvme repack <src.gguf> <dst.gguf> [--hot-gb <gb>]");
        return 2;
    }
    let src = Path::new(pos[0]);
    let dst = Path::new(pos[1]);
    match repack_hot_first(src, dst, hot_gb) {
        Ok(outs) => {
            for p in &outs {
                println!("[fit_nvme] wrote {}", p.display());
            }
            0
        }
        Err(e) => {
            eprintln!("[fit_nvme] repack error: {}", e);
            1
        }
    }
}

fn run_warm(args: &[String]) -> i32 {
    let mut once = false;
    let mut index_path: Option<PathBuf> = None;
    let mut chunk_mb: usize = 64;
    let mut threads: usize = 4;
    let mut interval_ms: u64 = 750;
    let mut parent_pid: Option<u32> = None;
    let mut shard_paths: Vec<PathBuf> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--once" => {
                once = true;
                i += 1;
            }
            "--index" if i + 1 < args.len() => {
                index_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--chunk-mb" if i + 1 < args.len() => {
                chunk_mb = args[i + 1].parse::<usize>().unwrap_or(64).max(1);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse::<usize>().unwrap_or(4).max(1);
                i += 2;
            }
            "--interval-ms" if i + 1 < args.len() => {
                interval_ms = args[i + 1].parse::<u64>().unwrap_or(750).max(50);
                i += 2;
            }
            "--parent-pid" if i + 1 < args.len() => {
                parent_pid = args[i + 1].parse::<u32>().ok();
                i += 2;
            }
            other if other.starts_with('-') => {
                eprintln!("[fit_nvme] unknown flag: {}", other);
                return 2;
            }
            path => {
                shard_paths.push(PathBuf::from(path));
                i += 1;
            }
        }
    }

    let plan = if let Some(ref idx) = index_path {
        match load_index_plan(idx) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[fit_nvme] failed to load index {}: {}", idx.display(), e);
                return 1;
            }
        }
    } else if !shard_paths.is_empty() {
        match build_chunk_plan(shard_paths, chunk_mb) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[fit_nvme] shard error: {}", e);
                return 1;
            }
        }
    } else {
        eprintln!("usage: fit_nvme [--once] [--index <idx>] [--chunk-mb N] [--threads N] [--interval-ms N] [--parent-pid PID] [shards...]");
        return 2;
    };

    let mut mapped = Vec::with_capacity(plan.shards.len());
    for sp in &plan.shards {
        match plat::MappedShard::open(sp) {
            Ok(m) => mapped.push(m),
            Err(e) => {
                eprintln!("[fit_nvme] open {}: {}", sp.display(), e);
                return 1;
            }
        }
    }

    if plan.zone_mode {
        println!(
            "[fit_nvme] zone-targeted mode: {} hot range(s) across {} shard(s)",
            plan.ranges.len(),
            mapped.len()
        );
    } else {
        println!(
            "[fit_nvme] warming {} shard(s) ({} chunk(s), chunk_mb={})",
            mapped.len(),
            plan.ranges.len(),
            chunk_mb
        );
    }

    let (touched, _) = warm_pass(&mapped, &plan.ranges, threads, false);
    if once {
        println!("[fit_nvme] prefetched {:.2} MB", touched as f64 / (1024.0 * 1024.0));
        return 0;
    }

    let mut cur_sleep = interval_ms;
    let max_sleep = (interval_ms * 4).max(3000);
    loop {
        let mut slept = 0u64;
        while slept < cur_sleep {
            if let Some(ppid) = parent_pid {
                if !plat::is_process_alive(ppid) {
                    return 0;
                }
            }
            let step = (cur_sleep - slept).min(100);
            thread::sleep(Duration::from_millis(step));
            slept += step;
        }
        if let Some(ppid) = parent_pid {
            if !plat::is_process_alive(ppid) {
                return 0;
            }
        }
        let (_, warmed_cnt) = warm_pass(&mapped, &plan.ranges, threads, true);
        if warmed_cnt == 0 {
            cur_sleep = (cur_sleep * 2).min(max_sleep);
        } else {
            cur_sleep = interval_ms;
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: fit_nvme <inspect|index|repack|--index|--once|shards...>");
        std::process::exit(2);
    }
    let code = match args[0].as_str() {
        "inspect" => run_inspect(&args[1..]),
        "index" => run_index(&args[1..]),
        "repack" => run_repack(&args[1..]),
        _ => run_warm(&args),
    };
    std::process::exit(code);
}
