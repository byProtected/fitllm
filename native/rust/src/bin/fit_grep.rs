use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
const SKIP_DIRS: &[&str] = &[".git", "node_modules", "build", "target", "__pycache__", ".venv"];

fn should_skip_dir(name: &str) -> bool {
    SKIP_DIRS.contains(&name)
}

fn collect_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(meta) = fs::metadata(root) else {
        return;
    };
    if meta.is_file() {
        if meta.len() <= MAX_FILE_BYTES {
            out.push(root.to_path_buf());
        }
        return;
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                    if !should_skip_dir(name) {
                        stack.push(path);
                    }
                }
            } else if ft.is_file() {
                if let Ok(m) = entry.metadata() {
                    if m.len() <= MAX_FILE_BYTES {
                        out.push(path);
                    }
                }
            }
        }
    }
}

#[inline]
fn find_ascii_ci(hay: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    if hay.len() < needle_lower.len() {
        return false;
    }
    let first = needle_lower[0];
    let nlen = needle_lower.len();
    let limit = hay.len() - nlen;
    let mut i = 0usize;
    while i <= limit {
        if hay[i].to_ascii_lowercase() == first {
            let mut matched = true;
            for j in 1..nlen {
                if hay[i + j].to_ascii_lowercase() != needle_lower[j] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn search_file(
    path: &Path,
    needle_ascii_lower: &[u8],
    needle_utf8_lower: &str,
    is_ascii: bool,
    case_sensitive: bool,
    raw_needle: &[u8],
    max_hits: usize,
    hit_count: &AtomicUsize,
    buf_out: &mut Vec<String>,
) {
    if hit_count.load(Ordering::Relaxed) >= max_hits {
        return;
    }
    let Ok(mut f) = File::open(path) else {
        return;
    };
    let mut data = Vec::new();
    if f.read_to_end(&mut data).is_err() {
        return;
    }
    let probe = data.len().min(1024);
    if data[..probe].contains(&0) {
        return;
    }

    let mut line_no = 1usize;
    let mut line_start = 0usize;
    for idx in 0..=data.len() {
        if idx == data.len() || data[idx] == b'\n' {
            let mut line_bytes = &data[line_start..idx];
            if line_bytes.ends_with(b"\r") {
                line_bytes = &line_bytes[..line_bytes.len() - 1];
            }
            let found = if case_sensitive {
                line_bytes.windows(raw_needle.len()).any(|w| w == raw_needle)
            } else if is_ascii && line_bytes.is_ascii() {
                find_ascii_ci(line_bytes, needle_ascii_lower)
            } else {
                let s = String::from_utf8_lossy(line_bytes);
                s.to_lowercase().contains(needle_utf8_lower)
            };

            if found {
                let prev = hit_count.fetch_add(1, Ordering::Relaxed);
                if prev >= max_hits {
                    return;
                }
                let text = String::from_utf8_lossy(line_bytes);
                let snippet: String = text.chars().take(180).collect();
                buf_out.push(format!("{}:{}: {}", path.display(), line_no, snippet));
            }
            line_no += 1;
            line_start = idx + 1;
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut case_sensitive = false;
    let mut max_hits: usize = 40;
    let mut pos: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--case-sensitive" | "-s" => {
                case_sensitive = true;
                i += 1;
            }
            "--max-hits" if i + 1 < args.len() => {
                max_hits = args[i + 1].parse::<usize>().unwrap_or(40).max(1);
                i += 2;
            }
            _ => {
                pos.push(args[i].clone());
                i += 1;
            }
        }
    }

    if pos.is_empty() {
        eprintln!("usage: fit_grep <pattern> [path] [max_hits]");
        std::process::exit(2);
    }

    let pattern = &pos[0];
    let target = pos.get(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    if let Some(mh) = pos.get(2).and_then(|s| s.parse::<usize>().ok()) {
        max_hits = mh.max(1);
    }

    let mut files = Vec::new();
    collect_files(&target, &mut files);
    files.sort();
    if files.is_empty() {
        return;
    }

    let is_ascii = pattern.is_ascii();
    let needle_ascii_lower = pattern.as_bytes().iter().map(|b| b.to_ascii_lowercase()).collect::<Vec<u8>>();
    let needle_utf8_lower = pattern.to_lowercase();
    let raw_needle = pattern.as_bytes();

    let workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(files.len());
    let next_idx = AtomicUsize::new(0);
    let hit_count = AtomicUsize::new(0);
    let results: Mutex<Vec<String>> = Mutex::new(Vec::new());

    thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    if hit_count.load(Ordering::Relaxed) >= max_hits {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= files.len() {
                        break;
                    }
                    search_file(
                        &files[idx],
                        &needle_ascii_lower,
                        &needle_utf8_lower,
                        is_ascii,
                        case_sensitive,
                        raw_needle,
                        max_hits,
                        &hit_count,
                        &mut local,
                    );
                }
                if !local.is_empty() {
                    if let Ok(mut g) = results.lock() {
                        g.extend(local);
                    }
                }
            });
        }
    });

    if let Ok(mut out) = results.into_inner() {
        out.truncate(max_hits);
        for line in out {
            println!("{}", line);
        }
    }
}
