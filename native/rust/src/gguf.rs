use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub name: String,
    pub dims: Vec<u64>,
    pub type_id: u32,
    pub type_name: String,
    pub n_elems: u64,
    pub size_bytes: u64,
    pub shard_idx: usize,
    pub rel_offset: u64,
    pub file_offset: u64,
    pub layer_idx: Option<usize>,
    pub role: String, // critical | shared_exp | routed_exp | engram_table
}

#[derive(Clone, Debug)]
pub struct ShardHeader {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: u64,
    pub data_start: u64,
    pub kv_raw_bytes: Vec<u8>,
    pub kv_count: u64,
}

#[derive(Clone, Debug)]
pub struct GgufModel {
    pub shards: Vec<ShardHeader>,
    pub tensors: Vec<TensorMeta>,
    pub is_moe: bool,
    pub has_engram: bool,
    pub block_count: usize,
}

pub fn ggml_type_info(tid: u32) -> (&'static str, u64, u64) {
    match tid {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        34 => ("TQ1_0", 256, 54),
        35 => ("TQ2_0", 256, 66),
        39 => ("MXFP4", 32, 17),
        _ => ("UNKNOWN", 1, 2),
    }
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_str(r: &mut impl Read) -> io::Result<String> {
    let n = read_u64(r)?;
    if n > 64 * 1024 * 1024 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "gguf string exceeds 64MB"));
    }
    let mut buf = vec![0u8; n as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_or_read_val(r: &mut (impl Read + Seek), vtype: u32) -> io::Result<Option<u64>> {
    let scalar_sz = match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    };
    if let Some(sz) = scalar_sz {
        if vtype == 4 {
            return Ok(Some(read_u32(r)? as u64));
        }
        if vtype == 10 {
            return Ok(Some(read_u64(r)?));
        }
        r.seek(SeekFrom::Current(sz))?;
        return Ok(None);
    }
    if vtype == 8 {
        let n = read_u64(r)? as i64;
        r.seek(SeekFrom::Current(n))?;
        return Ok(None);
    }
    if vtype == 9 {
        let etype = read_u32(r)?;
        let count = read_u64(r)?;
        let esz = match etype {
            0 | 1 | 7 => Some(1i64),
            2 | 3 => Some(2),
            4 | 5 | 6 => Some(4),
            10 | 11 | 12 => Some(8),
            _ => None,
        };
        if let Some(sz) = esz {
            r.seek(SeekFrom::Current(sz * (count as i64)))?;
        } else {
            for _ in 0..count {
                skip_or_read_val(r, etype)?;
            }
        }
        return Ok(None);
    }
    Err(io::Error::new(io::ErrorKind::InvalidData, "bad gguf vtype"))
}

pub fn classify_tensor(name: &str) -> (Option<usize>, &'static str) {
    let layer = if let Some(rest) = name.strip_prefix("blk.") {
        rest.split('.').next().and_then(|d| d.parse::<usize>().ok())
    } else {
        None
    };
    if name.contains("_exps") {
        (layer, "routed_exp")
    } else if name.contains("_shexp") || name.contains("shared_expert") {
        (layer, "shared_exp")
    } else if name.contains("per_layer_token_embd")
        || name.contains("ple_key")
        || name.contains("ple_value")
        || name.contains("engram")
        || name.contains("ngram_embd")
    {
        (layer, "engram_table")
    } else {
        (layer, "critical")
    }
}

pub fn discover_shards(first: &Path) -> Vec<PathBuf> {
    let fname = first.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if fname.to_ascii_lowercase().ends_with(".gguf") {
        let stem = &fname[..fname.len() - 5];
        if let Some(of_pos) = stem.rfind("-of-") {
            let total_part = &stem[of_pos + 4..];
            if total_part.len() == 5 && of_pos >= 6 && stem.as_bytes()[of_pos - 6] == b'-' {
                let idx_part = &stem[of_pos - 5..of_pos];
                if idx_part.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(total) = total_part.parse::<usize>() {
                        let prefix = &stem[..of_pos - 6];
                        if let Some(dir) = first.parent() {
                            let mut out = Vec::new();
                            for i in 1..=total {
                                let cand = dir.join(format!("{}-{:05}-of-{:05}.gguf", prefix, i, total));
                                if cand.exists() {
                                    out.push(cand);
                                }
                            }
                            if !out.is_empty() {
                                return out;
                            }
                        }
                    }
                }
            }
        }
    }
    vec![first.to_path_buf()]
}

pub fn parse_gguf(path: &Path) -> io::Result<GgufModel> {
    let shard_paths = discover_shards(path);
    let mut shards = Vec::new();
    let mut tensors = Vec::new();
    let mut max_layer: usize = 0;
    let mut is_moe = false;
    let mut has_engram = false;

    for (s_idx, sp) in shard_paths.iter().enumerate() {
        let f = File::open(sp)?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Not a GGUF file"));
        }
        let version = read_u32(&mut r)?;
        if version < 2 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Unsupported GGUF version"));
        }
        let tensor_count = read_u64(&mut r)?;
        let kv_count = read_u64(&mut r)?;

        let kv_start = r.stream_position()?;
        let mut alignment = 32u64;
        for _ in 0..kv_count {
            let k = read_str(&mut r)?;
            let vt = read_u32(&mut r)?;
            let val = skip_or_read_val(&mut r, vt)?;
            if k == "general.alignment" {
                if let Some(a) = val {
                    if a > 0 {
                        alignment = a;
                    }
                }
            }
            if k.ends_with(".expert_count") {
                if let Some(ec) = val {
                    if ec > 0 {
                        is_moe = true;
                    }
                }
            }
        }
        let kv_end = r.stream_position()?;
        r.seek(SeekFrom::Start(kv_start))?;
        let mut kv_raw = vec![0u8; (kv_end - kv_start) as usize];
        r.read_exact(&mut kv_raw)?;

        let mut local_tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = read_str(&mut r)?;
            let ndims = read_u32(&mut r)?;
            let mut dims = Vec::with_capacity(ndims as usize);
            let mut n_elems = 1u64;
            for _ in 0..ndims {
                let d = read_u64(&mut r)?;
                dims.push(d);
                n_elems = n_elems.saturating_mul(d);
            }
            let type_id = read_u32(&mut r)?;
            let rel_offset = read_u64(&mut r)?;
            let (tname, bs, tbytes) = ggml_type_info(type_id);
            let blocks = n_elems.div_ceil(bs);
            let size_bytes = blocks * tbytes;
            let (layer_idx, role) = classify_tensor(&name);
            if let Some(l) = layer_idx {
                if l + 1 > max_layer {
                    max_layer = l + 1;
                }
            }
            if role == "routed_exp" {
                is_moe = true;
            } else if role == "engram_table" {
                has_engram = true;
            }
            local_tensors.push(TensorMeta {
                name,
                dims,
                type_id,
                type_name: tname.to_string(),
                n_elems,
                size_bytes,
                shard_idx: s_idx,
                rel_offset,
                file_offset: 0,
                layer_idx,
                role: role.to_string(),
            });
        }

        let header_end = r.stream_position()?;
        let data_start = header_end.div_ceil(alignment) * alignment;
        for mut tm in local_tensors {
            tm.file_offset = data_start + tm.rel_offset;
            tensors.push(tm);
        }

        shards.push(ShardHeader {
            path: sp.clone(),
            version,
            alignment,
            data_start,
            kv_raw_bytes: kv_raw,
            kv_count,
        });
    }

    Ok(GgufModel {
        shards,
        tensors,
        is_moe,
        has_engram,
        block_count: max_layer,
    })
}

#[derive(Clone, Debug)]
pub struct HotRange {
    pub shard: usize,
    pub offset: u64,
    pub length: u64,
    pub tier: u8,
}

pub fn export_nvme_index(model: &GgufModel, out_path: &Path) -> io::Result<()> {
    let n_layers = model.block_count.max(1);
    let edge_lo = (n_layers as f64 * 0.20) as usize;
    let edge_hi = (n_layers as f64 * 0.85) as usize;

    let mut hot: Vec<(u8, &TensorMeta)> = model
        .tensors
        .iter()
        .filter(|t| t.size_bytes > 0)
        .filter_map(|t| match t.role.as_str() {
            "critical" | "shared_exp" => Some((0u8, t)),
            "routed_exp" => {
                let l = t.layer_idx.unwrap_or(0);
                if l < edge_lo || l >= edge_hi {
                    Some((1u8, t))
                } else {
                    None
                }
            }
            _ => None,
        })
        .collect();
    hot.sort_by_key(|(tier, t)| (*tier, t.shard_idx, t.file_offset));

    let mut ranges: Vec<HotRange> = Vec::new();
    for (tier, t) in hot {
        if let Some(last) = ranges.last_mut() {
            if last.tier == tier
                && last.shard == t.shard_idx
                && t.file_offset <= last.offset + last.length + 256 * 1024
            {
                let end = (last.offset + last.length).max(t.file_offset + t.size_bytes);
                last.length = end - last.offset;
                continue;
            }
        }
        ranges.push(HotRange {
            shard: t.shard_idx,
            offset: t.file_offset,
            length: t.size_bytes,
            tier,
        });
    }

    let hot_mb: f64 = ranges
        .iter()
        .filter(|r| r.tier == 0)
        .map(|r| r.length as f64)
        .sum::<f64>()
        / (1024.0 * 1024.0);
    let mut f = File::create(out_path)?;
    writeln!(f, "{{")?;
    writeln!(f, "  \"shards\": [")?;
    for (i, sh) in model.shards.iter().enumerate() {
        let mut escaped = String::with_capacity(sh.path.as_os_str().len() + 8);
        for ch in sh.path.to_string_lossy().chars() {
            match ch {
                '\\' => escaped.push_str("\\\\"),
                '"' => escaped.push_str("\\\""),
                '\n' => escaped.push_str("\\n"),
                '\r' => escaped.push_str("\\r"),
                '\t' => escaped.push_str("\\t"),
                c if (c as u32) < 0x20 => escaped.push_str(&format!("\\u{:04x}", c as u32)),
                c => escaped.push(c),
            }
        }
        let comma = if i + 1 < model.shards.len() { "," } else { "" };
        writeln!(f, "    \"{}\"{}", escaped, comma)?;
    }
    writeln!(f, "  ],")?;
    writeln!(f, "  \"random_access\": {},", if model.is_moe || model.has_engram { "true" } else { "false" })?;
    writeln!(f, "  \"hot_ranges\": [")?;
    for (i, r) in ranges.iter().enumerate() {
        let comma = if i + 1 < ranges.len() { "," } else { "" };
        writeln!(
            f,
            "    {{\"shard\": {}, \"offset\": {}, \"length\": {}, \"tier\": {}}}{}",
            r.shard, r.offset, r.length, r.tier, comma
        )?;
    }
    writeln!(f, "  ],")?;
    writeln!(f, "  \"hot_total_mb\": {:.2}", hot_mb)?;
    writeln!(f, "}}")?;
    Ok(())
}

fn exec_sub_order(name: &str) -> u8 {
    if name.contains("norm") && !name.contains("_shexp") {
        0
    } else if name.contains("hc_attn") || name.contains("attn_") || name.contains("ssm_") || name.contains("wq") || name.contains("wk") || name.contains("wv") || name.contains("wo") {
        1
    } else if name.contains("hc_ffn") || name.contains("gate_inp") {
        2
    } else if name.contains("_shexp") || name.contains("shared_expert") {
        3
    } else if name.contains("down_exps") {
        4
    } else if name.contains("gate_exps") || name.contains("up_exps") || name.contains("gate_up_exps") {
        5
    } else {
        6
    }
}

fn write_kv_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u64).to_le_bytes());
    out.extend_from_slice(b);
}

fn filter_and_augment_kvs(
    kv_raw: &[u8],
    kv_count: u64,
    include_base_kvs: bool,
    force_alignment: u32,
    split_meta: Option<(u16, u16, i32)>,
) -> io::Result<(u64, Vec<u8>)> {
    let mut out = Vec::with_capacity(if include_base_kvs { kv_raw.len() + 128 } else { 128 });
    let mut out_count = 0u64;

    if include_base_kvs && kv_count > 0 {
        let mut cur = Cursor::new(kv_raw);
        for _ in 0..kv_count {
            let entry_start = cur.position() as usize;
            let key = read_str(&mut cur)?;
            let vt = read_u32(&mut cur)?;
            skip_or_read_val(&mut cur, vt)?;
            let entry_end = cur.position() as usize;
            if key == "general.alignment" || key.starts_with("split.") {
                continue;
            }
            out.extend_from_slice(&kv_raw[entry_start..entry_end]);
            out_count += 1;
        }
    }

    // general.alignment (GGUF_TYPE_UINT32 = 4)
    write_kv_str(&mut out, "general.alignment");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&force_alignment.to_le_bytes());
    out_count += 1;

    if let Some((split_no, split_count, total_tensors)) = split_meta {
        write_kv_str(&mut out, "split.no");
        out.extend_from_slice(&2u32.to_le_bytes()); // UINT16
        out.extend_from_slice(&split_no.to_le_bytes());
        out_count += 1;

        write_kv_str(&mut out, "split.count");
        out.extend_from_slice(&2u32.to_le_bytes()); // UINT16
        out.extend_from_slice(&split_count.to_le_bytes());
        out_count += 1;

        write_kv_str(&mut out, "split.tensors.count");
        out.extend_from_slice(&5u32.to_le_bytes()); // INT32
        out.extend_from_slice(&total_tensors.to_le_bytes());
        out_count += 1;
    }

    Ok((out_count, out))
}

fn split_output_paths(dst_path: &Path, split_count: usize) -> Vec<PathBuf> {
    if split_count <= 1 {
        return vec![dst_path.to_path_buf()];
    }
    let dir = dst_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = dst_path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let clean_stem = if let Some(p) = stem.rfind("-00001-of-") {
        &stem[..p]
    } else {
        stem
    };
    (1..=split_count)
        .map(|idx| dir.join(format!("{}-{:05}-of-{:05}.gguf", clean_stem, idx, split_count)))
        .collect()
}

fn write_gguf_shard(
    out_path: &Path,
    version: u32,
    align: u64,
    kv_count: u64,
    kv_bytes: &[u8],
    shard_tensors: &[&TensorMeta],
    src_files: &mut [File],
    copy_buf: &mut [u8],
) -> io::Result<()> {
    let mut new_offsets: HashMap<&str, u64> = HashMap::with_capacity(shard_tensors.len());
    let mut cur_rel = 0u64;
    for t in shard_tensors {
        new_offsets.insert(t.name.as_str(), cur_rel);
        cur_rel = (cur_rel + t.size_bytes).div_ceil(align) * align;
    }

    let mut out = io::BufWriter::with_capacity(8 * 1024 * 1024, File::create(out_path)?);
    out.write_all(b"GGUF")?;
    out.write_all(&version.to_le_bytes())?;
    out.write_all(&(shard_tensors.len() as u64).to_le_bytes())?;
    out.write_all(&kv_count.to_le_bytes())?;
    out.write_all(kv_bytes)?;

    for t in shard_tensors {
        let nb = t.name.as_bytes();
        out.write_all(&(nb.len() as u64).to_le_bytes())?;
        out.write_all(nb)?;
        out.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        for d in &t.dims {
            out.write_all(&d.to_le_bytes())?;
        }
        out.write_all(&t.type_id.to_le_bytes())?;
        let off = new_offsets[t.name.as_str()];
        out.write_all(&off.to_le_bytes())?;
    }

    let pos = out.stream_position()?;
    let pad = pos.div_ceil(align) * align - pos;
    if pad > 0 {
        out.write_all(&vec![0u8; pad as usize])?;
    }

    for t in shard_tensors {
        let src_f = &mut src_files[t.shard_idx];
        src_f.seek(SeekFrom::Start(t.file_offset))?;
        let mut rem = t.size_bytes;
        while rem > 0 {
            let chunk = (rem as usize).min(copy_buf.len());
            src_f.read_exact(&mut copy_buf[..chunk])?;
            out.write_all(&copy_buf[..chunk])?;
            rem -= chunk as u64;
        }
        let tail_pad = t.size_bytes.div_ceil(align) * align - t.size_bytes;
        if tail_pad > 0 {
            out.write_all(&vec![0u8; tail_pad as usize])?;
        }
    }
    out.flush()?;
    Ok(())
}

/// Reorder GGUF tensors into 4KB-aligned hot-first layout, optionally splitting hot/cold shards.
pub fn repack_hot_first(src_path: &Path, dst_path: &Path, hot_gb: Option<f64>) -> io::Result<Vec<PathBuf>> {
    let model = parse_gguf(src_path)?;
    if model.shards.is_empty() || model.tensors.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty GGUF model"));
    }
    let sh0 = &model.shards[0];
    let mut ordered: Vec<&TensorMeta> = model.tensors.iter().collect();
    let n_layers = model.block_count.max(1);
    let hot_cut_lo = (n_layers as f64 * 0.25) as usize;
    let hot_cut_hi = (n_layers as f64 * 0.85) as usize;

    ordered.sort_by_key(|t| {
        let prio: u8 = match t.role.as_str() {
            "critical" => 0,
            "shared_exp" => 1,
            "routed_exp" => {
                let l = t.layer_idx.unwrap_or(0);
                if l < hot_cut_lo || l >= hot_cut_hi { 2 } else { 3 }
            }
            _ => 4, // engram_table last
        };
        (prio, t.layer_idx.unwrap_or(0), exec_sub_order(&t.name), t.file_offset)
    });

    let align = sh0.alignment.max(4096);
    let total_tensors = ordered.len();

    let buckets: Vec<Vec<&TensorMeta>> = if let Some(limit_gb) = hot_gb {
        let budget_bytes = ((limit_gb.max(0.000001)) * 1024.0 * 1024.0 * 1024.0) as u64;
        let mut hot = Vec::new();
        let mut cold = Vec::new();
        let mut acc = 0u64;
        let mut spilled = false;
        for (idx, t) in ordered.into_iter().enumerate() {
            let padded = t.size_bytes.div_ceil(align) * align;
            if !spilled && (idx == 0 || (acc + padded <= budget_bytes && t.role != "engram_table")) {
                acc += padded;
                hot.push(t);
            } else {
                spilled = true;
                cold.push(t);
            }
        }
        if cold.is_empty() {
            vec![hot]
        } else {
            vec![hot, cold]
        }
    } else {
        vec![ordered]
    };

    let split_count = buckets.len();
    let out_paths = split_output_paths(dst_path, split_count);
    let mut src_files: Vec<File> = model
        .shards
        .iter()
        .map(|s| File::open(&s.path))
        .collect::<io::Result<Vec<_>>>()?;
    let mut copy_buf = vec![0u8; 8 * 1024 * 1024];

    for (i, (out_p, shard_tensors)) in out_paths.iter().zip(buckets.iter()).enumerate() {
        let split_meta = if split_count > 1 {
            Some((i as u16, split_count as u16, total_tensors as i32))
        } else {
            None
        };
        let (kv_c, kv_b) = filter_and_augment_kvs(
            &sh0.kv_raw_bytes,
            sh0.kv_count,
            i == 0,
            align as u32,
            split_meta,
        )?;
        write_gguf_shard(
            out_p,
            sh0.version,
            align,
            kv_c,
            &kv_b,
            shard_tensors,
            &mut src_files,
            &mut copy_buf,
        )?;
    }

    Ok(out_paths)
}

pub fn repack_hot_first_single(src_path: &Path, dst_path: &Path) -> io::Result<()> {
    repack_hot_first(src_path, dst_path, None).map(|_| ())
}

pub fn format_inspect_summary(model: &GgufModel) -> String {
    let mut crit_b = 0u64;
    let mut sh_b = 0u64;
    let mut rt_b = 0u64;
    let mut eng_b = 0u64;
    for t in &model.tensors {
        match t.role.as_str() {
            "critical" => crit_b += t.size_bytes,
            "shared_exp" => sh_b += t.size_bytes,
            "routed_exp" => rt_b += t.size_bytes,
            _ => eng_b += t.size_bytes,
        }
    }
    let gb = 1024.0 * 1024.0 * 1024.0;
    format!(
        "shards={} tensors={} layers={} moe={} critical_gb={:.2} shared_gb={:.2} routed_gb={:.2} engram_gb={:.2}",
        model.shards.len(),
        model.tensors.len(),
        model.block_count,
        model.is_moe,
        crit_b as f64 / gb,
        sh_b as f64 / gb,
        rt_b as f64 / gb,
        eng_b as f64 / gb
    )
}
