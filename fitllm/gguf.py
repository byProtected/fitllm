"""GGUF v2/v3 parser, tensor role classifier, and quant plan builder."""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"

# ggml_type id -> (name, block_elements, block_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

TARGET_BYTES_PER_ELEM: Dict[str, float] = {
    "q8_0": 1.0625,
    "q6_k": 0.8203,
    "q5_k": 0.6875,
    "q4_k": 0.5625,
    "iq4_xs": 0.53125,
    "iq4_nl": 0.5625,
    "q3_k": 0.4297,
    "iq3_s": 0.4297,
    "iq3_ks": 0.415,
    "iq3_xs": 0.406,
    "iq3_xxs": 0.3828,
    "iq2_s": 0.3203,
    "iq2_ks": 0.305,
    "iq2_xs": 0.2891,
    "iq2_kt": 0.265,
    "iq2_xxs": 0.2578,
    "iq1_kt": 0.215,
    "iq1_m": 0.2188,
    "iq1_s": 0.1953,
}

_SCALAR_FMTS: Dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<B",
    10: "<Q",
    11: "<q",
    12: "<d",
}


@dataclass
class GgufTensorInfo:
    name: str
    dims: List[int]
    ggml_type_id: int
    ggml_type_name: str
    n_elements: int
    size_bytes: int
    layer_idx: Optional[int]
    role: str  # critical | shared_exp | routed_exp | engram_table
    shard_idx: int = 0
    file_offset: int = 0


@dataclass
class GgufSummary:
    files: List[str]
    architecture: str
    model_name: str
    block_count: int
    context_length: int
    embedding_length: int
    head_count_kv: int
    expert_count: int
    expert_used_count: int
    total_size_bytes: int
    critical_bytes: int
    shared_exp_bytes: int
    routed_exp_bytes: int
    engram_bytes: int
    dominant_type: str
    head_count: int = 0
    key_length: int = 0
    value_length: int = 0
    kv_lora_rank: int = 0
    tensors: List[GgufTensorInfo] = field(default_factory=list)

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0 or self.routed_exp_bytes > 0

    @property
    def total_gb(self) -> float:
        return round(self.total_size_bytes / (1024 ** 3), 2)


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f: BinaryIO) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _read_value(f: BinaryIO, vtype: int):
    if vtype == 8:
        return _read_str(f)
    if vtype == 7:
        return bool(struct.unpack("<B", f.read(1))[0])
    if vtype in _SCALAR_FMTS:
        fmt = _SCALAR_FMTS[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 9:
        elem_type = _read_u32(f)
        count = _read_u64(f)
        # Skip large vocab arrays without materializing them in Python.
        if elem_type in _SCALAR_FMTS and count > 64:
            f.seek(struct.calcsize(_SCALAR_FMTS[elem_type]) * count, 1)
            return f"<array[{count}]>"
        if elem_type == 8 and count > 64:
            for _ in range(count):
                n = _read_u64(f)
                f.seek(n, 1)
            return f"<str_array[{count}]>"
        return [_read_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _classify_tensor(name: str) -> tuple[Optional[int], str]:
    m = re.match(r"^blk\.(\d+)\.", name)
    layer = int(m.group(1)) if m else None
    if "_exps" in name:
        return layer, "routed_exp"
    if "_shexp" in name or "shared_expert" in name:
        return layer, "shared_exp"
    if any(k in name for k in ("per_layer_token_embd", "ple_key", "ple_value", "engram", "ngram_embd")):
        return layer, "engram_table"
    return layer, "critical"


def _calc_tensor_bytes(dims: List[int], type_id: int) -> tuple[int, int, str]:
    n_elems = 1
    for d in dims:
        n_elems *= d
    tname, bs, tbytes = GGML_TYPES.get(type_id, (f"TYPE_{type_id}", 1, 2))
    blocks = (n_elems + bs - 1) // bs
    return n_elems, blocks * tbytes, tname


def discover_gguf_shards(path: Path) -> List[Path]:
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name, re.IGNORECASE)
    if not m:
        return [path]
    prefix, total = m.group(1), int(m.group(3))
    shards = [
        cand
        for idx in range(1, total + 1)
        if (cand := path.parent / f"{prefix}-{idx:05d}-of-{total:05d}.gguf").exists()
    ]
    return shards or [path]


def inspect_gguf(path: str | Path) -> GgufSummary:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GGUF file not found: {p}")

    shards = discover_gguf_shards(p)
    meta: Dict[str, object] = {}
    tensors: List[GgufTensorInfo] = []
    type_bytes_acc: Dict[str, int] = {}
    compute_type_bytes_acc: Dict[str, int] = {}

    for shard_idx, shard in enumerate(shards):
        with shard.open("rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise ValueError(f"Not a GGUF file: {shard}")
            version = _read_u32(f)
            if version < 2:
                raise ValueError(f"Unsupported GGUF v{version}: {shard}")
            tensor_count = _read_u64(f)
            kv_count = _read_u64(f)

            shard_alignment = 32
            for _ in range(kv_count):
                k = _read_str(f)
                vtype = _read_u32(f)
                val = _read_value(f, vtype)
                if k == "general.alignment" and isinstance(val, int) and val > 0:
                    shard_alignment = val
                if shard_idx == 0:
                    meta[k] = val

            shard_tensors: List[tuple[GgufTensorInfo, int]] = []
            for _ in range(tensor_count):
                tname = _read_str(f)
                n_dims = _read_u32(f)
                dims = [_read_u64(f) for _ in range(n_dims)]
                type_id = _read_u32(f)
                rel_offset = _read_u64(f)
                n_elems, size_b, gtype = _calc_tensor_bytes(dims, type_id)
                layer_idx, role = _classify_tensor(tname)
                ti = GgufTensorInfo(
                    name=tname,
                    dims=dims,
                    ggml_type_id=type_id,
                    ggml_type_name=gtype,
                    n_elements=n_elems,
                    size_bytes=size_b,
                    layer_idx=layer_idx,
                    role=role,
                    shard_idx=shard_idx,
                )
                shard_tensors.append((ti, rel_offset))
                type_bytes_acc[gtype] = type_bytes_acc.get(gtype, 0) + size_b
                if role != "engram_table":
                    compute_type_bytes_acc[gtype] = compute_type_bytes_acc.get(gtype, 0) + size_b

            header_end = f.tell()
            data_start = ((header_end + shard_alignment - 1) // shard_alignment) * shard_alignment
            for ti, rel_off in shard_tensors:
                ti.file_offset = data_start + rel_off
                tensors.append(ti)

    arch = str(meta.get("general.architecture", "llama"))
    name = str(meta.get("general.name", p.stem))
    block_count = int(meta.get(f"{arch}.block_count", 0) or 0)
    if block_count == 0 and tensors:
        layers = [t.layer_idx for t in tensors if t.layer_idx is not None]
        block_count = (max(layers) + 1) if layers else 0

    ctx_len = int(meta.get(f"{arch}.context_length", 8192) or 8192)
    emb_len = int(meta.get(f"{arch}.embedding_length", 4096) or 4096)
    head_count = int(meta.get(f"{arch}.attention.head_count", 0) or 0)
    kv_heads = int(meta.get(f"{arch}.attention.head_count_kv", 8) or 8)
    key_len = int(meta.get(f"{arch}.attention.key_length", 0) or 0)
    val_len = int(meta.get(f"{arch}.attention.value_length", 0) or 0)
    kv_lora_rank = int(meta.get(f"{arch}.attention.kv_lora_rank", 0) or 0)
    exp_count = int(meta.get(f"{arch}.expert_count", 0) or 0)
    exp_used = int(meta.get(f"{arch}.expert_used_count", 0) or 0)

    crit_b = sum(t.size_bytes for t in tensors if t.role == "critical")
    sh_b = sum(t.size_bytes for t in tensors if t.role == "shared_exp")
    rt_b = sum(t.size_bytes for t in tensors if t.role == "routed_exp")
    eng_b = sum(t.size_bytes for t in tensors if t.role == "engram_table")
    total_b = crit_b + sh_b + rt_b + eng_b
    dom_pool = compute_type_bytes_acc or type_bytes_acc
    dominant = max(dom_pool.items(), key=lambda x: x[1])[0] if dom_pool else "UNKNOWN"

    return GgufSummary(
        files=[str(s) for s in shards],
        architecture=arch,
        model_name=name,
        block_count=block_count,
        context_length=ctx_len,
        embedding_length=emb_len,
        head_count_kv=kv_heads,
        expert_count=exp_count,
        expert_used_count=exp_used,
        total_size_bytes=total_b,
        critical_bytes=crit_b,
        shared_exp_bytes=sh_b,
        routed_exp_bytes=rt_b,
        engram_bytes=eng_b,
        dominant_type=dominant,
        head_count=head_count,
        key_length=key_len,
        value_length=val_len,
        kv_lora_rank=kv_lora_rank,
        tensors=tensors,
    )


@dataclass
class QuantPlan:
    base_quant: str
    tensor_rules: List[str]
    predicted_total_gb: float
    predicted_critical_gb: float
    predicted_routed_gb: float
    can_requantize_cleanly: bool
    note: str


def _crit_bpe(name: str, role: str, emb_q: str, crit_q: str = "q5_k") -> float:
    if role == "shared_exp":
        return TARGET_BYTES_PER_ELEM["q6_k" if ("down" in name or crit_q == "q6_k") else crit_q]
    if "embd" in name or "output" in name:
        return TARGET_BYTES_PER_ELEM[emb_q]
    if "gate_inp" in name:
        return TARGET_BYTES_PER_ELEM["q8_0"]
    if any(k in name for k in ("attn_v", "attn_output", "attn_k_b", "attn_kv_b")):
        return TARGET_BYTES_PER_ELEM["q8_0" if crit_q == "q6_k" else "q6_k"]
    return TARGET_BYTES_PER_ELEM[crit_q]


def build_quant_plan(
    summary: GgufSummary,
    target_budget_gb: float,
    for_ik_llama: bool = False,
    allow_extreme_quant: bool = False,
) -> QuantPlan:
    """Keep attention/router/shared/down projections accurate while fitting budget without intelligence collapse."""
    high_prec_sources = {"F32", "F16", "BF16", "Q8_0"}
    can_clean = summary.dominant_type in high_prec_sources

    n_layers = max(1, summary.block_count)
    hot_layers = set(range(0, max(1, int(n_layers * 0.20)))) | set(range(max(0, int(n_layers * 0.85)), n_layers))
    mid_layers = set(range(max(1, int(n_layers * 0.20)), max(1, int(n_layers * 0.60))))

    if for_ik_llama:
        # (base, emb_q, crit_q, hot_down, hot_up, mid_down, mid_up, cold_down, cold_up)
        tiers = [
            ("Q6_K", "q8_0", "q6_k", "q6_k", "q5_k", "q5_k", "q5_k", "q5_k", "q4_k"),
            ("Q5_K", "q8_0", "q6_k", "q5_k", "q5_k", "q5_k", "q4_k", "q4_k", "q4_k"),
            ("Q4_K", "q6_k", "q5_k", "q5_k", "q4_k", "q4_k", "iq4_xs", "iq4_xs", "iq3_ks"),
            ("IQ3_KS", "q6_k", "q5_k", "iq4_xs", "iq3_ks", "iq3_ks", "iq3_ks", "iq3_ks", "iq2_ks"),
            ("IQ2_KS", "q6_k", "q5_k", "iq3_ks", "iq2_ks", "iq2_ks", "iq2_kt", "iq2_kt", "iq2_kt"),
        ]
        if allow_extreme_quant:
            tiers.append(("IQ2_KT", "q6_k", "q5_k", "iq2_ks", "iq2_kt", "iq2_kt", "iq1_kt", "iq1_kt", "iq1_kt"))
    else:
        tiers = [
            ("Q6_K", "q8_0", "q6_k", "q6_k", "q5_k", "q5_k", "q5_k", "q5_k", "q4_k"),
            ("Q5_K", "q8_0", "q6_k", "q5_k", "q5_k", "q5_k", "q4_k", "q4_k", "q4_k"),
            ("Q4_K", "q6_k", "q5_k", "q5_k", "q4_k", "q4_k", "q4_k", "iq4_xs", "iq4_xs"),
            ("IQ4_XS", "q6_k", "q5_k", "iq4_xs", "iq4_xs", "iq4_xs", "q3_k", "iq3_s", "iq3_xs"),
            ("IQ3_XS", "q6_k", "q5_k", "iq3_s", "iq3_xs", "iq3_xs", "iq2_s", "iq2_s", "iq2_xs"),
            ("IQ2_S", "q6_k", "q5_k", "iq3_xs", "iq2_s", "iq2_s", "iq2_xs", "iq2_xs", "iq2_xxs"),
        ]
        if allow_extreme_quant:
            tiers.extend([
                ("IQ2_XS", "q6_k", "q5_k", "iq3_xs", "iq2_xs", "iq2_xs", "iq2_xxs", "iq2_xxs", "iq1_m"),
                ("IQ2_XXS", "q6_k", "q5_k", "iq2_xs", "iq2_xxs", "iq2_xxs", "iq1_m", "iq1_m", "iq1_s"),
            ])

    def _eval_tier(t_cfg: tuple[str, ...]) -> tuple[float, float]:
        _, emb_q, crit_q, h_d, h_u, m_d, m_u, c_d, c_u = t_cfg
        c_b = 0.0
        r_b = 0.0
        for t in summary.tensors:
            if t.role in ("critical", "shared_exp"):
                c_b += t.n_elements * _crit_bpe(t.name, t.role, emb_q, crit_q)
            elif t.role == "engram_table":
                r_b += t.n_elements * TARGET_BYTES_PER_ELEM["iq3_xs" if not allow_extreme_quant else "iq2_xxs"]
            else:
                l = t.layer_idx or 0
                is_down = "down" in t.name
                if l in hot_layers:
                    q = h_d if is_down else h_u
                elif l in mid_layers:
                    q = m_d if is_down else m_u
                else:
                    q = c_d if is_down else c_u
                r_b += t.n_elements * TARGET_BYTES_PER_ELEM[q]
        return c_b, r_b

    chosen = tiers[2]
    crit_b = 0.0
    routed_b = 0.0
    if target_budget_gb <= 0:
        chosen = tiers[2]
        crit_b, routed_b = _eval_tier(chosen)
    else:
        for cfg in tiers:
            cb, rb = _eval_tier(cfg)
            chosen = cfg
            crit_b, routed_b = cb, rb
            if (cb + rb) / (1024 ** 3) <= target_budget_gb:
                break

    base_quant, emb_q, crit_q, h_d, h_u, m_d, m_u, c_d, c_u = chosen
    high_attn_q = "q8_0" if crit_q == "q6_k" else "q6_k"
    rules: List[str] = [
        f"token_embd={emb_q}",
        f"output={emb_q}",
        f"attn_v={high_attn_q}",
        f"attn_output={high_attn_q}",
        f"attn_k_b={high_attn_q}",
        f"attn_kv_b={high_attn_q}",
        f"attn_.*={crit_q}",
        r"ffn_gate_inp=q8_0",
        r"ffn_down_shexp=q6_k",
        f"ffn_.*_shexp={crit_q}",
    ]

    for l in range(n_layers):
        if l in hot_layers:
            dq, uq = h_d, h_u
        elif l in mid_layers:
            dq, uq = m_d, m_u
        else:
            dq, uq = c_d, c_u
        rules.append(f"blk\\.{l}\\.ffn_down_exps={dq}")
        rules.append(f"blk\\.{l}\\.ffn_.*_exps={uq}")

    crit_gb = round(crit_b / (1024 ** 3), 2)
    routed_gb = round(routed_b / (1024 ** 3), 2)
    note = (
        "clean requantization from high-precision GGUF"
        if can_clean
        else f"source GGUF is already quantized ({summary.dominant_type}); use BF16/Q8_0 for clean requant or run directly with -ot/prefetch"
    )
    return QuantPlan(
        base_quant=base_quant,
        tensor_rules=rules,
        predicted_total_gb=round(crit_gb + routed_gb, 2),
        predicted_critical_gb=crit_gb,
        predicted_routed_gb=routed_gb,
        can_requantize_cleanly=can_clean,
        note=note,
    )


def export_nvme_index(summary: GgufSummary, out_path: str | Path) -> Path:
    """Write tiered byte-range index (.fitidx.json) covering hot and edge tensors."""
    n_layers = max(1, summary.block_count)
    edge_lo = int(n_layers * 0.20)
    edge_hi = int(n_layers * 0.85)

    tagged: List[tuple[int, GgufTensorInfo]] = []
    for t in summary.tensors:
        if t.size_bytes <= 0:
            continue
        if t.role in ("critical", "shared_exp"):
            tagged.append((0, t))
        elif t.role == "routed_exp":
            l = t.layer_idx or 0
            if l < edge_lo or l >= edge_hi:
                tagged.append((1, t))
    tagged.sort(key=lambda item: (item[0], item[1].shard_idx, item[1].file_offset))

    hot_ranges: List[dict] = []
    for tier, t in tagged:
        if (
            hot_ranges
            and hot_ranges[-1]["tier"] == tier
            and hot_ranges[-1]["shard"] == t.shard_idx
            and t.file_offset <= hot_ranges[-1]["offset"] + hot_ranges[-1]["length"] + (256 * 1024)
        ):
            end = max(hot_ranges[-1]["offset"] + hot_ranges[-1]["length"], t.file_offset + t.size_bytes)
            hot_ranges[-1]["length"] = end - hot_ranges[-1]["offset"]
        else:
            hot_ranges.append({"shard": t.shard_idx, "offset": t.file_offset, "length": t.size_bytes, "tier": tier})

    payload = {
        "shards": summary.files,
        "random_access": summary.is_moe or summary.engram_bytes > 0,
        "hot_ranges": hot_ranges,
        "hot_total_mb": round(sum(r["length"] for r in hot_ranges if r["tier"] == 0) / (1024 * 1024), 2),
    }
    p = Path(out_path)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p
