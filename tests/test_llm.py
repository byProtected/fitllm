"""Tests for GGUF inspection, quant planning, memory placement, and Rust tools."""

from __future__ import annotations

import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fitllm.gguf import build_quant_plan, export_nvme_index, inspect_gguf
from fitllm.hardware import CpuInfo, GpuDevice, HardwareProfile, HardwareTier, StorageInfo
from fitllm.placement import plan_gguf_runtime
from fitllm.runner import build_server_command, find_binaries
from fitllm.runtime import _asset_urls, required_backends


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_moe_gguf(
    path: Path, n_layers: int = 8, exp_count: int = 64, write_full_payload: bool = False
) -> None:
    kv_entries = [
        ("general.architecture", 8, _pack_str("qwen3moe")),
        ("general.name", 8, _pack_str("Synthetic-MoE")),
        ("qwen3moe.block_count", 4, struct.pack("<I", n_layers)),
        ("qwen3moe.context_length", 4, struct.pack("<I", 32768)),
        ("qwen3moe.embedding_length", 4, struct.pack("<I", 2048)),
        ("qwen3moe.attention.head_count_kv", 4, struct.pack("<I", 4)),
        ("qwen3moe.expert_count", 4, struct.pack("<I", exp_count)),
        ("qwen3moe.expert_used_count", 4, struct.pack("<I", 8)),
    ]

    dim_main = 32 if write_full_payload else 2048
    dim_vocab = 64 if write_full_payload else 32768
    dim_ff = 16 if write_full_payload else 1024

    tensors = [("token_embd.weight", [dim_main, dim_vocab], 30)]
    for l in range(n_layers):
        tensors.append((f"blk.{l}.attn_q.weight", [dim_main, dim_main], 30))
        tensors.append((f"blk.{l}.ffn_gate_inp.weight", [dim_main, exp_count], 0))
        tensors.append((f"blk.{l}.ffn_up_shexp.weight", [dim_main, dim_main], 30))
        tensors.append((f"blk.{l}.ffn_gate_exps.weight", [dim_main, dim_ff, exp_count], 30))

    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", len(tensors)))
        f.write(struct.pack("<Q", len(kv_entries)))
        for k, vtype, raw in kv_entries:
            f.write(_pack_str(k))
            f.write(struct.pack("<I", vtype))
            f.write(raw)
        offset = 0
        for name, dims, tid in tensors:
            elems = 1
            for d in dims:
                elems *= d
            b_sz = elems * (4 if tid == 0 else 2)
            f.write(_pack_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<I", tid))
            f.write(struct.pack("<Q", offset))
            offset += ((b_sz + 31) // 32) * 32 if write_full_payload else 1024
        pos = f.tell()
        pad = ((pos + 31) // 32) * 32 - pos
        if pad:
            f.write(b"\x00" * pad)
        f.write(b"\x01" * offset if write_full_payload else b"\x00" * 4096)


def _make_hw(tier: HardwareTier, vram_mb: int = 0, ram_gb: float = 24.0, vendor: str = "nvidia") -> HardwareProfile:
    gpus = []
    if tier in (HardwareTier.DGPU_LOW_VRAM, HardwareTier.DGPU_HIGH_VRAM):
        gpus.append(GpuDevice(name="Test GPU", vendor=vendor, device_type="discrete", vram_mb=vram_mb, api_backends=["cuda", "vulkan"], uma=False))
    elif tier == HardwareTier.IGPU_UMA:
        gpus.append(GpuDevice(name="Test iGPU", vendor="intel", device_type="integrated", vram_mb=int(ram_gb * 512), api_backends=["vulkan", "openvino"], uma=True))
    return HardwareProfile(
        os_name="Windows",
        cpu=CpuInfo(name="Test CPU", arch="amd64", physical_cores=8, logical_cores=16, isa_flags=["avx2", "avx_vnni"]),
        ram_total_gb=ram_gb,
        ram_available_gb=ram_gb * 0.7,
        gpus=gpus,
        has_npu=False,
        npu_name="",
        storage=StorageInfo(path=".", free_gb=500.0, bus_type="NVMe"),
        tier=tier,
        toolchains={},
    )


class LlmTests(unittest.TestCase):
    def test_gguf_inspect_and_quant_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "test-moe.gguf"
            _write_synthetic_moe_gguf(gguf, n_layers=8, exp_count=64)
            s = inspect_gguf(gguf)
            self.assertTrue(s.is_moe)
            self.assertEqual(s.block_count, 8)
            self.assertEqual(s.expert_count, 64)
            self.assertEqual(s.dominant_type, "BF16")
            qplan = build_quant_plan(s, target_budget_gb=1.0)
            self.assertTrue(qplan.can_requantize_cleanly)
            self.assertTrue(any("ffn_gate_inp=q8_0" in r for r in qplan.tensor_rules))
            self.assertLess(qplan.predicted_total_gb, s.total_gb)

    def test_vram_plus_ram_hybrid_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "test-moe.gguf"
            _write_synthetic_moe_gguf(gguf, n_layers=8, exp_count=64)
            s = inspect_gguf(gguf)
            hw = _make_hw(HardwareTier.DGPU_LOW_VRAM, vram_mb=3072, ram_gb=32.0)
            placement = plan_gguf_runtime(hw, s, target_ctx=8192)
            self.assertEqual(placement.engine_kind, "llama_vulkan")
            self.assertIn("-ngl", placement.device_flags)
            self.assertGreater(len(placement.override_tensors), 0)
            self.assertEqual(placement.nvme_spill_gb, 0.0)

    def test_vram_high_resident_fast_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "test-moe.gguf"
            _write_synthetic_moe_gguf(gguf, n_layers=8, exp_count=64)
            s = inspect_gguf(gguf)
            hw = _make_hw(HardwareTier.DGPU_HIGH_VRAM, vram_mb=16384, ram_gb=64.0)
            placement = plan_gguf_runtime(hw, s, target_ctx=8192)
            self.assertEqual(placement.override_tensors, [])
            self.assertEqual(placement.ram_used_gb, 0.0)

    def test_igpu_uma_routing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "test-moe.gguf"
            _write_synthetic_moe_gguf(gguf, n_layers=8, exp_count=64)
            s = inspect_gguf(gguf)
            hw = _make_hw(HardwareTier.IGPU_UMA, ram_gb=24.0)
            placement = plan_gguf_runtime(hw, s, target_ctx=8192)
            self.assertIn("Vulkan0", placement.device_flags)

            s_big = inspect_gguf(gguf)
            s_big.total_size_bytes = 12 * (1024 ** 3)
            pl_big = plan_gguf_runtime(hw, s_big, target_ctx=8192)
            self.assertEqual(pl_big.device_flags, ["-ngl", "0"])

    def test_igpu_uma_prefetch_binary(self) -> None:
        bins = find_binaries()
        pf = bins["prefetch"]["exe"]
        if pf is None:
            self.skipTest("fit_nvme binary not built in bin/")
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "test-moe.gguf"
            _write_synthetic_moe_gguf(gguf, n_layers=8, exp_count=64)
            s = inspect_gguf(gguf)
            proc = subprocess.run([str(pf), "--once", "--chunk-mb", "1", str(gguf)], capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("warming 1 shard(s)", proc.stdout)

            idx = export_nvme_index(s, Path(td) / "test.fitidx.json")
            proc_idx = subprocess.run([str(pf), "--once", "--index", str(idx)], capture_output=True, text=True, timeout=10)
            self.assertEqual(proc_idx.returncode, 0, proc_idx.stderr)
            self.assertIn("zone-targeted mode:", proc_idx.stdout)

    def test_turboquant_ik_llama_and_mtp_selection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "test-moe.gguf"
            _write_synthetic_moe_gguf(gguf, n_layers=8, exp_count=64)
            s = inspect_gguf(gguf)
            hw_cpu = _make_hw(HardwareTier.CPU_RAM_ONLY, ram_gb=24.0)
            pl_tq = plan_gguf_runtime(hw_cpu, s, target_ctx=8192, prefer_turboquant=True, has_turboquant_bin=True)
            self.assertEqual(pl_tq.engine_kind, "turboquant")
            self.assertIn(pl_tq.kv_config.cache_type_k, ("turbo2", "turbo3"))

            s_kt = inspect_gguf(gguf)
            s_kt.dominant_type = "IQ2_KT"
            hw_uma = _make_hw(HardwareTier.IGPU_UMA, ram_gb=24.0)
            pl_ik = plan_gguf_runtime(hw_uma, s_kt, target_ctx=8192, has_ik_llama_bin=True)
            self.assertEqual(pl_ik.engine_kind, "ik_llama")
            self.assertGreater(pl_ik.moe_cache_mib, 0)

            mtp = Path(td) / "mtp-test.gguf"
            mtp.write_bytes(b"GGUF")
            pl_mtp = plan_gguf_runtime(hw_uma, s, target_ctx=8192)
            self.assertIn("draft-mtp", pl_mtp.speculative_flags)
            self.assertIn(str(mtp), pl_mtp.speculative_flags)

            s_big = inspect_gguf(gguf)
            s_big.total_size_bytes = 12 * (1024 ** 3)
            pl_mtp_big = plan_gguf_runtime(hw_uma, s_big, target_ctx=8192)
            ngl_idx = pl_mtp_big.speculative_flags.index("--spec-draft-ngl")
            self.assertEqual(pl_mtp_big.speculative_flags[ngl_idx + 1], "0")

            s_huge = inspect_gguf(gguf)
            s_huge.total_size_bytes = 22 * (1024 ** 3)
            pl_tight = plan_gguf_runtime(hw_uma, s_huge, target_ctx=8192)
            self.assertIn("ngram-simple", pl_tight.speculative_flags)

            plan_stub = {
                "model_path": str(gguf),
                "shards": [str(gguf)],
                "engine_kind": "llama_vulkan",
                "device_flags": ["-ngl", "0"],
                "override_tensors": [],
                "moe_cache_mib": 0,
                "kv_cache": {"k": "q8_0", "v": "q8_0", "ctx": 4096},
                "speculative_flags": [],
                "nvme_spill_gb": 0.0,
                "env_vars": {},
            }
            fake_bins = {
                "llama_cuda": {"server": None, "quantize": None},
                "llama_rocm": {"server": None, "quantize": None},
                "llama_vulkan": {"server": Path("llama-server.exe"), "quantize": None, "cli": None, "bench": None},
                "turboquant": {"server": None, "quantize": None},
                "ik_llama": {"server": None, "quantize": None, "bench": None, "cli": None},
                "prefetch": {"exe": None},
                "rust": {"nvme": None, "sysmon": None, "grep": None},
            }
            with mock.patch("fitllm.runner.find_binaries", return_value=fake_bins):
                cmd_fast, _ = build_server_command(plan_stub, port=9999, hw=hw_uma, reasoning_budget=0)
            self.assertIn("--reasoning-budget", cmd_fast)

            hw_nv = _make_hw(HardwareTier.DGPU_LOW_VRAM, vram_mb=12288, ram_gb=16.0)
            pl_cu = plan_gguf_runtime(hw_nv, s, target_ctx=8192, has_cuda_bin=True)
            self.assertEqual(pl_cu.engine_kind, "llama_cuda")

    def test_rust_nvme_repack_and_sysmon(self) -> None:
        bins = find_binaries()
        nvme_exe = bins["rust"]["nvme"]
        sysmon_exe = bins["rust"]["sysmon"]
        grep_exe = bins["rust"]["grep"]
        if not (nvme_exe and sysmon_exe and grep_exe):
            self.skipTest("Rust binaries not built in bin/")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            dst = Path(td) / "repacked.gguf"
            idx = Path(td) / "src.fitidx.json"
            _write_synthetic_moe_gguf(src, n_layers=4, exp_count=8, write_full_payload=True)

            r_idx = subprocess.run([str(nvme_exe), "index", str(src), str(idx)], capture_output=True, text=True, timeout=10)
            self.assertEqual(r_idx.returncode, 0, r_idx.stderr)
            self.assertTrue(idx.exists())

            r_rep = subprocess.run([str(nvme_exe), "repack", str(src), str(dst)], capture_output=True, text=True, timeout=10)
            self.assertEqual(r_rep.returncode, 0, r_rep.stderr)
            self.assertTrue(dst.exists())
            re_summary = inspect_gguf(dst)
            self.assertEqual(re_summary.block_count, 4)
            self.assertEqual(re_summary.tensors[0].role, "critical")

            split_base = Path(td) / "split_hot.gguf"
            r_split = subprocess.run(
                [str(nvme_exe), "repack", str(dst), str(split_base), "--hot-gb", "0.00001"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(r_split.returncode, 0, r_split.stderr)
            sh1 = Path(td) / "split_hot-00001-of-00002.gguf"
            sh2 = Path(td) / "split_hot-00002-of-00002.gguf"
            self.assertTrue(sh1.exists() and sh2.exists(), r_split.stdout)
            split_summary = inspect_gguf(sh1)
            self.assertEqual(len(split_summary.files), 2)
            self.assertEqual(split_summary.block_count, 4)
            self.assertEqual(len(split_summary.tensors), len(re_summary.tensors))

        r_mon = subprocess.run([str(sysmon_exe), "--once", "--interval-ms", "100"], capture_output=True, text=True, timeout=10)
        self.assertEqual(r_mon.returncode, 0, r_mon.stderr)
        self.assertIn("TOTAL PC LOAD", r_mon.stdout)

    def test_cross_platform_runtime_asset_resolution(self) -> None:
        win_urls = _asset_urls("Windows", "amd64")
        lin_urls = _asset_urls("Linux", "x86_64")
        mac_urls = _asset_urls("Darwin", "arm64")
        self.assertIn("llama_cuda", win_urls)
        self.assertIn("llama_cuda", lin_urls)
        self.assertIn("llama_vulkan", mac_urls)

        hw_nv = _make_hw(HardwareTier.DGPU_LOW_VRAM, vram_mb=8192, ram_gb=32.0, vendor="nvidia")
        packs = required_backends(hw_nv)
        self.assertEqual(packs[0], "llama_cuda")


if __name__ == "__main__":
    unittest.main()
