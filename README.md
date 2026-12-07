# fitllm

[Русская версия](README.ru.md)

Run large GGUF and MoE models on consumer laptops, CPU-only hosts, and low/high-VRAM GPUs without display freezes, intelligence collapse, or random disk thrashing. Zero external Python dependencies (stdlib only) + fast native Rust/C++20 utilities (0 external crates).

## Why this exists

Stock `llama-server` defaults work well only when a whole model fits comfortably in VRAM. Once you run a 20–40 GB MoE GGUF on an 8–12 GB GPU, a unified iGPU laptop, or plain CPU+RAM, four things usually go wrong:
1. Windows WMI caps reported VRAM at 4 GB, and naive iGPU Vulkan offload freezes the desktop compositor.
2. Standard GGUFs scatter hot tensors (attention, router gates, shared experts) across shards mixed with cold routed experts, causing constant page faults on mmap.
3. Aggressive 1–2 bit blanket quantization destroys reasoning and coding ability, while default CPU threading oversubscribes SMT/HT cores and starves memory bandwidth.
4. Existing launchers pull heavy Python stacks just to wrap `llama-server` and `/v1/chat/completions`.

`fitllm` probes true CPU/RAM/GPU/storage capabilities in C++20/Python, optimizes multi-engine placement (`llama.cpp`, `TurboQuant`, `ik_llama.cpp`), preserves model accuracy, reorders GGUFs to 4KB-aligned hot-first layout, and provides a lightweight streaming CLI agent.

## What's inside

- **`fitllm`** — probes true 64-bit VRAM (DXGK registry / `nvidia-smi` / `vulkaninfo`), CPUID ISA flags, memory bandwidth, and storage bus (`NVMe`/`SSD`/`HDD`). Plans sensitivity-aware quantization (`Q4_K`/`Q5_K`/`Q6_K`, matrix-split MoE rules, optional `--imatrix`), asymmetric KV cache (`q8_0`/`q5_0` or `turbo4`/`turbo3`), CPU physical-core masks (`-C`/`-Cb`), and hybrid VRAM+CPU MoE splitting (`-ot`, `--moe-cache-mib`). Syncs `llama.cpp` (`CUDA`/`ROCm`/`Vulkan`/`CPU`/`OpenVINO`) and `TurboQuant` release binaries, or builds `ik_llama.cpp` (`--ik-llama`).
- **`fit_probe`** (C++20) — detects physical core topology (P-core priority, zero-SMT masks) and exact AVX2/FMA/VNNI/AVX-512/AMX flags via CPUID/XGETBV, and benchmarks multi-threaded DRAM bandwidth in ~25 ms to pick `optimal_decode_threads` and `optimal_batch_threads`.
- **`fit_nvme`** (Rust) — parses GGUF v2/v3 headers (`inspect`, `index`, `repack`), reorders tensors into 4KB-aligned hot-first layout (`critical -> shared experts -> down/up edge layers -> cold routed experts -> lookup tables`), supports `--hot-gb` splitting, and runs adaptive low-priority page warming (`PrefetchVirtualMemory` + `QueryWorkingSetEx` / `mmap` + `mincore` + `posix_madvise`).
- **`fit_sysmon`** (Rust) — native Win32/PDH and `/proc` console monitor tracking host CPU/RAM/GPU/Disk and model process share without spawning PowerShell.
- **`fit_grep`** (Rust) — parallel substring code search for the agent.
- **`fitagent`** — streaming OpenAI-compatible CLI agent (`tool_calls` + `<tool_call>` fallback) with file/shell/web tools and safety guards.

## Quick start

Requires Python 3.10+ (plus Cargo and a C++20 compiler like `clang++`/`g++`/`cl` to build native tools).

```bash
git clone https://github.com/byProtected/fitllm.git
cd fitllm

pip install -e .
python -m fitllm.cli setup
```

`setup` builds `native/cpp` and `native/rust` into `bin/`, and downloads matching `llama.cpp` and `TurboQuant` release binaries. Pass `--all` for every platform backend or `--ik-llama` to clone and build `ik_llama.cpp`.

## Usage

Check detected hardware, memory bandwidth, CPU masks, and installed binaries:

```bash
python -m fitllm.cli probe
python -m fitllm.cli runtime
```

Download a GGUF from Hugging Face (resumable):

```bash
python -m fitllm.cli download unsloth/Qwen3-30B-A3B-GGUF Q4_K_M
```

Inspect tensor breakdown and prepare execution plan + tiered NVMe index:

```bash
python -m fitllm.cli inspect ./models/model.gguf --budget-gb 16
python -m fitllm.cli prepare ./models/model.gguf --ctx 16384
```

Optional `--requant` (with auto-detected or explicit `--imatrix`) preserves quality via matrix-level rules without dropping below 2-bit unless `--extreme` is set.

Repack a single or multi-shard GGUF into 4KB-aligned hot-first order (optional `--hot-gb` splits into hot/cold shards):

```bash
python -m fitllm.cli repack ./models/src-00001-of-00002.gguf ./models/hot.gguf --hot-gb 11.5
```

Start the OpenAI-compatible server on `:8080` or run a single-prompt `tok/s` check:

```bash
python -m fitllm.cli run ./models/model.gguf --ctx 16384 --port 8080
python -m fitllm.cli run ./models/model.gguf --ctx 16384 --fast --no-monitor --smoke "Write Python quicksort"
```

Run the CLI agent over a local GGUF or any `/v1` endpoint:

```bash
python -m fitagent.cli --gguf ./models/model.gguf --ctx 16384 --fast
python -m fitagent.cli --api-base http://127.0.0.1:8080/v1 --model local-model
```

Agent REPL commands: `/files`, `/think`, `/exit`.

## Build & test manually

```bash
cd native/rust && cargo build --release
python -m unittest discover -s tests -v
```

## License

MIT
