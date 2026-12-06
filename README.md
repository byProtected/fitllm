# fitllm

[Русская версия](README.ru.md)

Run large GGUF and MoE models on consumer laptops and low-VRAM GPUs without display freezes or random disk thrashing. Zero external Python dependencies (stdlib only) + 3 small Rust binaries (`std` only, 0 crates).

## Why this exists

Stock `llama-server` flags work fine when a whole model fits into VRAM. Once you try running a 20–40 GB MoE GGUF on an 8 GB dGPU, a 24 GB unified iGPU laptop, or plain CPU+RAM, three things usually break:
1. Windows WMI caps reported VRAM at 4 GB and iGPU Vulkan offload freezes the desktop compositor.
2. Standard GGUFs scatter hot tensors (attention, router gates, shared experts) across shards mixed with cold routed experts, causing constant page faults on mmap.
3. Existing launchers pull heavy Python stacks just to spawn `llama-server` and call `/v1/chat/completions`.

`fitllm` automates hardware probing, tensor placement, GGUF reordering, page warming, and gives you a minimal terminal coding agent on top.

## What's inside

- **`fitllm`** — probes CPU ISA (`AVX2`/`AVX-VNNI`/`AVX-512`/`NEON`), true 64-bit VRAM from DXGK registry / `nvidia-smi` / `vulkaninfo`, and storage bus (`NVMe`/`SSD`/`HDD`). Builds a split plan (`.fitplan.json`) and tensor byte-range index (`.fitidx.json`), syncs `llama.cpp` binaries (`CUDA`/`ROCm`/`Vulkan`/`OpenVINO`/`Metal`), and launches the server.
- **`fit_nvme`** (Rust) — parses GGUF v2/v3 headers, reorders tensors into a 4KB-aligned hot-first layout (`critical -> shared experts -> edge layers -> cold routed experts -> lookup tables`), optionally splits hot RAM vs cold NVMe shards (`--hot-gb`), and keeps hot ranges resident via Win32 `PrefetchVirtualMemory` + `QueryWorkingSetEx`.
- **`fit_sysmon`** (Rust) — lightweight console monitor tracking host CPU/RAM/iGPU/Disk alongside model process share.
- **`fit_grep`** (Rust) — parallel substring search used by the agent.
- **`fitagent`** — streaming OpenAI-compatible CLI agent (`tool_calls` + `<tool_call>` fallback) with file/shell/web tools and basic path/upload guards.

## Quick start

Requires Python 3.10+ and Cargo (optional, to build the Rust tools).

```bash
git clone https://github.com/byProtected/fitllm.git
cd fitllm

pip install -e .
python -m fitllm.cli setup
```

`setup` compiles `native/rust` into `bin/` and fetches the matching `llama.cpp` release binaries for your GPU/CPU. Pass `--all` to pull every platform backend.

## Usage

Check detected hardware and installed binaries:

```bash
python -m fitllm.cli probe
python -m fitllm.cli runtime
```

Download a GGUF from Hugging Face (resumable):

```bash
python -m fitllm.cli download unsloth/Qwen3-30B-A3B-GGUF Q4_K_M
```

Inspect tensor breakdown and generate an execution plan + NVMe index:

```bash
python -m fitllm.cli inspect ./models/model.gguf --budget-gb 16
python -m fitllm.cli prepare ./models/model.gguf --ctx 16384
```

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
