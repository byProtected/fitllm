# fitllm

[English version](README.md)

Запуск крупных GGUF и MoE моделей на обычных ноутбуках, ПК без видеокарты и GPU с разным объёмом VRAM — с сохранением качества модели, без фризов рабочего стола и лишних промахов по диску. Ноль внешних Python-зависимостей (только stdlib) + нативные Rust и C++20 утилиты (0 внешних крейтов).

## Зачем это нужно

Обычные настройки `llama-server` хорошо работают только пока модель целиком влезает в VRAM. Как только запускаешь MoE-модель на 20–40 ГБ на 8–12 ГБ видеокарте, ноутбуке с iGPU UMA или на CPU+RAM, возникают четыре проблемы:
1. Windows WMI обрезает отчёт о VRAM на 4 ГБ, а Vulkan-оффлоад на встройку вешает композитор рабочего стола.
2. В обычных GGUF горячие тензоры (attention, роутер, shared-эксперты) перемешаны по шардам с холодными экспертами, из-за чего `mmap` постоянно уходит в page fault.
3. Слепое сжатие до 1–2 бит ломает логику и код модели, а стандартный подбор потоков без масок физических ядер перегружает SMT/HT и упирается в шину памяти.
4. Большинство лаунчеров тянут тяжёлый Python-стек ради обёртки вокруг `llama-server` и `/v1/chat/completions`.

`fitllm` измеряет железо и пропускную способность памяти на C++20, подбирает оптимальный движок (`llama.cpp`, `TurboQuant`, `ik_llama.cpp`), сохраняет точность весов и KV-кэша, перепаковывает GGUF под 4KB-страницы и даёт лёгкого CLI-агента поверх API.

## Что внутри

- **`fitllm`** — определяет реальный объём VRAM (DXGK-реестр / `nvidia-smi` / `vulkaninfo`), инструкции CPU и тип диска (`NVMe`/`SSD`/`HDD`). Строит план раскладки (`.fitplan.json`) и двухуровневый индекс диапазонов (`.fitidx.json`), разделяет матрицы при квантовании (`Q4_K`/`Q5_K`/`Q6_K`, сохранение `attn_v`/`down_exps`/`gate_inp`, `--imatrix`), ставит асимметричный KV (`q8_0`/`q5_0` или `turbo4`/`turbo3`), маски физических ядер (`-C`/`-Cb`) и гибридный MoE-сплит (`-ot`, `--moe-cache-mib`). Скачивает бинарники `llama.cpp` (`CUDA`/`ROCm`/`Vulkan`/`CPU`/`OpenVINO`) и `TurboQuant`, а с флагом `--ik-llama` собирает `ik_llama.cpp`.
- **`fit_probe`** (C++20) — через CPUID/XGETBV и топологию ядра определяет ISA (`AVX2`/`FMA`/`AVX-VNNI`/`AVX-512`/`AMX`), строит hex-маски физических ядер (без SMT-коллизий, с приоритетом P-ядер) и за ~25 мс измеряет реальную полосу RAM для подбора `-t` и `-tb`.
- **`fit_nvme`** (Rust) — парсит GGUF v2/v3 (`inspect`, `index`, `repack`), перепаковывает тензоры в 4KB-выровненный hot-first порядок (`critical -> shared experts -> краевые слои -> холодные routed experts -> таблицы поиска`), делит на горячий RAM-шард и холодный NVMe-хвост (`--hot-gb`) и ведёт адаптивный фоновый прогрев с низким приоритетом I/O (`PrefetchVirtualMemory` + `QueryWorkingSetEx` / `mmap` + `mincore` + `posix_madvise`).
- **`fit_sysmon`** (Rust) — нативный консольный монитор (Win32/PDH и `/proc`) нагрузки ПК (CPU/RAM/GPU/Disk) и доли процессов модели без вызова PowerShell.
- **`fit_grep`** (Rust) — параллельный поиск по коду для агента.
- **`fitagent`** — потоковый OpenAI-совместимый CLI-агент (`tool_calls` + fallback `<tool_call>`) с инструментами для файлов, шелла и веба и защитой системных путей/исходящего трафика.

## Быстрый старт

Требуются Python 3.10+ (плюс Cargo и компилятор C++20 `clang++`/`g++`/`cl` для сборки нативных утилит).

```bash
git clone https://github.com/byProtected/fitllm.git
cd fitllm

pip install -e .
python -m fitllm.cli setup
```

`setup` собирает `native/cpp` и `native/rust` в `bin/`, а также скачивает подходящие релизные бинарники `llama.cpp` и `TurboQuant`. С флагом `--all` качаются бэкенды под все платформы, с `--ik-llama` собирается `ik_llama.cpp`.

## Использование

Проверить профиль железа, полосу памяти, CPU-маски и найденные бинарники:

```bash
python -m fitllm.cli probe
python -m fitllm.cli runtime
```

Скачать GGUF с Hugging Face (с докачкой):

```bash
python -m fitllm.cli download unsloth/Qwen3-30B-A3B-GGUF Q4_K_M
```

Разобрать модель по типам тензоров и подготовить план + NVMe-индекс:

```bash
python -m fitllm.cli inspect ./models/model.gguf --budget-gb 16
python -m fitllm.cli prepare ./models/model.gguf --ctx 16384
```

При `--requant` используется матрично-чувствительное квантование (с автоподхватом `imatrix.dat` / `--imatrix`), без падения в <2-бит кванты без явного `--extreme`.

Перепаковать одно- или многошардовый GGUF в 4KB hot-first порядок (опционально с `--hot-gb` для сплита на горячий/холодный шарды):

```bash
python -m fitllm.cli repack ./models/src-00001-of-00002.gguf ./models/hot.gguf --hot-gb 11.5
```

Запустить OpenAI-совместимый сервер на `:8080` или прогнать короткий `--smoke` замер `tok/s`:

```bash
python -m fitllm.cli run ./models/model.gguf --ctx 16384 --port 8080
python -m fitllm.cli run ./models/model.gguf --ctx 16384 --fast --no-monitor --smoke "Write Python quicksort"
```

Запустить CLI-агента поверх локального GGUF или внешнего `/v1` API:

```bash
python -m fitagent.cli --gguf ./models/model.gguf --ctx 16384 --fast
python -m fitagent.cli --api-base http://127.0.0.1:8080/v1 --model local-model
```

Команды в чате агента: `/files`, `/think`, `/exit`.

## Ручная сборка и тесты

```bash
cd native/rust && cargo build --release
python -m unittest discover -s tests -v
```

## Лицензия

MIT
