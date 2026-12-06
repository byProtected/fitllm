# fitllm

[English version](README.md)

Запуск крупных GGUF и MoE моделей на обычных ноутбуках и видеокартах с небольшим объёмом VRAM — без фризов интерфейса и постоянных промахов по диску. Ноль внешних Python-зависимостей (только stdlib) + 3 нативных Rust-утилиты (чистый `std`, 0 крейтов).

## Зачем это нужно

Обычные флаги `llama-server` нормально работают, пока вся модель влезает в VRAM. Как только запускаешь MoE-модель на 20–40 ГБ на 8 ГБ видеокарте, ноутбуке с 24 ГБ ОЗУ и встройкой или на CPU+RAM, вылезают три проблемы:
1. Windows WMI обрезает отчёт о VRAM на 4 ГБ, а Vulkan-оффлоад на встройку вешает композитор рабочего стола.
2. В обычных GGUF горячие тензоры (attention, роутер, shared-эксперты) перемешаны по шардам с холодными экспертами, из-за чего `mmap` постоянно уходит в page fault.
3. Большинство лаунчеров тянут тяжёлый Python-стек ради обёртки вокруг `llama-server` и `/v1/chat/completions`.

`fitllm` автоматически определяет реальное железо, считает расклад тензоров, переупорядочивает GGUF под 4KB-страницы, греет нужные диапазоны в памяти и даёт минималистичного CLI-агента поверх API.

## Что внутри

- **`fitllm`** — определяет инструкции CPU (`AVX2`/`AVX-VNNI`/`AVX-512`/`NEON`), реальный объём VRAM через 64-bit DXGK-реестр / `nvidia-smi` / `vulkaninfo` и тип диска (`NVMe`/`SSD`/`HDD`). Генерирует план раскладки (`.fitplan.json`) и индекс горячих диапазонов (`.fitidx.json`), подтягивает релизные бинарники `llama.cpp` (`CUDA`/`ROCm`/`Vulkan`/`OpenVINO`/`Metal`) и запускает сервер.
- **`fit_nvme`** (Rust) — парсит заголовки GGUF v2/v3, перепаковывает тензоры в 4KB-выровненный hot-first порядок (`critical -> shared experts -> краевые слои -> холодные routed experts -> таблицы поиска`), умеет делить модель на горячий RAM-шард и холодный NVMe-хвост (`--hot-gb`) и держит горячие диапазоны в памяти через Win32 `PrefetchVirtualMemory` + `QueryWorkingSetEx`.
- **`fit_sysmon`** (Rust) — консольный монитор общей нагрузки ПК (CPU/RAM/iGPU/Disk) и доли процессов модели.
- **`fit_grep`** (Rust) — параллельный поиск по коду для агента.
- **`fitagent`** — потоковый OpenAI-совместимый CLI-агент (`tool_calls` + fallback `<tool_call>`) с инструментами для файлов, шелла и веба, а также базовой защитой системных путей и исходящих запросов.

## Быстрый старт

Требуются Python 3.10+ и Cargo (опционально, для сборки Rust-утилит).

```bash
git clone https://github.com/byProtected/fitllm.git
cd fitllm

pip install -e .
python -m fitllm.cli setup
```

`setup` собирает `native/rust` в `bin/` и скачивает подходящие бинарники `llama.cpp` под текущий ПК. С флагом `--all` скачиваются бэкенды под все платформы.

## Использование

Проверить профиль железа и найденные бинарники:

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
