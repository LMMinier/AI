# Local LLM / CLI Chat

This repo includes a small local-inference chat runner for environments where the GUI is unavailable (e.g. containers without an X server).

## Run the CLI chat

```bash
python src/apps/cli_chat.py
```

Type `exit` or `quit` to stop.

## One-shot (piped) mode

Useful for scripting:

```bash
printf "Explain superposition in one sentence.\n" | python src/apps/cli_chat.py
```

The CLI reads stdin once, prints a single response, then exits.

## Choose a model

Set the model id via `QUANTONIUM_MODEL_ID`.

Examples:

```bash
# Small + fast (quality is limited)
QUANTONIUM_MODEL_ID=distilgpt2 python src/apps/cli_chat.py

# Better chat quality (slower on CPU)
QUANTONIUM_MODEL_ID=TinyLlama/TinyLlama-1.1B-Chat-v1.0 python src/apps/cli_chat.py
```

Notes:
- Some HuggingFace models are gated (require auth) and will fail without credentials.
- CPU inference with ~1B parameter models will be slow.

## GUI backend selection (`qshll_chatbox.py`)

The desktop chatbox supports three local backends via `QUANTONIUM_LOCAL_BACKEND`:
- `rftmw` (default): compressed inference through `quantonium_os_src/engine/rftmw_inference.py`
- `hf`: direct HuggingFace generation via `src/apps/ai_model_wrapper.py`
- `ollama`: local Ollama server

### Windows quick launcher

On Windows, use the included launcher scripts to ensure the correct Python/venv is used and to capture crash logs:

```powershell
.\qshellchatbox.ps1
```

## Agent mode (local-only tools)

Set `QUANTONIUM_AGENT_MODE=1` to enable a restricted agent loop that can use local repo tools:
- `search_repo` (ripgrep)
- `read_file` (within repo)
- `list_files` (within repo)

This mode does not allow network access or arbitrary shell execution.

Example (RFTMW backend):

```bash
QUANTONIUM_LOCAL_BACKEND=rftmw \
QUANTONIUM_RFTMW_MODEL_ID=microsoft/DialoGPT-small \
python src/apps/qshll_chatbox.py
```

To avoid recompressing the model at every startup, build a cache pack once:

```bash
python src/apps/build_rftmw_cache.py --model ai/models/huggingface/DialoGPT-small --local_only
```

Then run with:

```bash
QUANTONIUM_LOCAL_BACKEND=rftmw \
QUANTONIUM_RFTMW_MODEL_ID=ai/models/huggingface/DialoGPT-small \
QUANTONIUM_RFTMW_CACHE_DIR=ai/cache/rftmw \
QUANTONIUM_LOCAL_ONLY=1 \
python src/apps/qshll_chatbox.py
```

Optional RFTMW tuning env vars:
- `QUANTONIUM_RFTMW_LAYER_LIMIT` (int, default: all layers)
- `QUANTONIUM_RFTMW_ENTROPY_THRESHOLD` (float, default: `0.40`)
- `QUANTONIUM_RFTMW_KEEP_RATIO` (float, default: `0.30`)
- `QUANTONIUM_RFTMW_MAX_RFT_ELEMS` (int, optional): cap tensor size eligible for RFT (large tensors fall back to INT8 for practicality)
- `QUANTONIUM_RFTMW_CACHE_DIR` (dir, optional): write/read a compressed weights pack to skip re-compressing on startup
- `QUANTONIUM_RFTMW_CACHE_PATH` (file, optional): exact path to the compressed weights pack (overrides cache dir)
- `QUANTONIUM_RFTMW_MAX_NEW_TOKENS` (int, default: `120`)
- `QUANTONIUM_RFTMW_TEMPERATURE` (float, default: `0.7`)
- `QUANTONIUM_RFTMW_DO_SAMPLE` (`1`/`0`, default: `1`)

### No-build RFT file mode (use your existing tiny parameter files)

If your quantum/RFT weights are already prepared as a JSON file, use:

```bash
QUANTONIUM_LOCAL_BACKEND=rftmw \
QUANTONIUM_RFT_FILE_MODE=1 \
QUANTONIUM_QUANTUM_WEIGHTS_JSON=/path/to/your_quantum_weights.json \
QUANTONIUM_LOCAL_ONLY=1 \
python src/apps/qshll_chatbox.py
```

Notes:
- `QUANTONIUM_QUANTUM_WEIGHTS_JSON` points to your precomputed parameter file.
- In file mode, chat uses local model + your RFT weight file and skips RFTMW re-compression build at startup.
- `QUANTONIUM_QUANTUM_CACHE=1` (default) enables fast binary cache for repeated loads.

## Fully-offline operation (no downloads)

1) Cache the model while you have network access:

```bash
python src/apps/cache_local_llm.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --cache-dir ai/hf_cache
```

2) Run offline using the cache:

```bash
HF_HOME=ai/hf_cache QUANTONIUM_LOCAL_ONLY=1 \
  QUANTONIUM_MODEL_ID=TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  python src/apps/cli_chat.py
```

## Prompt formatting

The wrapper auto-selects a prompt format based on the configured model:
- TinyLlama *Chat* models use ChatML (`<|system|>`, `<|user|>`, `<|assistant|>`)
- Other models use a simple `System:/User:/Assistant:` text format

## Experimental: quantum-weight reconstruction

Quantum-weight JSON files exist under `ai/models/quantum/`, but full weight reconstruction is intentionally disabled in interactive chat by default because it can be extremely slow and memory-intensive.

If you want to experiment, use the loader directly and expect long runtimes:

```bash
python src/apps/fast_quantum_loader.py --json ai/models/quantum/tinyllama_real_quantum_compressed.json
```

## Open science + RFT training pipeline

Use this when you want a stronger domain model trained on open scientific data and compressed with RFT pre-stage.

1) Build corpus from arXiv abstracts:

```bash
python src/apps/build_open_science_corpus.py \
  --out ai/training/datasets/open_science_arxiv.jsonl \
  --max_results 1200
```

2) Run full pipeline (scrape + merge with repo corpus + LoRA training + RFT pre-stage):

```bash
python src/apps/train_rft_science_ai.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --science_max_results 1200 \
  --max_steps 400 \
  --epochs 1
```

3) Add memory-space planning (how many parameters fit in RFTMW space):

```bash
python src/apps/train_rft_science_ai.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --science_max_results 1200 \
  --max_steps 400 \
  --epochs 1 \
  --space_audit \
  --space_budgets_gb 8,16,24,32,48,64,96,128
```

This writes:
- `ai/training/reports/rft_prestage_science.json`
- `ai/training/reports/trainability_science.json`
- `ai/training/reports/rftmw_space_audit.json`

4) Use the trained adapter in chatbox:

```bash
QUANTONIUM_LOCAL_LLM=1 \
QUANTONIUM_LOCAL_BACKEND=rftmw \
QUANTONIUM_MODEL_ID=TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
QUANTONIUM_LORA_PATH=ai/training/models/science_rft_lora \
python src/apps/qshll_chatbox.py
```

Windows PowerShell equivalent:

```powershell
$env:QUANTONIUM_LOCAL_LLM='1'
$env:QUANTONIUM_LOCAL_BACKEND='rftmw'
$env:QUANTONIUM_MODEL_ID='TinyLlama/TinyLlama-1.1B-Chat-v1.0'
$env:QUANTONIUM_LORA_PATH='ai/training/models/science_rft_lora'
python src/apps/qshll_chatbox.py
```
