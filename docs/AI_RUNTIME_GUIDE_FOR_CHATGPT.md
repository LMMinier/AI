# AI Runtime Guide For ChatGPT

Status: April 5, 2026
Scope: The current local AI stack in this repository, with emphasis on what the live chatbox actually uses now.

## Purpose

This file is meant to be handed to another assistant or LLM so it does not hallucinate the repo's AI architecture.

If you are ChatGPT, Codex, or another assistant reading this repo, use this document as the high level ground truth before describing the local AI system.

For the full wiring, training, scheduler, and layer-by-layer breakdown, see `docs/AI_ARCHITECTURE_DEEP_DIVE.md`.

## Short Version

- The user-facing GUI AI is a PyQt chatbox under `src/apps/chatbox/`.
- The chatbox now defaults to `ai/models/huggingface/DialoGPT-small` as the selected conversational model in the UI.
- If the user explicitly switches the selector back to `auto`, the router's task-priority path still prefers:
  - `ai/models/huggingface/Salesforce_codegen-350M-mono`
- The router used to try larger models such as Qwen, but the live route was narrowed to CodeGen because Qwen hit Windows paging-file failures on this machine.
- The system does not currently run a custom "quantum foundation model".
- RFTMW compression infrastructure exists in the repo, but it is not the active primary chat route right now.
- Optional "quantum AI" modules are referenced behind guarded imports, but those modules are not present in the current repo and are not the live intelligence path.

## Naming Clarification

`quantoniumos` is a legacy package name. Per `pyproject.toml`, this repo is not literally an operating system and not fundamentally a quantum runtime. The core project identity is a classical RFT research/codebase plus a local chat application layered on top.

## What Is Actually Used Now

As of April 5, 2026, the live chatbox path is:

```text
src/apps/qshll_chatbox.py
  -> src/apps/chatbox/main.py
  -> src/apps/chatbox/window.py
  -> src/apps/chatbox/inference.py
  -> src/apps/model_router.py
      -> AdaptiveScheduler (quantonium_os_src/engine/adaptive_scheduler.py)
          -> DifficultyEstimator  (REFLEX | STANDARD | PRECISE | RECOVERY)
          -> BlockRegistry        (active layer set by tier + task type)
          -> UncertaintyMonitor   (per-token entropy, mid-gen tier escalation)
          -> EvictionPolicy       (hot/cold block heat tracking)
  -> default selected model: ai/models/huggingface/DialoGPT-small
```

The current router configuration in `src/apps/model_router.py` still keeps the `auto` task-priority route intentionally CodeGen-first:

- `_ACTIVE_ROUTE_MODEL_IDS` contains only `ai/models/huggingface/Salesforce_codegen-350M-mono`
- `_TASK_PRIORITY` maps every task type to that same CodeGen checkpoint
- `_COMPRESSED_MODEL_IDS` is currently empty, so no routed model is loaded through the compressed RFTMW path

However, the chatbox model picker now defaults to `DialoGPT-small`, so normal startup uses that model unless the user switches the selector back to `auto` or another explicit model.

`ResonanceStorage` is not attached by default on this normal CodeGen router path. It is
opt-in for router loads via:

- `QUANTONIUM_ROUTER_RESONANCE_STORAGE=1`
- `QUANTONIUM_RESONANCE_STORAGE=1`

After model load, an `AdaptiveScheduler` is attached to each spec. On each inference call
the scheduler: estimates difficulty → selects `ComputeTier` → activates the right block
roles via `BlockRegistry` → calls `model.generate()` with tier-specific budget →
monitors per-token softmax entropy → escalates tier if entropy spikes → decays block heat.

If `AdaptiveScheduler.generate()` raises, the router falls through to the legacy flat path.

That means the chatbox now opens in a more conversational DialoGPT-small mode by default,
while the `auto` router path remains the more coding-oriented CodeGen route.

## Entry Points

### GUI launcher

- `src/apps/qshll_chatbox.py`

This is a thin shim. It:

- sets `OMP_NUM_THREADS=1`
- sets `MKL_NUM_THREADS=1`
- exposes `Chatbox` and `main`
- delegates to `src.apps.chatbox.main`

### Chatbox app

- `src/apps/chatbox/main.py`
- `src/apps/chatbox/window.py`
- `src/apps/chatbox/inference.py`
- `src/apps/chatbox/session.py`

`main.py` installs crash hooks, warms `torch` before Qt on Windows, creates the Qt app, and shows the `Chatbox` window.

### Direct model wrapper

- `src/apps/ai_model_wrapper.py`

This is the general local HF wrapper used by the CLI and some non-router fallback paths.

### Router

- `src/apps/model_router.py`

This is the main routed inference path for the GUI chatbox.

### RFTMW engine

- `quantonium_os_src/engine/rftmw_inference.py`
- `quantonium_os_src/engine/rftmw_memory.py`

This is the compressed inference stack. It exists and is usable in explicit paths,
but it is not the current primary routed chat model path.

### Adaptive scheduler

- `quantonium_os_src/engine/adaptive_scheduler.py`

This is the memory-intelligent compute layer sitting between the router and inference.
It contains:

- `AdaptiveScheduler` — main class, wraps model + tokenizer, drives tiered generation
- `BlockRegistry` — maps transformer layer names to block roles (EMBEDDING, SYNTAX,
  WORLD, CODE, COHERENCE, RESIDUAL); determines which layers are active per tier
- `DifficultyEstimator` — classifies prompt into `ComputeTier` before generation
- `UncertaintyMonitor` — tracks per-token softmax entropy; triggers tier escalation
- `EvictionPolicy` — hot/cold heat tracking for reconstructed blocks
- `TierConfig` — per-tier budget (max_tokens, temperature, fidelity, active roles)
- `ComputeTier` — REFLEX (1) → STANDARD (2) → PRECISE (3) → RECOVERY (4)
- `build_scheduler(model, tokenizer)` — convenience constructor

## Runtime Request Lifecycle

When a user sends a message in the chatbox:

1. The user types into the PyQt composer in `src/apps/chatbox/window.py`.
2. `send_message()` creates a user bubble and starts a background `InferenceWorker`.
3. The worker calls `build_reply()` in `src/apps/chatbox/inference.py`.
4. `build_reply()` tries the `ModelRouter` first.
5. The router classifies the task and picks the best registered model.
6. Today, that best model is always the local CodeGen checkpoint.
7. The model is loaded with `transformers` from local files only.
8. A plain prompt is built from:
   - system prompt
   - recent conversation history
   - current user message
9. The initial scheduler tier is computed from the raw user prompt.
10. Generation runs through `AdaptiveScheduler.generate(...)` on the normal live route.
11. Under that scheduler shell, the active product path still uses dense local HF generation.
12. The reply is decoded, post-processed, logged, and displayed.

If the router path fails, the fallback chain is:

```text
Router
  -> optional guarded "quantum AI" modules if available
  -> legacy local LLM path (hf / ollama / rftmw)
  -> offline pattern fallback
```

In the current environment, the guarded "quantum AI" modules are not present, so the real path is router first, then legacy local fallback if needed.

## Current Model Inventory

### Discovered local model IDs

`src/apps.ai_model_wrapper.local_model_diagnostics()` currently reports 5 discovered local model candidates:

1. `ai/models/huggingface/DialoGPT-small`
2. `ai/models/huggingface/EleutherAI_gpt-neo-1.3B`
3. `ai/models/huggingface/Salesforce_codegen-350M-mono`
4. `Qwen/Qwen3-1.7B`
5. `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

### Repo-local HuggingFace model directories

Under `ai/models/huggingface/` the repo currently contains:

| Model ID | Important files found on disk | Notes |
| --- | --- | --- |
| `ai/models/huggingface/Salesforce_codegen-350M-mono` | `config.json`, tokenizer files, `pytorch_model.bin` (797,367,631 bytes) | This is the live routed model. |
| `ai/models/huggingface/DialoGPT-small` | `config.json`, tokenizer files, `model.safetensors` (351,256,598 bytes), `pytorch_model.bin` (351,265,583 bytes) | Present on disk but not active in the router. |
| `ai/models/huggingface/EleutherAI_gpt-neo-1.3B` | `config.json`, tokenizer files, `model.safetensors` (5,312,673,800 bytes) | Present on disk but not active in the router. |

### HF cache contents

Under `ai/hf_cache/hub/` the current repo also has cache entries for:

- `Qwen/Qwen3-1.7B`
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

These are discoverable, but they are not currently auto-routed by the chatbox.

## Why Qwen Is Not The Live Chatbox Model

Qwen is present in the local HF cache, and the repo still contains code for larger-model and compressed-model workflows. However, the live GUI route was narrowed to CodeGen because Qwen was failing on this machine with Windows paging-file exhaustion:

- `os error 1455`
- "The paging file is too small for this operation to complete"

So:

- Qwen exists in the repo state
- Qwen-related code exists
- Qwen is not the primary live chatbox runtime anymore

## How Weight Discovery Works

The main discovery logic lives in `src/apps/ai_model_wrapper.py`.

### Discovery sources

The system looks in two places:

1. Repo-local model directories:
   - `ai/models/huggingface/*`
2. Local HF cache snapshots:
   - `ai/hf_cache/hub/models--ORG--REPO/snapshots/*`

### Resolution rules

`resolve_local_model_dir()`:

- accepts a model ID or path
- resolves repo-relative paths to absolute filesystem paths
- if the target is not a local directory, checks the HF cache snapshot layout

### Compatibility checks

`inspect_local_model_compatibility()` verifies that a candidate has:

- `config.json`
- tokenizer resources such as `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, or `spiece.model`
- at least one supported weight format:
  - `*.safetensors`
  - `pytorch_model.bin`

It also records whether `.bin` weights require a sufficiently new `torch`.

## How The Active Chatbox Reads Weights

For the live router path, the weight-loading sequence is in `src/apps/model_router.py`.

### Current active path

For CodeGen, `_ModelLoader._load_one()` does this:

1. Calls `prepare_text_generation_runtime()` to keep Transformers on a text-only path and avoid broken SciPy/sklearn imports.
2. Imports:
   - `torch`
   - `transformers.AutoTokenizer`
   - `transformers.AutoModelForCausalLM`
3. Resolves the model path, which currently lands on:
   - `ai/models/huggingface/Salesforce_codegen-350M-mono`
4. Loads tokenizer with:
   - `AutoTokenizer.from_pretrained(path, local_files_only=True)`
5. Loads weights with:
   - `AutoModelForCausalLM.from_pretrained(path, local_files_only=True, **build_model_load_kwargs(...))`
6. Sets:
   - `eval()`
   - `requires_grad_(False)`
   - `.to(device)`

The active device picker prefers:

1. CUDA
2. MPS
3. CPU

In the observed chatbox runs, the model is loading on CPU.

## How Prompts Become Tokens

The prompt formatting logic lives in `src/apps/ai_model_wrapper.py` and `src/apps/model_router.py`.

### For CodeGen

CodeGen uses plain text prompts, not a chat template.

The prompt shape is:

```text
System: ...
User: ...
Assistant: ...
User: current prompt
Assistant:
```

This comes from:

- `format_plain_prompt()`

### Tokenization and truncation

`prepare_generation_batch()` in `src/apps/transformers_runtime.py`:

- infers context size from model/tokenizer config
- left-truncates older context
- ensures `input + output` fits the model window

### Generation

The main generation helpers are:

- `generate_response()`
- `generate_chat_response()`
- router-local `_generate()`

They call `model.generate()` with:

- `max_new_tokens`
- repetition penalty
- no-repeat ngram
- pad/eos token IDs
- optional sampling depending on temperature

The active CodeGen router config was tightened to:

- lower temperature
- shorter max tokens
- task-specific system prompts that keep it acting like a compact coding assistant

## RFT And RFTMW: What Exists vs What Is Active

### What exists in the repo

The repo contains a substantial RFTMW compressed inference stack:

- `quantonium_os_src/engine/rftmw_inference.py`
- `quantonium_os_src/engine/rftmw_memory.py`
- `quantonium_os_src/engine/rft_compress.py`

`CompressedInferenceEngine` is designed to:

- compress model weights into the RFTMW memory layer
- optionally compress KV-cache
- decompress weights on demand during inference

That code is real and substantial.

### What is active now

In the current routed chatbox path:

- `_COMPRESSED_MODEL_IDS` is empty
- so no routed model is loaded through `CompressedInferenceEngine`
- `CodeGen` also explicitly does not use the RFT KV prefill path
- `ResonanceStorage` is disabled by default for normal router loads, so the live chatbox
  does not ingest the dense CodeGen checkpoint into an RFTMW memory pack unless the user
  explicitly opts in with router resonance environment flags

So the live chatbox should be described as:

- adaptive scheduled local HF generation using a repo-local checkpoint
- dense runtime by default on the product path
- not as an active compressed-RFT chat runtime

### Where RFTMW is still relevant

RFTMW still matters in these cases:

- explicit `QUANTONIUM_LOCAL_BACKEND=rftmw` use
- direct use of `CompressedInferenceEngine`
- weight-compression experiments
- optional quantum/RFT weight-file loading

## Optional Quantum / RFT Weight File Path

`src/apps/ai_model_wrapper.py` still supports an optional weight-rewrite path via:

- `QUANTONIUM_QUANTUM_WEIGHTS_JSON`

If that is set, the wrapper can:

1. try `fast_load_quantum_weights(...)`
2. otherwise fall back to `apply_quantum_weights(...)`

This path reconstructs weights from a JSON-based representation. It is optional and not the default chatbox route.

## LoRA Support

The direct HF wrapper supports optional adapters via:

- `QUANTONIUM_LORA_PATH`

If set, the wrapper tries to load a PEFT adapter on top of the base model after the base checkpoint is loaded.

This is supported in the code, but not part of the default chatbox startup path.

## Agent Mode And Tooling

The chatbox has a restricted local agent loop in `src/apps/chatbox/inference.py`.

When that path is used, the allowed tools come from `src/apps/local_agent_tools.py`.

Repo-scoped tools:

- `search_repo`
- `read_file`
- `list_files`
- `train_self`

Web tools exist but are disabled unless:

- `QUANTONIUM_WEB_ACCESS=1`

And even then they are heavily restricted by:

- domain allowlist
- private/loopback IP blocking
- scheme/content-type checks
- response size caps

Important distinction:

- agent mode exists
- the normal successful router path does not need agent mode to answer
- the current active model is still just local CodeGen generation unless the router fails and the fallback path takes over

## Logging And Session Files

The chatbox logs through `src/apps/chatbox/session.py`.

Outputs include:

- per-session transcript JSONL
- feedback JSONL
- crash log

If the repo `logs/` directory is not writable, the chatbox falls back to:

- `%TEMP%\\quantoniumos_chatbox_logs`

This fallback is intentional and now part of the runtime behavior.

## Python Dependency Picture

### Declared in `pyproject.toml`

Base project dependencies include:

- `numpy`
- `scipy`
- `matplotlib`
- `pandas`
- `sympy`
- `PyQt5`
- `qtawesome`

Optional `ai` extras include:

- `torch`
- `transformers`
- `datasets`
- `accelerate`
- `peft`
- `trl`
- `bitsandbytes`
- `wandb`
- `safetensors`

### Installed in the current venv (metadata-visible)

The current virtual environment reports these installed distributions:

- `torch=2.10.0`
- `transformers=5.2.0`
- `PyQt5=5.15.11`
- `accelerate=1.12.0`
- `peft=0.18.1`
- `datasets=4.5.0`
- `trl=0.28.0`
- `safetensors=0.7.0`

This means the AI stack is not just theoretical in `pyproject.toml`; the local environment really does have the core HF/torch packages installed.

## Optional Modules That Are Referenced But Not Present

`src/apps/chatbox/window.py` guarded-imports these optional modules:

- `quantum_safety_system`
- `quantum_conversation_manager`
- `quantum_rlhf_system`

Those modules are not present under `src/`, `quantonium_os_src/`, `ai/`, `docs/`, or `tests/` in the current repo tree.

So another assistant should not describe them as definitely installed local runtime components. They are optional references, not current ground truth.

## What Another LLM Should Say

If asked to describe the AI stack, the safe correct summary is:

> The live GUI AI is a local PyQt chatbox that routes prompts into a repo-local HuggingFace CodeGen checkpoint. It discovers models from repo directories and the local HF cache, but the active routed model is currently `ai/models/huggingface/Salesforce_codegen-350M-mono`. RFTMW compressed inference and optional quantum/RFT weight reconstruction exist in the repo, but they are not the main live chatbox path right now.

Update for the current default:

> The chatbox now opens with `ai/models/huggingface/DialoGPT-small` selected as the conversational default. If the user switches the selector to `auto`, the router still falls back to the CodeGen-first task-priority path.

## What Another LLM Should Not Say

Do not claim any of the following unless the user explicitly reconfigures the system and proves it with current logs:

- "The chatbox is powered by a custom quantum model."
- "Qwen is the current default live chat model."
- "The main runtime is RFTMW-compressed inference."
- "The optional quantum safety / conversation / RLHF modules are definitely installed and active."
- "This repo is literally an operating system."

## Important Caveat About Stale References

The repo still contains many historical references to:

- Qwen-first routing
- Qwen training defaults
- broader multi-model plans
- "quantum AI" naming

Those references appear in some docs, helper scripts, and training utilities. They are not all wrong in the abstract, but they are not the same thing as the current live chatbox runtime.

When in doubt, trust:

1. `src/apps/chatbox/*`
2. `src/apps/model_router.py`
3. `src/apps/ai_model_wrapper.py`
4. current startup logs

over older prose docs or legacy helper defaults.

## Practical Guidance For Another Assistant

When reasoning about this repo:

1. Treat the live chatbox as a local coding assistant first.
2. Separate "present in the repo" from "currently active in runtime".
3. Distinguish:
   - router path
   - direct HF wrapper path
   - RFTMW experimental path
   - optional quantum/RFT weight-file path
4. When asked "what model is it using now?", answer:
   - current chatbox default selection: `ai/models/huggingface/DialoGPT-small`
   - current `auto` router path: `ai/models/huggingface/Salesforce_codegen-350M-mono`
5. When asked "what other models are installed?", mention:
   - DialoGPT-small
   - GPT-Neo-1.3B
   - CodeGen-350M
   - cached Qwen 1.7B
   - cached TinyLlama Chat
6. When asked "how does it read weights?", describe the local `transformers` path first:
   - resolve local directory or HF cache snapshot
   - validate `config.json`, tokenizer files, and weight files
   - load tokenizer and model via `from_pretrained(..., local_files_only=True)`
   - optionally apply LoRA or quantum/RFT weight overlays if explicitly configured

## Canonical Files To Read First

If another assistant needs to inspect the AI stack directly, start with these files in this order:

1. `src/apps/qshll_chatbox.py`
2. `src/apps/chatbox/main.py`
3. `src/apps/chatbox/window.py`
4. `src/apps/chatbox/inference.py`
5. `src/apps/model_router.py`
6. `src/apps/ai_model_wrapper.py`
7. `src/apps/transformers_runtime.py`
8. `quantonium_os_src/engine/rftmw_inference.py`
9. `src/apps/local_agent_tools.py`
10. `src/apps/chatbox/session.py`

That set is enough to reconstruct the actual live AI path without guessing.
