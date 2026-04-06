# AI Infrastructure Walkthrough

> Status: April 3, 2026
> Scope: The current local AI stack in this repo: chat runtime, model routing, model loading, RFTMW memory/compression, training, and the distinction between live runtime code and legacy or stubbed paths.

## Purpose

This document explains how the AI system in this repository actually works today.

The short version is:

- The user-facing AI is a local-first chat system.
- The main runtime lives under `src/apps/`.
- The main compression and memory engine lives under `quantonium_os_src/engine/`.
- The desktop launcher lives under `quantonium_os_src/frontend/`.
- The primary inference path is not a custom foundation model. It is a local model router that selects among locally available HuggingFace checkpoints and optionally applies RFT-based KV-cache or weight compression.

The repo also contains older "quantum AI" naming and modules. In the current checkout, those imports resolve to lightweight stubs and are not the main intelligence layer.

---

## 1. High-Level Architecture

The live AI stack is best understood as five layers:

1. UI and entrypoints
2. Prompt routing and backend selection
3. Local model loading and generation
4. RFTMW memory/compression infrastructure
5. Data preparation and LoRA fine-tuning

```text
Desktop Launcher / CLI
    |
    v
Chatbox UI (PyQt)
    |
    +--> ModelRouter (primary path)
    |       |
    |       +--> task classification
    |       +--> local model selection
    |       +--> background preload
    |       +--> optional RFT KV-cache compression
    |
    +--> legacy fallback chain
            |
            +--> "quantum" stub manager
            +--> direct HF wrapper / Ollama / RFTMW backend
            +--> pattern fallback

Direct model runtime
    |
    +--> local HF cache / in-repo model dirs
    +--> tokenizer + model load
    +--> optional LoRA adapter
    +--> optional JSON-based "quantum/RFT weights" reconstruction

RFTMW engine
    |
    +--> per-tensor compression routing
    +--> weight packs (.rftmwpk)
    +--> decompression for inference
    +--> provenance hashing

Training path
    |
    +--> corpus build
    +--> guardrail sanitization
    +--> local LoRA fine-tuning
    +--> optional RFTMW pre-stage
```

---

## 2. Main Entry Points

### Desktop app

The graphical desktop is in:

- `quantonium_os_src/frontend/quantonium_desktop.py`

This launcher registers and opens the chatbox app. It is the top-level GUI shell for the local workstation experience.

### Chatbox

The main AI application is:

- `src/apps/qshll_chatbox.py`

This file owns:

- backend selection
- model picker UI
- safety badge UI
- transcript logging
- inference worker thread
- router startup
- optional restricted agent loop

### CLI

There is also a simple CLI front end:

- `src/apps/cli_chat.py`

This is a thin wrapper around the direct local model runtime in `ai_model_wrapper.py`.

---

## 3. What Happens When a User Sends a Message

The real prompt lifecycle in the chatbox is:

1. The user types into `qshll_chatbox.py`.
2. The chatbox starts an inference worker so the UI stays responsive.
3. `_non_agentic_reply()` is called for the normal mode.
4. The chatbox tries the `ModelRouter` first.
5. The router classifies the task and picks the best locally available model.
6. The selected model generates a reply.
7. For supported models and long enough prompts, the router can compress the KV cache with an RFT basis before decode.
8. The reply comes back to the chatbox, gets logged, and is shown in the UI.

If the router fails or is unavailable, the chatbox falls back through older paths. In the current checkout, that first fallback is a stubbed "quantum conversation manager", not the main local model path.

This means the intended production path is:

`Chatbox -> ModelRouter -> local model -> optional RFT KV compression`

not:

`Chatbox -> quantum manager`

---

## 4. The Chatbox Layer

File:

- `src/apps/qshll_chatbox.py`

### What it configures

At startup the chatbox:

- checks safe mode
- checks whether local LLM mode is enabled
- picks a backend with `QUANTONIUM_LOCAL_BACKEND`
- starts the router if available
- exposes a model dropdown built from locally discoverable models

### Supported backends

The backend selector currently supports:

- `hf`
- `ollama`
- `rftmw`

The default is `hf`.

### Primary path

The primary path is the router:

- `get_router(use_rft_kv=True, rft_retain=0.60)`

That means the chatbox prefers the task-routed local model system instead of one fixed model.

### Agent mode

If `QUANTONIUM_AGENT_MODE=1`, the chatbox can enter a restricted local tool loop. This is not a general shell agent. It only exposes three repo-scoped tools:

- `search_repo`
- `read_file`
- `list_files`

Those tools are implemented in:

- `src/apps/local_agent_tools.py`

They are deliberately restricted to the repository root and do not allow network access or arbitrary command execution.

### Safe mode

If `QUANTONIUM_SAFE_MODE=1`, the UI runs in a more constrained mode. The chatbox also reads local safety report files and displays a badge, but that badge is only as meaningful as the local report generation around it.

---

## 5. The Model Router

File:

- `src/apps/model_router.py`

This is the core of the live AI wiring.

### What it does

The router is responsible for:

- classifying the prompt into a task type
- selecting the best local model for that task
- preloading models in the background
- generating the prompt in the right format for the chosen model
- optionally applying RFT KV-cache compression

### Task types

The classifier sorts prompts into:

- `code`
- `math`
- `chat`
- `reasoning`
- `science`
- `writing`
- `general`

The classification is heuristic and keyword-based, not learned.

### Model priority

The router has a static priority table for tasks. The preferred models are:

- Code: `Salesforce/codegen-350M-mono`
- Reasoning, math, science, writing, general: `Qwen/Qwen3-1.7B` first
- Chat: `DialoGPT-small` first
- TinyLlama and GPT-Neo serve as additional local fallbacks

Important: the router only registers models that actually exist locally, either:

- in `ai/models/huggingface/...`
- or inside the local HuggingFace cache under `ai/hf_cache`

So the registry is aspirational, but the runtime only uses what is physically available on disk.

### Prompt formatting

The router formats prompts differently based on model family:

- Qwen chat template when available
- TinyLlama ChatML-style prompt
- plain `System:/User:/Assistant:` prompt for models like GPT-Neo, DialoGPT, and CodeGen

### Background loading

The router starts background preload threads for a small number of high-value models. This improves first-response latency in the GUI.

### RFT KV-cache compression

For supported models and prompts longer than a small threshold, the router uses a two-phase generate flow:

1. prefill the context and build `past_key_values`
2. compress the KV cache with an RFT basis
3. continue decode from the compressed cache

This happens in `_compress_kv_rft()`.

The implementation:

- probes or builds an RFT basis per head dimension
- transforms each key/value vector
- keeps only the largest fraction of coefficients
- reconstructs a compressed `DynamicCache`

This is the main place where RFT is integrated directly into modern LLM inference in the live stack.

---

## 6. The Direct Local Model Runtime

File:

- `src/apps/ai_model_wrapper.py`

This file is the direct HuggingFace runtime and is used by:

- the CLI chat
- fallback chat paths
- local generation outside the router

### What it does

`ai_model_wrapper.py` handles:

- local model discovery
- local compatibility checks
- model/tokenizer loading
- prompt building
- generation
- optional LoRA adapter loading
- optional JSON weight reconstruction

### Model discovery

Models are discovered from two places:

1. In-repo HuggingFace-style directories:
   - `ai/models/huggingface/...`
2. Local HF cache snapshots:
   - `ai/hf_cache/hub/models--.../snapshots/...`

This lets the system run entirely from local artifacts once the model is cached.

### Compatibility checks

Before loading, the wrapper checks:

- that the model directory exists
- that `config.json` exists
- that tokenizer files exist
- whether the checkpoint format is compatible with the local Torch runtime

This is a practical stability layer so the UI does not crash on partially cached or incompatible models.

### Model load path

`get_model()` then:

1. resolves the chosen local model path
2. loads tokenizer and model
3. sets pad tokens if needed
4. moves the model to the chosen device
5. optionally loads special weights
6. optionally merges a LoRA adapter

### Optional "quantum/RFT weights" path

The wrapper also supports a JSON-based special weight path:

- `QUANTONIUM_QUANTUM_WEIGHTS_JSON`

If present, it tries to reconstruct or inject weights using:

- `fast_quantum_loader.py`
- or the slower `apply_quantum_weights()` path

This is not the primary runtime for day-to-day chat. It is an experimental weight-reconstruction path layered on top of a standard model shell.

### Transformers runtime prep

The helper:

- `src/apps/transformers_runtime.py`

stubs some SciPy and sklearn imports when needed so text generation can run in Windows environments where those optional dependencies are broken. This is a practical runtime stabilization layer, not part of the model logic itself.

---

## 7. RFTMW: The Memory and Compression Engine

Files:

- `quantonium_os_src/engine/rftmw_memory.py`
- `quantonium_os_src/engine/rftmw_inference.py`
- `quantonium_os_src/engine/RFTMW.py`
- optional native extension: `src/rftmw_native/...`

This is the engineering layer that applies RFT as a memory/compression middleware.

### 7.1 `RFTMWMemoryLayer`

`RFTMWMemoryLayer` is the per-tensor compression router.

Its job is to decide, tensor by tensor, whether to use:

- RFT compression
- INT8 + zlib
- or no compression

#### Main routing rules

The defaults in the current code are:

- `ENTROPY_THRESHOLD = 0.40`
- `KV_KEEP_RATIO = 0.30`
- `MAX_RFT_ERROR = 0.08`

In plain English:

- small tensors are not worth compressing
- low-entropy, structured tensors are candidates for RFT compression
- if RFT reconstruction error is too high, the system falls back to standard quantized compression

### 7.2 What RFT compression means here

For tensors selected for RFT compression, the memory layer:

1. flattens or blocks the tensor
2. transforms the block into an RFT domain
3. keeps the top-magnitude coefficients
4. quantizes magnitude and phase
5. compresses the payload with zlib

This is the practical engineering interpretation of RFT in the LLM stack.

### 7.3 Pack files

The memory layer can persist compressed weights into:

- `.rftmwpk`

These packs let the system avoid recompressing the same model every startup.

That pack path is used by:

- `src/apps/build_rftmw_cache.py`

and by the compressed inference engine.

### 7.4 `CompressedInferenceEngine`

`quantonium_os_src/engine/rftmw_inference.py` wraps a standard HuggingFace causal LM with a compressed-memory workflow:

1. load the original model
2. compress and store weights through `RFTMWMemoryLayer`
3. save or load a pack file
4. reconstruct weights into a fresh model shell when generating

It also records provenance:

- config hash
- state dict hash
- parameter count
- library versions

This is useful when you want reproducibility and proof that a compressed pack came from a real checkpoint.

### 7.5 `RFTMW.py`

`quantonium_os_src/engine/RFTMW.py` is the broader middleware transform engine for the repo's "binary -> wave -> compute -> binary" concept.

It is part of the broader RFT research and patent-practicing stack, but it is not the main chat routing file. For the AI runtime, the most relevant pieces are `rftmw_memory.py` and `rftmw_inference.py`.

### 7.6 Native acceleration

The repo also includes:

- `src/rftmw_native/`

This is a C++/SIMD extension intended to accelerate RFTMW operations and some reconstruction paths.

In the Python code, the native module is optional:

- if present, it is used
- if not present, the Python/Numpy path remains available

---

## 8. Training and Adaptation

Files:

- `src/apps/train_local_chat_lora.py`
- `src/apps/train_rft_science_ai.py`
- `src/apps/build_domain_corpus.py`
- `src/apps/build_open_science_corpus.py`
- `src/apps/training_guardrails.py`
- `src/apps/prepare_open_model.py`
- `src/apps/open_model_registry.py`

### LoRA training

The repo's practical fine-tuning path is LoRA, not full foundation-model retraining.

The local training script can learn from:

- chat transcripts in `logs/chat_*.jsonl`
- or a prepared corpus in `ai/training/datasets/*.jsonl`

The output is a LoRA adapter under:

- `ai/training/models/...`

### Corpus building

The corpus builders extract text from:

- repo docs
- RFT code and docs
- optional open-science or arXiv data

The data is stored in:

- `ai/training/datasets/...`

### Guardrails for training data

`training_guardrails.py` removes or redacts:

- secrets
- PII
- tool-instruction-heavy content

The important design goal here is to keep the fine-tuned model non-agentic by default. The guardrail layer explicitly drops strongly toolish or shell-oriented examples.

### RFTMW pre-stage during training

`train_local_chat_lora.py` also supports an RFTMW pre-stage, where the frozen base model is compressed before or during the training workflow for reproducibility and memory experiments.

### Model prep workflow

`prepare_open_model.py` gives a practical workflow for:

- selecting a curated open-weight model
- caching it locally
- optionally benchmarking it
- optionally building an RFTMW cache pack
- then pointing LoRA training at that model

This is the repo's cleanest end-to-end path for adopting a new local model.

---

## 9. Real Runtime vs Stubbed or Legacy Paths

This part matters.

### The live path

The real AI runtime today is:

`Chatbox -> ModelRouter -> local model -> optional RFT KV compression`

plus the direct wrapper path for CLI and fallback generation.

### The stubbed "quantum" path

The chatbox still imports:

- `quantum_safety_system`
- `quantum_conversation_manager`
- `quantum_rlhf_system`
- `quantum_domain_fine_tuner`

In this checkout those modules resolve to lightweight files under:

- `.venv/src/quantoniumos/`

They are placeholders:

- the safety system is a simple counter
- the conversation manager returns a fallback echo-style response
- the RLHF system returns a simple heuristic score
- the domain fine tuner is a no-op

So these modules are not the main intelligence layer. They are compatibility shims that let the GUI keep running.

### Why this matters

If the router works, the system uses the real local model stack.

If the router is unavailable or crashes, the chatbox currently falls into the stubbed path before it reaches older HF or Ollama fallback code.

That means:

- the router path is the important path to maintain
- the "quantum AI" names in the GUI should not be confused with the actual model runtime

---

## 10. Models in the Current Stack

The current system is built around standard local model families, not one custom proprietary LLM.

Examples referenced directly by the code:

- `Qwen/Qwen3-1.7B`
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- `ai/models/huggingface/Salesforce_codegen-350M-mono`
- `ai/models/huggingface/DialoGPT-small`
- `ai/models/huggingface/EleutherAI_gpt-neo-1.3B`

The curated registry in `open_model_registry.py` also references newer models for future preparation workflows, but only locally available models can be routed at runtime.

So the repo's AI identity is:

- local open-weight models
- task-based routing
- optional LoRA adaptation
- RFT-based memory and KV compression

not:

- one single in-house foundation model

---

## 11. Important Directories

### Runtime assets

- `ai/hf_cache/` - local HuggingFace cache
- `ai/models/huggingface/` - in-repo local model directories
- `ai/cache/rftmw/` - compressed RFTMW pack files
- `logs/` - chat transcripts, feedback, crash logs

### Training assets

- `ai/training/datasets/` - corpora
- `ai/training/models/` - LoRA outputs
- `ai/training/reports/` - training and guardrail reports

### Core code

- `src/apps/qshll_chatbox.py`
- `src/apps/model_router.py`
- `src/apps/ai_model_wrapper.py`
- `quantonium_os_src/engine/rftmw_memory.py`
- `quantonium_os_src/engine/rftmw_inference.py`

---

## 12. Important Environment Variables

The most important switches are:

- `QUANTONIUM_LOCAL_BACKEND=hf|ollama|rftmw`
- `QUANTONIUM_MODEL_ID=<model>`
- `QUANTONIUM_LORA_PATH=<adapter_dir>`
- `QUANTONIUM_LOCAL_ONLY=1`
- `QUANTONIUM_AGENT_MODE=1`
- `QUANTONIUM_SAFE_MODE=1`

RFTMW-specific controls:

- `QUANTONIUM_RFTMW_MODEL_ID`
- `QUANTONIUM_RFTMW_CACHE_PATH`
- `QUANTONIUM_RFTMW_CACHE_DIR`
- `QUANTONIUM_RFTMW_LOAD_DTYPE`
- `QUANTONIUM_RFTMW_RFT_IMPL`
- `QUANTONIUM_RFTMW_KEEP_RATIO`
- `QUANTONIUM_RFTMW_ENTROPY_THRESHOLD`

Runtime stability controls:

- `QUANTONIUM_DISABLE_SCIPY_IMPORTS`
- `QUANTONIUM_DISABLE_SKLEARN_IMPORTS`
- `QUANTONIUM_TORCH_HEALTHCHECK`

---

## 13. End-to-End Summary

If you want the cleanest mental model, think of the AI system this way:

### What it is

A local LLM workbench with:

- a PyQt chat UI
- a task-aware model router
- a HuggingFace-based local runtime
- an experimental RFT memory/compression engine
- a LoRA training pipeline for repo-specific adaptation

### What RFT is doing

RFT is not replacing the transformer architecture.

RFT is acting as:

- a KV-cache compression method in the router
- a per-tensor memory compression method in `RFTMWMemoryLayer`
- a pack-and-restore mechanism in compressed inference

### What the "AI system" really consists of

From a practical engineering point of view, your AI system is:

1. `qshll_chatbox.py` for the user interface and orchestration
2. `model_router.py` for intelligent model dispatch
3. `ai_model_wrapper.py` for direct local model execution
4. `rftmw_memory.py` and `rftmw_inference.py` for RFT-based compression infrastructure
5. the training scripts under `src/apps/` for LoRA and corpus generation

That is the real wiring.

The old "quantum AI" naming survives in some compatibility modules and UI language, but the actual live system is a local routed model stack with RFT-powered memory experiments layered around it.

