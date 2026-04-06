# AI Architecture Deep Dive

Status: April 5, 2026
Scope: What we changed in this session, how the local AI stack is wired, how inference works, how the layers work, and how the new DialoGPT-small distillation path fits into the system.

## Why This File Exists

`docs/AI_RUNTIME_GUIDE_FOR_CHATGPT.md` is the concise truth file.

This document is the full technical walkthrough:

- what we changed
- what model is live vs what model is for research/runtime proofs
- how requests move through the app
- how weights are found and loaded
- how the adaptive scheduler and resonance storage fit together
- how the actual transformer layers work
- how the new DialoGPT distillation training path works

## What We Just Changed

We made a hard boundary between product runtime and research/runtime proofs.

### Product runtime

- Live chatbox default now opens on `ai/models/huggingface/DialoGPT-small`
- Purpose: user-facing conversational assistant
- If the selector is switched back to `auto`, the router still prefers `ai/models/huggingface/Salesforce_codegen-350M-mono`

### Research/runtime proofs

- Research defaults now point to `ai/models/huggingface/DialoGPT-small`
- Purpose: resonance/RFTMW proofs, selective reconstruction tests, storage mechanics

### New code added or changed

- `src/apps/model_defaults.py`
  - central source of truth for product vs research defaults
- `src/apps/ai_model_wrapper.py`
  - auto/default model selection stays CodeGen-first
- `src/apps/build_rftmw_cache.py`
  - research/RFTMW cache builds default to the research model when no explicit model is given
- `quantonium_os_src/engine/rftmw_inference.py`
  - RFTMW engine examples/defaults now point at the research model
- `tests/test_resonance_equivalence.py`
  - defaults to the research model
  - temp-pack roundtrip now uses workspace-local `.pytest_tmp` instead of blocked system temp
- `src/apps/train_dialo_distill.py`
  - new teacher -> student distillation runner for DialoGPT-small
- `src/apps/train_local_chat_lora.py`
  - fixed JSONL corpus loading so local training no longer hangs on `Dataset.from_json(...)`
- `tests/test_research_model_defaults.py`
  - validates the split and the new training helpers

## High-Level System Split

```text
                           PRODUCT PATH

User
  -> PyQt Chatbox
  -> build_reply(...)
  -> ModelRouter
  -> DialoGPT-small local checkpoint by default
  -> response shown in UI


                     RESEARCH / RUNTIME PROOF PATH

DialoGPT-small local checkpoint
  -> ResonanceStorage
  -> AdaptiveScheduler
  -> resonance / RFTMW tests
  -> selective reconstruction experiments


                       TRAINING / IMPROVEMENT PATH

Prompt corpus + chat logs
  -> stronger teacher model
  -> distilled supervised corpus
  -> LoRA fine-tune on DialoGPT-small
  -> adapter saved under .pytest_tmp/ai_training/models/
```

## Source-of-Truth Defaults

The split is now explicit in `src/apps/model_defaults.py`.

```text
DEFAULT_CHATBOX_MODEL_ID        = DialoGPT-small
DEFAULT_RESEARCH_MODEL_ID       = DialoGPT-small
DEFAULT_RFTMW_MODEL_ID          = DEFAULT_RESEARCH_MODEL_ID
DEFAULT_RESONANCE_TEST_MODEL_ID = DEFAULT_RESEARCH_MODEL_ID
DEFAULT_DIALO_STUDENT_MODEL_ID  = DEFAULT_RESEARCH_MODEL_ID
```

That means:

- chatbox and general local chat defaults now open on DialoGPT-small
- resonance / RFTMW / research defaults use DialoGPT-small unless overridden

## End-to-End Live Chatbox Wiring

### Startup graph

```text
src/apps/qshll_chatbox.py
  -> sets OMP_NUM_THREADS=1
  -> sets MKL_NUM_THREADS=1
  -> lazy-exports Chatbox + main
  -> delegates to src/apps/chatbox/main.py

src/apps/chatbox/main.py
  -> installs crash hooks
  -> warms torch before Qt on Windows
  -> creates QApplication
  -> constructs Chatbox window
  -> shows window
```

### Runtime graph

```text
User types message
  -> Chatbox.send_message()
  -> SessionLogger.log(user event)
  -> Chatbox._ai_typing()
  -> QThread + InferenceWorker
  -> build_reply(ctx, prompt, history, forced_model_id)
  -> ModelRouter.route(...)
  -> _ModelLoader.get(...)
  -> loaded HF tokenizer + model
  -> AdaptiveScheduler attachment
  -> optional ResonanceStorage attachment only if explicitly enabled
  -> scheduler.generate(...) or flat model.generate(...)
  -> reply text + route metadata
  -> Chatbox._on_reply(...)
  -> SessionLogger.log(assistant event)
  -> bubble rendered in UI
```

## Module Wiring Map

```text
src/apps/qshll_chatbox.py
  thin launcher shim

src/apps/chatbox/main.py
  app startup, crash hooks, torch warmup, Qt app creation

src/apps/chatbox/window.py
  UI, send/stop flow, chat history, worker-thread orchestration

src/apps/chatbox/inference.py
  build_reply(), router dispatch, fallback chain

src/apps/model_router.py
  task classification, model registry, model loading, prompt formatting, generation

src/apps/ai_model_wrapper.py
  direct local HF wrapper, model discovery, compatibility checks, prompt builders

src/apps/transformers_runtime.py
  torch import healthcheck, scipy/sklearn stubbing, context-window-safe tokenization

quantonium_os_src/engine/adaptive_scheduler.py
  tier selection, block-role selection, entropy-based escalation, hot/cold eviction

quantonium_os_src/engine/resonance_storage.py
  compress/pack weights, zero cold tensors, reconstruct requested blocks, evict cold blocks

quantonium_os_src/engine/rftmw_inference.py
  compressed inference shell for explicit RFTMW workflows

src/apps/train_dialo_distill.py
  teacher generation -> distilled corpus -> student LoRA training

src/apps/train_local_chat_lora.py
  student LoRA trainer
```

## Startup Behavior in Detail

### `src/apps/qshll_chatbox.py`

Responsibilities:

- caps OpenMP/MKL threads before any torch import
- keeps the old import surface alive with lazy `Chatbox` / `main` exports
- forwards execution to the real package implementation

Why it matters:

- avoids Windows OpenMP deadlocks during torch initialization
- keeps old tests/import paths working

### `src/apps/chatbox/main.py`

Responsibilities:

- installs `sys.excepthook` and `threading.excepthook`
- warms torch before Qt on Windows
- creates the Qt app
- shows the main window

Why it matters:

- avoids `WinError 1114` / torch-after-Qt startup failures
- captures crashes to the chatbox log area

### `src/apps/chatbox/session.py`

Responsibilities:

- owns transcript logging, feedback logging, crash logging
- probes writability of the normal `logs/` directory
- falls back to `%TEMP%\\quantoniumos_chatbox_logs` if the repo log dir is not writable

This is now fail-open:

- if the normal log path is blocked, the app still starts
- logging shifts to temp instead of crashing the UI

## Request Lifecycle: One Prompt, End to End

### Step 1: UI submit

`Chatbox.send_message()`:

- reads composer text
- clears input
- creates a user bubble
- logs the user event
- enters `_ai_typing(...)`

### Step 2: background worker

`Chatbox._ai_typing()`:

- snapshots history
- resolves forced model selection if the user picked one
- creates a `QThread`
- creates an `InferenceWorker`
- runs `_non_agentic_reply(...)` in the worker thread

### Step 3: router dispatch

`build_reply(...)` in `src/apps/chatbox/inference.py`:

- prefers the router path first
- if router succeeds, returns:
  - reply text
  - confidence
  - status message
  - route metadata
- if router fails, it falls back through legacy paths

### Step 4: routing

`ModelRouter.route(...)`:

1. classify task from the prompt
2. build candidate model list from `_TASK_PRIORITY`
3. load the model on demand if needed
4. generate with:
   - adaptive scheduler if attached
   - otherwise dense flat `model.generate()`
5. return reply plus route metadata

## Router Architecture

### Task classifier

`src/apps/model_router.py` uses a heuristic classifier:

- `CODE`
- `MATH`
- `CHAT`
- `REASONING`
- `SCIENCE`
- `WRITING`
- `GENERAL`

Signals are simple but fast:

- keyword hits
- short greeting heuristics
- punctuation / structure cues

### Task-to-model priority

Current router policy is intentionally simple:

```text
all tasks -> Salesforce_codegen-350M-mono
```

This is because:

- Qwen was failing on this machine with Windows paging-file exhaustion
- CodeGen is the only currently reliable live route

### Model loading

When `_ModelLoader._load_one()` runs:

1. caps OMP/MKL threads
2. serializes model construction under `_load_lock`
3. calls `prepare_text_generation_runtime()`
4. imports `torch`, `AutoTokenizer`, `AutoModelForCausalLM`
5. resolves the model path
6. loads tokenizer with `local_files_only=True`
7. loads model weights with device-aware kwargs
8. switches to eval mode
9. moves the model to the chosen device
10. tries to attach:
    - `AdaptiveScheduler`
    - `ResonanceStorage` only when explicitly enabled for router loads

## Weight Discovery and Loading

### Discovery

`src/apps/ai_model_wrapper.py` discovers models from:

```text
ai/models/huggingface/*
ai/hf_cache/hub/models--ORG--REPO/snapshots/*
```

### Compatibility checks

`inspect_local_model_compatibility(...)` verifies:

- `config.json`
- tokenizer files
- at least one supported weight format
  - `model.safetensors`
  - `pytorch_model.bin`

It also enforces the `.bin` safety gate:

- `.bin`-only checkpoints require sufficiently new torch
- this is why CodeGen failed under the wrong interpreter earlier

### Active product load path

For the live chatbox:

```text
AutoTokenizer.from_pretrained(path, local_files_only=True)
AutoModelForCausalLM.from_pretrained(path, local_files_only=True, **build_model_load_kwargs(...))
```

### Generation-safe runtime prep

`src/apps/transformers_runtime.py` does two important things:

1. `torch_import_healthcheck()`
   - avoids bad torch startup states
   - prefers in-process import on Windows

2. `prepare_text_generation_runtime()`
   - stubs broken `scipy` / `sklearn` imports
   - keeps Transformers on the text-only path

## Prompt Formatting

There are two main prompt styles in the repo.

### Plain prompt style

Used for CodeGen, DialoGPT, GPT-Neo:

```text
System: ...
User: ...
Assistant: ...
User: current prompt
Assistant:
```

### Chat-template style

Used when the tokenizer exposes a usable chat template.

If the tokenizer supports `apply_chat_template(...)`, the repo will prefer that.

## Adaptive Scheduler: What It Actually Does

`quantonium_os_src/engine/adaptive_scheduler.py` wraps a loaded model and tokenizer.

It has four tiers:

```text
REFLEX   = cheapest
STANDARD = normal
PRECISE  = hard reasoning / math / code repair
RECOVERY = highest fidelity / ambiguity recovery
```

### Tier graph

```text
Prompt
  -> DifficultyEstimator
  -> initial tier
  -> BlockRegistry picks active layer roles
  -> generate()
  -> UncertaintyMonitor watches token entropy
  -> if entropy spikes:
         REFLEX -> STANDARD -> PRECISE -> RECOVERY
  -> EvictionPolicy cools inactive blocks
```

### Tier budgets

```text
REFLEX
  fidelity=0.20
  max_new_tokens=24
  active roles = EMBEDDING, SYNTAX, RESIDUAL

STANDARD
  fidelity=0.40
  max_new_tokens=256
  active roles = EMBEDDING, SYNTAX, CODE, WORLD, RESIDUAL

PRECISE
  fidelity=0.65
  max_new_tokens=512
  active roles = EMBEDDING, SYNTAX, CODE, WORLD, COHERENCE, RESIDUAL

RECOVERY
  fidelity=0.90
  max_new_tokens=512
  active roles = all roles
```

### Important constraint

For dense models without resonance storage:

- block selection is informational
- all dense layers are still physically present
- the scheduler mostly controls:
  - token budget
  - temperature
  - repetition penalty
  - escalation behavior

For resonance-backed models:

- block selection becomes real
- only requested blocks are reconstructed into live tensors

## Resonance Storage: What It Actually Does

`quantonium_os_src/engine/resonance_storage.py` is the bridge between:

- compressed/spectral weight storage
- live dense parameter buffers

### Mental model

```text
Dense model loaded once
  -> compress weights into memory-layer slots
  -> build block index
  -> zero evictable live tensors
  -> keep always-on blocks resident

During generation:
  -> scheduler asks for active parameter names
  -> storage resolves them to block names
  -> requested blocks are reconstructed and injected
  -> cold blocks are zeroed back out
```

### Always-on blocks

These blocks are never evicted:

- `__embedding__`
- `__lm_head__`
- `__final_norm__`
- `__always_on__`

That design prevents "half-dead model" behavior where the shell loses the tensors needed for basic coherence.

### Block index

The block index guarantees:

- every tensor belongs to exactly one block
- no tensor is orphaned
- scheduler parameter names can be resolved to storage block names

### Activation and eviction

`activate_blocks(...)`:

- reconstructs requested blocks
- injects tensors back into live model parameters
- enforces minimum fidelity for always-on blocks

`activate_by_param_names(...)`:

- accepts scheduler parameter names
- maps them to block names
- always includes always-on blocks

`evict_cold(...)`:

- zeroes live tensors for non-hot blocks
- never evicts always-on blocks
- never evicts `__misc__`

### Pack files

`build_resonance_storage(...)`:

- if a `.rftmwpk` exists, it loads from pack
- otherwise it compresses from the live model
- optionally saves the pack for reuse

## Live Product Path vs Research Path

### Live product path

```text
CodeGen-350M
  dense local HF checkpoint
  + AdaptiveScheduler wrapper (default)
  + optional ResonanceStorage only when explicitly enabled
  -> current chatbox runtime
```

### Research path

```text
DialoGPT-small
  dense local HF checkpoint
  + ResonanceStorage
  + AdaptiveScheduler
  -> resonance equivalence tests
  -> RFTMW / selective reconstruction experiments
```

This is the core split we formalized in code.

## Actual Model Shapes

### Live chatbox model: CodeGen-350M

From `ai/models/huggingface/Salesforce_codegen-350M-mono/config.json`:

- architecture: `CodeGenForCausalLM`
- vocab size: `51200`
- hidden size: `1024`
- layers: `20`
- attention heads: `16`
- context window: `2048`
- rotary dim: `32`

### Research model: DialoGPT-small

From `ai/models/huggingface/DialoGPT-small/config.json`:

- architecture: `GPT2LMHeadModel`
- vocab size: `50257`
- hidden size: `768`
- layers: `12`
- attention heads: `12`
- context window: `1024`

## How the Transformer Layers Work

Both active models are decoder-only autoregressive transformers.

That means they do next-token prediction with causal self-attention:

```text
input tokens
  -> embeddings
  -> repeated transformer blocks
  -> final norm / output head
  -> logits over vocabulary
  -> next token sampling or greedy decode
```

### Generic decoder block

```text
x
  -> norm
  -> attention projections
      q = Wq x
      k = Wk x
      v = Wv x
  -> causal attention
      attn = softmax((q k^T) / sqrt(d))
      context = attn v
  -> output projection
  -> residual add
  -> norm
  -> MLP up projection
  -> activation (GELU)
  -> MLP down projection
  -> residual add
```

### DialoGPT-small layer anatomy

Observed parameter families:

- `transformer.wte.weight`
- `transformer.wpe.weight`
- `transformer.h.N.attn.c_attn`
- `transformer.h.N.attn.c_proj`
- `transformer.h.N.ln_1`
- `transformer.h.N.ln_2`
- `transformer.h.N.mlp.c_fc`
- `transformer.h.N.mlp.c_proj`
- `transformer.ln_f`
- `lm_head`

So the block is GPT-2 style:

```text
token ids
  -> wte(token embeddings)
  -> wpe(position embeddings)
  -> block N:
       ln_1
       c_attn      (joint QKV projection)
       attention
       c_proj      (attention output projection)
       residual add
       ln_2
       c_fc        (MLP expand)
       GELU
       c_proj      (MLP project back)
       residual add
  -> ln_f
  -> lm_head
  -> logits
```

### CodeGen-350M layer anatomy

Observed parameter families in load logs:

- `transformer.wte.weight`
- `transformer.h.N.attn.qkv_proj`
- `transformer.h.N.attn.out_proj`
- `transformer.h.N.ln_1`
- `transformer.h.N.mlp.fc_in`
- `transformer.h.N.mlp.fc_out`
- `lm_head`

So the block is CodeGen/GPT-J-style:

```text
token ids
  -> token embedding
  -> block N:
       ln
       qkv_proj    (Q/K/V projection)
       causal self-attention
       out_proj    (attention output projection)
       residual add
       fc_in       (MLP expand)
       GELU
       fc_out      (MLP contract)
       residual add
  -> lm_head
  -> logits
```

## How Generation Works

### Tokenization and truncation

`prepare_generation_batch(...)`:

- infers the model context window
- calculates safe `input + output <= context`
- left-truncates older context
- moves the batch to the selected device

### Generation call

At the end of the path, both the router and direct wrapper use HF `generate(...)`.

Common controls:

- `max_new_tokens`
- `temperature`
- `repetition_penalty`
- `no_repeat_ngram_size`
- `pad_token_id`
- `eos_token_id`

The scheduler can override those based on tier.

## Distillation Path We Added

We added `src/apps/train_dialo_distill.py` to make DialoGPT-small smarter without changing the live chatbox default.

### Training graph

```text
grand_curriculum_compact.jsonl + optional chat logs
  -> build_seed_prompts()
  -> pick_teacher_model_id()
  -> teacher model generates answers
  -> format_example(...) renders student-side supervised text
  -> distilled JSONL corpus written
  -> train_local_chat_lora.py launched
  -> LoRA adapter saved
```

### Teacher selection

Default teacher preference order:

1. `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
2. `Qwen/Qwen3-1.7B`
3. `ai/models/huggingface/EleutherAI_gpt-neo-1.3B`
4. `ai/models/huggingface/Salesforce_codegen-350M-mono`

For the real run in this session, we forced the teacher to:

- `ai/models/huggingface/Salesforce_codegen-350M-mono`

### Student rendering format

The distilled corpus is not raw teacher text pasted blindly.

Each row is rendered through `format_example(...)` in `train_local_chat_lora.py`.

For DialoGPT-small, that means plain supervised text:

```text
System: ...
User: ...
Assistant: ...
```

### LoRA training path

`train_dialo_distill.py` launches `train_local_chat_lora.py` with:

- student model = `DialoGPT-small`
- corpus = distilled JSONL
- target modules = `auto`
- guardrails disabled for this distill run
- local-only loading

The trainer then:

- loads tokenizer + model
- resolves LoRA target modules
- builds a dataset from JSONL rows
- tokenizes
- truncates to `max_seq_len`
- runs supervised fine-tuning
- saves adapter weights

## Why We Had To Fix the Corpus Loader

Before the patch, the training path used `Dataset.from_json(corpus_path)`.

On this machine, that hung for minutes on the local JSONL corpus.

We changed it to:

- manually read JSONL rows
- build `Dataset.from_dict({"text": texts})`

That made local training complete reliably.

## What We Actually Ran

### Boundary/default verification

```text
.\.venv\Scripts\python.exe -m pytest tests\test_research_model_defaults.py -q
```

Result:

- `4 passed`

### Real DialoGPT distillation run

```text
.\.venv\Scripts\python.exe -u -m src.apps.train_dialo_distill ^
  --teacher ai/models/huggingface/Salesforce_codegen-350M-mono ^
  --max_prompts 8 ^
  --max_new_tokens 64 ^
  --epochs 1 ^
  --batch 1 ^
  --grad_accum 1 ^
  --max_seq_len 256 ^
  --distill_out .pytest_tmp/ai_training/datasets/dialo_distill_codegen8.jsonl ^
  --adapter_out .pytest_tmp/ai_training/models/dialo_distill_codegen8 ^
  --local_only
```

Result:

- distilled rows: `8`
- teacher: `Salesforce_codegen-350M-mono`
- student: `DialoGPT-small`
- device: `cpu`

### Training report from the run

From `.pytest_tmp/ai_training/reports/dialo_distill_trainability.json`:

- total parameters: `164,659,200`
- trainable parameters: `1,622,016`
- trainable percent: `0.985%`
- dataset rows: `8`
- epochs: `1`
- batch: `1`
- grad_accum: `1`
- max_seq_len: `256`

Training metrics from the run:

- `train_runtime`: about `621.5s`
- `train_loss`: about `13.31`
- `entropy`: about `4.695`
- `num_tokens`: `776`
- `mean_token_accuracy`: about `0.1164`

Interpretation:

- this is a real end-to-end training run
- it is still a very small starter distillation, not a finished high-quality model

### Resonance equivalence verification

```text
.\.venv\Scripts\python.exe tests\test_resonance_equivalence.py
```

Post-fix result:

- `10 passed, 0 failed`

That matters because the research default now points to DialoGPT-small and the full resonance battery executes cleanly on it.

## Artifact Locations

### Distilled corpus

- `.pytest_tmp/ai_training/datasets/dialo_distill_codegen8.jsonl`
- `.pytest_tmp/ai_training/datasets/dialo_distill_codegen8.jsonl.meta.json`

### Student adapter

- `.pytest_tmp/ai_training/models/dialo_distill_codegen8/adapter_model.safetensors`
- `.pytest_tmp/ai_training/models/dialo_distill_codegen8/adapter_config.json`

### Reports

- `.pytest_tmp/ai_training/reports/dialo_distill_trainability.json`

## What Is Live Right Now

Live product AI:

- Chatbox
- router
- CodeGen-350M
- adaptive scheduler attached when available
- dense local HF generation path
- resonance storage disabled by default on the normal router load path

Live research/runtime proof AI:

- DialoGPT-small
- resonance storage
- adaptive scheduler
- resonance equivalence battery
- selective reconstruction experiments

## What This Does Not Mean

This split does not mean:

- DialoGPT-small is now better than CodeGen
- the chatbox product runtime switched away from CodeGen
- the RFTMW path is the default user-facing runtime
- the 8-row LoRA run is a finished student model

What it does mean:

- the repo now has a clean engineering boundary
- research proofs use a stable, small, safe local shell
- the live app stays on the more useful local coding model
- DialoGPT-small now has a real improvement path through teacher distillation

## Bottom Line

The stack is now split into three clean roles:

```text
CodeGen-350M
  product runtime
  chatbox
  coding assistant

DialoGPT-small
  research shell
  resonance / RFTMW proofs
  distillation target

Teacher models
  intelligence source for student improvement
  used to generate better supervision
```

That is the current architecture in concrete terms:

- UI and chat routing are product-facing
- resonance storage and adaptive scheduling are runtime/memory experiments
- DialoGPT-small is the research shell that now has a real training loop
- CodeGen remains the live local assistant the user actually talks to
