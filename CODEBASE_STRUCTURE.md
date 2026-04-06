# Codebase Structure

This is the authoritative layout reference for `quantonium-ai`.
Update this file whenever directories are added or removed.

## Package: `quantonium_ai/`

The **only** installable Python package in this repo.

```
quantonium_ai/
  __init__.py              version, package identity
  chat/
    __init__.py
    main.py                GUI and terminal launch entry
    window.py              PyQt5 main window
    inference.py           in-window inference loop
    session.py             conversation session management
    styles.py              Qt stylesheets
    widgets.py             custom Qt widgets
  runtime/
    __init__.py
    model_defaults.py      SINGLE SOURCE OF TRUTH — all model config lives here
    model_router.py        routing logic (reads model_defaults.py only)
    transformers_runtime.py  HuggingFace transformers pipeline wrapper
    open_model_registry.py   supported open-weight model metadata
    ai_model_wrapper.py      unified model wrapper interface
  training/
    __init__.py
    train_local_chat_lora.py  LoRA fine-tuning
    training_guardrails.py    safety/guardrail checks during training
  compression/
    __init__.py
    rftmw_memory.py           RFT-backed KV-cache compression (EXPERIMENTAL)
    _rft_core/
      __init__.py
      rft_minimal.py          Minimal RFT subset needed by rftmw_memory only
  cli/
    __init__.py
    main.py                   quantonium-chat / quantonium-train / quantonium-benchmark
```

## Supporting directories (not packaged)

```
benchmarks/
  kv_cache/      KV-cache benchmark suite
  compression/   Compression ratio benchmarks
tests/
  test_package_smoke.py   Must pass CI
  test_chat_inference.py
  test_model_router.py
  test_compression.py
docs/
  install.md
  models.md
  compression.md
  research/      Patent analysis, origin docs — archive only
examples/
  run_chatbox.py
  run_benchmark.py
```

## What does NOT belong in this repo

These live in the master `quantoniumos` repo:

- `hardware/` — RTL/Verilog/FPGA
- `algorithms/` — full RFT math tree
- `third_party/liboqs*` — post-quantum crypto
- `QVault/`, `q_notes/`, `rft_validator/`, `rft_visualizer/`, `symbolic_simulator/`
- Theorem proof scripts
- Patent analysis docs (archived copy in `docs/research/` only)

## Model configuration rule

**All model names, fallback order, quantization settings, and compression flags
are set in `quantonium_ai/runtime/model_defaults.py` and nowhere else.**

No file may hardcode a model ID string. No file may call `sys.path.insert()`.
