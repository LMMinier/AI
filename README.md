# quantonium-ai

> Local AI chat runtime with optional RFT-backed KV-cache compression.

---

## What runs today

| Command | What it does |
|---|---|
| `quantonium-chat` | Launch local chatbox (PyQt5 GUI or terminal fallback) |
| `quantonium-train` | LoRA fine-tune a local model |
| `quantonium-benchmark` | Run KV-cache and compression benchmarks |

**Supported local models (no API key required):**
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0` — default chat model
- `Qwen/Qwen1.5-0.5B-Chat`
- `microsoft/DialoGPT-small`
- `Salesforce/codegen-350M-mono` — default code model

---

## Install

```bash
# Chat GUI only (recommended starting point)
pip install -e ".[gui]"

# Chat GUI + LoRA training
pip install -e ".[gui,train]"

# Everything
pip install -e ".[all]"
```

Requires Python 3.10+.

---

## Launch

```bash
# GUI chatbox
quantonium-chat

# Terminal mode (no PyQt5 needed)
quantonium-chat --no-gui

# Specify a model
quantonium-chat --model Qwen/Qwen1.5-0.5B-Chat

# Enable RFT KV-cache compression (requires [compression] extra)
quantonium-chat --compression
```

---

## What RFT compression does here

`quantonium_ai/compression/rftmw_memory.py` applies Resonant Fourier Transform
projection to the KV-cache, reducing memory footprint during long-context inference.

This is **experimental**. See [`docs/compression.md`](docs/compression.md) for architecture details
and [`COMPRESSION_ARCHITECTURE.md`](COMPRESSION_ARCHITECTURE.md) for the full technical write-up.

> RFT is a patented signal-processing transform (USPTO Application 19/169,399).
> See `LICENSE-CLAIMS-NC.md` for usage terms.

---

## Package layout

```
quantonium_ai/
  chat/          GUI and terminal chat frontend
  runtime/       Model loading, routing, inference (model_defaults.py is the single config source)
  training/      LoRA fine-tuning scripts
  compression/   RFT-backed KV-cache compression
  cli/           Python entrypoints (quantonium-chat / train / benchmark)
```

---

## What is experimental

- RFT KV-cache compression (`--compression` flag) — validated in benchmarks, not production-hardened
- LoRA training pipeline — functional, not yet tuned for all supported base models

## What is not in this repo

Hardware/RTL, full theorem trees, patent analysis docs, broader RFT research, and the
quantoniumos research framework live in the **master quantoniumos repo**, not here.

---

## License

- Base runtime: [AGPL-3.0](LICENSE)
- RFT compression code: [Claims-NC](LICENSE-CLAIMS-NC.md) — non-commercial only; commercial use requires a written license
- Proprietary components: [SPX-Proprietary](LICENSE-SPX-PROPRIETARY.md)

See [`NOTICE`](NOTICE) for third-party attributions.
