# Legacy UI Shell (`quantonium_os_src/`)

> **Status:** Unmaintained legacy directory. Not part of the active RFT research library.  
> The RFT library lives in [`algorithms/rft/`](../algorithms/rft/) and [`src/rftmw_native/`](../src/rftmw_native/).

---

## What This Actually Is

This directory contains a **PyQt5 desktop GUI shell** that was built as a prototype launcher for local tools during early development. It is a classical Python GUI application — no quantum hardware, no quantum gates, no quantum simulation of any kind.

### Real Contents

```
quantonium_os_src/
├── __init__.py
├── frontend/
│   ├── __init__.py
│   └── quantonium_desktop.py   # PyQt5 window with an animated logo and app grid
├── apps/
│   ├── symbolic_simulator/     # NOT a quantum circuit simulator.
│   │                           # A classical matrix widget that applies RFT/DFT transforms
│   │                           # to user-entered vectors. No qubits.
│   ├── quantum_inspired_crypto/ # Misleading name. Actual content:
│   │                             # AES + the RFT Feistel cipher from rftmw_asm_kernels.hpp.
│   │                             # BB84/E91/B92 listed in old README were NEVER implemented.
│   ├── q_notes/                # A plain text editor backed by local .txt files.
│   │                           # Not quantum-enhanced in any way.
│   ├── q_vault/                # A JSON-backed key-value store with AES encryption.
│   │                           # Not quantum-secure. Uses standard symmetric crypto.
│   ├── rft_validator/          # Runs bijection/reversibility/entropy checks on RFT.
│   │                           # This is the only genuinely useful app here.
│   ├── rft_visualizer/         # Matplotlib plots of RFT vs DFT coefficient distributions.
│   └── system_monitor/         # psutil wrapper: CPU/memory/disk. Nothing RFT-related.
└── engine/                     # Empty placeholder. Never implemented.
```

---

## What Was False in the Previous README

The previous README for this directory made the following claims that were not true:

| Old Claim | Reality |
|-----------|---------|
| "Quantum Circuit Simulator" | Classical matrix multiplication on user vectors. No qubit simulation. |
| "QKD protocol simulator (BB84, E91, B92)" | Not implemented. The app contains AES + RFT cipher stubs only. |
| "Quantum-secure encryption" | AES-128 + RFT Feistel cipher. Classically secure only. |
| "Quantum-enhanced note taking" | A plain QTextEdit widget that saves `.txt` files. |
| "OS Restoration Complete" | This is a PyQt5 window, not an operating system. |
| "All systems operational" | `engine/` is empty. Most apps are stubs with placeholder returns. |

---

## Launch (if you still want to run it)

```bash
# From repo root
pip install PyQt5 psutil matplotlib
python3 quantonium_os_src/frontend/quantonium_desktop.py
```

Expect incomplete functionality. Most apps open a window but do not do meaningful work beyond what is described in the table above.

---

## Why This Directory Still Exists

It is retained for historical continuity and because `rft_validator` and `rft_visualizer` contain some useful interactive debugging surfaces. The rest is candidate for deletion in a future cleanup pass.

For the actual RFT research library, start with:
- [`algorithms/rft/core/canonical_true_rft.py`](../algorithms/rft/core/canonical_true_rft.py)
- [`docs/PROOF_RESULTS.md`](../docs/PROOF_RESULTS.md)
- [`reproduce_results.sh`](../reproduce_results.sh)
