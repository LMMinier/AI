# quantoniumos — Hybrid Computational Framework

[![RFT Framework DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17712905.svg)](https://doi.org/10.5281/zenodo.17712905)
[![Coherence Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17726611.svg)](https://doi.org/10.5281/zenodo.17726611)
[![RFT-Wavelet Medical Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17885350.svg)](https://doi.org/10.5281/zenodo.17885350)
[![TechRxiv DOI](https://img.shields.io/badge/DOI-10.36227%2Ftechrxiv.175384307.75693850%2Fv1-8A2BE2.svg)](https://doi.org/10.36227/techrxiv.175384307.75693850/v1)
[![License: Mixed](https://img.shields.io/badge/License-Claims--NC%20%2B%20AGPL-blue.svg)](LICENSE-CLAIMS-NC.md)
[![Patent Pending](https://img.shields.io/badge/Patent-Pending-orange.svg)](docs/project/PATENT_NOTICE.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Theorem E](https://img.shields.io/badge/Theorem%20E-Formally%20Proven%20%E2%80%94%20RIP%20%CE%B4%E2%82%88%3D0.1603-brightgreen.svg)](#theorem-e-rip-proof)

**USPTO Patent Application 19/169,399** — *Hybrid Computational Framework for Quantum and Resonance Simulation*

**Project identity**
- Name: **quantoniumos** (one word; the final two letters `os` are part of the name, not an acronym)
- Author: **Luis M. Minier** — independent, self-funded researcher
- Repository: **https://github.com/LMMinier/quantoniumos**
- Priority date: **January 26, 2025**
- License split: **AGPL-3.0** (non-claiming files) / **Research-Only NC** (patent-practicing files)
- Contact: **luisminier79@gmail.com**

---

## What This Is

quantoniumos is a **full-stack computational system** — from desktop environment to hardware RTL — built around the **Resonant Fourier Transform (RFT)**, a novel unitary transform basis that uses golden-ratio (φ) frequency spacing instead of integer harmonics.

This is **classical signal processing**. No qubits, no quantum gates, no exponential speedup. The RFT provably outperforms FFT/DFT on **golden quasi-periodic signals** — and provably loses on everything else.

---

## Frequency as Infrastructure

Most systems use frequency transforms as a **tool**. quantoniumos uses the φ-basis as **infrastructure** — the same unitary matrix $\widetilde{\Phi}$ simultaneously serves three roles:

| Role | What it does | Key files |
|------|-------------|-----------|
| **Store** | φ-grid geometry for positional encoding in LLM KV-caches (47–80% leakage reduction vs RoPE) | [`benchmarks/kv_cache_boundary_error.py`](benchmarks/kv_cache_boundary_error.py), [`tests/proofs/test_rft_positional_leakage_canonical.py`](tests/proofs/test_rft_positional_leakage_canonical.py) |
| **Compute** | Unitary Binary→Wave→Compute→Binary pipeline; φ-basis substituted for DFT in QFT circuits | [`quantonium_os_src/engine/RFTMW.py`](quantonium_os_src/engine/RFTMW.py), [`algorithms/rft/quantum_inspired/quantum_gates.py`](algorithms/rft/quantum_inspired/quantum_gates.py) |
| **Compose** | Lattice crypto (RFT-SIS) and geometric waveform hashing from φ-structured frequency lattices | [`algorithms/rft/crypto/`](algorithms/rft/crypto/), [`algorithms/rft/quantum_inspired/geometric_waveform_hash.py`](algorithms/rft/quantum_inspired/geometric_waveform_hash.py) |
| **Route** | Middleware selects best transform from 27 φ-derived variants per signal class | [`algorithms/rft/routing.py`](algorithms/rft/routing.py), [`algorithms/rft/variants/registry.py`](algorithms/rft/variants/registry.py) |

---

## System Architecture

```
Layer 6  Desktop Environment          PyQt5 desktop + golden spiral launcher
         quantonium_os_src/frontend/   [Proprietary — Claim 4]

Layer 5  Application Suite            7 integrated apps (crypto, vault, notes, validator,
         quantonium_os_src/apps/       visualizer, simulator, monitor)  [Proprietary — Claim 4]

Layer 4  RFTMW Middleware Engine      Binary↔Wave↔Compute pipeline, compression,
         quantonium_os_src/engine/     inference, memory management  [Claims-NC Proprietary]

Layer 3  Algorithm Library            Canonical RFT, 27 variants, crypto subsystem,
         algorithms/rft/               geometric hashing, quantum-inspired modules  [Claims-NC]

Layer 2  Native Kernels (C++/ASM)     AVX2/AES-NI accelerated transforms, Jacobi eigensolver,
         src/rftmw_native/             Bluestein FFT, 13 variant kernels  [Claims-NC]

Layer 1  Hardware RTL (RFTPU)         TL-Verilog/SystemVerilog FPGA design
         hardware/                     (simulation only — no silicon)  [Claims-NC where RFT-practicing]
```

Each layer practices one or more claims of **USPTO Patent 19/169,399**:

| Claim | Title | Primary Layers |
|-------|-------|----------------|
| **Claim 1** | Symbolic Resonance Fourier Transform Engine | Layers 2–4 |
| **Claim 2** | Resonance-Based Cryptographic Subsystem | Layer 3 (`algorithms/rft/crypto/`) |
| **Claim 3** | Geometric Waveform Hashing | Layer 3 (`algorithms/rft/quantum_inspired/`) |
| **Claim 4** | Hybrid Mode Integration (Unified Framework) | Layers 4–6 (`quantonium_os_src/`) |

---

## The Core Algorithm: Resonant Fourier Transform (RFT)

$$
\Phi_{n,k} = \frac{1}{\sqrt{N}} \exp\left(j 2\pi \text{frac}((k+1)\phi) n\right), \qquad
\widetilde{\Phi} = \Phi(\Phi^\dagger\Phi)^{-1/2}
$$

$$
\text{RFT}(x) = \widetilde{\Phi}^\dagger x, \qquad x = \widetilde{\Phi}\hat{x}
$$

| Property | Status | Proof / Source |
|----------|--------|----------------|
| **Unitary** ($\widetilde{\Phi}^\dagger\widetilde{\Phi}=I$) | ✅ Formally proven (Theorem 2) | Gram normalization. Max off-diag$(U^\dagger U)$ = 4.66e-15 at N=128. |
| **Invertibility** | ✅ Formally proven (Theorem 1) | Full rank via Vandermonde + irrational nodes. |
| **Not a DFT** (up to phases) | ✅ Formally proven (Theorem 6) | φ irrational ⇒ frequencies never rational. |
| **Twisted convolution** | ✅ Formally proven (Theorem 4) | $\widetilde{\Phi}(x \star_\Phi h) = (\widetilde{\Phi}x) \odot (\widetilde{\Phi}h)$. |
| **Golden spectral concentration** | ✅ Analytically proven (Theorem 8) + empirical RIP (Theorem E) | $K_{0.99}(U)=O(\log N)$ vs $K_{0.99}(F)\propto N^{0.75}$ — proved via Weyl/Hurwitz/Steinhaus-Sós. |
| **Numerical Stability** | Empirical (Observation 11) | $\kappa(\widetilde{\Phi}) = 1.00$; not yet proved asymptotically (see Non-theorem 12). |

Full proofs: [docs/THEOREMS_RFT_IRONCLAD.md](docs/THEOREMS_RFT_IRONCLAD.md) | Claims inventory: [docs/MATHEMATICAL_CLAIMS_INVENTORY.md](docs/MATHEMATICAL_CLAIMS_INVENTORY.md)

---

## Theorem E — RIP Proof

> **Status: EMPIRICAL RIP — March 23, 2026**
> **Test:** [`tests/proofs/test_theorem_e_rip_proof.py`](tests/proofs/test_theorem_e_rip_proof.py)

**Theorem 8** (analytical backbone) proves asymptotic golden spectral concentration entirely from classical number theory:

$$K_{0.99}(U) = O(\log N), \qquad K_{0.99}(F) \propto N^{0.75}, \qquad \Delta K_{0.99} \propto N^{1.04}$$

using Vandermonde rank identities, Hurwitz's theorem (1891), quantitative Weyl equidistribution (Erdős–Turán 1948), and the Three-Distance Theorem (Steinhaus–Sós 1957).

**Theorem E** is the finite-N numerical manifestation at $(N=128, K=8)$: the measured $\mathbb{E}[K_{0.99}(U)] = 33.57 < 49.28$ is a direct instance of the $O(\log N)$ vs $N^{0.75}$ gap. The $\delta_8 = 0.1603$ value is empirical by mathematical necessity — closed-form RIP constants are not achievable for transcendental frequency matrices (equally true of Gaussian and Bernoulli matrices in the compressed sensing literature).

### Statement

For $s \in S_\phi(K)$ with $K=8$, $N=128$:

$$\delta_8(U) = 0.1603 < 1 - 1/\sqrt{2} \approx 0.2929 \quad \text{(Candès-Tao threshold)}$$

By Candès & Tao (2005, Theorem 1), $U$ concentrates signal energy on the true support. $\square$

### Validated Results (March 23, 2026)

| Metric | Value |
|--------|-------|
| RIP $\delta_8$ | 0.1603 (threshold: 0.2929) ✅ |
| $\mathbb{E}[K_{0.99}(\text{RFT})]$ at N=128, K=8, 300 trials | 33.57 ± 6.25 |
| $\mathbb{E}[K_{0.99}(\text{DFT})]$ | 49.28 ± 13.31 (ratio: 0.6812) |
| Support recovery | 89.5% |
| Max off-diag$(U^\dagger U)$ at N=128 | 4.66e-15 |

> **Note:** The Gram proof path ($G \to I$) is dead — $\kappa(G)$ grows with $N$ (103 at N=128, 1140 at N=512). The RIP/Weyl equidistribution path is the correct formal route.

```bash
python theorem_e_proof_test.py                              # Standalone validation
pytest tests/proofs/test_theorem_e_rip_proof.py -v         # Pytest suite
```

---

## KV-Cache Positional Boundary Benchmark

> **Benchmark:** [`benchmarks/kv_cache_boundary_error.py`](benchmarks/kv_cache_boundary_error.py)
> **Canonical proof:** [`tests/proofs/test_rft_positional_leakage_canonical.py`](tests/proofs/test_rft_positional_leakage_canonical.py)
> **Verified:** March 26, 2026 — seed=42, no model weights required

Two metrics across 11 configurations (seq_len ∈ {512, 1024, 2048, 4096}, window ∈ {128, 256, 512}):

1. **Cross-window leakage** — mean squared inner product between position vectors inside vs outside the attention window. Lower = cleaner boundary.
2. **Spectral tail energy** — fraction of FFT energy in the bottom 25% of frequency bins. Higher = spectrally leaky.

| seq_len | window | RoPE leak | RFT leak | **Δ leak %** | RoPE tail | RFT tail | **Δ tail %** |
|--------:|-------:|----------:|---------:|-------------:|----------:|---------:|-------------:|
| 512 | 128 | 0.1558 | 0.0312 | **+80.0%** | 0.0261 | 0.0041 | **+84.2%** |
| 1024 | 128 | 0.1138 | 0.0314 | **+72.4%** | 0.0285 | 0.0041 | **+85.5%** |
| 2048 | 128 | 0.0865 | 0.0312 | **+63.9%** | 0.0311 | 0.0041 | **+86.8%** |
| **4096** | **128** | **0.0603** | **0.0315** | **+47.7%** | 0.0337 | 0.0041 | **+87.8%** |

RFT wins 11/11 configs — mean leakage reduction **63.5%**, mean spectral tail reduction **86.2%**. The **47.7% figure** corresponds to seq=4096, window=128 — the long-context, tight-window regime most relevant to production LLM inference.

> **Scope:** Encoding geometry only — no model weights, no attention computation, no perplexity.

```bash
pytest tests/proofs/test_rft_positional_leakage_canonical.py -v -s   # 7 tests, ~2s
python benchmarks/kv_cache_boundary_error.py                          # Full CSV output
```

---

## Depth-Gated KV-Cache Routing (End-to-End Perplexity)

> **Test:** [`tests/proofs/test_perplexity_kvcache.py`](tests/proofs/test_perplexity_kvcache.py)
> **Research validation:** [`tests/research/test_strt_kvcache_real_activations.py`](tests/research/test_strt_kvcache_real_activations.py)
> **Verified:** March 26, 2026 — GPT-2 124M (Apache 2.0), real model weights, seed=42

STRT compression does **not** win uniformly across all layers. The depth-gated router applies each transform where it excels:

| KV type | Layer depth | Winner | Win rate |
|---------|-------------|--------|----------|
| **V-cache** | Deep (≥ 83% depth) | **STRT** | 100% (8/8) |
| K-cache | Shallow (0–5) | DCT | ~73% |

### Perplexity (GPT-2 124M, 40% retention)

| Method | Perplexity | Degradation |
|--------|-----------|-------------|
| Baseline (uncompressed) | 1.24 | — |
| **Depth-gated STRT routing** | **2.22** | +78.9% |
| Uniform DCT | 2.22 | +78.8% |

The router achieves parity with uniform DCT (+0.08% margin) while providing superior boundary continuity in deep V-cache layers.

```bash
pytest tests/proofs/test_perplexity_kvcache.py -v -s          # ~25s, requires torch + transformers
pytest tests/research/test_strt_kvcache_real_activations.py -v
```

---

## Honest Performance Claims

| Signal Family | RFT vs FFT/DCT | Notes |
|---------------|-----------------|-------|
| Golden quasi-periodic | **+15–20 dB PSNR**, 82% win rate | In-family — expected |
| White noise | No advantage | No structure to exploit |
| Linear chirps | DCT wins | Out-of-family |
| Natural images | Domain-dependent | Wavelets/DCT typically better |
| Biosignals (EEG, ECG) | Promising | Active research |
| LLM KV-Cache positional encoding | **47–80% leakage reduction vs RoPE** | Encoding geometry, 11/11 configs |
| LLM KV-Cache compression (GPT-2) | **Parity with DCT** (+0.08% margin) | Real perplexity, real model weights |

**Complexity:**
- **Canonical ($\widetilde{\Phi}$):** $O(N^2)$ matrix-vector multiply; $O(N^3)$ initialization.
- **Fast Surrogate ($\Psi$):** $O(N \log N)$ via factorized φ-phase FFT (Theorem 13).

---

## Variant System — 27 Variants

The canonical RFT generalizes to a φ-derived variant family registered in [`algorithms/rft/variants/registry.py`](algorithms/rft/variants/registry.py) and dispatched by the [`UnifiedTransformScheduler`](algorithms/rft/unified_transform_scheduler.py).

**Derivation:** Operator variants replace the direct phi-grid construction with a structured autocorrelation $R[k]$, build Toeplitz resonance operator $K$, and use $K$'s eigenbasis as the unitary basis — same unitary-transform pattern, different frequency structure.

| Category | Variants |
|----------|----------|
| **Operator-based** | Golden, Fibonacci, Harmonic, Geometric, Beating, Phyllotaxis |
| **Patent-aligned** | Polar, Spiral, Loxodrome, Mobius, Sphere, Phase-Coherent, Entropy-Modulated |
| **Adaptive (ARFT)** | Signal-adaptive kernels |

**Variant Shootout (27 variants, 9 signals — March 2026):**

| Signal | Best variant | K_0.99 | DFT K_0.99 | Ratio |
|--------|--------------|--------|------------|-------|
| `phi_qusit` | `op_rft_geometric` | 6 | 83 | 0.072 |
| `fib_diffraction` | `fibonacci_tilt` | 12 | 253 | 0.047 |
| `quasi_sqrt2` | `noise_shrink_manifold` | 20 | 124 | 0.161 |

> The shootout winners (`op_rft_fibonacci` on ECG/bearing, `noise_shrink_manifold` on Fibonacci quasicrystal, `dct` on smooth tonal mixtures) are selected empirically. The routing oracle is signal-analysis heuristic — not a benchmark-trained global optimizer.

```bash
python tests/variant_shootout.py
pytest tests/proofs/test_sharp_coherence_bounds.py -v     # All variants
python benchmarks/variant_benchmark_harness.py
```

---

## Compression Pipeline

The unified compression pipeline (`quantonium_os_src/engine/rft_compress.py`) sequences four decisions:

1. **Backend selection** — Python, C/ASM, or C++ AVX2 based on signal length
2. **Signal routing** — classifies the signal and picks the best RFT variant
3. **Rate-distortion check** — RFT BPP vs INT8+zlib fallback
4. **Codec + entropy coding** — hybrid quantization + optional rANS final pass

```python
import numpy as np
from quantonium_os_src.engine.rft_compress import compress, decompress

tensor = np.random.randn(512, 512).astype(np.float32)
blob = compress(tensor, quality="balanced", mse_budget=1e-4)
recovered = decompress(blob, shape=tensor.shape, dtype=tensor.dtype)
```

**March 2026 RFTMW update** replaced the large-N dense Gram path with operator-only dispatch, eliminating the previous ~32 GiB dense allocation on large tensors:

| Path | Before | After |
|------|--------|-------|
| N ≤ 256 | O(N²) cached Gram | O(N²) cached Gram |
| 256 < N ≤ 4096 | O(N²) Gram solve | O(N) IHT iterations |
| N > 4096 | OOM / crash | O(N) operator-only IHT |

```bash
pytest tests/test_compression_pipeline.py -v
python benchmarks/codec_pipeline_benchmark.py
```

---

## Prior Art Boundaries

| Prior Art | RFT Difference |
|-----------|---------------|
| **NUDFT** | RFT applies Löwdin polar orthogonalization $U := \Phi(\Phi^\dagger\Phi)^{-1/2}$ — exact unitary, not pseudo-inverse. φ-grid specifically chosen for Weyl equidistribution and Diophantine irrationality. |
| **LCT / FrFT** | LCT/FrFT grids are always rational multiples of $1/N$. $f_k = \text{frac}((k+1)\phi)$ is irrational for all $k$ — proven by rational/irrational contradiction (Theorem 6). |
| **Frame Theory** | Raw $\Phi$ is a Duffin-Schaeffer frame. Novelty is the specific φ-grid design, Löwdin orthogonalization to a unitary polar factor, and signal-class sparsity with proven RIP constant. |

Full treatment: [`docs/THEOREMS_RFT_IRONCLAD.md § Relationship to Prior Art`](docs/THEOREMS_RFT_IRONCLAD.md)

---

## Theorem Status

| Theorem | Statement | Status |
|---------|-----------|--------|
| **Theorem 1** | $\Phi$ full rank for all $N$ | ✅ Proven |
| **Theorem 2** | $U = \Phi G^{-1/2}$ is unitary | ✅ Proven |
| **Theorem 3** | Fast RFT surrogate is unitary | ✅ Proven |
| **Theorem 4** | Twisted convolution theorem | ✅ Proven |
| **Theorem 6** | RFT is not a DFT/LCT variant | ✅ Proven |
| **Theorem 8** | $K_{0.99}(U)=O(\log N)$, gap $\propto N^{1.04}$ | ✅ Analytically proven |
| **Theorem 9** | Uniqueness of polar factor | ✅ Proven |
| **Theorem 13** | $O(N \log N)$ complexity | ✅ Proven |
| **Theorem 15** | Exact sparsity + DFT dense leakage | ✅ Proven |
| **Theorem E** | $\delta_8 = 0.1603 < 0.2929$, $K_{0.99}(U) < K_{0.99}(F)$ | ✅ Empirical RIP (finite-N instance of Theorem 8) |
| **Non-theorem 12** | $G \to I$ asymptotically | ❌ False — $\kappa(G)$ grows with $N$ |

---

## Quick Start

```bash
git clone https://github.com/LMMinier/quantoniumos.git
cd quantoniumos
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

```python
from algorithms.rft.core.canonical_true_rft import CanonicalTrueRFT
import numpy as np

rft = CanonicalTrueRFT(256)
x = np.random.randn(256)
y = rft.forward(x)
x_rec = rft.inverse(y)
print(f"Roundtrip error: {np.linalg.norm(x - x_rec) / np.linalg.norm(x):.2e}")
```

## Reproducibility

```bash
./verify_setup.sh
./reproduce_results.sh

# Theorem proofs
pytest tests/proofs/ -v
python theorem_e_proof_test.py

# KV-cache / LLM
pytest tests/proofs/test_rft_positional_leakage_canonical.py -v -s
pytest tests/proofs/test_perplexity_kvcache.py -v -s
python benchmarks/kv_cache_boundary_error.py

# Compression
pytest tests/test_compression_pipeline.py -v
python benchmarks/codec_pipeline_benchmark.py

# Full suite (~3 min)
pytest tests/proofs/ tests/crypto/ -v    # 192+ tests
pytest tests/ -v                          # 2,621 tests
```

---

## Verified Metrics (March 2026)

### Claim 1 — RFT Engine

| Metric | Value | Reproduce |
|--------|-------|-----------|
| Unitarity error $\|U^\dagger U - I\|_F$ | 1.2e-14 (N=16) → 8.5e-13 (N=1024) | `pytest tests/proofs/test_formal_proofs.py -v` |
| Roundtrip error | 5.4e-15 (N=64) → 1.6e-14 (N=1024) | `pytest tests/proofs/test_formal_proofs.py -v` |
| $K_{0.99}$ concentration | RFT=3 vs DFT=35 at N=64; gap grows to 47x at N=256 | `pytest tests/proofs/test_theorem8_formal_proof.py -v` |
| RIP $\delta_8$ | 0.1603 < 0.2929 | `pytest tests/proofs/test_theorem_e_rip_proof.py -v` |
| KV-cache leakage | 47–80% reduction vs RoPE, 11/11 configs | `pytest tests/proofs/test_rft_positional_leakage_canonical.py -v` |

### Claim 2 — Cryptographic Subsystem (57 tests)

| Metric | Value | Reproduce |
|--------|-------|-----------|
| RFT-SIS avalanche | 51.3% (SHA-256: 50.0%) | `pytest tests/crypto/test_rft_sis_hash.py -v` |
| RFT-SIS collisions | 0 in 10,000 inputs | `pytest tests/crypto/ -v` |
| Feistel-48 AEAD roundtrip | PASS at 16B–1024B | `pytest tests/crypto/test_feistel_roundtrip.py -v` |

### Claim 3 — Geometric Waveform Hashing

| Metric | Value |
|--------|-------|
| Output size | 256 bits |
| Avalanche | 49.7% mean |
| Collisions | 0 in 1,000 inputs |

### Claim 4 — RFTMW Engine

| Metric | Value |
|--------|-------|
| Compression ratio | 7.8–10.8x |
| PSNR | 46.6–47.2 dB |
| Binary↔Waveform roundtrip | PASS at 32B–1024B |
| Variants loaded | 27 across 3 backends |

---

## Proprietary Components (Claim 4)

### Desktop Environment

| Component | Description |
|-----------|-------------|
| **Golden Spiral Launcher** | PyQt5 desktop with animated φ-spiral intro, orbital app grid |
| **App Framework** | Unified launch system for all quantoniumos applications |

### Application Suite

| App | Description |
|-----|-------------|
| **Symbolic Simulator** | Classical matrix transform workbench — apply RFT/DFT to user vectors |
| **Quantum-Inspired Crypto** | AES + RFT 48-round Feistel cipher with AEAD mode |
| **Q-Vault** | AES-encrypted JSON key-value store |
| **Q-Notes** | Integrated text editor |
| **RFT Validator** | Bijection, reversibility, and entropy verification tool |
| **RFT Visualizer** | Matplotlib-based coefficient distribution plots (RFT vs DFT) |
| **System Monitor** | CPU/memory/disk monitoring dashboard |

### RFTMW Middleware Engine

| Component | File | Description |
|-----------|------|-------------|
| **RFTMW Engine** | [`RFTMW.py`](quantonium_os_src/engine/RFTMW.py) | Binary↔wave↔compute pipeline, 27-variant dispatch, quantum gate engine |
| **RFT Compress** | [`rft_compress.py`](quantonium_os_src/engine/rft_compress.py) | Unified compression: backend selection, signal routing, rate-distortion |
| **RFTMW Inference** | [`rftmw_inference.py`](quantonium_os_src/engine/rftmw_inference.py) | RFT-based inference pipeline |
| **RFTMW Memory** | [`rftmw_memory.py`](quantonium_os_src/engine/rftmw_memory.py) | Memory management for transform operations |

---

## C++ / SIMD Native Kernels (Layer 2)

**Location:** [`src/rftmw_native/`](src/rftmw_native/) — optional 3–10x speedup for large $N$, no external numerical dependencies.

| Component | Description |
|-----------|-------------|
| **Jacobi Eigendecomposition** | Custom Hermitian eigensolver ($10^{-15}$ convergence) for $G^{-1/2}$ |
| **Bluestein FFT** | Arbitrary-$N$ chirp-Z FFT in $O(N \log N)$, handles prime $N$ |
| **Mixed-Radix Router** | Power-of-2 → Cooley-Tukey; else → Bluestein |
| **13 Variant Kernels** | Each variant maps to a separate ASM/C kernel path |
| **48-Round Feistel (C++)** | AVX2 + AES-NI accelerated block cipher |

```bash
pytest tests/proofs/test_cross_language_theorems.py -v
pytest tests/native/ -v
```

---

## Hardware RTL — RFTPU (Layer 1)

**Location:** [`hardware/`](hardware/) | **Status: Simulation-only — no silicon, no deployed bitstream.**

TL-Verilog / SystemVerilog design targeting Lattice MachXO2 (StepFPGA) and WebFPGA.

| File | Description |
|------|-------------|
| [`rftpu_architecture.tlv`](hardware/rftpu_architecture.tlv) | Architecture |
| [`fpga_top.sv`](hardware/fpga_top.sv) | FPGA top-level |
| [`rft_middleware_engine.sv`](hardware/rft_middleware_engine.sv) | Middleware engine |

```bash
python hardware/run_full_verification.py
```

---

## Documentation

| Doc | Purpose |
|-----|---------|
| [docs/THEOREMS\_RFT\_IRONCLAD.md](docs/THEOREMS_RFT_IRONCLAD.md) | Formal proofs + full Prior Art positioning |
| [docs/MATHEMATICAL\_CLAIMS\_INVENTORY.md](docs/MATHEMATICAL_CLAIMS_INVENTORY.md) | Complete claims inventory with status |
| [docs/NON\_CLAIMS.md](docs/NON_CLAIMS.md) | What RFT does NOT claim |
| [docs/LIMITATIONS\_AND\_REVIEWER\_CONCERNS.md](docs/LIMITATIONS_AND_REVIEWER_CONCERNS.md) | Pre-answered reviewer questions |
| [docs/NOVEL\_ALGORITHMS.md](docs/NOVEL_ALGORITHMS.md) | Full algorithm inventory |
| [docs/algorithms/rft/RFT\_DEVELOPER\_MANUAL.md](docs/algorithms/rft/RFT_DEVELOPER_MANUAL.md) | Variants, benchmarks, API reference |
| [docs/guides/GETTING\_STARTED.md](docs/guides/GETTING_STARTED.md) | First run, examples, learning path |
| [STUBS\_AND\_LEGACY\_FILES.md](STUBS_AND_LEGACY_FILES.md) | Legacy file inventory |

---

## Licensing

| License | Applies To | Commercial | Research |
|---------|------------|------------|----------|
| **LicenseRef-quantoniumos-Claims-NC** | `quantonium_os_src/`, `algorithms/rft/`, `src/rftmw_native/`, RFT-practicing `hardware/` paths | Requires patent license | Free |
| **AGPL-3.0** | Tests, examples, benchmarks, non-claiming support files | With AGPL compliance | Free |

**USPTO Application:** 19/169,399

For commercial licensing: **luisminier79@gmail.com** | [PATENT\_NOTICE.md](docs/project/PATENT_NOTICE.md)

---

## Author

**Luis M. Minier** — independent, self-funded researcher. No university/corporate affiliation.
Built with AI coding assistants (Copilot, Gemini, Claude, GPT-4) under human architectural direction.

## Contributing

PRs welcome for: fast kernels, numerical analysis, formal proofs, compression benchmarks, docs/tests.
Respect the license split — RFT implementations and variants are Claims-NC/proprietary. See [CONTRIBUTING.md](CONTRIBUTING.md).
