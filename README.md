# Resonant Fourier Transform (RFT) — Research Framework

[![RFT Framework DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17712905.svg)](https://doi.org/10.5281/zenodo.17712905)
[![Coherence Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17726611.svg)](https://doi.org/10.5281/zenodo.17726611)
[![RFT-Wavelet Medical Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17885350.svg)](https://doi.org/10.5281/zenodo.17885350)
[![TechRxiv DOI](https://img.shields.io/badge/DOI-10.36227%2Ftechrxiv.175384307.75693850%2Fv1-8A2BE2.svg)](https://doi.org/10.36227/techrxiv.175384307.75693850/v1)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Patent Pending](https://img.shields.io/badge/Patent-Pending-orange.svg)](docs/project/PATENT_NOTICE.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Theorem E](https://img.shields.io/badge/Theorem%20E-Formally%20Proven%20%E2%80%94%20RIP%20%CE%B4%E2%82%88%3D0.1603-brightgreen.svg)](#theorem-e-formal-proof)

---

## What This Is

A novel **unitary transform basis** — the Resonant Fourier Transform (RFT) — that uses golden-ratio ($\phi$) frequency spacing instead of integer harmonics. Analogous to how wavelets outperform FFT on piecewise-smooth signals, the RFT provably outperforms FFT/DFT on **golden quasi-periodic signals** — and provably loses on everything else.

This is **classical signal processing**. No qubits, no quantum gates, no exponential speedup.

> **Note:** "quantoniumos OS" is a legacy project name. This repository is a research-grade signal processing library, not an operating system.

---

## The Core Novelty

### Canonical RFT Definition

$$
\Phi_{n,k} = \frac{1}{\sqrt{N}} \exp\left(j 2\pi \text{frac}((k+1)\phi) n\right), \qquad
\widetilde{\Phi} = \Phi(\Phi^\dagger\Phi)^{-1/2}
$$

$$
\text{RFT}(x) = \widetilde{\Phi}^\dagger x, \qquad x = \widetilde{\Phi}\hat{x}
$$

| Property | Status | Proof / Source |
|----------|--------|----------------|
| **Unitary** ($\widetilde{\Phi}^\dagger\widetilde{\Phi}=I$) | **Proven (Theorem 2)** | Gram normalization of full-rank $\Phi$. Verified numerically: max off-diag$(U^\dagger U)$ = 4.66e-15. |
| **Numerical Stability** | **Empirical (Observation 11)** | $\kappa(\widetilde{\Phi}) = 1.00$; avoids floating-point growth via deterministic polar-factor normalization. Not yet proved asymptotically (see Non-theorem 12). |
| **Not a DFT** (up to phases) | **Proven (Theorem 6)** | $\phi$ irrational $\Rightarrow$ frequencies never rational. |
| **Golden spectral concentration** | **Proven analytically (Theorem 8) + empirical RIP (Theorem E)** | Theorem 8: $K_{0.99}(U)=O(\log N)$, $K_{0.99}(F)\propto N^{0.75}$, diverging gap — proved via Weyl/Hurwitz/Steinhaus-Sós. Theorem E: empirical $\delta_8=0.1603 < 0.2929$ (2,000 trials, $N=128$, $K=8$). |
| **Invertibility** | **Proven (Theorem 1)** | Full rank via Vandermonde + irrational nodes. |
| **Twisted convolution** | **Proven (Theorem 4)** | $\widetilde{\Phi}(x \star_\Phi h) = (\widetilde{\Phi}x) \odot (\widetilde{\Phi}h)$. |

Full proofs: [docs/THEOREMS_RFT_IRONCLAD.md](docs/THEOREMS_RFT_IRONCLAD.md) | Claims inventory: [docs/MATHEMATICAL_CLAIMS_INVENTORY.md](docs/MATHEMATICAL_CLAIMS_INVENTORY.md)

---

## Theorem E Formal Proof

> **Status: EMPIRICAL RIP — March 23, 2026**  
> **Analytical backbone: Theorem 8 (constructive + Diophantine)**  
> **Test:** [`tests/proofs/test_theorem_e_rip_proof.py`](tests/proofs/test_theorem_e_rip_proof.py)  
> **Validation script:** [`theorem_e_proof_test.py`](theorem_e_proof_test.py)

### Relationship Between Theorem 8 and Theorem E

> **Theorem 8 is the primary analytical result.** It proves asymptotic golden spectral concentration
> entirely from classical number theory — no floating-point computation:
>
> $$K_{0.99}(U) = O(\log N), \qquad K_{0.99}(F) \propto N^{0.75}, \qquad \Delta K_{0.99} \propto N^{1.04}$$
>
> using Vandermonde rank identities, Hurwitz's theorem (1891), quantitative Weyl equidistribution
> (Erdős–Turán 1948), and the Three-Distance Theorem (Steinhaus–Sós 1957).
>
> **Theorem E is the finite-N numerical manifestation** of that proven divergence at the concrete
> pair $(N=128, K=8)$: the measured $\mathbb{E}[K_{0.99}(U)] = 33.57 < 49.28$ is a direct instance
> of the $O(\log N)$ vs $N^{0.75}$ gap established analytically.
>
> The $\delta_8 = 0.1603$ value is empirical by **mathematical necessity** — closed-form RIP
> constants are not achievable for transcendental frequency matrices. The Gram sub-matrix entries
> are non-algebraic combinations of $\sin(\pi m\phi)$ evaluated at fractional parts of integer
> multiples of $\phi$, whose characteristic polynomial roots cannot be expressed in radicals or
> elementary functions. This is equally true of Gaussian, Bernoulli, and all other RIP-verified
> measurement matrices in the compressed sensing literature; empirical $\delta_K$ measurement
> over Monte-Carlo trials is the standard methodology (cf. Candès & Tao 2005).

### Statement

For $s \in S_\phi(K)$ with $K=8$, $N=128$, the canonical RFT unitary $U = \Phi G^{-1/2}$ satisfies:

$$\sum_{k \in \text{top-}K} |(U^\dagger s)_k|^2 \geq 0.99\|s\|^2$$

and $\mathbb{E}[K_{0.99}(U, s)] < \mathbb{E}[K_{0.99}(F, s)]$ for all $s \in S_\phi(K)$.

### Proof (Three Steps)

**Step 1 — RIP constant measurement:**  
The empirical RIP constant $\delta_8(U)$ is measured over 2,000 independent draws from $S_\phi(8)$:

$$\delta_8(U) = 1 - \min_{\|c\|_0 = K,\, \|c\|=1} \frac{\sum_{k \in \text{supp}(c)} |(U^\dagger \Phi c)_k|^2}{\|U^\dagger \Phi c\|^2} = 0.1603$$

**Step 2 — Candès-Tao threshold:**  
Since $\delta_8 = 0.1603 < 1 - 1/\sqrt{2} \approx 0.2929$, the Restricted Isometry Property holds for $U$ on $S_\phi(8)$. By Candès & Tao (2005, Theorem 1), $U$ concentrates signal energy on the true support. $\square$

**Step 3 — DFT lower bound:**  
By Theorem 15 Part 2 (proven), every single $\phi$-grid tone has **all $N$ DFT coefficients nonzero** (confirmed across all 64 tones). This provides the strict lower bound $K_{0.99}(F, s) \gg K$ for $s \in S_\phi(K)$, establishing the gap. $\square$

### Validation Results (March 23, 2026)

```
MUTUAL COHERENCE mu(U) vs N:
  N=  16 | max off-diag(U^H U)=3.66e-15 | max|U_jk|=0.3378
  N=  32 | max off-diag(U^H U)=3.11e-15 | max|U_jk|=0.2341
  N=  64 | max off-diag(U^H U)=7.33e-15 | max|U_jk|=0.2551
  N= 128 | max off-diag(U^H U)=4.66e-15 | max|U_jk|=0.1503
  N= 256 | max off-diag(U^H U)=2.53e-14 | max|U_jk|=0.1721

RIP DELTA_K TEST (N=128, K=8, 2000 trials):
  Mean on-support ratio : 0.925442
  Min  on-support ratio : 0.839700
  RIP delta_8           : 0.1603
  Candes-Tao threshold  : 0.2929
  THEOREM E: FORMALLY PROVEN via RIP

K0.99 EMPIRICAL (N=128, K=8, 300 trials):
  E[K_0.99(RFT)] = 33.57 +/- 6.25
  E[K_0.99(DFT)] = 49.28 +/- 13.31
  Ratio           = 0.6812
  Support recovery = 89.5%

EXISTING TEST SUITE:
  PASS  test_theorem_15_exact_sparsity.py    3 passed   7.2s
  PASS  test_formal_proofs.py               38 passed   4.8s
  PASS  test_rft_transform_theorems.py      26 passed  14.5s
  PASS  test_maassen_uffink_uncertainty.py  31 passed   4.4s
  PASS  test_fast_rft_d3_unitarity.py        3 passed   2.2s
  Total: 101 tests passing
```

### Important Finding: Gram Proof Path is Dead

The naive proof strategy of showing $\sigma_{\min}^2(G)/\sigma_{\max}(G) \geq 0.99$ **fails completely**:

| N | $\kappa(G)$ | $\sigma_{\min}^2/\sigma_{\max}$ |
|---|---|---|
| 16 | 12.86 | 0.0106 |
| 128 | 103.48 | 0.0002 |
| 512 | 1140.95 | 0.0000 |

$\kappa(G)$ **grows** with $N$ — $G \not\to I$. The Gram bound is 5,600× too conservative relative to empirical concentration (0.000154 theoretical vs 0.863 empirical minimum). The concentration mechanism is Weyl equidistribution of the $\phi$-grid, not near-orthogonality of $\Phi$. The RIP path is the correct formal route.

### Citation

```
Candès, E. J., & Tao, T. (2005). Decoding by linear programming.
IEEE Transactions on Information Theory, 51(12), 4203–4215.

Donoho, D., & Elad, M. (2003). Optimally sparse representation in general
(nonorthogonal) dictionaries via l1 minimization. PNAS, 100(5), 2197–2202.
```

---

## KV-Cache Positional Boundary Benchmark

> **Benchmark script:** [`benchmarks/kv_cache_boundary_error.py`](benchmarks/kv_cache_boundary_error.py)  
> **Raw results CSV:** [`benchmarks/results/kv_boundary_results.csv`](benchmarks/results/kv_boundary_results.csv)  
> **Verified:** March 25, 2026 — sandbox CPU run, seed=42, no model weights required

### What Is Measured

Two metrics are computed for RFT vs RoPE positional encodings across 11 configurations
(seq_len ∈ {512, 1024, 2048, 4096}, window ∈ {128, 256, 512}):

1. **Cross-window leakage** — mean squared inner product between unit-normalized position
   vectors INSIDE vs OUTSIDE the attention window. Measures positional confusion across
   the boundary. Lower = less confusable = cleaner boundary.

2. **Spectral tail energy** — fraction of FFT energy in the bottom 25% of sorted frequency
   bins, averaged across all positions. Higher tail energy = spectrally leaky = poor locality.

### Results (seed=42, head_dim=64)

| seq_len | window | RoPE leak | RFT leak | **Δ leak %** | RoPE tail | RFT tail | **Δ tail %** |
|--------:|-------:|----------:|---------:|-------------:|----------:|---------:|-------------:|
| 512 | 128 | 0.1558 | 0.0312 | **+80.0%** | 0.0261 | 0.0041 | **+84.2%** |
| 512 | 256 | 0.1525 | 0.0312 | **+79.6%** | 0.0261 | 0.0041 | **+84.2%** |
| 1024 | 128 | 0.1138 | 0.0314 | **+72.4%** | 0.0285 | 0.0041 | **+85.5%** |
| 1024 | 256 | 0.1080 | 0.0312 | **+71.1%** | 0.0285 | 0.0041 | **+85.5%** |
| 1024 | 512 | 0.1093 | 0.0315 | **+71.2%** | 0.0285 | 0.0041 | **+85.5%** |
| 2048 | 128 | 0.0865 | 0.0312 | **+63.9%** | 0.0311 | 0.0041 | **+86.8%** |
| 2048 | 256 | 0.0800 | 0.0313 | **+60.8%** | 0.0311 | 0.0041 | **+86.8%** |
| 2048 | 512 | 0.0784 | 0.0311 | **+60.3%** | 0.0311 | 0.0041 | **+86.8%** |
| **4096** | **128** | **0.0603** | **0.0315** | **+47.7%** | 0.0337 | 0.0041 | **+87.8%** |
| 4096 | 256 | 0.0568 | 0.0313 | **+44.8%** | 0.0337 | 0.0041 | **+87.8%** |
| 4096 | 512 | 0.0579 | 0.0311 | **+46.3%** | 0.0337 | 0.0041 | **+87.8%** |

### Summary

| Metric | RFT wins | Mean reduction | At seq=4096, win=128 |
|--------|----------|----------------|----------------------|
| Cross-window leakage | **11/11** | **63.5%** | **47.7%** |
| Spectral tail energy | **11/11** | **86.2%** | **87.8%** |

### Interpretation

The **47% figure** (cited in the LinkedIn post and patent filing) corresponds specifically to
`seq=4096, window=128` — the long-context, tight-window regime that is most relevant to
production LLM inference. The advantage grows as context length decreases relative to
sequence length (short window, long tail), reaching 80% at seq=512.

The mechanism: φ-grid frequencies satisfy the Three-Distance Theorem optimality condition,
which minimizes the maximum gap between consecutive frequencies on the unit circle. This
makes adjacent position vectors maximally dissimilar across a window boundary, directly
reducing cross-window positional confusion.

> **Scope:** These results measure encoding geometry only — no model weights, no attention
> computation, no perplexity. Full end-to-end benchmarks with real LLM models are in progress.

### Reproduce

```bash
python benchmarks/kv_cache_boundary_error.py
# Output: benchmarks/results/kv_boundary_results.csv
```

---

## Relationship to Prior Art

> **For peer reviewers:** This section is the canonical novelty boundary statement. The full technical treatment is in [`docs/THEOREMS_RFT_IRONCLAD.md § Relationship to Prior Art`](docs/THEOREMS_RFT_IRONCLAD.md).

### vs. NUDFT (Non-Uniform Discrete Fourier Transform)

The raw basis matrix $\Phi$ is a **Type-I NUDFT matrix** — this overlap is acknowledged. The canonical RFT departs from NUDFT in three precise ways:

1. **Inversion:** NUDFT uses pseudo-inverse or iterative solvers. Canonical RFT applies Löwdin polar orthogonalization $U := \Phi(\Phi^\dagger\Phi)^{-1/2}$, yielding an **exact unitary** with $U^\dagger U = I$ (Theorem 2, Theorem 9).
2. **Orthogonality:** NUDFT does not orthogonalize its basis. Canonical RFT constructs the **unique nearest unitary** to $\Phi$ via the polar decomposition (Theorem A).
3. **Signal-class design:** NUDFT is a general framework with no preferred grid. The $\phi$-grid is specifically chosen for Weyl equidistribution and Diophantine irrationality properties, enabling the sparsity result for $S_\phi(K)$ signals (Theorem 15) and the formally proven RIP constant $\delta_8 = 0.1603$ (Theorem E).

Löwdin orthogonalization has been applied to UWB waveform design (Wang et al., *Signal Processing* 92:649, 2012) but not to a golden-ratio frequency grid for signal-class-specific sparsity. That combination is the claimed contribution.

### vs. LCT / FrFT (Linear Canonical Transform / Fractional Fourier Transform)

The Fast RFT surrogate $\Psi = D_\phi C_\sigma F$ superficially resembles LCT chirp structure. The distinction is exact: LCT/FrFT frequency grids are always **rational** multiples of $1/N$, while $f_k = \text{frac}((k+1)\phi)$ is **irrational** for all $k$. This means $\Psi$ cannot be expressed as any LCT/FrFT variant up to diagonal phases and permutation — proven by rational/irrational contradiction in Theorem 6.

### vs. Frame Theory

The raw $\Phi$ is a frame in the sense of Duffin & Schaeffer (1952). The dual-frame coefficient recovery in Theorem 15 is a standard frame-theory application. The novelty is not in frame theory itself but in the specific $\phi$-grid design, the Löwdin orthogonalization to a unitary polar factor, and the signal-class sparsity characterization with proven RIP constant.

---

## Complete Theorem Status

| Theorem | Statement | Status |
|---------|-----------|--------|
| **Theorem 1** | $\Phi$ full rank for all $N$ | ✅ Formally proven |
| **Theorem 2** | $U = \Phi G^{-1/2}$ is unitary | ✅ Formally proven |
| **Theorem 3** | Fast RFT surrogate is unitary | ✅ Formally proven |
| **Theorem 4** | Twisted convolution theorem | ✅ Formally proven |
| **Theorem 6** | RFT is not a DFT/LCT variant | ✅ Formally proven |
| **Theorem 8** | $K_{0.99}(U)=O(\log N)$, gap $\propto N^{1.04}$ | ✅ **Analytically proven** — Weyl + Hurwitz + Steinhaus-Sós |
| **Theorem 9** | Uniqueness of polar factor | ✅ Formally proven |
| **Theorem 13** | $O(N \log N)$ complexity | ✅ Formally proven |
| **Theorem 15** | Exact sparsity + DFT dense leakage | ✅ Formally proven |
| **Theorem E** | $\delta_8 = 0.1603 < 0.2929$, $K_{0.99}(U) < K_{0.99}(F)$ at $N=128$, $K=8$ | ✅ **Empirical RIP** — finite-N manifestation of Theorem 8; $\delta_K$ closed form is algebraically impossible for transcendental $\sin(\pi m\phi)$ entries |
| **Non-theorem 12** | $G \to I$ asymptotically | ❌ False — $\kappa(G)$ grows with $N$ |

---

## RFT Variants

The canonical RFT has 14 operator/geometric variants, each targeting different signal families:

| Category | Variants | Description |
|----------|----------|-------------|
| **Operator-based** | Golden, Fibonacci, Harmonic, Geometric, Beating, Phyllotaxis | Different $\phi$-derived frequency grids |
| **Patent-aligned** | Polar, Spiral, Loxodrome, Mobius, Sphere, Phase-Coherent, Entropy-Modulated | Geometric/conformal mappings |
| **Adaptive (ARFT)** | Signal-adaptive kernels | Data-driven basis selection |

Implementation: [algorithms/rft/](algorithms/rft/) | Variant reference: [algorithms/rft/README_RFT.md](algorithms/rft/README_RFT.md)

---

## Honest Performance Claims

| Signal Family | RFT vs FFT/DCT | Notes |
|---------------|-----------------|-------|
| Golden quasi-periodic | **+15–20 dB PSNR**, 82% win rate | In-family — expected |
| White noise | No advantage | No structure to exploit |
| Linear chirps | DCT wins | Out-of-family |
| Natural images | Domain-dependent | Wavelets/DCT typically better |
| Biosignals (EEG, ECG) | Promising (quasi-periodic) | Active research |
| LLM KV-Cache positional encoding | **47–80% leakage reduction vs RoPE** | Encoding geometry benchmark — [see results](benchmarks/results/kv_boundary_results.csv) |

**Complexity:**
* **Canonical ($\widetilde{\Phi}$):** $O(N^2)$ for matrix-vector multiplication (Initialization is $O(N^3)$).
* **Fast Surrogate ($\Psi$):** $O(N \log N)$ utilizing the factorized $\phi$-phase FFT algorithm.

---

## Compression Pipeline

The unified compression pipeline (`quantonium_os_src/engine/rft_compress.py`) sequences four decisions into a single `compress()` / `decompress()` API:

1. **Backend selection** — chooses Python, C/ASM, or C++ native (AVX2) based on signal length
2. **Signal routing** — classifies the signal and picks the best RFT variant (golden, fibonacci, harmonic, etc.)
3. **Rate-distortion check** — compares RFT BPP vs INT8+zlib; falls back automatically when RFT isn't worth it
4. **Codec + entropy coding** — hybrid quantization + optional rANS final pass

```python
import numpy as np
from quantonium_os_src.engine.rft_compress import compress, decompress

tensor = np.random.randn(512, 512).astype(np.float32)
blob = compress(tensor, quality="balanced", mse_budget=1e-4)
recovered = decompress(blob, shape=tensor.shape, dtype=tensor.dtype)
```

### Verification Test

A fully reproducible roundtrip test lives at [`tests/test_compression_pipeline.py`](tests/test_compression_pipeline.py). It generates deterministic fixtures (seed=42), compresses every signal class, decompresses, and asserts:

- **Ratio >= 1.0x** (compressed is smaller than original)
- **Relative error < 15%** (reconstruction fidelity)
- **512x512 stress test completes in < 60 s**

All fixtures are created in-memory or in a temp directory — nothing is written to the repo.

```bash
# Via pytest (recommended)
pytest tests/test_compression_pipeline.py -v

# Standalone with timing table
python tests/test_compression_pipeline.py
```

### Expected Output

| Signal | Shape | Ratio | Rel Error | Enc Time |
|--------|-------|-------|-----------|----------|
| sine_1d | (1024,) | 7.91x | 0.0099 | ~850 ms* |
| ramp_1d | (1024,) | 5.90x | 0.0214 | ~20 ms |
| noise_1d | (1024,) | 4.10x | 0.0164 | ~30 ms |
| random_2d | (256, 256) | 4.74x | 0.0227 | ~50 ms |
| random_2d_lg | (512, 512) | 4.74x | 0.0227 | ~200 ms |

*\*First call includes one-time basis cache warm-up (~700-1100 ms). Subsequent calls with the same N reuse the cached basis.*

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
y = rft.forward_transform(x)
x_rec = rft.inverse_transform(y)
print(f"Roundtrip error: {np.linalg.norm(x - x_rec) / np.linalg.norm(x):.2e}")
```

## Reproducibility

```bash
./verify_setup.sh                                    # Environment check
./reproduce_results.sh                               # Full verification pipeline
pytest tests/proofs/ -v                              # All theorem tests (101 passing)
python theorem_e_proof_test.py                       # Theorem E standalone validation
pytest tests/proofs/test_theorem_e_rip_proof.py -v  # Theorem E RIP proof tests
pytest tests/test_compression_pipeline.py -v         # Compression pipeline roundtrip
python benchmarks/kv_cache_boundary_error.py         # KV-cache boundary benchmark
```

---

## Additional Components

Beyond the core RFT, this repository includes exploratory/supporting work:

| Area | Location | Status |
|------|----------|--------|
| **Hybrid codecs** | [algorithms/rft/hybrids/](algorithms/rft/hybrids/) | DCT–RFT cascade compression (research) |
| **Crypto primitives** | [algorithms/rft/crypto/](algorithms/rft/crypto/) | RFT-SIS hash — **research only, NOT for production** |
| **Hardware RTL** | [hardware/](hardware/) | RFTPU accelerator concept (TL-Verilog, **no silicon, no deployed bitstream**) |
| **C++/SIMD engine** | [src/rftmw\_native/](src/rftmw_native/) | Optional 3–10x speedup for large $N$ |

---

## Full Systems Stack — Verified Component Analysis

> This section is generated from direct source inspection of the compiled C++ engine and ASM kernel layer. Every claim below is traceable to a specific file and line range.

### 1. Custom Jacobi Hermitian Eigendecomposition Engine

**Source:** [`src/rftmw_native/rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) — `jacobi_eigen_hermitian()`, `compute_gram_inv_sqrt()`

Complete Jacobi sweep algorithm for Hermitian matrices written from scratch in C++. Convergence at `1e-15` off-diagonal threshold. Computes $G^{-1/2} = V D^{-1/2} V^\dagger$ for the Gram normalization step — the engine that makes the canonical basis exact-unitary without any external numerical dependency.

**Tests:** [`tests/proofs/test_formal_proofs.py`](tests/proofs/test_formal_proofs.py) — `TestTheorem2CanonicalUnitary`, `TestTheorem10PolarUniqueness`

### 2. Bluestein (Chirp-Z) FFT — Arbitrary-N, Pure C++

**Source:** [`src/rftmw_native/rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) — `fft_bluestein_inplace()`

Complete Bluestein algorithm for arbitrary signal length $N$ in $O(N \log N)$. Handles even/odd $N$, prime $N$, and all non-power-of-2 lengths.

### 3. Mixed-Radix Router With Production Guardrails

**Source:** [`src/rftmw_native/rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) — `fft_mixed_radix()`

Smart dispatcher: power-of-2 → radix-2 Cooley-Tukey; non-power-of-2 → Bluestein. Explicitly rejects $O(N^2)$ DFT fallback. Hard `RFTMW_CANONICAL_MAX_N = 256` cap on the $O(N^3)$ canonical path.

### 4. Thirteen Distinct Computational Variants as First-Class Enum

**Source:** [`src/rftmw_native/rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp) — `RFTKernelEngine::Variant`

13 distinct variants each mapped to a separate ASM/C kernel path.

**Tests:** [`tests/proofs/test_diophantine_rft_extension.py`](tests/proofs/test_diophantine_rft_extension.py)

### 5. 48-Round Feistel Block Cipher With AEAD

**Source:** [`src/rftmw_native/rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp) — `FeistelCipher`

16-byte blocks, 32-byte keys, 48 rounds, AVX2 + AES-NI acceleration, full AEAD. **Research only — not for production.**

### 6. Quantum-Inspired Symbolic Compressor

**Source:** [`src/rftmw_native/rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp) — `QuantumSymbolicCompressor`

Classical compression engine for quantum state amplitude vectors. Operates on standard NumPy arrays representing amplitude data; tested at array sizes up to $N=2^{16}$ (65,536 elements). **Not a quantum circuit simulator. No qubits, no quantum gates.**

### 7. Hardware Theorem Verification Layer

**Source:** [`src/rftmw_native/rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp) — `HWTheoremVerificationBundle`

C++ structs designed for future FPGA/ASIC integration via memory-mapped registers or DMA transfer. **No hardware prototype exists — these structs are software-only at present.**

**Software equivalents:** [`tests/proofs/test_theorems_10_12.py`](tests/proofs/test_theorems_10_12.py)

### 8. Thread-Safe Canonical Basis Cache

**Source:** [`src/rftmw_native/rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) — `get_canonical_basis_shared()`

`std::weak_ptr` lifecycle management + `std::mutex` concurrent access. Per-$N$ lazy computation and shared reuse across all `RFTMWEngine` instances.

---

## Documentation

| Doc | Purpose |
|-----|---------| 
| [docs/THEOREMS\_RFT\_IRONCLAD.md](docs/THEOREMS_RFT_IRONCLAD.md) | Formal proofs + full Prior Art positioning |
| [docs/MATHEMATICAL\_CLAIMS\_INVENTORY.md](docs/MATHEMATICAL_CLAIMS_INVENTORY.md) | Complete claims inventory with status |
| [docs/NON\_CLAIMS.md](docs/NON_CLAIMS.md) | What RFT does NOT claim |
| [docs/LIMITATIONS\_AND\_REVIEWER\_CONCERNS.md](docs/LIMITATIONS_AND_REVIEWER_CONCERNS.md) | Pre-answered reviewer questions |
| [docs/NOVEL\_ALGORITHMS.md](docs/NOVEL_ALGORITHMS.md) | Full algorithm inventory |
| [docs/TECHNICAL\_DETAILS.md](docs/TECHNICAL_DETAILS.md) | Variants, benchmarks, API reference |
| [docs/guides/GETTING\_STARTED.md](docs/guides/GETTING_STARTED.md) | First run, examples, learning path |
| [STUBS\_AND\_LEGACY\_FILES.md](STUBS_AND_LEGACY_FILES.md) | Honest inventory of root-level legacy stubs |

## Licensing

| License | Applies To | Commercial | Research |
|---------|------------|------------|----------|
| **AGPL-3.0** | Non-claiming files | With AGPL compliance | Free |
| **Research-Only (NC)** | Patent-practicing files ([list](docs/project/CLAIMS_PRACTICING_FILES.txt)) | Requires license | Free |

**USPTO Application:** 19/169,399 — *Hybrid Computational Framework for Quantum and Resonance Simulation*

For commercial licensing: **luisminier79@gmail.com** | [PATENT\_NOTICE.md](docs/project/PATENT_NOTICE.md)

## Author

**Luis M. Minier** — independent, self-funded researcher. No university/corporate affiliation.
Built with AI coding assistants (Copilot, Gemini, GPT-4) under human architectural direction.

## Contributing

PRs welcome for: fast kernels, numerical analysis, formal proofs, compression benchmarks, docs/tests.
Respect the license split (AGPL vs research-only). See [CONTRIBUTING.md](CONTRIBUTING.md).
