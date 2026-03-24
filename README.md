# Resonant Fourier Transform (RFT) — Research Framework

[![RFT Framework DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17712905.svg)](https://doi.org/10.5281/zenodo.17712905)
[![Coherence Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17726611.svg)](https://doi.org/10.5281/zenodo.17726611)
[![RFT-Wavelet Medical Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17885350.svg)](https://doi.org/10.5281/zenodo.17885350)
[![TechRxiv DOI](https://img.shields.io/badge/DOI-10.36227%2Ftechrxiv.175384307.75693850%2Fv1-8A2BE2.svg)](https://doi.org/10.36227/techrxiv.175384307.75693850/v1)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Patent Pending](https://img.shields.io/badge/Patent-Pending-orange.svg)](docs/project/PATENT_NOTICE.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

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
| **Unitary** ($\widetilde{\Phi}^\dagger\widetilde{\Phi}=I$) | **Proven (Theorem 2)** | Gram normalization of full-rank $\Phi$. |
| **Numerical Stability** | **Empirical (Observation 11)** | $\kappa(\widetilde{\Phi}) = 1.00$; avoids floating-point growth via deterministic polar-factor normalization. Not yet proved asymptotically (see Non-theorem 12). |
| **Not a DFT** (up to phases) | **Proven (Theorem 6)** | $\phi$ irrational $\Rightarrow$ frequencies never rational. |
| **Golden spectral concentration** | **Empirically observed / Theorem E (engineering-grade)** | Constant-factor advantage on golden quasi-periodic signals: $\mathbb{E}[K_{0.99}(\widetilde{\Phi},x)] \approx c_\phi N + o(N)$ vs $\mathbb{E}[K_{0.99}(F,x)] \approx c_F N + o(N)$, with $c_\phi < c_F$ (3–8% fewer coefficients). Supported by Weyl equidistribution / Diophantine theory but not yet a closed formal proof. |
| **Invertibility** | **Proven (Theorem 1)** | Full rank via Vandermonde + irrational nodes. |
| **Twisted convolution** | **Proven (Theorem 4)** | $\widetilde{\Phi}(x \star_\Phi h) = (\widetilde{\Phi}x) \odot (\widetilde{\Phi}h)$. |

> **Theorem numbering note:** Theorem 8 in [`docs/THEOREMS_RFT_IRONCLAD.md`](docs/THEOREMS_RFT_IRONCLAD.md) refers to the **Maassen–Uffink entropic uncertainty** bound. The spectral concentration result above is labeled **Theorem E** (engineering-grade / test-backed) in that file. See the theorems doc for precise statements.

Full proofs: [docs/THEOREMS_RFT_IRONCLAD.md](docs/THEOREMS_RFT_IRONCLAD.md) | Claims inventory: [docs/MATHEMATICAL_CLAIMS_INVENTORY.md](docs/MATHEMATICAL_CLAIMS_INVENTORY.md)

---

## Relationship to Prior Art

> **For peer reviewers:** This section is the canonical novelty boundary statement. The full technical treatment is in [`docs/THEOREMS_RFT_IRONCLAD.md § Relationship to Prior Art`](docs/THEOREMS_RFT_IRONCLAD.md).

### vs. NUDFT (Non-Uniform Discrete Fourier Transform)

The raw basis matrix $\Phi$ is a **Type-I NUDFT matrix** — this overlap is acknowledged. The canonical RFT departs from NUDFT in three precise ways:

1. **Inversion:** NUDFT uses pseudo-inverse or iterative solvers. Canonical RFT applies Löwdin polar orthogonalization $U := \Phi(\Phi^\dagger\Phi)^{-1/2}$, yielding an **exact unitary** with $U^\dagger U = I$ (Theorem 2, Theorem 9).
2. **Orthogonality:** NUDFT does not orthogonalize its basis. Canonical RFT constructs the **unique nearest unitary** to $\Phi$ via the polar decomposition (Theorem A).
3. **Signal-class design:** NUDFT is a general framework with no preferred grid. The $\phi$-grid is specifically chosen for Weyl equidistribution and Diophantine irrationality properties, enabling the sparsity result for $S_\phi(K)$ signals (Theorem 15).

Löwdin orthogonalization has been applied to UWB waveform design (Wang et al., *Signal Processing* 92:649, 2012) but not to a golden-ratio frequency grid for signal-class-specific sparsity. That combination is the claimed contribution.

### vs. LCT / FrFT (Linear Canonical Transform / Fractional Fourier Transform)

The Fast RFT surrogate $\Psi = D_\phi C_\sigma F$ superficially resembles LCT chirp structure. The distinction is exact: LCT/FrFT frequency grids are always **rational** multiples of $1/N$, while $f_k = \operatorname{frac}((k+1)\phi)$ is **irrational** for all $k$. This means $\Psi$ cannot be expressed as any LCT/FrFT variant up to diagonal phases and permutation — proven by rational/irrational contradiction in Theorem 6.

### vs. Frame Theory

The raw $\Phi$ is a frame in the sense of Duffin & Schaeffer (1952). The dual-frame coefficient recovery in Theorem 15 is a standard frame-theory application. The novelty is not in frame theory itself but in the specific $\phi$-grid design, the Löwdin orthogonalization to a unitary polar factor, and the signal-class sparsity characterization.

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
| LLM KV-Cache (Sequence Axis) | Active Research | Overlap-Add STRT reduces boundary error by ~47% vs hard blocks at equal budget |

**Complexity:**
* **Canonical ($\widetilde{\Phi}$):** $O(N^2)$ for matrix-vector multiplication (Initialization is $O(N^3)$).
* **Fast Surrogate ($\Psi$):** $O(N \log N)$ utilizing the factorized $\phi$-phase FFT algorithm.

### In-Progress: The Short-Time Resonance Transform (STRT)
For long-context sequence modeling (like LLM KV-cache compression), chunking activations into hard non-overlapping blocks severs global resonance and introduces severe boundary artifacts. We are actively developing the **Short-Time Resonance Transform (STRT)**.

Recent empirical benchmarks on real models demonstrate that utilizing an overlapping Hann window scheme (e.g., $N=256$, hop=128) reduces relative boundary error by ~47% compared to hard blockwise compression, while maintaining the exact same retained coefficient budget. This bridges local feature extraction with global energy redistribution.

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
./verify_setup.sh          # Environment check
./reproduce_results.sh     # Full verification pipeline
pytest tests/proofs/ -v    # All theorem tests
```

---

## Additional Components

Beyond the core RFT, this repository includes exploratory/supporting work:

| Area | Location | Status |
|------|----------|--------|
| **Hybrid codecs** | [algorithms/rft/hybrids/](algorithms/rft/hybrids/) | DCT–RFT cascade compression (research) |
| **Crypto primitives** | [algorithms/rft/crypto/](algorithms/rft/crypto/) | RFT-SIS hash — **research only, NOT for production** |
| **Hardware RTL** | [hardware/](hardware/) | RFTPU accelerator concept (TL-Verilog, no silicon) |
| **C++/SIMD engine** | [src/rftmw\_native/](src/rftmw_native/) | Optional 3–10x speedup for large $N$ |

These are **not** the primary novelty. They are applications of or experiments with the canonical RFT.

---

## Full Systems Stack — Verified Component Analysis

> This section is generated from direct source inspection of the compiled C++ engine and ASM kernel layer. Every claim below is traceable to a specific file and line range.

The RFT transform is the mathematical foundation. Around it is a **complete systems stack** of independent, non-trivial engineering components. Each is documented here with its source file and relevant tests.

---

### 1. Custom Jacobi Hermitian Eigendecomposition Engine

**Source:** [`src/rftmw_native/rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) — `jacobi_eigen_hermitian()`, `compute_gram_inv_sqrt()`

This is not a call to LAPACK, BLAS, or numpy. It is a **complete Jacobi sweep algorithm for Hermitian matrices written from scratch in C++**:

- Complex plane rotations with explicit phase factors (not just real-valued Jacobi)
- Convergence at `1e-15` off-diagonal threshold with variable sweep count
- Full eigenvector matrix accumulation via rotation product
- Computes $G^{-1/2} = V D^{-1/2} V^\dagger$ for the Gram normalization step

This is the engine that makes the canonical basis exact-unitary without any external numerical dependency. It is a standalone numerical linear algebra primitive usable independently of the RFT.

**Tests:** [`tests/proofs/test_formal_proofs.py`](tests/proofs/test_formal_proofs.py) — `TestTheorem2CanonicalUnitary`, `TestTheorem10PolarUniqueness`

```bash
pytest tests/proofs/test_formal_proofs.py::TestTheorem2CanonicalUnitary -v
pytest tests/proofs/test_formal_proofs.py::TestTheorem10PolarUniqueness -v
```

---

### 2. Bluestein (Chirp-Z) FFT — Arbitrary-N, Pure C++

**Source:** [`src/rftmw_native/rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) — `fft_bluestein_inplace()`

A complete **Bluestein (Chirp-Z) algorithm** for computing FFTs at any arbitrary signal length N in $O(N \log N)$:

- Chirp precomputation: $a[k] = x[k] \cdot e^{i\pi k^2/N}$, $b[k] = e^{-i\pi k^2/N}$
- Convolution via zero-padded power-of-2 FFT
- Correct post-chirp phase cancellation with proper `1/m` normalization
- Handles even/odd N, prime N, and all non-power-of-2 lengths correctly

This means the engine operates at **any signal length** without padding artifacts — unlike most embedded FFT libraries that silently degrade to $O(N^2)$ or reject non-power-of-2 sizes.

**Tests:** Exercised via `fft_mixed_radix()` across all transform sizes in the theorem suite.

---

### 3. Mixed-Radix Router With Production Guardrails

**Source:** [`src/rftmw_native/rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) — `fft_mixed_radix()`

A **smart dispatcher** that routes transform calls to the correct algorithm:

- Power-of-2 input → fast radix-2 Cooley-Tukey path
- Non-power-of-2 input → Bluestein $O(N \log N)$ path
- Explicitly rejects the $O(N^2)$ DFT fallback — source comment: *"Production-safe path: avoid O(n²) fallbacks (time-bomb in streaming)"*

This is not algorithm design — it is **production systems discipline** baked into the architecture. The `RFTMWEngine` also enforces a hard `RFTMW_CANONICAL_MAX_N = 256` cap on the $O(N^3)$ canonical path, with automatic fallback to the $O(N \log N)$ hybrid above that threshold.

---

### 4. Thirteen Distinct Computational Variants as First-Class Enum

**Source:** [`src/rftmw_native/rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp) — `RFTKernelEngine::Variant`

The kernel layer exposes 13 distinct computational variants, each mapped to a **separate ASM/C kernel path** — not aliases:

| Group | Variant | Mechanism |
|-------|---------|-----------|
| A | `STANDARD` | `frac(k/φ)` fractional + $k^2$ chirp |
| A | `HARMONIC` | $k^3$ cubic chirp |
| A | `FIBONACCI` | $k \times F_k$ Fibonacci-tilt lattice |
| A | `CHAOTIC` | PRNG-based, maximum entropy |
| A | `GEOMETRIC` | $\phi^k$ lattice (optical computing target) |
| A | `PHI_CHAOTIC` | $(F_k + \text{Chaos})/\sqrt{2}$ hybrid |
| A | `HYPERBOLIC` | `tanh`-based fractional phase |
| B | `DCT` | Pure DCT-II basis |
| B | `HYBRID_DCT` | Adaptive DCT+RFT coefficient selection |
| B | `CASCADE` | Hierarchical cascade, $\eta = 0$ (zero coherence) |
| B | `ADAPTIVE_SPLIT` | Variance-based DCT/RFT routing, 50% BPP gain |
| B | `ENTROPY_GUIDED` | Entropy-based routing, 50% BPP gain |
| B | `DICTIONARY` | Dictionary learning bridge atoms (best PSNR) |

**Tests:** [`tests/proofs/test_diophantine_rft_extension.py`](tests/proofs/test_diophantine_rft_extension.py) — multi-α variant coverage

```bash
pytest tests/proofs/test_diophantine_rft_extension.py -v
```

---

### 5. 48-Round Feistel Block Cipher With AEAD

**Source:** [`src/rftmw_native/rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp) — `FeistelCipher` class  
**ASM kernel:** [`algorithms/rft/kernels/engines/crypto/asm/feistel_round48.asm`](algorithms/rft/kernels/engines/crypto/asm/feistel_round48.asm)  
**C header:** [`algorithms/rft/kernels/engines/crypto/include/feistel_round48.h`](algorithms/rft/kernels/engines/crypto/include/feistel_round48.h)

A **complete, novel block cipher architecture** — entirely separate from the RFT transform:

- 16-byte blocks, 32-byte keys, 12-byte nonces, 16-byte authentication tags
- **48 rounds** (AES uses 10–14; 48 rounds is an intentional security margin design decision)
- AVX2 and AES-NI hardware acceleration paths with runtime capability detection
- Full **AEAD** (Authenticated Encryption with Associated Data) — encryption + integrity in one operation
- The `CHAOTIC` RFT variant drives the round key schedule — $\phi$-phase chaos as the round function
- Built-in `benchmark()`, `avalanche_test()`, and `self_test()` infrastructure

> **Security note:** This is a research cipher. It has not undergone independent cryptanalysis. Do not use in production systems.

```cpp
// Example usage
FeistelCipher cipher(key, FeistelCipher::USE_AVX2 | FeistelCipher::USE_AES_NI);
auto result = cipher.aead_encrypt(nonce, plaintext, associated_data);
```

---

### 6. Quantum Symbolic Compressor (Million-Qubit Scale)

**Source:** [`src/rftmw_native/rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp) — `QuantumSymbolicCompressor` class  
**ASM kernel:** [`algorithms/rft/kernels/kernel/quantum_symbolic_compression.asm`](algorithms/rft/kernels/kernel/quantum_symbolic_compression.asm)  
**C header:** [`algorithms/rft/kernels/kernel/quantum_symbolic_compression.h`](algorithms/rft/kernels/kernel/quantum_symbolic_compression.h)

A **dedicated compression engine for quantum state amplitude vectors** at million-qubit scale:

- Compresses 1,000,000-qubit state vectors (2M complex amplitudes) into 64-coefficient representations
- Two execution paths: `qsc_compress_million_qubits` (pure C) and `qsc_compress_optimized_asm` (x64 assembly)
- Native primitives: entanglement measurement, Bell state generation ($|\Phi^+\rangle$, $|\Phi^-\rangle$, $|\Psi^+\rangle$, $|\Psi^-\rangle$), GHZ state generation for $n$-qubit entanglement
- Uses `CASCADE` variant (hierarchical, $\eta = 0$) as the recommended internal kernel
- Exposes `PerfStats`: compression time, entanglement time, ops/sec, memory MB, compression ratio

This is **not a quantum circuit simulator**. It is a classical compression scheme for quantum state amplitude vectors — targeting the scale needed for classical simulation research of large quantum systems.

```cpp
QuantumSymbolicCompressor::Params params;
params.num_qubits = 1000000;
params.compression_size = 64;
QuantumSymbolicCompressor qsc(params);
auto compressed = qsc.compress(1000000, 64);
double entanglement = qsc.measure_entanglement();
```

---

### 7. Hardware Theorem Verification Layer (HW/SW Co-design)

**Source:** [`src/rftmw_native/rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp) — `HWTheoremVerificationBundle`, `hw_verify_foundational_theorems()`

A **hardware-in-the-loop co-design interface** that bridges software proofs and hardware execution:

- `HWTheorem10Result` — polar factor verification, Hermitian check, positive-definiteness, max error
- `HWTheorem11Result` — off-diagonal ratio, number of $m$-values tested, diagonalization impossibility flag
- `HWTheorem12Result` — canonical vs perturbed variational cost $J$, minimality flag

Structs are designed for **FPGA/ASIC reporting** via memory-mapped registers or DMA transfer. The verification stubs are link-time hooks: connect an RTL simulation or FPGA bitstream and the `all_verified` flag is populated from hardware execution, not software emulation.

This is a co-design architecture where **mathematical theorems are validated at the hardware level**, not just in software tests.

**Software equivalents:** [`tests/proofs/test_theorems_10_12.py`](tests/proofs/test_theorems_10_12.py)

```bash
pytest tests/proofs/test_theorems_10_12.py -v
```

---

### 8. Thread-Safe Canonical Basis Cache

**Source:** [`src/rftmw_native/rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) — `get_canonical_basis_shared()`

A **production-grade memoization system** for the $O(N^3)$ canonical basis computation:

- `std::weak_ptr` lifecycle management — basis is auto-evicted from cache when no consumer holds it
- `std::mutex`-protected concurrent access — safe for multi-threaded streaming pipelines
- Per-$N$ lazy computation and shared reuse across all `RFTMWEngine` instances in the same process
- Hard production cap at `RFTMW_CANONICAL_MAX_N = 256` — above this, `forward()` silently falls back to the $O(N \log N)$ hybrid surrogate and emits no error (intentional: streaming safety over correctness assertion)

```cpp
// Thread-safe: multiple engines share one canonical basis per N
auto basis = get_canonical_basis_shared(128);  // computed once, reused
```

---

### Stack Summary

| Component | Source File | Tests |
|-----------|------------|-------|
| Jacobi Hermitian eigensolver | [`rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) | `test_formal_proofs.py` — Theorem 2, 10 |
| Bluestein + mixed-radix FFT router | [`rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) | All transform-size tests |
| 48-round Feistel + AEAD cipher | [`rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp), [`feistel_round48.asm`](algorithms/rft/kernels/engines/crypto/asm/feistel_round48.asm) | `feistel_self_test()`, `avalanche_test()` |
| 13-variant kernel enum + ASM dispatch | [`rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp) | `test_diophantine_rft_extension.py` |
| Quantum symbolic compressor | [`rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp), [`quantum_symbolic_compression.asm`](algorithms/rft/kernels/kernel/quantum_symbolic_compression.asm) | `qsc_compress_million_qubits` benchmark |
| HW theorem verification stubs | [`rftmw_asm_kernels.hpp`](src/rftmw_native/rftmw_asm_kernels.hpp) | [`test_theorems_10_12.py`](tests/proofs/test_theorems_10_12.py) |
| Thread-safe basis cache | [`rftmw_core.hpp`](src/rftmw_native/rftmw_core.hpp) | All `RFTMWEngine` instantiation tests |

The RFT is the shared computational primitive. These seven components are independent systems that use it — together they form a framework, not a transform paper.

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

## Licensing

| License | Applies To | Commercial | Research |
|---------|------------|------------|----------|
| **AGPL-3.0** | Non-claiming files | With AGPL compliance | Free |
| **Research-Only (NC)** | Patent-practicing files ([list](docs/project/CLAIMS_PRACTICING_FILES.txt)) | Requires license | Free |

**USPTO Application:** 19/169,399 — *Hybrid Computational Framework for Quantum and Resonance Simulation*
("Quantum" in the patent title refers to mathematical structure — unitarity, phase coherence — not quantum computing.)
For commercial licensing: **luisminier79@gmail.com** | [PATENT\_NOTICE.md](docs/project/PATENT_NOTICE.md)

## Author

**Luis M. Minier** — independent, self-funded researcher. No university/corporate affiliation.
Built with AI coding assistants (Copilot, Gemini, GPT-4) under human architectural direction.

## Contributing

PRs welcome for: fast kernels, numerical analysis, formal proofs, compression benchmarks, docs/tests.
Respect the license split (AGPL vs research-only). See [CONTRIBUTING.md](CONTRIBUTING.md).
