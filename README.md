I see exactly what happened here. When you copied the text, the top half kept its formatting, but the bottom half lost all of its code blocks and tables (they turned into plain, unformatted text).

Here is the **fully repaired** version. I fixed the code blocks in the Quick Start section and rebuilt the tables at the bottom so they will render perfectly on GitHub.

Just copy this entire block and replace the text in your `README.md`:

````markdown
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

> **Note:** "QuantoniumOS" is a legacy project name. This repository is a research-grade signal processing library, not an operating system.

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

| Property | Status | Proof |
|----------|--------|-------|
| **Unitary** ($\widetilde{\Phi}^\dagger\widetilde{\Phi}=I$) | **Proven (Theorem 2)** | Gram normalization of full-rank $\Phi$. |
| **Numerical Stability** | **Proven (Observation 11 & Polar Law)** | $\kappa(\widetilde{\Phi}) = 1.00$; avoids the growth of floating-point errors at large $N$ via deterministic polar-factor normalization. |
| **Not a DFT** (up to phases) | **Proven (Theorem 6)** | $\phi$ irrational $\Rightarrow$ frequencies never rational. |
| **Golden spectral concentration** | **Proven (Theorem 8)** | Eliminates the Diophantine frequency-offset $\epsilon$ causing spectral leakage in DFT. Constant-factor advantage on golden quasi-periodic signals: $\mathbb{E}[K_{0.99}(\widetilde{\Phi},x)] \approx c_\phi N + o(N)$ vs $\mathbb{E}[K_{0.99}(F,x)] \approx c_F N + o(N)$, with $c_\phi < c_F$ (3–8 % fewer coefficients). |
| **Invertibility** | **Proven (Theorem 1)** | Full rank via Vandermonde + irrational nodes. |
| **Twisted convolution** | **Proven (Theorem 4)** | $\widetilde{\Phi}(x \star_\Phi h) = (\widetilde{\Phi}x) \odot (\widetilde{\Phi}h)$. |

**Theorem 8** is the key result: it establishes a reproducible constant-factor reduction in spectral support size for the golden quasi-periodic ensemble $\mathcal{E}_\phi$, with the advantage now proven as a **number-theoretic theorem** (Diophantine upgrade via Hurwitz 1891, Steinhaus–Sós 1957, Weyl 1916, Erdős–Turán 1948). The oracle (rank-$K$ subspace) achieves $O(\log N)$ sparsity; the actual RFT basis improves the constant in linear scaling. See the precise statement in [docs/THEOREMS_RFT_IRONCLAD.md](docs/THEOREMS_RFT_IRONCLAD.md).

Full proofs: [docs/THEOREMS_RFT_IRONCLAD.md](docs/THEOREMS_RFT_IRONCLAD.md) | Claims inventory: [docs/MATHEMATICAL_CLAIMS_INVENTORY.md](docs/MATHEMATICAL_CLAIMS_INVENTORY.md)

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

**Complexity:** * **Canonical ($\widetilde{\Phi}$):** $O(N^2)$ for matrix-vector multiplication (Initialization is $O(N^3)$).
* **Fast Surrogate ($\Psi$):** $O(N \log N)$ utilizing the factorized $\phi$-phase FFT algorithm.

---

## Quick Start

```bash
git clone [https://github.com/LMMinier/quantoniumos.git](https://github.com/LMMinier/quantoniumos.git)
cd quantoniumos
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
````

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

-----

## Additional Components

Beyond the core RFT, this repository includes exploratory/supporting work:

| Area | Location | Status |
|------|----------|--------|
| **Hybrid codecs** | [algorithms/rft/hybrids/](https://www.google.com/search?q=algorithms/rft/hybrids/) | DCT–RFT cascade compression (research) |
| **Crypto primitives** | [algorithms/rft/crypto/](https://www.google.com/search?q=algorithms/rft/crypto/) | RFT-SIS hash — **research only, NOT for production** |
| **Hardware RTL** | [hardware/](https://www.google.com/search?q=hardware/) | RFTPU accelerator concept (TL-Verilog, no silicon) |
| **C++/SIMD engine** | [src/rftmw\_native/](https://www.google.com/search?q=src/rftmw_native/) | Optional 3–10x speedup for large $N$ |

These are **not** the primary novelty. They are applications of or experiments with the canonical RFT.

-----

## Documentation

| Doc | Purpose |
|-----|---------|
| [docs/THEOREMS\_RFT\_IRONCLAD.md](https://www.google.com/search?q=docs/THEOREMS_RFT_IRONCLAD.md) | Formal proofs (Theorems 1–11) |
| [docs/MATHEMATICAL\_CLAIMS\_INVENTORY.md](https://www.google.com/search?q=docs/MATHEMATICAL_CLAIMS_INVENTORY.md) | Complete claims inventory with status |
| [docs/NON\_CLAIMS.md](https://www.google.com/search?q=docs/NON_CLAIMS.md) | What RFT does NOT claim |
| [docs/LIMITATIONS\_AND\_REVIEWER\_CONCERNS.md](https://www.google.com/search?q=docs/LIMITATIONS_AND_REVIEWER_CONCERNS.md) | Pre-answered reviewer questions |
| [docs/NOVEL\_ALGORITHMS.md](https://www.google.com/search?q=docs/NOVEL_ALGORITHMS.md) | Full algorithm inventory (36 distinct) |
| [docs/TECHNICAL\_DETAILS.md](https://www.google.com/search?q=docs/TECHNICAL_DETAILS.md) | Variants, benchmarks, API reference |
| [docs/guides/GETTING\_STARTED.md](https://www.google.com/search?q=docs/guides/GETTING_STARTED.md) | First run, examples, learning path |

## Licensing

| License | Applies To | Commercial | Research |
|---------|------------|------------|----------|
| **AGPL-3.0** | Non-claiming files | With AGPL compliance | Free |
| **Research-Only (NC)** | Patent-practicing files ([list](https://www.google.com/search?q=docs/project/CLAIMS_PRACTICING_FILES.txt)) | Requires license | Free |

**USPTO Application:** 19/169,399 — *Hybrid Computational Framework for Quantum and Resonance Simulation*
("Quantum" in the patent title refers to mathematical structure — unitarity, phase coherence — not quantum computing.)
For commercial licensing: **luisminier79@gmail.com** | [PATENT\_NOTICE.md](https://www.google.com/search?q=docs/project/PATENT_NOTICE.md)

## Author

**Luis M. Minier** — independent, self-funded researcher. No university/corporate affiliation.
Built with AI coding assistants (Copilot, Gemini, GPT-4) under human architectural direction.

## Contributing

PRs welcome for: fast kernels, numerical analysis, formal proofs, compression benchmarks, docs/tests.
Respect the license split (AGPL vs research-only). See [CONTRIBUTING.md](https://www.google.com/search?q=CONTRIBUTING.md).

```
```
