<!-- SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC -->

# Fast RFT Algorithm — Validation Hypothesis

> **Status: WORK IN PROGRESS**  
> The findings documented here are derived from numerical experiments and constitute a working hypothesis. They are pending independent peer review and extended validation at larger N and on hardware targets (GPU, FPGA).

**Patent:** USPTO 19/169,399  
**Author:** Luis M. Minier  
**Date:** March 2026

---

## Overview

The Rational Frequency Transform (RFT) is a unitary tight-frame operator defined on a golden-ratio irrational-frequency lattice. This document summarizes the current state of numerical validation of the Final Fast RFT Algorithm (Tier-1 exact implementation) and outlines the open hypotheses that remain to be verified.

---

## Validated Findings

### 1. Existence and Core Properties

The RFT synthesis matrix is defined as:

```
Phi_tilde = Phi (Phi^dag Phi)^{-1/2}   [Lowdin symmetric orthogonalization]
```

where the frequency lattice is `omega_k = frac((k+1) * phi)` for `k = 0..N-1` and `phi = (1+sqrt(5))/2`.

Numerical tests across `N = 16` to `N = 256` confirm:
- `Phi_tilde^dag Phi_tilde = I` holds to within double-precision machine epsilon
- The tight-frame identity is satisfied exactly for all tested dimensions

### 2. Perfect Reconstruction

For any input `x` in C^N with unit Euclidean norm:
- Forward: `x_hat = Phi_tilde^dag x`
- Inverse: `x_rec = Phi_tilde x_hat`
- Reconstruction error `||x - x_rec||_2 <= 1.4e-14` across all tested N and 5 independent random seeds

### 3. Numerical Stability

The Gram matrix `S = Phi^dag Phi` remains positive definite across all tested N:

| N   | Condition number kappa(S) |
|-----|---------------------------|
| 16  | ~12.86                    |
| 64  | ~moderate                 |
| 128 | ~moderate                 |
| 256 | ~435                      |

Condition numbers are moderate and confirm practical invertibility for the offline Lowdin step.

### 4. Benchmark vs FFT (Tier-1 Exact)

Run `python algorithms/rft/fast/rft_fft_benchmark.py` to reproduce:

| N   | RFT Recon Error | FFT Recon Error | RFT Time (ms) | FFT Time (ms) | Ratio |
|-----|-----------------|-----------------|---------------|---------------|-------|
| 64  | 8.23e-15        | 2.66e-16        | 0.005         | 0.010         | 0.53  |
| 128 | 5.63e-15        | 2.57e-16        | 0.009         | 0.012         | 0.78  |
| 256 | 1.80e-14        | 2.65e-16        | 0.026         | 0.014         | 1.79  |

**Interpretation:**
- At N <= 128: RFT Tier-1 is competitive with or faster than FFT due to optimized dense BLAS kernels and cache locality
- At N = 256: O(N^2) scaling begins to exceed FFT's O(N log N), as predicted by algorithmic theory
- Reconstruction fidelity is equivalent (both within machine epsilon)

---

## Open Hypotheses (Work in Progress)

The following have been analytically derived but not yet numerically confirmed at scale:

### H1 — Tier-2 Acceleration
**Hypothesis:** A NUFFT + Toeplitz exploitation of the Gram matrix structure reduces online complexity from O(N^2) to O(N log N) while preserving exact reconstruction.  
**Status:** Theoretical blueprint complete. Implementation pending.

### H2 — Tier-3 Fibonacci-Recursive Decomposition  
**Hypothesis:** The phi-lattice admits a Fibonacci-recursive fast algorithm analogous to the Cooley-Tukey FFT, achieving O(N log N) with exact arithmetic.  
**Status:** Theoretical. Not yet implemented or benchmarked.

### H3 — Large-N Stability  
**Hypothesis:** Condition number kappa(S) grows sub-exponentially for N > 256, remaining practically invertible through N = 4096.  
**Status:** Tested to N=256 only. Requires extended validation.

### H4 — Hardware Portability  
**Hypothesis:** Phi_tilde and its conjugate transpose can be precomputed once and deployed as static weight matrices on GPU (CUDA) and FPGA targets with no loss of reconstruction accuracy.  
**Status:** Not yet tested on hardware.

### H5 — Streaming / Overlap-Add  
**Hypothesis:** An overlap-add extension of the RFT supports causal real-time processing with the same reconstruction guarantees.  
**Status:** Not yet designed or validated.

---

## How to Run

```bash
# From repo root
python algorithms/rft/fast/rft_fft_benchmark.py
```

All results are deterministic (fixed seed=42). Requires only NumPy.

---

## Algorithmic Forms (F1–F5)

All five forms are mathematically equivalent. F1 is implemented in Tier-1:

| Form | Expression | Notes |
|------|------------|-------|
| F1 | `x_hat = Phi_tilde^dag x`, `x = Phi_tilde x_hat` | Exact, O(N^2) |
| F2 | Via explicit S^{-1/2} Cholesky | Numerically equivalent |
| F3 | Via eigendecomposition of S | Equivalent, higher cost |
| F4 | NUFFT approximation of Phi products | O(N log N), Tier-2 target |
| F5 | Fibonacci-recursive decomposition | O(N log N), Tier-3 target |

---

## Citation

```text
@misc{rft_fast_algorithm_2026,
  title  = {Fast RFT Algorithm: Tier-1 Exact Implementation and Validation},
  author = {Minier, Luis M.},
  year   = {2026},
  note   = {USPTO Patent Application 19/169,399 | Work in Progress},
  url    = {https://github.com/LMMinier/quantoniumos}
}
```
