# RFT Core — File Map

> **For reviewers and contributors:** This directory contains the canonical
> Resonant Fourier Transform implementation plus accumulated research files
> that have not yet been migrated to their correct subdirectories.
> The active IP is exactly 4 files. Everything else is labelled below.

---

## ✅ Active IP — Files That Practice Patent Claims

| File | Purpose | Status |
|------|---------|--------|
| `resonant_fourier_transform.py` | **THE canonical RFT** — Gram-normalized φ-grid basis, forward/inverse transforms, BinaryRFT class | **Core IP** |
| `gram_utils.py` | Löwdin normalization (Gram inverse square root). Imported directly by the above. | **Core IP** |
| `canonical_true_rft.py` | `CanonicalTrueRFT` class — backward-compatible wrapper around `resonant_fourier_transform.py`. No independent logic. | **Wrapper** |
| `fibonacci_fast_rft.py` | O(N log N) fast RFT surrogate via Fibonacci decomposition | **Engineering** |

All four are listed in `CLAIMS_PRACTICING_FILES.txt` and licensed under
`LICENSE-CLAIMS-NC.md`.

---

## 📐 Pending Migration → `algorithms/rft/theorems/`

These files implement theoretical results and should live in `theorems/`,
not in `core/`.

| File | What It Is |
|------|------------|
| `transform_theorems.py` | Theorem implementations (Theorems 6, 8, 15, Theorem E) |
| `golden_uncertainty_principle.py` | Uncertainty principle (φ-basis Heisenberg bound) |
| `maassen_uffink_uncertainty.py` | Maassen-Uffink entropic uncertainty bounds |
| `sharp_coherence_bounds.py` | Sharp coherence bounds for RFT vs DFT |
| `theorem8_bootstrap_verification.py` | Empirical bootstrap verification of Theorem 8 |

---

## 🧪 Pending Migration → `algorithms/rft/experimental/`

Research explorations. Not part of any current paper claim.

| File | What It Is |
|------|------------|
| `unified_continuous.py` | Continuous-domain RFT extension (26KB, no benchmark) |
| `continuous_compute.py` | Continuous computation variant (22KB) |
| `true_wave_compute.py` | Wave-domain computation research |
| `symbolic_wave_computer.py` | Symbolic computation layer |
| `golden_reservoir.py` | Golden reservoir model |
| `diophantine_rft_extension.py` | Diophantine number theory extension |
| `kernel_truncation.py` | Kernel truncation approximation (no benchmark) |
| `fast_rft.py` | Fast variant stub (no benchmark vs fibonacci_fast_rft) |
| `fast_rft_surrogate.py` | Alternative surrogate (no benchmark) |
| `oscillator.py` | Oscillator model |

---

## 🗂 Pending Migration → `algorithms/rft/legacy/`

| File | What It Is |
|------|------------|
| `rft_phi_legacy.py` | Explicitly named legacy — pre-Gram-normalization implementation |
| `absolute_novelty.py` | Early research archive. Name is not appropriate for production code. |

---

## 🔧 Pending Migration → `algorithms/rft/utils/`

Infrastructure that does not belong in an algorithm core directory.

| File | What It Is |
|------|------------|
| `bloom_filter.py` | Bloom filter data structure |
| `shard.py` | Sharding utility |
| `geometric_container.py` | Geometric container data structure |
| `vibrational_engine.py` | 632-byte stub |

---

## Migration Status

- [ ] Move theory files to `theorems/`
- [ ] Move experimental files to `experimental/`
- [ ] Move legacy files to `legacy/`
- [ ] Move utility files to `utils/`
- [ ] Update all `import` paths after moves
- [ ] Run full test suite to confirm no breakage

---

*Last updated: March 2026. See git log for change history.*
