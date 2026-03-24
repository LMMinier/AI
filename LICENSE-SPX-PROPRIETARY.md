# SPX PROPRIETARY LICENSE

**SPDX-License-Identifier: LicenseRef-SPX-Proprietary**

**Version 1.0 — March 2026**
**Copyright © 2024–2026 Luis M. Minier. All rights reserved.**

---

## SCOPE

This license governs ALL files bearing the SPDX header:

```
# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
```

This includes, but is not limited to:

- The **Resonance Fourier Transform (RFT)** mathematical formulation and all variants
- The **Gram-normalized basis** construction: Φ̃ = Φ(ΦᴴΦ)^{-1/2}
- The **Hybrid FFT/RFT Transform** formula: Y = E ⊙ FFT(x)/√N, where E[k] = e^{i·2π·frac((k+1)φ)}
- **Theorems 1–9** and all associated mathematical proofs and derivations
- The **RFTMW Spectral-Entropy-Routed Memory Middleware** architecture
- The **Kernel ROM** definition and φ-grid sampling scheme
- All **algorithm architecture documents**, design specifications, and scheme descriptions
- All **hardware RTL** files implementing the above algorithms
- All files in `algorithms/rft/core/theorems/`, `algorithms/rft/core/experimental/`
- Files in `quantonium_os_src/engine/` implementing patent-claimed methods
- Any file explicitly marked with this SPDX identifier

---

## GRANT OF RIGHTS

Subject to this license, Luis M. Minier grants you the following **limited rights only**:

| Right | Permitted | Conditions |
|-------|-----------|------------|
| **View / Read** | ✅ YES | For peer review and academic verification only |
| **Run (verification)** | ✅ YES | To reproduce published results for scientific validation |
| **Cite in publications** | ✅ YES | With attribution per Section 4 of LICENSE-CLAIMS-NC.md |
| **Copy** | ❌ NO | Not permitted without written commercial license |
| **Modify** | ❌ NO | Not permitted without written commercial license |
| **Redistribute** | ❌ NO | Not permitted under any circumstances |
| **Implement independently** | ❌ NO | "Clean room" implementations of claimed methods are prohibited |
| **Fork** | ❌ NO | Not permitted without written commercial license |
| **Sublicense** | ❌ NO | Not permitted |
| **Commercial use** | ❌ NO | Requires separate written patent license |
| **Hardware fabrication** | ❌ NO | ASIC/FPGA manufacture requires written patent license |

---

## PATENT NOTICE

The algorithms, mathematical frameworks, and architectural designs in files
bearing this identifier are subject to:

**U.S. Patent Application 19/169,399**
"Hybrid Computational Framework for Quantum and Resonance Simulation"
Inventor: Luis M. Minier
Filing Status: Pending

And any continuation, divisional, or foreign counterpart applications filed
subsequently.

**NO PATENT LICENSE IS GRANTED** under this agreement for any purpose.
Commercial practice of any claimed method requires a separate written
patent license from Luis M. Minier.

---

## RELATIONSHIP TO AGPL

The GNU Affero General Public License (AGPL-3.0-or-later) that applies to
certain files in this repository (specifically: `tests/`, `examples/`,
`benchmarks/`) **does NOT apply to files bearing this SPX identifier**.

The AGPL grant in this repository is explicitly scoped to research
reproducibility harnesses only. It does **not** transfer, dilute, or grant
any rights to:

- The mathematical formulations implemented by those harnesses
- The algorithms called by those harnesses
- The architectural designs tested by those harnesses
- Any intellectual property protected by this SPX license or USPTO 19/169,399

Running an AGPL-licensed test file does not grant you any rights to the
underlying SPX-licensed algorithm it validates.

---

## TRADEMARKS

The following are trademarks of Luis M. Minier and are NOT licensed under
any open-source or research license in this repository:

- **QuantoniumOS**
- **RFTPU**
- **Φ-RFT**
- **RFTMW**

Use of these marks requires separate written trademark authorization.

---

## DISCLAIMER

THE COVERED FILES ARE PROVIDED FOR PEER REVIEW AND SCIENTIFIC VERIFICATION
ONLY. THEY ARE PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND. IN NO EVENT
SHALL LUIS M. MINIER BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY
ARISING FROM ACCESS TO OR USE OF THESE FILES.

---

## COMMERCIAL LICENSING

To obtain a commercial license covering files under this SPX identifier:

**Luis M. Minier**
📧 luisminier79@gmail.com
🔗 https://github.com/LMMinier/quantoniumos/issues

**Effective Date:** March 24, 2026
**Copyright:** © 2024–2026 Luis M. Minier. All rights reserved.
