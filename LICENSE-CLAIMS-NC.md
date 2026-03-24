# PATENT-PRACTICING FILES LICENSE (LICENSE-CLAIMS-NC)

**Version 2.1 — March 2026**

This license applies ONLY to the files explicitly listed in
`docs/project/CLAIMS_PRACTICING_FILES.txt`. These files implement algorithms
claimed in **U.S. Patent Application 19/169,399** ("Hybrid Computational
Framework for Quantum and Resonance Simulation").

> **Key Claimed Algorithm**: Hybrid FFT/RFT Transform
> Formula: Y = E ⊙ FFT(x) / √N where E[k] = e^{i·2π·frac((k+1)φ)}
> See: `docs/HYBRID_FFT_RFT_ALGORITHM.md`

---

## PREAMBLE

This dual-license structure is designed to:
1. **Protect IP:** Ensure commercial exploitation requires explicit authorization
   from the independent inventor.
2. **Enable Research:** Allow unrestricted academic verification and reproducibility.
3. **Support Open Science:** Maintain transparency for peer review and validation.

---

## 1. DEFINITIONS

- **"Covered Files"**: Files listed in `docs/project/CLAIMS_PRACTICING_FILES.txt`
- **"SPX Files"**: Files bearing `SPDX-License-Identifier: LicenseRef-SPX-Proprietary`
  (governed exclusively by `LICENSE-SPX-PROPRIETARY.md`, NOT by this document)
- **"Research Sandbox Files"**: Files in `tests/`, `examples/`, `benchmarks/`
  bearing `SPDX-License-Identifier: AGPL-3.0-or-later`
- **"Patent Claims"**: Methods described in USPTO Application 19/169,399
- **"Non-Commercial Use"**: Use that does not generate revenue, competitive
  advantage, or commercial products
- **"Research Use"**: Scientific inquiry, validation, benchmarking, and peer review
- **"Commercial Use"**: Any use intended for profit, competitive advantage, or
  integration into commercial products/services
- **"Derivative Work"**: Any work based upon or incorporating the Covered Files

---

## 2. GRANT OF LICENSE (Non-Commercial Research — AGPL Scope)

### 2.1 AGPL Scope — Strictly Limited to Research Sandbox Files

The AGPL-3.0-or-later license in this repository applies **ONLY** to the
following file categories:

- `tests/test_*.py` — Verification harnesses that run proofs
- `examples/*.py` — Demonstration scripts that reproduce published results
- `benchmarks/*.py` — Performance benchmarking scripts

**The AGPL grant explicitly does NOT cover, transfer, or dilute rights to:**

- The RFT mathematical formulation (Y = E ⊙ FFT(x)/√N)
- The Gram-normalized basis construction (Φ̃ = Φ(ΦᴴΦ)^{-1/2})
- Theorems 1–9 and all associated proofs and derivations
- The RFTMW spectral-entropy routing architecture
- The Kernel ROM definition and φ-grid sampling scheme
- The Hybrid FFT/RFT algorithm or any variant thereof
- Any file bearing the `LicenseRef-SPX-Proprietary` SPDX identifier
- Any file listed in `docs/project/CLAIMS_PRACTICING_FILES.txt`

Running an AGPL-licensed Research Sandbox File does not grant any rights
to the underlying SPX-licensed algorithms it invokes or validates.

### 2.2 Permitted Non-Commercial Uses (Research Sandbox Files Only)

| Use Case | Permitted | Notes |
|----------|-----------|-------|
| **Academic Research** | ✅ YES | Validate claims, reproduce benchmarks, publish findings |
| **Peer Review** | ✅ YES | Verify correctness for journal/conference review |
| **Education** | ✅ YES | Teaching, coursework, student projects |
| **Personal Learning** | ✅ YES | Non-profit hobbyist experimentation |
| **Open-Source Contribution** | ✅ YES | Bug fixes, documentation, tests (upstream only) |
| **Benchmarking** | ✅ YES | Compare performance for research papers |
| **Security Audits** | ✅ YES | Identify vulnerabilities (responsible disclosure) |

### 2.3 Rights Granted for Research (Research Sandbox Files Only)

For Research Sandbox Files only, you may:
- **Copy** for research purposes
- **Modify** to test hypotheses or validate claims
- **Run** to reproduce experimental results
- **Publish** findings, benchmarks, and analyses
- **Share** unmodified files with attribution for collaborative research
- **Create** derivative works for non-commercial research only

These rights do NOT extend to SPX Files or Covered Files.

---

## 3. RESTRICTIONS (Commercial Use Prohibited Without License)

### 3.1 Prohibited Commercial Uses

You may **NOT**, without a separate commercial license:

| Prohibited Use | Description |
|----------------|-------------|
| **Product Integration** | Incorporate algorithms into paid software/hardware |
| **Service Provision** | Use algorithms to process data for paying customers |
| **Competitive Analysis** | Use to build competing commercial products |
| **Resale/Sublicensing** | Sell, license, or sublicense the Covered Files |
| **Patent Circumvention** | Create "clean room" implementations of claimed methods |
| **Hardware Manufacturing** | Fabricate ASICs/FPGAs implementing claimed methods |
| **Cloud Services** | Offer RFT transforms as a service (SaaS/PaaS) |

### 3.2 Patent Rights Reserved

**NO PATENT LICENSE IS GRANTED** for commercial purposes. The algorithms in
Covered Files are subject to:
- **USPTO Application 19/169,399** (pending)
- Any continuation, divisional, or foreign counterpart applications

Commercial practice of the claimed methods **requires a separate written
patent license** from Luis M. Minier.

### 3.3 Trademark Restrictions

The names "QuantoniumOS," "RFTPU," "Φ-RFT," "RFTMW," and associated logos
are trademarks of Luis M. Minier and are **NOT licensed** under this agreement.

### 3.4 RFTMW Memory Middleware (Claims 1, 4)

The following files implement the novel **Spectral-Entropy-Routed Memory
Middleware** (RFTMW) for LLM weight and KV-cache compression.
These files are governed by `LICENSE-SPX-PROPRIETARY.md`:

| File | IP Component | Claim |
|------|-------------|-------|
| `quantonium_os_src/engine/rftmw_memory.py` | Spectral-entropy router, φ-grid RFT compression, group-wise INT8 integration, KV-cache middleware | Claims 1, 4 |
| `quantonium_os_src/engine/rftmw_inference.py` | Compressed inference engine with on-demand decompression, cryptographic provenance chain | Claims 1, 4 |

**Open for research** (AGPL-3.0-or-later, NOT patent-practicing):

| File | Purpose |
|------|---------|
| `tests/test_rftmw_memory.py` | Unit tests — validates claims, reproducibility |
| `examples/rftmw_llm_demo.py` | Demo — reproduces published results |
| `benchmarks/rft_compression_sweet_spot.py` | Honest benchmark — evaluates RFT vs DCT |

---

## 4. ATTRIBUTION REQUIREMENTS

All permitted uses must include:

### 4.1 Source Code Attribution
```
This software includes code from QuantoniumOS (https://github.com/LMMinier/quantoniumos)
Licensed under LICENSE-CLAIMS-NC.md (Research Use Only)
Patent Pending: USPTO 19/169,399
Copyright (c) 2024-2026 Luis M. Minier
```

### 4.2 Academic Citation
If you publish research using this software, cite:
```bibtex
@software{quantoniumos,
  author = {Minier, Luis M.},
  title = {QuantoniumOS: Quantum-Inspired Research Platform},
  year = {2025},
  doi = {10.5281/zenodo.17712905},
  note = {Patent Pending: USPTO 19/169,399}
}
```

---

## 5. VERIFICATION AND REPRODUCIBILITY RIGHTS

### 5.1 Special Grant for Scientific Verification

To support open science, this license **explicitly permits**:

1. **Claim Verification**: Running tests to verify mathematical claims (Theorems 1–9)
2. **Benchmark Reproduction**: Reproducing published performance benchmarks
3. **Security Analysis**: Testing cryptographic properties for academic publication
4. **Negative Results**: Publishing findings that contradict claimed properties
5. **Comparison Studies**: Fair comparison with competing transforms/codecs

### 5.2 No Restriction on Criticism

This license does **NOT** restrict your ability to:
- Publish negative or critical findings about the software
- Compare unfavorably to other implementations
- Report bugs, vulnerabilities, or limitations
- Challenge patent validity through proper legal channels

---

## 6. DERIVATIVE WORKS

### 6.1 Non-Commercial Derivatives (Research Sandbox Files Only)

For Research Sandbox Files only, you may create derivative works provided:
- Derivative works inherit this license (LICENSE-CLAIMS-NC)
- Attribution requirements (Section 4) apply
- Commercial use of derivatives remains prohibited
- Derivative works do not implement or expose SPX-protected algorithms

### 6.2 Upstream Contributions

Contributions to the original QuantoniumOS repository:
- Must be submitted under the Contributor License Agreement (CLA)
- Grant Luis M. Minier rights to include in commercial versions
- Do not grant you commercial rights to the overall work

---

## 7. TERMINATION

### 7.1 Automatic Termination

Your rights under this license terminate automatically if you:
- Use Covered Files commercially without a license
- Use SPX Files beyond view/run-for-verification rights
- Fail to comply with attribution requirements
- Initiate patent litigation related to USPTO 19/169,399
- Violate any other term of this license

### 7.2 Cure Period

For minor violations (e.g., missing attribution), you have **30 days** to cure
after written notice before termination is final.

---

## 8. WARRANTY DISCLAIMER

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY.

---

## 9. COMMERCIAL LICENSING

### 9.1 How to Obtain a Commercial License

For commercial use of patent-practicing code, contact:

**Luis M. Minier**
📧 Email: luisminier79@gmail.com
🔗 GitHub: https://github.com/LMMinier/quantoniumos/issues

### 9.2 Commercial License Tiers

| Tier | Use Case | Contact for Pricing |
|------|----------|---------------------|
| **Startup** | < $1M ARR, < 10 employees | luisminier79@gmail.com |
| **Enterprise** | > $1M ARR | luisminier79@gmail.com |
| **Academic Commercial** | University spin-offs | luisminier79@gmail.com |
| **Hardware** | ASIC/FPGA manufacturing | luisminier79@gmail.com |

---

## 10. GOVERNING LAW

This license is governed by the laws of the **United States** and the
**State of New York**. Any disputes shall be resolved in the federal or
state courts of **New York County, New York**.

---

**Effective Date:** March 24, 2026
**Version:** 2.1 (supersedes v2.0 of February 2026)
**Copyright:** © 2024–2026 Luis M. Minier. All rights reserved.
