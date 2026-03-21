# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# This file is listed in CLAIMS_PRACTICING_FILES.txt and is licensed
# under LICENSE-CLAIMS-NC.md (research/education only). Commercial
# rights require a separate patent license from the author.
"""
Fast RFT (D3) — FFT-factorized unitary variant
==============================================

Implements the factorized "fast" operator family referenced by theorems as:

    Ψ = D_φ · C_σ · F

where:
- F is the unitary N-point FFT (numpy `norm="ortho"`)
- D_φ is a unit-modulus diagonal ("golden phase") depending on frac(k/φ)
- C_σ is a unit-modulus diagonal quadratic chirp

This is an O(N log N) unitary transform. It is *not* the canonical (Gram-normalized)
φ-grid basis U; it is the factorized fast surrogate Ψ.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .resonant_fourier_transform import PHI


def _frac(values: np.ndarray) -> np.ndarray:
    return values - np.floor(values)


def _phi_phase(
    k: np.ndarray,
    n: int,
    *,
    beta: float,
    kind: str,
    mix: float,
) -> np.ndarray:
    if kind not in ("standard", "logphi", "mixed"):
        raise ValueError(f"Unsupported phi-phase kind: {kind}")

    frac_k = _frac(k / PHI)
    theta_std = 2.0 * np.pi * beta * frac_k
    if kind == "standard":
        return np.exp(1j * theta_std)

    logk = np.log1p(k) / np.log1p(float(n))
    theta_log = 2.0 * np.pi * beta * logk
    if kind == "logphi":
        return np.exp(1j * theta_log)

    mix_clamped = float(np.clip(mix, 0.0, 1.0))
    theta_mix = (1.0 - mix_clamped) * theta_std + mix_clamped * theta_log
    return np.exp(1j * theta_mix)


@dataclass(frozen=True)
class FastRFTParams:
    beta: float = 0.83
    sigma: float = 1.25
    kind: str = "standard"
    mix: float = 0.25


class FastRFT:
    """FFT-factorized unitary fast RFT operator Ψ = D_φ · C_σ · F."""

    def __init__(self, n: int, *, beta: float = 0.83, sigma: float = 1.25,
                 kind: str = "standard", mix: float = 0.25):
        self.n = int(n)
        self.params = FastRFTParams(beta=float(beta), sigma=float(sigma), kind=str(kind), mix=float(mix))

        k = np.arange(self.n, dtype=np.float64)
        self._phase_golden = _phi_phase(
            k,
            self.n,
            beta=self.params.beta,
            kind=self.params.kind,
            mix=self.params.mix,
        ).astype(np.complex128, copy=False)
        self._phase_quadratic = np.exp(
            1j * np.pi * self.params.sigma * (k * k) / float(self.n)
        ).astype(np.complex128, copy=False)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.complex128)
        if x.shape[0] != self.n:
            raise ValueError(f"Input size {x.shape[0]} != FastRFT size {self.n}")
        X = np.fft.fft(x, norm="ortho")
        return self._phase_golden * (self._phase_quadratic * X)

    def inverse(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.complex128)
        if y.shape[0] != self.n:
            raise ValueError(f"Input size {y.shape[0]} != FastRFT size {self.n}")
        return np.fft.ifft(
            np.conj(self._phase_quadratic) * np.conj(self._phase_golden) * y,
            norm="ortho",
        )

