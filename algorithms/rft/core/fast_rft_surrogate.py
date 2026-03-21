# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# This file is listed in CLAIMS_PRACTICING_FILES.txt and is licensed
# under LICENSE-CLAIMS-NC.md (research/education only). Commercial
# rights require a separate patent license from the author.
"""
Fast RFT Surrogate (oversampled FFT snapping)
=============================================

This module provides a practical *surrogate* operator that approximates the
canonical RFT coefficient map using an oversampled FFT and "snapping" each
irrational φ-grid frequency f_k = frac((k+1)φ) to the nearest oversampled DFT bin.

This is distinct from:
- CanonicalTrueRFT: exact Gram-normalized φ-grid basis (O(N^3) build).
- FastRFT (D3): a unitary FFT-factorized operator Ψ = D_φ · C_σ · F.

The surrogate trades exactness/unitarity for improved coefficient-space fidelity
to the canonical transform, at O(rN log(rN)) with oversampling factor r.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .resonant_fourier_transform import PHI


@dataclass(frozen=True)
class FastRFTSurrogateParams:
    oversample: int = 8
    snap: str = "nearest"  # "nearest" | "lanczos2"
    taps: int = 4  # used for interpolated snaps (currently 4 only)


class FastRFTSurrogate:
    """Oversampled-FFT surrogate for canonical φ-grid coefficients."""

    def __init__(self, n: int, *, oversample: int = 8, snap: str = "nearest"):
        n = int(n)
        oversample = int(oversample)
        if n <= 0:
            raise ValueError("n must be positive")
        if oversample < 1:
            raise ValueError("oversample must be >= 1")
        if snap not in ("nearest", "lanczos2"):
            raise ValueError(f"Unsupported snap mode: {snap}")

        self.n = n
        self.params = FastRFTSurrogateParams(oversample=oversample, snap=snap)
        self.m = self.n * self.params.oversample

        k = np.arange(self.n, dtype=np.float64)
        freqs = np.mod((k + 1.0) * PHI, 1.0)  # f_k in [0,1)
        self._bin_pos = freqs * float(self.m)
        bins = np.rint(self._bin_pos).astype(np.int64)
        self._bins = np.mod(bins, self.m)

    @staticmethod
    def _sinc(x: np.ndarray) -> np.ndarray:
        """Normalized sinc: sin(pi x)/(pi x), with sinc(0)=1."""
        pix = np.pi * x
        out = np.ones_like(x, dtype=np.float64)
        nz = x != 0
        out[nz] = np.sin(pix[nz]) / pix[nz]
        return out

    @classmethod
    def _lanczos(cls, x: np.ndarray, a: float) -> np.ndarray:
        """Lanczos kernel: sinc(x) * sinc(x/a) for |x| < a, else 0."""
        ax = np.abs(x)
        w = np.zeros_like(x, dtype=np.float64)
        inside = ax < a
        if np.any(inside):
            xi = x[inside]
            w[inside] = cls._sinc(xi) * cls._sinc(xi / a)
        return w

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Approximate canonical coefficients for x (length N) via oversampled FFT."""
        x = np.asarray(x, dtype=np.complex128)
        if x.shape[0] != self.n:
            raise ValueError(f"Input size {x.shape[0]} != surrogate size {self.n}")

        # Energy-preserving embedding N -> M by zero-padding with √(M/N) scaling.
        xpad = np.zeros(self.m, dtype=np.complex128)
        xpad[: self.n] = x * np.sqrt(float(self.m) / float(self.n))

        X = np.fft.fft(xpad, norm="ortho")

        if self.params.snap == "nearest":
            return X[self._bins]

        # Windowed-sinc interpolation ("snap" with 4 nearest neighbors).
        # For Lanczos with a=2, there are 2a=4 contributing taps.
        pos = self._bin_pos
        base = np.floor(pos).astype(np.int64)
        frac = (pos - base).astype(np.float64)  # in [0,1)

        # Four nearest neighbors around base+frac: offsets [-1, 0, 1, 2].
        offsets = np.array([-1, 0, 1, 2], dtype=np.int64)
        idx = (base.reshape(-1, 1) + offsets.reshape(1, -1)) % self.m

        # Distances from sample position (base+frac) to each tap index.
        # Tap positions are base+offset, so distance = offset - frac.
        dist = offsets.reshape(1, -1).astype(np.float64) - frac.reshape(-1, 1)

        w = self._lanczos(dist, a=2.0)
        wsum = np.sum(w, axis=1, keepdims=True)
        # Normalize to avoid gain drift due to truncation.
        w = np.where(wsum != 0.0, w / wsum, w)

        return (X[idx] * w).sum(axis=1)


# Backward-compatible / demo-friendly alias.
OversampledSurrogate = FastRFTSurrogate
