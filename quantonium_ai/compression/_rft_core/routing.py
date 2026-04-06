# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (C) 2025-2026 Luis M. Minier / quantoniumos
# USPTO Application 19/169,399
#
# Minimal routing stub for quantonium_ai.compression.
# Extracted from algorithms/rft/routing (master quantoniumos repo).
# Only the symbols needed by rftmw_memory.py are present here.
# The full routing implementation stays in algorithms/rft/routing.

"""Transform-type classification for KV-cache routing."""

from __future__ import annotations

from enum import Enum, auto
from typing import Tuple

import numpy as np


class TransformType(Enum):
    RFT_GOLDEN = auto()      # Strong phi-structure — canonical RFT wins
    RFT_HARMONIC = auto()    # Harmonic phi-aligned — RFT preferred
    RFT_FIBONACCI = auto()   # Fibonacci-spaced structure — RFT preferred
    FFT_PERIODIC = auto()    # Purely periodic — standard FFT
    DCT_SMOOTH = auto()      # Smooth / bandlimited — DCT
    FALLBACK = auto()        # No detectable structure — INT8 fallback


PHI: float = (1.0 + np.sqrt(5.0)) / 2.0

_PHI_FREQS_CACHE: dict[int, np.ndarray] = {}


def _phi_freq_vector(N: int) -> np.ndarray:
    if N not in _PHI_FREQS_CACHE:
        k = np.arange(N, dtype=np.float64)
        _PHI_FREQS_CACHE[N] = np.mod((k + 1.0) * PHI, 1.0)
    return _PHI_FREQS_CACHE[N]


def classify_signal(
    signal: np.ndarray,
    *,
    phi_corr_threshold: float = 0.55,
    entropy_threshold: float = 0.40,
) -> Tuple[TransformType, float]:
    """Classify a 1-D signal and return (TransformType, confidence).

    Uses two fast heuristics:
    1. Normalized spectral entropy (low = structured)
    2. Phi-grid correlation strength

    Returns (TransformType, confidence in [0, 1]).
    """
    sig = np.asarray(signal, dtype=np.float64).reshape(-1)
    N = len(sig)
    if N < 8:
        return TransformType.FALLBACK, 0.0

    # 1. Spectral entropy
    amax = np.abs(sig).max()
    if amax < 1e-30:
        return TransformType.FALLBACK, 0.0
    normed = sig / amax
    fft = np.fft.rfft(normed)
    power = np.abs(fft) ** 2
    total = power.sum()
    if total < 1e-30:
        return TransformType.FALLBACK, 0.0
    p = power / total
    p = p[p > 0]
    H = float(-np.sum(p * np.log2(p)))
    Hmax = float(np.log2(len(fft)))
    entropy = H / Hmax if Hmax > 0 else 1.0

    if entropy > entropy_threshold * 2:
        return TransformType.FALLBACK, 1.0 - entropy

    # 2. Phi-grid correlation
    freqs = _phi_freq_vector(min(N, 256))
    n = np.arange(N, dtype=np.float64)
    # Project onto first 8 phi carriers and measure power
    phi_power = 0.0
    for f in freqs[:8]:
        carrier = np.exp(2j * np.pi * f * n / N)
        phi_power += abs(float(np.dot(carrier.conj(), normed))) ** 2
    phi_power /= N  # normalize

    confidence = float(np.clip(phi_power / (phi_corr_threshold + 1e-9), 0.0, 1.0))

    if entropy < entropy_threshold and phi_power > phi_corr_threshold:
        return TransformType.RFT_GOLDEN, confidence
    if entropy < entropy_threshold:
        return TransformType.RFT_HARMONIC, confidence
    if phi_power > phi_corr_threshold:
        return TransformType.RFT_FIBONACCI, confidence

    # Distinguish FFT vs DCT by symmetry check
    # Even-symmetric signals prefer DCT
    sym_err = float(np.linalg.norm(normed - normed[::-1])) / (np.linalg.norm(normed) + 1e-15)
    if sym_err < 0.10:
        return TransformType.DCT_SMOOTH, 0.5
    return TransformType.FFT_PERIODIC, 0.5
