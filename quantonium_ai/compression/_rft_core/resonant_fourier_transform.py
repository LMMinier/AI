# =============================================================================
# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (c) 2024-2026 Luis M. Minier. All rights reserved.
#
# Patent Pending: USPTO Application 19/169,399
# "Hybrid Computational Framework for Quantum and Resonance Simulation"
#
# CANONICAL RFT DEFINITION:
#   Phi[n,k] = (1/sqrt(N)) exp(j 2pi frac((k+1)*phi) * n)
#   Phi_tilde = Phi (Phi^H Phi)^{-1/2}   (Gram / Loewdin normalization)
#   Forward:  X = Phi_tilde^H x     Inverse:  x = Phi_tilde X
#
# UNITARITY NOTE (for independent reproducers):
#   Machine-precision unitarity (||Phi_tilde^H Phi_tilde - I||_F < 1e-12) is
#   achieved by computing G^{-1/2} via the SPECTRAL (eigh) form.
#   See docs/reproducibility.md for details.
#
# Migrated from algorithms/rft/core/resonant_fourier_transform.py
# No logic changes. This copy serves quantonium_ai.compression only.
# The master source lives in algorithms/rft/core/ (quantoniumos master repo).
# =============================================================================

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import hashlib
from functools import lru_cache
from typing import Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PHI: float = (1.0 + np.sqrt(5.0)) / 2.0
PHI_INV: float = 1.0 / PHI


# ---------------------------------------------------------------------------
# Basis construction
# ---------------------------------------------------------------------------

def rft_frequency(k: int) -> float:
    return float(np.modf((k + 1) * PHI)[0])


def rft_phase(k: int, n: int, N: int) -> complex:
    return complex(np.exp(2j * np.pi * rft_frequency(k) * n))


def rft_basis_function(k: int, N: int) -> NDArray[np.complex128]:
    n = np.arange(N, dtype=np.float64)
    return (np.exp(2j * np.pi * rft_frequency(k) * n) / np.sqrt(N)).astype(np.complex128)


@lru_cache(maxsize=128)
def _rft_basis_matrix_cached(
    N: int,
    M: int,
    use_gram_normalization: bool,
) -> NDArray[np.complex128]:
    """Build and cache the N x M RFT basis matrix."""
    n = np.arange(N, dtype=np.float64)
    freqs = np.array([rft_frequency(k) for k in range(M)], dtype=np.float64)
    Phi = np.exp(2j * np.pi * np.outer(n, freqs)) / np.sqrt(N)
    Phi = Phi.astype(np.complex128)
    if not use_gram_normalization:
        return Phi
    G = Phi.conj().T @ Phi
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals, 0.0)
    G_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals + 1e-300)) @ eigvecs.conj().T
    return (Phi @ G_inv_sqrt).astype(np.complex128)


def rft_basis_matrix(
    N: int,
    M: Optional[int] = None,
    use_gram_normalization: bool = True,
) -> NDArray[np.complex128]:
    if M is None:
        M = N
    return _rft_basis_matrix_cached(N, M, use_gram_normalization)


def rft_forward_frame(
    x: NDArray[np.complex128],
    Phi_tilde: NDArray[np.complex128],
    dual_frame: bool = False,
) -> NDArray[np.complex128]:
    x = np.asarray(x, dtype=np.complex128)
    Phi = np.asarray(Phi_tilde, dtype=np.complex128)
    if not dual_frame:
        return (Phi.conj().T @ x).astype(np.complex128)
    G = Phi.conj().T @ Phi
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals, 1e-300)
    G_inv = (eigvecs * (1.0 / eigvals)[np.newaxis, :]) @ eigvecs.conj().T
    return (G_inv @ (Phi.conj().T @ x)).astype(np.complex128)


def rft_inverse_frame(
    X: NDArray[np.complex128],
    Phi_tilde: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    return (np.asarray(Phi_tilde, dtype=np.complex128) @ np.asarray(X, dtype=np.complex128)).astype(np.complex128)


def rft_forward(x: NDArray, N: Optional[int] = None) -> NDArray[np.complex128]:
    x = np.asarray(x, dtype=np.complex128)
    M = len(x) if N is None else N
    Phi = rft_basis_matrix(len(x), M, use_gram_normalization=True)
    return rft_forward_frame(x, Phi)


def rft_inverse(X: NDArray, N: Optional[int] = None) -> NDArray[np.complex128]:
    X = np.asarray(X, dtype=np.complex128)
    n_out = len(X) if N is None else N
    Phi = rft_basis_matrix(n_out, len(X), use_gram_normalization=True)
    return rft_inverse_frame(X, Phi)


rft = rft_forward
irft = rft_inverse


class ResonantFourierTransform:
    def __init__(self, N: int, M: Optional[int] = None, gram: bool = True):
        self.N = N
        self.M = M if M is not None else N
        self.gram = gram

    @property
    def basis(self) -> NDArray[np.complex128]:
        return rft_basis_matrix(self.N, self.M, self.gram)

    def forward(self, x: NDArray) -> NDArray[np.complex128]:
        return rft_forward_frame(np.asarray(x, dtype=np.complex128), self.basis)

    def inverse(self, X: NDArray) -> NDArray[np.complex128]:
        return rft_inverse_frame(np.asarray(X, dtype=np.complex128), self.basis)


__all__ = [
    'PHI', 'PHI_INV',
    'rft_frequency', 'rft_basis_function', 'rft_basis_matrix',
    'rft_forward', 'rft_inverse', 'rft_forward_frame', 'rft_inverse_frame',
    'ResonantFourierTransform', 'rft', 'irft',
]
