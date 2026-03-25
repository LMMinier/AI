# =============================================================================
# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (c) 2024-2026 Luis M. Minier. All rights reserved.
#
# Patent Pending: USPTO Application 19/169,399
# "Hybrid Computational Framework for Quantum and Resonance Simulation"
#
# CANONICAL RFT DEFINITION:
#   Φ_{n,k} = (1/√N) exp(j 2π frac((k+1)·φ) · n)
#   Φ̃ = Φ (ΦᴴΦ)^{-1/2}   (Gram / Löwdin normalization)
#   Forward:  X = Φ̃ᴴ x     Inverse:  x = Φ̃ X
#
# PERMITTED: View for peer review and academic verification only.
# NOT PERMITTED: Copy, modify, redistribute, or use commercially.
# Commercial licensing: luisminier79@gmail.com
# =============================================================================

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import hashlib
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


def rft_basis_matrix(
    N: int,
    M: Optional[int] = None,
    use_gram_normalization: bool = True,
) -> NDArray[np.complex128]:
    if M is None:
        M = N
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


# ---------------------------------------------------------------------------
# Frame-based transforms
# ---------------------------------------------------------------------------

def rft_forward_frame(
    x: NDArray[np.complex128],
    Phi_tilde: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    return (Phi_tilde.conj().T @ x).astype(np.complex128)


def rft_inverse_frame(
    X: NDArray[np.complex128],
    Phi_tilde: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    return (Phi_tilde @ X).astype(np.complex128)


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


# ---------------------------------------------------------------------------
# Square (N×N) aliases  — required by rft_vertex_codec and others
# ---------------------------------------------------------------------------

def rft_forward_square(x: NDArray) -> NDArray[np.complex128]:
    """Forward RFT, M=N (square)."""
    return rft_forward(x)


def rft_inverse_square(X: NDArray) -> NDArray[np.complex128]:
    """Inverse RFT, N_out=M (square)."""
    return rft_inverse(X)


# ---------------------------------------------------------------------------
# Canonical aliases  — required by test_rft_vs_fft, test_definitive_canonical_rft,
#                       test_rft_correctness, test_assembly_vs_python_comprehensive,
#                       RFTMW.py, test_lct_nonequiv
# ---------------------------------------------------------------------------

def rft_matrix_canonical(N: int) -> NDArray[np.complex128]:
    """Return the N×N Gram-normalised canonical RFT basis matrix."""
    return rft_basis_matrix(N, N, use_gram_normalization=True)


def rft_phase_vectors_canonical(N: int) -> NDArray[np.complex128]:
    """Return the raw (non-normalised) φ-phase vectors, shape (N, N).

    Column k: exp(2πi·frac((k+1)·φ)·n) / sqrt(N), n=0..N-1.
    These are the columns of Φ before Gram normalisation.
    """
    return rft_basis_matrix(N, N, use_gram_normalization=False)


def rft_unitary_error_canonical(N: int) -> float:
    """Return ||U^H U - I||_F for the canonical RFT unitary."""
    U = rft_matrix_canonical(N)
    return float(np.linalg.norm(U.conj().T @ U - np.eye(N), ord='fro'))


# Convenience aliases
rft = rft_forward
irft = rft_inverse


# ---------------------------------------------------------------------------
# ResonantFourierTransform class
# ---------------------------------------------------------------------------

class ResonantFourierTransform:
    def __init__(self, N: int, M: Optional[int] = None, gram: bool = True):
        self.N = N
        self.M = M if M is not None else N
        self.gram = gram
        self._Phi: Optional[NDArray[np.complex128]] = None

    @property
    def basis(self) -> NDArray[np.complex128]:
        if self._Phi is None:
            self._Phi = rft_basis_matrix(self.N, self.M, self.gram)
        return self._Phi

    def forward(self, x: NDArray) -> NDArray[np.complex128]:
        return rft_forward_frame(np.asarray(x, dtype=np.complex128), self.basis)

    def inverse(self, X: NDArray) -> NDArray[np.complex128]:
        return rft_inverse_frame(np.asarray(X, dtype=np.complex128), self.basis)

    def __repr__(self) -> str:
        return f"ResonantFourierTransform(N={self.N}, M={self.M}, gram={self.gram})"


# ---------------------------------------------------------------------------
# BinaryRFT
# ---------------------------------------------------------------------------

class BinaryRFT:
    def __init__(self, N: int):
        self.N = N
        self._rft = ResonantFourierTransform(N)

    def encode(self, x: NDArray) -> NDArray[np.int8]:
        X = self._rft.forward(np.asarray(x, dtype=np.complex128))
        return np.sign(X.real).astype(np.int8)

    def decode(self, b: NDArray[np.int8]) -> NDArray[np.complex128]:
        return self._rft.inverse(b.astype(np.complex128))

    def and_gate(self, b1: NDArray[np.int8], b2: NDArray[np.int8]) -> NDArray[np.int8]:
        return np.sign(b1.astype(np.float32) * b2.astype(np.float32)).astype(np.int8)

    def or_gate(self, b1: NDArray[np.int8], b2: NDArray[np.int8]) -> NDArray[np.int8]:
        return np.sign(b1.astype(np.float32) + b2.astype(np.float32)).astype(np.int8)

    def xor_gate(self, b1: NDArray[np.int8], b2: NDArray[np.int8]) -> NDArray[np.int8]:
        return (b1.astype(np.int8) * b2.astype(np.int8)).astype(np.int8)


# ---------------------------------------------------------------------------
# RFTSISHash
# ---------------------------------------------------------------------------

class RFTSISHash:
    def __init__(self, N: int = 64, bits: int = 256):
        self.N = N
        self.bits = bits
        self._rft = ResonantFourierTransform(N)

    def hash(self, data: bytes) -> bytes:
        arr = np.frombuffer(
            data.ljust(self.N * 8, b'\x00')[:self.N * 8], dtype=np.float64
        ).copy()
        X = self._rft.forward(arr.astype(np.complex128))
        bits_arr = (X.real > 0).astype(np.uint8)
        packed = np.packbits(bits_arr).tobytes()
        h = hashlib.sha3_256(packed) if self.bits == 256 else hashlib.sha3_512(packed)
        return h.digest()

    def verify(self, data: bytes, digest: bytes) -> bool:
        return self.hash(data) == digest


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    'PHI', 'PHI_INV',
    'rft_frequency', 'rft_phase', 'rft_basis_function', 'rft_basis_matrix',
    'rft_forward', 'rft_inverse',
    'rft_forward_square', 'rft_inverse_square',
    'rft_matrix_canonical', 'rft_phase_vectors_canonical', 'rft_unitary_error_canonical',
    'rft', 'irft',
    'rft_forward_frame', 'rft_inverse_frame',
    'ResonantFourierTransform', 'BinaryRFT', 'RFTSISHash',
]
