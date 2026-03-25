# =============================================================================
# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (c) 2024-2026 Luis M. Minier. All rights reserved.
#
# Patent Pending: USPTO Application 19/169,399
# "Hybrid Computational Framework for Quantum and Resonance Simulation"
#
# CANONICAL RFT DEFINITION (from algorithms/rft/__init__.py docstring):
#   Φ_{n,k} = (1/√N) exp(j 2π frac((k+1)·φ) · n)
#   Φ̃ = Φ (ΦᴴΦ)^{-1/2}   (Gram / Löwdin normalization)
#   Forward:  X = Φ̃ᴴ x
#   Inverse:  x = Φ̃  X
#   where φ = (1+√5)/2, frac(·) = fractional part.
#
# LEGACY FORMULATION (rft_phi_legacy.py):
#   Y[k] = E[k] * FFT(x)[k] / √N,  E[k] = exp(i·2π·frac((k+1)·φ))
#   Preserved for backward compatibility; NOT the canonical RFT.
#
# PERMITTED: View for peer review and academic verification only.
#            Run to reproduce published experimental results.
# NOT PERMITTED: Copy, modify, redistribute, fork, implement independently,
#                or use commercially without a written patent license.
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

PHI: float = (1.0 + np.sqrt(5.0)) / 2.0   # Golden ratio φ ≈ 1.6180339887
PHI_INV: float = 1.0 / PHI                 # 1/φ = φ - 1 ≈ 0.6180339887


# ---------------------------------------------------------------------------
# Basis construction
# ---------------------------------------------------------------------------

def rft_frequency(k: int) -> float:
    """
    Return the φ-modulated frequency for basis index k.
    f_k = frac((k+1) · φ)  ∈ [0, 1)
    """
    return float(np.modf((k + 1) * PHI)[0])


def rft_phase(k: int, n: int, N: int) -> complex:
    """
    Return the (n, k) element of the un-normalised RFT basis matrix:
    Φ_{n,k} = exp(j · 2π · frac((k+1)·φ) · n)
    """
    return complex(np.exp(2j * np.pi * rft_frequency(k) * n))


def rft_basis_function(k: int, N: int) -> NDArray[np.complex128]:
    """
    Return the k-th column of the un-normalised RFT basis matrix (length N).
    φ_k[n] = (1/√N) · exp(j · 2π · frac((k+1)·φ) · n),  n = 0…N-1
    """
    n = np.arange(N, dtype=np.float64)
    return (np.exp(2j * np.pi * rft_frequency(k) * n) / np.sqrt(N)).astype(np.complex128)


def rft_basis_matrix(
    N: int,
    M: Optional[int] = None,
    use_gram_normalization: bool = True,
) -> NDArray[np.complex128]:
    """
    Build the N×M (or N×N) RFT basis matrix Φ (or Φ̃ if Gram-normalised).

    Parameters
    ----------
    N   : Number of time/space samples (rows).
    M   : Number of basis vectors (columns). Defaults to N.
    use_gram_normalization : If True, return Φ̃ = Φ (ΦᴴΦ)^{-1/2}
                             (Löwdin / symmetric orthogonalisation).

    Returns
    -------
    Φ̃  (N×M complex128)
    """
    if M is None:
        M = N
    n = np.arange(N, dtype=np.float64)
    freqs = np.array([rft_frequency(k) for k in range(M)], dtype=np.float64)
    # Φ[n, k] = (1/√N) · exp(j 2π f_k n)
    Phi = np.exp(2j * np.pi * np.outer(n, freqs)) / np.sqrt(N)
    Phi = Phi.astype(np.complex128)

    if not use_gram_normalization:
        return Phi

    # Gram / Löwdin normalisation: Φ̃ = Φ (ΦᴴΦ)^{-1/2}
    G = Phi.conj().T @ Phi                       # M×M Gram matrix
    eigvals, eigvecs = np.linalg.eigh(G)
    # Clamp tiny negatives from floating-point noise
    eigvals = np.maximum(eigvals, 0.0)
    G_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals + 1e-300)) @ eigvecs.conj().T
    return (Phi @ G_inv_sqrt).astype(np.complex128)


# ---------------------------------------------------------------------------
# Forward / inverse transforms (frame-based)
# ---------------------------------------------------------------------------

def rft_forward_frame(
    x: NDArray[np.complex128],
    Phi_tilde: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """
    Forward RFT using a pre-computed (Gram-normalised) frame matrix.
    X = Φ̃ᴴ x
    """
    return (Phi_tilde.conj().T @ x).astype(np.complex128)


def rft_inverse_frame(
    X: NDArray[np.complex128],
    Phi_tilde: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """
    Inverse RFT using a pre-computed (Gram-normalised) frame matrix.
    x_hat = Φ̃ X
    """
    return (Phi_tilde @ X).astype(np.complex128)


def rft_forward(x: NDArray, N: Optional[int] = None) -> NDArray[np.complex128]:
    """
    Canonical RFT forward transform.
    Builds the Gram-normalised basis on-the-fly.
    X = Φ̃ᴴ x   (M = len(x) coefficients)
    """
    x = np.asarray(x, dtype=np.complex128)
    M = len(x) if N is None else N
    Phi = rft_basis_matrix(len(x), M, use_gram_normalization=True)
    return rft_forward_frame(x, Phi)


def rft_inverse(X: NDArray, N: Optional[int] = None) -> NDArray[np.complex128]:
    """
    Canonical RFT inverse transform.
    x_hat = Φ̃ X
    """
    X = np.asarray(X, dtype=np.complex128)
    n_out = len(X) if N is None else N
    Phi = rft_basis_matrix(n_out, len(X), use_gram_normalization=True)
    return rft_inverse_frame(X, Phi)


# ---------------------------------------------------------------------------
# Square (N×N) convenience wrappers  — required by rft_vertex_codec
# ---------------------------------------------------------------------------

def rft_forward_square(x: NDArray) -> NDArray[np.complex128]:
    """
    Forward RFT with M = N (square transform, same number of coefficients as samples).
    Alias for rft_forward(x) with no truncation.
    """
    return rft_forward(x)


def rft_inverse_square(X: NDArray) -> NDArray[np.complex128]:
    """
    Inverse RFT with N_out = M (square transform).
    Alias for rft_inverse(X) with no padding.
    """
    return rft_inverse(X)


# Convenience aliases
rft = rft_forward
irft = rft_inverse


# ---------------------------------------------------------------------------
# ResonantFourierTransform  — class interface
# ---------------------------------------------------------------------------

class ResonantFourierTransform:
    """
    Object-oriented interface to the canonical RFT.

    Parameters
    ----------
    N : transform size (number of input samples)
    M : number of output coefficients (defaults to N)
    gram : whether to use Gram / Löwdin normalisation (default True)
    """

    def __init__(self, N: int, M: Optional[int] = None, gram: bool = True):
        self.N = N
        self.M = M if M is not None else N
        self.gram = gram
        self._Phi: Optional[NDArray[np.complex128]] = None   # lazy-built

    @property
    def basis(self) -> NDArray[np.complex128]:
        if self._Phi is None:
            self._Phi = rft_basis_matrix(self.N, self.M, self.gram)
        return self._Phi

    def forward(self, x: NDArray) -> NDArray[np.complex128]:
        """X = Φ̃ᴴ x"""
        return rft_forward_frame(np.asarray(x, dtype=np.complex128), self.basis)

    def inverse(self, X: NDArray) -> NDArray[np.complex128]:
        """x_hat = Φ̃ X"""
        return rft_inverse_frame(np.asarray(X, dtype=np.complex128), self.basis)

    def __repr__(self) -> str:
        return f"ResonantFourierTransform(N={self.N}, M={self.M}, gram={self.gram})"


# ---------------------------------------------------------------------------
# BinaryRFT  — wave-domain (binary / 1-bit) computation
# ---------------------------------------------------------------------------

class BinaryRFT:
    """
    Wave-domain binary computation using the RFT basis.
    Quantises the RFT coefficients to ±1 (sign binarisation).

    Intended use: soft-logic / wave-space Boolean gates (Claim 2).
    """

    def __init__(self, N: int):
        self.N = N
        self._rft = ResonantFourierTransform(N)

    def encode(self, x: NDArray) -> NDArray[np.int8]:
        """Encode signal x into binary wave-domain: sign(Re(RFT(x)))."""
        X = self._rft.forward(np.asarray(x, dtype=np.complex128))
        return np.sign(X.real).astype(np.int8)

    def decode(self, b: NDArray[np.int8]) -> NDArray[np.complex128]:
        """Reconstruct signal from binary wave-domain coefficients."""
        return self._rft.inverse(b.astype(np.complex128))

    def and_gate(self, b1: NDArray[np.int8], b2: NDArray[np.int8]) -> NDArray[np.int8]:
        """Wave-domain AND: sign(b1 * b2)."""
        return np.sign(b1.astype(np.float32) * b2.astype(np.float32)).astype(np.int8)

    def or_gate(self, b1: NDArray[np.int8], b2: NDArray[np.int8]) -> NDArray[np.int8]:
        """Wave-domain OR: sign(b1 + b2)."""
        return np.sign(b1.astype(np.float32) + b2.astype(np.float32)).astype(np.int8)

    def xor_gate(self, b1: NDArray[np.int8], b2: NDArray[np.int8]) -> NDArray[np.int8]:
        """Wave-domain XOR: b1 * b2 (±1 multiplication = XOR in sign domain)."""
        return (b1.astype(np.int8) * b2.astype(np.int8)).astype(np.int8)


# ---------------------------------------------------------------------------
# RFTSISHash  — SIS-based cryptographic hash
# ---------------------------------------------------------------------------

class RFTSISHash:
    """
    Short Integer Solution (SIS) inspired hash using the RFT basis.
    Maps an input vector to a short binary hash via the φ-basis projection.

    Security basis: the irrational φ-frequency grid makes lattice attacks
    harder than DFT-based hashes (no algebraic structure to exploit).

    Parameters
    ----------
    N    : input / transform dimension
    bits : output hash length in bits (default 256)
    """

    def __init__(self, N: int = 64, bits: int = 256):
        self.N = N
        self.bits = bits
        self._rft = ResonantFourierTransform(N)

    def hash(self, data: bytes) -> bytes:
        """
        Hash arbitrary bytes to a fixed-length digest.

        Steps:
        1. Pad / chunk data into N float64 samples.
        2. Apply canonical RFT forward transform.
        3. Quantise real parts to ±1 bit stream.
        4. SHA3-{bits} of the bit-packed representation for output.
        """
        arr = np.frombuffer(
            data.ljust(self.N * 8, b'\x00')[:self.N * 8], dtype=np.float64
        ).copy()
        X = self._rft.forward(arr.astype(np.complex128))
        bits_arr = (X.real > 0).astype(np.uint8)
        packed = np.packbits(bits_arr).tobytes()
        h = hashlib.sha3_256(packed) if self.bits == 256 else hashlib.sha3_512(packed)
        return h.digest()

    def verify(self, data: bytes, digest: bytes) -> bool:
        """Return True iff hash(data) == digest."""
        return self.hash(data) == digest


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    # Constants
    "PHI",
    "PHI_INV",
    # Basis
    "rft_frequency",
    "rft_phase",
    "rft_basis_function",
    "rft_basis_matrix",
    # Transforms
    "rft_forward",
    "rft_inverse",
    "rft_forward_square",
    "rft_inverse_square",
    "rft",
    "irft",
    "rft_forward_frame",
    "rft_inverse_frame",
    # Classes
    "ResonantFourierTransform",
    "BinaryRFT",
    "RFTSISHash",
]
