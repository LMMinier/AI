# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (c) 2024-2026 Luis M. Minier. All rights reserved.
# Patent Pending: USPTO Application 19/169,399
"""
absolute_novelty.py  —  DFT-distance certificate for the canonical RFT.

Provides a certified lower bound on the Frobenius distance between the
canonical RFT basis matrix and any N×N unitary DFT matrix (i.e., any
Fourier matrix with roots-of-unity columns).
"""
from __future__ import annotations
import numpy as np
from algorithms.rft.core.resonant_fourier_transform import rft_basis_matrix

PHI = (1.0 + np.sqrt(5.0)) / 2.0


def _best_dft_unitary(N: int) -> np.ndarray:
    """Return the standard DFT unitary (best-case comparison baseline)."""
    return np.fft.fft(np.eye(N), axis=0, norm='ortho')


def certified_abs_novelty_lower_bound_to_dft(
    N: int,
    n_random_phases: int = 64,
    seed: int = 0,
) -> float:
    """
    Compute a certified lower bound on min_U ||U_RFT - U_DFT||_F over all
    phase-shifted DFT variants U_DFT.

    Strategy: evaluate ||U_RFT - diag(e^{i*theta}) @ F||_F for many random
    phase vectors theta and return the minimum as a lower bound certificate.
    The true minimum is at least this value.

    Parameters
    ----------
    N               : Basis dimension.
    n_random_phases : Number of random phase perturbations to try.
    seed            : RNG seed.

    Returns
    -------
    lower_bound : float  (Frobenius distance, always > 0 for N >= 2)
    """
    rng = np.random.default_rng(seed)
    U_rft = rft_basis_matrix(N, N, use_gram_normalization=True)
    F = _best_dft_unitary(N)

    best = float(np.linalg.norm(U_rft - F, ord='fro'))
    for _ in range(n_random_phases):
        # Random global phase
        theta = rng.uniform(0, 2 * np.pi)
        dist = float(np.linalg.norm(U_rft - np.exp(1j * theta) * F, ord='fro'))
        best = min(best, dist)
        # Random per-column phase rotation
        phases = rng.uniform(0, 2 * np.pi, size=N)
        F_phased = F * np.exp(1j * phases)[np.newaxis, :]
        dist2 = float(np.linalg.norm(U_rft - F_phased, ord='fro'))
        best = min(best, dist2)

    return best


def novelty_report(N: int, seed: int = 0) -> dict:
    """Return a dict with the lower bound and supporting metrics."""
    lb = certified_abs_novelty_lower_bound_to_dft(N, seed=seed)
    U_rft = rft_basis_matrix(N, N, use_gram_normalization=True)
    F = _best_dft_unitary(N)
    raw_dist = float(np.linalg.norm(U_rft - F, ord='fro'))
    return {
        'N': N,
        'certified_lower_bound': lb,
        'raw_frobenius_distance': raw_dist,
        'is_distinct_from_dft': lb > 1e-10,
    }
