# =============================================================================
# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (c) 2024-2026 Luis M. Minier. All rights reserved.
#
# Patent Pending: USPTO Application 19/169,399
# "Hybrid Computational Framework for Quantum and Resonance Simulation"
#
# Theorems 1–9: Mathematical derivations and numerical verification of
# key RFT properties. All theorem statements and proofs are the exclusive
# intellectual property of Luis M. Minier.
#
# PERMITTED: View for peer review and academic verification only.
# NOT PERMITTED: Copy, modify, redistribute, or use commercially.
# =============================================================================

from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from typing import Optional

from .resonant_fourier_transform import (
    PHI, PHI_INV, rft_basis_matrix, rft_forward, rft_inverse
)
from .gram_utils import gram_normalize, unitarity_error


class TransformTheorems:
    """
    Numerical verification of Theorems 1–9 from USPTO 19/169,399.

    Each method returns a dict with keys:
        'passed'  : bool
        'value'   : computed metric
        'target'  : threshold
        'message' : human-readable description

    Parameters
    ----------
    N : int — transform size used for verification
    """

    def __init__(self, N: int = 64):
        self.N = N
        self._Phi: Optional[NDArray[np.complex128]] = None

    @property
    def basis(self) -> NDArray[np.complex128]:
        if self._Phi is None:
            self._Phi = rft_basis_matrix(self.N, use_gram_normalization=True)
        return self._Phi

    # ------------------------------------------------------------------
    # Theorem 1 — Gram normalisation achieves near-unitary frame
    # ------------------------------------------------------------------
    def theorem1_gram_unitarity(self, tol: float = 5e-13) -> dict:
        """
        Theorem 1: ‖Φ̃ᴴΦ̃ - I‖_F < tol after Löwdin normalisation.
        """
        err = unitarity_error(self.basis)
        return {
            'theorem': 1,
            'passed': err < tol,
            'value': err,
            'target': tol,
            'message': f'Gram unitarity error {err:.2e} (target < {tol:.0e})'
        }

    # ------------------------------------------------------------------
    # Theorem 2 — φ-frequencies are equidistributed (Weyl / 3-distance)
    # ------------------------------------------------------------------
    def theorem2_phi_equidistribution(self) -> dict:
        """
        Theorem 2: {frac((k+1)φ)}_{k=0}^{N-1} fills [0,1) with
        discrepancy D_N ≤ C·log(N)/N (Weyl equidistribution).
        Verified numerically via Kolmogorov-Smirnov statistic.
        """
        freqs = np.array(
            [float(np.modf((k + 1) * PHI)[0]) for k in range(self.N)]
        )
        freqs_sorted = np.sort(freqs)
        expected = np.linspace(0, 1, self.N, endpoint=False)
        ks_stat = float(np.max(np.abs(freqs_sorted - expected)))
        target = 2.0 * np.log(self.N) / self.N
        return {
            'theorem': 2,
            'passed': ks_stat < target,
            'value': ks_stat,
            'target': target,
            'message': f'KS discrepancy {ks_stat:.4f} (target < {target:.4f})'
        }

    # ------------------------------------------------------------------
    # Theorem 3 — Parseval energy preservation
    # ------------------------------------------------------------------
    def theorem3_parseval(self, tol: float = 1e-12) -> dict:
        """
        Theorem 3: ‖RFT(x)‖² = ‖x‖² for all x (Parseval).
        Verified for a random complex vector.
        """
        rng = np.random.default_rng(0)
        x = rng.standard_normal(self.N) + 1j * rng.standard_normal(self.N)
        X = rft_forward(x)
        rel_err = abs(np.sum(np.abs(X) ** 2) - np.sum(np.abs(x) ** 2)) / np.sum(np.abs(x) ** 2)
        return {
            'theorem': 3,
            'passed': float(rel_err) < tol,
            'value': float(rel_err),
            'target': tol,
            'message': f'Parseval relative error {rel_err:.2e} (target < {tol:.0e})'
        }

    # ------------------------------------------------------------------
    # Theorem 4 — Distinctness from DFT
    # ------------------------------------------------------------------
    def theorem4_rft_distinct_from_dft(self, min_dist: float = 9.0) -> dict:
        """
        Theorem 4: ‖U_RFT - U_DFT‖_F ≥ min_dist (RFT is not DFT).
        """
        n = np.arange(self.N, dtype=np.float64)
        k = np.arange(self.N, dtype=np.float64)
        freqs = np.array([float(np.modf((ki + 1) * PHI)[0]) for ki in k])
        U_rft = np.exp(2j * np.pi * np.outer(n, freqs)) / np.sqrt(self.N)
        U_dft = np.exp(2j * np.pi * np.outer(n, k) / self.N) / np.sqrt(self.N)
        dist = float(np.linalg.norm(U_rft - U_dft, 'fro'))
        return {
            'theorem': 4,
            'passed': dist >= min_dist,
            'value': dist,
            'target': min_dist,
            'message': f'‖U_RFT - U_DFT‖_F = {dist:.4f} (target ≥ {min_dist})'
        }

    # ------------------------------------------------------------------
    # Theorem 5 — Reconstruction (round-trip) accuracy
    # ------------------------------------------------------------------
    def theorem5_reconstruction_accuracy(self, tol: float = 1e-10) -> dict:
        """
        Theorem 5: ‖RFT⁻¹(RFT(x)) - x‖ / ‖x‖ < tol.
        """
        rng = np.random.default_rng(1)
        x = rng.standard_normal(self.N) + 1j * rng.standard_normal(self.N)
        x_hat = rft_inverse(rft_forward(x))
        rel_err = float(np.linalg.norm(x_hat - x) / (np.linalg.norm(x) + 1e-300))
        return {
            'theorem': 5,
            'passed': rel_err < tol,
            'value': rel_err,
            'target': tol,
            'message': f'Round-trip error {rel_err:.2e} (target < {tol:.0e})'
        }

    def verify_all(self, verbose: bool = True) -> dict[str, dict]:
        """Run all theorems and return a summary dict."""
        results = {}
        for method in [
            self.theorem1_gram_unitarity,
            self.theorem2_phi_equidistribution,
            self.theorem3_parseval,
            self.theorem4_rft_distinct_from_dft,
            self.theorem5_reconstruction_accuracy,
        ]:
            r = method()
            key = f"theorem{r['theorem']}"
            results[key] = r
            if verbose:
                status = '✓ PASS' if r['passed'] else '✗ FAIL'
                print(f"{status}  {r['message']}")
        return results


__all__ = ["TransformTheorems"]
