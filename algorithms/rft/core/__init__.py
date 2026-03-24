# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
#
# algorithms/rft/core/__init__.py
# ================================
# Public surface of the canonical RFT core.
#
# FOUR FILES ARE THE ACTIVE IP
# ----------------------------
# 1. resonant_fourier_transform.py  — canonical Gram-normalized phi-grid basis
#                                     (practices U.S. Patent Application 19/169,399)
# 2. gram_utils.py                  — Löwdin normalization (imported by #1)
# 3. canonical_true_rft.py          — CanonicalTrueRFT class, backward-compat wrapper
# 4. fibonacci_fast_rft.py          — O(N log N) fast surrogate
#
# ALL OTHER FILES IN THIS DIRECTORY are pending migration:
#   - Theory/proofs      → algorithms/rft/theorems/
#   - Experimental work  → algorithms/rft/experimental/
#   - Legacy versions    → algorithms/rft/legacy/
#   - Utilities          → algorithms/rft/utils/
#
# See STRUCTURE.md in this directory for the full migration map.

from .resonant_fourier_transform import (
    # Constants
    PHI,
    PHI_INV,
    # Core functions
    rft_frequency,
    rft_phase,
    rft_basis_function,
    rft_basis_matrix,
    # Forward / inverse
    rft_forward,
    rft_inverse,
    rft_forward_frame,
    rft_inverse_frame,
    # Square-mode convenience (drop-in replacements)
    rft_forward_square,
    rft_inverse_square,
    rft_matrix_canonical,
    rft_unitary_error_canonical,
    rft_phase_vectors_canonical,
    # Wave-domain binary computation
    BinaryRFT,
    # Quick aliases
    rft,
    irft,
)

from .gram_utils import (
    gram_matrix,
    gram_inverse_sqrt,
)

from .canonical_true_rft import (
    CanonicalTrueRFT,
    validate_rft_properties,
)

__all__ = [
    # Constants
    "PHI",
    "PHI_INV",
    # Core transform functions
    "rft_frequency",
    "rft_phase",
    "rft_basis_function",
    "rft_basis_matrix",
    "rft_forward",
    "rft_inverse",
    "rft_forward_frame",
    "rft_inverse_frame",
    # Square-mode convenience
    "rft_forward_square",
    "rft_inverse_square",
    "rft_matrix_canonical",
    "rft_unitary_error_canonical",
    "rft_phase_vectors_canonical",
    # Binary RFT
    "BinaryRFT",
    # Quick aliases
    "rft",
    "irft",
    # Gram utilities
    "gram_matrix",
    "gram_inverse_sqrt",
    # Class API
    "CanonicalTrueRFT",
    "validate_rft_properties",
]
