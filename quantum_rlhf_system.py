# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# This file is listed in CLAIMS_PRACTICING_FILES.txt and is licensed
# under LICENSE-CLAIMS-NC.md (research/education only). Commercial
# rights require a separate patent license from the author.
"""Stub RLHF scoring helper used by the chatbox UI."""


class QuantumRLHFSystem:
    """Simple RLHF proxy that applies conservative scoring."""

    def score_response(self, response: str) -> float:
        if not response:
            return 0.5
        return max(0.5, min(0.95, 0.8 + min(len(response), 20) * 0.005))
