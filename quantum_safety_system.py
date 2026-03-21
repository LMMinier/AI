# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# This file is listed in CLAIMS_PRACTICING_FILES.txt and is licensed
# under LICENSE-CLAIMS-NC.md (research/education only). Commercial
# rights require a separate patent license from the author.
"""Minimal quantum safety system stub for the desktop GUI."""


class QuantumSafetySystem:
    """Simplified safety tracker for GUI mode."""

    def __init__(self):
        self._checks = 0
        self._violations = 0

    def register_check(self, passed: bool = True) -> None:
        self._checks += 1
        if not passed:
            self._violations += 1

    def get_safety_stats(self) -> dict:
        return {
            "violations_blocked": self._violations,
            "total_checks": self._checks,
        }
