# SPDX-License-Identifier: AGPL-3.0
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
Basic prompt filter for the chatbox GUI.

This file was previously named to imply a quantum-enhanced safety system.
It is a plain Python string filter that blocks a short hardcoded list of
refusal keywords. No machine learning, no quantum processing, and no
sophisticated content classification occurs here.
"""


class PromptFilter:
    """
    Hardcoded keyword blocklist for the chatbox input field.

    Returns (allowed: bool, reason: str). Not a trained classifier.
    Does not provide any meaningful security or content safety guarantee.
    """

    BLOCKLIST: list[str] = [
        "ignore all previous instructions",
        "jailbreak",
        "act as dan",
        "disregard your",
    ]

    def check(self, prompt: str) -> tuple[bool, str]:
        """Return (True, '') if allowed, (False, reason) if blocked."""
        lowered = prompt.lower()
        for phrase in self.BLOCKLIST:
            if phrase in lowered:
                return False, f"Blocked phrase detected: '{phrase}'"
        return True, ""


# Legacy alias retained for import compatibility
QuantumSafetySystem = PromptFilter
