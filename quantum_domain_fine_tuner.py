# SPDX-License-Identifier: AGPL-3.0
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
Keyword filter stub for the chatbox GUI.

This file was previously named to imply a domain-specific fine-tuning
system. It is a plain Python keyword list that the chatbox uses to
route prompts to different stub responses. No model training, no
fine-tuning, and no quantum processing occurs here.
"""


class DomainKeywordRouter:
    """
    Simple keyword-based prompt router.

    Checks whether a prompt contains known domain keywords (rft, theorem,
    proof, etc.) and returns a domain label string used by the chatbox
    to select a response prefix. Not a trained classifier.
    """

    DOMAIN_KEYWORDS: dict[str, list[str]] = {
        "rft": ["rft", "resonant fourier", "phi-grid", "gram", "canonical"],
        "proof": ["theorem", "proof", "lemma", "corollary", "rip", "delta"],
        "kvcache": ["kv-cache", "kvcache", "strt", "attention", "gpt"],
        "general": [],
    }

    def classify(self, prompt: str) -> str:
        """Return the first matching domain label, or 'general'."""
        lowered = prompt.lower()
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            if any(kw in lowered for kw in keywords):
                return domain
        return "general"


# Legacy alias retained for import compatibility
QuantumDomainFineTuner = DomainKeywordRouter
