# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# This file is listed in CLAIMS_PRACTICING_FILES.txt and is licensed
# under LICENSE-CLAIMS-NC.md (research/education only). Commercial
# rights require a separate patent license from the author.
"""Lightweight conversation manager stub for the chatbox GUI."""

import random
import time


class _DummyInferenceEngine:
    def __init__(self):
        self.encoded_backend = "stubbed-rftmw"


class QuantumConversationManager:
    """Fallback conversation manager that keeps a simple turn count."""

    def __init__(self):
        self.inference_engine = _DummyInferenceEngine()
        self._conversation_id = f"quantum-conversation-{int(time.time())}"
        self._turn_count = 0
        self._history = []

    def start_conversation(self) -> str:
        return self._conversation_id

    def process_turn(self, prompt: str) -> dict:
        self._turn_count += 1
        reply = f"[Fallback response] I heard you say: {prompt[:64]}"
        self._history.append((prompt, reply))
        return {
            "response": reply,
            "confidence": 0.78,
            "conversation_id": self._conversation_id,
        }

    def get_conversation_stats(self) -> dict:
        return {
            "conversation_id": self._conversation_id,
            "turn_count": self._turn_count,
            "active_topics": ["quantoniumos", "fallback"],
        }
