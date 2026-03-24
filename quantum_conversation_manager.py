# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# This file is listed in CLAIMS_PRACTICING_FILES.txt and is licensed
# under LICENSE-CLAIMS-NC.md (research/education only). Commercial
# rights require a separate patent license from the author.
"""
Chatbox conversation manager stub.

This is a plain Python class that tracks conversation turns for the
qshellchatbox GUI. There is no AI model, no inference engine, and no
quantum processing in this file. The class name retains its legacy
identifier for import compatibility but the implementation is a
stateful turn counter with a hardcoded fallback response.
"""

import time


class _FallbackResponseEngine:
    """Placeholder — not connected to any model or inference backend."""
    def __init__(self):
        self.backend = "stub"


class ChatboxConversationManager:
    """
    Stateful conversation manager for the qshellchatbox GUI.

    Tracks turn count and conversation history.
    Returns hardcoded fallback responses — no model is loaded.
    """

    def __init__(self):
        self._engine = _FallbackResponseEngine()
        self._conversation_id = f"session-{int(time.time())}"
        self._turn_count = 0
        self._history = []

    def start_conversation(self) -> str:
        return self._conversation_id

    def process_turn(self, prompt: str) -> dict:
        self._turn_count += 1
        reply = f"[Stub response — no model loaded] Received: {prompt[:64]}"
        self._history.append((prompt, reply))
        return {
            "response": reply,
            "confidence": None,  # not a real confidence value
            "conversation_id": self._conversation_id,
        }

    def get_conversation_stats(self) -> dict:
        return {
            "conversation_id": self._conversation_id,
            "turn_count": self._turn_count,
        }


# Legacy alias retained for import compatibility
QuantumConversationManager = ChatboxConversationManager
