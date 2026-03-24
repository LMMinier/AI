# SPDX-License-Identifier: AGPL-3.0
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
Feedback logging stub for the chatbox GUI.

This file was previously named to imply a Reinforcement Learning from
Human Feedback system. It is a plain Python dict-based feedback logger.
No reinforcement learning, no model training, and no quantum processing
occurs here. It logs turn-level feedback to an in-memory list only.
"""


class FeedbackLogger:
    """
    In-memory logger for thumbs-up / thumbs-down feedback on chatbox turns.

    Data is not persisted. No model is updated.
    """

    def __init__(self):
        self._log: list[dict] = []

    def record_feedback(self, turn_id: str, rating: int, comment: str = "") -> None:
        """rating: 1 = positive, -1 = negative, 0 = neutral."""
        self._log.append(
            {"turn_id": turn_id, "rating": rating, "comment": comment}
        )

    def get_log(self) -> list[dict]:
        return list(self._log)

    def summary(self) -> dict:
        pos = sum(1 for r in self._log if r["rating"] > 0)
        neg = sum(1 for r in self._log if r["rating"] < 0)
        return {"total": len(self._log), "positive": pos, "negative": neg}


# Legacy alias retained for import compatibility
QuantumRLHFSystem = FeedbackLogger
