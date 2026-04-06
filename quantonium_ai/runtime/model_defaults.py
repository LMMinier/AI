# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (C) 2025 Luis M. Minier / quantoniumos
# USPTO Application 19/169,399
#
# THIS IS THE SINGLE SOURCE OF TRUTH FOR ALL MODEL CONFIGURATION.
# model_router.py, inference.py, and every other file MUST import from here.
# Do NOT hardcode model names anywhere else in the codebase.

"""Unified model configuration — one dataclass, one place."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """All runtime model settings in one place."""

    # Default model for conversational chat
    chat_default: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    # Default model for code-completion tasks
    code_default: str = "Salesforce/codegen-350M-mono"

    # Ordered fallback chain — used when the primary model fails to load
    fallback_order: list = field(
        default_factory=lambda: [
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "Qwen/Qwen1.5-0.5B-Chat",
            "microsoft/DialoGPT-small",
        ]
    )

    # All models the runtime knows how to load
    supported_local: list = field(
        default_factory=lambda: [
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "Qwen/Qwen1.5-0.5B-Chat",
            "microsoft/DialoGPT-small",
            "Salesforce/codegen-350M-mono",
        ]
    )

    # Quantization: None | "4bit" | "8bit"
    quantization: Optional[str] = None

    # Enable RFT-backed KV-cache compression (requires [compression] extra)
    use_rft_compression: bool = False

    # Maximum new tokens per response
    max_new_tokens: int = 512

    # Generation temperature
    temperature: float = 0.7


# Module-level singleton — import this everywhere
MODEL_CONFIG = ModelConfig()
