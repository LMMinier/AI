# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (C) 2025 Luis M. Minier / quantoniumos
# USPTO Application 19/169,399
# Migrated from src/apps/model_router.py
# sys.path mutations removed. All model names sourced from model_defaults.MODEL_CONFIG.

"""Model router — selects and loads the appropriate model for a given task.

All model identifiers come from quantonium_ai.runtime.model_defaults.MODEL_CONFIG.
Do NOT hardcode model names here.
"""

from __future__ import annotations

import logging
from typing import Optional

from quantonium_ai.runtime.model_defaults import MODEL_CONFIG, ModelConfig

logger = logging.getLogger(__name__)


class ModelRouter:
    """Routes inference requests to the correct local model."""

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        self.config = config or MODEL_CONFIG
        self._loaded_model_id: Optional[str] = None
        self._pipeline = None

    def resolve_model(self, task: str = "chat") -> str:
        """Return the model ID to use for a given task.

        Args:
            task: One of 'chat', 'code'. Defaults to 'chat'.

        Returns:
            HuggingFace model ID string.
        """
        if task == "code":
            return self.config.code_default
        return self.config.chat_default

    def load(self, task: str = "chat") -> None:
        """Load the model for the given task, with fallback chain."""
        primary = self.resolve_model(task)
        candidates = [primary] + [
            m for m in self.config.fallback_order if m != primary
        ]

        for model_id in candidates:
            try:
                self._load_model(model_id)
                self._loaded_model_id = model_id
                logger.info("Loaded model: %s", model_id)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load %s: %s — trying next fallback", model_id, exc)

        raise RuntimeError(
            f"Could not load any model from fallback chain: {candidates}"
        )

    def _load_model(self, model_id: str) -> None:
        """Internal: load a single model via transformers pipeline."""
        from transformers import pipeline  # noqa: PLC0415

        kwargs: dict = {"model": model_id, "device_map": "auto"}

        if self.config.quantization == "4bit":
            from transformers import BitsAndBytesConfig  # noqa: PLC0415
            import torch  # noqa: PLC0415

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            kwargs["torch_dtype"] = torch.float16
        elif self.config.quantization == "8bit":
            from transformers import BitsAndBytesConfig  # noqa: PLC0415

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

        self._pipeline = pipeline("text-generation", **kwargs)

    def generate(self, prompt: str, **kwargs) -> str:
        """Run inference. Raises RuntimeError if no model is loaded."""
        if self._pipeline is None:
            raise RuntimeError("No model loaded. Call load() first.")

        max_tokens = kwargs.get("max_new_tokens", self.config.max_new_tokens)
        temperature = kwargs.get("temperature", self.config.temperature)

        result = self._pipeline(
            prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
        )
        return result[0]["generated_text"][len(prompt):].strip()

    @property
    def loaded_model_id(self) -> Optional[str]:
        """The currently loaded model ID, or None."""
        return self._loaded_model_id
