# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""Central model defaults for product runtime vs research/runtime proofs."""

from __future__ import annotations

import os

DEFAULT_RESEARCH_MODEL_ID = "ai/models/huggingface/DialoGPT-small"
DEFAULT_CODEGEN_MODEL_ID = "ai/models/huggingface/Salesforce_codegen-350M-mono"
DEFAULT_CHATBOX_MODEL_ID = DEFAULT_RESEARCH_MODEL_ID
DEFAULT_RFTMW_MODEL_ID = DEFAULT_RESEARCH_MODEL_ID
DEFAULT_RESONANCE_TEST_MODEL_ID = DEFAULT_RESEARCH_MODEL_ID

DEFAULT_DIALO_STUDENT_MODEL_ID = DEFAULT_RESEARCH_MODEL_ID
DEFAULT_CONVERSATIONAL_TRAIN_MODEL_ID = DEFAULT_RESEARCH_MODEL_ID
DEFAULT_CONVERSATIONAL_ADAPTER_OUT = "ai/training/models/dialo_chatbox_lora"
DEFAULT_DISTILLATION_TEACHER_CANDIDATES = (
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen3-1.7B",
    "ai/models/huggingface/EleutherAI_gpt-neo-1.3B",
    DEFAULT_CODEGEN_MODEL_ID,
)
DEFAULT_DISTILLATION_PROMPT_CORPUS = "ai/training/datasets/grand_curriculum_compact.jsonl"
DEFAULT_DISTILLATION_LOG_GLOB = "logs/chat_*.jsonl"
DEFAULT_DISTILLATION_CORPUS_OUT = "ai/training/datasets/dialo_distill_teacher.jsonl"
DEFAULT_DISTILLATION_ADAPTER_OUT = "ai/training/models/dialo_distill_lora"


def get_chatbox_model_id() -> str:
    value = os.getenv("QUANTONIUM_CHATBOX_MODEL_ID", "").strip()
    return value or DEFAULT_CHATBOX_MODEL_ID


def get_research_model_id() -> str:
    value = os.getenv("QUANTONIUM_RESEARCH_MODEL_ID", "").strip()
    return value or DEFAULT_RESEARCH_MODEL_ID


def get_rftmw_model_id() -> str:
    value = os.getenv("QUANTONIUM_RFTMW_MODEL_ID", "").strip()
    return value or get_research_model_id()


def get_resonance_test_model_id() -> str:
    value = os.getenv("RESONANCE_TEST_MODEL", "").strip()
    return value or get_research_model_id()


def get_distillation_student_model_id() -> str:
    value = os.getenv("QUANTONIUM_DISTILL_STUDENT_MODEL_ID", "").strip()
    return value or DEFAULT_DIALO_STUDENT_MODEL_ID


def get_conversational_train_model_id() -> str:
    value = os.getenv("QUANTONIUM_TRAIN_SELF_MODEL_ID", "").strip()
    return value or DEFAULT_CONVERSATIONAL_TRAIN_MODEL_ID
