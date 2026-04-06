#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# migrated from src/apps/open_model_registry.py
"""Curated registry of recent open-weight models that fit quantoniumos workflows."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class OpenModelProfile:
    key: str
    model_id: str
    label: str
    family: str
    release_date: str
    params: str
    license: str
    source_url: str
    model_card_url: str
    architecture: str
    context_length: str
    repo_ready: bool
    notes: str


OPEN_MODEL_PROFILES: List[OpenModelProfile] = [
    OpenModelProfile(
        key="qwen3_1_7b",
        model_id="Qwen/Qwen3-1.7B",
        label="Qwen3 1.7B",
        family="Qwen3",
        release_date="2025-04-29",
        params="1.7B dense",
        license="apache-2.0",
        source_url="https://qwenlm.github.io/blog/qwen3/",
        model_card_url="https://huggingface.co/Qwen/Qwen3-1.7B",
        architecture="RoPE + GQA dense instruct/reasoning toggle",
        context_length="128K",
        repo_ready=True,
        notes="Best size for CPU-only 7.7GB RAM machines. RFTMW 30% keep = ~0.30GB resident.",
    ),
    OpenModelProfile(
        key="qwen3_0_6b",
        model_id="Qwen/Qwen3-0.6B",
        label="Qwen3 0.6B",
        family="Qwen3",
        release_date="2025-04-29",
        params="0.6B dense",
        license="apache-2.0",
        source_url="https://qwenlm.github.io/blog/qwen3/",
        model_card_url="https://huggingface.co/Qwen/Qwen3-0.6B",
        architecture="RoPE + GQA dense instruct/reasoning toggle",
        context_length="128K",
        repo_ready=True,
        notes="Smallest Qwen3. RFTMW 30% keep = ~0.12GB. Fastest CPU inference.",
    ),
    OpenModelProfile(
        key="qwen3_8b",
        model_id="Qwen/Qwen3-8B",
        label="Qwen3 8B",
        family="Qwen3",
        release_date="2025-04-29",
        params="8B dense",
        license="apache-2.0",
        source_url="https://qwenlm.github.io/blog/qwen3/",
        model_card_url="https://huggingface.co/Qwen/Qwen3-8B",
        architecture="RoPE + GQA dense instruct/reasoning toggle",
        context_length="128K",
        repo_ready=True,
        notes="Strong general default for local chat, KV probes, and LoRA experiments.",
    ),
    OpenModelProfile(
        key="qwen3_14b",
        model_id="Qwen/Qwen3-14B",
        label="Qwen3 14B",
        family="Qwen3",
        release_date="2025-04-29",
        params="14B dense",
        license="apache-2.0",
        source_url="https://qwenlm.github.io/blog/qwen3/",
        model_card_url="https://huggingface.co/Qwen/Qwen3-14B",
        architecture="RoPE + GQA dense instruct/reasoning toggle",
        context_length="128K",
        repo_ready=True,
        notes="Better headroom than 8B if you have the VRAM or RAM budget.",
    ),
    OpenModelProfile(
        key="phi4_mini_reasoning",
        model_id="microsoft/Phi-4-mini-reasoning",
        label="Phi-4 Mini Reasoning",
        family="Phi-4",
        release_date="2025-04-30",
        params="mini reasoning model",
        license="mit",
        source_url="https://azure.microsoft.com/en-us/blog/tag/small-language-models-slms/",
        model_card_url="https://huggingface.co/microsoft/Phi-4-mini-reasoning",
        architecture="reasoning-focused dense model",
        context_length="128K",
        repo_ready=True,
        notes="Compact reasoning-first option with permissive licensing.",
    ),
    OpenModelProfile(
        key="phi4_reasoning",
        model_id="microsoft/Phi-4-reasoning",
        label="Phi-4 Reasoning",
        family="Phi-4",
        release_date="2025-04-30",
        params="reasoning model",
        license="mit",
        source_url="https://azure.microsoft.com/en-us/blog/tag/small-language-models-slms/",
        model_card_url="https://huggingface.co/microsoft/Phi-4-reasoning",
        architecture="reasoning-focused dense model",
        context_length="128K",
        repo_ready=True,
        notes="Heavier than the mini variant but better as a reasoning distillation source.",
    ),
    OpenModelProfile(
        key="deepseek_r1_distill_qwen_14b",
        model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        label="DeepSeek-R1 Distill Qwen 14B",
        family="DeepSeek-R1 Distill",
        release_date="2025-01-20",
        params="14B dense",
        license="mit",
        source_url="https://api-docs.deepseek.com/news/news250120",
        model_card_url="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        architecture="Qwen-family dense reasoning distill",
        context_length="128K",
        repo_ready=True,
        notes="Good franken-model donor if you want reasoning behavior without full R1 size.",
    ),
    OpenModelProfile(
        key="gemma3_4b_it",
        model_id="google/gemma-3-4b-it",
        label="Gemma 3 4B IT",
        family="Gemma 3",
        release_date="2025-03-12",
        params="4B",
        license="gemma",
        source_url="https://blog.google/innovation-and-ai/technology/developers-tools/gemma-3/",
        model_card_url="https://huggingface.co/google/gemma-3-4b-it",
        architecture="multimodal-capable instruction model",
        context_length="128K",
        repo_ready=True,
        notes="Lightweight current Google open model; good when you want a smaller modern base.",
    ),
    OpenModelProfile(
        key="ministral3_8b_instruct",
        model_id="mistralai/Ministral-3-8B-Instruct-2512",
        label="Ministral 3 8B Instruct",
        family="Ministral 3",
        release_date="2025-12-02",
        params="8B",
        license="apache-2.0",
        source_url="https://docs.mistral.ai/models/ministral-3-8b-25-12",
        model_card_url="https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512",
        architecture="edge-focused multimodal instruction model",
        context_length="256K",
        repo_ready=True,
        notes="Current practical Mistral-family pick for local work.",
    ),
    OpenModelProfile(
        key="mistral_small_4",
        model_id="mistralai/Mistral-Small-4-119B-2603",
        label="Mistral Small 4",
        family="Mistral Small 4",
        release_date="2026-03-16",
        params="119B total / 6B active",
        license="apache-2.0",
        source_url="https://docs.mistral.ai/models/mistral-small-4-0-26-03",
        model_card_url="https://huggingface.co/mistralai/Mistral-Small-4-119B-2603",
        architecture="hybrid multimodal MoE",
        context_length="256K",
        repo_ready=False,
        notes="Frontier open-weight option, but outside the repo's practical CPU-first path.",
    ),
]


def list_profiles() -> List[OpenModelProfile]:
    return list(OPEN_MODEL_PROFILES)


def get_profile(name_or_id: str) -> OpenModelProfile:
    needle = (name_or_id or "").strip().lower()
    for profile in OPEN_MODEL_PROFILES:
        if profile.key == needle or profile.model_id.lower() == needle:
            return profile
    raise KeyError(name_or_id)


def profile_to_dict(profile: OpenModelProfile) -> Dict[str, object]:
    return asdict(profile)
