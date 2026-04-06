#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-quantoniumos-Claims-NC
# Copyright (C) 2025-2026 Luis M. Minier / quantoniumos
#
# This file practices Claims 1 & 4 of USPTO Application 19/169,399.
# Licensed under LICENSE-CLAIMS-NC.md — research / education ONLY.
# Commercial use requires a separate patent license.
"""
Adaptive Inference Scheduler
=============================

Implements the memory-intelligent compute doctrine:

  store less, know more, reconstruct only what matters,
  spend compute where uncertainty is highest.

Architecture
------------

  User prompt
      ↓
  DifficultyEstimator  → ComputeTier (REFLEX | STANDARD | PRECISE | RECOVERY)
      ↓
  BlockScheduler       → active layer set + reconstruction fidelity
      ↓
  Tiered generate()    → tokens emitted
      ↓
  UncertaintyMonitor   → per-token entropy check
      ↓
  If entropy spikes    → scheduler escalates tier mid-generation
      ↓
  EvictionPolicy       → hot/cold tracking, cold blocks evicted

Four compute tiers
------------------

  REFLEX   — greetings, simple completions, boilerplate
  STANDARD — normal conversation and coding tasks
  PRECISE  — math, hard reasoning, code repair, long dependencies
  RECOVERY — confusion spikes, perplexity instability, contradictions

Public API
----------

  AdaptiveScheduler(model, tokenizer, block_registry)
      .generate(prompt, task_type, history) → str

  BlockRegistry
      .roles_for(layer_name) → set[BlockRole]
      .active_set_for(tier, task_type) → list[str]

  DifficultyEstimator
      .estimate(prompt, task_type, history) → ComputeTier

  UncertaintyMonitor
      .update(logits) → float          # per-token entropy
      .should_escalate(tier) → bool    # True when entropy spike detected
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


# ── Compute tiers ─────────────────────────────────────────────────────────────

class ComputeTier(Enum):
    REFLEX   = 1   # cheapest — greetings, trivial completions
    STANDARD = 2   # normal conversation and coding
    PRECISE  = 3   # math, hard reasoning, code repair
    RECOVERY = 4   # perplexity spike, contradiction, confusion


# ── Block roles ───────────────────────────────────────────────────────────────

class BlockRole(Enum):
    EMBEDDING    = auto()   # token embedding + positional
    SYNTAX       = auto()   # surface-level pattern completion
    WORLD        = auto()   # factual / world knowledge
    CODE         = auto()   # code structure, identifiers, types
    COHERENCE    = auto()   # long-range dependency tracking
    RESIDUAL     = auto()   # final residual + LM head


# ── Tier configuration ────────────────────────────────────────────────────────

@dataclass
class TierConfig:
    tier: ComputeTier
    # Which block roles are active at this tier
    active_roles: Set[BlockRole]
    # Reconstruction fidelity (0.0–1.0); maps to RFTMW keep_ratio
    reconstruction_fidelity: float
    # Max new tokens budget
    max_new_tokens: int
    # Temperature
    temperature: float
    # Repetition penalty
    repetition_penalty: float
    # Description for logging
    label: str


_TIER_CONFIGS: Dict[ComputeTier, TierConfig] = {
    ComputeTier.REFLEX: TierConfig(
        tier=ComputeTier.REFLEX,
        active_roles={BlockRole.EMBEDDING, BlockRole.SYNTAX, BlockRole.RESIDUAL},
        reconstruction_fidelity=0.20,
        max_new_tokens=24,
        temperature=0.5,
        repetition_penalty=1.1,
        label="REFLEX",
    ),
    ComputeTier.STANDARD: TierConfig(
        tier=ComputeTier.STANDARD,
        active_roles={
            BlockRole.EMBEDDING,
            BlockRole.SYNTAX,
            BlockRole.CODE,
            BlockRole.WORLD,
            BlockRole.RESIDUAL,
        },
        reconstruction_fidelity=0.40,
        max_new_tokens=256,
        temperature=0.7,
        repetition_penalty=1.15,
        label="STANDARD",
    ),
    ComputeTier.PRECISE: TierConfig(
        tier=ComputeTier.PRECISE,
        active_roles={
            BlockRole.EMBEDDING,
            BlockRole.SYNTAX,
            BlockRole.CODE,
            BlockRole.WORLD,
            BlockRole.COHERENCE,
            BlockRole.RESIDUAL,
        },
        reconstruction_fidelity=0.65,
        max_new_tokens=512,
        temperature=0.3,
        repetition_penalty=1.2,
        label="PRECISE",
    ),
    ComputeTier.RECOVERY: TierConfig(
        tier=ComputeTier.RECOVERY,
        active_roles=set(BlockRole),   # all roles active
        reconstruction_fidelity=0.90,
        max_new_tokens=512,
        temperature=0.2,
        repetition_penalty=1.3,
        label="RECOVERY",
    ),
}


def _cancel_requested(cancel_event: Any) -> bool:
    try:
        return bool(cancel_event is not None and cancel_event.is_set())
    except Exception:
        return False


def _build_stopping_criteria(cancel_event: Any):
    if cancel_event is None:
        return None
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception:
        return None

    class _CancelStoppingCriteria(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):  # type: ignore[override]
            return _cancel_requested(cancel_event)

    return StoppingCriteriaList([_CancelStoppingCriteria()])


# ── Block registry ─────────────────────────────────────────────────────────────

class BlockRegistry:
    """
    Maps transformer layer names to block roles.

    Role assignment is model-architecture-aware but falls back to a
    heuristic positional split for any model we haven't explicitly mapped.

    Usage::

        registry = BlockRegistry.from_model(model)
        active = registry.active_set_for(ComputeTier.STANDARD, TaskType.CODE)
    """

    def __init__(self, layer_roles: Dict[str, Set[BlockRole]]):
        self._layer_roles = layer_roles   # layer_name → roles

    @classmethod
    def from_named_parameters(
        cls,
        named_params: List[str],
        *,
        n_layers: Optional[int] = None,
    ) -> "BlockRegistry":
        """
        Build a registry from a list of parameter names.

        Heuristic split (when n_layers known):
          - first 25%  → SYNTAX-heavy
          - middle 50% → WORLD + CODE
          - last 25%   → COHERENCE + CODE

        Embedding and residual are always tagged explicitly.
        """
        layer_roles: Dict[str, Set[BlockRole]] = {}

        # Collect unique transformer block indices
        import re
        indices: Set[int] = set()
        for name in named_params:
            m = re.search(r'(?:layers?|blocks?|h)[\.\[](\d+)', name)
            if m:
                indices.add(int(m.group(1)))

        total = n_layers or (max(indices) + 1 if indices else 1)

        for name in named_params:
            roles: Set[BlockRole] = set()

            # Embeddings
            if any(tok in name for tok in ('embed', 'wte', 'wpe', 'position')):
                roles.add(BlockRole.EMBEDDING)

            # LM head / final norm
            if any(tok in name for tok in ('lm_head', 'ln_f', 'norm', 'final')):
                roles.add(BlockRole.RESIDUAL)

            # Transformer block role by depth
            m = re.search(r'(?:layers?|blocks?|h)[\.\[](\d+)', name)
            if m:
                idx = int(m.group(1))
                frac = idx / max(total - 1, 1)
                if frac <= 0.25:
                    roles.add(BlockRole.SYNTAX)
                elif frac <= 0.75:
                    roles.add(BlockRole.WORLD)
                    roles.add(BlockRole.CODE)
                else:
                    roles.add(BlockRole.COHERENCE)
                    roles.add(BlockRole.CODE)

            if roles:
                layer_roles[name] = roles

        return cls(layer_roles)

    @classmethod
    def from_model(cls, model: Any) -> "BlockRegistry":
        """Build registry from a loaded PyTorch model."""
        names = [name for name, _ in model.named_parameters()]
        # Try to detect n_layers from config
        n_layers = None
        cfg = getattr(model, 'config', None)
        if cfg is not None:
            for attr in ('num_hidden_layers', 'n_layer', 'num_layers'):
                v = getattr(cfg, attr, None)
                if v is not None:
                    n_layers = int(v)
                    break
        return cls.from_named_parameters(names, n_layers=n_layers)

    def roles_for(self, layer_name: str) -> Set[BlockRole]:
        return self._layer_roles.get(layer_name, set())

    def active_set_for(
        self,
        tier: ComputeTier,
        task_type: Optional[Any] = None,
    ) -> List[str]:
        """
        Return the list of layer names that should be active at the given tier.

        For RFTMW-backed models this drives which blocks get reconstructed.
        For standard dense models this is informational (all layers always run).
        """
        cfg = _TIER_CONFIGS[tier]
        active_roles = set(cfg.active_roles)

        # Task-specific role boosting
        if task_type is not None:
            task_str = str(task_type).lower()
            if 'code' in task_str:
                active_roles.add(BlockRole.CODE)
            if 'math' in task_str or 'reason' in task_str:
                active_roles.add(BlockRole.COHERENCE)

        result = []
        for name, roles in self._layer_roles.items():
            if roles & active_roles:
                result.append(name)
        return result

    def __len__(self) -> int:
        return len(self._layer_roles)


# ── Difficulty estimator ──────────────────────────────────────────────────────

class DifficultyEstimator:
    """
    Classifies a prompt into a ComputeTier before generation starts.

    Signals that feed the estimate:
      - prompt length (tokens/words)
      - task type from router
      - conversation history depth
      - structural complexity signals (code blocks, math symbols, backreferences)
    """

    # Hard tokens that push tier to PRECISE
    _PRECISE_SIGNALS = {
        'prove', 'proof', 'theorem', 'derive', 'refactor', 'debug', 'traceback',
        'error', 'exception', 'fix', 'optimize', 'complexity', 'algorithm',
        '∫', '∑', '∂', '∇', 'eigenvalue', 'matrix', 'tensor', 'gradient',
        'why does', 'explain how', 'step by step', 'walk me through',
    }

    # Trivial tokens that allow REFLEX
    _REFLEX_SIGNALS = {
        'hello', 'hi', 'hey', 'thanks', 'thank you', 'ok', 'okay',
        'yes', 'no', 'sure', 'got it', 'good morning', 'good night',
        'bye', 'goodbye',
    }

    def estimate(
        self,
        prompt: str,
        task_type: Optional[Any] = None,
        history: Optional[List[Tuple[str, str]]] = None,
    ) -> ComputeTier:
        low = prompt.lower().strip()
        word_count = len(low.split())
        history_depth = len(history) if history else 0

        # REFLEX: short greeting-class prompts
        if word_count <= 8 and any(sig in low for sig in self._REFLEX_SIGNALS):
            return ComputeTier.REFLEX

        # Boost for task type
        task_str = str(task_type).lower() if task_type else ''
        if any(t in task_str for t in ('math', 'reason', 'science')):
            base = ComputeTier.PRECISE
        elif 'code' in task_str:
            base = ComputeTier.STANDARD
        elif 'chat' in task_str:
            base = ComputeTier.STANDARD
        else:
            base = ComputeTier.STANDARD

        # Boost for precise signals
        if any(sig in low for sig in self._PRECISE_SIGNALS):
            base = ComputeTier.PRECISE

        # Long prompts or deep history suggest harder tasks
        if word_count > 200 or history_depth > 10:
            if base.value < ComputeTier.PRECISE.value:
                base = ComputeTier.PRECISE

        # Code blocks / math inline always trigger PRECISE
        if '```' in prompt or any(c in prompt for c in ('∫', '∑', '∂', '∇')):
            base = ComputeTier.PRECISE

        return base


# ── Per-token uncertainty monitor ─────────────────────────────────────────────

class UncertaintyMonitor:
    """
    Tracks per-token entropy from logits.

    Call .update(logits_1d) for each generated token.
    .should_escalate() returns True when the rolling entropy average
    crosses the escalation threshold for the current tier.

    Entropy = -sum(p * log2(p)) over the softmax distribution.
    """

    # Escalation thresholds per tier (entropy over vocab in bits)
    _ESCALATE_AT: Dict[ComputeTier, float] = {
        ComputeTier.REFLEX:   3.0,   # very low bar — escalate easily from reflex
        ComputeTier.STANDARD: 5.0,   # moderate
        ComputeTier.PRECISE:  7.5,   # high bar — already in precise mode
        ComputeTier.RECOVERY: 99.0,  # never escalate from recovery
    }

    def __init__(self, window: int = 8):
        self._window = window
        self._entropy_history: List[float] = []

    def update(self, logits_1d: "np.ndarray") -> float:
        """
        Compute softmax entropy from raw logits vector, record it.

        Returns the entropy value for this token.
        """
        # Softmax in log-space for numerical stability
        logits = np.asarray(logits_1d, dtype=np.float64)
        logits = logits - logits.max()
        exp = np.exp(logits)
        probs = exp / exp.sum()
        # Entropy
        probs_pos = probs[probs > 1e-12]
        entropy = float(-np.sum(probs_pos * np.log2(probs_pos)))
        self._entropy_history.append(entropy)
        if len(self._entropy_history) > self._window:
            self._entropy_history.pop(0)
        return entropy

    def rolling_entropy(self) -> float:
        if not self._entropy_history:
            return 0.0
        return float(np.mean(self._entropy_history))

    def should_escalate(self, current_tier: ComputeTier) -> bool:
        if len(self._entropy_history) < 3:
            return False
        threshold = self._ESCALATE_AT.get(current_tier, 99.0)
        return self.rolling_entropy() > threshold

    def reset(self) -> None:
        self._entropy_history.clear()


# ── Eviction policy ───────────────────────────────────────────────────────────

class EvictionPolicy:
    """
    Hot/cold block tracker.

    Every time a block is accessed, its heat increases.
    Every generation step, heat decays.
    .evict_candidates() returns block names below the cold threshold.
    """

    def __init__(self, decay: float = 0.85, cold_threshold: float = 0.05):
        self._heat: Dict[str, float] = {}
        self._decay = decay
        self._cold_threshold = cold_threshold

    def touch(self, block_names: List[str]) -> None:
        for name in block_names:
            self._heat[name] = min(1.0, self._heat.get(name, 0.0) + 0.4)

    def decay_step(self) -> None:
        for name in list(self._heat):
            self._heat[name] *= self._decay

    def evict_candidates(self) -> List[str]:
        return [n for n, h in self._heat.items() if h < self._cold_threshold]

    def heat(self, block_name: str) -> float:
        return self._heat.get(block_name, 0.0)


# ── Stats collector ───────────────────────────────────────────────────────────

@dataclass
class SchedulerStats:
    prompt: str = ""
    task_type: str = ""
    initial_tier: str = ""
    final_tier: str = ""
    escalations: int = 0
    input_tokens: int = 0
    tokens_generated: int = 0
    active_blocks: int = 0
    reconstruction_fidelity: float = 0.0
    rolling_entropy_final: float = 0.0
    latency_s: float = 0.0


# ── Adaptive scheduler ────────────────────────────────────────────────────────

class AdaptiveScheduler:
    """
    Adaptive memory-intelligent inference scheduler.

    Wraps a loaded HF model + tokenizer and applies the four-tier
    compute doctrine: estimate difficulty → activate blocks → generate →
    monitor uncertainty → escalate tier if needed → evict cold state.

    For standard dense models (no RFTMW):
        Block selection is *informational* — all layers always participate
        in the forward pass. The scheduler controls max_tokens, temperature,
        and repetition penalty according to the tier.

    For RFTMW-backed models (CompressedInferenceEngine):
        Block selection drives selective reconstruction. Only active-tier
        blocks are decompressed and materialized before each forward pass.

    Usage::

        from quantonium_os_src.engine.adaptive_scheduler import AdaptiveScheduler

        scheduler = AdaptiveScheduler(model, tokenizer)
        reply, stats = scheduler.generate(prompt, task_type=task_type, history=history)
        print(stats)
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        block_registry: Optional[BlockRegistry] = None,
        device: Optional[str] = None,
        entropy_window: int = 8,
        allow_escalation: bool = True,
        max_escalations: int = 2,
        storage: Optional[Any] = None,   # ResonanceStorage — enables selective reconstruction
    ):
        self._model = model
        self._tokenizer = tokenizer
        self._registry = block_registry or BlockRegistry.from_model(model)
        self._device = device or _infer_device(model)
        self._allow_escalation = allow_escalation
        self._max_escalations = max_escalations
        # ResonanceStorage: when present, selective block reconstruction is real.
        # When None, block selection is informational only (all dense params active).
        self._storage = storage

        self._difficulty = DifficultyEstimator()
        self._uncertainty = UncertaintyMonitor(window=entropy_window)
        self._eviction = EvictionPolicy()

    def generate(
        self,
        prompt: str,
        *,
        task_type: Optional[Any] = None,
        history: Optional[List[Tuple[str, str]]] = None,
        forced_tier: Optional[ComputeTier] = None,
        cancel_event: Any = None,
        max_new_tokens_cap: Optional[int] = None,
    ) -> Tuple[str, SchedulerStats]:
        """
        Generate a reply using adaptive tier dispatch.

        Returns (reply_text, SchedulerStats).
        """
        try:
            import torch
        except ImportError as e:
            raise RuntimeError("PyTorch required for AdaptiveScheduler.generate()") from e

        t0 = time.perf_counter()
        self._uncertainty.reset()

        if _cancel_requested(cancel_event):
            raise RuntimeError("Inference cancelled")

        # 1. Estimate difficulty
        tier = forced_tier or self._difficulty.estimate(prompt, task_type, history)
        initial_tier = tier
        cfg = _TIER_CONFIGS[tier]
        escalation_count = 0

        # 2. Determine active blocks
        active_blocks = self._registry.active_set_for(tier, task_type)
        self._eviction.touch(active_blocks)

        # 3. Build generation kwargs from tier config
        gen_kwargs = _tier_to_gen_kwargs(cfg, self._tokenizer)
        if max_new_tokens_cap is not None:
            gen_kwargs["max_new_tokens"] = min(
                int(gen_kwargs["max_new_tokens"]),
                int(max_new_tokens_cap),
            )

        # 5. Generate — with optional mid-generation tier escalation
        output_ids = None
        max_tries = self._max_escalations + 1
        prep_meta: Dict[str, Any] = {"input_tokens": 0}

        last_fidelity_used = 0.0
        _seen_tier_fidelity: Set[Tuple] = set()   # anti-thrash: (tier, fidelity) pairs tried

        for attempt in range(max_tries):
            if _cancel_requested(cancel_event):
                raise RuntimeError("Inference cancelled")
            cfg = _TIER_CONFIGS[tier]
            gen_kwargs = _tier_to_gen_kwargs(cfg, self._tokenizer)
            if max_new_tokens_cap is not None:
                gen_kwargs["max_new_tokens"] = min(
                    int(gen_kwargs["max_new_tokens"]),
                    int(max_new_tokens_cap),
                )
            from src.apps.transformers_runtime import prepare_generation_batch

            inputs, prep_meta = prepare_generation_batch(
                self._tokenizer,
                prompt,
                model=self._model,
                device=self._device,
                max_new_tokens=int(gen_kwargs["max_new_tokens"]),
            )
            input_ids = inputs["input_ids"]
            attention_mask = inputs.get("attention_mask")
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            gen_kwargs["max_new_tokens"] = int(prep_meta["max_new_tokens"])
            fidelity = cfg.reconstruction_fidelity

            # Anti-thrash: if we have already tried this exact (tier, fidelity)
            # combination, stop escalating — we are in a reconstruction loop.
            tier_key = (tier, round(fidelity, 2))
            if tier_key in _seen_tier_fidelity:
                break
            _seen_tier_fidelity.add(tier_key)
            last_fidelity_used = fidelity

            # ── Selective reconstruction (ResonanceStorage path) ──────────────
            # When ResonanceStorage is attached, activate only the blocks needed
            # for this tier.  For a dense model without storage this is a no-op.
            if self._storage is not None:
                resolved = self._storage._index.blocks_matching(active_blocks)
                n_activated = self._storage.activate_by_param_names(active_blocks, fidelity)
                self._storage.record_audit(
                    requested_param_names=list(active_blocks),
                    resolved_block_names=resolved,
                    newly_activated=[],  # simplified — full tracking in activate_blocks
                    evicted=[],
                    fidelity=fidelity,
                )

            with torch.no_grad():
                output = self._model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    **gen_kwargs,
                    output_scores=True,
                    return_dict_in_generate=True,
                    stopping_criteria=_build_stopping_criteria(cancel_event),
                )

            output_ids = output.sequences
            scores = output.scores  # tuple of (vocab_size,) tensors per step

            # 6. Feed scores to uncertainty monitor
            for score_t in scores:
                logits_np = score_t[0].cpu().numpy()
                self._uncertainty.update(logits_np)

            # 7. Check if we need to escalate.
            #
            # Anti-thrash rules:
            #   a) Never escalate beyond RECOVERY (tier.value < 4).
            #   b) Never escalate more than max_escalations times total.
            #   c) Don't escalate if we are already at RECOVERY fidelity (≥0.88).
            #      High entropy at max fidelity is genuine model uncertainty,
            #      not a reconstruction artifact — further escalation won't help.
            #   d) Don't escalate if the entropy spike appeared on the FIRST token
            #      (may be caused by partial-reconstruction startup, not real ambiguity).
            genuine_uncertainty = (
                self._allow_escalation
                and escalation_count < self._max_escalations
                and self._uncertainty.should_escalate(tier)
                and tier.value < ComputeTier.RECOVERY.value
                and fidelity < 0.88                      # rule (c)
                and len(self._uncertainty._entropy_history) >= 3  # rule (d)
            )

            if genuine_uncertainty:
                tier = ComputeTier(tier.value + 1)
                escalation_count += 1
                active_blocks = self._registry.active_set_for(tier, task_type)
                self._eviction.touch(active_blocks)
                continue

            break   # satisfied with this tier's output

        # 8. Decode
        n_input = input_ids.shape[-1]
        new_ids = output_ids[0][n_input:]
        reply = self._tokenizer.decode(new_ids, skip_special_tokens=True)

        # 9. Post-process: strip role markers
        for stop in ("<|user|>", "<|system|>", "<|assistant|>", "</s>"):
            idx = reply.find(stop)
            if idx >= 0:
                reply = reply[:idx]
        reply = reply.strip()

        # 10. Eviction: cold blocks back to spectral state.
        #     Always-on blocks are protected inside evict_cold — no extra guard needed here.
        if self._storage is not None:
            hot_block_set = set(self._storage._index.blocks_matching(active_blocks))
            evicted_count = self._storage.evict_cold(hot_set=hot_block_set)
            if evicted_count:
                import gc as _gc
                _gc.collect()
        self._eviction.decay_step()

        latency = time.perf_counter() - t0

        stats = SchedulerStats(
            prompt=prompt[:80],
            task_type=str(task_type),
            initial_tier=initial_tier.name,
            final_tier=tier.name,
            escalations=escalation_count,
            input_tokens=int(prep_meta.get("input_tokens", 0) or 0),
            tokens_generated=int(new_ids.shape[0]),
            active_blocks=len(active_blocks),
            reconstruction_fidelity=_TIER_CONFIGS[tier].reconstruction_fidelity,
            rolling_entropy_final=self._uncertainty.rolling_entropy(),
            latency_s=round(latency, 3),
        )

        return reply, stats

    def tier_for(
        self,
        prompt: str,
        task_type: Optional[Any] = None,
        history: Optional[List[Tuple[str, str]]] = None,
    ) -> ComputeTier:
        """Estimate the tier without generating — useful for pre-flight logging."""
        return self._difficulty.estimate(prompt, task_type, history)

    def active_blocks_for(
        self,
        tier: ComputeTier,
        task_type: Optional[Any] = None,
    ) -> List[str]:
        return self._registry.active_set_for(tier, task_type)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _infer_device(model: Any) -> str:
    try:
        p = next(model.parameters())
        return str(p.device)
    except Exception:
        return "cpu"


def _tier_to_gen_kwargs(cfg: TierConfig, tokenizer: Any) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "max_new_tokens": cfg.max_new_tokens,
        "temperature": cfg.temperature,
        "repetition_penalty": cfg.repetition_penalty,
        "do_sample": cfg.temperature > 0.0,
        "pad_token_id": getattr(tokenizer, 'eos_token_id', 0),
    }
    if cfg.tier in {ComputeTier.PRECISE, ComputeTier.RECOVERY}:
        kwargs["no_repeat_ngram_size"] = 4
    elif cfg.tier == ComputeTier.STANDARD:
        kwargs["no_repeat_ngram_size"] = 3
    return kwargs


# ── Module-level convenience ──────────────────────────────────────────────────

def build_scheduler(
    model: Any,
    tokenizer: Any,
    *,
    device: Optional[str] = None,
    storage: Optional[Any] = None,   # ResonanceStorage — enables real selective reconstruction
) -> AdaptiveScheduler:
    """
    Build an AdaptiveScheduler from a loaded model and tokenizer.

    When storage (ResonanceStorage) is provided, the scheduler performs
    real selective block reconstruction: only the layer groups needed for
    the current ComputeTier are materialized in the model's parameter buffers.

    When storage is None, block selection is informational — all dense
    parameters remain in RAM and the tier controls only budget/temperature.
    """
    registry = BlockRegistry.from_model(model)
    return AdaptiveScheduler(
        model,
        tokenizer,
        block_registry=registry,
        device=device,
        storage=storage,
    )
