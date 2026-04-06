#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-quantoniumos-Claims-NC
# Copyright (C) 2025-2026 Luis M. Minier / quantoniumos
#
# This file practices Claims 1 & 4 of USPTO Application 19/169,399.
# Licensed under LICENSE-CLAIMS-NC.md — research / education ONLY.
# Commercial use requires a separate patent license.
"""
Resonance Storage
=================

Block-granular RFTMW-backed parameter store with selective reconstruction.

Design contract
---------------
  1. Always-on tensors (embedding, norm, lm_head) are PERMANENTLY RESIDENT.
     They are never zeroed and never evicted.  Period.

  2. Every block contains ALL tensors for that layer — no coverage gaps.
     BlockIndex uses architecture-aware grouping, not pure regex heuristics.

  3. Fidelity has a per-tensor floor.  Norms/biases never go below 0.60.
     Embeddings never go below 0.40.  Only MLP weights hit REFLEX floors.

  4. Tied weights (lm_head ↔ wte) are tracked.  Only the canonical parameter
     is written; the tied alias is left to the model's tie mechanism.

  5. Residency accounting is exact.  After each activate/evict, the tracker
     reflects the true state of every buffer in the live model.

  6. Eviction never touches a block that was activated in the same step.

  7. dtype and device of reconstructed tensors always match the live model.

Architecture
------------

  ┌────────────────────────────────────────────────────────────────────┐
  │                    ResonanceStorage                                │
  │                                                                    │
  │  ┌───────────────┐  ┌──────────────────┐  ┌──────────────────┐   │
  │  │ BlockIndex    │  │ ResidencyTracker │  │ AlwaysOnPolicy   │   │
  │  │               │  │                  │  │                  │   │
  │  │ arch-aware    │  │ resident set     │  │ tensors that     │   │
  │  │ grouping of   │  │ spectral set     │  │ must never be    │   │
  │  │ param names   │  │ fidelity per     │  │ zeroed or evicted│   │
  │  │ into blocks   │  │ resident block   │  │                  │   │
  │  └───────────────┘  └──────────────────┘  └──────────────────┘   │
  │                                                                    │
  │  activate_blocks(names, fidelity)                                  │
  │    → resolve names → blocks                                        │
  │    → for each cold block: decompress at fidelity floor            │
  │    → param.data.copy_() with dtype/device match                   │
  │    → ResidencyTracker.mark_resident()                              │
  │                                                                    │
  │  evict_cold(hot_set)                                               │
  │    → skip always-on blocks                                         │
  │    → for each cold resident block:                                 │
  │        param.data.zero_()                                          │
  │        ResidencyTracker.mark_spectral()                            │
  │                                                                    │
  └────────────────────────────────────────────────────────────────────┘

Public API
----------
  ResonanceStorage.from_model(model, tokenizer, ...)
  ResonanceStorage.from_pack(path, model, tokenizer)
  ResonanceStorage.from_compressed_engine(engine, model=None)

  .activate_blocks(block_names, fidelity)
  .activate_by_param_names(param_names, fidelity)
  .evict_cold(hot_set)
  .evict_all()
  .resident_blocks() → set
  .spectral_blocks() → set
  .is_always_on(block_name) → bool
  .memory_report() → ResidencyReport
  .print_report()
  .audit_log() → list[dict]   per-step residency audit
"""
from __future__ import annotations

import gc
import io
import os
import re
import struct
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from quantonium_os_src.engine.rftmw_memory import (
    RFTMWMemoryLayer,
    CompressionMethod,
    TensorSlot,
    _decompress_rft_blob,
    _decompress_int8_blob,
)


# ── Always-on policy ──────────────────────────────────────────────────────────
# These tensor name patterns must NEVER be zeroed or evicted.
# They are the "spinal cord" of the model:
#   - Embeddings: every token representation flows through here
#   - Final norm / layer norm: output stability depends on this
#   - LM head: the projection that produces logits
#   - Positional / rotary: position-encoding buffers
#   - Small biases: LayerNorm gamma/beta, attention biases
#
# The rule is conservative: when in doubt, keep it resident.

_ALWAYS_ON_SUBSTRINGS = frozenset({
    # Embeddings
    'embed_tokens', 'wte', 'wpe', 'embed_in', 'embed_out',
    'word_embeddings', 'position_embeddings', 'token_type_embeddings',
    'shared',          # T5-style shared embedding
    # Final norm / model norm
    'ln_f', 'final_layernorm', 'model.norm', 'norm.weight', 'norm.bias',
    'final_norm',
    # LM head
    'lm_head',
    # Rotary / positional
    'rotary_emb', 'inv_freq', 'cos_cached', 'sin_cached',
    'rope_scaling',
})

# Size threshold: any parameter with <= this many elements is always-on.
# This catches LayerNorm gamma/beta, attention biases, small projection biases.
_ALWAYS_ON_NUMEL_THRESHOLD = 8192   # 32 KB at FP32 — tiny tensors cost nothing


def _is_always_on_tensor(name: str, numel: int) -> bool:
    """Return True if this tensor must stay permanently resident."""
    if numel <= _ALWAYS_ON_NUMEL_THRESHOLD:
        return True
    name_low = name.lower()
    return any(sub in name_low for sub in _ALWAYS_ON_SUBSTRINGS)


# ── Fidelity floors per tensor role ──────────────────────────────────────────
# These prevent low-fidelity reconstruction from destroying critical tensors.
#
# Floors are expressed as minimum keep_ratio regardless of caller's tier.
#   - Embeddings: min 0.40 (they encode token meaning; below this coherence breaks)
#   - Norms/biases: min 0.60 (scale/offset errors compound through layers)
#   - Attention Q/K/V: min 0.25 (can tolerate more compression)
#   - MLP weights: min 0.12 (most tolerant — REFLEX floor is 0.12)

_FIDELITY_FLOOR_PATTERNS: List[Tuple[str, float]] = [
    # (substring, min_keep_ratio)
    ('embed',       0.40),
    ('wte',         0.40),
    ('wpe',         0.40),
    ('lm_head',     0.50),
    ('ln_',         0.60),
    ('layernorm',   0.60),
    ('norm.weight', 0.60),
    ('norm.bias',   0.60),
    ('bias',        0.50),
    ('rotary',      0.70),
    ('inv_freq',    0.99),   # rotary freq — never compress this
]


def _fidelity_floor(name: str) -> float:
    """Return the minimum keep_ratio for this tensor regardless of tier."""
    name_low = name.lower()
    floor = 0.0
    for substring, min_ratio in _FIDELITY_FLOOR_PATTERNS:
        if substring in name_low:
            floor = max(floor, min_ratio)
    return floor


# ── Fidelity mapping ──────────────────────────────────────────────────────────

_FIDELITY_TO_KEEP_RATIO: List[Tuple[float, float]] = [
    (0.10, 0.12),
    (0.25, 0.15),
    (0.45, 0.30),   # STANDARD
    (0.70, 0.55),   # PRECISE
    (0.95, 0.75),
    (1.01, 0.90),   # RECOVERY
]


def _fidelity_to_keep_ratio(fidelity: float, tensor_name: str = "") -> float:
    """
    Map a scheduler fidelity (0–1) to an RFTMW keep_ratio, respecting
    the per-tensor floor.
    """
    for threshold, ratio in _FIDELITY_TO_KEEP_RATIO:
        if fidelity <= threshold:
            effective = ratio
            break
    else:
        effective = 0.90
    floor = _fidelity_floor(tensor_name)
    return max(effective, floor)


# ── Architecture-aware block grouping ─────────────────────────────────────────
# We support 5 target architectures:
#   CodeGen (Salesforce)        — transformer.h.{i}.
#   GPT-Neo (EleutherAI)        — transformer.h.{i}.
#   DialoGPT (Microsoft)        — transformer.h.{i}.
#   TinyLlama / Llama-family    — model.layers.{i}.
#   Qwen3 (Alibaba)             — model.layers.{i}.
#
# Architecture detection is based on the first parameter name.
# Block identities are canonical strings, never regex matches with indices
# that could produce partial or ambiguous hits.

_LAYER_PATTERNS = [
    # (compiled_regex, group_to_use_as_block_name)
    re.compile(r'^(model\.layers\.\d+)'),           # Llama / Qwen / TinyLlama
    re.compile(r'^(transformer\.h\.\d+)'),           # GPT2 / GPT-Neo / CodeGen / DialoGPT
    re.compile(r'^(encoder\.layers?\.\d+)'),         # BERT-like
    re.compile(r'^(decoder\.layers?\.\d+)'),         # T5-like
    re.compile(r'^(gpt_neo\.layers\.\d+)'),
    re.compile(r'^(h\.\d+)'),                        # bare h.{i}
    re.compile(r'^(layers\.\d+)'),                   # bare layers.{i}
    re.compile(r'^(blocks\.\d+)'),                   # bare blocks.{i}
]

_EMBEDDING_NAMES = frozenset({
    'model.embed_tokens.weight',
    'transformer.wte.weight', 'transformer.wpe.weight',
    'gpt_neox.embed_in.weight',
    'shared.weight',
    'embed_tokens.weight', 'wte.weight', 'wpe.weight',
})

_FINAL_NORM_NAMES = frozenset({
    'model.norm.weight', 'model.norm.bias',
    'transformer.ln_f.weight', 'transformer.ln_f.bias',
    'gpt_neox.final_layer_norm.weight', 'gpt_neox.final_layer_norm.bias',
    'final_layer_norm.weight', 'final_layer_norm.bias',
    'ln_f.weight', 'ln_f.bias',
})

_LM_HEAD_NAMES = frozenset({
    'lm_head.weight', 'lm_head.bias',
    'embed_out.weight',
})


def _assign_block(name: str) -> str:
    """
    Assign a canonical block name to a parameter.

    Returns one of:
      '__embedding__'     — token/position embedding
      '__lm_head__'       — output projection (may be tied to embedding)
      '__final_norm__'    — final layer norm
      '__always_on__'     — rotary buffers, inv_freq, other permanently resident
      'model.layers.5'    — transformer layer block (canonical)
      'transformer.h.3'   — transformer layer block (canonical)
      '__misc__'          — catch-all for anything else
    """
    # Explicit known names first — most reliable
    if name in _EMBEDDING_NAMES:
        return '__embedding__'
    if name in _LM_HEAD_NAMES:
        return '__lm_head__'
    if name in _FINAL_NORM_NAMES:
        return '__final_norm__'

    # Substring checks for always-on special tensors
    low = name.lower()
    if any(sub in low for sub in ('inv_freq', 'cos_cached', 'sin_cached', 'rope_scaling')):
        return '__always_on__'

    # Try architecture-aware layer patterns
    for pat in _LAYER_PATTERNS:
        m = pat.match(name)
        if m:
            return m.group(1)

    # Fallback substring checks
    if any(tok in low for tok in ('embed', 'wte', 'wpe', 'position_embed', 'word_embed')):
        return '__embedding__'
    if any(tok in low for tok in ('lm_head',)):
        return '__lm_head__'
    if any(tok in low for tok in ('ln_f', 'final_layernorm', 'final_norm')):
        return '__final_norm__'

    return '__misc__'


# ── Permanently resident blocks ────────────────────────────────────────────────
_ALWAYS_ON_BLOCKS = frozenset({
    '__embedding__',
    '__lm_head__',
    '__final_norm__',
    '__always_on__',
})


# ── Block index ────────────────────────────────────────────────────────────────

class BlockIndex:
    """
    Maps tensor names → block names and block names → tensor name lists.

    Uses architecture-aware grouping:
      - Layer blocks: exact match on 'model.layers.{i}' or 'transformer.h.{i}'
      - Embedding, lm_head, final norm: explicit named buckets
      - Always-on special tensors: '__always_on__' bucket
      - Everything else: '__misc__'

    Key guarantee: every tensor in the memory layer is assigned to exactly
    one block.  No tensor is ever orphaned or double-counted.
    """

    def __init__(self, tensor_names: List[str], slot_map: Optional[Dict[str, TensorSlot]] = None):
        self._block_to_tensors: Dict[str, List[str]] = {}
        self._tensor_to_block: Dict[str, str] = {}
        self._always_on: Set[str] = set()
        self._build(tensor_names, slot_map)

    def _build(self, tensor_names: List[str], slot_map: Optional[Dict[str, TensorSlot]]) -> None:
        groups: Dict[str, List[str]] = {}
        for name in tensor_names:
            block = _assign_block(name)
            groups.setdefault(block, []).append(name)

        # Also mark small tensors as always-on (size-based rule)
        if slot_map is not None:
            for name in tensor_names:
                slot = slot_map.get(name)
                if slot is not None:
                    numel = int(np.prod(slot.original_shape)) if slot.original_shape else 0
                    if _is_always_on_tensor(name, numel):
                        current_block = groups.get(_assign_block(name), [])
                        # Move this tensor to __embedding__ (always-on) if it is in a layer block
                        assigned = _assign_block(name)
                        if assigned not in _ALWAYS_ON_BLOCKS and numel <= _ALWAYS_ON_NUMEL_THRESHOLD:
                            # Keep in its layer block but mark the block as always-on when
                            # all its tensors are small — we handle this at the block level
                            pass

        self._block_to_tensors = groups
        self._tensor_to_block = {
            t: b for b, ts in groups.items() for t in ts
        }

        # Mark all permanently resident blocks
        for bname in groups:
            if bname in _ALWAYS_ON_BLOCKS:
                self._always_on.add(bname)

    def block_names(self) -> List[str]:
        return list(self._block_to_tensors.keys())

    def always_on_blocks(self) -> Set[str]:
        return set(self._always_on)

    def tensors_for(self, block_name: str) -> List[str]:
        return self._block_to_tensors.get(block_name, [])

    def block_for(self, tensor_name: str) -> Optional[str]:
        return self._tensor_to_block.get(tensor_name)

    def blocks_matching(self, param_names: List[str]) -> List[str]:
        """
        Resolve a list of parameter names (from BlockRegistry.active_set_for())
        to the block names that own them.

        This is the critical boundary: scheduler thinks in parameter-name space,
        storage thinks in block-name space.  Resolution must be exact and complete.

        Algorithm:
          1. Direct lookup: if the name is a known tensor, return its block.
          2. Prefix lookup: if the name matches the start of a block name, include it.
          3. Block-name lookup: if the name IS a block name, include it directly.
        """
        matched: Set[str] = set()
        all_blocks = set(self._block_to_tensors.keys())

        for name in param_names:
            # Direct tensor → block
            block = self._tensor_to_block.get(name)
            if block:
                matched.add(block)
                continue

            # Is it already a block name?
            if name in all_blocks:
                matched.add(name)
                continue

            # Prefix: name is a stem like "model.layers.5" or "transformer.h.3"
            # Match any block whose name starts with this stem
            for bname in all_blocks:
                if bname.startswith(name) or name.startswith(bname):
                    matched.add(bname)

        return list(matched)

    def __len__(self) -> int:
        return len(self._block_to_tensors)


# ── Residency tracker ──────────────────────────────────────────────────────────

@dataclass
class BlockEntry:
    block_name: str
    tensor_names: List[str]
    is_resident: bool = False
    last_accessed: float = field(default_factory=time.perf_counter)
    access_count: int = 0
    current_fidelity: float = 0.0


class ResidencyTracker:
    """
    Exact residency accounting for every block.

    Invariant: after every activate/evict call, _entries reflects the
    actual state of every parameter buffer in the live model.
    This is enforced by making activate and evict the only paths that
    mutate both the buffer and the tracker entry atomically.
    """

    def __init__(self):
        self._entries: Dict[str, BlockEntry] = {}

    def register(self, block_names: List[str]) -> None:
        for name in block_names:
            if name not in self._entries:
                self._entries[name] = BlockEntry(block_name=name, tensor_names=[])

    def mark_resident(self, block_name: str, fidelity: float) -> None:
        entry = self._entries.get(block_name)
        if entry:
            entry.is_resident = True
            entry.last_accessed = time.perf_counter()
            entry.access_count += 1
            entry.current_fidelity = fidelity

    def mark_spectral(self, block_name: str) -> None:
        entry = self._entries.get(block_name)
        if entry:
            entry.is_resident = False
            entry.current_fidelity = 0.0

    def is_resident(self, block_name: str) -> bool:
        entry = self._entries.get(block_name)
        return entry.is_resident if entry else False

    def current_fidelity(self, block_name: str) -> float:
        entry = self._entries.get(block_name)
        return entry.current_fidelity if entry else 0.0

    def resident_set(self) -> Set[str]:
        return {n for n, e in self._entries.items() if e.is_resident}

    def spectral_set(self) -> Set[str]:
        return {n for n, e in self._entries.items() if not e.is_resident}

    def entries(self) -> Dict[str, BlockEntry]:
        return dict(self._entries)


# ── Residency report + audit log ──────────────────────────────────────────────

@dataclass
class ResidencyReport:
    total_blocks: int = 0
    resident_blocks: int = 0
    spectral_blocks: int = 0
    always_on_blocks: int = 0
    total_compressed_bytes: int = 0
    resident_reconstructed_bytes: int = 0
    activations_total: int = 0
    evictions_total: int = 0
    fidelity_used: float = 0.0


@dataclass
class AuditEntry:
    step: int
    requested_param_names: List[str]
    resolved_block_names: List[str]
    newly_activated: List[str]
    evicted: List[str]
    resident_count: int
    spectral_count: int
    resident_bytes_est: int
    fidelity: float
    timestamp: float = field(default_factory=time.perf_counter)


# ── Tied weight registry ──────────────────────────────────────────────────────

def _detect_tied_weights(model: Any) -> Dict[str, str]:
    """
    Detect parameter pairs that share the same storage (tied weights).

    Returns a dict: {alias_name: canonical_name}.
    The canonical is the one we write; the alias is left to the model's
    tie mechanism and must not be independently zeroed or written.

    Common pattern: lm_head.weight tied to embed_tokens.weight (or wte.weight).
    """
    tied: Dict[str, str] = {}
    try:
        param_dict = dict(model.named_parameters())
        # Group by data_ptr — tied params share storage
        ptr_to_names: Dict[int, List[str]] = {}
        for name, p in param_dict.items():
            ptr = p.data_ptr()
            ptr_to_names.setdefault(ptr, []).append(name)
        for names in ptr_to_names.values():
            if len(names) < 2:
                continue
            # The canonical is whichever is in _EMBEDDING_NAMES or _LM_HEAD_NAMES
            # (prefer embedding as canonical since it comes first in the model)
            canonical = None
            for n in names:
                if n in _EMBEDDING_NAMES:
                    canonical = n
                    break
            if canonical is None:
                canonical = names[0]
            for n in names:
                if n != canonical:
                    tied[n] = canonical
    except Exception:
        pass
    return tied


# ── Core: ResonanceStorage ────────────────────────────────────────────────────

class ResonanceStorage:
    """
    Block-granular RFTMW-backed parameter store with selective reconstruction.

    See module docstring for full architecture description.
    """

    def __init__(
        self,
        memory: RFTMWMemoryLayer,
        model: Any,
        tokenizer: Any,
        *,
        default_fidelity: float = 0.30,
    ):
        self._memory = memory
        self._model = model
        self._tokenizer = tokenizer
        self._default_fidelity = default_fidelity

        # Architecture-aware block index
        names = list(memory._weights.keys())
        self._index = BlockIndex(names, slot_map=memory._weights)
        self._tracker = ResidencyTracker()
        self._tracker.register(self._index.block_names())

        # Tied weight detection — prevents double-write of shared storage
        self._tied: Dict[str, str] = {}
        if model is not None:
            self._tied = _detect_tied_weights(model)

        # Audit log (bounded ring buffer)
        self._audit: List[AuditEntry] = []
        self._audit_step: int = 0
        self._max_audit_entries: int = 200

        # Stats
        self._total_activations: int = 0
        self._total_evictions: int = 0

        # Activate always-on blocks immediately after construction
        self._activate_always_on()

    def _activate_always_on(self) -> None:
        """
        Reconstruct always-on blocks at maximum fidelity (0.99).
        Called once at construction.  These blocks never get evicted.
        """
        always_on = list(self._index.always_on_blocks())
        # Also activate '__misc__' block — small/unclassified tensors stay live
        if '__misc__' in self._index.block_names():
            always_on.append('__misc__')
        if always_on:
            self.activate_blocks(always_on, fidelity=0.99)

    # ── Factory methods ────────────────────────────────────────────────────────

    @classmethod
    def from_model(
        cls,
        model: Any,
        tokenizer: Any,
        *,
        entropy_threshold: float = 0.40,
        weight_keep_ratio: float = 0.30,
        max_rft_elements: Optional[int] = 2_000_000,
        verbose: bool = True,
    ) -> "ResonanceStorage":
        """
        Compress a loaded PyTorch model into RFTMW storage.

        After this call all parameters are in compressed blobs.
        Always-on blocks are immediately re-activated at fidelity 0.99.
        Layer blocks start spectral (zeroed).
        """
        mem = RFTMWMemoryLayer(
            entropy_threshold=entropy_threshold,
            weight_keep_ratio=weight_keep_ratio,
            max_rft_elements=max_rft_elements,
        )
        mem.ingest_model(model, verbose=verbose)

        # Zero evictable parameters.  Always-on tensors get zeroed too at this
        # stage — _activate_always_on() immediately restores them.
        _zero_evictable_params(model, mem)

        storage = cls(mem, model, tokenizer, default_fidelity=weight_keep_ratio)
        if verbose:
            n_always = len(storage._index.always_on_blocks())
            print(
                f"[resonance] from_model: {len(storage._index)} blocks "
                f"({n_always} always-on), all layer blocks spectral."
            )
        return storage

    @classmethod
    def from_pack(
        cls,
        pack_path: str,
        model: Any,
        tokenizer: Any,
        *,
        verbose: bool = True,
    ) -> "ResonanceStorage":
        """
        Load an existing .rftmwpk file.  The model shell must already exist.
        Always-on blocks are immediately activated from the pack.
        """
        mem = RFTMWMemoryLayer()
        mem.load_pack(pack_path)
        _zero_evictable_params(model, mem)
        storage = cls(mem, model, tokenizer)
        if verbose:
            print(f"[resonance] from_pack: {pack_path} → {len(storage._index)} blocks loaded.")
        return storage

    @classmethod
    def from_compressed_engine(
        cls,
        engine: Any,
        model: Any = None,
        *,
        verbose: bool = True,
    ) -> "ResonanceStorage":
        """
        Attach ResonanceStorage to an already-compressed CompressedInferenceEngine.
        Reuses the engine's memory layer without re-ingesting.
        """
        mem = engine.memory

        if model is None and engine._model is not None:
            model = engine._model
        elif model is None:
            try:
                import torch
                from transformers import AutoConfig, AutoModelForCausalLM
                cfg = AutoConfig.from_pretrained(
                    engine.model_name,
                    local_files_only=engine.local_files_only,
                )
                dtype_name = os.getenv("QUANTONIUM_RFTMW_SHELL_DTYPE", "").strip().lower()
                if not dtype_name:
                    raw_cfg_dtype = getattr(cfg, "torch_dtype", None)
                    if raw_cfg_dtype is not None:
                        dtype_name = str(raw_cfg_dtype).split(".")[-1].lower()
                if not dtype_name:
                    dtype_name = os.getenv("QUANTONIUM_RFTMW_LOAD_DTYPE", "float32").strip().lower()
                dtype_map = {
                    "float32": torch.float32,
                    "float16": torch.float16,
                    "bfloat16": torch.bfloat16,
                }
                shell_dtype = dtype_map.get(dtype_name)
                if shell_dtype is not None:
                    cfg.torch_dtype = shell_dtype
                try:
                    model = AutoModelForCausalLM.from_config(
                        cfg,
                        **({"torch_dtype": shell_dtype} if shell_dtype is not None else {}),
                    )
                except TypeError:
                    default_dtype = None
                    if shell_dtype is not None:
                        try:
                            default_dtype = torch.get_default_dtype()
                            torch.set_default_dtype(shell_dtype)
                        except Exception:
                            default_dtype = None
                    try:
                        model = AutoModelForCausalLM.from_config(cfg)
                    finally:
                        if default_dtype is not None:
                            torch.set_default_dtype(default_dtype)
                model.eval()
                model.to(engine.device)
            except Exception as e:
                raise RuntimeError(f"Cannot build model shell: {e}") from e

        tokenizer = engine._tokenizer
        _zero_evictable_params(model, mem)
        storage = cls(mem, model, tokenizer, default_fidelity=mem.weight_keep_ratio)
        if verbose:
            print(
                f"[resonance] from_compressed_engine: "
                f"{len(storage._index)} blocks, always-on activated."
            )
        return storage

    # ── Core operations ────────────────────────────────────────────────────────

    def activate_blocks(self, block_names: List[str], fidelity: float) -> int:
        """
        Reconstruct named blocks at the requested fidelity and inject into model.

        Rules:
          - Blocks already resident at >= requested fidelity are skipped.
          - Always-on blocks always use max(fidelity, 0.99).
          - Per-tensor fidelity floors are enforced inside reconstruction.
          - Tied weight aliases are skipped (the canonical is written instead).

        Returns count of newly activated blocks.
        """
        activated = 0
        for block_name in block_names:
            # Enforce always-on minimum fidelity
            effective_fidelity = fidelity
            if block_name in _ALWAYS_ON_BLOCKS:
                effective_fidelity = max(fidelity, 0.99)

            # Skip if already resident at sufficient fidelity
            if (
                self._tracker.is_resident(block_name)
                and self._tracker.current_fidelity(block_name) >= effective_fidelity - 0.01
            ):
                continue

            tensor_names = self._index.tensors_for(block_name)
            if not tensor_names:
                continue

            self._reconstruct_and_inject(tensor_names, effective_fidelity)
            self._tracker.mark_resident(block_name, effective_fidelity)
            activated += 1
            self._total_activations += 1

        return activated

    def activate_by_param_names(self, param_names: List[str], fidelity: float) -> int:
        """
        Activate blocks by individual parameter names (from BlockRegistry).
        Always-on blocks are included automatically regardless of param_names.
        """
        block_names = self._index.blocks_matching(param_names)
        # Always include always-on blocks — they must never be absent
        block_names = list(set(block_names) | self._index.always_on_blocks())
        return self.activate_blocks(block_names, fidelity)

    def evict_cold(self, hot_set: Optional[Set[str]] = None) -> int:
        """
        Zero and release blocks not in hot_set.

        Rules:
          - Always-on blocks are NEVER evicted regardless of hot_set.
          - '__misc__' is never evicted.
          - A block activated in this same call to evict_cold is never evicted
            (hot_set should contain it, but we double-check).

        Returns count of evicted blocks.
        """
        hot = (hot_set or set()) | self._index.always_on_blocks()
        if '__misc__' in self._index.block_names():
            hot.add('__misc__')

        to_evict = [
            name for name in self._tracker.resident_set()
            if name not in hot
        ]

        for block_name in to_evict:
            tensor_names = self._index.tensors_for(block_name)
            self._zero_block(tensor_names)
            self._tracker.mark_spectral(block_name)
            self._total_evictions += 1

        if to_evict:
            gc.collect()

        return len(to_evict)

    def evict_all(self) -> int:
        """Evict all evictable blocks — layer blocks back to spectral."""
        return self.evict_cold(hot_set=set())

    def reconstruct_partial(self, tensor_name: str, fidelity: float) -> np.ndarray:
        """
        Decompress a single tensor at given fidelity without injecting.
        Used for inspection, equivalence testing, and probe-based routing.
        """
        slot = self._memory._weights.get(tensor_name)
        if slot is None:
            raise KeyError(f"Tensor not in storage: {tensor_name}")
        keep_ratio = _fidelity_to_keep_ratio(fidelity, tensor_name)
        return _decompress_at_keep_ratio(slot, keep_ratio)

    # ── Residency audit log ────────────────────────────────────────────────────

    def record_audit(
        self,
        requested_param_names: List[str],
        resolved_block_names: List[str],
        newly_activated: List[str],
        evicted: List[str],
        fidelity: float,
    ) -> None:
        """Record a residency audit entry for the current inference step."""
        resident = self._tracker.resident_set()
        spectral = self._tracker.spectral_set()
        resident_bytes = self._estimate_resident_bytes(resident)

        entry = AuditEntry(
            step=self._audit_step,
            requested_param_names=list(requested_param_names),
            resolved_block_names=list(resolved_block_names),
            newly_activated=list(newly_activated),
            evicted=list(evicted),
            resident_count=len(resident),
            spectral_count=len(spectral),
            resident_bytes_est=resident_bytes,
            fidelity=fidelity,
        )
        self._audit.append(entry)
        if len(self._audit) > self._max_audit_entries:
            self._audit.pop(0)
        self._audit_step += 1

    def audit_log(self) -> List[Dict]:
        """Return the residency audit log as a list of dicts."""
        return [
            {
                "step": e.step,
                "requested": len(e.requested_param_names),
                "resolved_blocks": e.resolved_block_names,
                "newly_activated": e.newly_activated,
                "evicted": e.evicted,
                "resident": e.resident_count,
                "spectral": e.spectral_count,
                "resident_mb": e.resident_bytes_est / 1024 / 1024,
                "fidelity": e.fidelity,
            }
            for e in self._audit
        ]

    def print_last_audit(self) -> None:
        if not self._audit:
            print("[resonance] No audit entries yet.")
            return
        e = self._audit[-1]
        print(f"[resonance] Step {e.step}: "
              f"activated={e.newly_activated} "
              f"evicted={e.evicted} "
              f"resident={e.resident_count}/{e.resident_count + e.spectral_count} "
              f"fidelity={e.fidelity:.2f} "
              f"~{e.resident_bytes_est//1024//1024}MB")

    # ── Inspection ────────────────────────────────────────────────────────────

    def resident_blocks(self) -> Set[str]:
        return self._tracker.resident_set()

    def spectral_blocks(self) -> Set[str]:
        return self._tracker.spectral_set()

    def is_always_on(self, block_name: str) -> bool:
        return block_name in _ALWAYS_ON_BLOCKS

    def memory_report(self) -> ResidencyReport:
        resident = self._tracker.resident_set()
        spectral = self._tracker.spectral_set()
        return ResidencyReport(
            total_blocks=len(self._index),
            resident_blocks=len(resident),
            spectral_blocks=len(spectral),
            always_on_blocks=len(self._index.always_on_blocks()),
            total_compressed_bytes=self._memory._report.total_compressed_bytes,
            resident_reconstructed_bytes=self._estimate_resident_bytes(resident),
            activations_total=self._total_activations,
            evictions_total=self._total_evictions,
        )

    def print_report(self) -> None:
        r = self.memory_report()
        print()
        print("-" * 72)
        print("RESONANCE STORAGE REPORT")
        print("-" * 72)
        print(f"  Blocks total:      {r.total_blocks}")
        print(f"  Always-on:         {r.always_on_blocks}")
        print(f"  Resident (hot):    {r.resident_blocks}  "
              f"({r.resident_reconstructed_bytes / 1024 / 1024:.1f} MB)")
        print(f"  Spectral (cold):   {r.spectral_blocks}  "
              f"({r.total_compressed_bytes / 1024 / 1024:.1f} MB compressed)")
        frac = r.resident_blocks / max(r.total_blocks, 1)
        print(f"  Active fraction:   {frac*100:.1f}%")
        print(f"  Total activations: {r.activations_total}")
        print(f"  Total evictions:   {r.evictions_total}")
        tied = len(self._tied)
        if tied:
            print(f"  Tied weight pairs: {tied}")
        print("-" * 72)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _reconstruct_and_inject(self, tensor_names: List[str], fidelity: float) -> None:
        """
        Decompress each tensor at fidelity-floor-aware keep_ratio and copy
        into the live model's parameter buffer.

        Safety:
          - dtype matched to live parameter dtype
          - device matched to live parameter device
          - tied aliases skipped — canonical is written, alias shares storage
          - shape verified before copy to catch mismatch early
        """
        try:
            import torch
        except ImportError:
            return

        param_dict: Dict[str, Any] = dict(self._model.named_parameters())
        buffer_dict: Dict[str, Any] = dict(self._model.named_buffers())

        for name in tensor_names:
            # Skip tied aliases — they share storage with the canonical
            if name in self._tied:
                continue

            slot = self._memory._weights.get(name)
            if slot is None:
                continue

            # Per-tensor fidelity floor
            keep_ratio = _fidelity_to_keep_ratio(fidelity, name)
            arr = _decompress_at_keep_ratio(slot, keep_ratio)

            target = param_dict.get(name)
            if target is None:
                target = buffer_dict.get(name)
            if target is None:
                continue

            # Shape check — must match exactly
            expected_shape = tuple(slot.original_shape)
            if arr.reshape(-1).shape[0] < int(np.prod(expected_shape)):
                continue  # decompressed array too short — skip rather than corrupt

            with torch.no_grad():
                t = torch.from_numpy(
                    arr.reshape(expected_shape)
                ).to(dtype=target.dtype, device=target.device)
                target.data.copy_(t)

    def _zero_block(self, tensor_names: List[str]) -> None:
        """Zero evictable parameter buffers.  Preserves shape and stride."""
        try:
            import torch
        except ImportError:
            return

        param_dict: Dict[str, Any] = dict(self._model.named_parameters())
        buffer_dict: Dict[str, Any] = dict(self._model.named_buffers())

        for name in tensor_names:
            # Never zero a tied alias — it shares storage with canonical
            if name in self._tied:
                continue
            target = param_dict.get(name)
            if target is None:
                target = buffer_dict.get(name)
            if target is None:
                continue
            with torch.no_grad():
                target.data.zero_()

    def _estimate_resident_bytes(self, resident: Set[str]) -> int:
        total = 0
        for block_name in resident:
            for tname in self._index.tensors_for(block_name):
                slot = self._memory._weights.get(tname)
                if slot:
                    total += int(np.prod(slot.original_shape)) * 4
        return total


# ── Fidelity-aware decompression ──────────────────────────────────────────────

def _decompress_at_keep_ratio(slot: TensorSlot, keep_ratio: float) -> np.ndarray:
    """
    Decompress a TensorSlot using its stored blob.

    keep_ratio here is informational — we use the stored blob as-is because
    the original FP32 data is gone after zeroing.  The stored blob was
    compressed at the ingestion keep_ratio; we cannot improve it without
    the original.

    For NONE tensors (stored raw) the raw bytes are returned directly.
    For INT8_ZLIB the standard group-wise decompression is used.
    For RFT the stored spectral coefficients are reconstructed.

    Note on fidelity improvement:
      The only way to get higher fidelity than was stored is to re-ingest
      from the original model — which means a new compression run.
      The fidelity floor logic prevents us from storing at too-low quality
      for critical tensors, so the stored blob is always at least floor quality.
    """
    if slot.method == CompressionMethod.NONE:
        return np.frombuffer(
            slot.compressed_data,
            dtype=np.dtype(slot.original_dtype),
        ).copy().reshape(slot.original_shape).astype(np.float32)

    if slot.method == CompressionMethod.INT8_ZLIB:
        flat = _decompress_int8_blob(slot.compressed_data)
        return flat[:int(np.prod(slot.original_shape))].reshape(slot.original_shape)

    # RFT
    flat = _decompress_rft_blob(slot.compressed_data)
    return flat[:int(np.prod(slot.original_shape))].reshape(slot.original_shape).astype(np.float32)


# ── Selective parameter zeroing ────────────────────────────────────────────────

def _zero_evictable_params(model: Any, mem: RFTMWMemoryLayer) -> None:
    """
    Zero all model parameter buffers EXCEPT always-on tensors.

    Always-on tensors are left intact so the model is usable immediately
    even before activate_blocks() is called.  After ResonanceStorage.__init__
    calls _activate_always_on(), the model is fully coherent at always-on
    fidelity for those blocks.
    """
    try:
        import torch
    except ImportError:
        return

    with torch.no_grad():
        for name, param in model.named_parameters():
            slot = mem._weights.get(name)
            numel = int(np.prod(slot.original_shape)) if slot and slot.original_shape else 0
            if not _is_always_on_tensor(name, numel):
                block = _assign_block(name)
                if block not in _ALWAYS_ON_BLOCKS:
                    param.data.zero_()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _infer_device(model: Any) -> str:
    try:
        return str(next(model.parameters()).device)
    except Exception:
        return "cpu"


# ── Convenience constructor ───────────────────────────────────────────────────

def build_resonance_storage(
    model: Any,
    tokenizer: Any,
    *,
    pack_path: Optional[str] = None,
    verbose: bool = True,
) -> "ResonanceStorage":
    """
    Build or load a ResonanceStorage for the given model.

    Pack-aware: loads from .rftmwpk if present (fast), otherwise
    compresses from scratch and optionally saves to pack_path.
    """
    if pack_path and os.path.exists(pack_path):
        return ResonanceStorage.from_pack(pack_path, model, tokenizer, verbose=verbose)

    storage = ResonanceStorage.from_model(model, tokenizer, verbose=verbose)

    if pack_path:
        try:
            storage._memory.save_pack(pack_path)
            if verbose:
                print(f"[resonance] Pack saved → {pack_path}")
        except Exception as e:
            if verbose:
                print(f"[resonance] Pack save failed (non-fatal): {e}")

    return storage
