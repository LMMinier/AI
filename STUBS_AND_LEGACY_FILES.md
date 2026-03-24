# Stub and Legacy Files — Honest Inventory

This document catalogues every root-level file that carries a legacy
`quantum_*` or otherwise misleading name. Each entry states:
- what the file **actually does** (the implementation truth)
- why the legacy name is retained (import compatibility)
- the real class name that should be used in new code

---

## `quantum_conversation_manager.py`

**Real class:** `ChatboxConversationManager`  
**Legacy alias:** `QuantumConversationManager`  
**What it actually is:** A stateful turn counter for the `qshellchatbox` GUI.
Tracks conversation history in a plain Python list and returns a hardcoded
fallback string. **No AI model, no inference engine, no quantum processing.**

---

## `quantum_rlhf_system.py`

**Real class:** `FeedbackLogger`  
**Legacy alias:** `QuantumRLHFSystem`  
**What it actually is:** An in-memory dict-based logger that records
thumbs-up / thumbs-down ratings on chatbox turns.
**No reinforcement learning, no model training, no quantum processing.**
Data is not persisted between sessions.

---

## `quantum_domain_fine_tuner.py`

**Real class:** `DomainKeywordRouter`  
**Legacy alias:** `QuantumDomainFineTuner`  
**What it actually is:** A plain keyword-list prompt router. Checks whether
a prompt string contains known domain keywords (rft, theorem, kv-cache, etc.)
and returns a domain label string used by the chatbox to select a response
prefix. **Not a trained classifier, not a fine-tuning system, no quantum
processing.**

---

## `quantum_safety_system.py`

**Real class:** `PromptFilter`  
**Legacy alias:** `QuantumSafetySystem`  
**What it actually is:** A four-phrase hardcoded keyword blocklist for the
chatbox input field. Returns `(allowed: bool, reason: str)`.
**Not a trained content classifier, provides no meaningful security
guarantee, no quantum processing.**

---

## Why the legacy names are kept

These files are imported by the `qshellchatbox` GUI module under their
`Quantum*` aliases. Renaming the classes without an alias would break the
GUI import chain. The aliases are retained at the bottom of each file
(`QuantumXxx = RealClassName`) so that new code can import the
descriptive real class names while the GUI continues to work unchanged.

---

*Last updated: March 2026*
