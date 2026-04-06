# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
chatbox.inference — Background inference worker and reply dispatch.

Public API
----------
  InferenceWorker(QObject)        — QThread worker (emit finished/error)
  build_reply(ctx, prompt, ...)   — non-agentic reply dispatch (returns dict)
  run_agent_loop(ctx, prompt, ...) — agentic loop (returns str)
  pattern_fallback(prompt, ...)   — offline pattern match (returns (str, float))
"""
from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

from PyQt5.QtCore import QObject, pyqtSignal


# ── QThread worker ────────────────────────────────────────────────────────────

class InferenceWorker(QObject):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, fn, *, cancel_event: Optional[threading.Event] = None):
        super().__init__()
        self._fn = fn
        self._cancel_event = cancel_event or threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self):
        try:
            self.finished.emit(self._fn())
        except Exception as exc:
            self.error.emit(str(exc))


# ── JSON tool-call extractor ──────────────────────────────────────────────────

def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, min(len(text), start + 20_000)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                chunk = text[start : i + 1]
                try:
                    obj = json.loads(chunk)
                except Exception:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


# ── Main reply dispatcher ─────────────────────────────────────────────────────

def build_reply(
    ctx,
    prompt: str,
    *,
    history: Optional[List[Tuple[str, str]]] = None,
    forced_model_id: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Dispatch a user prompt to the best available backend.

    ctx   — the Chatbox window instance (provides router, settings, etc.)
    Returns a dict with keys: prompt, reply, confidence, [status_message,
    status_timeout_ms, route_meta].
    """
    history = list(history or [])

    # ── Router path (primary) ─────────────────────────────────────────────────
    router = getattr(ctx, "_router", None)
    if router is not None and _router_has_routeable_models(ctx):
        try:
            reply, conf, model_id, task, route_meta = router.route(
                prompt,
                history=history,
                force_model_id=forced_model_id,
                cancel_event=cancel_event,
            )
            if reply:
                label = model_id.split("/")[-1].split(os.sep)[-1]
                backend = str(route_meta.get("backend", "local-router"))
                rft_kv = "on" if route_meta.get("used_rft_kv") else "off"
                return {
                    "prompt": prompt,
                    "reply": reply,
                    "confidence": conf,
                    "status_message": f"[{task}] {label} via {backend} (RFT KV {rft_kv})",
                    "status_timeout_ms": 6000,
                    "route_meta": route_meta,
                }
        except Exception as exc:
            msg = str(exc).strip()
            if forced_model_id:
                print(f"[inference] Forced router model failed: {msg}")
            else:
                print(f"[inference] Router failed, falling back: {msg}")
            if "still warming up in RAM" in msg or "Timed out loading model" in msg:
                return {
                    "prompt": prompt,
                    "reply": (
                        "Qwen is still warming up in RAM. The weights are already on disk, "
                        "but the first CPU load takes time. Leave the window open and send "
                        "the prompt again once the initial load completes."
                    ),
                    "confidence": 0.98,
                    "status_message": "Primary model warming up",
                    "status_timeout_ms": 6000,
                }
            if forced_model_id:
                label = forced_model_id.split("/")[-1].split(os.sep)[-1]
                return {
                    "prompt": prompt,
                    "reply": (
                        f"{label} could not answer because the selected model failed to load.\n\n"
                        f"{msg}"
                    ),
                    "confidence": 0.99,
                    "status_message": f"Selected model unavailable: {label}",
                    "status_timeout_ms": 8000,
                    "route_meta": {
                        "backend": "router-load-failure",
                        "model_id": forced_model_id,
                        "error": msg,
                        "used_rft_kv": False,
                    },
                }
    elif router is not None and not getattr(ctx, "_router_empty_logged", False):
        print("[inference] Router has no routeable local models, using fallback path")
        ctx._router_empty_logged = True
        loading_models = [s for s in router.available_models() if s.get("loading")]
        if loading_models:
            name = loading_models[0]["label"]
            return {
                "prompt": prompt,
                "reply": (
                    f"{name} is still loading into memory. "
                    "This usually takes 10–30 seconds on first launch. "
                    "Please wait a moment and send your message again."
                ),
                "confidence": 0.99,
                "status_message": "Model loading — please wait",
                "status_timeout_ms": 8000,
            }

    # ── Quantum-AI fallback ───────────────────────────────────────────────────
    if getattr(ctx, "_quantum_ai_enabled", False):
        try:
            conv_result = ctx._conversation_manager.process_turn(prompt)
            response = conv_result.get(
                "response",
                "I understand your question. I am processing this through "
                "advanced safety and reasoning systems.",
            )
            confidence = conv_result.get("confidence", 0.8)
            try:
                if hasattr(ctx._rlhf_system, "score_response"):
                    confidence = min(confidence, ctx._rlhf_system.score_response(response))
            except Exception:
                pass
            return {"prompt": prompt, "reply": response, "confidence": confidence}
        except Exception as exc:
            print(f"[inference] Quantum AI error: {exc}")

    # ── Legacy local-LLM fallback ─────────────────────────────────────────────
    if getattr(ctx, "_local_llm_enabled", False):
        try:
            system_prompt = (
                "You are a helpful, knowledgeable assistant. "
                "Give thorough, context-aware answers. Be concise but complete."
            )
            backend = getattr(ctx, "_local_backend", "hf")

            if backend in {"hf", "rftmw"} and not getattr(ctx, "_torch_ok", True):
                text, conf = ctx._unsupported_local_model_reply(
                    ctx._rftmw_model_id if backend == "rftmw" else ctx._current_hf_model_id(),
                    getattr(ctx, "_local_llm_disabled_reason", "")
                    or "PyTorch failed to import in the local GUI runtime.",
                )
                return {"prompt": prompt, "reply": text, "confidence": conf}

            if getattr(ctx, "_agent_mode", False):
                text = run_agent_loop(ctx, prompt, backend=backend, system_prompt=system_prompt, history=history)
                return {"prompt": prompt, "reply": text, "confidence": 0.72}

            if backend == "ollama":
                from quantonium_ai.chat.ollama_client import ollama_chat

                text = ollama_chat(
                    user_text=prompt,
                    history=history,
                    system_prompt=system_prompt,
                    model=os.getenv("QUANTONIUM_OLLAMA_MODEL"),
                    temperature=0.7,
                    max_tokens=256,
                )
                confidence = 0.60

            elif backend == "rftmw":
                use_file_mode = (
                    os.getenv("QUANTONIUM_RFT_FILE_MODE", "0") == "1"
                    or bool(os.getenv("QUANTONIUM_QUANTUM_WEIGHTS_JSON", "").strip())
                )
                if use_file_mode:
                    compat = ctx._preflight_local_backend(
                        model_id=ctx._current_hf_model_id(), local_only=True
                    )
                    if compat is not None:
                        text, conf = ctx._unsupported_local_model_reply(
                            compat.model_id or ctx._current_hf_model_id(), compat.reason
                        )
                        return {"prompt": prompt, "reply": text, "confidence": conf}
                    from quantonium_ai.runtime.ai_model_wrapper import generate_chat_response

                    text = generate_chat_response(
                        prompt, history=history, system_prompt=system_prompt,
                        max_turns=10, max_tokens=512,
                    )
                    confidence = 0.66
                else:
                    compat = ctx._preflight_local_backend(
                        model_id=ctx._rftmw_model_id, local_only=True
                    )
                    if compat is not None:
                        text, conf = ctx._unsupported_local_model_reply(
                            compat.model_id or ctx._rftmw_model_id, compat.reason
                        )
                        return {"prompt": prompt, "reply": text, "confidence": conf}
                    engine = ctx._load_rftmw_engine()
                    full_prompt = ctx._build_rftmw_prompt(prompt, history=history)
                    max_new_tokens = _env_int("QUANTONIUM_RFTMW_MAX_NEW_TOKENS", 512) or 512
                    temperature = _env_float("QUANTONIUM_RFTMW_TEMPERATURE", 0.7)
                    do_sample = os.getenv("QUANTONIUM_RFTMW_DO_SAMPLE", "1") != "0"
                    text = engine.restore_and_generate(
                        full_prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        do_sample=do_sample,
                    )
                    confidence = 0.68

            else:  # hf
                compat = ctx._preflight_local_backend(
                    model_id=ctx._current_hf_model_id(), local_only=True
                )
                if compat is not None:
                    text, conf = ctx._unsupported_local_model_reply(
                        compat.model_id or ctx._current_hf_model_id(), compat.reason
                    )
                    return {"prompt": prompt, "reply": text, "confidence": conf}
                from quantonium_ai.runtime.ai_model_wrapper import generate_chat_response

                text = generate_chat_response(
                    prompt, history=history, system_prompt=system_prompt,
                    max_turns=10, max_tokens=512,
                )
                confidence = 0.60

            text = (text or "").strip()
            if not text:
                raise RuntimeError("empty generation")
            return {"prompt": prompt, "reply": text, "confidence": confidence}

        except Exception as exc:
            print(f"[inference] Local LLM fallback failed: {exc}")

    # ── Pattern fallback ──────────────────────────────────────────────────────
    text, conf = pattern_fallback(
        prompt,
        enhanced_patterns=getattr(ctx, "_enhanced_patterns", {}),
        conversation_examples=getattr(ctx, "_conversation_examples", []),
    )
    return {"prompt": prompt, "reply": text, "confidence": conf}


# ── Agentic loop ──────────────────────────────────────────────────────────────

def run_agent_loop(
    ctx,
    prompt: str,
    *,
    backend: str,
    system_prompt: str,
    history: Optional[List[Tuple[str, str]]] = None,
) -> str:
    """Restricted local agent loop (repo-only tools + optional web)."""
    from quantonium_ai.chat.local_agent_tools import list_files, read_file, search_repo, train_self, web_fetch, web_search

    web_enabled = os.getenv("QUANTONIUM_WEB_ACCESS", "0") == "1"
    web_spec = (
        '{"tool":"web_search","args":{"query":"...", "max_results": 5}}\n'
        '{"tool":"web_fetch","args":{"url":"https://..."}}\n'
    ) if web_enabled else ""
    tools_spec = (
        "You can call tools by responding with a single JSON object:\n"
        '{"tool":"search_repo","args":{"query":"...", "max_results": 30}}\n'
        '{"tool":"read_file","args":{"path":"relative/path.py", "max_chars": 8000}}\n'
        '{"tool":"list_files","args":{"dir":"relative/dir", "max_items": 200}}\n'
        '{"tool":"train_self","args":{"model_id":"ai/models/huggingface/DialoGPT-small", "max_pairs": 2000, "epochs": 2, "out": ""}}\n'
        + web_spec
        + "Or respond with normal assistant text when done.\n"
    )

    history = list((history or [])[-4:])
    scratch = ""

    def call_llm(text: str) -> str:
        if backend == "ollama":
            from quantonium_ai.chat.ollama_client import ollama_chat

            return ollama_chat(
                user_text=text,
                history=history,
                system_prompt=system_prompt + "\n\n" + tools_spec,
                model=os.getenv("QUANTONIUM_OLLAMA_MODEL"),
                temperature=_env_float("QUANTONIUM_AGENT_TEMPERATURE", 0.4),
                max_tokens=_env_int("QUANTONIUM_AGENT_MAX_TOKENS", 512) or 512,
            )
        from quantonium_ai.runtime.ai_model_wrapper import generate_chat_response

        return generate_chat_response(
            text,
            history=history,
            system_prompt=system_prompt + "\n\n" + tools_spec,
            max_turns=6,
            max_tokens=_env_int("QUANTONIUM_AGENT_MAX_TOKENS", 256) or 256,
            temperature=_env_float("QUANTONIUM_AGENT_TEMPERATURE", 0.7),
        )

    agent_max_steps = getattr(ctx, "_agent_max_steps", 4) or 4
    for _ in range(int(agent_max_steps)):
        agent_prompt = (
            "User request:\n"
            f"{prompt.strip()}\n\n"
            "Scratchpad:\n"
            f"{scratch}\n"
            "Decide next action. If using a tool, output ONLY the JSON tool call object.\n"
        )
        raw = (call_llm(agent_prompt) or "").strip()
        tool_call = _extract_first_json_object(raw)
        if not tool_call or "tool" not in tool_call:
            return raw

        tool = str(tool_call.get("tool", "")).strip()
        args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
        try:
            if tool == "search_repo":
                _, obs = search_repo(str(args.get("query", "")), max_results=int(args.get("max_results", 30)))
            elif tool == "read_file":
                _, obs = read_file(str(args.get("path", "")), max_chars=int(args.get("max_chars", 8000)))
            elif tool == "list_files":
                _, obs = list_files(str(args.get("dir", ".")) or ".", max_items=int(args.get("max_items", 200)))
            elif tool == "train_self":
                _, obs = train_self(
                    model_id=str(args.get("model_id", "")),
                    max_pairs=int(args.get("max_pairs", 2000)),
                    epochs=int(args.get("epochs", 2)),
                    out=str(args.get("out", "")),
                )
            elif tool == "web_search":
                _, obs = web_search(str(args.get("query", "")), max_results=int(args.get("max_results", 5)))
            elif tool == "web_fetch":
                _, obs = web_fetch(str(args.get("url", "")))
            else:
                obs = f"Tool not allowed: {tool}"
        except Exception as exc:
            obs = f"Tool error: {type(exc).__name__}: {exc}"

        scratch += f"\nTool call: {tool} args={args}\nObservation:\n{obs}\n"

    summary_prompt = f"Summarize the best answer for the user based on this scratchpad:\n{scratch}\n"
    return (call_llm(summary_prompt) or "").strip()


# ── Pattern fallback ──────────────────────────────────────────────────────────

def pattern_fallback(
    prompt: str,
    *,
    enhanced_patterns: Optional[Dict[str, Any]] = None,
    conversation_examples: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, float]:
    """Offline pattern-matching fallback when all model backends are unavailable."""
    if enhanced_patterns is None:
        enhanced_patterns = {}
    if conversation_examples is None:
        conversation_examples = []

    prompt_lower = prompt.lower().strip()

    best_match = None
    best_sim = 0.0
    for ex in conversation_examples:
        if "prompt" in ex and "reply" in ex:
            pw = set(prompt_lower.split())
            ew = set(ex["prompt"].lower().split())
            if pw and ew:
                sim = len(pw & ew) / max(len(pw), len(ew))
                if sim > best_sim and sim > 0.2:
                    best_sim = sim
                    best_match = ex
    if best_match:
        domain = best_match.get("meta", {}).get("domain", "general")
        prefix = {
            "quantum_computing": "[Quantum]",
            "cryptography": "[Crypto]",
            "numerics": "[Numerics]",
            "research_writing": "[Writing]",
        }.get(domain, "[General]")
        return f"{prefix} {best_match['reply']}", min(0.95, best_sim + 0.4)

    if any(g in prompt_lower for g in ("hello", "hi", "hey", "greetings")):
        greetings = (enhanced_patterns.get("greetings_enhanced") or [{}])[0].get("responses", [])
        if greetings:
            return greetings[0], 0.98
        return (
            "Hi. The local model backend is unavailable right now, but I can still help. "
            "Tell me what you want to work on.",
            0.88,
        )

    if any(w in prompt_lower for w in ("explain", "how does", "what is", "tell me about")):
        return (
            "I'd be happy to explain — give me a bit more context and I'll walk through it step by step.",
            0.90,
        )

    if any(w in prompt_lower for w in ("stuck", "problem", "issue", "challenge", "help me solve")):
        return (
            "Let's work through this. Describe the specific challenge and any approaches you've tried.",
            0.92,
        )

    if any(w in prompt_lower for w in ("learn", "teach me", "study", "understand")):
        return "Happy to help you learn. What topic, and what's your current familiarity with it?", 0.94

    if any(w in prompt_lower for w in ("quantum", "superposition", "entanglement", "qubit")):
        return (
            "Quantum mechanics is the physics of the very small — particles can exist in multiple states "
            "simultaneously. Which aspect interests you: superposition, entanglement, or quantum algorithms?",
            0.95,
        )

    if any(w in prompt_lower for w in ("ai", "machine learning", "neural network", "algorithm")):
        return (
            "AI and machine learning are about finding hidden structure in data and teaching computers to "
            "recognise patterns. Are you interested in algorithms, applications, or theory?",
            0.92,
        )

    if any(w in prompt_lower for w in ("programming", "code", "python", "function", "debug")):
        return (
            "Programming is like writing recipes for computers. What language or concept are you working with?",
            0.90,
        )

    if any(w in prompt_lower for w in ("difficult", "hard", "confused", "don't understand", "struggling")):
        return (
            "Complex topics often feel overwhelming at first. Let's start with what you do understand "
            "and build from there.",
            0.95,
        )

    if len(prompt_lower.split()) <= 4:
        return (
            f"I'm in fallback mode right now, but I can still help with '{prompt.strip()}'. "
            "Give me a little more context and I'll respond directly.",
            0.82,
        )

    return (
        "I'm running without the local model backend at the moment. Give me a bit more context "
        "about what you want, and I'll help from the fallback path instead of guessing.",
        0.78,
    )


# ── Private env helpers ───────────────────────────────────────────────────────

def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _router_has_routeable_models(ctx) -> bool:
    router = getattr(ctx, "_router", None)
    if router is None:
        return False
    try:
        specs = router.available_models()
    except Exception:
        return False
    return any(
        str(spec.get("model_id", "")).strip()
        for spec in specs
        if not str(spec.get("error", "")).strip()
    )
