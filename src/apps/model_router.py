# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
Model Router — intelligent task-to-model dispatch with RFT KV-cache compression.

Architecture
------------
  TaskClassifier   — keyword + heuristic classifier, maps prompt → TaskType
  MODEL_REGISTRY   — static table: model_id → {tasks, system_prompt, ...}
  ModelRouter      — loads models lazily in background threads, routes by task,
                     compresses KV cache with rft_auto after context pass
  rft_kv_generate  — drop-in around HF .generate() that inserts RFT compression
                     between the context prefill and the decode phase
"""
from __future__ import annotations

import os
import sys
import re
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.apps.transformers_runtime import (
    build_model_load_kwargs,
    prepare_generation_batch,
    prepare_text_generation_runtime,
    torch_import_healthcheck,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Task taxonomy ────────────────────────────────────────────────────────────

class TaskType(Enum):
    CODE        = "code"
    MATH        = "math"
    CHAT        = "chat"
    REASONING   = "reasoning"
    SCIENCE     = "science"
    WRITING     = "writing"
    GENERAL     = "general"


# ── Task classifier ──────────────────────────────────────────────────────────

_CODE_TOKENS = {
    "def ", "class ", "import ", "function ", "return ", "lambda ", "print(",
    "var ", "const ", "let ", "=>", "#!/", "#include", "public static",
    "python", "javascript", "typescript", "golang", "rust", "c++", "java",
    "sql", "bash", "shell", "dockerfile", "yaml", "json schema",
    "write a function", "write code", "implement", "debug", "refactor",
    "fix the bug", "unit test", "api endpoint", "algorithm", "data structure",
    "regex", "parse", "serialize", "compile", "runtime error", "syntax error",
}
_MATH_TOKENS = {
    "solve", "calculate", "compute", "integral", "derivative", "matrix",
    "equation", "algebra", "calculus", "probability", "statistics",
    "eigenvalue", "gradient", "optimize", "proof", "theorem", "∑", "∫",
    "sqrt(", "log(", "sin(", "cos(", "dx", "dy",
}
_REASONING_TOKENS = {
    "why", "explain why", "reason", "logic", "if then", "therefore",
    "consequence", "implication", "deduce", "infer", "argument",
    "fallacy", "hypothesis", "assume", "suppose", "contradiction",
}
_SCIENCE_TOKENS = {
    "quantum", "physics", "chemistry", "biology", "neuroscience",
    "rft", "kv cache", "transformer", "attention", "perplexity",
    "entropy", "compression", "spectral", "fourier", "wavelength",
    "molecule", "protein", "dna", "rna", "crispr",
}
_WRITING_TOKENS = {
    "write a story", "poem", "essay", "summarize", "paraphrase",
    "translate", "rewrite", "creative writing", "blog post",
    "cover letter", "email", "report",
}
_CHAT_TOKENS = {
    "hi", "hey", "hello", "yo", "sup", "thanks", "thank you",
    "good morning", "good afternoon", "good evening", "how are you",
    "what's up", "whats up", "who are you", "tell me about yourself",
}


def classify_task(prompt: str) -> TaskType:
    """Heuristic task classifier — O(1) keyword scan."""
    low = prompt.lower().strip()
    words = [w.lower() for w in re.split(r"\s+|[().,;:!?]", low) if w]
    tokens = set(words)
    full = low  # also check substrings

    def _hits(vocab: set) -> int:
        return sum(1 for t in vocab if t in full)

    scores = {
        TaskType.CODE:      _hits(_CODE_TOKENS)      * 2,  # boost code — high precision task
        TaskType.MATH:      _hits(_MATH_TOKENS)      * 2,
        TaskType.CHAT:      _hits(_CHAT_TOKENS),
        TaskType.SCIENCE:   _hits(_SCIENCE_TOKENS),
        TaskType.REASONING: _hits(_REASONING_TOKENS),
        TaskType.WRITING:   _hits(_WRITING_TOKENS),
    }

    best_task = max(scores, key=scores.get)
    if scores[best_task] >= 1:
        return best_task
    if (
        words
        and len(words) <= 6
        and not re.search(r"\d|[{}\[\]_=<>/+*-]", low)
    ):
        return TaskType.CHAT
    return TaskType.GENERAL


# ── Model registry ────────────────────────────────────────────────────────────

@dataclass
class ModelSpec:
    model_id: str          # HF id or local path
    label: str             # human display name
    tasks: List[TaskType]  # ordered — first = primary task
    system_prompt: str
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512
    # set after load
    model: object = field(default=None, repr=False)
    tokenizer: object = field(default=None, repr=False)
    compressed_engine: object = field(default=None, repr=False)  # CompressedInferenceEngine (large models)
    scheduler: object = field(default=None, repr=False)           # AdaptiveScheduler (attached after load)
    loaded: bool = False
    loading: bool = False
    load_error: str = ""
    device: str = "cpu"


# Models that should be loaded via RFTMW CompressedInferenceEngine to save RAM.
# Qwen 1.7B is kept on the compressed path by default so explicit selection
# from the chatbox does not fall back to the old dense Windows paging-file
# failure mode.
_COMPRESSED_MODEL_IDS: set[str] = {
    "Qwen/Qwen3-1.7B",
}


# Task-to-model priority list (first match wins).
# Keys are TaskType; values are ordered list of model_id preferences.
# NOTE: The chatbox runtime is intentionally pinned to the small local CodeGen
# checkpoint because it is the only model that reliably loads on this machine.
_TASK_PRIORITY: Dict[TaskType, List[str]] = {
    TaskType.CODE:      ["ai/models/huggingface/Salesforce_codegen-350M-mono"],
    TaskType.MATH:      ["ai/models/huggingface/Salesforce_codegen-350M-mono"],
    TaskType.REASONING: ["ai/models/huggingface/Salesforce_codegen-350M-mono"],
    TaskType.SCIENCE:   ["ai/models/huggingface/Salesforce_codegen-350M-mono"],
    TaskType.WRITING:   ["ai/models/huggingface/Salesforce_codegen-350M-mono"],
    TaskType.CHAT:      ["ai/models/huggingface/Salesforce_codegen-350M-mono"],
    TaskType.GENERAL:   ["ai/models/huggingface/Salesforce_codegen-350M-mono"],
}

_ACTIVE_ROUTE_MODEL_IDS = {
    "ai/models/huggingface/Salesforce_codegen-350M-mono",
}

_SYSTEM_PROMPTS: Dict[str, str] = {
    "codegen": (
        "You are a compact local coding assistant. You are strongest at code, debugging, "
        "refactors, CLI usage, and repo inspection. For non-code requests, answer briefly, "
        "stay concrete, and admit limits instead of bluffing. Prefer structured steps, "
        "short examples, and actionable output."
    ),
    "tinyllama": (
        "You are a helpful, knowledgeable assistant. "
        "Give thorough, context-aware answers. Be concise but complete."
    ),
    "gpt-neo": (
        "You are a helpful assistant with strong analytical and reasoning abilities. "
        "Think step by step and explain your reasoning."
    ),
    "dialogpt": (
        "You are a friendly, conversational assistant. "
        "Keep responses natural and helpful."
    ),
}


def _codegen_prompt_for(task: TaskType) -> str:
    if task == TaskType.CODE:
        return (
            "You are a compact local coding assistant. Write clean, correct code, explain only "
            "what is necessary, and prefer small concrete patches or commands over long essays."
        )
    if task in {TaskType.REASONING, TaskType.MATH, TaskType.SCIENCE}:
        return (
            "You are a practical software and systems assistant. Reason step by step, keep the "
            "answer concise, and stay grounded in concrete details. If the question is outside "
            "your coding and systems strengths, say so plainly."
        )
    if task in {TaskType.CHAT, TaskType.GENERAL, TaskType.WRITING}:
        return (
            "You are a compact local coding assistant. Answer clearly and briefly. When useful, "
            "steer the conversation toward actionable debugging, implementation, or repo work."
        )
    return _SYSTEM_PROMPTS["codegen"]


def _system_prompt_for(model_id: str, task: TaskType) -> str:
    mid = model_id.lower()
    if "codegen" in mid:
        return _codegen_prompt_for(task)
    if "tinyllama" in mid:
        return _SYSTEM_PROMPTS["tinyllama"]
    if "gpt-neo" in mid or "gpt_neo" in mid:
        return _SYSTEM_PROMPTS["gpt-neo"]
    if "dialogpt" in mid or "dialo" in mid:
        return _SYSTEM_PROMPTS["dialogpt"]
    return _SYSTEM_PROMPTS["tinyllama"]


def _pick_runtime_device(torch_module):
    forced = os.getenv("QUANTONIUM_ROUTER_DEVICE", "").strip().lower()
    if forced:
        return torch_module.device(forced)
    if torch_module.cuda.is_available():
        return torch_module.device("cuda")
    if getattr(torch_module.backends, "mps", None) is not None and torch_module.backends.mps.is_available():
        return torch_module.device("mps")
    return torch_module.device("cpu")


def _is_windows_paging_error(exc: BaseException | str) -> bool:
    text = str(exc).lower()
    return "paging file" in text or "os error 1455" in text or "error 1455" in text


def _format_model_load_error(model_id: str, exc: BaseException | str, *, compressed: bool) -> str:
    raw = str(exc).strip()
    if _is_windows_paging_error(exc):
        mode = "RFTMW-compressed" if compressed else "dense"
        return (
            f"{model_id} is present locally, but Windows could not load it in {mode} mode "
            "because virtual memory is too small (os error 1455: paging file too small). "
            "Use a smaller model on this machine or increase the Windows paging file and retry."
        )
    return raw or f"Failed to load {model_id}"


def _resonance_storage_enabled(model_id: str) -> bool:
    """
    Return whether the normal dense router path should attach ResonanceStorage.

    Default is off for the live chatbox path because ingesting a fully loaded dense
    model into RFTMW blobs adds a large startup tax before the first reply. Research
    and resonance-proof workflows use ResonanceStorage directly and do not depend on
    the chatbox attaching it automatically.
    """
    for env_name in ("QUANTONIUM_ROUTER_RESONANCE_STORAGE", "QUANTONIUM_RESONANCE_STORAGE"):
        raw = os.getenv(env_name, "").strip().lower()
        if raw in {"1", "true", "yes", "on"}:
            return True
        if raw in {"0", "false", "no", "off"}:
            return False
    return False


def _resolve_router_lora_path() -> str:
    raw = os.getenv("QUANTONIUM_LORA_PATH", "").strip()
    if not raw:
        return ""
    if os.path.isabs(raw):
        return raw
    return os.path.abspath(os.path.join(PROJECT_ROOT, raw))


def _apply_router_lora_adapter(model: Any, *, lora_path: str, device: Any):
    path = (lora_path or "").strip()
    if not path:
        return model
    from peft import PeftModel

    adapted = PeftModel.from_pretrained(model, path)
    adapted.eval()
    adapted.requires_grad_(False)
    adapted.to(device)
    return adapted


def _cancel_requested(cancel_event: Any) -> bool:
    try:
        return bool(cancel_event is not None and cancel_event.is_set())
    except Exception:
        return False


def _build_stopping_criteria(cancel_event: Any):
    if not _cancel_requested(cancel_event) and cancel_event is None:
        return None
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception:
        return None

    class _CancelStoppingCriteria(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):  # type: ignore[override]
            return _cancel_requested(cancel_event)

    return StoppingCriteriaList([_CancelStoppingCriteria()])


def _short_prompt_output_cap(prompt: str, task: TaskType) -> Optional[int]:
    words = len(prompt.strip().split())
    if words <= 0:
        return 24
    if task == TaskType.CHAT and words <= 8:
        return 24
    if task in {TaskType.CHAT, TaskType.GENERAL} and words <= 20:
        return 64
    return None


# ── RFT KV-cache compression ─────────────────────────────────────────────────

_rft_available = None
_rft_lock = threading.Lock()
_basis_cache: Dict[int, Tuple] = {}  # head_dim → (variant_id, basis)


def _check_rft() -> bool:
    global _rft_available
    if _rft_available is not None:
        return _rft_available
    try:
        from algorithms.rft.variants.variant_scheduler import variant_probe, build_variant_basis
        from algorithms.rft.core.resonant_fourier_transform import PHI
        import numpy as np
        _rft_available = True
    except Exception:
        _rft_available = False
    return _rft_available


def _get_rft_basis(n: int):
    """Cache RFT variant basis per head_dim — probed once."""
    with _rft_lock:
        if n in _basis_cache:
            return _basis_cache[n]
        if not _check_rft():
            return None
        try:
            import numpy as np
            from algorithms.rft.core.resonant_fourier_transform import PHI
            from algorithms.rft.variants.variant_scheduler import variant_probe, build_variant_basis
            probe = np.sin(2 * np.pi * np.arange(n) * PHI / n)
            variant_id, _, _ = variant_probe(probe)
            basis = build_variant_basis(variant_id, n)
            _basis_cache[n] = (variant_id, basis)
            return _basis_cache[n]
        except Exception:
            _rft_available = False
            return None


def _compress_kv_rft(past_kv, retain_frac: float = 0.60):
    """
    Compress past_key_values with RFT Auto (variant-scheduled phi-grid basis).
    Falls back to identity (no compression) if RFT is unavailable.
    retain_frac=0.60 → 40% compression, empirically lowest delta% vs baseline.
    """
    if not _check_rft():
        return past_kv
    try:
        import numpy as np
        import torch as _torch
        from transformers import DynamicCache

        def _top_k(coeffs, frac):
            k = max(1, int(len(coeffs) * frac))
            idx = np.argsort(np.abs(coeffs))[::-1][:k]
            out = np.zeros_like(coeffs)
            out[idx] = coeffs[idx]
            return out

        def _compress_tensor(t):
            arr = t.cpu().numpy()  # (batch, heads, seq, head_dim)
            hdim = arr.shape[-1]
            result = _get_rft_basis(hdim)
            if result is None:
                return t
            _variant_id, basis = result
            out = arr.copy()
            b_sz, h_sz, s_sz, _ = arr.shape
            for b in range(b_sz):
                for h in range(h_sz):
                    for s in range(s_sz):
                        sig = arr[b, h, s, :].astype(complex)
                        c = basis.conj().T @ sig
                        c = _top_k(c, retain_frac)
                        out[b, h, s, :] = np.real(basis @ c)
            return _torch.tensor(out, dtype=t.dtype, device=t.device)

        new_cache = DynamicCache()
        if hasattr(past_kv, "key_cache"):
            for i in range(len(past_kv.key_cache)):
                new_cache.update(
                    _compress_tensor(past_kv.key_cache[i]),
                    _compress_tensor(past_kv.value_cache[i]),
                    i,
                )
        else:
            for i, layer in enumerate(past_kv):
                # Legacy tuple format: (key, value) or (key, value, ...) — take first two
                k, v = layer[0], layer[1]
                new_cache.update(_compress_tensor(k), _compress_tensor(v), i)
        return new_cache
    except Exception as e:
        print(f"[router] RFT KV compression failed, using uncompressed: {e}")
        return past_kv


# ── Background model loader ───────────────────────────────────────────────────

class _ModelLoader:
    """Loads HF models in daemon threads so the UI never blocks on first use."""

    def __init__(self):
        self._specs: Dict[str, ModelSpec] = {}
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()

    def register(self, spec: ModelSpec):
        with self._lock:
            self._specs[spec.model_id] = spec

    def _resolve_path(self, model_id: str) -> str:
        """Return loadable path: local dir if it exists, else HF id."""
        from src.apps.ai_model_wrapper import resolve_local_model_dir

        resolved = resolve_local_model_dir(model_id)
        if resolved:
            return resolved
        return model_id

    def _load_one(self, model_id: str):
        # libiomp5md.dll / MKL can deadlock on Windows when spawning threads
        # during OpenMP pool initialization. Cap to 1 thread before any torch import.
        import os as _os
        _os.environ.setdefault("OMP_NUM_THREADS", "1")
        _os.environ.setdefault("MKL_NUM_THREADS", "1")
        with self._lock:
            spec = self._specs.get(model_id)
            if spec is None or spec.loaded or spec.loading:
                return
            spec.loading = True
            spec.load_error = ""
        try:
            # Large models (e.g. Qwen3-1.7B) are loaded via RFTMW CompressedInferenceEngine.
            # This compresses all weights into the RFT spectral domain (~30% kept + INT8+zlib),
            # reducing peak RAM from ~3-4 GB to hundreds of MB.
            if model_id in _COMPRESSED_MODEL_IDS:
                self._load_one_compressed(model_id, spec)
                return

            # Transformers import and model construction are not reliably thread-safe.
            # Serialize these loads so background preload threads cannot race each other.
            with self._load_lock:
                prepare_text_generation_runtime()
                import torch as _torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                device = _pick_runtime_device(_torch)
                path = self._resolve_path(model_id)
                tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                mdl = AutoModelForCausalLM.from_pretrained(
                    path,
                    **build_model_load_kwargs(_torch, device, local_files_only=True),
                )
                lora_path = _resolve_router_lora_path()
                if lora_path:
                    try:
                        print(f"[router] Loading LoRA adapter: {lora_path}")
                        mdl = _apply_router_lora_adapter(
                            mdl,
                            lora_path=lora_path,
                            device=device,
                        )
                    except Exception as _lora_err:
                        print(f"[router] LoRA adapter load failed for {model_id}: {_lora_err}")
                mdl.eval()
                mdl.requires_grad_(False)
                mdl.to(device)

            spec.tokenizer = tok
            spec.model = mdl
            spec.loaded = True
            spec.device = str(device)
            print(f"[router] Loaded: {model_id} -> {device}")

            # Attach ResonanceStorage only when explicitly enabled. The live
            # chatbox path keeps CodeGen dense by default because ingesting the
            # entire model into RFTMW blobs adds noticeable startup latency
            # before the first reply. AdaptiveScheduler still works in dense mode.
            _storage = None
            if _resonance_storage_enabled(model_id):
                try:
                    from quantonium_os_src.engine.resonance_storage import build_resonance_storage

                    # Cache dir so recompression only happens once per model.
                    _cache_dir = os.getenv("QUANTONIUM_RFTMW_CACHE_DIR", "").strip()
                    if not _cache_dir:
                        _cache_dir = os.path.join(PROJECT_ROOT, "ai", "models", "rftmw_cache")
                    os.makedirs(_cache_dir, exist_ok=True)
                    import re as _re
                    _safe = _re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id).strip("_")
                    _pack = os.path.join(_cache_dir, f"{_safe}.rftmwpk")
                    _storage = build_resonance_storage(
                        mdl, tok, pack_path=_pack, verbose=True
                    )
                    print(f"[router] ResonanceStorage attached for {model_id}")
                except Exception as _store_err:
                    print(f"[router] ResonanceStorage unavailable for {model_id}: {_store_err}")

            try:
                from quantonium_os_src.engine.adaptive_scheduler import build_scheduler
                spec.scheduler = build_scheduler(
                    mdl, tok, device=str(device), storage=_storage
                )
                print(
                    f"[router] AdaptiveScheduler attached for {model_id}"
                    + (" (with resonance storage)" if _storage else " (dense fallback)")
                )
            except Exception as _sched_err:
                print(f"[router] AdaptiveScheduler unavailable for {model_id}: {_sched_err}")
        except Exception as e:
            spec.load_error = _format_model_load_error(model_id, e, compressed=False)
            if _is_windows_paging_error(e):
                print(
                    f"[router] Cannot load {model_id}: {spec.load_error}"
                )
            else:
                print(f"[router] Failed to load {model_id}: {e}")
        finally:
            spec.loading = False

    def _load_one_compressed(self, model_id: str, spec: "ModelSpec"):
        """Load a large model via RFTMW CompressedInferenceEngine to save RAM."""
        try:
            with self._load_lock:
                prepare_text_generation_runtime()
                from quantonium_os_src.engine.rftmw_inference import CompressedInferenceEngine

                path = self._resolve_path(model_id)
                print(f"[router] Loading {model_id} via RFTMW compression (saves RAM) ...")

                # Cache dir: store the compressed pack so recompression only happens once
                cache_dir = os.getenv("QUANTONIUM_RFTMW_CACHE_DIR", "").strip()
                if not cache_dir:
                    cache_dir = os.path.join(PROJECT_ROOT, "ai", "models", "rftmw_cache")
                os.makedirs(cache_dir, exist_ok=True)
                os.environ.setdefault("QUANTONIUM_RFTMW_CACHE_DIR", cache_dir)
                # Use bfloat16 for the initial load to halve peak RAM during compression
                os.environ.setdefault("QUANTONIUM_RFTMW_LOAD_DTYPE", "bfloat16")
                os.environ.setdefault("QUANTONIUM_LOCAL_ONLY", "1")

                engine = CompressedInferenceEngine(
                    model_name_or_path=path,
                    local_files_only=True,
                    device="cpu",
                )
                engine.compress_model(verbose=True)

            spec.compressed_engine = engine
            spec.tokenizer = engine._tokenizer
            spec.loaded = True
            spec.device = "cpu"
            print(f"[router] RFTMW-compressed: {model_id} ready (compressed weights in RAM)")

            # Attach ResonanceStorage on top of the already-compressed engine.
            # This promotes the compressed path from whole-model decompress to
            # selective per-block reconstruction driven by AdaptiveScheduler tiers.
            _storage = None
            try:
                from quantonium_os_src.engine.resonance_storage import ResonanceStorage
                _storage = ResonanceStorage.from_compressed_engine(
                    engine, model=None, verbose=True
                )
                spec.scheduler = None  # built below
            except Exception as _store_err:
                print(f"[router] ResonanceStorage (compressed path) unavailable: {_store_err}")

            try:
                from quantonium_os_src.engine.adaptive_scheduler import build_scheduler
                if _storage is not None:
                    spec.scheduler = build_scheduler(
                        _storage._model,
                        engine._tokenizer,
                        device="cpu",
                        storage=_storage,
                    )
                    print(f"[router] AdaptiveScheduler + ResonanceStorage attached (compressed path)")
            except Exception as _sched_err:
                print(f"[router] AdaptiveScheduler (compressed path) unavailable: {_sched_err}")
        except Exception as e:
            spec.load_error = _format_model_load_error(model_id, e, compressed=True)
            print(f"[router] RFTMW compression failed for {model_id}: {e}")
        finally:
            spec.loading = False

    def preload(self, model_id: str):
        """Start background load of a model (no-op if already loaded/loading)."""
        with self._lock:
            spec = self._specs.get(model_id)
            if spec is None or spec.loaded or spec.loading:
                return
        t = threading.Thread(target=self._load_one, args=(model_id,), daemon=True)
        t.start()

    def get(self, model_id: str, *, block_timeout: Optional[float] = None):
        """Return (model, tokenizer, compressed_engine) — blocks up to timeout if loading.
        For RFTMW-compressed models, model and tokenizer are None; compressed_engine is set."""
        with self._lock:
            spec = self._specs.get(model_id)
        if spec is None:
            raise KeyError(f"Model not registered: {model_id}")

        # Fast-path: if we already know it failed, don't wait at all.
        if spec.load_error:
            raise RuntimeError(f"Model failed to load: {spec.load_error}")

        if block_timeout is None:
            block_timeout = float(os.getenv("QUANTONIUM_ROUTER_LOAD_TIMEOUT_S", "120"))
        deadline = time.perf_counter() + float(block_timeout)
        while spec.loading and time.perf_counter() < deadline:
            time.sleep(0.05)

        if spec.load_error:
            raise RuntimeError(f"Model failed to load: {spec.load_error}")

        if not spec.loaded and not spec.loading:
            self._load_one(model_id)   # sync load if not preloaded

        while spec.loading and time.perf_counter() < deadline:
            time.sleep(0.05)

        if spec.load_error:
            raise RuntimeError(f"Model failed to load: {spec.load_error}")
        if not spec.loaded:
            raise RuntimeError(f"Timed out loading model {model_id}")
        return spec.model, spec.tokenizer, spec.compressed_engine

    def all_specs(self) -> List[ModelSpec]:
        with self._lock:
            return list(self._specs.values())


# ── Router ────────────────────────────────────────────────────────────────────

class ModelRouter:
    """
    Routes each prompt to the best local model for its task,
    applies RFT KV-cache compression, and returns the response.
    """

    def __init__(self, *, use_rft_kv: bool = True, rft_retain: float = 0.60):
        self._loader = _ModelLoader()
        self._use_rft_kv = use_rft_kv
        self._rft_retain = rft_retain
        self._registered: List[str] = []
        self._preload_done = False
        self._last_route_meta: Dict[str, Any] = {}

    # -- setup ----------------------------------------------------------------

    def _register_available_models(self):
        """Scan for all local models and register them."""
        from src.apps.ai_model_wrapper import discover_local_models
        from src.apps.model_defaults import get_chatbox_model_id

        candidates = discover_local_models()
        available_ids = {c.model_id for c in candidates}
        self._registered = []
        preferred_chatbox_model = get_chatbox_model_id()

        # Build full set of model_ids to register — union of registry + discovered
        all_ids = set(available_ids)
        for task_list in _TASK_PRIORITY.values():
            all_ids.update(task_list)
        if preferred_chatbox_model:
            all_ids.add(preferred_chatbox_model)

        for mid in all_ids:
            # Only register if actually available locally
            if mid not in available_ids and not os.path.isdir(mid):
                continue
            mid_lower = mid.lower()
            if "qwen" in mid_lower:
                tasks = [
                    TaskType.REASONING,
                    TaskType.MATH,
                    TaskType.SCIENCE,
                    TaskType.WRITING,
                    TaskType.CHAT,
                    TaskType.GENERAL,
                ]
                size = "1.7B" if "1.7" in mid else ("0.6B" if "0.6" in mid else "")
                label = f"Qwen3-{size} (reasoning/general)" if size else "Qwen3 (reasoning/general)"
            elif "codegen" in mid_lower:
                tasks = [
                    TaskType.CODE,
                    TaskType.REASONING,
                    TaskType.CHAT,
                    TaskType.GENERAL,
                    TaskType.WRITING,
                    TaskType.SCIENCE,
                    TaskType.MATH,
                ]
                label = "CodeGen-350M (local)"
            elif "tinyllama" in mid_lower:
                tasks = [
                    TaskType.CHAT,
                    TaskType.GENERAL,
                    TaskType.WRITING,
                ]
                label = "TinyLlama Chat (local)"
            elif "gpt-neo" in mid_lower or "gpt_neo" in mid_lower:
                tasks = [
                    TaskType.GENERAL,
                    TaskType.WRITING,
                    TaskType.REASONING,
                ]
                label = "GPT-Neo-1.3B (local)"
            elif "dialogpt" in mid_lower or "dialo" in mid_lower:
                tasks = [
                    TaskType.CHAT,
                    TaskType.GENERAL,
                    TaskType.WRITING,
                ]
                label = "DialoGPT-small (conversation)"
            else:
                tasks = [TaskType.GENERAL]
                label = mid.split("/")[-1]

            spec = ModelSpec(
                model_id=mid,
                label=label,
                tasks=tasks,
                system_prompt=_system_prompt_for(mid, tasks[0]),
                temperature=0.25 if "codegen" in mid_lower else 0.7,
                max_tokens=384 if "codegen" in mid_lower else 512,
            )
            self._loader.register(spec)
            self._registered.append(mid)

    def preload_all_background(self):
        """Kick off background loading of the highest-value registered models."""
        if not self._registered:
            self._register_available_models()
        from src.apps.model_defaults import get_chatbox_model_id
        preload_count = max(0, int(os.getenv("QUANTONIUM_ROUTER_PRELOAD_COUNT", "2")))
        preferred: List[str] = []
        preferred_chatbox_model = get_chatbox_model_id().strip()
        if preferred_chatbox_model and preferred_chatbox_model in self._registered:
            preferred.append(preferred_chatbox_model)
        # Prefer CODE first so the smallest reliable model (CodeGen-350M) loads before
        # larger models that may OOM. CHAT/GENERAL come after.
        for task in (
            TaskType.CODE,
            TaskType.GENERAL,
            TaskType.CHAT,
            TaskType.REASONING,
            TaskType.SCIENCE,
            TaskType.WRITING,
            TaskType.MATH,
        ):
            for mid in _TASK_PRIORITY.get(task, []):
                if mid in self._registered and mid not in preferred:
                    preferred.append(mid)
        for mid in self._registered:
            if mid in _ACTIVE_ROUTE_MODEL_IDS and mid not in preferred:
                preferred.append(mid)

        selected = preferred[:preload_count]
        for mid in selected:
            self._loader.preload(mid)
        self._preload_done = True
        rft_on = _check_rft()
        print(f"[router] Preloading {len(selected)}/{len(self._registered)} models in background. "
              f"RFT KV compression: {'ON' if rft_on else 'OFF (rft not available)'}")

    # -- routing ---------------------------------------------------------------

    def _pick_model_id(self, task: TaskType) -> str:
        """Return best available model_id for a task."""
        priority = _TASK_PRIORITY.get(task, [])
        specs = {s.model_id: s for s in self._loader.all_specs()}
        for mid in priority:
            spec = specs.get(mid)
            if spec is not None and not spec.load_error:
                return mid
        # fallback: any active routed model
        for spec in specs.values():
            if spec.model_id in _ACTIVE_ROUTE_MODEL_IDS and not spec.load_error:
                return spec.model_id
        if specs:
            for spec in specs.values():
                if spec.model_id in _ACTIVE_ROUTE_MODEL_IDS:
                    return spec.model_id
        raise RuntimeError("No local models registered.")

    def _generate_compressed(
        self,
        engine: Any,
        model_id: str,
        prompt: str,
        *,
        history: Optional[List[Tuple[str, str]]] = None,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Tuple[str, Dict[str, Any]]:
        """Generate via RFTMW CompressedInferenceEngine (decompress → generate → free)."""
        from src.apps.ai_model_wrapper import format_plain_prompt

        # Build full prompt with history (Qwen3 chat template if available)
        mid_lower = model_id.lower()
        tokenizer = engine._tokenizer
        if "qwen" in mid_lower and tokenizer is not None:
            messages = [{"role": "system", "content": system_prompt}]
            if history:
                for u, a in list(history)[-10:]:
                    if u: messages.append({"role": "user", "content": u.strip()})
                    if a: messages.append({"role": "assistant", "content": a.strip()})
            messages.append({"role": "user", "content": prompt.strip()})
            try:
                full_prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
            except Exception:
                full_prompt = format_plain_prompt(
                    prompt, history=history, system_prompt=system_prompt, max_turns=10
                )
        else:
            full_prompt = format_plain_prompt(
                prompt, history=history, system_prompt=system_prompt, max_turns=10
            )

        do_sample = float(temperature) > 0.0
        text = engine.restore_and_generate(
            full_prompt,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            do_sample=do_sample,
        )

        # Strip chat artifacts
        for stop in ["</s>", "</think>", "<think>", "<|user|>", "<|system|>",
                     "<|assistant|>", "<|im_end|>", "\nUser:", "\nSystem:", "<|eot_id|>"]:
            if stop in text:
                text = text.split(stop, 1)[0]

        return text.strip(), {
            "backend": "rftmw-compressed",
            "device": engine.device,
            "prompt_chars": len(prompt),
            "prompt_words": len(prompt.split()),
            "full_prompt_chars": len(full_prompt),
            "history_turns": len(history or []),
            "input_tokens": 0,   # not tracked in compressed path
            "output_tokens": len(text.split()),
            "used_rft_kv": False,
        }

    def _generate(
        self,
        model_id: str,
        prompt: str,
        *,
        history: Optional[List[Tuple[str, str]]] = None,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        cancel_event: Any = None,
    ) -> Tuple[str, Dict[str, Any]]:
        import torch as _torch
        if _cancel_requested(cancel_event):
            raise RuntimeError("Inference cancelled")
        model, tokenizer, compressed_engine = self._loader.get(model_id)
        spec = self._loader._specs.get(model_id)
        try:
            model_device_str = str(next(model.parameters()).device)
        except Exception:
            model_device_str = getattr(spec, "device", "cpu")

        # ── Adaptive scheduler path ────────────────────────────────────────────
        # When an AdaptiveScheduler is attached to this spec, use it instead of
        # the flat generate() call.  The scheduler estimates difficulty, selects
        # active blocks via BlockRegistry, monitors per-token entropy, and
        # escalates compute tier if uncertainty rises mid-generation.
        scheduler = spec.scheduler if spec is not None else None
        if scheduler is not None:
            task = classify_task(prompt)
            max_tokens_cap = _short_prompt_output_cap(prompt, task)
            # Build full prompt as usual (prompt formatting is unchanged)
            mid_lower = model_id.lower()
            if "tinyllama" in mid_lower and "chat" in mid_lower:
                from src.apps.ai_model_wrapper import format_chat_prompt
                full_prompt = format_chat_prompt(
                    prompt, history=history, system_prompt=system_prompt, max_turns=10
                )
            elif "codegen" in mid_lower or "dialogpt" in mid_lower or "gpt-neo" in mid_lower or "gpt_neo" in mid_lower:
                from src.apps.ai_model_wrapper import format_plain_prompt
                full_prompt = format_plain_prompt(
                    prompt, history=history, system_prompt=system_prompt, max_turns=10
                )
            else:
                from src.apps.ai_model_wrapper import format_prompt_auto
                full_prompt = format_prompt_auto(
                    prompt, history=history, system_prompt=system_prompt, max_turns=10
                )
            try:
                forced_tier = scheduler.tier_for(
                    prompt,
                    task_type=task,
                    history=history,
                )
                text, sched_stats = scheduler.generate(
                    full_prompt,
                    task_type=task,
                    history=history,
                    forced_tier=forced_tier,
                    cancel_event=cancel_event,
                    max_new_tokens_cap=max_tokens_cap,
                )
                print(
                    f"[router] adaptive "
                    f"tier_i={sched_stats.initial_tier} "
                    f"tier_f={sched_stats.final_tier} "
                    f"escalations={sched_stats.escalations} "
                    f"blocks={sched_stats.active_blocks} "
                    f"fidelity={sched_stats.reconstruction_fidelity:.2f} "
                    f"entropy={sched_stats.rolling_entropy_final:.2f} "
                    f"tokens={sched_stats.tokens_generated} "
                    f"latency={sched_stats.latency_s}s"
                )
                return text, {
                    "backend": "adaptive-scheduler",
                    "device": model_device_str,
                    "prompt_chars": len(prompt),
                    "prompt_words": len(prompt.split()),
                    "full_prompt_chars": len(full_prompt),
                    "history_turns": len(history or []),
                    "input_tokens": int(getattr(sched_stats, "input_tokens", 0) or 0),
                    "output_tokens": sched_stats.tokens_generated,
                    "used_rft_kv": False,
                    "tier_initial": sched_stats.initial_tier,
                    "tier_final": sched_stats.final_tier,
                    "escalations": sched_stats.escalations,
                    "active_blocks": sched_stats.active_blocks,
                    "reconstruction_fidelity": sched_stats.reconstruction_fidelity,
                    "rolling_entropy": sched_stats.rolling_entropy_final,
                }
            except Exception as _sched_gen_err:
                # Scheduler failed — fall through to legacy path
                print(f"[router] AdaptiveScheduler.generate() failed, falling back: {_sched_gen_err}")

        # ── RFTMW compressed path ──────────────────────────────────────────────
        # Large models (Qwen etc.) are stored compressed; decompress → generate → free.
        if compressed_engine is not None:
            return self._generate_compressed(
                compressed_engine, model_id, prompt,
                history=history, system_prompt=system_prompt,
                max_tokens=max_tokens, temperature=temperature, top_p=top_p,
            )

        model_device = next(model.parameters()).device

        # Build prompt
        mid_lower = model_id.lower()
        if "qwen" in mid_lower:
            # Qwen3 has its own chat template — use it directly for best results
            messages = [{"role": "system", "content": system_prompt}]
            if history:
                for u, a in list(history)[-10:]:
                    if u: messages.append({"role": "user",      "content": u.strip()})
                    if a: messages.append({"role": "assistant", "content": a.strip()})
            messages.append({"role": "user", "content": prompt.strip()})
            try:
                full_prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,  # disable chain-of-thought for speed
                )
            except Exception:
                from src.apps.ai_model_wrapper import format_chat_prompt
                full_prompt = format_chat_prompt(
                    prompt, history=history, system_prompt=system_prompt, max_turns=10
                )
        elif "tinyllama" in mid_lower and "chat" in mid_lower:
            from src.apps.ai_model_wrapper import format_chat_prompt
            full_prompt = format_chat_prompt(
                prompt, history=history, system_prompt=system_prompt, max_turns=10
            )
        elif "codegen" in mid_lower or "dialogpt" in mid_lower or "gpt-neo" in mid_lower or "gpt_neo" in mid_lower:
            from src.apps.ai_model_wrapper import format_plain_prompt
            full_prompt = format_plain_prompt(
                prompt, history=history, system_prompt=system_prompt, max_turns=10
            )
        else:
            from src.apps.ai_model_wrapper import format_prompt_auto
            full_prompt = format_prompt_auto(
                prompt, history=history, system_prompt=system_prompt, max_turns=10
            )

        inputs, prep_meta = prepare_generation_batch(
            tokenizer,
            full_prompt,
            model=model,
            device=model_device,
            max_new_tokens=max_tokens,
        )
        input_ids = inputs["input_ids"]
        # Always build an explicit all-ones mask so models with pad==eos don't warn
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            attention_mask = _torch.ones_like(input_ids)
        input_len = input_ids.shape[1]
        max_tokens = int(prep_meta["max_new_tokens"])
        task = classify_task(prompt)
        max_tokens_cap = _short_prompt_output_cap(prompt, task)
        if max_tokens_cap is not None:
            max_tokens = min(int(max_tokens), int(max_tokens_cap))
        do_sample = bool(float(temperature) > 0.0)
        stopping_criteria = _build_stopping_criteria(cancel_event)

        # Models that use absolute position IDs or have pad==eos don't support the
        # RFT KV prefill path: injecting past_key_values without a full attention_mask
        # causes corrupt generation (empty output / index out of bounds).
        _supports_rft_kv = not any(tag in mid_lower for tag in (
            "dialogpt", "dialo", "codegen",
        ))
        used_rft_kv = bool(self._use_rft_kv and _supports_rft_kv and input_len > 16 and _check_rft())

        if used_rft_kv:
            # Phase 1: context prefill — build KV cache
            with _torch.inference_mode():
                ctx_out = model(**inputs, use_cache=True)
            past_kv = ctx_out.past_key_values

            # Phase 2: RFT compress the KV cache
            past_kv = _compress_kv_rft(past_kv, self._rft_retain)

            # Phase 3: decode with compressed cache
            # Feed the last token with the compressed context
            last_token = input_ids[:, -1:]
            generate_kwargs = {
                "inputs": last_token,
                "past_key_values": past_kv,
                "max_new_tokens": int(max_tokens),
                "min_new_tokens": 1,
                "do_sample": do_sample,
                "repetition_penalty": 1.10,
                "no_repeat_ngram_size": 3,
                "pad_token_id": tokenizer.eos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "use_cache": True,
            }
            if do_sample:
                generate_kwargs["temperature"] = float(temperature)
                generate_kwargs["top_p"] = float(top_p)
            if stopping_criteria is not None:
                generate_kwargs["stopping_criteria"] = stopping_criteria
            with _torch.inference_mode():
                gen_out = model.generate(**generate_kwargs)
            new_tokens = gen_out[0][1:]  # skip the last input token we fed in
        else:
            # Standard generate (short prompts or models that don't support RFT KV path)
            generate_kwargs = {
                "input_ids": input_ids,
                "max_new_tokens": int(max_tokens),
                "min_new_tokens": 1,
                "do_sample": do_sample,
                "repetition_penalty": 1.10,
                "no_repeat_ngram_size": 3,
                "pad_token_id": tokenizer.eos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            generate_kwargs["attention_mask"] = attention_mask
            if do_sample:
                generate_kwargs["temperature"] = float(temperature)
                generate_kwargs["top_p"] = float(top_p)
            if stopping_criteria is not None:
                generate_kwargs["stopping_criteria"] = stopping_criteria
            with _torch.inference_mode():
                gen_out = model.generate(**generate_kwargs)
            new_tokens = gen_out[0][input_len:]

        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        # Strip chat formatting artifacts
        for stop in ["</s>", "</think>", "<think>", "<|user|>", "<|system|>", "<|assistant|>",
                     "<|im_end|>", "\nUser:", "\nSystem:", "<|eot_id|>"]:
            if stop in text:
                text = text.split(stop, 1)[0]

        return text.strip(), {
            "backend": "local-hf-router",
            "device": str(model_device),
            "prompt_chars": len(prompt),
            "prompt_words": len(prompt.split()),
            "full_prompt_chars": len(full_prompt),
            "history_turns": len(history or []),
            "input_tokens": int(prep_meta["input_tokens"] or input_len),
            "output_tokens": int(new_tokens.numel()) if hasattr(new_tokens, "numel") else len(new_tokens),
            "used_rft_kv": used_rft_kv,
        }

    def route(
        self,
        prompt: str,
        *,
        history: Optional[List[Tuple[str, str]]] = None,
        force_model_id: Optional[str] = None,
        cancel_event: Any = None,
    ) -> Tuple[str, float, str, str, Dict[str, Any]]:
        """
        Route prompt to best model.
        Returns (reply, confidence, model_id, task_name, route_meta).
        """
        if not self._registered:
            self._register_available_models()

        task = classify_task(prompt)
        specs = {s.model_id: s for s in self._loader.all_specs()}
        if force_model_id:
            candidate_ids = [force_model_id]
        else:
            candidate_ids = []
            for mid in _TASK_PRIORITY.get(task, []):
                if mid in specs:
                    candidate_ids.append(mid)
            for spec in specs.values():
                if spec.model_id in _ACTIVE_ROUTE_MODEL_IDS and spec.model_id not in candidate_ids:
                    candidate_ids.append(spec.model_id)

        last_error: Optional[Exception] = None
        for model_id in candidate_ids:
            spec = specs.get(model_id)
            if spec is not None and spec.load_error:
                last_error = RuntimeError(spec.load_error)
                if force_model_id:
                    break
                continue

            sys_prompt = _system_prompt_for(model_id, task)
            if spec is not None and "codegen" not in model_id.lower():
                sys_prompt = spec.system_prompt
            max_tokens = spec.max_tokens if spec else 512
            temperature = spec.temperature if spec else 0.7

            t0 = time.perf_counter()
            try:
                reply, route_meta = self._generate(
                    model_id,
                    prompt,
                    history=history,
                    system_prompt=sys_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    cancel_event=cancel_event,
                )
            except Exception as e:
                last_error = e
                if candidate_ids and model_id == candidate_ids[0] and "Timed out loading model" in str(e):
                    raise RuntimeError(
                        f"Primary model still warming up in RAM: {model_id}. "
                        "Leave the window open and retry once the initial load finishes."
                    ) from e
                print(f"[router] Route candidate failed for {model_id}: {e}")
                continue

            elapsed = time.perf_counter() - t0

            # Confidence heuristic: longer coherent replies = higher confidence
            words = len(reply.split())
            conf = min(0.95, 0.50 + words * 0.004) if words > 5 else 0.45
            label = spec.label if spec else model_id.split("/")[-1]
            route_meta = dict(route_meta)
            route_meta.update({
                "task": task.value,
                "model_id": model_id,
                "label": label,
                "elapsed_s": round(elapsed, 3),
                "reply_words": words,
            })
            self._last_route_meta = route_meta

            print(
                "[router] request "
                f"task={task.value} "
                f"model_id={model_id} "
                f"backend={route_meta['backend']} "
                f"rft_kv={'on' if route_meta['used_rft_kv'] else 'off'} "
                f"prompt_chars={route_meta['prompt_chars']} "
                f"input_tokens={route_meta['input_tokens']} "
                f"output_tokens={route_meta['output_tokens']} "
                f"time={elapsed:.1f}s"
            )

            return reply, conf, model_id, task.value, route_meta

        if last_error is not None:
            raise RuntimeError(str(last_error))
        raise RuntimeError("No routeable local model succeeded.")

    def available_models(self) -> List[Dict]:
        """Return list of {model_id, label, tasks, loaded} for UI display."""
        result = []
        for s in self._loader.all_specs():
            result.append({
                "model_id": s.model_id,
                "label": s.label,
                "tasks": [t.value for t in s.tasks],
                "loaded": s.loaded,
                "loading": s.loading,
                "error": s.load_error,
            })
        return result

    def last_route_meta(self) -> Dict[str, Any]:
        return dict(self._last_route_meta)


# ── Singleton ─────────────────────────────────────────────────────────────────

_router: Optional[ModelRouter] = None
_router_lock = threading.Lock()


def get_router(*, use_rft_kv: bool = True, rft_retain: float = 0.60) -> ModelRouter:
    global _router
    with _router_lock:
        if _router is None:
            # If the caller can warm torch on the main thread before model preload
            # starts, later worker-thread imports are more reliable on Windows.
            if (
                os.name == "nt"
                and "torch" not in sys.modules
                and threading.current_thread() is threading.main_thread()
            ):
                ok, detail = torch_import_healthcheck()
                if ok:
                    print(f"[router] Main-thread torch warmup: {detail}")
                else:
                    print(f"[router] Main-thread torch warmup failed: {detail}")
            _router = ModelRouter(use_rft_kv=use_rft_kv, rft_retain=rft_retain)
            _router._register_available_models()
            _router.preload_all_background()
    return _router
