from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import types
from typing import Any, Dict, Optional, Tuple


def _unsupported_factory(env_var: str):
    def _unsupported(*args, **kwargs):
        raise RuntimeError(f"Optional dependency imports are disabled via {env_var}")

    return _unsupported


def _make_stub_module(name: str, *, env_var: str, is_package: bool = False):
    mod = types.ModuleType(name)
    mod.__package__ = name if is_package else name.rsplit(".", 1)[0]
    mod.__spec__ = importlib.machinery.ModuleSpec(
        name,
        loader=None,
        is_package=is_package,
    )
    if is_package:
        mod.__path__ = []

    unsupported = _unsupported_factory(env_var)

    def _missing_attr(attr: str):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return unsupported

    mod.__getattr__ = _missing_attr
    return mod


def prepare_text_generation_runtime() -> None:
    """Keep Transformers on the text-only path in environments with broken SciPy/sklearn."""
    os.environ.setdefault("QUANTONIUM_DISABLE_SCIPY_IMPORTS", "1")
    os.environ.setdefault("QUANTONIUM_DISABLE_SKLEARN_IMPORTS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if os.getenv("QUANTONIUM_DISABLE_SKLEARN_IMPORTS", "0") == "1" and "sklearn.metrics" not in sys.modules:
        sklearn_mod = _make_stub_module(
            "sklearn",
            env_var="QUANTONIUM_DISABLE_SKLEARN_IMPORTS",
            is_package=True,
        )
        metrics_mod = _make_stub_module(
            "sklearn.metrics",
            env_var="QUANTONIUM_DISABLE_SKLEARN_IMPORTS",
        )
        sklearn_mod.metrics = metrics_mod
        sys.modules.setdefault("sklearn", sklearn_mod)
        sys.modules.setdefault("sklearn.metrics", metrics_mod)

    if os.getenv("QUANTONIUM_DISABLE_SCIPY_IMPORTS", "0") == "1" and "scipy.optimize" not in sys.modules:
        scipy_mod = _make_stub_module(
            "scipy",
            env_var="QUANTONIUM_DISABLE_SCIPY_IMPORTS",
            is_package=True,
        )
        for short_name in (
            "optimize",
            "stats",
            "special",
            "linalg",
            "ndimage",
            "fft",
            "signal",
            "interpolate",
        ):
            submodule = _make_stub_module(
                f"scipy.{short_name}",
                env_var="QUANTONIUM_DISABLE_SCIPY_IMPORTS",
            )
            setattr(scipy_mod, short_name, submodule)
            sys.modules.setdefault(f"scipy.{short_name}", submodule)
        sys.modules.setdefault("scipy", scipy_mod)


def _reasonable_int(value: Any) -> Optional[int]:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if parsed < 2 or parsed > 1_000_000:
        return None
    return parsed


def _object_attr(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def torch_import_healthcheck(
    *,
    python_executable: Optional[str] = None,
    timeout_s: Optional[float] = None,
) -> Tuple[bool, str]:
    """
    Check whether importing torch is safe.

    Fast path: if torch is already loaded in this process, return immediately.
    Second path: try importing torch directly in-process (catches import errors
    without a subprocess).
    Subprocess path: only used when a custom python_executable is given or the
    direct import succeeds but we still need an isolated check (rare).

    On Windows, spawning a subprocess that imports torch often hangs due to
    libiomp5md.dll OpenMP thread-pool initialization.  We therefore prefer the
    in-process check and only fall back to the subprocess for custom executables.
    """
    # 1. Already imported in this process — definitely works.
    torch_mod = sys.modules.get("torch")
    version = getattr(torch_mod, "__version__", None) if torch_mod is not None else None
    if version:
        return True, str(version)

    # 2. Try importing torch directly in this process before spawning anything.
    #    Set OMP/MKL thread caps first — libiomp5md.dll deadlocks on Windows
    #    when it tries to spin up a thread pool during DLL init.
    if python_executable is None:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        try:
            import importlib
            spec = importlib.util.find_spec("torch")
            if spec is None:
                return False, "torch is not installed"
            import torch as _torch_probe  # noqa: PLC0415
            ver = getattr(_torch_probe, "__version__", "ok")
            return True, str(ver)
        except Exception as exc:
            return False, str(exc)

    # 3. Custom executable — fall back to subprocess check with OMP fix.
    if timeout_s is None:
        raw_timeout = os.getenv("QUANTONIUM_TORCH_IMPORT_TIMEOUT_S", "").strip()
        try:
            timeout_s = float(raw_timeout) if raw_timeout else 20.0
        except ValueError:
            timeout_s = 20.0

    # OMP/MKL thread-pool init can deadlock in a subprocess on Windows when
    # libiomp5md.dll or MKL tries to spin up multiple threads at startup.
    healthcheck_env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    try:
        proc = subprocess.run(
            [
                python_executable,
                "-c",
                "import torch; print(getattr(torch, '__version__', 'ok'))",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=healthcheck_env,
        )
        if proc.returncode == 0:
            return True, (proc.stdout or "").strip()
        msg = (proc.stderr or proc.stdout or "").strip()
        return False, msg or f"torch import failed (exit {proc.returncode})"
    except subprocess.TimeoutExpired:
        return False, "torch import timed out"
    except Exception as exc:  # pragma: no cover - defensive
        return False, str(exc)


def infer_max_context_tokens(
    *,
    tokenizer: Any = None,
    model: Any = None,
    config: Any = None,
    default: int = 2048,
) -> int:
    """Return the smallest reasonable context limit advertised by the model stack."""
    candidates = []
    for source in (getattr(model, "config", None), config):
        for name in ("max_position_embeddings", "n_positions", "max_sequence_length", "seq_length", "n_ctx"):
            value = _reasonable_int(_object_attr(source, name))
            if value is not None:
                candidates.append(value)
    value = _reasonable_int(_object_attr(tokenizer, "model_max_length"))
    if value is not None:
        candidates.append(value)
    return min(candidates) if candidates else int(default)


def clamp_generation_to_context(max_context_tokens: int, max_new_tokens: int) -> Tuple[int, int]:
    """Clamp prompt and generation lengths so input + output fits the context window."""
    context_window = _reasonable_int(max_context_tokens) or 2048
    requested_new_tokens = max(1, int(max_new_tokens or 1))
    effective_new_tokens = min(requested_new_tokens, context_window - 1)
    input_token_limit = max(1, context_window - effective_new_tokens)
    return input_token_limit, effective_new_tokens


def prepare_generation_batch(
    tokenizer: Any,
    text: str,
    *,
    max_new_tokens: int,
    model: Any = None,
    config: Any = None,
    device: Any = None,
    padding: bool = False,
    append_eos_token: bool = False,
):
    """Tokenize with left truncation so older context is dropped before generation."""
    rendered = text
    eos_token = getattr(tokenizer, "eos_token", None)
    if append_eos_token and eos_token:
        rendered = f"{rendered}{eos_token}"

    context_window = infer_max_context_tokens(tokenizer=tokenizer, model=model, config=config)
    input_token_limit, effective_new_tokens = clamp_generation_to_context(
        context_window,
        max_new_tokens,
    )

    original_side = getattr(tokenizer, "truncation_side", "right")
    try:
        if hasattr(tokenizer, "truncation_side"):
            tokenizer.truncation_side = "left"
        batch = tokenizer(
            rendered,
            return_tensors="pt",
            padding=padding,
            truncation=True,
            max_length=input_token_limit,
        )
    finally:
        if hasattr(tokenizer, "truncation_side"):
            tokenizer.truncation_side = original_side

    if device is not None and hasattr(batch, "to"):
        batch = batch.to(device)

    input_tokens = 0
    input_ids = batch.get("input_ids") if isinstance(batch, dict) else None
    if input_ids is not None and hasattr(input_ids, "shape") and len(input_ids.shape) >= 2:
        input_tokens = int(input_ids.shape[1])

    return batch, {
        "context_window": context_window,
        "input_token_limit": input_token_limit,
        "input_tokens": input_tokens,
        "max_new_tokens": effective_new_tokens,
    }


def pick_preferred_dtype(torch: Any, device: Any):
    """Return a sensible model-load dtype for the active device."""
    raw = os.getenv("QUANTONIUM_LOCAL_LOAD_DTYPE", "auto").strip().lower()
    if raw in {"", "auto"}:
        device_type = getattr(device, "type", str(device)).lower()
        if device_type == "cuda":
            try:
                if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                    return torch.bfloat16
            except Exception:
                pass
            return torch.float16
        if device_type == "mps":
            return torch.float16
        # CPU: default to float16 to halve RAM usage (3.4GB -> 1.7GB for 1.7B models).
        # Training ops that need float32 precision will upcast via AMP automatically.
        # Override: QUANTONIUM_LOCAL_LOAD_DTYPE=float32 to disable.
        return torch.float16

    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "none": None,
    }
    return mapping.get(raw, torch.float32)


def build_model_load_kwargs(torch: Any, device: Any, *, local_files_only: bool) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"local_files_only": bool(local_files_only)}
    if (
        os.getenv("QUANTONIUM_MODEL_LOW_CPU_MEM_USAGE", "1") != "0"
        and importlib.util.find_spec("accelerate") is not None
    ):
        kwargs["low_cpu_mem_usage"] = True

    dtype = pick_preferred_dtype(torch, device)
    if dtype is not None:
        kwargs["dtype"] = dtype
    return kwargs
