# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025 Luis M. Minier / quantoniumos
"""Local LLM wrapper for on-device chat.

Design goals
- Works fully offline (no API calls).
- Uses HuggingFace Transformers locally.
- Supports optional LoRA adapters for local fine-tuning.

Notes
- Default model is kept small for CPU use. You can override with env vars.
"""

from __future__ import annotations

import os
import sys
import json
import re
import numpy as np
from typing import Any, Dict, Iterable, List, Optional, Tuple
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.apps.transformers_runtime import (
    build_model_load_kwargs,
    prepare_generation_batch,
    prepare_text_generation_runtime,
    torch_import_healthcheck,
)
from src.apps.model_defaults import DEFAULT_CHATBOX_MODEL_ID

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_AUTO_MODEL_PREFERENCE = (
    DEFAULT_CHATBOX_MODEL_ID,
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen3-1.7B",
)


def _repo_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def _default_hf_home() -> str:
    return str(_repo_path("ai", "hf_cache"))


def _resolve_local_fs_path(target: str) -> str:
    value = (target or "").strip()
    if not value:
        return ""
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((PROJECT_ROOT / path).resolve())

# Add native module path
native_build_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'rftmw_native', 'build'))
if native_build_path not in sys.path:
    sys.path.insert(0, native_build_path)

try:
    import rftmw_native
    HAS_NATIVE_RFT = True
    if os.getenv("QUANTONIUM_DEBUG_NATIVE") == "1":
        print("Native RFTMW engine loaded (AVX2/AVX-512)")
except ImportError:
    HAS_NATIVE_RFT = False
    # Only warn if not already printed
    pass

# Import fast quantum loader
try:
    from src.apps.fast_quantum_loader import fast_load_quantum_weights
    HAS_FAST_LOADER = True
except (ImportError, OSError):
    HAS_FAST_LOADER = False

TORCH_AVAILABLE: Optional[bool] = None
torch = None  # type: ignore[assignment]
AutoModelForCausalLM = None  # type: ignore[assignment]
AutoTokenizer = None  # type: ignore[assignment]

_model = None
_tokenizer = None
_device = None


@dataclass(frozen=True)
class LocalModelCandidate:
    model_id: str
    source: str  # "repo_dir" | "hf_cache"
    detail: str


@dataclass(frozen=True)
class LocalModelCompatibilityStatus:
    supported: bool
    weight_format: str
    requires_torch: str
    reason: str
    model_id: str
    resolved_path: str
    torch_version: str


def _torch_import_healthcheck(timeout_s: Optional[float] = None) -> tuple[bool, str]:
    return torch_import_healthcheck(timeout_s=timeout_s)


def _version_tuple(version: str) -> tuple[int, int, int]:
    nums = [int(part) for part in re.findall(r"\d+", version or "")[:3]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])


def _torch_version_string(*, override: Optional[str] = None) -> str:
    if override is not None:
        return override.strip()
    if torch is not None:
        return str(getattr(torch, "__version__", "") or "").strip()
    ok, detail = _torch_import_healthcheck()
    return detail.strip() if ok else ""


def _hf_cache_snapshot_dir(model_id: str, *, hf_home: Optional[str] = None) -> str:
    model_id = (model_id or "").strip()
    if "/" not in model_id:
        return ""
    org, repo = model_id.split("/", 1)
    home = (hf_home or os.getenv("HF_HOME") or _default_hf_home()).strip()
    hub_root = Path(home) / "hub" / f"models--{org}--{repo.replace('/', '--')}" / "snapshots"
    if not hub_root.is_dir():
        return ""
    snapshots = [p for p in hub_root.iterdir() if p.is_dir()]
    if not snapshots:
        return ""
    snapshots.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    return str(snapshots[0])


def _looks_like_local_path(target: str) -> bool:
    value = (target or "").strip()
    if not value:
        return False
    if "\\" in value or value.startswith("."):
        return True
    if value.startswith(("ai/", "src/", "data/", "tests/")):
        return True
    return value.count("/") > 1


def _should_force_local_only(model_id: str) -> bool:
    value = (model_id or "").strip()
    if not value:
        return False
    if _looks_like_local_path(value):
        return True
    resolved = resolve_local_model_dir(value)
    return bool(resolved and Path(resolved).is_dir() and str(resolved).startswith(str(PROJECT_ROOT)))


def resolve_local_model_dir(model_id: Optional[str] = None, *, hf_home: Optional[str] = None) -> str:
    candidate = (model_id or get_configured_model_id() or "").strip()
    if candidate.lower() in {"auto", "auto_best"}:
        candidate = get_configured_model_id()
    if not candidate:
        return ""
    local_candidate = _resolve_local_fs_path(candidate) if _looks_like_local_path(candidate) else candidate
    if local_candidate and os.path.isdir(local_candidate):
        return local_candidate
    return _hf_cache_snapshot_dir(candidate, hf_home=hf_home)


def inspect_local_model_compatibility(
    model_id: Optional[str] = None,
    *,
    local_only: bool = False,
    torch_version_override: Optional[str] = None,
    hf_home: Optional[str] = None,
) -> LocalModelCompatibilityStatus:
    target = (model_id or get_configured_model_id() or "").strip()
    if target.lower() in {"auto", "auto_best"}:
        target = get_configured_model_id()
    resolved_path = resolve_local_model_dir(target, hf_home=hf_home)
    torch_version = _torch_version_string(override=torch_version_override)

    if not resolved_path:
        reason = "Model files were not found in a local model directory or HF cache snapshot."
        if _looks_like_local_path(target):
            return LocalModelCompatibilityStatus(
                supported=False,
                weight_format="unknown",
                requires_torch="",
                reason="The selected local model directory was not found.",
                model_id=target,
                resolved_path="",
                torch_version=torch_version,
            )
        if not local_only:
            reason = "Model files could not be inspected locally; runtime compatibility is unknown until load."
            return LocalModelCompatibilityStatus(
                supported=True,
                weight_format="unknown",
                requires_torch="",
                reason=reason,
                model_id=target,
                resolved_path="",
                torch_version=torch_version,
            )
        return LocalModelCompatibilityStatus(
            supported=False,
            weight_format="unknown",
            requires_torch="",
            reason=reason,
            model_id=target,
            resolved_path="",
            torch_version=torch_version,
        )

    model_dir = Path(resolved_path)
    if not (model_dir / "config.json").exists():
        return LocalModelCompatibilityStatus(
            supported=False,
            weight_format="unknown",
            requires_torch="",
            reason="Model directory is missing config.json.",
            model_id=target,
            resolved_path=resolved_path,
            torch_version=torch_version,
        )

    has_tokenizer = any(
        (model_dir / name).exists()
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "spiece.model")
    )
    if not has_tokenizer:
        return LocalModelCompatibilityStatus(
            supported=False,
            weight_format="unknown",
            requires_torch="",
            reason="Model directory is missing tokenizer files.",
            model_id=target,
            resolved_path=resolved_path,
            torch_version=torch_version,
        )

    safetensors_files = sorted(model_dir.glob("*.safetensors"))
    bin_file = model_dir / "pytorch_model.bin"
    if safetensors_files:
        return LocalModelCompatibilityStatus(
            supported=True,
            weight_format="safetensors",
            requires_torch="",
            reason="Compatible local checkpoint detected.",
            model_id=target,
            resolved_path=resolved_path,
            torch_version=torch_version,
        )

    if bin_file.exists():
        min_torch = "2.6"
        if _version_tuple(torch_version) < _version_tuple(min_torch):
            return LocalModelCompatibilityStatus(
                supported=False,
                weight_format="bin",
                requires_torch=min_torch,
                reason=(
                    "This model only provides pytorch_model.bin. "
                    f"Use torch>={min_torch} or switch to a safetensors checkpoint."
                ),
                model_id=target,
                resolved_path=resolved_path,
                torch_version=torch_version,
            )
        return LocalModelCompatibilityStatus(
            supported=True,
            weight_format="bin",
            requires_torch=min_torch,
            reason="Compatible .bin checkpoint detected.",
            model_id=target,
            resolved_path=resolved_path,
            torch_version=torch_version,
        )

    return LocalModelCompatibilityStatus(
        supported=False,
        weight_format="unknown",
        requires_torch="",
        reason="No supported weight files were found in the model directory.",
        model_id=target,
        resolved_path=resolved_path,
        torch_version=torch_version,
    )


def _lazy_import_torch_transformers() -> None:
    global TORCH_AVAILABLE, torch, AutoModelForCausalLM, AutoTokenizer
    if TORCH_AVAILABLE is True:
        return
    if TORCH_AVAILABLE is False:
        raise RuntimeError("PyTorch/Transformers unavailable in this environment.")

    ok, detail = _torch_import_healthcheck()
    if not ok:
        TORCH_AVAILABLE = False
        raise RuntimeError(
            "PyTorch healthcheck failed. "
            f"Details: {detail}"
        )

    prepare_text_generation_runtime()
    import torch as _torch
    from transformers import AutoModelForCausalLM as _AutoModelForCausalLM
    from transformers import AutoTokenizer as _AutoTokenizer

    torch = _torch
    AutoModelForCausalLM = _AutoModelForCausalLM
    AutoTokenizer = _AutoTokenizer
    TORCH_AVAILABLE = True


def clear_model_cache() -> None:
    global _model, _tokenizer, _device
    _model = None
    _tokenizer = None
    _device = None


def set_model_id(model_id: str) -> None:
    os.environ["QUANTONIUM_MODEL_ID"] = (model_id or "").strip()
    clear_model_cache()


def _discover_repo_hf_models() -> list[LocalModelCandidate]:
    """Discover HF-style models stored in-repo under ai/models/huggingface/*."""
    root = _repo_path("ai", "models", "huggingface")
    out: list[LocalModelCandidate] = []
    if not root.is_dir():
        return out
    for name in sorted(os.listdir(root)):
        p = root / name
        if not p.is_dir():
            continue
        # Heuristic: config.json present means transformers-compatible.
        if (p / "config.json").exists():
            out.append(
                LocalModelCandidate(
                    model_id=f"ai/models/huggingface/{name}",
                    source="repo_dir",
                    detail=name,
                )
            )
    return out


def _discover_hf_cache_models() -> list[LocalModelCandidate]:
    """Discover models available in the local HF cache (HF_HOME/hub/models--*)."""
    hf_home = os.getenv("HF_HOME", "").strip() or _default_hf_home()
    hub = os.path.join(hf_home, "hub")
    out: list[LocalModelCandidate] = []
    if not os.path.isdir(hub):
        return out
    for name in sorted(os.listdir(hub)):
        if not name.startswith("models--"):
            continue
        # models--ORG--REPO -> ORG/REPO
        parts = name.split("--")
        if len(parts) < 3:
            continue
        org = parts[1]
        repo = "--".join(parts[2:])  # repo names can contain '--' in theory
        repo_id = f"{org}/{repo}"
        snapshots = os.path.join(hub, name, "snapshots")
        if os.path.isdir(snapshots) and any(os.path.isdir(os.path.join(snapshots, d)) for d in os.listdir(snapshots)):
            out.append(LocalModelCandidate(model_id=repo_id, source="hf_cache", detail=name))
    return out


def discover_local_models() -> list[LocalModelCandidate]:
    """Return a stable, de-duplicated list of local model candidates."""
    candidates = _discover_repo_hf_models() + _discover_hf_cache_models()
    seen: set[str] = set()
    out: list[LocalModelCandidate] = []
    for c in candidates:
        if c.model_id in seen:
            continue
        seen.add(c.model_id)
        out.append(c)
    return out


def local_model_diagnostics() -> Dict[str, Any]:
    """Return repo-root anchored local model discovery diagnostics."""
    hf_home = os.getenv("HF_HOME", "").strip() or _default_hf_home()
    repo_model_dir = _repo_path("ai", "models", "huggingface")
    hf_hub_dir = Path(hf_home) / "hub"
    discovered = discover_local_models()
    return {
        "repo_root": str(PROJECT_ROOT),
        "repo_model_dir": str(repo_model_dir),
        "hf_cache_path": hf_home,
        "hf_hub_dir": str(hf_hub_dir),
        "model_search_dirs": [str(repo_model_dir), str(hf_hub_dir)],
        "discovered_model_count": len(discovered),
        "discovered_model_ids": [c.model_id for c in discovered],
    }


def get_configured_model_id() -> str:
    env = os.getenv("QUANTONIUM_MODEL_ID")
    if env and env.strip():
        val = env.strip()
        if val.lower() not in {"auto", "auto_best"}:
            return val

    # Auto-select best available local model.
    # Preference heuristic:
    # 1) Explicit active-stack preference (CodeGen -> TinyLlama -> Qwen)
    # 2) Chat/instruct checkpoints in HF cache
    # 3) Any HF-cache checkpoint
    # 4) In-repo HF directory models
    candidates = discover_local_models()
    if candidates:
        def score(c: LocalModelCandidate) -> tuple[int, int, str]:
            mid = c.model_id.lower()
            try:
                preferred_rank = _AUTO_MODEL_PREFERENCE.index(c.model_id)
            except ValueError:
                preferred_rank = len(_AUTO_MODEL_PREFERENCE)
            is_chat = int(("chat" in mid) or ("instruct" in mid))
            is_cache = int(c.source == "hf_cache")
            return (preferred_rank, -is_chat, -is_cache, mid)

        best = sorted(candidates, key=score)[0]
        return best.model_id

    # Fallback to a public id (may require network if not cached).
    return DEFAULT_CHATBOX_MODEL_ID


def _resolve_quantum_weights_path() -> Optional[str]:
    env_path = os.getenv("QUANTONIUM_QUANTUM_WEIGHTS_JSON", "").strip()
    if env_path:
        resolved = _resolve_local_fs_path(env_path)
        return resolved if os.path.exists(resolved) else env_path

    candidates = [
        "ai/models/quantum/tinyllama_real_quantum_compressed.json",
        "data/parameters/quantum_models/tinyllama_real_quantum_compressed.json",
    ]
    for path in candidates:
        resolved = _resolve_local_fs_path(path)
        if os.path.exists(resolved):
            return resolved
    return None


def _pick_device() -> torch.device:
    _lazy_import_torch_transformers()
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def apply_quantum_weights(model: torch.nn.Module, json_path: str):
    """Decompress and inject quantum weights from JSON into the model."""
    _lazy_import_torch_transformers()
    print(f"Decompressing quantum weights from {json_path}...")
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # Group states by layer
        layer_states = {}
        for state in data.get('quantum_states', []):
            name = state['layer_name']
            if name not in layer_states:
                layer_states[name] = []
            layer_states[name].append(state)
            
        print(f"   Found quantum states for {len(layer_states)} layers.")
        
        # Apply to model
        print(f"   Reconstructing weights for {len(layer_states)} layers...")
        with torch.no_grad():
            for i, (name, param) in enumerate(model.named_parameters()):
                if name in layer_states:
                    states = layer_states[name]
                    if not states:
                        continue
                    if i % 5 == 0:
                        print(f"   ... processing layer {i+1}/{len(list(model.named_parameters()))}: {name} ({len(states)} states)")
                    
                    # Reconstruct using RFT Wave Summation: W = Sum(A * cos(F * t + P))
                    
                    # Create time index vector [0, 1, ..., numel-1]
                    numel = param.numel()
                    t = torch.arange(numel, device=param.device, dtype=torch.float32)
                    
                    # Initialize reconstruction
                    reconstructed = torch.zeros(numel, device=param.device, dtype=torch.float32)
                    
                    # Vectorized Batch Reconstruction (High Performance)
                    # Convert state lists to tensors for batch processing
                    s_amps = torch.tensor([s['amplitude'] for s in states], device=param.device, dtype=torch.float32)
                    s_freqs = torch.tensor([s['resonance_freq'] for s in states], device=param.device, dtype=torch.float32)
                    s_phases = torch.tensor([s['phase'] for s in states], device=param.device, dtype=torch.float32)
                    
                    used_native = False

                    # Use Native RFT Engine if available for O(N log N) speedup
                    if HAS_NATIVE_RFT:
                        # Native engine uses optimized assembly kernels (AVX-512/AVX2)
                        # This replaces the O(N*K) summation with O(N log N) transform
                        try:
                            # Create engine for this layer size
                            engine = rftmw_native.RFTMWEngine(max_size=numel)
                            
                            # Construct frequency domain spectrum
                            # Map resonance frequencies to spectral bins
                            # freq = 2*pi*k/N -> k = freq*N/(2*pi)
                            k_indices = (s_freqs * numel / (2 * 3.14159)).long() % numel
                            
                            # Add spectral components (amplitude * e^(i*phase))
                            # spectrum[k] += A * exp(i*P)
                            # Use complex64 for compatibility with native engine
                            spectral_vals = (s_amps * torch.exp(1j * s_phases)).to(torch.complex128)
                            
                            # Create spectrum on CPU for native interop
                            spectrum_np = torch.zeros(numel, dtype=torch.complex128).numpy()
                            
                            # Accumulate spectral values (using numpy for simplicity with native)
                            # Note: In production, we'd use index_add_ on GPU then transfer
                            k_np = k_indices.cpu().numpy()
                            vals_np = spectral_vals.cpu().numpy()
                            np.add.at(spectrum_np, k_np, vals_np)
                            
                            # Inverse RFT Transform (Fast C++ Execution)
                            reconstructed_np = engine.inverse(spectrum_np)
                            
                            # Copy back to tensor
                            reconstructed = torch.from_numpy(reconstructed_np).to(param.device, dtype=torch.float32)
                            used_native = True
                            
                        except Exception as e:
                            # print(f"Native RFT error: {e}, falling back to PyTorch batching")
                            # Fallback to batch processing below
                            pass

                    # Fallback if Native failed
                    if not used_native:
                        # Process in batches to manage memory while maximizing speed
                        batch_size = 256 # Increased batch size for speed
                        for i in range(0, len(states), batch_size):
                            b_amps = s_amps[i:i+batch_size].unsqueeze(1)   # [B, 1]
                            b_freqs = s_freqs[i:i+batch_size].unsqueeze(1) # [B, 1]
                            b_phases = s_phases[i:i+batch_size].unsqueeze(1) # [B, 1]
                            
                            # Compute wave batch: A * cos(F*t + P)
                            # Broadcasting: [B, 1] op [N] -> [B, N]
                            waves = b_amps * torch.cos(b_freqs * t + b_phases)
                            
                            # Sum across batch and add to reconstruction
                            reconstructed.add_(waves.sum(dim=0))
                    
                    # Reshape and inject into model
                    param.copy_(reconstructed.view(param.shape))
                    
        print("Quantum weights injected successfully (RFT wave reconstruction complete).")
        
    except Exception as e:
        print(f"Error applying quantum weights: {e}")
        print("   Falling back to standard weights.")


def get_model() -> Tuple[torch.nn.Module, "AutoTokenizer"]:
    """Load (and cache) the local model + tokenizer.

Env vars
- QUANTONIUM_MODEL_ID: HF model id (default: distilgpt2)
- QUANTONIUM_LORA_PATH: optional PEFT adapter path
- QUANTONIUM_LOCAL_ONLY=1: load only from local cache (no downloads)
"""
    global _model, _tokenizer, _device

    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer

    _lazy_import_torch_transformers()

    # Using TinyLlama for better chat quality (slower on CPU but smarter)
    model_id = get_configured_model_id()
    local_only = (os.getenv("QUANTONIUM_LOCAL_ONLY") == "1") or _should_force_local_only(model_id)
    lora_path = os.getenv("QUANTONIUM_LORA_PATH")

    compat = inspect_local_model_compatibility(model_id, local_only=local_only)
    if not compat.supported:
        raise RuntimeError(compat.reason)
    load_target = compat.resolved_path or model_id

    if local_only:
        # Transformers may still attempt lightweight HEAD requests unless forced offline.
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("QUANTONIUM_LOCAL_ONLY", "1")
    
    _device = _pick_device()

    print(f"Loading local model: {model_id} (target={load_target}, device={_device})")
    try:
        _tokenizer = AutoTokenizer.from_pretrained(load_target, local_files_only=local_only)
        _model = AutoModelForCausalLM.from_pretrained(
            load_target,
            **build_model_load_kwargs(torch, _device, local_files_only=local_only),
        )
    except Exception as e:
        if local_only:
            compat_now = inspect_local_model_compatibility(model_id, local_only=True)
            if compat_now.supported and compat_now.resolved_path:
                detail = (
                    f"Local checkpoint exists at {compat_now.resolved_path}, "
                    "but this environment could not load it."
                )
                err_text = str(e).strip()
                if "paging file" in err_text.lower() or "1455" in err_text:
                    detail = (
                        f"Local checkpoint exists at {compat_now.resolved_path}, "
                        "but Windows virtual memory is too small to load it "
                        "(os error 1455: paging file too small)."
                    )
                raise RuntimeError(
                    f"{detail} Original error: {type(e).__name__}: {e}"
                ) from e
            raise RuntimeError(
                "QUANTONIUM_LOCAL_ONLY=1 is set, but the model isn't available in the local HF cache. "
                "Run: python src/apps/cache_local_llm.py --model <id> --cache-dir ai/hf_cache (while online), "
                "then run again with HF_HOME=ai/hf_cache QUANTONIUM_LOCAL_ONLY=1. "
                f"Original error: {type(e).__name__}: {e}"
            ) from e
        raise

    # Ensure pad token exists for generation
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    _model.eval()
    _model.requires_grad_(False)
    _model.to(_device)

    quantum_path = _resolve_quantum_weights_path()
    if quantum_path:
        if not os.path.exists(quantum_path):
            raise RuntimeError(
                "QUANTONIUM_QUANTUM_WEIGHTS_JSON is set but file was not found: "
                f"{quantum_path}"
            )
        print(f"Loading quantum/RFT weight file: {quantum_path}")
        try:
            if HAS_FAST_LOADER:
                use_cache = os.getenv("QUANTONIUM_QUANTUM_CACHE", "1") != "0"
                loaded = fast_load_quantum_weights(quantum_path, _model, use_cache=use_cache)
                if not loaded:
                    apply_quantum_weights(_model, quantum_path)
            else:
                apply_quantum_weights(_model, quantum_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load quantum/RFT weights from {quantum_path}: {type(e).__name__}: {e}"
            ) from e
    else:
        print("Using standard model weights (fast mode)")

    # Optional: load LoRA adapter if configured
    if lora_path:
        try:
            from peft import PeftModel

            print(f"Loading LoRA adapter: {lora_path}")
            _model = PeftModel.from_pretrained(_model, lora_path)
            _model.eval()
            _model.to(_device)
        except Exception as e:
            print(f"LoRA adapter load failed: {type(e).__name__}: {e}")

    return _model, _tokenizer


def build_chat_messages(
    user_text: str,
    history: Optional[Iterable[Tuple[str, str]]] = None,
    system_prompt: Optional[str] = None,
    max_turns: int = 6,
) -> List[dict[str, str]]:
    system_text = (
        system_prompt.strip()
        if system_prompt and system_prompt.strip()
        else "You are a helpful AI assistant running on quantoniumos."
    )
    messages: List[dict[str, str]] = [{"role": "system", "content": system_text}]

    if history:
        turns = list(history)[-max_turns:]
        for user_msg, assistant_msg in turns:
            if user_msg:
                messages.append({"role": "user", "content": user_msg.strip()})
            if assistant_msg:
                messages.append({"role": "assistant", "content": assistant_msg.strip()})

    messages.append({"role": "user", "content": user_text.strip()})
    return messages


def _render_messages_with_chat_template(tokenizer, messages: List[dict[str, str]]) -> Optional[str]:
    if not getattr(tokenizer, "chat_template", None):
        return None
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return rendered if isinstance(rendered, str) and rendered.strip() else None
    except Exception:
        return None


def _fallback_prompt_from_messages(messages: List[dict[str, str]]) -> str:
    parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"System: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"User: {content}")
    if not messages or str(messages[-1].get("role", "")).strip().lower() != "assistant":
        parts.append("Assistant:")
    return "\n".join(parts)


def _prepare_generation_inputs(
    tokenizer,
    *,
    prompt: Optional[str] = None,
    messages: Optional[List[dict[str, str]]] = None,
    model=None,
    config=None,
    max_tokens: int = 160,
):
    rendered = None
    if messages:
        rendered = _render_messages_with_chat_template(tokenizer, messages)
        if rendered is None:
            rendered = _fallback_prompt_from_messages(messages)
    elif prompt is not None:
        rendered = prompt
    else:
        raise ValueError("Either prompt or messages must be provided.")
    return prepare_generation_batch(
        tokenizer,
        rendered,
        model=model,
        config=config,
        device=_device,
        max_new_tokens=max_tokens,
    )


def format_chat_prompt(
    user_text: str,
    history: Optional[Iterable[Tuple[str, str]]] = None,
    system_prompt: Optional[str] = None,
    max_turns: int = 6,
) -> str:
    """ChatML format for TinyLlama-Chat."""
    # TinyLlama uses ChatML format:
    # <|system|>\n{system}</s>\n<|user|>\n{user}</s>\n<|assistant|>\n
    
    parts: List[str] = []
    
    # System prompt
    if system_prompt:
        parts.append(f"<|system|>\n{system_prompt.strip()}</s>")
    else:
        parts.append("<|system|>\nYou are a helpful AI assistant running on quantoniumos.</s>")
    
    # History
    if history:
        turns = list(history)[-max_turns:]
        for u, a in turns:
            if u:
                parts.append(f"<|user|>\n{u.strip()}</s>")
            if a:
                parts.append(f"<|assistant|>\n{a.strip()}</s>")
    
    # Current user message
    parts.append(f"<|user|>\n{user_text.strip()}</s>")
    parts.append("<|assistant|>")
    
    return "\n".join(parts)


def format_plain_prompt(
    user_text: str,
    history: Optional[Iterable[Tuple[str, str]]] = None,
    system_prompt: Optional[str] = None,
    max_turns: int = 6,
) -> str:
    parts: List[str] = []
    if system_prompt:
        parts.append(f"System: {system_prompt.strip()}")

    if history:
        turns = list(history)[-max_turns:]
        for u, a in turns:
            if u:
                parts.append(f"User: {u.strip()}")
            if a:
                parts.append(f"Assistant: {a.strip()}")

    parts.append(f"User: {user_text.strip()}")
    parts.append("Assistant:")
    return "\n".join(parts)


def format_prompt_auto(
    user_text: str,
    history: Optional[Iterable[Tuple[str, str]]] = None,
    system_prompt: Optional[str] = None,
    max_turns: int = 6,
) -> str:
    model_id = get_configured_model_id().lower()
    if "tinyllama" in model_id and "chat" in model_id:
        return format_chat_prompt(user_text, history=history, system_prompt=system_prompt, max_turns=max_turns)
    if any(tag in model_id for tag in ("qwen", "phi")) and any(tag in model_id for tag in ("chat", "instruct", "reasoning")):
        return format_chat_prompt(user_text, history=history, system_prompt=system_prompt, max_turns=max_turns)
    return format_plain_prompt(user_text, history=history, system_prompt=system_prompt, max_turns=max_turns)


def _generate_from_inputs(
    model,
    tokenizer,
    inputs,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    input_length = inputs["input_ids"].shape[1]

    def _run_generate(*, do_sample: bool, temp: float, p: float):
        generate_kwargs = {
            **inputs,
            "max_new_tokens": int(max_tokens),
            "min_new_tokens": 1,
            "do_sample": bool(do_sample),
            "repetition_penalty": 1.10,
            "no_repeat_ngram_size": 3,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = float(temp)
            generate_kwargs["top_p"] = float(p)
        with torch.inference_mode():
            return model.generate(**generate_kwargs)

    do_sample = os.getenv("QUANTONIUM_DO_SAMPLE", "1") != "0"
    do_sample = bool(do_sample and float(temperature) > 0.0)
    outputs = _run_generate(do_sample=do_sample, temp=float(temperature), p=float(top_p))

    new_tokens = outputs[0][input_length:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    for prefix in ["<|assistant|>", "<|system|>", "<|user|>", "<|im_start|>", "<start_of_turn>"]:
        if text.lstrip().startswith(prefix):
            if "<|assistant|>" in text:
                text = text.split("<|assistant|>", 1)[-1]
            elif "<|im_start|>assistant" in text:
                text = text.split("<|im_start|>assistant", 1)[-1]
            break

    for stop in [
        "</s>",
        "</think>",
        "<think>",
        "<|user|>",
        "<|system|>",
        "<|assistant|>",
        "<|im_end|>",
        "<|im_start|>",
        "<|eot_id|>",
        "<end_of_turn>",
        "<start_of_turn>",
        "\nUser:",
        "\nSystem:",
    ]:
        if stop in text:
            text = text.split(stop, 1)[0]

    text = text.strip()
    if not text:
        outputs = _run_generate(do_sample=False, temp=0.0, p=1.0)
        new_tokens = outputs[0][input_length:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        for stop in [
            "</s>",
            "</think>",
            "<think>",
            "<|user|>",
            "<|system|>",
            "<|assistant|>",
            "<|im_end|>",
            "<|im_start|>",
            "<|eot_id|>",
            "<end_of_turn>",
            "<start_of_turn>",
            "\nUser:",
            "\nSystem:",
        ]:
            if stop in text:
                text = text.split(stop, 1)[0].strip()

    return text


def generate_response(
    prompt: str,
    max_tokens: int = 160,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    model, tokenizer = get_model()
    inputs, prep_meta = _prepare_generation_inputs(
        tokenizer,
        prompt=prompt,
        model=model,
        max_tokens=max_tokens,
    )
    return _generate_from_inputs(
        model,
        tokenizer,
        inputs,
        max_tokens=int(prep_meta["max_new_tokens"]),
        temperature=temperature,
        top_p=top_p,
    )


def generate_chat_response(
    user_text: str,
    history: Optional[Iterable[Tuple[str, str]]] = None,
    system_prompt: Optional[str] = None,
    max_turns: int = 6,
    *,
    max_tokens: int = 160,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    model, tokenizer = get_model()
    messages = build_chat_messages(
        user_text,
        history=history,
        system_prompt=system_prompt,
        max_turns=max_turns,
    )
    inputs, prep_meta = _prepare_generation_inputs(
        tokenizer,
        messages=messages,
        model=model,
        max_tokens=max_tokens,
    )
    return _generate_from_inputs(
        model,
        tokenizer,
        inputs,
        max_tokens=int(prep_meta["max_new_tokens"]),
        temperature=temperature,
        top_p=top_p,
    )
