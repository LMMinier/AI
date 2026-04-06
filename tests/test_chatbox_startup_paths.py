import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.apps import model_router as model_router_mod
from src.apps import ai_model_wrapper as ai_model_wrapper_mod
from src.apps.chatbox import inference as chatbox_inference_mod
from src.apps.ai_model_wrapper import discover_local_models, get_configured_model_id, local_model_diagnostics
from src.apps.chatbox import session as chatbox_session_mod
from src.apps.model_router import ModelRouter, ModelSpec, TaskType

ACTIVE_ROUTER_MODELS = {
    "ai/models/huggingface/Salesforce_codegen-350M-mono",
}


def _outside_repo_dir():
    repo_root = local_model_diagnostics()["repo_root"]
    return Path(repo_root).parent


def _process_events(app, *, timeout_s: float = 2.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)


def test_local_model_diagnostics_are_repo_root_anchored(monkeypatch):
    outside = _outside_repo_dir()
    monkeypatch.chdir(outside)

    diagnostics = local_model_diagnostics()
    models = discover_local_models()

    assert diagnostics["repo_root"]
    assert diagnostics["discovered_model_count"] == len(models)
    assert diagnostics["discovered_model_count"] > 0
    assert diagnostics["model_search_dirs"]


def test_chatbox_startup_self_test_survives_foreign_cwd(monkeypatch):
    pytest.importorskip("PyQt5.QtWidgets")

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("QUANTONIUM_ROUTER_PRELOAD_COUNT", "0")
    monkeypatch.setenv("QUANTONIUM_TORCH_HEALTHCHECK", "0")
    monkeypatch.setenv("QUANTONIUM_CHATBOX_LOG_DIR", ".pytest_tmp/chatbox_logs")
    outside = _outside_repo_dir()
    monkeypatch.chdir(outside)

    from PyQt5.QtWidgets import QApplication
    from src.apps.qshll_chatbox import Chatbox

    model_router_mod._router = None
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication([])
        created_app = True

    widget = Chatbox()
    try:
        assert widget._router is not None
        available = widget._router.available_models()
        assert len(available) > 0
        assert ACTIVE_ROUTER_MODELS.issubset({spec["model_id"] for spec in available})
        assert widget._router_has_routeable_models() is True
        assert widget._startup_self_test["router_ready"] is True
        assert widget._startup_self_test["router_model_count"] > 0
    finally:
        timer = getattr(widget, "_badge_timer", None)
        if timer is not None:
            timer.stop()
        widget.close()
        model_router_mod._router = None
        if created_app:
            app.quit()


def test_chatbox_starts_with_dialo_selected_by_default(monkeypatch):
    pytest.importorskip("PyQt5.QtWidgets")

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("QUANTONIUM_ROUTER_PRELOAD_COUNT", "0")
    monkeypatch.setenv("QUANTONIUM_TORCH_HEALTHCHECK", "0")
    monkeypatch.setenv("QUANTONIUM_CHATBOX_LOG_DIR", ".pytest_tmp/chatbox_default_model_logs")
    monkeypatch.delenv("QUANTONIUM_CHATBOX_MODEL_ID", raising=False)
    outside = _outside_repo_dir()
    monkeypatch.chdir(outside)

    from PyQt5.QtWidgets import QApplication
    from src.apps.qshll_chatbox import Chatbox

    model_router_mod._router = None
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication([])
        created_app = True

    widget = Chatbox()
    try:
        assert widget._selected_model_id() == "ai/models/huggingface/DialoGPT-small"
    finally:
        timer = getattr(widget, "_badge_timer", None)
        if timer is not None:
            timer.stop()
        widget.close()
        _process_events(app, timeout_s=0.2)
        model_router_mod._router = None
        if created_app:
            app.quit()


def test_stop_inference_waits_for_thread_cleanup(monkeypatch):
    pytest.importorskip("PyQt5.QtWidgets")

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("QUANTONIUM_ROUTER_PRELOAD_COUNT", "0")
    monkeypatch.setenv("QUANTONIUM_TORCH_HEALTHCHECK", "0")
    monkeypatch.setenv("QUANTONIUM_CHATBOX_LOG_DIR", ".pytest_tmp/chatbox_stop_logs")
    outside = _outside_repo_dir()
    monkeypatch.chdir(outside)

    from PyQt5.QtWidgets import QApplication
    from src.apps.qshll_chatbox import Chatbox

    model_router_mod._router = None
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication([])
        created_app = True

    widget = Chatbox()
    try:
        def _slow_reply(_prompt, **_kwargs):
            time.sleep(0.25)
            return {
                "prompt": "hello",
                "reply": "done",
                "confidence": 0.9,
            }

        monkeypatch.setattr(widget, "_non_agentic_reply", _slow_reply)

        widget._ai_typing("hello")
        assert widget._infer_thread is not None
        assert widget._infer_thread.isRunning() is True

        widget._stop_inference()
        assert widget.send_btn.isEnabled() is False
        assert widget.stop_btn.isEnabled() is False
        assert "Stopping after current operation completes" in widget.composer_status.text()

        _process_events(app, timeout_s=1.5)

        assert widget._infer_thread is None
        assert widget.send_btn.isEnabled() is True
    finally:
        timer = getattr(widget, "_badge_timer", None)
        if timer is not None:
            timer.stop()
        widget.close()
        _process_events(app, timeout_s=0.2)
        model_router_mod._router = None
        if created_app:
            app.quit()


def test_stop_inference_signals_cancel_event_and_worker(monkeypatch):
    pytest.importorskip("PyQt5.QtWidgets")

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("QUANTONIUM_ROUTER_PRELOAD_COUNT", "0")
    monkeypatch.setenv("QUANTONIUM_TORCH_HEALTHCHECK", "0")
    monkeypatch.setenv("QUANTONIUM_CHATBOX_LOG_DIR", ".pytest_tmp/chatbox_stop_signal_logs")

    from PyQt5.QtWidgets import QApplication
    from src.apps.qshll_chatbox import Chatbox

    model_router_mod._router = None
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication([])
        created_app = True

    class _FakeThread:
        def __init__(self):
            self.interrupted = False

        def isRunning(self):
            return True

        def requestInterruption(self):
            self.interrupted = True

    class _FakeWorker:
        def __init__(self):
            self.cancelled = False

        def cancel(self):
            self.cancelled = True

    widget = Chatbox()
    try:
        widget._infer_cancel_event = SimpleNamespace(
            set=lambda: setattr(widget, "_cancel_event_set", True)
        )
        widget._cancel_event_set = False
        widget._infer_thread = _FakeThread()
        widget._infer_worker = _FakeWorker()

        widget._stop_inference()

        assert widget._cancel_event_set is True
        assert widget._infer_worker.cancelled is True
        assert widget._infer_thread.interrupted is True
    finally:
        timer = getattr(widget, "_badge_timer", None)
        if timer is not None:
            timer.stop()
        widget.close()
        _process_events(app, timeout_s=0.2)
        model_router_mod._router = None
        if created_app:
            app.quit()


def test_train_dialo_button_selects_dialo_and_starts_training(monkeypatch):
    pytest.importorskip("PyQt5.QtWidgets")

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("QUANTONIUM_ROUTER_PRELOAD_COUNT", "0")
    monkeypatch.setenv("QUANTONIUM_TORCH_HEALTHCHECK", "0")
    monkeypatch.setenv("QUANTONIUM_CHATBOX_LOG_DIR", ".pytest_tmp/chatbox_train_dialo_logs")

    from PyQt5.QtWidgets import QApplication
    from src.apps.qshll_chatbox import Chatbox
    from src.apps.chatbox import window as window_mod

    model_router_mod._router = None
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication([])
        created_app = True

    captured = {}
    messages = []

    def _fake_train_self(model_id="", max_pairs=2000, epochs=2, out=""):
        captured["model_id"] = model_id
        return True, "training started"

    monkeypatch.setattr("src.apps.local_agent_tools.train_self", _fake_train_self)
    monkeypatch.setattr(window_mod.QMessageBox, "information", lambda *args: messages.append(args[2]))

    widget = Chatbox()
    try:
        idx = widget.model_combo.findData("ai/models/huggingface/DialoGPT-small")
        assert idx >= 0

        widget.train_dialo_from_logs()

        assert captured["model_id"] == "ai/models/huggingface/DialoGPT-small"
        assert widget._selected_model_id() == "ai/models/huggingface/DialoGPT-small"
        assert "training started" in messages[0]
    finally:
        timer = getattr(widget, "_badge_timer", None)
        if timer is not None:
            timer.stop()
        widget.close()
        _process_events(app, timeout_s=0.2)
        model_router_mod._router = None
        if created_app:
            app.quit()


def test_chatbox_log_dir_falls_back_when_repo_logs_are_unwritable(monkeypatch):
    monkeypatch.delenv("QUANTONIUM_CHATBOX_LOG_DIR", raising=False)

    original_is_writable_dir = chatbox_session_mod._is_writable_dir
    fallback_dir = os.path.join(tempfile.gettempdir(), "quantoniumos_chatbox_logs")

    def _fake_is_writable_dir(path: str) -> bool:
        normalized = os.path.normpath(path)
        if normalized.endswith(os.path.normpath(os.path.join("quantoniumos", "logs"))):
            return False
        if normalized == os.path.normpath(fallback_dir):
            return True
        return original_is_writable_dir(path)

    monkeypatch.setattr(chatbox_session_mod, "_is_writable_dir", _fake_is_writable_dir)

    assert os.path.normpath(chatbox_session_mod.chatbox_log_dir()) == os.path.normpath(fallback_dir)


def test_route_returns_request_metadata(monkeypatch):
    router = ModelRouter(use_rft_kv=True, rft_retain=0.60)
    router._loader.register(
        ModelSpec(
            model_id="ai/models/huggingface/Salesforce_codegen-350M-mono",
            label="CodeGen-350M",
            tasks=[TaskType.GENERAL],
            system_prompt="system",
        )
    )
    router._registered = ["ai/models/huggingface/Salesforce_codegen-350M-mono"]

    def _fake_generate(model_id, prompt, **_kwargs):
        return "ok", {
            "backend": "local-hf-router",
            "device": "cpu",
            "prompt_chars": len(prompt),
            "prompt_words": len(prompt.split()),
            "full_prompt_chars": len(prompt) + 12,
            "history_turns": 0,
            "input_tokens": 4,
            "output_tokens": 2,
            "used_rft_kv": True,
        }

    monkeypatch.setattr(router, "_generate", _fake_generate)

    reply, confidence, model_id, task, route_meta = router.route("explain this")

    assert reply == "ok"
    assert confidence > 0
    assert model_id == "ai/models/huggingface/Salesforce_codegen-350M-mono"
    assert route_meta["task"] == task
    assert route_meta["backend"] == "local-hf-router"
    assert route_meta["used_rft_kv"] is True
    assert route_meta["prompt_chars"] == len("explain this")
    assert route_meta["input_tokens"] == 4


def test_router_registration_exposes_local_model_choices(monkeypatch):
    monkeypatch.setattr(
        ai_model_wrapper_mod,
        "discover_local_models",
        lambda: [
            ai_model_wrapper_mod.LocalModelCandidate(
                model_id="ai/models/huggingface/Salesforce_codegen-350M-mono",
                source="repo_dir",
                detail="codegen",
            ),
            ai_model_wrapper_mod.LocalModelCandidate(
                model_id="Qwen/Qwen3-1.7B",
                source="hf_cache",
                detail="qwen",
            ),
            ai_model_wrapper_mod.LocalModelCandidate(
                model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                source="hf_cache",
                detail="tiny",
            ),
            ai_model_wrapper_mod.LocalModelCandidate(
                model_id="ai/models/huggingface/DialoGPT-small",
                source="repo_dir",
                detail="dialo",
            ),
        ],
    )
    router = ModelRouter(use_rft_kv=True, rft_retain=0.60)

    router._register_available_models()

    assert {spec["model_id"] for spec in router.available_models()} == {
        "ai/models/huggingface/Salesforce_codegen-350M-mono",
        "Qwen/Qwen3-1.7B",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "ai/models/huggingface/DialoGPT-small",
    }


def test_qwen_uses_compressed_loader_path(monkeypatch):
    loader = model_router_mod._ModelLoader()
    loader.register(
        ModelSpec(
            model_id="Qwen/Qwen3-1.7B",
            label="Qwen3-1.7B",
            tasks=[TaskType.CHAT],
            system_prompt="system",
        )
    )

    calls = []

    def _fake_load_one_compressed(model_id, spec):
        calls.append((model_id, spec.model_id))
        spec.loaded = True

    monkeypatch.setattr(loader, "_load_one_compressed", _fake_load_one_compressed)

    loader._load_one("Qwen/Qwen3-1.7B")

    assert calls == [("Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B")]


def test_oversized_tensor_skips_rft_entropy_scan(monkeypatch):
    from quantonium_os_src.engine import rftmw_memory as rftmw_memory_mod

    mem = rftmw_memory_mod.RFTMWMemoryLayer(max_rft_elements=128)
    big = np.ones(1024, dtype=np.float16)

    def _boom(_w):
        raise AssertionError("spectral entropy scan should be skipped for oversized tensors")

    monkeypatch.setattr(rftmw_memory_mod, "_spectral_entropy", _boom)

    slot = mem.ingest_tensor("transformer.wte.weight", big)

    assert slot.method == rftmw_memory_mod.CompressionMethod.INT8_ZLIB


def test_compressed_model_prefers_scheduler_over_restore_generate(monkeypatch):
    router = ModelRouter(use_rft_kv=True, rft_retain=0.60)
    model_id = "Qwen/Qwen3-1.7B"
    spec = ModelSpec(
        model_id=model_id,
        label="Qwen3-1.7B",
        tasks=[TaskType.CHAT],
        system_prompt="system",
    )
    router._loader.register(spec)
    router._registered = [model_id]

    class _FakeScheduler:
        def tier_for(self, *_args, **_kwargs):
            return None

        def generate(self, *_args, **_kwargs):
            return "qwen via scheduler", SimpleNamespace(
                initial_tier="STANDARD",
                final_tier="STANDARD",
                escalations=0,
                input_tokens=4,
                tokens_generated=3,
                active_blocks=28,
                reconstruction_fidelity=0.40,
                rolling_entropy_final=2.5,
                latency_s=0.123,
            )

    spec.scheduler = _FakeScheduler()
    spec.compressed_engine = object()
    spec.loaded = True

    monkeypatch.setattr(
        router._loader,
        "get",
        lambda _mid, **_kwargs: (None, None, spec.compressed_engine),
    )

    def _unexpected(*_args, **_kwargs):
        raise AssertionError("compressed restore_and_generate path should not be used when a scheduler exists")

    monkeypatch.setattr(router, "_generate_compressed", _unexpected)

    reply, meta = router._generate(model_id, "hello", history=[], system_prompt="system")

    assert reply == "qwen via scheduler"
    assert meta["backend"] == "adaptive-scheduler"


def test_forced_qwen_route_surfaces_cached_load_error():
    router = ModelRouter(use_rft_kv=True, rft_retain=0.60)
    spec = ModelSpec(
        model_id="Qwen/Qwen3-1.7B",
        label="Qwen3-1.7B",
        tasks=[TaskType.CHAT],
        system_prompt="system",
    )
    spec.load_error = (
        "Qwen/Qwen3-1.7B is present locally, but Windows could not load it in "
        "RFTMW-compressed mode because virtual memory is too small "
        "(os error 1455: paging file too small)."
    )
    router._loader.register(spec)
    router._registered = ["Qwen/Qwen3-1.7B"]

    with pytest.raises(RuntimeError, match="paging file too small"):
        router.route("hello", force_model_id="Qwen/Qwen3-1.7B")


def test_build_reply_does_not_fallback_when_forced_model_fails():
    class _FakeRouter:
        def route(self, *args, **kwargs):
            raise RuntimeError(
                "Qwen/Qwen3-1.7B is present locally, but Windows could not load it in "
                "RFTMW-compressed mode because virtual memory is too small "
                "(os error 1455: paging file too small)."
            )

        def available_models(self):
            return [{"model_id": "Qwen/Qwen3-1.7B", "error": ""}]

    ctx = SimpleNamespace(
        _router=_FakeRouter(),
        _router_empty_logged=False,
        _quantum_ai_enabled=False,
        _local_llm_enabled=True,
    )

    out = chatbox_inference_mod.build_reply(
        ctx,
        "hello",
        forced_model_id="Qwen/Qwen3-1.7B",
    )

    assert "selected model failed to load" in out["reply"].lower()
    assert out["route_meta"]["backend"] == "router-load-failure"
    assert out["route_meta"]["model_id"] == "Qwen/Qwen3-1.7B"


def test_chat_routing_prefers_codegen_over_dialo(monkeypatch):
    router = ModelRouter(use_rft_kv=True, rft_retain=0.60)
    for model_id, label in (
        ("ai/models/huggingface/Salesforce_codegen-350M-mono", "CodeGen-350M"),
        ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "TinyLlama"),
        ("ai/models/huggingface/DialoGPT-small", "DialoGPT-small"),
    ):
        router._loader.register(
            ModelSpec(
                model_id=model_id,
                label=label,
                tasks=[TaskType.CHAT],
                system_prompt="system",
            )
        )
    router._registered = [
        "ai/models/huggingface/Salesforce_codegen-350M-mono",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "ai/models/huggingface/DialoGPT-small",
    ]

    def _fake_generate(model_id, prompt, **_kwargs):
        return f"reply from {model_id}", {
            "backend": "local-hf-router",
            "device": "cpu",
            "prompt_chars": len(prompt),
            "prompt_words": len(prompt.split()),
            "full_prompt_chars": len(prompt),
            "history_turns": 0,
            "input_tokens": 1,
            "output_tokens": 3,
            "used_rft_kv": False,
        }

    monkeypatch.setattr(router, "_generate", _fake_generate)

    _reply, _confidence, model_id, task, _meta = router.route("hey")

    assert task == "chat"
    assert model_id == "ai/models/huggingface/Salesforce_codegen-350M-mono"


def test_live_router_resonance_storage_is_opt_in(monkeypatch):
    monkeypatch.delenv("QUANTONIUM_ROUTER_RESONANCE_STORAGE", raising=False)
    monkeypatch.delenv("QUANTONIUM_RESONANCE_STORAGE", raising=False)

    assert model_router_mod._resonance_storage_enabled(
        "ai/models/huggingface/Salesforce_codegen-350M-mono"
    ) is False

    monkeypatch.setenv("QUANTONIUM_ROUTER_RESONANCE_STORAGE", "1")
    assert model_router_mod._resonance_storage_enabled(
        "ai/models/huggingface/Salesforce_codegen-350M-mono"
    ) is True


def test_adaptive_scheduler_uses_raw_user_prompt_for_tiering(monkeypatch):
    from quantonium_os_src.engine.adaptive_scheduler import ComputeTier
    import torch

    router = ModelRouter(use_rft_kv=True, rft_retain=0.60)
    model_id = "ai/models/huggingface/Salesforce_codegen-350M-mono"
    router._loader.register(
        ModelSpec(
            model_id=model_id,
            label="CodeGen-350M",
            tasks=[TaskType.CHAT],
            system_prompt="system",
        )
    )
    router._registered = [model_id]

    class _FakeScheduler:
        def __init__(self):
            self.tier_prompt = None
            self.forced_tier = None

        def tier_for(self, prompt, task_type=None, history=None):
            self.tier_prompt = prompt
            return ComputeTier.REFLEX

        def generate(
            self,
            prompt,
            task_type=None,
            history=None,
            forced_tier=None,
            cancel_event=None,
            max_new_tokens_cap=None,
        ):
            self.forced_tier = forced_tier
            return "ok", SimpleNamespace(
                initial_tier="REFLEX",
                final_tier="REFLEX",
                escalations=0,
                active_blocks=3,
                reconstruction_fidelity=0.20,
                rolling_entropy_final=0.5,
                input_tokens=5,
                tokens_generated=2,
                latency_s=0.01,
            )

    fake_scheduler = _FakeScheduler()
    router._loader._specs[model_id].scheduler = fake_scheduler

    class _FakeModel:
        def parameters(self):
            yield torch.nn.Parameter(torch.zeros(1))

    monkeypatch.setattr(router._loader, "get", lambda _mid: (_FakeModel(), object(), None))

    reply, meta = router._generate(
        model_id,
        "hey",
        history=[],
        system_prompt="You are a compact local coding assistant.",
        max_tokens=64,
        temperature=0.7,
    )

    assert reply == "ok"
    assert fake_scheduler.tier_prompt == "hey"
    assert fake_scheduler.forced_tier == ComputeTier.REFLEX
    assert meta["tier_initial"] == "REFLEX"
    assert meta["tier_final"] == "REFLEX"
    assert meta["input_tokens"] == 5
    assert meta["device"] == "cpu"


def test_adaptive_scheduler_uses_generation_batch_truncation(monkeypatch):
    import torch
    from quantonium_os_src.engine.adaptive_scheduler import AdaptiveScheduler, ComputeTier
    from src.apps import transformers_runtime as transformers_runtime_mod

    calls = {}

    def _fake_prepare_generation_batch(
        tokenizer,
        text,
        *,
        max_new_tokens,
        model=None,
        config=None,
        device=None,
        padding=False,
        append_eos_token=False,
    ):
        calls["prompt"] = text
        calls["requested_max_new_tokens"] = int(max_new_tokens)
        ids = torch.ones((1, 5), dtype=torch.long)
        mask = torch.ones_like(ids)
        if device is not None:
            ids = ids.to(device)
            mask = mask.to(device)
        return {
            "input_ids": ids,
            "attention_mask": mask,
        }, {
            "input_tokens": 5,
            "max_new_tokens": 7,
        }

    monkeypatch.setattr(
        transformers_runtime_mod,
        "prepare_generation_batch",
        _fake_prepare_generation_batch,
    )

    class _FakeTokenizer:
        eos_token_id = 0

        def decode(self, ids, skip_special_tokens=True):
            return "ok"

    class _FakeModel:
        def parameters(self):
            yield torch.nn.Parameter(torch.zeros(1))

        def named_parameters(self):
            return []

        def generate(self, input_ids, attention_mask=None, **kwargs):
            calls["generate_input_tokens"] = int(input_ids.shape[1])
            calls["effective_max_new_tokens"] = int(kwargs["max_new_tokens"])
            sequences = torch.cat(
                [input_ids, torch.tensor([[11, 12, 13]], dtype=input_ids.dtype)],
                dim=1,
            )
            score = torch.zeros((1, 32), dtype=torch.float32)
            return SimpleNamespace(sequences=sequences, scores=(score, score, score))

    scheduler = AdaptiveScheduler(
        _FakeModel(),
        _FakeTokenizer(),
        allow_escalation=False,
    )

    reply, stats = scheduler.generate(
        "history " * 1000,
        task_type=TaskType.GENERAL,
        forced_tier=ComputeTier.STANDARD,
    )

    assert reply == "ok"
    assert calls["requested_max_new_tokens"] == 256
    assert calls["generate_input_tokens"] == 5
    assert calls["effective_max_new_tokens"] == 7
    assert stats.input_tokens == 5


def test_adaptive_scheduler_reflex_budget_is_trimmed():
    from quantonium_os_src.engine import adaptive_scheduler as adaptive_scheduler_mod

    kwargs = adaptive_scheduler_mod._tier_to_gen_kwargs(
        adaptive_scheduler_mod._TIER_CONFIGS[adaptive_scheduler_mod.ComputeTier.REFLEX],
        SimpleNamespace(eos_token_id=0),
    )

    assert kwargs["max_new_tokens"] == 24


def test_router_short_chat_prompts_are_output_capped():
    assert model_router_mod._short_prompt_output_cap("hey", TaskType.CHAT) == 24
    assert model_router_mod._short_prompt_output_cap("tell me more", TaskType.GENERAL) == 64
    assert model_router_mod._short_prompt_output_cap(
        "please explain the transformer attention mechanism in detail with examples and "
        "compare it against recurrence, convolution, and sparse retrieval systems while "
        "also discussing scaling laws, memory bandwidth, training stability, positional "
        "encoding tradeoffs, inference latency, and evaluation methodology",
        TaskType.GENERAL,
    ) is None


def test_force_close_pending_inference_terminates_stuck_thread(monkeypatch):
    pytest.importorskip("PyQt5.QtWidgets")

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("QUANTONIUM_ROUTER_PRELOAD_COUNT", "0")
    monkeypatch.setenv("QUANTONIUM_TORCH_HEALTHCHECK", "0")
    monkeypatch.setenv("QUANTONIUM_CHATBOX_LOG_DIR", ".pytest_tmp/chatbox_force_close_logs")

    from PyQt5.QtWidgets import QApplication
    from src.apps.qshll_chatbox import Chatbox

    model_router_mod._router = None
    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication([])
        created_app = True

    class _FakeThread:
        def __init__(self):
            self.quit_called = False
            self.terminate_called = False
            self.wait_calls = []
            self.running = True

        def isRunning(self):
            return self.running

        def requestInterruption(self):
            return None

        def quit(self):
            self.quit_called = True

        def wait(self, timeout):
            self.wait_calls.append(timeout)
            if timeout >= 1000:
                self.running = False
            return not self.running

        def terminate(self):
            self.terminate_called = True

    widget = Chatbox()
    close_calls = []
    try:
        widget._infer_thread = _FakeThread()
        monkeypatch.setattr(widget, "close", lambda: close_calls.append("close"))

        widget._force_close_pending_inference()

        assert widget._infer_thread.quit_called is True
        assert widget._infer_thread.terminate_called is True
        assert close_calls == ["close"]
        assert widget._allow_immediate_close is True
    finally:
        timer = getattr(widget, "_badge_timer", None)
        if timer is not None:
            timer.stop()
        widget.close()
        _process_events(app, timeout_s=0.2)
        model_router_mod._router = None
        if created_app:
            app.quit()


def test_reasoning_routing_uses_codegen(monkeypatch):
    router = ModelRouter(use_rft_kv=True, rft_retain=0.60)
    for model_id in (
        "ai/models/huggingface/Salesforce_codegen-350M-mono",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ):
        router._loader.register(
            ModelSpec(
                model_id=model_id,
                label=model_id,
                tasks=[TaskType.REASONING],
                system_prompt="system",
            )
        )
    router._registered = [
        "ai/models/huggingface/Salesforce_codegen-350M-mono",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ]

    calls = []

    def _fake_generate(model_id, prompt, **_kwargs):
        calls.append(model_id)
        return "ok", {
            "backend": "local-hf-router",
            "device": "cpu",
            "prompt_chars": len(prompt),
            "prompt_words": len(prompt.split()),
            "full_prompt_chars": len(prompt),
            "history_turns": 0,
            "input_tokens": 1,
            "output_tokens": 1,
            "used_rft_kv": False,
        }

    monkeypatch.setattr(router, "_generate", _fake_generate)

    _reply, _confidence, model_id, task, _meta = router.route("explain why the loader fails")

    assert task == "reasoning"
    assert model_id == "ai/models/huggingface/Salesforce_codegen-350M-mono"
    assert calls == ["ai/models/huggingface/Salesforce_codegen-350M-mono"]


def test_auto_model_prefers_chatbox_default(monkeypatch):
    monkeypatch.delenv("QUANTONIUM_MODEL_ID", raising=False)
    monkeypatch.setattr(
        ai_model_wrapper_mod,
        "discover_local_models",
        lambda: [
            ai_model_wrapper_mod.LocalModelCandidate(
                model_id="ai/models/huggingface/DialoGPT-small",
                source="repo_dir",
                detail="dialo",
            ),
            ai_model_wrapper_mod.LocalModelCandidate(
                model_id="ai/models/huggingface/Salesforce_codegen-350M-mono",
                source="repo_dir",
                detail="codegen",
            ),
            ai_model_wrapper_mod.LocalModelCandidate(
                model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                source="hf_cache",
                detail="tiny",
            ),
        ],
    )

    assert get_configured_model_id() == "ai/models/huggingface/DialoGPT-small"


def test_primary_timeout_does_not_fall_through_to_tiny(monkeypatch):
    router = ModelRouter(use_rft_kv=True, rft_retain=0.60)
    for model_id, task in (
        ("ai/models/huggingface/Salesforce_codegen-350M-mono", TaskType.GENERAL),
        ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", TaskType.GENERAL),
    ):
        router._loader.register(
            ModelSpec(
                model_id=model_id,
                label=model_id,
                tasks=[task],
                system_prompt="system",
            )
        )
    router._registered = [
        "ai/models/huggingface/Salesforce_codegen-350M-mono",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ]

    calls = []

    def _fake_generate(model_id, prompt, **_kwargs):
        calls.append(model_id)
        if model_id == "ai/models/huggingface/Salesforce_codegen-350M-mono":
            raise RuntimeError("Timed out loading model ai/models/huggingface/Salesforce_codegen-350M-mono")
        return "tiny", {
            "backend": "local-hf-router",
            "device": "cpu",
            "prompt_chars": len(prompt),
            "prompt_words": len(prompt.split()),
            "full_prompt_chars": len(prompt),
            "history_turns": 0,
            "input_tokens": 1,
            "output_tokens": 1,
            "used_rft_kv": False,
        }

    monkeypatch.setattr(router, "_generate", _fake_generate)

    with pytest.raises(RuntimeError, match="still warming up in RAM"):
        router.route("explain the architecture")

    assert calls == ["ai/models/huggingface/Salesforce_codegen-350M-mono"]


def test_local_only_load_error_reports_real_failure_for_cached_model(monkeypatch):
    monkeypatch.setenv("QUANTONIUM_MODEL_ID", "Qwen/Qwen3-1.7B")
    monkeypatch.setenv("QUANTONIUM_LOCAL_ONLY", "1")

    ai_model_wrapper_mod.clear_model_cache()
    monkeypatch.setattr(ai_model_wrapper_mod, "_lazy_import_torch_transformers", lambda: None)
    monkeypatch.setattr(
        ai_model_wrapper_mod,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=None),
            device=lambda name: name,
        ),
    )

    class _FailingTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise OSError("The paging file is too small for this operation to complete. (os error 1455)")

    monkeypatch.setattr(ai_model_wrapper_mod, "AutoTokenizer", _FailingTokenizer)
    monkeypatch.setattr(ai_model_wrapper_mod, "AutoModelForCausalLM", SimpleNamespace())

    with pytest.raises(RuntimeError) as excinfo:
        ai_model_wrapper_mod.get_model()

    text = str(excinfo.value)
    assert "Local checkpoint exists at" in text
    assert "paging file too small" in text


def test_resonance_storage_compressed_shell_uses_low_dtype(monkeypatch):
    from quantonium_os_src.engine import resonance_storage as resonance_storage_mod

    calls = {}

    class _FakeTorch:
        float32 = "float32"
        float16 = "float16"
        bfloat16 = "bfloat16"

        @staticmethod
        def get_default_dtype():
            return "float32"

        @staticmethod
        def set_default_dtype(_dtype):
            return None

    class _FakeConfig:
        torch_dtype = "bfloat16"

    class _FakeModel:
        def eval(self):
            return self

        def to(self, _device):
            return self

        def named_parameters(self):
            return []

        def named_buffers(self):
            return []

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return _FakeConfig()

    class _FakeAutoModel:
        @staticmethod
        def from_config(_cfg, **kwargs):
            calls["kwargs"] = kwargs
            return _FakeModel()

    monkeypatch.setattr(resonance_storage_mod, "_zero_evictable_params", lambda *_args, **_kwargs: None)

    import sys
    import types

    fake_transformers = types.SimpleNamespace(
        AutoConfig=_FakeAutoConfig,
        AutoModelForCausalLM=_FakeAutoModel,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)

    engine = SimpleNamespace(
        memory=SimpleNamespace(weight_keep_ratio=0.30, _weights={}),
        _model=None,
        _tokenizer=object(),
        model_name="Qwen/Qwen3-1.7B",
        local_files_only=True,
        device="cpu",
    )

    resonance_storage_mod.ResonanceStorage.from_compressed_engine(engine, verbose=False)

    assert calls["kwargs"]["torch_dtype"] == "bfloat16"
