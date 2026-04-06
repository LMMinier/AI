from pathlib import Path
import sys
import types

from src.apps import local_agent_tools as local_tools_mod
from src.apps import model_router as model_router_mod
from src.apps.ai_model_wrapper import LocalModelCandidate, LocalModelCompatibilityStatus
from src.apps.model_defaults import (
    DEFAULT_CHATBOX_MODEL_ID,
    DEFAULT_RESEARCH_MODEL_ID,
    get_conversational_train_model_id,
    get_chatbox_model_id,
    get_resonance_test_model_id,
    get_rftmw_model_id,
)
from src.apps import train_dialo_distill as distill_mod
from src.apps.train_local_chat_lora import load_corpus_texts


def test_product_and_research_defaults_are_separated(monkeypatch):
    monkeypatch.delenv("QUANTONIUM_CHATBOX_MODEL_ID", raising=False)
    monkeypatch.delenv("QUANTONIUM_RESEARCH_MODEL_ID", raising=False)
    monkeypatch.delenv("QUANTONIUM_TRAIN_SELF_MODEL_ID", raising=False)
    monkeypatch.delenv("RESONANCE_TEST_MODEL", raising=False)
    monkeypatch.delenv("QUANTONIUM_RFTMW_MODEL_ID", raising=False)

    assert get_chatbox_model_id() == DEFAULT_CHATBOX_MODEL_ID
    assert get_conversational_train_model_id() == DEFAULT_RESEARCH_MODEL_ID
    assert get_resonance_test_model_id() == DEFAULT_RESEARCH_MODEL_ID
    assert get_rftmw_model_id() == DEFAULT_RESEARCH_MODEL_ID


def test_extract_prompt_from_chat_markup():
    rendered = (
        "<|system|>\nhello</s>\n"
        "<|user|>\nExplain the scheduler design.</s>\n"
        "<|assistant|>\n"
    )
    assert distill_mod.extract_prompt_from_text(rendered) == "Explain the scheduler design."


def test_pick_teacher_model_prefers_first_supported(monkeypatch):
    def _fake_compat(model_id: str, *, local_only: bool):
        if model_id == "TinyLlama/TinyLlama-1.1B-Chat-v1.0":
            return LocalModelCompatibilityStatus(
                supported=True,
                weight_format="safetensors",
                requires_torch="",
                reason="ok",
                model_id=model_id,
                resolved_path="C:/fake/tinyllama",
                torch_version="2.10.0+cpu",
            )
        return LocalModelCompatibilityStatus(
            supported=False,
            weight_format="unknown",
            requires_torch="",
            reason="missing",
            model_id=model_id,
            resolved_path="",
            torch_version="2.10.0+cpu",
        )

    monkeypatch.setattr(distill_mod, "inspect_local_model_compatibility", _fake_compat)

    assert distill_mod.pick_teacher_model_id("", local_only=True) == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def test_load_corpus_texts_reads_jsonl_rows():
    corpus = Path(".pytest_tmp") / "test_research_model_defaults_corpus.jsonl"
    corpus.parent.mkdir(parents=True, exist_ok=True)
    corpus.write_text(
        '{"text":"alpha"}\n'
        '{"text":"beta"}\n'
        '{"nope":"skip"}\n',
        encoding="utf-8",
    )
    try:
        assert load_corpus_texts(str(corpus)) == ["alpha", "beta"]
    finally:
        corpus.unlink(missing_ok=True)


def test_train_self_defaults_to_conversational_student(monkeypatch):
    captured = {}

    class _FakeProc:
        pid = 4242

    def _fake_popen(cmd, stdout=None, stderr=None, cwd=None):
        captured["cmd"] = list(cmd)
        captured["cwd"] = cwd
        return _FakeProc()

    monkeypatch.delenv("QUANTONIUM_TRAIN_SELF_MODEL_ID", raising=False)
    monkeypatch.setenv("QUANTONIUM_MODEL_ID", DEFAULT_CHATBOX_MODEL_ID)
    monkeypatch.setattr(local_tools_mod.subprocess, "Popen", _fake_popen)

    ok, msg = local_tools_mod.train_self(max_pairs=12, epochs=3)

    assert ok is True
    assert captured["cmd"][0]
    assert captured["cmd"][1:3] == ["-m", "src.apps.train_local_chat_lora"]
    assert "--model" in captured["cmd"]
    assert captured["cmd"][captured["cmd"].index("--model") + 1] == DEFAULT_RESEARCH_MODEL_ID
    assert captured["cmd"][captured["cmd"].index("--max_pairs") + 1] == "12"
    assert captured["cmd"][captured["cmd"].index("--epochs") + 1] == "3"
    assert f"QUANTONIUM_CHATBOX_MODEL_ID={DEFAULT_RESEARCH_MODEL_ID}" in msg


def test_router_registers_explicit_chatbox_override(monkeypatch):
    monkeypatch.setenv("QUANTONIUM_CHATBOX_MODEL_ID", DEFAULT_RESEARCH_MODEL_ID)
    monkeypatch.setattr(
        model_router_mod,
        "_ACTIVE_ROUTE_MODEL_IDS",
        {"ai/models/huggingface/Salesforce_codegen-350M-mono"},
    )
    monkeypatch.setattr(
        "src.apps.ai_model_wrapper.discover_local_models",
        lambda: [
            LocalModelCandidate(
                model_id="ai/models/huggingface/Salesforce_codegen-350M-mono",
                source="repo_dir",
                detail="codegen",
            ),
            LocalModelCandidate(
                model_id=DEFAULT_RESEARCH_MODEL_ID,
                source="repo_dir",
                detail="dialogpt",
            ),
        ],
    )

    router = model_router_mod.ModelRouter(use_rft_kv=True, rft_retain=0.60)
    router._register_available_models()

    registered = {spec["model_id"] for spec in router.available_models()}
    assert "ai/models/huggingface/Salesforce_codegen-350M-mono" in registered
    assert DEFAULT_RESEARCH_MODEL_ID in registered


def test_router_can_apply_lora_adapter(monkeypatch):
    calls = {}

    class _WrappedModel:
        def __init__(self, base):
            self.base = base
            self.eval_called = False
            self.grad_flag = None
            self.device = None

        def eval(self):
            self.eval_called = True

        def requires_grad_(self, flag):
            self.grad_flag = flag

        def to(self, device):
            self.device = device

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(model, path):
            calls["model"] = model
            calls["path"] = path
            return _WrappedModel(model)

    fake_module = types.ModuleType("peft")
    fake_module.PeftModel = _FakePeftModel
    monkeypatch.setitem(sys.modules, "peft", fake_module)

    base_model = object()
    wrapped = model_router_mod._apply_router_lora_adapter(
        base_model,
        lora_path="C:/fake/dialo_adapter",
        device="cpu",
    )

    assert calls["model"] is base_model
    assert calls["path"] == "C:/fake/dialo_adapter"
    assert wrapped.eval_called is True
    assert wrapped.grad_flag is False
    assert wrapped.device == "cpu"
