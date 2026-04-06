import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

from src.apps.ai_model_wrapper import inspect_local_model_compatibility
from src.apps.build_rftmw_cache import prune_base_weights


def _write_model_stub(model_dir: Path, *, filenames: list[str]) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        path = model_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")


@contextmanager
def _workspace_tmpdir():
    root = Path(".").resolve()
    tmp_dir = root / f"compat_test_{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield tmp_dir
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_bin_only_model_requires_torch_26():
    with _workspace_tmpdir() as tmp_path:
        model_dir = tmp_path / "codegen"
        _write_model_stub(
            model_dir,
            filenames=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "pytorch_model.bin",
            ],
        )

        status = inspect_local_model_compatibility(
            str(model_dir),
            local_only=True,
            torch_version_override="2.4.1+cpu",
        )

        assert status.supported is False
        assert status.weight_format == "bin"
        assert status.requires_torch == "2.6"
        assert "torch>=2.6" in status.reason


def test_safetensors_model_is_supported():
    with _workspace_tmpdir() as tmp_path:
        model_dir = tmp_path / "safetensors_model"
        _write_model_stub(
            model_dir,
            filenames=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors",
            ],
        )

        status = inspect_local_model_compatibility(
            str(model_dir),
            local_only=True,
            torch_version_override="2.4.1+cpu",
        )

        assert status.supported is True
        assert status.weight_format == "safetensors"
        assert status.requires_torch == ""


def test_mixed_weight_dir_prefers_safetensors():
    with _workspace_tmpdir() as tmp_path:
        model_dir = tmp_path / "mixed_model"
        _write_model_stub(
            model_dir,
            filenames=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors",
                "pytorch_model.bin",
            ],
        )

        status = inspect_local_model_compatibility(
            str(model_dir),
            local_only=True,
            torch_version_override="2.4.1+cpu",
        )

        assert status.supported is True
        assert status.weight_format == "safetensors"


def test_prune_base_weights_keeps_tokenizer_and_config():
    with _workspace_tmpdir() as tmp_path:
        model_dir = tmp_path / "local_model"
        _write_model_stub(
            model_dir,
            filenames=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "pytorch_model.bin",
                "model.safetensors",
                "model-00001-of-00002.safetensors",
                "model.safetensors.index.json",
            ],
        )
        cache_path = tmp_path / "model.rftmwpk"
        cache_path.write_bytes(b"packed")

        removed = prune_base_weights(model_dir, cache_path=cache_path)

        removed_names = {path.name for path in removed}
        assert removed_names == {
            "pytorch_model.bin",
            "model.safetensors",
            "model-00001-of-00002.safetensors",
        }
        assert (model_dir / "config.json").exists()
        assert (model_dir / "tokenizer.json").exists()
        assert (model_dir / "tokenizer_config.json").exists()
        assert (model_dir / "special_tokens_map.json").exists()
        assert (model_dir / "model.safetensors.index.json").exists()
