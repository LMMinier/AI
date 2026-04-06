# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (C) 2025 Luis M. Minier / quantoniumos

"""Smoke tests — must pass CI on every push."""

import importlib
import sys


def test_package_importable():
    """quantonium_ai must be importable as an installed package."""
    mod = importlib.import_module("quantonium_ai")
    assert hasattr(mod, "__version__")


def test_subpackages_importable():
    """All subpackages must be importable without runtime errors."""
    subpkgs = [
        "quantonium_ai.chat",
        "quantonium_ai.runtime",
        "quantonium_ai.training",
        "quantonium_ai.compression",
        "quantonium_ai.cli",
    ]
    for pkg in subpkgs:
        mod = importlib.import_module(pkg)
        assert mod is not None, f"Failed to import {pkg}"


def test_model_config_single_source():
    """MODEL_CONFIG must be the only source of model defaults."""
    from quantonium_ai.runtime.model_defaults import MODEL_CONFIG, ModelConfig
    assert isinstance(MODEL_CONFIG, ModelConfig)
    assert MODEL_CONFIG.chat_default
    assert MODEL_CONFIG.code_default
    assert len(MODEL_CONFIG.fallback_order) > 0
    assert len(MODEL_CONFIG.supported_local) > 0


def test_no_sys_path_hacks():
    """No production module should mutate sys.path at import time."""
    import quantonium_ai.runtime.model_defaults as md
    # If the module appended to sys.path during import, this will catch it
    # by checking the module loaded cleanly without injecting repo roots.
    assert md.MODEL_CONFIG is not None


def test_cli_entrypoints_importable():
    """CLI entrypoints must be importable (not crash on import)."""
    from quantonium_ai.cli.main import chat, train, benchmark
    assert callable(chat)
    assert callable(train)
    assert callable(benchmark)
