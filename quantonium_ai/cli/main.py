# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (C) 2025 Luis M. Minier / quantoniumos

"""Python CLI entrypoints.

Registered in pyproject.toml [project.scripts]:
    quantonium-chat      -> quantonium_ai.cli.main:chat
    quantonium-train     -> quantonium_ai.cli.main:train
    quantonium-benchmark -> quantonium_ai.cli.main:benchmark

Replaces the bash quantonium-cli script and qshellchatbox.ps1.
"""

import argparse
import sys


def chat() -> None:
    """Launch the local AI chatbox (GUI or terminal fallback)."""
    parser = argparse.ArgumentParser(
        prog="quantonium-chat",
        description="quantonium-ai local chat runtime",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the default chat model (HuggingFace model ID)",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Force terminal (CLI) mode even when PyQt5 is available",
    )
    parser.add_argument(
        "--compression",
        action="store_true",
        help="Enable RFT-backed KV-cache compression (requires [compression] extra)",
    )
    args = parser.parse_args()

    # Lazy imports so base install stays lean
    if not args.no_gui:
        try:
            from quantonium_ai.chat.main import launch_gui
            launch_gui(model=args.model, compression=args.compression)
            return
        except ImportError:
            print("[quantonium-chat] PyQt5 not found — falling back to terminal mode.")
            print("  Install GUI support: pip install 'quantonium-ai[gui]'\n")

    # Terminal fallback
    try:
        from quantonium_ai.chat.main import launch_terminal
        launch_terminal(model=args.model, compression=args.compression)
    except ImportError as exc:
        print(f"[quantonium-chat] Failed to import runtime: {exc}")
        print("  Make sure dependencies are installed: pip install 'quantonium-ai[gui]'")
        sys.exit(1)


def train() -> None:
    """Run LoRA fine-tuning on a local model."""
    parser = argparse.ArgumentParser(
        prog="quantonium-train",
        description="quantonium-ai local LoRA training",
    )
    parser.add_argument("--model", default=None, help="Base model to fine-tune")
    parser.add_argument("--data", default=None, help="Path to training data directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    args = parser.parse_args()

    try:
        from quantonium_ai.training.train_local_chat_lora import run_training
        run_training(model=args.model, data_path=args.data, epochs=args.epochs)
    except ImportError as exc:
        print(f"[quantonium-train] Failed to import training module: {exc}")
        print("  Install training support: pip install 'quantonium-ai[train]'")
        sys.exit(1)


def benchmark() -> None:
    """Run KV-cache compression benchmarks."""
    parser = argparse.ArgumentParser(
        prog="quantonium-benchmark",
        description="quantonium-ai KV-cache and compression benchmarks",
    )
    parser.add_argument("--suite", default="kv_cache", choices=["kv_cache", "compression", "all"])
    args = parser.parse_args()

    try:
        import subprocess
        import pathlib
        bench_dir = pathlib.Path(__file__).parent.parent.parent / "benchmarks"
        if args.suite in ("kv_cache", "all"):
            subprocess.run([sys.executable, str(bench_dir / "kv_cache" / "run.py")], check=True)
        if args.suite in ("compression", "all"):
            subprocess.run([sys.executable, str(bench_dir / "compression" / "run.py")], check=True)
    except Exception as exc:
        print(f"[quantonium-benchmark] Error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    chat()
