# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (C) 2025 Luis M. Minier / quantoniumos
# Migrated from src/apps/chatbox/main.py
# sys.path mutations removed — use proper package imports only.

"""Chat frontend launcher — GUI or terminal mode."""

from __future__ import annotations

from typing import Optional


def launch_gui(model: Optional[str] = None, compression: bool = False) -> None:
    """Launch the PyQt5 chatbox window."""
    from quantonium_ai.chat.window import ChatWindow  # noqa: PLC0415
    from quantonium_ai.runtime.model_defaults import MODEL_CONFIG  # noqa: PLC0415

    try:
        from PyQt5.QtWidgets import QApplication  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "PyQt5 is required for GUI mode. Install with: pip install 'quantonium-ai[gui]'"
        ) from exc

    import sys

    if model:
        MODEL_CONFIG.chat_default = model
    if compression:
        MODEL_CONFIG.use_rft_compression = True

    app = QApplication(sys.argv)
    window = ChatWindow(config=MODEL_CONFIG)
    window.show()
    sys.exit(app.exec_())


def launch_terminal(model: Optional[str] = None, compression: bool = False) -> None:
    """Launch a minimal terminal chat loop (no GUI required)."""
    from quantonium_ai.runtime.model_defaults import MODEL_CONFIG  # noqa: PLC0415
    from quantonium_ai.runtime.transformers_runtime import TransformersRuntime  # noqa: PLC0415

    if model:
        MODEL_CONFIG.chat_default = model
    if compression:
        MODEL_CONFIG.use_rft_compression = True

    runtime = TransformersRuntime(config=MODEL_CONFIG)
    runtime.load()

    print(f"[quantonium-chat] Model: {MODEL_CONFIG.chat_default}")
    print("[quantonium-chat] Type 'exit' or Ctrl-C to quit.\n")

    history: list[str] = []
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[quantonium-chat] Bye.")
            break
        if user_input.lower() in ("exit", "quit"):
            print("[quantonium-chat] Bye.")
            break
        if not user_input:
            continue
        history.append(user_input)
        response = runtime.generate(user_input, history=history)
        print(f"AI: {response}\n")
        history.append(response)
