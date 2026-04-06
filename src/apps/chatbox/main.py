# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
chatbox.main — CLI entrypoint.

Usage
-----
    python -m src.apps.chatbox
    python -m src.apps.chatbox --quit-after 3
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import traceback
from typing import List, Optional

from src.apps.chatbox.session import chatbox_log_dir, log_crash


def _install_crash_hooks() -> None:
    def _main_hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            return
        log_crash("main-thread", exc_value, exc_tb)
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    def _thread_hook(args):
        log_crash(
            f"thread:{getattr(args, 'thread', None)}",
            args.exc_value,
            args.exc_traceback,
        )

    sys.excepthook = _main_hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_hook


def _warm_torch_before_qt() -> None:
    """Avoid WinError 1114 when torch is first imported after PyQt on Windows."""
    if os.name != "nt":
        return
    if os.getenv("QUANTONIUM_LOCAL_LLM", "1") == "0":
        return
    try:
        from src.apps.transformers_runtime import torch_import_healthcheck

        ok, detail = torch_import_healthcheck()
        if ok:
            print(f"[chatbox] Pre-Qt torch warmup: {detail}")
        else:
            print(f"[chatbox] Pre-Qt torch warmup failed: {detail}")
    except Exception as exc:
        print(f"[chatbox] Pre-Qt torch warmup failed: {exc}")


def main(argv: Optional[List[str]] = None) -> int:
    _install_crash_hooks()

    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument(
        "--quit-after",
        type=float,
        default=None,
        help="For smoke tests: close the window after N seconds.",
    )
    args, _unknown = ap.parse_known_args(argv if argv is not None else sys.argv[1:])

    _warm_torch_before_qt()

    # Qt must be imported after crash hooks are installed
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QFont
    from PyQt5.QtWidgets import QApplication
    from src.apps.chatbox.window import Chatbox

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    app.setApplicationName("Chatbox")
    app.setFont(QFont("Segoe UI Variable Text", 10))

    w = Chatbox()
    print("Chatbox created, showing window...")
    w.show()
    w.raise_()
    w.activateWindow()
    print("Window should be visible now")

    if args.quit_after is not None and args.quit_after >= 0:
        QTimer.singleShot(int(args.quit_after * 1000), app.quit)

    return int(app.exec_())


if __name__ == "__main__":
    raise SystemExit(main())
