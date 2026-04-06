# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
qshll_chatbox — thin shim; real code lives in src.apps.chatbox package.

    src/apps/chatbox/
        __init__.py   — re-exports Chatbox, main
        widgets.py    — Bubble, Card
        styles.py     — apply_theme, _LIGHT_QSS, _DARK_QSS
        session.py    — SessionLogger, safety_status, log_crash
        inference.py  — InferenceWorker, build_reply, run_agent_loop, pattern_fallback
        window.py     — Chatbox(QMainWindow)
        main.py       — CLI entrypoint
"""
import os
import sys

# Must be set before any torch/OpenMP import to prevent libiomp5md.dll deadlock on Windows.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

__all__ = ["Chatbox", "main"]


def __getattr__(name: str):
    if name == "Chatbox":
        from src.apps.chatbox import Chatbox as _Chatbox

        return _Chatbox
    if name == "main":
        from src.apps.chatbox.main import main as _main

        return _main
    raise AttributeError(name)

if __name__ == "__main__":
    from src.apps.chatbox.main import main

    raise SystemExit(main())
