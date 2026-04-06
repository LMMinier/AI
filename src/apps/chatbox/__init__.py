# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
src.apps.chatbox — Quantonium AI chatbox package.

Keep package import side effects minimal so CLI entrypoints can warm torch before
any Qt modules are imported on Windows.
"""

from __future__ import annotations

__all__ = ["Chatbox", "main"]


def __getattr__(name: str):
    if name == "Chatbox":
        from src.apps.chatbox.window import Chatbox as _Chatbox

        return _Chatbox
    if name == "main":
        from src.apps.chatbox.main import main as _main

        return _main
    raise AttributeError(name)
