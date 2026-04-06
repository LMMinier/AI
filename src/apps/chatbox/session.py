# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
chatbox.session — Transcript logging, feedback persistence, and safety-report helpers.

All I/O is funnelled here; the window and inference layers never touch files directly.

Public API
----------
  chatbox_log_dir() -> str
  SessionLogger(log_dir)        — JSONL transcript writer + feedback writer
  safety_status() -> (ok, when) — reads latest ai_safety_report_*.json
"""
from __future__ import annotations

import datetime
import glob
import os
import tempfile
import time
import traceback
import uuid
from typing import Any, Dict, Optional

from atomic_io import AtomicJsonlWriter


def _project_root() -> str:
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )


def _is_writable_dir(path: str) -> bool:
    probe_path = os.path.join(path, f"chatbox_probe_{uuid.uuid4().hex}.tmp")
    try:
        os.makedirs(path, exist_ok=True)
        with open(probe_path, "a", encoding="utf-8"):
            pass
        os.unlink(probe_path)
        return True
    except Exception:
        try:
            if os.path.exists(probe_path):
                os.unlink(probe_path)
        except Exception:
            pass
        return False


def _fallback_log_dir(preferred: str) -> str:
    fallback = os.path.join(tempfile.gettempdir(), "quantoniumos_chatbox_logs")
    if fallback != preferred and _is_writable_dir(fallback):
        print(f"[chatbox] Log dir unavailable, using temp fallback: {fallback}")
        return fallback
    return preferred


class _NullJsonlWriter:
    def write(self, _obj: Any) -> None:
        return None

    def close(self) -> None:
        return None


# ── helpers ───────────────────────────────────────────────────────────────────

def chatbox_log_dir() -> str:
    """Return the configured log directory (absolute path)."""
    project_root = _project_root()
    override = os.getenv("QUANTONIUM_CHATBOX_LOG_DIR", "").strip()
    candidate = os.path.join(project_root, "logs")
    if override:
        candidate = override if os.path.isabs(override) else os.path.join(project_root, override)
    if _is_writable_dir(candidate):
        return candidate
    return _fallback_log_dir(candidate)


def _project_path(*parts: str) -> str:
    return os.path.join(_project_root(), *parts)


# ── safety report ─────────────────────────────────────────────────────────────

def safety_status() -> tuple[bool, Optional[str]]:
    """
    Return (is_green, human_readable_timestamp).
    Reads the most recent ai_safety_report_*.json from the project root.
    """
    files = sorted(
        glob.glob(_project_path("ai_safety_report_*.json")),
        key=os.path.getmtime,
        reverse=True,
    )
    if not files:
        return False, None
    try:
        txt = open(files[0], "r", encoding="utf-8").read()
        ok = "FAIL Non Agentic Constraints" not in txt
    except Exception:
        return False, None
    ts = os.path.getmtime(files[0])
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
    return ok, when


# ── crash logger (standalone, no Qt) ─────────────────────────────────────────

def log_crash(context: str, exc: BaseException, tb_obj=None) -> None:
    try:
        log_dir = chatbox_log_dir()
        os.makedirs(log_dir, exist_ok=True)
        crash_path = os.path.join(log_dir, "chatbox_crash.log")
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        lines = [
            f"[{ts}] context={context}",
            f"type={type(exc).__name__}",
            f"message={exc}",
        ]
        if tb_obj is not None:
            lines.append("traceback:")
            lines.extend(traceback.format_tb(tb_obj))
        else:
            lines.append("traceback:")
            lines.extend(traceback.format_exception(type(exc), exc, exc.__traceback__))
        with open(crash_path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines).rstrip() + "\n\n")
    except Exception:
        pass


# ── session logger ────────────────────────────────────────────────────────────

class SessionLogger:
    """
    Manages the JSONL transcript file and feedback JSONL file for one session.

    Usage
    -----
        logger = SessionLogger()
        logger.log({"type": "user", "text": "hello"})
        logger.log_feedback(thumbs_up=True, conversation_id="abc")
        transcript = logger.read_transcript(scroll_layout)
        logger.close()
    """

    def __init__(self, log_dir: Optional[str] = None):
        self._log_dir = log_dir or chatbox_log_dir()
        if not _is_writable_dir(self._log_dir):
            self._log_dir = _fallback_log_dir(self._log_dir)
        os.makedirs(self._log_dir, exist_ok=True)
        self._log_path = self._make_log_name(".jsonl")
        self._log_writer: Any = _NullJsonlWriter()
        try:
            self._log_writer = AtomicJsonlWriter(self._log_path)
        except Exception:
            self._log_dir = _fallback_log_dir(self._log_dir)
            self._log_path = self._make_log_name(".jsonl")
            try:
                self._log_writer = AtomicJsonlWriter(self._log_path)
            except Exception:
                self._log_writer = _NullJsonlWriter()
        self._feedback_writer: Optional[AtomicJsonlWriter] = None
        self.log({"type": "system", "event": "open", "ts": self._ts()})

    # -- public ---------------------------------------------------------------

    def log(self, obj: Dict[str, Any]) -> None:
        try:
            self._log_writer.write(obj)
        except Exception:
            pass

    def log_feedback(self, *, thumbs_up: bool, conversation_id: Optional[str] = None) -> None:
        if self._feedback_writer is None:
            fb_path = os.path.join(self._log_dir, "feedback.jsonl")
            try:
                self._feedback_writer = AtomicJsonlWriter(fb_path)
            except Exception:
                self._feedback_writer = _NullJsonlWriter()
        entry: Dict[str, Any] = {
            "ts": self._ts(),
            "thumbs_up": bool(thumbs_up),
        }
        if conversation_id is not None:
            entry["conversation"] = conversation_id
        try:
            self._feedback_writer.write(entry)
        except Exception:
            pass

    def suggest_transcript_path(self, ext: str = ".txt") -> str:
        return self._make_log_name(ext)

    def close(self) -> None:
        try:
            self.log({"type": "system", "event": "close", "ts": self._ts()})
            self._log_writer.close()
        except Exception:
            pass
        if self._feedback_writer is not None:
            try:
                self._feedback_writer.close()
            except Exception:
                pass

    # -- private --------------------------------------------------------------

    def _ts(self) -> str:
        return datetime.datetime.now().isoformat(timespec="seconds")

    def _make_log_name(self, ext: str) -> str:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(self._log_dir, f"chat_{stamp}{ext}")
