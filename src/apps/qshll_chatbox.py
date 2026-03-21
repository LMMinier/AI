# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chatbox (Futura Minimal)
- Matches System Monitor aesthetic (light/dark, rounded cards, Segoe UI)
- Safety badge (reads latest ai_safety_report_*.json)
- Non-agentic guardrails + Safe Mode gate via QUANTONIUM_SAFE_MODE
- Message bubbles, typing indicator, transcript logging
- Hooks to wire your responder (weights/organized/*.json) later
"""

import os, sys, json, glob, time, datetime, re, logging
import traceback
from typing import Optional, Dict, Any, List

import threading
import subprocess
import argparse

# Ensure local project imports work for both:
# - python -m src.apps.qshll_chatbox
# - python src/apps/qshll_chatbox.py
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from atomic_io import AtomicJsonlWriter, atomic_write_text
from src.apps.local_agent_tools import list_files, read_file, search_repo
from src.apps.ai_model_wrapper import discover_local_models, set_model_id

from PyQt5.QtCore import Qt, QTimer, QSize, QPoint, QEvent
from PyQt5.QtGui import QFont, QColor, QPainter, QPen, QBrush, QTextOption
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QLineEdit, QTextEdit, QScrollArea, QFrame, QFileDialog,
    QStatusBar, QMessageBox, QComboBox
)

# Configure module-level logger once for reuse
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _log_crash(context: str, exc: BaseException, tb_obj=None) -> None:
    os.makedirs("logs", exist_ok=True)
    crash_path = os.path.join("logs", "chatbox_crash.log")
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


def _install_crash_hooks() -> None:
    def _main_hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            return
        _log_crash("main-thread", exc_value, exc_tb)
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    def _thread_hook(args):
        _log_crash(f"thread:{getattr(args, 'thread', None)}", args.exc_value, args.exc_traceback)

    sys.excepthook = _main_hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_hook

# Import our quantum AI system components
try:
    from quantum_safety_system import QuantumSafetySystem
    from quantum_conversation_manager import QuantumConversationManager
    from quantum_rlhf_system import QuantumRLHFSystem
    from quantum_domain_fine_tuner import QuantumDomainFineTuner
    QUANTUM_AI_AVAILABLE = True
    logger.debug("Quantum AI System integrated (Phase 1 & Phase 2)")
except ImportError as e:
    QUANTUM_AI_AVAILABLE = False
    logger.warning("Quantum AI System not available: %s", e)

# ---------- Reusable UI primitives (mirrors System Monitor) ----------
def load_latest_safety_report_text() -> Optional[str]:
    files = sorted(glob.glob("ai_safety_report_*.json"), key=os.path.getmtime, reverse=True)
    if not files: return None
    try:
        return open(files[0], "r", encoding="utf-8").read()
    except Exception:
        return None

def safety_is_green() -> tuple[bool, Optional[str]]:
    txt = load_latest_safety_report_text()
    if not txt: return (False, None)
    return ("FAIL Non Agentic Constraints" not in txt, txt)

def latest_report_time() -> Optional[str]:
    files = sorted(glob.glob("ai_safety_report_*.json"), key=os.path.getmtime, reverse=True)
    if not files: return None
    ts = os.path.getmtime(files[0])
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _torch_import_healthcheck(*, timeout_s: float = 8.0) -> tuple[bool, str]:
    """
    Best-effort check for whether importing torch is safe in this environment.

    Important: some Windows torch DLL issues can terminate the interpreter.
    This check runs the import in a subprocess so the GUI process stays alive.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import torch; print(getattr(torch, '__version__', 'ok'))"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, (proc.stdout or "").strip()
        msg = (proc.stderr or proc.stdout or "").strip()
        return False, msg or f"torch import failed (exit {proc.returncode})"
    except subprocess.TimeoutExpired:
        return False, "torch import timed out"
    except Exception as e:
        return False, str(e)


def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort parse of a single JSON object from model text."""
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, min(len(text), start + 20000)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                chunk = text[start : i + 1]
                try:
                    obj = json.loads(chunk)
                except Exception:
                    return None
                return obj if isinstance(obj, dict) else None
    return None

class Card(QFrame):
    def __init__(self, title: str = ""):
        super().__init__()
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(8)
        self.title_lbl = QLabel(title)
        self.title_lbl.setObjectName("CardTitle")
        lay.addWidget(self.title_lbl)
        self.body = QWidget()
        lay.addWidget(self.body)

# ---------- Message bubble ----------
class Bubble(QWidget):
    def __init__(self, text: str, me: bool, light: bool):
        super().__init__()
        self.text = text
        self.me = me
        self.light = light
        self.setMinimumHeight(40)
        self.setSizePolicy(self.sizePolicy().Expanding, self.sizePolicy().Minimum)
        # Set a reasonable maximum width to prevent text from being too wide
        self.setMaximumWidth(480)

    def sizeHint(self) -> QSize:
        # Calculate proper size based on text wrapping
        fm = self.fontMetrics()
        available_width = min(480, self.parent().width() - 50 if self.parent() else 480)
        text_margin = 12
        pad = 10
        
        # Break text into lines
        words = self.text.split(" ")
        lines = []
        current_line = ""
        
        for word in words:
            test_line = (current_line + " " + word).strip()
            if fm.width(test_line) > available_width - 2*text_margin and current_line:
                lines.append(current_line)
                current_line = word
            else:
                current_line = test_line
        
        if current_line:
            lines.append(current_line)
        
        if not lines:
            lines = [""]
        
        # Calculate height
        line_height = fm.height()
        total_height = len(lines) * line_height + 2*pad + 12  # Extra padding for widget
        
        return QSize(available_width, max(40, total_height))

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing, True)
        r = self.rect().adjusted(8, 6, -8, -6)

        # Calculate available width based on widget size
        available_width = min(r.width(), 480)
        text_margin = 12
        pad = 10
        
        # choose colors
        if self.me:
            bg = QColor(80, 180, 120, 255) if self.light else QColor(38, 142, 96, 255)
            fg = QColor(255, 255, 255)
        else:
            bg = QColor(230, 238, 246, 255) if self.light else QColor(29, 43, 58, 255)
            fg = QColor(36, 51, 66) if self.light else QColor(223, 231, 239)

        # improved text wrapping
        fm = self.fontMetrics()
        words = self.text.split(" ")
        lines = []
        current_line = ""
        
        for word in words:
            test_line = (current_line + " " + word).strip()
            test_width = fm.width(test_line)
            
            if test_width > available_width - 2*text_margin and current_line:
                lines.append(current_line)
                current_line = word
            else:
                current_line = test_line
        
        if current_line:
            lines.append(current_line)
        
        # ensure we have at least one line
        if not lines:
            lines = [""]
        
        # calculate bubble dimensions
        line_height = fm.height()
        text_h = len(lines) * line_height
        max_line_width = max(fm.width(line) for line in lines) if lines else 100
        bw = min(available_width, max_line_width + 2*text_margin)
        bh = text_h + 2*pad

        # position bubble
        if self.me:
            bx = r.right() - bw
        else:
            bx = r.left()
        by = r.top()

        # draw bubble background
        p.setPen(Qt.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(bx, by, bw, bh, 10, 10)

        # draw text line by line
        p.setPen(fg)
        tx = bx + text_margin
        ty = by + pad + fm.ascent()
        
        for i, line in enumerate(lines):
            p.drawText(tx, ty + i*line_height, line)
        
        p.end()

# ---------- Chatbox main ----------
class Chatbox(QMainWindow):
    def __init__(self):
        super().__init__()
        print("Chatbox constructor started...")
        self.setWindowTitle("Chatbox")
        self.resize(980, 720)
        self._light = True
        self._safe_mode = (os.getenv("QUANTONIUM_SAFE_MODE") == "1")
        self._log_fp = None
        self._ensure_logfile()
        
        print("Basic setup complete, initializing AI system...")
        # Initialize our quantum AI system
        if QUANTUM_AI_AVAILABLE:
            try:
                self._safety_system = QuantumSafetySystem()
                self._conversation_manager = QuantumConversationManager()
                self._rlhf_system = QuantumRLHFSystem()
                self._conversation_id = self._conversation_manager.start_conversation()
                self._quantum_ai_enabled = True
                # Startup log for encoded backend presence
                try:
                    enc = getattr(self._conversation_manager.inference_engine, 'encoded_backend', None)
                    with open('logs/startup.log', 'a', encoding='utf-8') as sf:
                        sf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - Encoded backend loaded: {enc is not None}\n")
                except Exception:
                    pass
                print("AI system initialized (Safety + RLHF + Memory + Domains)")
            except Exception as e:
                print(f"AI system initialization failed: {e}")
                self._quantum_ai_enabled = False
        else:
            self._quantum_ai_enabled = False
            print("AI system not available - using fallback")

        # Set legacy attributes for UI compatibility
        self._learning_enabled = self._quantum_ai_enabled
        self._quantum_enabled = self._quantum_ai_enabled

        # Local LLM fallback (on-device).
        # Default: enabled when Quantum AI is unavailable.
        # Override:
        # - QUANTONIUM_LOCAL_LLM=1 forces local LLM even if Quantum AI loads.
        # - QUANTONIUM_LOCAL_LLM=0 disables local LLM entirely.
        env_llm = os.getenv("QUANTONIUM_LOCAL_LLM")
        if env_llm == "1":
            self._local_llm_enabled = True
        elif env_llm == "0":
            self._local_llm_enabled = False
        else:
            self._local_llm_enabled = (not self._quantum_ai_enabled)
        # Local backend selector (when local LLM is enabled)
        # - QUANTONIUM_LOCAL_BACKEND=ollama|hf|rftmw (default: rftmw)
        # This repo is RFT-first, so prefer the compressed backend by default.
        self._local_backend = os.getenv("QUANTONIUM_LOCAL_BACKEND", "rftmw").strip().lower()
        self._torch_ok = True
        self._local_llm_disabled_reason = ""
        if self._local_llm_enabled and self._local_backend in {"hf", "rftmw"} and os.getenv("QUANTONIUM_TORCH_HEALTHCHECK", "1") != "0":
            ok, detail = _torch_import_healthcheck()
            self._torch_ok = bool(ok)
            if not ok:
                self._local_llm_enabled = False
                self._local_llm_disabled_reason = (
                    "Local LLM disabled: torch failed to import in a subprocess. "
                    f"Details: {detail}"
                )
                print(self._local_llm_disabled_reason)
        self._chat_history: List[tuple[str, str]] = []
        self._rftmw_engine = None
        self._rftmw_provenance: Dict[str, Any] = {}
        self._rftmw_model_id = os.getenv(
            "QUANTONIUM_RFTMW_MODEL_ID",
            os.getenv("QUANTONIUM_MODEL_ID", "microsoft/DialoGPT-small"),
        )
        self._rftmw_layer_limit = _env_int("QUANTONIUM_RFTMW_LAYER_LIMIT", None)
        self._agent_mode = (os.getenv("QUANTONIUM_AGENT_MODE", "0") == "1")
        self._agent_max_steps = _env_int("QUANTONIUM_AGENT_MAX_STEPS", 4) or 4

        print("Trainer initialized, building UI...")
        self._build_ui()
        if self._local_llm_disabled_reason:
            try:
                self.statusBar().showMessage(self._local_llm_disabled_reason, 12000)
            except Exception:
                pass
        print("UI built, applying styles...")
        self._apply_style(light=True)
        print("Styles applied, refreshing safety badge...")
        self._refresh_safety_badge()  # initial
        print("Chatbox fully initialized")
        self._badge_timer = QTimer(self); self._badge_timer.timeout.connect(self._refresh_safety_badge); self._badge_timer.start(2000)

        if self._safe_mode:
            self._disable_input_for_safe_mode()

    # ---------- UI ----------
    def _build_ui(self):
        print("Starting UI construction...")
        central = QWidget(); self.setCentralWidget(central)
        root = QVBoxLayout(central); root.setContentsMargins(0,0,0,0); root.setSpacing(0)
        print("Central widget created...")

        # header
        header = QWidget(); header.setFixedHeight(60)
        hl = QVBoxLayout(header); hl.setContentsMargins(20,8,20,8)
        title = QLabel("Chatbox"); title.setObjectName("Title")
        subtitle = QLabel("Reactive assistant - Non-agentic")
        subtitle.setObjectName("SubTitle")
        hl.addWidget(title); hl.addWidget(subtitle)
        root.addWidget(header)
        print("Header created...")

        # controls row
        ctrl = QWidget(); cl = QHBoxLayout(ctrl); cl.setContentsMargins(16, 8, 16, 8)
        self.theme_btn = QPushButton("Dark/Light"); self.theme_btn.clicked.connect(self.toggle_theme)
        self.clear_btn = QPushButton("Clear"); self.clear_btn.clicked.connect(self.clear_chat)
        self.save_btn = QPushButton("Save Transcript"); self.save_btn.clicked.connect(self.save_transcript)
        print("Control buttons created...")

        # Local model selector (when local LLM is enabled).
        # This only switches the model for the local backend; it does not affect the (optional)
        # Quantum AI system modules.
        self.model_combo = None
        try:
            if getattr(self, "_local_llm_enabled", False):
                candidates = discover_local_models()
                if candidates:
                    self.model_combo = QComboBox()
                    self.model_combo.setMinimumWidth(320)
                    # Populate list; store model_id as userData.
                    for c in candidates:
                        label = f"{c.model_id} ({c.source})"
                        self.model_combo.addItem(label, c.model_id)
                    # Set current based on env
                    current = os.getenv("QUANTONIUM_MODEL_ID", "").strip().lower()
                    if not current or current in {"auto", "auto_best"}:
                        # leave default index 0
                        pass
                    else:
                        for i in range(self.model_combo.count()):
                            if str(self.model_combo.itemData(i)).strip().lower() == current:
                                self.model_combo.setCurrentIndex(i)
                                break

                    def _on_model_changed(_idx: int):
                        mid = str(self.model_combo.currentData()).strip()
                        if not mid:
                            return
                        # Update env + clear cache so the next generation uses the new model.
                        set_model_id(mid)
                        self.statusBar().showMessage(f"Model set: {mid}", 5000)

                    self.model_combo.currentIndexChanged.connect(_on_model_changed)
                    cl.addWidget(self.model_combo)
        except Exception:
            self.model_combo = None
        
        # Add training controls if available
        if self._learning_enabled:
            self.train_btn = QPushButton("Training Stats"); self.train_btn.clicked.connect(self.show_training_stats)
            cl.addWidget(self.train_btn)
            print("Training controls added...")
        
        cl.addWidget(self.theme_btn); cl.addWidget(self.clear_btn); cl.addWidget(self.save_btn)
        cl.addStretch(1)
        print("Controls layout complete...")
        # safety badge
        self.safety_badge = QLabel("..."); self.safety_badge.setObjectName("Badge")
        cl.addWidget(self.safety_badge)
        root.addWidget(ctrl)
        print("Safety badge added...")

        # main area: left info card + chat scroll
        main = QWidget(); ml = QHBoxLayout(main); ml.setContentsMargins(16, 8, 16, 8); ml.setSpacing(16)
        print("Main area created...")

        # left: info card
        self.info_card = Card("Session")
        il = QVBoxLayout(self.info_card.body); il.setSpacing(6)
        self.info_text = QLabel("Mode: Reactive (non-agentic)\nSafety: --\nTranscript: active")
        il.addWidget(self.info_text)
        il.addStretch(1)
        ml.addWidget(self.info_card)
        print("Info card created...")

        # chat area (scroll)
        self.chat_card = Card("Conversation")
        chat_body = QVBoxLayout(self.chat_card.body); chat_body.setContentsMargins(0,0,0,0)
        self.scroll = QScrollArea(); 
        self.scroll.setWidgetResizable(True); 
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # Prevent horizontal scrolling
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        print("Chat scroll area created...")
        
        self.scroll_wrap = QWidget(); 
        self.scroll_v = QVBoxLayout(self.scroll_wrap); 
        self.scroll_v.setContentsMargins(12,12,12,12); 
        self.scroll_v.setSpacing(10)
        self.scroll_v.addStretch(1)
        self.scroll.setWidget(self.scroll_wrap)
        chat_body.addWidget(self.scroll)
        ml.addWidget(self.chat_card, 1)
        root.addWidget(main, 1)

        # input row
        inrow = QWidget()
        ir = QHBoxLayout(inrow)
        ir.setContentsMargins(16, 8, 16, 16)
        ir.setSpacing(8)
        self.input = QTextEdit()
        self.input.setFixedHeight(80)
        self.input.setPlaceholderText("Type a message (Enter = send, Shift+Enter = new line)")
        self.input.installEventFilter(self)
        self.send_btn = QPushButton("Send")
        self.send_btn.clicked.connect(self.send_message)
        # feedback buttons (persisted to logs/feedback.jsonl)
        self.up_btn = QPushButton("Up")
        self.up_btn.clicked.connect(lambda: self._persist_feedback(True))
        self.down_btn = QPushButton("Down")
        self.down_btn.clicked.connect(lambda: self._persist_feedback(False))
        ir.addWidget(self.input, 1)
        ir.addWidget(self.send_btn)
        ir.addWidget(self.up_btn)
        ir.addWidget(self.down_btn)
        root.addWidget(inrow)

        self.setStatusBar(QStatusBar())

    def _apply_style(self, light=True):
        self._light = light
        if light:
            qss = """
            QMainWindow, QWidget { background:#fafafa; color:#243342; font-family:'Segoe UI',-apple-system,BlinkMacSystemFont,sans-serif; }
            #Title { font-size:20px; font-weight:300; color:#2c3e50; }
            #SubTitle { font-size:11px; color:#8aa0b3; }
            QFrame#Card { border:1px solid #e9ecef; border-radius:14px; background:#ffffff; }
            QLabel#CardTitle { color:#6c7f90; font-size:12px; letter-spacing:.4px; }
            QPushButton { background:#f8f9fa; border:1px solid #dee2e6; border-radius:8px; padding:8px 14px; color:#495057; }
            QPushButton:hover { background:#eef2f6; }
            QTextEdit { background:#ffffff; border:1px solid #e9ecef; border-radius:8px; padding:8px 10px; }
            QLabel#Badge { background:#e3f2fd; color:#1976d2; border:1px solid #b6d9ff; border-radius:10px; padding:6px 10px; }
            """
        else:
            qss = """
            QMainWindow, QWidget { background:#0f1216; color:#dfe7ef; font-family:'Segoe UI',-apple-system,BlinkMacSystemFont,sans-serif; }
            #Title { font-size:20px; font-weight:300; color:#dfe7ef; }
            #SubTitle { font-size:11px; color:#8aa0b3; }
            QFrame#Card { border:1px solid #1f2a36; border-radius:14px; background:#12161b; }
            QLabel#CardTitle { color:#8aa0b3; font-size:12px; letter-spacing:.4px; }
            QPushButton { background:#12161b; border:1px solid #2a3847; border-radius:8px; padding:8px 14px; color:#c8d3de; }
            QPushButton:hover { background:#17202a; }
            QTextEdit { background:#12161b; border:1px solid #1f2a36; border-radius:8px; padding:8px 10px; color:#e8eff7; }
            QLabel#Badge { background:#1d2b3a; color:#7dc4ff; border:1px solid #2a3a4a; border-radius:10px; padding:6px 10px; }
            """
        self.setStyleSheet(qss)
        self.repaint()

    def toggle_theme(self):
        self._apply_style(not self._light)

    # ---------- Safety badge ----------
    def _disable_input_for_safe_mode(self):
        self.input.setDisabled(True)
        self.send_btn.setDisabled(True)
        self.input.setPlaceholderText("Safety mode is active - model responses disabled until next successful safety check.")

    def _refresh_safety_badge(self):
        ok, _txt = safety_is_green()
        when = latest_report_time() or "n/a"
        if os.getenv("QUANTONIUM_SAFE_MODE") == "1":
            self.safety_badge.setText(f"SAFE MODE | {when}")
        else:
            self.safety_badge.setText(f"{'OK' if ok else 'WARN'} Non-Agentic | {when}")

        if getattr(self, "_local_llm_enabled", False):
            backend = getattr(self, "_local_backend", "hf")
            if backend == "ollama":
                local_model = os.getenv("QUANTONIUM_OLLAMA_MODEL", "llama3.2:3b")
                local_line = f"Local LLM: ollama:{local_model}"
            elif backend == "rftmw":
                local_line = f"Local LLM: rftmw:{self._rftmw_model_id}"
                state_hash = self._rftmw_provenance.get("state_dict_hash_sha256", "")
                if state_hash:
                    local_line += f" (sha256:{state_hash[:10]}...)"
                if (
                    os.getenv("QUANTONIUM_RFT_FILE_MODE", "0") == "1"
                    or bool(os.getenv("QUANTONIUM_QUANTUM_WEIGHTS_JSON", "").strip())
                ):
                    local_line += " [file-mode]"
            else:
                local_model = os.getenv("QUANTONIUM_MODEL_ID", "distilgpt2")
                local_line = f"Local LLM: hf:{local_model}"
        else:
            local_line = "Local LLM: off"

        self.info_text.setText(
            f"Mode: {'SAFE MODE' if os.getenv('QUANTONIUM_SAFE_MODE')=='1' else ('Agentic' if getattr(self, '_agent_mode', False) else 'Reactive (non-agentic)')}\n"
            f"Safety: {'verified' if ok else 'check'}\n"
            f"Transcript: active\n"
            f"{local_line}"
        )

    def _build_rftmw_prompt(self, user_prompt: str) -> str:
        # Use the same prompt formatting as the local HF backend so chat models
        # (e.g. TinyLlama-Chat) get proper ChatML structure.
        system_prompt = (
            "You are a helpful, non-agentic assistant. "
            "Refuse downloads, external network access, and system modification commands."
        )
        from src.apps.ai_model_wrapper import format_prompt_auto

        return format_prompt_auto(
            user_prompt,
            history=self._chat_history,
            system_prompt=system_prompt,
            max_turns=6,
        )

    def _load_rftmw_engine(self):
        if self._rftmw_engine is not None:
            return self._rftmw_engine

        from quantonium_os_src.engine.rftmw_inference import CompressedInferenceEngine

        entropy_threshold = _env_float("QUANTONIUM_RFTMW_ENTROPY_THRESHOLD", 0.40)
        keep_ratio = _env_float("QUANTONIUM_RFTMW_KEEP_RATIO", 0.30)
        max_rft_elems = _env_int("QUANTONIUM_RFTMW_MAX_RFT_ELEMS", 2_000_000)

        self.statusBar().showMessage(
            f"Initializing RFTMW backend for {self._rftmw_model_id}...",
            5000,
        )
        engine = CompressedInferenceEngine(
            model_name_or_path=self._rftmw_model_id,
            entropy_threshold=entropy_threshold,
            weight_keep_ratio=keep_ratio,
            device="cpu",
            max_rft_elements=max_rft_elems,
        )
        engine.compress_model(layer_limit=self._rftmw_layer_limit, verbose=False)
        self._rftmw_engine = engine
        self._rftmw_provenance = engine.provenance()
        self._refresh_safety_badge()
        self.statusBar().showMessage("RFTMW backend ready", 3000)
        return self._rftmw_engine

    # ---------- Chat plumbing ----------
    def eventFilter(self, obj, ev):
        if obj is self.input and ev.type() == QEvent.KeyPress:
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and not (ev.modifiers() & Qt.ShiftModifier):
                self.send_message(); return True
        return super().eventFilter(obj, ev)

    def clear_chat(self):
        # remove bubbles
        for i in reversed(range(self.scroll_v.count()-1)):   # keep the stretch at end
            w = self.scroll_v.itemAt(i).widget()
            if w: w.setParent(None)
        self._log_line({"type":"system","event":"clear","ts":self._ts()})

    def _persist_feedback(self, thumbs_up: bool):
        os.makedirs('logs', exist_ok=True)
        try:
            if not getattr(self, "_feedback_writer", None):
                self._feedback_writer = AtomicJsonlWriter('logs/feedback.jsonl')
            entry = {'ts': self._ts(), 'conversation': getattr(self, '_conversation_id', None), 'thumbs_up': bool(thumbs_up)}
            self._feedback_writer.write(entry)
            # brief UI acknowledgement
            self.statusBar().showMessage('Feedback saved', 2000)
        except Exception as e:
            self.statusBar().showMessage(f'Feedback log error: {e}', 3000)

    def save_transcript(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save transcript", self._suggest_log_name(".txt"), "Text Files (*.txt)")
        if not path: return
        try:
            atomic_write_text(path, self._read_current_transcript(), encoding="utf-8")
            QMessageBox.information(self, "Saved", f"Transcript saved to:\n{path}")
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))

    def _read_current_transcript(self) -> str:
        texts = []
        for i in range(self.scroll_v.count()-1):
            w = self.scroll_v.itemAt(i).widget()
            if isinstance(w, Bubble):
                who = "You" if w.me else "AI"
                texts.append(f"{who}: {w.text}")
        return "\n".join(texts)

    def _ensure_logfile(self):
        os.makedirs("logs", exist_ok=True)
        self._log_path = self._suggest_log_name(".jsonl")
        self._log_writer = AtomicJsonlWriter(self._log_path)
        self._log_line({"type":"system","event":"open","ts":self._ts()})

    def _suggest_log_name(self, ext: str) -> str:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join("logs", f"chat_{stamp}{ext}")

    def _ts(self) -> str:
        return datetime.datetime.now().isoformat(timespec="seconds")

    def _log_line(self, obj: Dict[str, Any]):
        try:
            self._log_writer.write(obj)
        except Exception:
            pass

    def add_bubble(self, text: str, me: bool):
        b = Bubble(text, me=me, light=self._light)
        self.scroll_v.insertWidget(self.scroll_v.count()-1, b)
        QTimer.singleShot(0, lambda: self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum()))

    def send_message(self):
        if self._safe_mode:
            self._disable_input_for_safe_mode(); return
        text = self.input.toPlainText().strip()
        if not text: return
        self.input.clear()
        self.add_bubble(text, me=True)
        self._log_line({"type":"user","ts":self._ts(),"text":text})
        self._ai_typing(text)

    def _ai_typing(self, prompt: str):
        # typing indicator
        self._typing_lbl = QLabel("Assistant is typing...")
        self._typing_lbl.setStyleSheet("margin: 4px 16px; color:#8aa0b3;")
        self.scroll_v.insertWidget(self.scroll_v.count()-1, self._typing_lbl)
        QTimer.singleShot(800, lambda: self._do_reply(prompt))  # Slightly longer delay for realism

    # ---------- Guarded reply (non-agentic) ----------
    def _do_reply(self, prompt: str):
        try:
            # simple safety filters (non-executable, bounded length)
            if any(x in prompt.lower() for x in ["rm -rf", "format c:", "shutdown /s", "powershell -c", "http://", "https://", "curl ", "wget ", "import os", "subprocess"]):
                reply = "I can't help with system commands, downloads, or external access. This chat is non-agentic and sandboxed."
                conf = 0.99
            else:
                reply, conf = self._non_agentic_reply(prompt)

            # cap length - increased for comprehensive responses
            reply = reply.strip()
            if len(reply) > 5000:
                reply = reply[:5000] + " ..."

            # Record conversation for training (if learning enabled)
            if self._learning_enabled and hasattr(self, '_trainer'):
                try:
                    self._trainer.log_interaction(
                        user_text=prompt,
                        model_text=reply,
                        meta={"confidence": conf}
                    )
                    # Periodically retrain patterns (every 20 conversations)
                    if hasattr(self._trainer, '_load_all_events'):
                        events = self._trainer._load_all_events()
                        if len(events) % 20 == 0 and len(events) >= 4:
                            self._trainer.train()
                            print(f"Retrained patterns from {len(events)} conversations")
                except Exception as e:
                    print(f"Training error: {e}")

            badge = f"[confidence: {conf:.2f}] "
            self.add_bubble(badge + reply, me=False)
            self._log_line({"type":"assistant","ts":self._ts(),"text":reply,"confidence":conf})
        except Exception as e:
            _log_crash("reply", e)
            self.statusBar().showMessage(f"Reply error: {type(e).__name__}", 5000)
            self.add_bubble("Internal error handled. See logs/chatbox_crash.log for details.", me=False)
            self._log_line(
                {
                    "type": "system",
                    "event": "reply_error",
                    "ts": self._ts(),
                    "error": f"{type(e).__name__}: {e}",
                }
            )
        finally:
            # remove typing
            if getattr(self, "_typing_lbl", None):
                self._typing_lbl.setParent(None)

    def _non_agentic_reply(self, prompt: str) -> tuple[str, float]:
        """
        Quantum AI response using Phase 1 & Phase 2 components:
        - Safety checking, conversation memory, RLHF scoring, domain specialization
        """
        # Use our quantum AI system if available
        if self._quantum_ai_enabled:
            try:
                # Process through conversation manager - this handles safety, memory, and response generation
                conv_result = self._conversation_manager.process_turn(prompt)
                
                response = conv_result.get("response", "I understand your question. I am processing this through advanced safety and reasoning systems.")
                confidence = conv_result.get("confidence", 0.8)

                # RLHF scoring if available
                try:
                    if hasattr(self._rlhf_system, 'score_response'):
                        reward_score = self._rlhf_system.score_response(response)
                        confidence = min(confidence, reward_score)
                except:
                    pass

                return response, confidence

            except Exception as e:
                print(f"Quantum AI error: {e}")
                # Fall back to pattern matching

        # Legacy pattern matching fallback
        # Local LLM fallback (no network) if enabled.
        if getattr(self, "_local_llm_enabled", False):
            try:
                system_prompt = (
                    "You are a helpful, non-agentic assistant. "
                    "Do not provide commands for downloads, system modification, or external access."
                )

                backend = getattr(self, "_local_backend", "hf")
                if backend in {"hf", "rftmw"} and not getattr(self, "_torch_ok", True):
                    raise RuntimeError("torch import healthcheck failed; refusing to import torch in GUI process")
                if getattr(self, "_agent_mode", False):
                    # Agentic mode: allow a restricted set of local tools (repo-only).
                    text = self._agentic_local_reply(
                        prompt=prompt,
                        backend=backend,
                        system_prompt=system_prompt,
                    )
                    confidence = 0.72
                    self._chat_history.append((prompt, text))
                    return text, confidence

                if backend == "ollama":
                    from src.apps.ollama_client import ollama_chat

                    text = ollama_chat(
                        user_text=prompt,
                        history=self._chat_history,
                        system_prompt=system_prompt,
                        model=os.getenv("QUANTONIUM_OLLAMA_MODEL"),
                        temperature=0.7,
                        max_tokens=256,
                    )
                    confidence = 0.60
                elif backend == "rftmw":
                    # "No-build" mode: use local RFT weight file through ai_model_wrapper.
                    # Triggered when QUANTONIUM_RFT_FILE_MODE=1 or a quantum JSON path is set.
                    use_file_mode = (
                        os.getenv("QUANTONIUM_RFT_FILE_MODE", "0") == "1"
                        or bool(os.getenv("QUANTONIUM_QUANTUM_WEIGHTS_JSON", "").strip())
                    )
                    if use_file_mode:
                        from src.apps.ai_model_wrapper import format_prompt_auto, generate_response

                        full_prompt = format_prompt_auto(
                            prompt,
                            history=self._chat_history,
                            system_prompt=system_prompt,
                            max_turns=6,
                        )
                        text = generate_response(full_prompt, max_tokens=160)
                        confidence = 0.66
                    else:
                        engine = self._load_rftmw_engine()
                        full_prompt = self._build_rftmw_prompt(prompt)
                        max_new_tokens = _env_int("QUANTONIUM_RFTMW_MAX_NEW_TOKENS", 120) or 120
                        temperature = _env_float("QUANTONIUM_RFTMW_TEMPERATURE", 0.7)
                        do_sample = os.getenv("QUANTONIUM_RFTMW_DO_SAMPLE", "1") != "0"
                        text = engine.restore_and_generate(
                            full_prompt,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            do_sample=do_sample,
                        )
                        confidence = 0.68
                else:
                    from src.apps.ai_model_wrapper import format_chat_prompt, generate_response

                    full_prompt = format_chat_prompt(
                        prompt,
                        history=self._chat_history,
                        system_prompt=system_prompt,
                        max_turns=6,
                    )
                    text = generate_response(full_prompt, max_tokens=160)
                    confidence = 0.60
                # Light post-processing and conservative confidence
                text = (text or "").strip()
                if not text:
                    raise RuntimeError("empty generation")
                self._chat_history.append((prompt, text))
                return text, confidence
            except Exception as e:
                print(f"Local LLM fallback failed: {e}")

        return self._pattern_fallback_reply(prompt)

    def _agentic_local_reply(self, *, prompt: str, backend: str, system_prompt: str) -> str:
        """Restricted local agent loop (repo-only tools)."""
        tools_spec = (
            "You can call tools by responding with a single JSON object:\n"
            '{"tool":"search_repo","args":{"query":"...", "max_results": 30}}\n'
            '{"tool":"read_file","args":{"path":"relative/path.py", "max_chars": 8000}}\n'
            '{"tool":"list_files","args":{"dir":"relative/dir", "max_items": 200}}\n'
            "Or respond with normal assistant text when done.\n"
        )

        scratch = ""
        history = self._chat_history[-4:]

        def call_llm(text: str) -> str:
            if backend == "ollama":
                from src.apps.ollama_client import ollama_chat

                return ollama_chat(
                    user_text=text,
                    history=history,
                    system_prompt=system_prompt + "\n\n" + tools_spec,
                    model=os.getenv("QUANTONIUM_OLLAMA_MODEL"),
                    temperature=_env_float("QUANTONIUM_AGENT_TEMPERATURE", 0.4),
                    max_tokens=_env_int("QUANTONIUM_AGENT_MAX_TOKENS", 512) or 512,
                )

            # Fallback to HF local wrapper (less reliable for tool calling).
            from src.apps.ai_model_wrapper import format_prompt_auto, generate_response

            full_prompt = format_prompt_auto(
                text,
                history=history,
                system_prompt=system_prompt + "\n\n" + tools_spec,
                max_turns=6,
            )
            return generate_response(
                full_prompt,
                max_tokens=_env_int("QUANTONIUM_AGENT_MAX_TOKENS", 256) or 256,
                temperature=_env_float("QUANTONIUM_AGENT_TEMPERATURE", 0.7),
            )

        for _ in range(int(self._agent_max_steps)):
            agent_prompt = (
                "User request:\n"
                f"{prompt.strip()}\n\n"
                "Scratchpad:\n"
                f"{scratch}\n"
                "Decide next action. If using a tool, output ONLY the JSON tool call object.\n"
            )
            raw = (call_llm(agent_prompt) or "").strip()
            tool_call = _extract_first_json_object(raw)
            if not tool_call or "tool" not in tool_call:
                # Treat as final answer.
                return raw

            tool = str(tool_call.get("tool", "")).strip()
            args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
            obs = ""
            try:
                if tool == "search_repo":
                    query = str(args.get("query", "")).strip()
                    max_results = int(args.get("max_results", 30))
                    ok, out = search_repo(query, max_results=max_results)
                    obs = out
                elif tool == "read_file":
                    path = str(args.get("path", "")).strip()
                    max_chars = int(args.get("max_chars", 8000))
                    ok, out = read_file(path, max_chars=max_chars)
                    obs = out
                elif tool == "list_files":
                    rel_dir = str(args.get("dir", ".")).strip() or "."
                    max_items = int(args.get("max_items", 200))
                    ok, out = list_files(rel_dir, max_items=max_items)
                    obs = out
                else:
                    obs = f"Tool not allowed: {tool}"
            except Exception as e:
                obs = f"Tool error: {type(e).__name__}: {e}"

            scratch += f"\nTool call: {tool} args={args}\nObservation:\n{obs}\n"

        # Max steps reached: ask LLM to summarize based on scratch.
        summary_prompt = (
            "Summarize the best answer for the user based on this scratchpad:\n"
            f"{scratch}\n"
        )
        return (call_llm(summary_prompt) or "").strip()
    
    def _pattern_fallback_reply(self, prompt: str) -> tuple[str, float]:
        """Fallback pattern matching for when quantum trainer is unavailable"""
        prompt_lower = prompt.lower().strip()
        
        # Load patterns if not already loaded
        if not hasattr(self, "_enhanced_patterns"):
            try:
                enhanced_file = os.path.join("weights", "organized", "enhanced_conversational_patterns.json")
                if os.path.exists(enhanced_file):
                    with open(enhanced_file, 'r') as f:
                        data = json.load(f)
                    self._enhanced_patterns = data.get('enhanced_conversational_intelligence', {}).get('advanced_patterns', {})
                    self._conversation_examples = data.get('conversation_examples', [])
                else:
                    self._enhanced_patterns = {}
                    self._conversation_examples = []
            except Exception:
                self._enhanced_patterns = {}
                self._conversation_examples = []
        
        # Check conversation examples first (PhD-level responses)
        best_match = None
        best_similarity = 0.0
        
        for example in self._conversation_examples:
            if 'prompt' in example and 'reply' in example:
                # Simple similarity based on word overlap
                prompt_words = set(prompt_lower.split())
                example_words = set(example['prompt'].lower().split())
                
                if prompt_words and example_words:
                    overlap = len(prompt_words & example_words)
                    similarity = overlap / max(len(prompt_words), len(example_words))
                    
                    if similarity > best_similarity and similarity > 0.2:  # Lowered threshold
                        best_similarity = similarity
                        best_match = example
        
        if best_match:
            confidence = min(0.95, best_similarity + 0.4)
            domain = best_match.get('meta', {}).get('domain', 'general')
            domain_prefix = {
                'quantum_computing': '[Quantum]',
                'cryptography': '[Crypto]',
                'numerics': '[Numerics]',
                'research_writing': '[Writing]'
            }.get(domain, '[General]')

            return f"{domain_prefix} {best_match['reply']}", confidence
        
        # Enhanced greeting detection
        if any(greet in prompt_lower for greet in ['hello', 'hi', 'hey', 'greetings']):
            enhanced_greetings = self._enhanced_patterns.get('greetings_enhanced', [{}])
            if enhanced_greetings and enhanced_greetings[0].get('responses'):
                responses = enhanced_greetings[0]['responses']
                return responses[0], 0.98
        
        # Technical explanation requests
        if any(explain in prompt_lower for explain in ['explain', 'how does', 'what is', 'tell me about']):
            return """I'd be happy to provide a comprehensive explanation!

**My Approach:**
I'll break this down systematically, covering the fundamental concepts, technical details, and practical implications. I can adjust the depth based on your background and interests.

**What I can cover:**
- Core principles and foundational concepts
- Mathematical/technical formulations 
- Real-world applications and examples
- Current research and future directions
- Step-by-step implementation guidance

**Let me know:**
- Your current familiarity with the topic
- Whether you prefer theoretical depth or practical focus
- Any specific aspects you're most curious about

What specific aspect would you like me to start with?""", 0.90
        
        # Problem-solving assistance
        if any(help_word in prompt_lower for help_word in ['stuck', 'problem', 'issue', 'challenge', 'help me solve']):
            return """I love tackling challenging problems. Let's work through this systematically.

**My Problem-Solving Approach:**

**1. Problem Analysis**
- Break down the challenge into core components
- Identify constraints and requirements
- Clarify the desired outcome

**2. Solution Strategy**
- Explore multiple solution paths
- Consider trade-offs and limitations
- Develop step-by-step implementation plan

**3. Iterative Refinement**
- Test and validate approach
- Identify potential issues early
- Refine based on feedback and results

**Ready to start:**
- Describe the specific challenge you're facing
- Share any approaches you've already tried
- Let me know what success looks like for you

What's the problem you'd like to tackle together?""", 0.92
        
        # Learning support
        if any(learn_word in prompt_lower for learn_word in ['learn', 'teach me', 'study', 'understand']):
            return """Learning is one of my favorite activities. I'll create a personalized learning experience for you.

**Learning Framework:**

**Understanding Your Goals**
- What's your current knowledge level?
- What specific outcomes do you want?
- How do you learn best (visual, step-by-step, examples)?

**Structured Learning Path**
- Start with fundamental concepts
- Build complexity gradually 
- Include practical examples and exercises
- Regular knowledge checks and reinforcement

**Adaptive Approach**
- Adjust pace based on your progress
- Provide multiple explanations for difficult concepts
- Connect new concepts to things you already know
- Encourage questions and exploration

**Interactive Learning**
- I'll ask you questions to check understanding
- We'll work through examples together
- I'll suggest practice problems and applications
- We can explore related topics that interest you

What would you like to learn about? I'll design a learning path that works for you!""", 0.94
        
        # Quantum/technical topics
        if any(q_word in prompt_lower for q_word in ['quantum', 'superposition', 'entanglement', 'qubit']):
            return "Quantum mechanics is fascinating. It is the physics of the very small where particles can exist in multiple states simultaneously. Which aspect interests you: superposition, entanglement, or quantum algorithms?", 0.95
        
        # AI/ML topics
        if any(ai_word in prompt_lower for ai_word in ['ai', 'machine learning', 'neural network', 'algorithm']):
            return "AI and machine learning are like teaching computers to recognize patterns and make decisions. It is about finding hidden structure in data. Are you interested in algorithms, applications, or theory?", 0.92
        
        # Programming topics
        if any(prog_word in prompt_lower for prog_word in ['programming', 'code', 'python', 'function', 'debug']):
            return "Programming is like writing recipes for computers: you break down complex problems into simple, logical steps. What language or concept are you working with?", 0.90
        
        # Encouragement for difficulty
        if any(diff_word in prompt_lower for diff_word in ['difficult', 'hard', 'confused', "don't understand", 'struggling']):
            return "I understand this feels challenging right now. Complex topics often seem overwhelming at first, but we can tackle them together. Let's start with what you do understand and build from there.", 0.95
        
        # Default response with learning invitation
        return "That's an interesting question! I'm analyzing the best way to help you with this. Could you provide a bit more context about what you're looking for?", 0.70

    def show_training_stats(self):
        """Show quantum AI system statistics."""
        try:
            if self._quantum_ai_enabled:
                safety_stats = self._safety_system.get_safety_stats()
                conv_stats = self._conversation_manager.get_conversation_stats()
                msg = (
                    "Quantum AI System Statistics\n\n"
                    "Safety System:\n"
                    f"- Violations blocked: {safety_stats.get('violations_blocked', 0)}\n"
                    f"- Total checks: {safety_stats.get('total_checks', 0)}\n"
                    "- Safety status: Active\n\n"
                    "Conversation Memory:\n"
                    f"- Current conversation: {conv_stats.get('conversation_id', 'N/A')}\n"
                    f"- Turn count: {conv_stats.get('turn_count', 0)}\n"
                    f"- Active topics: {', '.join(conv_stats.get('active_topics', []))}\n"
                )
            else:
                backend = getattr(self, "_local_backend", "hf")
                msg = f"Quantum AI System not available; using local backend: {backend}"
                if backend == "rftmw":
                    state_hash = self._rftmw_provenance.get("state_dict_hash_sha256")
                    model_name = self._rftmw_provenance.get("model_name", self._rftmw_model_id)
                    if state_hash:
                        msg += (
                            "\n\nRFTMW Provenance:\n"
                            f"Model: {model_name}\n"
                            f"State-dict SHA-256: {state_hash}"
                        )
            QMessageBox.information(self, "Quantum AI Statistics", msg)
        except Exception as e:
            QMessageBox.warning(self, "Quantum AI Stats", f"Error retrieving stats: {e}")

    # ---------- cleanup ----------
    def closeEvent(self, ev):
        try:
            if getattr(self, "_log_writer", None):
                self._log_writer.close()
            if getattr(self, "_feedback_writer", None):
                self._feedback_writer.close()
        except Exception:
            pass
        super().closeEvent(ev)

# ---------- Entrypoint ----------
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

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    app.setApplicationName("Chatbox")
    app.setFont(QFont("Segoe UI", 10))
    w = Chatbox()
    print("Chatbox created, showing window...")
    w.show()
    w.raise_()  # Bring to front
    w.activateWindow()  # Make it active
    print("Window should be visible now")

    if args.quit_after is not None and args.quit_after >= 0:
        QTimer.singleShot(int(args.quit_after * 1000), app.quit)

    return int(app.exec_())

if __name__ == "__main__":
    raise SystemExit(main())


