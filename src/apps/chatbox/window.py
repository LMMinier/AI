# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
chatbox.window — Chatbox QMainWindow.

Wires together: widgets, styles, session, inference.
All file I/O goes through SessionLogger; all theme code lives in styles.
"""
from __future__ import annotations

import datetime
import os
import sys
import threading
from typing import Any, Dict, List, Optional

from PyQt5.QtCore import Qt, QThread, QTimer, QEvent, pyqtSlot
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QScrollArea, QStackedWidget,
    QStatusBar, QTextEdit, QVBoxLayout, QWidget,
)

from src.apps.chatbox.widgets import Bubble
from src.apps.chatbox.styles import apply_theme
from src.apps.chatbox.session import SessionLogger, safety_status
from src.apps.chatbox.inference import (
    InferenceWorker,
    build_reply,
    pattern_fallback,
    _env_float,
    _env_int,
)

# Optional imports — guarded
try:
    from src.apps.model_router import get_router
    _ROUTER_AVAILABLE = True
except Exception as _router_err:
    _ROUTER_AVAILABLE = False
    print(f"[window] Model router unavailable: {_router_err}")

try:
    from src.apps.transformers_runtime import torch_import_healthcheck
    _TORCH_HEALTHCHECK_AVAILABLE = True
except Exception:
    _TORCH_HEALTHCHECK_AVAILABLE = False

try:
    from quantum_safety_system import QuantumSafetySystem
    from quantum_conversation_manager import QuantumConversationManager
    from quantum_rlhf_system import QuantumRLHFSystem
    QUANTUM_AI_AVAILABLE = True
except ImportError:
    QUANTUM_AI_AVAILABLE = False

from src.apps.ai_model_wrapper import (
    discover_local_models,
    get_configured_model_id,
    inspect_local_model_compatibility,
    local_model_diagnostics,
    set_model_id,
    format_prompt_auto,
)
from src.apps.model_defaults import (
    DEFAULT_CHATBOX_MODEL_ID,
    get_chatbox_model_id,
    get_conversational_train_model_id,
)


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


class Chatbox(QMainWindow):
    def __init__(self):
        super().__init__()
        print("Chatbox constructor started...")
        self.setWindowTitle("Chatbox")
        self.resize(1040, 760)
        self.setMinimumSize(860, 620)
        self._light = False
        self._safe_mode = os.getenv("QUANTONIUM_SAFE_MODE") == "1"
        self._session = SessionLogger()

        print("Basic setup complete, initializing AI system...")
        self._quantum_ai_enabled = False
        if QUANTUM_AI_AVAILABLE:
            try:
                self._safety_system = QuantumSafetySystem()
                self._conversation_manager = QuantumConversationManager()
                self._rlhf_system = QuantumRLHFSystem()
                self._conversation_id = self._conversation_manager.start_conversation()
                self._quantum_ai_enabled = True
                print("AI system initialized (Safety + RLHF + Memory + Domains)")
            except Exception as exc:
                print(f"AI system initialization failed: {exc}")

        self._learning_enabled = self._quantum_ai_enabled
        self._quantum_enabled = self._quantum_ai_enabled

        env_llm = os.getenv("QUANTONIUM_LOCAL_LLM")
        self._local_llm_enabled = env_llm != "0"
        self._local_backend = os.getenv("QUANTONIUM_LOCAL_BACKEND", "hf").strip().lower()
        self._torch_ok = True
        self._local_llm_disabled_reason = ""
        # Healthcheck disabled: torch imports fine on this machine but the DLL
        # init check fails due to Windows libiomp5md timing. Trust the router.

        self._chat_history: List[tuple[str, str]] = []
        self._last_reply_confidence: Optional[float] = None
        self._typing_lbl = None
        self._rftmw_engine = None
        self._rftmw_provenance: Dict[str, Any] = {}
        self._rftmw_model_id = os.getenv(
            "QUANTONIUM_RFTMW_MODEL_ID",
            os.getenv("QUANTONIUM_MODEL_ID", get_chatbox_model_id()),
        )
        self._rftmw_layer_limit = _env_int("QUANTONIUM_RFTMW_LAYER_LIMIT", None)
        self._agent_mode = os.getenv("QUANTONIUM_AGENT_MODE", "1") == "1"
        self._agent_max_steps = _env_int("QUANTONIUM_AGENT_MAX_STEPS", 4) or 4
        self._router_empty_logged = False
        self._router_init_error = ""
        self._startup_self_test: Dict[str, Any] = {}
        self._infer_thread = None
        self._infer_worker = None
        self._inference_active = False
        self._stop_requested = False
        self._close_requested = False
        self._allow_immediate_close = False
        self._infer_cancel_event: Optional[threading.Event] = None
        self._close_force_timer: Optional[QTimer] = None
        self._enhanced_patterns: Dict[str, Any] = {}
        self._conversation_examples: List[Dict[str, Any]] = []
        self._load_patterns()

        print("Initializing router...")
        self._router = None
        if _ROUTER_AVAILABLE:
            try:
                self._router = get_router(use_rft_kv=True, rft_retain=0.60)
                print(f"[chatbox] Router started - {len(self._router.available_models())} models registered")
            except Exception as exc:
                print(f"[chatbox] Router init failed: {exc}")
                self._router_init_error = str(exc)

        print("Trainer initialized, building UI...")
        self._build_ui()

        if self._local_llm_disabled_reason:
            try:
                self.statusBar().showMessage(self._local_llm_disabled_reason, 12000)
            except Exception:
                pass

        print("UI built, applying styles...")
        apply_theme(self, self._light)
        print("Styles applied, refreshing safety badge...")
        self._refresh_safety_badge()
        self._startup_self_test = self._run_startup_self_test()
        print("Chatbox fully initialized")

        self._badge_timer = QTimer(self)
        self._badge_timer.timeout.connect(self._refresh_safety_badge)
        self._badge_timer.start(2000)

        if self._safe_mode:
            self._disable_input_for_safe_mode()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        print("Starting UI construction...")
        central = QWidget()
        central.setObjectName("ChatboxWindow")
        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())
        self.statusBar().setSizeGripEnabled(False)

        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # Side rail
        self.side_rail = QFrame()
        self.side_rail.setObjectName("SideRail")
        self.side_rail.setFixedWidth(88)
        rail = QVBoxLayout(self.side_rail)
        rail.setContentsMargins(14, 16, 14, 16)
        rail.setSpacing(10)
        self.rail_brand = QLabel("AI")
        self.rail_brand.setObjectName("RailBrand")
        self.rail_brand.setAlignment(Qt.AlignCenter)
        rail.addWidget(self.rail_brand, 0, Qt.AlignHCenter)
        self.clear_btn = self._make_rail_button("+", "New chat", self.clear_chat, primary=True)
        self.theme_btn = self._make_rail_button("T", "Toggle theme", self.toggle_theme)
        self.save_btn = self._make_rail_button("S", "Export transcript", self.save_transcript)
        self.train_dialo_btn = self._make_rail_button("D", "Train Dialo from chat logs", self.train_dialo_from_logs)
        rail.addWidget(self.clear_btn, 0, Qt.AlignHCenter)
        rail.addWidget(self.theme_btn, 0, Qt.AlignHCenter)
        rail.addWidget(self.save_btn, 0, Qt.AlignHCenter)
        rail.addWidget(self.train_dialo_btn, 0, Qt.AlignHCenter)
        if self._learning_enabled:
            self.train_btn = self._make_rail_button("R", "Training stats", self.show_training_stats)
            rail.addWidget(self.train_btn, 0, Qt.AlignHCenter)
        rail.addStretch(1)
        self.info_text = QLabel()
        self.info_text.setObjectName("RailFootnote")
        self.info_text.setWordWrap(True)
        self.info_text.setAlignment(Qt.AlignCenter)
        rail.addWidget(self.info_text)
        shell.addWidget(self.side_rail)

        # Main pane
        main = QWidget()
        main.setObjectName("MainPane")
        root = QVBoxLayout(main)
        root.setContentsMargins(24, 16, 24, 16)
        root.setSpacing(16)
        shell.addWidget(main, 1)

        # Header
        header = QFrame()
        header.setObjectName("HeaderBar")
        header_row = QHBoxLayout(header)
        header_row.setContentsMargins(6, 4, 6, 4)
        header_row.setSpacing(16)
        title_block = QVBoxLayout()
        title_block.setContentsMargins(0, 0, 0, 0)
        title_block.setSpacing(4)
        title = QLabel("Chatbox")
        title.setObjectName("Title")
        subtitle = QLabel("Standard local AI")
        subtitle.setObjectName("SubTitle")
        chip_row = QHBoxLayout()
        chip_row.setContentsMargins(0, 0, 0, 0)
        chip_row.setSpacing(8)
        self.mode_chip = QLabel("Standard")
        self.mode_chip.setObjectName("InlineBadge")
        self.backend_chip = QLabel("CodeGen local")
        self.backend_chip.setObjectName("InlineBadge")
        self.activity_chip = QLabel("Ready")
        self.activity_chip.setObjectName("InlineBadge")
        chip_row.addWidget(self.mode_chip)
        chip_row.addWidget(self.backend_chip)
        chip_row.addWidget(self.activity_chip)
        chip_row.addStretch(1)
        title_block.addWidget(title)
        title_block.addWidget(subtitle)
        title_block.addLayout(chip_row)
        header_row.addLayout(title_block, 1)

        right_block = QVBoxLayout()
        right_block.setContentsMargins(0, 0, 0, 0)
        right_block.setSpacing(6)
        right_block.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.session_label = QLabel("Conversation active")
        self.session_label.setObjectName("TinyLabel")
        self.safety_badge = QLabel("...")
        self.safety_badge.setObjectName("Badge")
        top_controls = QHBoxLayout()
        top_controls.setContentsMargins(0, 0, 0, 0)
        top_controls.setSpacing(10)
        model_label = QLabel("Standard AI")
        model_label.setObjectName("TinyLabel")
        top_controls.addWidget(model_label)

        self.model_combo = None
        try:
            candidates = discover_local_models()
            self.model_combo = QComboBox()
            self.model_combo.setMinimumWidth(280)
            self.model_combo.addItem("Auto (task-routed local models)", "auto")
            router_specs = (
                self._router.available_models()
                if _ROUTER_AVAILABLE and self._router is not None
                else []
            )
            if router_specs:
                for spec in router_specs:
                    self.model_combo.addItem(spec["label"], spec["model_id"])
            elif candidates:
                for c in candidates:
                    label = f"{c.model_id.split('/')[-1]} ({c.source})"
                    self.model_combo.addItem(label, c.model_id)
            else:
                self.model_combo.addItem("No local models found", "")

            preferred_model_id = get_chatbox_model_id().strip()
            if preferred_model_id:
                preferred_idx = self.model_combo.findData(preferred_model_id)
                if preferred_idx >= 0:
                    self.model_combo.setCurrentIndex(preferred_idx)

            def _on_model_changed(_idx: int):
                if self.model_combo is None:
                    return
                mid = str(self.model_combo.currentData() or "").strip() or "auto"
                if not mid:
                    return
                set_model_id(mid)
                self._rftmw_model_id = (
                    get_configured_model_id() if mid in {"auto", "auto_best"} else mid
                )
                self._rftmw_engine = None
                self._rftmw_provenance = {}
                self._local_llm_enabled = True
                self._local_backend = "hf"
                self._refresh_safety_badge()
                self._set_activity("Standard updated")
                self.statusBar().showMessage(f"Standard AI: {self.model_combo.currentText()}", 4000)

            self.model_combo.currentIndexChanged.connect(_on_model_changed)
            top_controls.addWidget(self.model_combo, 1)
            _on_model_changed(self.model_combo.currentIndex())
        except Exception as exc:
            print(f"Model combo error: {exc}")
            self.model_combo = None
            fallback = QLabel("Model discovery unavailable")
            fallback.setObjectName("TinyMuted")
            top_controls.addWidget(fallback, 1)

        right_block.addLayout(top_controls)
        right_block.addWidget(self.session_label, 0, Qt.AlignRight)
        right_block.addWidget(self.safety_badge, 0, Qt.AlignRight)
        self.header_microcopy = QLabel("Local routing with transcript logging enabled.")
        self.header_microcopy.setObjectName("TinyMuted")
        self.header_microcopy.setWordWrap(True)
        right_block.addWidget(self.header_microcopy, 0, Qt.AlignRight)
        header_row.addLayout(right_block)
        root.addWidget(header)

        # Content stack (empty state + conversation)
        self.content_stack = QStackedWidget()
        self.content_stack.setObjectName("ContentStack")

        self.empty_state = QFrame()
        self.empty_state.setObjectName("EmptyState")
        empty = QVBoxLayout(self.empty_state)
        empty.setContentsMargins(24, 32, 24, 32)
        empty.setSpacing(14)
        empty.addStretch(1)
        empty_eyebrow = QLabel("STANDARD LOCAL AI")
        empty_eyebrow.setObjectName("Eyebrow")
        empty_eyebrow.setAlignment(Qt.AlignCenter)
        empty_title = QLabel("What's on the agenda today?")
        empty_title.setObjectName("EmptyTitle")
        empty_title.setAlignment(Qt.AlignCenter)
        empty_copy = QLabel(
            "Ask for summaries, code review, debugging, planning, or repo inspection. "
            "The standard route is the selected local chat model."
        )
        empty_copy.setObjectName("EmptyCopy")
        empty_copy.setAlignment(Qt.AlignCenter)
        empty_copy.setWordWrap(True)
        empty_copy.setMaximumWidth(760)
        from PyQt5.QtWidgets import QGridLayout
        empty_actions = QGridLayout()
        empty_actions.setHorizontalSpacing(10)
        empty_actions.setVerticalSpacing(10)
        empty_actions.setContentsMargins(0, 8, 0, 0)
        for idx, (lbl, prompt) in enumerate([
            ("Inspect code", "Inspect this code and tell me what should change:\n"),
            ("Debug issue", "Help me debug this issue and find the real cause:\n"),
            ("Plan work", "Plan this work step by step with clear tradeoffs:\n"),
            ("Summarize", "Summarize this clearly and keep the important details:\n"),
        ]):
            empty_actions.addWidget(self._make_prompt_button(lbl, prompt), idx // 2, idx % 2)
        empty.addWidget(empty_eyebrow, 0, Qt.AlignHCenter)
        empty.addWidget(empty_title, 0, Qt.AlignHCenter)
        empty.addWidget(empty_copy, 0, Qt.AlignHCenter)
        empty.addLayout(empty_actions)
        empty.addStretch(1)
        self.content_stack.addWidget(self.empty_state)

        conversation_page = QWidget()
        conversation_page.setObjectName("ConversationPage")
        conversation = QVBoxLayout(conversation_page)
        conversation.setContentsMargins(0, 0, 0, 0)
        conversation.setSpacing(10)
        self.conversation_meta = QLabel("0 messages")
        self.conversation_meta.setObjectName("TinyMuted")
        self.conversation_hint = QLabel("Standard AI ready. Enter sends. Shift+Enter adds a line.")
        self.conversation_hint.setObjectName("TinyMuted")
        conversation.addWidget(self.conversation_meta)
        conversation.addWidget(self.conversation_hint)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.scroll_wrap = QWidget()
        self.scroll_wrap.setObjectName("ScrollWrap")
        self.scroll_v = QVBoxLayout(self.scroll_wrap)
        self.scroll_v.setContentsMargins(28, 8, 28, 8)
        self.scroll_v.setSpacing(14)
        self.scroll_v.addStretch(1)
        self.scroll.setWidget(self.scroll_wrap)
        conversation.addWidget(self.scroll, 1)
        self.content_stack.addWidget(conversation_page)
        root.addWidget(self.content_stack, 1)

        # Composer
        self.composer_card = QFrame()
        self.composer_card.setObjectName("ComposerCard")
        composer = QVBoxLayout(self.composer_card)
        composer.setContentsMargins(16, 14, 16, 14)
        composer.setSpacing(10)

        composer_head = QHBoxLayout()
        composer_head.setContentsMargins(0, 0, 0, 0)
        composer_head.setSpacing(10)
        self.standard_badge = QLabel("Standard")
        self.standard_badge.setObjectName("ComposerBadge")
        self.composer_status = QLabel("Local routing is ready.")
        self.composer_status.setObjectName("TinyMuted")
        self.composer_status.setWordWrap(True)
        composer_head.addWidget(self.standard_badge)
        composer_head.addWidget(self.composer_status, 1)

        input_row = QHBoxLayout()
        input_row.setContentsMargins(0, 0, 0, 0)
        input_row.setSpacing(12)
        self.attach_btn = QPushButton("+")
        self.attach_btn.setObjectName("ComposerToolButton")
        self.attach_btn.setFixedSize(38, 38)
        self.attach_btn.setToolTip("Attach a text file into the prompt")
        self.attach_btn.clicked.connect(self._attach_context_file)

        self.input = QTextEdit()
        self.input.setMinimumHeight(96)
        self.input.setMaximumHeight(160)
        self.input.setPlaceholderText("Message your standard AI")
        self.input.installEventFilter(self)

        action_col = QVBoxLayout()
        action_col.setContentsMargins(0, 0, 0, 0)
        action_col.setSpacing(8)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("GhostButton")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_inference)
        self.send_btn = QPushButton("Go")
        self.send_btn.setObjectName("SendButton")
        self.send_btn.setFixedSize(48, 48)
        self.send_btn.clicked.connect(self.send_message)
        action_col.addWidget(self.stop_btn, 0, Qt.AlignRight)
        action_col.addStretch(1)
        action_col.addWidget(self.send_btn, 0, Qt.AlignRight)
        input_row.addWidget(self.attach_btn, 0, Qt.AlignBottom)
        input_row.addWidget(self.input, 1)
        input_row.addLayout(action_col)

        composer_footer = QHBoxLayout()
        composer_footer.setContentsMargins(0, 0, 0, 0)
        composer_footer.setSpacing(8)
        self.up_btn = QPushButton("Helpful")
        self.up_btn.setObjectName("ComposerToolButton")
        self.up_btn.clicked.connect(lambda: self._persist_feedback(True))
        self.down_btn = QPushButton("Needs work")
        self.down_btn.setObjectName("ComposerToolButton")
        self.down_btn.clicked.connect(lambda: self._persist_feedback(False))
        footer_hint = QLabel("Enter sends. Shift+Enter adds a line.")
        footer_hint.setObjectName("TinyMuted")
        composer_footer.addWidget(self.up_btn)
        composer_footer.addWidget(self.down_btn)
        composer_footer.addStretch(1)
        composer_footer.addWidget(footer_hint)

        composer.addLayout(composer_head)
        composer.addLayout(input_row)
        composer.addLayout(composer_footer)
        root.addWidget(self.composer_card)

        self._sync_empty_state()
        self._update_conversation_meta()

    # ── Widget helpers ────────────────────────────────────────────────────────

    def _make_prompt_button(self, label: str, prompt: str) -> QPushButton:
        btn = QPushButton(label)
        btn.setObjectName("SuggestionButton")
        btn.clicked.connect(lambda: self._seed_prompt(prompt))
        return btn

    def _make_rail_button(self, label: str, tooltip: str, handler, *, primary: bool = False) -> QPushButton:
        btn = QPushButton(label)
        btn.setObjectName("RailPrimaryButton" if primary else "RailButton")
        btn.setFixedSize(48, 48)
        btn.setToolTip(tooltip)
        btn.clicked.connect(handler)
        return btn

    # ── Actions ───────────────────────────────────────────────────────────────

    def toggle_theme(self):
        self._light = not self._light
        apply_theme(self, self._light)

    def clear_chat(self):
        self._cleanup_typing()
        for i in reversed(range(self.scroll_v.count() - 1)):
            w = self.scroll_v.itemAt(i).widget()
            if isinstance(w, Bubble):
                w.setParent(None)
        if hasattr(self, "input"):
            self.input.clear()
        self._chat_history = []
        self._last_reply_confidence = None
        if self._quantum_ai_enabled and hasattr(self, "_conversation_manager"):
            try:
                self._conversation_id = self._conversation_manager.start_conversation()
            except Exception:
                pass
        self._sync_empty_state()
        self._update_conversation_meta()
        self._set_activity("New chat")
        self._session.log({"type": "system", "event": "clear", "ts": self._ts()})

    def save_transcript(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save transcript",
            self._session.suggest_transcript_path(".txt"),
            "Text Files (*.txt)",
        )
        if not path:
            return
        try:
            from atomic_io import atomic_write_text
            atomic_write_text(path, self._read_current_transcript(), encoding="utf-8")
            QMessageBox.information(self, "Saved", f"Transcript saved to:\n{path}")
        except Exception as exc:
            QMessageBox.warning(self, "Error", str(exc))

    def _attach_context_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Attach context file", PROJECT_ROOT,
            "Text Files (*.txt *.md *.py *.json *.yaml *.yml *.toml *.ini *.cfg *.csv);;All Files (*.*)",
        )
        if not path:
            return
        name = os.path.basename(path)
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                body = fh.read(6000).strip()
            payload = f"[Attached file: {name}]\n```text\n{body}\n```"
        except Exception:
            payload = f"[Attached file: {name}]"
        current = self.input.toPlainText().strip()
        combined = payload if not current else f"{current}\n\n{payload}"
        self.input.setPlainText(combined)
        self.input.setFocus()
        cursor = self.input.textCursor()
        cursor.movePosition(cursor.End)
        self.input.setTextCursor(cursor)
        self.statusBar().showMessage(f"Attached {name}", 2500)
        self._set_activity("Context attached")

    def _seed_prompt(self, prompt: str) -> None:
        self.input.setPlainText(prompt)
        self.input.setFocus()
        cursor = self.input.textCursor()
        cursor.movePosition(cursor.End)
        self.input.setTextCursor(cursor)
        self._set_activity("Draft added")
        self.statusBar().showMessage("Prompt drafted in the composer.", 2500)

    def _persist_feedback(self, thumbs_up: bool) -> None:
        self._session.log_feedback(
            thumbs_up=thumbs_up,
            conversation_id=getattr(self, "_conversation_id", None),
        )
        self.statusBar().showMessage("Feedback saved", 2000)

    def _select_model_in_combo(self, model_id: str) -> bool:
        combo = getattr(self, "model_combo", None)
        if combo is None:
            return False
        idx = combo.findData(model_id)
        if idx < 0:
            return False
        combo.setCurrentIndex(idx)
        return True

    def train_dialo_from_logs(self) -> None:
        try:
            from src.apps.local_agent_tools import train_self

            dialo_model_id = get_conversational_train_model_id()
            self._select_model_in_combo(dialo_model_id)
            ok, msg = train_self(model_id=dialo_model_id)
            if ok:
                self._set_activity("Train Dialo")
                self.statusBar().showMessage("Dialo training started in background.", 6000)
                if getattr(self, "model_combo", None) is not None:
                    msg += "\n\nThe chatbox model selector was pointed at DialoGPT-small."
                QMessageBox.information(self, "Train Dialo", msg)
                return
            QMessageBox.warning(self, "Train Dialo", msg)
        except Exception as exc:
            QMessageBox.warning(self, "Train Dialo", f"Error: {exc}")

    def show_training_stats(self) -> None:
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
                msg = f"Local backend: {backend}"
                if backend == "rftmw":
                    state_hash = self._rftmw_provenance.get("state_dict_hash_sha256")
                    model_name = self._rftmw_provenance.get("model_name", self._rftmw_model_id)
                    if state_hash:
                        msg += f"\n\nRFTMW Provenance:\nModel: {model_name}\nSHA-256: {state_hash}"
            QMessageBox.information(self, "AI Statistics", msg)
        except Exception as exc:
            QMessageBox.warning(self, "AI Stats", f"Error: {exc}")

    # ── Messaging ─────────────────────────────────────────────────────────────

    def eventFilter(self, obj, ev):
        if obj is self.input and ev.type() == QEvent.KeyPress:
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and not (ev.modifiers() & Qt.ShiftModifier):
                self.send_message()
                return True
        return super().eventFilter(obj, ev)

    def send_message(self):
        if self._safe_mode:
            self._disable_input_for_safe_mode()
            return
        text = self.input.toPlainText().strip()
        if not text:
            return
        self.input.clear()
        self.add_bubble(text, me=True)
        self._set_activity("Prompt sent")
        self._session.log({"type": "user", "ts": self._ts(), "text": text})
        self._ai_typing(text)

    def _ai_typing(self, prompt: str):
        active_thread = getattr(self, "_infer_thread", None)
        if active_thread is not None and active_thread.isRunning():
            self.statusBar().showMessage("The current request is still running.", 4000)
            return

        self._typing_lbl = QLabel("Assistant is typing...")
        self._typing_lbl.setObjectName("TypingIndicator")
        self.scroll_v.insertWidget(self.scroll_v.count() - 1, self._typing_lbl)
        self.send_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.input.setEnabled(False)
        self._infer_cancelled = False
        self._stop_requested = False
        self._close_requested = False
        self._allow_immediate_close = False
        self._inference_active = True
        self._infer_cancel_event = threading.Event()
        self._set_activity("Responding")
        self.composer_status.setText("Generating...")

        history_snapshot = list(self._chat_history)
        forced_model_id = self._selected_model_id()

        def _infer():
            return self._non_agentic_reply(
                prompt,
                history=history_snapshot,
                forced_model_id=forced_model_id,
                cancel_event=self._infer_cancel_event,
            )

        self._infer_thread = QThread()
        self._infer_worker = InferenceWorker(_infer, cancel_event=self._infer_cancel_event)
        self._infer_worker.moveToThread(self._infer_thread)
        self._infer_thread.started.connect(self._infer_worker.run)
        self._infer_worker.finished.connect(self._on_reply, type=Qt.QueuedConnection)
        self._infer_worker.error.connect(self._on_reply_error, type=Qt.QueuedConnection)
        self._infer_worker.finished.connect(self._infer_thread.quit)
        self._infer_worker.error.connect(self._infer_thread.quit)
        self._infer_thread.finished.connect(self._on_infer_thread_finished)
        self._infer_thread.finished.connect(self._infer_worker.deleteLater)
        self._infer_thread.finished.connect(self._infer_thread.deleteLater)
        self._infer_thread.start()
        active_target = forced_model_id or "auto"
        self.statusBar().showMessage(f"Generating with {active_target.split('/')[-1]}...", 60_000)

    def _non_agentic_reply(
        self,
        prompt: str,
        *,
        history: Optional[List[tuple[str, str]]] = None,
        forced_model_id: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        return build_reply(
            self,
            prompt,
            history=history,
            forced_model_id=forced_model_id,
            cancel_event=cancel_event,
        )

    def _stop_inference(self):
        self._infer_cancelled = True
        self._stop_requested = True
        cancel_event = getattr(self, "_infer_cancel_event", None)
        if cancel_event is not None:
            cancel_event.set()
        infer_worker = getattr(self, "_infer_worker", None)
        if infer_worker is not None:
            try:
                infer_worker.cancel()
            except Exception:
                pass
        infer_thread = getattr(self, "_infer_thread", None)
        if infer_thread is not None and infer_thread.isRunning():
            infer_thread.requestInterruption()
            self.stop_btn.setEnabled(False)
            self.composer_status.setText("Stopping after current operation completes...")
            self.statusBar().showMessage("Stopping after current operation completes...", 6000)
            return
        self._cleanup_typing()
        self.add_bubble("[Stopped]", me=False)
        self._set_activity("Stopped")
        self.composer_status.setText("Stopped")

    @pyqtSlot(object)
    def _on_reply(self, result: Dict[str, Any]):
        if getattr(self, "_infer_cancelled", False):
            return
        self._cleanup_typing()
        reply = str(result.get("reply", "")).strip()
        conf = float(result.get("confidence", 0.0))
        status_message = str(result.get("status_message", "")).strip()
        status_timeout_ms = int(result.get("status_timeout_ms", 0) or 0)
        route_meta = result.get("route_meta")
        if len(reply) > 5000:
            reply = reply[:5000] + " ..."
        self._last_reply_confidence = conf
        prompt = str(result.get("prompt", "")).strip()
        if prompt:
            self._chat_history.append((prompt, reply))
        self.add_bubble(reply, me=False)
        if status_message:
            self.statusBar().showMessage(status_message, status_timeout_ms or 5000)
        self._set_activity("Reply ready")
        self.composer_status.setText("Ready")
        log_entry: Dict[str, Any] = {"type": "assistant", "ts": self._ts(), "text": reply, "confidence": conf}
        if isinstance(route_meta, dict):
            log_entry["route_meta"] = route_meta
        self._session.log(log_entry)

    @pyqtSlot(str)
    def _on_reply_error(self, msg: str):
        if getattr(self, "_infer_cancelled", False):
            return
        self._cleanup_typing()
        self.statusBar().showMessage(f"Reply error: {msg}", 6000)
        self.add_bubble(f"Error: {msg}", me=False)
        self._set_activity("Reply failed")
        self.composer_status.setText("Error")

    @pyqtSlot()
    def _on_infer_thread_finished(self):
        was_cancelled = bool(getattr(self, "_infer_cancelled", False))
        stop_requested = bool(getattr(self, "_stop_requested", False))
        close_requested = bool(getattr(self, "_close_requested", False))
        force_timer = getattr(self, "_close_force_timer", None)
        if force_timer is not None and force_timer.isActive():
            force_timer.stop()
        self._infer_thread = None
        self._infer_worker = None
        self._infer_cancel_event = None
        self._inference_active = False
        if was_cancelled:
            self._cleanup_typing()
            if stop_requested:
                self.add_bubble("[Stopped]", me=False)
                self._set_activity("Stopped")
                self.composer_status.setText("Stopped")
        self._stop_requested = False
        if close_requested:
            self._close_requested = False
            self._allow_immediate_close = True
            QTimer.singleShot(0, self.close)

    def _cleanup_typing(self):
        if getattr(self, "_typing_lbl", None):
            self._typing_lbl.setParent(None)
            self._typing_lbl = None
        self.send_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.input.setEnabled(True)
        self.statusBar().clearMessage()
        if hasattr(self, "composer_status") and not getattr(self, "_infer_cancelled", False):
            self.composer_status.setText("Ready")

    def _ensure_close_force_timer(self) -> QTimer:
        timer = getattr(self, "_close_force_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._force_close_pending_inference)
            self._close_force_timer = timer
        return timer

    def _force_close_pending_inference(self) -> None:
        infer_thread = getattr(self, "_infer_thread", None)
        if infer_thread is None or not infer_thread.isRunning():
            self._allow_immediate_close = True
            self.close()
            return

        print("[chatbox] Force-closing: inference thread did not stop in time")
        try:
            infer_thread.requestInterruption()
            infer_thread.quit()
            infer_thread.wait(250)
        except Exception:
            pass

        if infer_thread.isRunning():
            try:
                infer_thread.terminate()
                infer_thread.wait(1000)
            except Exception as exc:
                print(f"[chatbox] Force-close terminate failed: {exc}")

        self._allow_immediate_close = True
        self.close()

    def add_bubble(self, text: str, me: bool):
        b = Bubble(text, me=me, light=self._light)
        self.scroll_v.insertWidget(self.scroll_v.count() - 1, b)
        self._sync_empty_state()
        self._update_conversation_meta()
        QTimer.singleShot(
            0, lambda: self.scroll.verticalScrollBar().setValue(
                self.scroll.verticalScrollBar().maximum()
            )
        )

    # ── Safety badge ──────────────────────────────────────────────────────────

    def _disable_input_for_safe_mode(self):
        self.input.setDisabled(True)
        self.send_btn.setDisabled(True)
        self.input.setPlaceholderText(
            "Safety mode is active — model responses disabled until next successful safety check."
        )

    def _refresh_safety_badge(self):
        ok, when = safety_status()
        when = when or "n/a"
        safe_mode = os.getenv("QUANTONIUM_SAFE_MODE") == "1"
        if safe_mode:
            self.safety_badge.setText(f"Safe Mode • {when}")
        else:
            self.safety_badge.setText(f"{'Safety OK' if ok else 'Safety Check'} • {when}")

        local_llm = getattr(self, "_local_llm_enabled", False)
        backend = getattr(self, "_local_backend", "hf")
        if local_llm:
            if backend == "ollama":
                backend_line = f"ollama:{os.getenv('QUANTONIUM_OLLAMA_MODEL', 'llama3.2:3b')}"
            elif backend == "rftmw":
                backend_line = f"rftmw:{self._rftmw_model_id}"
                state_hash = self._rftmw_provenance.get("state_dict_hash_sha256", "")
                if state_hash:
                    backend_line += f" (sha256:{state_hash[:10]}...)"
            else:
                backend_line = f"hf:{os.getenv('QUANTONIUM_MODEL_ID', 'distilgpt2')}"
        else:
            backend_line = "off"

        mode_line = "Safe Mode" if safe_mode else ("Agentic" if self._agent_mode else "Reactive")
        safety_line = f"{'Verified' if ok else 'Needs review'} • {when}"
        if hasattr(self, "mode_chip"):
            self.mode_chip.setText(mode_line)
        if hasattr(self, "backend_chip"):
            self.backend_chip.setText(backend_line)
        if hasattr(self, "header_microcopy"):
            self.header_microcopy.setText(f"Transcript logging enabled • {safety_line}")
        if hasattr(self, "info_text"):
            self.info_text.setText(f"{mode_line}\n{backend_line}")
        if hasattr(self, "standard_badge"):
            self.standard_badge.setText(mode_line)

    # ── State helpers ─────────────────────────────────────────────────────────

    def _set_activity(self, text: str) -> None:
        if hasattr(self, "activity_chip"):
            self.activity_chip.setText(text)

    def _message_count(self) -> int:
        return sum(
            1
            for i in range(self.scroll_v.count() - 1)
            if isinstance(self.scroll_v.itemAt(i).widget(), Bubble)
        )

    def _update_conversation_meta(self) -> None:
        count = self._message_count()
        conf = getattr(self, "_last_reply_confidence", None)
        summary = "No messages yet" if count == 0 else f"{count} messages"
        if conf is not None:
            summary += f" | last confidence {conf:.2f}"
        if hasattr(self, "conversation_meta"):
            self.conversation_meta.setText(summary)
        if hasattr(self, "session_label"):
            self.session_label.setText("Session live" if count else "Conversation active")
        if hasattr(self, "conversation_hint"):
            selected = self._selected_model_id()
            model_str = selected.split("/")[-1] if selected else "CodeGen local standard"
            self.conversation_hint.setText(f"{model_str}. Enter sends. Shift+Enter adds a line.")

    def _sync_empty_state(self) -> None:
        has_messages = self._message_count() > 0
        if hasattr(self, "empty_state"):
            self.empty_state.setVisible(not has_messages)
        stack = getattr(self, "content_stack", None)
        if stack is not None and stack.count() >= 2:
            stack.setCurrentIndex(1 if has_messages else 0)
        if hasattr(self, "up_btn"):
            self.up_btn.setEnabled(has_messages)
        if hasattr(self, "down_btn"):
            self.down_btn.setEnabled(has_messages)

    def _read_current_transcript(self) -> str:
        texts = []
        for i in range(self.scroll_v.count() - 1):
            w = self.scroll_v.itemAt(i).widget()
            if isinstance(w, Bubble):
                who = "You" if w.me else "AI"
                texts.append(f"{who}: {w.text}")
        return "\n".join(texts)

    def _ts(self) -> str:
        return datetime.datetime.now().isoformat(timespec="seconds")

    def _selected_model_id(self) -> Optional[str]:
        combo = getattr(self, "model_combo", None)
        if combo is None:
            return None
        mid = str(combo.currentData() or "").strip()
        if not mid or mid in {"auto", "auto_best"}:
            return None
        return mid

    def _current_hf_model_id(self) -> str:
        return os.getenv("QUANTONIUM_MODEL_ID", "").strip() or "auto"

    def _build_rftmw_prompt(
        self,
        user_prompt: str,
        *,
        history: Optional[List[tuple[str, str]]] = None,
    ) -> str:
        return format_prompt_auto(
            user_prompt,
            history=history if history is not None else self._chat_history,
            system_prompt=(
                "You are a helpful, knowledgeable assistant. "
                "Give thorough, context-aware answers. Be concise but complete."
            ),
            max_turns=6,
        )

    def _load_rftmw_engine(self):
        if self._rftmw_engine is not None:
            return self._rftmw_engine
        from quantonium_os_src.engine.rftmw_inference import CompressedInferenceEngine

        entropy_threshold = _env_float("QUANTONIUM_RFTMW_ENTROPY_THRESHOLD", 0.40)
        keep_ratio = _env_float("QUANTONIUM_RFTMW_KEEP_RATIO", 0.30)
        max_rft_elems = _env_int("QUANTONIUM_RFTMW_MAX_RFT_ELEMS", 2_000_000)
        compat = self._preflight_local_backend(model_id=self._rftmw_model_id, local_only=True)
        if compat is not None:
            raise RuntimeError(compat.reason)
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
        return self._rftmw_engine

    def _preflight_local_backend(self, *, model_id: str, local_only: bool = True):
        status = inspect_local_model_compatibility(model_id, local_only=local_only)
        return None if status.supported else status

    def _unsupported_local_model_reply(self, model_id: str, reason: str) -> tuple[str, float]:
        clean_model = model_id.strip() or "selected local model"
        clean_reason = reason.strip() or "This local model cannot start in the current runtime."
        return (
            f"Local model '{clean_model}' cannot start in the OS chatbox. {clean_reason}",
            0.99,
        )

    def _load_patterns(self) -> None:
        try:
            enhanced_file = os.path.join(
                PROJECT_ROOT, "weights", "organized", "enhanced_conversational_patterns.json"
            )
            if os.path.exists(enhanced_file):
                import json
                with open(enhanced_file, "r") as fh:
                    data = json.load(fh)
                eci = data.get("enhanced_conversational_intelligence", {})
                self._enhanced_patterns = eci.get("advanced_patterns", {})
                self._conversation_examples = data.get("conversation_examples", [])
        except Exception:
            pass

    # ── Router diagnostics ────────────────────────────────────────────────────

    def _emit_router_diagnostics(self, reason: str) -> Dict[str, Any]:
        diag = local_model_diagnostics()
        print(f"[chatbox] ROUTER DIAGNOSTIC reason={reason}")
        for key in ("repo_root", "model_search_dirs", "hf_cache_path", "discovered_model_count", "discovered_model_ids"):
            print(f"[chatbox] {key}={diag.get(key, '')}")
        if self._router_init_error:
            print(f"[chatbox] router_init_error={self._router_init_error}")
        return diag

    def _router_has_routeable_models(self) -> bool:
        router = getattr(self, "_router", None)
        if router is None:
            return False
        try:
            specs = router.available_models()
        except Exception:
            return False
        return any(
            str(spec.get("model_id", "")).strip()
            for spec in specs
            if not str(spec.get("error", "")).strip()
        )

    def _run_startup_self_test(self) -> Dict[str, Any]:
        diag = local_model_diagnostics()
        router = getattr(self, "_router", None)
        try:
            router_models = router.available_models() if router is not None else []
        except Exception as exc:
            router_models = []
            self._router_init_error = self._router_init_error or str(exc)
        routeable = self._router_has_routeable_models()
        primary_model = self._selected_model_id() or "auto"
        rft_kv_on = bool(getattr(router, "_use_rft_kv", False)) if router is not None else False
        router_ready = bool(
            diag.get("repo_root")
            and diag.get("discovered_model_count", 0) > 0
            and router is not None
            and routeable
        )
        summary = {
            "repo_root": diag.get("repo_root", ""),
            "discovered_model_count": diag.get("discovered_model_count", 0),
            "router_model_count": len(router_models),
            "router_created": router is not None,
            "routeable_models": routeable,
            "router_ready": router_ready,
            "primary_model": primary_model,
            "agent_mode": bool(self._agent_mode),
            "rft_kv": rft_kv_on,
        }
        summary_line = (
            f"Router: {'ready' if router_ready else 'not ready'} ({len(router_models)} models) | "
            f"Primary model: {primary_model} | "
            f"Agent mode: {'on' if self._agent_mode else 'off'} | "
            f"RFT KV: {'on' if rft_kv_on else 'off'}"
        )
        print(f"[chatbox] Startup self-test — {summary_line}")
        if len(router_models) == 0 or not routeable:
            reason = "startup_empty_router" if not router_models else "startup_no_routeable_models"
            self._emit_router_diagnostics(reason)
        try:
            self.statusBar().showMessage(summary_line, 10000)
        except Exception:
            pass
        if hasattr(self, "header_microcopy"):
            self.header_microcopy.setText(
                f"Router {'ready' if router_ready else 'not ready'} - "
                f"{len(router_models)} models - Agent {'on' if self._agent_mode else 'off'} - "
                f"RFT KV {'on' if rft_kv_on else 'off'}"
            )
        return summary

    # ── Window lifecycle ──────────────────────────────────────────────────────

    def closeEvent(self, ev):
        try:
            if getattr(self, "_badge_timer", None):
                self._badge_timer.stop()
            if getattr(self, "_allow_immediate_close", False):
                self._session.close()
                super().closeEvent(ev)
                return
            infer_thread = getattr(self, "_infer_thread", None)
            if infer_thread is not None and infer_thread.isRunning():
                self._infer_cancelled = True
                self._close_requested = True
                self._stop_requested = True
                cancel_event = getattr(self, "_infer_cancel_event", None)
                if cancel_event is not None:
                    cancel_event.set()
                infer_worker = getattr(self, "_infer_worker", None)
                if infer_worker is not None:
                    try:
                        infer_worker.cancel()
                    except Exception:
                        pass
                infer_thread.requestInterruption()
                self.stop_btn.setEnabled(False)
                self.composer_status.setText("Closing after current operation completes...")
                self.statusBar().showMessage(
                    "Waiting for the current request to finish before closing...", 6000
                )
                self._ensure_close_force_timer().start(2500)
                print("[chatbox] Close deferred: inference thread still running")
                ev.ignore()
                return
            self._session.close()
        except Exception:
            pass
        super().closeEvent(ev)
