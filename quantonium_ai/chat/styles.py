# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
chatbox.styles — QSS theme sheets for the Chatbox UI.

Public API
----------
  apply_theme(window, light: bool) -> None
      Apply the light or dark QSS sheet to a QMainWindow and re-theme
      any Bubble widgets already in the scroll layout.
"""
from __future__ import annotations

from quantonium_ai.chat.widgets import Bubble


_LIGHT_QSS = """
QWidget#ChatboxWindow { background:#f5f5f2; }
QWidget { color:#171717; font-family:'Segoe UI Variable Text','Segoe UI'; }
QWidget#MainPane { background:transparent; }
QFrame#SideRail { background:#ebebe8; border-right:1px solid #dbdbd7; }
QLabel#RailBrand {
    min-width:48px; min-height:48px; max-width:48px; max-height:48px;
    background:#ffffff; color:#171717; border:1px solid #d8d8d2;
    border-radius:16px; font-size:15px; font-weight:700;
}
QFrame#HeaderBar { background:transparent; border:none; }
QFrame#EmptyState { background:transparent; border:none; }
QFrame#ComposerCard {
    background:#ffffff; border:1px solid #ddddda; border-radius:28px;
}
QLabel#Title { font-size:28px; font-weight:650; color:#171717; }
QLabel#SubTitle { font-size:12px; color:#6a6a64; }
QLabel#Eyebrow, QLabel#TinyLabel {
    font-size:11px; font-weight:700; letter-spacing:1.1px; color:#666660;
}
QLabel#TinyMuted, QLabel#Hint, QLabel#RailFootnote { font-size:12px; color:#6e6e68; }
QLabel#Badge {
    background:#ffffff; color:#2d2d28; border:1px solid #ddddda;
    border-radius:12px; padding:6px 10px; font-size:12px; font-weight:600;
}
QLabel#InlineBadge, QLabel#ComposerBadge {
    background:#ffffff; color:#2d2d28; border:1px solid #ddddda;
    border-radius:14px; padding:6px 10px; font-size:12px; font-weight:600;
}
QLabel#EmptyTitle { font-size:40px; font-weight:500; color:#1d1d1b; }
QLabel#EmptyCopy { font-size:14px; color:#6a6a64; max-width:760px; }
QLabel#TypingIndicator {
    background:#ffffff; color:#4b4b46; border:1px solid #ddddda;
    border-radius:16px; padding:8px 12px;
}
QPushButton { border:none; }
QPushButton#RailPrimaryButton {
    background:#171717; color:#ffffff; border-radius:16px;
    font-size:20px; font-weight:600;
}
QPushButton#RailButton {
    background:#ffffff; color:#2c2c27; border:1px solid #d8d8d2;
    border-radius:16px; font-size:12px; font-weight:700;
}
QPushButton#RailPrimaryButton:hover { background:#2a2a2a; }
QPushButton#RailButton:hover { background:#f5f5f1; }
QPushButton#SendButton {
    background:#171717; color:#ffffff; border-radius:24px;
    font-size:13px; font-weight:600;
}
QPushButton#SendButton:hover { background:#2a2a2a; }
QPushButton#GhostButton, QPushButton#ComposerToolButton, QPushButton#SuggestionButton {
    background:#ffffff; color:#30302c; border:1px solid #ddddda;
    border-radius:18px; padding:10px 14px; font-size:12px; font-weight:600;
}
QPushButton#GhostButton:hover, QPushButton#ComposerToolButton:hover,
QPushButton#SuggestionButton:hover { background:#f5f5f1; }
QPushButton:disabled { background:#f1f1ee; color:#a0a09a; border-color:#e4e4df; }
QComboBox {
    background:#ffffff; border:1px solid #ddddda; border-radius:16px;
    padding:10px 12px; min-height:22px;
}
QComboBox::drop-down { border:none; width:24px; }
QComboBox::down-arrow { image:none; }
QTextEdit {
    background:transparent; border:none; padding:8px 2px 6px 2px;
    font-size:14px; color:#171717; selection-background-color:#d8e8ff;
}
QScrollArea, QWidget#ScrollWrap, QWidget#ConversationPage,
QStackedWidget#ContentStack { background:transparent; border:none; }
QScrollBar:vertical { background:transparent; width:10px; margin:6px 0; }
QScrollBar::handle:vertical {
    background:#cfd6df; min-height:36px; border-radius:5px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0px; }
QStatusBar {
    background:transparent; color:#7a7a74;
    border-top:1px solid rgba(219,219,215,0.7);
}
QStatusBar::item { border:none; }
"""

_DARK_QSS = """
QWidget#ChatboxWindow { background:#212121; }
QWidget { color:#ececec; font-family:'Segoe UI Variable Text','Segoe UI'; }
QWidget#MainPane { background:transparent; }
QFrame#SideRail { background:#171717; border-right:1px solid #2b2b2b; }
QLabel#RailBrand {
    min-width:48px; min-height:48px; max-width:48px; max-height:48px;
    background:#2b2b2b; color:#f2f2f2; border:1px solid #363636;
    border-radius:16px; font-size:15px; font-weight:700;
}
QFrame#HeaderBar { background:transparent; border:none; }
QFrame#EmptyState { background:transparent; border:none; }
QFrame#ComposerCard {
    background:#2f2f2f; border:1px solid #434343; border-radius:28px;
}
QLabel#Title { font-size:28px; font-weight:650; color:#f2f2f2; }
QLabel#SubTitle { font-size:12px; color:#9d9d99; }
QLabel#Eyebrow, QLabel#TinyLabel {
    font-size:11px; font-weight:700; letter-spacing:1.1px; color:#a2a29d;
}
QLabel#TinyMuted, QLabel#Hint, QLabel#RailFootnote { font-size:12px; color:#9d9d99; }
QLabel#Badge {
    background:#2b2b2b; color:#f3f3f1; border:1px solid #3a3a3a;
    border-radius:12px; padding:6px 10px; font-size:12px; font-weight:600;
}
QLabel#InlineBadge, QLabel#ComposerBadge {
    background:#2b2b2b; color:#f3f3f1; border:1px solid #3a3a3a;
    border-radius:14px; padding:6px 10px; font-size:12px; font-weight:600;
}
QLabel#EmptyTitle { font-size:40px; font-weight:500; color:#f0f0ee; }
QLabel#EmptyCopy { font-size:14px; color:#9d9d99; max-width:760px; }
QLabel#TypingIndicator {
    background:#2b2b2b; color:#c8c8c4; border:1px solid #3a3a3a;
    border-radius:16px; padding:8px 12px;
}
QPushButton { border:none; }
QPushButton#RailPrimaryButton {
    background:#f2f2f2; color:#171717; border-radius:16px;
    font-size:20px; font-weight:600;
}
QPushButton#RailButton {
    background:#2b2b2b; color:#d8d8d4; border:1px solid #363636;
    border-radius:16px; font-size:12px; font-weight:700;
}
QPushButton#RailPrimaryButton:hover { background:#ffffff; }
QPushButton#RailButton:hover { background:#363636; }
QPushButton#SendButton {
    background:#f2f2f2; color:#171717; border-radius:24px;
    font-size:13px; font-weight:600;
}
QPushButton#SendButton:hover { background:#ffffff; }
QPushButton#GhostButton, QPushButton#ComposerToolButton, QPushButton#SuggestionButton {
    background:#2b2b2b; color:#d8d8d4; border:1px solid #3a3a3a;
    border-radius:18px; padding:10px 14px; font-size:12px; font-weight:600;
}
QPushButton#GhostButton:hover, QPushButton#ComposerToolButton:hover,
QPushButton#SuggestionButton:hover { background:#363636; }
QPushButton:disabled { background:#2a2a2a; color:#5a5a58; border-color:#333333; }
QComboBox {
    background:#2b2b2b; border:1px solid #3a3a3a; border-radius:16px;
    padding:10px 12px; min-height:22px; color:#ececec;
}
QComboBox::drop-down { border:none; width:24px; }
QComboBox::down-arrow { image:none; }
QTextEdit {
    background:transparent; border:none; padding:8px 2px 6px 2px;
    font-size:14px; color:#f5f5f5; selection-background-color:#3a4f68;
}
QScrollArea, QWidget#ScrollWrap, QWidget#ConversationPage,
QStackedWidget#ContentStack { background:transparent; border:none; }
QScrollBar:vertical { background:transparent; width:10px; margin:6px 0; }
QScrollBar::handle:vertical {
    background:#4a4a4a; min-height:36px; border-radius:5px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0px; }
QStatusBar {
    background:transparent; color:#8e8e89;
    border-top:1px solid rgba(58,58,58,0.7);
}
QStatusBar::item { border:none; }
"""


def apply_theme(window, light: bool) -> None:
    """Apply QSS theme to the window and re-theme all existing bubbles."""
    window.setStyleSheet(_LIGHT_QSS if light else _DARK_QSS)
    scroll_v = getattr(window, "scroll_v", None)
    if scroll_v is not None:
        for i in range(scroll_v.count() - 1):
            item = scroll_v.itemAt(i)
            if item is not None:
                w = item.widget()
                if isinstance(w, Bubble):
                    w.set_theme(light)
    window.repaint()
