# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""
chatbox.widgets — Reusable Qt widgets for the Chatbox UI.

  Card    — titled container frame
  Bubble  — user / assistant message bubble
"""
from __future__ import annotations

import datetime

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class Card(QFrame):
    """Titled container card matching the system-monitor aesthetic."""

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


class Bubble(QWidget):
    """Single message bubble — user (me=True) or assistant (me=False)."""

    def __init__(self, text: str, me: bool, light: bool):
        super().__init__()
        self.text = text
        self.me = me
        self.light = light
        self._timestamp = datetime.datetime.now().strftime("%H:%M")
        self.setSizePolicy(self.sizePolicy().Expanding, self.sizePolicy().Minimum)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.card = QFrame()
        self.card.setObjectName("BubbleCard")
        self.card.setMaximumWidth(760)

        inner = QVBoxLayout(self.card)
        inner.setContentsMargins(16, 14, 16, 14)
        inner.setSpacing(6)

        meta = QHBoxLayout()
        meta.setContentsMargins(0, 0, 0, 0)
        meta.setSpacing(8)

        self.role_label = QLabel("You" if me else "Assistant")
        self.role_label.setObjectName("BubbleRole")
        self.time_label = QLabel(self._timestamp)
        self.time_label.setObjectName("BubbleTime")
        meta.addWidget(self.role_label)
        meta.addStretch(1)
        meta.addWidget(self.time_label)

        self.body_label = QLabel(text)
        self.body_label.setObjectName("BubbleText")
        self.body_label.setWordWrap(True)
        self.body_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        inner.addLayout(meta)
        inner.addWidget(self.body_label)

        if me:
            outer.addStretch(1)
            outer.addWidget(self.card, 0, Qt.AlignRight)
        else:
            outer.addWidget(self.card, 0, Qt.AlignLeft)
            outer.addStretch(1)

        self.set_theme(light)

    def set_theme(self, light: bool) -> None:
        self.light = light
        if self.me:
            if light:
                card_style = "QFrame#BubbleCard { background:#ece7de; border:1px solid #ddd7cd; border-radius:20px; }"
                role_color, text_color, time_color = "#776e62", "#171717", "#8b8174"
            else:
                card_style = "QFrame#BubbleCard { background:#303030; border:1px solid #3f3f3f; border-radius:20px; }"
                role_color, text_color, time_color = "#c8c8c5", "#f5f5f5", "#9a9a96"
        else:
            if light:
                card_style = "QFrame#BubbleCard { background:#ffffff; border:1px solid #ddddda; border-radius:20px; }"
                role_color, text_color, time_color = "#686861", "#171717", "#888881"
            else:
                card_style = "QFrame#BubbleCard { background:#262626; border:1px solid #343434; border-radius:20px; }"
                role_color, text_color, time_color = "#b1b1ac", "#efefef", "#888883"

        self.card.setStyleSheet(card_style)
        self.role_label.setStyleSheet(
            f"font-size:10px; font-weight:600; letter-spacing:0.5px; color:{role_color};"
        )
        self.time_label.setStyleSheet(f"font-size:10px; color:{time_color};")
        self.body_label.setStyleSheet(f"font-size:14px; line-height:1.45; color:{text_color};")
