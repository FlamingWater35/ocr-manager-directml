"""Shared type and paint helpers for the Subtitle Agent views."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import QLabel, QWidget

from app.theme import tokens

BODY_SIZE = tokens.FONT_SIZE_BODY
SMALL_SIZE = tokens.FONT_SIZE_SM
HEADLINE_SIZE = tokens.pt(20)


def font(size: float, weight: int = 400, *, family: str | None = None) -> QFont:
    result = QFont(family) if family else QFont()
    result.setPointSizeF(tokens.font_pt(size))
    result.setWeight(QFont.Weight(weight))
    return result


def text_label(text: str = "", *, color: str | None = None, size: float = BODY_SIZE,
               weight: int = 400, wrap: bool = False, center: bool = False,
               parent: QWidget | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setWordWrap(wrap)
    if center:
        label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
    style = [f"font-size: {round(size)}px;", "background: transparent;"]
    if color:
        style.append(f"color: {color};")
    if weight != 400:
        style.append(f"font-weight: {weight};")
    label.setStyleSheet(" ".join(style))
    return label


def muted_label(text: str = "", *, size: float = SMALL_SIZE, wrap: bool = False,
                center: bool = False, parent: QWidget | None = None) -> QLabel:
    return text_label(text, color=tokens.DIM2, size=size, wrap=wrap, center=center, parent=parent)


def elide(text: str, metrics: QFontMetrics, width: int) -> str:
    return metrics.elidedText(text, Qt.TextElideMode.ElideRight, max(0, width))


def badge_colour(tone: str) -> str:
    return {"ok": tokens.OK, "warn": tokens.WARN, "bad": tokens.BAD, "acc": tokens.ACC,
            "blue": tokens.BLUE}.get(tone, tokens.DIM)