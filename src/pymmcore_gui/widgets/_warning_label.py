"""Warnings shown in the toolbar of a page."""

from __future__ import annotations

from superqt.iconify import QIconifyIcon

from pymmcore_gui._qt.QtCore import QEvent
from pymmcore_gui._qt.QtGui import QPalette
from pymmcore_gui._qt.QtWidgets import QHBoxLayout, QLabel, QWidget
from pymmcore_gui._theme import qcolor, theme


def style_warning(icon: QLabel, text: QLabel) -> None:
    """(Re)apply the amber warning icon and color of the *current* theme.

    To call on every StyleChange: a theme toggle overwrites every widget's
    QPalette (see the app.allWidgets() sweep in set_theme()).
    """
    color = qcolor(theme().status_amber)
    size = text.fontMetrics().height()
    icon.setPixmap(QIconifyIcon("mdi:alert", color=color.name()).pixmap(size, size))
    pal = text.palette()
    pal.setColor(QPalette.ColorRole.WindowText, color)
    text.setPalette(pal)


class UnsavedLabel(QWidget):
    """Warning of unsaved changes, hidden until there are some."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._icon = QLabel()
        self._text = QLabel("Unsaved changes")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self._icon)
        layout.addWidget(self._text)
        style_warning(self._icon, self._text)
        self.hide()

    def set_text(self, text: str) -> None:
        self._text.setText(text)

    def changeEvent(self, a0: QEvent | None) -> None:
        if (
            a0 is not None
            and a0.type() == QEvent.Type.StyleChange
            and hasattr(self, "_text")
        ):
            style_warning(self._icon, self._text)
        super().changeEvent(a0)
