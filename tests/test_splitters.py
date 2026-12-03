from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest

from pymmcore_gui._qt.QtAds import CDockManager, CDockWidget, DockWidgetArea
from pymmcore_gui._qt.QtCore import QEvent, QPointF, Qt
from pymmcore_gui._qt.QtGui import QColor, QHoverEvent, QPainter, QPalette, QPixmap
from pymmcore_gui._qt.QtWidgets import (
    QApplication,
    QFrame,
    QSplitter,
    QSplitterHandle,
    QWidget,
)
from pymmcore_gui._theme import (
    DARK_THEME,
    LIGHT_THEME,
    Theme,
    qcolor,
    set_theme,
    theme,
)
from pymmcore_gui._theme._style import SPLITTER_HOVER_ALPHA
from pymmcore_gui.widgets._acquire import AcquirePage
from pymmcore_gui.widgets._stage_control import StagesPanel

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus
    from pytestqt.qtbot import QtBot


def _color(widget: QWidget, x: float, y: float) -> QColor:
    """Color painted at the given fractions of the widget's size."""
    image = widget.grab().toImage()
    return image.pixelColor(int(image.width() * x), int(image.height() * y))


def _hover(widget: QWidget, entered: bool) -> None:
    widget.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, entered)
    kind = QEvent.Type.HoverEnter if entered else QEvent.Type.HoverLeave
    pos = QPointF(1, 1)
    QApplication.sendEvent(widget, QHoverEvent(kind, pos, pos, QPointF(-1, -1)))


def _tint(background: QColor) -> QColor:
    """The theme's accent painted at the hover opacity over *background*."""
    pixmap = QPixmap(1, 1)
    pixmap.fill(background)
    accent = qcolor(theme().accent)
    accent.setAlpha(SPLITTER_HOVER_ALPHA)
    painter = QPainter(pixmap)
    painter.fillRect(pixmap.rect(), accent)
    painter.end()
    return pixmap.toImage().pixelColor(0, 0)


def _assert_color(actual: QColor, expected: QColor) -> None:
    assert abs(actual.red() - expected.red()) <= 2
    assert abs(actual.green() - expected.green()) <= 2
    assert abs(actual.blue() - expected.blue()) <= 2


def _background(handle: QSplitterHandle) -> QColor:
    return handle.palette().color(QPalette.ColorRole.Window)


def _assert_bar(handle: QSplitterHandle) -> None:
    tint = _tint(_background(handle))
    for x, y in ((0.5, 0.5), (0.25, 0.5), (0.5, 0.25)):
        _assert_color(_color(handle, x, y), tint)


def _assert_grip(handle: QSplitterHandle) -> None:
    horizontal = handle.orientation() == Qt.Orientation.Horizontal
    background = _background(handle)
    away = _color(handle, *((0.5, 0.25) if horizontal else (0.25, 0.5)))
    _assert_color(away, background)
    assert _color(handle, 0.5, 0.5).name() != background.name()


def _assert_hover(handle: QSplitterHandle) -> None:
    _assert_grip(handle)
    _hover(handle, True)
    _assert_bar(handle)
    _hover(handle, False)
    _assert_grip(handle)


def _assert_handles(manager: CDockManager, count: int) -> None:
    handles = [h for h in manager.findChildren(QSplitterHandle) if h.isVisible()]
    assert len(handles) == count
    for handle in handles:
        _assert_hover(handle)


@pytest.mark.parametrize("appearance", [DARK_THEME, LIGHT_THEME], ids=["dark", "light"])
@pytest.mark.parametrize("orientation", Qt.Orientation)
def test_splitter_handle(
    qtbot: QtBot, appearance: Theme, orientation: Qt.Orientation
) -> None:
    """A grip at rest, a translucent bar while hovered or dragged."""
    set_theme(appearance)
    splitter = QSplitter(orientation)
    qtbot.addWidget(splitter)
    splitter.addWidget(QWidget())
    splitter.addWidget(QWidget())
    splitter.resize(200, 200)
    splitter.show()
    qtbot.waitExposed(splitter)
    handle = cast("QSplitterHandle", splitter.handle(1))

    _assert_hover(handle)
    qtbot.mousePress(handle, Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    _assert_bar(handle)
    qtbot.mouseRelease(handle, Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    _assert_grip(handle)


def test_acquire_dock_handles(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """Nested viewer splits are styled too, and follow a theme toggle."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1200, 800)
    manager = page._viewer_dock_manager
    # two docks side by side above a third one
    for area in (
        DockWidgetArea.LeftDockWidgetArea,
        DockWidgetArea.RightDockWidgetArea,
        DockWidgetArea.BottomDockWidgetArea,
    ):
        dock = CDockWidget(manager, area.name, manager)
        dock.setWidget(QWidget())
        manager.addDockWidget(area, dock)
    page.show()
    qtbot.waitExposed(page)

    # two between the viewers, one next to the presets column
    _assert_handles(page._dock_manager, 3)
    set_theme(LIGHT_THEME)
    _assert_handles(page._dock_manager, 3)


def test_stages_dock_handles(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """A split made before the panel is first shown is styled too."""
    panel = StagesPanel(mmcore=mmcore)
    qtbot.addWidget(panel)
    panel.resize(800, 600)
    for device in panel._available_devices()[:2]:
        panel._add_stage(device)
    manager = panel._dock_manager
    dock = CDockWidget(manager, "bottom", manager)
    dock.setWidget(QWidget())
    manager.addDockWidget(DockWidgetArea.BottomDockWidgetArea, dock)
    panel.show()
    qtbot.waitExposed(panel)

    _assert_handles(manager, 2)


def test_auto_hide_resize_handle(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1200, 800)
    page.show()
    qtbot.waitExposed(page)
    page._mda_dock.toggleView(True)
    page._mda_dock.setAutoHide(True)
    container = page._mda_dock.autoHideDockContainer()
    assert container is not None
    container.collapseView(False)
    handle = next(
        frame
        for frame in container.findChildren(QFrame)
        if frame.inherits("ads::CResizeHandle")
    )
    rest = _color(handle, 0.5, 0.5)

    _hover(handle, True)
    _assert_color(_color(handle, 0.5, 0.5), _tint(rest))
    _hover(handle, False)
    assert _color(handle, 0.5, 0.5) == rest
