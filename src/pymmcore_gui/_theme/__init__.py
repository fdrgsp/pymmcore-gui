from __future__ import annotations

import re
from contextlib import suppress
from typing import TYPE_CHECKING

from pymmcore_gui._array_viewer import ensure_visible_icon
from pymmcore_gui._qt.QtCore import QCoreApplication, QEvent, QSize
from pymmcore_gui._qt.QtGui import QFont, QGuiApplication
from pymmcore_gui._qt.QtWidgets import (
    QAbstractButton,
    QAbstractScrollArea,
    QApplication,
    QStyle,
    QToolBar,
)
from pymmcore_gui._theme._buttons import install_primary_buttons, keep_subtle_buttons
from pymmcore_gui._theme._dark import DARK_THEME
from pymmcore_gui._theme._fonts import (
    UI_FONT_SIZE_PT,
    UI_FONT_WEIGHT,
    ui_font,
)
from pymmcore_gui._theme._icons import install_icon_contrast
from pymmcore_gui._theme._light import LIGHT_THEME
from pymmcore_gui._theme._pixel_sizes import rescale_pixel_sizes
from pymmcore_gui._theme._qt import color_to_qcolor, to_qpalette
from pymmcore_gui._theme._scaled_view import ScaledThemeView
from pymmcore_gui._theme._style import SPLITTER_HOVER_ALPHA, MicroscopeStyle
from pymmcore_gui._theme._tooltips import install_tooltips
from pymmcore_gui._theme._types import (
    Color,
    Theme,
)

if TYPE_CHECKING:
    from pymmcore_gui._qt.QtGui import QColor

__all__ = [
    "DARK_THEME",
    "LIGHT_THEME",
    "UI_FONT_SIZE_PT",
    "UI_FONT_WEIGHT",
    "ZOOM_STEPS",
    "Color",
    "MicroscopeStyle",
    "ScaledThemeView",
    "Theme",
    "dock_chrome_stylesheet",
    "keep_subtle_buttons",
    "qcolor",
    "raw_theme",
    "reset_zoom",
    "set_style",
    "set_theme",
    "set_zoom",
    "set_zoom_step",
    "theme",
    "ui_font",
    "zoom_factor",
    "zoom_in",
    "zoom_out",
]

# ═══════════════════════════════════════════════════════════════════
# State
# ═══════════════════════════════════════════════════════════════════

_current_theme: Theme = DARK_THEME
_current_style: MicroscopeStyle | None = None
_view: ScaledThemeView | None = None
ZOOM_STEPS = (0.5, 0.67, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
_DEFAULT_ZOOM = 1.25
_zoom_index: int = ZOOM_STEPS.index(_DEFAULT_ZOOM)

# ═══════════════════════════════════════════════════════════════════
# Theme accessors
# ═══════════════════════════════════════════════════════════════════


def theme() -> ScaledThemeView:
    """Return a live zoom-scaled view of the active theme."""
    if _view is None:
        raise RuntimeError("call set_style() during app init")
    return _view


def raw_theme() -> Theme:
    """Return the underlying unscaled Theme dataclass."""
    return _current_theme


def set_theme(t: Theme) -> None:
    """Set the active theme and push its QPalette to the application."""
    global _current_theme, _view

    app = QApplication.instance()
    if isinstance(app, QApplication) and not isinstance(app.style(), MicroscopeStyle):
        style = MicroscopeStyle()
        app.setStyle(style)
        set_style(style)

    _current_theme = t
    if _current_style is not None:
        _view = ScaledThemeView(t, _current_style)
    pal = to_qpalette(t.palette)
    if isinstance(app, QGuiApplication):
        app.setPalette(pal)

    if isinstance(app, QApplication) and _current_style is not None:
        # QApplication.setPalette() above updates the application-wide
        # palette immediately, but an already-constructed widget's own
        # .palette() only catches up once Qt actually re-polishes it --
        # and empirically, neither setPalette() nor set_zoom()'s
        # StyleChange dispatch reliably triggers that for QAbstractItemView
        # subclasses (tables/trees/lists -- e.g. ConfigGroupsEditor's tree
        # and preset table, or a useq_widgets data table's viewport keep
        # showing the *previous* theme's colors indefinitely otherwise).
        # Force it directly on every widget rather than depending on Qt's
        # own (here, unreliable) propagation.
        for w in app.allWidgets():
            w.setPalette(pal)
            if isinstance(w, QAbstractScrollArea) and (vp := w.viewport()) is not None:
                vp.setPalette(pal)
            if isinstance(w, QAbstractButton):
                # Re-evaluate icon contrast against the new palette.
                # ensure_visible_icon always re-derives from the button's
                # stashed *original* icon, so this is safe to call
                # repeatedly across any number of toggles -- without it, a
                # dark-theme recolor would stay baked in (and turn
                # invisible) after switching to light mode.
                ensure_visible_icon(w)

        # Restore widget-specific colors and metrics after the palette sweep.
        set_zoom(_current_style.zoom_factor)


def set_style(style: MicroscopeStyle) -> None:
    """Register the app style and apply the default zoom."""
    global _current_style, _view
    _current_style = style
    _view = ScaledThemeView(_current_theme, style)
    install_icon_contrast()
    install_tooltips()
    install_primary_buttons()
    set_zoom(_DEFAULT_ZOOM)


# ═══════════════════════════════════════════════════════════════════
# Zoom
# ═══════════════════════════════════════════════════════════════════


def set_zoom(factor: float) -> None:
    """Set zoom factor and refresh the entire UI."""
    if _current_style is None:
        raise RuntimeError("call set_style() during app init")

    # Hard-coded pixel sizes (fixed/min/max sizes, button icon sizes) --
    # before the style learns the new zoom: default icon sizes come from it
    # and must be read at the zoom they belong to.
    rescale_pixel_sizes(_current_style.zoom_factor, factor)

    # no view rebuild needed; ScaledThemeView reads zoom live.
    _current_style.zoom_factor = factor

    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return

    # scale app font
    font = QFont(app.font())
    font.setPointSizeF(UI_FONT_SIZE_PT * factor)
    font.setWeight(UI_FONT_WEIGHT)
    app.setFont(font)

    # Set global toolbar defaults before StyleChange handlers apply their
    # widget-specific sizes. Mixing these passes makes the result depend on
    # allWidgets() order: a toolbar visited after its parent loses the override.
    icon_sz = _current_style.pixelMetric(QStyle.PixelMetric.PM_ToolBarIconSize)
    widgets = app.allWidgets()
    for w in widgets:
        if isinstance(w, QToolBar):
            w.setIconSize(QSize(icon_sz, icon_sz))

    # Force a complete relayout and let widgets restore their themed metrics.
    for w in widgets:
        if layout := w.layout():
            layout.invalidate()
        QCoreApplication.sendEvent(w, QEvent(QEvent.Type.StyleChange))
        w.updateGeometry()
    for win in app.topLevelWidgets():
        # laying one out can delete another, e.g. a menu whose parent goes with it
        with suppress(RuntimeError):
            if layout := win.layout():
                layout.activate()

    # zoom is persisted by MicroManagerGUI._save_state(), not here -- this is
    # called on every set_theme()/set_style(), which is the wrong hook.


def zoom_factor() -> float:
    """Return the currently active zoom step."""
    return ZOOM_STEPS[_zoom_index]


def set_zoom_step(factor: float) -> None:
    """Snap to the nearest entry in ``ZOOM_STEPS`` and apply it.

    Unlike :func:`set_zoom`, this also moves the module's step index, so a
    later :func:`zoom_in`/:func:`zoom_out` continues from this level instead
    of from the default.
    """
    global _zoom_index
    _zoom_index = min(range(len(ZOOM_STEPS)), key=lambda i: abs(ZOOM_STEPS[i] - factor))
    set_zoom(ZOOM_STEPS[_zoom_index])


def zoom_in() -> None:
    """Step zoom up to the next level."""
    global _zoom_index
    if _zoom_index < len(ZOOM_STEPS) - 1:
        _zoom_index += 1
        set_zoom(ZOOM_STEPS[_zoom_index])


def zoom_out() -> None:
    """Step zoom down to the previous level."""
    global _zoom_index
    if _zoom_index > 0:
        _zoom_index -= 1
        set_zoom(ZOOM_STEPS[_zoom_index])


def reset_zoom() -> None:
    """Reset zoom to the default level."""
    global _zoom_index
    _zoom_index = ZOOM_STEPS.index(_DEFAULT_ZOOM)
    set_zoom(_DEFAULT_ZOOM)


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════


def qcolor(c: Color) -> QColor:
    """Convenience: convert a theme Color to QColor."""
    return color_to_qcolor(c)


def dock_chrome_stylesheet(base: str) -> str:
    """Adapt *base*, a QtAds ``CDockManager``'s built-in stylesheet, to this theme.

    ADS ships its own built-in sheet written almost entirely against
    ``palette(...)`` roles, which tracks this app's light/dark themes for
    free. One exception is inactive dock-tab labels: ``palette(dark)``, a
    *shadow* role, renders near-black on a near-black dark-theme tab and is
    effectively invisible -- this re-points both tab states at the theme's
    own text colors instead, plus the "blank" placeholder an empty dock area
    shows. The other is the flat splitter handles: their rule is removed, as a
    later rule cannot hand them back to ``MicroscopeStyle``. Every other rule,
    including the title-bar `qproperty-icon`s, stays intact. Shared by every
    ``CDockManager`` in the app (see ``AcquirePage._apply_dock_style`` and
    ``StagesPanel``) so nested managers match the outer one instead of falling
    back to ADS's unthemed default.
    """
    t = theme()
    a = t.accent
    base = re.sub(r"[^{}]*ads--CDockSplitter::handle\s*\{[^}]*\}", "", base)
    return f"""{base}
        ads--CDockWidgetTab QLabel {{
            color: {qcolor(t.text_secondary).name()};
        }}
        ads--CDockWidgetTab[activeTab="true"] QLabel {{
            color: {qcolor(t.text_primary).name()};
        }}
        ads--CAutoHideTab {{
            color: {qcolor(t.text_secondary).name()};
        }}
        ads--CAutoHideTab[activeTab="true"] {{
            color: {qcolor(t.text_primary).name()};
        }}
        ads--CResizeHandle:hover {{
            background: rgba({a.red}, {a.green}, {a.blue}, {SPLITTER_HOVER_ALPHA});
        }}
        QWidget#blank {{
            background-color: {qcolor(t.bg_deepest).name()};
        }}
        """
