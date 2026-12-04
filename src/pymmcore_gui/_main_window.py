"""Application window for microscope setup, configuration, and acquisition."""

from __future__ import annotations

import os
import sys
import weakref
from contextlib import suppress
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, TypeVar, cast

from pymmcore_plus import CMMCorePlus, Keyword, find_micromanager
from pymmcore_widgets._util import pixel_presets_hint, pixel_size_camera_warning
from superqt.iconify import QIconifyIcon

from pymmcore_gui._acquisition_loader import supports_path
from pymmcore_gui._array_viewer import set_source_icon
from pymmcore_gui._layouts import LAST_SESSION_LAYOUT_NAME, store_session_layout
from pymmcore_gui._logging import log_file
from pymmcore_gui._notification_manager import NotificationManager
from pymmcore_gui._qt.QtCore import (
    QEvent,
    QPoint,
    QRectF,
    QSignalBlocker,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from pymmcore_gui._qt.QtGui import (
    QAction,
    QCloseEvent,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QEnterEvent,
    QFontMetricsF,
    QIcon,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QShortcut,
)
from pymmcore_gui._qt.QtOpenGLWidgets import QOpenGLWidget
from pymmcore_gui._qt.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolBar,
    QWidget,
)
from pymmcore_gui._restrictions import restrict, restrictions
from pymmcore_gui._settings import Settings
from pymmcore_gui._theme import (
    qcolor,
    reset_zoom,
    set_theme,
    set_zoom_step,
    theme,
    ui_font,
    zoom_factor,
    zoom_in,
    zoom_out,
)
from pymmcore_gui._theme._dark import DARK_THEME
from pymmcore_gui._theme._light import LIGHT_THEME
from pymmcore_gui._unicore import PyDeviceFolder
from pymmcore_gui._utils import (
    NO_PIXEL_SIZE,
    apply_camera_buffer,
    reveal_in_file_manager,
)
from pymmcore_gui.widgets._acquire import AcquirePage
from pymmcore_gui.widgets._configurations import ConfigurationsPage
from pymmcore_gui.widgets._hardware import HardwareSetupPage
from pymmcore_gui.widgets._installation import InstallationPage
from pymmcore_gui.widgets._mda_status import MDAStatusWidget
from pymmcore_gui.widgets._panels import PanelKey
from pymmcore_gui.widgets._startup import StartupChoice, StartupDialog
from pymmcore_gui.widgets._toolbars import toolbar_icon_size
from pymmcore_gui.widgets._white_balance_dialog import WhiteBalanceDialog

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pymmcore_gui._app import MMQApplication
    from pymmcore_gui._ndv_viewers import SavedAcquisition, StitchedMosaic
    from pymmcore_gui._notification_manager import Notification
    from pymmcore_gui._stitching._controller import StitchJob
    from pymmcore_gui._stitching._session import StitchingSession
    from pymmcore_gui.widgets._exception_log import ExceptionLog


RESOURCES = Path(__file__).parent / "resources"
_T = TypeVar("_T")
ICON = RESOURCES / ("icon.ico" if sys.platform.startswith("win") else "logo.png")


def _write_config(
    hardware: HardwareSetupPage,
    commit: Callable[[], None],
    mark_saved: Callable[[], None],
) -> bool:
    # Ask first: committing to real hardware can block even if saving is cancelled.
    if not (path := hardware.prompt_save_path()):
        return False
    commit()
    if hardware.save_to(path):
        mark_saved()
        return True
    return False


def _weak(method: Callable[[], _T], default: _T) -> Callable[[], _T]:
    """Call a bound method without keeping its object alive.

    For hooks a page holds on its window, which would otherwise form a cycle.
    """
    ref = weakref.WeakMethod(method)
    return lambda: m() if (m := ref()) is not None else default


def apply_saved_appearance() -> bool:
    """Apply the user's saved theme/zoom, returning whether the theme is dark.

    ``_app.create_mmgui`` already calls ``set_theme(DARK_THEME)`` before any
    window exists, installing ``MicroscopeStyle``. This applies the user's preference
    before the first widget is constructed and before the window is ever
    shown (``show()`` happens in ``restore_state``), so there's no flash and
    no risk of unconditionally clobbering a restored light theme.

    Module-level rather than a ``MicroManagerGUI`` method because the startup
    dialog is themed too and runs before any window exists. Calling it twice
    (dialog, then window) is harmless -- it only ever re-applies the same
    stored values.
    """
    prefs = Settings.instance().modern_window
    is_dark = prefs.theme != "light"
    set_theme(DARK_THEME if is_dark else LIGHT_THEME)
    if prefs.zoom is not None:
        set_zoom_step(prefs.zoom)
    return is_dark


class ModeTab(QWidget):
    """Single mode tab, custom-painted with optional active underline."""

    _BASE_HEIGHT = 40

    clicked = Signal()

    def __init__(self, label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = label
        self._active = False
        self._hovered = False

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        t = theme()
        fm = QFontMetricsF(ui_font())
        w = int(fm.horizontalAdvance(self._label)) + t.sp_lg * 2
        return QSize(w, t.scaled(self._BASE_HEIGHT))

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    @property
    def active(self) -> bool:
        return self._active

    @active.setter
    def active(self, val: bool) -> None:
        self._active = val
        self.update()

    def paintEvent(self, a0: QPaintEvent | None) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        t = theme()
        w, h = self.width(), self.height()
        underline_h = t.scaled(3)

        # Text
        if not self.isEnabled():
            text_color = qcolor(t.text_disabled)
        elif self._active:
            text_color = qcolor(t.accent)
        elif self._hovered:
            text_color = qcolor(t.text_primary)
        else:
            text_color = qcolor(t.text_secondary)

        p.setFont(ui_font())
        p.setPen(text_color)
        p.drawText(
            QRectF(0, 0, w, h - underline_h),
            Qt.AlignmentFlag.AlignCenter,
            self._label,
        )

        # Active underline
        if self._active:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(t.accent))
            bar_w = w - t.sp_sm * 2
            p.drawRoundedRect(
                QRectF((w - bar_w) / 2, h - underline_h, bar_w, underline_h),
                1.5,
                1.5,
            )

        p.end()

    def enterEvent(self, event: QEnterEvent | None) -> None:
        self._hovered = True
        self.update()

    def leaveEvent(self, a0: QEvent | None) -> None:
        self._hovered = False
        self.update()

    def mousePressEvent(self, a0: QMouseEvent | None) -> None:
        if (
            self.isEnabled()
            and a0 is not None
            and a0.button() == Qt.MouseButton.LeftButton
        ):
            self.clicked.emit()


class ModeTabBar(QWidget):
    """Horizontal bar of mode tabs; emits the selected index on click."""

    current_changed = Signal(int)

    def __init__(self, labels: Sequence[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(theme().sp_sm, 0, 0, 0)
        layout.setSpacing(0)

        self._tabs: list[ModeTab] = []
        for index, label in enumerate(labels):
            tab = ModeTab(label)
            tab.clicked.connect(lambda _i=index: self._select(_i))
            layout.addWidget(tab)
            self._tabs.append(tab)

        layout.addStretch()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        if self._tabs:
            self._tabs[0].active = True

    def _select(self, index: int) -> None:
        if not 0 <= index < len(self._tabs) or not self._tabs[index].isEnabled():
            return
        for i, tab in enumerate(self._tabs):
            tab.active = i == index
        self.current_changed.emit(index)

    def setTabEnabled(self, index: int, enabled: bool) -> None:
        """Enable or disable a mode tab."""
        if 0 <= index < len(self._tabs):
            self._tabs[index].setEnabled(enabled)

    def changeEvent(self, a0: QEvent | None) -> None:
        if a0 is not None and a0.type() == QEvent.Type.StyleChange:
            t = theme()
            if lay := self.layout():
                lay.setContentsMargins(t.sp_sm, 0, 0, 0)
        super().changeEvent(a0)


class ThemeToggleButton(QPushButton):
    """Light/dark toggle; its icon shows the theme a click switches *to*.

    Same "text_secondary, rebuild on StyleChange" treatment as the other
    small icon buttons elsewhere in the chrome (``PreferencesButton``,
    ``NotificationBellButton``) -- previously a plain sun/moon emoji button,
    which read as visually inconsistent next to those.
    """

    def __init__(self, *, is_dark: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._is_dark = is_dark
        self.setFlat(True)
        self.setProperty("variant", "subtle")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setToolTip("Toggle light/dark theme")
        self._apply_icon()

    def set_dark(self, is_dark: bool) -> None:
        """Update the icon to match the app's current theme."""
        self._is_dark = is_dark
        self._apply_icon()

    def _apply_icon(self) -> None:
        name = (
            "material-symbols:light-mode-rounded"
            if self._is_dark
            else "material-symbols:dark-mode-rounded"
        )
        color = qcolor(theme().text_secondary).name()
        set_source_icon(self, QIconifyIcon(name, color=color))
        self.setIconSize(toolbar_icon_size())

    def changeEvent(self, e: QEvent | None) -> None:
        if e is not None and e.type() == QEvent.Type.StyleChange:
            self._apply_icon()
        super().changeEvent(e)


class NotificationBellButton(QPushButton):
    """Status-bar bell that pops up recent notification history.

    Chrome, not a state indicator -- same "text_secondary, rebuild on
    StyleChange" treatment as ``SnapButton``/``LiveButton`` in
    ``widgets._toolbars``, except it turns ``status_red`` while notifications
    are waiting to be looked at, resetting the moment the bell is clicked
    open.
    """

    _ICON = "codicon:bell"
    _MAX_HISTORY = 20
    _SEVERITY_ICON: ClassVar[dict[str, tuple[str, str]]] = {
        "error": ("codicon:error", "status_red"),
        "warning": ("codicon:warning", "status_amber"),
        "info": ("codicon:info", "accent"),
    }

    def __init__(
        self, manager: NotificationManager, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._manager = manager
        self._unread = 0
        self.setFlat(True)
        self.setProperty("variant", "subtle")
        self.setFixedSize(24, 24)
        self.setToolTip("Notifications")
        self.clicked.connect(self._popup)
        manager.notificationAdded.connect(self._on_notification_added)
        self._apply_icon()

    def _on_notification_added(self, _notification: Notification) -> None:
        self._unread += 1
        self._apply_icon()

    def _popup(self) -> None:
        self._unread = 0
        self._apply_icon()
        self._build_menu().exec(self.mapToGlobal(self.rect().bottomLeft()))

    def _build_menu(self) -> QMenu:
        menu = QMenu(self)
        history = list(self._manager.notifications())[-self._MAX_HISTORY :]
        if not history:
            empty = QAction("No notifications", menu)
            empty.setEnabled(False)
            menu.addAction(empty)
            return menu
        for notification in reversed(history):
            icon_name, color_attr = self._SEVERITY_ICON.get(
                notification.severity, self._SEVERITY_ICON["info"]
            )
            icon = QIconifyIcon(
                icon_name, color=qcolor(getattr(theme(), color_attr)).name()
            )
            when = datetime.fromtimestamp(notification.timestamp).strftime("%H:%M:%S")
            text = (notification.message.splitlines() or [""])[0]
            if len(text) > 80:
                text = text[:77] + "…"
            action = QAction(icon, f"{when}   {text}", menu)
            # Only notifications with a primary action (e.g. the exception
            # toast's "See traceback") are actionable from here; plain info
            # entries are just a read-only record of what happened.
            if notification.actions and notification.on_action is not None:
                action.triggered.connect(
                    partial(notification.on_action, notification.actions[0])
                )
            else:
                action.setEnabled(False)
            menu.addAction(action)
        return menu

    def _apply_icon(self) -> None:
        color = theme().status_red if self._unread else theme().text_secondary
        set_source_icon(self, QIconifyIcon(self._ICON, color=qcolor(color).name()))
        size = theme().scaled(16)
        self.setIconSize(QSize(size, size))

    def changeEvent(self, e: QEvent | None) -> None:
        if e is not None and e.type() == QEvent.Type.StyleChange:
            self._apply_icon()
        super().changeEvent(e)


class MicroManagerGUI(QMainWindow):
    """Microscope application with setup, configuration, and acquisition pages."""

    TAB_LABELS = ("Installation", "Hardware Setup", "Configurations", "Acquire")

    def __init__(self, *, mmcore: CMMCorePlus | None = None) -> None:
        super().__init__()

        # Applying the saved appearance can already start this timer.
        self._toolbar_metrics_timer = QTimer(self)
        self._toolbar_metrics_timer.setSingleShot(True)
        self._toolbar_metrics_timer.setInterval(0)
        self._toolbar_metrics_timer.timeout.connect(self._apply_toolbar_metrics)

        self._apply_saved_appearance()

        self._mmc = mmcore or CMMCorePlus.instance()
        apply_camera_buffer(self._mmc)
        self.setObjectName("pyMMGUI")
        self.setWindowTitle("pyMM")
        self.setWindowIcon(QIcon(str(ICON)))
        self.setWindowState(Qt.WindowState.WindowMaximized)
        self.setAcceptDrops(True)

        # Set while a close is waiting for a cancelled acquisition to finish
        # tearing down -- see closeEvent / _on_mda_running.
        self._close_pending = False

        # Openable acquisitions carried by the drag currently over this
        # window -- resolved once in dragEnterEvent, see there.
        self._drag_paths: list[Path] = []

        self._notification_manager = NotificationManager(self)
        self._bell_button = NotificationBellButton(self._notification_manager, self)
        if app := QApplication.instance():
            if hasattr(app, "exceptionRaised"):
                cast("MMQApplication", app).exceptionRaised.connect(self._on_exception)

        # ── top toolbar: mode tabs + theme toggle ───
        self._toolbar = QToolBar()
        self._toolbar.setMovable(False)
        self._toolbar.setFloatable(False)
        self._toolbar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)

        self._mode_tabs = ModeTabBar(self.TAB_LABELS)
        self._toolbar.addWidget(self._mode_tabs)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        # a hidden menu, to lock what users shouldn't change (see _restrictions)
        spacer.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        spacer.customContextMenuRequested.connect(self._show_lock_menu)
        self._toolbar_spacer = spacer
        self._toolbar.addWidget(spacer)

        self._theme_btn = ThemeToggleButton(is_dark=self._is_dark)
        self._theme_btn.clicked.connect(self._toggle_theme)
        self._toolbar.addWidget(self._theme_btn)
        self._apply_toolbar_metrics()

        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self._toolbar)
        self._about: QDialog | None = None
        self._add_menu_bar()

        # ── central stack: one page per tab ───────────────────────
        self._stack = QStackedWidget()
        self._installation = InstallationPage()
        self._installation.aboutToUninstall.connect(self._prepare_uninstall)
        self._py_folder = PyDeviceFolder()
        self._hardware = HardwareSetupPage(self._mmc, py_folder=self._py_folder)
        self._hardware.busy_reason = _weak(self._hardware_busy_reason, "")
        self._hardware.confirm_other_edits = _weak(
            self._confirm_discard_configuration_edits, True
        )
        self._pixel_calibration_running = False
        self._configurations = ConfigurationsPage(self._mmc)
        self._acquire = AcquirePage(self._mmc)
        # A background open (see dropEvent) has no caller to raise into.
        self._acquire.viewers.acquisitionOpenFailed.connect(
            self._notification_manager.show_error_message
        )
        self._stack.addWidget(self._installation)
        self._stack.addWidget(self._hardware)
        self._stack.addWidget(self._configurations)
        self._stack.addWidget(self._acquire)
        self.setCentralWidget(self._stack)
        # a locked tab can still be opened, but its page doesn't respond, except
        # the configurations, which can still be browsed
        restrict("installation_tab", self._installation)
        restrict("hardware_tab", self._hardware)
        configurations = self._configurations
        restrict(
            "configurations_tab",
            owner=configurations,
            on_change=lambda enabled: configurations.setReadOnly(not enabled),
        )

        # Adding a QOpenGLWidget (e.g. ndv canvas) to a window that uses raster
        # rendering forces Qt to destroy and recreate the native window with an
        # OpenGL-compatible surface, causing a visible flash. Adding a zero-size
        # QOpenGLWidget before the first show() ensures the window is born with
        # the right surface type, avoiding the flash. Without this, the first
        # snap/MDA run -- whichever creates the first viewer canvas -- flickers.
        _gl = QOpenGLWidget(self)
        _gl.setFixedSize(0, 0)
        _gl.close()

        # The toolbar action commits its selected editor, then saves the whole
        # configuration. Closing with unsaved changes still commits both.
        self._configurations.saveToFileRequested.connect(
            self._save_current_configuration
        )
        self._configurations.calibrationRunningChanged.connect(
            self._on_pixel_calibration_running
        )
        self._configurations.pixelConfigurationsApplied.connect(
            self._acquire.refresh_stage_explorer_pixel_geometry
        )

        self._acquire.mdaRunningChanged.connect(self._on_mda_running)
        self._stitching = self._create_stitching_session()
        self._acquire.viewers.stitchRequested.connect(self._stitch_saved)
        self._acquire.viewers.restitchRequested.connect(self._restitch)
        self._acquire.mdaSettingsIgnored.connect(self._show_ignored_mda_settings)
        self._acquire.layoutReset.connect(self._on_acquire_layout_reset)
        self._acquire.layoutNameChanged.connect(self._on_layout_name_changed)
        self._mmc.events.systemConfigurationLoaded.connect(self._on_config_loaded)
        # Micro-Manager cannot read a camera's pixel size: warn when the pixel
        # size presets may give one camera another's
        self._pixel_presets_hint = ""
        self._camera = self._mmc.getCameraDevice()
        self._mmc.events.systemConfigurationLoaded.connect(
            self._warn_shared_pixel_sizes
        )
        self._configurations.pixelConfigurationsApplied.connect(
            self._warn_shared_pixel_sizes
        )
        self._mmc.events.propertyChanged.connect(self._on_property_changed)
        self._warn_shared_pixel_sizes()
        self._installation.activeInstallChanged.connect(self._on_active_install_changed)

        self._mode_tabs.current_changed.connect(self._on_mode_tab_changed)
        self._select_startup_tab()

        if status_bar := self.statusBar():
            # A full-width permanent container keeps acquisition status on the
            # left without letting temporary messages obscure it. Mirror native
            # messages here so existing showMessage()/timeout callers still work.
            content = QWidget(status_bar)
            row = QHBoxLayout(content)
            row.setContentsMargins(0, 0, 0, 0)
            self._mda_status = MDAStatusWidget(self._mmc, content)
            row.addWidget(self._mda_status)
            self._status_message = QLabel(content)
            self._status_message.setTextFormat(Qt.TextFormat.PlainText)
            self._status_message.setMinimumWidth(0)
            row.addWidget(self._status_message, 1)
            status_bar.messageChanged.connect(self._status_message.setText)
            status_bar.addPermanentWidget(content, 1)
            if self._stitching is not None:
                from pymmcore_gui.widgets._stitching_status import (
                    StitchingStatusButton,
                )

                self._stitching_status = StitchingStatusButton(
                    self._stitching.controller, status_bar
                )
                status_bar.addPermanentWidget(self._stitching_status)
            status_bar.addPermanentWidget(self._bell_button)
            self._stack.currentChanged.connect(self._update_mda_status_visibility)
            self._update_mda_status_visibility()

        # ── zoom shortcuts ────────────────────────────────────────
        mods = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        QShortcut(QKeySequence(mods | Qt.Key.Key_Equal), self, zoom_in)  # type: ignore
        QShortcut(QKeySequence(mods | Qt.Key.Key_Plus), self, zoom_in)  # type: ignore
        QShortcut(QKeySequence(mods | Qt.Key.Key_Minus), self, zoom_out)  # type: ignore
        QShortcut(QKeySequence(mods | Qt.Key.Key_0), self, reset_zoom)  # type: ignore

    @property
    def acquire(self) -> AcquirePage:
        """Return the window's Acquire page."""
        return self._acquire

    @property
    def stitching(self) -> StitchingSession | None:
        """Background stitching, or None without the optional package."""
        return self._stitching

    def _create_stitching_session(self) -> StitchingSession | None:
        """Stitch saved grid acquisitions, if multiview-stitcher is installed."""
        from pymmcore_gui._stitching import is_available

        if not is_available():
            return None
        from pymmcore_gui._stitching._session import StitchingSession

        return StitchingSession(
            self._mmc,
            self._notification_manager,
            self._acquire.viewers.open_acquisition_async,
            parent=self,
        )

    def _stitch_saved(self, saved: SavedAcquisition) -> StitchJob | None:
        """Choose settings and stitch a saved acquisition."""
        if self._stitching is None:
            return None
        from pymmcore_gui._stitching._models import stored_request
        from pymmcore_gui.widgets._stitching_dialog import StitchingSettingsDialog

        prefs = Settings.instance()
        # how it was meant to be stitched, else the current defaults
        request = stored_request(saved.sequence.metadata)
        dialog = StitchingSettingsDialog(
            request.settings if request else prefs.stitching,
            [c.config for c in saved.sequence.channels],
            max_threads=os.cpu_count() or 1,
            title=f"Stitch {saved.title}",
            accept_text="Stitch",
            parent=self,
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            settings = dialog.value()
        finally:
            dialog.deleteLater()
        prefs.stitching = settings
        prefs.flush()
        return self._stitching.submit_saved(
            saved.source, saved.sequence, saved.summary, settings
        )

    def _restitch(self, mosaic: StitchedMosaic) -> StitchJob | None:
        """Stitch a mosaic again with new settings."""
        if self._stitching is None:
            return None
        from pymmcore_gui._stitching._models import ProvenanceError, read_provenance
        from pymmcore_gui.widgets._stitching_dialog import StitchingSettingsDialog

        try:
            provenance = read_provenance(mosaic.metadata)
        except ProvenanceError as e:
            self._notification_manager.show_warning_message(
                f"{mosaic.title} can't be re-stitched: {e}."
            )
            return None
        source = provenance.source
        if not source.exists():
            located = self._locate_source(source)
            if located is None:
                return None
            source = located

        dialog = StitchingSettingsDialog(
            provenance.settings,
            provenance.channel_names,
            max_threads=os.cpu_count() or 1,
            title=f"Re-stitch {mosaic.title}",
            accept_text="Stitch",
            note=(
                "A new mosaic is saved next to this one; this one is kept. The "
                "earlier registration is reused unless an alignment setting "
                "changes or the acquisition has changed since."
            ),
            parent=self,
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            settings = dialog.value()
        finally:
            dialog.deleteLater()
        return self._stitching.submit_restitch(
            mosaic.path, provenance, source, settings
        )

    def _locate_source(self, missing: Path) -> Path | None:
        """Ask where a mosaic's acquisition went; None if the user gives up."""
        from pymmcore_gui._acquisition_loader import supports_path

        if not self._confirm_locate(missing):
            return None
        start = str(missing.parent if missing.parent.exists() else Path.home())
        if missing.name.lower().endswith((".tif", ".tiff")):
            found, _ = QFileDialog.getOpenFileName(
                self,
                f"Locate {missing.name}",
                start,
                "OME-TIFF (*.ome.tif *.ome.tiff)",
            )
        else:
            found = QFileDialog.getExistingDirectory(
                self, f"Locate {missing.name}", start
            )
        if not found:
            return None
        path = Path(found)
        if not supports_path(path):
            self._notification_manager.show_warning_message(
                f"{path.name} is not an acquisition pymmcore-gui can read."
            )
            return None
        return path

    def _confirm_locate(self, missing: Path) -> bool:
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setWindowTitle("Acquisition not found")
        msg.setText(
            "The acquisition this mosaic was stitched from is no longer at\n"
            f"{missing}\n\nLocate it to stitch the mosaic again."
        )
        locate = msg.addButton("Locate…", QMessageBox.ButtonRole.AcceptRole)
        msg.addButton(QMessageBox.StandardButton.Cancel)
        if locate is not None:
            locate.setProperty("variant", "primary")
            msg.setDefaultButton(locate)
        msg.exec()
        return msg.clickedButton() is locate

    def _ready_to_close_while_stitching(self) -> bool:
        """Ask before quitting cancels background stitching."""
        if self._stitching is None:
            return True
        controller = self._stitching.controller
        if not (active := controller.active_jobs):
            return True
        running = controller.running_job
        first = running or active[0]
        percent = round(first.progress.fraction * 100) if running else 0
        text = f"{first.title} is {percent} % stitched"
        if (queued := len(active) - 1) > 0:
            text += f" ({queued} more job{'s' if queued > 1 else ''} queued)"
        return self._confirm(
            "Stitching in progress",
            f"{text}.\n\nQuitting now cancels it and deletes the partial "
            "mosaic. The acquisition itself is not affected.",
            accept="Cancel stitching and quit",
            reject="Keep working",
        )

    def _add_menu_bar(self) -> None:
        """Build the application menu bar.

        About and Show Log File carry menu roles, so on macOS Qt moves them into
        the application menu (next to the system Quit item) and hides the then
        empty File menu; elsewhere they stay under File.
        """
        file_menu = cast("QMenu", cast("QMenuBar", self.menuBar()).addMenu("&File"))

        about = QAction("About pymmcore-gui…", self)
        about.setMenuRole(QAction.MenuRole.AboutRole)
        about.triggered.connect(self._show_about)
        file_menu.addAction(about)

        show_log = QAction("Show Log File", self)
        show_log.setMenuRole(QAction.MenuRole.ApplicationSpecificRole)
        show_log.setEnabled(log_file() is not None)
        show_log.triggered.connect(self._show_log_file)
        file_menu.addAction(show_log)

    def _show_log_file(self) -> None:
        """Show the log file in Finder or Explorer."""
        if path := log_file():
            reveal_in_file_manager(path)

    def _show_about(self) -> None:
        """Show the About dialog, creating it on first use."""
        if self._about is None:
            from pymmcore_gui.widgets._about_widget import AboutWidget

            self._about = AboutWidget(parent=self, core_class=type(self._mmc).__name__)
        self._about.show()
        self._about.raise_()
        self._about.activateWindow()

    def _apply_saved_appearance(self) -> None:
        """Apply the saved theme/zoom before any widget exists, so nothing flashes."""
        self._is_dark = apply_saved_appearance()

    @staticmethod
    def prompt_startup_choices(layout: str | None = None) -> StartupChoice | None:
        """Ask which layout and configuration to launch with.

        Called by ``_app.create_mmgui`` (via ``getattr``, like
        :meth:`restore_state`) when no config was given on the command line,
        *before* any window exists -- hence the staticmethod. *layout* is the
        ``-l`` flag, which preselects the layout field rather than skipping
        the dialog: it answers only half of what the dialog asks. Returns
        None if the user chose to quit.
        """
        # The dialog is themed, and it's shown before MicroManagerGUI.__init__ has
        # had a chance to apply the user's saved theme, so do that here.
        apply_saved_appearance()
        dialog = StartupDialog(preselect_layout=layout)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            choice = dialog.value()
        finally:
            dialog.deleteLater()

        settings = Settings.instance()
        settings.modern_window.last_layout = choice.layout
        settings.flush()
        return choice

    def restore_state(self, *, show: bool = False, layout: str | None = None) -> None:
        """Restore window geometry and an Acquire dock layout, then optionally show.

        Detected and called by ``_app.create_mmgui`` via ``hasattr`` --
        adding this method means the app no longer calls ``show()`` directly,
        so *this* method must, when ``show`` is True.

        *layout* is the name chosen in the startup dialog. When it's None --
        no dialog ran, e.g. a ``-c`` launch or an embedding caller -- the
        last-session arrangement is restored, which is what this always did.
        """
        prefs = Settings.instance().modern_window
        if geo := prefs.geometry:
            self.restoreGeometry(geo)
        name = layout or LAST_SESSION_LAYOUT_NAME
        self._acquire.select_layout(name)
        if show:
            self.show()
            self._notification_manager.reposition_notifications()

    def _show_ignored_mda_settings(self, text: str) -> None:
        QMessageBox.warning(self, "Not Available in This Configuration", text)

    def _on_acquire_layout_reset(self) -> None:
        """Snapshot the just-reset arrangement into "Last session" right away.

        ``_save_state`` would write it on a clean close anyway; doing it
        immediately means an abnormal exit right after a reset still shows
        the freshly-reset arrangement next launch, not whatever was on
        screen before it -- and "Last session" stays in Preferences' Layout
        list instead of dropping out until the next close. Scoped to the
        layout keys only -- geometry, theme and zoom are preferences, not
        layout. Named layouts are untouched: resetting the page is not
        deleting anything the user saved.
        """
        settings = Settings.instance()
        store_session_layout(self._acquire.current_layout())
        settings.flush()

    def _on_layout_name_changed(self, name: str) -> None:
        """Remember which layout to preselect in the next startup dialog."""
        settings = Settings.instance()
        settings.modern_window.last_layout = name
        settings.flush()

    def _save_state(self) -> None:
        """Persist geometry, the "Last session" layout, theme, and zoom.

        The live arrangement is always written to the reserved session slot,
        never back into whichever named layout it came from -- a named layout
        changes only when the user explicitly saves it.
        """
        settings = Settings.instance()
        prefs = settings.modern_window
        prefs.geometry = self.saveGeometry().data()
        store_session_layout(self._acquire.current_layout())
        prefs.theme = "dark" if self._is_dark else "light"
        prefs.zoom = zoom_factor()
        settings.flush(timeout=5000)

    def _on_config_loaded(self, *_: object) -> None:
        """Offer whatever config the core just loaded in the next startup dialog.

        Covers every route into the core -- the startup dialog, ``-c``, and
        the Hardware page's own Load button -- since they all end in
        ``loadSystemConfiguration``.
        """
        if cfg := self._mmc.systemConfigurationFile():
            Settings.instance().remember_config(cfg)

    def _warn_shared_pixel_sizes(self, *_: object) -> None:
        """Suggest a camera for each pixel size preset, once per change."""
        self._camera = self._mmc.getCameraDevice()
        hint = pixel_presets_hint(self._mmc)
        changed = hint != self._pixel_presets_hint
        self._pixel_presets_hint = hint
        if hint and changed:
            self._show_pixel_size_warning(hint)

    def _show_pixel_size_warning(self, text: str) -> None:
        QMessageBox.warning(self, "Camera Pixel Size", text)

    def _on_property_changed(self, device: str, prop: str, _value: object) -> None:
        """Warn when the camera switched to may not have its own pixel size."""
        if device != Keyword.CoreDevice or prop != Keyword.CoreCamera:
            return
        # A configuration load also changes the camera; let its warning run first.
        QTimer.singleShot(0, self._warn_camera_pixel_size)

    def _warn_camera_pixel_size(self) -> None:
        # (MMCore also emits the camera change later, from its own thread)
        if (camera := self._mmc.getCameraDevice()) == self._camera:
            return
        self._camera = camera
        if warning := pixel_size_camera_warning(self._mmc):
            self._show_pixel_size_warning(warning)
        elif camera and self._mmc.getPixelSizeUm() <= 0:
            self._show_pixel_size_warning(f"Camera {camera!r}: {NO_PIXEL_SIZE}")

    def on_startup_configuration_loaded(self) -> None:
        """Land on Acquire after the application loads its initial config."""
        self._activate_acquire()
        # Explicit -c loads finish before app.exec(). Repeat once the event loop
        # starts so platform-specific window initialization cannot restore the
        # initial Hardware selection afterward.
        QTimer.singleShot(0, self._activate_acquire)

    def _activate_acquire(self) -> None:
        """Keep the mode tab and its stacked page on Acquire."""
        idx = self._stack.indexOf(self._acquire)
        if idx >= 0:
            self._mode_tabs._select(idx)

    def _select_startup_tab(self) -> None:
        """Open on Hardware Setup — or on Installation if there's nothing to run.

        Installation leads the tab order because it leads the workflow, but
        it's a once-in-a-while errand: landing there every launch would put a
        page nobody asked for (and the network fetch that fills it) in front of
        the actual work. Without a Micro-Manager install, though, every other
        tab is a dead end, so that's where the session starts.
        """
        found = find_micromanager(return_first=True)
        index = self._stack.indexOf(self._hardware if found else self._installation)
        self._mode_tabs._select(index)
        self._stack.setCurrentIndex(index)

    def _prepare_uninstall(self, paths: set[str]) -> None:
        """Release a device adapter DLL before its install directory is deleted.

        Windows keeps a still-loaded ``mmgr_dal_*.dll`` locked against deletion
        until the process that loaded it lets go -- so uninstalling whichever
        install is actively driving the connected hardware failed with
        ``PermissionError: [WinError 5] Access is denied`` on that DLL, even
        though the user had already confirmed the delete. Only unloads when
        one of *paths* is actually the core's current adapter search path
        (comparing resolved paths, since Windows paths are case-insensitive);
        an unrelated, unused old install never touches the live session.
        Best-effort, matching ``HardwareSetupPage.use_adapter_path``'s own
        unconditional ``unloadAllDevices()`` before a search-path change.
        """
        core_device = Keyword.CoreDevice.value
        if not [d for d in self._mmc.getLoadedDevices() if d != core_device]:
            return
        current = {Path(p).resolve() for p in self._mmc.getDeviceAdapterSearchPaths()}
        if not any(Path(p).resolve() in current for p in paths):
            return
        with suppress(Exception):
            self._mmc.unloadAllDevices()

    def _on_active_install_changed(self, path: str) -> None:
        """Follow a switch of the active Micro-Manager install, or defer it.

        ``use_micromanager`` (behind the Installation page's "Set Active")
        writes a preference that every *future* session reads, but the running
        core took its adapter search path at construction and keeps it. Rather
        than let the two disagree silently, offer to restart this session's
        hardware on the newly chosen install right away.
        """
        if not path:
            # the last install was removed; there's nothing to point the core at
            self._status("No Micro-Manager installation left.")
            return
        core_device = Keyword.CoreDevice.value
        loaded = [d for d in self._mmc.getLoadedDevices() if d != core_device]
        at_stake = (
            bool(loaded) or self._hardware.is_dirty() or self._configurations.is_dirty()
        )
        if at_stake and not self._confirm_install_switch(path):
            self._status(f"{Path(path).name} will be used the next time pyMM starts.")
            return
        self._hardware.use_adapter_path(path)
        self._status(f"Now using the device adapters in {path}")

    def _confirm_install_switch(self, path: str) -> bool:
        """Ask before tearing down a live session to change installs."""
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setWindowTitle("Switch Micro-Manager installation")
        msg.setText(
            f"Switching to {Path(path).name} unloads every device and discards "
            "the current configuration, including any unsaved changes — the "
            "loaded devices come from the installation being replaced.\n\n"
            "Switch now, or keep this session and use it from the next launch?"
        )
        switch_btn = msg.addButton("Switch now", QMessageBox.ButtonRole.DestructiveRole)
        keep_btn = msg.addButton("Keep this session", QMessageBox.ButtonRole.RejectRole)
        for button, variant in ((switch_btn, "danger"), (keep_btn, "subtle")):
            if button is not None:
                button.setProperty("variant", variant)
        msg.setDefaultButton(keep_btn)
        msg.exec()
        return msg.clickedButton() is switch_btn

    def _status(self, message: str) -> None:
        """Show a transient message in the status bar."""
        if status_bar := self.statusBar():
            status_bar.showMessage(message, 5000)

    def _update_mda_status_visibility(self, *_: object) -> None:
        self._mda_status.set_idle_visible(self._stack.currentWidget() is self._acquire)

    def _on_mode_tab_changed(self, index: int) -> None:
        """Gate leaving Hardware Setup or Configurations with unsaved edits.

        ``ModeTabBar._select`` already flipped the clicked tab's visual state
        (and emitted this signal) before this runs, so a cancelled switch has
        to explicitly flip it back -- calling it again with the *current*
        stack index does that and re-emits this signal, which is a no-op
        next time since index == the (unchanged) current index by then.
        """
        current_index = self._stack.currentIndex()
        if index == current_index:
            return
        current = self._stack.currentWidget()
        if current is self._hardware and self._hardware.is_dirty():
            choice = self._prompt_unsaved_hardware_changes()
            if (
                choice == "cancel"
                or (choice == "save_file" and not self._hardware.save_config())
                or (choice == "discard" and not self._hardware.discard_changes())
            ):
                self._mode_tabs._select(current_index)
                return
        elif current is self._configurations and self._configurations.is_dirty():
            choice = self._prompt_unsaved_configuration_changes()
            if choice == "cancel":
                self._mode_tabs._select(current_index)
                return
            if choice == "save_core":
                self._configurations.commit_current_to_core()
            elif choice == "save_file" and not self._save_current_configuration():
                # cancelled or failed (e.g. the file dialog was dismissed) —
                # stay on Configurations rather than navigate away silently
                self._mode_tabs._select(current_index)
                return
            elif choice == "discard":
                self._configurations.discard_changes()
        self._stack.setCurrentIndex(index)

    def _prompt_unsaved_configuration_changes(self) -> str:
        """Ask how to handle unsaved group/pixel edits before leaving the page.

        Returns "save_core", "save_file", "discard", or "cancel".
        """
        role = QMessageBox.ButtonRole
        return self._prompt_unsaved(
            "There are unsaved changes in "
            f"{' and '.join(self._configurations.dirty_parts())}.\n\n"
            '"Save to core" applies them to the running session only. '
            '"Save to file" also writes them to the .cfg file.',
            {
                "save_core": ("Save to core", role.AcceptRole, "subtle"),
                "save_file": ("Save to file…", role.AcceptRole, "primary"),
                "discard": (
                    "Discard changes and continue",
                    role.DestructiveRole,
                    "danger",
                ),
            },
        )

    def _prompt_unsaved_hardware_changes(self) -> str:
        """Ask whether to save the hardware edits before leaving the page.

        They are already in the core: discarding them loads the .cfg file again.

        Returns "save_file", "discard", or "cancel".
        """
        role = QMessageBox.ButtonRole
        file = self._hardware.model.config_file
        reload = f" and loads {Path(file).name} again" if file else ""
        return self._prompt_unsaved(
            "The hardware changes are not saved to a .cfg file.\n\n"
            f'"Discard" unloads all devices{reload}. '
            "Changes to groups and pixel sizes that were only saved to the core "
            "are lost too.",
            {
                "save_file": ("Save and Continue…", role.AcceptRole, "primary"),
                "discard": ("Discard", role.DestructiveRole, "danger"),
            },
        )

    def _prompt_unsaved(
        self, text: str, choices: dict[str, tuple[str, QMessageBox.ButtonRole, str]]
    ) -> str:
        """Ask which of `choices` (label, role and variant) to take, or "cancel"."""
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setWindowTitle("Unsaved changes")
        msg.setText(text)
        buttons = {
            choice: (msg.addButton(label, role), variant)
            for choice, (label, role, variant) in choices.items()
        }
        buttons["cancel"] = (msg.addButton(QMessageBox.StandardButton.Cancel), "subtle")
        for button, variant in buttons.values():
            if button is not None:
                button.setProperty("variant", variant)
        msg.setDefaultButton(buttons["save_file"][0])
        msg.exec()

        clicked = msg.clickedButton()
        return next((c for c, (b, _) in buttons.items() if b is clicked), "cancel")

    def load_configuration(self, path: str | Path, *, interactive: bool = True) -> bool:
        """Load a .cfg through the Hardware page (see `HardwareSetupPage`)."""
        return self._hardware.load_configuration(path, interactive=interactive)

    def _hardware_busy_reason(self) -> str:
        """Name the operation driving the hardware, or "" if none is."""
        if self._mmc.mda.is_running():
            return "an acquisition"
        if self._pixel_calibration_running:
            return "pixel calibration"
        if self._acquire.viewers.autofocus_test_running:
            return "autofocus"
        if WhiteBalanceDialog.any_running():
            return "white balance"
        return ""

    def _confirm_discard_configuration_edits(self) -> bool:
        """Before a load replaces them, ask about unsaved group/pixel edits."""
        if not self._configurations.is_dirty():
            return True
        reply = QMessageBox.question(
            self,
            "Unsaved changes",
            f"There are unsaved changes in "
            f"{' and '.join(self._configurations.dirty_parts())}.\n\n"
            "Load a different configuration and discard them?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
        )
        return reply == QMessageBox.StandardButton.Discard

    def _on_pixel_calibration_running(self, running: bool) -> None:
        """Keep other microscope workflows unavailable during stage calibration."""
        self._pixel_calibration_running = running
        configuration_index = self._stack.indexOf(self._configurations)
        for page in (self._installation, self._hardware, self._acquire):
            self._mode_tabs.setTabEnabled(self._stack.indexOf(page), not running)
        if running and configuration_index >= 0:
            self._mode_tabs._select(configuration_index)
            self._stack.setCurrentIndex(configuration_index)
        if status_bar := self.statusBar():
            status_bar.showMessage(
                "Pixel calibration is controlling the camera and XY stage"
                if running
                else ""
            )

    def _on_mda_running(self, running: bool) -> None:
        """Keep the whole window on Acquire, watching, for the duration of a run.

        The other three modes all reconfigure the microscope (installing a
        different Micro-Manager, loading devices, rewriting the configuration),
        so none of them may be reached while an acquisition owns the hardware.
        ``AcquirePage.set_mda_lock`` has already locked the Acquire page itself
        by the time this runs; only the window chrome is left.

        Switching to Acquire matters for runs that weren't started from there
        (a script in the console, or ``mda.run()`` from anywhere else): a
        disabled tab still leaves whatever page is showing fully interactive.
        """
        acquire_index = self._stack.indexOf(self._acquire)
        for page in (self._installation, self._hardware, self._configurations):
            self._mode_tabs.setTabEnabled(self._stack.indexOf(page), not running)
        if running and acquire_index >= 0:
            # Bypass _on_mode_tab_changed's unsaved-configuration prompt: a run
            # is no time to ask, and its Cancel branch would strand the user on
            # a Configurations page whose tab is now disabled. Pending edits
            # stay pending -- the prompt still comes the next time the user
            # leaves that page themselves.
            with QSignalBlocker(self._mode_tabs):
                self._mode_tabs._select(acquire_index)
            self._stack.setCurrentIndex(acquire_index)
        if not running and self._close_pending:
            # The close this cancellation was requested for can now run its
            # normal course. Deferred so the rest of the unlock (and the
            # runner's own teardown handlers) finish first.
            QTimer.singleShot(0, self.close)

    def _ready_to_close_during_acquisition(self) -> bool:
        """Return whether closing may proceed, cancelling a live run if asked to.

        Closing mid-run is gated rather than forbidden: the hazard is tearing
        the writer down halfway through, which leaves the data store on disk
        incomplete, so the run is cancelled and allowed to finalize *first*.
        The wait is asynchronous -- the close is dropped here and re-attempted
        from ``_on_mda_running`` once the runner reports idle -- so no nested
        event loop is needed and the "Cancelling acquisition…" overlay keeps
        animating. Meanwhile the acquisition lock already prevents the user
        from doing anything but watch.

        Hitting close again during that wait offers a force quit: a wedged
        writer must never be able to trap the user in an app they can't exit.
        """
        if self._mmc.mda.status.phase.value == "idle":
            self._close_pending = False
            return True

        if self._close_pending:
            return self._confirm_force_quit()

        if not self._confirm(
            "Acquisition running",
            "An acquisition is still running.\n\n"
            "Quitting cancels it. Frames already written to disk are kept and "
            "properly closed, but the acquisition will be incomplete.",
            accept="Cancel acquisition and quit",
            reject="Keep acquiring",
        ):
            return False

        self._close_pending = True
        self._acquire.cancel_acquisition()
        return False

    def _confirm_force_quit(self) -> bool:
        """Offer to quit without waiting for a run that isn't stopping."""
        if not self._confirm(
            "Still stopping",
            "The acquisition has been cancelled but hasn't finished stopping "
            "yet.\n\n"
            "Quitting now may leave the data store on disk incomplete.",
            accept="Quit anyway",
            reject="Keep waiting",
        ):
            return False
        self._close_pending = False
        return True

    def _confirm(self, title: str, text: str, *, accept: str, reject: str) -> bool:
        """Ask a two-button question, defaulting to the safe (*reject*) answer."""
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setWindowTitle(title)
        msg.setText(text)
        accept_btn = msg.addButton(accept, QMessageBox.ButtonRole.DestructiveRole)
        reject_btn = msg.addButton(reject, QMessageBox.ButtonRole.RejectRole)
        for button, variant in ((accept_btn, "danger"), (reject_btn, "primary")):
            if button is not None:
                button.setProperty("variant", variant)
        if reject_btn is not None:
            msg.setDefaultButton(reject_btn)
        msg.exec()
        return msg.clickedButton() is accept_btn

    def dragEnterEvent(self, a0: QDragEnterEvent | None) -> None:
        """Accept a drag only if it carries at least one openable acquisition.

        Anything else (unrelated file types, internal Qt/QtAds drag
        operations, which don't use this MIME-based protocol at all) is left
        untouched, so it keeps working exactly as before.
        """
        if a0 is None:
            return
        # Decided once per drag, not per mouse-move: recognizing an
        # acquisition means opening the file and parsing its OME metadata,
        # which costs milliseconds and grows with the position count. A
        # drag's URLs cannot change between enter and drop, so dragMoveEvent
        # and dropEvent reuse this answer.
        self._drag_paths = self._dropped_acquisition_paths(a0)
        if self._drag_paths:
            a0.acceptProposedAction()

    def dragMoveEvent(self, a0: QDragMoveEvent | None) -> None:
        """Mirror dragEnterEvent's acceptance so Qt keeps offering the drop."""
        if a0 is not None and self._drag_paths:
            a0.acceptProposedAction()

    def dragLeaveEvent(self, a0: QDragLeaveEvent | None) -> None:
        self._drag_paths = []
        super().dragLeaveEvent(a0)

    def dropEvent(self, a0: QDropEvent | None) -> None:
        """Open every supported dropped path, one viewer tab per dataset.

        Each dataset is opened on a worker thread, so a large multi-file
        acquisition cannot freeze the window between the drop and its tab
        appearing. The Acquire page is raised straight away rather than once
        the first tab arrives, so the drop visibly did something.
        """
        if a0 is None:
            return
        paths, self._drag_paths = self._drag_paths, []
        if not paths:
            return
        a0.acceptProposedAction()

        for path in paths:
            self._acquire.viewers.open_acquisition_async(path)
        self._activate_acquire()

    @staticmethod
    def _dropped_acquisition_paths(a0: QDragEnterEvent) -> list[Path]:
        """Return this drag/drop event's local file/directory URLs that we can open."""
        mime = a0.mimeData()
        if mime is None or not mime.hasUrls():
            return []
        paths = (Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile())
        return [p for p in paths if supports_path(p)]

    def closeEvent(self, a0: QCloseEvent | None) -> None:
        """Stop a running acquisition, then offer to save configuration edits."""
        if not self._ready_to_close_during_acquisition():
            if a0 is not None:
                a0.ignore()
            return
        if not self._ready_to_close_while_stitching():
            if a0 is not None:
                a0.ignore()
            return
        # Restoration is part of the calibration transaction.  Do not destroy
        # its worker (or ask the user to save) until that transaction has ended.
        self._configurations.shutdownCalibration()
        if self._hardware.is_dirty() or self._configurations.is_dirty():
            choice = QMessageBox.question(
                self,
                "Unsaved changes",
                "There are unsaved changes to the configuration "
                "(hardware, groups or pixel sizes).\n\n"
                "Save them to a .cfg file before closing?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if choice == QMessageBox.StandardButton.Cancel:
                if a0 is not None:
                    a0.ignore()
                return
            if choice == QMessageBox.StandardButton.Save and not self._save_all():
                # save was cancelled or failed — don't close
                if a0 is not None:
                    a0.ignore()
                return
        self._save_state()
        if self._stitching is not None:
            self._stitching.shutdown()
        self._acquire.shutdown()
        super().closeEvent(a0)

    def _save_all(self) -> bool:
        """Commit group/pixel edits to the core, then save everything to a .cfg.

        Returns True if a file was written, False if cancelled or on error.
        """
        return _write_config(
            self._hardware,
            self._configurations.commit_to_core,
            self._configurations.mark_saved,
        )

    def _save_current_configuration(self) -> bool:
        """Commit the selected configuration editor, then write the full .cfg."""
        return _write_config(
            self._hardware,
            self._configurations.commit_current_to_core,
            self._configurations.mark_current_saved,
        )

    def _apply_toolbar_metrics(self) -> None:
        """Inset the toolbar's right edge to match a page's own toolbar.

        `TabToolBar` insets its contents by ``sp_sm``; a bare `QToolBar` uses
        the style's much smaller default, so the theme toggle would sit closer
        to the window edge than the page toolbar buttons directly below it.

        Deferred on a style change (see `changeEvent`): ``QToolBarLayout``
        recomputes its own margins from the style's metrics *after* the window
        handles the event, which would otherwise put the default straight back
        and leave the two toolbars misaligned at any zoom but the first.
        """
        # StyleChange can arrive while the window is still being built.
        toolbar = getattr(self, "_toolbar", None)
        if toolbar is not None and (lay := toolbar.layout()) is not None:
            left, top, _, bottom = lay.getContentsMargins()
            lay.setContentsMargins(left, top, theme().sp_sm, bottom)

    def changeEvent(self, a0: QEvent | None) -> None:
        if a0 is not None and a0.type() == QEvent.Type.StyleChange:
            self._toolbar_metrics_timer.start()
        super().changeEvent(a0)

    def _show_lock_menu(self, pos: QPoint) -> None:
        """Lock or unlock the GUI, never while something drives the hardware."""
        if self._busy():
            return
        locked = restrictions().locked
        menu = QMenu(self)
        icon = QIconifyIcon(
            "mdi:lock-open-variant-outline" if locked else "mdi:lock-outline",
            color=qcolor(theme().text_primary).name(),
        )
        action = QAction(icon, "Unlock GUI" if locked else "Lock GUI", menu)
        action.setIconVisibleInMenu(True)
        menu.addAction(action)
        chosen = menu.exec(self._toolbar_spacer.mapToGlobal(pos)) is action
        if chosen and not self._busy():  # nothing started while the menu was open
            if locked or self._settle_configuration_edits():
                restrictions().set_locked(not locked)

    def _settle_configuration_edits(self) -> bool:
        """Save or discard what a lock would leave unsaved on a read-only page.

        Returns False if edits remain, e.g. the user cancelled.
        """
        configs = self._configurations
        if not restrictions().locks("configurations_tab") or not configs.is_dirty():
            return True
        choice = self._prompt_unsaved_configuration_changes()
        if choice == "save_core":
            configs.commit_to_core()
        elif choice == "save_file":
            self._save_all()
        elif choice == "discard":
            configs.discard_changes()
        return not configs.is_dirty()

    def _busy(self) -> bool:
        """An acquisition, live mode or a pixel calibration is running."""
        mmc = self._mmc
        busy = mmc.mda.is_running() or mmc.isSequenceRunning()
        return busy or self._pixel_calibration_running

    def _toggle_theme(self) -> None:
        self._is_dark = not self._is_dark
        set_theme(DARK_THEME if self._is_dark else LIGHT_THEME)
        self._theme_btn.set_dark(self._is_dark)

    def _on_exception(self, exc: BaseException) -> None:
        """Show a toast notification when an unhandled exception is raised."""
        see_tb = "See traceback"

        def _open_traceback(choice: str | None) -> None:
            if choice != see_tb:
                return
            self._activate_acquire()
            self._acquire.panel_button(PanelKey.EXCEPTION_LOG).setChecked(True)
            log = cast(
                "ExceptionLog", self._acquire.panel_widget(PanelKey.EXCEPTION_LOG)
            )
            log.show_exception(exc)

        self._notification_manager.show_error_message(
            str(exc), see_tb, on_action=_open_traceback
        )

    @property
    def nm(self) -> NotificationManager:
        """Toast notification manager for this window."""
        return self._notification_manager

    @property
    def mmcore(self) -> CMMCorePlus:
        """Access to this window's microscope core."""
        return self._mmc
