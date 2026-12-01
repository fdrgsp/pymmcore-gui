from __future__ import annotations

import json
import math
import threading
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock, patch

import numpy as np
import pytest
import useq
from cmap import Colormap
from pymmcore_plus import CMMCorePlus, FocusDirection, PropertyType
from pymmcore_plus.autofocus import AutofocusResult, CaptureSettings, capture_state
from pymmcore_plus.mda import MDARunner, OmeWritersSink
from pymmcore_widgets import CameraRoiWidget, StageWidget, XYZStageWidget
from pymmcore_widgets import MDAWidget as UpstreamMDAWidget
from pymmcore_widgets._busy import BusyOverlay
from pymmcore_widgets._light_sources import PROPERTY_SEPARATOR, find_light_sources
from pymmcore_widgets._util import combo_box_height
from pymmcore_widgets.useq_widgets import PYMMCW_METADATA_KEY
from pymmcore_widgets.useq_widgets._autofocus_settings import AutofocusSettingsDialog
from pymmcore_widgets.useq_widgets._positions import _MDAPopup
from superqt.iconify import QIconifyIcon

import pymmcore_gui._ndv_viewers as acquire_viewers_module
import pymmcore_gui.widgets._acquire as acquire_module
import pymmcore_gui.widgets._toolbars as acquire_toolbar_module
from pymmcore_gui._app import create_mmgui
from pymmcore_gui._array_viewer import _icon_avg_rgb
from pymmcore_gui._channel_settings_store import channel_settings_store
from pymmcore_gui._image_metadata import DataOrigin
from pymmcore_gui._layouts import (
    DEFAULT_LAYOUT_NAME,
    LAST_SESSION_LAYOUT_NAME,
    available_layouts,
)
from pymmcore_gui._main_window import MicroManagerGUI
from pymmcore_gui._qt.QtAds import (
    CDockManager,
    CDockWidget,
    DockWidgetArea,
    SideBarLocation,
)
from pymmcore_gui._qt.QtCore import QEvent, QPoint, QRect, QSize, Qt, Signal
from pymmcore_gui._qt.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QColor,
    QCursor,
    QIcon,
    QImage,
    QPainter,
    QPalette,
    QPixmap,
)
from pymmcore_gui._qt.QtWidgets import (
    QWIDGETSIZE_MAX,
    QAbstractButton,
    QAbstractSlider,
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStyle,
    QStyleOption,
    QStyleOptionSlider,
    QTableWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from pymmcore_gui._settings import Settings
from pymmcore_gui._theme import (
    UI_FONT_SIZE_PT,
    UI_FONT_WEIGHT,
    qcolor,
    set_theme,
    set_zoom,
    theme,
    ui_font,
)
from pymmcore_gui._theme._dark import DARK_THEME
from pymmcore_gui._theme._light import LIGHT_THEME
from pymmcore_gui._theme._pixel_sizes import is_self_sized
from pymmcore_gui._utils import NO_PIXEL_SIZE, apply_camera_buffer
from pymmcore_gui.widgets._acquire import (
    _MDA_DOCK_WIDTH,
    _TOOLS_DOCK_MAX_WIDTH,
    _TOOLS_DOCK_MIN_USABLE_WIDTH,
    AcquirePage,
    _default_tools_width,
)
from pymmcore_gui.widgets._acquire_presets import AcquisitionPresetSelector
from pymmcore_gui.widgets._configurations import ConfigurationsPage
from pymmcore_gui.widgets._hardware import HardwareSetupPage
from pymmcore_gui.widgets._hardware._peripherals import PeripheralsDialog
from pymmcore_gui.widgets._installation import (
    InstallationPage,
    InstallReleaseDialog,
)
from pymmcore_gui.widgets._mda_widget import (
    MemoryMDAWidget,
    MemoryMDAWidgetBase,
    TiffLayout,
    TopbarMemoryMDAWidget,
)
from pymmcore_gui.widgets._panels import PANELS, MdaKind, PanelKey, StageKind
from pymmcore_gui.widgets._preferences import PreferencesDialog
from pymmcore_gui.widgets._stage_control import StagesPanel
from pymmcore_gui.widgets._stage_explorer import ThemedStageExplorer
from pymmcore_gui.widgets._startup import StartupDialog

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from pymmcore_plus.model import Device
    from pymmcore_widgets.mda import CoreMDATabs
    from pymmcore_widgets.mda._core_grid import CoreConnectedGridPlanWidget
    from pytestqt.qtbot import QtBot
    from vispy.app.canvas import MouseEvent

    from pymmcore_gui._app import WindowProtocol
    from pymmcore_gui._mda_export import AcquisitionRecord
    from pymmcore_gui._qt.QtAds import CDockAreaWidget
    from pymmcore_gui._settings import Settings
    from pymmcore_gui._theme import Color
    from pymmcore_gui._theme._types import Theme


def _unwrap_card(widget: QWidget | None) -> QWidget | None:
    """Return a card-wrapped section's real content widget.

    Some ``CollapsibleAcquisitionSection`` content widgets (grid, z, saving)
    are nested one level deep in a bordered ``_CardFrame`` -- see
    ``MDACollapsibleTabs._wrap_in_card`` upstream. Unwrap it so identity
    checks reach the actual widget rather than its decorative container.
    """
    layout = widget.layout() if widget is not None else None
    if layout is not None and layout.count() == 1 and (item := layout.itemAt(0)):
        if (inner := item.widget()) is not None:
            return inner
    return widget


def test_accepting_startup_config_selects_acquire(
    mmcore: CMMCorePlus,
    settings: Settings,
    qtbot: QtBot,
) -> None:
    config = Path(__file__).with_name("test_config.cfg")
    settings.recent_configs = [config]

    def accept_after_processing_events(_dialog: StartupDialog) -> int:
        # The real modal dialog runs a nested event loop before returning.
        QApplication.processEvents()
        return QDialog.DialogCode.Accepted

    with patch.object(StartupDialog, "exec", accept_after_processing_events):
        window = create_mmgui(
            mm_config=None,
            mmcore=mmcore,
            install_sys_excepthook=False,
            install_sentry=False,
            exec_app=False,
            window_cls=cast("type[WindowProtocol]", MicroManagerGUI),
        )
    assert isinstance(window, MicroManagerGUI)
    qtbot.addWidget(window)

    assert window._stack.currentWidget() is window._acquire
    assert window._mode_tabs._tabs[window._stack.indexOf(window._acquire)].active

    # A config loaded later from inside the running UI must not force a tab switch.
    window._mode_tabs._select(window._stack.indexOf(window._configurations))
    mmcore.loadSystemConfiguration(str(config))
    assert window._stack.currentWidget() is window._configurations


def test_explicit_startup_config_selects_acquire(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
) -> None:
    config = Path(__file__).with_name("test_config.cfg")
    window = create_mmgui(
        mm_config=config,
        mmcore=mmcore,
        install_sys_excepthook=False,
        install_sentry=False,
        exec_app=False,
        window_cls=cast("type[WindowProtocol]", MicroManagerGUI),
    )
    assert isinstance(window, MicroManagerGUI)
    qtbot.addWidget(window)

    # `-c` reaches create_mmgui as an explicit mm_config before app.exec().
    assert window._stack.currentWidget() is window._acquire
    QApplication.processEvents()
    assert window._stack.currentWidget() is window._acquire


def test_pixel_calibration_locks_other_main_window_modes(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
) -> None:
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    config_index = window._stack.indexOf(window._configurations)
    install_index = window._stack.indexOf(window._installation)
    hardware_index = window._stack.indexOf(window._hardware)
    acquire_index = window._stack.indexOf(window._acquire)
    window._mode_tabs._select(config_index)

    window._configurations.calibrationRunningChanged.emit(True)

    assert window._stack.currentWidget() is window._configurations
    assert not window._mode_tabs._tabs[install_index].isEnabled()
    assert not window._mode_tabs._tabs[hardware_index].isEnabled()
    assert not window._mode_tabs._tabs[acquire_index].isEnabled()
    window._mode_tabs._select(acquire_index)
    assert window._stack.currentWidget() is window._configurations

    window._configurations.calibrationRunningChanged.emit(False)
    assert window._mode_tabs._tabs[install_index].isEnabled()
    assert window._mode_tabs._tabs[hardware_index].isEnabled()
    assert window._mode_tabs._tabs[acquire_index].isEnabled()


@contextmanager
def _fake_installs(paths: Sequence[Path]) -> Iterator[None]:
    """Show *paths* to ``InstallWidget`` without touching the network.

    Its constructor otherwise fetches the release listing from micro-manager.org
    and ctypes-loads every installed ``mmgr_dal`` library. Discovery stays
    honest about the disk -- only directories that still exist are reported --
    so uninstalling really has to remove one for it to leave the table.
    """
    module = "pymmcore_widgets._install_widget"

    def find(return_first: bool = True) -> str | list[str] | None:
        live = [str(p) for p in paths if p.is_dir()]
        if not return_first:
            return live
        return live[0] if live else None

    with (
        patch(f"{module}.available_versions", return_value={}),
        patch(f"{module}.find_micromanager", find),
        patch(f"{module}._try_get_device_interface_version", return_value="75"),
    ):
        yield


def _fake_install_dir(parent: Path, name: str) -> Path:
    """Create a directory that looks like a Micro-Manager install."""
    path = parent / name
    path.mkdir()
    (path / "libmmgr_dal_DemoCamera").write_bytes(b"")
    return path


def test_installation_page_builds_its_widget_on_demand(
    qtbot: QtBot, tmp_path: Path
) -> None:
    page = InstallationPage()
    qtbot.addWidget(page)
    # constructing the page must not construct (or reach out on behalf of) the
    # wrapped widget
    assert page.install_widget is None

    older = _fake_install_dir(tmp_path, "Micro-Manager-75.20240101")
    newer = _fake_install_dir(tmp_path, "Micro-Manager-75.20250202")
    with _fake_installs([older, newer]):
        widget = page.ensure_loaded()
        assert page.ensure_loaded() is widget  # built once

    assert widget is not None
    assert page.install_widget is widget
    assert widget.toolbar.isHidden()  # the page toolbar stands in for it
    assert widget.install_row.isHidden()  # the Install button + dialog replace it
    assert widget.table.rowCount() == 2

    # Install sits directly before Uninstall in the toolbar
    assert list(page._buttons) == [
        "Refresh",
        "Reveal",
        "Set Active",
        "Install",
        "Uninstall",
    ]

    # buttons follow the actions they replace: nothing selected, nothing to do
    assert page._buttons["Refresh"].isEnabled()
    assert page._buttons["Install"].isEnabled()  # never depends on a selection
    assert not page._buttons["Uninstall"].isEnabled()
    assert not page._buttons["Set Active"].isEnabled()

    # rows are sorted newest first, and `older` is the active one
    widget.table.selectRow(0)
    assert page._buttons["Uninstall"].isEnabled()
    assert page._buttons["Set Active"].isEnabled()
    widget.table.selectRow(1)
    assert not page._buttons["Set Active"].isEnabled()  # already active


def test_installation_page_reports_a_changed_active_install(
    qtbot: QtBot, tmp_path: Path
) -> None:
    older = _fake_install_dir(tmp_path, "Micro-Manager-75.20240101")
    newer = _fake_install_dir(tmp_path, "Micro-Manager-75.20250202")
    with patch(
        "pymmcore_gui.widgets._installation.find_micromanager",
        return_value=str(older),
    ):
        page = InstallationPage()
    qtbot.addWidget(page)
    with _fake_installs([older, newer]):
        widget = page.ensure_loaded()
    assert widget is not None
    assert page.active_install == str(older)

    # every path that can change the active install (these buttons, the table's
    # own Delete-key uninstall, a finished download) ends in a table refresh
    with (
        patch(
            "pymmcore_gui.widgets._installation.find_micromanager",
            return_value=str(newer),
        ),
        _fake_installs([newer, older]),
        qtbot.waitSignal(page.activeInstallChanged) as blocker,
    ):
        widget.table.refresh()

    assert blocker.args == [str(newer)]
    assert page.active_install == str(newer)


def test_uninstalling_an_install_removes_it_from_the_table(
    qtbot: QtBot, tmp_path: Path
) -> None:
    """The row must not come back: pymmcore-plus keeps listing deleted installs.

    ``find_micromanager(return_first=False)`` returns a module-level cache that
    nothing evicts from, so a table that simply re-lists itself after deleting
    shows the row it just removed.
    """
    page = InstallationPage()
    qtbot.addWidget(page)
    older = _fake_install_dir(tmp_path, "Micro-Manager-75.20240101")
    newer = _fake_install_dir(tmp_path, "Micro-Manager-75.20250202")

    with _fake_installs([older, newer]):
        widget = page.ensure_loaded()
        assert widget is not None
        widget.table.selectRow(1)  # rows are newest first, so this is `older`
        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ):
            page._buttons["Uninstall"].click()

        assert not older.exists()
        assert newer.is_dir()
        assert widget.table.rowCount() == 1
        remaining = widget.table.item(0, widget.table.VER_COL)
        assert remaining is not None
        assert remaining.text() == newer.name


def test_install_button_asks_which_release_then_installs(
    qtbot: QtBot, tmp_path: Path
) -> None:
    page = InstallationPage()
    qtbot.addWidget(page)
    install = _fake_install_dir(tmp_path, "Micro-Manager-75.20240101")

    with _fake_installs([install]):
        widget = page.ensure_loaded()
        assert widget is not None

        dialogs: list[InstallReleaseDialog] = []

        def choose_second_release(dialog: InstallReleaseDialog) -> int:
            dialogs.append(dialog)
            dialog._releases.setCurrentIndex(1)
            return QDialog.DialogCode.Accepted

        with (
            patch.object(InstallReleaseDialog, "exec", choose_second_release),
            patch.object(widget, "install") as start,
        ):
            page._buttons["Install"].click()

    assert len(dialogs) == 1
    # the dialog offers exactly what the widget resolved as installable
    combo = widget.version_combo
    assert [
        dialogs[0]._releases.itemText(i) for i in range(dialogs[0]._releases.count())
    ] == [combo.itemText(i) for i in range(combo.count())]
    # ...and the choice goes through the widget's public install API
    start.assert_called_once_with("latest")


def test_cancelling_the_release_dialog_installs_nothing(
    qtbot: QtBot, tmp_path: Path
) -> None:
    page = InstallationPage()
    qtbot.addWidget(page)
    install = _fake_install_dir(tmp_path, "Micro-Manager-75.20240101")

    with _fake_installs([install]):
        widget = page.ensure_loaded()
        assert widget is not None
        before = widget.version_combo.currentText()
        with (
            patch.object(
                InstallReleaseDialog, "exec", return_value=QDialog.DialogCode.Rejected
            ),
            patch.object(widget, "install") as start,
        ):
            page._buttons["Install"].click()

    start.assert_not_called()
    assert widget.version_combo.currentText() == before


def test_an_uninstall_that_fails_says_so(qtbot: QtBot, tmp_path: Path) -> None:
    page = InstallationPage()
    qtbot.addWidget(page)
    install = _fake_install_dir(tmp_path, "Micro-Manager-75.20240101")

    with _fake_installs([install]):
        widget = page.ensure_loaded()
        assert widget is not None
        widget.table.selectRow(0)
        with (
            patch(
                "shutil.rmtree", side_effect=PermissionError("Operation not permitted")
            ),
            patch.object(
                QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
            ),
            patch.object(QMessageBox, "warning") as warning,
        ):
            page._buttons["Uninstall"].click()

    # silently swallowing the failure (what ignore_errors=True does upstream)
    # would leave the row in place with no explanation
    assert install.is_dir()
    warning.assert_called_once()
    assert "Operation not permitted" in warning.call_args[0][2]


def test_uninstalling_reports_progress(qtbot: QtBot, tmp_path: Path) -> None:
    page = InstallationPage()
    qtbot.addWidget(page)
    page.show()
    installs = [
        _fake_install_dir(tmp_path, f"Micro-Manager-75.2024010{day}") for day in (1, 2)
    ]
    reported: list[tuple[int, int]] = []

    with _fake_installs(installs):
        widget = page.ensure_loaded()
        assert widget is not None
        widget.table.selectAll()
        with (
            patch.object(
                BusyOverlay, "setProgress", lambda _, *step: reported.append(step)
            ),
            patch.object(
                QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
            ),
        ):
            page._buttons["Uninstall"].click()

    assert reported == [(1, 2), (2, 2)]
    assert not any(install.exists() for install in installs)


def test_uninstall_emits_about_to_uninstall_before_deleting(
    qtbot: QtBot, tmp_path: Path
) -> None:
    """The signal (if connected) must fire before shutil.rmtree, with the paths chosen.

    Regression test: nothing released a still-loaded device adapter DLL before
    an uninstall attempted to delete it, so a Windows session uninstalling
    whichever install was actively driving the connected hardware failed with
    a file-lock error. See MicroManagerGUI._prepare_uninstall.
    """
    page = InstallationPage()
    qtbot.addWidget(page)
    install = _fake_install_dir(tmp_path, "Micro-Manager-75.20240101")

    order: list[str] = []
    seen: list[set[str]] = []

    def prepare(paths: set[str]) -> None:
        order.append("prepared")
        seen.append(paths)

    page.aboutToUninstall.connect(prepare)

    with _fake_installs([install]):
        widget = page.ensure_loaded()
        assert widget is not None
        widget.table.selectRow(0)
        with (
            patch("shutil.rmtree", side_effect=lambda p: order.append("deleted")),
            patch.object(
                QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
            ),
        ):
            page._buttons["Uninstall"].click()

    assert order == ["prepared", "deleted"]
    assert seen == [{str(install)}]


def test_window_opens_on_hardware_setup(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    assert window._stack.currentWidget() is window._hardware
    # Installation leads the tab order but is not built until it's opened.
    assert window._stack.indexOf(window._installation) == 0
    assert window._installation.install_widget is None


def test_window_without_micromanager_opens_on_installation(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    with patch("pymmcore_gui._main_window.find_micromanager", return_value=None):
        window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    assert window._stack.currentWidget() is window._installation
    assert window._mode_tabs._tabs[0].active


def test_switching_active_install_repoints_the_running_core(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    assert [d for d in mmcore.getLoadedDevices() if d != "Core"]

    new_install = tmp_path / "Micro-Manager-75.20250202"
    new_install.mkdir()
    with patch.object(window, "_confirm_install_switch", return_value=True) as confirm:
        window._installation.activeInstallChanged.emit(str(new_install))

    confirm.assert_called_once_with(str(new_install))
    assert list(mmcore.getDeviceAdapterSearchPaths()) == [str(new_install)]
    # everything that belonged to the replaced installation is gone
    assert [d for d in mmcore.getLoadedDevices() if d != "Core"] == []
    assert not mmcore.getAvailableConfigGroups()
    assert not window._hardware.model.devices


def test_declining_an_install_switch_keeps_the_session(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    loaded = list(mmcore.getLoadedDevices())
    paths = list(mmcore.getDeviceAdapterSearchPaths())

    new_install = tmp_path / "Micro-Manager-75.20250202"
    new_install.mkdir()
    with patch.object(window, "_confirm_install_switch", return_value=False):
        window._installation.activeInstallChanged.emit(str(new_install))

    assert list(mmcore.getLoadedDevices()) == loaded
    assert list(mmcore.getDeviceAdapterSearchPaths()) == paths


def test_uninstalling_the_active_install_unloads_devices_first(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """Uninstalling the install actively driving the core releases it first.

    Regression test: Windows keeps a loaded ``mmgr_dal_*.dll`` locked against
    deletion until the process that loaded it lets go, so uninstalling the
    active install failed with ``PermissionError: [WinError 5] Access is
    denied`` even after the user confirmed the delete.
    """
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    assert [d for d in mmcore.getLoadedDevices() if d != "Core"]

    active = _fake_install_dir(tmp_path, "Micro-Manager-active")
    mmcore.setDeviceAdapterSearchPaths([str(active)])

    window._installation.aboutToUninstall.emit({str(active)})

    assert [d for d in mmcore.getLoadedDevices() if d != "Core"] == []


def test_uninstalling_an_unrelated_install_leaves_devices_loaded(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """Deleting an install that isn't in use must not disturb a live session."""
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    loaded_before = list(mmcore.getLoadedDevices())
    assert [d for d in loaded_before if d != "Core"]

    active = _fake_install_dir(tmp_path, "Micro-Manager-active")
    unrelated = tmp_path / "Micro-Manager-old"
    unrelated.mkdir()
    mmcore.setDeviceAdapterSearchPaths([str(active)])

    window._installation.aboutToUninstall.emit({str(unrelated)})

    assert list(mmcore.getLoadedDevices()) == loaded_before


def test_install_switch_prompt_uses_button_variants(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    messages: list[QMessageBox] = []

    def inspect_without_showing(message: QMessageBox) -> int:
        messages.append(message)
        return 0

    with patch.object(QMessageBox, "exec", inspect_without_showing):
        # no button was clicked -> the session is kept, the switch deferred
        assert not window._confirm_install_switch(str(tmp_path / "Micro-Manager"))

    assert len(messages) == 1
    buttons = {button.text(): button for button in messages[0].buttons()}
    assert buttons["Switch now"].property("variant") == "danger"
    assert buttons["Keep this session"].property("variant") == "subtle"


def test_unsaved_configuration_prompt_uses_button_variants(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    messages: list[QMessageBox] = []

    def inspect_without_showing(message: QMessageBox) -> int:
        messages.append(message)
        return 0

    with (
        patch.object(window._configurations, "dirty_parts", return_value=["Pixel"]),
        patch.object(QMessageBox, "exec", inspect_without_showing),
    ):
        assert window._prompt_unsaved_configuration_changes() == "cancel"

    assert len(messages) == 1
    buttons = {button.text(): button for button in messages[0].buttons()}
    assert buttons["Save to core"].property("variant") == "subtle"
    assert buttons["Save to file…"].property("variant") == "primary"
    assert buttons["Discard changes and continue"].property("variant") == "danger"
    assert buttons["Cancel"].property("variant") == "subtle"


def test_discarding_configuration_changes_before_switching_cleans_page(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    configurations = window._configurations
    configurations_index = window._stack.indexOf(configurations)
    acquire_index = window._stack.indexOf(window._acquire)
    window._mode_tabs._select(configurations_index)

    saved_groups = [group.name for group in configurations._group_editor.data()]
    configurations._group_editor._add_group()
    selected = configurations._pixel_config._selected_preset()
    assert selected is not None
    row, preset = selected
    resolution_id = str(preset.name)
    saved_pixel_size = float(mmcore.getPixelSizeUmByID(resolution_id))
    pixel_size = configurations._pixel_config._px_table.table().cellWidget(row, 1)
    assert isinstance(pixel_size, QDoubleSpinBox)
    pixel_size.setValue(saved_pixel_size + 0.25)
    assert configurations._group_dirty
    assert configurations._pixel_dirty

    with patch.object(
        window, "_prompt_unsaved_configuration_changes", return_value="discard"
    ):
        window._mode_tabs._select(acquire_index)

    assert window._stack.currentWidget() is window._acquire
    assert not configurations.is_dirty()
    assert [group.name for group in configurations._group_editor.data()] == saved_groups
    reloaded_preset = next(
        preset
        for preset in configurations._pixel_config._resID_map.values()
        if str(preset.name) == resolution_id
    )
    assert reloaded_preset.pixel_size_um == saved_pixel_size

    window._mode_tabs._select(configurations_index)
    assert window._stack.currentWidget() is configurations
    assert not configurations.is_dirty()


def test_gui_uses_one_application_font(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
) -> None:
    set_theme(DARK_THEME)
    roots = (
        HardwareSetupPage(mmcore),
        ConfigurationsPage(mmcore),
        MemoryMDAWidget(mmcore),
    )
    for root in roots:
        qtbot.addWidget(root)

    app_font = QApplication.font()
    expected_size = UI_FONT_SIZE_PT * theme().zoom_factor
    assert math.isclose(app_font.pointSizeF(), expected_size)
    assert app_font.weight() == UI_FONT_WEIGHT

    painted_font = ui_font()
    assert painted_font.family() == app_font.family()
    assert math.isclose(painted_font.pointSizeF(), expected_size)
    assert painted_font.weight() == UI_FONT_WEIGHT

    mismatches: list[str] = []
    for root in roots:
        for widget in (root, *root.findChildren(QWidget)):
            font = widget.font()
            if (
                font.family() != app_font.family()
                or not math.isclose(font.pointSizeF(), expected_size)
                or font.weight() != UI_FONT_WEIGHT
            ):
                mismatches.append(
                    f"{type(widget).__name__}: "
                    f"{font.family()} {font.pointSizeF()}pt weight={font.weight()}"
                )

    assert not mismatches, "\n".join(mismatches)


def test_acquire_page_dock_layout(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    tabs = page._mda._collapsible_tabs()

    assert page._viewers.preview is None
    assert page._central_dock_area.dockWidgetsCount() == 1  # outer viewer shell
    assert page._viewer_dock_manager.dockAreaCount() == 0
    # AcquirePage doesn't use TabPage's left sidebar or its (now-removed)
    # right/bottom regions -- the dock manager supplies all docking itself.
    assert page.left.isHidden()
    assert not hasattr(page, "right")
    assert not hasattr(page, "bottom")

    dm = page._dock_manager
    assert dm.centralWidget() is page._central
    assert page._central.widget() is page._viewer_dock_manager
    assert page._viewer_dock_manager.centralWidget() is None
    DF = CDockWidget.DockWidgetFeature
    assert page._central.features().value & DF.NoTab.value
    assert not page._central.features().value & DF.DockWidgetClosable.value
    assert page._central_dock_area.allowedAreas() == DockWidgetArea.OuterDockAreas
    assert page._mda_dock.dockManager() is dm
    assert page._viewers._dock_manager is page._viewer_dock_manager
    assert page._viewers._dock_manager is not dm

    assert page._mda_dock.widget() is page._mda
    # Built up front, but the built-in layout doesn't show it.
    assert page._mda_dock.isClosed()
    assert not page.panel_button(PanelKey.MDA).isChecked()
    # No saving configured -> falls back to a scratch (in-memory) output,
    # built from the user's Data & Memory preferences (see _memory_output_settings).
    from ome_writers import AcquisitionSettings, ScratchFormat

    output = page._mda.prepare_mda()
    assert isinstance(output, AcquisitionSettings)
    assert isinstance(output.format, ScratchFormat)

    # Groups and Presets is the other default-open panel.
    assert page.panel_widget(PanelKey.PRESETS) is not None
    assert page.panel_dock(PanelKey.PRESETS) is not None
    assert page.panel_button(PanelKey.PRESETS).isChecked()

    # Every *other* panel is lazy: no widget or dock before first open.
    assert page.panel_widget(PanelKey.PROPERTIES) is None
    assert page.panel_dock(PanelKey.PROPERTIES) is None
    assert not page.panel_button(PanelKey.PROPERTIES).isChecked()
    assert page.panel_widget(PanelKey.STAGE_EXPLORER) is None
    assert page.panel_dock(PanelKey.STAGE_EXPLORER) is None
    assert not page.panel_button(PanelKey.STAGE_EXPLORER).isChecked()
    assert page.panel_widget(PanelKey.CONSOLE) is None
    assert page.panel_dock(PanelKey.CONSOLE) is None
    assert not page.panel_button(PanelKey.CONSOLE).isChecked()

    assert sorted(dm.dockWidgetsMap()) == [
        "acquire_mda",
        "acquire_presets",
        "acquire_viewers",
    ]
    assert page._viewer_dock_manager.dockWidgetsMap() == {}
    assert not hasattr(page, "_channels")
    assert not {
        button.text() for button in page.toolbar.findChildren(QPushButton)
    }.intersection(mmcore.getAvailableConfigs(mmcore.getChannelGroup()))

    assert [section.title for section in tabs.sections] == [
        "Channels",
        "Positions",
        "Z Stack",
        "Time Series",
        "Grid/Tiles",
        "Autofocus",
        "Saving",
    ]
    assert tabs.section("c").content_widget is page._mda.channels
    assert tabs.section("p").content_widget is page._mda.stage_positions
    assert _unwrap_card(tabs.section("g").content_widget) is page._mda.grid_plan
    assert _unwrap_card(tabs.section("z").content_widget) is page._mda.z_plan
    assert tabs.section("t").content_widget is page._mda.time_plan
    assert _unwrap_card(tabs.saving_section.content_widget) is page._mda.save_info
    assert tabs.saving_section is tabs.sections[-1]
    # Global settings are a card between the sections and the footer, not a
    # section of their own.
    assert not tabs.isAncestorOf(page._mda._settings_box)
    tab_bar = tabs.tabBar()
    assert tab_bar is not None and tab_bar.isHidden()

    channels_section = tabs.section("c")
    # every axis starts off, and the Channels section collapsed
    assert not channels_section.expanded
    assert not channels_section.checked
    channels_section.set_checked(True)
    channels_section.set_expanded(True)
    assert channels_section.expanded
    channels_section.set_expanded(False)
    assert channels_section.checked
    assert not channels_section.expanded
    channels_section.set_checked(False)
    assert not channels_section.checked
    assert not channels_section.expanded
    channels_section.set_checked(True)

    assert tabs.saving_section.summary == "Memory only"
    assert not tabs.saving_section.checked
    tabs.saving_section.set_checked(True)
    assert page._mda.save_info.isChecked()
    tabs.saving_section.set_checked(False)
    assert not page._mda.save_info.isChecked()

    # Opening Groups & Presets builds it lazily.
    page.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    presets = page.panel_widget(PanelKey.PRESETS)
    presets_dock = page.panel_dock(PanelKey.PRESETS)
    assert isinstance(presets, AcquisitionPresetSelector)
    assert presets_dock is not None
    assert presets_dock.widget() is presets
    assert presets_dock.windowTitle() == "Groups and Presets"
    assert not presets_dock.isClosed()
    assert page.panel_button(PanelKey.PRESETS).isChecked()

    # Groups & Presets is the upstream GroupPresetTableWidget with its
    # editing/save/load controls hidden — editing groups already lives on the
    # Configurations tab, and saving/loading a .cfg on the Hardware tab.
    hidden_buttons = {
        presets.edit_groups_btn,
        presets.save_btn,
        presets.load_btn,
    }
    assert all(button.isHidden() for button in hidden_buttons)
    assert not presets.table_wdg.isHidden()

    # Opening Properties builds it lazily and tabs it beside Groups and Presets.
    page.panel_button(PanelKey.PROPERTIES).click()
    browser = page.panel_widget(PanelKey.PROPERTIES)
    props_dock = page.panel_dock(PanelKey.PROPERTIES)
    assert page.panel_button(PanelKey.PROPERTIES).isChecked()
    assert browser is not None and not browser.isWindow()
    assert props_dock is not None and not props_dock.isClosed()
    assert props_dock.widget() is browser
    assert props_dock.dockAreaWidget() is presets_dock.dockAreaWidget()

    # Toggling off closes the dock but keeps the (expensive) widget alive.
    page.panel_button(PanelKey.PROPERTIES).click()
    assert props_dock.isClosed()
    assert not page.panel_button(PanelKey.PROPERTIES).isChecked()
    assert page.panel_widget(PanelKey.PROPERTIES) is browser

    # Toggling back on reuses the same widget and dock rather than rebuilding.
    page.panel_button(PanelKey.PROPERTIES).click()
    assert not props_dock.isClosed()
    assert page.panel_widget(PanelKey.PROPERTIES) is browser
    assert page.panel_dock(PanelKey.PROPERTIES) is props_dock

    # Closing the dock from its own tab (as the ✕ button does) unchecks the
    # toolbar toggle, same as clicking it would.
    props_dock.closeDockWidget()
    assert props_dock.isClosed()
    assert not page.panel_button(PanelKey.PROPERTIES).isChecked()

    presets_dock.closeDockWidget()
    assert not page.panel_button(PanelKey.PRESETS).isChecked()
    page.panel_button(PanelKey.PRESETS).click()
    assert not presets_dock.isClosed()
    assert page.panel_button(PanelKey.PRESETS).isChecked()


def test_acquire_inactive_dock_tab_labels_are_visible(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Inactive dock tab labels use the theme's text color, not ADS's default.

    ADS's built-in stylesheet colors an inactive ``CDockWidgetTab`` label with
    ``palette(dark)`` -- a shadow role that renders near-black on the dark
    theme's near-black tab background, effectively invisible (see
    ``_apply_dock_style``'s docstring). The active tab must stay visually
    distinct from the inactive ones.
    """
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    # a second tab, to be inactive alongside Presets
    page.panel_button(PanelKey.PROPERTIES).click()

    ss = page._dock_manager.styleSheet()
    viewer_ss = page._viewer_dock_manager.styleSheet()
    inactive = qcolor(theme().text_secondary).name()
    active = qcolor(theme().text_primary).name()
    assert f"ads--CDockWidgetTab QLabel {{\n            color: {inactive};" in ss
    assert (
        f'ads--CDockWidgetTab[activeTab="true"] QLabel {{\n            '
        f"color: {active};" in ss
    )
    # base ADS chrome (e.g. the qproperty-icon rules for title-bar buttons)
    # must survive -- this appends overrides, it doesn't replace the sheet.
    assert "qproperty-icon" in ss
    assert inactive in viewer_ss
    assert active in viewer_ss


def test_acquire_dock_icons_are_themed_on_initial_dark_startup(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """ADS's fixed black chrome is corrected without requiring a theme toggle."""
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    buttons = {
        btn.objectName(): btn
        for btn in page._dock_manager.findChildren(QAbstractButton)
    }
    for name in ("tabsMenuButton", "detachGroupButton", "dockAreaAutoHideButton"):
        rgb = _icon_avg_rgb(buttons[name].icon(), QSize(24, 24))
        assert rgb is not None
        # Dark-theme chrome should be a light neutral, not ADS's black source.
        assert sum(rgb) / 3 > 180

    close_rgb = _icon_avg_rgb(buttons["tabCloseButton"].icon(), QSize(24, 24))
    assert close_rgb is not None
    red = qcolor(theme().status_red)
    assert all(
        abs(actual - expected) < 2
        for actual, expected in zip(
            close_rgb, (red.red(), red.green(), red.blue()), strict=True
        )
    )


def test_acquire_dock_style_and_fonts_follow_theme_toggle(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Switching theme re-derives the tab-label override colors."""
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    set_theme(LIGHT_THEME)
    ss = page._dock_manager.styleSheet()
    assert qcolor(theme().text_secondary).name() in ss
    assert qcolor(theme().text_primary).name() in ss
    close = next(
        btn
        for btn in page._dock_manager.findChildren(QAbstractButton)
        if btn.objectName() == "tabCloseButton"
    )
    close_rgb = _icon_avg_rgb(close.icon(), QSize(24, 24))
    assert close_rgb is not None
    red = qcolor(theme().status_red)
    assert all(
        abs(actual - expected) < 2
        for actual, expected in zip(
            close_rgb, (red.red(), red.green(), red.blue()), strict=True
        )
    )
    set_theme(DARK_THEME)


def test_acquire_dock_close_icon_stays_red_after_tab_switch(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Switching which tab is current must not un-tint any tab's close X.

    Regression test: ADS's own stylesheet drives each tab close button's icon
    via a ``qproperty-icon`` rule keyed on the dynamic ``activeTab`` property
    (see ``_apply_dock_style``). Switching which tab is current in an area
    flips that property on both the tab losing and the tab gaining focus, and
    Qt re-polishing either one re-applies that rule -- silently overwriting
    the red tint ``_refresh_dock_icons`` set, on *both* tabs, not just the one
    that changed. This used to only be corrected again on the next theme
    toggle or newly-added dock; nothing re-ran it on a plain tab switch.
    """
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    page.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    page.panel_button(PanelKey.PROPERTIES).click()
    presets_dock = page.panel_dock(PanelKey.PRESETS)
    properties_dock = page.panel_dock(PanelKey.PROPERTIES)
    assert presets_dock is not None and properties_dock is not None

    def close_buttons() -> list[QAbstractButton]:
        return [
            btn
            for btn in page._dock_manager.findChildren(QAbstractButton)
            if btn.objectName() == "tabCloseButton"
        ]

    red = qcolor(theme().status_red)
    expected = (red.red(), red.green(), red.blue())

    def assert_all_red() -> None:
        for btn in close_buttons():
            rgb = _icon_avg_rgb(btn.icon(), QSize(24, 24))
            assert rgb is not None
            assert all(abs(a - e) < 2 for a, e in zip(rgb, expected, strict=True))

    # Switching to the tab added most recently (Properties) must not un-tint
    # either its own close button or the one it stole focus from (Presets).
    # No manual refresh call here -- this exercises the real signal wiring
    # (CDockAreaWidget.currentChanged -> _queue_dock_icon_refresh) end to end.
    properties_dock.setAsCurrentTab()
    qtbot.waitUntil(assert_all_red, timeout=1000)

    # And switching back must not un-tint them either.
    presets_dock.setAsCurrentTab()
    qtbot.waitUntil(assert_all_red, timeout=1000)


def test_acquire_dock_contents_follow_zoom(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """Widgets inside the dock manager rescale with Cmd+Shift+±, in both directions.

    ``CDockManager`` applies its own stylesheet in its constructor, which
    freezes the resolved font of everything inside it -- so without
    ``_refresh_dock_fonts``, dock contents (e.g. the MDA channel table's
    Exposure column) silently stop tracking ``set_zoom()`` while everything
    outside the dock area keeps rescaling normally.
    """
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    # the channel table starts empty: add the row whose cell is measured
    page._mda.channels.act_add_row.trigger()

    def exposure_cell_size() -> float:
        table = page._mda.channels.table()
        cell = table.cellWidget(0, table.indexOf(page._mda.channels.EXPOSURE))
        assert cell is not None
        return cell.font().pointSizeF()

    try:
        set_zoom(1.5)
        assert exposure_cell_size() == pytest.approx(QApplication.font().pointSizeF())
        set_zoom(0.8)
        assert exposure_cell_size() == pytest.approx(QApplication.font().pointSizeF())
        set_zoom(1.25)
        assert exposure_cell_size() == pytest.approx(QApplication.font().pointSizeF())
    finally:
        set_theme(DARK_THEME)  # restores the default zoom too


def test_acquire_docks_are_movable_and_pinnable(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """All four docks declare themselves movable and pinnable to a side bar.

    This checks the *configuration* rather than performing a live redock:
    moving a dock so its source area empties (what dragging it elsewhere, or
    pinning it, actually does) reproducibly segfaults under
    ``QT_QPA_PLATFORM=offscreen`` + pytest-qt -- confirmed test-harness-only
    (independent of any app code, on both PyQt6Ads 4.4.0.post2 and the latest
    5.0.0), since interactive drag-and-drop on a real display does not
    reproduce it. See ``_configure_ads``'s docstring. Actual rearranging is a
    manual smoke-test item.
    """
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    assert CDockManager.testAutoHideConfigFlag(
        CDockManager.eAutoHideFlag.DockAreaHasAutoHideButton
    )
    page.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    presets_dock = page.panel_dock(PanelKey.PRESETS)
    assert presets_dock is not None
    # Every non-viewer panel belongs to the same outer manager, so users can
    # move them across the full left/right/top/bottom perimeter. Viewers use a
    # nested manager and can only rearrange within the central workspace.
    assert page._mda_dock.dockManager() is page._dock_manager
    assert presets_dock.dockManager() is page._dock_manager
    assert page._viewers._dock_manager is page._viewer_dock_manager
    assert page._viewer_dock_manager is not page._dock_manager
    DF = CDockWidget.DockWidgetFeature
    for dock in (page._mda_dock, presets_dock):
        assert dock.features().value & DF.DockWidgetPinnable.value
        assert dock.features().value & DF.DockWidgetMovable.value
        assert not dock.features().value & DF.DockWidgetFloatable.value


def test_acquire_lazy_dock_tabs_into_existing_area(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Opening Properties tabs it into the Presets area without emptying either.

    Unlike moving a dock *out* of its area, adding a new dock *into* an
    existing (non-empty) one never destroys anything, so this is safe to
    exercise directly -- and it's the one area-membership change the app
    actually performs at runtime (see ``_add_side_dock``).
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    presets_dock = page.panel_dock(PanelKey.PRESETS)
    assert presets_dock is not None
    page.panel_button(PanelKey.PROPERTIES).click()
    props_dock = page.panel_dock(PanelKey.PROPERTIES)
    assert props_dock is not None
    assert props_dock.dockAreaWidget() is presets_dock.dockAreaWidget()
    assert not presets_dock.isClosed()
    assert not props_dock.isClosed()


def test_acquire_console_dock_is_lazy(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Console is only imported/constructed on first open, same as Properties."""

    class FakeConsole(QWidget):
        def __init__(self, mmcore: CMMCorePlus, parent: QWidget | None = None) -> None:
            super().__init__(parent)

    # the console panel's factory does a function-local import, re-reading
    # this attribute from the source module on every call -- patch there,
    # not on AcquirePage.
    monkeypatch.setattr("pymmcore_gui.widgets._mm_console.MMConsole", FakeConsole)

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    assert page.panel_widget(PanelKey.CONSOLE) is None
    assert page.panel_dock(PanelKey.CONSOLE) is None

    page.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    presets_dock = page.panel_dock(PanelKey.PRESETS)
    assert presets_dock is not None
    page.panel_button(PanelKey.CONSOLE).click()
    console = page.panel_widget(PanelKey.CONSOLE)
    dock = page.panel_dock(PanelKey.CONSOLE)
    assert isinstance(console, FakeConsole)
    assert dock is not None and not dock.isClosed()
    assert dock.dockAreaWidget() is presets_dock.dockAreaWidget()

    page.panel_button(PanelKey.CONSOLE).click()
    assert dock.isClosed()
    assert not page.panel_button(PanelKey.CONSOLE).isChecked()
    assert page.panel_widget(PanelKey.CONSOLE) is console  # not rebuilt


def test_console_exposes_window_acquire_and_panels(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path / "ipython"))
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)

    window.acquire.panel_button(PanelKey.CONSOLE).click()
    console = window.acquire.panel_widget(PanelKey.CONSOLE)
    assert console is not None
    namespace = console.get_user_variables()  # type: ignore[attr-defined]

    assert window.mmcore is mmcore
    assert namespace["window"] is window
    assert namespace["acquire"] is window.acquire
    assert namespace["panels"].console is console
    assert namespace["panels"].mda is window.acquire.mda_widget
    assert "mdawidget" not in namespace


def test_panels_mda_follows_the_mda_layout(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    from pymmcore_gui.widgets._mda_widget import TopbarMemoryMDAWidget

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    panels = page.panels
    collapsible = panels.mda

    page._set_mda_kind(MdaKind.TOPBAR)

    assert isinstance(panels.mda, TopbarMemoryMDAWidget)
    assert panels.mda is page.mda_widget
    assert panels.mda is not collapsible


def test_panels_accessor_opens_a_panel_and_returns_its_widget(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    panels = page.panels

    assert dir(panels) == sorted(info.key for info in PANELS)
    assert page.panel_widget(PanelKey.STAGE_EXPLORER) is None

    explorer = panels.stage_explorer
    assert isinstance(explorer, ThemedStageExplorer)
    assert explorer is page.panel_widget(PanelKey.STAGE_EXPLORER)
    assert PanelKey.STAGE_EXPLORER in page.open_panels()
    assert page.panel_button(PanelKey.STAGE_EXPLORER).isChecked()
    assert "stage_explorer (open)" in repr(panels)

    # A closed panel reopens; reading an open one is a plain lookup.
    page.panel_button(PanelKey.STAGE_EXPLORER).setChecked(False)
    assert panels.stage_explorer is explorer
    assert PanelKey.STAGE_EXPLORER in page.open_panels()

    with pytest.raises(AttributeError, match="No panel 'not_a_panel'"):
        _ = panels.not_a_panel


def test_acquire_stage_explorer_is_a_lazy_toolbar_dock(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The toolbar opens one themed Stage Explorer in the right dock area."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    button = page.panel_button(PanelKey.STAGE_EXPLORER)
    assert not button.isChecked()
    assert not button.icon().isNull()
    assert page.panel_widget(PanelKey.STAGE_EXPLORER) is None

    button.click()
    explorer = page.panel_widget(PanelKey.STAGE_EXPLORER)
    dock = page.panel_dock(PanelKey.STAGE_EXPLORER)
    assert isinstance(explorer, ThemedStageExplorer)
    assert explorer._stage_poller.isRunning()
    assert dock is not None and not dock.isClosed()
    assert dock.widget() is explorer
    assert dock.windowTitle() == "Stage Explorer"
    assert button.isChecked()

    button.click()
    assert dock.isClosed()
    assert page.panel_widget(PanelKey.STAGE_EXPLORER) is explorer

    page.close()
    assert not explorer._stage_poller.isRunning()


def test_acquire_stages_panel_starts_empty(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """The Stages panel opens with no stage docks; Add lists every device."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    assert page.panel_widget(PanelKey.STAGES) is None
    # per-device flavor: the button defaults to XYZStageWidget (see StageKind)
    page._set_stage_kind(StageKind.PER_DEVICE)
    page.panel_button(PanelKey.STAGES).click()
    panel = page.panel_widget(PanelKey.STAGES)
    assert isinstance(panel, StagesPanel)
    assert panel._docks == {}
    assert not panel._empty_hint.isHidden()

    # test_config.cfg: one XY stage ("XY") and two Z stages ("Z", "Z1").
    menu = panel._build_add_menu()
    assert [a.text() for a in menu.actions()] == ["XY", "Z", "Z1"]


def test_acquire_stages_panel_add_and_remove_devices(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Adding stages opens independent docks; closing one frees it for re-adding."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page._set_stage_kind(StageKind.PER_DEVICE)
    page.panel_button(PanelKey.STAGES).click()
    panel = page.panel_widget(PanelKey.STAGES)
    assert isinstance(panel, StagesPanel)

    menu = panel._build_add_menu()
    next(a for a in menu.actions() if a.text() == "XY").trigger()
    assert panel._empty_hint.isHidden()
    xy_dock = panel._docks["XY"]
    xy_widget = xy_dock.widget()
    assert isinstance(xy_widget, StageWidget)
    assert xy_widget._device == "XY"
    assert not xy_dock.isClosed()

    # "XY" no longer offered; both Z stages still are.
    menu2 = panel._build_add_menu()
    assert [a.text() for a in menu2.actions()] == ["Z", "Z1"]

    # Adding a second, different device leaves the first untouched -- both
    # coexist, split into their own side-by-side column in the panel's own
    # nested dock area (not tabbed together).
    next(a for a in menu2.actions() if a.text() == "Z1").trigger()
    z1_dock = panel._docks["Z1"]
    assert isinstance(z1_dock.widget(), StageWidget)
    assert not xy_dock.isClosed()
    assert not z1_dock.isClosed()
    assert z1_dock.dockAreaWidget() is not xy_dock.dockAreaWidget()

    # Closing one (its own tab's X) removes it and frees the name to re-add.
    xy_dock.closeDockWidget()
    assert "XY" not in panel._docks
    menu3 = panel._build_add_menu()
    assert [a.text() for a in menu3.actions()] == ["XY", "Z"]
    assert panel._empty_hint.isHidden()  # Z1 is still open, hint not needed


def test_acquire_stages_panel_add_menu_disabled_when_nothing_left(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Once every loaded stage is open, the Add menu says so instead of being empty."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page._set_stage_kind(StageKind.PER_DEVICE)
    page.panel_button(PanelKey.STAGES).click()
    panel = page.panel_widget(PanelKey.STAGES)
    assert isinstance(panel, StagesPanel)

    for device in ("XY", "Z", "Z1"):
        panel._add_stage(device)

    menu = panel._build_add_menu()
    actions = menu.actions()
    assert len(actions) == 1
    assert actions[0].text() == "No stages available"
    assert not actions[0].isEnabled()


def test_stages_button_defaults_to_xyz_stage_widget(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A plain (left-)click on Stages opens XYZStageWidget, not the per-device panel."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    assert page._stage_kind == StageKind.XYZ

    page.panel_button(PanelKey.STAGES).click()
    widget = page.panel_widget(PanelKey.STAGES)
    assert isinstance(widget, XYZStageWidget)

    # its move/halt buttons are unstyled like every other themed button --
    # unlike StagesPanel, which does this itself per added device
    buttons = widget.findChildren(QAbstractButton)
    assert buttons
    assert all(btn.property("variant") == "subtle" for btn in buttons)


def test_stages_kind_converts_in_place_without_losing_the_dock(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Switching flavors swaps the docked content but keeps the same CDockWidget.

    So a conversion doesn't disturb wherever the user has the panel arranged
    (position, pin state, tab) -- only its content widget changes.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.panel_button(PanelKey.STAGES).click()
    dock = page.panel_dock(PanelKey.STAGES)
    assert isinstance(page.panel_widget(PanelKey.STAGES), XYZStageWidget)

    page._set_stage_kind(StageKind.PER_DEVICE)
    assert page.panel_dock(PanelKey.STAGES) is dock
    assert isinstance(page.panel_widget(PanelKey.STAGES), StagesPanel)
    inactive = page._stage_widgets[StageKind.XYZ]
    assert inactive.parentWidget() is page
    assert not inactive.isVisible()

    page._set_stage_kind(StageKind.XYZ)
    assert page.panel_dock(PanelKey.STAGES) is dock
    assert isinstance(page.panel_widget(PanelKey.STAGES), XYZStageWidget)

    # selecting the kind already active is a no-op, not a rebuild
    widget = page.panel_widget(PanelKey.STAGES)
    page._set_stage_kind(StageKind.XYZ)
    assert page.panel_widget(PanelKey.STAGES) is widget


def test_stages_kind_change_before_first_open_is_deferred(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Picking a kind before the panel has ever been opened just sets the default."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    assert page.panel_dock(PanelKey.STAGES) is None

    page._set_stage_kind(StageKind.PER_DEVICE)
    assert page.panel_dock(PanelKey.STAGES) is None  # nothing built yet

    page.panel_button(PanelKey.STAGES).click()
    assert isinstance(page.panel_widget(PanelKey.STAGES), StagesPanel)


def test_xyz_stage_widget_snap_checkbox_ensures_preview(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Checking XYZStageWidget's own Snap checkbox must create the lazy Preview.

    Regression test: ``_on_stage_widget_added`` was only ever wired for the
    per-device StagesPanel's ``stageWidgetAdded`` signal, which XYZStageWidget
    doesn't emit -- checking its Snap and moving the stage (without having
    snapped/gone live first) snapped into a Preview that didn't exist yet, so
    nothing was shown.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.panel_button(PanelKey.STAGES).click()
    widget = page.panel_widget(PanelKey.STAGES)
    assert isinstance(widget, XYZStageWidget)

    with patch.object(page._viewers, "ensure_preview") as ensure_preview:
        widget.snap_checkbox.setChecked(True)
    ensure_preview.assert_called_once()


def test_a_snap_after_an_acquisition_brings_the_preview_back_to_the_front(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Regression test: each run's viewer is tabbed over the Preview.

    So with "Snap" checked on a stage, moving it after a run snapped into a
    Preview hidden behind that run's viewer -- the image was there, but there
    was no sign of it.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.show()
    qtbot.waitExposed(page)
    page.panel_button(PanelKey.STAGES).click()
    stage = page.panel_widget(PanelKey.STAGES)
    assert isinstance(stage, XYZStageWidget)
    stage.snap_checkbox.setChecked(True)
    preview_dock = page._viewers._preview_dock
    assert preview_dock is not None
    assert preview_dock.isCurrentTab()

    # "memory" output is what the embedded MDA widget supplies, and is what
    # gives the run a viewer of its own to be tabbed over the Preview.
    sequence = useq.MDASequence(
        time_plan=useq.TIntervalLoops(interval=timedelta(0), loops=2)
    )
    with qtbot.waitSignal(mmcore.mda.events.sequenceFinished, timeout=10000):
        mmcore.run_mda(sequence, output="memory")
    qtbot.waitUntil(lambda: not preview_dock.isCurrentTab())

    mmcore.snapImage()  # as a stage move with Snap checked would
    qtbot.waitUntil(preview_dock.isCurrentTab)
    assert preview_dock.isVisible()


def test_a_routine_asked_to_show_its_images_gets_the_preview_and_gives_it_back(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """`show_images` is a deliberate "let me watch this", so the Preview comes up.

    And goes away again: what the user wants in front for the rest of the run
    is the acquisition, not the focus search.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.show()
    qtbot.waitExposed(page)
    viewers = page._viewers

    sequence = useq.MDASequence(
        time_plan=useq.TIntervalLoops(interval=timedelta(0), loops=2)
    )
    with qtbot.waitSignal(mmcore.mda.events.sequenceFinished, timeout=10000):
        mmcore.run_mda(sequence, output="memory")
    mda_dock = viewers._active_dock
    assert mda_dock is not None and mda_dock.isCurrentTab()

    watched = useq.MDAEvent(
        action=useq.SoftwareAutofocus(
            method="oughtafocus", settings={"show_images": True}
        )
    )
    viewers._on_event_started(watched)
    preview_dock = viewers._preview_dock
    assert preview_dock is not None  # opened for the occasion
    assert preview_dock.isCurrentTab()

    viewers._on_autofocus_finished(watched)
    assert mda_dock.isCurrentTab()

    # a routine that was not asked to show anything leaves the tabs alone
    quiet = useq.MDAEvent(action=useq.SoftwareAutofocus(method="oughtafocus"))
    viewers._on_event_started(quiet)
    assert mda_dock.isCurrentTab()

    # ... and `duo`, which carries a routine under each of its two steps
    duo = useq.MDAEvent(
        action=useq.SoftwareAutofocus(
            method="duo",
            settings={"second": {"method": "jaf", "settings": {"show_images": True}}},
        )
    )
    viewers._on_event_started(duo)
    assert preview_dock.isCurrentTab()

    # a cancel mid-search never reports, so the run ending restores the tab
    viewers._on_sequence_finished(sequence)
    assert mda_dock.isCurrentTab()


class _AutofocusPreview(QWidget):
    """Small Preview stand-in for autofocus/threading tests."""

    snapShown = Signal()
    snapRecorded = Signal(object)

    def __init__(self, mmcore: CMMCorePlus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._core = mmcore
        self._autofocus_running = False
        self.frames: list[np.ndarray] = []
        self.positions: list[float] = []
        mmcore.events.imageSnapped.connect(self._on_image_snapped)

    def _on_image_snapped(self) -> None:
        self.append(self._core.getImage())
        self.positions.append(self._core.getZPosition())

    def append(self, image: np.ndarray) -> None:
        self.frames.append(image)

    def set_autofocus_running(self, running: bool) -> None:
        self._autofocus_running = running

    def detach(self) -> None:
        self._core.events.imageSnapped.disconnect(self._on_image_snapped)


def test_fast_autofocus_images_open_the_preview_without_a_manual_preview(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frames snapped before the GUI handles eventStarted must not be lost."""
    monkeypatch.setattr(acquire_viewers_module, "NDVPreview", _AutofocusPreview)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    viewers = page._viewers
    assert viewers.preview is None

    event = useq.MDAEvent(
        action=useq.SoftwareAutofocus(
            method="oughtafocus", settings={"show_images": True}
        )
    )
    failed = AutofocusResult(
        kind="software",
        method="oughtafocus",
        focus_device=mmcore.getFocusDevice(),
        z_before=0,
        z_after=0,
        succeeded=False,
    )

    # Do the whole (deliberately tiny) routine while the GUI thread is blocked.
    # Previously, every snap was over before its queued eventStarted was handled.
    def _fast_autofocus() -> None:
        mmcore.mda.events.eventStarted.emit(event)
        mmcore.snapImage()
        mmcore.snapImage()
        mmcore.mda.events.autofocusFinished.emit(event, failed)

    worker = threading.Thread(target=_fast_autofocus)
    worker.start()
    worker.join()

    qtbot.waitUntil(
        lambda: (
            isinstance(viewers.preview, _AutofocusPreview)
            and len(viewers.preview.frames) == 2
        )
    )
    assert isinstance(viewers.preview, _AutofocusPreview)
    assert len(viewers.preview.frames) == 2
    assert not viewers.preview._autofocus_running


@pytest.mark.parametrize(
    ("method", "settings"),
    [
        ("oughtafocus", {"channel": "Cy5", "exposure_ms": 11, "show_images": True}),
        (
            "jaf",
            {
                "channel": "FITC",
                "fine_channel": "Cy5",
                "exposure_ms": 11,
                "show_images": True,
            },
        ),
        (
            "duo",
            {
                "second": {
                    "method": "jaf",
                    "settings": {
                        "channel": "FITC",
                        "fine_channel": "Cy5",
                        "exposure_ms": 11,
                        "show_images": True,
                    },
                }
            },
        ),
    ],
)
def test_successful_visible_autofocus_snaps_at_the_reported_position(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    settings: dict[str, Any],
) -> None:
    """The focused frame uses the final AF channel/exposure, then restores them."""
    monkeypatch.setattr(acquire_viewers_module, "NDVPreview", _AutofocusPreview)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    mmcore.setConfig("Channel", "DAPI")
    mmcore.setExposure(33)
    snapped_settings: list[tuple[str, float]] = []
    original_snap = mmcore.snapImage

    def record_snap() -> None:
        snapped_settings.append(
            (mmcore.getCurrentConfig("Channel"), mmcore.getExposure())
        )
        original_snap()

    monkeypatch.setattr(mmcore, "snapImage", record_snap)
    event = useq.MDAEvent(
        action=useq.SoftwareAutofocus(method=method, settings=settings)
    )
    z_after = mmcore.getZPosition()
    result = AutofocusResult(
        kind="software",
        method=method,
        focus_device=mmcore.getFocusDevice(),
        z_before=z_after - 1,
        z_after=z_after,
        succeeded=True,
    )

    mmcore.mda.events.eventStarted.emit(event)
    qtbot.waitUntil(lambda: page._viewers.preview is not None)
    preview = page._viewers.preview
    assert isinstance(preview, _AutofocusPreview)
    assert not preview.frames

    worker = threading.Thread(
        target=lambda: mmcore.mda.events.autofocusFinished.emit(event, result)
    )
    worker.start()
    worker.join()
    qtbot.waitUntil(lambda: len(preview.frames) == 1)
    assert preview.positions == [z_after]
    assert not preview._autofocus_running
    assert snapped_settings == [("Cy5", 11.0)]
    assert mmcore.getCurrentConfig("Channel") == "DAPI"
    assert mmcore.getExposure() == pytest.approx(33)


def test_autofocus_test_opens_preview_before_snapping(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The settings dialog's Test has no MDA events to open Preview for it."""
    monkeypatch.setattr(acquire_viewers_module, "NDVPreview", _AutofocusPreview)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    assert page._viewers.preview is None
    mmcore.setConfig("Channel", "DAPI")
    mmcore.setExposure(33)
    snapped_settings: list[tuple[str, float]] = []
    original_snap = mmcore.snapImage

    def record_snap() -> None:
        snapped_settings.append(
            (mmcore.getCurrentConfig("Channel"), mmcore.getExposure())
        )
        original_snap()

    monkeypatch.setattr(mmcore, "snapImage", record_snap)

    def run_method(
        core: CMMCorePlus, method: str, settings: dict[str, object], **_: object
    ) -> AutofocusResult:
        assert method == "oughtafocus"
        assert settings["show_images"] is True
        with capture_state(
            core,
            CaptureSettings(channel_group="Channel", channel="Cy5", exposure_ms=11),
        ):
            core.snapImage()
            core.snapImage()
        z = core.getZPosition()
        return AutofocusResult(
            kind="software",
            method=method,
            focus_device=core.getFocusDevice(),
            z_before=z,
            z_after=z,
            succeeded=True,
        )

    monkeypatch.setattr(acquire_viewers_module, "run_software_autofocus", run_method)
    runner = page._mda.af_axis._test_runner
    assert runner is not None
    results: list[AutofocusResult] = []
    worker = threading.Thread(
        target=lambda: results.append(
            runner(
                "oughtafocus",
                {
                    "show_images": True,
                    "channel_group": "Channel",
                    "channel": "Cy5",
                    "exposure_ms": 11,
                },
                lambda: False,
            )
        )
    )
    worker.start()
    qtbot.waitUntil(lambda: not worker.is_alive())
    worker.join()

    preview = page._viewers.preview
    assert isinstance(preview, _AutofocusPreview)
    qtbot.waitUntil(lambda: len(preview.frames) == 3)
    assert results[0].succeeded
    assert preview.positions[-1] == results[0].z_after
    assert snapped_settings == [("Cy5", 11.0)] * 3
    assert mmcore.getCurrentConfig("Channel") == "DAPI"
    assert mmcore.getExposure() == pytest.approx(33)


def test_per_device_stage_widget_snap_checkbox_still_ensures_preview(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The pre-existing per-device StageWidget wiring survives the XYZ addition."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page._set_stage_kind(StageKind.PER_DEVICE)
    page.panel_button(PanelKey.STAGES).click()
    panel = page.panel_widget(PanelKey.STAGES)
    assert isinstance(panel, StagesPanel)
    panel._add_stage("XY")
    stage_widget = panel._docks["XY"].widget()
    assert isinstance(stage_widget, StageWidget)

    with patch.object(page._viewers, "ensure_preview") as ensure_preview:
        stage_widget.snap_checkbox.setChecked(True)
    ensure_preview.assert_called_once()


def test_mda_lock_restricts_acquire_page_to_watching(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A running acquisition disables every control that steers the microscope."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.panel_button(PanelKey.STAGE_EXPLORER).click()
    page.panel_button(PanelKey.CONSOLE).click()
    explorer = page.panel_widget(PanelKey.STAGE_EXPLORER)
    assert isinstance(explorer, ThemedStageExplorer)
    console = page.panel_widget(PanelKey.CONSOLE)
    presets = page.panel_widget(PanelKey.PRESETS)
    assert console is not None
    assert presets is not None

    page.set_mda_lock(True)

    assert not page._snap_btn.isEnabled()
    assert not page._live_btn.isEnabled()
    assert not page._shutters.isEnabled()
    assert page._panel_bar.isEnabled()
    assert not page._preferences_btn.isEnabled()
    assert not presets.isEnabled()
    # The escape hatches stay usable, as does the MDA panel itself (which
    # disables its own editors but keeps Pause/Cancel live).
    assert console.isEnabled()
    assert page._mda.isEnabled()
    assert page._mda.control_btns.isEnabled()

    # Explorer: display only.
    toolbar = explorer.toolBar()
    assert toolbar.zoom_to_fit_action.isEnabled()
    assert toolbar.auto_zoom_to_fit_action.isEnabled()
    assert toolbar.clear_action.isEnabled()
    assert toolbar.poll_stage_action.isEnabled()
    assert toolbar.stop_scan_action.isEnabled()
    assert not toolbar.snap_action.isEnabled()
    assert not toolbar.scan_action.isEnabled()
    assert not toolbar.send_to_mda_action.isEnabled()
    assert not toolbar.delete_roi_action.isEnabled()
    assert not toolbar.roi_settings_action.isEnabled()

    page.set_mda_lock(False)

    assert page._snap_btn.isEnabled()
    assert page._preferences_btn.isEnabled()
    assert presets.isEnabled()
    assert toolbar.snap_action.isEnabled()
    assert toolbar.send_to_mda_action.isEnabled()


def test_mda_lock_keeps_panels_openable(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """Any panel can be closed and opened mid-run, locked like those already open."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    roi = page.panels.camera_roi

    page.set_mda_lock(True)
    page.panel_button(PanelKey.CAMERA_ROI).click()
    assert PanelKey.CAMERA_ROI not in page.open_panels()
    page.panel_button(PanelKey.CAMERA_ROI).click()
    assert PanelKey.CAMERA_ROI in page.open_panels()
    properties = page.panels.properties
    explorer = page.panels.stage_explorer
    assert isinstance(explorer, ThemedStageExplorer)
    assert not roi.isEnabled()
    assert not properties.isEnabled()
    assert explorer.isEnabled()
    assert not explorer.toolBar().snap_action.isEnabled()

    page.set_mda_lock(False)
    assert roi.isEnabled()
    assert properties.isEnabled()
    assert explorer.toolBar().snap_action.isEnabled()


def test_mda_lock_preserves_already_disabled_state(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Releasing the lock restores, rather than assumes, the prior enabled state."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    presets = page.panel_widget(PanelKey.PRESETS)
    assert presets is not None
    presets.setEnabled(False)

    page.set_mda_lock(True)
    page.set_mda_lock(False)

    assert not presets.isEnabled()


def test_mda_lock_ignores_stage_explorer_double_click(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Double-clicking the map must not move the stage mid-acquisition."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.panel_button(PanelKey.STAGE_EXPLORER).click()
    explorer = page.panel_widget(PanelKey.STAGE_EXPLORER)
    assert isinstance(explorer, ThemedStageExplorer)
    controller = Mock()
    explorer._stage_controller = controller
    event = cast("MouseEvent", SimpleNamespace(pos=(0, 0)))

    page.set_mda_lock(True)
    explorer._on_mouse_double_click(event)
    controller.move_absolute.assert_not_called()


def test_mda_lock_released_by_runner_polling(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """The lock can't outlive the run, even if ``sequenceFinished`` is missed.

    ``_sync_mda_state`` is the same safety net that recovers the MDA widget's
    own controls; this asserts the app-wide lock rides on it rather than on
    the signal alone.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    states: list[bool] = []
    page.mdaRunningChanged.connect(states.append)

    # Start, with no matching sequenceFinished arriving afterward.
    page._mda._on_sequence_started_in_gui()
    assert states == [True]
    assert not page._snap_btn.isEnabled()

    # The runner is (already) idle: the next poll tick lets go of everything.
    page._mda._sync_mda_state()
    assert states == [True, False]
    assert page._snap_btn.isEnabled()
    assert not page._mda._mda_state_timer.isActive()


def test_mda_lock_locks_other_main_window_modes(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A run confines the window to Acquire, whichever page it was started from."""
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    install_index = window._stack.indexOf(window._installation)
    hardware_index = window._stack.indexOf(window._hardware)
    config_index = window._stack.indexOf(window._configurations)
    acquire_index = window._stack.indexOf(window._acquire)
    window._mode_tabs._select(hardware_index)
    assert window._stack.currentWidget() is window._hardware

    window._acquire.set_mda_lock(True)

    assert window._stack.currentWidget() is window._acquire
    assert window._mode_tabs._tabs[acquire_index].active
    assert not window._mode_tabs._tabs[install_index].isEnabled()
    assert not window._mode_tabs._tabs[hardware_index].isEnabled()
    assert not window._mode_tabs._tabs[config_index].isEnabled()
    window._mode_tabs._select(hardware_index)
    assert window._stack.currentWidget() is window._acquire

    window._acquire.set_mda_lock(False)

    assert window._mode_tabs._tabs[install_index].isEnabled()
    assert window._mode_tabs._tabs[hardware_index].isEnabled()
    assert window._mode_tabs._tabs[config_index].isEnabled()


@contextmanager
def _pretend_runner_phase(phase: str) -> Iterator[None]:
    """Report *phase* from ``mmc.mda.status`` without running an acquisition."""
    status = SimpleNamespace(phase=SimpleNamespace(value=phase))
    with patch.object(MDARunner, "status", property(lambda _self: status)):
        yield


def _click(text: str) -> Callable[[QMessageBox], int]:
    """Answer the next ``QMessageBox.exec`` by clicking the button labelled *text*.

    ``QMessageBox`` connects every button's ``clicked`` itself, so clicking one
    sets ``clickedButton()`` exactly as a real interaction would -- without the
    dialog ever being shown.
    """

    def _exec(message: QMessageBox) -> int:
        labels = [button.text() for button in message.buttons()]
        for button in message.buttons():
            if button.text() == text:
                button.click()
                return 0
        raise AssertionError(f"no {text!r} button among {labels}")

    return _exec


def test_close_during_acquisition_can_be_declined(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """ "Keep acquiring" leaves both the run and the window alone."""
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    event = QCloseEvent()

    with (
        _pretend_runner_phase("acquiring"),
        patch.object(QMessageBox, "exec", return_value=0),
        patch.object(window._acquire, "cancel_acquisition") as cancel,
    ):
        window.closeEvent(event)

    assert not event.isAccepted()
    assert not cancel.called
    assert not window._close_pending


def test_close_during_acquisition_cancels_and_waits(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The close is deferred until the cancelled run has finished tearing down."""
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    event = QCloseEvent()

    with (
        _pretend_runner_phase("acquiring"),
        patch.object(QMessageBox, "exec", _click("Cancel acquisition and quit")),
        patch.object(window._acquire, "cancel_acquisition") as cancel,
    ):
        window.closeEvent(event)

    assert cancel.called
    # The window stays up while the writer finalizes ...
    assert not event.isAccepted()
    assert window._close_pending

    # ... and closes itself once the runner reports idle.
    with patch.object(MicroManagerGUI, "close") as close:
        window._acquire.set_mda_lock(True)
        window._acquire.set_mda_lock(False)
        qtbot.waitUntil(lambda: close.called)


def test_close_while_still_stopping_offers_a_force_quit(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A writer that never finishes must not trap the user in the app."""
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    window._close_pending = True

    with (
        _pretend_runner_phase("finishing"),
        patch.object(QMessageBox, "exec", return_value=0) as exec_,
    ):
        first = QCloseEvent()
        window.closeEvent(first)
        assert not first.isAccepted()  # "Keep waiting"
        assert exec_.called

    with (
        _pretend_runner_phase("finishing"),
        patch.object(QMessageBox, "exec", _click("Quit anyway")),
    ):
        second = QCloseEvent()
        window.closeEvent(second)

    assert second.isAccepted()
    assert not window._close_pending


def test_close_when_idle_asks_nothing_about_acquisitions(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    event = QCloseEvent()

    with patch.object(QMessageBox, "exec") as exec_:
        window.closeEvent(event)

    assert not exec_.called
    assert event.isAccepted()


def test_stage_explorer_sends_positions_to_mda(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Stage Explorer's Replace/Add choices update and reveal MDA Positions."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.panel_button(PanelKey.STAGE_EXPLORER).click()
    explorer = page.panel_widget(PanelKey.STAGE_EXPLORER)
    assert isinstance(explorer, ThemedStageExplorer)

    old = useq.Position(name="Old", x=1, y=2)
    page._mda.stage_positions.setValue([old])
    replacement = [
        useq.Position(name="Explorer 1", x=10, y=20),
        useq.Position(name="Explorer 2", x=30, y=40),
    ]
    explorer.sendToMDARequested.emit(replacement, True)
    assert page._mda.stage_positions.value(exclude_unchecked=False) == tuple(
        replacement
    )

    added = useq.Position(name="Explorer 3", x=50, y=60)
    explorer.sendToMDARequested.emit([added], False)
    assert page._mda.stage_positions.value(exclude_unchecked=False) == (
        *replacement,
        added,
    )
    section = page._mda._collapsible_tabs().section("p")
    assert section.checked
    assert section.expanded
    assert section.summary == "On · 3 positions"
    assert page.panel_button(PanelKey.MDA).isChecked()


def test_stage_explorer_marks_mda_positions(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """The Explorer's MDA position markers follow the docked MDA editor."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    # positions set before the Explorer exists are picked up when it opens
    page._mda.stage_positions.setValue(
        [useq.Position(x=1, y=2), useq.Position(x=3, y=4)]
    )
    page._mda.revealAxis("p")  # a flavor swap only carries the axes in use
    page.panel_button(PanelKey.STAGE_EXPLORER).click()
    explorer = page.panel_widget(PanelKey.STAGE_EXPLORER)
    assert isinstance(explorer, ThemedStageExplorer)
    explorer.show_mda_positions = True

    def marked() -> list[list[float]]:
        markers: Any = explorer._mda_marks.dots  # vispy internals, loosely typed
        if markers.parent is None:
            return []
        points: list[list[float]] = markers._data["a_position"][:, :2].tolist()
        return points

    assert marked() == [[1, 2], [3, 4]]

    page._mda.stage_positions.table().removeRow(0)
    assert marked() == [[3, 4]]

    # the other editor flavor carries the positions over and stays connected
    old = page._mda
    page._set_mda_kind(MdaKind.TOPBAR)
    assert page._mda is not old
    assert marked() == [[3, 4]]
    page._mda.stage_positions.setValue([useq.Position(x=5, y=6)])
    assert marked() == [[5, 6]]
    old.stage_positions.setValue([useq.Position(x=7, y=8)])  # unbound
    assert marked() == [[5, 6]]

    # a display toggle: still usable while an acquisition locks the Explorer
    explorer.setMdaLocked(True)
    assert explorer.toolBar().show_mda_positions_action.isEnabled()


def test_stage_explorer_highlights_selected_positions(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Positions selected in the MDA table are highlighted on the map."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page._mda.stage_positions.setValue(
        [useq.Position(x=1, y=2), useq.Position(x=3, y=4)]
    )
    page._mda.revealAxis("p")
    page.panel_button(PanelKey.STAGE_EXPLORER).click()
    explorer = page.panel_widget(PanelKey.STAGE_EXPLORER)
    assert isinstance(explorer, ThemedStageExplorer)
    explorer.show_mda_positions = True

    def highlighted() -> list[list[float]]:
        dots: Any = explorer._mda_highlight.dots  # vispy internals, loosely typed
        if dots.parent is None:
            return []
        points: list[list[float]] = dots._data["a_position"][:, :2].tolist()
        return points

    assert highlighted() == []
    page._mda.stage_positions.table().selectRow(1)
    assert highlighted() == [[3, 4]]

    page._mda.tab_wdg.setChecked(page._mda.stage_positions, False)
    assert highlighted() == []
    page._mda.tab_wdg.setChecked(page._mda.stage_positions, True)
    assert highlighted() == [[3, 4]]

    page._mda.stage_positions.table().clearSelection()
    assert highlighted() == []

    # the other editor flavor's table is connected instead
    page._set_mda_kind(MdaKind.TOPBAR)
    page._mda.stage_positions.table().selectRow(0)
    assert highlighted() == [[1, 2]]


@pytest.mark.parametrize("kind", [MdaKind.COLLAPSIBLE, MdaKind.TOPBAR])
def test_stage_explorer_hides_positions_of_unused_axis(
    mmcore: CMMCorePlus, qtbot: QtBot, kind: str
) -> None:
    """Positions are only marked while the MDA's Positions axis is checked."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page._set_mda_kind(kind)
    page._mda.stage_positions.setValue([useq.Position(x=1, y=2)])
    page._mda.revealAxis("p")
    page.panel_button(PanelKey.STAGE_EXPLORER).click()
    explorer = page.panel_widget(PanelKey.STAGE_EXPLORER)
    assert isinstance(explorer, ThemedStageExplorer)
    explorer.show_mda_positions = True
    markers: Any = explorer._mda_marks.dots  # vispy internals, loosely typed
    assert markers.parent is not None

    page._mda.tab_wdg.setChecked(page._mda.stage_positions, False)
    assert markers.parent is None
    page._mda.tab_wdg.setChecked(page._mda.stage_positions, True)
    assert markers.parent is not None


def test_acquire_panel_buttons_match_registry(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Every registry entry gets one icon-only, checkable toggle button."""
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    for info in PANELS:
        btn = page.panel_button(info.key)
        assert btn.isCheckable()
        assert btn.text() == ""
        assert not btn.icon().isNull()
        assert btn.toolTip() == info.tooltip
        assert btn.property("variant") == "subtle"

    for info in PANELS:
        assert page.panel_button(info.key).isChecked() == info.default_open

    # Only the default-open panels and the MDA build eagerly; the rest of the
    # registry stays lazy, matching the guarantee the other tests exercise.
    assert sorted(page._dock_manager.dockWidgetsMap()) == [
        "acquire_mda",
        "acquire_presets",
        "acquire_viewers",
    ]

    # The bar's contents (not its host) are what the registry contract
    # guarantees, so this test survives relocating it -- see
    # AcquirePage._place_panel_bar. This one assertion pins today's default
    # placement and is the only line to update if the bar moves.
    assert page._panel_bar.parent() is page.toolbar


def _widgets_dialog(page: AcquirePage, qtbot: QtBot) -> PreferencesDialog:
    """A fresh Preferences dialog, its Show Widgets checkboxes reflecting
    *page*'s current ``hidden_panels()`` (not shown/exec'd -- that would
    block the test)."""
    dlg = PreferencesDialog(page)
    qtbot.addWidget(dlg)
    return dlg


def _toggle_widget_checkbox(
    page: AcquirePage, qtbot: QtBot, key: str, checked: bool
) -> None:
    """Check/uncheck one Show Widgets entry, as a click would."""
    _widgets_dialog(page, qtbot)._widget_checkboxes[key].setChecked(checked)


def test_preferences_show_widgets_lists_hideable_panels(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Show Widgets offers every panel, the MDA included."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    checkboxes = _widgets_dialog(page, qtbot)._widget_checkboxes
    assert list(checkboxes) == [info.key for info in PANELS]
    # Everything starts visible, so every entry starts checked.
    assert all(cb.isChecked() for cb in checkboxes.values())
    assert PanelKey.MDA in checkboxes
    assert not page.hidden_panels()


def test_preferences_dialog_survives_a_style_change_while_building(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A theme change reaching the dialog before its buttons exist is harmless."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    build = PreferencesDialog._build_memory_group

    def _build_memory_group(self: PreferencesDialog) -> QGroupBox:
        QApplication.sendEvent(self, QEvent(QEvent.Type.StyleChange))
        return build(self)

    monkeypatch.setattr(PreferencesDialog, "_build_memory_group", _build_memory_group)
    dlg = _widgets_dialog(page, qtbot)
    assert not dlg._apply_btn.icon().isNull()


def test_preferences_show_widgets_hides_button_and_closes_panel(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Unchecking a panel in Show Widgets removes its button and closes its dock."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    page.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    presets_dock = page.panel_dock(PanelKey.PRESETS)
    assert presets_dock is not None and not presets_dock.isClosed()

    _toggle_widget_checkbox(page, qtbot, PanelKey.PRESETS, False)
    assert page.panel_button(PanelKey.PRESETS).isHidden()
    assert presets_dock.isClosed()
    assert page.hidden_panels() == {PanelKey.PRESETS}
    assert PanelKey.PRESETS not in page.open_panels()
    # The widget is kept alive, same as a plain close/reopen.
    assert page.panel_widget(PanelKey.PRESETS) is not None

    # Re-checking brings the button back *and* re-opens the panel, since it
    # was open at the moment it got hidden.
    _toggle_widget_checkbox(page, qtbot, PanelKey.PRESETS, True)
    assert not page.panel_button(PanelKey.PRESETS).isHidden()
    assert not presets_dock.isClosed()
    assert page.hidden_panels() == set()


def test_preferences_show_widgets_recheck_stays_closed_if_it_was(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A panel that was already closed when hidden stays closed when re-shown.

    Only a panel that was *open* the moment it got hidden reopens when its
    checkbox is checked again -- one that was already closed (or never
    built at all) just gets its button back, matching one that was never
    hidden in the first place.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    assert page.panel_dock(PanelKey.CONSOLE) is None  # never opened

    _toggle_widget_checkbox(page, qtbot, PanelKey.CONSOLE, False)
    assert page.panel_button(PanelKey.CONSOLE).isHidden()

    _toggle_widget_checkbox(page, qtbot, PanelKey.CONSOLE, True)
    assert not page.panel_button(PanelKey.CONSOLE).isHidden()
    assert PanelKey.CONSOLE not in page.open_panels()
    # Laziness is preserved: showing the button never builds the panel.
    assert page.panel_widget(PanelKey.CONSOLE) is None


def test_acquire_set_panel_visible_hides_and_restores_mda(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The MDA panel can be hidden like any other, and comes back open."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    button = page.panel_button(PanelKey.MDA)
    assert not button.isChecked()  # closed by default
    button.click()

    page.set_panel_visible(PanelKey.MDA, False)
    assert button.isHidden()
    assert not button.isChecked()
    assert PanelKey.MDA in page.hidden_panels()

    page.set_panel_visible(PanelKey.MDA, True)
    assert not button.isHidden()
    assert button.isChecked()
    assert PanelKey.MDA not in page.hidden_panels()


def test_acquire_apply_hidden_panels_round_trips(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """apply_hidden_panels() is the inverse of hidden_panels(), incl. unknown keys."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    page.apply_hidden_panels({PanelKey.CONSOLE, PanelKey.EXCEPTION_LOG})
    assert page.hidden_panels() == {PanelKey.CONSOLE, PanelKey.EXCEPTION_LOG}
    assert page.panel_button(PanelKey.CONSOLE).isHidden()
    assert not page.panel_button(PanelKey.PRESETS).isHidden()
    # Hiding a never-opened panel must not build it (laziness is preserved).
    assert page.panel_widget(PanelKey.CONSOLE) is None

    # A key from a newer/older release is ignored rather than raising.
    page.apply_hidden_panels({PanelKey.CONSOLE, "not_a_registered_panel"})
    assert page.hidden_panels() == {PanelKey.CONSOLE}


def test_acquire_apply_hidden_panels_never_opens_panels(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Showing a button must not open its panel -- only Show Widgets does that.

    Regression test: ``apply_hidden_panels`` used to route through
    ``set_panel_visible``, whose "re-adding a button opens its panel"
    behaviour is right for an interactive checkbox click but catastrophic on
    the restore path -- it force-opened *every* registered panel on launch,
    eagerly building all of them and burying the MDA dock.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    page.apply_hidden_panels(set())

    assert page.open_panels() == {PanelKey.PRESETS}
    assert sorted(page._dock_manager.dockWidgetsMap()) == [
        "acquire_mda",
        "acquire_presets",
        "acquire_viewers",
    ]
    for info in PANELS:
        assert not page.panel_button(info.key).isHidden()
        if not info.default_open and info.key != PanelKey.MDA:
            assert page.panel_widget(info.key) is None


def test_acquire_docked_panels_are_reparented_not_windows(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Docking reparents every panel widget, clearing any standalone window flags.

    ``PropertyBrowser`` is a QDialog upstream. ``dock.setWidget()`` reparents
    it, and ``QWidget.setParent()`` clears window flags -- this must keep
    working *without* a pre-emptive ``setWindowFlags()`` call, which Qt
    documents as hiding the widget.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 900)
    page.show()
    qtbot.waitExposed(page)

    for key in (PanelKey.PROPERTIES, PanelKey.EXCEPTION_LOG):
        page.panel_button(key).click()
        widget = page.panel_widget(key)
        dock = page.panel_dock(key)
        assert widget is not None and dock is not None
        assert not widget.isWindow()
        assert widget.parent() is not None
        assert not dock.isClosed()

    # The MDA panel must actually be on screen once opened.
    page.panel_button(PanelKey.MDA).click()
    assert page._mda.isVisible()


def test_acquire_new_panels_go_to_tools_column_and_tab_together(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A panel opened for the first time lands in the tools column, tabbed.

    The first one creates the tools column; every subsequent one tabs into
    that same column rather than spawning a second one beside it. MDA is the
    only panel placed elsewhere (right).
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    side_keys = [i.key for i in PANELS if i.key != PanelKey.MDA]
    page.panel_button(side_keys[0]).click()
    tools_area = page._tools_dock_area
    assert tools_area is not None
    assert tools_area is not page._central_dock_area
    assert page._mda_dock.dockAreaWidget() is not tools_area

    for key in side_keys[1:]:
        page.panel_button(key).click()
        dock = page.panel_dock(key)
        assert dock is not None
        assert dock.dockAreaWidget() is tools_area, f"{key} did not tab into the column"

    assert tools_area.dockWidgetsCount() == len(side_keys)


def test_acquire_tools_column_survives_being_emptied(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """After the tools column is emptied, the next new panel rebuilds it.

    ADS destroys a dock area once its last dock leaves, so the cached
    ``_tools_dock_area`` can end up wrapping a deleted C++ object. Docking
    *into* that would crash instead of tabbing, hence ``_resolve_tools_dock_area``.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    page.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    assert page._tools_dock_area is not None
    page.panel_button(PanelKey.PRESETS).setChecked(
        True
    )  # default-open already  # close it again

    # Must not raise, and must give the new panel a usable tools column.
    page.panel_button(PanelKey.EXCEPTION_LOG).click()
    log_dock = page.panel_dock(PanelKey.EXCEPTION_LOG)
    assert log_dock is not None and not log_dock.isClosed()
    area = log_dock.dockAreaWidget()
    assert area is not None
    assert area is not page._central_dock_area
    assert page._mda_dock.dockAreaWidget() is not area


def test_acquire_reset_layout_restores_defaults(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Reset Layout re-opens only the defaults, un-hides buttons, re-pins widths."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 900)
    page.setMinimumWidth(1400)
    page.show()
    qtbot.waitExposed(page)
    qtbot.waitUntil(lambda: page._mda_width_locked_at_real_size, timeout=10000)

    # Groups and Presets is the only default; open others and
    # hide a button to get somewhere a reset has to undo.
    page.panel_button(PanelKey.MDA).click()
    page.panel_button(PanelKey.EXCEPTION_LOG).click()
    page.apply_hidden_panels({PanelKey.CONSOLE})
    assert page.open_panels() == {
        PanelKey.MDA,
        PanelKey.PRESETS,
        PanelKey.EXCEPTION_LOG,
    }
    assert page.hidden_panels() == {PanelKey.CONSOLE}

    with qtbot.waitSignal(page.layoutReset):
        page.reset_layout()

    assert page.open_panels() == {PanelKey.PRESETS}
    assert page.hidden_panels() == set()
    for info in PANELS:
        assert not page.panel_button(info.key).isHidden()
    # Widgets survive, exactly as a normal close/reopen does.
    assert page.panel_widget(PanelKey.PRESETS) is not None

    page.panel_button(PanelKey.MDA).click()
    mda_area = page._mda_dock.dockAreaWidget()
    assert mda_area is not None
    assert mda_area.width() == _MDA_DOCK_WIDTH


def test_acquire_mda_starts_closed_and_opens_on_the_right(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The built-in layout hides the MDA; its button opens it at its real width.

    Its column has never been laid out at that point, so it would otherwise open
    as a sliver and be locked there. Waiting for it must not hold up the initial
    settle either: every retry re-pins the columns, undoing the user's drags.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 900)
    page.setMinimumWidth(1400)
    page.show()
    qtbot.waitExposed(page)
    qtbot.waitUntil(lambda: page._mda_width_locked_at_real_size, timeout=10000)
    assert not page._width_settle_timer.isActive()
    assert page._mda_dock.isClosed()

    tools_area = page._tools_dock_area
    assert tools_area is not None
    tools_width = tools_area.width()

    page.panel_button(PanelKey.MDA).click()

    assert page._mda_is_home()
    assert page._mda.isVisible()
    mda_area = page._mda_dock.dockAreaWidget()
    assert mda_area is not None
    assert mda_area.width() == _MDA_DOCK_WIDTH
    assert mda_area.minimumWidth() == mda_area.maximumWidth() == _MDA_DOCK_WIDTH
    assert tools_area.width() == tools_width


def test_acquire_mda_opens_at_its_width_after_restoring_a_layout_without_it(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A layout saved with the MDA closed -- the usual relaunch -- can still open it."""
    page_a = AcquirePage(mmcore)
    qtbot.addWidget(page_a)
    saved = page_a.current_layout()
    assert saved.panels == {PanelKey.PRESETS}

    page_b = AcquirePage(mmcore)
    qtbot.addWidget(page_b)
    page_b.resize(1400, 900)
    assert page_b.restore_layout(saved.dock_state, saved.panels)
    page_b.show()
    qtbot.waitExposed(page_b)
    qtbot.waitUntil(lambda: page_b._mda_width_locked_at_real_size, timeout=10000)
    assert page_b._mda_dock.isClosed()

    page_b.panel_button(PanelKey.MDA).click()

    mda_area = page_b._mda_dock.dockAreaWidget()
    assert mda_area is not None
    assert mda_area.width() == _MDA_DOCK_WIDTH
    assert mda_area.minimumWidth() == mda_area.maximumWidth() == _MDA_DOCK_WIDTH


def test_acquire_reset_layout_does_not_reopen_a_closed_autohidden_panel(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A panel closed while still pinned to the auto-hide sidebar must stay
    closed after a reset.

    Regression test: pinning a panel to the sidebar leaves it with
    ``isAutoHide() == True`` even once it's later closed (e.g. by switching
    to a layout that doesn't include it). ``reset_layout`` un-pins any
    auto-hidden dock via ``setAutoHide(False)`` -- but that call re-docks the
    widget into a normal area as a side effect, which makes it visible again.
    The very next line, ``button.setChecked(info.default_open)``, is a
    no-op when the button was already unchecked, so nothing then closes the
    dock the un-pin just silently reopened.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    page.panel_button(PanelKey.EXCEPTION_LOG).setChecked(True)
    dock = page.panel_dock(PanelKey.EXCEPTION_LOG)
    assert dock is not None
    dock.setAutoHide(True, SideBarLocation.SideBarRight)
    assert not dock.isClosed()

    # Close it the way switching to a layout that doesn't include it would.
    page.panel_button(PanelKey.EXCEPTION_LOG).setChecked(False)
    assert dock.isClosed()
    assert dock.isAutoHide()  # still homed to the sidebar, just closed there

    page.reset_layout()

    assert dock.isClosed()
    assert PanelKey.EXCEPTION_LOG not in page.open_panels()


def test_acquire_select_default_layout_reaches_reset(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Selecting "Default" from Preferences' Layout list reaches reset_layout.

    Deliberately exercises reset via a *hidden button* rather than an open
    panel: this is a wiring test, and hiding a never-opened panel builds no
    dock, so nothing here empties a dock area -- the ADS operation that is
    fatal under the offscreen test platform (see ``_configure_ads``). The
    behavioural coverage lives in the reset tests above.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.apply_hidden_panels({PanelKey.CONSOLE})
    assert page.panel_button(PanelKey.CONSOLE).isHidden()

    with qtbot.waitSignal(page.layoutReset):
        page.select_layout(DEFAULT_LAYOUT_NAME)

    assert not page.panel_button(PanelKey.CONSOLE).isHidden()
    assert page.panel_widget(PanelKey.CONSOLE) is None  # still never built
    assert page.open_panels() == {PanelKey.PRESETS}


def test_selecting_default_keeps_last_session_in_the_layout_list(
    mmcore: CMMCorePlus, qtbot: QtBot, settings: Settings
) -> None:
    """ "Last session" must not disappear from Preferences' Layout list the
    moment "Default" is clicked.

    Regression test: ``MicroManagerGUI._on_acquire_layout_reset`` used to wipe
    "Last session" to an empty ``AcquireLayout()`` so a crash right after a
    reset couldn't resurrect the pre-reset arrangement on next launch. That
    made the row disappear from the list immediately, which reads as data
    loss even though nothing else was affected. Snapshotting the just-reset
    arrangement instead (rather than clearing it) keeps the row present and
    still protects against the same crash, since what's stored is always the
    freshly-reset state, never stale.
    """
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)

    window._acquire.panel_button(PanelKey.EXCEPTION_LOG).setChecked(True)
    window._save_state()
    assert LAST_SESSION_LAYOUT_NAME in available_layouts()

    with qtbot.waitSignal(window._acquire.layoutReset):
        window._acquire.reset_layout()

    assert LAST_SESSION_LAYOUT_NAME in available_layouts()
    assert settings.modern_window.has_last_session_layout


def test_acquire_reset_layout_after_restore_repins_default_widths(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A reset supersedes a restored layout, so the canonical widths come back."""
    page_a = AcquirePage(mmcore)
    qtbot.addWidget(page_a)
    page_a.resize(1400, 900)
    page_a.setMinimumWidth(1400)
    page_a.panel_button(PanelKey.MDA).click()
    page_a.show()
    qtbot.waitExposed(page_a)
    qtbot.waitUntil(lambda: page_a._mda_width_locked_at_real_size, timeout=10000)

    mda_area = page_a._mda_dock.dockAreaWidget()
    assert mda_area is not None
    handle = next(h for h, a in page_a._width_locked_areas.items() if a is mda_area)
    qtbot.mousePress(handle, Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    page_a._dock_manager.setSplitterSizes(
        mda_area, _resized_splitter_sizes(page_a, mda_area, 500)
    )
    qtbot.mouseRelease(handle, Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    _park_real_cursor_away()
    saved = page_a.current_layout()
    state, keys = saved.dock_state, saved.panels
    assert state is not None

    page_b = AcquirePage(mmcore)
    qtbot.addWidget(page_b)
    page_b.resize(1400, 900)
    page_b.setMinimumWidth(1400)
    assert page_b.restore_layout(state, keys)
    page_b.show()
    qtbot.waitExposed(page_b)
    qtbot.waitUntil(lambda: page_b._mda_width_locked_at_real_size, timeout=10000)
    assert page_b._layout_restored

    page_b.reset_layout()
    assert not page_b._layout_restored
    page_b.panel_button(PanelKey.MDA).click()
    mda_area_b = page_b._mda_dock.dockAreaWidget()
    assert mda_area_b is not None
    assert mda_area_b.width() == _MDA_DOCK_WIDTH


def _open_camera_roi(page: AcquirePage) -> CameraRoiWidget:
    """Open the Camera ROI panel and return its editor."""
    page.panel_button(PanelKey.CAMERA_ROI).click()
    widget = page._camera_roi_widget()
    assert widget is not None
    return widget


def test_camera_roi_dock_cannot_compress_its_controls(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 1000)
    editor = _open_camera_roi(page)
    dock = page.panel_dock(PanelKey.CAMERA_ROI)
    assert dock is not None
    page.panel_button(PanelKey.CHANNELS).click()
    channels = page.panel_dock(PanelKey.CHANNELS)
    assert channels is not None
    page._dock_manager.addDockWidget(
        DockWidgetArea.TopDockWidgetArea, dock, channels.dockAreaWidget()
    )
    page.show()
    qtbot.waitExposed(page)
    area = dock.dockAreaWidget()
    assert area is not None
    splitter = area.parentWidget()
    assert isinstance(splitter, QSplitter)

    for zoom in (1.0, 1.5, 0.8, 1.0):
        set_zoom(zoom)
        dock.setContentsMargins(0, 2, 0, 2)
        QApplication.processEvents()
        sizes = splitter.sizes()
        sizes[splitter.indexOf(area)] = 1
        splitter.setSizes(sizes)
        QApplication.processEvents()
        assert editor.height() >= editor.minimumSizeHint().height()
        assert editor.geometry().bottom() < dock.height()
        assert dock.geometry().bottom() < area.height()
        for control in (
            editor.start_x,
            editor.start_y,
            editor.roi_width,
            editor.roi_height,
        ):
            assert control.height() >= control.minimumSizeHint().height()


def test_acquire_camera_roi_is_a_panel_and_exception_log_panel_opens(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Camera ROI is a standalone panel; the exception log remains one too."""
    from pymmcore_gui.widgets._exception_log import ExceptionLog

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    # It is a live camera control now, not part of the MDA editor.
    assert not hasattr(page._mda, "camera_roi")
    assert PanelKey.CAMERA_ROI in page._panels

    editor = _open_camera_roi(page)
    assert isinstance(editor, CameraRoiWidget)
    assert editor.select_roi_btn.isVisibleTo(editor)
    assert not editor.snap_checkbox.isHidden()
    assert editor.snap_checkbox.isChecked()
    select_rgb = _icon_avg_rgb(editor.select_roi_btn.icon(), QSize(24, 24))
    crop_rgb = _icon_avg_rgb(editor.crop_btn.icon(), QSize(24, 24))
    assert select_rgb is not None and crop_rgb is not None
    assert all(abs(a - b) < 4 for a, b in zip(select_rgb, crop_rgb, strict=True))

    page.panel_button(PanelKey.EXCEPTION_LOG).click()
    log_widget = page.panel_widget(PanelKey.EXCEPTION_LOG)
    log_dock = page.panel_dock(PanelKey.EXCEPTION_LOG)
    assert isinstance(log_widget, ExceptionLog)
    assert log_dock is not None and not log_dock.isClosed()
    # Every registry panel must be a plain docked child.
    assert not log_widget.isWindow()

    assert log_dock.dockAreaWidget() is not page._mda_dock.dockAreaWidget()


def test_camera_roi_preset_restarts_live_toolbar(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    editor = _open_camera_roi(page)
    # Auto Snap's live stop/snap/restart order is covered upstream. Keep this
    # toolbar-state check headless; showing the full ADS window requires a real
    # macOS screen/graphics context.
    editor.snap_checkbox.setChecked(False)

    mmcore.startContinuousSequenceAcquisition()
    assert page._live_btn.isChecked()
    assert page._live_btn.toolTip() == "Stop"

    try:
        editor.camera_roi_combo.setCurrentText("64 x 64")

        assert not mmcore.isSequenceRunning()
        assert not page._live_btn.isChecked()
        assert page._live_btn.toolTip() == "Live"
        qtbot.waitUntil(mmcore.isSequenceRunning)
        qtbot.waitUntil(page._live_btn.isChecked)
        assert page._live_btn.toolTip() == "Stop"
    finally:
        if mmcore.isSequenceRunning():
            mmcore.stopSequenceAcquisition()


def test_camera_roi_auto_snap_creates_preview_before_snap(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    editor = _open_camera_roi(page)
    assert editor.snap_checkbox.isChecked()
    assert page._viewers.preview is None

    operations: list[str] = []
    monkeypatch.setattr(editor.snap_checkbox, "isVisible", lambda: True)
    monkeypatch.setattr(
        page._viewers, "ensure_preview", lambda: operations.append("preview")
    )
    mmcore.events.imageSnapped.connect(lambda: operations.append("snap"))

    editor.camera_roi_combo.setCurrentText("64 x 64")

    assert operations == ["preview", "snap"]


def test_camera_roi_live_view_sync_is_bidirectional(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    editor = _open_camera_roi(page)
    planned = {
        "camera": "Camera",
        "x": 20,
        "y": 30,
        "width": 200,
        "height": 160,
    }
    editor.setRoiValue(planned)

    try:
        editor.select_roi_btn.click()
        qtbot.waitUntil(mmcore.isSequenceRunning, timeout=2_000)
        assert page._roi_sync.active
        assert tuple(mmcore.getROI("Camera")) == (0, 0, 512, 512)
        preview = page._viewers.preview
        assert preview is not None
        viewer = preview.viewer
        assert viewer.roi is not None
        assert viewer.roi.bounding_box == ((20.0, 30.0), (220.0, 190.0))
        assert not viewer.roi_selection_active()
        assert viewer.existing_roi_editing_active()
        assert viewer.roi_visual_visible()
        assert viewer.roi_visual_selected()

        # Viewer coordinates are normalized to integer camera pixels and only edit
        # the plan; hardware remains full-frame throughout the selection session.
        viewer.roi.bounding_box = ((10.2, 12.8), (111.1, 99.2))
        assert editor.roiValue() == {
            "camera": "Camera",
            "x": 10,
            "y": 12,
            "width": 102,
            "height": 88,
        }
        assert tuple(mmcore.getROI("Camera")) == (0, 0, 512, 512)

        typed = {
            "camera": "Camera",
            "x": 40,
            "y": 50,
            "width": 120,
            "height": 100,
        }
        editor.setRoiValue(typed)
        assert viewer.roi.bounding_box == ((40.0, 50.0), (160.0, 150.0))

        # Leaving the MDA selection session stops live and removes its overlay.
        editor.select_roi_btn.click()
        assert not page._roi_sync.active
        qtbot.waitUntil(lambda: not mmcore.isSequenceRunning(), timeout=2_000)
        assert viewer.roi is None
        assert not viewer.roi_selection_active()

        # ndv's own ROI button remains local: it must not start live or opt the
        # camera ROI editor into a selection session. Drawing only copies the
        # ROI into the editor as a Custom ROI plan.
        # Exercise the actual ndv toolbar control, not only its controller API:
        # this is the path a user takes when drawing a ROI in the preview.
        roi_button = viewer.widget().add_roi_btn
        roi_button.click()
        assert roi_button.isChecked()
        assert not page._roi_sync.active
        assert not mmcore.isSequenceRunning()
        assert viewer.roi is not None
        viewer.roi.bounding_box = ((5.2, 7.8), (105.1, 87.4))
        assert editor.roiValue() == {
            "camera": "Camera",
            "x": 5,
            "y": 7,
            "width": 101,
            "height": 81,
        }
        assert editor.camera_roi_combo.currentText() == "Custom ROI"
        assert not page._roi_sync.active
        assert not mmcore.isSequenceRunning()
        roi_button.click()
        assert not roi_button.isChecked()

        # Only the editor's own action starts a coordinated selection session.
        editor.select_roi_btn.click()
        qtbot.waitUntil(mmcore.isSequenceRunning, timeout=2_000)
        assert page._roi_sync.active
        assert viewer.roi is not None
        assert viewer.roi_visual_visible()
        assert viewer.roi_visual_selected()

        # Cropping is "I'm done adjusting, apply this" -- live is left
        # stopped afterward rather than resumed automatically.
        editor.crop_btn.click()
        assert tuple(mmcore.getROI("Camera")) == (5, 7, 101, 81)
        assert not page._roi_sync.active
        assert not mmcore.isSequenceRunning()
        assert not page._live_btn.isChecked()
    finally:
        if mmcore.isSequenceRunning():
            mmcore.stopSequenceAcquisition()


def test_camera_roi_session_configures_ndv_before_roi_and_stops_live(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression coverage that does not require constructing a GPU canvas."""

    class FakeSignal:
        def __init__(self) -> None:
            self.callbacks: list[object] = []

        def connect(self, callback: object) -> None:
            self.callbacks.append(callback)

        def disconnect(self, callback: object) -> None:
            self.callbacks.remove(callback)

        def emit(self, *args: object) -> None:
            for callback in list(self.callbacks):
                callback(*args)  # type: ignore[operator]

    class FakeRoi:
        def __init__(
            self, bbox: tuple[tuple[float, float], tuple[float, float]]
        ) -> None:
            self._bounding_box = bbox
            self.visible = True
            self.events = SimpleNamespace(bounding_box=FakeSignal())

        @property
        def bounding_box(self) -> tuple[tuple[float, float], tuple[float, float]]:
            return self._bounding_box

        @bounding_box.setter
        def bounding_box(
            self, value: tuple[tuple[float, float], tuple[float, float]]
        ) -> None:
            self._bounding_box = value
            self.events.bounding_box.emit(value)

    class FakeViewer:
        def __init__(self) -> None:
            self.operations: list[str] = []
            self._roi: FakeRoi | None = None
            self._mode_active = False
            self._mode_changed = FakeSignal()
            self._existing_edit_active = False
            self.visual_selected = False

        @property
        def roi(self) -> FakeRoi | None:
            return self._roi

        @roi.setter
        def roi(
            self,
            value: tuple[tuple[float, float], tuple[float, float]] | None,
        ) -> None:
            self.operations.append("roi")
            self._roi = None if value is None else FakeRoi(value)

        def set_roi_selection_active(self, active: bool) -> None:
            self.operations.append(f"mode:{active}")
            self._mode_active = active
            self._mode_changed.emit(active)

        def roi_selection_active(self) -> bool:
            return self._mode_active

        def set_roi_visual_selected(self, selected: bool) -> None:
            self.visual_selected = selected

        def set_existing_roi_editing_active(self, active: bool) -> None:
            self.operations.append(f"edit:{active}")
            self._existing_edit_active = active
            self._mode_active = False
            self.visual_selected = active

        def clear_roi(self) -> None:
            self.roi = None

        def connect_roi_selection_changed(self, callback: object) -> None:
            self._mode_changed.connect(callback)

        def disconnect_roi_selection_changed(self, callback: object) -> None:
            self._mode_changed.disconnect(callback)

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    viewer = FakeViewer()
    preview = SimpleNamespace(viewer=viewer)
    monkeypatch.setattr(page._viewers, "ensure_preview", lambda: preview)
    monkeypatch.setattr(
        page._live_btn,
        "ensure_live",
        mmcore.startContinuousSequenceAcquisition,
    )

    editor = _open_camera_roi(page)
    editor.setRoiValue(
        {"camera": "Camera", "x": 20, "y": 30, "width": 200, "height": 160}
    )
    editor.select_roi_btn.click()

    assert viewer.operations[:2] == ["roi", "edit:True"]
    assert viewer.roi is not None
    assert viewer.roi.bounding_box == ((20, 30), (220, 190))
    assert viewer.visual_selected
    assert mmcore.isSequenceRunning()

    viewer.roi.bounding_box = ((30.25, 40.75), (230.25, 200.75))
    assert editor.roiValue() == {
        "camera": "Camera",
        "x": 30,
        "y": 40,
        "width": 200,
        "height": 160,
    }
    assert viewer.roi.bounding_box == ((30.25, 40.75), (230.25, 200.75))

    editor.select_roi_btn.click()

    assert not page._roi_sync.active
    assert viewer.roi is None
    assert not viewer.roi_selection_active()
    assert not mmcore.isSequenceRunning()

    # A standalone ndv ROI remains standalone. It updates only the editor
    # coordinates/mode, preserving live state.
    viewer.roi = ((0, 0), (1, 1))
    viewer.set_roi_selection_active(True)
    # Explicit annotation: pyright narrows `viewer.roi` to the tuple literal
    # just assigned above rather than the property's actual `FakeRoi | None`
    # getter type, so a bare `assert viewer.roi is not None` doesn't stick.
    roi: FakeRoi | None = viewer.roi
    assert roi is not None
    roi.bounding_box = ((5.2, 7.8), (105.1, 87.4))

    assert editor.roiValue() == {
        "camera": "Camera",
        "x": 5,
        "y": 7,
        "width": 101,
        "height": 81,
    }
    assert editor.camera_roi_combo.currentText() == "Custom ROI"
    assert not page._roi_sync.active
    assert not mmcore.isSequenceRunning()

    # Translating both edges by the same fractional delta must preserve size;
    # independently flooring/ceiling them used to grow each dimension by one.
    roi.bounding_box = ((20.25, 22.75), (120.15, 102.35))
    assert editor.roiValue() == {
        "camera": "Camera",
        "x": 20,
        "y": 22,
        "width": 101,
        "height": 81,
    }
    roi.bounding_box = ((30.6, 32.4), (130.5, 112.0))
    assert editor.roiValue()["width"] == 101
    assert editor.roiValue()["height"] == 81

    # Acquired MDA viewers use the same passive one-way synchronization.
    mda_viewer = FakeViewer()
    page._viewers.mdaViewerCreated.emit(mda_viewer)
    mda_viewer.roi = ((0, 0), (1, 1))
    mda_viewer.set_roi_selection_active(True)
    mda_roi: FakeRoi | None = mda_viewer.roi
    assert mda_roi is not None
    mda_roi.bounding_box = ((25.4, 30.1), (125.2, 90.9))

    assert editor.roiValue() == {
        "camera": "Camera",
        "x": 25,
        "y": 30,
        "width": 101,
        "height": 61,
    }
    assert editor.camera_roi_combo.currentText() == "Custom ROI"
    assert not mmcore.isSequenceRunning()

    page._viewers.mdaViewerClosed.emit(mda_viewer)

    # Arming the ROI tool without dragging leaves a zero-area ROI whose handle
    # markers hold no data. Starting a session must drop it before the
    # full-frame snap rebuilds the data model -- ndv recomputes the scene's
    # bounds there, and vispy raises on an empty markers visual.
    assert not page._roi_sync.active
    seen_mid_session_start: list[object] = []

    def _recording_ensure_preview() -> object:
        # Sampled inside the hazard window: after applyFullFrame (which can
        # rebuild the preview's data model) and before the session installs
        # its own ROI.
        seen_mid_session_start.append(
            None if viewer.roi is None else viewer.roi.bounding_box
        )
        return preview

    monkeypatch.setattr(page._viewers, "ensure_preview", _recording_ensure_preview)
    viewer.roi = ((0, 0), (0, 0))
    editor.select_roi_btn.click()
    # Already gone by then -- not merely replaced afterwards by the session's
    # own ROI.
    assert seen_mid_session_start == [None]
    page._roi_sync.stop()


def test_camera_roi_session_drops_a_never_dragged_viewer_roi(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Starting a session must discard a ROI the tool armed but never sized.

    Regression test: toggling the viewer's ROI tool on arms a zero-area ROI
    whose handle markers hold no data until the first drag. Starting a
    session rebuilds the preview's data model, ndv then recomputes the
    scene's bounds, and vispy raises on the empty markers visual
    ("'NoneType' object is not subscriptable").
    """

    class StubRoi:
        def __init__(
            self, bbox: tuple[tuple[float, float], tuple[float, float]]
        ) -> None:
            self.bounding_box = bbox

    class StubViewer:
        def __init__(self, bbox: tuple[tuple[float, float], tuple[float, float]]):
            self.roi: StubRoi | None = StubRoi(bbox)

        def clear_roi(self) -> None:
            self.roi = None

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    _open_camera_roi(page)
    sync = page._roi_sync
    assert sync is not None

    # armed but never dragged -> dropped
    for bbox in (((0.0, 0.0), (0.0, 0.0)), ((5.0, 5.0), (5.0, 80.0))):
        stub = StubViewer(bbox)
        sync._viewer = cast("Any", stub)
        sync._discard_pending_viewer_roi()
        assert stub.roi is None, f"{bbox} should have been dropped"

    # a real, dragged-out ROI is left alone
    stub = StubViewer(((10.0, 20.0), (110.0, 120.0)))
    sync._viewer = cast("Any", stub)
    sync._discard_pending_viewer_roi()
    assert stub.roi is not None


def test_acquire_panel_button_icons_follow_theme(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Panel-button icons re-derive their color on a theme toggle, in both directions.

    Regression test for using ``setIcon`` instead of ``set_source_icon``: a
    bare ``setIcon`` would leave the app-wide ``ensure_visible_icon`` sweep
    (which runs right after our ``StyleChange`` handler) re-deriving from the
    *previous* theme's icon, since it never sees our freshly-set one as the
    "original".
    """
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    btn = page.panel_button(PanelKey.PRESETS)
    rgb = _icon_avg_rgb(btn.icon(), QSize(24, 24))
    assert rgb is not None
    dark = qcolor(theme().status_green)
    assert all(
        abs(a - b) < 4
        for a, b in zip(rgb, (dark.red(), dark.green(), dark.blue()), strict=True)
    )

    set_theme(LIGHT_THEME)
    rgb = _icon_avg_rgb(btn.icon(), QSize(24, 24))
    assert rgb is not None
    light = qcolor(theme().status_green)
    assert all(
        abs(a - b) < 4
        for a, b in zip(rgb, (light.red(), light.green(), light.blue()), strict=True)
    )
    set_theme(DARK_THEME)


def test_camera_roi_accent_icons_follow_theme(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Crop/live-selection icons re-derive their color on a theme toggle.

    Same class of bug as ``test_acquire_panel_button_icons_follow_theme``,
    with an extra wrinkle: `unstyle_widgets` (run once, at panel creation)
    already stashes each button's *upstream* plain-CSS icon as the "original"
    before ``_apply_camera_roi_colors`` ever runs. Without refreshing that
    stash too, the app-wide contrast sweep that follows every later
    ``StyleChange`` would keep re-deriving from that first, wrong stash --
    reverting to upstream's colors, not merely the previous theme's.
    """
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    editor = _open_camera_roi(page)

    def crop_rgb() -> tuple[float, float, float]:
        rgb = _icon_avg_rgb(editor.crop_btn.icon(), QSize(24, 24))
        assert rgb is not None
        return rgb

    dark = qcolor(theme().status_green)
    assert all(
        abs(a - b) < 4
        for a, b in zip(
            crop_rgb(), (dark.red(), dark.green(), dark.blue()), strict=True
        )
    )

    for _ in range(2):
        set_theme(LIGHT_THEME)
        light = qcolor(theme().status_green)
        assert all(
            abs(a - b) < 4
            for a, b in zip(
                crop_rgb(), (light.red(), light.green(), light.blue()), strict=True
            )
        )
        set_theme(DARK_THEME)
        assert all(
            abs(a - b) < 4
            for a, b in zip(
                crop_rgb(), (dark.red(), dark.green(), dark.blue()), strict=True
            )
        )


def test_acquire_panel_buttons_follow_zoom(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """Panel-button icons rescale with zoom, same as Snap/Live.

    Unlike a ``QToolBar``, a bare ``QPushButton`` isn't touched by
    ``set_zoom()``'s icon-size pass over every ``QToolBar`` -- so
    ``PanelButtonBar`` must re-apply its own icon size on every zoom change,
    same as ``SnapButton``/``LiveButton`` already do.
    """
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    try:
        set_zoom(1.5)
        expected = acquire_toolbar_module.toolbar_icon_size()
        for info in PANELS:
            assert page.panel_button(info.key).iconSize() == expected

        set_zoom(0.8)
        expected = acquire_toolbar_module.toolbar_icon_size()
        for info in PANELS:
            assert page.panel_button(info.key).iconSize() == expected
    finally:
        set_theme(DARK_THEME)


def _explicit_pixel_sizes(root: QWidget) -> dict[int, tuple[QWidget, list[int]]]:
    """Every hard-coded pixel size under *root*: min/max sizes and icon sizes."""
    out = {}
    for w in (root, *root.findChildren(QWidget)):
        if is_self_sized(w):
            continue
        mn, mx = w.minimumSize(), w.maximumSize()
        sizes = [mn.width(), mn.height(), mx.width(), mx.height()]
        if isinstance(w, QAbstractButton):
            sizes += [w.iconSize().width(), w.iconSize().height()]
        out[id(w)] = (w, sizes)
    return out


def test_every_panel_follows_zoom(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """Hard-coded pixel sizes in panel widgets rescale with Cmd+Shift+±.

    Regression test: pymmcore-widgets' stage control pins its move buttons at
    38x38 px (28 px icons) and its labels at 110 px, so on zooming its text
    grew while the buttons stayed put. ``set_zoom`` now rescales any widget's
    explicit sizes; walking every registered panel keeps a newly added one
    from silently opting out.
    """
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    roots: dict[str, QWidget] = {}
    for info in PANELS:
        # the console starts an IPython kernel (slow), and holds no fixed sizes
        if info.key not in (PanelKey.CONSOLE, PanelKey.STAGES):
            roots[info.key] = page.open_panel(info.key)
    roots[StageKind.XYZ] = page._stage_widget_for(StageKind.XYZ)
    per_device = cast("StagesPanel", page._stage_widget_for(StageKind.PER_DEVICE))
    per_device.add_stages(["XY", "Z"])
    for device, dock in per_device._docks.items():
        # the dock's own ADS chrome is sized by dock_chrome_stylesheet instead
        stage = dock.widget()
        assert stage is not None
        roots[f"stage {device}"] = stage

    try:
        for old, new in ((1.0, 1.5), (1.5, 0.8)):
            set_zoom(old)
            before = {k: _explicit_pixel_sizes(r) for k, r in roots.items()}
            set_zoom(new)
            for key, root in roots.items():
                after = _explicit_pixel_sizes(root)
                for wid, (w, sizes) in before[key].items():
                    for v0, v1 in zip(sizes, after[wid][1], strict=True):
                        # Loose on purpose: widgets that size themselves from
                        # measured text follow the font, and text width is not
                        # linear in point size. The point is to catch sizes
                        # left frozen (or moving the wrong way).
                        expected_change = v0 * new / old - v0
                        if 0 < v0 < 100_000 and abs(expected_change) > 2:
                            assert (v1 - v0) / expected_change >= 0.5, (
                                f"{key}: {type(w).__name__} {sizes} -> {after[wid][1]}"
                                f" at zoom {old} -> {new}"
                            )
    finally:
        set_theme(DARK_THEME)  # restores the default zoom too


def test_snap_opens_closable_preview(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePreview(QWidget):
        # the real preview announces a snap it displayed; AcquireViewersManager
        # connects to it to bring the Preview tab back to the front
        snapShown = Signal()
        snapRecorded = Signal(object)

        def __init__(
            self,
            mmcore: CMMCorePlus,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self._core = mmcore
            self.frames = 0
            self.detached = False
            mmcore.events.imageSnapped.connect(self._on_image_snapped)

        def _on_image_snapped(self) -> None:
            self._core.getImage()
            self.frames += 1

        def detach(self) -> None:
            self.detached = True
            self._core.events.imageSnapped.disconnect(self._on_image_snapped)

    def run_worker_now(func: Callable[[], None], **_: object) -> None:
        func()

    monkeypatch.setattr(acquire_viewers_module, "NDVPreview", FakePreview)
    monkeypatch.setattr(acquire_toolbar_module, "create_worker", run_worker_now)

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    assert page._viewers._preview_dock is None

    page._snap_btn.click()
    preview = page._viewers.preview
    assert isinstance(preview, FakePreview)
    preview_dock = page._viewers._preview_dock
    assert preview_dock is not None
    assert preview_dock.windowTitle() == "Preview"
    assert preview.frames == 1

    preview_dock.closeDockWidget()
    assert page._viewers._preview_dock is None
    assert page._viewers.preview is None
    assert preview.detached

    page._snap_btn.click()
    replacement = page._viewers.preview
    assert isinstance(replacement, FakePreview)
    assert replacement is not preview
    assert replacement.frames == 1


def test_channel_property_selector_lists_all_runtime_numeric_sliders(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    channels = mda.channels

    expected = {
        (str(device), str(prop))
        for device, prop in mmcore.iterProperties(
            property_type=(PropertyType.Integer, PropertyType.Float),
            has_limits=True,
            is_read_only=False,
            as_object=False,
        )
        if not mmcore.isPropertyPreInit(device, prop)
    }
    choices = channels.lightSources()

    # every ranged property is offered as its own single-property source
    assert expected <= {pairs[0] for pairs in choices.values() if len(pairs) == 1}
    assert choices
    assert all(
        label == f"{pairs[0][0]} · {pairs[0][1]}"
        for label, pairs in choices.items()
        if len(pairs) == 1 and PROPERTY_SEPARATOR in label
    )
    assert channels.show_light_source.text() == "Light Source"

    table = channels.table()
    property_col = table.indexOf(channels._light_source_column)
    value_col = table.indexOf(channels.INTENSITY)
    property_header = table.horizontalHeaderItem(property_col)
    value_header = table.horizontalHeaderItem(value_col)
    assert property_header is not None
    assert value_header is not None
    assert property_header.text() == "Light Source"
    assert value_header.text() == "Intensity"


# ------------------------- light source declarations -------------------------


def _load_cfg_with_light_sources(
    mmcore: CMMCorePlus,
    tmp_path: Path,
    declarations: Sequence[tuple[str, str, str, float]],
) -> Path:
    """Load a copy of the test cfg with ``(preset, device, property, value)`` lines."""
    dest = tmp_path / "declared.cfg"
    lines = Path(__file__).with_name("test_config.cfg").read_text().splitlines()
    lines += [
        f"#@LightSource,Channel,{preset},{device},{prop},{value}"
        for preset, device, prop, value in declarations
    ]
    dest.write_text("\n".join(lines) + "\n")
    mmcore.loadSystemConfiguration(dest)
    return dest


def _declared_mda(
    mmcore: CMMCorePlus, qtbot: QtBot, presets: Sequence[str]
) -> MemoryMDAWidget:
    """An MDA widget with one channel row per entry of ``presets``."""
    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    mda.setValue(
        useq.MDASequence(
            channels=tuple(
                useq.Channel(group="Channel", config=config, exposure=100.0)
                for config in presets
            )
        )
    )
    mda.channels.setLightSourceVisible(True)
    return mda


def _light_source_of(mda: MemoryMDAWidgetBase, row: int) -> tuple[str, float]:
    """Return the (label, intensity) shown in ``row``'s light source columns."""
    channels = mda.channels
    table = channels.table()
    ls_col = table.indexOf(channels._light_source_column)
    int_col = table.indexOf(channels.INTENSITY)
    label = channels._light_source_column.get_cell_data(table, row, ls_col)
    intensity = channels.INTENSITY.get_cell_data(table, row, int_col)
    return str(label["light_source"]), float(intensity["intensity"])


@pytest.mark.parametrize("widget_type", [MemoryMDAWidget, TopbarMemoryMDAWidget])
def test_readded_channel_recalls_exposure_and_light_intensity(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    tmp_path: Path,
    widget_type: type[MemoryMDAWidget] | type[TopbarMemoryMDAWidget],
) -> None:
    _load_cfg_with_light_sources(
        mmcore,
        tmp_path,
        [
            ("DAPI", "Camera", "TestProperty1", 0.05),
            ("FITC", "Camera", "TestProperty1", 0.1),
        ],
    )
    mda = widget_type(mmcore)
    qtbot.addWidget(mda)
    mda.setValue(
        useq.MDASequence(
            channels=(
                useq.Channel(group="Channel", config="DAPI", exposure=10),
                useq.Channel(group="Channel", config="FITC", exposure=20),
            )
        )
    )
    channels = mda.channels
    table = channels.table()
    source = next(
        label
        for label, pairs in channels.lightSources().items()
        if pairs == [("Camera", "TestProperty1")]
    )
    source_col = table.indexOf(channels._light_source_column)
    intensity_col = table.indexOf(channels.INTENSITY)
    for row, exposure, intensity in ((0, 11.0, 0.04), (1, 37.5, 0.08)):
        table.setRowData(row, {"exposure": exposure, "light_source": source})
        channels.INTENSITY.set_cell_data(table, row, intensity_col, intensity)

    table.selectRow(1)
    channels.act_remove_row.trigger()
    assert [channel.config for channel in channels.value()] == ["DAPI"]

    channels.act_add_row.trigger()
    config_col = table.indexOf(channels._config_column)
    config_cell = table.cellWidget(1, config_col)
    assert config_cell is not None
    combo = config_cell.findChild(QComboBox)
    assert combo is not None
    combo.setCurrentText("FITC")
    combo.activated.emit(combo.currentIndex())
    assert [channel.config for channel in channels.value()] == ["DAPI", "FITC"]
    assert [channel.exposure for channel in channels.value()] == [11.0, 37.5]
    assert [
        channels._light_source_column.get_cell_data(table, row, source_col)[
            "light_source"
        ]
        for row in range(2)
    ] == [source, source]
    assert [
        channels.INTENSITY.get_cell_data(table, row, intensity_col)["intensity"]
        for row in range(2)
    ] == pytest.approx([0.04, 0.08])


@pytest.mark.parametrize("widget_type", [MemoryMDAWidget, TopbarMemoryMDAWidget])
def test_switching_a_row_back_to_a_channel_recalls_its_exposure(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    widget_type: type[MemoryMDAWidget] | type[TopbarMemoryMDAWidget],
) -> None:
    """A row's Config combo switched away and back brings the channel's edits back.

    Regression test: settings were only remembered when a row was *removed*, so
    after clearing the table every channel was remembered at the default
    exposure -- and switching a row Cy5 -> DAPI -> Cy5 restored that stale
    default instead of the 20 ms the user had just set for Cy5.
    """
    mda = widget_type(mmcore)
    qtbot.addWidget(mda)
    mda.setValue(
        useq.MDASequence(
            channels=(
                useq.Channel(group="Channel", config="Cy5", exposure=100),
                useq.Channel(group="Channel", config="DAPI", exposure=100),
            )
        )
    )
    channels = mda.channels
    table = channels.table()
    channels.act_clear.trigger()
    channels.act_add_row.trigger()
    exposure_col = table.indexOf(channels.EXPOSURE)
    cell = table.cellWidget(0, table.indexOf(channels._config_column))
    assert cell is not None
    combo = cell.findChild(QComboBox)
    assert combo is not None

    def switch_to(config: str) -> float | None:
        combo.setCurrentText(config)
        combo.activated.emit(combo.currentIndex())
        assert [channel.config for channel in channels.value()] == [config]
        return channels.value()[0].exposure

    switch_to("Cy5")
    channels.EXPOSURE.set_cell_data(table, 0, exposure_col, 20.0)
    channels.valueChanged.emit()  # as the spin box's own edit does
    assert switch_to("DAPI") == 100.0  # DAPI's own (remembered) exposure
    assert switch_to("Cy5") == 20.0


@pytest.mark.parametrize("widget_type", [MemoryMDAWidget, TopbarMemoryMDAWidget])
def test_duplicate_channel_copies_current_exposure_and_light_intensity(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    tmp_path: Path,
    widget_type: type[MemoryMDAWidget] | type[TopbarMemoryMDAWidget],
) -> None:
    _load_cfg_with_light_sources(
        mmcore, tmp_path, [("Cy5", "Camera", "TestProperty1", 0.1)]
    )
    mda = widget_type(mmcore)
    qtbot.addWidget(mda)
    mda.setValue(
        useq.MDASequence(
            channels=(useq.Channel(group="Channel", config="Cy5", exposure=11),)
        )
    )
    channels = mda.channels
    table = channels.table()
    source = next(
        label
        for label, pairs in channels.lightSources().items()
        if pairs == [("Camera", "TestProperty1")]
    )
    table.setRowData(0, {"exposure": 11.0, "light_source": source})
    intensity_col = table.indexOf(channels.INTENSITY)
    channels.INTENSITY.set_cell_data(table, 0, intensity_col, 0.02)

    channels.act_add_row.trigger()
    config_col = table.indexOf(channels._config_column)
    config_cell = table.cellWidget(1, config_col)
    assert config_cell is not None
    combo = config_cell.findChild(QComboBox)
    assert combo is not None
    combo.setCurrentText("Cy5")
    combo.activated.emit(combo.currentIndex())

    assert [channel.config for channel in channels.value()] == ["Cy5", "Cy5"]
    assert [channel.exposure for channel in channels.value()] == [11.0, 11.0]
    assert [_light_source_of(mda, row) for row in range(2)] == [
        (source, 0.02),
        (source, 0.02),
    ]


def test_light_source_declarations_are_invisible_to_the_core(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """The declarations are comments: loading a cfg must not act on them at all."""
    groups_before = set(mmcore.getAvailableConfigGroups())
    _load_cfg_with_light_sources(
        mmcore, tmp_path, [("DAPI", "Camera", "TestProperty1", 0.05)]
    )

    # no new config group, and the declared value was not pushed to hardware
    assert set(mmcore.getAvailableConfigGroups()) == groups_before
    assert float(mmcore.getProperty("Camera", "TestProperty1")) == pytest.approx(0.0)
    # and the channel group still identifies its presets
    mmcore.setConfig("Channel", "DAPI")
    assert mmcore.getCurrentConfig("Channel") == "DAPI"


def test_saved_sequence_wins_over_light_source_declarations(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """Restoring an MDASequence keeps its own channel properties."""
    _load_cfg_with_light_sources(
        mmcore, tmp_path, [("DAPI", "Camera", "TestProperty1", 0.05)]
    )
    mda = _declared_mda(mmcore, qtbot, ("DAPI",))
    channels = mda.channels
    label = next(
        lbl
        for lbl, pairs in channels.lightSources().items()
        if pairs == [("Camera", "TestProperty2")]
    )
    channels.setChannelProperties(
        [
            {
                "channel_index": 0,
                "config": "DAPI",
                "group": label,
                "device": "Camera",
                "property": "TestProperty2",
                "value": 33.0,
            }
        ]
    )

    mda.setValue(mda.value())

    restored_label, restored_intensity = _light_source_of(mda, 0)
    assert restored_label == label
    assert restored_intensity == pytest.approx(33.0)


def test_memory_mda_hides_estimated_duration(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    mda.show()

    assert mda._duration_label.isHidden()
    assert mda._time_warning.isHidden()

    mda.setValue(
        useq.MDASequence(
            time_plan=useq.TIntervalLoops(interval=timedelta(milliseconds=1), loops=3),
            channels=(useq.Channel(config="DAPI", exposure=100),),
        )
    )
    QApplication.processEvents()
    assert mda._duration_label.isHidden()
    assert mda._time_warning.isHidden()


def test_memory_mda_prepare_mda_applies_scratch_prefs(
    mmcore: CMMCorePlus, qtbot: QtBot, settings: Settings
) -> None:
    """Saving unchecked -> the scratch output reflects the Data & Memory prefs.

    ``prepare_mda`` used to always fall back to the bare string ``"memory"``
    (the format's own defaults); it must instead pick up whatever the user
    has configured (see ``pymmcore_gui.widgets._mda_widget._memory_output_settings``).
    """
    from ome_writers import AcquisitionSettings, ScratchFormat

    settings.scratch.max_memory_gb = 0.5
    settings.scratch.spill_to_disk = False
    settings.scratch.scratch_dir = Path("/tmp/some-scratch-dir")

    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    mda.save_info.setChecked(False)

    output = mda.prepare_mda()
    assert isinstance(output, AcquisitionSettings)
    fmt = output.format
    assert isinstance(fmt, ScratchFormat)
    assert fmt.max_memory_bytes == round(0.5 * 1024**3)
    assert fmt.spill_to_disk is False
    assert fmt.spill_dir == str(Path("/tmp/some-scratch-dir"))


def test_preferences_dialog_round_trips_scratch_settings(
    mmcore: CMMCorePlus, qtbot: QtBot, settings: Settings
) -> None:
    """Apply persists the form's values; the dialog also starts from whatever
    is already in Settings, so reopening it shows the last saved values."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    dlg = PreferencesDialog(page)
    qtbot.addWidget(dlg)
    dlg._max_memory.setValue(1.5)
    dlg._camera_buffer.setValue(1.5)
    dlg._spill_to_disk.setChecked(False)
    assert not dlg._scratch_dir.isEnabled()
    assert not dlg._browse_btn.isEnabled()
    dlg._spill_to_disk.setChecked(True)
    assert dlg._scratch_dir.isEnabled()
    dlg._scratch_dir.setText("/tmp/my-scratch")

    dlg._apply()

    prefs = settings.scratch
    assert prefs.max_memory_gb == 1.5
    assert prefs.spill_to_disk is True
    assert prefs.scratch_dir == Path("/tmp/my-scratch")
    assert prefs.camera_buffer_gb == 1.5
    assert mmcore.getCircularBufferMemoryFootprint() == 1536

    # A freshly opened dialog reflects what was just saved.
    dlg2 = PreferencesDialog(page)
    qtbot.addWidget(dlg2)
    assert dlg2._max_memory.value() == 1.5
    assert dlg2._camera_buffer.value() == 1.5
    assert dlg2._spill_to_disk.isChecked()
    assert Path(dlg2._scratch_dir.text()) == Path("/tmp/my-scratch")


def test_camera_buffer_waits_for_the_running_sequence(
    mmcore: CMMCorePlus, qtbot: QtBot, settings: Settings
) -> None:
    """Resizing frees the buffer a running camera writes into."""
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    size_mb = round(settings.scratch.camera_buffer_gb * 1024)
    assert mmcore.getCircularBufferMemoryFootprint() == size_mb  # set at startup

    settings.scratch.camera_buffer_gb = 0.5
    mmcore.startContinuousSequenceAcquisition(0)
    try:
        apply_camera_buffer(mmcore)
        assert mmcore.getCircularBufferMemoryFootprint() == size_mb
    finally:
        mmcore.stopSequenceAcquisition()
    mda = window.acquire.mda_widget
    with patch.object(mda, "execute_mda"):
        mda.run_mda()  # the next run applies it
    assert mmcore.getCircularBufferMemoryFootprint() == 512


def test_preferences_dialog_apply_does_not_close(
    mmcore: CMMCorePlus, qtbot: QtBot, settings: Settings
) -> None:
    """Apply persists Data & Memory but leaves the dialog open.

    Unlike the dialog's original single-purpose design, Apply no longer
    closes it: Show Widgets/Layout must stay usable afterward, and Apply
    only ever applies to Data & Memory now that it lives inside that
    group's box.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    dlg = PreferencesDialog(page)
    qtbot.addWidget(dlg)
    dlg._max_memory.setValue(2.5)

    with (
        patch.object(dlg, "accept") as accept,
        patch.object(dlg, "reject") as reject,
    ):
        dlg._apply()

    accept.assert_not_called()
    reject.assert_not_called()
    assert settings.scratch.max_memory_gb == 2.5


def test_preferences_dialog_cancel_does_not_persist(
    mmcore: CMMCorePlus, qtbot: QtBot, settings: Settings
) -> None:
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    original = settings.scratch.max_memory_gb
    dlg = PreferencesDialog(page)
    qtbot.addWidget(dlg)
    dlg._max_memory.setValue(original + 10)
    dlg.reject()

    assert settings.scratch.max_memory_gb == original


def test_preferences_button_opens_dialog(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    win = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(win)

    opened: list[PreferencesDialog] = []

    def fake_exec(self: PreferencesDialog) -> int:
        opened.append(self)
        return QDialog.DialogCode.Rejected

    with patch.object(PreferencesDialog, "exec", fake_exec):
        win._acquire._preferences_btn.click()

    assert len(opened) == 1


def test_window_toolbar_keeps_its_right_inset_across_zoom(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The theme toggle must stay lined up with the page toolbar at any zoom.

    ``QToolBarLayout`` recomputes its own contents margins from the style's
    metrics whenever the style changes, which lands *after* the window has
    handled that event -- so re-applying the inset inline put the style's much
    smaller default straight back, and the two toolbars drifted apart on the
    first zoom change.
    """
    set_theme(DARK_THEME)
    win = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(win)

    def right_inset() -> int:
        layout = win._toolbar.layout()
        assert layout is not None
        return layout.contentsMargins().right()

    try:
        assert right_inset() == theme().sp_sm
        for zoom in (1.25, 1.5, 0.8):
            set_zoom(zoom)
            qtbot.waitUntil(lambda: right_inset() == theme().sp_sm)
    finally:
        set_theme(DARK_THEME)  # restores the default zoom too


def test_zoom_skips_a_window_deleted_while_laying_out_another(qtbot: QtBot) -> None:
    """Laying out one window can delete another, e.g. a menu with its parent."""
    set_theme(DARK_THEME)
    menu = QMenu()
    to_delete = [menu]  # once: deleting it again crashes PySide

    class DeletingLayout(QVBoxLayout):
        def activate(self) -> bool:
            while to_delete:
                if type(menu).__module__.startswith("PyQt6"):
                    from PyQt6 import sip

                    sip.delete(to_delete.pop())
                else:
                    import shiboken6  # type: ignore [import-not-found]

                    shiboken6.delete(to_delete.pop())
            return super().activate()

    first = QWidget()
    qtbot.addWidget(first)
    DeletingLayout(first).addWidget(QLabel())  # an empty layout is falsy
    try:
        with patch.object(QApplication, "topLevelWidgets", return_value=[first, menu]):
            set_zoom(1.25)
    finally:
        set_theme(DARK_THEME)  # restores the default zoom too


def test_theme_toggle_stays_square_across_zoom(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The theme toggle must stay square at every zoom, not just at its hint.

    Qt does not always hand ``CT_PushButton`` a ``QStyleOptionButton``, so
    deciding "icon-only" from the option alone sent some calls down the
    label-padding branch and the button came back a wide rectangle. Assert the
    laid-out width: the size hint stayed square throughout.
    """
    set_theme(DARK_THEME)
    win = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(win)
    win.show()
    qtbot.waitExposed(win)

    btn = win._theme_btn
    try:
        for zoom in (1.0, 1.25, 1.5, 0.8):
            set_zoom(zoom)
            qtbot.waitUntil(lambda: btn.width() == btn.sizeHint().width())
            assert btn.width() == btn.height(), f"stretched at zoom {zoom}"
    finally:
        set_theme(DARK_THEME)  # restores the default zoom too


def test_theme_toggle_button_matches_other_toolbar_icon_buttons(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The theme toggle used to be a plain sun/moon emoji QPushButton, styled
    inconsistently next to the icon-based PreferencesButton/NotificationBellButton
    elsewhere in the chrome. It must now use the same QIconifyIcon +
    subtle-variant treatment, and its icon must both swap glyph (sun/moon)
    and re-tint on every toggle.
    """
    set_theme(DARK_THEME)
    win = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(win)

    assert win._theme_btn.property("variant") == "subtle"
    assert win._theme_btn.isFlat()
    # Starting dark: clicking switches to light, so the icon shows "sunny".
    assert win._is_dark
    sun_rgb = _icon_avg_rgb(win._theme_btn.icon(), QSize(18, 18))
    assert sun_rgb is not None

    win._theme_btn.click()

    assert not win._is_dark
    moon_rgb = _icon_avg_rgb(win._theme_btn.icon(), QSize(18, 18))
    assert moon_rgb is not None
    # Different glyph -> the two renders aren't just a recolor of one shape.
    assert sun_rgb != moon_rgb

    # Re-tinted to the (now light) theme's text_secondary.
    light_secondary = qcolor(theme().text_secondary)
    assert all(
        abs(actual - expected) < 5
        for actual, expected in zip(
            moon_rgb,
            (light_secondary.red(), light_secondary.green(), light_secondary.blue()),
            strict=True,
        )
    )
    win._theme_btn.click()
    assert win._is_dark
    assert _icon_avg_rgb(win._theme_btn.icon(), QSize(18, 18)) != moon_rgb
    set_theme(DARK_THEME)


def test_collapsible_mda_round_trips_all_original_widgets(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    set_theme(DARK_THEME)
    mmcore.setAutoFocusDevice("Autofocus")
    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    tabs = mda._collapsible_tabs()
    reference = UpstreamMDAWidget(mmcore=mmcore)
    qtbot.addWidget(reference)
    z_plan = useq.ZRangeAround(range=4, step=1)
    time_plan = useq.TIntervalLoops(interval=timedelta(seconds=2), loops=3)
    grid_plan = useq.GridRowsColumns(rows=2, columns=3)
    positions = (
        useq.AbsolutePosition(
            x=10,
            y=20,
            z=3,
            name="Site 1",
            sequence=useq.MDASequence(
                channels=(useq.Channel(config="Cy5", exposure=9),)
            ),
        ),
    )
    channels = (
        useq.Channel(
            group="Channel",
            config="DAPI",
            exposure=12.5,
            acquire_every=2,
            do_stack=False,
            z_offset=1.5,
        ),
        useq.Channel(group="Channel", config="FITC", exposure=27),
    )
    source = useq.MDASequence(
        axis_order=tuple("tpgzc"),
        channels=channels,
        stage_positions=positions,
        grid_plan=grid_plan,
        z_plan=z_plan,
        time_plan=time_plan,
        autofocus_plan=useq.AxesBasedAF(axes=("p", "t")),
        keep_shutter_open_across=("z", "t"),
        metadata={
            "pymmcore_widgets": {
                "save_dir": "/tmp",
                "save_name": "roundtrip.ome.tif",
                "format": "ome-tiff",
                "should_save": True,
            }
        },
    )

    reference.setValue(source)
    mda.setValue(source)
    reference_result = reference.value()
    result = mda.value()

    assert result.replace(metadata=reference_result.metadata) == reference_result
    assert result.channels == channels
    assert result.stage_positions == positions
    assert isinstance(result.grid_plan, useq.GridRowsColumns)
    assert result.grid_plan.rows == grid_plan.rows
    assert result.grid_plan.columns == grid_plan.columns
    assert result.z_plan == z_plan
    assert result.time_plan == time_plan
    assert result.autofocus_plan is not None
    assert result.autofocus_plan.axes == ("p", "t")
    assert result.keep_shutter_open_across == ("z", "t")
    assert all(tabs.isChecked(axis) for axis in "cpgzt")
    assert tabs.saving_section.checked
    assert tabs.saving_section is tabs.sections[-1]
    assert mda.save_info.save_name.text() == "roundtrip.ome.tif"

    # Advanced shows Z Offset; never Acquire Every and Do Stack, which OME data
    # can't hold, even with their axes active as in the sequence above.
    channel_table = mda.channels.table()
    mda.channels.advanced.setChecked(True)
    assert not channel_table.isColumnHidden(
        channel_table.indexOf(mda.channels.Z_OFFSET)
    )
    for column in (mda.channels.ACQUIRE_EVERY, mda.channels.DO_STACK):
        assert channel_table.isColumnHidden(channel_table.indexOf(column))

    source_group = "_slider_test"
    source_device, source_property = "Camera", "TestProperty1"
    intensity = mmcore.getPropertyUpperLimit(source_device, source_property)
    mda.channels.setLightSourceVisible(True)
    mda.channels.setChannelProperties(
        [
            {
                "channel_index": 0,
                "config": "DAPI",
                "group": source_group,
                "device": source_device,
                "property": source_property,
                "value": intensity,
            }
        ]
    )
    with_properties = mda.value()
    mda.channels.setLightSourceVisible(False)
    mda.setValue(with_properties)
    assert mda.channels.lightSourceVisible()
    restored_property = mda.channels.channelProperties()[0]
    # "_slider_test" is a single-preset group wrapping the same property that is
    # also offered as "Camera · TestProperty1"; a round trip must preserve
    # whichever of the two the sequence was saved under.
    assert restored_property["group"] == source_group
    assert restored_property["device"] == source_device
    assert restored_property["property"] == source_property
    assert restored_property["value"] == pytest.approx(intensity)

    tabs.setChecked("z", False)
    assert result.z_plan == z_plan
    assert mda.value().z_plan is None
    assert channel_table.isColumnHidden(channel_table.indexOf(mda.channels.DO_STACK))


def test_collapsible_mda_preserves_per_position_af_offsets(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Per-position autofocus offsets survive the sectioned Positions editor.

    The offset lives on each position's sub-sequence ``autofocus_plan`` and is
    edited through the upstream table's AF column + "HAF Offset" toggle. Both
    retained MDA presentations must preserve those offsets.
    """
    set_theme(DARK_THEME)
    mmcore.setAutoFocusDevice("Autofocus")
    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)

    positions = (
        useq.AbsolutePosition(
            x=1,
            y=2,
            z=3,
            name="P1",
            sequence=useq.MDASequence(
                autofocus_plan=useq.AxesBasedAF(
                    autofocus_motor_offset=42.0, axes=("p",)
                )
            ),
        ),
        useq.AbsolutePosition(
            x=5,
            y=6,
            z=7,
            name="P2",
            sequence=useq.MDASequence(
                autofocus_plan=useq.AxesBasedAF(
                    autofocus_motor_offset=-13.0, axes=("p",)
                )
            ),
        ),
    )
    mda.setValue(useq.MDASequence(stage_positions=positions))

    assert mda.stage_positions.af_per_position.isChecked()
    restored = mda.value().stage_positions
    assert restored == positions
    # `autofocus_plan` is a union now; only the hardware kind carries an offset
    seq0 = restored[0].sequence
    assert seq0 is not None and isinstance(seq0.autofocus_plan, useq.AxesBasedAF)
    assert seq0.autofocus_plan.autofocus_motor_offset == 42.0
    seq1 = restored[1].sequence
    assert seq1 is not None and isinstance(seq1.autofocus_plan, useq.AxesBasedAF)
    assert seq1.autofocus_plan.autofocus_motor_offset == -13.0


def _resolved_save_path(output: object) -> Path:
    """The destination `prepare_mda()` settled on, whichever form it returned."""
    from ome_writers import AcquisitionSettings

    if isinstance(output, AcquisitionSettings):
        return Path(output.root_path)
    assert isinstance(output, (str, Path))
    return Path(output)


def test_collapsible_mda_retains_saving_and_execution_controls(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    set_theme(DARK_THEME)
    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    tabs = mda._collapsible_tabs()
    # every axis starts off: turn Channels on with a channel, so it has an
    # enabled editor to lock and a value to save and restore
    tabs.setChecked("c", True)
    mda.channels.act_add_row.trigger()

    requested = tmp_path / "experiment.ome.tif"
    requested.touch()
    mda.save_info.setValue(
        {
            "save_dir": str(tmp_path),
            "save_name": requested.name,
            "format": "ome-tiff",
            "should_save": True,
        }
    )
    assert tabs.saving_section.checked
    assert tabs.saving_section is tabs.sections[-1]
    # The default OME-TIFF layout hands back ome-writers settings rather than a
    # bare path; what matters here is that the name was still made unique.
    assert _resolved_save_path(mda.prepare_mda()) == tmp_path / "experiment_001.ome.tif"

    sequence = mda.value()
    for suffix in (".yaml", ".json"):
        settings_path = tmp_path / f"mda-settings{suffix}"
        mda.save(settings_path)
        restored = MemoryMDAWidget(mmcore)
        qtbot.addWidget(restored)
        restored.load(settings_path)
        assert restored.value().channels == sequence.channels
        assert restored.save_info.value() == mda.save_info.value()

    channel_checkbox = tabs.section("c").checkbox
    assert channel_checkbox is not None
    mmcore.mda.events.sequenceStarted.emit(sequence, {})
    assert not channel_checkbox.isEnabled()
    assert not mda.channels.isEnabled()
    assert mda.control_btns.cancel_btn.isEnabled()
    assert mda.control_btns.run_btn.isHidden()
    assert not mda.control_btns.pause_btn.isHidden()
    assert not mda.control_btns.cancel_btn.isHidden()

    mmcore.mda.events.sequenceFinished.emit(sequence)
    assert channel_checkbox.isEnabled()
    assert mda.channels.isEnabled()
    assert not mda.control_btns.run_btn.isHidden()
    assert mda.control_btns.pause_btn.isHidden()
    assert mda.control_btns.cancel_btn.isHidden()


def test_collapsible_mda_runs_disk_backed_acquisition(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    set_theme(DARK_THEME)
    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    mda.setValue(
        useq.MDASequence(
            channels=(useq.Channel(group="Channel", config="DAPI", exposure=1),)
        )
    )
    destination = tmp_path / "acquisition.ome.tif"
    mda.save_info.setValue(destination)

    with qtbot.waitSignal(mmcore.mda.events.sequenceFinished, timeout=10_000):
        mda.run_mda()

    assert destination.is_file()

    mda.save_info.setChecked(False)
    with qtbot.waitSignal(mmcore.mda.events.sequenceFinished, timeout=10_000):
        mda.run_mda()
    assert mda.control_btns.run_btn.isEnabled()


def test_collapsible_mda_shows_store_creation_progress(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disk-backed runs show feedback until the MDA startup signal arrives."""
    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    mda.show()
    mda.save_info.setValue(tmp_path / "acquisition.ome.tif")

    startup_observed = False

    def fake_execute(_output: object) -> None:
        nonlocal startup_observed
        startup_observed = mda._progress_overlay.isVisible()

    monkeypatch.setattr(mda, "execute_mda", fake_execute)
    mda.run_mda()

    assert startup_observed
    assert mda._progress_overlay.isVisible()
    assert mda._progress_overlay._message == "Creating data store…"

    mmcore.mda.events.sequenceStarted.emit(mda.value(), {})
    qtbot.waitUntil(mda._progress_overlay.isHidden)
    assert mda._mda_state_timer.isActive()

    # The runner closes/finalizes the sink before it emits sequenceFinished.
    # Keep the editor blocked, but explain that the last image is already done.
    state_type = type(mmcore.mda.status.phase)
    mmcore.mda._state = state_type.FINISHING
    mda._sync_mda_state()
    assert mda._progress_overlay.isVisible()
    assert mda._progress_overlay._message == "Finalizing data store…"

    # The timer is also a recovery path when the finish notification is missed.
    mmcore.mda._state = state_type.IDLE
    mda._sync_mda_state()
    assert mda._progress_overlay.isHidden()
    assert not mda._mda_state_timer.isActive()
    assert mda.control_btns.run_btn.isVisible()
    assert mda.control_btns.run_btn.isEnabled()

    # Memory-backed runs are fast and should not flash a store message.
    mda.save_info.setChecked(False)
    mda.run_mda()
    assert mda._progress_overlay.isHidden()


def test_collapsible_mda_shows_cancellation_progress(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    """A user-requested cancellation stays visible through store teardown."""
    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    mda.show()
    mda.save_info.setValue(tmp_path / "acquisition.ome.tif")

    state_type = type(mmcore.mda.status.phase)
    mmcore.mda._state = state_type.ACQUIRING
    mmcore.mda.events.sequenceStarted.emit(mda.value(), {})

    mda.control_btns.cancel_btn.click()
    assert mda._cancel_requested
    assert mda._progress_overlay.isVisible()
    assert mda._progress_overlay._message == "Cancelling acquisition…"

    # Cancellation still has queued data to flush.  Keep the cancellation
    # message rather than replacing it with the normal finalization message.
    mmcore.mda._state = state_type.FINISHING
    mda._sync_mda_state()
    assert mda._progress_overlay.isVisible()
    assert mda._progress_overlay._message == "Cancelling acquisition…"

    mmcore.mda._state = state_type.IDLE
    mda._sync_mda_state()
    assert not mda._cancel_requested
    assert mda._progress_overlay.isHidden()
    assert not mda._mda_state_timer.isActive()
    assert mda.control_btns.run_btn.isVisible()
    assert mda.control_btns.run_btn.isEnabled()


def test_collapsible_mda_disables_every_editor_during_acquisition(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """All sections — axes, Saving, Settings — lock during a run and unlock after.

    Extends the channels-only assertion: ``_enable_tabs`` must sweep every
    axis section, the Settings body, and the Saving section so nothing stays
    editable while an acquisition is in flight.
    """
    set_theme(DARK_THEME)
    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    tabs = mda._collapsible_tabs()

    # Turn every axis on so their editors are expected to be enabled while
    # idle, and therefore disabled during the run.
    for axis in "cpgzt":
        tabs.setChecked(axis, True)
    tabs.saving_section.set_checked(True)

    axis_widgets = {
        "c": mda.channels,
        "p": mda.stage_positions,
        "g": mda.grid_plan,
        "z": mda.z_plan,
        "t": mda.time_plan,
    }
    sequence = mda.value()

    mmcore.mda.events.sequenceStarted.emit(sequence, {})
    for axis, widget in axis_widgets.items():
        section = tabs.section(axis)
        assert section.checkbox is not None
        assert not section.checkbox.isEnabled(), f"{axis} checkbox stayed enabled"
        assert not widget.isEnabled(), f"{axis} editor stayed enabled"
    # global settings are a card below the sections (see _install_layout)
    assert not mda._settings_box.isEnabled()
    assert tabs.saving_section.checkbox is not None
    assert not tabs.saving_section.checkbox.isEnabled()
    assert not mda.save_info.isEnabled()
    # Footer: only Pause/Cancel are actionable while running.
    assert mda.control_btns.run_btn.isHidden()
    assert mda.control_btns.pause_btn.isEnabled()
    assert mda.control_btns.cancel_btn.isEnabled()

    mmcore.mda.events.sequenceFinished.emit(sequence)
    for axis, widget in axis_widgets.items():
        section = tabs.section(axis)
        assert section.checkbox is not None
        assert section.checkbox.isEnabled(), f"{axis} checkbox stayed disabled"
        assert widget.isEnabled(), f"{axis} editor stayed disabled"
    assert mda._settings_box.isEnabled()
    assert tabs.saving_section.checkbox.isEnabled()
    assert mda.save_info.isEnabled()
    assert not mda.control_btns.run_btn.isHidden()
    assert mda.control_btns.cancel_btn.isHidden()


def test_topbar_mda_keeps_pause_and_cancel_clickable(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Topbar's shared footer must not disable its own run controls."""
    with (
        patch.object(mmcore.mda, "toggle_pause") as toggle_pause,
        patch.object(mmcore.mda, "cancel") as cancel,
    ):
        page = AcquirePage(mmcore)
        qtbot.addWidget(page)
        page._set_mda_kind("topbar")
        mda = page.mda_widget
        assert isinstance(mda, TopbarMemoryMDAWidget)
        # the channel table starts empty, so its axis is off (and the table
        # disabled): turn it on and add a channel, as a user would, so the run
        # has an enabled table to lock and unlock
        mda.tab_wdg.setChecked(mda.channels, True)
        mda.channels.act_add_row.trigger()
        assert mda.channels.isEnabled()
        sequence = mda.value()

        mmcore.mda.events.sequenceStarted.emit(sequence, {})

        assert page._mda_locked
        assert not mda.channels.isEnabled()
        assert not mda.stage_positions.isEnabled()
        assert not mda.grid_plan.isEnabled()
        assert not mda.z_plan.isEnabled()
        assert not mda.time_plan.isEnabled()
        assert not mda._settings_box.isEnabled()
        assert not mda._save_button.isEnabled()
        assert not mda._load_button.isEnabled()
        footer = mda.control_btns.parentWidget()
        assert footer is not None and footer.isEnabled()
        assert mda.control_btns.pause_btn.isEnabled()
        assert mda.control_btns.cancel_btn.isEnabled()

        mda.control_btns.pause_btn.click()
        mda.control_btns.cancel_btn.click()
        toggle_pause.assert_called_once_with()
        cancel.assert_called_once_with()

        mmcore.mda.events.sequenceFinished.emit(sequence)
        mda._sync_mda_state()
        assert not page._mda_locked
        assert mda.channels.isEnabled()
        assert mda._save_button.isEnabled()
        assert mda._load_button.isEnabled()


def test_live_opens_preview_before_streaming(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePreview(QWidget):
        # the real preview announces a snap it displayed; AcquireViewersManager
        # connects to it to bring the Preview tab back to the front
        snapShown = Signal()
        snapRecorded = Signal(object)

        def __init__(
            self,
            mmcore: CMMCorePlus,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self._core = mmcore
            self.streaming_started = 0
            mmcore.events.continuousSequenceAcquisitionStarted.connect(
                self._on_streaming_started
            )

        def _on_streaming_started(self) -> None:
            self.streaming_started += 1

        def detach(self) -> None:
            self._core.events.continuousSequenceAcquisitionStarted.disconnect(
                self._on_streaming_started
            )

    monkeypatch.setattr(acquire_viewers_module, "NDVPreview", FakePreview)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    assert page._viewers.preview is None

    page._live_btn.click()
    preview = page._viewers.preview
    assert isinstance(preview, FakePreview)
    assert page._viewers._preview_dock is not None
    assert page._viewers._preview_dock.windowTitle() == "Preview"
    assert preview.streaming_started == 1
    assert mmcore.isSequenceRunning()

    page._live_btn.click()
    assert not mmcore.isSequenceRunning()


def test_snap_and_live_apply_the_active_channel_capture_settings(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePreview(QWidget):
        # the real preview announces a snap it displayed; AcquireViewersManager
        # connects to it to bring the Preview tab back to the front
        snapShown = Signal()
        snapRecorded = Signal(object)

        def __init__(
            self,
            mmcore: CMMCorePlus,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)

        def detach(self) -> None:
            pass

    def run_worker_now(func: Callable[[], None], **_: object) -> None:
        func()

    monkeypatch.setattr(acquire_viewers_module, "NDVPreview", FakePreview)
    monkeypatch.setattr(acquire_toolbar_module, "create_worker", run_worker_now)

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    config = tuple(mmcore.getAvailableConfigs("Channel"))[-1]
    exposure = 23.5
    source_device, source_property = "Camera", "TestProperty1"
    source_group = next(
        label
        for label, pairs in find_light_sources(mmcore).items()
        if pairs == [(source_device, source_property)]
    )
    intensity = mmcore.getPropertyUpperLimit(source_device, source_property)
    channel_settings_store(mmcore).set(
        "Channel",
        config,
        {
            "exposure": exposure,
            "light_source": source_group,
            "intensity": intensity,
        },
    )
    baseline_intensity = mmcore.getPropertyLowerLimit(source_device, source_property)

    def reset_core() -> None:
        # The preset is set on the microscope (e.g. from the Channels panel or
        # Groups & Presets), but not its exposure and light source: those must
        # be applied at capture time, which is what this verifies.
        mmcore.setConfig("Channel", config)
        mmcore.setExposure(5)
        mmcore.setProperty(source_device, source_property, baseline_intensity)

    def capture_settings() -> tuple[str, float, float]:
        return (
            mmcore.getCurrentConfig("Channel"),
            mmcore.getExposure(),
            float(mmcore.getProperty(source_device, source_property)),
        )

    snapped: list[tuple[str, float, float]] = []
    mmcore.events.imageSnapped.connect(lambda: snapped.append(capture_settings()))
    reset_core()
    page._snap_btn.click()
    assert snapped[0][0] == config
    assert snapped[0][1:] == pytest.approx((exposure, intensity))
    captured = capture_settings()
    assert captured[0] == config
    assert captured[1:] == pytest.approx((exposure, intensity))

    started: list[tuple[str, float, float]] = []
    mmcore.events.continuousSequenceAcquisitionStarted.connect(
        lambda: started.append(capture_settings())
    )
    reset_core()
    page._live_btn.click()
    assert started[0][0] == config
    assert started[0][1:] == pytest.approx((exposure, intensity))
    captured = capture_settings()
    assert captured[0] == config
    assert captured[1:] == pytest.approx((exposure, intensity))
    page._live_btn.click()
    assert not mmcore.isSequenceRunning()


def test_acquire_page_adds_sink_backed_mda_tab(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Emitter:
        def emit(self) -> None:
            pass

    class FakeViewer:
        def __init__(self, data: object, /, **kwargs: object) -> None:
            self.data = data
            self.kwargs = kwargs
            self.display_model = SimpleNamespace(current_index={})
            self.data_wrapper = SimpleNamespace(
                dims_changed=Emitter(), data_changed=Emitter()
            )
            self._widget = QWidget()
            self.closed = False

        def widget(self) -> QWidget:
            return self._widget

        def set_acquisition_running(self, running: bool) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(acquire_viewers_module, "MMArrayViewer", FakeViewer)
    set_theme(DARK_THEME)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    mmcore.mda.run(
        useq.MDASequence(channels=(useq.Channel(config="DAPI", exposure=10),)),
        output="memory",
    )
    qtbot.wait(20)

    assert page._viewers._active_dock is not None
    assert page._viewers._active_dock.windowTitle().startswith("MDA ")
    viewer = page._viewers.active_viewer
    assert isinstance(viewer, FakeViewer)
    assert viewer.data is not None

    dock = page._viewers._active_dock
    dock.closeDockWidget()
    assert page._viewers.active_viewer is None
    assert viewer.closed


def test_live_mda_recalls_lut_by_channel_in_next_viewer(
    mmcore: CMMCorePlus, qtbot: QtBot, settings: Settings
) -> None:
    """A user's channel color follows its identity, not its prior array index."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    mmcore.mda.run(
        useq.MDASequence(
            channels=(
                useq.Channel(group="Channel", config="DAPI", exposure=1),
                useq.Channel(group="Channel", config="FITC", exposure=1),
            )
        ),
        output="memory",
    )
    first = page._viewers.active_viewer
    assert first is not None
    first.display_model.luts[0].cmap = Colormap("cyan")
    assert settings.channel_lut("Channel", "DAPI") == "cmap:cyan"

    mmcore.mda.run(
        useq.MDASequence(
            channels=(
                useq.Channel(group="Channel", config="FITC", exposure=1),
                useq.Channel(group="Channel", config="DAPI", exposure=1),
            )
        ),
        output="memory",
    )
    second = page._viewers.active_viewer
    assert second is not None and second is not first
    assert second.display_model.luts[1].cmap.name == "cmap:cyan"
    assert second.display_model.luts[0].cmap.name != "cmap:cyan"


def test_acquire_viewer_follows_time_and_grid_axes(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed grid keeps independent ``t`` and flattened ``p`` controls."""

    class Emitter:
        def emit(self) -> None:
            pass

    class FakeViewer:
        def __init__(self, data: object, /, **kwargs: object) -> None:
            self.data = data
            self.display_model = SimpleNamespace(current_index={})
            self.data_wrapper = SimpleNamespace(
                dims_changed=Emitter(), data_changed=Emitter()
            )
            self._widget = QWidget()

        def widget(self) -> QWidget:
            return self._widget

        def set_acquisition_running(self, running: bool) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(acquire_viewers_module, "MMArrayViewer", FakeViewer)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    requested = useq.MDASequence(
        axis_order=tuple("ptgc"),
        stage_positions=(useq.AbsolutePosition(x=-256.005, y=256.005, z=0.0),),
        grid_plan=useq.GridRowsColumns(
            fov_width=512.0, fov_height=512.0, rows=2, columns=2
        ),
        channels=(useq.Channel(config="Cy5", exposure=0.1),),
        time_plan=useq.TIntervalLoops(interval=timedelta(0), loops=5),
    )
    page.mda_widget.setValue(requested)
    assert page.mda_widget.value().axis_order == tuple("ptgc")

    # The plan runs exactly as entered, non-adjacent p/g and all: with a single
    # stage position the grid is the only thing that varies, so ome-writers puts
    # the flattened position dimension in g's slot instead of demanding that the
    # two axes be adjacent.
    with patch.object(mmcore, "run_mda") as run_mda:
        page.mda_widget.execute_mda("memory")
    executed = run_mda.call_args.args[0]
    assert executed.axis_order == tuple("ptgc")

    mmcore.mda.run(requested, output="memory")
    qtbot.waitUntil(
        lambda: bool(
            page._viewers.active_viewer
            and page._viewers.active_viewer.display_model.current_index.get("t") == 4
            and page._viewers.active_viewer.display_model.current_index.get("p") == 3
        )
    )

    viewer = page._viewers.active_viewer
    assert isinstance(viewer, FakeViewer)
    assert viewer.data.dims[:2] == ("t", "p")
    assert viewer.data.shape[:2] == (5, 4)


def test_acquire_viewer_close_reclaims_space_without_moving_mda(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Viewer relayout stays inside the nested manager and reclaims dead space."""

    class Emitter:
        def emit(self) -> None:
            pass

    class FakeViewer:
        def __init__(self, data: object, /, **kwargs: object) -> None:
            self.data = data
            self.display_model = SimpleNamespace(current_index={})
            self.data_wrapper = SimpleNamespace(
                dims_changed=Emitter(), data_changed=Emitter()
            )
            self._widget = QWidget()
            self.closed = False

        def widget(self) -> QWidget:
            return self._widget

        def set_acquisition_running(self, running: bool) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(acquire_viewers_module, "MMArrayViewer", FakeViewer)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 900)
    page.show()
    qtbot.waitExposed(page)
    qtbot.waitUntil(lambda: page._mda_width_locked_at_real_size, timeout=10000)
    page.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already

    mmcore.mda.run(
        useq.MDASequence(channels=(useq.Channel(config="DAPI", exposure=10),)),
        output="memory",
    )
    qtbot.wait(20)

    dock = page._viewers._active_dock
    assert dock is not None
    viewer = page._viewers.active_viewer
    assert isinstance(viewer, FakeViewer)
    DF = CDockWidget.DockWidgetFeature
    assert dock.features().value & DF.DockWidgetDeleteOnClose.value

    mda_area = page._mda_dock.dockAreaWidget()
    tools_area = page._tools_dock_area
    assert mda_area is not None and tools_area is not None
    mda_width_before = mda_area.width()
    right_width_before = tools_area.width()

    # Split another viewer beside the active one inside the nested manager.
    # Emptying that split area must not affect either outer tools column.
    second = CDockWidget(page._viewer_dock_manager, "Viewer2")
    second.setWidget(QWidget())
    second.setFeature(DF.DockWidgetDeleteOnClose, True)
    page._viewer_dock_manager.addDockWidget(
        DockWidgetArea.RightDockWidgetArea, second, dock.dockAreaWidget()
    )
    qtbot.wait(20)
    second.closeDockWidget()
    qtbot.wait(20)

    assert page._viewers.active_viewer is viewer
    assert not viewer.closed
    assert mda_area.width() == mda_width_before
    assert tools_area.width() == right_width_before

    # Closing one side of an inner split should let its sibling reclaim the
    # space, and a later viewer should tab into that remaining area.
    third = CDockWidget(page._viewer_dock_manager, "Viewer3")
    third.setWidget(QWidget())
    third.setFeature(DF.DockWidgetDeleteOnClose, True)
    page._viewer_dock_manager.addDockWidget(
        DockWidgetArea.RightDockWidgetArea, third, dock.dockAreaWidget()
    )
    qtbot.wait(20)
    third_area = third.dockAreaWidget()
    assert third_area is not None
    third_width_before = third_area.width()

    dock.closeDockWidget()
    qtbot.wait(20)

    assert page._viewers.active_viewer is None
    assert viewer.closed
    assert third_area.width() > third_width_before * 1.5
    assert mda_area.width() == mda_width_before
    assert tools_area.width() == right_width_before

    fourth = page._viewers._new_dock("Viewer4")
    fourth.setWidget(QWidget())
    assert fourth.dockAreaWidget() is third_area


def test_acquire_new_viewer_split_is_equal(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """Dragging one of two viewer tabs aside creates an equal 50/50 split."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1200, 800)
    page.show()
    qtbot.waitExposed(page)

    first = page._viewers._new_dock("Viewer1")
    first.setWidget(QWidget())
    second = page._viewers._new_dock("Viewer2")
    second.setWidget(QWidget())
    shared_area = first.dockAreaWidget()
    assert shared_area is not None
    assert second.dockAreaWidget() is shared_area

    # Disable ADS's programmatic-insertion helper so this specifically verifies
    # our relocation fallback instead of merely retesting the global flag.
    flag = CDockManager.eConfigFlag.EqualSplitOnInsertion
    CDockManager.setConfigFlag(flag, False)
    try:
        page._viewer_dock_manager.addDockWidget(
            DockWidgetArea.RightDockWidgetArea, second, shared_area
        )
        qtbot.wait(20)
    finally:
        CDockManager.setConfigFlag(flag, True)

    second_area = second.dockAreaWidget()
    assert second_area is not None and second_area is not shared_area
    splitter = second_area.parentWidget()
    assert isinstance(splitter, QSplitter)
    first_size, second_size = splitter.sizes()
    assert abs(first_size - second_size) <= 1


def test_acquire_viewer_record_shares_the_sink_frame_metadata(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live record exports the sink's own per-frame metadata.

    The sink records exactly what it writes, skipped frames included, and a
    later run starts a new list instead of clearing the one an open viewer holds.
    """

    class Emitter:
        def emit(self) -> None:
            pass

    class FakeViewer:
        def __init__(self, data: object, /, **kwargs: object) -> None:
            self.data = data
            self.display_model = SimpleNamespace(current_index={})
            self.data_wrapper = SimpleNamespace(
                dims_changed=Emitter(), data_changed=Emitter()
            )
            self._widget = QWidget()

        def widget(self) -> QWidget:
            return self._widget

        def set_acquisition_running(self, running: bool) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(acquire_viewers_module, "MMArrayViewer", FakeViewer)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    sequence = useq.MDASequence(
        channels=(useq.Channel(config="DAPI", exposure=10),),
        time_plan=useq.TIntervalLoops(interval=timedelta(0), loops=2),
    )
    manager = page._viewers

    def _run() -> AcquisitionRecord:
        mmcore.mda.run(sequence, output="memory")
        qtbot.wait(20)
        dock = manager._active_dock
        assert dock is not None
        record = manager._records[dock].acquisition
        assert record is not None
        sink = mmcore.mda.get_sink()
        assert isinstance(sink, OmeWritersSink)
        assert record.frame_meta is sink.frame_metadata
        # enables the viewer's metadata dialog
        viewer = cast("Any", manager._records[dock].viewer)
        assert viewer.data_origin == DataOrigin("In memory")
        return record

    first = _run()
    assert first.summary_meta is not None
    assert len(first.frame_meta) == 2
    assert all(m is not None for m in first.frame_meta)

    second = _run()
    assert second.frame_meta is not first.frame_meta
    assert len(first.frame_meta) == 2


class _FakeViewer:
    """Minimal ndv.ArrayViewer stand-in shared by the release_sink tests below."""

    def __init__(self, data: object, /, **kwargs: object) -> None:
        self.data = data
        self.display_model = SimpleNamespace(current_index={})
        self.data_wrapper = SimpleNamespace(
            dims_changed=SimpleNamespace(emit=lambda: None),
            data_changed=SimpleNamespace(emit=lambda: None),
        )
        self._widget = QWidget()

    def widget(self) -> QWidget:
        return self._widget

    def set_acquisition_running(self, running: bool) -> None:
        pass

    def close(self) -> None:
        pass


def test_acquire_closing_viewer_releases_its_sink(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing a finished run's only viewer must free the runner's sink.

    Otherwise a "memory" (scratch-backed) run's data -- and any files it
    spilled to disk -- stays alive until the *next* run overwrites
    `MDARunner._sink`, even though nothing references it anymore.
    """
    monkeypatch.setattr(acquire_viewers_module, "MMArrayViewer", _FakeViewer)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    mmcore.mda.run(
        useq.MDASequence(channels=(useq.Channel(config="DAPI", exposure=10),)),
        output="memory",
    )
    qtbot.wait(20)

    dock = page._viewers._active_dock
    assert dock is not None
    sink = page._viewers._records[dock].sink
    assert sink is not None
    assert mmcore.mda.get_sink() is sink

    dock.closeDockWidget()
    qtbot.wait(20)

    assert mmcore.mda.get_sink() is None


def test_acquire_closing_old_viewer_keeps_newer_run(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing an older run's viewer must never drop a newer run's data.

    The runner only ever remembers the *latest* sink -- by the time a second
    run finishes, it has already forgotten the first one -- so releasing by
    identity (record.sink is the runner's current sink) must be a no-op here.
    """
    monkeypatch.setattr(acquire_viewers_module, "MMArrayViewer", _FakeViewer)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    mmcore.mda.run(
        useq.MDASequence(channels=(useq.Channel(config="DAPI", exposure=10),)),
        output="memory",
    )
    qtbot.wait(20)
    first_dock = page._viewers._active_dock
    assert first_dock is not None
    first_sink = page._viewers._records[first_dock].sink
    assert first_sink is not None

    mmcore.mda.run(
        useq.MDASequence(channels=(useq.Channel(config="FITC", exposure=10),)),
        output="memory",
    )
    qtbot.wait(20)
    second_sink = mmcore.mda.get_sink()
    assert second_sink is not None
    assert second_sink is not first_sink

    first_dock.closeDockWidget()
    qtbot.wait(20)

    assert mmcore.mda.get_sink() is second_sink


def test_acquire_closing_active_viewer_mid_run_defers_release(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A running acquisition's sink must survive closing its own viewer.

    release_sink() refuses to drop a sink while `is_running()` is True (it's
    still being written to); the manager should retry once sequenceFinished
    confirms the run is actually done.
    """
    monkeypatch.setattr(acquire_viewers_module, "MMArrayViewer", _FakeViewer)
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    sequence = useq.MDASequence(channels=(useq.Channel(config="DAPI", exposure=10),))
    mmcore.mda.run(sequence, output="memory")
    qtbot.wait(20)

    manager = page._viewers
    dock = manager._active_dock
    assert dock is not None
    sink = manager._records[dock].sink
    assert sink is not None

    still_running = {"value": True}
    monkeypatch.setattr(mmcore.mda, "is_running", lambda: still_running["value"])

    dock.closeDockWidget()
    qtbot.wait(20)

    assert manager._pending_release is sink
    assert mmcore.mda.get_sink() is sink  # not released while "running"

    still_running["value"] = False
    manager._on_sequence_finished(sequence)

    assert manager._pending_release is None
    assert mmcore.mda.get_sink() is None


def _resized_splitter_sizes(
    page: AcquirePage, area: CDockAreaWidget, width: int
) -> list[int]:
    """Current splitter sizes for *area*'s splitter with *area*'s slot set to *width*.

    ``setSplitterSizes`` needs one entry per *current* child of that specific
    splitter (2 columns if only MDA/central exist, 3 once the tools column is
    open too) -- built from the live sizes rather than assumed, so this stays
    correct regardless of how many columns are open.
    """
    sizes = list(page._dock_manager.splitterSizes(area))
    splitter = area.parentWidget()
    assert isinstance(splitter, QSplitter)
    idx = splitter.indexOf(area)
    freed = sizes[idx] - width
    sizes[idx] = width
    # Give the freed/needed space to another column so the total is unchanged.
    other = 0 if idx != 0 else 1
    sizes[other] += freed
    return sizes


def _park_real_cursor_away() -> None:
    """Move the real global cursor off of any splitter handle after a drag.

    On a real platform (confirmed inert under the offscreen test platform,
    which is exactly why this can't be verified locally), ``QTest`` mouse
    simulation warps the real system cursor, not just synthetic per-widget
    events -- so without this, wherever a drag left the real cursor can
    bleed into whatever ``AcquirePage`` gets constructed next. Two pages
    built with the same default geometry, as the restore-path tests below
    do, can easily place a handle at the exact screen position a previous
    one's drag left the real cursor at; ``_update_width_handle_hover``'s
    poll would then read that as a live hover on a column nobody is
    actually touching, unlock it, and never see anything move the
    (nonexistent) real pointer back off again to re-lock it.
    """
    QCursor.setPos(QPoint(-10_000, -10_000))


def _assert_column_resists_relayout_but_stays_draggable(
    page: AcquirePage, qtbot: QtBot, area: CDockAreaWidget, new_width: int
) -> None:
    """Shared body for the MDA / tools-column width-lock regression tests below."""
    starting_width = area.width()
    assert area.minimumWidth() == area.maximumWidth() == starting_width

    # A direct, deliberate attempt to resize it away from the locked width
    # must be clamped straight back -- exercising the same splitter API ADS
    # itself uses internally when it recomputes proportions.
    page._dock_manager.setSplitterSizes(area, _resized_splitter_sizes(page, area, 50))
    assert area.width() == starting_width

    # A real drag: press the handle (unlocks), resize (as the splitter would
    # live, mid-drag), release (re-locks at wherever the user left it).
    handle = next(h for h, a in page._width_locked_areas.items() if a is area)
    assert isinstance(handle, QWidget)
    # A fixed-width neighbor can prevent the real platform from targeting the
    # handle at all. The cursor poll must unlock while nearby, then re-lock at
    # the current width after the pointer leaves.
    with patch("pymmcore_gui.widgets._acquire.QCursor") as cursor_cls:
        cursor_cls.pos.return_value = handle.mapToGlobal(handle.rect().center())
        page._update_width_handle_hover()
        assert area.minimumWidth() == 0
        cursor_cls.pos.return_value = QPoint(-10_000, -10_000)
        page._update_width_handle_hover()
        assert area.minimumWidth() == area.maximumWidth() == starting_width

    splitter = area.parentWidget()
    assert isinstance(splitter, QSplitter)
    area_idx = splitter.indexOf(area)
    delta = new_width - starting_width
    if area_idx > 0:
        delta = -delta
    start = handle.rect().center()
    end = start + QPoint(delta, 0)

    qtbot.mousePress(  # type: ignore[no-untyped-call]
        handle, Qt.MouseButton.LeftButton, pos=start
    )
    assert area.minimumWidth() == 0
    qtbot.mouseMove(handle, pos=end)  # type: ignore[no-untyped-call]
    assert area.width() == new_width
    qtbot.mouseRelease(  # type: ignore[no-untyped-call]
        handle, Qt.MouseButton.LeftButton, pos=end
    )
    _park_real_cursor_away()
    assert area.minimumWidth() == area.maximumWidth() == new_width
    assert area.width() == new_width

    # The new, user-chosen width is itself just as resistant to relayout.
    page._dock_manager.setSplitterSizes(area, _resized_splitter_sizes(page, area, 50))
    assert area.width() == new_width


def test_acquire_mda_dock_width_resists_relayout_but_stays_draggable(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The MDA dock area's width resists relayout, but a real drag can change it.

    Viewer relayout is now isolated in the nested viewer manager, but changes
    to areas in the outer MDA/tools manager can still recompute that manager's
    splitter proportions. A *reactive* fix (re-applying
    ``setSplitterSizes`` after the fact, even across several deferred
    event-loop turns) proved unreliable in practice: it's a race against
    ADS's own relayout passes, which can be arbitrarily delayed. The actual
    fix (``AcquirePage._install_width_lock``) instead keeps
    ``minimumWidth == maximumWidth`` on the locked dock area at all times --
    a hard Qt layout constraint a splitter must respect in *any* layout
    pass, regardless of what triggers it or when -- except for the exact
    duration of a real mouse drag on the handle to its right, caught via
    ``eventFilter`` (mouse press unlocks; release re-locks at the new
    width). This verifies both halves directly: an explicit, deliberate attempt
    to resize the splitter away from the locked width has no effect while
    locked, and a simulated press-drag-release on the handle both unlocks it
    for the drag and re-locks it at the resulting (user-chosen) width
    afterward.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 900)
    page.setMinimumWidth(1400)
    page.panel_button(PanelKey.MDA).click()
    page.show()
    qtbot.waitExposed(page)
    # AcquirePage is constructed standalone here, before it has real window
    # geometry, so its one-time initial pin/lock (in __init__) captured a too
    # small width; showEvent schedules a debounced re-pin (see
    # ``_schedule_width_settle``) that fires once geometry stops changing,
    # same as it would for the real app's startup. Wait for it to settle.
    qtbot.waitUntil(lambda: page._mda_width_locked_at_real_size, timeout=10000)

    mda_area = page._mda_dock.dockAreaWidget()
    assert mda_area is not None
    assert mda_area.width() == _MDA_DOCK_WIDTH
    _assert_column_resists_relayout_but_stays_draggable(page, qtbot, mda_area, 500)


def test_acquire_tools_dock_is_always_resizable(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The tools column never depends on hover detection to become resizable."""
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 900)
    page.show()
    qtbot.waitExposed(page)
    qtbot.waitUntil(lambda: page._mda_width_locked_at_real_size, timeout=10000)

    page.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    tools_area = page._tools_dock_area
    assert tools_area is not None
    tools_column = page._column_widget(tools_area)
    expected_width = _default_tools_width(page._dock_manager.width())
    qtbot.waitUntil(lambda: tools_column.width() == expected_width, timeout=2000)
    starting_width = tools_column.width()
    assert starting_width > 0
    assert tools_column.minimumWidth() == 0
    assert tools_column.maximumWidth() == QWIDGETSIZE_MAX
    assert tools_column not in page._width_locked_areas.values()

    target_width = max(100, starting_width - 100)
    page._dock_manager.setSplitterSizes(
        tools_area, _resized_splitter_sizes(page, tools_area, target_width)
    )
    assert tools_column.width() == target_width


def test_column_widget_locates_top_splitter_child_through_nesting(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """``_column_widget`` finds the outer splitter's direct child at any depth.

    Regression test for two bugs, both only reproducible on a real,
    non-offscreen display:

    1. Restoring a layout whose tools column held more than one *stacked*
       (non-tabbed) area -- e.g. Camera ROI split out below Groups & Presets
       rather than tabbed alongside it, exactly what ADS does on a real
       drag-and-drop split -- left the whole column permanently
       un-resizable. ``_install_width_lock`` used to lock whichever single
       ``CDockAreaWidget`` ``_resolve_tools_dock_area`` happened to find.
       That's fine while every right-side panel stays tabbed together in one
       area, but a vertical splitter forces every stacked child to share its
       width -- so locking just *one* of several stacked areas to a fixed
       width transitively locked the *whole* column to that width forever,
       with no boundary left to unlock through (the eventFilter was watching
       the divider between the stacked panels, not the actual column-width
       handle).

    2. The first fix for (1) assumed the MDA column could never itself be
       split this way, and used ``self._mda_dock.dockAreaWidget()`` as a
       fixed anchor to identify the outer splitter. That assumption doesn't
       hold -- ADS lets a user stack a panel onto MDA's column exactly like
       any other. The current version doesn't reference MDA (or any other
       specific dock) at all: it climbs until the next splitter up is no
       longer itself nested in another splitter, which identifies the outer
       (MDA / center / right) splitter structurally, symmetric across every
       column.

    Built from plain ``QSplitter``/``QWidget`` stand-ins rather than an
    actual ADS split: splitting a dock area for real (``addDockWidget`` into
    a *new* area, as opposed to tabbing into an existing one) reproducibly
    crashes under this automated harness -- see ``_configure_ads`` -- so
    real ADS rearranging stays a manual smoke-test item here too. This
    instead verifies the tree-walking logic directly.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)

    outer = QSplitter(Qt.Orientation.Horizontal)
    qtbot.addWidget(outer)

    # Left (MDA) column: split into two stacked areas -- case 2 above.
    left = QSplitter(Qt.Orientation.Vertical)
    left_area_a = QWidget()
    left_area_b = QWidget()
    left.addWidget(left_area_a)
    left.addWidget(left_area_b)

    # Center column: ADS wraps even an *unsplit* column in a chain of
    # single-child splitters in practice -- verify the walk isn't fooled
    # into stopping one level early by that extra wrapping.
    center_outer_wrap = QSplitter(Qt.Orientation.Vertical)
    center_inner_wrap = QSplitter(Qt.Orientation.Horizontal)
    center_area = QWidget()
    center_inner_wrap.addWidget(center_area)
    center_outer_wrap.addWidget(center_inner_wrap)

    # Right column: split into two stacked areas -- case 1 above.
    right = QSplitter(Qt.Orientation.Vertical)
    right_area_a = QWidget()
    right_area_b = QWidget()
    right.addWidget(right_area_a)
    right.addWidget(right_area_b)

    outer.addWidget(left)
    outer.addWidget(center_outer_wrap)
    outer.addWidget(right)

    # Every stacked area in a split column resolves to that column's
    # wrapping splitter -- left (MDA) and right alike, no special-casing.
    assert page._column_widget(cast("CDockAreaWidget", left_area_a)) is left
    assert page._column_widget(cast("CDockAreaWidget", left_area_b)) is left
    assert page._column_widget(cast("CDockAreaWidget", right_area_a)) is right
    assert page._column_widget(cast("CDockAreaWidget", right_area_b)) is right
    # An unsplit column resolves to the outer splitter's direct child, no
    # matter how many redundant single-child wrapper splitters ADS put
    # between it and the area itself.
    assert (
        page._column_widget(cast("CDockAreaWidget", center_area)) is center_outer_wrap
    )


def test_acquire_layout_round_trip(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """save_layout()/restore_layout() round-trip the open panels onto a fresh page."""
    page_a = AcquirePage(mmcore)
    qtbot.addWidget(page_a)
    page_a.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    page_a.panel_button(PanelKey.EXCEPTION_LOG).click()

    saved = page_a.current_layout()
    state, keys = saved.dock_state, saved.panels
    assert state is not None
    assert keys == {
        PanelKey.PRESETS,
        PanelKey.EXCEPTION_LOG,
    }

    page_b = AcquirePage(mmcore)
    qtbot.addWidget(page_b)
    assert page_b.restore_layout(state, keys)

    assert page_b.open_panels() == keys
    for key in keys:
        assert page_b.panel_button(key).isChecked()
    # Console was never opened on page_a, so restoring must not force every
    # registered panel open -- laziness survives a restore.
    assert page_b.panel_widget(PanelKey.CONSOLE) is None


def test_reopening_a_panel_left_behind_by_a_layout_switch_stays_docked(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A panel not part of the just-applied layout must not float when reopened.

    Repro: open Stages (docks normally), then live-switch to a saved layout
    that never had Stages open -- restore_layout()'s underlying
    CDockManager.restoreState() can't find Stages in that layout, so it
    drops the dock's area/container entirely rather than merely closing it.
    Reopening it from the toolbar button used to reveal it as a stray
    floating window instead of docking it back where a fresh open would.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.show()
    qtbot.waitExposed(page)

    # The default arrangement never has Stages open.
    layout_without_stages = page.current_layout()
    assert PanelKey.STAGES not in layout_without_stages.panels

    page.panel_button(PanelKey.STAGES).click()
    dock = page.panel_dock(PanelKey.STAGES)
    assert dock is not None
    assert not dock.isFloating()

    assert page.apply_layout(layout_without_stages)
    assert page.panel_dock(PanelKey.STAGES) is dock  # same dock, left dangling

    page.panel_button(PanelKey.STAGES).setChecked(True)
    assert not dock.isFloating()
    assert dock.dockAreaWidget() is not None


def test_acquire_layout_round_trip_restores_open_stage_devices(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The Stages panel's open devices are part of the saved layout.

    They live in the panel's own nested dock manager, which
    ``CDockManager.saveState()`` on the outer manager can't see -- so they
    need their own round trip through ``AcquireLayout.stage_devices``.
    """
    page_a = AcquirePage(mmcore)
    qtbot.addWidget(page_a)
    page_a._set_stage_kind(StageKind.PER_DEVICE)
    page_a.panel_button(PanelKey.STAGES).click()
    panel_a = page_a.panel_widget(PanelKey.STAGES)
    assert isinstance(panel_a, StagesPanel)
    panel_a._add_stage("XY")
    panel_a._add_stage("Z1")

    saved = page_a.current_layout()
    assert saved.stage_devices == {"XY", "Z1"}

    page_b = AcquirePage(mmcore)
    qtbot.addWidget(page_b)
    assert page_b._stage_kind == StageKind.XYZ  # a fresh page still defaults to xyz
    assert page_b.restore_layout(
        saved.dock_state, saved.panels, saved.stage_devices, saved.stage_kind
    )
    assert page_b._stage_kind == StageKind.PER_DEVICE

    panel_b = page_b.panel_widget(PanelKey.STAGES)
    assert isinstance(panel_b, StagesPanel)
    assert panel_b.open_devices() == {"XY", "Z1"}


def test_acquire_layout_restore_skips_stage_devices_missing_from_config(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A saved stage device the current config doesn't have is skipped, not an error.

    E.g. restoring the same named layout after switching to a configuration
    with fewer stages than the one it was saved under.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page._set_stage_kind(StageKind.PER_DEVICE)
    page.panel_button(PanelKey.STAGES).click()

    saved = page.current_layout()
    assert saved.dock_state is not None
    assert page.restore_layout(
        saved.dock_state, saved.panels, {"XY", "NotALoadedStage"}, saved.stage_kind
    )

    panel = page.panel_widget(PanelKey.STAGES)
    assert isinstance(panel, StagesPanel)
    assert panel.open_devices() == {"XY"}


def test_acquire_restore_collapses_an_expanded_auto_hide_panel(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A side-bar-pinned panel that was expanded when saved reopens collapsed.

    ``CDockManager.restoreState`` faithfully replays every detail of the
    saved arrangement, including an auto-hide flyout being expanded on
    screen at the instant the layout was saved. A pinned panel reads as
    "tucked away" -- reopening the app (or switching layouts) shouldn't pop
    it back open on its own.
    """
    page_a = AcquirePage(mmcore)
    page_a.resize(1400, 900)
    qtbot.addWidget(page_a)
    page_a.show()
    page_a.panel_button(PanelKey.EXCEPTION_LOG).click()
    dock = page_a.panel_dock(PanelKey.EXCEPTION_LOG)
    assert dock is not None
    dock.setAutoHide(True, SideBarLocation.SideBarTop)
    container = dock.autoHideDockContainer()
    assert container is not None
    container.collapseView(False)  # expand the flyout, as if the user opened it
    assert container.isVisible()

    saved = page_a.current_layout()
    assert saved.dock_state is not None

    page_b = AcquirePage(mmcore)
    page_b.resize(1400, 900)
    qtbot.addWidget(page_b)
    page_b.show()
    assert page_b.restore_layout(saved.dock_state, saved.panels)

    dock_b = page_b.panel_dock(PanelKey.EXCEPTION_LOG)
    assert dock_b is not None
    assert dock_b.isAutoHide()  # still pinned to the sidebar
    container_b = dock_b.autoHideDockContainer()
    assert container_b is not None
    assert not container_b.isVisible()  # ...but collapsed, not popped open


def test_acquire_restored_tools_dock_is_resizable(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A tools column restored on relaunch has no stale fixed-width constraint."""
    page_a = AcquirePage(mmcore)
    page_a.resize(1400, 900)
    page_a.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    saved = page_a.current_layout()
    state, keys = saved.dock_state, saved.panels
    assert state is not None

    page_a.close()
    page_a.deleteLater()

    page_b = AcquirePage(mmcore)
    qtbot.addWidget(page_b)
    page_b.resize(1400, 900)
    assert page_b.restore_layout(state, keys)
    page_b.show()
    qtbot.waitExposed(page_b)
    qtbot.waitUntil(lambda: page_b._mda_width_locked_at_real_size, timeout=10000)

    tools_area = page_b._tools_dock_area
    assert tools_area is not None
    tools_column = page_b._column_widget(tools_area)
    assert tools_column.minimumWidth() == 0
    assert tools_column.maximumWidth() == QWIDGETSIZE_MAX
    starting_width = tools_column.width()
    # wider: narrower may hit the column's own minimum (its tab bar's width)
    target_width = starting_width + 100
    page_b._dock_manager.setSplitterSizes(
        tools_area, _resized_splitter_sizes(page_b, tools_area, target_width)
    )
    assert tools_column.width() == target_width


def test_acquire_repairs_an_unusably_narrow_restored_tools_dock(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A previously persisted transient 60 px tools column is expanded.

    The expected widths are derived from whatever width the window actually
    ends up with (``_default_tools_width`` for the pin, ``min(width // 4,
    _TOOLS_DOCK_MAX_WIDTH)`` for the repair) rather than
    hardcoded to the requested ``resize(1400, 900)`` -- CI's real (not
    virtual/configurable) macOS/Windows runner displays can silently clamp a
    top-level window smaller than requested, unlike a local dev machine.
    """
    page_a = AcquirePage(mmcore)
    page_a.resize(1400, 900)
    page_a.show()
    qtbot.waitExposed(page_a)
    qtbot.waitUntil(lambda: page_a._mda_width_locked_at_real_size, timeout=10000)
    page_a.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    tools_area = page_a._tools_dock_area
    assert tools_area is not None
    tools_column = page_a._column_widget(tools_area)
    expected_pinned_width_a = _default_tools_width(page_a._dock_manager.width())
    qtbot.waitUntil(
        lambda: tools_column.width() == expected_pinned_width_a, timeout=2000
    )
    page_a._dock_manager.setSplitterSizes(
        tools_area, _resized_splitter_sizes(page_a, tools_area, 60)
    )
    assert tools_column.width() == 60
    saved = page_a.current_layout()
    state, keys = saved.dock_state, saved.panels
    assert state is not None

    page_a.close()
    page_a.deleteLater()

    page_b = AcquirePage(mmcore)
    qtbot.addWidget(page_b)
    page_b.resize(1400, 900)
    assert page_b.restore_layout(state, keys)
    page_b.show()
    qtbot.waitExposed(page_b)
    qtbot.waitUntil(lambda: page_b._mda_width_locked_at_real_size, timeout=10000)

    restored_area = page_b._tools_dock_area
    assert restored_area is not None
    restored_column = page_b._column_widget(restored_area)
    expected_repair_width_b = min(
        page_b._dock_manager.width() // 4, _TOOLS_DOCK_MAX_WIDTH
    )
    # A range, not an equality. The repair aims for its own target width but can
    # only take what the donor column has to spare above its own minimum --
    # and on a runner that clamped the window below the requested size, that
    # target is smaller still. What must hold either way: the corrupt 60 px
    # was expanded, and the repair never overshoots the target -- unless the
    # column's own minimum width (which depends on the platform) exceeds it.
    upper = max(expected_repair_width_b, restored_column.minimumSizeHint().width())
    assert 60 < restored_column.width() <= upper
    assert restored_column.minimumWidth() == 0
    assert restored_column.maximumWidth() == QWIDGETSIZE_MAX


def test_acquire_opening_a_panel_widens_an_unusable_column(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Opening a tool panel must never leave the column at ADS's 47--60px sliver.

    Regression test for the reported "why is Groups and Presets tiny?".
    ``_add_side_dock`` pins the width only when it *creates* the column, so
    every other way a panel gets shown -- re-showing a dock that already
    exists (``_toggle_panel`` calls ``toggleView`` and never reaches
    ``_add_side_dock``), or tabbing into a column that is already a sliver --
    used to leave it unusable, with no way back except dragging it.

    The sliver is forced here rather than provoked through a real
    close/reopen: on the offscreen test platform ADS happens to lay a
    re-shown column out at a usable width anyway, so only a real display
    reproduces the original report. What this pins down is the behaviour that
    fixes it -- opening a panel widens a below-floor column -- which is
    platform independent.

    The target itself, not a hardcoded floor, is what the assertions compare
    against: CI's headless display (real, just small and fixed-resolution --
    see the other width tests in this file) can silently clamp the requested
    1400px window, in which case ``min(dm.width() // 4, _TOOLS_DOCK_MAX_WIDTH)``
    -- the same number ``_widen_unusable_tools_column`` aims for -- can itself
    land under the usability floor. The widen still helps in that case; it
    just can't promise reaching a floor the window has no room for.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 900)
    page.show()
    qtbot.waitExposed(page)
    qtbot.waitUntil(lambda: page._mda_width_locked_at_real_size, timeout=10000)

    tools_area = page._tools_dock_area
    assert tools_area is not None
    column = page._column_widget(tools_area)
    target = min(page._dock_manager.width() // 4, _TOOLS_DOCK_MAX_WIDTH)

    # Pre-build the dock so the re-show path (toggleView, not addDockWidget)
    # is exercised: addDockWidget schedules an ADS layout pass that can race
    # with _widen_tools_column_soon on the offscreen platform.
    page.panel_button(PanelKey.EXCEPTION_LOG).setChecked(True)
    assert page.panel_dock(PanelKey.EXCEPTION_LOG) is not None
    page.panel_button(PanelKey.EXCEPTION_LOG).setChecked(False)

    page._dock_manager.setSplitterSizes(
        tools_area, _resized_splitter_sizes(page, tools_area, 60)
    )
    assert column.width() == 60

    # Re-show via toggleView -- no addDockWidget, no competing ADS layout.
    page.panel_button(PanelKey.EXCEPTION_LOG).setChecked(True)
    qtbot.waitUntil(lambda: column.width() > 60, timeout=2000)
    assert column.width() <= target
    if target >= _TOOLS_DOCK_MIN_USABLE_WIDTH:
        assert column.width() >= _TOOLS_DOCK_MIN_USABLE_WIDTH

    # A width the user chose is still theirs -- widening only ever rescues a
    # column that is below the usability floor. Only meaningful once the
    # first widen actually reached that floor -- otherwise opening another
    # panel legitimately widens it further, toward the same unreachable
    # target the first one settled for.
    if column.width() >= _TOOLS_DOCK_MIN_USABLE_WIDTH:
        usable = column.width()
        page.panel_button(PanelKey.PROPERTIES).setChecked(True)
        qtbot.wait(50)
        assert column.width() == usable


def test_acquire_narrow_column_repair_gives_up_instead_of_retrying_forever(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A column the repair cannot widen far enough must still finish settling.

    Regression test for a hang caught only on CI: the repair reported "not
    ready, retry" both when QtADS hadn't finished rebuilding the dock tree
    *and* when it simply could not widen the column any further. The second
    case recomputes identical numbers forever, so a display that clamps the
    window below the requested size (or any donor column with nothing to
    spare) left the settle timer firing every 200ms for the life of the page
    with ``_mda_width_locked_at_real_size`` never set -- so the MDA width
    lock was never installed either.

    Raising the usability floor out of reach reproduces that state without
    depending on the display size, which can't be forced below the MDA
    column's own minimum anyway.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 900)
    page.show()
    qtbot.waitExposed(page)
    qtbot.waitUntil(lambda: page._mda_width_locked_at_real_size, timeout=10000)

    tools_area = page._tools_dock_area
    assert tools_area is not None
    monkeypatch.setattr(acquire_module, "_TOOLS_DOCK_MIN_USABLE_WIDTH", 10_000)

    # Now behave as a restore does: the layout came from disk, so the settle
    # takes the repair path rather than the canonical pin.
    page._layout_restored = True
    page._mda_width_locked_at_real_size = False
    assert page._widen_unusable_tools_column() is True

    page._settle_and_lock_widths()
    assert page._mda_width_locked_at_real_size


def test_acquire_restore_does_not_repin_column_widths(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A restored layout keeps the user's widths; the one-shot pin is skipped.

    Mirrors ``test_acquire_mda_dock_width_resists_relayout_but_stays_draggable``'s
    drag simulation, but checks the *restore* path: the width a user dragged
    the MDA column to in a previous session must survive into a freshly
    constructed page, rather than being reset to the canonical
    ``_MDA_DOCK_WIDTH`` by AcquirePage's normal first-show pin.
    """
    page_a = AcquirePage(mmcore)
    qtbot.addWidget(page_a)
    page_a.resize(1400, 900)
    page_a.panel_button(PanelKey.MDA).click()
    page_a.show()
    qtbot.waitExposed(page_a)
    qtbot.waitUntil(lambda: page_a._mda_width_locked_at_real_size, timeout=10000)

    mda_area = page_a._mda_dock.dockAreaWidget()
    assert mda_area is not None
    handle = next(h for h, a in page_a._width_locked_areas.items() if a is mda_area)
    qtbot.mousePress(handle, Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    page_a._dock_manager.setSplitterSizes(
        mda_area, _resized_splitter_sizes(page_a, mda_area, 500)
    )
    qtbot.mouseRelease(handle, Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    _park_real_cursor_away()
    assert mda_area.width() == 500

    saved = page_a.current_layout()
    state, keys = saved.dock_state, saved.panels
    assert state is not None

    # Mirrors MicroManagerGUI.restore_state(): geometry is applied, then the dock
    # layout is restored, then the window is shown.
    page_b = AcquirePage(mmcore)
    qtbot.addWidget(page_b)
    page_b.resize(1400, 900)
    assert page_b.restore_layout(state, keys)
    page_b.show()
    qtbot.waitExposed(page_b)
    qtbot.waitUntil(lambda: page_b._mda_width_locked_at_real_size, timeout=10000)
    # A stray real cursor position -- left over from *any* earlier real drag,
    # in this test or another one entirely -- can park itself on page_b's own
    # handle purely by screen-coordinate coincidence and read as a live hover
    # nobody is actually performing (see _park_real_cursor_away). Parking it
    # away and giving the ever-running hover poll a moment to see that is
    # exactly the self-correction that mechanism exists for, so do that
    # before asserting on the settled state rather than assuming nothing
    # could have nudged it since waitUntil returned.
    _park_real_cursor_away()
    qtbot.wait(50)

    mda_area_b = page_b._mda_dock.dockAreaWidget()
    assert mda_area_b is not None
    # The exact width the user dragged to -- not the canonical pin, and above
    # all not zero. Asserting the concrete value matters: `!= _MDA_DOCK_WIDTH`
    # plus `min == max == width` is also satisfied by a collapsed 0px column,
    # which is precisely the bug this guards (locking a restored layout before
    # the window is first shown froze every column at min == max == 0).
    assert mda_area_b.width() == 500
    assert page_b._mda.isVisible()
    assert page_b._width_locked_areas
    assert mda_area_b.minimumWidth() == mda_area_b.maximumWidth() == 500


def test_pin_dock_widths_preserves_a_locked_custom_mda_width(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """``_pin_dock_widths`` must reuse MDA's current locked width, not the default.

    Regression test for a reported bug: a layout saved with MDA resized
    narrower and *no* tools column open (a "minimal" layout, loaded with
    ``-l``) looked fine on restore -- the visible size stayed clamped to the
    saved width -- but the moment the first tool panel was opened afterward
    (creating the tools column for the first time, via ``_add_side_dock``),
    the very next hover near the MDA/viewer boundary snapped the column back
    to the canonical default width, and moving the mouse away then locked
    that wrong width in permanently. Verified by hand against a real running
    app (before the fix: opening the first side panel after restoring a
    narrower MDA left the splitter's cached slot for MDA at the canonical
    700px even though the visible/locked width was 400px; hovering then
    unlocked and snapped to the stale 700; after the fix, both stay 400).

    ``_pin_dock_widths`` unconditionally wrote the canonical
    ``_MDA_DOCK_WIDTH`` into the splitter's *cached* slot for MDA whenever it
    ran, regardless of what MDA was actually locked to. The lock clamped what
    was *visible*, so nothing looked wrong until later, when something
    (a hover-triggered unlock) let Qt fall through to that stale cached
    value. That downstream Qt relayout isn't reliably reproducible inside the
    synthetic pytest-qt harness even when driven through a full
    ``create_mmgui`` two-window restore -- confirmed by hand -- so this
    instead asserts on ``_pin_dock_widths``' own output (what it writes into
    the splitter for MDA's slot) the moment MDA is already locked to a custom
    width, which is the actual defect and is deterministic regardless of
    platform/timing.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 900)
    page.panel_button(PanelKey.MDA).click()
    page.show()
    qtbot.waitExposed(page)
    qtbot.waitUntil(lambda: page._mda_width_locked_at_real_size, timeout=10000)

    mda_area = page._mda_dock.dockAreaWidget()
    assert mda_area is not None
    # A custom width already locked in -- from a user's own drag, or from a
    # restored/named layout -- is exactly what _pin_dock_widths sees whenever
    # it runs; how it got there doesn't matter to this function.
    mda_area.setMinimumWidth(400)
    mda_area.setMaximumWidth(400)
    qtbot.wait(20)
    assert mda_area.width() == 400

    splitter = mda_area.parentWidget()
    assert isinstance(splitter, QSplitter)
    idx = splitter.indexOf(mda_area)

    page._pin_dock_widths()
    assert splitter.sizes()[idx] == 400


def test_acquire_restore_preserves_nested_viewer_manager(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restoring the outer tools layout leaves the inner viewer tree intact."""

    class FakePreview(QWidget):
        snapShown = Signal()
        snapRecorded = Signal(object)

        def __init__(self, mmcore: CMMCorePlus, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self._core = mmcore

        def detach(self) -> None:
            pass

    def run_worker_now(func: Callable[[], None], **_: object) -> None:
        func()

    monkeypatch.setattr(acquire_viewers_module, "NDVPreview", FakePreview)
    monkeypatch.setattr(acquire_toolbar_module, "create_worker", run_worker_now)

    page_a = AcquirePage(mmcore)
    qtbot.addWidget(page_a)
    page_a.panel_button(PanelKey.PRESETS).setChecked(True)  # default-open already
    saved = page_a.current_layout()
    state, keys = saved.dock_state, saved.panels
    assert state is not None
    # Exercise closing the previous page before restoring a new session.
    page_a.close()
    page_a.deleteLater()

    page_b = AcquirePage(mmcore)
    qtbot.addWidget(page_b)
    inner_manager = page_b._viewer_dock_manager
    assert page_b.restore_layout(state, keys)
    assert page_b._viewers._dock_manager is inner_manager
    assert inner_manager.centralWidget() is None

    # Must not raise/crash: the outer manager's restore does not rebuild the
    # independent inner viewer area used by ensure_preview.
    page_b._snap_btn.click()
    assert page_b._viewers.preview is not None
    assert inner_manager.dockAreaCount() == 1


def test_mda_action_icons_use_theme_status_colors(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    set_theme(DARK_THEME)
    widget = MemoryMDAWidget(mmcore)
    qtbot.addWidget(widget)

    def assert_icon_color(icon: QIcon, expected: Color) -> None:
        rgb = _icon_avg_rgb(icon, QSize(24, 24))
        assert rgb is not None
        color = qcolor(expected)
        expected_rgb = color.red(), color.green(), color.blue()
        assert all(
            abs(actual - wanted) < 2
            for actual, wanted in zip(rgb, expected_rgb, strict=True)
        )

    green = theme().status_green
    red = theme().status_red
    assert_icon_color(widget.control_btns.run_btn.icon(), green)
    assert_icon_color(widget.channels.act_add_row.icon(), green)
    assert_icon_color(widget.control_btns.cancel_btn.icon(), red)
    assert_icon_color(widget.channels.act_remove_row.icon(), red)
    assert_icon_color(widget.channels.act_clear.icon(), red)
    assert_icon_color(widget.af_axis.settings_button.icon(), theme().text_primary)

    # Upstream replaces this icon at runtime; our later signal handler must
    # replace its literal "lime" icon with the theme green again.
    mmcore.mda.events.sequencePauseToggled.emit(True)
    assert widget.control_btns.pause_btn.text() == "Resume"
    assert_icon_color(widget.control_btns.pause_btn.icon(), green)

    positions = widget.stage_positions
    sub_sequence = useq.MDASequence(
        channels=(useq.Channel(config="DAPI", exposure=10),)
    )
    positions.setValue([useq.Position(x=0, y=0, sequence=sub_sequence)])
    table = positions.table()
    index = table.model().index(0, table.indexOf(positions.SEQ))
    (_, grid), (_, clear) = positions.delegate().buttons(index, table.visualRect(index))
    assert_icon_color(grid, green)
    assert_icon_color(clear, red)

    set_theme(LIGHT_THEME)
    QApplication.processEvents()
    assert_icon_color(widget.control_btns.run_btn.icon(), theme().status_green)
    assert_icon_color(widget.channels.act_remove_row.icon(), theme().status_red)
    assert_icon_color(widget.af_axis.settings_button.icon(), theme().text_primary)


def test_toolbar_action_separators_follow_theme(qtbot: QtBot) -> None:
    """Standard QToolBar separators stay visible in both application themes."""
    toolbar = QToolBar()
    qtbot.addWidget(toolbar)

    try:
        for app_theme in (DARK_THEME, LIGHT_THEME):
            set_theme(app_theme)
            option = QStyleOption()
            option.initFrom(toolbar)
            option.rect = QRect(0, 0, 9, 40)
            option.state |= QStyle.StateFlag.State_Horizontal
            image = QImage(option.rect.size(), QImage.Format.Format_ARGB32)
            background = option.palette.color(QPalette.ColorRole.Window)
            image.fill(background)

            painter = QPainter(image)
            style = QApplication.style()
            assert style is not None
            style.drawPrimitive(
                QStyle.PrimitiveElement.PE_IndicatorToolBarSeparator,
                option,
                painter,
                toolbar,
            )
            painter.end()

            center_x = option.rect.width() // 2
            separator = image.pixelColor(center_x, option.rect.height() // 2)
            assert separator == option.palette.color(QPalette.ColorRole.Mid)
            assert separator == qcolor(theme().border_default)
            assert separator != background
    finally:
        set_theme(DARK_THEME)


def test_mda_grid_bounds_icons_stay_visible(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """The Bounds editor's Mark and Move icons are themed, edges and corners."""
    set_theme(DARK_THEME)
    widget = MemoryMDAWidget(mmcore)
    qtbot.addWidget(widget)

    grid = widget.grid_plan
    bounds = grid._core_xy_bounds
    buttons = bounds.findChildren(QPushButton)
    expected = qcolor(theme().text_primary)
    expected_rgb = expected.red(), expected.green(), expected.blue()

    def assert_themed() -> None:
        for button in buttons:
            rgb = _icon_avg_rgb(button.icon(), QSize(24, 24))
            assert rgb is not None
            assert all(
                abs(actual - wanted) < 2
                for actual, wanted in zip(rgb, expected_rgb, strict=True)
            )

    grid.setMode("area")
    grid.setMode("bounds")
    assert_themed()

    # Corners shows the corner buttons, themed like the edge ones
    bounds._corner_mode.setChecked(True)
    assert_themed()
    bounds._edge_mode.setChecked(True)
    assert_themed()


def test_position_subsequence_popup_is_collapsed_and_themed(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Per-position editors expose only the grid plan, styled to match the app."""
    set_theme(DARK_THEME)
    widget = MemoryMDAWidget(mmcore)
    qtbot.addWidget(widget)
    popup = _MDAPopup(parent=widget.stage_positions.table())
    qtbot.addWidget(popup)
    popup.show()
    QApplication.processEvents()

    # A position sub-sequence only supports a grid plan, so _MDAPopup always
    # falls back to the plain, non-collapsible CoreMDATabs -- every other axis
    # is removed entirely (a real QTabWidget.removeTab, so indexOf is -1) and
    # the grid tab is the one left current.
    tabs = cast("CoreMDATabs", popup.mda_tabs)
    assert type(tabs).__name__ == "CoreMDATabs"
    removed_axes = (tabs.channels, tabs.stage_positions, tabs.z_plan, tabs.time_plan)
    for axis_widget in removed_axes:
        assert tabs.indexOf(axis_widget) == -1
    assert tabs.currentIndex() == tabs.indexOf(tabs.grid_plan)
    assert all(
        not child.styleSheet()
        for child in (popup, *popup.findChildren(QWidget))
        if not isinstance(child, QAbstractSlider)
    )
    assert all(
        button.property("variant") for button in popup.findChildren(QAbstractButton)
    )

    grid = cast("CoreConnectedGridPlanWidget", tabs.grid_plan)
    bounds = grid._core_xy_bounds
    grid.setMode("bounds")
    expected = qcolor(theme().text_primary)
    expected_rgb = expected.red(), expected.green(), expected.blue()

    def assert_bounds_icons_themed() -> None:
        for button in bounds.findChildren(QPushButton):
            rgb = _icon_avg_rgb(button.icon(), QSize(24, 24))
            assert rgb is not None
            assert all(
                abs(actual - wanted) < 2
                for actual, wanted in zip(rgb, expected_rgb, strict=True)
            )

    assert_bounds_icons_themed()
    bounds._corner_mode.setChecked(True)
    assert_bounds_icons_themed()


def test_third_party_windows_theme_widgets_built_after_opening(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Buttons built after a themed window first opened get the bordered look too.

    Regression test: the HCS wizard's per-well Manual panel is built when its
    well is first selected, after the wizard's own sweep, so its Set/Clear
    buttons stayed borderless; and the Surface Focus and software autofocus
    settings dialogs were never themed.
    """
    set_theme(DARK_THEME)
    widget = MemoryMDAWidget(mmcore)
    qtbot.addWidget(widget)
    positions = widget.stage_positions

    positions._show_hcs()
    wizard = positions._hcs
    qtbot.waitExposed(wizard)
    wizard.next()
    calibration = wizard.calibration_page.widget
    calibration._plate_view.setSelectedIndices([(1, 0)])
    well = calibration._current_calibration_widget()
    assert well is not None
    qtbot.waitUntil(lambda: well._set_button.property("variant") == "primary")
    assert well._clear_button.property("variant") == "primary"

    positions._edit_surface()
    dialog = positions._surface_dialog
    assert dialog is not None
    qtbot.waitUntil(
        lambda: all(b.property("variant") for b in dialog._buttons.buttons())
    )

    # opened modally: show it instead, to look at it
    with patch.object(AutofocusSettingsDialog, "exec", lambda self: self.show()):
        widget.af_axis._edit_settings()
    (af_dialog,) = widget.findChildren(AutofocusSettingsDialog)
    qtbot.waitUntil(
        lambda: all(b.property("variant") for b in af_dialog.findChildren(QPushButton))
    )
    af_dialog.close()


def test_position_subsequence_popup_opens_without_a_focused_control(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Opening the popup focuses no control, so none shows a focus ring.

    Regression test: the Grid/Tiles tab's checkbox took the initial focus, and
    its focus ring read as a blue square inside the (unchecked) box.
    """
    set_theme(DARK_THEME)
    widget = MemoryMDAWidget(mmcore)
    qtbot.addWidget(widget)
    popup = _MDAPopup(parent=widget.stage_positions.table())
    qtbot.addWidget(popup)
    popup.show()
    QApplication.processEvents()

    # focusWidget() is what gets the focus once the window is active, so this
    # needs no (on macOS, unreliable mid-suite) window activation: unfixed, it
    # is the tab's checkbox after activation and None before.
    assert popup.focusWidget() is popup
    # ...while the keyboard can still reach the controls
    popup.focusNextChild()  # what the Tab key does
    assert popup.focusWidget() is not popup


def test_stage_explorer_opens_on_the_stage_position(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The first fit shows the marker where the stage is, not at the origin."""
    mmcore.setXYPosition(5000, -3000)
    mmcore.waitForSystem()
    explorer = ThemedStageExplorer(mmcore=mmcore)
    qtbot.addWidget(explorer)

    assert explorer._is_visual_within_view(5000, -3000)
    assert not explorer._is_visual_within_view(0, 0)


def test_stage_explorer_style(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """The Stage Explorer follows the application's style and font."""
    set_theme(DARK_THEME)
    explorer = ThemedStageExplorer(mmcore=mmcore)
    qtbot.addWidget(explorer)
    toolbar = explorer.toolBar()

    # Matches the rest of the app's action buttons (Snap/Live/etc.), not the
    # native QStyle's (larger) PM_ToolBarIconSize.
    expected_size = theme().scaled(20)
    assert toolbar.iconSize() == QSize(expected_size, expected_size)
    tool_buttons = [
        button
        for action in toolbar.actions()
        if isinstance((button := toolbar.widgetForAction(action)), QToolButton)
    ]
    assert tool_buttons
    assert all(not button.autoRaise() for button in tool_buttons)
    assert all(button.property("variant") == "subtle" for button in tool_buttons)
    # Keep this control pixel-consistent with ndv's Qt LUT slider.
    from ndv.views._qt._array_view import SLIDER_STYLE

    assert explorer._contrast_slider._slider.styleSheet() == (
        SLIDER_STYLE + "SliderLabel { font-size: 10px; color: white;}"
    )
    assert all(
        label.styleSheet() == "background:transparent; border: 0;"
        for label in explorer._contrast_slider._slider._handle_labels
    )
    assert not toolbar.stop_scan_action.icon().isNull()

    # Neutral/navigation icons all match the app's muted toolbar-icon token
    # (the same one the gear button uses), not upstream's fixed "#666" gray
    # and not the near-white body-text color.
    expected = qcolor(theme().text_secondary)
    expected_rgb = expected.red(), expected.green(), expected.blue()
    neutral_actions = (
        toolbar.zoom_to_fit_action,
        toolbar.snap_action,
        toolbar.poll_stage_action,
        toolbar.show_mda_positions_action,
        toolbar.show_grid_action,
        toolbar.map_memory_action,
        toolbar.roi_settings_action,
        *cast("QActionGroup", toolbar.marker_mode_action_group).actions(),
        *explorer.roi_manager.mode_actions.actions(),
    )
    for action in neutral_actions:
        rgb = _icon_avg_rgb(action.icon(), QSize(24, 24))
        assert rgb is not None
        assert all(
            abs(actual - wanted) < 2
            for actual, wanted in zip(rgb, expected_rgb, strict=True)
        ), action.text()

    # The SVG-backed Auto Zoom to Fit icon is tinted to the same token rather
    # than recolored from a glyph.
    auto_zoom_button = toolbar.widgetForAction(toolbar.auto_zoom_to_fit_action)
    assert isinstance(auto_zoom_button, QToolButton)
    auto_zoom_rgb = _icon_avg_rgb(auto_zoom_button.icon(), QSize(24, 24))
    assert auto_zoom_rgb is not None
    assert all(
        abs(actual - wanted) < 2
        for actual, wanted in zip(auto_zoom_rgb, expected_rgb, strict=True)
    )

    # Semantic (state) icons stay off the neutral token.
    green, red = qcolor(theme().status_green), qcolor(theme().status_red)
    for action, color in (
        (toolbar.send_to_mda_action, green),
        (toolbar.scan_menu.send_roi_action, green),
        (toolbar.scan_action, green),
        (toolbar.clear_action, red),
        (toolbar.delete_rois_action, red),
        (toolbar.delete_roi_action, red),
    ):
        rgb = _icon_avg_rgb(action.icon(), QSize(24, 24))
        assert rgb is not None
        assert all(
            abs(actual - wanted) < 2
            for actual, wanted in zip(
                rgb, (color.red(), color.green(), color.blue()), strict=True
            )
        ), action.text()


def test_mda_axis_table_toolbars_are_not_autoraise(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The Channels/Positions/Time Series/Surface Focus toolbars read as boxed.

    Same fix as Stage Explorer's own toolbar (test_stage_explorer_style):
    upstream `DataTableWidget` leaves its `QToolBar` buttons auto-raise, which
    only fills (no border) on hover -- easy to miss next to the rest of the
    app's persistently boxed "subtle" buttons. The Surface Focus dialog is built
    on demand, after the MDA widget's own pass, and must still match after a zoom.
    """
    set_theme(DARK_THEME)
    wdg = MemoryMDAWidget(mmcore)
    qtbot.addWidget(wdg)
    wdg.stage_positions._edit_surface()
    surface = wdg.stage_positions._surface_dialog
    assert surface is not None
    qtbot.waitExposed(surface)
    set_zoom(1.5)
    for table in (wdg.channels, wdg.stage_positions, wdg.time_plan, surface.points):
        toolbar = table.toolBar()
        assert toolbar.iconSize().width() == theme().scaled(16)
        tool_buttons = [
            button
            for action in toolbar.actions()
            if isinstance((button := toolbar.widgetForAction(action)), QToolButton)
        ]
        assert tool_buttons
        assert all(not button.autoRaise() for button in tool_buttons)
        # the shown dialog's buttons have already turned primary
        assert all(
            button.property("variant") in ("subtle", "primary")
            for button in tool_buttons
        )


def test_slider_style_only_paints_requested_subcontrols(qapp: QApplication) -> None:
    """A range-slider groove pass must not paint a phantom handle at zero."""
    from pymmcore_gui._theme import MicroscopeStyle

    style = MicroscopeStyle()
    option = QStyleOptionSlider()
    option.rect = QRect(0, 0, 100, 20)
    option.orientation = Qt.Orientation.Horizontal
    option.subControls = QStyle.SubControl.SC_SliderGroove
    painter = Mock()

    style._draw_slider(option, painter, None)

    painter.drawEllipse.assert_not_called()

    painter.reset_mock()
    option.subControls = QStyle.SubControl.SC_SliderHandle
    style._draw_slider(option, painter, None)

    assert painter.drawEllipse.call_count == 2


@pytest.mark.parametrize("zoom", [0.5, 1.0, 2.0])
def test_slider_style_scales_with_zoom(qapp: QApplication, zoom: float) -> None:
    """The painted handle and groove follow the zoom, not just the metrics."""
    from pymmcore_gui._theme import MicroscopeStyle

    style = MicroscopeStyle()
    style.zoom_factor = zoom
    option = QStyleOptionSlider()
    option.rect = QRect(0, 0, 100, 20)
    option.orientation = Qt.Orientation.Horizontal
    option.subControls = (
        QStyle.SubControl.SC_SliderGroove | QStyle.SubControl.SC_SliderHandle
    )
    painter = Mock()

    style._draw_slider(option, painter, None)

    *_, radius_x, radius_y = painter.drawEllipse.call_args.args
    assert radius_x == radius_y == 8 * zoom
    groove = painter.drawRoundedRect.call_args_list[0].args[0]
    assert groove.height() == 4 * zoom


def test_stage_explorer_refreshes_all_pixel_dependent_geometry(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    explorer = ThemedStageExplorer(mmcore=mmcore)
    qtbot.addWidget(explorer)
    marker = explorer._stage_pos_marker
    assert marker is not None

    with (
        patch.object(
            explorer.roi_manager,
            "update_fovs",
            wraps=explorer.roi_manager.update_fovs,
        ) as update_fovs,
        patch.object(marker, "set_rect_size", wraps=marker.set_rect_size) as set_size,
        patch.object(marker, "apply_transform", wraps=marker.apply_transform) as apply,
    ):
        explorer.refreshPixelGeometry()

    width, height = explorer._fov_w_h()
    update_fovs.assert_called_with((width, height))
    set_size.assert_called_with(mmcore.getImageWidth(), mmcore.getImageHeight())
    apply.assert_called_once()


def test_pixel_config_commit_refreshes_open_stage_explorer(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    window = MicroManagerGUI(mmcore=mmcore)
    qtbot.addWidget(window)
    window._acquire.panel_button(PanelKey.STAGE_EXPLORER).click()
    explorer = window._acquire.panel_widget(PanelKey.STAGE_EXPLORER)
    assert isinstance(explorer, ThemedStageExplorer)

    with patch.object(explorer, "refreshPixelGeometry") as refresh:
        window._configurations.pixelConfigurationsApplied.emit()
    refresh.assert_called_once_with()


def test_commit_to_core_does_not_re_enter(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """A commit started while one is in flight must be dropped, not nested.

    ``BusyOverlay.start()`` flushes the event loop before the core work begins;
    a second "Save to core" arriving there would otherwise start a nested
    rewrite of a core the first pass is still halfway through.
    """
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    page._tabs.setCurrentWidget(page._group_tab)

    depth = 0
    max_depth = 0
    attempts = 0

    def reentrant_save() -> None:
        nonlocal depth, max_depth, attempts
        depth += 1
        max_depth = max(max_depth, depth)
        if not attempts:
            # only re-enter once, so that losing the guard fails this
            # assertion rather than recursing until the test times out
            attempts += 1
            page.commit_current_to_core()  # what a queued second click does
        depth -= 1

    with patch.object(page._group_tab, "save", side_effect=reentrant_save):
        page.commit_current_to_core()

    assert max_depth == 1


def test_save_buttons_are_disabled_during_a_commit(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    page._tabs.setCurrentWidget(page._group_tab)
    assert page._save_core_btn.isEnabled()

    seen: list[bool] = []
    with patch.object(
        page._group_tab,
        "save",
        side_effect=lambda: seen.append(page._save_core_btn.isEnabled()),
    ):
        page.commit_current_to_core()

    assert seen == [False]
    # ...and restored afterwards
    assert page._save_core_btn.isEnabled()
    assert page._save_file_btn.isEnabled()


def test_unchanged_groups_are_not_rewritten(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    """Saving must only touch groups whose contents actually differ.

    deleteConfigGroup() is destructive — it drops the channel-group designation
    among other things — so a save that changed one preset has no business
    tearing down every other group.
    """
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    assert len(mmcore.getAvailableConfigGroups()) > 1

    # nothing edited: the editor already mirrors the core
    deleted: list[str] = []
    real_delete = mmcore.deleteConfigGroup

    def recording_delete(name: str) -> None:
        # wraps rather than replaces: a no-op would leave the core in a state
        # the rewrite then errors on, and save()'s error path is a modal box
        deleted.append(name)
        real_delete(name)

    with patch.object(mmcore, "deleteConfigGroup", side_effect=recording_delete):
        page._group_tab.save()
    assert deleted == []
    # the groups are all still there, untouched
    assert len(mmcore.getAvailableConfigGroups()) > 1


def test_showing_page_offers_devices_loaded_since(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A shutter added on the Hardware tab is a choice in existing presets."""
    mmcore.defineConfig("Channel", "Cy5", "Core", "Shutter", "Shutter")
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)

    def core_shutter_choices() -> tuple[str, ...]:
        group = next(g for g in page._group_editor.data() if g.name == "Channel")
        shutter = next(
            s for s in group.presets["Cy5"].settings if s.key() == ("Core", "Shutter")
        )
        return shutter.allowed_values

    mmcore.loadDevice("Shutter2", "DemoCamera", "DShutter")
    mmcore.initializeDevice("Shutter2")
    page.show()

    qtbot.waitUntil(lambda: "Shutter2" in core_shutter_choices())
    assert not page.is_dirty()


def test_embedded_pixel_apply_coalesces_pixel_size_events(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The bulk rewrite must not emit pixelSizeChanged once per preset.

    pymmcore-plus emits it from deletePixelSizeConfig(), definePixelSizeConfig()
    and setPixelSizeUm() alike, and every listener answers by calling
    getPixelSizeUm(), which MMCore resolves by reading the objective's live
    property values -- a serial round trip per read on real hardware.
    """
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    assert len(mmcore.getAvailablePixelSizeConfigs()) > 1

    events: list[float] = []
    mmcore.events.pixelSizeChanged.connect(events.append)
    page._tabs.setCurrentWidget(page._pixel_config)
    page.commit_current_to_core()

    # one coalesced event with the final configuration in place, not a storm of
    # intermediate ones computed from a half-rewritten config
    assert events == [mmcore.getPixelSizeUm()]


def test_successful_embedded_pixel_apply_emits_geometry_refresh_signal(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    applied = Mock()
    page.pixelConfigurationsApplied.connect(applied)

    with (
        patch.object(page._pixel_config, "_on_apply"),
        patch.object(page._pixel_config, "isClean", return_value=True),
    ):
        page._pixel_config.apply()
    applied.assert_called_once_with()


def test_hardware_toolbar_buttons_use_primary_style(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    set_theme(DARK_THEME)
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)

    buttons = page.toolbar.findChildren(QPushButton)
    assert [button.text() for button in buttons] == [
        "New",
        "Load…",
        "Save…",
    ]
    assert all(button.property("variant") == "primary" for button in buttons)
    assert all(button.focusPolicy() == Qt.FocusPolicy.NoFocus for button in buttons)
    assert page._available._type.itemText(0) == "All Types"
    assert not any(
        label.text() == "Type:" for label in page._available.findChildren(QLabel)
    )


def test_hardware_load_uses_native_config_semantics(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    config = Path(__file__).with_name("test_config.cfg")
    set_theme(DARK_THEME)
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)

    # Reproduce loading the same file again from the Hardware tab.
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(config), "")):
        page.load_config()

    # System/Startup and the Core roles are applied by MMCore's native loader,
    # not merely defined as regular presets.
    assert mmcore.getCurrentConfig("System") == "Startup"
    assert mmcore.getChannelGroup() == "Channel"
    assert mmcore.getCameraDevice() == "Camera"
    assert mmcore.getShutterDevice() == "Shutter"
    assert mmcore.getFocusDevice() == "Z"
    assert page.model.config_file == str(config)


def _select_available_adapter(page: HardwareSetupPage, adapter_name: str) -> None:
    """Select the row for `adapter_name` in the Available Devices table.

    DemoCamera declares a Hub device (``DHub``), so every other device in
    that library is a "hub child" and hidden by default -- reveal them first.
    """
    page._available._hub_children.setChecked(True)
    table = page._available._table
    for row in range(table.rowCount()):
        item = table.item(row, 0)
        dev = item.data(Qt.ItemDataRole.UserRole) if item else None
        if dev is not None and dev.adapter_name == adapter_name:
            table.selectRow(row)
            return
    raise AssertionError(f"{adapter_name!r} not found in Available Devices")


def _begin_add_dcam(page: HardwareSetupPage) -> Device:
    """Select DCam (pre-init: MaximumExposureMs) and start adding it.

    Returns the resulting pending ``Device`` -- loaded into the core but not
    yet initialized, waiting on its setup form.
    """
    _select_available_adapter(page, "DCam")
    assert page._selected_available is not None
    page._begin_add(page._suggest_label(page._selected_available))
    assert page._pending is not None
    assert page._setup._title.text() == page._pending.name
    return page._pending


def test_selecting_a_different_available_device_abandons_a_pending_add(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Clicking a different device while one is mid-add must switch, not freeze.

    Regression test: DCam's setup form stayed on screen after clicking
    DStateDevice in the Available Devices list -- the click visibly selected
    a different row but nothing about the pane said so, and DCam stayed
    loaded in the core under a label the user never got to finish
    configuring.
    """
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    pending = _begin_add_dcam(page)

    _select_available_adapter(page, "DStateDevice")

    # the old pending device must be gone, not left dangling in the core
    assert pending.name not in mmcore.getLoadedDevices()
    assert page._pending is None
    # ...and the pane now reflects the newly clicked device, not DCam
    assert page._setup._title.text() == "DStateDevice"
    assert page._selected_available is not None
    assert page._selected_available.adapter_name == "DStateDevice"


def test_selecting_an_installed_device_abandons_a_pending_add(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Same fix, the other list: clicking an already-installed device."""
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    pending = _begin_add_dcam(page)

    installed = page._model.devices[0]
    page._installed._table.selectRow(0)

    assert pending.name not in mmcore.getLoadedDevices()
    assert page._pending is None
    assert page._setup._title.text() == installed.name


@pytest.mark.parametrize("label", ["DHub", "Camera"])
def test_installed_hub_offers_peripherals_in_the_add_device_position(
    mmcore: CMMCorePlus, qtbot: QtBot, label: str
) -> None:
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    _select_available_adapter(page, "DCam")
    pane = page._setup
    assert pane._add_btn is not None
    assert pane._add_btn.text() == "Add Device"
    index = pane._body_layout.count() - 1
    item = pane._body_layout.itemAt(index)
    assert item is not None
    assert item.widget() is pane._add_btn

    page._on_installed_selected(page.model.get_device(label))
    if label == "DHub":
        assert pane._add_btn is not None
        assert pane._add_btn.text() == "Peripherals…"
        assert pane._add_btn.property("variant") == "primary"
        assert not pane._add_btn.icon().isNull()
        index = pane._body_layout.count() - 1
        item = pane._body_layout.itemAt(index)
        assert item is not None
        assert item.widget() is pane._add_btn
    else:
        assert pane._add_btn is None


@pytest.mark.parametrize("accept", [True, False])
def test_existing_hub_peripherals_can_be_added(
    mmcore: CMMCorePlus, qtbot: QtBot, accept: bool
) -> None:
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    page._on_remove_requested(page.model.get_device("Camera"))
    table = page._installed._table
    for row in range(table.rowCount()):
        if (item := table.item(row, 0)) and item.text() == "DHub":
            table.selectRow(row)
            break
    before = {dev.name for dev in page.model.devices}

    def choose_camera(dialog: PeripheralsDialog) -> int:
        adapters = [
            item.text()
            for row in range(dialog._table.rowCount())
            if (item := dialog._table.item(row, 1))
        ]
        assert "DStage" not in adapters  # already installed on this hub
        row = adapters.index("DCam")
        item = dialog._table.item(row, 0)
        assert item is not None
        item.setText("AddedCamera")
        item.setCheckState(Qt.CheckState.Checked)
        return QDialog.DialogCode.Accepted if accept else QDialog.DialogCode.Rejected

    assert page._setup._add_btn is not None
    with patch.object(PeripheralsDialog, "exec", choose_camera):
        page._setup._add_btn.click()

    expected = before | {"AddedCamera"} if accept else before
    assert {dev.name for dev in page.model.devices} == expected
    assert set(mmcore.getLoadedDevices()) - {"Core"} == expected
    installed = {
        item.text() for row in range(table.rowCount()) if (item := table.item(row, 0))
    }
    assert installed == expected
    if accept:
        assert mmcore.getParentLabel("AddedCamera") == "DHub"
        assert page.model.get_device("AddedCamera").initialized
        assert _role_combo(page, "Camera").currentText() == "AddedCamera"
        assert page.is_dirty()
        dialog = PeripheralsDialog(page.model.get_device("DHub"), page.model)
        qtbot.addWidget(dialog)
        remaining = {
            item.text()
            for row in range(dialog._table.rowCount())
            if (item := dialog._table.item(row, 1))
        }
        assert "DCam" not in remaining


def _focus_direction_combo(page: HardwareSetupPage) -> QComboBox | None:
    combos = [
        c
        for c in page._setup.findChildren(QComboBox)
        if c.findText("Positive Toward Sample") >= 0
    ]
    return combos[0] if combos else None


def test_stage_focus_direction_is_set_from_the_setup_pane(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """A focus stage offers its focus direction, which reaches core, model and cfg.

    It also starts from what the core already holds: the model used to drop it
    (pymmcore-plus read it into ``labels``), so saving reset it to Unknown.
    """
    mmcore.setFocusDirection("Z", FocusDirection.AwayFromSample)
    set_theme(DARK_THEME)
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    z = page.model.get_device("Z")
    page._setup.show_installed(z)

    combo = _focus_direction_combo(page)
    assert combo is not None
    assert combo.currentText() == "Positive Away From Sample"

    combo.setCurrentIndex(combo.findText("Positive Toward Sample"))
    assert mmcore.getFocusDirection("Z") is FocusDirection.TowardSample
    assert z.focus_direction is FocusDirection.TowardSample
    assert page.is_dirty()

    assert page.save_to(str(cfg := tmp_path / "out.cfg"))
    assert "FocusDirection,Z,1" in cfg.read_text()

    # not offered for anything but a single-axis stage
    # (the Z pane's widgets are only deleteLater()'d, hence the wait)
    page._setup.show_installed(page.model.get_device("XY"))
    qtbot.waitUntil(lambda: _focus_direction_combo(page) is None)


def _role_combo(page: HardwareSetupPage, role: str) -> QComboBox:
    return page._roles._combos[role]


def test_hardware_tables_rows_are_as_tall_as_a_combo_box(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    for pane in (page._available, page._installed, page._roles):
        table = pane._table
        row_height = combo_box_height(table) + 1  # the grid line
        assert (v_header := table.verticalHeader()) is not None
        assert v_header.defaultSectionSize() == row_height
        assert table.rowCount() > 0
        assert table.rowHeight(0) == row_height


def test_hardware_tables_are_aligned_and_filter_stays_usable(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    page.resize(1800, 800)
    page.setMinimumWidth(1800)
    page.show()
    qtbot.waitExposed(page)

    # the available devices get the smaller share of the page
    available, rest = page._h_split.sizes()
    assert available < rest

    def top(pane: QWidget) -> int:
        table = pane._table  # type: ignore[attr-defined]
        return int(table.mapTo(page, table.rect().topLeft()).y())

    assert top(page._available) == top(page._installed) == top(page._roles)

    try:
        # zooming out too: a combo box's minimum height lags behind its font
        for zoom in (2.0, 1.25, 0.8, 1.5):
            set_zoom(zoom)
            qtbot.waitUntil(
                lambda: top(page._available) == top(page._installed) == top(page._roles)
            )
    finally:
        set_theme(DARK_THEME)  # restores the default zoom too
    QApplication.processEvents()

    # dragging the left pane as narrow as it goes must not collapse the filter
    pane = page._available
    narrowest = pane.minimumSizeHint().width()
    page._h_split.setSizes([narrowest, sum(page._h_split.sizes()) - narrowest])
    qtbot.waitUntil(lambda: pane.width() == narrowest)
    assert pane._filter.width() >= 100


def test_setup_peripherals_and_presets_rows_are_as_tall_as_a_combo_box(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    page._setup.show_installed(page.model.get_device("Objective"))
    state_labels = page._setup.findChild(QTableWidget)
    assert state_labels is not None

    dialog = PeripheralsDialog(page.model.get_device("DHub"), page.model)
    qtbot.addWidget(dialog)

    presets = AcquisitionPresetSelector(mmcore=mmcore)
    qtbot.addWidget(presets)

    for table in (state_labels, dialog._table, presets.table_wdg):
        row_height = combo_box_height(table) + 1  # the grid line
        assert (v_header := table.verticalHeader()) is not None
        assert v_header.defaultSectionSize() == row_height
        if table.rowCount():
            assert table.rowHeight(0) == row_height
    # even for the rows of the presets that hold a taller slider or spin box
    rows = range(presets.table_wdg.rowCount())
    assert {presets.table_wdg.rowHeight(r) for r in rows} == {row_height}


def test_default_devices_are_set_from_the_hardware_page(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """Each Core role offers the installed devices of its type, and is saved."""
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)

    focus = _role_combo(page, "Focus")
    assert [focus.itemText(i) for i in range(focus.count())] == ["Z", "Z1"]
    assert focus.currentText() == "Z"
    assert _role_combo(page, "XYStage").currentText() == "XY"
    # nothing installed can be an SLM
    assert _role_combo(page, "SLM").currentText() == "(none)"
    assert not _role_combo(page, "SLM").isEnabled()

    focus.setCurrentIndex(focus.findText("Z1"))
    assert mmcore.getFocusDevice() == "Z1"
    assert page.is_dirty()

    cfg = tmp_path / "out.cfg"
    assert page.save_to(str(cfg))
    lines = cfg.read_text().splitlines()
    assert "Property,Core,Focus,Z1" in lines
    assert "Property,Core,XYStage,XY" in lines
    reloaded = CMMCorePlus()
    reloaded.loadSystemConfiguration(cfg)
    assert reloaded.getFocusDevice() == "Z1"


def test_default_devices_survive_saving_and_reloading(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """Save, then Load the file back through the page, onto a fresh core.

    Without a Roles line MMCore would pick the last loaded device of each type,
    so each choice here is deliberately *not* the last one.
    """
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    _select_available_adapter(page, "DXYStage")
    page._begin_add("XY2")
    page._finish_add()
    # adding a second stage keeps the first one as the default
    assert _role_combo(page, "XYStage").currentText() == "XY"

    focus = _role_combo(page, "Focus")
    focus.setCurrentIndex(focus.findText("Z"))
    page._roles._auto_shutter.setCurrentIndex(
        page._roles._auto_shutter.findText("Disabled")
    )
    cfg = tmp_path / "roles.cfg"
    assert page.save_to(str(cfg))

    core2 = CMMCorePlus()
    page2 = HardwareSetupPage(core2)
    qtbot.addWidget(page2)
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(cfg), "")):
        page2.load_config()

    assert core2.getXYStageDevice() == "XY"
    assert core2.getFocusDevice() == "Z"
    assert not core2.getAutoShutter()
    assert _role_combo(page2, "XYStage").currentText() == "XY"
    assert _role_combo(page2, "Focus").currentText() == "Z"
    assert page2._roles._auto_shutter.currentText() == "Disabled"
    assert not page2.is_dirty()


def test_default_devices_follow_the_core(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)

    # the core reports these from its native callback, so not synchronously
    mmcore.setFocusDevice("Z1")
    qtbot.waitUntil(lambda: _role_combo(page, "Focus").currentText() == "Z1")
    mmcore.setAutoShutter(False)
    qtbot.waitUntil(lambda: page._roles._auto_shutter.currentText() == "Disabled")


def test_auto_shutter_is_set_from_the_hardware_page(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    combo = page._roles._auto_shutter
    assert combo.currentText() == "Enabled"

    combo.setCurrentIndex(combo.findText("Disabled"))
    assert not mmcore.getAutoShutter()
    assert page.is_dirty()
    cfg = tmp_path / "out.cfg"
    assert page.save_to(str(cfg))
    assert "Property,Core,AutoShutter,0" in cfg.read_text().splitlines()

    # a new configuration starts from the default again
    with patch.object(
        QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard
    ):
        page.new_config()
    assert mmcore.getAutoShutter()
    assert combo.currentText() == "Enabled"


def test_adding_a_device_fills_its_empty_role(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """MMCore assigns no roles to devices added one by one, so the page does."""
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    page.new_config()
    assert mmcore.getXYStageDevice() == ""

    _select_available_adapter(page, "DXYStage")
    assert page._selected_available is not None
    page._begin_add("Stage")
    page._finish_add()

    assert mmcore.getXYStageDevice() == "Stage"
    assert _role_combo(page, "XYStage").currentText() == "Stage"


def test_removing_or_renaming_a_default_device_keeps_its_role_filled(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    mmcore.setFocusDevice("Z1")
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)

    page._rename_device(page.model.get_device("Z1"), "Piezo")
    assert mmcore.getFocusDevice() == "Piezo"
    assert _role_combo(page, "Focus").currentText() == "Piezo"

    page._on_remove_requested(page.model.get_device("Piezo"))
    assert mmcore.getFocusDevice() == "Z"
    assert _role_combo(page, "Focus").currentText() == "Z"


def _hardware_page_over(
    mmcore: CMMCorePlus, qtbot: QtBot, cfg: Path
) -> HardwareSetupPage:
    """A hardware page whose model came from ``cfg``, as after loading it."""
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(cfg), "")):
        page.load_config()
    return page


def test_saving_over_a_cfg_offers_to_keep_its_light_sources(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """Microscope.save() rewrites the file, so the comment block must be re-added."""
    cfg = _load_cfg_with_light_sources(
        mmcore, tmp_path, [("DAPI", "Camera", "TestProperty1", 0.05)]
    )
    page = _hardware_page_over(mmcore, qtbot, cfg)

    with patch.object(
        QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
    ) as question:
        assert page.save_to(str(cfg))

    assert question.called
    assert question.call_args.args[2] == (
        "Do you want to keep the channel settings for the DAPI channel?"
    )
    lines = cfg.read_text().splitlines()
    assert "#@LightSource,Channel,DAPI,Camera,TestProperty1,0.05" in lines
    # the rest of the configuration was still rewritten
    assert any(line.startswith("ConfigGroup,Channel,DAPI,") for line in lines)


def test_keeping_light_sources_lists_every_affected_channel(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    cfg = _load_cfg_with_light_sources(
        mmcore,
        tmp_path,
        [
            ("FITC", "Camera", "TestProperty2", 3.0),
            ("Cy5", "Camera", "TestProperty1", 0.05),
        ],
    )
    page = _hardware_page_over(mmcore, qtbot, cfg)

    with patch.object(
        QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
    ) as question:
        assert page.save_to(str(cfg))

    assert question.call_args.args[2] == (
        "Do you want to keep the channel settings for the Cy5, FITC channels?"
    )
    kept = [
        line
        for line in cfg.read_text().splitlines()
        if line.startswith("#@LightSource")
    ]
    assert kept == [
        "#@LightSource,Channel,FITC,Camera,TestProperty2,3.0",
        "#@LightSource,Channel,Cy5,Camera,TestProperty1,0.05",
    ]


def test_declining_to_keep_light_sources_drops_them(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    cfg = _load_cfg_with_light_sources(
        mmcore, tmp_path, [("DAPI", "Camera", "TestProperty1", 0.05)]
    )
    page = _hardware_page_over(mmcore, qtbot, cfg)

    with patch.object(
        QMessageBox, "question", return_value=QMessageBox.StandardButton.No
    ):
        assert page.save_to(str(cfg))

    assert "#@LightSource" not in cfg.read_text()


def test_light_sources_for_removed_channels_are_dropped_without_asking(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """A declaration for a channel the configuration no longer defines is dead."""
    cfg = _load_cfg_with_light_sources(
        mmcore, tmp_path, [("NoSuchChannel", "Camera", "TestProperty1", 0.05)]
    )
    page = _hardware_page_over(mmcore, qtbot, cfg)

    with patch.object(QMessageBox, "question") as question:
        assert page.save_to(str(cfg))

    assert not question.called
    assert "#@LightSource" not in cfg.read_text()


def test_saving_to_a_new_file_never_asks_about_light_sources(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    cfg = _load_cfg_with_light_sources(
        mmcore, tmp_path, [("DAPI", "Camera", "TestProperty1", 0.05)]
    )
    page = _hardware_page_over(mmcore, qtbot, cfg)

    dest = tmp_path / "somewhere_else.cfg"
    with patch.object(QMessageBox, "question") as question:
        assert page.save_to(str(dest))

    assert not question.called
    assert "#@LightSource" not in dest.read_text()
    # and the file that *does* hold them is untouched
    assert "#@LightSource" in cfg.read_text()


def test_configuration_save_buttons_are_in_toolbar(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    set_theme(DARK_THEME)
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)

    assert page._save_core_btn.text() == "Save to core"
    assert page._save_file_btn.text() == "Save to file…"
    assert page._save_file_btn.property("variant") == (
        page._save_core_btn.property("variant")
    )
    assert page.toolbar._layout.indexOf(page._save_core_btn) == 0
    assert page.toolbar._layout.indexOf(page._save_file_btn) == 1

    group_layout = page._group_tab.layout()
    assert group_layout is not None and group_layout.count() == 1
    embedded_buttons = {
        button.text(): button for button in page._pixel_config.findChildren(QPushButton)
    }
    assert embedded_buttons["Apply and Close"].isHidden()
    assert embedded_buttons["Cancel"].isHidden()

    with qtbot.waitSignal(page.saveToFileRequested):
        page._save_file_btn.click()


def test_configuration_editor_action_icons_follow_theme(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    group_actions = {
        action.text(): action for action in page._group_editor._tb.actions()
    }

    def assert_color(action: QAction, expected: Color) -> None:
        rgb = _icon_avg_rgb(action.icon(), QSize(24, 24))
        assert rgb is not None
        color = qcolor(expected)
        assert all(
            abs(actual - wanted) < 2
            for actual, wanted in zip(
                rgb, (color.red(), color.green(), color.blue()), strict=True
            )
        )

    try:
        for app_theme in (DARK_THEME, LIGHT_THEME):
            set_theme(app_theme)
            QApplication.processEvents()
            for name in (
                "Add Group",
                "Add Preset",
                "Edit Properties",
                "Duplicate",
            ):
                assert_color(group_actions[name], theme().status_green)
            assert_color(group_actions["Remove"], theme().status_red)
            assert_color(
                page._pixel_config._value_table.act_edit_props,
                theme().status_green,
            )
            assert_color(
                page._pixel_config._value_table.act_remove_props,
                theme().status_red,
            )
            assert_color(
                page._pixel_config._px_table.act_remove_row,
                theme().status_red,
            )
            assert_color(
                page._pixel_config._px_table.act_clear,
                theme().status_red,
            )
    finally:
        set_theme(DARK_THEME)


def test_save_to_core_commits_only_selected_config_tab(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    set_theme(DARK_THEME)
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)

    with (
        patch.object(page._group_tab, "save") as group_save,
        patch.object(page._pixel_config, "apply") as pixel_save,
    ):
        page._tabs.setCurrentWidget(page._group_tab)
        page._save_core_btn.click()
        group_save.assert_called_once_with()
        pixel_save.assert_not_called()

        page._tabs.setCurrentWidget(page._pixel_config)
        page._save_core_btn.click()
        pixel_save.assert_called_once_with()


def test_saving_selected_tab_keeps_other_tab_dirty(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    set_theme(DARK_THEME)
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    page._mark_group_dirty()
    page._mark_pixel_dirty()

    page._tabs.setCurrentWidget(page._group_tab)
    page.mark_current_saved()
    assert page.is_dirty()

    page._tabs.setCurrentWidget(page._pixel_config)
    page.mark_current_saved()
    assert not page.is_dirty()


def _recording_hardware(calls: list[str], path: str = "cfg") -> SimpleNamespace:
    """A stand-in HardwareSetupPage that logs the order of its save steps."""

    def prompt() -> str:
        calls.append("ask")
        return path

    def save_to(_path: str) -> bool:
        calls.append("file")
        return True

    return SimpleNamespace(
        prompt_save_path=Mock(side_effect=prompt), save_to=Mock(side_effect=save_to)
    )


def test_save_to_file_asks_where_before_committing_to_core() -> None:
    calls: list[str] = []
    configurations = SimpleNamespace(
        commit_to_core=Mock(side_effect=lambda: calls.append("core")),
        mark_saved=Mock(side_effect=lambda: calls.append("clean")),
    )
    window = SimpleNamespace(
        _configurations=configurations,
        _hardware=_recording_hardware(calls),
    )

    assert MicroManagerGUI._save_all(window)  # type: ignore[arg-type]
    # the dialog comes first (committing blocks the GUI thread for seconds on
    # real hardware), and the core is still written before the file
    assert calls == ["ask", "core", "file", "clean"]


def test_toolbar_save_asks_where_before_committing_selected_tab() -> None:
    calls: list[str] = []
    configurations = SimpleNamespace(
        commit_current_to_core=Mock(side_effect=lambda: calls.append("selected")),
        mark_current_saved=Mock(side_effect=lambda: calls.append("clean-selected")),
    )
    window = SimpleNamespace(
        _configurations=configurations,
        _hardware=_recording_hardware(calls),
    )

    assert MicroManagerGUI._save_current_configuration(window)  # type: ignore[arg-type]
    assert calls == ["ask", "selected", "file", "clean-selected"]


@pytest.mark.parametrize(
    "method, commit",
    [
        (MicroManagerGUI._save_all, "commit_to_core"),
        (MicroManagerGUI._save_current_configuration, "commit_current_to_core"),
    ],
)
def test_cancelling_the_save_dialog_leaves_the_core_untouched(
    method: object, commit: str
) -> None:
    """Dismissing the dialog must not have already rewritten the live core."""
    configurations = SimpleNamespace(
        **{commit: Mock(), "mark_saved": Mock(), "mark_current_saved": Mock()}
    )
    hardware = SimpleNamespace(prompt_save_path=Mock(return_value=""), save_to=Mock())
    window = SimpleNamespace(_configurations=configurations, _hardware=hardware)

    assert not method(window)  # type: ignore[operator]
    getattr(configurations, commit).assert_not_called()
    hardware.save_to.assert_not_called()


def test_acquire_width_settle_waits_out_a_late_resize(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The initial width lock waits for resizing to stop, not just start.

    Regression test for a bug where the Acquire tab's dock layout became
    permanently un-resizable after a restart. ``AcquirePage`` lives inside
    ``MicroManagerGUI``'s ``QStackedWidget`` and isn't the initially-active page,
    so it only gets its first real ``showEvent`` once the app switches to it
    -- by which point ``MicroManagerGUI`` has already requested
    ``WindowMaximized``. On a real window manager that maximize is applied
    *asynchronously*, often completing just after this tab's first
    showEvent. The old one-shot ``showEvent`` handler locked the MDA/right
    column widths (``minimumWidth == maximumWidth``) immediately, so a late
    maximize landing a moment later froze them at a transient, too-small
    pre-maximize size that nothing ever revisited -- explaining why
    resizing worked fine when opening a panel interactively (the window was
    already settled by then) but not after a restart (the lock could win the
    race against the tab's own first show). The fix debounces the one-time
    lock via ``resizeEvent``, so it only fires once the geometry has
    actually stopped changing.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    # Simulate the pre-maximize transient: a too-small initial geometry.
    page.resize(400, 400)
    page.panel_button(PanelKey.MDA).click()
    page.show()
    qtbot.waitExposed(page)

    mda_area = page._mda_dock.dockAreaWidget()
    assert mda_area is not None
    assert not page._mda_width_locked_at_real_size

    # Simulate the async WindowMaximized completing just after the first
    # showEvent -- before the debounce timer has fired.
    page.setMinimumWidth(1400)
    page.resize(1400, 900)
    assert not page._mda_width_locked_at_real_size

    qtbot.waitUntil(lambda: page._mda_width_locked_at_real_size, timeout=10000)
    # Locked at the *final* (1400-wide) canonical width, not the transient
    # 400-wide one.
    assert mda_area.width() == _MDA_DOCK_WIDTH
    assert mda_area.minimumWidth() == mda_area.maximumWidth() == _MDA_DOCK_WIDTH


def test_acquire_settle_retries_until_lock_actually_takes(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The debounce settle retries until the lock actually applies, not just once.

    Regression test for a CI-only failure (never reproduced locally, on any
    platform or Qt binding) where a restored layout's MDA area ended up
    completely unlocked (``minimumWidth() == 0``, ``maximumWidth() ==
    16777215``) despite ``_mda_width_locked_at_real_size`` having already
    flipped True and the area's *width* already matching the restored
    value. The debounce used to treat "the MDA area has a nonzero width" as
    proof the whole restored tree was ready to lock -- but
    ``_install_width_lock`` also needs a specific splitter handle index,
    which only exists once every sibling column has *also* been re-added to
    the tree by ADS's own deferred restore pass. A width can already be
    real before that handle exists, so the old width-only check could let
    the one-shot settle declare victory while the lock silently failed
    underneath it, with nothing left to ever retry. The fix has the locking
    functions report whether they actually succeeded and retries the
    debounce on *that* signal instead.

    Simulated here by forcing ``_install_width_lock`` to fail a couple of
    times before delegating to the real implementation -- reproducing the
    missing-handle race directly, since it never showed up locally on its
    own.
    """
    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.resize(1400, 900)
    page.setMinimumWidth(1400)
    page.panel_button(PanelKey.MDA).click()

    call_count = 0
    real_install = page._install_width_lock

    def flaky_install(area: CDockAreaWidget) -> bool:
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            # Simulate ADS not having rebuilt the expected splitter handle
            # yet, even though the area may already have a real width.
            return False
        return real_install(area)

    monkeypatch.setattr(page, "_install_width_lock", flaky_install)

    page.show()
    qtbot.waitExposed(page)
    qtbot.waitUntil(lambda: page._mda_width_locked_at_real_size, timeout=10000)

    assert call_count > 2, "test didn't actually exercise a retry"
    mda_area = page._mda_dock.dockAreaWidget()
    assert mda_area is not None
    assert mda_area.width() == _MDA_DOCK_WIDTH
    assert mda_area.minimumWidth() == mda_area.maximumWidth() == _MDA_DOCK_WIDTH


# ---------------------------------------------------------------------------
# OME-TIFF per-position file layout option
# ---------------------------------------------------------------------------


def _ome_tiff_mda(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    tmp_path: Path,
    sequence: useq.MDASequence | None = None,
) -> MemoryMDAWidget:
    set_theme(DARK_THEME)
    wdg = MemoryMDAWidget(mmcore)
    qtbot.addWidget(wdg)
    # setValue() restores saving state from the sequence metadata, so the
    # sequence has to go in before the save destination is configured.
    if sequence is not None:
        wdg.setValue(sequence)
    wdg.save_info.setValue(
        {
            "save_dir": str(tmp_path),
            "save_name": "acq.ome.tiff",
            "format": "ome-tiff",
            "should_save": True,
        }
    )
    return wdg


def test_tiff_layout_option_only_shown_for_ome_tiff(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """The layout choice is specific to OME-TIFF, so it hides for other writers."""
    wdg = _ome_tiff_mda(mmcore, qtbot, tmp_path)
    wdg.show()
    qtbot.waitExposed(wdg)

    combo = wdg._tiff_layout_combo
    assert combo.isVisibleTo(wdg.save_info)
    assert wdg.tiffLayout() == "self-contained", "independent files are the default"

    # all three layouts are offered, each explained on its own entry
    modes = [combo.itemData(i) for i in range(combo.count())]
    assert modes == ["self-contained", "master-tiff", "redundant"]
    for i in range(combo.count()):
        assert combo.itemData(i, Qt.ItemDataRole.ToolTipRole)

    wdg.save_info._writer_combo.setCurrentText("ome-zarr")
    assert not combo.isVisibleTo(wdg.save_info)
    assert not wdg._tiff_layout_label.isVisibleTo(wdg.save_info)
    assert not wdg._tiff_advanced.isVisibleTo(wdg.save_info)

    wdg.save_info._writer_combo.setCurrentText("ome-tiff")
    assert combo.isVisibleTo(wdg.save_info)
    assert wdg._tiff_advanced.isVisibleTo(wdg.save_info)


def test_tiff_layout_is_chosen_only_in_advanced_mode(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """Independent files are the norm: another mode needs "Advanced" checked."""
    wdg = _ome_tiff_mda(mmcore, qtbot, tmp_path)
    combo, advanced = wdg._tiff_layout_combo, wdg._tiff_advanced
    assert not advanced.isChecked()
    assert not combo.isEnabled()
    assert combo.currentText() == "Independent file per position (default)"
    # an acquisition locks and then unlocks the settings: the mode stays locked
    wdg._enable_widgets(False)
    wdg._enable_widgets(True)
    assert not combo.isEnabled()

    advanced.setChecked(True)
    assert combo.isEnabled()
    combo.setCurrentIndex(combo.findData("redundant"))
    assert wdg.tiffLayout() == "redundant"

    # leaving advanced mode goes back to independent files
    advanced.setChecked(False)
    assert not combo.isEnabled()
    assert wdg.tiffLayout() == "self-contained"

    # a mode set in code (e.g. carried to a swapped MDA widget) turns it on
    wdg.setTiffLayout("master-tiff")
    assert advanced.isChecked()
    assert combo.isEnabled()


def test_tiff_layout_is_saved_with_the_mda(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """Save and Load keep the Tiff Mode; files without one load the default."""
    wdg = _ome_tiff_mda(mmcore, qtbot, tmp_path)
    wdg.setTiffLayout("master-tiff")
    file = tmp_path / "mda.json"
    wdg.save(file)

    loaded = _ome_tiff_mda(mmcore, qtbot, tmp_path)
    loaded.load(file)
    assert loaded.tiffLayout() == "master-tiff"
    assert loaded._tiff_advanced.isChecked()

    # a file saved before the Tiff Mode was recorded
    data = json.loads(file.read_text())
    del data["metadata"][PYMMCW_METADATA_KEY]["tiff_layout"]
    file.write_text(json.dumps(data))
    loaded.load(file)
    assert loaded.tiffLayout() == "self-contained"
    assert not loaded._tiff_advanced.isChecked()

    # a sequence without save settings leaves the mode as it is
    loaded.setTiffLayout("redundant")
    loaded.setValue(useq.MDASequence())
    assert loaded.tiffLayout() == "redundant"


@pytest.mark.parametrize("layout", ["self-contained", "master-tiff", "redundant"])
def test_tiff_layout_reaches_acquisition_settings(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path, layout: TiffLayout
) -> None:
    """A non-default layout must carry through as ome-writers settings."""
    from ome_writers import AcquisitionSettings

    wdg = _ome_tiff_mda(mmcore, qtbot, tmp_path)
    wdg.setTiffLayout(layout)

    output = wdg.prepare_mda()
    assert isinstance(output, AcquisitionSettings)
    assert output.format.name == "ome-tiff"
    assert output.format.multi_file_metadata == layout
    # the chosen destination still drives the output path
    assert str(tmp_path) in str(output.root_path)


@pytest.mark.parametrize(
    ("layout", "images_per_file", "external_refs"),
    [("self-contained", 1, 0), ("master-tiff", 2, 2), ("redundant", 2, 2)],
)
def test_tiff_layout_changes_files_on_disk(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    tmp_path: Path,
    layout: TiffLayout,
    images_per_file: int,
    external_refs: int,
) -> None:
    """End-to-end: the chosen layout is what actually lands on disk.

    `images_per_file`/`external_refs` are checked on the file that carries the
    metadata -- the first one -- since in master-tiff the others are stubs.
    """
    import useq
    from ome_types import from_tiff

    wdg = _ome_tiff_mda(
        mmcore,
        qtbot,
        tmp_path,
        useq.MDASequence(
            stage_positions=(
                useq.Position(x=0, y=0),
                useq.Position(x=10, y=10),
            ),
            channels=(useq.Channel(config="DAPI", exposure=1),),
        ),
    )
    wdg.setTiffLayout(layout)

    with qtbot.waitSignal(mmcore.mda.events.sequenceFinished, timeout=15_000):
        wdg.run_mda()

    tiffs = sorted((tmp_path / "acq").glob("*.ome.tiff"))
    assert len(tiffs) == 2

    ome = from_tiff(str(tiffs[0]))
    external = [
        td.uuid.file_name
        for img in ome.images
        for td in img.pixels.tiff_data_blocks
        if td.uuid is not None and td.uuid.file_name
    ]
    assert len(ome.images) == images_per_file
    assert len(external) == external_refs

    # only the independent layout leaves every file self-describing
    second = from_tiff(str(tiffs[1]))
    if layout == "self-contained":
        assert second.binary_only is None
        assert len(second.images) == 1
    elif layout == "master-tiff":
        assert second.binary_only is not None
    else:
        assert second.binary_only is None


def test_collapsible_section_icons_follow_the_theme(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Section header icons are themed, and re-theming does not drift.

    Upstream draws them as uncolored QIconifyIcon pixmaps on labels, which
    renders them black; the app's other icon sweeps only reach QAbstractButton
    icons, so these need their own pass.
    """
    from pymmcore_widgets.mda._collapsible_mda import _ClickableLabel

    set_theme(DARK_THEME)
    wdg = MemoryMDAWidget(mmcore)
    qtbot.addWidget(wdg)

    def icon_colors() -> set[tuple[float, float, float] | None]:
        labels = [
            label
            for label in wdg._collapsible_tabs().findChildren(_ClickableLabel)
            if (pm := label.pixmap()) is not None and not pm.isNull()
        ]
        assert labels, "no section header icons found"
        return {_icon_avg_rgb(QIcon(label.pixmap()), QSize(24, 24)) for label in labels}

    def wanted() -> tuple[int, int, int]:
        c = qcolor(theme().text_secondary)
        return (c.red(), c.green(), c.blue())

    assert icon_colors() == {wanted()}

    # re-applying must land on the new colour exactly, not tint a tinted pixmap
    set_theme(LIGHT_THEME)
    wdg._apply_themed_icons()
    light = icon_colors()
    assert light == {wanted()}

    set_theme(DARK_THEME)
    wdg._apply_themed_icons()
    assert icon_colors() == {wanted()}
    assert light != icon_colors(), "the two themes must differ, or this proves nothing"


def test_section_icon_pass_leaves_deliberately_coloured_pixmaps_alone(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Only header icon labels are tinted; a coloured body pixmap must survive."""
    set_theme(DARK_THEME)
    wdg = MemoryMDAWidget(mmcore)
    qtbot.addWidget(wdg)

    pixmap = QPixmap(16, 16)
    pixmap.fill(QColor(229, 201, 96))
    label = QLabel(wdg._collapsible_tabs())
    label.setPixmap(pixmap)

    wdg._apply_themed_icons()

    after = label.pixmap()
    assert after is not None
    assert _icon_avg_rgb(QIcon(after), QSize(16, 16)) == (229.0, 201.0, 96.0)


@pytest.mark.parametrize("name", ["acq.ome.tif", "acq.ome.tiff"])
def test_tiff_layout_preserves_the_chosen_extension(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path, name: str
) -> None:
    """Stating the format must not rewrite the destination the user named.

    `OmeTiffFormat` rebuilds the output path from its own `suffix` field, whose
    default is ".ome.tiff" -- so a destination named ".ome.tif" would silently
    come back with the other spelling.
    """
    from ome_writers import AcquisitionSettings

    set_theme(DARK_THEME)
    wdg = MemoryMDAWidget(mmcore)
    qtbot.addWidget(wdg)
    wdg.save_info.setValue(
        {
            "save_dir": str(tmp_path),
            "save_name": name,
            "format": "ome-tiff",
            "should_save": True,
        }
    )

    output = wdg.prepare_mda()
    assert isinstance(output, AcquisitionSettings)
    assert output.format.suffix == f".{name.split('.', 1)[1]}"
    # the resolved single-position destination keeps the name that was typed
    resolved = output.format.get_output_path(output.root_path, num_positions=1)
    assert Path(resolved).name == name


# ---------------------------------------------------------------------------
# MDA editor presentation (collapsible vs topbar)
# ---------------------------------------------------------------------------


def test_mda_kind_menu_offers_all_presentations(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Right-clicking the MDA button offers all flavours, current one checked."""
    from pymmcore_gui.widgets._panels import MdaKind

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    assert page._mda_kind == MdaKind.COLLAPSIBLE

    button = page.panel_button(PanelKey.MDA)
    assert button.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu

    menus: list[QMenu] = []

    class SpyMenu(QMenu):
        # patching QMenu.exec itself does nothing on PySide6, where an instance
        # call doesn't go through the class attribute
        def exec(self, *a: object) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
            menus.append(self)

    with patch.object(acquire_module, "QMenu", SpyMenu):
        page._popup_mda_kind_menu(QPoint(0, 0))
    assert len(menus) == 1
    actions = menus[0].actions()
    assert [a.text() for a in actions] == ["Collapsible", "Topbar"]
    assert [a.isChecked() for a in actions] == [True, False]


def test_switching_mda_kind_carries_the_users_work_across(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path
) -> None:
    """Both presentations behave identically, so state must survive the swap."""
    from pymmcore_gui.widgets._panels import MdaKind

    kind = MdaKind.TOPBAR
    expected_type = "TopbarMemoryMDAWidget"

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    mda = page.mda_widget
    mda.setValue(
        useq.MDASequence(
            stage_positions=(useq.Position(x=1, y=2), useq.Position(x=3, y=4)),
            channels=(useq.Channel(config="DAPI", exposure=7),),
        )
    )
    mda.save_info.setValue(
        {
            "save_dir": str(tmp_path),
            "save_name": "run.ome.tif",
            "format": "ome-tiff",
            "should_save": True,
        }
    )
    mda.setTiffLayout("master-tiff")
    sequence, save_info = mda.value(), dict(mda.save_info.value())

    page._set_mda_kind(kind)

    swapped = page.mda_widget
    assert type(swapped).__name__ == expected_type
    assert swapped is not mda
    assert swapped.value() == sequence
    assert dict(swapped.save_info.value()) == save_info
    assert swapped.tiffLayout() == "master-tiff"
    # the page is bound to the new widget, and the dock shows it
    assert page._mda is swapped
    dock = page._panels[PanelKey.MDA].dock
    assert dock is not None and dock.widget() is swapped
    assert mda.parentWidget() is page
    assert not mda.isVisible()

    # switching back reuses the original instance, so nothing typed is lost
    page._set_mda_kind(MdaKind.COLLAPSIBLE)
    assert page.mda_widget is mda


def test_acquire_page_deletion_destroys_cached_editors(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Inactive editor presentations must not outlive their owning page."""
    from pymmcore_gui.widgets._panels import MdaKind, StageKind

    owner = QWidget()
    qtbot.addWidget(owner)
    page = AcquirePage(mmcore, parent=owner)
    page._set_mda_kind(MdaKind.TOPBAR)
    page.panel_button(PanelKey.STAGES).setChecked(True)
    page._set_stage_kind(StageKind.PER_DEVICE)
    editors = (*page._mda_widgets.values(), *page._stage_widgets.values())
    destroyed = [Mock() for _ in editors]
    for editor, callback in zip(editors, destroyed, strict=True):
        editor.destroyed.connect(callback)

    # A pending topology change must not re-enter the dock tree during close.
    page._topology_relock_timer.start()
    page.close()
    assert not page._topology_relock_timer.isActive()
    assert not page._width_locked_areas
    page.deleteLater()
    qtbot.waitUntil(lambda: all(callback.called for callback in destroyed))


def test_switching_mda_kind_is_refused_mid_acquisition(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The running widget holds the lock and overlay; swapping would strand both."""
    from pymmcore_gui.widgets._panels import MdaKind

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    before = page.mda_widget

    page._mda_locked = True
    page._set_mda_kind(MdaKind.TOPBAR)

    assert page._mda_kind == MdaKind.COLLAPSIBLE
    assert page.mda_widget is before


def test_mda_kind_survives_a_layout_round_trip(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The chosen presentation is part of the saved arrangement."""
    from pymmcore_gui._layouts import AcquireLayout
    from pymmcore_gui.widgets._panels import MdaKind

    page = AcquirePage(mmcore)
    qtbot.addWidget(page)
    page.panel_button(PanelKey.MDA).click()
    page.show()
    qtbot.waitExposed(page)
    page._set_mda_kind(MdaKind.TOPBAR)

    restored = AcquireLayout.from_dict(page.current_layout().to_dict())
    assert restored.mda_kind == MdaKind.TOPBAR

    other = AcquirePage(mmcore)
    qtbot.addWidget(other)
    other.show()
    qtbot.waitExposed(other)
    assert other._mda_kind == MdaKind.COLLAPSIBLE
    other.apply_layout(restored)
    assert other._mda_kind == MdaKind.TOPBAR
    assert type(other.mda_widget).__name__ == "TopbarMemoryMDAWidget"
    qtbot.waitUntil(other.mda_widget.isVisible)


def test_layout_without_mda_kind_defaults_to_collapsible() -> None:
    """Layouts saved before this option existed must still load."""
    from pymmcore_gui._layouts import AcquireLayout
    from pymmcore_gui.widgets._panels import MdaKind

    assert AcquireLayout.from_dict({"panels": ["mda"]}).mda_kind == MdaKind.COLLAPSIBLE


@pytest.mark.parametrize("kind", ["collapsible", "topbar"])
def test_all_mda_presentations_behave_identically(
    mmcore: CMMCorePlus, qtbot: QtBot, tmp_path: Path, kind: str
) -> None:
    """Whatever the layout, the app-level behaviour must be the same."""
    from ome_writers import AcquisitionSettings, OmeTiffFormat

    from pymmcore_gui.widgets._panels import MDA_WIDGET_FACTORIES

    set_theme(DARK_THEME)
    widget = cast("MemoryMDAWidgetBase", MDA_WIDGET_FACTORIES[kind](QWidget(), mmcore))
    qtbot.addWidget(cast("QWidget", widget))

    # the app's channel table, not upstream's
    assert type(widget.channels).__name__ == "MDAChannelTable"
    # the OME-TIFF layout option, defaulting the same way
    assert widget.tiffLayout() == "self-contained"
    # turning an axis on works without the caller knowing the presentation
    widget.revealAxis("p")
    # and saving resolves to ome-writers settings carrying that layout
    widget.save_info.setValue(
        {
            "save_dir": str(tmp_path),
            "save_name": "x.ome.tiff",
            "format": "ome-tiff",
            "should_save": True,
        }
    )
    output = widget.prepare_mda()
    assert isinstance(output, AcquisitionSettings)
    assert isinstance(output.format, OmeTiffFormat)
    assert output.format.multi_file_metadata == "self-contained"


def test_stage_explorer_disabled_without_pixel_size(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """No pixel calibration (pixel size 0) disables the Explorer instead of crashing.

    The core reports an all-zero affine in that state; building a Vispy transform
    from it used to raise ``LinAlgError: Singular matrix``.
    """
    set_theme(DARK_THEME)
    explorer = ThemedStageExplorer(mmcore=mmcore)
    qtbot.addWidget(explorer)
    assert mmcore.getPixelSizeUm() > 0
    assert explorer.isEnabled()

    # An objective/resolution preset without calibration.
    mmcore.deletePixelSizeConfig(mmcore.getCurrentPixelSizeConfig())
    assert mmcore.getPixelSizeUm() == 0
    mmcore.events.pixelSizeChanged.emit(0.0)
    mmcore.events.pixelSizeAffineChanged.emit(*mmcore.getPixelSizeAffine())
    qtbot.waitUntil(lambda: not explorer.isEnabled())
    assert explorer.toolTip()
    assert explorer._no_pixel_banner.isVisibleTo(explorer)
    assert not explorer._no_pixel_banner._icon.pixmap().isNull()

    # Nothing that would apply the singular transform may raise.
    explorer.refreshPixelGeometry()
    explorer._update_stage_pos_marker(10.0, 20.0)
    explorer._add_image_and_update_widget(np.zeros((8, 8), dtype=np.uint16), 0.0, 0.0)
    assert not explorer._tiles

    # Calibration back: the Explorer is usable again.
    mmcore.definePixelSizeConfig("Res", "Objective", "Label", "Nikon 10X S Fluor")
    mmcore.setPixelSizeUm("Res", 1.0)
    mmcore.setPixelSizeConfig("Res")
    assert mmcore.getPixelSizeUm() == 1.0
    mmcore.events.pixelSizeChanged.emit(1.0)
    qtbot.waitUntil(explorer.isEnabled)
    assert not explorer.toolTip()
    assert not explorer._no_pixel_banner.isVisibleTo(explorer)


def test_stage_explorer_disabled_with_pixel_size_for_any_camera(
    mmcore: CMMCorePlus, qtbot: QtBot, second_camera: str
) -> None:
    """With several cameras, the pixel size may be another camera's."""
    explorer = ThemedStageExplorer(mmcore=mmcore)
    qtbot.addWidget(explorer)
    assert not explorer.isEnabled()
    assert "'Res10x' is for any camera" in explorer._no_pixel_banner._text.text()

    for preset in mmcore.getAvailablePixelSizeConfigs():
        mmcore.definePixelSizeConfig(preset, "Core", "Camera", "Camera")
    qtbot.waitUntil(explorer.isEnabled)
    # the presets are not for the second camera: it has no pixel size
    mmcore.setProperty("Core", "Camera", second_camera)
    qtbot.waitUntil(lambda: not explorer.isEnabled())


def test_stage_explorer_follows_objective_pixel_size(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """Switching objectives with/without a pixel size toggles the Explorer."""
    set_theme(DARK_THEME)
    mmc = mmcore
    # An objective position that has no pixel-size preset.
    mmc.defineConfig("Objective", "no-px", "Objective", "Label", "Objective-2")
    explorer = ThemedStageExplorer(mmcore=mmc)
    qtbot.addWidget(explorer)
    explorer.show()

    for preset in ("no-px", "20X", "no-px", "10X", "no-px"):
        mmc.setConfig("Objective", preset)
        expected = preset != "no-px"

        def explorer_matches(expected: bool = expected) -> bool:
            return explorer.isEnabled() == expected

        qtbot.waitUntil(explorer_matches, timeout=2000)
        assert (mmc.getPixelSizeUm() > 0) == expected


@pytest.mark.parametrize(
    "sequence, warns",
    [
        (useq.MDASequence(grid_plan=useq.GridRowsColumns(rows=2, columns=2)), True),
        (useq.MDASequence(grid_plan=useq.GridWidthHeight(width=100, height=100)), True),
        (
            useq.MDASequence(
                stage_positions=(
                    useq.Position(
                        x=0,
                        y=0,
                        sequence=useq.MDASequence(
                            grid_plan=useq.GridRowsColumns(rows=2, columns=2)
                        ),
                    ),
                )
            ),
            True,
        ),
        (
            useq.MDASequence(
                time_plan=useq.TIntervalLoops(interval=timedelta(0), loops=2)
            ),
            False,
        ),
    ],
    ids=["rows_columns", "width_height", "position_subsequence", "no_grid"],
)
def test_run_without_pixel_size_blocks_grid_plans(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    sequence: useq.MDASequence,
    warns: bool,
) -> None:
    """A grid needs the FOV, hence the pixel size: it cannot run without one."""
    from pymmcore_gui._qt.QtWidgets import QMessageBox

    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    mda.save_info.setChecked(False)
    mda.setValue(sequence)
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)

    assert mmcore.getPixelSizeUm() > 0
    assert mda.prepare_mda() is not False

    mmcore.deletePixelSizeConfig(mmcore.getCurrentPixelSizeConfig())
    assert mmcore.getPixelSizeUm() == 0
    assert (mda.prepare_mda() is False) == warns
    assert warning.called == warns
    if warns:
        assert NO_PIXEL_SIZE in warning.call_args.args[2]


def test_run_blocks_grid_plans_with_pixel_size_for_any_camera(
    mmcore: CMMCorePlus,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    second_camera: str,
) -> None:
    from pymmcore_gui._qt.QtWidgets import QMessageBox

    mda = MemoryMDAWidget(mmcore)
    qtbot.addWidget(mda)
    mda.save_info.setChecked(False)
    mda.setValue(useq.MDASequence(grid_plan=useq.GridRowsColumns(rows=2, columns=2)))
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)

    assert mda.prepare_mda() is False
    assert "'Res10x' is for any camera" in warning.call_args.args[2]
    for preset in mmcore.getAvailablePixelSizeConfigs():
        mmcore.definePixelSizeConfig(preset, "Core", "Camera", "Camera")
    assert mda.prepare_mda() is not False


def _paints_color(button: QPushButton, color: QColor) -> bool:
    image = button.grab().toImage()
    return any(
        image.pixelColor(x, y).name() == color.name()
        for x in range(image.width())
        for y in range(image.height())
    )


@pytest.mark.parametrize("scheme", [DARK_THEME, LIGHT_THEME])
def test_style_dims_the_icon_of_a_disabled_button(qtbot: QtBot, scheme: Theme) -> None:
    """Icon-only or with text, a disabled push button paints its icon disabled."""
    set_theme(scheme)
    disabled = qcolor(theme().text_disabled)
    # a gray one too: the base style's own disabled icon hardly differs on dark
    for color in (QColor("#00ff00"), qcolor(theme().text_secondary)):
        for text in ("", "Run"):
            button = QPushButton(text)
            qtbot.addWidget(button)
            button.setProperty("variant", "subtle")
            button.setIcon(QIconifyIcon("mdi:cog", color=color.name()))
            button.setIconSize(QSize(20, 20))
            button.resize(80, 40)

            assert _paints_color(button, color)
            button.setEnabled(False)
            assert not _paints_color(button, color)
            assert _paints_color(button, disabled)


def test_style_leaves_a_disabled_opaque_pixmap_to_the_base_style(qtbot: QtBot) -> None:
    """A filled shape would turn e.g. a photo into a solid block."""
    set_theme(DARK_THEME)
    pixmap = QPixmap(8, 8)
    pixmap.fill(QColor("#00ff00"))
    disabled = QIcon(pixmap).pixmap(QSize(8, 8), QIcon.Mode.Disabled).toImage()
    assert disabled.pixelColor(4, 4).name() != qcolor(theme().text_disabled).name()
