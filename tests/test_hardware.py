from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from pymmcore_plus import CMMCorePlus, FocusDirection
from pymmcore_widgets._util import combo_box_height

from _light_source_cfg import load_cfg_with_light_sources
from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QWidget,
)
from pymmcore_gui._theme import set_theme, set_zoom
from pymmcore_gui._theme._dark import DARK_THEME
from pymmcore_gui.widgets._hardware import HardwareSetupPage
from pymmcore_gui.widgets._hardware._peripherals import PeripheralsDialog

if TYPE_CHECKING:
    from pymmcore_plus.model import Device
    from pytestqt.qtbot import QtBot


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


def test_setup_and_peripherals_rows_are_as_tall_as_a_combo_box(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    page._setup.show_installed(page.model.get_device("Objective"))
    state_labels = page._setup.findChild(QTableWidget)
    assert state_labels is not None

    dialog = PeripheralsDialog(page.model.get_device("DHub"), page.model)
    qtbot.addWidget(dialog)

    for table in (state_labels, dialog._table):
        row_height = combo_box_height(table) + 1  # the grid line
        assert (v_header := table.verticalHeader()) is not None
        assert v_header.defaultSectionSize() == row_height
        if table.rowCount():
            assert table.rowHeight(0) == row_height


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
    cfg = load_cfg_with_light_sources(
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
    cfg = load_cfg_with_light_sources(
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
    cfg = load_cfg_with_light_sources(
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
    cfg = load_cfg_with_light_sources(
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
    cfg = load_cfg_with_light_sources(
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
