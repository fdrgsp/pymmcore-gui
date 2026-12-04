from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from pymmcore_widgets._icons import StandardIcon

from _light_source_cfg import load_cfg_with_light_sources
from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtGui import QIcon
from pymmcore_gui._qt.QtWidgets import (
    QFileDialog,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
)
from pymmcore_gui._theme import qcolor, theme
from pymmcore_gui.widgets._hardware import HardwareSetupPage
from pymmcore_gui.widgets._warning_label import UnsavedLabel

if TYPE_CHECKING:
    from pathlib import Path

    from pymmcore_plus import CMMCorePlus
    from pytestqt.qtbot import QtBot


@pytest.fixture
def page(mmcore: CMMCorePlus, qtbot: QtBot) -> HardwareSetupPage:
    page = HardwareSetupPage(mmcore)
    qtbot.addWidget(page)
    return page


def test_hardware_toolbar_replaces_the_editor_buttons(page: HardwareSetupPage) -> None:
    buttons = page.toolbar.findChildren(QPushButton)
    assert [button.text() for button in buttons] == ["New", "Load…", "Save…"]
    assert all(button.property("variant") == "primary" for button in buttons)
    assert all(button.focusPolicy() == Qt.FocusPolicy.NoFocus for button in buttons)
    assert page._editor._buttons.isHidden()
    assert page.left.isHidden()


def test_hardware_toolbar_warns_of_unsaved_changes(
    page: HardwareSetupPage, tmp_path: Path
) -> None:
    label = page.toolbar.findChild(UnsavedLabel)
    assert label is not None
    assert label.isHidden()
    page._editor._roles._combos["Focus"].setCurrentText("Z1")
    assert not label.isHidden()
    assert page.save_to(str(tmp_path / "out.cfg"))
    assert label.isHidden()


def test_hardware_toolbar_edits_the_configuration(
    page: HardwareSetupPage, mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    new, load, save = page.toolbar.findChildren(QPushButton)
    page._editor._roles._combos["Focus"].setCurrentText("Z1")
    assert page.is_dirty()

    cfg = tmp_path / "out.cfg"
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(cfg), "")):
        save.click()
    assert "Property,Core,Focus,Z1" in cfg.read_text().splitlines()
    assert page.model.config_file == str(cfg)
    assert not page.is_dirty()

    new.click()
    assert not page.model.devices
    assert list(mmcore.getLoadedDevices()) == ["Core"]

    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(cfg), "")):
        load.click()
    assert mmcore.getFocusDevice() == "Z1"
    assert page.model.get_device("Z1")


def test_remove_looks_like_the_other_buttons_with_a_red_icon(
    page: HardwareSetupPage,
) -> None:
    setup = page._editor._setup
    page._editor._show_installed(page.model.get_device("DHub"))
    assert (remove := setup._remove_btn) is not None
    assert (peripherals := setup._add_btn) is not None
    assert remove.property("variant") == peripherals.property("variant")
    with patch.object(
        StandardIcon, "icon", autospec=True, return_value=QIcon()
    ) as icon:
        setup._update_icon()
    icon.assert_called_once_with(StandardIcon.DELETE, qcolor(theme().status_red).name())


def test_hardware_edits_show_in_the_status_bar(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    window = QMainWindow()
    qtbot.addWidget(window)
    page = HardwareSetupPage(mmcore)
    window.setCentralWidget(page)
    page._editor._roles._combos["Focus"].setCurrentText("Z1")
    assert (bar := window.statusBar()) is not None
    assert "Z1" in bar.currentMessage()


def test_what_is_being_typed_is_an_unsaved_edit(
    page: HardwareSetupPage, qtbot: QtBot
) -> None:
    page._editor._show_installed(page.model.get_device("Camera"))
    page.show()
    page.activateWindow()
    edit = next(
        e
        for e in page._editor._setup.findChildren(QLineEdit)
        if e.text().startswith("10000")
    )
    edit.setFocus()
    qtbot.waitUntil(edit.hasFocus)
    edit.selectAll()
    edit.insert("5000")
    assert page.is_dirty()


def test_discarding_changes_loads_the_file_again(
    page: HardwareSetupPage, mmcore: CMMCorePlus
) -> None:
    devices = set(mmcore.getLoadedDevices())
    yes = QMessageBox.StandardButton.Yes
    with patch.object(QMessageBox, "question", return_value=yes):  # to remove it
        page._editor._on_remove_requested(page.model.get_device("Z1"))
    assert page.is_dirty()
    assert page.discard_changes()
    assert not page.is_dirty()
    assert set(mmcore.getLoadedDevices()) == devices
    assert "Z1" in {d.name for d in page.model.devices}


def test_discarding_changes_without_a_file_unloads_everything(
    page: HardwareSetupPage, mmcore: CMMCorePlus
) -> None:
    page.new_config()
    mmcore.loadDevice("Cam", "DemoCamera", "DCam")
    page._editor._set_dirty(True)
    assert page.discard_changes()
    assert not page.is_dirty()
    assert list(mmcore.getLoadedDevices()) == ["Core"]


def test_changes_are_kept_if_the_file_is_missing(
    page: HardwareSetupPage, mmcore: CMMCorePlus
) -> None:
    page._editor._roles._combos["Focus"].setCurrentText("Z1")
    page.model.config_file = "missing.cfg"
    with patch.object(QMessageBox, "warning") as warning:
        assert not page.discard_changes()
    warning.assert_called_once()
    assert page.is_dirty()
    assert mmcore.getFocusDevice() == "Z1"


def test_switching_adapters_rescans_after_unloading(
    page: HardwareSetupPage, mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    calls: list[str] = []

    def set_paths(paths: list[str]) -> None:
        assert paths == [str(tmp_path)]
        assert list(mmcore.getLoadedDevices()) == ["Core"]
        calls.append("set path")

    def list_available() -> list:
        calls.append("scan")
        return []

    with (
        patch.object(mmcore, "setDeviceAdapterSearchPaths", set_paths),
        patch.object(
            type(page._editor),
            "_list_available",
            side_effect=list_available,
        ),
        patch.object(mmcore, "_mm_path", mmcore._mm_path),
    ):
        page.use_adapter_path(str(tmp_path))
        assert mmcore._mm_path == str(tmp_path)

    assert calls == ["set path", "scan"]
    assert not page.model.devices


def test_failing_to_switch_adapters_warns(
    page: HardwareSetupPage, mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    mm_path = mmcore._mm_path
    with (
        patch.object(
            mmcore, "setDeviceAdapterSearchPaths", side_effect=RuntimeError("no")
        ),
        patch.object(QMessageBox, "warning") as warning,
    ):
        page.use_adapter_path(str(tmp_path))
    warning.assert_called_once()
    assert mmcore._mm_path == mm_path


def _load(page: HardwareSetupPage, cfg: Path) -> None:
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(cfg), "")):
        page.load_config()


def test_saving_over_a_cfg_offers_to_keep_its_light_sources(
    page: HardwareSetupPage, mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    """Microscope.save() rewrites the file, so the comment block must be re-added."""
    cfg = load_cfg_with_light_sources(
        mmcore, tmp_path, [("DAPI", "Camera", "TestProperty1", 0.05)]
    )
    _load(page, cfg)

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
    page: HardwareSetupPage, mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    cfg = load_cfg_with_light_sources(
        mmcore,
        tmp_path,
        [
            ("FITC", "Camera", "TestProperty2", 3.0),
            ("Cy5", "Camera", "TestProperty1", 0.05),
        ],
    )
    _load(page, cfg)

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
    page: HardwareSetupPage, mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    cfg = load_cfg_with_light_sources(
        mmcore, tmp_path, [("DAPI", "Camera", "TestProperty1", 0.05)]
    )
    _load(page, cfg)

    with patch.object(
        QMessageBox, "question", return_value=QMessageBox.StandardButton.No
    ):
        assert page.save_to(str(cfg))

    assert "#@LightSource" not in cfg.read_text()


def test_light_sources_for_removed_channels_are_dropped_without_asking(
    page: HardwareSetupPage, mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    """A declaration for a channel the configuration no longer defines is dead."""
    cfg = load_cfg_with_light_sources(
        mmcore, tmp_path, [("NoSuchChannel", "Camera", "TestProperty1", 0.05)]
    )
    _load(page, cfg)

    with patch.object(QMessageBox, "question") as question:
        assert page.save_to(str(cfg))

    assert not question.called
    assert "#@LightSource" not in cfg.read_text()


def test_saving_to_a_new_file_never_asks_about_light_sources(
    page: HardwareSetupPage, mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    cfg = load_cfg_with_light_sources(
        mmcore, tmp_path, [("DAPI", "Camera", "TestProperty1", 0.05)]
    )
    _load(page, cfg)

    dest = tmp_path / "somewhere_else.cfg"
    with patch.object(QMessageBox, "question") as question:
        assert page.save_to(str(dest))

    assert not question.called
    assert "#@LightSource" not in dest.read_text()
    # and the file that *does* hold them is untouched
    assert "#@LightSource" in cfg.read_text()
