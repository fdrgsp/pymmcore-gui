from __future__ import annotations

import sys
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
from pymmcore_plus.experimental.unicore import SimpleCameraDevice, UniMMCore
from superqt.cmap import QColormapComboBox

from pymmcore_gui._pixel_calibration import (
    CalibrationCaptureSettings,
    CaptureStateTransaction,
    HardwareFingerprint,
    PixelCalibrationResult,
)
from pymmcore_gui._pixel_calibration._models import (
    CalibrationObservation,
    CalibrationWarning,
)
from pymmcore_gui._pixel_calibration._routine import _describe_fit
from pymmcore_gui._qt.QtCore import QEvent, Qt
from pymmcore_gui._qt.QtGui import QPalette
from pymmcore_gui._qt.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFrame,
    QPushButton,
)
from pymmcore_gui._theme import DARK_THEME, LIGHT_THEME, qcolor, set_theme, theme
from pymmcore_gui.widgets._configurations import ConfigurationsPage
from pymmcore_gui.widgets._pixel_calibration_panel import _FrameCore
from pymmcore_gui.widgets._tab_page import TabPage
from pymmcore_gui.widgets._toolbars import LiveButton, SnapButton

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus
    from pytestqt.qtbot import QtBot

    from pymmcore_gui._qt.QtWidgets import QWidget


def test_configuration_style_change_during_construction(
    mmcore: CMMCorePlus, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = TabPage.__init__

    def init_with_style_change(page: TabPage, parent: QWidget | None = None) -> None:
        original(page, parent)
        qtbot.addWidget(page)
        QApplication.sendEvent(page, QEvent(QEvent.Type.StyleChange))

    monkeypatch.setattr(TabPage, "__init__", init_with_style_change)
    page = ConfigurationsPage(mmcore)
    assert page._dirty_label.isHidden()
    assert page._dirty_label._text.palette().color(
        QPalette.ColorRole.WindowText
    ) == qcolor(theme().status_amber)


def test_camera_hint_uses_page_toolbar(
    mmcore: CMMCorePlus, qtbot: QtBot, second_camera: str
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    page.resize(1200, 800)
    page.show()
    qtbot.waitExposed(page)
    hint = page._camera_hint
    assert hint.parentWidget() is page.toolbar
    assert hint.isVisible()
    assert "Res10x, Res20x, Res40x" in hint.text()
    assert hint.toolTip() == hint.text()
    assert not hint.wordWrap()
    assert hint.x() > page.toolbar.width() / 3
    assert hint.width() < hint.fontMetrics().horizontalAdvance(hint.text())
    icon = page._camera_hint_icon
    assert icon.isVisible()
    assert icon.pixmap().toImage() == page._dirty_label._icon.pixmap().toImage()
    page._mark_pixel_dirty()

    for appearance in (LIGHT_THEME, DARK_THEME):
        set_theme(appearance)
        assert hint.palette().color(QPalette.ColorRole.WindowText) == qcolor(
            theme().status_amber
        )
        assert page._dirty_label._text.palette().color(
            QPalette.ColorRole.WindowText
        ) == qcolor(theme().status_amber)
        assert page.toolbar.height() == theme().row_height

    mmcore.unloadDevice(second_camera)
    page._pixel_config._update_clean_state()
    assert hint.isHidden()
    assert icon.isHidden()
    assert not hint.toolTip()
    assert page._dirty_label.isVisible()


def _result_for_selected_resolution(
    page: ConfigurationsPage,
) -> PixelCalibrationResult:
    widget = page._pixel_config
    selected = widget._selected_preset()
    assert selected is not None
    _, preset = selected
    angle = np.deg2rad(21)
    matrix = 0.41234567 * np.asarray(
        [
            [np.cos(angle), np.sin(angle)],
            [np.sin(angle), -np.cos(angle)],
        ]
    )
    shifts = np.asarray(((-60, 0), (60, 0), (0, -55), (0, 55)), dtype=float)
    deltas = shifts @ matrix.T
    fit = _describe_fit(matrix, np.zeros_like(shifts))

    def _observation(shift: np.ndarray, delta: np.ndarray) -> CalibrationObservation:
        return CalibrationObservation(
            stage_position_um=(float(delta[0]), float(delta[1])),
            stage_delta_um=(float(delta[0]), float(delta[1])),
            image_shift_xy=(float(shift[0]), float(shift[1])),
        )

    core = page._core
    fingerprint = HardwareFingerprint(
        camera=str(core.getCameraDevice()),
        xy_stage=str(core.getXYStageDevice()),
        binning=int(core.getBinning(core.getCameraDevice())),
        magnification=float(core.getMagnificationFactor()),
        roi=tuple(int(v) for v in core.getROI(core.getCameraDevice())),  # type: ignore[arg-type]
        image_shape=(int(core.getImageHeight()), int(core.getImageWidth())),
        dtype="uint16",
        channel_count=int(core.getNumberOfCameraChannels()),
        pixel_size_config=str(preset.name),
        config_settings=widget._preset_settings(preset),
    )
    return PixelCalibrationResult(
        fit=fit,
        raw_matrix=matrix,
        raw_pixel_size_um=fit.pixel_size_um,
        fingerprint=fingerprint,
        observations=tuple(
            _observation(shift, delta)
            for shift, delta in zip(shifts, deltas, strict=True)
        ),
        stage_returned=True,
    )


def test_success_auto_populates_selected_row_and_marks_page_dirty(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    page._tabs.setCurrentWidget(page._pixel_config)
    widget = page._pixel_config
    selected = widget._selected_preset()
    assert selected is not None
    row, preset = selected
    resolution_id = str(preset.name)
    old_core_size = float(mmcore.getPixelSizeUmByID(resolution_id))
    result = _result_for_selected_resolution(page)

    assert widget.isClean()
    with qtbot.waitSignal(widget.cleanChanged) as emitted:
        widget._calibration_panel._on_result(result)

    assert emitted.args == [False]
    assert page.is_dirty()
    assert page._pixel_dirty
    assert widget._calibration_panel._phase_label.text() == (
        "Result applied - Configuration has unsaved changes"
    )
    assert preset.pixel_size_um == pytest.approx(result.raw_pixel_size_um)
    assert preset.affine == pytest.approx(
        (
            result.raw_matrix[0, 0],
            result.raw_matrix[0, 1],
            0,
            result.raw_matrix[1, 0],
            result.raw_matrix[1, 1],
            0,
        )
    )
    spin = widget._px_table.table().cellWidget(row, 1)
    assert isinstance(spin, QDoubleSpinBox)
    assert spin.decimals() == 8
    assert spin.value() == pytest.approx(result.raw_pixel_size_um)
    assert widget._affine_table.value() == pytest.approx(preset.affine)
    # Successful measurement only edits the widget; the normal Save-to-core action
    # remains the persistence boundary.
    assert mmcore.getPixelSizeUmByID(resolution_id) == old_core_size


def test_calibration_running_locks_configuration_writes_and_other_tab(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    page._tabs.setCurrentWidget(page._pixel_config)

    page._pixel_config._calibration_panel.calibrationRunningChanged.emit(True)

    assert not page._save_core_btn.isEnabled()
    assert not page._save_file_btn.isEnabled()
    assert not page._tabs.isTabEnabled(page._tabs.indexOf(page._group_tab))
    assert not page._pixel_config._px_table.isEnabled()
    assert not page._pixel_config._value_table.isEnabled()
    assert not page._pixel_config._affine_table.isEnabled()

    page._pixel_config._calibration_panel.calibrationRunningChanged.emit(False)
    assert page._save_core_btn.isEnabled()
    assert page._save_file_btn.isEnabled()
    assert page._tabs.isTabEnabled(page._tabs.indexOf(page._group_tab))
    assert page._pixel_config._px_table.isEnabled()
    assert page._pixel_config._value_table.isEnabled()
    assert page._pixel_config._affine_table.isEnabled()


def test_property_value_edit_updates_calibration_target(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    widget = page._pixel_config
    panel = widget._calibration_panel
    settings = widget._value_table.settings()
    assert settings
    setting = settings[0]
    edited_value = f"{setting.value}-edited"

    model = widget._value_table.view.model()
    assert model is not None
    assert model.setData(model.index(0, 1), edited_value)

    assert panel._target is not None
    assert (
        str(setting.device_label),
        str(setting.property_name),
        edited_value,
    ) in panel._target.settings


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="requires the resizable virtual display provided by Linux CI",
)
def test_calibration_panel_has_form_viewer_and_information_layout(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel
    widget = page._pixel_config

    assert not hasattr(panel, "_channels")
    assert widget._content_splitter.widget(0) is widget._px_table.parentWidget()
    assert widget._content_splitter.widget(1) is widget._value_table
    assert widget._content_splitter.widget(2) is panel
    stretches = []
    for i in range(3):
        w = widget._content_splitter.widget(i)
        assert w is not None
        stretches.append(w.sizePolicy().horizontalStretch())
    assert stretches == [1, 1, 2]
    page._tabs.setCurrentWidget(widget)
    # At this common desktop width, size hints must not override the requested
    # equal left quarters.
    page.resize(1920, 900)
    page.show()
    qtbot.waitExposed(page)
    resolution_width, properties_width, calibration_width = (
        widget._content_splitter.sizes()
    )
    total_width = resolution_width + properties_width + calibration_width
    if total_width < 1800:
        # Unlike Linux CI (Xvfb, an arbitrary virtual resolution), macOS/
        # Windows runners expose a real, fixed-size display that the window
        # manager can silently clamp resize(1920, 900) down to -- there's no
        # way to make this window actually reach the width this check needs
        # to say anything meaningful about the 500 px minimum not
        # dominating. Skip rather than assert something the environment
        # cannot provide the conditions for.
        pytest.skip(
            "window manager did not honor resize(1920, 900) "
            f"(actual splitter width: {total_width}px) -- cannot exercise "
            "the equal-quarters-at-a-wide-desktop behavior here"
        )
    assert abs(resolution_width - properties_width) <= 1
    assert abs(calibration_width - 2 * resolution_width) <= 2
    assert panel._settings_group.title() == "Settings"
    assert not panel._settings_group.isCheckable()
    assert not hasattr(panel, "_advanced_button")
    assert panel._motion_separator.frameShape() is QFrame.Shape.HLine
    for control, label in (
        (panel._safe_radius, panel._safe_radius_label),
        (panel._settle_time, panel._settle_time_label),
        (panel._return_tolerance, panel._return_tolerance_label),
    ):
        assert control.isVisibleTo(panel)
        assert control.toolTip()
        assert label.toolTip() == control.toolTip()
    assert panel._top_splitter.indexOf(panel._settings_group) == 0
    assert panel._top_splitter.indexOf(panel._viewer_widget) == 1
    assert panel._info_group.title() == "Calibration information"
    assert panel._info_splitter.orientation() is Qt.Orientation.Horizontal
    assert panel._info_splitter.widget(0) is panel._result_widget
    assert panel._result_text.frameShape() is QFrame.Shape.NoFrame
    assert panel._result_text.wordWrap()
    assert panel._info_splitter.widget(1) is panel._diagnostics
    assert panel._settle_time.value() == 0.1
    assert panel._camera_combo.currentText() == mmcore.getCameraDevice()
    assert panel._xy_stage_combo.currentText() == mmcore.getXYStageDevice()
    assert panel._xy_stage_combo.toolTip()
    assert panel._channel_group_combo.currentText() == mmcore.getChannelGroup()
    assert panel._channel_combo.currentText() in mmcore.getAvailableConfigs(
        mmcore.getChannelGroup()
    )
    assert isinstance(panel._snap_button, SnapButton)
    assert isinstance(panel._live_button, LiveButton)
    assert panel._snap_button.toolTip() == "Snap"
    assert panel._live_button.toolTip() == "Live"
    assert not panel._snap_button.icon().isNull()
    assert not panel._live_button.icon().isNull()
    assert not panel._start_button.icon().isNull()


def test_xy_stage_can_be_selected_when_core_stage_is_unassigned(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel

    with patch.object(mmcore, "getXYStageDevice", return_value=""):
        panel.refreshHardware()
        panel._xy_stage_combo.setCurrentText("XY")

        assert panel._xy_stage() == "XY"
        assert not panel._unavailable_reason()


@pytest.mark.parametrize("dirty", [False, True])
def test_camera_choices_refresh_when_pixel_tab_is_shown(
    mmcore: CMMCorePlus, qtbot: QtBot, dirty: bool
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    page.show()
    qtbot.waitExposed(page)
    editor = page._pixel_config
    panel = editor._calibration_panel
    if dirty:
        spin = editor._px_table.table().cellWidget(0, 1)
        assert isinstance(spin, QDoubleSpinBox)
        spin.setValue(0.123)
    presets = deepcopy(editor.value())
    camera = panel._camera_combo.currentText()

    page.hide()
    mmcore.loadDevice("Camera2", "DemoCamera", "DCam")
    mmcore.initializeDevice("Camera2")
    page._tabs.setCurrentWidget(editor)
    page.show()
    qtbot.waitUntil(lambda: panel._camera_combo.findText("Camera2") >= 0)
    assert panel._camera_combo.currentText() == camera
    assert editor.value() == presets
    assert editor.isClean() is not dirty

    panel._camera_combo.setCurrentText("Camera2")
    page._tabs.setCurrentWidget(page._group_tab)
    mmcore.unloadDevice("Camera2")
    page._tabs.setCurrentWidget(editor)
    qtbot.waitUntil(lambda: panel._camera_combo.findText("Camera2") < 0)
    assert panel._camera_combo.currentText() == camera
    assert editor.value() == presets
    assert editor.isClean() is not dirty


def test_error_and_success_summary_use_same_information_area(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel
    result_field = panel._result_text

    panel._on_failure("Stage did not settle")
    assert panel._result_text is result_field
    # Text includes an inline icon (see _render_result_text); the stored
    # plain message is always the clean, un-annotated one.
    assert "Stage did not settle" in result_field.text()
    assert panel._result_plain_message == "Stage did not settle"

    panel._on_result(_result_for_selected_resolution(page))
    assert panel._result_text is result_field
    assert "Test-position scatter" in result_field.text()
    assert panel._info_splitter.widget(0) is panel._result_widget
    assert panel._info_splitter.widget(1) is panel._diagnostics
    panel._diagnostics.resize(500, 240)
    assert not panel._diagnostics.grab().isNull()
    assert "one test position's residual" in panel._diagnostics.toolTip()
    assert "(dx, dy)" in panel._diagnostics.toolTip()


def test_result_warnings_are_highlighted(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel
    warning = CalibrationWarning("anisotropy", "Camera-axis pixel sizes differ by 9%.")

    panel._on_result(
        replace(_result_for_selected_resolution(page), warnings=(warning,))
    )

    amber = qcolor(theme().status_amber).name()
    text = panel._result_text.text()
    assert text.startswith(f'<span style="color: {amber};">⚠</span> Calibration')
    assert f'<span style="color: {amber};">⚠ {warning.message}</span>' in text
    assert "The sample may lack detail" in text


def test_test_position_residuals_are_shown_after_fitting(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel
    result = _result_for_selected_resolution(page)

    panel._diagnostics.setResult(None)
    panel._on_observation(result.observations[0], "fit")
    assert panel._diagnostics._result is None
    assert panel._diagnostics._observations == [(result.observations[0], "fit")]
    panel._diagnostics.resize(500, 240)
    assert not panel._diagnostics.grab().isNull()
    assert panel._diagnostics._residual_rows() == []

    panel._on_fit(result.fit)
    assert panel._diagnostics._fit is result.fit
    rows = panel._diagnostics._residual_rows()
    # Measured bottom right, top right, top left, bottom left; drawn in
    # reading order.
    assert [label for label, _vector in rows] == [
        "Test position — top left",
        "Test position — top right",
        "Test position — bottom left",
        "Test position — bottom right",
    ]
    assert all(np.linalg.norm(vector) == 0 for _label, vector in rows)
    panel._on_observation(result.observations[1], "fit")

    panel._on_result(result)
    assert len(panel._diagnostics._observations) == len(result.observations)
    assert len(panel._diagnostics._residual_rows()) == 4

    residuals = np.asarray(((6.0, 0.0), (-2.0, 0.0), (-2.0, 0.0), (-2.0, 0.0)))
    observations = tuple(
        replace(obs, residual_px=(float(residual[0]), float(residual[1])))
        for obs, residual in zip(result.observations, residuals, strict=True)
    )
    diagnostics = replace(
        result,
        fit=_describe_fit(result.fit.matrix, residuals),
        observations=observations,
    )
    panel._diagnostics.setResult(diagnostics)
    norms = {
        label: float(np.linalg.norm(vector))
        for label, vector in panel._diagnostics._residual_rows()
    }
    # The first measurement (bottom right) carries the large residual.
    assert norms == pytest.approx(
        {
            "Test position — top left": 2.0,
            "Test position — top right": 2.0,
            "Test position — bottom left": 2.0,
            "Test position — bottom right": 6.0,
        }
    )


def test_failed_calibration_shows_estimate_without_applying_it(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    widget = page._pixel_config
    panel = widget._calibration_panel
    selected = widget._selected_preset()
    assert selected is not None
    _, preset = selected
    original_size = preset.pixel_size_um
    result = _result_for_selected_resolution(page)

    # Alternating zero-mean residuals make every corner exactly 5 px from the
    # fitted affine, so the reported translation-aware scatter is predictable.
    shifts = np.asarray([obs.image_shift_xy for obs in result.observations])
    residuals = np.asarray(((3.0, 4.0), (-3.0, -4.0), (3.0, 4.0), (-3.0, -4.0)))
    deltas = (shifts + residuals) @ result.fit.matrix.T
    diagnostics = replace(
        result,
        fit=_describe_fit(result.fit.matrix, residuals),
        observations=tuple(
            replace(
                obs,
                stage_delta_um=(float(delta[0]), float(delta[1])),
                residual_px=(float(residual[0]), float(residual[1])),
            )
            for obs, delta, residual in zip(
                result.observations, deltas, residuals, strict=True
            )
        ),
    )

    with qtbot.assertNotEmitted(panel.resultReady):
        panel._on_failure("Point mapping scatter exceeds tolerance", diagnostics)

    summary = panel._result_plain_message
    assert "Estimated pixel size (not accepted): 0.41234567 µm/px" in summary
    # Binning and the magnification factor are both 1 here, so the stored raw
    # size equals the measured one and must not be printed twice.
    assert "stored raw" not in summary
    assert "Test-position scatter: RMS 5.0000 px (worst 5.0000 px)" in summary
    # The same four numbers the Java dialog reports, plus handedness, are shown
    # for a rejected run too, so the measurement can still be judged by eye.
    assert "XScale" in summary
    assert "Rotation" in summary
    assert "Shear" in summary
    assert "Mirrored: yes" in summary
    assert "Point mapping scatter exceeds tolerance" in summary
    assert "four test-position measurements disagree" in summary
    assert "pixel size may be unreliable" in summary
    assert preset.pixel_size_um == original_size
    assert panel._diagnostics._result is diagnostics
    assert not panel._apply_rejected_button.isHidden()
    assert panel._apply_rejected_button.isEnabled()

    with qtbot.waitSignal(panel.resultReady) as emitted:
        qtbot.mouseClick(  # type: ignore[no-untyped-call]
            panel._apply_rejected_button, Qt.MouseButton.LeftButton
        )
    assert emitted.args == [diagnostics, str(preset.name)]
    assert preset.pixel_size_um == pytest.approx(diagnostics.raw_pixel_size_um)
    assert preset.affine == pytest.approx(
        (
            diagnostics.raw_matrix[0, 0],
            diagnostics.raw_matrix[0, 1],
            0,
            diagnostics.raw_matrix[1, 0],
            diagnostics.raw_matrix[1, 1],
            0,
        )
    )
    assert "Rejected calibration applied manually" in panel._result_plain_message
    assert panel._phase_label.text() == (
        "Rejected result applied manually - Configuration has unsaved changes"
    )
    assert panel._apply_rejected_button.isHidden()

    panel._on_failure("Camera snap failed", None)
    assert panel._result_plain_message == "Camera snap failed"
    assert panel._diagnostics._result is None


def test_calibration_outcome_is_preserved_per_resolution(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel
    first_target = panel._target
    assert first_target is not None
    diagnostics = _result_for_selected_resolution(page)

    panel._progress.setValue(850)
    panel._on_failure("Synthetic scatter failure", diagnostics)
    summary = panel._result_plain_message
    assert not panel._apply_rejected_button.isHidden()
    other_target = type(first_target)("Other resolution", (), True)
    panel.setTarget(other_target)

    assert panel._progress.value() == 0
    assert panel._diagnostics._result is None
    assert panel._apply_rejected_button.isHidden()

    panel.setTarget(first_target)

    assert panel._progress.value() == 850
    assert panel._result_plain_message == summary
    assert "Synthetic scatter failure" in summary
    assert "Estimated pixel size (not accepted)" in summary
    assert panel._diagnostics._result is diagnostics
    assert not panel._apply_rejected_button.isHidden()


def test_rejected_result_cannot_be_applied_after_resolution_settings_change(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel
    target = panel._target
    assert target is not None

    panel._on_failure(
        "Synthetic scatter failure", _result_for_selected_resolution(page)
    )
    changed_target = type(target)(
        target.resolution_id,
        (*target.settings, ("Camera", "Binning", "changed")),
        target.binding_is_saved,
    )
    panel.setTarget(changed_target)

    with qtbot.assertNotEmitted(panel.resultReady):
        qtbot.mouseClick(  # type: ignore[no-untyped-call]
            panel._apply_rejected_button, Qt.MouseButton.LeftButton
        )
    assert "settings changed" in panel._result_plain_message
    assert panel._apply_rejected_button.isHidden()


def test_no_resolution_selection_disables_entire_calibration_panel(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    widget = page._pixel_config
    panel = widget._calibration_panel
    assert panel.isEnabled()

    widget._px_table.table().clearSelection()
    assert not panel.isEnabled()

    widget._px_table.table().selectRow(0)
    assert panel.isEnabled()


def test_calibration_preview_hides_controls_and_defaults_to_composite_gray(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    # The live-frame viewer is built lazily (on first Snap / Live / Start
    # calibration) to avoid paying its OpenGL-context realization cost at
    # startup for sessions that never open this panel.
    preview = page._pixel_config._calibration_panel._ensure_preview()
    viewer = preview.viewer
    viewer_widget = viewer.widget()

    assert viewer.display_model.channel_mode.value == "composite"
    assert viewer.display_model.luts[0].cmap.name.endswith("gray")
    assert viewer_widget.add_roi_btn.isHidden()
    assert viewer_widget.ndims_btn.isHidden()
    assert viewer_widget.channel_mode_combo.isHidden()
    assert all(
        combo.isHidden() for combo in viewer_widget.findChildren(QColormapComboBox)
    )
    tooltips = {button.toolTip() for button in viewer_widget.findChildren(QPushButton)}
    assert "Save as OME-TIFF / OME-Zarr" not in tooltips
    assert "Cycle orthogonal views" not in tooltips


def test_multi_camera_utility_identification(mmcore: CMMCorePlus, qtbot: QtBot) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel

    with (
        patch.object(mmcore, "getDeviceLibrary", return_value="Utilities"),
        patch.object(mmcore, "getDeviceName", return_value="Multi Camera"),
        patch.object(
            mmcore,
            "getDeviceDescription",
            return_value="Combine multiple physical cameras",
        ),
    ):
        assert panel._is_multi_camera_utility("VirtualCamera")

    with (
        patch.object(mmcore, "getDeviceLibrary", return_value="DemoCamera"),
        patch.object(mmcore, "getDeviceName", return_value="DCam"),
        patch.object(mmcore, "getDeviceDescription", return_value="Demo camera"),
    ):
        assert not panel._is_multi_camera_utility("Camera")


def test_settings_form_builds_single_channel_capture_settings(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel
    source = next(
        label
        for label, pairs in panel._light_sources.items()
        if pairs == (("Camera", "TestProperty1"),)
    )
    panel._light_source_combo.setCurrentText(source)
    panel._light_intensity.setValue(0.05)
    panel._exposure.setValue(37.5)

    settings = panel._capture_settings()

    assert settings.camera == panel._camera_combo.currentText()
    assert settings.channel_group == panel._channel_group_combo.currentText()
    assert settings.channel_config == panel._channel_combo.currentText()
    assert settings.exposure_ms == pytest.approx(37.5)
    assert settings.light_properties == (("Camera", "TestProperty1", 0.05),)


def test_snap_frame_worker_restores_and_finishes_cleanly(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel
    assert not panel._unavailable_reason()

    # Keep this a worker/thread lifecycle test; NDV rendering is covered by its
    # own widget and is not available on every headless OpenGL test backend.
    with patch.object(panel._ensure_preview(), "append"):
        panel.snapFrame()
        qtbot.waitUntil(lambda: panel._thread is None, timeout=5000)

    assert not panel.isRunning()
    assert panel._phase_label.text() == "Frame snapped - Hardware state restored"


class _CountingCamera(SimpleCameraDevice):
    """A Python camera whose every pixel is the number of frames snapped so far."""

    _count = 0

    def get_exposure(self) -> float:
        return 1.0

    def set_exposure(self, exposure: float) -> None: ...

    def sensor_shape(self) -> tuple[int, int]:
        return (4, 4)

    def dtype(self) -> type[np.uint8]:
        return np.uint8

    def snap(self, buffer: np.ndarray) -> dict:
        self._count += 1
        buffer[:] = self._count
        return {}


@pytest.mark.parametrize("camera", ["Camera", "PyCamera"])
def test_calibration_snaps_silently_on_unicore(camera: str) -> None:
    core = UniMMCore()
    core.loadDevice("Camera", "DemoCamera", "DCam")
    core.loadDevice("XY", "DemoCamera", "DXYStage")
    core.loadPyDevice("PyCamera", _CountingCamera())
    core.initializeAllDevices()
    core.setCameraDevice(camera)
    announced: list[str] = []
    core.events.imageSnapped.connect(announced.append)
    frames: list[object] = []
    proxy = _FrameCore(core, "XY", frames.append)

    images = []
    for _ in range(2):
        proxy.snapImage()
        images.append(proxy.getImage())

    if camera == "PyCamera":
        assert [int(image.max()) for image in images] == [1, 2]
    assert len(frames) == 2
    assert announced == []


def test_unsaved_resolution_row_can_preview_before_first_core_save(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel
    target = panel._target
    assert target is not None
    panel.setTarget(replace(target, resolution_id="New4x", binding_is_saved=False))

    assert not panel._unavailable_reason()
    assert panel._snap_button.isEnabled()
    assert panel._live_button.isEnabled()
    assert panel._start_button.isEnabled()

    with patch.object(panel._ensure_preview(), "append"):
        panel.snapFrame()
        qtbot.waitUntil(lambda: panel._thread is None, timeout=5000)

    assert panel._phase_label.text() == "Frame snapped - Hardware state restored"


def test_live_preview_applies_settings_restores_them_and_retains_fov(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel
    preview = panel._ensure_preview()
    old_exposure = float(mmcore.getExposure())
    start_x, start_y = mmcore.getXYPosition(panel._xy_stage())
    panel._exposure.setValue(old_exposure + 13)

    with patch.object(preview, "append"):
        panel._live_button.click()
        qtbot.waitUntil(mmcore.isSequenceRunning, timeout=5000)

        assert panel._live_button.isChecked()
        assert panel._live_button.toolTip() == "Stop"
        assert panel.isRunning()
        # repaint after each frame, or large color frames only show once stopped
        assert preview.process_events_on_update
        assert mmcore.getExposure() == pytest.approx(old_exposure + 13)
        assert not panel._exposure.isEnabled()
        assert panel._snap_button.isEnabled()
        assert panel._start_button.isEnabled()

        mmcore.setXYPosition(panel._xy_stage(), start_x + 2, start_y + 3)
        mmcore.waitForDevice(panel._xy_stage())
        panel._live_button.click()
        qtbot.waitUntil(lambda: not mmcore.isSequenceRunning(), timeout=5000)

    assert not panel._live_button.isChecked()
    assert panel._live_button.toolTip() == "Live"
    assert not preview.process_events_on_update
    assert not panel.isRunning()
    assert mmcore.getExposure() == pytest.approx(old_exposure)
    assert mmcore.getXYPosition(panel._xy_stage()) == pytest.approx(
        (start_x + 2, start_y + 3), abs=0.01
    )
    assert panel._exposure.isEnabled()
    assert "Starting field of view retained" in panel._phase_label.text()


def test_capture_transaction_applies_target_and_restores_exact_state(
    mmcore: CMMCorePlus,
) -> None:
    old_resolution = str(mmcore.getCurrentPixelSizeConfig())
    old_objective = str(mmcore.getProperty("Objective", "Label"))
    old_exposure = float(mmcore.getExposure())
    old_intensity = str(mmcore.getProperty("Camera", "TestProperty1"))
    resolution_settings = tuple(
        (str(device), str(prop), str(value))
        for device, prop, value in mmcore.getPixelSizeConfigData("Res20x")
    )
    settings = CalibrationCaptureSettings(
        resolution_settings=resolution_settings,
        channel_group="Channel",
        channel_config="DAPI",
        exposure_ms=old_exposure + 7,
        light_properties=(("Camera", "TestProperty1", 0.05),),
    )
    transaction = CaptureStateTransaction(mmcore, settings, resolution_id="Res20x")

    try:
        transaction.apply()
        assert mmcore.getCurrentPixelSizeConfig() == "Res20x"
        assert mmcore.getProperty("Objective", "Label") == "Nikon 20X Plan Fluor ELWD"
        assert mmcore.getExposure() == pytest.approx(old_exposure + 7)
        assert float(mmcore.getProperty("Camera", "TestProperty1")) == pytest.approx(
            0.05
        )
    finally:
        transaction.restore()

    assert mmcore.getCurrentPixelSizeConfig() == old_resolution
    assert mmcore.getProperty("Objective", "Label") == old_objective
    assert mmcore.getExposure() == pytest.approx(old_exposure)
    assert mmcore.getProperty("Camera", "TestProperty1") == old_intensity


def test_capture_transaction_temporarily_selects_and_restores_camera(
    mmcore: CMMCorePlus,
) -> None:
    mmcore.loadDevice("Camera2", "DemoCamera", "DCam")
    mmcore.initializeDevice("Camera2")
    old_camera = str(mmcore.getCameraDevice())
    old_exposure = float(mmcore.getExposure(old_camera))
    mmcore.setCameraDevice("Camera2")
    mmcore.setExposure(23.0)
    mmcore.setCameraDevice(old_camera)
    resolution_id = str(mmcore.getCurrentPixelSizeConfig())
    settings = CalibrationCaptureSettings(
        resolution_settings=tuple(
            (str(device), str(prop), str(value))
            for device, prop, value in mmcore.getPixelSizeConfigData(resolution_id)
        ),
        channel_group="Channel",
        channel_config="DAPI",
        exposure_ms=71.0,
        camera="Camera2",
    )
    transaction = CaptureStateTransaction(mmcore, settings, resolution_id=resolution_id)

    transaction.apply()
    assert mmcore.getCameraDevice() == "Camera2"
    assert mmcore.getExposure("Camera2") == pytest.approx(71.0)
    transaction.restore()

    assert mmcore.getCameraDevice() == old_camera
    assert mmcore.getExposure(old_camera) == pytest.approx(old_exposure)
    mmcore.setCameraDevice("Camera2")
    assert mmcore.getExposure("Camera2") == pytest.approx(23.0)
    mmcore.setCameraDevice(old_camera)


def test_result_text_scrolls_instead_of_clipping(
    mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """A structured result must stay reachable when the pane is narrow.

    Without the scroll area the tail of the message (the "not applied" note in
    particular) is clipped once the pane is narrow enough to wrap it, and the
    label carries no hover text to fall back on.
    """
    page = ConfigurationsPage(mmcore)
    qtbot.addWidget(page)
    panel = page._pixel_config._calibration_panel

    assert panel._result_scroll.widget() is panel._result_text
    assert panel._result_scroll.widgetResizable()
    assert panel._result_scroll.frameShape() == QFrame.Shape.NoFrame
    assert panel._result_scroll.contentsMargins().isNull()
    # Wrapping must handle width, so a horizontal bar would only fight it.
    assert (
        panel._result_scroll.horizontalScrollBarPolicy()
        == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    # The scroll area, not a trailing stretch, takes the spare vertical space.
    result_layout = panel._result_widget.layout()
    assert result_layout is not None
    first_item = result_layout.itemAt(0)
    assert first_item is not None
    assert first_item.widget() is panel._result_scroll

    panel._on_failure(
        "Point mapping scatter exceeds tolerance",
        _result_for_selected_resolution(page),
    )
    # At a narrow width the wrapped message wants more height than a short
    # viewport can give, which is exactly the case the scroll area covers.
    assert panel._result_text.wordWrap()
    assert panel._result_text.heightForWidth(220) > 120
