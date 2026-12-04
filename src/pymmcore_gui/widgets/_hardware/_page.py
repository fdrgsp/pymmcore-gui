"""Hardware Setup tab: the hardware configuration editor, with the app's toolbar."""

from __future__ import annotations

import logging
import shlex
import subprocess
import sys
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from pymmcore_widgets import HardwareConfigWidget
from pymmcore_widgets._icons import StandardIcon
from pymmcore_widgets.hardware_config._panes import AvailableDevicesPane
from pymmcore_widgets.hardware_config._setup_pane import DeviceSetupPane
from superqt.iconify import QIconifyIcon

from pymmcore_gui._array_viewer import set_source_icon
from pymmcore_gui._light_sources import (
    ChannelDeclarations,
    parse_channel_comments,
    write_channel_comments,
)
from pymmcore_gui._qt.QtCore import QEvent, QSize, Qt, QTimer
from pymmcore_gui._qt.QtWidgets import QFileDialog, QMessageBox, QPushButton, QWidget
from pymmcore_gui._theme import qcolor, theme
from pymmcore_gui._unicore import (
    ConfigInfo,
    PyDeviceFolder,
    PyDeviceProblem,
    is_unicore,
    read_config,
    unicore_supported,
    write_devices_path,
)
from pymmcore_gui.widgets._hardware._py_devices import PyDevicesRow
from pymmcore_gui.widgets._tab_page import TabPage
from pymmcore_gui.widgets._warning_label import UnsavedLabel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pymmcore_plus import CMMCorePlus
    from pymmcore_plus.experimental.unicore import PyDeviceLoadError, UniMMCore
    from pymmcore_plus.model import AvailableDevice, Device, Microscope

    from pymmcore_gui._qt.QtWidgets import QStatusBar

logger = logging.getLogger(__name__)


@dataclass
class _LoadReport:
    """What a configuration load couldn't do, for its summary."""

    info: ConfigInfo
    problems: list[PyDeviceProblem] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    locate_folder: bool = False  # the .cfg's device folder is gone


@dataclass
class _LoadLosses:
    """What saving over the loaded `.cfg` would drop from it."""

    path: Path
    skipped: list[str]  # Python devices declared in the file that didn't load
    failed_settings: list[PyDeviceProblem]  # on devices that did


def _same_file(a: Path, b: Path) -> bool:
    """Whether `a` and `b` name one existing file, whatever their spelling."""
    return a.exists() and b.exists() and a.samefile(b)


class _AvailableDevicesPane(AvailableDevicesPane):
    """The available devices, with the Python ones marked."""

    def _row_values(self, dev: AvailableDevice) -> tuple[str, str, str]:
        library, adapter, dev_type = super()._row_values(dev)
        if dev.is_py_device:
            library = f"{library} (Py)"
        return library, adapter, dev_type


class _DeviceSetupPane(DeviceSetupPane):
    """The selected device's settings, with Remove in the app's red."""

    def _update_icon(self) -> None:
        super()._update_icon()
        if (button := self._remove_btn) is not None:
            button.setIcon(StandardIcon.DELETE.icon(qcolor(theme().status_red).name()))


class _HardwareConfigEditor(HardwareConfigWidget):
    """The editor, with Python devices and the app's questions."""

    # listed while the base class is being created
    _py_available: Sequence[AvailableDevice] = ()

    def __init__(self, core: CMMCorePlus | None, py_folder: PyDeviceFolder) -> None:
        super().__init__(mmcore=core)
        # The window supplies checks for workflows and editors on other pages.
        self.busy_reason: Callable[[], str] = self._default_busy_reason
        self.confirm_other_edits: Callable[[], bool] = lambda: True
        self._py_folder = py_folder
        self._py_problems: list[PyDeviceProblem] = []
        self._losses: _LoadLosses | None = None

        self._py_row = PyDevicesRow()
        self._py_row.loadRequested.connect(self._load_py_folder)
        self._py_row.detailsRequested.connect(self._show_scan_problems)
        if not unicore_supported():
            self._py_row.set_unavailable(
                "Python devices need pyMM run from source (`pip install pymmcore-gui`)."
            )
        elif not is_unicore(self._core):
            self._py_row.set_unavailable(
                "Start pyMM with `pymm -u` to use Python devices."
            )
        self._available_layout.addWidget(self._py_row)

    def _create_setup_pane(self) -> DeviceSetupPane:
        return _DeviceSetupPane()

    def discard_changes(self) -> bool:
        """Load the configuration file again, or start again without one.

        Returns False, after telling the user why, if it was not loaded.
        """
        if not (path := self.model.config_file):
            self.resetConfig()
            return True
        try:
            return self.loadFile(path)
        except Exception as e:
            self._warn(f"Failed to load {path}:\n\n{e}")
            return False

    def use_adapter_path(self, path: str) -> None:
        """Unload everything and list the devices of the Micro-Manager in `path`."""
        self.resetConfig(
            f"Switching to {Path(path).name}…",
            before_scan=lambda: self._set_adapter_path(path),
        )

    def _set_adapter_path(self, path: str) -> None:
        try:
            self._core.setDeviceAdapterSearchPaths([path])
        except Exception as e:
            self._warn(f"Failed to use the device adapters in {path}:\n\n{e}")
            return
        # CMMCorePlus resolves relative config names (e.g. "MMConfig_demo.cfg")
        # against the install it was *constructed* with, which is no longer the
        # one in use. There is no public setter for it.
        self._core._mm_path = path

    # ── loading ───────────────────────────────────────────────────

    def load_configuration(
        self,
        path: str | Path,
        *,
        interactive: bool = True,
        py_devices_path: Path | None = None,
    ) -> bool:
        """Load a .cfg, after confirming unsaved edits if `interactive`.

        See `loadFile` for `py_devices_path` and the result.
        """
        question = "Load a different configuration?"
        if interactive and not self._confirm_discard(question):
            return False
        return self.loadFile(
            str(path), interactive=interactive, py_devices_path=py_devices_path
        )

    def loadFile(
        self,
        path: str,
        *,
        interactive: bool = True,
        py_devices_path: Path | None = None,
    ) -> bool:
        """Load a .cfg into the core, then mirror it into the model.

        Check hardware activity before unloading anything. Interactive loads also
        confirm unsaved edits on other pages and skipped Python devices.
        `py_devices_path` repairs a moved folder, applied only after the old devices
        are unloaded. Return False if refused or cancelled; raise if loading fails.
        """
        info = read_config(self._resolve_config(path))
        if py_devices_path is not None:
            info = replace(info, devices_path=py_devices_path.resolve())
        if reason := self.busy_reason():
            self._warn(f"Can't load a configuration while {reason} is running.")
            return False
        if interactive and not self._may_load(info):
            return False
        # before a device being added is unloaded
        if self._core.isSequenceRunning():
            self._core.stopSequenceAcquisition()

        self._report = report = _LoadReport(info)
        if not super().loadFile(str(info.path)):
            return False

        loaded = set(self._core.getLoadedDevices())
        self._losses = _LoadLosses(
            info.path,
            [label for label in info.py_devices if label not in loaded],
            [p for p in report.problems if p.device_kept],
        )
        if info.has_py_lines and not is_unicore(self._core) and not interactive:
            report.notes.append(self._py_devices_unavailable(info))
        if report.problems or report.notes:
            # after the window appears, for a startup load
            QTimer.singleShot(0, lambda: self._show_load_summary(report))
        return True

    def _resolve_config(self, path: str | Path) -> Path:
        """Find `path` as the core would: relative names may be in the MM install."""
        resolved = Path(path).expanduser()
        if not resolved.exists() and not resolved.is_absolute():
            if mm_path := getattr(self._core, "_mm_path", None):
                resolved = Path(mm_path) / resolved
        return resolved.absolute()

    def _may_load(self, info: ConfigInfo) -> bool:
        """Confirm other pages' edits can be discarded and Python devices skipped."""
        if not self.confirm_other_edits():
            return False
        if not info.has_py_lines or is_unicore(self._core):
            return True
        text = f"{self._py_devices_unavailable(info)}\n\nLoad it without them?"
        choice = self._choose("Python devices", text, "Load without them")
        return choice is not None

    def _default_busy_reason(self) -> str:
        return "an acquisition" if self._core.mda.is_running() else ""

    def _py_devices_unavailable(self, info: ConfigInfo) -> str:
        """Explain why this session can't load the `.cfg`'s Python devices."""
        text = f"{info.path.name} declares Python devices, which "
        if not unicore_supported():
            return text + (
                "need pyMM run from source (`pip install pymmcore-gui`). The "
                "rest of the configuration can still be loaded."
            )
        args = ["pymm", "-c", str(info.path)]
        command = (
            subprocess.list2cmdline(args)
            if sys.platform == "win32"
            else shlex.join(args)
        )
        return text + (
            "this session can't load. To use them, close pyMM and reopen it "
            f"with `{command}` or `pymm --unicore` (`-u`)."
        )

    def _load_into_core(self, path: str) -> None:
        """Load into the core; on UniMMCore, switch folders and tolerate."""
        core = self._core
        if not is_unicore(core):
            super()._load_into_core(path)
            return

        report = self._report
        # the old devices go first: only then may the folder's modules change
        try:
            core.unloadAllDevices()
        except Exception as e:
            report.notes.append(f"Shutting down the previous devices failed: {e}")
        folder, note = self._py_folder.folder_for(report.info)
        if note:
            report.notes.append(note)
        report.locate_folder = folder is None and report.info.devices_path is not None
        self._activate_py_folder(folder)

        def _on_error(err: PyDeviceLoadError) -> None:
            report.problems.append(PyDeviceProblem.from_load_error(err))

        cast("UniMMCore", core).loadSystemConfiguration(path, on_device_error=_on_error)

    def _show_load_summary(self, report: _LoadReport) -> None:
        """List what didn't load, offering to locate a device folder that moved."""
        skipped: dict[str, str] = {}
        settings: list[str] = []
        for p in report.problems:
            if p.device_kept:
                settings.append(f"  • {p.source}: {p.message()}")
            elif p.source in skipped:  # its shutdown failed too
                skipped[p.source] += f"; {p.message()}"
            else:
                skipped[p.source] = p.message()
        sections = []
        if skipped:
            lines = "\n".join(f"  • {label}: {msg}" for label, msg in skipped.items())
            sections.append(f"Python devices that were skipped:\n{lines}")
        if settings:
            sections.append(
                "Settings that failed on devices that loaded:\n" + "\n".join(settings)
            )
        if report.notes:
            sections.append("\n".join(f"  • {note}" for note in report.notes))

        msg = self._message_box(
            "Configuration loaded with problems",
            f"{report.info.path.name} loaded, but:\n\n" + "\n\n".join(sections),
            report.problems,
        )
        msg.addButton(QMessageBox.StandardButton.Ok)
        if report.locate_folder:
            locate = msg.addButton("Locate folder…", QMessageBox.ButtonRole.ActionRole)
            if locate is not None:
                locate.clicked.connect(lambda: self._locate_py_folder(report.info))
        msg.open()

    def _locate_py_folder(self, info: ConfigInfo) -> None:
        """Browse to a moved device folder and retry through the load safeguards."""
        folder = QFileDialog.getExistingDirectory(self, "Locate the Python devices")
        if not folder:
            return
        try:
            self.load_configuration(info.path, py_devices_path=Path(folder))
        except Exception as e:
            self._warn(f"Failed to load {info.path}:\n\n{e}")

    # ── python devices ────────────────────────────────────────────

    def _activate_py_folder(self, folder: Path | None) -> None:
        """Switch to `folder`: no device from the current one may be loaded."""
        changed = folder != self._py_folder.path
        self._py_folder.activate(folder)
        if changed:
            self._py_available = ()
            self._py_problems = []
            self._py_row.set_problem_count(0)
        self._py_row.set_path(self._py_folder.path)

    def _load_py_folder(self, text: str) -> None:
        """Activate the typed folder and list its devices (empty: no folder)."""
        folder = Path(text).expanduser().resolve() if text else None
        if folder is not None and not folder.is_dir():
            self._warn(f"{folder} is not a folder.")
            return
        in_use = self._py_folder.devices_in_use(self._core)
        if folder != self._py_folder.path:
            if in_use:
                self._warn(
                    f"Remove {', '.join(in_use)}, or start a New configuration, "
                    "before switching folders."
                )
                return
            self._activate_py_folder(folder)
        # never mix old and new code in one device: reuse what loaded devices use
        result = self._py_folder.scan(purge=not in_use)
        self._py_available = result.devices
        self._py_problems = result.problems
        self._py_row.set_problem_count(len(result.problems))
        self._refresh_available()
        if result.problems or result.notes:
            self._show_scan_problems(result.notes)

    def _show_scan_problems(self, notes: Sequence[str] = ()) -> None:
        """List the files that couldn't be used, with their tracebacks."""
        text = "\n".join(f"  • {p.source}: {p.message()}" for p in self._py_problems)
        if text:
            text = f"Some files couldn't be used:\n\n{text}"
        text = "\n\n".join([text, *notes]).strip()
        self._message_box("Python devices", text, self._py_problems).open()

    def _create_available_pane(self) -> AvailableDevicesPane:
        return _AvailableDevicesPane()

    def _list_available(self) -> list[AvailableDevice]:
        """Return the adapters' devices (and loaded hubs'), plus Python ones."""
        return [*super()._list_available(), *self._py_available]

    def _initialize_device(self, dev: Device, *, reload: bool = False) -> None:
        """Initialize `dev` with its pre-init values.

        A Python device's `initialize()` doesn't raise through the core, so it is
        checked here, and a failed device is unloaded before anything polls it.
        """
        core = self._core
        if reload:
            dev.load(core, reload=True)
        if not (is_unicore(core) and cast("UniMMCore", core).isPyDevice(dev.name)):
            super()._initialize_device(dev)
            return
        for prop in dev.properties:
            if prop.is_pre_init:
                prop.apply_to_core(core, then_update=False)
        core.initializeDevice(dev.name)
        if error := cast("UniMMCore", core).getPyDeviceInitializationError(dev.name):
            try:
                dev.unload(core)
            except Exception as e:
                logger.warning("Failed to unload %r: %s", dev.name, e)
            raise error
        dev.initialized = True
        dev.apply_to_core(core)

    # ── saving ────────────────────────────────────────────────────

    def _confirm_save(self, path: str) -> str | None:
        """Warn before a save drops what didn't load from the file it replaces.

        Returns the path to save to (another one after Save As…), or None.
        """
        losses = self._losses
        if losses is None or not _same_file(Path(path), losses.path):
            return path
        installed = {d.name for d in self._model.devices}
        skipped = [label for label in losses.skipped if label not in installed]
        if not skipped and not losses.failed_settings:
            return path

        name = Path(path).name
        parts = []
        if skipped:
            n = len(skipped)
            devices = "a Python device" if n == 1 else f"{n} Python devices"
            parts.append(
                f"Saving over {name} removes {devices} that didn't load "
                f"({', '.join(skipped)})."
            )
        if failed := losses.failed_settings:
            what = ", ".join(f"{p.setting} on {p.source}" for p in failed)
            parts.append(
                f"These settings failed to load: {what}. Saving over {name} "
                "may replace or remove them."
            )
        text = "\n\n".join([*parts, "Save anyway, or Save As…?"])
        choice = self._choose("Save configuration", text, "Save anyway", "Save As…")
        if choice == "Save anyway":
            return path
        if choice == "Save As…" and (other := self.promptSavePath()):
            return other
        return None

    def _write_config(self, path: str) -> None:
        target = Path(path)
        # Decided before the write, which regenerates the .cfg from scratch and
        # drops the per-channel settings comments it may hold.
        channel_settings = self._channel_settings_to_preserve(target)
        super()._write_config(path)
        if channel_settings:
            write_channel_comments(
                target, self._core.getChannelGroup(), channel_settings
            )
        if self._py_folder.path is not None:
            write_devices_path(target, self._py_folder.path)
        if self._losses is not None and _same_file(target, self._losses.path):
            self._losses = None

    def _channel_settings_to_preserve(self, path: Path) -> ChannelDeclarations:
        """Ask whether to carry over the channel settings of the overwritten file.

        Only declarations naming a channel preset this configuration still defines
        are offered: one for a channel that no longer exists is dead weight, and is
        dropped without asking.
        """
        if not path.is_file() or not (channel_group := self._core.getChannelGroup()):
            return {}
        declarations = parse_channel_comments(path, channel_group)
        presets = set(self._core.getAvailableConfigs(channel_group))
        kept = {p: entries for p, entries in declarations.items() if p in presets}
        if not kept:
            return {}
        names = ", ".join(sorted(kept))
        plural = "s" if len(kept) > 1 else ""
        reply = QMessageBox.question(
            self,
            "Channel Settings",
            f"Do you want to keep the channel settings "
            f"for the {names} channel{plural}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        return kept if reply == QMessageBox.StandardButton.Yes else {}

    # ── messages ──────────────────────────────────────────────────

    def _message_box(
        self, title: str, text: str, problems: Sequence[PyDeviceProblem] = ()
    ) -> QMessageBox:
        """A warning box, with the problems' tracebacks under Details."""
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setWindowTitle(title)
        msg.setTextFormat(Qt.TextFormat.PlainText)
        msg.setText(text)
        msg.finished.connect(msg.deleteLater)
        if details := "\n".join(p.details() for p in problems):
            msg.setDetailedText(details)
        return msg

    def _choose(self, title: str, text: str, *choices: str) -> str | None:
        """Ask with a button per choice plus Cancel; return the choice or None."""
        msg = self._message_box(title, text)
        buttons = [msg.addButton(c, QMessageBox.ButtonRole.AcceptRole) for c in choices]
        msg.setDefaultButton(msg.addButton(QMessageBox.StandardButton.Cancel))
        msg.exec()
        clicked = msg.clickedButton()
        return next(
            (c for b, c in zip(buttons, choices, strict=True) if b is clicked), None
        )


class HardwareSetupPage(TabPage):
    """Hardware configuration editor, with New, Load and Save in the toolbar."""

    def __init__(
        self,
        mmcore: CMMCorePlus | None = None,
        parent: QWidget | None = None,
        *,
        py_folder: PyDeviceFolder | None = None,
    ) -> None:
        super().__init__(parent)
        self._editor = _HardwareConfigEditor(mmcore, py_folder or PyDeviceFolder())
        self._editor.setButtonsVisible(False)
        self._editor.statusMessage.connect(self._show_status)
        if (layout := self._editor.layout()) is not None:
            layout.setContentsMargins(0, 0, 0, 0)  # the page has its own
        self.left.hide()
        self.add_content_widget(self._editor)

        self._toolbar_buttons: list[tuple[QPushButton, str]] = []
        for text, icon, slot in (
            ("New", "material-symbols:add-box-outline-rounded", self.new_config),
            ("Load…", "material-symbols:upload-rounded", self.load_config),
            ("Save…", "material-symbols:save-outline-rounded", self.save_config),
        ):
            btn = QPushButton(text)
            btn.setProperty("variant", "primary")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.clicked.connect(slot)
            self.toolbar.add_widget(btn)
            self._toolbar_buttons.append((btn, icon))
        self.toolbar.add_stretch()
        unsaved = UnsavedLabel()
        self._editor.dirtyChanged.connect(unsaved.setVisible)
        self.toolbar.add_widget(unsaved)
        self._apply_toolbar_icons()

    @property
    def model(self) -> Microscope:
        """The configuration model being edited."""
        return self._editor.model

    def is_dirty(self) -> bool:
        """Whether the hardware configuration has unsaved edits.

        That includes what is being typed, which is applied first.
        """
        self._editor.commitEdits()
        return self._editor.isDirty()

    def new_config(self) -> None:
        """Discard the current configuration and start from scratch."""
        self._editor.newConfig()

    def load_config(self) -> None:
        """Load a .cfg file into the model and into the core."""
        self._editor.loadConfig()

    def load_configuration(self, path: str | Path, *, interactive: bool = True) -> bool:
        """Load a .cfg, asking before anything is lost if `interactive`.

        Return False if refused or cancelled; raise if loading fails.
        """
        return self._editor.load_configuration(path, interactive=interactive)

    @property
    def busy_reason(self) -> Callable[[], str]:
        """Return what is using the hardware, which no load may interrupt, or ""."""
        return self._editor.busy_reason

    @busy_reason.setter
    def busy_reason(self, busy_reason: Callable[[], str]) -> None:
        self._editor.busy_reason = busy_reason

    @property
    def confirm_other_edits(self) -> Callable[[], bool]:
        """Ask whether a load may discard the unsaved edits of other pages."""
        return self._editor.confirm_other_edits

    @confirm_other_edits.setter
    def confirm_other_edits(self, confirm: Callable[[], bool]) -> None:
        self._editor.confirm_other_edits = confirm

    def save_config(self) -> bool:
        """Save the configuration, always asking where."""
        return self._editor.saveConfig()

    def prompt_save_path(self) -> str:
        """Ask where to save, returning "" if the dialog was dismissed.

        Split out from `save_to` so callers that must first commit other editors
        to the core (which can block for seconds on real hardware) can ask first.
        """
        return self._editor.promptSavePath()

    def save_to(self, path: str | Path) -> bool:
        """Write the full configuration to `path`, asking nothing about where.

        Only warns, offering Save As…, if that file has Python devices or
        settings that didn't load, which the rewrite would drop.
        """
        return self._editor.saveTo(str(path))

    def discard_changes(self) -> bool:
        """Unload everything and load the configuration file again, if any.

        Returns False if it was not loaded.
        """
        return self._editor.discard_changes()

    def use_adapter_path(self, path: str) -> None:
        """Point the core at a different Micro-Manager install and rescan.

        Asks nothing: the caller (the main window, which also knows about
        unsaved edits on the Configurations page) has already confirmed.
        """
        self._editor.use_adapter_path(path)

    def _show_status(self, message: str) -> None:
        """Show a transient message in the main window's status bar."""
        win = self.window()
        if (bar := getattr(win, "statusBar", None)) and callable(bar):
            with suppress(Exception):
                cast("QStatusBar", bar()).showMessage(message, 5000)

    # ── theme ─────────────────────────────────────────────────────

    def _apply_toolbar_icons(self) -> None:
        color = qcolor(theme().text_secondary).name()
        size = theme().scaled(16)
        for btn, icon in self._toolbar_buttons:
            set_source_icon(btn, QIconifyIcon(icon, color=color))
            btn.setIconSize(QSize(size, size))

    def changeEvent(self, a0: QEvent | None) -> None:
        if a0 is not None and a0.type() == QEvent.Type.StyleChange:
            self._apply_toolbar_icons()
            m = theme().sp_sm
            self._content_layout.setContentsMargins(m, m, m, m)
        super().changeEvent(a0)
