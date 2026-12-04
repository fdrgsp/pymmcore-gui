"""Hardware Setup tab: the hardware configuration editor, with the app's toolbar."""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, cast

from pymmcore_widgets import HardwareConfigWidget
from pymmcore_widgets._icons import StandardIcon
from pymmcore_widgets.hardware_config._setup_pane import DeviceSetupPane
from superqt.iconify import QIconifyIcon

from pymmcore_gui._array_viewer import set_source_icon
from pymmcore_gui._light_sources import (
    ChannelDeclarations,
    parse_channel_comments,
    write_channel_comments,
)
from pymmcore_gui._qt.QtCore import QEvent, QSize, Qt
from pymmcore_gui._qt.QtWidgets import QMessageBox, QPushButton, QWidget
from pymmcore_gui._theme import qcolor, theme
from pymmcore_gui._unicore import config_needs_unicore, is_unicore
from pymmcore_gui.widgets._tab_page import TabPage
from pymmcore_gui.widgets._warning_label import UnsavedLabel

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus
    from pymmcore_plus.model import Microscope

    from pymmcore_gui._qt.QtWidgets import QStatusBar


class _DeviceSetupPane(DeviceSetupPane):
    """The selected device's settings, with Remove in the app's red."""

    def _update_icon(self) -> None:
        super()._update_icon()
        if (button := self._remove_btn) is not None:
            button.setIcon(StandardIcon.DELETE.icon(qcolor(theme().status_red).name()))


class _HardwareConfigEditor(HardwareConfigWidget):
    """The editor, with the app's questions and its choice of adapters."""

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

    def _confirm_load(self, path: str) -> bool:
        """Ask before loading a config whose Python devices this core ignores."""
        if not config_needs_unicore(path) or is_unicore(self._core):
            return True
        reply = QMessageBox.warning(
            self,
            "Python devices need UniMMCore",
            f"{Path(path).name} declares Python devices (`#py` lines), which the "
            "standard core ignores.\n\nTo use them, restart pyMM and choose this "
            "configuration at startup, or launch with `pymm --unicore`.\n\n"
            "Load it anyway, without them?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _write_config(self, path: str) -> None:
        # Decided before the write, which regenerates the .cfg from scratch and
        # drops the per-channel settings comments it may hold.
        channel_settings = self._channel_settings_to_preserve(Path(path))
        super()._write_config(path)
        if channel_settings:
            write_channel_comments(
                Path(path), self._core.getChannelGroup(), channel_settings
            )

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


class HardwareSetupPage(TabPage):
    """Hardware configuration editor, with New, Load and Save in the toolbar."""

    def __init__(
        self, mmcore: CMMCorePlus | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._editor = _HardwareConfigEditor(mmcore=mmcore)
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

    def save_config(self) -> bool:
        """Save the configuration, always asking where."""
        return self._editor.saveConfig()

    def prompt_save_path(self) -> str:
        """Ask where to save, returning "" if the dialog was dismissed.

        Split out from `save_to` so callers that must first commit other editors
        to the core (which can block for seconds on real hardware) can ask first.
        """
        return self._editor.promptSavePath()

    def save_to(self, path: str) -> bool:
        """Write the full configuration to `path`, asking nothing about where."""
        return self._editor.saveTo(path)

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
