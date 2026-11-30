import json
import os
import shutil
import sys
import tempfile
import threading
import time
import warnings
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, cast
from uuid import uuid4

from platformdirs import user_data_dir
from pydantic import (
    Base64Bytes,
    BaseModel,
    Field,
    TypeAdapter,
    ValidationError,
    WrapSerializer,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from pymmcore_gui._stitching._models import StitchSettingsV1

APP_NAME = "pymmcore-gui"
USER_DATA_DIR = Path(user_data_dir(appname=APP_NAME))
USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_FILE_NAME = USER_DATA_DIR / "pymm_settings.json"
# what a locked GUI disables, see pymmcore_gui._restrictions
RESTRICTIONS_FILE = USER_DATA_DIR / "restrictions.json"
TESTING = "PYTEST_VERSION" in os.environ
_GLOBAL_SETTINGS: "SettingsV1 | None" = None
# Each flush() saves on a thread of its own, and they can overlap.
_WRITE_LOCK = threading.Lock()


class BaseMMSettings(BaseSettings):
    """Config shared across all settings subclasses."""

    model_config = SettingsConfigDict(
        # don't fail if an extra key is present.  just ignore it
        # (this is important for backwards compatibility)
        # note: this could also be "include", if we want an older version of the app
        # to be able to open a newer version's settings file, without losing data
        extra="ignore",
    )


class MMGuiUserPrefsSource(PydanticBaseSettingsSource):
    """Loads variables from file json file persisted to disk."""

    @staticmethod
    def exists() -> bool:
        """Return True if the settings file exists."""
        return SETTINGS_FILE_NAME.exists()

    @staticmethod
    def content() -> str:
        """Return the contents of the settings file."""
        return SETTINGS_FILE_NAME.read_text(errors="ignore")

    @staticmethod
    def values() -> dict[str, Any]:
        """Return the contents of the settings file."""
        if not MMGuiUserPrefsSource.exists():
            return {}

        if not (content := MMGuiUserPrefsSource.content()):
            # file exists but is empty
            return {}

        values = json.loads(content)
        if not isinstance(values, dict):
            raise ValueError("Settings file does not contain a dictionary.")
        return values

    def _read_settings(self) -> dict[str, Any]:
        """Return the settings values from the source."""
        try:
            return MMGuiUserPrefsSource.values()
        except Exception as e:
            # Never block the application from starting because of a settings file
            note = ""
            # Only for bad contents (JSON errors are ValueErrors): a file that could
            # not be opened right now may be perfectly fine.
            if isinstance(e, ValueError) and (kept := _set_aside(SETTINGS_FILE_NAME)):
                note = f" Using defaults; the file was kept as {kept.name}."
            warnings.warn(
                f"Failed to read settings from {SETTINGS_FILE_NAME}: {e}.{note}",
                RuntimeWarning,
                stacklevel=2,
            )
        return {}

    def __call__(self) -> dict[str, Any]:
        """Return Settings values for this source."""
        if os.getenv("PYMM_NO_SETTINGS"):  # pragma: no cover
            return {}
        values = self._read_settings()
        return _good_data_only(SettingsV1, values, warn=True)

    def get_field_value(
        self, field: FieldInfo, field_name: str
    ) -> tuple[Any, str, bool]:
        """Return the value for a field (required by ABC)."""
        # Nothing to do here. Only implement the return statement to make mypy happy
        return None, "", False  # pragma: no cover


def _set_aside(path: Path) -> Path | None:
    """Move an unreadable settings file away, returning where it went, if anywhere.

    The app carries on with defaults and saves them sooner or later. Without this,
    that save would destroy settings that may well be recoverable by hand.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(
        f"{path.stem}.unreadable-{stamp}-{uuid4().hex}{path.suffix}"
    )
    try:
        path.replace(backup)
    except OSError:
        return None
    return backup


def _good_data_only(
    cls: type[BaseModel], data: dict[str, Any], warn: bool = True
) -> dict[str, Any]:
    """Attempt to extract only the good fields from `data` that are valid for `cls`."""
    cleaned: dict[str, Any] = {}
    model_fields = cls.model_fields
    for key, value in data.items():
        if key in model_fields:
            # check whether the value is valid for the field
            field = model_fields[key]
            annotation = field.annotation
            if (
                isinstance(annotation, type)
                and issubclass(annotation, BaseModel)
                and isinstance(value, dict)
            ):
                cleaned[key] = _good_data_only(annotation, value, warn=warn)
            else:
                try:
                    TypeAdapter(
                        annotation if annotation is not None else Any
                    ).validate_python(value)
                    cleaned[key] = value
                except ValidationError as e:
                    if warn:
                        warnings.warn(
                            f"Could not validate key {key!r} from settings file: {e}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
        elif warn:
            # user supplied something that doesn't exist in the model
            # ignore it, but warn the user
            warnings.warn(
                f"Key {key!r} from settings file not found in model.",
                RuntimeWarning,
                stacklevel=2,
            )
            # we still include it for backwards compatibility
            # it could be an additional function that "cleans" settings.
            cleaned[key] = value
    return cleaned


def _default_widgets() -> set[str]:
    """The legacy window's default open widgets, kept for settings compatibility."""
    return {"pymmcore_gui.config_groups_widget", "pymmcore_gui.mda_widget"}


# set of widgets that are sorted when serialized
WidgetNames = Annotated[set[str], WrapSerializer(lambda v, h: sorted(h(v)))]


class WindowSettingsV1(BaseMMSettings):
    """Passive legacy window data retained for settings-file compatibility.

    The application uses ``ModernWindowSettingsV1``. These fields remain so
    opening and saving existing settings does not erase the old window state.
    """

    geometry: Base64Bytes | None = None
    """Position and size of the main window. Restored with .restoreGeometry()"""
    window_state: Base64Bytes | None = None
    """State of main window's toolbars and dockwidgets. Restored with .restoreState()"""
    dock_manager_state: Base64Bytes | None = None
    """State of dock_manager dockwidgets"""
    open_widgets: WidgetNames = Field(default_factory=_default_widgets)
    """Set of widgets to load on startup, or when restoring settings."""

    @model_validator(mode="before")
    @classmethod
    def _migrate_names(cls, values: Any) -> Any:
        """Migrate old settings to new ones.

        This is a temporary solution until we have a proper migration system.
        """
        if not isinstance(values, dict):
            return values
        # migrate from old settings
        if "initial_widgets" in values:
            values["open_widgets"] = values.pop("initial_widgets")
        return values


class ModernWindowSettingsV1(BaseMMSettings):
    """Persisted state for the modern GUI (``_main_window.MicroManagerGUI``).

    The serialized section remains ``modern_window`` for compatibility.
    Legacy ``WindowSettingsV1`` dock names do not match the acquisition page,
    so its state must not be restored into this window.
    """

    geometry: Base64Bytes | None = None
    """Position and size of the main window. Restored with .restoreGeometry()"""
    acquire_dock_state: Base64Bytes | None = None
    """State of the Acquire page's dock manager. Restored with .restoreState()"""
    acquire_panels: WidgetNames = Field(default_factory=set)
    """Keys (see ``widgets._panels.PanelKey``) of panels open on the Acquire page"""
    acquire_hidden_panels: WidgetNames = Field(default_factory=set)
    """Keys whose Acquire toolbar buttons the user hid from the customize menu.

    The hidden set is stored (rather than the visible one) so a panel added to
    the registry in a later release shows up for existing users by default.
    """
    acquire_stage_devices: WidgetNames = Field(default_factory=set)
    """Device names open in the Stages panel (see ``widgets._stage_control``).

    Not part of ``acquire_dock_state``: each open stage lives in the Stages
    panel's own nested dock manager, which ``CDockManager.saveState()`` on
    the outer manager knows nothing about.
    """
    acquire_stage_kind: str = "xyz"
    """Which Stages-panel widget flavor was active.

    See ``widgets._panels.StageKind`` and ``AcquireLayout.stage_kind``.
    """
    acquire_mda_kind: str = "collapsible"
    """MDA editor presentation, matching AcquireLayout.mda_kind."""
    theme: Literal["dark", "light"] = "dark"
    """Active color theme."""
    zoom: float | None = None
    """Active zoom step (one of ``_theme.ZOOM_STEPS``)."""
    last_layout: str | None = None
    """Name of the layout chosen in the startup dialog last time.

    Either a saved layout (see ``pymmcore_gui._layouts``) or one of the two
    reserved names. Used only to preselect the combo; a name that no longer
    exists is ignored.
    """
    metadata_dialog_geometry: Base64Bytes | None = None
    """Position and size of the image metadata dialog (``restoreGeometry``)."""
    metadata_dialog_tab: str | None = None
    """Title of the image metadata dialog's last selected tab."""

    @property
    def has_last_session_layout(self) -> bool:
        """Whether the auto-saved "Last session" arrangement holds anything."""
        return bool(self.acquire_dock_state and self.acquire_panels)


def _default_max_memory_gb() -> float:
    """60% of the system's currently available RAM, as a first-run default.

    Stage Explorer uses another 20% for its map, leaving 20% headroom for the
    application, Qt, and the operating system when both features are active.
    """
    from pymmcore_gui._utils import system_memory_gb

    _, available_gb = system_memory_gb()
    return max(round(available_gb * 0.6, 1), 0.1)


def _default_camera_buffer_gb() -> float:
    """10% of the system's RAM, at least 0.5 GB, as a first-run default.

    MMCore's own default (250 MB) holds about one second of a fast 4 MP camera.
    """
    from pymmcore_gui._utils import system_memory_gb

    total_gb, _ = system_memory_gb()
    return max(round(total_gb * 0.1, 1), 0.5)


class ScratchSettingsV1(BaseMMSettings):
    """The memory acquisitions use, and where unsaved ones keep their data.

    Used for the "memory" output of MDA runs with saving disabled (see
    ``ome_writers.ScratchFormat``).
    """

    max_memory_gb: float = Field(default_factory=_default_max_memory_gb, gt=0)
    """Largest run (in GB) held entirely in RAM."""
    spill_to_disk: bool = True
    """Above ``max_memory_gb``: spill to ``scratch_dir`` (True) or refuse the run."""
    scratch_dir: Path | None = None
    """Parent folder for spilled data. None means the system temp folder."""
    camera_buffer_gb: float = Field(default_factory=_default_camera_buffer_gb, gt=0)
    """Size of MMCore's circular buffer, which holds frames until they are read."""


class SettingsV1(BaseMMSettings):
    """Global settings for the PyMMCore GUI."""

    model_config = SettingsConfigDict(
        # Prefix for all environment variables. e.g. PMM_<key>=<value>
        env_prefix="PMM_",
    )

    version: Literal["1.0"] = "1.0"
    window: WindowSettingsV1 = Field(default_factory=WindowSettingsV1)
    modern_window: ModernWindowSettingsV1 = Field(
        default_factory=ModernWindowSettingsV1
    )
    scratch: ScratchSettingsV1 = Field(default_factory=ScratchSettingsV1)
    stitching: StitchSettingsV1 = Field(default_factory=StitchSettingsV1)
    """Stitching settings a new sequence starts from (the last ones accepted)."""

    send_error_reports: bool | None = None
    """Whether to send error reports to the developers, None means undecided."""

    last_config: Path | None = None
    """Path to the last used config file."""
    auto_load_last_config: bool | None = None
    """Load the last used config on startup. None means undecided.

    Retained for custom windows without a startup hook and settings-file
    compatibility. The application asks in its startup dialog instead.
    """
    fallback_to_demo_config: bool = False
    """Load demo config if no config is found."""

    recent_configs: list[Path] = Field(default_factory=list)
    """Config files the user has loaded, most-recent-first.

    Offered by the modern GUI's startup dialog. Entries whose file has since
    disappeared are dropped by :meth:`existing_recent_configs` rather than
    shown and then failing to load.
    """

    MAX_RECENT_CONFIGS: ClassVar[int] = 10

    channel_luts: dict[str, dict[str, str]] = Field(default_factory=dict)
    """Last colormap selected for each microscope channel group and preset.

    The nested shape is JSON-friendly and avoids conflating identically named
    presets from different channel groups.  Values are canonical ``cmap``
    colormap names; ndv's numeric LUT indices are deliberately not persisted.
    """

    white_balance: dict[str, dict[str, str]] = Field(default_factory=dict)
    """Red/blue gain property names for white balance, keyed by camera label."""

    def white_balance_properties(self, camera: str) -> dict[str, str] | None:
        """Return the white-balance properties chosen for `camera`, if any."""
        return self.white_balance.get(camera)

    def remember_white_balance_properties(
        self, camera: str, properties: dict[str, str]
    ) -> None:
        """Persist the white-balance properties chosen for `camera`."""
        if not camera or self.white_balance.get(camera) == properties:
            return
        self.white_balance[camera] = dict(properties)
        self.flush()

    def channel_lut(self, group: str, preset: str) -> str | None:
        """Return the remembered colormap name for a microscope channel."""
        return self.channel_luts.get(group, {}).get(preset)

    def remember_channel_lut(self, group: str, preset: str, cmap: str) -> None:
        """Persist the most recently selected colormap for a microscope channel."""
        if not group or not preset or not cmap:
            return
        by_preset = self.channel_luts.setdefault(group, {})
        if by_preset.get(preset) == cmap:
            return
        by_preset[preset] = cmap
        self.flush()

    def remember_config(self, path: Path | str) -> None:
        """Record *path* as the most recently used config file.

        Idempotent for a path that is already first, so the common case (one
        config loaded at startup and never changed) doesn't rewrite settings.
        """
        resolved = Path(path).expanduser()
        with suppress(OSError):
            resolved = resolved.resolve()
        remaining = [p for p in self.recent_configs if p != resolved]
        if self.recent_configs and self.recent_configs[0] == resolved:
            return
        self.recent_configs = [resolved, *remaining][: self.MAX_RECENT_CONFIGS]
        self.flush()

    def existing_recent_configs(self) -> list[Path]:
        """Return the recent configs that still exist, forgetting the rest.

        A file the user has moved or deleted is not something to offer and
        then fail on, so it's dropped from the stored list too.
        """
        existing = [p for p in self.recent_configs if p.is_file()]
        if existing != self.recent_configs:
            self.recent_configs = existing
            self.flush()
        return existing

    @property
    def version_tuple(self) -> tuple[int, int, str]:
        """Return the version as a tuple of integers.

        The first two are guaranteed to be integers.  Any additional parts are joined
        with a period and returned as a string.
        """
        major, minor, *rest = self.version.split(".")
        return int(major), int(minor), ".".join(rest)

    # ----------------------- Configurations -----------------------

    @classmethod
    def instance(cls) -> "SettingsV1":
        """Return the singleton instance of the settings."""
        global _GLOBAL_SETTINGS
        if _GLOBAL_SETTINGS is None:
            _GLOBAL_SETTINGS = SettingsV1()
        return _GLOBAL_SETTINGS

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Define the sources and their order for loading the settings values.

        Values are loaded in the order of the sources. Priority is given to earlier
        sources (i.e. values explicitly passed to the constructor take priority,
        then environment variables, then dotenv files, then the user settings from
        SETTINGS_FILE, then file secrets).
        """
        if TESTING:
            # we're running in tests...
            # don't load the user settings, and change env-prefix
            # I started by using a fixture in conftest.py, to patch this method
            # but it's difficult to ensure that it always gets patched in time
            # this is more guaranteed to work
            cast("EnvSettingsSource", env_settings).env_prefix = "PMM_TEST_"
            return (init_settings, env_settings)

        return (
            init_settings,
            env_settings,
            dotenv_settings,
            MMGuiUserPrefsSource(settings_cls),
            file_secret_settings,
        )

    def flush(self, timeout: float | None = None) -> None:
        """Write the settings to disk.

        If `timeout` is not None, block until the write is complete, or until the
        timeout is reached.
        """
        if TESTING or os.getenv("PYMM_NO_SETTINGS"):  # pragma: no cover
            return
        # write in another thread, so we don't block the main thread
        thread = threading.Thread(target=self._write_settings)
        thread.start()
        if timeout:
            thread.join(timeout)

    def _write_settings(self) -> None:
        # Serialize the current state rather than a snapshot from flush().
        with _WRITE_LOCK:
            json_str = self.model_dump_json(indent=2, exclude_defaults=True)
            _write_atomically(SETTINGS_FILE_NAME, json_str)


def _write_atomically(path: Path, text: str) -> None:
    """Replace the contents of `path` with `text` in one step.

    Readers see complete old or new contents. Failed writes leave the old file
    intact; temporary Windows file locks are retried before giving up.
    """
    path = path.resolve()  # a symlinked settings file should stay a symlink
    # In the same folder: a rename is only atomic within one filesystem.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", errors="ignore") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        # mkstemp's owner-only permissions shouldn't replace the file's own
        with suppress(OSError):
            shutil.copymode(path, tmp)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                # Windows readers and antivirus can briefly block replacement.
                if sys.platform != "win32" or attempt == 4:
                    raise
                time.sleep(0.05 * 2**attempt)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


Settings = SettingsV1


def reset_to_defaults() -> None:
    """Erase user settings and reset to defaults."""
    global _GLOBAL_SETTINGS
    if TESTING or os.getenv("PYMM_NO_SETTINGS"):  # pragma: no cover
        return
    SETTINGS_FILE_NAME.unlink(missing_ok=True)
    _GLOBAL_SETTINGS = SettingsV1()
