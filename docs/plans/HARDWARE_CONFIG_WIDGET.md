# `HardwareConfigWidget`: move the Hardware tab's editor to pymmcore-widgets

Status: steps 1 to 3 are done, and step 4 for `cite-stitching`.

The Hardware tab is a good hardware configuration editor, but only pymmcore-gui
can use it. Extract it into pymmcore-widgets as a plain `QWidget`,
`HardwareConfigWidget`, and turn the tab into a thin wrapper around it.

## Read first

1. **Follow pymmcore-widgets' own instructions**, `CLAUDE.md` and `AGENTS.md`,
   for all work there: `uv` for everything, `uv run prek -a` and `uv run pytest`
   passing, Qt imported from `qtpy`, no `setStyleSheet`, and the review and
   report at the end of the edits. Read the `cite` versions, which add the review
   to upstream's: `git show origin/cite:CLAUDE.md origin/cite:AGENTS.md`.
2. In pymmcore-gui, follow its `CLAUDE.md` (branches, fork bumps, review).
3. Other sessions may be using the pymmcore-widgets checkouts
   (`git worktree list`): work in a new worktree, don't stash or switch branches
   in theirs.
4. Commit as you go, but push, and open PRs, only when asked.

## Branches

```mermaid
flowchart LR
    M[upstream main] --> F[widgets: hardware-config-widget]
    F --> C[widgets cite]
    F -. PR, when asked .-> M
    C --> G[gui cite]
    G --> S[gui cite-stitching]
    G --> U[gui cite-unicore: subclass with Python devices]
    U --> US[gui cite-unicore-stitching]
    S --> US
```

The widget is written on a **new branch, `hardware-config-widget`**, that merges
into `cite` now and is the upstream PR later. So it must not contain, or need,
anything that is only on `cite`:

- Create it from `git merge-base origin/cite upstream/main`. From
  `upstream/main` itself, merging it into `cite` would also bring in upstream
  commits that `cite` hasn't merged yet. Never merge `cite` into it.
- It needs two things from `cite`: `_busy.py` (WDG-7 of the
  [upstream plan](upstream/PYMMCORE_WIDGETS.md)), and `combo_box_height` with
  `use_combo_row_height` from `_util.py` (part of WDG-5). Make them its first
  commit, copied verbatim.
- Upstream supports Python 3.10 and the released pymmcore-plus: no `StrEnum`, and
  no model attribute that only the pymmcore-plus fork has (e.g. `is_py_device`).
  Tests that need PLUS-1 to PLUS-4 (focus direction, saved roles, COM ports, hub
  links) get `xfail(strict=False)` naming the PR; they pass on `cite`.
- Checked with `git merge-tree`: such a branch merges cleanly into upstream
  `main`, and into `cite` with one conflict, in `_util.py`. Keep `cite`'s whole
  file there.

## Scope

In scope: the new widget with its tests, example and docs entry in
pymmcore-widgets, and its use in all the pymmcore-gui branches, with Python
devices added by a subclass on the UniMMCore ones.

Out of scope:

- **Any other existing widget.** The change to pymmcore-widgets is additive: a
  new subpackage, its export, and the docs list. Don't modify, replace,
  deprecate, import from or refer to the other hardware and configuration
  widgets, in code, docs, commit messages or PR text. The shared helpers
  `_util.py`, `_busy.py` and `_icons.py` are there to be used.
- **UniMMCore in pymmcore-widgets.** No Python device folder, load report or
  `#py` handling in the widget: pymmcore-gui adds them by subclassing it (step 5).
- **The pixel calibration widgets.** They will get their own plan.
- **New features or a new look.** The tab must look and behave as it does now.
- **Opening upstream PRs.** Only when asked (see [Upstream](#upstream)).

## What exists now

All in pymmcore-gui, `src/pymmcore_gui/widgets/_hardware/`:

<!-- markdownlint-disable MD013 -->
| File | Lines | Holds |
| --- | --- | --- |
| `_page.py` | 874 | `HardwareSetupPage(TabPage)`: the model, the core, and all the logic |
| `_panes.py` | 428 | `AvailableDevicesPane`, `InstalledDevicesPane`, `CoreRolesPane` |
| `_setup_pane.py` | 439 | `DeviceSetupPane`: pre-init properties, port, labels, focus direction, delay |
| `_peripherals.py` | 168 | `PeripheralsDialog`: which of a hub's devices to add |
<!-- markdownlint-enable MD013 -->

What ties it to the app:

<!-- markdownlint-disable MD013 -->
| In the app | In the widget |
| --- | --- |
| `pymmcore_gui._qt` | `qtpy` (and `Signal` from `qtpy.QtCore`) |
| `theme().sp_*` spacing | The style's own layout spacing |
| `qcolor(theme().text_secondary)`, `set_source_icon` | Icon colored from the palette, rebuilt on `PaletteChange` and `StyleChange`, as in `useq_widgets/_grid.py` |
| `theme().scaled(n)` sizes | Sizes from the style or font metrics |
| `setProperty("variant", ...)` | Keep: it is inert without the app's style, and `_collapsible_mda.py` already sets it |
| `TabPage` (`toolbar`, `left`, `content`) | One horizontal splitter and the widget's own button row |
| `_status()` looks for the window's status bar | A `statusMessage` signal |
| `_light_sources` comments kept when saving | Stays in the app, through a hook |
| `config_needs_unicore`, `is_unicore` prompt; all of `cite-unicore`'s Python device code | Stays in the app, through hooks |
| `use_adapter_path`, `_set_adapter_path` (private `core._mm_path`) | Stays in the app, through a hook |
<!-- markdownlint-enable MD013 -->

**It edits the running core.** Adding, removing or renaming a device, and
changing a property or role, acts on the core right away; only saving the file
is deferred, and there is no Cancel that restores the previous system. The
docstring of `_page.py` says otherwise and is wrong. State the real behavior in
the new widget's docstring.

## Design

### Package

`src/pymmcore_widgets/hardware_config/`, with `__init__.py`,
`_hardware_config_widget.py`, `_panes.py`, `_setup_pane.py` and
`_peripherals.py`. Export `HardwareConfigWidget` from `pymmcore_widgets`; the
panes and the dialog stay private.

### Public API

Names follow pymmcore-widgets (camelCase Qt-style methods, `parent` first,
keyword-only `mmcore`):

```python
class HardwareConfigWidget(QWidget):
    dirtyChanged = Signal(bool)
    statusMessage = Signal(str)  # transient, e.g. for a status bar

    def __init__(
        self, parent: QWidget | None = None, *, mmcore: CMMCorePlus | None = None
    ) -> None: ...

    @property
    def model(self) -> Microscope: ...

    def isDirty(self) -> bool: ...
    def reloadModel(self) -> None: ...  # from the core
    def newConfig(self) -> None: ...  # confirms, then resetConfig()
    def loadConfig(self) -> None: ...  # asks for a file, then loadFile()
    def loadFile(self, path: str) -> bool: ...  # False if refused; raises
    def promptSavePath(self) -> str: ...  # "" if dismissed
    def saveConfig(self) -> bool: ...  # promptSavePath(), then saveTo()
    def saveTo(self, path: str) -> bool: ...  # asks nothing about where
    def resetConfig(
        self, message: str = ..., *, before_scan: Callable[[], None] | None = None
    ) -> None: ...  # no questions asked
    def setButtonsVisible(self, visible: bool) -> None: ...  # New, Load…, Save…
```

- `promptSavePath` and `saveTo` stay separate: the app asks for the path, then
  commits its other editors to the core, then writes (`_write_config` in
  `_main_window.py`).
- `resetConfig` is today's `_start_over`. `before_scan` runs after everything is
  unloaded and before the available devices are listed, which is where the app
  changes the adapter search path.
- `loadFile` raises if loading fails; `loadConfig` shows the error.
- Slots connected to `QPushButton.clicked` take no parameters, or they receive
  its `checked` bool.

### Hooks for an app

Protected methods, documented for subclasses. The base class has no app concept
and no callback parameters. The last column is what `cite-unicore`'s page does
today; it isn't part of the widget, but the hooks must be enough for it.

<!-- markdownlint-disable MD013 -->
| Method | Base class | pymmcore-gui `cite` | pymmcore-gui `cite-unicore` |
| --- | --- | --- | --- |
| `_confirm_load(path) -> bool` | True | The `#py` question (`_confirm_python_devices_dropped`) | `_may_load`, `busy_reason`, `confirm_other_edits` |
| `_load_into_core(path) -> None` | `core.loadSystemConfiguration(path)` | – | Stops live, switches the device folder, loads past broken devices |
| `_confirm_save(path) -> str \| None` | `path` (None cancels) | – | `_confirm_overwrite`, which may return another path |
| `_write_config(path) -> None` | `self._model.save(path)` | Asks about the channel settings *before* `super()`, which drops them, and writes them back after | Also writes the device folder line, and clears the recorded losses |
| `_list_available() -> list[AvailableDevice]` | The model's | – | Adds the folder's Python devices |
| `_initialize_device(dev, *, reload=False)` | `dev.initialize(...)` with pre-init values | – | Checks the error of a Python device, unloads it if it failed |
| `_create_available_pane()` | `AvailableDevicesPane` | – | A pane whose `_row_values(dev)` marks Python devices with "(Py)" |
| `_available_layout` (attribute) | Layout holding the available pane | – | `PyDevicesRow` below the pane |
<!-- markdownlint-enable MD013 -->

Every place that loads, initializes or lists devices goes through these. `saveTo`
calls `_write_config` inside its `try`, so an override that raises gives the same
warning as a failed save and leaves the widget dirty.

### Keep while porting

Each of these fixed a bug or a complaint, and most have a test:

- A pending device (loaded, not initialized) is unloaded when the user picks
  another device, starts over, loads a file, or when the model is reloaded.
- The serial port is configured and initialized before the device that uses it.
- `dev.initialize(reload=True, apply_pre_init=True)`: a failed attempt can leave
  the device half-initialized.
- Loading goes through `core.loadSystemConfiguration`, then the model is built
  from the core: `Microscope`'s own parser doesn't apply System/Startup and
  roles.
- `_loading` guards against `systemConfigurationLoaded` rebuilding a model that
  is being built; the event is emitted once at the end of a reset.
- Starting over also deletes config groups and pixel size configs, and turns
  auto shutter on.
- The dirty flag is tracked by hand: `Microscope.is_dirty()` is True right after
  `mark_clean()`.
- `create_from_core` doesn't set `config_file`.
- Saving reads the config groups, pixel sizes and Core device from the core.
- `_sync_roles`: MMCore assigns default roles only when it loads a whole
  configuration.
- Hub children: `library_hub` is never set for devices from
  `getAvailableDevices`, so the pane falls back to the library.
- `if (vh := table.verticalHeader()) is not None`: an empty `QHeaderView` is
  falsy.
- `_PaneTitle` and the type combo's `Ignored` vertical policy keep the three
  tables aligned at every zoom.

### Clean up while porting

- `PeripheralsDialog._populate` and `_suggest_label` both invent a unique
  label: one helper.
- `_blocked` and the `blockSignals` pairs: `superqt.utils.signals_blocked`.
- Four copies of "list available devices, set available, set installed": one
  `_refresh_devices()`.
- Three calls of `dev.initialize(...)`: `_initialize_device`.
- All assignments of `_dirty`: one `_set_dirty()` that emits `dirtyChanged` only
  on a change.
- The page never disconnects from the core and suppresses `RuntimeError`
  instead: use `self.destroyed.connect(self._disconnect)`, as the other widgets
  do.
- No `@Slot` on a method a subclass may override (PySide6 runs it on freed
  widgets).
- Don't port comments that only describe the app.

## Steps

### 1. pymmcore-gui `cite`: isolate the tests

Move the Hardware tab tests out of `tests/test_gui.py` into a new
`tests/test_hardware.py`, unchanged, with their helpers
(`_select_available_adapter`, `_begin_add_dcam`, `_focus_direction_combo`,
`_role_combo`, `_hardware_page_over`). `_load_cfg_with_light_sources` is also
used by other tests in `test_gui.py`: share it through a `tests/_*.py` helper
module. Move:

- every test from `test_hardware_toolbar_buttons_use_primary_style` through
  `test_saving_to_a_new_file_never_asks_about_light_sources`;
- of `test_setup_peripherals_and_presets_rows_are_as_tall_as_a_combo_box`, only
  the Hardware part: the `AcquisitionPresetSelector` part stays in
  `test_gui.py`.

Merge this into the other branches on its own. Step 3 then changes only files
that `cite-unicore` can keep whole.

### 2. pymmcore-widgets: the widget, on `hardware-config-widget`

After the commit with the helpers (see [Branches](#branches)), four commits, each
with its tests in `tests/test_hardware_config_widget.py`:

1. Panes, selection, add and remove, pre-init properties, roles filled on add
   and remove.
2. Hubs and serial ports: `PeripheralsDialog`, the port chooser and the port's
   own settings.
3. Rename, state labels, focus direction, delays and the Default Devices pane.
4. New, Load, Save, dirty state, hooks, and the button row.

Tests: port the ones from `test_hardware.py` that don't need the app, using the
`global_mmcore` fixture. Add tests for `dirtyChanged`, `statusMessage`, every
hook (including a `_write_config` that raises), `before_scan` ordering,
`setButtonsVisible`, icons after a palette change, and a deleted widget not
reacting to core events.

Also:

- `examples/hardware_config_widget.py` (the docs build requires that file name);
- `HardwareConfigWidget` in `configuration_widgets` in `docs/widget_list.json`.
  The first line of the class docstring becomes its description there.

Then merge the branch into pymmcore-widgets `cite` and run the tests there. On
`cite`, every xfail test must pass (XPASS).

### 3. pymmcore-gui `cite`: the page

`HardwareSetupPage` keeps its name, its module and the methods
`_main_window.py` calls (`prompt_save_path`, `save_to`, `save_config`,
`load_config`, `new_config`, `is_dirty`, `use_adapter_path`, `model`), so that
`_main_window.py` doesn't change. It holds:

- a private `HardwareConfigWidget` subclass with the two overrides of `cite`;
- the themed toolbar with New, Load… and Save… (`setButtonsVisible(False)`);
- `use_adapter_path`, through `resetConfig(before_scan=...)`;
- `statusMessage` connected to the window's status bar.

Delete `_panes.py`, `_setup_pane.py`, `_peripherals.py` and their now unused
imports. `TabPage.left` is hidden, since the available devices are now in the
widget's own splitter.

In `test_hardware.py`, delete the tests that moved. Keep the ones about the app:
the toolbar style, the zoom alignment, the light source questions, and a check
that the page forwards the calls above. `tests/test_unicore.py` must pass
without changes to what it asserts.

Compare screenshots of the tab before and after, in both themes, at zoom 0.8,
1.0 and 1.5, with each state of the setup pane. Run natively, not offscreen.

To use the local widget, install it editable (see `CLAUDE.md`). Once widgets
`cite` is pushed, run `uv lock --upgrade-package pymmcore-widgets` and commit
`uv.lock` together with the page.

### 4. Merge into `cite-stitching` and `cite-unicore`

- **`cite-stitching`**: no difference in these files. Plain merge.
- **`cite-unicore`**: a plain merge would **silently delete** `_setup_pane.py`
  and `_peripherals.py`, identical on both branches, and break its page. Keep its
  page in the merge:

  ```sh
  git merge --no-commit cite
  git checkout cite-unicore -- \
      src/pymmcore_gui/widgets/_hardware tests/test_hardware.py
  git status   # nothing from _hardware/ is deleted
  uv run pytest tests/test_hardware.py tests/test_unicore.py
  git commit
  ```

### 5. `cite-unicore`: the page, with Python devices

In its own commit, after that merge: rebuild the branch's page on the same
`HardwareConfigWidget`, extending `cite`'s subclass with the overrides in the
last column of [the hooks](#hooks-for-an-app). `_py_devices.py`, `_unicore.py`
and the load report, summary, "Locate folder…" and losses code stay in
pymmcore-gui. `_main_window.py` doesn't change: keep `load_configuration`,
`busy_reason`, `confirm_other_edits` and the `py_folder` parameter.

Then delete `_panes.py`, `_setup_pane.py` and `_peripherals.py`, and bring
`test_hardware.py` to the version on `cite`. `test_unicore.py` must pass, with
changes only to the private names it uses.

If a hook is missing or wrong, fix it on `hardware-config-widget`, merge that
into widgets `cite`, and bump. Don't reach into the widget's private state.

### 6. `cite-unicore-stitching`

Only after step 5. Merge `cite-unicore` first, then `cite-stitching`: the other
way round deletes files its page still needs.

## Upstream

When asked to open the PR: check that `hardware-config-widget` still merges
cleanly into `upstream/main`. If WDG-5 or WDG-7 is there by then, open the PR from
a rebased copy of the branch without the helpers commit (the branch itself is
already merged into `cite`, so don't rewrite it). Add its entry to
[upstream/PYMMCORE_WIDGETS.md](upstream/PYMMCORE_WIDGETS.md). If one PR is too
large to review, its four feature commits are the split. The focus direction,
roles, COM port and hub behavior is only right with PLUS-1 to PLUS-4 released.

## Done when

- `HardwareConfigWidget` works on its own: the example starts from an empty
  core, and adds a hub, its peripherals and a state device, then saves a file
  that reloads the same system.
- `hardware-config-widget`: `uv run prek -a && uv run pytest` pass against the
  released dependencies, on PyQt6 and PySide6, and it merges cleanly into
  `upstream/main`. It is merged into pymmcore-widgets `cite`, where they
  pass, the xfail tests included.
- All four pymmcore-gui branches use the widget, the tab looks and behaves the
  same on each, `_hardware/` holds only app code, and the tests pass.
- The review both `CLAUDE.md` files ask for is done and reported.
