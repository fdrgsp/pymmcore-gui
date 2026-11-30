# ome-writers: upstream PRs

`fdrgsp/ome-writers@cite` against `pymmcore-plus/ome-writers@main`, merge base
`c8ef044` (2026-11-14); `main` at `3f4e143` on 2026-11-30. See
[README.md](README.md) for the conventions and the cross-repository chains.

The fork adds:

- **Speed with many positions**: one shared OME model, lazy TIFF writers in a
  bounded pool, concurrent Zarr creation (OW-1 to OW-3).
- **Unique OME-TIFF file names** for grids and plates (OW-4).
- **A `self-contained` multi-file mode**: every TIFF stands on its own (OW-5).
- **Scratch format**: where spill files go, and deleting them as soon as the
  data is released (OW-6).
- **useq conversion**: position and grid axes may be apart when only one of
  them varies (OW-7).
- Small test and build changes (OW-8 to OW-10).

pymmcore-gui uses the speedups for HCS plates with hundreds of positions, OW-5
(export and save options) and OW-6 (`spill_dir`, in
`widgets/_mda_widget.py`).

## Summary

<!-- markdownlint-disable MD013 -->
| ID | Type | Title | Size | Needs | Pairs with |
| --- | --- | --- | --- | --- | --- |
| OW-1 | perf | One OME model shared by redundant-mode files | M | – | – |
| OW-2a | perf | Create TIFF writers lazily, off the acquisition thread | M | OW-1 | – |
| OW-2b | perf | Bounded writer pool and `max_writer_threads` | M | OW-2a | – |
| OW-3 | perf | Create OME-Zarr groups and arrays concurrently | M | yaozarrs first | – |
| OW-4 | fix | Unique OME-TIFF names for grids and plates | M | – | – |
| OW-5 | feat | `multi_file_metadata="self-contained"` | M | OW-1, OW-2b | – |
| OW-6a | feat | `ScratchFormat.spill_dir`, delete spill files once released | S | – | – |
| OW-6b | perf | Reopen only the requested scratch position | S | OW-6a | – |
| OW-7 | fix | Position and grid axes need not be adjacent when one doesn't vary | M | – (last test: USEQ-10) | – |
| OW-8 | test | Strict xfail for tifffile's cross-file read bug | S | – | – |
| OW-9 | build | `fallback-version` for tagless git installs | S | – | – |
| OW-10 | test | Read local Zarr arrays without Windows file URLs | S | – | – |
<!-- markdownlint-enable MD013 -->

**Order**: the TIFF speedups first (OW-1, OW-2a, OW-2b), then OW-5. OW-1 is
the change plate users notice: a 96-well plate waits ~38 s for
`create_stream`. OW-3 waits on yaozarrs. The rest can go in parallel.

There are no open upstream PRs. Upstream `main` has two commits that `cite`
lacks: the dtype fix of #151 (`8cd76e5` copied its code rather than merging
it) and the writer-thread errors of #150. Merging `upstream/main` into `cite`
conflicts in nine hunks: eight in the writer thread of `_tifffile.py` (the
OW-2 pool), one in `_ome_xml.py`. Merge it before porting OW-2.

## Already fixed upstream

These were fork fixes; upstream merged its own versions. Drop them from the
plan.

<!-- markdownlint-disable MD013 -->
| Fork change | Upstream PR | Notes |
| --- | --- | --- |
| Per-frame metadata goes to the file holding the position's Image (`5d882cd`) | #145 | #145 writes Planes and annotations into every full OME model |
| Frame counts recorded in that file too (`0f2a3d6`) | #145, superseding #139 | Same bug, plus early stops and stalled writers |
| `BinaryOnly` metadata file is a relative name (`ac0000f`) | #143 | Identical: no diff left |
| Redundant-mode XML serialized once | #141, #145 | What remains is OW-1 |
<!-- markdownlint-enable MD013 -->

Fork cleanup: when `cite` merged #145, it kept its own routing
(`_plane_targets`, `_build_plane_targets`) instead of upstream's
(`_global_target_pos_idxs`, `_models_in_sync`). Port OW-1 and OW-5 onto
upstream's code, then switch `cite` to it to shrink the fork diff.

---

## OW-1: one OME model shared by redundant-mode files

*perf · M · `6a21ef1`, and the TIFF part of `4f747c7` · first ome-writers PR*

In `redundant` mode, the default, every file carries the full N-image
OME-XML, differing only in its root UUID. Upstream #141 and #145 already
serialize it once and swap the UUID, but `prepare_metadata` still gives each
file a deep copy of the model, so `create_stream` takes O(N²) time and memory.
Share one `SharedOMEModel`; each mirror keeps only its root UUID.

The fork commit sits on the fork's own routing, the self-contained mode and
the writer pool (`_plane_targets`, `image_index`, `write_state`). Port the
final `SharedOMEModel` onto `main` without them. Add a plate-sized case to
`tests/test_bench.py` (its largest has 16 positions), so CodSpeed tracks it.

Measured 2026-11-30 with the script below, `main` at `3f4e143`. Profiling
`main` puts 100 of 104 s in `model_copy`. The "this PR" column comes from a
prototype that only drops that copy: re-run the script on the PR branch
before opening it.

### PR description

<!-- markdownlint-disable MD013 -->
````markdown
perf: share one OME model across redundant-mode TIFF files

## Problem

With `multi_file_metadata="redundant"` (the default), `prepare_metadata` gives
each of the N files a deep copy of the full N-image OME model. That costs
O(N²) time and memory, all of it inside `create_stream`, before the first
frame. A 96-well plate with 5 fields per well, as the pymmcore-widgets HCS
wizard builds it, has 480 positions: `create_stream` blocks for ~38 s, almost
all of it in `model_copy(deep=True)`.

Since #145, `finalize` serializes one model and swaps the root UUID for the
other files, so the N copies only exist to be kept identical.

## Change

Redundant-mode mirrors share one `SharedOMEModel` and each owns only its root
UUID. `get_metadata()` still returns independent copies, and
`update_metadata()` gives a file its own model again.

## Reproduce

Save as `bench_plate.py` and run `uv run python bench_plate.py` on `main` and
on this branch.

```python
"""Time OME-TIFF writing of a 96-well plate with 5 fields of view per well."""

import shutil
import sys
import tempfile
import time

import numpy as np
import useq

from ome_writers import AcquisitionSettings, create_stream, useq_to_acquisition_settings

SIZE = 512  # image width and height, pixels
PIXEL_SIZE_UM = 1.0

# What the pymmcore-widgets HCS wizard builds for "96-well plate, all wells,
# 5 random FOVs per well".
seq = useq.MDASequence(
    stage_positions=useq.WellPlatePlan(
        plate="96-well",
        a1_center_xy=(0, 0),
        selected_wells=(slice(None), slice(None)),
        well_points_plan=useq.RandomPoints(
            num_points=5,
            max_width=6000,
            max_height=6000,
            shape="ellipse",
            fov_width=SIZE * PIXEL_SIZE_UM,
            fov_height=SIZE * PIXEL_SIZE_UM,
            random_seed=0,
        ),
    ),
    channels=["DAPI", "FITC"],
)


def run(mode: str) -> tuple[float, float, float]:
    out = tempfile.mkdtemp()
    settings = AcquisitionSettings(
        root_path=f"{out}/plate.ome.tiff",
        dtype="uint16",
        format={"name": "ome-tiff", "multi_file_metadata": mode},
        **useq_to_acquisition_settings(
            seq, image_width=SIZE, image_height=SIZE, pixel_size_um=PIXEL_SIZE_UM
        ),
    )
    frame = np.zeros((SIZE, SIZE), dtype="uint16")
    n_frames = len(list(seq))
    try:
        t0 = time.perf_counter()
        stream = create_stream(settings)
        t1 = time.perf_counter()
        for _ in range(n_frames):
            stream.append(frame)
        t2 = time.perf_counter()
        stream.close()
        t3 = time.perf_counter()
    finally:
        shutil.rmtree(out)
    return t1 - t0, t2 - t1, t3 - t2


if __name__ == "__main__":
    n_pos = len(list(seq.stage_positions))
    print(f"{n_pos} positions, {len(list(seq))} frames of {SIZE}x{SIZE} uint16")
    modes = sys.argv[1:] or ["redundant", "master-tiff", "companion-file"]
    print(f"{'mode':<16}{'create':>9}{'append':>9}{'close':>9}{'total':>9}")
    for mode in modes:
        setup, write, close = run(mode)
        total = setup + write + close
        print(f"{mode:<16}{setup:>8.2f}s{write:>8.2f}s{close:>8.2f}s{total:>8.2f}s")
```

## Results

480 positions, 960 frames of 512×512 uint16; Apple M2 Pro, local SSD,
Python 3.12, tifffile 2026.10.15. `append` only queues frames (~0 s);
`close` waits for the writer threads and varies by a second or two between
runs; `create_stream` does not.

| `multi_file_metadata` | `create_stream`, main | `close`, main | total, main | total, this PR |
| --- | --- | --- | --- | --- |
| `redundant` (default) | 37.6 s | 1.2 s | 38.8 s | 2.1 s |
| `master-tiff` | 0.46 s | 0.9 s | 1.4 s | unchanged |
| `companion-file` | 0.34 s | 0.7 s | 1.1 s | unchanged |
````
<!-- markdownlint-enable MD013 -->

## OW-2a: create TIFF writers lazily, off the acquisition thread

*perf · M · `cf3fd84`, `04221f2` · after OW-1*

Open a position's TIFF file when its first frame arrives, not at setup for every
position, and never on the thread calling `append`. This also settles a
follow-up #145 left open: positions that never get a frame no longer leave a
0-IFD TIFF.

Upstream #150 (`3f4e143`) changed the same writer thread so that its errors
reach `append`, `skip` and `close`. Port onto it, keeping that behavior for
lazily opened files.

## OW-2b: bounded writer pool and `max_writer_threads`

*perf · M · `74f7168`, `68616ca`, `6f81a77` · needs OW-2a*

A fixed pool of writer threads replaces one thread per position. Each position
is pinned to one thread, so its frames stay in order.
`OmeTiffFormat.max_writer_threads` (default 4, `ge=1`) sets the pool size: more
threads help on network storage. The `6f81a77` test fix finds a stalled writer
by thread, since threads are now shared.

Use the OW-1 script for its numbers. With all the fork's changes, `close`
takes 0.2 to 0.4 s, against 0.4 to 3.6 s on `main` (local SSD, noisy).
Measure the PR branch itself, and on a network drive too, where the pool
matters most.

## OW-3: create OME-Zarr groups and arrays concurrently

*perf · M · `0518fdd`*

Hundreds of positions meant about 1500 file operations one after another, slow
on network and Windows drives. `_yaozarrs_concurrent.py` creates each level of
the hierarchy concurrently (`thread_map` in `_util.py`) and reads the
`zarr.json` files back concurrently. The output is byte-identical.

It uses private yaozarrs helpers, so **propose it to yaozarrs first**
(`PlateBuilder` and `Bf2RawBuilder` creating levels concurrently). Here, only
the read-back and the writer lookup remain.

## OW-4: unique OME-TIFF names for grids and plates

*fix · M · `509d812`, `bd2edfa`, `c25556c`*

Files are named by the flat position index (`p000`, `p001`, ...), which mixes
up stage positions and grid tiles, depends on the axis order, and says nothing
of the well. The new rules:

- A file is named after the position's stage identity (its well for a plate,
  else its name), plus `_r{row}_c{col}` when that identity has several tiles,
  e.g. `t_004_A1_p000_r000_c000.ome.tiff`.
- Positions without grid coordinates (`RandomPoints`) are separate positions,
  not tiles.
- A tie-break makes sure two positions never share a path.

This changes file names that users see: put a before/after table in the
description. `test_integration.py` calls the same
`_position_filename_suffixes()` helper, so the tests can't drift from the code.
Upstream #136 (ieivanov, merged) now names plate positions `fov0`, `fov1`,
...: check the new file names against it.

## OW-5: `multi_file_metadata="self-contained"`

*feat · M (~220 lines) · `82d6471` · after the speedups OW-1 and OW-2b*

Writes N independent single-position OME-TIFFs into one folder. Each file
describes only its own position and names no other file, so it can be opened,
moved or deleted on its own. In the other three modes, one file's removal
breaks the rest. The trade-off: readers see N images rather than one N-series
dataset, and a plate layout shrinks to the single well and field each file
holds. Adds a note to `ome-tiff-spec.md` explaining why this is not a fourth
spec mode.

The fork routes Planes and frame counts with its own `_plane_targets`. Port it
onto #145's routing instead: each self-contained file holds its position's
`Image` at index 0 (`image_index`), not at the position index.

## OW-6a: `ScratchFormat.spill_dir`, delete spill files once released

*feat · S · `b817b77`*

- `ScratchFormat.spill_dir`: the parent folder for spill files (default: the
  system temp folder). It is created if missing.
- The spill folder is deleted when the backend is garbage collected
  (`weakref.finalize`), not at process exit. Repeated large in-memory runs used
  to fill the disk (Errno 28).
- After finalize, reads return read-only copies and `get_arrays()` always
  returns proxies, so no caller keeps a file mapped, which blocks deleting it
  on Windows.

## OW-6b: reopen only the requested scratch position

*perf · S · the scratch part of `4f747c7` · needs OW-6a*

After finalize, reading one position memmapped every position's file and
parsed the manifest. Reopen only the one requested, with the dtype kept in the
settings dump.

## OW-7: position and grid axes need not be adjacent when one doesn't vary

*fix · M · `748549b` · last test case needs USEQ-10*

`useq_to_acquisition_settings` flattens `p` and `g` into one position
dimension and rejected an `axis_order` in which they aren't adjacent. That is
only needed when both vary. With a single stage position, a single-tile grid or
no grid, the dimension takes the slot of the axis that varies
(`_position_dim_slot`), e.g. `"ptgc"` with one position. Add
`test_dims_match_event_arrival_order`, which checks every case against the real
event order.

The `single_position_subgrid_not_adjacent` case (a per-position grid in
`"ptgc"`) only holds once useq iterates sub-sequence axes in the root order:
leave it out until USEQ-10 lands.

## OW-8: strict xfail for tifffile's cross-file read bug

*test · S · `69d110c`*

`TiffPageSeries.dataoffset` checks that a series' pages are contiguous but not
that they are in one file, so reading a grouped multi-file OME-TIFF returns
another position's pixels (uncompressed only). Our XML is valid. A strict xfail
flags the day tifffile fixes it. Report the bug to tifffile at the same time.

## OW-9: `fallback-version` for tagless git installs

*build · S · `3431905`*

`[tool.hatch.version] fallback-version`, so `pip install git+...` of a fork or
a shallow clone without tags still builds.

## OW-10: read local Zarr arrays without Windows file URLs

*test · S · `1d11b74`*

With older yaozarrs, `to_zarr_python()` hands zarr-python a `file://` URL,
which Windows turns into a literal `/C:/...` path. The integration test opens
the known local path with `zarr.open_array` instead.
