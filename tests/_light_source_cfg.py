"""A configuration with light source declarations, for the tests about them."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pymmcore_plus import CMMCorePlus


def load_cfg_with_light_sources(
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
