"""Exercise the exact comparison produced by the README example."""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_galaxy_example_repeats_seed_and_changes_with_another(tmp_path):
    # Arrange
    example = REPO / "examples" / "galaxy.py"
    output = tmp_path / "galaxies"
    env = {**os.environ, "SCITEX_DIR": str(tmp_path / "scitex")}
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(REPO / "src"), env.get("PYTHONPATH")) if path
    )

    # Optional machine learning frameworks are absent in the default install.
    run_example = """
import runpy
import sys

for framework in ("jax", "tensorflow", "torch"):
    sys.modules[framework] = None
runpy.run_path(sys.argv.pop(1), run_name="__main__")
"""

    # Act
    subprocess.run(
        [sys.executable, "-c", run_example, str(example), str(output)],
        env=env,
        check=True,
    )
    first, repeat, changed = (
        (output / f"galaxy-{index}.svg").read_bytes() for index in (1, 2, 3)
    )

    # Assert
    assert (first == repeat, first == changed) == (True, False)
