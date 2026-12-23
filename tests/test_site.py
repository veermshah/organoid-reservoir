"""The browser demo must behave like the Python model it was exported from."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the browser engine")
def test_browser_engine_matches_python():
    out = subprocess.run(
        ["node", str(ROOT / "tests" / "site_parity.mjs"), "1"],
        capture_output=True,
        text=True,
        check=True,
    )
    got = json.loads(out.stdout)
    python = json.loads((ROOT / "site" / "data" / "model.json").read_text())
    # Noise is drawn independently, so compare statistics rather than single spikes.
    for name, value in python["python_accuracy"].items():
        assert got[name] == pytest.approx(value, abs=0.025), name
    assert got["rate_hz"] == pytest.approx(python["driven_rate_hz"], rel=0.03)
