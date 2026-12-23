from pathlib import Path

import numpy as np
import pytest
from test_experiments import tiny_cfg

from organoid_reservoir import data
from organoid_reservoir.check import Score, check_reservoir, verdict

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def ds():
    return data.load_vowel_files(
        FIXTURES / "ae_tiny.train", FIXTURES / "ae_tiny.test", (3, 3), (2, 2)
    )


class DelayLine:
    """A perfect three-step memory, so its capacity is known in advance."""

    def __init__(self, encoder, seed):
        self.encoder = encoder

    def transform(self, inputs, lengths=None):
        z = self.encoder.normalize(inputs)
        out = [z]
        for k in (1, 2, 3):
            shifted = np.zeros_like(z)
            shifted[:, k:] = z[:, :-k]
            out.append(shifted)
        return np.concatenate(out, -1)


def test_known_memory_is_measured(ds):
    mine, none, esn = check_reservoir(DelayLine, "delay", (0,), tiny_cfg(), ds)
    assert mine.memory[0] == pytest.approx(3.0, abs=0.2)
    assert none.memory[0] < 0.5
    assert [s.name for s in (mine, none, esn)] == ["delay", "no reservoir", "echo state network"]


def test_wrong_shape_is_reported(ds):
    class Flat:
        def transform(self, inputs, lengths=None):
            return np.zeros((len(inputs), 4))

    with pytest.raises(ValueError, match="batch, frames, units"):
        check_reservoir(lambda enc, seed: Flat(), cfg=tiny_cfg(), ds=ds, seeds=(0,))


def test_verdict_reads_each_direction():
    none, esn = Score("n", [0.95], [0.0]), Score("e", [0.98], [10.0])
    assert "adds 3.0 points" in verdict([Score("m", [0.98], [4.0]), none, esn])[0]
    assert "better without" in verdict([Score("m", [0.90], [4.0]), none, esn])[0]
    same = verdict([Score("m", [0.95], [0.2]), none, esn])
    assert "no clear difference" in same[0] and "almost nothing" in same[1]
