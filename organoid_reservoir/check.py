"""Check whether a reservoir is doing any work.

    python -m organoid_reservoir.check                      # the simulated organoid
    python -m organoid_reservoir.check my_module:build      # your own

A reservoir can score well on a benchmark because the task is easy once the input is
encoded, not because the reservoir computes anything. This runs one through the
Japanese Vowels and memory-capacity tasks next to two references: no reservoir at all
(the encoded input goes straight to the same readout) and an echo state network.

``build(encoder, seed)`` must return an object with
``transform(inputs, lengths) -> states`` where ``inputs`` has shape
``(batch, frames, n_inputs)`` and ``states`` has shape ``(batch, frames, n_units)``.
Frames past a sequence's length are padding. ``encoder.n_inputs`` is the input width,
and ``encoder.normalize(inputs)`` z-scores the inputs if that is useful.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from . import data, experiments
from .config import ExperimentConfig
from .encoding import ElectrodeEncoder, pad_sequences
from .features import pool_sequence_states
from .readout import accuracy, train_logistic_readout

FloatArray = NDArray[np.float64]


class Reservoir(Protocol):
    def transform(
        self, inputs: FloatArray, lengths: NDArray[np.int64] | None = None
    ) -> NDArray[Any]: ...


Builder = Callable[[ElectrodeEncoder, int], Reservoir]


@dataclass
class Score:
    """Per-seed vowels accuracy and memory capacity of one model."""

    name: str
    vowels: list[float]
    memory: list[float]


class _Direct:
    """No reservoir: the encoded input is the state."""

    def __init__(self, encoder: ElectrodeEncoder) -> None:
        self.encoder = encoder

    def transform(
        self, inputs: FloatArray, lengths: NDArray[np.int64] | None = None
    ) -> NDArray[np.float32]:
        return self.encoder.intensities(inputs).astype(np.float32)


def _states(model: Reservoir, X: FloatArray, lengths: NDArray[np.int64]) -> NDArray[Any]:
    S = np.asarray(model.transform(X, lengths))
    if S.ndim != 3 or S.shape[:2] != X.shape[:2]:
        raise ValueError(
            f"transform must return (batch, frames, units) = ({X.shape[0]}, {X.shape[1]}, ...), "
            f"got {S.shape}"
        )
    if not np.isfinite(S).all():
        raise ValueError("transform returned NaN or infinite states")
    return S


def check_reservoir(
    build: Builder,
    name: str = "your reservoir",
    seeds: tuple[int, ...] = (0, 1, 2),
    cfg: ExperimentConfig | None = None,
    ds: data.SequenceDataset | None = None,
) -> list[Score]:
    """Score ``build`` against no reservoir and an echo state network."""
    cfg = copy.deepcopy(cfg) if cfg is not None else ExperimentConfig()
    ds = ds or data.load_japanese_vowels(cfg.data_dir)
    Xtr, ltr = pad_sequences(ds.X_train)
    Xte, lte = pad_sequences(ds.X_test)
    vowel_enc = experiments.build_encoder(cfg, ds.n_features, np.concatenate(ds.X_train))
    builders: list[tuple[str, Builder]] = [
        (name, build),
        ("no reservoir", lambda enc, seed: _Direct(enc)),
        ("echo state network", lambda enc, seed: experiments.build_esn(cfg, enc, seed)),
    ]
    scores = []
    for label, make in builders:
        score = Score(label, [], [])
        for seed in seeds:
            model = make(vowel_enc, seed)
            clf = train_logistic_readout(
                pool_sequence_states(_states(model, Xtr, ltr), ltr), ds.y_train, seed=seed
            )
            pred = clf.predict(pool_sequence_states(_states(model, Xte, lte), lte))
            score.vowels.append(accuracy(ds.y_test, pred))

            task = experiments.make_series_task(cfg, "memory", seed)
            enc = experiments.build_encoder(
                cfg, 1, task.u[: task.split, None], cfg.timeseries.electrodes_per_input
            )
            U = task.u[None, :, None]
            states = _states(make(enc, seed), U, np.array([len(task.u)]))[0]
            curve = experiments.memory_curve(task, states, cfg.timeseries.memory_max_delay)
            score.memory.append(float(curve.sum()))
        scores.append(score)
    return scores


def verdict(scores: list[Score]) -> list[str]:
    """Plain-language reading of the scores. ``scores`` is what check_reservoir returned."""
    mine, none, esn = scores
    gap = float(np.mean(mine.vowels) - np.mean(none.vowels))
    noise = max(float(np.std(mine.vowels) + np.std(none.vowels)), 0.005)
    lines = []
    if gap > noise:
        lines.append(f"Vowels: it adds {100 * gap:.1f} points over no reservoir at all.")
    elif gap < -noise:
        lines.append(f"Vowels: the readout does {-100 * gap:.1f} points better without it.")
    else:
        lines.append("Vowels: no clear difference from having no reservoir at all.")
    mc, ref, floor = (float(np.mean(s.memory)) for s in (mine, esn, none))
    if mc - floor < 0.5:
        lines.append(f"Memory: {mc:.1f} steps. It keeps almost nothing of past inputs.")
    else:
        lines.append(f"Memory: {mc:.1f} steps, against {ref:.1f} for the echo state network.")
    return lines


def _load(spec: str) -> Builder:
    module, _, attr = spec.partition(":")
    if not attr:
        raise SystemExit("give the builder as module:function, for example my_module:build")
    sys.path.insert(0, "")
    build: Builder = getattr(importlib.import_module(module), attr)
    return build


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("builder", nargs="?", help="module:function that builds your reservoir")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = parser.parse_args(argv)
    threadpool_limits(1, user_api="blas")
    cfg = ExperimentConfig()
    if args.builder:
        name, build = args.builder, _load(args.builder)
    else:
        name = "simulated organoid"

        def build(encoder: ElectrodeEncoder, seed: int) -> Reservoir:
            return experiments.build_spiking(cfg, encoder, seed)

    scores = check_reservoir(build, name, tuple(args.seeds), cfg)
    width = max(len(s.name) for s in scores)
    print(f"{'':{width}}  vowels accuracy   memory capacity")
    for s in scores:
        print(
            f"{s.name:{width}}  {np.mean(s.vowels):.3f} ± {np.std(s.vowels):.3f}"
            f"     {np.mean(s.memory):.2f} ± {np.std(s.memory):.2f}"
        )
    print()
    print("\n".join(verdict(scores)))


if __name__ == "__main__":
    main()
