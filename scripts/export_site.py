"""Export one trained reservoir for the browser demo in ``site/``.

The demo runs the same network as the report (config ``default.yaml``, one seed): this
script writes its wiring, cell parameters, electrode coupling and trained linear
readout, plus the 370 test utterances, to ``site/data/``. ``site/sim.js`` does the
simulation live. Run with ``make site``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_reservoir import experiments as ex
from organoid_reservoir.config import load_config
from organoid_reservoir.data import load_japanese_vowels
from organoid_reservoir.encoding import pad_sequences
from organoid_reservoir.features import pool_sequence_states
from organoid_reservoir.readout import accuracy, train_logistic_readout, train_ridge_readout

SEED = 1
OUT = Path("site/data")
MAX_DELAY = 12
SERIES_STEPS = 60


class Pack:
    """Concatenates arrays into one little-endian binary file with a JSON index."""

    def __init__(self) -> None:
        self.index: dict[str, dict[str, object]] = {}
        self.blob = bytearray()

    def add(self, name: str, arr: np.ndarray, dtype: str = "f4") -> None:
        a = np.asarray(arr).astype("<" + dtype)
        self.blob += b"\0" * (-len(self.blob) % 4)
        self.index[name] = {"offset": len(self.blob), "shape": list(a.shape), "dtype": dtype}
        self.blob += a.tobytes()


def add_readout(pack: Pack, prefix: str, model: object) -> None:
    """Fold the StandardScaler into the weights so the browser only needs W x + b."""
    scaler, clf = model[0], model[-1]  # type: ignore[index]
    w = clf.coef_ / scaler.scale_
    pack.add(f"{prefix}_w", w)
    pack.add(f"{prefix}_b", clf.intercept_ - (w * scaler.mean_).sum(1))


def memory_example(cfg: object) -> dict[str, object]:
    """What each network can still say about its input ``k`` steps ago (seed 0, test span)."""
    task = ex.make_series_task(cfg, "memory", 0)  # type: ignore[arg-type]
    fit = task.u[: task.split, None]
    k_el = cfg.timeseries.electrodes_per_input  # type: ignore[attr-defined]
    models = {
        "spiking": ex.build_spiking(cfg, ex.build_encoder(cfg, 1, fit, k_el), 0),  # type: ignore[arg-type]
        "esn": ex.build_esn(cfg, ex.build_encoder(cfg, 1, fit), 0),  # type: ignore[arg-type]
    }
    s = task.split
    show = slice(s + 100, s + 100 + SERIES_STEPS)
    out: dict[str, object] = {"start": MAX_DELAY}
    for name, model in models.items():
        X = np.asarray(ex.series_states(model, task.u), dtype=np.float64)
        preds, r2 = [], []
        for k in range(MAX_DELAY + 1):
            target = np.concatenate([np.zeros(k), task.u[: len(task.u) - k]])
            m = train_ridge_readout(X[task.washout : s], target[task.washout : s])
            p = m.predict(X[s:])
            r2.append(round(float(np.corrcoef(p, target[s:])[0, 1] ** 2), 4))
            preds.append(np.round(m.predict(X[show]), 3).tolist())
        out[name] = {"pred": preds, "r2": r2}
    out["input"] = np.round(task.u[show.start - MAX_DELAY : show.stop], 3).tolist()
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/default.yaml")
    ds = load_japanese_vowels(cfg.data_dir)
    enc = ex.build_encoder(cfg, ds.n_features, np.concatenate(ds.X_train))
    res = ex.build_spiking(cfg, enc, SEED)
    res.reseed_noise(SEED + ex.NOISE_OFFSET)
    Xtr, ltr = pad_sequences(ds.X_train)
    Xte, lte = pad_sequences(ds.X_test)
    clf = train_logistic_readout(
        pool_sequence_states(res.transform(Xtr, ltr), ltr), ds.y_train, seed=SEED
    )
    acc = accuracy(ds.y_test, clf.predict(pool_sequence_states(res.transform(Xte, lte), lte)))

    counts = np.asarray(res.run(enc.intensities(Xte), lte)["counts"])
    active = np.arange(counts.shape[1])[None, :] < lte[:, None]
    rate = 1000.0 * counts[active].sum() / (lte.sum() * enc.config.frame_steps * res.n_neurons)

    rng = np.random.default_rng(SEED + ex.NOISE_OFFSET)
    direct = train_logistic_readout(
        pool_sequence_states(ex.pulse_counts(enc, Xtr, rng), ltr), ds.y_train, seed=SEED
    )
    direct_acc = accuracy(
        ds.y_test, direct.predict(pool_sequence_states(ex.pulse_counts(enc, Xte, rng), lte))
    )

    pack = Pack()
    pack.add("positions", res.positions)
    pack.add("electrodes", res.electrode_positions)
    for name in ("a", "b", "c", "d"):
        pack.add(name, getattr(res, name))
    pack.add("noise", res.noise_sd)
    pre, post = np.nonzero(res.W)  # row-major, so grouped by presynaptic cell
    pack.add("row_start", np.searchsorted(pre, np.arange(res.n_neurons + 1)), "u4")
    pack.add("post", post, "u2")
    pack.add("weight", res.W[pre, post])
    pack.add("coupling", res.coupling)
    pack.add("mean", enc.mean)
    pack.add("std", enc.std)
    add_readout(pack, "net", clf)
    add_readout(pack, "direct", direct)
    pack.add("lengths", lte, "u2")
    pack.add("labels", ds.y_test, "u2")
    pack.add("frames", np.concatenate(ds.X_test))
    (OUT / "model.bin").write_bytes(pack.blob)

    summary = pd.read_csv(Path(cfg.results_dir) / "summary.csv")
    results = {
        f"{r.task}/{r.model}": [round(r["mean"], 4), round(r["std"], 4)]
        for _, r in summary[summary.metric != "weight_change"].iterrows()
    }
    e, r = enc.config, cfg.reservoir
    meta = {
        "arrays": pack.index,
        "n": res.n_neurons,
        "n_exc": res.n_exc,
        "seed": SEED,
        "tau_syn": r.tau_syn,
        "trace_tau": r.trace_taus[0],
        "frame_steps": e.frame_steps,
        "max_rate_hz": e.max_rate_hz,
        "pulse_amplitude": e.pulse_amplitude,
        "warmup": 50,
        "python_accuracy": {"net": round(acc, 4), "direct": round(direct_acc, 4)},
        "driven_rate_hz": round(float(rate), 3),
        "config_hash": cfg.hash(),
        "results": results,
        "memory": memory_example(cfg),
    }
    (OUT / "model.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    print(f"site/data: {len(pack.blob) / 1024:.0f} KB, python accuracy {meta['python_accuracy']}")


if __name__ == "__main__":
    main()
