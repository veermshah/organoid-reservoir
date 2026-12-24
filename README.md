# organoid-reservoir

[![CI](https://github.com/veermshah/organoid-reservoir/actions/workflows/ci.yml/badge.svg)](https://github.com/veermshah/organoid-reservoir/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

**Is the brain tissue doing the work, or is the test just easy?**

Lab-grown brain organoids have been used as computers: send a signal in as electrical
pulses, record the activity, and train a small linear readout on it. This project builds
a simulated one (400 spiking neurons in a sphere, wired at random) and asks what the
neurons add.

- With the neurons, it names which of nine people is speaking **96.5%** of the time.
- With the neurons **removed**, and the same pulses sent straight to the same readout, it
  gets **97.6%**.
- On memory, the one thing a reservoir should bring, it holds about **0.6 steps** of past
  input. A standard echo state network of the same size holds **10**.

[![A glass pipette sucks the jelly sphere of simulated cells out of its crown of electrodes](figures/film-preview.webp)](https://www.veermshah.com/projects/organoid-reservoir/#film)

[Watch the film with sound](https://www.veermshah.com/projects/organoid-reservoir/#film) (0:45).

**[Try it in your browser](https://organoid-reservoir.vercel.app)**: pick a voice, watch
the cells react, then run all 370 test voices with and without them.

[![The demo: a translucent sphere of simulated neurons listening to a voice](figures/demo.jpg)](https://organoid-reservoir.vercel.app)

This is a simulation. No living tissue is involved, and it says nothing about how a real
organoid would score.

## Check your own reservoir

The same test works on anything that turns inputs into states, whether it is tissue
recordings, optics or code. It compares yours with no reservoir at all and with an echo
state network:

```bash
python -m organoid_reservoir.check                    # the simulated organoid
python -m organoid_reservoir.check my_module:build    # yours
```

```
                    vowels accuracy   memory capacity
simulated organoid  0.966 ± 0.003     0.58 ± 0.09
no reservoir        0.986 ± 0.000     0.04 ± 0.01
echo state network  0.980 ± 0.001     9.87 ± 0.56

Vowels: the readout does 2.1 points better without it.
Memory: 0.6 steps, against 9.9 for the echo state network.
```

(Three seeds. "No reservoir" here reads the clean electrode signal, before it is turned
into noisy pulses.) `build(encoder, seed)` returns an object with
`transform(inputs, lengths)`; see
[`organoid_reservoir/check.py`](organoid_reservoir/check.py).

## Background

In 2023 Cai et al. grew a human brain organoid on a high-density multi-electrode
array and used it as the reservoir in a reservoir-computing system they called
Brainoware. Audio clips and chaotic time series were converted into patterns of
electrical stimulation, the organoid's evoked activity was recorded, and only a
linear readout was trained. They reported speaker recognition on Japanese vowels
and Hénon-map prediction, and that unsupervised training (repeated stimulation
without labels) improved accuracy.

Reservoir computing itself goes back to echo state networks (Jaeger 2001) and
liquid state machines (Maass, Natschläger & Markram 2002). The idea is that a
fixed, random, nonlinear dynamical system with fading memory projects inputs
into a high-dimensional space where a linear readout is enough. Any physical
system with the right properties can serve as the reservoir, and that is what
makes organoids attractive.

I wanted to see how much of Brainoware's behaviour a simulated organoid-like
network reproduces, and how it stacks up against conventional reservoirs when
everything else (encoding, readout, data splits) is held fixed.

## What's in here

- **Spiking reservoir** (`organoid_reservoir/reservoir.py`): vectorised NumPy
  Izhikevich network with 3D exponential distance-dependent wiring, 80/20 E/I
  split, background noise that produces spontaneous bursting, optional slow
  NMDA-like synapses, and pair-based STDP with homeostatic rescaling on E→E synapses.
  All inputs in a batch are simulated in parallel.
- **Virtual electrode array** (`encoding.py`): electrodes on the organoid surface
  with Gaussian coupling to nearby neurons; push-pull, multi-threshold encoding;
  Poisson pulse-train or DC stimulation.
- **Tasks**: Japanese Vowels speaker recognition (UCI, downloaded on demand), Hénon
  map, NARMA-10, Mackey-Glass and linear memory capacity.
- **Controls**: the same electrodes, pooling and readout with the neurons left out, fed
  either the clean signal or the same noisy pulses.
- **Baselines**: echo state network, LSTM (PyTorch CPU), logistic regression on
  time-averaged and on resampled features, linear autoregression.
- **Ablations**: STDP exposure vs naive, reservoir size, pulse vs DC stimulation,
  background-noise level, and a hyperparameter grid (E/I ratio × connection length).
- **Diagnostics**: firing statistics, kernel quality and generalisation rank
  (Legenstein & Maass 2007), and the separation property.
- **Reproducibility**: YAML configs, and every results row is stamped with a config
  hash and git commit.

## Results

Mean ± std over 5 seeds, 400-neuron reservoirs (full table in [report.md](report.md)):

| Model | Vowels accuracy ↑ | Hénon NRMSE ↓ | NARMA-10 NRMSE ↓ | Mackey-Glass NRMSE ↓ | Memory capacity ↑ |
|---|---|---|---|---|---|
| Spiking reservoir, pulse stimulation | 0.965 ± 0.006 | 0.586 ± 0.007 | 0.878 ± 0.020 | 0.371 ± 0.014 | 0.57 ± 0.09 |
| Spiking reservoir, pulse + STDP | 0.970 ± 0.009 | 0.664 ± 0.018 | 0.865 ± 0.010 | 0.376 ± 0.015 | – |
| Spiking reservoir, DC stimulation | 0.974 ± 0.013 | 0.299 ± 0.024 | 0.874 ± 0.011 | 0.321 ± 0.013 | – |
| No reservoir, clean electrode signal | 0.985 ± 0.002 | 0.280 | 0.879 ± 0.013 | 0.419 | – |
| No reservoir, same noisy pulses | 0.976 ± 0.008 | – | – | – | – |
| Echo state network | 0.981 ± 0.002 | **0.0037 ± 0.0003** | 0.470 ± 0.030 | **0.0021 ± 0.0002** | **10.1 ± 0.6** |
| LSTM (64 units) | 0.977 ± 0.004 | 0.020 ± 0.008 | **0.235 ± 0.032** | 0.027 ± 0.018 | – |
| LogReg, mean + std features | 0.961 ± 0.002 | – | – | – | – |
| LogReg, resampled to 8 frames | **0.991 ± 0.001** | – | – | – | – |
| Linear AR, 10 lags | – | 0.854 | 0.592 ± 0.022 | 0.108 | – |

Short version: the simulated organoid names speakers well, but so does the same readout
with no neurons in front of it, so the score says little about the neurons. The network
has almost no fading memory (memory capacity ≈ 0.6 vs 10 for the ESN), so it does badly
on time series that need history. STDP
exposure moves vowels accuracy by about +0.4 points (inside seed noise), helps
NARMA-10 slightly and hurts Hénon. The diagnostics point to noise-dominated states
and short reverberation as the cause.

## Running it

Needs Python 3.11+ (I use 3.12).

```bash
make install            # venv + pip install -e ".[dev,lstm]"
make test               # pytest, no network needed
make check              # does the reservoir beat having no reservoir?
make serve              # the browser demo at http://localhost:4240
make reproduce          # every number and figure in report.md (~13 min on a laptop CPU)
```

Or directly:

```bash
python -m organoid_reservoir.run --task vowels          # vowels | henon | narma10 | mackey_glass
python -m organoid_reservoir.run --task all             # + timeseries, memory, sizes, diagnostics
python -m organoid_reservoir.run --task all --config configs/quick.yaml   # ~30 s smoke test
python -m organoid_reservoir.run --task henon --set reservoir.n_neurons=800 encoder.mode=current
python -m organoid_reservoir.sweep --config configs/sweep.yaml           # heatmap
```

Results go to `results/` (CSV, stamped with config hash and git commit) and
figures to `figures/`. The Japanese Vowels files are fetched from the UCI archive
into `data/raw/` on first use, or from the copy in the sktime repository if UCI is
unreachable, and checked against SHA-256 hashes. `make site` re-exports the network the
demo runs; a test checks that the browser engine matches the Python one.

`notebooks/tour.ipynb` walks through building a reservoir, stimulating it, looking
at the spikes and training a readout. `make notebook` re-executes it.

## Project structure

```
organoid_reservoir/
  data.py          Japanese Vowels download/parsing, Hénon, NARMA-10, Mackey-Glass
  encoding.py      virtual electrode array and stimulation encoding
  reservoir.py     Izhikevich spiking reservoir with 3D wiring and STDP
  esn.py           echo state network baseline
  lstm.py          LSTM baselines (optional PyTorch)
  features.py      pooling of per-frame states, baseline features
  readout.py       ridge / logistic readouts and metrics
  experiments.py   per-seed task runners
  diagnostics.py   firing stats, kernel quality, generalisation rank, separation
  config.py        YAML config dataclasses, config hash, git stamp
  plotting.py      figures
  viz3d.py         3D figure and activity GIF
  run.py           main CLI
  check.py         test any reservoir against no reservoir and an ESN
  sweep.py         hyperparameter grid CLI
configs/           default.yaml (report), quick.yaml (smoke test), sweep.yaml
tests/             pytest suite with a tiny bundled vowels fixture
results/           committed CSV summaries from the default run
figures/           committed figures
notebooks/         executed tour notebook
site/              browser demo (plain JavaScript and WebGL, no build step)
scripts/           notebook builder, demo exporter
```

## Limitations

- **This is a simulation, not living tissue.** The model leaves out cell-type
  diversity, development, glia, short-term plasticity, neuromodulation and the
  weeks of culture behind real organoid experiments. It shows what a generic
  organoid-like spiking network can do, not what an organoid can do.
- Network size (400 neurons) and simulation length are scaled down so the whole
  study runs on a laptop CPU in about 13 minutes.
- I tuned the encoder and weights by hand on the vowels task, so the spiking
  vowels numbers are a little optimistic. Task protocols are my own choices, not
  a replication of Brainoware's exact setup or dataset.
- The diagnostics and sweeps use fewer seeds (2–3) than the main table (5).

## Citation

If this is useful to you, see [CITATION.cff](CITATION.cff). The work it builds on:

- Cai, H. et al. (2023). Brain organoid reservoir computing for artificial
  intelligence. *Nature Electronics* 6, 1032–1039. doi:10.1038/s41928-023-01069-w
- Jaeger, H. (2001). The "echo state" approach to analysing and training recurrent
  neural networks. GMD Report 148.
- Jaeger, H. (2002). Short term memory in echo state networks. GMD Report 152.
- Maass, W., Natschläger, T. & Markram, H. (2002). Real-time computing without
  stable states. *Neural Computation* 14(11), 2531–2560.
- Legenstein, R. & Maass, W. (2007). Edge of chaos and prediction of computational
  performance for neural circuit models. *Neural Networks* 20(3), 323–334.
- Izhikevich, E. M. (2003). Simple model of spiking neurons. *IEEE Trans. Neural
  Networks* 14(6), 1569–1572.
- Kudo, M., Toyama, J. & Shimbo, M. (1999). Multidimensional curve classification
  using passing-through regions. *Pattern Recognition Letters* 20, 1103–1111.

## License

Code is MIT, see [LICENSE](LICENSE). `site/data/` contains the Japanese Vowels test
utterances (Kudo, Toyama & Shimbo, [UCI](https://archive.ics.uci.edu/dataset/128/japanese+vowels),
CC BY 4.0). Fonts in `site/fonts/` are under the SIL Open Font License.
