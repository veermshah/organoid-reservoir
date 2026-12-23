// The spiking network from organoid_reservoir/reservoir.py, one utterance at a time.
// Pure computation with no DOM, so tests/site_parity.mjs can run it under Node.

const TYPES = { f4: Float32Array, u4: Uint32Array, u2: Uint16Array };

export function unpack(meta, buffer) {
  const m = { ...meta };
  for (const [name, { offset, shape, dtype }] of Object.entries(meta.arrays)) {
    m[name] = new TYPES[dtype](buffer, offset, shape.reduce((a, b) => a * b, 1));
  }
  m.nElectrodes = meta.arrays.electrodes.shape[0];
  m.nCoeffs = m.nElectrodes / 2;
  m.frameStart = [0];
  for (const len of m.lengths) m.frameStart.push(m.frameStart.at(-1) + len);
  return m;
}

// mulberry32: small, seedable, and good enough for background noise.
export function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(uniform) {
  let spare = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    const r = Math.sqrt(-2 * Math.log(1 - uniform()));
    const a = 2 * Math.PI * uniform();
    spare = r * Math.sin(a);
    return r * Math.cos(a);
  };
}

// Mean over the whole utterance, then over three equal segments (features.py).
export function pool(states, frames, width) {
  const out = new Float64Array(4 * width);
  const spans = [[0, frames]];
  for (let j = 0; j < 3; j++) {
    const lo = Math.floor((frames * j) / 3 + 1e-9);
    spans.push([lo, Math.max(Math.ceil((frames * (j + 1)) / 3 - 1e-9), lo + 1)]);
  }
  spans.forEach(([lo, hi], s) => {
    for (let t = lo; t < hi; t++) {
      for (let i = 0; i < width; i++) out[s * width + i] += states[t * width + i] / (hi - lo);
    }
  });
  return out;
}

// Weighted sums, one per speaker, turned into probabilities.
export function readout(w, b, features) {
  const k = b.length;
  const score = Array.from(b);
  for (let c = 0; c < k; c++) {
    for (let i = 0; i < features.length; i++) score[c] += w[c * features.length + i] * features[i];
  }
  const top = Math.max(...score);
  const e = score.map((v) => Math.exp(v - top));
  const sum = e.reduce((a, v) => a + v, 0);
  return e.map((v) => v / sum);
}

export const argmax = (p) => p.indexOf(Math.max(...p));

export class Network {
  constructor(model, seed = 1) {
    this.m = model;
    this.uniform = rng(seed);
    this.normal = gaussian(this.uniform);
    const n = model.n;
    for (const k of ["v", "u", "syn", "input", "trace"]) this[k] = new Float32Array(n);
    this.spiked = new Uint8Array(n);
    this.pulsed = new Uint8Array(model.nElectrodes);
    this.synDecay = Math.exp(-1 / model.tau_syn);
    this.traceDecay = Math.exp(-1 / model.trace_tau);
    this.reset();
  }

  reset() {
    this.v.fill(-65);
    for (let i = 0; i < this.m.n; i++) this.u[i] = this.m.b[i] * -65;
    for (const k of ["syn", "trace", "spiked", "pulsed"]) this[k].fill(0);
  }

  // One millisecond. `drive` holds each electrode's intensity in [0, 1], or null for silence.
  step(drive) {
    const { m, v, u, syn, input, trace, spiked, pulsed } = this;
    const n = m.n;
    for (let i = 0; i < n; i++) syn[i] *= this.synDecay;
    for (let i = 0; i < n; i++) {
      if (!spiked[i]) continue;
      for (let s = m.row_start[i]; s < m.row_start[i + 1]; s++) syn[m.post[s]] += m.weight[s];
    }
    for (let i = 0; i < n; i++) input[i] = syn[i] + m.noise[i] * this.normal();
    pulsed.fill(0);
    if (drive) {
      const p = m.max_rate_hz / 1000;
      for (let e = 0; e < m.nElectrodes; e++) {
        if (this.uniform() >= drive[e] * p) continue;
        pulsed[e] = 1;
        for (let i = 0; i < n; i++) input[i] += m.coupling[e * n + i] * m.pulse_amplitude;
      }
    }
    let count = 0;
    for (let i = 0; i < n; i++) {
      let x = v[i];
      for (let half = 0; half < 2; half++) {
        x += 0.5 * (0.04 * x * x + 5 * x + 140 - u[i] + input[i]);
        if (x > 35) x = 35;
      }
      u[i] += m.a[i] * (m.b[i] * x - u[i]);
      spiked[i] = x >= 30 ? 1 : 0;
      if (spiked[i]) {
        x = m.c[i];
        u[i] += m.d[i];
        count++;
      }
      v[i] = x;
      trace[i] = trace[i] * this.traceDecay + spiked[i];
    }
    return count;
  }
}

// Each coefficient drives two electrodes: one when it is above average, one when below.
export function electrodeDrive(m, utterance) {
  const frames = m.lengths[utterance];
  const drive = [];
  for (let t = 0; t < frames; t++) {
    const row = new Float32Array(m.nElectrodes);
    for (let c = 0; c < m.nCoeffs; c++) {
      const x = m.frames[(m.frameStart[utterance] + t) * m.nCoeffs + c];
      const z = (x - m.mean[c]) / m.std[c];
      row[2 * c] = Math.tanh(Math.max(z, 0));
      row[2 * c + 1] = Math.tanh(Math.max(-z, 0));
    }
    drive.push(row);
  }
  return drive;
}

// Steps through one utterance and collects what both scorers need.
export class Trial {
  constructor(net, utterance) {
    this.net = net;
    this.m = net.m;
    this.drive = electrodeDrive(this.m, utterance);
    this.frames = this.drive.length;
    this.states = new Float32Array(this.frames * this.m.n);
    this.pulses = new Float32Array(this.frames * this.m.nElectrodes);
    this.t = 0;
    this.total = this.frames * this.m.frame_steps;
    net.reset();
    for (let k = 0; k < this.m.warmup; k++) net.step(null);
  }

  get done() {
    return this.t >= this.total;
  }

  step() {
    const { m, net } = this;
    const f = Math.floor(this.t / m.frame_steps);
    const count = net.step(this.drive[f]);
    for (let e = 0; e < m.nElectrodes; e++) this.pulses[f * m.nElectrodes + e] += net.pulsed[e];
    this.t++;
    if (this.t % m.frame_steps === 0) this.states.set(net.trace, f * m.n);
    return count;
  }

  // Probabilities after `frames` frames: with the neurons, and with the neurons skipped.
  scores(frames = this.frames) {
    const { m } = this;
    return {
      net: readout(m.net_w, m.net_b, pool(this.states, frames, m.n)),
      direct: readout(m.direct_w, m.direct_b, pool(this.pulses, frames, m.nElectrodes)),
    };
  }

  run() {
    while (!this.done) this.step();
    return this.scores();
  }
}
