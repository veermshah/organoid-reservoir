// Rebuilds a vowel from its LPC cepstrum. The coefficients describe the shape of the
// vocal tract, so this sums harmonics of one invented pitch under that shape.

const RATE = 16000;
const BAND = 5000; // recordings were sampled at 10 kHz
const PITCH = 118;
const SLICE = 0.0064 * 6; // each slice was 6.4 ms; played six times slower

export function synthesize(m, utterance) {
  const frames = m.lengths[utterance];
  const n = Math.round((frames * SLICE + 0.06) * RATE);
  const harmonics = Math.floor(BAND / PITCH) - 1;
  const gain = [];
  for (let t = 0; t < frames; t++) {
    const row = [];
    for (let h = 1; h <= harmonics; h++) {
      let log = 0;
      for (let c = 0; c < m.nCoeffs; c++) {
        const x = m.frames[(m.frameStart[utterance] + t) * m.nCoeffs + c];
        log += x * Math.cos((Math.PI * (c + 1) * h * PITCH) / BAND);
      }
      row.push(Math.exp(log) / Math.sqrt(h)); // a gentle glottal roll-off
    }
    gain.push(row);
  }
  const out = new Float32Array(n);
  let phase = 0;
  let peak = 0;
  for (let i = 0; i < n; i++) {
    const at = Math.min((i / RATE / SLICE), frames - 1);
    const lo = Math.floor(at);
    const hi = Math.min(lo + 1, frames - 1);
    const mix = at - lo;
    const slide = 1.06 - 0.12 * (i / n);
    phase += (2 * Math.PI * PITCH * slide) / RATE;
    let y = 0;
    for (let h = 0; h < harmonics; h++) {
      y += (gain[lo][h] * (1 - mix) + gain[hi][h] * mix) * Math.sin(phase * (h + 1) + h * h * 0.12);
    }
    const env = Math.min(1, i / (0.03 * RATE), (n - i) / (0.07 * RATE));
    out[i] = y * env;
    peak = Math.max(peak, Math.abs(out[i]));
  }
  for (let i = 0; i < n; i++) out[i] *= 0.5 / peak;
  return { samples: out, rate: RATE };
}

let context;
export function play(m, utterance) {
  context ??= new AudioContext();
  context.resume();
  const { samples, rate } = synthesize(m, utterance);
  const buffer = context.createBuffer(1, samples.length, rate);
  buffer.copyToChannel(samples, 0);
  const node = context.createBufferSource();
  node.buffer = buffer;
  node.connect(context.destination);
  node.start();
}
