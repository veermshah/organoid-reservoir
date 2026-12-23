// Runs every test utterance through the browser engine and prints both accuracies.
import { readFileSync } from "node:fs";
import { Network, Trial, argmax, unpack } from "../site/sim.js";

const dir = new URL("../site/data/", import.meta.url);
const bin = readFileSync(new URL("model.bin", dir));
const m = unpack(
  JSON.parse(readFileSync(new URL("model.json", dir))),
  bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength),
);
const net = new Network(m, Number(process.argv[2] ?? 1));
let neurons = 0;
let direct = 0;
let spikes = 0;
let steps = 0;
for (let i = 0; i < m.labels.length; i++) {
  const trial = new Trial(net, i);
  while (!trial.done) {
    spikes += trial.step();
    steps++;
  }
  const s = trial.scores();
  neurons += argmax(s.net) === m.labels[i];
  direct += argmax(s.direct) === m.labels[i];
}
const n = m.labels.length;
console.log(
  JSON.stringify({ net: neurons / n, direct: direct / n, rate_hz: (1000 * spikes) / (steps * m.n) }),
);
