import { Jelly } from "./jelly.js";
import { Network, Trial, argmax, unpack } from "./sim.js";
import { play } from "./voice.js";

const $ = (id) => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)");
const SPEAKERS = 9;
const MS_PER_SECOND = 150; // simulated milliseconds shown per second

const jars = Array.from({ length: SPEAKERS }, (_, s) => {
  const b = document.createElement("button");
  b.className = "jar";
  b.disabled = true;
  b.setAttribute("aria-pressed", "false");
  b.setAttribute("aria-label", `Speaker ${s + 1}`);
  b.innerHTML = `<span>${s + 1}</span>`;
  b.addEventListener("click", () => listen(s));
  $("jars").append(b);
  return b;
});

const hero = $("hero");
let jelly = null;
try {
  jelly = new Jelly($("jelly"), (w, h) => {
    if (w > 820) {
      const r = Math.min(w * 0.215, h * 0.36);
      return { x: w * 0.75, y: h * 0.46, r };
    }
    // On a phone the sphere sits in the gap between the copy and the jars.
    const r = w * 0.31;
    return { x: w * 0.5, y: $("hero").querySelector(".player").offsetTop - r - w * 0.06, r };
  });
} catch {
  hero.classList.add("no-gl");
}

let model;
let net;
let trial = null;
let current = null;
let energy = 0;
let batchRunning = false;

function fillJars(p) {
  jars.forEach((j, s) => j.style.setProperty("--fill", p ? p[s].toFixed(3) : 0));
}

function listen(speaker) {
  const own = [...model.labels.keys()].filter((i) => model.labels[i] === speaker && i !== current?.id);
  begin(own[Math.floor(Math.random() * own.length)]);
}

function begin(id) {
  current = { id, speaker: model.labels[id] };
  jars.forEach((j, s) => j.setAttribute("aria-pressed", String(s === current.speaker)));
  fillJars(null);
  $("hear").disabled = false;
  $("verdict").textContent = `Listening to speaker ${current.speaker + 1}…`;
  trial = new Trial(net, id);
  owed = 0;
  if (still.matches || !jelly) {
    while (!trial.done) advance();
    finish();
    draw(0);
  }
}

function advance() {
  const spikes = trial ? trial.step() : net.step(null);
  if (jelly) {
    const { glow } = jelly;
    for (let i = 0; i < model.n; i++) if (net.spiked[i]) glow[i] = 1;
    for (let e = 0; e < model.nElectrodes; e++) if (net.pulsed[e]) glow[model.n + e] = 1;
  }
  energy += (spikes / model.n) * 0.35;
}

function finish() {
  const p = trial.scores().net;
  trial = null;
  fillJars(p);
  const guess = argmax(p);
  const sure = p[guess] > 0.995 ? "over 99" : Math.round(p[guess] * 100);
  const right = guess === current.speaker;
  $("verdict").textContent = right
    ? `The network says speaker ${guess + 1}, and it’s right (${sure}% sure).`
    : `The network says speaker ${guess + 1} (${sure}% sure). It was speaker ${current.speaker + 1}.`;
  $("clock").textContent = "";
}

let last = 0;
let owed = 0;
let clock = 4;
function draw(dt) {
  clock += dt;
  jelly?.draw(clock, Math.min(energy, 1));
}

function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min((now - last) / 1000, 0.05);
  last = now;
  if (!model || still.matches || batchRunning || scrollY > hero.offsetHeight) return;
  const fade = Math.exp(-dt / 0.14);
  if (jelly) for (let i = 0; i < jelly.glow.length; i++) jelly.glow[i] *= fade;
  energy *= Math.exp(-dt / 0.3);
  owed += dt * (trial ? MS_PER_SECOND : MS_PER_SECOND / 3);
  while (owed >= 1) {
    owed--;
    advance();
    if (!trial) continue;
    if (trial.done) {
      finish();
    } else if (trial.t % model.frame_steps === 0) {
      const heard = trial.t / model.frame_steps;
      fillJars(trial.scores(heard).net);
      $("clock").textContent = `${trial.t} of ${trial.total} ms, slowed down`;
    }
  }
  draw(dt);
}

// ---- all 370 voices, with and without the cells

function dotGrid(id) {
  $(id).replaceChildren(...Array.from(model.labels, () => document.createElement("i")));
  return [...$(id).children];
}

async function runAll() {
  const button = $("run-all");
  button.disabled = true;
  jars.forEach((j) => (j.disabled = true));
  if (trial) finish();
  batchRunning = true;
  const sides = { net: dotGrid("dots-net"), direct: dotGrid("dots-direct") };
  const right = { net: 0, direct: 0 };
  const total = model.labels.length;
  const worker = new Network(model, (Math.random() * 2 ** 32) >>> 0);
  $("finding").textContent = "Running the simulation…";
  let due = performance.now();
  for (let i = 0; i < total; i++) {
    const p = new Trial(worker, i).run();
    for (const side of ["net", "direct"]) {
      const ok = argmax(p[side]) === model.labels[i];
      right[side] += ok;
      sides[side][i].className = ok ? "ok" : "miss";
    }
    if (performance.now() - due > 24 || i === total - 1) {
      for (const side of ["net", "direct"]) $(`score-${side}`).textContent = `${right[side]} of ${i + 1}`;
      await new Promise((go) => setTimeout(go));
      due = performance.now();
    }
  }
  for (const side of ["net", "direct"]) {
    $(`dots-${side}`).setAttribute("aria-label", `${right[side]} of ${total} voices correct`);
  }
  const gap = right.net - right.direct;
  const size = Math.abs(gap);
  const voices = size === 1 ? "voice" : "voices";
  const head =
    size <= 7
      ? "The cells made almost no difference."
      : gap > 0
        ? `The cells helped by ${size} voices this time.`
        : `The scorer did better without the cells.`;
  const tally = size === 0 ? "Both scorers got the same number right." : `The two scorers finished ${size} ${voices} apart.`;
  const strong = document.createElement("strong");
  strong.textContent = head;
  $("finding").replaceChildren(
    strong,
    `${tally} The nine voices are already easy to tell apart in the pulses, so a high score on this test says little about the cells. Without this check, the network’s ${Math.round((100 * right.net) / total)}% looks like proof that the cells compute.`,
  );
  button.textContent = "Test them again";
  button.disabled = false;
  jars.forEach((j) => (j.disabled = false));
  batchRunning = false;
}

// ---- memory

const SVG = "http://www.w3.org/2000/svg";
function svg(tag, attrs, text) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== undefined) el.textContent = text;
  return el;
}

function showMemory() {
  const k = Number($("delay").value);
  const mem = model.memory;
  const steps = mem.spiking.pred[0].length;
  const label = k === 0 ? "Right now" : `${k} step${k > 1 ? "s" : ""} ago`;
  $("delay-label").textContent = label;
  $("delay").setAttribute("aria-valuetext", label);
  const W = 640;
  const H = 130;
  const line = (values) =>
    values.map((v, i) => `${i ? "L" : "M"}${((i / (steps - 1)) * W).toFixed(1)} ${(H / 2 - v * (H / 2 - 8)).toFixed(1)}`).join("");
  const truth = mem.input.slice(mem.start - k, mem.start - k + steps);
  for (const [name, color] of [["spiking", "var(--cells)"], ["esn", "var(--esn)"]]) {
    const share = mem[name].r2[k];
    const text = `recovers ${share < 0.01 ? "less than 1" : share > 0.995 ? "over 99" : Math.round(share * 100)}% of the signal`;
    $(`r2-${name}`).textContent = text;
    const el = $(`trace-${name}`);
    el.setAttribute("viewBox", `0 0 ${W} ${H}`);
    el.setAttribute("aria-label", `${label}: ${text}`);
    el.replaceChildren(
      svg("path", { class: "truth", d: line(truth) }),
      svg("path", { class: "guess", d: line(mem[name].pred[k]), style: `stroke:${color}` }),
    );
  }
}

// ---- scoreboard

const VOWEL_ROWS = [
  ["logreg_resampled", "Plain logistic regression"],
  ["no_reservoir", "No cells, clean signal"],
  ["esn", "Echo state network"],
  ["lstm", "LSTM neural network"],
  ["no_reservoir_pulse", "No cells, same pulses"],
  ["spiking", "Simulated organoid"],
];
const SERIES_ROWS = [
  ["spiking", "Simulated organoid"],
  ["no_reservoir", "No cells"],
  ["linear_ar", "Linear, last 10 values"],
  ["lstm", "LSTM neural network"],
  ["esn", "Echo state network"],
];

function showScores() {
  const r = model.results;
  const rows = VOWEL_ROWS.map(([id, name]) => [id, name, ...r[`vowels/${id}`]]).sort((a, b) => b[2] - a[2]);
  const W = Math.min(560, $("vowel-chart").clientWidth);
  const narrow = W < 460; // names move above their marks
  const left = narrow ? 14 : 205;
  const rowH = narrow ? 54 : 40;
  const H = rows.length * rowH + 34;
  const x = (v) => left + ((v - 0.94) / 0.06) * (W - left - 58);
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": rows.map((d) => `${d[1]} ${(d[2] * 100).toFixed(1)}%`).join(", ") });
  for (const t of [0.94, 0.96, 0.98, 1]) {
    chart.append(
      svg("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 28, stroke: "#c3d9d8" }),
      svg("text", { x: x(t), y: H - 8, "text-anchor": "middle", fill: "#47666a" }, `${Math.round(t * 100)}%`),
    );
  }
  rows.forEach(([id, name, mean, sd], i) => {
    const y = i * rowH + rowH / (narrow ? 1.4 : 2);
    const nameY = narrow ? y - 16 : y + 5;
    const us = id === "spiking";
    const color = us ? "#d9486a" : "#1c7f86";
    chart.append(
      svg("text", { x: 0, y: nameY, fill: "#123439", "font-weight": us ? 700 : 400 }, name),
      svg("line", { x1: x(mean - sd), x2: x(Math.min(mean + sd, 1)), y1: y, y2: y, stroke: color, "stroke-width": 2 }),
      svg("circle", { cx: x(mean), cy: y, r: 7, fill: color, stroke: "#f6fafa", "stroke-width": 2 }),
      svg("text", { x: W, y: y + 5, "text-anchor": "end", fill: "#123439", "font-weight": us ? 700 : 400 }, `${(mean * 100).toFixed(1)}%`),
    );
  });
  $("vowel-chart").replaceChildren(chart);
  const tasks = ["henon", "narma10", "mackey_glass"];
  const best = Object.fromEntries(tasks.map((t) => [t, Math.min(...SERIES_ROWS.map(([id]) => r[`${t}/${id}`][0]))]));
  $("err-table").replaceChildren(
    ...SERIES_ROWS.map(([id, name]) => {
      const tr = document.createElement("tr");
      if (id === "spiking") tr.className = "us";
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = name;
      tr.append(th);
      for (const t of tasks) {
        const td = document.createElement("td");
        const v = r[`${t}/${id}`][0];
        td.textContent = v < 0.01 ? v.toFixed(4) : v.toFixed(2);
        if (v === best[t]) td.className = "best";
        tr.append(td);
      }
      return tr;
    }),
  );
}

async function start() {
  const [meta, bin] = await Promise.all(
    ["data/model.json", "data/model.bin"].map(async (url) => {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${url}: ${res.status}`);
      return url.endsWith("json") ? res.json() : res.arrayBuffer();
    }),
  );
  model = unpack(meta, bin);
  net = new Network(model, (Math.random() * 2 ** 32) >>> 0);
  jelly?.load(model);
  dotGrid("dots-net");
  dotGrid("dots-direct");
  showMemory();
  showScores();
  $("delay").addEventListener("input", showMemory);
  $("run-all").addEventListener("click", runAll);
  $("hear").addEventListener("click", () => play(model, current.id));
  for (const b of [...jars, $("run-all")]) b.disabled = false;
  addEventListener("resize", () => {
    showScores();
    if (still.matches) draw(0);
  });
  begin(3);
  requestAnimationFrame(frame);
}

start().catch((err) => {
  console.error(err);
  $("verdict").textContent = "The network data didn’t load. Reload the page to try again.";
});
