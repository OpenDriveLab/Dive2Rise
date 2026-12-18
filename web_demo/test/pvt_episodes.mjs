// Reference for gk_robot (phase A): the web page's STAND_PVT waiting experiment, one fresh episode
// per shot (resetRobot, goalkeeper RNG reseeded), so the Python port can be compared shot by shot.
//   node test/pvt_episodes.mjs --episodes 40 --seed 3 --out x.json [--trace t.json --trace-episodes 5]
// Shots and seeds are drawn exactly like gk_robot/run_sim.py.
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import { buildApp } from '../public/js/app.js';
import { randomShot } from '../public/js/goalkeeper.js';
import { Rng } from '../public/js/math.js';
import { sampleEffective } from '../public/js/field.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PUB = path.join(HERE, '..', 'public');
const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
  if (a.startsWith('--')) acc.push([a.slice(2), arr[i + 1] && !arr[i + 1].startsWith('--') ? arr[i + 1] : 'true']);
  return acc;
}, []));
const N = Number(args.episodes ?? 10), SEED = Number(args.seed ?? 3), NTR = Number(args['trace-episodes'] ?? 5);
ort.env.wasm.numThreads = 1;
const mj = await loadMujoco();
const loadBytes = async (p) => { const b = fs.readFileSync(path.join(PUB, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const app = await buildApp({ mj, ort, loadBytes, log: () => {}, seed: SEED });
const { director: d, sim, gk } = app;
d.cfg = { ...d.cfg, armed: 'pvt', pvt: { pose: 'stand', hist: 'live' }, armedMinS: 2 };
let lastFrame = null;
const origFrame = gk._frame.bind(gk);
gk._frame = (p) => { lastFrame = origFrame(p); return lastFrame; };
const rng = new Rng(SEED * 7919 + 13);
const stats = {}, eps = [], traces = [];
for (let i = 0; i < N; i++) {
  const eff = sampleEffective(rng);
  const shot = randomShot(rng, { target_y: eff.y, target_z: eff.z });
  d.resetRobot();
  gk.rng = new Rng(SEED * 1000 + i);
  const tr = args.trace && i < NTR ? [] : null;
  let fired = false, steps = 0, outcome = null;
  while (steps++ < 50 * 12) {
    if (!fired && d.canShoot()) { d.requestShot(shot); }
    const was = d.state;
    await d.tick();
    if (tr) tr.push({ st: d.state, f: Array.from(lastFrame), a: Array.from(gk.lastAction), qpos: Array.from(sim.data.qpos) });
    if (d.state === 'save') fired = true;
    if (fired && d.lastOutcome && !outcome) outcome = d.lastOutcome;
    if (fired && was === 'save' && d.state !== 'save') { outcome = outcome ?? d.history.at(-1)?.outcome; break; }
  }
  outcome = outcome ?? 'none';
  stats[outcome] = (stats[outcome] || 0) + 1;
  eps.push({ shot, outcome, fire: d.fireState });
  if (tr) traces.push(tr);
  console.log(`#${i} y=${shot.target_y.toFixed(2)} z=${shot.target_z.toFixed(2)} T=${shot.flight.toFixed(2)} -> ${outcome}`);
}
console.log('stats', JSON.stringify(stats));
if (args.out) fs.writeFileSync(args.out, JSON.stringify({ stats, episodes: eps }, null, 1));
if (args.trace) fs.writeFileSync(args.trace, JSON.stringify(traces));
