// Headless run of the full save -> get-up -> walk-back loop in Node (same JS as the page).
//   node test/headless.mjs [--shots 20] [--seed 1] [--trace out.json]
//   waiting mode experiment: --armed pvt [--pvt-pose stand|ready] [--pvt-hist live|fill] [--wait 2]
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import { buildApp } from '../public/js/app.js';
import { randomShot } from '../public/js/goalkeeper.js';
import { Rng } from '../public/js/math.js';
import { sampleEffective } from '../public/js/field.js';
import { EST_CFG } from '../public/js/estimator.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PUB = path.join(HERE, '..', 'public');
const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
  if (a.startsWith('--')) acc.push([a.slice(2), arr[i + 1] && !arr[i + 1].startsWith('--') ? arr[i + 1] : 'true']);
  return acc;
}, []));
const SHOTS = Number(args.shots ?? 10);
const SEED = Number(args.seed ?? 1);
const MAX_S = Number(args.maxs ?? 90);  // per cycle
const QUIET = args.quiet === 'true';

ort.env.wasm.numThreads = 1;
const mj = await loadMujoco();
// --walk <file> / --getup <file>: use another walk.onnx (e.g. one packed with tools/pack_walk_db.py) / getup.onnx
const OVERRIDE = { 'assets/walk.onnx': args.walk, 'assets/getup.onnx': args.getup };
const loadBytes = async (p) => { const b = fs.readFileSync(OVERRIDE[p] || path.join(PUB, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const app = await buildApp({ mj, ort, loadBytes, log: QUIET ? () => {} : (m) => console.log(m), seed: SEED, est: args.est ?? null,
  estCfg: args.gain ? { ...EST_CFG, gain: Number(args.gain) } : null });
const { director: d, sim } = app;
if (args.armed) {
  d.cfg = { ...d.cfg, armed: args.armed, pvt: { pose: args['pvt-pose'] ?? 'stand', hist: args['pvt-hist'] ?? 'live' } };
  if (args.wait) d.cfg.armedMinS = Number(args.wait);
  d.resetRobot();
  console.log('waiting mode', JSON.stringify({ armed: d.cfg.armed, pvt: d.cfg.pvt, wait: d.cfg.armedMinS }));
}
const rng = new Rng(SEED * 7919 + 13);
const trace = [];
const cycles = [];
const t0 = performance.now();
for (let s = 0; s < SHOTS; s++) {
  // wait until armed
  let guard = 0;
  while (!d.canShoot() && guard++ < 50 * MAX_S) await d.tick();
  if (!d.canShoot()) { console.log('stuck in', d.state); break; }
  // default: targets in the effective save region; --full for the whole training distribution
  const eff = args.full === 'true' ? {} : (({ y, z }) => ({ target_y: y, target_z: z }))(sampleEffective(rng));
  const shot = randomShot(rng, {
    ...eff,
    ...(args.y !== undefined ? { target_y: Number(args.y) } : {}),
    ...(args.z !== undefined ? { target_z: Number(args.z) } : {}),
  });
  d.requestShot(shot);
  const c = { shot: s, start: sim.time, states: {} };
  let steps = 0;
  let prev = d.state;
  let tState = sim.time;
  do {
    await d.tick();
    steps++;
    if (d.state !== prev) { c.states[prev] = (c.states[prev] || 0) + (sim.time - tState); tState = sim.time; prev = d.state; }
    if (args.trace && steps % 5 === 0) trace.push({ t: sim.time, s: d.state, qpos: Array.from(sim.data.qpos) });
  } while (!(d.state === 'armed' && d.canShoot()) && d.state !== 'down' && steps < 50 * MAX_S);
  c.end = sim.time;
  c.final = d.state;
  c.outcome = d.history.at(-1)?.outcome;
  c.fell = d.history.at(-1)?.fell;
  c.home = d.lastArrival ?? d.homeError();
  c.fire = d.fireState ?? null;
  cycles.push(c);
  console.log(`#${s} y=${shot.target_y.toFixed(2)} z=${shot.target_z.toFixed(2)} T=${shot.flight.toFixed(2)} -> ${c.outcome}` +
    ` fell=${c.fell} getup_attempts=${d.getup.attempts} cycle=${(c.end - c.start).toFixed(1)}s` +
    (c.home.kinematic ? ` home=kinematic (moved ${(c.home.moved * 100).toFixed(0)}cm)` : ` home_err=${(c.home.dist * 100).toFixed(1)}cm/${(c.home.yaw * 57.3).toFixed(1)}deg`) + ` final=${c.final}` +
    (c.fire ? ` fire_z=${c.fire.z.toFixed(3)} gz=${c.fire.gz.toFixed(3)} gyro=${c.fire.gyro.toFixed(2)}` : '') +
    ` states=${JSON.stringify(Object.fromEntries(Object.entries(c.states).map(([k, v]) => [k, +v.toFixed(1)])))}`);
  if (d.state === 'down') d.resetRobot();
}
const wall = (performance.now() - t0) / 1000;
console.log('stats', JSON.stringify(d.stats));
if (sim.est) console.log(`est[${sim.est.mode}]`, sim.est.errSummary());
console.log(`sim ${sim.time.toFixed(1)} s in ${wall.toFixed(1)} s wall (${(sim.time / wall).toFixed(2)}x real time)`);
if (args.trace) fs.writeFileSync(args.trace, JSON.stringify(trace));
if (args.out) fs.writeFileSync(args.out, JSON.stringify({ stats: d.stats, cycles }, null, 1));
