// Headless G1-vs-K1 duel (same JS as index.html).
//   node test/duel.mjs [--shots 20] [--dist 8] [--seed 1] [--kind air|ground|any] [--box] [--full]
//   default: only kick + save are simulated (robots reset after each outcome); --full = get up and walk back too
//   --box: aim anywhere in the trained box instead of the effective save region
import fs from 'fs';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import { buildApp } from '../public/js/app.js';
import { attachG1 } from '../public/js/g1.js';
import { Duel, duelAssets } from '../public/js/duel.js';
import { SHOT_CFG } from '../public/js/goalkeeper.js';
import { Rng } from '../public/js/math.js';
const has = (k) => process.argv.includes(`--${k}`);
const arg = (k, d) => (has(k) ? process.argv[process.argv.indexOf(`--${k}`) + 1] : d);
const pub = new URL('../public/', import.meta.url).pathname;
const loadBytes = async (p) => { const b = fs.readFileSync(pub + p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const seed = +arg('seed', 1), dist = +arg('dist', 8), N = +arg('shots', 20), verbose = has('v');
ort.env.wasm.numThreads = 1;
const mj = await loadMujoco();
const app = await buildApp({ mj, ort, loadBytes: duelAssets(loadBytes), seed, log: verbose ? console.log : () => {} });
const g1 = await attachG1(app.sim, ort, loadBytes);
const duel = new Duel({ g1, director: app.director, bank: JSON.parse(fs.readFileSync(pub + 'assets/g1_bank.json')), cfg: { dist, kind: arg('kind', 'air') } });
app.gk.cfg = { ...app.gk.cfg, ...JSON.parse(arg('gk', '{}')) }; // e.g. --gk '{"bounce":null}' = the training KF
const d = app.director, rng = new Rng(seed * 7919 + 13), rows = [];
const t0 = performance.now(), simT = () => app.sim.time;
let sim = 0;
for (let i = 0; i < N; i++) {
  if (!duel.setKick(duel.pick({ rng, effective: !has('box') }))) { console.log('no kick fits at this distance'); break; }
  let n = 0;
  while (!duel.start() && n++ < 200) await duel.tick();
  const kfErr = {}; let g1fell = false, real = null, pb = null, touched = false;
  const ts = simT();
  for (n = 0; n < 50 * 90; n++) {
    await duel.tick();
    g1fell ||= g1.fallen();
    if (d.state === 'save' && !real) { // actual crossing (if K1 did not touch the ball before) vs the library's
      const b = app.sim.ballPos();
      if (app.gk.saveDone && b[0] > SHOT_CFG.catch_x) touched = true;
      if (pb && !touched && b[0] <= SHOT_CFG.catch_x) { const a = (pb[0] - SHOT_CFG.catch_x) / (pb[0] - b[0]); real = [1, 2].map((i) => pb[i] + a * (b[i] - pb[i])); }
      pb = b;
    }
    if (d.state === 'save' && !app.gk.saveDone && duel.lastKick) { // predicted crossing vs the true one, by time to go
      const go = (SHOT_CFG.catch_x - app.sim.ballPos()[0]) / Math.min(app.sim.ballVel()[0], -0.1);
      for (const T of [0.5, 0.3, 0.15]) if (!(T in kfErr) && go <= T) kfErr[T] = Math.hypot(app.gk.kfPlane[1] - duel.lastKick.cross.y, app.gk.kfPlane[2] - duel.lastKick.cross.z);
    }
    if (duel.phase === 'done' && !d.pendingShot && (has('full') ? duel.idle() : d.state !== 'save') || d.state === 'down') break;
  }
  sim += simT() - ts;
  const c = duel.lastKick?.cross, h = d.history.at(-1);
  const e = { o: h?.outcome ?? 'none', T: c.t, y: c.y, z: c.z, plan: real ? Math.hypot(c.y - real[0], c.z - real[1]) : null, kind: c.kind, sp: duel.lastKick.speed, kfErr, g1fell, end: d.state };
  rows.push(e);
  if (verbose || has('full')) console.log(`#${i} ${e.sp.toFixed(1)} m/s T=${e.T.toFixed(2)} y=${e.y.toFixed(2)} z=${e.z.toFixed(2)} -> ${e.o} g1fell=${g1fell} ${has('full') ? `K1 ${e.end}, home err ${(d.lastArrival?.dist * 100).toFixed(1)} cm, walk ${d.lastArrival?.walkS.toFixed(1)} s, get-up attempts ${d.getup.attempts}` : ''}`);
  if (!has('full') || d.state === 'down') duel.reset();
}
const count = {}; for (const r of rows) count[r.o] = (count[r.o] || 0) + 1;
const med = (a) => a.sort((x, y) => x - y)[a.length >> 1];
console.log(`dist ${dist} ${duel.cfg.kind} seed ${seed} n=${rows.length} ${JSON.stringify(count)} T med ${med(rows.map((r) => r.T)).toFixed(2)} speed med ${med(rows.map((r) => r.sp)).toFixed(1)} | KF err med @0.5/0.3/0.15s ${[0.5, 0.3, 0.15].map((T) => med(rows.map((r) => r.kfErr[T]).filter((x) => x !== undefined))?.toFixed(2)).join('/')} | aim err med ${med(rows.map((r) => r.plan).filter((x) => x !== null))?.toFixed(2)} missed ${duel.missed} g1 falls ${rows.filter((r) => r.g1fell).length} | wall ${((performance.now() - t0) / 1000).toFixed(0)} s`);
if (arg('out')) fs.writeFileSync(arg('out'), JSON.stringify(rows));
