// G1 port vs the official FreeKick class (test/g1_ref.json from tools/g1/build_g1.py):
//   replay: recorded states -> JS observation and joint targets; closed loop: ball state at release.
import fs from 'fs';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import { loadG1 } from '../public/js/g1.js';
const pub = new URL('../public/', import.meta.url).pathname;
const loadBytes = async (p) => { const b = fs.readFileSync(pub + p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
ort.env.wasm.numThreads = 1;
const mj = await loadMujoco();
const g = await loadG1(mj, ort, loadBytes);
const ref = JSON.parse(fs.readFileSync(new URL('./g1_ref.json', import.meta.url)));
let bad = 0;
for (const r of ref) {
  g.reset(r);
  const e0 = Math.max(...r.q0.map((v, i) => Math.abs(v - g.data.qpos[i])));
  let eo = 0, eq = 0;
  g.n = g.meta.warmup;
  for (const row of r.rows) {
    g.data.qpos.set(row.qpos); g.data.qvel.set(row.qvel);
    g.data.xpos.set(row.xpos); g.data.xquat.set(row.xquat); // one substep old, as the official loop reads them
    await g.policy(); g.n += 1;
    row.obs.forEach((v, i) => { eo = Math.max(eo, Math.abs(v - g.obs[i])); });
    row.target_q.forEach((v, i) => { eq = Math.max(eq, Math.abs(v - g.targetQ[i])); });
  }
  g.reset(r);
  const t0 = performance.now(); let rel = null;
  for (let i = 0; i < 330; i++) { await g.tick(); if (!rel && g.ballVel()[0] > 3 && g.ballPos()[0] - g.rootPos()[0] > 0.9) rel = { n: g.n, p: g.ballPos(), v: g.ballVel().slice(0, 3) }; }
  const f = (a) => a.map((x) => x.toFixed(3)).join(' ');
  console.log(`start ${e0.toExponential(1)}  obs ${eo.toExponential(1)}  target_q ${eq.toExponential(1)} | release py n=${r.release.n} v=${f(r.release.v)}  js n=${rel?.n} v=${rel && f(rel.v)}  ${((performance.now() - t0) / 330).toFixed(2)} ms/step`);
  if (e0 > 1e-5 || eo > 1e-4 || eq > 1e-4) bad = 1;
}
process.exit(bad);
