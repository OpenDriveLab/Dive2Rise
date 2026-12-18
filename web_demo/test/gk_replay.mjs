// Replays the Python reference states (tools/gk_reference.py, noise off) through the JS
// goalkeeper controller and compares observations term by term, then the ONNX actions.
// Frames whose 10-step history still holds idle-phase steps are excluded for ang_vel/gravity:
// during the pinned idle phase training read those two terms from the one-step-moved robot,
// which the recorded (re-pinned) qpos does not contain; the director reproduces that live
// (Director 'armed' state), the replay cannot.
import fs from 'fs';
import path from 'path';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import { loadJson, loadModel } from '../public/js/assets.js';
import { K1Sim } from '../public/js/sim.js';
import { GoalkeeperController } from '../public/js/goalkeeper.js';

ort.env.wasm.numThreads = 1;
const PUB = 'public';
const loadBytes = async (p) => { const b = fs.readFileSync(path.join(PUB, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const mj = await loadMujoco();
const meta = await loadJson(loadBytes, 'assets/meta.json');
const sim = new K1Sim(mj, await loadModel(mj, loadBytes), meta);
const sess = await ort.InferenceSession.create(new Uint8Array(await loadBytes('assets/goalkeeper.onnx')));
const ref = JSON.parse(fs.readFileSync('test/gk_reference.json'));
const NAMES = ['ang_vel', 'gravity', 'joint_pos', 'joint_vel', 'actions', 'kf_sigma', 'kf_intercept'];
const W = [3, 3, 22, 22, 22, 3, 3];
let worstAll = 0;
for (const { case: c, steps } of ref) {
  const gk = new GoalkeeperController(sim, sess, { noise: false });
  const worst = new Array(NAMES.length).fill(0);
  let worstAct = 0;
  let firstBad = null;
  for (let t = 0; t < steps.length; t++) {
    const r = steps[t];
    const q = sim.data.qpos, v = sim.data.qvel;
    r.qpos.forEach((x, i) => { q[i] = x; });
    r.qvel.forEach((x, i) => { v[i] = x; });
    mj.mj_forward(sim.model, sim.data);
    if (t > 0) {
      if (r.launched && !steps[t - 1].launched) {
        const fired = gk.fire(c);
        // fire() writes the ball; restore the recorded (stale-in-sim) state exactly
        r.qpos.forEach((x, i) => { q[i] = x; });
        r.qvel.forEach((x, i) => { v[i] = x; });
        mj.mj_forward(sim.model, sim.data);
      }
      gk.updateCommand();
    }
    const obs = gk.observe();
    // term-major compare
    const launchT = steps.findIndex((x) => x.launched);
    const idleInHistory = t < launchT + 9;
    let off = 0;
    for (let k = 0; k < NAMES.length; k++) {
      if (idleInHistory && k < 2) { off += W[k] * 10; continue; }
      const n = W[k] * 10;
      for (let i = 0; i < n; i++) {
        const e = Math.abs(obs[off + i] - r.obs[off + i]);
        if (e > worst[k]) worst[k] = e;
        if (e > 1e-3 && !firstBad) firstBad = { t, term: NAMES[k], i, js: obs[off + i], py: r.obs[off + i] };
      }
      off += n;
    }
    const out = await sess.run({ obs: new ort.Tensor('float32', Float32Array.from(r.obs), [1, 780]) });
    for (let i = 0; i < 22; i++) worstAct = Math.max(worstAct, Math.abs(out.action.data[i] - r.action[i]));
    gk.lastAction.set(r.action);
  }
  console.log(JSON.stringify(c));
  console.log('  max |obs_js - obs_py| per term:', NAMES.map((n, k) => `${n}=${worst[k].toExponential(2)}`).join(' '));
  console.log('  max |onnx(obs_py) - torch| action:', worstAct.toExponential(2), firstBad ? 'first >1e-3: ' + JSON.stringify(firstBad) : '');
  worstAll = Math.max(worstAll, ...worst);
}
console.log('overall worst obs diff', worstAll.toExponential(2));
