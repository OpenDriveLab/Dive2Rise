// Balls fired at the goal frame and net from the front, the sides, behind and above: none may get through.
//   node test/net.mjs [--n 400] [--scene k1_scene|duel_scene] [--seed 1]
// The robot is moved out of the way; only the ball, the ground, the frame and the net are tested.
import fs from 'fs';
import loadMujoco from '@mujoco/mujoco';
import { K1Sim } from '../public/js/sim.js';
import { GOAL } from '../public/js/field.js';
import { Rng } from '../public/js/math.js';
const arg = (k, d) => (process.argv.includes(`--${k}`) ? process.argv[process.argv.indexOf(`--${k}`) + 1] : d);
const pub = new URL('../public/', import.meta.url).pathname, scene = arg('scene', 'k1_scene'), N = +arg('n', 400), R = 0.11;
const mj = await loadMujoco();
mj.FS.mkdir('/work'); mj.FS.writeFile('/work/m.mjb', new Uint8Array(fs.readFileSync(`${pub}assets/${scene}.mjb`)));
const model = mj.MjModel.from_binary_path('/work/m.mjb', new mj.MjVFS());
const sim = new K1Sim(mj, model, JSON.parse(fs.readFileSync(`${pub}assets/${scene === 'duel_scene' ? 'duel_meta' : 'meta'}.json`)));
const { x, halfWidth: hw, height: h, depth: d, tube: r } = GOAL, L = Math.hypot(d, h - r), rng = new Rng(+arg('seed', 1));
// signed distances of the ball centre to the three net planes, > 0 = inside the goal
const dists = (p) => [((h - r) * (p[0] - x) - d * (p[2] - h)) / L, hw - p[1], hw + p[1]];
const inside = (p) => p[0] < x && dists(p).every((s) => s > 0);
// centre path p -> q through a net panel (not the open mouth)?
const through = (p, q) => inside(p) !== inside(q) && !((p[0] - x) * (q[0] - x) <= 0 && [p, q].every((c) => Math.abs(c[1]) < hw && c[2] < h));
const res = {};
for (let i = 0; i < N; i++) {
  const kind = ['front', 'mouth-edge', 'side', 'behind', 'above'][i % 5], sp = rng.range(4, 16);
  const u = (a, b) => rng.range(a, b);
  let from, to;
  if (kind === 'front') { from = [u(3, 8), u(-3, 3), u(0.11, 1)]; to = [x, u(-1.25, 1.25), u(0.12, 1.25)]; }
  else if (kind === 'mouth-edge') { from = [u(3, 8), u(-2, 2), u(0.11, 1)]; to = rng.uniform() < 0.5 ? [x, hw * (u(0, 1) < 0.5 ? -1 : 1), u(0.1, 1.4)] : [x, u(-1.4, 1.4), h]; }
  else if (kind === 'side') { const s = u(0, 1) < 0.5 ? -1 : 1; from = [u(-1.5, 0.5), s * u(2.5, 4), u(0.11, 1)]; to = [u(-1.1, -0.65), s * hw, u(0.12, 0.8)]; }
  else if (kind === 'behind') { from = [u(-5, -3), u(-1.5, 1.5), u(0.11, 1)]; to = [x - d / 2, u(-1.2, 1.2), u(0.12, 0.7)]; }
  else { from = [u(-1.5, 0), u(-1.2, 1.2), u(3, 4)]; to = [x - d / 2, u(-1.2, 1.2), 0.7]; }
  const D = Math.hypot(...to.map((v, k) => v - from[k])), T = D / sp;
  sim.reset();
  sim.setRobotState({ pos: [30, 30, 0.6], quat: [1, 0, 0, 0], joints: sim.defaultPos });
  sim.setBall(from, to.map((v, k) => (v - from[k]) / T + (k === 2 ? 4.905 * T : 0)));
  let prev = sim.ballPos(), leak = false, deep = 0, vmax = 0;
  for (let n = 0; n < 125; n++) sim.controlStep(() => {
    const p = sim.ballPos();
    leak ||= through(prev, p);
    if (inside(p)) deep = Math.max(deep, ...dists(p).map((s) => R - s)); // ball surface beyond the net, from inside
    vmax = Math.max(vmax, Math.hypot(...sim.ballVel()));
    prev = p;
  });
  const e = (res[kind] ||= { n: 0, leaks: 0, inGoal: 0, frame: 0, deepCm: 0, restV: 0, bad: 0 });
  e.n++; e.leaks += leak; e.inGoal += inside(prev); e.frame += !!sim.frameHit; e.deepCm = Math.max(e.deepCm, +(100 * deep).toFixed(1));
  if (inside(prev)) e.restV = Math.max(e.restV, +Math.hypot(...sim.ballVel()).toFixed(2));
  e.bad += !Number.isFinite(vmax) || vmax > 25;
}
console.log(scene); console.table(res);
if (Object.values(res).some((e) => e.leaks || e.bad)) { console.log('FAIL'); process.exit(1); }
console.log('OK');
