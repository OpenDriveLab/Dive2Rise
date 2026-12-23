// Kick library for index.html, simulated in the duel world itself: random ball placements / aim points ->
// ball path after it leaves the foot (unobstructed: the G1 kicks on another part of the ground).
//   node tools/g1/build_bank.mjs --part 0/10 --n 1000     (run the parts in parallel, then:)
//   node tools/g1/build_bank.mjs --merge 10
import fs from 'fs';
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1]; };
const pub = new URL('../../public/', import.meta.url).pathname, tmp = (i) => `/tmp/g1_bank_${i}.json`;
const r = (a, n = 4) => a.map((x) => +x.toFixed(n));
if (arg('merge')) {
  const all = [...Array(+arg('merge'))].flatMap((_, i) => JSON.parse(fs.readFileSync(tmp(i))));
  const ok = all.filter((k) => k.path && !k.fell);
  fs.writeFileSync(`${pub}assets/g1_bank.json`, JSON.stringify(ok));
  console.log(`tried ${all.length}, no kick ${all.filter((k) => !k.path).length}, fell ${all.filter((k) => k.fell).length}, kept ${ok.length}`);
} else {
  const { default: loadMujoco } = await import('@mujoco/mujoco');
  const ort = await import('onnxruntime-web');
  const { K1Sim } = await import('../../public/js/sim.js');
  const { loadModel } = await import('../../public/js/assets.js');
  const { attachG1 } = await import('../../public/js/g1.js');
  const { DUEL_CFG, duelAssets, released, MAX_FLIGHT } = await import('../../public/js/duel.js');
  const { Rng } = await import('../../public/js/math.js');
  ort.env.wasm.numThreads = 1;
  const mj = await loadMujoco();
  const loadBytes = duelAssets(async (p) => { const b = fs.readFileSync(pub + p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); });
  const meta = JSON.parse(new TextDecoder().decode(await loadBytes('assets/meta.json')));
  const sim = new K1Sim(mj, await loadModel(mj, loadBytes), meta), g = await attachG1(sim, ort, loadBytes);
  g.frame0 = Math.round(DUEL_CFG.motionStart / g.dt);
  const O = [40, 20], P = (p) => [O[0] - p[0], O[1] - p[1], p[2]];
  const [part, parts] = arg('part', '0/1').split('/').map(Number), n = +arg('n', 1000), out = [];
  for (let i = part; i < n; i += parts) {
    const u = new Rng(5000 + i); for (let k = 0; k < 5; k++) u.uniform();
    const ball = r([u.range(1.0, 1.65), u.range(-0.25, 0.25), 0.115]), target = r([u.range(4.5, 6.2), u.range(-1.2, 1.2), u.range(0.115, 2.0)]);
    sim.reset();
    g.reset({ ball: P([ball[0], ball[1], 0.11]), target: P(target), pose: [...O, Math.PI] });
    const e = { ball, target, fell: false, dt: 0.04, tb: null };
    const pin = () => sim.setRobotState({ pos: meta.init_root_pos, quat: [1, 0, 0, 0], joints: sim.defaultPos }); // K1 stands by, as in the duel
    pin(); sim.setTargets(sim.defaultPos);
    let pv = null, s0 = -1, vz = 0;
    for (let s = 0; s < 260; s++) {
      await g.policy(); sim.controlStep(); g.n += 1; pin();
      const w = sim.ballVel(), v = [-w[0], -w[1]], b = sim.ballPos();
      if (!e.path && released(v, pv)) { e.path = []; s0 = s; e.v = r([...v, w[2]]); vz = w[2]; }
      pv = v;
      if (e.path) {
        const k = s - s0;
        if (k > MAX_FLIGHT / g.dt) break;
        if (k && e.tb === null && w[2] > vz - 0.1) e.tb = r([k * g.dt])[0]; // ground pushed the ball up (free fall: -0.196 per step)
        vz = w[2];
        if (k % 2 === 0) e.path.push(r([O[0] - ball[0] - b[0], O[1] - ball[1] - b[1], b[2]], 3));
      }
      if (g.fallen()) { e.fell = true; break; }
    }
    out.push(e);
  }
  fs.writeFileSync(tmp(part), JSON.stringify(out));
}
