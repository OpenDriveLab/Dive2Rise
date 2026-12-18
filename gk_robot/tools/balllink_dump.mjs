// Reference trace for gk_robot/check_balllink_parity.py: synthetic hand throws (balllink.syntheticThrow)
// through the JS BallTrack; per measurement: phase, tag, KF mean/cov after the update, events.
//   node gk_robot/tools/balllink_dump.mjs <out.json> [throws per rate]
import { writeFileSync } from 'node:fs';
import { BallTrack, syntheticThrow, interceptOf } from '../../web_demo/public/js/balllink.js';
import { Rng } from '../../web_demo/public/js/math.js';

const out = process.argv[2] || '/tmp/balllink_js.json';
const N = Number(process.argv[3] || 40);
const res = [];
for (const rate of [10, 15, 20, 30]) {
  const rng = new Rng(1000 + rate);
  for (let i = 0; i < N; i++) {
    const th = syntheticThrow(rng, { rate });
    const tr = new BallTrack();
    const steps = [];
    for (const m of th.meas) {
      tr.add(m.t, m.p);
      const ev = tr.drainEvents().map((e) => e.type);
      const kf = tr.kf.ready ? { mu: Array.from(tr.kf.mu), P: Array.from(tr.kf.P), t: tr.kf.t } : null;
      const ic = kf ? interceptOf(tr.kf.mu, tr.kf.P) : null;
      steps.push({ phase: tr.phase, ev, kf, ic });
    }
    res.push({ rate, meas: th.meas, release: th.release, target: th.target, tags: tr.pts.map((p) => p.tag), steps });
  }
}
writeFileSync(out, JSON.stringify(res));
console.log(`${res.length} throws -> ${out}`);
