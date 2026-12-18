// Grid of synthetic hand throws: release distance x (m) x flight time to the save plane (s), targets in
// the effective save region. For gk_robot/run_live_sim.py (one file per cell).
//   node gk_robot/tools/throws_grid.mjs <outdir> <n per cell> <rate>
import { writeFileSync, mkdirSync } from 'node:fs';
import { syntheticThrow } from '../../web_demo/public/js/balllink.js';
import { sampleEffective } from '../../web_demo/public/js/field.js';
import { Rng } from '../../web_demo/public/js/math.js';
const [outdir = '/tmp/grid', n = '8', rate = '20'] = process.argv.slice(2);
mkdirSync(outdir, { recursive: true });
for (const x of [1.5, 2, 3, 4]) for (const T of [0.45, 0.6, 0.8, 1.0]) {
  const rng = new Rng(Math.round(x * 100 + T * 1000));
  const throws = [];
  for (let i = 0; i < Number(n); i++) {
    const tg = sampleEffective(rng);
    const th = syntheticThrow(rng, { rate: Number(rate), x, y: rng.range(-0.3, 0.3), flight: T, target_y: tg.y, target_z: tg.z });
    throws.push({ meas: th.meas, release: th.release, target: th.target, flight: th.flight });
  }
  writeFileSync(`${outdir}/x${x}_T${T}.json`, JSON.stringify({ rate: Number(rate), sigma: 0.03, x, T, throws }));
}
console.log('ok');
