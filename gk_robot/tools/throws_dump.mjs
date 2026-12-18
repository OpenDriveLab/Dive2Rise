// Synthetic LiDAR hand throws aimed into the effective save region (same generator and targets as
// web_demo/test/live.mjs) for gk_robot/run_live_sim.py.
//   node gk_robot/tools/throws_dump.mjs <out.json> [n] [rate] [seed] [sigma]
import { writeFileSync } from 'node:fs';
import { syntheticThrow } from '../../web_demo/public/js/balllink.js';
import { sampleEffective } from '../../web_demo/public/js/field.js';
import { Rng } from '../../web_demo/public/js/math.js';

const [out = '/tmp/throws.json', n = '40', rate = '20', seed = '1', sigma = '0.03'] = process.argv.slice(2);
const rng = new Rng(Number(seed) * 4099 + 7);
const res = [];
for (let i = 0; i < Number(n); i++) {
  const tg = sampleEffective(rng);
  const th = syntheticThrow(rng, { rate: Number(rate), sigma: Number(sigma), target_y: tg.y, target_z: tg.z });
  res.push({ meas: th.meas, release: th.release, target: th.target, flight: th.flight });
}
writeFileSync(out, JSON.stringify({ rate: Number(rate), sigma: Number(sigma), seed: Number(seed), throws: res }));
console.log(`${res.length} throws @ ${rate} Hz -> ${out}`);
