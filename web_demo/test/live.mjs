// Live-ball mode end to end in Node: synthetic hand throws (hold, wind-up, push in the hand, free
// flight with drag + bounce, LiDAR-like rate / noise / drop-outs) go through BallFeed -> BallTrack
// (release detection) -> goalkeeper -> get-up -> walk back, same code as the page.
//   node test/live.mjs [--throws 20] [--seed 1] [--rate 20] [--sigma 0.03] [--out x.json]
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import { buildApp } from '../public/js/app.js';
import { syntheticThrow } from '../public/js/balllink.js';
import { Rng } from '../public/js/math.js';
import { sampleEffective } from '../public/js/field.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PUB = path.join(HERE, '..', 'public');
const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
  if (a.startsWith('--')) acc.push([a.slice(2), arr[i + 1] && !arr[i + 1].startsWith('--') ? arr[i + 1] : 'true']);
  return acc;
}, []));
const N = Number(args.throws ?? 20), SEED = Number(args.seed ?? 1);
const rate = Number(args.rate ?? 20), sigma = Number(args.sigma ?? 0.03);

ort.env.wasm.numThreads = 1;
const mj = await loadMujoco();
const loadBytes = async (p) => { const b = fs.readFileSync(path.join(PUB, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const app = await buildApp({ mj, ort, loadBytes, log: args.quiet ? () => {} : (m) => console.log(m), seed: SEED });
const { director: d, sim } = app;
d.track.cfg.sigma = sigma;
d.setBallMode('live');
const rng = new Rng(SEED * 4099 + 7);
const rows = [];
const t0 = performance.now();
for (let k = 0; k < N; k++) {
  let guard = 0;
  while (!(d.state === 'armed' && d.stateT > 1.0) && guard++ < 50 * 90) await d.tick();
  const tg = sampleEffective(rng);
  const th = syntheticThrow(rng, { rate, sigma, target_y: tg.y, target_z: tg.z });
  const tStart = sim.time + 0.1;
  for (const m of th.meas) d.feed.pushSim(tStart + m.t, m.p);
  const tRelease = tStart + th.release.t;
  const row = { k, target: [tg.y, tg.z], flight: th.flight };
  let steps = 0;
  const shots0 = d.stats.shots;
  do {
    await d.tick();
    steps++;
    if (!row.detect && d.stats.shots > shots0) {
      row.detect = sim.time - tRelease;
      row.handDropped = d.track.release.handPts;
      row.firstFlightVsRelease = d.track.release.t - tRelease; // < 0: a late hand frame was accepted
    }
  } while (!(d.state === 'armed' && sim.time > tStart + th.meas.at(-1).t) && d.state !== 'down' && steps < 50 * 90);
  row.outcome = d.history.at(-1)?.outcome ?? 'no shot';
  row.fell = d.history.at(-1)?.fell;
  row.predicted = d.history.at(-1)?.shot?.target?.slice(1);
  rows.push(row);
  console.log(`#${k} target y=${tg.y.toFixed(2)} z=${tg.z.toFixed(2)} T=${th.flight.toFixed(2)}s -> ${row.outcome}` +
    `  release detected +${((row.detect ?? NaN) * 1000).toFixed(0)} ms, ${row.handDropped} hand pts dropped` +
    `, first flight pt ${((row.firstFlightVsRelease ?? NaN) * 1000).toFixed(0)} ms vs release` +
    `  KF crossing y=${row.predicted?.[0]?.toFixed(2)} z=${row.predicted?.[1]?.toFixed(2)}  fell=${row.fell}`);
  if (d.state === 'down') d.resetRobot();
}
const cnt = (o) => rows.filter((r) => r.outcome === o).length;
console.log(`\n${rate} Hz, sigma ${sigma * 100} cm: ${N} throws -> save ${cnt('save')}, blocked ${cnt('blocked')}, goal ${cnt('goal')}, wide ${cnt('wide')}, no shot ${cnt('no shot')}`);
console.log('stats', JSON.stringify(d.stats), 'track', JSON.stringify(d.track.stats));
console.log(`sim ${sim.time.toFixed(1)} s in ${((performance.now() - t0) / 1000).toFixed(1)} s wall`);
if (args.out) fs.writeFileSync(args.out, JSON.stringify({ rate, sigma, rows, stats: d.stats }, null, 1));
