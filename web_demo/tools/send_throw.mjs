// Stand-in for the LiDAR ball detector: plays synthetic hand throws to the demo server in real
// time over UDP (same wire format the real detector should use).
//   node tools/send_throw.mjs [--n 1] [--rate 20] [--sigma 0.03] [--y 0.6] [--z 0.5] [--flight 0.9]
//                             [--host 127.0.0.1] [--port 9870] [--gap 12] [--latency 0.03]
// Each message: {"t": <sender clock, s>, "p": [x, y, z]} in the field frame (origin = robot home
// on the ground, +x towards the thrower, +z up). --latency delays sending (t stays the capture time).
import dgram from 'dgram';
import { syntheticThrow } from '../public/js/balllink.js';
import { Rng } from '../public/js/math.js';

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
  if (a.startsWith('--')) acc.push([a.slice(2), arr[i + 1] && !arr[i + 1].startsWith('--') ? arr[i + 1] : 'true']);
  return acc;
}, []));
const num = (k, d) => (args[k] !== undefined ? Number(args[k]) : d);
const host = args.host ?? '127.0.0.1', port = num('port', 9870);
const n = num('n', 1), gap = num('gap', 12), latency = num('latency', 0.03);
const rng = new Rng(num('seed', Date.now() & 0xffff));
const sock = dgram.createSocket('udp4');
const send = (obj) => new Promise((r) => sock.send(JSON.stringify(obj), port, host, r));
const clock = () => performance.now() / 1000; // the sender's own clock (any monotonic clock works)
const wait = (s) => new Promise((r) => setTimeout(r, Math.max(0, s * 1000)));

for (let k = 0; k < n; k++) {
  const th = syntheticThrow(rng, {
    rate: num('rate', 20), sigma: num('sigma', 0.03),
    ...(args.y !== undefined ? { target_y: num('y') } : {}), ...(args.z !== undefined ? { target_z: num('z') } : {}),
    ...(args.flight !== undefined ? { flight: num('flight') } : {}),
  });
  console.log(`throw ${k + 1}/${n}: ${th.meas.length} frames, release at +${th.release.t.toFixed(2)} s, ` +
    `target y=${th.target[1].toFixed(2)} z=${th.target[2].toFixed(2)}, flight ${th.flight.toFixed(2)} s`);
  const t0 = clock();
  for (const m of th.meas) {
    await wait(t0 + m.t + latency - clock());
    await send({ t: t0 + m.t, p: m.p.map((v) => +v.toFixed(4)), tw: Date.now() / 1000, pr: 10 });
  }
  if (k < n - 1) await wait(gap);
}
sock.close();
