// Release detection + KF on synthetic hand throws (no MuJoCo): how late is the release found,
// does a hand point ever leak into the filter, and how good is the predicted save-plane crossing
// compared with a KF that is fed the hand phase.
//   node test/ball_track.mjs [--n 300] [--rate 20] [--sigma 0.03] [--seed 1]
import { BallTrack, BALL_CFG, syntheticThrow, interceptOf } from '../public/js/balllink.js';
import { Rng } from '../public/js/math.js';

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
  if (a.startsWith('--')) acc.push([a.slice(2), arr[i + 1] && !arr[i + 1].startsWith('--') ? arr[i + 1] : 'true']);
  return acc;
}, []));
const N = Number(args.n ?? 300);
const rates = args.rate ? [Number(args.rate)] : [10, 15, 20, 30];
const sigma = Number(args.sigma ?? 0.03);

const pct = (a, q) => { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };
const f = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '–');

for (const rate of rates) {
  const rng = new Rng(Number(args.seed ?? 1) * 1000 + rate);
  const r = { found: 0, early: 0, delay: [], leftT: [], errDet: [], errDetNaive: [], err150: [], err150Naive: [], err04: [], leakMs: [], err04Naive: [], spurious: 0, manoeuvreBefore: 0 };
  for (let i = 0; i < N; i++) {
    const th = syntheticThrow(rng, { rate, sigma, ...(args.drag ? { drag: Number(args.drag) } : {}), ...(args.shape ? { handShape: Number(args.shape) } : {}) });
    // true save-plane crossing (with drag)
    let tc = null;
    for (let t = th.release.t; t < th.release.t + 3; t += 1e-3) { const p = th.truth(t); if (!p) break; if (p[0] <= BALL_CFG.catchX) { tc = t; break; } }
    const truthYZ = tc !== null ? th.truth(tc).slice(1) : null;
    const cfg = { ...BALL_CFG, sigma };
    for (const k of ['minPts', 'minSpan', 'chi2K', 'pointGate', 'maxBack', 'guard', 'pInflate']) if (args[k] !== undefined) cfg[k] = Number(args[k]);
    const tr = new BallTrack(cfg);
    let rel = null, at150 = false;
    r.__d = false;
    const err = (s, tq) => {
      if (!s || !truthYZ) return NaN;
      const ic = interceptOf(s.mu, s.P, cfg.catchX);
      return ic ? Math.hypot(ic.plane[1] - truthYZ[0], ic.plane[2] - truthYZ[1]) * 100 : NaN;
    };
    for (const m of th.meas) {
      tr.add(m.t, m.p);
      for (const ev of tr.drainEvents()) {
        if (ev.type === 'release' && !rel) {
          rel = ev;
          if (ev.t < th.release.t - 1e-9) { r.early += 1; r.leakMs.push((th.release.t - ev.t) * 1000); }
          r.delay.push((ev.tDetect - th.release.t) * 1000);
          if (tc !== null) r.leftT.push((tc - ev.tDetect) * 1000);
          r.errDet.push(err(tr.kf.peek(ev.tDetect), ev.tDetect));
          r.errDetNaive.push(err(tr.naive.peek(ev.tDetect), ev.tDetect));
        } else if (ev.type === 'release') r.spurious += 1;
        if (ev.type === 'manoeuvre' && tc !== null && ev.t < tc) r.manoeuvreBefore += 1;
      }
      if (tc !== null && !r.__d && m.t >= tc - 0.4) {
        r.__d = true;
        r.err04.push(tr.phase === 'flight' ? err(tr.kf.peek(m.t)) : NaN);
        r.err04Naive.push(err(tr.naive.peek(m.t)));
      }
      if (rel && !at150 && m.t >= rel.tDetect + 0.15 && tr.phase === 'flight') {
        at150 = true;
        r.err150.push(err(tr.kf.peek(m.t)));
        r.err150Naive.push(err(tr.naive.peek(m.t)));
      }
    }
    if (rel) r.found += 1;
  }
  console.log(`\n=== ${rate} Hz, sigma ${sigma * 100} cm, ${N} throws (flight to plane 0.7-1.2 s, hand push 0.15-0.25 s) ===`);
  console.log(`release found ${r.found}/${N}; a hand frame accepted as flight ${r.early} (it was p50 ${f(pct(r.leakMs, 0.5), 0)} / max ${f(Math.max(0, ...r.leakMs), 0)} ms before the release); re-detections after a manoeuvre ${r.spurious}; manoeuvres before the plane ${r.manoeuvreBefore}`);
  console.log(`detection delay after release [ms]  p50 ${f(pct(r.delay, 0.5), 0)}  p90 ${f(pct(r.delay, 0.9), 0)}  max ${f(Math.max(...r.delay), 0)}`);
  console.log(`time left to the save plane  [ms]  p10 ${f(pct(r.leftT, 0.1), 0)}  p50 ${f(pct(r.leftT, 0.5), 0)}`);
  console.log(`plane-crossing error at detection [cm]        segmented p50 ${f(pct(r.errDet, 0.5))} p90 ${f(pct(r.errDet, 0.9))} | fed the hand phase p50 ${f(pct(r.errDetNaive, 0.5))} p90 ${f(pct(r.errDetNaive, 0.9))}`);
  console.log(`plane-crossing error 0.4 s before the plane    segmented p50 ${f(pct(r.err04.filter(Number.isFinite), 0.5))} p90 ${f(pct(r.err04.filter(Number.isFinite), 0.9))} (not in flight: ${r.err04.filter((v) => !Number.isFinite(v)).length}) | fed the hand phase p50 ${f(pct(r.err04Naive, 0.5))} p90 ${f(pct(r.err04Naive, 0.9))}`);
  console.log(`plane-crossing error 150 ms after detection    segmented p50 ${f(pct(r.err150, 0.5))} p90 ${f(pct(r.err150, 0.9))} | fed the hand phase p50 ${f(pct(r.err150Naive, 0.5))} p90 ${f(pct(r.err150Naive, 0.9))}`);
}
