// Light page (no 3D, no MuJoCo / ONNX): LiDAR ball stream -> the same release detection + KF as the
// main page (balllink.js) -> top view, shooter's view of the goal, latency and prediction error.
// Works over plain http from any host (no cross-origin isolation needed).
//
// Latency fields in the ball messages (jt128_web_ball_node.py): tw = LiDAR PC send time (wall clock),
// pr = processing ms on the LiDAR PC, ag = LiDAR PC callback - LiDAR stamp ms (only valid if the LiDAR clock is
// synced). "relay" = browser receive (Date.now) - tw: serve.mjs + SSE + browser; valid when the page
// runs on the LiDAR PC itself (same clock), shown as "clock?" otherwise (|value| > 2 s).
import { BALL_CFG, BallFeed, BallTrack, interceptOf, arcPoints, fitBallistic } from './balllink.js';
import { GOAL, EFFECTIVE } from './field.js';

const $ = (id) => document.getElementById(id);
const now = () => performance.now() / 1000;
const feed = new BallFeed();
const track = new BallTrack();
const lat = { relay: [], pr: [], ag: [], gap: [] };
const push = (a, v) => { if (Number.isFinite(v)) { a.push(v); if (a.length > 100) a.shift(); } };
const live = { connected: false, n: 0, recv: [], lastRecv: 0, lastT: null };
const throws = [];        // finished / running throws
let cur = null;           // running throw {release, ics: [{t, plane, sigma}], measured}
let lastPts = [];         // points of the previous track, kept on screen until new data arrives

// ------------------------------------------------------------------ input
function connect() {
  const es = new EventSource('ball/stream');
  es.onopen = () => { live.connected = true; };
  es.onerror = () => { live.connected = false; };
  es.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    for (const m of Array.isArray(msg) ? msg : [msg]) {
      if (!m) continue;
      if (m.type === 'reset') { track.reset(); feed.clear(); continue; }
      if (m.type === 'rec') { recStatus(m); continue; }
      if (m.type) continue;
      const tn = now();
      if (Number.isFinite(m.tw)) push(lat.relay, (Date.now() / 1000 - m.tw) * 1e3);
      push(lat.pr, m.pr);
      push(lat.ag, m.ag);
      if (Number.isFinite(m.t) && live.lastT !== null && m.t > live.lastT && m.t - live.lastT < 1.0) push(lat.gap, (m.t - live.lastT) * 1e3);
      if (Number.isFinite(m.t)) live.lastT = m.t;
      feed.pushNet(m, tn, tn);
      live.n += 1;
      live.recv.push(tn);
      if (live.recv.length > 60) live.recv.shift();
      live.lastRecv = tn;
    }
  };
}

// ------------------------------------------------------------------ track + throw bookkeeping
function measuredCrossing(pts) {
  const cx = BALL_CFG.catchX;
  const fl = pts.filter((p) => p.p[0] > cx - 0.3);
  if (fl.length < 3) return null;
  const t0 = fl[0].t;
  const f = fitBallistic(fl, t0, BALL_CFG.sigma, BALL_CFG.g);
  if (!f || !(f.mu[3] < -0.1)) return null;
  const tau = (cx - f.mu[0]) / f.mu[3];
  return { t: t0 + tau, y: f.mu[1] + f.mu[4] * tau, z: f.mu[2] + f.mu[5] * tau - 0.5 * 9.81 * tau * tau, n: fl.length };
}
function finishThrow() {
  if (!cur) return;
  const fl = track.pts.filter((p) => p.tag === 'flight' && p.t >= cur.release.t - 1e-9);
  cur.measured = measuredCrossing(fl.length >= 3 ? fl : cur.flightPts);
  if (cur.measured) {
    const m = cur.measured;
    const err = (ic) => (ic ? Math.hypot(ic.plane[1] - m.y, ic.plane[2] - m.z) * 100 : NaN);
    cur.errFire = err(cur.ics[0]);
    const at = (s) => { let b = null; for (const ic of cur.ics) if (!b || Math.abs(m.t - ic.t - s) < Math.abs(m.t - b.t - s)) b = ic; return b && Math.abs(m.t - b.t - s) < 0.06 ? err(b) : NaN; };
    cur.err04 = at(0.4); cur.err02 = at(0.2);
  }
  cur.done = true;
  cur = null;
  renderThrows();
}
function step() {
  const t = now();
  track.cfg.sigma = Number($('sigma').value) || 0.03;
  for (const m of feed.drain(t)) track.add(m.t, m.p);
  if (track.lastT !== null && t - track.lastT > track.cfg.gapReset && !feed.q.length) {
    finishThrow();
    lastPts = track.pts.slice();
    track.reset();
  }
  for (const ev of track.drainEvents()) {
    if (ev.type === 'release') {
      finishThrow();
      cur = { release: ev, ics: [], flightPts: [], wall: new Date() };
      throws.unshift(cur);
      if (throws.length > 12) throws.pop();
    } else if (ev.type === 'done') {
      finishThrow();
    }
  }
  if (cur && track.phase === 'flight' && track.kf.ready) {
    const s = track.kf.peek(t);
    const ic = interceptOf(s.mu, s.P);
    if (ic && ic.t > 0) cur.ics.push({ t, plane: ic.plane, sigma: ic.sigma, tstar: ic.t });
    cur.flightPts = track.pts.filter((p) => p.tag === 'flight' && p.t >= cur.release.t - 1e-9);
  }
}

// ------------------------------------------------------------------ drawing
function fit(cv) {
  const r = cv.getBoundingClientRect(), d = devicePixelRatio || 1;
  if (cv.width !== Math.round(r.width * d) || cv.height !== Math.round(r.height * d)) {
    cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d);
  }
  const g = cv.getContext('2d');
  g.setTransform(d, 0, 0, d, 0, 0);
  g.clearRect(0, 0, r.width, r.height);
  return { g, w: r.width, h: r.height };
}
const colorOf = (tag) => ({ hand: '#f0a030', flight: '#ff4d4d', outlier: '#888', post: '#555' }[tag] || '#aaa');

function drawTop() {
  const { g, w, h } = fit($('top'));
  // world window: x in [-1.4, 6.2] left -> right, y in [-2.4, 2.4] bottom -> top
  const X0 = -1.4, X1 = 6.2, Y = 2.4;
  const s = Math.min((w - 20) / (X1 - X0), (h - 30) / (2 * Y));
  const ox = 10 + (w - 20 - s * (X1 - X0)) / 2, oy = h / 2 + 8;
  const P = (x, y) => [ox + (x - X0) * s, oy - y * s];
  g.lineWidth = 1;
  // grid every 1 m
  g.strokeStyle = '#1d262f'; g.fillStyle = '#4a5866'; g.font = '11px sans-serif';
  for (let x = Math.ceil(X0); x <= X1; x++) { const [a, b] = P(x, -Y), [, d] = P(x, Y); g.beginPath(); g.moveTo(a, b); g.lineTo(a, d); g.stroke(); g.fillText(`${x} m`, a + 2, b - 2); }
  // goal: line, posts, net
  g.strokeStyle = '#ddd'; g.lineWidth = 3;
  let [a, b] = P(GOAL.x, -GOAL.halfWidth), [c, d] = P(GOAL.x, GOAL.halfWidth);
  g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke();
  g.lineWidth = 1; g.strokeStyle = '#666';
  const [e1, f1] = P(GOAL.x - GOAL.depth, -GOAL.halfWidth), [e2, f2] = P(GOAL.x - GOAL.depth, GOAL.halfWidth);
  g.beginPath(); g.moveTo(a, b); g.lineTo(e1, f1); g.lineTo(e2, f2); g.lineTo(c, d); g.stroke();
  // save plane
  g.setLineDash([5, 4]); g.strokeStyle = '#e8c547';
  [a, b] = P(BALL_CFG.catchX, -GOAL.halfWidth); [c, d] = P(BALL_CFG.catchX, GOAL.halfWidth);
  g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke(); g.setLineDash([]);
  // robot (home)
  [a, b] = P(0, 0);
  g.fillStyle = '#9aa7b4'; g.beginPath(); g.ellipse(a, b, 0.12 * s, 0.2 * s, 0, 0, 7); g.fill();
  g.strokeStyle = '#9aa7b4'; g.beginPath(); g.moveTo(a, b); g.lineTo(a + 0.35 * s, b); g.stroke();
  // KF arc
  if (track.phase === 'flight' && track.kf.ready) {
    const st = track.kf.peek(now());
    const ic = interceptOf(st.mu, st.P);
    const arc = arcPoints(st.mu, ic && ic.t > 0 ? ic.t + 0.15 : 0.6);
    g.strokeStyle = '#4da3ff'; g.lineWidth = 2; g.beginPath();
    arc.forEach((p, i) => { const [u, v] = P(p[0], p[1]); i ? g.lineTo(u, v) : g.moveTo(u, v); }); g.stroke();
    const [u, v] = P(st.mu[0], st.mu[1]); g.fillStyle = '#4da3ff'; g.beginPath(); g.arc(u, v, 6, 0, 7); g.fill();
  }
  // measurements (current track; the previous one dimmed while nothing new has arrived)
  const pts = track.pts.length ? track.pts : lastPts;
  g.globalAlpha = track.pts.length ? 1 : 0.55;
  for (const p of pts) {
    const [u, v] = P(p.p[0], p.p[1]); g.fillStyle = colorOf(p.tag); g.beginPath(); g.arc(u, v, 3, 0, 7); g.fill();
  }
  g.globalAlpha = 1;
  // last measured crossing
  const last = throws.find((t) => t.measured);
  if (last) { const [u, v] = P(BALL_CFG.catchX, last.measured.y); cross(g, u, v, '#3ddc84'); }
}

function cross(g, u, v, col, r = 7) {
  g.strokeStyle = col; g.lineWidth = 2.5; g.beginPath(); g.moveTo(u - r, v - r); g.lineTo(u + r, v + r); g.moveTo(u + r, v - r); g.lineTo(u - r, v + r); g.stroke();
}

function drawGoal() {
  const { g, w, h } = fit($('goal'));
  // shooter's view: screen right = +y (the shooter's right), up = +z
  const Y = GOAL.halfWidth + 0.6, Z0 = -0.05, Z1 = GOAL.height + 0.5;
  const s = Math.min((w - 20) / (2 * Y), (h - 30) / (Z1 - Z0));
  const ox = w / 2, oy = h - 12 - (h - 30 - s * (Z1 - Z0)) / 2;
  const P = (y, z) => [ox + y * s, oy - (z - Z0) * s];
  // ground
  g.strokeStyle = '#3a4652'; g.beginPath(); let [a, b] = P(-Y, 0), [c] = P(Y, 0); g.moveTo(a, b); g.lineTo(c, b); g.stroke();
  // goal frame
  g.strokeStyle = '#eee'; g.lineWidth = 4;
  const [l, t] = P(-GOAL.halfWidth, GOAL.height), [r, bt] = P(GOAL.halfWidth, 0);
  g.beginPath(); g.moveTo(l, bt); g.lineTo(l, t); g.lineTo(r, t); g.lineTo(r, bt); g.stroke();
  // effective save region
  g.setLineDash([6, 4]); g.lineWidth = 1.5; g.strokeStyle = '#e8c547';
  for (const R of EFFECTIVE) { const [x0, y0] = P(R.y[0], R.z[1]), [x1, y1] = P(R.y[1], R.z[0]); g.strokeRect(x0, y0, x1 - x0, y1 - y0); }
  g.setLineDash([]);
  // robot silhouette (standing, ~1 m)
  g.fillStyle = 'rgba(154,167,180,0.45)';
  [a, b] = P(-0.14, 0.95); [c] = P(0.14, 0.45); g.fillRect(a, b, c - a, 0.5 * s);
  [a, b] = P(0, 1.05); g.beginPath(); g.arc(a, b, 0.09 * s, 0, 7); g.fill();
  [a, b] = P(-0.1, 0.45); g.fillRect(a, b, 0.07 * s, 0.45 * s); [a, b] = P(0.03, 0.45); g.fillRect(a, b, 0.07 * s, 0.45 * s);
  // current prediction history (fading) + 1 sigma ellipse
  const th = throws[0];
  if (th) {
    const n = th.ics.length;
    th.ics.forEach((ic, i) => { const [u, v] = P(ic.plane[1], ic.plane[2]); g.fillStyle = `rgba(77,163,255,${0.15 + 0.6 * (i / Math.max(n - 1, 1))})`; g.beginPath(); g.arc(u, v, 3, 0, 7); g.fill(); });
    const ic = th.ics[n - 1];
    if (ic) {
      const [u, v] = P(ic.plane[1], ic.plane[2]);
      g.strokeStyle = '#4da3ff'; g.lineWidth = 2; g.beginPath(); g.ellipse(u, v, Math.max(ic.sigma[0] * s, 3), Math.max(ic.sigma[1] * s, 3), 0, 0, 7); g.stroke();
      g.fillStyle = '#4da3ff'; g.beginPath(); g.arc(u, v, 6, 0, 7); g.fill();
    }
    if (th.measured) { const [u, v] = P(th.measured.y, th.measured.z); cross(g, u, v, '#3ddc84', 9); }
  }
}

// ------------------------------------------------------------------ text
const med = (a) => { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
const mx = (a) => (a.length ? Math.max(...a) : NaN);
const f = (v, n = 1) => (Number.isFinite(v) ? v.toFixed(n) : '–');
function renderText() {
  const t = now();
  const r = live.recv;
  const hz = r.length > 2 ? (r.length - 1) / (r[r.length - 1] - r[0]) : 0;
  const st = track.stats;
  $('conn').textContent =
    `SSE ${live.connected ? 'connected' : 'disconnected'}   received ${live.n}   ${t - live.lastRecv < 1 ? f(hz, 1) + ' Hz' : '(no data)'}\n` +
    `phase ${{ idle: 'idle', search: 'finding release', flight: 'flight (KF)', done: 'past goal' }[track.phase] || track.phase}   ` +
    `pts ${st.points} · hand ${st.hand} · flight ${st.flight} · outliers ${st.outliers} · releases ${st.releases} · jumps ${st.manoeuvres}`;
  const th = throws[0];
  const ic = th && th.ics[th.ics.length - 1];
  if (ic && !th.done) {
    $('pred').textContent = `y ${f(ic.plane[1], 2)}  z ${f(ic.plane[2], 2)} m  t* ${f(ic.tstar, 2)} s`;
    $('predsub').textContent = `±1σ: y ${f(ic.sigma[0] * 100, 0)} cm, z ${f(ic.sigma[1] * 100, 0)} cm\nrelease velocity (${th.release.v.map((v) => f(v, 1)).join(', ')}) m/s, detected after ${f((th.release.tDetect - th.release.t) * 1e3, 0)} ms, dropped ${th.release.handPts} in-hand pts`;
  } else if (th && th.measured) {
    $('pred').textContent = `measured y ${f(th.measured.y, 2)}  z ${f(th.measured.z, 2)} m`;
    $('predsub').textContent = `prediction error at dive ${f(th.errFire, 0)} cm, 0.4 s before ${f(th.err04, 0)} cm, 0.2 s before ${f(th.err02, 0)} cm`;
  } else { $('pred').textContent = '–'; $('predsub').textContent = 'waiting for release...'; }
  const relayOk = lat.relay.length && Math.abs(med(lat.relay)) < 2000;
  const agOk = lat.ag.length && Math.abs(med(lat.ag)) < 2000;
  $('lat').textContent =
    `LiDAR PC processing (pr) ${f(med(lat.pr))} / ${f(mx(lat.pr))}\n` +
    `capture->LiDAR PC (ag)   ${agOk ? f(med(lat.ag)) + ' / ' + f(mx(lat.ag)) : lat.ag.length ? 'LiDAR clock not synced' : '– (node sends no ag)'}\n` +
    `LiDAR PC->page (relay)   ${relayOk ? f(med(lat.relay)) + ' / ' + f(mx(lat.relay)) : lat.relay.length ? 'clocks differ (page not on the LiDAR PC)' : '– (node sends no tw)'}\n` +
    `frame interval          ${f(med(lat.gap))} / ${f(mx(lat.gap))}`;
}
function renderThrows() {
  $('throws').innerHTML = throws.map((t, i) => {
    const m = t.measured;
    const c = (v) => `<td class="${v < 10 ? 'ok' : v > 25 ? 'bad' : ''}">${f(v, 0)}</td>`;
    return `<tr><td>${throws.length - i}</td><td>${f((t.release.tDetect - t.release.t) * 1e3, 0)}ms</td>` +
      `<td>${f(t.release.v[0], 1)}</td><td>${m ? f(m.y, 2) + ',' + f(m.z, 2) : '…'}</td>${c(t.errFire)}${c(t.err04)}${c(t.err02)}</tr>`;
  }).join('');
}

// ------------------------------------------------------------------ recording (serve.mjs -> web_demo/recordings/)
let recOn = false;
function recStatus(s) {
  recOn = !!s.on;
  $('rec').textContent = recOn ? '⏹ Stop' : '⏺ Record';
  $('rec').classList.toggle('on', recOn);
  $('recstat').textContent = s.file ? `${recOn ? 'recording' : 'saved'}: ${s.file}${s.n !== undefined ? ` (${s.n} msgs)` : ''}` : '';
}
$('rec').onclick = async () => {
  const url = recOn ? 'rec/stop' : 'rec/start';
  const body = recOn ? {} : { name: $('recname').value.trim(), meta: { page: 'lite', sigma: Number($('sigma').value) } };
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  recStatus(await r.json());
};
$('reset').onclick = () => { track.reset(); feed.clear(); throws.length = 0; cur = null; lastPts = []; renderThrows(); };
window.__lite = { track, throws }; // for headless tests

connect();
function frame() {
  step();
  drawTop();
  drawGoal();
  renderText();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
