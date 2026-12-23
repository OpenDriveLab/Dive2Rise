// Minimal static server for public/ (no dependencies).
//  * COOP/COEP headers -> crossOriginIsolated, so onnxruntime-web can use wasm threads.
//  * gzip for the big binaries (compressed once, kept in memory).
//  * live ball relay: measurements from the LiDAR side come in over UDP (--udp, default 9870)
//    or HTTP POST /ball, and are pushed to every open page over SSE (GET /ball/stream).
//    Payload: one JSON object {"t": s, "p": [x, y, z]}, a JSON array of them, or JSON lines.
//    Messages with a "type" (calibration replies of jt128_web_ball_node.py) are relayed the same way.
//  * calibration: POST /calib/cmd {cmd, ...} is forwarded to the ball node's control port
//    (UDP 127.0.0.1:--ctl, default 9871); its replies come back on the ball stream.
//  * trajectory recording (on/off from the page): POST /rec/start {name, meta}, /rec/stop,
//    /rec/event {...}; GET /rec/list, /rec/file/<name>. Files: web_demo/recordings/*.jsonl
//    (line 1 = header, then every relayed ball message with the server receive time "rt").
//   node tools/serve.mjs [--port 8000] [--udp 9870] [--ctl 9871]
import http from 'http';
import dgram from 'dgram';
import fs from 'fs';
import path from 'path';
import zlib from 'zlib';
import { fileURLToPath } from 'url';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'public');
const i = process.argv.indexOf('--port');
const PORT = i > 0 ? Number(process.argv[i + 1]) : 8000;
const j = process.argv.indexOf('--udp');
const UDP = j > 0 ? Number(process.argv[j + 1]) : 9870;
const k = process.argv.indexOf('--ctl');
const CTL = k > 0 ? Number(process.argv[k + 1]) : 9871;
const REC_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'recordings');
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream', '.bin': 'application/octet-stream', '.mjb': 'application/octet-stream',
  '.png': 'image/png', '.svg': 'image/svg+xml', '.glb': 'model/gltf-binary',
};
const gzCache = new Map();

// ------------------------------------------------------------------ live ball relay
const clients = new Set();
let relayed = 0;
function parseBall(text) {
  const out = [];
  const add = (m) => { if (Array.isArray(m)) m.forEach(add); else if (m && typeof m === 'object') out.push(m); };
  const s = text.trim();
  if (!s) return out;
  try { add(JSON.parse(s)); } catch {
    for (const line of s.split(/\r?\n/)) { try { add(JSON.parse(line)); } catch { /* skip bad line */ } }
  }
  return out;
}
function broadcast(obj) {
  const data = `data: ${JSON.stringify(obj)}\n\n`;
  for (const c of clients) c.write(data);
}
function relay(msgs) {
  if (!msgs.length) return;
  relayed += msgs.length;
  if (rec.stream) {
    const rt = Date.now() / 1000;
    for (const m of msgs) if (m.p || m.type === 'reset') { rec.stream.write(JSON.stringify({ rt, ...m }) + '\n'); rec.n += 1; }
  }
  broadcast(msgs.length === 1 ? msgs[0] : msgs);
}

// ------------------------------------------------------------------ trajectory recording
const rec = { stream: null, file: '', n: 0, events: 0, t0: 0 };
function recStatus() {
  return { type: 'rec', on: !!rec.stream, file: rec.file, n: rec.n, events: rec.events, dur: rec.stream ? Date.now() / 1000 - rec.t0 : 0 };
}
function recStart(name, meta) {
  if (rec.stream) recStop();
  fs.mkdirSync(REC_DIR, { recursive: true });
  const d = new Date();
  const pad = (v) => String(v).padStart(2, '0');
  const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  const safe = String(name || '').replace(/[^\w.-]+/g, '_').slice(0, 40);
  rec.file = `${stamp}${safe ? `_${safe}` : ''}.jsonl`;
  rec.stream = fs.createWriteStream(path.join(REC_DIR, rec.file), { flags: 'a' });
  rec.n = 0; rec.events = 0; rec.t0 = Date.now() / 1000;
  rec.stream.write(JSON.stringify({ type: 'header', file: rec.file, started: d.toISOString(), rt: rec.t0, name: name || '', meta: meta || null }) + '\n');
  console.log(`recording -> ${rec.file}`);
}
function recStop() {
  if (!rec.stream) return;
  rec.stream.write(JSON.stringify({ type: 'footer', rt: Date.now() / 1000, n: rec.n, events: rec.events }) + '\n');
  rec.stream.end();
  console.log(`recording stopped: ${rec.file} (${rec.n} points, ${rec.events} events)`);
  rec.stream = null;
}
setInterval(() => { if (rec.stream) broadcast(recStatus()); }, 1000);
function recList() {
  if (!fs.existsSync(REC_DIR)) return [];
  return fs.readdirSync(REC_DIR).filter((f) => f.endsWith('.jsonl')).map((f) => {
    const st = fs.statSync(path.join(REC_DIR, f));
    return { file: f, size: st.size, mtime: st.mtimeMs, active: f === rec.file && !!rec.stream };
  }).sort((a, b) => b.mtime - a.mtime);
}
function readBody(req, cb) {
  let body = '';
  req.on('data', (c) => { body += c; if (body.length > 1e6) req.destroy(); });
  req.on('end', () => { let o = {}; try { o = body ? JSON.parse(body) : {}; } catch { o = null; } cb(o); });
}
const json = (res, obj, code = 200) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(obj)); };
function handleRec(req, res, url) {
  if (url === '/rec/start' && req.method === 'POST') {
    readBody(req, (o) => { recStart(o && o.name, o && o.meta); const s = recStatus(); broadcast(s); json(res, s); });
    return true;
  }
  if (url === '/rec/stop' && req.method === 'POST') { recStop(); const s = recStatus(); broadcast(s); json(res, { ...s, file: rec.file }); return true; }
  if (url === '/rec/event' && req.method === 'POST') {
    readBody(req, (o) => {
      if (rec.stream && o) { rec.stream.write(JSON.stringify({ type: 'event', rt: Date.now() / 1000, ...o }) + '\n'); rec.events += 1; }
      json(res, { ok: !!rec.stream });
    });
    return true;
  }
  if (url === '/rec/status') { json(res, recStatus()); return true; }
  if (url === '/rec/list') { json(res, recList()); return true; }
  if (url.startsWith('/rec/file/')) {
    const f = path.basename(url.slice('/rec/file/'.length));
    const full = path.join(REC_DIR, f);
    if (!f.endsWith('.jsonl') || !fs.existsSync(full)) { res.writeHead(404); res.end('not found'); return true; }
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8', 'Cache-Control': 'no-cache',
      'Content-Disposition': `attachment; filename="${encodeURIComponent(f)}"`, 'Cross-Origin-Resource-Policy': 'same-origin' });
    fs.createReadStream(full).pipe(res);
    return true;
  }
  return false;
}

// ------------------------------------------------------------------ calibration commands -> ball node
const ctl = dgram.createSocket('udp4');
function handleCalib(req, res, url) {
  if (url === '/calib/cmd' && req.method === 'POST') {
    readBody(req, (o) => {
      if (!o || typeof o !== 'object' || !o.cmd) { json(res, { ok: false, error: 'need {cmd}' }, 400); return; }
      ctl.send(Buffer.from(JSON.stringify(o)), CTL, '127.0.0.1', (e) => json(res, { ok: !e, error: e ? e.message : undefined, ctl: CTL }));
    });
    return true;
  }
  return false;
}
const udp = dgram.createSocket('udp4');
udp.on('message', (buf) => relay(parseBall(buf.toString('utf8'))));
udp.on('error', (e) => console.error(`UDP :${UDP}: ${e.message}`));
udp.bind(UDP, () => console.log(`ball input: UDP :${UDP}  |  HTTP POST /ball  ->  SSE /ball/stream`));

function handleBall(req, res, url) {
  if (url === '/ball/stream') {
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive',
      'Cross-Origin-Resource-Policy': 'same-origin' });
    res.write(': connected\n\n');
    clients.add(res);
    const ka = setInterval(() => res.write(': ka\n\n'), 15000);
    req.on('close', () => { clearInterval(ka); clients.delete(res); });
    return true;
  }
  if (url === '/ball' && req.method === 'POST') {
    let body = '';
    req.on('data', (c) => { body += c; if (body.length > 1e6) req.destroy(); });
    req.on('end', () => {
      const msgs = parseBall(body);
      relay(msgs);
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true, n: msgs.length, clients: clients.size }));
    });
    return true;
  }
  if (url === '/ball/status') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ clients: clients.size, relayed, udp: UDP, ctl: CTL, rec: recStatus() }));
    return true;
  }
  return false;
}

http.createServer((req, res) => {
  let url;
  try { url = decodeURIComponent(new URL(req.url, 'http://x').pathname); }
  catch { res.writeHead(400); res.end('bad request'); return; }  // malformed %-escapes must not kill the server
  if (url.startsWith('/ball') && handleBall(req, res, url)) return;
  if (url.startsWith('/rec/') && handleRec(req, res, url)) return;
  if (url.startsWith('/calib/') && handleCalib(req, res, url)) return;
  let file = path.normalize(path.join(ROOT, url === '/' ? 'index.html' : url));
  if ((file !== ROOT && !file.startsWith(ROOT + path.sep)) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404); res.end('not found'); return;
  }
  const ext = path.extname(file);
  const headers = {
    'Content-Type': TYPES[ext] || 'application/octet-stream',
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
    'Cache-Control': 'no-cache',
  };
  const acceptsGz = /\bgzip\b/.test(req.headers['accept-encoding'] || '');
  const size = fs.statSync(file).size;
  if (acceptsGz && size > 1e6 && ['.mjb', '.bin', '.onnx', '.wasm', '.glb'].includes(ext)) {
    const key = `${file}:${fs.statSync(file).mtimeMs}`;
    if (!gzCache.has(key)) gzCache.set(key, zlib.gzipSync(fs.readFileSync(file), { level: 6 }));
    const gz = gzCache.get(key);
    res.writeHead(200, { ...headers, 'Content-Encoding': 'gzip', 'Content-Length': gz.length, 'X-Raw-Length': size });
    res.end(gz);
    return;
  }
  res.writeHead(200, { ...headers, 'Content-Length': size });
  fs.createReadStream(file).pipe(res);
}).listen(PORT, () => console.log(`G1 vs K1 web demo: http://localhost:${PORT}/   |  K1 goalkeeper only: http://localhost:${PORT}/k1.html`));
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => { recStop(); setTimeout(() => process.exit(0), 100); });
