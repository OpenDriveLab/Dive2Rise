// Copy the browser runtime files out of node_modules into public/vendor (the page is static).
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const NM = path.join(ROOT, 'node_modules');
const V = path.join(ROOT, 'public', 'vendor');
const copy = (src, dst) => { fs.mkdirSync(path.dirname(dst), { recursive: true }); fs.copyFileSync(src, dst); };
for (const f of ['mujoco.js', 'mujoco.wasm']) copy(path.join(NM, '@mujoco/mujoco', f), path.join(V, 'mujoco', f));
for (const f of ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs']) copy(path.join(NM, 'onnxruntime-web/dist', f), path.join(V, 'ort', f));
copy(path.join(NM, 'three/build/three.module.js'), path.join(V, 'three/three.module.js'));
copy(path.join(NM, 'three/examples/jsm/controls/OrbitControls.js'), path.join(V, 'three/addons/controls/OrbitControls.js'));
copy(path.join(NM, 'three/examples/jsm/loaders/GLTFLoader.js'), path.join(V, 'three/addons/loaders/GLTFLoader.js'));   // HKU pitch
copy(path.join(NM, 'three/examples/jsm/utils/BufferGeometryUtils.js'), path.join(V, 'three/addons/utils/BufferGeometryUtils.js'));
console.log('vendored into', V);
