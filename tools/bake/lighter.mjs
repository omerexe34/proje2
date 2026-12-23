// Helper of lighter.py: takes triangles out of meshes, coarser where nobody comes near.  node lighter.mjs jobs.json data.bin out.bin
// jobs: [{ n: points, t: triangles, p, uv, i, tol: where each list begins in data.bin (32-bit steps), steps: [metres …] }]. tol: how far (m) each point may move at the most
import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url)), { MeshoptSimplifier: S } = await import(path.join(here, '../../vendor/three/addons/libs/meshopt_simplifier.module.js')); await S.ready;
const [,, jobs, data, out] = process.argv, J = JSON.parse(fs.readFileSync(jobs)), b = fs.readFileSync(data), F = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), U = new Uint32Array(F.buffer), R = [], n = [];
for (const j of J) {
  let I = U.slice(j.i, j.i + j.t * 3); const P = F.slice(j.p, j.p + j.n * 3), T = F.slice(j.uv, j.uv + j.n * 2), tol = F.slice(j.tol, j.tol + j.n), lock = new Uint8Array(j.n);
  // step by step: first everything that may move a little, last only what may move a lot; the points of finer parts stay where they are, so no crack opens at the border
  for (const e of j.steps) { for (let k = 0; k < j.n; k++) lock[k] = tol[k] < e * 0.999 ? 1 : 0; const w = j.uvw * Math.min(1, 0.012 / e), [q] = S.simplifyWithAttributes(I, P, 3, T, 2, [w, w], lock, 0, e, ['ErrorAbsolute']); if (q.length) I = q; }
  n.push(I.length / 3); R.push(Buffer.from(I.buffer, I.byteOffset, I.byteLength));
}
fs.writeFileSync(out, Buffer.concat(R)); console.log(JSON.stringify(n));
