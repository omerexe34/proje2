// Helper of kit_mardin_slim.py: takes away points of a net as long as no wall moves by more than the given distance.
//   node kit_mardin_slim.mjs in.bin out.bin      in: numbers of points and jobs, points (float32 x 3), per job: count, error, flags, corners (uint32) · out: per job: count, corners
import fs from 'node:fs'; import { MeshoptSimplifier as S } from '../../vendor/three/addons/libs/meshopt_simplifier.module.js';
await S.ready; const [src, dst] = process.argv.slice(2), b = fs.readFileSync(src), u = new Uint32Array(b.buffer, b.byteOffset, b.length >> 2), f = new Float32Array(b.buffer, b.byteOffset, b.length >> 2), n = u[0], out = []; const P = f.slice(2, 2 + n * 3); let at = 2 + n * 3;
for (let j = 0; j < u[1]; j++) { const c = u[at], err = f[at + 1], lock = u[at + 2]; const I = u.slice(at + 3, at + 3 + c); at += 3 + c; const [J] = S.simplify(I, P, 3, 0, err, ['ErrorAbsolute', ...(lock & 1 ? ['LockBorder'] : []), ...(lock & 2 ? ['Prune'] : [])]); out.push(new Uint32Array([J.length]), J); }
fs.writeFileSync(dst, Buffer.concat(out.map((a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength))));
