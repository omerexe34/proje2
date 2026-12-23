// Thins out a mesh for rider_a_top.py: node rider_a_slim.mjs in.bin out.bin
// in: int32 [vertices, attributes per vertex, index count, target index count], float32 [error limit, …], positions, attributes (already weighted), uint32 indices, uint8 locks. out: uint32 indices.
import fs from 'node:fs';
import { MeshoptSimplifier as S } from '../../vendor/three/addons/libs/meshopt_simplifier.module.js';
await S.ready; S.useExperimentalFeatures = true; const [, , src, dst] = process.argv, b = fs.readFileSync(src), buf = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), [n, k, m, want] = new Int32Array(buf, 0, 4), [limit] = new Float32Array(buf, 16, 1);
let o = 20; const P = new Float32Array(buf.slice(o, (o += n * 12))), A = new Float32Array(buf.slice(o, (o += n * k * 4))), I = new Uint32Array(buf.slice(o, (o += m * 4))), L = new Uint8Array(buf.slice(o, o + n));
const [R, e] = S.simplifyWithAttributes(I, P, 3, A, k, new Array(k).fill(1), L, want, limit, ['ErrorAbsolute', 'Regularize']); fs.writeFileSync(dst, Buffer.from(R.buffer, R.byteOffset, R.byteLength)); console.log(R.length / 3, 'triangles, error', (e * 1000).toFixed(2), 'mm');
