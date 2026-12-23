// Helper of gear_head_field.py: makes meshes light with meshoptimizer (the same library the game uses, vendor/three/addons/libs). node gear_head_light.mjs jobs.json
// A job: { f: path without ending (…p points, …n normals as float32, …f triangles as uint32), tris, w: weight of the normals, err: largest error in mm } → …o triangles
import { readFileSync, writeFileSync } from 'node:fs';
import { MeshoptSimplifier as S } from '../../vendor/three/addons/libs/meshopt_simplifier.module.js';
await S.ready; S.useExperimentalFeatures = true;
const raw = (f, T) => { const b = readFileSync(f); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
for (const j of JSON.parse(readFileSync(process.argv[2]))) {
  const p = raw(j.f + 'p', Float32Array), n = raw(j.f + 'n', Float32Array), f = raw(j.f + 'f', Uint32Array);
  const [o, e] = S.simplifyWithAttributes(f, p, 3, n, 3, [j.w, j.w, j.w], null, j.tris * 3, j.err, ['ErrorAbsolute']); writeFileSync(j.f + 'o', new Uint8Array(o.buffer, o.byteOffset, o.byteLength)); console.log(`  light ${f.length / 3} → ${o.length / 3}, error ${e.toFixed(3)}`);
}
