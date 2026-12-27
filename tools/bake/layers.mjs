// People wear several layers, one closely behind the other: the inside of a sleeve lies 1.2 mm behind its outside, a shirt 1 cm behind the waistcoat. When the page makes its lighter versions
// (kits.js, folks()), each layer moves by up to some centimetres on its own: the dark inside and the layer below stuck out of the clothes as black and white shreds. So, for every person of a file:
//   1. what nobody can see from outside goes away (triangles of which less than a tenth shows, over all directions; of the insides of cloth, less than a fifth),
//   2. so do small rests of a layer that stick out through the cloth over it (a leg through a skirt, a heel through a trouser leg),
//   3. triangles that were seen edge-on when their picture was painted (dark streaks) take the mirrored piece of their neighbour.
//   4. the two sides of a banner lie 1.2 mm apart: they are made light here, both in the same way and so far that the page finds nothing more to take away (else the back came through the front).
//   node tools/bake/layers.mjs assets/models/kit_crowd_uludag.glb … [out=folder] [look]     (the last step of kit_crowd.py; a file that is done is left alone. Then simple.bin has to be made again.)
import fs from 'node:fs'; import path from 'node:path';
import { MeshoptSimplifier as S } from '../../vendor/three/addons/libs/meshopt_simplifier.module.js'; await S.ready;
const SHOW = 0.1, INSIDE = 0.2, SHEET = 0.012, args = process.argv.slice(2), files = args.filter((a) => a.endsWith('.glb')), out = args.find((a) => a.startsWith('out='))?.slice(4), look = args.includes('look');
const TYPE = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }, WIDE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };

// share of each triangle that can be seen from outside, in those directions into which it faces
function exposure(P, I, ppm = 260, yaws = 24, pitches = [-0.2, -0.05, 0.2, 0.45, 0.8]) {
  const n = P.length / 3, T = I.length / 3, seen = new Float64Array(T), could = new Float64Array(T), box = [0, 1, 2].map((k) => { let a = 1e9, b = -1e9; for (let i = k; i < P.length; i += 3) { a = Math.min(a, P[i]); b = Math.max(b, P[i]); } return [a, b]; }), mid = box.map(([a, b]) => (a + b) / 2), R = Math.hypot(...box.map(([a, b]) => b - a)) / 2, W = Math.ceil(2 * R * ppm) + 4, X = new Float32Array(n), Y = new Float32Array(n), Z = new Float32Array(n), zb = new Float32Array(W * W), id = new Int32Array(W * W);
  for (const pitch of pitches) for (let v = 0; v < yaws; v++) {
    const yaw = v / yaws * 2 * Math.PI, c = Math.cos(yaw), s = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch); zb.fill(-1e9); id.fill(-1);
    for (let i = 0; i < n; i++) { const px = P[i * 3] - mid[0], pz = P[i * 3 + 2] - mid[2], y = P[i * 3 + 1] - mid[1], z = -px * s + pz * c; X[i] = W / 2 + (px * c + pz * s) * ppm; Y[i] = W / 2 - (y * cp - z * sp) * ppm; Z[i] = z * cp + y * sp; }
    for (let t = 0; t < T; t++) {
      const a = I[t * 3], b = I[t * 3 + 1], d = I[t * 3 + 2], x0 = X[a], y0 = Y[a], x1 = X[b], y1 = Y[b], x2 = X[d], y2 = Y[d], den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2); if (Math.abs(den) < 1e-9) continue; const front = den < 0; if (front) could[t] -= den / 2;
      for (let y = Math.max(0, Math.ceil(Math.min(y0, y1, y2) - 0.5)), ym = Math.min(W - 1, Math.floor(Math.max(y0, y1, y2) - 0.5)); y <= ym; y++) for (let x = Math.max(0, Math.ceil(Math.min(x0, x1, x2) - 0.5)), xm = Math.min(W - 1, Math.floor(Math.max(x0, x1, x2) - 0.5)); x <= xm; x++) {
        const gx = x + 0.5, gy = y + 0.5, u = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den, w = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / den, q = 1 - u - w; if (u < 0 || w < 0 || q < 0) continue; const z = u * Z[a] + w * Z[b] + q * Z[d], k = y * W + x; if (z > zb[k]) { zb[k] = z; id[k] = front ? t : -1; }
      }
    }
    for (let k = 0; k < id.length; k++) if (id[k] >= 0) seen[id[k]]++;
  }
  return Float32Array.from(seen, (v, t) => (could[t] > 0 ? v / could[t] : 0));
}

function repair(P, C, I, UV, size, told) {      // P metres, C colour bytes, I corners, UV: one list for each way round in which the person stands (same corners, own piece of the picture)
  const T = I.length / 3, pt = (i) => [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]], sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], len = (a) => Math.sqrt(dot(a, a));
  const mid = [], N = [], A = new Float64Array(T); for (let t = 0; t < T; t++) { const [a, b, c] = [0, 1, 2].map((k) => pt(I[t * 3 + k])), n = cross(sub(b, a), sub(c, a)), l = len(n); A[t] = l / 2; N.push(l ? n.map((v) => v / l) : [0, 0, 0]); mid.push([0, 1, 2].map((k) => (a[k] + b[k] + c[k]) / 3)); }
  const cloth = (t) => [0, 1, 2].every((k) => Math.abs(C[I[t * 3 + k] * 4 + 2] / 255 - 0.35) < 0.003);      // (a banner is read from both sides)
  const cell = 0.02, G = new Map(), at = (p) => p.map((v) => Math.floor(v / cell)); mid.forEach((p, t) => { const k = at(p).join(); if (!G.has(k)) G.set(k, []); G.get(k).push(t); });
  // the inside of cloth: just behind another triangle that faces the other way
  const lining = (t) => { const [x, y, z] = at(mid[t]); for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) for (const s of G.get([x + i, y + j, z + k].join()) || []) { if (s === t || dot(N[s], N[t]) > -0.8) continue; const d = sub(mid[t], mid[s]); if (len(d) < 0.004 && dot(d, N[s]) < 0) return true; } return false; };
  const e = exposure(P, I), inner = Uint8Array.from({ length: T }, (_, t) => +(!cloth(t) && lining(t))), keep = Uint8Array.from({ length: T }, (_, t) => +(cloth(t) || e[t] >= (inner[t] ? INSIDE : SHOW)));
  // points at the same place are one point
  const place = new Map(), one = new Int32Array(P.length / 3); for (let i = 0; i < one.length; i++) { const k = pt(i).map((v) => Math.round(v * 4000)).join(); if (!place.has(k)) place.set(k, i); one[i] = place.get(k); }
  const pieces = (use) => { const r = one.map((_, i) => i), f = (i) => { while (r[i] !== i) i = r[i] = r[r[i]]; return i; }; for (let t = 0; t < T; t++) if (use(t)) for (let k = 1; k < 3; k++) r[f(one[I[t * 3 + k]])] = f(one[I[t * 3]]); const L = new Map(); for (let t = 0; t < T; t++) if (use(t)) { const g = f(one[I[t * 3]]); if (!L.has(g)) L.set(g, []); L.get(g).push(t); } return [...L.values()]; }, sum = (L) => L.reduce((s, t) => s + A[t], 0);
  const full = new Float64Array(T); for (const L of pieces(() => true)) { const a = sum(L); for (const t of L) full[t] = a; }
  const hit = (o, d, far, mine, any) => { let best = far, s = -1; for (let t = 0; t < T; t++) { const g = dot(N[t], d); if (!keep[t] || mine.has(t) || (any ? Math.abs(g) < 0.05 : g >= -0.05)) continue; const [a, b, c] = [0, 1, 2].map((k) => pt(I[t * 3 + k])), q = dot(sub(a, o), N[t]) / dot(d, N[t]); if (!(q > 0 && q < best)) continue; const p = o.map((v, k) => v + d[k] * q); if ([[a, b], [b, c], [c, a]].every(([u, w]) => dot(cross(sub(w, u), sub(p, u)), N[t]) >= 0)) { best = q; s = t; } } return s; };
  let out = 0; const names = []; for (const L of pieces((t) => keep[t])) { const a = sum(L); if (a > 0.012 || full[L[0]] < a * 1.5 || L.some(cloth)) continue; const mine = new Set(L); let over = 0, free = 0;
    for (const t of L) { const [p, q, r] = [0, 1, 2].map((k) => pt(I[t * 3 + k])); for (let i = 0; i < 4; i++) for (let j = 0; j < 4 - i; j++) { const x = (i + 1 / 3) / 4, y = (j + 1 / 3) / 4, o = p.map((v, k) => v * (1 - x - y) + q[k] * x + r[k] * y); if (hit(o, N[t], 0.03, mine, true) >= 0) continue; if (hit(o, N[t].map((v) => -v), 0.03, mine) >= 0) over += A[t]; else free += A[t]; } }
    if (over > free) { names.push(`${L.length}t ${(a * 1e4).toFixed(0)}/${(full[L[0]] * 1e4).toFixed(0)} cm2 @${mid[L[0]].map((v) => v.toFixed(2)).join()}`); if (mid[L[0]][1] < 0.75) { for (const t of L) keep[t] = 0; out += L.length; } } }
  // 3. pieces of the picture seen edge-on
  const J = Uint32Array.from(I), fine = (t, uv) => { const [a, b, c] = [0, 1, 2].map((k) => J[t * 3 + k] * 2); return Math.abs((uv[b] - uv[a]) * (uv[c + 1] - uv[a + 1]) - (uv[b + 1] - uv[a + 1]) * (uv[c] - uv[a])) / 2 / 65535 ** 2 * size[0] * size[1] / (A[t] || 1e-9); }, U = UV.map((u) => Array.from(u)), from = [];      // from: which point the new points stand on
  const some = [...Array(T).keys()].filter((t) => keep[t] && A[t] > 1e-4).map((t) => fine(t, U[0])).sort((a, b) => a - b), usual = some[some.length >> 1], E = new Map(), edge = (a, b) => Math.min(one[a], one[b]) + ' ' + Math.max(one[a], one[b]); for (let t = 0; t < T; t++) if (keep[t]) for (let k = 0; k < 3; k++) { const g = edge(I[t * 3 + k], I[t * 3 + (k + 1) % 3]); if (!E.has(g)) E.set(g, []); E.get(g).push(t); }
  let bad = new Set([...Array(T).keys()].filter((t) => keep[t] && !cloth(t) && A[t] > 1e-4 && fine(t, U[0]) < usual * 0.12)); const was = bad.size;
  for (let go = 1; go && bad.size;) { go = 0; const L = []; for (const t of bad) for (let k = 0; k < 3; k++) { const a = I[t * 3 + k], b = I[t * 3 + (k + 1) % 3]; for (const s of E.get(edge(a, b))) if (!bad.has(s) && s !== t && inner[s] === inner[t] && dot(N[s], N[t]) > -0.2) L.push([dot(N[s], N[t]) + len(sub(pt(a), pt(b))) / Math.sqrt(A[t]) * 0.3, t, k, s]); }
    L.sort((a, b) => b[0] - a[0]); for (const [, t, k, s] of L) { if (!bad.has(t)) continue; const a = I[t * 3 + k], b = I[t * 3 + (k + 1) % 3], c = I[t * 3 + (k + 2) % 3], S = [0, 1, 2].map((j) => I[s * 3 + j]), j = S.findIndex((i) => one[i] !== one[a] && one[i] !== one[b]); if (j < 0) continue; const ia = S.findIndex((i) => one[i] === one[a]), ib = S.findIndex((i) => one[i] === one[b]); if (ia < 0 || ib < 0) continue;
      const E0 = sub(pt(b), pt(a)), l = dot(E0, E0), on = (p) => { const d = sub(p, pt(a)), x = dot(d, E0) / l; return [x, len(d.map((v, m) => v - x * E0[m])) / Math.sqrt(l)]; }, [x, h] = on(pt(c)), [x1, h1] = on(pt(S[j])); if (!(h1 > 1e-3)) continue; let f = 1, w; for (; f > 0.05; f *= 0.92) { const q = h * f / h1, wb = 0.5 + (x - 0.5) * f - q * x1; w = [1 - wb - q, wb, q]; if (Math.min(...w) >= 0.03) break; } if (f <= 0.05) continue;
      const va = J[s * 3 + ia], vb = J[s * 3 + ib], vc = J[s * 3 + j], v = P.length / 3 + from.length; from.push(c); U.forEach((u) => { for (let m = 0; m < 2; m++) u.push(Math.round(u[va * 2 + m] * w[0] + u[vb * 2 + m] * w[1] + u[vc * 2 + m] * w[2])); }); J[t * 3 + k] = va; J[t * 3 + (k + 1) % 3] = vb; J[t * 3 + (k + 2) % 3] = v; if (fine(t, U[0]) < usual * 0.05) { J[t * 3 + k] = a; J[t * 3 + (k + 1) % 3] = b; J[t * 3 + (k + 2) % 3] = c; continue; } bad.delete(t); go++; } }
  // 4. both sides of a banner
  const more = [], sides = pieces((t) => cloth(t)).filter((L) => sum(L) > 0.15).map((L) => ({ L, v: [...new Set(L.flatMap((t) => [0, 1, 2].map((k) => I[t * 3 + k])))] }));
  if (sides.length === 2 && sides[0].v.length === sides[1].v.length) {
    const [a, b] = sides, twin = new Map(a.v.map((i) => { let d = 0.004, j = -1; for (const k of b.v) { const q = len(sub(pt(i), pt(k))); if (q < d) { d = q; j = k; } } return [i, j]; })), all = new Set(twin.values());
    if (!all.has(-1) && all.size === a.v.length) { const [Q] = S.simplify(Uint32Array.from(a.L.flatMap((t) => [0, 1, 2].map((k) => I[t * 3 + k]))), P, 3, 0, SHEET, ['ErrorAbsolute']); for (let t = 0; t < Q.length; t += 3) more.push(Q[t], Q[t + 1], Q[t + 2], twin.get(Q[t + 2]), twin.get(Q[t + 1]), twin.get(Q[t])); for (const t of [...a.L, ...b.L]) keep[t] = 0; told.push(`banner ${a.L.length} and ${b.L.length} → twice ${Q.length / 3};`); }
  }
  told.push(`${T} triangles: ${keep.reduce((s, v) => s + v, 0) + more.length / 3} stay (inside of cloth ${inner.reduce((s, v) => s + v, 0)}, of these ${inner.reduce((s, v, t) => s + (v && keep[t]), 0)} stay), ${out} stuck out, ${was - bad.size} of ${was} pieces of picture repaired`); if (look) told.push('  out: ' + names.join(' ; '));
  // points that are still needed, in their order
  const all = P.length / 3 + from.length, use = new Int32Array(all).fill(-1), K = []; for (let t = 0; t < T; t++) if (keep[t]) K.push(J[t * 3], J[t * 3 + 1], J[t * 3 + 2]); K.push(...more); for (const i of K) use[i] = 0; let n = 0; const back = []; for (let i = 0; i < all; i++) if (use[i] === 0) { use[i] = n++; back.push(i < P.length / 3 ? i : from[i - P.length / 3]); }
  return { index: Uint32Array.from(K, (i) => use[i]), point: back, uv: U.map((u) => { const r = new Uint16Array(n * 2); for (let i = 0; i < all; i++) if (use[i] >= 0) { r[use[i] * 2] = u[i * 2]; r[use[i] * 2 + 1] = u[i * 2 + 1]; } return r; }) };
}

function picture(b) {      // size of a WebP picture
  const k = b.toString('latin1', 12, 16), s = b.indexOf('VP8 ', 12, 'latin1'); if (k === 'VP8X') return [1 + b.readUIntLE(24, 3), 1 + b.readUIntLE(27, 3)]; if (k === 'VP8L') { const v = b.readUInt32LE(21); return [1 + (v & 0x3fff), 1 + (v >> 14 & 0x3fff)]; } return [b.readUInt16LE(s + 14) & 0x3fff, b.readUInt16LE(s + 16) & 0x3fff];
}

for (const file of files) {
  const b = fs.readFileSync(file), jn = b.readUInt32LE(12), G = JSON.parse(b.toString('utf8', 20, 20 + jn)), bin = b.subarray(28 + jn), read = (i) => { const a = G.accessors[i], v = G.bufferViews[a.bufferView], Q = TYPE[a.componentType], c = WIDE[a.type], step = v.byteStride || c * Q.BYTES_PER_ELEMENT, at = (v.byteOffset || 0) + (a.byteOffset || 0), r = new Q(a.count * c), d = new DataView(bin.buffer, bin.byteOffset), get = { 1: 'getUint8', 2: Q === Int16Array ? 'getInt16' : 'getUint16', 4: Q === Float32Array ? 'getFloat32' : 'getUint32' }[Q.BYTES_PER_ELEMENT]; for (let k = 0; k < a.count; k++) for (let j = 0; j < c; j++) r[k * c + j] = d[get](at + k * step + j * Q.BYTES_PER_ELEMENT, true); return r; };
  if (G.asset.extras?.layers) { console.log(file, 'is done already'); continue; } G.asset.extras = { ...G.asset.extras, layers: 1 };
  const groups = new Map(), fresh = new Map(); for (const x of G.nodes) if (x.mesh !== undefined && x.extras?.kind === 'crowd') for (const p of G.meshes[x.mesh].primitives) { const k = p.attributes.POSITION + ' ' + p.indices; if (!groups.has(k)) groups.set(k, { x, L: [] }); groups.get(k).L.push(p); }
  console.log(file, `${groups.size} people or groups`);
  for (const { x, L } of groups.values()) {
    const p = L[0], raw = read(p.attributes.POSITION), C = read(p.attributes.COLOR_0), P = Float32Array.from(raw, (v, i) => v / 32767 * x.scale[0] + x.translation[i % 3]), UV = [...new Set(L.map((q) => q.attributes.TEXCOORD_0))], tex = G.textures[G.materials[p.material].pbrMetallicRoughness.baseColorTexture.index], im = G.bufferViews[G.images[tex.source ?? tex.extensions.EXT_texture_webp.source].bufferView], told = [];
    const r = repair(P, C, Uint32Array.from(read(p.indices)), UV.map(read), picture(bin.subarray(im.byteOffset, im.byteOffset + im.byteLength)), told); console.log('  ' + x.name.padEnd(10), told.join('\n'));
    const n = r.point.length, pos = new Int16Array(n * 4), col = new Uint8Array(n * 4); r.point.forEach((i, k) => { for (let j = 0; j < 3; j++) pos[k * 4 + j] = raw[i * 3 + j]; for (let j = 0; j < 4; j++) col[k * 4 + j] = C[i * 4 + j]; });
    const min = [0, 1, 2].map((k) => { let v = 1e9; for (let i = k; i < pos.length; i += 4) v = Math.min(v, pos[i]); return v; }), max = [0, 1, 2].map((k) => { let v = -1e9; for (let i = k; i < pos.length; i += 4) v = Math.max(v, pos[i]); return v; }), a = G.accessors[p.attributes.POSITION]; if (a.min) { a.min = min; a.max = max; }
    fresh.set(p.attributes.POSITION, [pos, n]); fresh.set(p.attributes.COLOR_0, [col, n]); UV.forEach((u, k) => fresh.set(u, [r.uv[k], n])); fresh.set(p.indices, [n < 65536 ? Uint16Array.from(r.index) : r.index, r.index.length]);
  }
  const parts = [], swap = new Map(); for (const [i, [d, n]] of fresh) { const a = G.accessors[i]; a.count = n; swap.set(a.bufferView, d); } let at = 0; G.bufferViews.forEach((v, i) => { const d = swap.get(i), q = d ? Buffer.from(d.buffer, d.byteOffset, d.byteLength) : bin.subarray(v.byteOffset || 0, (v.byteOffset || 0) + v.byteLength), pad = (4 - at % 4) % 4; if (pad) { parts.push(Buffer.alloc(pad)); at += pad; } v.byteOffset = at; v.byteLength = q.length; parts.push(q); at += q.length; }); const tail = (4 - at % 4) % 4; if (tail) { parts.push(Buffer.alloc(tail)); at += tail; } G.buffers[0].byteLength = at;
  let j = Buffer.from(JSON.stringify(G)); j = Buffer.concat([j, Buffer.alloc((4 - j.length % 4) % 4, 32)]); const head = Buffer.alloc(20), h2 = Buffer.alloc(8); head.write('glTF', 0, 'latin1'); head.writeUInt32LE(2, 4); head.writeUInt32LE(28 + j.length + at, 8); head.writeUInt32LE(j.length, 12); head.write('JSON', 16, 'latin1'); h2.writeUInt32LE(at, 0); h2.write('BIN\0', 4, 'latin1');
  const to = out ? path.join(out, path.basename(file)) : file; fs.writeFileSync(to, Buffer.concat([head, j, h2, ...parts])); console.log(`  ${to}: ${b.length} → ${28 + j.length + at} bytes`);
}
