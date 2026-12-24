// What the simplifier makes of the models of the game, worked out beforehand (tools/simple.mjs → assets/models/simple.bin). A phone needed seconds for this work every time a trail was loaded.
// Every piece of work is known by a number made of all that goes into it (points, triangles, limits). A model that has been changed since has another number and is simplified here as before,
// so an old file can make the loading longer but never a model wrong.
//   remember(S) → the simplifier, or one that looks into the file first
// The file: 'SIM1', n, then n lines of six numbers (both halves of the key, begin, bytes, corners, highest point), then the packed triangles.
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { bytes } from '../core/bytes.js';

const FILE = 'assets/models/simple.bin', FLAGS = ['LockBorder', 'Sparse', 'ErrorAbsolute', 'Prune', 'Regularize', 'Permissive'], one = new Float32Array(1), bits = new Int32Array(one.buffer);
export const told = (globalThis.__told = { file: 0, found: 0, made: 0, ms: 0 });          // for "Oyun bilgisi" (src/core/diary.js): entries in the file, taken from it, worked out here, time for both
// Two halves of 32 bits over what is in an array. A mesh is worked on in portions over the same points (lists.js), so what has been read once is remembered as long as the array lives
const read1 = new WeakMap(), mix = (h) => { h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b | 0); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35 | 0); return (h ^ (h >>> 16)) | 0; };
function print(A) {
  const q = read1.get(A); if (q) return q; let a = 0x811c9dc5 | 0, b = 0x1b873593 | 0, c = 0x2f0b4c47 | 0, d = 0x6a09e667 | 0, i = 0; const n = A.byteLength >> 2, W = A.byteOffset & 3 ? new Int32Array(A.slice().buffer, 0, n) : new Int32Array(A.buffer, A.byteOffset, n), R = new Uint8Array(A.buffer, A.byteOffset + n * 4, A.byteLength - n * 4);
  for (const m = n - 3; i < m; i += 4) { a = Math.imul(a ^ W[i], 0x01000193); a ^= a >>> 15; b = Math.imul(b ^ W[i + 1], 0x5bd1e995); b ^= b >>> 13; c = Math.imul(c ^ W[i + 2], 0x1b873593); c ^= c >>> 14; d = Math.imul(d ^ W[i + 3], 0x27d4eb2f); d ^= d >>> 16; }      // (four lanes side by side: a phone works on them at the same time)
  for (; i < n; i++) { a = Math.imul(a ^ W[i], 0x01000193); a ^= a >>> 15; } for (let k = 0; k < R.length; k++) { b = Math.imul(b ^ R[k], 0x5bd1e995); b ^= b >>> 13; }
  const r = [mix(a) ^ Math.imul(mix(b), 0x9e3779b1 | 0), mix(c) ^ Math.imul(mix(d), 0x9e3779b1 | 0) ^ Math.imul(a, 0x2545f491), A.length]; read1.set(A, r); return r;
}
// … and over everything that decides the result
function key(arrays, numbers) {
  const L = []; for (const x of numbers) { one[0] = x; L.push(bits[0]); } for (const A of arrays) if (A) L.push(...print(A)); else L.push(-1); let a = 0x811c9dc5 | 0, b = 0x1b873593 | 0;
  for (const v of L) { a = Math.imul(a ^ v, 0x01000193); a ^= a >>> 15; b = Math.imul((b + v) | 0, 0x9e3779b1 | 0); b ^= b >>> 13; } return [a >>> 0, b >>> 0];
}
const line = (a, b) => a * 2097152 + (b >>> 11);
// The packed form turns triangles (a b c → b c a). What is made of a list depends on the order, so every list starts its triangles with the lowest point, wherever it comes from
const turn = (J) => { for (let j = 0; j < J.length; j += 3) { const a = J[j], b = J[j + 1], c = J[j + 2]; if (b < a && b < c) { J[j] = b; J[j + 1] = c; J[j + 2] = a; } else if (c < a && c < b) { J[j] = c; J[j + 1] = a; J[j + 2] = b; } } return J; };
async function read() {
  const B = await bytes(FILE), H = new Uint32Array(B, 0, 2), n = H[1]; if (H[0] !== 0x314d4953 || B.byteLength < 8 + n * 24) return null;
  const T = new Uint32Array(B, 8, n * 6), at = new Map(), body = 8 + n * 24; for (let i = 0; i < n; i++) at.set(line(T[i * 6], T[i * 6 + 1]), i); await MeshoptDecoder.ready; told.file = n; return { T, at, B, body };
}
// A wall that has a back with the same corners (tools/bake/close.py) is a closed body without any thickness for the simplifier: nothing holds its corners along the wall, half of the wall and the whole roof
// of a house were gone. So front and back are worked on one after the other, each of them an open sheet whose border counts
function sheets(I, P, n, count, work) {
  const at = new Map(), id = new Uint32Array(P.length / n), seen = new Map(), A = [], B = []; for (let i = 0; i < id.length; i++) { const k = `${P[i * n]},${P[i * n + 1]},${P[i * n + 2]}`; let v = at.get(k); if (v === undefined) at.set(k, v = at.size); id[i] = v; }
  for (let t = 0; t < I.length; t += 3) {
    let a = id[I[t]], b = id[I[t + 1]], c = id[I[t + 2]]; if (b < a && b < c) [a, b, c] = [b, c, a]; else if (c < a && c < b) [a, b, c] = [c, a, b];
    const other = `${a},${c},${b}`, q = seen.get(other) || 0; if (q) { seen.set(other, q - 1); B.push(I[t], I[t + 1], I[t + 2]); continue; } const k = `${a},${b},${c}`; seen.set(k, (seen.get(k) || 0) + 1); A.push(I[t], I[t + 1], I[t + 2]);
  }
  if (!B.length) return work(I, count); const part = (L) => work(Uint32Array.from(L), Math.round(count * L.length / I.length / 3) * 3)[0], a = part(A), b = part(B), J = new Uint32Array(a.length + b.length); J.set(a); J.set(b, a.length); return [J];
}
export async function remember(S) {
  if (!S) return S; const note = globalThis.__simple, K = note ? null : await read().catch(() => null);
  const recall = (arrays, numbers, work) => {
    const t = performance.now(), [a, b] = key(arrays, numbers), i = K?.at.get(line(a, b));
    if (i !== undefined && K.T[i * 6] === a && K.T[i * 6 + 1] === b) { const [, , from, bytes, count, top] = K.T.subarray(i * 6, i * 6 + 6); if (count <= arrays[0].length && top < arrays[1].length / numbers[1]) try { const J = new Uint32Array(count); if (count) MeshoptDecoder.decodeIndexBuffer(new Uint8Array(J.buffer), count, 4, new Uint8Array(K.B, K.body + from, bytes)); told.found++; turn(J); told.ms += performance.now() - t; return [J, 0]; } catch { /* a broken file: worked out here */ } }
    told.made++; const r = work(); turn(r[0]); note?.push([a, b, r[0].slice()]); told.ms += performance.now() - t; return r;
  }, code = (F) => (F || []).reduce((s, f) => s | 1 << FLAGS.indexOf(f), 0);
  return {
    supported: true, set useExperimentalFeatures(v) { S.useExperimentalFeatures = v; },
    simplify: (I, P, n, count, err, F) => recall([I, P], [3, n, count, err, code(F)], () => sheets(I, P, n, count, (J, c) => S.simplify(J, P, n, c, err, F))),
    simplifyWithAttributes: (I, P, n, A, m, w, lock, count, err, F) => recall([I, P, A, lock], [4, n, m, count, err, code(F), ...w], () => sheets(I, P, n, count, (J, c) => S.simplifyWithAttributes(J, P, n, A, m, w, lock, c, err, F))),
  };
}
