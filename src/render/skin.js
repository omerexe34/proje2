// Fine structure on all scenery near the camera: sand and trowel marks of plaster, pores and chisel marks of stone, fibres of wood, brush strokes of paint … The baked pictures of the models hold
// 40 to 90 points per metre; a phone shows up to 300 there. Over them lies one small repeating picture for every kind of material (assets/tiles/skin.webp, made by tools/bake/skins.py): only the
// difference from its surroundings, lit from the side of the real sun, so it vanishes in the distance by itself.
//   assets/models/skin.bin (tools/bake/skin.py, bash tools/make.sh skin all) says for every triangle of the kits what it is made of and how its grain runs. When a model is newer than that file, its
//   surfaces get a neutral grain. Without the files, and on the lowest quality level, everything looks as it was baked.
//   const S = await Skins.load(quality); const near = S.dress(geometry, S.of('kit_balat', 'house_a/0', index), sun) → the same model with the attribute aSkin, or null: nothing to lay over it
import * as THREE from 'three';
import { bytes } from '../core/bytes.js';

const SIZE = 512, TILE = 1.28, STEP = 1024;                                  // points and metres of a layer; steps of the attribute per layer
const STRONG = [0.45, 0.7, 1, 1.4], NEW = 10 | 1 << 4;                       // (see tools/bake/skin.py) · what is not in the file: concrete, weak
// How far the edges in the baked picture follow the structure (points of that picture): joints of stone get a broken edge instead of a blurred one, paint and boards stay straight
const WARP = [0, 0.55, 0.75, 0.95, 0.85, 0.75, 0.40, 0.30, 0.18, 0.6, 0.6, 0.3, 0.9, 0.9, 0.9];
// How strong each of the small pictures is by itself (none, plaster, cut stone, rubble, tuff, brick, wood, painted wood, paint, rust, concrete, cloth, bark, earth, leaves)
const FORCE = [0, 0.62, 0.62, 0.85, 0.8, 0.7, 0.85, 0.6, 0.8, 0.9, 0.8, 0.7, 0.95, 0.85, 0.75];
const GRAINY = 1 << 6 | 1 << 7 | 1 << 11 | 1 << 12;                          // wood, painted wood, cloth, bark: the picture may only be mirrored, not turned

const PEOPLE = /crowd|people|man_|woman|boy|girl|picker|player|dancer|group|dayi|teyze|goat|sheep|cow|dog|cat/;                       // (models that are not in the file: nothing on faces and fur)
const fetched = (f, as) => fetch(f).then((r) => (r.ok ? r[as]() : null)).catch(() => null);
let file = null, layers = null; export const SKIN = { uSkin: { value: null }, uSkinAt: { value: new THREE.Vector4(40, 1 / 16, 0.8, 1.5) } };          // uSkinAt: nothing at all beyond this distance, 1 / length of the way to there, sharpness, strength
const read = () => file || (file = bytes('assets/models/skin.bin').then((b) => { const n = new DataView(b).getUint32(0, true); return { head: JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))), runs: new Uint16Array(b, 4 + n) }; }).catch(() => null));
// All layers one below the other in one picture → one texture with layers
const paint = () => layers || (layers = fetched('assets/tiles/skin.webp', 'blob').then(async (f) => {
  if (!f) return null; const i = await createImageBitmap(f), n = Math.floor(i.height / SIZE), c = document.createElement('canvas'), D = new Uint8Array(SIZE * SIZE * n); c.width = SIZE; c.height = SIZE; const g = c.getContext('2d', { willReadFrequently: true });
  for (let k = 0; k < n; k++) { g.drawImage(i, 0, -k * SIZE); const p = g.getImageData(0, 0, SIZE, SIZE).data; for (let q = 0, o = k * SIZE * SIZE, y = SIZE - 1; y >= 0; y--) for (let x = 0; x < SIZE; x++, q += 4) D[o + y * SIZE + x] = p[q]; await new Promise((r) => setTimeout(r)); }          // (row 0 of the picture is its upper edge: v = 1)
  i.close?.(); c.width = c.height = 0; const t = new THREE.DataArrayTexture(D, SIZE, SIZE, n); t.format = THREE.RedFormat; t.type = THREE.UnsignedByteType; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.name = 'skin'; t.needsUpdate = true; return t;
}).catch(() => null));

export const check = (I) => { let h = 0; for (let i = 0; i < I.length; i += 7) h = (Math.imul(h, 31) + I[i]) >>> 0; return h; };

export class Skins {
  static async load(q) { if (!(q.lod > 0.5) || q.skin === false) return null; const [f, t] = await Promise.all([read(), paint()]); if (!t) return null; t.anisotropy = Math.min(q.aniso, 4); SKIN.uSkin.value = t; return new Skins(f); }
  constructor(f) { this.f = f; this.fresh = 0; this.old = 0; this.lost = []; this.ms = 0; this.bytes = 0; }
  // Codes of all triangles; null: nothing is laid over it, undefined: unknown
  of(kit, key, I, points) {
    const e = this.f?.head[kit]?.[key]; if (e ? !e[4] : PEOPLE.test(kit + key)) { this.fresh++; return null; } if (!e || e[0] !== I.length / 3 || e[1] !== points || e[2] !== check(I)) { this.old++; this.lost.push(key); return undefined; } this.fresh++;
    const C = new Uint16Array(e[0]), R = this.f.runs; for (let i = e[3], t = 0, end = e[3] + e[4]; i < end; i++) { const c = R[i * 2], n = R[i * 2 + 1]; C.fill(c, t, t + n); t += n; } return C;
  }
  // g: geometry in metres, C: codes, sun: direction to the sun as it was baked. Corners that belong to two materials are doubled, in g too: simpler versions of g can use the same lists (also())
  dress(g, C, sun) { const t = performance.now(), r = this._dress(g, C, sun); this.ms += performance.now() - t; if (r) this.bytes += r.attributes.aSkin.array.byteLength; return r; }
  _dress(g, C, sun) {
    const I = g.index.array, T = I.length / 3, P0 = g.attributes.position.array, n0 = P0.length / 3, J = new (n0 * 2 < 65536 ? Uint16Array : Uint32Array)(I), own = new Int32Array(n0).fill(-1), twin = new Map(), from = [], code = (t) => (C ? C[t] : NEW);
    // 1. every corner belongs to one material
    let any = false; for (let t = 0; t < T; t++) { const c = code(t), k = c & 63; if (c & 15) any = true; for (let j = t * 3; j < t * 3 + 3; j++) { const v = I[j]; if (own[v] < 0) own[v] = k; else if (own[v] !== k) { const q = v * 64 + k; let w = twin.get(q); if (w === undefined) { w = n0 + from.length; from.push(v); twin.set(q, w); } J[j] = w; } } } if (!any) return null;
    if (from.length) for (const k in g.attributes) { const a = g.attributes[k], s = a.itemSize, A = new a.array.constructor((n0 + from.length) * s); A.set(a.array); for (let i = 0; i < from.length; i++) for (let j = 0; j < s; j++) A[(n0 + i) * s + j] = a.array[from[i] * s + j]; g.setAttribute(k, new THREE.BufferAttribute(A, s, a.normalized)); }
    const P = g.attributes.position.array, n = n0 + from.length, up = new Int32Array(n); for (let i = 0; i < n; i++) up[i] = i; const top = (v) => { while (up[v] !== v) v = up[v] = up[up[v]]; return v; };
    // 2. pieces: what hangs together in the baked picture lies flat there, so it gets one flat picture here too
    for (let i = 0; i < J.length; i += 3) { const a = top(J[i]), b = top(J[i + 1]), c = top(J[i + 2]); if (a !== b) up[a] = b; const d = top(J[i + 1]); if (d !== c) up[d] = c; }
    const S = new Float32Array(n * 8);                                       // per piece: normal, direction of the grain, area, code
    for (let t = 0; t < T; t++) {
      const i = J[t * 3] * 3, j = J[t * 3 + 1] * 3, k = J[t * 3 + 2] * 3, o = top(J[t * 3]) * 8, c = code(t), ax = P[j] - P[i], ay = P[j + 1] - P[i + 1], az = P[j + 2] - P[i + 2], bx = P[k] - P[i], by = P[k + 1] - P[i + 1], bz = P[k + 2] - P[i + 2], x = ay * bz - az * by, y = az * bx - ax * bz, z = ax * by - ay * bx, a = Math.sqrt(x * x + y * y + z * z);
      S[o] += x; S[o + 1] += y; S[o + 2] += z; S[o + 6] += a; S[o + 7] = c & 63; const d = c >> 6; if (d) { let u = (d & 31) - 15, v = (d >> 5) - 15, w = 15 - Math.abs(u) - Math.abs(v); const s = (u * S[o + 3] + v * S[o + 4] + w * S[o + 5] < 0 ? -a : a) / Math.sqrt(u * u + v * v + w * w); S[o + 3] += u * s; S[o + 4] += v * s; S[o + 5] += w * s; }
    }
    // 3. a plane for every piece, turned so that the light in the small picture (from its upper right) comes from the sun, or from the sky above where no sun arrives
    const F = new Float32Array(n * 6), A = new Int16Array(n * 4), done = new Uint8Array(n), h = Math.SQRT1_2;
    for (let v = 0; v < n; v++) {
      const r = top(v), o = r * 8, f = r * 6; if (!done[r]) {
        done[r] = 1; let nx = S[o], ny = S[o + 1], nz = S[o + 2]; const l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1; nx /= l; ny /= l; nz /= l; const lit = nx * sun.x + ny * sun.y + nz * sun.z, dark = lit < 0.04; let sx = dark ? 0 : sun.x, sy = dark ? 1 : sun.y, sz = dark ? 0 : sun.z, q = sx * nx + sy * ny + sz * nz; sx -= q * nx; sy -= q * ny; sz -= q * nz; q = Math.sqrt(sx * sx + sy * sy + sz * sz); if (q < 1e-3) { sx = 1 - nx * nx; sy = -nx * ny; sz = -nx * nz; q = Math.sqrt(sx * sx + sy * sy + sz * sz) || 1; } sx /= q; sy /= q; sz /= q;
        const kind = S[o + 7] & 15; let ux, uy, uz, gx = S[o + 3], gy = S[o + 4], gz = S[o + 5]; q = gx * nx + gy * ny + gz * nz; gx -= q * nx; gy -= q * ny; gz -= q * nz; q = Math.sqrt(gx * gx + gy * gy + gz * gz);
        if (1 << kind & GRAINY && q > 1e-9) { q = (gx * sx + gy * sy + gz * sz < 0 ? -1 : 1) / q; ux = gx * q; uy = gy * q; uz = gz * q; } else { ux = (sx + ny * -sz + nz * sy) * h; uy = (sy + nz * -sx + nx * sz) * h; uz = (sz + nx * -sy + ny * sx) * h; }          // (the sun turned back by 45°)
        let vx = ny * uz - nz * uy, vy = nz * ux - nx * uz, vz = nx * uy - ny * ux; if (vx * sx + vy * sy + vz * sz < 0) { vx = -vx; vy = -vy; vz = -vz; } const p = v * 3; F[f] = ux; F[f + 1] = uy; F[f + 2] = uz; F[f + 3] = vx; F[f + 4] = vy; F[f + 5] = vz;
        // every piece begins somewhere else in the picture: no board looks like the one beside it
        S[o] = Math.floor((P[p] * ux + P[p + 1] * uy + P[p + 2] * uz) / TILE) - ((r * 0.618034) % 1); S[o + 1] = Math.floor((P[p] * vx + P[p + 1] * vy + P[p + 2] * vz) / TILE) - ((r * 0.754878) % 1); S[o + 2] = kind && S[o + 6] > 0.0012 ? Math.round(100 * FORCE[kind] * STRONG[S[o + 7] >> 4 & 3] * (dark ? 0.75 : 1)) : 0; S[o + 3] = Math.max(0, kind - 1); S[o + 4] = Math.round(100 * WARP[kind]);
      }
      const p = v * 3, u = (P[p] * F[f] + P[p + 1] * F[f + 1] + P[p + 2] * F[f + 2]) / TILE - S[o], w = (P[p] * F[f + 3] + P[p + 1] * F[f + 4] + P[p + 2] * F[f + 5]) / TILE - S[o + 1], far = Math.abs(u) > 31 || Math.abs(w) > 31; A[v * 4] = far ? 0 : Math.round(u * STEP); A[v * 4 + 1] = far ? 0 : Math.round(w * STEP); A[v * 4 + 2] = S[o + 3]; A[v * 4 + 3] = far ? 0 : S[o + 2] + 256 * S[o + 4];
    }
    if (from.length) g.setIndex(new THREE.BufferAttribute(n < 65536 && !(J instanceof Uint16Array) ? new Uint16Array(J) : J, 1)); const N = new THREE.BufferGeometry(); for (const k in g.attributes) N.setAttribute(k, g.attributes[k]); N.setAttribute('aSkin', new THREE.BufferAttribute(A, 4)); N.setIndex(g.index); return N;
  }
  // The same structure for a simpler version of a model: other triangles, the same points
  static also(near, far) { const N = new THREE.BufferGeometry(); for (const k in near.attributes) N.setAttribute(k, near.attributes[k]); N.setIndex(far.index); return N; }
}
// The pieces of the shaders in kits.js
export const SKIN_VD = `attribute vec4 aSkin; varying highp vec3 vSkin; varying mediump vec2 vSkinK;`;
export const SKIN_V = `{ float q = floor( aSkin.w / 256.0 ); vSkin = vec3( aSkin.xy / ${STEP.toFixed(1)} + fract( iT.w * vec2( 7.0, 13.0 ) ), aSkin.z ); vSkinK = vec2( aSkin.w - q * 256.0, q * 4.0 ) * 0.01; }      // (every copy begins somewhere else in the picture)`;
export const SKIN_FD = `uniform mediump sampler2DArray uSkin; uniform highp vec4 uSkinAt; varying highp vec3 vSkin; varying mediump vec2 vSkinK;`;
// t: the baked picture, read a little aside as the structure says, with clearer edges (compared with a softer copy of itself, as soft as it takes to see a difference), times the structure.
// How much of it is seen depends on the size of a point of the screen: the structure comes in when a point covers less than four of its own, the clearer edges when it covers less than two of the
// baked picture. So nothing sparkles in the distance, and a small or a tired phone, which draws fewer points, gets less of it
export const SKIN_F = `
    highp vec2 size = vec2( textureSize( map, 0 ) ), mx = dFdx( vUv ) * size, my = dFdy( vUv ) * size, ax = dFdx( vSkin.xy ), ay = dFdy( vSkin.xy ); highp float lod = 0.5 * log2( max( abs( mx.x * my.y - mx.y * my.x ), 1e-6 ) ), dot0 = ${SIZE.toFixed(1)} * sqrt( abs( ax.x * ay.y - ax.y * ay.x ) );
    mediump float nah = clamp( ( uSkinAt.x - 1.0 / gl_FragCoord.w ) * uSkinAt.y, 0.0, 1.0 ), fine = vSkinK.x > 0.0 ? nah * clamp( ( 4.2 - dot0 ) * 0.4, 0.0, 1.0 ) : 0.0, clear = nah * clamp( 1.3 - lod, 0.0, 1.0 ), skin = 0.0;
    if( fine > 0.0 ) skin = ( texture( uSkin, vSkin ).r - 0.5 ) * fine * min( 0.8 + 0.2 * dot0, 1.2 );          // (the chip only reads what is seen: most of the scenery is further away. At the border it counts for nothing)
    #ifdef GRAIN
      clear = 0.9;                                                  // (at every distance, as without the structure: a house must not change where it becomes a simpler one)
    #endif
    mediump vec4 t = texture2D( map, vUv + vec2( skin, skin * 0.7 ) * vSkinK.y / size );
    if( clear > 0.0 ) t.rgb = max( t.rgb + ( t.rgb - textureLod( map, vUv, max( lod + 1.5, 1.6 ) ).rgb ) * uSkinAt.z * clear, t.rgb * 0.45 );
    t.rgb *= max( 1.0 + skin * vSkinK.x * uSkinAt.w, 0.25 );`;
