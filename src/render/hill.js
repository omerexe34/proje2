// The mountain beside a trail: hillside on the left (uphill), slope towards the valley on the right, an earth bank where the trail is cut
// into the hill. Two surfaces are mixed by a weight per corner; the shade of trees and huts lies on the corners as well (`shade`), the
// trail itself gets its finer light from the strip like every street (street.js). Few triangles, no light at run time.
//   const g = hill(world, { a: 'forestfloor', b: 'meadow', bank: 'earthwall', up: (x, d) => …, down: (x, d) => …, mix: (x, z) => 0..1, tint })
//   … place trees with world.put (world.H now knows the hill) …; g.shade()
import * as THREE from 'three';
import { U, FOG_V, SHADOW_V, SHADOW_F } from './globals.js';
import { smoothstep, noise2, lerp, clamp01 } from '../core/math.js';

const VS = /* glsl */`
attribute vec3 vl; varying vec3 vLt; varying vec2 vUv; varying vec4 vFog; varying vec3 vW;
${FOG_V}
${SHADOW_V}
void main() { vUv = uv; vLt = vl; vW = position; vFog = fogOf( position - cameraPosition ); vSh = shadowCoord( position ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }`;
const FS = /* glsl */`
uniform sampler2D ta, tb; uniform vec2 uS; uniform vec3 uTA, uTB; varying vec3 vLt; varying vec2 vUv; varying vec4 vFog; varying vec3 vW;
${SHADOW_F}
void main() {
  vec4 a = texture2D( ta, vUv * uS.x ), b = texture2D( tb, vUv * uS.y ); float w = smoothstep( -0.22, 0.22, vLt.y - 0.5 + ( b.a - a.a ) * 0.5 ); a.rgb *= uTA; b.rgb *= uTB;
  // the same picture once more, much larger and turned, breaks up the repetition
  float big = texture2D( ta, vUv.yx * uS.x * 0.137 ).a; vec4 t = mix( a, b, w ); t.rgb *= 0.78 + 0.44 * big;
  vec3 hs = heroShadow( 1.0 ); float sun = vLt.x * clamp( ( hs.g - uShadowC.g ) / ( 1.0 - uShadowC.g ), 0.0, 1.0 );
  vec3 c = t.rgb * mix( uShadowC.rgb * t.a * 2.0, vec3( 1.0 ), sun ) * vLt.z;
  gl_FragColor = vec4( c * ( 1.0 - vFog.a ) + vFog.rgb, 1.0 );
}`;
const UP = [0, 0.45, 1.1, 2.1, 3.5, 5.4, 7.8, 11, 15, 20, 27, 36, 48, 64], DOWN = [0, 0.5, 1.3, 2.6, 4.6, 7.5, 11.5, 17, 24, 33, 45, 60, 80, 110];

export function hill(world, { a, b, bank = null, up, down, mix = () => 0, zl = -4.6, zr = 2.1, step = 1.5, part = 60, tintA = '#ffffff', tintB = '#ffffff', sizeA = 4, sizeB = 4, sizeBank = 3, beyond = 170 } = {}) {
  const T = world.track, x0 = T.x0 - 40, nx = Math.ceil((T.finishX + beyond - x0) / step), hi = new Float32Array(nx + 1), lo = new Float32Array(nx + 1), mid = new Float32Array(nx + 1), S = (x) => T.street(Math.min(Math.max(x, T.x0), T.finishX + 60)) - 0.13 * Math.max(0, x - T.finishX - 60);
  const raw = new Float32Array(nx + 1); for (let i = 0; i <= nx; i++) { const x = x0 + i * step; raw[i] = S(x); let h = -1e9, l = 1e9; for (let q = -step; q <= step + 0.01; q += step / 5) { const y = S(x + q); h = Math.max(h, y); l = Math.min(l, y); } hi[i] = h; lo[i] = l; }
  // far from the trail the hill follows the trail only roughly
  for (let i = 0, r = Math.round(16 / step); i <= nx; i++) { let s = 0, w = 0; for (let j = -r; j <= r; j++) { const q = i + j, k = 1 - Math.abs(j) / (r + 1), y = q < 0 ? raw[0] - q * 0 : q > nx ? raw[nx] - (q - nx) * step * 0.13 : raw[q]; s += y * k; w += k; } mid[i] = s / w; }
  const at = (A, x) => { const f = Math.max(0, Math.min(nx - 0.001, (x - x0) / step)), i = f | 0; return A[i] + (A[i + 1] - A[i]) * (f - i); };
  const H = (x, z) => { if (z >= zl && z <= zr) return S(x); const left = z < zl, d = left ? zl - z : z - zr, w = smoothstep(0.5, 13, d); return lerp(at(left ? hi : lo, x), at(mid, x), w) + (left ? up(x, d) : -down(x, d)); };
  world.H = (x, z = 0) => H(x, z);

  const group = new THREE.Group(); group.name = 'Hill'; const col = (h) => { const c = new THREE.Color().setHex(parseInt(h.slice(1), 16), THREE.LinearSRGBColorSpace); return new THREE.Vector3(c.r, c.g, c.b); };
  const mat = (A, B, sa, sb, ca, cb) => new THREE.ShaderMaterial({ name: 'hill_' + A, vertexShader: VS, fragmentShader: FS, defines: world.q.soft ? { SOFT: 1 } : {}, uniforms: { ...U, ta: { value: world.tiles.texture(A) }, tb: { value: world.tiles.texture(B) }, uS: { value: new THREE.Vector2(1 / sa, 1 / sb) }, uTA: { value: col(ca) }, uTB: { value: col(cb) } }, fog: false, toneMapped: false });
  const ground = mat(a, b, sizeA, sizeB, tintA, tintB), wall = bank && mat(bank, bank, sizeBank, sizeBank, '#ffffff', '#ffffff'); world.tiles.mats.set('hill', ground); if (wall) world.tiles.mats.set('hill_bank', wall);
  const meshes = [], per = Math.round(part / step), add = (P, T2, L, I, m, xa, xb) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(T2, 2)); g.setAttribute('vl', new THREE.Float32BufferAttribute(L, 3)); g.setIndex(I); const o = new THREE.Mesh(g, m); o.name = m.name; o.matrixAutoUpdate = false; o.frustumCulled = false; o.renderOrder = 3; o.userData = { xa, xb }; group.add(o); meshes.push(o); };
  for (let i0 = 0; i0 < nx; i0 += per) {
    const i1 = Math.min(nx, i0 + per), P = [], V = [], L = [], I = [];
    for (const left of [true, false]) {
      const D = left ? UP : DOWN, base = P.length / 3, n = D.length;
      for (let i = i0; i <= i1; i++) for (let j = 0; j < n; j++) { const x = x0 + i * step, d = D[j], z = left ? zl - d : zr + d, y = H(x, left ? Math.min(z, zl - 1e-4) : Math.max(z, zr + 1e-4)); P.push(x, y, z); V.push(x, -z); L.push(1, mix(x, z), 1); }
      for (let i = 0; i < i1 - i0; i++) for (let j = 0; j < n - 1; j++) { const q = base + i * n + j, r = q + n; if (left) I.push(q, r, q + 1, r, r + 1, q + 1); else I.push(q, q + 1, r, r, q + 1, r + 1); }
    }
    add(P, V, L, I, ground, x0 + i0 * step, x0 + i1 * step);
  }
  if (wall) {                                                          // the bank follows the trail exactly, step by step where it drops
    const P = [], V = [], L = [], I = [], X = []; for (let i = 0; i <= nx; i++) X.push(x0 + i * step); const line = T.line; if (line) for (let i = 0; i <= line.n; i++) X.push(line.x[i]); X.sort((p, q) => p - q);
    let last = null; for (const x of X) { if (last !== null && x - last < 0.05) continue; last = x; const t = H(x, zl - 1e-4), s = S(x) - 0.4, n = P.length / 3; P.push(x, s, zl + 0.16, x, t, zl); V.push(x, s, x, t); L.push(1, 0, 0.9, 1, 0, 1); if (n) I.push(n - 2, n, n - 1, n, n + 1, n - 1); }
    add(P, V, L, I, wall, -1e9, 1e9);
  }
  world.scene.add(group); world.addUpdater((dt, w) => { const x = w.cam.position.x; for (const m of meshes) m.visible = m.userData.xb > x - 14 && m.userData.xa < x + (w.biome.reach || 130) + 90; });

  // Shade: every corner looks towards the sun; trees are cones, everything else that is high enough is a box
  const shade = ({ trees = /^(fir|beech|snag)/, soft = 0.35, floor = 0.0 } = {}) => {
    const s = world.sun, sx = s.x / s.y, sz = s.z / s.y, bins = new Map(); for (const [M, L] of world.placer.lists) { if (M.h < 1.6) continue; const tree = trees.test(M.name); for (const e of L) { const h = M.h * e.scale, o = { x: e.x, z: e.z, y: e.y, h, r: (tree ? Math.max(M.w, M.d) * 0.5 : Math.max(M.w, M.d) * 0.45) * e.scale, tree }; const lo2 = Math.min(o.x, o.x - sx * h) - o.r, hi2 = Math.max(o.x, o.x - sx * h) + o.r; for (let k = Math.floor(lo2 / 8); k <= Math.floor(hi2 / 8); k++) { let l = bins.get(k); if (!l) bins.set(k, l = []); l.push(o); } } }
    const lit = (x, y, z) => { let v = 1, ao = 1; for (const o of bins.get(Math.floor(x / 8)) || []) { const dx = o.x - x, dz = o.z - z, t = (dx * sx + dz * sz) / (sx * sx + sz * sz), q = Math.hypot(dx, dz); if (q < o.r * 1.5) ao = Math.min(ao, 0.62 + 0.38 * q / (o.r * 1.5)); if (t < 0) continue; const hy = y + t - o.y; if (hy < 0 || hy > o.h) continue; const w = Math.hypot(dx - t * sx, dz - t * sz), r = o.tree ? o.r * (1.05 - hy / o.h) : o.r; v *= 1 - smoothstep(r + soft, r - soft, w) * (o.tree ? 0.92 : 1); } return [Math.max(floor, v), ao]; };
    for (const m of meshes) { const p = m.geometry.attributes.position, c = m.geometry.attributes.vl; for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i), z = p.getZ(i), [v, ao] = lit(x, y + 0.1, z), n = noise2(x / 1.7, z / 1.7, 71); c.setX(i, clamp01(v < 0.98 ? v + 0.35 * Math.max(0, n) : v)); c.setZ(i, c.getZ(i) * ao * (1 + 0.08 * noise2(x / 9, z / 9, 72))); } c.needsUpdate = true; }
  };
  return { group, H, shade };
}
