// Soft dark ground under parked cars and wooden ramps: what stands somewhere takes the light of the sky from the ground beneath it. One mesh, one draw call for the whole trail, a few pixels each.
// The baked light of the streets does not know them well enough (its picture is coarse, and cars may stand elsewhere than on the day it was made)
import * as THREE from 'three';
import { U, FOG_V } from './globals.js';
const SOFT = 0.42, KERB = -4.42, STEP = 0.13;       // width of the soft edge; edge of the pavement and its height

// The road as it is drawn (straight pieces between the points of track.line, street.js): → height at x; with a second x: the places between both where a new piece begins
export function road(T) {
  const L = T.line; if (!L) return (x, to) => (to === undefined ? T.street(x) : []); const at = (x) => { let a = 0, b = L.n; while (b - a > 1) { const m = (a + b) >> 1; if (L.x[m] <= x) a = m; else b = m; } return a; };
  return (x, to) => { let i = at(x); if (to !== undefined) { const c = []; for (i++; i <= L.n && L.x[i] < to; i++) if (L.x[i] > (c.length ? c[c.length - 1] : x) + 1e-3) c.push(L.x[i]); return c; } const w = L.x[i + 1] - L.x[i]; return w > 1e-6 ? L.y[i] + (L.y[i + 1] - L.y[i]) * Math.min(1, Math.max(0, (x - L.x[i]) / w)) : L.y[i]; };
}

// Where the tyres touch the ground (x of both axles, half the track), from the lowest points of the model
export function soles(M) {
  if (M.soles) return M.soles; const X = [[], []], Z = []; for (const p of M.parts) { const a = p.geometry.attributes.position; for (let i = 0; i < a.count; i++) if (a.getY(i) < 0.05) { const x = a.getX(i); X[x > 0 ? 1 : 0].push(x); Z.push(Math.abs(a.getZ(i))); } }
  const mid = (l, d) => (l.length ? (Math.min(...l) + Math.max(...l)) / 2 : d), w = M.w / 2; return (M.soles = { a: mid(X[0], -w * 0.6), b: mid(X[1], w * 0.6), z: mid(Z, M.d * 0.44) });
}
// Where people and posts touch the ground: [x, z, half width, half depth] of everybody in the model (his shoes stand closer together than he and his neighbour), and how tall it is
function shoes(M) {
  if (M.shoes) return M.shoes; const Q = []; for (const p of M.parts) { const a = p.geometry.attributes.position; for (let i = 0; i < a.count; i++) if (a.getY(i) < 0.07) Q.push([a.getX(i), a.getZ(i)]); } Q.sort((a, b) => a[0] - b[0]);
  const G = []; for (const q of Q) { const g = G[G.length - 1]; if (g && q[0] - g[g.length - 1][0] < 0.13) g.push(q); else G.push([q]); }
  return (M.shoes = G.map((g) => { const z = g.map((q) => q[1]), a = g[0][0], b = g[g.length - 1][0], c = Math.min(...z), d = Math.max(...z); return [(a + b) / 2, (c + d) / 2, (b - a) / 2, (d - c) / 2]; }));
}
// list: [{ e, y, wheels }] placed copies; y(x): height of the ground there, y(x0, x1): where it bends
// folk: [{ e, y(x, z) }] people and posts: a soft dark spot under each. sun: [x, z] of the shadow of a thing one metre tall, or null; lit(x): share of sunlight there
export function contact(world, list, folk = [], sun = null, lit = () => 1) {
  const P = [], A = [], B = [], I = []; let n = 0;
  for (const { e, y } of folk) for (const [u, v, hx, hz] of shoes(e.model)) {
    const c = Math.cos(e.rot || 0) * e.scale, s = Math.sin(e.rot || 0) * e.scale, X = e.x + c * u + s * v, Z = e.z - s * u + c * v, post = hx < 0.07, tall = Math.min(e.model.h * e.scale, 1.7), spot = (x, z, ax, az, a, b, soft, k) => {      // (ax, az): the way its length a lies; b across, both half; soft: width of the edge; k: how dark
      const f = n; for (const [p, q] of [[-1, -1], [-1, 1], [1, 1], [1, -1]]) { const l = p * (a + soft), w = q * (b + soft), gx = x + ax * l - az * w, gz = z + az * l + ax * w; P.push(gx, y(gx, gz) + 0.012, gz); A.push(l, w, a, b); B.push(soft, k, 0, 0); n++; } const [p, q] = [[P[f * 3], P[f * 3 + 2]], [P[f * 3 + 3], P[f * 3 + 5]]], r = [P[f * 3 + 6], P[f * 3 + 8]]; if ((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]) < 0) I.push(f, f + 1, f + 2, f, f + 2, f + 3); else I.push(f, f + 2, f + 1, f, f + 3, f + 2); };
    spot(X, Z, 1, 0, Math.max(0.03, hx * 0.8), Math.max(0.03, hz * 0.7), post ? 0.20 : 0.27, post ? 0.85 : 0.80);
    const L = sun ? Math.hypot(sun[0], sun[1]) * tall : 0, w = lit(X); if (L > 0.2 && w > 0.15) { const l = Math.min(L, 3), k = 1 / Math.hypot(sun[0], sun[1]); spot(X + sun[0] * k * l / 2, Z + sun[1] * k * l / 2, sun[0] * k, sun[1] * k, l / 2, post ? 0.02 : 0.09, post ? 0.05 : 0.20, 0.42 * Math.min(1, w)); }
  }
  for (const { e, y, wheels } of list) {
    const b = e.model.box, S = wheels ? soles(e.model) : null, cx = e.x + (b.min.x + b.max.x) / 2, cz = e.z + (S ? 0 : (b.min.z + b.max.z) / 2), hx = (b.max.x - b.min.x) / 2 - (wheels ? 0.14 : 0), hz = (b.max.z - b.min.z) / 2 - (wheels ? 0.10 : 0), x0 = cx - hx - SOFT, x1 = cx + hx + SOFT, z0 = cz - hz - SOFT, z1 = cz + hz + SOFT, X = [x0, ...(wheels ? y(x0, x1) : []), x1], m = X.length - 1;
    const row = (z, h) => { const f = n; for (const x of X) { P.push(x, y(x) + h + 0.008, z); A.push(x - cx, z - cz, hx, hz); S ? B.push(e.x + S.a - cx, e.x + S.b - cx, S.z, 1) : B.push(SOFT, 0.84, 0, 0); n++; } return f; }, band = (a, c) => { for (let i = 0; i < m; i++) I.push(a + i, c + i, a + i + 1, a + i + 1, c + i, c + i + 1); };
    if (wheels && z0 < KERB && z1 > KERB) { const a = row(z0, STEP), c = row(KERB, STEP), d = row(KERB + 0.006, 0), f = row(z1, 0); band(a, c); band(c, d); band(d, f); } else band(row(z0, 0), row(z1, 0));
  }
  if (!n) return null; const g = new THREE.BufferGeometry(), F = (a, k) => new THREE.BufferAttribute(new Float32Array(a), k); g.setAttribute('position', F(P, 3)); g.setAttribute('at', F(A, 4)); g.setAttribute('wheel', F(B, 4)); g.setIndex(I);
  const m = new THREE.ShaderMaterial({ uniforms: U, transparent: true, depthWrite: false, fog: false, toneMapped: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4,
    vertexShader: FOG_V + 'attribute vec4 at, wheel; varying vec4 vP, vW; varying float vF; void main(){ vec3 v = position - cameraPosition; vP = at; vW = wheel; vF = ( 1.0 - fogOf( v ).a ) * ( 1.0 - smoothstep( 55.0, 80.0, length( v ) ) ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }',
    fragmentShader: `varying vec4 vP, vW; varying float vF; void main(){ bool car = vW.w > 0.5; float soft = car ? ${SOFT.toFixed(2)} : vW.x; vec2 q = abs( vP.xy ), d = smoothstep( soft, - 0.71 * soft, q - vP.zw ); float a = d.x * d.y * ( car ? 0.84 : vW.y ); vec2 w = vec2( min( abs( vP.x - vW.x ), abs( vP.x - vW.y ) ) / 0.30, ( q.y - vW.z ) / 0.19 );
      a = max( a, vW.w * 0.93 * smoothstep( 1.35, 0.45, length( w ) ) ); gl_FragColor = vec4( 0.0, 0.0, 0.0, a * vF ); }` });
  const o = new THREE.Mesh(g, m); o.name = 'Contact'; o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = world.biome.paved || 1; const X = [...list, ...folk].map((c) => c.e.x).sort((a, b) => a - b);
  world.addUpdater((dt, w) => { const x = w.placer.x; o.visible = X.some((v) => v > x - 12 && v < x + 84); }); return world.addStatic(o);
}
