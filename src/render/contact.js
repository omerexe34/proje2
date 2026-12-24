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
// list: [{ e, y, wheels }] placed copies; y(x): height of the ground there, y(x0, x1): where it bends
export function contact(world, list) {
  const P = [], A = [], B = [], I = []; let n = 0;
  for (const { e, y, wheels } of list) {
    const b = e.model.box, S = wheels ? soles(e.model) : null, cx = e.x + (b.min.x + b.max.x) / 2, cz = e.z + (S ? 0 : (b.min.z + b.max.z) / 2), hx = (b.max.x - b.min.x) / 2 - (wheels ? 0.14 : 0), hz = (b.max.z - b.min.z) / 2 - (wheels ? 0.10 : 0), x0 = cx - hx - SOFT, x1 = cx + hx + SOFT, z0 = cz - hz - SOFT, z1 = cz + hz + SOFT, X = [x0, ...(wheels ? y(x0, x1) : []), x1], m = X.length - 1;
    const row = (z, h) => { const f = n; for (const x of X) { P.push(x, y(x) + h + 0.008, z); A.push(x - cx, z - cz, hx, hz); S ? B.push(e.x + S.a - cx, e.x + S.b - cx, S.z, 1) : B.push(0, 0, 0, 0); n++; } return f; }, band = (a, c) => { for (let i = 0; i < m; i++) I.push(a + i, c + i, a + i + 1, a + i + 1, c + i, c + i + 1); };
    if (wheels && z0 < KERB && z1 > KERB) { const a = row(z0, STEP), c = row(KERB, STEP), d = row(KERB + 0.006, 0), f = row(z1, 0); band(a, c); band(c, d); band(d, f); } else band(row(z0, 0), row(z1, 0));
  }
  if (!n) return null; const g = new THREE.BufferGeometry(), F = (a, k) => new THREE.BufferAttribute(new Float32Array(a), k); g.setAttribute('position', F(P, 3)); g.setAttribute('at', F(A, 4)); g.setAttribute('wheel', F(B, 4)); g.setIndex(I);
  const m = new THREE.ShaderMaterial({ uniforms: U, transparent: true, depthWrite: false, fog: false, toneMapped: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4,
    vertexShader: FOG_V + 'attribute vec4 at, wheel; varying vec4 vP, vW; varying float vF; void main(){ vec3 v = position - cameraPosition; vP = at; vW = wheel; vF = ( 1.0 - fogOf( v ).a ) * ( 1.0 - smoothstep( 55.0, 80.0, length( v ) ) ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }',
    fragmentShader: `varying vec4 vP, vW; varying float vF; void main(){ vec2 q = abs( vP.xy ), d = smoothstep( ${SOFT.toFixed(2)}, -0.30, q - vP.zw ); float a = d.x * d.y * 0.84; vec2 w = vec2( min( abs( vP.x - vW.x ), abs( vP.x - vW.y ) ) / 0.30, ( q.y - vW.z ) / 0.19 );
      a = max( a, vW.w * 0.93 * smoothstep( 1.35, 0.45, length( w ) ) ); gl_FragColor = vec4( 0.0, 0.0, 0.0, a * vF ); }` });
  const o = new THREE.Mesh(g, m); o.name = 'Contact'; o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = 1; const X = list.map((c) => c.e.x).sort((a, b) => a - b);
  world.addUpdater((dt, w) => { const x = w.placer.x; o.visible = X.some((v) => v > x - 12 && v < x + 84); }); return world.addStatic(o);
}
