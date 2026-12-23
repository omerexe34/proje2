// Soft light around lamps, bulbs and neon signs at night: one draw call of small pictures that always face the camera. Their light is laid over the picture like a second exposure (what is
// dark takes all of it, what is bright already hardly any), so that lamps in front of a lit wall or of each other keep their colour and do not burn the wall and the shop signs to white fog.
// Kits list their lights as [x, into the picture, up, radius, colour] in `glow`, street lamps as [x, into the picture, up] in `lamp`.
import * as THREE from 'three';
import { U, FOG_V } from './globals.js';
export function lightsOf(m) { return [...(m.glow || []).map(([x, a, u, r, c]) => [x, u, -a, r, c]), ...(m.lamp || []).map((l) => [l[0], l[2], -l[1], 0.75, l[3] || '#ffc583'])]; }
export function halos(world, gain = 1) {
  const A = [], C = []; for (const L of world.placer.lists.values()) for (const e of L) for (const [x, y, z, r, c] of lightsOf(e.model)) { const m = e.m, n = parseInt(c.slice(1), 16); A.push(m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7], m[8] * x + m[9] * y + m[10] * z + m[11], r * 2.6 * e.scale); C.push((n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255); }
  if (!A.length) return null; 
  // Four corners each, in the order of the way: only the lamps between the camera and 150 m ahead are worked out. Before, all 5 000 of a trail were, in every picture, and most of them for nothing
  const n = A.length / 4, O = Array.from({ length: n }, (_, i) => i).sort((p, q) => A[p * 4] - A[q * 4]), X = new Float32Array(n), Q = new Int8Array(n * 16), P = new Float32Array(n * 16), K = new Uint8Array(n * 16), I = new (n > 16383 ? Uint32Array : Uint16Array)(n * 6);
  O.forEach((o, i) => { X[i] = A[o * 4]; for (let k = 0; k < 4; k++) { const v = (i * 4 + k) * 4; Q[v] = k === 1 || k === 2 ? 1 : -1; Q[v + 1] = k > 1 ? 1 : -1; for (let j = 0; j < 4; j++) P[v + j] = A[o * 4 + j]; for (let j = 0; j < 3; j++) K[v + j] = Math.round(C[o * 3 + j] * 255); } [0, 1, 2, 0, 2, 3].forEach((q, j) => (I[i * 6 + j] = i * 4 + q)); });
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(Q, 4)); g.setAttribute('at', new THREE.BufferAttribute(P, 4)); g.setAttribute('col', new THREE.BufferAttribute(K, 4, true)); g.setIndex(new THREE.BufferAttribute(I, 1));
  const m = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcColorFactor, fog: false, toneMapped: false, uniforms: { ...U, gain: { value: gain } },
    vertexShader: `${FOG_V} attribute vec4 at; attribute vec3 col; uniform float gain; varying vec2 vQ; varying vec3 vC;
      void main() { vec3 v = at.xyz - cameraPosition; float d = length( v ); vC = col * gain * ( 1.0 - fogOf( v ).a ) * ( 0.18 + 0.82 * smoothstep( 4.0, 16.0, d ) ) * smoothstep( 0.5, 2.5, d ) * ( 1.0 - smoothstep( 90.0, 150.0, d ) ); vec4 p = viewMatrix * vec4( at.xyz - v / d * min( 0.35, d * 0.5 ), 1.0 ); float b = max( vC.r, max( vC.g, vC.b ) ); vQ = position.xy * ( 1.0 - min( 0.107 / sqrt( max( b, 0.004 ) ), 1.0 ) ); p.xy += vQ * at.w;      // (only as large as one can see it)
      gl_Position = vC.r + vC.g + vC.b > 0.004 ? projectionMatrix * p : vec4( 2.0, 2.0, 2.0, 1.0 ); }`,
    fragmentShader: 'varying vec2 vQ; varying vec3 vC; void main() { float r = length( vQ ), k = max( 0.0, 1.0 - r ); if( k <= 0.0 ) discard; gl_FragColor = vec4( vC * sqrt( vC ) * ( k * k * k * 0.50 + pow( k, 9.0 ) * 0.55 ), 1.0 ); }' });
  const o = new THREE.Mesh(g, m); o.name = 'Halos'; o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = 70;
  // Looking along the way nothing behind the camera can be seen; looking sideways or back (a fall, the finish) both sides count
  o.onBeforeRender = (r, sc, cam) => { const e = cam.matrixWorld.elements, x = e[12], to = -e[8], i = Math.min(n - 1, after(X, to > 0.6 ? x - 4 : x - 152)), j = after(X, to < -0.6 ? x + 4 : x + 152); g.setDrawRange(i * 6, Math.max(1, j - i) * 6); };
  return world.addStatic(o);
}
// First place in a rising list whose value is above v
function after(S, v) { let a = 0, b = S.length; while (a < b) { const m = (a + b) >> 1; if (S[m] > v) b = m; else a = m + 1; } return a; }
