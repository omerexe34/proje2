// Soft light around lamps, bulbs and neon signs at night: one draw call of small pictures that always face the camera. Their light is laid over the picture like a second exposure (what is
// dark takes all of it, what is bright already hardly any), so that lamps in front of a lit wall or of each other keep their colour and do not burn the wall and the shop signs to white fog.
// Kits list their lights as [x, into the picture, up, radius, colour] in `glow`, street lamps as [x, into the picture, up] in `lamp`.
import * as THREE from 'three';
import { U, FOG_V } from './globals.js';
export function lightsOf(m) { return [...(m.glow || []).map(([x, a, u, r, c]) => [x, u, -a, r, c]), ...(m.lamp || []).map((l) => [l[0], l[2], -l[1], 0.75, l[3] || '#ffc583'])]; }
export function halos(world, gain = 1) {
  const A = [], C = []; for (const L of world.placer.lists.values()) for (const e of L) for (const [x, y, z, r, c] of lightsOf(e.model)) { const m = e.m, n = parseInt(c.slice(1), 16); A.push(m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7], m[8] * x + m[9] * y + m[10] * z + m[11], r * 2.6 * e.scale); C.push((n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255); }
  if (!A.length) return null; const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.setAttribute('at', new THREE.InstancedBufferAttribute(new Float32Array(A), 4)); g.setAttribute('col', new THREE.InstancedBufferAttribute(new Float32Array(C), 3)); g.instanceCount = A.length / 4;
  const m = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcColorFactor, fog: false, toneMapped: false, uniforms: { ...U, gain: { value: gain } },
    vertexShader: `${FOG_V} attribute vec4 at; attribute vec3 col; uniform float gain; varying vec2 vQ; varying vec3 vC;
      void main() { vec3 v = at.xyz - cameraPosition; float d = length( v ); vC = col * gain * ( 1.0 - fogOf( v ).a ) * ( 0.18 + 0.82 * smoothstep( 4.0, 16.0, d ) ) * smoothstep( 0.5, 2.5, d ) * ( 1.0 - smoothstep( 90.0, 150.0, d ) ); vec4 p = viewMatrix * vec4( at.xyz - v / d * min( 0.35, d * 0.5 ), 1.0 ); float b = max( vC.r, max( vC.g, vC.b ) ); vQ = position.xy * ( 1.0 - min( 0.107 / sqrt( max( b, 0.004 ) ), 1.0 ) ); p.xy += vQ * at.w;      // (only as large as one can see it)
      gl_Position = vC.r + vC.g + vC.b > 0.004 ? projectionMatrix * p : vec4( 2.0, 2.0, 2.0, 1.0 ); }`,
    fragmentShader: 'varying vec2 vQ; varying vec3 vC; void main() { float r = length( vQ ), k = max( 0.0, 1.0 - r ); if( k <= 0.0 ) discard; gl_FragColor = vec4( vC * sqrt( vC ) * ( k * k * k * 0.50 + pow( k, 9.0 ) * 0.55 ), 1.0 ); }' });
  const o = new THREE.Mesh(g, m); o.name = 'Halos'; o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = 70; return world.addStatic(o);
}
