// A sheet of moving water: harbour basins and the sea beside a quay. One draw call, no reflections pass: sky colour by angle, two layers
// of small waves and the glitter of the sun. Far away it fades out, so that the painted sea of the sky picture takes over.
import * as THREE from 'three';
import { U, FOG_V, MOOD, moody } from './globals.js';
const VS = `${FOG_V}
varying vec3 vP; varying vec4 vF; void main() { vP = position; vF = fogOf( position - cameraPosition ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }`;
const FS = `uniform float uTime; uniform vec3 deep, sky, far, sun, dir; uniform float reach; varying vec3 vP; varying vec4 vF;
${MOOD}
vec2 wave( vec2 p, float t ) { vec2 a = vec2( 0.0 ); a += vec2( 0.8, 0.6 ) * cos( dot( p, vec2( 0.8, 0.6 ) ) + t ); a += vec2( -0.5, 0.86 ) * cos( dot( p, vec2( -0.5, 0.86 ) ) * 1.31 + t * 1.2 ); a += vec2( 0.97, -0.2 ) * cos( dot( p, vec2( 0.97, -0.2 ) ) * 1.73 - t * 0.9 ); a += vec2( -0.2, -0.98 ) * cos( dot( p, vec2( -0.2, -0.98 ) ) * 2.3 + t * 1.6 ); return a; }
void main() {
  vec3 v = vP - cameraPosition; float d = length( v ); v /= d; float n = 1.0 / ( 1.0 + d * 0.030 ); vec2 w = wave( vP.xz * 0.9 + wave( vP.xz * 0.21, uTime * 0.5 ) * 0.7, uTime * 1.3 ) * 0.055 + wave( vP.xz * 3.1, uTime * 2.3 ) * 0.040 * n + wave( vP.xz * 0.23, uTime * 0.6 ) * 0.035;
  vec3 N = normalize( vec3( w.x, 1.0, w.y ) ), R = reflect( v, N ); float f = 0.03 + 0.97 * pow( 1.0 - max( dot( - v, N ), 0.0 ), 4.0 ); vec3 c = mix( deep * ( 0.85 + 2.2 * w.x + 1.2 * w.y ), sky, clamp( f, 0.0, 0.85 ) );
  c += sun * ( pow( max( dot( R, dir ), 0.0 ), 180.0 ) * 0.9 + pow( max( dot( R, dir ), 0.0 ), 24.0 ) * 0.10 ); float h = length( vP.xz - cameraPosition.xz ); c = mix( c, far, smoothstep( reach * 0.25, reach, h ) ); gl_FragColor = vec4( mood( c ) * ( 1.0 - vF.a ) + vF.rgb, 1.0 - smoothstep( reach * 0.35, reach, h ) );
}`;
// box: { x0, x1, z0, z1, y } in metres; colours as they appear on the screen
export function sea(world, { x0, x1, z0, z1, y, deep = '#1d6f86', sky = '#a9d0e2', far = '#5aa3b8', sun = '#fff2d8', reach = 210 }) {
  const c = (h) => { const n = parseInt(h.slice(1), 16); return { value: new THREE.Vector3((n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255) }; }, g = new THREE.BufferGeometry(), P = [], I = [], nx = Math.max(1, Math.round((x1 - x0) / 40)), nz = Math.max(1, Math.round((z1 - z0) / 40));
  for (let j = 0; j <= nz; j++) for (let i = 0; i <= nx; i++) P.push(x0 + (x1 - x0) * i / nx, y, z0 + (z1 - z0) * j / nz); for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) { const a = j * (nx + 1) + i, b = a + nx + 1; I.push(a, b, a + 1, a + 1, b, b + 1); }
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setIndex(I); g.computeBoundingSphere(); const m = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, defines: moody.on ? { MOOD: 1 } : {}, uniforms: { ...U, deep: c(deep), sky: c(sky), far: c(far), sun: c(sun), dir: { value: world.sun }, reach: { value: reach } }, fog: false, toneMapped: false, transparent: true, depthWrite: false });
  const o = new THREE.Mesh(g, m); o.name = 'Sea'; o.matrixAutoUpdate = false; o.renderOrder = 60; return world.addStatic(o);
}
