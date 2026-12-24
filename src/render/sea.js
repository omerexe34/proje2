// A sheet of moving water: harbour basins and the sea beside a quay. One draw call, no reflections pass. The small waves are a picture (tools/bake/sea_tile.py: slopes in red and green, lace of foam in blue) that is
// looked up at three sizes, each drifting its own way: ripples of a hand's width near the camera, waves of a metre, long ones. That is less work for a pixel than the sixteen cosines that stood here before, and far away the
// picture grows calm by itself. A second, tiny picture is worked out from the level when it is built (shoreMap): what stands in the water, the foam around it and what is mirrored at its foot.
// Far away the sheet fades out, so that the painted sea of the sky picture takes over.
import * as THREE from 'three';
import { U, FOG_V, MOOD, moody } from './globals.js';
const VS = `${FOG_V}
attribute float gust; varying mediump float vG; varying highp vec3 vP; varying vec4 vF; void main() { vG = gust; vP = position; vF = fogOf( position - cameraPosition ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }`;
const FS = `uniform highp float uTime; uniform sampler2D map, shore; uniform vec3 deep, body, sky, high, far, sun, foam, dir; uniform float reach; uniform highp vec4 place; varying mediump float vG; varying highp vec3 vP; varying vec4 vF;
${MOOD}
void main() {
  highp vec3 e = vP - cameraPosition; highp float d = length( e ); highp vec2 p = vP.xz; vec3 v = e / d;
  vec3 a = texture2D( map, vec2( p.x * 0.112 + uTime * 0.034, p.y * 0.112 + uTime * 0.013 ) ).rgb, b = texture2D( map, vec2( dot( p, vec2( 0.236, -0.191 ) ) - uTime * 0.061, dot( p, vec2( 0.191, 0.236 ) ) + uTime * 0.043 ) ).rgb, l = texture2D( map, vec2( dot( p, vec2( 0.0232, 0.0131 ) ) + uTime * 0.0071, dot( p, vec2( -0.0131, 0.0232 ) ) - uTime * 0.0046 ) ).rgb;
  vec2 sa = a.xy - 0.5, sb = b.xy - 0.5, sl = l.xy - 0.5; sb = vec2( dot( sb, vec2( 0.777, 0.629 ) ), dot( sb, vec2( -0.629, 0.777 ) ) ); sl = vec2( dot( sl, vec2( 0.871, -0.492 ) ), dot( sl, vec2( 0.492, 0.871 ) ) );
  float wind = 1.0 + 0.45 * vG; vec2 s = ( sa * 1.20 + sb * 0.45 + sl * 0.75 ) * wind, o = ( sa * 1.70 + sb * 0.26 + sl * 0.50 ) * wind;      // s: what the light is thrown back by; o: the colour of the water itself only follows the larger waves (with the ripples in it the sea looked like rock)
  #ifdef RAIN
    vec3 r = texture2D( map, p * 0.71 + fract( floor( uTime * 11.0 ) * vec2( 0.377, 0.619 ) ) ).rgb; s += ( r.xy - 0.5 ) * 0.55;
  #endif
  vec3 N = vec3( - s.x, 1.0, - s.y ) * inversesqrt( 1.0 + dot( s, s ) ); float n = max( - dot( v, N ), 0.0 ), g = 1.0 - n, up = v.y + 2.0 * n * N.y; g = 0.02 + 0.98 * g * g * g * ( 0.4 + 0.6 * g );
  float lit = dot( o, vec2( 0.62, 0.78 ) ); vec3 c = mix( deep, body, clamp( 0.48 - 2.2 * lit + 0.10 * vG, 0.0, 1.0 ) ); c = mix( c, mix( sky, high, smoothstep( 0.02, 0.80, up ) ), clamp( g, 0.0, 0.9 ) );
  // the foot of the quay, boats: w.rgb = what is mirrored there, w.a = 1 at the hull … 0.5 end of the foam … 0 end of the reflection
  vec4 w = texture2D( shore, ( p - place.xy ) * place.zw + s * 0.010 ); c = mix( c, w.rgb * ( 1.0 - 1.4 * lit ), 0.60 * smoothstep( 0.03, 0.50, w.a ) );
  float k = max( dot( v + 2.0 * n * N, dir ), 0.0 ); k *= k; k *= k; k *= k; float j = k * k; j *= j; j *= j; c += sun * ( ( 0.06 * k + 0.55 * j ) * ( 1.0 - 0.9 * min( w.a, 0.5 ) ) );
  float t = 0.55 * b.b + 0.45 * a.b, q = 1.02 - 0.60 * smoothstep( 0.55, 1.0, w.a ); c = mix( c, foam, 0.78 * smoothstep( 0.66, 1.0, w.a ) * smoothstep( q, q + 0.40, t ) );
  float h = length( e.xz ); c = mix( c, far, smoothstep( reach * 0.25, reach, h ) ); gl_FragColor = vec4( mood( c ) * ( 1.0 - vF.a ) + vF.rgb, 1.0 - smoothstep( reach * 0.35, reach, h ) );
}`;
const col = (h) => { const n = parseInt(h.slice(1), 16); return new THREE.Vector3((n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255); };
const hash = (i, j) => { const v = Math.sin(i * 127.1 + j * 311.7) * 43758.5453; return v - Math.floor(v); }, noise = (x, y) => { const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v); return (hash(i, j) * (1 - a) + hash(i + 1, j) * a) * (1 - b) + (hash(i, j + 1) * (1 - a) + hash(i + 1, j + 1) * a) * b; };
// What stands in the water. items: { p: [[x, z], …] its outline at the waterline (convex), c: '#rrggbb' what one sees of it in the water, foam: metres, shade: metres that the picture of it reaches towards the rider (to smaller
// x), side: metres that it darkens the water all round }. box: { x0, x1, z0, z1 } the part of the sea that is looked at from near, step: metres for a point of the picture
export function shoreMap(items, { x0, x1, z0, z1 }, step = 0.3) {
  const w = Math.ceil((x1 - x0) / step), h = Math.ceil((z1 - z0) / step), D = new Uint8Array(w * h * 4);
  for (const { p: P, c, foam: F = 0.4, shade: S = 0.01, side = 0.01 } of items) {
    const [r, g, b] = [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)), X = P.map((q) => q[0]), Z = P.map((q) => q[1]), m = Math.max(F * 1.6, side), n = P.length, lo = (v, o) => Math.max(0, Math.floor((v - o) / step)), hi = (v, o, n) => Math.min(n, Math.ceil((v - o) / step));
    for (let j = lo(Math.min(...Z) - m, z0), je = hi(Math.max(...Z) + m, z0, h); j < je; j++) {
      const z = z0 + (j + 0.5) * step; let a0 = Infinity, a1 = -Infinity; for (let i = 0; i < n; i++) { const [xa, za] = P[i], [xb, zb] = P[(i + 1) % n]; if (za > z !== zb > z) { const q = xa + (xb - xa) * (z - za) / (zb - za); a0 = Math.min(a0, q); a1 = Math.max(a1, q); } }
      for (let i = lo(Math.min(...X) - Math.max(m, S), x0), ie = hi(Math.max(...X) + m, x0, w); i < ie; i++) {
        const x = x0 + (i + 0.5) * step; let away = Infinity; if (x >= a0 && x <= a1) away = 0; else for (let i = 0; i < n; i++) { const [xa, za] = P[i], [xb, zb] = P[(i + 1) % n], ex = xb - xa, ez = zb - za, t = Math.min(1, Math.max(0, ((x - xa) * ex + (z - za) * ez) / (ex * ex + ez * ez))); away = Math.min(away, Math.hypot(x - xa - ex * t, z - za - ez * t)); }
        const near = 1 - 0.5 * away / (F * (0.5 + noise(x * 0.6, z * 0.6))), v = near > 0.5 ? near : 0.5 * Math.max(0, near * 2, x < a0 ? 1 - (a0 - x) / S : 0, 1 - away / side), k = (j * w + i) * 4; if (v * 255 > D[k + 3]) { D[k] = r; D[k + 1] = g; D[k + 2] = b; D[k + 3] = v * 255; }
      }
    }
  }
  const t = new THREE.DataTexture(D, w, h); t.minFilter = t.magFilter = THREE.LinearFilter; t.generateMipmaps = false; t.needsUpdate = true; t.userData.place = new THREE.Vector4(x0, z0, 1 / (w * step), 1 / (h * step)); return t;
}
const NOTHING = (() => { const t = new THREE.DataTexture(new Uint8Array(4), 1, 1); t.needsUpdate = true; t.userData.place = new THREE.Vector4(0, 0, 0, 0); return t; })();
// The lines of the net: close together (12 m) between a and b, 40 m apart elsewhere
const lines = (x0, x1, a, b) => { const L = [], go = (p, q, s) => { const n = Math.max(1, Math.round((q - p) / s)); for (let i = 0; i < n; i++) L.push(p + (q - p) * i / n); }; a = Math.max(x0, Math.min(x1, a)); b = Math.max(a, Math.min(x1, b)); if (a > x0) go(x0, a, 40); if (b > a) go(a, b, 12); if (x1 > b) go(b, x1, 40); L.push(x1); return L; };
// box: { x0, x1, z0, z1, y } in metres; near: the part that is looked at from close by; colours as they appear on the screen; shore: see shoreMap; glint: where the sun seems to stand for the sparkle on the water
export function sea(world, { x0, x1, z0, z1, y, near = {}, map, shore = null, rain = false, deep = '#0f4a60', body = '#338fa9', sky = '#d3e6ec', high = '#6ea9cb', far = '#5aa3b8', sun = '#fff2d8', foam = '#eef6f5', glint = null, reach = 210 }) {
  const c = (h) => ({ value: col(h) }), g = new THREE.BufferGeometry(), P = [], G = [], I = [], X = lines(x0, x1, near.x0 ?? x0, near.x1 ?? x0), Z = lines(z0, z1, near.z0 ?? z0, near.z1 ?? z0), nx = X.length;
  for (const z of Z) for (const x of X) { P.push(x, y, z); G.push((noise(x / 31 + 7, z / 23 + 3) + 0.5 * noise(x / 13, z / 11 + 9)) * 1.35 - 1); } for (let j = 0; j + 1 < Z.length; j++) for (let i = 0; i + 1 < nx; i++) { const a = j * nx + i, b = a + nx; I.push(a, b, a + 1, a + 1, b, b + 1); }
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('gust', new THREE.Float32BufferAttribute(G, 1)); g.setIndex(I); g.computeBoundingSphere(); const s = shore || NOTHING;
  const m = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, defines: { ...(moody.on && { MOOD: 1 }), ...(rain && { RAIN: 1 }) }, uniforms: { ...U, map: { value: map }, shore: { value: s }, place: { value: s.userData.place }, deep: c(deep), body: c(body), sky: c(sky), high: c(high), far: c(far), sun: c(sun), foam: c(foam), dir: { value: glint || world.sun }, reach: { value: reach } }, fog: false, toneMapped: false, transparent: true, depthWrite: false });
  if (shore) world.shore = shore; const o = new THREE.Mesh(g, m); o.name = 'Sea'; o.matrixAutoUpdate = false; o.renderOrder = 60; return world.addStatic(o);
}
