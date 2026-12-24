// What the bike mirrors, and how its paint, metal and rubber answer to light. Rider and clothes keep the light of three.js; the bike has its own, which is
// shorter and shows more: one read of a small cube of surroundings whose smaller sizes are softer and softer copies (metal, satin paint, the flakes under the
// varnish) and one sharp read for the varnish. While riding the sharp one comes from a long picture of the street, unrolled around the way: down, houses on
// the left, sky, houses on the right, down again. It runs past with the bike, so gables, windows and the horizon travel along the tubes.
import * as THREE from 'three';
import { patch } from './globals.js';
import { soilShade } from './mud.js';
import { rng } from '../core/math.js';

const PI = Math.PI, clamp01 = (v) => Math.min(1, Math.max(0, v)), mix = (a, b, k) => a + (b - a) * k;
const dark = () => { const t = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1); t.needsUpdate = true; return t; };
const TOP = 4, WAY = 40, HOUSES = 6, BESIDE = HOUSES / WAY;                                    // brightest light in the street picture, its length in metres, distance of the houses / length
// Shared by everything on the bike. uEnvP: sharp picture of the street on (1) or the cube itself (0), brightest light in it, first soft size of the cube, strength of the varnish.
// uMid: middle of the bike (while riding from the rider's place) and 1 / distance of what it mirrors: houses and lamps are near, so even a flat plate does not mirror one single point
// uAmb: light from the six sides (+x -x +y -y +z -z). uGlow: how far the sun shines around itself, and its own small mirror image (a room has its lamps in the cube already)
export const SHINE = { uEnvC: { value: null }, uEnvS: { value: dark() }, uEnvP: { value: new THREE.Vector4(0, TOP, 0, 1) }, uAmb: { value: Array.from({ length: 6 }, () => new THREE.Vector3(0.6, 0.65, 0.7)) }, uGlow: { value: new THREE.Vector2(0.05, 1) }, uMid: { value: new THREE.Vector4(0, 0.7, 0, 1 / HOUSES) } };

// ---- surroundings ------------------------------------------------------------------------------------------------------------
const FACES = `vec3 faceDir( int f, vec2 p ) { return normalize( f == 0 ? vec3( 1.0, - p.y, - p.x ) : f == 1 ? vec3( - 1.0, - p.y, p.x ) : f == 2 ? vec3( p.x, 1.0, p.y ) : f == 3 ? vec3( p.x, - 1.0, - p.y ) : f == 4 ? vec3( p.x, - p.y, 1.0 ) : vec3( - p.x, - p.y, - 1.0 ) ); }`;
const tri = () => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3)); return g; };
// How far (radians) every size of the cube is blurred against the one before; the matching roughness is in lodOf() below
const SOFT = [0.032, 0.085, 0.18, 0.36, 0.62];
// body: GLSL with `vec3 seen( vec3 d )`, the light from direction d
export function mirrorCube(renderer, size, body, uniforms) {
  const levels = Math.log2(size) - 1, rt = new THREE.WebGLCubeRenderTarget(size, { type: THREE.HalfFloatType, magFilter: THREE.LinearFilter, minFilter: THREE.LinearMipmapLinearFilter, generateMipmaps: false, depthBuffer: false, colorSpace: THREE.LinearSRGBColorSpace }); for (let i = 0; i < levels; i++) rt.texture.mipmaps.push({}); rt.texture.userData.lod = Math.log2(size / 128);
  const vertexShader = 'varying vec2 vP; void main() { vP = position.xy; gl_Position = vec4( position.xy, 0.0, 1.0 ); }', face = { value: 0 }, set = { depthTest: false, depthWrite: false, fog: false, toneMapped: false };
  const first = new THREE.ShaderMaterial({ ...set, vertexShader, uniforms: { ...uniforms, face }, fragmentShader: `varying vec2 vP; uniform int face; ${FACES}\n${body}\nvoid main() { gl_FragColor = vec4( seen( faceDir( face, vP ) ), 1.0 ); }` });
  const from = { value: null }, lod = { value: 0 }, wide = { value: 0 }, soft = new THREE.ShaderMaterial({ ...set, vertexShader, uniforms: { from, lod, wide, face }, fragmentShader: `varying vec2 vP; uniform int face; uniform samplerCube from; uniform float lod, wide; ${FACES}
    void main() { vec3 n = faceDir( face, vP ), t = normalize( cross( abs( n.y ) < 0.9 ? vec3( 0.0, 1.0, 0.0 ) : vec3( 1.0, 0.0, 0.0 ), n ) ), b = cross( n, t ), c = vec3( 0.0 ); float s = 0.0;
      for ( int i = 0; i < 40; i ++ ) { float r = sqrt( ( float( i ) + 0.5 ) / 40.0 ) * 2.2, a = float( i ) * 2.39996, w = exp( - 0.5 * r * r ); c += textureLod( from, n + ( t * cos( a ) + b * sin( a ) ) * tan( min( r * wide, 1.35 ) ), lod ).rgb * w; s += w; } gl_FragColor = vec4( c / s, 1.0 ); }` });
  // the softer copies are read from a second cube of half the size: a picture cannot be read and written at once
  const scene = new THREE.Scene(), o = new THREE.Mesh(tri(), first), cam = new THREE.Camera(), old = renderer.getRenderTarget(), clear = renderer.autoClear; o.frustumCulled = false; scene.add(o); renderer.autoClear = false;
  const draw = (t, m, level, n) => { o.material = m; t.viewport.set(0, 0, n, n); t.scissor.set(0, 0, n, n); for (let f = 0; f < 6; f++) { face.value = f; m.uniformsNeedUpdate = true; renderer.setRenderTarget(t, f, level); renderer.render(scene, cam); } };
  const half = new THREE.WebGLCubeRenderTarget(size, { type: THREE.HalfFloatType, magFilter: THREE.LinearFilter, minFilter: THREE.LinearFilter, generateMipmaps: false, depthBuffer: false, colorSpace: THREE.LinearSRGBColorSpace }), tmp = [half];
  draw(rt, first, 0, size); let last = half; draw(half, first, 0, size);
  const skip = Math.log2(size / 128); for (let i = 1; i < levels; i++) { const n = size >> i, k = i - 1 - skip; from.value = last.texture; wide.value = k < 0 ? 0.5 * PI / 2 / n : SOFT[Math.min(k, SOFT.length - 1)]; lod.value = 0; draw(rt, soft, i, n); if (i < levels - 1) { last = new THREE.WebGLCubeRenderTarget(n, { type: THREE.HalfFloatType, magFilter: THREE.LinearFilter, minFilter: THREE.LinearFilter, generateMipmaps: false, depthBuffer: false, colorSpace: THREE.LinearSRGBColorSpace }); tmp.push(last); draw(last, soft, 0, n); } }
  renderer.setRenderTarget(old); renderer.autoClear = clear; for (const t of tmp) t.dispose(); first.dispose(); soft.dispose(); o.geometry.dispose(); return rt;
}

// The street as one long picture for the light of a map (look.js): sky with clouds, what stands left and right, the ground
const KIND = { liman: 'port', uludag: 'wood' };
export function streetPicture(L, W = 1024, H = 256) {
  const c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d'), r = rng(41), enc = (v) => { v = clamp01(v / TOP); return Math.round(255 * (v < 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055)); }, css = (q, k = 1, a = 1) => `rgba(${enc(q[0] * k)},${enc(q[1] * k)},${enc(q[2] * k)},${a})`, rgb = (q) => [q.r, q.g, q.b];
  const zen = rgb(L.zen), mid = rgb(L.mid), hor = rgb(L.hor), sun = rgb(L.sun).map((v) => v * L.power / PI), amb = rgb(L.amb), street = rgb(L.street), wall = rgb(L.wall), m3 = (a, b, k) => a.map((v, i) => mix(v, b[i], k)), mul = (a, b) => a.map((v, i) => v * b[i]), night = L.night;
  const row = (left, s) => (left ? 0.25 + 0.25 * s : 0.75 - 0.25 * s) * H, high = (y, w) => (y - 0.7) / Math.hypot(y - 0.7, w), px = (x) => x / WAY * W, lit = (alb, e) => mul(alb, amb.map((a, i) => 0.62 * a + sun[i] * e + 0.10 * sun[i]));
  for (let y = 0; y < H; y++) {                                            // sky and ground, row by row
    const v = (y + 0.5) / H, left = v < 0.5, s = left ? (v - 0.25) * 4 : (0.75 - v) * 4; let q;
    if (s > 0) q = (s < 0.3 ? m3(hor, mid, (s / 0.3) ** 0.7) : m3(mid, zen, ((s - 0.3) / 0.7) ** 0.8)).map((a) => a * (1.32 - 0.52 * Math.sqrt(s))); else { const near = clamp01(-s * 1.6), e = Math.max(0.15, L.dir.y); q = lit(street, e * (left ? 0.55 : 0.9)).map((a) => a * mix(0.95, 0.5, near)); }
    g.fillStyle = css(q); g.fillRect(0, y, W, 1);
  }
  const box = (left, x0, x1, y0, y1, w, q, k = 1, a = 1) => { const a0 = row(left, high(y0, w)), a1 = row(left, high(y1, w)), t = Math.min(a0, a1), h = Math.abs(a1 - a0); g.fillStyle = css(q, k, a); for (const d of [0, W, -W]) if (px(x1) + d > 0 && px(x0) + d < W) g.fillRect(px(x0) + d, t, px(x1 - x0), Math.max(h, 0.6)); };
  const soft = (x, y, rx, ry, q, k, a) => { for (const d of [0, W, -W]) { if (x + d < -rx || x + d > W + rx) continue; g.save(); g.translate(x + d, y); g.scale(rx, ry); const f = g.createRadialGradient(0, 0, 0, 0, 0, 1); f.addColorStop(0, css(q, k, a)); f.addColorStop(0.55, css(q, k, a * 0.6)); f.addColorStop(1, css(q, k, 0)); g.fillStyle = f; g.fillRect(-1, -1, 2, 2); g.restore(); } };
  if (!night) for (let i = 0; i < 26; i++) { const x = r() * W, y = H * (0.5 + (r() - 0.5) * 0.36), n = r.range(24, 70); for (let j = 0; j < 7; j++) soft(x + r.gauss() * n * 0.6, y + r.gauss() * 5, n * r.range(0.4, 0.9), r.range(4, 11), [1, 0.985, 0.96], r.range(1.5, 2.6), 0.5); }
  else for (let i = 0; i < 14; i++) soft(r() * W, H * (0.5 + (r() - 0.5) * 0.3), r.range(60, 150), r.range(8, 20), mid, 1.6, 0.5);
  const kind = KIND[L.name] || 'town', eL = Math.max(0, L.dir.z), eR = Math.max(0, -L.dir.z), glass = m3(mid, zen, 0.4);
  // patches of light and shade, kerb and stones on the ground
  for (const left of [true, false]) { for (let x = 0; x < WAY; x += r.range(1.2, 3.4)) { const w = r.range(0.5, 1.8); box(left, x, x + w, 0, r.range(-0.4, 0.02), left ? r.range(1.2, 4) : r.range(1.2, 5), street, (night ? 0.25 : 0.5) * r.range(0.4, 1.5), 0.5); } box(left, 0, WAY, 0.0, 0.14, 4.4, street, night ? 0.5 : 1.25); }
  if (kind === 'wood') {
    for (const left of [true, false]) { for (let x = 0; x < WAY; x += 3) box(left, x, x + 3.2, 0.6, r.range(2.2, 3.6), 30, m3(mid, wall, 0.35), 0.55); for (let i = 0; i < 40; i++) { const x = r() * WAY, h = r.range(4, 13), w = r.range(5.5, 12), t = lit([0.045, 0.085, 0.035], (left ? eL : eR) * 0.5 + 0.12), b = r.range(1.1, 2.1); for (let j = 0; j < 9; j++) { const u = j / 9; box(left, x - b * (1 - u) ** 1.1, x + b * (1 - u) ** 1.1, h * (0.08 + 0.92 * u), h * (0.08 + 0.92 * (j + 1.2) / 9), w, t, r.range(0.7, 1.25)); } } }
  } else {
    const TONE = kind === 'port' ? [[0.42, 0.05, 0.03], [0.03, 0.12, 0.32], [0.5, 0.2, 0.03], [0.05, 0.2, 0.12], [0.55, 0.55, 0.5]] : [wall, m3(wall, [0.8, 0.74, 0.62], 0.6), m3(wall, [0.62, 0.30, 0.2], 0.55), m3(wall, [0.35, 0.5, 0.55], 0.4), m3(wall, [0.75, 0.55, 0.22], 0.5)];
    for (const left of [true, false]) for (let x = 0, i = 0; x < WAY - 1.5; i++) {
      const w = Math.min(WAY - x, kind === 'port' ? r.pick([2.6, 6.1, 6.1]) : r.range(4.2, 7.6)), far = left ? 6 : 8, tall = left ? (kind === 'port' ? r.pick([2.6, 5.2, 7.8]) : r.range(6, 10.5)) : r.range(1.2, r() < 0.3 ? 7 : 3.4), q = lit(r.pick(TONE), left ? eL : eR), gap = r() < 0.32 ? r.range(0.8, 2.6) : 0.04;
      box(left, x, x + w, 0, tall, far, q, r.range(0.85, 1.12)); box(left, x, x + 0.18, 0, tall, far, q, 0.35); if (kind === 'port') for (let a = 0.35; a < w; a += 0.35) box(left, x + a, x + a + 0.12, 0, tall, far, q, 0.6);
      else { box(left, x, x + w, tall - 0.34, tall, far - 0.5, q, 0.45); box(left, x - 0.1, x + w + 0.1, tall, tall + 0.16, far - 0.6, m3(q, [0.6, 0.3, 0.16], 0.5), 1.15); for (let y = 1.0; y + 1.6 < tall; y += 3.0) for (let a = 0.9; a + 1.1 < w; a += 2.3) { const on = night && r() < 0.5; box(left, x + a, x + a + 1.1, y, y + 1.6, far, on ? [1.0, 0.62, 0.26] : m3(q, glass, 0.35), on ? r.range(1.2, 3.2) : r.range(0.42, 0.62)); } /* few and calm: a crowd of small windows looks like dirt on a tube */ if (tall > 4) box(left, x + w * 0.5 - 0.5, x + w * 0.5 + 0.5, 0, 2.1, far, q, 0.22); }
      x += w + gap;
    }
    if (night) for (let x = 1.5; x < WAY; x += 11) for (const left of [true, false]) { soft(px(x), row(left, high(3.4, 4.2)), 20, 12, [1, 0.72, 0.42], 4, 0.6); box(left, x - 0.16, x + 0.16, 3.2, 3.62, 4.2, [1, 0.85, 0.6], 4); soft(px(x), row(left, -0.5), 9, 30, [1, 0.72, 0.42], 1.6, 0.6); }
    else for (let x = 3; x < WAY; x += 13) box(false, x, x + 0.14, 0, 6.2, 4.4, [0.05, 0.05, 0.055], 1);
  }
  return c;
}
// Light from the six sides, from the picture itself: mean over the half around each axis, weighted as a matt surface does it
const AXES = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
function sides(canvas, gain = 1) {
  const s = document.createElement('canvas'), n = 32, m = 32; s.width = n; s.height = m; const g = s.getContext('2d', { willReadFrequently: true }); g.drawImage(canvas, 0, 0, n, m); const D = g.getImageData(0, 0, n, m).data, dec = (v) => { v /= 255; return TOP * (v < 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); };
  return AXES.map((a) => { const c = [0, 0, 0]; let w = 0; for (let i = 0; i < 400; i++) { const y = 1 - (2 * i + 1) / 400, q = Math.sqrt(1 - y * y), f = i * 2.39996, d = [q * Math.cos(f), y, q * Math.sin(f)], k = d[0] * a[0] + d[1] * a[1] + d[2] * a[2]; if (k <= 0) continue; const l = 1 / Math.max(0.02, Math.hypot(d[1], d[2])), v = d[2] < 0 ? 0.25 + 0.25 * d[1] * l : 0.75 - 0.25 * d[1] * l, u = d[0] * l * BESIDE, o = (Math.min(m - 1, v * m | 0) * n + (((u % 1) + 1) % 1 * n | 0)) * 4; for (let j = 0; j < 3; j++) c[j] += dec(D[o + j]) * k; w += k; } return new THREE.Vector3(...c.map((v) => v / w * gain)); });
}

// Everything the bike mirrors in the street of a map
export class StreetMirror {
  constructor(renderer, L) {
    const c = streetPicture(L), t = this.street = new THREE.CanvasTexture(c); t.flipY = false; t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.anisotropy = 1; this.amb = sides(c); this.glow = L.night ? 0.02 : 0.05 * (0.6 + L.glow); this.coat = L.night ? 1.8 : 1; /* at night the lamps are brighter than the picture can hold */
    const s = L.sun.clone().multiplyScalar(L.power); this.cube = mirrorCube(renderer, 128, `uniform sampler2D street; uniform vec3 sunD, sunC; uniform float glow;
      vec3 seen( vec3 d ) { float k = 1.0 / max( length( d.yz ), 0.02 ), s = d.y * k, x = d.x * k * ${BESIDE.toFixed(3)}; vec2 e = vec2( fwidth( x ) * 1024.0, fwidth( s ) * 64.0 ); vec3 c = textureLod( street, vec2( x, d.z < 0.0 ? 0.25 + 0.25 * s : 0.75 - 0.25 * s ), clamp( log2( max( max( e.x, e.y ), 1.0 ) ), 0.0, 7.0 ) ).rgb * ${TOP.toFixed(1)}; float g = max( dot( d, sunD ), 0.0 );
        return c + sunC * step( 0.0, d.y ) * ( glow * pow( g, 14.0 ) + 1.6 * pow( g, 260.0 ) ); }`, { street: { value: t }, sunD: { value: L.dir }, sunC: { value: new THREE.Vector3(s.r, s.g, s.b) }, glow: { value: this.glow } });
  }
  use() { const S = SHINE; S.uEnvC.value = this.cube.texture; S.uEnvS.value = this.street; S.uEnvP.value.set(1, TOP, this.cube.texture.userData.lod, this.coat); S.uGlow.value.set(this.glow, 1); S.uMid.value.set(0, 0.7, 0, 1 / HOUSES); this.amb.forEach((a, i) => S.uAmb.value[i].copy(a)); return this; }
  dispose() { this.cube.dispose(); this.street.dispose(); if (SHINE.uEnvC.value === this.cube.texture) { SHINE.uEnvC.value = null; SHINE.uEnvS.value = dark(); } }
}

// ---- surfaces ----------------------------------------------------------------------------------------------------------------
// What lies under and in the varnish of a paint: metal under the colour (0..1), roughness of the outer skin (0 = gloss), flakes (0 = a mirror under the colour), carbon weave
export const FINISH = {
  fircali: [1, 0.36, 0, -1],                                                 // brushed metal: a weave below 0 draws scratches along the tube
  siyah: [0, 0.10, -0.72, 0],                                                // black that stays black between white walls: a flake value below 0 takes that much of the mirror away
  parlak: [0, 0, 0, 0], saten: [0, 0.40, 0, 0], mat: [0, 0.62, 0, 0], metalik: [0.86, 0, 0.7, 0], sedef: [0.5, 0, 0.45, 0], seker: [1, 0, 0.32, 0], saten_metal: [0.95, 0.34, 0.2, 0], krom: [1, 0, 0, 0], karbon: [0, 0, 0, 1], karbon_mat: [0, 0.42, 0, 1],
};
const PARS = /* glsl */`
uniform samplerCube uEnvC; uniform sampler2D uEnvS; uniform vec4 uEnvP; uniform vec3 uRim; uniform vec4 uRimP; uniform highp vec4 uHero; uniform vec3 uAmb[ 6 ]; uniform vec2 uGlow; uniform highp vec4 uMid;
vec3 mirrored( vec3 r ) { return inverseTransformDirection( r, viewMatrix ) + ( cameraPosition - uHero.xyz * uEnvP.x - uMid.xyz - ( vec4( vViewPosition, 0.0 ) * viewMatrix ).xyz ) * uMid.w; }
vec3 ambOf( vec3 n ) { vec3 q = n * n; return q.x * ( n.x > 0.0 ? uAmb[ 0 ] : uAmb[ 1 ] ) + q.y * ( n.y > 0.0 ? uAmb[ 2 ] : uAmb[ 3 ] ) + q.z * ( n.z > 0.0 ? uAmb[ 4 ] : uAmb[ 5 ] ); }
// Out in the street rider and bike stand out from the ground by the same light along their edges; from behind, tyre, disc and sprockets are only a finger wide on a phone
vec3 edgeLight( float nv, vec3 n, vec3 c, vec3 own ) { return uEnvP.x * uRim * ( uRimP.x * pow( 1.0 - nv, uRimP.y ) * ( 0.45 + 0.55 * clamp( n.y + 0.35, 0.0, 1.0 ) ) * c + uRimP.z * nv * own ); }
vec3 softEnv( vec3 r, float rough ) { return textureLod( uEnvC, r, uEnvP.z + 5.3 * pow( rough, 0.8 ) - 0.12 ).rgb; }
vec3 sharpEnv( vec3 r ) {
  if ( uEnvP.x < 0.5 ) return texture( uEnvC, r ).rgb;
  float k = 1.0 / max( length( r.yz ), 0.02 ), s = r.y * k, x = r.x * k * ${BESIDE.toFixed(3)}; vec2 e = vec2( fwidth( x ) * 1024.0, fwidth( s ) * 64.0 );
  return textureLod( uEnvS, vec2( x + uHero.x * ${(1 / WAY).toFixed(4)}, r.z < 0.0 ? 0.25 + 0.25 * s : 0.75 - 0.25 * s ), log2( max( max( e.x, e.y ), 1.0 ) ) ).rgb * uEnvP.y;
}`;
// Below the lamps of the workshop: what is very bright grows more slowly, as on film, so a lamp stays a clear band on a tube and does not bleach the colour round it
const ROLL = 'vec3 roll( vec3 c ) { return c / ( 1.0 + 0.085 * ( 1.0 - uEnvP.x ) * max( c.r, max( c.g, c.b ) ) ); }';
// The light of the sun with its shadow; everything else of three.js' light is not needed here
const LIGHT = /* glsl */`
vec3 geometryViewDir = normalize( vViewPosition ), sunD = vec3( 0.0, 1.0, 0.0 ), sunC = vec3( 0.0 );
#if NUM_DIR_LIGHTS > 0
  { IncidentLight q; getDirectionalLightInfo( directionalLights[ 0 ], q ); sunD = q.direction; sunC = q.color;
  #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
    sunC *= receiveShadow ? getShadow( directionalShadowMap[ 0 ], directionalLightShadows[ 0 ].shadowMapSize, directionalLightShadows[ 0 ].shadowIntensity, directionalLightShadows[ 0 ].shadowBias, directionalLightShadows[ 0 ].shadowRadius, vDirectionalShadowCoord[ 0 ] ) : 1.0;
  #endif
  }
#endif`;
const HASH = 'float flakeHash( vec2 p ) { vec3 q = fract( p.xyx * vec3( 0.1031, 0.1030, 0.0973 ) ); q += dot( q, q.yzx + 33.33 ); return fract( ( q.x + q.y ) * q.z ); }';

const PAINT = (low, uv) => /* glsl */`{ vec3 cn = normal; float open = 1.0, dirt = 0.0;
  #ifdef USE_COLOR
    open = vColor.r;
  #endif
  #ifdef SOIL
    dirt = soilC; cn = normalize( mix( nonPerturbedNormal, normal, max( min( 4.0 * soilB, 1.0 ), soilC ) ) );
  #endif
  vec3 v = geometryViewDir, wn = inverseTransformDirection( cn, viewMatrix ), wr = mirrored( reflect( - v, cn ) ), h = normalize( sunD + v ), dn = fwidth( cn ), col = diffuseColor.rgb;
  float nv = clamp( dot( cn, v ), 0.0, 1.0 ), nh = clamp( dot( cn, h ), 0.0, 1.0 ), nl = clamp( dot( cn, sunD ), 0.0, 1.0 ), e = 1.0 - nv, e5 = e * e * e * e * e, tight = dot( dn, dn ), clean = 1.0 - dirt;
  float met = paintFin.x * clean, rg = mix( paintFin.y, 0.8, dirt ), gl = 1.0 - smoothstep( 0.06, 0.32, rg ), rb = max( rg, mix( 0.06, 0.46, clamp( paintFin.z * 3.0, 0.0, 1.0 ) ) ), rs = mix( rg, rb, met ), glint = 0.0;
  ${low || !uv ? '' : `vec2 fu = vMapUv * uUvM; float fp = max( length( dFdx( fu ) ), length( dFdy( fu ) ) );
  if ( paintFin.z * met > 0.02 && fp > 0.00001 && fp < 0.0024 ) { float fl = exp2( ceil( log2( max( fp / 0.00028, 1.0 ) ) ) ); vec2 fc = floor( fu / ( 0.00028 * fl ) ); float fh = flakeHash( fc ), fk = paintFin.z * met * ( 1.0 - smoothstep( 0.0005, 0.0024, fp ) ); col *= 1.0 + ( fh - 0.5 ) * 0.13 * fk; glint = smoothstep( 0.96, 1.0, fh ) * fk; }      // flakes: each lies a little differently and lights up for itself
  if ( paintFin.w * clean < - 0.01 && fp > 0.00001 && fp < 0.0024 ) {                              // brushed metal: fine scratches along the tube, each a little lighter or darker than the next one
    float bl = exp2( ceil( log2( max( fp / 0.00030, 1.0 ) ) ) ), by = floor( fu.y / ( 0.00030 * bl ) ), bx = fu.x / 0.060 + 7.3 * flakeHash( vec2( by, 3.0 ) ), bi = floor( bx ), bn = mix( flakeHash( vec2( bi, by ) ), flakeHash( vec2( bi + 1.0, by ) ), bx - bi ) - 0.5;
    col *= 1.0 + 0.50 * bn * ( 1.0 - smoothstep( 0.0007, 0.0024, fp ) ) * min( - paintFin.w * clean, 1.0 ); }
  vec3 fibre = vec3( 0.0 ); if ( paintFin.w * clean > 0.01 && fp > 0.00001 ) {                                    // carbon: 2/2 twill. A tow shines across its fibres, so warp and weft light up in turn
    vec2 w = fu / 0.0013, c = floor( w ), f = w - c - 0.5; vec3 q0 = dFdx( - vViewPosition ), q1 = dFdy( - vViewPosition ); float over = step( 2.0, mod( c.x + c.y, 4.0 ) ), see = ( 1.0 - smoothstep( 0.00025, 0.00062, fp ) ) * ( 1.0 - smoothstep( 1.25, 1.75, max( length( q0 ) / max( length( dFdx( fu ) ), 1e-7 ), length( q1 ) / max( length( dFdy( fu ) ), 1e-7 ) ) ) );      // (metres on the bike for a metre in the picture: 1 where it lies plain)
    vec3 T = normalize( q0 * dFdy( fu ).y - q1 * dFdx( fu ).y + vec3( 1e-9 ) ), B = normalize( cross( cn, T ) ), hs = normalize( ( viewMatrix * vec4( 0.10, 1.0, 0.16, 0.0 ) ).xyz + v ); vec2 td = vec2( dot( T, hs ), dot( B, hs ) ), ts = vec2( dot( T, h ), dot( B, h ) ); td *= td; ts *= ts; vec2 sk = pow( 1.0 - mix( vec2( 0.5 * ( td.x + td.y ) ), td, see ), vec2( 9.0 ) ), ss = pow( 1.0 - mix( vec2( 0.5 * ( ts.x + ts.y ) ), ts, see ), vec2( 26.0 ) );      // (from afar the same in all directions: otherwise every triangle would shine in its own way)
    float edge = 1.0 - 0.55 * see * smoothstep( 0.30, 0.5, abs( over > 0.5 ? f.y : f.x ) ); fibre = ( ambOf( wn ) * mix( 0.5 * ( sk.x + sk.y ), over > 0.5 ? sk.x : sk.y, see ) * mix( 0.024, 0.037, see ) + sunC * nl * mix( 0.5 * ( ss.x + ss.y ), over > 0.5 ? ss.x : ss.y, see ) * 0.040 ) * edge * open; col *= mix( 1.0, edge, 0.5 ); fibre *= paintFin.w * clean; }`}
  float key = 1.0 + 0.30 * nv; vec3 base = col * ( ambOf( wn ) * key + sunC * nl * RECIPROCAL_PI ), soft = vec3( 0.0 ), sharp = vec3( 0.0 );
  if ( rs > 0.01 || met > 0.01 ) soft = roll( softEnv( wr, rs ) );
  if ( gl > 0.01 ) sharp = roll( sharpEnv( wr ) ) + sunC * uGlow.x * pow( clamp( dot( reflect( - v, cn ), sunD ), 0.0, 1.0 ), 14.0 );
  float hi = max( col.r, max( col.g, col.b ) ), hue = 1.0 - min( col.r, min( col.g, col.b ) ) / max( hi, 1e-4 );
  if ( met > 0.01 ) { float o = uEnvP.x; vec3 mir = soft * ( mix( 0.25, 0.5, o ) + mix( 1.5, 1.1, o ) * smoothstep( mix( 0.25, 0.12, o ), mix( 2.2, 1.0, o ), max( soft.r, max( soft.g, soft.b ) ) ) ), deep = mix( col, col * col * 1.15, 0.9 * e ); mir *= 1.35; { float hm = max( mir.r, max( mir.g, mir.b ) ), over = max( hm - 0.55, 0.0 ); mir *= mix( 1.0, ( hm - over + over / ( 1.0 + 1.9 * over ) ) / max( hm, 1e-4 ), hue ); }      // what is bright grows more slowly the stronger the colour is: otherwise orange turns into milky pink below the window
    base = mix( base, deep * ( ( mir + 0.15 * ambOf( wn ) ) * ( 1.18 - 0.72 * e ) + sunC * uGlow.y * nl * ( 0.9 * pow( nh, 26.0 ) + 0.5 * pow( nh, 130.0 ) + 3.6 * glint * pow( nh, 14.0 ) ) ), met ); }
  ${low || !uv ? '' : 'base += fibre;'}
  float F = ( 0.052 + ( max( 1.0 - rg, 0.052 ) - 0.052 ) * e5 ) * uEnvP.w, p = 1.0 / ( ( gl > 0.5 ? 0.0009 : 0.0009 + 0.42 * rg * rg * rg * rg ) + 0.30 * tight ), shut = open * open;
  base *= 1.0 - F; vec3 coat = mix( soft, sharp, gl ) * ( 1.0 + min( paintFin.z, 0.0 ) ); coat *= mix( 0.18, 0.30, uEnvP.x ) + mix( 0.60, 1.15, uEnvP.x ) * smoothstep( mix( 1.5, 0.30, uEnvP.x ), mix( 4.6, 1.5, uEnvP.x ), max( coat.r, max( coat.g, coat.b ) ) ); coat *= 1.0 - 0.35 * hue * smoothstep( 0.02, 0.10, hi );      // strong colours keep more of themselves under the varnish; in the workshop only lamps and window draw bright bands; pale walls all round would turn a deep red pink
  outgoingLight = base + clean * ( coat * F * shut + sunC * uGlow.y * nl * min( F * ( p + 8.0 ) * 0.04, 2.6 ) * pow( nh, p ) * mix( 0.9, 1.0, gl ) ) + edgeLight( nv, wn, 0.14 + 0.6 * col, 0.5 * col );
}`;

// kinds 'any' and 'thin': the shader itself says what it is about (bool bare; bool disc), see bikeOne.js
const METAL = (kind) => /* glsl */`{ vec3 v = geometryViewDir, wn = inverseTransformDirection( normal, viewMatrix ), wr = mirrored( reflect( - v, normal ) ), h = normalize( sunD + v ), dn = fwidth( nonPerturbedNormal ); float open = 1.0;
  ${kind === 'colour' || kind === 'any' ? `#ifdef USE_COLOR
    ${kind === 'any' ? 'if ( bare ) ' : ''}open = vColor.r;
  #endif` : ''}
  float r = clamp( roughnessFactor + 0.7 * sqrt( dot( dn, dn ) ), 0.05, 1.0 ), a = r * r, a2 = a * a, nv = clamp( dot( normal, v ), 0.0, 1.0 ), nh = clamp( dot( normal, h ), 0.0, 1.0 ), nl = clamp( dot( normal, sunD ), 0.0, 1.0 ), e = 1.0 - nv, e5 = e * e * e * e * e, met = metalnessFactor, dull = smoothstep( 0.35, 0.66, r ) * ( 1.0 - met );
  vec3 col = diffuseColor.rgb; float most = max( col.r, max( col.g, col.b ) ), out1 = uEnvP.x;${kind === 'own' || kind === 'any' || kind === 'thin' ? ({ any: '\n  if ( ! bare )', thin: '\n  if ( ! disc )' }[kind] || '\n ') + ' open = 1.0 - met * mix( 0.88, 0.60, out1 ) * ( 1.0 - smoothstep( 0.05, 0.32, most ) );      // black anodised metal stays black: lamps draw a fine line on it, they do not turn a crown or a stem into bare aluminium' : ''}
  col = mix( col * ( 1.0 - 0.42 * dull * clamp( 1.2 - 5.0 * most, 0.0, 1.0 ) ), col + vec3( 0.0155, 0.0145, 0.0130 ) * dull * clamp( 1.0 - 7.0 * most, 0.0, 1.0 ), out1 ); dull *= 1.0 - 0.28 * out1;      // rubber, leather, plastic: black stays black and matt below the bright lamps of the workshop; outside there is dust on it and the sky shines along it, so the knobs of the tyre can be told apart
  vec3 f0 = mix( vec3( 0.04 - 0.027 * dull ), col, met ), F = f0 + ( max( vec3( 1.0 - r ), f0 ) - f0 ) * e5 * mix( ( 1.0 - r ) * ( 1.0 - dull ), 1.0, met ), soft = softEnv( wr, r ); float top = max( soft.r, max( soft.g, soft.b ) ); soft *= mix( 1.0 / ( 1.0 + 0.35 * dull * top ), 0.50 + 0.80 * smoothstep( 0.2, 1.4, top ), met );
  float d = nh * nh * ( a2 - 1.0 ) + 1.0, D = min( a2 / ( PI * d * d ), 30.0 ) * 0.25; vec3 key = sunC * nl;
  ${kind === 'disc' || kind === 'thin' ? `if ( ${kind === 'thin' ? 'disc && ' : ''}vDisc.w > 0.078 && met > 0.5 ) { vec3 t = normalize( vDisc.xyz ), up = ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz; float q = dot( t, h ), c = dot( t, normalize( up + v ) ), ring = 0.88 + 0.12 * sin( vDisc.w * 9000.0 ); soft *= ( 0.55 + 1.3 * pow( max( 0.0, 1.0 - c * c ), 6.0 ) ) * ring; D = 0.42 * pow( max( 0.0, 1.0 - q * q ), 60.0 ) * ring / max( nl, 0.25 ); }      // ground in circles: bright fans run across the braking surface` : ''}
  outgoingLight = col * ( 1.0 - met ) * ( ambOf( wn ) * ( 1.0 + 0.2 * nv ) + key * RECIPROCAL_PI ) + ( soft + 0.08 * ambOf( wn ) * met ) * F * open + key * uGlow.y * D * F + edgeLight( nv, wn, mix( vec3( 0.13 ), 0.22 + 0.7 * col, met ), col );
}`;

export const BODY = { PARS, ROLL, HASH, LIGHT, PAINT, METAL };
// Every material of a bike. low: weak phones get no flakes and no weave. light: the light along the edges that the rider has as well (heroLight in hero.js)
const COLOURED = /^PAINT_(Frame|Fork|Rim|Spring)$/, BARE = /^PAINT_/;
export function bikeShade(root, { low = false, dirty = true, light } = {}) {
  root.traverse((o) => { if (!o.isMesh) return; for (const m of [].concat(o.material)) {
    if (!m.isMeshStandardMaterial || m.userData.shine) continue; if (m.shade) { m.shade({ low, dirty, light }); continue; }      // the whole bike in one piece (bikeOne.js)
    m.userData.shine = m.userData.hero = true; const paint = COLOURED.test(m.name), uv = !!m.map, disc = m.name === 'Rotor', body = paint ? PAINT(low, uv) : METAL(disc ? 'disc' : BARE.test(m.name) ? 'colour' : 'own');
    patch(m, (s) => { Object.assign(s.uniforms, SHINE, light);
      if (disc) s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec4 vDisc;').replace('#include <skinnormal_vertex>', '#include <skinnormal_vertex>\nvec3 around = vec3( - position.y, position.x, 0.0 );\n#ifdef USE_SKINNING\n  around = ( skinMatrix * vec4( around, 0.0 ) ).xyz;\n#endif\nvDisc = vec4( normalMatrix * around, length( position.xy ) );');
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>' + (disc ? '\nvarying vec4 vDisc;' : '') + PARS + (paint ? '\n' + ROLL + (low ? '' : '\n' + HASH) : ''))
        .replace('#include <lights_physical_fragment>', '').replace('#include <lights_fragment_begin>', LIGHT).replace('#include <lights_fragment_maps>', '').replace('#include <lights_fragment_end>', '').replace('#include <aomap_fragment>', '')
        .replace('#include <opaque_fragment>', body + '\n#include <opaque_fragment>');
    }, 'shine' + (paint ? 'P' : disc ? 'D' : BARE.test(m.name) ? 'C' : 'M') + (low ? 'l' : ''));
    if (dirty) soilShade(m, { own: !BARE.test(m.name) && m.name !== 'Plate', low });
  } });
}
