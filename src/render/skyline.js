// Sky and far scenery of a map: finished pictures in display colours (tools/bake), one texture read per pixel, drawn behind everything.
import * as THREE from 'three';
import { U, FOG_V, WHITE, MOOD, moody } from './globals.js';
import { DEG } from '../core/math.js';

export function loadPicture(url, { repeat = false, aniso = 4, mips = true } = {}) {
  return new Promise((ok) => { const i = new Image(); i.onload = () => { const t = new THREE.Texture(i); t.colorSpace = THREE.NoColorSpace; t.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping; t.generateMipmaps = mips; t.minFilter = mips ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter; t.anisotropy = aniso; t.needsUpdate = true; ok(t); }; i.onerror = () => ok(null); i.src = url; });
}

// Where the angle v lies in the picture, 0..1. marks: [[angle, share], …] (multiples of 5 degrees), so that a picture can keep more of its pixels for the part a trail looks at
const share = (v, a, b, marks = []) => { let x = a, y = 0; for (const [q, t] of [...marks, [b, 1]]) { if (v <= q || q === b) return y + (v - x) / (q - x) * (t - y); x = q; y = t; } };
// A ball around the camera that knows the place in the panorama at every corner (every 5 degrees), so that a pixel of the sky is a single read. The painted part
// is followed by itself the other way round, a little wider or narrower, so that it meets its own beginning: no seam in any direction (the mirror and the menu pictures look back)
function dome([a0, a1, e0, e1, am, em], step = 5) {
  const P = [], T = [], I = [], W = 360 / step, H = 180 / step, wide = a1 - a0, rest = Math.max(1, 360 - wide), along = (a) => { const q = (((a - a0) % 360) + 360) % 360; return share(q <= wide ? a0 + q : a1 - (q - wide) / rest * wide, a0, a1, am); }; for (let j = 0; j <= H; j++) for (let i = 0; i <= W; i++) { const a = -130 + i * step, e = -90 + j * step, c = Math.cos(e * DEG); P.push(Math.sin(a * DEG) * c, Math.sin(e * DEG), -Math.cos(a * DEG) * c); T.push(along(a), Math.min(0.999, Math.max(0.001, share(e, e0, e1, em)))); if (i < W && j < H) { const n = j * (W + 1) + i; I.push(n, n + 1, n + W + 2, n, n + W + 2, n + W + 1); } }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(T, 2)); g.setIndex(I); return g;
}
// The dome. The panorama covers azimuth a0..a1 (0 = straight into the picture, + = to the right) and elevation e0..e1, in degrees.
export class SkyDome {
  constructor(look, picture = null, area = [-100, 100, -6, 64]) {
    const v = (c) => ({ value: new THREE.Vector3(c.r, c.g, c.b) }); this.picture = picture;
    this.mat = new THREE.ShaderMaterial({ side: THREE.DoubleSide, depthWrite: false, fog: false, toneMapped: false, defines: picture ? { PIC: 1 } : {},
      uniforms: { ...U, map: { value: picture || WHITE }, zen: v(look.zen), mid: v(look.mid), hor: v(look.hor), sc: v(look.sun.clone().multiplyScalar(look.power)), sd: { value: look.dir }, gl: { value: look.glow } },
      vertexShader: 'varying vec3 vD; varying vec2 vUv; void main(){ vD = position; vUv = uv; vec4 p = projectionMatrix * vec4( mat3( viewMatrix ) * position, 1.0 ); gl_Position = p.xyww; gl_Position.z = p.w * 0.99999; }',
      fragmentShader: `varying vec3 vD; varying vec2 vUv; uniform sampler2D map; uniform vec3 zen, mid, hor, sc, sd, uFogC; uniform float gl;
        void main(){
        #ifdef PIC
          gl_FragColor = vec4( textureLod( map, vUv, 0.0 ).rgb, 1.0 );
        #else
          vec3 d = normalize( vD ); float z = max( d.y, 0.0 ), g = max( dot( d, sd ), 0.0 ); vec3 c = z < 0.3 ? mix( hor, mid, pow( z / 0.3, 0.7 ) ) : mix( mid, zen, pow( ( z - 0.3 ) / 0.7, 0.8 ) ); c = c * ( 1.0 + 0.35 * gl * g * g * g ) + sc * 0.055 * gl * pow( g, 24.0 );
          gl_FragColor = vec4( mix( toDisplay( c ), uFogC, smoothstep( 0.10, -0.02, d.y ) * 0.8 ), 1.0 );
        #endif
        }` });
    this.mesh = new THREE.Mesh(dome(area), this.mat); this.mesh.frustumCulled = false; this.mesh.matrixAutoUpdate = false; this.mesh.renderOrder = 50; this.mesh.name = 'Sky';
  }
  dispose() { this.picture?.dispose(); this.mat.dispose(); this.mesh.geometry.dispose(); }
}

// Pictures with transparent edges that stand far behind the trail. Each one is as wide as its stretch of the world, so it slides by with the
// right perspective. { image, z, y (bottom), h (metres), w, x, tile (repeat along the trail), sink (follows the trail downhill: 0..1), haze }
export class Layers {
  constructor(defs = [], base = '', aniso = 4) {
    this.group = new THREE.Group(); this.group.name = 'Far'; this.items = [];
    this.jobs = defs.map((d, i) => loadPicture(base + d.image, { repeat: !!d.tile, aniso }).then((t) => {
      if (!t) return console.warn('no picture ' + d.image); const w = d.w || d.h * t.image.width / t.image.height;
      const m = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, fog: false, toneMapped: false, uniforms: { ...U, map: { value: t }, P: { value: new THREE.Vector4(1, 0, d.haze ?? 0, d.glow ?? 0) } },
        vertexShader: 'varying vec2 vUv; uniform vec4 P; void main(){ vUv = vec2( uv.x * P.x + P.y, uv.y ); gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4( position, 1.0 ); gl_Position.z = min( gl_Position.z, gl_Position.w * 0.99998 ); }',
        fragmentShader: 'varying vec2 vUv; uniform sampler2D map; uniform vec4 P; uniform vec3 uFogC; void main(){ vec4 t = texture2D( map, vUv ); if( t.a < 0.004 ) discard; gl_FragColor = vec4( mix( t.rgb, uFogC, P.z ), t.a ); }' });
      const o = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).translate(0, 0.5, 0), m); o.frustumCulled = false; o.renderOrder = 60 + i; this.group.add(o); this.items.push({ d, o, w, u: m.uniforms.P.value });
    }));
  }
  ready() { return Promise.all(this.jobs); }
  update(cam, ground) {
    for (const { d, o, w, u } of this.items) {
      const dist = cam.position.z - d.z, y = (d.y || 0) + ground * (d.sink ?? 1);
      if (d.tile) { const W = Math.max(w, dist * 5.2); o.scale.set(W, d.h, 1); const cx = cam.position.x + dist * 0.55; o.position.set(cx, y, d.z); u.x = W / w; u.y = (cx - W / 2 - (d.x || 0)) / w; } else { o.scale.set(w, d.h, 1); o.position.set((d.x || 0) + cam.position.x * (d.follow || 0), y, d.z); }
    }
  }
  dispose() { for (const { o } of this.items) { o.material.uniforms.map.value.dispose(); o.material.dispose(); o.geometry.dispose(); } }
}

// The middle distance (60 m … 1.5 km): copies of baked models that share one picture, merged into one mesh that stays put. One draw call, real parallax,
// its own haze (H: most, distance in metres) that meets the haze of the painted sky. mirror: the same things seen in the water at that height, a second call.
const FAR_VS = `attribute vec3 tint; varying vec2 vUv;
  #ifdef MIRROR
    varying highp vec3 vS;
  #endif
  varying vec3 vTint; varying vec4 vF; uniform vec2 H; uniform vec3 uFogC, uFogSun, uFogSunC; uniform vec4 uFogQ;
  void main(){ vec3 p = position; vec3 v = p - cameraPosition; float d = length( v ), f = H.x * ( 1.0 - exp( - d / H.y ) ); vUv = uv; vTint = tint; vF = vec4( mix( uFogC, uFogSunC, pow( max( dot( v / d, uFogSun ), 0.0 ), uFogQ.x ) * uFogQ.y ) * f, f );
  #ifdef MIRROR
    p.y = 2.0 * MIRROR - p.y; vF.w = MIRROR - p.y; vS = p - cameraPosition;
  #endif
  gl_Position = projectionMatrix * viewMatrix * vec4( p, 1.0 ); }`, FAR_FS = `varying vec2 vUv; varying vec3 vTint; varying vec4 vF; uniform sampler2D map; uniform vec3 deep;
  #ifdef MIRROR
    varying highp vec3 vS; uniform highp float uTime;
  #endif
  ${MOOD}
  void main(){ vec4 t = texture2D( map, vUv ); vec3 c = t.rgb * mix( vec3( 1.0 ), vTint, clamp( ( 1.0 - t.a ) * 2.0, 0.0, 1.0 ) ); c = mood( c );
  #ifdef MIRROR
    // the waves tear the image into rows, the more the higher the thing stands above the water (a hull had edges as straight as on a pond in the middle of waves). w: where the look meets the water
    highp vec2 w = cameraPosition.xz + vS.xz * ( ( MIRROR - cameraPosition.y ) / min( vS.y, - 0.1 ) ); highp float n = 0.5 * sin( w.x * 0.61 + 1.9 * sin( w.y * 0.13 + uTime * 0.4 ) + 0.8 * sin( w.y * 0.37 - uTime * 0.3 ) ) + 0.5 * sin( w.x * 0.27 - 1.7 * sin( w.y * 0.071 - uTime * 0.3 ) );
    gl_FragColor = vec4( mix( deep, c, 0.55 ), 0.66 * exp( - vF.w / 20.0 ) * mix( 1.0, clamp( 0.40 + 0.9 * n, 0.0, 1.0 ), clamp( vF.w * 0.22, 0.0, 1.0 ) ) );
  #else
    gl_FragColor = vec4( c * ( 1.0 - vF.a ) + vF.rgb, 1.0 );
  #endif
  }`;
export class Distant {
  // items: { name, x, y, z, rot, tint: [r, g, b], wet: seen in the water, only: (x, z) of the model → keep that corner }. fill: flat pieces { p: [[x, z] × 4], y } in the colour of the ground of `ground`
  constructor(kits, items, { haze = [0.42, 420], mirror = null, deep = [0.16, 0.42, 0.50], fill = [], ground = '' } = {}) {
    const P = [], T = [], C = [], I = [], W = []; let map = null; this.group = new THREE.Group(); this.group.name = 'Distant'; this.meshes = [];
    for (const e of items) { const m = kits.get(e.name); if (!m) continue; const g = m.parts[0].geometry, a = g.attributes.position.array, u = g.attributes.uv.array, J = g.index.array, n = P.length / 3, c = Math.cos(e.rot || 0), s = Math.sin(e.rot || 0), t = e.tint || [1, 1, 1], low = e.wet && mirror !== null ? mirror : -1e9 /* what stands in the water ends where the water begins: the metre below lay in the very place of its own mirror image, and both fought for every pixel (dark dashes under the red band) */; map = m.parts[0].material.uniforms.map.value; for (let i = 0; i < a.length; i += 3) { P.push(e.x + c * a[i] + s * a[i + 2], Math.max(e.y + a[i + 1], low), e.z - s * a[i] + c * a[i + 2]); C.push(...t); } for (const v of u) T.push(v); for (const i of J) { I.push(n + i); if (e.wet) W.push(n + i); } }
    const G = kits.get(ground)?.parts[0].geometry; if (G) { const a = G.attributes.position.array, J = G.index.array; let k = 0, best = 0; for (let i = 0; i < J.length; i += 3) { const [q, r, s] = [J[i] * 3, J[i + 1] * 3, J[i + 2] * 3], A = Math.abs((a[r] - a[q]) * (a[s + 2] - a[q + 2]) - (a[s] - a[q]) * (a[r + 2] - a[q + 2])); if (A > best && Math.abs(a[q + 1]) + Math.abs(a[r + 1]) + Math.abs(a[s + 1]) < 0.3) { best = A; k = i; } } const w = [0, 1].map((j) => (G.attributes.uv.array[J[k] * 2 + j] + G.attributes.uv.array[J[k + 1] * 2 + j] + G.attributes.uv.array[J[k + 2] * 2 + j]) / 3); for (const f of fill) { const n = P.length / 3; for (const [x, z] of f.p) { P.push(x, f.y, z); T.push(...w); C.push(1, 1, 1); } I.push(n, n + 1, n + 2, n, n + 2, n + 3); } }
    if (!map) return; const pos = new THREE.Float32BufferAttribute(P, 3), uv = new THREE.BufferAttribute(new Uint16Array(T), 2, true), tint = new THREE.BufferAttribute(Uint8Array.from(C, (v) => Math.min(255, v * 255)), 3, true), un = { ...U, map: { value: map }, H: { value: new THREE.Vector2(...haze) }, deep: { value: new THREE.Vector3(...deep) } };
    for (const wet of mirror !== null && W.length ? [false, true] : [false]) { const g = new THREE.BufferGeometry(); g.setAttribute('position', pos); g.setAttribute('uv', uv); g.setAttribute('tint', tint); g.setIndex(wet ? W : I); const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ vertexShader: FAR_VS, fragmentShader: FAR_FS, defines: { ...(wet && { MIRROR: mirror.toFixed(3) }), ...(moody.on && { MOOD: 1 }) }, uniforms: un, side: wet ? THREE.BackSide : THREE.FrontSide, transparent: wet, fog: false, toneMapped: false })); m.name = wet ? 'DistantMirror' : 'Distant'; m.frustumCulled = false; m.matrixAutoUpdate = false; m.renderOrder = wet ? 55 : 20; this.group.add(m); this.meshes.push(m); }
    this.tris = I.length / 3;
  }
  dispose() { for (const m of this.meshes) { m.geometry.dispose(); m.material.dispose(); } }
}
void FOG_V;
