// The mountain around the trail: a height field H(x, z) built from the trail profile, drawn in 40 m chunks with four
// blended ground materials (texture arrays, height-based blending, projection by slope).
import * as THREE from 'three';
import { patch } from './globals.js';
import { LIB } from './materials.js';
import { DX, SURF } from '../game/track.js';
import { clamp, clamp01, lerp, smoothstep, noise1, noise2 } from '../core/math.js';

// ------------------------------------------------------------------------------------------------ height model
export class Ground {
  // shape: { width, smooth, far(x, z, g), near(x, z, g), rough(x, z, t) } (all optional; see defaults below)
  constructor(track, shape = {}) {
    this.track = track; this.shape = shape; this.W = shape.width ?? 1.7;
    const x0 = this.x0 = track.x0, n = this.n = Math.ceil((track.n - 1) * DX) + 1, raw = new Float32Array(n), lo = new Float32Array(n);
    for (let i = 0; i < n; i++) raw[i] = track.height(x0 + i);
    for (let i = 0; i < n; i++) { let m = Infinity; for (let k = -3; k <= 3; k++) m = Math.min(m, raw[clamp(i + k, 0, n - 1)]); lo[i] = m; }
    this.hs = gauss(raw, shape.smooth ?? 15); this.hn = gauss(lo, 3);
  }
  _at(a, x) { const f = clamp(x - this.x0, 0, this.n - 1.001), i = f | 0; return lerp(a[i], a[i + 1], f - i); }
  smooth(x) { return this._at(this.hs, x); }                        // the hillside without the features built on the trail
  width(x) { return this.W + 0.22 * noise1(x / 3.3, 71) + 0.12 * noise1(x / 1.1, 72); }
  H(x, z) {
    const h = this.track.height(x), S = this.shape, az = z < 0 ? -z : z, w = this.width(x);
    const edge = az - w;
    if (edge <= 0) { const q = az / w; return h + (S.crown ?? 0.045) * smoothstep(0.45, 1, q) - 0.018 * Math.exp(-((az - 0.42) * (az - 0.42)) / 0.012) * (S.ruts ?? 1); }
    const hs = this.smooth(x); let t0;
    if (z < 0) t0 = hs + (S.far ? S.far(x, z, this) : defaultFar(x, z)); else t0 = Math.min(hs, this._at(this.hn, x)) - (S.near ? S.near(x, z, this) : 0.10 + 0.24 * edge + 0.02 * edge * edge);
    const d = Math.abs(t0 - h), t = smoothstep(0, 1.0 + Math.min(d, 9) * (S.bank ?? 0.95), edge);
    const r = S.rough ? S.rough(x, z, t) : defaultRough(x, z, t);
    return lerp(h + (S.crown ?? 0.045), t0, t) + r;
  }
  normal(x, z, out, e = 0.25) { const a = this.H(x + e, z) - this.H(x - e, z), b = this.H(x, z + e) - this.H(x, z - e), l = Math.hypot(a, 2 * e, b); out.x = -a / l; out.y = 2 * e / l; out.z = -b / l; return out; }
}
export const defaultFar = (x, z) => { const d = -z; return 0.05 * d + 1.1 * smoothstep(3, 14, d) * noise2(x / 19, z / 17, 5) + 3.2 * smoothstep(12, 50, d) * noise2(x / 53, z / 47, 6) - 0.0022 * Math.max(0, d - 45) ** 2; };
export const defaultRough = (x, z, t) => t * (0.13 * noise2(x / 1.9, z / 1.7, 9) + 0.045 * noise2(x / 0.62, z / 0.62, 10));
function gauss(a, s) {                                              // three box blurs ≈ gaussian, O(n)
  const r = Math.max(1, Math.round(s * 0.94)); let b = Float32Array.from(a);
  for (let p = 0; p < 3; p++) { const n = b.length, o = new Float32Array(n); let sum = 0; const g = (i) => (i < 0 ? b[0] + (b[0] - b[Math.min(n - 1, -i)]) : i >= n ? b[n - 1] + (b[n - 1] - b[Math.max(0, 2 * n - 2 - i)]) : b[i]); for (let i = -r; i <= r; i++) sum += g(i); for (let i = 0; i < n; i++) { o[i] = sum / (2 * r + 1); sum += g(i + r + 1) - g(i - r); } b = o; }
  return b;
}

// ------------------------------------------------------------------------------------------------ ground textures
// Packs four library materials into two texture arrays: colour + height, normal.xy + roughness + AO.
export async function groundTextures(names, { base = 'assets/textures/', size = 1024, aniso = 4 } = {}) {
  const n = names.length, A = new Uint8Array(size * size * 4 * n), B = new Uint8Array(size * size * 4 * n), cv = document.createElement('canvas'); cv.width = cv.height = size; const g = cv.getContext('2d', { willReadFrequently: true });
  const read = async (f) => { try { const r = await fetch(base + f); if (!r.ok) return null; const b = await createImageBitmap(await r.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }); g.globalCompositeOperation = 'copy'; g.imageSmoothingQuality = 'high'; g.drawImage(b, 0, 0, size, size); b.close?.(); return g.getImageData(0, 0, size, size).data; } catch { return null; } };
  for (let k = 0; k < n; k++) {
    const nm = names[k], [c, nn, r] = [await read(nm + '_c.webp'), await read(nm + '_n.webp'), await read(nm + '_r.webp')], o = k * size * size * 4, L = LIB[nm] || LIB.soil, col = new THREE.Color(L.color).getHex(THREE.SRGBColorSpace);
    for (let y = 0; y < size; y++) { const sy = (size - 1 - y) * size * 4, dy = o + y * size * 4; for (let x = 0; x < size * 4; x += 4) {                  // rows flipped: image top = +V
      const s = sy + x, d = dy + x, h = c ? 0 : 118 + 60 * noise2(x / 90, y / 23, k);
      A[d] = c ? c[s] : (col >> 16 & 255) * (h / 128); A[d + 1] = c ? c[s + 1] : (col >> 8 & 255) * (h / 128); A[d + 2] = c ? c[s + 2] : (col & 255) * (h / 128); A[d + 3] = r ? r[s + 2] : h;
      B[d] = nn ? nn[s] : 128; B[d + 1] = nn ? nn[s + 1] : 128; B[d + 2] = r ? r[s + 1] : L.rough * 255; B[d + 3] = r ? r[s] : 255;
    } }
  }
  const mk = (data, srgb) => { const t = new THREE.DataArrayTexture(data, size, size, n); t.format = THREE.RGBAFormat; t.type = THREE.UnsignedByteType; t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.generateMipmaps = true; t.anisotropy = aniso; t.needsUpdate = true; return t; };
  return { a: mk(A, true), b: mk(B, false), tiles: names.map((nm) => LIB[nm]?.tile || 2) };
}

export function groundMaterial(tex, { rough = [1, 1, 1, 1], tint = ['#fff', '#fff', '#fff', '#fff'], sparkle = 0, wetness = 0, macro = 0.35 } = {}) {
  const m = new THREE.MeshStandardMaterial({ name: 'Ground', roughness: 1, metalness: 0, vertexColors: true });
  patch(m, (s) => {
    Object.assign(s.uniforms, { tA: { value: tex.a }, tB: { value: tex.b }, uTile: { value: new THREE.Vector4(...tex.tiles.map((t) => 1 / t)) }, uRough: { value: new THREE.Vector4(...rough) }, uTint: { value: tint.map((c) => new THREE.Color(c)) }, uMisc: { value: new THREE.Vector4(sparkle, wetness, macro, 0) } });
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 aW; varying vec4 vW; varying vec3 vP, vN2;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvW = aW; vP = ( modelMatrix * vec4( position, 1.0 ) ).xyz; vN2 = normal;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', /* glsl */`#include <common>
      uniform highp sampler2DArray tA, tB; uniform vec4 uTile, uRough, uMisc; uniform vec3 uTint[ 4 ]; varying vec4 vW; varying vec3 vP, vN2;
      struct Gnd { vec4 c; vec4 n; };                              // colour + height, world normal offset (xyz) … packed below
      void tap( float L, vec2 uv, vec2 dx, vec2 dy, inout vec4 c, inout vec4 n, float w ){ c += w * textureGrad( tA, vec3( uv, L ), dx, dy ); n += w * textureGrad( tB, vec3( uv, L ), dx, dy ); }`)
      .replace('#include <map_fragment>', /* glsl */`
        vec3 gN = normalize( vN2 ); vec4 gw = max( vW, 0.0 ); gw /= max( 1e-4, gw.x + gw.y + gw.z + gw.w );
        // projection planes: from above, and from the side where the ground is steep
        float sideW = smoothstep( 0.62, 0.42, gN.y ), xw = smoothstep( 0.35, 0.65, abs( gN.x ) / max( 1e-3, abs( gN.x ) + abs( gN.z ) ) );
        vec2 uT = vec2( vP.x, - vP.z ), uS = mix( vec2( vP.x, vP.y ), vec2( - vP.z * sign( gN.x + 1e-4 ), vP.y ), step( 0.5, xw ) );
        vec2 tx = dFdx( uT ), ty = dFdy( uT ), sx = dFdx( vP.xy ), sy = dFdy( vP.xy ); if( xw > 0.5 ){ sx = dFdx( vP.zy ); sy = dFdy( vP.zy ); }
        vec4 cs[ 4 ], ns[ 4 ]; vec4 hh = vec4( 0.0 );
        for( int i = 0; i < 4; i++ ){
          cs[ i ] = vec4( 0.0 ); ns[ i ] = vec4( 0.0 ); if( gw[ i ] < 0.012 ) continue; float k = uTile[ i ];
          if( sideW < 0.99 ) tap( float( i ), uT * k, tx * k, ty * k, cs[ i ], ns[ i ], 1.0 - sideW );
          if( sideW > 0.01 ) tap( float( i ), uS * k, sx * k, sy * k, cs[ i ], ns[ i ], sideW );
          hh[ i ] = gw[ i ] + cs[ i ].a * 0.55 * smoothstep( 0.0, 0.2, gw[ i ] );
        }
        float mh = max( max( hh.x, hh.y ), max( hh.z, hh.w ) ) - 0.16; vec4 bw = max( hh - mh, 0.0 ) * step( 0.012, gw ); bw /= max( 1e-4, bw.x + bw.y + bw.z + bw.w );
        vec3 gc = vec3( 0.0 ); vec4 gn = vec4( 0.0 ); float gr = 0.0;
        for( int i = 0; i < 4; i++ ){ gc += bw[ i ] * cs[ i ].rgb * uTint[ i ]; gn += bw[ i ] * ns[ i ]; gr += bw[ i ] * ns[ i ].b * uRough[ i ]; }
        // large soft variation hides the repetition
        float mv = textureGrad( tA, vec3( uT * 0.031, 1.0 ), tx * 0.031, ty * 0.031 ).a * 0.6 + textureGrad( tA, vec3( uT.yx * 0.0113 + 0.4, 0.0 ), tx * 0.0113, ty * 0.0113 ).a * 0.4;
        gc *= 1.0 + ( mv - 0.5 ) * 2.0 * uMisc.z; diffuseColor.rgb = gc; float gAO = gn.a;`)
      .replace('#include <color_fragment>', 'diffuseColor.rgb *= vColor.rgb; float gWet = clamp( vColor.a * uMisc.y * ( 1.3 - mh ), 0.0, 1.0 ); diffuseColor.rgb *= 1.0 - 0.45 * gWet;')
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = clamp( mix( gr, 0.18, gWet ), 0.05, 1.0 );')
      .replace('#include <normal_fragment_maps>', /* glsl */`
        { vec2 q = gn.rg * 2.0 - 1.0; q *= 1.0 - 0.7 * gWet; vec3 a = normalize( vec3( gN.x + q.x, gN.y, gN.z - q.y ) ), b = xw > 0.5 ? normalize( vec3( gN.x, gN.y + q.y, gN.z - q.x * sign( gN.x + 1e-4 ) ) ) : normalize( vec3( gN.x + q.x, gN.y + q.y, gN.z ) );
          normal = normalize( mat3( viewMatrix ) * mix( a, b, sideW ) ); }`)
      .replace('#include <aomap_fragment>', /* glsl */`
        reflectedLight.indirectDiffuse *= gAO; reflectedLight.indirectSpecular *= gAO * gAO; reflectedLight.directDiffuse *= mix( 1.0, gAO, 0.4 );
        if( uMisc.x > 0.0 ){ vec3 cell = floor( vP * 46.0 ); float r = fract( sin( dot( cell, vec3( 12.9898, 78.233, 37.719 ) ) ) * 43758.5453 ); vec3 gd = normalize( vec3( fract( r * 7.13 ) - 0.5, 0.75, fract( r * 13.7 ) - 0.5 ) ); vec3 V = normalize( - vFogV ), H2 = normalize( V + uFogSun );
          reflectedLight.directSpecular += uFogSunCol * step( 0.93, r ) * pow( max( dot( gd, H2 ), 0.0 ), 90.0 ) * uMisc.x * smoothstep( 22.0, 6.0, length( vFogV ) ); }`);
  }, 'ground');
  return m;
}

// ------------------------------------------------------------------------------------------------ chunks
const CL = 40;
const NEAR = [4.6, 3.9, 3.3, 2.8, 2.4, 2.05, 1.75, 1.45, 1.1, 0.75, 0.4, 0, -0.4, -0.75, -1.1, -1.45, -1.75, -2.05, -2.4, -2.8, -3.3, -3.9, -4.6];
const MIDF = [-4.6, -5.6, -6.8, -8.2, -9.8, -11.6, -13.6, -16, -19, -22], MIDN = [16, 12.5, 10, 8.2, 6.8, 5.6, 4.6], FAR = [-22, -26, -31, -37, -44, -53, -64, -78, -95, -120, -155];
const idxCache = new Map();
function gridIndex(nx, nz, base) { const a = []; for (let j = 0; j < nz - 1; j++) for (let i = 0; i < nx - 1; i++) { const p = base + j * nx + i, q = p + 1, r = p + nx, s = r + 1; a.push(p, q, r, q, s, r); } return a; }

export class Terrain {
  // paint(c, out): c = {x, z, h, ny, d (distance from the trail edge), surf, n1, n2}; out = [w0, w1, w2, w3, r, g, b, wet]
  constructor(ground, material, paint, { cast = false } = {}) { this.g = ground; this.mat = material; this.paint = paint; this.chunks = new Map(); this.group = new THREE.Group(); this.group.name = 'Terrain'; this.queue = []; this.cast = cast; }
  build(ci) {
    const G = this.g, x0 = ci * CL, strips = [[NEAR, DX, 200, null], [MIDF, 0.8, 50, 'f'], [MIDN, 0.8, 50, 'n'], [FAR, 4, 10, 'x']], pos = [], nor = [], w = [], col = [], c = {}, out = new Float32Array(8);
    let vbase = 0, index = idxCache.get('i'); const mk = !index; if (mk) index = [];
    for (const [rows, dx, n, tag] of strips) {
      const nx = n + 1, nz = rows.length, ex = nx + 2, H = new Float32Array(ex * (nz + 2)), Z = [rows[0] * 2 - rows[1], ...rows, rows[nz - 1] * 2 - rows[nz - 2]];
      // the outer rows of a fine strip follow the coarser neighbour, so no cracks open
      const coarse = (x, z, s) => { const a = Math.floor((x - x0) / s + 1e-6) * s + x0, t = clamp01((x - a) / s); return t < 1e-4 ? G.H(a, z) : lerp(G.H(a, z), G.H(a + s, z), t); };
      for (let j = 0; j < nz + 2; j++) for (let i = 0; i < ex; i++) { const x = x0 + (i - 1) * dx, z = Z[j]; H[j * ex + i] = !tag && (j === 1 || j === nz) ? coarse(x, z, 0.8) : (tag === 'f' && j === nz) ? coarse(x, z, 4) : G.H(x, z); }
      for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
        const x = x0 + i * dx, z = rows[j], p = (j + 1) * ex + i + 1, h = H[p], sx = (H[p + 1] - H[p - 1]) / (2 * dx), sz = (H[p + ex] - H[p - ex]) / (Z[j + 2] - Z[j]), l = Math.hypot(sx, 1, sz);
        pos.push(x - x0, h, z); nor.push(-sx / l, 1 / l, -sz / l);
        c.x = x; c.z = z; c.h = h; c.ny = 1 / l; c.nx = -sx / l; c.d = Math.abs(z) - G.width(x); c.surf = SURF[G.track.surfaceAt(x)].id; c.n1 = noise2(x / 7.3, z / 6.1, 21); c.n2 = noise2(x / 1.7, z / 1.5, 22); out.fill(0); out[4] = out[5] = out[6] = 1; this.paint(c, out);
        const s = out[0] + out[1] + out[2] + out[3] || 1; for (let k = 0; k < 4; k++) w.push(Math.round(255 * clamp01(out[k] / s))); for (let k = 4; k < 7; k++) col.push(Math.round(255 * clamp01(out[k] * 0.5))); col.push(Math.round(255 * clamp01(out[7])));
      }
      if (mk) index.push(...gridIndex(nx, nz, vbase)); vbase += nx * nz;
    }
    if (mk) { index = new THREE.BufferAttribute(new Uint16Array(index), 1); idxCache.set('i', index); }
    const geo = new THREE.BufferGeometry(); geo.setIndex(index); geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3)); geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(nor), 3)); geo.setAttribute('aW', new THREE.BufferAttribute(new Uint8Array(w), 4, true));
    const ca = new Float32Array(col.length); for (let i = 0; i < col.length; i++) ca[i] = i % 4 === 3 ? col[i] / 255 : col[i] / 127.5; geo.setAttribute('color', new THREE.BufferAttribute(ca, 4)); geo.computeBoundingSphere();
    const m = new THREE.Mesh(geo, this.mat); m.position.x = x0; m.receiveShadow = true; m.castShadow = this.cast; m.matrixAutoUpdate = false; m.updateMatrix(); this.group.add(m); this.chunks.set(ci, m); return m;
  }
  // Makes sure x0..x1 is drawn; builds at most one chunk ahead of time per call
  update(x0, x1) {
    const a = Math.floor(x0 / CL), b = Math.floor(x1 / CL); for (let i = a; i <= b; i++) if (!this.chunks.has(i)) this.build(i);
    if (!this.chunks.has(b + 1) && this.idle !== false) this.build(b + 1);
    for (const [i, m] of this.chunks) { m.visible = i >= a && i <= b; if (i < a - 4 || i > b + 5) { m.geometry.dispose(); this.group.remove(m); this.chunks.delete(i); } }
  }
  clear() { for (const m of this.chunks.values()) { m.geometry.dispose(); this.group.remove(m); } this.chunks.clear(); }
}
