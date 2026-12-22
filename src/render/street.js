// The street itself: a cross-section (pavement, kerb, riding lane, edge stones, cut-away wall towards the camera) drawn along the trail,
// with crisp steps and walls. A pixel costs two texture reads: the surface (already lit, with its shade version in the alpha channel) and a
// strip for the whole level that holds the light of the place: sun and shadow, bounce light, corners, dirt and markings.
import * as THREE from 'three';
import { U, FOG_V, SHADOW_V, SHADOW_F } from './globals.js';

export const CHUNK = 40, PAGE = { w: 2048, h: 4096, cols: 2, cw: 1024, ch: 336, pad: 4, zPx: 24, yPx: 12, back: -6.4, front: 2.1, deep: 10 };
const NEUTRAL = (() => { const t = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1); t.needsUpdate = true; return t; })();

const VS = /* glsl */`
attribute vec2 uv2; varying vec2 vUv, vUs; varying vec4 vFog; varying vec3 vW;
${FOG_V}
${SHADOW_V}
void main() { vUv = uv; vUs = uv2; vW = position; vFog = fogOf( position - cameraPosition ); vSh = shadowCoord( position ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }`;
const FS = /* glsl */`
uniform sampler2D tile, strip; uniform vec4 uFeet, uHero; uniform vec3 uTint; varying vec2 vUv, vUs; varying vec4 vFog; varying vec3 vW;
${SHADOW_F}
float blob( vec2 p ) { vec3 d = vW - vec3( p, uHero.z ); return exp( - ( d.x * d.x * 9.0 + d.z * d.z * 42.0 + d.y * d.y * 14.0 ) ); }
void main() {
  vec4 t = texture2D( tile, vUv ), s = texture2D( strip, vUs ); vec3 hs = heroShadow( 1.0 ); float sun = s.a * clamp( ( hs.g - uShadowC.g ) / ( 1.0 - uShadowC.g ), 0.0, 1.0 );
  vec3 c = t.rgb * uTint * mix( uShadowC.rgb * t.a * 2.0, vec3( 1.0 ), sun ) * s.rgb * 2.0;
  #ifdef FEET
    c *= 1.0 - 0.55 * min( 1.0, blob( uFeet.xy ) + blob( uFeet.zw ) );
  #endif
  gl_FragColor = vec4( c * ( 1.0 - vFog.a ) + vFog.rgb, 1.0 );
}`;

export class Tiles {
  constructor(stage, look, base = 'assets/tiles/') { this.stage = stage; this.base = `${base}${look}/`; this.mats = new Map(); this.jobs = []; this.strip = { value: NEUTRAL }; }
  get(name, feet = false, tint = '#ffffff', open = false) {
    const k = `${name}|${feet ? 1 : 0}|${tint}|${open ? 1 : 0}`; if (this.mats.has(k)) return this.mats.get(k); const q = this.stage.q, d = {}; if (feet) d.FEET = 1; if (q.soft) d.SOFT = 1; const c = new THREE.Color().setHex(parseInt(tint.slice(1), 16), THREE.LinearSRGBColorSpace);
    const m = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, defines: d, uniforms: { ...U, tile: { value: this.texture(name) }, strip: open ? { value: NEUTRAL } : this.strip, uTint: { value: new THREE.Vector3(c.r, c.g, c.b) } }, fog: false, toneMapped: false }); m.name = 'street_' + name; m.open = open; this.mats.set(k, m); return m;
  }
  texture(name) {
    this.tex = this.tex || new Map(); if (this.tex.has(name)) return this.tex.get(name); const t = new THREE.Texture(), q = this.stage.q; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.NoColorSpace; t.anisotropy = q.aniso; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter;
    this.jobs.push(new Promise((ok) => { const i = new Image(); i.onload = () => { t.image = i; t.needsUpdate = true; ok(true); }; i.onerror = () => { console.warn('no surface ' + name); t.image = NEUTRAL.image; ok(false); }; i.src = this.base + name + '.webp'; })); this.tex.set(name, t); return t;
  }
  setStrip(tex) { this.strip.value = tex || NEUTRAL; for (const m of this.mats.values()) if (!m.open) m.uniforms.strip = this.strip; }
  ready() { return Promise.all(this.jobs); }
  dispose() { for (const m of this.mats.values()) m.dispose(); for (const t of this.tex?.values() || []) t.dispose(); if (this.strip.value !== NEUTRAL) this.strip.value.dispose(); }
}
// Metres that one picture of a surface covers
export const TILE = { cobble: 2, slab: 3, step: 4, kerb: 4, stonewall: 2, render: 4, asphalt: 4, brick: 2, concrete: 4, quay: 4, ashlar: 3, limeslab: 3, limestep: 4, limekerb: 4, darkslab: 3, darkstep: 4, gravel: 2.5, metal: 1, planks: 2, trail: 4, trailedge: 4, forestfloor: 4, meadow: 4, rockface: 3, earthwall: 3 };

// style.lanes[surface] = [{ z0, z1, h, tile, face }] from back to front; `face`: tile of the vertical side towards the camera
export class Street {
  constructor(world, style) {
    this.world = world; this.style = style; this.group = new THREE.Group(); this.group.name = 'Street'; this.chunks = []; this.parts = new Map(); const line = world.track.line; if (!line) return; let s = 0, c = null; const segs = [];
    for (let i = 0; i < line.n; i++) { const x0 = line.x[i], y0 = line.y[i], x1 = line.x[i + 1], y1 = line.y[i + 1], len = Math.hypot(x1 - x0, y1 - y0); if (len < 1e-5) continue; segs.push({ i, x0, y0, x1, y1, s0: s, s1: s + len, surf: line.surf[i], step: line.step[i] }); s += len; }
    this.length = s; for (const g of segs) { const k = Math.floor((g.s0 + 1e-6) / CHUNK); if (!c || c.k !== k) { c = { k, segs: [], parts: this.parts }; this.chunks.push(c); } c.segs.push(g); } for (const ch of this.chunks) this._build(ch); this._meshes();
  }
  // Place of a chunk on the light strip
  cell(k) { const P = PAGE, col = k % P.cols, row = Math.floor(k / P.cols); return { u: col * P.cw + P.pad, v: row * P.ch + P.pad }; }
  _part(ch, tile, feet, tint, open = false) { const k = `${tile}|${feet ? 1 : 0}|${tint || '#ffffff'}|${open ? 1 : 0}`; let p = ch.parts.get(k); if (!p) ch.parts.set(k, p = { tile, feet, tint, open, P: [], T: [], S: [], I: [] }); return p; }
  _quad(p, v, uv, us) { const n = p.P.length / 3; for (let i = 0; i < 4; i++) { p.P.push(...v[i]); p.T.push(...uv[i]); p.S.push(...us[i]); } p.I.push(n, n + 1, n + 2, n, n + 2, n + 3); }
  _build(ch) {
    const st = this.style, C = this.cell(ch.k), P = PAGE, su = (s) => (C.u + (Math.min(s, (ch.k + 1) * CHUNK + 0.2) - ch.k * CHUNK) / CHUNK * (P.cw - 2 * P.pad)) / P.w, sv = (z) => 1 - (C.v + (z - P.back) * P.zPx) / P.h, fv = (d) => 1 - (C.v + (P.front - P.back) * P.zPx + P.pad * 2 + Math.min(d, P.deep) * P.yPx) / P.h;
    for (const g of ch.segs) {
      const sec = st.section(g.surf, (g.x0 + g.x1) / 2, g); if (!sec) continue; const { x0, y0, x1, y1, s0, s1 } = g, steep = Math.abs(x1 - x0) < 0.02, up = y1 > y0;
      const S0 = su(s0), S1 = su(s1), lv = (l, z) => sv(l.yard ? -5.3 : z);                              // open yards have plain daylight (see Tiles.get), the strip only covers the street itself
      for (const l of sec.lanes) {
        const h = l.h || 0, z0 = l.z0, z1 = l.z1, wall = steep ? (g.step ? sec.riser || l.tile : sec.wall) : l.tile, t = TILE[wall] || 2, p = this._part(ch, wall, !steep && l.feet, l.tint, !!l.yard); let A, B, D, E;
        if (steep) { A = [-z0 / t, y0 / t]; B = [-z0 / t, y1 / t]; D = [-z1 / t, y1 / t]; E = [-z1 / t, y0 / t]; }
        else if (g.step && l.tile === (sec.stepTile || l.tile)) { const r = (g.i * 7919 % 97) % 8, o = (g.i * 131 % 61) / 61, f = up ? 1 : 0; A = [z0 / t + o, (r + f) / 8]; B = [z0 / t + o, (r + 1 - f) / 8]; D = [z1 / t + o, (r + 1 - f) / 8]; E = [z1 / t + o, (r + f) / 8]; }
        else { A = [s0 / t, -z0 / t]; B = [s1 / t, -z0 / t]; D = [s1 / t, -z1 / t]; E = [s0 / t, -z1 / t]; }
        // seen from above, counter-clockwise: front left, front right, back right, back left
        this._quad(p, [[x0, y0 + h, z1], [x1, y1 + h, z1], [x1, y1 + h, z0], [x0, y0 + h, z0]], [E, D, B, A], [[S0, lv(l, z1)], [S1, lv(l, z1)], [S1, lv(l, z0)], [S0, lv(l, z0)]]); void up;
        if (l.face && !steep) { const ft = l.face.tile, k = TILE[ft] || 2, fh = l.face.h, q = this._part(ch, ft, false, l.face.tint); this._quad(q, [[x0, y0 + h - fh, z1], [x1, y1 + h - fh, z1], [x1, y1 + h, z1], [x0, y0 + h, z1]], [[s0 / k, 0], [s1 / k, 0], [s1 / k, fh / k], [s0 / k, fh / k]], [[S0, sv(z1)], [S1, sv(z1)], [S1, sv(z1)], [S0, sv(z1)]]); }
      }
      const F = sec.front; if (!F || steep) continue; const z = F.z ?? P.front, e = F.edge || 0.24, d = F.deep ?? P.deep, ek = TILE[F.edgeTile] || 4, wk = TILE[F.tile] || 2, h = F.h || 0;
      if (e > 0) this._quad(this._part(ch, F.edgeTile, false), [[x0, y0 + h - e, z], [x1, y1 + h - e, z], [x1, y1 + h, z], [x0, y0 + h, z]], [[s0 / ek, 0.004], [s1 / ek, 0.004], [s1 / ek, 0.004 + e / ek], [s0 / ek, 0.004 + e / ek]], [[S0, fv(e)], [S1, fv(e)], [S1, fv(0)], [S0, fv(0)]]);
      const zz = z - (F.inset ?? 0.05); this._quad(this._part(ch, F.tile, false, F.tint), [[x0, y0 - d, zz], [x1, y1 - d, zz], [x1, y1 + h - e, zz], [x0, y0 + h - e, zz]], [[x0 / wk, (y0 - d) / wk], [x1 / wk, (y1 - d) / wk], [x1 / wk, (y1 + h - e) / wk], [x0 / wk, (y0 + h - e) / wk]], [[S0, fv(d)], [S1, fv(d)], [S1, fv(e)], [S0, fv(e)]]);
    }
  }
  // One mesh per surface for the whole map: a street has few triangles, draw calls are what costs time on a phone
  _meshes() {
    for (const p of this.parts.values()) { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(p.P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(p.T, 2)); const u = new Uint16Array(p.S.length); for (let i = 0; i < u.length; i++) u[i] = Math.round(Math.min(1, Math.max(0, p.S[i])) * 65535); g.setAttribute('uv2', new THREE.BufferAttribute(u, 2, true)); g.setIndex(p.I); g.computeBoundingSphere(); const m = new THREE.Mesh(g, this.world.tiles.get(p.tile, p.feet, p.tint, p.open)); m.matrixAutoUpdate = false; m.renderOrder = 2; this.group.add(m); p.mesh = m; }
  }
  dispose() { this.group.traverse((o) => o.geometry?.dispose()); }
}
