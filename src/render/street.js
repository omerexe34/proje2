// The street itself: a cross-section (pavement, kerb, riding lane, edge stones, cut-away wall towards the camera) drawn along the trail,
// with crisp steps and walls. A pixel costs two texture reads: the surface (already lit, with its shade version in the alpha channel) and a
// strip for the whole level that holds the light of the place: sun and shadow, bounce light, corners, dirt and markings.
import * as THREE from 'three';
import { U, FOG_V, SHADOW_V, SHADOW_F, MOOD, moody } from './globals.js';
import { CHUNK, PAGE, chunkOf, WET_V, WET_F } from './wet.js';

export { CHUNK, PAGE };
const NEUTRAL = (() => { const t = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1); t.needsUpdate = true; return t; })();

const VS = /* glsl */`
attribute vec2 uv2; varying vec2 vUv, vUs; varying mediump vec4 vFog;
${FOG_V}
${SHADOW_V}
#ifdef WET
${WET_V}
#endif
#ifdef RIM
  attribute vec2 aRim; varying vec4 vRim;
#endif
#ifdef TINTS
  attribute vec3 aTint; varying mediump vec3 vTint;
#endif
#ifdef SOIL
  varying mediump float vFar;
#endif
void main() {
  #ifdef SOIL
    highp vec3 eye = position - cameraPosition; highp float away = max( length( eye ), 0.01 ), fall = 0.0;
    #ifdef WET
      fall = aWet.y;
    #endif
    vFar = clamp( ( away - 6.0 ) * 0.14, 0.0, 1.0 ) * clamp( ( 0.46 - abs( eye.y - fall * eye.x ) / ( away * sqrt( 1.0 + fall * fall ) ) ) * 4.5, 0.0, 1.0 );      // (only where it is seen flat: not on the face of a hump)
  #endif
  #ifdef TINTS
    vTint = aTint;
  #endif
  #ifdef WET
    vWet = aWet;
    #if WET < 3
      wetCorner( position, aWet.y );
    #endif
  #endif
  #ifdef RIM
    vRim = vec4( position.x, - position.z, aRim );
  #endif
  vUv = uv; vUs = uv2; vFog = fogOf( position - cameraPosition ); vSh = shadowCoord( position ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }`;
const FS = /* glsl */`
uniform mediump sampler2D tile, strip; uniform mediump float uEarth; uniform vec3 uTint; uniform mediump vec3 uTurf; varying vec2 vUv, vUs; varying mediump vec4 vFog;
${SHADOW_F}
${MOOD}
#ifdef WET
${WET_F}
#endif
#ifdef RIM
  uniform mediump sampler2D ta, tb; uniform vec2 uS; uniform mediump vec3 uRA, uRB; varying vec4 vRim;
#endif
#ifdef TINTS
  varying mediump vec3 vTint;
  #define TINT vTint
#else
  #define TINT uTint
#endif
#ifdef SOIL
  varying mediump float vFar;
#endif
void main() {
  // - 0.35: as sharp as an exactly averaged picture; the smooth change between the mip levels alone is a little too soft. More would sparkle
  #ifdef SOIL
    // earth seen flat: a pebble lies there like a stroke across the trail, and thousands of them like combed straw. Farther away the picture is drawn out along the way, so that stones and cracks look as round as they do at the front wheel
    mediump vec4 t = vec4( 0.0 ), s = texture2D( strip, vUs ); if( vFar < 0.99 ) t = texture2D( tile, vUv, - 0.35 ); if( vFar > 0.01 ) t = mix( t, texture2D( tile, vec2( vUv.x * 0.375, vUv.y ), - 0.35 ), min( vFar * 1.02, 1.0 ) );
  #else
    mediump vec4 t = texture2D( tile, vUv, - 0.35 ), s = texture2D( strip, vUs );
  #endif
  #ifdef RIM
    // the hill beside it has its light at corners 0.75 m apart. Towards the border the light of the trail becomes as broad as that: a narrow ray of sun would end there in a straight line
    highp float fine = log2( max( 2048.0 * fwidth( vUs.x ), 2.0 ) );
    if( vRim.w > 0.4 ) {
      highp float c0 = 0.5 * floor( vUs.x * 2.0 ) + 0.0022; highp vec4 u = clamp( vUs.x + vec4( -0.0077, -0.0026, 0.0026, 0.0077 ), c0, c0 + 0.4956 );      // not beyond the end of this piece of the strip
      s = mix( s, 0.25 * ( textureLod( strip, vec2( u.x, vUs.y ), fine ) + textureLod( strip, vec2( u.y, vUs.y ), fine ) + textureLod( strip, vec2( u.z, vUs.y ), fine ) + textureLod( strip, vec2( u.w, vUs.y ), fine ) ), smoothstep( 0.4, 0.9, vRim.w ) );
    }
  #endif
  s.rgb = mix( s.rgb, dot( s.rgb, vec3( 0.30, 0.55, 0.15 ) ) * vec3( 1.12, 1.02, 0.90 ), uEarth * ( 1.0 - s.a ) );
  mediump float lit = heroLit(), sun = s.a * max( lit, uShade.w );
  #ifdef TURF
    t.rgb *= mix( vec3( 1.0 ), uTurf, smoothstep( -0.03, 0.05, t.g - t.r ) );      // the green share of the border: as dry as the grass beside it
  #endif
  #ifdef RIM
    // the ground of the hillside (hill.js, the same pictures at the same place) grows into the border: no straight line along the trail
    mediump vec4 ga = texture2D( ta, vRim.xy * uS.x, - 0.35 ), gb = texture2D( tb, vRim.xy * uS.y, - 0.35 ); mediump float gw = smoothstep( -0.22, 0.22, vRim.z - 0.5 + ( gb.a - ga.a ) * 0.5 );
    ga.rgb *= uRA; gb.rgb *= uRB; ga = mix( ga, gb, gw );
    #ifdef GROW
      mediump float reach = 0.13 * sin( vRim.y * 2.6 + 1.9 * sin( vRim.x * 0.83 ) );      // grass in the lane itself: tufts along the way. The other waves run the same over the whole width: stripes across the trail
    #else
      mediump float reach = 0.10 * sin( vRim.x * 0.61 + vRim.y * 1.7 + 2.3 * sin( vRim.x * 0.27 - vRim.y ) ) + 0.06 * sin( vRim.x * 1.63 - vRim.y * 2.1 );      // tongues of very different length, elsewhere on the left than on the right: one even wave was a comb of dark teeth in the distance
    #endif
    t = mix( t, ga, smoothstep( -0.14, 0.14, vRim.w - 0.58 + ( ga.a - t.a ) * min( 0.7, 2.3 - 2.3 * vRim.w ) + reach ) );      // at the border itself nothing but the hillside: pale dust of the trail stood there against its dry grass, in a line drawn with a ruler
  #endif
  mediump vec3 c = t.rgb * TINT * mix( uShadowC.rgb * t.a * 2.0, vec3( 1.0 ), sun ) * s.rgb * 2.0;
  c *= mix( vec3( 1.0 ), uShade.rgb, ( 1.0 - lit ) * max( s.a, uShade.w ) ); c = mood( c );
  #ifdef WET
    #ifdef RIM
      mediump float own = 1.0 - smoothstep( 0.25, 0.9, vRim.w + 1.6 * reach ); if( own > 0.01 ) c = mix( c, wetGround( c, t, vUs, s.a, lit ), own );      // the hillside has no wet look: the trail lets go of its own before the border, or damp ground would end there in a line drawn with a ruler
    #else
      c = wetGround( c, t, vUs, s.a, lit );
    #endif
  #endif
  #ifdef FEET
    c *= contact();
  #endif
  gl_FragColor = vec4( c * ( 1.0 - vFog.a ) + vFog.rgb, 1.0 );
}`;

export class Tiles {
  constructor(stage, look, base = 'assets/tiles/', wet = null) { this.stage = stage; this.wet = wet; this.base = `${base}${look}/`; this.mats = new Map(); this.jobs = []; this.strip = { value: NEUTRAL }; }
  // tint: one colour, or '*': every point brings its own (aTint); '*#…': the same, but a material apart
  get(name, feet = false, tint = '#ffffff', open = false) {
    const k = `${name}|${feet ? 1 : 0}|${tint}|${open ? 1 : 0}`; if (this.mats.has(k)) return this.mats.get(k); const q = this.stage.q, d = {}; if (tint[0] === '*') { d.TINTS = 1; tint = '#ffffff'; } if (moody.on) d.MOOD = 1; if (moody.turf && name === 'trailedge') d.TURF = 1; if (EARTH.has(name) && q.lod > 0.5) d.SOIL = 1; if (feet) d.FEET = 1; if (q.soft) d.SOFT = 1; const wet = !open && this.wet && !DRY.has(name) ? this.wet.uniforms(name) : null; if (wet) Object.assign(d, this.wet.defines(q)); const c = new THREE.Color().setHex(parseInt(tint.slice(1), 16), THREE.LinearSRGBColorSpace);
    const m = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, defines: d, uniforms: { ...U, tile: { value: this.texture(name) }, strip: open ? { value: NEUTRAL } : this.strip, uTint: { value: new THREE.Vector3(c.r, c.g, c.b) }, ...wet }, fog: false, toneMapped: false }); m.name = 'street_' + name; m.open = open; this.mats.set(k, m); return m;
  }
  texture(name) {
    this.tex = this.tex || new Map(); if (this.tex.has(name)) return this.tex.get(name); const t = new THREE.Texture(), q = this.stage.q; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.NoColorSpace; t.anisotropy = q.aniso; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.userData.shrink = true;          // 2048 pixels; a weak phone keeps half of them (QUALITY.pics.tile)
    this.jobs.push(new Promise((ok) => { const i = new Image(); i.onload = () => { t.image = i; t.needsUpdate = true; ok(true); }; i.onerror = () => { console.warn('no surface ' + name); t.image = NEUTRAL.image; ok(false); }; i.src = this.base + name + '.webp'; })); this.tex.set(name, t); return t;
  }
  setStrip(tex) { this.strip.value = tex || NEUTRAL; for (const m of this.mats.values()) if (!m.open) m.uniforms.strip = this.strip; }
  ready() { return Promise.all(this.jobs); }
  dispose() { for (const m of this.mats.values()) m.dispose(); for (const t of this.tex?.values() || []) t.dispose(); if (this.strip.value !== NEUTRAL) this.strip.value.dispose(); }
}
// Surfaces that only stand upright: no water there
const DRY = new Set(['stonewall', 'render', 'brick', 'ashlar', 'quay', 'earthwall', 'rockface', 'metal', 'planks']);
// Earth and gravel: no joints, nothing that has to keep its shape (SOIL in the shader)
const EARTH = new Set(['trail', 'trailedge', 'rockfloor', 'gravel']);
// Metres that one picture of a surface covers
export const TILE = { cobble: 3, slab: 3, step: 4, kerb: 4, stonewall: 2, render: 4, asphalt: 4, brick: 2, concrete: 4, quay: 4, ashlar: 3, limeslab: 3, limestep: 4, limekerb: 4, darkslab: 3, darkstep: 4, gravel: 2.5, metal: 1, planks: 2, trail: 4, trailedge: 4, forestfloor: 4, meadow: 4, rockface: 3, rockfloor: 4, earthwall: 3 };

const TAR = '#3b3b3f', WEED = '#4a5a3a';

// style.lanes[surface] = [{ z0, z1, h, tile, face }] from back to front; `face`: tile of the vertical side towards the camera
export class Street {
  constructor(world, style) {
    this.world = world; this.style = style; this.group = new THREE.Group(); this.group.name = 'Street'; this.chunks = []; this.parts = new Map(); const line = world.track.line; if (!line) return; let s = 0, c = null; const segs = [];
    for (let i = 0; i < line.n; i++) { const x0 = line.x[i], y0 = line.y[i], x1 = line.x[i + 1], y1 = line.y[i + 1], len = Math.hypot(x1 - x0, y1 - y0); if (len < 1e-5) continue; segs.push({ i, x0, y0, x1, y1, s0: s, s1: s + len, surf: line.surf[i], step: line.step[i], last: segs[segs.length - 1] }); s += len; }
    this.length = s; const long = this.chunk = chunkOf(s);
    // A piece of road that reaches over the end of its chunk is cut there. Uncut, its last metre or two shows one row of light, damp and puddles drawn out, and the next chunk begins with a ruler-straight line across the road.
    // Only where the light was baked for it (light.json: cut; __bake: tools/level.mjs is doing just that), because the strip has no light for the new pieces otherwise
    if (world.shine?.cut || globalThis.__bake) for (let i = 0; i < segs.length; i++) { const g = segs[i], e = (Math.floor((g.s0 + 1e-6) / long) + 1) * long, f = (e - g.s0) / (g.s1 - g.s0); if (f > 0.98 || g.step || g.x1 - g.x0 < 0.02) continue; const x = g.x0 + (g.x1 - g.x0) * f, y = g.y0 + (g.y1 - g.y0) * f; g.level = true; /* (a rest of a centimetre is not a wall: it stood across the road as a bright line of stone wall) */ segs.splice(i + 1, 0, { ...g, x0: x, y0: y, s0: e, last: g }); g.x1 = x; g.y1 = y; g.s1 = e; }
    for (const g of segs) { const k = Math.floor((g.s0 + 1e-6) / long); if (!c || c.k !== k) { c = { k, segs: [], parts: this.parts }; this.chunks.push(c); } c.segs.push(g); } for (const ch of this.chunks) this._build(ch); this._meshes();
  }
  // Place of a chunk on the light strip
  cell(k) { const P = PAGE, col = k % P.cols, row = Math.floor(k / P.cols); return { u: col * P.cw + P.pad, v: row * P.ch + P.pad }; }
  // (yellow lines, grey yards and pale kerbs beside the street are one part: their colour lies in the points, C)
  _part(ch, tile, feet, tint, open = false) { const k = `${tile}|${feet ? 1 : 0}|${open ? '*' : tint || '#ffffff'}|${open ? 1 : 0}`; let p = ch.parts.get(k); if (!p) ch.parts.set(k, p = { tile, feet, open, P: [], T: [], S: [], I: [], W: [], C: [], tints: new Set() }); p.tint = tint || '#ffffff'; p.tints.add(p.tint); return p; }
  // flat: 1 open ground, where water may stand (render/wet.js), 2 the tread of a step
  _quad(p, v, uv, us, flat = 0) { const n = p.P.length / 3, w = flat && !p.open ? this.world.wet : null, c = parseInt(p.tint.slice(1), 16); for (let i = 0; i < 4; i++) { p.C.push(c >> 16, c >> 8 & 255, c & 255, 255); p.P.push(...v[i]); p.T.push(...uv[i]); p.S.push(...us[i]); if (w) w.corner(p.W, v[i][0], v[i][2], flat > 1); else p.W.push(0, 0, 0, 0); } p.I.push(n, n + 1, n + 2, n, n + 2, n + 3); }
  _build(ch) {
    // What lies on the road or on a wall (row of kerb stones, tar, weed) has the light of the place under it. It must not be there while the light is baked, or it shades just that place and comes out black
    const bake = globalThis.__bake, tide = bake ? NaN : this.style.tide;
    const st = this.style, C = this.cell(ch.k), P = PAGE, L = this.chunk, su = (s) => (C.u + (Math.min(s, (ch.k + 1) * L + 0.2) - ch.k * L) / L * (P.cw - 2 * P.pad)) / P.w, sv = (z) => 1 - (C.v + (z - P.back) * P.zPx) / P.h, fv = (d) => 1 - (C.v + (P.front - P.back) * P.zPx + P.pad * 2 + Math.min(d, P.deep) * P.yPx) / P.h;
    for (const g of ch.segs) {
      const sec = st.section(g.surf, (g.x0 + g.x1) / 2, g); if (!sec) continue; const { x0, y0, x1, y1, s0, s1 } = g, steep = !g.level && Math.abs(x1 - x0) < 0.02, up = y1 > y0;
      const S0 = su(s0), S1 = su(s1), lv = (l, z) => sv(l.yard ? -5.3 : z);                              // open yards have plain daylight (see Tiles.get), the strip only covers the street itself
      for (const l of sec.lanes) {
        const h = l.h || 0, z0 = l.z0, z1 = l.z1, wall = steep ? l.wall /* (its own, where nobody sees it: one call less) */ || (g.step ? sec.riser || l.tile : sec.wall) : l.tile, t = TILE[wall] || 2, p = this._part(ch, wall, !steep && l.feet, l.tint, !!l.yard); let A, B, D, E;
        if (steep) { A = [-z0 / t, y0 / t]; B = [-z0 / t, y1 / t]; D = [-z1 / t, y1 / t]; E = [-z1 / t, y0 / t]; }
        else if (g.step && l.tile === (sec.stepTile || l.tile)) { const r = (g.i * 7919 % 97) % 8, o = (g.i * 131 % 61) / 61, f = up ? 1 : 0; A = [z0 / t + o, (r + f) / 8]; B = [z0 / t + o, (r + 1 - f) / 8]; D = [z1 / t + o, (r + 1 - f) / 8]; E = [z1 / t + o, (r + f) / 8]; }
        else { A = [s0 / t, -z0 / t]; B = [s1 / t, -z0 / t]; D = [s1 / t, -z1 / t]; E = [s0 / t, -z1 / t]; }
        // seen from above, counter-clockwise: front left, front right, back right, back left. The riding lane comes in strips of a metre (weak phones know the water only at the corners)
        const n = !steep && l.feet ? Math.max(1, Math.round((z1 - z0) / 0.9)) : 1, mid = (a, b, f) => (f <= 0 ? a : f >= 1 ? b : a.map((v, i) => v + (b[i] - v) * f)); for (let i = 0; i < n; i++) { const a = i / n, b = (i + 1) / n, za = z0 + (z1 - z0) * a, zb = i === n - 1 ? z1 : z0 + (z1 - z0) * b;
          const ha = l.h0 === undefined ? h : l.h0 + (h - l.h0) * a, hb = l.h0 === undefined ? h : l.h0 + (h - l.h0) * b /* h0: its height at z0, when it leans */; this._quad(p, [[x0, y0 + hb, zb], [x1, y1 + hb, zb], [x1, y1 + ha, za], [x0, y0 + ha, za]], [mid(A, E, b), mid(B, D, b), mid(B, D, a), mid(A, E, a)], [[S0, lv(l, zb)], [S1, lv(l, zb)], [S1, lv(l, za)], [S0, lv(l, za)]], steep ? 0 : g.step ? 2 : 1); } void up;
        if (steep && up && tide > y0 - 1 && tide < y1 && p.tile === 'quay') { const X = x0 - 0.008, m = Math.max(1, Math.round((z1 - z0) / 1.5)); for (let i = 0; i < m; i++) { const za = z0 + (z1 - z0) * i / m, zb = z0 + (z1 - z0) * (i + 1) / m; this._weed(p, tide, (z) => [X, z], za, zb, (z, y) => [-z / t, y / t], (z, y) => [su(s0 + Math.min(y, y1) - y0), lv(l, z)], y1); } }
        if (l.face && !steep) { const ft = l.face.tile, k = TILE[ft] || 2, fh = l.face.h, q = this._part(ch, ft, false, l.face.tint); this._quad(q, [[x0, y0 + h - fh, z1], [x1, y1 + h - fh, z1], [x1, y1 + h, z1], [x0, y0 + h, z1]], [[s0 / k, 0], [s1 / k, 0], [s1 / k, fh / k], [s0 / k, fh / k]], [[S0, sv(z1)], [S1, sv(z1)], [S1, sv(z1)], [S0, sv(z1)]]); }
      }
      // (where the surface changes, e.g. from cobble to asphalt, a flush row of kerb stones lies across the lane: no road ends in a ruler-straight cut)
      const j = bake ? null : st.joint; if (j?.tar && !steep && !g.step && g.last && !g.last.step && g.last.surf !== g.surf && (g.surf === j.tile || g.last.surf === j.tile) && g.last.surf !== 'water' && g.surf !== 'water') this._tar(ch, g, j, su, sv);
      else if (j && !j.tar && (!j.only || j.only === g.surf) /* only: the one surface that begins with such a row */ && !steep && !g.step && g.last && g.last.surf !== g.surf && !g.last.step) {
        const T = this.world.track, t = TILE[j.tile] || 4, p = this._part(ch, j.tile, false), n = Math.round((j.z1 - j.z0) / 0.9), y = (x) => T.street(x) + 0.006, a = x0 - j.w / 2, b = x0 + j.w / 2, ua = su(s0), ub = su(s0 + j.w / 2);
        for (let i = 0; i < n; i++) { const za = j.z0 + (j.z1 - j.z0) * i / n, zb = j.z0 + (j.z1 - j.z0) * (i + 1) / n; this._quad(p, [[a, y(a), zb], [b, y(b), zb], [b, y(b), za], [a, y(a), za]], [[zb / t, -j.v / t], [zb / t, -(j.v + j.w) / t], [za / t, -(j.v + j.w) / t], [za / t, -j.v / t]], [[ua, sv(zb)], [ub, sv(zb)], [ub, sv(za)], [ua, sv(za)]], 1); }
      }
      const F = sec.front; if (!F || steep) continue; const z = F.z ?? P.front, e = F.edge || 0.24, d = F.deep ?? P.deep, ek = TILE[F.edgeTile] || 4, wk = F.size /* metres of one picture, when it is to be larger here */ || TILE[F.tile] || 2, h = F.h || 0;
      if (e > 0) this._quad(this._part(ch, F.edgeTile, false), [[x0, y0 + h - e, z], [x1, y1 + h - e, z], [x1, y1 + h, z], [x0, y0 + h, z]], [[s0 / ek, 0.004], [s1 / ek, 0.004], [s1 / ek, 0.004 + e / ek], [s0 / ek, 0.004 + e / ek]], [[S0, fv(e)], [S1, fv(e)], [S1, fv(0)], [S0, fv(0)]]);
      const zz = z - (F.inset ?? 0.05); this._quad(this._part(ch, F.tile, false, F.tint), [[x0, y0 - d, zz], [x1, y1 - d, zz], [x1, y1 + h - e, zz], [x0, y0 + h - e, zz]], [[x0 / wk, (y0 - d) / wk], [x1 / wk, (y1 - d) / wk], [x1 / wk, (y1 + h - e) / wk], [x0 / wk, (y0 + h - e) / wk]], [[S0, fv(d)], [S1, fv(d)], [S1, fv(e)], [S0, fv(e)]]);
      if (tide < y0 - 0.4 && d > 10 && F.tile === 'quay') this._weed(this._part(ch, F.tile, false, F.tint), tide, (x) => [x, zz + 0.008], x0, x1, (x, y) => [x / wk, y / wk], (x, y) => [su(s0 + (x - x0) * (s1 - s0) / (x1 - x0)), fv(Math.min(y0, y1) - y)], y0);
    }
    if (!bake) st.wear?.(this, ch, su, sv);      // (worn edges: lips.js; as above not while the light is made)
  }
  // joint: { tar: true, tile: 'asphalt', z0, z1 }: where asphalt meets concrete it lies over the slab with a broken edge, the joint is filled with tar, cracks beside it are sealed with tar and two holes are patched. All of
  // it belongs to the part of the asphalt itself (darker by the colour of its points), so it costs no draw call
  _tar(ch, g, { tile, z0, z1 }, su, sv) {
    const T = this.world.track, t = TILE[tile], p = this._part(ch, tile, true), f = (g.s1 - g.s0) / (g.x1 - g.x0), X = g.x0, to = g.surf === tile ? -1 : 1, first = ch.k * this.chunk; let q = (g.i * 7919 + 13) % 2147483647; const r = () => ((q = q * 48271 % 2147483647) / 2147483647);
    const at = (x) => g.s0 + (x - X) * f, dye = (c) => { p.tint = c; p.tints.add(c); }, quad = (V, up) => { if ((V[1][0] - V[0][0]) * (V[2][1] - V[0][1]) - (V[1][1] - V[0][1]) * (V[2][0] - V[0][0]) > 0) V = [V[3], V[2], V[1], V[0]]; this._quad(p, V.map(([x, z]) => [x, T.street(x) + up, z]), V.map(([x, z]) => [at(x) / t, -z / t]), V.map(([x, z]) => [su(Math.max(at(x), first)), sv(z)]), 1); };
    // a line of tar along points [x, z], w wide, thinner and broader as it was poured
    const line = (P, w, up = 0.010) => { const N = P.map((c, i) => { const a = P[Math.max(0, i - 1)], b = P[Math.min(P.length - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, k = w * (0.55 + 0.9 * r()) / 2; return [-(b[1] - a[1]) / l * k, (b[0] - a[0]) / l * k]; }); dye(TAR); for (let i = 0; i + 1 < P.length; i++) quad([[P[i][0] - N[i][0], P[i][1] - N[i][1]], [P[i + 1][0] - N[i + 1][0], P[i + 1][1] - N[i + 1][1]], [P[i + 1][0] + N[i + 1][0], P[i + 1][1] + N[i + 1][1]], [P[i][0] + N[i][0], P[i][1] + N[i][1]]], up); };
    const n = Math.round((z1 - z0) / 0.14), E = []; let e = 0.18, gone = 0; for (let i = 0; i <= n; i++) { e = Math.min(0.40, Math.max(0.05, e + (r() - 0.5) * 0.13)); gone = gone > 0 ? gone - 1 : r() < 0.07 ? 3 : 0; E.push([X + to * (gone ? e * 0.35 : e), z0 + (z1 - z0) * i / n]); }
    dye('#ffffff'); for (let i = 0; i < n; i++) quad([[X - to * 0.06, E[i][1]], E[i], E[i + 1], [X - to * 0.06, E[i + 1][1]]], 0.006); line(E, 0.07);
    for (const [k, len] of [[0.16, 1.7], [0.52, 2.6], [0.83, 1.4]]) { const P = [E[Math.round(k * n)]]; let x = P[0][0], z = P[0][1], a = (r() - 0.5) * 0.9; for (let d = 0; d < len; d += 0.24) { a = a * 0.7 + (r() - 0.5) * 1.3; x -= to * 0.24 * Math.cos(a); z = Math.min(z1 - 0.1, Math.max(z0 + 0.1, z + 0.24 * Math.sin(a))); P.push([x, z]); } line(P, 0.04); }
    for (const [dx, z, w, d, c] of [[1.5, -3.1, 1.3, 0.95, '#b4b4b6'], [-2.9, 0.25, 1.9, 1.05, '#a2a2a5']]) { const x = X + to * dx, V = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => [x + u * w / 2 + (r() - 0.5) * 0.16, z + v * d / 2 + (r() - 0.5) * 0.14]); dye(c); quad(V, 0.006); line([...V, V[0]], 0.055); }
    p.tint = '#ffffff';
  }
  // Walls that stand in the sea (style.tide: its level): dark and green where the water reaches, fading out above in an uneven line. at(q) → [x, z] for q from `a` (left) to `b` (right); only the colour of the points differs
  _weed(p, tide, at, a, b, uv, us, top) {
    const old = p.tint, wave = (q) => 0.62 + 0.20 * Math.sin(q * 2.3 + 1.1) + 0.13 * Math.sin(q * 5.9 + 0.4), H = (q, k) => Math.min(top - 0.12, tide + (k ? wave(q) : 0.30 + 0.05 * Math.sin(q * 4.1))), rows = [[() => tide - 0.35, (q) => H(q, 0), WEED, WEED], [(q) => H(q, 0), (q) => H(q, 1), WEED, '#ffffff']];
    for (const [lo, hi, c0, c1] of rows) {
      const V = [[a, lo], [b, lo], [b, hi], [a, hi]].map(([q, f]) => { const [x, z] = at(q); return [q, x, f(q), z]; }), n = p.C.length; this._quad(p, V.map((v) => v.slice(1)), V.map((v) => uv(v[0], v[2])), V.map((v) => us(v[0], v[2])));
      [c0, c0, c1, c1].forEach((c, i) => [1, 3, 5].forEach((k, j) => { p.C[n + i * 4 + j] = parseInt(c.slice(k, k + 2), 16); })); p.tints.add(c0);
    } p.tint = old;
  }
  // One mesh per surface for the whole map: a street has few triangles, draw calls are what costs time on a phone
  _meshes() {
    for (const p of this.parts.values()) { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(p.P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(p.T, 2)); const u = new Uint16Array(p.S.length); for (let i = 0; i < u.length; i++) u[i] = Math.round(Math.min(1, Math.max(0, p.S[i])) * 65535); g.setAttribute('uv2', new THREE.BufferAttribute(u, 2, true)); if (this.world.wet) g.setAttribute('aWet', new THREE.BufferAttribute(Int16Array.from(p.W, (v) => Math.round(Math.min(1, Math.max(-1, v)) * 32767)), 4, true)); const many = p.tints.size > 1; if (many) g.setAttribute('aTint', new THREE.InterleavedBufferAttribute(new THREE.InterleavedBuffer(Uint8Array.from(p.C), 4), 3, 0, true)); p.C = null; g.setIndex(p.I); g.computeBoundingSphere(); const m = new THREE.Mesh(g, this.world.tiles.get(p.tile, p.feet, many ? (p.open || p.tint === '#ffffff' ? '*' : '*' + p.tint) /* (Karadeniz: grass grows into one of its two trails) */ : p.tint, p.open)); m.matrixAutoUpdate = false; m.renderOrder = 2; this.group.add(m); p.mesh = m; }
  }
  // The ground of the hillside grows into the outer lanes `tile`. side(x, z) → [weight of its second picture, share of the hillside], 0..1; u: uniforms ta, tb, uS, uRA, uRB
  rim(tile, side, u) {
    for (const p of this.parts.values()) { if (p.tile !== tile || !p.mesh) continue; const g = p.mesh.geometry, P = g.attributes.position, A = new Uint8Array(P.count * 4), m = p.mesh.material; for (let i = 0; i < P.count; i++) { const [w, k] = side(P.getX(i), P.getZ(i)); A[4 * i] = Math.round(255 * w); A[4 * i + 1] = Math.round(255 * k); } g.setAttribute('aRim', new THREE.InterleavedBufferAttribute(new THREE.InterleavedBuffer(A, 4), 2, 0, true)); if (!m.defines.RIM) { m.defines.RIM = 1; Object.assign(m.uniforms, u); m.needsUpdate = true; } }
  }
  dispose() { this.group.traverse((o) => o.geometry?.dispose()); }
}
