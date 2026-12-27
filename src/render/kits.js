// Scenery models with light baked into their pictures: loading, drawing, and thousands of placed copies.
// Material names from the baker: BK_* solid (alpha = paint mask: 1 as baked … 0.5 freely colourable), BA_* cut-out, BE_* glows at night.
import * as THREE from 'three';
import { U, FOG_V, SHADOW_V, SHADOW_F, WHITE, MOOD, moody } from './globals.js';
import { loadGLB, dropGLB } from '../core/assets.js';
import { bytes } from '../core/bytes.js';
import { rng, lerp, clamp01 } from '../core/math.js';
import { Skins, SKIN, SKIN_VD, SKIN_V, SKIN_FD, SKIN_F } from './skin.js';
import { remember } from './simple.js';
import { ANIMALS } from './animals.js';
import LIGHT from './lighter.js';

const VS = /* glsl */`
#ifdef MOVE
  attribute vec4 color; uniform float uTime; uniform vec4 uWind; uniform float uCheer;
#endif
attribute vec4 iA, iB, iC, iT;
varying vec2 vUv; varying vec4 vFog; varying vec3 vTint;
#ifdef LEAF
  varying vec3 vLeaf;
#endif
#ifdef GRAIN
  varying highp vec4 vGrain; varying mediump float vDap; uniform highp sampler2D uLine; uniform highp vec4 uLineAt;
#endif
#ifdef CARD
  varying highp vec3 vAt;
#endif
#ifdef SKIN
  ${SKIN_VD}
#endif
#ifdef PEEK
  varying highp vec3 vScr;
#endif
#ifdef MELT
  varying mediump float vMelt;
#endif
${FOG_V}
#ifdef SHADOW
${SHADOW_V}
#endif
void main() {
  vec4 p = vec4( position, 1.0 ); vec3 w = vec3( dot( iA, p ), dot( iB, p ), dot( iC, p ) );
  #ifdef MOVE
    float k = fract( iT.w ), ph = k * 6.283 + dot( w.xz, vec2( 0.13, 0.21 ) ), g = 0.6 + 0.4 * sin( uTime * 1.1 + ph * 1.3 ) + 0.25 * sin( uTime * 2.7 + ph * 3.1 );
    w.xz += uWind.xy * uWind.z * color.r * ( 0.16 * g + 0.05 * sin( uTime * 5.3 + w.y * 2.1 + ph * 5.0 ) ); w.y -= color.r * color.r * 0.03 * g;
    float f = fract( uTime * ( 1.42 + 0.34 * k ) + ph * 0.5 + color.g * 3.7 ), up = f * 1.7241 - 0.7241, hop = color.g * max( uCheer - 0.3, 0.0 ) * 0.42;      // spectators: bend their knees, jump, land; everybody in a group in his own time
    w.y += hop * ( up > 0.0 ? 4.0 * up * ( 1.0 - up ) : - 0.42 * sin( f * 7.48 ) * color.a ); w.x += color.b * ( 0.35 + 0.65 * uCheer ) * 0.17 * sin( uTime * ( 7.0 + 2.0 * k ) + ph * 2.0 );
  #endif
  vUv = uv; vTint = iT.rgb;
  #ifdef GRAIN
    vGrain = vec4( w, position.y );
    { float on = smoothstep( -4.4, -3.7, w.z ) * smoothstep( 2.2, 1.4, w.z ) * uLineAt.w; vDap = on * ( 1.0 - texture2D( uLine, vec2( ( w.x + w.z * uLineAt.z - uLineAt.x ) * uLineAt.y, 0.5 ) ).r ); }      // the shade of the trees runs on over a ramp (Kits.dapple)
  #endif
  #ifdef CARD
    vAt = w - cameraPosition;
  #endif
  #ifdef SKIN
    ${SKIN_V}
  #endif
  #ifdef CUT
    vTint = mix( vec3( 1.0 ), vec3( 0.50, 0.56, 0.62 ), floor( iT.w ) / 16.0 );      // plants in the shade of a tree (e.sun)
    #ifdef LEAF
      vLeaf = iT.rgb;
    #endif
  #endif
  vFog = fogOf( w - cameraPosition );
  #ifdef SHADOW
    vSh = shadowCoord( w );
  #endif
  gl_Position = projectionMatrix * viewMatrix * vec4( w, 1.0 );
  #ifdef PEEK
    vScr = gl_Position.xyw;
  #endif
  #ifdef MELT
    vMelt = smoothstep( MELT.x, MELT.y, position.y );
  #endif
}`;
const FS = /* glsl */`
// (colours are worked out in half precision: twice as fast on the chip of a phone, and more than a screen can show)
uniform mediump sampler2D map; uniform mediump vec4 uMix; varying vec2 vUv; varying mediump vec4 vFog; varying mediump vec3 vTint;
${MOOD}
#ifdef LEAF
  uniform mediump vec3 uDry; varying mediump vec3 vLeaf;
#endif
#ifdef GRAIN
  uniform sampler2D uGrain; varying highp vec4 vGrain; varying mediump float vDap;
  #ifdef PAVE
    uniform sampler2D uPave;
  #endif
#endif
#ifdef SHADOW
${SHADOW_F}
#endif
#ifdef CARD
  varying highp vec3 vAt;
#endif
#ifdef SKIN
  ${SKIN_FD}
#endif
#ifdef PEEK
  uniform highp vec4 uPeek; uniform highp float uPeekD; varying highp vec3 vScr;
#endif
#ifdef MELT
  varying mediump float vMelt;
#endif
void main() {
  #ifdef PEEK
    // a banner or a washing line between the camera and the rider: a soft window around him, wider the nearer it comes, and right in front of the lens it is gone
    #if PEEK > 1
      // what hangs over the whole street (gates, arches, washing lines) would still cover the way ahead: once the rider has passed below it, all of it dissolves, before the camera gets there (within half a metre of way: a longer passage left single dots of it hanging in the bright sky)
      if( 2.0 * ( uPeekD + 0.08 - vScr.z ) > fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) ) ) discard;
    #endif
    if( vScr.z < uPeekD ) { highp vec2 q = ( vScr.xy / max( vScr.z, 0.01 ) - uPeek.xy ) * uPeek.zw; highp float k = clamp( ( vScr.z - 0.9 ) / max( uPeekD - 0.9, 0.1 ), 0.0, 1.0 ), e = dot( q, q ) * k * k;
      if( 8.0 * ( 0.90 - e ) > fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) ) ) discard; }
  #endif
  mediump float a = 1.0;
  #ifdef SKIN
    ${SKIN_F}
  #else
    mediump vec4 t = texture2D( map, vUv );
    #ifdef GRAIN
      // seen from close up the baked picture is soft: clearer edges. Before the paint of the copy is laid on, which the softer picture does not have: afterwards every painted steel box came out half as bright as its paint
      vec3 wide = texture2D( map, vUv, 2.0 ).rgb; t.rgb = max( t.rgb + ( t.rgb - wide ) * 0.7, t.rgb * 0.5 );
    #endif
  #endif
  #ifdef CARD
    // a flat picture of a tree seen almost from its edge would be a curtain of squeezed leaves: it dissolves, the dark leaves first
    if( abs( dot( normalize( cross( dFdx( vAt ), dFdy( vAt ) ) ), normalize( vAt ) ) ) < 0.62 - 0.55 * min( t.g, 0.55 ) ) discard;
  #endif
  #ifdef LEAF
    // autumn: only what is leaf green changes its colour, not the bark, not a painted sign. Leaves take the colour of their own tree, moss and grass on roofs and rocks that of the map
    mediump float lm = max( t.g, 0.05 ), leaf = clamp( ( t.g - t.r ) / lm * 6.0, 0.0, 1.0 ) * clamp( ( t.r - t.b ) / lm * 4.0, 0.0, 1.0 );
  #endif
  #ifdef BOX
    #ifdef A2C
      a = clamp( ( t.a - 0.4 ) / max( fwidth( t.a ), 1e-4 ) + 0.5, 0.0, 1.0 ); if( a < 0.02 ) discard;
    #else
      if( t.a < 0.4 ) discard;
    #endif
    t.rgb /= clamp( t.a * 1.25, 0.2, 1.0 ); t.rgb *= mix( vec3( 1.0 ), vTint, clamp( ( 1.0 - t.a ) * 5.0, 0.0, 1.0 ) );
  #elif defined( CUT )
    #ifdef A2C
      a = clamp( ( t.a - 0.5 ) / max( fwidth( t.a ), 1e-4 ) + 0.5, 0.0, 1.0 ); if( a < 0.02 ) discard;
    #else
      if( t.a < 0.5 ) discard;
    #endif
    t.rgb *= vTint;
    #ifdef LEAF
      t.rgb *= mix( vec3( 1.0 ), vLeaf, leaf );
    #endif
  #else
    t.rgb *= mix( vec3( 1.0 ), vTint, clamp( ( 1.0 - t.a ) * 2.0, 0.0, 1.0 ) );
    #ifdef GRAIN
      t.rgb *= mix( vec3( 1.0 ), vec3( 0.42, 0.45, 0.50 ), vDap );
    #endif
    #ifdef LEAF
      t.rgb *= mix( vec3( 1.0 ), uDry, leaf );
    #endif
  #endif
  #ifdef GRAIN
    // the grain of the material
    vec3 n = abs( cross( dFdx( vGrain.xyz ), dFdy( vGrain.xyz ) ) ); vec2 at = n.y > 0.8 * max( n.x, n.z ) ? vGrain.xz : n.z > 0.8 * n.x ? vGrain.xy : vGrain.zy;      // (0.8: a bevel of 45 degrees must not waver between two sides)
    #ifdef PAVE
      // the walked surface: the same crisp stones as in the street, in the light of the baked picture
      float flat_ = smoothstep( 1.1, 1.5, n.y / ( n.x + n.z + 1e-9 ) );          // (its bevelled edge keeps the baked picture)
      if( abs( vGrain.w - ( PAVE ) ) < 0.08 && flat_ > 0.0 ) { vec3 m = texture2D( uPave, at / 3.0, 12.0 ).rgb; t.rgb = mix( t.rgb, texture2D( uPave, at / 3.0 ).rgb * texture2D( map, vUv, 4.0 ).rgb / max( m, vec3( 0.05 ) ), flat_ ); }
    #endif
    #ifdef SKIN
      if( fine < 1.0 ) t.rgb *= 1.0 + ( 0.36 * texture2D( uGrain, at * 0.8 ).r - 0.18 ) * ( 1.0 - fine ) * min( vSkinK.x * 6.0, 1.0 );          // (further off, where the fine structure is not there yet; nothing on glass)
    #else
      t.rgb *= 0.82 + 0.36 * texture2D( uGrain, at * 0.8 ).r;
    #endif
  #endif
  #ifdef DIM
    t.rgb *= DIM;
  #endif
  #ifdef SHADOW
    t.rgb *= heroShadow( uMix.x );
  #endif
  #if defined( SHOT ) && ! defined( CUT )
    a = 0.6 + 0.4 * t.a;                                            // the paint mask goes along into the picture of the house
  #endif
  #ifdef MELT
    a *= vMelt;                                                    // the foot of a far rock dissolves in the mist it stands in (balloons.js)
  #endif
  gl_FragColor = vec4( mood( t.rgb * uMix.y ) * ( 1.0 - vFog.a ) + vFog.rgb, a );
}`;
export const cheer = { value: 0.25 };
// A small repeating picture of stone and wood grain: only differences from the mean, so it disappears by itself in the distance
// The share of sunlight along the trail (light.json: at the height of the rider, so on top of the ramps). What one rides on was baked in the open: in the forest it shone in the middle of the shade
const LINE = { tex: { value: WHITE }, at: { value: new THREE.Vector4(0, 1, 0, 0) } };
let GRAIN = null; function grainOf() {
  if (GRAIN) return GRAIN; const n = 256, r = rng(991), H = new Float32Array(n * n), D = new Uint8Array(n * n * 2);
  for (const [c, k] of [[16, 0.5], [32, 0.7], [64, 0.8], [128, 0.8], [256, 0.7]]) { const v = Float32Array.from({ length: c * c }, () => r() - 0.5), q = c / n; for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const X = x * q, Y = y * q, i = Math.floor(X), j = Math.floor(Y), f = X - i, g = Y - j, a = v[j * c + i], b = v[j * c + (i + 1) % c], d = v[(j + 1) % c * c + i], e = v[(j + 1) % c * c + (i + 1) % c]; H[y * n + x] += k * ((a + (b - a) * f) * (1 - g) + (d + (e - d) * f) * g); } }
  for (let i = 0; i < 260; i++) { const x = Math.floor(r() * n), y = Math.floor(r() * n), R = 1 + Math.floor(r() * 2.4), k = r() < 0.75 ? -0.9 : 0.5; for (let b = -R; b <= R; b++) for (let a = -R; a <= R; a++) if (a * a + b * b <= R * R) H[((y + b + n) % n) * n + (x + a + n) % n] += k * (1 - (a * a + b * b) / (R * R + 1)); }      // pores and chips
  let m = 0, s = 0; for (const h of H) m += h / H.length; for (const h of H) s += (h - m) ** 2 / H.length; s = Math.sqrt(s); for (let i = 0; i < H.length; i++) D[i * 2] = D[i * 2 + 1] = Math.max(0, Math.min(255, 128 + (H[i] - m) / s * 30));
  GRAIN = new THREE.DataTexture(D, n, n, THREE.RGFormat); GRAIN.wrapS = GRAIN.wrapT = THREE.RepeatWrapping; GRAIN.minFilter = THREE.LinearMipmapLinearFilter; GRAIN.magFilter = THREE.LinearFilter; GRAIN.generateMipmaps = true; GRAIN.anisotropy = 4; GRAIN.name = 'grain'; GRAIN.needsUpdate = true; return GRAIN;
}

export function bakedMaterial(map, { cut = false, move = false, shadow = true, soft = true, a2c = true, glow = 1, dim = null, box = false, shot = false, grain = false, pave = null, card = false, peek = false, skin = false } = {}) {
  const defines = {}; if (skin) defines.SKIN = 1; if (peek) defines.PEEK = +peek; if (card) defines.CARD = 1; if (moody.on) defines.MOOD = 1; if (moody.leaf && !box) defines.LEAF = 1; if (grain) defines.GRAIN = 1; if (pave) defines.PAVE = pave.y.toFixed(2); if (box) { defines.BOX = 1; if (a2c) defines.A2C = 1; } if (shot) defines.SHOT = 1; if (dim) defines.DIM = `vec3( ${dim.map((q) => q.toFixed(3)).join(', ')} )`; if (cut) { defines.CUT = 1; if (a2c) defines.A2C = 1; } if (move) defines.MOVE = 1; if (shadow) defines.SHADOW = 1; if (soft) defines.SOFT = 1;
  const m = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, defines, uniforms: { ...U, map: { value: map || WHITE }, uMix: { value: new THREE.Vector4(1, glow, 0, 0) }, uCheer: cheer, ...(grain ? { uGrain: { value: grainOf() }, uLine: LINE.tex, uLineAt: LINE.at } : null), ...(pave ? { uPave: { value: pave.tile } } : null), ...(skin ? SKIN : null) }, fog: false, toneMapped: false, side: cut ? THREE.DoubleSide : THREE.FrontSide }); m.alphaToCoverage = (cut || box) && a2c; return m;
}

// Simpler versions for the distance: same points and pictures, fewer triangles. Without the helper (very old browsers) everything stays as it is.
let simp = null; export const simplifier = () => simp || (simp = import('three/addons/libs/meshopt_simplifier.module.js').then(async (m) => { await m.MeshoptSimplifier.ready; return m.MeshoptSimplifier.supported ? remember(m.MeshoptSimplifier) : null; }).catch(() => null));
// err: how far (m) a wall may move, keep: share of the triangles that stay in any case (thin things like a lamp post would be gone otherwise), bars: so many at the end of the list are bars of a
// railing or a window and stay as they are (tools/bake/lighter.py puts them there): they have no thickness to give away, every railing was gone from 14 m on
// Cats, gulls and pigeons that are part of a model (animals.js: boxes round them). A wall may move by seven centimetres, and for a cat that is its whole head: from 14 m on they sat there without one.
// They are simplified by themselves, by one and a half centimetres (cow and donkey by three), and go back into the list before the bars; that costs no more triangles than their ruins did
function simpler(S, g, err, uvw, keep, joins, bars = 0) {
  const A = g.userData.animals, U = g.attributes.uv; if (!A || !U || !err) return plainer(S, g, err, uvw, keep, joins, bars); const I = g.index.array, P = g.attributes.position.array, m = I.length - bars * 3, own = [], rest = [];
  const at = (i) => A.some((b) => Math.abs(P[i * 3] - b[0]) < b[3] && Math.abs(P[i * 3 + 1] - b[1]) < b[4] && Math.abs(P[i * 3 + 2] - b[2]) < b[5]); for (let t = 0; t < I.length; t += 3) (t < m && at(I[t]) && at(I[t + 1]) && at(I[t + 2]) ? own : rest).push(I[t], I[t + 1], I[t + 2]);
  if (!own.length) return plainer(S, g, err, uvw, keep, joins, bars); const r = plainer(S, indexed(g, rest), err, uvw, keep, joins, bars), K = r ? r.index.array : rest, e = K.length - bars * 3, uv = new Float32Array(U.array.length); for (let i = 0; i < uv.length; i++) uv[i] = U.array[i] / 65535;
  const [J] = S.simplifyWithAttributes(Uint32Array.from(own), P, 3, uv, 2, [0.5, 0.5], null, 0, Math.min(0.03, 0.01 + 0.018 * Math.max(A[0][3], A[0][4], A[0][5])) * (err > 0.1 ? 1.25 : 1) /* (the mirror shows this version from three metres away) */, ['ErrorAbsolute', 'Permissive']); if (J.length + K.length > I.length * 0.9) return null;
  const o = indexed(g, [...K.slice(0, e), ...J, ...K.slice(e)]); o.userData.animals = A; return o;
}
function plainer(S, g, err, uvw = 1.5, keep = 0, joins = false, bars = 0) {
  const I = g.index.array, P = g.attributes.position.array, U = g.attributes.uv; if (!U || !err || I.length < 900) return null; const n = P.length / 3, uv = new Float32Array(n * 2); for (let i = 0; i < n * 2; i++) uv[i] = U.array[i] / 65535;
  const m = I.length - bars * 3; let [J] = S.simplifyWithAttributes(new Uint32Array(m < I.length ? I.subarray(0, m) : I), P, 3, uv, 2, [uvw, uvw], null, Math.round(I.length * keep / 3) * 3, err, joins ? ['ErrorAbsolute', 'LockBorder'] : ['ErrorAbsolute', 'Prune']); if (!J.length || J.length + bars * 3 > I.length * 0.8) return null; if (bars) { const K = new Uint32Array(J.length + bars * 3); K.set(J); K.set(I.subarray(m), J.length); J = K; } const r = new THREE.BufferGeometry(); for (const k in g.attributes) r.setAttribute(k, g.attributes[k]); r.setIndex(new THREE.BufferAttribute(n < 65536 ? new Uint16Array(J) : J, 1)); return r;
}

// Spectators, the only things with thousands of triangles that stand about by the dozen: complete up to 12 m, up to 27 m 1250 triangles for each person (nothing moves by more than about 2 cm), from there
// on and in the mirror 350 to 450 (up to 7 cm). uvw: what a shift in the picture counts (m for its whole width). Permissive: also across the borders between two pieces of the picture, else nobody gets below 900.
// People who are light from the start (tea pickers, sightseers: below 1800) keep 700: with 440 the scarf lay over half of the face.
// The cloth of a banner (known by its sway) keeps the middle version: a coarser one mixes its writing with its back
const folks = (S, M) => {
  const n = M.people || 1, cloth = (g, I, on) => { const C = g.attributes.color, r = []; for (let t = 0; t < I.length; t += 3) if ((M.text && [0, 1, 2].every((k) => Math.abs(C.getZ(I[t + k]) - 0.35) < 0.003)) === on) r.push(I[t], I[t + 1], I[t + 2]); return r; };
  M.far = M.parts.map((p) => ({ geometry: indexed(p.geometry, fewer(S, p.geometry, p.geometry.index.array, 3750 * n, 0.03, 4, [])), material: p.material }));
  M.mini = M.parts.map((p, i) => { const g = p.geometry, C = !!M.text, I = g.index.array, L = C ? cloth(g, I, false) : I, few = n < 4 && I.length < (n > 1 ? 4500 : 5400) * n; return { geometry: indexed(g, [...whole(g, L, fewer(S, g, L, few ? 2100 * n : (C ? 990 : 1050) * n + 270, few ? 0.05 : 0.07, 6, ['Permissive'])), ...(C ? cloth(g, M.far[i].geometry.index.array, true) : [])]), material: p.material }; });
  M.close = 12; M.step = 1.3;
};
// Beyond 25 m a triangle could have its corners in two pieces of the picture (Permissive goes across their borders): 3 to 8 % of every person were stripes of all colours, at the cuffs, chins and shoes.
// Such a triangle goes back to one piece: its strange corners move to the nearest point of that piece, 2 to 3 cm away as a rule (nothing within 12 cm: left as it is)
const whole = (g, I, J) => {
  const P = g.attributes.position.array, n = P.length / 3, G = new Int32Array(n), f = (i) => { while (G[i] !== i) i = G[i] = G[G[i]]; return i; }, own = new Map(); if (J === I) return J; for (let i = 0; i < n; i++) G[i] = i;
  for (let t = 0; t < I.length; t += 3) { const a = f(I[t]); G[f(I[t + 1])] = a; G[f(I[t + 2])] = a; } for (let i = 0; i < n; i++) G[i] = f(i);
  for (let t = 0; t < J.length; t += 3) {
    if (G[J[t]] === G[J[t + 1]] && G[J[t]] === G[J[t + 2]]) continue; const T = [J[t], J[t + 1], J[t + 2]]; let best = null, least = 0.12;
    for (const a of new Set(T.map((i) => G[i]))) {
      let l = own.get(a), far = 0; if (!l) { l = []; for (let k = 0; k < n; k++) if (G[k] === a) l.push(k); own.set(a, l); }
      const N = T.map((i) => { if (G[i] === a) return i; const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2]; let q = i, d = 1; for (const k of l) { const e = far3(P[k * 3] - x, P[k * 3 + 1] - y, P[k * 3 + 2] - z); if (e < d) { d = e; q = k; } } far += d; return q; });
      if (far < least && N[0] !== N[1] && N[1] !== N[2] && N[0] !== N[2]) { least = far; best = N; }
    }
    if (best) for (let k = 0; k < 3; k++) J[t + k] = best[k];
  }
  return J;
};
const indexed = (g, J) => { const r = new THREE.BufferGeometry(); for (const k in g.attributes) r.setAttribute(k, g.attributes[k]); r.setIndex(new THREE.BufferAttribute(g.attributes.position.count < 65536 ? Uint16Array.from(J) : Uint32Array.from(J), 1)); return r; };
// Faces, hair and hands are two to three times as sharp in the picture as the clothes: by this they are known, and their shape counts as much more (their place once more as an attribute)
const far3 = (x, y, z) => Math.sqrt(x * x + y * y + z * z);          // (to the last digit the same on every machine, which Math.hypot is not: simple.js)
function fewer(S, g, I, count, err, uvw, more) {
  const P = g.attributes.position.array, U = g.attributes.uv; if (!U || I.length <= count) return I; const n = P.length / 3, A = new Float32Array(n * 5), D = new Float32Array(I.length / 3), k = new Float32Array(n); for (let i = 0; i < n; i++) { A[i * 5] = U.array[i * 2] / 65535; A[i * 5 + 1] = U.array[i * 2 + 1] / 65535; }
  for (let t = 0; t < I.length; t += 3) { let p = 1e-6, u = 0; for (let e = 0; e < 3; e++) { const a = I[t + e], b = I[t + (e + 1) % 3]; p += far3(P[a * 3] - P[b * 3], P[a * 3 + 1] - P[b * 3 + 1], P[a * 3 + 2] - P[b * 3 + 2]); u += far3(A[a * 5] - A[b * 5], A[a * 5 + 1] - A[b * 5 + 1], 0); } D[t / 3] = u / p; }
  const mid = Float32Array.from(D).sort()[D.length * 0.4 | 0] || 1; for (let t = 0; t < I.length; t++) k[I[t]] = Math.max(k[I[t]], Math.min(1.6, Math.max(0, D[t / 3 | 0] / mid - 1.2))); for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) A[i * 5 + 2 + c] = P[i * 3 + c] * k[i];
  const [J] = S.simplifyWithAttributes(Uint32Array.from(I), P, 3, A, 5, [uvw, uvw, 1, 1, 1], null, count, err, ['ErrorAbsolute', ...more]); return J.length ? J : I;
}

// What is ridden on lies in the middle of the picture: at 7 cm the eaves, the edge of a sheet and the top of a gutter board were gone (5 % of a roof), one saw into it from 10 to 20 m away
const fine = (M) => /^(roof|bridge)$/.test(M.kind) && !/^container|_far/.test(M.name);          // (not the containers: a port full of them would cost 70 000 triangles)
// Roofs and terraces with ten thousand and more triangles: 3.5 cm are not seen from 15 m on, 7 cm (what a house loses from 21 m on) not from 27 m on nor in the mirror
const ROOF = 34;      // (see load())
const heavy = (M) => fine(M) && !!M.far && M.parts.reduce((n, p) => n + p.geometry.index.count, 0) > 27000;

// Steel boxes that stand about by the hundred: from further off they are boxes with their own pictures on all sides, like the houses (see boxes())
const BOX = /^container_\d/;

// Lines with lamps, flags or washing: at 7 … 12 cm the lamps were gone and the cable was a broad black ribbon between the few points that were left
const wire = (M) => /^(cross|hang|hanging)$/.test(M.kind);
// How far (m) a corner may lie from where it was: about two points of a phone's screen at the place where the lighter version takes over (1 mm for each metre there). At 7 to 12 cm for everything the fruit was
// gone from the crates, the simits from the cart, cars had holes for lamps and the cloth of a barrier showed its back through its front. Whole houses, trees and hills may lose more: nothing on them is that small
const BIG = /^(house|large|low|shops|far|tree|plant|hedge|tunnel|gate|quay)$/;

const some = (base, work) => { const r = base.map((p) => work(p)); return r.some((g) => g) ? r.map((g, i) => (g ? { geometry: g, material: base[i].material } : base[i])) : null; };

// After 10 ms of work the page gets a moment: the loading bar moves and touches are answered
let busy = 0; export const breath = async () => { if (performance.now() - busy < 10) return; await new Promise((r) => setTimeout(r)); busy = performance.now(); };
// What hangs over the street or stands so close to it that it comes between the camera and the rider
const OVER = /^(checkpoint_gate|start_gate|finish_arch|lamp_|bulbs_|gantry)|_cross$/, WHOLE = /^(checkpoint_gate|start_gate|finish_arch)|_cross$/;      // (WHOLE: these dissolve as a whole)
// One model of a kit: { name, parts: [{ geometry, material }], w, h, d, x0, … extras }
export class Kits {
  constructor(stage, { base = 'assets/models/', dim = {}, err = 0.07, coarse = null /* { kind: err } */, near = 26 } = {}) { this.stage = stage; this.dim = dim; this.err = err; this.coarse = coarse; this.thin = near * 0.001; this.base = base; this.models = new Map(); this.mats = new Map(); this.missing = new Set(); this.late = []; this.sun = new THREE.Vector3(0.5, 0.7, 0.5); this.skins = Skins.load(stage.q).then((s) => { if (s) stage.renderer.initTexture(SKIN.uSkin.value); return (this.skins2 = s); }); }
  async load(name) {
    let g; try { g = await loadGLB(name.includes('/') ? name : `${this.base}kit_${name}.glb`, true); } catch (e) { console.warn(`kit ${name}: ${e.message}`); (this.failed = this.failed || []).push(name); return false; } const q = this.stage.q, trim = await trims(), skins = await this.skins, kit = 'kit_' + name.replace(/^.*\/|\.glb$/g, ''); g.scene.updateMatrixWorld(true);
    for (const { o, key: at } of partsOf(g.scene)) {
      await breath(); const src = o.material, cut = src.name.startsWith('BA_'), move = !!o.geometry.attributes.color, top = (() => { const u = root(o, g.scene).userData; return !cut && u.kind !== 'vehicle' /* painted sheet metal: with the grain of stone it looked like felt */ && !!(u.top || u.surf || u.lip || /^(roof|ramp|ride|bridge)$/.test(u.kind)); })(), peek = WHOLE.test(root(o, g.scene).name) ? 2 : OVER.test(root(o, g.scene).name) ? 1 : 0, key = src.uuid + (move ? 'm' : '') + (top ? 'g' : '') + (peek ? 'p' + peek : '');
      const as = { cut, move, soft: q.soft, a2c: q.a2c, dim: this.dim[name], grain: top, peek, pave: this.pave?.(root(o, g.scene).name) };
      if (!this.mats.has(key)) { const t = src.map; if (t) { t.colorSpace = THREE.NoColorSpace; t.anisotropy = q.aniso; } this.mats.set(key, bakedMaterial(t, as)); }
      const both = !cut && src.side === THREE.DoubleSide; if (both) this.mats.get(key).side = THREE.DoubleSide;          // (people: into an open sleeve or collar one sees cloth, not the sky)
      const geo = pull(plain(o), trim, trim?.head[`kit_${name}`]?.[at]), id = root(o, g.scene); let M = this.models.get(id.name); if (!M || M.src !== g.scene) { const u = id.userData, b = new THREE.Box3().setFromBufferAttribute(geo.attributes.position); M = { name: id.name, kit: name, src: g.scene, parts: [], ...u, w: u.w ?? b.max.x - b.min.x, h: u.h ?? b.max.y, d: u.d ?? b.max.z - b.min.z, x0: u.x0 ?? b.min.x, box: b }; this.models.set(id.name, M); } else { geo.computeBoundingBox(); M.box.union(geo.boundingBox); } geo.userData.animals = ANIMALS[name]?.[id.name];
      // the version for close by, with the fine structure of its materials (skin.js). What stands far away keeps the plain one
      const near = skins && !cut && skins.dress(geo, skins.of(kit, at, geo.index.array, geo.attributes.position.count), this.sun);
      if (near) { const k = key + 's'; if (!this.mats.has(k)) this.mats.set(k, bakedMaterial(src.map, { ...as, skin: true })); (M.skin = M.skin || [])[M.parts.length] = { geometry: near, material: this.mats.get(k) }; if (both) this.mats.get(k).side = THREE.DoubleSide; }
      M.parts.push({ geometry: geo, material: this.mats.get(key) });
    }
    (this.files = this.files || []).push(name.includes('/') ? name : `${this.base}kit_${name}.glb`); const t0 = performance.now(), S = await simplifier(); if (S) for (const M of this.models.values()) if (M.src === g.scene) await this.lighten(S, M);
    Kits.ms = (Kits.ms || 0) + performance.now() - t0; return true;
  }
  // The same model once more under the name `to`, without the triangles whose middle (x, y, z in metres) `drop` says yes to
  without(name, to, drop) {
    const M = this.models.get(name); if (!M || this.models.has(to)) return M && this.models.get(to); const v = [0, 0, 0], cut = (L) => L && L.map((p) => { const g = p.geometry, a = g.attributes.position, J = g.index.array, I = []; for (let i = 0; i < J.length; i += 3) { v[0] = v[1] = v[2] = 0; for (let k = 0; k < 3; k++) { const q = J[i + k]; v[0] += a.getX(q) / 3; v[1] += a.getY(q) / 3; v[2] += a.getZ(q) / 3; } if (!drop(...v)) I.push(J[i], J[i + 1], J[i + 2]); } const n = new THREE.BufferGeometry(); for (const k in g.attributes) n.setAttribute(k, g.attributes[k]); n.setIndex(I); n.userData = { ...g.userData }; return { ...p, geometry: n }; });
    const N = { ...M, name: to, parts: cut(M.parts), far: cut(M.far), mini: cut(M.mini), skin: null }; this.models.set(to, N); return N;
  }
  // The lighter versions of a model. share: how much of the usual error each of them may use (lighter.js): the second one, the third one, the one of roofs still far ahead
  async lighten(S, M, share = LIGHT[`${M.kit}/${M.name}`] || []) {
    await breath(); if (M.kind === 'crowd') return folks(S, M); if (M.kind === 'low') { M.far = M.parts; return; }      // (the lower quarter: light enough as it is, up to 40 m; from there on boxes)
    M.far = this.second(S, M, share[0]); if (M.kind === 'tunnel') M.far = M.parts;      // its pieces stand end to end around the rider: a simplified one opens cracks at the joints
    if (BOX.test(M.name)) M.allround = true; await breath();
    if (M.top || M.surf || M.lip) {      // what is ridden on must not lose its boards
      if (heavy(M)) { M.close = true; M.step = 1.3; M.mini = this.third(S, M, M.far, share[1]); await breath(); }
      if (M.kind === 'roof' && M.far && (M.boxed = this.roof(S, M, M.mini || M.far, share[2]))) { M.boxAt = M.boxLow = ROOF; M.single = true; }
    } else M.mini = this.third(S, M, M.far || M.parts, share[1]);
  }
  // → the parts of a version, or nothing if there is none that is lighter
  second(S, M, f = 1) { return some(M.parts, (p) => simpler(S, p.geometry, f * (wire(M) ? 0.006 : fine(M) ? Math.min(this.err, 0.035) : this.coarse?.[M.kind] || (BIG.test(M.kind) ? this.err : this.thin)), 1.5, 0, M.kind === 'gate' /* the rings of a tunnel stand edge to edge */, M.bars)); }
  third(S, M, base, f = 1) {
    if (M.top || M.surf || M.lip) return some(base, (p) => (p.material.defines.CUT ? null : simpler(S, p.geometry, f * 0.07, 1.5, 0, false, p.geometry.index.count > M.bars * 6 ? M.bars : 0)));
    const q = this.stage.q, house = M.kind === 'house' || M.kind === 'large', big = BIG.test(M.kind), e = house ? 0.28 : wire(M) ? 0.02 : big ? (q.lod <= 0.5 ? 0.4 : q.post ? 0.12 : 0.15) : this.thin * 3;      // (a coarser one tears the walls of a house and drops its window panes; from further on houses are boxes)
    return some(base, (p) => (p.material.defines.CUT ? null : simpler(S, p.geometry, f * e, house ? 0.3 : big ? 0.22 : 0.6, house ? 0 : q.lod <= 0.5 ? 0.1 : q.post ? 0.3 : 0.2)));
  }
  // Roofs still far ahead, one behind the other above the town, were a sixth of all triangles for a few points each: from ROOF metres on much simpler ones, only the railings stay as they are
  roof(S, M, base, f = 1) { return some(base, (p) => (p.material.defines.CUT ? null : simpler(S, p.geometry, f * 0.2, 0.3, 0, false, p.geometry.index.count > M.bars * 6 ? M.bars : 0))); }
  // Far trees as two crossed pictures of themselves, taken once while loading (by paint(), when the pictures of the trees are there): a dozen triangles instead of 2000. `at`: from how far on (× near)
  cards(names, at = 1.5) {
    const L = names.map((n) => this.models.get(n)).filter(Boolean), R = this.stage.renderer; if (!L.length) return; const cw = this.stage.q.tex > 600 ? 256 : 128, ch = cw * 2, cols = 8, rows = Math.ceil(L.length * 2 / cols), W = cols * cw, H = rows * ch, big = Math.max(...L.map((M) => M.h));
    const rt = this.rtCards = new THREE.WebGLRenderTarget(W, H, { generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false /* only finished pictures are laid into it */ }); rt.texture.colorSpace = THREE.NoColorSpace; rt.texture.anisotropy = this.stage.q.aniso;
    const material = bakedMaterial(rt.texture, { cut: true, card: true, soft: this.stage.q.soft, a2c: this.stage.q.a2c }), shots = [];
    this._late(rt, shots, cw, ch, 0x16301c, L); L.forEach((M, i) => {
      const b = M.box, hw = Math.max(-b.min.x, b.max.x, -b.min.z, b.max.z) * 1.02, y0 = Math.min(0, b.min.y), y1 = b.max.y * 1.01, P = [], U = [], I = [], S = []; shots.push({ M, S });
      for (const [k, d] of [[0, -1], [1, 1]]) {                       // 0: seen from behind (−X), 1: from the right side (+Z)
        const c = (i * 2 + k) % cols, w = Math.floor((i * 2 + k) / cols), v = P.length / 3; S.push({ at: k ? [0, 0, d] : [d, 0, 0], box: [-hw, hw, y0, y1], c, w });
        const u0 = (c * cw + 1) / W, u1 = ((c + 1) * cw - 1) / W, v0 = (w * ch + 1) / H, v1 = ((w + 1) * ch - 1) / H, E = outline(M, k ? 0 : 2, [-hw, hw, y0, y1]);      // (cut out along the tree, not a rectangle: half the surface)
        for (const [q, y] of E) { P.push(...(k ? [q, y, 0] : [0, y, q])); U.push(u0 + (u1 - u0) * (q + hw) / (2 * hw), v0 + (v1 - v0) * (y - y0) / (y1 - y0)); } for (let j = 2; j < E.length; j++) I.push(v, v + j - 1, v + j);
      }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(P), 3)); g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(U), 2)); g.setIndex(I); M.far = M.far || M.parts; M.mini = [{ geometry: g, material }]; M.card = at;
    });
  }
  // Takes the pictures as soon as the textures of the models are there
  _late(rt, shots, cw, ch, back, L) {
    this.sources = [...(this.sources || []), ...L.flatMap((M) => M.parts.map((p) => p.material.uniforms.map.value))]; this.late.push(() => {
      const R = this.stage.renderer, old = R.getRenderTarget(), col = R.getClearColor(new THREE.Color()), al = R.getClearAlpha(), auto = R.autoClear, fog = U.uFogP.value.x, sc = new THREE.Scene(), cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 120), one = (v) => new THREE.InstancedBufferAttribute(new Float32Array(v), 4), mats = new Map(), used = []; U.uFogP.value.x = 0;
      // every picture is drawn twice as large first and then brought down: smooth edges
      const big = new THREE.WebGLRenderTarget(cw * 2, ch * 2, { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false, depthBuffer: true }), half = new THREE.ShaderMaterial({ vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }', fragmentShader: 'uniform sampler2D t; varying vec2 vUv; void main() { gl_FragColor = texture2D( t, vUv ); }', uniforms: { t: { value: big.texture } }, depthTest: false, depthWrite: false, toneMapped: false, blending: THREE.NoBlending }), sheet = new THREE.Mesh(this.stage.quad.geometry, half), flat = new THREE.Scene(); big.texture.colorSpace = THREE.NoColorSpace; sheet.frustumCulled = false; flat.add(sheet);
      R.autoClear = false; R.setRenderTarget(rt); R.setClearColor(back, 0); R.clear();
      for (const { M, S } of shots) {
        sc.clear(); for (const p of M.parts) { let m = mats.get(p.material); if (!m) { m = bakedMaterial(p.material.uniforms.map.value, { cut: !!p.material.defines.CUT, shadow: false, a2c: false, shot: true }); if (p.material.defines.DIM) m.defines.DIM = p.material.defines.DIM; mats.set(p.material, m); } const g = new THREE.InstancedBufferGeometry(); g.index = p.geometry.index; for (const k in p.geometry.attributes) g.setAttribute(k, p.geometry.attributes[k]); g.instanceCount = 1; g.setAttribute('iA', one([1, 0, 0, 0])); g.setAttribute('iB', one([0, 1, 0, 0])); g.setAttribute('iC', one([0, 0, 1, 0])); g.setAttribute('iT', one([1, 1, 1, 0])); const o = new THREE.Mesh(g, m); o.frustumCulled = false; sc.add(o); used.push(g); }
        for (const { at, box, c, w, up } of S) {
          // up: [from this height on, left, right, depth]: in that part of the picture only what stands no deeper belongs to this wall. The gable in the middle of a facade stood in the pictures from the left and from
          // the right as a white pillar on the corner of the house, and beside the gable the tiles of the roof stood upright on the front
          const W2 = cw * 2, H2 = ch * 2, part = (v, a, b, n) => Math.round(n * clamp01((v - a) / (b - a))), y = up ? part(up[0], box[2], box[3], H2) : H2, l = up ? part(up[1], box[0], box[1], W2) : 0, r = up ? part(up[2], box[0], box[1], W2) : 0;
          cam.position.fromArray(at).multiplyScalar(at[1] ? 60 : 40); cam.up.set(0, at[1] ? 0 : 1, at[1] ? -1 : 0); cam.lookAt(0, 0, 0); cam.updateMatrixWorld(); R.setRenderTarget(big); R.clear();
          for (const [x0, x1, y0, y1, far] of [[0, W2, 0, y, 120], [0, l, y, H2, 120], [r, W2, y, H2, 120], [l, r, y, H2, up?.[3]]]) { if (x1 <= x0 || y1 <= y0) continue; cam.left = lerp(box[0], box[1], x0 / W2); cam.right = lerp(box[0], box[1], x1 / W2); cam.bottom = lerp(box[2], box[3], y0 / H2); cam.top = lerp(box[2], box[3], y1 / H2); cam.far = far; cam.updateProjectionMatrix(); big.viewport.set(x0, y0, x1 - x0, y1 - y0); R.setRenderTarget(big); R.render(sc, cam); }
          rt.viewport.set(c * cw, w * ch, cw, ch); R.setRenderTarget(rt); R.render(flat, this.stage.fc);
        }
      }
      U.uFogP.value.x = fog; rt.viewport.set(0, 0, rt.width, rt.height); R.setRenderTarget(rt); R.setRenderTarget(old); R.setClearColor(col, al); R.autoClear = auto; big.dispose(); half.dispose(); for (const m of mats.values()) m.dispose();
      for (const g of used) { for (const k in g.attributes) if (!/^i[ABCT]$/.test(k)) g.deleteAttribute(k); g.setIndex(null); g.dispose(); }      // (only what is its own: the points belong to the models)
    });
  }
  // Houses far down the street: a box with four pictures of the house on it, 8 triangles instead of thousands. `at`: from how many metres on. What stands on both sides of the way (allround), and the houses of the
  // lower quarter, which show the street their back, get a fifth one of that side
  // near: how far full models reach. Where the third version of a house would only serve for a few metres before the box, there is none: one call less in every picture. own: the trail itself says
  // where its houses become boxes; then the second version reaches up to there
  boxes(L, at = 60, near = 0, own = 0) {
    if (!L.length) return; const cw = this.stage.q.box || (this.stage.q.post ? 192 : 128), ch = cw * 2, cols = 8, five = (M) => M.allround || M.kind === 'low', rows = Math.ceil(L.reduce((n, M) => n + (five(M) ? 5 : 4), 0) / cols), W = cols * cw, H = rows * ch, rt = this.rtBoxes = new THREE.WebGLRenderTarget(W, H, { generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false }); rt.texture.colorSpace = THREE.NoColorSpace; rt.texture.anisotropy = this.stage.q.aniso;
    const material = bakedMaterial(rt.texture, { box: true, soft: this.stage.q.soft, a2c: this.stage.q.a2c }), shots = []; let n = 0; this._late(rt, shots, cw, ch, 0x000000, L); L.forEach((M) => {
      const b = M.box, F = M.allround ? { x0: b.min.x, x1: b.max.x, z0: b.min.z, z1: b.max.z, y1: b.max.y } : faces(M), R = M.allround || M.peak ? null : pitch(M, F), T = M.allround || R || M.kind !== 'house' ? null : M.peak ? peak(M) : steps(M, F), P = [], UV = [], I = [], S = []; shots.push({ M, S }); if (T) F.y1 = T.y;
      const over = (i) => { if (!R || M.kind !== 'house' || i > 2) return null; const y = Math.min(R.at[0][1], R.at[2][1]) - 0.1, z = F.z1 - 0.6; return i === 2 ? [y, b.min.x, b.max.x, 40 - F.z1 + 1.3] : i ? [y, -b.max.z, -z, 40 - F.x1 + 1.3] : [y, z, b.max.z, 40 + F.x0 + 1.3]; };
      // How far the roof reaches towards the street: awnings, terraces and balconies in front of it lay in its picture from above and hung as bright sheets in the air at the height of the roof
      const edge = M.kind !== 'house' || M.peak ? b.max.z : R ? (R.x ? reach(M, Math.min(R.at[0][1], R.at[2][1]) - 0.5, F) : b.max.z) : T ? reach(M, (T.front ? T.front[1] : T.y) - 1.2, F) : b.max.z;
      // each side: from where, limits [left, right, bottom, top] in that view, corner (left/right, bottom/top) → point
      for (const [at, box, q] of [
        [[-1, 0, 0], [b.min.z, b.max.z, b.min.y, b.max.y], (h, v) => [F.x0, v, h]], [[1, 0, 0], [-b.max.z, -b.min.z, b.min.y, b.max.y], (h, v) => [F.x1, v, -h]],
        [[0, 0, 1], [b.min.x, b.max.x, b.min.y, b.max.y], (h, v) => [h, v, F.z1]], [[0, 1, 0], [b.min.x, b.max.x, -b.max.z, -b.min.z], (h, v) => [h, F.y1, -v]],
        ...(five(M) ? [[[0, 0, -1], [-b.max.x, -b.min.x, b.min.y, b.max.y], (h, v) => [-h, v, F.z0]]] : [])]) {
        const c = n % cols, w = Math.floor(n / cols), side = S.length; n++; S.push({ at, box, c, w, up: over(side) }); const u0 = (c * cw + 1) / W, u1 = ((c + 1) * cw - 1) / W, v0 = (w * ch + 1) / H, v1 = ((w + 1) * ch - 1) / H; const quad = (x0, x1, y0, y1, f, back = false) => { const v = P.length / 3; for (const [x, y] of [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) { P.push(...f(lerp(box[0], box[1], x), lerp(box[2], box[3], y))); UV.push(lerp(u0, u1, x), lerp(v0, v1, y)); } I.push(v, v + 1, v + 2, v, v + 2, v + 3); if (back) I.push(v, v + 2, v + 1, v, v + 3, v + 2); };
        // a pitched roof: the picture from above lies on two slopes, and the walls below them end at the eaves
        if (R && side === 3) { for (let k = 0; k < 2; k++) { const [a, ya] = R.at[k], [c, yc] = R.at[k + 1]; if (c - a < 0.02) continue; const y = (t) => lerp(ya, yc, (t - a) / (c - a)); if (R.x) quad((a - box[0]) / (box[1] - box[0]), (c - box[0]) / (box[1] - box[0]), clamp01((-edge - box[2]) / (box[3] - box[2])), 1, (h, v) => [h, y(h), -v]); else quad(0, 1, (-c - box[2]) / (box[3] - box[2]), (-a - box[2]) / (box[3] - box[2]), (h, v) => [h, y(-v), -v]); } continue; }
        // a house in steps: above its terrace each wall stands where the higher part begins, and the terrace lies at its own height
        const ny = (y) => clamp01((y - box[2]) / (box[3] - box[2])), nx = (x) => clamp01((x - box[0]) / (box[1] - box[0]));
        // One looks at a wall from behind too: over the roof at the inside of the far parapet. But what hangs over the street in the pictures from the left and from the right (signs, balconies, awnings) shows its
        // face only: seen from behind, the far picture put a second, blank sign beside every written one
        const cuts = side > 1 ? [] : [F.z0, F.z1].map((z) => nx(side ? -z : z)).sort((a, b) => a - b).filter((x) => x > 0.01 && x < 0.99), walls = (y0, y1, f) => { const X = [0, ...cuts, 1], at = (z) => nx(side ? -z : z), lo = Math.min(at(F.z0), at(F.z1)), hi = Math.max(at(F.z0), at(F.z1)); for (let k = 0; k + 1 < X.length; k++) { const m = (X[k] + X[k + 1]) / 2; quad(X[k], X[k + 1], y0, y1, f, side > 1 ? five(M) : m > lo && m < hi); } };
        const up = T && [T.left, T.right, T.front][side];
        if (up) { walls(0, ny(up[1]), q); walls(ny(up[1]), 1, side < 2 ? (h, v) => [up[0], v, side ? -h : h] : (h, v) => [h, v, up[0]]); continue; }
        if (T && side === 3) { const e = ny(-edge), z = T.front ? ny(-T.front[0]) : e, l = T.left ? nx(T.left[0]) : 0, r = T.right ? nx(T.right[0]) : 1, lie = (y) => (h, v) => [h, y, -v]; if (T.front && z > e) quad(0, 1, e, z, lie(T.front[1])); if (l > 0) quad(0, l, z, 1, lie(T.left[1])); if (r < 1) quad(r, 1, z, 1, lie(T.right[1])); if (!T.tip) quad(l, r, z, 1, q); continue; }
        walls(0, R ? ny(R.wall[side] ?? 1e9) : 1, q);
      }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(P), 3)); g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(UV), 2)); g.setIndex(I); M.boxed = [{ geometry: g, material }]; M.boxAt = own || at; if (M.mini && M.kind === 'house' && near * 2.6 > (own ? own * 0.7 : at * 0.85)) { M.mini = null; if (!own) M.boxAt = Math.min(at, near * 2.6); } M.boxLow = M.allround ? at : M.kind === 'low' ? 40 : 26;      // (boxLow: for those that stand below the street or turn their back to it)
    });
  }
  paint() { for (const f of this.late) f(); }
  get(name) { const m = this.models.get(name); if (!m) this.missing.add(name); return m; }
  has(name) { return this.models.has(name); }
  // All names that start with one of the given beginnings
  like(...p) { return [...this.models.keys()].filter((k) => p.some((q) => k.startsWith(q))); }
  // The material of the same picture that does not dissolve before the rider: enough for whatever is further off, and shared with the other things of that picture
  // S: light.json, sun: towards the sun. Shadows lie along its direction: a point beside the middle of the trail has the light of a place farther up or down
  dapple(S, sun) {
    if (LINE.tex.value !== WHITE) LINE.tex.value.dispose(); LINE.tex.value = WHITE; LINE.at.value.w = 0; if (!S) return; const k = Math.ceil(S.sun.length / 4096), n = Math.ceil(S.sun.length / k), D = new Uint8Array(n); for (let i = 0; i < n; i++) D[i] = Math.round(255 * S.sun[i * k]);
    const t = LINE.tex.value = new THREE.DataTexture(D, n, 1, THREE.RedFormat); t.minFilter = t.magFilter = THREE.LinearFilter; t.unpackAlignment = 1; t.needsUpdate = true; LINE.at.value.set(S.x0 - S.dx * k / 2, 1 / (n * k * S.dx), Math.max(-1.5, Math.min(1.5, -sun.x / (sun.z || 1e-3))), 1);
  }
  solid(material) { for (const [k, m] of this.mats) if (m === material) return this.mats.get(k.replace(/p[12]$/, '')) || m; return material; }
  // The loaded files are no longer needed; every picture keeps its own small WebP in case it is wanted in another size
  release() { for (const f of this.files || []) dropGLB(f); this.files = []; }
  dispose() { this.rtCards?.dispose(); this.rtBoxes?.dispose(); for (const f of this.files || []) dropGLB(f); for (const m of this.mats.values()) { if (m.uniforms.map.value?.isTexture) m.uniforms.map.value.dispose(); m.dispose(); } for (const M of this.models.values()) for (const p of [...M.parts, ...M.skin?.filter((q) => q) || [], ...M.skin1 || [], ...M.mini || [], ...M.boxed || []]) { p.geometry.dispose(); p.material?.dispose?.(); } this.models.clear(); this.mats.clear(); }
}
// The shape of a model seen along X (axis 2) or Z (axis 0): around all its points, with at most `max` corners, within the limits
function outline(M, axis, [x0, x1, y0, y1], max = 7) {
  const L = [], turn = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]), half = () => { const h = []; for (const p of L) { while (h.length > 1 && turn(h[h.length - 2], h[h.length - 1], p) <= 0) h.pop(); h.push(p); } h.pop(); return h; };
  // (of thousands of points only the outermost ones of 64 slices, one above the other)
  const R = []; for (const { geometry: g } of M.parts) { const A = g.attributes.position.array, k = 64 / (y1 - y0); for (let i = 0; i < A.length; i += 3) { const q = A[i + axis], y = A[i + 1], n = Math.max(0, Math.min(63, Math.floor((y - y0) * k))), r = R[n] || (R[n] = [q, q, y, y]); if (q < r[0]) r[0] = q; if (q > r[1]) r[1] = q; if (y < r[2]) r[2] = y; if (y > r[3]) r[3] = y; } } for (const r of R) if (r) L.push([r[0], r[2]], [r[0], r[3]], [r[1], r[2]], [r[1], r[3]]);
  L.sort((a, b) => a[0] - b[0] || a[1] - b[1]); const H = half(); L.reverse(); H.push(...half());
  // too many corners: the side goes whose neighbours, made longer, meet with the least extra surface
  while (H.length > max) { let least = 1e9, at = -1, to = null; const n = H.length; for (let i = 0; i < n; i++) { const p = H[(i + n - 1) % n], a = H[i], b = H[(i + 1) % n], q = H[(i + 2) % n], d = (a[0] - p[0]) * (b[1] - q[1]) - (a[1] - p[1]) * (b[0] - q[0]), t = ((q[0] - p[0]) * (b[1] - q[1]) - (q[1] - p[1]) * (b[0] - q[0])) / d, m = [p[0] + (a[0] - p[0]) * t, p[1] + (a[1] - p[1]) * t]; if (!(t >= 1) || m[0] < x0 || m[0] > x1 || m[1] < y0 || m[1] > y1) continue; const s = Math.abs(turn(a, m, b)); if (s < least) { least = s; at = i; to = m; } } if (at < 0) break; H[at] = to; H.splice((at + 1) % n, 1); }
  return H;
}
// Where the main walls and the roof of a house stand: the depth with the most surface that faces that way
function faces(M) {
  const H = { x0: new Map(), x1: new Map(), z0: new Map(), z1: new Map(), y1: new Map() }, a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), put = (m, d, w) => { const k = Math.round(d * 5); m.set(k, (m.get(k) || 0) + w); }, top = (m, d) => { let k = null, v = 0; for (const [q, w] of m) if (w > v) { v = w; k = q; } return k === null ? d : k / 5; };
  for (const p of M.parts) { if (p.material.defines.CUT) continue; const I = p.geometry.index.array, A = p.geometry.attributes.position; for (let i = 0; i < I.length; i += 3) { a.fromBufferAttribute(A, I[i]); b.fromBufferAttribute(A, I[i + 1]).sub(a); c.fromBufferAttribute(A, I[i + 2]).sub(a); b.cross(c); const s = b.length(); if (!s) continue; if (b.x < -0.8 * s) put(H.x0, a.x, s); else if (b.x > 0.8 * s) put(H.x1, a.x, s); else if (b.z > 0.8 * s) put(H.z1, a.z, s); else if (b.z < -0.8 * s) put(H.z0, a.z, s); else if (b.y > 0.6 * s) put(H.y1, a.y, s); } }
  // The left wall is looked for in the left half only and the right wall in the right half: of a house in a row the wall towards its neighbour has been taken out of the model, and the most surface that
  // looks to the left was then the inside of the parapet on the right. Both walls of the box stood in one place, and from afar one looked into an empty house
  const B = M.box, w = B.max.x - B.min.x, half = (m, ok) => { const L = [...m].filter(([k, s]) => ok(k / 5)); let s = 0; for (const [, v] of L) s = Math.max(s, v); return s > 6 ? top(new Map(L), 0) : null; }; let x0 = half(H.x0, (x) => x < B.min.x + 0.4 * w), x1 = half(H.x1, (x) => x > B.max.x - 0.4 * w); if (x0 === null) x0 = x1 === null ? B.min.x : B.min.x + B.max.x - x1; if (x1 === null) x1 = B.max.x + B.min.x - x0;
  return { x0, x1, z0: half(H.z0, (z) => z < B.min.z + 0.4 * (B.max.z - B.min.z)) ?? B.min.z, z1: top(H.z1, B.max.z), y1: top(H.y1, B.max.y) };
}
// How high a house is in each place, seen from above: N × N heights, and where it is level
function field(M, N, see) {
  const B = M.box, H = new Float32Array(N * N).fill(-1e9), G = new Uint8Array(N * N), sx = (B.max.x - B.min.x) / N, sz = (B.max.z - B.min.z) / N, [a, b, c, n, m] = [0, 0, 0, 0, 0].map(() => new THREE.Vector3()), cell = (v, lo, s) => Math.max(0, Math.min(N - 1, Math.floor((v - lo) / s)));
  for (const p of M.mini || M.far || M.parts) { if (p.material.defines.CUT || !p.geometry.index) continue; const I = p.geometry.index.array, A = p.geometry.attributes.position; for (let i = 0; i < I.length; i += 3) {
    a.fromBufferAttribute(A, I[i]); b.fromBufferAttribute(A, I[i + 1]); c.fromBufferAttribute(A, I[i + 2]); n.subVectors(b, a).cross(m.subVectors(c, a)); const s = n.length(); if (!s) continue; see?.(n, s, a, Math.max(a.y, b.y, c.y)); if (n.y < 0.25 * s) continue;
    const d = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z); if (Math.abs(d) < 1e-6) continue;
    for (let i0 = cell(Math.min(a.x, b.x, c.x), B.min.x, sx), i1 = cell(Math.max(a.x, b.x, c.x), B.min.x, sx), j1 = cell(Math.max(a.z, b.z, c.z), B.min.z, sz), j = cell(Math.min(a.z, b.z, c.z), B.min.z, sz); j <= j1; j++) for (let q = i0; q <= i1; q++) { const x = B.min.x + (q + 0.5) * sx, z = B.min.z + (j + 0.5) * sz, u = ((b.z - c.z) * (x - c.x) + (c.x - b.x) * (z - c.z)) / d, v = ((c.z - a.z) * (x - c.x) + (a.x - c.x) * (z - c.z)) / d; const h = u * a.y + v * b.y + (1 - u - v) * c.y; if (u >= 0 && v >= 0 && u + v <= 1 && h > H[j * N + q]) { H[j * N + q] = h; G[j * N + q] = +(n.y > 0.975 * s); } } } }
  return { H, G, sx, sz };
}
// The place towards the street up to which a house is at least `y` high along most of its length
function reach(M, y, F) {
  const N = 32, B = M.box, { H, sx, sz } = field(M, N); let z = null; for (let j = 0; j < N; j++) { const L = []; for (let q = 0; q < N; q++) { const x = B.min.x + (q + 0.5) * sx; if (x > F.x0 && x < F.x1) L.push(H[j * N + q]); } L.sort((a, b) => a - b); if (L.length && L[L.length >> 1] > y) z = B.min.z + (j + 1) * sz; } return z ?? B.max.z;
}
// A flat house in steps, as they stand on the hill of Mardin: { y: its roof, front, left, right: [where the higher part begins, how high the terrace before it is] or null }
// A house in a cone of rock (M.peak: the trail says which): its walls stand where they are only as high as the rock does not draw back; above that the pictures cross in the axis of the tip. One rides along the
// facade: with the whole front standing there, its pointed outline, seen along its edge, rose beside the house as a needle.
function peak(M) {
  const N = 24, B = M.box, { H, sx, sz } = field(M, N), all = Array.from({ length: N }, (_, i) => i), high = B.max.y - 0.12 * (B.max.y - B.min.y); let x = 0, z = 0, n = 0; for (const j of all) for (const q of all) if (H[j * N + q] > high) { x += B.min.x + (q + 0.5) * sx; z += B.min.z + (j + 0.5) * sz; n++; } if (!n) return null; x /= n; z /= n;
  // how high a wall is that stands within 1.5 m of its picture: what four fifths of its length do not reach is a tip
  const wall = (d, row) => { const L = []; for (let i = 0; i < Math.max(1, Math.round(1.5 / d)); i++) row(i).forEach((h, k) => { if (h > -1e8) L[k] = Math.max(L[k] ?? -1e9, h); }); const s = L.filter((h) => h !== undefined).sort((a, b) => a - b); return s.length ? s[Math.floor(0.7 * (s.length - 1))] : B.min.y; }, at = (j, q) => H[j * N + q];
  return { tip: true, y: B.max.y, left: [x - 0.12, wall(sx, (i) => all.map((j) => at(j, i)))], right: [x + 0.12, wall(sx, (i) => all.map((j) => at(j, N - 1 - i)))], front: [z + 0.12, wall(sz, (i) => all.map((q) => at(N - 1 - i, q)))] };
}
function steps(M, F) {
  const N = 24, B = M.box, { H, G, sx, sz } = field(M, N), at = (j, q) => H[j * N + q], X = (q) => B.min.x + (q + 0.5) * sx, Z = (j) => B.min.z + (j + 0.5) * sz, all = Array.from({ length: N }, (_, i) => i), inX = all.filter((q) => X(q) > F.x0 && X(q) < F.x1), inZ = all.filter((j) => Z(j) < F.z1 && inX.some((q) => at(j, q) > -1e8));
  const mid = (L) => { const s = L.filter((h) => h > -1e8).sort((a, b) => a - b); return s.length ? s[s.length >> 1] : null; }, bins = new Map(); for (const j of inZ) for (const q of inX) if (G[j * N + q]) { const k = Math.round(at(j, q) * 2.5); bins.set(k, (bins.get(k) || 0) + 1); }
  const near = (k) => (bins.get(k - 1) || 0) + (bins.get(k) || 0) + (bins.get(k + 1) || 0), size = inX.length * inZ.length, levels = [...bins.keys()].filter((k) => near(k) >= 0.12 * size).sort((a, b) => b - a), sum = (k) => near(k) + (bins.get(k) || 0); if (!levels.length) return null;
  // The highest level of some size that is one piece is the roof (a large terrace before it lies lower): how many rows in turn, seen from one side, lie at least 1.2 m below it?
  for (const k of levels) { const y = mid(inZ.flatMap((j) => inX.map((q) => at(j, q))).filter((h) => Math.abs(h - k / 2.5) < 0.6)), run = (order, row, d) => { const L = []; for (const i of order) { const h = mid(row(i)); if (h === null) { if (L.length) break; continue; } if (h > y - 1.2) break; L.push(h); } return L.length * d > 0.7 ? [L.length, mid(L)] : null; };
    const f = run([...inZ].reverse(), (j) => inX.map((q) => at(j, q)), sz), Zs = f ? inZ.slice(0, -f[0]) : inZ, l = run(inX, (q) => Zs.map((j) => at(j, q)), sx), r = run([...inX].reverse(), (q) => Zs.map((j) => at(j, q)), sx), Xs = inX.slice(l ? l[0] : 0, r ? -r[0] : undefined); if (Zs.length * sz < 1.5 || Xs.length * sx < 1.5 || !(f || l || r)) continue;
    const C = Zs.flatMap((j) => Xs.map((q) => at(j, q))).filter((h) => h > -1e8); if (C.filter((h) => h > y - 0.8).length < 0.8 * C.length || C.filter((h) => h < y + 0.8).length < 0.45 * C.length) continue;
    return { y, front: f && [Z(Zs[Zs.length - 1]) + sz / 2, f[1]], left: l && [X(Xs[0]) - sx / 2, l[1]], right: r && [X(Xs[Xs.length - 1]) + sx / 2, r[1]] }; }
  const k = levels.reduce((a, b) => (sum(b) > sum(a) ? b : a)) / 2.5; return { y: mid([...H].filter((h) => Math.abs(h - k) < 0.6)), front: null, left: null, right: null };
}
// The roof of a house seen from its side: { x: does it slope along x (else along z), at: [[place, height] at one end, at the ridge, at the other end], wall: how high the pictures of the walls below the eaves go }.
// null: flat enough for one level sheet
function pitch(M, F) {
  const N = 20, B = M.box, rim = [-1e9, -1e9, -1e9, -1e9], { H, G, sx, sz } = field(M, N, (n, s, a, y1) => { if (n.x < -0.8 * s && Math.abs(a.x - F.x0) < 0.6) rim[0] = Math.max(rim[0], y1); else if (n.x > 0.8 * s && Math.abs(a.x - F.x1) < 0.6) rim[1] = Math.max(rim[1], y1); else if (n.z > 0.8 * s && Math.abs(a.z - F.z1) < 0.6) rim[2] = Math.max(rim[2], y1); else if (n.z < -0.8 * s && Math.abs(a.z - F.z0) < 0.6) rim[3] = Math.max(rim[3], y1); });
  { let on = 0, flat = 0; for (let i = 0; i < N * N; i++) if (H[i] > -1e8) { on++; flat += G[i]; } if (flat > 0.35 * on) return null; }          // a terrace with an umbrella is no pitched roof
  const fit = (x) => { const P = []; for (let q = 0; q < N; q++) { const L = []; for (let r = 0; r < N; r++) { const h = H[x ? r * N + q : q * N + r]; if (h > -1e8) L.push(h); } P.push(L.length > N / 4 ? L.sort((u, v) => u - v)[L.length >> 1] : -1e9); }
    let on = P.map((v, q) => q).filter((q) => P[q] > -1e8); if (on.length < N / 2) return null; const top = Math.max(...P);
    // from the ridge outwards, as far as it is one roof: more than 1.5 m lower at once stands an awning, a bay or a balcony in front of the wall
    { const t = on.findIndex((q) => P[q] === top); let i = t, j = t; while (i > 0 && P[on[i]] - P[on[i - 1]] < 1.5) i--; while (j < on.length - 1 && P[on[j]] - P[on[j + 1]] < 1.5) j++; on = on.slice(i, j + 1); if (on.length < N / 3) return null; }
    const q0 = on[0], q1 = on[on.length - 1], R = on.filter((q) => P[q] > top - 0.12), lo = x ? B.min.x : B.min.z, s = x ? sx : sz; return { x, rise: top - (P[q0] + P[q1]) / 2, at: [[lo + q0 * s, P[q0]], [lo + ((R[0] + R[R.length - 1]) / 2 + 0.5) * s, top], [lo + (q1 + 1) * s, P[q1]]] }; };
  const [u, v] = [fit(false), fit(true)], R = !u || (v && v.rise > u.rise) ? v : u; if (!R || R.rise < 0.5) return null; R.wall = R.x ? [Math.max(R.at[0][1], rim[0]) + 0.05, Math.max(R.at[2][1], rim[1]) + 0.05] : [undefined, undefined, Math.max(R.at[2][1], rim[2]) + 0.05, undefined, Math.max(R.at[0][1], rim[3]) + 0.05]; return R;
}
const root = (o, scene) => { while (o.parent && o.parent !== scene) o = o.parent; return o; };
// All meshes of a file; key: model/number, as in trim.bin
export function partsOf(scene) { const n = new Map(), L = []; scene.traverse((o) => { if (!o.isMesh) return; const m = root(o, scene).name, k = n.get(m) || 0; n.set(m, k + 1); L.push({ o, key: `${m}/${k}` }); }); return L; }
// Leaves and grass are painted on cards. Their corners are pulled in towards what is painted there (computed by tools/trim.mjs): much less empty surface for the graphics chip to work on.
// Without the file, or when a kit has changed since, they stay rectangles
let cards = null; const trims = () => cards || (cards = bytes('assets/models/trim.bin').then((b) => { const n = new DataView(b).getUint32(0, true); return { head: JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))), data: new Uint16Array(b, 4 + n) }; }).catch(() => null));
function pull(g, T, e) {
  if (!e || g.attributes.position.count !== e[0]) return g; const I = g.index.array, D = T.data, L = Object.values(g.attributes).map((a) => [a.array, a.array.slice(), a.itemSize]);
  for (let i = e[1] * 4, end = i + e[2] * 4; i < end; i += 4) { const v = D[i], t = D[i + 1] * 3, f = D[i + 2] / 65535, h = D[i + 3] / 65535, a = I[t], b = I[t + 1], c = I[t + 2]; for (const [to, old, n] of L) for (let j = 0; j < n; j++) to[v * n + j] = old[a * n + j] * (1 - f - h) + old[b * n + j] * f + old[c * n + j] * h; } return g;
}
// Geometry in metres, without the scaling the file format uses to save space
export function plain(o) {
  const g = o.geometry, P = g.attributes.position, n = P.count, a = new Float32Array(n * 3), v = new THREE.Vector3(), r = new THREE.BufferGeometry(); for (let i = 0; i < n; i++) { v.fromBufferAttribute(P, i).applyMatrix4(o.matrixWorld); a[i * 3] = v.x; a[i * 3 + 1] = v.y; a[i * 3 + 2] = v.z; }
  r.setAttribute('position', new THREE.BufferAttribute(a, 3)); const T = g.attributes.uv; if (T) { const u = new Uint16Array(n * 2); for (let i = 0; i < n; i++) { u[i * 2] = Math.round(Math.min(1, Math.max(0, T.getX(i))) * 65535); u[i * 2 + 1] = Math.round(Math.min(1, Math.max(0, T.getY(i))) * 65535); } r.setAttribute('uv', new THREE.BufferAttribute(u, 2, true)); }
  // (alpha: height above the feet, 0 … 0.8 m. The shader cannot ask for it: far things lie in the world in one list, and people below the start used to jump metres into the sky)
  const C = g.attributes.color; if (C) { const c = new Uint8Array(n * 4); for (let i = 0; i < n; i++) { c[i * 4] = C.getX(i) * 255; c[i * 4 + 1] = C.getY(i) * 255; c[i * 4 + 2] = C.getZ(i) * 255; c[i * 4 + 3] = clamp01(a[i * 3 + 1] * 1.2) * 255; } r.setAttribute('color', new THREE.BufferAttribute(c, 4, true)); } r.setIndex(g.index); return r;
}

// The parts of a model as they are drawn near the camera, with the fine structure of their materials (skin.js), and a little further off the simpler version with the same
const skinned = (M, far = false) => { const S = M.skin, P = M.parts; if (!S) return far ? M.far : P; if (!far) return (M.skin0 = M.skin0 || P.map((p, i) => S[i] || p)); return (M.skin1 = M.skin1 || M.far.map((p, i) => (!S[i] ? p : p === P[i] ? S[i] : { geometry: Skins.also(S[i].geometry, p.geometry), material: S[i].material }))); };
const still = () => {};      // (these meshes never move, the places are in the copies)
// Placed copies. Every model keeps its copies sorted along the trail; only those in view are handed to the graphics chip.
export class Placer {
  constructor(scene, q = {}) { this.scene = scene; this.q = q; this.r = rng(7717); this.a = []; this.b = []; this.lists = new Map(); this.batches = []; this.n = 0; this.low = true; this.x = 0; this.near = 26; }
  // (e.flat, set by whoever places it: a house that always stands more than 25 m beside the way; it is a box with its pictures from the start)
  // slope: the model is sheared so that it follows a street that rises (+) or falls (-) by that much per metre
  add(model, { x = 0, y = 0, z = 0, rot = 0, scale = 1, sy = 1, slope = 0, tint = null, order = 0 } = {}) {
    if (!model) return null; let L = this.lists.get(model); if (!L) this.lists.set(model, L = []); const c = Math.cos(rot) * scale, s = Math.sin(rot) * scale, b = model.box, e = { x, y, z, rot, scale, slope, tint, order, model, on: true }; e.m = [c, 0, s, x, slope * c, scale * sy, slope * s, y, -s, 0, c, z];
    let lo = 1e9, hi = -1e9; for (const px of [b.min.x, b.max.x]) for (const pz of [b.min.z, b.max.z]) { const q = c * px + s * pz + x; lo = Math.min(lo, q); hi = Math.max(hi, q); } e.x0 = lo; e.x1 = hi; e.zc = z + (-s * (b.min.x + b.max.x) + c * (b.min.z + b.max.z)) / 2; e.zr = Math.max(b.max.x - b.min.x, b.max.z - b.min.z) * scale / 2; e.k = this.r(); L.push(e); this.n++; return e;
  }
  // The fine structure close by (skin.js), on or off. In the middle of a ride (a hot phone) it is gone at once, and the lighter shader follows mesh by mesh, one in every picture, and only
  // where it has been in use before: nothing is compiled on the way
  skin(on, now = false) {
    SKIN.uSkinAt.value.x = on ? 9 + 1.5 * this.near : 0; if (this.plain === !on) return; this.plain = !on; const kind = (m) => JSON.stringify(m.defines), have = new Set(); for (const B of this.batches) for (const m of B.meshes) have.add(kind(m.material));
    this.turn = []; for (const B of this.batches) if (!B.pool && !(B.far > 1) && B.model.skin) B.meshes.forEach((m, i) => { const M = B.model, to = (on ? skinned(M, !!B.far) : B.far ? M.far : M.parts)[i].material; if (m.material !== to && (now || on || have.has(kind(to)))) this.turn.push(m, to); });
    if (now) while (this.turn.length) this._turn();
  }
  _turn() { const to = this.turn.pop(); this.turn.pop().material = to; }
  build() {
    // solid things that are no houses (people, benches, barriers …): from some way off they are drawn together with the others that use the same picture
    const pools = new Map(), beside = new Map(), pool = (model, far, L) => { const p = (far === 3 ? model.boxed : far === 2 ? model.mini : far === 5 ? model.parts : model.far || model.parts)[0], to = far === 5 ? beside : pools, put = (key, side) => { let q = to.get(key); if (!q) to.set(key, q = { far, L: [], material: p.material, side }); return q; }, card = (far === 2 || far === 3) && model.kind === 'tree' && this.yards; for (let e of L) { const q = card && e.z > 2.4 ? put(p.material.userData.below || (p.material.userData.below = {}), true) /* trees of the street below: they end where its ground ends */ : put(p.material); if (far === 5) e = Object.create(e); /* (the same copy lies in the list for afar as well) */ e.shape = p.geometry; e.lod = far; q.L.push(e); } }, share = new Map(), solid = (m) => m.parts.length === 1 && !m.card && !m.boxed && m.kind !== 'house' && !['CUT', 'GRAIN'].some((k) => m.parts[0].material.defines[k]), look = (m) => (m.kerb && m.far || m.parts)[0].material, many = (m) => solid(m) && (share.get(look(m)) > (m.kerb ? 1 : 2) || heavy(m)) /* (things at the kerb: from two of a picture on, heavy ones always: each had two or three calls of its own) */, heavy = (m) => m.kerb && m.parts.reduce((n, p) => n + p.geometry.index.count, 0) > 4500;
    for (const [m, L] of this.lists) if (L.length && solid(m)) share.set(look(m), (share.get(look(m)) || 0) + 1);
    // … and close by as well, in their full shape: a crate, a bench, a hydrant and a flower box beside the way were four calls, now they are one. As many kinds as fit into 60 000 points for each picture,
    // those with the fewest first. (Not where fine structure is laid over them, see skin())
    const open = (L) => L.filter((e) => !e.low && !e.plain), fits = new Set(); if (this.q.skin === false) { const sum = new Map(), cost = ([m, L]) => open(L).length * m.parts[0].geometry.attributes.position.count; for (const [m, L] of [...this.lists].filter(([m, L]) => L.length && many(m) && m.kind !== 'plant' && !heavy(m)).sort((a, b) => cost(a) - cost(b))) { const k = m.parts[0].material, n = (sum.get(k) || 0) + cost([m, L]); sum.set(k, n); if (n < 60000 * Math.max(1, Math.round(share.get(k) / 6)) /* (a picture that several sets of a kit share gets the room of several) */) fits.add(m); } }
    for (const [model, L] of this.lists) { const n = model.parts.reduce((n, p) => n + p.geometry.index.count, 0), big = model.card || !(model.light || model.kerb && many(model)) && model.far && n > (this.q.post === false && L.length > 20 ? 2200 : 4500); /* phones: also smaller things that stand everywhere; light: a thing just above that size which goes with the small ones, one call less; kerb: the same for heavy things at the edge of the street, which change to the simple version where a big one does */ if (!L.length) continue; model.small = !big && many(model); model.turn = model.kerb && n > 4500 ? 1 : 1.5;
      for (const far of big ? (model.boxed ? (model.mini ? [0, 1, 2, 3] : [0, 1, 3]) : model.mini ? [0, 1, 2] : [0, 1]) : model.small ? [fits.has(model) ? 5 : 0, 4] : [null]) { L.sort((a, b) => a.x0 - b.x0); if (far === 5) { const l = open(L); if (l.length) pool(model, far, l); continue; } if ((far > 2 && !(far === 3 && model.single)) || (far === 2 && (model.card || many(model)))) { pool(model, far, L); continue; } const max = Math.min(L.length, this.max || 40), order = L[0].order;
      const at = new THREE.InstancedInterleavedBuffer(new Float32Array(max * 16), 16).setUsage(THREE.DynamicDrawUsage), row = ['iA', 'iB', 'iC', 'iT'].map((k, i) => [k, new THREE.InterleavedBufferAttribute(at, 4, i * 4)]), meshes = (far === 3 ? model.boxed : far === 2 ? model.mini || model.far : far ? skinned(model, true) : skinned(model)).map((p, i) => { const g = new THREE.InstancedBufferGeometry(); g.setIndex(p.geometry.index); for (const k in p.geometry.attributes) g.setAttribute(k, p.geometry.attributes[k]); for (const [k, a] of row) g.setAttribute(k, a); g.instanceCount = 0; const m = new THREE.Mesh(g, this.plain ? (far > 1 ? p : (far ? model.far : model.parts)[i]).material : p.material); m.frustumCulled = false; m.matrixAutoUpdate = false; m.updateMatrixWorld = still; m.renderOrder = order; m.visible = false; m.name = model.name; this.scene.add(m); return m; });
      this.batches.push({ model, far, L, at, meshes, max, wide: Math.max(...L.map((e) => e.x1 - e.x0)), key: -1, n: 0 }); } }
    this._sign(); for (const { material, far, L, side } of [...beside.values(), ...pools.values()]) { const B = this._pool(material, far, L); B.deep = !side && L.every((e) => e.lod === 3 || (e.lod === 2 && e.model.card)); this._runs(B); this.batches.push(B); } return this;
  }
  // Their points lie ready in one list, where they stand, and so do their triangles, in the order in which the camera passes them or comes so close that the full model takes over. What is
  // in view is one piece of that list: only its ends move along while riding, and nothing has to be sent to the graphics chip (half a megabyte again and again makes phones stop for a moment)
  _pool(material, far, L) {
    const packs = new Map(), pack = (g) => { let p = packs.get(g); if (!p) { const I = g.index.array, to = new Map(), J = new Uint32Array(I.length); for (let i = 0; i < I.length; i++) { let v = to.get(I[i]); if (v === undefined) to.set(I[i], v = to.size); J[i] = v; } packs.set(g, p = { J, from: [...to.keys()] }); } return p; };
    L.sort((a, b) => a.x0 - b.x0); let n = 0; for (const e of L) { e.pack = pack(e.shape); e.first = n; n += e.pack.from.length; }
    const g = new THREE.InstancedBufferGeometry(), S = L[0].shape.attributes, at = {}; for (const k in S) { at[k] = new S[k].array.constructor(n * S[k].itemSize); g.setAttribute(k, new THREE.BufferAttribute(at[k], S[k].itemSize, S[k].normalized)); } const T = new Float32Array(n * 4); g.setAttribute('iT', new THREE.BufferAttribute(T, 4)); [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]].forEach((v, i) => g.setAttribute('i' + 'ABC'[i], new THREE.InstancedBufferAttribute(new Float32Array(v), 4)));
    for (const e of L) { const F = e.pack.from, A = e.shape.attributes, M = e.m, X = A.position.array, P = at.position, o = this._tint(e); for (let i = 0; i < F.length; i++) { const v = e.first + i, q = F[i] * 3, x = X[q], y = X[q + 1], z = X[q + 2]; for (let r = 0; r < 3; r++) P[v * 3 + r] = M[r * 4] * x + M[r * 4 + 1] * y + M[r * 4 + 2] * z + M[r * 4 + 3]; for (const k in at) if (k !== 'position') { const c = S[k].itemSize; for (let j = 0; j < c; j++) at[k][v * c + j] = A[k].array[F[i] * c + j]; } T.set(o, v * 4); } }
    g.instanceCount = 1; g.setDrawRange(0, 0); const o = new THREE.Mesh(g, material); o.frustumCulled = false; o.matrixAutoUpdate = false; o.updateMatrixWorld = still; o.visible = false; o.name = 'far'; this.scene.add(o);
    return { model: L[0].model, far, L, meshes: [o], pool: n < 65536 ? Uint16Array : Uint32Array, vis: [], n: 0 };
  }
  // The triangles of a pool for this quality level, one after the other: for the camera behind the rider, for one that looks around (it still sees what lies 60 m behind it), and for one at
  // the side, which must not see what stands between it and the rider. The same list is not written twice
  _runs(B) {
    for (const e of B.L) if (e.lod !== 3 && e.lod !== 5) e.model.nearOf = this.near;      // (where the pool of a model begins, _lod() leaves off)
    const o = B.meshes[0], s = B.spare; if (s?.sig === this.sig) { const g = o.geometry, n = o.geometry = s.mesh.geometry; s.mesh.geometry = g; n.boundingSphere = g.boundingSphere; n.setDrawRange(0, 0); [B.runs, s.runs, B.sig, s.sig] = [s.runs, B.runs, s.sig, B.sig]; return; }      // (lies ready, see spare())
    const { I, runs, sig } = this._list(B, this.near, this.q); o.geometry.setIndex(new THREE.BufferAttribute(I, 1)); B.runs = runs; B.sig = sig;
  }
  // A phone that gets hot falls back to the level below in the middle of a ride. Its lists are written and sent behind the loading screen, beside the others: on the way only the two change places,
  // before that up to two megabytes went to the chip in one picture. q: that level (null: there is none), near: how far its full models reach
  spare(q, near) {
    this._sign(); for (const B of this.batches) {
      if (B.pool && B.sig !== this.sig) this._runs(B); if (!B.pool || (q && B.spare?.sig === this._signOf(near, q))) continue; const s = B.spare; B.spare = null; if (s) { const g = s.mesh.geometry; this.scene.remove(s.mesh); for (const k in g.attributes) g.deleteAttribute(k); g.dispose(); }      // (the points belong to both)
      if (!q || B.sig === this._signOf(near, q)) continue; const { I, runs, sig } = this._list(B, near, q), o = B.meshes[0], g = new THREE.InstancedBufferGeometry(); for (const k in o.geometry.attributes) g.setAttribute(k, o.geometry.attributes[k]); g.instanceCount = 1; g.setIndex(new THREE.BufferAttribute(I, 1)); g.setDrawRange(0, 0);
      const mesh = new THREE.Mesh(g, o.material); mesh.frustumCulled = false; mesh.matrixAutoUpdate = false; mesh.updateMatrixWorld = still; mesh.visible = false; mesh.name = 'spare'; this.scene.add(mesh); B.spare = { mesh, runs, sig };
    }
  }
  _list(B, near, q) {
    const back = (e) => e.low || e.plain, gap = (e) => (e.lod === 5 ? null : e.lod === 4 ? (back(e) ? null : near * (e.model.turn || 1.5) /* there the full one leaves off, see _span() */) : e.lod === 3 ? (e.flat ? null : back(e) ? e.model.boxLow : e.model.boxAt) : near * (back(e) ? 1.3 : e.model.step || e.model.card || 2.6)), all = B.L.filter((e) => !this._thin(e, this._keep(e.model, q))), low = (e) => e.low || e.front;
    const wide = B.far === 5 ? Math.max(...all.map((e) => e.x1 - e.x0)) : 0;      // (close by they lie in the order in which they begin, so that none is drawn a second time where the list for afar takes over)
    const run = (L, C) => { const R = L.map((e) => { const d = e.lod === 5 ? -wide - C : gap(e); return { e, s: d === null ? e.x1 + C : e.x0 - d }; }).sort((a, b) => a.s - b.s); return { L: R.map((q) => q.e), S: Float64Array.from(R, (q) => q.s), at: new Uint32Array(R.length + 1), on: new Uint8Array(R.length).fill(1), over: R.reduce((m, q) => Math.max(m, q.s - q.e.x0), -1e9), i: 0 }; }, fixed = all.every((e) => gap(e) !== null);
    const behind = run(all, 2), round = fixed ? behind : run(all, 62), side = all.some(low) ? run(all.filter((e) => !low(e)), 62) : round, own = [...new Set([behind, round, side])]; let k = 0; for (const R of own) R.L.forEach((e, i) => { R.at[i] = k; k += e.pack.J.length; R.at[i + 1] = k; }); for (const R of own) if (!R.L.length) R.at[0] = k;
    const I = new B.pool(Math.max(3, k)); for (const R of own) R.L.forEach((e, i) => this._write(I, R.at[i], e, true)); return { I, runs: [behind, round, side], sig: this._signOf(near, q) };
  }
  _write(I, k, e, on) { const J = e.pack.J, v = e.first; for (let i = 0; i < J.length; i++) I[k++] = on ? J[i] + v : 0; }
  _far(B) {
    if (B.sig !== this.sig && (!this.calm || this.due === B || B.spare?.sig === this.sig)) this._runs(B); const F = this.F, v = this.v, cx = v[0], cz = v[1], ta = v[2], tb = v[3], far = B.deep ? v[7] : v[4], back = v[5], low = v[6], tc = v[8], x = this.x, V = B.vis, R = B.runs[this.low ? (this.round ? 1 : 0) : 2], L = R.L, S = R.S;
    const d1 = cz - B.zmin > 0.5 ? cz - B.zmin : 0.5, d2 = cz - B.zmax > 0.5 ? cz - B.zmax : 0.5; let hi = back > 0 ? cx + back : cx + (d1 * tb > d2 * tb ? d1 : d2) * tb; if (back === 0 && !(hi < far)) hi = far; if (B.far === 5) { const m = x + (B.model.nearOf ?? this.near) * 1.5; if (m < hi) hi = m; } hi += R.over; let i = R.i, a = -1, b = -1, n = 0; while (i > 0 && S[i - 1] > x) i--; while (i < L.length && S[i] <= x) i++; R.i = i;
    for (; i < L.length && S[i] <= hi; i++) {
      const e = L[i], on = e.on && !e.off ? 1 : 0; if (on !== R.on[i]) { const I = B.meshes[0].geometry.index; R.on[i] = on; this._write(I.array, R.at[i], e, on); I.addUpdateRange(R.at[i], e.pack.J.length); I.needsUpdate = true; }      // (broken by the rider, or whole again)
      if (!on) continue; const o = e.id * 8, x0 = F[o], x1 = F[o + 1], until = e.model.until; if (until && x0 - x > until) continue; const u = cz - F[o + 2] > 0.5 ? cz - F[o + 2] : 0.5, w = cz - F[o + 3] > 0.5 ? cz - F[o + 3] : 0.5, s = F[o + 2] - cz > 0.5 ? (F[o + 2] - cz) * tc : -1e9, l = back > 0 ? cx - back : cx + (u * ta < w * ta ? (s > u * ta ? s : u * ta) : s > w * ta ? s : w * ta), r = back > 0 ? cx + back : cx + (u * tb > w * tb ? u : w) * tb;
      if (x1 < (l < low ? l : low) || x0 > r || (back === 0 && x0 > far)) continue; if (n < 5) V[n] = e; n++; if (a < 0) a = i; b = i;
    }
    const o = B.meshes[0]; B.n = n; o.visible = n > 0; if (n) { this._order(B, n); o.geometry.setDrawRange(R.at[a], R.at[b + 1] - R.at[a]); }
  }
  // Colour, and two values in one: a random number that belongs to this copy, how much sun it gets (see VS)
  _tint(e) { const t = e.tint, o = this._t || (this._t = [1, 1, 1, 0]); o[0] = t ? t[0] : 1; o[1] = t ? t[1] : 1; o[2] = t ? t[2] : 1; o[3] = e.sun === undefined ? e.k : e.k * 0.999 + Math.round((1 - e.sun) * 16); return o; }
  // Every place where a model stands
  all(name) { for (const [m, L] of this.lists) if (m.name === name) return L; return []; }
  // 0 close, 1 a little simpler, 2 far away, 3 a box, 4 together with others, 5 the same close by: how far ahead of the camera the version `far` of a model is drawn, from … to …, for things in the open and for those
  // that only have a back (low, plain)
  _span(m, far, out) {
    const N = m.nearOf ?? this.near, I = Infinity; if (m.small) { const e = N * (m.turn || 1.5); out[0] = far ? e : -I; out[1] = far ? I : e; out[2] = far ? -I : I; out[3] = -out[2]; return; }
    const box = m.boxed ? m.boxAt : I, mini = m.mini ? N * (m.step || m.card || 2.6) : I, box1 = m.boxed ? m.boxLow : I, mini1 = m.mini ? N * 1.3 : I, less = (a, b) => (a < b ? a : b);
    const near = m.close ? less(this.near, m.close === true ? 15 : m.close) : this.near; out[0] = far === 3 ? box : far === 2 ? mini : far ? near : -I; out[1] = far === 3 ? I : far === 2 ? box : far ? less(mini, box) : less(near, less(mini, box)); out[2] = far === 3 ? box1 : far === 2 ? mini1 : far ? -I : I; out[3] = far === 3 ? I : far === 2 ? box1 : far ? less(mini1, box1) : -I;
  }
  // Spectators go by their true distance to the camera, for at the finish it stands beside the trail, right behind them. 0: nearer than 3.5 m, left out (he would fill the picture), 1: up to `close`, 2: further away
  _ring(o, c, close) { const F = this.F, x = F[o] > c.x ? F[o] - c.x : c.x > F[o + 1] ? c.x - F[o + 1] : 0, y = F[o + 5] > c.y ? F[o + 5] - c.y : c.y > F[o + 6] ? c.y - F[o + 6] : 0, z = F[o + 2] > c.z ? F[o + 2] - c.z : c.z > F[o + 3] ? c.z - F[o + 3] : 0, d = x * x + y * y + z * z; return d < 12.25 ? 0 : d < close * close ? 1 : 2; }
  // Weak phones leave out a share of the small plants and of the trees away from the trail, always the same ones
  _keep(m, q = this.q) { return m.kind === 'plant' ? q.grass ?? 1 : m.kind === 'tree' ? q.trees ?? 1 : 1; }
  _signOf(near, q) { return near * 1000 + (q.grass ?? 1) * 10 + (q.trees ?? 1); }      // what the lists of the pools depend on
  _sign() { const q = this.q; this.kG = q.grass ?? 1; this.kT = q.trees ?? 1; this.sig = this._signOf(this.near, q); }
  _thin(e, keep) { return e.k > keep && (e.model.kind !== 'tree' || Math.abs(e.z) > 7); }
  // Drawn from near to far, because the chip leaves out what lies behind something that is there already: what stands on the street close by, then street and open ground (renderOrder 2 and 3), then
  // everything else, after all solid things the cut-outs, last the sky (50). In steps of distance: within one step things of the same material follow each other
  _order(B, n) {
    const c = this.eye, V = B.vis; let d = 1e9, e = V[0]; if (!c) return; const F = this.F, X = c.x, Y = c.y, Z = c.z; for (let i = 0; i < n && i < 5; i++) { const q = V[i], j = q.id * 8, x = F[j] > X ? F[j] - X : X > F[j + 1] ? X - F[j + 1] : 0, y = F[j + 5] > Y ? F[j + 5] - Y : Y > F[j + 6] ? Y - F[j + 6] : 0, z = F[j + 2] > Z ? F[j + 2] - Z : Z > F[j + 3] ? Z - F[j + 3] : 0, k = x * x + y * y + z * z; if (k < d) { d = k; e = q; } }
    const s = d < 36 ? 0 : d < 144 ? 1 : d < 400 ? 2 : d < 1000 ? 3 : d < 2500 ? 4 : d < 6400 ? 5 : 6, o = d < 676 && !e.low && F[e.id * 8 + 7] < 2.2 ? 0.5 + s * 0.1 : 4 + s; for (const m of B.meshes) { const r = m.material.defines.CUT ? 30 + s : o; if (m.renderOrder !== r) m.renderOrder = r; }
  }
  // What the camera sees, in plain numbers: at depth z from x + d · a to x + d · b with d = z' - z, not farther than far, or `back` metres to both sides; `low`: from there on in any case.
  // (No function that is asked for every tree: each number that goes into one or comes out of it is wrapped up as an object of its own, on the mountain 130 KB of rubbish for every picture)
  // deep: so far reach the lists that hold nothing but the simplest versions, houses as boxes and trees as cards. A dozen triangles each: without them the street far below ended as a bare plate over the town
  // c: what stands d metres to the right of the camera (z larger than its own) is in view from x + d · c on
  view(x, z, a, b, far, back = 0, low = Infinity, deep = far, c = -1e6) { const v = this.v || (this.v = new Float64Array(9)); v[0] = x; v[1] = z; v[2] = a; v[3] = b; v[4] = far; v[5] = back; v[6] = low; v[7] = deep; v[8] = back > 0 ? -1e6 : c; }
  // The numbers of all copies side by side, for the same reason: from and to along the trail, from and to in depth, its share (k), from and to in height, middle in depth. And each as the chip gets it
  _flat() {
    let n = 0; for (const L of this.lists.values()) for (const e of L) e.id = n++; const F = this.F = new Float64Array(n * 8), W = this.W = new Float32Array(n * 16);
    for (const [m, L] of this.lists) for (const e of L) { const o = e.id * 8, b = m.box; F[o] = e.x0; F[o + 1] = e.x1; F[o + 2] = e.zc - e.zr; F[o + 3] = e.zc + e.zr; F[o + 4] = m.kind === 'tree' && Math.abs(e.z) <= 7 ? -1 : e.k; F[o + 5] = e.y + b.min.y * e.scale; F[o + 6] = e.y + b.max.y * e.scale; F[o + 7] = e.zc; W.set(e.m, e.id * 16); W.set(this._tint(e), e.id * 16 + 12); }
    for (const B of this.batches) { B.zmin = Infinity; B.zmax = -Infinity; for (const e of B.L) { B.zmin = Math.min(B.zmin, F[e.id * 8 + 2]); B.zmax = Math.max(B.zmax, F[e.id * 8 + 3]); } B.vis ||= []; B.id = B.L[0].id; }
  }
  // Another quality level in the middle of a ride (calm): the lists of the pools are written anew one after the other, one every eighth picture, and never all in the same one
  _turns() { this.due = null; if ((this.beat = (this.beat || 0) + 1) % 8) return; for (const B of this.batches) if (B.pool && B.sig !== this.sig) { this.due = B; return; } this.calm = false; }
  update() {
    if (this.turn?.length) this._turn(); if (!this.F) this._flat(); this._sign(); if (this.calm) this._turns(); const F = this.F, W = this.W, D = this.d || (this.d = new Float64Array(4)), v = this.v, cx = v[0], cz = v[1], ta = v[2], tb = v[3], far = v[4], back = v[5], low = v[6], tc = v[8], X = this.x, side = !this.low; this.round = low < X - 4 || (back > 0 ? cx - back : cx + (cz > 0.5 ? cz : 0.5) * ta) < X - 4;
    for (const B of this.batches) {
      if (B.pool) { this._far(B); continue; } const L = B.L, M = B.model, f = B.id * 8, all = L.length, max = B.max, V = B.vis, any = B.far === null, keep = M.kind === 'plant' ? this.kG : M.kind === 'tree' ? this.kT : 2, until = M.until || Infinity, half = until * (M.thin || 1) /* thin: half of these copies end earlier, far away the ground carries the picture */, d1 = cz - B.zmin > 0.5 ? cz - B.zmin : 0.5, d2 = cz - B.zmax > 0.5 ? cz - B.zmax : 0.5;
      if (!any) this._span(M, B.far, D); const a0 = any ? -Infinity : D[0], a1 = any ? Infinity : D[1], b0 = any ? -Infinity : D[2], b1 = any ? Infinity : D[3], ring = !any && B.far < 2 && M.kind === 'crowd' && M.mini ? this.eye : null;
      // the list is sorted by where things begin: from the first that can be seen to the last, and no farther than this version of the model is used
      let lo = back > 0 ? cx - back : cx + (d1 * ta < d2 * ta ? d1 : d2) * ta, hi = back > 0 ? cx + back : cx + (d1 * tb > d2 * tb ? d1 : d2) * tb; if (B.zmin - cz > 0.5 && cx + (B.zmin - cz) * tc > lo) lo = cx + (B.zmin - cz) * tc; if (low < lo) lo = low; lo -= B.wide; if (back === 0 && !(hi < far)) hi = far; { const q = X + (a1 > b1 ? a1 : b1), p = X + (a0 < b0 ? a0 : b0); if (q < hi) hi = q; if (p > lo) lo = p; }
      let key = 0, n = 0, i = B.i || 0; while (i > 0 && F[f + i * 8 - 8] >= lo) i--; while (i < all && F[f + i * 8] < lo) i++; B.i = i;
      for (; i < all && n < max; i++) {
        const o = f + i * 8, x0 = F[o]; if (x0 > hi) break; if (F[o + 4] > keep) continue; const e = L[i]; if (!e.on || e.off || e.flat || (side && (e.low || e.front))) continue; const d = x0 - X; if (d > (F[o + 4] > 0.5 ? half : until) || (ring ? d > (a1 > b1 ? a1 : b1) || this._ring(o, ring, M.close) !== B.far + 1 : !any && (e.low || e.plain ? !(d > b0 && d <= b1) : !(d > a0 && d <= a1)))) continue;
        const u = cz - F[o + 2] > 0.5 ? cz - F[o + 2] : 0.5, w = cz - F[o + 3] > 0.5 ? cz - F[o + 3] : 0.5, s = F[o + 2] - cz > 0.5 ? (F[o + 2] - cz) * tc : -1e9, l = back > 0 ? cx - back : cx + (u * ta < w * ta ? (s > u * ta ? s : u * ta) : s > w * ta ? s : w * ta), r = back > 0 ? cx + back : cx + (u * tb > w * tb ? u : w) * tb; if (F[o + 1] < (l < low ? l : low) || x0 > r || (back === 0 && x0 > far)) continue; V[n++] = e; key = (key * 31 + i + 1) | 0;
      }
      if (n === max && all > n && !B.full) { B.full = true; if (/^(localhost|127\.)/.test(location.hostname)) console.warn(`placer: more than ${n} × ${M.name} in view, raise placer.max`); }
      if (n) this._order(B, n); if (key === B.key && n === B.n) continue; B.key = key; B.n = n; const at = B.at, A = at.array; for (let j = 0; j < n; j++) { const q = V[j].id * 16, o = j * 16; for (let r = 0; r < 16; r++) A[o + r] = W[q + r]; }
      at.clearUpdateRanges(); at.addUpdateRange(0, n * 16); at.needsUpdate = n > 0; for (const m of B.meshes) { m.geometry.instanceCount = n; m.visible = n > 0; }
    }
  }
  dirty() { for (const B of this.batches) B.key = -1; }
  dispose() { for (const B of this.batches) for (const m of B.spare ? [...B.meshes, B.spare.mesh] : B.meshes) { this.scene.remove(m); m.geometry.dispose(); } this.batches = []; this.lists.clear(); }
}
