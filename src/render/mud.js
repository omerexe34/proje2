// Mud and water that stay on rider and bike. One small picture made at the start tells for every place when a splash arrives there (specks of many
// sizes, blobs with a crown of drops, streaks), every point of the hero knows how much of what the wheels throw up reaches it, and a few shared numbers
// say how far the ride has got. So the whole dirt is one picture and some arithmetic in the shader the hero has anyway.
import * as THREE from 'three';
import { patch } from './globals.js';
import { clamp, clamp01, damp, lerp, rng, smoothstep, TAU } from '../core/math.js';

const N = 512, SIZE = 0.92;                                                // points and metres of the picture; it repeats

// Red: the amount of mud at which this place is covered (dark first). Green: how thick the mud lies there. Blue: beads of water, the bigger the earlier.
// Alpha: slow patches, so that nothing is soiled or soaked evenly
export function splatter(n = N) {
  const r = rng(77), T = new Float32Array(n * n).fill(2), G = new Float32Array(n * n), D = new Float32Array(n * n), m = n - 1, k = n / 512, out = new Uint8Array(n * n * 4);
  // noise that repeats with the picture, ready for every point: x runs along a row
  const grid = (g, s) => { const q = rng(s), L = Array.from({ length: g * g }, () => q()), F = new Float32Array(n * n), I = new Int16Array(n), J = new Int16Array(n), W = new Float32Array(n), R = new Float32Array(g); for (let i = 0; i < n; i++) { const X = i / n * g, f = X - Math.floor(X); I[i] = Math.floor(X) % g; J[i] = (I[i] + 1) % g; W[i] = f * f * (3 - 2 * f); }
    for (let y = 0; y < n; y++) { const a = I[y] * g, b = J[y] * g, v = W[y], o = y * n; for (let i = 0; i < g; i++) R[i] = lerp(L[a + i], L[b + i], v); for (let x = 0; x < n; x++) { const c = R[I[x]]; F[o + x] = c + (R[J[x]] - c) * W[x]; } } return F; }, a5 = grid(5, 1), a11 = grid(11, 2), a29 = grid(29, 3), a80 = grid(80, 4);
  // e: distance to the edge in points (negative inside) → arrival time and thickness; the edge creeps outwards while more arrives
  const dot = (x, y, R, b, halo, thick) => { const q = Math.ceil(R + halo), X = Math.round(x), Y = Math.round(y); for (let j = -q; j <= q; j++) for (let i = -q; i <= q; i++) { const u = X + i - x, v = Y + j - y, d = Math.sqrt(u * u + v * v), e = d - R; if (e >= halo) continue; const o = ((Y + j) & m) * n + ((X + i) & m), t = e < 0 ? b : b + 0.06 + 0.5 * e / halo; if (t < T[o]) { T[o] = t; G[o] = e < 0 ? thick * Math.sqrt(1 - (d * d) / (R * R)) : 0; } } };
  // a drop that ran out into a streak: pointed at the start, a round head at the far end
  const streak = (x, y, a, L, R, b, thick) => { const c = Math.cos(a), s = Math.sin(a), q = Math.ceil(L + R + 3); for (let j = -q; j <= q; j++) for (let i = -q; i <= q; i++) { const u = i * c + j * s, v = -i * s + j * c, f = clamp01((u + L) / (2 * L)), w = R * (0.16 + 0.84 * f * f), e = u > L ? Math.hypot(u - L, v) - R : u < -L ? 9 : Math.abs(v) - w; if (e >= 2.5) continue; const o = ((Math.round(y) + j) & m) * n + ((Math.round(x) + i) & m), t = e < 0 ? b : b + 0.06 + 0.2 * e; if (t < T[o]) { T[o] = t; G[o] = e < 0 ? thick * (0.35 + 0.65 * f) * Math.sqrt(1 - Math.min(1, (v / w) ** 2)) : 0; } } };
  const rim = new Float32Array(66), blob = (x, y, R, b, crown) => {                                   // a lump that bursts: ragged outline; the big ones with a crown of fingers and drops
    const p = [r() * TAU, r() * TAU, r() * TAU, r() * TAU], w = [0.16, 0.12, 0.09, 0.07], halo = 5 + R * 0.4, q = Math.ceil(R * 1.5 + halo), sx = r.range(0.62, 1), up = r.range(-0.7, 0.7), cu = Math.cos(up), su = Math.sin(up), X = Math.round(x), Y = Math.round(y);
    for (let i = 0; i <= 64; i++) { const a = i / 64 * TAU; rim[i] = R * (1 + w[0] * Math.sin(2 * a + p[0]) + w[1] * Math.sin(3 * a + p[1]) + w[2] * Math.sin(5 * a + p[2]) + w[3] * Math.sin(9 * a + p[3])); }
    for (let j = -q; j <= q; j++) for (let i = -q; i <= q; i++) { const u = (i * cu + j * su) / sx, v = -i * su + j * cu, d = Math.sqrt(u * u + v * v); if (d > R * 1.44 + halo) continue; const a = (Math.atan2(v, u) / TAU + 1) % 1 * 64, k = a | 0, R1 = rim[k] + (rim[k + 1] - rim[k]) * (a - k), e = d - R1; if (e >= halo) continue;
      const o = ((Y + j) & m) * n + ((X + i) & m), t = e < 0 ? b + 0.05 * (1 + e / R1) : b + 0.05 + 0.5 * e / halo, f = d / R1; if (t < T[o]) { T[o] = t; G[o] = e < 0 ? clamp01(0.40 + 0.2 * f * f * f + 0.55 * a80[o] * (0.4 + a29[o]) - 0.5 * smoothstep(0.8, 1, f)) : 0; } }
    for (let i = 0, c = crown ? r.int(9, 22) : 0; i < c; i++) { const a = r() * TAU, d = R * r.range(1.12, 2.5), s = R * r.range(0.05, 0.2) * (1.5 - 0.35 * d / R), X = x + Math.cos(a) * d, Y = y + Math.sin(a) * d; if (s < 1.1) continue; if (r() < 0.45) streak(X, Y, a, s * r.range(1.4, 3), Math.max(1.3, s * 0.7), b + r() * 0.08, 0.5); else dot(X, Y, Math.max(1.4, s), b + r() * 0.08, 3, 0.6); }
  };
  // Splashes come in flocks: around some places much lands, in between little
  const C = Array.from({ length: 26 }, () => [r() * n, r() * n, k * r.range(18, 60)]), near = () => { if (r() < 0.42) return [r() * n, r() * n]; const c = r.pick(C); return [c[0] + r.gauss() * c[2] + 4 * n, c[1] + r.gauss() * c[2] + 4 * n]; };
  // (what a tyre throws up is a spray: thousands of small drops, short streaks, few clods. Many large blobs made a white helmet look like a dalmatian)
  for (let i = 0; i < 22; i++) blob(...near(), k * (4 + 7.5 * r() ** 2.2), 0.24 + 0.62 * r() ** 1.2, true);
  for (let i = 0; i < 150; i++) blob(...near(), k * (2.0 + 3.4 * r() ** 2), 0.08 + 0.84 * r() ** 1.4);
  for (let i = 0; i < 280; i++) streak(...near(), Math.PI / 2 + r.gauss() * 0.42, k * r.range(4, 13), k * r.range(1.1, 2.3), 0.06 + 0.86 * r(), 0.55);
  for (let i = 0; i < 2600; i++) dot(...near(), k * (0.9 + 1.5 * r() ** 2.4), 0.03 + 0.92 * r(), 2.5, 0.4);      // (in the ride, where a point of the screen is 3 mm wide, they run together to a soft veil)
  // beads of water
  for (let i = 0; i < 1500; i++) { const R = k * (1.1 + 3.4 * r() ** 3), x = r() * n, y = r() * n, b = r(), q = Math.ceil(R); for (let j = -q; j <= q; j++) for (let l = -q; l <= q; l++) { const u = l + Math.round(x) - x, v = (j + Math.round(y) - y) * 0.86, d = Math.sqrt(u * u + v * v) / R; if (d < 1) { const o = ((Math.round(y) + j) & m) * n + ((Math.round(x) + l) & m); D[o] = Math.max(D[o], 0.55 * (1 - b) + 0.45 * Math.sqrt(1 - d * d)); } } }
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const o = y * n + x, t = x * n + y, s = 0.5 * a5[o] + 0.3 * a11[o] + 0.2 * a29[o], c = 0.62 + 0.55 * (0.2 * a11[t] + 0.38 * a29[o] + 0.42 * a80[o]);            // where so much has arrived that one splash lies on the other
    if (c < T[o]) { T[o] = c; G[o] = 0.35 + 0.5 * a80[o] * a29[t]; }
    out[o * 4] = 255 * clamp01(T[o]); out[o * 4 + 1] = 255 * clamp01(G[o] * (0.86 + 0.28 * a80[o])); out[o * 4 + 2] = 255 * clamp01(D[o]); out[o * 4 + 3] = 255 * clamp01((s - 0.2) * 1.67);
  }
  return out;
}

// ---- where it lands --------------------------------------------------------------------------------------------------------
// In bike space (contract: +X forward, +Y up, origin = bottom bracket). What a wheel throws up flies in from its side: the rear wheel hits swingarm, seat
// tube, calves and shoes, then the seat of the trousers, a stripe up the back and the back of the helmet; the front wheel hits fork, down tube, shins, knees,
// chest and goggles. at: the point everything flies towards, axle: where it comes from
const WHEELS = [{ at: [0.80, 0.60], axle: [-0.44, 0.01], shift: 0 }, { at: [-0.62, 0.74], axle: [0.815, 0.01], shift: 0.31 }], R0 = 0.36, FAR = 3.2;
// p, n: place and direction of the surface, only: which wheel (-1 = the one that sends more) → out: place on the picture (metres), share of the mud, share
// of the water. Where the two meet the picture jumps, so there it gets less
function reach(x, y, z, nx, ny, only, out) {
  let best = -1, next = 0; const low = smoothstep(0.42, -0.12, y);
  for (let i = 0; i < 2; i++) {
    if (only >= 0 && i !== only) continue; const w = WHEELS[i], rx = x - w.at[0], ry = y - w.at[1], r = Math.sqrt(rx * rx + ry * ry), ex = rx / r, ey = ry / r, ax = x - w.axle[0], ay = y - w.axle[1], d = Math.max(0, Math.sqrt(ax * ax + ay * ay) - R0), face = smoothstep(-0.55, 0.8, nx * ex + ny * ey);
    const wide = 0.10 + 0.17 * d, q = (z / wide) ** 2, side = 0.76 * Math.exp(-0.6 * q) + 0.24 * Math.exp(-0.08 * q), near = 1.12 / (1 + (d / 0.95) ** 1.7), all = Math.max(0.72 * Math.exp(-((d / 0.4) ** 2)), 0.80 * low), m = near * (side * (1 - 0.7 * low) + 0.7 * low) * (all + (1 - all) * face);
    if (m <= best) next = m; else { next = best; best = m; const a = Math.atan2(ry, w.shift ? rx : -rx); out[0] = z + 0.34 * r + w.shift; out[1] = a * 0.98 + 0.34 * r + w.shift * 2; out[2] = m; }      // seen from where it comes the picture lies flat; along the flight it is stretched three times: streaks
  }
  out[3] = clamp01(out[2] * 1.25 + 0.35 * low); if (next > 0) out[2] *= 0.35 + 0.65 * smoothstep(0, 0.22, 1 - next / best);
}
// Parts of the bike have big triangles, a jump inside one would show: each belongs to one wheel (the saddle and its post are part of the frame)
const from = (name, x, y) => (/^(Swing|Cass|Der|Jock|Rock|Link|Shock)/.test(name) ? 0 : /^Frame/.test(name) ? (x < -0.05 && y > 0.22 && !/_1$/.test(name) ? 0 : 1) : /^(Fork|Number|Lever|Crank|Pedal|Hoses)/.test(name) ? 1 : -1);
const _p = new THREE.Vector3(), _n = new THREE.Vector3(), _o = [0, 0, 0, 0], _i = new THREE.Matrix4(), _w = [new THREE.Matrix4(), new THREE.Matrix4()], _b = new THREE.Matrix4(), _e = new Float32Array(16), tau3 = 3 * SIZE / TAU;
// Every point of rider and bike learns its place and its share, once, in the pose of somebody who rides (attribute `soil`). New gear is added when it is put on
export function expose(hero) {
  const todo = []; hero.group.traverse((o) => { const g = o.isMesh && o.geometry; if (g && g.attributes.position?.count && !g.attributes.soil) todo.push(o); }); if (!todo.length) return;
  hero.ridingPose(); _i.copy(hero.root.matrixWorld).invert(); const B = hero.bike.nodes, wheels = [B.RearWheel, B.FrontWheel, B.SpinRearWheel, B.SpinFrontWheel]; wheels.forEach((w, i) => w && i < 2 && _w[i].copy(w.matrixWorld).invert());
  const wheelOf = (b) => { for (let o = b; o; o = o.parent) { const i = wheels.indexOf(o); if (i >= 0) return i; } return -1; }, done = new Map(), ID = new THREE.Matrix4();
  for (const o of todo) {
    const g = o.geometry; if (g.attributes.soil) continue; const P = g.attributes.position, A = g.attributes.normal, n = P.count, S = new Int16Array(n * 4), sk = o.isSkinnedMesh && o.skeleton, I = sk && g.attributes.skinIndex, W = sk && g.attributes.skinWeight, still = sk && o.bindMatrix.equals(ID); let of = null;
    if (sk) { if (!done.has(sk)) { sk.update(); done.set(sk, sk.bones.map(wheelOf)); } of = done.get(sk); }
    for (let i = 0; i < n; i++) {
      let turn = -1; const name = sk ? sk.bones[I.getX(i)].name : o.name;
      if (sk) { const b = I.getX(i), M = sk.boneMatrices; turn = of[b]; if (W.getX(i) > 0.999) _b.fromArray(M, b * 16); else { _e.fill(0); for (let k = 0; k < 4; k++) { const w = W.getComponent(i, k), c = I.getComponent(i, k) * 16; if (w) for (let j = 0; j < 16; j++) _e[j] += M[c + j] * w; } _b.fromArray(_e); } if (!still) _b.multiply(o.bindMatrix); } else if (!i) _b.copy(o.matrixWorld);
      _p.fromBufferAttribute(P, i).applyMatrix4(_b); if (A) _n.fromBufferAttribute(A, i).transformDirection(_b); else _n.set(0, 1, 0);
      if (o.isInstancedMesh) { _o[0] = P.getX(i) * 4; _o[1] = P.getY(i) * 4 + P.getZ(i); _o[2] = 0.55; _o[3] = 0.6; }       // the chain takes everything along
      else if (turn >= 0) {                                                // turning parts: round the wheel. Between the knobs the mud stays, on top of them the ground wipes it off
        _p.applyMatrix4(turn < 2 ? _w[turn] : _w[turn - 2]); const r = Math.sqrt(_p.x * _p.x + _p.y * _p.y), a = Math.atan2(_p.y, _p.x), z = _p.z;
        if (r > 0.27) { _o[0] = a * tau3 + turn * 0.2; _o[1] = z + Math.sign(z) * (R0 - r); _o[2] = turn > 1 ? 1.15 : r > 0.353 ? 0.92 : r > 0.325 ? 1.25 : r > 0.31 ? 1.05 : 0.7; } else { _o[0] = _p.x + turn * 0.2; _o[1] = _p.y + z; _o[2] = r > 0.05 && r < 0.12 ? 0.22 : 0.4; } _o[3] = r > 0.27 ? 0.45 : 0.6;      // wet rubber is black and half shiny, drops do not stay on a wheel that turns
      } else { _p.applyMatrix4(_i); _n.transformDirection(_i); reach(_p.x, _p.y, _p.z, _n.x, _n.y, from(name, _p.x, _p.y), _o); if (/^Number/.test(name)) _o[2] *= 0.5; else if (_p.x < 0 && /^Jersey/.test(o.name)) _o[2] *= 1 - 0.6 * smoothstep(0.26, 0.13, Math.abs(_p.z)) * smoothstep(0.66, 0.84, _p.y) * smoothstep(1.16, 1.02, _p.y); }       // the numbers of bike and rider stay readable
      S[i * 4] = clamp(_o[0] / FAR, -1, 1) * 32767; S[i * 4 + 1] = clamp(_o[1] / FAR, -1, 1) * 32767; S[i * 4 + 2] = clamp(_o[2] / 1.25, 0, 1) * 32767; S[i * 4 + 3] = clamp01(_o[3]) * 32767;
    }
    g.setAttribute('soil', new THREE.BufferAttribute(S, 4, true));
  }
  hero.ridingPose(true);
}

// ---- on the screen ---------------------------------------------------------------------------------------------------------
// uSoil: mud, water, how dry the mud is, fresh mud on the tyres and right beside them; uMudW, uMudD: mud wet and dry (scene light, as the materials)
export const SOIL = { uSoilT: { value: null }, uSoil: { value: new THREE.Vector4() }, uMudW: { value: new THREE.Color('#4a3321') }, uMudD: { value: new THREE.Color('#8f7252') } };
function picture() { const t = new THREE.DataTexture(splatter(), N, N); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 2; t.needsUpdate = true; return t; }
const f1 = (v) => v.toFixed(4);
// One drop per square, each with its own time, place and size
const SPECK = '\nfloat speck( vec2 q ){ vec2 c = floor( q ), f = q - c - 0.5; float h = fract( sin( dot( c, vec2( 12.9898, 78.233 ) ) ) * 43758.5453 ), k = fract( h * 61.7 ), r = 0.10 + 0.34 * k * k; f -= ( vec2( k, fract( h * 17.3 ) ) - 0.5 ) * 0.5; return h * 0.9 + 0.05 + smoothstep( 0.4 * r, r, length( f ) ); }';
// Goes over every material of the hero right after its normal is known and before the light is computed. cloth: soaks up water and gets darker, instead of
// carrying it as a film; own: the vertex colour is the colour of the part itself and not only shade; low: weak phones get the mud alone, without relief and water, and
// its pattern is computed: no picture is made and none is read. (own as text: a condition of the shader, where one material shows many)
export function soilShade(m, { cloth = false, own = false, low = false } = {}) {
  if (!low) SOIL.uSoilT.value = SOIL.uSoilT.value || picture();
  return patch(m, (s) => {
    Object.assign(s.uniforms, SOIL); s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 soil; varying vec4 vSoil;').replace('#include <begin_vertex>', `#include <begin_vertex>\nvSoil = vec4( soil.xy * ${f1(FAR / SIZE)}, soil.z * 1.25, soil.w );`);
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\n#define SOIL\nuniform sampler2D uSoilT; uniform vec4 uSoil; uniform vec3 uMudW, uMudD; varying vec4 vSoil;' + (low ? SPECK : '')).replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
      float soilC = 0.0, soilB = 0.0;                                      // covered with mud, under running water
      if ( uSoil.x + uSoil.y + uSoil.w > 0.0 ) {
        ${low ? 'vec4 st = vec4( min( min( speck( vSoil.xy * 21.0 ), speck( vSoil.yx * 32.0 + 3.7 ) ), 0.86 + 0.2 * sin( vSoil.x * 31.0 + 2.0 * sin( vSoil.y * 23.0 ) ) ), 0.45, 0.0, 0.5 );' : 'vec3 sx = dFdx( - vViewPosition ), sy = dFdy( - vViewPosition ); float px = min( dot( sx, sx ) * 1.1e5, 1.0 ); vec4 st = texture2D( uSoilT, vSoil.xy, 0.8 * px );      // px: how large a point of the screen is on the cloth (3 mm: 1)'}
        float am = ( uSoil.x * vSoil.z + uSoil.w * 2.0 * max( vSoil.z - 0.75, 0.0 ) ) * ( 0.72 + 0.56 * st.a ), dry = clamp( uSoil.z * 1.6 - 0.6 * st.g, 0.0, 1.0 ), ao = ${own ? '0.85' : '1.0'};
        #ifdef USE_COLOR
          ${typeof own === 'string' ? `if ( ! ( ${own} ) ) ao = vColor.r;` : own ? '' : 'ao = vColor.r;'}
        #endif
        ${low ? 'const float px = 1.0;' : ''} soilC = clamp( ( am - st.r ) * ( 12.5 - 7.3 * px ) + 0.5, 0.0, 1.0 ) * min( 20.0 * am, 1.0 ) * min( 0.64 + 1.1 * st.g, 1.0 );      // thin mud lets the cloth through
        ${low ? '' : `float wm = uSoil.y * vSoil.w * ( 0.6 + 0.8 * st.a ), soak = clamp( wm * 1.6 - 0.3, 0.0, 1.0 ); ${cloth ? '' : 'soilB = clamp( ( st.b - 1.0 + 0.92 * wm ) * 2.0, 0.0, 1.0 ) * ( 1.0 - soilC ) * ( 1.0 - 0.6 * px );'}
        float edge = clamp( ( am - st.r ) * 4.2 + 1.0, 0.0, 1.0 ) * ( 1.0 - 0.7 * uSoil.z ), damp = ${cloth ? 'max( soak, ( 0.8 - 0.4 * px ) * edge )' : 'soak'};      // the wet ring around fresh mud
        diffuseColor.rgb *= 1.0 - ${cloth ? '0.46' : '0.12'} * damp; roughnessFactor = mix( roughnessFactor, ${cloth ? '0.62' : 'roughnessFactor * 0.55'}, 0.8 * damp );`}
        diffuseColor.rgb = mix( diffuseColor.rgb, mix( uMudW, uMudD, dry ) * ( 0.72 + 0.56 * st.g ) * ao, soilC ); metalnessFactor *= 1.0 - soilC; roughnessFactor = mix( roughnessFactor, mix( 0.34, 0.96, dry ), soilC );
        ${low ? '' : `${cloth ? '' : 'diffuseColor.rgb *= 1.0 - 0.16 * soilB; roughnessFactor = mix( roughnessFactor, 0.10, soilB );      // water runs down smooth paint in thin glossy trails (as raised beads they had stairs for edges, and looked like chipped paint)'}
        float hi = clamp( ( am - st.r ) * 4.2, 0.0, 1.0 ) * ( 0.0007 + 0.0013 * st.g ) * ( 1.0 - 0.8 * px ); vec3 sn = normalize( mix( normal, nonPerturbedNormal, 0.75 * soilC ) ), r1 = cross( sy, sn ), r2 = cross( sn, sx ); float det = dot( sx, r1 );
        vec3 sg = ( dFdx( hi ) * r1 + dFdy( hi ) * r2 ) / ( abs( det ) + 1e-12 ); sg *= inversesqrt( 1.0 + 1.6 * dot( sg, sg ) ); normal = normalize( sn - sign( det ) * sg );      // steep edges are held back, far away they would only sparkle`}
      }`);
  }, 'soil' + (cloth ? 'c' : '') + (own ? 'o' : '') + (low ? 'l' : ''));
}
