// Karadeniz: the tea gardens above Rize, just after the rain. The sun breaks through, everything drips and shines, mist hangs between the hills, water runs
// everywhere. Left the hill rises, right it falls to the stream. What stands where follows the zones, marks and jumps of the level, never fixed numbers.
// (Drawing: city.js; ground beside the trail: hill.js; water, mist, tea, rock and ropes: karadeniz_fx.js; light: looks.json)
import * as THREE from 'three';
import { hill } from '../hill.js';
import { Heap, Movers, Puffs, Shafts, Water, cliff, hedge, ropes, solid } from './karadeniz_fx.js';
import { clamp, clamp01, lerp, noise2, rng, smoothstep } from '../../core/math.js';

// The land beside the trail, zone by zone. cut: how high the bank is, yard: metres of nearly level ground on the left (slope s0), then the hill (s1), wave: how far
// its spurs stand out; deep, far: how deep below the trail and how far to the right the stream runs, sh: level ground on the right, lip: how much higher it lies than the
// trail; grass: 0 floor of the wood … 1 meadow; wood: how closely trees stand (left, right)
const PLAN = {
  yayla: { cut: 0.12, yard: 18, s0: 0.03, s1: 0.25, wave: 1.5, deep: 27, far: 42, sh: 7, lip: 0, grass: 1, wood: [0.05, 0.03], bump: 0.8 },
  cay: { cut: 0.30, yard: 0, s0: 0.42, s1: 0.42, wave: 5.5, deep: 17, far: 42, sh: 0, lip: 0, grass: 0.35, wood: [0, 0], bump: 0.2 },
  serender: { cut: 0.14, yard: 15, s0: 0.03, s1: 0.36, wave: 2.5, deep: 14, far: 48, sh: 13, lip: 0, grass: 0.9, wood: [0.08, 0.05], bump: 0.35 },
  sis: { cut: 0.50, yard: 0, s0: 0.34, s1: 0.42, wave: 3, deep: 15, far: 32, sh: 2, lip: 0, grass: 0, wood: [1, 1], bump: 1 },
  asma: { cut: 0.45, yard: 0, s0: 0.42, s1: 0.50, wave: 1, deep: 21, far: 26, sh: 0.6, lip: 0, grass: 0.25, wood: [0.75, 0.55], bump: 0.8 },
  teleferik: { cut: 0.32, yard: 0, s0: 0.42, s1: 0.44, wave: 5, deep: 13, far: 34, sh: 1, lip: 0, grass: 0.35, wood: [0, 0], bump: 0.2 },
  yaris: { cut: 0.90, yard: 0, s0: 0.36, s1: 0.44, wave: 4.5, deep: 12, far: 34, sh: 5.6, lip: 0.75, grass: 0.35, wood: [0, 0], bump: 0.15 },
  degirmen: { cut: 0.18, yard: 13, s0: 0.03, s1: 0.42, wave: 2.5, deep: 8, far: 46, sh: 6, lip: 0, grass: 0.8, wood: [0.30, 0.25], bump: 0.5 },
  kemer: { cut: 0.35, yard: 4, s0: 0.10, s1: 0.42, wave: 2, deep: 10, far: 23, sh: 0.8, lip: 0, grass: 0.5, wood: [0.60, 0.45], bump: 0.7 },
  mahalle: { cut: 0.12, yard: 16, s0: 0.02, s1: 0.36, wave: 2, deep: 8, far: 40, sh: 15, lip: 0, grass: 0.9, wood: [0.08, 0.06], bump: 0.2 },
  meydan: { cut: 0.03, yard: 21, s0: 0.01, s1: 0.33, wave: 2, deep: 7, far: 48, sh: 19, lip: 0, grass: 0.85, wood: [0.06, 0.06], bump: 0.15 },
};
const KEYS = ['cut', 'yard', 's0', 's1', 'wave', 'deep', 'far', 'sh', 'lip', 'grass', 'bump'], UP = [0, 0.45, 1.1, 2.1, 3.5, 5.4, 7.8, 11, 15, 20, 27, 36, 48, 64], DOWN = [0, 0.5, 1.3, 2.6, 4.6, 7.5, 11.5, 17, 24, 33, 45, 60, 80, 110];      // rows of corners of hill.js

// GROWN: here grass or the floor of the wood grows into the lane itself (a surface of its own, told apart by a colour that is nearly white)
const GROWN = '#fffffe', lane = (tile, tint) => [{ z0: -4.62, z1: -3.6, tile: 'trailedge' }, { z0: -3.6, z1: 1.2, tile, tint, feet: true }, { z0: 1.2, z1: 2.12, tile: 'trailedge' }], front = { tile: 'earthwall', edgeTile: 'trailedge', edge: 0.12, h: 0, z: 2.1, deep: 5 }, wide = (tile) => [{ z0: -4.62, z1: 2.12, tile, feet: true }];
const TRAIL = { lanes: lane('trail'), front, wall: 'earthwall', riser: 'earthwall' }, GREEN = { ...TRAIL, lanes: lane('trail', GROWN) }, STEPS = { lanes: lane('step'), stepTile: 'step', front, wall: 'stonewall', riser: 'stonewall' };
const PAVED = { lanes: wide('cobble'), front, wall: 'stonewall', riser: 'stonewall' }, BED = { lanes: wide('bed'), front: { ...front, tile: 'rockface' }, wall: 'rockface', riser: 'rockface' };
let grown = [];

export default {
  id: 'karadeniz', kind: 'city', cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'karadeniz', surface: 'dirt', tiles: ['trail', 'trailedge', 'forestfloor', 'meadow', 'rockface', 'earthwall', 'stonewall', 'step', 'cobble', 'tea', 'bed'],
  kits: ['karadeniz', 'karadeniz_green', 'crowd_uludag', 'uludag', 'street_uludag'], reach: 160, near: 20, skyArea: [40, 140, -15, 35],
  street: { section: (surf, x, g) => (g.step ? STEPS : surf === 'rock' || surf === 'water' ? BED : surf === 'cobble' || surf === 'stone' ? PAVED : grown.some(([a, b]) => x > a && x < b) ? GREEN : TRAIL) },
  wind: { x: 1, z: 0.3, strength: 0.7 }, wet: { share: 0.07, damp: 0.22, mud: 6, kerb: false, long: 1.6, glit: [0.35, '#fff4dc'], clouds: 0.5, vivid: 1.25, mudColor: '#6a4730', seed: 11 }, grade: { bloom: 0.38 },
  // the last drops of the shower are still falling in the wood (metres along the trail → how much; `prepare` sets them from the zones)
  rain: { at: [[212, 0], [245, 0.45], [300, 0.5], [326, 0]], drip: 0.5 },
  smash: { sack: { props: ['tea_sack', 'tea_basket'], name: 'Çay Çuvalı', colors: ['#6f9a3a', '#8fb84e', '#c9b68c'], sound: 'crate' }, stump: { props: ['stump'], name: 'Kütük', colors: ['#6b4f30', '#8f6f48', '#4c6a2a'], sound: 'crate' } },
  prepare(T) { const z = (n) => T.zones.find((q) => q.name === n), s = z('sis'); if (s) this.rain = { at: [[s.x0 - 14, 0], [s.x0 + 19, 0.42], [s.x1 - 22, 0.48], [s.x1 + 4, 0]], drip: 0.5 }; grown = ['yayla', 'sis', 'mahalle'].map(z).filter(Boolean).map((q) => [q.name === 'yayla' ? -99 : q.x0, q.x1]); },

  build(w) {
    const T = w.track, r = () => w.r(), K = w.kits, sun = w.sun, has = (...n) => n.filter((k) => K.has(k)), first = (...n) => n.find((k) => K.has(k)), pick = (l) => l[Math.floor(r() * l.length)], Z = T.zones, zone = (n) => Z.find((q) => q.name === n), zx = (n, f) => { const q = zone(n); return q ? lerp(q.x0, q.x1, f) : NaN; }, feat = (t) => T.features.find((f) => f.title === t); w.placer.max = 260;
    for (const n of ['tea_row_a', 'tea_row_b']) { const M = K.get(n), F = K.get(n + '_far'); if (M && F) { M.far = M.mini = F.parts; M.card = 1.3; } } K.cards(K.like('fir_', 'alder', 'chestnut'));
    for (const n of K.like('fern', 'grass_patch', 'flowers', 'moss_boulder', 'wet_rocks', 'ivy_rocks', 'butterbur', 'rhododendron', 'hazel', 'kale', 'corn_patch')) K.get(n).until = /rhodo|hazel|corn/.test(n) ? 95 : /flowers|butterbur|fern_big|ivy|moss|wet/.test(n) ? 66 : 48;
    const X0 = T.x0 - 40, X1 = T.finishX + 240, streams = T.marks.filter((m) => m.type === 'stream'), mark = (n) => streams.find((m) => m.name === n), G1 = mark('selale'), G1b = mark('selale2') || G1, G2 = mark('kemer'), FORDS = streams.filter((m) => m.top === undefined), W = (x) => 0.6 * Math.sin(x * 0.0997 + 1.1) + 0.4 * Math.sin(x * 0.1653 + 2.6);

    // ---- the shape of the land, in heights of the world -------------------------------------------------------------------------------
    const S = (x) => T.street(clamp(x, T.x0, T.finishX + 60)) - 0.13 * Math.max(0, x - T.finishX - 60), cuts = streams.filter((m) => m.top !== undefined);
    const over = (x) => { for (const c of cuts) if (x > c.x0 - 0.4 && x < c.x1 + 0.5) return lerp(S(c.x0 - 0.5), S(c.x1 + 0.6), clamp01((x - c.x0) / (c.x1 - c.x0))); return S(x); };        // the trail with its bridges
    const N = Math.ceil(X1 + 60 - X0), at = (A, x) => { const f = clamp(x - X0, 0, N - 0.001), i = f | 0; return A[i] + (A[i + 1] - A[i]) * (f - i); }, soft = new Float32Array(N + 1), P = {}; for (const k of [...KEYS, 'wl', 'wr']) P[k] = new Float32Array(N + 1);
    { const raw = Float32Array.from({ length: N + 1 }, (_, i) => over(X0 + i)), R = 11; for (let i = 0; i <= N; i++) { let s = 0, q = 0; for (let j = -R; j <= R; j++) { const k = R + 1 - Math.abs(j), o = i + j; s += k * (o < 0 ? raw[0] : o > N ? raw[N] - (o - N) * 0.13 : raw[o]); q += k; } soft[i] = s / q; } }
    for (let i = 0; i <= N; i++) { let n = 0; for (let q = -10; q <= 10; q += 2) { const X = X0 + i + q, z = Z.find((v) => X >= v.x0 && X < v.x1) || (X < Z[0].x0 ? Z[0] : Z[Z.length - 1]), p = PLAN[z.name], k = 11 - Math.abs(q); for (const a of KEYS) P[a][i] += p[a] * k; P.wl[i] += p.wood[0] * k; P.wr[i] += p.wood[1] * k; n += k; } for (const a in P) P[a][i] /= n; }
    const sy = new Float32Array(N + 1); for (let i = 0; i <= N; i++) sy[i] = Math.min(soft[i] - P.deep[i], i ? sy[i - 1] - 0.03 : 1e9);                                                                       // the stream never runs uphill
    const inside = (Q, x, z) => { let d = 1e9, s = false; for (let i = 0, j = Q.length - 1; i < Q.length; j = i++) { const [ax, az] = Q[j], [bx, bz] = Q[i], ex = bx - ax, ez = bz - az, t = clamp01(((x - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez)); d = Math.min(d, Math.hypot(ax + ex * t - x, az + ez * t - z)); if ((az > z) !== (bz > z) && x < ex * (z - az) / ez + ax) s = !s; } return s ? -d : d; };
    // Round hills all covered with tea, their faces turned to whoever comes down the trail; on some of them a house. rows: rings of tea
    const HILLS = [{ x: zx('serender', 0.42), z: -29, rx: 21, rz: 18, h: 8.5, rows: 12, house: 'konak_a' }, { x: zx('serender', 1.02), z: 27, rx: 21, rz: 17, h: 11, rows: 12, tree: 1 }, { x: zx('teleferik', 0.70), z: -28, rx: 20, rz: 17, h: 8, rows: 11, house: 'konak_d' }, { x: zx('degirmen', 0.60), z: -32, rx: 23, rz: 18, h: 9, rows: 12, house: 'konak_b' }, { x: zx('degirmen', 0.35), z: 28, rx: 20, rz: 17, h: 9.5, rows: 12, tree: 1 },
      { x: zx('mahalle', 0.86), z: -33, rx: 22, rz: 17, h: 9, rows: 11, tree: 1 }, { x: T.finishX + 92, z: -21, rx: 25, rz: 17, h: 11, rows: 12, house: 'konak_a' }, { x: T.finishX + 108, z: 24, rx: 26, rz: 21, h: 12, rows: 13, house: 'konak_b' }].filter((k) => k.x === k.x);
    // the gorge of the waterfall: two slots below the rope bridges with a rock between them, open on the left into a bowl that goes on beside the trail to the wall with the fall
    const g1 = G1 && { a: G1.x0 + 0.25, b1: G1.x1 - 0.05, a2: G1b.x0 + 0.15, b: G1b.x1 - 0.05, y: Math.min(G1.y, G1b.y), deck: G1.top, end: G1b.x1 + 27 };
    if (g1) { const { a, b1, a2, b, end } = g1; g1.floor = [[a, 60], [a, -5.2], [a - 2.5, -12], [a - 1, -21], [a + 8, -29], [b + 4, -31], [end - 7, -29], [end - 2.5, -23], [end - 0.6, -17], [end - 0.6, -5.75], [end - 9, -5.7], [b + 5, -5.75], [b + 0.2, -6.0], [b, 9], [b + 4, 24], [b + 8, 60]]; g1.isle = [[b1 - 0.1, -5.2], [b1 + 0.5, -8.4], [a2 - 0.5, -8.8], [a2 + 0.1, -5.4], [a2 + 0.1, 3.2], [a2 - 0.6, 5.8], [b1 + 0.6, 5.4], [b1 - 0.1, 2.8]]; g1.pool = g1.y + 0.9; g1.ledge = g1.y + 6.2; g1.top = g1.ledge + 17.6; }
    const g2 = G2 && { a: G2.x0 + 0.25, b: G2.x1 - 0.05, y: G2.y }; if (g2) { const { a, b } = g2; g2.floor = [[a, 60], [a, -7], [a + 1, -15], [a + 2, -26], [a + 5, -40], [a + 9, -41], [a + 8, -26], [a + 8, -17], [b + 0.6, -10], [b, -6], [b, 9], [b + 6, 60]]; }
    const steps = (d) => 0.10 * d + 2.3 * smoothstep(8.4, 9.2, d) + 2.4 * smoothstep(15.6, 16.6, d) + 2.2 * smoothstep(25, 26, d), chan = (f, d) => (f.x0 + f.x1) / 2 + (f.name === 'dere' ? 0.42 : -0.35) * Math.max(0, d);
    const PADS = [], land0 = (x, z) => {
      const left = z < -1, d = left ? -4.6 - z : z - 2.1, top = lerp(over(x), at(soft, x), smoothstep(0.5, 11, d)), bump = at(P.bump, x) * smoothstep(1, 7, d), yd = at(P.yard, x), wave = at(P.wave, x); let y;
      if (left) y = top + at(P.cut, x) * smoothstep(-0.25, 0.55, d) + at(P.s0, x) * Math.min(d, yd) + at(P.s1, x) * Math.max(0, d - yd) + wave * smoothstep(yd + 1.5, yd + 22, d) * W(x) + bump * (0.8 * noise2(x / 14, d / 12, 5) + smoothstep(12, 40, d) * 4 * noise2(x / 46, d / 40, 6)) + 0.12 * Math.max(0, d - 26);
      else { const far = at(P.far, x), s = at(sy, x), sh = at(P.sh, x), n = far - 3.4, t = clamp01((d - sh) / (n - sh)); y = lerp(top + at(P.lip, x) * smoothstep(0.2, 0.75, d) - 0.02 * Math.min(d, sh), s, t ** 1.12) + 0.6 * wave * W(x + 31) * smoothstep(sh + 1, sh + 12, d) * smoothstep(n, n - 9, d) + bump * 0.7 * noise2(x / 14 + 9, d / 12, 7) * smoothstep(n, n - 6, d); const e = d - far - 3.4; if (e > 0) y = s + 0.46 * e + 0.0032 * e * e + smoothstep(0, 12, e) * (3.2 * noise2(x / 30, e / 24, 8) + 9 * smoothstep(10, 60, e) * noise2(x / 70, 3.3, 9)); }
      for (const k of HILLS) { const q = ((x - k.x) / k.rx) ** 2 + ((z - k.z) / k.rz) ** 2; if (q < 1) y += k.h * (1 - q) ** 2 * (1 + 0.5 * q); } return y;
    };
    const land = (x, z) => {
      const left = z < -1, d = left ? -4.6 - z : z - 2.1; let y = land0(x, z); for (const p of PADS) { const q = Math.hypot(x - p.x, z - p.z); if (q < p.r + 5) y = lerp(p.y, y, smoothstep(p.r, p.r + 5, q)); }
      if (g1 && x > g1.a - 16 && x < g1.end + 48 && z < 58) {
        const e = g1.end; if (left && x > e - 2) { const h = g1.top - at(soft, e + 4), wall = Math.min((x - e - 2.2) * 6 - 14, (d - 0.65) * 6.5, h + 0.16 * Math.max(0, d - 6) + 1.2 * noise2(x / 6, z / 6, 12)) - (h + 6) * smoothstep(e + 9, e + 35, x); y = Math.max(y, at(soft, x) + wall); }
        const q = inside(g1.floor, x, z); if (q < 6) { const bed = left ? lerp(g1.y, g1.pool - 0.9, smoothstep(2, 12, d)) + Math.max(0, d - 17) * 0.5 : lerp(g1.y, Math.min(g1.y, at(sy, x)), smoothstep(4, at(P.far, x), d)); y = Math.min(y, bed + 0.5 * noise2(x / 3, z / 3, 13) + Math.max(0, q) * (x < g1.a ? 2.2 : 7)); if (left && x > e - 4) y = Math.max(y, Math.min(g1.ledge - 0.5, g1.pool + (x - e + 1.9) * 9)); }
        const o = inside(g1.isle, x, z); if (o < 1.2) y = Math.max(y, lerp(at(soft, (g1.b1 + g1.a2) / 2) + 0.05 - 0.09 * Math.max(0, d), g1.y, smoothstep(-0.1, 1.2, o)));
      }
      if (g2 && x > g2.a - 14 && x < g2.b + 14 && z < 40) { const q = inside(g2.floor, x, z); if (q < 6) { const bed = left ? g2.y + steps(d) : lerp(g2.y, Math.min(g2.y, at(sy, x)), smoothstep(1, at(P.far, x), d)); y = Math.min(y, bed + 0.35 * noise2(x / 2.6, z / 2.6, 14) + Math.max(0, q) * 3.0); } }
      for (const f of FORDS) { const c = chan(f, left ? d : 0), h = (f.x1 - f.x0) / 2 * (left ? lerp(1, 0.55, smoothstep(0, 12, d)) : 1), q = Math.abs(x - c) - h, end = f.name === 'dere' ? smoothstep(12, 8.5, d) : 1; if (q < 5 && (!left || end > 0.01)) { const bed = left ? f.y - 0.06 + 0.16 * d + 0.010 * d * d : lerp(f.y - 0.05, Math.min(f.y, at(sy, x)), clamp01(d / (at(P.far, x) - 2))); y = Math.min(y, lerp(1e3, bed + Math.max(0, q) * 0.9 + 0.12 * noise2(x / 1.7, z / 1.7, 15) * smoothstep(0, 1, d), left && end < 1 ? (end > 0.5 ? 1 : 0) : 1)); } }
      return y;
    };

    // ---- houses: each on a level place of its own ----------------------------------------------------------------------------------------
    // [model, x and z of the middle of its front, turn, more]: left of the trail turned to the right (rot < 0), on its right side to the left (rot > π), always towards whoever arrives
    const HOUSES = []; const house = (n, x, z, rot, o = {}) => { const m = K.get(n); if (!m || !(x === x)) return; const s = o.scale || 1, c = Math.cos(rot), q = Math.sin(rot), wide = (m.wall || 0) * s, dep = m.d * s; HOUSES.push({ n, x: x - c * wide / 2, z: z + q * wide / 2, rot, m, s, cx: x - q * dep * 0.45, cz: z - c * dep * 0.45, fx: x, fz: z, o }); }, R0 = Math.PI;
    house('hut_yayla_a', zx('yayla', 0.36), -12, -0.8); house('hut_yayla_b', zx('yayla', 0.62), -15.5, -0.65); house('hut_yayla_a', zx('yayla', 0.93), -11.5, -1.0); house('hut_yayla_b', zx('yayla', 0.80), 12.5, R0 + 0.8);
    house('serender', zx('serender', 0.68), -10.5, -0.75); house('konak_c', zx('serender', 0.30), -15.5, -0.7); house('konak_b', zx('serender', 0.72), 14.5, R0 + 0.75);
    house('tea_station', zx('teleferik', 0.93), 9.5, R0 + 0.8, { dy: 0.2 }); house('mill', zx('degirmen', 0.36), -9.8, -0.55);
    house('konak_a', zx('mahalle', 0.12), -13.5, -0.8); house('konak_c', zx('mahalle', 0.26), 14.5, R0 + 0.8); house('konak_d', zx('mahalle', 0.40), -14.5, -0.75); house('konak_a', zx('mahalle', 0.56), 14, R0 + 0.8); house('konak_b', zx('mahalle', 0.70), -13, -0.8); house('serender', zx('mahalle', 0.86), 10, R0 + 0.6); house('konak_c', zx('mahalle', 0.98), -15.5, -0.7);
    house('tea_house', zx('meydan', 0.30), -11.5, -0.7); house('konak_d', zx('meydan', 0.22), 17, R0 + 0.75); house('tea_station', zx('meydan', 0.72), -12, -0.75); house('konak_b', zx('meydan', 0.78), 17.5, R0 + 0.8); house('konak_a', zx('meydan', 1.20), -14.5, -0.8); house('konak_c', zx('meydan', 1.42), 16, R0 + 0.85); house('konak_d', zx('meydan', 1.62), -14.5, -0.8); house('konak_b', zx('meydan', 1.85), 14.5, R0 + 0.9);
    for (const k of HILLS) if (k.house) house(k.house, k.x - 2, k.z + (k.z < 0 ? 3.2 : -3.2), k.z < 0 ? -0.95 : R0 + 0.95);
    for (const h of HOUSES) { h.y = land0(h.fx, h.fz) + (h.o.dy || 0); PADS.push({ x: h.cx, z: h.cz, r: Math.max(h.m.wall || h.m.w, h.m.d) * 0.55 * h.s, y: h.y - 0.12 }); }

    // hill.js adds `up` and `down` to its own idea of the height: the same numbers as there, taken off again
    const st = 1.5, nx = Math.ceil((T.finishX + 240 - X0) / st), hi = new Float32Array(nx + 1), lo = new Float32Array(nx + 1), mid = new Float32Array(nx + 1), raw = new Float32Array(nx + 1), tab = (A, x) => { const f = clamp((x - X0) / st, 0, nx - 0.001), i = f | 0; return A[i] + (A[i + 1] - A[i]) * (f - i); };
    for (let i = 0; i <= nx; i++) { const x = X0 + i * st; raw[i] = S(x); let h = -1e9, l = 1e9; for (let q = -st; q <= st + 0.01; q += st / 5) { const y = S(x + q); h = Math.max(h, y); l = Math.min(l, y); } hi[i] = h; lo[i] = l; } for (let i = 0, R = Math.round(16 / st); i <= nx; i++) { let s = 0, q = 0; for (let j = -R; j <= R; j++) { const o = i + j, k = 1 - Math.abs(j) / (R + 1); s += k * (o < 0 ? raw[0] : o > nx ? raw[nx] - (o - nx) * st * 0.13 : raw[o]); q += k; } mid[i] = s / q; }
    const base = (x, d, left) => lerp(tab(left ? hi : lo, x), tab(mid, x), smoothstep(0.5, 13, d));
    // the ground as it is drawn, flat between the corners of the net: what stands on it neither floats nor sinks
    const NET = [UP, DOWN].map((D) => new Float32Array((nx + 2) * D.length).fill(1e9)), G = (x, z) => {
      const left = z < -1, D = left ? UP : DOWN, d = Math.max(0, left ? -4.6 - z : z - 2.1), f = clamp((x - X0) / st, 0, nx - 0.001), i = f | 0, u = f - i; let j = 0; while (j < D.length - 2 && D[j + 1] < d) j++; const v = clamp01((d - D[j]) / (D[j + 1] - D[j])), A = NET[left ? 0 : 1], h = (p, q) => { const k = (i + p) * D.length + j + q; return A[k] < 1e8 ? A[k] : (A[k] = land(X0 + (i + p) * st, left ? -4.6 - D[j + q] - 1e-4 : 2.1 + D[j + q] + 1e-4)); };
      const a = h(1, 0), b = h(0, 1); if (u + v <= 1) { const o = h(0, 0); return o + u * (a - o) + v * (b - o); } const c = h(1, 1); return c + (1 - u) * (b - c) + (1 - v) * (a - c);
    };

    // ---- where the tea grows ------------------------------------------------------------------------------------------------------------
    // off: metres between the edge of the trail and the first row; from: rows left out beside the trail
    const cay = zone('cay'), tel = zone('teleferik'), yar = zone('yaris'), ser = zone('serender'), deg = zone('degirmen'), mah = zone('mahalle'), FIELD = [];
    if (cay) FIELD.push({ x0: cay.x0 + 2, x1: cay.x1 + 5, side: -1, from: 0, rows: 20, off: 0 }, { x0: cay.x0 + 1, x1: cay.x1 + 8, side: 1, from: 0, rows: 17, off: 0 });
    if (tel) FIELD.push({ x0: g1 ? g1.end + 27 : tel.x0, x1: tel.x1 - 1, side: -1, from: 0, rows: 20, off: 0 }, { x0: tel.x0 - 10, x1: tel.x1 - 12, side: 1, from: 0, rows: 14, off: 0 });
    if (yar) FIELD.push({ x0: yar.x0 + 1, x1: yar.x1 + 1, side: -1, from: 0, rows: 20, off: 0.55 }, { x0: yar.x0 + 4, x1: yar.x1 - 2, side: 1, from: 0, rows: 15, off: 0.55 });
    if (ser) FIELD.push({ x0: ser.x0 + 10, x1: ser.x1 - 8, side: -1, from: 10, rows: 12, off: 0 }); if (deg) FIELD.push({ x0: deg.x0 + 4, x1: deg.x1 + 10, side: -1, from: 9, rows: 13, off: 0 }); if (mah) FIELD.push({ x0: mah.x0 + 2, x1: mah.x1 + 30, side: -1, from: 13, rows: 10, off: 0 });
    const inHill = (x, z, m = 1) => HILLS.some((k) => ((x - k.x) / k.rx) ** 2 + ((z - k.z) / k.rz) ** 2 < m), inField = (x, z) => { const d = z < 0 ? -z - 4.6 : z - 2.1; let v = 0; for (const f of FIELD) if ((f.side < 0) === (z < 0)) { const a = f.off + f.from * 1.62, b = f.off + (f.from + f.rows) * 1.62; v = Math.max(v, smoothstep(f.x0 - 2, f.x0 + 2, x) * smoothstep(f.x1 + 2, f.x1 - 2, x) * smoothstep(a + 0.3, a + 1.3, d) * smoothstep(b + 1.5, b - 0.5, d)); } if (inHill(x, z, 0.96)) v = 1; return v; };

    const g = hill(w, {
      a: 'forestfloor', b: 'meadow', bank: 'earthwall', tintA: '#ffffff', tintB: '#fbfcee', rimA: [1.02, 1.12, 1.02], rimB: [1.10, 1.0, 1.16], beyond: 240,
      up: (x, d) => land(x, -4.6 - d) - base(x, d, true), down: (x, d) => base(x, d, false) - land(x, 2.1 + d),
      mix: (x, z) => { const d = z < 0 ? -z - 4.6 : z - 2.1, t = inField(x, z), m = at(P.grass, x); return clamp01((m + (z > 0 ? 0.2 : 0)) * 1.15 * smoothstep(70, 34, d) + 0.36 * noise2(x / 11, z / 9, 21) + 0.35 * smoothstep(1.8, 0, d) + 0.35 * smoothstep(26, 40, z)) * (1 - 0.92 * t); },
    });
    // The lane itself: two ruts through the grass of the pasture, needles and moss in the wood, tufts in the village
    { const U = w.tiles.mats.get('hill').uniforms, uni = { ta: U.ta, tb: U.tb, uS: U.uS, uRA: U.uRA, uRB: U.uRB }, sis = zone('sis'), yay = zone('yayla'); for (const p of w.street?.parts.values() || []) { if (p.tint !== GROWN || p.tile !== 'trail' || !p.mesh) continue; const g = p.mesh.geometry, Q = g.attributes.position, A = new Uint8Array(Q.count * 4), m = p.mesh.material;
      for (let i = 0; i < Q.count; i++) { const x = Q.getX(i), z = Q.getZ(i), n = noise2(x / 5.5, z / 1.6, 81), b = noise2(x / 17, z / 5, 82), e = smoothstep(1.7, 0.2, Math.min(z + 3.6, 1.2 - z)); let k; if (sis && x > sis.x0 && x < sis.x1) k = 0.36 + 0.34 * n + 0.24 * b + 0.22 * e; else if (yay && x < yay.x1) { const rut = Math.min(Math.abs(z + 2.64), Math.abs(z - 0.24)); k = lerp(0.12, 0.62, smoothstep(0.2, 0.9, rut)) + 0.30 * n + 0.16 * b + 0.22 * e - 0.4 * smoothstep(yay.x1 - 16, yay.x1 - 3, x); } else k = 0.24 + 0.34 * n + 0.18 * b + 0.32 * e; A[4 * i] = Math.round(255 * clamp01(at(P.grass, x) * 1.1 + 0.3 * noise2(x / 9, z / 4, 83))); A[4 * i + 1] = Math.round(255 * clamp01(k)); }
      g.setAttribute('aRim', new THREE.InterleavedBufferAttribute(new THREE.InterleavedBuffer(A, 4), 2, 0, true)); if (!m.defines.RIM) { m.defines.RIM = 1; Object.assign(m.uniforms, uni); m.needsUpdate = true; } } }

    // ---- what keeps its surroundings free -------------------------------------------------------------------------------------------------
    const free = [], keep = (x0, x1, z0, z1) => free.push([x0, x1, z0, z1]), ok = (x, z, m = 0) => !free.some(([a, b, c, d]) => x > a - m && x < b + m && z > c - m && z < d + m), smoke = [];
    for (const s of T.sides || []) keep(s.x0 - 1.5, s.x1 + 1.5, s.z0 - 1.2, s.z1 + 0.5); for (const c of T.checkpoints) keep(c.x - 0.6, c.x + 7, -7.0, -4.6); if (g1) { keep(g1.a - 3, g1.b + 2, -60, 60); keep(g1.b, g1.end + 3, -36, -4.6); keep(g1.end, g1.end + 9, -22, -4.6); } if (g2) keep(g2.a - 1.2, g2.b + 1.2, -60, 60); for (const f of FORDS) keep(f.x0 - 1, f.x1 + 1, -9, 20);
    for (const h of HOUSES) { const R = Math.max(h.m.w, h.m.d) * 0.5 * h.s + 0.8, e = w.put(h.n, { x: h.x, z: h.z, y: h.y, rot: h.rot, scale: h.s, order: 5 }); keep(h.cx - R, h.cx + R, h.cz - R, h.cz + R); h.e = e; const c = Math.cos(h.rot) * h.s, q = Math.sin(h.rot) * h.s; for (const [px, back, py] of h.m.smoke || []) smoke.push([h.x + c * px - q * back, h.y + py * h.s, h.z - q * px - c * back]); }
    // everything that belongs together sits in one object, so that the parts below can be read one by one
    const C = { w, T, K, land, G, at, P, Z, zone, zx, feat, first, has, pick, r, keep, ok, FIELD, HILLS, HOUSES, inField, inHill, g1, g2, FORDS, X0, X1, W, S, over, soft, sy, steps, chan, smoke, sun };
    this.rock(C); this.water(C); this.tea(C); this.lift(C); this.green(C); this.folk(C); this.air(C);

    g.shade({ trees: /^(fir|alder|chestnut|hazel)/, plants: /^(fern|grass|flowers|moss|butterbur|rhodo|corn|kale|tea_row)/ });
    // hills have a bright and a dark side, between the rows of tea it is dark
    const n3 = (x, z) => { const a = (G(x + 1.5, z) - G(x - 1.5, z)) / 3, b = (G(x, z + 1.5) - G(x, z - 1.5)) / 3, l = Math.hypot(a, 1, b); return (-a * sun.x + sun.y - b * sun.z) / l; };
    for (const m of g.group.children) { const c = m.geometry.attributes.vl, p = m.geometry.attributes.position; if (m.name === 'hill_earthwall') continue; for (let i = 0; i < p.count; i++) { const x = p.getX(i), z = p.getZ(i), t = inField(x, z), k = c.getW(i), l = Math.abs(z + 1.25) > 5 ? n3(x, z) : 0.7; if (t > 0) { c.setX(i, c.getX(i) * lerp(1, 0.30, t * (1 - k))); c.setZ(i, c.getZ(i) * lerp(1, 0.55, t * (1 - k))); } c.setZ(i, c.getZ(i) * lerp(lerp(0.58, 1.16, smoothstep(0.05, 0.95, l)), 1, k)); c.setX(i, c.getX(i) * lerp(smoothstep(-0.05, 0.30, l), 1, k)); } c.needsUpdate = true; }
    for (const [m, L] of w.placer.lists) if (m.h > 0.9) for (const e of L) if (e.z > 3) e.front = true;                      // would stand between the rider and the camera that looks from the side
  },

  // ---- rock: only where it is steep. The bank under the bridges, the rock between them, the wall with the fall and round its corner along the trail
  rock({ w, G, S, g1, g2 }) {
    const rock = new Heap(w, solid(w, 'rockface', 'meadow', 3, 4), { name: 'rock', part: 45, reach: 190 }), lane = (z) => z > -4.8 && z < 2.3;
    if (g1) {
      const { a2, b, b1, y, end, pool, ledge, top } = g1, m = (b1 + a2) / 2, low = (k) => (x, yy) => smoothstep(y + k, y, yy) * 0.7, foot = (x, z) => G(x, z) - 0.7;
      cliff(rock, [[b + 3, -7.6], [b + 0.5, -6.2], [b - 0.1, -4.9], [b - 0.12, 0], [b - 0.1, 3.2], [b + 1.4, 8], [b + 3.2, 14], [b + 6.5, 25]], { y0: () => y - 0.8, y1: (x, z) => (lane(z) ? S(b + 1) - 0.06 : G(x + 1.7, z) + 0.15), seed: 3, rough: 0.55, back: 0.035, soft: 0.2, bright: 1.45, moss: 0.5, dark: low(4) });
      cliff(rock, [[a2 + 0.05, -5.3], [a2 - 0.5, -8.7], [b1 + 0.5, -8.4], [b1 - 0.1, -5.2], [b1 - 0.13, -1], [b1 - 0.1, 2.8], [b1 + 0.5, 5.5], [a2 - 0.6, 5.9], [a2 + 0.1, 3.2]], { y0: () => y - 0.8, y1: (x, z) => (lane(z) ? S(m) - 0.07 : S(m) - 0.2 - 0.08 * Math.max(0, z < 0 ? -4.6 - z : z - 2.1)), seed: 14, rough: 0.6, back: -0.02, du: 0.75, dv: 0.75, soft: 0.2, bright: 1.45, moss: 0.52, dark: low(4) });
      cliff(rock, [[end - 2.6, -24], [end - 2.0, -19], [end - 2.2, -13], [end - 1.9, -8], [end - 1.2, -5.6]], { y0: () => pool - 1.4, y1: () => ledge + 0.05, seed: 7, rough: 0.8, back: 0.05, du: 0.75, dv: 0.7, bright: 1.35, moss: 0.40, dark: (x, yy, z) => 0.55 * smoothstep(6, 3.5, Math.abs(z + 13.2)) });
      cliff(rock, [[end - 10, -31], [end - 4, -26], [end + 0.5, -22.6], [end + 4, -20.6]], { y0: foot, y1: (x, z) => Math.max(G(x + 2, z - 2.2) + 0.2, Math.min(top - 1, ledge + 9 + (x - end + 10) * 0.9)), seed: 5, rough: 1.0, back: 0.08, bright: 1.35, moss: 0.52 });
      cliff(rock, [[end + 3.6, -8.6], [end + 2.0, -6.6], [end + 2.6, -5.5], [end + 6, -5.25], [end + 11, -5.3], [end + 18, -5.6], [end + 26, -6.8], [end + 35, -9.4]], { y0: (x) => S(Math.max(x, end + 1)) - 0.5, y1: (x) => G(Math.max(x, end + 5), -10.4) - 0.4, seed: 8, rough: 0.72, back: 0.10, bright: 1.45, moss: 0.56 });
    }
    if (g2) { const { b, y } = g2; cliff(rock, [[b + 2.4, -11.4], [b + 0.6, -8], [b - 0.05, -5], [b - 0.1, 0], [b - 0.1, 3], [b + 1.4, 8], [b + 3.6, 17]], { y0: () => y - 0.8, y1: (x, z) => (lane(z) ? S(b + 1) - 0.06 : G(x + 1.7, z) + 0.12), seed: 21, rough: 0.5, back: 0.05, du: 0.75, dv: 0.7, soft: 0.3, bright: 1.45, moss: 0.5, dark: (x, yy) => 0.7 * smoothstep(y + 2.5, y, yy) }); }
    rock.build();
  },

  // ---- water: the stream in the valley, the gorge with its fall, the brooks that cross the trail
  water(C) {
    const { w, at, P, G, g1, g2, FORDS, X0, X1, sy, steps, chan, keep } = C, water = this.flow = new Water(w, {}), zs = (x) => 2.1 + at(P.far, x) + 1.5 * Math.sin(x / 15) + 0.8 * Math.sin(x / 6.3 + 1), run = (L, o) => water.run(L.map((p) => (Array.isArray(p) ? { x: p[0], y: p[1], z: p[2], w: p[3], v: p[4], foam: p[5] } : p)), o); C.falls = [];
    { const L = []; for (let x = X0 + 20; x < X1; x += 2.6) { const fall = (at(sy, x - 2) - at(sy, x + 2)) / 4, q = 0.5 + 0.5 * noise2(x / 9, 4, 31); L.push({ x, y: at(sy, x) + 0.32, z: zs(x), w: 5.0 + 1.4 * noise2(x / 13, 7, 32), v: 1.6 + 7 * fall, foam: clamp(0.10 + 1.5 * fall + 0.45 * q, 0.1, 0.85) }); } for (let i = 0; i < L.length - 1; i += 30) run(L.slice(i, i + 31), { nj: 4 }); }
    // a fall made of rock (the model) with moving water on it; around: how much wider the water is than the slot in the rock
    const fall = (x, y, z, rot, s, { close = 0.9, around = 1.5 } = {}) => {
      const M = w.kits.get('waterfall'); if (!M) return null; w.put('waterfall', { x, y, z, rot, scale: s, order: 5 }); const c = Math.cos(rot) * s, q = Math.sin(rot) * s, n = [Math.sin(rot), Math.cos(rot)], to = ([px, back, h], k = 1, out = 0) => [x + c * px * k - q * back + n[0] * out, y + h * s, z - q * px * k - c * back + n[1] * out], [tl, tr, br, bl] = M.fall || [[-1.28, 1.735, 13.75], [1.22, 1.735, 13.75], [1.4, 0.385, 0.25], [-1.42, 0.385, 0.25]];
      water.sheet(to(tl, around, 0.10), to(tr, around, 0.10), to(br, around * 1.15, 0.30), to(bl, around * 1.15, 0.30), { close, n, ni: 16, nj: 9, bow: 0.22 * s, order: 62 }); water.sheet(to(tl, 0.8, 0.35), to(tr, 0.8, 0.35), to(br, 1.25, 0.95), to(bl, 1.25, 0.95), { close: close - 0.18, n, ni: 14, nj: 7, bow: 0.34 * s, order: 63 }); C.falls.push({ x: x + n[0] * 1.2, y, z: z + n[1] * 1.2, n, s }); return to;
    };
    if (g1) {
      const { a, b1, a2, b, y, end, pool, ledge } = g1, m1 = (a + b1) / 2, m2 = (a2 + b) / 2, far = at(P.far, m2), e = at(sy, m2 + 8) + 0.5;
      const to = fall(end + 0.4, ledge, -13.4, -Math.PI / 2 + 0.20, 1.15); void to;
      run([[end + 0.6, ledge + 0.12, -13.3, 6.5, 1.2, 0.9], [end - 0.6, ledge + 0.08, -13.3, 8, 1.4, 0.7], [end - 2.1, ledge + 0.04, -13.2, 8.4, 2.0, 0.75]], { nj: 5, order: 61 });
      water.drop([end - 2.2, ledge + 0.06, -17.4], [end - 2.2, ledge + 0.06, -9.2], ledge - pool, { out: 1.0, close: 0.86, order: 62, ni: 12, nj: 13, wide: 1.1 }); water.drop([end - 2.4, ledge - 0.1, -15.6], [end - 2.4, ledge - 0.1, -11.4], ledge - pool - 0.1, { out: 1.7, close: 0.64, order: 63, ni: 12, nj: 9, wide: 1.25 });
      run([[end - 2.8, pool, -13.2, 11, 0.8, 0.95], [end - 5, pool, -13.4, 13, 0.8, 0.55], [end - 9, pool - 0.02, -14, 12, 0.9, 0.18], [end - 15, pool - 0.05, -14.4, 10.5, 1.2, 0.16], [b + 3, pool - 0.12, -13.4, 8.8, 1.6, 0.3], [m2 + 3.5, pool - 0.3, -10.6, 8.2, 2.0, 0.5], [m2 + 0.6, y + 0.5, -5.5, 8.6, 1.9, 0.4], [m2, y + 0.42, 0, 9.2, 1.8, 0.32], [m2 + 0.5, y + 0.3, 6, 8.4, 2.2, 0.5], [m2 + 2, lerp(y, e, 0.35), 12, 7.4, 3, 0.7], [m2 + 5, lerp(y, e, 0.75), 18, 6.6, 3.2, 0.75], [m2 + 8, e, far + 1, 6, 3, 0.7]], { nj: 7, order: 60 });
      run([[b + 1.5, pool - 0.2, -14.6, 5, 1.8, 0.35], [a2 + 1, pool - 0.35, -14.6, 6, 1.9, 0.45], [b1 - 1.5, y + 0.6, -12.4, 6.4, 2, 0.5], [m1 + 1, y + 0.5, -7, 7.6, 1.9, 0.38], [m1, y + 0.42, 0, 8.6, 1.8, 0.3], [m1 + 1.5, y + 0.2, 7.4, 7.2, 2.3, 0.55], [m1 + 7, lerp(y, e, 0.25), 11.6, 5, 2.8, 0.7]], { nj: 5, order: 60 });
      // threads down the bank beside the end of the bridge
      water.drop([b + 0.9, y + 11.2, -8.6], [b + 0.2, y + 11.4, -7.3], 10.6, { out: 0.9, close: 0.62, order: 62, wide: 1.6, ni: 14, nj: 6 });
    }
    if (g2) {
      const { a, y } = g2, m = (g2.a + g2.b) / 2, L = [], far = at(P.far, m); for (const [d, x, ww] of [[39, a + 7, 3.4], [33, a + 6, 3.4], [26.6, a + 5.2, 3.2], [25, a + 5, 3.6], [20, a + 4.6, 4.2], [16.8, a + 4.4, 3.8], [15.4, a + 4.3, 4.0], [12, a + 4.4, 5.0], [9.4, a + 4.6, 4.4], [8.2, a + 4.8, 4.6], [5, a + 5.2, 5.6], [1, m - 0.2, 6.6]]) L.push([x, y + steps(d) + 0.36, -4.6 - d, ww, 2.4, 0.55]);
      for (const [z, x, ww, f] of [[-1.5, m, 7, 0.35], [2.5, m + 0.3, 6.8, 0.45], [7, m + 1.4, 6, 0.6], [far - 1, m + 4.5, 5, 0.7]]) L.push([x, lerp(y, Math.min(y, at(sy, x)), clamp01((z - 2.1) / (far - 3))) + 0.36, z, ww, 2.2, f]); run(L, { nj: 5, order: 60 });
    }
    C.splash = []; for (const f of FORDS) {
      const L = [], c = (f.x0 + f.x1) / 2, hw = f.x1 - f.x0, top = f.name === 'dere' ? [8.6, 7, 5, 3.4, 1.6, 0.3] : [30, 24, 18, 13, 9, 6, 3.5, 1.5, 0.3]; for (const d of top) L.push({ x: chan(f, d), y: f.y + 0.16 * d + 0.010 * d * d + 0.12, z: -4.6 - d, w: hw * lerp(1.02, 0.66, smoothstep(0, 12, d)), v: 1.5 + 0.05 * d, foam: clamp(0.32 + 0.03 * d, 0, 0.7) }); for (const z of [-4.2, -2.6, -1, 0.6, 2]) L.push({ x: c + 0.12 * z, y: f.y + 0.045, z, w: hw, v: 1.5, foam: 0.16 });
      const far = at(P.far, c), e = Math.min(f.y, at(sy, c + 2)); for (const q of [0.12, 0.3, 0.5, 0.75, 1]) L.push({ x: c + 0.5 + 2 * q, y: lerp(f.y, e, q) + 0.22, z: 2.1 + (far - 2) * q, w: hw * lerp(0.95, 0.7, q), v: 2.4, foam: 0.6 }); water.run(L, { nj: 7, order: 60 });
      for (let i = 0; i < 3; i++) C.splash.push({ x: c + (i - 1) * hw * 0.3, y: f.y + 0.3, z: 3.2 + i, w: 2.4, h: 1.2, a: 0.30, k: i * 0.31, tex: 0.22, way: [0.4, 0.5, 0.6], life: 2.2 });
      // the brook of the long leap comes down a small fall of its own, right in front of whoever flies
      if (f.name === 'dere') { const d = 8.8, x = chan(f, d) + 0.6, z = -4.6 - d; fall(x, f.y + 0.16 * d + 0.010 * d * d + 0.05, z, -Math.PI / 2 + 0.55, 0.62, { close: 0.86, around: 1.7 }); keep(x - 2, x + 8, z - 5, z + 5); }
    }
    // standing water for wheels and shine where the trail goes through a stream (the map of render/wet.js, one picture for the whole trail)
    if (w.wet?.data) flood(w.wet, FORDS);
  },

  // ---- tea: long hedges that follow the slope like waves, with a path through them every now and then
  tea(C) {
    const { w, K, G, at, P, FIELD, HILLS, W, ok, inHill, r, X1, Z } = C, tea = new Heap(w, solid(w, 'tea', null, 2.4), { name: 'tea', part: 40, reach: 238, fine: 44 }), q = rng(2207); C.rows = [];
    const TINT = ['#ffffff', '#f4f8e6', '#e9f1dc', '#fffdea'], row = (pts, o) => { if (pts.length < 4) return; hedge(tea, pts, { ...o, lv: 1 }); const far = pts.filter((_, i) => i % 3 === 0 || i === pts.length - 1); hedge(tea, far, { ...o, k: 4, lv: 2 }); }, flat = (x, z) => G(x, z);
    // beside the trail the bushes grown leaf by leaf (3 m each, sheared along the slope), from the fourth row on long cushions
    const close = (zAt, x0, x1, n) => { for (let x = x0, i = n; x < x1 - 2; i++) { const za = zAt(x), zb = zAt(x + 3), c = 9 / Math.hypot(3, zb - za), z1 = zAt(x + c), ya = G(x, za), yb = G(x + c, z1); if (ok(x + c / 2, (za + z1) / 2, 1.1)) w.put(i % 2 ? 'tea_row_a' : 'tea_row_b', { x: x + c / 2, z: (za + z1) / 2, y: (ya + yb) / 2 - 0.03, rot: Math.atan2(za - z1, c), slope: (yb - ya) / c, tint: TINT[Math.floor(q() * 4)], order: za < 0 ? 6 : 4 }); x += c; } };
    for (const f of FIELD) {
      const paths = []; for (let x = f.x0 + 13 + 8 * q(); x < f.x1 - 6; x += 21 + 12 * q()) paths.push([x, 0.10 * (q() - 0.5)]);
      for (let k = 0; k < f.rows; k++) {
        const n = f.from + k, d = 1.18 + f.off + 1.62 * n, bend = 0.30 * Math.max(0, n - 2), zAt = f.side < 0 ? (x) => -4.6 - d + bend * W(x) : (x) => 1.9 + d - 0.7 * bend * W(x + 31), a = f.x0 + 3 * q() - (n > 5 ? 3 * q() : 0), b = f.x1 - 4 * q(); C.rows.push({ f, n, zAt, a, b });
        if (n < 3 && K.has('tea_row_a')) { let x = a; for (const [p, sl] of [...paths, [b + 0.7, 0]]) { const X = p + sl * d; close(zAt, x, Math.min(b, X - 0.7), n); x = X + 0.8; } continue; }
        const step = n < 7 ? 0.8 : 1.15; let run = [], len = 0, most = 14 + 16 * q(); const done = () => { row(run, { w: 1.34 + 0.10 * q(), h: 0.70 + 0.10 * q(), seed: n * 7 + (f.side > 0 ? 3 : 0), k: n < 7 ? 7 : 6, ground: flat, age: 0.44 + 0.30 * noise2(n * 0.7, f.x0 / 40, 41) }); run = []; len = 0; most = 14 + 16 * q(); };
        for (let x = a; x <= b; x += step) { const z = zAt(x), D = z < 0 ? -4.6 - z : z - 2.1; if (paths.some(([p, sl]) => Math.abs(x - p - sl * D) < 0.8) || !ok(x, z, 0.6) || inHill(x, z, 1.05) || (f.side > 0 && D > at(P.far, x) - 5)) { done(); continue; } run.push([x, G(x, z) - 0.04, z]); len += step; if (len > most) { const e = run[run.length - 1]; done(); run.push(e); } } done();
      }
    }
    // the round hills: ring above ring, all on the side that is seen
    for (const [i, h] of HILLS.entries()) for (let n = 0; n < h.rows; n++) {
      const ax = h.rx - 0.7 - 1.62 * n * h.rx / Math.min(h.rx, h.rz) * 0.86, az = h.rz - 0.7 - 1.45 * n; if (ax < 3 || az < 2.4) break; const from = h.z < 0 ? Math.PI - 2.3 : Math.PI - 1.25, to = h.z < 0 ? Math.PI + 1.25 : Math.PI + 2.3; let run = []; const done = () => { row(run, { w: 1.36, h: 0.74, seed: 90 + i * 17 + n, k: 5, ground: flat, age: 0.50 + 0.28 * noise2(n * 0.6, i * 3.1, 45) }); run = []; };
      for (let f = from + 0.12 * q(); f < to; f += 1.1 / Math.hypot(ax * Math.sin(f), az * Math.cos(f))) { const k = 1 + 0.022 * Math.sin(3 * f + i) + 0.015 * Math.sin(7 * f + 2 * i), x = h.x + ax * k * Math.cos(f), z = h.z + az * k * Math.sin(f), D = z < 0 ? -4.6 - z : z - 2.1; if (!ok(x, z, 0.4) || D < 1.4 || Math.abs(((f * 1.9 + i) % 1.7) - 0.8) < 0.035) { done(); continue; } run.push([x, G(x, z) - 0.04, z]); if (run.length > 20) { const e = run[run.length - 1]; done(); run.push(e); } } done();
    }
    // the other side of the valley, drawn with fewer triangles
    for (let k = 0; k < 15; k++) { let run = []; const done = () => { if (run.length > 3) hedge(tea, run, { w: 2.1, h: 1.05, seed: 160 + k, k: 4, age: 0.5 + 0.35 * noise2(k * 0.6, run[0][0] / 60, 42) }); run = []; }; for (let x = Z[1] ? Z[1].x0 : 0; x < X1 - 6; x += 3) { const z = 2.1 + at(P.far, x) + 6.5 + k * 2.5 + 1.8 * Math.sin(x * 0.04 + k * 0.2) + 0.9 * Math.sin(x * 0.11 + 1); if (noise2(x / 34, k / 7, 43) < -0.10 || !ok(x, z)) { done(); continue; } run.push([x, G(x, z) - 0.1, z]); if (run.length > 13) { const e = run[run.length - 1]; done(); run.push(e); } } done(); }
    tea.build(); this.teaHeap = tea; void r;
  },

  // ---- the cable of the tea: posts along the trail, baskets that glide past the rider. In the race one of them leaves the loading place together with him
  lift(C) {
    const { w, G, S, K, keep, zone } = C, q = zone('teleferik'), y = zone('yaris'), name = 'cable_basket'; if (!q || !K.has(name)) return; const x0 = q.x0 + 1, x1 = (y || q).x1 + 9, zs = [3.9, 5.3], up = 4.9, n = Math.max(2, Math.round((x1 - x0) / 27)), step = (x1 - x0) / n, top = Array.from({ length: n + 1 }, (_, i) => S(x0 + i * step) + up); for (let k = 0; k < 2; k++) for (let i = 1; i < n; i++) top[i] = lerp(top[i], (top[i - 1] + top[i + 1]) / 2, 0.5);
    const yOf = (x) => { const f = clamp((x - x0) / step, 0, n - 0.0001), i = f | 0, t = f - i; return lerp(top[i], top[i + 1], t) - 1.0 * 4 * t * (1 - t); }; for (let i = 0; i <= n; i++) { const x = x0 + i * step; w.put('cable_post', { x, z: 4.6, y: top[i] - 6.215, order: 5 }); keep(x - 1.6, x + 1.6, 3.0, 6.4); } void G;
    ropes(w, zs.map((z) => ({ r: 0.02, p: Array.from({ length: n * 10 + 1 }, (_, i) => { const x = x0 + (x1 - x0) * i / (n * 10); return [x, yOf(x), z]; }) }))); const len = x1 - x0, m = Math.floor(len / 17), A = new Movers(w, name, m * 2 + 1, {}); if (!A.ok) return; let s = 0, race = -1; const R0 = y ? y.x0 + 2 : 1e9, R1 = x1 - 3;
    this.race = () => race; w.addUpdater((dt, W, hero) => {
      s += dt * 5.5; const cx = W.cam.position.x, hx = hero?.x ?? cx + 9; if (hx < R0 - 1 || hx > R1 + 60) race = -1; else if (race < 0) race = 0; else race += dt; if (cx > x1 + 10 || cx < x0 - 150) return A.commit(0); let k = 0; const me = race >= 0 ? Math.min(R1, R0 + 15 + 8 * race + 3.2 * Math.min(race, 1.5)) : R0 + 15;
      for (let j = 0; j < 2; j++) for (let i = 0; i < m; i++) { const f = ((i + 0.5 * j) * 17 + (j ? -s : s)) % len, x = x0 + (f + len) % len; if (x < cx - 2 || x > cx + 150 || (!j && Math.abs(x - me) < 9)) continue; A.set(k++, x, yOf(x), zs[j], j ? Math.PI : 0, 0.06 * Math.sin(W.time * 1.7 + i * 2.1), 0.05 * Math.sin(W.time * 1.3 + i)); }
      if (me > cx - 2 && me < cx + 150) A.set(k++, me, yOf(me), zs[0], 0, race > 0 ? 0.10 * Math.sin(W.time * 2.6) - 0.05 : 0.03 * Math.sin(W.time * 1.3), 0.07 * Math.sin(W.time * 1.9)); A.commit(k);
    });
  },

  // ---- trees, bushes, herbs, stones ----------------------------------------------------------------------------------------------------
  green(C) {
    const { w, T, G, at, P, zone, zx, has, first, pick, r, keep, ok, HILLS, inField, inHill, g1, g2, FORDS, X0, X1, W, sun } = C, LEAFY = has('alder', 'alder', 'chestnut'), FIR = has('fir_a', 'fir_b'), DARK = ['#a9bda0', '#9fb59a', '#b7c49a', '#98ae98'], SPRUCE = ['#e4eee4', '#d2e0d4', '#f0f3e0'], SOFT = ['#ffffff', '#f2f6dc', '#e2ecd8', '#fffbe6'];
    const tree = (n, x, z, o = {}) => { const fir = n.startsWith('fir'), e = w.put(n, { x, z, dy: -0.15, y: G(x, z), rot: (r() - 0.5) * (fir ? 1.25 : 6), tint: pick(fir ? SPRUCE : DARK), order: z < 0 ? 6 : 4, ...o }); if (e && Math.abs(z) > 18) e.plain = true; return e; };
    // on the round hills a big chestnut, or two trees beside the house
    for (const h of HILLS) { if (h.tree) { tree(first('chestnut', 'alder'), h.x - 1, h.z, { scale: 1.05 }); tree(first('fir_b', 'fir_a'), h.x + 5, h.z + (h.z < 0 ? -4 : 4), { scale: 0.7 }); } else { tree(first('fir_a'), h.x + 9, h.z + (h.z < 0 ? 5 : -5), { scale: 0.75 }); tree(first('alder'), h.x - 7, h.z + (h.z < 0 ? -5 : 5), { scale: 0.85 }); } }
    for (const [z0, dz, dx, side] of [[-7.4, 1.0, 6.4, 0], [-12.6, 2.2, 7.0, 0], [-19, 3, 8.2, 0], [-27, 4, 9.6, 0], [-37, 5, 11, 0], [-50, 6, 14, 0], [6.6, 1.2, 7.6, 1], [12.2, 2.2, 8.4, 1], [19, 2.8, 10.5, 1], [28, 4, 12, 1], [44, 4, 13, 2], [56, 6, 16, 2], [72, 8, 20, 2], [92, 10, 26, 2]]) for (let x = X0 + 6; x < T.finishX + 190; x += dx) {
      const X = x + (r() - 0.5) * dx * 0.8, z = z0 + (r() - 0.5) * 2 * dz, d = z < 0 ? -4.6 - z : z - 2.1, far = at(P.far, X), beyond = z > 2.1 + far + 4, want = beyond ? 0.42 + 0.5 * noise2(X / 34, z / 20, 44) : side === 0 ? at(P.wl, X) + 0.5 * smoothstep(33, 44, d) : at(P.wr, X); if (r() > want || !ok(X, z, 1.5) || inField(X, z) > 0.25 || inHill(X, z) || Math.abs(z - (2.1 + far)) < 4.6) continue;
      const n = LEAFY.length && r() < (at(P.wl, X) > 0.9 ? 0.45 : 0.6) ? pick(LEAFY) : pick(FIR); if (n) tree(n, X, z, { scale: (0.80 + 0.42 * r()) * (Math.abs(z) < 9 ? 0.9 : 1.05) }); }
    // here and there a single tree between the rows of tea
    { const q = rng(3301); for (const f of C.FIELD) for (let x = f.x0 + 9 + 9 * q(); x < f.x1 - 5; x += 15 + 13 * q()) { const n = 4 + Math.floor(q() * (f.rows - 5)), row = C.rows.find((R) => R.f === f && R.n === f.from + n); if (!row) continue; const z = row.zAt(x) + 0.8; if (!ok(x, z, 2) || inHill(x, z, 1.15) || (z > 0 && z - 2.1 > at(P.far, x) - 7)) continue; tree(q() < 0.7 ? 'alder' : 'fir_b', x, z, { scale: 0.62 + 0.30 * q() }); } }
    // the rock between the bridges and the gorge: a small crooked spruce, rhododendron, ferns that hang over the edge
    if (g1) {
      const m = (g1.b1 + g1.a2) / 2, sm = G(m, -5.2), E = g1.end; tree('fir_b', m + 0.4, -7.2, { y: sm - 0.4, scale: 0.42 }); for (const [n, x, z, s, dy] of [['rhododendron_a', m - 0.5, -6.1, 0.72, -0.15], ['fern_big', m - 1.5, -5.4, 0.8, 0], ['fern_big', m + 0.8, 3.3, 0.9, -0.1], ['rhododendron_b', m - 0.6, 4.0, 0.9, -0.2], ['fern_big', m - 1.6, 2.9, 0.7, 0], ['moss_boulder_b', m + 0.9, -5.4, 0.9, -0.1]]) w.put(first(n, 'fern_patch'), { x, z, y: sm + dy, scale: s, rot: x * 7, order: 4 });
      const wet = first('wet_rocks', 'moss_stones'), big = first('moss_boulder_a', 'boulder_a'), sm2 = first('moss_boulder_b', 'rock_b'); for (const [x, z, s, n] of [[E - 3.4, -18.6, 1.3, big], [E - 3.2, -8.2, 1.25, big], [E - 4.6, -10.4, 0.9, sm2], [E - 5.4, -16.6, 1.0, sm2], [E - 8, -8.6, 1.4, big], [E - 10, -19.4, 1.5, big], [E - 13, -8.4, 1.0, sm2], [E - 16.5, -19.4, 1.4, big], [E - 20, -8.6, 1.3, big], [g1.b - 1.6, -8.4, 1.1, sm2], [(g1.a2 + g1.b) / 2 - 3.6, -4, 1.3, big], [(g1.a2 + g1.b) / 2 + 4.4, 2, 1.2, big], [(g1.a2 + g1.b) / 2 - 4.4, 7, 1.4, big], [(g1.a + g1.b1) / 2 + 4.6, -3, 1.2, big], [(g1.a + g1.b1) / 2 - 4.4, 3, 1.3, big]]) if (n) w.put(n, { x, z, y: Math.max(G(x, z), g1.y) - 0.1, scale: s, rot: x * 3.1 + z, order: 4 });
      for (const [x, z, s] of [[E - 0.9, -18.9, 1.0], [E - 1.0, -7.6, 1.0], [E - 6.6, -12.4, 0.8]]) if (wet) w.put(wet, { x, z, y: (x > E - 2 ? g1.ledge : g1.pool) - 0.08, scale: s, rot: z, order: 4 });
      for (const [x, z, s, n] of [[E + 6.5, -7.4, 1, 'rhododendron_a'], [E + 13, -7.2, 0.9, 'fern_big'], [E + 9, -21, 1.1, 'rhododendron_a'], [E - 1, -22.6, 1.1, 'fern_big']]) w.put(first(n), { x, z, y: G(x, z) - 0.1, scale: s, rot: z * 2, order: 4 }); for (const [x, z, s, n] of [[E + 13, -15, 0.95, 'fir_a'], [E + 17, -9.8, 0.8, 'alder'], [E + 19, -20, 1.05, 'fir_b'], [E + 9, -26, 1.0, 'chestnut'], [E + 24, -12.5, 0.8, 'fir_a'], [E - 3, -31, 1.0, 'fir_b'], [E - 14, -34, 1.1, 'alder'], [E - 24, -33, 1.0, 'fir_a']]) tree(first(n, 'fir_a'), x, z, { scale: s });
    }
    if (g2) { const q = rng(909), big = first('moss_boulder_a', 'boulder_a'), sm = first('moss_boulder_b', 'rock_b'); for (const d of [4, 7, 8.8, 9.4, 13, 16, 16.4, 21, 25.4]) for (const s of [-1, 1]) { const x = g2.a + 4.6 + s * (2.6 + 0.9 * q()), n = q() < 0.6 ? big : sm; if (n) w.put(n, { x, z: -4.6 - d, y: g2.y + C.steps(d) - 0.1, scale: 0.9 + 0.7 * q(), rot: q() * 6, order: 4 }); } for (const [dx, z] of [[-3.8, 3], [4, 5], [-3, 8], [3.6, -2]]) if (big) w.put(big, { x: (g2.a + g2.b) / 2 + dx, z, y: g2.y - 0.05, scale: 1.1, rot: z, order: 4 }); }
    // small things: f(x, z) = how likely
    const strew = (names, dx, zs, f = () => 1, o = {}) => { if (!names.length) return; for (let x = T.x0 - 6; x < T.finishX + 90; x += dx) for (const [z0, z1] of zs) { const X = x + (r() - 0.5) * dx, z = lerp(z0, z1, r() ** 1.4); if (r() > f(X, z) || !ok(X, z) || inField(X, z) > 0.2) continue; w.put(pick(names), { x: X, z, y: G(X, z), dy: o.dy || -0.03, rot: r() * 6.28, scale: (o.s || 0.8) + (o.v || 0.45) * r(), tint: pick(SOFT), order: 4 }); } };
    const L = [-4.8, -8.5], R = [2.35, 6.2], wood = (x, z) => at(z < 0 ? P.wl : P.wr, x), grass = (x) => at(P.grass, x), GRASS = has('grass_patch_a', 'grass_patch_b');
    strew(GRASS, 1.25, [L, R], (x) => 0.25 + 0.55 * grass(x)); strew(has('fern_big'), 2.9, [L, R, [-5.4, -11], [3.4, 10]], (x, z) => 0.05 + 0.72 * wood(x, z)); strew(has('fern_patch'), 2.6, [L, R], (x, z) => 0.10 + 0.6 * wood(x, z)); strew(has('butterbur'), 6.5, [[-5.2, -8.5], [2.9, 6.2]], (x, z) => 0.04 + 0.42 * wood(x, z)); strew(has('rhododendron_a'), 6.5, [[-6.4, -13], [4.4, 11]], (x, z) => 0.05 + 0.60 * wood(x, z)); strew(has('flowers_yellow', 'flowers_white'), 2.0, [[-4.9, -10], [2.5, 7.5]], (x) => 0.60 * grass(x) ** 3); strew(has('moss_boulder_a', 'moss_boulder_b'), 7, [[-5.6, -11], [3.4, 9]], (x, z) => 0.05 + 0.55 * wood(x, z), { dy: -0.12, s: 0.7 });
    // tufts right on the border of the lane, everywhere a little different
    { const q = rng(1414); for (let x = T.x0 - 6; x < T.finishX + 66; x += 0.6) for (const [z0, z1] of [[1.75, 2.45], [-4.25, -4.95]]) { const X = x + (q() - 0.5) * 0.6, z = lerp(z0, z1, q()), n = GRASS[GRASS.length - 1]; if (n && q() < 0.34 + 0.24 * noise2(x / 7, z0, 91) && ok(X, z)) w.put(n, { x: X, z, dy: -0.03, rot: q() * 6.28, scale: 0.32 + 0.34 * q(), order: 4 }); } for (let x = -20; x < (zone('yayla')?.x1 || 0) - 8; x += 1.1) { const X = x + q() - 0.5, z = -1.2 + (q() - 0.5) * 0.7; if (GRASS.length && noise2(x / 5.5, z / 1.6, 81) > 0.05) w.put(GRASS[GRASS.length - 1], { x: X, z, dy: -0.05, rot: q() * 6.28, scale: 0.20 + 0.16 * q(), order: 4 }); } }
    // stones along the stream in the valley and the brooks
    { const q = rng(717), ST = has('moss_boulder_a', 'moss_boulder_b', 'wet_rocks'); if (ST.length) { for (let x = X0 + 60; x < X1 - 20; x += 6) { const z = 2.1 + at(P.far, x) + (q() < 0.5 ? -1 : 1) * (1.8 + 2.2 * q()); w.put(ST[Math.floor(q() * ST.length)], { x, z, y: G(x, z) + 0.1, rot: q() * 6.28, scale: 0.9 + 0.8 * q() }); } for (const f of FORDS) for (let d = 0.9; d < (f.name === 'dere' ? 9 : 20); d += 1.5) for (const s of [-1, 1]) { const x = C.chan(f, d) + s * (f.x1 - f.x0) * 0.5 * lerp(1.05, 0.7, smoothstep(0, 12, d)) + (q() - 0.5) * 0.5; w.put(ST[Math.floor(q() * ST.length)], { x, z: -4.6 - d, y: G(x, -4.6 - d), rot: q() * 6.28, scale: 0.5 + 0.6 * q() }); } } }
    void keep; void zx; void W; void sun;
  },

  // ---- gates, people, animals and what they work with ----------------------------------------------------------------------------------------
  folk(C) {
    const { w, T, G, zone, zx, feat, has, first, keep, ok, g1, HOUSES, r } = C, put = (n, x, z, rot = 0, o = {}) => { const m = w.kits.get(n); if (!m || !(x === x)) return null; const e = w.put(n, { x, z, y: G(x, z), rot, order: 5, ...o }), R = Math.max(m.w, m.d) * 0.5; if (!o.open) keep(x - R, x + R, z - R, z + R); return e; };
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: T.finishX, order: 2 }); for (const c of T.checkpoints) w.put('checkpoint_gate', { x: c.x, order: 2 });
    for (const f of T.features) if (f.kind === 'gap' || f.kind === 'table') for (let i = 0; i < 3; i++) for (const z of [-4.75, 2.25]) w.put('tape_post', { x: f.lipX - 7.4 + i * 2.6, z, slope: 0 });
    const people = (x, a = 0.4, b = 6, z = -5.7) => x === x && w.crowd(x + a, x + b, { z, dy: 0 }), cp = (n) => zone(n)?.x0 ?? NaN; people(T.startX, 3, 13); for (const n of ['serender', 'yaris', 'kemer', 'mahalle', 'meydan']) people(cp(n), 0.8, 6.5); for (const n of ['Çay Dalgası', 'Dere Uçuşu', 'Horon']) { const f = feat(n); if (f) { people(f.lipX, -8, -0.4); w.crowd(f.lipX - 8, f.lipX - 1, { z: 3.3, dy: 0, near: true, thin: 1.6 }); } }
    people(T.finishX, 0.3, 23.6); w.crowd(T.finishX + 1, T.finishX + 20, { z: 3.4, dy: 0, near: true, thin: 1.2 }); for (let i = 0; i < 9; i++) w.put('tape_post', { x: T.finishX + 1.5 + i * 2.6, z: -4.75 });
    // fences: at the edge of the pasture, and where the trail runs beside the gorge
    const fence = (x0, x1, zAt) => { if (w.kits.has('fence_split')) for (let x = x0; x < x1 - 1; x += 2.95) { const a = zAt(x), b = zAt(x + 2.95), ya = G(x, a), yb = G(x + 2.95, b); if (!ok(x + 1.5, (a + b) / 2, 0.8) && x > 40 && x < (g1?.a ?? 0)) continue; w.put('fence_split', { x: x + 1.5, z: (a + b) / 2, y: (ya + yb) / 2, rot: Math.atan2(a - b, 2.95), slope: (yb - ya) / 2.95, order: 5 }); } }, yay = zone('yayla');
    if (yay) { fence(-24, yay.x1 - 6, (x) => 5.0 + 0.7 * Math.sin(x / 9)); fence(-20, yay.x0 + 24, (x) => -9.0 + 0.6 * Math.sin(x / 7)); } if (g1) fence(g1.b + 2.6, g1.end - 1.5, () => -5.15);
    // the pasture: cows, sheep, churns, beehives in the trunks of trees
    if (yay) { for (const [f, z, rot, n] of [[0.24, -7.4, 0.2, 'cow'], [0.48, -8.8, -0.5, 'cow'], [0.52, 7.6, 2.6, 'cow'], [0.86, 7.2, 0.4, 'cow'], [0.30, 8.2, 0.3, 'sheep_b'], [0.33, 9.4, -0.4, 'sheep'], [0.36, 7.7, 0.8, 'sheep_b'], [0.70, -7.2, 0.1, 'sheep'], [0.735, -8.3, -0.6, 'sheep_b'], [0.76, -7.0, 0.5, 'sheep_b'], [0.66, 9.2, 2.9, 'sheep']]) put(n, zx('yayla', f), z, rot); put('milk_churns', zx('yayla', 0.42), -7.6, -0.3); put('beehive_logs', zx('yayla', 0.60), -8.6, -0.2); put('woodpile_long', zx('yayla', 0.16), -8.0, -0.25); put('signpost_trail', zx('yayla', 0.10), -5.5); }
    // between the tea: women who pick it, baskets and sacks beside the trail
    { const q = rng(5150), A = has('tea_picker_a', 'tea_picker_b'); let i = 0; for (const f of C.FIELD) if (f.from === 0) for (let x = f.x0 + 9; x < f.x1 - 6; x += 12 + 7 * q()) { const n = 1 + Math.floor(q() * 4), R = C.rows.find((c) => c.f === f && c.n === n); if (!R || !A.length) continue; const z = R.zAt(x) + (f.side < 0 ? -0.8 : 0.8); if (!ok(x, z, 0.6)) continue; put(A[i++ % A.length], x, z, f.side < 0 ? -0.4 - 0.5 * q() : Math.PI + 0.5 + 0.5 * q(), { open: 1 }); if (q() < 0.5) put('tea_basket', x + 1.1, z + (f.side < 0 ? 0.1 : -0.1), 0, { open: 1 }); } }
    put('tea_sacks', zx('cay', 0.985), -6.3, -0.4); put('pickup_tea', zx('serender', 0.10), 4.7, Math.PI + 0.12); put('tea_sacks', zx('teleferik', 0.80), -6.4, -0.5); put('tea_sacks', zx('yaris', 0.03), 4.0, Math.PI + 0.3);
    // farmyard and village: corn, kale, wood for the winter, racks full of drying corn
    for (const [zn, f, z, n, rot] of [['serender', 0.50, -7.8, 'corn_rack', -0.4], ['serender', 0.86, -7.4, 'kale_bed', -0.1], ['serender', 0.93, -8.4, 'kale_bed', 0.05], ['serender', 0.60, 6.6, 'corn_patch', 0.2], ['serender', 0.67, 7.8, 'corn_patch', 1.4], ['serender', 0.55, 8.6, 'corn_patch', 2.3], ['serender', 0.18, -8.0, 'woodpile_long', -0.35], ['serender', 0.80, 6.4, 'cow', 2.7], ['degirmen', 0.22, -7.6, 'woodpile_long', -0.3], ['degirmen', 0.72, -7.4, 'tea_sacks', -0.4],
      ['mahalle', 0.06, 6.2, 'corn_patch', 0.3], ['mahalle', 0.10, 7.6, 'corn_patch', 1.9], ['mahalle', 0.27, -8.2, 'corn_rack', -0.5], ['mahalle', 0.36, 6.4, 'kale_bed', 3.1], ['mahalle', 0.50, -8.0, 'woodpile_long', -0.3], ['mahalle', 0.60, -7.6, 'kale_bed', 0], ['mahalle', 0.74, 6.8, 'corn_patch', 0.9], ['mahalle', 0.80, -7.6, 'beehive_logs', -0.3], ['mahalle', 0.93, 6.2, 'woodpile_long', 2.8], ['mahalle', 0.965, -7.2, 'fish_crates', -0.3]]) put(n, zx(zn, f), z, rot);
    // the square: tea is weighed and drunk, a kemençe plays, everybody dances the horon
    const m = zone('meydan'); if (m) { put('horon_row', T.finishX - 14, -6.3, -0.35); put('kemence_player', T.finishX - 10.4, -5.9, -0.5); put('horon_row', T.finishX + 9, 5.0, Math.PI + 0.4); put('pickup_tea', zx('meydan', 0.58), 5.2, Math.PI - 0.08); put('pickup_tea', T.finishX + 30, -6.2, 0.05); put('tea_sacks', zx('meydan', 0.56), -6.6, -0.5); put('stool_table_tea', zx('meydan', 0.10), -6.4, 0.3); put('stool_table_tea', zx('meydan', 0.16), -7.4, 1.0); put('umbrella_stand', zx('meydan', 0.06), 4.2, Math.PI); put('stool_table_tea', zx('meydan', 0.30), 4.6, 2); for (const f of [0.02, 0.34, 0.66, 1.0, 1.35, 1.7]) { put('lantern_wood', zx('meydan', f), -5.2, 0, { open: 1 }); put('lantern_wood', zx('meydan', f) + 5, 2.8, Math.PI, { open: 1 }); } for (const x of [zx('meydan', 0.14), T.finishX - 22, T.finishX + 12]) if (w.kits.has('garland_cross')) w.put('garland_cross', { x, order: 2 }); }
    void first; void HOUSES; void r;
  },

  // ---- mist, spray, smoke, the sun between the trees -------------------------------------------------------------------------------------------
  air(C) {
    const { w, T, G, S, at, P, zone, g1, g2, soft, sy, X1, W, smoke, falls, splash } = C, M = [], q = rng(515), yay = zone('yayla'), cay = zone('cay'), sis = zone('sis'), H = (x) => at(soft, x) - 0.13 * Math.max(0, x - T.finishX - 60);
    // over the stream and between the hills
    for (let x = (cay ? cay.x0 : 0) - 10; x < X1 + 160; x += 26) { const X = x + q.range(-8, 8), f = at(P.far, X); M.push({ x: X, y: at(sy, X) + q.range(3.5, 8), z: 2.1 + f + q.range(-8, 20), w: q.range(44, 78), h: q.range(8, 14), a: q.range(0.34, 0.58), tex: 0.020 }); if (q() < 0.6) M.push({ x: X + 8, y: at(soft, X) + q.range(12, 24), z: -q.range(28, 50), w: q.range(40, 66), h: q.range(8, 13), a: q.range(0.24, 0.40), tex: 0.020 }); }
    // the pasture lies above a sea of mist
    if (yay) for (let i = 0; i < 9; i++) M.push({ x: yay.x0 + 34 + i * 17, y: S(yay.x0 + 40 + i * 12) - q.range(13, 19), z: q.range(20, 46), w: q.range(60, 90), h: q.range(12, 18), a: q.range(0.6, 0.85), tex: 0.018 });
    if (sis) for (let x = sis.x0 + 16; x < sis.x1 + 24; x += 12) M.push({ x: x + q.range(-3, 3), y: S(x) + q.range(1.4, 2.8), z: (q() < 0.5 ? -1 : 1) * q.range(6, 17), w: q.range(20, 32), h: q.range(3.5, 6), a: q.range(0.20, 0.36), tex: 0.045 });
    if (g1) for (const [x, y, z, ww, h, a] of [[g1.end - 14, 5, -16, 26, 9, 0.34], [g1.b + 14, 3, 20, 34, 11, 0.5], [g1.b + 34, 1, 30, 44, 13, 0.5]]) M.push({ x, y: g1.pool + y, z, w: ww, h, a, tex: 0.04 });
    this.mist = new Puffs(w, M, { near: [16, 58], order: 64 });
    // a bank of mist that always stays as far ahead as the land is drawn: behind it begins the painted world
    { const B = []; for (const [dx, y, z, ww, h, a] of [[176, -2, -34, 74, 20, 0.42], [186, -6, 30, 80, 20, 0.50], [204, 0, -62, 84, 28, 0.72], [210, -5, 6, 78, 19, 0.66], [216, -8, 60, 96, 30, 0.85], [228, -1, -30, 90, 26, 0.88], [234, -5, 26, 92, 25, 0.92], [240, 2, -76, 90, 34, 0.9], [246, -3, 74, 100, 32, 0.92]]) B.push({ x: dx, y, z, w: ww, h, a, tex: 0.016 }); this.bank = new Puffs(w, B, { near: [40, 120], order: 58, name: 'bank', follow: (x) => (H(x + 200) + H(x + 225) + H(x + 250)) / 3 + 3 }); }
    // spray at the foot of the falls, with a rainbow for whoever has the sun behind him
    for (const [i, F] of falls.entries()) { const L = [], k = F.s / 1.15, [nx, nz] = F.n, low = i === 0 && g1 ? g1.pool : F.y; for (let j = 0; j < (i ? 7 : 13); j++) L.push({ x: F.x + nx * q.range(0, 5) * k + q.range(-1, 1), y: lerp(low, F.y, i ? 1 : +(j % 3 === 0)) + q.range(0.2, 2) * k, z: F.z + nz * 2 + q.range(-4.5, 4.5) * k, w: q.range(5.5, 9.5) * k, h: q.range(4, 7.5) * k, a: q.range(0.42, 0.75), k: j / 13 + q() * 0.05, tex: 0.12, way: [nx * q.range(1.5, 5) * k, q.range(1.2, 3.4) * k, q.range(0.2, 2.6) * k], life: q.range(3.4, 6) }); if (i === 0) for (let j = 0; j < 4; j++) L.push({ x: F.x - 6 - j * 6, y: g1.pool + 2.2 + j * 0.8, z: -10 - j * 1.2, w: 15, h: 8, a: 0.26, k: j / 4, tex: 0.05, way: [-5, 2.2, 2], life: 9 }); new Puffs(w, L, { color: '#f2f7f7', bow: 0.95, near: [2.5, 13], order: 65, reach: 130, name: 'spray' }); }
    if (splash.length) new Puffs(w, splash, { color: '#f2f7f7', near: [3, 9], order: 65, reach: 70, name: 'splash' });
    // smoke from the chimneys: somebody is cooking
    { const L = []; for (const [i, [x, y, z]] of smoke.entries()) for (let j = 0; j < 3; j++) L.push({ x, y: y + 0.5, z, w: 2.3, h: 2.6, a: 0.34, k: j / 3 + i * 0.13, tex: 0.20, way: [2.6, 4.6, 0.5], life: 7 }); if (L.length) new Puffs(w, L, { color: '#dfe5e8', near: [3, 10], order: 65, reach: 150, name: 'smoke' }); }
    if (sis) { const L = []; for (let x = sis.x0 + 10; x < sis.x1 + 4; x += 6.5) { const X = x + q.range(-2.5, 2.5), z = q() < 0.62 ? -q.range(2.5, 11) : q.range(-1, 5); L.push({ x: X, y: G(X, z) - 0.5, z, r: q.range(0.35, 1.0), l: q.range(12, 17), a: q.range(0.10, 0.19) }); } this.shafts = new Shafts(w, L, {}); }
    void W; void g2;
  },
};

// Water on the trail where a stream crosses it: written into the map of render/wet.js, so tyres splash and the surface shines
function flood(W, fords) {
  const D = W.data, PAGE = { cols: 2, cw: 1024, ch: 336, pad: 4, zPx: 24, back: -6.4 }, L = W.chunk || 40, Q = 4, WW = 512, HH = 1024, CW = PAGE.cw / Q, CH = PAGE.ch / Q; if (!W.S) return;
  for (const f of fords) for (let x = f.x0 - 0.3; x <= f.x1 + 0.3; x += 0.05) for (let z = -5.2; z <= 2.1; z += 0.12) { const i = clamp((x - W.x0) / 0.1, 0, W.S.length - 1.001), a = i | 0, s = lerp(W.S[a], W.S[a + 1], i - a), k = Math.floor(s / L), u = Math.round((k % PAGE.cols) * CW + (PAGE.pad + (s / L - k) * (PAGE.cw - 2 * PAGE.pad)) / Q - 0.5), v = Math.round(Math.floor(k / PAGE.cols) * CH + (PAGE.pad + (z - PAGE.back) * PAGE.zPx) / Q - 0.5), o = ((HH - 1 - v) * WW + u) * 4, e = smoothstep(-0.3, 0.35, Math.min(x - f.x0, f.x1 - x)); D[o] = Math.max(D[o], 226 * e); D[o + 1] *= 1 - e; D[o + 2] = Math.max(D[o + 2], 255 * e); }
  W.map.needsUpdate = true;
}
