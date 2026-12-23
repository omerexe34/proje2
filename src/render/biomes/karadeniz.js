// Karadeniz: the tea gardens above Rize, just after the rain. The sun breaks through, everything drips and shines, mist hangs between the hills, water runs
// everywhere. Left the hill rises, right it falls to the stream. What stands where follows the zones, marks and jumps of the level, never fixed numbers.
// (Drawing: city.js; ground beside the trail: hill.js; water, mist, tea, rock and ropes: karadeniz_fx.js; light: looks.json)
import { hill } from '../hill.js';
import { Heap, Movers, Puffs, Water, cliff, hedge, ropes, solid } from './karadeniz_fx.js';
import { clamp, clamp01, lerp, noise2, rng, smoothstep } from '../../core/math.js';

// The land beside the trail, zone by zone. cut: how high the bank is, yard: metres of nearly level ground on the left (slope s0), then the hill (s1);
// deep, far: how deep below the trail and how far to the right the stream runs, sh: level ground on the right; grass: 0 floor of the wood … 1 meadow; wood: how closely trees stand (left, right)
const PLAN = {
  yayla: { cut: 0.12, yard: 16, s0: 0.05, s1: 0.27, deep: 25, far: 31, sh: 3, grass: 1, wood: [0.10, 0.06], bump: 0.9 },
  cay: { cut: 0.38, yard: 0, s0: 0.5, s1: 0.50, deep: 15, far: 24, sh: 0, grass: 0.35, wood: [0, 0], bump: 0.35 },
  serender: { cut: 0.16, yard: 17, s0: 0.035, s1: 0.40, deep: 13, far: 24, sh: 2, grass: 0.9, wood: [0.35, 0.25], bump: 0.4 },
  sis: { cut: 0.55, yard: 0, s0: 0.36, s1: 0.40, deep: 14, far: 22, sh: 0, grass: 0, wood: [1, 1], bump: 1 },
  asma: { cut: 0.45, yard: 0, s0: 0.42, s1: 0.48, deep: 19, far: 23, sh: 0.5, grass: 0.2, wood: [0.75, 0.6], bump: 0.8 },
  teleferik: { cut: 0.38, yard: 0, s0: 0.48, s1: 0.48, deep: 11, far: 19, sh: 0, grass: 0.35, wood: [0, 0], bump: 0.35 },
  degirmen: { cut: 0.22, yard: 13, s0: 0.05, s1: 0.46, deep: 8, far: 14, sh: 1, grass: 0.75, wood: [0.45, 0.4], bump: 0.6 },
  kemer: { cut: 0.35, yard: 4, s0: 0.10, s1: 0.42, deep: 9, far: 13.5, sh: 0.6, grass: 0.45, wood: [0.7, 0.55], bump: 0.7 },
  meydan: { cut: 0.03, yard: 22, s0: 0.012, s1: 0.34, deep: 7, far: 19, sh: 9, grass: 0.8, wood: [0.15, 0.2], bump: 0.25 },
};
const KEYS = ['cut', 'yard', 's0', 's1', 'deep', 'far', 'sh', 'grass', 'bump'];

const edge = (tile) => [{ z0: -4.62, z1: -3.6, tile: 'trailedge' }, { z0: -3.6, z1: 1.2, tile, feet: true }, { z0: 1.2, z1: 2.12, tile: 'trailedge' }], front = { tile: 'earthwall', edgeTile: 'trailedge', edge: 0.12, h: 0.02, z: 2.1, deep: 5 };
const TRAIL = { lanes: edge('trail'), front, wall: 'earthwall', riser: 'earthwall' }, STEPS = { lanes: edge('step'), stepTile: 'step', front, wall: 'stonewall', riser: 'stonewall' }, WALL = { ...TRAIL, wall: 'stonewall' };
const PAVED = { lanes: [{ z0: -4.62, z1: 2.12, tile: 'cobble', feet: true }], front, wall: 'stonewall', riser: 'stonewall' }, BED = { lanes: [{ z0: -4.62, z1: 2.12, tile: 'trail', feet: true }], front: { ...front, tile: 'rockface' }, wall: 'rockface', riser: 'rockface' };

export default {
  id: 'karadeniz', kind: 'city', cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'karadeniz', surface: 'dirt', tiles: ['trail', 'trailedge', 'forestfloor', 'meadow', 'rockface', 'earthwall', 'stonewall', 'step', 'cobble', 'tea'],
  kits: ['karadeniz', 'karadeniz_green', 'crowd_uludag', 'uludag', 'street_uludag'], reach: 150, near: 20, skyArea: [-36, 124, -28, 52],
  street: { section: (surf, x, g) => (g.step ? STEPS : surf === 'rock' ? BED : surf === 'cobble' || surf === 'stone' ? PAVED : TRAIL) },
  wind: { x: 1, z: 0.3, strength: 0.7 }, wet: { share: 0.085, damp: 0.46, mud: 7, kerb: false, long: 1.5, glit: [0.35, '#fff4dc'], clouds: 0.5, vivid: 1.25, mudColor: '#43301f', seed: 11 }, grade: { bloom: 0.38 },
  // the last drops of the shower are still falling in the wood (metres along the trail → how much; `prepare` sets them from the zones)
  rain: { at: [[212, 0], [245, 0.45], [300, 0.5], [326, 0]] },
  smash: { sack: { props: ['tea_sacks', 'hay_bale'], name: 'Çay Çuvalı', colors: ['#6f9a3a', '#8fb84e', '#c9b68c'], sound: 'crate' }, stump: { props: ['stump'], name: 'Kütük', colors: ['#6b4f30', '#8f6f48', '#4c6a2a'], sound: 'crate' } },
  prepare(T) { const z = T.zones.find((q) => q.name === 'sis'); if (z) this.rain = { at: [[z.x0 - 14, 0], [z.x0 + 19, 0.45], [z.x1 - 22, 0.5], [z.x1 + 4, 0]] }; },

  build(w) {
    const T = w.track, r = () => w.r(), K = w.kits, has = (...n) => n.filter((k) => K.has(k)), first = (...n) => n.find((k) => K.has(k)), pick = (l) => l[Math.floor(r() * l.length)], Z = T.zones, zone = (n) => Z.find((q) => q.name === n), sun = w.sun; w.placer.max = 260;
    K.cards(K.like('fir_', 'beech', 'snag', 'alder', 'chestnut')); for (const n of K.like('fern', 'grass_patch', 'flowers', 'moss_stones', 'blueberry', 'shrub', 'butterbur')) K.get(n).until = /flowers|shrub|butterbur|fern_big/.test(n) ? 80 : 58;
    const X0 = T.x0 - 40, X1 = T.finishX + 240, streams = T.marks.filter((m) => m.type === 'stream'), mark = (n) => streams.find((m) => m.name === n), G1 = mark('selale'), G2 = mark('kemer'), FORDS = streams.filter((m) => m.top === undefined);

    // ---- the shape of the land, in heights of the world -------------------------------------------------------------------------------
    const S = (x) => T.street(clamp(x, T.x0, T.finishX + 60)) - 0.13 * Math.max(0, x - T.finishX - 60), cuts = streams.filter((m) => m.top !== undefined);
    const over = (x) => { for (const c of cuts) if (x > c.x0 - 0.4 && x < c.x1 + 0.5) return lerp(S(c.x0 - 0.5), S(c.x1 + 0.6), clamp01((x - c.x0) / (c.x1 - c.x0))); return S(x); };        // the trail with its bridges
    const N = Math.ceil(X1 + 60 - X0), at = (A, x) => { const f = clamp(x - X0, 0, N - 0.001), i = f | 0; return A[i] + (A[i + 1] - A[i]) * (f - i); }, soft = new Float32Array(N + 1), P = {}; for (const k of [...KEYS, 'wl', 'wr']) P[k] = new Float32Array(N + 1);
    { const raw = Float32Array.from({ length: N + 1 }, (_, i) => over(X0 + i)), R = 11; for (let i = 0; i <= N; i++) { let s = 0, q = 0; for (let j = -R; j <= R; j++) { const k = R + 1 - Math.abs(j), o = i + j; s += k * (o < 0 ? raw[0] : o > N ? raw[N] - (o - N) * 0.13 : raw[o]); q += k; } soft[i] = s / q; } }
    for (let i = 0; i <= N; i++) { let n = 0; for (let q = -10; q <= 10; q += 2) { const X = X0 + i + q, z = Z.find((v) => X >= v.x0 && X < v.x1) || (X < Z[0].x0 ? Z[0] : Z[Z.length - 1]), p = PLAN[z.name], k = 11 - Math.abs(q); for (const a of KEYS) P[a][i] += p[a] * k; P.wl[i] += p.wood[0] * k; P.wr[i] += p.wood[1] * k; n += k; } for (const a in P) P[a][i] /= n; }
    const sy = new Float32Array(N + 1); for (let i = 0; i <= N; i++) sy[i] = Math.min(soft[i] - P.deep[i], i ? sy[i - 1] - 0.03 : 1e9);                                                                       // the stream never runs uphill
    const inside = (Q, x, z) => { let d = 1e9, s = false; for (let i = 0, j = Q.length - 1; i < Q.length; j = i++) { const [ax, az] = Q[j], [bx, bz] = Q[i], ex = bx - ax, ez = bz - az, t = clamp01(((x - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez)); d = Math.min(d, Math.hypot(ax + ex * t - x, az + ez * t - z)); if ((az > z) !== (bz > z) && x < ex * (z - az) / ez + ax) s = !s; } return s ? -d : d; };
    // the gorge of the waterfall: a slot below the rope bridge that opens on the left into a bowl; at its end the wall with the fall looks at whoever comes down the trail
    const g1 = G1 && { a: G1.x0 + 0.25, b: G1.x1 - 0.05, y: G1.y, end: G1.x1 + 25 }; if (g1) { const { a, b, end } = g1; g1.floor = [[a, 60], [a, -6], [a - 1.5, -13], [a + 1, -21], [a + 10, -26], [end - 14, -26], [end - 4, -22], [end, -15.5], [end, -5.7], [end - 9, -5.5], [b + 4, -5.55], [b, -5.9], [b, 9], [b + 5, 24], [b + 9, 60]]; g1.pool = g1.y + 1.5; }
    const g2 = G2 && { a: G2.x0 + 0.25, b: G2.x1 - 0.05, y: G2.y }; if (g2) { const { a, b } = g2; g2.floor = [[a, 60], [a, -7], [a - 2, -15], [a - 7, -30], [a - 13, -48], [a - 6, -50], [a + 1, -32], [a + 5, -17], [b, -7.5], [b, 9], [b + 6, 60]]; }
    const steps = (d) => 0.13 * d + 2.5 * smoothstep(8.4, 9.3, d) + 2.6 * smoothstep(19, 20.5, d) + 2 * smoothstep(33, 34, d), chan = (f, d) => (f.x0 + f.x1) / 2 - 0.35 * Math.max(0, d) * (d > 0 ? 1 : 0);
    const land = (x, z) => {
      const left = z < -1, d = left ? -4.6 - z : z - 2.1, top = lerp(over(x), at(soft, x), smoothstep(0.5, 11, d)), bump = at(P.bump, x) * smoothstep(1, 7, d); let y;
      if (left) { const yd = at(P.yard, x), s1 = at(P.s1, x); y = top + at(P.cut, x) * smoothstep(-0.25, 0.6, d) + at(P.s0, x) * Math.min(d, yd) + s1 * Math.max(0, d - yd) + bump * (0.8 * noise2(x / 14, d / 12, 5) + smoothstep(12, 40, d) * 4 * noise2(x / 46, d / 40, 6)) + 0.12 * Math.max(0, d - 26); }
      else { const far = at(P.far, x), s = at(sy, x), sh = at(P.sh, x), n = far - 3.4, t = clamp01((d - sh) / (n - sh)); y = lerp(top - 0.03 * Math.min(d, sh), s, t ** 1.12) + bump * 0.7 * noise2(x / 14 + 9, d / 12, 7) * smoothstep(n, n - 6, d); const e = d - far - 3.4; if (e > 0) y = s + 0.44 * e + 0.0032 * e * e + smoothstep(0, 12, e) * (3.2 * noise2(x / 30, e / 24, 8) + 9 * smoothstep(10, 60, e) * noise2(x / 70, 3.3, 9)); }
      if (g1 && x > g1.a - 14 && x < g1.end + 46 && z < 58) {
        if (left && x > g1.end - 1) { const wall = Math.min((x - g1.end) * 7 - 12, (d - 0.55) * 6.5, 17.5 + 0.30 * d + 1.6 * noise2(x / 6, z / 6, 12)) - 27 * smoothstep(g1.end + 7, g1.end + 34, x); y = Math.max(y, at(soft, x) + wall); }
        const q = inside(g1.floor, x, z); if (q < 5) { const bed = left ? lerp(g1.y, g1.pool - 0.7, smoothstep(3, 15, d)) : lerp(g1.y, Math.min(g1.y, at(sy, x)), smoothstep(4, at(P.far, x), d)); y = Math.min(y, bed + 0.5 * noise2(x / 3, z / 3, 13) + Math.max(0, q) * 7); }
      }
      if (g2 && x > g2.a - 24 && x < g2.b + 14 && z < 40) { const q = inside(g2.floor, x, z); if (q < 6) { const bed = left ? g2.y + steps(d) : lerp(g2.y, Math.min(g2.y, at(sy, x)), smoothstep(1, at(P.far, x), d)); y = Math.min(y, bed + 0.35 * noise2(x / 2.6, z / 2.6, 14) + Math.max(0, q) * 3.2); } }
      for (const f of FORDS) { const c = chan(f, left ? d : 0), h = (f.x1 - f.x0) / 2 * (left ? lerp(1, 0.55, smoothstep(0, 12, d)) : 1), q = Math.abs(x - c) - h; if (q < 5) { const bed = left ? f.y - 0.06 + 0.24 * d + 0.012 * d * d : lerp(f.y - 0.05, Math.min(f.y, at(sy, x)), clamp01(d / (at(P.far, x) - 2))); y = Math.min(y, bed + Math.max(0, q) * 0.9 + 0.12 * noise2(x / 1.7, z / 1.7, 15) * smoothstep(0, 1, d)); } }
      return y;
    };
    // hill.js adds `up` and `down` to its own idea of the height: the same numbers as there, taken off again
    const st = 1.5, nx = Math.ceil((T.finishX + 240 - X0) / st), hi = new Float32Array(nx + 1), lo = new Float32Array(nx + 1), mid = new Float32Array(nx + 1), raw = new Float32Array(nx + 1), tab = (A, x) => { const f = clamp((x - X0) / st, 0, nx - 0.001), i = f | 0; return A[i] + (A[i + 1] - A[i]) * (f - i); };
    for (let i = 0; i <= nx; i++) { const x = X0 + i * st; raw[i] = S(x); let h = -1e9, l = 1e9; for (let q = -st; q <= st + 0.01; q += st / 5) { const y = S(x + q); h = Math.max(h, y); l = Math.min(l, y); } hi[i] = h; lo[i] = l; } for (let i = 0, R = Math.round(16 / st); i <= nx; i++) { let s = 0, q = 0; for (let j = -R; j <= R; j++) { const o = i + j, k = 1 - Math.abs(j) / (R + 1); s += k * (o < 0 ? raw[0] : o > nx ? raw[nx] - (o - nx) * st * 0.13 : raw[o]); q += k; } mid[i] = s / q; }
    const base = (x, d, left) => lerp(tab(left ? hi : lo, x), tab(mid, x), smoothstep(0.5, 13, d));

    // ---- where the tea grows ------------------------------------------------------------------------------------------------------------
    const cay = zone('cay'), tel = zone('teleferik'), ser = zone('serender'), deg = zone('degirmen'), FIELD = [], yard = (x) => at(P.yard, x);
    if (cay) FIELD.push({ x0: cay.x0 - 2, x1: cay.x1 + 6, side: -1, from: 0, rows: 17 }, { x0: cay.x0 - 5, x1: cay.x1 + 24, side: 1, from: 0, rows: 11 });
    if (tel) FIELD.push({ x0: g1 ? g1.end + 26 : tel.x0, x1: tel.x1 + 4, side: -1, from: 0, rows: 17 }, { x0: tel.x0 - 14, x1: tel.x1 + 2, side: 1, from: 0, rows: 9 });
    if (ser) FIELD.push({ x0: ser.x0 + 8, x1: ser.x1 - 16, side: -1, from: 11, rows: 12 }); if (deg) FIELD.push({ x0: deg.x0 + 6, x1: deg.x1 + 14, side: -1, from: 9, rows: 12 });
    const inField = (x, z) => { const d = z < 0 ? -z - 4.6 : z - 2.1; let v = 0; for (const f of FIELD) if ((f.side < 0) === (z < 0)) v = Math.max(v, smoothstep(f.x0 - 2, f.x0 + 2, x) * smoothstep(f.x1 + 2, f.x1 - 2, x) * smoothstep(0.4 + f.from * 1.62, 1.4 + f.from * 1.62, d) * smoothstep((f.from + f.rows + 1.5) * 1.62, (f.from + f.rows - 0.5) * 1.62, d)); return v; };

    const g = hill(w, {
      a: 'forestfloor', b: 'meadow', bank: 'earthwall', tintA: '#ffffff', tintB: '#f6fae8', rimA: [1.02, 1.12, 1.0], rimB: [1.04, 0.98, 1.10], beyond: 240,
      up: (x, d) => land(x, -4.6 - d) - base(x, d, true), down: (x, d) => base(x, d, false) - land(x, 2.1 + d),
      mix: (x, z) => { const d = z < 0 ? -z - 4.6 : z - 2.1, t = inField(x, z), m = at(P.grass, x); return clamp01((m + (z > 0 ? 0.25 : 0)) * 1.15 * smoothstep(60, 24, d) + 0.34 * noise2(x / 11, z / 9, 21) + 0.35 * smoothstep(1.8, 0, d) + 0.35 * smoothstep(26, 40, z)) * (1 - 0.9 * t); },
    });

    // ---- rock ---------------------------------------------------------------------------------------------------------------------------
    const rock = new Heap(w, solid(w, 'rockface', 'meadow', 3, 4), { name: 'rock', part: 40, reach: 200 }), H = w.H, fallTop = g1 ? land(g1.end + 2.2, -10.5) : 0;
    if (g1) {
      const { a, b, end, y, pool } = g1, topAt = (dx, dz) => (x, z) => land(x + dx, z + dz) + 0.1, bed = (x, z) => land(x, z) - 0.6;
      // far side of the slot, all below the end of the bridge; it goes on to the right down to the valley
      cliff(rock, [[b + 1.5, -5.4], [b - 0.15, -4.4], [b - 0.10, 0], [b - 0.10, 7], [b + 2.2, 15], [b + 5, 24]], { y0: () => y - 0.8, y1: (x, z) => (z > -4.7 && z < 2.3 ? S(b + 1) - 0.06 : topAt(1.3, 0)(x, z)), seed: 3, rough: 0.42, back: 0.03, du: 0.75, dv: 0.75, soft: 0.25, dark: (x, yy) => smoothstep(y + 5, y, yy) });
      // the wall with the fall, and round the corner along the trail
      const wet = (x, yy, z) => clamp01(1.25 - Math.abs(z + 10.6) / 5.5) * 0.9 + 0.5 * smoothstep(pool + 4, pool, yy);
      cliff(rock, [[end - 5, -23.5], [end - 1.6, -19], [end - 0.1, -15], [end + 0.35, -12.5], [end + 0.35, -8.8], [end - 0.1, -6.6], [end + 0.7, -5.5]], { y0: bed, y1: (x, z) => land(end + 2.6, Math.min(z, -7.5)) + 0.4, seed: 5, rough: 0.85, back: 0.04, moss: 0.46, dark: wet });
      cliff(rock, [[end + 0.5, -5.75], [end + 5, -5.35], [end + 12, -5.4], [end + 20, -6.4], [end + 27, -8.6]], { y0: (x) => H(x, -4.9) - 0.8, y1: (x) => land(x + 0.5, -10.4) - 1.0, seed: 8, rough: 0.62, back: 0.10, moss: 0.5 });
      // back of the bowl, half hidden, and the low wall below the trail
      cliff(rock, [[a - 0.6, -13], [a + 1.6, -21.5], [a + 10, -26.4], [end - 13, -26.4], [end - 4.4, -22.6]], { y0: bed, y1: topAt(0, -2.2), seed: 11, rough: 0.9, back: 0.12, du: 1.2, dv: 1.1 });
    }
    if (g2) { const { a, b, y } = g2; cliff(rock, [[a + 5.2, -18.2], [b - 1, -8.6], [b + 0.05, -5], [b - 0.05, 0], [b, 8], [b + 2.4, 16]], { y0: (x, z) => land(x - 1, z) - 0.8, y1: (x, z) => (z > -4.7 && z < 2.3 ? S(b + 1) - 0.06 : land(x + 1.6, z) + 0.1), seed: 21, rough: 0.40, back: 0.05, du: 0.75, dv: 0.7, soft: 0.3, dark: (x, yy) => smoothstep(y + 3, y, yy) }); cliff(rock, [[a - 5, -13.8], [a + 1.5, -13.6], [a + 4, -13.9]], { y0: () => y + 0.4, y1: () => y + steps(9.6) + 0.3, seed: 24, rough: 0.35, back: 0.1, du: 0.6, dv: 0.5, dark: () => 0.8 }); }
    rock.build();

    // ---- water --------------------------------------------------------------------------------------------------------------------------
    const water = this.water = new Water(w, {}), zs = (x) => 2.1 + at(P.far, x) + 1.5 * Math.sin(x / 15) + 0.8 * Math.sin(x / 6.3 + 1);
    { const L = []; for (let x = X0 + 20; x < X1; x += 2.6) { const fall = (at(sy, x - 2) - at(sy, x + 2)) / 4, q = 0.5 + 0.5 * noise2(x / 9, 4, 31); L.push({ x, y: at(sy, x) + 0.32, z: zs(x), w: 5.0 + 1.4 * noise2(x / 13, 7, 32), v: 1.6 + 7 * fall, foam: clamp(0.10 + 1.5 * fall + 0.45 * q, 0.1, 0.85) }); } for (let i = 0; i < L.length - 1; i += 24) water.run(L.slice(i, i + 25), { nj: 5 }); }
    if (g1) {
      const { b, end, y, pool, a } = g1, m = (a + b) / 2, far = at(P.far, m);
      water.run([[end - 1.2, pool, -11, 9.5, 0.7, 0.75], [end - 4, pool, -11.6, 11, 0.7, 0.45], [end - 9, pool - 0.05, -13.5, 9.5, 0.9, 0.16], [end - 14, pool - 0.15, -15.5, 7.5, 1.2, 0.2], [b + 5, pool - 0.35, -16.2, 6, 1.8, 0.4], [b, pool - 0.8, -14.8, 5.2, 2.2, 0.55], [m + 2.2, y + 0.75, -11, 5.4, 2.0, 0.5], [m, y + 0.5, -6, 6, 1.8, 0.35], [m - 0.6, y + 0.42, -2, 6.4, 1.7, 0.3], [m - 0.4, y + 0.36, 3, 6.2, 2.0, 0.4], [m + 0.6, y - 0.1, 8, 5.6, 2.6, 0.6], [m + 3, lerp(y, at(sy, m), 0.55), 14, 5.4, 3, 0.7], [m + 6, at(sy, m + 6) + 0.5, far - 2, 5.4, 3, 0.7]].map(([x, yy, z, ww, v, foam]) => ({ x, y: yy, z, w: ww, v, foam })), { nj: 7, order: 60 });
      // the fall: a wide sheet, a thinner one in front of it that jumps from a ledge, threads beside it
      const x = end - 0.1, h = fallTop - pool + 0.1; g1.fall = { x, h, z: -10.7 }; water.drop([x, fallTop, -14], [x - 0.15, fallTop - 0.1, -7.4], h, { out: 1.7, close: 0.86, order: 62, ni: 18, nj: 11 }); water.drop([x - 0.5, fallTop - 0.5, -12.6], [x - 0.6, fallTop - 0.6, -8.6], h - 0.5, { out: 2.5, v0: 2.6, close: 0.70, order: 63, ni: 18, nj: 9, wide: 1.25 });
      water.drop([x - 0.3, fallTop - 5, -16.6], [x - 0.3, fallTop - 5, -15.6], h - 5, { out: 0.8, close: 0.55, order: 62, wide: 1.5 }); water.drop([x - 0.2, fallTop - 3.4, -6.6], [x, fallTop - 3.4, -6.0], h - 3.4, { out: 0.7, close: 0.5, order: 62, wide: 1.6 });
    }
    if (g2) {
      const { a, b, y } = g2, m = (a + b) / 2, L = [], far = at(P.far, m); for (const [d, x, ww] of [[40, a - 9, 3.4], [34.5, a - 7.5, 3.4], [33, a - 7, 3.2], [27, a - 4.6, 3.6], [21, a - 1.6, 3.8], [19, a - 0.8, 3.4], [14, a + 1.0, 4.2], [9.6, a + 2.2, 3.8], [8.3, a + 2.6, 3.8], [5, a + 4.0, 4.6], [1, m - 0.6, 5.2]]) L.push({ x, y: y + steps(d) + 0.34, z: -4.6 - d, w: ww, v: 2.4, foam: 0.5 }); for (const [z, x, ww, f] of [[-1.5, m, 5.6, 0.3], [2.5, m + 0.4, 5.4, 0.45], [7, m + 1.6, 5, 0.6], [far - 1, m + 4.5, 5, 0.7]]) L.push({ x, y: lerp(y, Math.min(y, at(sy, x)), clamp01((z - 2.1) / (far - 3))) + 0.36, z, w: ww, v: 2.2, foam: f }); water.run(L, { nj: 5, order: 60 });
      water.drop([a + 0.7, y + steps(9.6) + 0.3, -13.5], [a + 4.3, y + steps(9.6) + 0.3, -13.4], 2.7, { n: [0, 1], out: 0.7, close: 0.8, ni: 7, nj: 9 });
    }
    const SPLASH = []; for (const f of FORDS) {
      const L = [], c = (f.x0 + f.x1) / 2, hw = f.x1 - f.x0; for (const d of [30, 24, 18, 13, 9, 6, 3.5, 1.5, 0.3]) L.push({ x: chan(f, d), y: f.y + 0.24 * d + 0.012 * d * d + 0.12, z: -4.6 - d, w: hw * lerp(1.02, 0.62, smoothstep(0, 12, d)), v: 1.5 + 0.05 * d, foam: clamp(0.35 + 0.03 * d, 0, 0.75) }); for (const z of [-4.2, -2.6, -1, 0.6, 2]) L.push({ x: c + 0.12 * z, y: f.y + 0.045, z, w: hw * 1.0, v: 1.5, foam: 0.22 });
      const far = at(P.far, c), e = Math.min(f.y, at(sy, c + 2)); for (const q of [0.12, 0.3, 0.5, 0.75, 1]) L.push({ x: c + 0.5 + 2 * q, y: lerp(f.y, e, q) + 0.22, z: 2.1 + (far - 2) * q, w: hw * lerp(0.95, 0.7, q), v: 2.4, foam: 0.6 }); water.run(L, { nj: 7, order: 60 });
      for (let i = 0; i < 3; i++) SPLASH.push({ x: c + (i - 1) * hw * 0.3, y: f.y + 0.3, z: 3.2 + i, w: 2.4, h: 1.2, a: 0.34, k: i * 0.31, tex: 0.22, way: [0.4, 0.5, 0.6], life: 2.2 });
    }
    // standing water for wheels and shine where the trail goes through a stream (the map of render/wet.js, one picture for the whole trail)
    if (w.wet?.data) flood(w.wet, FORDS);

    // ---- tea ----------------------------------------------------------------------------------------------------------------------------
    const tea = new Heap(w, solid(w, 'tea', null, 2.4), { name: 'tea', part: 50, reach: 230 }), wave = (x, k) => (0.55 * Math.sin(x * 0.105 + 0.33 * k) + 0.30 * Math.sin(x * 0.23 + 1.3 + 0.21 * k)) * (0.25 + 0.75 * smoothstep(0, 4, k)), free = [], keep = (x0, x1, z0, z1) => free.push([x0, x1, z0, z1]), ok = (x, z, m = 0) => !free.some(([a, b, c, d]) => x > a - m && x < b + m && z > c - m && z < d + m);
    this.tea = { FIELD, wave, tea, put: (f, k) => { const d = 1.18 + 1.62 * (f.from + k), n = f.from + k; return (x) => f.side < 0 ? -4.6 - d + wave(x, n) * 0.55 : 2.1 + d - 0.22 + wave(x + 40, n) * 0.55; } };
    for (const s of T.sides || []) keep(s.x0 - 1.5, s.x1 + 1.5, s.z0 - 2.2, s.z1 + 0.5);
    this.zones = { ok, keep, first, has, pick, zone, near: null };
    this.plant(w, { land, at, P, Z, zone, first, has, pick, r, keep, ok, free, FIELD, inField, g1, g2, FORDS, tea, wave, sy, X0, X1, zs });
    tea.build();

    // ---- mist and spray ------------------------------------------------------------------------------------------------------------------
    const M = [], q = rng(515), yay = zone('yayla'), sis = zone('sis');
    for (let x = (cay ? cay.x0 : 0) - 10; x < X1 + 160; x += 25) { const X = x + q.range(-8, 8), f = at(P.far, X); M.push({ x: X, y: at(sy, X) + q.range(3.5, 8), z: 2.1 + f + q.range(-3, 24), w: q.range(44, 78), h: q.range(8, 14), a: q.range(0.34, 0.58), tex: 0.020 }); if (q() < 0.55) M.push({ x: X + 8, y: at(soft, X) + q.range(12, 26), z: -q.range(26, 52), w: q.range(40, 66), h: q.range(8, 13), a: q.range(0.25, 0.42), tex: 0.020 }); }
    if (yay) for (let i = 0; i < 9; i++) M.push({ x: yay.x0 + 30 + i * 17, y: S(yay.x0 + 40 + i * 12) - q.range(13, 20), z: q.range(16, 40), w: q.range(60, 90), h: q.range(12, 18), a: q.range(0.6, 0.85), tex: 0.018 });
    if (sis) for (let x = sis.x0 + 14; x < sis.x1 + 30; x += 11) M.push({ x: x + q.range(-3, 3), y: S(x) + q.range(1.2, 2.6), z: q.range(-17, 13), w: q.range(20, 34), h: q.range(3.5, 6), a: q.range(0.22, 0.40), tex: 0.045 });
    this.mist = new Puffs(w, M, { near: [16, 58], order: 64 });
    if (g1) { const F = g1.fall, L = []; for (let i = 0; i < 12; i++) L.push({ x: F.x - 1.6 - q.range(0, 5.5), y: g1.pool + q.range(0.2, 2.2), z: F.z + q.range(-5, 5.4), w: q.range(5.5, 9.5), h: q.range(4, 7.5), a: q.range(0.45, 0.8), k: i / 12 + q() * 0.05, tex: 0.12, way: [-q.range(2, 6), q.range(1.2, 3.6), q.range(0.5, 3.5)], life: q.range(3.4, 6) }); for (let i = 0; i < 4; i++) L.push({ x: F.x - 7 - i * 5, y: g1.pool + 2.5 + i, z: -9 + i * 1.6, w: 15, h: 8, a: 0.26, k: i / 4, tex: 0.05, way: [-5, 2.2, 2], life: 9 }); this.spray = new Puffs(w, L, { color: '#f2f7f7', bow: 0.95, near: [2.5, 13], order: 65, reach: 120, name: 'spray' }); }
    if (SPLASH.length) new Puffs(w, SPLASH, { color: '#f2f7f7', near: [3, 9], order: 65, reach: 70, name: 'splash' });

    g.shade({ trees: /^(fir|beech|snag|alder|chestnut|hazel)/, plants: /^(fern|grass|flowers|blueberry|shrub|moss|butterbur|rhodo|corn|kale)/ });
    // between the rows of tea it is dark; the walls of the gorges lie behind the rock
    for (const m of g.group.children) { const c = m.geometry.attributes.vl, p = m.geometry.attributes.position; if (m.name === 'hill_earthwall') continue; for (let i = 0; i < p.count; i++) { const t = inField(p.getX(i), p.getZ(i)); if (t > 0) { c.setX(i, c.getX(i) * lerp(1, 0.25, t)); c.setZ(i, c.getZ(i) * lerp(1, 0.6, t)); } } c.needsUpdate = true; }
    for (const [m, L] of w.placer.lists) if (m.h > 0.9) for (const e of L) if (e.z > 3) e.front = true;
  },

  // Tea, trees, houses, people: everything that stands on the land
  plant(w, { land, at, P, Z, zone, first, has, pick, r, keep, ok, FIELD, inField, g1, g2, FORDS, tea, wave, X0, X1 }) {
    const T = w.track, K = w.kits, H = w.H, near = (z, f, o) => { const q = zone(z), n = Array.isArray(o.model) ? first(...o.model) : o.model, m = n && K.get(n); if (!q || !m) return null; const x = lerp(q.x0, q.x1, f) + (o.dx || 0), R = Math.max(m.w, m.d) * 0.52 * (o.scale || 1) + (o.pad ?? 0.8), e = w.put(n, { x, z: o.z, rot: o.rot || 0, dy: o.dy || 0, y: o.y, tint: o.tint || null, order: 5, scale: o.scale || 1 }); keep(x - R, x + R, o.z - R, o.z + R); return e; };
    // gates, tapes and people
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: T.finishX, order: 2 }); for (const c of T.checkpoints) { w.put('checkpoint_gate', { x: c.x, order: 2 }); w.crowd(c.x + 0.8, c.x + 6.5, { z: -5.7, dy: 0 }); }
    for (const f of T.features) if (f.kind === 'gap' || f.kind === 'table') { for (let i = 0; i < 3; i++) for (const z of [-4.75, 2.25]) w.put('tape_post', { x: f.lipX - 7.4 + i * 2.6, z, slope: 0 }); }
    w.crowd(T.finishX + 0.3, T.finishX + 23.6, { z: -5.7, dy: 0 }); for (let i = 0; i < 9; i++) w.put('tape_post', { x: T.finishX + 1.5 + i * 2.6, z: -4.75 });
    for (const c of T.checkpoints) keep(c.x - 0.6, c.x + 7, -7.2, -4.6); for (const g of [g1, g2]) if (g) keep(g.a - 1.2, g.b + 1.2, -60, 60); if (g1) keep(g1.b, g1.end + 1, -27, -4.6); for (const f of FORDS) keep(f.x0 - 1, f.x1 + 1, -20, 20);

    // tea: long hedges that follow the slope like waves, with a path through them every now and then
    const paths = []; for (const f of FIELD) for (let x = f.x0 + 17; x < f.x1 - 8; x += 23 + 8 * r()) paths.push([x, x + 1.5, f.side]);
    for (const f of FIELD) for (let k = 0; k < f.rows; k++) {
      const n = f.from + k, d = 1.18 + 1.62 * n, zAt = (x) => (f.side < 0 ? -4.6 - d + 0.55 * wave(x, n) : 1.9 + d + 0.55 * wave(x + 40, n)), a = f.x0 + 4 * r() - (n > 5 ? 3 * r() : 0), b = f.x1 - 4 * r(), step = n < 3 ? 0.55 : n < 7 ? 0.8 : 1.25; let run = []; const end = () => { if (run.length > 3) hedge(tea, run, { w: 1.36, h: 0.70 + 0.05 * (n % 3), seed: n * 7 + (f.side > 0 ? 3 : 0), k: n < 4 ? 8 : 6, ground: land, age: 0.42 + 0.3 * noise2(n * 0.7, f.x0 / 40, 41), lightOf: null }); run = []; };
      for (let x = a; x <= b; x += step) { const z = zAt(x); if (paths.some((p) => p[2] === f.side && x > p[0] && x < p[1]) || !ok(x, z, 0.5)) { end(); continue; } run.push([x, land(x, z) - 0.03, z]); if (run.length > 62) { const q = run[run.length - 1]; end(); run.push(q); } } end();
    }
    // the other side of the valley: the same waves, drawn with fewer triangles
    for (let k = 0; k < 24; k++) { let run = []; const end = () => { if (run.length > 3) hedge(tea, run, { w: 2.0, h: 1.05, seed: 60 + k, k: 4, age: 0.5 + 0.35 * noise2(k * 0.6, run[0][0] / 60, 42) }); run = []; }; for (let x = Z[1] ? Z[1].x0 - 30 : 0; x < X1 - 6; x += 3) { const e = 3.5 + k * 2.35 + 1.6 * Math.sin(x * 0.04 + k * 0.2) + 0.8 * Math.sin(x * 0.11 + 1), z = 2.1 + at(P.far, x) + 3.4 + e; if (noise2(x / 34, k / 7, 43) < -0.12 || !ok(x, z)) { end(); continue; } run.push([x, land(x, z) - 0.1, z]); if (run.length > 18) { const q = run[run.length - 1]; end(); run.push(q); } } end(); }

    // houses and yards
    near('yayla', 0.30, { model: ['hut_yayla_a', 'hut_c'], z: -13 }); near('yayla', 0.62, { model: ['hut_yayla_b', 'hut_b'], z: -17 }); near('yayla', 0.86, { model: ['hut_yayla_a', 'hut_c'], z: -14.5 }); near('yayla', 0.55, { model: ['hut_yayla_b', 'hut_b'], z: 12.5, rot: Math.PI });
    near('cay', 0.52, { model: ['konak_a', 'hut_a'], z: -30, scale: 1 }); near('serender', 0.42, { model: ['serender', 'hut_b'], z: -12.5 }); near('serender', 0.62, { model: ['konak_b', 'hut_a'], z: -17 }); near('serender', 0.16, { model: ['konak_c', 'hut_c'], z: -15 });
    near('degirmen', 0.55, { model: ['mill', 'hut_b'], z: -10.5 }); near('meydan', 0.12, { model: ['konak_a', 'hut_a'], z: -14 }); near('meydan', 0.45, { model: ['tea_house', 'hut_c'], z: -13 }); near('meydan', 0.82, { model: ['tea_station', 'hut_b'], z: -14 }); near('meydan', 1.15, { model: ['konak_d', 'hut_a'], z: -15 }); near('meydan', 1.5, { model: ['konak_b', 'hut_c'], z: -14 }); near('meydan', 0.35, { model: ['konak_c', 'hut_b'], z: 17, rot: Math.PI });

    // trees
    const LEAFY = has('alder', 'alder', 'chestnut', 'beech'), FIR = has('fir_a', 'fir_b', 'fir_c', 'fir_d'), GREEN = ['#ffffff', '#f2f6dc', '#e2ecd8', '#fffbe6'], hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255), tint = () => hex(pick(GREEN));
    for (const [z0, dz, dx, side] of [[-7.4, 1.4, 5.8, 0], [-12.5, 2.4, 6.4, 0], [-19, 3, 7.4, 0], [-27, 4, 8.6, 0], [-37, 5, 10.5, 0], [-50, 6, 14, 0], [6.6, 1.4, 6.6, 1], [12, 2.2, 7.6, 1], [18.5, 2.6, 9.5, 1], [36, 4, 12, 2], [48, 6, 14, 2], [64, 8, 17, 2], [84, 10, 22, 2]]) {
      for (let x = X0 + 6; x < T.finishX + 190; x += dx) { const X = x + (r() - 0.5) * dx * 0.8, z = z0 + (r() - 0.5) * 2 * dz, want = side === 0 ? at(P.wl, X) + 0.55 * smoothstep(30, 46, -z) : side === 1 ? at(P.wr, X) : 0.55 + 0.5 * noise2(X / 34, z / 20, 44); if (r() > want || !ok(X, z, 1.5) || inField(X, z) > 0.3 || Math.abs(z - (2.1 + at(P.far, X))) < 4.4) continue;
        const wood = side === 2 ? 0.5 : at(P.wl, X), n = LEAFY.length && r() < 0.62 ? pick(LEAFY) : pick(FIR), e = w.put(n, { x: X, z, dy: -0.15, rot: (r() - 0.5) * 1.6, scale: (0.82 + 0.4 * r()) * (Math.abs(z) < 9 ? 0.92 : 1.05), tint: tint(), order: z < 0 ? 6 : 4 }); if (e && Math.abs(z) > 18) e.plain = true; void wood; } }
    const strew = (names, dx, zs, f = () => 1, o = {}) => { if (!names.length) return; for (let x = T.x0 - 6; x < T.finishX + 90; x += dx) for (const [z0, z1] of zs) { const X = x + (r() - 0.5) * dx, z = lerp(z0, z1, r() ** 1.4); if (r() > f(X, z) || !ok(X, z) || inField(X, z) > 0.25) continue; w.put(pick(names), { x: X, z, dy: o.dy || -0.03, rot: r() * 6.28, scale: (o.s || 0.8) + 0.45 * r(), tint: tint(), order: 4 }); } };
    const L = [-4.75, -8.5], R = [2.35, 6.2], wood = (x, z) => at(z < 0 ? P.wl : P.wr, x), grass = (x) => at(P.grass, x);
    strew(has('grass_patch_a', 'grass_patch_b'), 1.2, [L, R, [-4.7, -5.3], [2.2, 2.9]], (x) => 0.35 + 0.5 * grass(x)); strew(has('fern_big'), 2.6, [L, R, [-5, -11], [3, 10]], (x, z) => 0.10 + 0.75 * wood(x, z)); strew(has('fern_patch'), 2.6, [L, R], (x, z) => 0.2 + 0.6 * wood(x, z)); strew(has('butterbur'), 5.5, [L, R], (x, z) => 0.12 + 0.35 * wood(x, z)); strew(has('rhododendron_a', 'rhododendron_b', 'hazel_bush'), 5.5, [[-6.2, -13], [4.2, 11]], (x, z) => 0.15 + 0.55 * wood(x, z)); strew(has('flowers_yellow', 'flowers_white', 'flowers_purple'), 2.0, [[-4.9, -9.5], [2.5, 7]], (x) => 0.05 + 0.6 * grass(x) ** 2); strew(has('moss_boulder_a', 'moss_boulder_b', 'ivy_rocks', 'moss_stones', 'rock_b'), 6, [[-5.4, -11], [3.2, 9]], (x, z) => 0.18 + 0.5 * wood(x, z), { dy: -0.1, s: 0.7 });
    // stones in the streams
    const STONE = has('wet_rocks', 'moss_boulder_a', 'moss_boulder_b', 'boulder_a'); if (STONE.length) { if (g1) for (let i = 0; i < 26; i++) { const x = lerp(g1.a + 1, g1.end - 4, r()), z = lerp(-23, -6, r()); w.put(pick(STONE), { x, z, y: land(x, z) + 0.05, rot: r() * 6.28, scale: 0.8 + 0.9 * r() }); } if (g1) for (let i = 0; i < 12; i++) { const x = lerp(g1.a + 0.8, g1.b - 0.8, r()), z = lerp(-6, 16, r()); w.put(pick(STONE), { x, z, y: Math.min(land(x, z), g1.y) + 0.05, rot: r() * 6.28, scale: 0.7 + 0.8 * r() }); } for (let x = X0 + 30; x < X1 - 20; x += 4.5) { const z = 2.1 + at(P.far, x) + (r() < 0.5 ? -1 : 1) * (1.6 + 2.2 * r()); w.put(pick(STONE), { x, z, y: land(x, z) + 0.1, rot: r() * 6.28, scale: 0.7 + 0.8 * r() }); } }
    this.lift(w, { zone, first, land, keep });
  },

  // The cable of the tea: posts along the trail, baskets that glide past the rider
  lift(w, { zone, first, land }) {
    const q = zone('teleferik'), T = w.track, name = first('cable_basket', 'tea_sack'); if (!q || !name) return; const x0 = q.x0 - 6, x1 = q.x1 + 6, zs = [3.9, 5.3], up = 5.4, S = (x) => T.street(x), post = first('cable_post'), n = Math.max(2, Math.round((x1 - x0) / 26)), step = (x1 - x0) / n, top = Array.from({ length: n + 1 }, (_, i) => S(x0 + i * step) + up), yOf = (x) => { const f = clamp((x - x0) / step, 0, n - 0.0001), i = f | 0, t = f - i; return lerp(top[i], top[i + 1], t) - 1.1 * 4 * t * (1 - t); };
    for (let i = 0; i <= n; i++) if (post) w.put(post, { x: x0 + i * step, z: 4.6, y: S(x0 + i * step), order: 5 });
    ropes(w, zs.map((z) => ({ r: 0.02, p: Array.from({ length: n * 10 + 1 }, (_, i) => { const x = x0 + (x1 - x0) * i / (n * 10); return [x, yOf(x), z]; }) }))); const len = x1 - x0, m = Math.floor(len / 15), A = new Movers(w, name, m * 2, {}); if (!A.ok) return; let s = 0; const drop = K1(w.kits.get(name));
    w.addUpdater((dt, W) => { s += dt * 6.5; const cx = W.cam.position.x; if (cx > x1 + 10 || cx < x0 - 170) return A.commit(0); let k = 0; for (let j = 0; j < 2; j++) for (let i = 0; i < m; i++) { const f = ((i + 0.5 * j) * 15 + (j ? -s : s)) % len, x = x0 + (f + len) % len; if (x < cx - 2 || x > cx + 150) continue; A.set(k++, x, yOf(x) - drop, zs[j], j ? Math.PI : 0, 0.06 * Math.sin(W.time * 1.7 + i * 2.1), 0.05 * Math.sin(W.time * 1.3 + i)); } A.commit(k); });
  },
};
const K1 = (m) => (m.kind === 'prop' ? m.h + 0.35 : 0);

// Water on the trail where a stream crosses it: written into the map of render/wet.js, so tyres splash and the surface shines
function flood(W, fords) {
  const D = W.data, PAGE = { cols: 2, cw: 1024, ch: 336, pad: 4, zPx: 24, back: -6.4 }, Q = 4, WW = 512, HH = 1024, CW = PAGE.cw / Q, CH = PAGE.ch / Q; if (!W.S) return;
  for (const f of fords) for (let x = f.x0 - 0.3; x <= f.x1 + 0.3; x += 0.05) for (let z = -5.2; z <= 2.1; z += 0.12) { const i = clamp((x - W.x0) / 0.1, 0, W.S.length - 1.001), a = i | 0, s = lerp(W.S[a], W.S[a + 1], i - a), k = Math.floor(s / 40), u = Math.round((k % PAGE.cols) * CW + (PAGE.pad + (s / 40 - k) * (PAGE.cw - 2 * PAGE.pad)) / Q - 0.5), v = Math.round(Math.floor(k / PAGE.cols) * CH + (PAGE.pad + (z - PAGE.back) * PAGE.zPx) / Q - 0.5), o = ((HH - 1 - v) * WW + u) * 4, e = smoothstep(-0.3, 0.35, Math.min(x - f.x0, f.x1 - x)); D[o] = Math.max(D[o], 226 * e); D[o + 1] *= 1 - e; D[o + 2] = Math.max(D[o + 2], 255 * e); }
  W.map.needsUpdate = true;
}
