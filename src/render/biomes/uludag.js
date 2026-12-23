// Uludağ: a clear summer morning in the fir forest above Bursa. The trail is cut into the hillside: forest above it on the left, on the
// right the slope falls towards the plain. The zones of the level decide where the forest closes and where the view opens.
// (Drawing: city.js; ground beside the trail: hill.js; light: looks.json)
import { hill } from '../hill.js';
import { smoothstep, noise2, lerp, clamp01, rng } from '../../core/math.js';

// open: 1 = the slope falls away on the right and shows the valley; glade: 1 = meadow with the forest standing back
const PLAN = { yayla: [1, 1], orman: [0.1, 0], devrik: [0, 0], kovan: [0.5, 1], dere: [0.3, 0.3], eskiorman: [0, 0], teleferik: [1, 0.35], kulube: [0.5, 0.9], vadi: [1, 0.6] };
const lanes = [{ z0: -4.62, z1: -3.6, tile: 'trailedge' }, { z0: -3.6, z1: 1.2, tile: 'trail', feet: true }, { z0: 1.2, z1: 2.12, tile: 'trailedge' }];
const SECTION = { lanes, front: { tile: 'earthwall', edgeTile: 'trailedge', edge: 0.12, h: 0, z: 2.1, deep: 5 }, wall: 'earthwall', riser: 'earthwall' };

export default {
  id: 'uludag', kind: 'city', cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'uludag', surface: 'dirt', tiles: ['trail', 'trailedge', 'forestfloor', 'meadow', 'earthwall'], kits: ['crowd_uludag', 'uludag', 'street_uludag'], reach: 150, near: 20,
  coarse: { tree: 0.18, rock: 0.13 },      // from 20 m on (stones: 30 m) corners may lie so far (m) from where they were: twigs and moss hide it
  street: { section: () => SECTION }, wind: { x: 1, z: 0.3, strength: 0.8 }, rain: { at: [[14, 0], [70, 0.3], [150, 0.5], [235, 0.5], [320, 0.3], [400, 0]] }, wet: { share: 0.075, damp: 0.12, mud: 5, kerb: false, long: 1.4, glit: [0, '#ffffff'], seed: 5 }, grade: { bloom: 0.35 }, skyArea: [-36, 124, -28, 52],
  smash: { hay: { props: ['hay_bale'], name: 'Saman', colors: ['#d9b45a', '#c39a3f', '#ecd08a'], sound: 'crate' }, crate: { props: ['stump'], name: 'Kütük', colors: ['#8a6238', '#b98a55', '#5d4327'], sound: 'crate' } },
  build(w) {
    const A = w.biome.alt || {}, PL = A.plan || PLAN, T = w.track, r = () => w.r(), has = (...n) => n.filter((k) => w.kits.has(k)), pick = (l) => l[Math.floor(r() * l.length)], Z = T.zones; w.placer.max = 260;
    w.kits.cards(w.kits.like('fir_', 'beech', 'snag')); for (const n of w.kits.like('fern', 'grass_patch', 'flowers', 'moss', 'blueberry', 'shrub')) w.kits.get(n).until = /flowers|shrub/.test(n) ? 80 : 58;     // metres; small plants further away are lost in the ground
    for (const n of w.kits.like('fern', 'grass_patch')) w.kits.get(n).thin = 0.8;
    for (const n of w.kits.like('flowers', 'moss', 'blueberry', 'shrub')) w.kits.get(n).unseen = true;                     // (nor in the mirror, a picture as wide as two fingers: a call each)
    const plan = (x) => { let a = 0, b = 0, n = 0; for (let q = -12; q <= 12; q += 3) { const X = x + q, z = Z.find((v) => X >= v.x0 && X < v.x1) || (X < Z[0].x0 ? Z[0] : Z[Z.length - 1]), p = PL[z.name] || [0.3, 0.3], k = 13 - Math.abs(q); a += p[0] * k; b += p[1] * k; n += k; } return [a / n, b / n]; }, memo = new Map(), at = (x) => { const k = Math.round(x / 2); let v = memo.get(k); if (!v) memo.set(k, v = plan(k * 2)); return v; };
    const bumps = (x, z) => noise2(x / 14, z / 12, 5), big = (x, z) => noise2(x / 46, z / 40, 6);
    const g = hill(w, { whole: true,
      a: 'forestfloor', b: 'meadow', bank: 'earthwall', tintA: A.floor || '#ffffff', tintB: A.meadow || '#f4f6e6', rimA: A.rimA || [0.94, 1.12, 1.0], rimB: A.rimB || [1.03, 1.03, 1.07], beyond: 240, patch: A.patch || [[1.16, 1.04, 0.80], [0.86, 0.99, 0.98]],
      up: (x, d) => { const [, m] = at(x), k = smoothstep(1, 7, d); return lerp(0.55, 0.22, m) * smoothstep(0, 0.6, d + 0.25) + lerp(0.26, 0.09, m) * d + k * (0.9 * bumps(x, d) + smoothstep(10, 40, d) * 4 * big(x, d)) + 0.10 * Math.max(0, d - 20); },
      down: (x, d) => { const [o] = at(x), k = smoothstep(1, 7, d); return 0.015 + lerp(0.13, 0.20, o) * d + o * 0.011 * Math.max(0, d - 5) ** 1.75 + k * (0.7 * bumps(x + 90, d) + smoothstep(12, 45, d) * 3 * big(x + 60, d)); },
      mix: (x, z) => { const [o, m] = at(x), d = z < 0 ? -z - 4.6 : z - 2.1; return clamp01((z < 0 ? m : Math.max(o, m)) * 1.15 * smoothstep(46, 20, d) + 0.32 * noise2(x / 11, z / 9, 21) + 0.25 * smoothstep(1.6, 0, d)); },
    });

    // --- rideable things and buildings keep their surroundings free ---
    const free = [], keep = (x0, x1, z0, z1) => free.push([x0, x1, z0, z1]), ok = (x, z, m = 0) => !free.some(([a, b, c, d]) => x > a - m && x < b + m && z > c - m && z < d + m), zone = (n) => Z.find((q) => q.name === n);
    const near = (name, f, o) => { const q = zone(name), m = w.kits.get(o.model); if (!q || !m) return null; const x = lerp(q.x0, q.x1, f), e = w.put(o.model, { x, z: o.z, rot: o.rot || 0, dy: o.dy || 0, tint: o.tint || null, order: 5, scale: o.scale || 1 }), R = Math.max(m.w, m.d) * 0.55 + 1; keep(x - R, x + R, o.z - R, o.z + R); return e; };
    for (const [z, f, model, side, rot] of A.set || []) near(z, f, { model, z: side, rot });
    near('yayla', 0.30, { model: 'hut_c', z: -13 }); near('yayla', 0.72, { model: 'spring_fountain', z: -6.6 }); near('yayla', 0.55, { model: 'picnic_table', z: -7.4 }); near('yayla', 0.86, { model: 'tent_a', z: -9.5 }); near('yayla', 0.93, { model: 'campfire', z: -7.6 }); near('yayla', 0.62, { model: 'hut_b', z: 13, rot: Math.PI });
    near('kovan', 0.10, { model: 'beehives', z: -6.8 }); near('kovan', 0.24, { model: 'beehives', z: -8.4 }); near('kovan', 0.80, { model: 'hut_b', z: -12 }); near('kovan', 0.92, { model: 'woodpile', z: -7 });
    near('dere', 0.62, { model: 'woodpile', z: -6.6 }); near('kulube', 0.18, { model: 'hut_a', z: -12 }); near('kulube', 0.10, { model: 'woodpile', z: -6.6 }); near('kulube', 0.36, { model: 'picnic_table', z: -7 }); near('kulube', 0.5, { model: 'hut_b', z: 12, rot: Math.PI }); near('kulube', 0.66, { model: 'spring_fountain', z: -6.8 }); near('vadi', 0.94, { model: 'cable_station', z: -15 });
    // the cable car crosses the slope and then follows the trail
    const c0 = zone('teleferik'); if (c0 && w.kits.has('cable_pylon')) { const zc = 15; for (let x = c0.x0 - 60; x < T.finishX + 90; x += 58) { w.put('cable_pylon', { x, z: zc, order: 5 }); keep(x - 4, x + 4, zc - 4, zc + 4); } }
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: T.finishX, order: 2 }); for (const c of T.checkpoints) { w.put('checkpoint_gate', { x: c.x, order: 2 }); w.crowd(c.x + 0.8, c.x + 6.5, { z: -5.7, dy: 0 }); }
    for (const f of T.features) if (f.kind === 'gap' || f.kind === 'table') for (let i = 0; i < 3; i++) for (const z of [-4.75, 2.25]) w.put('tape_post', { x: f.lipX - 7.4 + i * 2.6, z, slope: 0 });
    for (const f of T.features) if (f.kind === 'gap' || f.kind === 'table') { w.crowd(f.lipX - 8, f.lipX - 0.4, { z: -5.7, dy: 0 }); w.crowd(f.lipX - 8, f.lipX - 1, { z: 3.3, dy: 0, near: true, thin: 1.6 }); }
    w.crowd(T.finishX + 0.3, T.finishX + 23.6, { z: -5.7, dy: 0 });
    for (let i = 0; i < 9; i++) w.put('tape_post', { x: T.finishX + 1.5 + i * 2.6, z: -4.75 }); for (const [n, f] of [['yayla', 0.12], ['dere', 0.05], ['vadi', 0.1]]) near(n, f, { model: 'signpost_trail', z: -5.4 });
    for (const n of A.fence || ['yayla', 'kovan', 'kulube']) { const q = zone(n); if (q) for (let x = q.x0 + 3; x < q.x1 - 3; x += 2.62) if (ok(x, -9.9, 1)) { const e = w.put('fence_wood', { x, z: -9.9 }); if (e) e.plain = false; } }

    // --- plants. A loose grid with jitter: no two trees inside each other, the row along the trail always there in the forest ---
    const FIR = has('fir_a', 'fir_b', 'fir_d'), YOUNG = has('fir_young_a'), BUSH = has('shrub_a', 'shrub_b', 'blueberry', 'fern_patch'), GRASS = has('grass_patch_a', 'grass_patch_b'), FLOWERS = has('flowers_yellow', 'flowers_white', 'flowers_purple'), ROCK = has('rock_a', 'rock_b', 'rock_c', 'moss_stones'), GREEN = A.green || ['#ffffff', '#f2f6dc', '#e2ecd8', '#fffbe6'];
    const X0 = T.x0 - 30, X1 = T.finishX + 190, tree = (x, z, k = 1) => { const n = r() < (A.leaves || 0.05) && w.kits.has('beech') ? 'beech' : r() < 0.02 && w.kits.has('snag') ? 'snag' : pick(FIR), e = w.put(n, { x, z, dy: -0.15, rot: (r() - 0.5) * 1.25, scale: (0.8 + 0.42 * r()) * k, tint: pick(n === 'beech' && A.gold || GREEN), order: z < 0 ? 6 : 4 }); return e; };
    if (FIR.length) for (const [z0, dz, dx, side] of [[-7.6, 1.6, 5.6, 0], [-13, 2.4, 6.6, 0], [-19.5, 3, 7.6, 0], [-27, 4, 9, 0], [-37, 5, 11, 0], [6.8, 1.4, 7.0, 1], [13, 2.6, 8.4, 1], [21, 4, 10, 1], [32, 5, 13, 1], [46, 7, 17, 1]]) {
      const plain = Math.abs(z0) > 18; for (let x = X0; x < X1; x += dx) { const X = x + (r() - 0.5) * dx * 0.8, z = z0 + (r() - 0.5) * 2 * dz, [o, m] = at(X), d = Math.abs(z), keepOut = side ? Math.max(o * smoothstep(70, 30, d) * 1.05, m * smoothstep(20, 12, d)) : m * smoothstep(24, 15, d) * 1.1; if (r() < keepOut || !ok(X, z, 1.6)) continue; const e = tree(X, z, side && o > 0.5 ? 0.85 : 1); if (e && plain) e.plain = true; }
    }
    const strew = (names, dx, zs, f = () => 1, o = {}) => { if (!names.length) return; for (let x = X0; x < T.finishX + 90; x += dx) for (const [z0, z1] of zs) { const X = x + (r() - 0.5) * dx, z = lerp(z0, z1, r() ** 1.4), [op, m] = at(X); if (r() > f(op, m, z, X) || !ok(X, z)) continue; const t = r(), n = names[Math.min(names.length - 1, Math.floor((o.by ? clamp01(o.by(X, z, Math.max(op, m), t)) : t) * names.length))]; w.put(n, { x: X, z, dy: o.dy || -0.03, rot: r() * 6.28, scale: (o.s || 0.8) + (o.d || 0.5) * r(), tint: pick(o.tint || GREEN), order: 4 }); } };
    const L = [-4.75, -8.5], R = [2.35, 6.2], STONE = A.stone || [[1.14, 1.05, 0.93], [1.08, 1.03, 0.95], [1.2, 1.08, 0.94]];      // stones stand mostly with their shaded side to the camera: a little warmth against the blue of the sky
    // What grows together looks the same: one kind of flower in a drift, juniper in the open, hazel at the edge of the forest, blueberries and ferns in its shade, stones of one kind next to each other (each kind in view is a call)
    const drift = (X, z) => noise2(X / 30, z / 30, 45) * 0.5 + 0.5, bush = (X, z, open) => { const n = noise2(X / 24, z / 30, 61); return (open > 0.5 ? (n > -0.1 ? 1.5 : 0.5) : n < -0.12 ? 0.5 : n > 0.16 ? 2.5 : 3.5) / 4; }, bed = (X, z) => (noise2(X / 16, z / 12, 62) * 1.9 + 2) % 1;
    strew(GRASS, 1.3, [[-3.7, -4.5], [1.35, 2.1]], (o, m) => 0.5 + 0.3 * m, { s: 0.45, tint: A.grass }); strew(GRASS, 1.15, [L, R, [-4.7, -5.3], [2.2, 2.9]], (o, m) => 0.45 + 0.5 * Math.max(o, m), { tint: A.grass }); strew(has('fern_patch'), 2.4, [L, R], (o, m) => 0.75 * (1 - m), { tint: A.bush }); strew(BUSH, 4.6, [[-5.4, -13], [3.4, 11]], () => 0.7, { tint: A.bush, by: BUSH.length === 4 ? bush : null }); strew(FLOWERS, 1.9, [[-4.9, -9.5], [2.5, 7]], (o, m) => 0.08 + 0.75 * Math.max(o * 0.8, m), { by: drift }); strew(YOUNG, 5.5, [[-5.8, -12], [3.6, 12]], (o, m) => 0.55 - 0.3 * m, { dy: -0.05, s: 0.45, d: 0.75 }); strew(ROCK, 5.2, [[-5.2, -10], [2.9, 9]], () => 0.6, { dy: -0.12, s: 0.6, by: bed, tint: STONE }); strew(has('boulder_a', 'boulder_b'), 27, [[-8, -15], [6, 14]], () => 0.8, { dy: -0.4, tint: STONE }); strew(has('log_a', 'stump'), 19, [[-6, -11], [4, 9]], (o, m) => 0.8 - 0.5 * m);
    { const q = rng(1414); for (let x = X0; x < T.finishX + 90; x += 0.62) for (const [z0, z1] of [[1.9, 2.4], [-4.4, -4.9]]) { const X = x + (q() - 0.5) * 0.62, z = lerp(z0, z1, q()), n = GRASS[GRASS.length - 1]; if (n && q() < 0.5 && ok(X, z)) w.put(n, { x: X, z, dy: -0.03, rot: q() * 6.28, scale: 0.34 + 0.34 * q(), tint: A.grass ? A.grass[Math.floor(q() * A.grass.length)] : null, order: 4 }); } }      // tufts right on the border; numbers of their own, so that everything else stays where the light was computed
    // the open meadow towards the valley: islands of flowers and tall tufts out to 40 m, a stone here and there (again with numbers of their own)
    if (GRASS.length && FLOWERS.length) { const q = rng(2718), any = (a) => a[Math.floor(q() * a.length)]; for (let x = X0; x < T.finishX + 90; x += 1.7) for (const [z0, z1] of [[6.5, 12], [11, 21], [19, 36]]) {
      const X = x + (q() - 0.5) * 1.7, z = lerp(z0, z1, q()), [o, m] = at(X), c = noise2(X / 8, z / 6, 44), k = q(), u = q(), t = q(), h = q(); if (k > Math.max(o, m) * (0.10 + 0.75 * smoothstep(-0.05, 0.4, c)) || !ok(X, z, 0.6)) continue;
      const n = u < 0.04 && w.kits.has('moss_stones') ? 'moss_stones' : c > 0.12 && u < 0.6 ? FLOWERS[Math.floor((noise2(X / 30, z / 30, 45) * 0.5 + 0.5) * FLOWERS.length) % FLOWERS.length] : any(GRASS); w.put(n, { x: X, z, dy: -0.03, rot: t * 6.28, scale: 1 + 0.8 * h, tint: any(/^grass/.test(n) ? A.grass || GREEN : GREEN), order: 4 }); } }
    g.shade();
    for (const [m, L] of w.placer.lists) if (m.h > 0.9) for (const e of L) if (e.z > 3) e.front = true;                      // would stand between the rider and the camera that looks from the side
  },
};
