// Kapadokya: the first half hour after sunrise. A lane of pale tuff winds down between fairy chimneys, past the cave hotel, through a tunnel in the rock and out
// into a valley full of balloons; pigeon cliffs, the potters' yard, a vineyard, the stage that hangs under a balloon, the last leap over the gorge.
// Every zone has its landmark where the trail turns the view to it; the great rock with its village stands at the end of the valley all the time.
// (Drawing: city.js; ground beside the trail: hill.js; balloons, pigeons, mist: balloons.js; light: looks.json; picture of the sky: tools/bake/kapadokya_sky.py)
import * as THREE from 'three';
import { hill } from '../hill.js';
import { Balloons, Flock, mist } from '../balloons.js';
import { DEG, smoothstep, noise2, lerp, clamp01, rng } from '../../core/math.js';

// open: the right side falls away and shows the valley (0..1); bare: share of bare tuff; rise: slope on the left; wall: rock that stands up behind the first row (m)
const PLAN = { kalkis: [1, 0.12, 0.04, 0], bacalar: [0.4, 0.5, 0.20, 2.5], magara: [0.8, 0.6, 0.28, 5], tunel: [0.45, 1, 0.32, 8], isik: [1, 0.85, 0.20, 3], guvercin: [0.75, 0.8, 0.26, 7], testi: [0.55, 0.35, 0.16, 3], bag: [0.6, 0, 0.09, 0], balon: [1, 0.35, 0.15, 1.5], vadi: [1, 0.65, 0.18, 2.5] };
const lanes = [{ z0: -4.62, z1: -3.6, tile: 'trailedge' }, { z0: -3.6, z1: 1.2, tile: 'trail', feet: true }, { z0: 1.2, z1: 2.12, tile: 'trailedge' }];
const front = { tile: 'earthwall', edgeTile: 'trailedge', edge: 0.12, h: 0.02, z: 2.1, deep: 5 }, rock = { front, wall: 'earthwall', riser: 'earthwall' };
const SECTION = { lane: { lanes, ...rock }, cave: { lanes: [{ z0: -4.62, z1: 2.12, tile: 'trail', feet: true }], ...rock }, step: { lanes: [{ z0: -4.62, z1: 2.12, tile: 'step', feet: true }], ...rock, stepTile: 'step' } };
let cave = [1e9, 1e9];                                                // the lane inside the tunnel has no grass at its borders
const HOUSES = ['cave_house_a', 'cave_house_b', 'cave_house_c', 'cave_house_d', 'cave_house_e'], CONES = ['cone_a', 'cone_b', 'cone_c'], GROUPS = ['cone_group_a', 'cone_group_b'], WARM = ['#ffffff', '#fff3e2', '#ffeedd', '#f7e8dc'];
const c3 = (h) => new THREE.Color(h);

export default {
  id: 'kapadokya', kind: 'city', look: 'kapadokya', surface: 'dirt', cam: { pitch: 5, up: 1.75, dist: 8.8 }, reach: 150, near: 22, see: 1000, skyArea: [-36, 124, -28, 52],
  tiles: ['trail', 'trailedge', 'forestfloor', 'meadow', 'earthwall', 'step', 'planks'], kits: ['crowd_mardin', 'kapadokya', 'kapadokya_things', 'street_mardin'],
  street: { section: (surf, x, g) => (g.step ? SECTION.step : x > cave[0] && x < cave[1] ? SECTION.cave : SECTION.lane) }, pave: { tuff_terrace_12: ['trail', 0], tuff_terrace_8: ['trail', 0], balloon_stage_10: ['planks', 0] },
  wind: { x: 1, z: 0.3, strength: 0.45 }, grade: { bloom: 0.42 }, weather: { kind: 'motes', count: 260, color: '#ffd9a0', size: 0.022, wind: [0.35, 0.05, 0.1], fall: 0.05, box: [30, 11, 13], opacity: 0.55, turbulence: 0.7 },
  dust: { dirt: { puff: [c3('#efd9b8'), c3('#dcb996'), c3('#f6e8d0')], clod: [c3('#d9b994'), c3('#b98d6a'), c3('#eedcc0')] } },
  smash: { pot: { props: ['pot_a', 'pot_b', 'pot_c', 'pot_d'], name: 'Testi', colors: ['#b5653a', '#d88a5a', '#8f4a28'], sound: 'pot' } },
  prepare(T) { const m = T.marks.find((q) => q.type === 'tunnel'); cave = m ? [m.x - 0.5, m.x + m.len + 0.5] : [1e9, 1e9]; },
  build(w) {
    const T = w.track, K = w.kits, r = () => w.r(), Z = T.zones, has = (...n) => n.filter((k) => K.has(k)), pick = (l) => l[Math.floor(r() * l.length)], zone = (n) => Z.find((q) => q.name === n), mark = (n) => T.marks.find((q) => q.type === n), objects = (n) => (T.objects || []).filter((o) => o.model === n), at = (n, f) => { const q = zone(n); return lerp(q.x0, q.x1, f); };
    w.placer.max = 260; const sun = mark('light')?.x ?? 1e9, tun = mark('tunnel');
    K.cards(K.like('poplar', 'apricot', 'wild_pear')); for (const [n, d] of [['grass_dry', 48], ['thistle', 44], ['dry_bush', 80], ['tuff_stones_b', 62], ['rope_fence', 90], ['pot_', 60], ['cone_small', 110]]) for (const k of K.like(n)) K.get(k).until = d;      // metres; small things further away are lost in the ground

    // --- the ground ---
    const plan = (x) => { const s = [0, 0, 0, 0]; let n = 0; for (let q = -12; q <= 12; q += 3) { const X = x + q, z = Z.find((v) => X >= v.x0 && X < v.x1) || (X < Z[0].x0 ? Z[0] : Z[Z.length - 1]), p = PLAN[z.name === 'tunel' && X > sun ? 'isik' : z.name] || [0.5, 0.5, 0.2, 2], k = 13 - Math.abs(q); for (let i = 0; i < 4; i++) s[i] += p[i] * k; n += k; } return s.map((v) => v / n); }, memo = new Map(), way = (x) => { const k = Math.round(x / 2); let v = memo.get(k); if (!v) memo.set(k, v = plan(k * 2)); return v; };
    const bumps = (x, z) => noise2(x / 13, z / 11, 5), big = (x, z) => noise2(x / 44, z / 38, 6), rib = (x) => 1 - Math.abs(2 * noise2(x / 9, 3.3, 7) - 0.0);          // ribs that the rain has left in the slopes
    const g = hill(w, {
      a: 'forestfloor', b: 'meadow', bank: 'earthwall', tintA: '#ffffff', tintB: '#ffffff', beyond: 330,
      up: (x, d) => { const [, , s, c] = way(x), k = smoothstep(1, 8, d); return 0.12 * smoothstep(0, 0.6, d + 0.25) + s * d * smoothstep(0, 3, d) + c * smoothstep(5.5, 12, d + 1.4 * bumps(x, 9)) * (0.8 + 0.35 * big(x, 5)) + k * (0.8 * bumps(x, d) + smoothstep(10, 40, d) * 5 * big(x, d)); },
      down: (x, d) => { const [o, b] = way(x), k = smoothstep(1.5, 8, d); return 0.04 + lerp(0.10, 0.20, o) * d + o * (0.0125 * Math.max(0, d - 4) ** 1.78) + k * (0.7 * bumps(x + 90, d) + b * smoothstep(4, 16, d) * 2.4 * (rib(x + 0.3 * d) - 0.5) + smoothstep(12, 45, d) * 3.5 * big(x + 60, d)); },
      mix: (x, z) => { const [o, b] = way(x), d = z < 0 ? -z - 4.6 : z - 2.1; return clamp01(b * 1.05 * smoothstep(0.5, 3.5, d) + (z > 0 ? 0.45 * o * smoothstep(5, 14, d) : 0) + 0.42 * noise2(x / 10, z / 8, 21) - 0.12); },
    });

    // --- placing: what stands somewhere keeps its surroundings free ---
    const free = [], keep = (x0, x1, z0, z1) => free.push([x0, x1, z0, z1]), ok = (x, z, m = 0) => !free.some(([a, b, c, d]) => x > a - m && x < b + m && z > c - m && z < d + m);
    const set = (n, x, z, o = {}) => { const m = K.get(n); if (!m) return null; const e = w.put(n, { order: 5, ...o, x, z, rot: (o.rot || 0) * DEG }); if (!e) return null; const s = o.scale || 1, q = Math.abs(o.rot || 0) > 25; keep(e.x0 - 0.5, e.x1 + 0.5, q ? e.zc - e.zr : z + m.box.min.z * s - 0.4, q ? e.zc + e.zr : z + m.box.max.z * s + 0.4); return e; };
    // things side by side from x0 to x1, never the same one twice in a row
    const line = (names, x0, x1, z, { gap = [0.5, 2.5], rot = 7, s = [0.9, 1.15], dy = 0, dz = 0.7, plain = false, y, each } = {}) => { const L = has(...names), out = []; let x = x0, last = ''; while (L.length && x < x1) { const l = L.filter((n) => n !== last), n = pick(l.length ? l : L), b = K.get(n).box, k = lerp(s[0], s[1], r()), X = x - b.min.x * k, zz = z + (r() - 0.5) * 2 * dz; x += (b.max.x - b.min.x) * k; if (!ok(X + (b.max.x - b.min.x) * k / 2, zz - 1, 0.5)) { x += 1; continue; } const e = set(n, X, zz, { rot: (r() - 0.5) * 2 * rot, scale: k, dy, tint: pick(WARM), ...(y !== undefined ? { y } : {}), ...(each?.(X) || {}) }); if (e) { out.push(e); if (plain) e.plain = true; } last = n; x += lerp(gap[0], gap[1], r()); } return out; };
    const steep = (x) => (w.H(x + 2, 0) - w.H(x - 2, 0)) / 4;
    for (const d of T.sides || []) if (d.z0 > 0) keep(d.x0 - 9, d.x1 + 3, 1.5, 8.5); for (const o of T.objects || []) keep(o.x - 0.5, (o.solid || o.x + 6) + 0.5, -5.4, 2.2);

    // 1  the field where the balloons are filled
    const x1 = zone('kalkis').x0; set('balloon_lying', x1 + 18, -12.8, { rot: -6 }); set('balloon_basket', x1 + 34.5, -7.2, { rot: 12 }); set('sightseer_group', x1 + 31.5, -6.0); set('lantern_post', x1 + 6.4, -5.3); set('signpost_tuff', x1 + 13.5, 3.3); set('ox_cart', x1 + 44, -9.4, { rot: 20 });
    for (let x = x1 - 5; x < x1 + 46; x += 3) set('rope_fence', x, 2.62, { slope: steep(x + 1.5) }); for (let x = x1 + 7.5; x < x1 + 24; x += 3) set('rope_fence', x, -5.0, { slope: steep(x + 1.5) });
    // 2  fairy chimneys, close on both sides
    set('eye_tree', at('bacalar', 0.50), -6.3); set('ladder_wood', at('bacalar', 0.30), -6.0); set('cone_house_a', at('bacalar', 0.80), -6.6);
    line(CONES, at('bacalar', -0.04), at('bacalar', 1), -6.9, { gap: [1.2, 5], rot: 14 }); line(GROUPS, at('kalkis', 0.80), at('magara', 0.1), -18, { gap: [1, 5], dz: 2, s: [0.95, 1.3] }); line(CONES, at('kalkis', 0.35), at('magara', 0.2), -34, { gap: [2, 9], dz: 4, s: [1.2, 1.8], plain: true });
    line([...CONES, 'cone_small', 'cone_small'], at('bacalar', 0.06), at('bacalar', 0.97), 12.5, { gap: [3.5, 9], rot: 40, dz: 1.8, s: [0.8, 1.1] }); line([...GROUPS, ...CONES], at('kalkis', 0.6), at('magara', 0.25), 30, { gap: [4, 12], dz: 5, s: [0.9, 1.3], plain: true });
    // 3  the cave hotel: the lane runs over its terraces
    const D = [...objects('tuff_terrace_12'), ...objects('tuff_terrace_8')].sort((a, b) => a.x - b.x), h0 = D[0]?.x ?? at('magara', 0.2), h1 = D.length ? D[D.length - 1].solid : at('magara', 0.6), top = (x) => { const o = D.find((q) => x < q.solid + 2) || D[D.length - 1]; return o ? o.y : w.H(x, -5); };
    line(HOUSES, at('magara', 0.0) + 1, h0 - 7, -6.05, { gap: [0, 0.4], rot: 0, s: [1, 1], dz: 0 }); if (K.has('cave_hotel')) set('cave_hotel', h0 + 1.5, -6.1, { y: top(h0 + 8) - 0.1 }); const he = h0 + 2 + (K.get('cave_hotel')?.box.max.x ?? 0); line(HOUSES, he, h1 + 1, -6.1, { gap: [0, 0.3], rot: 0, s: [1, 1], dz: 0, y: top((he + h1) / 2) - 0.1 });
    line(HOUSES, h1 + 4, at('magara', 0.86), -6.05, { gap: [0, 1.6], rot: 0, s: [1, 1], dz: 0 }); line(['cone_house_b', 'cone_house_a', ...CONES], h0 - 14, at('magara', 0.95), -21, { gap: [1, 5], dz: 2, s: [1, 1.35], dy: 1 }); line([...GROUPS, ...CONES], h0 - 20, at('tunel', 0.1), -36, { gap: [2, 8], dz: 3, s: [1.2, 1.7], plain: true });
    line(['cone_house_b', ...CONES, 'cone_house_a'], h0 - 8, at('magara', 0.96), 15, { gap: [3, 9], rot: 20, dz: 2, s: [0.9, 1.1] });
    for (const [n, dx, z] of [['floor_table', 5.4, -5.35], ['carpet_rack', 10.2, -5.5], ['rock_oven', 15.4, -5.6], ['lantern_post', 20, -5.2]]) set(n, h1 + dx, z, { dy: 0 });
    w.across(['laundry_cross', 'bulbs_cross', 'garland_cross'], { step: 1e6 }); for (const [n, x] of [['bulbs_cross', at('magara', 0.06)], ['laundry_cross', at('magara', 0.74)], ['bulbs_cross', at('magara', 0.85)]]) if (K.has(n)) w.put(n, { x, z: 0 });
    // 4  the tunnel, and what one sees when it opens
    if (tun) { const s = steep(tun.x + tun.len / 2), n = Math.max(1, Math.round(tun.len / 14)); for (let i = 0; i < n; i++) { const x = tun.x + i * 14; for (const k of ['tuff_tunnel_14', 'tuff_tunnel_14_r']) { const e = w.put(k, { x, y: w.H(x, 0), z: 0, slope: s, order: 1 }); if (e && k.endsWith('_r')) e.low = true; } } keep(tun.x - 1, tun.x + tun.len + 1, -11, 7.5); line(['rock_wall_a', 'rock_wall_b'], at('magara', 0.87), tun.x - 0.5, -5.9, { gap: [-0.4, 0], rot: 4, s: [1, 1.1], dz: 0.2 }); line(['rock_wall_a', 'rock_wall_b'], tun.x - 6, tun.x + tun.len + 2, -13, { gap: [-0.5, 0], rot: 0, s: [1.2, 1.35], dz: 0.5, dy: 3 }); }
    set('cone_small', (tun?.x ?? 220) - 7, 6.8, { rot: 60, scale: 1.2 }); set('basalt_block', (tun?.x ?? 220) - 3.4, 3.2, { rot: 30 }); set('signpost_tuff', (tun?.x ?? 220) - 9.5, -5.5); line(['cone_b', 'cone_c'], sun + 6, at('tunel', 1), -8.5, { gap: [5, 11], s: [0.9, 1.1] }); line(GROUPS, sun + 2, at('guvercin', 0.3), -24, { gap: [3, 7], dz: 2, s: [1, 1.4] });
    // 5  the pigeon cliffs
    const p0 = at('guvercin', 0.02), P = K.get('pigeon_cliff'), pw = P ? P.box.max.x - P.box.min.x : 14; let px = p0; for (const n of ['pigeon_cliff', 'rock_wall_b', 'pigeon_cliff', 'rock_wall_a', 'pigeon_cliff']) { const m = K.get(n); if (!m) continue; set(n, px - m.box.min.x, -5.95 - (n[0] === 'r' ? 0.4 : 0), { rot: n[0] === 'r' ? 0 : (r() - 0.5) * 5, tint: pick(WARM) }); px += m.box.max.x - m.box.min.x - 0.3; } line(CONES, px + 1, at('guvercin', 1), -7.4, { gap: [1, 4] });
    line([...GROUPS, ...CONES], p0 - 6, at('testi', 0.1), -19, { gap: [1, 5], dz: 2, s: [1.1, 1.5], dy: 1 }); line([...CONES, 'cone_small'], sun + 20, at('guvercin', 0.98), 17, { gap: [6, 15], rot: 40, dz: 3, s: [0.9, 1.2] }); new Flock(w, { x: p0 + pw * 1.9, y: w.H(p0 + pw * 1.9, 0) + 6.5, z: -6, at: p0 + pw * 0.3 });
    // 6  the potters' yard
    const jump = (n) => T.features.find((f) => f.kind && f.lipX > zone(n).x0 && f.lipX < zone(n).x1)?.lipX, l6 = jump('testi') ?? at('testi', 0.5); set('pottery_stand', l6 - 22, -6.0); set('pot_tree', l6 - 16.5, -6.6); set('big_jars', l6 - 12.6, -5.7); set('pottery_stand', l6 + 13, -6.2); set('rock_oven', l6 + 18, -6.0); set('carpet_rack', l6 + 22.5, -6.0); set('pot_tree', l6 + 9, 6.4, { rot: 40 }); set('big_jars', l6 - 19, 3.5, { rot: 180 }); set('ox_cart', l6 - 25, 6.2, { rot: 150 });
    line(['cave_house_c', 'cave_house_e', 'cave_house_a'], at('testi', 0.02), l6 - 1, -9.6, { gap: [0.5, 3], rot: 2, s: [1, 1], dz: 0.4, dy: 0.5 }); line(['cave_house_d', 'cone_house_b', 'cave_house_b'], l6 + 5, at('testi', 0.92), -9.8, { gap: [1, 4], rot: 4, s: [1, 1], dz: 0.5, dy: 0.5 }); line([...CONES, ...GROUPS], at('testi', -0.05), at('testi', 1.1), -26, { gap: [2, 8], dz: 3, s: [1.1, 1.5], plain: true }); line(CONES, at('testi', 0.05), at('testi', 1), 21, { gap: [8, 18], rot: 40, dz: 3 });
    if (K.has('bunting_cross')) w.put('bunting_cross', { x: at('testi', 0.10), z: 0 });
    // 7  the vineyard: rows along the lane, apricot trees above them, crates at the border
    const v0 = at('bag', 0.06), v1 = at('balon', 0.12), V = K.get('vine_row'); if (V) { for (const z of [-6.9, -9.2, -11.6, -14.2, -17.0, 4.4, 6.9, 9.6, 12.6, 16]) for (let x = v0 + (Math.abs(z) * 7 % 3); x < v1; x += 3) { if (!ok(x + 1.5, z) || noise2(x / 7, z, 41) > 0.42) continue; const e = w.put('vine_row', { x, z, slope: (w.H(x + 3, z) - w.H(x, z)) / 3, dy: -0.04, tint: pick(WARM), order: 5 }); if (e && Math.abs(z) > 10) e.plain = true; } }
    set('grape_crates', at('bag', 0.16), -5.5); set('grape_crates', at('bag', 0.72), -5.5, { rot: 8 }); set('pumpkins', at('bag', 0.38), -5.6); set('ox_cart', at('bag', 0.50), -6.6, { rot: 10 }); set('pumpkins', at('bag', 0.86), 3.3, { rot: 170 });
    // 8  the take-off to the balloons, 9  the last leap and the arrival
    const l8 = jump('balon') ?? at('balon', 0.4), l9 = jump('vadi') ?? at('vadi', 0.3), F = T.finishX; set('balloon_basket', l8 - 17, -6.8, { rot: -14 }); set('sightseer_group', l8 + 8, -6.0); set('sightseer_group', l8 + 24, -6.2); set('lantern_post', l8 - 9.5, -5.2); set('lantern_post', l8 + 14, -5.2); set('cone_house_a', l8 + 29, -8.2); set('pot_tree', l9 - 20, -6.6); set('eye_tree', l9 + 26, -6.4); set('floor_table', F - 12, -5.6); set('balloon_basket', F + 22, -7.0, { rot: 10 }); set('balloon_lying', F + 48, -13, { rot: 5 }); set('carpet_rack', F - 18, -5.7);
    line(CONES, l8 + 2, l9 - 8, -13, { gap: [6, 15], dz: 1.5 }); line(GROUPS, l8 - 20, F + 10, -27, { gap: [5, 15], dz: 3, s: [1, 1.5], plain: true }); line(CONES, l9 + 6, F - 16, -8.6, { gap: [4, 10] }); line([...CONES, 'cone_small'], l8 + 34, F + 60, 24, { gap: [10, 24], rot: 40, dz: 5 }); line(['rock_wall_b', 'rock_wall_a'], l9 + 0.5, l9 + 13, -6.2, { gap: [-0.3, 0], rot: 0, s: [1, 1], dz: 0 });
    for (let x = l8 - 30; x < l8 - 7; x += 3) set('rope_fence', x, 2.62, { slope: steep(x + 1.5) }); for (let x = F - 30; x < F + 30; x += 3) set('rope_fence', x, 2.62, { slope: steep(x + 1.5) });

    // --- start, check points, finish, people ---
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: F, order: 2 }); const deckAt = (x) => (T.objects || []).some((o) => o.solid && x > o.x - 5 && x < o.solid + 5); for (const c of T.checkpoints) { w.put('checkpoint_gate', { x: c.x, order: 2 }); if (!deckAt(c.x) && !(tun && Math.abs(c.x - tun.x) < 14)) w.crowd(c.x + 0.8, c.x + 5.5, { z: -5.7, dy: 0 }); }
    for (const f of T.features) if (f.kind === 'gap' || f.kind === 'table') { w.crowd(f.lipX - 8.5, f.lipX - 0.4, { z: -5.75, dy: 0 }); if (f.lipX < l8 - 1 || f.lipX > l8 + 1) w.crowd(f.lipX - 8, f.lipX - 1.5, { z: 3.4, dy: 0, near: true, thin: 1.5 }); } w.crowd(l8 + 14, l8 + 23, { z: -5.8, dy: 0 }); w.crowd(F + 0.3, F + 21, { z: -5.75, dy: 0 }); w.crowd(F + 2, F + 16, { z: 3.4, dy: 0, near: true, thin: 1.8 });
    for (let i = 0; i < 9; i++) w.put(pick(has('crowd_barrier', 'crowd_barrier_b')), { x: F + 1.5 + i * 2.6, z: -4.75, slope: 0 });

    // --- plants and stones: loose grids with jitter ---
    const GRASS = has('grass_dry_a', 'grass_dry_b'), DRY = ['#ffffff', '#fff2d6', '#f3e6c8', '#ffe9cf'], X0 = T.x0 - 20, L = [-4.75, -9.5], R = [2.4, 8];
    const strew = (names, dx, zs, f = () => 1, o = {}) => { if (names.length) for (let x = X0; x < F + (o.end ?? 90); x += dx) for (const [z0, z1] of zs) { const X = x + (r() - 0.5) * dx, z = lerp(z0, z1, r() ** 1.3), [op, b] = way(X); if (r() > f(op, b, z, X) || !ok(X, z, o.m || 0)) continue; w.put(pick(names), { x: X, z, dy: o.dy ?? -0.03, rot: r() * 6.28, scale: (o.s || 0.8) + (o.v ?? 0.5) * r(), tint: pick(DRY), order: 4 }); } };
    const tree = (n, x, z, s = 1) => { if (!K.has(n) || !ok(x, z, 1.2)) return; const e = w.put(n, { x, z, dy: -0.1, rot: r() * 6.28, scale: s * (0.85 + 0.35 * r()), tint: pick(DRY), order: z < 0 ? 6 : 4 }); if (e && Math.abs(z) > 14) e.plain = true; };
    for (let x = v0 - 4; x < v1 + 6; x += 5.2) { tree('apricot_tree', x + r() * 2, -20.5 + r() * 2); if (r() < 0.8) tree('apricot_tree', x + 2 + r() * 2, -26 + r() * 3); tree('poplar', x + r() * 2, -33 + r() * 3, 1.1); if (r() < 0.75) tree('apricot_tree', x + r() * 3, 20 + r() * 3); if (r() < 0.8) tree('poplar', x + r() * 3, 27 + r() * 4); }
    for (const [n, f, z, k] of [['poplar', 0.94, -13, 5], ['poplar', 0.06, 12, 4]]) for (let i = 0; i < k; i++) tree(n, at('testi', f) + i * 2.6, z + (r() - 0.5) * 1.5, 1.05); for (const [q, f, z] of [['kalkis', 0.92, -14], ['testi', 0.4, 9], ['balon', 0.1, -11], ['balon', 0.86, -10], ['vadi', 0.62, -12], ['vadi', 0.85, 8], ['guvercin', 0.9, 7]]) tree('apricot_tree', at(q, f), z); for (const [q, f, z] of [['bacalar', 0.12, 6.5], ['guvercin', 0.1, 8], ['vadi', 0.5, 7], ['magara', 0.8, 7]]) tree('wild_pear', at(q, f), z);
    strew(GRASS, 1.25, [[-3.8, -4.55], [1.45, 2.1]], (o, b) => 0.5 - 0.25 * b, { s: 0.38, v: 0.35 }); strew(GRASS, 0.8, [[-4.7, -5.6], [2.2, 3.1]], (o, b) => 0.75 - 0.3 * b, { s: 0.55 }); strew(GRASS, 1.1, [L, R], (o, b) => 0.75 - 0.45 * b); strew(has('thistle'), 3.4, [L, R], (o, b) => 0.5 - 0.2 * b, { s: 0.7 }); strew(has('dry_bush_a', 'dry_bush_b'), 4.4, [[-5.3, -15], [3.0, 14]], () => 0.62, { s: 0.7, v: 0.7 });
    strew(has('tuff_stones_b'), 5.5, [[-4.9, -8], [2.6, 7]], (o, b) => 0.35 + 0.4 * b, { s: 0.6 }); strew(has('tuff_stones_a'), 13, [[-5.8, -11], [3.6, 11]], (o, b) => 0.3 + 0.5 * b, { s: 0.7, dy: -0.1 }); strew(has('basalt_block'), 34, [[-6.4, -14], [4.5, 13]], () => 0.7, { s: 0.7, dy: -0.15 }); strew(has('cone_small'), 26, [[-7, -13]], (o, b, z, x) => (x > v0 - 10 && x < v1 ? 0 : 0.5 * b + 0.1), { s: 0.8, m: 2 });
    { const q = rng(1414), n = GRASS[GRASS.length - 1]; for (let x = X0; n && x < F + 60; x += 0.55) for (const [z0, z1] of [[1.95, 2.45], [-4.45, -4.95]]) { const X = x + (q() - 0.5) * 0.55, z = lerp(z0, z1, q()); if (q() < 0.42 && ok(X, z) && !(X > cave[0] && X < cave[1])) w.put(n, { x: X, z, dy: -0.03, rot: q() * 6.28, scale: 0.30 + 0.32 * q(), order: 4 }); } }          // tufts right on the border; numbers of their own, so that everything else stays where the light was computed
    g.shade({ trees: /^(poplar|apricot|wild_pear|pot_tree|eye_tree|cone_)/, plants: /^(grass_dry|thistle|dry_bush|vine_row)/ });
    for (const [m, l] of w.placer.lists) if (m.h > 0.9) for (const e of l) if (e.z > 3) e.front = true;                      // would stand between the rider and the camera that looks from the side

    // --- the air: balloons as they are seen from the trail, the great rock at the end of the valley, mist in the hollows ---
    const end = F + 250, a = (n, atX, d, az, el, o = {}) => ({ model: 'balloon_' + n, at: atX, d, az, el, ...o }), xb = zone('bacalar').x0, xm = zone('magara').x0, xg = zone('guvercin').x0, xt = zone('testi').x0, xv = zone('bag').x0, xs = l8;
    this.air = new Balloons(w, [
      a('a', 0, 96, -9, 4.4, { rise: 0.06 }), a('c', 0, 185, 4.6, 5.0, { rise: 0.02 }), a('b', 0, 290, -1.6, 0.6), a('d', 0, 400, 9, 2.2),
      a('b', xb + 10, 140, 3.5, 5.5, { follow: 0.35 }), a('d', xb + 40, 210, -4.5, 3.8, { follow: 0.25 }), a('a', xm, 190, 6, 4.0, { follow: 0.2 }),
      a('c', sun - 24, 150, 1.4, 2.6, { fire: 1.4 }), a('a', sun, 255, -6.2, 1.6), a('b', sun, 330, 7.4, -1.8), a('d', sun, 96, 11.5, -5.5, { rise: 0.16, fire: 1 }), a('b', sun, 430, -1.6, 4.6),
      a('a', xg + 30, 160, -4.5, 6.2, { follow: 0.3 }), a('c', xt, 250, 6.5, 4.6, { follow: 0.3 }), a('d', xt + 10, 330, -7, 2.4, { follow: 0.2 }),
      a('b', xv + 10, 280, -6.4, 4.2, { follow: 0.1 }), a('a', xv + 20, 370, 7.2, 5.4), a('c', xs - 10, 120, -11, 5, { rise: 0.05, fire: 1 }), a('d', xs, 190, 4.4, 6.4), a('b', l9 - 20, 210, -5.2, 5, { rise: 0.02 }), a('a', l9, 310, 5.8, 3.4), a('c', l9 + 20, 420, -1, 7),
      a('d', F - 40, 120, 9, 4, { rise: 0.05, fire: 1 }), a('a', F - 20, 170, -8, 6),
      { model: 'castle_rock', x: end - 45, y: w.H(end, 0) - 6, z: 6, still: true },
      { model: 'ridge_far', x: end - 40, y: w.H(end, 0) - 34, z: -150, still: true, rot: 8 }, { model: 'ridge_far', x: end - 120, y: w.H(end, 0) - 44, z: 170, still: true, rot: -10 },
    ]);
    const fogs = []; for (const [x, z, k] of [[xb + 60, 26, 0.5], [xm + 60, 34, 0.5], [sun + 60, 22, 0.55], [sun + 110, 48, 0.6], [sun + 130, -34, 0.4], [xt + 40, 40, 0.5], [xv + 60, 44, 0.55], [l8 + 60, 30, 0.6], [l9 + 90, 36, 0.6], [F + 110, 10, 0.6], [F + 150, -46, 0.5], [F + 170, 60, 0.6]]) fogs.push([x, w.H(x, z) + 4, z, 70, 13, k]); mist(w, fogs);
  },
};
