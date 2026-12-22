// Galata at night: dark cobbles, warm windows, lamps, neon and the roofs above the lanes. (Drawing: city.js; light: looks.json)
import { halos } from '../halos.js';
const HOUSES = ['galata_a', 'galata_b', 'galata_c', 'galata_d'], LOW = ['house_a_night', 'house_b_night', 'galata_d'], WALL = ['#ffffff', '#e6e2f2', '#f4e3d6', '#dfe8ee', '#f0dcdc'];
const YARD = { z0: -25, z1: -6.4, h: 0.13, tile: 'darkslab', yard: true, tint: '#8e8ea0' };
const lanes = (tile) => [YARD, { z0: -6.4, z1: -4.62, h: 0.13, tile: 'darkslab' }, { z0: -4.62, z1: -4.42, h: 0.13, tile: 'kerb', face: { tile: 'kerb', h: 0.13 } }, { z0: -4.42, z1: 1.78, tile, feet: true }, { z0: 1.78, z1: 2.1, h: 0.015, tile: 'kerb' }];
const front = { tile: 'stonewall', edgeTile: 'kerb', edge: 0.26, h: 0.015, z: 2.1, deep: 24 };
const SEC = { lane: { lanes: lanes('cobble'), front, wall: 'stonewall', riser: 'kerb' }, step: { lanes: [YARD, { z0: -6.4, z1: 2.1, tile: 'darkstep', feet: true }], front: { ...front, edge: 0.17, h: 0 }, wall: 'stonewall', riser: 'kerb', stepTile: 'darkstep' } };
export default {
  id: 'galata', kind: 'city', near: 17, err: 0.12, cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'istanbul', surface: 'cobble', tiles: ['cobble', 'darkslab', 'darkstep', 'kerb', 'stonewall'], kits: ['crowd_galata', 'galata', 'street_istanbul'],
  street: { section: (surf, x, g) => (g.step ? SEC.step : SEC.lane) }, wind: { x: 1, z: 0.3, strength: 0.5 }, grade: { bloom: 0.6, threshold: 0.8, vignette: 0.25 }, skyArea: [-36, 124, -28, 52],
  smash: { crate: { props: ['crate_orange', 'crate_tomato', 'crate_lemon', 'hay_bale'], name: 'Kasa' } },
  build(w) {
    const T = w.track, r = () => w.r(), any = (...n) => n.filter((k) => w.kits.has(k)), roofs = (T.objects || []).filter((o) => o.solid), on = (q, a = 5) => roofs.some((o) => q > o.x - a && q < o.solid + a);
    // houses behind the lane; behind the roofs the row stands further back, so that the roof props have the sky or a wall behind them
    let x = T.x0 + 2; while (x < T.finishX + 44) { const over = on(x + 4, 2), n = over ? 9 : 20 + r() * 16; let e = x + 7; while (e < x + n && on(e + 4, 2) === over) e += 3; w.row(x, Math.max(e, x + 7), { list: HOUSES, tints: WALL, z: over ? -9.4 : -6, step: over ? -3 : 0 }); x = Math.max(w.rowEnd, x + 5) + (r() < 0.25 ? 1.6 : 0); }
    for (const e of w.row(T.x0 - 20, T.finishX + 90, { list: HOUSES, tints: WALL, z: -27, step: 2 })) e.plain = true; for (let q = T.x0 - 10, k = 0; q < T.finishX + 130; q += 46, k++) w.put(k % 2 ? 'city_far_b' : 'city_far_a', { x: q, z: -46, dy: -4, order: 7 });
    w.put('tower_galata', { x: T.startX + 74, z: -34, dy: -2, order: 7 }); w.put('mosque_far', { x: T.finishX + 120, z: -96, dy: -16, order: 8 });
    w.lower([[13.6, -4.4], [27, -10]], { list: LOW, tints: WALL });
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: T.finishX, order: 2 }); for (const c of T.checkpoints) { w.put('checkpoint_gate', { x: c.x, order: 2 }); if (!on(c.x)) w.crowd(c.x + 0.8, c.x + 6.5); }
    for (const f of T.features) { if (f.kind !== 'gap' || on(f.lipX)) continue; const u = f.lipX - 6.5; w.put('board_jump', { x: u - 2, z: -4.7, dy: 0.13 }); for (let i = 0; i < 3; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: u + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(u - 1.2, u + 6.4); }
    for (let i = 0; i < 9; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: T.finishX + 1.5 + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(T.finishX + 0.3, T.finishX + 23.6);
    const free = []; for (const f of T.features) if (f.type === 'stairs' || f.kind) free.push([(f.x0 ?? f.lipX) - 6, (f.x1 ?? f.lipX) + 4]); const busy = (q) => on(q) || free.some(([a, b]) => q > a && q < b);
    const small = any('cafe_set', 'bench_iron', 'scooter', 'bicycle_city', 'letter_box', 'hydrant', 'chestnut_cart', 'simit_cart', 'notice_board', 'trash_bags', 'cat_house', 'book_boxes', 'moped_crate', 'flower_stand', 'bicycle_old'); let last = '';
    for (let q = T.x0 + 9; q < T.finishX + 34; q += 4.6 + r() * 4) { if (busy(q)) continue; const list = small.filter((n) => n !== last), n = list[Math.floor(r() * list.length)]; last = n; w.put(n, { x: q, z: -5.4, dy: 0.13 }); }
    w.parked(['car_taxi', 'car_city', 'moped_crate', 'car_saloon'], { step: 32, busy }); w.across(['bulbs_cross', 'garland_cross', 'laundry_cross'], { step: 34, busy });
    w.every(T.x0 + 5, T.finishX + 40, 13, 'lamp_double', (q) => (on(q, 1) ? null : { z: -4.95, dy: 0.13 }));
    w.every(T.x0 + 11.5, T.finishX + 40, 13, 'lamp_double', (q) => (on(q, 1) || free.some(([a, b]) => q > a + 5 && q < b - 3) ? null : { z: 1.95, y: w.H(q, 0), order: 1 }));
    for (let q = T.x0 + 22; q < T.finishX; q += 30 + r() * 18) if (!on(q, 9)) w.put('string_lights', { x: q, z: -3.6, dy: 4.2 });
    halos(w);
  },
};
