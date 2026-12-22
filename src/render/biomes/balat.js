// Balat: steep streets with coloured houses, late morning sun. (Drawing: city.js; light: looks.json)
const PAINT = ['#f2c9b0', '#e8a08c', '#f1d58f', '#bcd6c2', '#9fc3d6', '#e6e0d2', '#d9b6c6', '#c9d38f', '#f0b578', '#b9c6e2'];
const FRONT = ['house_a', 'house_b', 'house_c', 'house_d', 'house_e', 'house_f', 'house_g', 'cafe', 'antiques', 'barber'], BACK = ['house_a', 'house_d', 'house_e', 'house_g'];
const YARD = { z0: -25, z1: -6.4, h: 0.13, tile: 'slab', yard: true, tint: '#d8d0c0' };
const lanes = (lane, feet = true) => [YARD, { z0: -6.4, z1: -4.62, h: 0.13, tile: 'slab' }, { z0: -4.62, z1: -4.42, h: 0.13, tile: 'kerb', face: { tile: 'kerb', h: 0.13 } }, { z0: -4.42, z1: 1.78, tile: lane, feet }, { z0: 1.78, z1: 2.1, h: 0.015, tile: 'kerb' }];
const front = { tile: 'stonewall', edgeTile: 'kerb', edge: 0.26, h: 0.015, z: 2.1, deep: 24 };
const SECTION = {
  cobble: { lanes: lanes('cobble'), front, wall: 'stonewall', riser: 'kerb' }, asphalt: { lanes: lanes('asphalt'), front: { ...front, tile: 'render' }, wall: 'stonewall', riser: 'kerb' },
  step: { lanes: [YARD, { z0: -6.4, z1: 2.1, tile: 'step', feet: true }], front: { ...front, edge: 0.17, h: 0 }, wall: 'stonewall', riser: 'kerb', stepTile: 'step' },
};
export default {
  id: 'balat', kind: 'city', cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'balat', surface: 'cobble', tiles: ['cobble', 'slab', 'step', 'kerb', 'stonewall', 'render', 'asphalt'], kits: ['balat', 'street_balat'],
  street: { section: (surf, x, g) => (g.step ? SECTION.step : SECTION[surf] || SECTION.cobble) }, wind: { x: 1, z: 0.3, strength: 0.8 }, grade: { bloom: 0.35 },
  skyArea: [-36, 124, -28, 52],
  smash: { crate: { props: ['crate_orange', 'crate_tomato', 'crate_lemon', 'hay_bale'], name: 'Kasa' }, pot: { props: ['planter_geranium', 'planter_lavender'], name: 'Saksı' } },
  build(w) {
    const T = w.track, r = () => w.r(), any = (...n) => n.filter((k) => w.kits.has(k)); let x = T.x0 + 2;
    // houses in rows with gaps, where the view opens and side walls show
    while (x < T.finishX + 40) { const n = 22 + r() * 18; w.row(x, x + n, { list: FRONT, tints: PAINT }); const gap = r() < 0.62 ? 7 + r() * 6 : 0; if (gap > 4) w.put(any('tree_plane', 'tree_fig', 'tree_a', 'cypress'), { x: w.rowEnd + gap / 2, z: -8.2, y: T.street(w.rowEnd + gap / 2) }); x = w.rowEnd + gap; }
    for (const e of w.row(T.x0 - 20, T.finishX + 90, { list: BACK, tints: PAINT, z: -25, step: -3.6 })) e.plain = true;
    // the lower quarter on the right: seen from above, only by the camera behind the rider (z of the fronts, metres below the street)
    w.lower([[13.6, -4.4], [27, -10]], { list: BACK, tints: PAINT });
    // race dressing
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: T.finishX, order: 2 }); for (const c of T.checkpoints) w.put('checkpoint_gate', { x: c.x, order: 2 });
    for (const f of T.features) { if (f.kind !== 'gap' && f.kind !== 'drop') continue; const u = f.lipX - (f.kind === 'gap' ? 6.5 : 5); w.put('board_jump', { x: u - 2, z: -4.7, dy: 0.13 }); for (let i = 0; i < 3; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: u + i * 2.6, z: -4.62, dy: 0.13 }); if (f.gap > 5) w.put(any('hay_stack', 'tyre_wall'), { x: f.x1 + 3.5, z: -4.9, dy: 0.13 }); }
    for (let i = 0; i < 9; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: T.finishX + 1.5 + i * 2.6, z: -4.62, dy: 0.13 });
    // street furniture: lamps in a steady rhythm, everything else loosely in between
    const free = []; w.every(T.x0 + 5, T.finishX + 40, 15, 'lamp_double', () => ({ z: -4.95, dy: 0.13 })); for (const f of T.features) if (f.type === 'stairs' || f.kind) free.push([(f.x0 ?? f.lipX) - 7, (f.x1 ?? f.lipX) + 5]);
    const clear = (q, m = 0) => !free.some(([a, b]) => q > a - m && q < b + m), pick = (list, last) => { const l = list.filter((n) => n !== last); return l[Math.floor(r() * l.length)]; };
    const small = any('bench_iron', 'bench_blue', 'cafe_set', 'stools_tavla', 'letter_box', 'hydrant', 'planter_geranium', 'planter_lavender', 'planter_olive', 'scooter', 'cat_house', 'veg_stack', 'simit_cart', 'chestnut_cart', 'bicycle_city', 'bicycle_old', 'flower_stand', 'book_boxes', 'cobbler_box', 'moped_crate', 'broom_bucket', 'gas_bottles', 'trash_bags', 'notice_board'); let last = '';
    for (let q = T.x0 + 9; q < T.finishX + 34; q += 3.2 + r() * 3.6) { if (Math.abs((q - T.x0 - 5) % 15) < 1.2 || !clear(q)) continue; last = pick(small, last); w.put(last, { x: q, z: -5.35 + r() * 0.2, dy: 0.13 }); }
    // parked cars half on the pavement, where the street is even and no jump is near
    const cars = any('car_city', 'car_saloon', 'car_taxi', 'minibus', 'pickup_loaded', 'van_delivery', 'hand_cart'); let car = ''; for (let q = T.x0 + 22; q < T.finishX - 6; q += 24 + r() * 26) if (clear(q, 5)) { car = pick(cars, car); w.put(car, { x: q, z: car === 'hand_cart' ? -4.9 : -5.0, dy: car === 'hand_cart' ? 0.13 : 0.1, slope: (w.H(q + 1.6, -5) - w.H(q - 1.6, -5)) / 3.2, rot: r() < 0.5 ? Math.PI : 0 }); }
    // washing and garlands from house to house, high above the rider
    const over = any('laundry_cross', 'garland_cross', 'bulbs_cross', 'bunting_cross'); let o = ''; for (let q = T.x0 + 30; q < T.finishX; q += 30 + r() * 26) if (clear(q, 3)) { o = pick(over, o); w.put(o, { x: q, z: 0 }); }
  },
};
