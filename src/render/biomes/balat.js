// Balat: steep streets with coloured houses, late morning sun. (Drawing: city.js; light: looks.json)
const PAINT = ['#e9a97f', '#d97b66', '#edc068', '#8fbfa6', '#6fa9c9', '#efe2c6', '#c98ba6', '#b5c172', '#e8955a', '#8fa3d1'];
const FRONT = ['house_a', 'house_b', 'house_c', 'house_d', 'house_e', 'house_f', 'house_g', 'cafe', 'antiques', 'barber'], BACK = ['house_a', 'house_d', 'house_e', 'house_g'];
// What reaches out from the houses as far as a lamp post stands: awnings, boxes of fruit, balconies, the tables of the cafe. Metres from the left edge of the house, from … to; first for posts at the
// kerb (z -4.7), then for those behind the barriers of a jump (-4.95)
const OUT = { house_b: [[0, 4.8], [0, 4.8]], house_c: [[], [0, 2.9]], house_d: [[1.9, 6.5], [1.9, 6.5]], house_f: [[], [0.1, 3.2]], cafe: [[0, 7.5], [0, 7.5]], antiques: [[0, 4.6], [0, 4.6]], barber: [[3.1, 4.5], [2.1, 4.5]] };
const LIME = ['#c6a590', '#b4857b', '#c4ad80', '#93ab9e', '#7e9bab', '#d2c8b2', '#b1929f', '#9fa57e', '#bc9375', '#96a1b8'];      // the same colours after thirty summers: walls of the lower quarter (as many as in PAINT: the places are drawn from the same row of numbers)
const LOW = ['low_a', 'low_d', 'low_e', 'low_g'];      // the lower quarter: small houses made to be looked down on (as wide as those of BACK, in the same order: the light on the ground was baked for these places)
const YARD = { z0: -25, z1: -6.4, h: 0.13, tile: 'slab', wall: 'slab', yard: true, tint: '#d8d0c0' };
const GROUND = [[2, 14.5, -6], [14.5, 46, -12.5]].map(([z0, z1, h]) => ({ z0, z1, h, tile: 'slab', wall: 'slab', yard: true, tint: '#d8d0c0' }));   // gardens and courts of the lower quarter, below the wall
const lanes = (lane, feet = true) => [YARD, { z0: -6.4, z1: -4.62, h: 0.13, tile: 'slab' }, { z0: -4.62, z1: -4.42, h: 0.13, tile: 'kerb', face: { tile: 'kerb', h: 0.13 } }, { z0: -4.42, z1: 1.78, tile: lane, feet }, { z0: 1.78, z1: 2.1, h0: 0 /* (leans: through a step of 15 mm one saw the gardens below as a bright line) */, h: 0.015, tile: 'kerb' }, ...GROUND];
const front = { tile: 'stonewall', edgeTile: 'kerb', edge: 0.26, h: 0.015, z: 2.1, deep: 6.5 };
const SECTION = {
  cobble: { lanes: lanes('cobble'), front, wall: 'stonewall', riser: 'kerb' }, asphalt: { lanes: lanes('asphalt'), front, wall: 'stonewall', riser: 'kerb' },
  step: { lanes: [YARD, { z0: -6.4, z1: 2.1, tile: 'step', feet: true }, ...GROUND], front: { ...front, edge: 0.17, h: 0 }, wall: 'stonewall', riser: 'kerb', stepTile: 'step' },
};
export default {
  id: 'balat', kind: 'city', yards: 130, deep: 320, cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'balat', surface: 'cobble', tiles: ['cobble', 'slab', 'step', 'kerb', 'stonewall', 'asphalt'], kits: ['crowd_balat', 'balat', 'street_balat'],
  street: { joint: { tile: 'kerb', z0: -4.42, z1: 1.78, w: 0.32, v: 1.78 }, section: (surf, x, g) => (g.step ? SECTION.step : SECTION[surf] || SECTION.cobble) }, wind: { x: 1, z: 0.3, strength: 0.8 }, rain: { at: [[2, 0.5], [40, 0.42], [80, 0.2], [112, 0]], drip: 1 }, wet: { share: 0.17, damp: 0.62, seed: 1 }, grade: { bloom: 0.35 },
  skyArea: [-36, 124, -28, 52],
  coarse: { house: 0.09 },      // from 20 m on corners may lie so far (m) from where they were
  smash: { crate: { props: ['crate_orange', 'crate_tomato', 'crate_lemon', 'hay_bale'], name: 'Kasa' }, pot: { props: ['planter_geranium', 'planter_lavender'], name: 'Saksı' } },
  build(w) {
    const { paint: PT = PAINT, front: FR = FRONT } = w.biome.alt || {}, T = w.track, r = () => w.r(), any = (...n) => n.filter((k) => w.kits.has(k)); let x = T.x0 + 2;
    // where somebody runs behind the rider the mirror is on and needs the drawing: only two kinds of things at the kerb and half as many, no garden walls, no parked cars
    let calm = 0; const chased = (q) => (T.hunts || []).some((h) => q > h.x - 5 && q < h.x1 + 50);
    // small things are left out where they would be less than about eleven points high (metres from the camera), and all of them are drawn together (light)
    for (const [n, d] of [['hydrant', 50], ['cat_house', 55], ['trash_bags', 55], ['broom_bucket', 50], ['gas_bottles', 55], ['cobbler_box', 50], ['crate_', 60], ['planter_', 70], ['bench_', 62], ['book_boxes', 65], ['cafe_set', 70], ['stools_tavla', 60], ['bicycle_', 70], ['letter_box', 75], ['scooter', 75], ['moped_crate', 80], ['flower_stand', 90], ['notice_board', 95], ['veg_stack', 80], ['chestnut_cart', 105], ['simit_cart', 105]]) for (const k of w.kits.like(n)) Object.assign(w.kits.get(k), { until: d, light: true });
    // … and not in the mirror, a picture as wide as two fingers
    for (const n of w.kits.like('planter_', 'garden_wall', 'laundry_cross', 'garland_cross', 'bulbs_cross', 'bunting_cross', 'edge_', 'hay_', 'board_jump', 'trash_bags', 'broom_bucket')) w.kits.get(n).unseen = true;
    // houses in rows with gaps, where the view opens and side walls show
    while (x < T.finishX + 40) { const n = 22 + r() * 18; w.row(x, x + n, { list: FR, tints: PT }); const gap = r() < 0.62 ? 7 + r() * 6 : 0; if (gap > 4 && !chased(w.rowEnd + gap)) w.fence(w.rowEnd, w.rowEnd + gap, ['garden_wall_a'], { tints: PT }); if (gap > 4) w.put(any('tree_plane', 'tree_fig', 'tree_a', 'cypress'), { x: w.rowEnd + gap / 2, z: -8.2, y: T.street(w.rowEnd + gap / 2) }); x = w.rowEnd + gap; }
    for (const e of w.row(T.x0 - 20, T.finishX + 90, { list: BACK, tints: PT, z: -25, step: -3.6 })) { e.plain = e.flat = true; if (e.x1 > w.groundEnd + 1) e.on = false; }
    w.closing(x, { list: FR, tints: PT, trees: ['tree_plane', 'tree_fig'], wall: 'stair_wall', across: [['cafe', -6.2, 0.02], ['house_a', 1.95, -5.9], ['house_e', 8.25, -8.6], ['house_g', 15.3, -11.5], ['house_a', 21.1, -14]] });
    // the lower quarter on the right: seen from above, only by the camera behind the rider (z of the fronts, metres below the street)
    w.lower([[13.6, -4.4], [27, -10]], { ground: [-6, -12.5], yard: false, green: ['tree_fig', 'tree_plane'], list: w.kits.has('low_a') ? LOW : BACK, tints: (w.biome.alt || {}).lime || LIME });
    // race dressing
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: T.finishX, order: 2 }); for (const c of T.checkpoints) { w.put('checkpoint_gate', { x: c.x, order: 2 }); w.crowd(c.x + 0.8, c.x + 6.5); }
    for (const f of T.features) { if (f.kind !== 'gap' && f.kind !== 'drop') continue; const u = f.lipX - (f.kind === 'gap' ? 6.5 : 5); w.put('board_jump', { x: u - 2, z: -4.7, dy: 0.13 }); for (let i = 0; i < 3; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: u + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(u - 1.2, u + 6.4); if (f.gap > 5) w.put(any('hay_stack', 'tyre_wall'), { x: f.x1 + 3.5, z: -4.9, dy: 0.13 }); }
    for (let i = 0; i < 9; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: T.finishX + 1.5 + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(T.finishX + 0.3, T.finishX + 23.6);
    // street furniture: lamps in a steady rhythm, everything else loosely in between
    // (each lamp at the nearest place, up to five metres along the street, where no awning, balcony, barrier or gate is in its way)
    const front = Object.entries(OUT).flatMap(([n, P]) => w.placer.all(n).filter((e) => Math.abs(e.z + 6) < 0.5).map((e) => [e.x, P])), stands = [['crowd_barrier', 0.2, 1], ['crowd_barrier_b', 0.2, 1], ['board_jump', 0.2, 0], ['hay_stack', 0.2, 0], ['tyre_wall', 0.2, 0], ['checkpoint_gate', 0.8, 0], ['start_gate', 0.8, 0], ['finish_arch', 0.8, 0]].flatMap(([n, m, row]) => w.placer.all(n).filter((e) => e.z < 1).map((e) => [e.x0 - m, e.x1 + m, row]));
    const post = (q) => { let at = null, least = 9; for (let i = 0; i <= 40; i++) for (const d of i ? [-i / 8, i / 8] : [0]) for (const k of [0, 1]) { const u = q + d, c = Math.abs(d) + k * 0.5; if (c >= least || stands.some(([a, b, row]) => u > a && u < b && !(k && row)) || front.some(([x, P]) => P[k].some((v, j, L) => j % 2 === 0 && u > x + v && u < x + L[j + 1]))) continue; least = c; at = { z: k ? -4.95 : -4.7, dy: 0.13, dx: d }; } return at; };
    const free = []; w.every(T.x0 + 5, T.finishX + 40, 15, 'lamp_double', (q) => post(q)); for (const f of T.features) if (f.type === 'stairs' || f.kind) free.push([(f.x0 ?? f.lipX) - 7, (f.x1 ?? f.lipX) + 5]);
    const clear = (q, m = 0) => !free.some(([a, b]) => q > a - m && q < b + m), pick = (list, last) => { const l = list.filter((n) => n !== last); return l[Math.floor(r() * l.length)]; };
    const cars = w.bays(['car_saloon', 'car_city', 'car_taxi', 'van_delivery', 'car_saloon', 'pickup_loaded', 'car_city', 'minibus'], { step: 40, busy: (q) => !clear(q) || chased(q) });
    const small = any('bench_iron', 'bench_blue', 'cafe_set', 'stools_tavla', 'letter_box', 'hydrant', 'planter_geranium', 'planter_lavender', 'planter_olive', 'scooter', 'cat_house', 'veg_stack', 'simit_cart', 'chestnut_cart', 'bicycle_city', 'bicycle_old', 'flower_stand', 'book_boxes', 'cobbler_box', 'moped_crate', 'broom_bucket', 'gas_bottles', 'trash_bags', 'notice_board'); let last = '';
    for (let q = T.x0 + 9; q < T.finishX + 34; q += 3.2 + r() * 3.6) { if (Math.abs((q - T.x0 - 5) % 15) < 1.2 || !clear(q) || cars(q, 0.9)) continue; last = pick(small, last); const z = -5.35 + r() * 0.2; if (!chased(q)) { const u = [0, 0.7, -0.7, 1.4, -1.4].map((d) => q + d).find((p) => clear(p) && !cars(p, 0.9) && w._front(w.kits.get(last), p, z + 0.22)); /* not in the steps or the shelves of a house (22 cm are not seen) */ if (u !== undefined) w.put(last, { x: u, z, dy: 0.13 }); } else if (++calm % 2) w.put(any('bench_iron', 'planter_lavender')[(calm >> 1) % 2], { x: q, z, dy: 0.13 }); }
    w.across(['laundry_cross', 'garland_cross', 'bulbs_cross', 'bunting_cross'], { busy: (q) => !clear(q) });
    // the edge of the street above the lower quarter
    w.brink(['edge_rail', 'edge_wall', 'edge_green', 'edge_box']);
  },
};
