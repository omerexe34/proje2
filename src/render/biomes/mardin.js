// Mardin: limestone lanes, flat roofs and the wide plain, low golden sun. (Drawing: city.js; light: looks.json)
const HOUSES = ['house_twin', 'house_stair', 'house_terrace', 'house_iwan', 'school', 'shops', 'house_blue', 'pigeon_house', 'house_round', 'house_tall'], BACK = ['house_twin', 'house_terrace', 'house_round', 'pigeon_house', 'house_iwan'];
const STONE = ['#ffffff', '#fbe9cc', '#f6dcb8', '#fff4e0', '#f3e2cf'];
const YARD = { z0: -25, z1: -6.4, h: 0.13, tile: 'limeslab', yard: true, tint: '#e9dcc4' };
const GROUND = [[2, 14.5, -6], [14.5, 46, -12.5]].map(([z0, z1, h]) => ({ z0, z1, h, tile: 'limeslab', yard: true, tint: '#e9dcc4' }));   // gardens and courts of the lower quarter, below the wall
const lanes = (tile, feet = true) => [YARD, { z0: -6.4, z1: -4.62, h: 0.13, tile: 'limeslab' }, { z0: -4.62, z1: -4.42, h: 0.13, tile: 'limekerb', face: { tile: 'limekerb', h: 0.13 } }, { z0: -4.42, z1: 1.78, tile, feet }, { z0: 1.78, z1: 2.1, h: 0.015, tile: 'limekerb' }, ...GROUND];
const front = { tile: 'ashlar', edgeTile: 'limekerb', edge: 0.26, h: 0.015, z: 2.1, deep: 6.5 };
const SECTION = { stone: { lanes: lanes('limeslab'), front, wall: 'ashlar', riser: 'limekerb' }, step: { lanes: [YARD, { z0: -6.4, z1: 2.1, tile: 'limestep', feet: true }, ...GROUND], front: { ...front, edge: 0.17, h: 0 }, wall: 'ashlar', riser: 'limekerb', stepTile: 'limestep' } };
export default {
  id: 'mardin', kind: 'city', yards: 130, deep: 320, cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'mardin', surface: 'stone', pave: { terrace_8: ['limeslab', 0], terrace_12: ['limeslab', 0], arch_bridge_10: ['limeslab', 5.4] }, tiles: ['limeslab', 'limestep', 'limekerb', 'ashlar'], kits: ['crowd_mardin', 'mardin', 'street_mardin'],
  street: { section: (surf, x, g) => (g.step ? SECTION.step : SECTION.stone) }, wind: { x: 1, z: 0.3, strength: 0.6 }, wet: { share: 0.012, damp: 0.07, polish: 0.7, clouds: 0.7, vivid: 1.15, sky: ['#e8d6bc', '#f3e9d8', '#a9b9cf'], see: 0.24, dark: [0.72, 0.665, 0.60], rough: 0.45, glit: [1, '#ffca90'], seed: 2 }, grade: { bloom: 0.4 }, skyArea: [-36, 124, -28, 52],
  coarse: { house: 0.09, shops: 0.09, large: 0.09 },      // from 20 m on corners may lie so far (m) from where they were
  smash: { jar: { props: ['clay_jars'], name: 'Küp', colors: ['#b5653a', '#d88a5a', '#8f4a28'], sound: 'pot', scale: 0.8 } },
  build(w) {
    const { stone: ST = STONE, houses: HS = HOUSES } = w.biome.alt || {}, T = w.track, r = () => w.r(), any = (...n) => n.filter((k) => w.kits.has(k)); let x = T.x0 + 2; const roofs = (T.objects || []).filter((o) => o.solid), on = (q) => roofs.some((o) => q > o.x - 6 && q < o.solid + 6);
    // where somebody runs behind the rider the mirror is on and needs the drawing: two kinds of things at the kerb and half as many, no garden walls
    let calm = 0; const chased = (q) => (T.hunts || []).some((h) => q > h.x - 5 && q < h.x1 + 50);
    // small things are left out where they would be less than about eleven points high (metres from the camera), and from 20 or 30 m on all of them are drawn together (light, kerb)
    for (const [n, d] of [['clay_jars', 80], ['carpet_rail', 95], ['copper_stand', 110], ['tea_table', 48], ['stone_fountain', 150], ['hanging_lamps', 120], ['planter_geranium', 55], ['planter_olive', 100], ['bicycle_old', 70], ['cat_house', 55], ['veg_stack', 62], ['cafe_set', 65], ['hand_cart', 85], ['book_boxes', 68], ['scooter', 80], ['flower_stand', 90]]) for (const k of w.kits.like(n)) Object.assign(w.kits.get(k), { until: d, light: true, kerb: true });
    { const m = w.kits.get('donkey'); if (m) m.until = 105; }          // (alone in its list, because it moves in the wind: keeps its two versions)
    // … and not in the mirror, a picture as wide as two fingers
    for (const n of w.kits.like('clay_jars', 'carpet_rail', 'copper_stand', 'tea_table', 'hanging_lamps', 'lamp_string', 'garden_wall', 'stair_wall', 'planter_', 'cat_house', 'veg_stack', 'cafe_set', 'book_boxes', 'laundry_cross', 'garland_cross', 'bunting_cross', 'board_jump', 'hay_')) w.kits.get(n).unseen = true;
    while (x < T.finishX + 40) { const n = 24 + r() * 20; w.row(x, x + n, { list: HS, tints: ST }); const gap = r() < 0.6 ? 6.6 + r() * 5 : 0; if (gap) { const m = w.rowEnd + gap / 2; if (!chased(m + 3)) w.put('garden_wall', { x: m - 3, z: -6.2 }); w.put(any('olive_tree', 'pomegranate_tree'), { x: m, z: -9.4, scale: 1.25 }); } x = w.rowEnd + gap; }
    for (const e of w.row(T.x0 - 20, T.finishX + 90, { list: BACK, tints: ST, z: -25, step: 2.6 })) e.plain = e.flat = true; for (let q = T.x0 - 10; q < T.finishX + 120; q += 44) w.put('hill_town_far', { x: q, z: -40, dy: 5, order: 7 });
    { const H = w.kits.get('hill_town_far'); if (H) H.unseen = true; }      // (not in the mirror: 40 m beside the way it stands behind the row of houses there, three of them cost 9 500 triangles for a sliver of roof)
    w.closing(x, { list: HS, tints: ST, trees: ['olive_tree', 'pomegranate_tree'], wall: 'stair_wall' });
    w.lower([[13.6, -4.4], [27, -10]], { ground: [-6, -12.5], yard: ['clay_jars', 'carpet_rail'], green: ['pomegranate_tree', 'olive_tree', 'tree_fig'], list: BACK, tints: ST });
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: T.finishX, order: 2 }); for (const c of T.checkpoints) { w.put('checkpoint_gate', { x: c.x, order: 2 }); if (!on(c.x)) w.crowd(c.x + 0.8, c.x + 6.5); }
    for (const f of T.features) { if (f.kind !== 'gap' || on(f.lipX)) continue; const u = f.lipX - 6.5; w.put('board_jump', { x: u - 2, z: -4.7, dy: 0.13 }); for (let i = 0; i < 3; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: u + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(u - 1.2, u + 6.4); }
    for (let i = 0; i < 9; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: T.finishX + 1.5 + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(T.finishX + 0.3, T.finishX + 23.6);
    const free = []; for (const f of T.features) if (f.type === 'stairs' || f.kind) free.push([(f.x0 ?? f.lipX) - 6, (f.x1 ?? f.lipX) + 4]); const busy = (q) => on(q) || free.some(([a, b]) => q > a && q < b);
    const cars = w.bays(['car_saloon', 'pickup_loaded', 'van_delivery'], { step: 62, first: 30, busy: (q) => busy(q) || Math.abs(((q - T.x0 - 5) % 19) - 0) < 1 || (q - T.x0 - 5) % 19 > 18 });
    const small = any('clay_jars', 'carpet_rail', 'copper_stand', 'tea_table', 'donkey', 'vine_pergola', 'stone_fountain', 'pomegranate_tree', 'clay_jars', 'olive_tree', 'planter_olive', 'bicycle_old', 'cat_house', 'veg_stack', 'cafe_set', 'planter_geranium', 'hand_cart', 'book_boxes', 'scooter', 'flower_stand'); let last = '';
    for (let q = T.x0 + 9; q < T.finishX + 34; q += 4.4 + r() * 4.2) { if (busy(q) || cars(q, 1)) continue; const list = small.filter((n) => n !== last), n = list[Math.floor(r() * list.length)]; last = n; if (!chased(q)) w.put(n, { x: q, z: -5.3, dy: 0.13 }); else if (++calm % 2) w.put(any('clay_jars', 'planter_geranium')[(calm >> 1) % 2], { x: q, z: -5.3, dy: 0.13 }); }
    w.across(['laundry_cross', 'garland_cross', 'bunting_cross'], { step: 44, busy });
    w.every(T.x0 + 5, T.finishX + 40, 19, 'hanging_lamps', (q) => (on(q) ? null : { z: -4.9, dy: 0.13 })); for (let q = T.x0 + 26; q < T.finishX; q += 34 + r() * 22) if (!on(q)) for (let k = 0; k < 2; k++) w.put('lamp_string', { x: q + k * 6, z: -3.4, dy: 4.4 });
  },
};
