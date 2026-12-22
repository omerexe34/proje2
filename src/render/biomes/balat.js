// Balat: steep streets with coloured houses, late morning sun. (Drawing: city.js; light: looks.json)
const PAINT = ['#f2c9b0', '#e8a08c', '#f1d58f', '#bcd6c2', '#9fc3d6', '#e6e0d2', '#d9b6c6', '#c9d38f', '#f0b578', '#b9c6e2'];
const FRONT = ['house_a', 'house_b', 'house_c', 'house_d', 'house_e', 'house_f', 'house_g', 'cafe', 'antiques', 'barber'], BACK = ['house_a', 'house_d', 'house_e', 'house_g'];
const lanes = (lane, feet = true) => [{ z0: -6.4, z1: -4.62, h: 0.13, tile: 'slab' }, { z0: -4.62, z1: -4.42, h: 0.13, tile: 'kerb', face: { tile: 'kerb', h: 0.13 } }, { z0: -4.42, z1: 1.78, tile: lane, feet }, { z0: 1.78, z1: 2.1, h: 0.015, tile: 'kerb' }];
const front = { tile: 'stonewall', edgeTile: 'kerb', edge: 0.26, h: 0.015, z: 2.1, deep: 24 };
const SECTION = {
  cobble: { lanes: lanes('cobble'), front, wall: 'stonewall', riser: 'kerb' }, asphalt: { lanes: lanes('asphalt'), front: { ...front, tile: 'render' }, wall: 'stonewall', riser: 'kerb' },
  step: { lanes: [{ z0: -6.4, z1: 2.1, tile: 'step', feet: true }], front: { ...front, edge: 0.17, h: 0 }, wall: 'stonewall', riser: 'kerb', stepTile: 'step' },
};
export default {
  id: 'balat', kind: 'city', cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'balat', surface: 'cobble', tiles: ['cobble', 'slab', 'step', 'kerb', 'stonewall', 'render', 'asphalt'], kits: ['balat', 'tmp/kits/kit_t3.glb'],
  street: { section: (surf, x, g) => (g.step ? SECTION.step : SECTION[surf] || SECTION.cobble) }, wind: { x: 1, z: 0.3, strength: 0.8 }, grade: { bloom: 0.35 },
  skyArea: [-36, 124, -28, 52], far: [{ image: 'town.webp', z: -95, w: 240, h: 52, y: -14, tile: true, sink: 1 }],
  build(w) {
    const T = w.track; let x = T.x0 + 2; while (x < T.finishX + 40) { const n = 20 + w.r() * 16; w.row(x, x + n, { list: FRONT, tints: PAINT }); x = w.rowEnd + (w.r() < 0.6 ? 12 : 0); }
    w.row(T.x0 - 20, T.finishX + 90, { list: BACK, tints: PAINT, z: -25, step: -3.6 });
    // the lower quarter on the right: seen from above, only by the camera behind the rider (z of the fronts, metres below the street)
    w.lower([[13.6, -4.4], [27, -10]], { list: BACK, tints: PAINT });
    w.every(T.x0 + 5, T.finishX + 30, 9.5, 'lamp', (q, i) => ({ z: -4.9, name: i % 3 === 1 ? 'pot' : 'lamp', dy: 0.13 })); w.every(T.x0 + 9, T.finishX + 30, 13, 'bench', () => ({ z: -5.5, dy: 0.13 }));
  },
};
