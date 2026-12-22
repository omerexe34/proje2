// Harbour: asphalt roads above the port, containers, sheds, cranes and the sea, clear noon light. (Drawing: city.js; light: looks.json)
import { sea } from '../sea.js';
const BOX = ['#2f6f9e', '#b5452f', '#e6e1d2', '#4c7d5a', '#d9a53a', '#7a8791', '#c9643a', '#28506e'], SHED = ['#e3ded0', '#9fb9c4', '#d8b48a', '#b9c9b2', '#cf9a86'];
const YARD = { z0: -34, z1: -6.4, h: 0.0, tile: 'concrete', yard: true }, LOW = { z0: 2.1, z1: 46, h: -4.4, tile: 'concrete', yard: true, tint: '#dcdcd8' };
const lanes = (tile, low = true) => [YARD, { z0: -6.4, z1: -4.62, h: 0.13, tile: 'concrete' }, { z0: -4.62, z1: -4.42, h: 0.13, tile: 'kerb', face: { tile: 'kerb', h: 0.13 } }, { z0: -4.42, z1: 1.78, tile, feet: true }, { z0: 1.78, z1: 2.1, h: 0.015, tile: 'kerb' }, ...(low ? [LOW] : [])];
const front = { tile: 'quay', edgeTile: 'kerb', edge: 0.26, h: 0.015, z: 2.1, deep: 4.5 }, deep = { ...front, deep: 24 };
const SEC = { asphalt: { lanes: lanes('asphalt'), front, wall: 'quay', riser: 'kerb' }, concrete: { lanes: lanes('concrete', false), front: deep, wall: 'quay', riser: 'kerb' }, step: { lanes: [YARD, { z0: -6.4, z1: 2.1, tile: 'step', feet: true }, LOW], front: { ...front, edge: 0.17, h: 0 }, wall: 'quay', riser: 'kerb', stepTile: 'step' } };
let quay = 1e9;
export default {
  id: 'liman', kind: 'city', cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'liman', surface: 'asphalt', tiles: ['asphalt', 'concrete', 'kerb', 'quay', 'step'], kits: ['crowd_liman', 'liman', 'street_liman'],
  street: { section: (surf, x, g) => (surf === 'water' ? null : g.step ? SEC.step : surf === 'concrete' && x > quay ? SEC.concrete : surf === 'concrete' ? { ...SEC.asphalt, lanes: lanes('concrete') } : SEC.asphalt) }, wind: { x: 1, z: 0.4, strength: 1 }, grade: { bloom: 0.3 }, skyArea: [-36, 124, -28, 52],
  prepare(track) { const m = track.marks.find((q) => q.type === 'sea'); quay = m ? m.x - 12 : 1e9; this.water = m ? m.y : -90; },
  smash: { barrel: { props: ['barrel'], name: 'Varil', colors: ['#2f6f9e', '#b5452f', '#d9a53a'], sound: 'crate' } },
  build(w) {
    const T = w.track, r = () => w.r(), pick = (a) => a[Math.floor(r() * a.length)], any = (...n) => n.filter((k) => w.kits.has(k)), roofs = (T.objects || []).filter((o) => o.solid || o.model === 'container_ramp'), on = (q) => roofs.some((o) => q > o.x - 9 && q < (o.solid || o.x + 6) + 6), basin = (T.marks.find((q) => q.type === 'sea') || { x: 1e9 }).x, wet = (q, l = 0) => q + l > basin - 3 && q < basin + 12;
    sea(w, { x0: T.x0 - 60, x1: T.finishX + 420, z0: 2.05, z1: 460, y: this.water }); sea(w, { x0: basin - 1, x1: basin + 10.5, z0: -60, z1: 2.06, y: this.water });
    // behind the road: sheds, silos, tanks and stacks of containers, further back the cranes
    let x = T.x0 + 2; const big = ['warehouse_a', 'warehouse_b', 'harbour_office', 'silos', 'warehouse_b', 'tank_oil', 'tank_gas', 'warehouse_a']; let k = 0;
    const stack = (sx, z, high, o = {}) => { const y = o.y ?? w.H(sx, -8), c = pick(BOX), long = r() < 0.6; for (let h = 0; h < high; h++) w.put(long ? 'container_40' : pick(['container_20', 'container_20b']), { x: sx + (r() - 0.5) * 0.3, y: y + h * 2.59, z, tint: h && r() < 0.35 ? c : pick(BOX), order: 6, ...o, y0: 0 }); return long ? 13.2 : 7.2; };
    while (x < T.finishX + 60) {
      if (wet(x, 22)) { x += 3; continue; } if (r() < 0.5) { const n = big[k++ % big.length], m = w.kits.get(n); if (!m) continue; const e = w.put(n, { x: x + (m.box.min.x < -1.5 ? m.w / 2 : 0), z: m.box.min.x < -1.5 ? -6.6 - m.d / 2 : -6.6, tint: pick(SHED), order: 6 }); void e; x += m.w + 1.5; }
      else { const n = 1 + Math.floor(r() * 3); let wide = 0; for (let q = 0; q < 3; q++) { const l = stack(x + 6.6, -8.4 - q * 2.9, Math.min(4, n + (q ? Math.floor(r() * 3) : 0))); wide = Math.max(wide, l); } x += wide + 1.2; }
    }
    for (let q = T.x0 + 20; q < T.finishX + 160; q += 62) w.put(pick(['crane_portal', 'crane_tower']), { x: q, z: -40, tint: null, order: 7 });
    // the yard on the right, one level lower: only seen from behind
    for (let q = T.x0 + 8; q < basin - 22; q += 14.5) for (const [z, m] of [[9, 2], [12.2, 3], [21, 3], [24.2, 4], [33, 4]]) { if (r() < 0.22) continue; const y = Math.min(T.street(q - 6), T.street(q + 7)) - 4.4, high = 1 + Math.floor(r() * m); for (let h = 0; h < high; h++) { const e = w.put('container_40', { x: q, y: y + h * 2.59, z, tint: pick(BOX), order: 7 }); if (e) { e.low = true; e.noshade = true; } } }
    for (const [n, dx, z] of [['ship_bow', 70, 38], ['tug', -14, 13], ['boat_a', 8, 9], ['boat_b', 30, 8], ['boat_c', 48, 14], ['boat_a', 84, 10], ['tug', 120, 20], ['boat_b', 104, 9]]) { const e = w.put(n, { x: basin + dx, y: this.water, z, order: 7 }); if (e) { e.low = true; e.noshade = true; } }
    // race dressing
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: T.finishX, order: 2 }); for (const c of T.checkpoints) { w.put('checkpoint_gate', { x: c.x, order: 2 }); if (!on(c.x) && !wet(c.x)) w.crowd(c.x + 0.8, c.x + 6.5); }
    for (const f of T.features) { if (f.kind !== 'gap' || on(f.lipX)) continue; const u = f.lipX - 6.5; w.put('sign_ramp', { x: u - 2, z: -4.7, dy: 0.13 }); for (let i = 0; i < 3; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: u + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(u - 1.2, u + 6.4); }
    for (let i = 0; i < 9; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: T.finishX + 1.5 + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(T.finishX + 0.3, T.finishX + 23.6);
    const free = []; for (const f of T.features) if (f.type === 'stairs' || f.kind) free.push([(f.x0 ?? f.lipX) - 6, (f.x1 ?? f.lipX) + 4]); const busy = (q) => wet(q) || on(q) || free.some(([a, b]) => q > a && q < b);
    const small = any('bollard', 'barrels', 'cable_drum', 'tyre_stack', 'pallet_stack', 'big_bag', 'rope_coil', 'welding_set', 'forklift', 'sign_crane', 'sign_water', 'lifebuoy_post', 'fence_panel', 'twistlock_bin', 'cone', 'graffiti_panel', 'traffic_light', 'bollard_twin', 'container', 'bicycle_city', 'crash_mat', 'tyre_wall', 'gas_bottles', 'notice_board'); let last = '';
    for (let q = T.x0 + 9; q < T.finishX + 34; q += 3.6 + r() * 3.6) { if (busy(q)) continue; const list = small.filter((n) => n !== last), n = pick(list); last = n; w.put(n, { x: q, z: -5.4, dy: 0.13 }); }
    w.parked(['pickup_loaded', 'van_delivery', 'refuse_lorry', 'forklift'], { step: 34, busy });
    w.every(T.x0 + 5, T.finishX + 40, 23, 'lamp_mast', (q) => (on(q) || wet(q) ? null : { z: -5.0, dy: 0.13 }));
  },
};
