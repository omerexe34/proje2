// Harbour: asphalt roads above the port, containers, sheds, cranes and the sea, clear noon light. (Drawing: city.js; light: looks.json)
import { sea, shoreMap } from '../sea.js';
import { Distant } from '../skyline.js';
import { Vector3 } from 'three';
const BOX = ['#2f6f9e', '#b5452f', '#e6e1d2', '#4c7d5a', '#d9a53a', '#7a8791', '#c9643a', '#28506e'], SHED = ['#e3ded0', '#9fb9c4', '#d8b48a', '#b9c9b2', '#cf9a86'];
const YARD = { z0: -34, z1: -6.4, h: 0.0, tile: 'concrete', yard: true }, LOW = { z0: 2, z1: 46, h: -4.4, tile: 'concrete', yard: true, tint: '#c9c8c2' }, LINE = [[3.55, 3.68], [3.86, 3.99], [7.35, 7.5]].map(([z0, z1]) => ({ z0, z1, h: -4.385, tile: 'kerb', yard: true, tint: '#e0a51e' }));     // the lower yard and its painted lanes
const lanes = (tile, low = true) => [YARD, { z0: -6.4, z1: -4.62, h: 0.13, tile: 'concrete' }, { z0: -4.62, z1: -4.42, h: 0.13, tile: 'kerb', face: { tile: 'kerb', h: 0.13 } }, { z0: -4.42, z1: 1.78, tile, feet: true }, { z0: 1.78, z1: 2.1, h0: 0 /* through a step of 15 mm one saw the sea as a blue line */, h: 0.015, tile: 'kerb' }, ...(low ? [LOW, ...LINE] : [])];
const front = { tile: 'quay', edgeTile: 'kerb', edge: 0.26, h: 0.015, z: 2.1, deep: 4.5 }, deep = { ...front, deep: 24 };
const SEC = { asphalt: { lanes: lanes('asphalt'), front, wall: 'quay', riser: 'kerb' }, concrete: { lanes: lanes('concrete', false), front: deep, wall: 'quay', riser: 'kerb' }, step: { lanes: [YARD, { z0: -6.4, z1: 2.1, tile: 'step', feet: true }, LOW, ...LINE], front: { ...front, edge: 0.17, h: 0 }, wall: 'quay', riser: 'kerb', stepTile: 'step' } };
let quay = 1e9; const STEEL = ['#e0702c', '#3b78ad', '#dba62e'], CRANES = [100, 186, 283, 398, 474];      // cranes across the road, where nobody flies high (another trail names its own: track.gantry)
const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
// The container terminal at the foot of the hill and, behind the bay, the quay with cranes and ships: everything stands where it belongs, so it grows on the way down
export function port(water, T) {
  const L = [], put = (name, x, y, z, rot = 0, tint = null, wet = false) => L.push({ name, x, y, z, rot, tint: tint && rgb(tint), wet }), yard = ['yard_a', 'yard_b', 'yard_a', 'yard_c', 'yard_b'], y0 = T.street(T.finishX + 60) - 0.12, end = T.finishX + 62, fill = [];
  for (let k = 1; k <= 7; k++) for (let j = 0; j < 4; j++) { const x = end - 80 * k, z = -34 - 60 * j; if (x + 80 > 1.6 * -z) put(yard[(k * 2 + j * 3) % 5], x, y0, z); }
  const a = 0.307, c = Math.cos(a), s = Math.sin(a), qx = end + 85, qz = -262, y1 = water + 3.2, at = (u, v) => [qx + c * u + s * v, qz + s * u - c * v]; // u along the quay, v inland
  for (let i = 0; i < 9; i++) for (let j = 0; j < 4; j++) { const [x, z] = at(i * 80, j * 60); put(j ? yard[(i * 3 + j * 2) % 5] : 'apron', x, y1, z, -a, null, !j); }
  [52, 118, 184, 330, 396, 520, 586, 652].forEach((u, i) => { const [x, z] = at(u, 0); put('sts', x, y1, z, -a, STEEL[[0, 0, 1, 2, 2, 1, 0, 1][i]], true); });
  for (const [n, u, t] of [['ship', 14, '#33597d'], ['bulker', 292, '#3f6b55'], ['ship', 486, '#8b3a30']]) { const [x, z] = at(u, n === 'ship' ? -18.5 : -15.5); put(n, x, water, z, -a, t, true); }
  put('bulker', 903, water, -22, -2.14, '#44525e', true) /* behind the finish of both trails, bow to the right: one looks at the front of its bridge */; for (const [x, z, r, t] of [[684, -66, -0.4, '#d8d3c5'], [742, -150, -0.9, '#c8542f'], [716, -14, 0.2, '#3b78ad'], [812, -96, -0.6, '#e4e0d4']]) put('launch', x, water, z, r, t, true);
  fill.push({ y: y0 - 0.25, p: [[end - 640, -420], [end - 640, -34], [end, -34], [end, -420]] }, { y: y1 - 0.3, p: [[end - 40, -700], [end - 40, -240], at(3, 0), at(3, 420)] });
  return { L, fill };
}
// More than half of the port is never seen from the trail: backs of stacks, faces behind other stacks. The kit carries one bit for every triangle of every copy (extras of `apron`, made by tools/bake/far_seen.py);
// it counts only for the very trail and models it was worked out for, otherwise everything is drawn as before
export const portKey = (n, water, T) => [n, T.finishX, water, T.street(T.finishX + 60)].map((v) => v.toFixed(1)).join('/');
function terminal(w, water, T) {
  const { L, fill } = port(water, T), K = w.kits, own = new Map(), geo = (e) => K.get(e.name)?.parts[0].geometry, n = L.reduce((n, e) => n + (geo(e)?.index.count || 0) / 3, 0), S = K.get('apron')?.seen?.[portKey(n, water, T)];
  if (S) {
    const bits = Uint8Array.from(atob(S), (c) => c.charCodeAt(0)); let at = 0;
    L.forEach((e, k) => {
      const g = geo(e); if (!g) return; const { position: P, uv: U } = g.attributes, J = g.index.array, to = new Map(), I = [], p = [], u = [];
      for (let t = 0; t < J.length; t++) { if (!(bits[at >> 3] >> (at & 7) & 1)) t += 2; else { for (let i = 0; i < 3; i++) { const v = J[t + i]; let j = to.get(v); if (j === undefined) { to.set(v, j = to.size); p.push(P.array[v * 3], P.array[v * 3 + 1], P.array[v * 3 + 2]); u.push(U.array[v * 2], U.array[v * 2 + 1]); } I.push(j); } t += 2; } at++; }
      own.set(e.name + '#' + k, { parts: [{ geometry: { attributes: { position: { array: p }, uv: { array: u } }, index: { array: I } }, material: K.get(e.name).parts[0].material }] }); e.name += '#' + k;
    });
  }
  const D = new Distant({ get: (k) => own.get(k) || K.get(k) }, L, { mirror: water, fill, ground: 'apron' }); w.scene.add(D.group); w.distant = D;
}
export default {
  id: 'liman', kind: 'city', cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'liman', surface: 'asphalt', tiles: ['asphalt', 'concrete', 'kerb', 'quay', 'step', 'sea'], kits: ['crowd_liman', 'liman', 'street_liman', 'port'],
  street: { joint: { tar: true, tile: 'asphalt', z0: -4.42, z1: 1.79 }, section: (surf, x, g) => (surf === 'water' ? null : g.step ? SEC.step : surf === 'concrete' && x > quay ? SEC.concrete : surf === 'concrete' ? { ...SEC.asphalt, lanes: lanes('concrete') } : SEC.asphalt) }, wind: { x: 1, z: 0.4, strength: 1 }, wet: { share: 0.19, damp: 0.60, long: 1.5, oil: 0.4, dark: [0.68, 0.665, 0.645], seed: 3 }, grade: { bloom: 0.3 }, skyArea: [-36, 124, -28, 52],
  prepare(track) { const m = track.marks.find((q) => q.type === 'sea'); quay = m ? m.x - 12 : 1e9; this.water = m ? m.y : -90; this.street.tide = m ? m.y : undefined; },
  brine: { glint: new Vector3(0.55, 0.77, 0.30).normalize() },
  dispose(w) { w.distant?.dispose(); w.shore?.dispose(); },
  smash: { barrel: { props: ['barrel'], name: 'Varil', colors: ['#2f6f9e', '#b5452f', '#d9a53a'], sound: 'crate' } },
  build(w) {
    const { box: BX = BOX, shed: SD = SHED } = w.biome.alt || {}, T = w.track, GANTRY = T.gantry || CRANES, r = () => w.r(), pick = (a) => a[Math.floor(r() * a.length)], any = (...n) => n.filter((k) => w.kits.has(k)), roofs = (T.objects || []).filter((o) => o.solid || o.model === 'container_ramp'), on = (q) => roofs.some((o) => q > o.x - 9 && q < (o.solid || o.x + 6) + 6), basin = (T.marks.find((q) => q.type === 'sea') || { x: 1e9 }).x, wet = (q, l = 0) => q + l > basin - 3 && q < basin + 12;
    // the water: what stands in it (outline where it is cut, what is seen of it in the water) gets foam and a reflection
    const waves = w.tiles.texture('sea'); waves.userData.plain = true; waves.anisotropy = Math.min(waves.anisotropy, 2); const fleet = [['ship_bow', 70, 38], ['tug', -14, 13], ['boat_a', 8, 9], ['boat_b', 30, 8], ['boat_c', 48, 14], ['boat_a', 84, 10], ['tug', 120, 20], ['boat_b', 104, 9]], end = Math.max(...T.line.x), box = (a, b, c, d) => [[a, c], [b, c], [b, d], [a, d]], half = [[-1, 0.48], [-0.76, 0.79], [-0.52, 0.93], [-0.1, 1], [0.27, 0.94], [0.52, 0.74], [0.76, 0.45], [1, 0.12]];
    const HULL = { boat_a: [-3.4, 3.1, 0.9, '#4d7698', 2.6], boat_b: [-3.9, 3.1, 0.9, '#8f4a42', 2.4], boat_c: [-3.4, 3.1, 0.9, '#7f8448', 2.6], tug: [-6.7, 6.0, 2.0, '#8a7a45', 5] }, shape = (x, z, [a, b, h]) => [...half.map(([u, v]) => [x + (a + b) / 2 + u * (b - a) / 2, z - v * h]), ...half.map(([u, v]) => [x + (a + b) / 2 + u * (b - a) / 2, z + v * h]).reverse()];
    if (basin < 1e9) sea(w, { x0: T.x0 - 60, x1: T.finishX + 300, z0: -340, z1: 340, y: this.water, near: { x0: basin - 40, x1: T.finishX + 130, z0: -46, z1: 98 }, map: waves, ...this.brine, shore: shoreMap([
      { p: box(T.line.x[T.line.surf.lastIndexOf('water') + 1], end, -60, 2.05), c: '#1f5768', foam: 4.2, shade: 3, side: 3 }, ...(T.objects || []).filter((o) => o.model === 'barge_deck_20').map((o) => ({ p: box(o.x - 10, o.x + 10, (o.z || 0) - 5.4, (o.z || 0) + 1.28), c: '#3a3330', foam: 0.5, shade: 2, side: 1.8 })),
      { p: [[basin + 55.5, 18.4], [basin + 84.5, 18.4], [basin + 70, 35]], c: '#4d3a33', foam: 0.6, shade: 10, side: 4 }, ...[[51.3, 32], [89, 32], [56, 26.6], [84, 26.6]].map(([d, z]) => ({ p: box(basin + d - 0.6, basin + d + 0.6, z - 2.5, z + 2.5), c: '#5d6668', foam: 0.3, shade: 5 })),
      ...fleet.filter(([n]) => HULL[n]).map(([n, dx, z]) => ({ p: shape(basin + dx, z, HULL[n]), c: HULL[n][3], foam: 0.32, shade: HULL[n][4], side: 0.8 })),
    ], { x0: basin - 4, x1: T.finishX + 90, z0: -8, z1: 50 }) });
    terminal(w, this.water, T);
    // behind the road: sheds, silos, tanks and stacks of containers, further back the cranes
    let x = T.x0 + 2; const big = ['warehouse_a', 'warehouse_b', 'harbour_office', 'silos', 'warehouse_b', 'tank_oil', 'tank_gas', 'warehouse_a']; let k = 0;
    const stack = (sx, z, high, o = {}) => { const y = o.y ?? w.H(sx, -8), c = pick(BX), long = r() < 0.6; for (let h = 0; h < high; h++) w.put(long ? 'container_40' : pick(['container_20', 'container_20b']), { x: sx + (r() - 0.5) * 0.3, y: y + h * 2.59, z, tint: h && r() < 0.35 ? c : pick(BX), order: 6, ...o, y0: 0 }); return long ? 13.2 : 7.2; };
    while (x < T.finishX + 60) {
      if (wet(x, 22)) { x += 3; continue; } { const g = GANTRY.find((q) => x > q - 24 && x < q + 5.4); if (g) { if (x < g - 5.4 - 8) { x += stack(x + 6.6, -8.4, 1 + Math.floor(r() * 3)) + 0.6; continue; } x = g + 5.4; continue; } } if (r() < 0.5) { const n = big[k++ % big.length], m = w.kits.get(n); if (!m) continue; const e = w.put(n, { x: x + (m.box.min.x < -1.5 ? m.w / 2 : 0), z: m.box.min.x < -1.5 ? -6.6 - m.d / 2 : -6.6, tint: pick(SD), order: 6 }); void e; x += m.w + 1.5; }
      else { const n = 1 + Math.floor(r() * 3); let wide = 0; for (let q = 0; q < 3; q++) { const l = stack(x + 6.6, -8.4 - q * 2.9, Math.min(4, n + (q ? Math.floor(r() * 3) : 0))); wide = Math.max(wide, l); } x += wide + 1.2; }
    }
    for (let q = T.x0 + 20; q < T.finishX + 160; q += 62) w.put(pick(['crane_portal', 'crane_tower']), { x: q, z: -28.5, tint: pick(STEEL), order: 7 }); GANTRY.forEach((q, i) => w.put('gantry', { x: q, y: T.street(q), tint: STEEL[i % 3], order: 7 }));
    // the yard on the right, one level lower: only seen from behind
    const low = (e) => { if (e) e.low = e.noshade = true; return e; }; w.placer.max = Math.max(w.placer.max || 40, 200);
    for (let q = T.x0 + 8; q < basin - 22; q += 14.5) for (const [z, m] of [[9.4, 2], [12.2, 3], [24.2, 4]]) { if (r() < 0.22) continue; const y = Math.min(T.street(q - 6), T.street(q + 7)) - 4.4, high = 1 + Math.floor(r() * m); for (let h = 0; h < high; h++) low(w.put('container_40', { x: q, y: y + h * 2.59, z, tint: pick(BX), order: 7 })); }
    // at the foot of the wall, where the rider looks down on it: lorries, short stacks, forklifts and goods along the painted lane, standing on the slope
    const yard = any('barrels', 'cable_drum', 'pallet_stack', 'forklift'), lie = (n, x, z, dy = 0, o = {}) => { const m = w.kits.get(n); if (!m) return null; const h = m.w / 2; return low(w.put(n, { x, y: T.street(x) - 4.4 + dy, z, slope: (T.street(x + h) - T.street(x - h)) / m.w, order: 7, ...o })); }; let n0 = '';
    for (let q = T.x0 + 6, i = 0; q < basin - 14; i++) {
      const leg = GANTRY.find((g) => q > g - 11.5 && q < g + 5); if (leg) { q = leg + 5.2; continue; } const k = i % 4;
      if (k === 1) { lie(w.kits.has('flatbed_low') ? 'flatbed_low' /* the same lorry without what nobody sees from up here */ : 'flatbed_truck', q + 5.5, 5.5, 0, { tint: pick(BX) }); q += 12.5; } else if (k === 3) { const n = r() < 0.5 ? 2 : 1; for (let h = 0; h < n; h++) lie('container_20', q + 3.2, 5.6, h * 2.59, { tint: pick(BX) }); q += 7.4; } else { for (let g = 0; g < 3; g++) { const n = pick(yard.filter((v) => v !== n0)); n0 = n; lie(n, q + 0.8, 4.7 + r() * 1.1, 0, { rot: n === 'forklift' ? (r() - 0.5) * 0.6 : 0 }); q += (w.kits.get(n).w || 1) + 0.8 + r(); } }
    }
    for (const [n, dx, z] of fleet) { const e = w.put(n, { x: basin + dx, y: this.water, z, order: 7 }); if (e) { e.low = true; e.noshade = true; } }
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
