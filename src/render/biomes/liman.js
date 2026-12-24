// Harbour: asphalt roads above the port, containers, sheds, cranes and the sea, clear noon light. (Drawing: city.js; light: looks.json)
import { sea, shoreMap } from '../sea.js';
import { Distant } from '../skyline.js';
import { Ground } from '../terraces.js';
import { Vector3 } from 'three';
const FRONT = -6.4, BACK = -34, SIDE = 7.6, FAR = 46;      // z: where the upper yard begins behind the pavement and ends, and the lower one on the right
const BOX = ['#2f6f9e', '#b5452f', '#e6e1d2', '#4c7d5a', '#d9a53a', '#7a8791', '#c9643a', '#28506e'], SHED = ['#e3ded0', '#9fb9c4', '#d8b48a', '#b9c9b2', '#cf9a86'];
// The street itself. Both yards beside it: yards(), below
const harbour = () => {
  const lanes = (tile) => [{ z0: -6.4, z1: -4.62, h: 0.13, tile: 'concrete' }, { z0: -4.62, z1: -4.42, h: 0.13, tile: 'kerb', face: { tile: 'kerb', h: 0.13 } }, { z0: -4.42, z1: 1.78, tile, feet: true }, { z0: 1.78, z1: 2.1, h0: 0 /* through a step of 15 mm one saw the sea as a blue line */, h: 0.015, tile: 'kerb' }];
  const front = { tile: 'quay', edgeTile: 'kerb', edge: 0.26, h: 0.015, z: 2.1, deep: 4.5 }, deep = { ...front, deep: 24 }, all = { wall: 'quay', riser: 'kerb' };
  const SEC = { asphalt: { lanes: lanes('asphalt'), front, ...all }, slab: { lanes: lanes('concrete'), front, ...all }, concrete: { lanes: lanes('concrete'), front: deep, ...all }, step: { lanes: [{ z0: -6.4, z1: 2.1, tile: 'step', feet: true }], front: { ...front, edge: 0.17, h: 0 }, ...all, stepTile: 'step' } };
  return (surf, x, g) => (surf === 'water' ? null : g.step ? SEC.step : surf !== 'concrete' ? SEC.asphalt : x > quay ? SEC.concrete : SEC.slab);
};
let quay = 1e9; const STEEL = ['#e0702c', '#3b78ad', '#dba62e'], CRANES = [100, 186, 248, 398, 474];      // cranes across the road, where nobody flies high (another trail names its own: track.gantry)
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
  const D = new Distant({ get: (k) => own.get(k) || K.get(k) }, L, { mirror: water, fill, ground: 'apron', ...(w.biome.rain && { haze: [0.74, 330] }) /* in the rain what lies far behind is paler than what stands nearer */ }); w.scene.add(D.group); w.distant = D;
}
const HULL_Y = [1.4, 5.6, 11.2, 14.9], HULL_ = [[1.7, 3, 5, 9, 14, 18.2], [0, 0, 0.69, 2.55, 4.7, 6.1], [0, 0.1, 2.04, 5.6, 9.4, 11.6], [0.3, 2.53, 5.27, 9.49, 12.4, 13], [3.5, 6.1, 9.0, 12.3, 13, 13]];      // its hull: heights above the pier; metres behind the stem, then half the width at each height
const PIER = [50.5, 89.5, 16.8, 39.5], PIER_UP = 1.55;      // the ship's berth: x from the edge of the basin, z; metres above the water
// Both yards beside the road. Nothing can stand straight on a slope (stacks sank into it at one end and hung in the air at the other), so the ground is cut into terraces: behind the pavement one for every building or group of
// stacks, with a wall and an edge of stone towards the road (what the picture of a warehouse has standing before its doors then stands on a loading platform); on the right, beside the sloping lane, one for every row of
// containers. Worked out once, while the street is built, because the ground goes into its lists; things: what build() puts on it. The random numbers come in the same order as ever
const SET = { warehouse_a: 1.7, warehouse_b: 1.85, harbour_office: 1.3 };                              // metres from the edge of the platform to the front
const GOODS = { warehouse_a: [[3.56, 0.3, 0.34], [11.27, 0.55, 0.8], [13, 0.55, 0.42], [13.62, 0.45, 0.42], [0.95, 0.62, 0.8]], warehouse_b: [[0.35, 0.52, 0.42], [11.72, 0.52, 0.42], [6.25, 0.75, 0.85], [11.85, 1.1, 0.3], [1.4, 0.62, 0.22], [5.6, 0.62, 0.22], [6.9, 0.62, 0.22], [11.1, 0.62, 0.22], [12.4, 0.62, 0.22], [16.6, 0.62, 0.22]] };      // x, metres before the front, radius of the dark spot under it
function yards(w, street) {
  const { box: BX = BOX, shed: SD = SHED } = w.biome.alt || {}, T = w.track, L = T.line, basin = (T.marks.find((q) => q.type === 'sea') || { x: 1e9 }).x, r = () => w.r(), pick = (a) => a[Math.floor(r() * a.length)], any = (...n) => n.filter((k) => w.kits.has(k)), GANTRY = T.gantry || CRANES, G = new Ground(street, { ...w.biome.yard, dry: !w.biome.rain }), things = [], put = (n, o) => things.push([n, { order: 7, ...o }]), high = 2.59;
  const water = [], steps = []; for (let i = 0; i < L.n; i++) { const a = L.x[i], b = L.x[i + 1], q = water[water.length - 1]; if (L.surf[i] === 'water' && b > a) { if (q && a - q[1] < 0.1) q[1] = b; else water.push([a, b]); } if (b - a < 0.02 && Math.abs(L.y[i + 1] - L.y[i]) > 0.8) steps.push(a); }
  const H = (x) => { let a = 0, b = L.n - 1; while (a < b) { const m = (a + b + 1) >> 1; if (L.x[m] <= x) a = m; else b = m - 1; } const d = L.x[a + 1] - L.x[a]; return d < 1e-6 ? L.y[a + 1] : L.y[a] + (L.y[a + 1] - L.y[a]) * Math.min(1, (x - L.x[a]) / d); };
  const span = (a, b) => { let lo = 1e9, hi = -1e9; for (let i = 0; i <= 12; i++) { const y = H(Math.min(b - 0.03, Math.max(a + 0.03, a + (b - a) * i / 12))); lo = Math.min(lo, y); hi = Math.max(hi, y); } return [lo, hi]; }, inside = (a, b) => (x) => H(Math.min(b - 0.03, Math.max(a + 0.03, x)));
  // a stretch without water and without a place where the road falls straight down
  const land = (a, b, f) => { for (const [p, q] of water) if (a < q - 0.01 && b > p + 0.01) { if (a < p) land(a, p, f); if (b > q) land(q, b, f); return; } for (const s of steps) if (s > a + 0.05 && s < b - 0.05) { land(a, s, f); land(s, b, f); return; } if (b - a > 0.05) f(a, b); };
  // ---- behind the pavement
  const big = ['warehouse_a', 'warehouse_b', 'harbour_office', 'silos', 'warehouse_b', 'tank_oil', 'tank_gas', 'warehouse_a'], up = [], sea = (x) => water.find(([a, b]) => x + 22 > a - 3 && x < b + 1.5); let x = T.x0 + 2, k = 0;
  const stack = (sx, z, n, B) => { const c = pick(BX), long = r() < 0.6, m = long ? 6.1 : 3.05; for (let h = 0; h < n; h++) { const name = long ? 'container_40' : pick(['container_20', 'container_20b']), q = sx + (r() - 0.5) * 0.3; B.set.push([name, q, h * high, z, h && r() < 0.35 ? c : pick(BX)]); } B.box.push([sx - m, sx + m, z - 1.22, z + 1.22, n * high]); return long ? 13.2 : 7.2; };
  const group = (f) => { const B = { set: [], box: [] }; f(B); B.a = Math.min(...B.box.map((q) => q[0])); B.b = Math.max(...B.box.map((q) => q[1])); up.push(B); return B; };
  while (x < T.finishX + 60) {
    const wet = sea(x), fall = steps.find((q) => q > x + 0.1 && q < x + 8); if (wet) { x += 3; continue; } if (fall) { x = fall + 0.2; continue; }
    const g = GANTRY.find((q) => x > q - 24 && x < q + 5.4); if (g) { if (x < g - 5.4 - 8) { if (group((B) => { x += stack(x + 6.6, -8.4, 1 + Math.floor(r() * 3), B) + 0.6; }).b > g - 4.6) up.pop(); /* (a long one would stand in the foot of the crane) */ continue; } x = g + 5.4; continue; }
    if (r() < 0.5) {
      const n = big[k++ % big.length], m = w.kits.get(n); if (!m) continue; const round = m.box.min.x < -1.5, z = FRONT - 0.2 - (SET[n] ?? 0.8), q = x + (round ? m.w / 2 : 0); if (steps.some((s) => s > x && s < x + m.w)) { x += 1; continue; }
      group((B) => { B.name = n; B.at = q; B.z = z; B.set.push([n, q, 0, round ? z - m.d / 2 : z, pick(SD)]); B.box.push([q + (round ? -m.w / 2 : 0) + 0.1, q + (round ? m.w / 2 : m.w) - 0.1, z - Math.min(m.d, 12), z - (round ? 0.4 : 0), Math.min(m.h, 7)]); }); x += m.w + 1.5;
    } else group((B) => { const n = 1 + Math.floor(r() * 3); let wide = 0; for (let q = 0; q < 3; q++) wide = Math.max(wide, stack(x + 6.6, -8.4 - q * 2.9, Math.min(4, n + (q ? Math.floor(r() * 3) : 0)), B)); x += wide + 1.2; });
  }
  const DOWN = 2.6, ground = (a, b) => land(a, b, (a, b) => { G.floor(a, b, BACK, FRONT, inside(a, b)); plain.push([a, b]); }), plain = []; let from = L.x[0];
  const fence = up.map((B, i) => { const next = up[i + 1], a = Math.max(from, B.a - 0.35), gap = next ? next.a - 0.35 - B.b : 9; from = Math.max(a, gap < 2.6 ? next.a - 0.35 : B.b + 0.8); for (const s of steps) if (s > B.b - 0.1 && s < from) from = s; for (const [p] of water) if (p > B.b - 0.1 && p < from) from = p; return [a, from]; });
  up.forEach((B, i) => { const [a, b] = fence[i], [lo, hi] = span(a, b); B.y = Math.min(hi, lo + DOWN) + 0.13; });
  let last = L.x[0]; up.forEach((B, i) => {
    const [a, b] = fence[i], y = B.y, road = inside(a, b), prev = up[i - 1], join = prev && fence[i - 1][1] > a - 0.02, nose = B.name && SET[B.name]; if (a > last + 0.05) ground(last, a); last = b;
    G.floor(a, b, BACK, FRONT, y); G.along(a, b, FRONT, (q) => road(q) + 0.10, y, 'z'); G.floor(a, b, FRONT - 0.24, FRONT + 0.03, y + 0.07, { edge: true, tint: nose ? [0.88, 0.65, 0.13] : [0.93, 0.92, 0.89] }); G.along(a, b, FRONT + 0.03, y - 0.10, y + 0.07, 'z', { edge: true, foot: 0, step: 99, tint: nose ? [0.88, 0.65, 0.13] : [0.93, 0.92, 0.89] });
    const before = join ? prev.y : H(Math.max(L.x[0], a - 0.03)), wetEdge = water.find(([, q]) => Math.abs(q - a) < 0.6), after = H(b + 0.03); if (wetEdge) G.across(a, BACK, FRONT, w.biome.water - 1, y); else if (before > y) G.across(a, BACK, FRONT, y, before, 'x'); else G.across(a, BACK, FRONT, before, y); if (!(up[i + 1] && fence[i + 1][0] < b + 0.02) && after < y) G.across(b, BACK, FRONT, after, y, 'x');
    for (const [q0, q1, z0, z1, top] of B.box.slice(0, 1)) { G.foot(q0, q1, z0, z1, y, { w: Math.min(G.dry ? 0.5 : 0.9, FRONT - 0.26 - z1), sides: ['z'], k: G.dry ? 0.35 : -0.1 }); if (!G.dry) G.foot(q0, q1, z0, z1, y, { w: Math.min(0.9, q0 - a), sides: ['-x'] }); void top; }
    const tall = B.box.reduce((m, q) => (q[4] > m[4] ? q : m)); for (const q of new Set([B.box[0], tall])) { const [q0, q1, z0, z1, top] = q; G.cast(q0, q1, z0, z1, y + top, y, { a, b, c: BACK, d: FRONT - 0.25 }); if (join) G.cast(q0, q1, z0, z1, y + top, prev.y, { a: fence[i - 1][0], b: a, c: BACK, d: FRONT - 0.25, k: 0 }); }
    for (const [u, v, R] of GOODS[B.name] || []) G.spot(B.at + u, B.z + v, R, y, { k: G.dry ? 0.1 : -0.3 });
    for (const [n, q, h, z, tint] of B.set) put(n, { x: q, y: y + h, z, tint, order: 6 });
  }); ground(last, L.x[L.n]); for (const [p, q] of water) { const e = up.some((B, i) => Math.abs(fence[i][0] - q) < 0.6); if (!e && q < L.x[L.n]) G.across(q, BACK, FRONT, w.biome.water - 1, H(q + 0.03)); G.across(p, BACK, FRONT, w.biome.water - 1, H(p - 0.03), 'x'); }
  // further back the cranes: on the lowest of the terraces under them
  const level = (a, b) => { let y = 1e9; up.forEach((B, i) => { if (fence[i][0] < b && fence[i][1] > a) y = Math.min(y, B.y); }); for (const [p, q] of plain) if (p < b && q > a) y = Math.min(y, span(Math.max(a, p), Math.min(b, q))[0]); return y; };
  for (let q = T.x0 + 20; q < T.finishX + 160; q += 62) { const n = pick(['crane_portal', 'crane_tower']), m = w.kits.get(n), tint = pick(STEEL); if (m && !water.some(([a, b]) => q > a - 8 && q < b + 8)) put(n, { x: q, y: q + 6 < L.x[L.n] ? level(q - 5, q + 5) : H(L.x[L.n] - 1), z: -28.5, tint }); }
  for (const s of steps) if (!water.some(([a, b]) => s > a - 0.1 && s < b + 0.1)) { const [lo, hi] = [H(s + 0.04), H(s - 0.04)]; if (hi > lo) { if (s < basin - 12) G.across(s, 2.1, SIDE, lo - 4.4, hi - 4.4, 'x'); if (!fence.some(([a, b]) => s > a + 0.1 && s < b + 0.1 || Math.abs(b - s) < 0.1)) G.across(s, BACK, FRONT, lo, hi, 'x'); } }
  // ---- on the right, one level lower
  const lane = (x) => H(x) - 4.4, end = Math.min(basin - 12, L.x[L.n]), DARK = w.biome.yard.low || [1, 1, 1], cells = []; let z0 = L.x[0]; land(L.x[0], end, (a, b) => { const f = inside(a, b); G.lane(a, b, 2, SIDE, (q) => f(q) - 4.4, [[3.55, 3.68], [3.86, 3.99], [7.35, 7.5]], [0.88, 0.647, 0.118], { tint: DARK }); }); const slope = (a, b) => land(a, b, (a, b) => G.floor(a, b, SIDE, FAR, (q) => inside(a, b)(q) - 4.4, { tint: DARK }));
  for (let q = T.x0 + 8; q < basin - 22; q += 14.5) {
    const [lo, hi] = span(q - 7.25, q + 7.25), C = { a: q - 7.25, b: q + 7.25, y: lo - 4.4 + (hi - lo) * 0.45, box: [] }; cells.push(C);
    for (const [z, m] of [[9.8, 2], [12.6, 3], [24.6, 4]]) { if (r() < 0.22) continue; const n = 1 + Math.floor(r() * m); for (let h = 0; h < n; h++) put('container_40', { x: q, y: C.y + h * high, z, tint: pick(BX), low: true }); C.box.push([q - 6.1, q + 6.1, z - 1.22, z + 1.22, n * high]); }
  }
  cells.forEach((C, i) => {
    const { a, b, y } = C, prev = cells[i - 1], next = cells[i + 1], o = { tint: DARK }, road = (q) => inside(a, b)(q) - 4.4, crest = (q) => Math.max(road(q), y) + 0.10; if (!i) slope(z0, a); z0 = b;
    G.floor(a, b, SIDE, FAR, y, o); G.along(a, b, SIDE, road, y, '-z', { ...o, step: 3.7 }); G.floor(a, b, SIDE - 0.02, SIDE + 0.26, crest, { edge: true, step: 3.7, tint: [0.86, 0.85, 0.82] }); G.along(a, b, SIDE - 0.02, (q) => Math.max(road(q), y - 0.12), crest, '-z', { edge: true, foot: 0, step: 3.7, tint: [0.86, 0.85, 0.82] });
    const down = next ? next.y : lane(b + 0.03); if (down < y) G.across(b, SIDE, FAR, down, y, 'x', o); else G.across(b, SIDE, FAR, y, down, '-x', o);
    for (const [q0, q1, c, d, top] of C.box) { if (!G.dry) G.foot(q0, q1, c, d, y, { w: 0.8, sides: ['-x', '-z'], ...o }); G.cast(q0, q1, c, d, y + top, y, { a, b, c: SIDE + 0.27, d: FAR, ...o }); G.cast(q0, q1, c, d, y + top, road, { a, b, c: 2.12, d: SIDE - 0.03, k: 0, ...o }); if (prev) G.cast(q0, q1, c, d, y + top, prev.y, { a: prev.a, b: prev.b, c: SIDE + 0.27, d: FAR, k: 0, ...o }); }
  }); if (z0 < end) slope(z0, end); if (basin < 1e9) G.across(end, 2.1, FAR, w.biome.water - 1, lane(end - 0.05), 'x', { tint: DARK });
  // at the foot of the wall, where the rider looks down on it: lorries, short stacks, forklifts and goods along the painted lane, standing on the slope
  const stuff = any('barrels', 'cable_drum', 'pallet_stack', 'forklift'), lie = (n, x, z, dy = 0, o = {}) => { const m = w.kits.get(n); if (!m) return; const h = m.w / 2, a = x - h, b = x + h; if (GANTRY.some((c) => x + m.box.max.x + 0.2 > c - 4.35 && x + m.box.min.x - 0.2 < c + 4.35)) return; put(n, { x, y: H(x) - 4.4 + dy, z, slope: (H(b) - H(a)) / m.w, low: true, ...o }); if (dy) return; const d = Math.min(m.d, 2.6) / 2, t = { tint: DARK }; if (m.w > 4) { G.foot(a, b, z - d, z + d, lane, { w: 0.55, k: G.dry ? 0 : -0.2, sides: G.dry ? ['z', 'x'] : undefined, ...t }); G.cast(a, b, z - d, z + d, (q) => lane(q) + (o.tall || 1.5), lane, { c: 2.12, ...t }); } else { G.spot(x, z, Math.max(m.w, m.d) * 0.66, lane, { k: G.dry ? -0.1 : -0.3, ...t }); const e = 0.44 * m.w, g = 0.44 * m.d; G.cast(x - e, x + e, z - g, z + g, (q) => lane(q) + 0.86 * m.h, lane, { c: 2.12, d: SIDE - 0.03, k: -0.1, ...t }); /* (only where the sun shines) */ } }; let n0 = '';
  for (let q = T.x0 + 6, i = 0; q < end - 12; i++) {
    const leg = GANTRY.find((g) => q > g - 11.5 && q < g + 5); if (leg) { q = leg + 5.2; continue; } const k = i % 4;
    if (k === 1) { lie(w.kits.has('flatbed_low') ? 'flatbed_low' /* the same lorry without what nobody sees from up here */ : 'flatbed_truck', q + 5.5, 5.5, 0, { tint: pick(BX) }); q += 12.5; } else if (k === 3) { const n = r() < 0.5 ? 2 : 1; for (let h = 0; h < n; h++) lie('container_20', q + 3.2, 5.6, h * high, { tint: pick(BX), tall: n * high }); q += 7.4; } else { for (let g = 0; g < 3; g++) { const n = pick(stuff.filter((v) => v !== n0)); n0 = n; lie(n, q + 0.8, 4.7 + r() * 1.1, 0, { rot: n === 'forklift' ? (r() - 0.5) * 0.6 : 0 }); q += (w.kits.get(n).w || 1) + 0.8 + r(); } }
  }
  // feet of the cranes over the road
  for (const g of GANTRY) for (const e of [-3.5, 3.5]) { const y = H(g); for (const [z, f, top, c, d, t] of [[-8.9, H, y, BACK, FRONT, undefined], [4.7, lane, y - 4.4, 2.12, SIDE, DARK]]) { G.foot(g + e - 0.75, g + e + 0.75, z - 0.75, z + 0.75, f, { w: 0.5, k: G.dry ? 0.1 : -0.2, sides: G.dry ? ['z', 'x'] : undefined, tint: t }); G.cast(g + e - 0.75, g + e + 0.75, z - 0.75, z + 0.75, top + 0.85, f, { a: g - 5.3, b: g + 5.3, c, d, tint: t }); G.cast(g + e - 0.3, g + e + 0.3, z - 0.25, z + 0.25, top + 13, f, { a: g - 5.3, b: g + 5.3, c, d, k: 0, tint: t }); } }
  // ---- the berth under the ship: a pier of concrete in the basin; blocks, props and scaffold stand on it
  if (basin < 1e9) {
    const [a, b, c, d] = PIER.map((q, i) => (i < 2 ? basin + q : q)), y = w.biome.water + PIER_UP, wet = w.biome.water - 1.2; G.floor(a, b, c, d, y); G.along(a, b, c, wet, y, '-z', { step: 13, foot: 1.6 }); G.across(a, c, d, wet, y); for (const [p, q, u, v] of [[a, b, c - 0.03, c + 0.4], [a - 0.03, a + 0.4, c + 0.4, d]]) G.floor(p, q, u, v, y + 0.12, { edge: true, tint: [0.88, 0.65, 0.13] }); G.along(a - 0.03, b, c - 0.03, y - 0.2, y + 0.12, '-z', { edge: true, foot: 0, step: 99, tint: [0.88, 0.65, 0.13] });
    const X = basin + 70; G.patch([[X - 13.6, 18, -0.2], [X + 13.6, 18, -0.2], [X + 7, 36.4, -0.45], [X - 7, 36.4, -0.45]], y, { lift: 0.02 }); G.cast(X - 13, X + 13, 18.2, 34, y + 16, y, { a: a + 0.42, b, c: c + 0.42, d, k: 0 }); for (const e of [-15.3, -13.15, 13.15, 15.3]) for (const z of [18.6, 20.5, 22.4]) G.spot(X + e, z, 0.55, y, { k: G.dry ? -0.3 : -0.2 });
    if (!G.dry) { G.foot(X - 13.6, X + 13.6, 18, 36.4, y, { w: 1.1, k: -0.2, sides: ['-z', '-x'] }); }
    // a plain body in the hull of the ship, which itself is drawn from 130 m on: from the top of the hill one saw an empty pier
    const row = HULL_[0].map((v, i) => [v, ...HULL_.slice(1).map((q) => q[i])]), IN = 0.7 /* so far inside the real one, whose sides are hollow */, stem = HULL_.slice(1).map((h) => { const i = h.findIndex((q) => q > IN); return i ? HULL_[0][i - 1] + (IN - h[i - 1]) / (h[i] - h[i - 1]) * (HULL_[0][i] - HULL_[0][i - 1]) : HULL_[0][0]; }), at = (e, [v, ...h], j) => [X + e * Math.max(0, h[j] - IN), y + HULL_Y[j], 38 - Math.max(v, stem[j])], mid = [X, y + 8, 27], RED = G.dry ? [0.62, 0.25, 0.21] : [0.46, 0.15, 0.13], SIDES = G.dry ? [1.35, 1.35, 1.30] : [0.56, 0.61, 0.66];      // (in the rain a white one faded into a ghost before the ship behind it)
     for (const e of [-1, 1]) for (let i = 1; i < row.length; i++) for (let j = 1; j < HULL_Y.length; j++) G.side([at(e, row[i - 1], j - 1), at(e, row[i], j - 1), at(e, row[i], j), at(e, row[i - 1], j)], mid, j === 1 ? RED : SIDES);
    G.side([at(-1, row[0], 2), at(1, row[0], 2), at(1, row[0], 3), at(-1, row[0], 3)], mid, SIDES); const l = row[row.length - 1]; for (let j = 1; j < HULL_Y.length; j++) G.side([at(-1, l, j - 1), at(1, l, j - 1), at(1, l, j), at(-1, l, j)], mid, [0.52, 0.33, 0.27]); for (let i = 1; i < row.length; i++) G.side([at(-1, row[i - 1], 3), at(1, row[i - 1], 3), at(1, row[i], 3), at(-1, row[i], 3)], mid, [0.36, 0.44, 0.41]);
    // what one knows it by from afar: the green nets on the scaffold, the bulb in front of the stem, the mast (each just inside the real one)
    for (const e of [-1, 1]) for (const [u, v, h0, h1] of [[18.6, 20.5, 6.2, 10.5], [18.6, 20.5, 10.5, 16.95], [20.5, 22.4, 1.9, 4.05]]) { const x = X + e * 15.28; for (const from of [X, X + e * 60]) G.side([[x, y + h0, u], [x, y + h0, v], [x, y + h1, v], [x, y + h1, u]], [from, y + 8, 21], from === X ? [0.24, 0.62, 0.53] : [0.17, 0.44, 0.38]); }
    { const ring = (q, k) => Array.from({ length: 6 }, (_, i) => [X + 0.88 * k * Math.cos(i * Math.PI / 3), y + 3.35 + 1.1 * k * Math.sin(i * Math.PI / 3), 38 - q]), R = [ring(-0.98, 0.2), ring(-0.1, 1.3), ring(1.9, 1.55), ring(5, 1.25), ring(9, 0.1)]; for (let j = 1; j < 5; j++) for (let i = 0; i < 6; i++) G.side([R[j - 1][i], R[j - 1][(i + 1) % 6], R[j][(i + 1) % 6], R[j][i]], [X, y + 3.35, 37], RED); }
    for (const e of [-1, 1]) { const u = X + e * 12.4, v = X + e * 15.26; for (let k = 0; k < 8; k++) G.side([[u, y + 1.87 + k * 2.15, 18.62], [v, y + 1.87 + k * 2.15, 18.62], [v, y + 1.87 + k * 2.15, 22.38], [u, y + 1.87 + k * 2.15, 22.38]], [X, y - 9, 20], [0.66, 0.55, 0.40]); for (const z of [18.6, 20.5, 22.4]) G.side([[v, y, z - 0.05], [v, y, z + 0.05], [v, y + 18, z + 0.05], [v, y + 18, z - 0.05]], [X, y, 20], [0.9, 0.92, 0.95]); }
    for (const [u, v, h0, h1] of [[X - 0.2, 32, 14.9, 21]]) G.side([[u, y + h0, v - 0.2], [u, y + h0, v + 0.2], [u, y + h1, v + 0.12], [u, y + h1, v - 0.12]], [X + 1, y + 18, v], [1, 1, 0.97]);
  }
  G.done(); return { things, water };
}
export default {
  id: 'liman', kind: 'city', cam: { pitch: 5, up: 1.75, dist: 8.8 }, look: 'liman', surface: 'asphalt', tiles: ['asphalt', 'concrete', 'kerb', 'quay', 'step', 'waves'], kits: ['crowd_liman', 'liman', 'street_liman', 'port'],
  street: { joint: { tar: true, tile: 'asphalt', z0: -4.42, z1: 1.79 }, section: harbour() }, yard: { tile: 'concrete', low: [0.79, 0.785, 0.76] }, wind: { x: 1, z: 0.4, strength: 1 }, wet: { share: 0.19, damp: 0.60, long: 1.5, oil: 0.4, dark: [0.68, 0.665, 0.645], seed: 3 }, grade: { bloom: 0.3 }, skyArea: [-36, 124, -28, 52],
  prepare(track) { const m = track.marks.find((q) => q.type === 'sea'); quay = m ? m.x - 12 : 1e9; this.water = m ? m.y : -90; this.street.tide = m ? m.y : undefined; },
  brine: { glint: new Vector3(0.55, 0.77, 0.30).normalize() },
  dispose(w) { w.distant?.dispose(); w.shore?.dispose(); },
  smash: { barrel: { props: ['barrel'], name: 'Varil', colors: ['#d8d5cc', '#8a4a2c', '#b9b4a8'], bits: 9, sound: 'crate' } },
  build(w) {
    w.yards = yards(w, w.street);
    const T = w.track, GANTRY = T.gantry || CRANES, r = () => w.r(), pick = (a) => a[Math.floor(r() * a.length)], any = (...n) => n.filter((k) => w.kits.has(k)), roofs = (T.objects || []).filter((o) => o.solid || o.model === 'container_ramp'), on = (q) => roofs.some((o) => q > o.x - 9 && q < (o.solid || o.x + 6) + 6), basin = (T.marks.find((q) => q.type === 'sea') || { x: 1e9 }).x, wet = (q) => w.yards.water.some(([a, b]) => q > a - 3 && q < b + 2.5);
    // the water: what stands in it (outline where it is cut, what is seen of it in the water) gets foam and a reflection
    const waves = w.tiles.texture('waves'); waves.userData.plain = true; waves.anisotropy = Math.min(waves.anisotropy, 2); const fleet = [['ship_bow', 70, 38], ['tug', -14, 13], ['boat_a', 8, 9], ['boat_b', 30, 8], ['boat_c', 48, 14], ['boat_a', 84, 10], ['tug', 120, 20], ['boat_b', 104, 9]], end = Math.max(...T.line.x), box = (a, b, c, d) => [[a, c], [b, c], [b, d], [a, d]], half = [[-1, 0.48], [-0.76, 0.79], [-0.52, 0.93], [-0.1, 1], [0.27, 0.94], [0.52, 0.74], [0.76, 0.45], [1, 0.12]];
    const HULL = { boat_a: [-3.4, 3.1, 0.9, '#4d7698', 2.6], boat_b: [-3.9, 3.1, 0.9, '#8f4a42', 2.4], boat_c: [-3.4, 3.1, 0.9, '#7f8448', 2.6], tug: [-6.7, 6.0, 2.0, '#8a7a45', 5] }, shape = (x, z, [a, b, h]) => [...half.map(([u, v]) => [x + (a + b) / 2 + u * (b - a) / 2, z - v * h]), ...half.map(([u, v]) => [x + (a + b) / 2 + u * (b - a) / 2, z + v * h]).reverse()];
    if (basin < 1e9) sea(w, { x0: T.x0 - 60, x1: T.finishX + 300, z0: -340, z1: 340, y: this.water, near: { x0: basin - 40, x1: T.finishX + 130, z0: -46, z1: 98 }, map: waves, ...this.brine, shore: shoreMap([
      { p: box(T.line.x[T.line.surf.lastIndexOf('water') + 1], end, -60, 2.05), c: '#1f5768', foam: 4.2, shade: 3, side: 3 }, ...(T.objects || []).filter((o) => o.model === 'barge_deck_20').map((o) => ({ p: box(o.x - 10, o.x + 10, (o.z || 0) - 5.4, (o.z || 0) + 1.28), c: '#3a3330', foam: 0.5, shade: 2, side: 1.8 })),
      { p: box(basin + PIER[0], basin + PIER[1], PIER[2], PIER[3]), c: '#4a5556', foam: 1.1, shade: 5, side: 3 },
      ...fleet.filter(([n]) => HULL[n]).map(([n, dx, z]) => ({ p: shape(basin + dx, z, HULL[n]), c: HULL[n][3], foam: 0.32, shade: HULL[n][4], side: 0.8 })),
    ], { x0: basin - 4, x1: T.finishX + 90, z0: -8, z1: 50 }) });
    terminal(w, this.water, T);
    // what stands in both yards (worked out with their ground: yards())
    w.placer.max = Math.max(w.placer.max || 40, 200); for (const [n, { low, ...o }] of w.yards.things) { const e = w.put(n, o); if (e && low) e.low = e.noshade = true; /* only seen from behind */ }
    GANTRY.forEach((q, i) => w.put('gantry', { x: q, y: T.street(q), tint: STEEL[i % 3], order: 7 }));
    for (const [n, dx, z] of fleet) { const e = w.put(n, { x: basin + dx, y: this.water + (n === 'ship_bow' ? PIER_UP : 0), z, order: 7 }); if (e) { e.low = true; e.noshade = true; } }
    // race dressing
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: T.finishX, order: 2 }); for (const c of T.checkpoints) { w.put('checkpoint_gate', { x: c.x, order: 2 }); if (!on(c.x) && !wet(c.x)) w.crowd(c.x + 0.8, c.x + 6.5); }
    for (const f of T.features) { if (f.kind !== 'gap' || on(f.lipX)) continue; const u = f.lipX - 6.5; w.put('sign_ramp', { x: u - 2, z: -4.7, dy: 0.13 }); for (let i = 0; i < 3; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: u + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(u - 1.2, u + 6.4); }
    for (let i = 0; i < 9; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: T.finishX + 2.2 + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(T.finishX + 0.3, T.finishX + 23.6);
    const free = []; for (const f of T.features) if (f.type === 'stairs' || f.kind) free.push([(f.x0 ?? f.lipX) - 6, (f.x1 ?? f.lipX) + 4]); const busy = (q) => wet(q) || on(q) || free.some(([a, b]) => q > a && q < b);
    const small = any('bollard', 'barrels', 'cable_drum', 'tyre_stack', 'pallet_stack', 'big_bag', 'rope_coil', 'welding_set', 'forklift', 'sign_crane', 'sign_water', 'lifebuoy_post', 'fence_panel', 'twistlock_bin', 'cone', 'graffiti_panel', 'traffic_light', 'bollard_twin', 'container', 'bicycle_city', 'crash_mat', 'tyre_wall', 'gas_bottles', 'notice_board'); let last = '', edge = -1e9; const MAST = 23, m0 = T.x0 + 5, near = (q) => m0 + Math.round((q - m0) / MAST) * MAST;      // (every lamp has free ground round its foot, and nothing stands in the next thing)
    for (let q = T.x0 + 9; q < T.finishX + 34; q += 3.6 + r() * 3.6) { if (busy(q)) continue; const list = small.filter((n) => n !== last), n = pick(list), h = w.kits.get(n).w / 2; q = Math.max(q, edge + h + 0.3); const lamp = near(q); if (Math.abs(q - lamp) < h + 0.8) q = lamp + h + 0.8; if (busy(q)) continue; last = n; edge = q + h; w.put(n, { x: q, z: -5.4, dy: 0.13 }); }
    w.parked(['pickup_loaded', 'van_delivery', 'refuse_lorry', 'forklift'], { step: 34, busy });
    w.every(m0, T.finishX + 40, MAST, 'lamp_mast', (q) => (on(q) || wet(q) || T.checkpoints.some((c) => Math.abs(c.x - q) < 1.6) ? null : { z: -5.0, dy: 0.13 }));
  },
};
