// Galata at night: dark cobbles, warm windows, lamps, neon and the roofs above the lanes. (Drawing: city.js; light: looks.json)
import * as THREE from 'three';
import { halos } from '../halos.js';
const HOUSES = ['galata_a', 'galata_b', 'galata_c', 'galata_d', 'galata_e', 'galata_f', 'house_a_night', 'house_b_night'], LOW = ['house_a_night', 'house_b_night', 'galata_d_low'], CINEMA = 'galata_g';
const WALL = ['#fff3dc', '#f2c98f', '#b4cfd2', '#e3a58c', '#c3d3a8', '#cfbfe4', '#f0b8b4', '#f7ead2'];
const NEON = ['neon_otel', 'neon_kahve', 'neon_dans', 'neon_cicek', 'neon_muzik', 'neon_lokum', 'neon_saat', 'neon_tiyatro', 'neon_plak'], BOARDS = ['sign_firin', 'sign_terzi', 'sign_berber', 'sign_kitap'];
// Signs over the street: on about every second house (`hooks` of the model: [along the front, up, room above]), two of glass tubes to one painted board,
// never a word that hangs on one of the last three, never closer than 4 m. They keep their places in the lists (light bake, halos) but are drawn as one mesh: one draw call.
function signs(w, houses) {
  const last = [], L = []; let was = false, n = 0, at = -1e9;
  for (const e of houses) {
    const H = e.model.hooks || [], go = H.length && w.r() < (was ? 0.2 : 0.85), h = H[Math.floor(w.r() * H.length)]; was = false; if (!go || e.x + h[0] < at + 4) continue; const fits = (k) => w.kits.has(k) && !last.includes(k) && w.kits.get(k).box.max.y <= h[2];
    let list = (n % 3 === 2 ? BOARDS : NEON).filter(fits); if (!list.length) list = [...NEON, ...BOARDS].filter(fits); if (!list.length) continue; const k = list[Math.floor(w.r() * list.length)], s = w.put(k, { x: e.x + h[0], y: e.y + h[1], z: e.z, order: 6 }); if (!s) continue; s.on = false; L.push(s); last.push(k); if (last.length > 3) last.shift(); was = true; at = s.x; n++;
  }
  L.sort((a, b) => a.x - b.x); const P = [], U = [], I = [], ends = [], A = (v) => new THREE.InstancedBufferAttribute(new Float32Array(v), 4); let mat = null;
  for (const e of L) { for (const { geometry: g, material } of e.model.parts) { const p = g.attributes.position.array, o = P.length / 3, m = e.m; mat = mat || material; for (let i = 0; i < p.length; i += 3) for (let r = 0; r < 12; r += 4) P.push(m[r] * p[i] + m[r + 1] * p[i + 1] + m[r + 2] * p[i + 2] + m[r + 3]); for (const v of g.attributes.uv.array) U.push(v); for (const v of g.index.array) I.push(v + o); } ends.push(I.length); }
  if (!mat) return; const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.BufferAttribute(new Uint16Array(U), 2, true)); g.setIndex(I); g.instanceCount = 1; g.setAttribute('iA', A([1, 0, 0, 0])); g.setAttribute('iB', A([0, 1, 0, 0])); g.setAttribute('iC', A([0, 0, 1, 0])); g.setAttribute('iT', A([1, 1, 1, 0]));
  const o = new THREE.Mesh(g, mat); o.name = 'Signs'; o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = 6; w.addStatic(o); const X = L.map((e) => e.x);      // only those between the camera and the haze
  w.addUpdater(() => { const x = w.cam.position.x; let a = 0, b = X.length; while (a < b && X[a] < x - 30) a++; while (b > a && X[b - 1] > x + 130) b--; const i = a ? ends[a - 1] : 0; g.setDrawRange(i, (b ? ends[b - 1] : 0) - i); o.visible = b > a; });
}
// The house with the roof garden as it stands in the lower quarter: whatever rises above the parapet is pressed flat. From 26 m on a house is a box with pictures of itself (kits.js boxes),
// and the chimneys, painted on its left and right wall too, stood up there as orange boards.
function garden(kits) {
  if (kits.has('galata_d_low')) return; const M = kits.without('galata_d', 'galata_d_low', () => false), TOP = 14.6, low = (y) => (y > TOP ? TOP + (y - TOP) * 0.06 : y), done = new Map(); if (!M) return;
  for (const p of [M.parts, M.far, M.mini].flatMap((l) => l || [])) { const a = p.geometry.attributes.position; if (!done.has(a)) { const b = a.clone(); for (let i = 0; i < b.count; i++) b.setY(i, low(b.getY(i))); done.set(a, b); } p.geometry.setAttribute('position', done.get(a)); }
  M.box = M.box.clone(); M.box.max.y = low(M.box.max.y); if (M.glow) M.glow = M.glow.map(([x, d, u, ...rest]) => [x, d, low(u), ...rest]);
}
const YARD = { z0: -25, z1: -6.4, h: 0.13, tile: 'darkslab', wall: 'darkslab', yard: true, tint: '#2c2e40' };
const GROUND = [[2, 14.5, -6], [14.5, 46, -12.5]].map(([z0, z1, h]) => ({ z0, z1, h, tile: 'darkslab', wall: 'darkslab', yard: true, tint: '#4b4540' }));   // gardens and courts of the lower quarter, below the wall: worn grey stone, which the evening sky colours by itself
const lanes = (tile) => [YARD, { z0: -6.4, z1: -4.62, h: 0.13, tile: 'darkslab' }, { z0: -4.62, z1: -4.42, h: 0.13, tile: 'kerb', face: { tile: 'kerb', h: 0.13 } }, { z0: -4.42, z1: 1.78, tile, feet: true }, { z0: 1.78, z1: 2.1, h0: 0 /* (leans: through a step of 15 mm one saw the gardens below as a bright line) */, h: 0.015, tile: 'kerb' }, ...GROUND];
const front = { tile: 'stonewall', edgeTile: 'kerb', edge: 0.26, h: 0.015, z: 2.1, deep: 6.5 };
const SEC = { lane: { lanes: lanes('cobble'), front, wall: 'stonewall', riser: 'kerb' }, step: { lanes: [YARD, { z0: -6.4, z1: 2.1, tile: 'darkstep', feet: true }, ...GROUND], front: { ...front, edge: 0.17, h: 0 }, wall: 'stonewall', riser: 'kerb', stepTile: 'darkstep' } };
export default {
  id: 'galata', kind: 'city', yards: 130, deep: 320, near: 17, err: 0.12, boxAt: 36, cam: { pitch: 5, up: 1.75, dist: 8.8 }, contact: true /* dark ground under cars and ramps (contact.js) */, look: 'istanbul', dim: { play_istanbul: [2.7, 2.25, 1.9] } /* what stands in the way must be seen in time at night too */, surface: 'cobble', tiles: ['cobble', 'darkslab', 'darkstep', 'kerb', 'stonewall'],
  // floors of the roofs, sharp under the wheels (tools/bake/roof_tiles.py): the baked picture below gives only light and stains; 4 cm under the surface, so that the kerb stones stay out of it
  pave: { roof_terrace_7: ['terracotta', -0.04], roof_terrace_11: ['tomettes', -0.04], roof_dome_bath: ['darkslab', -0.04], roof_neon_10: ['felt', -0.04], roof_step_9: ['terracotta', -0.07] }, kits: ['crowd_galata', 'galata', 'street_istanbul'],
  street: { section: (surf, x, g) => (g.step ? SEC.step : SEC.lane) }, wind: { x: 1, z: 0.3, strength: 0.5 }, rain: { at: [[0, 0.5], [45, 0.62], [105, 0.82], [160, 0.58], [215, 0.85], [285, 0.52], [350, 0.8], [405, 0.6], [470, 0.85], [560, 0.5]], flash: 24, side: 0.4 }, wet: { share: 0.18, damp: 0.85, lamps: 1.2, clouds: 0.15, vivid: 1.15, glit: [0.18, '#cdd6ff'], seed: 4 }, grade: { bloom: 0.6, threshold: 0.8, vignette: 0.25 }, skyArea: [-36, 124, -28, 52],
  smash: { crate: { props: ['crate_orange', 'crate_tomato', 'crate_lemon', 'hay_bale'], name: 'Kasa' } },
  build(w) {
    const { wall: WL = WALL, houses: HS = HOUSES, far = true } = w.biome.alt || {}, T = w.track, r = () => w.r(), any = (...n) => n.filter((k) => w.kits.has(k)), roofs = (T.objects || []).filter((o) => o.solid), on = (q, a = 5) => roofs.some((o) => q > o.x - a && q < o.solid + a);
    // houses behind the lane; behind the roofs the row stands further back, so that the roof props have the sky or a wall behind them
    // (each house is one of those that were not seen for longest, never one of the last three; no colour twice in a row; the picture house comes only every 170 m)
    const row = [], seen = any(...HS), hues = [], hue = () => { if (!hues.length) { const l = hues.last; hues.push(...WL); for (let i = 7; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [hues[i], hues[j]] = [hues[j], hues[i]]; } if (hues[7] === l) hues.unshift(hues.pop()); } return (hues.last = hues.pop()); };
    const house = (to, over) => { const l = seen.slice(0, -3).filter((n) => x + w.span(n) <= to + 0.4).slice(0, 4), n = l[Math.floor(r() * l.length)]; if (!n) return false; seen.push(...seen.splice(seen.indexOf(n), 1)); row.push(...w.row(x, x + w.span(n), { list: [n], tints: [hue()], z: over ? -9.4 : -6, step: over ? -3 : 0 })); x = w.rowEnd; return true; };
    let x = T.x0 + 2, film = x - 120; while (x < T.finishX + 44) { const over = on(x + 4, 2), n = over ? 9 : 20 + r() * 16; let e = x + 7; while (e < x + n && on(e + 4, 2) === over) e += 3; const cine = !over && x - film > 170 && w.kits.has(CINEMA) ? w.row(x, x + 9.4, { list: [CINEMA], tints: ['#fff3dc'], z: -6 }) : []; if (cine.length) { film = x; x = w.rowEnd; e = Math.max(e, x + 7); row.push(...cine); }
      const from = x, to = Math.max(e, x + 7); while (x < to - 2 && house(to, over)); x = Math.max(x, from + 5) + (r() < 0.25 ? 1.6 : 0); }
    signs(w, row); w.closing(x, { list: HS, tints: WL, trees: ['tree_plane', 'tree_fig'], wall: 'side_wall_9', up: 1.1 });
    for (const e of w.row(T.x0 - 20, T.finishX + 90, { list: HS, tints: WL, z: -27, step: 2 })) e.plain = e.flat = true;
    if (far) w.put('tower_galata', { x: T.startX + 74, z: -34, dy: -2, order: 7 }); w.put('mosque_far', { x: T.finishX + 120, z: -96, dy: -16, order: 8 });
    garden(w.kits); w.lower([[13.6, -4.4], [27, -10]], { ground: [-6, -12.5], yard: false, green: ['tree_fig', 'tree_plane'], list: LOW, tints: WL });
    w.put('start_gate', { x: T.startX + 1.2, order: 2 }); w.put('finish_arch', { x: T.finishX, order: 2 }); for (const c of T.checkpoints) { w.put('checkpoint_gate', { x: c.x, order: 2 }); if (!on(c.x)) w.crowd(c.x + 0.8, c.x + 6.5); }
    for (const f of T.features) { if (f.kind !== 'gap' || on(f.lipX)) continue; const u = f.lipX - 6.5; w.put('board_jump', { x: u - 2, z: -4.7, dy: 0.13 }); for (let i = 0; i < 3; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: u + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(u - 1.2, u + 6.4); }
    for (let i = 0; i < 9; i++) w.put(any('crowd_barrier', 'crowd_barrier_b'), { x: T.finishX + 1.5 + i * 2.6, z: -4.62, dy: 0.13 }); w.crowd(T.finishX + 0.3, T.finishX + 23.6);
    const free = []; for (const f of T.features) if (f.type === 'stairs' || f.kind) free.push([(f.x0 ?? f.lipX) - 6, (f.x1 ?? f.lipX) + 4]); const busy = (q) => on(q) || free.some(([a, b]) => q > a && q < b);
    const post = (q) => { const d = (((q - T.x0 - 5) % 13) + 13) % 13; return d < 0.8 || d > 12.2; }, cars = w.bays(['car_taxi', 'car_saloon', 'car_city', 'car_taxi', 'car_saloon'], { step: 36, busy: (q) => busy(q) || post(q) });      // between the lamps
    const small = any('cafe_set', 'bench_iron', 'scooter', 'bicycle_city', 'letter_box', 'hydrant', 'chestnut_cart', 'simit_cart', 'notice_board', 'trash_bags', 'cat_house', 'book_boxes', 'moped_crate', 'flower_stand', 'bicycle_old'); let last = '';
    for (let q = T.x0 + 9; q < T.finishX + 34; q += 4.6 + r() * 4) { if (busy(q) || cars(q, 1)) continue; const list = small.filter((n) => n !== last), n = list[Math.floor(r() * list.length)]; last = n; w.put(n, { x: q, z: -5.4, dy: 0.13 }); }
    w.across(['bulbs_cross', 'garland_cross', 'laundry_cross'], { step: 34, busy });
    // right at the kerb (further in, every third one stood in an awning); the grocer's reaches over the kerb, there the lamp stands beside it
    const shade = w.placer.all('house_b_night'); w.every(T.x0 + 5, T.finishX + 40, 13, 'lamp_double', (q) => { if (on(q, 1)) return null; const e = shade.find((e) => q > e.x0 - 0.2 && q < e.x1 + 0.2), p = e && [e.x0 - 0.35, e.x1 + 0.35].filter((p) => !cars(p, 0.4) && !on(p, 1)).sort((a, b) => Math.abs(a - q) - Math.abs(b - q))[0]; return { z: q > T.finishX && q < T.finishX + 25 ? -5.25 /* (behind the barriers, not through them) */ : -4.7, dy: 0.13, dx: p === undefined ? 0 : p - q }; });
    w.every(T.x0 + 11.5, T.finishX + 40, 26, 'lamp_double', (q) => (on(q, 1) || w.lens(q) || free.some(([a, b]) => q > a + 5 && q < b - 3) ? null : { z: 2.45, y: w.H(q, 0) + 0.035, order: 1 }));     // on the outer edge of the wall and far apart: never between camera and rider for long
    for (const e of [...w.placer.all('lamp_double')]) if (e.z === 2.45) w.put('lamp_pier', { x: e.x, y: e.y - 0.035, z: e.z, order: 1 });     // each on a pier of its own that grows out of the wall
    // strings of bulbs along the lane, on arms in the walls (both ends on a house, never in the canopy of the picture house), half way between two lamps
    const wall = (q) => row.some((h) => h.z === -6 && h.model.name !== CINEMA && q > h.x + 0.25 && q < h.x + w.span(h.model.name) - 0.25);
    for (let q = T.x0 + 22; q < T.finishX; q += 30 + r() * 18) { const u = [0, 13, -13].map((d) => T.x0 + 11.5 + Math.round((q - T.x0 - 11.5) / 13) * 13 + d).find((v) => !on(v, 9) && wall(v - 3) && wall(v + 3) && !w.placer.all('bulbs_wall').some((e) => Math.abs(e.x - v) < 14)); if (u !== undefined) w.put('bulbs_wall', { x: u, z: -6, dy: 4.35, slope: (w.H(u + 3, -6) - w.H(u - 3, -6)) / 6 }); }
    // small things are left out where they would be less than about eleven points high (metres from the camera), and all of them are drawn together (light)
    for (const [n, d] of [['hydrant', 50], ['cat_house', 55], ['trash_bags', 55], ['bench_iron', 62], ['book_boxes', 65], ['cafe_set', 70], ['bicycle_', 70], ['letter_box', 75], ['scooter', 75], ['moped_crate', 80], ['flower_stand', 90], ['notice_board', 95], ['chestnut_cart', 105], ['simit_cart', 105], ['crate_', 60], ['bulbs_wall', 105], ['lamp_pier', 95], ['tree_bed', 30], ['yard_set', 46]]) for (const k of w.kits.like(n)) Object.assign(w.kits.get(k), { until: d, light: true, unseen: true });      // (unseen: not in the mirror, a picture as wide as two fingers, up to 20 000 triangles)
    for (const n of w.kits.like('laundry_cross', 'garland_cross', 'bulbs_cross', 'board_jump', 'hay_')) w.kits.get(n).unseen = true;
    halos(w);
  },
};
