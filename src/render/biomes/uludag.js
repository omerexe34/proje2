// Uludağ: a glorious summer morning in the fir forest above Bursa. Dense corridors with sun between the trunks take turns with
// clearings that open onto forested ridges, the snow-streaked summit and the plain. The zones of the level
// (src/game/levels/uludag.js) decide where the forest closes, where the hillside falls away and where the scenery stands.
import { smoothstep, noise2, lerp, clamp01 } from '../../core/math.js';

// ---------------------------------------------------------------------------------------------- the lie of the land
// view: 1 = the hillside falls away behind the trail and shows the valley; glade: 1 = meadow with the forest standing back
const PLAN = {
  yayla: { view: 1, glade: 0.6 }, orman: {}, kovan: { glade: 1 }, dere: { glade: 0.35 }, orman2: { deep: 1 },
  teleferik: { view: 1, glade: 0.4 }, kulube: { glade: 1, view: 0.35 }, orman3: { deep: 1 }, final: { view: 1, glade: 0.5 },
};
const plans = new WeakMap(); let P = null;                      // P: plan of the trail that is being built (scatter masks have no other way to know)
function planOf(track) {
  if (plans.has(track)) return plans.get(track);
  const n = Math.ceil(track.finishX + 160), x0 = -60, keys = ['view', 'glade', 'deep'], A = Object.fromEntries(keys.map((k) => [k, new Float32Array(n - x0)])), known = track.zones.some((z) => PLAN[z.name]);
  const raw = (x, k) => {
    if (!known) { const v = noise2(x / 95, 3.3, 12), g = noise2(x / 60, 8.8, 13); return k === 'view' ? smoothstep(0.15, 0.4, v) : k === 'glade' ? smoothstep(0.1, 0.4, g) : smoothstep(-0.1, -0.5, v); }
    const Z = track.zones, z = Z.find((q) => x >= q.x0 && x < q.x1) || (x < Z[0].x0 ? Z[0] : Z[Z.length - 1]); return PLAN[z.name]?.[k] || 0;
  };
  for (const k of keys) { const R = new Float32Array(n - x0), r = 9; for (let i = 0; i < R.length; i++) R[i] = raw(i + x0, k); for (let i = 0; i < R.length; i++) { let s = 0, w = 0; for (let j = -r; j <= r; j++) { const q = i + j; if (q < 0 || q >= R.length) continue; const g = 1 - Math.abs(j) / (r + 1); s += R[q] * g; w += g; } A[k][i] = s / w; } }
  const at = (a) => (x) => { const f = Math.max(0, Math.min(a.length - 1.001, x - x0)), i = f | 0; return a[i] + (a[i + 1] - a[i]) * (f - i); };
  const p = { track, view: at(A.view), glade: at(A.glade), deep: at(A.deep), zone: (name) => track.zones.find((z) => z.name === name) };
  plans.set(track, p); return p;
}
// Height above the trail line behind the trail
function farShape(x, z, g) {
  const p = P?.track === g.track ? P : (P = planOf(g.track)), d = -z, v = p.view(x), m = p.glade(x);
  const bumps = 1.0 * smoothstep(2.5, 10, d) * noise2(x / 15, z / 13, 5), big = 3.6 * smoothstep(10, 45, d) * noise2(x / 47, z / 41, 6);
  const forest = 0.15 * d + bumps + big, meadow = 0.03 * d + 0.16 * Math.max(0, d - 15) + 0.5 * bumps + 0.7 * big;
  const valley = 0.35 * bumps - 0.011 * Math.max(0, d - 7.5) ** 1.68 + 0.5 * big * smoothstep(20, 60, d);
  return lerp(lerp(forest, meadow, m), valley, v);
}

// ---------------------------------------------------------------------------------------------- plants
const trees = (x, z) => { const v = P.view(x), m = P.glade(x), d = -z; return smoothstep(-0.8, 0.05, noise2(x / 21, z / 14, 31) + smoothstep(12, 24, d)) * (1 - v * (1 - 0.30 * smoothstep(26, 60, d))) * (1 - m * smoothstep(19, 14, d)); };

export default {
  id: 'uludag', name: 'Uludağ', surface: 'dirt',
  sun: { az: 62, el: 38, color: '#fff0d2', intensity: 6.6, soft: 1.6 },
  ambient: 1.35, fill: { color: '#cfe2ff', intensity: 1.7, az: 165, el: 35 },
  sky: { image: 'uludag.webp', area: [-45, 95, -6, 46.5], top: '#2f6fc4', mid: '#7fb4e6', low: '#dcebf2', below: '#7f9a78', glow: 0.35, glowExp: 40, gain: 1.15 },
  fog: { color: '#bcd9ec', sun: '#fff2d6', density: 0.0016, falloff: 0.03, base: -6, sunExp: 5, sunAmount: 0.5, sunGain: 1.05 },
  cookie: { kind: 'leaves', strength: 0.45, scale: 0.034, wind: 0.35 },
  grade: { exposure: 1.62, sat: 1.16, contrast: 1.07, bloom: 0.7, shafts: 0.55, vignette: 0.18, gain: '#fffcf6', lift: '#010203' },
  wind: { x: 1, z: 0.25, strength: 0.8 }, leaf: { translucency: 0.8 },
  shape: { width: 1.6, smooth: 14, far: farShape, near: (x, z) => 0.12 + 0.30 * (z - 1.6) + 0.35 * noise2(x / 6, z / 5, 8) },
  ground: {
    layers: ['soil', 'forestfloor', 'grass', 'rock'], rough: [0.95, 1, 1, 0.95], tint: ['#e2c8a8', '#ffffff', '#f2ffcf', '#dfe2d8'], wetness: 0.4, macro: 0.30,
    paint(c, o) {
      const open = Math.max(P.view(c.x), P.glade(c.x)), trail = 1 - smoothstep(-0.25, 0.75 + 0.5 * c.n2, c.d), rocky = c.surf === 'rock' ? 1 : 0, steep = smoothstep(0.80, 0.60, c.ny + 0.06 * c.n2), moss = smoothstep(-0.1, 0.45, c.n1 + 0.35 * c.n2 + 0.9 * open);
      o[0] = trail * (1 - rocky * 0.85); o[3] = trail * rocky * 0.9 + steep * (0.5 + 0.7 * trail) + 0.25 * rocky * (1 - trail); const rest = (1 - trail) * (1 - steep * 0.7); o[1] = rest * (1 - moss * 0.85); o[2] = rest * moss * 0.9;
      const sh = lerp(lerp(0.80, 1, smoothstep(12, 0, -c.z)), 1, open), k = (1 + 0.10 * c.n1) * sh * (1 - 0.14 * trail * smoothstep(0.4, -0.9, c.d)); o[4] = k * 1.02; o[5] = k; o[6] = k * 0.96; o[7] = trail * smoothstep(0.1, 0.7, c.n1) * (1 - open);
    },
  },
  preload(world) { P = planOf(world.track); },
  scatter: [
    { kit: 'trees', props: [['fir_a', 3], ['fir_b', 3], ['fir_c', 2]], density: 0.042, z: [-85, -6.5], scale: [0.75, 1.25], sink: 0.15, quality: 'trees', tint: ['#ffffff', '#e6eecb'], vary: 0.25, mask: trees },
    { kit: 'trees', props: ['fir_young'], density: 0.03, z: [-24, -3.8], scale: [0.5, 1.15], lod: [22], vary: 0.25, mask: (x, z) => smoothstep(0.0, 0.5, noise2(x / 9, z / 7, 32)) * (1 - 0.7 * Math.max(P.view(x), P.glade(x))) },
    { kit: 'trees', props: ['snag_a'], density: 0.0014, z: [-40, -9], tilt: 0.18, mask: (x) => 1 - P.view(x) },
    { kit: 'plants', props: [['fern_a', 1], ['fern_b', 1]], density: 1.1, z: [-15, -2.1], scale: [0.6, 1.3], lod: [], cast: false, quality: 'grass', vary: 0.3, mask: (x, z) => smoothstep(-0.25, 0.4, noise2(x / 5, z / 3.4, 33)) * (1 - 0.9 * Math.max(P.view(x), P.glade(x))) },
    { kit: 'plants', props: [['grass_a', 2], ['grass_b', 2]], density: 5.0, z: [-9, -1.7], scale: [0.6, 1.25], lod: [], cast: false, quality: 'grass', align: 0.6, tint: ['#f0f8c8', '#c4d98e'], vary: 0.3, mask: (x, z) => clamp01(smoothstep(-0.4, 0.25, noise2(x / 3.7, z / 2.6, 34)) + 0.5 * Math.max(P.view(x), P.glade(x))) },
    { kit: 'plants', props: [['grass_a', 2], ['grass_b', 2], ['fern_a', 1]], density: 3.4, z: [1.75, 5.2], scale: [0.55, 1.05], lod: [], cast: false, quality: 'grass', align: 0.6, tint: ['#f0f8c8', '#c4d98e'], vary: 0.3 },
    { kit: 'plants', props: [['flowers_yellow', 2], ['flowers_white', 2], ['flowers_purple', 1]], density: 0.7, z: [-12, -1.9], lod: [], cast: false, quality: 'grass', mask: (x, z) => 0.12 + 0.88 * Math.max(P.view(x), P.glade(x)) * smoothstep(-0.1, 0.4, noise2(x / 6, z / 4, 35)) },
    { kit: 'plants', props: ['shrub_a', 'shrub_b'], density: 0.05, z: [-20, -3.2], scale: [0.7, 1.4], lod: [], vary: 0.3 },
    { kit: 'rocks', props: ['rock_a', 'rock_b', 'rock_c', 'rock_d', 'rock_e'], density: 0.08, z: [-14, -1.9], scale: [0.35, 1.2], bias: 2, tilt: 0.5, sink: 0.12, lod: [] },
    { kit: 'rocks', props: ['rock_a', 'rock_c', 'rock_f'], density: 0.09, z: [1.9, 5], scale: [0.3, 0.8], bias: 2, tilt: 0.5, sink: 0.14, lod: [] },
    { kit: 'rocks', props: ['boulder_a', 'boulder_b'], density: 0.0035, z: [-34, -7], scale: [0.5, 1.1], sink: 0.5, lod: [] },
    { kit: 'rocks', props: ['log_a', 'log_b', 'stump_a'], density: 0.007, z: [-18, -3.8], lod: [], sink: 0.02, mask: (x) => 1 - 0.8 * P.view(x) },
  ],
};
