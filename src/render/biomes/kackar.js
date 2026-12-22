// Kaçkar: after the rain in the green highlands above the Black Sea. The trail starts on a ridge over a sea of clouds, dives
// through the mist (yayla village, stone bridge, spruce forest) and comes out below it between tea terraces and a wild stream.
import * as THREE from 'three';
import { smoothstep, noise1, noise2, lerp, clamp, clamp01, rng, damp } from '../../core/math.js';

// ------------------------------------------------------------------------------------------------ the lie of the land
// Every part of the trail (named zones of the level) has its own hillside: slope s1 up to distance d1 behind the trail, s2 up to d2, s3 beyond.
const PARTS = {
  sirt:  { s1: 0.00, d1: 8,  s2: -0.66, d2: 70, s3: -0.45, amp: 0.7, forest: 0.0, open: 1.0, tea: 0, mist: 0.25 },
  yayla: { s1: 0.02, d1: 25, s2: -0.52, d2: 70, s3: -0.45, amp: 0.45, forest: 0.12, open: 0.9, tea: 0, mist: 0.35 },
  kopru: { s1: 0.24, d1: 20, s2: 0.55,  d2: 48, s3: 0.25, amp: 0.9, forest: 0.75, open: 0.25, tea: 0, mist: 0.9 },
  orman: { s1: 0.16, d1: 22, s2: 0.30,  d2: 60, s3: 0.10, amp: 1.0, forest: 1.0, open: 0.0, tea: 0, mist: 1.0 },
  cay:   { s1: 0.30, d1: 27, s2: -0.25, d2: 60, s3: -0.4, amp: 0.5, forest: 0.1, open: 0.6, tea: 1, mist: 0.35 },
  dere:  { s1: 0.12, d1: 16, s2: 0.42,  d2: 50, s3: 0.3, amp: 0.9, forest: 0.45, open: 0.6, tea: 0, mist: 0.5 },
};
const KEYS = Object.keys(PARTS.sirt), soft = (u, r) => (u <= -r ? 0 : u >= r ? u : (u + r) * (u + r) / (4 * r));
function blur(a, s) { let b = a; const r = Math.max(1, Math.round(s * 0.94)), n = a.length; for (let p = 0; p < 3; p++) { const o = new Float32Array(n); let sum = 0; const g = (i) => b[i < 0 ? 0 : i >= n ? n - 1 : i]; for (let i = -r; i <= r; i++) sum += g(i); for (let i = 0; i < n; i++) { o[i] = sum / (2 * r + 1); sum += g(i + r + 1) - g(i - r); } b = o; } return b; }

const plans = new WeakMap();
class Plan {
  constructor(track) {
    this.track = track; const x0 = this.x0 = track.x0, n = this.n = Math.ceil((track.n - 1) * 0.2) + 1, zones = track.zones.filter((z) => PARTS[z.name]), at = (x) => PARTS[(zones.find((z) => x < z.x1) || zones[zones.length - 1]).name];
    for (const k of KEYS) { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = at(x0 + i)[k]; this['p_' + k] = blur(a, 8); }
    // gorges: the bridge, the last canyon and the brooks. The hillside is cut open along them.
    this.cuts = []; const D = track.decks;
    for (const m of track.marks) {
      if (m.type === 'kemer') { const d = D.find((q) => q.style === 'kemer'); this.cuts.push({ kind: 'kemer', x0: d.x0 + 1.5, x1: d.x1 - 0.5, wall: 27, keep: 0.34, wide: (q) => 1 - 0.18 * smoothstep(4, 26, q), bend: (q) => 1.5 * Math.sin(q / 9) }); }
      if (m.type === 'brook') this.cuts.push({ kind: 'brook', x0: m.x - 1, x1: m.x + m.w + 1, wall: 0, keep: 0.8, wide: (q) => 1 + 0.004 * q, bend: (q) => 1.4 * Math.sin(q / 6 + m.x) * smoothstep(2, 8, q) + q * 0.12 });
    }
    for (const f of track.features) if (f.type === 'canyon') this.cuts.push({ kind: 'dere', x0: f.lipX, x1: f.lipX + f.gap, wall: 0, keep: 1, f, wide: (q) => 1 + 0.018 * q, bend: (q) => 3.2 * Math.sin(q / 15) - q * 0.10 });
    const raw = new Float32Array(n); for (let i = 0; i < n; i++) raw[i] = track.height(x0 + i);
    for (const c of this.cuts) { c.y0 = track.height(c.x0 - 0.4); c.y1 = track.height(c.x1 + 0.4); c.xc = (c.x0 + c.x1) / 2; let lo = 1e9; for (let x = c.x0; x < c.x1; x += 0.4) lo = Math.min(lo, track.height(x)); c.floor = lo; c.depth = (c.y0 + c.y1) / 2 - lo; for (let i = Math.floor(c.x0 - x0); i <= Math.ceil(c.x1 - x0); i++) raw[i] = lerp(c.y0, c.y1, clamp01((x0 + i - c.x0) / (c.x1 - c.x0))); }
    this.L = blur(raw, 8);
  }
  at(a, x) { const f = clamp(x - this.x0, 0, this.n - 1.001), i = f | 0; return lerp(a[i], a[i + 1], f - i); }
  p(k, x) { return this.at(this['p_' + k], x); }
  line(x) { return this.at(this.L, x); }
  // How deep the ground is cut at (x, z), 0 outside of gorges
  cut(x, z) {
    let v = 0; const d = Math.abs(z);
    for (const c of this.cuts) {
      const m = z < 0 ? c.bend(d) : 0, u = c.xc + (x - c.xc - m) / (z < 0 ? c.wide(d) : 1); if (u <= c.x0 || u >= c.x1) continue; const rim = lerp(c.y0, c.y1, (u - c.x0) / (c.x1 - c.x0));
      let k = Math.max(0, rim - this.track.height(u)); if (c.wall) k *= lerp(1, c.keep, smoothstep(c.wall - 1.5, c.wall + 2.5, d)); else if (c.keep < 1) k *= lerp(1, c.keep, smoothstep(3, 16, d)); if (k > v) v = k;
    }
    return v;
  }
  hill(x, z) {
    const d = -z, s1 = this.p('s1', x), s2 = this.p('s2', x), d1 = this.p('d1', x), amp = this.p('amp', x);
    let h = s1 * d + (s2 - s1) * soft(d - d1, 5) + (this.p('s3', x) - s2) * soft(d - this.p('d2', x), 14);
    h += amp * (1.0 * smoothstep(2.5, 10, d) * noise2(x / 15, z / 13, 5) + 3.6 * smoothstep(10, 45, d) * noise2(x / 47, z / 41, 6));
    return this.line(x) + h - this.cut(x, z);
  }
}
export const plan = (track) => { let p = plans.get(track); if (!p) plans.set(track, p = new Plan(track)); return p; };
let P = null;                                                       // the plan of the trail that is loaded (masks need it)

const patch2 = (x, z, a, b, s, lo, hi) => smoothstep(lo, hi, noise2(x / a, z / b, s));
export default {
  id: 'kackar', name: 'Kaçkar', surface: 'dirt',
  sun: { az: 48, el: 34, color: '#fff0d6', intensity: 5.6, soft: 2.2 },
  ambient: 1.55, fill: { color: '#dbe9f5', intensity: 1.5, az: 165, el: 38 },
  sky: { image: 'kackar.webp', top: '#7fa9cf', mid: '#c9dbe6', low: '#f4f7f6', below: '#dfe8ea', glow: 0.5, glowExp: 30, gain: 1.12 },
  fog: { color: '#d3e2e6', sun: '#fff6e4', density: 0.0042, falloff: 0.045, base: -7, sunExp: 4, sunAmount: 0.6, sunGain: 1.12 },
  cookie: { kind: 'clouds', strength: 0.32, scale: 0.011, wind: 0.7 },
  grade: { exposure: 1.32, sat: 1.18, contrast: 1.05, bloom: 0.6, shafts: 0.5, vignette: 0.18, gain: '#fdfffb', lift: '#020504' },
  wind: { x: 1, z: 0.25, strength: 0.75 }, leaf: { translucency: 0.95 },
  dust: { dirt: { puff: ['#8a7358', '#6f5a43'], clod: ['#33241a', '#4b3525'], amount: 0.55, track: '#1c130c' }, grass: { puff: ['#7f8a5e', '#6c7350'], clod: ['#3f6124', '#2f2417'], amount: 0.5, track: '#1f2410' }, track: '#1c130c' },
  shape: {
    width: 1.6, smooth: 14,
    far: (x, z, g) => plan(g.track).hill(x, z) - g.smooth(x),
    near: (x, z) => 0.12 + 0.30 * (z - 1.6) + 0.35 * noise2(x / 6, z / 5, 8),
  },
  ground: {
    layers: ['soil', 'forestfloor', 'grass', 'rock'], rough: [0.9, 1, 1, 0.8], tint: ['#a08d7c', '#d5d8c0', '#e2f0c4', '#b9c0bc'], wetness: 0.85, macro: 0.26,
    paint(c, o) {
      const p = plan(this.g.track), trail = 1 - smoothstep(-0.25, 0.75 + 0.5 * c.n2, c.d), rocky = c.surf === 'rock' ? 1 : 0, wood = p.p('forest', c.x), tea = p.p('tea', c.x), cut = p.cut(c.x, c.z);
      const steep = smoothstep(0.78, 0.56, c.ny + 0.08 * c.n2), gorge = smoothstep(0.8, 3.5, cut), stone = Math.max(steep, gorge * smoothstep(0.97, 0.80, c.ny + 0.05 * c.n1));
      const moss = lerp(1, smoothstep(-0.25, 0.4, c.n1 + 0.35 * c.n2), wood);
      o[0] = trail * (1 - rocky * 0.9); o[3] = trail * rocky + stone * (0.6 + 0.8 * trail) + 0.2 * rocky * (1 - trail); const rest = (1 - trail) * (1 - stone * 0.85);
      o[1] = rest * wood * (1 - moss * 0.75); o[2] = rest * lerp(1, 0.25 + 0.75 * moss, wood); o[0] += rest * tea * 0.5 * smoothstep(-2, -4, c.z);
      // greens from yellowish to deep, a little darker into the distance of the forest
      const g = o[2] / (o[0] + o[1] + o[2] + o[3] + 1e-4), y = c.n1 * 0.5 + 0.5, sh = lerp(1, lerp(0.74, 1, smoothstep(14, 0, -c.z)), wood), k = (1 + 0.10 * c.n1) * sh * (1 - 0.16 * trail * smoothstep(0.4, -0.9, c.d)) * (1 - 0.22 * gorge);
      o[4] = k * lerp(1.0, 0.86 + 0.34 * y, g); o[5] = k * lerp(1.0, 0.98 + 0.10 * y, g); o[6] = k * lerp(0.98, 0.80 + 0.16 * (1 - y), g);
      o[7] = clamp01(trail * smoothstep(-0.05, 0.55, c.n1 + 0.2 * c.n2) + stone * 0.8 + gorge * 0.6);
    },
  },
  scatter: [
    // spruce forest, thinning out towards the ridge
    { kit: 'trees', props: [['fir_a', 3], ['fir_b', 3], ['fir_c', 2]], density: 0.036, z: [-85, -7], scale: [0.7, 1.2], sink: 0.2, quality: 'trees', tint: ['#f4fff0', '#cfe0c4'], vary: 0.25, mask: (x, z) => { const f = P.p('forest', x), d = -z; return (f * smoothstep(-0.7, 0.05, noise2(x / 21, z / 14, 31) + smoothstep(12, 26, d)) + (1 - f) * smoothstep(20, 34, d) * smoothstep(0.0, 0.35, noise2(x / 24, z / 17, 35)) * (1 - P.p('tea', x) * smoothstep(40, 30, d))) * (P.cut(x, z) > 0.6 ? 0 : 1); } },
    { kit: 'trees', props: ['fir_young'], density: 0.03, z: [-26, -3.8], scale: [0.45, 1.1], lod: [22], vary: 0.25, mask: (x, z) => (0.15 + 0.85 * P.p('forest', x)) * (1 - P.p('tea', x)) * patch2(x, z, 9, 7, 32, 0.05, 0.5) * (P.cut(x, z) > 0.4 ? 0 : 1) },
    { kit: 'trees', props: ['beech_a', 'beech_b'], density: 0.007, z: [-60, -9], scale: [0.6, 1.0], sink: 0.15, quality: 'trees', vary: 0.2, tint: ['#f2ffd8', '#d8f0b0'], mask: (x, z) => clamp01(P.p('forest', x) * 0.4 + (P.p('open', x) < 0.75 ? 0.6 : 0)) * patch2(x, z, 19, 15, 36, 0.0, 0.4) * (P.cut(x, z) > 0.6 ? 0 : 1) },
    { kit: 'plants', props: ['rhododendron_a'], density: 0.045, z: [-24, -2.9], scale: [0.7, 1.35], lod: [], vary: 0.2, quality: 'trees', mask: (x, z) => (1 - 0.9 * P.p('tea', x)) * patch2(x, z, 11, 8, 37, 0.12, 0.45) * (P.cut(x, z) > 0.5 ? 0 : 1) },
    { kit: 'plants', props: [['fern_a', 1], ['fern_b', 1]], density: 1.1, z: [-15, -2.1], scale: [0.6, 1.3], lod: [], cast: false, quality: 'grass', vary: 0.3, tint: ['#f4ffd8', '#cfe8a8'], mask: (x, z) => (0.12 + 0.88 * P.p('forest', x)) * (1 - P.p('tea', x)) * patch2(x, z, 5, 3.4, 33, -0.2, 0.4) },
    { kit: 'plants', props: [['grass_a', 2], ['grass_b', 2]], density: 5.4, z: [-10, -1.7], scale: [0.6, 1.25], lod: [], cast: false, quality: 'grass', align: 0.6, tint: ['#f0ffc0', '#b4d67c'], vary: 0.3, mask: (x, z) => lerp(1, patch2(x, z, 3.7, 2.6, 34, -0.35, 0.25), 0.35 + 0.65 * P.p('forest', x)) * (P.cut(x, z) > 1 ? 0.2 : 1) },
    { kit: 'plants', props: [['grass_a', 2], ['grass_b', 2], ['fern_a', 1]], density: 3.4, z: [1.75, 5.2], scale: [0.5, 1.0], lod: [], cast: false, quality: 'grass', align: 0.6, tint: ['#f0ffc0', '#b4d67c'], vary: 0.3 },
    { kit: 'plants', props: [['flowers_yellow', 2], ['flowers_white', 3], ['flowers_purple', 3]], density: 0.75, z: [-10, -1.9], lod: [], cast: false, quality: 'grass', mask: (x, z) => (0.12 + 0.88 * smoothstep(0.5, 0.95, P.p('open', x)) * (1 - P.p('tea', x))) * patch2(x, z, 4.5, 3.5, 38, -0.1, 0.5) },
    { kit: 'plants', props: [['flowers_yellow', 1], ['flowers_white', 1], ['flowers_purple', 2]], density: 0.4, z: [1.9, 5], scale: [0.6, 0.9], lod: [], cast: false, quality: 'grass', mask: (x, z) => 0.1 + 0.9 * smoothstep(0.5, 0.95, P.p('open', x)) * patch2(x, z, 4.5, 3.5, 39, -0.1, 0.5) },
    { kit: 'plants', props: ['shrub_a', 'shrub_b'], density: 0.045, z: [-22, -3.2], scale: [0.6, 1.3], lod: [], vary: 0.3, mask: (x, z) => 1 - P.p('tea', x) },
    { kit: 'rocks', props: ['rock_a', 'rock_b', 'rock_c', 'rock_d', 'rock_e'], density: 0.09, z: [-14, -1.9], scale: [0.35, 1.2], bias: 2, tilt: 0.5, sink: 0.12, lod: [], tint: ['#c3ccc8', '#97a39c'], mask: (x) => 1 - 0.8 * P.p('tea', x) },
    { kit: 'rocks', props: ['rock_a', 'rock_c', 'rock_f'], density: 0.09, z: [1.9, 5], scale: [0.3, 0.8], bias: 2, tilt: 0.5, sink: 0.14, lod: [], tint: ['#c3ccc8', '#97a39c'] },
    { kit: 'rocks', props: ['boulder_a', 'boulder_b', 'boulder_c'], density: 0.005, z: [-34, -6], scale: [0.45, 1.15], sink: 0.5, lod: [], tint: ['#bcc7c2', '#93a098'], mask: (x) => 1 - P.p('tea', x) },
    { kit: 'rocks', props: ['log_a', 'log_b', 'stump_a'], density: 0.008, z: [-18, -3.8], lod: [], sink: 0.02, mask: (x) => P.p('forest', x) },
  ],
  kits: { kackar: 'assets/models/kit_kackar.glb' },
  smash: {
    gugum: { kit: 'kackar', props: ['gugum_a'], name: 'Süt güğümü', colors: ['#d7dde2', '#aab4bc', '#ffffff'], sound: 'pot', puff: 'grass' },
    sepet: { kit: 'kackar', props: ['sepet_a', 'sepet_b'], name: 'Çay sepeti', colors: ['#5f9a2c', '#7fbf3c', '#b08a4e'], sound: 'crate', puff: 'grass' },
  },
  weather: [{ kind: 'motes', count: 120, color: '#eaf6ff', size: 0.02, wind: [0.7, 0, 0.15], fall: 0.05, opacity: 0.35, turbulence: 0.7 }],
  build(world) { P = plan(world.track); },
};
void THREE; void noise1; void rng; void damp;
