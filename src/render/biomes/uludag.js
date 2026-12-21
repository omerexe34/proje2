// Uludağ: morning in the fir forest. Low sun between the trunks, mist, dark loamy trail, ferns and moss.
import { smoothstep, noise2, lerp } from '../../core/math.js';

export default {
  id: 'uludag', name: 'Uludağ', surface: 'dirt',
  sun: { az: 52, el: 37, color: '#ffe6bd', intensity: 6.4, soft: 1.8 },
  ambient: 1.3, fill: { color: '#c6daf2', intensity: 1.15, az: 165, el: 35 },
  sky: { image: 'uludag.webp', top: '#3f74b8', mid: '#8fb6d8', low: '#f3e6c8', below: '#7c8a78', glow: 0.55, glowExp: 60, gain: 1.15 },
  fog: { color: '#b4d0e0', sun: '#ffedcf', density: 0.0034, falloff: 0.035, base: -6, sunExp: 5, sunAmount: 0.6, sunGain: 1.05 },
  cookie: { kind: 'leaves', strength: 0.6, scale: 0.034, wind: 0.35 },
  grade: { exposure: 1.5, sat: 1.12, contrast: 1.04, bloom: 0.7, shafts: 0.55, vignette: 0.22, gain: '#fffaf2', lift: '#020403' },
  wind: { x: 1, z: 0.25, strength: 0.8 }, leaf: { translucency: 0.8 },
  shape: {
    width: 1.6, smooth: 14,
    far: (x, z) => { const d = -z; return 0.13 * d + 1.0 * smoothstep(2.5, 10, d) * noise2(x / 15, z / 13, 5) + 3.6 * smoothstep(10, 45, d) * noise2(x / 47, z / 41, 6); },
    near: (x, z) => 0.12 + 0.30 * (z - 1.6) + 0.35 * noise2(x / 6, z / 5, 8),
  },
  ground: {
    layers: ['soil', 'forestfloor', 'grass', 'rock'], rough: [0.95, 1, 1, 0.95], tint: ['#c9b8a6', '#ffffff', '#e9f0d2', '#d6dad0'], wetness: 0.55, macro: 0.30,
    paint(c, o) {
      const trail = 1 - smoothstep(-0.25, 0.75 + 0.5 * c.n2, c.d), rocky = c.surf === 'rock' ? 1 : 0, steep = smoothstep(0.80, 0.60, c.ny + 0.06 * c.n2), moss = smoothstep(-0.1, 0.45, c.n1 + 0.35 * c.n2);
      o[0] = trail * (1 - rocky * 0.85); o[3] = trail * rocky * 0.9 + steep * (0.5 + 0.7 * trail) + 0.25 * rocky * (1 - trail); const rest = (1 - trail) * (1 - steep * 0.7); o[1] = rest * (1 - moss * 0.8); o[2] = rest * moss * 0.85;
      const sh = lerp(0.72, 1, smoothstep(12, 0, -c.z)), k = (1 + 0.10 * c.n1) * sh * (1 - 0.18 * trail * smoothstep(0.4, -0.9, c.d)); o[4] = k * 1.02; o[5] = k; o[6] = k * 0.96; o[7] = trail * smoothstep(0.1, 0.7, c.n1);
    },
  },
  scatter: [
    { kit: 'trees', props: [['fir_a', 3], ['fir_b', 3], ['fir_c', 2]], density: 0.034, z: [-85, -6.5], scale: [0.75, 1.25], sink: 0.15, quality: 'trees', tint: ['#ffffff', '#dfe6c8'], vary: 0.25, mask: (x, z) => smoothstep(-0.75, 0.1, noise2(x / 21, z / 14, 31) + smoothstep(-12, -26, z)) },
    { kit: 'trees', props: ['fir_young'], density: 0.03, z: [-24, -3.6], scale: [0.5, 1.15], lod: [22], vary: 0.25, mask: (x, z) => smoothstep(0.0, 0.5, noise2(x / 9, z / 7, 32)) },
    { kit: 'trees', props: ['snag_a'], density: 0.0014, z: [-40, -9], tilt: 0.18 },
    { kit: 'plants', props: [['fern_a', 1], ['fern_b', 1]], density: 1.1, z: [-15, -2.1], scale: [0.6, 1.3], lod: [], cast: false, quality: 'grass', vary: 0.3, mask: (x, z) => smoothstep(-0.25, 0.4, noise2(x / 5, z / 3.4, 33)) },
    { kit: 'plants', props: [['grass_a', 2], ['grass_b', 2]], density: 5.0, z: [-9, -1.7], scale: [0.6, 1.25], lod: [], cast: false, quality: 'grass', align: 0.6, tint: ['#e8f0c0', '#b9cc86'], vary: 0.3, mask: (x, z) => smoothstep(-0.4, 0.25, noise2(x / 3.7, z / 2.6, 34)) },
    { kit: 'plants', props: [['grass_a', 2], ['grass_b', 2], ['fern_a', 1]], density: 3.4, z: [1.75, 5.2], scale: [0.55, 1.05], lod: [], cast: false, quality: 'grass', align: 0.6, tint: ['#e8f0c0', '#b9cc86'], vary: 0.3 },
    { kit: 'plants', props: [['flowers_yellow', 2], ['flowers_white', 2], ['mushroom_a', 1]], density: 0.16, z: [-7, -1.9], lod: [], cast: false, quality: 'grass' },
    { kit: 'plants', props: ['shrub_a', 'shrub_b'], density: 0.05, z: [-20, -3.2], scale: [0.7, 1.4], lod: [], vary: 0.3 },
    { kit: 'rocks', props: ['rock_a', 'rock_b', 'rock_c', 'rock_d', 'rock_e'], density: 0.09, z: [-14, -1.9], scale: [0.35, 1.2], bias: 2, tilt: 0.5, sink: 0.12, lod: [] },
    { kit: 'rocks', props: ['rock_a', 'rock_c', 'rock_f'], density: 0.09, z: [1.9, 5], scale: [0.3, 0.8], bias: 2, tilt: 0.5, sink: 0.14, lod: [] },
    { kit: 'rocks', props: ['boulder_a', 'boulder_b'], density: 0.0035, z: [-34, -7], scale: [0.5, 1.1], sink: 0.5, lod: [] },
    { kit: 'rocks', props: ['log_a', 'log_b', 'stump_a'], density: 0.007, z: [-18, -3.8], lod: [], sink: 0.02 },
  ],
};
