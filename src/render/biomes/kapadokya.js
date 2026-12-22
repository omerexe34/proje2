// Kapadokya: sunrise between the fairy chimneys. Peach light raking in from the right, lavender shadows, balloons everywhere.
import { smoothstep, noise2, lerp } from '../../core/math.js';

export default {
  id: 'kapadokya', name: 'Kapadokya', surface: 'dirt',
  sun: { az: 66, el: 16, color: '#ffcf9c', intensity: 6.2, soft: 2.0 },
  ambient: 1.25, fill: { color: '#e6c8dc', intensity: 1.5, az: 160, el: 28 },
  sky: { image: 'kapadokya.webp', top: '#5f9fc4', mid: '#a9d3d8', low: '#ffd9b8', below: '#d8b0a0', glow: 0.5, glowExp: 40, gain: 1.1 },
  fog: { color: '#e9c6c4', sun: '#ffdcae', density: 0.0042, falloff: 0.03, base: -10, sunExp: 4, sunAmount: 0.7, sunGain: 1.05 },
  cookie: { kind: 'clouds', strength: 0.18, scale: 0.012, wind: 0.5 },
  grade: { exposure: 1.35, sat: 1.12, contrast: 1.04, bloom: 0.65, shafts: 0.4, vignette: 0.2, gain: '#fffaf4', lift: '#040206' },
  wind: { x: 1, z: 0.2, strength: 0.6 }, leaf: { translucency: 0.8 },
  dust: { dirt: { puff: ['#ecd0a8', '#dcb98e'], clod: ['#c79f70', '#e0bd8c'], amount: 1.2, track: '#9a7450' }, track: '#8f6a46' },
  shape: {
    width: 1.7, smooth: 16,
    far: (x, z) => { const d = -z; return -0.05 * d - 5 * smoothstep(8, 34, d) + 1.0 * smoothstep(2.5, 10, d) * noise2(x / 15, z / 13, 5) + 7 * smoothstep(18, 60, d) * noise2(x / 47, z / 41, 6); },
    near: (x, z) => 0.12 + 0.30 * (z - 1.6) + 0.35 * noise2(x / 6, z / 5, 8),
  },
  ground: {
    layers: ['tuffsoil', 'tuffrock', 'grass', 'gravel'], rough: [1, 1, 1, 1], tint: ['#ffffff', '#ffffff', '#e8d8a0', '#e6d6c2'], wetness: 0, macro: 0.22,
    paint(c, o) {
      const trail = 1 - smoothstep(-0.25, 0.75 + 0.5 * c.n2, c.d), rocky = c.surf === 'rock' ? 1 : 0, steep = smoothstep(0.90, 0.72, c.ny + 0.05 * c.n2), veg = smoothstep(0.1, 0.6, c.n1 + 0.35 * c.n2) * smoothstep(-16, -4, c.z);
      o[0] = trail * (1 - rocky * 0.8) + (1 - trail) * (1 - steep) * 0.7; o[1] = steep + 0.6 * rocky + (1 - trail) * smoothstep(-6, -18, c.z) * 0.5; o[2] = (1 - trail) * (1 - steep) * veg * 0.35; o[3] = (1 - trail) * 0.12;
      const k = 1 + 0.08 * c.n1; o[4] = k * 1.02; o[5] = k; o[6] = k * 0.98; o[7] = 0;
    },
  },
  scatter: [
    { kit: 'plants', props: [['grass_dry_a', 2], ['grass_dry_b', 2]], density: 1.6, z: [-12, -1.8], scale: [0.6, 1.25], lod: [], cast: false, quality: 'grass', align: 0.6, vary: 0.3, mask: (x, z) => smoothstep(-0.1, 0.5, noise2(x / 5, z / 3, 34)) },
    { kit: 'plants', props: [['grass_dry_a', 2], ['grass_dry_b', 1], ['thistle_a', 0.3]], density: 1.2, z: [1.9, 5.2], scale: [0.5, 0.95], lod: [], cast: false, quality: 'grass', align: 0.6, vary: 0.3 },
    { kit: 'plants', props: ['shrub_dry_a'], density: 0.05, z: [-26, -3.2], scale: [0.6, 1.3], lod: [], vary: 0.3 },
    { kit: 'trees', props: ['olive_a'], density: 0.0035, z: [-45, -7], scale: [0.6, 0.9], sink: 0.1, quality: 'trees', vary: 0.2 },
    { kit: 'rocks', props: ['rock_a', 'rock_b', 'rock_c', 'rock_d'], density: 0.05, z: [-14, -1.9], scale: [0.3, 1.0], bias: 2, tilt: 0.5, sink: 0.12, lod: [], tint: ['#ffe6cc', '#f2cdb4'] },
  ],
  smash: { pot: { kit: 'trail', props: ['pot_a', 'pot_b'], name: 'Testi', colors: ['#c0693c', '#d88a5a', '#8f4a28', '#e8d8c0'], sound: 'pot', puff: 'sand' } },
  weather: [{ kind: 'motes', count: 160, color: '#ffd9a8', size: 0.025, wind: [0.5, 0, 0.1], fall: -0.03, opacity: 0.5, turbulence: 0.7 }],
};
void lerp;
