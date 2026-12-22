// Erciyes: a brilliant winter day high on the volcano. Deep blue sky, back light on sparkling snow, violet shadows.
import * as THREE from 'three';
import { smoothstep, noise2, lerp, clamp01 } from '../../core/math.js';

export default {
  id: 'erciyes', name: 'Erciyes', surface: 'snow',
  sun: { az: 62, el: 31, color: '#fff0d8', intensity: 5.0, soft: 1.5 },
  ambient: 0.9, fill: { color: '#a9c8ff', intensity: 0.7, az: 170, el: 30 },
  sky: { image: 'erciyes.webp', top: '#16469a', mid: '#4a8ad6', low: '#cfe4f7', below: '#dbe8f5', glow: 0.5, glowExp: 80, gain: 1.1 },
  fog: { color: '#b9d3ee', sun: '#fff1da', density: 0.0016, falloff: 0.02, base: -10, sunExp: 6, sunAmount: 0.5, sunGain: 1.05 },
  grade: { exposure: 1.0, sat: 1.12, contrast: 1.05, bloom: 0.55, shafts: 0.25, vignette: 0.2 },
  wind: { x: 1, z: 0.2, strength: 1 },
  shape: {
    width: 1.7, smooth: 16, crown: 0.07, ruts: 1.6, bank: 0.9,
    far: (x, z) => { const d = -z; return 0.10 * d + 0.9 * smoothstep(3, 12, d) * noise2(x / 21, z / 14, 5) + 5.0 * smoothstep(12, 55, d) * noise2(x / 61, z / 47, 6) - 0.0016 * Math.max(0, d - 60) ** 2; },
    near: (x, z) => 0.10 + 0.28 * (z - 1.7) + 0.4 * noise2(x / 7, z / 5, 8),
    rough: (x, z, t) => t * (0.12 * noise2(x / 3.1, z / 2.2, 9) + 0.02 * noise2(x / 0.8, z / 0.7, 10)),
  },
  ground: {
    layers: ['snow', 'ice', 'rock', 'gravel'], rough: [1, 1, 1, 1], tint: ['#ffffff', '#cfe9ff', '#8d8a90', '#8a8488'], sparkle: 5, macro: 0.10,
    paint(c, o) {
      const trail = 1 - smoothstep(-0.2, 0.5, c.d), ice = c.surf === 'ice' ? 1 : 0, steep = smoothstep(0.72, 0.5, c.ny + 0.08 * c.n2);
      o[0] = 1 - steep; o[1] = trail * ice * 2; o[2] = steep * 1.5; o[3] = 0;
      const rut = trail * Math.exp(-((Math.abs(c.z) - 0.42) ** 2) / 0.03), k = 1 - 0.13 * trail - 0.12 * rut; o[4] = k * lerp(1, 0.93, trail); o[5] = k * lerp(1, 0.97, trail); o[6] = k * 1.02; o[7] = 0;
    },
  },
  scatter: [
    { kit: 'trees', props: ['fir_snow_a', 'fir_snow_b'], density: 0.012, z: [-85, -8], scale: [0.6, 1.1], sink: 0.2, quality: 'trees', mask: (x, z) => smoothstep(0.0, 0.5, noise2(x / 31, z / 17, 31)) },
    { kit: 'rocks', props: ['rock_snow_a', 'rock_snow_b'], density: 0.02, z: [-40, -2.6], scale: [0.4, 1.4], bias: 2, tilt: 0.3, sink: 0.15, lod: [] },
  ],
};
void THREE; void clamp01;
