// Karaköy: the quarter below Galata in the blue hour, the last light over the strait, lamps and neon just switched on.
import galata from './galata.js';
export default {
  ...galata, lv: 'karakoy', look: 'karakoy', rain: { at: [[0, 0.42], [70, 0.3], [150, 0], [300, 0], [350, 0.42], [470, 0.55], [580, 0.32], [660, 0]], drip: 1, side: 0.25 }, wet: { ...galata.wet, share: 0.21, damp: 0.88, clouds: 0.35, glit: [0.1, '#ffd2c0'], seed: 14 }, grade: { bloom: 0.55, threshold: 0.82, vignette: 0.2 },
  alt: { wall: ['#f7ead2', '#e3a58c', '#b4cfd2', '#f2c98f', '#cfbfe4', '#fff3dc', '#c3d3a8', '#f0b8b4'], houses: ['galata_e', 'galata_c', 'house_b_night', 'galata_a', 'galata_f', 'galata_d', 'house_a_night', 'galata_b'], far: false },
};
