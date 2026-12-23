// Midyat: honey coloured stone in the first light, thin mist in the valley. (The stones, houses and tiles of Mardin)
import mardin from './mardin.js';
export default {
  ...mardin, lv: 'midyat', look: 'midyat', wet: { ...mardin.wet, share: 0.05, damp: 0.34, polish: 0.8, sky: ['#e4cbbb', '#f6e7e0', '#6d9ce2'], glit: [1, '#ffdcc0'], seed: 12 }, grade: { bloom: 0.45 },
  alt: { stone: ['#fff8ec', '#f3e2c6', '#ffffff', '#ecd9ba', '#f8ecd6'], houses: ['house_round', 'pigeon_house', 'house_stair', 'house_tall', 'shops', 'house_iwan', 'house_twin', 'house_blue', 'house_terrace', 'school'] },
};
