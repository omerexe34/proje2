// The shipyard: the harbour in steady rain, grey light, puddles from kerb to kerb.
import liman from './liman.js';
export default {
  ...liman, lv: 'tersane', look: 'tersane', wet: { ...liman.wet, share: 0.27, damp: 0.93, long: 1.3, glit: [0.12, '#dbe6f2'], clouds: 0.9, vivid: 1.0, seed: 13 }, grade: { bloom: 0.25 },
  alt: { box: ['#8b3a30', '#33597d', '#d8d3c5', '#3f6b55', '#7a8791', '#c8542f', '#28506e', '#d9a53a'], shed: ['#b9c4c6', '#cfd3cf', '#a9b8bd', '#c2a48e', '#94a8ae'] },
};
