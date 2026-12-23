// The shipyard: the harbour in steady rain, grey light, puddles from kerb to kerb.
import liman from './liman.js';
export default {
  ...liman, lv: 'tersane', look: 'tersane', rain: { at: [[0, 0.62], [90, 0.8], [190, 0.55], [300, 0.85], [430, 0.6], [560, 0.9], [680, 0.7]], side: 0.35 }, wet: { ...liman.wet, oil: 0.18, share: 0.27, damp: 0.93, long: 1.3, glit: [0.12, '#dbe6f2'], clouds: 0.9, vivid: 1.0, seed: 13 }, grade: { bloom: 0.25 },
  alt: { box: ['#8b3a30', '#33597d', '#d8d3c5', '#3f6b55', '#7a8791', '#c8542f', '#28506e', '#d9a53a'], shed: ['#b9c4c6', '#cfd3cf', '#a9b8bd', '#c2a48e', '#94a8ae'] },
};
