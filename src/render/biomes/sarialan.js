// Sarıalan: the other side of Uludağ in October. Beeches and larches burn between the dark firs, low sun from behind, wet leaves on the trail.
import uludag from './uludag.js';
export default {
  ...uludag, lv: 'sarialan', look: 'sarialan', rain: null, moist: 0.25, wet: { ...uludag.wet, share: 0.10, damp: 0.20, mud: 8, glit: [0, '#ffffff'], seed: 15 }, grade: { bloom: 0.42 },
  alt: {
    patch: [[1.01, 0.97, 1.02], [0.70, 0.88, 0.94]], leaves: 0.42, litter: true, gold: [[2.35, 1.02, 0.42], [2.05, 1.12, 0.42], [2.5, 0.86, 0.40], [1.75, 1.16, 0.46], [2.3, 0.70, 0.42]], green: ['#ffffff', '#f2f6dc', '#fff3cf', '#ffe9b8'], bush: [[1.75, 0.95, 0.50], [1.45, 1.02, 0.55], [1.9, 0.75, 0.5], [1, 1, 1]], fern: [[1.16, 0.80, 0.60], [1.02, 0.86, 0.66], [1.28, 0.74, 0.54], [0.94, 0.90, 0.74]], grass: [[1.40, 1.05, 0.62], [1.25, 1.03, 0.68], [1.5, 1.0, 0.6]], stone: [[1.34, 1.08, 0.80], [1.24, 1.05, 0.84], [1.42, 1.10, 0.78]],
    meadow: [1.28, 1.02, 0.66], rimB: [1.30, 1.03, 0.76], floor: [1.22, 0.98, 0.72], rimA: [1.12, 1.08, 0.86],
    plan: { duzluk: [1, 1], melezler: [0.18, 0], kutukler: [0, 0], kopruler: [0.35, 0.3], karanlik: [0, 0], ciftlik: [0.5, 0.9], granit: [1, 0.35], yamac: [1, 0.6] },
    set: [['duzluk', 0.34, 'hut_b', -12.5], ['duzluk', 0.62, 'spring_fountain', -6.6], ['duzluk', 0.80, 'picnic_table', -7.4], ['duzluk', 0.10, 'signpost_trail', -5.4], ['kopruler', 0.55, 'woodpile', -6.6], ['ciftlik', 0.14, 'hut_a', -12], ['ciftlik', 0.05, 'woodpile', -6.6], ['ciftlik', 0.36, 'beehives', -7.2], ['ciftlik', 0.70, 'picnic_table', -7], ['ciftlik', 0.62, 'hut_c', 12.5, Math.PI], ['yamac', 0.10, 'signpost_trail', -5.4], ['yamac', 0.86, 'tent_a', -9.5], ['yamac', 0.93, 'campfire', -7.6]],
    fence: ['duzluk', 'ciftlik'],
  },
};
