// Fener: the neighbour of Balat in the last hour of the day, after a shower. The same quarter in other colours, long shadows, water that burns.
import balat from './balat.js';
export default {
  ...balat, lv: 'fener', look: 'fener', flare: 0.75, rain: null, wet: { ...balat.wet, share: 0.19, damp: 0.66, glit: [1, '#ffb060'], seed: 11 }, grade: { bloom: 0.5 },
  alt: { paint: ['#e98f74', '#f3b36b', '#d9705f', '#8fb9ab', '#f4dfc4', '#cf95a8', '#86abc4', '#efcf8f', '#b8c69a', '#e6a58d'], front: ['house_g', 'house_c', 'house_f', 'antiques', 'house_b', 'house_e', 'cafe', 'house_a', 'barber', 'house_d'] },
};
