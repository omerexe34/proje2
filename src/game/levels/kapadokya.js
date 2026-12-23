import { TrackBuilder } from '../track.js';
import { kickerLine } from '../kicker.js';
import { roof as deck } from './sides.js';

// Kapadokya, the first half hour after sunrise: from the field where the balloons are filled, between the rock cones, over the terraces of a
// cave hotel, through a tunnel (at its end the whole valley hangs full of balloons), past pigeon houses and potters, through vineyards,
// up onto a stage that hangs under a balloon, and with one long flight down into the valley.
export default function kapadokya() {
  const b = new TrackBuilder({ seed: 27, surface: 'dirt', rough: 0.5, kits: ['kapadokya', 'kapadokya_things', 'street_mardin'] }); b.roughness(0.006);
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); }, K = { low: kickerLine(0.62, 17), mid: kickerLine(1.05, 25), big: kickerLine(1.5, 31) }, LINE = (n) => [[0, 0], [n, 0]];
  // the next terrace: `gap` metres further on, `down` metres lower (the lane below follows)
  const next = (model, len, gap, down, o = {}) => { const y = b.roof.y1; b.edge({ y, h: down, gap, title: o.title, points: o.points }).go(gap, -5).block(model, { up: y - down - b.y, top: LINE(len) }); };
  // a ledge of rock beside the steps on the left: call right after the steps, it starts `back` metres before this point
  const rock = (back, o = {}) => b.side('side_rock_9', { dx: -back, z: -2.62, half: 0.72, top: LINE(9), title: 'Kayaya Transfer', points: 500, gears: 4, ...o });

  // a stage that hangs under a balloon beside the open edge: it starts at `x` and ends `up` metres above the lane there
  const stage = (x, up, o) => deck(b, 'balloon_stage_10', { len: 10, back: b.x - x - 10, up, ...o });

  // the field of the balloons: rolling start, first gears, a small ramp over a row of pots
  zone('kalkis', () => { b.go(10, -5).gearLine(6, { from: -1, step: 1.7, z: 0.8 }).go(15, -8).kicker('kicker_wood_s', { top: K.low, title: 'Günaydın', points: 200 }).gearArc(4, { v: 10 }).smashable('pot', 1.2, 0, 3, 0.9).go(5.4).land().go(15, -10).checkpoint(); });
  // between the cones: light and shade, soft waves, two small steps in the rock
  zone('bacalar', () => { b.go(7, -8).rollers(3, { h: 0.46, len: 8.5, angle: -9 }).gearLine(6, { from: -23.5, step: 3.8, h: 1.1 }).go(8, -9).edge({ h: 0.9, gap: 2.6 }).ledge(0.7).go(10, -11).gearLine(4, { from: -8, step: 1.8, z: -1.2 }).edge({ h: 1.3, gap: 3.4, title: 'Peri Basamağı', points: 200 }).ledge(1.0).go(4, -14).go(12, -13).go(9, -7); });
  // the cave hotel: terrace after terrace
  zone('magara', () => {
    b.checkpoint().go(10, -8).boost(4, 12).go(3, -2).ledge(3.6).block('tuff_terrace_12', { up: 3.6, top: LINE(12) }); b.gearLine(5, { from: -10, step: 1.8, h: 1.0 });
    next('tuff_terrace_8', 8, 2.9, 1.2, { title: 'Kahvaltı Terası', points: 500 }); b.gearLine(3, { from: -5.5, step: 1.7, h: 1.0 });
    next('tuff_terrace_12', 12, 3.6, 1.4, { title: 'Halı Terası', points: 500 }); b.gearLine(4, { from: -9, step: 1.8, h: 1.0 });
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 0.9, gap: 6, title: 'Otelden Çıkış', points: 400 }).go(4, -12).go(18, -16).go(12, -7).checkpoint(); });
  // through the rock: 28 metres of cool shade, the light at the end grows; then out over an edge, and the whole valley hangs full of balloons
  zone('tunel', () => { b.go(9, -5).turn(-3, 2).mark('tunnel', { len: 28 }).gearLine(5, { from: 3, step: 2.3, h: 1.0, z: -0.7 }).gearLine(5, { from: 16, step: 2.3, h: 1.0, z: 0.3 }).go(28.2, -3).mark('light').go(3, -3).edge({ h: 2.8, gap: 7, title: 'Gün Işığı', points: 500 }).gearArc(5, { v: 12, angle: -3 }).ledge(1.7).go(3, -14).go(19, -17).go(12, -8).checkpoint(); });
  // the cliff of the pigeons: steps cut into the rock, a ledge beside them
  zone('guvercin', () => { b.go(7, -6).stairs(14, { h: 0.16, w: 0.43 }).gearLine(4, { from: -5.6, step: 1.5, h: 1.0 }).go(6, -4).hint('transfer', -4).stairs(17, { h: 0.16, w: 0.42 }).gearLine(5, { from: -6.6, step: 1.5, h: 1.0 }).go(12, -8); rock(19.1); b.go(15, -9).gearLine(5, { from: -10, step: 1.8, z: 0.6 }).edge({ h: 2.2, gap: 5.5, title: 'Güvercin Uçuşu', points: 400 }).gearArc(4, { v: 12, angle: -5 }).ledge(1.7).go(3, -14).go(14, -16).go(10, -7); });
  // the lane of the potters: jars everywhere
  zone('testi', () => { b.checkpoint().folk('teyze', { dx: 8 }).go(9, -8).smashable('pot', -4, 0, 3, 0.9, 0.9).gearLine(5, { from: -6, step: 1.7, z: -1.7 }).go(9, -8).smashable('pot', -5, 0, 3, 0.9, -1.8).gearLine(4, { from: -4, step: 1.7, z: 0.7 }).go(7, -9).kicker('kicker_wood_m', { top: K.mid, title: 'Testi Sırası', points: 500 }).gearArc(5, { v: 12 }).smashable('pot', 2.0, 0, 4, 1.0).go(7.4, -9).land().go(15, -13).go(9, -7); });
  // vineyard and apricot trees: waves, somebody runs behind
  zone('bag', () => { b.checkpoint().go(7, -8).hunt('kopek', { len: 75 }).rollers(3, { h: 0.48, len: 8.5, angle: -9 }).gearLine(6, { from: -23.5, step: 3.8, h: 1.1 }).go(9, -9);
    b.jump({ angle: 25, up: 5.0, gap: 7.5, drop: 1.4, table: true, land: -23, down: 11, out: -9, title: 'Bağ Bozumu', points: 500 }).gearArc(5, { v: 12.5 }).go(12, -9); });
  // the stages under the balloons: over the long steps, or sideways out onto the planks above the valley and from one balloon to the next
  zone('balon', () => { b.checkpoint().go(12, -10).gearLine(5, { from: -9, step: 1.7, z: 0.9 }).boost(5, 14).go(4, -8).kicker('kicker_wood_l', { top: K.big, title: 'Balon Atlayışı', points: 900 }).gearArc(6, { v: 13 }); const x = b.x; b.go(1.4, -3).stairs(16, { h: 0.17, w: 0.42 }).go(1.6, -14).land().hintAir('flipB').go(19, -14).go(16, -6);
    stage(x + 13.4, 2.4, { title: 'Balona Transfer', points: 900 }); stage(x + 27, 2.2, { title: 'Balondan Balona', points: 1200 }); });
  // the flight into the valley: over the gorge between two tables of rock
  zone('vadi', () => { b.checkpoint().go(14, -11).gearLine(5, { from: -10, step: 1.8 }).boost(5, 16).go(5, -7).kicker('kicker_wood_l', { top: K.big, title: 'Vadi Uçuşu', points: 1500 }).gearArc(8, { v: 15 }).go(2.2, -3).ledge(6.0).mark('gorge').go(7.5, -2).ledge(-2.6).go(2.2, -16).land().hintAir('trick', 2.5).go(22, -18).go(16, -7).gearLine(5, { from: -12, step: 1.8 }).go(14, -3).smashable('pot', -7, 0, 4, 0.9).go(9, -2); });
  return b.finish(46).build({ biome: 'kapadokya' });
}
