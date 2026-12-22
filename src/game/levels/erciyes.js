import { TrackBuilder } from '../track.js';
// Erciyes: a fast ski run from the summit station down into the valley. Slalom gates, a jump over the piste basher, snowmen,
// the ice tunnel, a hut roof, and then the avalanche: 300 m flat out to the crevasse.
export default function erciyes() {
  const b = new TrackBuilder({ seed: 38, surface: 'snow' }); b.roughness(0.006);
  // --- Zirve: roll out of the summit station onto the piste
  b.zone('zirve', 60).go(16, -8).gearLine(5, { from: -8 }).go(16, -13).rollers(3, { h: 0.45, len: 8 }).go(12, -14);
  b.jump({ angle: 22, up: 5, gap: 7, drop: 0.8, table: true, down: 11, out: -13, name: 'kicker' }).gearArc(4, { v: 14 }).go(14, -14).checkpoint();
  // --- Slalom: fast, wide, gates left and right
  b.zone('slalom', 130).natural(34, -15, { amp: 0.3, wave: 13 }).gearLine(5, { from: -22 }).go(9, -13);
  b.jump({ angle: 26, up: 5.5, gap: 10, drop: 2.0, table: true, down: 15, out: -13, name: 'kicker' }).gearArc(5, { v: 16 }).go(26, -15).go(8, -12);
  b.jump({ angle: 28, up: 6, gap: 14, drop: 3.0, down: 19, out: -12, depth: 3.5, name: 'basher', title: 'Kar Ezicisi', points: 500 }).gearArc(6, { v: 17.5 }).go(16, -12).checkpoint();
  // --- Kardan adamlar
  b.zone('snowmen', 60).go(8, -9).smashable('snowman', 0, 0, 6, 2.6).go(20, -10).rollers(3, { h: 0.6, len: 8, angle: -12 }).go(8, -11);
  b.jump({ angle: 27, up: 5.4, gap: 11, drop: 2.2, table: true, down: 15, out: -11, name: 'kicker' }).gearArc(5, { v: 16 }).go(16, -11);
  // --- Buz tüneli: straight blue ice, out through the ice gate
  b.zone('tunnel', 62).surface('ice').go(56, -8).gearLine(6, { from: -44, step: 2.4 }).smashable('icicle', -30, 0, 3, 7);
  b.surface('snow').go(6, -9).jump({ angle: 25, up: 5.6, gap: 12, drop: 3, down: 17, out: -12, name: 'icegate', title: 'Buz Kapısı', points: 500 }).gearArc(5, { v: 16.5 }).go(18, -12).checkpoint();
  // --- Çatı: over the half-buried hut
  b.zone('roof', 40).natural(18, -13, { amp: 0.3 }).go(4, -8);
  b.deck({ surf: 'snow', style: 'hutroof', y: 0, x: 0, z: 2.1 }, (d) => d.go(3, -4).turn(9, 3).go(5).turn(-4, 2.5).go(2)).go(3, -14).go(14, -22).go(18, -20).go(12, -13).gearLine(4, { from: -10 });
  b.natural(26, -14, { amp: 0.35 }).go(6, -11);
  b.jump({ angle: 28, up: 5.6, gap: 12, drop: 2.6, table: true, down: 16, out: -13, name: 'kicker' }).gearArc(5, { v: 16.5 }).go(18, -13).smashable('snowman', -10, 0, 3, 2.4).checkpoint();
  // --- Çığ: it breaks loose
  b.zone('avalanche', 330).chase({ speed: 15.5, gap: 15 }).go(24, -17).gearLine(5, { from: -14, step: 2.4 }).go(7, -12);
  b.jump({ angle: 24, up: 5.4, gap: 12, drop: 3, table: true, down: 17, out: -15, name: 'kicker' }).gearArc(5, { v: 18 }).go(18, -16).rollers(3, { h: 0.7, len: 10, angle: -16 }).go(8, -13);
  b.jump({ angle: 26, up: 5.6, gap: 14, drop: 3.4, down: 19, out: -15, name: 'gap' }).gearArc(5, { v: 18.5 }).go(20, -17).boost(6, 21).go(10, -14);
  b.jump({ angle: 25, up: 5.6, gap: 14, drop: 3.6, table: true, down: 20, out: -15, name: 'kicker' }).gearArc(5, { v: 19 }).go(26, -17).gearLine(5, { from: -18, step: 2.6 }).go(10, -13).chase(null);
  // --- Büyük Yarık: over the crevasse into the valley
  b.jump({ angle: 27, up: 7, gap: 24, drop: 8, depth: 16, land: -28, down: 40, out: -8, name: 'crevasse', title: 'Büyük Yarık', points: 1500 }).gearArc(8, { v: 19.5, t1: 0.8 }).go(34, -6);
  return b.finish().build({ id: 'erciyes' });
}
