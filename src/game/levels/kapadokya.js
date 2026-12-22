import { TrackBuilder } from '../track.js';
// Kapadokya: sunrise ride from the balloon field down to the valley floor. Long tabletops, wide landings, one picture after the other:
// balloon field → rose ridge → potter's yard → carved tunnel → roofs of the cave village → vineyards and pigeon house → fairy chimneys → last jump among the balloons.
export default function kapadokya() {
  const b = new TrackBuilder({ seed: 23 });
  // The biome places its scenery by these names
  const part = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); return b; };

  part('balon', () => {
    b.go(14, -7).gearLine(5, { from: -8 }).natural(30, -9, { amp: 0.22 }).rollers(3, { h: 0.45, len: 8, angle: -8 }).go(7, -9).hint('jump', -3);
    b.jump({ angle: 24, up: 4.6, gap: 8, drop: 0.8, table: true, down: 11, out: -9 }).gearArc(4, { v: 12 }).go(20, -10).checkpoint();
  });
  part('sirt', () => {
    b.natural(18, -11, { amp: 0.3 }).rollers(3, { h: 0.7, len: 9, angle: -10 }).go(8, -10);
    b.jump({ angle: 29, up: 5.4, gap: 10, drop: 1.6, table: true, down: 13, out: -10, title: 'Gül Sırtı', points: 300 }).hintAir('flipB', 0.8).gearArc(5, { v: 14 });
    b.go(16, -11).rollers(3, { h: 0.8, len: 9.5, angle: -11 }).go(9, -10);
    b.jump({ angle: 30, up: 5.6, gap: 11, drop: 2.0, table: true, down: 14, out: -9 }).gearArc(5, { v: 14.5 }).go(18, -8).checkpoint();
  });
  part('canak', () => {
    b.go(6, -7).smashable('pot', 0, 0, 7, 1.0).go(20, -7).go(5, -9);
    b.jump({ angle: 27, up: 5.2, gap: 10, drop: 1.4, table: true, down: 12, out: -8 }).gearArc(4, { v: 13.5 });
    b.go(8, -8).smashable('pot', 0, 0, 8, 1.0).go(24, -8);
  });
  part('tunel', () => {
    b.natural(20, -11, { amp: 0.3 }).gearLine(8, { from: 2, step: 2.6 }).go(30, -13).go(10, -10);
    b.jump({ angle: 31, up: 5.6, gap: 12, drop: 2.2, down: 14, out: -10, title: 'Kaya Kapısı', points: 500 }).gearArc(5, { v: 15 }).go(20, -10).checkpoint();
  });
  part('koy', () => {
    b.go(6, -5);
    b.deck({ surf: 'rock', style: 'cavehouse', y: 0, x: 0, z: 1.9 }, (d) => d.turn(-2, 2).go(15).turn(5, 3).go(1.2)).gearLine(6, { from: 3, step: 2.4 });
    b.go(2.5, -20).go(6, -26).go(11, -6).go(5, -14).go(14, -26).go(10, -10);
    b.jump({ angle: 28, up: 5.2, gap: 9, drop: 1.4, table: true, down: 12, out: -8 }).gearArc(4, { v: 14 }).go(12, -8);
    b.deck({ surf: 'wood', style: 'terrace', y: 0, x: 0, z: 1.8 }, (d) => d.turn(-1, 2).go(13).turn(7, 3).go(1.2)).gearLine(5, { from: 3, step: 2.4 });
    b.go(2.5, -20).go(6, -24).go(9, -5).go(4, -14).go(15, -26).go(16, -10).checkpoint();
  });
  part('bag', () => {
    b.natural(24, -10, { amp: 0.4 }).rollers(3, { h: 0.7, len: 9, angle: -9 }).go(8, -9);
    b.jump({ angle: 30, up: 5.6, gap: 12, drop: 2.0, table: true, down: 14, out: -10, title: 'Güvercinlik', points: 500 }).gearArc(5, { v: 15 }).go(18, -11);
    b.natural(20, -11, { amp: 0.35 }).go(8, -10);
    b.jump({ angle: 31, up: 5.6, gap: 13, drop: 2.4, table: true, down: 15, out: -10 }).gearArc(5, { v: 15 }).go(18, -9).checkpoint();
  });
  part('peri', () => {
    b.natural(22, -12, { amp: 0.35 }).go(12, -13).go(6, -8);
    b.jump({ angle: 32, up: 6, gap: 15, drop: 3.2, depth: 7, down: 17, out: -10, title: 'Peri Geçidi', points: 800 }).gearArc(6, { v: 16 }).go(20, -11);
    b.rollers(3, { h: 0.7, len: 9, angle: -10 }).go(8, -10);
    b.jump({ angle: 30, up: 5.6, gap: 12, drop: 2.0, table: true, down: 14, out: -10 }).gearArc(5, { v: 15 }).go(16, -11).checkpoint();
  });
  part('final', () => {
    b.go(16, -13).go(16, -15).go(6, -10);
    b.jump({ angle: 35, up: 7, gap: 19, drop: 6, depth: 5, down: 24, out: -8, title: 'Balonlarla Göz Göze', points: 1500 }).gearArc(8, { v: 17.5 }).go(28, -7);
  });
  return b.finish().build({ id: 'kapadokya' });
}
