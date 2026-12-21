import { TrackBuilder } from '../track.js';
// Uludağ: flowing forest trail. Teaches jumping, flips and tricks one after the other, then lets go.
export default function uludag() {
  const b = new TrackBuilder({ seed: 11 });
  b.go(16, -9).gearLine(5, { from: -9 }).natural(34, -11, { amp: 0.28 }).rollers(3, { h: 0.5, len: 7 }).go(9, -10).hint('jump', -3);
  b.jump({ angle: 24, up: 4.5, gap: 6, drop: 0.6, table: true, down: 9, out: -9 }).gearArc(4, { v: 12 }).go(18, -11).checkpoint();
  b.rocks(12).natural(22, -13, { amp: 0.35 }).go(6, -10);
  b.jump({ angle: 31, up: 5.6, gap: 9, drop: 2.0, table: true, down: 13, out: -10, title: 'İlk takla', points: 300 }).hintAir('flipB', 0.8).gearArc(5, { v: 14 }).go(16, -11);
  b.natural(24, -12, { amp: 0.4 }).go(6, -10);
  b.jump({ angle: 32, up: 5.6, gap: 10, drop: 2.2, down: 14, out: -10 }).hintAir('trick', 0.8).gearArc(5, { v: 14 }).go(20, -11).checkpoint();
  b.go(8, -8).drop({ h: 2, gap: 3.6, out: -9 }).go(16, -10).gearLine(5, { from: -12 });
  b.deck({ style: 'ladder', y: 0, x: 0 }, (d) => d.turn(3, 3).go(10).turn(-8, 3).go(6).turn(8, 3).go(1.5)); b.go(10, -14).go(14, -16).go(10, -6).go(14, -10);
  b.jump({ angle: 31, up: 5.6, gap: 11, drop: 2, down: 13, out: -10, title: 'Dere atlayışı', points: 500 }).hintAir('flipF', 0.8).gearArc(5, { v: 14 }).go(24, -11).checkpoint();
  b.rollers(4, { h: 0.6, len: 7.5 }).go(10, -12);
  for (let i = 0; i < 5; i++) { b.natural(26 - i * 2, -11 - i * 0.7, { amp: 0.35 }).go(7, -10).jump({ angle: 29 + i, up: 5.6, gap: 9 + i, drop: 1.6 + 0.2 * i, down: 13, out: -10, table: i % 2 === 0 }).gearArc(5, { v: 14 }).go(14, -10); if (i === 2) b.checkpoint(); if (i === 1) b.hint('crazy'); }
  b.go(8, -12); b.jump({ angle: 34, up: 6.4, gap: 15, drop: 3.4, down: 17, out: -8, title: 'Büyük Göknar', points: 1000 }).gearArc(7, { v: 17 }).go(26, -7);
  return b.finish().build({ id: 'uludag' });
}
