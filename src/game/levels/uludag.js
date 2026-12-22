import { TrackBuilder, DX } from '../track.js';
import { smooth01, noise1 } from '../../core/math.js';

// Uludağ: the first trail. Smooth, wide, friendly. It teaches jumping, flips and tricks one after the other and then lets go:
// open pasture → fir corridor → glade with the bee-hives → stream and ladder line → old forest with the log ride → clearing
// under the cable car → mountain hut and the log pile → one last dark corridor → "Büyük Göknar" with the whole valley below.
// Every part is a zone; src/render/biomes/uludag.js opens and closes the forest and places its scenery by these names.
export default function uludag() {
  const b = new TrackBuilder({ seed: 11 });
  const part = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); };
  // The ground follows the deck built last from below: `depth` metres under it, flush where it begins and (out > 0) where it ends
  const under = (depth, { into = 3, out = 3, bed = 0.10 } = {}) => {
    const d = b.lastDeck, X0 = b.x, Y0 = b.y, m = d.ys.length - 1, X1 = d.x0 + m * DX, n = Math.ceil((X1 - X0) / 0.1);
    for (let i = 1; i <= n; i++) {
      const x = X0 + (X1 - X0) * i / n, f = Math.max(0, (x - d.x0) / DX), k = Math.min(m - 1, f | 0), y = x <= d.x0 ? Y0 : d.ys[k] + (d.ys[k + 1] - d.ys[k]) * Math.min(1, f - k), w = smooth01((x - X0) / into) * (out ? smooth01((X1 - x) / out) : 1);
      b._push(x, y - 0.03 - w * (depth + bed * noise1(x / 2.3, 5)), 0.015);
    }
    b.a = d.lipAngle;
  };

  part('yayla', () => {
    b.go(15, -8).gearLine(5, { from: -8 }).natural(24, -10, { amp: 0.22 }).rollers(2, { h: 0.42, len: 8 }).go(9, -9).hint('jump', -5);
    b.jump({ angle: 18, up: 3.6, gap: 4, drop: 0.5, table: true, land: -20, down: 11, out: -9 }).gearArc(3, { v: 11 }).go(12, -10);
  });
  part('orman', () => {
    b.rocks(9, -11, 0.08).natural(28, -12, { amp: 0.32 }).gearLine(4, { from: -20 }).checkpoint().go(10, -10);
    b.jump({ angle: 28, up: 5.4, gap: 8, drop: 2.0, table: true, land: -25, down: 18, out: -10, title: 'İlk takla', points: 300 }).hintAir('flipB', 0.8).gearArc(5, { v: 13 }).go(14, -11);
  });
  part('kovan', () => {
    b.natural(26, -12, { amp: 0.36 }).smashable('seftali', -9, 0, 3, 1.5).go(9, -10);
    b.jump({ angle: 29, up: 5.6, gap: 9, drop: 2.2, table: true, land: -26, down: 18, out: -10 }).hintAir('trick', 0.8).gearArc(5, { v: 13.5 }).go(16, -11).checkpoint();
  });
  part('dere', () => {
    b.go(7, -9).deck({ style: 'logbridge', z: 1.35 }, (d) => d.turn(1, 2.2).go(4.5).turn(-11, 2.6)); under(1.5, { into: 2.2, out: 2.2 });
    b.natural(13, -11, { amp: 0.2 }).gearLine(4, { from: 3, step: 2.2 });
    b.deck({ style: 'ladder', z: 1.15 }, (d) => d.turn(-1, 3).go(7).turn(-15, 3.5).go(3).turn(-2, 3.5).go(6).turn(5, 2.5).go(1.2)); under(1.75, { into: 3.2, out: 0 });
    b.mark('lip', { angle: 5 }); b.a = -24; b.go(10, -24).go(15, -10);
    b.jump({ angle: 29, up: 5.6, gap: 9.5, drop: 2.0, depth: 1.25, land: -26, down: 18, out: -10, title: 'Dere atlayışı', points: 500, name: 'dere' }).hintAir('flipF', 0.8).gearArc(5, { v: 13.5 }).go(18, -11).checkpoint();
  });
  part('orman2', () => {
    b.rollers(3, { h: 0.55, len: 7.5 }).hint('crazy').go(9, -11);
    b.deck({ style: 'bigfir', z: 0.95 }, (d) => d.turn(2, 2.2).go(1.4).turn(-7, 1.2).go(15, -7)); under(1.55, { into: 3.6, out: 0 });
    b.feature('drop', 0, { kind: 'drop', h: 1.6, gap: 3 }); b.mark('lip', { angle: -7 }); const lx = b.x, ly = b.y; b.a = -26; b.go(13, -26).turn(-10, 4).end({ lipX: lx, lipY: ly }).gearArc(4, { v: 13, angle: -7, up: 2.4, t0: 0.05, t1: 1.0 });
    b.natural(24, -12, { amp: 0.35 }).go(8, -10);
    b.jump({ angle: 28, up: 5.4, gap: 8.5, drop: 1.8, table: true, land: -26, down: 18, out: -10 }).gearArc(5, { v: 13.5 }).go(15, -11);
  });
  part('teleferik', () => {
    b.checkpoint().natural(18, -11, { amp: 0.3 }).go(9, -10);
    b.jump({ angle: 30, up: 5.8, gap: 10.5, drop: 2.2, depth: 1.3, land: -27, down: 20, out: -9, title: 'Teleferik altı', points: 600 }).gearArc(6, { v: 14.5 }).go(18, -10);
    b.rollers(3, { h: 0.6, len: 7.5 }).go(10, -11);
    b.jump({ angle: 29, up: 5.6, gap: 10, drop: 2.0, table: true, land: -26, down: 19, out: -10 }).gearArc(5, { v: 14 }).go(16, -11);
  });
  part('kulube', () => {
    b.natural(20, -10, { amp: 0.25 }).smashable('seftali', -10, 0, 4, 1.4).checkpoint().go(10, -9);
    b.jump({ angle: 30, up: 5.6, gap: 9.5, drop: 2.0, depth: 1.2, land: -26, down: 19, out: -10, title: 'Kütük atlayışı', points: 700, name: 'kutuk' }).gearArc(5, { v: 14 }).go(16, -11);
  });
  part('orman3', () => {
    b.rocks(9, -11, 0.09).natural(20, -12.5, { amp: 0.35 }).go(7, -10);
    b.jump({ angle: 27, up: 5.2, gap: 8, drop: 1.8, table: true, land: -25, down: 16, out: -10 }).gearArc(4, { v: 13 }).go(12, -11);
  });
  part('final', () => {
    b.checkpoint().go(20, -12.5).gearLine(4, { from: -14 });
    b.jump({ angle: 33, up: 6.4, gap: 14, drop: 3.6, depth: 1.8, land: -28, down: 24, out: -8, title: 'Büyük Göknar', points: 1000, name: 'final' }).gearArc(7, { v: 16.5 }).go(26, -7);
  });
  return b.finish().build({ id: 'uludag' });
}
