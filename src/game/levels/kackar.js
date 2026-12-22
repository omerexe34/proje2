import { TrackBuilder } from '../track.js';
// Kaçkar: from a ridge above the sea of clouds down into the mist and out again beside a wild stream.
// ridge → yayla village (ladders at balcony height, over a barn roof) → humpback stone bridge below the waterfall → spruce forest
// with roots and rocks → tea terraces → the jump across the Fırtına stream.
export default function kackar() {
  const b = new TrackBuilder({ seed: 41 });
  // The biome places its scenery, its air and its hillside by these names
  const part = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); return b; };
  // Ground that nobody rides on: a smooth line from here to (x, y), arriving with slope `angle`
  const reach = (x, y, angle, amp = 0.02) => {
    const x0 = b.x, y0 = b.y, L = x - x0, m0 = Math.tan(b.a * Math.PI / 180) * L, m1 = Math.tan(angle * Math.PI / 180) * L, n = Math.ceil(L / 0.1);
    for (let i = 1; i <= n; i++) { const t = i / n, t2 = t * t, t3 = t2 * t; b._push(x0 + L * t, (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * m0 + (3 * t2 - 2 * t3) * y + (t3 - t2) * m1, amp); }
    b.a = angle; return b;
  };
  const end = () => { const d = b.lastDeck; return { x: d.x0 + (d.ys.length - 1) * 0.2, y: d.ys[d.ys.length - 1], a: d.lipAngle, d }; };
  // Where a stream runs down the hill and under the trail: a short wooden bridge over a small ditch
  const brook = (w = 4.6, h = 1.0) => {
    const a = b.a; b.mark('brook', { w, h }); b.deck({ style: 'kopru', y: 0.015, x: -1.0, z: 1.25 }, (d) => d.go(w + 2.0, a));
    const x0 = b.x, y0 = b.y, k = Math.tan(a * Math.PI / 180); b.go(0.3); b.cliff(h, 0.9); reach(x0 + w / 2, y0 + k * w / 2 - h - 0.25, 0); reach(x0 + w - 1.1, y0 + k * w - h - 0.1, 20); b._push(x0 + w - 0.2, y0 + k * (w - 0.2) - 0.02, 0); b._push(x0 + w, y0 + k * w, 0); b.a = a; return b.go(1.2, a);
  };

  part('sirt', () => {
    b.go(14, -8).gearLine(5, { from: -8 }).natural(30, -10, { amp: 0.25 }).rollers(3, { h: 0.5, len: 7.5, angle: -9 }).go(8, -10).hint('jump', -3);
    b.jump({ angle: 24, up: 4.6, gap: 8, drop: 1.0, table: true, down: 11, out: -10, lipSurf: 'dirt' }).gearArc(4, { v: 12.5 }).go(12, -11);
    b.rocks(11, -10, 0.11).natural(18, -12, { amp: 0.3 }).go(7, -10);
    b.jump({ angle: 31, up: 5.6, gap: 11, drop: 2.4, depth: 3, down: 14, out: -9, title: 'Bulut Atlayışı', points: 300 }).hintAir('flipB', 0.8).gearArc(5, { v: 14 }).go(16, -9).checkpoint();
  });

  part('yayla', () => {
    b.go(10, -9).smashable('gugum', 0, 0, 5, 1.1).go(12, -9);
    // the ladder line: starts level with the trail, stays at balcony height while the lane below drops away
    const x0 = b.x, y0 = b.y; b.deck({ style: 'balkon', y: 0.02, z: 1.2 }, (d) => d.go(6, -5).go(12, -7).turn(-1, 4).go(5).turn(-11, 4).go(8).turn(-3, 4).go(7).turn(-8, 3).go(4)); b.gearLine(8, { from: 6, step: 5.4 }); let e = end();
    b.mark('balkon', { x0, x1: e.x });
    // the barn: up its roof and off the ridge
    b.zones.push({ name: 'ahir', x0: e.x, x1: e.x + 7.6 }); const lx = e.x; b.lastDeck.next = 'dam';
    { const T = { x: e.x - b.x, y: e.y - b.y }; b.deck({ style: 'dam', surf: 'metal', y: T.y - 0.02, x: T.x - 0.1, z: 2.6 }, (d) => { d.a = e.a; d.turn(15, 3.6).go(4.2); }); } e = end();
    b.go(3, -22).go(14, -24, 3).go(10, -7, 4).go(12, -6); reach(lx - 3, e.y - 4.6, -9); b.go(9.5, -8); reach(e.x + 3, e.y - 5.6, -24);
    b._f = { type: 'jump', x0: e.x - 7, y0: e.y, kind: 'gap', angle: 15, gap: 10, drop: 4.6, title: 'Dam Atlayışı', points: 500 }; b.marks.push({ type: 'lip', x: e.x, y: e.y, angle: 15 });
    reach(e.x + 10, e.y - 4.6 - 0.0, -28); b.mark('knuckle'); b.go(15, -28).turn(-9, 5); b.end({ lipX: e.x, lipY: e.y }); b.gearArc(5, { v: 14 });
    b.go(14, -9).rollers(3, { h: 0.6, len: 8.5, angle: -9 }).go(8, -9);
    b.jump({ angle: 28, up: 5.2, gap: 9, drop: 1.4, table: true, down: 12, out: -9 }).gearArc(4, { v: 13.5 }).go(18, -9).checkpoint();
  });

  part('kopru', () => {
    b.natural(20, -12, { amp: 0.25 }).go(12, -9);
    // stone arch over the gorge: a natural kicker, land on its far slope
    const y0 = b.y; b.mark('kemer'); b.deck({ style: 'kemer', surf: 'cobble', y: 0.02, z: 1.35 }, (d) => d.turn(13, 6).go(4.5).turn(-20, 9).go(9).turn(-9, 6).go(2)); const e = end(); b.gearLine(6, { from: 3, step: 4.2, h: 1.2 });
    b.go(2.2, -6); b.cliff(7, 1.6); b.cliff(6, 2.6); reach(e.x - 11, y0 - 15.5, 0); reach(e.x - 5.2, y0 - 14.6, 24); b.cliff(-(e.y - 0.06 - (y0 - 14.6)) * 0.55, 1.8); b.cliff(-(e.y - 0.06 - b.y), 1.6); reach(e.x - 0.3, e.y - 0.05, -9); b.a = -9;
    b.go(16, -9);
  });

  part('orman', () => {
    b.natural(16, -12, { amp: 0.35 }).rocks(13, -10, 0.13).go(6, -9); brook(4.6, 1.1); b.go(8, -11);
    b.jump({ angle: 31, up: 5.6, gap: 12, drop: 2.4, depth: 2.4, down: 14, out: -10, title: 'Devrik Ladin', points: 500 }).hintAir('trick', 0.8).gearArc(5, { v: 14.5 }).go(14, -11);
    b.rocks(14, -11, 0.14).go(5, -8).drop({ h: 2.2, gap: 4, down: 10, out: -9 }).go(10, -10).checkpoint();
    b.deck({ style: 'ladder', y: 0.02, z: 1.15 }, (d) => d.go(7, -5).turn(-12, 4).go(6).turn(-2, 4).go(5).turn(6, 3).go(1.4)); b.gearLine(5, { from: 4, step: 4.4 });
    { const e = end(); b.go(5, -20).go(9, -16).go(8, -8); reach(e.x + 1, e.y - 3.3, -20); b._f = { type: 'jump', x0: e.x - 5, y0: e.y, kind: 'gap', angle: 6, gap: 6, drop: 3.4 }; b.marks.push({ type: 'lip', x: e.x, y: e.y, angle: 6 }); reach(e.x + 6, e.y - 3.6, -26); b.mark('knuckle'); b.go(10, -26).turn(-10, 4); b.end({ lipX: e.x, lipY: e.y }); }
    b.go(12, -11); brook(4.2, 0.9); b.natural(16, -11, { amp: 0.3 }).go(6, -10);
    b.jump({ angle: 30, up: 5.6, gap: 12, drop: 2.0, table: true, down: 14, out: -9 }).gearArc(5, { v: 14.5 }).go(18, -9).checkpoint();
  });

  part('cay', () => {
    b.go(10, -7).smashable('sepet', 0, 0, 6, 1.1).go(14, -8);
    // the terraces: a staircase of step-downs
    for (let i = 0; i < 4; i++) { b.jump({ angle: 17 + i * 2, up: 4.2, gap: 8 + i, drop: 3.0 + i * 0.25, depth: 0.6, land: -27, down: 9 + i, out: -5, name: 'teras', title: i === 3 ? 'Çay Basamakları' : undefined, points: 700 }).gearArc(3, { v: 13 }); b.go(i === 3 ? 12 : 9, -5); }
    b.checkpoint().go(6, -8).smashable('sepet', 0, 0, 6, 1.1).go(14, -10);
  });

  part('dere', () => {
    b.rollers(3, { h: 0.7, len: 9, angle: -11 }).go(12, -13).go(12, -15).go(7, -10);
    b.canyon({ angle: 32, up: 6.6, gap: 18, drop: 5.5, depth: 9, land: -29, down: 20, out: -8, name: 'canyon', title: 'Fırtına Geçidi', points: 1500 }).gearArc(8, { v: 17 }).go(28, -6);
  });
  return b.finish().build({ id: 'kackar' });
}
