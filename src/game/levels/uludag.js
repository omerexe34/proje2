import { TrackBuilder } from '../track.js';
import { kickerLine } from '../kicker.js';
import { wall } from './sides.js';

// Uludağ: the mountain. From the high pasture through the fir forest down to the edge of the valley. Earth and timber instead of stone:
// dirt jumps, a fallen giant fir, the flat roof of a barn, a log bridge over the stream and granite slabs below the cable car.
export default function uludag() {
  const b = new TrackBuilder({ seed: 11, surface: 'dirt', rough: 0.8, kits: ['uludag'] }); b.roughness(0.010);
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); }, K = { low: kickerLine(0.62, 17), mid: kickerLine(1.05, 25), big: kickerLine(1.5, 31) };
  // the next block starts `gap` metres after the last one and `down` metres lower
  const next = (model, len, gap, down, o = {}) => { const y = b.roof.y1; b.edge({ y, h: down, gap, title: o.title, points: o.points }).go(gap, o.angle ?? -8).block(model, { up: y - down - b.y, top: [[0, 0], [len, 0]] }); };

  // high pasture beside the mountain hut: rolling start, a wave, the first table
  zone('yayla', () => { b.go(10, -6).gearLine(6, { from: -1, step: 1.7, z: 0.9 }).natural(14, -8, { amp: 0.2 }).rollers(2, { h: 0.42, len: 8, angle: -8 }).go(7, -9);
    b.jump({ angle: 17, up: 3.4, gap: 5, drop: 0.6, table: true, land: -20, down: 9, out: -9, title: 'Günaydın', points: 200 }).gearArc(4, { v: 11 }).go(12, -9).checkpoint(); });
  // into the forest: roots, then the first real jump
  zone('orman', () => { b.hunt('kopek', { len: 60 }).natural(18, -11, { amp: 0.28 }).gearLine(5, { from: -12, step: 2.0, z: -1.3 }).go(8, -10);
    b.jump({ angle: 26, up: 5.2, gap: 8, drop: 1.8, table: true, land: -24, down: 15, out: -10, title: 'İlk Takla', points: 400 }).hintAir('flipB').gearArc(5, { v: 13 }).go(14, -11); });
  // the fallen giant: over the root plate onto the trunk, along it, down its thin end
  zone('devrik', () => { b.checkpoint().go(8, -9).boost(4, 13).go(4, -3).ledge(1.5).block('log_ride', { up: 1.5, top: [[0, 0], [12, 0]] }); b.gearLine(5, { from: -9.5, step: 1.8, h: 1.0 });
    b.edge({ y: b.roof.y1, h: 2.5, gap: 5, title: 'Dev Göknar', points: 500 }).go(3, -12).go(15, -16).go(11, -13); wall(b, 10); });
  // glade with the bee hives: ramp up onto the barn
  zone('kovan', () => { b.natural(14, -8, { amp: 0.2 }).smashable('hay', -7, 0, 3, 1.2, 1.4).gearLine(5, { from: -9, step: 1.8, z: -1.0 }).go(8, -10).go(5, -6).kicker('kicker_log_l', { top: K.big, title: 'Ahır Transferi', points: 900 }).gearArc(5, { v: 11 }).go(3.4, -4).land({ dx: 1.5, y: b.y + 2.5 }).block('barn_roof', { top: [[0, 0], [9.4, 0]], up: 2.5 });
    b.gearLine(4, { from: -7.5, step: 1.7, h: 1.0 }).edge({ y: b.roof.y1, h: 3.6, gap: 6.5, title: 'Ahırdan İniş', points: 500 }).go(4, -12).go(17, -17).go(12, -7).checkpoint(); });
  // the stream: the bank falls away, the bridge carries on, behind it a leap over the ford
  zone('dere', () => { b.go(8, -8).go(4, -2).ledge(2.8).block('bridge_log', { up: 2.8, top: [[0, 0], [10, 0]] }); b.gearLine(5, { from: -8.5, step: 1.7, h: 1.0 });
    b.edge({ y: b.roof.y1, h: 3.4, gap: 6, title: 'Dere Köprüsü', points: 500 }).go(4, -10).go(15, -16).go(9, -9).boost(4, 14).go(3, -7);
    b.jump({ angle: 28, up: 5.6, gap: 9.5, drop: 2.2, depth: 1.6, land: -25, down: 16, out: -10, title: 'Dere Atlayışı', points: 700, name: 'dere' }).hintAir('flipF').gearArc(6, { v: 13.5 }).go(14, -11); });
  // old forest: waves, a wall of rock, dark and fast
  zone('eskiorman', () => { b.checkpoint().hunt('kopek', { len: 80 }).rollers(3, { h: 0.5, len: 8, angle: -10 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(10, -10).smashable('crate', -4, 0, 2, 0.9, -1.6).edge({ h: 2.0, gap: 5, title: 'Kaya Düşüşü', points: 400 }).ledge(1.6).go(3, -14).go(13, -16).go(9, -9);
    b.kicker('kicker_log_m', { top: K.mid, title: 'Kütük Rampa', points: 500 }).gearArc(5, { v: 12.5 }).go(7.5, -11).land().go(14, -14).go(9, -8); });
  // below the cable car: from granite slab to granite slab
  zone('teleferik', () => { b.checkpoint().go(10, -9).boost(5, 16).go(4, -3).ledge(2.6).block('rock_slab', { up: 2.6, top: [[0, 0], [9, 0]] }); b.gearLine(3, { from: -6.5, step: 1.8, h: 1.0 });
    next('rock_slab', 9, 3.0, 1.5, { title: 'Granit', points: 500 }); b.gearLine(3, { from: -6.5, step: 1.8, h: 1.0 });
    next('rock_slab', 9, 3.4, 1.9, { title: 'Teleferik Altı', points: 700 }); b.gearLine(3, { from: -6.5, step: 1.8, h: 1.0 });
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 1.0, gap: 7, title: 'Kayadan İniş', points: 600 }).go(4, -12).go(19, -18).go(12, -8); });
  // the mountain hut: spectators, hay, two tables in rhythm
  zone('kulube', () => { b.checkpoint().natural(14, -9, { amp: 0.2 }).smashable('hay', -6, 0, 4, 1.1, 1.2).gearLine(5, { from: -10, step: 1.8, z: -1.2 }).go(7, -9);
    b.jump({ angle: 26, up: 5.0, gap: 8, drop: 1.6, table: true, land: -24, down: 11, out: -10, title: 'Bir', points: 400 }).gearArc(5, { v: 13 }).go(13, -10);
    b.jump({ angle: 28, up: 5.4, gap: 9.5, drop: 2.0, table: true, land: -25, down: 15, out: -10, title: 'İki', points: 600 }).gearArc(5, { v: 13.5 }).go(14, -11); });
  // the forest opens and the whole valley lies below
  zone('vadi', () => { b.checkpoint().go(14, -11).gearLine(5, { from: -10, step: 1.8 }).boost(5, 16).go(5, -8).kicker('kicker_log_l', { top: K.big, title: 'Vadi Uçuşu', points: 1200 }).gearArc(8, { v: 15 }).go(3, -4).ledge(2.6).go(6, -14).go(4, -16).land().hintAir('trick', 2.5).go(30, -18).go(18, -7).smashable('hay', -7, 0, 3, 1.1).go(12, -3); });
  return b.finish(46).build({ biome: 'uludag' });
}
