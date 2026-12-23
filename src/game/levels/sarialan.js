import { TrackBuilder } from '../track.js';
import { kickerLine } from '../kicker.js';
import { wall } from './sides.js';

// Sarıalan in autumn: the other side of the mountain, under golden larches. Four tables in one rhythm, two fallen trunks one after the other,
// two log bridges over the same stream, steps of granite, and the long way down to the plain.
export default function sarialan() {
  const b = new TrackBuilder({ seed: 29, surface: 'dirt', rough: 0.8, kits: ['uludag'] }); b.roughness(0.010);
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); }, K = { low: kickerLine(0.62, 17), mid: kickerLine(1.05, 25), big: kickerLine(1.5, 31) };
  const flat = (n) => [[0, 0], [n, 0]], gears = (n, from, step = 1.8, h = 1.0) => b.gearLine(n, { from, step, h });
  // the next block starts `gap` metres after the last one and `down` metres lower
  const next = (model, len, gap, down, o = {}) => { const y = b.roof.y1; b.edge({ y, h: down, gap, title: o.title, points: o.points }).go(gap, o.angle ?? -8).block(model, { up: y - down - b.y, top: flat(len) }); };
  const off = (h, gap, title, points) => b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + h, gap, title, points }).go(4, -12);
  const table = (title, points, gap, o = {}) => b.jump({ angle: 26, up: 5.0, gap, drop: 1.7, table: true, land: -24, down: 11, out: -10, title, points, ...o }).gearArc(5, { v: 13 });

  // the high plain: grass, a wave, a first small table
  zone('duzluk', () => { b.go(10, -6).gearLine(6, { from: -1, step: 1.7, z: 0.9 }).natural(12, -8, { amp: 0.2 }).rollers(2, { h: 0.42, len: 8, angle: -8 }).go(6, -9);
    b.jump({ angle: 17, up: 3.4, gap: 5, drop: 0.6, table: true, land: -20, down: 9, out: -9, title: 'Sabah Turu', points: 200 }).gearArc(4, { v: 11 }).go(12, -9).checkpoint(); });
  // larches: four tables, one beat
  zone('melezler', () => { b.natural(12, -10, { amp: 0.24 }).gearLine(4, { from: -9, step: 2.0, z: -1.3 }).go(7, -10); table('Bir', 300, 7); b.go(12, -10); table('İki', 400, 7.5); b.go(12, -10); table('Üç', 500, 8); b.go(12, -10); table('Dört Dörtlük', 800, 9, { angle: 28, up: 5.4, drop: 2.0, land: -25, down: 15 }); b.hintAir('flipB').go(14, -11).checkpoint(); });
  // two giants lie across each other
  zone('kutukler', () => { b.hunt('kopek', { len: 80 }).go(9, -9).boost(4, 13).go(4, -3).ledge(1.7).block('log_ride', { up: 1.7, top: flat(12) }); gears(5, -9.5);
    next('log_ride', 12, 2.8, 1.0, { title: 'İki Dev', points: 600, angle: -6 }); gears(5, -9.5);
    off(1.0, 5, 'Kütükten İniş', 400); b.go(15, -16).go(11, -12); wall(b, 9); });
  // the same stream twice
  zone('kopruler', () => { b.checkpoint().go(10, -9).boost(4, 13).go(4, -2).ledge(2.8).block('bridge_log', { up: 2.8, top: flat(10) }); gears(5, -8.5);
    { const y = b.roof.y1; b.edge({ y, h: 1.6, gap: 3.6, title: 'Köprüden Köprüye', points: 700 }).go(3.6, -8).block('bridge_log', { up: y - 1.6 - b.y, top: flat(10) }); } gears(5, -8.5);
    off(0.9, 6, 'Dere Boyu', 500); b.go(15, -16).go(10, -9).boost(4, 14).go(3, -7);
    b.jump({ angle: 28, up: 5.6, gap: 10, drop: 2.4, depth: 1.8, land: -25, down: 16, out: -10, title: 'Dereyi Atla', points: 800, name: 'dere' }).hintAir('flipF').gearArc(6, { v: 13.5 }).go(14, -11); });
  // dark firs: waves, a rock, a ramp of logs
  zone('karanlik', () => { b.checkpoint().hunt('kopek', { len: 75 }).rollers(3, { h: 0.5, len: 8, angle: -10 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(9, -10).smashable('crate', -4, 0, 2, 0.9, -1.6).edge({ h: 2.4, gap: 5.5, title: 'Kaya Basamağı', points: 500 }).ledge(1.9).go(3, -14).go(14, -16).go(9, -9); });
  // the farm: up onto the barn, over hay
  zone('ciftlik', () => { b.checkpoint().natural(16, -4, { amp: 0.2 }).smashable('hay', -7, 0, 3, 1.2, 1.4).gearLine(5, { from: -11, step: 1.8, z: -1.2 }).go(9, 3).go(5, -3).kicker('kicker_log_l', { top: K.big, title: 'Ahırın Damı', points: 900 }).gearArc(5, { v: 11 }).go(3.4, -4).land({ dx: 1.5, y: b.y + 2.5 }).block('barn_roof', { top: flat(9.4), up: 2.5 }); gears(4, -7.5, 1.7);
    off(1.0, 6.5, 'Samanlığa', 500); b.smashable('hay', 6, 0, 3, 1.2).go(17, -17).go(12, -8); });
  // steps of granite above the valley
  zone('granit', () => { b.checkpoint().go(10, -9).boost(5, 16).go(4, -3).ledge(2.8).block('rock_slab', { up: 2.8, top: flat(9) }); gears(3, -6.5);
    next('rock_slab', 9, 3.2, 1.6, { title: 'Granit', points: 500 }); gears(3, -6.5); next('rock_slab', 9, 3.6, 2.0, { title: 'Dev Basamak', points: 700 }); gears(3, -6.5);
    off(1.0, 7, 'Kayadan Uçuş', 600); b.go(19, -18).go(12, -8); });
  // the edge: gold below, the plain behind it
  zone('yamac', () => { b.checkpoint().go(13, -11).boost(5, 16).go(5, -8).kicker('kicker_log_l', { top: K.big, title: 'Sarı Vadi', points: 1300 }).gearArc(8, { v: 15 }).go(3, -4).ledge(2.6).go(6, -14).go(4, -16).land().hintAir('trick', 2.5).go(28, -18).go(16, -7).smashable('hay', -7, 0, 3, 1.1).go(12, -3); });
  return b.finish(46).build({ biome: 'uludag' });
}
