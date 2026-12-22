import { TrackBuilder } from '../track.js';
import { wall, roof as dam } from './sides.js';
import { kickerLine, landingLine } from '../kicker.js';

// Balat: from the hill through coloured streets and stairs down to the Golden Horn. The first map: it teaches one thing after the other:
// jump → stairs → drop from a wall → a trick over the big stairs → roof transfer → flip down from the roof → flip in the biggest air.
export default function balat() {
  const b = new TrackBuilder({ seed: 5, surface: 'cobble', rough: 0.6, kits: ['balat', 'street_balat'] }); b.roughness(0.006);
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); }, K = { low: kickerLine(0.62, 17), mid: kickerLine(1.05, 25), big: kickerLine(1.5, 31), land: landingLine(1.0, 22) };

  // the square at the top: rolling start, first gears, a small ramp over a row of crates
  zone('meydan', () => { b.go(9, -5).hint('steer', -3).gearLine(6, { from: -1, step: 1.7, z: 0.9 }).go(13, -7).hint('jump', -3).kicker('kicker_wood_s', { top: K.low, title: null }).gearArc(4, { v: 9.5 }).smashable('crate', 1.6, 0, 3, 0.8).go(5.4).land().go(12, -9).checkpoint(); });
  // first stairs, short and gentle, with a landing in between
  zone('merdiven', () => { b.go(5, -4).stairs(11, { h: 0.15, w: 0.44 }).gearLine(5, { from: -4.4, step: 1.3, h: 1.0 }).go(6, -3).hint('transfer', -4).stairs(16, { h: 0.16, w: 0.40 }).go(13, -6).smashable('pot', -5, 0, 1); wall(b, 19.4); });
  // a wall across the street: roll off its edge
zone('duvar', () => { b.go(9, -6).edge({ h: 1.5, gap: 3.5 }).ledge(1.5).go(4, -16).go(12, -13).go(14, -5).checkpoint(); });
  // over the whole flight of stairs
  zone('ucus', () => { b.go(14, -9).surface('asphalt').go(10, -8).hint('jump', -1).kicker('kicker_wood_m', { top: K.mid, title: 'Merdiven Uçuşu', points: 600 }).gearArc(6, { v: 11 }).go(1.4, -3).stairs(14, { h: 0.17, w: 0.42 }).go(1.6, -14).land().hintAir('trick').go(14, -14).surface('cobble').go(16, -5); dam(b, 'side_roof_12', { back: 15.5 }); });
  // café square: flat, a long bench to keep the front wheel up, things to smash
  zone('kahve', () => { b.go(10, -3).hunt('dayi', { dx: 3, len: 80 }).hint('dayi', 6).smashable('crate', -4, 0, 2, 1.0).go(16, -4).gearLine(6, { from: -13, step: 1.6 }).go(8, -7).checkpoint(); });
  // three soft waves and two ramps in a row: the first rhythm part, everything can also just be rolled
  zone('ritim', () => { b.go(8, -9).hint('fast', -2).rollers(3, { h: 0.45, len: 8, angle: -9 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(7, -9).kicker('kicker_wood_s', { top: K.low, title: 'Bir', points: 200 }).gearArc(4, { v: 11 }).go(5.6).land().go(13, -10).kicker('kicker_wood_m', { top: K.mid, title: 'İki', points: 400 }).gearArc(5, { v: 12 }).go(7.5, -10).land().go(14, -13).go(9, -5).checkpoint(); });
  // onto the flat roof of the garage and off again at its end
zone('cati', () => {
    b.go(12, -10).go(6, -6).kicker('kicker_wood_l', { top: K.big, title: 'Çatı Transferi', points: 900 }).gearArc(5, { v: 11 }).go(3.4, -4).land({ dx: 1.5, y: b.y + 2.3 }).block('garage_roof', { top: [[0, 0], [9.4, 0]], up: 2.3 });
    b.gearLine(4, { from: -7.5, step: 1.7, h: 1.0 }).edge({ y: b.roof.y1, h: 3.4, gap: 6.5, title: 'Çatıdan İniş', points: 500 }).hintAir('flipB').go(4, -12).go(16, -17).go(14, -6); });
  // market street: steep, crates and pots to smash on both sides, then a wall and a flight of steps in one leap
  zone('pazar', () => { b.checkpoint().go(10, -12).folk('teyze', { dx: 5 }).smashable('crate', -3, 0, 3, 0.8, 1.6).gearLine(5, { from: -8, step: 1.7, z: -1.6 }).go(12, -9).smashable('pot', -4, 0, 3, 0.8, -2.0).gearLine(5, { from: -8, step: 1.7, z: 0.8 }).go(12, -8).boost(5, 15).go(4, -6).edge({ h: 2.9, gap: 7, title: 'Pazar Duvarı', points: 700 }).hintAir('trick', 2.5).gearArc(5, { v: 13, angle: -6 }).ledge(1.6).go(1.2, -4).stairs(9, { h: 0.16, w: 0.42 }).go(3, -13).go(16, -15).go(12, -6); });
  // the long stairs: forty steps, rattling fast, then the biggest jump over the lower street
  zone('kirkmerdiven', () => { b.checkpoint().go(12, -6).stairs(20, { h: 0.16, w: 0.40 }).gearLine(5, { from: -7, step: 1.5, h: 1.0 }).go(5, -4).stairs(20, { h: 0.16, w: 0.40 }).gearLine(5, { from: -7, step: 1.5, h: 1.0 }).go(9, -7); wall(b, 17); dam(b, 'side_roof_12', { back: 11.5, up: 1.4 }); });
  zone('buyuk', () => { b.go(16, -11).boost(5, 15).go(5, -8).kicker('kicker_wood_l', { top: K.big, title: 'Haliç Uçuşu', points: 1200 }).gearArc(8, { v: 14 }).go(3, -3).ledge(2.4).go(5, -6).stairs(8, { h: 0.17, w: 0.42 }).go(3, -10).land().hintAir('flipB', 2.5).go(16, -16).go(18, -6); });
  // along the shore to the tea garden
  zone('sahil', () => { b.checkpoint().surface('slab').go(18, -3).gearLine(5, { from: -10 }).kicker('kicker_wood_s', { top: K.mid, title: 'Çay Bahçesi', points: 400 }).gearArc(4, { v: 11 }).go(7, -2).land().go(20, -4).smashable('crate', -7, 0, 3, 0.8).go(12, -2); });
  void K.land; return b.finish(46).build({ biome: 'balat' });
}
