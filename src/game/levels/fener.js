import { TrackBuilder } from '../track.js';
import { wall, roof as dam } from './sides.js';
import { kickerLine } from '../kicker.js';

// Fener at sunset: the neighbour of Balat, longer and wilder. Over the roofs of the minibuses at their stop, down a double flight of stairs in two leaps,
// twice onto the roofs, along the walls of the long stairs and at the end over the old tram to the shore.
export default function fener() {
  const b = new TrackBuilder({ seed: 47, surface: 'cobble', rough: 0.6, kits: ['balat', 'street_balat'] }); b.roughness(0.006);
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); }, K = { low: kickerLine(0.62, 17), mid: kickerLine(1.05, 25), big: kickerLine(1.5, 31) };
  // the roof of a parked bus or tram: level with the street above the wall it stands under
  const bus = (model, y, tint, o = {}) => { const T = b.kit(model).top, a = T[0][0], e = T[T.length - 1][0], h = Math.max(...T.map((p) => p[1])); b.ride(model, { dx: -a, y: y - h, half: 0.95, tint, top: { force: T.map(([x, v]) => [x, Math.max(v, h - 0.03)]) }, surf: 'metal', ...o }); b.go(e - a); b.roof = { y1: y }; };
  const hop = (model, gap, down, tint, o = {}) => { const y = b.roof.y1 - down; b.edge({ y: b.roof.y1, h: down, gap, title: o.title, points: o.points }).go(gap, o.a ?? -4); bus(model, y, tint); };

  // below the red school: the bell rings, off we go
  zone('okul', () => { b.go(9, -5).gearLine(6, { from: -1, step: 1.7, z: 0.9 }).go(12, -8).kicker('kicker_wood_s', { top: K.low, title: 'Zil Çaldı', points: 200 }).gearArc(4, { v: 10 }).smashable('crate', 1.6, 0, 3, 0.8).go(5.6).land().go(13, -10).go(6, -6).checkpoint(); });
  // the minibus stop: three of them in a row under the wall, roof to roof
  zone('durak', () => {
    b.go(10, -9).boost(4, 13).go(4, -2).ledge(2.75); bus('minibus', b.y + 2.75, '#e8b23a'); b.gearLine(2, { from: -3.4, step: 1.8, h: 1.0 });
    hop('minibus', 1.8, 0.45, '#d8d4c6', { title: 'Dolmuş Durağı', points: 400 }); b.gearLine(2, { from: -3.4, step: 1.8, h: 1.0 });
    hop('minibus', 2.2, 0.60, '#7fa8c2', { title: 'Üç Dolmuş', points: 500 }); b.gearLine(2, { from: -3.4, step: 1.8, h: 1.0 });
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 0.9, gap: 6, title: 'Son Durak', points: 400 }).go(4, -12).go(16, -16).go(12, -6).checkpoint(); });
  // the double flight: two leaps with a landing in between
  zone('cifte', () => {
    b.go(10, -9).boost(4, 13).go(4, -7).kicker('kicker_wood_m', { top: K.mid, title: 'Çifte Merdiven', points: 500 }).gearArc(5, { v: 12 }).go(1.2, -3).stairs(12, { h: 0.17, w: 0.42 }).go(1.8, -14).land().go(12, -13).go(9, -6);
    b.kicker('kicker_wood_m', { top: K.mid, title: 'İkinci Kat', points: 700 }).gearArc(6, { v: 13 }).go(1.4, -3).stairs(15, { h: 0.17, w: 0.42 }).go(1.6, -14).land().hintAir('flipB').go(16, -15).go(13, -6); dam(b, 'side_roof_9', { back: 14, len: 9 }); });
  // narrow lane between the houses: slippers, crates and whoever sits at the corner
  zone('sokak', () => { b.checkpoint().folk('teyze', { dx: 7 }).go(12, -9).smashable('crate', -4, 0, 3, 0.8, -1.7).gearLine(5, { from: -9, step: 1.7, z: 0.8 }).hunt('dayi', { dx: 4, len: 85 }).go(13, -11).smashable('pot', -5, 0, 3, 0.8, 0.9).gearLine(5, { from: -9, step: 1.7, z: -1.8 }).rollers(3, { h: 0.5, len: 8, angle: -9 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(10, -10).folk('teyze', { dx: 5 }).go(12, -7).checkpoint(); });
  // onto the garage and from there to the next one
  zone('damlar', () => {
    b.go(12, -10).go(6, -6).kicker('kicker_wood_l', { top: K.big, title: 'Dama Çıkış', points: 900 }).gearArc(5, { v: 11 }).go(3.4, -4).land({ dx: 1.5, y: b.y + 2.3 }).block('garage_roof', { top: [[0, 0], [9.4, 0]], up: 2.3 }); b.gearLine(4, { from: -7.5, step: 1.7, h: 1.0 });
    { const y = b.roof.y1; b.edge({ y, h: 1.5, gap: 3.4, title: 'Damdan Dama', points: 600 }).go(3.4, -8).block('garage_roof', { up: y - 1.5 - b.y, top: [[0, 0], [9.4, 0]] }); } b.gearLine(4, { from: -7.5, step: 1.7, h: 1.0 });
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 1.0, gap: 6.5, title: 'Damdan İniş', points: 500 }).hintAir('flipB').go(4, -12).go(17, -17).go(12, -7).checkpoint(); });
  // market hour: awnings, crates, a dog, and a wall with the first steps in one leap
  zone('pazar', () => { b.go(11, -10).smashable('crate', -4, 0, 4, 0.8, 1.4).gearLine(5, { from: -8, step: 1.7, z: -1.6 }).hunt('kopek', { dx: 2, len: 70 }).go(13, -9).smashable('pot', -5, 0, 3, 0.8, -1.9).gearLine(5, { from: -9, step: 1.7, z: 0.8 }).boost(5, 15).go(4, -6).edge({ h: 2.6, gap: 6.5, title: 'Pazar Duvarı', points: 600 }).hintAir('trick', 2.5).gearArc(5, { v: 13, angle: -6 }).ledge(1.5).go(1.2, -4).stairs(8, { h: 0.16, w: 0.42 }).go(3, -13).go(15, -14).go(10, -7); });
  // the long stairs: a wall on the left, a roof on the right, both start where the steps do
  zone('uzunmerdiven', () => { b.go(8, -6).hint('transfer', -4).stairs(18, { h: 0.16, w: 0.40 }).gearLine(5, { from: -7, step: 1.4, h: 1.0, z: 0.8 }).go(6, -4).stairs(18, { h: 0.16, w: 0.40 }).go(12, -9); wall(b, 25.2, { gears: 4 }); dam(b, 'side_roof_12', { back: 6, up: 1.3 }); b.smashable('pot', -4, 0, 2, 0.9, -1.9).edge({ h: 2.2, gap: 5, title: 'İstinat Duvarı', points: 400 }).ledge(1.8).go(3, -14).go(14, -16).go(11, -6); });
  // three ramps, one beat
  zone('uclu', () => { b.checkpoint().surface('asphalt').go(12, -10).kicker('kicker_wood_s', { top: K.low, title: 'Bir', points: 200 }).gearArc(4, { v: 11.5 }).go(6.4, -10).land().go(15, -12).kicker('kicker_wood_m', { top: K.mid, title: 'İki', points: 400 }).gearArc(5, { v: 12.5 }).go(8, -10).land().go(14, -12).kicker('kicker_wood_m', { top: K.mid, title: 'Üç', points: 600 }).gearArc(5, { v: 13 }).go(9, -12).land().hintAir('trick').go(16, -14).surface('cobble').go(12, -6).checkpoint(); });
  // the last roofs of the hill, a minibus in between
  zone('yokus', () => {
    b.go(12, -11).boost(5, 15).go(3, -2).ledge(3.4).block('garage_roof', { up: 3.4, top: [[0, 0], [9.4, 0]] }); b.gearLine(4, { from: -7.5, step: 1.7, h: 1.0 });
    { const y = b.roof.y1 - 1.0; b.edge({ y: b.roof.y1, h: 1.0, gap: 2.6, title: 'Damdan Dolmuşa', points: 700 }).go(2.6, -3); bus('minibus', y, '#c9543a'); } b.gearLine(2, { from: -3.4, step: 1.8, h: 1.0 });
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 0.9, gap: 6.5, title: 'Yokuş Aşağı', points: 500 }).go(4, -12).go(17, -17).go(13, -7); });
  // the tram stop at the shore: over the whole tram
  zone('tramvay', () => {
    b.checkpoint().go(14, -11).boost(5, 16).go(5, -7).kicker('kicker_wood_l', { top: K.big, title: 'Tramvay Üstü', points: 1300 }).gearArc(8, { v: 15 }).go(1.6, -2).ledge(2.6); b.objects.push({ model: 'tram_old', x: b.x + 5.4, y: b.y, z: 0, slope: 0, tint: '#b5342a' }); b.go(11.4, 0).go(2, -12).land().hintAir('trick', 2.5).go(18, -17).go(16, -6); });
  // along the water into the evening
  zone('sahil', () => { b.checkpoint().surface('slab').go(16, -4).gearLine(5, { from: -10 }).kicker('kicker_wood_s', { top: K.mid, title: 'Gün Batımı', points: 400 }).gearArc(4, { v: 11 }).go(7, -2).land().go(18, -4).smashable('crate', -7, 0, 4, 0.8).go(12, -2); });
  return b.finish(46).build({ biome: 'balat' });
}
