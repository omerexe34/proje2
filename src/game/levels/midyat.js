import { TrackBuilder } from '../track.js';
import { wall, roof as dam } from './sides.js';
import { kickerLine } from '../kicker.js';

// Midyat in the first light: silver smiths, courtyards and roofs without end. Five roofs in a row, two arched bridges one behind the other,
// sixty steps with a line on either side, and the leap towards Mesopotamia.
export default function midyat() {
  const b = new TrackBuilder({ seed: 73, surface: 'stone', rough: 0.5, kits: ['mardin', 'street_mardin'] }); b.roughness(0.005);
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); }, K = { low: kickerLine(0.62, 17), mid: kickerLine(1.05, 25), big: kickerLine(1.5, 31) };
  const flat = (n) => [[0, 0], [n, 0]], gears = (n, from, step = 1.8, h = 1.0) => b.gearLine(n, { from, step, h });
  // a roof whose riding line lies `down` metres below the last one, `gap` metres further on (the lane below follows)
  const next = (model, len, gap, down, o = {}) => { const y = b.roof.y1; b.edge({ y, h: down, gap, title: o.title, points: o.points }).go(gap, o.a ?? -5).block(model, { up: y - down - b.y, top: flat(len) }); };
  const off = (h, gap, title, points) => b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + h, gap, title, points }).go(4, -12);

  // the gate of the old town
  zone('kapi', () => { b.go(10, -5).gearLine(6, { from: -1, step: 1.7, z: 0.8 }).go(13, -8).kicker('stone_ramp', { top: K.mid, title: 'Hoş Geldin', points: 200 }).gearArc(5, { v: 11 }).smashable('jar', 1.4, 0, 3, 0.9).go(6.4).land().go(14, -10).go(7, -6).checkpoint(); });
  // street of the silver smiths: steps, jars, a slipper from the door
  zone('telkari', () => { b.go(7, -6).stairs(12, { h: 0.15, w: 0.46 }).gearLine(5, { from: -5, step: 1.4, h: 1.0, z: 0.8 }).go(10, -8).folk('teyze', { dx: 3 }).smashable('jar', -5, 0, 3, 0.9, -1.8).go(11, -9).gearLine(5, { from: -9, step: 1.7, z: -1.5 }).stairs(10, { h: 0.15, w: 0.46 }).go(12, -8); wall(b, 16.6); b.hunt('dayi', { dx: 2, len: 60 }).go(6, -6); });
  // five roofs, each a little lower and a little further
  zone('besdam', () => {
    b.checkpoint().go(11, -9).boost(4, 13).go(3, -2).ledge(3.8).block('terrace_8', { up: 3.8, top: flat(8) }); gears(3, -5.5);
    next('terrace_8', 8, 2.6, 0.9, { title: 'İki', points: 300 }); gears(3, -5.5);
    next('terrace_12', 12, 3.0, 1.1, { title: 'Üç', points: 400 }); gears(4, -9);
    next('terrace_8', 8, 3.3, 1.3, { title: 'Dört', points: 500 }); gears(3, -5.5);
    next('terrace_12', 12, 3.6, 1.5, { title: 'Beş Dam', points: 700 }); gears(4, -9);
    off(0.9, 6.5, 'Avluya İniş', 500); b.go(17, -16).go(12, -7).checkpoint(); });
  // courtyard: waves, the dog of the donkey driver, a ramp over the jars
  zone('avlu', () => { b.go(9, -9).hunt('kopek', { len: 80 }).rollers(3, { h: 0.5, len: 8, angle: -9 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(10, -10).kicker('stone_ramp', { top: K.mid, title: 'Eşek Yolu', points: 500 }).gearArc(5, { v: 12.5 }).smashable('jar', 1.8, 0, 4, 0.9).go(7.6, -10).land().go(15, -13).go(11, -7); });
  // two arches one behind the other, the lane runs through below
  zone('kemerler', () => {
    b.checkpoint().go(10, -8).boost(4, 14).go(4, -1).ledge(5.4).block('arch_bridge_10'); gears(5, -9);
    { const y = b.roof.y1; b.edge({ y, h: 1.6, gap: 4, title: 'Kemerden Kemere', points: 800 }).go(4, -10).go(0.4, -2); b.block('arch_bridge_10', { up: y - 1.6 - 5.4 - b.y }); } gears(5, -9);
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 0.8, gap: 8, title: 'Kemer Uçuşu', points: 800 }).gearArc(6, { v: 14, angle: -4 }).hintAir('flipB').go(5, -10).go(20, -19).go(13, -7).checkpoint(); });
  // vineyards below the walls: three ramps, one beat
  zone('bag', () => { b.go(12, -10).kicker('stone_ramp', { top: K.low, title: 'Bir', points: 200 }).gearArc(4, { v: 11.5 }).go(6.4, -10).land().go(14, -11).folk('teyze', { dx: -4 }).kicker('stone_ramp', { top: K.mid, title: 'İki', points: 400 }).gearArc(5, { v: 12.5 }).smashable('jar', 2.0, 0, 3, 0.9).go(8, -10).land().go(15, -12).kicker('stone_ramp', { top: K.mid, title: 'Bağ Bozumu', points: 600 }).gearArc(5, { v: 13 }).go(9, -12).land().hintAir('trick').go(16, -14).go(12, -7).checkpoint(); });
  // sixty steps: the wall on the left, the roof on the right, the ramp over the last flight
  zone('altmis', () => { b.go(7, -6).stairs(20, { h: 0.16, w: 0.42 }).gearLine(5, { from: -7, step: 1.5, h: 1.0, z: 0.8 }).go(6, -4).stairs(20, { h: 0.16, w: 0.42 }).go(11, -9); wall(b, 25.4); dam(b, 'side_roof_12', { back: 5, up: 1.3 }); b.boost(5, 14).go(4, -8).kicker('stone_ramp', { top: K.mid, title: 'Altmış Basamak', points: 800 }).gearArc(6, { v: 13 }).go(1.4, -3).stairs(20, { h: 0.17, w: 0.42 }).go(1.6, -16).land().hintAir('flipB').go(17, -16).go(12, -7); });
  // up onto the roof of the mansion and over its courtyard
  zone('konak', () => {
    b.checkpoint().go(12, -10).go(6, -6).kicker('kicker_wood_l', { top: K.big, title: 'Konağa Çıkış', points: 900 }).gearArc(5, { v: 11 }).go(3.4, -4).land({ dx: 1.5, y: b.y + 2.3 }).block('terrace_12', { up: 2.3, top: flat(12) }); gears(5, -10);
    next('terrace_12', 12, 4.4, 1.9, { title: 'Konak Avlusu', points: 900, a: -9 }); gears(4, -9);
    off(1.0, 7, 'Konaktan İniş', 600); b.go(18, -17).go(12, -7); });
  // the last wall, and nothing but the plain ahead
  zone('mezopotamya', () => { b.checkpoint().go(14, -11).boost(5, 16).go(5, -8).kicker('stone_ramp', { top: K.mid, title: 'Mezopotamya', points: 1300 }).gearArc(8, { v: 15 }).go(2.4, -3).ledge(3.0).go(5, -8).stairs(9, { h: 0.17, w: 0.42 }).go(3, -12).land().hintAir('trick', 2.5).go(19, -18).go(16, -6).gearLine(5, { from: -12, step: 1.8 }).go(14, -3).smashable('jar', -7, 0, 4, 0.9).go(8, -2); });
  return b.finish(46).build({ biome: 'mardin' });
}
