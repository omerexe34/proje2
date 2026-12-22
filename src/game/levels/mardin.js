import { TrackBuilder } from '../track.js';
import { wall, roof as dam } from './sides.js';
import { kickerLine } from '../kicker.js';

// Mardin: golden evening above the plain. Stone lanes, flat roofs ridden one after the other, an arched bridge high over the street,
// long stairs and at the end the leap towards the plain.
export default function mardin() {
  const b = new TrackBuilder({ seed: 11, surface: 'stone', rough: 0.5, kits: ['mardin'] }); b.roughness(0.005);
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); }, K = { mid: kickerLine(1.05, 25) };
  // a roof whose riding line lies `down` metres below the last one, `gap` metres further on (the lane below follows)
  const roof = (model, len, gap, down, o = {}) => { const y = b.roof.y1; b.edge({ y, h: down, gap, title: o.title, points: o.points }).go(gap, -5).block(model, { up: y - down - b.y, top: [[0, 0], [len, 0]] }); };

  // the terrace of the old school: view over the plain, first gears, one stone ramp
  zone('teras', () => { b.go(10, -5).gearLine(6, { from: -1, step: 1.7, z: 0.8 }).go(14, -8).kicker('stone_ramp', { top: K.mid, title: 'Günaydın', points: 200 }).gearArc(5, { v: 11 }).smashable('jar', 1.4, 0, 3, 0.9).go(6.2).land().go(14, -10).checkpoint(); });
  // the bazaar: gentle steps between copper and carpets
  zone('carsi', () => { b.go(6, -5).stairs(9, { h: 0.15, w: 0.50 }).gearLine(5, { from: -4, step: 1.4, h: 1.0, z: -1.4 }).go(9, -7).stairs(12, { h: 0.15, w: 0.46 }).hint('transfer', -9).go(12, -9).smashable('jar', -6, 0, 2, 1.0, -1.8).gearLine(6, { from: -9, step: 1.5, z: 0.9 }).folk('teyze', { dx: 4 }).go(10, -6); wall(b, 27.4); });
  // from roof to roof: the lane falls away, the roofs go on
  zone('damlar', () => {
    b.checkpoint().go(10, -8).boost(4, 12).go(3, -2).ledge(3.6).block('terrace_12', { up: 3.6, top: [[0, 0], [12, 0]] }); b.gearLine(5, { from: -10, step: 1.8, h: 1.0 });
    roof('terrace_8', 8, 2.9, 1.2, { title: 'Damdan Dama', points: 500 }); b.gearLine(3, { from: -5.5, step: 1.7, h: 1.0 });
    roof('terrace_12', 12, 3.6, 1.4, { title: 'İkinci Dam', points: 500 }); b.gearLine(4, { from: -9, step: 1.8, h: 1.0 });
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 0.9, gap: 6, title: 'Sokağa İniş', points: 400 }).go(4, -12).go(18, -16).go(12, -6).checkpoint(); });
  // forty steps, then the ramp over the lower flight
  zone('merdiven', () => { b.go(8, -7).stairs(20, { h: 0.16, w: 0.42 }).gearLine(5, { from: -7, step: 1.5, h: 1.0 }).go(6, -4).stairs(20, { h: 0.16, w: 0.42 }).go(12, -9); wall(b, 20.3); dam(b, 'side_roof_12', { back: 17.5, up: 1.3 }); b.boost(5, 14).go(4, -8).kicker('stone_ramp', { top: K.mid, title: 'Taş Merdiven', points: 700 }).gearArc(6, { v: 12 }).go(1.4, -3).stairs(15, { h: 0.17, w: 0.42 }).go(1.6, -14).land().hintAir('flipB').go(16, -15).go(12, -6); dam(b, 'side_roof_12', { back: 13.5 }); });
  // over the arch: the lane dives under the bridge, the rider stays on top
  zone('kemer', () => {
    b.checkpoint().go(10, -8).gearLine(5, { from: -8, step: 1.6, z: -1.2 }).go(4, -5).go(4, -1).ledge(5.4).block('arch_bridge_10'); b.gearLine(5, { from: -9, step: 1.8, h: 1.0 });
    b.edge({ y: b.roof.y1, h: 5.2, gap: 8, title: 'Kemer Uçuşu', points: 800 }).gearArc(6, { v: 14, angle: -4 }).go(5, -10).go(20, -19).go(12, -7).checkpoint(); });
  // garden lane: waves, jars, a short breather
  zone('bahce', () => { b.go(8, -9).hunt('kopek', { len: 75 }).rollers(3, { h: 0.45, len: 8, angle: -9 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(8, -8).smashable('jar', -4, 0, 3, 0.9, 0.8).go(8, -10).kicker('stone_ramp', { top: K.mid, title: 'Nar Bahçesi', points: 500 }).gearArc(5, { v: 12 }).go(7.5, -10).land().go(14, -13).go(10, -6); });
  // three more roofs in the last light, faster and higher
  zone('aksam', () => {
    b.checkpoint().go(12, -10).boost(5, 16).go(3, -2).ledge(3.8).block('terrace_8', { up: 3.8, top: [[0, 0], [8, 0]] }); b.gearLine(3, { from: -5.5, step: 1.7, h: 1.0 });
    roof('terrace_12', 12, 4.0, 1.8, { title: 'Akşam Damı', points: 700 }); b.gearLine(4, { from: -9, step: 1.8, h: 1.0 });
    roof('terrace_8', 8, 4.0, 1.8, { title: 'Son Dam', points: 700 }); b.gearLine(3, { from: -5.5, step: 1.7, h: 1.0 });
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 1.0, gap: 7, title: 'Damdan İniş', points: 600 }).go(4, -12).go(20, -18).go(12, -7); });
  // the leap: stairs below, the whole plain ahead
  zone('ova', () => { b.checkpoint().go(14, -11).boost(5, 16).go(5, -8).kicker('stone_ramp', { top: K.mid, title: 'Ovaya Uçuş', points: 1200 }).gearArc(8, { v: 15 }).go(2.6, -3).ledge(2.2).go(4.5, -6).stairs(8, { h: 0.17, w: 0.42 }).go(3, -10).land().hintAir('trick', 2.5).go(18, -17).go(16, -6).gearLine(5, { from: -12, step: 1.8 }).go(14, -3).smashable('jar', -7, 0, 4, 0.9).go(8, -2); });
  return b.finish(46).build({ biome: 'mardin' });
}
