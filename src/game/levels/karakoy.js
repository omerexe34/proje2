import { TrackBuilder } from '../track.js';
import { wall, roof as dam } from './sides.js';

// Karaköy in the blue hour: from the bank street down to the ferries. Stairs in three leaps, passages with neon, roofs of tin and tiles,
// a tram that waits, and the flight over the quay.
export default function karakoy() {
  const b = new TrackBuilder({ seed: 61, surface: 'cobble', rough: 0.5, kits: ['galata', 'street_istanbul'] }); b.roughness(0.005);
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); };
  // a roof whose riding line starts at the world height y; the lane runs on below it
  const roof = (model, y) => { const T = b.kit(model).top; b.block(model, { up: y - T[0][1] - b.y }); };
  const first = (model, deep) => { b.ledge(deep); roof(model, b.y + deep); };
  const next = (model, gap, down, o = {}) => { const y = b.roof.y1 - down; b.edge({ y: b.roof.y1, h: down, gap, title: o.title, points: o.points }).go(gap, o.a ?? -6); roof(model, y); };
  const planks = (model) => { const y = b.roof.y1; b.ride('plank_bridge', { dx: 2.0, y }).go(4, -4); roof(model, y); };
  const ramp = (title, points) => { const y = b.roof.y1; b.ride('roof_kicker', { dx: -1.72, y }); const L = b.last; b._jump = { type: 'jump', kind: 'gap', x0: L.x0, y0: L.y0, lipX: L.x1, lipY: L.y1, angle: L.angle, title, points }; b.marks.push({ type: 'lip', x: L.x1, y: L.y1, angle: L.angle }); return y; };
  const hop = (model, gap, down, title, points) => { const y = ramp(title, points); b.gearArc(6, { v: 11 }); b.go(gap, -7); const x = b.x; roof(model, y - down); b.land({ dx: x + 1.5 - b.x, y: y - down }); };
  const gears = (n, from, step = 1.8, h = 1.0) => b.gearLine(n, { from, step, h });
  const down = (h, gap, title, points) => b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + h, gap, title, points }).go(4, -12).go(19, -18).go(12, -6).checkpoint();
  // the roof of a parked bus or tram, level with whatever leads onto it
  const bus = (model, y, tint) => { const T = b.kit(model).top, a = T[0][0], e = T[T.length - 1][0], h = Math.max(...T.map((p) => p[1])); b.ride(model, { dx: -a, y: y - h, half: 0.95, tint, top: { force: T.map(([x, v]) => [x, Math.max(v, h - 0.03)]) }, surf: 'metal' }); b.go(e - a); b.roof = { y1: y }; };

  // bank street: the shutters are down
  zone('bankalar', () => { b.go(10, -5).gearLine(6, { from: -1, step: 1.7, z: 0.8 }).go(13, -8).kicker('kicker_wood_m', { title: 'Kepenkler', points: 200 }).gearArc(5, { v: 11 }).smashable('crate', 1.8, 0, 3, 0.8).go(6.8).land().go(14, -10).go(7, -6).checkpoint(); });
  // the winding stairs: three flights, a ramp over each
  zone('merdivenler', () => {
    b.go(8, -7).stairs(12, { h: 0.16, w: 0.42 }).gearLine(5, { from: -5, step: 1.4, h: 1.0 }).go(10, -8).boost(4, 13).go(4, -7).kicker('kicker_wood_m', { title: 'Sarmal Merdiven', points: 500 }).gearArc(5, { v: 12 }).go(1.2, -3).stairs(13, { h: 0.17, w: 0.42 }).go(1.8, -14).land().go(13, -13).go(10, -6);
    b.kicker('kicker_wood_l', { title: 'Alt Kat', points: 700 }).gearArc(6, { v: 13 }).go(1.4, -3).stairs(17, { h: 0.17, w: 0.42 }).go(1.6, -14).land().hintAir('flipB').go(17, -16).go(13, -6).checkpoint(); });
  // the passage: neon on both sides, a teyze, the dayı on his stool
  zone('pasaj', () => { b.folk('teyze', { dx: 6 }).go(11, -9).smashable('crate', -4, 0, 3, 0.8, -1.7).gearLine(5, { from: -8, step: 1.7, z: 0.8 }).hunt('dayi', { dx: 3, len: 80 }).go(12, -10).hint('transfer', -4).stairs(16, { h: 0.16, w: 0.42 }).gearLine(5, { from: -6, step: 1.4, h: 1.0, z: 0.8 }).go(9, -7); wall(b, 15.6); b.rollers(3, { h: 0.5, len: 8, angle: -9 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(10, -8); });
  // over the roofs of the electricians: tin, tiles, planks
  zone('catilar', () => {
    b.checkpoint().go(12, -11).boost(5, 17).go(3, -2); first('roof_tin_6', 4.6); gears(2, -4);
    next('roof_terrace_7', 2.6, 0.9, { title: 'Teneke Dam', points: 500 }); gears(3, -5);
    planks('roof_terrace_11'); gears(4, -9);
    next('roof_gable_8', 3.0, 1.2, { title: 'Kiremit', points: 600 }); b.gearArc(4, { v: 10 });
    next('roof_step_9', 3.0, 1.0, { title: 'Bacaların Üstü', points: 700 }); b.gearArc(4, { v: 10 });
    next('roof_neon_10', 3.2, 2.0, { title: 'Işık Denizi', points: 700 }); gears(4, -8);
    down(1.0, 7, 'Sokağa Dalış', 600); });
  // the street of the instrument makers: three ramps, one beat
  zone('yuksek', () => { b.go(12, -10).kicker('kicker_wood_s', { title: 'Do', points: 200 }).gearArc(4, { v: 11.5 }).go(6.4, -10).land().go(14, -11).kicker('kicker_wood_m', { title: 'Re', points: 400 }).gearArc(5, { v: 12.5 }).smashable('crate', 2, 0, 3, 0.8).go(8, -10).land().go(15, -12).kicker('kicker_wood_m', { title: 'Mi', points: 600 }).gearArc(5, { v: 13 }).go(9, -12).land().hintAir('trick').go(16, -14).go(12, -7).checkpoint(); });
  // tram street: over the roof of the tram and the minibus behind it
  zone('tramvay', () => {
    b.go(11, -9).boost(4, 14).go(4, -2).ledge(3.65); bus('tram_old', b.y + 3.65, '#b5342a'); gears(3, -5.4);
    { const y = b.roof.y1 - 1.1; b.edge({ y: b.roof.y1, h: 1.1, gap: 2.8, title: 'Tramvaydan Dolmuşa', points: 800 }).go(2.8, -4); bus('minibus', y, '#e8b23a'); } gears(2, -3.4);
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 0.9, gap: 6, title: 'Son Durak', points: 500 }).go(4, -12).go(17, -17).go(12, -7).checkpoint(); });
  // under the bridge: the wall of the fish market, a dog, wet stone
  zone('balikpazari', () => { b.go(10, -9).hunt('kopek', { dx: 2, len: 75 }).smashable('crate', -4, 0, 4, 0.8, 1.4).gearLine(5, { from: -8, step: 1.7, z: -1.6 }).go(13, -10).boost(5, 15).go(4, -6).edge({ h: 2.6, gap: 6.5, title: 'Balık Pazarı', points: 600 }).hintAir('trick', 2.5).gearArc(5, { v: 13, angle: -6 }).ledge(1.6).go(1.2, -4).stairs(8, { h: 0.16, w: 0.42 }).go(3, -13).go(15, -14).go(11, -7).checkpoint(); });
  // down to the ferries: the ramp on the last roof and the quay far below
  zone('iskele', () => {
    b.go(12, -10).boost(5, 17).go(3, -2); first('roof_terrace_11', 4.6); gears(4, -9);
    next('roof_dome_bath', 3.2, 1.6, { title: 'Hamam Kubbesi', points: 700 }); b.gearArc(4, { v: 12, angle: 20 });
    planks('roof_terrace_7'); gears(3, -5);
    ramp('Vapura Uçuş', 1500); b.gearArc(8, { v: 11 });
    b.go(2, -6).go(9, -14).land().hintAir('trick', 2.5).go(20, -21).go(16, -8).gearLine(5, { from: -12, step: 1.8 }).go(16, -4).smashable('crate', -8, 0, 4, 0.9).go(10, -2); });
  return b.finish(46).build({ biome: 'galata' });
}
