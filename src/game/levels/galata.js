import { TrackBuilder } from '../track.js';
import { wall, roof as dam } from './sides.js';

// Galata at night: a short lane under the tower, then over the roofs. Tiles, tin, planks and neon, twice down to the street and up again,
// and at the end the flight from the last roof to the waterfront.
export default function galata() {
  const b = new TrackBuilder({ seed: 34, surface: 'cobble', rough: 0.5, kits: ['galata', 'street_istanbul'] }); b.roughness(0.005);
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); };
  // a roof whose riding line starts at the world height y; the lane runs on below it
  const roof = (model, y) => { const T = b.kit(model).top; b.block(model, { up: y - T[0][1] - b.y }); };
  // the lane drops away and the first roof goes on level with it
  const first = (model, deep) => { b.ledge(deep); roof(model, b.y + deep); };
  // roll or hop over a lane: `gap` metres further, `down` metres lower. The lane below falls by `a` degrees
  const next = (model, gap, down, o = {}) => { const y = b.roof.y1 - down; b.edge({ y: b.roof.y1, h: down, gap, title: o.title, points: o.points }).go(gap, o.a ?? -6); roof(model, y); };
  // planks laid from roof to roof
  const planks = (model) => { const y = b.roof.y1; b.ride('plank_bridge', { dx: 2.0, y }).go(4, -4); roof(model, y); };
  // a wooden ramp at the end of the roof
  const hop = (model, gap, down, title, points) => { const y = b.roof.y1; b.ride('roof_kicker', { dx: -1.72, y }); const L = b.last; b._jump = { type: 'jump', kind: 'gap', x0: L.x0, y0: L.y0, lipX: L.x1, lipY: L.y1, angle: L.angle, title, points }; b.marks.push({ type: 'lip', x: L.x1, y: L.y1, angle: L.angle }); b.gearArc(6, { v: 11 }); b.go(gap, -7); const x = b.x; roof(model, y - down); b.land({ dx: x + 1.5 - b.x, y: y - down }); };
  const gears = (n, from, step = 1.8, h = 1.0) => b.gearLine(n, { from, step, h });
  const down = (h, gap, title, points) => b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + h, gap, title, points }).go(4, -12).go(19, -18).go(12, -6).checkpoint();

  zone('kule', () => { b.go(10, -5).gearLine(6, { from: -1, step: 1.7, z: 0.8 }).go(14, -8).kicker('kicker_wood_m', { title: 'Kule Dibi', points: 200 }).gearArc(5, { v: 11 }).go(6.6).land().go(14, -10).checkpoint(); });
  zone('kiremit', () => {
    b.go(10, -10).boost(5, 15).go(3, -2); first('roof_terrace_11', 4.6); gears(5, -9);
    planks('roof_terrace_7'); gears(3, -5);
    next('roof_gable_8', 2.4, 0.9, { title: 'Kiremit Sırtı', points: 500 }); b.gearArc(4, { v: 9 });
    next('roof_dome_bath', 2.8, 1.6, { title: 'Hamamın Üstü', points: 600 }); b.gearArc(4, { v: 13, angle: 33, t0: 0.45, t1: 1.15 });
    planks('roof_tin_6'); gears(2, -4);
    down(1.0, 6, 'Sokağa Dalış', 500); });
  zone('sokak', () => { b.folk('teyze', { dx: 6 }).go(8, -7).hint('transfer', -4).stairs(16, { h: 0.16, w: 0.42 }).gearLine(5, { from: -6, step: 1.4, h: 1.0 }).go(9, -7); wall(b, 15.6); b.smashable('crate', -5, 0, 3, 0.9, -0.8).go(10, -9).boost(4, 14).go(4, -7).kicker('kicker_wood_l', { title: 'Yüksek Kaldırım', points: 800 }).gearArc(6, { v: 13 }).go(1.4, -3).stairs(15, { h: 0.17, w: 0.42 }).go(1.6, -14).land().hintAir('flipB').go(16, -15).go(12, -6); dam(b, 'side_roof_12', { back: 13 }); });
  zone('neon', () => {
    b.checkpoint().go(12, -10).boost(5, 16).go(3, -2); first('roof_neon_10', 4.8); gears(4, -8);
    next('roof_step_9', 2.8, 1.8, { title: 'Neon Atlayışı', points: 700 }); b.gearArc(4, { v: 11 });
    next('roof_terrace_11', 3.4, 2.6, { title: 'Damdan Dama', points: 700 }); gears(4, -9);
    hop('roof_dome_bath', 6.4, 1.6, 'Kubbe Üstünden', 900); gears(3, -6);
    planks('roof_terrace_7'); gears(3, -5);
    down(1.0, 7, 'Pasaja İniş', 600); });
  zone('dalga', () => { b.go(8, -8).hunt('dayi', { len: 55 }).rollers(3, { h: 0.45, len: 8, angle: -8 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(10, -9).smashable('crate', -4, 0, 3, 0.9, 0.8).go(8, -7); });
  // the last roofs, faster, and the flight to the water
  zone('sahil', () => {
    b.checkpoint().go(12, -10).boost(5, 17).go(3, -2); first('roof_terrace_7', 4.6); gears(3, -5);
    next('roof_gable_8', 3.0, 1.2, { title: 'Son Kiremit', points: 700 }); b.gearArc(4, { v: 11 });
    next('roof_neon_10', 3.6, 2.4, { title: 'Işıkların Üstü', points: 800 }); b.gearArc(4, { v: 14, angle: 30, t0: 0.45, t1: 1.15 });
    planks('roof_terrace_11'); gears(3, -9);
    const y = b.roof.y1; b.ride('roof_kicker', { dx: -1.72, y }); const L = b.last; b._jump = { type: 'jump', kind: 'gap', x0: L.x0, y0: L.y0, lipX: L.x1, lipY: L.y1, angle: L.angle, title: 'Haliç Uçuşu', points: 1500 }; b.marks.push({ type: 'lip', x: L.x1, y: L.y1, angle: L.angle }); b.gearArc(8, { v: 11 });
    b.go(2, -6).go(9, -14).land().hintAir('trick', 2.5).go(20, -21).go(16, -8).gearLine(5, { from: -12, step: 1.8 }).go(16, -4).smashable('crate', -8, 0, 4, 0.9).go(10, -2); });
  return b.finish(46).build({ biome: 'galata' });
}
