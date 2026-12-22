import { TrackBuilder } from '../track.js';
import { wall, roof as dam } from './sides.js';

// Harbour: from the road above the port down to the quay. Containers to climb and to leap between, funboxes, a lorry in the way,
// a steep bank, and at the end the flight over the dock basin.
export default function liman() {
  const b = new TrackBuilder({ seed: 21, surface: 'asphalt', rough: 0.4, kits: ['liman'] }); b.roughness(0.004); const C = 2.59;
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); }, thing = (model, x, up, o = {}) => b.objects.push({ model, x, y: b.groundAt(x) + up, z: 0, slope: 0, ...o });
  // a container whose roof lies at the world height `y`; more containers below it until the ground is reached
  const box = (model, y, tint) => { const len = model === 'container_40' ? 12.19 : 6.06, x = b.x + len / 2; for (let h = y - 2 * C; h > b.y - 1.6 * C; h -= C) b.objects.push({ model, x, y: h, z: 0, slope: 0, tint: ['#2f6f9e', '#b5452f', '#e0dccf', '#4c7d5a'][Math.abs(Math.round(h * 3 + x)) % 4] }); b.block(model, { up: y - C - b.y, tint }); };
  // from one roof to the next: `gap` metres further, `down` metres lower
  const next = (model, gap, down, tint, o = {}) => { const y = b.roof.y1 - down; b.edge({ y: b.roof.y1, h: down, gap, title: o.title, points: o.points }).go(gap, -3); box(model, y, tint); };

  zone('kapi', () => { b.go(10, -5).gearLine(6, { from: -1, step: 1.7, z: 0.8 }).go(14, -8).kicker('kicker_wood', { title: 'Vardiya Başı', points: 200 }).gearArc(5, { v: 11 }).go(6.4).land().go(16, -10).checkpoint(); });
  // the funbox: up, over, down; whoever is fast enough jumps to the far side
  zone('kutu', () => { b.go(8, -6).hunt('dayi', { dx: -4, len: 45 }).go(6, -3); const x = b.x; b.ride('funbox_8', { dx: 4.2, slope: Math.tan(-3 * Math.PI / 180) }).go(8.4, -3); b.gearLine(4, { from: -6.2, step: 1.5, h: 2.1 }).go(10, -9).smashable('barrel', -4, 0, 3, 0.9, 0.6).gearLine(5, { from: -8, step: 1.7, z: -1.8 }).go(8, -7); void x; });
  // onto the containers and from one to the next
  zone('konteyner', () => {
    b.checkpoint().go(12, -11).boost(5, 16).go(3, -3); const y0 = b.groundAt(b.x) + C; b.ride('container_ramp', { dx: 5.97, y: b.y, solid: false }); b.go(11.93, -2); b.roof = { y1: y0 };
    next('container_40', 1.8, 0.6, '#2f6f9e', { title: 'İlk Transfer', points: 400 }); b.gearLine(4, { from: -9, step: 2.0, h: 1.0 });
    next('container_40', 2.8, 1.2, '#c9542f', { title: 'Kırmızı Kutu', points: 500 }); b.gearLine(4, { from: -9, step: 2.0, h: 1.0 });
    next('container_40', 3.0, 1.4, '#e6e1d2', { title: 'Beyaz Kutu', points: 500 }); b.gearLine(4, { from: -9, step: 2.0, h: 1.0 });
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 0.8, gap: 6, title: 'Kutudan İniş', points: 400 }).go(4, -12).go(17, -17).go(12, -6).checkpoint(); });
  // a lorry stands across the road
  zone('kamyon', () => { b.go(12, -9).boost(4, 14).go(4, -5).kicker('kicker_steel', { title: 'Kamyon Üstü', points: 700 }).gearArc(6, { v: 13 }); const x = b.x; b.go(1.2, -3).go(10.8, -3); thing('flatbed_truck', x + 6.4, 0.0); b.go(1.2, -8).land().hintAir('flipB').go(16, -15).go(12, -6); });
  // steps down the embankment, then a wall
  zone('set', () => { b.checkpoint().go(8, -6).hint('transfer', -4).stairs(14, { h: 0.16, w: 0.42 }).gearLine(4, { from: -5, step: 1.4, h: 1.0 }).go(9, -6); wall(b, 14.9); b.smashable('barrel', -5, 0, 3, 0.9, -0.8).go(8, -7); dam(b, 'container_40', { back: 6, x0: -6.09, len: 12.18, base: C, up: 0.9, half: 1.2, title: 'Kutuya Transfer' }); b.edge({ h: 3.0, gap: 7, title: 'Rıhtım Duvarı', points: 600 }).gearArc(5, { v: 13, angle: -6 }).ledge(1.8).go(1.2, -4).go(16, -19).go(12, -7); });
  // the high stack: three boxes up, one long leap
  zone('kule', () => {
    b.checkpoint().surface('concrete').go(12, -9).boost(5, 16).go(3, -2).ledge(4.4); b.roof = { y1: b.y + 4.4 }; box('container_40', b.roof.y1, '#4c7d5a'); b.gearLine(4, { from: -9, step: 2.0, h: 1.0 });
    next('container_20', 2.8, 1.4, '#d9a53a', { title: 'Sarı Kutu', points: 600 }); b.gearLine(2, { from: -4, step: 1.8, h: 1.0 });
    next('container_40', 3.0, 1.7, '#2f6f9e', { title: 'Vinç Altı', points: 700 }); b.gearLine(4, { from: -9, step: 2.0, h: 1.0 });
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 1.0, gap: 7, title: 'Kuleden İniş', points: 600 }).go(4, -12).go(19, -18).go(12, -7).checkpoint(); });
  // workers' skate corner: waves and two ramps
  zone('park', () => { b.go(8, -8).hunt('kopek', { len: 70 }).rollers(3, { h: 0.45, len: 8, angle: -8 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(8, -8).kicker('kicker_wood', { title: 'Palet Hattı', points: 500 }).gearArc(5, { v: 12 }).go(7.5, -9).land().go(14, -12).go(9, -6); });
  // over the dock basin to the last quay
  zone('havuz', () => { b.checkpoint().go(14, -11).boost(5, 16).go(5, -7).kicker('kicker_steel', { title: 'Havuz Uçuşu', points: 1200 }).gearArc(8, { v: 15 }).go(1.6, -2).surface('water').ledge(11.6).mark('sea').go(9.4, 0).surface('concrete').ledge(-9.6).go(2, -14).land().hintAir('trick', 2.5).go(18, -16).go(16, -5).gearLine(5, { from: -12, step: 1.8 }).go(14, -2).smashable('barrel', -7, 0, 4, 0.9).go(10, -1); });
  return b.finish(46).build({ biome: 'liman' });
}
