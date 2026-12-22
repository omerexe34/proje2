import { TrackBuilder } from '../track.js';
import { kickerLine } from '../kicker.js';

// Balat: down through the old quarter to the Golden Horn. The first map: teaches jumping, stairs, flips and tricks one after the other.
export default function balat() {
  const b = new TrackBuilder({ seed: 5, surface: 'cobble', rough: 0.6 }); b.roughness(0.006); const part = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); };
  part('meydan', () => { b.go(18, -5).gearLine(5, { from: -10 }).hint('jump', 2).go(14, -7); });
  part('merdiven1', () => { b.go(4, -4).stairs(12, { h: 0.15, w: 0.42 }).go(10, -6).stairs(18, { h: 0.16, w: 0.40 }).go(16, -5).checkpoint(); });
  part('sokak1', () => { b.go(12, -8).ledge(1.4).go(9, -20).go(18, -7).stairs(10).go(12, -6); });
  part('sokak2', () => { b.go(20, -9).surface('asphalt').go(30, -6).surface('cobble').go(20, -10).stairs(30, { h: 0.16, w: 0.40 }).go(30, -4); });
  void kickerLine; return b.finish(50).build({ biome: 'balat' });
}
