import { TrackBuilder, DX } from '../track.js';
import { DEG } from '../../core/math.js';
// İstanbul: urban downhill by night. From a roof terrace in Galata over the roofs, down stairs and bazaar lanes, over the tram,
// past the tower and off the quay on to the ferry pier. The ground is the street; roofs, ramps and the pier are decks.
// Extra data for the scenery (src/render/biomes/istanbul.js): `zones` name the parts of the city, features carry `over` = what is
// jumped, `track.streets` lists the crossing streets { x0, x1, y, kind }, `track.stairs` the flights { x0, y0, n, w, h }.
export default function istanbul() {
  const b = new TrackBuilder({ seed: 53, surface: 'cobble', rough: 0.8 }), streets = [], stairs = [], walls = []; b._gq = [];
  const R = { x: 0, y: 0, a: 0 };                                                     // where the last deck ended
  const zone = (name, x0, x1) => b.zones.push({ name, x0, x1 });
  // A deck at an absolute position. a: its first angle
  const deck = (style, surf, z, x, y, a, fn, extra) => { b.deck({ style, surf, z, x: x - b.x, y: y - b.y }, (d) => { d.a = a; fn(d); }); const d = b.lastDeck, n = d.ys.length - 1; Object.assign(d, extra); R.x = d.x0 + n * DX; R.y = d.ys[n]; R.a = d.lipAngle; return d; };
  const line = (x, y, amp = 0) => { const x0 = b.x, y0 = b.y, n = Math.max(1, Math.ceil((x - x0) / 0.1)); for (let i = 1; i <= n; i++) b._push(x0 + (x - x0) * i / n, y0 + (y - y0) * i / n, amp); b.a = Math.atan2(y - y0, x - x0) / DEG; };
  const gears = (x, n, step = 1.8, h = 1.1) => b._gq.push({ x, n, step, h });
  const lip = () => { b.marks.push({ type: 'lip', x: R.x, y: R.y, angle: R.a }); return { x: R.x, y: R.y, a: R.a }; };
  const feature = (L, o) => b.features.push({ type: 'jump', kind: 'gap', angle: L.a, lipX: L.x, lipY: L.y, x0: L.x - 5, y0: L.y, ...o });

  // ---- 1. roofs --------------------------------------------------------------------------------------------------------
  const TOP = 10.2;
  deck('teras', 'wood', 2.3, -16, TOP, 0, (d) => d.go(25.5)); gears(9, 4, 2.4);
  deck('rampa', 'wood', 1.5, R.x - 0.2, R.y, 0, (d) => d.turn(-17, 3).go(4.5).turn(-9, 3));
  deck('teneke', 'metal', 2.2, R.x - 0.2, R.y, -9, (d) => d.go(17).turn(20, 3.6).go(0.4)); let L = lip(), g = 7;
  const street = (L, gap, drop, o = {}) => { feature(L, { gap, drop, x1: L.x + gap + (o.down || 10), y1: L.y - drop - 4, over: o.over || 'sokak', title: o.title, points: o.points }); streets.push({ x0: L.x + 0.5, x1: L.x + gap - (o.eave ?? 2.2), kind: o.over || 'sokak', roof: true, top: L.y }); return [L.x + gap - (o.eave ?? 2.2), L.y - drop]; };
  // gable roof: a short rise from the eave to the ridge (which is the landing knuckle), then down the tiles
  const cati = (gap, drop, land, down, rest, o = {}) => { const [x, y] = street(L, gap, drop, o); walls.push({ x, y0: y - 9, y1: y - 0.5 }); return deck(o.style || 'cati', o.surf || 'tile', 2.2, x, y - 0.62, 17, (d) => { d.go(1.7).turn(land, 1.0).go(down); d.turn(rest, Math.max(3, (rest - land) * 0.17)); o.fn?.(d); }); };
  cati(g, 0.7, -23, 7, -8, { fn: (d) => d.go(9).turn(27, 4.8).go(0.4) }); b.gearArc(3, { v: 11.5 }); L = lip();
  cati(10.5, 1.6, -25, 9, -9, { fn: (d) => d.go(24) }); b.gearArc(4, { v: 13.5 }); b.checkpoints.push({ x: R.x - 13 }); gears(R.x - 22, 4);
  deck('kopru', 'wood', 1.2, R.x - 0.2, R.y, -9, (d) => d.go(9, -7)); streets.push({ x0: R.x - 8.2, x1: R.x - 0.6, kind: 'sokak', roof: true, top: R.y });
  deck('cati', 'tile', 2.2, R.x - 0.2, R.y, -7, (d) => d.go(4).turn(7, 3).go(1.2).turn(-19, 3).go(3).turn(-9, 3).go(8).turn(30, 5.2).go(0.4)); L = lip();
  cati(14.5, 2.6, -27, 12, -9, { over: 'cadde', title: 'Sokak Atlayışı', points: 500, fn: (d) => d.go(13) }); b.gearArc(5, { v: 15.5 }); gears(R.x - 9, 4);
  deck('teras', 'wood', 2.3, R.x - 0.2, R.y - 1.1, -6, (d) => d.go(11, -5).turn(27, 4.6).go(0.4)); L = lip();
  cati(12, 2.4, -26, 10, -9, { fn: (d) => d.go(12) }); b.gearArc(4, { v: 14.2 });
  // off the last eave down to the street
  deck('teneke', 'metal', 2.2, R.x - 0.2, R.y - 0.9, -9, (d) => d.go(13).turn(-3, 2).go(1.2)); L = lip(); const lastRoof = L.x;
  // the street under all this: level where it crosses a gap, sloping where the houses hide it
  const S0 = streets.map((s) => ({ a: s.x0 - 0.8, b: s.x1 + 0.8, y: s.top - 9.4 })); for (const s of S0) { line(s.a, s.y); line(s.b, s.y); } streets.forEach((s, i) => { s.y = S0[i].y; });
  const kx = L.x + 6.2, ky = L.y - 4.0; line(lastRoof - 9, ky + 0.15); line(kx, ky, 0.01);
  feature(L, { kind: 'drop', h: 4, gap: 6.2, drop: 4, angle: -3, x1: kx + 14, y1: ky - 7, over: 'inis' }); b.marks.push({ type: 'knuckle', x: b.x, y: b.y }); b.a = -28; b.go(11, -28).turn(-10, 4.5); zone('cati', -30, lastRoof); const zB = b.x;

  // ---- 2. painted houses ---------------------------------------------------------------------------------------------------
  // wooden kicker on the street; the ground runs on below it. Returns the lip.
  const kick = (angle, up, { style = 'rampa', surf = 'wood', z = 1.35 } = {}) => { deck(style, surf, z, b.x, b.y + 0.02, b.a, (d) => d.turn(angle, up).go(0.4)); return lip(); };
  // jump from a kicker: the ground stays level below the flight; land = slope of the landing
  const over = (L, what, { gap, drop, land = -26, down = 12, out = -10, pit = 0, title, points }) => {
    const kx = L.x + gap, ky = L.y - drop, ga = b.a; if (pit) { line(L.x + 0.1, b.y + (L.x + 0.1 - b.x) * Math.tan(ga * DEG)); const y = b.y - pit; line(b.x + 0.2, y); line(kx - 0.3, y); line(kx, ky); streets.push({ x0: L.x + 0.3, x1: kx - 0.3, y, kind: what, top: L.y }); } else { line(L.x + 0.4, b.y + (L.x + 0.4 - b.x) * Math.tan(ga * DEG)); line(kx, ky); }
    b.marks.push({ type: 'knuckle', x: b.x, y: b.y }); b.a = land; b.go(down, land).turn(out, Math.max(3.5, (out - land) * 0.17)); feature(L, { gap, drop, x1: b.x, y1: b.y, over: what, title, points }); return b;
  };
  b.go(20, -10); gears(zB + 5, 5); b.checkpoint(); b.natural(26, -12, { amp: 0.25, wave: 14 }).go(5, -9);
  L = kick(28, 5); over(L, 'taksi', { gap: 11, drop: 1.4, down: 11 }); b.gearArc(5, { v: 14 }); b.go(16, -10); b.natural(22, -13, { amp: 0.3, wave: 12 }); gears(b.x - 16, 4); b.go(8, -8); zone('balat', lastRoof, b.x);

  // ---- 3. tiled stairs ------------------------------------------------------------------------------------------------------
  const zC = b.x, flight = (n, h = 0.17, w = 0.6) => { const gx = Math.ceil((b.x + 0.01) / DX) * DX; line(gx, b.y); stairs.push({ x0: b.x, y0: b.y, n, w, h }); b.steps(n, { h, w }); };
  flight(34); b.checkpoint(); b.turn(-6, 2).go(6, -6); L = kick(27, 4.6); { const kx = L.x + 13, ky = L.y - 4.2; line(L.x + 0.2, b.y - 0.1); const n = 18; stairs.push({ x0: b.x, y0: b.y, n, w: 0.6, h: 0.17, under: true }); b.steps(n, { h: 0.17, w: 0.6 }); line(kx, ky); b.marks.push({ type: 'knuckle', x: b.x, y: b.y }); b.a = -27; b.go(12, -27).turn(-9, 4); feature(L, { gap: 13, drop: 4.2, x1: b.x, y1: b.y, over: 'merdiven', title: 'Merdiven Uçuşu', points: 600 }); } b.gearArc(5, { v: 14.5 });
  b.go(9, -9); flight(22); b.turn(-8, 2).go(6, -8); zone('merdiven', zC, b.x);

  // ---- 4. bazaar --------------------------------------------------------------------------------------------------------------
  const zD = b.x; b.go(8, -9).checkpoint(); b.smashable('portakal', 4, 0, 4, 1.1); b.go(20, -10); b.smashable('kasa', 2, 0, 3, 1.1); gears(b.x + 8, 5); b.go(20, -11);
  L = kick(29, 5.2); over(L, 'tezgah', { gap: 12, drop: 1.8, down: 12 }); b.gearArc(5, { v: 14.5 }); b.go(12, -10); b.smashable('baharat', 2, 0, 4, 1.1); b.go(16, -11); b.go(8, -8); zone('carsi', zD, b.x);

  // ---- 5. tram -----------------------------------------------------------------------------------------------------------------
  const zE = b.x; b.checkpoint(); b.go(12, -9); gears(b.x - 8, 3); L = kick(30, 5.6); over(L, 'tramvay', { gap: 15.5, drop: 2.6, down: 15, pit: 2.5, out: -9, title: 'Tramvay Aşması', points: 800 }); b.gearArc(6, { v: 16.2 }); b.go(12, -9); zone('tramvay', zE, b.x);

  // ---- 6. tower square ---------------------------------------------------------------------------------------------------------
  const zF = b.x; b.rollers(3, { h: 0.55, len: 8, angle: -7 }); gears(zF + 4, 5, 4); b.checkpoint(); b.go(10, -9); L = kick(31, 5.4); over(L, 'meydan', { gap: 13.5, drop: 2.0, down: 13, title: 'Kule Selamı', points: 700 }); b.gearArc(5, { v: 15 }); b.go(24, -8); zone('kule', zF, b.x);

  // ---- 7. tea garden terraces -----------------------------------------------------------------------------------------------------
  const zG = b.x; b.surface('cobble'); b.go(8, -10); for (const [gap, ang] of [[10.5, 28], [11.5, 29], [12.5, 30]]) { L = kick(ang, 5); over(L, 'cay', { gap, drop: 1.7, down: 11.5, out: -9 }); b.gearArc(4, { v: 14.3 }); b.go(12, -10); } b.checkpoint(); zone('cay', zG, b.x);

  // ---- 8. quay and the last flight --------------------------------------------------------------------------------------------------
  const zH = b.x; b.go(10, -11); b.smashable('balik', 3, 0, 4, 1.1); b.go(14, -12).go(14, -13); gears(b.x - 14, 5); b.go(8, -9); L = kick(33, 6); over(L, 'pazar', { gap: 19, drop: 4.6, down: 17, land: -27, out: -4, pit: 3.2, title: 'Boğaz Uçuşu', points: 1500 }); b.gearArc(8, { v: 18.2 }); const pier = L.x + 19; b.go(24, -3); b.surface('wood'); zone('rihtim', zH, L.x + 6); zone('iskele', L.x + 6, b.x + 90);
  b.finish(70);
  const t = b.build({ id: 'istanbul' }); Object.assign(t, { streets, stairs, walls, pier, roofEnd: lastRoof }); return city(t);
}

// The city adds two things to the ordinary track: house walls to run into when a roof is missed, and a fall that ends the attempt before the rider sinks through a house
function city(t) {
  const hit = t.collideCircle, kill = t.killY, roofs = t.decks.filter((d) => d.x0 < t.roofEnd);
  t.collideCircle = function (cx, cy, r, vy, out) { const n = hit.call(this, cx, cy, r, vy, out); if (cx < t.roofEnd) for (const w of t.walls) if (cx > w.x - r && cx < w.x + 0.5 && cy < w.y1 && cy > w.y0) { const o = out[Math.min(n, 1)]; o.nx = -1; o.ny = 0; o.pen = Math.min(0.3, cx + r - w.x); o.surf = 0; o.deck = false; return Math.min(n + 1, 2); } return n; };
  t.killY = function (x) { if (x > t.roofEnd + 1) return kill.call(this, x); let y = Infinity; for (const d of roofs) { const i = Math.max(0, Math.min(d.ys.length - 1, Math.round((x - d.x0) / DX))), dx = Math.max(0, d.x0 - x, x - d.x1); if (dx < 16) y = Math.min(y, d.ys[i]); } return (y === Infinity ? this.height(x) : y) - 5.2; };
  return t;
}
