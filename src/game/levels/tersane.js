import { TrackBuilder } from '../track.js';
import { wall, roof as dam } from './sides.js';

// The shipyard in the rain: big concrete pipes, a lorry that is loaded while it stands there, crane tracks, four boxes high above the yard,
// and at the end the leap onto a barge that lies in the dock: along its deck and off again to the last pier.
export default function tersane() {
  const b = new TrackBuilder({ seed: 88, surface: 'asphalt', rough: 0.4, kits: ['liman', 'street_liman'] }); b.roughness(0.004); const C = 2.59;
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); }, gears = (n, from, step = 1.8, h = 1.0) => b.gearLine(n, { from, step, h });
  // a container whose roof lies at the world height `y`; more containers below it until the ground is reached
  const box = (model, y, tint) => { const len = model === 'container_40' ? 12.19 : 6.06, x = b.x + len / 2; for (let h = y - 2 * C; h > b.y - 1.6 * C; h -= C) b.objects.push({ model, x, y: h, z: 0, slope: 0, tint: ['#3f6b55', '#8b3a30', '#d8d3c5', '#33597d'][Math.abs(Math.round(h * 3 + x)) % 4] }); b.block(model, { up: y - C - b.y, tint }); };
  const next = (model, gap, down, tint, o = {}) => { const y = b.roof.y1 - down; b.edge({ y: b.roof.y1, h: down, gap, title: o.title, points: o.points }).go(gap, -3); box(model, y, tint); };
  // something that stands in the road and is ridden over: its top at the world height y
  const over = (model, y, o = {}) => { const T = b.kit(model).top, x0 = T[0][0], x1 = T[T.length - 1][0], h = T[0][1]; b.ride(model, { dx: -x0, y: y - h, ...o }); b.go(x1 - x0); b.roof = { y1: y }; };
  const off = (h, gap, title, points) => b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + h, gap, title, points });

  // the gate at the change of shift
  zone('paydos', () => { b.go(10, -5).gearLine(6, { from: -1, step: 1.7, z: 0.8 }).go(13, -8).kicker('kicker_wood', { title: 'Paydos', points: 200 }).gearArc(5, { v: 11 }).smashable('barrel', 1.6, 0, 3, 0.9).go(6.6).land().go(15, -10).go(7, -6).checkpoint(); });
  // three sewer pipes wait for the crane: along their backs
  zone('borular', () => {
    b.go(10, -9).boost(4, 13).go(4, -2).ledge(2.5); over('pipe_big', b.y + 2.5, { half: 0.6 }); gears(2, -4);
    { const y = b.roof.y1 - 0.4; b.edge({ y: b.roof.y1, h: 0.4, gap: 1.6, title: 'Boru Hattı', points: 400 }).go(1.6, -4); over('pipe_big', y, { half: 0.6 }); } gears(2, -4);
    { const y = b.roof.y1 - 0.6; b.edge({ y: b.roof.y1, h: 0.6, gap: 2.2, title: 'Üçüncü Boru', points: 500 }).go(2.2, -4); over('pipe_big', y, { half: 0.6 }); } gears(2, -4);
    off(0.8, 6, 'Borudan İniş', 400).go(4, -12).go(16, -16).go(12, -6); });
  // up over the bed of a lorry
  zone('tir', () => { b.checkpoint().hunt('kopek', { dx: 2, len: 70 }).go(12, -9).smashable('barrel', -5, 0, 3, 0.9, -1.6).gearLine(5, { from: -9, step: 1.7, z: 0.9 }).go(8, -6).kicker('kicker_steel', { title: 'Tırın Kasası', points: 600 }).gearArc(4, { v: 11 }).go(3.0, -3).land({ dx: 2, y: b.y + 1.5 }); over('flatbed_truck', b.y + 1.5, { half: 1.2 }); gears(4, -8.5); off(1.1, 5, 'Kasadan İniş', 400).go(4, -12).go(14, -14).go(11, -7).checkpoint(); });
  // steps of the slipway, a wall on the left, the box on the right
  zone('kizak', () => { b.go(7, -6).stairs(18, { h: 0.16, w: 0.42 }).gearLine(5, { from: -6, step: 1.4, h: 1.0, z: 0.8 }).go(6, -4).stairs(12, { h: 0.16, w: 0.42 }).go(10, -8); wall(b, 21.4); dam(b, 'container_40', { back: 3, x0: -6.09, len: 12.18, base: C, up: 1.0, half: 1.2, title: 'Kutuya Transfer' }); b.go(5, -8).edge({ h: 2.8, gap: 6.5, title: 'Kızak Duvarı', points: 600 }).gearArc(5, { v: 13, angle: -6 }).ledge(2.0).go(1.2, -4).go(15, -17).go(12, -7); });
  // four boxes, the last one high above the yard
  zone('kutular', () => {
    b.checkpoint().go(12, -11).boost(5, 16).go(3, -3); const y0 = b.groundAt(b.x) + C; b.ride('container_ramp', { dx: 5.97, y: b.y, solid: false }); b.go(11.93, -3); b.roof = { y1: y0 };
    next('container_40', 2.4, 0.9, '#8b3a30', { title: 'Kaynak Hattı', points: 500 }); gears(4, -9, 2.0);
    next('container_20', 3.0, 1.2, '#e0b13a', { title: 'Kısa Kutu', points: 600 }); gears(2, -4);
    next('container_40', 3.2, 1.4, '#33597d', { title: 'Vinç Yolu', points: 700 }); gears(4, -9, 2.0);
    next('container_40', 3.4, 1.6, '#d8d3c5', { title: 'Son Kutu', points: 700 }); gears(4, -9, 2.0);
    off(1.0, 7, 'Kutudan Uçuş', 600).hintAir('flipB').go(4, -12).go(19, -18).go(12, -7).checkpoint(); });
  // the workers' corner behind the hall: waves, a box to jump, two ramps
  zone('atolye', () => { b.go(9, -9).hunt('dayi', { dx: 2, len: 80 }).rollers(3, { h: 0.5, len: 8, angle: -9 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(9, -9).go(4, -3); b.ride('funbox_8', { dx: 4.2, slope: Math.tan(-3 * Math.PI / 180) }).go(8.4, -3).gearLine(4, { from: -6.2, step: 1.5, h: 2.1 }).go(20, -10).kicker('kicker_steel', { title: 'Kaynakçı', points: 600 }).gearArc(5, { v: 13 }).smashable('barrel', 2, 0, 4, 0.9).go(8.6, -10).land().hintAir('trick').go(13, -14).go(5, -6.9); });
  // the store for sheet metal: up the concrete bank, over two boxes with open doors
  zone('sac', () => {
    b.checkpoint().go(12, -10).boost(4, 15).go(3, -3); const y0 = b.groundAt(b.x) + C; b.ride('bank_ramp', { dx: 3, y: b.y }); b.go(6.0, -3); b.roof = { y1: y0 };
    next('container_open', 2.6, 0.5, '#4c7d5a', { title: 'Sac Deposu', points: 500 }); gears(2, -4);
    next('container_40', 3.2, 1.2, '#c8542f', { title: 'Açık Kapı', points: 600 }); gears(4, -9, 2.0);
    off(1.0, 6.5, 'Rampaya İniş', 500).go(4, -12).go(17, -17).go(12, -7); });
  // down to the dock: the crane drops the road away, over the whole lorry
  zone('vinc', () => { b.checkpoint().go(12, -10).boost(4, 15).go(4, -6).kicker('kicker_steel', { title: 'Vinç Altı', points: 900 }).gearArc(6, { v: 14 }); const x = b.x; b.go(1.4, -3).ledge(1.6).go(12.4, -3); b.objects.push({ model: 'flatbed_truck', x: x + 7.4, y: b.groundAt(x + 7.4), z: 0, slope: 0 }); b.go(1.4, -10).land().hintAir('flipB').go(18, -17).go(13, -7); });
  // the dock: onto the barge, along its deck, off to the pier
  zone('duba', () => {
    b.checkpoint().surface('concrete').go(12, -9).boost(5, 16).go(5, -6).kicker('kicker_wood', { title: 'Dubaya Uçuş', points: 1200 }).gearArc(7, { v: 14 }).go(1.2, -2).surface('water').ledge(3.6).mark('sea'); const sea = b.y;
    b.go(8.4, 0).land({ dx: 3.0, y: sea + 1.5 }).ride('barge_deck_20', { dx: 10, y: sea, half: 2.2 }).go(20, 0); gears(6, -16, 2.2, 2.6); b.roof = { y1: sea + 1.5 };
    b.edge({ y: sea + 1.5, h: 0.5, gap: 4.4, title: 'İskeleye', points: 800 }).go(4.2, 0).surface('concrete').ledge(-1.0).go(18, 0); });      // (the pier is level: it must stay above the water to its end)
  zone('iskele', () => { b.go(16, 0).gearLine(5, { from: -12, step: 1.8 }).go(14, 0).smashable('barrel', -7, 0, 4, 0.9).go(10, 0); });
  const t = b.finish(46).build({ biome: 'liman' }); t.gantry = [119, 184, 252, 371, 475, 557]; return t;      // cranes across the road, where nobody flies high
}
