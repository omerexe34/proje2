import { TrackBuilder } from '../track.js';
import { kickerLine } from '../kicker.js';
import { wall } from './sides.js';

// Karadeniz: the rain has just stopped above Rize. From the high pasture over the clouds down through the tea, over the tin roof of a barn, through the
// misty wood, across the gorge on two rope bridges with the waterfall beside them, a race with the tea baskets on their cable, through the ford of the old
// mill to the arch bridge, with one long leap over the stream, over three tin roofs and into the village, where they dance the horon.
export default function karadeniz() {
  const b = new TrackBuilder({ seed: 23, surface: 'dirt', rough: 0.8, kits: ['karadeniz', 'uludag', 'street_uludag'] }); b.roughness(0.010);
  const zone = (name, fn) => { const x0 = b.x; fn(); b.zones.push({ name, x0, x1: b.x }); }, K = { low: kickerLine(0.62, 17), mid: kickerLine(1.05, 25), big: kickerLine(1.5, 31) }, flat = (n) => [[0, 0], [n, 0]];
  const SAG = [[0, 0], [2, -0.28], [4, -0.5], [6, -0.66], [8, -0.72], [10, -0.66], [12, -0.5], [14, -0.28], [16, 0]], ARCH = [[0, 0], [3, 0.35], [6, 0.5], [9, 0.35], [12, 0]];
  // A bridge from bank to bank: the ground falls `deep` metres to the bed of the stream and climbs up again on the other side, the rider stays on top
  const over = (model, top, { deep, name, surf = 'wood' }) => {
    const y = b.y, x0 = b.x, n = top[top.length - 1][0]; b.ledge(deep).ride(model, { y, top, solid: true, surf }); b.roof = b.last; const s = b.surf;
    b.surface('rock').go(n + x0 + 0.06 - 0.5 - b.x, -1); b.mark('stream', { name, x0, x1: b.x, y: b.y, top: y }); b.ledge(b.y - y, 0.06).surface(s).go(0.5, -2); return b;
  };
  // Up the logs onto a tin roof; from there to the next one: `gap` metres further on and `down` metres lower
  const upon = (title, points) => { b.kicker('kicker_log_l', { top: K.big, title, points }).gearArc(5, { v: 11 }).go(3.4, -4).land({ dx: 1.5, y: b.y + 2.5 }).block('tin_roof_10', { top: flat(10), up: 2.5 }); b.gearLine(4, { from: -8, step: 1.8, h: 1.0 }); };
  const next = (gap, down, title, points) => { const y = b.roof.y1; b.edge({ y, h: down, gap, title, points }).go(gap, -7).block('tin_roof_10', { up: y - down - b.y, top: flat(10) }); b.gearLine(4, { from: -7.6, step: 1.8, h: 1.0 }); };

  // the high pasture above the clouds: wooden huts, sheep, first gears, two soft waves, a small table
  zone('yayla', () => { b.go(10, -6).gearLine(6, { from: -1, step: 1.7, z: 0.9 }).natural(12, -8, { amp: 0.2 }).rollers(2, { h: 0.42, len: 8, angle: -8 }).go(7, -9);
    b.jump({ angle: 18, up: 3.6, gap: 5.5, drop: 0.8, table: true, land: -20, down: 9, out: -9, title: 'Yayla Havası', points: 200 }).gearArc(4, { v: 11 }).go(10, -9); });
  // the edge of the pasture: one leap and the tea lies below, green waves left and right; steps between the terraces, sacks in the way
  zone('cay', () => { b.checkpoint().go(10, -5);
    b.jump({ angle: 25, up: 5.0, gap: 9, drop: 2.6, table: true, land: -25, down: 17, out: -11, title: 'Çay Dalgası', points: 500 }).hintAir('flipB').gearArc(5, { v: 13 }).go(14, -11);
    b.smashable('sack', -7, 0, 3, 1.2, 1.2).gearLine(5, { from: -10, step: 1.8, z: -1.2 }).stairs(12, { h: 0.16, w: 0.44 }).hint('transfer', -6).go(9, -9).stairs(14, { h: 0.16, w: 0.44 }).gearLine(5, { from: -5, step: 1.5, h: 1.0 }).folk('teyze', { dx: 5 }).go(12, -10); wall(b, 24.6); });
  // the farmyard: up the logs onto the tin roof of the barn, past the granary on its stilts and down again
  zone('serender', () => { b.checkpoint().go(8, -9).gearLine(4, { from: -6, step: 1.7, z: -1.0 }).go(5, -6); upon('Ahır Çatısı', 900);
    b.edge({ y: b.roof.y1, h: 3.6, gap: 6.5, title: 'Serender', points: 500 }).go(4, -12).go(17, -17).go(10, -7); });
  // the dark wood: roots and waves, the first mud holes, a dog
  zone('sis', () => { b.checkpoint().hunt('kopek', { len: 78 }).natural(12, -10, { amp: 0.26 }).rollers(3, { h: 0.5, len: 8, angle: -10 }).gearLine(6, { from: -22, step: 3.6, h: 1.1 }).go(8, -10);
    b.kicker('kicker_log_m', { top: K.mid, title: 'Kök Atlayışı', points: 500 }).gearArc(5, { v: 12.5 }).go(7.5, -11).land().go(14, -14).smashable('stump', -5, 0, 2, 0.9, -1.6).edge({ h: 2.0, gap: 5, title: 'Yosunlu Kaya', points: 400 }).ledge(1.6).go(3, -13).go(12, -16).go(9, -8); });
  // two rope bridges over the gorge, a rock with a pine between them, the waterfall beside them, a leap from the far bank
  zone('asma', () => { b.checkpoint().go(9, -8).gearLine(4, { from: -7, step: 1.7, z: 0.6 }).go(4, -2); over('rope_bridge_16', SAG, { deep: 14, name: 'selale' }); b.gearLine(7, { from: -15, step: 1.9, h: 0.9 });
    b.go(3.4, -1); over('rope_bridge_16', SAG, { deep: 14, name: 'selale2' }); b.gearLine(7, { from: -15, step: 1.9, h: 0.9 });
    b.go(1.2, -2).edge({ h: 3.2, gap: 7, title: 'Asma Köprü', points: 800 }).gearArc(5, { v: 13, angle: -3 }).ledge(2.6).go(4, -10).go(17, -17).go(11, -8); });
  // below the cable: loading platforms beside the trail and jumps in the rhythm of the baskets
  zone('teleferik', () => { b.checkpoint().go(8, -9).smashable('sack', -4, 0, 2, 1.2, 1.3).boost(4, 14).go(3, -7);
    b.jump({ angle: 25, up: 4.8, gap: 8, drop: 1.6, table: true, land: -23, down: 11, out: -10, title: 'Bir Sepet', points: 400 }).gearArc(5, { v: 13 }).go(11, -10);
    b.jump({ angle: 27, up: 5.2, gap: 9, drop: 1.9, table: true, land: -24, down: 13, out: -10, title: 'İki Sepet', points: 600 }).hintAir('flipF').gearArc(5, { v: 13.5 }).go(10, -10).stairs(14, { h: 0.16, w: 0.44 }).go(10, -9); wall(b, 15.6, { title: 'Çay İskelesi' }); });
  // the race: a basket leaves the loading place together with the rider; straight down between two high rows of tea, over soft waves, and the last table throws him past it
  zone('yaris', () => { b.checkpoint().go(6, -9).boost(6, 15).gearLine(5, { from: -4, step: 2.4, z: -2.2 }).go(10, -15).rollers(3, { h: 0.5, len: 10, angle: -14 }).gearLine(7, { from: -28, step: 3.4, z: 0.6 }).go(11, -16).gearLine(5, { from: -10, step: 2.2, z: -2.0 }).go(8, -8);
    b.jump({ angle: 26, up: 5.4, gap: 10, drop: 2.6, table: true, land: -25, down: 17, out: -10, title: 'Sepet Yarışı', points: 1000 }).gearArc(6, { v: 14.5 }).go(11, -10); });
  // the old mill: along the wooden channel, down the wall beside the wheel and through the ford
  zone('degirmen', () => { b.checkpoint().go(10, -9).gearLine(5, { from: -8, step: 1.7, z: -1.3 }).go(5, -5).edge({ h: 2.7, gap: 5.5, title: 'Değirmen Duvarı', points: 600 }).ledge(2.2).go(3.5, -12).go(12, -16).go(6, -4);
    b.surface('water').go(7, 0); b.mark('stream', { name: 'gecit', x0: b.x - 7, x1: b.x }); b.surface('dirt').gearLine(4, { from: -6, step: 1.7, h: 1.0 }).go(4, 5).go(12, -9).go(8, -8); });
  // the hump of the old stone bridge, then the long leap over the stream
  zone('kemer', () => { b.checkpoint().go(10, -10).boost(4, 15).go(4, -3).surface('stone'); over('arch_bridge_12', ARCH, { deep: 7, name: 'kemer', surf: 'stone' }); b.gearLine(5, { from: -10.5, step: 1.8, h: 1.1 });
    b.surface('dirt').go(6, -6).kicker('kicker_log_l', { top: K.big, title: 'Dere Uçuşu', points: 1200 }).gearArc(8, { v: 15 }).go(2.4, -4).ledge(2.6).surface('water').go(5, 0); b.mark('stream', { name: 'dere', x0: b.x - 5, x1: b.x }); b.surface('dirt').go(1.6, 12).go(1.6, -14).land().hintAir('trick', 2.5).go(20, -17).go(11, -8); });
  // the upper village: three tin roofs, one below the other, washing and corn between them
  zone('mahalle', () => { b.checkpoint().go(9, -9).gearLine(4, { from: -7, step: 1.7, z: 1.0 }).go(5, -6); upon('Dama Çıkış', 700); next(3.4, 1.3, 'Damdan Dama', 700); next(3.8, 1.6, 'Üç Dam', 1000);
    b.edge({ y: b.roof.y1, h: b.roof.y1 - b.y + 1.0, gap: 6.5, title: 'Avluya İniş', points: 500 }).go(4, -12).go(16, -17).go(11, -7); });
  // the village square: tea is weighed, tea is drunk, everybody dances
  zone('meydan', () => { b.checkpoint().surface('cobble').hunt('dayi', { dx: 5, len: 58 }).go(12, -7).gearLine(5, { from: -8, step: 1.8 }).go(6, -7).kicker('kicker_wood_m', { top: K.mid, title: 'Horon', points: 500 }).gearArc(5, { v: 12.5 }).go(7.5, -9).land().go(14, -13).smashable('sack', -5, 0, 3, 1.1).go(18, -3); });
  return b.finish(46).build({ biome: 'karadeniz' });
}
