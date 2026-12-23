// The governor of size and rhythm (src/render/pace.js) on imaginary phones: does every one of them end in even pictures, at the best rate and size it can hold?
//   node tools/try/rhythm.mjs [seconds]
import { Pace } from '../../src/render/pace.js';
const SEC = +process.argv[2] || 60; let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647); let bad = 0;
// hz: the screen; js: ms the page works; chip: ms of the chip at full size (fix: share that does not depend on the size); grants: it goes to 60 when asked; noise: spread; hot: after 30 s everything takes so many times as long
function ride({ hz = 60, js = 6, chip = 10, fix = 0.2, noise = 0.12, grants = false, hot = 1, cool = true, bench = 1, min = 0.45, spikes = 0 }) {
  const P = new Pace(); P.cool = cool; P.D = 1000 / 60; let D = 1000 / hz, t = 5000, mainFree = 0, last = 0, chipFree = 0, asked = 0, stuck = 0, probe = 0; const shown = [], sizes = [], flight = [];
  for (let i = 0; i < 70; i++) { P.beat(t); t += D; }      // the menu: the screen is known
  P.start({ min, chip: chip * bench, all: chip * bench + js, fix }); P.last = 0; const t0 = t; for (; t < t0 + SEC * 1000; t += D) {
    if (grants && !asked && P.sixty) { asked = t; D = 1000 / 60; }
    if (t < mainFree) continue; while (flight.length && flight[0] <= t) flight.shift(); if (flight.length > 1) continue;      // the page is still busy, or two pictures wait for the chip
    if (!P.beat(t)) continue; const h = t - t0 > 30e3 ? hot : 1, r = () => 1 + (rnd() - 0.5) * 2 * noise, J = js * h * r() * (rnd() < spikes ? 2.2 : 1), G = chip * h * (fix + (1 - fix) * P.scale * P.scale) * r();
    mainFree = t + J; const start = Math.max(t + J * 0.4, chipFree), end = Math.max(start + G, t + J + 0.5); chipFree = end; flight.push(end); shown.push(Math.ceil(end / D) * D); sizes.push(P.scale);
    if (last) { if (P.probe() || probe-- > 0) P.chip(end - start); P.busy(J); P.frame(t - last); if (P.stuck) { P.stuck = false; stuck++; } } last = t;
  }
  const from = shown.findIndex((x) => x > t0 + 8000), late = shown.slice(from), gaps = late.slice(1).map((x, i) => x - late[i]), mid = [...gaps].sort((a, b) => a - b)[gaps.length >> 1], off = gaps.filter((g) => Math.abs(g - mid) > 2).length / gaps.length, half = sizes.slice(from).sort((a, b) => a - b)[(sizes.length - from) >> 1];
  return { fps: +(1000 * gaps.length / (late.at(-1) - late[0])).toFixed(1), uneven: +(off * 100).toFixed(1), size: +half.toFixed(2), end: +sizes.at(-1).toFixed(2), every: P.every, stuck };
}
const is = (name, o, f) => { const r = ride(o), ok = f(r); if (!ok) bad++; console.log(`${ok ? 'ok ' : '!! '} ${name.padEnd(58)} ${JSON.stringify(r)}`); };
is('strong phone, 60 Hz: everything', { js: 4, chip: 6 }, (r) => r.fps > 59 && r.uneven < 3 && r.size === 1);
is('strong phone, 120 Hz: 60 even ones, full size', { hz: 120, js: 4, chip: 6 }, (r) => r.fps > 59 && r.fps < 62 && r.uneven < 8 && r.size === 1);
is('strong PC, 144 Hz: all of them', { hz: 144, js: 1, chip: 2, cool: false }, (r) => r.fps > 140 && r.uneven < 3);
is('middle phone, 60 Hz: smaller picture, 60 of them', { js: 9, chip: 24 }, (r) => r.fps > 57 && r.uneven < 6 && r.size < 0.75);
is('middle phone, 90 Hz, goes to 60', { hz: 90, js: 9, chip: 20, grants: true }, (r) => r.fps > 57 && r.uneven < 6);
is('middle phone, 90 Hz, stays there: 45 even ones', { hz: 90, js: 9, chip: 20 }, (r) => r.fps > 44 && r.fps < 47 && r.uneven < 6);
is('slow page, fast chip: 30 even ones', { js: 19, chip: 8 }, (r) => r.fps > 28.5 && r.fps < 31 && r.uneven < 6);
is('page at the edge', { js: 14, chip: 8, noise: 0.2 }, (r) => r.uneven < 25);
is('slow page on 120 Hz: 40 or 30 even ones', { hz: 120, js: 19, chip: 8 }, (r) => r.fps > 28.5 && r.fps < 41 && r.uneven < 8);
is('slow chip: smallest size, then another level or 30', { js: 8, chip: 60, fix: 0.25 }, (r) => r.stuck > 0 && r.uneven < 10);
is('everything slow', { js: 24, chip: 60, fix: 0.25 }, (r) => r.fps > 27 && r.every === 2);
is('gets hot after half a minute', { js: 8, chip: 18, hot: 1.6 }, (r) => r.fps > 45 && r.uneven < 14);
is('measured too well while loading', { js: 8, chip: 24, bench: 0.5 }, (r) => r.fps > 56 && r.uneven < 7);
is('measured too badly while loading', { js: 5, chip: 8, bench: 3 }, (r) => r.fps > 58 && r.end > 0.9);
is('now and then a long piece of work', { js: 7, chip: 12, spikes: 0.03 }, (r) => r.fps > 56 && r.every === 1);
is('phone saves its battery: 30', { hz: 30, js: 8, chip: 12 }, (r) => r.fps > 29 && r.uneven < 3 && r.every === 1);
console.log(bad ? `${bad} wrong` : 'all right'); process.exit(bad ? 1 : 0);
