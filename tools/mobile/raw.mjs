// Takes the raw store pictures from the running game: every moment of SHOTS once per screen shape.
//   node tools/mobile/raw.mjs [only=01,03] [shapes=phone,iphone,ipad] [small=1] [list=1: all moments with the rival in front]      → store/raw/01.png, 01@iphone.png, 01@ipad.png …   (small: quick looks into tmp/made instead)
// Then: node tools/mobile/screens.mjs
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs'; import { KIT } from '../team.mjs'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'), a = Object.fromEntries(process.argv.slice(2).map((v) => v.split('='))), ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), RAW = path.join(ROOT, a.small ? 'tmp/made' : 'store/raw');
// level and way of playing; from: metres from which on a moment counts; high: metres above the ground (the first moment at the top of such a flight), trick: what the rider holds in the air (several with a plus);
// gap: how far behind the dayı is; foe: which rival; tries: [luck, our highest speed] one after the other until the moment comes; late: seconds our rider waits at the start, so that the rival is in front; side: where on the street our rider keeps (metres to the right); air: enough steps in the air, also while he still climbs; when: what else has to be true (M the way of playing, S the bike); garage, menu: that screen
const SHOTS = [
  { n: '01', level: 'balat', from: 150, high: 2.0, trick: 'super', rider: 'kaan', bike: 'v' },
  { n: '02', level: 'kapadokya', from: 150, high: 1.8, trick: 'flipb', rider: 'defne', bike: 't' },
  { n: '03', level: 'mardin', way: 'chase', from: 236, high: 1.2, air: 8, trick: 'whip', gap: 5, when: 'R.tricks.cur === "whip" && R.tricks.u > 0.34 && R.tricks.u < 0.62', rider: 'kaan', bike: 'dh' },
  { n: '04', garage: true, level: 'balat', rider: 'kaan', bike: 'c' },
  { n: '05', level: 'karadeniz', from: 150, high: 1.6, trick: 'nohand', rider: 'deniz', bike: 'v' },
  { n: '06', level: 'karakoy', way: 'duel', foe: 0, tries: [[3, 99], [1, 99], [2, 99]], late: 0.2, side: 1.1, from: 45, high: 1.6, air: 8, trick: 'nohand', when: 'S.x > 60 && R.tricks.cur === "nohand" && R.tricks.e > 0.8 && M.rival.sim.x - S.x > 3 && M.rival.sim.x - S.x < 10 && M.rival.z - (R.z || 0) < -0.6', rider: 'baran', bike: 'dh' },
  { n: '07', level: 'uludag', way: 'last', from: 180, high: 1.4, trick: 'table', rider: 'deniz', bike: 'dh' },
  { n: '08', level: 'fener', menu: true, rider: 'defne', bike: 'c' },
];
const DONE = { score: 90000, time: 45, gears: 90, stars: [true, true, true], runs: 3 }, BEST = Object.fromEntries(['balat', 'mardin', 'fener', 'liman', 'uludag'].map((k) => [k, DONE])), TAUGHT = Object.fromEntries(['jump', 'flipB', 'flipF', 'trick', 'crazy', 'steer', 'transfer', 'fast', 'brake', 'manual', 'dayi'].map((k) => [k, 9]));
const SHAPES = { phone: { w: 360, h: 640, dpr: 3, tag: '' }, iphone: { w: 440, h: 956, dpr: 3, tag: '@iphone' }, ipad: { w: 1032, h: 1376, dpr: 2, tag: '@ipad' } };
const { server, port } = await startServer(0), b = await chromium.launch(); let bad = 0; fs.mkdirSync(RAW, { recursive: true });
for (const s of SHOTS) { if (a.only && !a.only.split(',').includes(s.n)) continue; for (const k of (a.shapes || 'phone,iphone,ipad').split(',')) {
  const S = SHAPES[k], c = await b.newContext({ viewport: { width: S.w, height: S.h }, deviceScaleFactor: a.small ? 1 : S.dpr, hasTouch: true, isMobile: true }), p = await c.newPage(); p.setDefaultTimeout(400000); p.on('pageerror', (e) => { bad++; console.log('ERROR', e.message); });
  try {
    await p.addInitScript((v) => localStorage.setItem('dik-inis-v1', JSON.stringify(v)), { gears: 1840, level: s.level, best: BEST, look: { rider: s.rider, riders: KIT, bike: { model: s.bike } }, bikes: { own: ['dh', 'v', 't', 'c'], up: { [s.bike]: [3, 2, 3, 1] }, paid: [], tried: { day: '', ids: [] } }, modes: { pick: s.way || 'race', foe: s.foe || 0 }, goals: { on: [], old: [], maps: [], done: 11, xp: 3900 }, day: { got: new Date().toLocaleDateString('sv'), n: 3 }, set: { quality: 'high' }, taught: TAUGHT });
    let info = ''; for (const [seed, vmax] of s.tries || [[s.seed || 1, 99]]) {
    await p.goto(`http://127.0.0.1:${port}/index.html?level=${s.level}`); await p.waitForFunction('window.__game && (__game.state==="menu" || __game.failed)');
    if (s.garage) { await p.evaluate(() => __game.garage()); await p.waitForFunction('__game.state === "garage" && !/hazırlanıyor/.test(document.getElementById("ui").innerText)', null, { timeout: 300000 }); await p.waitForTimeout(6000); }
    else if (s.menu) await p.waitForTimeout(2500);
    else {
      await p.evaluate((id) => { const g = window.__game; g.unlocked = () => true; g.stage.auto = false; g.frame = () => {}; g.play(id); }, s.level); await p.waitForFunction('__game.state==="count"');
      info = await p.evaluate(async (s) => {
        const g = window.__game, r = g.stage.render, { Autopilot } = await import('./src/game/autopilot.js'), { TRICK_KEYS, FLIP_KEYS } = await import('./src/game/tricks.js'), when = s.when ? new Function('M', 'S', 'R', 'return ' + s.when) : () => true, held = Object.fromEntries([...TRICK_KEYS, ...Object.keys(FLIP_KEYS)].map((k) => [k, false])), own = Object.fromEntries((s.trick || '').split('+').filter(Boolean).map((k) => [k, true])); g.stage.render = () => {};
        const bot = new Autopilot(g.run, { skill: 1, seed: s.seed, vmax: s.vmax }), m = g.run.sim, up = () => m.y - g.run.track.top(m.x); let n = 0, last = -1e9, air = 0; const list = []; g.input.poll = () => { const i = bot.think(); if (g.run.time < (s.late || 0)) return Object.assign(i, { brake: true, left: false, right: false, action: false }); if (s.side !== undefined) i.x = Math.max(-1, Math.min(1, (s.side - (g.run.z || 0)) * 1.5)); return s.trick && m.x > s.from - 15 && !m.grounded ? { ...i, ...held, ...own } : i; };
        // The writing on the screen runs on the clock of the page, but the ride is fast-forwarded: every movement of it is noted when it begins, and put in the end where it would be by then
        const born = new Map(), look = () => { for (const q of document.getAnimations()) if (!born.has(q) && q.effect?.target?.closest?.('#ui')) born.set(q, n); }, long = (q) => q.effect.getComputedTiming().endTime, clean = () => [...born].every(([q, t]) => { const e = long(q), k = (n - t) / 60 * 1000 / e; return !isFinite(e) || e < 700 || k > 1 || (k > 0.16 && k < 0.7); });
        for (let i = 0; i < 90; i++) g.tick(1 / 30, 1 / 30);
        while (n++ < 12000 && g.state !== 'results') { const M = g.ways.mode; if (s.gap && M?.gap !== undefined) { M.gap = s.gap; M.near = 0; } g.tick(1 / 60, 1 / 60); look(); air = m.grounded ? 0 : air + 1; const h = up(); if (s.list && !m.grounded && h > 1.4 && M?.rival && M.rival.sim.x - m.x > 0.5 && M.rival.sim.x - m.x < 14 && !(n % 6)) list.push([Math.round(m.x), +h.toFixed(1), +(M.rival.sim.x - m.x).toFixed(1), +(M.rival.z - (g.run.z || 0)).toFixed(1), g.run.tricks.cur || '-', +(g.run.tricks.u || 0).toFixed(1), clean() ? 1 : 0].join(' ')); if (m.x > s.from && air > (s.air || 24) && h > s.high && (s.air || h < last) && clean() && when(M, m, g.run)) break; last = h; }
        g.stage.render = r; g._see(); g.tick(0.001, 0.001); g.tick(0.001, 0.001);          // (_see: the canvas is hidden behind the menu, and the loop that brings it back stands still here)
        for (const [q, t] of born) { const k = (n - t) / 60 * 1000; if (k >= long(q)) q.finish(); else { q.pause(); q.currentTime = k; } } return `x=${m.x.toFixed(0)} ${up().toFixed(1)} m high, ${g.run.tricks.cur || '-'}, ${list.join(' | ')} ${g.state}`;
      }, { ...s, seed, vmax, list: !!a.list });
    }
    if (!info.endsWith('results')) break; console.log(s.n + S.tag, 'not with luck', seed, 'and speed', vmax, a.list ? info : ''); }
    if (info.endsWith('results')) throw new Error('the moment never came: ' + info);
    await p.screenshot({ path: path.join(RAW, s.n + S.tag + '.png'), timeout: 60000 }); console.log(s.n + S.tag, info);
  } catch (e) { bad++; console.log('ERROR', s.n + S.tag, e.message.slice(0, 200)); } await c.close();
} }
await b.close(); server.close(); process.exit(bad ? 1 : 0);
