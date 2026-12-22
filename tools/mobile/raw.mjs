// Takes the raw store pictures from the running game: every moment of SHOTS once per screen shape.
//   node tools/mobile/raw.mjs [only=01,03] [shapes=phone,iphone,ipad]      → store/raw/01.png, 01@iphone.png, 01@ipad.png …
// Then: node tools/mobile/screens.mjs
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'), ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), RAW = path.join(ROOT, 'store/raw'), a = Object.fromEntries(process.argv.slice(2).map((v) => v.split('=')));
// level, metres from which on a moment counts, high: metres above the ground (the first moment at the top of such a flight), rider, `turn`: how far a flip has to be
const SHOTS = [
  { n: '01', level: 'balat', from: 150, high: 2.2, rider: 'kaan' },
  { n: '02', level: 'galata', from: 100, high: 1.6, rider: 'deniz' },
  { n: '03', level: 'uludag', from: 300, high: 2.2, rider: 'defne' },
  { n: '04', level: 'liman', from: 250, high: 2.0, rider: 'baran' },
  { n: '05', level: 'mardin', from: 120, high: 1.6, rider: 'defne' },
  { n: '06', garage: true, rider: 'kaan' },
];
const SHAPES = { phone: { w: 360, h: 640, dpr: 3, tag: '' }, iphone: { w: 440, h: 956, dpr: 3, tag: '@iphone' }, ipad: { w: 1032, h: 1376, dpr: 2, tag: '@ipad' } };
const { server, port } = await startServer(0), b = await chromium.launch(); let bad = 0; fs.mkdirSync(RAW, { recursive: true });
for (const s of SHOTS) { if (a.only && !a.only.split(',').includes(s.n)) continue; for (const k of (a.shapes || 'phone,iphone,ipad').split(',')) {
  const S = SHAPES[k], c = await b.newContext({ viewport: { width: S.w, height: S.h }, deviceScaleFactor: S.dpr, hasTouch: true, isMobile: true }), p = await c.newPage(); p.on('pageerror', (e) => { bad++; console.log('ERROR', e.message); });
  try {
    await p.addInitScript((rider) => localStorage.setItem('dik-inis-v1', JSON.stringify({ gears: 640, look: { rider }, set: { quality: 'high' }, taught: { jump: 9, flipB: 9, flipF: 9, trick: 9, crazy: 9, steer: 9, transfer: 9, fast: 9, dayi: 9 } })), s.rider);
    await p.goto(`http://127.0.0.1:${port}/index.html${s.level ? '?level=' + s.level : ''}`); await p.waitForFunction('window.__game && (__game.state==="menu" || __game.failed)', null, { timeout: 90000 }); let info = '';
    if (s.garage) { await p.evaluate(() => __game.garage()); await p.waitForTimeout(3500); }
    else {
      await p.evaluate((id) => { const g = window.__game; g.stage.auto = false; g.frame = () => {}; g.play(id); }, s.level); await p.waitForFunction('__game.state==="count"', null, { timeout: 60000 });
      info = await p.evaluate(async (s) => { const g = window.__game, r = g.stage.render, { Autopilot } = await import('./src/game/autopilot.js'); g.stage.render = () => {}; for (let i = 0; i < 90; i++) g.tick(1 / 30, 1 / 30); const bot = new Autopilot(g.run, { skill: 1, seed: s.seed || 1 }); g.input.poll = () => bot.think(); let n = 0, last = -1e9; const m = g.run.sim, up = () => m.y - g.run.track.top(m.x);
        // The writing on the screen runs on the clock of the page, but the ride is fast-forwarded: note when each line came up in the time of the ride
        const born = new Map(), look = () => { for (const e of document.querySelectorAll('.toast, .pts div')) if (!born.has(e)) born.set(e, n); }, life = (e) => (n - born.get(e)) / 60 * 1000 / (e.matches('.toast') ? 1350 : 1700), clean = () => [...born.keys()].every((e) => { const k = life(e); return k > 1 || (k > 0.16 && k < 0.72); });
        while (n++ < 9000 && g.state !== 'results') { g.tick(1 / 60, 1 / 60); look(); const h = up(); if (m.x > s.from && !m.grounded && h > s.high && h < last && clean()) break; last = h; } g.stage.render = r; g.tick(0.001, 0.001); g.tick(0.001, 0.001); for (const e of born.keys()) { const k = life(e); if (k > 1) e.remove(); else for (const q of e.getAnimations()) { q.pause(); q.currentTime = k * (e.matches('.toast') ? 1350 : 1700); } } return `x=${m.x.toFixed(0)} ${up().toFixed(1)} m high, ${g.run.tricks.score} points`; }, s); await p.waitForTimeout(200);
    }
    await p.screenshot({ path: path.join(RAW, s.n + S.tag + '.png'), timeout: 60000 }); console.log(s.n + S.tag, info);
  } catch (e) { bad++; console.log('ERROR', s.n + S.tag, e.message.slice(0, 200)); } await c.close();
} }
await b.close(); server.close(); process.exit(bad ? 1 : 0);
