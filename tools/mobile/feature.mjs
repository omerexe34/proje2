// The picture for the wide graphic of the Google Play page: a rider in the air, the name beside him. node tools/mobile/feature.mjs [level] [from m] [out]
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'), ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), [level = 'balat', from = '150', out = 'store/raw/feature.png', yaw = '40'] = process.argv.slice(2);
const { server, port } = await startServer(0), b = await chromium.launch(), p = await (await b.newContext({ viewport: { width: 1024, height: 500 }, deviceScaleFactor: 2 })).newPage(); p.on('pageerror', (e) => console.log('ERROR', e.message));
await p.addInitScript(() => localStorage.setItem('dik-inis-v1', JSON.stringify({ look: { rider: 'kaan' }, set: { quality: 'high' }, taught: { jump: 9, flipB: 9, flipF: 9, trick: 9, crazy: 9, steer: 9 } })));
await p.goto(`http://127.0.0.1:${port}/index.html?level=${level}`); await p.waitForFunction('window.__game && __game.state==="menu"', null, { timeout: 90000 });
await p.evaluate((id) => { const g = __game; g.stage.auto = false; g.frame = () => {}; g.play(id); }, level); await p.waitForFunction('__game.state==="count"', null, { timeout: 60000 });
console.log(await p.evaluate(async ([from, yaw]) => {
  const g = __game, r = g.stage.render, { Autopilot } = await import('./src/game/autopilot.js'), m = g.run.sim, up = () => m.y - g.track.top(m.x); g.stage.render = () => {}; for (let i = 0; i < 90; i++) g.tick(1 / 30, 1 / 30);
  const bot = new Autopilot(g.run, { flips: false, seed: 3 }); void bot; let last = 0, n = 0; while (n++ < 9000 && g.state !== 'results') { g.tick(1 / 60, 1 / 60); const h = up(); if (m.x > from && !m.grounded && h > 1.4 && h < last) break; last = h; }
  g.pick.hide = true; const y = m.y, a = yaw * Math.PI / 180, c = g.stage.camera || g.rig.cam; g.rig.update = () => { c.fov = 40; c.updateProjectionMatrix(); const d = 4.4; c.position.set(m.x - 0.2 - Math.sin(a) * d, y + 1.5, Math.cos(a) * d - 0.3); c.up.set(0, 1, 0); c.lookAt(m.x - 0.35 + 0.85 * (yaw > 0 ? -1 : 1) * Math.cos(a), y + 0.62, -0.4 - 1.0 * Math.sin(a)); c.updateMatrixWorld(); };
  g.stage.render = r; for (let i = 0; i < 3; i++) g.tick(0.001, 0.001); document.querySelectorAll('#ui > *, .hud').forEach((e) => { e.style.visibility = 'hidden'; });
  const t = document.createElement('div'); t.innerHTML = 'Dik<br>İniş'; t.style.cssText = "position:fixed;left:56px;top:58px;font:italic 800 186px/1 'Barlow Condensed';color:#fff;text-shadow:0 2px 18px rgba(16,20,23,.55);z-index:99"; document.body.append(t); return `x=${m.x.toFixed(0)} ${up().toFixed(1)} m high`;
}, [+from, +yaw]));
await p.screenshot({ path: path.resolve(ROOT, out) }); await b.close(); server.close();
