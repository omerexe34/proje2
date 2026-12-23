// The rider in the air on his bike, cut out (transparent), with the gear he wears in the game. Used by icon.mjs.
//   node tools/mobile/riderpic.mjs out.png [rider=kaan] [yaw=38] [low=-0.15] [size=1500] [level=balat] [from=150] [dist=4.2] [kit=jersey:kutup,gloves:kutup] [bike=v] [paint=fabrika]
// The same moment is drawn before black and before white; the difference is the transparency.
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs'; import fs from 'node:fs'; import path from 'node:path'; import { execFileSync } from 'node:child_process';
const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'), [out, ...rest] = process.argv.slice(2), a = Object.fromEntries(rest.map((v) => v.split('='))), size = +(a.size || 1500), level = a.level || 'balat';
const { server, port } = await startServer(0), b = await chromium.launch(), p = await (await b.newContext({ viewport: { width: size, height: size } })).newPage(); p.on('pageerror', (e) => console.log('ERROR', e.message));
const { DEFAULT_LOOK } = await import('../../src/game/garage.js'), who = a.rider || 'kaan', look = { rider: who, bike: { model: a.bike || 'dh', ...(a.paint ? { paint: a.paint } : {}) }, riders: { [who]: Object.fromEntries((a.kit || '').split(',').filter(Boolean).map((v) => { const [s, c] = v.split(':'); return [s, [DEFAULT_LOOK[who][s]?.[0] || 'a', c]]; })) } };
await p.addInitScript((look) => localStorage.setItem('dik-inis-v1', JSON.stringify({ look, set: { quality: 'high' }, taught: { jump: 9, flipB: 9, flipF: 9, trick: 9, crazy: 9, steer: 9 } })), look);
await p.goto(`http://127.0.0.1:${port}/index.html?level=${level}`); await p.waitForFunction('window.__game && __game.state==="menu"', null, { timeout: 90000 });
await p.evaluate((id) => { const g = __game; g.stage.auto = false; g.frame = () => {}; g.play(id); }, level); await p.waitForFunction('__game.state==="count"', null, { timeout: 60000 });
console.log(await p.evaluate(async ([from, yaw, low, dist]) => {
  const g = __game, r = g.stage.render, { Autopilot } = await import('./src/game/autopilot.js'), m = g.run.sim, up = () => m.y - g.track.top(m.x); g.stage.render = () => {}; for (let i = 0; i < 90; i++) g.tick(1 / 30, 1 / 30);
  void new Autopilot(g.run, { flips: false, seed: 3 }); let last = 0, n = 0; while (n++ < 9000 && g.state !== 'results') { g.tick(1 / 60, 1 / 60); const h = up(); if (m.x > from && !m.grounded && h > 1.2 && h < last) break; last = h; }
  g.stage.render = r; g.pick.hide = true; const scene = g.world.scene, keep = new Set(); g.hero.rig.root.traverseAncestors((o) => keep.add(o)); const own = new Set([g.hero.rig.root, ...Object.values(g.hero).filter((v) => v?.isObject3D), ...Object.values(g.hero.bike || {}).filter((v) => v?.isObject3D)]);
  for (const o of scene.children) if (!o.isLight && !own.has(o) && !keep.has(o)) { let mine = false; o.traverse((q) => { if (own.has(q)) mine = true; }); if (!mine) Object.defineProperty(o, 'visible', { get: () => false, set() {}, configurable: true }); }
  document.getElementById('ui').style.display = 'none'; const c = g.stage.camera, t = yaw * Math.PI / 180, y = m.y; window.__shot = (white) => { const F = g.stage.fx; for (const k of ['bloom', 'vignette', 'shafts', 'flash', 'speed', 'fade', 'dim']) F[k] = 0; scene.background = null; g.stage.renderer.setClearColor(white ? 0xffffff : 0x000000, 1);
    c.fov = 30; c.updateProjectionMatrix(); c.up.set(0, 1, 0); c.position.set(m.x + Math.cos(t) * dist, y + low, Math.sin(t) * dist + (g.hero.look?.z || 0)); c.lookAt(m.x, y + 0.42, g.hero.look?.z || 0); c.updateMatrixWorld(); g.hero.face?.peek(c.position); r.call(g.stage, scene, 0, null); };
  return `x=${m.x.toFixed(0)} ${up().toFixed(1)} m high`;
}, [+(a.from || 150), +(a.yaw || 38), +(a.low || -0.15), +(a.dist || 4.2)]));
const f = ['black', 'white'].map((n) => path.resolve(out.replace(/\.png$/, `_${n}.png`))); for (const i of [0, 1]) { await p.evaluate((w) => __shot(w), !!i); await p.evaluate((w) => __shot(w), !!i); await p.screenshot({ path: f[i] }); }
await b.close(); server.close();
// alpha = 1 − (white − black); colour = black / alpha
execFileSync('convert', [f[0], '(', f[1], f[0], '-compose', 'minus_src', '-composite', '-colorspace', 'Gray', '-negate', '-level', '3%,97%', ')', '-alpha', 'off', '-compose', 'CopyOpacity', '-composite', path.resolve(out)]);
for (const q of f) fs.rmSync(q); console.log(out);
