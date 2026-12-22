// Pictures of the trails for the cards of the main menu: one strip, one picture per entry of LEVELS from top to bottom (the endless ride gets a slice of every trail).
//   node tools/cards.mjs [try=mardin at=60,120,…: only writes test pictures to tmp/cards/]      → assets/ui/maps.webp
import { createRequire } from 'node:module'; import { startServer } from './serve.mjs'; import fs from 'node:fs';
const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'), a = Object.fromEntries(process.argv.slice(2).map((v) => v.split('='))), W = 520, H = 300;
// where the rider is on the picture: metres, height above the ground, distance, yaw and pitch of the camera; the text of the card covers the lower half
const SHOTS = { balat: [[300, 1.6, 6, 160, 14]], mardin: [[260, 1.6, 6, 160, 14]], liman: [[240, 1.6, 6, 160, 14]], uludag: [[600, 1.6, 6, 160, 12]], galata: [[370, 1.6, 6, 160, 14]] };
const { server, port } = await startServer(0), b = await chromium.launch(), out = {};
for (const id of a.try ? [a.try] : Object.keys(SHOTS)) {
  const p = await (await b.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 1.5 })).newPage(); p.on('pageerror', (e) => console.log('ERR', e.message)); await p.addInitScript(() => localStorage.setItem('dik-inis-v1', JSON.stringify({ set: { quality: 'high' } })));
  await p.goto(`http://127.0.0.1:${port}/index.html?level=${id}`); await p.waitForFunction('window.__game?.state === "menu"', null, { timeout: 80000 }); await p.evaluate(() => { const g = __game; g.stage.auto = false; g.frame = () => {}; document.getElementById('ui').style.display = 'none'; });
  const list = a.at ? a.at.split(',').map((x) => [+x, +(a.air ?? 1.6), +(a.dist ?? 6), +(a.yaw ?? 160), +(a.pitch ?? 14)]) : SHOTS[id]; let i = 0;
  for (const s of list) {
    await p.evaluate(([x, air, dist, yaw, pitch]) => { const g = __game, q = Math.PI / 180; g.newRun(true); g.run.go(); const S = g.run.sim; S.reset(Math.max(g.track.startX, x - 5), 12); for (let k = 0; k < 24; k++) g.run.update(1 / 60, {}); g.demo = null; g.fx.reset(); if (air) { for (const o of [S.ch, S.rd, S.rw, S.fw]) { o.y += air; o.vy = 0; } S.step(1 / 60); }
      for (let k = 0; k < 40; k++) g.hero.update(g.run, 1 / 60); const c = g.stage.camera, P = g.hero.pos; c.fov = 40; c.updateProjectionMatrix(); c.up.set(0, 1, 0); c.position.set(P.x + Math.cos(yaw * q) * Math.cos(pitch * q) * dist, P.y + Math.sin(pitch * q) * dist, P.z + Math.sin(yaw * q) * Math.cos(pitch * q) * dist); c.lookAt(P.x, P.y - 0.15, P.z); c.updateMatrixWorld();
      for (let k = 0; k < 3; k++) { g.pick.update(0.016, g.run.taken, c.position.x); g.world.update(0.016, c, g._heroInfo()); g.stage.render(g.world.scene, 0.016, g.world.sun); } }, s);
    const png = await p.screenshot(); if (a.try) { fs.mkdirSync('tmp/cards', { recursive: true }); fs.writeFileSync(`tmp/cards/${id}_${++i}.png`, png); } else out[id] = png.toString('base64');
  } await p.context().close();
}
if (!a.try) {
  const p = await b.newPage(), url = await p.evaluate(async ([o, W, H]) => { const I = await Promise.all(Object.values(o).map((s) => new Promise((r) => { const i = new Image(); i.onload = () => r(i); i.src = 'data:image/png;base64,' + s; }))), n = I.length, c = document.createElement('canvas'), x = c.getContext('2d'); c.width = W; c.height = H * (n + 1); x.imageSmoothingQuality = 'high'; I.forEach((i, k) => x.drawImage(i, 0, H * k, W, H));
    const s = W / n, k = 26; I.forEach((i, q) => { x.save(); x.beginPath(); x.moveTo(q ? q * s + k : 0, H * n); x.lineTo(q === n - 1 ? W : (q + 1) * s + k, H * n); x.lineTo(q === n - 1 ? W : (q + 1) * s - k, H * (n + 1)); x.lineTo(q ? q * s - k : 0, H * (n + 1)); x.closePath(); x.clip(); x.drawImage(i, i.width * 0.3, 0, i.width * 0.4, i.height, q * s - k, H * n, s + 2 * k, H); x.restore(); if (q) { x.strokeStyle = '#f6f5f1'; x.lineWidth = 4; x.beginPath(); x.moveTo(q * s + k, H * n); x.lineTo(q * s - k, H * (n + 1)); x.stroke(); } });
    return c.toDataURL('image/webp', 0.7); }, [out, W, H]); fs.mkdirSync('assets/ui', { recursive: true }); const f = Buffer.from(url.split(',')[1], 'base64'); fs.writeFileSync('assets/ui/maps.webp', f); console.log('assets/ui/maps.webp', (f.length / 1024).toFixed(0), 'KB');
}
await b.close(); server.close();
