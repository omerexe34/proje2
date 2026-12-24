// The bikes in the real game, many pictures from one page: from behind as one rides, from close by, and the workshop with zoom.
//   node tools/try/bikes.mjs <out> v:fabrika,dh,t,c [garage=bike@-60,rear@-138@3,fork@-58@2] [ride=balat] [sec=3] [views=back,near,tail,side,left,front] [when=air,land] [size=412x915] [dpr=2.6] [quality=medium]
// v:fabrika = bike and paint; garage: view[@angle[@zoom]] (views: bike, fork, shock, rear); garage=0 or ride=0 leaves that half out. when=air,land: pictures in the next real jump and at the deepest point of its landing, with the travel of fork and shock in mm. Job: bikes v,dh,t,c garage=… ride=… → tmp/made/bikes_…png
import { createRequire } from 'node:module';
import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
const { startServer } = await import(process.cwd() + '/tools/serve.mjs'), { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright');
const [out, list, ...more] = process.argv.slice(2), O = { garage: 'bike@-60,rear@-138@2.5,fork@-58@2', ride: 'balat', sec: '3', views: 'back,near,tail', size: '412x915', dpr: '2.6', quality: 'medium', ...Object.fromEntries(more.map((s) => s.split('='))) };
const [W, H] = O.size.split('x').map(Number), bikes = list.split(','), t0 = Date.now(), at = () => ((Date.now() - t0) / 1000).toFixed(0) + 's', off = (s) => !s || s === '0'; mkdirSync(dirname(out), { recursive: true });
setTimeout(() => { console.log('TIMEOUT'); process.exit(1); }, 1500000);
const { port } = await startServer(0), b = await chromium.launch(), p = await (await b.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: +O.dpr, hasTouch: true, isMobile: true })).newPage(); p.setDefaultTimeout(240000);
p.on('pageerror', (e) => console.log('ERR', e.message, (e.stack || '').split('\n').slice(1, 3).join(' '))); p.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') { const t = m.text(); if (!/GPU stall|Failed to load resource/.test(t)) console.log('LOG', t.slice(0, 1800)); } });
await p.addInitScript(({ bk, q }) => localStorage.setItem('dik-inis-v1', JSON.stringify({ look: { bike: { model: bk[0], ...(bk[1] ? { paint: bk[1] } : {}) } }, set: { quality: q }, taught: { steer: 9, jump: 9, flipB: 9, flipF: 9, trick: 9, crazy: 9, fast: 9, brake: 9, transfer: 9, manual: 9, dayi: 9 } })), { bk: bikes[0].split(':'), q: O.quality });
await p.goto(`http://127.0.0.1:${port}/index.html?level=${off(O.ride) ? 'balat' : O.ride}`); await p.waitForFunction('window.__game?.state==="menu"', null, { timeout: 200000 }); console.log('menu', at());
await p.evaluate(() => { const g = __game; g.stage.auto = false; g.frame = () => {}; window.R0 = g.stage.render; g.calm = (n) => { const S = g.stage, q = g.room; S.render = () => {}; if (q) q.render = () => {}; for (let i = 0; i < n; i++) g.tick(1 / 60, 1 / 60); S.render = R0; if (q) delete q.render; }; });
const info = (n) => p.evaluate((n) => { const g = __game, i = g.stage.renderer.info; let k = 0, t = 0; g.hero.group.traverseVisible((o) => { if (o.isMesh) { k++; t += Math.min(o.geometry.index?.count || 0, o.geometry.drawRange.count) / 3 * (o.isInstancedMesh ? o.count : 1); } }); return `${n} calls ${i.render.calls} triangles ${i.render.triangles} rider and bike ${k} meshes ${Math.round(t)} triangles, textures ${i.memory.textures}`; }, n).then(console.log);
const { writeFileSync } = await import('node:fs'), shot = async ({ path }) => { const u = await p.evaluate(() => { const g = __game, c = g.stage.renderer.domElement; g.tick(1e-4, 1e-4); g.tick(1e-4, 1e-4); return c.toDataURL('image/png'); }); writeFileSync(path, Buffer.from(u.split(',')[1], 'base64')); };
const V = { back: { a: 180, d: 7, up: 2.4, y: 0.8, fov: 42 }, near: { a: 168, d: 3.6, up: 1.1, y: 0.62, fov: 30 }, side: { a: -90, d: 3.6, up: 0.6, y: 0.62, fov: 30 }, left: { a: 90, d: 3.6, up: 0.6, y: 0.62, fov: 30 }, front: { a: -35, d: 3.6, up: 0.7, y: 0.62, fov: 30 }, tail: { a: 172, d: 2.3, up: 0.45, y: 0.42, fov: 30 } };
// Rides on until the bike is well in the air ('air') or until the shock is deepest after a real jump ('land').
const until = (when) => {
  const g = __game, S = g.stage, s = () => g.run.sim, o = () => g.hero._out; let n = 0, air = 0, top = 0, low, k = 0; const step = () => { g.tick(1 / 60, 1 / 60); n++; }; S.render = () => {}; window.VIEW = null;
  if (when === 'air') while (n < 5400 && (s().grounded || s().airTime < 0.3)) step();
  else { while (n < 5400 && (s().grounded || s().airTime < 0.45)) step(); while (n < 5400 && !s().grounded) { air = s().airTime; step(); } low = o().rear; while (k++ < 45 && !(top > low + 0.02 && o().rear < top - 0.0003)) { top = Math.max(top, o().rear); step(); } }
  S.render = R0; return `x ${s().x.toFixed(1)} state ${g.run.state} grounded ${s().grounded} air ${(when === 'air' ? s().airTime : air).toFixed(2)} s, travel rear ${(o().rear * 1000).toFixed(0)} mm (deepest ${(top * 1000).toFixed(0)}), front ${(o().front * 1000).toFixed(0)} mm, after ${(n / 60).toFixed(1)} s`;
};
const wear = (bk) => p.evaluate(async (bk) => { const g = __game, L = g.save.d.look, [id, paint] = bk.split(':'); L.bike = { ...L.bike, model: id, ...(paint ? { paint } : {}) }; await g.changeRider(); }, bk);
if (!off(O.garage)) {
  await p.evaluate(async () => { const g = __game; g.garage(); for (let i = 0; i < 400 && !(g.room?.on && !g._fd); i++) { g.calm(4); await new Promise((r) => setTimeout(r, 60)); if (i > 150 && !g._roomWait && !g.room) break; } }); console.log('workshop', await p.evaluate(() => !!__game.room?.on), at());
  for (const bk of bikes) {
    await wear(bk);
    for (const t of O.garage.split(',')) {
      const [view, angle, zoom] = t.split('@');
      await p.evaluate(async ({ view, angle, zoom }) => { const g = __game, q = g.room; document.querySelector('[data-a="main:bike"]')?.click(); /* as a player gets there: only so does the rider step aside (Game._bare) */ document.querySelector('[data-a="tab:bike"]')?.click(); document.querySelector(`[data-a="view:${view}"]`)?.click(); await new Promise((r) => setTimeout(r, 40)); g.calm(2); const put = () => { if (!angle) return; g.ga.turn = null; g.ga.a = +angle; g.ga.spin = 0; g.ga.v = 0; }; put(); if (zoom) g.ga.zoom = +zoom; g.calm(150); put(); g.calm(1); g.uiRoot.style.visibility = 'hidden'; if (q) { q.fresh(); for (const o of q.parts) o.visible = false; for (let i = 0; i < 9; i++) q._under(g.stage.renderer); for (const o of q.parts) o.visible = true; } g.tick(1e-4, 1e-4); g.tick(1e-4, 1e-4); }, { view, angle, zoom });
      await shot({ path: `${out}_${bk.replace(':', '-')}_${t.replaceAll('@', '-')}.png` });
    }
    console.log(bk, at());
  }
  await info('workshop');
}
if (!off(O.ride)) {
  await wear(bikes[0]); await p.evaluate(async (map) => { const g = __game; g.uiRoot.style.visibility = ''; if (g.state === 'garage') { g.leaveGarage(); for (let i = 0; i < 200 && (g.state === 'garage' || g._fd); i++) { g.calm(4); await new Promise((r) => setTimeout(r, 40)); } } g.play(map); }, O.ride);
  await p.waitForFunction('__game.state==="count"', null, { timeout: 200000 }); await p.addStyleTag({ content: '#ui{visibility:hidden!important}#view{visibility:visible!important}' }); console.log('ride', O.ride, at());
  await p.evaluate(async () => { const g = __game, { Autopilot } = await import('./src/game/autopilot.js'), bot = new Autopilot(g.run, { skill: 1, seed: 3 }), c0 = g._camera.bind(g); g.input.poll = () => bot.think(); g._camera = (dt) => { c0(dt); const w = window.VIEW; if (!w) return; const c = g.stage.camera, P = g.hero.pos, a = w.a * Math.PI / 180; c.fov = w.fov; c.aspect = innerWidth / innerHeight; c.updateProjectionMatrix(); c.position.set(P.x + Math.cos(a) * w.d, P.y - 0.62 + w.y + w.up, P.z - Math.sin(a) * w.d); c.up.set(0, 1, 0); c.lookAt(P.x, P.y - 0.62 + w.y, P.z); c.updateMatrixWorld(); }; });
  let first = true;
  for (const bk of bikes) {
    if (first) await p.evaluate((n) => { const g = __game, S = g.stage; S.render = () => {}; for (let i = 0; i < n; i++) g.tick(1 / 60, 1 / 60); S.render = R0; }, Math.round((+O.sec + 2.4) * 60));
    else await p.evaluate(async (bk) => { const g = __game, [id, paint] = bk.split(':'), L = g.save.d.look; L.bike = { ...L.bike, model: id, ...(paint ? { paint } : {}) }; const { Hero } = await import('./src/render/hero.js'), { dress } = await import('./src/render/gear.js'), { show } = await import('./src/render/lists.js'), h = await Hero.create(g.world, { bike: id, rider: L.rider }); await dress(h, g.save); if (g.run.state !== 'ready') h.look.idle = 0; /* (a new rider stands astride and waits: in the middle of a ride that was a picture nobody ever sees, foot in the road and saddle in his trousers) */ const o = g.hero; g.hero = h; h.detail = o.detail; show(h.group, h.detail || 'ride'); /* the lighter model of a ride, as the first one has it */ o.group.removeFromParent(); h.setVisible(true); }, bk);
    first = false;
    for (const when of (O.when || '-').split(',')) {
      if (when !== '-') console.log(bk, when, await p.evaluate(until, when));
      for (const v of ['game', ...O.views.split(',')]) { await p.evaluate((w) => { window.VIEW = w || null; const g = __game; g.tick(1e-4, 1e-4); g.tick(1e-4, 1e-4); }, V[v]); await shot({ path: `${out}_${O.ride}_${bk.replace(':', '-')}${when === '-' ? '' : '-' + when}_${v}.png` }); }
    }
    console.log(bk, at());
  }
  await info('ride');
}
await b.close(); process.exit(0);
