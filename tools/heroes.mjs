// The large pictures of the trails for the first screen and the loading screen, taken in the real game: upright for phones, wide for everything else.
//   node tools/heroes.mjs [only=mardin,liman]      → assets/ui/hero/<id>.webp (1080 × 2160), <id>_w.webp (1920 × 1080) and <id>_s.webp (840 × 190, the strip in the list of trails)
//   node tools/heroes.mjs try=mardin at=120,260 yaw=150,215 [air= dist= pitch= trick= hold= fov= rider= bike= paint= w=360 h=720 shape=wide|strip]      → only small test pictures: tmp/hero/<id>_<x>_<yaw>.png
import { createRequire } from 'node:module'; import { startServer } from './serve.mjs'; import fs from 'node:fs';
const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'), a = Object.fromEntries(process.argv.slice(2).map((v) => v.split('=')));
// x: metres; air: height of the wheels above the ground; trick (several with a plus: flipb+super), hold: what the rider does and for how many sixtieths; yaw (0 = from the front, 90 = from the valley side, 180 = from behind), pitch, dist, fov: the camera;
// cx, cy: where the rider is on the picture. `wide` and `strip` override what is different there. The writing covers the lower half of the upright one, the left half of the wide one and the left third of the strip.
const D = { air: 1.7, trick: '', hold: 24, yaw: 200, pitch: 6, dist: 6.4, fov: 48, cx: 0.5, cy: 0.34, rider: 'kaan', bike: 'v', paint: 'fabrika', wide: { dist: 5.6, fov: 40, cx: 0.68, cy: 0.5 }, strip: { dist: 6.2, fov: 22, cx: 0.6, cy: 0.52, pitch: 4 } }, SHAPE = { '': [540, 1080], wide: [960, 540], strip: [420, 95] };
// All of them ride for one team on these pictures: asphalt, white and one orange red, the colours of the interface.
const KIT = {
  kaan: { helmet: ['yaris', 'kutup'], goggles: ['yaris', 'kutup'], jersey: ['a', 'fabrika'], pants: ['a', 'gece'], gloves: ['a', 'kor'], shoes: ['a', 'gece'], knee: ['hafif', 'gece'], chest: ['yaris', 'kor'] },
  defne: { helmet: ['hafif', 'kor'], goggles: ['hafif', 'kutup'], jersey: ['a', 'kutup'], pants: ['a', 'gece'], gloves: ['a', 'kutup'], shoes: ['a', 'gece'], knee: ['sert', 'gece'], elbow: ['hafif', 'gece'], chest: null },
  baran: { helmet: ['enduro', 'gece'], goggles: ['retro', 'kutup'], jersey: ['a', 'kutup'], pants: ['a', 'kor'], gloves: ['a', 'kor'], shoes: ['a', 'gece'], knee: ['hafif', 'gece'], chest: null, pack: null },
  deniz: { helmet: ['pist', 'kutup'], goggles: null, jersey: ['a', 'gece'], pants: ['a', 'kor'], gloves: ['a', 'kutup'], shoes: ['a', 'gece'], knee: ['hafif', 'gece'], chest: null, elbow: null },
};
const HERO = {
  balat: { x: 430, yaw: 150, trick: 'super', hold: 34 }, mardin: { x: 260, yaw: 240, trick: 'nohand', hold: 30, rider: 'defne', bike: 't' }, fener: { x: 149, yaw: 330, trick: 'super', hold: 36, rider: 'defne', bike: 'c' }, liman: { x: 430, yaw: 205, trick: 'flipb', hold: 26, rider: 'baran', bike: 'c' },
  uludag: { x: 330, yaw: 205, trick: 'table', hold: 30, rider: 'deniz', bike: 'dh' }, midyat: { x: 283, yaw: 155, trick: 'super', hold: 34, rider: 'baran' }, galata: { x: 520, yaw: 155, trick: 'flipb+nohand', hold: 30, bike: 't' }, tersane: { x: 455, yaw: 155, trick: 'whip', bike: 'dh' },
  sarialan: { x: 438, yaw: 205, trick: 'whip', rider: 'deniz', bike: 'c' }, karakoy: { x: 669, yaw: 155, trick: 'spin', hold: 20, rider: 'defne' },
};
const { server, port } = await startServer(0), b = await chromium.launch(), list = a.try ? [a.try] : Object.keys(HERO).filter((k) => !a.only || a.only.split(',').includes(k)); let bad = 0;
const nums = (s) => String(s).split(',').map(Number);
for (const id of list) {
  const base = { ...D, ...HERO[id], ...(a.shape ? { ...D[a.shape], ...HERO[id]?.[a.shape] } : {}) }, W = +(a.w || (a.shape ? SHAPE[a.shape][0] : a.try ? 360 : 540)), H = +(a.h || (a.shape ? SHAPE[a.shape][1] : a.try ? 720 : 1080)), p = await (await b.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: a.try ? 1 : 2 })).newPage(); p.setDefaultTimeout(180000);
  p.on('pageerror', (e) => { bad++; console.log('ERROR', id, e.message); }); for (const k of ['air', 'dist', 'pitch', 'hold', 'fov', 'cx', 'cy']) if (a[k]) base[k] = +a[k]; for (const k of ['trick', 'rider', 'bike', 'paint']) if (a[k]) base[k] = a[k];
  await p.addInitScript(([rider, q, riders, bike]) => localStorage.setItem('dik-inis-v1', JSON.stringify({ look: { rider, riders, bike }, set: { quality: q, view: 'behind' } })), [base.rider, a.q || (a.try ? 'high' : 'ultra'), KIT, { model: base.bike, paint: base.paint }]);
  await p.goto(`http://127.0.0.1:${port}/index.html?level=${id}`); await p.waitForFunction('window.__game?.state === "menu"', null, { timeout: 160000 }); await p.evaluate(() => { const g = __game; g.stage.auto = false; g.frame = () => {}; document.getElementById('ui').style.display = 'none'; });
  const take = (o) => p.evaluate((o) => {
    const g = __game, T = g.track, q = Math.PI / 180, W = innerWidth, H = innerHeight; g.newRun(true); g.demo = null; g.run.hand = g.run.free = true; g.run.go(); const S = g.run.sim, B = [S.ch, S.rd, S.rw, S.fw], idle = { x: 0, y: 0 }; S.reset(Math.max(T.startX, o.x - 11), 12); for (let k = 0; k < 24; k++) { g.run.update(1 / 60, idle); g.hero.update(g.run, 1 / 60); }
    // off the ground: lifted a little, thrown up, and the trick runs for as long as it was asked for
    if (o.air) { const up = o.air - (S.y - T.top(S.x)) + 0.55; for (const n of B) { n.y += up - 0.2; n.vy = 2.3; } S.step(1 / 60); for (let k = 0; k < o.hold; k++) { g.run.update(1 / 60, { ...idle, ...Object.fromEntries(o.trick.split('+').filter(Boolean).map((k) => [k, true])) }); g.hero.update(g.run, 1 / 60); } } else for (let k = 0; k < 20; k++) g.hero.update(g.run, 1 / 60);
    g.run.drain?.(); g.fx.reset(); const c = g.stage.camera, P = g.hero.pos, r = Math.cos(o.pitch * q) * o.dist; c.fov = o.fov; c.up.set(0, 1, 0); c.position.set(P.x + Math.cos(o.yaw * q) * r, Math.max(P.y + Math.sin(o.pitch * q) * o.dist, T.top(P.x + Math.cos(o.yaw * q) * r) + 0.35), P.z + Math.sin(o.yaw * q) * r); c.lookAt(P.x, P.y + 0.1, P.z); c.aspect = W / H; c.setViewOffset(W, H, (0.5 - o.cx) * W, (0.5 - o.cy) * H, W, H); c.updateMatrixWorld();
    g.pick.hide = true; for (let k = 0; k < 4; k++) { g.pick.update(0.016, g.run.taken, c.position.x); g.world.update(0.016, c, g._heroInfo()); g.folk?.update(0.016, g.run, c); g.stage.render(g.world.scene, 0.016, g.world.sun); } c.clearViewOffset(); return `x ${P.x.toFixed(0)}, ${(P.y - T.top(P.x)).toFixed(1)} m, ${g.run.tricks.cur || '-'}`;
  }, o);
  if (a.try) { fs.mkdirSync('tmp/hero', { recursive: true }); for (const x of nums(a.at || base.x)) for (const yaw of nums(a.yaw || base.yaw)) { const s = await take({ ...base, x, yaw }); await p.screenshot({ path: `tmp/hero/${id}_${x}_${yaw}.png` }); console.log(id, x, yaw, s); } }
  else for (const s of a.shape ? [a.shape] : Object.keys(SHAPE)) {
    if (s) { await p.setViewportSize({ width: SHAPE[s][0], height: SHAPE[s][1] }); await p.waitForTimeout(300); } await take(s ? { ...base, ...D[s], ...base[s] } : base); const png = (await p.screenshot()).toString('base64');
    const url = await p.evaluate(async (s) => { const i = new Image(); i.src = 'data:image/png;base64,' + s; await i.decode(); const c = document.createElement('canvas'); c.width = i.width; c.height = i.height; c.getContext('2d').drawImage(i, 0, 0); return c.toDataURL('image/webp', 0.78); }, png);
    const f = Buffer.from(url.split(',')[1], 'base64'), out = `assets/ui/hero/${id}${s ? '_' + s[0] : ''}.webp`; fs.mkdirSync('assets/ui/hero', { recursive: true }); fs.writeFileSync(out, f); console.log(out, (f.length / 1024).toFixed(0), 'KB');
  }
  await p.context().close();
}
await b.close(); server.close(); process.exit(bad ? 1 : 0);
