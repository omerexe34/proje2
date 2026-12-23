// The way of a player with the riders' heads: menu, garage (bare head where the rider is chosen), helmet tab, back, out, ride. Pictures and what is drawn at each step.
//   node tools/try/heads.mjs <out> [quality] [riders] [412x915x2]     (a small screen, 200x444x1, is ten times faster without a graphics chip)     or the job   heads high kaan,defne,baran,deniz
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs'; const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright');
const [out, q = 'high', who = 'kaan,defne,baran,deniz', size = '412x915x2'] = process.argv.slice(2), R = who.split(','), [w, h, dpr] = size.split('x').map(Number);
const { port } = await startServer(0), b = await chromium.launch(), p = await (await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: dpr, hasTouch: true, isMobile: true })).newPage(); p.setDefaultTimeout(300000);
p.on('pageerror', (e) => console.log('ERR', e.message, e.stack?.split('\n').slice(1, 3).join(' '))); p.on('console', (m) => { const t = m.text(); if ((m.type() === 'error' || m.type() === 'warning') && !/GPU stall|GL Driver|swiftshader/i.test(t)) console.log('CON', t.slice(0, 220)); });
await p.addInitScript(([s, q]) => { if (!localStorage.getItem('dik-inis-v1')) localStorage.setItem('dik-inis-v1', JSON.stringify(s)); }, [{ level: 'balat', quality: q, settings: { quality: q }, look: { rider: R[0] } }, q]);
await p.goto(`http://127.0.0.1:${port}/index.html?level=balat`); await p.waitForFunction('window.__game?.state==="menu"'); await p.evaluate(() => { __game.stage.auto = false; });
const T0 = Date.now(), note = async (n) => console.log(((Date.now() - T0) / 1000).toFixed(0).padStart(4), n, JSON.stringify(await p.evaluate(() => { const g = __game, r = g.hero.rig.root, L = []; r.traverse((o) => { if (o.isMesh && o.visible) L.push(o.name); }); return { state: g.state, bare: !!g.save.bare, face: g.hero.face?.meshes.map((m) => m.name).join(' '), gear: (g.hero._gear || []).length, calls: g.stage.renderer?.info?.render?.calls, eyes: g.hero.face?.eyes.length, moods: g.hero.face?.moods.map((x) => +x.toFixed(2)) }; })));
const shot = (n) => p.screenshot({ path: `${out}_${n}.jpg`, type: 'jpeg', quality: 88 }), calm = async () => { await p.waitForFunction('!__game.busy && !__game._fd'); await p.waitForTimeout(700); };
await calm(); await shot('0menu'); await note('menu');
await p.evaluate(() => { __game.garage(); }); await p.waitForFunction('__game.state==="garage" && __game.room?.on && !__game._fd && !__game.busy'); await p.waitForTimeout(900); await shot('1garage'); await note('garage');
for (const r of R.slice(1)) { await p.evaluate(async (r) => { const g = __game; g.save.d.look.rider = r; await g.changeRider(); }, r); await calm(); await shot('1garage_' + r); await note(r); }
await p.evaluate(async (r) => { const g = __game; g.save.d.look.rider = r; await g.changeRider(); }, R[0]); await calm();
await p.evaluate(async () => { __game.garageFocus('helmet'); await __game._wait; }); await calm(); await shot('2helmet'); await note('tab helmet');
await p.evaluate(async () => { __game.garageFocus('rider'); await __game._wait; }); await calm(); await note('tab rider');
await p.evaluate(async () => { __game.garageFocus('bike'); await __game._wait; }); await calm(); await note('tab bike');
await p.evaluate(async () => { __game.garageFocus('rider'); await __game._wait; }); await calm();
await p.evaluate(() => __game.leaveGarage(true)); await p.waitForFunction('__game.state!=="garage" && __game.state!=="menu" && !__game.busy'); await p.waitForTimeout(1500); await note('ride'); await shot('3ready');
await p.keyboard.down('ArrowUp'); await p.waitForTimeout(6000); await shot('4ride'); await note('ride +6 s'); await p.keyboard.up('ArrowUp');
await b.close(); process.exit(0);
