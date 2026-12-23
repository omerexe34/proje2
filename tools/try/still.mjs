// Is everything drawn where it belongs although three.js no longer goes through all parts of the rider and of the folk (hero.js _once, folk.js)? After every picture the places of all parts are
// worked out once more in full and compared, in a ride, in a fall and afterwards, with somebody behind him. The list of things in view, asked for every second picture, is compared too.
//   node tools/try/still.mjs <trail> [rider] [way] [pictures]
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs'; const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright');
const [map = 'balat', rider = 'defne', way = 'chase', N = '1500'] = process.argv.slice(2); setTimeout(() => { console.log('TIMEOUT'); process.exit(1); }, 240000);
const { port } = await startServer(0), b = await chromium.launch(), p = await (await b.newContext({ viewport: { width: 412, height: 915 }, deviceScaleFactor: 0.25, hasTouch: true, isMobile: true })).newPage(); p.setDefaultTimeout(230000); let bad = 0; p.on('pageerror', (e) => { bad++; console.log('ERR', e.message); });
await p.addInitScript((s) => localStorage.setItem('dik-inis-v1', JSON.stringify(s)), { level: map, look: { rider }, modes: { pick: way, foe: 0, opt: { hazards: true, hunts: true }, best: {} }, set: { quality: 'medium', ctl: 2 }, taught: Object.fromEntries(['steer', 'jump', 'flipB', 'flipF', 'trick', 'crazy', 'fast', 'brake', 'transfer', 'manual', 'dayi'].map((k) => [k, 9])) });
await p.goto(`http://127.0.0.1:${port}/index.html?level=${map}`); await p.waitForFunction('window.__game?.state==="menu"');
const o = await p.evaluate(async ({ map, N }) => {
  const g = __game; g.stage.auto = false; g.frame = () => {}; g.unlocked = () => true; g.play(map); for (let i = 0; i < 900 && g.run?.state !== 'ride'; i++) { g.tick(1 / 60, 1 / 60); await new Promise((r) => setTimeout(r, 12)); }
  const T = await import('three'), { Autopilot } = await import('./src/game/autopilot.js'), bot = new Autopilot(g.run, { skill: 1, seed: 3 }); g.input.poll = () => bot.think(); const P = T.Object3D.prototype, walk = P.updateMatrixWorld, R = g.stage.renderer, draw = R.render.bind(R), now = [], out = { pictures: 0, states: {}, most: 0, who: '', folk: 0, late: 0, seen: 0 };
  R.render = (sc, cam) => { if (sc.isScene) sc.updateMatrixWorld(); if (cam.parent === null) cam.updateMatrixWorld(); if (sc === g.world.scene) now.push(1); };      // the real order of things without the time of the chip
  const parts = () => { const L = []; g.hero.group.traverse((q) => L.push(q)); const F = g.folk?.group; if (F) for (const c of F.children) if (c.visible) c.traverse((q) => L.push(q)); return L; };
  for (let i = 0; i < N; i++) {
    if (i === Math.round(N * 0.45)) g.run.sim.crash('nose'); g.tick(1 / 60, 1 / 60); if (i % 40 === 0) await new Promise((r) => setTimeout(r, 0)); if (!now.length) continue; now.length = 0; out.pictures++; const s = `${g.run.state}${g.run.crashT > 0 ? ' fall' : ''}`; out.states[s] = (out.states[s] || 0) + 1;
    if (g.folk?.group.children.some((c) => c.visible && c.name !== 'Terlik')) out.folk++; const L = parts(), was = L.map((q) => q.matrixWorld.elements.slice()); walk.call(g.hero.group, true); if (g.folk) for (const c of g.folk.group.children) if (c.visible) walk.call(c, true);
    L.forEach((q, k) => { const e = q.matrixWorld.elements; for (let j = 0; j < 16; j++) { const d = Math.abs(e[j] - was[k][j]); if (d > out.most) { out.most = d; out.who = `${q.name || q.type} in ${s} at picture ${i}`; } } });
    // things in view: what a full question answers beyond what is shown now
    const W = g.world, B = W.placer.batches, n0 = B.map((q) => (q.n || 0)); W.sight(W.placer); W._was.n = 1; B.forEach((q, k) => { out.seen += q.n || 0; out.late += Math.max(0, (q.n || 0) - n0[k]); });
  }
  R.render = draw; return out;
}, { map, N: +N });
console.log(`${map} ${rider} ${way}: ${o.pictures} pictures`, JSON.stringify(o.states), `with somebody of the folk ${o.folk}; farthest from its place ${o.most.toExponential(1)} m (${o.who}); things that came one picture late ${(100 * o.late / Math.max(1, o.seen)).toFixed(2)} %`);
if (o.most > 1e-4 || !o.pictures || bad) { console.log('WRONG'); process.exit(1); } console.log('all parts in their places'); await b.close(); process.exit(0);
