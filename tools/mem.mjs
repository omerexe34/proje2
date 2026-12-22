// Memory on the graphics chip, triangles and draw calls of every map, and a test for leaks. Everything that goes to WebGL is counted, packed pictures too.
//   node tools/mem.mjs [all|balat,uludag] [q=medium] [leak=1: after four riders and all equipment the first look may need at most 5 % more] [pack=0: a device that cannot pack pictures]
import { createRequire } from 'node:module'; import { startServer } from './serve.mjs';
const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'), [what = 'all', ...rest] = process.argv.slice(2), a = Object.fromEntries(rest.map((v) => v.split('='))), q = a.q || 'medium', maps = what === 'all' ? ['balat', 'galata', 'mardin', 'liman', 'uludag'] : what.split(',');
const hook = () => {
  const P = WebGL2RenderingContext.prototype, B = new Map(), sum = (k) => { let s = 0; for (const v of B.values()) if (v.k === k) s += v.b; return +(s / 1048576).toFixed(1); }; window.__mem = () => ({ pictures: sum('t'), points: sum('b'), screens: sum('r') });
  const at = {}, on = {}; let unit = 0, rb = null; const o = (n, f) => { const g = P[n]; P[n] = function (...a) { const r = window.__nodraw && n.startsWith('draw') ? undefined : g.apply(this, a); f?.(a); return r; }; }, face = (t) => (t >= 0x8515 && t <= 0x851A ? 0x8513 : t);
  const per = { 0x881A: 8, 0x8814: 16, 0x81A5: 2, 0x8229: 1, 0x822B: 2, 0x8D94: 2, 0x8D70: 16, 0x9274: .5, 0x9275: .5, 0x9278: 1, 0x9279: 1, 0x9272: 1, 0x8057: 2, 0x8056: 2 }, set = (t, w, h, f, mips) => { const x = at[unit + ':' + face(t)]; if (x) B.set(x, { k: 't', b: w * h * (per[f] || 4) * (mips ? 4 / 3 : 1) * (face(t) === 0x8513 ? 6 : 1) }); };
  o('activeTexture', (a) => { unit = a[0]; }); o('bindTexture', (a) => { at[unit + ':' + a[0]] = a[1]; }); o('texStorage2D', (a) => set(a[0], a[3], a[4], a[2], a[1] > 1)); o('texImage2D', (a) => { if (a[1]) return; if (a.length >= 9) set(a[0], a[3], a[4], a[2]); else set(a[0], a[5].naturalWidth || a[5].width, a[5].naturalHeight || a[5].height, a[2]); });
  o('deleteTexture', (a) => B.delete(a[0])); o('bindBuffer', (a) => { on[a[0]] = a[1]; }); o('bufferData', (a) => { const x = on[a[0]]; if (x) B.set(x, { k: 'b', b: typeof a[1] === 'number' ? a[1] : a[1].byteLength }); }); o('deleteBuffer', (a) => B.delete(a[0]));
  o('bindRenderbuffer', (a) => { rb = a[1]; }); o('renderbufferStorageMultisample', (a) => B.set(rb, { k: 'r', b: a[3] * a[4] * 4 * a[1] })); o('renderbufferStorage', (a) => B.set(rb, { k: 'r', b: a[2] * a[3] * 4 })); o('deleteRenderbuffer', (a) => B.delete(a[0])); for (const n of ['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced']) o(n);
};
const { server, port } = await startServer(0), b = await chromium.launch(), c = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true }), p = await c.newPage(); let bad = 0; p.on('pageerror', (e) => { bad++; console.log('[pageerror]', e.message); });
await p.addInitScript((q) => localStorage.setItem('dik-inis-v1', JSON.stringify({ set: { quality: q } })), q); await p.addInitScript(hook);
for (const lv of maps) {
  await p.goto(`http://127.0.0.1:${port}/index.html?level=${lv}${a.pack === '0' ? '' : '&pack=1'}`); await p.waitForFunction('window.__game?.state==="menu"', null, { timeout: 300000 });
  const r = await p.evaluate(async () => {
    const g = __game, T = g.stage; T.auto = false; g.frame = () => {}; window.__nodraw = true; await g._fits; const load = __mem(), tri = [], call = []; g.newRun(true); g.start(); g.state = "ride"; g.run.go(); /* the camera of the ride, not of the menu */ const draw = T.render.bind(T);
    for (let n = 0; g.state === 'ride' && n < 9000; n++) { T.render = n % 12 ? () => {} : draw; g.tick(1 / 60, 1 / 60); if (n % 12 === 0) { tri.push(T.drawInfo.tris); call.push(T.drawInfo.calls); } } T.render = draw; const m = (L) => Math.round(L.reduce((x, y) => x + y, 0) / L.length); g.quit();
    return { loaded: load, ride: __mem(), packed: T.pics.packs, triangles: [m(tri), Math.max(...tri)], calls: [m(call), Math.max(...call)], failed: !!g.failed };
  }); console.log(lv, q, JSON.stringify(r)); if (r.failed) bad++;
}
if (a.leak) {
  const r = await p.evaluate(async () => {
    const g = __game, S = await import('/src/game/garage.js'), save = g.save, idle = async () => { await g._wait; await g._fits; while (g.busy) await new Promise((r) => setTimeout(r, 20)); await g.stage.pics.line; g.tick(1 / 60, 1 / 60); }, mb = () => { const m = __mem(); return +(m.pictures + m.points).toFixed(1); }, first = JSON.parse(JSON.stringify(save.d.look)), log = [];
    g.garage(); await idle(); log.push(['start', mb()]); for (const r of S.READY.riders) { save.d.look.rider = r; await g.changeRider(); await idle(); log.push([r, mb()]); const L = save.d.look.riders[r] = {}; for (const s of S.SLOTS) { for (const it of s.items || []) { L[s.id] = [it.id, 'gece']; await g.dress(); g.tick(1 / 60, 1 / 60); } await idle(); } log.push([r + ' all', mb()]); }
    save.d.look = first; await g.changeRider(); await g.dress(); await idle(); log.push(['first look again', mb()]); return log;
  }); console.log(JSON.stringify(r)); const k = r.at(-1)[1] / r[0][1]; console.log(`leak test: ${((k - 1) * 100).toFixed(1)} % ${k <= 1.05 ? 'ok' : 'TOO MUCH'}`); if (k > 1.05) bad++;
}
await b.close(); server.close(); process.exit(bad ? 1 : 0);
