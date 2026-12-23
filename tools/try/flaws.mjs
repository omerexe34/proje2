// Looks for flaws of the models along a whole ride, as the player would see them: holes (one sees the inside of something, a back face) and surfaces that flicker because two lie in the same place.
//   node tools/try/flaws.mjs <trail> [metres between two looks=4] [quality=medium] [way=race]      → list in the log, crops of the worst places in tmp/made/ (left as it is, right with the marks)
// How: every draw call of the page goes through a small hook. For the holes it draws a second time only what the graphics chip throws away as "back", in pure black: where that can be seen there is a hole.
// For the flicker the camera moves by a third of a millimetre: a surface that then looks quite different fights with another one. Which model it is, tells the number of the draw call, painted bit by bit.
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs'; import fs from 'node:fs'; const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright');
const [map, step = '4', q = 'medium', way = 'race'] = process.argv.slice(2); fs.mkdirSync('tmp/made', { recursive: true }); setTimeout(() => { console.log('TIMEOUT'); process.exit(1); }, 5400000);
const { port } = await startServer(0), b = await chromium.launch(), p = await (await b.newContext({ viewport: { width: 412, height: 915 }, deviceScaleFactor: 1, hasTouch: true, isMobile: true })).newPage(); p.setDefaultTimeout(1200000); p.on('pageerror', (e) => console.log('ERR', e.message, e.stack?.split('\n')[1]));
await p.addInitScript(([q, way]) => {
  localStorage.setItem('dik-inis-v1', JSON.stringify({ modes: { pick: way }, set: { quality: q, ctl: 2 }, taught: Object.fromEntries(['steer', 'jump', 'flipB', 'flipF', 'trick', 'crazy', 'fast', 'brake', 'transfer', 'manual', 'dayi'].map((k) => [k, 9])) }));
  const get = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (t, ...a) {
    const gl = get.call(this, t, ...a); if (!gl || !/webgl/.test(t) || gl.hooked || this.width < 40) return gl; gl.hooked = true;
    const T = window.HOOK = { gl, mode: '', only: null, n: 0, who: [], cur: '', cull: false, blend: false, mask: true, face: gl.BACK, fb: null, bf: [gl.ONE, gl.ZERO, gl.ONE, gl.ZERO] }, old = {}, keep = (k, f) => { const o = old[k] = gl[k].bind(gl); gl[k] = (...a) => { f(...a); return o(...a); }; };
    keep('enable', (c) => { if (c === gl.CULL_FACE) T.cull = true; else if (c === gl.BLEND) T.blend = true; }); keep('disable', (c) => { if (c === gl.CULL_FACE) T.cull = false; else if (c === gl.BLEND) T.blend = false; }); keep('depthMask', (v) => { T.mask = v; }); keep('cullFace', (v) => { T.face = v; });
    keep('bindFramebuffer', (t, f) => { if (t !== gl.READ_FRAMEBUFFER) T.fb = f; }); keep('blendFunc', (s, d) => { T.bf = [s, d, s, d]; }); keep('blendFuncSeparate', (...v) => { T.bf = v; });
    keep('depthFunc', (f) => { T.df = f; }); keep('polygonOffset', (...v) => { T.po = v; }); T.df = gl.LEQUAL; T.po = [0, 0];
    // (a flag has a front and a back in the same place: the back is pushed away a little, so that it does not count as a hole)
    const behind = (draw) => { const on = gl.isEnabled(gl.POLYGON_OFFSET_FILL); old.cullFace(T.face === gl.BACK ? gl.FRONT : gl.BACK); old.depthFunc(gl.LESS); old.enable(gl.POLYGON_OFFSET_FILL); old.polygonOffset(T.po[0] + 1.5, T.po[1] + 8); black(draw); old.cullFace(T.face); old.depthFunc(T.df); if (!on) old.disable(gl.POLYGON_OFFSET_FILL); old.polygonOffset(...T.po); };
    const black = (draw) => { old.enable(gl.BLEND); old.blendFuncSeparate(gl.ZERO, gl.ZERO, gl.ZERO, gl.ZERO); draw(); if (!T.blend) old.disable(gl.BLEND); old.blendFuncSeparate(...T.bf); };
    for (const k of ['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced']) { const f = gl[k].bind(gl); gl[k] = (...a) => {
      if (!T.mode || T.fb) return f(...a); const i = T.n++, on = !T.only || T.only(i); T.who[i] = T.cur;
      if (T.mode === 'who') return on ? black(() => f(...a)) : f(...a);
      f(...a); if (on && T.cull && T.mask) behind(() => f(...a));
    }; } return gl;
  };
}, [q, way]);
await p.goto(`http://127.0.0.1:${port}/index.html?level=${map}`); await p.waitForFunction('window.__game?.state==="menu"'); await p.evaluate((m) => { const g = __game; g.unlocked = () => true; g.stage.auto = false; g.frame = () => {}; g.play(m); }, map); await p.waitForFunction('__game.state==="count"');
await p.evaluate(async () => {
  const g = __game, { Autopilot } = await import('./src/game/autopilot.js'), bot = new Autopilot(g.run, { skill: 1, seed: 3 }), T = HOOK, gl = T.gl, R = g.stage.renderer, C = g.stage.camera; g.input.poll = () => bot.think(); g.run.sim.crash = () => {};
  const rbd = R.renderBufferDirect; R.renderBufferDirect = (cam, sc, geo, mat, o, grp) => { let n = o.name, u = o.parent; for (; u && (n.match(/\//g) || []).length < 2 && u.parent; u = u.parent) if (u.name) n = u.name + '/' + n; T.cur = (n || o.type) + (mat.name ? ` (${mat.name})` : ''); rbd(cam, sc, geo, mat, o, grp); };
  const W = R.domElement.width, H = R.domElement.height, shot = (mode, only = null) => { T.mode = mode; T.only = only; T.n = 0; g.stage.render(g.world.scene, 0, g.world.sun); T.mode = ''; const a = new Uint8Array(W * H * 4); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, a); return a; }, dark = (a, i) => !a[i] && !a[i + 1] && !a[i + 2];
  // whose is every marked pixel? The numbers of the draw calls, bit by bit
  const names = (mode, L) => { const id = new Uint16Array(L.length), B = []; for (let b = 0; b < 8; b++) { const s = shot(mode, (i) => (i >> b) & 1); L.forEach((i, k) => { if (dark(s, i * 4)) id[k] |= 1 << b; }); } const m = new Map(); L.forEach((i, k) => { const n = T.who[id[k]] || '?', e = m.get(n) || m.set(n, { n: 0, x: 0, y: 0 }).get(n); e.n++; e.x += i % W; e.y += H - 1 - Math.floor(i / W); }); return [...m].map(([who, e]) => ({ who, n: e.n, at: [Math.round(e.x / e.n), Math.round(e.y / e.n)] })); };
  const crop = (a, L, at) => { const S = 150, x0 = Math.max(0, Math.min(W - S, at[0] - S / 2)) | 0, y0 = Math.max(0, Math.min(H - S, at[1] - S / 2)) | 0, c = document.createElement('canvas'), M = new Set(L); c.width = 2 * S + 4; c.height = S; const x = c.getContext('2d'), I = x.createImageData(c.width, S); for (let v = 0; v < S; v++) for (let u = 0; u < S; u++) { const i = (H - 1 - y0 - v) * W + x0 + u; for (const k of [0, 1]) { const o = (v * c.width + u + k * (S + 4)) * 4, m = k && M.has(i); I.data[o] = m ? 255 : a[i * 4]; I.data[o + 1] = m ? 0 : a[i * 4 + 1]; I.data[o + 2] = m ? 255 : a[i * 4 + 2]; I.data[o + 3] = 255; } } x.putImageData(I, 0, 0); return c.toDataURL(); };
  window.look = (x) => {
    const r = g.stage.render; g.stage.render = () => {}; let n = 0; while (g.run.sim.x < x && g.state !== 'finish' && n++ < 4000) g.tick(1 / 60, 1 / 60); g.stage.render = r; if (g.state === 'finish' || g.state === 'results') return null; g.stage.fx.flash = 0; g.fx.reset?.(); if (g.stage.rear) g.stage.rear.on = false; if (g.world.rain?.mesh) g.world.rain.mesh.visible = false; shot('');
    const out = [], a = shot(''), h = shot('back'), L = []; for (let i = 0; i < W * H; i++) if (dark(h, i * 4) && !dark(a, i * 4)) L.push(i);
    if (L.length > 10) for (const e of names('back', L)) if (e.n > 10) out.push({ kind: 'hole', ...e, pic: crop(a, L, e.at) });
    C.position.x += 0.0003; C.position.y += 0.0002; C.updateMatrixWorld(); const s = shot(''); C.position.x -= 0.0003; C.position.y -= 0.0002; C.updateMatrixWorld(); const F = [], K = 6; for (let v = 0; v + K <= H; v += K) for (let u = 0; u + K <= W; u += K) { let c = 0; for (let j = 0; j < K; j++) for (let i = 0; i < K; i++) { const o = ((v + j) * W + u + i) * 4; if (Math.max(Math.abs(a[o] - s[o]), Math.abs(a[o + 1] - s[o + 1]), Math.abs(a[o + 2] - s[o + 2])) > 26) c++; } if (c >= 12) for (let j = 0; j < K; j++) for (let i = 0; i < K; i++) F.push((v + j) * W + u + i); }
    if (F.length) for (const e of names('who', F)) if (e.n > 20) out.push({ kind: 'flicker', ...e, pic: crop(a, F, e.at) }); return { x: g.run.sim.x, out };
  };
});
const all = new Map(); let looks = 0; for (let x = 4; ; x += +step) { const r = await p.evaluate((x) => look(x), x); if (!r) break; looks++; for (const o of r.out) { const k = o.kind + ' ' + o.who, e = all.get(k) || all.set(k, { kind: o.kind, who: o.who, seen: [], most: 0 }).get(k); e.seen.push([Math.round(r.x), o.n]); if (o.n > e.most) { e.most = o.n; e.x = r.x; e.at = o.at; e.pic = o.pic; } } }
const L = [...all.values()].sort((a, c) => c.most * c.seen.length ** 0.5 - a.most * a.seen.length ** 0.5); console.log(`${map}: ${looks} looks, ${L.filter((e) => e.kind === 'hole').length} models with holes, ${L.filter((e) => e.kind === 'flicker').length} that flicker`);
L.forEach((e, i) => { const f = `${map}_${e.kind}_${i}.png`; if (i < 60) fs.writeFileSync('tmp/made/' + f, Buffer.from(e.pic.split(',')[1], 'base64')); console.log(`${String(i).padStart(3)} ${e.kind.padEnd(8)} ${e.who}  most ${e.most} px at x ${e.x.toFixed(0)} (${e.at}), ${e.seen.length}×: ${e.seen.slice(0, 8).map((s) => s.join(':')).join(' ')}`); });
process.exit(0);
