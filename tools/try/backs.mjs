// Does a ride ever show the inside of a model? The game draws no back of a face: where one stands free, one looks through the model. through.py asks this of every model alone, without the ground it stands in;
// here the whole trail is there: at every place of a ride all that is really drawn is drawn once more in front faces only, and then the back faces over it. What of them is left to see, the player sees as a hole.
//   node tools/try/backs.mjs <trail>[,<trail>] [step=6] [from=0] [to=99999] [min=30: points of the screen (412 wide)] [rider=kaan] [bike=dh] [quality=medium] [list=40]
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs'; const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright');
const named = (k, d) => process.argv.find((v) => v.startsWith(k + '='))?.slice(k.length + 1) ?? d, maps = process.argv[2].split(','), o = { step: +named('step', 6), from: +named('from', 0), to: +named('to', 99999), min: +named('min', 30) }, list = +named('list', 40), rider = named('rider', 'kaan'), bike = named('bike', 'dh'), quality = named('quality', 'medium');
const { port } = await startServer(0), b = await chromium.launch(); let bad = 0;
for (const map of maps) {
  const p = await (await b.newContext({ viewport: { width: 412, height: 915 }, deviceScaleFactor: 0.25, hasTouch: true, isMobile: true })).newPage(); p.on('pageerror', (e) => console.log('ERR', e.message)); p.setDefaultTimeout(1500000);
  await p.addInitScript(([r, k, q]) => localStorage.setItem('dik-inis-v1', JSON.stringify({ look: { rider: r, riders: { [r]: {} }, bike: { model: k } }, set: { quality: q }, taught: Object.fromEntries(['steer', 'jump', 'flipB', 'flipF', 'trick', 'crazy', 'fast', 'brake', 'transfer', 'manual', 'dayi'].map((k) => [k, 9])) })), [rider, bike, quality]);
  await p.goto(`http://127.0.0.1:${port}/index.html?level=${map}`); await p.waitForFunction('window.__game?.state==="menu"'); await p.evaluate((m) => { const g = __game; g.stage.auto = false; g.frame = () => {}; g.play(m); }, map); await p.waitForFunction('__game.state==="count"');
  const R = await p.evaluate(async (o) => {
    const THREE = await import('three'), g = __game, S = g.stage, { Autopilot } = await import('./src/game/autopilot.js'), bot = new Autopilot(g.run, { skill: 1, seed: 3 }), R0 = S.render, r = S.renderer, W = 412, H = 915; let A; g.input.poll = () => bot.think();
    const rt = new THREE.WebGLRenderTarget(W, H, { depthBuffer: true, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }), mats = new Map(), ids = [], px = new Uint8Array(W * H * 4), out = [];
    const mat = (inst, side, id) => { const k = `${inst}|${side}|${id}`; let m = mats.get(k); if (!m) mats.set(k, m = new THREE.ShaderMaterial({ side, vertexShader: inst ? 'attribute vec4 iA, iB, iC; void main() { vec4 p = vec4( position, 1.0 ); gl_Position = projectionMatrix * viewMatrix * vec4( dot( iA, p ), dot( iB, p ), dot( iC, p ), 1.0 ); }' : 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 ); }', fragmentShader: `void main() { gl_FragColor = vec4( ${(id % 256 / 255).toFixed(6)}, ${((id >> 8) / 255).toFixed(6)}, 0.0, 1.0 ); }`, blending: THREE.NoBlending })); return m; };
    const look = () => {      // [name, points, where] of every model whose inside is seen from here
      const scene = A[0], C = S.camera, L = []; scene.traverseVisible((m) => { if (m.isMesh && m.geometry.attributes.position && !m.isSkinnedMesh) L.push(m); }); const keep = L.map((m) => [m, m.material, m.visible]), bg = scene.background; scene.background = null;
      const solid = (m) => !m.transparent && m.depthWrite !== false && !/^(sky|skyline|shadow)/.test(m.name || ''), cut = (m) => !!(m.defines && (m.defines.CUT || m.defines.ALPHA)) || m.alphaTest > 0 || m.side !== THREE.FrontSide;
      for (const [m, q] of keep) { const a = Array.isArray(q) ? q[0] : q; if (solid(a) && !cut(a)) m.material = mat(!!m.geometry.attributes.iA, THREE.FrontSide, 0); else m.visible = false; }
      const auto = r.autoClear, cc = r.getClearColor(new THREE.Color()).clone(), ca = r.getClearAlpha(); r.setRenderTarget(rt); r.setClearColor(0, 1); r.autoClear = true; r.render(scene, C); r.autoClear = false;
      for (const [m] of keep) { if (!m.visible) continue; if (!m.geometry.attributes.iA) { m.visible = false; continue; } let i = ids.indexOf(m.name); if (i < 0) i = ids.push(m.name) - 1; m.material = mat(true, THREE.BackSide, i + 1); }
      r.render(scene, C); r.readRenderTargetPixels(rt, 0, 0, W, H, px); for (const [m, q, v] of keep) { m.material = q; m.visible = v; } scene.background = bg; r.autoClear = auto; r.setClearColor(cc, ca); r.setRenderTarget(null); S.quick?.fresh?.();
      const N = new Map(), at = (x, y) => px[(y * W + x) * 4] + 256 * px[(y * W + x) * 4 + 1]; for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = at(x, y); if (!i || at(x - 1, y) !== i || at(x + 1, y) !== i || at(x, y - 1) !== i || at(x, y + 1) !== i) continue; const e = N.get(i) || N.set(i, [0, 0, 0]).get(i); e[0]++; e[1] += x; e[2] += H - 1 - y; }
      return [...N].map(([i, e]) => [ids[i - 1], e[0], Math.round(e[1] / e[0] * 2), Math.round(e[2] / e[0] * 2)]);
    };
    let X = o.from, n = 0; const end = Math.min(o.to, g.run.track.finishX - 1);
    while (g.run.sim.x < end && n++ < 40000) { S.render = () => {}; g.tick(1 / 60, 1 / 60); if (g.run.sim.x < X) continue; S.render = (...a) => { A = a; R0.apply(S, a); }; g.tick(1e-3, 1e-3); X = g.run.sim.x + o.step; for (const [m, c, u, v] of look()) if (c >= o.min) out.push([m, c, Math.round(g.run.sim.x), u, v]); }
    return { out, at: Math.round(g.run.sim.x) };
  }, o);
  const M = new Map(); for (const [m, c, x, u, v] of R.out) { const e = M.get(m) || M.set(m, { n: 0, c: 0 }).get(m); e.n++; if (c > e.c) Object.assign(e, { c, x, u, v }); e.xs = [...(e.xs || []), x]; }
  console.log(`${map}: ridden to ${R.at} m, ${M.size} models show their inside`); bad += M.size; for (const [m, e] of [...M].sort((a, b) => b[1].c - a[1].c).slice(0, list)) console.log(`   ${m}: ${e.c} points at ${e.x} m, place in the picture ${e.u},${e.v}; at ${e.n} places: ${e.xs.slice(0, 14).join(' ')}${e.xs.length > 14 ? ' …' : ''}`);
}
await b.close(); process.exit(0);
