// From where is every model really seen? A robot rides the trail (nothing is drawn), and for every copy of every model it is noted where the camera stood, as the model sees it.
//   node tools/seen.mjs <trail>            → tmp/made/seen_<trail>.json: model → places of the eye [x, y, z] in the space of the bakery (x along the street, −y towards the street, z up)
//   node tools/seen.mjs join <files …>     → tools/bake/seen.json, all trails together. tools/bake/bake.py keeps every face that can be seen from one of these places
import fs from 'node:fs'; const [what, ...rest] = process.argv.slice(2), OUT = 'tools/bake/seen.json', MOST = 72;
// The most different ones out of many places: always the one that is furthest (as a direction, and a little as a distance) from those that are chosen already
const choose = (L, most) => { if (L.length <= most) return L; const D = L.map(([x, y, z, c]) => { const v = [x - c[0], y - c[1], z - c[2]], d = Math.hypot(...v) || 1; return [v[0] / d, v[1] / d, v[2] / d, Math.log2(Math.max(2, d)) * 0.12]; }), far = D.map(() => 1e9), out = []; let at = 0; while (out.length < most) { out.push(L[at]); let k = 0; for (let i = 0; i < D.length; i++) { const q = D[i], p = D[at], d = (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2 + (q[3] - p[3]) ** 2; if (d < far[i]) far[i] = d; if (far[i] > far[k]) k = i; } if (far[k] < 1e-4) break; at = k; } return out; };
if (what === 'join') {
  const all = {}, old = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT)) : {}, trails = { ...old.trails }; for (const f of rest) { const j = JSON.parse(fs.readFileSync(f)); trails[j.trail] = j.models; }
  for (const M of Object.values(trails)) for (const [k, e] of Object.entries(M)) { const a = all[k] || (all[k] = { c: e.c, at: [] }); for (const p of e.at) a.at.push([...p, e.c]); }
  // (what stands in the lane, turned any way: the camera comes from behind, looks down on it from close by, and sees it once more in the mirror)
  const LANE = /^(crate_(orange|tomato|lemon)|hay_bale|planter_(geranium|lavender)|pot_[a-d]|tea_(sack|basket)|barrel|jar_\w+)$/, ring = (c) => { const o = []; for (let a = 0; a < 16; a++) for (const [d, z] of [[0.9, 2.6], [2, 2.7], [5, 3.1]]) o.push([c[0] + d * Math.cos(a * Math.PI / 8), c[1] + d * Math.sin(a * Math.PI / 8), z].map((v) => Math.round(v * 10) / 10)); return o; };
  const models = {}; for (const k of Object.keys(all).sort()) models[k] = [...choose(all[k].at, MOST).map((p) => p.slice(0, 3)), ...(LANE.test(k) ? ring(all[k].c) : [])]; fs.writeFileSync(OUT, '{"models":{\n' + Object.entries(models).map(([k, v]) => `${JSON.stringify(k)}:${JSON.stringify(v)}`).join(',\n') + '\n},"trails":{\n' + Object.entries(trails).sort().map(([t, M]) => `${JSON.stringify(t)}:${JSON.stringify(M)}`).join(',\n') + '\n}}\n'); console.log(Object.keys(trails).length, 'trails,', Object.keys(models).length, 'models,', (fs.statSync(OUT).size / 1024).toFixed(0), 'KB'); process.exit(0);
}
const { createRequire } = await import('node:module'), { startServer } = await import('./serve.mjs'), { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'), { server, port } = await startServer(0), b = await chromium.launch(), p = await b.newPage({ viewport: { width: 412, height: 915 } }); p.setDefaultTimeout(600000); p.on('pageerror', (e) => console.log('ERR', e.message));
await p.addInitScript(() => localStorage.setItem('dik-inis-v1', JSON.stringify({ set: { quality: 'low', cam: 'mid' }, taught: Object.fromEntries(['steer', 'jump', 'flipB', 'flipF', 'trick', 'crazy', 'fast', 'brake', 'transfer', 'manual', 'dayi'].map((k) => [k, 9])) })));
await p.goto(`http://127.0.0.1:${port}/index.html?level=${what}`); await p.waitForFunction('window.__game?.state==="menu"');
const r = await p.evaluate(async (map) => {
  const g = window.__game, { Autopilot } = await import('./src/game/autopilot.js'), { Vector3 } = await import('three'); g.unlocked = () => true; g.stage.auto = false; g.frame = () => {}; g.stage.render = () => {}; const E = [], C = g.stage.camera, f = new Vector3();
  const eye = (x, y, z, dx, dz, reach) => E.push([x, y, z, dx, dz, reach]), cam = () => { C.getWorldDirection(f); const d = Math.hypot(f.x, f.z) || 1; eye(C.position.x, C.position.y, C.position.z, f.x / d, f.z / d, 120); return d; };
  for (let i = 0; i < 30; i++) g.tick(1 / 30, 1 / 30); cam(); g.play(map); while (g.state !== 'count') await new Promise((k) => setTimeout(k, 50));
  // three rides: a good one, a slow one that jumps little, one that falls
  for (const [skill, seed, crash] of [[1, 1, false], [0.35, 5, false], [0.7, 9, true]]) {
    if (skill < 1) { g.restart(); for (let i = 0; i < 5; i++) g.tick(1 / 60, 1 / 60); } const bot = new Autopilot(g.run, { skill, seed }); g.input.poll = () => bot.think(); let last = -1e9, n = 0, fell = 0; if (!crash) g.run.sim.crash = () => {};
    while (n++ < 14000 && g.state !== 'results') { g.tick(1 / 60, 1 / 60); const S = g.run.sim, x = C.position.x; if (Math.abs(x - last) < 2.5 && !(g.state !== 'ride' && n % 12 === 0)) continue; last = x; const d = cam(), z = g.run.z || 0; if (skill < 1 && !crash) continue;
      if (g.state === 'ride') { eye(x - 0.9, C.position.y + 1.7, C.position.z, f.x / d, f.z / d, 120); eye(S.x - 1, S.y + 1.9, z, -1, 0, 60); eye(S.x + 5, g.run.track.top(S.x + 5) + 1.7, z + 0.8, -1, 0, 45); } }      // the camera set to "far"; the mirror; one that looks back at the rider
  }
  const out = {}, W = g.world, use = W.placer.lists; let copies = 0, seen = 0;
  for (const [M, L] of use) {
    const bins = new Map(), B = M.box, c = [(B.min.x + B.max.x) / 2, -(B.min.z + B.max.z) / 2, (B.min.y + B.max.y) / 2], r1 = (v) => Math.round(v * 10) / 10;
    for (const e of L) {
      copies++; const m = e.m, det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]), I = [(m[5] * m[10] - m[6] * m[9]) / det, (m[2] * m[9] - m[1] * m[10]) / det, (m[1] * m[6] - m[2] * m[5]) / det, (m[6] * m[8] - m[4] * m[10]) / det, (m[0] * m[10] - m[2] * m[8]) / det, (m[2] * m[4] - m[0] * m[6]) / det, (m[4] * m[9] - m[5] * m[8]) / det, (m[1] * m[8] - m[0] * m[9]) / det, (m[0] * m[5] - m[1] * m[4]) / det];
      const cx = (e.x0 + e.x1) / 2, rad = Math.max(e.zr, (e.x1 - e.x0) / 2); let any = false;
      for (const [x, y, z, dx, dz, reach] of E) {
        const vx = cx - x, vz = e.zc - z, d = Math.hypot(vx, vz); if (d - rad > reach) continue; if (d > rad + 0.5) { const a = Math.acos(Math.max(-1, Math.min(1, (vx * dx + vz * dz) / d))); if (a > 0.86 + Math.asin(Math.min(1, rad / d))) continue; }      // (49° to each side: a phone held across)
        const q = [x - m[3], y - m[7], z - m[11]], l = [I[0] * q[0] + I[1] * q[1] + I[2] * q[2], I[3] * q[0] + I[4] * q[1] + I[5] * q[2], I[6] * q[0] + I[7] * q[1] + I[8] * q[2]], k = [l[0], -l[2], l[1]]; any = true;
        const u = [k[0] - c[0], k[1] - c[1], k[2] - c[2]], D = Math.hypot(...u) || 1, key = `${Math.round(Math.atan2(u[1], u[0]) * 57.3 / 9)}|${Math.round(Math.asin(u[2] / D) * 57.3 / 5)}|${D < 14 ? 0 : D < 40 ? 1 : 2}`, old = bins.get(key); if (!old || D < old[1]) bins.set(key, [k.map(r1), D]);
      } if (any) seen++;
    } if (bins.size) out[M.name] = { n: L.length, c: c.map(r1), at: [...bins.values()].map((q) => q[0]) };
  } return { trail: map, eyes: E.length, copies, seen, models: out };
}, what);
for (const e of Object.values(r.models)) e.at = choose(e.at.map((q) => [...q, e.c]), MOST).map((q) => q.slice(0, 3)); fs.mkdirSync('tmp/made', { recursive: true }); fs.writeFileSync(`tmp/made/seen_${what}.json`, JSON.stringify({ trail: what, models: r.models })); console.log(what, r.eyes, 'places of the camera,', r.copies, 'copies,', r.seen, 'seen,', Object.keys(r.models).length, 'models'); await b.close(); server.close();
