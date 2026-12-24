// Things of a trail that stand in the same place: two houses, a wall and a lamp, a tree and a crate. Two walls in one plane flicker as stripes while riding.
//   node tools/try/twice.mjs <trail>[,<trail>] [share=0.2: how much of the smaller one lies inside the other] [more=1: also plants and small things]
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs'; const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright');
const named = (k, d) => process.argv.find((v) => v.startsWith(k + '='))?.slice(k.length + 1) ?? d, trails = process.argv[2].split(','), share = +named('share', '0.2'), more = !!+named('more', '0'); setTimeout(() => { console.log('TIMEOUT'); process.exit(1); }, 900000);
const { port } = await startServer(0), b = await chromium.launch();
for (const map of trails) {
  const p = await (await b.newContext({ viewport: { width: 103, height: 229 }, deviceScaleFactor: 1, hasTouch: true, isMobile: true })).newPage(); p.setDefaultTimeout(400000); p.on('pageerror', (e) => console.log('ERR', e.message));
  await p.addInitScript(() => localStorage.setItem('dik-inis-v1', JSON.stringify({ set: { quality: 'medium' } }))); await p.goto(`http://127.0.0.1:${port}/index.html?level=${map}`); await p.waitForFunction('window.__game?.state==="menu"');
  const R = await p.evaluate(([share, more]) => {
    const g = __game, W = g.world, E = [], lane = (x) => { try { return W.track.groundAt?.(x) ?? W.track.y?.(x) ?? 0; } catch { return 0; } };
    for (const [m, L] of W.placer.lists) for (const e of L) { const b = m.box, w = (b.max.x - b.min.x) * e.scale, d = (b.max.z - b.min.z) * e.scale, h = (b.max.y - b.min.y) * e.scale; if (!more && (m.kind === 'plant' || m.card || w * d < 1.5 || h < 0.8)) continue; if (h < 0.25) continue;
      const c = Math.cos(e.rot) * e.scale, s = Math.sin(e.rot) * e.scale, P = [[b.min.x, b.min.z], [b.max.x, b.min.z], [b.max.x, b.max.z], [b.min.x, b.max.z]].map(([x, z]) => [c * x + s * z + e.x, -s * x + c * z + e.z]); E.push({ n: m.name || m.id || '?', kind: m.kind || '', e, P, a: w * d, y0: e.y + b.min.y * e.scale, y1: e.y + b.max.y * e.scale, x0: Math.min(...P.map((q) => q[0])), x1: Math.max(...P.map((q) => q[0])) }); }
    const area = (P) => { let a = 0; for (let i = 0; i < P.length; i++) { const p = P[i], q = P[(i + 1) % P.length]; a += p[0] * q[1] - q[0] * p[1]; } return a / 2; };
    const clip = (A, B) => { let P = A; const s = Math.sign(area(B)) || 1; for (let i = 0; i < B.length && P.length; i++) { const a = B[i], b = B[(i + 1) % B.length], side = (p) => s * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])), O = []; for (let j = 0; j < P.length; j++) { const p = P[j], q = P[(j + 1) % P.length], u = side(p), v = side(q); if (u >= 0) O.push(p); if (u * v < 0) { const t = u / (u - v); O.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]); } } P = O; } return P.length > 2 ? Math.abs(area(P)) : 0; };
    E.sort((a, b) => a.x0 - b.x0); const out = []; for (let i = 0; i < E.length; i++) for (let j = i + 1; j < E.length && E[j].x0 < E[i].x1; j++) { const A = E[i], B = E[j], y = Math.min(A.y1, B.y1) - Math.max(A.y0, B.y0); if (y < 0.4) continue; const o = clip(A.P, B.P), k = o / Math.min(A.a, B.a); if (k < share) continue;
      const turn = Math.abs(((A.e.rot - B.e.rot) / (Math.PI / 2) + 100.5) % 1 - 0.5) * 90, f = (e) => `${e.n} (${e.e.x.toFixed(1)}, ${e.e.y.toFixed(1)}, ${e.e.z.toFixed(1)}, ${(e.e.rot * 57.3).toFixed(0)}°)`; out.push({ k, o, y, turn, t: `${(k * 100).toFixed(0)} % ${o.toFixed(1)} m² ${y.toFixed(1)} m high ${turn < 1.5 ? 'PARALLEL' : ''} ${f(A)} + ${f(B)}` }); }
    out.sort((a, b) => b.o * b.y - a.o * a.y); return { n: E.length, out: out.map((o) => o.t) };
  }, [share, more]);
  console.log(`${map}: ${R.n} things, ${R.out.length} pairs in one place`); for (const t of R.out.slice(0, +named('list', '60'))) console.log('  ' + t); await p.context().close();
}
process.exit(0);
