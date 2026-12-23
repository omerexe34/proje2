// How many commands go to the chip per picture, and which numbers, by name:   node tools/try/names.mjs <trail> [x] [quality] [way]
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs';
const [level = 'balat', x = '60', q = 'medium', way = ''] = process.argv.slice(2);
const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'); setTimeout(() => { console.log('TIMEOUT'); process.exit(1); }, 280000);
const { port } = await startServer(0), b = await chromium.launch(), p = await (await b.newContext({ viewport: { width: 412, height: 915 }, deviceScaleFactor: 0.25, hasTouch: true, isMobile: true })).newPage(); p.setDefaultTimeout(270000); p.on('pageerror', (e) => console.log('ERR', e.message));
await p.addInitScript(([level, q]) => { localStorage.setItem('dik-inis-v1', JSON.stringify({ level, set: { quality: q } })); const P = WebGL2RenderingContext.prototype, f = P.getUniformLocation; P.getUniformLocation = function (p, n) { const l = f.call(this, p, n); if (l) l.n = n.replace(/\[\d+\]/g, '[]'); return l; }; }, [level, q]);
await p.goto(`http://127.0.0.1:${port}/index.html?level=${level}`); await p.waitForFunction('window.__game?.state==="menu"');
const o = await p.evaluate(async ({ x, way }) => {
  const g = __game; g.stage.auto = false; g.benched = true; g.frame = () => {}; g.unlocked = () => true; g.play(g.def.id, way || undefined); for (let i = 0; i < 2500 && !['count', 'ride'].includes(g.state); i++) await new Promise((r) => setTimeout(r, 15)); g.count = 0; if (g.run.state === 'ready') g.run.go(); g.state = 'ride'; g.run.sim.reset(+x, 9); g.rig.snap();
  const { Autopilot } = await import('./src/game/autopilot.js'), bot = new Autopilot(g.run, { skill: 1, seed: 3 }); g.input.poll = () => bot.think(); for (let i = 0; i < 40; i++) g.tick(1 / 60, 1 / 60);
  const N = {}, K = {}, P = WebGL2RenderingContext.prototype, un = []; for (const k of Object.getOwnPropertyNames(P)) { const d = Object.getOwnPropertyDescriptor(P, k); if (typeof d.value !== 'function') continue; const f = d.value; P[k] = function (...a) { K[k] = (K[k] || 0) + 1; if (/^uniform(?!B)/.test(k)) { const n = `${a[0]?.n} ${k.slice(7)}`; N[n] = (N[n] || 0) + 1; } return f.apply(this, a); }; un.push(() => (P[k] = f)); }
  const M = 60; for (let i = 0; i < M; i++) g.tick(1 / 60, 1 / 60); for (const u of un) u(); const f = (o) => Object.entries(o).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${(v / M).toFixed(1)} ${k}`); return { N: f(N), K: f(K), all: Object.values(K).reduce((a, b) => a + b, 0) / M };
}, { x, way });
console.log(`${level} ${x} ${q}: ${o.all.toFixed(0)} commands per picture\n` + o.K.slice(0, 40).join(', ') + '\n\n' + o.N.slice(0, 70).join('\n')); await b.close(); process.exit(0);
