// where do copies of these models stand:  node tools/try/where.mjs mardin,midyat lamp_string,washing_cross [at=10: also a line for ride.mjs, this many metres before the first three of each]
import { createRequire } from 'node:module'; import { startServer } from '../serve.mjs'; const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright');
const [maps, names] = process.argv.slice(2, 4).map((v) => v.split(',')), back = +(process.argv.find((v) => v.startsWith('at='))?.slice(3) ?? 0); setTimeout(() => { console.log('TIMEOUT'); process.exit(1); }, 600000);
const { port } = await startServer(0), b = await chromium.launch();
for (const map of maps) {
  const p = await (await b.newContext({ viewport: { width: 103, height: 229 }, deviceScaleFactor: 1, hasTouch: true, isMobile: true })).newPage(); p.setDefaultTimeout(500000); p.on('pageerror', (e) => console.log('ERR', e.message));
  await p.addInitScript(() => localStorage.setItem('dik-inis-v1', JSON.stringify({ set: { quality: 'medium' } }))); await p.goto(`http://127.0.0.1:${port}/index.html?level=${map}`); await p.waitForFunction('window.__game?.state==="menu"');
  const r = await p.evaluate(async ([map, names]) => { const g = window.__game; g.unlocked = () => true; g.stage.auto = false; g.frame = () => {}; g.stage.render = () => {}; g.play(map); while (g.state !== 'count') await new Promise((k) => setTimeout(k, 50)); const o = {}; for (const [M, L] of g.world.placer.lists) if (names.includes(M.name)) o[M.name] = L.map((e) => `${((e.x0 + e.x1) / 2).toFixed(0)}/${e.m[7].toFixed(1)}/${e.zc.toFixed(1)}`).join(' '); return o; }, [map, names]); console.log(map, JSON.stringify(r, null, 1)); if (back) console.log('AT ' + Object.values(r).flatMap((s) => s.split(' ').slice(0, 3)).map((s) => Math.round(+s.split('/')[0] - back)).filter((x) => x > 20 && x < 640).sort((a, b) => a - b).join(','));
  await p.close();
} process.exit(0);
