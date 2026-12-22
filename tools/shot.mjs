// Headless screenshot / page-eval helper. Starts its own static server, so nothing has to be running.
//   node tools/shot.mjs "dev/viewer.html?m=assets/models/bike.glb" out.png [--size 1280x720] [--dpr 1]
//        [--wait "window.__ready"] [--timeout 60] [--eval "js expression, may be async"] [--delay 200] [--touch]
// Many shots from one page load (fast): --multi "a.png=js expression;;b.png=js expression" (each is evaluated, then saved)
// Several shots from one page load: --eval2 "js" --out2 b.png, --eval3 "js" --out3 c.png …
import { createRequire } from 'node:module';
import { startServer } from './serve.mjs';
const require = createRequire('/opt/node-tools/node_modules/');
let chromium;
try { ({ chromium } = require('playwright')); } catch { ({ chromium } = await import('playwright')); }

const a = process.argv.slice(2), pos = [], opt = {};
for (let i = 0; i < a.length; i++) {
  if (a[i].startsWith('--')) { const k = a[i].slice(2); opt[k] = (a[i + 1] !== undefined && !a[i + 1].startsWith('--')) ? a[++i] : true; }
  else pos.push(a[i]);
}
const [urlPath, out] = pos;
if (!urlPath) { console.error('usage: node tools/shot.mjs <page> <out.png> [options]'); process.exit(2); }
const [w, h] = String(opt.size || '1280x720').split('x').map(Number);
const timeout = Number(opt.timeout || 60) * 1000;
const { server, port } = await startServer(0);
const browser = await chromium.launch();
let code = 0;
try {
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: Number(opt.dpr || 1), hasTouch: !!opt.touch, isMobile: !!opt.touch });
  const page = await ctx.newPage();
  page.on('console', (m) => { const t = m.text(); if (!/GPU stall|swiftshader|Automatic fallback/i.test(t)) console.log(`[${m.type()}] ${t}`); });
  page.on('pageerror', (e) => { console.log('[pageerror]', e.stack || e.message); code = 1; });
  page.on('requestfailed', (r) => console.log('[requestfailed]', r.url(), r.failure()?.errorText));
  page.on('response', (r) => { if (r.status() >= 400 && !r.url().endsWith('favicon.ico')) console.log('[http]', r.status(), r.url()); });
  await page.goto(`http://127.0.0.1:${port}/${urlPath.replace(/^\//, '')}`, { waitUntil: 'load', timeout });
  if (opt.wait) await page.waitForFunction(opt.wait === true ? 'window.__ready' : opt.wait, null, { timeout, polling: 100 });
  if (opt.multi) for (const part of String(opt.multi).split(';;')) { const k = part.indexOf('='), file = part.slice(0, k).trim(), ev = part.slice(k + 1); const r = await page.evaluate(`(async()=>{ return (${ev}); })()`); if (r !== undefined && r !== null) console.log(typeof r === 'string' ? r : JSON.stringify(r)); await page.screenshot({ path: file, timeout, omitBackground: !!opt.clear }); console.log('saved', file); }
  else for (let i = 1; i < 20; i++) {
    const ev = opt[i === 1 ? 'eval' : 'eval' + i], file = i === 1 ? out : opt['out' + i];
    if (i > 1 && !ev && !file) break;
    if (ev) { const r = await page.evaluate(`(async()=>{ return (${ev}); })()`); if (r !== undefined) console.log(typeof r === 'string' ? r : JSON.stringify(r, null, 1)); }
    if (opt.delay) await page.waitForTimeout(Number(opt.delay));
    if (file) { await page.screenshot({ path: file, timeout, omitBackground: !!opt.clear }); console.log('saved', file); }
  }
} catch (e) { console.log('[error]', e.message); code = 1; }
await browser.close(); server.close(); process.exit(code);
