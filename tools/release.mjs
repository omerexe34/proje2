// Lists the files a published copy of the game needs and checks the limits of the page host.
//   node tools/release.mjs [--json out.json] [--extra path]…
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), args = process.argv.slice(2), extra = [], skip = /(^|\/)(\.|__pycache__)|\.(md|map|py|blend)$/;
let json = null; for (let i = 0; i < args.length; i++) if (args[i] === '--json') json = args[++i]; else if (args[i] === '--extra') extra.push(args[++i]);
const walk = (d) => fs.readdirSync(path.join(ROOT, d), { withFileTypes: true }).flatMap((e) => (skip.test(e.name) ? [] : e.isDirectory() ? walk(`${d}/${e.name}`) : [`${d}/${e.name}`]));
const files = ['index.html', ...['src', 'vendor', 'assets'].flatMap(walk), ...extra], rows = files.map((f) => ({ f, n: fs.statSync(path.join(ROOT, f)).size })), total = rows.reduce((a, b) => a + b.n, 0), kinds = {};
for (const r of rows) { const e = path.extname(r.f); (kinds[e] || (kinds[e] = { files: 0, kb: 0 })).files++; kinds[e].kb += Math.round(r.n / 1024); }
console.log(`${files.length} files, ${(total / 1048576).toFixed(1)} MB`); console.log(kinds); const big = rows.filter((r) => r.n > 32 * 1048576);
if (files.length > 256) console.log('TOO MANY FILES (limit 256 per publish)'); if (total > 64 * 1048576) console.log('TOO LARGE (limit 64 MB per publish)'); if (big.length) console.log('FILES OVER 32 MB:', big.map((b) => b.f).join(', '));
if (json) fs.writeFileSync(json, JSON.stringify(files.map((f) => ({ as: f, path: path.join(ROOT, f) }))));
