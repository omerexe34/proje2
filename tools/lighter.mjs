// Puts the results of `node tools/try/lods.mjs <trail> fit=1` (tmp/made/fit_<trail>.json) of all trails together in src/render/lighter.js: how light every model may become far off.
//   node tools/lighter.mjs <fit_….json> …        A model that stands on several trails takes the smallest share. What is not measured this time keeps its numbers.
import { readFileSync, writeFileSync } from 'node:fs'; import { pathToFileURL } from 'node:url';
const file = new URL('../src/render/lighter.js', import.meta.url), old = (await import(pathToFileURL(file.pathname).href)).default, seen = new Map(); let before = 0, after = 0;
for (const f of process.argv.slice(2)) for (const r of JSON.parse(readFileSync(f, 'utf8'))) { const q = seen.get(r.key); seen.set(r.key, q ? q.map((v, i) => Math.min(v, r.f[i])) : r.f); before += (r.now[0] || r.t[0]) * r.n; after += (r.t[1] || r.t[0]) * r.n; }
const all = { ...old }; for (const [k, f] of seen) { const s = [...f]; while (s.length && s.at(-1) === 1) s.pop(); if (s.length) all[k] = s; else delete all[k]; }
const head = readFileSync(file, 'utf8').split('export default')[0]; writeFileSync(file, `${head}export default {\n${Object.keys(all).sort().map((k) => `  '${k}': [${all[k].join(', ')}],`).join('\n')}\n};\n`);
console.log(`${seen.size} models measured, ${Object.keys(all).length} with numbers of their own; second versions of everything that stands about: ${before} → ${after} triangles`);
