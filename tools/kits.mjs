// Writes assets/models/kits.json: name, size, riding line and other facts of every scenery model, so that trails can be built (and tested)
// without loading the models.   node tools/kits.mjs
import fs from 'node:fs'; import { pathToFileURL } from 'node:url';
export function readGLB(p) { const b = fs.readFileSync(p); return JSON.parse(b.subarray(20, 20 + b.readUInt32LE(12)).toString('utf8')); }
export function writeKits(dir = 'assets/models/') {
  const out = {}; let n = 0; for (const f of fs.readdirSync(dir).filter((q) => /^kit_.*\.glb$/.test(q)).sort()) { let j; try { j = readGLB(dir + f); } catch { console.log('unreadable: ' + f); continue; } const k = f.slice(4, -4), K = {}; for (const i of j.scenes[j.scene || 0].nodes) { const o = j.nodes[i], e = { ...(o.extras || {}) }; delete e.px; if (Array.isArray(e.top)) e.top = e.top.map((p) => p.map((v) => +(+v).toFixed(3))); K[o.name] = e; n++; } if (Object.values(K).some((e) => e.w !== undefined)) out[k] = K; }
  fs.writeFileSync(dir + 'kits.json', '{\n' + Object.entries(out).map(([k, K]) => `"${k}":{\n` + Object.entries(K).map(([a, e]) => `${JSON.stringify(a)}:${JSON.stringify(e)}`).join(',\n') + '}').join(',\n') + '}\n'); return { kits: Object.keys(out), n };
}
if (import.meta.url === pathToFileURL(process.argv[1] || '').href) { const r = writeKits(); console.log(`${r.n} models in ${r.kits.join(', ')}`); }
