// Do the shares of the bones at every point of the rider make exactly 1, whatever he wears? The skeleton works in world places: with 254/255 a point stays 1.2 m behind him at 300 m, a grey blade out of his back
// that grows with every metre of the trail. Without a page, a few seconds for each rider. And: is every bone that a point follows really there?
//   node tools/try/weights.mjs [riders=kaan,defne,baran,deniz] [bikes=dh]
import { registerHooks } from 'node:module'; import { pathToFileURL, fileURLToPath } from 'node:url'; import path from 'node:path'; import fs from 'node:fs';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), LIB = pathToFileURL(ROOT + '/vendor/three/').href, src = (p) => import(pathToFileURL(ROOT + '/src/' + p).href);
registerHooks({ resolve: (s, c, next) => (s === 'three' ? { url: LIB + 'three.module.min.js', shortCircuit: true } : s.startsWith('three/addons/') ? { url: LIB + 'addons/' + s.slice(13), shortCircuit: true } : next(s, c)) });
globalThis.fetch = async (r) => { const u = typeof r === 'string' ? r : r.url, f = ROOT + '/' + decodeURIComponent(u.replace(/^https?:\/\/[^/]+\//, '').replace(/\?.*/, '')); return fs.existsSync(f) ? new Response(fs.readFileSync(f)) : new Response('', { status: 404 }); };
globalThis.createImageBitmap = async () => ({ width: 4, height: 4, close() {} }); globalThis.self = globalThis; globalThis.ProgressEvent ||= class extends Event { constructor(t, o) { super(t); Object.assign(this, o); } };
const T = await import('three'), { Hero } = await src('render/hero.js'), { dress } = await src('render/gear.js'), { loadKitData } = await src('game/kitdata.js'), { SLOTS, DEFAULT_LOOK } = await src('game/garage.js'); await loadKitData();
const named = (k, d) => (process.argv.find((v) => v.startsWith(k + '='))?.slice(k.length + 1) ?? d).split(','), world = { stage: { pics: true, put: async () => {}, q: { lod: 1 } }, scene: new T.Scene() }; let bad = 0, n = 0, sets = 0;
const look = (h, what) => h.group.traverse((o) => {
  if (!o.isSkinnedMesh) return; const W = o.geometry.attributes.skinWeight, J = o.geometry.attributes.skinIndex, B = o.skeleton.bones.length; let k = 0, most = 0, lost = 0;
  for (let i = 0; i < W.count; i++) { let s = 0; for (let c = 0; c < W.itemSize; c++) { const w = W.getComponent(i, c); s += w; if (w > 0 && J.getComponent(i, c) >= B) lost++; } const e = Math.abs(s - 1); if (e > 1e-4) { k++; if (e > most) most = e; } } n += W.count;
  if (k || lost) { bad++; console.log(`!! ${what}: ${o.name}, ${k} of ${W.count} points do not make 1 (the worst ${(most * 300).toFixed(2)} m off at 300 m), ${lost} follow a bone that is not there`); }
});
for (const rider of named('riders', 'kaan,defne,baran,deniz')) for (const bike of named('bikes', 'dh')) {
  const h = await Hero.create(world, { rider, bike, assets: 'http://local/assets/' }), wear = async (L, what) => { await dress(h, { d: { look: { rider, bike: { model: bike }, riders: { [rider]: L } } }, tryOn: null }, 'http://local/assets/'); sets++; look(h, `${rider}, ${what}`); };
  await wear({}, 'as he comes'); for (const s of SLOTS) for (const i of [...(s.items || []).map((q) => q.id), null]) if (s.items?.length) await wear({ [s.id]: i ? [i, DEFAULT_LOOK[rider]?.[s.id]?.[1] || 'gece'] : null }, `${s.id} ${i || 'nothing'}`);
}
console.log(`${sets} sets of clothes, ${n} points: ${bad ? bad + ' garments are torn apart further down the trail' : 'all right'}`); process.exit(bad ? 1 : 0);
