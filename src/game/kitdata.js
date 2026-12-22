// Facts about scenery models (size, riding line …) for building trails: assets/models/kits.json, written by tools/kits.mjs
let all = null;
export async function loadKitData(url = new URL('../../assets/models/kits.json', import.meta.url)) {
  if (all) return all; try { if (url.protocol === 'file:') { const fs = await import('node:fs'); all = JSON.parse(fs.readFileSync(url, 'utf8')); } else all = await (await fetch(url)).json(); } catch (e) { console.warn('no kit data: ' + e.message); all = {}; } return all;
}
// → function (model name) → facts, looking through the given kits in turn
export const kitFacts = (names = []) => (model) => { for (const k of names) { const e = all?.[k]?.[model]; if (e) return e; } return null; };
