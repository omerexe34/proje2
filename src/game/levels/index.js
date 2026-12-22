// The trails in riding order. goals: score, time (s) and all gears give one star each; `need` = stars that unlock a trail.
export const LEVELS = [
  { id: 'balat', name: 'Balat', place: 'İstanbul', line: 'Merdivenli sokaklardan Haliç\'e', biome: 'balat', music: 'istanbul', level: 1, need: 0, goals: { score: 25000, time: 80 } },
  { id: 'uludag', name: 'Uludağ', place: 'Bursa', line: 'Göknar ormanında ilk iniş', biome: 'uludag', music: 'uludag', level: 1, need: 0, goals: { score: 25000, time: 80 } },
  { id: 'kapadokya', name: 'Kapadokya', place: 'Nevşehir', line: 'Gün doğarken peribacalarının arasında', biome: 'kapadokya', music: 'kapadokya', level: 2, need: 1, goals: { score: 40000, time: 85 } },
  { id: 'kackar', name: 'Kaçkar', place: 'Rize', line: 'Sis, yaylalar ve taş köprüler', biome: 'kackar', music: 'kackar', level: 3, need: 3, goals: { score: 55000, time: 90 } },
  { id: 'erciyes', name: 'Erciyes', place: 'Kayseri', line: 'Çığ arkandan geliyor', biome: 'erciyes', music: 'erciyes', level: 4, need: 5, goals: { score: 70000, time: 85 } },
  { id: 'istanbul', name: 'İstanbul', place: 'Galata', line: 'Gece, çatıdan çatıya sahile', biome: 'istanbul', music: 'istanbul', level: 5, need: 7, goals: { score: 90000, time: 95 } },
  { id: 'sonsuz', name: 'Sonsuz İniş', place: 'Her yer', line: 'Düşene kadar', biome: null, music: null, level: 0, need: 2, endless: true, goals: {} },
];
import { loadKitData } from '../kitdata.js';
export const levelById = (id) => LEVELS.find((l) => l.id === id);
const files = { balat: () => import('./balat.js'), uludag: () => import('./uludag.js'), kapadokya: () => import('./kapadokya.js'), kackar: () => import('./kackar.js'), erciyes: () => import('./erciyes.js'), istanbul: () => import('./istanbul.js'), sonsuz: () => import('./sonsuz.js') };
// Normalised elevation profile (0..1, 0 = top) for maps
// Most of the overall slope is taken out, so that jumps and steep parts stay visible
export function profileOf(track, n = 60) { const P = [], y0 = track.top(track.startX), dy = track.top(track.finishX) - y0; let lo = 1e9, hi = -1e9; for (let i = 0; i <= n; i++) { const y = track.top(track.startX + track.length * i / n) - y0 - dy * 0.82 * i / n; lo = Math.min(lo, y); hi = Math.max(hi, y); P.push([i / n, y]); } return P.map(([x, y]) => [x, (hi - y) / Math.max(1, hi - lo)]); }
// Finds out which trails exist and draws their profiles for the menu
export async function scanLevels() { await loadKitData(); await Promise.all(LEVELS.map(async (l) => { try { const t = (await files[l.id]()).default(l.endless ? 1 : undefined); l.ready = true; l.path = profileOf(t, 60).map((p, i) => `${i ? 'L' : 'M'}${(p[0] * 100).toFixed(1)} ${(3 + p[1] * 28).toFixed(1)}`).join(''); } catch (e) { l.ready = false; l.why = e.message; } })); }
// → { track, biome } (biome modules are loaded on demand)
export async function loadLevel(id, seed) { await loadKitData(); const L = levelById(id), track = (await files[id]()).default(seed); const biome = (await import(`../../render/biomes/${L.biome || track.biome || 'uludag'}.js`)).default; return { def: L, track, biome }; }
export function starsFor(def, r) { const g = def.goals; return [g.score ? r.score >= g.score : false, g.time ? r.time <= g.time : false, r.gearsTotal > 0 && r.gears >= Math.ceil(r.gearsTotal * 0.9)]; }
