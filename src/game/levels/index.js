// The trails in riding order. goals: score, time (s) and all gears give one star each, `gold` points turn all three to gold; `need` = stars that unlock a trail.
export const LEVELS = [
  { id: 'balat', name: 'Balat', place: 'İstanbul', line: 'Merdivenli sokaklardan Haliç\'e', biome: 'balat', music: 'balat', level: 1, need: 0, goals: { score: 25000, time: 49.8, gold: 180000 } },
  { id: 'mardin', name: 'Mardin', place: 'Eski şehir', line: 'Taş konakların arasından ovaya', biome: 'mardin', music: 'kapadokya', level: 2, need: 1, goals: { score: 75000, time: 47.5, gold: 200000 } },
  { id: 'liman', name: 'Liman', place: 'Kocaeli', line: 'Konteynerden konteynere transfer', biome: 'liman', music: 'erciyes', level: 3, need: 3, goals: { score: 95000, time: 44.5, gold: 200000 } },
  { id: 'uludag', name: 'Uludağ', place: 'Bursa', line: 'Göknar ormanında uzun iniş', biome: 'uludag', music: 'uludag', level: 3, need: 5, goals: { score: 140000, time: 59.3, gold: 300000 } },
  { id: 'galata', name: 'Galata', place: 'İstanbul', line: 'Gece, çatıdan çatıya sahile', biome: 'galata', music: 'istanbul', level: 4, need: 8, goals: { score: 100000, time: 44, gold: 210000 } },
  { id: 'sonsuz', name: 'Sonsuz İniş', place: 'Her yer', line: 'Üç can, bütün haritalar art arda', biome: null, music: null, level: 0, need: 2, endless: true, goals: {} },
];
import { loadKitData } from '../kitdata.js';
export const levelById = (id) => LEVELS.find((l) => l.id === id);
const files = { balat: () => import('./balat.js'), mardin: () => import('./mardin.js'), liman: () => import('./liman.js'), galata: () => import('./galata.js'), uludag: () => import('./uludag.js') };
// Normalised elevation profile (0..1, 0 = top) for maps
// Most of the overall slope is taken out, so that jumps and steep parts stay visible
export function profileOf(track, n = 60) { const P = [], y0 = track.top(track.startX), dy = track.top(track.finishX) - y0; let lo = 1e9, hi = -1e9; for (let i = 0; i <= n; i++) { const y = track.top(track.startX + track.length * i / n) - y0 - dy * 0.82 * i / n; lo = Math.min(lo, y); hi = Math.max(hi, y); P.push([i / n, y]); } return P.map(([x, y]) => [x, (hi - y) / Math.max(1, hi - lo)]); }
// Finds out which trails exist and draws their profiles for the menu
export async function scanLevels() { await loadKitData(); await Promise.all(LEVELS.filter((l) => !l.soon && !l.endless).map(async (l) => { try { const t = (await files[l.id]()).default(); l.ready = true; l.path = profileOf(t, 60).map((p, i) => `${i ? 'L' : 'M'}${(p[0] * 100).toFixed(1)} ${(3 + p[1] * 28).toFixed(1)}`).join(''); } catch (e) { l.ready = false; l.why = e.message; } })); for (const l of LEVELS) if (l.endless) { l.ready = LEVELS.filter((q) => q.ready && !q.endless).length > 1; let y = 4; l.path = Array.from({ length: 13 }, (_, i) => `${i ? 'L' : 'M'}${(i * 100 / 12).toFixed(1)} ${(i % 2 ? (y += 4) + 1 : y - 3).toFixed(1)}`).join(''); } }
// → { track, biome } (biome modules are loaded on demand)
export async function loadLevel(id, seed) { await loadKitData(); const L = levelById(id), track = (await files[id]()).default(seed); const biome = (await import(`../../render/biomes/${L.biome || track.biome || 'uludag'}.js`)).default; return { def: L, track, biome }; }
export const STAGES = [2, 4, 7];                                   // finished trails of the endless ride for one, two and three stars
export function starsFor(def, r) { if (def.endless) return STAGES.map((n) => r.stages >= n); const g = def.goals; return [g.score ? r.score >= g.score : false, g.time ? r.time <= g.time : false, r.gearsTotal > 0 && r.gears >= Math.ceil(r.gearsTotal * 0.9)]; }
