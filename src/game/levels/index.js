// The trails in riding order. goals: score, time (s) and all gears give one star each, `gold` points turn all three to gold; `need` = stars that unlock a trail.
// Never more than two stars for every trail before it: whoever does not manage the third one anywhere still gets to the end. The limits are measured (tools/economy.mjs trails).
// `map`: the region whose models and tiles a trail uses (default: its own id). Second trails show the same region at another place and another hour (render/biomes/<biome>.js).
import { bring } from '../../core/late.js';
export const LEVELS = [
  { id: 'balat', name: 'Balat', place: 'İstanbul', line: 'Merdivenli sokaklardan Haliç’e', biome: 'balat', music: 'balat', level: 1, need: 0, goals: { score: 40000, time: 53, gold: 140000 } },
  { id: 'mardin', name: 'Mardin', place: 'Eski şehir', line: 'Taş konakların arasından ovaya', biome: 'mardin', music: 'kapadokya', level: 2, need: 1, goals: { score: 75000, time: 46.9, gold: 155000 } },
  { id: 'fener', name: 'Fener', place: 'İstanbul', line: 'Gün batımında dolmuşların çatısından', biome: 'fener', map: 'balat', music: 'istanbul', level: 2, need: 3, goals: { score: 120000, time: 57.8, gold: 220000 } },
  { id: 'liman', name: 'Liman', place: 'Kocaeli', line: 'Konteynerden konteynere atla', biome: 'liman', music: 'erciyes', level: 3, need: 5, goals: { score: 95000, time: 44.5, gold: 160000 } },
  { id: 'kapadokya', name: 'Kapadokya', place: 'Nevşehir', line: 'Balonların arasından vadiye', biome: 'kapadokya', music: 'kapadokya', level: 2, need: 8, goals: { score: 100000, time: 66.8, gold: 175000 } },
  { id: 'uludag', name: 'Uludağ', place: 'Bursa', line: 'Göknar ormanında uzun iniş', biome: 'uludag', music: 'uludag', level: 3, need: 10, goals: { score: 165000, time: 59.9, gold: 245000 } },
  { id: 'midyat', name: 'Midyat', place: 'Mardin', line: 'Sabah sisinde beş dam, iki kemer', biome: 'midyat', map: 'mardin', music: 'balat', level: 3, need: 12, goals: { score: 155000, time: 58.5, gold: 260000 } },
  { id: 'karadeniz', name: 'Karadeniz', place: 'Rize', line: 'Çay bahçelerinden dereye', biome: 'karadeniz', music: 'kackar', level: 3, need: 14, goals: { score: 165000, time: 71.4, gold: 285000 } },
  { id: 'galata', name: 'Galata', place: 'İstanbul', line: 'Gece, çatıdan çatıya sahile', biome: 'galata', music: 'istanbul', level: 4, need: 16, goals: { score: 92000, time: 43.5, gold: 175000 } },
  { id: 'tersane', name: 'Tersane', place: 'Kocaeli', line: 'Yağmurda borulardan dubaya', biome: 'tersane', map: 'liman', music: 'kapadokya', level: 4, need: 18, goals: { score: 145000, time: 56.1, gold: 215000 } },
  { id: 'sarialan', name: 'Sarıalan', place: 'Bursa', line: 'Sonbaharda dört atlayış, tek ritim', biome: 'sarialan', map: 'uludag', music: 'uludag', level: 4, need: 20, goals: { score: 170000, time: 60.5, gold: 250000 } },
  { id: 'karakoy', name: 'Karaköy', place: 'İstanbul', line: 'Akşam mavisinde çatılardan vapura', biome: 'karakoy', map: 'galata', music: 'erciyes', level: 5, need: 22, goals: { score: 140000, time: 54, gold: 225000 } },
  { id: 'sonsuz', name: 'Türkiye Turu', place: 'Her yer', line: 'Üç can, bütün parkurlar art arda', biome: null, music: null, level: 0, need: 5, endless: true, goals: {} },
];
import { loadKitData } from '../kitdata.js';
export const levelById = (id) => LEVELS.find((l) => l.id === id);
export const mapOf = (id) => levelById(id)?.map || id;
// The trail that comes after this one in the list
export const nextOf = (id) => { const L = LEVELS.filter((l) => l.ready && !l.endless), i = L.findIndex((l) => l.id === id); return i < 0 ? undefined : L[i + 1]; };
const files = { balat: () => import('./balat.js'), mardin: () => import('./mardin.js'), liman: () => import('./liman.js'), galata: () => import('./galata.js'), uludag: () => import('./uludag.js'), fener: () => import('./fener.js'), midyat: () => import('./midyat.js'), tersane: () => import('./tersane.js'), sarialan: () => import('./sarialan.js'), karakoy: () => import('./karakoy.js'), kapadokya: () => import('./kapadokya.js'), karadeniz: () => import('./karadeniz.js') };
// Normalised elevation profile (0..1, 0 = top) for maps
// Most of the overall slope is taken out, so that jumps and steep parts stay visible
export function profileOf(track, n = 60) { const P = [], y0 = track.top(track.startX), dy = track.top(track.finishX) - y0; let lo = 1e9, hi = -1e9; for (let i = 0; i <= n; i++) { const y = track.top(track.startX + track.length * i / n) - y0 - dy * 0.82 * i / n; lo = Math.min(lo, y); hi = Math.max(hi, y); P.push([i / n, y]); } return P.map(([x, y]) => [x, (hi - y) / Math.max(1, hi - lo)]); }
// Finds out which trails exist and draws their profiles for the menu
export async function scanLevels() { await loadKitData(); await Promise.all(LEVELS.filter((l) => !l.soon && !l.endless).map(async (l) => { try { const t = (await files[l.id]()).default(); l.ready = true; l.gears = Math.ceil(t.total * 0.9); l.path = profileOf(t, 60).map((p, i) => `${i ? 'L' : 'M'}${(p[0] * 100).toFixed(1)} ${(3 + p[1] * 28).toFixed(1)}`).join(''); } catch (e) { l.ready = false; l.why = e.message; } })); for (const l of LEVELS) if (l.endless) { l.ready = LEVELS.filter((q) => q.ready && !q.endless).length > 1; let y = 4; l.path = Array.from({ length: 13 }, (_, i) => `${i ? 'L' : 'M'}${(i * 100 / 12).toFixed(1)} ${(i % 2 ? (y += 4) + 1 : y - 3).toFixed(1)}`).join(''); } }
// → { track, biome } (biome modules are loaded on demand)
export async function loadLevel(id, seed) {
  await loadKitData(); const L = levelById(id), track = (await files[id]()).default(seed), name = L.biome || track.biome || 'uludag'; await bring(`render/biomes/${name}.js`);
  const biome = (await import(`../../render/biomes/${name}.js`)).default; return { def: L, track, biome };
}
export const STAGES = [2, 5, 9];                                   // finished trails of the endless ride for one, two and three stars
export function starsFor(def, r) { if (def.endless) return STAGES.map((n) => r.stages >= n); const g = def.goals; return [g.score ? r.score >= g.score : false, g.time ? r.time <= g.time : false, r.gearsTotal > 0 && r.gears >= Math.ceil(r.gearsTotal * 0.9)]; }
