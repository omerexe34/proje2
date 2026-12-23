// Dresses the rider the way the garage says: colours of every piece of clothing and equipment, helmet and goggles from the kit.
import { applyPaint } from './paint.js';
import { lists, show } from './lists.js';
import { expose } from './mud.js';
import { cast, uncast } from './caster.js';
import { breath } from './kits.js';
import { READY, RIDERS, SLOTS, bikeScheme, colorById, lookOf, paintById, paintOf } from '../game/garage.js';

const own = (o) => (Array.isArray(o.material) ? o.material : [o.material]);
const rgb = (c) => { const n = parseInt((Array.isArray(c) ? c[0] : c).slice(1), 16); return [(n >> 16) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; };
// The seat of dark trousers is a panel of its own colour. Nearly black below the open hem of the shirt it looked like a hole in the rider whenever he bends forward: now nearly the tone of the cloth around it
const calm = (c) => { if (!c?.[1]) return c; const [a, b] = [rgb(c[0]), rgb(c[1])], l = (v) => v[0] * 0.3 + v[1] * 0.6 + v[2] * 0.1; return l(a) < 0.45 && l(b) < l(a) * 0.72 ? [c[0], '#' + a.map((v, i) => Math.round((b[i] + (v - b[i]) * 0.55) * 255).toString(16).padStart(2, '0')).join(''), ...c.slice(2)] : c; };
// What the rider wears, as text
const wearing = (save) => JSON.stringify([save.d.look.rider, lookOf(save)]);
export const dressed = (hero, save) => hero.worn === wearing(save);
// The bike alone: its colours and its number
export async function paintBike(hero, save) { hero.bike.setPaint?.(bikeScheme(paintById(paintOf(save)))); hero.bike.setNumber?.(RIDERS.find((r) => r.id === save.d.look.rider)?.number || '07'); await finish(hero); }
export async function dress(hero, save, base = 'assets/') {
  // The clothes are the same as before: only the bike is painted
  const worn = wearing(save), turn = (hero._turn = (hero._turn || 0) + 1), done = async () => { await finish(hero); if (hero._turn === turn) hero.worn = worn; }; if (hero.worn === worn) return paintBike(hero, save); hero.worn = null;
  try { await lists(hero.rig.root); } catch (e) { console.warn('lists: ' + e.message); }      // before the gear presses the clothes flat: otherwise the flat shape would stay when the gear comes off
  const look = lookOf(save), paint = {}; for (const s of SLOTS) { const v = look[s.id]; if (v) paint[s.paint] = colorById(v[1]).c; } paint.Shoes = paint.Shoes || paint.Gloves || colorById('gece').c; paint.HelmetTrim = paint.Helmet; paint.Pants = calm(paint.Pants);
  hero.tones = Object.fromEntries(['jersey', 'gloves', 'helmet', 'pants'].map((k) => [k, rgb(paint[k[0].toUpperCase() + k.slice(1)] || colorById('gece').c)]));      // for his picture in the water (render/wet.js)
  hero.rig.root.traverse((o) => { if (o.isMesh) for (const m of own(o)) if (m.name.startsWith('PAINT_')) applyPaint(m, paint[m.name.slice(6)] || colorById('gece').c); });
  hero.bike.setPaint?.(bikeScheme(paintById(paintOf(save)))); hero.bike.setNumber?.(RIDERS.find((r) => r.id === save.d.look.rider)?.number || '07');
  try { const { wear } = await import('./headgear.js'); await wear(hero, { helmet: look.helmet?.[0], goggles: look.goggles?.[0], colors: { Helmet: paint.Helmet, Goggles: paint.Goggles } }, base); } catch (e) { console.warn('headgear: ' + e.message); }
  if (!READY.body) return done(); const c = (id) => (look[id] ? colorById(look[id][1]).c : null), it = (id) => look[id]?.[0] || null;
  try { const { wearBody } = await import('./bodygear.js'); await wearBody(hero, { rider: save.d.look.rider, chest: it('chest'), neck: it('neck'), knee: it('knee'), elbow: it('elbow'), pack: it('pack'), colors: { Chest: c('chest'), Neck: c('neck'), Knee: c('knee'), Elbow: c('elbow'), Pack: c('pack') } }, base); } catch (e) { console.warn('bodygear: ' + e.message); }
  await done();
}
// On weak phones half a pixel is 5 mm while riding: enough for the bike. Clothes lie closer above each other and stay finer
const fine = (hero) => (hero.world?.stage?.q.lod <= 0.5 ? { ride: 0.005 } : {});
// Pictures of what has become visible, and the lists with fewer triangles for riding and for the shadow (lists.js)
async function finish(hero) { hero.girth?.(); hero.measured?.(); uncast(hero); await hero.world?.stage?.put?.('hero', [hero.group]); try { await lists(hero.rig.root); await lists(hero.group, fine(hero)); } catch (e) { console.warn('lists: ' + e.message); } await breath(); expose(hero); show(hero.group, hero.detail || 'full'); await breath(); if (hero.world && hero.group.visible && hero.group.parent === hero.world.scene) cast(hero); }
