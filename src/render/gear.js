// Dresses the rider the way the garage says: colours of every piece of clothing and equipment, helmet and goggles from the kit.
import { applyPaint } from './paint.js';
import { lists, show } from './lists.js';
import { expose } from './mud.js';
import { BIKE_PAINT, BIKE_TRIM, READY, RIDERS, SLOTS, colorById, lookOf } from '../game/garage.js';

const own = (o) => (Array.isArray(o.material) ? o.material : [o.material]);
export async function dress(hero, save, base = 'assets/') {
  try { await lists(hero.rig.root); } catch (e) { console.warn('lists: ' + e.message); }      // before the gear presses the clothes flat: otherwise the flat shape would stay when the gear comes off
  const look = lookOf(save), paint = {}; for (const s of SLOTS) { const v = look[s.id]; if (v) paint[s.paint] = colorById(v[1]).c; } paint.Shoes = paint.Shoes || paint.Gloves || colorById('gece').c; paint.HelmetTrim = paint.Helmet;
  hero.rig.root.traverse((o) => { if (o.isMesh) for (const m of own(o)) if (m.name.startsWith('PAINT_')) applyPaint(m, paint[m.name.slice(6)] || colorById('gece').c); });
  const b = BIKE_PAINT.find((q) => q.id === save.d.look.bike?.paint) || BIKE_PAINT[0]; const [tube, rim] = BIKE_TRIM[b.id] || []; hero.bike.setPaint?.({ Frame: b.c, ...(tube && { Stanchion: [tube] }), ...(rim && { Rim: [rim, b.c[1], b.c[2], b.c[3]] }) }); hero.bike.setNumber?.(RIDERS.find((r) => r.id === save.d.look.rider)?.number || '07');
  try { const { wear } = await import('./headgear.js'); await wear(hero, { helmet: look.helmet?.[0], goggles: look.goggles?.[0], colors: { Helmet: paint.Helmet, Goggles: paint.Goggles } }, base); } catch (e) { console.warn('headgear: ' + e.message); }
  if (!READY.body) return finish(hero); const c = (id) => (look[id] ? colorById(look[id][1]).c : null), it = (id) => look[id]?.[0] || null;
  try { const { wearBody } = await import('./bodygear.js'); await wearBody(hero, { rider: save.d.look.rider, chest: it('chest'), neck: it('neck'), knee: it('knee'), elbow: it('elbow'), pack: it('pack'), colors: { Chest: c('chest'), Neck: c('neck'), Knee: c('knee'), Elbow: c('elbow'), Pack: c('pack') } }, base); } catch (e) { console.warn('bodygear: ' + e.message); }
  await finish(hero);
}
// On weak phones half a pixel is 5 mm while riding: enough for the bike. Clothes lie closer above each other and stay finer
const fine = (hero) => (hero.world?.stage?.q.lod <= 0.5 ? { ride: 0.005 } : {});
// Pictures of what has become visible, and the lists with fewer triangles for riding and for the shadow (lists.js)
async function finish(hero) { await hero.world?.stage?.put?.('hero', [hero.group]); try { await lists(hero.rig.root); await lists(hero.group, fine(hero)); } catch (e) { console.warn('lists: ' + e.message); } expose(hero); show(hero.group, hero.detail || 'full'); }
