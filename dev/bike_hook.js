// Viewer hook for the bike (temporary version while modelling).
import { paintModel } from '../src/render/paint.js';
export const SCHEMES = {
  takim: { Frame: ['#12a5a8', '#10202b', '#ff5a1f', '#f6f3ea'], Fork: ['#10202b', '#12a5a8', '#ff5a1f', '#f6f3ea'], Rim: ['#17191c', '#12a5a8', '#ff5a1f', '#f6f3ea'], Accent: ['#ff5a1f', '#ff5a1f', '#ff5a1f', '#ff5a1f'], Spring: ['#ff5a1f', '#ff5a1f', '#ff5a1f', '#ff5a1f'] },
};
export default async function ({ THREE, scene, root, views, q }) {
  const s = SCHEMES[q.get('scheme') || 'takim'];
  root.traverse((o) => { if (o.isMesh && o.material.name.startsWith('PAINT_')) { const m = {}; m[o.material.name.slice(6)] = s[o.material.name.slice(6)]; paintModel(o, m); } });
  for (const n of (q.get('hide') || '').split(',').filter(Boolean)) { const o = root.getObjectByName(n); if (o) o.visible = false; }
}
