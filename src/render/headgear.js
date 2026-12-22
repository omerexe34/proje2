// Helmet, goggles and neck gaiter from the headgear kit (assets/models/gear_head.glb, docs/CONTRACT.md section 7) on any rider.
//   await wear(hero, { helmet: 'yaris', goggles: 'hafif', colors: { Helmet: [c0, c1, c2, c3], Goggles: […], Gaiter: […] } }, 'assets/')
// helmet: yaris retro hafif enduro pist keci (nothing = the rider's own headgear again); goggles: yaris retro hafif kalkan, or nothing.
import * as THREE from 'three';
import { loadGLB } from '../core/assets.js';
import { applyPaint } from './paint.js';
import { heroShade } from './hero.js';
import { weld } from './weld.js';

export const OPEN = ['enduro', 'pist'];                              // open helmets: the gaiter covers face and neck
const OWN = /^(Helmet|HelmetTrim|Goggles|Lens)$/;

export async function wear(hero, { helmet, goggles, colors = {} } = {}, base = 'assets/') {
  const rig = hero.rig, turn = hero._gearTurn = (hero._gearTurn || 0) + 1, kit = helmet && (await loadGLB(`${base}models/gear_head.glb`)).scene;
  if (hero._gearTurn !== turn) return null;                          // another call came in while the file was loading
  hero._gear?.forEach((o) => { o.removeFromParent(); o.traverse((m) => { if (m.isMesh) { m.material.dispose(); if (m.userData.own) m.geometry.dispose(); } }); }); hero._gear = null;
  rig.root.traverse((o) => { if (o.isMesh && OWN.test(o.name)) o.visible = !kit; }); if (!kit) return null;

  const mats = new Map(), item = (n) => {                            // kit items share geometry; every rider has materials of his own
    const s = kit.getObjectByName(n); if (!s) { console.warn('headgear: no ' + n); return new THREE.Group(); }
    const o = s.clone(true); o.traverse((m) => { if (!m.isMesh) return; if (!mats.has(m.material)) { const c = m.material.clone(); c.userData = {}; mats.set(m.material, c); } m.material = mats.get(m.material); }); return o;
  };
  const holder = new THREE.Group(), names = ['helmet_' + helmet]; holder.name = 'Headgear'; if (goggles) names.push(...(goggles === 'kalkan' ? ['glasses_kalkan'] : ['goggles_' + goggles, 'strap_' + helmet]));
  for (const n of names) holder.add(item(n)); const before = new Set(); holder.traverse((m) => m.isMesh && before.add(m.geometry));
  weld(holder); holder.traverse((m) => { if (m.isMesh && !before.has(m.geometry)) m.userData.own = true; });      // one draw call per material
  const off = rig.off.headCenter, R = rig.rest; holder.position.copy(off.p); holder.quaternion.copy(R.head.q).invert(); rig.bones[off.bone].add(holder); const all = [holder];

  if (OPEN.includes(helmet)) item('gaiter').traverse((m) => {        // the tube bends between head and neck
    if (!m.isMesh) return; const g = m.geometry.clone(), w = g.attributes._neck, n = w.count, I = new Uint8Array(n * 4), W = new Float32Array(n * 4); for (let i = 0; i < n; i++) { I[i * 4 + 1] = 1; W[i * 4] = 1 - w.getX(i); W[i * 4 + 1] = w.getX(i); }
    g.deleteAttribute('_neck'); g.setAttribute('skinIndex', new THREE.BufferAttribute(I, 4)); g.setAttribute('skinWeight', new THREE.BufferAttribute(W, 4));
    const at = new THREE.Matrix4().setPosition(off.p.clone().applyQuaternion(R.head.q).add(R.head.p)), one = new THREE.Vector3(1, 1, 1), inv = ['head', 'neck'].map((b) => new THREE.Matrix4().compose(R[b].p, R[b].q, one).invert().multiply(at));
    const s = new THREE.SkinnedMesh(g, m.material); s.name = 'Gaiter'; s.userData.own = true; s.bind(new THREE.Skeleton([rig.bones.head, rig.bones.neck], inv), new THREE.Matrix4()); rig.root.add(s); all.push(s);
  });
  for (const o of all) { o.traverse((m) => { if (m.isMesh) { m.castShadow = m.receiveShadow = true; m.frustumCulled = false; } }); heroShade(o); }
  for (const m of mats.values()) if (m.name.startsWith('PAINT_')) applyPaint(m, colors[m.name.slice(6)] || (m.name === 'PAINT_Gaiter' ? ['#23272c', '#3a4148', '#8b949c', '#f4f4f0'] : colors.Helmet));
  hero._gear = all; return holder;
}
