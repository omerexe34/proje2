// Helmet and goggles from the headgear kit (assets/models/gear_head.glb, docs/CONTRACT.md section 7) and the rider's own head (assets/models/face_<rider>.glb, face.js) on any rider.
//   await wear(hero, { helmet: 'yaris', goggles: 'hafif', rider: 'kaan', colors: { Helmet: [c0, c1, c2, c3], Goggles: […] } }, 'assets/')
// helmet: yaris karbon hafif enduro retro pist (nothing = bare head with all his hair); goggles: yaris retro hafif kalkan, or nothing.
// rider: whose face; without it the name that the rider's file carries (scene extras). Six draw calls: helmet, black parts, goggles, lens, face, hair; behind goggles the eyes join them only while the camera stands before the face.
import * as THREE from 'three';
import { loadGLB } from '../core/assets.js';
import { applyPaint } from './paint.js';
import { heroLight, heroShade } from './hero.js';
import { weld } from './weld.js';
import { FACES, Face, faceFile } from './face.js';

export const OPEN = ['pist'];                              // open helmets: ears and neck show, the face stands in full light
const COAL = new THREE.Color('#14171a');                              // bare carbon stays black, the second colour only tints it
const OWN = /^(Helmet|HelmetTrim|Goggles|Lens)$/;


// Prints stay crisp close up: where the camera is nearer than one texel per pixel, the soft edges of the mask are steepened.
// Creases and recesses keep some of their shade in direct sun, so that the form reads on light paint too.
// The alpha channel of the mask is no transparency but the weave of bare carbon: its bright tows lift dark paint and shade light paint.
function crisp(m) {
  if (!m.map) return; const prev = m.onBeforeCompile, key = m.customProgramCacheKey() + '|crisp';
  m.onBeforeCompile = (s, r) => { prev?.call(m, s, r); s.fragmentShader = s.fragmentShader.replace('vec3 paintMask = texture2D( map, vMapUv ).rgb;', `vec3 paintMask = texture2D( map, vMapUv ).rgb; { vec2 tx = fwidth( vMapUv ) * vec2( textureSize( map, 0 ) ); paintMask = clamp( ( paintMask - 0.5 ) * clamp( 2.4 / max( tx.x, tx.y ), 1.0, 6.0 ) + 0.5, 0.0, 1.0 ); }`)
    .replace( 'diffuseColor.rgb *= paintCol;', `{ float w = clamp( ( 1.0 - texture2D( map, vMapUv ).a ) / 0.6, 0.0, 1.0 ); paintCol = mix( paintCol, paintCol * 0.62 + 0.032, w ); } diffuseColor.rgb *= paintCol;
      #ifdef USE_AOMAP
        diffuseColor.rgb *= 0.30 + 0.70 * smoothstep( 0.05, 0.98, texture2D( aoMap, vAoMapUv ).r );
      #endif` ); };
  m.customProgramCacheKey = () => key; m.needsUpdate = true;
}

// White paint reflects little more than half of the light, not nearly all of it: otherwise a white shell burns out in the sun and loses its creases.
const matte = (c) => { if (!c) return c; const q = new THREE.Color(c), v = Math.min(q.r, q.g, q.b); return v > 0.5 ? '#' + q.multiplyScalar((0.5 + (v - 0.5) * 0.16) / v).getHexString() : c; };

// Lenses: colour of the coating straight on, at an angle and along the surface; how much of the light it mirrors and how much of the eyes it shows straight on
const GLASS = { yaris: ['#ff5a26', '#ffa52e', '#ffd27a', 0.48, 0.40], hafif: ['#2f86f0', '#7a63ee', '#c9b4ff', 0.46, 0.42], retro: ['#ffe9c4', '#ffdca0', '#ffffff', 0.05, 0.84], kalkan: ['#35c98c', '#2b8fd8', '#a8d4ff', 0.42, 0.42] };

export async function wear(hero, { helmet, goggles, rider, colors = {} } = {}, base = 'assets/') {
  const rig = hero.rig, turn = hero._gearTurn = (hero._gearTurn || 0) + 1, S = hero.world?.stage?.pics && hero.world.stage, who = [rider, rig.scene?.userData.rider].find((n) => FACES.includes(n)) || 'kaan', veiled = !!(helmet && goggles);
  const [kit, head] = await Promise.all([helmet ? loadGLB(`${base}models/gear_head.glb`, !!S).then((g) => g.scene) : null, faceFile(who, base, !!S).catch((e) => { console.warn('face: ' + e.message); return null; })]), names = kit ? ['helmet_' + helmet] : []; if (kit && goggles) names.push(...(goggles === 'kalkan' ? ['glasses_kalkan'] : ['goggles_' + goggles, 'strap_' + helmet]));
  if (S) await S.put('hero', [...names.map((n) => kit.getObjectByName(n)), ...(head ? ['Skin', 'HairWorn', 'Eyes', ...(kit ? [] : ['HairMass', 'HairFull'])].map((n) => head.scene.getObjectByName(n)) : [])].filter(Boolean));       // the pictures of what is worn, before anything is taken off
  if (hero._gearTurn !== turn) return null;                          // another call came in while the file was loading
  hero._gear?.forEach((o) => { o.removeFromParent(); o.traverse((m) => { if (m.isMesh) { setTimeout(() => m.material.dispose(), 1500); /* later: the new gear takes over the finished shaders */ if (m.userData.own) m.geometry.dispose(); m.skeleton?.dispose(); } }); }); hero._gear = null; hero.face?.dispose(); hero.face = null;
  rig.root.traverse((o) => { if (o.isMesh && OWN.test(o.name)) o.visible = false; });

  const mats = new Map(), item = (n) => {                            // kit items share geometry; every rider has materials of his own
    const s = kit.getObjectByName(n); if (!s) { console.warn('headgear: no ' + n); return new THREE.Group(); }
    const o = s.clone(true); o.traverse((m) => { if (!m.isMesh) return; if (!mats.has(m.material)) { const c = m.material.clone(); c.userData = c.name === 'M_Lens' ? { glass: GLASS[goggles] } : {}; mats.set(m.material, c); } m.material = mats.get(m.material); }); return o;
  };
  const holder = new THREE.Group(); holder.name = 'Headgear';
  for (const n of names) holder.add(item(n)); const before = new Set(); holder.traverse((m) => m.isMesh && before.add(m.geometry));
  weld(holder); holder.traverse((m) => { if (m.isMesh && !before.has(m.geometry)) m.userData.own = true; });      // one draw call per material
  // The lighter version for the ride (lists.js): at the usual 2.5 mm the shell came through the strap (2.2 mm) and lines of the paint slid. The black parts, half of all triangles, have no print and pay for it
  holder.traverse((m) => { if (m.isMesh) m.geometry.userData.lighter = m.material.name.startsWith('PAINT_') ? { err: 0.48, uv: 0.4 } : m.material.name === 'M_Black' ? { least: 24 } : null; });
  const off = rig.off.headCenter, R = rig.rest; holder.position.copy(off.p); holder.quaternion.copy(R.head.q).invert(); rig.bones[off.bone].add(holder); const all = [holder];

  if (head) { const f = hero.face = new Face(head, rig, off, { helmet: !!kit, open: OPEN.includes(helmet), veiled }); for (const m of f.meshes) { rig.root.add(m); heroShade(m, m.name !== 'FaceEyes'); f.soften(m, heroLight); } }
  for (const o of all) { o.traverse((m) => { if (m.isMesh) { m.receiveShadow = true; m.castShadow = m.material.name !== 'M_Lens'; m.frustumCulled = false; } }); heroShade(o); }      // light falls through the lens onto the eyes
  for (const m of mats.values()) if (m.name.startsWith('PAINT_')) { let c = colors[m.name.slice(6)] || colors.Helmet; if (helmet === 'karbon' && m.name === 'PAINT_Helmet' && c) c = [c[0], '#' + new THREE.Color(c[1]).lerp(COAL, 0.93).getHexString(), c[2], c[3]]; if (c) c = c.map(matte); applyPaint(m, c); crisp(m); }
  if (hero.face) all.push(...hero.face.meshes); hero._gear = all; return holder;
}
