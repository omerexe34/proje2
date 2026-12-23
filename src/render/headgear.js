// Helmet, goggles and face from the headgear kit (assets/models/gear_head.glb, docs/CONTRACT.md section 7) on any rider.
//   await wear(hero, { helmet: 'yaris', goggles: 'hafif', rider: 'kaan', colors: { Helmet: [c0, c1, c2, c3], Goggles: […] } }, 'assets/')
// helmet: yaris karbon hafif enduro retro pist (nothing = the rider's own headgear again); goggles: yaris retro hafif kalkan, or nothing.
// rider: whose face; without it the name that the rider's file carries (scene extras). Five draw calls: helmet, black parts, goggles, lens, face.
import * as THREE from 'three';
import { loadGLB } from '../core/assets.js';
import { applyPaint } from './paint.js';
import { heroShade } from './hero.js';
import { weld } from './weld.js';

export const OPEN = ['pist'];                              // open helmets: ears and neck show, the face stands in full light
const SKIN = {                                                       // skin, reddened skin and lips, hair, white of the eye
  kaan: ['#d9a27c', '#93422f', '#2a1c14', '#f1ece6'], defne: ['#ecbc9c', '#b04a46', '#3e261a', '#f3efea'],
  baran: ['#cd9a7c', '#8a4030', '#3c2416', '#efe9e2'], deniz: ['#c08a67', '#8e3f34', '#281c16', '#f1ece6'],
};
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

// Head of the rider: one mesh that bends between the bones of head and neck. Inside a closed helmet it stands in the shade of the shell.
function face(parts, material, rig, off, open) {
  const g = new THREE.BufferGeometry(), src = parts.map((p) => p.geometry), n = src.reduce((a, q) => a + q.attributes.position.count, 0), P = new Float32Array(n * 3), N = new Float32Array(n * 3), U = new Float32Array(n * 2), C = new Uint8Array(n * 4), I = new Uint8Array(n * 4), W = new Float32Array(n * 4), F = []; let v = 0;
  for (const p of parts) {
    const q = p.geometry.attributes, a = q.position, s = p.matrix, x = new THREE.Vector3(), nm = new THREE.Matrix3().getNormalMatrix(s); for (let i = 0; i < p.geometry.index.count; i++) F.push(p.geometry.index.getX(i) + v);
    for (let i = 0; i < a.count; i++, v++) {
      x.fromBufferAttribute(a, i).applyMatrix4(s).toArray(P, v * 3); let k = 1; if (!open) { const side = Math.min(1, Math.max(0, (Math.abs(x.z) - 0.034) / 0.034)), rim = Math.min(1, Math.max(0, (Math.abs(x.y + 0.005) - 0.026) / 0.04)), back = Math.min(1, Math.max(0, (0.088 - x.x) / 0.07)); k = 1 - 0.62 * Math.max(side * 0.8, rim * 0.62, back); }
      x.fromBufferAttribute(q.normal, i).applyMatrix3(nm).normalize().toArray(N, v * 3); U[v * 2] = q.uv.getX(i); U[v * 2 + 1] = q.uv.getY(i); for (let c = 0; c < 3; c++) C[v * 4 + c] = 255 * k * (q.color ? q.color.getComponent(i, c) : 1); C[v * 4 + 3] = 255;
      I[v * 4 + 1] = 1; W[v * 4 + 1] = q._neck ? q._neck.getX(i) : 0; W[v * 4] = 1 - W[v * 4 + 1];
    }
  }
  for (const [k, a, z] of [['position', P, 3], ['normal', N, 3], ['uv', U, 2], ['skinWeight', W, 4]]) g.setAttribute(k, new THREE.BufferAttribute(a, z)); g.setAttribute('color', new THREE.BufferAttribute(C, 4, true)); g.setAttribute('skinIndex', new THREE.BufferAttribute(I, 4)); g.setIndex(F);
  const R = rig.rest, one = new THREE.Vector3(1, 1, 1), at = new THREE.Matrix4().setPosition(off.p.clone().applyQuaternion(R.head.q).add(R.head.p)), inv = ['head', 'neck'].map((b) => new THREE.Matrix4().compose(R[b].p, R[b].q, one).invert().multiply(at));
  const m = new THREE.SkinnedMesh(g, material); m.name = 'Face'; m.userData.own = true; m.bind(new THREE.Skeleton([rig.bones.head, rig.bones.neck], inv), new THREE.Matrix4()); return m;
}

export async function wear(hero, { helmet, goggles, rider, colors = {} } = {}, base = 'assets/') {
  const rig = hero.rig, turn = hero._gearTurn = (hero._gearTurn || 0) + 1, S = hero.world?.stage?.pics && hero.world.stage, kit = helmet && (await loadGLB(`${base}models/gear_head.glb`, !!S)).scene;
  const who = SKIN[rider] ? rider : SKIN[rig.scene?.userData.rider] ? rig.scene.userData.rider : 'kaan', open = OPEN.includes(helmet), names = ['helmet_' + helmet], skin = (open ? ['face_', 'ears_'] : ['face_']).map((n) => n + who); if (goggles) names.push(...(goggles === 'kalkan' ? ['glasses_kalkan'] : ['goggles_' + goggles, 'strap_' + helmet]));
  if (kit && S) await S.put('hero', [...names, ...skin].map((n) => kit.getObjectByName(n)));       // the pictures of what is worn, before anything is taken off
  if (hero._gearTurn !== turn) return null;                          // another call came in while the file was loading
  hero._gear?.forEach((o) => { o.removeFromParent(); o.traverse((m) => { if (m.isMesh) { setTimeout(() => m.material.dispose(), 1500); /* later: the new gear takes over the finished shaders */ if (m.userData.own) m.geometry.dispose(); m.skeleton?.dispose(); } }); }); hero._gear = null;
  rig.root.traverse((o) => { if (o.isMesh && OWN.test(o.name)) o.visible = !kit; }); if (!kit) return null;

  const mats = new Map(), item = (n) => {                            // kit items share geometry; every rider has materials of his own
    const s = kit.getObjectByName(n); if (!s) { console.warn('headgear: no ' + n); return new THREE.Group(); }
    const o = s.clone(true); o.traverse((m) => { if (!m.isMesh) return; if (!mats.has(m.material)) { const c = m.material.clone(); c.userData = {}; mats.set(m.material, c); } m.material = mats.get(m.material); }); return o;
  };
  const holder = new THREE.Group(); holder.name = 'Headgear';
  for (const n of names) holder.add(item(n)); const before = new Set(); holder.traverse((m) => m.isMesh && before.add(m.geometry));
  weld(holder); holder.traverse((m) => { if (m.isMesh && !before.has(m.geometry)) m.userData.own = true; });      // one draw call per material
  const off = rig.off.headCenter, R = rig.rest; holder.position.copy(off.p); holder.quaternion.copy(R.head.q).invert(); rig.bones[off.bone].add(holder); const all = [holder];

  const parts = []; for (const n of skin) { const o = item(n); o.updateMatrixWorld(true); o.traverse((m) => { if (m.isMesh) { m.matrix.copy(m.matrixWorld); parts.push(m); } }); }
  if (parts.length) { const f = face(parts, parts[0].material, rig, off, open); rig.root.add(f); all.push(f); }
  for (const o of all) { o.traverse((m) => { if (m.isMesh) { m.castShadow = m.receiveShadow = true; m.frustumCulled = false; } }); heroShade(o); }
  for (const m of mats.values()) if (m.name.startsWith('PAINT_')) { const f = m.name === 'PAINT_Face'; let c = f ? SKIN[who] : colors[m.name.slice(6)] || colors.Helmet; if (helmet === 'karbon' && m.name === 'PAINT_Helmet' && c) c = [c[0], '#' + new THREE.Color(c[1]).lerp(COAL, 0.93).getHexString(), c[2], c[3]]; if (!f && c) c = c.map(matte); applyPaint(m, c); if (!f) crisp(m); }
  hero._gear = all; return holder;
}
