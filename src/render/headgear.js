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

// The open helmet comes in the length of the longest head (tools/blender/gear_head_fit.py); behind the ears every rider gets this share of it, so that the lining lies at the back of the head.
const SIZE = { kaan: 0.95, defne: 0.81, baran: 1, deniz: 0.86 };
// How far the adjusting wheel stands back (mm), so that it lies on the nape (gear_head_jaw.py)
const NAPE = { kaan: 11, defne: -1, baran: 15.5, deniz: 5.5 };
// Its strap was made for one hull round all heads: it hung round the throat, up to 36 mm below the chin. Here it lies on each head as if pulled tight. Nine places of it, from the divider below the ear
// to the middle under the chin, on the right side: where they were and where they come to lie (0.1 mm), and how they turn (axis times degrees). Worked out by tools/blender/gear_head_jaw.py; to be done anew when the jaw of a head changes.
const LOOP = [[-18, -592, 701], [25, -724, 648], [49, -839, 569], [75, -977, 522], [125, -1101, 475], [193, -1195, 391], [255, -1262, 274], [293, -1308, 141], [313, -1328, 0]], JAW = {
  kaan: [[-30, -520, 726, 5, -3, 5], [24, -638, 639, 0, -8, 6], [76, -750, 586, 4, -17, 6], [130, -866, 527, 22, -31, -6], [185, -965, 455, 27, -28, -22], [242, -1047, 361, 18, -23, -32], [303, -1130, 263, 9, -20, -34], [356, -1190, 142, 7, -10, -36], [377, -1214, 0, 0, 0, -52]],
  defne: [[-30, -460, 736, 23, -16, 4], [29, -550, 621, 17, -17, 5], [86, -635, 554, 18, -20, 8], [146, -721, 481, 31, -30, -3], [204, -802, 411, 26, -28, -17], [264, -886, 340, 15, -23, -28], [320, -954, 243, 11, -15, -31], [358, -995, 126, 8, -8, -34], [382, -1017, 0, 0, 0, -49]],
  baran: [[-30, -540, 754, -7, -10, 4], [28, -676, 667, -12, -14, 5], [84, -804, 641, -5, -19, 7], [146, -933, 593, 18, -30, -3], [205, -1039, 519, 28, -26, -21], [263, -1118, 409, 26, -16, -33], [318, -1173, 281, 17, -12, -32], [382, -1233, 153, 10, -8, -32], [405, -1248, 0, 0, 0, -47]],
  deniz: [[-30, -500, 750, 14, -1, 10], [27, -598, 623, 9, -5, 11], [82, -691, 557, 12, -11, 11], [139, -785, 484, 25, -24, -1], [193, -875, 415, 22, -24, -17], [248, -961, 337, 12, -22, -29], [301, -1044, 245, 5, -18, -34], [341, -1103, 132, 4, -9, -37], [356, -1128, 0, 0, 0, -53]],
};
function fitted(m, who) {
  const jaw = JAW[who], size = SIZE[who], straps = m.material.name === 'M_Black'; if (!straps && size === 1) return;
  const g = m.geometry, G = new THREE.BufferGeometry(), A = g.attributes, P = A.position.clone(), N = A.normal.clone(), v3 = () => new THREE.Vector3(), v = v3(), n = v3(), at = v3(), to = v3(), d = v3(), w = v3();
  const B = jaw.map((r, i) => { const ax = v3().set(r[3], r[4], r[5]), l = ax.length(); return { c: v3().fromArray(LOOP[i]).multiplyScalar(1e-4), to: v3().fromArray(r).multiplyScalar(1e-4), q: new THREE.Quaternion().setFromAxisAngle(ax.multiplyScalar(1 / (l || 1)), l * Math.PI / 180) }; });
  for (let i = 0; i < P.count; i++) {
    v.fromBufferAttribute(P, i); const s = v.z < 0 ? -1 : 1, { x, y } = v; v.z *= s;
    const leg = straps && y >= -0.047 && y <= 0.058 && v.z >= 0.05 && v.z <= 0.0845 && Math.abs(x - (x > -0.002 ? -0.002 + 0.362 * (y + 0.06) : -0.002 - 1.107 * (y + 0.06))) <= 0.012 && A.uv.getY(i) >= 0.33 && A.uv.getY(i) <= 0.43;
    const wheel = straps && x > -0.092 && x < -0.058 && y < 0.008 && v.z < (y < -0.046 ? 0.045 : 0.063) && A.uv.getY(i) < 0.1;
    if (straps && y < -0.047 && x >= -0.02 && x <= 0.05 && v.z <= 0.0845) {      // divider, strand and buckle: each corner goes with the places next to it
      n.fromBufferAttribute(N, i); n.z *= s; let sum = 0; to.set(0, 0, 0); w.set(0, 0, 0);
      for (const b of B) { const k = Math.exp(-v.distanceToSquared(b.c) / 7e-5) + 1e-12; sum += k; to.addScaledVector(at.copy(v).sub(b.c).applyQuaternion(b.q).add(b.to), k); w.addScaledVector(d.copy(n).applyQuaternion(b.q), k); }
      to.multiplyScalar(1 / sum); w.normalize(); P.setXYZ(i, to.x, to.y, to.z * s); N.setXYZ(i, w.x, w.y, w.z * s);
    } else if (leg) {                                                // the two legs: their lower ends follow the divider, the upper ones stay in the shell
      const top = x > -0.002 ? 0.056 : -0.004; d.copy(B[0].to).sub(B[0].c).multiplyScalar(THREE.MathUtils.clamp((top - y) / (top + 0.047), 0, 1)); P.setXYZ(i, x + d.x, y + d.y, (v.z + d.z) * s);
    } else if (x < -0.012 && (size !== 1 || wheel)) {                // shell, lining, goggle strap
      P.setX(i, -0.012 + (x + 0.012) * size - (wheel ? 0.001 * NAPE[who] * THREE.MathUtils.clamp(-y / 0.05, 0, 1) : 0)); n.fromBufferAttribute(N, i); n.x /= size; n.normalize(); N.setXYZ(i, n.x, n.y, n.z);
    }
  }
  for (const k in A) G.setAttribute(k, A[k]); G.setAttribute('position', P); G.setAttribute('normal', N); G.setIndex(g.index); G.userData = { ...g.userData, lighter: { ...g.userData.lighter, as: { position: A.position, normal: A.normal } } }; m.geometry = G; m.userData.own = true;      // `as`: the lighter version is worked out from the strap as it was made, so it is the same (and ready in simple.bin) for all heads
}

// Goggles are made for the wide opening of a full-face helmet: on the open one their ends come in behind the shell (the same numbers as narrow() in gear_head_fit.py, which does it with the end of their strap)
function slim(m) {
  const g = m.geometry, G = new THREE.BufferGeometry(), A = g.attributes, P = A.position.clone(), N = A.normal.clone(), n = new THREE.Vector3();
  for (let i = 0; i < P.count; i++) { const z = P.getZ(i), d = Math.abs(z) - 0.066; if (d <= 0) continue; const e = d + 0.014; P.setZ(i, z - Math.sign(z) * 0.42 * d * d / e); n.fromBufferAttribute(N, i); n.z /= 1 - 0.42 * d * (d + 0.028) / (e * e); n.normalize(); N.setXYZ(i, n.x, n.y, n.z); }
  for (const k in A) G.setAttribute(k, A[k]); G.setAttribute('position', P); G.setAttribute('normal', N); G.setIndex(g.index); m.geometry = G; m.userData.own = true;
}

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
  for (const n of names) { const o = item(n); if (OPEN.includes(helmet) && /^g/.test(n)) o.traverse((m) => m.isMesh && slim(m)); holder.add(o); } const before = new Set(); holder.traverse((m) => m.isMesh && before.add(m.geometry));
  weld(holder); holder.traverse((m) => { if (m.isMesh && !before.has(m.geometry)) m.userData.own = true; });      // one draw call per material
  // The lighter version for the ride (lists.js): at the usual 2.5 mm the shell came through the strap (2.2 mm) and lines of the paint slid; with loose normals a sliver of a groove was drawn across the shell and mirrored the sun. The black parts, half of all triangles, have no print and pay for it
  holder.traverse((m) => { if (m.isMesh) m.geometry.userData.lighter = m.material.name.startsWith('PAINT_') ? { err: m.material.name === 'PAINT_Helmet' ? 0.54 : 0.4, uv: 0.4, form: 0.04 } : m.material.name === 'M_Black' ? { err: 1.1, least: 24 } : null; });
  if (OPEN.includes(helmet) && JAW[who]) holder.traverse((m) => { if (m.isMesh && m.material.name !== 'M_Lens') fitted(m, who); });
  const off = rig.off.headCenter, R = rig.rest; holder.position.copy(off.p); holder.quaternion.copy(R.head.q).invert(); rig.bones[off.bone].add(holder); const all = [holder];

  if (head) { const f = hero.face = new Face(head, rig, off, { helmet: !!kit, open: OPEN.includes(helmet), veiled }); for (const m of f.meshes) { rig.root.add(m); heroShade(m, m.name !== 'FaceEyes'); f.soften(m, heroLight); } }
  for (const o of all) { o.traverse((m) => { if (m.isMesh) { m.receiveShadow = true; m.castShadow = m.material.name !== 'M_Lens'; m.frustumCulled = false; } }); heroShade(o); }      // light falls through the lens onto the eyes
  for (const m of mats.values()) if (m.name.startsWith('PAINT_')) { let c = colors[m.name.slice(6)] || colors.Helmet; if (helmet === 'karbon' && m.name === 'PAINT_Helmet' && c) c = [c[0], '#' + new THREE.Color(c[1]).lerp(COAL, 0.93).getHexString(), c[2], c[3]]; if (c) c = c.map(matte); applyPaint(m, c); crisp(m); }
  if (hero.face) all.push(...hero.face.meshes); hero._gear = all; return holder;
}
