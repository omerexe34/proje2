// The riders' own heads: assets/models/face_<rider>.glb (made by tools/human/rider_face.py), loaded only for who is needed.
//   const file = await faceFile('defne', base, packed);  file.scene has Skin (face and neck, ears, scalp in this order), Eyes, HairWorn (lashes, beard, what shows under a helmet), HairMass and HairFull (without a helmet: the closed mass and single locks over it)
//   hero.face = new Face(file, rig, off, { helmet, open, veiled });   .meshes go into rig.root (headgear.js)
//   hero.face.peek(camera place)   eyes behind goggles are drawn only while the camera stands in front of the face
//   hero.face.update(dt, …)    blinking, eyes, strain and joy: three morph targets and two bones, nothing is allocated
import * as THREE from 'three';
import { loadGLB } from '../core/assets.js';
import { patch } from './globals.js';
import { clamp, damp, smooth01 } from '../core/math.js';

export const FACES = ['kaan', 'defne', 'baran', 'deniz'];
export const faceFile = (who, base = 'assets/', packed = false) => loadGLB(`${base}models/face_${who}.glb`, packed);
const PARS = 'const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight';

// Skin: light that has wandered through it comes out red just past the edge of the shade. Blue channel of the roughness picture: how much bare skin there is (none on hair)
function skinShade(m) {
  patch(m, (s) => { s.fragmentShader = s.fragmentShader.replace('#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>
    float skinK = 0.0;
    void RE_Direct_Skin( ${PARS} ) {
      RE_Direct_Physical( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
      float d = dot( geometryNormal, directLight.direction ); vec3 w = vec3( 0.34, 0.12, 0.06 ) * skinK;
      reflectedLight.directDiffuse += ( clamp( ( d + w ) / ( 1.0 + w ), 0.0, 1.0 ) - saturate( d ) ) * directLight.color * BRDF_Lambert( material.diffuseColor );
    }
    #undef RE_Direct
    #define RE_Direct RE_Direct_Skin`).replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>
    skinK = texture2D( metalnessMap, vMetalnessMapUv ).b; float bareK = skinK * skinK;
    material.specularColor *= 0.01 + 0.99 * bareK; material.specularColorBlended *= 0.01 + 0.99 * bareK; material.specularF90 = 0.01 + 0.32 * bareK;      // painted roots, stubble and beard do not mirror the bright room: that made them grey; and the soft down on skin takes the hard mirror light away that ran along jaw and forehead`); }, 'skin5');
}

// Hair: strips with a picture of strands. The light runs along the strands (two bands, the second in the colour of the hair), strips have no dark back
function hairShade(m) {
  m.color.setScalar(1.6); m.alphaTest = 0.42; m.alphaToCoverage = true; m.transparent = false; m.side = THREE.DoubleSide; m.vertexColors = true;
  patch(m, (s) => { s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 flow; varying vec3 vFlow;').replace('#include <skinnormal_vertex>', '#include <skinnormal_vertex>\nvFlow = flow.xyz;\n#ifdef USE_SKINNING\n  vFlow = ( skinMatrix * vec4( vFlow, 0.0 ) ).xyz;\n#endif\nvFlow = normalMatrix * vFlow;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vFlow;').replace('#include <normal_fragment_begin>', THREE.ShaderChunk.normal_fragment_begin.replace('gl_FrontFacing ? 1.0 : - 1.0', '1.0')).replace('#include <map_fragment>', `#include <map_fragment>
    vec2 hairX = vMapUv * vec2( textureSize( map, 0 ) ), hairU = dFdx( hairX ), hairV = dFdy( hairX ); float hairM = 0.5 * log2( max( dot( hairU, hairU ), dot( hairV, hairV ) ) + 1e-6 );`)
    .replace('#include <alphatest_fragment>', `{ float a = min( 1.0, diffuseColor.a * ( 1.0 + 0.30 * max( 0.0, hairM ) ) ), s = clamp( ( diffuseColor.a - 0.45 ) / max( fwidth( diffuseColor.a ), 1e-3 ) + 0.5, 0.0, 1.0 );      // near by every strand has a clean edge, farther away the pixel is covered as far as there is hair in it: ends run out softly, no paper edges
      a = mix( s, a, clamp( hairM + 0.75, 0.0, 1.0 ) ); a += ( fract( 52.9829189 * fract( dot( floor( gl_FragCoord.xy ), vec2( 0.06711056, 0.00583715 ) ) ) ) - 0.5 ) * 0.22 * step( 0.03, a ) * step( a, 0.97 ); if ( a < 0.10 ) discard; diffuseColor.a = min( a, 1.0 ); }`)
    .replace('#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>
    vec3 hairT = vec3( 0.0, 1.0, 0.0 );
    void RE_Direct_Hair( ${PARS} ) {
      float d = dot( geometryNormal, directLight.direction ), w = clamp( ( d + 0.35 ) / 1.35, 0.0, 1.0 ), k = dot( material.diffuseColor, vec3( 1.6 ) ) - 0.12;
      reflectedLight.directDiffuse += directLight.color * w * w * BRDF_Lambert( material.diffuseColor );
      vec3 h = normalize( directLight.direction + geometryViewDir ); float a = dot( normalize( hairT + geometryNormal * ( 0.12 + k ) ), h ), b = dot( normalize( hairT - geometryNormal * ( 0.14 - k ) ), h );
      reflectedLight.directSpecular += directLight.color * smoothstep( -0.1, 0.5, d ) * ( 0.0015 * pow( max( 1.0 - a * a, 0.0 ), 55.0 ) + 0.50 * material.diffuseColor * pow( max( 1.0 - b * b, 0.0 ), 9.0 ) );
    }
    #undef RE_Direct
    #define RE_Direct RE_Direct_Hair`).replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>
    hairT = normalize( vFlow + vec3( 1e-6 ) ); material.specularColor = material.specularColorBlended = vec3( 0.002 ) + 0.45 * diffuseColor.rgb; material.specularF90 = 0.02;      // hair does not mirror the bright room: that made dark hair grey`); }, 'hair8');
}

const _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _e = new THREE.Euler();
const CALM = 0.12, GREET = 0.05;      // how far the lids are down when nothing happens (wide open eyes stare; they follow the eyes up and down); how much warmer the face gets for whoever looks at him in the workshop (every rider's own calm mouth is in the file; more than 0.1 parts the lips)

export class Face {
  // helmet: wears one; open: ears show; veiled: goggles in front of the eyes
  constructor(file, rig, off, { helmet = true, open = false, veiled = false } = {}) {
    const X = file.scene.userData, R = rig.rest.head, one = new THREE.Vector3(1, 1, 1), at = new THREE.Matrix4().setPosition(off.p.clone().applyQuaternion(R.q).add(R.p)), head = new THREE.Matrix4().compose(R.p, R.q, one), inv = [], bones = [];
    this.moods = [0, 0, 0]; this.meshes = []; this.eyes = []; this.t = 1.5; this.blink = 0; this.goal = new THREE.Vector3(); this.see = false; this.yaw = this.pitch = 0; this.home = R.q.clone(); this.back = R.q.clone().invert(); this.head = rig.bones.head;
    for (const n of X.bones) {
      const i = ['eyeL', 'eyeR'].indexOf(n); if (i < 0) { const b = rig.bones[n] ? n : 'head', r = rig.rest[b]; bones.push(rig.bones[b]); inv.push(new THREE.Matrix4().compose(r.p, r.q, one).invert().multiply(at)); continue; }
      const b = new THREE.Bone(); b.name = n; b.position.fromArray(X.eyes[i]).applyMatrix4(at).applyMatrix4(new THREE.Matrix4().copy(head).invert()); rig.bones.head.add(b); this.eyes.push(b); bones.push(b); inv.push(new THREE.Matrix4().multiplyMatrices(head, new THREE.Matrix4().setPosition(b.position)).invert().multiply(at));
    }
    this.mid = this.eyes.reduce((v, e) => v.addScaledVector(e.position, 1 / this.eyes.length), new THREE.Vector3());      // the middle between the eyes: from there he looks at the lens (from the joint of the head it was 3 degrees too high)
    const skeleton = this.skeleton = new THREE.Skeleton(bones, inv);
    for (const n of ['Skin', 'Eyes', 'HairWorn', ...(helmet ? [] : ['HairMass', 'HairFull'])]) { const s = file.scene.getObjectByName(n); if (!s) continue; s.updateMatrixWorld(true); const m = new THREE.SkinnedMesh(this._shape(s, n, helmet, open), this._paint(s.material, n)); m.name = n === 'Skin' ? 'Face' : 'Face' + n; m.userData.own = true; m.bind(skeleton, new THREE.Matrix4()); if (m.geometry.morphAttributes.position) m.morphTargetInfluences = this.moods; m.castShadow = n === 'Skin' || n === 'HairMass'; m.receiveShadow = true; m.frustumCulled = false; this.meshes.push(m); if (n === 'Eyes' && veiled) this.ball = m; }
  }
  // After heroShade: the cold rim light of the gear would lie like plastic on skin and grey on hair, so here it has a strength of its own
  soften(m, light) { const hair = m.name !== 'Face' && m.name !== 'FaceEyes', own = { value: light.uRimP.value.clone() }; own.value.x *= hair ? 0.03 : 0.17; own.value.z *= hair ? 0.45 : 0.8; patch(m.material, (s) => { s.uniforms.uRimP = own; }, 'rim'); }
  _paint(from, n) { const m = from.clone(); m.userData = {}; if (n === 'Skin') { m.vertexColors = true; skinShade(m); } else if (n !== 'Eyes') hairShade(m); else { m.envMapIntensity = 0.9; const M = this.moods, u = { get value() { return 0.94 * (1 - clamp((M[1] + M[2] - 0.12) * 4, 0, 1)); } };
    // The bright windows of the room do not lie on the eyes like stickers: they are mirrored only as strongly as the picture is light (not in iris, corners and under the lid)
    // Behind closed lips it is dark: teeth, tongue and throat (right half of the picture without its last quarter) shone through as a hair-thin light line
    patch(m, (s) => { s.uniforms.uShut = u; s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform float uShut;').replace('#include <map_fragment>', '#include <map_fragment>\nif ( vMapUv.x > 0.5 && vMapUv.x < 0.75 && vMapUv.y < 0.5 ) diffuseColor.rgb = pow( diffuseColor.rgb, vec3( 1.7 ) ) * 0.74;').replace('#include <lights_fragment_end>', '#include <lights_fragment_end>\nreflectedLight.indirectSpecular *= diffuseColor.r;').replace('#include <opaque_fragment>', 'outgoingLight *= 1.0 - uShut * step( 0.5, vMapUv.x ) * ( 1.0 - step( 0.75, vMapUv.x ) * step( 0.5, vMapUv.y ) );\n#include <opaque_fragment>'); }, 'mouth2'); } return m; }
  // The file has small numbers, the game wants metres; under a closed helmet the triangles of ears and scalp stay out and the sides stand in the shade of the shell
  _shape(s, n, helmet, open) {
    const g = new THREE.BufferGeometry(), a = s.geometry.attributes, k = a.position.count, P = new Float32Array(k * 3), N = new Float32Array(k * 3), U = new Float32Array(k * 2), I = new Uint8Array(k * 4), W = new Float32Array(k * 4), D = a._flow && new Int8Array(k * 4), M = s.matrixWorld, size = M.getMaxScaleOnAxis(), C = new Uint8Array(k * 4).fill(255);
    for (let i = 0; i < k; i++) {
      _p.fromBufferAttribute(a.position, i).applyMatrix4(M).toArray(P, i * 3); const x = _p.x, y = _p.y, z = _p.z; _p.fromBufferAttribute(a.normal, i).normalize().toArray(N, i * 3); U[i * 2] = a.uv.getX(i); U[i * 2 + 1] = a.uv.getY(i); for (let j = 0; j < 4; j++) { I[i * 4 + j] = a._bone.getComponent(i, j); W[i * 4 + j] = a._share.getComponent(i, j); } if (D) { D[i * 4] = a._flow.getX(i) * 127; D[i * 4 + 1] = a._flow.getY(i) * 127; D[i * 4 + 2] = a._flow.getZ(i) * 127; }
      let q = 1; if (helmet && !open) { const side = clamp((Math.abs(z) - 0.034) / 0.034, 0, 1), rim = clamp((Math.abs(y + 0.005) - 0.026) / 0.04, 0, 1), back = clamp((0.075 - x) / 0.07, 0, 1), low = smooth01((-0.085 - y) / 0.05); q = 1 - 0.58 * Math.max(side * 0.8, rim * 0.55, back) * (1 - low); } for (let j = 0; j < 3; j++) C[i * 4 + j] = 255 * q * (a.color ? a.color.getComponent(i, j) : 1);
    }
    // Teeth: the light went by the biting edges (the upper row looked down and was grey, the lower one looked up and was white); both rows look forward, round the arch
    if (n === 'Eyes') { const T = []; let far = 1e-6; for (let i = 0; i < k; i++) if (U[i * 2] > 0.5 && U[i * 2] < 0.75 && U[i * 2 + 1] < 0.5) { T.push(i); far = Math.max(far, Math.abs(P[i * 3 + 2])); } for (const i of T) { const q = P[i * 3 + 2] / far * 0.85; N[i * 3] = Math.sqrt(1 - q * q); N[i * 3 + 1] = 0.08; N[i * 3 + 2] = q; } }
    for (const [name, v, z, u] of [['position', P, 3], ['normal', N, 3], ['uv', U, 2], ['skinIndex', I, 4], ['skinWeight', W, 4], ['color', C, 4, true], ...(D ? [['flow', D, 4, true]] : [])]) g.setAttribute(name, new THREE.BufferAttribute(v, z, !!u));
    const L = s.geometry.morphAttributes.position; if (L) { g.morphTargetsRelative = true; g.morphAttributes.position = L.map((q) => { const o = new Float32Array(k * 3); for (let i = 0; i < k; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = q.getComponent(i, j) * size; return new THREE.BufferAttribute(o, 3); }); }
    const all = s.geometry.index.array, G = s.userData.groups; g.setIndex(new THREE.BufferAttribute(G && helmet ? all.slice(0, G[0] + (open ? G[1] : 0)) : all.slice(), 1)); return g;
  }
  peek(p) { if (this.ball) this.ball.visible = this.head.worldToLocal(_p.copy(p)).applyQuaternion(this.home).x > 0.02; }
  // Where he looks: a point in the world (the camera of the workshop), or null for straight ahead and into the turn
  look(p) { this.see = !!p; if (p) this.goal.copy(p); }
  // turn: into the curve (-1 … 1), strain and joy 0 … 1
  update(dt, turn = 0, strain = 0, joy = 0) {
    const M = this.moods; if (!(dt > 0)) return; this.t -= dt; if (this.t < 0) { this.t = this.blink > 0 ? 0 : 1.6 + 3.6 * Math.random(); this.blink = 0.19; if (Math.random() < 0.12) this.t = 0.32; } this.blink = Math.max(0, this.blink - dt);
    const b = this.blink / 0.19; const calm = clamp(CALM - 0.7 * this.pitch, 0, 0.35); M[0] = calm + (1 - calm) * (b > 0 ? smooth01(Math.min(1, Math.min(b * 1.7, (1 - b) * 3.2))) : 0); M[1] = damp(M[1], Math.max(joy, this.see ? GREET : 0), 5, dt); M[2] = damp(M[2], strain * (1 - joy), 4, dt);
    let yaw = turn * 0.30, pitch = 0; if (this.see) { this.head.worldToLocal(_p.copy(this.goal)).sub(this.mid).applyQuaternion(this.home); _p.normalize(); yaw = Math.atan2(_p.z, _p.x); pitch = Math.asin(clamp(_p.y, -1, 1)); if (Math.abs(yaw) > 0.95) { yaw = 0; pitch = 0; } yaw = clamp(yaw, -0.42, 0.42); pitch = clamp(pitch, -0.24, 0.20); }
    this.yaw = damp(this.yaw, yaw, 11, dt); this.pitch = damp(this.pitch, pitch, 11, dt); _q.setFromEuler(_e.set(0, -this.yaw, this.pitch, 'YZX')); _q.premultiply(this.back).multiply(this.home); for (const e of this.eyes) e.quaternion.copy(_q);
  }
  dispose() { for (const e of this.eyes) e.removeFromParent(); this.skeleton.dispose(); }
}
