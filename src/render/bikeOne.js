// The bike in one piece. Its parts wear eleven materials, and each was a call of its own in every picture: on a phone that costs the page more than the triangles do. After weld.js everything
// already hangs on one set of bones; here all of it that is solid becomes one mesh with one material, and every point carries in the unused fourth number of its colour which of the old
// materials it belongs to. The shader looks at it once and does exactly what the old one did: the same pictures, colours and finishes, the same light (BODY in shine.js).
// The old materials stay in the rig (rig.mats) as what they were: painting, tyres, the number on the plate and the spring change them there, and the new one reads them as it is drawn.
// Spokes and brake discs become a second one, `thin`: spokes fade when the wheel turns fast, discs have holes. A shader that can leave a point out keeps the chip from skipping what lies hidden
// behind other parts, so all that is solid stays free of it, and it is drawn from the rear wheel to the front wheel: that is the way one looks at it in the ride.
// Not in here: the smeared wheels (transparent), the chain (copies of one link), the hoses (they bend).
import * as THREE from 'three';
import { patch } from './globals.js';
import { CRISP } from './paint.js';
import { BODY, SHINE } from './shine.js';
import { soilShade } from './mud.js';

const SLOT = { Rotor: 2, PAINT_Frame: 3, PAINT_Fork: 4, PAINT_Rim: 5, PAINT_Spring: 6, PAINT_Accent: 7, PAINT_Stanchion: 8, Plate: 9 };      // 0: parts of the frame file, 1: parts all bikes share (both `Parts`)
const SPIN = { value: 0 }, STILL = { value: new THREE.Vector2(0, 1) }, PLAIN = [{ value: new THREE.Color(1, 1, 1) }, { value: new THREE.Color(1, 1, 1) }];

const FRAME = 'uniform vec2 uNS; mat3 frameOf( vec3 p, vec3 n, vec2 uv ) { vec3 q0 = dFdx( p ), q1 = dFdy( p ), a = cross( q1, n ), b = cross( n, q0 ); vec2 s0 = dFdx( uv ), s1 = dFdy( uv ); vec3 T = a * s0.x + b * s1.x, B = a * s0.y + b * s1.y; float d = max( dot( T, T ), dot( B, B ) ), k = d == 0.0 ? 0.0 : inversesqrt( d ); return mat3( T * k, B * k, n ); }';
const PARS_F = /* glsl */`
uniform sampler2D uMB, uOB, uNB, uOA, uNA, uMF, uMK, uMR, uPl; uniform vec3 uPC[ 15 ], uTyL, uTyW; uniform vec4 uPF[ 13 ]; uniform float uPM[ 3 ], uSpin; uniform vec2 uRM[ 3 ];
#define uUvM paintM
${FRAME}`;
const MAP = /* glsl */`
  int slot = int( vColor.a * 255.0 + 0.5 ); bool painted = slot > 2 && slot < 7, bare = slot == 7 || slot == 8; vec2 rm = vec2( 0.3, 0.0 ); vec3 mapN = vec3( 0.0, 0.0, 1.0 ); vec4 paintFin = vec4( 0.0 ); float paintM = 1.0;
  if ( slot < 3 ) {                                                        // metal, rubber, plastic
    vec4 t, q; if ( slot == 0 ) { t = texture2D( map, vMapUv ); q = texture2D( uOA, vMapUv ); mapN = texture2D( uNA, vMapUv ).xyz; }
    else { t = texture2D( uMB, vMapUv ); q = texture2D( uOB, vMapUv ); mapN = texture2D( uNB, vMapUv ).xyz; }
    float y = 2.0 - 2.0 * q.r; rm = q.gb; diffuseColor.rgb *= t.rgb * mix( mix( vec3( 1.0 ), uTyW, min( y, 1.0 ) ), uTyL, max( y - 1.0, 0.0 ) );      // side wall and lettering of the tyres
  } else if ( painted ) {
    if ( slot == 6 ) { diffuseColor.rgb *= uPC[ 12 ]; paintFin = uPF[ 12 ]; }
    else {
      int k = ( slot - 3 ) * 4; vec3 paintMask = vec3( 0.0 ); vec2 size;
      if ( slot == 3 ) { paintMask = texture2D( uMF, vMapUv ).rgb; size = vec2( textureSize( uMF, 0 ) ); } else if ( slot == 4 ) { paintMask = texture2D( uMK, vMapUv ).rgb; size = vec2( textureSize( uMK, 0 ) ); }
      else { size = vec2( textureSize( uMR, 0 ) ); if ( uSpin > 0.01 ) { for ( int i = 0; i < 6; i ++ ) paintMask += texture2D( uMR, vMapUv + vec2( ( float( i ) - 2.5 ) / 6.0 * uSpin, 0.0 ), uSpin * 2.0 ).rgb; paintMask *= vec3( vec2( 1.0 - 0.7 * uSpin ), 1.0 ) / 6.0; } else paintMask = texture2D( uMR, vMapUv ).rgb; }      // the marks of a rim that turns fast run together
      ${CRISP('size')}
      diffuseColor.rgb *= mix( mix( mix( uPC[ k ], uPC[ k + 1 ], paintMask.r ), uPC[ k + 2 ], paintMask.g ), uPC[ k + 3 ], paintMask.b ); paintFin = mix( mix( mix( uPF[ k ], uPF[ k + 1 ], paintMask.r ), uPF[ k + 2 ], paintMask.g ), uPF[ k + 3 ], paintMask.b ); paintM = uPM[ slot - 3 ];
    }
  } else if ( bare ) { diffuseColor.rgb *= uPC[ slot + 6 ]; rm = uRM[ slot - 7 ]; } else { diffuseColor.rgb *= texture2D( uPl, vMapUv ).rgb; rm = uRM[ 2 ]; }`;
const BUMP = '{ mapN.xy = mapN.xy * 2.0 - 1.0; mapN.z = sqrt( saturate( 1.0 - dot( mapN.xy, mapN.xy ) ) ); mapN.xy *= uNS; normal = normalize( frameOf( - vViewPosition, normal, vMapUv ) * mapN ); }\n#include <normal_fragment_maps>', NORMAL = 'if ( slot < 3 ) ' + BUMP;
// The holes of a disc have an edge as soft as one point of the screen
const THIN_F = /* glsl */`
varying vec4 vDisc; uniform sampler2D uOB, uNB; uniform float uFade;
${FRAME}`, THIN = /* glsl */`
  bool disc = vColor.a * 255.0 > 1.5; vec4 t = texture2D( map, vMapUv ), q = texture2D( uOB, vMapUv ); vec3 mapN = texture2D( uNB, vMapUv ).xyz; vec2 rm = q.gb;
  float seen = disc ? clamp( ( t.a - 0.5 ) / max( fwidth( t.a ), 0.002 ) + 0.5, 0.0, 1.0 ) : uFade; if ( seen < 0.02 ) discard; diffuseColor.rgb *= t.rgb;`;

const see = (m, k) => ({ get value() { return m ? m[k] : null; } });
export class BikeSkin extends THREE.MeshStandardMaterial {
  copy(m) { super.copy(m); this.joins = m.joins; this.sees = m.sees; this.thin = m.thin; return this; }                // (the rival rides on copies that can fade, foe.js)
  // M: the old materials by their slot, rig: where spring and wheels keep their numbers, S: the old material of the spokes when this is the one for spokes and discs
  wear(M, rig, S = null) {
    const P = (i) => M[i]?.userData.paint, white = new THREE.Color(1, 1, 1), none = new THREE.Vector4(), four = (i, c) => [0, 1, 2, 3].map((j) => P(i)?.[c + j]?.value || (c === 'c' ? white : none)), two = (m) => new THREE.Vector2(m?.roughness ?? 0.4, m?.metalness ?? 0), A = M[0] || M[1], B = M[1] || M[0], T = rig.tyre || PLAIN;
    this.name = S ? 'Thin' : 'Bike'; this.vertexColors = true;
    if (S) { this.thin = this.transparent = true; this.map = B.map; this.joins = [B]; this.sees = { uOB: see(B, 'roughnessMap'), uNB: see(B, 'normalMap'), uNS: { value: B.normalScale }, uFade: { get value() { return S.visible ? S.opacity : 0; } } }; return this; }
    this.map = A.map; this.joins = M.filter(Boolean);
    this.sees = { uMB: see(B, 'map'), uOB: see(B, 'roughnessMap'), uNB: see(B, 'normalMap'), uOA: see(A, 'roughnessMap'), uNA: see(A, 'normalMap'), uMF: see(M[3], 'map'), uMK: see(M[4], 'map'), uMR: see(M[5], 'map'), uPl: see(M[9], 'map'), uTyL: T[0], uTyW: T[1], uSpin: rig.spin?.uk || SPIN, uCoil: rig.coil || STILL, uNS: { value: A.normalScale },
      uPC: { value: [...four(3, 'c'), ...four(4, 'c'), ...four(5, 'c'), four(6, 'c')[0], four(7, 'c')[0], four(8, 'c')[0]] }, uPF: { value: [...four(3, 'f'), ...four(4, 'f'), ...four(5, 'f'), four(6, 'f')[0]] }, uPM: { value: [3, 4, 5].map((i) => P(i)?.m?.value ?? 1) }, uRM: { value: [7, 8, 9].map((i) => two(M[i])) } };
    return this;
  }
  // Called by bikeShade (shine.js) in place of what it does with every other material of a bike
  shade({ low, dirty, light }) {
    this.userData.shine = this.userData.hero = true; const { sees, thin } = this;
    patch(this, (s) => {
      Object.assign(s.uniforms, SHINE, light, sees);
      s.vertexShader = thin ? s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec4 vDisc;').replace('#include <skinnormal_vertex>', '#include <skinnormal_vertex>\nvDisc = vec4( normalMatrix * ( skinMatrix * vec4( - position.y, position.x, 0.0, 0.0 ) ).xyz, length( position.xy ) );')
        : s.vertexShader.replace('#include <common>', '#include <common>\nuniform vec2 uCoil;')
          .replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\nfloat coil = abs( color.a * 255.0 - 6.0 ) < 0.5 ? 1.0 : 0.0; objectNormal.y /= mix( 1.0, uCoil.y, coil );')      // the wire of a pressed spring stays round (bikeRig.js)
          .replace('#include <begin_vertex>', '#include <begin_vertex>\ntransformed.y += normal.y * uCoil.x * coil;');
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>' + (thin ? THIN_F + BODY.PARS : PARS_F + BODY.PARS + '\n' + BODY.ROLL + (low ? '' : '\n' + BODY.HASH)))
        .replace('#include <map_fragment>', thin ? THIN : MAP).replace('#include <roughnessmap_fragment>', 'float roughnessFactor = rm.x;').replace('#include <metalnessmap_fragment>', 'float metalnessFactor = rm.y;').replace('#include <normal_fragment_maps>', thin ? BUMP : NORMAL)
        .replace('#include <lights_physical_fragment>', '').replace('#include <lights_fragment_begin>', BODY.LIGHT).replace('#include <lights_fragment_maps>', '').replace('#include <lights_fragment_end>', '').replace('#include <aomap_fragment>', '')
        .replace('#include <opaque_fragment>', (thin ? `${BODY.METAL('thin')}\ndiffuseColor.a = seen;` : `if ( painted ) ${BODY.PAINT(low, true)} else ${BODY.METAL('any')}`) + '\n#include <opaque_fragment>');
    }, 'bike' + (thin ? 't' : '') + (low ? 'l' : ''));
    if (dirty) soilShade(this, { own: thin || 'slot < 3', low });
  }
}

// From the rear wheel to the front wheel, 6 cm at a time (the order inside such a slice stays). row: the slice of every point
const rearFirst = (row) => (I) => {
  const n = I.length / 3, at = new Uint32Array(257), K = new Uint8Array(n), R = new I.constructor(I.length); for (let t = 0; t < n; t++) { K[t] = Math.min(row[I[t * 3]], row[I[t * 3 + 1]], row[I[t * 3 + 2]]); at[K[t] + 1]++; }
  for (let i = 1; i < 257; i++) at[i] += at[i - 1]; for (let t = 0; t < n; t++) { const j = at[K[t]]++ * 3; R[j] = I[t * 3]; R[j + 1] = I[t * 3 + 1]; R[j + 2] = I[t * 3 + 2]; } return R;
};
const S = { position: [Float32Array, 3], normal: [Float32Array, 3], uv: [Float32Array, 2], color: [Uint8Array, 4, true], skinIndex: [Uint8Array, 4], skinWeight: [Uint8Array, 4, true] };
// L: what weld() has made of the rig. → the mesh that takes the place of all solid ones, or null when there is nothing to join
export function join(rig, L) {
  const disc = L.find((o) => o.material.name === 'Rotor'), spokes = L.find((o) => o.material.name === 'Spokes'), M = [], take = []; for (const o of L) {
    const m = o.material, k = m.name === 'Parts' ? (disc && m.map === disc.material.map ? 1 : M[0] ? 1 : 0) : SLOT[m.name]; if (k === undefined || m.transparent || !o.geometry.attributes.color || (k < 2 && M[k])) continue; M[k] ||= m; take.push([o, k]);
  }
  if (take.length < 2 || !(M[0] || M[1])) return null; const { skeleton } = take[0][0], up = new THREE.Matrix4().copy(rig.root.matrixWorld).invert(), X0 = skeleton.bones.map((b) => { const e = new THREE.Matrix4().multiplyMatrices(up, b.matrixWorld).elements; return [e[0], e[4], e[8], e[12]]; });
  const pack = (take) => {
    const sum = (f) => take.reduce((a, [o]) => a + f(o.geometry), 0), nv = sum((g) => g.attributes.position.count), ni = sum((g) => g.index.count), G = new THREE.BufferGeometry(), I = nv > 65535 ? new Uint32Array(ni) : new Uint16Array(ni), X = {}, row = new Uint8Array(nv); for (const k in S) X[k] = new S[k][0](nv * S[k][1]);
    let v = 0, i = 0; for (const [o, k] of take) {
      const g = o.geometry, n = g.attributes.position.count, J = g.index; for (const q in S) if (g.attributes[q]) X[q].set(g.attributes[q].array, v * S[q][1]); for (let j = 0; j < n; j++) X.color[(v + j) * 4 + 3] = k; for (let j = 0; j < J.count; j++) I[i++] = J.getX(j) + v; v += n;
    }
    const P = X.position, B = X.skinIndex; for (let j = 0; j < nv; j++) { const e = X0[B[j * 4]]; row[j] = Math.max(0, Math.min(255, Math.round((e[0] * P[j * 3] + e[1] * P[j * 3 + 1] + e[2] * P[j * 3 + 2] + e[3] + 1) / 0.06))); }
    G.userData.order = rearFirst(row); for (const k in S) G.setAttribute(k, new THREE.BufferAttribute(X[k], S[k][1], !!S[k][2])); G.setIndex(new THREE.BufferAttribute(G.userData.order(I), 1)); return G;
  };
  const put = (name, G, m) => { const o = new THREE.SkinnedMesh(G, m); o.name = name; o.bind(skeleton, new THREE.Matrix4()); o.castShadow = o.receiveShadow = true; o.frustumCulled = false; rig.root.add(o); rig.mats.set(m, m); return o; }, gone = ([o]) => { o.removeFromParent(); o.geometry.dispose(); };
  const see2 = disc && spokes && M[1] && spokes.material.map === M[1].map && take.filter(([, k]) => k === 2), solid = see2 ? take.filter(([, k]) => k !== 2) : take; if (!see2 && disc) return null;
  const one = put('weld_Bike', pack(solid), new BikeSkin({ roughness: 1, metalness: 0 }).wear(M, rig)); solid.forEach(gone);
  if (see2) { const all = [[spokes, 1], ...see2], G = pack(all); see2.forEach(gone); spokes.geometry.dispose(); spokes.geometry = G; const m = new BikeSkin({ roughness: 1, metalness: 0 }).wear(M, rig, spokes.material); spokes.material = m; rig.mats.set(m, m); }      // (it stays the same thing in the tree: it is drawn before the smeared wheels)
  return one;
}
