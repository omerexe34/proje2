// The rider and the bike on screen: turns the simulation into a full-body performance (stance, suspension, tricks, crash).
import * as THREE from 'three';
import { RiderRig, newPose } from './riderRig.js';
import { IDLE, RiderAnimator, applyBike, glide, newState } from './riderPoses.js';
import { Springs } from './springs.js';
import { TRICKS } from '../game/tricks.js';
import { WHEEL_R } from '../game/physics.js';
import { patch } from './globals.js';
import { weld } from './weld.js';
import { join } from './bikeOne.js';
import { breath } from './kits.js';
import { SOIL, soilShade } from './mud.js';
import { bikeShade } from './shine.js';
import { clamp, clamp01, damp, lerp, noise1, smooth01, TAU } from '../core/math.js';

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), Z = V(0, 0, 1), Y = V(0, 1, 0);
const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _q3 = new THREE.Quaternion(), _q4 = new THREE.Quaternion(), _a = V(), _b = V(), _c = V(), _m = new THREE.Matrix4();
const _d = V(), _e = V(), _v = V(), _f = V();
// Joints of the crash simulation ↔ bones
const BONES = { hips: 'hips', chest: 'chest', head: 'head', shR: 'upperArmR', elR: 'foreArmR', haR: 'handR', shL: 'upperArmL', elL: 'foreArmL', haL: 'handL', hiR: 'thighR', knR: 'shinR', anR: 'footR', hiL: 'thighL', knL: 'shinL', anL: 'footL' };

const SIDE2 = ['R', 'L'];
// Follows a wish that jumps (a finger, a landing) without a jump of its own: gathers speed and loses it again. rate: twice that of damp() for the same delay
const ease2 = (o, k, kv, to, rate, dt) => { if (!(dt > 0)) return o[k]; const x = o[k] - to, j = (o[kv] + x * rate) * dt, e = Math.exp(-rate * dt); o[kv] = (o[kv] - j * rate) * e; return (o[k] = to + (x + j) * e); };
// Fill and rim light that keep the hero readable in front of any scenery
export const heroLight = { uRim: { value: new THREE.Color('#cfe2ff') }, uRimP: { value: new THREE.Vector4(0.55, 3.0, 0.22, 0) }, uFold: { value: new THREE.Vector2(5, 1) } };
// Clear varnish over the paint of hard things: a sharp reflection of sky and houses and a small bright sun on top. Soft cloth has none.
const COAT = { PAINT_Helmet: 1, PAINT_Frame: 1, PAINT_Fork: 0.9, PAINT_Rim: 0.8, PAINT_Chest: 0.55, PAINT_Goggles: 0.35 };
// Tubes, rims and the ridges of a helmet carry a line of sun along them, not only a point (what is bright around the sun mirrors there, too)
const TUBE = /^PAINT_(Frame|Fork|Rim|Helmet)$/;
// Cloth, leather and rubber: the edge light follows the shape and not every fold, and takes the colour of the cloth; otherwise dark trousers look like wet vinyl
const CLOTH = /^(PAINT_(Jersey|Pants|Gloves|Shoes)|M_Body|M_Arms|M_Black)$/, WEAVE = { PAINT_Jersey: 0.7, PAINT_Pants: 1 };
// Bare metal: a second, sharper look at the surroundings with bright sky and dark horizon, and a small sun
const METAL = /^(Parts|Rotor|PAINT_Stanchion|PAINT_Accent)$/;
// Threads of the cloth (UV = metres / 1.4): twill, uneven yarn and soft patches, each fading out before it gets finer than a pixel
const weave = (k) => `{ vec2 w = vMapUv * 1400.0; float px = max( length( dFdx( w ) ), length( dFdy( w ) ) ), a = 1.0 - smoothstep( 1.1, 2.4, px ), b = 1.0 - smoothstep( 1.0, 2.4, px ), t = abs( fract( ( w.x + w.y ) / 3.4 ) - 0.5 ) * 4.0 - 1.0, y = 0.0;
  if ( b > 0.0 ) { vec2 c = floor( w / 1.8 ), f = w.yx / 38.0 + threadHash( c.xy ) * 7.0, i = floor( f ), u = f - i; u = u * u * ( 3.0 - 2.0 * u ); y = mix( threadHash( c + i * 17.0 ), threadHash( c + ( i + 1.0 ) * 17.0 ), u ).x + mix( threadHash( c + i * 17.0 ), threadHash( c + ( i + 1.0 ) * 17.0 ), u ).y - 1.0; }
  float d = ${k.toFixed(2)} * ( 0.10 * t * a + 0.17 * y * b ); diffuseColor.rgb *= 1.0 + d; }`;
// Lowest place of a picture on a part and 1 / its height
const spanOf = (g) => { const a = g.attributes.uv; let lo = 9, hi = -9; for (let i = 0; a && i < a.count; i++) { const v = a.getY(i); if (v < lo) lo = v; if (v > hi) hi = v; } return new THREE.Vector2(a ? lo : 0, a ? 1 / Math.max(1e-3, hi - lo) : 1); };
// The shade on the seat of the trousers was reckoned for a rider who stands: there the shirt covers it. Whenever he bends forward one saw the black inside of a tunnel instead of cloth in daylight:
// from the hem (its lowest point lies about 0.85 m high) two hands' breadths upwards it stays light, only deep under the shirt it gets dark
function seat(o) {
  const g = o.geometry, C = g.attributes.color, P = g.attributes.position; if (!C || g.userData.seat) return; g.userData.seat = true; let top = 0; for (let i = 0; i < P.count; i++) top = Math.max(top, P.getY(i)); const rim = top - 0.185 - 0.09;
  for (let i = 0; i < C.count; i++) { const y = P.getY(i); if (y < rim - 0.12) continue; const k = Math.min(1, Math.max(0, (y - rim - 0.13) / 0.16)), least = 0.95 - 0.4 * k * k * (3 - 2 * k); if (C.getX(i) < least) C.setXYZ(i, least, least, least); } C.needsUpdate = true;
  for (const m of [].concat(o.material)) m.aoMapIntensity = 0.5;
}
// Lens of the goggles: a tinted glass with a mirror coating, blended over what is really behind it (eyes, foam): straight on one looks in, along the surface it mirrors the
// surroundings, and the colour of the coating moves with the angle. Picture: red = coating, green = print, blue = bright edge. uLensP: mirror and see-through straight on
const GLASS = /* glsl */`{ vec3 v = geometryViewDir, cn = nonPerturbedNormal, up = ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz; float t = ( vMapUv.y - uLens.x ) * uLens.y, clean = 1.0;
        #ifdef SOIL
          cn = normalize( mix( cn, normal, min( 4.0 * soilB, 1.0 ) ) ); clean = 1.0 - soilC;
        #endif
        float e = 1.0 - clamp( dot( cn, v ), 0.0, 1.0 ), e3 = e * e * e, R = uLensP.x * ( 0.35 + 0.65 * glass.r ); vec3 tint = mix( mix( uLensA, uLensB, smoothstep( 0.0, 0.42, e + 0.30 * ( t - 0.35 ) ) ), uLensC, smoothstep( 0.35, 0.80, e ) ), lit = tint * 0.02;
        #ifdef USE_ENVMAP
          vec3 rf = getIBLRadiance( v, normalize( cn + up * ( 0.46 - 1.45 * t ) ), 0.05 ); float top = max( rf.r, max( rf.g, rf.b ) ); rf *= ( top < 0.4 ? 1.0 : ( 0.4 + 0.42 * ( 1.0 - exp( ( 0.4 - top ) * 1.4 ) ) ) / top ) * mix( 1.25, 0.60, smoothstep( 0.15, 0.95, t ) );      // bent up and down as well: sky and lamps in the upper third, the horizon, dark ground below. A lamp never burns out over the eyes
          lit += rf * mix( tint * R * 1.8 + 0.04, vec3( 1.0 ), 0.75 * e3 ) + ( 0.10 + 0.5 * rf ) * glass.b;
        #endif
        #if NUM_DIR_LIGHTS > 0
          vec3 ch = normalize( directLight.direction + v ); float nh = clamp( dot( cn, ch ), 0.0, 1.0 ); lit += directLight.color * ( 1.4 * pow( nh, 1600.0 ) + 0.09 * ( 0.3 + R ) * pow( nh, 90.0 ) );      // the sun, small and hard, in its glow
        #endif
        float shut = 1.0 - uLensP.y * ( 1.0 - 0.9 * smoothstep( 0.10, 0.85, e ) ); lit = mix( lit, vec3( 0.55 ) + 0.4 * lit, 0.8 * glass.g ); shut = max( shut, max( 0.8 * glass.g, 0.7 * glass.b ) );
        outgoingLight = mix( outgoingLight, lit, clean ); diffuseColor.a = mix( 1.0, shut, clean ); }`;
// dirty: also with mud and water on it (mud.js)
let low = false;
export function heroShade(root, dirty = true) {
  root.traverse((o) => { if (o.isSkinnedMesh && o.name === 'Pants') seat(o); });
  root.traverse((o) => { if (!o.isMesh) return; for (const m of Array.isArray(o.material) ? o.material : [o.material]) { if (m.userData.hero || !m.isMeshStandardMaterial) continue; m.userData.hero = true; const coat = COAT[m.name] || 0, cloth = CLOTH.test(m.name), metal = METAL.test(m.name), disc = m.name === 'Rotor', lens = m.name === 'M_Lens', tube = TUBE.test(m.name), soft1 = m.name === 'PAINT_Helmet' || m.name === 'PAINT_Goggles', gloss = m.name === 'PAINT_Helmet' ? '0.55' : '0.22', thread = m.map && WEAVE[m.name] || 0; if (m.name === 'PAINT_Pants') m.normalScale?.multiplyScalar(0.85);             // folds a little softer: their shaded sides drew grey lines
    const span = lens ? spanOf(o.geometry) : null, G = m.userData.glass || ['#ff7a3a', '#ffc46a', '#ffd9a0', 0.3, 0.4]; if (lens) { m.transparent = true; m.depthWrite = false; m.blending = THREE.CustomBlending; m.blendSrc = THREE.OneFactor; m.blendDst = THREE.OneMinusSrcAlphaFactor; } patch(m, (s) => { Object.assign(s.uniforms, heroLight); if (lens) Object.assign(s.uniforms, { uLens: { value: span }, uLensA: { value: new THREE.Color(G[0]) }, uLensB: { value: new THREE.Color(G[1]) }, uLensC: { value: new THREE.Color(G[2]) }, uLensP: { value: new THREE.Vector2(G[3], G[4]) } });
      if (m.name === 'PAINT_Pants') s.vertexShader = s.vertexShader.replace('#include <project_vertex>', '#include <project_vertex>\nfloat deep = 0.018 * smoothstep( 0.66, 0.74, position.y ) * smoothstep( -0.03, 0.03, position.x ); gl_Position.z = ( projectionMatrix[ 2 ][ 2 ] * ( mvPosition.z - deep ) + projectionMatrix[ 3 ][ 2 ] ) / ( deep - mvPosition.z ) * gl_Position.w;');      // the front of the waistband lies 18 mm deeper in the depth buffer: folds that rub through the shirt stay under it (not the cuffs: the socks would show through)
      if (disc) { s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec4 vDisc;').replace('#include <skinnormal_vertex>', '#include <skinnormal_vertex>\nvec3 around = vec3( - position.y, position.x, 0.0 );\n#ifdef USE_SKINNING\n  around = ( skinMatrix * vec4( around, 0.0 ) ).xyz;\n#endif\nvDisc = vec4( normalMatrix * around, length( position.xy ) );'); }
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform vec3 uRim; uniform vec4 uRimP; uniform vec2 uFold;' + (lens ? '\nuniform vec2 uLens, uLensP; uniform vec3 uLensA, uLensB, uLensC;' : '') + (disc ? '\nvarying vec4 vDisc;' : '') + (thread ? '\nvec2 threadHash( vec2 p ) { vec3 q = fract( p.xyx * vec3( 0.1031, 0.1030, 0.0973 ) ); q += dot( q, q.yzx + 33.33 ); return fract( ( q.xx + q.yz ) * q.zy ); }' : '')).replace('#include <roughnessmap_fragment>', (thread ? weave(thread) : lens ? 'vec3 glass = diffuseColor.rgb; diffuseColor.rgb = vec3( 0.02 );' : '') + '\n#include <roughnessmap_fragment>').replace('#include <opaque_fragment>', `
      ${lens ? GLASS : coat ? `{ vec3 cn = nonPerturbedNormal;
        #ifdef SOIL
          cn = normalize( mix( cn, normal, min( 4.0 * soilB, 1.0 ) ) );
        #endif
        float cv = clamp( dot( cn, geometryViewDir ), 0.0, 1.0 ), kk = ${coat.toFixed(2)} * ( 1.0 - smoothstep( 0.55, 0.85, roughnessFactor ) ), k;${soft1 ? ' vec3 cd = fwidth( cn ); float fine = min( 0.6, 1.6 * length( cd ) ); kk *= 1.0 - 0.8 * fine; cv = max( cv, 0.6 * min( 1.0, length( cd ) ) ); /* an edge that is only a pixel wide mirrors a soft picture, and never as strongly as a flat face seen from the side, otherwise it sparkles */' : ''}
        #ifdef SOIL
          kk *= 1.0 - soilC;
        #endif
        k = kk * ( 0.07 + 0.93 * pow( 1.0 - cv, 5.0 ) ); float ao = 1.0;
        #ifdef USE_AOMAP
          ao = ambientOcclusion;
        #endif
        #ifdef USE_ENVMAP
          vec3 rf = getIBLRadiance( geometryViewDir, cn, ${m.name === 'PAINT_Chest' ? '0.30' : soft1 ? '0.04 + fine' : '0.04'} ); ${m.name === 'PAINT_Chest' ? 'rf *= min( 1.0, 3.2 / max( rf.g, 0.01 ) ); /* moulded plastic is satin: below bright lamps the straps looked like foil */ ' : ''}rf *= 0.35 + 1.5 * smoothstep( 0.35, 1.3, rf.g );
          float lm = max( outgoingLight.r, max( outgoingLight.g, outgoingLight.b ) ); outgoingLight = outgoingLight * ( 1.0 - k ) / ( 1.0 + ${gloss} * kk * lm ) + rf * k * ao;      // the paint itself stays below full white, so the sun on it still shows
        #endif
        #if NUM_DIR_LIGHTS > 0
          vec3 ch = normalize( directLight.direction + geometryViewDir ); float nh = clamp( dot( cn, ch ), 0.0, 1.0 ); outgoingLight += directLight.color * kk * ( ${m.name === 'PAINT_Helmet' ? '1.3 * ( 1.0 - 0.85 * smoothstep( 0.05, 0.4, fine ) ) * pow( nh, 700.0 ) + 0.08 * pow( nh, 60.0 ) + 0.07 * pow( nh, 12.0 )' : '1.3 * pow( nh, 700.0 ) + 0.025 * pow( nh, 60.0 )'} );      // the sun, small and hard, in its glow
          ${tube ? `vec3 tx = dFdx( cn ) + dFdy( cn ), dp = dFdx( vViewPosition ) + dFdy( vViewPosition ), ax = normalize( cross( cn, tx ) + vec3( 1e-6 ) ), h2 = ch - ax * dot( ch, ax ); float hl = length( h2 );
          outgoingLight += directLight.color * kk * smoothstep( 7.0, 20.0, sqrt( dot( tx, tx ) / max( dot( dp, dp ), 1e-12 ) ) ) * 0.34 * pow( hl, 12.0 ) * pow( clamp( dot( cn, h2 ) / max( hl, 1e-3 ), 0.0, 1.0 ), 420.0 );` : ''}
        #endif
      }` : ''}
      ${metal ? `if ( metalnessFactor > 0.5 ) { float ao = 1.0;
        #ifdef USE_AOMAP
          ao = ambientOcclusion;
        #endif
        #ifdef USE_ENVMAP
          vec3 rf = getIBLRadiance( geometryViewDir, normal, roughnessFactor * 0.6 ); rf *= 0.30 + 1.6 * smoothstep( 0.35, 1.3, rf.g ); outgoingLight = mix( outgoingLight, rf * diffuseColor.rgb * ao, 0.6 );
        #endif
        #if NUM_DIR_LIGHTS > 0
          vec3 mh = normalize( directLight.direction + geometryViewDir ); outgoingLight += directLight.color * diffuseColor.rgb * ( 1.0 - smoothstep( 0.3, 0.6, roughnessFactor ) ) * 1.6 * pow( clamp( dot( normal, mh ), 0.0, 1.0 ), 300.0 );
          ${m.name === 'PAINT_Stanchion' ? `vec3 tx = dFdx( normal ) + dFdy( normal ), ax = normalize( cross( normal, tx ) + vec3( 1e-6 ) ); mh = normalize( mh - ax * dot( mh, ax ) ); float tv = clamp( dot( normal, geometryViewDir ), 0.0, 1.0 );   // a polished tube: one long line of sun, dark flanks
          outgoingLight = outgoingLight * ( 0.35 + 0.65 * smoothstep( 0.2, 0.75, tv ) ) + directLight.color * ( 0.25 + 0.75 * diffuseColor.rgb ) * 0.55 * pow( clamp( dot( normal, mh ), 0.0, 1.0 ), 140.0 ) * ao;` : ''}
          ${m.name === 'PAINT_Accent' ? `vec3 tx = dFdx( normal ) + dFdy( normal ); if ( dot( tx, tx ) > 1e-8 ) { vec3 ax = normalize( cross( normal, tx ) + vec3( 1e-6 ) ); mh = normalize( mh - ax * dot( mh, ax ) ); float tv = clamp( dot( normal, geometryViewDir ), 0.0, 1.0 );   // anodised and turned: a soft line of light along every ring and barrel, darker flanks
          outgoingLight = outgoingLight * ( 0.5 + 0.6 * smoothstep( 0.15, 0.85, tv ) ) + directLight.color * ( 0.22 + 0.78 * diffuseColor.rgb ) * ( 0.30 * pow( clamp( dot( normal, mh ), 0.0, 1.0 ), 40.0 ) + 0.35 * pow( clamp( dot( normal, mh ), 0.0, 1.0 ), 300.0 ) ) * ao; }` : ''}
          ${disc ? `if ( vDisc.w > 0.078 ) { vec3 t = normalize( vDisc.xyz ), up = ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz; vec3 sk = normalize( up + geometryViewDir );      // ground in circles: two bright fans run across the braking surface, one of the sun and a wide one of the sky
            float a = dot( t, mh ), c = dot( t, sk ), ring = 0.88 + 0.12 * sin( vDisc.w * 9000.0 ); outgoingLight = outgoingLight * ( 0.75 + 0.9 * pow( max( 0.0, 1.0 - c * c ), 6.0 ) ) * ring + directLight.color * 0.42 * pow( max( 0.0, 1.0 - a * a ), 60.0 ) * ring; }` : ''}
        #endif
      }` : ''}
      ${cloth ? `{ vec3 upv = ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz, key = normalize( upv * 0.8 + geometryViewDir * 0.45 + vec3( -0.45, 0.0, 0.0 ) ); float fo = dot( normal, key ) - dot( nonPerturbedNormal, key );      // folds, seams and hems stay visible in the shade too: a soft light from above left of the camera models them
        outgoingLight *= 1.0 + ${m.name === 'PAINT_Pants' ? '0.30 * tanh( fo * uFold.x * 1.5 )' : 'clamp( fo * uFold.x, -0.6, 0.7 )'};      // trousers: modelled folds are steep, a hard limit drew them as flat dark bands with an edge
        #ifdef USE_AOMAP
          outgoingLight *= mix( 1.0, ambientOcclusion, uFold.y );
        #endif
      }` : ''}
      ${lens ? '' : `{ vec3 rn = ${cloth ? 'nonPerturbedNormal' : 'normal'}; float nv = clamp( dot( rn, normalize( vViewPosition ) ), 0.0, 1.0 ); vec3 up = ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz; float r = pow( 1.0 - nv, uRimP.y ) * ( 0.45 + 0.55 * clamp( dot( rn, up ) + 0.35, 0.0, 1.0 ) );
        outgoingLight += uRim * r * uRimP.x * ${cloth ? '0.55 * ( 0.04 + 0.96 * diffuseColor.rgb )' : '( 0.25 + 0.75 * diffuseColor.rgb )'} + diffuseColor.rgb * uRim * uRimP.z * nv; }`}
      #include <opaque_fragment>`); }, 'hero' + coat + (lens ? 'g' : m.name === 'PAINT_Helmet' ? 'h' : tube ? 'u' : '') + (cloth ? 'c' : '') + (metal ? (m.name === 'PAINT_Stanchion' ? 't' : m.name === 'PAINT_Accent' ? 'a' : disc ? 'd' : 'm') : '') + (thread || '') + (m.name === 'PAINT_Pants' ? 'p' : ''));
    if (dirty) soilShade(m, { cloth, own: /^(Parts|Spokes|SpinDisc|Rotor|M_Rubber|M_Black|PAINT_Shoes)$/.test(m.name), low }); } });
}

// How rough a surface feels in the suspension (smooth cobbles = 1)
const ROUGH = { dirt: 1.1, grass: 0.8, rock: 1.3, wood: 0.3, sand: 0.5, snow: 0.4, ice: 0.1, cobble: 1, metal: 0.15, tile: 0.8, asphalt: 0.2, concrete: 0.25, stone: 0.4, water: 0.2 };
// Clothes that hang on the same bones share one skeleton: its matrices are worked out and sent to the graphics chip once per picture, not once per garment
function share(root) {
  const L = []; root.traverse((o) => { const s = o.isSkinnedMesh && o.skeleton; if (!s) return; const t = L.find((q) => q.bones.length === s.bones.length && q.bones.every((b, i) => b === s.bones[i]) && q.boneInverses.every((m, i) => m.equals(s.boneInverses[i]))); if (!t) L.push(s); else if (t !== s) { o.skeleton = t; s.dispose(); } });
}
const buzz = (p) => 0.62 * Math.sin(p) + 0.38 * Math.sin(p * 1.63 + 1.1) * Math.sin(p * 0.21);

// What he wants and what the springs do to him, together: never lower than the saddle allows, never longer than his legs
function soften(want, legs) { const c = want - legs / 0.12; return c > 1 ? 1 + 0.6 * (1 - Math.exp((1 - c) / 0.6)) : c < -0.7 ? -0.7 - 0.35 * (1 - Math.exp((c + 0.7) / 0.35)) : c; }

// The part of a turn that is left over: −½ … ½ of it
const part = (a) => a - TAU * Math.round(a / TAU);

export class Hero {
  constructor(rig, bike) {
    this.rig = rig; this.bike = bike; this.anim = new RiderAnimator(rig); this.root = new THREE.Group(); this.bikeHolder = new THREE.Group(); this.root.add(rig.root); this.bikeHolder.add(bike.root); this.group = new THREE.Group(); this.group.name = 'Hero'; this.group.add(this.root, this.bikeHolder); this._once(); this._outline(); this._up = 0; this._sh = { R: V(), L: V() };
    this.S = Object.assign(this.anim.S, newState()); this.look = { lean: 0, pedal: 0, brake: 0, idle: 1, cheer: 0, crouch: 0, steer: 0, flip: 0, air: 0, z: 0, tilt: 0, tiltV: 0, leanV: 0, pedalV: 0, brakeV: 0, steerV: 0, roll: 0, rollV: 0, whip: 0, whipV: 0, low: 0, lowV: 0 }; this.time = 0; this.pos = V(); this.mode = 'ride'; this.pts = {}; this.pose = newPose(); this.spinRear = this.spinFront = 0; this.sp = new Springs(); this._in = { brake: 0, pedal: 0, crank: 0, buzzR: 0, buzzF: 0 }; this._out = { rear: 0, front: 0, brake: 0, rearSpin: 0, frontSpin: 0 };
    this.group.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.frustumCulled = false; } }); bikeShade(bike.root, { low, light: heroLight }); heroShade(this.group);
  }
  // Loads rider and bike
  static async create(world, { rider = 'kaan', bike = 'dh', assets = 'assets/', riderUrl = null } = {}) {
    const { loadGLB } = await import('../core/assets.js'), { clone } = await import('three/addons/utils/SkeletonUtils.js'), S = world.stage?.pics && world.stage; let rig, bk; low = world.stage?.q.lod <= 0.5;
    { const g = await loadGLB(riderUrl || `${assets}models/rider_${rider}.glb`, !!S); await breath(); rig = new RiderRig(clone(g.scene)); share(rig.root); }
    await breath();
    bk = await Hero.bikeRig(bike, assets, !!S); await breath(); const h = new Hero(rig, bk); h.kind = `${rider}|${low}`; for (const o of [bk.nodes.Chain, bk.nodes.Hoses]) if (o) o.castShadow = false; if (S) await S.put('hero', [h.group]); world.scene.add(h.group); h.world = world; return h;
  }
  static async bikeRig(bike, assets = 'assets/', packed = false) {
    const { loadGLB, unpack } = await import('../core/assets.js'), [g, k] = await Promise.all([bike, 'parts'].map((f) => loadGLB(`${assets}models/bike_${f}.glb`, packed))), { BikeRig, fit } = await import('./bikeRig.js'), n = []; for (const q of [g, k]) q.scene.traverse((o) => { if (o.material?.name === 'Plate') n.push(o); }); await Promise.all(n.map(unpack)); await breath(); const whole = fit(g.scene.clone(true), k.scene.clone(true)); await breath(); const bk = new BikeRig(whole); await breath(); bk.G.bare ??= bike === 'dh'; /* aluminium: no carbon weave in its paints */ join(bk, weld(bk.root)); for (const o of [bk.nodes.Chain, bk.nodes.Hoses]) if (o) o.material = o.material.clone();       // no bones: with materials of their own no shader has to be looked up twice per picture
    return bk;
  }
  // Another bike under the same rider, who keeps everything he wears. → a stand-in: this hero, but with the new bike in a group of its own. It can be painted (gear.js, paintBike)
  // and prepared for the graphics chip like a hero; mount() then puts its bike under the rider, drop() throws it away
  async other(bike, assets = 'assets/') {
    const S = this.world?.stage?.pics && this.world.stage, bk = await Hero.bikeRig(bike, assets, !!S), h = Object.create(this); h.guest = true; h.bike = bk; h.bikeHolder = new THREE.Group(); h.bikeHolder.add(bk.root); h.root = new THREE.Group(); h.root.position.copy(this.root.position); h.root.quaternion.copy(this.root.quaternion); h.group = new THREE.Group(); h.group.add(h.root, h.bikeHolder); h._outline();
    bk.root.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.frustumCulled = false; } }); bikeShade(bk.root, { low, light: heroLight }); heroShade(h.group); for (const o of [bk.nodes.Chain, bk.nodes.Hoses]) if (o) o.castShadow = false; if (S) await S.put('hero', [h.group]); return h;
  }
  mount(h) { const old = this.bike; old.root.removeFromParent(); this.bike = h.bike; this._hull = h._hull; this.bikeHolder.add(h.bike.root); waste(old.root, this.group); old.dispose(); this._seatOf = ''; this.measured(); /* (its saddle has another height) */ }
  drop() { waste(this.group, Object.getPrototypeOf(this).group); this.bike.dispose(); }
  setVisible(v) { this.group.visible = v; }
  // Fresh from the wash. always: stays so (menu, garage)
  clean(always = false) { this.spotless = always; this.dirt = { mud: 0, wet: 0, dry: 0, tyre: 0 }; SOIL.uSoil.value.set(0, 0, 0, 0); }
  // Rolling over the ground at v m/s: water and mud under the wheels, damp (0..1); murk: how much soil is in the water. Mud grows with the way through it and
  // never quite covers everything, a clear puddle washes a little of it off; the wind dries the clothes in half a minute and the mud after them
  soil(dt, v, water, mud, damp, murk) {
    const D = this.dirt; if (!D || this.spotless || !(dt > 0)) return; const way = v * dt;
    D.mud += (1.06 - D.mud) * (mud * 0.020 + water * murk * 0.014 + damp * murk * 0.0004) * way - D.mud * water * (1 - murk) * 0.012 * way; D.tyre += ((1.15 - D.tyre) * mud * 0.7 + (0.5 * murk - D.tyre) * water * 0.3 - D.tyre * (1 - mud) * (1 - water) * 0.018) * Math.min(1, way);
    D.wet = clamp01(D.wet + (1 - D.wet) * ((water * 0.2 + mud * 0.012) * way + (this.world?.rain?.now || 0) * 0.2 * dt) - dt * (0.02 + 0.03 * D.wet)); D.dry = clamp01(D.dry + dt * (1 - 0.75 * D.wet) / 17 - D.dry * mud * 0.10 * way); SOIL.uSoil.value.set(D.mud, D.wet, D.dry, D.tyre);
  }

  // Something heavy fell into the wet right beside him: a lot at once
  splat(water, mud, power) { const D = this.dirt, k = Math.min(1.5, power); if (!D || this.spotless) return; D.mud += (1.06 - D.mud) * mud * 0.08 * k; D.tyre += Math.max(0, 1.15 - D.tyre) * mud * 0.4; D.wet += (1 - D.wet) * Math.min(1, (water * 0.35 + mud * 0.1) * k); SOIL.uSoil.value.set(D.mud, D.wet, D.dry, D.tyre); }

  // Lateral line on the trail: a slow weave gives the side view some depth
  line(x) { return 0.16 * noise1(x / 11, 91) + 0.05 * noise1(x / 3.7, 92); }

  // Eyes, lids and mouth (face.js): into the turn while riding, strain when he pedals, brakes or falls, joy at the finish and after a trick; in the workshop he looks at the camera
  _mien(run, dt) { const L = this.look, f = this.face, ride = run.state === 'ride', s = run.sim, happy = run.tricks?.cur ? 0.5 : 0; f.update(dt, clamp((this.turn || 0) * 2.4, -1, 1), run.state === 'crash' ? 1 : ride ? clamp01(0.12 + 0.45 * L.pedal + 0.4 * L.brake + (s.speed > 13 ? 0.2 : 0)) : 0, Math.max(L.cheer || 0, happy)); }
  update(run, dt) {
    if (this.face) { const cam = this.world?.stage?.camera; if (cam) this.face.peek(cam.position); this._mien(run, dt); }
    const s = run.sim, L = this.look, S = this.S, T = run.tricks; this.time += dt; S.time = this.time;
    if (run.state === 'crash' && run.ragdoll.active) { this._crash(run, dt); return; } if (this.was !== run || this.down) { this.was = run; this.down = false; this._fresh(); } this.mode = 'ride';
    const air = !s.grounded, v = s.speed, bb = s.bb(this._bb || (this._bb = {})), k = (a, b, r) => damp(a, b, r, dt), fell = run.state === 'crash';      // the moment of a fall: the game has already forgotten trick, spin and flip, the figure falls out of exactly the pose it had
    if (run.state === 'ready') { L.idle = 1; this._cr = IDLE; this._cw = 0; this._lv = null; } else L.idle = clamp01(L.idle + ((run.halt || run.state === 'finish') && !air && !fell && v < 1.4 ? dt : -dt) / 0.55); L.sad = clamp01((L.sad || 0) + (run.halt && !air && v < 1.8 ? dt : -dt) / 0.8); L.cheer = clamp01(L.cheer + (run.state === 'finish' && run.finishT > 0.8 ? dt : -dt) / 0.55); L.air = k(L.air, air ? 1 : 0, 9);
    const level = Math.asin(Math.sin(s.angle));      // (the physics counts whole turns on: after a flip the bike is as level as before it)
    const steps = this._steps(run.track, bb.x), go = this._drive(run, air, steps, dt), dir = run.hand ? (run.free ? run.ix || 0 : (run.prev.right ? 1 : 0) - (run.prev.left ? 1 : 0)) : 0, rl = this._vz === undefined || dt <= 0 ? 0 : (run.vz - this._vz) / dt; this._vz = run.vz;
    ease2(L, 'lean', 'leanV', air ? s.input.lean * 0.55 : s.input.lean, 18, dt);
    ease2(L, 'pedal', 'pedalV', go ? clamp01(1.25 - v / 16) : 0, 14, dt); ease2(L, 'brake', 'brakeV', s.input.brake && !air ? 1 : 0, 20, dt);
    const cur0 = !!T.cur, spin = Math.abs(s.spinAir) > 0.5 && air ? clamp(s.ch.w / 5, -1, 1) : 0; L.flip = k(L.flip, spin, 9);
    // the bar turns into the curve; small corrections on top, more at low speed and in the rough
    const wob = noise1(this.time * 1.7, 5) * 0.05 + noise1(this.time * 5.1, 6) * 0.03 * clamp01(v / 10); ease2(L, 'steer', 'steerV', air ? 0.05 * noise1(this.time * 1.3, 8) : wob * clamp(9 / (v + 2), 0.35, 1.6) + (s.skid || 0) * 0.10 * Math.sin(this.time * 17) - clamp(rl * 0.012 + run.vz * 0.055, -0.25, 0.25) * clamp(9 / (v + 2), 0.4, 1.3), 24, dt);
    // how far he is out of the turn again (0: in the middle of it, 1: round): the physics knows what is left of a flip; one made by leaning is round where the bike lies as it is going to land. From there on he opens up,
    // so that arms and body can be seen again, also when the bike turns on a bit too far
    if (!fell) { let left = 0; if (air) { const q = Math.abs(s.spinAir), e = (((s.landPred ? s.landPred.angle : 0) - s.ch.a) * Math.sign(s.spinAir) % TAU + TAU) % TAU; left = s.flip ? s.flip.left : q < 3.6 ? 9 : e > TAU - 1.7 ? 0 : e; } this._home = damp(this._home || 0, 1 - smooth01((left - 0.5) / 1.5), 14, dt); }
    S.lean = L.lean; S.pedal = L.pedal; S.brake = L.brake; S.steer = L.steer; S.idle = smooth01(L.idle); S.sad = smooth01(L.sad); S.cheer = smooth01(L.cheer); if (!fell) { const q = this._turned = air ? Math.abs(s.spinAir) : this._turned || 0, r = q % TAU, w = Math.abs(L.flip); S.tuck = w * 0.5 * (1 - Math.cos(r)) * (1 - this._home); S.flip = L.flip * (1 - 0.8 * this._home); S.tilt = ease2(L, 'tilt', 'tiltV', clamp(level, -0.75, 0.6) * (1 - w) * (cur0 ? 0.5 : 1), 18, dt); } S.speed = v; S.crank = this._crank(s, go, dt); S.air = L.air;
    // in a flip the bike lies a little across under him and all of it a little across the way, or the wheels line up into one black bar in front of body and face; straight again before the landing
    if (!fell) { const r = (this._turned || 0) % TAU; S.back = Math.max(0, L.flip) * smooth01(((this._turned || 0) - 0.10) / 0.50) * (1 - smooth01(((this._turned || 0) - 1.7) / 0.9)); S.style = L.flip * (this._turned > TAU ? 1 : smooth01((r - 0.25) / 1.3)) * (1 - this._home); }
    // the body lags behind hard accelerations of the bike, the head stays level
    const sa = Math.sin(s.angle), ca = Math.cos(s.angle), ax = clamp(s.accX * ca + s.accY * sa, -25, 25); S.hipX = damp(S.hipX, clamp(-ax * 0.0022, -0.05, 0.05), 10, dt); S.look = damp(S.look, clamp(level * 0.55, -0.42, 0.42) * (1 - Math.abs(L.flip)), 10, dt); S.roll = 0;
    // tricks
    const cur = T.cur && TRICKS[T.cur]; let yaw = fell ? this._yaw || 0 : 0; if (!fell) { S.trick = null; S.e = S.u = 0; }
    const q = fell ? null : this._flow(T, dt); if (q) { const c = TRICKS[q.id]; S.trick = c.pose; if (c.kind === 'hold') { S.e = q.x; S.hold = q.x > 0.9 ? (S.hold || 0) + dt : q.x > 0.5 ? S.hold : 0; S.seat = smooth01(q.seat); } else { S.u = q.x; S.e = 1; S.hold = S.seat = 0; if (q.id === 'spin') yaw = glide(q.x, 0.30, 0.34) * TAU; } } if (!fell) yaw += 0.20 * S.style; this._yaw = yaw;
    // place both on the trail
    const wv = run.hand ? 0.35 : 1, gl = this._glide(run, dt), vz = run.vz + gl.v + (this.asideV || 0), z = this.line(bb.x) * wv + run.z + (this.aside || 0) + gl.o, turn = this.turn = k(this.turn || 0, clamp(vz / Math.max(5, v), -0.55, 0.55), 10), dz = (this.line(bb.x + 0.5) - this.line(bb.x - 0.5)) * wv + turn; L.z = z;
    // on the ground he leans into the curve; in the air the lean of the lip stays, the key held tips the bike further and the rear swings out, and just before the ground it stands up again
    const free = air && !cur && !s.flip ? clamp01(((s.landPred ? s.landPred.t : 1) - 0.06) / 0.25) * (1 - Math.abs(L.flip)) : 0; S.lateral = this.roll = ease2(L, 'roll', 'rollV', air ? clamp(vz * 0.07 + dir * 0.18, -0.45, 0.45) * free : clamp(rl * 0.020 + vz * 0.045, -0.42, 0.42), air ? 10 + 18 * (1 - free) : 18, dt); S.whip = this.whip = ease2(L, 'whip', 'whipV', -clamp(vz * 0.05 + dir * 0.16, -0.32, 0.32) * free, free ? 7 : 20, dt); this.pos.set(bb.x, bb.y, z);
    // springs for the eye (springs.js): the wheels stay on the ground, the frame sinks between them, the body follows. In a hard landing the wheels of the simulation sink
    // into the ground for a moment: the picture lifts them out again, but for the finger's breadth by which the tyre is pressed flat
    const bz = this._buzz(s, v, steps, dt), I = this._in; I.brake = L.brake; I.pedal = L.pedal; I.crank = S.crank; I.buzzR = bz.r; I.buzzF = bz.f; const sp = this.sp.update(run, I, dt), h0 = this._p0 || 0, h1 = this._p1 || 0, most = fell ? 0 : 6 * dt, p0 = this._p0 = h0 + clamp(this._deep(s, 0, sp.flat) - h0, -most, most), p1 = this._p1 = h1 + clamp(this._deep(s, 1, sp.flat) - h1, -most, most) /* (a wheel that is inside the edge of a roof for one picture does not throw the bike up) */, lift = (p1 - p0) / 1.255, tilt = lift + sp.tilt; this.pos.y += p0 + 0.44 * lift;
    S.crouch = L.crouch = soften(ease2(L, 'low', 'lowV', this._want(s, air, sp.load), 26, dt), sp.legs); S.arms = clamp(sp.legs - sp.arms, -0.10, 0.12); S.rear = sp.rear; S.hipY = 0.8 * (bz.r * 0.65 + bz.f * 0.35);
    _q.setFromAxisAngle(Z, s.angle + tilt); if (yaw) _q.multiply(_q2.setFromAxisAngle(Y, yaw)); _q2.setFromAxisAngle(Y, -dz * 0.8); _q.premultiply(_q2); _q2.setFromAxisAngle(_a.set(1, 0, 0), clamp(-(dz - turn) * 0.9 * clamp01(v / 12), -0.12, 0.12) + this.roll); _q.multiply(_q2);
    // spins turn about the point between the wheels, not about the bottom bracket
    this.root.quaternion.copy(_q); this.root.position.copy(this.pos); this.root.position.x += sa * sp.low; this.root.position.y -= ca * sp.low; { const h = 0.33 * (1 - L.air); this.root.position.z += h * Math.sin(this.roll); this.root.position.y -= h * (1 - Math.cos(this.roll)); }      // leans about the tyres
    if (yaw) { _a.set(0.18, 0.35, 0); _b.copy(_a).applyAxisAngle(Y, yaw).sub(_a).applyAxisAngle(Z, s.angle); this.root.position.sub(_b); }
    if (S.idle) { _a.set(0.02, -0.3, -0.30).applyQuaternion(this.root.quaternion).add(this.root.position); _a.y = run.track.topBelow(_a.x, _a.y + 0.5); const g = clamp(_a.sub(this.root.position).applyQuaternion(_q2.copy(this.root.quaternion).invert()).y, -0.36, -0.15); S.ground = run.state === 'ready' || !(dt > 0) ? g : damp(S.ground, g, 12, dt); }      // (over an edge while he still rolls: the foot follows, the hips do not jump)
    // how much steeper than the bike's own line the riding camera looks (camera.js `_behind`: from 16 degrees above, it follows the slope of the way slowly and only by a third). Not in the middle of a flip
    const down = run.time < 1.1 && !run.crashes ? 0.68 * (1 - run.time / 1.1) : 0, above = 0.26 * down * down * (3 - 2 * down) * (1 - S.idle);      // (right after the start the camera still comes down from above: `intro` of the camera)
    { const w = clamp(s.ch.vy / Math.max(4, s.ch.vx), -0.9, 0.5); this._sl = this._sl === undefined ? w : damp(this._sl, w, 2.2, dt); const to = level + tilt + 0.28 - 0.35 * this._sl + clamp(s.ch.w, -4, 4) * 0.055 + above; if (L.view === undefined) { L.view = to; L.viewV = 0; } S.view = clamp(ease2(L, 'view', 'viewV', to, 30, dt), 0, 0.90); S.show = 1 - Math.abs(L.flip) * (1 - this._home);
      // the last part of a front flip is seen from above, and there the hands pass behind the elbows on their way down the picture: he rises over the bar in time, so that they come out below them sooner
      if (!fell) { const q = this._turned || 0, r = q % TAU; S.over = L.flip < 0 ? -L.flip * smooth01((S.view - 0.153) / 0.116) * Math.max(smooth01((r - 3.67) / 0.78), q > TAU ? 1 - smooth01(r / 1.2) : 0) : 0; } }
    // the line in which the player looks at him and what is up in the picture, both in the space of the bike: the elbows are placed so that he sees the forearms (riderRig.js `strain`)
    { const p = 0.42 - 0.35 * this._sl + above, q = _q2.copy(_q).invert(); S.eye.set(Math.cos(p), -Math.sin(p), 0).applyQuaternion(q); S.top.set(Math.sin(p), Math.cos(p), 0).applyQuaternion(q); S.see = 1; }
    const B = this.anim.solve(dt), O = this._out; O.rear = sp.rear; O.front = sp.front; O.brake = L.brake; O.rearSpin = -s.rw.a; O.frontSpin = -s.fw.a; applyBike(this.bike, B, O);
    this.bikeHolder.position.copy(this.root.position); this.bikeHolder.quaternion.copy(this.root.quaternion); this._walk(); this._wind(s, dt); this.group.still = this.group.parent?.isScene === true;
  }
  // All his 170 parts are where they belong when update() is over. three.js would go through every one of them once more when it draws the picture: it is let past them that one time
  _once() { const G = this.group, walk = G.updateMatrixWorld; G.still = false; G.updateMatrixWorld = function (force) { if (this.still) { this.still = false; return; } walk.call(this, force); }; }
  _walk() { this.group.still = false; this.group.updateMatrixWorld(true); }
  // Where he wants to have his body (0 = riding, 1 = low, -1 = stretched). Before a jump he goes down; in the air the legs push off, let the bike come up in the middle of the
  // flight and reach for the ground again. What a landing makes of it is up to the springs
  _want(s, air, load) {
    if (!air) return 0.95 * load; const t = s.airTime, tl = s.landPred ? s.landPred.t : 1, up = smooth01(t / 0.09) * (1 - smooth01((t - 0.14) / 0.26)), mid = smooth01((t - 0.18) / 0.3) * smooth01((tl - 0.34) / 0.3), down = smooth01(t / 0.3) * (1 - smooth01((tl - 0.05) / 0.36));
    return Math.max(-1, -(s.hopped ? 0.85 : 0.4) * up + 0.62 * mid - 0.72 * down);
  }
  // How far a wheel has to be lifted out of the ground
  _deep(s, i, flat) { let p = 0; const L = s.con[i]; for (let k = 0; k < L.length; k++) p = Math.max(p, (L[k].pen - 0.012 - 0.013 * flat) * L[k].ny); return s.contact[i] ? Math.min(p, 0.3) : 0; }
  // Another run or back on the bike after a crash: nothing of what was before is carried over
  _fresh() { const L = this.look; this.sp.reset(); if (this._tk) this._tk.id = null; this.anim.fresh = true; this.roll = this.whip = this.turn = L.tilt = L.tiltV = L.leanV = L.pedalV = L.brakeV = L.steerV = L.roll = L.rollV = L.whip = L.whipV = L.low = L.lowV = 0; this._vz = this._gl = this._sl = L.view = undefined; L.cheer = L.sad = L.flip = L.air = L.pedal = L.brake = L.lean = L.steer = 0; }
  _steps(T, x) { for (const f of T.features) if (f.type === 'stairs' && x > f.x0 - 1 && x < f.x1 + 0.6) return true; return false; }
  // Pedals only where somebody would: on the ground, not on stairs, not on the brakes, not crouched for a jump; without the player's push only below 11 m/s and not down a steep slope
  _drive(run, air, steps, dt) {
    const s = run.sim, I = s.input, on = this._go, push = I.pedal > 1, ok = run.state === 'ride' && !air && !steps && s.groundTime > 0.15 && s.cad > 0.4 && !I.brake && !s.jumpHeld && (push || (s.speed < (on ? 12 : 10.5) && (s.speed < 5 || Math.sin(s.angle) > (on ? -0.2 : -0.15))));
    this._gt = ok ? (this._gt || 0) + dt : 0; return (this._go = ok && this._gt > (push ? 0.05 : 0.2));
  }
  // The angle of the cranks: runs with the cadence, otherwise swings to the level position with his good foot, the right one, in front and stays there; the chain rests with it
  _crank(s, go, dt) {
    let c = this._cr ?? s.crank, w = this._cw || 0; const h = Math.min(dt, 0.05); if (go) { w = damp(w, s.cad, 9, h); c += w * h; this._lv = null; }
    else { const t = this._lv ?? (this._lv = Math.round((c + w * 0.14 + 0.7) / TAU) * TAU), n = Math.ceil(h / 0.017) || 1; for (let i = 0; i < n; i++) { w += (90 * (t - c) - 19 * w) * h / n; c += w * h / n; } }
    this._cw = w; return (this._cr = c);
  }
  // What the springs do between the big hits, for the eye only: the wheels stay on the ground, the bike trembles above them, and knees and elbows
  // take most of it. The front wheel meets every bump first. Never faster than 10 Hz, or it would only flicker
  _buzz(s, v, steps, dt) {
    const o = this._bz || (this._bz = { p: 0, a: 0, r: 0, f: 0, cr: 0, cf: 0 }), w = TAU * clamp(v * 0.75, 3, steps ? 9 : 10); o.p += w * dt; o.a = damp(o.a, (steps ? 0.017 : 0.0065 * (ROUGH[s.surface] ?? 0.6)) * clamp01((v - 1.5) / 7), 10, dt); o.cr = damp(o.cr, s.contact[0] ? 1 : 0, 14, dt); o.cf = damp(o.cf, s.contact[1] ? 1 : 0, 14, dt);
    o.f = o.a * o.cf * buzz(o.p); o.r = o.a * o.cr * buzz(o.p - w * 1.255 / Math.max(v, 4)); return o;
  }
  _wind(s, dt) { const w = this._w || (this._w = V()); w.set(-s.ch.vx * 2.2, -s.ch.vy * 1.2, 0); this.rig.updateTail(dt, w); this.rig.tail[0]?.updateMatrixWorld(true); }

  // World positions of all joints: starting point of the crash simulation
  joints() { this._walk(); for (const [j, b] of Object.entries(BONES)) { const p = this.pts[j] || (this.pts[j] = V()); p.setFromMatrixPosition(this.rig.bones[b].matrixWorld); } return this.pts; }

  _crash(run, dt) {
    const R = run.ragdoll, P = (n) => R.p[IDX[n]], p = this.pose, rig = this.rig, first = this.mode !== 'crash'; if (first) { this.mode = 'crash'; this.hand = 1; this._keep(); R.dress(this.thick); } this.down = true;
    // torso frame: up = hips → chest, right = left shoulder → right shoulder
    const h = P('hips'), c = P('chest'); _b.set(c.x - h.x, c.y - h.y, c.z - h.z).normalize(); _c.set(P('shR').x - P('shL').x + (P('hiR').x - P('hiL').x) * 0.6, P('shR').y - P('shL').y + (P('hiR').y - P('hiL').y) * 0.6, P('shR').z - P('shL').z + (P('hiR').z - P('hiL').z) * 0.6); _c.addScaledVector(_b, -_c.dot(_b)); if (_c.lengthSq() < 1e-6) _c.set(0, 0, 1); _c.normalize(); _a.crossVectors(_b, _c); _m.makeBasis(_a, _b, _c); this.root.quaternion.setFromRotationMatrix(_m); if (first) this._up = 0; const inv = _q4.copy(this.root.quaternion).invert(); let up = this._up; this.root.position.set(h.x, h.y + up, h.z);
    const L = (n, o) => o.set(P(n).x - h.x, P(n).y - h.y - up, P(n).z - h.z).applyQuaternion(inv);
    p.hips.set(0, 0, 0); p.hipPitch = p.chestPitch = 0.12; L('shR', p.handR.at); L('shL', p.handL.at); _a.copy(p.handR.at).sub(p.handL.at); p.torsoYaw = clamp(Math.atan2(_a.x, _a.z), -0.6, 0.6); p.torsoRoll = clamp(-Math.atan2(_a.y, Math.hypot(_a.x, _a.z)), -0.45, 0.45); L('hiR', _a); L('hiL', _b); _a.sub(_b); p.hipYaw = clamp(Math.atan2(_a.x, _a.z), -0.6, 0.6) - p.torsoYaw * 0.3; p.hipRoll = clamp(-Math.atan2(_a.y, Math.hypot(_a.x, _a.z)), -0.45, 0.45) - p.torsoRoll * 0.4;      // the twist between shoulders and hips
    L('head', _a); L('chest', _b); _a.sub(_b).normalize(); p.headPitch = clamp(Math.atan2(_a.x, _a.y) - 0.1, -0.8, 1.0); p.headYaw = 0; p.headRoll = clamp(_a.z, -0.5, 0.5); p.shoulderReach = 0.3; const open = (this.hand = damp(this.hand, 0.7, 3, dt)); if (first) { p.openR = this.anim.P.openR; p.openL = this.anim.P.openL; } p.openR = damp(p.openR, open, 18, dt); p.openL = damp(p.openL, open, 18, dt);
    for (const s of ['R', 'L']) { const H = p['hand' + s], F = p['foot' + s], el = p['elbow' + s], kn = p['knee' + s]; L('ha' + s, H.pos); L('an' + s, F.pos); H.free = F.free = true;
      L('sh' + s, _a); el.copy(L('el' + s, _b)).sub(_a.add(H.pos).multiplyScalar(0.5)); if (el.lengthSq() < 1e-4) el.set(-1, 0, s === 'R' ? 1 : -1); L('hi' + s, _a); kn.copy(L('kn' + s, _b)).sub(_a.add(F.pos).multiplyScalar(0.5)); if (kn.lengthSq() < 1e-4) kn.set(1, 0, 0);
      const sh = this._sh[s]; if (!first) _f.copy(sh).applyQuaternion(this.root.quaternion).add(this.root.position); this._bend('e' + s, first ? P('sh' + s) : _f, P('el' + s), P('ha' + s), dt, first, el, inv); this._bend('k' + s, P('hi' + s), P('kn' + s), P('an' + s), dt, first, kn, inv); }
    rig.apply(p); this._ease(first, dt);
    // What still lies in the ground between hips and chest lifts the whole body by the little that is missing, and lets it down again gently
    if (this._body && !first) {
      this._walk(); const d = this._under(run.track, this._body), to = clamp(up + d, 0, 0.12), was = up; up = this._up = damp(up, to, to > up ? 26 : 5, dt);
      if (Math.abs(up - was) > 1e-4) { this.root.position.y = h.y + up; _a.set(0, was - up, 0).applyQuaternion(inv); for (const s of SIDE2) { p['hand' + s].pos.add(_a); p['foot' + s].pos.add(_a); } rig.apply(p); this._ease(false, 0); }
    }
    for (const s of SIDE2) p['hand' + s].free = p['foot' + s].free = false;
    this.pos.set(h.x, h.y, h.z); this._loose(run, dt, first); this._tips(run.track, dt, first);
    for (const s of SIDE2) this._sh[s].setFromMatrixPosition(rig.bones['upperArm' + s].matrixWorld).sub(this.root.position).applyQuaternion(inv);
    { const o = rig.anchor.headCenter, q = P('head'); if (o) { _a.setFromMatrixPosition(o.matrixWorld); R.hat.x = _a.x - q.x; R.hat.y = _a.y - q.y; R.hat.z = _a.z - q.z; } }
    if (first && this._on !== run.track) { const T = this._on = run.track; this._floor = (x, y) => T.topBelow(x, y + 0.4); } this.rig.floor = this._floor; this.rig.updateTail(dt, null); this.rig.floor = null;
  }
  // The seat of the real trousers round the hip joint and the top of this bike's saddle, for the lowest place of the hips (riderPoses.js `_seat`) and for sitting while he waits. Once for every pair of clothes and bike
  // (not for a stand-in: the rider does not sit under its root, so every test pose was seen as he stood there in the last picture, and after the change he could hang up to the chest in the ground)
  measured() {
    if (this.guest) return; const A = this.anim, N = this.rig.bones, v = V(), c = V(), m = new THREE.Matrix4(), T = new Float32Array(11).fill(-1), pants = []; this.rig.root.traverse((o) => { if (o.isSkinnedMesh && o.name === 'Pants' && o.visible && o.geometry.attributes.skinIndex) pants.push(o); }); if (!pants.length) return;
    const key = pants.map((o) => o.geometry.uuid).join() + this.bike.root.uuid; if (this._seatOf === key) return; this._seatOf = key;
    this.bike.root.updateMatrixWorld(true); m.copy(this.bike.root.matrixWorld).invert(); this.bike.root.traverse((o) => { if (!o.isMesh || o.isInstancedMesh || /Chain|Hoses/.test(o.name)) return; const P = o.geometry.attributes.position, M = new THREE.Matrix4().multiplyMatrices(m, o.matrixWorld);
      for (let i = 0; i < P.count; i++) { v.fromBufferAttribute(P, i).applyMatrix4(M); if (Math.abs(v.z) > 0.035 || v.y < 0.47 || v.y > 0.60 || v.x < -0.31 || v.x > 0.005) continue; const k = Math.round((v.x + 0.30) / 0.03); if (v.y > T[k]) T[k] = v.y; } }); const h = []; for (let k = 0; k < 11; k++) if (T[k] > 0) h.push(k); if (h.length < 3) return; const k0 = h[0], k1 = h[h.length - 1]; T.x0 = k0 * 0.03 - 0.30; T.x1 = k1 * 0.03 - 0.30; for (let k = 0; k < 11; k++) if (T[k] < 0) T[k] = T[k < k0 ? k0 : k > k1 ? k1 : k - 1]; A.top = T;
    const pts = []; for (const o of pants) { const J = o.geometry.attributes.skinIndex, W = o.geometry.attributes.skinWeight, P = o.geometry.attributes.position; for (let i = 0; i < P.count; i += 2) { let k = 0; for (let q = 1; q < 4; q++) if (W.getComponent(i, q) > W.getComponent(i, k)) k = q; if (/^(hips|thigh[RL])$/.test(o.skeleton.bones[J.getComponent(i, k)].name) && Math.abs(P.getZ(i)) < 0.10) pts.push([o, i]); } }
    const kept = { ...A.S }, all = (pose, f) => { Object.assign(A.S, newState(), pose); A.fresh = true; A.solve(); this.root.updateMatrixWorld(true); m.copy(this.root.matrixWorld).invert(); c.setFromMatrixPosition(N.hips.matrixWorld).applyMatrix4(m); for (const [o, i] of pts) f(o.getVertexPosition(i, v).applyMatrix4(o.matrixWorld).applyMatrix4(m)); };
    // the outline seen from the pelvis: every 10 degrees the furthest point, in the poses in which he comes down on it
    const n = 20, far = new Float32Array(3 * n), O = new Float32Array(6 * n); A.out = null; for (const pose of [{ crouch: 1, crank: 1.6 }, { crouch: 1, crank: -1.6 }, { crouch: 1, lean: -1, crank: 1.6 }, { crouch: 1, lean: -1, crank: -1.6 }, { crouch: 1 }, { crouch: 1, lean: -1 }, { crouch: 0.6, tuck: 1, show: 0 }, { tuck: 0.9, flip: -0.95, crouch: 0.3, show: 0 }]) all(pose, (q) => { q.sub(c); const z = Math.abs(q.z), t = A.P.hipPitch, co = Math.cos(t), si = Math.sin(t), x = q.x * co - q.y * si, y = q.x * si + q.y * co, r = Math.hypot(x, y); let a = Math.atan2(y, x) * 57.296; if (a > 15) a -= 360; const k = Math.floor((a + 190) / 10); if (z > 0.07 || k < 0 || k >= n || r > 0.24 || q.x > (z < 0.03 ? 0.09 : 0.05)) return;
      for (const b of pose.crank ? (z < 0.03 ? [k + 2 * n] : []) : z < 0.03 ? [k, k + n, k + 2 * n] : [k + n]) if (r > far[b]) { far[b] = r; O[2 * b] = x; O[2 * b + 1] = y; } }); O.r = Math.max(...far); T.hi = Math.max(...T); A.out = O;
    // sitting: as high as the trousers need over the whole width of the saddle (it gets narrower to the front, and beside it the thighs hang down), hardly pressed in. The leg on the ground may have pulled him down: what counts is where he is, not where he was meant to be
    A.sit = 0.66; for (let i = 0; i < 3; i++) { let e = -1; all({ idle: 1, ground: -0.287, rear: 0.06 }, (q) => { q.sub(A.B.pos).sub(A.B.pivot).applyQuaternion(_q2.copy(A.B.quat).invert()).add(A.B.pivot); const k = Math.round((q.x + 0.30) / 0.03); const z = Math.abs(q.z); if (k >= 0 && k < 11 && T[k] > 0 && z < clamp(-0.35 * q.x, 0.02, 0.07)) e = Math.max(e, T[k] - q.y - 0.4 * Math.max(0, z - 0.03)); }); A.sit = A.P.hips.y + e - 0.005; }
    Object.assign(A.S, kept); A.fresh = true;
  }

  // How deep the outermost points of a part of the body (girth) are in the ground; negative: how much room there is
  _under(T, list) {
    let deep = -0.3; for (const o of list) {
      const e = o.b.matrixWorld.elements, P = o.p; let low = 1e9, k = 0; for (let i = 0; i < P.length; i += 3) { const y = e[1] * P[i] + e[5] * P[i + 1] + e[9] * P[i + 2]; if (y < low) { low = y; k = i; } }
      const x = e[0] * P[k] + e[4] * P[k + 1] + e[8] * P[k + 2] + e[12], y = low + e[13], d = T.topBelow(x, y + 0.42) - y; if (d < 0.42 && d > deep) deep = d;
    } return deep - 0.006;
  }
  // What of the dressed rider reaches furthest out in 26 directions, in the space of the bone that carries it: for the simulation of a fall (how thick he is around every joint) and for the look at it
  // (trunk, shoes, fists, helmet). Done after dressing: a fall has no time for it
  girth() {
    const PART = { hips: 'hips', spine1: 'spine1', spine2: 'spine2', chest: 'chest', clavR: 'clavR', clavL: 'clavL', thighR: 'thighR', kneeR: 'shinR', footR: 'footR', toeR: 'footR', footL: 'footL', toeL: 'footL', handR: 'handR', handL: 'handL' }, D = [], B = {}, v = V(), M = new Map(), N = this.rig.bones;
    for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-1, 0, 1]) { const l = Math.hypot(x, y, z); if (l) D.push([x / l, y / l, z / l]); } this.rig.root.updateMatrixWorld(true);
    this.rig.root.traverse((o) => { if (!o.isSkinnedMesh || !o.visible || !o.geometry.attributes.skinIndex) return; const A = o.geometry.attributes, S = o.skeleton, n = A.position.count, step = n > 6000 ? 7 : n > 1500 ? 4 : 2; M.clear();
      for (let i = 0; i < n; i += step) {
        let k = 0; for (let q = 1; q < 4; q++) if (A.skinWeight.getComponent(i, q) > A.skinWeight.getComponent(i, k)) k = q; const j = A.skinIndex.getComponent(i, k); let m = M.get(j);
        if (m === undefined) { const b = S.bones[j], t = PART[b.name] || (/^(helmet|goggles)/.test(b.name) || b.name === 'head' ? 'head' : ''), to = t && N[t]; m = to ? { to: B[t] || (B[t] = { b: to, m: D.map(() => [-1e9, 0, 0, 0]) }), x: new THREE.Matrix4().copy(to.matrixWorld).invert().multiply(b.matrixWorld).multiply(S.boneInverses[j]) } : null; M.set(j, m); }
        if (!m) continue; v.fromBufferAttribute(A.position, i).applyMatrix4(m.x); for (let q = 0; q < D.length; q++) { const e = D[q], w = e[0] * v.x + e[1] * v.y + e[2] * v.z, t = m.to.m[q]; if (w > t[0]) { t[0] = w; t[1] = v.x; t[2] = v.y; t[3] = v.z; } }
      } });
    if (!B.hips || !B.chest) return; this._body = ['hips', 'spine1', 'spine2', 'chest', 'clavR', 'clavL'].filter((n) => B[n]).map((n) => ({ b: B[n].b, p: new Float32Array(B[n].m.flatMap((m) => m.slice(1))) }));
    this._out3 = {}; for (const n of ['footR', 'footL', 'handR', 'handL', 'head']) if (B[n]) this._out3[n] = B[n].m.map((m) => V().set(m[1], m[2], m[3])); this._ends = null;
    const far = (n, x, y, z) => (B[n] ? B[n].m[D.findIndex((d) => d[0] === x && d[1] === y && d[2] === z)][0] : 0), round = (n) => (far(n, -1, 0, 0) + far(n, 1, 0, 0) + (far(n, 0, 0, 1) + far(n, 0, 0, -1)) / 2) / 3; this.thick = { hips: round('hips'), chest: round('chest') + 0.01, hi: far('thighR', 0, 0, 1), kn: far('shinR', 1, 0, 0), an: far('footR', 0, -1, 0) };
  }
  // Which way an elbow or a knee points. In a limb that is nearly straight the simulation says it with a few millimetres, and that turns from picture to picture: the straighter the limb,
  // the slower the joint follows, and it goes round the limb instead of through it. a, m, e: the three joints in the world; the answer is in `out`, in the space of the torso (inv)
  _bend(k, a, m, e, dt, first, out, inv) {
    const o = (this.bends ||= {})[k] || (this.bends[k] = V()), d = _d.set(e.x - a.x, e.y - a.y, e.z - a.z).normalize(), w = _e.set(m.x - a.x, m.y - a.y, m.z - a.z); w.addScaledVector(d, -w.dot(d)); const h = w.length(); if (h < 1e-5) w.copy(o); else w.divideScalar(h);
    if (first || o.lengthSq() < 0.5) o.copy(w); else {
      o.addScaledVector(d, -o.dot(d)); if (o.lengthSq() < 1e-4) o.copy(w); o.normalize(); const c = clamp(o.dot(w), -1, 1), to = Math.acos(c), by = Math.min(to, (1.5 + 24 * smooth01((h - 0.015) / 0.085)) * dt); if (to > 1e-4) { _v.crossVectors(o, w); if (_v.lengthSq() < 1e-8) _v.copy(d); o.applyQuaternion(_q3.setFromAxisAngle(_v.normalize(), by)); }
    } out.copy(o).applyQuaternion(inv);
  }
  // In the simulation a leg ends at the ankle and an arm at the wrist. What reaches further, the shoe and the fist, would go into the ground: there they bend up at the joint, and swing back when they are free
  _tips(T, dt, first) {
    const R = this.rig, L = this._ends || (this._ends = this._reach()); this._nod(T, dt, first);
    for (const o of L) {
      if (first) o.c.identity(); const b = R.bones[o.bone]; _a.setFromMatrixPosition(b.matrixWorld); b.getWorldQuaternion(_q); _q2.identity(); const s = clamp((T.topBelow(_a.x + 0.12, _a.y + 0.3) - T.topBelow(_a.x - 0.12, _a.y + 0.3)) / 0.24, -1, 1);
      for (let k = 0; k < 4; k++) {
        this._lowest(o.p, _q3.copy(_q2).multiply(_q), s, _b); const x = _a.x + _b.x, y = _a.y + _b.y, l = _b.length(), deep = T.topBelow(x, y + 0.4) + 0.004 - y; if (deep <= 0 || deep > 0.4) break;
        _c.crossVectors(_b, Y); if (_c.lengthSq() < 1e-6) break; const by = Math.asin(clamp((_b.y + deep) / l, -1, 0.97)) - Math.asin(clamp(_b.y / l, -1, 1)); _q2.premultiply(_q3.setFromAxisAngle(_c.normalize(), clamp(by, 0, 1.2)));
      }
      o.c.slerp(_q2, first ? 0 : 1 - Math.exp(-(Math.abs(_q2.w) < Math.abs(o.c.w) ? 55 : 18) * dt)); if (Math.abs(o.c.w) > 0.99999) continue; b.parent.getWorldQuaternion(_q3).invert(); b.quaternion.copy(_q3.multiply(o.c).multiply(_q)); b.updateMatrixWorld(true);
    }
  }
  // The point of an outline that lies deepest in a ground of slope s, turned by q
  _lowest(P, q, s, out) { let low = 1e9; for (let i = 0; i < P.length; i++) { _v.copy(P[i]).applyQuaternion(q); const y = _v.y - s * _v.x; if (y < low) { low = y; out.copy(_v); } } }
  // The helmet as well: where it would go into the ground the neck gives way. The place of the simulated head is that of a ball, the shown one follows the body and may lie a hand's breadth lower
  _nod(T, dt, first) {
    const R = this.rig, n = R.bones.neck, o = R.anchor.headCenter, c = this._neck || (this._neck = new THREE.Quaternion()), hat = this._out3?.head, hb = R.bones.head; if (!o) return; if (first) c.identity(); _a.setFromMatrixPosition(n.matrixWorld); const H = _d.setFromMatrixPosition(hat ? hb.matrixWorld : o.matrixWorld).sub(_a); _q2.identity(); if (hat) hb.getWorldQuaternion(_q);
    for (let k = 0; k < 3; k++) {
      let r = 0.165; _b.copy(H).applyQuaternion(_q2); if (hat) { this._lowest(hat, _q3.copy(_q2).multiply(_q), 0, _e); _b.add(_e); r = 0.004; } const x = _a.x + _b.x, y = _a.y + _b.y, l = _b.length(), deep = T.topBelow(x, y + 0.45) + r - y; if (deep < 0.002 || deep > 0.5) break; _c.crossVectors(_b, Y); if (_c.lengthSq() < 1e-6) break;
      _q2.premultiply(_q3.setFromAxisAngle(_c.normalize(), clamp(Math.asin(clamp((_b.y + deep) / l, -1, 0.97)) - Math.asin(clamp(_b.y / l, -1, 1)), 0, 0.4)));
    }
    c.slerp(_q2, first ? 0 : 1 - Math.exp(-(Math.abs(_q2.w) < Math.abs(c.w) ? 55 : 14) * dt)); if (Math.abs(c.w) > 0.99999) return; n.getWorldQuaternion(_q); n.parent.getWorldQuaternion(_q3).invert(); n.quaternion.copy(_q3.multiply(c).multiply(_q)); n.updateMatrixWorld(true);
  }
  // The furthest points of shoes (tip, heel) and fists as seen from the joint; c: how far they are bent now
  _reach() {
    const G = this._out3; if (G?.footR && G.handR) return ['footR', 'handR', 'footL', 'handL'].map((n) => ({ bone: n, c: new THREE.Quaternion(), p: G[n] }));
    const R = this.rig.rest, A = this.rig.off, o = []; for (const s of ['R', 'L']) { const f = R['foot' + s], h = f.p.y, q = f.q.clone().invert(), k = h / 0.102, z = R['toe' + s].p.z - f.p.z; o.push({ bone: 'foot' + s, c: new THREE.Quaternion(), p: [[0.215, -0.90], [-0.07, -0.98]].map(([x, y]) => V().set(x * k, y * h, z).applyQuaternion(q)) }, { bone: 'hand' + s, c: new THREE.Quaternion(), p: [A['grip' + s].p.clone().multiplyScalar(1.75)] }); } return o;
  }
  // The first picture of a fall is the last one of the ride: what the simulation would show differently in any joint is taken along and dies away within a quarter of a second
  // Where a roof ends the game takes him over to the lane beside it within a few pictures. For the eye he sets off gently and glides there: what the game moves him
  // beyond his own speed sideways is held back and given out again
  _glide(run, dt) {
    const x = run.sim.x, q = this._gl || (this._gl = { x, z: run.z, o: 0, v: 0 }), d = run.z - q.z, h = dt || 1 / 60, p = d - run.vz * h, m = 1.8 * h; if (Math.abs(x - q.x) > 2 || Math.abs(d) > 1.2) q.o = q.v = 0; else if (d) q.o -= p - clamp(p, -m, m);
    q.x = x; q.z = run.z; if (q.o || q.v) { const j = q.v + 26 * q.o, e = Math.exp(-26 * dt); q.o = (q.o + j * dt) * e; q.v = (q.v - 26 * j * dt) * e; if (Math.abs(q.o) < 1e-3 && Math.abs(q.v) < 1e-2) q.o = q.v = 0; } return q;
  }
  // The trick as the eye sees it. The numbers of the game run in straight lines with corners: out, back, faster when it gets late, gone at the moment of the landing. The figure follows them like
  // something that has weight: a pose swings out and back a finger's breadth of time later, wherever it was called back, and is home before the wheels are down; a spin that the landing cuts off goes on
  // to its end (or back, when it had hardly begun) instead of being there from one picture to the next. → { id, x: 0 … 1, seat } or null
  _flow(T, dt) {
    const q = this._tk || (this._tk = { id: null, x: 0, v: 0, u: 0, seat: 0, seatV: 0 }), on = T.cur, h = Math.min(dt, 0.05); if (on && on !== q.id) { q.id = on; q.x = q.v = q.u = q.seat = q.seatV = 0; } if (!q.id) return null;
    const c = TRICKS[q.id], live = on === q.id; if (h <= 0) return q;
    if (c.kind === 'hold') { const w = 44, d = q.x - (live ? T.e : 0), j = (q.v + d * w) * h, k = Math.exp(-w * h); q.x = clamp01(q.x - d + (d + j) * k); q.v = (q.v - j * w) * k; ease2(q, 'seat', 'seatV', live && q.id === 'super' ? T.seat || 0 : 0, 24, h); if (!live && q.x < 0.004) q.id = null; }
    else if (live) { let u = T.u; if (u < q.u - 0.5) { q.x -= 1; q.u -= 1; } const w = 14, r = (u - q.u) / h, d = q.x - q.u, j = (q.v - r + d * w) * h, k = Math.exp(-w * h); q.x = u + (d + j) * k; q.v = r + (q.v - r - j * w) * k; q.u = u; }
    else { const to = q.x > 0.36 ? 1 : 0, left = to - q.x, most = 1.5 / c.time; q.v = damp(q.v, clamp(left * 16, -most, most), 24, h); q.x += q.v * h; if (Math.abs(to - q.x) < 0.012) q.id = null; }
    return q.id ? q : null;
  }
  _keep() { const K = this._was || (this._was = this.rig.order.map(() => new THREE.Quaternion())); this.rig.order.forEach((o, i) => { if (o.up) K[i].copy(o.b.quaternion); else o.b.getWorldQuaternion(K[i]); }); }
  _ease(first, dt) {
    const w = this._left = first ? 1 : this._left * Math.exp(-11 * dt); if (w < 0.004) return; const K = this._was, O = this.rig.order;
    for (let i = 0; i < O.length; i++) {
      const q = O[i].b.quaternion, D = K[i]; if (O[i].up) { if (first) D.multiply(_q.copy(q).invert()); q.premultiply(_q.identity().slerp(D, w)); continue; }
      O[i].b.parent.getWorldQuaternion(_q3); if (first) D.multiply(_q.copy(_q3).multiply(q).invert()); q.premultiply(_q3).premultiply(_q.identity().slerp(D, w)).premultiply(_q3.invert());      // the hips turn in the world, everything else about its parent
    }
  }
  // The loose bike lies down on its side; its frame lies on the handlebar, not in the ground. It starts exactly as it was ridden (place, lean, bar, cranks, a whip half way round,
  // travel of the springs) and passes into the simulation from there. Out of the ground it comes slowly
  _loose(run, dt, first) {
    const K = run.loose, s = run.sim, H = this.bikeHolder, R = this.bike.root, B = this.anim.B, O = this._lb || (this._lb = { p: V(), q: new THREE.Quaternion(), up: 0, rear: 0, front: 0, steer: 0, whip: 0, wr: 0, wf: 0 });
    _q.setFromAxisAngle(Y, K.yaw).multiply(_q2.setFromAxisAngle(Z, K.a)).multiply(_q2.setFromAxisAngle(_a.set(1, 0, 0), K.roll)); _b.set(K.x, K.y, K.z);
    if (first) { R.matrixWorld.decompose(O.p, _q2, _c); O.p.sub(_b); if (O.p.lengthSq() > 1) O.p.set(0, 0, 0); O.q.copy(_q).invert().premultiply(_q2); O.up = 0; O.rear = this.sp.rear; O.front = this.sp.front; O.steer = part(B.steer + B.bar); O.whip = part(B.whip); O.wr = clamp(-s.rw.w, 0, 60); O.wf = clamp(-s.fw.w, 0, 60); this.spinRear = -s.rw.a; this.spinFront = -s.fw.a; }
    const e = Math.exp(-7 * dt), d = 1.5 * dt, w = Math.exp(-1.6 * dt); O.p.multiplyScalar(e); O.q.slerp(_q2.identity(), 1 - e); O.whip *= e; O.rear = Math.max(0.02, O.rear - d); O.front = Math.max(0.02, O.front - d); O.steer = damp(O.steer, 0.5 * Math.min(1, Math.abs(K.roll) / 1.26) * Math.sign(K.roll || 1), 7, dt); this.spinRear += (O.wr *= w) * dt; this.spinFront += (O.wf *= w) * dt;
    H.position.copy(_b).add(O.p); H.quaternion.copy(O.q).multiply(_q); R.position.set(0, 0, 0); R.quaternion.identity(); this.bike.set({ rear: O.rear, front: O.front, steer: O.steer, whip: O.whip, crank: B.crank, pedalR: B.pedalR, pedalL: B.pedalL, rearSpin: this.spinRear, frontSpin: this.spinFront });
    this._walk(); O.up += clamp(this._sunk(run.track) - O.up, -1.5 * dt, 2.5 * dt); if (O.up > 0) { H.position.y += O.up; H.updateMatrixWorld(true); }
  }

  // The outermost points of every moving part of the bike; found while loading, a crash has no time for it
  _outline() {
    const D = [], parts = {}; for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-0.5, 0.5]) { const l = Math.hypot(x, y, z); D.push([x / l, y / l, z / l]); }
    this.bikeHolder.traverse((o) => { const A = o.isSkinnedMesh && o.visible && o.geometry.attributes; if (!A) return;
      for (let i = 0; i < A.position.count; i++) { const n = o.skeleton.bones[A.skinIndex.getX(i)].name, best = parts[n] || (parts[n] = D.map(() => [-1e9])), x = A.position.getX(i), y = A.position.getY(i), z = A.position.getZ(i); for (let k = 0; k < D.length; k++) { const v = D[k][0] * x + D[k][1] * y + D[k][2] * z; if (v > best[k][0]) best[k] = [v, o, i]; } } });
    this._hull = Object.values(parts).flat().filter((b, k, a) => a.findIndex((c) => c[1] === b[1] && c[2] === b[2]) === k).map((b) => [b[1], b[2]]);
  }
  // How deep the lowest point of the loose bike is in the ground (_outline)
  _sunk(T) {
    if (!this._hull) this._outline();
    let up = 0; for (const [o, i] of this._hull) { o.getVertexPosition(i, _a).applyMatrix4(o.matrixWorld); const g = T.topBelow(_a.x, _a.y + 1) + 0.01 - _a.y; if (g > up) up = g; } return Math.min(up, 1);
  }

  // The pose in which mud flies (mud.js): standing on level pedals, bar straight. back: everything as it was before
  ridingPose(back = false) {
    const S = this.S; if (back) { Object.assign(S, this._kept); return; } this._kept = { ...S }; Object.assign(S, newState(), { crouch: 0.15 }); const B = this.anim.solve(); applyBike(this.bike, B, { rear: 0.06, front: 0.05 });
    this.bikeHolder.position.copy(this.root.position); this.bikeHolder.quaternion.copy(this.root.quaternion); this._walk();
  }
  // Frozen riding pose for pictures (dev/world.html)
  static(s, a, pose = {}) { Object.assign(this.S, newState(), { crouch: 0.15, speed: s.speed, look: a * 0.5 }, pose); const c = Math.cos(a), n = Math.sin(a), r = WHEEL_R - 0.36 + 0.31; this.root.position.set(s.x - n * 0, s.y - 0.9 + r / c, 0); this.root.quaternion.setFromAxisAngle(Z, a); const B = this.anim.solve(); applyBike(this.bike, B, { rear: 0.06, front: 0.05, rearSpin: 0.4, frontSpin: 1.1 }); this.bikeHolder.position.copy(this.root.position); this.bikeHolder.quaternion.copy(this.root.quaternion); this._walk(); }
  // stay: the hero who comes after him. What he uses too stays on the graphics chip, otherwise it would be made again in the first picture of the ride
  dispose(stay) { this.group.removeFromParent(); waste(this.group, stay?.group); this.bike.dispose?.(); }
}
// Takes the meshes below `root` off the graphics chip, but for the materials, shapes and lists of points that `stay` still uses. (What is shared with the loaded file
// only loses its copy on the chip and comes back by itself when it is needed)
function waste(root, stay) {
  const keep = new Set(), points = (g) => [g.index, ...Object.values(g.attributes)]; stay?.traverse((o) => { if (!o.isMesh) return; keep.add(o.geometry).add(o.skeleton); for (const a of points(o.geometry)) keep.add(a); for (const m of [].concat(o.material || [])) keep.add(m); });
  root.traverse((o) => { if (!o.isMesh) return; const g = o.geometry; if (g && !keep.has(g)) { if (keep.has(g.index)) g.setIndex(null); for (const k in g.attributes) if (keep.has(g.attributes[k])) g.deleteAttribute(k); g.dispose(); } if (o.skeleton && !keep.has(o.skeleton)) o.skeleton.dispose(); for (const m of [].concat(o.material || [])) if (!keep.has(m)) m.dispose(); });
}
import { JOINTS } from '../game/ragdoll.js';
const IDX = Object.fromEntries(JOINTS.map((n, i) => [n, i]));
