// The rider and the bike on screen: turns the simulation into a full-body performance (stance, suspension, tricks, crash).
import * as THREE from 'three';
import { RiderRig, newPose } from './riderRig.js';
import { RiderAnimator, applyBike, newState } from './riderPoses.js';
import { TRICKS } from '../game/tricks.js';
import { WHEEL_R } from '../game/physics.js';
import { patch } from './globals.js';
import { weld } from './weld.js';
import { clamp, clamp01, damp, lerp, noise1, smooth01, TAU } from '../core/math.js';

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), Z = V(0, 0, 1), Y = V(0, 1, 0);
const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _a = V(), _b = V(), _c = V(), _m = new THREE.Matrix4();
// Joints of the crash simulation ↔ bones
const BONES = { hips: 'hips', chest: 'chest', head: 'head', shR: 'upperArmR', elR: 'foreArmR', haR: 'handR', shL: 'upperArmL', elL: 'foreArmL', haL: 'handL', hiR: 'thighR', knR: 'shinR', anR: 'footR', hiL: 'thighL', knL: 'shinL', anL: 'footL' };

// Fill and rim light that keep the hero readable in front of any scenery
export const heroLight = { uRim: { value: new THREE.Color('#cfe2ff') }, uRimP: { value: new THREE.Vector4(0.55, 3.0, 0.22, 0) } };
// Clear varnish over the paint of hard things: a sharp reflection of sky and houses and a small bright sun on top. Soft cloth has none.
const COAT = { PAINT_Helmet: 1, PAINT_Frame: 1, PAINT_Fork: 0.8, PAINT_Chest: 0.55, PAINT_Goggles: 0.35, M_Lens: 0.9 };
// Cloth, leather and rubber: the edge light follows the shape and not every fold, and takes the colour of the cloth; otherwise dark trousers look like wet vinyl
const CLOTH = /^(PAINT_(Jersey|Pants|Gloves|Shoes)|M_Body|M_Black)$/, WEAVE = { PAINT_Jersey: 0.7, PAINT_Pants: 1 };
// Bare metal: a second, sharper look at the surroundings with bright sky and dark horizon, and a small sun
const METAL = /^(Parts|Rotor|PAINT_Stanchion|PAINT_Accent)$/;
// Threads of the cloth (UV = metres / 1.4): twill, uneven yarn and soft patches, each fading out before it gets finer than a pixel
const weave = (k) => `{ vec2 w = vMapUv * 1400.0; float px = max( length( dFdx( w ) ), length( dFdy( w ) ) ), a = 1.0 - smoothstep( 1.1, 2.4, px ), b = 1.0 - smoothstep( 1.0, 2.4, px ), t = abs( fract( ( w.x + w.y ) / 3.4 ) - 0.5 ) * 4.0 - 1.0, y = 0.0;
  if ( b > 0.0 ) { vec2 c = floor( w / 1.8 ), f = w.yx / 38.0 + threadHash( c.xy ) * 7.0, i = floor( f ), u = f - i; u = u * u * ( 3.0 - 2.0 * u ); y = mix( threadHash( c + i * 17.0 ), threadHash( c + ( i + 1.0 ) * 17.0 ), u ).x + mix( threadHash( c + i * 17.0 ), threadHash( c + ( i + 1.0 ) * 17.0 ), u ).y - 1.0; }
  float d = ${k.toFixed(2)} * ( 0.10 * t * a + 0.17 * y * b ); diffuseColor.rgb *= 1.0 + d; }`;
export function heroShade(root) {
  root.traverse((o) => { if (!o.isMesh) return; for (const m of Array.isArray(o.material) ? o.material : [o.material]) { if (m.userData.hero || !m.isMeshStandardMaterial) continue; m.userData.hero = true; const coat = COAT[m.name] || 0, cloth = CLOTH.test(m.name), metal = METAL.test(m.name), disc = m.name === 'Rotor', thread = m.map && WEAVE[m.name] || 0; if (m.name === 'PAINT_Pants') m.normalScale?.multiplyScalar(0.7);              // folds a little softer: their shaded sides drew grey lines
    patch(m, (s) => { Object.assign(s.uniforms, heroLight);
      if (m.name === 'PAINT_Pants') s.vertexShader = s.vertexShader.replace('#include <project_vertex>', '#include <project_vertex>\nfloat deep = 0.018 * smoothstep( 0.66, 0.74, position.y ) * smoothstep( -0.03, 0.03, position.x ); gl_Position.z = ( projectionMatrix[ 2 ][ 2 ] * ( mvPosition.z - deep ) + projectionMatrix[ 3 ][ 2 ] ) / ( deep - mvPosition.z ) * gl_Position.w;');      // the front of the waistband lies 18 mm deeper in the depth buffer: folds that rub through the shirt stay under it (not the cuffs: the socks would show through)
      if (disc) { s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec4 vDisc;').replace('#include <skinnormal_vertex>', '#include <skinnormal_vertex>\nvec3 around = vec3( - position.y, position.x, 0.0 );\n#ifdef USE_SKINNING\n  around = ( skinMatrix * vec4( around, 0.0 ) ).xyz;\n#endif\nvDisc = vec4( normalMatrix * around, length( position.xy ) );'); }
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform vec3 uRim; uniform vec4 uRimP;' + (disc ? '\nvarying vec4 vDisc;' : '') + (thread ? '\nvec2 threadHash( vec2 p ) { vec3 q = fract( p.xyx * vec3( 0.1031, 0.1030, 0.0973 ) ); q += dot( q, q.yzx + 33.33 ); return fract( ( q.xx + q.yz ) * q.zy ); }' : '')).replace('#include <roughnessmap_fragment>', (thread ? weave(thread) : '') + '\n#include <roughnessmap_fragment>').replace('#include <opaque_fragment>', `
      ${coat ? `{ vec3 cn = nonPerturbedNormal; float cv = clamp( dot( cn, geometryViewDir ), 0.0, 1.0 ), k = ${coat.toFixed(2)} * ( 1.0 - smoothstep( 0.55, 0.85, roughnessFactor ) ) * ( 0.055 + 0.945 * pow( 1.0 - cv, 5.0 ) );
        float ao = 1.0;
        #ifdef USE_AOMAP
          ao = ambientOcclusion;
        #endif
        #ifdef USE_ENVMAP
          vec3 rf = getIBLRadiance( geometryViewDir, cn, 0.05 ); rf *= 0.35 + 1.5 * smoothstep( 0.35, 1.3, rf.g ); outgoingLight = outgoingLight * ( 1.0 - k ) + rf * k * ao;
        #endif
        #if NUM_DIR_LIGHTS > 0
          vec3 ch = normalize( directLight.direction + geometryViewDir ); outgoingLight += directLight.color * k * 9.0 * pow( clamp( dot( cn, ch ), 0.0, 1.0 ), 900.0 );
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
          ${disc ? `if ( vDisc.w > 0.078 ) { vec3 t = normalize( vDisc.xyz ), up = ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz; vec3 sk = normalize( up + geometryViewDir );      // ground in circles: two bright fans run across the braking surface, one of the sun and a wide one of the sky
            float a = dot( t, mh ), c = dot( t, sk ), ring = 0.88 + 0.12 * sin( vDisc.w * 9000.0 ); outgoingLight = outgoingLight * ( 0.75 + 0.9 * pow( max( 0.0, 1.0 - c * c ), 6.0 ) ) * ring + directLight.color * 0.42 * pow( max( 0.0, 1.0 - a * a ), 60.0 ) * ring; }` : ''}
        #endif
      }` : ''}
      { vec3 rn = ${cloth ? 'nonPerturbedNormal' : 'normal'}; float nv = clamp( dot( rn, normalize( vViewPosition ) ), 0.0, 1.0 ); vec3 up = ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz; float r = pow( 1.0 - nv, uRimP.y ) * ( 0.45 + 0.55 * clamp( dot( rn, up ) + 0.35, 0.0, 1.0 ) );
        outgoingLight += uRim * r * uRimP.x * ${cloth ? '0.55 * ( 0.04 + 0.96 * diffuseColor.rgb )' : '( 0.25 + 0.75 * diffuseColor.rgb )'} + diffuseColor.rgb * uRim * uRimP.z * nv; }
      #include <opaque_fragment>`); }, 'hero' + coat + (cloth ? 'c' : '') + (metal ? (m.name === 'PAINT_Stanchion' ? 't' : disc ? 'd' : 'm') : '') + (thread || '')); } });
}

export class Hero {
  constructor(rig, bike) {
    this.rig = rig; this.bike = bike; this.anim = new RiderAnimator(rig); this.root = new THREE.Group(); this.bikeHolder = new THREE.Group(); this.root.add(rig.root); this.bikeHolder.add(bike.root); this.group = new THREE.Group(); this.group.name = 'Hero'; this.group.add(this.root, this.bikeHolder); this._outline();
    this.S = Object.assign(this.anim.S, newState()); this.look = { lean: 0, pedal: 0, brake: 0, idle: 1, cheer: 0, crouch: 0, steer: 0, flip: 0, air: 0, z: 0 }; this.time = 0; this.pos = V(); this.mode = 'ride'; this.pts = {}; this.pose = newPose(); this.spinRear = this.spinFront = 0;
    this.group.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.frustumCulled = false; } }); heroShade(this.group);
  }
  // Loads rider and bike
  static async create(world, { rider = 'kaan', bike = 'dh', assets = 'assets/', riderUrl = null } = {}) {
    const { loadGLB, unpack } = await import('../core/assets.js'), { clone } = await import('three/addons/utils/SkeletonUtils.js'), S = world.stage?.pics && world.stage; let rig, bk;
    { const g = await loadGLB(riderUrl || `${assets}models/rider_${rider}.glb`, !!S); rig = new RiderRig(clone(g.scene)); }
    { const g = await loadGLB(`${assets}models/bike_${bike}.glb`, !!S), { BikeRig } = await import('./bikeRig.js'), n = []; g.scene.traverse((o) => { if (o.material?.name === 'Plate') n.push(o); }); await Promise.all(n.map(unpack)); bk = new BikeRig(g.scene.clone(true)); weld(bk.root); for (const o of [bk.nodes.Chain, bk.nodes.Hoses]) if (o) { o.material = o.material.clone(); } }       // no bones: with materials of their own no shader has to be looked up twice per picture
    const h = new Hero(rig, bk); for (const o of [bk.nodes.Chain, bk.nodes.Hoses]) if (o) o.castShadow = false; if (S) await S.put('hero', [h.group]); world.scene.add(h.group); h.world = world; return h;
  }
  setVisible(v) { this.group.visible = v; }

  // Lateral line on the trail: a slow weave gives the side view some depth
  line(x) { return 0.16 * noise1(x / 11, 91) + 0.05 * noise1(x / 3.7, 92); }

  update(run, dt) {
    const s = run.sim, L = this.look, S = this.S, T = run.tricks; this.time += dt; S.time = this.time;
    if (run.state === 'crash' && run.ragdoll.active) { this._crash(run, dt); return; } this.mode = 'ride';
    const air = !s.grounded, v = s.speed, bb = s.bb(this._bb || (this._bb = {})), k = (a, b, r) => damp(a, b, r, dt);
    L.idle = k(L.idle, run.state === 'ready' ? 1 : 0, 6); L.cheer = k(L.cheer, run.state === 'finish' && run.finishT > 0.8 ? 1 : 0, 5); L.air = k(L.air, air ? 1 : 0, 9);
    const legs = s.jb.s; L.crouch = k(L.crouch, clamp((0.615 - legs) / 0.20, -1, 1.15), 30); L.lean = k(L.lean, air ? s.input.lean * 0.55 : s.input.lean, 9);
    L.pedal = k(L.pedal, s.cad > 0.5 && !air && run.state === 'ride' ? clamp01(1.25 - v / 16) : 0, 7); L.brake = k(L.brake, s.input.brake && !air ? 1 : 0, 10);
    const spin = Math.abs(s.spinAir) > 0.9 && air ? clamp(s.ch.w / 5, -1, 1) : 0; L.flip = k(L.flip, spin, 9);
    // small steering corrections, more at low speed and in the rough
    const wob = noise1(this.time * 1.7, 5) * 0.05 + noise1(this.time * 5.1, 6) * 0.03 * clamp01(v / 10); L.steer = k(L.steer, air ? 0.05 * noise1(this.time * 1.3, 8) : wob * clamp(9 / (v + 2), 0.35, 1.6) + (s.skid || 0) * 0.10 * Math.sin(this.time * 17), 12);
    S.crouch = L.crouch; S.lean = L.lean; S.pedal = L.pedal; S.brake = L.brake; S.steer = L.steer; S.idle = L.idle < 0.01 ? 0 : L.idle; S.cheer = L.cheer < 0.01 ? 0 : L.cheer; S.flip = L.flip; S.speed = v; S.crank = this._crank(s, L, air); S.air = L.air;
    // the body lags behind hard accelerations of the bike, the head stays level
    const sa = Math.sin(s.angle), ca = Math.cos(s.angle), ax = clamp(s.accX * ca + s.accY * sa, -25, 25); S.hipX = damp(S.hipX, clamp(-ax * 0.0022, -0.05, 0.05), 10, dt); S.hipY = 0; S.look = damp(S.look, clamp(s.angle * 0.55, -0.42, 0.42) * (1 - Math.abs(L.flip)), 10, dt); S.roll = 0;
    // tricks
    const cur = T.cur && TRICKS[T.cur]; let yaw = 0; S.trick = null; S.e = S.u = 0;
    if (cur) { const e = smooth01(T.e), u = clamp01(T.u), uu = lerp(u, smooth01(u), 0.45); S.trick = cur.pose; S.e = e; S.u = uu; if (T.cur === 'super' && T.seat > 0) { S.trick = 'seatgrab'; S.e = smooth01(T.seat); } if (T.cur === 'spin') yaw = uu * TAU; }
    // place both on the trail
    const wv = run.hand ? 0.35 : 1, z = this.line(bb.x) * wv + run.z, turn = this.turn = k(this.turn || 0, clamp(run.vz / Math.max(5, v), -0.55, 0.55), 10), dz = (this.line(bb.x + 0.5) - this.line(bb.x - 0.5)) * wv + turn, rl = (this._vz === undefined || dt <= 0 ? 0 : (run.vz - this._vz) / dt); this._vz = run.vz; this.roll = k(this.roll || 0, air ? 0 : clamp(rl * 0.020 + run.vz * 0.045, -0.42, 0.42), 9); L.z = z; this.pos.set(bb.x, bb.y, z);
    // in a hard landing the wheels of the simulation sink into the ground for a moment: the picture lifts them out again
    const sunk = (i) => { let p = 0; for (const c of s.con[i]) p = Math.max(p, (c.pen - 0.012) * c.ny); return s.contact[i] ? Math.min(p, 0.3) : 0; }, p0 = sunk(0), p1 = sunk(1), tilt = (p1 - p0) / 1.255; this.pos.y += p0 + 0.44 * tilt;
    _q.setFromAxisAngle(Z, s.angle + tilt); if (yaw) _q.multiply(_q2.setFromAxisAngle(Y, yaw)); _q2.setFromAxisAngle(Y, -dz * 0.8); _q.premultiply(_q2); _q2.setFromAxisAngle(_a.set(1, 0, 0), clamp(-(dz - turn) * 0.9 * clamp01(v / 12), -0.12, 0.12) + this.roll); _q.multiply(_q2);
    // spins turn about the point between the wheels, not about the bottom bracket
    this.root.quaternion.copy(_q); this.root.position.copy(this.pos); if (yaw) { _a.set(0.18, 0.35, 0); _b.copy(_a).applyAxisAngle(Y, yaw).sub(_a).applyAxisAngle(Z, s.angle); this.root.position.sub(_b); }
    if (S.idle) { _a.set(0.02, -0.3, 0.30).applyQuaternion(this.root.quaternion).add(this.root.position); _a.y = run.track.topBelow(_a.x, _a.y + 0.5); S.ground = clamp(_a.sub(this.root.position).applyQuaternion(_q2.copy(this.root.quaternion).invert()).y, -0.36, -0.15); }
    const B = this.anim.solve(); applyBike(this.bike, B, { rear: clamp(s.jr.s, 0, 0.2), front: clamp(s.jf.s, 0, 0.2), rearSpin: -s.rw.a, frontSpin: -s.fw.a });
    this.bikeHolder.position.copy(this.root.position); this.bikeHolder.quaternion.copy(this.root.quaternion); this.group.updateMatrixWorld(true); this._wind(s, dt);
  }
  _crank(s, L, air) {                                                // level pedals while coasting
    const c = s.crank; if (s.cad > 0.4) { this._cr = c; this._off = 0; return c; } const a = this._cr ?? c, t = Math.round(a / Math.PI) * Math.PI; void air; void L; this._cr = lerp(a, t, 0.18); return this._cr;
  }
  _wind(s, dt) { const w = this._w || (this._w = V()); w.set(-s.ch.vx * 2.2, -s.ch.vy * 1.2, 0); this.rig.updateTail(dt, w); }

  // World positions of all joints: starting point of the crash simulation
  joints() { this.group.updateMatrixWorld(true); for (const [j, b] of Object.entries(BONES)) { const p = this.pts[j] || (this.pts[j] = V()); p.setFromMatrixPosition(this.rig.bones[b].matrixWorld); } return this.pts; }

  _crash(run, dt) {
    const R = run.ragdoll, P = (n) => R.p[IDX[n]], p = this.pose, rig = this.rig; if (this.mode !== 'crash') { this.mode = 'crash'; this.hand = 1; }
    // torso frame: up = hips → chest, right = left shoulder → right shoulder
    const h = P('hips'), c = P('chest'); _b.set(c.x - h.x, c.y - h.y, c.z - h.z).normalize(); _c.set(P('shR').x - P('shL').x + (P('hiR').x - P('hiL').x) * 0.6, P('shR').y - P('shL').y + (P('hiR').y - P('hiL').y) * 0.6, P('shR').z - P('shL').z + (P('hiR').z - P('hiL').z) * 0.6); _c.addScaledVector(_b, -_c.dot(_b)); if (_c.lengthSq() < 1e-6) _c.set(0, 0, 1); _c.normalize(); _a.crossVectors(_b, _c); _m.makeBasis(_a, _b, _c); this.root.quaternion.setFromRotationMatrix(_m); this.root.position.set(h.x, h.y, h.z);
    const inv = _q2.copy(this.root.quaternion).invert(), L = (n, o) => o.set(P(n).x - h.x, P(n).y - h.y, P(n).z - h.z).applyQuaternion(inv);
    p.hips.set(0, 0, 0); p.hipPitch = p.chestPitch = 0.12; p.torsoRoll = p.torsoYaw = 0; L('head', _a); L('chest', _b); _a.sub(_b).normalize(); p.headPitch = clamp(Math.atan2(_a.x, _a.y) - 0.1, -0.8, 1.0); p.headYaw = 0; p.headRoll = clamp(_a.z, -0.5, 0.5); p.shoulderReach = 0.3; const open = (this.hand = damp(this.hand, 0.7, 3, dt)); p.openR = p.openL = open;
    for (const s of ['R', 'L']) { const H = p['hand' + s], F = p['foot' + s], el = p['elbow' + s], kn = p['knee' + s]; L('ha' + s, H.pos); L('an' + s, F.pos); H.free = F.free = true;
      L('sh' + s, _a); el.copy(L('el' + s, _b)).sub(_a.add(H.pos).multiplyScalar(0.5)); if (el.lengthSq() < 1e-4) el.set(-1, 0, s === 'R' ? 1 : -1); L('hi' + s, _a); kn.copy(L('kn' + s, _b)).sub(_a.add(F.pos).multiplyScalar(0.5)); if (kn.lengthSq() < 1e-4) kn.set(1, 0, 0); }
    rig.apply(p); for (const s of ['R', 'L']) p['hand' + s].free = p['foot' + s].free = false;
    // the loose bike lies down on its side; its frame lies on the handlebar, not in the ground
    const K = run.loose, q = Math.min(1, Math.abs(K.roll) / 1.26); this.bikeHolder.position.set(K.x, K.y, K.z); this.bikeHolder.quaternion.setFromAxisAngle(Y, K.yaw).multiply(_q.setFromAxisAngle(Z, K.a)).multiply(_q.setFromAxisAngle(_a.set(1, 0, 0), K.roll)); this.bike.root.position.set(0, 0, 0); this.bike.root.quaternion.identity(); this.spinRear += dt * 9 * Math.exp(-run.crashT); this.bike.set({ rear: 0.02, front: 0.02, steer: 0.5 * q * Math.sign(K.roll || 1), crank: 0.4, rearSpin: this.spinRear, frontSpin: this.spinRear * 0.8 });
    this.pos.set(h.x, h.y, h.z); this.group.updateMatrixWorld(true); const up = this._sunk(run.track); if (up > 0) { this.bikeHolder.position.y += up; this.bikeHolder.updateMatrixWorld(true); } this.rig.updateTail(dt, null);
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

  // Frozen riding pose for pictures (dev/world.html)
  static(s, a, pose = {}) { Object.assign(this.S, newState(), { crouch: 0.15, speed: s.speed, look: a * 0.5 }, pose); const c = Math.cos(a), n = Math.sin(a), r = WHEEL_R - 0.36 + 0.31; this.root.position.set(s.x - n * 0, s.y - 0.9 + r / c, 0); this.root.quaternion.setFromAxisAngle(Z, a); const B = this.anim.solve(); applyBike(this.bike, B, { rear: 0.06, front: 0.05, rearSpin: 0.4, frontSpin: 1.1 }); this.bikeHolder.position.copy(this.root.position); this.bikeHolder.quaternion.copy(this.root.quaternion); this.group.updateMatrixWorld(true); }
  // Geometries and materials shared with the loaded file only lose their copy on the graphics chip and come back by themselves when needed
  dispose() { this.group.removeFromParent(); this.group.traverse((o) => { if (!o.isMesh) return; o.geometry?.dispose(); o.skeleton?.dispose(); for (const m of [].concat(o.material || [])) m.dispose(); }); this.bike.dispose?.(); }
}
import { JOINTS } from '../game/ragdoll.js';
const IDX = Object.fromEntries(JOINTS.map((n, i) => [n, i]));
