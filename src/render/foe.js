// The rival of a duel: a second rider on a second bike, moved by a ride of his own (game/modes.js, Duel). Dressed in his own standard clothes.
import * as THREE from 'three';
import { U, FOG_V, patch } from './globals.js';
import { Hero } from './hero.js';
import { show } from './lists.js';
import { uncast } from './caster.js';
import { BIKE_PAINT, BIKES, RIDERS } from '../game/garage.js';
import { clamp, clamp01, lerp, smooth01 } from '../core/math.js';

const WIDE = 0.98, LONG = 2.15, CLEAR = 1.55;      // from the middle of one bike to the middle of the other when they are level; so far apart along the street nothing of them touches; aside of the line of sight when he rides just before the camera
export class Foe {
  // look: what the player rides; the rival gets another colour, so that nobody mixes them up
  static async create(world, rider, look = {}) {
    const f = new Foe(world), mine = BIKE_PAINT.findIndex((p) => p.id === look?.paint), paint = BIKE_PAINT[(Math.max(0, mine) + 3 + RIDERS.findIndex((r) => r.id === rider)) % BIKE_PAINT.length].id, model = BIKES.find((b) => b.id !== look?.model)?.id || BIKES[0].id;
    f.save = { d: { look: { rider, number: '', bike: { ...look, model, paint }, riders: {} } }, tryOn: null }; const h = f.hero = await Hero.create(world, { rider, bike: model }); h.detail = 'ride'; h.group.name = 'Foe'; h.setVisible(false);
    const { dress } = await import('./gear.js'); await dress(h, f.save); show(h.group, 'ride'); uncast(h); h.group.traverse((o) => { if (o.isMesh) o.castShadow = false; }); f.veil(); return f;      // (the shadow map holds only the player; under him lies a soft shadow)
  }
  constructor(world) {
    this.w = world; const m = new THREE.ShaderMaterial({ uniforms: U, transparent: true, depthWrite: false, fog: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4, vertexShader: FOG_V + 'attribute float dark; varying vec2 vU; varying float vF; void main(){ vU = uv * 2.0 - 1.0; vec4 w = instanceMatrix * vec4( position, 1.0 ); vF = dark * ( 1.0 - fogOf( w.xyz - cameraPosition ).a ); gl_Position = projectionMatrix * viewMatrix * w; }', fragmentShader: 'varying vec2 vU; varying float vF; void main(){ float d = length( vU ); gl_FragColor = vec4( 0.05, 0.06, 0.10, exp( - 3.4 * d * d ) * smoothstep( 1.0, 0.7, d ) * vF ); }' });
    this.blob = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), m, 3); this.dark = new THREE.InstancedBufferAttribute(new Float32Array(3), 1); this.blob.geometry.setAttribute('dark', this.dark); this.blob.frustumCulled = false; this.blob.renderOrder = 1; this.blob.visible = false; world.scene.add(this.blob);
  }
  // Materials of his own (some are the player's too) that can become thin: a fine grain of points is left out, more and more of them. No other order of drawing, nothing new while riding
  veil() {
    const own = new Map(), seen = this.seen = { value: 1 }, thin = (m) => { let c = own.get(m); if (c) return c; own.set(m, c = m.clone()); if (Object.prototype.hasOwnProperty.call(m, 'onBeforeCompile')) { c.onBeforeCompile = m.onBeforeCompile; c.customProgramCacheKey = m.customProgramCacheKey; }
      return patch(c, (s) => { s.uniforms.uSeen = seen; s.fragmentShader = s.fragmentShader.replace('void main() {', 'uniform float uSeen;\nvoid main() {\n  if ( uSeen < 1.0 && fract( 52.9829189 * fract( dot( floor( gl_FragCoord.xy ), vec2( 0.06711056, 0.00583715 ) ) ) ) >= uSeen ) discard;'); }, 'thin'); };
    this.hero.group.traverse((o) => { if (o.isMesh) o.material = Array.isArray(o.material) ? o.material.map(thin) : thin(o.material); });
  }
  // How much of him is there to be seen: less when he comes close to the lens, and hardly anything when he rides in the line of sight between the camera and the player
  _seen(cam, me, dt) {
    const h = this.hero, C = cam.position; let to = 1;
    for (const n of ['head', 'hips']) {
      const q = _p.setFromMatrixPosition(h.rig.bones[n].matrixWorld); to = Math.min(to, smooth01((q.distanceTo(C) - 1.5) / 1.7)); if (!me) continue;
      _s.setFromMatrixPosition(me.rig.bones.chest.matrixWorld).sub(C); const l = _s.length(), t = q.sub(C).dot(_s) / l, by = Math.sqrt(Math.max(0, q.lengthSq() - t * t)); if (t > 0.3) to = Math.min(to, 1 - 0.85 * (1 - smooth01((by - 0.42) / 0.45)) * (1 - smooth01((t - l + 1.1) / 0.7)));
    }
    const F = this.seen; F.value = this.fresh ? to : F.value + clamp(to - F.value, -5 * dt, 3 * dt); this.fresh = false; if (F.value > 0.995) F.value = 1; return F.value;
  }
  show(run) { this.fresh = true; this.run = run; const on = !!run; this.hero?.setVisible(on); this.blob.visible = on; this.side = 0; this.off = undefined; if (this.hero) this.hero.aside = this.hero.asideV = 0; if (run) { this.hero.mode = 'ride'; this.hero.look.z = run.z; } }
  // Side by side the two never share a place: long before he is level with the player the rival makes room, a bike's width to the side on which he is (at the edge of the street to the other).
  // Only what is drawn moves; his ride knows nothing about it
  room(run, me, A, dt, cam) {
    const h = this.hero; if (!me || !A || dt <= 0 || h.mode === 'crash') return; const dx = run.sim.x - A.sim.x, far = Math.abs(dx), high = 1 - smooth01((Math.abs(run.sim.y - A.sim.y) - 1.6) / 0.9), was = h.aside || 0, own = h.look.z - was, mine = me.look.z, e = own - mine;
    // k: how much of it is due because the two are level; c: because he is about to ride between the camera and the player and would hide him
    const k = (1 - smooth01((far - 2) / 3.5)) * high, c = cam && dx < -1.5 ? 1 - smooth01((run.sim.x - cam.position.x - 3.8) / 2.6) : 0, B = this._edges(run, own), lo = B[0], hi = B[1], most = Math.max(k, c), wide = lerp(WIDE, CLEAR, k > 0.99 ? 0 : c);
    // which side: the one he is on, unless the other one has room and this one has not. As long as nothing of the two bikes is level he may still change it
    if (most <= 0) this.side = 0; else if (!this.side || far > LONG) { const s = this.side || (e >= 0 ? 1 : -1), l = mine - lo, r = hi - mine; this.side = (s < 0 ? l : r) >= wide - 0.05 ? s : l > r ? -1 : 1; }
    const s = this.side, n = s * e; let to = most > 0 && n < wide ? own + s * (lerp(n, wide, most) - n) : own; to = clamp(to, lo, hi); if (k > 0 && far < 1.9 && s * (to - mine) < 0.8 * k) to = mine + s * 0.8 * k;      // (never through each other, whatever the edge says)
    // he steers there like somebody who has weight; what the player does sideways he does at the same moment
    const off = to - own, w = 13, v0 = clamp((off - (this.off ?? off)) / dt, -4, 4); this.off = off; let v = h.asideV || 0, x = was; for (let i = 0, q = Math.min(dt, 0.05) / 2; i < 2; i++) { v = clamp(v + clamp((off - x) * w * w + (v0 - v) * 2 * w, -60, 60) * q, -5, 5); x += v * q; } if (k > 0 && far < 1.2 && s) x += s * clamp(0.79 * k - s * (own + x - mine), 0, 4 * dt); h.aside = x; h.asideV = v;      // (and the bars never into each other, when the player swerves faster than he can)
  }
  // Between which edges he may be drawn: on the boards of the ramp, the wall or the container that he rides on or is coming to, and beside those that he passes. → [left, right]
  _edges(run, own) {
    const T = this.w.track, S = run.sim, a = Math.min(S.rw.x, S.fw.x) - 0.35, b = Math.max(S.rw.x, S.fw.x) + 0.4 + S.speed * 0.45, E = this._eg || (this._eg = [0, 0]); let lo = Math.min(-3.4, own), hi = Math.max(1.6, own), on = false;
    for (const d of T.decks) { if (d.x1 < a || d.x0 > b) continue; if (own > d.z0 - 0.1 && own < d.z1 + 0.1) { lo = Math.max(lo, d.z0 + 0.15); hi = Math.min(hi, d.z1 - 0.15); on = true; } }
    for (const q of T.bars || []) { if (q.x1 < a || q.x0 > b) continue; if (own < q.z0 + 0.1) hi = Math.min(hi, q.z0 - 0.42); else if (own > q.z1 - 0.1) lo = Math.max(lo, q.z1 + 0.42); else if (!on) { lo = Math.max(lo, q.z0 + 0.2); hi = Math.min(hi, q.z1 - 0.2); } }
    if (lo > hi) lo = hi = (lo + hi) / 2; E[0] = lo; E[1] = hi; return E;
  }
  update(run, dt, cam, g) {
    const h = this.hero; if (!run || !h) return; this.room(run, g?.hero, g?.run, dt, cam); const near = run.sim.x > cam.position.x + 0.6 && run.sim.x < cam.position.x + 110; h.setVisible(near); this.blob.visible = near;
    for (const e of run.drain()) if (e.type === 'crash') { h.update(run, 0); run.startRagdoll(h.joints(), clamp(e.speed / 14, 0.4, 1.3)); } else if (e.type === 'respawn') { h.mode = 'ride'; h.aside = h.asideV = 0; this.off = undefined; }
    h.update(run, dt); if (!near) { this.fresh = true; return; } const T = this.w.track, sun = 0.45 + 0.55 * this.w.sunAt(h.pos.x), B = this.blob, seen = this._seen(cam, g?.hero, dt); let i = 0; h.setVisible(seen > 0.03);
    const put = (x, y, z, l, w, k) => { const g = T.topBelow(x, y + 0.4), up = clamp01((y - g) / 2.2), a = Math.atan2(T.topBelow(x + 0.3, y + 0.5) - T.topBelow(x - 0.3, y + 0.5), 0.6); _q.setFromAxisAngle(_z, Math.abs(a) < 0.8 ? a : 0); B.setMatrixAt(i, _m.compose(_p.set(x, g + 0.016, z), _q, _s.set(l * (1 + up), 1, w * (1 + up)))); this.dark.array[i++] = k * seen * (1 - 0.75 * up); };
    if (run.state === 'crash') { put(h.pos.x, h.pos.y, h.pos.z, 1.7, 1.2, 0.5); put(run.loose.x, run.loose.y, run.loose.z, 1.9, 1.0, 0.45); this.dark.array[i] = 0; } else { const S = run.sim, z = h.look.z; put(S.x, Math.min(S.rw.y, S.fw.y) - 0.36, z + 0.05, 2.5, 0.95, 0.62 * sun); put(S.rw.x, S.rw.y - 0.36, z, 0.6, 0.26, 0.7); put(S.fw.x, S.fw.y - 0.36, z, 0.6, 0.26, 0.7); }
    B.instanceMatrix.needsUpdate = true; this.dark.needsUpdate = true;
  }
  dispose() { this.blob.removeFromParent(); this.blob.geometry.dispose(); this.blob.material.dispose(); this.hero?.dispose(); this.hero = null; }
}
const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3(), _z = new THREE.Vector3(0, 0, 1);
