// The rival of a duel: a second rider on a second bike, moved by a ride of his own (game/modes.js, Duel). Dressed in his own standard clothes.
import * as THREE from 'three';
import { U, FOG_V } from './globals.js';
import { Hero } from './hero.js';
import { show } from './lists.js';
import { BIKE_PAINT, BIKES, RIDERS } from '../game/garage.js';
import { clamp, clamp01 } from '../core/math.js';

export class Foe {
  // look: what the player rides; the rival gets another colour, so that nobody mixes them up
  static async create(world, rider, look = {}) {
    const f = new Foe(world), mine = BIKE_PAINT.findIndex((p) => p.id === look?.paint), paint = BIKE_PAINT[(Math.max(0, mine) + 3 + RIDERS.findIndex((r) => r.id === rider)) % BIKE_PAINT.length].id, model = BIKES.find((b) => b.id !== look?.model)?.id || BIKES[0].id;
    f.save = { d: { look: { rider, number: '', bike: { ...look, model, paint }, riders: {} } }, tryOn: null }; const h = f.hero = await Hero.create(world, { rider, bike: model }); h.detail = 'ride'; h.group.name = 'Foe'; h.setVisible(false);
    const { dress } = await import('./gear.js'); await dress(h, f.save); show(h.group, 'ride'); h.group.traverse((o) => { if (o.isMesh) o.castShadow = false; }); return f;      // (the shadow map holds only the player; under him lies a soft shadow)
  }
  constructor(world) {
    this.w = world; const m = new THREE.ShaderMaterial({ uniforms: U, transparent: true, depthWrite: false, fog: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4, vertexShader: FOG_V + 'attribute float dark; varying vec2 vU; varying float vF; void main(){ vU = uv * 2.0 - 1.0; vec4 w = instanceMatrix * vec4( position, 1.0 ); vF = dark * ( 1.0 - fogOf( w.xyz - cameraPosition ).a ); gl_Position = projectionMatrix * viewMatrix * w; }', fragmentShader: 'varying vec2 vU; varying float vF; void main(){ float d = length( vU ); gl_FragColor = vec4( 0.05, 0.06, 0.10, exp( - 3.4 * d * d ) * smoothstep( 1.0, 0.7, d ) * vF ); }' });
    this.blob = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), m, 3); this.dark = new THREE.InstancedBufferAttribute(new Float32Array(3), 1); this.blob.geometry.setAttribute('dark', this.dark); this.blob.frustumCulled = false; this.blob.renderOrder = 1; this.blob.visible = false; world.scene.add(this.blob);
  }
  show(run) { this.run = run; const on = !!run; this.hero?.setVisible(on); this.blob.visible = on; if (run) { this.hero.mode = 'ride'; this.hero.look.z = run.z; } }
  update(run, dt, cam) {
    const h = this.hero; if (!run || !h) return; const near = run.sim.x > cam.position.x - 4 && run.sim.x < cam.position.x + 110; h.setVisible(near); this.blob.visible = near;
    for (const e of run.drain()) if (e.type === 'crash') { h.update(run, 0); run.startRagdoll(h.joints(), clamp(e.speed / 14, 0.4, 1.3)); } else if (e.type === 'respawn') h.mode = 'ride';
    h.update(run, dt); if (!near) return; const T = this.w.track, sun = 0.45 + 0.55 * this.w.sunAt(h.pos.x), B = this.blob; let i = 0;
    const put = (x, y, z, l, w, k) => { const g = T.topBelow(x, y + 0.4), up = clamp01((y - g) / 2.2), a = Math.atan2(T.topBelow(x + 0.3, y + 0.5) - T.topBelow(x - 0.3, y + 0.5), 0.6); _q.setFromAxisAngle(_z, Math.abs(a) < 0.8 ? a : 0); B.setMatrixAt(i, _m.compose(_p.set(x, g + 0.016, z), _q, _s.set(l * (1 + up), 1, w * (1 + up)))); this.dark.array[i++] = k * (1 - 0.75 * up); };
    if (run.state === 'crash') { put(h.pos.x, h.pos.y, h.pos.z, 1.7, 1.2, 0.5); put(run.loose.x, run.loose.y, run.loose.z, 1.9, 1.0, 0.45); this.dark.array[i] = 0; } else { const S = run.sim, z = h.look.z; put(S.x, Math.min(S.rw.y, S.fw.y) - 0.36, z + 0.05, 2.5, 0.95, 0.62 * sun); put(S.rw.x, S.rw.y - 0.36, z, 0.6, 0.26, 0.7); put(S.fw.x, S.fw.y - 0.36, z, 0.6, 0.26, 0.7); }
    B.instanceMatrix.needsUpdate = true; this.dark.needsUpdate = true;
  }
  dispose() { this.blob.removeFromParent(); this.blob.geometry.dispose(); this.blob.material.dispose(); this.hero?.dispose(); this.hero = null; }
}
const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3(), _z = new THREE.Vector3(0, 0, 1);
