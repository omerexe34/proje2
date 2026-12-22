// Things that break when the rider hits them (clay pots, crates, snowmen …). track.smash holds {id, kind, x, y}.
// A biome describes its kinds: smash: { pot: { kit: 'kapadokya', props: ['pot_a', 'pot_b'], name: 'Testi', colors: ['#b5653a'], sound: 'pot', puff: 'sand', scale: 1 } }
import * as THREE from 'three';
import { rng } from '../core/math.js';

const KINDS = {
  pot: { kit: 'trail', props: ['pot_a', 'pot_b'], name: 'Testi', colors: ['#b5653a', '#d88a5a', '#8f4a28'], sound: 'pot' }, crate: { kit: 'trail', props: ['crate_a', 'crate_b'], name: 'Kasa', colors: ['#b98a55', '#8a6238', '#d9b27c'], sound: 'crate' },
  hay: { kit: 'trail', props: ['hay_bale'], name: 'Saman', colors: ['#d9b45a', '#c39a3f', '#ecd08a'], sound: 'crate', puff: 'grass' }, snowman: { kit: 'trail', props: ['snowman_a'], name: 'Kardan adam', colors: ['#ffffff', '#e4eef8', '#f07a2a'], sound: 'snowPoof', puff: 'snow' },
};
const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3(), _u = new THREE.Vector3(0, 1, 0);

export class Smash {
  constructor(world) {
    this.w = world; this.at = new Map(); this.batches = []; if (world.placer) { this._city(); return; } const by = new Map(), r = rng(world.track.seed * 7 + 3);
    for (const o of world.track.smash || []) { const d = this.look(o.kind), prop = d.props[o.id % d.props.length], k = d.kit + '/' + prop; if (!by.has(k)) by.set(k, { d, prop, list: [] }); by.get(k).list.push(o); }
    for (const { d, prop, list } of by.values()) { const parts = world.prop(d.kit, prop) || []; const ms = parts.map((p) => { const m = new THREE.InstancedMesh(p.geometry, p.material, list.length); m.castShadow = m.receiveShadow = true; m.frustumCulled = false; world.scene.add(m); return m; });
      list.forEach((o, i) => { _q.setFromAxisAngle(_u, r() * 6.283); _p.set(o.x, o.y, r.range(-0.12, 0.12)); _s.setScalar((d.scale || 1) * r.range(0.92, 1.08)); _m.compose(_p, _q, _s); for (const m of ms) m.setMatrixAt(i, _m); this.at.set(o.id, { ms, i, m: _m.clone() }); }); this.batches.push(...ms); }
    world.on('smash', (e) => this.set(e.id, false)); world.on('restart', () => { for (const id of this.at.keys()) this.set(id, true); });
  }
  // City maps: the things are ordinary placed copies that are switched off when they break
  _city() {
    const w = this.w, r = rng(w.track.seed * 7 + 3); for (const o of w.track.smash || []) { const d = this.look(o.kind), e = w.put(d.props[o.id % d.props.length], { x: o.x, y: o.y, z: (o.z || 0) + r.range(-0.12, 0.12), rot: r.range(-0.5, 0.5), scale: d.scale || 1, order: 1 }); if (e) this.at.set(o.id, { e }); }
    w.placer.build(); w.on('smash', (e) => this.set(e.id, false)); w.on('restart', () => { for (const id of this.at.keys()) this.set(id, true); });
  }
  look(kind) { return { ...(KINDS[kind] || KINDS.crate), ...(this.w.biome.smash?.[kind] || {}) }; }
  set(id, on) { const o = this.at.get(id); if (!o) return; if (o.e) { o.e.on = on; this.w.placer.dirty(); return; } if (on) _m.copy(o.m); else _m.makeScale(0, 0, 0); for (const m of o.ms) { m.setMatrixAt(o.i, _m); m.instanceMatrix.needsUpdate = true; } }
}
