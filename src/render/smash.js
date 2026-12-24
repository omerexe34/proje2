// Things that break when the rider hits them (clay pots, crates, snowmen …). track.smash holds {id, kind, x, y}.
// A biome describes its kinds: smash: { pot: { kit: 'kapadokya', props: ['pot_a', 'pot_b'], name: 'Testi', colors: ['#b5653a'], sound: 'pot', puff: 'sand', scale: 1 } }
import * as THREE from 'three';
import { rng } from '../core/math.js';
import { U, FOG_V } from './globals.js';
import { bakedMaterial } from './kits.js';

const KINDS = {
  pot: { kit: 'trail', props: ['pot_a', 'pot_b'], name: 'Testi', colors: ['#b5653a', '#d88a5a', '#8f4a28'], sound: 'pot' }, crate: { kit: 'trail', props: ['crate_a', 'crate_b'], name: 'Kasa', colors: ['#b98a55', '#8a6238', '#d9b27c'], sound: 'crate' },
  hay: { kit: 'trail', props: ['hay_bale'], name: 'Saman', colors: ['#d9b45a', '#c39a3f', '#ecd08a'], sound: 'crate', puff: 'grass' }, snowman: { kit: 'trail', props: ['snowman_a'], name: 'Kardan adam', colors: ['#ffffff', '#e4eef8', '#f07a2a'], sound: 'snowPoof', puff: 'snow' },
};
const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3(), _u = new THREE.Vector3(0, 1, 0), _v = new THREE.Vector3();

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
    const w = this.w, r = rng(w.track.seed * 7 + 3); let n = 0; for (const o of w.track.smash || []) { const d = this.look(o.kind), e = w.put(d.props[o.id % d.props.length], { x: o.x, y: o.y, z: (o.z || 0) + r.range(-0.12, 0.12), rot: r.range(-0.5, 0.5), scale: d.scale || 1, order: 1 }); if (e) { e.noshade = true; this.at.set(o.id, { e, i: n++ }); } }
    if (n) this._blobs(n); w.placer.build(); this.wrecks = new Wrecks(w, new Set([...this.at.values()].map((o) => o.e.model)));
    w.on('smash', (e) => { this.set(e.id, false); const o = this.at.get(e.id); if (o) this.wrecks.burst(o, e); }); w.on('restart', () => { for (const id of this.at.keys()) this.set(id, true); });
  }
  // A soft shadow under every whole thing, which goes away with it (baked shadows would stay behind)
  _blobs(n) {
    const m = new THREE.ShaderMaterial({ uniforms: U, transparent: true, depthWrite: false, fog: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4, vertexShader: FOG_V + 'varying vec2 vU; varying float vF; void main(){ vU = uv * 2.0 - 1.0; vec4 w = instanceMatrix * vec4( position, 1.0 ); vF = fogOf( w.xyz - cameraPosition ).a; gl_Position = projectionMatrix * viewMatrix * w; }', fragmentShader: 'varying vec2 vU; varying float vF; void main(){ float a = smoothstep( 1.0, 0.25, length( vU ) ); gl_FragColor = vec4( 0.05, 0.06, 0.10, a * 0.62 * ( 1.0 - vF ) ); }' });
    this.blob = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), m, n); this.blob.frustumCulled = false; this.blob.renderOrder = 1; this.w.scene.add(this.blob); for (const o of this.at.values()) this._blob(o, true);
  }
  _blob({ e, i }, on) {
    if (!this.blob) return; const b = e.model.box, k = e.scale, a = on ? Math.atan2(this.w.H(e.x + 0.4, e.z) - this.w.H(e.x - 0.4, e.z), 0.8) : 0; _q.setFromAxisAngle(_v.set(0, 0, 1), a); _p.set(e.x + 0.06, e.y + 0.012, e.z - 0.05); _s.set((b.max.x - b.min.x) * k * 1.5, 1, (b.max.z - b.min.z) * k * 1.5).multiplyScalar(on ? 1 : 0); this.blob.setMatrixAt(i, _m.compose(_p, _q, _s)); this.blob.instanceMatrix.addUpdateRange(i * 16, 16); this.blob.instanceMatrix.needsUpdate = true;
  }
  // (bits: single-coloured chips. In the cities the thing itself flies in pieces, one chip more is enough)
  look(kind) { return { ...(this.wrecks ? { bits: 1 } : null), ...(KINDS[kind] || KINDS.crate), ...(this.w.biome.smash?.[kind] || {}) }; }
  set(id, on) { const o = this.at.get(id); if (!o) return; if (o.e) { o.e.on = on; this._blob(o, on); if (on) this.wrecks.end(o); return; } if (on) _m.copy(o.m); else _m.makeScale(0, 0, 0); for (const m of o.ms) { m.setMatrixAt(o.i, _m); m.instanceMatrix.needsUpdate = true; } }
}

// ---- a thing that breaks flies in its own pieces: the boards of the crate, every single orange, shards of the pot, slabs of the bale ------------------------------------------------------
const MOST = 56, STEP = 16;      // pieces of one thing (two vec4 each for the shader); numbers for each piece: place 0, speed 3, turn 6 (quaternion), spin 10, pressed flat 13, lies 14
const PLACE = `vec4 pA = uPc[ int( aI ) * 2 ], pB = uPc[ int( aI ) * 2 + 1 ]; vec3 w = position; w += 2.0 * cross( pB.xyz, cross( pB.xyz, w ) + pB.w * w ); w.y *= pA.w; w *= clamp( ( distance( pA.xyz, cameraPosition ) - 1.0 ) * 0.4, 0.0, 1.0 ); w += pA.xyz;`;      // (a piece that flies past the eye must not fill the picture)

// Which triangles belong together: everything that hangs together by its corners is one piece. One that makes up most of the thing (a pot, a bale) is broken into shards, and the smallest ones (leaves,
// straws) go with their neighbour. → { geometry, list: [{ c: middle, n: the axis that stands upright when it lies flat, h: half its thickness, r: half its length, ball }] }
// loose: straw. No slabs of it but many crumpled tufts (without the big flat faces below); the twine round it stays as it is
// clay: how many shards and how thick
const CLAY = [/pot|jug|jar|vase|urn|kup|testi/, 42, 0.017], ELSE = [/./, 16, 0.03];
// One wall into shards with straight broken edges: every triangle is cut by the planes half way between the middles (seeds) of two shards. Each shard gets the thickness of the wall: an inside and broken edges.
// tri(k, corners, outer): one triangle of shard k, a corner = [x, y, z, u, v]
function crack(L, seeds, thick, at, tri) {
  for (const t of L) {
    const C = at(t), m = [0, 1, 2].map((k) => (C[0][k] + C[1][k] + C[2][k]) / 3), reach = Math.max(...C.map((c) => Math.hypot(c[0] - m[0], c[1] - m[1], c[2] - m[2]))), D = seeds.map((s) => Math.hypot(s[0] - m[0], s[1] - m[1], s[2] - m[2])), near = Math.min(...D) + 2 * reach, W = []; D.forEach((d, i) => { if (d <= near) W.push(i); });
    for (const k of W) {
      let F = C.map((c) => ({ c, cut: false })); const s = seeds[k];
      for (const j of W) {
        if (j === k || F.length < 3) continue; const q = seeds[j], n = [q[0] - s[0], q[1] - s[1], q[2] - s[2]], o = (n[0] * (q[0] + s[0]) + n[1] * (q[1] + s[1]) + n[2] * (q[2] + s[2])) / 2, H = F.map(({ c }) => c[0] * n[0] + c[1] * n[1] + c[2] * n[2] - o), G = [];
        for (let i = 0; i < F.length; i++) { const e = (i + 1) % F.length, a = H[i], b = H[e]; if (a <= 0) G.push(F[i]); if ((a <= 0) !== (b <= 0)) { const w = a / (a - b), c = F[i].c.map((v, h) => v + (F[e].c[h] - v) * w); G.push({ c, cut: a <= 0 ? true : F[i].cut }); } } F = G;
      }
      if (F.length < 3) continue; const inn = F.map(({ c }) => { const l = Math.hypot(c[5], c[6], c[7]) || 1; return [c[0] - c[5] / l * thick, c[1] - c[6] / l * thick, c[2] - c[7] / l * thick, c[3], c[4]]; });
      for (let i = 1; i < F.length - 1; i++) { tri(k, [F[0].c, F[i].c, F[i + 1].c], true); tri(k, [inn[0], inn[i + 1], inn[i]], false); }
      F.forEach((f, i) => { if (!f.cut) return; const e = (i + 1) % F.length; tri(k, [f.c, inn[i], inn[e]], false); tri(k, [f.c, inn[e], F[e].c], false); });
    }
  }
}
function split(g, r, loose, name = '') {
  let P = g.attributes.position.array, I = g.index.array, UV = g.attributes.uv.array; const T = I.length / 3, seen = new Map(), at = new Int32Array(P.length / 3), up = []; const root = (a) => { while (up[a] !== a) a = up[a] = up[up[a]]; return a; };
  for (let i = 0; i < at.length; i++) { const k = `${Math.round(P[i * 3] * 2000)},${Math.round(P[i * 3 + 1] * 2000)},${Math.round(P[i * 3 + 2] * 2000)}`; let v = seen.get(k); if (v === undefined) { seen.set(k, v = up.length); up.push(v); } at[i] = v; }
  for (let t = 0; t < T; t++) { const a = root(at[I[t * 3]]); up[root(at[I[t * 3 + 1]])] = a; up[root(at[I[t * 3 + 2]])] = a; }
  let mid = new Float32Array(T * 3), nor = new Float32Array(T * 3), area = new Float32Array(T); const skin = new Set() /* the insides and broken edges of shards */, long = new Float32Array(T), bodies = new Map(), tuft = new Uint8Array(T); let all = 0;
  for (let t = 0; t < T; t++) {
    const [a, b, c] = [0, 1, 2].map((k) => I[t * 3 + k] * 3), e = [0, 1, 2].map((k) => P[b + k] - P[a + k]), f = [0, 1, 2].map((k) => P[c + k] - P[a + k]), n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
    for (let k = 0; k < 3; k++) { mid[t * 3 + k] = (P[a + k] + P[b + k] + P[c + k]) / 3; nor[t * 3 + k] = n[k] / 2; } all += area[t] = Math.hypot(...n) / 2; long[t] = Math.max(Math.hypot(...e), Math.hypot(...f), Math.hypot(...e.map((v, k) => v - f[k]))); const q = root(at[I[t * 3]]); if (!bodies.has(q)) bodies.set(q, []); bodies.get(q).push(t);
  }
  const far = (t, c) => (mid[t * 3] - c[0]) ** 2 + (mid[t * 3 + 1] - c[1]) ** 2 + (mid[t * 3 + 2] - c[2]) ** 2, spot = (t) => [mid[t * 3], mid[t * 3 + 1], mid[t * 3 + 2]], sum = (L) => L.reduce((a, t) => a + (skin.has(t) ? 0 : area[t]), 0), [, many, thick] = CLAY[0].test(name) ? CLAY : ELSE; let groups = [], VN = null;
  for (let L of bodies.values()) {
    const s = sum(L) / all; if (loose) { L = L.filter((t) => long[t] < 0.3 || area[t] < 0.012); if (!L.length) continue; }
    if (s < 0.3 || L.length < 8) { groups.push(L); continue; }
    const m = loose ? 44 : Math.round(many * Math.min(1, 0.3 + s * 0.8)), seeds = [spot(L[Math.floor(r() * L.length)])]; while (seeds.length < m) { let best = L[0], d = -1; for (const t of L) { const q = Math.min(...seeds.map((c) => far(t, c))) * r.range(loose ? 0.6 : 0.3, 1); if (q > d) { d = q; best = t; } } seeds.push(spot(best)); }
    const cells = seeds.map(() => []);
    if (!loose) {
      if (!VN) { VN = new Float32Array(up.length * 3); for (let t = 0; t < T; t++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) VN[at[I[t * 3 + j]] * 3 + k] += nor[t * 3 + k]; P = Array.from(P); I = Array.from(I); UV = Array.from(UV); mid = Array.from(mid); nor = Array.from(nor); area = Array.from(area); }
      crack(L, seeds, thick, (t) => [0, 1, 2].map((j) => { const i = I[t * 3 + j], w = at[i] * 3, l = Math.hypot(VN[w], VN[w + 1], VN[w + 2]) || 1; return [P[i * 3], P[i * 3 + 1], P[i * 3 + 2], UV[i * 2], UV[i * 2 + 1], VN[w] / l, VN[w + 1] / l, VN[w + 2] / l]; }), (k, C, outer) => {
        const t = area.length, v = P.length / 3, [a, b, c] = C, e = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], f = [c[0] - a[0], c[1] - a[1], c[2] - a[2]], n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]], A = Math.hypot(...n) / 2; if (A < 1e-8) return;
        for (const q of C) { P.push(q[0], q[1], q[2]); UV.push(q[3], q[4]); } I.push(v, v + 1, v + 2); for (let q = 0; q < 3; q++) { mid.push((a[q] + b[q] + c[q]) / 3); nor.push(n[q] / 2); } area.push(A); if (!outer) skin.add(t); cells[k].push(t);
      }); groups.push(...cells.filter((l) => l.some((t) => !skin.has(t)))); continue;
    }
    for (const t of L) { tuft[t] = 1; let k = 0, d = 1e9; seeds.forEach((c, i) => { const q = far(t, c); if (q < d) { d = q; k = i; } }); cells[k].push(t); } groups.push(...cells.filter((l) => l.length));
  }
  const heart = (L) => { const c = [0, 0, 0], s = sum(L) || 1; for (const t of L) if (!skin.has(t)) for (let k = 0; k < 3; k++) c[k] += mid[t * 3 + k] * area[t] / s; return c; };
  if (groups.length > MOST) { groups.sort((a, b) => sum(b) - sum(a)); const big = groups.slice(0, MOST), C = big.map(heart); for (const L of groups.slice(MOST)) { let k = 0, d = 1e9; C.forEach((c, i) => { const q = far(L[0], c); if (q < d) { d = q; k = i; } }); big[k].push(...L); } groups = big; }
  const bend = loose ? up.map(() => [r.range(-0.07, 0.07), r.range(-0.07, 0.07), r.range(-0.07, 0.07)]) : null;
  const pos = [], uv = [], own = [], ix = [], U2 = g.attributes.uv, list = groups.map((L, k) => {
    const c = heart(L), to = new Map(), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9], N = [0, 0, 0]; let r2 = 0;
    let wall = false; for (const t of L) for (let j = 0; j < 3; j++) { if (skin.has(t)) wall = true; else N[j] += nor[t * 3 + j]; const i = I[t * 3 + j]; let v = to.get(i); if (v === undefined) { to.set(i, v = own.length); own.push(k); let q = 0; for (let a = 0; a < 3; a++) { const x = tuft[t] ? c[a] + (P[i * 3 + a] - c[a]) * 0.72 + bend[at[i]][a] : P[i * 3 + a]; lo[a] = Math.min(lo[a], x); hi[a] = Math.max(hi[a], x); pos.push(x - c[a]); q += (x - c[a]) ** 2; } r2 = Math.max(r2, q); uv.push(UV[i * 2], UV[i * 2 + 1]); } ix.push(v); }
    const e = [0, 1, 2].map((a) => hi[a] - lo[a]), s = Math.hypot(...N), open = s > 0.45 * sum(L), a = e.indexOf(Math.min(...e)); return { c, n: open ? N.map((v) => v / s) : [0, 1, 2].map((i) => +(i === a)), h: open ? (wall ? 0.004 + thick / 2 : 0.012) : e[a] / 2, wall, r: Math.sqrt(r2), ball: !open && e[a] > 0.7 * Math.max(...e) && L.length > 20 };
  });
  const G = new THREE.InstancedBufferGeometry(); G.instanceCount = 1; G.setIndex(ix); G.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); G.setAttribute('uv', new THREE.BufferAttribute(new U2.array.constructor(uv), 2, U2.normalized)); G.setAttribute('aI', new THREE.Float32BufferAttribute(own, 1)); G.setAttribute('iT', new THREE.InstancedBufferAttribute(new Float32Array([1, 1, 1, 0]), 4)); return { geometry: G, list };
}

// What does not break: a steel drum, a full sack, a basket. It is knocked over in one piece and rolls on (roll: how willingly; a sack only slides). → like split(), with one piece
const WHOLE = [[/barrel|drum/, 1], [/basket/, 0.7], [/sack/, 0]];
function solid(g, box, roll) {
  const P = g.attributes.position.array, U2 = g.attributes.uv, c = ['x', 'y', 'z'].map((a) => (box.min[a] + box.max[a]) / 2), pos = new Float32Array(P.length); for (let i = 0; i < P.length; i++) pos[i] = P[i] - c[i % 3];
  const G = new THREE.InstancedBufferGeometry(); G.instanceCount = 1; G.setIndex(g.index); G.setAttribute('position', new THREE.BufferAttribute(pos, 3)); G.setAttribute('uv', U2); G.setAttribute('aI', new THREE.BufferAttribute(new Uint8Array(P.length / 3), 1)); G.setAttribute('iT', new THREE.InstancedBufferAttribute(new Float32Array([1, 1, 1, 0]), 4));
  const R = (box.max.x - box.min.x + box.max.z - box.min.z) / 4; return { geometry: G, list: [{ c, n: [0, 1, 0], h: (box.max.y - box.min.y) / 2, r: R / 0.8, R, roll, whole: true }] };      // (h along its axis, R across it: so _step holds it on the street at every angle)
}

class Wrecks {
  constructor(world, models) {
    this.w = world; this.all = []; const r = rng(world.track.seed * 13 + 5); this.r = r; const quat = [0, 0, 0, 1]; this.q = quat;
    for (const M of models) {
      const one = WHOLE.find(([n]) => n.test(M.name)), parts = M.parts.filter((p) => p.geometry.index && p.geometry.attributes.uv).map((p) => ({ ...(one ? solid(p.geometry, M.box, one[1]) : split(p.geometry, r, /hay|straw/.test(M.name), M.name)), from: p.material })); if (!parts.length) continue;
      for (let i = 0; i < (one ? 4 : 2); i++) {      // (so many of the same kind may be in the air at a time)
        const W = { M, on: false, one: !!one, parts: parts.map(({ geometry, list, from }, k) => {
          const D = from.defines, m = bakedMaterial(from.uniforms.map.value, { cut: !!D.CUT, shadow: !!D.SHADOW, soft: !!D.SOFT, a2c: !!D.A2C }), pc = new Float32Array(MOST * 8); if (D.DIM) m.defines.DIM = D.DIM; m.uniforms.uMix = from.uniforms.uMix; m.side = THREE.DoubleSide; m.uniforms.uPc = { value: pc };
          m.vertexShader = m.vertexShader.replace('void main() {', `attribute float aI; uniform vec4 uPc[ ${MOST * 2} ];\nvoid main() {`).replace(/vec4 p = vec4\( position, 1\.0 \); vec3 w = vec3\([^;]*;/, PLACE); world.kits.mats.set(`wreck ${M.name} ${k} ${i}`, m);      // (so it follows the quality level like the others)
          if (!one) m.fragmentShader = m.fragmentShader.replace('mediump vec4 t = texture2D( map, vUv );', `mediump vec4 t = texture2D( map, vUv ); { float v = max( t.r, max( t.g, t.b ) ), k = clamp( ( ${world.look.night ? '0.10 + 0.70' : '0.32 + 0.42'} * v ) / max( v, 0.02 ), 1.0, 4.0 ); t.rgb = mix( t.rgb, texture2D( map, vUv, 4.0 ).rgb, clamp( k * 1.5 - 1.6, 0.0, 1.0 ) ); /* (the darkest texels carry nothing but the noise of the packed picture) */ t.rgb *= k * mix( vec3( 1.0 ), vec3( ${world.look.night ? '1.0, 1.0, 1.0' : '1.16, 1.0, 0.74'} ), min( k - 1.0, 1.0 ) ); }`);      // (what lay in the dark inside the thing, lit by the blue sky alone, comes into the sun)
          const o = new THREE.Mesh(geometry, m); o.name = 'Wreck'; o.frustumCulled = false; o.matrixAutoUpdate = false; o.visible = false; world.scene.add(o); return { o, pc, list, S: new Float32Array(list.length * STEP) };
        }) }; this.all.push(W);
      }
    }
    world.addUpdater((dt, w) => { for (const W of this.all) if (W.on) this._fly(W, Math.min(dt, 0.05), w.cam); });
  }
  end(o) { for (const W of this.all) if (W.on && (!o || W.of === o)) this._off(W); }
  _off(W) { W.on = false; for (const p of W.parts) p.o.visible = false; }
  // o: the thing, e: the blow (place and speed of the rider)
  burst(o, e) {
    const M = o.e.model, r = this.r, L = this.all.filter((W) => W.M === M); if (!L.length) return; const W = L.find((q) => !q.on) || L.reduce((a, q) => (q.t > a.t ? q : a)), m = o.e.m, k = o.e.scale, v = Math.min(14, Math.max(3, e.speed || 6)), side = r() < 0.5 ? -1 : 1; W.on = true; W.of = o; W.t = 0; W.k = k;
    const h = o.e.rot / 2, sy = Math.sin(h), cy = Math.cos(h);
    if (W.one) {      // tipped over at once (the wheel hides that moment) and struck away from the rider: ahead of him down the street and to the side he does not ride on, so it never comes between him and the eye
      const { list: [q], S } = W.parts[0], z0 = m[11] - e.z, go = Math.abs(z0) > 0.1 ? Math.sign(z0) : m[11] < -0.4 ? -1 : 1, fast = Math.min(19, Math.max(3, e.speed || 6)), a = go * r.range(0.95, 1.3) / 2, off = r.range(-0.16, 0.16), sa = Math.sin(a), ca = Math.cos(a), so = Math.sin(off), co = Math.cos(off), [x, y, z] = q.c; for (let j = 0; j < 3; j++) S[j] = m[j * 4] * x + m[j * 4 + 1] * y + m[j * 4 + 2] * z + m[j * 4 + 3];
      S[3] = fast * r.range(1.02, 1.24); S[4] = r.range(1.5, 2.4) + fast * 0.07; S[5] = go * (Math.abs(z0) > 0.35 ? r.range(1.2, 2.2) : r.range(2, 3.1)); S[6] = sa * co; S[7] = ca * so; S[8] = -sa * so; S[9] = ca * co; S[10] = go * r.range(0.5, 2); S[11] = r.range(-1, 1); S[12] = -r.range(2, 5); S[13] = 1; S[14] = 0; S[15] = 1; W.parts.forEach((p, i) => { if (i) p.S.set(S); p.o.visible = true; });
    } else for (const { list, S, o: mesh } of W.parts) { list.forEach((q, i) => {
      const b = i * STEP, [x, y, z] = q.c; for (let a = 0; a < 3; a++) S[b + a] = m[a * 4] * x + m[a * 4 + 1] * y + m[a * 4 + 2] * z + m[a * 4 + 3];
      const out = S[b + 2] - e.z, wild = q.ball ? 5 : 11; const f = q.wall ? 0.62 : 1; S[b + 3] = v * r.range(0.32, q.ball ? 1.12 : 0.95) * f; S[b + 4] = (r.range(0.6, 3.4) + v * 0.12 + y * 1.5) * f; S[b + 5] = out * 7 + (Math.abs(out) < 0.05 ? side : Math.sign(out)) * r.range(q.wall ? 0.7 : 0.1, 2.1) + r.range(-0.5, 0.5);
      S[b + 6] = 0; S[b + 7] = sy; S[b + 8] = 0; S[b + 9] = cy; for (let a = 10; a < 13; a++) S[b + a] = r.range(-wild, wild); S[b + 13] = 1; S[b + 14] = 0; S[b + 15] = q.ball && r() < 0.3 ? 0.42 : 1;
    }); mesh.visible = true; }
    this._fly(W, 0, this.w.cam);
  }
  _ground(x, z) { return this.w.H(x, z); }
  _fly(W, dt, cam) {
    W.t += dt; const n = Math.max(1, Math.ceil(dt / 0.018)), h = dt / n, k = W.k; let front = -1e9;
    for (const { list, S, pc } of W.parts) for (let i = 0; i < list.length; i++) {
      const p = list[i], b = i * STEP; for (let j = 0; j < n && !S[b + 14]; j++) this._step(S, b, p, k, h, W.t); if (S[b] > front) front = S[b];
      const c = i * 8; pc[c] = S[b]; pc[c + 1] = S[b + 1]; pc[c + 2] = S[b + 2]; pc[c + 3] = S[b + 13]; pc[c + 4] = S[b + 6]; pc[c + 5] = S[b + 7]; pc[c + 6] = S[b + 8]; pc[c + 7] = S[b + 9];
    }
    if (W.t > 9 || (cam && cam.position.x > front + 2.5)) this._off(W);
  }
  // One piece, one moment: it flies, strikes the street, jumps less every time; boards and shards come to lie flat, fruit rolls on down the street and some of it bursts
  _step(S, b, p, k, h, t) {
    if (!(h > 0)) return; S[b + 4] -= 11 * h; let x = S[b] + S[b + 3] * h, y = S[b + 1] + S[b + 4] * h, z = S[b + 2] + S[b + 5] * h; const wall = p.whole ? -2.4 : -2.7; if (z < wall && S[b + 5] < 0) { z = wall; S[b + 5] *= -0.35; }
    const qx = S[b + 6], qy = S[b + 7], qz = S[b + 8], qw = S[b + 9], [nx, ny, nz] = p.n, cx = qy * nz - qz * ny + qw * nx, cy = qz * nx - qx * nz + qw * ny, cz = qx * ny - qy * nx + qw * nz; let ux = nx + 2 * (qy * cz - qz * cy), uy = ny + 2 * (qz * cx - qx * cz), uz = nz + 2 * (qx * cy - qy * cx);      // its flat side, in the world
    const g = this._ground(x, z), lean = Math.sqrt(Math.max(0, 1 - uy * uy)), sup = (p.ball ? p.h * S[b + 13] : p.h * Math.abs(uy) + p.r * 0.8 * lean) * k; let wx = S[b + 10], wy = S[b + 11], wz = S[b + 12];
    if (y < g + sup && y > g - 1.2) {
      const sl = Math.max(-0.9, Math.min(0.9, (this._ground(x + 0.18, z) - this._ground(x - 0.18, z)) / 0.36)), into = S[b + 4] - sl * S[b + 3]; y = g + sup;
      if (into < 0) {
        const hard = into < -1.1; if (p.whole) {      // comes to lie, turns across the street and rolls down it, slower and slower
          const f = hard ? 0.8 : Math.exp(-(p.roll ? 0.55 / p.roll : 5) * h); S[b + 3] = S[b + 3] * f - sl * 5 * p.roll * h; S[b + 5] *= hard ? 0.7 : Math.exp(-2.5 * h); S[b + 4] = sl * S[b + 3] - (hard ? into * 0.3 : 0); if (hard) { wx *= 0.5; wy *= 0.5; }
          const l = Math.hypot(ux, uz), tx = p.roll || l < 0.05 ? 0 : ux / l, tz = p.roll || l < 0.05 ? Math.sign(uz) || 1 : uz / l, turn = hard ? 0 : 7; if (turn) { wx = uy * tz * turn; wy = (uz * tx - ux * tz) * turn; } wz = -uy * tx * turn - (p.roll ? S[b + 3] / (p.R * k) : 0); if (!hard && Math.abs(S[b + 3]) + Math.abs(S[b + 5]) < 0.1 && lean > 0.97) S[b + 14] = 1;
        } else { if (p.ball && hard && S[b + 15] < 1 && S[b + 13] === 1) { S[b + 13] = S[b + 15]; S[b + 3] *= 0.3; S[b + 5] *= 0.3; } const soft = p.ball && S[b + 13] === 1, f = soft ? (hard ? 0.86 : 1 - 0.5 * h) : hard ? 0.62 : Math.exp(-7 * h);
        S[b + 3] *= f; S[b + 5] *= f; if (soft) S[b + 3] -= sl * 6 * h; S[b + 4] = sl * S[b + 3] - (hard ? into * (p.ball ? 0.36 : 0.26) : 0);
        if (soft) { const R = Math.max(0.02, p.h * k); wx = S[b + 5] / R; wy = 0; wz = -S[b + 3] / R; } else if (hard) { wx *= 0.55; wy *= 0.55; wz *= 0.55; }
        else if (!p.ball) {      // … and turns onto its flat side, along the slope
          const s = Math.sign(uy) || 1, L = 1 / Math.hypot(1, sl), ax = -sl * L * s, ay = L * s; wx = (uy * 0 - uz * ay) * 13; wy = (uz * ax - ux * 0) * 13; wz = (ux * ay - uy * ax) * 13;
        } else { wx = wy = wz = 0; }
        if (!soft && !hard && Math.abs(S[b + 3]) + Math.abs(S[b + 5]) < 0.12 && lean < 0.5) S[b + 14] = 1; }
      }
    }
    S[b] = x; S[b + 1] = y; S[b + 2] = z; S[b + 10] = wx; S[b + 11] = wy; S[b + 12] = wz; const a = h / 2, dx = qx + a * (wx * qw + wy * qz - wz * qy), dy = qy + a * (wy * qw + wz * qx - wx * qz), dz = qz + a * (wz * qw + wx * qy - wy * qx), dw = qw - a * (wx * qx + wy * qy + wz * qz), l = 1 / Math.hypot(dx, dy, dz, dw); S[b + 6] = dx * l; S[b + 7] = dy * l; S[b + 8] = dz * l; S[b + 9] = dw * l;
  }
}
