// What moves in the air above a valley at sunrise: hot-air balloons (they rise and drift very slowly, swing a little, now and then the burner
// flashes), a flock of pigeons, and thin mist between the ridges. The balloons are copies of baked models: one draw call per model and picture.
// Their places are told as seen from the trail, so that the picture is right wherever the rider is, on a tall telephone as well as on a wide screen.
import * as THREE from 'three';
import { U, FOG_V } from './globals.js';
import { DEG, clamp, rng, smoothstep } from '../core/math.js';

const still = () => {}, HIGH = 12.5, FLAME = 3.3;                     // middle of the envelope and the burner above the underside of the basket (m)

// Height of the camera behind the rider: the trail, smoothed, so that nothing in the sky follows a jump
export function eyeLine(T, up = 3.1, wide = 14) {
  const memo = new Map(), at = (i) => { let v = memo.get(i); if (v === undefined) { let s = 0, n = 0; for (let q = -wide; q <= wide; q += 2) { const k = wide + 2 - Math.abs(q); s += T.street(clamp(i * 4 + q, T.x0, T.finishX + 50)) * k; n += k; } memo.set(i, v = s / n + up); } return v; };
  return (x) => { const f = x / 4, i = Math.floor(f); return at(i) + (at(i + 1) - at(i)) * (f - i); };
}

// list: { model, … } with one of
//   at, d, az, el   seen from the trail at x = at: d metres away, az degrees to the right of the trail, el degrees above the eye (middle of the envelope); zz: this far to the right of the trail instead of az
//   x, y, z         a fixed place (y: underside of the basket)
// follow: 0 stays where it is … 1 moves along like the sky; rise: metres higher per metre of trail; side: the same to the right; fire: 0 never, 1 often;
// flash: the burner roars when the camera passes this x; from, to: stretch of the trail where it is shown; still: stands on the ground (far rocks are drawn the same way);
// haze: what shall stand out of the morning air gets only this share of it (counts for all copies of the model; as an option of the class: for all);
// melt: [a, b] its foot dissolves in the mist, from nothing at a metres above its origin to solid at b
export class Balloons {
  constructor(w, list, { near = 62, seed = 7, haze = 0 } = {}) {
    this.w = w; this.near = near; this.eye = eyeLine(w.track); this.all = []; this.sets = []; this.airs = []; const r = this.r = rng(seed), by = new Map();
    for (const o of list) {
      const m = w.kits.get(o.model); if (!m) continue; const s = o.scale || 1, b = { follow: 0, rise: 0, side: 0, fire: 0.5, from: -1e9, to: 1e9, ...o, m, scale: s, ph: r() * 6.28, rot: (o.rot || 0) * DEG, next: 1.5 + r() * 8, on: 0, len: 1 };
      if (o.at !== undefined) { const c = o.at - 8.6, k = o.d * Math.cos(o.el * DEG); b.cx = c; b.cy = this.eye(c); b.x = c + k * Math.cos(o.az * DEG); b.z = o.zz ?? k * Math.sin(o.az * DEG); b.y = b.cy + o.d * Math.sin(o.el * DEG) - HIGH * s; } else { b.cx = o.x - 60; b.cy = 0; }
      this.all.push(b); let L = by.get(m); if (!L) by.set(m, L = []); L.push(b);
    }
    for (const [m, L] of by) for (const far of m.far ? [0, 1] : [null]) {
      const at = ['iA', 'iB', 'iC', 'iT'].map(() => { const a = new THREE.InstancedBufferAttribute(new Float32Array(L.length * 4), 4); a.setUsage(THREE.DynamicDrawUsage); return a; });
      const meshes = (far ? m.far : m.parts).map((p) => { const g = new THREE.InstancedBufferGeometry(); g.setIndex(p.geometry.index); for (const k in p.geometry.attributes) g.setAttribute(k, p.geometry.attributes[k]); ['iA', 'iB', 'iC', 'iT'].forEach((k, i) => g.setAttribute(k, at[i])); g.instanceCount = 0; const k = L[0].haze ?? haze, o = new THREE.Mesh(g, k ? this._clear(p.material, k, L[0].dim, L[0].melt) : p.material); o.name = m.name; o.frustumCulled = false; o.matrixAutoUpdate = false; o.updateMatrixWorld = still; o.renderOrder = 12; o.visible = false; w.scene.add(o); return o; });
      this.sets.push({ L, far, at, meshes });
    }
    if (this.all.some((b) => !b.still)) this._flames(); w.addUpdater((dt) => this.update(dt));
  }
  // The same material with less haze and, if wanted, darker (dim: red, green, blue)
  _clear(m, k, dim = null, melt = null) {
    let a = this.airs.find((q) => q.k === k); if (!a) this.airs.push(a = { k, v: { value: new THREE.Vector4() } });
    return new THREE.ShaderMaterial({ vertexShader: m.vertexShader, fragmentShader: m.fragmentShader, defines: { ...m.defines, OWN_AIR: 1, ...(dim && { DIM: `vec3( ${dim.map((q) => q.toFixed(3)).join(', ')} )` }), ...(melt && { MELT: `vec2( ${melt.map((q) => q.toFixed(3)).join(', ')} )` }) }, uniforms: { ...m.uniforms, uFogP: a.v }, userData: { own: { uFogP: a.v } }, fog: false, toneMapped: false, side: m.side, transparent: m.transparent || !!melt, depthWrite: m.depthWrite });
  }
  // The flame of the burner and the light it throws into the cloth: two small additive pictures per balloon, one draw call, only while one burns
  _flames() {
    const n = this.fires = this.all.filter((b) => !b.still), g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]);
    this.fp = new THREE.InstancedBufferAttribute(new Float32Array(n.length * 8), 4); this.fq = new THREE.InstancedBufferAttribute(new Float32Array(n.length * 8), 4); for (const a of [this.fp, this.fq]) a.setUsage(THREE.DynamicDrawUsage); g.setAttribute('at', this.fp); g.setAttribute('how', this.fq); g.instanceCount = 0;
    const m = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false, toneMapped: false, uniforms: { ...U },
      vertexShader: `${FOG_V} attribute vec4 at, how; varying vec2 vQ; varying vec3 vC; varying float vK;
        void main() { vec3 v = at.xyz - cameraPosition; vK = how.w; vQ = position.xy; vC = ( vK > 0.5 ? vec3( 1.0, 0.40, 0.10 ) : vec3( 1.0, 0.72, 0.34 ) ) * how.z * ( 1.0 - fogOf( v ).a ); vec4 p = viewMatrix * vec4( at.xyz, 1.0 ); p.xyz *= 1.0 - at.w / max( length( p.xyz ), at.w * 1.5 ); p.xy += position.xy * how.xy; gl_Position = projectionMatrix * p; }`,
      fragmentShader: `varying vec2 vQ; varying vec3 vC; varying float vK;
        void main() { vec2 q = vQ; if( vK < 0.5 ) q.x /= 1.0 - 0.62 * ( q.y * 0.5 + 0.5 ); float r = dot( q, q ); if( r >= 1.0 ) discard; float k = 1.0 - r; gl_FragColor = vec4( vC * ( vK > 0.5 ? k * k * 0.8 : k * ( 0.5 + 1.5 * k * k ) ), 1.0 ); }` });
    const o = this.flame = new THREE.Mesh(g, m); o.name = 'Flames'; o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = 72; o.visible = false; this.w.scene.add(o);
  }
  // One hears what one sees: world.heard(number of the sound in the ambience of the place, side, loudness) is set by the game; without it nothing happens
  _roar(b) { if (b.seen && b.dist < 120) this.w.heard?.(0, clamp(b.Z / 25, -0.9, 0.9), clamp(2.2 - b.dist / 45, 0.3, 1.8)); }
  update(dt) {
    const w = this.w, c = w.cam.position, t = w.time, low = w.placer.low, near = this.near * (w.q.lod || 1), far = w.biome.see || 900;
    for (const b of this.all) {
      const k = c.x - b.cx, f = b.follow; b.X = b.x + f * k; b.Y = b.y + (f ? f * (this.eye(c.x) - b.cy) : 0) + b.rise * k; b.Z = b.z + b.side * k;
      if (!b.still) { b.X += 0.7 * Math.sin(t * 0.11 + b.ph); b.Y += 1.1 * Math.sin(t * 0.16 + b.ph * 1.7); b.Z += 0.6 * Math.sin(t * 0.09 + b.ph * 2.3); }
      const dx = b.X - c.x, dy = b.Y + HIGH - c.y, dz = b.Z - c.z; b.dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
      b.seen = c.x >= b.from && c.x < b.to && dx > -16 && b.dist < far && (low || b.Z < -14);       // from the side: nothing between the camera and the rider
    }
    for (const a of this.airs) { a.v.value.copy(U.uFogP.value); a.v.value.x *= a.k; }
    for (const S of this.sets) {
      let n = 0; const [A, B, C, T] = S.at.map((a) => a.array);
      for (const b of S.L) {
        if (!b.seen || (S.far !== null && (b.dist > near) !== !!S.far)) continue; const s = b.scale, y = b.still ? 0 : HIGH * s, p = b.still ? 0 : 0.020 * Math.sin(t * 0.55 + b.ph), q = b.still ? 0 : 0.016 * Math.sin(t * 0.43 + b.ph * 1.9), a = b.rot + (b.still ? 0 : 0.10 * Math.sin(t * 0.07 + b.ph)), e = Math.cos(a), h = Math.sin(a), o = n * 4, u = b.tint;
        A[o] = e * s; A[o + 1] = -p * s; A[o + 2] = h * s; A[o + 3] = b.X + p * y; B[o] = (p * e + q * h) * s; B[o + 1] = s; B[o + 2] = (p * h - q * e) * s; B[o + 3] = b.Y; C[o] = -h * s; C[o + 1] = q * s; C[o + 2] = e * s; C[o + 3] = b.Z - q * y; T[o] = u ? u[0] : 1; T[o + 1] = u ? u[1] : 1; T[o + 2] = u ? u[2] : 1; T[o + 3] = b.ph % 1; n++;
      }
      if (n || S.n) for (const a of S.at) { a.clearUpdateRanges(); a.addUpdateRange(0, n * 4); a.needsUpdate = true; } S.n = n; for (const m of S.meshes) { m.geometry.instanceCount = n; m.visible = n > 0; }
    }
    if (!this.flame) return; let n = 0; const P = this.fp.array, Q = this.fq.array;
    for (const b of this.fires) {
      if (b.flash !== undefined && this.cx < b.flash && c.x >= b.flash && c.x < b.flash + 9) { b.on = b.len = 2.1; b.next = b.len + 5; this._roar(b); } if (!b.fire) continue; b.next -= dt; if (b.next < 0) { if (b.on <= 0) { b.on = b.len = 0.7 + 1.1 * this.r(); this._roar(b); } b.next = b.len + (3.5 + 9 * this.r()) / b.fire; } if (b.on <= 0) continue; b.on -= dt; if (!b.seen) continue;
      const g = b.len - b.on, k = smoothstep(0, 0.10, g) * smoothstep(0, 0.22, b.on) * (0.86 + 0.14 * Math.sin(t * 47 + b.ph)), s = b.scale; for (const kind of [0, 1]) { const o = n * 4; P[o] = b.X; P[o + 1] = b.Y + (kind ? 7.4 : FLAME) * s; P[o + 2] = b.Z; P[o + 3] = kind ? 8.6 * s : 0.8 * s; Q[o] = (kind ? 5.2 : 0.42) * s; Q[o + 1] = (kind ? 6.4 : 1.35) * s; Q[o + 2] = k * (kind ? 0.42 : 1.5); Q[o + 3] = kind; n++; }
    }
    this.cx = c.x; if (n) { this.fp.needsUpdate = this.fq.needsUpdate = true; } this.flame.geometry.instanceCount = n; this.flame.visible = n > 0;
  }
}

// Pigeons that burst out of their niches when the rider comes, wheel once over the valley and are gone. One draw call of four triangles per bird
export class Flock {
  constructor(w, { x, y, z, at, n = 44, seed = 3, turn = 1 }) {
    const r = rng(seed), g = new THREE.InstancedBufferGeometry(), A = []; for (let i = 0; i < n; i++) A.push((r() - 0.5) * 9, (r() - 0.5) * 5, (r() - 0.5) * 2, r());
    g.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0.17, 0, 0, -0.10, 0.37, 0, -0.03, -0.37, 0, -0.03, 0.045, 0.01, 0, -0.045, 0.01, 0, 0, 0, -0.25], 3)); g.setIndex([0, 2, 1, 0, 1, 3, 0, 4, 6, 0, 6, 5]); g.setAttribute('who', new THREE.InstancedBufferAttribute(new Float32Array(A), 4)); g.instanceCount = n;
    const u = this.u = { ...U, T: { value: -1 }, P: { value: new THREE.Vector3(x, y, z) }, S: { value: turn } }, m = new THREE.ShaderMaterial({ side: THREE.DoubleSide, fog: false, toneMapped: false, uniforms: u,
      vertexShader: `${FOG_V} attribute vec4 who; uniform float T, S; uniform vec3 P; varying vec3 vC; varying vec4 vF;
        vec3 way( float t ) { float a = t * 0.62, R = 15.0 + 7.0 * who.w; return vec3( R * sin( a ) + 5.0 * t, 1.6 * t + 5.0 * ( 1.0 - exp( - t * 1.3 ) ) + sin( t * 1.1 + who.w * 6.0 ), S * R * ( 1.0 - cos( a ) ) ); }
        void main() { float t = max( 0.0, T - who.w * 0.9 ), k = 1.0 - exp( - t * 0.8 ); vec3 c = P + way( t ) + who.xyz * ( 0.45 + 1.1 * k ), f = normalize( way( t + 0.05 ) - way( t ) + vec3( 1e-3, 0.0, 0.0 ) ), s = normalize( vec3( f.z, 0.0, - f.x ) ), up = cross( f, s );
          float beat = sin( T * ( 24.0 + 7.0 * who.w ) + who.w * 40.0 ), glide = smoothstep( 0.35, 0.8, sin( T * 0.9 + who.w * 9.0 ) ) * k; vec3 q = position; q.y += abs( q.x ) * mix( beat * 0.95, 0.22, glide ); q *= 1.25;
          vec3 w = c + s * q.x + up * q.y * sign( up.y + 1e-3 ) + f * q.z; vF = fogOf( w - cameraPosition ); float l = 0.62 + 0.30 * beat * sign( q.x ) * 0.5 + 0.2 * step( 0.3, abs( position.x ) ); vC = mix( vec3( 0.42, 0.42, 0.50 ), vec3( 0.93, 0.88, 0.84 ), step( 0.62, who.w ) ) * l * vec3( 1.15, 1.0, 0.92 );
          gl_Position = t > 0.0 ? projectionMatrix * viewMatrix * vec4( w, 1.0 ) : vec4( 2.0, 2.0, 2.0, 1.0 ); }`,
      fragmentShader: 'varying vec3 vC; varying vec4 vF; void main() { gl_FragColor = vec4( vC * ( 1.0 - vF.a ) + vF.rgb, 1.0 ); }' });
    const o = this.mesh = new THREE.Mesh(g, m); o.name = 'Flock'; o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = 28; o.visible = false; w.scene.add(o); let last = -1e9;
    w.addUpdater((dt, W, hero) => { const T = u.T; if (T.value < 0 && last < at && hero.x >= at && hero.x < at + 12) T.value = 0; else if (T.value >= 0) T.value += dt; if (T.value > 13 || hero.x < last - 20) T.value = -1; last = hero.x; o.visible = T.value >= 0; });
  }
}

// Thin mist that lies in the hollows, in the colour of the haze: a few large soft pictures, one draw call. list: [x, y, z, width, height, how dense]
export function mist(w, list, { near = 26, fade = 60 } = {}) {
  if (!list.length || w.q.post === false && w.q.lod < 0.6) return null; const A = [], S = [], r = rng(19); for (const [x, y, z, a, b, k] of list) { A.push(x, y, z, r()); S.push(a / 2, b / 2, k); }
  const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.setAttribute('at', new THREE.InstancedBufferAttribute(new Float32Array(A), 4)); g.setAttribute('size', new THREE.InstancedBufferAttribute(new Float32Array(S), 3)); g.instanceCount = list.length;
  const m = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, fog: false, toneMapped: false, uniforms: { ...U, N: { value: new THREE.Vector2(near, fade) } },
    vertexShader: `${FOG_V} attribute vec4 at; attribute vec3 size; uniform vec2 N; uniform float uTime; varying vec3 vQ; varying vec4 vC;
      void main() { vec3 v = at.xyz - cameraPosition; float d = length( v ); vec3 c = fogOf( v ).rgb / max( fogOf( v ).a, 1e-3 ); float k = size.z * smoothstep( N.x, N.y, d ) * smoothstep( 620.0, 440.0, d ); vC = vec4( c * 1.03, k ); vQ = vec3( position.xy, at.w * 9.0 + uTime * 0.03 ); vec4 p = viewMatrix * vec4( at.xyz, 1.0 ); p.xy += position.xy * size.xy; gl_Position = k > 0.004 && v.x > - 8.0 ? projectionMatrix * p : vec4( 2.0, 2.0, 2.0, 1.0 ); }`,
    fragmentShader: `varying vec3 vQ; varying vec4 vC; void main() { float r = 1.0 - dot( vQ.xy, vQ.xy ); if( r <= 0.0 ) discard; float n = 0.62 + 0.38 * sin( vQ.x * 3.7 + vQ.z + 1.4 * sin( vQ.y * 3.1 + vQ.z * 1.7 ) ); gl_FragColor = vec4( vC.rgb, vC.a * r * r * n ); }` });
  const o = new THREE.Mesh(g, m); o.name = 'Mist'; o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = 60; w.scene.add(o); return o;
}

// Sunbeams in dusty air: through the gaps of a canyon, into the mouth of a tunnel. A few long soft pictures that lie along the light, one draw call.
// list: [x, y, z, width, length, how bright]: x, y, z is the upper end (where the light comes over the edge); it runs down away from the sun
export function rays(w, list, { near = 5, fade = 14, color = [1.0, 0.80, 0.52] } = {}) {
  if (!list.length || w.q.post === false && w.q.lod < 0.6) return null; const L = w.sun, s = new THREE.Vector3(-L.x, -L.y, -L.z).normalize(), p = new THREE.Vector3(1, 0, 0).cross(s).normalize(), A = [], S = [], r = rng(23);
  for (const [x, y, z, a, b, k] of list) for (const [q, m] of [[-0.34, 0.75], [0.02, 1], [0.36, 0.8]]) { A.push(x + q * a, y, z, r()); S.push(a * (0.30 + 0.16 * r()), b, k * m); }          // three thin sheets one behind the other make a body
  const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.setAttribute('at', new THREE.InstancedBufferAttribute(new Float32Array(A), 4)); g.setAttribute('size', new THREE.InstancedBufferAttribute(new Float32Array(S), 3)); g.instanceCount = A.length / 4;
  const m = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, fog: false, toneMapped: false, uniforms: { ...U, N: { value: new THREE.Vector2(near, fade) }, D: { value: s }, P: { value: p }, C: { value: new THREE.Vector3(...color) } },
    vertexShader: `attribute vec4 at; attribute vec3 size; uniform vec2 N; uniform vec3 D, P; uniform float uTime; varying vec3 vQ; varying mediump float vK;
      void main() { vec3 c = at.xyz + D * position.x * size.y + P * position.y * size.x * ( 1.0 + 0.35 * position.x ); float d = c.x - cameraPosition.x; vK = size.z * smoothstep( N.x, N.y, d ) * smoothstep( 64.0, 40.0, d ); vQ = vec3( position.xy, at.w * 9.0 + uTime * 0.10 ); gl_Position = at.x - cameraPosition.x > -14.0 && at.x - cameraPosition.x < 80.0 ? projectionMatrix * viewMatrix * vec4( c, 1.0 ) : vec4( 2.0, 2.0, 2.0, 1.0 ); }`,
    fragmentShader: `uniform mediump vec3 C; varying vec3 vQ; varying mediump float vK; void main() { float e = 1.0 - vQ.y * vQ.y, l = smoothstep( 0.0, 0.10, vQ.x ) * smoothstep( 1.0, 0.55, vQ.x ), n = 0.74 + 0.26 * sin( vQ.y * 5.0 + vQ.z + 1.6 * sin( vQ.x * 6.0 - vQ.z * 1.9 ) ); gl_FragColor = vec4( C * ( vK * e * e * l * n ), 1.0 ); }` });
  const o = new THREE.Mesh(g, m); o.name = 'Rays'; o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = 61; w.scene.add(o); w.addUpdater((dt, W) => { const x = W.cam.position.x; o.visible = list.some(([q]) => q - x > -16 && q - x < 82); }); return o;
}
