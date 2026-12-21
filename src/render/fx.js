// Particles, tyre tracks, pickups and weather.
import * as THREE from 'three';
import { U } from './globals.js';
import { clamp, clamp01, lerp, rng, TAU } from '../core/math.js';

const MAX = 1400, R = rng(4242);

// 4×2 sprite sheet drawn once: soft puff ×4, clod, leaf, streak, star
function sheet() {
  const c = document.createElement('canvas'); c.width = 512; c.height = 256; const g = c.getContext('2d'), r = rng(9);
  for (let k = 0; k < 4; k++) { const ox = k * 128 + 64, oy = 64; for (let i = 0; i < 46; i++) { const a = r() * TAU, d = Math.sqrt(r()) * 34, x = ox + Math.cos(a) * d, y = oy + Math.sin(a) * d, q = 10 + r() * 20, gr = g.createRadialGradient(x, y, 0, x, y, q); const al = 0.10 + 0.12 * r(); gr.addColorStop(0, `rgba(255,255,255,${al})`); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(k * 128, 0, 128, 128); } }
  g.save(); g.translate(64, 192); g.fillStyle = '#fff'; g.beginPath(); for (let i = 0; i < 9; i++) { const a = i / 9 * TAU, d = 34 + 20 * r(); g[i ? 'lineTo' : 'moveTo'](Math.cos(a) * d, Math.sin(a) * d); } g.fill(); g.restore();
  g.save(); g.translate(192, 192); g.fillStyle = '#fff'; g.beginPath(); g.moveTo(-50, 0); g.quadraticCurveTo(-8, -34, 50, 0); g.quadraticCurveTo(-8, 34, -50, 0); g.fill(); g.restore();
  { const gr = g.createLinearGradient(256, 0, 384, 0); gr.addColorStop(0, 'rgba(255,255,255,0)'); gr.addColorStop(0.75, 'rgba(255,255,255,1)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.beginPath(); g.ellipse(320, 192, 62, 9, 0, 0, TAU); g.fill(); }
  { const gr = g.createRadialGradient(448, 192, 0, 448, 192, 60); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.18, 'rgba(255,255,255,.8)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(384, 128, 128, 128); }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.NoColorSpace; return t;
}

// kind: sprite index, lit: 1 = shaded like a volume, add: additive (sparks, glow)
export class Particles {
  constructor(scene, light) {
    this.n = 0; this.p = Array.from({ length: MAX }, () => ({ life: 0 })); this.free = 0;
    const g = this.geo = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]);
    const A = (n, k) => { const a = new THREE.InstancedBufferAttribute(new Float32Array(MAX * k), k); a.setUsage(THREE.DynamicDrawUsage); g.setAttribute(n, a); return a; }; this.aP = A('iP', 4); this.aC = A('iC', 4); this.aS = A('iS', 4);
    this.u = { map: { value: sheet() }, uSun: { value: new THREE.Vector3(0, 1, 0) }, uSunC: { value: new THREE.Color(1, 1, 1) }, uAmb: { value: new THREE.Color(0.6, 0.65, 0.7) }, fogColor: { value: new THREE.Color() }, fogNear: { value: 1 }, fogFar: { value: 1e5 } };
    this.mat = new THREE.ShaderMaterial({ uniforms: this.u, transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, fog: true, defines: {},
      vertexShader: `attribute vec4 iP, iC, iS; varying vec4 vC; varying vec3 vT; varying vec2 vL; #include <fog_pars_vertex>
        void main(){ vec4 mvPosition = viewMatrix * vec4( iP.xyz, 1.0 ); float c = cos( iS.x ), s = sin( iS.x ); vec2 q = position.xy; vL = q * 2.0; q.x *= iS.y; q = vec2( q.x * c - q.y * s, q.x * s + q.y * c ) * iP.w; mvPosition.xy += q;
          vec2 u = position.xy + 0.5; float k = iS.z; vT = vec3( ( mod( k, 4.0 ) + u.x ) * 0.25, 1.0 - ( floor( k / 4.0 ) + 1.0 - u.y ) * 0.5, iS.w ); vC = iC; gl_Position = projectionMatrix * mvPosition; vFogV = transpose( mat3( viewMatrix ) ) * mvPosition.xyz; }`.replace('#include <fog_pars_vertex>', '\nvarying vec3 vFogV;\n'),
      fragmentShader: `varying vec4 vC; varying vec3 vT; varying vec2 vL; uniform sampler2D map; uniform vec3 uSun, uSunC, uAmb;
        #include <fog_pars_fragment>
        void main(){ float a = texture2D( map, vT.xy ).a * vC.a; if( a < 0.004 ) discard; vec3 c = vC.rgb;
          if( vT.z < 0.5 ){ vec3 n = normalize( vec3( vL, 0.8 ) ), l = ( viewMatrix * vec4( uSun, 0.0 ) ).xyz; float d = 0.55 + 0.45 * dot( n, l ); float back = pow( max( dot( normalize( vFogV ), uSun ), 0.0 ), 6.0 ); c *= uAmb + uSunC * ( d * 0.34 + back * 0.5 ); c = mix( c, fogTint( vFogV ), fogAmount( vFogV ) ); gl_FragColor = vec4( c * a, a ); }
          else gl_FragColor = vec4( c * a, 0.0 ); }` });
    this.mesh = new THREE.Mesh(g, this.mat); this.mesh.frustumCulled = false; this.mesh.renderOrder = 20; scene.add(this.mesh); if (light) { this.u.uSun.value.copy(light.dir); this.u.uSunC.value.set(light.color).multiplyScalar(light.intensity * 0.5); this.u.uAmb.value.set(light.ambient).multiplyScalar(light.ambientGain ?? 0.8); }
  }
  add(o) { let i = this.free, t = 0; while (this.p[i].life > 0 && t++ < 40) i = (i + 1) % MAX; this.free = (i + 1) % MAX; const p = this.p[i]; p.x = o.x; p.y = o.y; p.z = o.z; p.vx = o.vx || 0; p.vy = o.vy || 0; p.vz = o.vz || 0; p.s0 = o.s0 ?? 0.2; p.s1 = o.s1 ?? p.s0; p.life = p.max = o.life || 1; p.g = o.g || 0; p.drag = o.drag || 0; p.rot = o.rot ?? R() * TAU; p.vr = o.vr || 0; p.k = o.k || 0; p.a = o.a ?? 1; p.c = o.c || WHITE; p.gl = o.glow ? 1 : 0; p.st = o.stretch || 1; p.floor = o.floor; p.align = o.align; p.fin = o.fin ?? 0.08; return p; }
  update(dt, world) {
    const P = this.aP.array, C = this.aC.array, S = this.aS.array; let n = 0;
    for (const p of this.p) {
      if (p.life <= 0) continue; p.life -= dt; if (p.life <= 0) continue; const d = Math.exp(-p.drag * dt); p.vx *= d; p.vy = p.vy * d - p.g * dt; p.vz *= d; p.x += p.vx * dt; p.y += p.vy * dt; p.z += p.vz * dt; p.rot += p.vr * dt;
      if (p.floor && world) { const h = world.floor(p.x, p.z) + p.s0 * 0.35; if (p.y < h) { p.y = h; p.vy *= -0.32; p.vx *= 0.55; p.vz *= 0.55; p.vr *= 0.4; } }
      const t = 1 - p.life / p.max, a = p.a * clamp01(t / p.fin) * (1 - t * t), j = n * 4; P[j] = p.x; P[j + 1] = p.y; P[j + 2] = p.z; P[j + 3] = lerp(p.s0, p.s1, 1 - (1 - t) * (1 - t)); C[j] = p.c.r; C[j + 1] = p.c.g; C[j + 2] = p.c.b; C[j + 3] = a; S[j] = p.align ? Math.atan2(p.vy, p.vx) : p.rot; S[j + 1] = p.st; S[j + 2] = p.k; S[j + 3] = p.gl; n++;
    }
    this.geo.instanceCount = n; for (const a of [this.aP, this.aC, this.aS]) { a.clearUpdateRanges(); a.addUpdateRange(0, n * 4); a.needsUpdate = n > 0; } this.mesh.visible = n > 0;
  }
  clear() { for (const p of this.p) p.life = 0; }
}
const WHITE = new THREE.Color(1, 1, 1);

// Ribbon that a wheel leaves on the ground
export class Trail {
  constructor(scene, { color = '#2a1c12', width = 0.07, n = 260, alpha = 0.5 } = {}) {
    this.n = n; this.i = 0; this.len = 0; this.w = width; const g = this.geo = new THREE.BufferGeometry(), idx = []; this.pos = new THREE.BufferAttribute(new Float32Array(n * 6), 3); this.al = new THREE.BufferAttribute(new Float32Array(n * 2), 1); this.pos.setUsage(THREE.DynamicDrawUsage); this.al.setUsage(THREE.DynamicDrawUsage); g.setAttribute('position', this.pos); g.setAttribute('al', this.al); for (let i = 0; i < n; i++) { const a = i * 2, b = ((i + 1) % n) * 2; idx.push(a, a + 1, b, b, a + 1, b + 1); } g.setIndex(idx);
    this.mat = new THREE.ShaderMaterial({ uniforms: { color: { value: new THREE.Color(color) }, alpha: { value: alpha }, fogColor: { value: new THREE.Color() }, fogNear: { value: 1 }, fogFar: { value: 1 } }, transparent: true, depthWrite: false, fog: true, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4, vertexShader: 'attribute float al; varying float vA; varying vec3 vFogV; void main(){ vA = al; vec4 mvPosition = viewMatrix * vec4( position, 1.0 ); vFogV = transpose( mat3( viewMatrix ) ) * mvPosition.xyz; gl_Position = projectionMatrix * mvPosition; }', fragmentShader: 'varying float vA; uniform vec3 color; uniform float alpha;\n#include <fog_pars_fragment>\nvoid main(){ if( vA < 0.01 ) discard; gl_FragColor = vec4( mix( color, fogTint( vFogV ), fogAmount( vFogV ) ), vA * alpha ); }' });
    this.mesh = new THREE.Mesh(g, this.mat); this.mesh.frustumCulled = false; this.mesh.renderOrder = 2; scene.add(this.mesh); this.last = null;
  }
  // on: strength 0..1 (0 lifts the pen)
  put(x, y, z, on, w = this.w) { const l = this.last; if (l && Math.abs(x - l) < 0.14 && this.on === on > 0) return; this.last = x; this.on = on > 0; const i = this.i, p = this.pos.array, a = this.al.array; p.set([x, y + 0.012, z - w / 2, x, y + 0.012, z + w / 2], i * 6); a[i * 2] = a[i * 2 + 1] = on; const nx = (i + 1) % this.n; a[nx * 2] = a[nx * 2 + 1] = 0; const nn = (i + 2) % this.n; a[nn * 2] = a[nn * 2 + 1] = 0; p.set([x, y, z, x, y, z], nx * 6); this.i = nx; this.pos.needsUpdate = this.al.needsUpdate = true; }
  clear() { this.al.array.fill(0); this.al.needsUpdate = true; this.last = null; }
}

// Snow, rain, dust motes, falling leaves: points in a box that travels with the camera, animated on the GPU
export class Weather {
  constructor(scene, { kind = 'motes', count = 500, color = '#ffffff', size = 0.03, wind = [0.6, 0, 0], fall = 0.4, box = [34, 16, 16], opacity = 0.8, turbulence = 0.6, stretch = 0 } = {}) {
    const g = new THREE.InstancedBufferGeometry(), r = rng(77), a = new Float32Array(count * 4); g.setAttribute('position', new THREE.Float32BufferAttribute([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); for (let i = 0; i < count * 4; i++) a[i] = r(); g.setAttribute('iR', new THREE.InstancedBufferAttribute(a, 4)); g.instanceCount = count;
    this.u = { uTime: U.uTime, box: { value: new THREE.Vector3(...box) }, cen: { value: new THREE.Vector3() }, vel: { value: new THREE.Vector3(wind[0], -fall, wind[2]) }, col: { value: new THREE.Color(color) }, P: { value: new THREE.Vector4(size, opacity, turbulence, stretch) }, cv: { value: new THREE.Vector3() } };
    this.mat = new THREE.ShaderMaterial({ uniforms: this.u, transparent: true, depthWrite: false, fog: false, blending: kind === 'motes' ? THREE.AdditiveBlending : THREE.NormalBlending, defines: { LEAF: kind === 'leaves' ? 1 : 0, RAIN: kind === 'rain' ? 1 : 0 },
      vertexShader: `attribute vec4 iR; uniform float uTime; uniform vec3 box, cen, vel, cv; uniform vec4 P; varying vec2 vU; varying float vA, vS;
        void main(){ vec3 q = iR.xyz * box + vel * uTime * ( 0.6 + 0.8 * iR.w ); q += P.z * vec3( sin( uTime * ( 0.7 + iR.x ) + iR.y * 40.0 ), 0.4 * sin( uTime * ( 1.1 + iR.y ) + iR.z * 50.0 ), cos( uTime * ( 0.6 + iR.z ) + iR.x * 60.0 ) ); q = mod( q - cen + box * 0.5, box ) - box * 0.5 + cen;
          vec3 e = abs( q - cen ) / ( box * 0.5 ); vA = ( 1.0 - smoothstep( 0.8, 1.0, max( e.x, max( e.y, e.z ) ) ) ); vec4 mv = viewMatrix * vec4( q, 1.0 ); float s = P.x * ( 0.5 + iR.w ); vec2 c = position.xy; vU = c * 2.0;
          vA *= smoothstep( 0.7, 2.5, - mv.z ); vS = iR.w;
          #if LEAF
            float t = uTime * ( 1.5 + 2.0 * iR.x ) + iR.y * 30.0; c = vec2( c.x * cos( t ), c.y * ( 0.35 + 0.65 * abs( sin( t * 0.7 ) ) ) ); float a = iR.z * 6.28 + t * 0.5; c = mat2( cos( a ), sin( a ), - sin( a ), cos( a ) ) * c;
          #endif
          vec3 vv = ( viewMatrix * vec4( vel - cv, 0.0 ) ).xyz; vec2 dir = normalize( vv.xy + 1e-4 ); float st = P.w * length( vv.xy ); mv.xy += ( vec2( dir.x * c.x - dir.y * c.y, dir.y * c.x + dir.x * c.y ) ) * s + dir * c.x * st; gl_Position = projectionMatrix * mv; }`,
      fragmentShader: `uniform vec3 col; uniform vec4 P; varying vec2 vU; varying float vA, vS; void main(){
          #if LEAF
            float d = abs( vU.y ) - ( 1.0 - vU.x * vU.x ) * 0.45; if( d > 0.0 ) discard; gl_FragColor = vec4( col * ( 0.6 + 0.8 * vS ), vA * P.y );
          #else
            float d = length( vU ); gl_FragColor = vec4( col, smoothstep( 1.0, 0.25, d ) * vA * P.y );
          #endif
        }` });
    this.mesh = new THREE.Mesh(g, this.mat); this.mesh.frustumCulled = false; this.mesh.renderOrder = 25; scene.add(this.mesh); this.prev = null;
  }
  update(dt, cam) { const c = this.u.cen.value, e = cam.matrixWorld.elements; c.copy(cam.position).addScaledVector(_f.set(-e[8], -e[9], -e[10]), 8); if (this.prev && dt > 0) this.u.cv.value.copy(cam.position).sub(this.prev).divideScalar(dt).clampLength(0, 40); this.prev = (this.prev || new THREE.Vector3()).copy(cam.position); }
}
const _f = new THREE.Vector3();

// Collectible gears: spinning cog wheels with a soft halo
export function gearGeometry() {
  const s = new THREE.Shape(), T = 12; for (let i = 0; i < T; i++) { const a = i / T * TAU, w = TAU / T; const p = (r, q) => [Math.cos(a + w * q) * r, Math.sin(a + w * q) * r]; for (const [r, q] of [[0.205, 0.0], [0.205, 0.22], [0.265, 0.34], [0.265, 0.60], [0.205, 0.72]]) { const [x, y] = p(r, q); i === 0 && q === 0 ? s.moveTo(x, y) : s.lineTo(x, y); } } s.closePath();
  for (let i = 0; i < 5; i++) { const a = i / 5 * TAU, h = new THREE.Path(); h.absellipse(Math.cos(a) * 0.125, Math.sin(a) * 0.125, 0.042, 0.042, 0, TAU, true); s.holes.push(h); } const c = new THREE.Path(); c.absellipse(0, 0, 0.045, 0.045, 0, TAU, true); s.holes.push(c);
  const g = new THREE.ExtrudeGeometry(s, { depth: 0.035, bevelEnabled: true, bevelThickness: 0.012, bevelSize: 0.012, bevelSegments: 2, curveSegments: 10 }); g.translate(0, 0, -0.0175); g.computeVertexNormals(); return g;
}
export class Pickups {
  constructor(world, track) {
    this.track = track; const n = track.gears.length; this.mat = new THREE.MeshStandardMaterial({ color: '#ffb52e', metalness: 0.85, roughness: 0.28, emissive: '#ff8a00', emissiveIntensity: 0.55 }); this.mesh = new THREE.InstancedMesh(gearGeometry(), this.mat, Math.max(1, Math.min(n, 160))); this.mesh.frustumCulled = false; this.mesh.castShadow = true; world.scene.add(this.mesh); this.pop = new Map(); this.t = 0; this.halo = null; this.world = world;
  }
  update(dt, taken, camX) {
    this.t += dt; const G = this.track.gears; let k = 0; const m = _mm, max = this.mesh.instanceMatrix.count; for (let i = 0; i < G.length && k < max; i++) { const g = G[i]; if (g.x < camX - 12 || g.x > camX + 60 || taken.has(g.id)) continue; const a = this.t * 2.2 + i * 0.5; m.makeRotationY(a); m.setPosition(g.x, g.y + 0.06 * Math.sin(this.t * 2.6 + i * 0.7), 0); this.mesh.setMatrixAt(k++, m); } this.mesh.count = k; this.mesh.instanceMatrix.needsUpdate = true; this.mesh.visible = k > 0;
  }
}
const _mm = new THREE.Matrix4();

// ---- looks of the surfaces -------------------------------------------------------------------------------------------------
const C = (h) => new THREE.Color(h);
export const DUST = {
  dirt: { puff: [C('#9a7a5a'), C('#7c5f45')], clod: [C('#4a3323'), C('#6a4a31')], amount: 1, track: '#24170e' }, grass: { puff: [C('#8b8560'), C('#77744f')], clod: [C('#4d6b28'), C('#3f3020')], amount: 0.6, track: '#2b2a14' }, stone: { puff: [C('#a8a39a'), C('#8f8a81')], clod: [C('#77726a'), C('#8e897f')], amount: 0.7, track: '#4a4640' },
  sand: { puff: [C('#e8c79a'), C('#d6b184')], clod: [C('#c79f70'), C('#e0bd8c')], amount: 1.5, track: '#8a6a48' }, snow: { puff: [C('#f4f9ff'), C('#dfeaf6')], clod: [C('#ffffff'), C('#e6f0fa')], amount: 1.8, track: '#a9bdd2' }, ice: { puff: [C('#eaf6ff'), C('#cfe6f5')], clod: [C('#d6eefa'), C('#ffffff')], amount: 0.6, track: '#cfe6f2' },
  spark: { puff: [C('#777777')], clod: [C('#ffb040')], amount: 0, track: '#333333' }, tile: { puff: [C('#c98a6a'), C('#b0705a')], clod: [C('#a4502e'), C('#c0673e')], amount: 0.5, track: '#6b3420' }, none: { puff: [C('#b9ad9a')], clod: [C('#b08a5c')], amount: 0.15, track: '#3a3028' },
};
import { SURF } from '../game/track.js';
const styleOf = (id) => DUST[SURF.find((s) => s.id === id)?.dust] || DUST.none;

export class FX {
  constructor(world, light) { this.world = world; this.p = new Particles(world.scene, light); this.over = world.biome.dust || {}; const t = (this.over.track || styleOf(world.biome.surface || 'dirt').track); this.tr = new Trail(world.scene, { color: t, alpha: world.biome.trackAlpha ?? 0.42 }); this.tf = new Trail(world.scene, { color: t, alpha: (world.biome.trackAlpha ?? 0.42) * 0.8, width: 0.06 }); this.acc = 0; this.weather = (world.biome.weather ? [].concat(world.biome.weather) : []).map((w) => new Weather(world.scene, { ...w, count: Math.round((w.count || 400) * (0.4 + 0.6 * world.q.grass)) })); }
  look(id) { const s = styleOf(id); return this.over[id] ? { ...s, ...this.over[id] } : s; }
  // Continuous spray from the wheels
  ride(sim, hero, dt) {
    const v = sim.speed, dir = { x: -Math.cos(sim.angle), y: -Math.sin(sim.angle) }, z = hero.look.z, W = [[sim.rw, 0], [sim.fw, 1]];
    for (const [w, i] of W) {
      const on = sim.contact[i], surf = SURF[this.world.track.surfaceAt(w.x)].id, L = this.look(sim.surface && on ? sim.surface : surf), y = w.y - WHEEL; (i ? this.tf : this.tr).put(w.x, on ? this.world.track.topBelow(w.x, w.y) : y, z, on && L.amount > 0.2 ? clamp01(0.5 + (sim.skid || 0)) : 0);
      if (!on || L.amount <= 0) continue; const sk = sim.skid || 0, rate = (v > 5 ? (v - 5) * 1.5 : 0) * L.amount * (i ? 0.35 : 1) + sk * 55 * L.amount; this.acc += rate * dt;
      while (this.acc > 1) { this.acc -= 1; const c = R.pick(L.puff), q = R(); this.p.add({ x: w.x - 0.18 + R.range(-0.1, 0.1), y: y + 0.06, z: z + R.range(-0.12, 0.12), vx: v * 0.28 * -dir.x * 0.5 + R.range(-0.5, 0.5), vy: R.range(0.3, 1.1) + sk, vz: R.range(-0.5, 0.6), s0: 0.16, s1: R.range(0.7, 1.5) * (1 + sk * 0.6), life: R.range(0.5, 1.2), a: 0.30 * (0.6 + 0.4 * sk), drag: 2.2, k: R.int(0, 3), c, vr: R.range(-1, 1) }); if (q < 0.42) this.clod(w.x - 0.25, y + 0.05, z, dir.x * v * R.range(0.05, 0.3) + v * 0.45, R.range(1.2, 3.6) + v * 0.06, L); }
    }
  }
  clod(x, y, z, vx, vy, L, s = 1) { this.p.add({ x, y, z: z + R.range(-0.08, 0.08), vx, vy, vz: R.range(-0.9, 1.1), s0: R.range(0.02, 0.055) * s, life: R.range(0.5, 1.1), g: 10, drag: 0.15, k: 4, c: R.pick(L.clod), vr: R.range(-9, 9), floor: true, a: 1, fin: 0.01 }); }
  burst(x, y, z, surf, power, vx = 0) { const L = this.look(surf), n = Math.round(clamp(power, 0.3, 3) * 13 * Math.max(0.3, L.amount)); for (let i = 0; i < n; i++) { const a = R.range(0, Math.PI), s = R.range(0.6, 2.4) * power; this.p.add({ x: x + R.range(-0.3, 0.3), y: y + 0.08, z: z + R.range(-0.25, 0.25), vx: Math.cos(a) * s * 1.3 + vx * 0.35, vy: Math.sin(a) * s * 0.55 + 0.25, vz: R.range(-1, 1) * power * 0.7, s0: 0.25, s1: R.range(0.9, 1.9) * (0.7 + 0.3 * power), life: R.range(0.6, 1.4), a: 0.42, drag: 2.6, k: R.int(0, 3), c: R.pick(L.puff), vr: R.range(-1, 1) }); } for (let i = 0; i < n * 1.3; i++) this.clod(x + R.range(-0.3, 0.3), y + 0.05, z, vx * 0.35 + R.range(-2.6, 2.6) * power, R.range(1, 4) * power, L, 1.15); }
  sparks(x, y, z, n = 14, vx = 0) { for (let i = 0; i < n; i++) this.p.add({ x, y, z, vx: vx * 0.4 + R.range(-3, 3), vy: R.range(0.5, 4.5), vz: R.range(-2, 2), s0: 0.05, s1: 0.02, stretch: 4, align: true, k: 6, c: SPARK, glow: true, life: R.range(0.2, 0.6), g: 9, fin: 0.01 }); }
  pickup(x, y, z = 0) { for (let i = 0; i < 9; i++) { const a = i / 9 * TAU; this.p.add({ x, y, z, vx: Math.cos(a) * 2.4, vy: Math.sin(a) * 2.4, vz: R.range(-0.5, 1), s0: 0.16, s1: 0.02, k: 7, c: GOLD, glow: true, life: 0.42, drag: 3.5, fin: 0.01 }); } this.p.add({ x, y, z: z + 0.1, s0: 0.3, s1: 1.5, k: 7, c: GOLD, glow: true, a: 0.6, life: 0.28, fin: 0.01 }); }
  confetti(x, y, z, n = 60, dir = 0) { for (let i = 0; i < n; i++) { const a = Math.PI / 2 + dir + R.range(-0.5, 0.5), s = R.range(4, 11); this.p.add({ x, y, z, vx: Math.cos(a) * s, vy: Math.sin(a) * s, vz: R.range(-2.5, 2.5), s0: R.range(0.06, 0.11), life: R.range(1.6, 3.2), g: 5.2, drag: 1.4, k: 5, stretch: 0.8, c: R.pick(CONF), vr: R.range(-12, 12), fin: 0.01 }); } }
  bits(x, y, z, color, n = 18, power = 1) { const cs = [].concat(color).map((c) => new THREE.Color(c)); for (let i = 0; i < n; i++) this.p.add({ x: x + R.range(-0.2, 0.2), y: y + R.range(-0.1, 0.4), z: z + R.range(-0.2, 0.2), vx: R.range(-1, 5) * power, vy: R.range(1, 5) * power, vz: R.range(-2.5, 3), s0: R.range(0.05, 0.15), life: R.range(0.8, 1.6), g: 10, k: 4, c: R.pick(cs), vr: R.range(-12, 12), floor: true, fin: 0.01 }); }
  update(dt, cam) { this.p.update(dt, this.world); for (const w of this.weather) w.update(dt, cam); }
  reset() { this.p.clear(); this.tr.clear(); this.tf.clear(); }
}
const WHEEL = 0.36, SPARK = new THREE.Color(8, 3.6, 1.0), GOLD = new THREE.Color(3.2, 1.7, 0.35), CONF = ['#ff4b1f', '#ffd23f', '#1fa37a', '#2f6fde', '#f4f4f0', '#e0357a'].map(C);
