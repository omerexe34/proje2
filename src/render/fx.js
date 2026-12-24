// Particles, tyre tracks, pickups and weather.
import * as THREE from 'three';
import { U, FOG_V, TONE, disp } from './globals.js';
import { SOIL } from './mud.js';
import { clamp, clamp01, damp, lerp, rng, smoothstep, TAU } from '../core/math.js';

const MAX = 1400, R = rng(4242);

// 4×4 sprite sheet drawn once: soft puff ×4, splinter, leaf, streak, star, clod ×4 (its grey is light and dark side), water: drop, torn sheet, flock of
// drops, lump (white = glints)
let DRAWN = null;      // (always the same picture: drawn once, not for every trail anew)
export function sheet() {
  if (DRAWN) { const t = new THREE.CanvasTexture(DRAWN); t.colorSpace = THREE.NoColorSpace; return t; }
  const c = document.createElement('canvas'); c.width = c.height = 1024; const g = c.getContext('2d'), r = rng(9); g.scale(2, 2);      // (drawn in units of 128 for a picture)
  for (let k = 0; k < 4; k++) { const ox = k * 128 + 64, oy = 64; for (let i = 0; i < 46; i++) { const a = r() * TAU, d = Math.sqrt(r()) * 34, x = ox + Math.cos(a) * d, y = oy + Math.sin(a) * d, q = 10 + r() * 20, gr = g.createRadialGradient(x, y, 0, x, y, q); const al = 0.10 + 0.12 * r(); gr.addColorStop(0, `rgba(255,255,255,${al})`); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(k * 128, 0, 128, 128); } }
  g.save(); g.translate(64, 192); g.fillStyle = '#fff'; g.beginPath(); for (let i = 0; i < 9; i++) { const a = i / 9 * TAU, d = 34 + 20 * r(); g[i ? 'lineTo' : 'moveTo'](Math.cos(a) * d, Math.sin(a) * d); } g.fill(); g.restore();
  g.save(); g.translate(192, 192); g.fillStyle = '#fff'; g.beginPath(); g.moveTo(-50, 0); g.quadraticCurveTo(-8, -34, 50, 0); g.quadraticCurveTo(-8, 34, -50, 0); g.fill(); g.restore();
  { const gr = g.createLinearGradient(256, 0, 384, 0); gr.addColorStop(0, 'rgba(255,255,255,0)'); gr.addColorStop(0.75, 'rgba(255,255,255,1)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.beginPath(); g.ellipse(320, 192, 62, 9, 0, 0, TAU); g.fill(); }
  { const gr = g.createRadialGradient(448, 192, 0, 448, 192, 60); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.18, 'rgba(255,255,255,.8)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(384, 128, 128, 128); }
  for (let k = 0; k < 4; k++) {                                         // clods: lumps with facets, broken edges and a few crumbs
    const n = 7 + k % 3, P = [], a0 = r() * TAU, e = 0.62 + 0.3 * r(); for (let i = 0; i < n; i++) { const a = a0 + (i + 0.55 * r()) / n * TAU, d = 34 + 20 * r(); P.push([Math.cos(a) * d, Math.sin(a) * d * e]); } const m = [8 * r() - 4, 8 * r() - 4]; g.save(); g.translate(k * 128 + 64, 320); g.lineJoin = 'round';
    P.forEach((p, i) => { const q = P[(i + 1) % n], l = Math.round(150 + 85 * r()); g.fillStyle = g.strokeStyle = `rgb(${l},${l},${l})`; g.lineWidth = 2; g.beginPath(); g.moveTo(...m); g.lineTo(...p); g.lineTo(...q); g.closePath(); g.fill(); g.stroke(); });
    for (let i = 0; i < 3; i++) { const a = r() * TAU, d = 50 + 8 * r(), s = 3 + 3 * r(); g.fillStyle = '#b4b4b4'; g.fillRect(Math.cos(a) * d - s / 2, Math.sin(a) * d * e - s / 2, s, s); } g.restore();
  }
  // water. Grey is the body of a drop, its rim a little darker, white the light it catches: a small one above and a wider one below, where the light leaves
  const drop = (x, y, R, al = 1, q = 1) => { g.save(); g.translate(x, y); g.scale(1, q); g.globalAlpha = al; const gr = g.createRadialGradient(0, 0, R * 0.2, 0, 0, R); gr.addColorStop(0, 'rgba(120,120,120,.75)'); gr.addColorStop(0.7, 'rgba(90,90,90,.85)'); gr.addColorStop(0.9, 'rgba(50,50,50,.9)'); gr.addColorStop(1, 'rgba(50,50,50,0)'); g.fillStyle = gr; g.beginPath(); g.arc(0, 0, R, 0, TAU); g.fill(); g.fillStyle = '#fff'; g.beginPath(); g.ellipse(-R * 0.28, -R * 0.36, R * 0.24, R * 0.18, -0.6, 0, TAU); g.fill(); g.strokeStyle = 'rgba(235,235,235,.8)'; g.lineWidth = R * 0.16; g.beginPath(); g.arc(0, 0, R * 0.66, 0.35, 1.9); g.stroke(); g.restore(); };
  { const gr = g.createRadialGradient(64, 448, 0, 64, 448, 60); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.35, 'rgba(225,225,225,.95)'); gr.addColorStop(0.7, 'rgba(120,120,120,.55)'); gr.addColorStop(1, 'rgba(90,90,90,0)'); g.fillStyle = gr; g.fillRect(0, 384, 128, 128); }
  // a gust of spray, thrown to the right: a thin torn film with neither a tip nor an edge, in it and before it hundreds of drops, each drawn out a little by its way. They come from the whole width of the tyre
  // (the lines would meet far behind the picture) in thick and thin strands
  { const N = 252, im = g.createImageData(N, N), L = Array.from({ length: 4096 }, () => r()), n = (x, y) => { const i = Math.floor(x), j = Math.floor(y), f = x - i, h = y - j, u = f * f * (3 - 2 * f), v = h * h * (3 - 2 * h), at = (a, b) => L[((b & 63) << 6) | (a & 63)]; return lerp(lerp(at(i, j), at(i + 1, j), u), lerp(at(i, j + 1), at(i + 1, j + 1), u), v); };
    // d: 0 where it starts … 1, a: across (−1 … 1), strand: where much water flies
    const back = 0.75, place = (X, Y) => { const a = Math.atan2(Y * 0.62, X + back) / 0.62; return [(Math.hypot(X + back, Y * 0.62) - back) / 1.0, a]; }, strand = (d, a) => 0.62 * n(a * 5.5 + 20, d * 1.7 + 4) + 0.38 * n(a * 13 + 3, d * 3.1 + 9), body = (d, a) => smoothstep(0.02, 0.42, d + 0.22 * (n(a * 6 + 31, 7) - 0.5)) * smoothstep(1.02, 0.45, d + 0.34 * (n(a * 7 + 11, 2) - 0.5)) * smoothstep(1, 0.42, Math.abs(a) + 0.42 * (n(d * 4 + 2, a * 3 + 40) - 0.5));
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const [d, a] = place((x + 2) / 256, (y + 0.5 - N / 2) / (N / 2)), s = strand(d, a), f = 0.55 * n(a * 15 + 5, d * 5 + 3) + 0.45 * n(a * 36 + 9, d * 12 + 2), web = (1 - Math.abs(2 * n(a * 24 + 50, d * 7 + 1.2 * n(d * 5, a * 8 + 30)) - 1)) ** 6, o = (y * N + x) * 4, k = body(d, a) * (0.62 * smoothstep(0.30 + 0.30 * d, 0.80, 0.6 * s + 0.4 * f) + 0.42 * web * smoothstep(0.25, 0.6, s) * (1 - 0.6 * d));
      im.data[o] = im.data[o + 1] = im.data[o + 2] = Math.min(255, 110 + 70 * f + 95 * web); im.data[o + 3] = 255 * clamp01(k); }
    g.putImageData(im, 258, 770);
    for (let i = 0, t = 0; i < 820 && t < 12000; t++) { const X = r.range(0.02, 0.98), Y = r.range(-0.95, 0.95), [d, a] = place(X, Y), far = clamp01(d), w = strand(d, a) * (1 - 0.5 * far) * smoothstep(1, 0.62, Math.abs(Y)) * smoothstep(1, 0.8, X) * smoothstep(0, 0.34, d + 0.25 * (n(a * 6 + 31, 7) - 0.5)); if (r() > 1.9 * w * w) continue; i++;
      const big = r() ** 7, l = r.range(1.3, 5) * (1.1 - 0.5 * far) * (1 - 0.35 * big), q = 0.34 + 0.34 * r() + 1.25 * big, A = Math.atan2(Y * 0.62, X + back), gr = Math.round(150 + 105 * r() ** 0.6), al = (0.35 + 0.65 * r()) * (1 - 0.3 * far); g.save(); g.translate(128 + 128 * X, 448 + 63 * Y); g.rotate(A); g.scale(l / 2 + q, q * 0.9);
      const G = g.createRadialGradient(0, 0, 0, 0, 0, 1); G.addColorStop(0, `rgba(${gr},${gr},${gr},${al})`); G.addColorStop(0.5, `rgba(${gr},${gr},${gr},${al * 0.8})`); G.addColorStop(1, `rgba(${gr},${gr},${gr},0)`); g.fillStyle = G; g.beginPath(); g.arc(0, 0, 1, 0, TAU); g.fill(); g.restore(); } }
  for (let i = 0; i < 14; i++) { const X = r.range(0.45, 0.92), Y = r.range(-0.7, 0.7); drop(128 + 128 * X, 448 + 63 * Y, 0.9 + 1.5 * r() ** 2, 0.9); }
  // a handful of drops: many small ones, a few larger
  for (let i = 0; i < 120; i++) { const a = r() * TAU, d = 58 * r() ** 0.62, q = 0.5 + 2.9 * r() ** 5; drop(320 + Math.cos(a) * d, 448 + Math.sin(a) * d, q, 0.95); }
  drop(436, 440, 33, 1, 0.86); drop(474, 470, 14, 1, 0.9); drop(462, 414, 9); drop(410, 484, 7); drop(489, 440, 5);
  DRAWN = c; const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.NoColorSpace; return t;
}

// kind: sprite index. glow: 0 = lit like a volume, true = adds light (sparks); for water how dense it is (clear 0.5, muddy 1). align: points where it flies on
// the screen, shutter: drawn out by its way in that time (s)
export class Particles {
  constructor(scene, light) {
    this.n = 0; this.p = Array.from({ length: MAX }, () => ({ ...BIT })); this.free = 0; this.left = new Float32Array(MAX); this.top = 0;      // left: how long each one still lives (in a list of plain numbers: most places are empty, and all are looked at in every picture); top: behind the last one
    const g = this.geo = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]);
    const A = (n, k) => { const a = new THREE.InstancedBufferAttribute(new Float32Array(MAX * k), k); a.setUsage(THREE.DynamicDrawUsage); g.setAttribute(n, a); return a; }; this.aP = A('iP', 4); this.aC = A('iC', 4); this.aS = A('iS', 4);
    this.u = { map: { value: sheet() }, uSun: { value: new THREE.Vector3(0, 1, 0) }, uSunC: { value: new THREE.Color(1, 1, 1) }, uAmb: { value: new THREE.Color(0.6, 0.65, 0.7) }, uRider: { value: new THREE.Vector4(0, 0, 0, 1) }, uRiderK: { value: new THREE.Vector2(0, 0) }, ...U };
    this.mat = new THREE.ShaderMaterial({ uniforms: this.u, transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, fog: false, defines: {},
      // Water (kinds 12 to 15) stands beside and behind the wheel, never as a veil over rider and bike: whatever is nearer than he is fades out in a wedge that starts where the rear wheel touches the ground and
      // opens upwards (uRider: that place as the camera sees it, the way from there up to his hips; uRiderK: how far away he is, on / off; vL: across and along that way). It ends softly at the ground
      // (iS.w: ground below its middle), and its light is worked out for the corners: the darkest and the brightest of the body (vC, vN) and the glints (vFog; a: how muddy)
      vertexShader: `attribute vec4 iP, iC, iS; varying vec4 vC, vFog; varying vec3 vT, vN; varying vec2 vL; varying float vG; uniform vec3 uSun, uSunC, uAmb; uniform vec4 uRider; uniform vec2 uRiderK; ${FOG_V} ${TONE}
        void main(){ vec4 mvPosition = viewMatrix * vec4( iP.xyz, 1.0 ); float c = cos( iS.x ), s = sin( iS.x ); vec2 q = position.xy; vL = vec2( q.x * c - q.y * s, q.x * s + q.y * c ) * 2.0; q.x *= iS.y; q = vec2( q.x * c - q.y * s, q.x * s + q.y * c ) * iP.w; mvPosition.xy += q;
          vec2 u = position.xy + 0.5; float k = floor( iS.z ), w = ( iS.z - k ) * 2.0; vT = vec3( ( mod( k, 4.0 ) + u.x ) * 0.25, 1.0 - ( floor( k / 4.0 ) + 1.0 - u.y ) * 0.25, w ); vC = iC; vC.a *= k > 11.5 ? smoothstep( 1.4, 4.2, - mvPosition.z ) : mix( smoothstep( 2.5, 7.0, - mvPosition.z ), 1.0, w ); gl_Position = projectionMatrix * mvPosition;
          // a flat picture of dust that stands on the ground would be cut off there in a straight line: for the comparison of depths it stands a little nearer (lumps only by their own size)
          { float zn = mvPosition.z + min( k > 11.5 ? 0.03 : k > 7.5 ? iP.w : 0.5, - 0.3 * mvPosition.z ); gl_Position.z = ( projectionMatrix[ 2 ].z * zn + projectionMatrix[ 3 ].z ) / - zn * gl_Position.w; }
          vec3 v = transpose( mat3( viewMatrix ) ) * mvPosition.xyz; vFog = fogOf( v ); vN = ( viewMatrix * vec4( uSun, 0.0 ) ).xyz; vG = max( dot( normalize( v ), uSun ), 0.0 ); vG *= vG;
          if( k > 11.5 ) {
            float o = smoothstep( 0.6, 1.0, w ), f = 1.0 - vFog.a; vec3 b = vC.rgb; vC.rgb = toDisplay( b * ( uAmb * 0.42 + uSunC * 0.05 ) ) * f + vFog.rgb; vN = toDisplay( b * ( uAmb * 1.12 + uSunC * ( 0.21 + 0.1 * o ) ) ) * f + vFog.rgb;
            vFog = vec4( toDisplay( mix( 0.35 + 0.65 * b, vec3( 0.46, 0.44, 0.42 ), o ) * ( uAmb * 0.8 + uSunC * ( 0.34 + ( 2.6 - 1.8 * o ) * vG ) ) ) * f, o ); vG = ( iS.w + v.y + cameraPosition.y - iP.y ) / ( 0.03 + 0.26 * iP.w );
            vec2 e = mvPosition.xy / - mvPosition.z - uRider.xy; vL = 9.0 * vec2( dot( e, vec2( uRider.w, - uRider.z ) ), 0.02 + 0.5 * dot( e, uRider.zw ) ); vL.y = mix( -40.0, vL.y, uRiderK.y * smoothstep( 0.60, 0.32, - mvPosition.z - uRiderK.x ) );
          } else vC.rgb *= 1.0 + 0.5 * vG * vG * vG;
          if( vC.a < 0.004 ) gl_Position = vec4( 2.0, 2.0, 2.0, 1.0 ); }`,
      fragmentShader: `varying vec4 vC, vFog; varying vec3 vT, vN; varying vec2 vL; varying float vG; uniform sampler2D map; uniform vec3 uSunC, uAmb;
        void main(){ mediump vec4 t = texture2D( map, vT.xy ); mediump float a = t.a * vC.a;
          if( vT.y < 0.25 ){ mediump vec2 e = clamp( vec2( abs( vL.x ) - vL.y, vG ), 0.0, 1.0 ); e *= e * ( 3.0 - 2.0 * e ); a *= e.x * e.y; if( a < 0.004 ) discard;      // water: the body half clear, the glints on top; against the sun they flash. o: muddy, a dark body with softer lights
            mediump float o = vFog.a, g = smoothstep( 0.45 + 0.25 * o, 1.0, t.r ) * ( 1.0 - 0.62 * o ); a = mix( a, sqrt( a ), 0.7 * o ) * vT.z; gl_FragColor = vec4( mix( vC.rgb, vN, t.r ) * a * ( 1.0 - 0.6 * g ) + vFog.rgb * g * min( a * 1.5, 1.0 ), a * ( 1.0 - 0.35 * g ) ); return; }
          if( a < 0.004 ) discard; vec3 c = vC.rgb;
          if( vT.y < 0.5 ) c *= t.r * 1.25;
          if( vT.z < 0.5 ){ float d = 0.55 + 0.45 * dot( normalize( vec3( vL, 0.8 ) ), vN ); c = toDisplay( c * ( uAmb + uSunC * d * 0.34 ) ); gl_FragColor = vec4( ( c * ( 1.0 - vFog.a ) + vFog.rgb ) * a, a ); }
          else gl_FragColor = vec4( c * a, 0.0 ); }` });
    this.mesh = new THREE.Mesh(g, this.mat); this.mesh.frustumCulled = false; this.mesh.renderOrder = 20; scene.add(this.mesh); if (light) { this.u.uSun.value.copy(light.dir); this.u.uSunC.value.set(light.color).multiplyScalar(light.intensity * 0.5); this.u.uAmb.value.set(light.ambient).multiplyScalar(light.ambientGain ?? 0.8);
      // Under a deep blue night sky the lamps of the street light the dust, not the sky
      const c = this.u.uAmb.value, hi = Math.max(c.r, c.g, c.b), k = clamp01(((hi - Math.min(c.r, c.g, c.b)) / (hi || 1) - 0.45) * 3), m = (c.r + c.g + c.b) / 3; c.lerp(new THREE.Color(m * 1.15, m * 0.95, m * 0.8), k); this.blue = k; this.sun = this.u.uSunC.value.clone(); this.lit = 1; }
  }
  add(o) { let i = this.free, t = 0; const T = this.left; while (T[i] > 0 && t++ < 40) i = (i + 1) % MAX; this.free = (i + 1) % MAX; if (i >= this.top) this.top = i + 1; const p = this.p[i]; p.x = o.x; p.y = o.y; p.z = o.z; p.vx = o.vx || 0; p.vy = o.vy || 0; p.vz = o.vz || 0; p.s0 = o.s0 ?? 0.2; p.s1 = o.s1 ?? p.s0; T[i] = p.max = o.life || 1; p.g = o.g || 0; p.drag = o.drag || 0; p.rot = o.rot ?? R() * TAU; p.vr = o.vr || 0; p.k = o.k || 0; p.a = o.a ?? 1; p.c = o.c || WHITE; p.gl = +o.glow || 0; p.st = o.stretch || 1; p.floor = o.floor; p.align = o.align; p.sh = o.shutter || 0; p.flip = o.flip ? Math.PI : 0; p.fin = o.fin ?? 0.08; return p; }
  // Where the rider is on the screen, for the water around him: the ground below his rear wheel and the way up to his hips. on: 0 … 1
  rider(cam, axle, hips, on) {
    const E = cam.matrixWorld.elements, W = axle.elements, H = hips.elements, q = (W[10] < 0 ? -0.36 : 0.36) / (Math.hypot(W[8], W[9], W[10]) || 1), see = (x, y, z, o) => { x -= E[12]; y -= E[13]; z -= E[14]; o.z = -(x * E[8] + y * E[9] + z * E[10]); const k = 1 / Math.max(0.3, o.z); o.x = (x * E[0] + y * E[1] + z * E[2]) * k; o.y = (x * E[4] + y * E[5] + z * E[6]) * k; return o; };
    const a = see(W[12], W[13] - W[10] * q, W[14] + W[9] * q, _f), b = see(H[12], H[13], H[14], _f2), x = b.x - a.x, y = b.y - a.y, k = a.z / (Math.hypot(x, y) || 1); this.u.uRider.value.set(a.x, a.y, x * k, y * k); this.u.uRiderK.value.set(a.z, on);
  }
  // Dust and clods in the shade of a house or a tree get no sun: one value for all, they never fly far from the rider
  update(dt, world, sun = 1, cam = null) {
    const E = cam?.matrixWorld.elements, O = this.cam || (this.cam = { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0 }); if (E && dt > 0) { const j = (E[12] - O.x) ** 2 + (E[13] - O.y) ** 2 + (E[14] - O.z) ** 2 > 9 ? 0 : 1 / dt; O.vx = (E[12] - O.x) * j; O.vy = (E[13] - O.y) * j; O.vz = (E[14] - O.z) * j; O.x = E[12]; O.y = E[13]; O.z = E[14]; }
    this.lit = damp(this.lit, sun, 9, dt); this.u.uSunC.value.copy(this.sun).multiplyScalar(this.lit);
    const P = this.aP.array, C = this.aC.array, S = this.aS.array, T = this.left, L = this.p; let n = 0; while (this.top > 0 && !(T[this.top - 1] > 0)) this.top--;
    for (let i = 0, end = this.top; i < end; i++) {
      let left = T[i]; if (left <= 0) continue; T[i] = left -= dt; if (left <= 0) continue; const p = L[i], d = p.drag ? Math.exp(-p.drag * dt) : 1; p.vx *= d; p.vy = p.vy * d - p.g * dt; p.vz *= d; p.x += p.vx * dt; p.y += p.vy * dt; p.z += p.vz * dt; p.rot += p.vr * dt;
      if (p.floor && world) { const h = world.floor(p.x, p.z) + p.s0 * 0.35; if (p.y < h) { p.y = h; p.vy *= -0.32; p.vx *= 0.55; p.vz *= 0.55; p.vr *= 0.4; } }
      const t = 1 - left / p.max, a = p.a * clamp01(t / p.fin) * (1 - t * t), j = n * 4; P[j] = p.x; P[j + 1] = p.y; P[j + 2] = p.z; P[j + 3] = lerp(p.s0, p.s1, 1 - (1 - t) * (1 - t)); C[j] = p.c.r; C[j + 1] = p.c.g; C[j + 2] = p.c.b; C[j + 3] = a; S[j] = p.rot; S[j + 1] = p.st;
      if (p.align) {                                                        // its way on the screen: as fast as it flies past the camera, not as it flies over the ground
        if (E) { const x = p.x - O.x, y = p.y - O.y, z = p.z - O.z, u = p.vx - O.vx, v = p.vy - O.vy, w = p.vz - O.vz, D = Math.max(0.5, -(x * E[8] + y * E[9] + z * E[10])), f = -(u * E[8] + v * E[9] + w * E[10]) / D, a = u * E[0] + v * E[1] + w * E[2] - f * (x * E[0] + y * E[1] + z * E[2]), b = u * E[4] + v * E[5] + w * E[6] - f * (x * E[4] + y * E[5] + z * E[6]); S[j] = Math.atan2(b, a); if (p.sh) { const q = Math.min(7, 1 + Math.sqrt(a * a + b * b) * p.sh / P[j + 3]); S[j + 1] = q; C[j + 3] *= 1 / (0.55 + 0.45 * q); } } else S[j] = Math.atan2(p.vy, p.vx);
        if (p.flip) { S[j] += p.flip; S[j + 1] = -S[j + 1]; }              // mirrored: half a turn, and the picture the other way round
      }
      S[j + 2] = p.k + p.gl * 0.499; S[j + 3] = p.k > 11 && world?.track ? p.y - world.track.street(p.x) : 9; n++;
    }
    this.geo.instanceCount = n; for (const a of [this.aP, this.aC, this.aS]) { a.clearUpdateRanges(); a.addUpdateRange(0, n * 4); a.needsUpdate = n > 0; } this.mesh.visible = n > 0;
  }
  clear() { this.left.fill(0); this.top = 0; }
}
const WHITE = new THREE.Color(1, 1, 1);
// Every one has all its values from the beginning (numbers with a fraction, so that they stay of one kind)
const BIT = { x: 0.5, y: 0.5, z: 0.5, vx: 0.5, vy: 0.5, vz: 0.5, s0: 0.5, s1: 0.5, max: 0.5, g: 0.5, drag: 0.5, rot: 0.5, vr: 0.5, k: 0, a: 0.5, c: null, gl: 0.5, st: 0.5, floor: undefined, align: undefined, sh: 0.5, flip: 0.5, fin: 0.5 };

// Track that a wheel leaves on the ground. It is multiplied with the picture below, so it can only darken it, in the sun and in the shade; close to
// the camera the knobs of the tyre show. tint: what is left of the light in a deep track. A wet track is dark and shines: what it adds is the part a
// of the blend (out = tint · (picture + a)), so dry tracks cost and look the same as before
export class Trail {
  constructor(scene, { tint = [0.62, 0.56, 0.5], wet = [0.56, 0.55, 0.55], width = 0.07, n = 260 } = {}) {
    this.n = n; this.i = 0; this.s = 0; this.w = width; const g = this.geo = new THREE.BufferGeometry(), idx = [], A = (k) => new THREE.BufferAttribute(new Float32Array(n * 2 * k), k).setUsage(THREE.DynamicDrawUsage); this.pos = A(3); this.al = A(4); g.setAttribute('position', this.pos); g.setAttribute('al', this.al); for (let i = 0; i < n; i++) { const a = i * 2, b = ((i + 1) % n) * 2; idx.push(a, a + 1, b, b, a + 1, b + 1); } g.setIndex(idx);
    this.mat = new THREE.ShaderMaterial({ uniforms: { ...U, tint: { value: new THREE.Vector3(...tint) }, wetC: { value: new THREE.Vector3(...wet) } }, transparent: true, depthWrite: false, fog: false, blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.SrcColorFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4,
      vertexShader: FOG_V + 'attribute vec4 al; varying vec4 vA; varying highp vec2 vT; void main(){ vT = al.yz; vec3 v = position - cameraPosition, e = normalize( v ); float f = 1.0 - fogOf( v ).a, g = max( dot( vec3( e.x, - e.y, e.z ), uFogSun ), 0.0 ); g *= g; g *= g; vA = vec4( al.x, f, al.w, ( 0.07 + 0.30 * pow( 1.0 + e.y, 3.0 ) + 0.55 * g * g * g ) * f ); gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 ); }',
      // The knobs have round edges, each bites as deep as the ground lets it, and where the ground is hard there is a gap. A faint track (wood, paving) is only a smear; the fainter it gets, the more it breaks up
      fragmentShader: `varying vec4 vA; varying highp vec2 vT; uniform vec3 tint, wetC; float soft( float v, float a, float b, float w ){ return smoothstep( a - w, a + w, v ) * smoothstep( b + w, b - w, v ); }
        highp float dice( highp float n ){ return fract( sin( mod( n, 977.0 ) * 12.9898 ) * 4375.85453 ); } highp float roll( highp float v ){ highp float i = floor( v ), t = fract( v ); return mix( dice( i ), dice( i + 1.0 ), t * t * ( 3.0 - 2.0 * t ) ); }
        void main(){ if( vA.x < 0.004 ) discard; highp float s = vT.y / 0.075; float br = 0.6 * roll( vT.y * 1.9 ) + 0.4 * roll( vT.y * 8.3 + 40.0 ), px = fwidth( s ), f = clamp( 1.6 - 2.2 * px, 0.0, 1.0 ), side = step( 0.0, vT.x ) * 0.5, u = abs( vT.x ) + 0.10 * ( roll( vT.y * 11.0 + side * 70.0 ) - 0.5 ), w = max( 0.07, px );
          highp float c = s + side, m = c + 0.3, o = c + 0.12;
          float k = max( max( soft( u, 0.06, 0.38, 0.07 ) * soft( fract( c ), 0.08, 0.50, w ) * ( 0.45 + 0.75 * dice( floor( c ) ) ), soft( u, 0.47, 0.64, 0.06 ) * soft( fract( m ), 0.08, 0.44, w ) * ( 0.3 + 0.9 * dice( floor( m ) + 300.0 ) ) ), soft( u, 0.75, 0.93, 0.06 ) * soft( fract( o ), 0.08, 0.52, w ) * ( 0.35 + 0.9 * dice( floor( o ) + 600.0 ) ) );
          float smear = smoothstep( 1.0, 0.25, u ) * ( 0.45 + 0.55 * br ), hold = smoothstep( 0.0, 0.55, 1.5 * vA.x + br - 0.72 ), a = vA.x * vA.y * hold * mix( smear, 0.34 * smear + 0.95 * min( k, 1.0 ), f * smoothstep( 0.18, 0.5, vA.x ) * ( 1.0 - 0.45 * vA.z ) );
          float h = vA.z * vA.x * vA.w * hold * ( 0.55 + 0.45 * smoothstep( 0.2, 0.75, abs( fract( s * 0.5 ) - 0.5 ) * 2.0 * ( 1.0 - u ) + 0.3 * u ) ) * smoothstep( 1.0, 0.7, u ); gl_FragColor = vec4( mix( vec3( 1.0 ), mix( tint, wetC, vA.z ), min( a * ( 1.0 + 0.3 * vA.z ), 1.0 ) ), h ); }` });
    this.mesh = new THREE.Mesh(g, this.mat); this.mesh.frustumCulled = false; this.mesh.renderOrder = 2; scene.add(this.mesh); this.last = null;
  }
  // on: strength 0..1 (0 lifts the pen). The newest end moves with the tyre, every 14 cm it stays where it is
  put(x, y, z, on, w = this.w, wet = 0) {
    const p = this.pos.array, a = this.al.array, n = this.n, l = this.last; if (!l && on <= 0) return; const jump = !l || Math.abs(x - l.x) > 2 || Math.abs(y - l.y) > 1.5, d = jump ? 0 : Math.hypot(x - l.x, y - l.y, z - l.z), u = this.s + d, at = (i, s) => { const j = i * 6, k = i * 8; p[j] = p[j + 3] = x; p[j + 1] = p[j + 4] = y + 0.012; p[j + 2] = z - w / 2; p[j + 5] = z + w / 2; a[k] = a[k + 4] = s; a[k + 1] = -1; a[k + 5] = 1; a[k + 2] = a[k + 6] = u; a[k + 3] = a[k + 7] = wet; this.pos.addUpdateRange(j, 6); this.al.addUpdateRange(k, 8); };
    if (jump) { a[this.i * 8] = a[this.i * 8 + 4] = 0; this.al.addUpdateRange(this.i * 8, 8); this.i = (this.i + 1) % n; at(this.i, 0); } else at(this.i, on); const nx = (this.i + 1) % n; at(nx, 0); a[nx * 8] = a[nx * 8 + 4] = 0;
    if (jump || d >= 0.14) { this.s += d; const q = l || (this.last = {}); q.x = x; q.y = y; q.z = z; this.i = nx; at(nx, on); a[nx * 8 + 2] = a[nx * 8 + 6] = this.s; at((nx + 1) % n, 0); } this.pos.needsUpdate = this.al.needsUpdate = true;
  }
  clear() { this.al.array.fill(0); this.al.clearUpdateRanges(); this.al.addUpdateRange(0, this.al.array.length); this.al.needsUpdate = true; this.last = null; }
}

// Snow, rain, dust motes, falling leaves: points in a box that travels with the camera, animated on the GPU
export class Weather {
  constructor(scene, { kind = 'motes', count = 500, color = '#ffffff', size = 0.03, wind = [0.6, 0, 0], fall = 0.4, box = [34, 16, 16], opacity = 0.8, turbulence = 0.6, stretch = 0 } = {}) {
    const g = new THREE.InstancedBufferGeometry(), r = rng(77), a = new Float32Array(count * 4); g.setAttribute('position', new THREE.Float32BufferAttribute([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); for (let i = 0; i < count * 4; i++) a[i] = r(); g.setAttribute('iR', new THREE.InstancedBufferAttribute(a, 4)); g.instanceCount = count;
    this.u = { uTime: U.uTime, box: { value: new THREE.Vector3(...box) }, cen: { value: new THREE.Vector3() }, vel: { value: new THREE.Vector3(wind[0], -fall, wind[2]) }, col: { value: disp(color) }, P: { value: new THREE.Vector4(size, opacity, turbulence, stretch) }, cv: { value: new THREE.Vector3() } };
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
const _f = new THREE.Vector3(), _f2 = new THREE.Vector3();

// Air that rushes past: fine pale threads that stand still in the world and are drawn out by the way of the camera. Only at the edge of the picture, never over the rider or the way ahead, and only when it is fast.
// One list on the graphics chip that never changes, moved by three numbers
export class Wind {
  constructor(scene, { count = 220, color = '#ffffff', box = [13, 6.5, 4.6] } = {}) {      // (the box is as narrow as the view of an upright phone)
    const g = new THREE.InstancedBufferGeometry(), r = rng(31), a = new Float32Array(count * 4); g.setAttribute('position', new THREE.Float32BufferAttribute([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); for (let i = 0; i < count * 4; i++) a[i] = r(); g.setAttribute('iR', new THREE.InstancedBufferAttribute(a, 4)); g.instanceCount = count;
    this.u = { box: { value: new THREE.Vector3(...box) }, cen: { value: new THREE.Vector3() }, way: { value: new THREE.Vector3() }, col: { value: disp(color) }, k: { value: 0 } }; this.v = new THREE.Vector3(); this.k = 0;
    this.mat = new THREE.ShaderMaterial({ uniforms: this.u, transparent: true, depthWrite: false, fog: false,
      vertexShader: `attribute vec4 iR; uniform vec3 box, cen, way; uniform float k; varying vec2 vU; varying float vA;
        void main(){ vec3 q = mod( iR.xyz * box - cen + box * 0.5, box ) - box * 0.5 + cen, a = ( viewMatrix * vec4( q, 1.0 ) ).xyz, d = ( viewMatrix * vec4( - way, 0.0 ) ).xyz * ( 0.7 + 0.6 * iR.w ); if( a.z + d.z > - 0.45 ) d *= clamp( ( - 0.45 - a.z ) / max( d.z, 1e-4 ), 0.0, 1.0 );
          vec3 p = a + d * ( position.x + 0.5 ), s = cross( d, p ); p += normalize( s + vec3( 1e-6, 0.0, 0.0 ) ) * position.y * ( 0.014 - 0.0022 * p.z ); vec4 c = projectionMatrix * vec4( a + d * 0.5, 1.0 ); vec2 n = c.xy / max( c.w, 0.1 ); vU = position.xy * 2.0; gl_Position = projectionMatrix * vec4( p, 1.0 );
          vA = k * ( 0.5 + 0.5 * iR.w ) * smoothstep( 0.5, 0.95, length( n * vec2( 1.0, 0.7 ) ) ) * smoothstep( 13.0, 7.0, - a.z ); if( a.z > - 1.0 || vA < 0.01 ) gl_Position = vec4( 2.0, 2.0, 2.0, 1.0 ); }`,
      fragmentShader: 'uniform vec3 col; varying vec2 vU; varying float vA; void main(){ gl_FragColor = vec4( col, vA * ( 1.0 - vU.x * vU.x ) * ( 1.0 - abs( vU.y ) * 0.7 ) ); }' });
    this.mesh = new THREE.Mesh(g, this.mat); this.mesh.frustumCulled = false; this.mesh.renderOrder = 24; this.mesh.visible = false; scene.add(this.mesh);
  }
  // k: how strong (0 … 1); V: speed of the camera (m/s)
  update(dt, cam, V, k) {
    this.k = damp(this.k, k, k > this.k ? 3 : 5, dt); const on = this.mesh.visible = this.k > 0.02; if (dt > 0) { _f.set(V.vx, V.vy, V.vz); if (_f.lengthSq() < 2500) this.v.lerp(_f, 1 - Math.exp(-10 * dt)); } if (!on) return;
    const e = cam.matrixWorld.elements; this.u.cen.value.set(e[12] - e[8] * 5.8, e[13] - e[9] * 5.8, e[14] - e[10] * 5.8); this.u.way.value.copy(this.v).multiplyScalar(0.075); this.u.k.value = this.k;
  }
}

// Collectible gears: spinning cog wheels with a soft halo
export function gearGeometry() {
  const s = new THREE.Shape(), T = 10; for (let i = 0; i < T; i++) { const a = i / T * TAU, w = TAU / T; const p = (r, q) => [Math.cos(a + w * q) * r, Math.sin(a + w * q) * r]; for (const [r, q] of [[0.202, 0.0], [0.202, 0.16], [0.262, 0.30], [0.262, 0.66], [0.202, 0.80]]) { const [x, y] = p(r, q); i === 0 && q === 0 ? s.moveTo(x, y) : s.lineTo(x, y); } } s.closePath();
  const ring = new THREE.Path(); ring.absellipse(0, 0, 0.115, 0.115, 0, TAU, true); s.holes.push(ring);
  const g = new THREE.ExtrudeGeometry(s, { depth: 0.050, bevelEnabled: true, bevelThickness: 0.020, bevelSize: 0.020, bevelSegments: 1, curveSegments: 10 }); g.translate(0, 0, -0.025); g.computeVertexNormals();
  // one step for the bevel, and its normals turn from the face to the side: rounder than three flat steps, 560 triangles instead of 1 250 for something 30 points wide that hangs there by the dozen
  const P = g.attributes.position, N = g.attributes.normal; for (let i = 0; i < P.count; i++) { const x = N.getX(i), y = N.getY(i), z = N.getZ(i), l = Math.hypot(x, y); if (Math.abs(z) < 0.1 || l < 0.1) continue; if (Math.abs(P.getZ(i)) > 0.04) N.setXYZ(i, 0, 0, Math.sign(z)); else N.setXYZ(i, x / l, y / l, 0); }
  return g;
}
// Gears to collect: polished gold with a light of its own (looks the same on every map), a glint that runs over it, and a soft glow behind
const SIZE = new THREE.Vector3(0.6, 0.6, 0.6);
// One that was missed comes towards the eye and would fill the picture for a moment: from the rider's place on back to the camera it gets smaller and is gone
const NEAR = 'float near() { return smoothstep( 1.5, 4.2, distance( instanceMatrix[3].xyz, cameraPosition ) ); }';
export class Pickups {
  constructor(world, track) {
    this.track = track; this.world = world; this.t = 0; this.max = Math.max(1, Math.min(track.gears.length, 60)); const uni = { ...U, uT: { value: 0 } };
    this.mat = new THREE.ShaderMaterial({ fog: false, toneMapped: false, uniforms: uni, vertexShader: `varying vec3 vN, vP; varying float vK; ${NEAR}
      void main(){ vec4 w = instanceMatrix * vec4( position * near(), 1.0 ); vN = mat3( viewMatrix ) * mat3( instanceMatrix ) * normal; vP = position; vK = instanceMatrix[3].x; gl_Position = projectionMatrix * viewMatrix * w; }`,
      fragmentShader: `varying vec3 vN, vP; varying float vK; uniform float uTime;
      void main(){ vec3 n = normalize( vN ); if( ! gl_FrontFacing ) n = - n; float r = length( vP.xy ), u = n.y * 0.62 + n.x * - 0.30 + 0.22 + vP.y * 1.5 * step( 0.6, n.z ), h = smoothstep( - 0.75, 0.05, u ), s = smoothstep( 0.02, 0.62, u );
        vec3 c = mix( vec3( 0.42, 0.17, 0.02 ), vec3( 0.93, 0.56, 0.06 ), h ); c = mix( c, vec3( 1.0, 0.86, 0.34 ), s ); c = mix( c, vec3( 1.0, 0.98, 0.86 ), smoothstep( 0.70, 0.92, u ) ); c += vec3( 0.30, 0.20, 0.05 ) * pow( 1.0 - abs( n.z ), 3.0 );
        c *= 1.0 - 0.38 * smoothstep( 0.010, 0.003, abs( r - 0.168 ) ) * step( 0.6, n.z ); float g = fract( ( vP.x + vP.y ) * 0.9 - uTime * 0.55 + vK * 0.07 ); c += vec3( 1.0, 0.95, 0.7 ) * 0.55 * smoothstep( 0.07, 0.0, abs( g - 0.5 ) ) * step( 0.6, n.z );
        gl_FragColor = vec4( c, 1.0 ); }` });
    this.mesh = new THREE.InstancedMesh(gearGeometry(), this.mat, this.max); this.mesh.frustumCulled = false; this.mesh.renderOrder = 1;
    this.halo = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.72, 0.72), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, fog: false, toneMapped: false, blending: THREE.AdditiveBlending, uniforms: uni, vertexShader: `varying vec2 vU; ${NEAR} void main(){ vU = uv * 2.0 - 1.0; vec4 v = viewMatrix * vec4( instanceMatrix[3].xyz, 1.0 ); v.xy += position.xy * near(); v.z -= 0.15; gl_Position = projectionMatrix * v; }`, fragmentShader: `varying vec2 vU; void main(){ float r = length( vU ), a = pow( max( 0.0, 1.0 - r ), 2.2 ); gl_FragColor = vec4( vec3( 1.0, 0.72, 0.22 ) * a * 0.42, 1.0 ); }` }), this.max); this.halo.frustumCulled = false; this.halo.renderOrder = 70; this.halo.instanceMatrix = this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage); world.scene.add(this.mesh, this.halo);
  }
  update(dt, taken, camX) {
    this.t += dt; const G = this.track.gears; let k = 0; for (let i = 0; i < G.length && k < this.max; i++) { const g = G[i]; if (g.x < camX - 12 || g.x > camX + 60 || taken.has(g.id)) continue; _mm.makeRotationY((this.face || 0) + 0.55 * Math.sin(this.t * 1.9 + i * 0.55)).scale(SIZE); _mm.setPosition(g.x, g.y + 0.06 * Math.sin(this.t * 2.6 + i * 0.7), g.z || 0); this.mesh.setMatrixAt(k++, _mm); }
    const M = this.mesh.instanceMatrix, on = k > 0 && !this.hide; this.mesh.count = this.halo.count = k; this.mesh.visible = this.halo.visible = on; if (on) { M.clearUpdateRanges(); M.addUpdateRange(0, k * 16); M.needsUpdate = true; }
  }
}
const _mm = new THREE.Matrix4();

// ---- looks of the surfaces -------------------------------------------------------------------------------------------------
const C = (h) => new THREE.Color(h);
// amount: how much dust, clodP: share of clods in it, track: tint of a tyre track (multiplied) and trackA: how deep it is, hard: paving, where a
// skid leaves rubber and a landing blows the dust out sideways
export const DUST = {
  dirt: { puff: [C('#9a7a5a'), C('#7c5f45')], clod: [C('#5a402c'), C('#6f4f36')], amount: 1, track: [0.62, 0.56, 0.50], trackA: 0.55 }, grass: { puff: [C('#8b8560'), C('#77744f')], clod: [C('#4d6b28'), C('#3f3020')], amount: 0.6, track: [0.66, 0.66, 0.5], trackA: 0.5 }, stone: { puff: [C('#a8a39a'), C('#8f8a81')], clod: [C('#77726a'), C('#8e897f')], amount: 0.7, clodP: 0.2, track: [0.6, 0.58, 0.55], trackA: 0.2 },
  street: { puff: [C('#d6cab4'), C('#c2b6a2')], clod: [C('#8d8576'), C('#6f685c')], amount: 0.9, clodP: 0.06, track: [0.45, 0.44, 0.43], trackA: 0.17, hard: true }, lime: { puff: [C('#f0e2c6'), C('#dccaa6')], clod: [C('#c2b08e'), C('#a8967a')], amount: 0.9, clodP: 0.07, track: [0.55, 0.50, 0.44], trackA: 0.17, hard: true }, wood: { puff: [C('#d2c2a6'), C('#bba98c')], clod: [C('#9a7c58')], amount: 0.5, clodP: 0.03, track: [0.5, 0.46, 0.42], trackA: 0.10, hard: true },
  sand: { puff: [C('#e8c79a'), C('#d6b184')], clod: [C('#c79f70'), C('#e0bd8c')], amount: 1.5, track: [0.72, 0.66, 0.58], trackA: 0.6 }, snow: { puff: [C('#f4f9ff'), C('#dfeaf6')], clod: [C('#ffffff'), C('#e6f0fa')], amount: 1.8, track: [0.74, 0.82, 0.92], trackA: 0.6 }, ice: { puff: [C('#eaf6ff'), C('#cfe6f5')], clod: [C('#d6eefa'), C('#ffffff')], amount: 0.6, track: [0.85, 0.9, 0.96], trackA: 0.3 },
  spark: { puff: [C('#777777')], clod: [C('#ffb040')], amount: 0, track: [0.5, 0.5, 0.5], trackA: 0.08, hard: true, spark: true }, tile: { puff: [C('#c98a6a'), C('#b0705a')], clod: [C('#a4502e'), C('#c0673e')], amount: 0.5, clodP: 0.12, track: [0.55, 0.48, 0.44], trackA: 0.10, hard: true }, none: { puff: [C('#b9ad9a')], clod: [C('#b08a5c')], amount: 0.15, clodP: 0, track: [0.5, 0.5, 0.5], trackA: 0 },
};
import { SURF } from '../game/track.js';
// Water and mud in the air: one description per kind, filled in anew for every piece (the pool only copies the numbers)
const DROP = { g: 9.8, drag: 0.7, k: 12, align: true, shutter: 0.017, fin: 0.01 }, SHEET = { g: 6.5, drag: 1.4, k: 13, align: true, fin: 0.04 }, FLOCK = { g: 8.5, drag: 0.9, k: 14, fin: 0.04 }, HAZE = { g: 1.2, drag: 2.6, fin: 0.12 }, FLAP = { g: 7.5, drag: 1.2, k: 13, align: true, glow: 1, fin: 0.03 }, LUMP = { g: 9.8, drag: 0.25, floor: true, fin: 0.01 };
// A hard landing: dust that is blown out flat to both sides and flies along with the bike, grit that jumps up, and on damp ground a fine spray instead
const PALE = new THREE.Color(1, 0.97, 0.92), FAN = { g: 0.5, drag: 2.3, fin: 0.04 }, GRIT = { g: 10, drag: 0.15, floor: true, fin: 0.01 }, FLAKE = { g: 1.5, drag: 0.35, stretch: 0.8, fin: 0.01 };
const at = (o, x, y, z, vx, vy, vz, c, a) => { o.x = x; o.y = y; o.z = z; o.vx = vx; o.vy = vy; o.vz = vz; o.c = c; o.a = a; return o; };
const WET = ['water', 'mud', 'damp'], styleOf = (id) => DUST[SURF.find((s) => s.id === id)?.dust] || DUST.none;

export class FX {
  constructor(world, light) {
    this.world = world; this.p = new Particles(world.scene, light); this.over = world.biome.dust || {}; this.moist = world.biome.moist || 0;
    // Ground that never dries (moist: 0 … 1): little dust, as dark as the earth itself, and more lumps
    if (this.moist) for (const id of ['dirt', 'grass']) { const s = { ...styleOf(id), ...this.over[id] }; this.over = { ...this.over, [id]: { ...s, puff: s.puff.map((c) => c.clone().multiplyScalar(1 - 0.62 * this.moist)), amount: s.amount * (1 - 0.55 * this.moist), clodP: Math.min(0.9, 0.42 + 0.5 * this.moist) } }; }
    const tint = this.over.track || styleOf(world.biome.surface || 'dirt').track; this.tr = new Trail(world.scene, { tint }); this.tf = new Trail(world.scene, { tint, width: 0.064 }); this.acc = 0; this.stock = 20; this.x = 0; this.foot = new THREE.Vector3();
    // Water and mud of this place. earth: puddles stand in soil and are brown; beads: single drops, at night they catch the lights of the street; tyre: what the two wheels carry along; on: who wants to hear of a splash
    this.earth = world.biome.surface === 'dirt' || world.biome.surface === 'grass'; this.water = this.earth ? [C('#7e6046'), C('#6a4e37'), C('#8d7055')] : world.look?.night ? [C('#b9c4dc'), C('#c8c6d2'), C('#d2c3b0')] : [C('#eef4f8'), C('#e2ebf1'), C('#f6f6f2')]; this.beads = !this.earth && world.look?.night ? [...this.water, ...this.water, C('#ffc98a'), C('#ffab5c'), C('#ff8fbb'), C('#8fdcff')] : this.water; this.mudC = [C('#3d2e23'), C('#4c3929'), C('#2f231b')]; this.mist = this.earth ? C('#b59a7c') : C('#dbe6ee'); this.dense = this.earth ? 0.9 : 0.55; SOIL.uMudW.value.set(this.earth ? '#4a3321' : '#3b362f'); SOIL.uMudD.value.set(this.earth ? '#8f7252' : '#756c5f');      // in town it is the grey dirt of the street
    this.wind = new Wind(world.scene, { color: world.look?.night ? '#c9d4ea' : '#ffffff', count: world.q.grass < 0.6 ? 130 : 220 }); this.fast = 0;      // fast: how much of the wind is seen (game.js)
    this.g = [{ water: 0, mud: 0, damp: 0 }, { water: 0, mud: 0, damp: 0 }, { water: 0, mud: 0, damp: 0 }]; this.tyre = [{ wet: 0, mud: 0, in: false }, { wet: 0, mud: 0, in: false }]; this.quiet = 0; this.on = null;
    this.weather = (world.biome.weather ? [].concat(world.biome.weather) : []).map((w) => new Weather(world.scene, { ...w, count: Math.round((w.count || 400) * (0.4 + 0.6 * world.q.grass)) }));
    const L = world.track.line; this.steps = []; if (L) for (let i = 0; i < L.n; i++) if (L.step[i]) { const q = this.steps[this.steps.length - 1]; if (q && L.x[i] - q[1] < 0.6) q[1] = L.x[i + 1]; else this.steps.push([L.x[i], L.x[i + 1]]); } this.flights = world.track.features.filter((f) => f.type === 'stairs' || f.type === 'steps');
  }
  look(id) { const s = styleOf(id); return this.over[id] ? { ...s, ...this.over[id] } : s; }
  // What lies on the ground here: standing water, mud, damp (0..1; wet.js). → o
  ground(x, z, y, o) { const w = this.world.wet?.at(x, z, y); o.water = w ? smoothstep(0.12, 0.6, w.water) : 0; o.mud = w ? w.mud * (1 - o.water) : 0; o.damp = w ? w.damp : 0; return o; }
  // Flights of steps: no track there, the tyres only touch the edges
  onSteps(x) { return this.steps.some((q) => x > q[0] - 0.1 && x < q[1] + 0.1); }
  // For the ears (audio.js): water, mud and damp under the wheels (0..1) as ride() has found them, and on a flight of steps the depth of a tread (m) with the place of the front wheel on it
  // (edge: 0 = on an edge … 1 = on the next one). A wheel that rolls down touches the edge 13 cm behind its axle. Nothing while the bike flies over or rides a wall beside the steps
  under(sim) {
    const o = this._un || (this._un = {}), [r, f] = this.g, [a, b] = sim.contact; for (const k of WET) o[k] = Math.max(a ? r[k] : 0, b ? f[k] : 0); o.steps = o.edge = 0; if (!sim.grounded || sim.onDeck) return o;
    const x = sim.fw.x - 0.13, q = this.flights.find((s) => x > s.x0 - 0.05 && x < s.x1); if (q) { o.steps = q.w; o.edge = (((x - q.x0) / q.w) % 1 + 1) % 1; } return o;
  }
  // Continuous spray from the wheels
  ride(sim, hero, dt) {
    const v = sim.speed, back = -Math.cos(sim.angle), sk = sim.skid || 0; this.x = sim.x; this.hero = hero; this.free = 1; let water = 0, mud = 0, damp = 0;
    for (let i = 0; i < 2; i++) {
      const w = i ? sim.fw : sim.rw, on = sim.contact[i], surf = SURF[this.world.track.surfaceAt(w.x)].id, L = this.look(sim.surface && on ? sim.surface : surf), f = this.foot, g = this.world.foot(hero.bike, i, f), y = on ? g : f.y, z = f.z, st = this.steps.length > 0 && this.onSteps(f.x), G = this.ground(f.x, z, y, this.g[i]), T = this.tyre[i], way = v * dt;
      if (on) { T.wet = G.water > T.wet ? G.water : T.wet * Math.exp(-way / 5.5); T.mud = G.mud > T.mud ? G.mud : T.mud * Math.exp(-way / 9); } const print = Math.max(T.wet, T.mud) * (1 - G.water);
      (i ? this.tf : this.tr).put(f.x, y, z, on && !st ? clamp01(Math.max(((L.trackA || 0) * (i ? 0.8 : 1) + sk * (L.hard ? 0.7 : 0.45)) * (1 - G.water), print * (L.hard ? 0.55 : 0.8))) : 0, undefined, print); if (!on) { T.in = false; continue; }
      const wet = clamp01(Math.max(G.water * 2, G.mud * 1.6, G.damp * 1.5 - 0.15)); water = Math.max(water, G.water); mud = Math.max(mud, G.mud); damp = Math.max(damp, G.damp); if (dt > 0 && v > 1.5 && wet > 0.05) this.spray(i, f.x, y, z, sim, G, dt);
      const deep = Math.max(G.water, G.mud) > 0.3; if (deep && !T.in && this.quiet <= 0 && v > 2) { this.quiet = 0.14; this.on?.(G.water > G.mud ? 'puddle' : 'squelch', clamp01(0.14 + v / 26) * (i ? 1 : 0.75)); } T.in = deep;
      if (L.spark && sk > 0.1 && dt > 0) this.sparks(w.x, y + 0.03, z, 2, v); if (L.amount <= 0 || wet > 0.95) continue;
      const rate = Math.min(L.hard ? 25 : 40, ((v > 5 ? (v - 5) * 1.5 : 0) + (L.hard && sim.input.brake ? v * 1.2 : 0) + (st ? v * 1.5 : 0) + sk * 55) * L.amount) * (i ? 0.35 : 1) * (1 - wet); this.acc += rate * dt;
      while (this.acc > 1) { this.acc -= 1; const c = R.pick(L.puff), q = R(), o = (this.turn = !this.turn) ? 1 : -1; this.p.add({ x: w.x - 0.18 + R.range(-0.1, 0.1), y: y + 0.06, z: z + o * R.range(0.05, 0.17), vx: v * 0.28 * -back * 0.5 + R.range(-0.5, 0.5), vy: R.range(0.3, 1.1) + sk, vz: o * R.range(0.12, 0.7), s0: 0.16, s1: R.range(0.7, 1.5) * (L.hard ? 0.62 : 1) * (1 + sk * 0.6), life: R.range(0.5, 1.2) * (L.hard ? 0.8 : 1), a: L.hard ? 0.34 + 0.2 * sk : 0.30 * (0.6 + 0.4 * sk), drag: 2.2, k: R.int(0, 3), c, vr: R.range(-1, 1) }); if (q < (L.clodP ?? 0.42)) this.clod(w.x - 0.25, y + 0.05, z, back * v * R.range(0.05, 0.3) + v * 0.45, R.range(1.2, 3.6) + v * 0.06, L); }
    }
    hero.soil?.(dt, v, water, mud, damp, this.earth ? 1 : 0.22);
  }
  // A drop of water: drawn out by its flight, flashes against the sun
  drop(x, y, z, vx, vy, vz, size, c, a = 0.9, dense = this.dense) { const o = at(DROP, x, y, z, vx, vy, vz, c, a); o.s0 = size; o.s1 = size * 0.8; o.life = R.range(0.26, 0.6); o.glow = dense; this.p.add(o); }
  // A gust of the spray that a tyre presses out of a puddle: torn film and hundreds of drops in one picture, long or short
  sheet(x, y, z, vx, vy, vz, s1, c, a) { const o = at(SHEET, x, y, z, vx, vy, vz, c, a); o.s0 = s1 * 0.42; o.s1 = s1; o.stretch = R.range(0.8, 1.45); o.life = R.range(0.2, 0.42); o.flip = R() < 0.5; o.glow = this.dense; this.p.add(o); }
  flock(x, y, z, vx, vy, vz, s1, c, a) { const o = at(FLOCK, x, y, z, vx, vy, vz, c, a); o.s0 = s1 * 0.35; o.s1 = s1; o.life = R.range(0.28, 0.5); o.vr = R.range(-2, 2); o.glow = this.dense; this.p.add(o); }
  haze(x, y, z, vx, vy, vz, s1, a) { const o = at(HAZE, x, y, z, vx, vy, vz, this.mist, a); o.s0 = s1 * 0.3; o.s1 = s1; o.life = R.range(0.35, 0.75); o.k = R.int(0, 3); o.vr = R.range(-1, 1); this.p.add(o); }
  // Soft mud: flaps that tear like a sheet of water, but dark and dense, and lumps that roll on where they fall
  flap(x, y, z, vx, vy, vz, s0, s1) { const o = at(FLAP, x, y, z, vx, vy, vz, R.pick(this.mudC), 1); o.s0 = s0; o.s1 = s1; o.life = R.range(0.2, 0.38); o.flip = R() < 0.5; this.p.add(o); }
  lump(x, y, z, vx, vy, vz, size, life) { const o = at(LUMP, x, y, z, vx, vy, vz, R.pick(this.mudC), 1); o.s0 = size; o.life = life; o.k = R.int(8, 11); o.vr = R.range(-12, 12); this.p.add(o); }
  // What a rolling wheel throws up (i: 0 rear, 1 front). Standing water leaves the tyre sideways and low, as a sheet on both sides; the rear wheel lifts a
  // thin tail behind it. Mud flies as clods and heavy drops. Everything stays below the saddle or beside the rider: he and the way ahead are always free
  spray(i, x, y, z, sim, G, dt) {
    const v = sim.speed, ux = sim.ch.vx, uy = sim.ch.vy, s = clamp01((v - 1.5) / 13), w = G.water, m = G.mud, many = (r) => Math.floor(r * dt + R()), W = this.water, B = this.beads, y0 = y + 0.03;
    if (w > 0.03) {
      const k = 0.35 + 0.85 * s;
      for (let n = many(w * (26 + 62 * s)); n > 0; n--) { const q = R() < 0.5 ? -1 : 1, u = R.range(0.35, 1.25); this.sheet(x + R.range(-0.14, 0.14), y0 + 0.05, z + q * 0.10, ux * R.range(0.5, 0.92), uy * 0.6 + R.range(0.7, 1.9) * k, q * 2.7 * u * k, R.range(0.42, 0.85) * (0.55 + 0.6 * s), R.pick(W), 0.78 * (0.4 + 0.6 * w)); }
      for (let n = many(w * (60 + 210 * s)); n > 0; n--) { const q = R() < 0.5 ? -1 : 1; this.drop(x + R.range(-0.12, 0.1), y0, z + q * 0.05, ux * R.range(0.35, 0.95), uy * 0.6 + R.range(0.5, 3.4) * k, q * R.range(0.4, 4.2) * k, R.range(0.012, 0.034), R.pick(B)); }
      for (let n = many(w * (8 + 30 * s)); n > 0; n--) { const q = R() < 0.5 ? -1 : 1; this.flock(x, y0 + 0.04, z + q * 0.1, ux * R.range(0.4, 0.8), uy * 0.6 + R.range(0.9, 2.3) * k, q * R.range(1.2, 3.6) * k, R.range(0.22, 0.46) * (0.6 + 0.5 * s), R.pick(W), 0.8); }
      for (let n = many(w * (1 + 6 * s)); n > 0; n--) { const q = R() < 0.5 ? -1 : 1; this.haze(x - 0.1, y0 + 0.08, z + q * 0.5, ux * 0.45, R.range(0.2, 0.6), q * R.range(1.2, 2.4) * k, R.range(0.4, 0.75), 0.10); }
    }
    if (!i) for (let n = many(w * (24 + 90 * s) + G.damp * (1 - w) * (1 - m) * 46 * s * s); n > 0; n--) { const thin = w < 0.1; this.drop(x - 0.12, y0 + R.range(0, 0.14), z + R.range(-0.035, 0.035), ux * R.range(0.3, 0.75), uy * 0.6 + R.range(0.8, 3.3) * (0.35 + 0.65 * s) * (thin ? 0.6 : 1), R.gauss() * 0.3, R.range(0.008, thin ? 0.015 : 0.028), R.pick(B), thin ? 0.5 : 0.85); }
    if (m > 0.05) {
      const k = 0.4 + 0.75 * s, fly = () => ux * (i ? R.range(0.55, 1.15) : R.range(0.15, 0.7)), M = this.mudC;
      for (let n = many(m * (18 + 58 * s)); n > 0; n--) { const q = R() < 0.5 ? -1 : 1; this.flap(x + R.range(-0.1, 0.1), y0 + 0.03, z + q * 0.07, ux * R.range(0.4, 0.9), uy * 0.6 + R.range(0.6, 2.0) * k, q * R.range(0.7, 2.4) * k, 0.10, R.range(0.20, 0.52) * (0.6 + 0.5 * s)); }
      for (let n = many(m * (24 + 110 * s)); n > 0; n--) this.lump(x - 0.05, y0, z + R.range(-0.05, 0.05), fly(), uy * 0.6 + R.range(0.7, 3.9) * k, R.gauss() * 1.2 * k, R.range(0.018, 0.044) * (R() < 0.2 ? 1.9 : 1), R.range(0.45, 0.9));
      for (let n = many(m * (30 + 120 * s)); n > 0; n--) this.drop(x - 0.05, y0, z + R.range(-0.05, 0.05), fly(), uy * 0.6 + R.range(0.6, 3.6) * k, R.gauss() * 1.3 * k, R.range(0.012, 0.034), R.pick(M), 1, 1);
    }
  }
  // Something heavy falls into a puddle or into mud: a crown of water, drops and clods in all directions, wider than high
  splash(x, y, z, power, vx, G) {
    const w = G.water, m = G.mud, k = 0.55 + 0.5 * power, W = this.water, B = this.beads; this.x = x;
    if (w > 0.05) {
      for (let n = Math.round(w * (12 + 12 * power)); n > 0; n--) { const a = R() * TAU, q = R.range(1.6, 3.6) * k; this.sheet(x + Math.cos(a) * 0.25, y + 0.05, z + Math.sin(a) * 0.12, Math.cos(a) * q * 0.7 + vx * 0.55, R.range(0.9, 2.5) * k, Math.sin(a) * q * 1.15, R.range(0.34, 0.72) * k, R.pick(W), 0.74); }
      for (let n = Math.round(w * (46 + 60 * power)); n > 0; n--) { const a = R() * TAU, q = R.range(0.8, 4.6) * k; this.drop(x + Math.cos(a) * 0.2, y + 0.05, z + Math.sin(a) * 0.1, Math.cos(a) * q * 0.7 + vx * R.range(0.35, 0.8), R.range(0.8, 4.2) * k, Math.sin(a) * q, R.range(0.012, 0.042), R.pick(B)); }
      for (let n = Math.round(w * (8 + 9 * power)); n > 0; n--) { const a = R() * TAU, q = R.range(1, 3.4) * k; this.flock(x, y + 0.08, z, Math.cos(a) * q * 0.7 + vx * 0.5, R.range(1, 2.9) * k, Math.sin(a) * q, R.range(0.3, 0.6) * k, R.pick(W), 0.85); }
      for (let n = Math.round(w * 5 * power + 1); n > 0; n--) this.haze(x + R.range(-0.3, 0.3), y + 0.12, z, vx * 0.4, R.range(0.4, 1), R.range(-1.6, 1.6), R.range(0.7, 1.2), 0.11);
    }
    if (m > 0.05) for (let n = Math.round(m * (36 + 46 * power)); n > 0; n--) { const a = R() * TAU, q = R.range(0.6, 3.4) * k, sx = Math.cos(a) * q * 0.7 + vx * R.range(0.3, 0.75), sy = R.range(0.8, 3.6) * k, sz = Math.sin(a) * q; if (n % 3 === 0) this.drop(x, y + 0.05, z, sx, sy, sz, R.range(0.014, 0.04), R.pick(this.mudC), 1, 1); else if (n % 3 === 1) this.flap(x + Math.cos(a) * 0.15, y + 0.06, z + Math.sin(a) * 0.1, sx, sy * 0.6, sz, 0.1, R.range(0.22, 0.55) * k); else this.lump(x, y + 0.05, z, sx, sy, sz, R.range(0.018, 0.055), R.range(0.5, 1)); }
    if (this.quiet <= 0) this.on?.(w > m ? 'splash' : 'squelch', clamp01(0.35 + 0.35 * power)); this.quiet = 0.2; this.hero?.splat?.(w, m, power);
  }
  clod(x, y, z, vx, vy, L, s = 1) { this.p.add({ x, y, z: z + R.range(-0.08, 0.08), vx, vy, vz: R.range(-0.9, 1.1), s0: R.range(0.02, 0.055) * s, life: R.range(0.5, 1.1), g: 10, drag: 0.15, k: R.int(8, 11), c: R.pick(L.clod), vr: R.range(-9, 9), floor: true, a: 1, fin: 0.01 }); }
  // Dust goes off to both sides of the wheel, as from a real tyre, and leaves the bike clear in between.
  // All bursts together share a stock of 20 puffs that fills up again in a second, so a tumbling rider is never lost in his own dust;
  // thin < 1: fewer and clearer puffs, for the dust of a crash
  burst(x, y, z, surf, power, vx = 0, thin = 1) {
    const G = this.ground(x, z, y, this.g[2] || (this.g[2] = { water: 0, mud: 0, damp: 0 })); if (G.water + G.mud > 0.25) { this.splash(x, y, z, power * (0.5 + 0.5 * thin), vx, G); return; } thin *= 1 - clamp01(G.damp * 1.5 - 0.15) * 0.92;
    const L = this.look(surf), h = L.hard ? 1.5 : 1, n = Math.min(Math.round(clamp(power * h, 0.3, 3) * 13 * thin * Math.max(0.3, L.amount)), Math.floor(this.stock)); this.stock -= n; this.x = x; power *= L.hard ? 1.25 : 1;
    for (let i = 0; i < n; i++) { const a = R.range(0, Math.PI), s = R.range(0.6, 2.4) * power, q = i % 2 ? 1 : -1; this.p.add({ x: x + R.range(-0.3, 0.3), y: y + 0.08, z: z + q * R.range(0.12, 0.36), vx: Math.cos(a) * s * 1.3 + vx * 0.35, vy: Math.sin(a) * s * (L.hard ? 0.4 : 0.55) + 0.25, vz: q * R.range(0.4, 1.15) * power * (L.hard ? 1.1 : 0.7), s0: 0.25, s1: R.range(0.9, 1.9) * (0.7 + 0.3 * power) * (L.hard ? 0.7 : 1), life: R.range(0.6, 1.4), a: (L.hard ? 0.46 : 0.42) * (0.4 + 0.6 * thin), drag: 2.6, k: R.int(0, 3), c: R.pick(L.puff), vr: R.range(-1, 1) }); }
    for (let i = Math.round(n * 1.3 * Math.min(1, (L.clodP ?? 0.42) * 2.4)); i > 0; i--) this.clod(x + R.range(-0.3, 0.3), y + 0.05, z, vx * 0.35 + R.range(-2.6, 2.6) * power, R.range(1, 4) * power, L, 1.15);
  }
  // The blow of a long flight, on top of the burst of every landing. The puffs keep most of the speed of the bike, or they would be behind the camera before anybody has seen them. power: 0 … 1
  slam(x, y, z, surf, power, vx) {
    const G = this.ground(x, z, y, this.g[2]), k = 0.7 + 0.5 * power; this.x = x; if (G.water + G.mud > 0.25) { this.splash(x + 0.4, y, z, 0.9 + 0.9 * power, vx * 1.25, G); return; } const L = this.look(surf), pale = this._pale(surf, L), wet = clamp01(G.damp * 1.9 - 0.85), dry = L.hard ? Math.max(0, 1 - 1.8 * wet) : 1 - 0.85 * wet;
    // dust (few and large: they cover much of the picture, and phones have to paint every one of them)
    for (let i = Math.round((9 + 11 * power) * dry * (0.5 + 0.5 * Math.min(1, L.amount))); i > 0; i--) { const q = i % 2 ? 1 : -1, o = at(FAN, x + R.range(-0.4, 0.7), y + 0.12, z + q * R.range(0.1, 0.4), vx * R.range(0.72, 1.0), R.range(0.3, 1.2) * k, q * R.range(0.9, 3.6) * k, R.pick(pale), R.range(0.62, 0.85)); o.s0 = 0.3; o.s1 = R.range(0.9, 1.65) * k; o.life = R.range(0.42, 0.85); o.k = R.int(0, 3); o.vr = R.range(-1.6, 1.6); this.p.add(o); }
    // what lay on the ground jumps up to the knees
    for (let i = Math.round((14 + 22 * power) * (L.hard ? 0.5 : 1)); i > 0; i--) { const q = i % 2 ? 1 : -1, o = at(GRIT, x + R.range(-0.4, 0.6), y + 0.06, z + q * R.range(0.02, 0.25), vx * R.range(0.6, 0.98), R.range(1.4, 4.4) * k, q * R.range(0.4, 3.2) * k, R.pick(i % 3 ? L.clod : pale), 1); o.s0 = o.s1 = R.range(0.025, L.hard ? 0.05 : 0.085); o.life = R.range(0.45, 0.95); o.k = R.int(8, 11); o.vr = R.range(-12, 12); this.p.add(o); }
    if (wet < 0.1) return; // soaked ground: the water that stands between the stones flies out as thin spray to both sides
    const W = this.water; for (let i = Math.round((5 + 8 * power) * wet * (L.hard ? 1 : 0.4)); i > 0; i--) { const q = i % 2 ? 1 : -1; this.sheet(x + R.range(-0.25, 0.5), y + 0.05, z + q * R.range(0.04, 0.2), vx * R.range(0.72, 0.98), R.range(0.6, 1.7) * k, q * R.range(1.0, 3.4) * k, R.range(0.26, 0.6) * k, R.pick(W), 0.62 * wet); }
    for (let i = Math.round((34 + 46 * power) * wet); i > 0; i--) { const q = i % 2 ? 1 : -1; this.drop(x + R.range(-0.3, 0.5), y + 0.06, z + q * R.range(0, 0.2), vx * R.range(0.6, 0.98), R.range(0.9, 4.2) * k, q * R.range(0.5, 4.6) * k, R.range(0.014, 0.042), R.pick(this.beads), 0.95); }
    for (let i = Math.round((5 + 7 * power) * wet); i > 0; i--) { const q = i % 2 ? 1 : -1; this.flock(x + R.range(-0.2, 0.4), y + 0.1, z + q * 0.14, vx * R.range(0.7, 0.95), R.range(0.8, 2.4) * k, q * R.range(1.0, 3.2) * k, R.range(0.32, 0.62) * k, R.pick(W), 0.85); if (i % 2) this.haze(x + R.range(-0.3, 0.4), y + 0.14, z + (i % 4 > 1 ? 0.6 : -0.6), vx * 0.85, R.range(0.3, 0.7), (i % 4 > 1 ? 1 : -1) * R.range(1.4, 2.8), R.range(0.6, 1.1), 0.18); }
  }
  // The dust of a ground with the sun on it, lighter than the ground itself (or nobody would see it). Mixed once for every ground
  _pale(id, L) { const M = this.pales || (this.pales = {}); return M[id] || (M[id] = L.puff.map((c) => new THREE.Color(c.r ?? c[0] ?? 0.6, c.g ?? c[1] ?? 0.6, c.b ?? c[2] ?? 0.6).lerp(PALE, 0.42 * (1 - this.moist)))); }
  sparks(x, y, z, n = 14, vx = 0) { for (let i = 0; i < n; i++) this.p.add({ x, y, z, vx: vx * 0.4 + R.range(-3, 3), vy: R.range(0.5, 4.5), vz: R.range(-2, 2), s0: 0.05, s1: 0.02, stretch: 4, align: true, k: 6, c: SPARK, glow: true, life: R.range(0.2, 0.6), g: 9, fin: 0.01 }); }
  // A small ring of sparks that opens towards the side and towards the camera behind; never so bright that it hides the rider
  pickup(x, y, z = 0) { for (let i = 0; i < 9; i++) { const a = i / 9 * TAU, c = Math.cos(a); this.p.add({ x: x + 0.25, y, z, vx: 3 + c * 1.4, vy: Math.sin(a) * 2.7, vz: c * 2.7, s0: 0.10, s1: 0.015, k: 7, c: GOLD, glow: true, life: 0.42, drag: 3.2, fin: 0.01 }); } this.p.add({ x: x + 0.3, y, z, s0: 0.25, s1: 0.95, k: 7, c: GOLD, glow: true, a: 0.16, life: 0.24, fin: 0.01 }); }
  // Paper that comes down from above over the whole width of the street
  paper(x, y, n = 10) { for (let i = 0; i < n; i++) this.p.add({ x: x + R.range(-1.6, 1.6), y: y + R.range(0, 1.6), z: R.range(-2.8, 2.2), vx: R.range(-0.6, 0.6), vy: R.range(-2.6, 0.4), vz: R.range(-0.9, 0.9), s0: R.range(0.10, 0.19), life: R.range(1.4, 2.4), g: 3.4, drag: 1.7, k: 5, stretch: 0.7, c: R.pick(CONF), vr: R.range(-9, 9), fin: 0.02 }); }
  // dir: leans back (+) or forward (-); vz: thrown across the street; big: size of the pieces
  // Confetti that comes down around the rider and keeps up with him for a while (vx, vy: his speed)
  shower(x, y, z, n, vx, vy) { for (; n > 0; n--) { const o = at(FLAKE, x + R.range(-3.2, 3.4), y + R.range(0.5, 3.0), z + R.range(-2.4, 2.4), vx * R.range(0.86, 1.03), vy + R.range(-1.0, 0.8), R.range(-0.7, 0.7), R.pick(CONF), 1); o.s0 = o.s1 = R.range(0.12, 0.2); o.life = R.range(1.4, 2.4); o.k = 5; o.vr = R.range(-11, 11); this.p.add(o); } }
  confetti(x, y, z, n = 60, dir = 0, vz = 0, big = 1) { for (let i = 0; i < n; i++) { const a = Math.PI / 2 + dir + R.range(-0.5, 0.5), s = R.range(4, 11); this.p.add({ x, y, z, vx: Math.cos(a) * s, vy: Math.sin(a) * s, vz: vz + R.range(-2.5, 2.5), s0: R.range(0.06, 0.11) * big, life: R.range(1.6, 3.2), g: 5.2, drag: 1.4, k: 5, stretch: 0.8, c: R.pick(CONF), vr: R.range(-12, 12), fin: 0.01 }); } }
  bits(x, y, z, color, n = 18, power = 1) { const cs = [].concat(color).map((c) => new THREE.Color(c)); for (let i = 0; i < n; i++) this.p.add({ x: x + R.range(-0.2, 0.2), y: y + R.range(-0.1, 0.4), z: z + R.range(-0.2, 0.2), vx: R.range(-1, 5) * power, vy: R.range(1, 5) * power, vz: R.range(-2.5, 3), s0: R.range(0.05, 0.15), life: R.range(0.8, 1.6), g: 10, k: 4, c: R.pick(cs), vr: R.range(-12, 12), floor: true, fin: 0.01 }); }
  update(dt, cam) { this.quiet -= dt; this.stock = Math.min(20, this.stock + 20 * dt); { const h = this.hero, a = h?.bike?.anchors?.rearAxle, b = h?.rig?.bones.hips; if (a && b) this.p.rider(cam, a.matrixWorld, b.matrixWorld, this.free); this.free = Math.max(0, (this.free || 0) - 4 * dt); } this.p.update(dt, this.world, this.world.sunAt(this.x), cam); for (const w of this.weather) w.update(dt, cam); this.wind.update(dt, cam, this.p.cam, this.fast); }
  reset() { this.p.clear(); this.tr.clear(); this.tf.clear(); for (const t of this.tyre) { t.wet = t.mud = 0; t.in = false; } }
}
const SPARK = new THREE.Color(8, 3.6, 1.0), GOLD = new THREE.Color(3.2, 1.7, 0.35), CONF = ['#f0420e', '#ff5a2a', '#f4f4f0', '#f4f4f0', '#3d474d'].map(C);      // confetti in the colours of the race: orange-red, white, asphalt
