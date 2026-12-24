// Rain: falling drops, their glitter around the lamps, splashes on the ground and on the rider, drips from the eaves, and lightning far away at night. All of it is ONE
// draw call of small pictures that are moved in the vertex shader; per picture only a few numbers go to the graphics chip. How hard it rains is a matter of the place
// along the trail (`rain` of the biome), so it is the same for everybody, after a restart and in the endless ride. `now` (0..1) tells the others (sound, tyres, rider).
import * as THREE from 'three';
import { U, FOG_V, disp } from './globals.js';
import { lightsOf } from './halos.js';
import { clamp01, lerp, rng, smoothstep } from '../core/math.js';

// How many of each kind a quality level draws: drips from the eaves, falling drops, drops in the light of the lamps, splashes on the ground, on the rider
const COUNT = { low: [24, 380, 60, 120, 16], medium: [48, 1100, 160, 360, 40], high: [64, 1500, 240, 480, 52], ultra: [80, 1900, 340, 600, 64] }, MOST = COUNT.ultra.reduce((a, b) => a + b), LAMPS = 8;
const BODY = [['headCenter', 0.150], ['upperArmR', 0.085], ['upperArmL', 0.085], ['chest', 0.150], ['foreArmR', 0.050], ['foreArmL', 0.050]], GX = 0.125, GW = 128, SHUTTER = 1 / 50;
// What sounds in its own way when rain falls on it or runs down it (the ears of this: setRain in audio/audio.js), by model
const THINGS = { tin: /^(container|warehouse_|car_|minibus|van_|pickup|scooter|moped|roof_tin|letter_box|trash|gas_)/, cloth: /^(cafe$|antiques|barber|house_b|galata_[ace]|simit_|chestnut_|flower_stand|roof_terrace)/, gutter: /^(house_|galata_|cafe$|antiques|barber)/ };

// Rings of the drops in standing water, for the shader of the ground (render/wet.js): how they tilt its surface, and in `ripple` how much of that changes from one pixel to the next. p: place on
// the ground in metres, e: size of a pixel there (no wave is thinner, and what the pixels can hardly show is weaker); uRain: how hard it rains, light of the lightning, size of a pixel one metre away
export const RINGS = /* glsl */`
uniform vec3 uRain; float ripple = 0.0;
vec2 rings( highp vec2 p, float e ) {
  vec3 s = vec3( 0.0 ); for( int i = 0; i < RAIN; i++ ) {
    float f = i > 0 ? 2.7 : 1.9; highp vec2 q = p * f + 9.0 * float( i ), c = floor( q ); highp float n = fract( sin( dot( c, vec2( 12.9898, 78.233 ) ) ) * 4373.5453 ), t = uTime * ( 1.1 + 0.6 * n ) + n * 17.0, k = floor( t ); t -= k;
    vec3 h = fract( vec3( n * 91.7, n * 37.3, n * 63.1 ) + k * vec3( 0.7549, 0.5698, 0.6180 ) ); if( h.z > uRain.x * 1.15 ) continue;
    vec2 d = q - c - 0.36 - 0.28 * h.xy; float l = length( d ), b = 0.010 + 0.015 * t, g = max( b, e ), w = ( l - 0.02 - 0.34 * sqrt( t ) ) / ( f * g ), o = w + 3.2, u = exp( - 0.5 * w * w ), v = 0.55 * exp( - 0.5 * o * o );      // two waves behind each other
    s += vec3( d / max( l, 0.02 ) * ( w * u + o * v ), ( u + v ) * e / g ) * ( 1.0 - t * t ) * b / ( b + 2.0 * e );
  } s *= 0.22; ripple = s.z; return s.xy;
}`;

const VS = /* glsl */`
attribute vec4 r; uniform highp float uT; uniform float uCover; uniform vec4 uN, uK, uZ; uniform vec3 uV, uW, uCam, uA, uSunC; uniform vec2 uR, uGk, uK2; uniform mat3 uC; uniform vec4 uL[ ${LAMPS} ], uB[ ${BODY.length} ]; uniform vec3 uLc[ ${LAMPS} ]; uniform highp sampler2D uG;
varying vec4 vQ, vC; varying float vS; ${FOG_V}
vec3 again( float n ) { return fract( r.xyz + n * vec3( 0.75487767, 0.56984029, 0.61803399 ) ); }      // every life of a drop has other numbers
vec4 ground( float x ) { int i = int( clamp( ( x - uGk.x ) / ${GX.toFixed(3)}, 0.0, uGk.y ) ); return texelFetch( uG, ivec2( i % ${GW}, i / ${GW} ), 0 ); }      // height of the street, height of what lies on it, from … to across
vec4 screen( vec3 o ) { return projectionMatrix * vec4( mat3( viewMatrix ) * o, 1.0 ); }
// Light that a drop at o (seen from the camera, direction e) sends to the camera: the whole sky (in front of it by day darker than what is behind), the sun and the lamps, these most of all when they stand behind it
vec3 light( vec3 o, vec3 e ) {
  float s = max( dot( e, uFogSun ), 0.0 ); s *= s; vec3 c = uA * ( 1.0 - 0.38 * uCover * smoothstep( 0.0, 0.25, e.y ) ) + uSunC * ( 0.35 + 0.7 * s + 2.2 * s * s * s );
  for( int i = 0; i < ${LAMPS}; i++ ) { vec3 d = uL[ i ].xyz - o; float q = dot( d, d ), f = max( dot( e, d ), 0.0 ); c += uLc[ i ] * ( 0.45 + 1.35 * f * f / ( q + 0.01 ) ) / ( 0.40 + 0.50 * q ); } return c;
}
void main() {
  float id = float( gl_InstanceID ), T, n, q, a = 1.0; vec3 h, o, V = uV; vec4 g; gl_Position = vec4( 2.0, 2.0, 2.0, 1.0 ); vQ = vec4( position.xy, 0.0, r.w ); vC = vec4( 0.0 ); vS = 0.0;
  if( id < uN.z ) {
    float D = 0.0026 + 0.0016 * r.w; if( id < uN.x ) {      // from the eaves, always at the same places: the drop swells, lets go and falls
      T = 0.9 + 1.5 * r.w; q = max( fract( uT / T + r.y * 7.0 ) * T - 0.25, 0.0 ); o.x = mod( r.x * 34.0 - uCam.x - 1.0, 34.0 ) + 1.0; float x = uCam.x + o.x; g = ground( x ); o.y = g.x + 2.5 + 6.5 * r.y * r.y - 4.9 * q * q; if( o.y < g.x + 0.1 ) return;
      a = 1.6 * smoothstep( 0.0, 0.25, sin( x * 0.31 ) * sin( x * 0.117 + 1.0 ) + uK.w - 0.5 ); o.y -= uCam.y; o.z = uZ.x + 0.75 + 0.3 * r.z - uCam.z; V += vec3( 0.0, - 9.8 * q, 0.0 ) - uW; D = 0.005;
    } else if( id < uN.y ) {      // falling: each one lives for a moment somewhere in the picture, in its own distance
      float z = 1.2 + 21.0 * pow( r.z, 0.72 ); T = clamp( 0.10 * z, 0.22, 0.5 ); n = uT / T + r.w * 9.0; q = fract( n ); h = again( floor( n ) ); V += vec3( h.y - 0.5, 2.0 - 3.0 * r.w, h.x - 0.5 ) * vec3( 0.9, 1.0, 0.7 );
      o = uC * vec3( ( h.xy * 2.0 - 1.0 ) * 1.12 * z, z ) + V * ( q - 0.5 ) * T; a = smoothstep( 0.0, 0.12, q ) * smoothstep( 1.0, 0.88, q ) * smoothstep( 0.0, 0.1, uK.x * 1.1 - fract( id * 0.61803399 ) ) * ( 0.7 + 0.3 * uK.x );
    } else {      // in the light of a lamp: the closer to it the more
      int i = int( mod( id, ${LAMPS}.0 ) ); vec4 L = uL[ i ]; T = 0.26; n = uT / T + r.w * 9.0; q = fract( n ); h = again( floor( n ) ); float u = h.x * 2.0 - 1.0, f = h.y * 6.2831853; V += vec3( r.x - 0.5, 1.0 - 2.0 * r.w, r.y - 0.5 );
      o = L.xyz + 2.6 * h.z * vec3( sqrt( 1.0 - u * u ) * vec2( cos( f ), sin( f ) ), u ).xzy + uW * ( q - 0.5 ) * T; a = 2.2 * L.w * smoothstep( 0.0, 0.15, q ) * smoothstep( 1.0, 0.85, q ) * smoothstep( 0.0, 0.1, uK.x * 1.2 - r.z );
    }
    // drawn from where the drop was when the shutter opened to where it is now; near the lens it is out of focus: broad and faint
    if( a < 0.004 ) return; vec4 A = screen( o ), B = screen( o - V * uK.y ); if( A.w < 0.45 || B.w < 0.45 ) return; vec2 p = A.xy / A.w * uR, b = B.xy / B.w * uR, d = p - b; float l = length( d ), px = D * uK.z / A.w, w = max( px, uK2.x ) + 0.0022 * uK.z * max( 1.0 / A.w - 0.28, 0.0 );
    d = l > 0.01 ? d / l : vec2( 0.0, - 1.0 ); vec2 c = mix( b - d * w * 0.5, p + d * w * 0.5, position.y ) + vec2( - d.y, d.x ) * position.x * w; vec4 P = mix( B, A, position.y ); gl_Position = vec4( c / uR * P.w, P.zw );
    a *= uK2.y * pow( px / w, 0.35 ) * smoothstep( 0.6, 1.8, A.w ) * pow( min( 0.12 * uK.z / A.w / ( l + w ), 4.0 ), 0.35 ); vS = smoothstep( 9.0, 2.0, A.w );
  } else {
    float R, mist = 0.0; if( id < uN.w ) {      // where drops hit the ground: more of them near the camera
      T = 0.12 + 0.09 * r.w; n = uT / T + r.z * 9.0; q = fract( n ); h = again( floor( n ) ); float W = r.w < 0.55 ? 7.0 : 18.0; o.x = mod( h.x * W - uCam.x - 2.6, W ) + 2.6; o.z = mix( uZ.x, uZ.y, h.z ); g = ground( uCam.x + o.x );
      o.y = o.z > g.z && o.z < g.w ? g.y : g.x + ( o.z < uZ.z ? uZ.w : 0.0 ); o -= vec3( 0.0, uCam.yz ); R = 0.034 + 0.040 * r.y; a = 1.9 - 1.1 * uCover;
    } else {      // … and the rider
      vec4 b = uB[ int( mod( id, ${BODY.length}.0 ) ) ]; T = 0.13 + 0.07 * r.w; n = uT / T + r.z * 9.0; q = fract( n ); h = again( floor( n ) ); o = b.xyz + b.w * normalize( vec3( h.x - 0.55, 0.22 + 0.55 * h.y, h.z - 0.5 ) ); R = 0.018 + 0.014 * r.y; a = 0.75; if( r.x > 0.7 ) { R = 0.07; a = 0.10; mist = 1.0; }
    }
    a *= smoothstep( 0.0, 0.1, uK.x * 1.15 - fract( id * 0.61803399 ) ) * ( 1.0 - q * q ); if( a < 0.004 ) return; vec4 v = vec4( mat3( viewMatrix ) * o, 1.0 ); v.xyz *= 1.0 - 0.07 / max( - v.z, 0.5 ); v.xy += vec2( position.x, position.y * 1.7 - 0.2 ) * R; gl_Position = projectionMatrix * v; vQ.z = q + 1.0; vS = max( mist, smoothstep( 9.0, 4.0, R * uK.z / max( - v.z, 0.5 ) ) );
  }
  float far = length( o ); vC = vec4( light( o, o / far ), uCover ) * ( a * ( 1.0 - fogOf( o ).a ) );
}`;
const FS = /* glsl */`
varying vec4 vQ, vC; varying float vS;
void main() {
  float a; if( vQ.z < 0.5 ) { float e = 1.0 - vQ.x * vQ.x, y = vQ.y; a = e * e * smoothstep( 0.0, 0.35, y ) * smoothstep( 1.0, 0.82, y ) * ( 1.0 - vS * ( 0.25 + 0.25 * sin( y * ( 14.0 + 22.0 * vQ.w ) + vQ.w * 40.0 ) ) ); }
  else {      // a splash: a spark where the drop hits, a small crown that opens and sinks, droplets thrown out of it and drawn out by the shutter, no two alike; far away only a dot
    float q = vQ.z - 1.0, u = fract( vQ.w * 13.7 ); vec2 p = vec2( vQ.x, vQ.y * 1.7 - 0.2 ), d; p.x += ( fract( vQ.w * 7.31 ) - 0.5 ) * 0.8 * p.y; d = vec2( p.x, p.y - 0.05 ); a = exp( - dot( d * d, vec2( 18.0, 60.0 ) ) ) * max( 1.0 - 1.6 * q, 0.0 );
    float h = ( 0.30 + 0.45 * u ) * sin( 3.1416 * min( 1.0, 0.25 + q ) ), c = abs( p.x ) - 0.10 - 0.30 * q - 0.30 * p.y; a += ( 0.12 + 0.75 * u * u ) * exp( - c * c * 140.0 ) * smoothstep( - 0.03, 0.05, p.y ) * smoothstep( h + 0.1, h * 0.2, p.y ) * ( 1.0 - q );
    for( int i = 0; i < 4; i++ ) { float k = float( i ), j = k - 1.5, t = j * 0.55 + 0.42 * sin( vQ.w * 50.0 + k * 7.0 ), g = ( 1.05 + 0.25 * sin( vQ.w * 31.0 + k * 3.0 ) ) * sqrt( q ) * ( 1.0 - 0.12 * j * j ); vec2 e = vec2( sin( t ), cos( t ) ); d = p - e * g + vec2( 0.0, 0.55 * q * q ); e = normalize( e - vec2( 0.001, 0.98 * q ) ); float y = dot( d, e ) / ( 0.22 - 0.13 * q ), x = dot( d, vec2( e.y, - e.x ) ); a += ( 0.55 + 0.45 * sin( vQ.w * 83.0 + k * 5.0 ) ) * exp( - x * x * 520.0 - y * y * 3.0 ); }
    a = mix( min( a, 1.2 ), exp( - dot( p, p ) * 4.5 ), vS );
  }
  gl_FragColor = vC * a;
}`;
// The flash: a glow behind the far town, brighter in the clouds
const SKY_VS = 'varying vec2 vU; uniform vec4 uF; uniform vec2 uX; void main(){ vU = position.xy; vec3 d = vec3( sin( uF.x ), uF.y, - cos( uF.x ) ), s = vec3( - d.z, 0.0, d.x ); vec4 p = projectionMatrix * vec4( mat3( viewMatrix ) * ( d + s * position.x * uX.x + vec3( 0.0, position.y * uX.y, 0.0 ) ), 1.0 ); gl_Position = vec4( p.xy, p.w * 0.9999, p.w ); }';
const SKY_FS = `varying vec2 vU; uniform vec4 uF; uniform vec3 uFc; void main(){ float r = max( 1.0 - length( vU ), 0.0 ), c = sin( vU.x * 7.0 + 3.0 * sin( vU.y * 5.0 + uF.z ) + uF.z ) * sin( vU.y * 9.0 + 2.0 * sin( vU.x * 6.0 - uF.z ) ) * 0.5 + 0.5; gl_FragColor = vec4( uFc * uF.w * r * r * ( 0.45 + 0.9 * c * c ), 1.0 ); }`;

const v3 = (...a) => ({ value: new THREE.Vector3(...a) }), v4 = (...a) => ({ value: new THREE.Vector4(...a) }), many = (n, C) => ({ value: Array.from({ length: n }, () => new C()) });
export class Rain {
  // cfg (from the biome): at: [[place along the trail in metres, strength 0..1], …]; drip: how much falls from the eaves once the shower is over; flash: seconds between two flashes in the sky, about;
  // side: wind across the trail
  constructor(world, cfg) { this.world = world; this.cfg = cfg; this.now = this.drip = 0; this.pace = 1; this.hide = false; this.air = { drip: 0, tin: 0, tinAt: 0, cloth: 0, clothAt: 0, gutter: 0, gutterAt: 0, flash: 0, wait: 0, power: 0 }; this.uRain = { value: new THREE.Vector3() }; this.v = new THREE.Vector3(); this.p = new THREE.Vector3(); this.r = rng(world.track.seed * 13 + 1); this.wait = 6; this.age = 9; world.on('restart', () => { this.body = null; }); }
  // How hard it rains at a place
  at(x) { const L = this.cfg.at; let i = 0; while (i < L.length - 1 && L[i + 1][0] < x) i++; const a = L[i], b = L[i + 1]; return b && x > a[0] ? lerp(a[1], b[1], smoothstep(a[0], b[0], x)) : a[1]; }
  // After everything has been placed: the lamps are known, and the ground
  build() {
    const w = this.world, T = w.track, L = w.look, c = this.cfg, g = new THREE.InstancedBufferGeometry(), R = rng(T.seed * 7 + 3), n = Math.ceil((T.finishX + 90 - T.x0) / GX), G = new Float32Array(GW * Math.ceil(n / GW) * 4), day = this.day = !L.night;
    g.setAttribute('position', new THREE.Float32BufferAttribute([-1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.setAttribute('r', new THREE.InstancedBufferAttribute(Float32Array.from({ length: MOST * 4 }, () => R()), 4));
    for (let i = 0; i < n; i++) { const x = T.x0 + i * GX, o = i * 4, y = T.height(x); G[o] = G[o + 1] = T.street(x); G[o + 2] = G[o + 3] = 99; if (y > G[o] + 0.12) { G[o + 1] = y; G[o + 2] = -7; G[o + 3] = 2.2; } for (const d of T.decksAt(x)) if (!d.side && x >= d.x0 && x <= d.x1) { const v = T.deckHeight(d, x); if (v > G[o + 1]) { G[o + 1] = v; G[o + 2] = d.z0; G[o + 3] = d.z1; } } }
    const map = this.map = new THREE.DataTexture(G, GW, G.length / 4 / GW, THREE.RGBAFormat, THREE.FloatType); map.needsUpdate = true; this._lights(); this._things();
    // uZ: where splashes are seen across the trail: from, to, edge of the pavement, its height
    const sky = disp(L.d.fog.color); if (day) sky.multiplyScalar(0.97); else sky.lerp(new THREE.Vector3(0.75, 0.80, 0.95), 0.55); const u = this.u = { ...U, uT: { value: 0 }, uCover: { value: day ? 0.85 : 0.35 }, uN: v4(), uK: v4(), uK2: { value: new THREE.Vector2() }, uZ: v4(...(w.biome.surface === 'dirt' ? [-4.6, 2.1, -99, 0] : [-6.2, 2.0, -4.42, 0.13])), uV: v3(), uW: v3(), uCam: v3(), uA: { value: sky }, uSunC: v3(), uR: { value: new THREE.Vector2() }, uGk: { value: new THREE.Vector2(T.x0, n - 1) }, uC: { value: new THREE.Matrix3() }, uL: many(LAMPS, THREE.Vector4), uLc: many(LAMPS, THREE.Vector3), uB: many(BODY.length, THREE.Vector4), uG: { value: map } };
    this.sky = sky.clone(); this.sunC = disp(L.d.sun.color).multiplyScalar(day ? 0.55 : 0); const m = this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: u, vertexShader: VS, fragmentShader: FS, side: THREE.DoubleSide, transparent: true, depthWrite: false, fog: false, toneMapped: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor })); m.name = 'Rain'; m.frustumCulled = false; m.matrixAutoUpdate = false; m.renderOrder = 80; w.addStatic(m); this.quality(w.q);
    if (c.flash) { const f = this.glow = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ uniforms: { uF: v4(), uX: { value: new THREE.Vector2(0.55, 0.30) }, uFc: { value: disp('#a9b8ff') } }, vertexShader: SKY_VS, fragmentShader: SKY_FS, transparent: true, depthWrite: false, fog: false, toneMapped: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending })); f.name = 'Flash'; f.frustumCulled = false; f.matrixAutoUpdate = false; f.renderOrder = 55; f.visible = false; w.addStatic(f); }
  }
  quality(q) { const c = this.n = [...COUNT[Object.keys(COUNT)[q.lod <= 0.5 ? 0 : !q.post ? 1 : q.tex > 1024 ? 3 : 2]]]; if (!this.world.look?.night) { c[1] += c[2] >> 1; c[2] = 0; } /* by day the lamps are dark: no glitter around them */ if (this.u) { let s = 0; this.u.uN.value.fromArray(c.slice(0, 4).map((v) => (s += v))); this.all = s + c[4]; } }
  // Lamps, bulbs and neon signs near the trail, sorted along it; what hangs close together counts as one: x, y, z, strength, colour
  _lights() {
    const L = [], O = []; for (const l of this.world.placer.lists.values()) for (const e of l) if (!e.low && !e.plain) for (const [x, y, z, r, c] of lightsOf(e.model)) { const m = e.m, Z = m[8] * x + m[9] * y + m[10] * z + m[11]; if (Z > -10 && Z < 9) L.push([m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7], Z, r * r * 1.8, disp(c)]); }
    for (const [x, y, z, k, c] of L.sort((a, b) => a[0] - b[0])) { let o = null; for (let i = O.length - 1; i >= 0 && O[i][0] > x - 4 && !o; i--) if (Math.hypot(O[i][0] - x, O[i][1] - y, O[i][2] - z) < 1.4) o = O[i]; if (!o) O.push(o = [x, y, z, 0, 0, 0, 0]); const f = k / (o[3] + k); for (let i = 0; i < 3; i++) { o[i] += ([x, y, z][i] - o[i]) * f; o[4 + i] += (c.getComponent(i) - o[4 + i]) * f; } o[3] += k; }
    this.lamps = O.sort((a, b) => a[0] - b[0]); this.i = 0;
  }
  // Tin roofs and cars, awnings, downpipes beside the trail: where they are, sorted, no two of a kind closer than 14 m so that each one passes by on its own
  _things() {
    this.things = {}; for (const k in THINGS) { const L = []; for (const [m, l] of this.world.placer.lists) if (THINGS[k].test(m.name)) for (const e of l) if (!e.low && e.z > -10 && e.z < 4) L.push(e.x + (k === 'gutter' ? m.box.min.x : (m.box.min.x + m.box.max.x) / 2)); this.things[k] = { L: L.sort((a, b) => a - b).reduce((o, x) => { if (!(x - o.at(-1) < 14)) o.push(x); return o; }, []), i: 0 }; }
  }
  // … and how close the next one of each kind is (0..1), on which side; under the wheels a tin roof drums all around
  _hear(x, S) { const A = this.air; A.drip = this.drip; for (const k in THINGS) { const q = this.things[k], L = q.L; let i = q.i; while (i > 0 && L[i] > x) i--; while (i < L.length - 1 && Math.abs(L[i + 1] - x) < Math.abs(L[i] - x)) i++; q.i = i; const d = L.length ? (L[i] - x) / 3.2 : 9, on = k === 'tin' && S?.surface === 'metal' && S.grounded; A[k] = on ? 1 : Math.exp(-d * d); A[k + 'At'] = on ? 0 : -0.7; } }
  // The lamps that matter most from here, each one fading before another takes its place
  _pick(x, y, z) {
    const L = this.lamps, B = this.best || (this.best = Array.from({ length: LAMPS + 1 }, () => ({ k: 0, o: null }))), { uL, uLc } = this.u; for (const b of B) { b.k = 0; b.o = null; } let i = this.i; while (i > 0 && L[i - 1][0] > x - 1) i--; while (i < L.length && L[i][0] < x - 1) i++; this.i = i;
    for (; i < L.length && L[i][0] < x + 60; i++) { const o = L[i], d = Math.hypot(o[0] - x, o[1] - y, o[2] - z), k = Math.min(1.5, o[3]) * smoothstep(60, 34, d) / (6 + d); let j = LAMPS; if (k <= B[j].k) continue; const e = B[j]; while (j > 0 && B[j - 1].k < k) { B[j] = B[j - 1]; j--; } B[j] = e; e.k = k; e.o = o; }
    const least = B[LAMPS].k; for (let j = 0; j < LAMPS; j++) { const { o, k } = B[j], f = o ? Math.min(1.5, o[3]) * clamp01((k - least) / (k * 0.25)) : 0; if (f) { uL.value[j].set(o[0] - x, o[1] - y, o[2] - z, f); uLc.value[j].set(o[4], o[5], o[6]).multiplyScalar(f); } else { uL.value[j].set(0, 90, 0, 0); uLc.value[j].set(0, 0, 0); } }
  }
  // dt: time of the game. The rider needs no more than { x, run }
  update(dt, cam, hero) {
    const c = this.cfg, w = this.world, p = cam.position, v = this.v, q = this.p, S = hero.run?.sim, now = this.now = this.hide ? 0 : this.at(hero.x) * (w.under ? clamp01(1 - 1.6 * w.under(hero.x)) : 1), wind = U.uWind.value, u = this.u, ty = Math.tan(cam.fov * Math.PI / 360), W = w.stage.W / 2, H = w.stage.H / 2; this.drip = this.hide || !c.drip ? 0 : c.drip * smoothstep(0.42, 0.08, now); u.uT.value = (u.uT.value + dt) % 4000;
    // speed of the camera; after a cut it is that of the rider
    if (dt > 1e-4) { const x = p.x - q.x, y = p.y - q.y, z = p.z - q.z, k = 1 - Math.exp(-14 * dt / Math.max(this.pace, 0.05)); if (Math.hypot(x, y, z) > 3) v.set(S?.ch.vx || 0, S?.ch.vy || 0, 0); else { v.x += (x / dt - v.x) * k; v.y += (y / dt - v.y) * k; v.z += (z / dt - v.z) * k; } v.clampLength(0, 45); q.copy(p); }
    this._flash(dt, now); this._hear(hero.x, S); const f = this._bright(); this.uRain.value.set(now, f, 0.8 * ty / H); this.mesh.visible = now > 0.004 || this.drip > 0.004; if (!this.mesh.visible) return; this.mesh.geometry.instanceCount = now > 0.004 ? this.all : this.n[0];
    const t = u.uT.value, e = cam.matrixWorld.elements, tx = ty * cam.aspect, F = u.uW.value.set(wind.x * wind.z * 1.6, -6.6 - 2.2 * now, wind.y * wind.z * 1.4 + (c.side || 0) + 0.7 * Math.sin(t * 0.6) * Math.sin(t * 0.23 + 1));
    const fast = v.length(); u.uV.value.copy(F).addScaledVector(v, fast > 8 ? -Math.sqrt(8 / fast) : -1); u.uCam.value.copy(p); u.uK.value.set(1 - (1 - now) ** 2, SHUTTER * this.pace, H / ty, this.drip); u.uR.value.set(W, H); u.uK2.value.set(Math.max(1.2, H * 0.0016), 0.8); u.uC.value.set(e[0] * tx, e[4] * ty, -e[8], e[1] * tx, e[5] * ty, -e[9], e[2] * tx, e[6] * ty, -e[10]);
    u.uA.value.copy(this.sky).multiplyScalar(1 + 1.6 * f); u.uSunC.value.copy(this.sunC).multiplyScalar(w.sunAt(hero.x)); this._pick(p.x, p.y, p.z);
    const B = this.body || (this.body = BODY.map(([n]) => w.scene.getObjectByName('Hero')?.getObjectByName(n))); for (let i = 0; i < BODY.length; i++) { const o = B[i], b = u.uB.value[i]; if (o) { const m = o.matrixWorld.elements; b.set(m[12] - p.x, m[13] - p.y, m[14] - p.z, BODY[i][1]); } else b.set(0, 90, 0, 0); }
  }
  // Now and then the sky lights up far away, two or three times within half a second. The sound engine turns it into thunder: air.flash counts, air.wait: seconds, air.power: 0..1
  _flash(dt, now) {
    const f = this.glow, r = this.r; if (!f) return; this.age += dt; if (now > 0.3 && (this.wait -= dt) < 0) { this.wait = this.cfg.flash * (0.6 + 0.8 * r()); this.age = 0; const side = r() * 2 - 1, power = 0.5 + 0.5 * r(), A = this.air; this.power = A.power = power; A.wait = 3 - 2 * power * r(); A.flash++; f.material.uniforms.uF.value.set(Math.PI / 2 + side * 0.22, 0.02 + 0.10 * r(), r() * 9, 0); }
    const b = this._bright(); f.material.uniforms.uF.value.w = b * 0.6; f.visible = b > 0.01;
  }
  _bright() { const t = this.age, on = (a, k) => (t > a ? Math.exp((a - t) / k) : 0); return t > 1.5 ? 0 : this.power * Math.max(on(0, 0.05), 0.7 * on(0.13, 0.07), 0.9 * on(0.28, 0.16)); }
  dispose() { this.map?.dispose(); for (const o of [this.mesh, this.glow]) if (o) { o.geometry.dispose(); o.material.dispose(); } }
}
