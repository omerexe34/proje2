// The sun, and what it does to a lens. Riding against it, the corner of the picture that looks towards the sun gets a warm veil with a few soft rays; behind a house or a tree it goes out
// (CityWorld.sunAt: the baked share of sunlight on the trail). The same draw call darkens the edges of the picture (vignette). It is a grid over the screen whose cells fold up where there is
// nothing to see, so the chip only works on the corners, and the way ahead stays clear. The disc itself stands in the sky where the light comes from, behind everything else.
import * as THREE from 'three';
import { clamp, damp } from '../core/math.js';

const NX = 18, NY = 40, LEAST = 0.012;      // cells, and the change (of 1) that nobody misses: that much is taken off everywhere, so that the veil ends softly and far from the sun there is nothing to draw
const VEIL_V = /* glsl */`
attribute vec2 mid; uniform vec3 sd, warm; uniform vec4 k; varying vec4 vC;
float edge( vec2 p ){ vec2 c = p * 0.5 * vec2( k.z, 1.0 ); return k.y * smoothstep( 0.10, 0.62, dot( c, c ) ); }
// falls off with the angle between the line of sight and the sun
float veil( vec2 p ){
  vec3 s = mat3( viewMatrix ) * sd, v = normalize( vec3( p.x / projectionMatrix[ 0 ][ 0 ], p.y / projectionMatrix[ 1 ][ 1 ], - 1.0 ) ); float c = max( dot( v, s ), 0.0 ), c2 = c * c, g = 0.55 * c2 * c2 + 0.45 * c2 * c2 * c2 * c2;
  vec3 a = normalize( cross( s, vec3( 0.0, 1.0, 0.0 ) ) ), b = cross( a, s ); float f = atan( dot( v, b ), dot( v, a ) ); return k.x * g * ( 1.0 + 0.45 * c2 * sin( f * 7.0 + k.w ) * sin( f * 13.0 - 0.6 * k.w + 1.3 ) );
}
void main(){
  float e = max( edge( position.xy ) - ${LEAST}, 0.0 ), g = max( veil( position.xy ) - ${LEAST}, 0.0 ); vC = vec4( warm * g, e ); gl_Position = max( edge( mid ), veil( mid ) ) > ${LEAST * 0.7} ? vec4( position.xy, 0.0, 1.0 ) : vec4( 2.0, 2.0, 2.0, 1.0 );
}`, VEIL_F = /* glsl */`
varying vec4 vC; void main(){ float n = ( fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) ) - 0.5 ) / 255.0; gl_FragColor = vec4( max( vC.rgb + n, 0.0 ), max( vC.a + n, 0.0 ) ); }`;      // (a grain finer than one step of colour: no bands in the sky)

export class Sun {
  // strength: share of light that the veil adds in the corner next to the sun
  constructor(world, strength = null) {
    const L = world.look, S = L.d.sun, t = (v) => ({ value: v }), c = L.sun, m = Math.max(c.r, c.g, c.b), P = [], M = [], I = []; this.world = world; this.dir = L.dir; this.k = 0; this.t = 0; this.gain = strength ?? (L.night ? 0 : 1.05 * L.glow); this.group = new THREE.Group(); this.group.name = 'Sun'; this.group.matrixAutoUpdate = false;
    for (let y = 0; y < NY; y++) for (let x = 0; x < NX; x++) { const n = P.length / 3, a = x / NX * 2 - 1, b = y / NY * 2 - 1, w = 2 / NX, h = 2 / NY; for (const [i, j] of [[0, 0], [1, 0], [1, 1], [0, 1]]) { P.push(a + i * w, b + j * h, 0); M.push(a + w / 2, b + h / 2); } I.push(n, n + 1, n + 2, n, n + 2, n + 3); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('mid', new THREE.Float32BufferAttribute(M, 2)); g.setIndex(I); this.u = { sd: t(this.dir), warm: t(new THREE.Vector3((c.r / m) ** 0.7, (c.g / m) ** 0.7, (c.b / m) ** 0.7)), k: t(new THREE.Vector4()) };
    // light is added the more the darker the picture is there (nothing can burn out), the edges are taken away
    this.veil = new THREE.Mesh(g, new THREE.ShaderMaterial({ vertexShader: VEIL_V, fragmentShader: VEIL_F, uniforms: this.u, transparent: true, depthTest: false, depthWrite: false, fog: false, toneMapped: false, blending: THREE.CustomBlending, blendSrc: THREE.OneMinusDstColorFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor })); this.veil.name = 'Veil'; this.veil.renderOrder = 90;
    // the disc: a hot core and a wide glow, on the sky only
    const r = (S.size ?? 1) * 0.0145; this.disc = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, fog: false, toneMapped: false, blending: THREE.CustomBlending, blendSrc: THREE.OneMinusDstColorFactor, blendDst: THREE.OneFactor, uniforms: { sd: t(this.dir), warm: this.u.warm, r: t(r) },
      vertexShader: `uniform vec3 sd; uniform float r; varying vec2 vQ; void main(){ vec3 s = mat3( viewMatrix ) * sd, a = normalize( cross( s, vec3( 0.0, 1.0, 0.0 ) ) ), b = cross( a, s ); vQ = position.xy * 12.0; vec4 p = projectionMatrix * vec4( s + ( a * vQ.x + b * vQ.y ) * r, 1.0 ); p.z = p.w * 0.99998; gl_Position = p; }`,
      fragmentShader: `varying vec2 vQ; uniform vec3 warm; void main(){ float q = length( vQ ), f = max( 1.0 - q / 12.0, 0.0 ), core = smoothstep( 1.15, 0.8, q ), glow = f * f * ( 0.10 + 0.55 / ( 1.0 + q * q * 0.35 ) ); gl_FragColor = vec4( mix( warm, vec3( 1.0 ), core ) * min( core + glow, 1.0 ), 1.0 ); }` })); this.disc.name = 'SunDisc'; this.disc.renderOrder = 51;
    for (const o of [this.veil, this.disc]) { o.frustumCulled = false; o.matrixAutoUpdate = false; this.group.add(o); } if (L.night) this.disc.visible = false;
  }
  update(dt, cam) {
    const w = this.world, d = this.dir, S = w.stage, e = cam.matrixWorld.elements, k = this.u.k.value, y = Math.max(d.y, 0.2), h = clamp(cam.position.y - w.H(cam.position.x), 0, 9); this.t += dt;
    // where the ray of sunlight that meets the camera would touch the trail: is there sun?
    const lit = this.gain ? w.sunAt(cam.position.x - d.x * h / y) : 0; this.k = dt > 0 ? damp(this.k, lit, 5, dt) : this.k; k.set(this.gain * this.k, S.q.post || S.quality === 'low' ? 0 : S.fx.vignette, cam.aspect * 0.75, this.t * 0.22); this.veil.visible = k.x + k.y > 0.004;
    if (!w.look.night) this.disc.visible = -(d.x * e[8] + d.y * e[9] + d.z * e[10]) > Math.cos(Math.atan(Math.tan(cam.fov * Math.PI / 360) * Math.hypot(1, cam.aspect)) + 0.2);      // (only when it can be in the picture)
  }
  dispose() { for (const o of [this.veil, this.disc]) { o.geometry.dispose(); o.material.dispose(); } }
}
