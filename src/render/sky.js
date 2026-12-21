// Sky dome, sun and image-based lighting. The panorama (assets/sky/<id>.webp) covers the part of the sky the camera can
// see: azimuth measured from -Z towards +X, elevation from the horizon. Sun disc, glow and stars are added in HDR.
import * as THREE from 'three';
import { U } from './globals.js';
import { DEG } from '../core/math.js';

const VS = 'varying vec3 vDir; void main(){ vDir = position; vec4 p = projectionMatrix * vec4( mat3( modelViewMatrix ) * position, 1.0 ); gl_Position = p.xyww; gl_Position.z = p.w * 0.99999; }';
const FS = /* glsl */`
varying vec3 vDir; uniform sampler2D tSky; uniform float has, mirror, gain, disc, stars, uTime, ground; uniform vec4 area; uniform vec3 top, mid, low, below, sunDir, sunCol; uniform vec4 sunP;
float h3( vec3 p ){ p = fract( p * 0.3183099 + 0.1 ); p *= 17.0; return fract( p.x * p.y * p.z * ( p.x + p.y + p.z ) ); }
float h21( vec2 p ){ return fract( sin( dot( p, vec2( 127.1, 311.7 ) ) ) * 43758.5453 ); }
float vn( vec2 p ){ vec2 i = floor( p ), f = fract( p ); f = f * f * ( 3.0 - 2.0 * f ); return mix( mix( h21( i ), h21( i + vec2( 1, 0 ) ), f.x ), mix( h21( i + vec2( 0, 1 ) ), h21( i + 1.0 ), f.x ), f.y ); }
float fb( vec2 p ){ float a = 0.5, s = 0.0; for( int i = 0; i < 5; i++ ){ s += a * vn( p ); p = p * 2.03 + 7.1; a *= 0.5; } return s; }
void main(){
  vec3 d = normalize( vDir ); float el = asin( clamp( d.y, -1.0, 1.0 ) ), az = atan( d.x, - d.z ), e = max( d.y, 0.0 );
  vec3 c = mix( low, mid, smoothstep( 0.0, 0.30, e ) ); c = mix( c, top, smoothstep( 0.18, 0.95, e ) );
  float s = max( dot( d, sunDir ), 0.0 );
  if( has > 0.5 ){
    if( mirror > 0.5 ){ float w = area.y - area.x, q = mod( az - area.x, 2.0 * w ); az = area.x + ( q > w ? 2.0 * w - q : q ); }
    vec2 uv = vec2( ( az - area.x ) / ( area.y - area.x ), ( el - area.z ) / ( area.w - area.z ) );
    vec3 t = textureLod( tSky, clamp( uv, 0.001, 0.999 ), 0.0 ).rgb; t = t * ( 1.0 + 0.9 * smoothstep( 0.75, 1.0, max( t.r, max( t.g, t.b ) ) ) );
    float in1 = smoothstep( -0.01, 0.02, uv.x ) * smoothstep( 1.01, 0.98, uv.x ) * smoothstep( 1.0, 0.93, uv.y ); c = mix( c, t, mirror > 0.5 ? smoothstep( 1.0, 0.93, uv.y ) : in1 );
  } else { vec2 q = d.xz / ( e + 0.12 ); float k = smoothstep( 0.52, 0.78, fb( q * 1.3 + 3.0 ) ) * smoothstep( 0.02, 0.2, e ); c = mix( c, mix( vec3( 1.0 ), sunCol, 0.35 ) * ( 0.85 + 0.6 * pow( s, 6.0 ) ), k * 0.65 ); }
  c = mix( c, below, smoothstep( 0.0, -0.10, d.y ) * ground ); c *= gain;
  c += sunCol * ( pow( s, sunP.y ) * sunP.x + pow( s, 6.0 ) * sunP.x * 0.12 ) * smoothstep( -0.12, 0.05, d.y );
  c += sunCol * smoothstep( cos( sunP.z * 1.25 ), cos( sunP.z * 0.8 ), s ) * sunP.w * disc;
  if( stars > 0.0 && d.y > 0.0 ){ vec3 q = d * 190.0, i = floor( q ); float r = h3( i ); if( r > 0.9965 ){ vec3 f = fract( q ) - 0.5; float tw = 0.7 + 0.3 * sin( uTime * ( 2.0 + r * 900.0 ) + r * 6000.0 ); c += vec3( 0.9, 0.95, 1.0 ) * stars * tw * smoothstep( 0.32, 0.0, length( f ) ) * smoothstep( 0.05, 0.4, d.y ) * ( 0.4 + 260.0 * ( r - 0.9965 ) ); } }
  gl_FragColor = vec4( c, 1.0 );
}`;

export class Sky {
  constructor(stage, def, sunDir, sunCol) {
    this.stage = stage; this.def = def; const c = (v, d) => ({ value: new THREE.Color(v ?? d) }), A = def.area || [-100, 100, -10, 80];
    this.u = { tSky: { value: null }, has: { value: 0 }, mirror: { value: 0 }, gain: { value: def.gain ?? 1 }, disc: { value: 1 }, ground: { value: 1 }, stars: { value: def.stars || 0 }, uTime: U.uTime, area: { value: new THREE.Vector4(...A.map((v) => v * DEG)) },
      top: c(def.top, '#2a63b8'), mid: c(def.mid, '#6ea6e0'), low: c(def.low, '#cfe0ee'), below: c(def.below, '#8a94a0'), sunDir: { value: sunDir }, sunCol: { value: new THREE.Color(sunCol) }, sunP: { value: new THREE.Vector4(def.glow ?? 0.35, def.glowExp ?? 90, (def.sunSize ?? 1.1) * DEG, def.discGain ?? 28) } };
    this.mat = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, uniforms: this.u, side: THREE.BackSide, depthWrite: false, depthTest: true, fog: false, toneMapped: false });
    this.mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), this.mat); this.mesh.frustumCulled = false; this.mesh.renderOrder = -100; this.mesh.name = 'Sky';
  }
  async load(base = 'assets/sky/') {
    if (!this.def.image) return;
    const t = await new Promise((ok) => new THREE.TextureLoader().load(base + this.def.image, ok, undefined, () => ok(null))); if (!t) return;
    t.colorSpace = THREE.SRGBColorSpace; t.generateMipmaps = false; t.minFilter = THREE.LinearFilter; t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; this.u.tSky.value = t; this.u.has.value = 1;
  }
  // Renders the dome into a prefiltered environment map
  bakeEnv(intensity = 1) {
    const g = new THREE.PMREMGenerator(this.stage.renderer), s = new THREE.Scene(), m = this.mat.clone(); m.uniforms = { ...this.u, mirror: { value: 1 }, disc: { value: 0 }, stars: { value: 0 } }; const o = new THREE.Mesh(this.mesh.geometry, m); o.frustumCulled = false; s.add(o);
    this.env?.dispose(); this.env = g.fromScene(s, 0.03, 0.1, 100, { size: 128 }); g.dispose(); m.dispose(); void intensity; return this.env.texture;
  }
  dispose() { this.env?.dispose(); this.u.tSky.value?.dispose(); this.mat.dispose(); this.mesh.geometry.dispose(); }
}

// Far scenery: pre-rendered pictures with alpha on big cards that slide past slowly, tinted by the same fog as the rest.
// layer: { image, dist, width, height, y, follow, followY, haze, gain, tile }
export class Backdrop {
  constructor(layers = [], base = 'assets/backdrop/') {
    this.group = new THREE.Group(); this.group.name = 'Backdrop'; this.layers = [];
    layers.forEach((d, i) => {
      const u = { map: { value: null }, haze: { value: d.haze ?? 0.4 }, hazeLow: { value: d.hazeLow ?? 0.35 }, gain: { value: d.gain ?? 1 }, rep: { value: new THREE.Vector2(1, 0) }, fogColor: { value: new THREE.Color() }, tint: { value: new THREE.Color(d.tint || '#ffffff') }, glow: { value: d.glow || 0 } };
      const m = new THREE.ShaderMaterial({
        uniforms: Object.assign(u, { uFogSun: U.uFogSun, uFogSunCol: U.uFogSunCol, uFogQ: U.uFogQ }), transparent: true, depthWrite: false, fog: false, toneMapped: false, side: THREE.DoubleSide,
        vertexShader: 'varying vec2 vUv; varying vec3 vV; uniform vec2 rep; void main(){ vUv = uv; vec4 w = modelMatrix * vec4( position, 1.0 ); vV = w.xyz - cameraPosition; gl_Position = projectionMatrix * viewMatrix * w; }',
        fragmentShader: `varying vec2 vUv; varying vec3 vV; uniform sampler2D map; uniform float haze, hazeLow, gain, glow; uniform vec2 rep; uniform vec3 fogColor, tint, uFogSun, uFogSunCol; uniform vec4 uFogQ;
          void main(){ vec4 t = texture2D( map, vec2( vUv.x * rep.x + rep.y, vUv.y ) ); if( t.a < 0.004 ) discard; vec3 c = t.rgb * tint * gain; c += t.rgb * t.rgb * glow; float s = max( dot( normalize( vV ), uFogSun ), 0.0 );
          vec3 f = mix( fogColor, uFogSunCol, pow( s, uFogQ.x ) * uFogQ.y ); float k = clamp( haze + hazeLow * pow( 1.0 - vUv.y, 2.0 ), 0.0, 1.0 ); gl_FragColor = vec4( mix( c, f, k ), t.a ); }`,
      });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).translate(0, 0.5, 0), m); mesh.frustumCulled = false; mesh.renderOrder = -90 + i; mesh.visible = false; this.group.add(mesh); const L = { d, mesh, u, ready: false }; this.layers.push(L);
      L.load = new Promise((ok) => new THREE.TextureLoader().load(base + d.image, (t) => { t.colorSpace = THREE.SRGBColorSpace; t.wrapS = d.tile ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping; t.anisotropy = 4; u.map.value = t; L.aspect = t.image.width / t.image.height; L.ready = mesh.visible = true; ok(true); }, undefined, () => ok(false)));
    });
  }
  ready() { return Promise.all(this.layers.map((l) => l.load)); }
  // refY: reference height of the scenery (the layers sink and rise a little as the rider descends)
  update(cam, fogColor, refY) {
    for (const { d, mesh, u, aspect } of this.layers) {
      if (!mesh.visible) continue; const h = d.height, w = d.width || h * aspect, W = d.tile ? w * (d.repeat || 4) : w, f = d.follow ?? 0.97, fy = d.followY ?? 0.97;
      mesh.scale.set(W, h, 1); const x = cam.x + (d.x || 0) + d.dist * 0.36;                               // the camera looks slightly ahead
      if (d.tile) { u.rep.value.set(W / w, ((cam.x * (1 - f)) / w) % 1); mesh.position.x = x; } else mesh.position.x = cam.x * f + (d.x || 0) + d.dist * 0.36;
      mesh.position.y = cam.y * fy + refY * (1 - fy) + (d.y || 0); mesh.position.z = cam.z - d.dist; u.fogColor.value.copy(fogColor);
    }
  }
  dispose() { for (const { mesh, u } of this.layers) { u.map.value?.dispose(); mesh.material.dispose(); mesh.geometry.dispose(); } }
}

// Procedural light patterns: 'leaves' (sun flecks), 'clouds' (big soft shadows)
export function makeCookie(kind, size = 512) {
  const c = document.createElement('canvas'); c.width = c.height = size; const g = c.getContext('2d'); let s = 7; const r = () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
  const layer = (ch, n, r0, r1, a, dark) => { g.globalCompositeOperation = 'lighter'; for (let i = 0; i < n; i++) { const x = r() * size, y = r() * size, q = (r0 + (r1 - r0) * r() * r()) * size, al = a * (0.4 + 0.6 * r()); for (const ox of [-size, 0, size]) for (const oy of [-size, 0, size]) { if (x + ox < -q || x + ox > size + q || y + oy < -q || y + oy > size + q) continue; const gr = g.createRadialGradient(x + ox, y + oy, 0, x + ox, y + oy, q); const col = ch === 'r' ? '255,0,0' : '0,255,0'; gr.addColorStop(0, `rgba(${col},${al})`); gr.addColorStop(dark ? 0.5 : 0.72, `rgba(${col},${al * 0.75})`); gr.addColorStop(1, `rgba(${col},0)`); g.fillStyle = gr; g.beginPath(); g.ellipse(x + ox, y + oy, q, q * (0.6 + 0.4 * r()), r() * 6, 0, 7); g.fill(); } } };
  g.fillStyle = '#000'; g.fillRect(0, 0, size, size);
  if (kind === 'clouds') { layer('r', 26, 0.10, 0.34, 0.5, true); layer('g', 40, 0.06, 0.24, 0.45, true); } else { layer('r', 420, 0.008, 0.06, 0.55); layer('r', 60, 0.05, 0.16, 0.22); layer('g', 300, 0.01, 0.07, 0.5); layer('g', 40, 0.06, 0.2, 0.25); }
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.NoColorSpace; t.anisotropy = 4; return t;
}
