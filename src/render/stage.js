// Renderer, quality levels and the post-processing chain (HDR → bloom + sun shafts → grade → screen).
import * as THREE from 'three';
import { U } from './globals.js';
import { clamp, damp } from '../core/math.js';

export const QUALITY = {
  low:    { dpr: 1,    samples: 0, shadow: 1024, bloom: 4, shafts: false, grass: 0.35, trees: 0.6, aniso: 2, view: 0.75, tex: 512,  fxaa: true },
  medium: { dpr: 1.5,  samples: 2, shadow: 2048, bloom: 5, shafts: false, grass: 0.7,  trees: 0.85, aniso: 4, view: 0.9, tex: 1024, fxaa: false },
  high:   { dpr: 2,    samples: 4, shadow: 3072, bloom: 6, shafts: true,  grass: 1,    trees: 1,   aniso: 8, view: 1,   tex: 1024, fxaa: false },
};

const FSV = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }';
const pass = (fragmentShader, uniforms, extra = {}) => new THREE.ShaderMaterial({ vertexShader: FSV, fragmentShader, uniforms, depthTest: false, depthWrite: false, toneMapped: false, ...extra });
const T = (v = null) => ({ value: v });

export class Stage {
  constructor(canvas, quality = 'high') {
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, stencil: false, depth: true, powerPreference: 'high-performance' });
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap; r.toneMapping = THREE.NoToneMapping; r.info.autoReset = false; r.setClearColor(0x000000, 1);
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.1, 6000);
    this.quad = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3)).setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 0, 2, 0, 0, 2]), 2)));
    this.quad.frustumCulled = false; this.fs = new THREE.Scene(); this.fs.add(this.quad); this.fc = new THREE.OrthographicCamera();
    this.scale = 1; this.fps = 60; this.auto = true; this.slow = 0; this.settle = 0;
    this.fx = { exposure: 1, bloom: 0.55, shafts: 0.5, speed: 0, sat: 1.05, contrast: 1.06, lift: new THREE.Color(0, 0, 0), gain: new THREE.Color(1, 1, 1), vignette: 0.32, slowmo: 0, flash: 0, fade: 0, dim: 0, sunVisible: 1 };
    this._mats(); this.setQuality(quality);
  }

  _mats() {
    const S = this.fx;
    this.mPre = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 px; uniform float thr;
      vec3 s( vec2 o ){ vec3 c = min( texture2D( t, vUv + o * px ).rgb, vec3( 30.0 ) ); float l = max( c.r, max( c.g, c.b ) ); return c * smoothstep( thr, thr * 2.2, l ) / ( 1.0 + l * 0.12 ); }
      void main(){ gl_FragColor = vec4( ( s( vec2( -1.0, -1.0 ) ) + s( vec2( 1.0, -1.0 ) ) + s( vec2( -1.0, 1.0 ) ) + s( vec2( 1.0, 1.0 ) ) ) * 0.25, 1.0 ); }`, { t: T(), px: T(new THREE.Vector2()), thr: T(1.0) });
    this.mDown = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 px;
      void main(){ vec3 c = texture2D( t, vUv ).rgb * 4.0; for( int i = 0; i < 4; i++ ){ vec2 o = vec2( i < 2 ? -1.0 : 1.0, ( i == 0 || i == 2 ) ? -1.0 : 1.0 ); c += texture2D( t, vUv + o * px ).rgb * 2.0; c += texture2D( t, vUv + vec2( i < 2 ? o.x * 2.0 : 0.0, i < 2 ? 0.0 : o.y * 2.0 ) * px * ( i == 0 || i == 2 ? 1.0 : -1.0 ) ).rgb; } gl_FragColor = vec4( c / 16.0, 1.0 ); }`, { t: T(), px: T(new THREE.Vector2()) });
    this.mUp = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 px; uniform float k;
      void main(){ vec3 c = texture2D( t, vUv ).rgb * 4.0; c += ( texture2D( t, vUv + vec2( px.x, 0.0 ) ).rgb + texture2D( t, vUv - vec2( px.x, 0.0 ) ).rgb + texture2D( t, vUv + vec2( 0.0, px.y ) ).rgb + texture2D( t, vUv - vec2( 0.0, px.y ) ).rgb ) * 2.0;
      c += texture2D( t, vUv + px ).rgb + texture2D( t, vUv - px ).rgb + texture2D( t, vUv + vec2( px.x, -px.y ) ).rgb + texture2D( t, vUv + vec2( -px.x, px.y ) ).rgb; gl_FragColor = vec4( c / 16.0 * k, 1.0 ); }`, { t: T(), px: T(new THREE.Vector2()), k: T(1) }, { blending: THREE.AdditiveBlending, transparent: true });
    this.mShaft = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 sun; uniform float asp;
      void main(){ vec2 d = ( sun - vUv ) / 20.0 * 0.85; vec3 c = vec3( 0.0 ); vec2 p = vUv + d * fract( sin( dot( gl_FragCoord.xy, vec2( 12.9898, 78.233 ) ) ) * 43758.5453 ); float w = 1.0, s = 0.0;
      for( int i = 0; i < 20; i++ ){ c += texture2D( t, p ).rgb * w; s += w; w *= 0.94; p += d; } vec2 q = ( sun - vUv ) * vec2( asp, 1.0 ); gl_FragColor = vec4( c / s * exp( - dot( q, q ) * 1.6 ), 1.0 ); }`, { t: T(), sun: T(new THREE.Vector2()), asp: T(1) });
    this.mOut = pass(/* glsl */`varying vec2 vUv; uniform sampler2D t, b, sh; uniform float exposure, bloom, shafts, speed, sat, contrast, vig, slowmo, flash, fade, dim, time, asp; uniform vec3 lift, gain; uniform vec2 px;
      // AgX-like curve: keeps bright, saturated paint from clipping to flat colour
      vec3 agx( vec3 v ){
        const mat3 A = mat3( 0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104 );
        v = A * v; v = clamp( ( log2( max( v, 1e-10 ) ) + 12.47393 ) / 16.5, 0.0, 1.0 ); vec3 x2 = v * v, x4 = x2 * x2;
        return 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + 0.4298 * x2 + 0.1191 * v - 0.00232; }
      vec3 agxOut( vec3 v ){ const mat3 B = mat3( 1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116 ); return B * v; }
      float n( vec2 p ){ return fract( sin( dot( p, vec2( 12.9898, 78.233 ) ) + time ) * 43758.5453 ); }
      void main(){
        vec2 c = vUv - 0.5; float r2 = dot( c * vec2( asp * 0.75, 1.0 ), c * vec2( asp * 0.75, 1.0 ) ); vec3 col = texture2D( t, vUv ).rgb;
        if( speed > 0.01 ){ float k = speed * smoothstep( 0.05, 0.42, r2 ) * 0.045; if( k > 0.0004 ){ float j = n( gl_FragCoord.xy ) - 0.5; for( int i = 1; i < 7; i++ ) col += texture2D( t, vUv - c * k * ( float( i ) + j ) / 3.0 ).rgb; col /= 7.0; } }
        col += texture2D( b, vUv ).rgb * bloom; col += texture2D( sh, vUv ).rgb * shafts;
        col *= exposure * ( 1.0 - vig * smoothstep( 0.08, 0.62, r2 ) );
        // crisp filmic curve for contrast, blended with the softer one that protects bright paint
        vec3 soft = agxOut( agx( col ) ), f = col * 0.72; f = f * ( 2.51 * f + 0.03 ) / ( f * ( 2.43 * f + 0.59 ) + 0.14 ); f = pow( clamp( f, 0.0, 1.0 ), vec3( 0.4545 ) );
        float hot = smoothstep( 0.75, 3.0, max( col.r, max( col.g, col.b ) ) ); col = mix( f, soft, 0.25 + 0.45 * hot ); float l = dot( col, vec3( 0.2126, 0.7152, 0.0722 ) );
        col = pow( max( col * gain + lift, 0.0 ), vec3( contrast ) ); col = mix( vec3( l ), col, sat * ( 1.0 - 0.35 * slowmo ) ); col = mix( col, vec3( 1.0 ), flash ); col *= 1.0 - dim; col += ( n( gl_FragCoord.xy ) - 0.5 ) * 0.012; col = mix( col, vec3( 0.0 ), fade );
        gl_FragColor = vec4( clamp( col, 0.0, 1.0 ), 1.0 );
      }`, { t: T(), b: T(), sh: T(), px: T(new THREE.Vector2()), exposure: T(1), bloom: T(0), shafts: T(0), speed: T(0), sat: T(1), contrast: T(1), vig: T(0), slowmo: T(0), flash: T(0), fade: T(0), dim: T(0), time: T(0), asp: T(1), lift: T(S.lift), gain: T(S.gain) });
    this.mFxaa = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 px; float L( vec3 c ){ return dot( c, vec3( 0.299, 0.587, 0.114 ) ); }
      void main(){ vec3 m = texture2D( t, vUv ).rgb; float nw = L( texture2D( t, vUv + vec2( -1.0, -1.0 ) * px ).rgb ), ne = L( texture2D( t, vUv + vec2( 1.0, -1.0 ) * px ).rgb ), sw = L( texture2D( t, vUv + vec2( -1.0, 1.0 ) * px ).rgb ), se = L( texture2D( t, vUv + vec2( 1.0 ) * px ).rgb ), M = L( m );
      float mn = min( M, min( min( nw, ne ), min( sw, se ) ) ), mx = max( M, max( max( nw, ne ), max( sw, se ) ) ); if( mx - mn < 0.05 ){ gl_FragColor = vec4( m, 1.0 ); return; }
      vec2 d = vec2( - ( ( nw + ne ) - ( sw + se ) ), ( nw + sw ) - ( ne + se ) ); float rd = max( ( nw + ne + sw + se ) * 0.03125, 0.0078 ); d = clamp( d / ( min( abs( d.x ), abs( d.y ) ) + rd ), -8.0, 8.0 ) * px;
      vec3 a = 0.5 * ( texture2D( t, vUv - d / 6.0 ).rgb + texture2D( t, vUv + d / 6.0 ).rgb ), b = a * 0.5 + 0.25 * ( texture2D( t, vUv - d * 0.5 ).rgb + texture2D( t, vUv + d * 0.5 ).rgb ); float lb = L( b ); gl_FragColor = vec4( lb < mn || lb > mx ? a : b, 1.0 ); }`, { t: T(), px: T(new THREE.Vector2()) });
  }

  setQuality(q) { this.quality = QUALITY[q] ? q : 'high'; this.q = QUALITY[this.quality]; this.scale = 1; this.resize(true); }

  resize(force) {
    const c = this.renderer.domElement, w = c.clientWidth || innerWidth, h = c.clientHeight || innerHeight, dpr = Math.min(devicePixelRatio || 1, this.q.dpr) * this.scale;
    const W = Math.max(2, Math.round(w * dpr)), H = Math.max(2, Math.round(h * dpr)); if (!force && W === this.W && H === this.H) return;
    this.W = W; this.H = H; this.cssW = w; this.cssH = h; this.renderer.setPixelRatio(1); this.renderer.setSize(W, H, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    for (const t of [this.rt, ...(this.mips || []), this.rtS, this.rtF]) t?.dispose();
    const o = { type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, generateMipmaps: false };
    this.rt = new THREE.WebGLRenderTarget(W, H, { ...o, depthBuffer: true, samples: this.q.samples }); this.mips = [];
    for (let i = 0, a = W, b = H; i < this.q.bloom; i++) { a = Math.max(2, a >> 1); b = Math.max(2, b >> 1); this.mips.push(new THREE.WebGLRenderTarget(a, b, o)); }
    this.rtS = new THREE.WebGLRenderTarget(Math.max(2, W >> 2), Math.max(2, H >> 2), o); this.rtF = this.q.fxaa ? new THREE.WebGLRenderTarget(W, H, { ...o, type: THREE.UnsignedByteType }) : null;
  }

  _run(m, target) { this.quad.material = m; const r = this.renderer; r.setRenderTarget(target); r.render(this.fs, this.fc); }

  render(scene, dt = 0.016, sunDir = null) {
    const r = this.renderer, F = this.fx, M = this.mips; r.info.reset(); this.resize();
    r.setRenderTarget(this.rt); r.clear(); r.render(scene, this.camera);
    this.drawInfo = { calls: r.info.render.calls, tris: r.info.render.triangles };
    // bloom
    this.mPre.uniforms.t.value = this.rt.texture; this.mPre.uniforms.px.value.set(1 / this.W, 1 / this.H); this._run(this.mPre, M[0]);
    for (let i = 1; i < M.length; i++) { this.mDown.uniforms.t.value = M[i - 1].texture; this.mDown.uniforms.px.value.set(1 / M[i - 1].width, 1 / M[i - 1].height); this._run(this.mDown, M[i]); }
    const auto = r.autoClear;
    // sun shafts from the first bloom level (only the bright sky survives the threshold)
    let sh = 0; const s = this._sun || (this._sun = new THREE.Vector3());
    if (this.q.shafts && sunDir && F.shafts > 0) { s.copy(sunDir).multiplyScalar(1000).add(this.camera.position).project(this.camera); const on = sunDir.dot(this._fwd || (this._fwd = new THREE.Vector3()).set(0, 0, 0)) || 1; void on; const f = this.camera.getWorldDirection(this._fwd); const vis = clamp((sunDir.dot(f) - 0.2) / 0.4, 0, 1); if (vis > 0) { sh = F.shafts * vis; this.mShaft.uniforms.t.value = M[Math.min(1, M.length - 1)].texture; this.mShaft.uniforms.sun.value.set(s.x * 0.5 + 0.5, s.y * 0.5 + 0.5); this.mShaft.uniforms.asp.value = this.W / this.H; this._run(this.mShaft, this.rtS); } }
    r.autoClear = false;
    for (let i = M.length - 1; i > 0; i--) { this.mUp.uniforms.t.value = M[i].texture; this.mUp.uniforms.px.value.set(1 / M[i].width, 1 / M[i].height); this.mUp.uniforms.k.value = 0.85; this._run(this.mUp, M[i - 1]); }
    r.autoClear = auto;
    const u = this.mOut.uniforms; u.t.value = this.rt.texture; u.b.value = M[0].texture; u.sh.value = this.rtS.texture; u.px.value.set(1 / this.W, 1 / this.H); u.exposure.value = F.exposure; u.bloom.value = F.bloom * 0.35; u.shafts.value = sh; u.speed.value = F.speed; u.sat.value = F.sat; u.contrast.value = F.contrast; u.vig.value = F.vignette; u.slowmo.value = F.slowmo; u.flash.value = F.flash; u.fade.value = F.fade; u.dim.value = F.dim; u.time.value = U.uTime.value % 10; u.asp.value = this.W / this.H;
    if (this.rtF) { this._run(this.mOut, this.rtF); this.mFxaa.uniforms.t.value = this.rtF.texture; this.mFxaa.uniforms.px.value.set(1 / this.W, 1 / this.H); this._run(this.mFxaa, null); } else this._run(this.mOut, null);
    this._adapt(dt);
  }

  // Dynamic resolution: lowers the picture size when frames take too long, raises it again carefully. When even the smallest
  // size is too slow, onSlow() is asked for a lower quality level. A frame rate that does not react at all is a display or
  // battery limit: then the sharp picture comes back and stays.
  _adapt(dt) {
    if (!this.auto || dt <= 0) return; const A = this.ad || (this.ad = { wait: 1.5, sum: 0, n: 0, last: 0, useless: 0, ups: 0, calm: 0 }); if (dt > 0.2 || document.hidden) { A.wait = 1; A.sum = A.n = 0; return; }
    if (A.wait > 0) { A.wait -= dt; return; } A.sum += dt; A.n++; if (A.sum < 1.5) return; const ms = A.sum / A.n * 1000; A.sum = A.n = 0; this.ms = ms; if (A.capped) return;
    if (ms > 20.5) {
      A.calm = 0; A.useless = A.last && ms > A.last * 0.95 ? A.useless + 1 : 0; A.last = ms; if (A.useless >= 3 && ms < 36) { A.capped = true; this.scale = A.keep || 1; this.resize(true); return; }
      if (!A.keep) A.keep = this.scale; if (this.scale > 0.56) { this.scale = Math.max(0.55, this.scale * (ms > 30 ? 0.78 : 0.88)); this.resize(true); } else if (this.onSlow?.()) { this.scale = 0.8; A.keep = 0; A.last = 0; this.resize(true); } A.wait = 0.5; A.fail = true;
    } else if (ms < 17.4 && this.scale < 1 && A.ups < 3 && (A.calm += 1.5) > (A.fail ? 12 : 5)) { A.calm = 0; A.ups++; A.last = 0; A.keep = 0; this.scale = Math.min(1, this.scale + 0.1); this.resize(true); A.wait = 0.5; }
  }
  // Milliseconds for one picture of the given scene, waiting for the graphics chip to finish
  measure(scene, sunDir, n = 3) { const g = this.renderer.getContext(), px = new Uint8Array(4), a = this.auto; this.auto = false; const go = () => { this.render(scene, 0, sunDir); g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, px); }; go(); go(); const t = performance.now(); for (let i = 0; i < n; i++) go(); this.auto = a; return (performance.now() - t) / n; }
}
