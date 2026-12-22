// Renderer and quality levels. Phones draw straight to the screen (one pass, the graphics chip smooths the edges by itself); strong
// machines add glow, sun shafts and speed blur. All colours are finished display colours (see globals.js).
import * as THREE from 'three';
import { U } from './globals.js';
import { Pictures } from './pictures.js';
import { clamp } from '../core/math.js';

// px: most pixels of a picture (phones: every pixel of their screen, up to 1440 x 3120) · easy: down to this size a smaller picture comes before a lower level · least: smallest
// picture · dpr: most device pixels per CSS pixel · post: glow and blur · lod: how much decoration · grass, trees: share of the small plants and of
// the trees away from the trail · pics: longest side of the pictures [packed (render/pictures.js), where the device cannot pack]
export const QUALITY = {
  low:    { px: 1.30e6, easy: 0.62e6, least: 0.19e6, dpr: 2, shadow: 512,  soft: false, a2c: true, post: false, bloom: 0, aniso: 2, lod: 0.5, tex: 512,  grass: 0.5, trees: 0.7, samples: 4, pics: { hero: [1024, 512], near: [2048, 1024], kit: [4096, 1024], tile: [1024, 512], strip: [2048, 2048], sky: [2048, 2048], far: [2048, 1024] } },
  medium: { px: 4.50e6, easy: 1.10e6, least: 0.55e6, dpr: 4, shadow: 1024, soft: true,  a2c: true, post: false, bloom: 0, aniso: 8, lod: 0.8, tex: 1024, grass: 0.8, trees: 1, samples: 4, pics: { hero: [4096, 1024], near: [4096, 2048], kit: [4096, 1024], strip: [4096, 2048] } },
  high:   { px: 4.20e6, easy: 4.20e6, least: 1.27e6, dpr: 2, shadow: 1024, soft: true,  a2c: true, post: true,  bloom: 5, aniso: 8, lod: 1,   tex: 1024, grass: 1, trees: 1, samples: 4 },
};

const FSV = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }';
const pass = (fragmentShader, uniforms, extra = {}) => new THREE.ShaderMaterial({ vertexShader: FSV, fragmentShader, uniforms, depthTest: false, depthWrite: false, toneMapped: false, fog: false, ...extra });
const T = (v = null) => ({ value: v });

export class Stage {
  constructor(canvas, quality = 'high') {
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, stencil: false, depth: true, powerPreference: 'high-performance' });
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap; r.toneMapping = THREE.NoToneMapping; r.info.autoReset = false; r.setClearColor(0x000000, 1); r.setPixelRatio(1);
    this.pics = new Pictures(r); this.camera = new THREE.PerspectiveCamera(40, 1, 0.3, 6000); this.stale = true; addEventListener('resize', () => { this.stale = true; }); if (globalThis.ResizeObserver) new ResizeObserver(() => { this.stale = true; }).observe(canvas);
    this.quad = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3)).setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 0, 2, 0, 0, 2]), 2)));
    this.quad.frustumCulled = false; this.fs = new THREE.Scene(); this.fs.add(this.quad); this.fc = new THREE.OrthographicCamera();
    this.scale = 1; this.auto = true;
    this.fx = { bloom: 0.5, threshold: 0.86, shafts: 0, speed: 0, sat: 1, contrast: 1, vignette: 0.22, slowmo: 0, flash: 0, fade: 0, dim: 0 };
    this._mats(); this.setQuality(quality);
  }

  _mats() {
    this.mPre = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 px; uniform float thr;
      vec3 s( vec2 o ){ vec3 c = texture2D( t, vUv + o * px ).rgb; float l = max( c.r, max( c.g, c.b ) ); return c * c * smoothstep( thr, 1.0, l ); }
      void main(){ gl_FragColor = vec4( ( s( vec2( -1.0, -1.0 ) ) + s( vec2( 1.0, -1.0 ) ) + s( vec2( -1.0, 1.0 ) ) + s( vec2( 1.0, 1.0 ) ) ) * 0.25, 1.0 ); }`, { t: T(), px: T(new THREE.Vector2()), thr: T(0.86) });
    this.mDown = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 px;
      void main(){ vec3 c = texture2D( t, vUv ).rgb * 4.0; for( int i = 0; i < 4; i++ ){ vec2 o = vec2( i < 2 ? -1.0 : 1.0, ( i == 0 || i == 2 ) ? -1.0 : 1.0 ); c += texture2D( t, vUv + o * px ).rgb * 2.0; c += texture2D( t, vUv + vec2( i < 2 ? o.x * 2.0 : 0.0, i < 2 ? 0.0 : o.y * 2.0 ) * px * ( i == 0 || i == 2 ? 1.0 : -1.0 ) ).rgb; } gl_FragColor = vec4( c / 16.0, 1.0 ); }`, { t: T(), px: T(new THREE.Vector2()) });
    this.mUp = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 px; uniform float k;
      void main(){ vec3 c = texture2D( t, vUv ).rgb * 4.0; c += ( texture2D( t, vUv + vec2( px.x, 0.0 ) ).rgb + texture2D( t, vUv - vec2( px.x, 0.0 ) ).rgb + texture2D( t, vUv + vec2( 0.0, px.y ) ).rgb + texture2D( t, vUv - vec2( 0.0, px.y ) ).rgb ) * 2.0;
      c += texture2D( t, vUv + px ).rgb + texture2D( t, vUv - px ).rgb + texture2D( t, vUv + vec2( px.x, -px.y ) ).rgb + texture2D( t, vUv + vec2( -px.x, px.y ) ).rgb; gl_FragColor = vec4( c / 16.0 * k, 1.0 ); }`, { t: T(), px: T(new THREE.Vector2()), k: T(1) }, { blending: THREE.AdditiveBlending, transparent: true });
    this.mShaft = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 sun; uniform float asp;
      void main(){ vec2 d = ( sun - vUv ) / 20.0 * 0.85; vec3 c = vec3( 0.0 ); vec2 p = vUv + d * fract( sin( dot( gl_FragCoord.xy, vec2( 12.9898, 78.233 ) ) ) * 43758.5453 ); float w = 1.0, s = 0.0;
      for( int i = 0; i < 20; i++ ){ c += texture2D( t, p ).rgb * w; s += w; w *= 0.94; p += d; } vec2 q = ( sun - vUv ) * vec2( asp, 1.0 ); gl_FragColor = vec4( c / s * exp( - dot( q, q ) * 1.6 ), 1.0 ); }`, { t: T(), sun: T(new THREE.Vector2()), asp: T(1) });
    this.mOut = pass(/* glsl */`varying vec2 vUv; uniform sampler2D t, b, sh; uniform float bloom, shafts, speed, sat, contrast, vig, slowmo, flash, fade, dim, time, asp;
      float n( vec2 p ){ return fract( sin( dot( p, vec2( 12.9898, 78.233 ) ) + time ) * 43758.5453 ); }
      void main(){
        vec2 c = vUv - 0.5; float r2 = dot( c * vec2( asp * 0.75, 1.0 ), c * vec2( asp * 0.75, 1.0 ) ); vec3 col = texture2D( t, vUv ).rgb;
        if( speed > 0.01 ){ float k = speed * smoothstep( 0.05, 0.42, r2 ) * 0.045; if( k > 0.0004 ){ float j = n( gl_FragCoord.xy ) - 0.5; for( int i = 1; i < 7; i++ ) col += texture2D( t, vUv - c * k * ( float( i ) + j ) / 3.0 ).rgb; col /= 7.0; } }
        vec3 g = texture2D( b, vUv ).rgb * bloom + texture2D( sh, vUv ).rgb * shafts; col = col + g * ( 1.0 - col * 0.7 );
        col *= 1.0 - vig * smoothstep( 0.10, 0.62, r2 ); float l = dot( col, vec3( 0.2126, 0.7152, 0.0722 ) ); col = mix( vec3( l ), col, sat * ( 1.0 - 0.35 * slowmo ) ); col = ( col - 0.42 ) * contrast + 0.42;
        col = mix( col, vec3( 1.0 ), flash ) * ( 1.0 - dim ); col += ( n( gl_FragCoord.xy ) - 0.5 ) * 0.008; gl_FragColor = vec4( clamp( mix( col, vec3( 0.0 ), fade ), 0.0, 1.0 ), 1.0 );
      }`, { t: T(), b: T(), sh: T(), bloom: T(0), shafts: T(0), speed: T(0), sat: T(1), contrast: T(1), vig: T(0), slowmo: T(0), flash: T(0), fade: T(0), dim: T(0), time: T(0), asp: T(1) });
    // the same overlays for direct drawing: one blended layer, left out when there is nothing to show
    this.mVeil = pass(`varying vec2 vUv; uniform float vig, flash, dark, asp; void main(){ vec2 c = ( vUv - 0.5 ) * vec2( asp * 0.75, 1.0 ); float k = ( 1.0 - vig * smoothstep( 0.10, 0.62, dot( c, c ) ) ) * ( 1.0 - flash ) * dark; gl_FragColor = vec4( vec3( flash * dark ), 1.0 - k ); }`, { vig: T(0), flash: T(0), dark: T(1), asp: T(1) }, { transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor });
  }

  setQuality(q) { this.quality = QUALITY[q] ? q : 'high'; this.q = QUALITY[this.quality]; this.scale = 1; this.resize(true); }

  resize(force) {
    this.stale = false; this.was = this.scale; const R = this.renderer.domElement.getBoundingClientRect(), w = R.width || innerWidth, h = R.height || innerHeight, q = this.q, own = Math.min(devicePixelRatio || 1, q.dpr, Math.sqrt(q.px / Math.max(1, w * h))), dpr = own * this.scale; this.full = Math.max(1, w * h * own * own);
    const W = Math.max(2, Math.round(w * dpr)), H = Math.max(2, Math.round(h * dpr)); if (!force && W === this.W && H === this.H) return;
    this.W = W; this.H = H; this.cssW = w; this.cssH = h; this.renderer.setSize(W, H, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    for (const t of [this.rt, ...(this.mips || []), this.rtS]) t?.dispose(); this.rt = this.rtS = null; this.mips = []; if (!q.post) return;
    const o = { type: THREE.UnsignedByteType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, generateMipmaps: false };
    this.rt = new THREE.WebGLRenderTarget(W, H, { ...o, depthBuffer: true, samples: q.samples });
    for (let i = 0, a = W, b = H; i < q.bloom; i++) { a = Math.max(2, a >> 1); b = Math.max(2, b >> 1); this.mips.push(new THREE.WebGLRenderTarget(a, b, o)); }
    this.rtS = new THREE.WebGLRenderTarget(Math.max(2, W >> 2), Math.max(2, H >> 2), o);
  }

  // The scale at which a picture has n pixels
  at(n) { return clamp(Math.sqrt(n / this.full), 0.25, 1); }
  _run(m, target) { this.quad.material = m; const r = this.renderer; r.setRenderTarget(target); r.render(this.fs, this.fc); }

  render(scene, dt = 0.016, sunDir = null) {
    const r = this.renderer, F = this.fx, M = this.mips, auto = r.autoClear, asp = this.W / this.H; r.info.reset(); if (this.stale || this.scale !== this.was) this.resize(); r.setRenderTarget(this.rt); r.clear(); r.render(scene, this.camera); this.drawInfo = { calls: r.info.render.calls, tris: r.info.render.triangles };
    if (!this.rt) {
      if (F.flash > 0.004 || F.fade > 0.004 || F.dim > 0.004 || (F.vignette > 0 && this.quality !== 'low')) { const u = this.mVeil.uniforms; u.vig.value = this.quality === 'low' ? 0 : F.vignette; u.flash.value = F.flash; u.dark.value = (1 - F.dim) * (1 - F.fade); u.asp.value = asp; r.autoClear = false; this._run(this.mVeil, null); r.autoClear = auto; }
      this._adapt(dt); return;
    }
    this.mPre.uniforms.t.value = this.rt.texture; this.mPre.uniforms.px.value.set(1 / this.W, 1 / this.H); this.mPre.uniforms.thr.value = F.threshold; this._run(this.mPre, M[0]);
    for (let i = 1; i < M.length; i++) { this.mDown.uniforms.t.value = M[i - 1].texture; this.mDown.uniforms.px.value.set(1 / M[i - 1].width, 1 / M[i - 1].height); this._run(this.mDown, M[i]); }
    let sh = 0; const s = this._sun || (this._sun = new THREE.Vector3()), f = this._fwd || (this._fwd = new THREE.Vector3());
    if (sunDir && F.shafts > 0) { s.copy(sunDir).multiplyScalar(1000).add(this.camera.position).project(this.camera); this.camera.getWorldDirection(f); const vis = clamp((sunDir.dot(f) - 0.2) / 0.4, 0, 1); if (vis > 0) { sh = F.shafts * vis; const u = this.mShaft.uniforms; u.t.value = M[Math.min(1, M.length - 1)].texture; u.sun.value.set(s.x * 0.5 + 0.5, s.y * 0.5 + 0.5); u.asp.value = asp; this._run(this.mShaft, this.rtS); } }
    r.autoClear = false; for (let i = M.length - 1; i > 0; i--) { this.mUp.uniforms.t.value = M[i].texture; this.mUp.uniforms.px.value.set(1 / M[i].width, 1 / M[i].height); this.mUp.uniforms.k.value = 0.9; this._run(this.mUp, M[i - 1]); } r.autoClear = auto;
    const u = this.mOut.uniforms; u.t.value = this.rt.texture; u.b.value = M[0].texture; u.sh.value = this.rtS.texture; u.bloom.value = F.bloom * 0.5; u.shafts.value = sh; u.speed.value = F.speed; u.sat.value = F.sat; u.contrast.value = F.contrast; u.vig.value = F.vignette; u.slowmo.value = F.slowmo; u.flash.value = F.flash; u.fade.value = F.fade; u.dim.value = F.dim; u.time.value = U.uTime.value % 10; u.asp.value = asp; this._run(this.mOut, null);
    this._adapt(dt);
  }
  // Brings pictures of one kind (see QUALITY.pics) to the graphics chip, in the size and format that fits the quality level. near: rider and bike fill the screen (garage)
  put(kind, what, opt) { const q = this.q, packs = this.pics.ready(), m = this.pics.soft ? null : q.pics?.[kind === 'hero' && this.near ? 'near' : kind]; return this.pics.put(what, { max: m?.[packs ? 0 : 1] ?? 4096, plain: !packs, ...opt }); }
  // Shaders of everything below o, a few at a time so that the loading bar keeps moving; the driver may build them on other cores meanwhile. on(share), stop() → true: a newer map is loading
  async compile(o, scene, { on, stop = () => false } = {}) {
    const r = this.renderer, seen = new Set(), L = [], wait = async () => { r.setRenderTarget(null); await new Promise((ok) => (document.hidden ? setTimeout(ok, 0) : requestAnimationFrame(() => ok()))); return stop(); }; let t = performance.now();
    o.traverse((q) => { if (!q.isMesh && !q.isPoints) return; let n = false; for (const m of [].concat(q.material)) { const k = `${m.uuid}${q.isSkinnedMesh ? 's' : ''}${q.isInstancedMesh ? 'i' : ''}`; if (!seen.has(k)) { seen.add(k); n = true; } } if (n) L.push(q); });
    for (const [i, q] of L.entries()) { r.setRenderTarget(this.rt); r.compile(q, this.camera, scene); if (performance.now() - t > 8) { on?.((i + 1) / L.length * 0.6); if (await wait()) return false; t = performance.now(); } }
    const P = new Set(L.flatMap((q) => [].concat(q.material).map((m) => r.properties.get(m).currentProgram)).filter(Boolean)), n = P.size; for (const t0 = performance.now(); performance.now() - t0 < 8000;) { for (const p of P) if (p.isReady()) P.delete(p); if (!P.size) break; on?.(1 - 0.4 * P.size / n); if (await wait()) return false; } r.setRenderTarget(null); return true;
  }
  // Draws one picture with everything visible (behind the loading screen): the first picture of the ride finds points, shadow and the shaders of the veil and the shadow ready
  prime(scene, sun = null) {
    const r = this.renderer, hidden = [], none = [], F = this.fx, flash = F.flash; scene.traverse((o) => { if (o.isMesh && o.geometry.isInstancedBufferGeometry && o.geometry.instanceCount === 0) { o.geometry.instanceCount = 1; none.push(o.geometry); } if (!o.visible && [].concat(o.material || []).every((m) => this.pics.has(m))) { hidden.push(o); o.visible = true; } });
    F.flash = Math.max(flash, 0.01); this.render(scene, 0, sun); F.flash = flash; for (const o of hidden) o.visible = false; for (const g of none) g.instanceCount = 0; r.setRenderTarget(null);
  }

  // Dynamic resolution: lowers the picture size when frames take too long, raises it again carefully. When even the smallest
  // size is too slow, onSlow() is asked for a lower quality level. A frame rate that does not react at all is a display or
  // battery limit: then the sharp picture comes back and stays.
  _adapt(dt) {
    if (!this.auto || dt <= 0) return; const A = this.ad || (this.ad = { wait: 1.5, sum: 0, n: 0, last: 0, useless: 0, ups: 0, calm: 0 }); if (dt > 0.2 || document.hidden) { A.wait = 1; A.sum = A.n = 0; return; }
    if (A.wait > 0) { A.wait -= dt; return; } A.sum += dt; A.n++; if (A.sum < 1.5) return; const ms = A.sum / A.n * 1000; A.sum = A.n = 0; this.ms = ms; if (A.capped) return;
    if (ms > 20.5) {
      const least = this.at(this.q.least), low = this.scale <= least * 1.02; A.calm = 0; A.useless = A.last && ms > A.last * 0.95 ? A.useless + 1 : 0; A.last = ms; if (A.useless >= (low ? 2 : 3) && ms < 36) { A.capped = true; this.scale = A.keep || 1; this.resize(true); return; }
      if (!A.keep) A.keep = this.scale; const n = this.W * this.H; if (!low) { this.scale = Math.max(least, this.scale * (ms > 30 ? 0.78 : 0.88)); this.resize(true); } else if (this.onSlow?.()) { this.scale = this.at(n); A.keep = 0; A.last = 0; this.resize(true); } A.wait = 0.5; A.fail = true;
    } else if (ms < 17.4 && this.scale < 1 && A.ups < 3 && (A.calm += 1.5) > (A.fail ? 12 : 5)) { A.calm = 0; A.ups++; A.last = 0; A.keep = 0; this.scale = Math.min(1, this.scale + 0.1); this.resize(true); A.wait = 0.5; }
  }
  // Milliseconds for one picture of the given scene, waiting for the graphics chip to finish
  measure(scene, sunDir, n = 3) { const g = this.renderer.getContext(), px = new Uint8Array(4), a = this.auto; this.auto = false; const go = () => { this.render(scene, 0, sunDir); g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, px); }; go(); go(); const t = performance.now(); for (let i = 0; i < n; i++) go(); this.auto = a; return (performance.now() - t) / n; }
}
