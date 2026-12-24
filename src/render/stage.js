// Renderer and quality levels. Phones draw straight to the screen (one pass, the graphics chip smooths the edges by itself); strong
// machines add glow, sun shafts and speed blur. All colours are finished display colours (see globals.js).
import * as THREE from 'three';
import { U } from './globals.js';
import { Pictures } from './pictures.js';
import { Pace } from './pace.js';
import { lean, common } from './lean.js';
import { Quick } from './quick.js';
import { clamp } from '../core/math.js';

// px: most pixels of a picture (phones: every pixel of their screen, up to 1080 x 2640; never more than the screen has), least: fewest when the chip is slow (between them the size
// follows the chip, see render/pace.js), keep: with fewer than that the automatic choice takes the level below · dpr: most pixels per CSS pixel · post: glow and blur · lod: how much
// decoration · tex: size of the pictures of far trees · grass, trees: share of the small plants and of the trees away from the trail · pics: longest side of the pictures [packed
// (render/pictures.js), where the device cannot pack]
export const QUALITY = {
  low:    { px: 1.30e6, least: 0.38e6, keep: 0,      dpr: 2, shadow: 512,  soft: false, a2c: true, post: false, bloom: 0, aniso: 2,  lod: 0.5, tex: 512,  grass: 0.5, trees: 0.7, samples: 4, pics: { hero: [1024, 512], near: [2048, 1024], kit: [4096, 1024], tile: [1024, 512], strip: [2048, 2048], sky: [2048, 2048], far: [2048, 1024] } },
  medium: { px: 2.90e6, least: 0.50e6, keep: 0.75e6, dpr: 4, shadow: 1024, soft: true,  a2c: true, post: false, bloom: 0, aniso: 4,  box: 224, lod: 0.8, skin: false, tex: 1024, grass: 0.8, trees: 1,   samples: 4, pics: { hero: [1024, 1024], near: [4096, 2048], kit: [4096, 1024], tile: [4096, 1024], strip: [4096, 2048] } },
  high:   { px: 6.20e6, least: 0.65e6, keep: 3.00e6, dpr: 4, shadow: 1024, soft: true,  a2c: true, post: true,  bloom: 5, aniso: 8,  lod: 1,   tex: 1024, grass: 1,   trees: 1,   samples: 4 },
  ultra:  { px: 8.30e6, least: 1.20e6, keep: 4.00e6, dpr: 4, shadow: 1024, soft: true,  a2c: true, post: true,  bloom: 6, aniso: 16, lod: 1,   tex: 2048, grass: 1,   trees: 1,   samples: 4 },
};
export const LEVELS = Object.keys(QUALITY);      // from the lightest to the best

const FSV = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }';
const pass = (fragmentShader, uniforms, extra = {}) => new THREE.ShaderMaterial({ vertexShader: FSV, fragmentShader, uniforms, depthTest: false, depthWrite: false, toneMapped: false, fog: false, ...extra });
const T = (v = null) => ({ value: v });

export class Stage {
  constructor(canvas, quality = 'high') {
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, stencil: false, depth: true, powerPreference: 'high-performance' });
    r.debug.checkShaderErrors = false;      // (see _whole)
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap; r.toneMapping = THREE.NoToneMapping; r.info.autoReset = false; r.setClearColor(0x000000, 1); r.setPixelRatio(1);
    this.pics = new Pictures(r); this.camera = new THREE.PerspectiveCamera(40, 1, 0.6 /* twice as far away as before: depth is twice as fine everywhere, so that the lettering of a sign does not sink into its board 80 m ahead. Nothing is drawn nearer than that */, 6000); this.stale = true; addEventListener('resize', () => { this.stale = true; });
    if (globalThis.ResizeObserver) { const o = new ResizeObserver((L) => { const e = L[L.length - 1], d = e.devicePixelContentBoxSize?.[0]; this.box = [e.contentRect.width, e.contentRect.height, d?.inlineSize, d?.blockSize]; this.stale = true; }); try { o.observe(canvas, { box: 'device-pixel-content-box' }); } catch { o.observe(canvas); /* Safari does not know that one */ } }
    this.quad = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3)).setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 0, 2, 0, 0, 2]), 2)));
    this.quad.frustumCulled = false; this.fs = new THREE.Scene(); this.fs.userData.flat = true; this.fs.add(this.quad); this.fc = new THREE.OrthographicCamera();
    this.pace = new Pace(); this.room = 1; this.auto = true; this.clock = new ChipClock(r.getContext(), (ms) => this.pace.chip(ms));
    this.fx = { bloom: 0.5, threshold: 0.86, shafts: 0, speed: 0, sat: 1, contrast: 1, vignette: 0.22, slowmo: 0, flash: 0, fade: 0, dim: 0 };
    this.quick = new Quick(this.renderer); this._mats(); this.setQuality(quality);
  }

  _mats() {
    this.mPre = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 px; uniform vec4 part; uniform float thr;
      vec3 s( vec2 o ){ vec3 c = texture2D( t, min( ( vUv + o * px ) * part.xy, part.zw ) ).rgb; float l = max( c.r, max( c.g, c.b ) ); return c * c * smoothstep( thr, 1.0, l ); }
      void main(){ gl_FragColor = vec4( ( s( vec2( -1.0, -1.0 ) ) + s( vec2( 1.0, -1.0 ) ) + s( vec2( -1.0, 1.0 ) ) + s( vec2( 1.0, 1.0 ) ) ) * 0.25, 1.0 ); }`, { t: T(), px: T(new THREE.Vector2()), part: this.part = T(new THREE.Vector4(1, 1, 1, 1)), thr: T(0.86) });
    this.mDown = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 px;
      void main(){ vec3 c = texture2D( t, vUv ).rgb * 4.0; for( int i = 0; i < 4; i++ ){ vec2 o = vec2( i < 2 ? -1.0 : 1.0, ( i == 0 || i == 2 ) ? -1.0 : 1.0 ); c += texture2D( t, vUv + o * px ).rgb * 2.0; c += texture2D( t, vUv + vec2( i < 2 ? o.x * 2.0 : 0.0, i < 2 ? 0.0 : o.y * 2.0 ) * px * ( i == 0 || i == 2 ? 1.0 : -1.0 ) ).rgb; } gl_FragColor = vec4( c / 16.0, 1.0 ); }`, { t: T(), px: T(new THREE.Vector2()) });
    this.mUp = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 px; uniform float k;
      void main(){ vec3 c = texture2D( t, vUv ).rgb * 4.0; c += ( texture2D( t, vUv + vec2( px.x, 0.0 ) ).rgb + texture2D( t, vUv - vec2( px.x, 0.0 ) ).rgb + texture2D( t, vUv + vec2( 0.0, px.y ) ).rgb + texture2D( t, vUv - vec2( 0.0, px.y ) ).rgb ) * 2.0;
      c += texture2D( t, vUv + px ).rgb + texture2D( t, vUv - px ).rgb + texture2D( t, vUv + vec2( px.x, -px.y ) ).rgb + texture2D( t, vUv + vec2( -px.x, px.y ) ).rgb; gl_FragColor = vec4( c / 16.0 * k, 1.0 ); }`, { t: T(), px: T(new THREE.Vector2()), k: T(1) }, { blending: THREE.AdditiveBlending, transparent: true });
    this.mShaft = pass(`varying vec2 vUv; uniform sampler2D t; uniform vec2 sun; uniform float asp;
      void main(){ vec2 d = ( sun - vUv ) / 20.0 * 0.85; vec3 c = vec3( 0.0 ); vec2 p = vUv + d * fract( sin( dot( gl_FragCoord.xy, vec2( 12.9898, 78.233 ) ) ) * 43758.5453 ); float w = 1.0, s = 0.0;
      for( int i = 0; i < 20; i++ ){ c += texture2D( t, p ).rgb * w; s += w; w *= 0.94; p += d; } vec2 q = ( sun - vUv ) * vec2( asp, 1.0 ); gl_FragColor = vec4( c / s * exp( - dot( q, q ) * 1.6 ), 1.0 ); }`, { t: T(), sun: T(new THREE.Vector2()), asp: T(1) });
    this.mOut = pass(/* glsl */`varying vec2 vUv; uniform sampler2D t, b, sh; uniform vec4 part; uniform vec2 px; uniform float sharp, bloom, shafts, speed, sat, contrast, vig, slowmo, flash, fade, dim, time, asp;
      float n( vec2 p ){ return fract( sin( dot( p, vec2( 12.9898, 78.233 ) ) + time ) * 43758.5453 ); }
      vec3 pic( vec2 p ){ return texture2D( t, clamp( p * part.xy, vec2( 0.0 ), part.zw ) ).rgb; }
      void main(){
        vec2 c = vUv - 0.5; float r2 = dot( c * vec2( asp * 0.75, 1.0 ), c * vec2( asp * 0.75, 1.0 ) ); vec3 col = pic( vUv );
        if( sharp > 0.0 ){ // drawn smaller than the screen: clearer edges, but never lighter or darker than what is already there
          vec3 a = pic( vUv + vec2( px.x, 0.0 ) ), d = pic( vUv - vec2( px.x, 0.0 ) ), e = pic( vUv + vec2( 0.0, px.y ) ), f = pic( vUv - vec2( 0.0, px.y ) ), lo = min( col, min( min( a, d ), min( e, f ) ) ), hi = max( col, max( max( a, d ), max( e, f ) ) );
          vec3 w = - sharp * sqrt( clamp( min( lo, 1.0 - hi ) / max( hi, vec3( 0.01 ) ), 0.0, 1.0 ) ); col = clamp( ( col + ( a + d + e + f ) * w ) / ( 1.0 + 4.0 * w ), lo, hi ); }
        if( speed > 0.01 ){ float k = speed * smoothstep( 0.05, 0.42, r2 ) * 0.045; if( k > 0.0004 ){ float j = n( gl_FragCoord.xy ) - 0.5; for( int i = 1; i < 7; i++ ) col += pic( vUv - c * k * ( float( i ) + j ) / 3.0 ); col /= 7.0; } }
        vec3 g = texture2D( b, vUv ).rgb * bloom + texture2D( sh, vUv ).rgb * shafts; col = col + g * ( 1.0 - col * 0.7 );
        col *= 1.0 - vig * smoothstep( 0.10, 0.62, r2 ); float l = dot( col, vec3( 0.2126, 0.7152, 0.0722 ) ); col = mix( vec3( l ), col, sat * ( 1.0 - 0.35 * slowmo ) ); col = ( col - 0.42 ) * contrast + 0.42;
        col = mix( col, vec3( 1.0 ), flash ) * ( 1.0 - dim ); col += ( n( gl_FragCoord.xy ) - 0.5 ) * 0.008; gl_FragColor = vec4( clamp( mix( col, vec3( 0.0 ), fade ), 0.0, 1.0 ), 1.0 );
      }`, { t: T(), b: T(), sh: T(), part: this.part, px: T(new THREE.Vector2()), sharp: T(0), bloom: T(0), shafts: T(0), speed: T(0), sat: T(1), contrast: T(1), vig: T(0), slowmo: T(0), flash: T(0), fade: T(0), dim: T(0), time: T(0), asp: T(1) });
    // flash and fade for direct drawing: one blended layer, left out when there is nothing to show (dark edges: render/sun.js)
    this.mVeil = pass(`uniform float flash, dark; void main(){ gl_FragColor = vec4( vec3( flash * dark ), 1.0 - ( 1.0 - flash ) * dark ); }`, { flash: T(0), dark: T(1) }, { transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor });
  }

  // Another level. keep: while riding, with as many pixels as before and in the same buffers (new ones would stop the picture for a moment); they are made at the next calm moment
  setQuality(q, keep = false) { this.quick.fresh();
    this.quality = QUALITY[q] ? q : 'high'; const Q = this.q = QUALITY[this.quality]; this.kept = keep && !!this.full; this.ebb = false; this.glow = 1;
    if (this.kept) { const n = this.full[0] * this.full[1], top = Math.min(this.room, Math.sqrt(Q.px / n)); this.least = Math.min(1, Math.sqrt(Q.least / n)); this.pace.start({ min: this.least, scale: Math.min(top, Math.sqrt(this.W * this.H / n)), slow: this.pace.slow }); this.pace.max = top; }
    else { this.room = 1; this.resize(true); this.pace.start({ min: this.least }); } this.size();
  }
  // A level without glow is wanted but would need other shaders, which have to wait for the next stop: meanwhile the glow fades away, its passes are left out, and the picture may get as small as there
  ease(q) { this.ebb = true; const n = this.full[0] * this.full[1]; this.pace.min = this.least = Math.min(this.least, Math.sqrt(QUALITY[q].least / n)); }
  // Tools that take over the clock (auto = false) get the full size
  get auto() { return this._auto; } set auto(v) { this._auto = v; if (!v && this.full) { this.room = 1; this.pace.start({ min: this.least }); this.resize(true); } }

  // Buffers for every pixel of the screen (exactly: a picture that is a single pixel off is stretched and gets soft), as far as the level allows
  resize(force) {
    this.stale = false; const c = this.renderer.domElement, q = this.q, d = devicePixelRatio || 1, cw = c.clientWidth || innerWidth, ch = c.clientHeight || innerHeight, B = this.box, b = this.css = B && Math.abs(B[0] - cw) < 1 && Math.abs(B[1] - ch) < 1 ? B : [cw, ch], real = (v, w) => (Math.abs(v - w) < 2 ? v : w), nw = real(b[2], b[0] * d), nh = real(b[3], b[1] * d), n = nw * nh;
    const k = Math.min(1, q.dpr / d, Math.sqrt(q.px / n)), R = (v, m) => Math.max(2, Math.round(v * m)), fw = R(nw, k), fh = R(nh, k), aw = R(fw, this.room), ah = R(fh, this.room), key = [fw, fh, aw, ah, q.post].join();
    if (!force && key === this.key) return; this.key = key; this.full = [fw, fh]; this.buf = [aw, ah]; this.out = q.post ? [fw, fh] : [aw, ah]; this.least = Math.min(1, Math.sqrt(q.least / (fw * fh))); this.renderer.setSize(...this.out, false); this.camera.aspect = b[0] / b[1]; this.camera.updateProjectionMatrix();
    for (const t of [this.rt, ...(this.mips || []), this.rtS]) t?.dispose(); this.rt = this.rtS = null; this.mips = []; if (q.post) {
      const o = { type: THREE.UnsignedByteType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, generateMipmaps: false };
      this.rt = new THREE.WebGLRenderTarget(aw, ah, { ...o, depthBuffer: true, resolveDepthBuffer: false, samples: q.samples });
      for (let i = 0, a = aw, b = ah; i < q.bloom; i++) { a = Math.max(2, a >> 1); b = Math.max(2, b >> 1); this.mips.push(new THREE.WebGLRenderTarget(a, b, o)); }
      this.rtS = new THREE.WebGLRenderTarget(Math.max(2, aw >> 2), Math.max(2, ah >> 2), o);
    } this.size();
  }
  // The picture may fill only the lower left part of the buffers; the page (or the last pass) stretches that part over the whole screen. So the size can
  // change from one picture to the next: new buffers would stop the ride for a moment
  size(s = this.pace.scale) {
    const r = this.renderer, c = r.domElement, [fw, fh] = this.full, [aw, ah] = this.buf, W = this.W = Math.min(aw, Math.max(2, Math.round(fw * s))), H = this.H = Math.min(ah, Math.max(2, Math.round(fh * s))); let to = '';
    if (this.rt) { this.rt.viewport.set(0, 0, W, H); r.setViewport(0, 0, ...this.out); this.part.value.set(W / aw, H / ah, (W - 0.5) / aw, (H - 0.5) / ah); this.mPre.uniforms.px.value.set(1 / W, 1 / H); this.mOut.uniforms.px.value.set(1 / W, 1 / H); this.mOut.uniforms.sharp.value = 0.14 * clamp((this.out[0] / W - 1) * 5, 0, 1); }
    else { r.setViewport(0, 0, W, H); if (W < aw || H < ah) to = `scale(${W < aw ? aw / (W - 1) : 1},${H < ah ? ah / (H - 1) : 1})`; } if (to !== this.to) c.style.transform = this.to = to;
  }
  // A calm moment (a ride begins): when the picture has stayed much smaller than the buffers, they are made anew to fit: less memory, less to clear. Larger again in the same way
  calm() { if (this.kept) { const n = this.W * this.H; this.kept = false; this.room = 1; this.resize(true); this.pace.start({ min: this.least, scale: Math.min(1, Math.sqrt(n / (this.full[0] * this.full[1]))), slow: this.pace.slow }); this.size(); } const s = this.pace.scale, to = s > 0.8 ? 1 : Math.min(1, s * 1.15); if (this.auto && (to < this.room * 0.9 || (this.room < 1 && s > this.room * 0.97))) { this.room = to; this.resize(true); } this.pace.max = this.room; }

  // Of a finished picture only the colours are needed. The chip of a phone works in small tiles: told in time, it does not carry depth and the four samples of every pixel out to the
  // memory (40 to 80 MB per picture at the full size of a phone)
  _forget() { const r = this.renderer, g = r.getContext(), f = this.rt && r.properties.get(this.rt).__webglMultisampledFramebuffer; if (f) { r.state.bindFramebuffer(g.READ_FRAMEBUFFER, f); g.invalidateFramebuffer(g.READ_FRAMEBUFFER, this._own || (this._own = [g.COLOR_ATTACHMENT0, g.DEPTH_ATTACHMENT])); r.state.bindFramebuffer(g.READ_FRAMEBUFFER, null); } }
  _shown() { const g = this.renderer.getContext(); g.invalidateFramebuffer(g.FRAMEBUFFER, this._deep || (this._deep = [g.DEPTH])); }
  _run(m, target) { this.quad.material = m; const r = this.renderer; r.setRenderTarget(target); r.render(this.fs, this.fc); }

  render(scene, dt = 0.016, sunDir = null) {
    const r = this.renderer, F = this.fx, M = this.mips, auto = r.autoClear, asp = this.W / this.H; r.info.reset(); this.quick.picture++; if (this.stale) this.resize(); this.rear?.look(r, scene); r.setRenderTarget(this.rt); r.clear(); this.quick.render(scene, this.camera); this.drawInfo = { calls: r.info.render.calls, tris: r.info.render.triangles };
    if (!this.rt) {
      if (F.flash > 0.004 || F.fade > 0.004 || F.dim > 0.004) { const u = this.mVeil.uniforms; u.flash.value = F.flash; u.dark.value = (1 - F.dim) * (1 - F.fade); r.autoClear = false; this._run(this.mVeil, null); r.autoClear = auto; }
      this.rear?.draw(r, this.css, this.W / this.css[0]); this._shown(); this._adapt(dt); return;
    }
    this._forget(); if (this.ebb && this.glow > 0) this.glow = Math.max(0, this.glow - dt); const lit = this.glow > 0;
    if (lit) { this.mPre.uniforms.t.value = this.rt.texture; this.mPre.uniforms.thr.value = F.threshold; this._run(this.mPre, M[0]);
    for (let i = 1; i < M.length; i++) { this.mDown.uniforms.t.value = M[i - 1].texture; this.mDown.uniforms.px.value.set(1 / M[i - 1].width, 1 / M[i - 1].height); this._run(this.mDown, M[i]); } }
    let sh = 0; const s = this._sun || (this._sun = new THREE.Vector3()), f = this._fwd || (this._fwd = new THREE.Vector3());
    if (lit && sunDir && F.shafts > 0) { s.copy(sunDir).multiplyScalar(1000).add(this.camera.position).project(this.camera); this.camera.getWorldDirection(f); const vis = clamp((sunDir.dot(f) - 0.2) / 0.4, 0, 1); if (vis > 0) { sh = F.shafts * vis; const u = this.mShaft.uniforms; u.t.value = M[Math.min(1, M.length - 1)].texture; u.sun.value.set(s.x * 0.5 + 0.5, s.y * 0.5 + 0.5); u.asp.value = asp; this._run(this.mShaft, this.rtS); } }
    r.autoClear = false; if (lit) for (let i = M.length - 1; i > 0; i--) { this.mUp.uniforms.t.value = M[i].texture; this.mUp.uniforms.px.value.set(1 / M[i].width, 1 / M[i].height); this.mUp.uniforms.k.value = 0.9; this._run(this.mUp, M[i - 1]); } r.autoClear = auto;
    const u = this.mOut.uniforms; u.t.value = this.rt.texture; u.b.value = M[0].texture; u.sh.value = this.rtS.texture; u.bloom.value = F.bloom * 0.5 * this.glow; u.shafts.value = sh * this.glow; u.speed.value = F.speed; u.sat.value = F.sat; u.contrast.value = F.contrast; u.vig.value = F.vignette; u.slowmo.value = F.slowmo; u.flash.value = F.flash; u.fade.value = F.fade; u.dim.value = F.dim; u.time.value = U.uTime.value % 10; u.asp.value = asp; this._run(this.mOut, null);
    this.rear?.draw(r, this.css, this.out[0] / this.css[0]); this._shown(); this._adapt(dt);
  }
  // The picture as it is now, as a still that covers the canvas while something is being prepared
  still(scene, sun) { try { const v = this.renderer.domElement, c = document.createElement('canvas'), [w, h] = this.rt ? this.out : [this.W, this.H], k = Math.min(1, 1600 / Math.max(w, h)); this.render(scene, 0, sun); c.width = w * k; c.height = h * k; c.getContext('2d').drawImage(v, 0, v.height - h, w, h, 0, 0, c.width, c.height); c.className = 'still'; v.after(c); return c; } catch { return null; } }
  // Brings pictures of one kind (see QUALITY.pics) to the graphics chip, in the size and format that fits the quality level. near: rider and bike fill the screen (garage)
  put(kind, what, opt) { const q = this.q, packs = this.pics.ready(), m = this.pics.soft ? null : q.pics?.[kind === 'hero' && this.near ? 'near' : kind]; return this.pics.put(what, { max: m?.[packs ? 0 : 1] ?? 4096, plain: !packs, ...opt }); }
  // Shaders of everything below o, a few at a time so that the loading bar keeps moving; the driver may build them on other cores meanwhile. on(share), stop() → true: a newer map is loading
  async compile(o, scene, { on, stop = () => false } = {}) {
    const r = this.renderer, seen = new Set(), L = [], wait = async () => { r.setRenderTarget(null); await new Promise((ok) => (document.hidden ? setTimeout(ok, 0) : requestAnimationFrame(() => ok()))); return stop(); }; let t = performance.now();
    o.traverse((q) => { if (!q.isMesh && !q.isPoints) return; let n = false; for (const m of [].concat(q.material)) { const k = `${m.uuid}${q.isSkinnedMesh ? 's' : ''}${q.isInstancedMesh ? 'i' : ''}`; if (!seen.has(k)) { seen.add(k); n = true; } } if (n) L.push(q); });
    for (const [i, q] of L.entries()) { r.setRenderTarget(this.rt); r.compile(q, this.camera, scene); if (performance.now() - t > 8) { on?.((i + 1) / L.length * 0.6); if (await wait()) return false; t = performance.now(); } }
    const P = new Set(L.flatMap((q) => [].concat(q.material).map((m) => r.properties.get(m).currentProgram)).filter(Boolean)), n = P.size; for (const t0 = performance.now(); performance.now() - t0 < 8000;) { for (const p of P) if (p.isReady()) P.delete(p); if (!P.size) break; on?.(1 - 0.4 * P.size / n); if (await wait()) return false; }
    // The first use of a shader asks the chip for the places of all its values, one after the other, and waits for each answer: here, with pauses, instead of all together in the first picture
    for (const p of [...r.info.programs]) { if (!p.program || p.isReady?.() === false) continue; p.getUniforms?.(); p.getAttributes?.(); this._whole(p); if (performance.now() - t > 10) { if (await wait()) return false; t = performance.now(); } }
    // Middle and size of every model: three.js wants them for the order of drawing and works them out in the first picture, thousands of points of people and trees all at once
    if (scene?.isScene) scene.updateMatrixWorld(); const S = []; o.traverse((q) => { if ((q.isMesh || q.isPoints) && q.geometry.attributes.position) S.push(q); });
    for (const q of S) { if (q.boundingSphere === null) q.computeBoundingSphere(); else if (q.boundingSphere === undefined && q.geometry.boundingSphere === null) q.geometry.computeBoundingSphere(); else continue; if (performance.now() - t > 10) { if (await wait()) return false; t = performance.now(); } }
    lean(r); common(r, scene || o); this.quick.fresh(); r.setRenderTarget(null); return true;
  }
  // three.js would ask for three reports about every shader and wait for each of them (its switch checkShaderErrors): only one that has failed is asked, and onWrong() is told
  _whole(p) {
    const g = this.renderer.getContext(); if (p.whole !== undefined || g.isContextLost()) return; p.whole = g.getProgramParameter(p.program, g.LINK_STATUS) !== false; if (p.whole || g.isContextLost()) return;
    const t = `shader ${p.name || p.type}: ${[g.getProgramInfoLog(p.program), ...(g.getAttachedShaders(p.program) || []).map((s) => g.getShaderInfoLog(s))].filter(Boolean).join(' ')}`.slice(0, 400); console.error(t); this.onWrong?.(t);
  }
  // Draws one picture with everything visible (behind the loading screen): the first picture of the ride finds points, shadow and the shaders of the veil and the shadow ready
  prime(scene, sun = null) {
    const r = this.renderer, hidden = [], none = [], F = this.fx, flash = F.flash, out = [], empty = [], bare = [], off = [];
    // (what lies outside of the first view, copies of which there is none yet: the slipper that will be thrown later, and materials that are switched off: the disc of a wheel that turns fast.
    // The chip finishes a shader only when it is drawn with)
    scene.traverse((o) => { if (o.isInstancedMesh && o.count === 0 && o.instanceMatrix.count) { o.count = 1; empty.push(o); } if (o.frustumCulled && (o.isMesh || o.isPoints)) { o.frustumCulled = false; out.push(o); } const R = o.isMesh && o.geometry.drawRange; if (R && R.count === 0) { R.count = 3; bare.push(R); } if (o.isMesh) for (const m of [].concat(o.material)) if (m.visible === false) { m.visible = true; off.push(m); } });
    scene.traverse((o) => { if (o.isMesh && o.geometry.isInstancedBufferGeometry && o.geometry.instanceCount === 0) { o.geometry.instanceCount = 1; none.push(o.geometry); } if (!o.visible && [].concat(o.material || []).every((m) => this.pics.has(m))) { hidden.push(o); o.visible = true; } });
    F.flash = Math.max(flash, 0.01); this.rear?.prime(true); this.render(scene, 0, sun); this.rear?.prime(false); lean(r); F.flash = flash; for (const o of hidden) o.visible = false; for (const g of none) g.instanceCount = 0; for (const o of empty) o.count = 0; for (const R of bare) R.count = 0; for (const m of off) m.visible = false; for (const o of out) o.frustumCulled = true; r.setRenderTarget(null);
  }

  // The size follows the chip (render/pace.js). When even the smallest one is too much, onSlow() is asked for a lower level
  _adapt(dt) {
    if (!this.auto || dt <= 0 || document.hidden) return; const P = this.pace, C = this.clock; if (C.left) C.mark(); else if (P.probe() && !C.L.length) { C.left = 2; C.mark(); }
    if (P.frame(dt * 1000)) this.size(); if (P.stuck) { P.stuck = false; this.onSlow?.(); }
  }
  // Behind the loading screen: how long does a picture take when the page waits until the chip has finished it? At full size and at 60 %, a few times each, after the chip has worked for
  // a moment (it wakes up slowly). The first size follows from that. → all: ms for a picture at full size, chip: the part after the page has done its work, scale and px: the size chosen
  bench(scene, sun) {
    const g = this.renderer.getContext(), px = new Uint8Array(4), t0 = performance.now(), past = () => performance.now() - t0, one = (s) => { this.size(s); const t = performance.now(); this.render(scene, 0, sun); const js = performance.now() - t; g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, px); return [performance.now() - t - js, js]; }, mid = (L) => L.sort((a, b) => a - b)[L.length >> 1], A = [], B = [], J = [];
    for (let i = 0; !i || (i < 60 && past() < 280); i++) one(1); for (let i = 0; !i || (i < 7 && past() < 560); i++) { const [ms, js] = one(1); A.push(ms); J.push(js); B.push(one(0.6)[0]); }
    const chip = mid(A), per = clamp((chip - mid(B)) / 0.64, chip * 0.2, chip), all = chip + mid(J); this.pace.start({ min: this.least, chip, all, fix: 1 - per / chip }); this.size(); return { all, chip, scale: this.pace.scale, px: this.W * this.H };
  }
}

// Asks the chip when it is done with a picture, without anybody having to wait: a mark behind the last command, looked at every millisecond. Two pictures in a row:
// the second may have waited for the first, so what counts is the time since that one was done
class ChipClock {
  constructor(g, tell) { Object.assign(this, { g, tell, L: [], left: 0, done: 0 }); this.ch = new MessageChannel(); this.ch.port1.onmessage = () => this._look(); }
  mark() { const g = this.g, s = g.fenceSync(g.SYNC_GPU_COMMANDS_COMPLETE, 0), last = --this.left === 0; if (!s) return; g.flush(); this.L.push({ s, last, t: performance.now() }); if (this.L.length === 1) this._later(); }
  _later() { setTimeout(() => this.ch.port2.postMessage(0), 1); }      // a timer that calls itself is slowed down to 4 ms, one behind a message is not
  _look() {
    const g = this.g, m = this.L[0], t = performance.now(); if (!m) return; const is = g.isContextLost() ? null : g.getSyncParameter(m.s, g.SYNC_STATUS); if (is === g.UNSIGNALED && t - m.t < 200) { this._later(); return; }
    this.L.shift(); if (is === null) { this.L.length = 0; return; } g.deleteSync(m.s); if (is === g.SIGNALED) { if (m.last && this.done) this.tell(Math.min(t - m.t, t - this.done)); this.done = m.last ? 0 : t; } if (this.L.length) this._later();
  }
}
