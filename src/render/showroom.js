// "Atölye": the workshop in which rider and bike are shown. A room of its own (tools/bake/kit_atolye.py → assets/models/kit_atolye.glb): its light is computed
// beforehand and seen from the place of the camera; that picture lies on the true shapes of the room, so everything stands at its depth and costs one draw call.
// Rider and bike are lit by what stands around them there: one picture all around, sharp in the varnish and softer and softer for metal and cloth.
//   The camera stays where it is and the stand turns, as in a studio: so lamps and window always stand well, and their reflections run along the tubes.
//   const room = await Showroom.load(stage); room.warm(hero, still); await room.enter(who); room.update(dt, wish); room.render(raw); room.leave(world); room.dispose()
import * as THREE from 'three';
import { U } from './globals.js';
import { SHINE, mirrorCube } from './shine.js';
import { show } from './lists.js';
import { breath } from './kits.js';
import { loadGLB, dropGLB, decode } from '../core/assets.js';
import { damp, clamp } from '../core/math.js';

const FILE = 'assets/models/kit_atolye.glb', V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), SPAN = 2.5, GRAINS = 48, Y = V(0, 1, 0);
const VS = /* glsl */`uniform vec3 uEye; uniform vec4 uCut; varying highp vec3 vQ, vW; varying highp vec4 vC;
void main() { vec4 w = modelMatrix * vec4( position, 1.0 ); vec3 d = w.xyz - uEye; vW = w.xyz; vQ = vec3( d.x * uCut.x - d.z * 0.5, d.y, - d.z ); vC = projectionMatrix * viewMatrix * w; gl_Position = vC; }`;
// Place in the picture. Its lowest part, below the knee, is stored coarser
const PLACE = 'uniform highp vec4 uCut; vec2 place( highp vec3 q ) { highp vec2 p = q.xy / q.z; float d = uCut.y - p.y, k = uCut.z; return vec2( p.x, d < k ? d / k * uCut.w : uCut.w + ( d - k ) * ( 1.0 - uCut.w ) / uFar ); }';
const NOISE = 'float grain( vec2 p ) { return fract( 52.9829189 * fract( dot( p, vec2( 0.06711056, 0.00583715 ) ) ) ); }';
const ROOM = /* glsl */`uniform sampler2D pic; uniform float uFar; varying highp vec3 vQ; ${PLACE} ${NOISE}
void main() { gl_FragColor = vec4( texture2D( pic, place( vQ ) ).rgb + ( grain( gl_FragCoord.xy ) - 0.5 ) / 255.0, 1.0 ); }`;
// Floor and stand: the picture, the shadow of the lamp in front, the soft darkness below the bike and its reflection, softer the farther away it is
const GROUND = /* glsl */`uniform sampler2D pic, uFlip, uUnder; uniform highp sampler2DShadow uKeyT; uniform mat4 uKeyM, uTurnI; uniform vec4 uGround, uLift, uFoot; uniform vec3 uEye, uRoomC; uniform float uFar; varying highp vec3 vQ, vW; varying highp vec4 vC; ${PLACE} ${NOISE}
void main() {
  vec3 c = pow( texture2D( pic, place( vQ ) ).rgb, vec3( 2.2 ) ); float g = grain( gl_FragCoord.xy ), a = g * 6.2832, lit = 0.0; vec3 b = ( uTurnI * vec4( vW, 1.0 ) ).xyz, k = ( uKeyM * vec4( vW, 1.0 ) ).xyz; vec2 r0 = vec2( cos( a ), sin( a ) );
  for ( int i = 0; i < 10; i ++ ) { float q = sqrt( ( float( i ) + 0.5 ) / 10.0 ), t = float( i ) * 2.39996; vec2 o = vec2( cos( t ), sin( t ) ) * q; o = vec2( o.x * r0.x - o.y * r0.y, o.x * r0.y + o.y * r0.x ); lit += texture( uKeyT, vec3( k.xy + o * uGround.y, k.z ) ); }
  lit = any( greaterThan( abs( k.xy - 0.5 ), vec2( 0.49 ) ) ) ? 1.0 : lit / 10.0; vec3 d = normalize( vW - uEye ); vec2 dx = normalize( d.xz ), away = ( uTurnI * vec4( dx.x, 0.0, dx.y, 0.0 ) ).xz;
  // the ceiling shines more from behind the bike: its soft shadow reaches a little way towards the viewer, darkest at the tyre itself and weaker with every finger. The steps are narrower than a tyre is wide: wider ones left light stripes in the dark spot
  vec2 s = b.xz / ${SPAN.toFixed(2)} + 0.5, st = away / ${SPAN.toFixed(2)}; float under = texture2D( uUnder, s ).r;
  under = max( max( max( under, 0.98 * texture2D( uUnder, s + st * 0.020 ).r ), max( 0.92 * texture2D( uUnder, s + st * 0.043 ).r, 0.79 * texture2D( uUnder, s + st * 0.070 ).r ) ), max( 0.60 * texture2D( uUnder, s + st * 0.102 ).r, 0.36 * texture2D( uUnder, s + st * 0.142 ).r ) ) * step( max( abs( s.x - 0.5 ), abs( s.y - 0.5 ) ), 0.44 );
  // where the tyres stand nearly all light is gone: there it is darker than the ceiling alone would make it
  float cover = 1.0 - ( 1.0 - under ) * ( 1.0 - under ) * ( 1.0 - 0.6 * under ), dim = ( 1.0 - uGround.x * ( 1.0 - lit ) - ( 1.0 - uGround.x ) * 0.96 * cover ) * ( 1.0 - 0.36 * smoothstep( 0.10, 0.50, under ) ) * ( 1.0 - 0.84 * smoothstep( 0.30, 0.74, under ) );
  // reflection: seen from below the stand (uFlip). Its softness follows the way from here to the plane of the bike, or to the shoe that stands beside it (uFoot: where, half as long and as wide): so either is sharp where it touches the plate
  float way = clamp( abs( b.z ) / max( abs( away.y ), 0.3 ) - 0.03, 0.0, 1.6 ), e = 1.0 - abs( d.y ), to = - b.z * sign( away.y );
  { vec2 q = uFoot.xy - b.xz, w = abs( away ); float n = max( dot( q, away ) - dot( w, uFoot.zw ), 0.0 ), k = 1.0 - smoothstep( 0.0, 0.05, abs( q.x * away.y - q.y * away.x ) - dot( w, uFoot.wz ) ); if ( uFoot.z > 0.0 && dot( q, away ) > - uFoot.w && ( to < 0.0 || n < way ) ) way = mix( way, min( n, 1.6 ), k ); }
  float F = 0.04 + 0.96 * e * e * e * e * e;
  vec2 p = vC.xy / vC.w * 0.5 + 0.5; p = vec2( p.x, 1.0 - p.y - uLift.x ); float l = log2( 1.0 + way * uLift.y ); vec4 m = textureLod( uFlip, p, l ); m = m * 0.5 + 0.25 * ( textureLod( uFlip, p + ( g - 0.5 ) * vec2( uLift.z, 0.0 ) * ( 1.0 + l ), l ) + textureLod( uFlip, p + ( g - 0.5 ) * vec2( 0.0, uLift.w ) * ( 1.0 + l ), l ) );
  F *= uGround.z; m *= 1.0 - smoothstep( 0.94, 1.0, max( abs( p.x - 0.5 ), abs( p.y - 0.5 ) ) * 2.0 ); const vec3 Y = vec3( 0.2126, 0.7152, 0.0722 ); vec3 shine = c * min( F * dot( uRoomC, Y ) / max( dot( c, Y ), 0.02 ), 0.66 );      // what the picture of the plate holds of the mirrored room: no shadow falls on it, but the bike stands before it
  c = ( c - shine ) * dim + shine * ( 1.0 - m.a ) + pow( m.rgb / max( m.a, 0.01 ), vec3( 2.2 ) ) * m.a * F;
  #ifdef SCALE
    // engraved scale of the turntable: it shows that the stand turns
    { float R = length( b.xz ), t = atan( b.z, b.x ) / 6.2831853 * 72.0, px = max( fwidth( R ), 1e-4 ), at = abs( fract( t + 0.5 ) - 0.5 ) / 72.0 * 6.2831853 * R, major = step( abs( mod( t + 0.5, 6.0 ) - 0.5 ), 0.5 );
      vec2 gx = dFdx( b.xz ), gy = dFdy( b.xz ), side = vec2( - b.z, b.x ) / max( R, 0.01 ); float pw = max( abs( dot( gx, side ) ) + abs( dot( gy, side ) ), 1e-4 ), lw = 0.0014 + 0.0010 * major, r0 = 0.888 - 0.026 * major;      // as much of every point as the line covers, so none of them breaks up
      float line = clamp( ( min( at + 0.5 * pw, lw ) - max( at - 0.5 * pw, - lw ) ) / pw, 0.0, 1.0 ) * clamp( ( min( R + 0.5 * px, 0.914 ) - max( R - 0.5 * px, r0 ) ) / px, 0.0, 1.0 ); line = max( line, clamp( ( min( R + 0.5 * px, 0.9262 ) - max( R - 0.5 * px, 0.9238 ) ) / px, 0.0, 1.0 ) ); c *= 1.0 - 0.60 * line; }
  #endif
  gl_FragColor = vec4( pow( c, vec3( 0.4545 ) ) + ( g - 0.5 ) / 255.0, 1.0 );
}`;

export class Showroom {
  // wanted() → false: a ride has begun in the meantime. Then everything stops at once: what is left of the work would come right into the first seconds of it
  static async load(stage, wanted = () => true) {
    const g = await loadGLB(FILE, true), R = stage.renderer; let r = null; const on = async () => { await breath(); if (r && !wanted()) { for (const t of [r.pic, r.pano]) t.image?.close?.(); r.dispose(); r = null; } return !!r; }; try {
      if (!wanted()) return null; r = new Showroom(stage, g.scene); r.pic.userData.shrink = true; await Promise.all([r.pic, r.pano].map(async (t) => { t.image = await decode(t, stage.q.lod > 0.5 ? 0 : 1100); t.needsUpdate = true; })); if (!(await on())) return null; r._around(); if (!(await on())) return null; R.initTexture(r.pic); for (const t of [r.pic, r.pano]) { t.image?.close?.(); t.source.file = null; } await stage.compile(r.scene, r.scene, { stop: () => !wanted() }); return (await on()) ? r : null;
    } finally { dropGLB(FILE); }
  }

  constructor(stage, src) {
    const o = {}; src.traverse((q) => { if (q.isMesh) o[q.name] = q; }); const D = (this.data = o.Room.userData), [wide, up, down, knee, part] = D.frame; Object.assign(this, { stage, on: false, scene: new THREE.Scene(), turn: new THREE.Group(), seat: new THREE.Group(), pic: o.Room.material.map, pano: o.Floor.material.map, eye: V(...D.eye), top: D.stand[1], T: null, grain: 0 });
    this.pic.colorSpace = this.pano.colorSpace = THREE.NoColorSpace; this.pic.generateMipmaps = true; this.pic.minFilter = THREE.LinearMipmapLinearFilter; this.pano.generateMipmaps = false; this.pano.minFilter = THREE.LinearFilter;
    const S = this.scene; S.fog = new THREE.Fog('#ffffff', 1, 1e5); this.turn.position.y = this.top; this.turn.add(this.seat); S.add(this.turn); this.seat.matrixAutoUpdate = false; const T = (v) => ({ value: v }), rt = (n, o2) => new THREE.WebGLRenderTarget(n, n, { depthBuffer: true, stencilBuffer: false, ...o2 });
    this.flip = rt(64, { generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, samples: 0 }); this.flip.texture.internalFormat = 'RGBA8'; this.under = rt(320, { minFilter: THREE.LinearFilter }); this.made = rt(320, { minFilter: THREE.LinearFilter }); this.lamps = stage.q.lod > 0.5 ? 6 : 3; this.low = new THREE.PerspectiveCamera(40, 1, 0.3, 40);
    const u = (this.u = { pic: T(this.pic), uEye: T(this.eye), uCut: T(new THREE.Vector4(0.5 / wide, up, up + knee, part)), uFar: T(down - knee), uFlip: T(this.flip.texture), uUnder: T(this.under.texture), uKeyT: T(null), uKeyM: T(new THREE.Matrix4()), uTurnI: T(new THREE.Matrix4()), uRoomC: T(V(...D.room)), uFoot: T(new THREE.Vector4()) });
    const m = (fragmentShader, more, defines = {}) => new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader, uniforms: { ...u, ...more }, defines, fog: false, toneMapped: false }), G = (gloss, lift) => ({ uGround: T(new THREE.Vector4(D.key.share, 0.018, gloss, 0)), uLift: T(new THREE.Vector4(0, 9, 0.002, 0.002)), lift });
    this.floor = G(0.62, 2 * this.top); this.plate = G(0.95, 0); delete this.floor.lift; delete this.plate.lift; this.own = [m(ROOM), m(GROUND, this.floor), m(GROUND, this.plate, { SCALE: 1 })]; this.parts = [o.Room, o.Floor, o.Top].map((q, i) => { q.material = this.own[i]; q.frustumCulled = false; q.castShadow = q.receiveShadow = false; q.renderOrder = -3 + i; q.removeFromParent(); q.updateMatrixWorld(true); S.add(q); return q; });
    const K = D.key, L = (this.light = new THREE.DirectionalLight(new THREE.Color(...K.color), K.power)); this.dir = V(...K.dir).normalize(); L.castShadow = true; const n = stage.q.shadow, c = L.shadow.camera; L.shadow.mapSize.set(n, n); c.left = c.bottom = -1.35; c.right = c.top = 1.35; c.near = 0.5; c.far = 12; L.shadow.bias = -0.0006; L.shadow.normalBias = 0.010; L.shadow.radius = 2.5; L.position.set(0, this.top + 0.75, 0).addScaledVector(this.dir, 6); L.target.position.set(0, this.top + 0.75, 0); S.add(L, L.target);
    this.dark = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, fog: false, toneMapped: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, depthFunc: THREE.LessDepth }); this.dark.onBeforeCompile = (s) => { s.uniforms.uDrop = this.drop; s.vertexShader = s.vertexShader.replace('void main() {', 'uniform vec4 uDrop; uniform mat4 uTurnI;\nvoid main() {').replace('#include <project_vertex>', `vec4 mvPosition = vec4( transformed, 1.0 ); vec3 wp = ( uTurnI * modelMatrix * mvPosition ).xyz; wp.xz -= uDrop.xy * max( wp.y, 0.0 ); gl_Position = vec4( wp.x * ${(2 / SPAN).toFixed(4)}, wp.z * ${(2 / SPAN).toFixed(4)}, uDrop.z, 1.0 );`); s.uniforms.uTurnI = this.u.uTurnI; s.fragmentShader = s.fragmentShader.replace('#include <opaque_fragment>', 'gl_FragColor = vec4( uK );').replace('#include <tonemapping_fragment>', '').replace('void main() {', 'uniform float uK;\nvoid main() {'); s.uniforms.uK = { value: 1 / GRAINS }; }; this.drop = { value: new THREE.Vector4() }; this.dark.customProgramCacheKey = () => 'under';
  }
  // The surroundings: what the varnish mirrors, softer copies for metal, and the light of the room for rider and clothes
  _around() {
    const r = this.stage.renderer, D = this.data, body = `uniform sampler2D pano; uniform float most;
      vec3 plain( vec3 d ) { vec3 c = texture2D( pano, vec2( 0.5 + atan( d.x, - d.z ) * 0.15915494, 0.5 - asin( clamp( d.y, -1.0, 1.0 ) ) * 0.31830989 ) ).rgb; return c * c * c * most; }
      // edges of the lamps a good point wide: on a nearly flat, glossy plate each point of this picture is a finger wide, and a hard edge would show its grid as steps
      vec3 seen( vec3 d ) { vec3 t = normalize( cross( abs( d.y ) < 0.9 ? vec3( 0.0, 1.0, 0.0 ) : vec3( 1.0, 0.0, 0.0 ), d ) ), b = cross( d, t ), c = vec3( 0.0 ); float s = 0.0; for ( int i = 0; i < 28; i ++ ) { float r = sqrt( ( float( i ) + 0.5 ) / 28.0 ) * 2.3, a = float( i ) * 2.39996, w = exp( - 0.5 * r * r ); c += plain( normalize( d + ( t * cos( a ) + b * sin( a ) ) * r * 0.011 ) ) * w; s += w; } return c / s; }`, uniforms = { pano: { value: this.pano }, most: { value: D.most }, key: { value: this.dir } };
    this.cube = mirrorCube(r, 256, body, uniforms); const s = new THREE.Scene(), g = new THREE.PMREMGenerator(r), m = new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, fog: false, toneMapped: false, uniforms, vertexShader: 'varying vec3 vD; void main(){ vD = position; gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 ); }', fragmentShader: `varying vec3 vD; uniform vec3 key; ${body} void main(){ vec3 d = normalize( vD ), c = plain( d ); if ( dot( d, key ) > 0.90 ) c = min( c, vec3( 1.2 ) ); gl_FragColor = vec4( c, 1.0 ); }` }), o = new THREE.Mesh(new THREE.SphereGeometry(1, 64, 32), m); o.frustumCulled = false; s.add(o);
    this.soft = g.fromScene(s, 0.004, 0.1, 100, { size: 256 }); g.dispose(); m.dispose(); o.geometry.dispose(); this.scene.environment = this.soft.texture; this.scene.environmentIntensity = D.env ?? 1; this.pano.dispose();
  }

  // The mirror image is drawn with the very programs of the picture itself: the library names them after the colour space of where they draw to
  _alike(f = this.flip) { const S = this.stage; f.isXRRenderTarget = !S.rt; f.texture.colorSpace = S.rt ? THREE.NoColorSpace : S.renderer.outputColorSpace; return f; }
  // The few programs that only the room needs (soft shadow), made on other cores
  async _dark(hero) {
    const r = this.stage.renderer, g = this._plain(hero), old = r.getRenderTarget(); r.setRenderTarget(this.under); r.compile(g, this.low, this.scene); r.setRenderTarget(old); const P = [...(r.properties.get(this.dark).programs?.values() || [])]; for (let i = 0; i < 400 && P.some((p) => !p.isReady()); i++) await new Promise((ok) => setTimeout(ok, 16));
  }
  // The pieces of rider and bike with the plain material of the soft shadow
  _plain(hero) { const g = new THREE.Group(); hero.group.traverse((o) => { if (!o.isMesh || o.userData.cast) return; const q = o.isSkinnedMesh ? new THREE.SkinnedMesh(o.geometry, this.dark) : new THREE.Mesh(o.geometry, this.dark); if (o.isSkinnedMesh) q.bind(o.skeleton, o.bindMatrix); q.morphTargetInfluences = o.morphTargetInfluences; q.frustumCulled = false; g.add(q); }); return g; }
  // Another bike is chosen: its points and pictures go to the chip while the old one is still on the stand, less than 1 MB with every picture, so that none of them comes late
  async feed(hero) {
    const r = this.stage.renderer, S = r.shadowMap, sc = this.scene, L = [...this._plain(hero).children], had = new Set(), T = new Set(), to = this.spare || (this.spare = new THREE.WebGLRenderTarget(4, 4)), next = () => new Promise((ok) => requestAnimationFrame(() => ok())), size = (g) => [g.index, ...Object.values(g.attributes)].reduce((n, a) => { a = a?.data || a; if (!a || had.has(a)) return n; had.add(a); return n + a.array.byteLength; }, 0);
    hero.group.traverse((o) => { if (o.isMesh) for (const m of [].concat(o.material)) for (const t of [m.map, m.normalMap, m.roughnessMap]) if (t?.image && !T.has(t)) T.add(t); }); let n = 0; for (const t of T) { if (!this.on) return; if (r.properties.get(t).__version === t.version) continue; r.initTexture(t); n += (t.image.width || 0) * (t.image.height || 0) * 4; if (n > 7e5) { n = 0; await next(); } }
    while (L.length && this.on) {
      await next(); if (!this.on) return; const g = new THREE.Group(); for (n = 0; L.length && n < 7e5;) { const q = L.shift(); n += size(q.geometry); g.add(q); }
      const old = r.getRenderTarget(), auto = S.autoUpdate, seen = this.seat.visible; for (const p of this.parts) p.visible = false; this.seat.visible = false; S.autoUpdate = false; sc.add(g); r.setRenderTarget(to); r.render(sc, this.low); g.removeFromParent(); r.setRenderTarget(old); S.autoUpdate = auto; this.seat.visible = seen; for (const p of this.parts) p.visible = true;
    }
  }
  // While the menu is still up: these programs, and then once through shadow, soft shadow and mirror image, unseen, because a chip prepares much only when it draws something for the first time. So going in never waits. still() → false: too late
  async warm(hero, still) {
    await this._dark(hero); const world = hero.group.parent; if (this.gone || this.on || !world || !still()) return;
    const r = this.stage.renderer, old = r.getRenderTarget(), c = this.stage.camera, keep = c.clone(false), clear = r.autoClear, ca = r.getClearAlpha(), P = this.parts; this.take(hero); this.update(0, { a: -38, F: { p: [0, 0.55], high: 1.6, wide: 1.2 }, zoom: 1, lift: 0 }, [0, 0, 1, 1]); for (const p of P) p.visible = false; this._under(r); r.setClearColor(0, 0); r.setRenderTarget(this._alike()); r.render(this.scene, this.low); r.setClearColor(0, ca); for (const p of P) p.visible = true;
    { const t = this._alike(new THREE.WebGLRenderTarget(4, 4)), S = r.shadowMap, was = S.autoUpdate; S.autoUpdate = false; this.seat.visible = false; r.setRenderTarget(t); r.render(this.scene, this.low); this.seat.visible = true; S.autoUpdate = was; r.setRenderTarget(old); t.dispose(); }      // and the room itself
    show(hero.group, hero.detail || 'ride'); world.add(hero.group); hero.group.updateMatrixWorld(true); this.hero = this.T = null; c.copy(keep, false); c.updateMatrixWorld(); r.autoClear = clear; r.setRenderTarget(old);
  }

  // Rider and bike come in / go back to the street. who() → the one to show, or null when nobody is wanted any more
  async enter(who) {
    let h = who(); if (!h) return; await Promise.all([this.stage.compile(h.group, this.scene), this._dark(h)]); h = who(); if (!h || this.gone) return; this.on = true; this.take(h);
    U.uExposure.value = this.data.exposure ?? 1; U.uFogP.value.x = 0; const S = SHINE; S.uEnvC.value = this.cube.texture; S.uEnvP.value.set(0, 1, this.cube.texture.userData.lod, 1); S.uGlow.value.set(0, 0.25); S.uMid.value.set(0, this.top + 0.6, 0, 0.4); this.data.amb.forEach((a, i) => S.uAmb.value[i].fromArray(a)); this.T = null;
  }
  take(hero) { this.hero = hero; this.seat.add(hero.group); this.grain = 0; }
  leave(world) { this.on = false; const h = this.hero; this.hero = null; if (h) { world.scene.add(h.group); h.group.updateMatrixWorld(true); } world.look.apply(); world.mirror?.use(); U.uShadowT.value = null; this.stage.camera.clearViewOffset(); }
  // Something was changed on rider or bike: the soft shadow is made anew
  fresh() { this.grain = 0; }

  // Both wheels stand on the plate, the middle between the axles over its centre, whatever slope the start of the map has
  _stand() {
    const h = this.hero, N = h.bike.nodes, A = this._a || (this._a = V()), B = this._b || (this._b = V()), M = this._m || (this._m = new THREE.Matrix4()), Q = this._q || (this._q = new THREE.Quaternion()), I = this._i || (this._i = new THREE.Matrix4()), g = h.group; g.updateMatrixWorld(true); I.copy(g.matrixWorld).invert();
    A.setFromMatrixPosition(N.RearWheel.matrixWorld).applyMatrix4(I); B.setFromMatrixPosition(N.FrontWheel.matrixWorld).applyMatrix4(I); const a = Math.atan2(B.y - A.y, B.x - A.x); Q.setFromAxisAngle(this._z || (this._z = V(0, 0, 1)), -a); A.add(B).multiplyScalar(0.5); M.makeRotationFromQuaternion(Q); this.seat.matrix.copy(M); B.copy(A).applyQuaternion(Q); this.seat.matrix.setPosition(-B.x, 0.354 - B.y, -B.z); /* 6 mm: the tyre gives way below the weight, so it stands on a surface as long as a hand and not on a point */ this.seat.matrixWorldNeedsUpdate = true;
  }
  // The point in the middle of the picture, in the room. at: bone names, x forward and y up from there; p: place on the bike (from the middle between the wheels, above the plate)
  aim(F, to) { const B = this.hero.rig.bones; if (F.at) { to.setFromMatrixPosition(B[F.at[0]].matrixWorld); if (F.at[1]) to.lerp(this._w || (this._w = V()).setFromMatrixPosition(B[F.at[1]].matrixWorld), 0.5); to.y += F.y || 0; if (F.x) { const e = this.turn.matrixWorld.elements; to.x += e[0] * F.x; to.z += e[2] * F.x; } } else to.set(F.p?.[0] || 0, F.p?.[1] ?? 0.55, F.p?.[2] || 0).applyMatrix4(this.turn.matrixWorld); return to; }

  // G: { a: angle of the bike as the camera sees it (0 = from the front, -90 = drive side), F: what to look at, zoom, lift: camera higher or lower }, free: part of the screen that is not covered [left, top, right, bottom], 0..1
  update(dt, G, free) {
    const c = this.stage.camera, w = this.stage.W, h = this.stage.H, asp = c.aspect, F = G.F, t = this.turn, k = this.T ? 1 - Math.exp(-6 * dt) : 1; t.rotation.y = -(G.a + 90) * Math.PI / 180; this._stand(); t.updateMatrixWorld(true); this.u.uTurnI.value.copy(t.matrixWorld).invert();
    { const B = this.hero.rig.bones, u = this.u.uFoot.value.set(0, 0, 0, 0), a = this._f || (this._f = V()), b = this._g || (this._g = V()); if (this.hero.rig.root.visible) for (const s of ['L', 'R']) { const f = B['foot' + s], z = B['toe' + s]; if (!f || !z) continue; a.setFromMatrixPosition(z.matrixWorld).applyMatrix4(this.u.uTurnI.value); if (a.y > 0.07) continue; b.setFromMatrixPosition(f.matrixWorld).applyMatrix4(this.u.uTurnI.value); u.set(a.x * 0.6 + b.x * 0.4, a.z * 0.6 + b.z * 0.4, 0.145, 0.052); } }      // the shoe that stands on the plate
    const T = this.T || (this.T = V()), q = this.aim(F, this._c || (this._c = V())); T.lerp(q, k); this.y = this.y === undefined || k === 1 ? this.eye.y + (F.lift || 0) + G.lift : damp(this.y, this.eye.y + (F.lift || 0) + G.lift, 7, dt); const far = this.eye.z - T.z;
    const span = F.slim ? F.slim + (F.wide - F.slim) * Math.abs(Math.sin(G.a * Math.PI / 180)) : F.wide /* seen along its length the bike is narrow: the camera comes nearer */; let half = Math.max((free[3] - free[1] < 0.3 && F.tight || F.high) / 2 / (free[3] - free[1]), span / 2 / (free[2] - free[0]) / asp) / far / G.zoom; half = this.half = k === 1 ? half : this.half * Math.exp(Math.log(half / this.half) * (1 - Math.exp(-7 * dt))); const cx = free[0] + free[2] - 1, cy = 1 - free[1] - free[3], [wide, up, down] = this.data.frame;
    // the frame may not leave the picture of the room; what the sheet covers does not count (free[4]: share of the height one can see), otherwise the bike stands behind the sheet on a small phone
    const seen = free[4] || 1; half = Math.min(half, wide * 0.99 / asp / (free[2] - free[0] > 0.9 ? 1 : 0.8), (up + down) * 0.49 / seen); let sx = (T.x - this.eye.x) / far - cx * half * asp, sy = (T.y - this.y) / far - cy * half; sy = clamp(sy, -down + half * (2 * seen - 1) * 1.01 + (this.y - this.eye.y) * 0.06, up - half * 1.01);
    c.position.set(this.eye.x, this.y, this.eye.z); c.quaternion.identity(); c.fov = Math.atan(half) * 360 / Math.PI; c.setViewOffset(w, h, sx / (2 * half * asp) * w, -sy / (2 * half) * h, w, h); c.updateMatrixWorld();
    const L = this.low; L.position.set(c.position.x, 2 * this.top - this.y, c.position.z); L.fov = c.fov; L.aspect = asp; L.setViewOffset(w, h, sx / (2 * half * asp) * w, sy / (2 * half) * h, w, h); L.updateMatrixWorld(); this.floor.uLift.value.x = 2 * this.top / far / half / 2; 
    // the mirror image: shape of the screen, a third of a million points; its blur in points for every metre between the ground and the bike
    const px = this.stage.q.lod > 0.5 ? 340e3 : 110e3, fw = Math.round(Math.sqrt(px * asp) / 8) * 8, fh = Math.round(fw / asp / 8) * 8, q1 = fh / (2 * half * far); if (this.flip.width !== fw || this.flip.height !== fh) this.flip.setSize(fw, fh); this.floor.uLift.value.y = 0.11 * q1; this.plate.uLift.value.y = 0.05 * q1;
  }

  render(raw) {
    const S = this.stage, r = S.renderer, sc = this.scene, P = this.parts, old = r.getRenderTarget(), auto = r.shadowMap.autoUpdate, clear = r.autoClear, ca = r.getClearAlpha(); r.info.reset(); for (const p of P) p.visible = false; this._under(r);
    r.setClearColor(0, 0); r.autoClear = true; show(this.hero.group, 'ride'); r.setRenderTarget(this._alike()); r.render(sc, this.low); show(this.hero.group, 'full'); r.setClearColor(0, ca); r.shadowMap.autoUpdate = false; for (const p of P) p.visible = true;
    const l = this.light; this.u.uKeyT.value = l.shadow.map?.depthTexture || null; this.u.uKeyM.value.copy(l.shadow.matrix); this.extra = { calls: r.info.render.calls, tris: r.info.render.triangles }; r.setRenderTarget(old); r.autoClear = clear; S.render(sc, raw, null); r.shadowMap.autoUpdate = auto;
  }
  // Soft shadow of everything on the plate, as light from the whole ceiling throws it: the shadows of many single lamps laid over each other, a few per picture. It turns with the bike.
  // Everything of one lamp has the same depth and is a little nearer than the lamp before: so each covers a point only once. The old shadow stays until the new one is complete, so nothing blinks when a colour changes
  _under(r) {
    if (this.grain >= GRAINS) return; const sc = this.scene, o = this.drop.value, S = r.shadowMap, was = S.autoUpdate; S.autoUpdate = false; r.setRenderTarget(this.made); r.setClearColor(0, 0); sc.overrideMaterial = this.dark; show(this.hero.group, 'ride');
    for (let n = 0; n < this.lamps && this.grain < GRAINS; n++, this.grain++) { const i = (this.grain * 29) % GRAINS, s = Math.sqrt((i + 0.5) / GRAINS) * 0.96, a = i * 2.39996, y = Math.sqrt(1 - s * s); o.set(s * Math.cos(a) / y, s * Math.sin(a) / y, 0.9 - 1.8 * (this.grain + 1) / (GRAINS + 2)); r.autoClear = !this.grain; r.render(sc, this.low); }
    sc.overrideMaterial = null; S.autoUpdate = was; r.autoClear = true; const whole = this.grain >= GRAINS; if (whole) { const t = this.under; this.under = this.made; this.made = t; this.had = true; } this.u.uUnder.value = (this.had ? this.under : this.made).texture;
  }

  dispose() { this.gone = true; for (const p of this.parts) { p.removeFromParent(); p.geometry.dispose(); } for (const m of [...this.own, this.dark]) m.dispose(); this.pic.dispose(); this.flip.dispose(); this.under.dispose(); this.made.dispose(); this.spare?.dispose(); this.cube?.dispose(); this.soft?.dispose(); this.light.shadow.map?.dispose(); this.light.dispose(); }
}
