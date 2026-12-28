// The mirror at the top of the picture: who comes from behind? The camera follows the rider, so whoever chases him is out of the picture until he is very near.
// A small second picture of the street looking back: road, houses and trees as they look from afar (their lists lie ready in the graphics chip, see Placer), sky, the people and the
// moped. It is drawn before the main picture, every second time, into a buffer of its own; then it lies on top of the main picture, left and right as in a real mirror.
import * as THREE from 'three';
import { clamp01, damp, lerp, smooth01 } from '../core/math.js';
import { U } from './globals.js';

const FAR = 85, ROW = ['iA', 'iB', 'iC', 'iT'], BIG = new Set(['roof', 'bridge', 'wall', 'shops', 'large', 'low', 'house', 'gate', 'ramp', 'pergola', 'fountain', 'far']), _c = new THREE.Color(), _c2 = new THREE.Color(), INK = new THREE.Color(0x101417).convertLinearToSRGB(), GO = new THREE.Color(0xff5a2a).convertLinearToSRGB();      // (colours of the interface, as numbers of the screen)
export class Rear {
  constructor(stage, world) {
    this.s = stage; this.w = world; const [w, h] = stage.q.lod > 0.5 ? [432, 243] : [288, 162]; this.on = false; this.k = 0; this.hot = 0; this.odd = 0; this.fresh = false; this.box = null;
    this.rt = new THREE.WebGLRenderTarget(w, h, { samples: 4, resolveDepthBuffer: false, generateMipmaps: false, internalFormat: 'RGBA8' }); this.fit();
    this.cam = new THREE.PerspectiveCamera(34, w / h, 0.35, 5000); this.at = new THREE.Vector3(); this.to = new THREE.Vector3(); this.scene = new THREE.Scene(); this.scene.userData.flat = true; this.scene.matrixWorldAutoUpdate = false; this.flat = new THREE.OrthographicCamera();
    this.m = new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, transparent: true, fog: false, toneMapped: false, uniforms: { t: { value: this.rt.texture }, at: { value: new THREE.Vector4() }, hsize: { value: new THREE.Vector2(74, 42) }, px: { value: 0.4 }, hot: { value: 0 }, ink: { value: INK }, go: { value: GO } },
      vertexShader: 'uniform vec4 at; uniform vec2 hsize; varying vec2 vP; void main() { vP = position.xy * ( hsize + 1.5 ); gl_Position = vec4( at.xy + vP * at.zw, 0.0, 1.0 ); }',
      fragmentShader: `uniform sampler2D t; uniform vec2 hsize; uniform float px, hot; uniform vec3 ink, go; varying vec2 vP;
        float box( vec2 p, vec2 b, float r ) { vec2 q = abs( p ) - b + r; return length( max( q, 0.0 ) ) + min( max( q.x, q.y ), 0.0 ) - r; }
        void main() {
          float d = box( vP, hsize, 13.0 ), rim = 3.0 + hot, glass = 1.0 - smoothstep( - px, px, d + rim ), all = 1.0 - smoothstep( - px, px, d ); vec2 u = vP / hsize * 0.5 + 0.5; u.x = 1.0 - u.x;
          vec3 c = texture2D( t, u ).rgb; c *= 1.0 - 0.42 * smoothstep( - 17.0, - rim, d ); vec3 r = mix( ink, go, hot ); r += 0.16 * ( 1.0 - hot ) * smoothstep( -1.7, -0.5, d ) * smoothstep( 0.2, 0.9, vP.y / hsize.y );
          gl_FragColor = vec4( mix( r, c, glass ), all ); }` });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.m); this.quad.frustumCulled = false; this.quad.matrixAutoUpdate = false; this.scene.add(this.quad);
  }
  // On a buffer three takes other shader programs than on the screen, unless it looks like that of a headset: the same ones have to do, or it would look for them again twice in every picture
  fit() { const post = !!this.s.rt; this.rt.isXRRenderTarget = !post; this.rt.texture.colorSpace = post ? THREE.NoColorSpace : THREE.SRGBColorSpace; }
  // Where on the screen (CSS pixels, [left, top, width, height]); the display measures it, not in every picture
  place(box) { this.box = box; }
  // folk: render/folk.js; more: other things that move (the moped); dark: { k(x), meshes } the tunnel
  bring(folk, more = [], tunnel = null) {
    this.folk = folk;
    const w = this.w; this.tunnel = tunnel; this.live = [w.light, w.light.target, folk?.group, ...more].filter(Boolean); this.pools = w.placer.batches.filter((B) => B.pool && B.far !== 5 && !B.L.every((e) => e.model.unseen) /* a list with nothing but such things is a call for nothing */); this.parts = [...w.street.parts.values()].filter((q) => q.mesh); this.old = new Float64Array((this.pools.length + this.parts.length) * 2);
    this.list = [...this.live, w.street.group, ...this.pools.map((B) => B.meshes[0]), w.sky.mesh]; this.seen = new Uint8Array(this.pools.length); this._solo();
    // the hillside: its stretches (hill.js), or one mesh that knows its triangles between two places (userData.span)
    this.hills = []; w.scene.traverse((o) => { if (o.isMesh && (o.userData.span || (o.userData.xa !== undefined && o.parent?.name === 'Hill'))) this.hills.push(o); }); this.held = new Float64Array(this.hills.length * 3); return this;
  }
  _hills(x) { this.hills.forEach((h, i) => { const G = h.geometry.drawRange, u = h.userData; this.held.set([h.visible ? 1 : 0, G.start, G.count], i * 3); if (u.span) { [G.start, G.count] = u.span(x - FAR, x + 2); h.visible = G.count > 0; } else h.visible = u.xb > x - FAR && u.xa < x + 2; if (this.all) { h.visible = true; this._least(G); } }); return this.hills; }
  // Behind the loading screen nothing lies behind the rider yet; but every material has to be drawn into this picture once, or the chip would finish a handful of shaders at the moment in which
  // somebody comes from behind for the first time: one triangle is enough
  _least(G) { if (this.all && !(G.count > 0)) { G.start = 0; G.count = 3; } }
  // What has no simpler shape for afar is not in those lists (a terrace, a bridge, a row of shops, grass and flowers): one object for the pieces that stand side by side, which never changes
  // either. All pieces of a model lie in one list in the chip. Small things are only seen close by: a tuft of grass that stands 15 m away is two pixels high in this small picture.
  // What stands in a row is one call: the first stretch in view draws the following ones as well, they lie right behind it in the list of the chip (see _rows)
  _solo() {
    if (this.solo) return; const P = this.w.placer, have = new Set(), S = this.solo = []; for (const B of this.pools) for (const e of B.L) have.add(e.model);
    for (const [m, A] of P.lists) {
      if (have.has(m) || !A.length || m.unseen) continue; const b = m.box, big = BIG.has(m.kind), far = big ? FAR : Math.min(32, Math.max(9, 7 * Math.max(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z))), wide = !big && A.length > 8 ? 9 : 0, L = A.filter((e) => m.kind !== 'plant' || A.length < 40 || e.k < 0.55 /* half of the grass does in a picture as wide as two fingers */).sort((a, b) => a.x0 - b.x0), D = new Float32Array(L.length * 16), at = new THREE.InstancedInterleavedBuffer(D, 16);
      L.forEach((e, i) => { D.set(e.m, i * 16); D.set(P._tint(e), i * 16 + 12); }); const row = { model: m, far, S: [], wide: 0 }; S.push(row);
      for (let i = 0; i < L.length;) {
        let j = i + 1, x1 = L[i].x1; while (j < L.length && L[j].x0 < L[i].x0 + wide) x1 = Math.max(x1, L[j++].x1); const s = { o: [], n: j - i, x0: L[i].x0, x1, L: L.slice(i, j) }; row.S.push(s); row.wide = Math.max(row.wide, x1 - s.x0);
        for (const p of (big && m.mini) || m.far || m.parts) {                  // (large things in their simplest shape: this picture shows them as small as the big one does 35 m further on)
          const g = new THREE.InstancedBufferGeometry(); g.setIndex(p.geometry.index); for (const k in p.geometry.attributes) g.setAttribute(k, p.geometry.attributes[k]); ROW.forEach((k, r) => g.setAttribute(k, new THREE.InterleavedBufferAttribute(at, 4, i * 16 + r * 4))); g.instanceCount = j - i;
          const o = new THREE.Mesh(g, p.material); o.name = m.name; o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = p.material.defines.CUT ? 30 : 3; s.o.push(o);
        }
        i = j;
      }
    }
  }
  // What of it is in view between x - far and x + 1. Behind the loading screen (all) every object by itself
  _rows(x, own) {
    for (const R of this.solo) {
      const S = R.S, a = x - R.far; if (this.all) { for (const s of S) for (const o of s.o) { o.geometry.instanceCount = s.n; own.push(o); } continue; }
      let i = 0, k = S.length; { const v = a - R.wide; while (i < k) { const m = (i + k) >> 1; if (S[m].x0 < v) i = m + 1; else k = m; } }
      for (let on = null, n = 0; ; i++) {
        const s = i < S.length && S[i].x0 < x + 1 ? S[i] : null, ok = s && s.x1 > a && whole(s.L); if (ok) { if (!on) { on = s; n = 0; } n += s.n; }
        else if (on) { for (const o of on.o) { o.geometry.instanceCount = n; own.push(o); } on = null; } if (!s) break;
      }
    }
  }
  // Behind the loading screen: once with everything, so that nothing has to be made when he comes
  prime(on) { this.all = !!on; if (on && this.list) { this.was = [this.on, this.k, this.box]; this.on = true; this.k = 1; this.fresh = false; this.box ||= [10, 10, 160, 90]; const w = this.w, x = w.cam?.position.x ?? 0, y = w.track.street(x); this.at.set(x, y + 2, 0); this.to.set(x - 8, y + 1, 0); } else if (this.was) { [this.on, this.k, this.box] = this.was; this.was = null; this.fresh = false; } }
  // Every picture. who: { x, y, z } or null; x, z: the rider
  aim(dt, who, x, z) {
    this.k = damp(this.k, who && this.box ? 1 : 0, who ? 9 : 6, dt); const was = this.on; this.on = this.k > 0.01 && !!this.list; this.gone = !who; if (!who || !this.on) { if (!this.on) this.fresh = false; return; } if (!was) this.fresh = false;
    const T = this.w.track, d = Math.max(0.5, x - who.x), dog = who.kind === 'kopek', turn = dog ? 4.4 : 6, far = d < turn ? Math.max(dog ? 3.4 : 4.6, d) : turn + (d - turn) * (dog ? 0.2 : 0.3), tall = dog ? 1.45 + 0.022 * d : 2.65 + 0.078 * d, cx = who.x + far, A = this.at, B = this.to, k = was ? 1 - Math.exp(-9 * dt) : 1; this.hot = damp(this.hot, d < (who.mode === 'ride' ? 5.5 : 3) ? 1 : 0, 8, dt);
    // tall: so many metres fit into the height of the glass where he is. Whoever chases fills at least a third of it, 30 m behind as well: one has to see at a glance who comes (he was 12 points high on
    // grey paving, and the mirror seemed empty). For that the camera goes nearer to him and draws the picture closer; how far off he is stands below
    this.tall = was ? lerp(this.tall, tall, k) : tall; this.far = was ? lerp(this.far, far, k) : far;
    // (over a log, a table or a roof: never inside of it)
    // (and when he runs along below it: beside it, over the way he is on. Seen from the top there was nothing in the glass but planks)
    // (a roof or a bridge that he takes from above as well is no deck he runs below: `T.drive`. It begins to climb before the next wall comes)
    let over = -1e9; for (let q = -1.2; q < 3.7; q += 0.8) over = Math.max(over, T.top(cx + q)); const way = T.drive((cx + who.x) / 2), rise = (q) => T.top(q) - T.drive(q), deep = Math.min(rise(cx), rise(cx - 2.5)) > (dog ? 1.0 : 1.5) && who.y - T.drive(who.x) < 0.6; this.low = damp(was ? this.low || 0 : 0, deep ? 1 : 0, 7, dt);
    const base = Math.max(lerp(over, Math.max(T.drive(cx), way) + 0.5, this.low), way) + lerp(1.25, 2.0, clamp01((far - 4) / 9));
    // (over every crest and edge between the two one sees his chest: from behind a roof there was nothing in the glass but its wall)
    const eye = who.y + (dog ? 0.4 : 1); let y = base; for (let q = 1.6; q < far; q += 0.6) y = Math.max(y, eye + (T.drive(who.x + q) + 0.15 - eye) * far / q); y = Math.min(y, base + 4);
    // (below the beam of a gate, which hangs 4.2 m above its foot: at that height it filled the glass)
    for (const e of this.gates ||= ['start_gate', 'checkpoint_gate', 'finish_arch'].flatMap((n) => this.w.placer.all(n))) if (e.x > cx - 5 && e.x < cx + 5) y = Math.min(y, Math.max(e.y + 3.1, over + 1));
    const up = 0.2 * tall, side = lerp(lerp(who.z, z, 0.45), who.z + (who.z < z ? -0.35 : 0.35), this.low);      // (he stands a little above the middle: below him lies the label)
    A.set(cx, was ? lerp(A.y, y, y > A.y ? 1 - Math.exp(-14 * dt) : k) : y, was ? lerp(A.z, side, k) : side); const top = who.y + up;
    B.set(who.x, was ? lerp(B.y, top, 1 - Math.exp(-dt * (top > B.y ? 22 : Math.min(22, 9 + 150 * Math.max(0, (B.y - top) / tall - 0.05))))) /* (he leaps, or runs down a flight of stairs: he stays in the glass from head to foot) */ : top, was ? lerp(B.z, who.z, k) : who.z);
  }
  // Gone at once (the pause: its page is written over this place). When the ride goes on it comes down again
  away() { this.on = this.fresh = false; this.k = 0; }
  // Before the main picture
  look(r, scene, force = false) {
    if (!this.on && !force) return; if (!force && this.fresh && (this.gone /* it goes away with its last picture */ || (this.odd ^= 1))) return; this.fresh = true; const c = this.cam, A = this.at, W = this.w, x = A.x, P = this.pools, Q = this.parts, O = this.old, T = this.tunnel, dark = T ? T.k(x - 6) : 0, open = this.all || dark < 0.98;      // (behind the loading screen everything, even where the ride begins in a tunnel)
    c.position.copy(A); c.lookAt(this.to); { const f = this.tall ? 2 * Math.atan(this.tall / 2 / this.far) * 180 / Math.PI : 34; if (Math.abs(f - c.fov) > 0.02) { c.fov = f; c.updateProjectionMatrix(); } } c.updateMatrixWorld(); let o = 0;
    for (let i = 0; i < P.length; i++) { const B = P[i], G = B.meshes[0].geometry.drawRange, R = B.runs[0], S = R.S; O[o++] = G.start; O[o++] = G.count; this.seen[i] = B.meshes[0].visible ? 1 : 0; if (B.gmax === undefined || B.gsig !== B.sig) { B.gsig = B.sig; let g = 0; for (let j = 0; j < R.L.length; j++) g = Math.max(g, R.L[j].x0 - S[j]); B.gmax = g; } let a = first(S, x - (B.rear ||= reach(B)) - B.gmax), b = first(S, x + 2 + R.over); while (a < b && idle(R.L[a], x - B.rear, x + 2)) a++; while (b > a && idle(R.L[b - 1], x - B.rear, x + 2)) b--; G.start = R.at[a]; G.count = Math.max(0, R.at[b] - R.at[a]); this._least(G); B.meshes[0].visible = open && G.count > 0; }
    for (const p of Q) { const G = p.mesh.geometry.drawRange, V = p.P, n = V.length / 12; O[o++] = G.start; O[o++] = G.count; const a = quad(V, n, x - FAR), b = quad(V, n, x + 2); G.start = a * 6; G.count = (b - a) * 6; this._least(G); p.shown = p.mesh.visible; if (!G.count) p.mesh.visible = false; }
    const own = open ? this.list.slice() : this.live.slice(); if (T && (this.all || dark > 0)) own.push(...T.meshes) /* (what is shown of the tunnel lies ahead of the rider: out in the open it is not in a picture that looks back, 13 000 triangles for nothing) */; if (open) this._rows(x, own); if (open) own.push(...this._hills(x));
    const auto = scene.matrixWorldAutoUpdate, sh = r.shadowMap.autoUpdate, to = r.getRenderTarget(); scene.matrixWorldAutoUpdate = false; r.shadowMap.autoUpdate = false;
    r.getClearColor(_c); const alpha = r.getClearAlpha(), F = U.uFogC.value; r.setClearColor(_c2.setRGB(F.x * 0.5, F.y * 0.5, F.z * 0.5), 1);
    this._ahead(x + 1.5);
    const peek = U.uPeekD.value; U.uPeekD.value = 0; try { r.setRenderTarget(this.rt); r.clear(); this.s.quick.render(scene, c, own); } finally {
      U.uPeekD.value = peek; for (const o of this.hid) o.visible = true;
      scene.matrixWorldAutoUpdate = auto; r.shadowMap.autoUpdate = sh; r.setClearColor(_c, alpha); r.setRenderTarget(to); o = 0; for (let i = 0; i < P.length; i++) { const M = P[i].meshes[0], G = M.geometry.drawRange; G.start = O[o++]; G.count = O[o++]; M.visible = !!this.seen[i]; } for (const p of Q) { const G = p.mesh.geometry.drawRange; G.start = O[o++]; G.count = O[o++]; p.mesh.visible = p.shown; }
      if (open) this.hills.forEach((h, i) => { const G = h.geometry.drawRange, k = this.held; h.visible = k[i * 3] > 0; G.start = k[i * 3 + 1]; G.count = k[i * 3 + 2]; });
    }
  }
  // Who stands ahead of the rider, and slippers that fly there, cannot be in a picture that looks back: they were worked out for nothing, up to 7 500 triangles each. Shown again after this picture
  _ahead(v) {
    const H = this.hid || (this.hid = []), F = this.folk; H.length = 0; if (!F || this.all) return;
    for (const k in F.pool) for (const o of F.pool[k]) if (o.root.visible && o.root.position.x > v) { o.root.visible = false; H.push(o.root); }
    for (const k in F.shots) { const o = F.shots[k], M = o.instanceMatrix.array; let on = !o.visible; for (let i = 0; i < o.count && !on; i++) on = M[i * 16 + 12] <= v; if (!on) { o.visible = false; H.push(o); } }
  }
  // After it. css: size of the picture in CSS pixels
  draw(r, css, dpr) {
    if (!this.on || !this.box) return; const [x, y, w, h] = this.box, u = this.m.uniforms, k = smooth01(this.k), [W, H] = css; u.hsize.value.set(w / 2, h / 2); u.px.value = 0.75 / dpr; u.hot.value = this.hot; u.at.value.set((x + w / 2) / W * 2 - 1, 1 - (y + h / 2 - (1 - k) * (y + h + 6)) / H * 2, 2 / W, 2 / H);
    const auto = r.autoClear; r.autoClear = false; r.render(this.scene, this.flat); r.autoClear = auto;
  }
  dispose() { for (const R of this.solo || []) for (const s of R.S) for (const o of s.o) { const g = o.geometry; for (const k in g.attributes) if (!ROW.includes(k)) g.deleteAttribute(k); g.setIndex(null); g.dispose(); } this.solo = null; this.rt.dispose(); this.m.dispose(); this.quad.geometry.dispose(); this.on = false; this.list = null; }
}
// How far back a list of things that lie together is shown: houses, trees and people all the way, crates, bins and bicycles only as far as they are more than a few points high in this small picture (like _solo)
const idle = (e, a, b) => e.model.unseen || e.x1 <= a || e.x0 >= b;      // (stands beyond the picture or never belongs in it: left out at both ends of a list, up to 15 000 triangles)
const reach = (B) => { let far = 0; for (const { model: m } of B.L) { const b = m.box; far = Math.max(far, BIG.has(m.kind) || m.card ? FAR : /^(tree|crowd|plant)$/.test(m.kind) ? 60 : Math.min(60, Math.max(10, 10 * Math.max(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z)))); if (far === FAR) break; } return far; };
const whole = (L) => { for (let i = 0; i < L.length; i++) if (!L[i].on || L[i].off) return false; return true; };
// First place in a rising list whose value is above v
function first(S, v) { let a = 0, b = S.length; while (a < b) { const m = (a + b) >> 1; if (S[m] > v) b = m; else a = m + 1; } return a; }
// The same for the plates of the street (12 numbers each, the first is their x)
function quad(P, n, v) { let a = 0, b = n; while (a < b) { const m = (a + b) >> 1; if (P[m * 12] > v) b = m; else a = m + 1; } return a; }
