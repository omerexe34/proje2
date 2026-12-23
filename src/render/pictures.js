// Pictures of the models on the graphics chip. A file only keeps its small WebP (core/assets.js); put() unpacks a picture, sends it to the chip and
// lets the unpacked copy go. Phones get it in the packed formats every phone reads directly (ETC2 and EAC: a quarter or an eighth of the memory, and
// faster to read). There is no file for that: a small shader packs every picture while loading, about a millisecond each.
//   await pictures.put(roots, { max: 1024 }) everything below these objects (or a list of textures); max: longest side that is kept
//   pictures.sweep(roots)                    frees all pictures that nothing below the roots uses any more
// (A material may show the pictures of others, too: `joins`, bikeOne.js.)
// What a picture is for decides how it is stored: normal map → two channels, PAINT_ mask → 16 bits (clean edges between colours), everything else → ETC2.
import * as THREE from 'three';
import { decode } from '../core/assets.js';

const W = 1024;                                                       // texels per row of the packing target; one texel holds 16 bytes
const VS = '#version 300 es\nvoid main(){ gl_Position = vec4( vec2( ( gl_VertexID << 1 ) & 2, gl_VertexID & 2 ) * 2.0 - 1.0, 0.0, 1.0 ); }';
const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; uniform sampler2D t; uniform int lod; uniform bool srgb;
vec4 texel( ivec2 p ){ vec4 c = texelFetch( t, clamp( p, ivec2( 0 ), textureSize( t, lod ) - 1 ), lod ); if( srgb ) c.rgb = mix( c.rgb * 12.92, 1.055 * pow( max( c.rgb, 1e-5 ), vec3( 1.0 / 2.4 ) ) - 0.055, step( 0.0031308, c.rgb ) ); return c; }`;
const PACK = HEAD + `
uniform int mode, wide; uniform vec3 wt; out uvec4 o; vec3 C[ 16 ];
const ivec2 M[ 8 ] = ivec2[]( ivec2( 2, 8 ), ivec2( 5, 17 ), ivec2( 9, 29 ), ivec2( 13, 42 ), ivec2( 18, 60 ), ivec2( 24, 80 ), ivec2( 33, 106 ), ivec2( 47, 183 ) );
const ivec4 L[ 8 ] = ivec4[]( ivec4( 3, 6, 9, 15 ), ivec4( 2, 5, 8, 13 ), ivec4( 2, 4, 6, 13 ), ivec4( 3, 7, 9, 11 ), ivec4( 2, 6, 8, 10 ), ivec4( 2, 4, 8, 10 ), ivec4( 1, 2, 3, 10 ), ivec4( 3, 5, 7, 9 ) );      // EAC: steps down …
const ivec4 H[ 8 ] = ivec4[]( ivec4( 2, 5, 8, 14 ), ivec4( 1, 4, 7, 12 ), ivec4( 1, 3, 5, 12 ), ivec4( 2, 6, 8, 10 ), ivec4( 1, 5, 7, 9 ), ivec4( 1, 3, 7, 9 ), ivec4( 0, 1, 2, 9 ), ivec4( 2, 4, 6, 8 ) );        // … and up
const uint N[ 8 ] = uint[]( 0u, 2u, 3u, 5u, 8u, 10u, 13u, 15u );
uint swap( uint v ){ return ( v >> 24 ) | ( ( v >> 8 ) & 0xff00u ) | ( ( v << 8 ) & 0xff0000u ) | ( v << 24 ); }
vec3 up( ivec3 q, int bits ){ return vec3( bits == 4 ? q * 17 : ( q << 3 ) | ( q >> 2 ) ); }
// one half of a block: best table for a base colour; → error, table, and the two bits of every pixel
void side( vec3 base, bool flip, int k, out float best, out int table, out uint bits ){
  float far = 0.0; for( int j = 0; j < 8; j++ ){ int i = flip ? ( j >> 1 ) * 4 + ( j & 1 ) + k * 2 : ( ( j >> 2 ) + k * 2 ) * 4 + ( j & 3 ); far = max( far, abs( dot( C[ i ] - base, wt ) ) ); }
  int near = 0; for( int m = 0; m < 7; m++ ) if( far > float( M[ m ].y ) * 1.12 ) near = m + 1; best = 1e12; table = 0; bits = 0u;      // the table whose large step reaches the farthest pixel, and its neighbours
  for( int m = max( near - 1, 0 ); m < min( near + 2, 8 ); m++ ){ float a = float( M[ m ].x ), b = float( M[ m ].y ), e = 0.0; uint u = 0u;
    for( int j = 0; j < 8; j++ ){ int x = flip ? j >> 1 : ( j >> 2 ) + k * 2, y = flip ? ( j & 1 ) + k * 2 : j & 3, i = x * 4 + y; vec3 c = C[ i ]; float d = dot( c - base, wt ); bool big = abs( d ) > ( a + b ) * 0.5, neg = d < 0.0;
      vec3 q = clamp( base + ( big ? b : a ) * ( neg ? -1.0 : 1.0 ), 0.0, 255.0 ) - c; e += dot( q * q, wt ); if( big ) u |= 1u << i; if( neg ) u |= 65536u << i; }
    if( e < best ){ best = e; table = m; bits = u; } }
}
uvec2 colour( ivec2 at ){
  vec3 lo = vec3( 255.0 ), hi = vec3( 0.0 ), S[ 4 ]; for( int q = 0; q < 4; q++ ) S[ q ] = vec3( 0.0 );
  for( int x = 0; x < 4; x++ ) for( int y = 0; y < 4; y++ ){ vec3 c = texel( at + ivec2( x, y ) ).rgb * 255.0; C[ x * 4 + y ] = c; lo = min( lo, c ); hi = max( hi, c ); S[ ( x >> 1 ) * 2 + ( y >> 1 ) ] += c / 8.0; }
  // a smooth slope: three corner colours, no steps at all
  vec3 mean = ( S[ 0 ] + S[ 1 ] + S[ 2 ] + S[ 3 ] ) * 0.5, gx = vec3( 0.0 ), gy = vec3( 0.0 ); for( int i = 0; i < 16; i++ ){ gx += C[ i ] * ( float( i >> 2 ) - 1.5 ); gy += C[ i ] * ( float( i & 3 ) - 1.5 ); } gx /= 20.0; gy /= 20.0;
  vec3 k = vec3( 63.0, 127.0, 63.0 ), c0 = mean - 1.5 * ( gx + gy ); ivec3 O = ivec3( clamp( c0 / 255.0, 0.0, 1.0 ) * k + 0.5 ), X = ivec3( clamp( ( c0 + 4.0 * gx ) / 255.0, 0.0, 1.0 ) * k + 0.5 ), Y = ivec3( clamp( ( c0 + 4.0 * gy ) / 255.0, 0.0, 1.0 ) * k + 0.5 );
  #define WIDE( q ) ivec3( ( q.r << 2 ) | ( q.r >> 4 ), ( q.g << 1 ) | ( q.g >> 6 ), ( q.b << 2 ) | ( q.b >> 4 ) )
  ivec3 o8 = WIDE( O ), x8 = WIDE( X ), y8 = WIDE( Y ); float best = 0.0; for( int i = 0; i < 16; i++ ){ vec3 q = vec3( clamp( ( ( i >> 2 ) * ( x8 - o8 ) + ( i & 3 ) * ( y8 - o8 ) + 4 * o8 + 2 ) >> 2, 0, 255 ) ) - C[ i ]; best += dot( q * q, wt ); }
  uint h = ( uint( O.r ) << 25 ) | ( uint( O.g >> 6 ) << 24 ) | ( uint( O.g & 63 ) << 17 ) | ( uint( O.b >> 5 ) << 16 ) | ( uint( ( O.b >> 3 ) & 3 ) << 11 ) | ( uint( O.b & 7 ) << 7 ) | ( uint( X.r >> 1 ) << 2 ) | 2u | uint( X.r & 1 );
  h |= ( ( h >> 30 & 1u ) ^ 1u ) << 31; h |= ( ( h >> 22 & 1u ) ^ 1u ) << 23; { uint a = h >> 12 & 1u, b = h >> 11 & 1u, c = h >> 9 & 1u, d = h >> 8 & 1u, over = ( a & c ) | ( ( a ^ 1u ) & b & c & d ) | ( a & b & ( c ^ 1u ) & d ); h |= over == 1u ? 7u << 13 : 1u << 10; }
  uvec2 r = uvec2( h, ( uint( X.g ) << 25 ) | ( uint( X.b ) << 19 ) | ( uint( Y.r ) << 13 ) | ( uint( Y.g ) << 6 ) | uint( Y.b ) );
  if( best < 20.0 || dot( hi - lo, vec3( 1.0 ) ) < 3.0 ) return uvec2( swap( r.x ), swap( r.y ) );
  for( int f = 0; f < 2; f++ ){
    vec3 A = f == 0 ? S[ 0 ] + S[ 1 ] : S[ 0 ] + S[ 2 ], B = f == 0 ? S[ 2 ] + S[ 3 ] : S[ 1 ] + S[ 3 ]; ivec3 a = ivec3( A * 31.0 / 255.0 + 0.5 ), b = ivec3( B * 31.0 / 255.0 + 0.5 ), d = b - a; bool dif = all( greaterThanEqual( d, ivec3( -4 ) ) ) && all( lessThanEqual( d, ivec3( 3 ) ) );
    if( ! dif ){ a = ivec3( A / 17.0 + 0.5 ); b = ivec3( B / 17.0 + 0.5 ); } float e1, e2; int t1, t2; uint u1 = 0u, u2 = 0u; side( up( a, dif ? 5 : 4 ), f == 1, 0, e1, t1, u1 ); if( e1 >= best ) continue; side( up( b, dif ? 5 : 4 ), f == 1, 1, e2, t2, u2 ); if( e1 + e2 >= best ) continue; best = e1 + e2;
    uvec3 p = uvec3( a ), q = uvec3( dif ? d & 7 : b ); r = uvec2( ( dif ? ( p.r << 27 ) | ( q.r << 24 ) | ( p.g << 19 ) | ( q.g << 16 ) | ( p.b << 11 ) | ( q.b << 8 ) | 2u : ( p.r << 28 ) | ( q.r << 24 ) | ( p.g << 20 ) | ( q.g << 16 ) | ( p.b << 12 ) | ( q.b << 8 ) ) | ( uint( t1 ) << 5 ) | ( uint( t2 ) << 2 ) | uint( f ), u1 | u2 );
  } return uvec2( swap( r.x ), swap( r.y ) );
}
// one channel in 8 bytes: a base value, a step size and eight levels
uvec2 single( ivec2 at, int ch ){
  float V[ 16 ], lo = 255.0, hi = 0.0; for( int i = 0; i < 16; i++ ){ float v = texel( at + ivec2( i >> 2, i & 3 ) )[ ch ] * 255.0; V[ i ] = v; lo = min( lo, v ); hi = max( hi, v ); }
  if( hi - lo < 1.5 ){ uint b = uint( ( lo + hi ) * 0.5 + 0.5 ); return uvec2( swap( ( b << 24 ) | ( 1u << 20 ) | ( 13u << 16 ) | 0x9249u ), swap( 0x24924924u ) ); }
  float best = 1e12; int bt = 0, bm = 1, bb = 0; for( int k = 0; k < 8; k++ ){ ivec4 l = L[ k ], h = H[ k ]; int m = clamp( int( ( hi - lo ) / float( l.w + h.w ) + 0.5 ), 1, 15 ), b = clamp( int( ( lo + hi + float( ( l.w - h.w ) * m ) ) * 0.5 + 0.5 ), 0, 255 ); float e = 0.0, s = float( m );
    for( int i = 0; i < 16; i++ ){ float v = V[ i ] - float( b ); vec4 d = abs( v < 0.0 ? - v - vec4( l ) * s : v - vec4( h ) * s ); float q = min( min( d.x, d.y ), min( d.z, d.w ) ); e += q * q; } if( e < best ){ best = e; bt = k; bm = m; bb = b; } }
  uint x = ( uint( bb ) << 24 ) | ( uint( bm ) << 20 ) | ( N[ bt ] << 16 ), y = 0u; for( int i = 0; i < 16; i++ ){ float v = V[ i ] - float( bb ); vec4 d = abs( v < 0.0 ? - v - vec4( L[ bt ] * bm ) : v - vec4( H[ bt ] * bm ) ); float q = min( min( d.x, d.y ), min( d.z, d.w ) ); uint n = ( q == d.x ? 0u : q == d.y ? 1u : q == d.z ? 2u : 3u ) + ( v < 0.0 ? 0u : 4u ); int s = 45 - 3 * i; if( s >= 32 ) x |= n << ( s - 32 ); else { y |= n << s; if( s > 29 ) x |= n >> ( 32 - s ); } }
  return uvec2( swap( x ), swap( y ) );
}
void main(){ int n = int( gl_FragCoord.y ) * ${W} + int( gl_FragCoord.x ); if( mode == 0 ){ ivec2 a = ivec2( n * 2 % wide, n * 2 / wide ) * 4, b = ivec2( ( n * 2 + 1 ) % wide, ( n * 2 + 1 ) / wide ) * 4; o = uvec4( colour( a ), colour( b ) ); } else { ivec2 a = ivec2( n % wide, n / wide ) * 4; o = mode == 1 ? uvec4( single( a, 3 ), colour( a ) ) : uvec4( single( a, 0 ), single( a, 1 ) ); } }`;
const COPY = HEAD + `
uniform float levels, alpha; uniform bool lin; out vec4 o; void main(){ ivec2 p = ivec2( gl_FragCoord.xy ); vec4 c = texel( p ); if( levels > 0.0 ){ float d = float( ( ( p.x ^ p.y ) & 1 ) * 2 + ( p.y & 1 ) ) / 4.0 - 0.375; c = clamp( c + d * vec4( vec3( 1.0 / levels ), 1.0 / alpha ) * step( 0.02, c ) * step( c, vec4( 0.98 ) ), 0.0, 1.0 ); }
  if( lin ) c.rgb = mix( c.rgb / 12.92, pow( ( c.rgb + 0.055 ) / 1.055, vec3( 2.4 ) ), step( 0.04045, c.rgb ) ); o = c; }`;

const MAPS = { map: 'colour', emissiveMap: 'colour', normalMap: 'normal', aoMap: 'data', roughnessMap: 'data', metalnessMap: 'data', alphaMap: 'data' };
const TESTS = [['colour', false, false], ['colour', true, true], ['normal', false, false]];

export class Pictures {
  constructor(renderer) {
    this.r = renderer; this.g = renderer.getContext(); this.live = new Map(); this.line = Promise.resolve(); this.bytes = 0; this.programs = {};      // live: picture (source) → { tex, bytes, spec, users }
    const x = this.g.getExtension('WEBGL_debug_renderer_info'); this.soft = !!x && /swiftshader|llvmpipe|software|basic render/i.test(this.g.getParameter(x.UNMASKED_RENDERER_WEBGL)) && !/[?&]pack=1/.test(globalThis.location?.search || '');      // a computer without graphics chip would need minutes for the packing
    renderer.domElement.addEventListener('webglcontextlost', () => { this.live.clear(); this.programs = {}; this.pool = this.fb = this.pbo = this.out = null; this.bytes = 0; this.packs = undefined; });
  }
  // Can this device pack? Three small pictures are packed, drawn and compared; whoever fails keeps plain pictures
  ready() {
    if (this.packs !== undefined) return this.packs; const g = this.g; this.packs = false; if (this.soft || !g.getExtension('WEBGL_compressed_texture_etc')) return false;
    try {
      const n = 32, px = new Uint8Array(n * n * 4); for (let i = 0; i < n * n; i++) { const x = i % n, y = i / n | 0; px[i * 4] = 40 + x * 5; px[i * 4 + 1] = 60 + y * 4 + (x > 15 ? 30 : 0); px[i * 4 + 2] = 200 - x * 3; px[i * 4 + 3] = y > 15 ? 255 - x * 4 : 255; }
      for (const cpu of [false, true]) { this.cpu = cpu; if (TESTS.every(([kind, alpha, srgb]) => {
        const src = this._upload({ width: n, height: n, px }), T = this._pack(src, n, n, 0, { kind, alpha, srgb }), dst = this._target(n, n), got = new Uint8Array(n * n * 4); this._draw('copy', COPY, T.tex, 0, dst, n, n, { levels: 0, alpha: 0, lin: false, srgb }); g.readPixels(0, 0, n, n, g.RGBA, g.UNSIGNED_BYTE, got);
        g.deleteTexture(T.tex); g.deleteTexture(src); g.deleteTexture(dst); let e = 0; const ch = kind === 'normal' ? 2 : 3; for (let i = 0; i < n * n; i++) for (let c = 0; c < ch; c++) e += Math.abs(got[i * 4 + c] - px[i * 4 + c]); if (alpha) for (let i = 0; i < n * n; i++) e += Math.abs(got[i * 4 + 3] - px[i * 4 + 3]); this.err = (this.err || []).concat(+(e / n / n / ch).toFixed(2)); return e / n / n / ch < 5; })) { this.packs = true; break; } }
    } catch (e) { console.warn('pictures: ' + e.message); } while (g.getError()); this._free(); this.r.resetState(); return this.packs;
  }

  // ---- what is where -------------------------------------------------------------------------------------------------------
  // Every picture below the roots with its use: texture → { kind, alpha, srgb }; pieces that are switched off only with `all`
  find(roots, all = false) {
    const out = new Map();
    const add = (t, kind, paint) => { if (!t?.isTexture || t.isRenderTargetTexture || t.isDataTexture || t.isCanvasTexture || t.isDepthTexture || !(t.source.file || t.image?.src)) return; if (!out.has(t)) out.set(t, { kind: paint && kind === 'colour' ? 'mask' : kind, alpha: t.source.file ? t.source.file.alpha : true, srgb: !paint && t.colorSpace === THREE.SRGBColorSpace, mips: t.generateMipmaps }); };
    const mat = (m) => { if (!m) return; m.joins?.forEach(mat); for (const k in MAPS) if (m[k]) add(m[k], MAPS[k], k === 'map' && m.name.startsWith('PAINT_')); for (const u of Object.values(m.uniforms || {})) add(u?.value, 'colour'); };
    for (const r of [].concat(roots)) { if (r?.isTexture) add(r, 'colour'); else if (r?.isMaterial) mat(r); else r?.traverse((o) => { if (o.visible || !o.isMesh || all) for (const m of [].concat(o.material || [])) mat(m); }); } return out;
  }
  // Brings pictures to the chip, one after the other, never more than `slice` ms at a time. on(share), stop() → true: leave it
  put(roots, { max = 4096, plain = !this.ready(), slice = 8, on, stop } = {}) {
    const go = async () => {
      const jobs = [...this.find(roots)].filter(([t, s]) => this._needs(t, s, max, plain)); if (!jobs.length) { this.r.resetState(); return; }
      const ahead = [], r = this.r, rest = () => { r.resetState(); dirty = false; }; let t0 = performance.now(), i = 0, dirty = false; const next = () => { const j = jobs[i++]; if (j) ahead.push([...j, this._from(j[0], j[1], max, plain) ? null : decode(j[0], max).catch((e) => e)]); return !!j; }; while (ahead.length < 4 && next());
      for (let n = 0; ahead.length; n++) {
        const [t, s, wait] = ahead.shift(); next(); let img = null; if (wait) { if (dirty) rest(); img = await wait; if (img instanceof Error) { console.warn(`picture ${t.name}: ${img.message}`); continue; } } if (stop?.() || r.getContext().isContextLost()) { img?.close?.(); for (const a of ahead) a[2]?.then((b) => b.close?.()); break; }
        if (this._needs(t, s, max, plain)) { dirty = true; try { this._store(t, s, max, plain, img); } catch (e) { console.warn(`picture ${t.name}: ${e.message}`); } } img?.close?.(); on?.((n + 1) / jobs.length);
        if (performance.now() - t0 > slice) { rest(); await new Promise((ok) => (document.hidden ? setTimeout(ok, 0) : requestAnimationFrame(() => ok()))); t0 = performance.now(); }
      } this._free(); rest();
    }; return (this.line = this.line.then(go, go));
  }
  _drops(w, h, max) { let d = 0; while (Math.max(w, h) >> d > max && Math.min(w, h) >> d > 64) d++; return d; }
  _needs(t, s, max, plain) { const l = this.live.get(t.source); if (!l || l.kind !== s.kind || l.srgb !== s.srgb || l.plain !== (plain || !!t.userData.plain) || l.drop !== this._drops(l.w0, l.h0, max)) return true; if (!l.users.has(t) || !t.sourceTexture) this._bind(t, l); return false; }
  // The picture on the chip can be the source itself when it is large enough and not packed for another use
  _from(t, s, max, plain) { const l = this.live.get(t.source); return !!l && l.drop <= this._drops(l.w0, l.h0, max) && (l.plain ? l.kind !== 'normal' || s.kind === 'normal' : l.kind === s.kind && !plain) && l.srgb === s.srgb; }
  _store(t, s, max, plain, img) {
    plain = plain || !!t.userData.plain; const old = this.live.get(t.source); if (!img && !old) return; const w = img && (img.naturalWidth || img.width), h = img && (img.naturalHeight || img.height), [w0, h0] = img ? img.full || [w, h] : [old.w0, old.h0], drop = this._drops(w0, h0, max);
    const T = img ? this._pack(this._upload(img, w, h), w, h, Math.max(0, drop - Math.round(Math.log2(w0 / w))), { ...s, plain }) : this._pack(old.tex, old.w, old.h, drop - old.drop, { ...s, plain, un: old.srgb }); this._drop(t.source);
    const l = { ...T, kind: s.kind, srgb: s.srgb, plain, drop, w0, h0, users: new Set() }; this.live.set(t.source, l); this.bytes += l.bytes; for (const u of old?.users || []) this._bind(u, l); this._bind(t, l);
  }
  _bind(t, l) {
    const g = this.g, x = this.r.extensions.get('EXT_texture_filter_anisotropic'); l.users.add(t); t.isExternalTexture = true; t.sourceTexture = l.tex; if (l.kind === 'normal') t.format = l.plain ? THREE.RGFormat : THREE.RG11_EAC_Format;
    g.activeTexture(g.TEXTURE0); g.bindTexture(g.TEXTURE_2D, l.tex); const wrap = (v) => (v === THREE.RepeatWrapping ? g.REPEAT : v === THREE.MirroredRepeatWrapping ? g.MIRRORED_REPEAT : g.CLAMP_TO_EDGE); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, wrap(t.wrapS)); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, wrap(t.wrapT));
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, l.levels > 1 ? g.LINEAR_MIPMAP_LINEAR : g.LINEAR); if (x) g.texParameterf(g.TEXTURE_2D, x.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(t.anisotropy || 1, this.r.capabilities.getMaxAnisotropy()));
    if (!t._freed) { t._freed = true; t.addEventListener('dispose', () => { const q = this.live.get(t.source); if (q?.users.delete(t) && !q.users.size) this._drop(t.source); t.sourceTexture = null; }); }
  }
  _drop(source) { const l = this.live.get(source); if (!l) return; this.live.delete(source); this.g.deleteTexture(l.tex); this.bytes -= l.bytes; }
  // Frees what nothing below these objects needs, after everything that is under way. roots() → list, or null: not now. A picture that is wanted again is unpacked again by put()
  sweep(roots) {
    return (this.line = this.line.then(() => { const R = roots(); if (!R) return; const keep = new Set([...this.find(R, true).keys()].map((t) => t.source)); for (const [s, l] of [...this.live]) if (!keep.has(s)) { for (const t of l.users) t.sourceTexture = null; this._drop(s); } this.r.resetState(); }));
  }
  // True when all pictures of a material are there
  has(m) { if (m.joins?.some((q) => !this.has(q))) return false; for (const k in MAPS) if (m[k]?.source.file && !m[k].sourceTexture) return false; return !m.uniforms?.map?.value?.source?.file || !!m.uniforms.map.value.sourceTexture; }

  // ---- graphics chip -------------------------------------------------------------------------------------------------------
  // Unpacked picture with all smaller sizes, in a texture that is used again for the next picture of the same size
  _upload(img, w = img.width, h = img.height) {
    const g = this.g, P = this.pool || (this.pool = new Map()), k = w + 'x' + h; let tex = img.px ? null : P.get(k); g.activeTexture(g.TEXTURE0); if (!tex) { for (const [q, x] of P) if (P.size > 2) { g.deleteTexture(x); P.delete(q); } tex = g.createTexture(); g.bindTexture(g.TEXTURE_2D, tex); g.texStorage2D(g.TEXTURE_2D, Math.floor(Math.log2(Math.max(w, h))) + 1, g.RGBA8, w, h); if (!img.px) P.set(k, tex); } g.bindTexture(g.TEXTURE_2D, tex);
    g.bindBuffer(g.PIXEL_UNPACK_BUFFER, null); g.pixelStorei(g.UNPACK_FLIP_Y_WEBGL, false); g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); g.pixelStorei(g.UNPACK_COLORSPACE_CONVERSION_WEBGL, g.NONE); g.pixelStorei(g.UNPACK_ALIGNMENT, 4); for (const q of [g.UNPACK_ROW_LENGTH, g.UNPACK_SKIP_ROWS, g.UNPACK_SKIP_PIXELS]) g.pixelStorei(q, 0);
    if (img.px) g.texSubImage2D(g.TEXTURE_2D, 0, 0, 0, w, h, g.RGBA, g.UNSIGNED_BYTE, img.px); else g.texSubImage2D(g.TEXTURE_2D, 0, 0, 0, g.RGBA, g.UNSIGNED_BYTE, img); g.generateMipmap(g.TEXTURE_2D); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.NEAREST_MIPMAP_NEAREST); return tex;
  }
  _pack(src, W0, H0, drop, { kind, alpha, srgb, mips = true, plain = false, un = false }) {
    const g = this.g, w = Math.max(1, W0 >> drop), h = Math.max(1, H0 >> drop), levels = mips ? Math.floor(Math.log2(Math.max(w, h))) + 1 : 1, tex = g.createTexture(), size = (l) => [Math.max(1, w >> l), Math.max(1, h >> l)]; let bytes = 0; g.activeTexture(g.TEXTURE0); g.bindTexture(g.TEXTURE_2D, tex);
    if (plain || kind === 'mask') {
      const [f, per, lv, al] = plain ? (kind === 'normal' ? [g.RG8, 2, 0, 0] : [srgb ? g.SRGB8_ALPHA8 : g.RGBA8, 4, 0, 0]) : alpha ? [g.RGBA4, 2, 15, 15] : [g.RGB5_A1, 2, 31, 1]; g.texStorage2D(g.TEXTURE_2D, levels, f, w, h);
      for (let l = 0; l < levels; l++) { const [a, b] = size(l); this._draw('copy', COPY, src, l + drop, [tex, l], a, b, { levels: lv, alpha: al, lin: srgb, srgb: un }); bytes += a * b * per; } return { tex, w, h, levels, bytes };
    }
    const [f, mode, per] = kind === 'normal' ? [0x9272, 2, 16] : alpha ? [srgb ? 0x9279 : 0x9278, 1, 16] : [srgb ? 0x9275 : 0x9274, 0, 8]; g.texStorage2D(g.TEXTURE_2D, levels, f, w, h); const wt = kind === 'data' ? [0.34, 0.33, 0.33] : [0.3, 0.52, 0.18]; if (!this.pbo) this.pbo = g.createBuffer();
    for (let l = 0; l < levels; l++) {
      const [a, b] = size(l), wide = (a + 3) >> 2, n = wide * ((b + 3) >> 2) * per, rows = Math.ceil(n / 16 / W), cols = rows > 1 ? W : Math.ceil(n / 16); if (!this.out || this.outH < rows) { if (this.out) g.deleteTexture(this.out); this.out = g.createTexture(); this.outH = Math.max(rows, 128); g.bindTexture(g.TEXTURE_2D, this.out); g.texStorage2D(g.TEXTURE_2D, 1, g.RGBA32UI, W, this.outH); g.bindBuffer(g.PIXEL_PACK_BUFFER, this.pbo); g.bufferData(g.PIXEL_PACK_BUFFER, W * this.outH * 16, g.STREAM_COPY); g.bindBuffer(g.PIXEL_PACK_BUFFER, null); }
      this._draw('pack', PACK, src, l + drop, this.out, cols, rows, { mode, wide, wt, srgb: un }); g.bindTexture(g.TEXTURE_2D, tex);
      if (this.cpu) { const u = new Uint32Array(cols * rows * 4); g.readPixels(0, 0, cols, rows, g.RGBA_INTEGER, g.UNSIGNED_INT, u); g.compressedTexSubImage2D(g.TEXTURE_2D, l, 0, 0, a, b, f, new Uint8Array(u.buffer, 0, n)); }
      else { g.bindBuffer(g.PIXEL_PACK_BUFFER, this.pbo); g.readPixels(0, 0, cols, rows, g.RGBA_INTEGER, g.UNSIGNED_INT, 0); g.bindBuffer(g.PIXEL_PACK_BUFFER, null); g.bindBuffer(g.PIXEL_UNPACK_BUFFER, this.pbo); g.compressedTexSubImage2D(g.TEXTURE_2D, l, 0, 0, a, b, f, n, 0); g.bindBuffer(g.PIXEL_UNPACK_BUFFER, null); }
      bytes += n;
    } return { tex, w, h, levels, bytes };
  }
  _target(w, h) { const g = this.g, t = g.createTexture(); g.bindTexture(g.TEXTURE_2D, t); g.texStorage2D(g.TEXTURE_2D, 1, g.RGBA8, w, h); return t; }
  _draw(name, frag, src, lod, to, w, h, U) {
    const g = this.g; let P = this.programs[name]; if (!P) { const p = g.createProgram(); for (const [k, s] of [[g.VERTEX_SHADER, VS], [g.FRAGMENT_SHADER, frag]]) { const q = g.createShader(k); g.shaderSource(q, s); g.compileShader(q); g.attachShader(p, q); g.deleteShader(q); } g.linkProgram(p); if (!g.getProgramParameter(p, g.LINK_STATUS)) throw new Error(g.getProgramInfoLog(p) || g.getAttachedShaders(p).map((q) => g.getShaderInfoLog(q)).join(' ') || 'shader'); P = this.programs[name] = { p, at: {} }; }
    const at = (n) => (n in P.at ? P.at[n] : (P.at[n] = g.getUniformLocation(P.p, n))); if (!this.fb) { this.fb = g.createFramebuffer(); this.vao = g.createVertexArray(); } g.useProgram(P.p); g.bindVertexArray(this.vao); g.bindFramebuffer(g.FRAMEBUFFER, this.fb); const [tt, tl] = Array.isArray(to) ? to : [to, 0]; g.framebufferTexture2D(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.TEXTURE_2D, tt, tl);
    for (const s of [g.BLEND, g.DEPTH_TEST, g.SCISSOR_TEST, g.CULL_FACE, g.STENCIL_TEST, g.SAMPLE_ALPHA_TO_COVERAGE, g.DITHER, g.RASTERIZER_DISCARD]) g.disable(s); g.colorMask(true, true, true, true); g.viewport(0, 0, w, h); g.activeTexture(g.TEXTURE0); g.bindTexture(g.TEXTURE_2D, src); g.bindSampler(0, null);
    g.uniform1i(at('t'), 0); g.uniform1i(at('lod'), lod); g.uniform1i(at('srgb'), U.srgb ? 1 : 0); if (name === 'pack') { g.uniform1i(at('mode'), U.mode); g.uniform1i(at('wide'), U.wide); g.uniform3fv(at('wt'), U.wt); } else { g.uniform1f(at('levels'), U.levels); g.uniform1f(at('alpha'), U.alpha); g.uniform1i(at('lin'), U.lin ? 1 : 0); } g.drawArrays(g.TRIANGLES, 0, 3); g.bindVertexArray(null);
  }
  _free() { const g = this.g; for (const t of this.pool?.values() || []) g.deleteTexture(t); if (this.out) g.deleteTexture(this.out); if (this.pbo) g.deleteBuffer(this.pbo); if (this.fb) { g.bindFramebuffer(g.FRAMEBUFFER, null); g.deleteFramebuffer(this.fb); g.bindVertexArray(null); g.deleteVertexArray(this.vao); } this.pool = this.out = this.pbo = this.fb = null; g.enable(g.DITHER); }
}
