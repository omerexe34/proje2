// Water and mud on the ground: where puddles stand, where mud lies, how damp the stones are in between, and what the water mirrors. One small map for the
// whole trail, made while the level loads (a few milliseconds, always the same for the same trail). It lies on the light strip like a second, coarser layer
// (see PAGE), so the ground needs no further coordinates; the crisp edge of a puddle comes from the relief of the stones in the shader, not from this map.
import * as THREE from 'three';
import { loadPicture } from './skyline.js';
import { RINGS } from './rain.js';
import { WET_LITE, WET_LITE_V } from './wetlite.js';
import { PLAIN, pond, drops, lumps, ruts } from './pond.js';
import { U } from './globals.js';
import { DEG, clamp, clamp01, lerp, rng, smoothstep, wrapPi } from '../core/math.js';

// The light strip of a map: chunks of 40 m in two columns, metres → pixels across and along
export const CHUNK = 40, PAGE = { w: 2048, h: 4096, cols: 2, cw: 1024, ch: 336, pad: 4, zPx: 24, yPx: 12, back: -6.4, front: 2.1, deep: 10 };
// The page holds 24 chunks = 960 m along the street (steps count as well). On a longer trail every chunk is a little longer, so that the whole of it finds room → metres
export const chunkOf = (street) => Math.max(CHUNK, street / (PAGE.cols * Math.floor(PAGE.h / PAGE.ch) - 0.001));
const CLEAR = (() => { const t = new THREE.DataTexture(new Uint8Array(4), 1, 1); t.needsUpdate = true; return t; })();
// The rider for the mirror in the water: joint, joint, radius (m), how far the limb goes on past its joints (in radii). In fours, by their colour: arms (and with them chest and belly: jersey), hips and legs
// (trousers), helmet; shoes and rear wheel (dark; the wheel's lower and its upper half: how long, how far from the axle). MW, MH: points of his picture, MX, MY: how many metres it is wide and high
const MW = 80, MH = 96, MX = 1.5, MY = 1.7, HUE = [0, 0, 0, 0, 0, 0, 1, 2, 1, 1, 1, 1, 3, 3, 3, 3];
const PARTS = [['upperArmL', 'foreArmL', 0.060, 0.5], ['upperArmR', 'foreArmR', 0.060, 0.5], ['foreArmL', 'handL', 0.047, 0.9], ['foreArmR', 'handR', 0.047, 0.9], ['chest', 'neck', 0.175, 0.5], ['hips', 'chest', 0.150, 0.5], ['thighL', 'thighR', 0.120, 0.7], ['neck', 'head', 0.140, 0],
  ['thighL', 'shinL', 0.086, 0.5], ['thighR', 'shinR', 0.086, 0.5], ['shinL', 'footL', 0.055, 0.9], ['shinR', 'footR', 0.055, 0.9], ['footL', 'toeL', 0.050, 0], ['footR', 'toeR', 0.050, 0], ['', '', 0.20, -0.17], ['', '', 0.24, 0.10]];
const TONES = { jersey: [0.75, 0.16, 0.10], gloves: [0.12, 0.13, 0.15], helmet: [0.8, 0.8, 0.8], pants: [0.16, 0.18, 0.22] };
const Q = 4, W = PAGE.w / Q, H = PAGE.h / Q, CW = PAGE.cw / Q, CH = PAGE.ch / Q, DX = 0.1, OUT = { water: 0, mud: 0, damp: 0 };

// ---- shader ----------------------------------------------------------------------------------------------------------------
// aWet: open ground (0: walls, risers; 0.5 … 1: without mud … full of mud), fall of the street here, mean fall on the next 25 m, water level of weak phones
export const WET_V = /* glsl */`
attribute vec4 aWet; varying highp vec4 vWet;
#ifdef MUD
  #define CLOUDS 0.45
#else
  #define CLOUDS 0.33
#endif
#if WET < 3
${WET_LITE_V}
#endif`;
// WET 1: weak phones, no further texture. 2: map + picture of the surroundings. 3: the clouds of the sky picture as well.
// All colours are display colours; light is added in squares of them, which is close enough to real light. Colours and shares are worked out in half precision
// (twice as fast on the chip of a phone), places, directions and angles in full
export const WET_F = /* glsl */`
#if WET > 2
  #define LITE highp
#else
  #define LITE mediump
  #ifdef MUD
    #define CLOUDS 0.45
  #else
    #define CLOUDS 0.33
  #endif
#endif
uniform highp float uTime; uniform mediump sampler2D uWet; uniform highp vec4 uMirX; uniform LITE vec4 uRel, uWetK, uGlitC; uniform LITE vec3 uSkyC[ 3 ], uGlit, uMudC; uniform LITE float uRough, uLamp, uPolish; varying highp vec4 vWet;
#if defined( RAIN ) && WET > 2
${RINGS}
#endif
// how blurred the water mirrors what stands beside the trail: never sharp on earth, posts and beams would be hard stripes. How much of the sky wet mud throws back
#ifdef MUD
  #define ROUGH mix( 0.10, 0.024, pool )
  #define MUDSHINE ( WET > 1 ? 0.42 : 0.28 )
  #ifndef CROWNS
    #define CROWNS 0.8
  #endif
#else
  #define ROUGH mix( 0.08, CALM, pool )
  #define MUDSHINE 0.80
#endif
#if WET > 2 && defined( MUD )
  uniform mediump sampler2D uLumps;
#endif
#if WET > 1
  uniform mediump sampler2D uMir; uniform highp vec4 uMirL, uMirR, uMirV, uMirG, uHero; uniform vec4 uFogP; uniform vec3 uFogC;
  // Rider and bike as the water sees them: one small soft picture (uManT; body() below draws it) on an upright plane that looks at the camera. uManP: the way to the camera (x, z), where the plane stands, how
  // much of him is seen (0: the puddle is too small for him); uManQ: lower left corner of the picture, one over its size
  uniform highp vec4 uManP, uManQ; uniform mediump sampler2D uManT;
  mediump vec3 rider( highp vec3 p, highp vec3 r, mediump vec3 m, inout mediump float f, inout mediump vec3 w, mediump vec4 wv ) {
    highp float t = ( uManP.z - dot( p.xz, uManP.xy ) ) / min( dot( r.xz, uManP.xy ), - 0.01 ); highp vec3 h = p + r * t; highp vec2 u = ( vec2( h.z * uManP.x - h.x * uManP.y, h.y ) - uManQ.xy ) * uManQ.zw;
    if( t < 0.0 || abs( u.x - 0.5 ) > 0.5 || abs( u.y - 0.5 ) > 0.5 ) return m;
    // his wheels have stirred the water: the higher up, the further the waves carry the picture to and fro
    u += vec2( wv.x + 0.7 * wv.z, 0.4 * wv.y ) * ( 0.006 + 0.035 * u.y );
    // four soft looks (a cubic spline): the picture is small, simple looks would show its points as stairs
    highp vec2 q = u * vec2( ${MW}.0, ${MH}.0 ) - 0.5, i = floor( q ); mediump vec2 a = q - i, b = 1.0 - a, w1 = 4.0 - 3.0 * a * a * ( 2.0 - a ), w3 = a * a * a, g0 = b * b * b + w1, g1 = 6.0 - g0; highp vec2 u0 = ( i - 0.5 + w1 / g0 ) / vec2( ${MW}.0, ${MH}.0 ), u1 = ( i + 1.5 + w3 / g1 ) / vec2( ${MW}.0, ${MH}.0 );
    mediump vec4 c = ( g0.y * ( g0.x * textureLod( uManT, u0, 0.0 ) + g1.x * textureLod( uManT, vec2( u1.x, u0.y ), 0.0 ) ) + g1.y * ( g0.x * textureLod( uManT, vec2( u0.x, u1.y ), 0.0 ) + g1.x * textureLod( uManT, u1, 0.0 ) ) ) / 36.0;
    #ifdef MUD
      f += 0.16 * c.a; w *= 1.0 - 0.12 * c.a;
    #else
      f += 0.14 * c.a; w *= 1.0 - 0.28 * c.a;      // (close to the wheel clear water mirrors little, but he has to be seen in it, his dark legs and the bike as well as the jersey)
    #endif
    return m * ( 1.0 - c.a ) + c.rgb;
  }
  #if WET > 2
  // What stands beside the street, mirrored: the ray r (unit length) from p meets the plane of the house fronts; there the unrolled picture is read (tools/probes.mjs),
  // coarser the further away and the rougher the water. ahead: fall of the street in front of p. stone: damp, rough stone instead of water, which smears every lamp and
  // every front into a long column (rows of their own in the picture). Colours × alpha, alpha: 0 = sky
  mediump vec4 fronts( highp vec3 p, highp vec3 r, float ahead, float dist, float rough, bool stone ) {
    bool left = r.z < 0.0; highp vec4 S = left ? uMirL : uMirR; highp float dz = max( abs( S.x - p.z ), 0.4 ), t = min( dz / max( abs( r.z ), rough ), 140.0 ), y = ( r.y - ahead * r.x ) * t;
    highp float u = clamp( ( p.x + r.x * t - uMirX.x ) * uMirX.y, 0.0, uMirX.z - 0.0001 ), row = floor( u ), tall = ( y - uMirV.z ) * uMirV.w, v = clamp( tall, 0.0, 1.0 );
    mediump vec4 m = textureLod( uMir, vec2( uMirV.x + ( u - row ) * uMirV.y, stone ? uMirG.x - ( left ? row : row + uMirX.z ) * uMirG.y : 1.0 - S.y - row * S.z - S.w * ( 1.0 - v ) ),
      stone ? min( log2( 1.0 + uMirG.w * t * t / dz ), 4.0 ) : log2( 1.0 + ( dist + t ) * max( S.w * 0.030, 0.0025 * t / dz ) + rough * 100.0 + clamp( y, 0.0, 9.0 )      // (what stands high above its foot is a soft shade in the water)
      #ifdef RAIN
        + min( 6.0 * ripple * uMirG.w * t * t / dz, 7.0 )      // inside a ring one pixel sees metres of the street
      #endif
      ) );
    if( stone ) { m *= smoothstep( 15.0, 4.0, y ); m.rgb *= uMirG.z; } mediump float h = 1.0 - exp( - uFogP.x * 1.4 * float( t ) ); m.rgb = mix( m.rgb, uFogC * m.a, h ); return m * ( smoothstep( 130.0, 70.0, float( t ) ) * ( stone ? 1.0 : clamp( 3.0 - 2.0 * float( tall ), 0.0, 1.0 ) ) * min( float( abs( r.z ) ) / rough, 1.0 ) );      // (tall: above the upper edge of the picture there is sky, see wetlite.js)
  }
  #endif
#endif
#if WET > 2
  uniform mediump sampler2D uSky; uniform highp vec4 uSkyA; uniform float uSkyA2;
// Sparks of the sun on water: every little field of the ground has one, somewhere in it, and each lights up in its own time. (Sums of waves, which were here before, always stood in rows, like chain
// mail.) many: how many of them shine at the same moment. A spark is so long on the ground that it is a small lying lens on the screen, like the back of a wave. Two layers, so that no field shows
mediump float sparks( highp vec2 p, highp vec3 v, mediump float many, highp float dist ) {
  p = abs( v.x ) > abs( v.z ) ? p : p.yx; mediump float o = 0.0; highp float low = max( - v.y, 0.17 ), px = 0.0006 * dist;
  for( int i = 0; i < 2; i ++ ) {
    highp vec2 g = p * vec2( 2.546479, 7.639437 ) + ( i > 0 ? vec2( 0.47, 0.53 ) + vec2( 0.0, 17.0 ) : vec2( 0.0 ) ), id = floor( g ), f = g - id; id = mod( id, vec2( 128.0, 384.0 ) );      // 50.265 m hold 128 fields along and 384 across
    highp vec3 h = fract( sin( vec3( dot( id, vec2( 12.9898, 78.233 ) ), dot( id, vec2( 39.346, 11.135 ) ), dot( id, vec2( 73.156, 52.235 ) ) ) + float( i ) * 1.7 ) * 43758.5453 );
    highp vec2 d = ( f - 0.27 - 0.46 * h.xy ) * vec2( 0.392699 * low, 0.060 ); highp float r = 0.0030 + 0.0080 * h.z * h.z * h.z + px; mediump float s = max( 1.0 - dot( d, d ) / ( r * r ), 0.0 );
    o += s * s * smoothstep( 1.0 - 2.0 * many, 1.3 - 1.6 * many, sin( uTime * ( 1.6 + 3.8 * h.x ) + 6.2832 * h.z + 31.0 * h.y ) ) * ( 0.25 + 1.25 * h.y * h.y );
  }
  return o;
}
// The sky without a texture: distance and haze, the light rim above it, then upwards to the blue. pool: open water (0: only damp)
mediump vec3 skyOf( highp vec3 r, mediump float pool ) {
  highp float e = max( r.y, 0.0 ); mediump float q = clamp( ( e - 0.1 ) * 1.5, 0.0, 1.0 ); mediump vec3 c = mix( uSkyC[ 1 ], uSkyC[ 2 ], q * ( 2.0 - q ) );
  #if WET > 2
    float az = atan( r.x, - r.z ); az += az < - 2.27 ? 6.2831853 : 0.0; vec2 uv = vec2( ( az - uSkyA.x ) / ( uSkyA.y - uSkyA.x ), ( asin( min( e, 1.0 ) ) - uSkyA.z ) / ( uSkyA.w - uSkyA.z ) );
    c = textureLod( uSky, vec2( 1.0 - abs( 1.0 - mod( uv.x, 2.0 ) ), clamp( uv.y, 0.001, 0.999 ) ), 0.0 ).rgb; c = max( mix( vec3( dot( c, vec3( 0.3, 0.55, 0.15 ) ) ), c, uSkyA2 ), 0.0 );
  #elif WET > 1
    // soft clouds, wider apart the higher one looks. Only water shows them, damp stone has their mean light (and is much cheaper without the sines)
    #ifdef MUD
      // a pool on the mountain is never one flat tone: clouds with deeper blue between them, and towards its far shore the dark slopes on both sides of the valley
      mediump float k = 0.45; if( pool > 0.01 ) { highp vec2 a = r.xz / ( e + 0.30 ); k = mix( k, smoothstep( - 0.40, 0.50, sin( a.x * 7.0 + 1.5 * sin( a.y * 5.0 + 1.0 ) ) * sin( a.y * 7.5 + 1.6 * sin( a.x * 4.5 + 2.0 ) ) + 0.30 * sin( a.x * 15.0 - a.y * 11.0 + 1.3 * sin( a.y * 13.0 ) ) ), min( pool * 5.0, 1.0 ) ); }
      c = mix( c * vec3( 0.80, 0.84, 0.90 ), uSkyC[ 1 ] * 1.05, uMirX.w * k ); { mediump float s = r.z, edge = uGlitC.w + 0.07 + 0.42 * abs( s ) + 0.035 * sin( s * 19.0 + 1.0 ) + 0.02 * sin( s * 47.0 ); c = mix( uSkyC[ 0 ] * 0.60, c, smoothstep( edge - 0.05, edge + 0.07, e ) ); }
    #else
    mediump float k = 0.33; if( pool > 0.01 ) { vec2 a = r.xz / ( e + 0.28 ); k = mix( k, smoothstep( - 0.25, 0.75, sin( a.x * 4.0 + 1.4 * sin( a.y * 6.0 ) ) * sin( a.y * 5.0 + 1.6 * sin( a.x * 3.0 + 2.0 ) + 1.0 ) ), min( pool * 5.0, 1.0 ) ); }
    c = mix( c, uSkyC[ 1 ] * 1.05, uMirX.w * k );
    #endif
  #elif defined( SEE )
    c = mix( c, uSkyC[ 1 ] * 1.05, 0.5 * pool );      // weak phones: no clouds in the water but their mean light. Without it clear water on pale stone was one flat blue, like spilt paint
  #endif
  c = mix( uSkyC[ 0 ], c, smoothstep( uGlitC.w - 0.05, uGlitC.w + 0.11, e ) );
  #ifdef RAIN
    c *= 1.0 + 1.4 * uRain.y;      // lightning
  #endif
  return c;
}
// c: the lit ground, t: its picture (alpha: shade), sun: share of the sun here without the shadow of the hero, lit: 0 in that shadow
mediump vec3 wetGround( mediump vec3 c, mediump vec4 t, highp vec2 us, mediump float sun, mediump float lit ) {
  if( vWet.x < 0.02 ) return c;
  #if WET > 1
    mediump vec4 g = texture2D( uWet, us );
  #else
    mediump vec4 g = vec4( vWet.w, vWet.x * 2.0 - 1.0, uWetK.x, uPolish * exp( - 0.35 * ( vP.z + 0.9 ) * ( vP.z + 0.9 ) ) );
  #endif
  // relief: joints are dark in the shade, the tops of the stones are not. The water fills the hollows first (uRough: how much of the relief really is one)
  #ifdef MUD
    const mediump float RELIEF = 1.0;
  #elif defined( SEE )
    const mediump float FILM = 0.015, RELIEF = 1.0; const mediump vec2 SHORE = vec2( 0.45, 1.5 ), SOAK = vec2( 1.3, 0.97 );      // (see wetlite.js)
  #else
    const mediump float FILM = 0.04, RELIEF = 1.5; const mediump vec2 SHORE = vec2( 0.05, 0.95 ), SOAK = vec2( 1.06, 0.682 );
  #endif
  mediump float tone = dot( t.rgb, vec3( 0.35, 0.45, 0.20 ) ), h = clamp( ( tone * t.a - uRel.x ) * uRel.y, - 1.2, 1.2 ), level = h;
  #if WET > 1 && !defined( MUD )
    if( g.r > 0.2 ) { mediump vec4 b = texture2D( tile, vUv, 3.5 ); level = clamp( ( dot( b.rgb, vec3( 0.35, 0.45, 0.20 ) ) * b.a - uRel.x ) * uRel.y * 1.6 + 0.4, - 1.2, 1.2 ); }      // (every stone an island with a soft shore, see wetlite.js)
  #endif
  mediump float deep = ( g.r - 0.5 ) * 6.0 - level * ( uRough * RELIEF );
  highp vec3 v = vP - cameraPosition; float dist = length( v ); v /= dist; highp vec2 p = mod( vP.xz, 50.265482 );      // the numbers in the sines are eighths, so every pattern goes on where p starts again
  vec3 n = vec3( - vWet.y, 1.0, 0.0 );
  #ifdef MUD
    // mud: soaked earth, dark and shining. Tyres have left their tracks in it, each with its own way (d: distance from the middle of a track, q: how deep it is here)
    mediump vec4 lump = texture2D( uLumps, vP.xz * 0.15915494 ); mediump float mud = g.g > 0.02 ? smoothstep( 0.0, 1.0, ( g.g + 1.05 * lump.a - 0.17 * h - 0.80 ) * 1.6 ) : 0.0, rut = 0.0; deep += 0.80 * h * uRough;      // (stones cut a shore into pieces, earth does not: hardly any of its grain is left here, or the edge of a pool looks torn and dotted)
    if( mud > 0.01 ) {
      vec4 d = vP.z - vec4( - 2.15, - 1.25, - 0.45, 0.35 ) - vec4( 0.35, 0.28, 0.42, 0.25 ) * sin( p.x * vec4( 0.375, 0.5, 0.25, 0.625 ) + vec4( 0.0, 1.7, 3.1, 4.4 ) ) - 0.07 * sin( p.x * vec4( 1.5, 1.125, 1.875, 1.25 ) + vec4( 2.0, 0.4, 5.0, 1.1 ) );
      vec4 q = exp( - d * d * 500.0 ) * ( 0.6 + 0.4 * sin( p.x * vec4( 0.875, 0.625, 0.75, 1.0 ) + vec4( 1.0, 3.0, 5.0, 0.0 ) ) ), k = sin( p.x * 96.0 + abs( d ) * 80.0 ); rut = min( dot( q, vec4( 1.0 ) ), 1.0 );
      n.xz -= mud * vec2( dot( k * q, vec4( 0.20 ) ) / ( 1.0 + dist * dist * 0.02 ), dot( d * q, vec4( 15.0 ) ) / ( 1.0 + dist * 0.05 ) );
      // the water has washed the grain of the dry earth away: its edge runs smoothly here
      deep += mud * ( rut * 1.3 - 1.1 + 0.44 * lump.b - 0.22 + 1.6 * ( lump.a - 0.5 ) );
    }
  #else
    const mediump float mud = 0.0;
  #endif
  #ifdef MUD
    // a clear shore with small bays (see wetlite.js), and the ground gets darker all the way to it
    deep += ( 1.0 - 0.5 * mud ) * ( 5.0 * lump.a - 2.5 ); mediump float brim = 0.24 + 0.12 * mud + 0.025 * dist, pool = smoothstep( - 0.3 * brim, 0.7 * brim, deep ), damp = max( smoothstep( - 3.6, - 0.1, deep ), smoothstep( 0.28, 0.76, g.b - h * 0.16 ) ), gloss = max( max( damp, mud ), g.a );
  #else
    mediump float pool = smoothstep( - SHORE.x, SHORE.y - SHORE.x - 0.25 * uRough + dist * 0.012, deep ), damp = max( smoothstep( 0.0, 1.0, 0.35 * deep + SOAK.x * g.r + SOAK.y ), smoothstep( 0.34, 0.68, g.b - h * ( 0.02 + 0.10 * uRough ) ) ), gloss = max( max( damp, mud ), g.a );
  #endif
  #ifdef CLEAR
    damp *= 1.0 - 0.92 * smoothstep( 0.0, 0.06, t.g - t.r ) * ( 1.0 - pool ); gloss = max( max( damp, mud ), g.a );      // grass and moss do not mirror the sky
  #endif
  if( gloss < 0.01 ) return c;
  // wet stone: darker and stronger in colour, darker still below the water
  #ifdef SEE
    const mediump float DEEP = 0.0, WARM = 2.3 * SEE, CALM = 0.014, MANY = 0.55;      // pale stone: shallow, clear water through which one sees it. As dark as on cobbles it would look like poured cement
  #else
    const mediump float DEEP = 0.28, WARM = 0.0, CALM = 0.004, MANY = 1.0;
  #endif
  mediump float l = dot( c, vec3( 0.3, 0.55, 0.15 ) ); mediump vec3 w = mix( vec3( l ), c, 1.0 + 0.3 * damp + 0.25 * g.a ) * ( 1.0 - 0.16 * g.a ) * mix( vec3( 1.0 ), uWetK.yzw, damp + WARM * pool ) * ( 1.0 - DEEP * pool ); highp vec4 wv = vec4( 0.0 );
  #ifdef MUD
    n.xz -= mud * ( 1.0 - 0.6 * rut ) * ( lump.rg * 0.84 - 0.42 ) / ( 1.0 + dist * 0.05 );      // lumps of many sizes (pond.js)
    // light of the place without the earth: what is left when the picture is divided out
    { mediump vec3 e = uMudC * ( l / max( tone, 0.08 ) ); w = mix( w, e * ( 1.0 + 0.40 * h - 0.30 * rut ) * clamp( 1.0 + 2.2 * dot( n.xz, uGlit.xz ) * ( 0.55 + 0.45 * sun ), 0.60, 1.4 ), 0.78 * mud ); w = mix( w, e * MUDPOOL, pool * smoothstep( 0.02, 0.25, g.g ) * smoothstep( - 0.4, 2.0, deep ) ); }
    { mediump float k = smoothstep( - 3.6, - 0.1, deep ); k *= k; w *= 1.0 - 0.34 * k * k * ( 1.0 - pool ); }      // the bank: soaked, nearly black earth along the water
    if( pool > 0.01 ) w *= 1.0 + pool * 0.9 * ( texture2D( uLumps, vP.xz * 0.07 + uTime * vec2( 0.009, - 0.013 ) ).a - 0.47 );      // earth floats in it, lighter and darker in slow swirls
  #endif
  if( pool > 0.01 ) {
    n = mix( n, vec3( - vWet.y, 1.0, 0.0 ), pool ); wv.xy = sin( vec2( dot( p, vec2( 5.25, 3.125 ) ), dot( p, vec2( - 6.75, 9.875 ) ) ) + uTime * vec2( 1.3, - 1.9 ) + 1.3 * sin( p.yx * vec2( 2.375, 1.625 ) + uTime * 0.5 ) ); wv.zw = sin( vec2( dot( p, vec2( 12.0, - 5.0 ) ), dot( p, vec2( 5.0, - 15.0 ) ) ) + uTime * vec2( 2.1, - 2.4 ) + 2.2 * wv.yx );
    float gust = sin( p.x * 0.375 + p.y * 0.25 - uTime * 0.7 ) * sin( p.x * 0.625 - p.y * 1.5 + uTime * 0.4 ) * 0.5 + 0.5; n.xz += vec2( wv.x * 0.9 - wv.y * 0.8 + wv.z * 0.7 + wv.w * 0.4, wv.y * 0.8 + wv.x * 0.8 - wv.w * 0.8 + wv.z * 0.4 ) * mix( 0.0014, 0.0038, gust * gust ) * pool / ( 1.0 + dist * 0.03 );
    #ifdef RAIN
      if( uRain.x > 0.01 && dist < 22.0 ) { float k = pool * smoothstep( 22.0, 12.0, dist ); vec2 q = k * rings( vP.xz, dist * uRain.z / max( - v.y, 0.1 ) ); ripple *= k; n.xz += q; w *= 1.0 + 2.2 * dot( q, v.xz ); }      // they also bend the light on the ground below
    #endif
  }
  // what is mirrored: clear in the water, dull on damp and on polished stones
  n = normalize( n ); float cs = max( - dot( v, n ), 0.02 ), f = 1.0 - cs; f *= f * f * sqrt( f );
  #ifdef MUD
    #ifdef CLEAR
      f = ( 0.10 + 0.84 * sqrt( f * sqrt( f ) ) ) * mix( 1.0, mix( 0.75, 1.0, smoothstep( 0.1, 2.2, deep ) ), pool ) + 0.05 * pool;      // after the rain: brown at the bottom, but the sky lies on it
    #else
      f = ( 0.07 + 0.76 * sqrt( f * sqrt( f ) ) ) * mix( 1.0, mix( 0.75, 1.0, smoothstep( 0.1, 2.2, deep ) ), pool ) + 0.05 * pool;      // muddy water keeps more of its own brown
    #endif
  #else
    #ifdef SEE
      { mediump float k = 1.0 - cs, q = k * k; f = mix( 0.32 + 0.68 * f, FILM + ( 1.0 - FILM ) * q * q * q, pool ); }
    #else
      { mediump float k = 1.0 - cs; k *= k; f = mix( 0.10 + 0.90 * f, FILM + ( 1.0 - FILM ) * k * k, pool ); }
    #endif
  #endif
  vec3 r = v + 2.0 * cs * n; r.y = max( r.y, 0.005 );
  #if WET > 1
    highp vec3 ray = normalize( r );
  #endif
  #ifdef CLEAR
    r.y += 0.06 * pool;      // clear puddles show the clouds, not the dark slopes just above the horizon
  #endif
  #ifdef SEE
    r.y += ( WET > 1 ? 0.34 : 0.12 ) * pool;      // standing water is level, however steep the street is: it shows the blue high above, not the haze
  #endif
  mediump vec3 m = skyOf( r, pool ) * ( 1.0 + pool * ( 0.07 * wv.x + 0.05 * wv.w ) ); mediump float dull = 0.32 + 0.25 * h;
  #ifdef MUD
    if( pool > 0.01 ) { vec2 k = ( vP.xz + r.xz * ( 8.0 / ( r.y + 0.15 ) ) + 0.12 * wv.xy ) * 0.021; float leaf = smoothstep( 0.36, 0.64, texture2D( uLumps, k ).a ); m = mix( m * vec3( 0.93, 1.02, 0.94 ), uSkyC[ 0 ] * vec3( 0.37, 0.41, 0.36 ), pool * CROWNS * mix( leaf, 0.42, 0.72 * smoothstep( 0.16, 0.41, cs ) ) ); }      // the crowns above the trail (see wetlite.js)
  #endif
  #ifdef SEE
    dull *= 0.45;      // otherwise the sheen makes up for the darker stone, and nobody sees that it is wet
  #endif
  #if WET > 1
    bool stone = pool < 0.5 && mud < 0.5; mediump vec4 q = fronts( vP, r + vec3( ( 0.018 * float( wv.x ) + 0.012 * float( wv.z ) ) * pool, 0.0, 0.0 ), vWet.z, dist, stone ? 0.025 : ROUGH, stone ); mediump float b = max( q.r, max( q.g, q.b ) ); b = stone ? 0.0 : b * b; m = q.rgb * ( 1.0 + uLamp * b * b ) + m * ( 1.0 - q.a );
    m = mix( m, dot( m, vec3( 0.3, 0.5, 0.2 ) ) * vec3( 1.06, 1.0, 0.90 ), 0.75 * max( mud, damp ) * ( 1.0 - pool ) );
    #ifdef OIL
      // a film of oil on some puddles: its thickness decides the colour, and it lies in long bands that drift a little
      if( g.g * pool > 0.02 ) { float o = 1.3 * g.g + 0.30 * sin( p.x * 0.875 + 1.6 * sin( p.y * 1.125 + uTime * 0.06 ) ) + 0.16 * sin( p.y * 3.5 - 1.3 * sin( p.x * 1.625 + uTime * 0.09 ) ); m *= 1.0 + 0.10 * smoothstep( 0.05, 0.40, g.g ) * pool * smoothstep( 34.0, 10.0, dist ) * cos( 6.2832 * ( o * vec3( 1.0, 1.14, 1.30 ) + vec3( 0.0, 0.30, 0.62 ) ) ); }
    #endif
    // rider and bike, seen from below
    if( pool > 0.01 && uManP.w > 0.0 ) m = rider( vP, ray, m, f, w, wv );
  #endif
  #ifdef MUD
    #define MUDGLOSS MUDSHINE * clamp( 1.35 - 1.8 * lump.b, 0.15, 1.0 )
    const mediump float open = 1.0;
  #else
    #define MUDGLOSS MUDSHINE
    mediump float open = mix( dull, 1.0, smoothstep( 0.0, 1.0, g.r * 3.6 - 1.25 ) );      // (water that only stands in the joints: the stones around it hide the sky. See wetlite.js)
  #endif
  mediump vec3 o = mix( w * w, m * m, f * mix( mix( mix( g.a * ( 0.66 + 0.33 * h ), dull, damp ), MUDGLOSS, mud ), open, pool ) );
  // the sun: sparks where small waves throw it back, a path of light around them that never burns out to plain white, a dull glare on damp stones, brighter on their edges that face it
  mediump float on = sun * lit * uGlit.y; if( on > 0.01 ) {
    vec2 e = normalize( r.xz + vec2( 0.0, ( wv.y * 0.7 + wv.x * 0.6 - wv.w + wv.z * 0.8 ) * 0.022 / ( 1.0 + dist * dist * 0.003 ) ) ); float az = e.x * uGlit.z - e.y * uGlit.x; az *= - 0.5 * az; mediump float path = exp2( az * 150.0 ), low = smoothstep( 0.60, 0.34, cs ), spark = 0.0; mediump vec3 s = vec3( 0.0 );
    if( pool * path * low > 0.02 ) {
      // a soft path of light, broken by the waves, and in it a few sparks, where the wind has just roughened the water
      mediump float far = smoothstep( 16.0, 38.0, dist ), q = 1.0 + 0.12 * wv.x + 0.09 * wv.z + 0.10 * wv.w; mediump vec3 warm = uGlitC.rgb * uGlitC.rgb;
      spark = far < 0.99 ? pool * low * ( 1.0 - far ) * sparks( p, v, MANY * ( 0.03 + 0.33 * path * path ) * clamp( 0.62 + 0.5 * wv.y + 0.25 * wv.x, 0.0, 1.0 ), dist ) : 0.0;
      s = warm * pool * low * ( path * mix( 0.13, 0.20, far ) * q + exp2( az * 1300.0 / ( 1.0 + dist * 0.02 ) ) * mix( 0.42 * max( q - 0.35, 0.0 ), 0.32, far ) );
    }
    s += uGlitC.rgb * ( 1.0 - pool ) * exp2( az * 45.0 ) * ( damp * clamp( 0.5 + 0.6 * h, 0.0, 1.0 ) * ( 0.06 + 0.35 * uRough * smoothstep( uRel.w, uRel.z, t.a ) ) + g.a * uGlitC.rgb * clamp( 0.55 + 0.5 * h, 0.0, 1.0 ) * 1.6 * smoothstep( 0.80, 0.25, cs ) ); s *= on;
    o += s * ( 1.0 - 0.7 * min( o, 1.0 ) ) / ( 1.0 + 0.8 * s ) + ( uGlitC.rgb * uGlitC.rgb * 1.1 + 0.5 * spark ) * ( on * spark );
  }
  return sqrt( o );
}
#else
${WET_LITE}
#endif`;

// ---- where water stands ----------------------------------------------------------------------------------------------------
// Smooth random numbers: a lattice that repeats
const N = 64, table = (seed) => { const r = rng(seed), a = new Float32Array(N * N); for (let i = 0; i < a.length; i++) a[i] = r() * 2 - 1; return a; };
// The same for the rows Z across the street, column by column along it: set(s), then at(j). lx, lz: size of the lumps in metres. Every row of the lattice
// starts somewhere else and the whole of it sways from side to side: nothing looks like boxes
class Lumps {
  constructor(seed, lx, lz, Z) { const r = rng(seed + 77), n = Z.length; this.V = table(seed); this.k = 1 / lx; this.z = Float32Array.from(Z, (z) => z / lz + 31); this.a = Math.floor(this.z[0]) - 1; this.b = Math.ceil(this.z[n - 1]) + 1; this.L = new Float32Array(N); this.o = Float32Array.from({ length: N }, () => r() * N); this.q = r() * 6; this.d = 0; }
  set(s) { const { V, L, o } = this, t = s * this.k + 64; this.d = 0.45 * Math.sin(t * 1.1 + this.q) + 0.14 * Math.sin(t * 2.9 + 2 * this.q); for (let r = this.a, w = r * N; r <= this.b; r++, w += N) { const v = t + o[r], i = v | 0, f = v - i, a = V[w + (i & (N - 1))]; L[r] = a + (V[w + ((i + 1) & (N - 1))] - a) * f * f * (3 - 2 * f); } return this; }
  at(j) { const v = this.z[j] + this.d, i = v | 0, f = v - i, a = this.L[i]; return a + (this.L[i + 1] - a) * f * f * (3 - 2 * f); }
}
// The level that just `share` of the counted values lie above
class Share { constructor() { this.h = new Uint32Array(1024); this.n = 0; } add(v) { this.h[clamp(((v + 4) * 128) | 0, 0, 1023)]++; this.n++; } level(share) { let left = share * this.n, i = 1023; if (left <= 0) return 9; while (i > 0 && (left -= this.h[i]) > 0) i--; return i / 128 - 4; } }

export class Wet {
  // cfg (from the biome): share: part of the riding surface under water, damp: part of it that is damp, mud: number of mud patches per 100 m,
  // clear: muddy puddles mirror the sky like clean ones (after the rain) instead of showing mostly their brown,
  // see: clear water on pale stone, the number says how much darker the stone below it is (0 … 0.45); dark: colour of wet stone; rough: how much the stains of a smooth stone fray the edge of the water (1),
  // polish: how much a dry stone shines in the middle of the lane, oil: how much oil floats on some puddles, lamps: how much brighter than white the lights of the night are, clouds: how cloudy the mirrored sky is, vivid: how much stronger its colours are than in the picture of the sky, long: stretches the puddles along the street, seed
  constructor(world, cfg = {}) {
    const t0 = performance.now(), T = world.track; this.world = world; this.cfg = cfg; this.data = new Uint8Array(W * H * 4); this.x0 = T.x0; if (T.line) { this._lengths(T); this._ground(T); }
    const t = this.map = new THREE.DataTexture(this.data, W, H, THREE.RGBAFormat); t.name = 'wet'; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.generateMipmaps = true; t.anisotropy = Math.min(4, world.q?.aniso || 4); t.needsUpdate = true; this.ms = performance.now() - t0;
  }
  // Measured numbers and the picture of the surroundings (tools/probes.mjs)
  async load(base) { const [d, t] = await Promise.all([fetch(base + 'wet.json').then((r) => (r.ok ? r.json() : null)).catch(() => null), loadPicture(base + 'mirror.webp', { aniso: 1 })]); this.d = d || {}; this.mirror = d?.mirror ? t : null; for (const [n, u] of this.uni || []) { u.uRel.value.set(...this._relief(n)); u.uRough.value = this._rough(n); } this._shared(); }
  // How much of it a quality level shows (define WET, see above), and what else the shader has to know
  mode(q) { return q.lod <= 0.5 ? 1 : q.post ? 3 : 2; }
  // Another quality level (also right after loading): weak phones read the map of the water, but neither read nor keep the pictures
  level(q, mats) {
    if (!this.ends && this.world.track.line) { const t0 = performance.now(); this._ends(this.world.track); this._field(this.world.track); this.map.needsUpdate = true; this.ms += performance.now() - t0; }      // (not before: how the street is cut is known when light.json is here)
    const u = this.U, low = this.mode(q) < 2, lite = this.mode(q) < 3, mud = !!this.cfg.mud; u.uPond.value = lite ? pond(mud) : PLAIN; u.uDrops.value = lite && this.world.rain ? drops() : PLAIN; u.uLumps.value = mud ? lumps() : PLAIN; u.uRuts.value = lite && mud ? ruts() : PLAIN; u.uWet.value = this.map; u.uMir.value = low || !this.mirror ? CLEAR : this.mirror; for (const m of mats) if (m.defines.WET && m.defines.WET !== this.mode(q)) { Object.assign(m.defines, this.defines(q)); m.needsUpdate = true; } }
  defines(q) { return { WET: this.mode(q), ...(this.cfg.mud ? { MUD: 1, MUDPOOL: this.cfg.clear ? '0.90' : '1.12', ...(this.cfg.clear ? { CLEAR: 1 } : {}) } : {}), ...(this.cfg.oil ? { OIL: 1 } : {}), ...(this.cfg.see ? { SEE: this.cfg.see.toFixed(2) } : {}), ...(this.world.rain ? { RAIN: this.mode(q) > 1 ? 2 : 1 } : {}) }; }
  // Relief in the picture of a surface: mean and gain of light and dark, share of the shade (alpha) on edges that face the sun, and where that ends
  _relief(name) { const r = this.d?.relief?.[name] || [0.32, 12], paved = this.cfg.stones?.includes(name); return [r[0], r[1], paved ? -1 : r[2] ?? 0.42, paved ? 0 : r[3] ?? 0.48]; }
  // … and how deep it is: light and dark on asphalt or concrete are stains, not hollows
  // (stones: a paved place on a trail of earth. The shader for mud takes four fifths of the relief out of a shore; seven and a half times as much of it, and the stones cut the water into pieces as in the streets)
  _rough(name) { return (this.cfg.stones?.includes(name) ? 7.5 : 1) * (this.cfg.rough ?? 1) * 1.1 * clamp((1 / (1.5 * this._relief(name)[1]) - 0.03) / 0.042, 0.15, 1); }
  _shared() {
    const c = this.cfg, col = (h) => { const n = parseInt(h.slice(1), 16); return [(n >> 16) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; }, S = c.sky || this.d?.sky || ['#c4ccd4', '#d5e2ec', '#7fb0dc'], v4 = (...a) => ({ value: new THREE.Vector4(...a) }), g = c.glit || [1, '#fff0d0'];
    const u = this.U || (this.U = { uPond: { value: PLAIN }, uDrops: { value: PLAIN }, uLumps: { value: PLAIN }, uRuts: { value: PLAIN }, uWet: { value: this.map }, uMir: { value: CLEAR }, uMirX: v4(0, 1, 1, 0), uMirL: v4(-6, 0, 0, 1), uMirR: v4(6, 0, 0, 1), uMirV: v4(), uMirG: v4(), uSky: { value: CLEAR }, uSkyA: v4(0, 1, 0, 1), uSkyA2: { value: 1 }, uSkyC: { value: [0, 1, 2].map(() => new THREE.Vector3()) }, uGlit: { value: new THREE.Vector3(0.99, 0, 0.1) }, uGlitC: v4(), uWetK: v4(), uMudC: { value: new THREE.Vector3() }, uLamp: { value: 0 }, uPolish: { value: 0 }, uRain: this.world.rain?.uRain || { value: 0 },
      uManP: v4(), uManQ: v4(), uManT: { value: Object.assign(new THREE.DataTexture(new Uint8Array(MW * MH * 4), MW, MH), { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, needsUpdate: true }) } });
    const more = u.uSkyA2.value = c.vivid ?? 1.6; S.forEach((h, i) => { const q = col(h), l = 0.3 * q[0] + 0.55 * q[1] + 0.15 * q[2]; u.uSkyC.value[i].set(...q.map((v) => Math.max(0, l + (v - l) * more))); }); this.glit = g[0]; u.uGlitC.value.set(...col(g[1]), this.d?.rim ?? 0.05); u.uWetK.value.set(c.damp ?? 0.6, ...(c.dark || [0.60, 0.585, 0.57])); u.uMudC.value.set(...col(c.mudColor || '#4a3524')); u.uLamp.value = c.lamps || 0; u.uPolish.value = 0.8 * (c.polish || 0);
    const m = this.mirror && this.d.mirror; if (m) { const { width: w, height: h } = this.mirror.image, side = (i, y) => [m.z[i], (y + m.py[i]) / h, m.rh[i] / h, (m.rh[i] - 2 * m.py[i]) / h]; u.uMirX.value.set(m.x0, 1 / m.len, m.rows, c.clouds ?? 0.6); u.uMirL.value.set(...side(0, 0)); u.uMirR.value.set(...side(1, m.rows * m.rh[0])); u.uMirV.value.set(m.pad / w, 1 - 2 * m.pad / w, m.y[0], 1 / (m.y[1] - m.y[0])); u.uMirG.value.set(1 - m.glow[0] / h, m.glow[1] / h, m.k, 0.03 * w / m.len); }
    const sky = this.world.sky; if (sky?.picture) { u.uSky.value = sky.picture; u.uSkyA.value.set(...(this.world.biome?.skyArea || [-100, 100, -6, 64]).map((v) => v * DEG)); } return u;
  }
  // Uniforms for the material of a surface (render/street.js)
  uniforms(name) { const L = this.uni || (this.uni = new Map()); if (!L.has(name)) L.set(name, { ...(this.U || this._shared()), uRel: { value: new THREE.Vector4(...this._relief(name)) }, uRough: { value: this._rough(name) } }); return L.get(name); }
  // The rider for his picture in the water (rider() in the shader). hero: { bones, tones, bike }, light: how bright it is where he rides
  body(hero, light = 1) {
    const B = hero.bones, W = hero.bike?.anchors, cam = this.cam, u = this.U; if (!B?.hips || !W || !cam || !u) return; const P = u.uManP.value, Q = u.uManQ.value, T = this.world.track, E = cam.matrixWorld.elements, w = W.rearAxle.matrixWorld.elements, dt = clamp(U.uTime.value - (this._mt ?? 0), 0, 0.1); this._mt = U.uTime.value;
    const gx = w[12], gy = T.street(gx), gz = w[14], slope = (T.street(gx + 0.6) - T.street(gx - 2.4)) / 3, l = 1 / Math.hypot(slope, 1), low = Math.max(0, w[13] - 0.36 - gy), up = (E[13] - gy - slope * (E[12] - gx)) * l * l;      // up: the camera above the water, low: he above it
    // How much of him the water shows: the places on the ground where he would be seen, from the wheel to the helmet, as far as they are in the picture. In a small puddle a single leg or a helmet
    // would lie on the road like something lost: nothing then
    let on = 0, all = 0; if (up > 0.5) { const t = Math.tan(cam.fov * DEG / 2) * 1.02; for (let i = 0; i < 16; i++) { const h = low + 0.12 + 0.2 * (i >> 1), k = h / (up + h), x = gx + (E[12] - gx) * k, z = gz + (E[14] - gz) * k, a = x - E[12], b = T.street(x) - E[13], c = z - E[14], d = -(a * E[8] + b * E[9] + c * E[10]); if (d < 0.3 || -(a * E[4] + b * E[5] + c * E[6]) > d * t) continue; const q = i < 10 ? 1 : 0.6; all += q; on += q * smoothstep(0.45, 0.57, this._read(x, z + (i & 1 ? 0.17 : -0.17), 0)); } }
    const goal = all > 0 ? smoothstep(0.42, 0.72, on / all) * smoothstep(2.6, 1.0, low) : 0; P.w += (goal - P.w) * (goal < P.w ? 1 - Math.exp(-14 * dt) : 1 - Math.exp(-9 * dt)); if (P.w < 0.01) { if (goal <= 0) { P.w = 0; return; } P.w = 0.01; }
    // the camera below the water, and the plane: upright, towards it, just beyond his feet
    const mx = E[12] + 2 * up * slope, my = E[13] - 2 * up, mz = E[14], H = B.hips.matrixWorld.elements, L = B.footL.matrixWorld.elements, R = B.footR.matrixWorld.elements; let fx = E[12] - H[12], fz = E[14] - H[14]; const n = 1 / (Math.hypot(fx, fz) || 1); fx *= n; fz *= n;
    const at = Math.min(H[12] * fx + H[14] * fz, L[12] * fx + L[14] * fz, R[12] * fx + R[14] * fz) - 0.12, side = H[14] * fx - H[12] * fz, far = at - mx * fx - mz * fz, y0 = low - 0.12, sx = MW / MX, sy = MH / MY; P.x = fx; P.y = fz; P.z = at; Q.set(side - MX / 2, gy + y0, 1 / MX, 1 / MY);
    if ((this._mn = !this._mn) && P.w > 0.9 && goal > 0.9) return;      // (drawn anew in every second picture of the ride: he moves little against the wheel)
    const M = this.man || (this.man = new Float32Array(MW * MH * 4)), O = u.uManT.value.image.data; let jj = MH, jk = -1; M.fill(0);
    for (let i = 0; i < 16; i++) {
      const p = PARTS[i], r = p[2], more = p[3], A = p[0] ? B[p[0]]?.matrixWorld.elements : w, Z = (p[0] ? B[p[1]]?.matrixWorld.elements : w) || A; if (!A) continue; let ax = A[12], ay = A[13], az = A[14], bx = Z[12], by = Z[13], bz = Z[14];
      if (i === 7) { const x = bx - ax, y = by - ay, z = bz - az, q = 0.10 / (Math.hypot(x, y, z) || 1); ax = bx += x * q; ay = by += y * q; az = bz += z * q; }      // the helmet sits above the joint of the head
      // seen from below the water, on the plane
      const ta = far / (ax * fx + az * fz - mx * fx - mz * fz), tb = far / (bx * fx + bz * fz - mx * fx - mz * fz), ua = (mz + (az - mz) * ta) * fx - (mx + (ax - mx) * ta) * fz - side, va = my + (ay - my) * ta - gy, ub = (mz + (bz - mz) * tb) * fx - (mx + (bx - mx) * tb) * fz - side, vb = my + (by - my) * tb - gy;
      const q = (ta + tb) / 2, x = ub - ua, y = vb - va, len = Math.hypot(x, y); let cx = (ua + ub) / 2, cy = (va + vb) / 2, ex = len > 1e-4 ? x / len : 0, ey = len > 1e-4 ? y / len : 1, hl = len / 2 + more * r * q, hs = r * q;
      if (i > 13) { const s = 1 / (Math.hypot(w[8], w[9], w[10]) || 1), su = (w[10] * fx - w[8] * fz) * s, sv = w[9] * s, face = Math.abs(w[8] * fx + w[10] * fz) * s, g = (su < 0 ? -1 : 1) / (Math.hypot(su, sv) || 1); ex = -sv * g; ey = su * g; cx = ua + ex * more * ta; cy = va + ey * more * ta; hl = r * ta; hs = Math.max(0.034, 0.33 * face) * ta; }      // the wheel: long across its axle, wide only when it is turned
      else if (i > 11) { ex = 1; ey = 0; cx = ua * 0.6 + ub * 0.4; cy = va * 0.55 + vb * 0.45; hl = 0.062 * q; }      // a shoe on its pedal: wider than high
      // A soft ellipse, the softer the higher above the water. Where they lie over each other they add up: limbs, trunk and wheel grow together into one figure
      const soft = 0.010 + 0.042 * Math.max(0, cy - low); hl = hl * 1.28 + soft; hs = hs * 1.22 + soft; const a = 1 / (hl * hl), b = 1 / (hs * hs), xx = ex * ex * a + ey * ey * b, xy = 2 * ex * ey * (a - b), yy = ey * ey * a + ex * ex * b, X = Math.hypot(ex * hl, ey * hs), Y = Math.hypot(ey * hl, ex * hs), h = HUE[i];
      const i0 = Math.max(1, Math.ceil((cx - X + MX / 2) * sx - 0.5)), i1 = Math.min(MW - 2, Math.floor((cx + X + MX / 2) * sx - 0.5)), j0 = Math.max(1, Math.ceil((cy - Y - y0) * sy - 0.5)), j1 = Math.min(MH - 2, Math.floor((cy + Y - y0) * sy - 0.5));
      if (j0 < jj) jj = j0; if (j1 > jk) jk = j1;
      for (let j = j0; j <= j1; j++) { const y = (j + 0.5) / sy + y0 - cy, c = 1 - yy * y * y; for (let k = i0; k <= i1; k++) { const x = (k + 0.5) / sx - MX / 2 - cx, v = c - x * (xx * x + xy * y); if (v > 0) M[(j * MW + k) * 4 + h] += v * v; } }
    }
    const t = hero.tones || TONES, k = 228 * light, J = t.jersey || TONES.jersey, C = t.pants || TONES.pants, G = t.helmet || TONES.helmet, f1 = (v) => v * (1 - 0.28 * v) * k, r1 = f1(J[0]), r2 = f1(J[1]), r3 = f1(J[2]), p1 = f1(C[0]), p2 = f1(C[1]), p3 = f1(C[2]), h1 = f1(G[0]), h2 = f1(G[1]), h3 = f1(G[2]);      // (from below everything is in its own shade, white most of all)
    O.fill(0); for (let o = jj * MW * 4, end = (jk + 1) * MW * 4; o < end; o += 4) { const a = M[o], b = M[o + 1], d = M[o + 3], c = M[o + 2] * Math.max(0, 1 - a - b - d), s = a + b + c + d;      // the helmet is behind the trunk
      if (s < 0.06) continue; const v = smoothstep(0.06, 0.56, s) * P.w, f = v / s, e = 14 * d; O[o] = (a * r1 + b * p1 + c * h1 + e) * f; O[o + 1] = (a * r2 + b * p2 + c * h2 + e) * f; O[o + 2] = (a * r3 + b * p3 + c * h3 + e) * f; O[o + 3] = v * 255; }
    u.uManT.value.needsUpdate = true;
  }
  // The glitter lies between the middle of the picture and the sun: on an upright screen the place where it really belongs is never in sight
  update(cam) { this.cam = cam; const e = cam.matrixWorld.elements, s = this.world.sun, a = Math.atan2(-e[8], e[10]), d = wrapPi(Math.atan2(s.x, -s.z) - a), b = a + clamp(d * 0.3, -0.125, 0.125); this.U.uGlit.value.set(Math.sin(b), this.glit * smoothstep(1.7, 1.1, Math.abs(d)), -Math.cos(b)); }
  // What a corner of the street tells the shader (aWet). tread: of a step, which is level however steep the stairs are
  corner(out, x, z, tread) { const T = this.world.track, H = (q) => T.street(q); out.push(0.5 + (this.cfg.mud ? 0.5 * this._read(x, z, 1) : 0), tread ? 0 : (H(x + 1.5) - H(x - 1.5)) / 3, (H(x + 26) - H(x)) / 26, this._read(x, z, 0)); }
  // Way along the street (steps and walls count as well, like in street.js) at x
  _lengths(T) {
    const L = T.line, n = Math.ceil((L.x[L.n] - T.x0) / DX) + 2, S = this.S = new Float32Array(n); let s = 0, k = 0;
    for (let i = 0; i < L.n; i++) { const x0 = L.x[i], x1 = L.x[i + 1], len = Math.hypot(x1 - x0, L.y[i + 1] - L.y[i]); if (len < 1e-5) continue; for (let x; k < n && (x = T.x0 + k * DX) < x1; k++) S[k] = s + (x1 - x0 > 1e-6 ? clamp01((x - x0) / (x1 - x0)) : 0) * len; s += len; } while (k < n) S[k++] = s; this.length = s;
    this.chunk = chunkOf(s);
  }
  // The street comes in pieces of up to two metres, and each is drawn from the page in which it begins, squeezed into what is left of that page (su in street.js). The map is laid out in the same way, or the
  // water would jump by as much wherever a page ends: a line straight across the street. ends[page]: where its last piece begins and ends, and the end of the page.
  // Where the light was baked for it, street.js cuts such a piece at the end of the page (the same condition as there: steps, walls and what hangs over by a hair stay whole), and nothing is squeezed
  _ends(T) {
    const L = T.line, C = this.chunk, E = this.ends = [], cut = this.world.shine?.cut || globalThis.__bake; let s = 0;
    for (let i = 0; i < L.n; i++) {
      const w = L.x[i + 1] - L.x[i], len = Math.hypot(w, L.y[i + 1] - L.y[i]); if (len < 1e-5) continue; const p = Math.floor((s + 1e-6) / C), e = (p + 1) * C;
      if (s + len > e + 0.02 && !(cut && (e - s) / len <= 0.98 && !L.step[i] && w >= 0.02)) E[p] = [s, s + len, Math.min(s + len, e + 0.2)]; s += len;
    }
  }
  // What the street does at every tenth of a metre: does water stay there, is the place free of ramps, is it a step
  _ground(T) {
    const n = this.S.length, L = T.line, Y = new Float32Array(n), A = new Float32Array(n), stay = this.stay = new Float32Array(n), stop = this.stop = new Float32Array(n), step = this.step = new Uint8Array(n), at = (x) => clamp(Math.round((x - T.x0) / DX), 0, n - 1);
    for (let i = 0; i < n; i++) Y[i] = T.street(T.x0 + i * DX); for (let i = 0; i < n; i++) A[i] = (Y[Math.min(n - 1, i + 8)] - Y[Math.max(0, i - 8)]) / (16 * DX);
    // flat stretches hold water, steep ones let it run; where the street becomes flatter it gathers
    for (let i = 0; i < n; i++) { const a = -A[i], turn = A[Math.min(n - 1, i + 26)] - A[Math.max(0, i - 26)]; stay[i] = 0.45 * smoothstep(0.30, 0.07, a) + 0.8 * clamp(turn, -0.12, 0.22) - 0.30 * smoothstep(0.22, 0.34, a); }
    for (let i = 0; i < L.n; i++) if (L.step[i]) for (let q = at(L.x[i] - 0.3), e = at(L.x[i + 1] + 0.1); q <= e; q++) step[q] = 1;
    // nothing stays on the face of a hump and in the last metres before the edge of a drop, whatever the lumps say (0 … 1; steps have their own thin film)
    const off = this.off = new Float32Array(n); for (let i = n - 1, e = 0; i >= 0; i--) { e = A[i] < -0.42 ? 1 : Math.max(0, e - DX / 3.4); off[i] = step[i] ? 0 : Math.max(smoothstep(0.05, 0.17, A[i]), e * e * (3 - 2 * e)); }
    // where a step begins the water ends, but not in a line as straight as the edge of the stone
    const rim = this.rim = new Float32Array(n), E = 13; for (let i = 0, far = 99; i < n; i++) { far = step[i] ? 0 : far + 1; rim[i] = far; } for (let i = n - 1, far = 99; i >= 0; i--) { far = step[i] ? 0 : far + 1; rim[i] = smoothstep(E, 0, Math.min(far, rim[i])); }
    const no = (a, b, soft = 1.2) => { for (let i = at(a - soft), e = at(b + soft); i <= e; i++) { const x = T.x0 + i * DX; stop[i] = Math.max(stop[i], smoothstep(soft, 0, Math.max(a - x, x - b, 0))); } };
    for (const o of T.objects || []) if (!o.side && o.ride && !o.solid) no(o.ride[0] - 0.4, o.ride[1] + 0.2); for (const f of T.features) if (f.lipX !== undefined && f.kind !== 'gap') no(f.lipX - 0.6, f.lipX + 0.4);
  }
  _field(T) {
    const c = this.cfg, P = PAGE, D = this.data, S = this.S, seed = (T.seed || 1) * 131 + (c.seed || 0), long = c.long ?? 1, CH_M = this.chunk = chunkOf(this.length), K = Math.min(Math.ceil(this.length / CH_M), P.cols * Math.floor(P.h / P.ch)), n = K * CW, J = Math.min(CH, Math.ceil((P.pad + (P.front - P.back) * P.zPx) / Q) + 1), Z = Float32Array.from({ length: J }, (_, j) => clamp(((j + 0.5) * Q - P.pad) / P.zPx + P.back, P.back, P.front));
    // what the cross-section does with water: it runs along the kerb and stands at the edge stones, the pavement is higher
    const kerb = Z.map((z) => (c.kerb === false ? 0 : 0.60 * Math.exp(-(((z + 4.20) / 0.26) ** 2)) + 0.22 * Math.exp(-(((z - 1.60) / 0.24) ** 2)))), path = Z.map((z) => (z < -4.42 ? -0.42 : z > 1.78 ? -0.5 : 0)), soil = c.kerb === false, mid = Z.map((z) => Math.exp(-(((z + 0.9) / 1.7) ** 2))), ramp = Z.map((z) => smoothstep(2.1, 1.4, Math.abs(z)));      // (ramps and boxes stand in the middle of the road: beside them water lies as everywhere else)
    const A = new Lumps(seed, 3.6 * long, 1.35 * (0.7 + 0.3 * long), Z), B = new Lumps(seed + 1, 1.45, 0.62, Z), C = new Lumps(seed + 2, 0.55, 0.30, Z), E = new Lumps(seed + 3, 6.5, 2.6, Z), F = new Lumps(seed + 4, 1.9, 0.95, Z), R = new Lumps(seed + 5, 7, 40, Z);
    const raw = new Float32Array(n * J), dry = new Float32Array(n * J), mud = c.mud ? new Float32Array(n * J) : null, hw = new Share(), hd = new Share(), idx = new Int32Array(n), blocks = (T.objects || []).filter((o) => o.solid && !o.side), patches = this.patches = c.mud ? this._patches(T, c.mud, seed) : [], near = [], here = [];
    for (let col = 0, q = 0; col < n; col++) {
      const m = col % CW, page = (col / CW) | 0, last = this.ends[page], t = (page + ((m + 0.5) * Q - P.pad) / (P.cw - 2 * P.pad)) * CH_M;
      const s = m === 0 && this.ends[page - 1] ? this.ends[page - 1][1] /* (the last pixels of the page before lie half in this column) */ : m === CW - 1 && last ? last[1] : last && t > last[0] ? last[0] + (t - last[0]) * (last[1] - last[0]) / (last[2] - last[0]) : t; while (q < S.length - 1 && S[q + 1] <= s) q++; while (q > 0 && S[q] > s) q--; idx[col] = q; if (m & 1 && m < CW - 1) continue;      // every second column, the others lie in between
      A.set(s); B.set(s); C.set(s); E.set(s); F.set(s); R.set(s); near.length = here.length = 0; const x = T.x0 + q * DX, base = this.stay[q], run = 0.5 + 0.6 * R.at(0), free = x > T.startX - 6 && x < T.finishX + 20 && !this.step[q];
      for (const b of blocks) if (Math.abs(b.x - x) < 1.8) near.push(b); for (const w of patches) if (Math.abs(s - w.s) < w.a * 1.7) { w.e = ((s - w.s) / w.a) ** 2; w.c = w.z + 0.45 * Math.sin(s * 0.45 + w.k); here.push(w); }
      for (let j = 0, o = col * J; j < J; j++, o++) {
        const a = A.at(j), b = B.at(j); let v = 0.52 * a + 0.34 * b + 0.17 * C.at(j) - 1.6 * ramp[j] * this.stop[clamp(q + Math.round(9 * a + 17 * b), 0, S.length - 1)];
        v += this.stay[clamp(q + Math.round(mud ? 14 * a + 11 * b : 13 * a + 22 * b), 0, S.length - 1)] - this.stay[q] - 0.6 * this.rim[clamp(q + Math.round(7 * a + 12 * b), 0, S.length - 1)];      // (where the slope changes, or a ramp begins, water does not end in a straight line across the trail)
        v -= 1.4 * this.off[clamp(q + Math.round(5 * a + 6 * b), 0, S.length - 1)];
        for (const w of near) v -= 0.8 * Math.exp(-2 * ((x - w.x) ** 2 + (Z[j] - w.z) ** 2));
        if (mud) { let k = 0; for (const w of here) { const f = (Z[j] - w.c) / w.b; k = Math.max(k, smoothstep(1.50, 0.50, Math.sqrt(w.e + f * f) - 0.34 * b - 0.26 * a) /* it runs out over a metre, the picture of the lumps frays it there */); } mud[o] = k *= 1 - 0.92 * this.off[clamp(q + Math.round(6 * a + 7 * b), 0, S.length - 1)] /* it runs down there, too */; v += 1.2 * k - 0.45; }
        raw[o] = v += base + kerb[j] * run + (soil ? -0.42 * smoothstep(-4.1, -4.8, Z[j] + 0.3 * a + 0.2 * b) - 0.5 * smoothstep(1.4, 2.1, Z[j] + 0.35 * a + 0.25 * b) /* a trail of earth has no kerb: with the edge of a pavement in it, water ended in a line as straight as a ruler */ : path[j]); dry[o] = v = 0.6 * E.at(j) + 0.4 * F.at(j) + (path[j] < 0 ? -0.1 : 0); if (free && path[j] === 0) { hw.add(raw[o]); hd.add(v); }
      }
    }
    for (const L of [raw, dry, mud]) if (L) for (let col = 1; col < n; col += 2) if (col % CW < CW - 1) for (let o = col * J, e = o + J; o < e; o++) L[o] = (L[o - J] + L[o + J]) * 0.5;
    const level = hw.level(clamp(c.share ?? 0.14, 0, 0.3)), wet = hd.level(clamp(c.damp ?? 0.5, 0, 0.99)), polish = (c.polish || 0) * 255, oil = c.oil || 0;
    for (let col = 0, o = 0; col < n; col++) {
      const k = (col / CW) | 0, st = this.step[idx[col]], soak = 0.5 * smoothstep(0.02, 0.4, this.world.rain?.at(T.x0 + idx[col] * DX) || 0) - wet; let r = ((H - 1 - Math.floor(k / P.cols) * CH) * W + (k % P.cols) * CW + (col % CW)) * 4;
      // steps carry a thin film at most: water runs off. Where it rains hardly a stone stays dry
      for (let j = 0; j < Math.min(CH, J + 5); j++, r -= W * 4) { const q = o + Math.min(j, J - 1), l = clamp01(0.5 + (raw[q] - level) * 1.05); D[r] = 255 * (st ? Math.min(l, 0.30) : l); D[r + 1] = mud ? 255 * mud[q] : oil ? 255 * oil * smoothstep(0.02, 0.5, dry[q] - 0.35 * raw[q]) : 0; D[r + 2] = 255 * clamp01(0.5 + (dry[q] + soak) * 1.5); D[r + 3] = polish * mid[Math.min(j, J - 1)] * clamp01(0.75 + 0.8 * dry[q]); } o += J;
    }
  }
  // Mud lies where the trail is flat for a while, in long patches beside the middle
  _patches(T, per, seed) {
    const r = rng(seed + 9), L = [], n = this.S.length, at = (q) => clamp(Math.round((q - T.x0) / DX), 0, n - 1); let x = T.startX + 16 + r() * 8;
    while (x < T.finishX + 10) { let best = -9, bx = x; for (let q = x; q < x + 12; q += 1) { const v = this.stay[at(q)] - 3 * Math.max(...[-4, 0, 4].map((d) => Math.max(this.stop[at(q + d)], this.step[at(q + d)]))) + 0.2 * r(); if (v > best) { best = v; bx = q; } } if (best > -0.4) L.push({ x: bx, s: this.S[at(bx)], a: 3.6 + 4.2 * r(), z: -1.25 + 1.7 * (r() - 0.5), b: 1.35 + 0.85 * r(), k: r() * 6 }); x = bx + 100 / per * (0.65 + 0.7 * r()); } return L;
  }

  // Ground at a place: water 0..1 (standing water), mud 0..1, damp 0..1. y (may be left out): height of whoever asks; on a roof, a ramp or a plank above
  // the street there is nothing of it. The same object is returned every time.
  at(x, z, y) {
    OUT.water = OUT.mud = OUT.damp = 0; const T = this.world.track, S = this.S; if (!S || z < PAGE.back || z > PAGE.front) return OUT; if (y !== undefined ? y > T.street(x) + 0.35 : Math.abs(z) < 1.6 && this._covered(T, x)) return OUT;
    const l = this._read(x, z, 0); OUT.water = smoothstep(0.46, 0.62, l); OUT.mud = this.cfg.mud ? this._read(x, z, 1) : 0; OUT.damp = clamp01(Math.max(smoothstep(0.34, 0.68, this._read(x, z, 2)), smoothstep(0.15, 0.45, l))); return OUT;
  }
  // A ramp or a plank over the middle of the street?
  _covered(T, x) { if (T.height(x) > T.street(x) + 0.12) return true; const L = T.decksAt(x); for (let i = 0; i < L.length; i++) if (!L[i].side && x >= L[i].x0 && x <= L[i].x1) return true; return false; }
  // One channel of the map at a place, between the pixels, 0..1
  _read(x, z, n) {
    const S = this.S, E = this.ends, f = clamp((x - this.x0) / DX, 0, S.length - 1.001), i = f | 0; let s = lerp(S[i], S[i + 1], f - i), k = Math.floor(s / this.chunk); if (k > 0 && E[k - 1] && s < E[k - 1][1]) k--; if (E[k] && s > E[k][0]) s = E[k][0] + (s - E[k][0]) * (E[k][2] - E[k][0]) / (E[k][1] - E[k][0]);
    const u = (k % PAGE.cols) * CW + (PAGE.pad + (s / this.chunk - k) * (PAGE.cw - 2 * PAGE.pad)) / Q - 0.5, v = Math.floor(k / PAGE.cols) * CH + (PAGE.pad + (z - PAGE.back) * PAGE.zPx) / Q - 0.5, a = clamp(Math.floor(u), 0, W - 2), b = clamp(Math.floor(v), 0, H - 2), p = clamp01(u - a), q = clamp01(v - b), D = this.data, o = ((H - 1 - b) * W + a) * 4 + n;
    return lerp(lerp(D[o], D[o + 4], p), lerp(D[o - W * 4], D[o - W * 4 + 4], p), q) / 255;
  }
  dispose() { this.map.dispose(); this.mirror?.dispose(); this.U?.uManT.value.dispose(); }
}
