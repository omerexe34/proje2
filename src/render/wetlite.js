// The wet street of phones (WET 1 and 2). It looks like the one of the strong devices (wet.js), but whatever can be looked up is looked up (pond.js) instead of being worked out for every pixel: the
// street is half of the picture, and on the chip of a phone it alone cost four times as much as everything else together. Measure with tools/chip before anything is added here.
// Weak phones (WET 1) read the same map of the water, so it lies in the same single puddles there. What stands beside the trail is not in it for them: on earth the mean of clouds and dark slopes has to do, or
// wet mud would be one blue sheet from edge to edge.
// What the corners of the street and its pixels both need: the mirrored sky (e: how high the ray goes, cl: share of the clouds, rim: how far the edge of the slopes is moved), and how much is mirrored at all
const SKY = /* glsl */`
mediump float ease( mediump float x ) { x = clamp( x, 0.0, 1.0 ); return x * x * ( 3.0 - 2.0 * x ); }
mediump vec3 ease( mediump vec3 x ) { x = clamp( x, 0.0, 1.0 ); return x * x * ( 3.0 - 2.0 * x ); }
mediump vec3 skyLite( mediump float e, mediump float rz, mediump float cl, mediump float rim ) {
  mediump float up = clamp( e * 1.5 - 0.15, 0.0, 1.0 ); mediump vec3 m = mix( uSkyC[ 1 ], uSkyC[ 2 ], up * ( 2.0 - up ) );
  #if WET > 1 || defined( MUD )
    #ifdef MUD
      m = mix( m * vec3( 0.80, 0.84, 0.90 ), uSkyC[ 1 ] * 1.05, float( uMirX.w ) * cl ); m = mix( uSkyC[ 0 ] * 0.60, m, ease( ( e - uGlitC.w - 0.02 - 0.42 * abs( rz ) - rim ) * 8.333 ) );
    #else
      m = mix( m, uSkyC[ 1 ] * 1.05, float( uMirX.w ) * cl );
    #endif
  #elif defined( SEE )
    m = mix( m, uSkyC[ 1 ] * 1.05, cl );
  #endif
  m = mix( uSkyC[ 0 ], m, ease( ( e - uGlitC.w + 0.05 ) * 6.25 ) );
  #ifdef RAIN
    m *= 1.0 + 1.4 * uRain.y;      // lightning
  #endif
  return m;
}
mediump float fresnel( mediump float cs ) {
  mediump float f = 1.0 - cs, x = f * f;
  #ifdef MUD
    f = x * ( 0.35 + 0.65 * f );
    #if WET < 2
      return 0.06 + 0.56 * f;      // (trees and slopes cover half of the sky; here they are missing in the picture, so the water keeps more of its own brown)
    #elif defined( CLEAR )
      return 0.10 + 0.84 * f;
    #else
      return 0.07 + 0.76 * f;
    #endif
  #else
    f *= x * ( 0.5 + 0.5 * f );
    #ifdef SEE
      return 0.32 + 0.68 * f;
    #else
      return 0.10 + 0.90 * f;
    #endif
  #endif
}`;
// What hardly changes from one corner of the street to the next is worked out there: the ray that damp ground throws back and the distance, the sky it shows and how strongly, how far beside the sun it goes
export const WET_LITE_V = /* glsl */`
#if WET > 1 || defined( MUD )
  #define MEAN CLOUDS
#else
  #define MEAN 0.0
#endif
uniform highp vec4 uMirX; uniform mediump vec4 uGlitC; uniform mediump vec3 uSkyC[ 3 ], uGlit;
#ifdef RAIN
  uniform mediump vec3 uRain;
#endif
varying highp vec4 vRay; varying mediump vec4 vDamp; varying mediump vec2 vSun;
${SKY}
void wetCorner( highp vec3 p, highp float slope ) {
  highp vec3 d = p - cameraPosition, n = normalize( vec3( - slope, 1.0, 0.0 ) ); highp float q = max( length( d ), 0.01 ); d /= q; highp float cs = max( - dot( d, n ), 0.02 ); highp vec3 r = d + 2.0 * cs * n; r.y = max( r.y, 0.005 );
  vRay = vec4( r, q ); vDamp = vec4( skyLite( r.y, r.z, MEAN, 0.0 ), fresnel( cs ) ); vSun = vec2( ( r.x * uGlit.z - r.z * uGlit.x ) / max( length( r.xz ), 0.05 ), ease( ( 0.80 - cs ) * 1.818 ) );
}`;
export const WET_LITE = /* glsl */`
varying highp vec4 vRay; varying mediump vec4 vDamp; varying mediump vec2 vSun; uniform mediump sampler2D uPond;
#ifdef RAIN
  uniform mediump sampler2D uDrops; uniform mediump vec3 uRain;
#endif
#ifdef MUD
  #define DUST 6.0
#else
  #define DUST 14.0
#endif
#ifdef MUD
  uniform mediump sampler2D uLumps, uRuts;
#endif
// how dark standing water makes the ground, how smooth it lies, how many sparks (pale stone: shallow, clear water through which one sees it. As dark as on cobbles it would look like poured cement)
#ifdef SEE
  const mediump float DEEP = 0.0, WARM = 2.3 * SEE, CALM = 0.014, MANY = 0.55;      // (WARM: its own warm brown grows deeper under water, a grey veil would look like cement)
#else
  const mediump float DEEP = 0.28, WARM = 0.0, CALM = 0.004, MANY = 1.0;
#endif
${SKY}
#ifndef MUD
  // Standing water seen from steeply above shows the wet ground, and the sky is a thin gloss on it that grows with the distance (FILM: how much of it is there when one looks straight down).
  // RELIEF: how far the tops of the stones stand out of the water at its shore, SHORE: where the water begins and how softly, SOAK: the damp margin around it (pale stone: wide and soft, no outline)
  #ifdef SEE
    const mediump float FILM = 0.015, RELIEF = 1.0; const mediump vec2 SHORE = vec2( 0.45, 1.5 ), SOAK = vec2( 1.3, 0.97 );
  #else
    const mediump float FILM = 0.04, RELIEF = 1.5; const mediump vec2 SHORE = vec2( 0.05, WET > 1 ? 0.95 : 0.55 ), SOAK = vec2( 1.06, 0.682 );
  #endif
#else
  const mediump float RELIEF = 1.0;
#endif
#if WET > 1
  // Where the ray r (unit length) from p meets the plane of the house fronts, the unrolled picture of the surroundings is read there (see fronts in wet.js). Colours x alpha, alpha: 0 = sky
  mediump vec4 fronts( highp vec3 p, highp vec3 r, mediump float dist, mediump float pool, mediump float ripple ) {
    bool left = r.z < 0.0, stone = pool < 0.5; highp vec4 S = left ? uMirL : uMirR; highp float dz = max( abs( S.x - p.z ), 0.4 ), t = min( dz / max( abs( r.z ), stone ? 0.025 : ROUGH ), 140.0 ), q = t / dz, y = ( r.y - vWet.z * r.x ) * t;
    highp float u = clamp( ( p.x + r.x * t - uMirX.x ) * uMirX.y, 0.0, uMirX.z - 0.0001 ), row = floor( u ), k; highp vec2 at = vec2( uMirV.x + ( u - row ) * uMirV.y, 0.0 ); mediump float tall = 0.0;
    if( stone ) { at.y = uMirG.x - ( left ? row : row + uMirX.z ) * uMirG.y; k = min( uMirG.w * t * q, 15.0 ); }
    else { tall = float( y - uMirV.z ) * uMirV.w; at.y = 1.0 - S.y - row * S.z - S.w * ( 1.0 - clamp( tall, 0.0, 1.0 ) ); k = ( dist + t ) * max( S.w * 0.030, 0.0025 * q ) + ROUGH * 100.0 + clamp( y, 0.0, 9.0 ) + ripple * min( uMirG.w * t * q, 9.0 ); }      // (y: what stands high above its foot is a soft shade in the water)
    mediump vec4 m = textureLod( uMir, at, stone ? sqrt( k ) : log2( 1.0 + k ) ) * clamp( 3.0 - 2.0 * tall, 0.0, 1.0 ); mediump float far = t * 0.01;      // (tall: above the upper edge of the picture there is sky. Trees that are cut off there grew without end, and the mud right below the camera was half brown, half bright, with a line as straight as a ruler between left and right)
    if( stone ) { m *= clamp( 1.36 - 0.0909 * float( y ), 0.0, 1.0 ); m.rgb *= uMirG.z; }
    mediump float h = far * uFogP.x * 140.0; h = h * ( 1.0 + 0.5 * h ); m.rgb = mix( m.rgb, uFogC * m.a, h / ( 1.0 + h ) ); return m * ( clamp( 2.17 - 1.67 * far, 0.0, 1.0 ) * min( float( abs( r.z ) ) * ( stone ? DUST : 1.0 / ( ROUGH ) ), 1.0 ) );      // (a ray straight ahead meets neither side: left and right come together there)
  }
#endif
#ifdef RAIN
  // Rings of the rain: every set of drops falls during the first part of its turn, and when the last ring has run out the whole set jumps to another place. xy: slope, z: how much a ring shakes the picture
  mediump vec3 rings( highp vec2 p, mediump float e ) {
    mediump vec3 s = vec3( 0.0 ); for( int i = 0; i < 2; i ++ ) {
      highp float T = uTime * 0.85 + 0.5 * float( i ), k = floor( T ); mediump float f = i > 0 ? 3.0 : 2.1; mediump vec4 q = texture2D( uDrops, p * ( f * 0.125 ) + k * vec2( 0.7549, 0.5698 ) + 0.37 * float( i ) );
      mediump float t = clamp( ( float( T - k ) - 0.42 * q.a ) * 1.7241, 0.0, 1.0 ), b = 0.010 + 0.015 * t, g = max( b, e ), w = ( q.r * 0.714 - 0.02 - 0.34 * sqrt( t ) ) / ( f * g ), o = w + 3.2; mediump vec2 a = max( 1.0 - 0.115 * vec2( w * w, o * o ), 0.0 ); a *= a; a *= a * vec2( 1.0, 0.55 );
      s += vec3( ( q.gb * 2.0 - 1.0 ) * ( w * a.x + o * a.y ), a.x + a.y ) * ( t > 0.0 && fract( q.a * 7.7 ) < uRain.x * 1.15 ? ( 1.0 - t * t ) * b / ( b + 2.0 * e ) : 0.0 );
    } return s * vec3( 0.22, 0.22, 0.3 );
  }
#endif
// Sparks of the sun on water: every little field of the ground has one, somewhere in it, and each lights up in its own time (many: how many of them at the same moment)
mediump float sparks( highp vec2 p, highp vec3 v, mediump float many, mediump float dist ) {
  p = abs( v.x ) > abs( v.z ) ? p : p.yx; mediump float o = 0.0, low = max( - float( v.y ), 0.17 ), px = 0.0006 * dist;
  for( int i = 0; i < WET; i ++ ) {
    highp vec2 g = p * vec2( 2.546479, 7.639437 ) + ( i > 0 ? vec2( 0.47, 17.53 ) : vec2( 0.0 ) ), id = floor( g ); mediump vec2 f = g - id; ivec2 n = ivec2( id ); n += ivec2( n.y * 37 + i * 91, n.x * 11 ); mediump float a = texelFetch( uPond, n & 255, 0 ).a, b = fract( a * 37.7 ), c = fract( a * 91.3 );
    f = ( f - 0.27 - 0.46 * vec2( a, b ) ) * vec2( 39.2699 * low, 6.0 ); mediump float r = 0.30 + 0.80 * c * c * c + 100.0 * px, s = max( 1.0 - dot( f, f ) / ( r * r ), 0.0 ), w = abs( float( fract( uTime * ( 0.25 + 0.6 * a ) + 3.0 * c ) ) * 2.0 - 1.0 );
    o += s * s * ease( ( w - 1.0 + 0.9 * many ) * 5.0 ) * ( 0.25 + 1.25 * b * b );
  }
  return o;
}
// c: the lit ground, t: its picture (alpha: shade), sun: share of the sun here without the shadow of the hero, lit: 0 in that shadow
mediump vec3 wetGround( mediump vec3 c, mediump vec4 t, highp vec2 us, mediump float sun, mediump float lit ) {
  if( vWet.x < 0.02 ) return c;
  mediump vec4 g = texture2D( uWet, us );
  #ifdef MUD
    g.a = 0.0;      // no trail of earth is polished: the chip leaves out whatever belongs to that
  #endif
  // relief: joints are dark in the shade, the tops of the stones are not. The water fills the hollows first (uRough: how much of the relief really is one)
  mediump float tone = dot( t.rgb, vec3( 0.35, 0.45, 0.20 ) ), h = clamp( ( tone * t.a - uRel.x ) * uRel.y, - 1.2, 1.2 ), level = h;
  #if WET > 1 && !defined( MUD )
    // the water follows the stones and not their grain: the same picture once more, blurred to the width of a finger. So every stone is an island with a soft shore, and no flaking paint
    if( g.r > 0.2 ) { mediump vec4 b = texture2D( tile, vUv, 3.5 ); level = clamp( ( dot( b.rgb, vec3( 0.35, 0.45, 0.20 ) ) * b.a - uRel.x ) * uRel.y * 1.6 + 0.4, - 1.2, 1.2 ); }
  #endif
  mediump float deep = g.r * 6.0 - 3.0 - level * ( uRough * RELIEF );
  mediump float dist = vRay.w; highp vec2 p = vP.xz; mediump vec2 n = vec2( 0.0 );      // n: slope of the surface against the street
  #ifdef MUD
    mediump float mud = 0.0, rut = 0.0; mediump vec4 lump = vec4( 0.5 ); deep += 0.80 * h * uRough;
    if( max( g.g, g.r - 0.15 ) > 0.02 ) { lump = texture2D( uLumps, p * 0.15915494 ); mud = g.g > 0.02 ? ease( ( g.g + 1.05 * lump.a - 0.17 * h - 0.80 ) * 1.6 ) : 0.0; }      // (the picture of the lumps also says how the edge is frayed: bays and islands, no outline)
    if( mud > 0.01 ) {
      mediump vec4 k = texture2D( uRuts, vec2( p.x * 0.01989437, ( p.y + 3.0 ) * 0.25 ) ); rut = k.r; mediump float near = 1.0 / ( 1.0 + 0.05 * dist ), mn = mud * near;
      #if WET > 1
        mediump float knob = sin( p.x * 96.0 + 16.0 * k.b ); n -= mn * vec2( 0.20 * knob * rut * near, 1.1 * k.g - 0.55 );
      #else
        n.y -= mn * ( 1.1 * k.g - 0.55 );
      #endif
      n -= mn * ( 1.0 - 0.6 * rut ) * ( lump.rg * 0.84 - 0.42 );
      deep += mud * ( rut * 1.3 - 1.1 + 0.44 * lump.b - 0.22 + 1.6 * ( lump.a - 0.5 ) );
    }
    // a puddle ends in a clear line with small bays, two fingers wide: the map alone knows it to the width of two hands only, and every pool looked like a pane of frosted glass
    deep += ( 1.0 - 0.5 * mud ) * ( 5.0 * lump.a - 2.5 ); mediump float brim = 0.24 + 0.12 * mud + 0.025 * dist;
    mediump vec3 k3 = ease( vec3( ( deep + 0.3 * brim ) / brim, ( deep + 3.6 ) * 0.2857, ( g.b - 0.16 * h - 0.28 ) * 2.0833 ) );
  #else
    const mediump float mud = 0.0; mediump vec3 k3 = ease( vec3( ( deep + SHORE.x ) / ( SHORE.y - 0.25 * uRough + 0.012 * dist ), 0.35 * deep + SOAK.x * g.r + SOAK.y, ( g.b - ( 0.02 + 0.10 * uRough ) * h - 0.34 ) * 2.9412 ) );      // (on concrete light and dark are stains: they must not tear the edge of the damp places like paper)
  #endif
  mediump float pool = k3.x, damp = max( k3.y, k3.z );
  #ifdef CLEAR
    damp *= 1.0 - 0.92 * ease( ( t.g - t.r ) * 16.667 ) * ( 1.0 - pool );      // grass and moss do not mirror the sky
  #endif
  mediump float gloss = max( max( damp, mud ), g.a ); if( gloss < 0.01 ) return c;
  // wet stone: darker and stronger in colour, darker still below the water
  mediump float l = dot( c, vec3( 0.3, 0.55, 0.15 ) ), ripple = 0.0; mediump vec3 w = mix( vec3( l ), c, 1.0 + 0.3 * damp + 0.25 * g.a ) * ( 1.0 - 0.16 * g.a - DEEP * pool ) * mix( vec3( 1.0 ), uWetK.yzw, damp + WARM * pool );
  #ifdef MUD
    { mediump float k = k3.y * k3.y; w *= 1.0 - 0.34 * k * k * ( 1.0 - pool ); }      // the bank: soaked, nearly black earth along the water
  #endif
  #ifdef MUD
    { mediump vec3 e = uMudC * ( l / max( tone, 0.08 ) ); w = mix( w, e * ( ( 1.0 + 0.40 * h - 0.30 * rut ) * clamp( 1.0 + 2.2 * dot( n, uGlit.xz ) * ( 0.55 + 0.45 * sun ), 0.60, 1.4 ) ), 0.78 * mud ); w = mix( w, e * MUDPOOL, pool * min( g.g * 4.0, 1.0 ) * ease( ( deep + 0.4 ) * 0.4167 ) ); }
  #endif
  // what is mirrored: clear in the water, dull on damp and on polished stones. Only water and mud need rays of their own
  highp vec3 r = vRay.xyz, v = vec3( 0.0, - 1.0, 0.0 ); mediump vec3 m = vDamp.rgb; mediump float f = vDamp.a, cs = 1.0, az = vSun.x * vSun.x, wide = vSun.y; mediump vec4 wv = vec4( 0.0 );
  if( max( pool, mud ) > 0.01 ) {
    v = vP - cameraPosition; v *= inversesqrt( dot( v, v ) ); mediump float cl = CLOUDS, rim = 0.0;
    if( pool > 0.01 ) {
      n *= 1.0 - pool; mediump vec4 slow = texture2D( uPond, p * 0.15915494 + uTime * vec2( 0.031, - 0.047 ) ); wv = vec4( slow.rg, texture2D( uPond, p.yx * vec2( 0.31830989, - 0.31830989 ) + uTime * vec2( - 0.083, 0.061 ) ).rg ) * 2.0 - 1.0;
      #ifdef MUD
        w *= 1.0 + pool * ( 0.13 * slow.b - 0.03 );      // earth floats in it, a little lighter and darker in slow swirls (more of it was the cloth of a soldier: their edges are sharp)
      #endif
      #if WET > 1 && !defined( MUD )
        mediump float gust = texture2D( uPond, p * 0.03978874 - uTime * vec2( 0.021, 0.013 ) ).b;
      #else
        const mediump float gust = 0.4;
      #endif
      n += ( wv.xy * 2.5 + wv.zw * 0.8 ) * ( ( 0.0015 + 0.0025 * gust ) * pool / ( 1.0 + 0.03 * dist ) );
      #ifdef RAIN
        if( uRain.x > 0.01 && dist < 22.0 ) { mediump float k = pool * ease( ( 22.0 - dist ) * 0.1 ); mediump vec3 q = k * rings( p, dist * uRain.z / max( - float( v.y ), 0.1 ) ); ripple = q.z; n += q.xy; w *= 1.0 + 2.2 * dot( q.xy, v.xz ); }
      #endif
    }
    highp vec3 nn = vec3( n.x - vWet.y, 1.0, n.y ); nn *= inversesqrt( dot( nn, nn ) ); cs = max( - dot( v, nn ), 0.02 );
    #ifdef MUD
      f = fresnel( cs );
    #else
      { mediump float k = 1.0 - cs, q = k * k;
        #ifdef SEE
          f = mix( f, FILM + ( 1.0 - FILM ) * q * q * q, pool );
        #else
          f = FILM + ( 1.0 - FILM ) * q * q;
        #endif
      }
    #endif
    r = v + 2.0 * float( cs ) * nn; r.y = max( r.y, 0.005 ); wide = ease( ( 0.80 - cs ) * 1.818 ); mediump float e = r.y;
    #ifdef MUD
      f *= 1.0 - 0.25 * pool * clamp( 1.0 - ( deep - 0.3 ) * 0.6, 0.0, 1.0 ); f += 0.13 * pool;      // muddy water keeps more of its own brown (but right below the camera it is no dull veil either)
    #endif
    #ifdef CLEAR
      e += 0.06 * pool;      // clear puddles show the clouds, not the dark slopes just above the horizon
    #endif
    #ifdef SEE
      e += ( WET > 1 ? 0.34 : 0.12 ) * pool;      // standing water is level, however steep the street is: it shows the blue high above, not the haze
    #endif
    #if WET > 1
      if( pool > 0.01 ) {
        #ifdef MUD
          cl = mix( cl, texture2D( uPond, r.xz * ( 0.15915494 / ( e + 0.30 ) ) ).b, min( pool * 5.0, 1.0 ) ); rim = 0.10 * texture2D( uPond, vec2( r.z * 1.5, 0.37 ) ).r - 0.05;
        #else
          cl = mix( cl, texture2D( uPond, r.xz * ( 0.15915494 / ( e + 0.28 ) ) ).b, min( pool * 5.0, 1.0 ) );
        #endif
      }
    #elif !defined( MUD )
      cl = pool * texture2D( uPond, r.xz * ( 0.15915494 / ( e + 0.28 ) ) ).b;
    #endif
    m = skyLite( e, r.z, cl, rim ); mediump vec2 a = r.xz;
    #if WET > 1
      m *= 1.0 + pool * ( 0.32 * cl - 0.14 + 0.085 * wv.x );      // never one flat sheet: the clouds are lighter, and every slow wave shows
      #ifdef MUD
        // looking down into a puddle in the wood one sees the crowns above it, dark, with sky between them: a sheet of leaves 8 m above the ground, at the place the ray meets it (it moves past as real ones do). Where one looks down on the water only their mean shade is left
        if( pool > 0.01 ) { mediump vec2 k = ( p + r.xz * ( 8.0 / ( e + 0.15 ) ) + 0.12 * wv.xy ) * 0.021; mediump float leaf = ease( ( texture2D( uLumps, k ).a - 0.36 ) * 3.6 ); m = mix( m * vec3( 0.93, 1.02, 0.94 ), uSkyC[ 0 ] * vec3( 0.37, 0.41, 0.36 ), pool * CROWNS * mix( leaf, 0.42, 0.72 * ease( ( cs - 0.16 ) * 4.0 ) ) ); }
      #endif
    #elif defined( MUD )
      m *= 1.0 + pool * ( 0.06 * wv.x - 0.16 );
    #else
      m *= 1.0 + 0.32 * cl - 0.14 * pool;
    #endif
     a.y += ( wv.x - wv.w ) * 0.028; az = a.x * uGlit.z - a.y * uGlit.x; az *= az / dot( a, a );
  }
  #ifdef SEE
    mediump float dull = 0.144 + 0.112 * h;
  #else
    mediump float dull = 0.32 + 0.25 * h;
  #endif
  #if WET > 1
    mediump vec4 q = fronts( vP, r + vec3( ( 0.030 * wv.x + 0.022 * wv.z ) * pool, 0.0, 0.0 ), dist, pool, ripple );      // (the waves carry the edges of houses and posts to and fro: a straight one would be a line across the water)
    mediump float b = pool < 0.5 ? 0.0 : max( q.r, max( q.g, q.b ) ); b *= b; m = q.rgb * ( 1.0 + uLamp * b * b ) + m * ( 1.0 - q.a );
    #ifdef MUD
      m = mix( m, dot( m, vec3( 0.3, 0.5, 0.2 ) ) * vec3( 1.06, 1.0, 0.90 ), 0.75 * max( mud, damp ) * ( 1.0 - pool ) );      // (blue sky on brown earth was violet)
    #endif
    #ifdef OIL
      if( g.g * pool > 0.02 ) { mediump vec4 a = texture2D( uPond, p * 0.0663 + uTime * vec2( 0.004, - 0.003 ) ); mediump float o = 1.3 * g.g + 0.55 * a.b + 0.2 * a.r; m *= 1.0 + 0.10 * ease( ( g.g - 0.05 ) * 2.857 ) * pool * ease( ( 34.0 - dist ) * 0.04167 ) * cos( 6.2832 * ( o * vec3( 1.0, 1.14, 1.30 ) + vec3( 0.0, 0.30, 0.62 ) ) ); }
    #endif
    // rider and bike, seen from below
    if( pool > 0.01 && uManP.w > 0.0 ) m = rider( vP, r, m, f, w, wv );
  #endif
  // (where the water only stands in the joints or in the grain of the concrete, the stones around it hide the sky: without this every shore was a net of white scribbles)
  #ifdef MUD
    #define MUDGLOSS MUDSHINE * clamp( 1.35 - 1.8 * lump.b, 0.15, 1.0 )
    const mediump float open = 1.0;      // (mud: the water stands between the lumps, their backs are dull. An even gloss was a sheet of grey plastic)
  #else
    #define MUDGLOSS MUDSHINE
    mediump float open = mix( dull, 1.0, ease( g.r * 3.6 - 1.25 ) );
  #endif
  f *= mix( mix( mix( g.a * ( 0.66 + 0.33 * h ), dull, damp ), MUDGLOSS, mud ), open, pool ); mediump vec3 o = mix( w * w, m * m, f );
  // the sun: a dull glare on damp stones, brighter on their edges that face it; on water a soft path of light broken by the waves, and in it a few sparks
  mediump float on = sun * lit * uGlit.y; if( on > 0.01 ) {
    mediump float glare = max( 1.0 - 3.9 * az, 0.0 ); glare *= glare; glare *= glare;
    mediump vec3 s = uGlitC.rgb * ( ( 1.0 - pool ) * glare * damp * clamp( 0.5 + 0.6 * h, 0.0, 1.0 ) * ( 0.06 + 0.35 * uRough * clamp( ( t.a - uRel.w ) / ( uRel.z - uRel.w ), 0.0, 1.0 ) ) ), warm = uGlitC.rgb * uGlitC.rgb; s += warm * ( ( 1.0 - pool ) * glare * g.a * clamp( 0.55 + 0.5 * h, 0.0, 1.0 ) * 1.6 * wide );
    if( pool > 0.01 ) {
      mediump float path = exp2( - 75.0 * az ), low = pool * ease( ( 0.60 - cs ) * 3.846 ); if( path * low > 0.02 ) {
        mediump float far = clamp( ( dist - 16.0 ) * 0.04545, 0.0, 1.0 ), k = 1.0 + 0.25 * wv.x + 0.25 * wv.z, spark = far < 0.99 ? low * ( 1.0 - far ) * on * sparks( p, v, MANY * ( 0.03 + 0.33 * path * path ) * clamp( 0.62 + 0.9 * wv.y, 0.0, 1.0 ), dist ) : 0.0;
        s += warm * ( low * ( path * mix( 0.13, 0.20, far ) * k + exp2( az * - 650.0 / ( 1.0 + dist * 0.02 ) ) * mix( 0.42 * max( k - 0.35, 0.0 ), 0.32, far ) ) ); o += ( warm * 1.1 + 0.5 * spark ) * spark;
      }
    }
    s *= on; o += s * ( ( 1.0 - 0.7 * min( o.g, 1.0 ) ) / ( 1.0 + 0.8 * s.g ) );
  }
  return sqrt( o );
}`;
