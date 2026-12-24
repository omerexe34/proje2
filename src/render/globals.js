// Shader pieces shared by everything on screen. The game works in display colours: light is computed for the rider and the bike and read
// from finished pictures for the scenery; toDisplay() turns scene light into what the screen shows; fog and glow are mixed afterwards.
// So a phone draws the whole picture in one go, straight to the screen.
import * as THREE from 'three';

function flat(r, g, b, a = 255) { const t = new THREE.DataTexture(new Uint8Array([r, g, b, a]), 1, 1); t.needsUpdate = true; return t; }
export const WHITE = flat(255, 255, 255);
export const U = {
  uTime: { value: 0 }, uExposure: { value: 1 }, uEarth: { value: 0 },      // uEarth: how much of the blue is taken out of the deep shade on the ground (`earth` in looks.json): brown soil in the shade is dark brown, not tarmac
 
  uWind: { value: new THREE.Vector4(1, 0.3, 0.6, 0) },             // direction xz, strength
  uFogC: { value: new THREE.Vector3(0.8, 0.86, 0.9) },             // haze and haze towards the sun, display colours
  uFogSunC: { value: new THREE.Vector3(1, 0.92, 0.8) }, uFogSun: { value: new THREE.Vector3(0.4, 0.5, -0.5).normalize() },
  uFogP: { value: new THREE.Vector4(0.0035, 0.02, 0, 1) },         // density, height falloff, base height, max opacity
  uFogQ: { value: new THREE.Vector4(6, 0.7, 0, 0) },               // sun glow exponent, sun glow amount
  uMoodA: { value: new THREE.Vector4(1, 1, 1, 1) }, uMoodB: { value: new THREE.Vector3(1, 1, 1) }, uDry: { value: new THREE.Vector3(1, 1, 1) }, uTurf: { value: new THREE.Vector3(1, 1, 1) },   // another time of day for the same scenery, see MOOD; dry leaves, dry grass on the ground
  uHero: { value: new THREE.Vector4(0, 0, 0, 0) },                 // rider position, speed (grass bends away)
  uShadowT: { value: null }, uShadowM: { value: new THREE.Matrix4() }, uShadowC: { value: new THREE.Vector4(0.5, 0.52, 0.58, 0) },   // shadow of rider and bike: colour of the shade, strength
  uShade: { value: new THREE.Vector4(1, 1, 1, 0) },                // what the shadow of the hero takes away beyond uShadowC, as baked shade does; w = 1: at night, when there is no sun to take away
  uHeroC: { value: new THREE.Vector4(0.5, 0.52, 0.58, 1) },        // the same for models whose picture knows no sun: colour, share of the sun where the hero is
  uBodyA: { value: Array.from({ length: 10 }, () => new THREE.Vector4(0, -99, 0, 100)) }, uBodyB: { value: Array.from({ length: 10 }, () => new THREE.Vector4(0, -99, 0, 0)) }, uBodyC: { value: Array.from({ length: 10 }, () => new THREE.Vector3(0.2, 0.2, 0.2)) }, uBodyW: { value: [new THREE.Vector4(0, -99, 0, 0), new THREE.Vector4(0, -99, 0, 0)] }, uBodyN: { value: [new THREE.Vector4(0, 0, 1, 0), new THREE.Vector4(0, 0, 1, 0)] },      // limbs and wheels of the rider for the water (render/wet.js, body())
  uFeet: { value: [new THREE.Vector4(0, -99, 0, 0), new THREE.Vector4(0, -99, 0, 0)] },            // ground below the wheels (in a crash: below rider and bike), darkness
  uPeek: { value: new THREE.Vector4(0, 0, 1, 1) }, uPeekD: { value: 0 },      // where the rider is on the screen, one over his size there, and how far away: what comes between him and the camera gets a soft window (kits.js, PEEK)
  uFeetK: { value: new THREE.Vector4(9, 42, 0, 0) },               // width of the soft contact shadow along x and z, darkness of the crisp one per wheel
  uFolkK: { value: new THREE.Vector4(1, 0, 0, 0) }, uFolkS: { value: new THREE.Vector3() }, uFolkFeet: { value: [new THREE.Vector4(0, -99, 0, 0), new THREE.Vector4(0, -99, 0, 0), new THREE.Vector4(0, -99, 0, 0)] },   // who runs after the rider (render/folk.js): width of the hero's half of the shadow map, on / off, way to the other half; ground below both feet and below a second figure
};
// '#rrggbb' → display colour as it is, without conversion
export const disp = (hex, v = new THREE.Vector3()) => { const n = parseInt(hex.slice(1), 16); return v.set((n >> 16) / 255, (n >> 8 & 255) / 255, (n & 255) / 255); };

// The same curve as tone() in tools/bake/look.py: keep both in step
export const TONE = /* glsl */`
uniform float uExposure;
vec3 toDisplay( vec3 c ) {
  c = max( c, 0.0 ) * uExposure; float m = max( c.r, max( c.g, c.b ) ), k = 0.55 * m * m / ( m * m + 9.0 ); c += ( m - c ) * k;
  c = c * ( c * 2.43 + 0.16 ) / ( c * ( c * 2.36 + 0.66 ) + 0.13 ); return pow( clamp( c, 0.0, 1.0 ), vec3( 0.4545455 ) );
}`;
export function toneJS(r, g, b, e = U.uExposure.value) { const f = (c) => { c = c * (c * 2.43 + 0.16) / (c * (c * 2.36 + 0.66) + 0.13); return Math.pow(Math.min(1, Math.max(0, c)), 1 / 2.2); }; r *= e; g *= e; b *= e; const m = Math.max(r, g, b), k = 0.55 * m * m / (m * m + 9); return [f(r + (m - r) * k), f(g + (m - g) * k), f(b + (m - b) * k)]; }

// Vertex shader: haze between the camera and a point (v = point - camera, world axes), ready to be added: rgb is multiplied by a
export const FOG_V = /* glsl */`
uniform vec3 uFogC, uFogSun, uFogSunC; uniform vec4 uFogP, uFogQ;
vec4 fogOf( vec3 v ) {
  float d = length( v ), k = uFogP.y, a = uFogP.x * exp( - k * ( cameraPosition.y - uFogP.z ) ), t = v.y * k;
  float f = ( 1.0 - exp( - a * d * ( abs( t ) > 1e-3 ? ( 1.0 - exp( - t ) ) / t : 1.0 ) ) ) * uFogP.w;
  float s = max( dot( v / max( d, 1e-3 ), uFogSun ), 0.0 ); return vec4( mix( uFogC, uFogSunC, pow( s, uFogQ.x ) * uFogQ.y ) * f, f );
}`;
// The same baked scenery at another time of day (`mood` in looks.json): its dark and its light parts are tinted apart, w = how much of the
// colour stays. Materials ask moody.on when they are made, so maps without a mood do not pay for it. Pictures of scenery (SHOT) are taken without.
// moody.leaf: autumn (`dry` in looks.json), whatever is leaf green changes its colour (kits.js)
export const moody = { on: false, leaf: false, turf: false };
export const MOOD = /* glsl */`
#if defined( MOOD ) && ! defined( SHOT )
  uniform mediump vec4 uMoodA; uniform mediump vec3 uMoodB;
  mediump vec3 mood( mediump vec3 c ) { mediump float l = dot( c, vec3( 0.30, 0.55, 0.15 ) ); return mix( vec3( l ), c, uMoodA.w ) * mix( uMoodA.rgb, uMoodB, min( l * 1.15, 1.0 ) ); }
#else
  #define mood( c ) c
#endif`;
// Shadow of the hero on scenery that has no light of its own. Vertex: vSh = shadowCoord( world position ); fragment: c *= heroShadow( sun )
// or, where the share of the sun is known per pixel, heroLit() (1 = no shadow) and contact() (dark spots where the wheels touch) by themselves
export const SHADOW_V = /* glsl */`
uniform mat4 uShadowM; varying highp vec3 vSh, vP; vec3 shadowCoord( vec3 p ) { vP = p; return ( uShadowM * vec4( p, 1.0 ) ).xyz; }`;
export const SHADOW_F = /* glsl */`
uniform highp sampler2DShadow uShadowT; uniform vec4 uShadowC, uShade, uHeroC, uFeetK; uniform highp vec4 uFeet[ 2 ], uFolkFeet[ 3 ]; uniform vec4 uFolkK; uniform highp vec3 uFolkS; varying highp vec3 vSh, vP;
float shadeOf( highp vec3 p, float half2 ) {
  if( p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0 ) return 1.0; highp vec3 q = vec3( p.x * uFolkK.x + half2, p.yz );
  #ifdef SOFT
    float s = 0.0, o = 0.0019 /* not two points of the map: further apart the four looks lie beside each other as four shadows, and a low sun draws them out to long scratches */, k = o * uFolkK.x; s += texture( uShadowT, q + vec3( - k, - 0.4 * o, 0.0 ) ); s += texture( uShadowT, q + vec3( 0.4 * k, - o, 0.0 ) ); s += texture( uShadowT, q + vec3( k, 0.4 * o, 0.0 ) ); s += texture( uShadowT, q + vec3( - 0.4 * k, o, 0.0 ) ); s *= 0.25;
  #else
    float s = texture( uShadowT, q );
  #endif
  vec2 e = abs( p.xy * 2.0 - 1.0 ); return mix( s, 1.0, smoothstep( 0.9, 1.0, max( e.x, e.y ) ) );
}
float heroLit() { float s = shadeOf( vSh, 0.0 ); if( uFolkK.y > 0.5 ) s = min( s, shadeOf( vSh + uFolkS, 0.5 ) ); return s; }
// the same for the feet of the folk
float folkFeet() {
  if( uFolkFeet[ 0 ].w + uFolkFeet[ 2 ].w == 0.0 ) return 1.0; highp vec3 a = vP - uFolkFeet[ 0 ].xyz, b = vP - uFolkFeet[ 1 ].xyz, c = vP - uFolkFeet[ 2 ].xyz; if( min( min( dot( a, a ), dot( b, b ) ), dot( c, c ) ) > 1.5 ) return 1.0; a *= a; b *= b; c *= c;
  vec3 k = vec3( 34.0, 60.0, 70.0 ); return ( 1.0 - uFolkFeet[ 0 ].w * exp( - dot( a, k ) ) ) * ( 1.0 - uFolkFeet[ 1 ].w * exp( - dot( b, k ) ) ) * ( 1.0 - uFolkFeet[ 2 ].w * exp( - dot( c, vec3( 7.0, 30.0, 9.0 ) ) ) );
}
// Soft darkness below the bike and a small crisp line where the tyre presses on the ground
float contact() {
  highp vec3 a = vP - uFeet[ 0 ].xyz, b = vP - uFeet[ 1 ].xyz; float f = folkFeet(); if( min( dot( a, a ), dot( b, b ) ) > 4.0 ) return f; a *= a; b *= b; vec3 k = vec3( uFeetK.x, 14.0, uFeetK.y );
  float w = uFeet[ 0 ].w * exp( - dot( a, k ) ) + uFeet[ 1 ].w * exp( - dot( b, k ) ), t = uFeetK.z * exp( - dot( a, vec3( 130.0, 160.0, 760.0 ) ) ) + uFeetK.w * exp( - dot( b, vec3( 130.0, 160.0, 760.0 ) ) );
  return f * ( 1.0 - min( w, 0.8 ) ) * ( 1.0 - min( t, 0.8 ) );
}
vec3 heroShadow( float sun ) { return mix( vec3( 1.0 ), uHeroC.rgb, ( 1.0 - heroLit() ) * uHeroC.a * sun ) * contact(); }`;

const C = THREE.ShaderChunk;
C.colorspace_pars_fragment += TONE;
// Rider and bike: the same curve, but the brightest channel decides and the others follow, so red paint in the sun stays red
C.colorspace_pars_fragment += /* glsl */`
vec3 toDisplayHero( vec3 c ) {
  c = max( c, 0.0 ); float m = max( max( c.r, max( c.g, c.b ) ), 1e-4 ), l = m * uExposure, t = l * ( l * 2.43 + 0.16 ) / ( l * ( l * 2.36 + 0.66 ) + 0.13 );
  vec3 h = c / m * min( t, 1.0 ); h += ( vec3( t ) - h ) * 0.65 * smoothstep( 2.5, 9.0, l ); return mix( toDisplay( c ), pow( clamp( h, 0.0, 1.0 ), vec3( 0.4545455 ) ), 0.72 );
}`;
C.tonemapping_fragment = 'gl_FragColor.rgb = toDisplayHero( gl_FragColor.rgb );';
C.colorspace_fragment = '';
C.fog_pars_vertex = `
#ifdef USE_FOG
  ${FOG_V}
  varying vec4 vFog;
#endif`;
C.fog_vertex = `
#ifdef USE_FOG
  vFog = fogOf( transpose( mat3( viewMatrix ) ) * mvPosition.xyz );
#endif`;
C.fog_pars_fragment = `
#ifdef USE_FOG
  varying vec4 vFog;
#endif`;
C.fog_fragment = `
#ifdef USE_FOG
  gl_FragColor.rgb = gl_FragColor.rgb * ( 1.0 - vFog.a ) + vFog.rgb;
#endif`;

// Every material receives the shared uniforms; `patch` adds a material-specific edit on top.
// (what a material wants different for itself lies in its userData.own)
THREE.Material.prototype.onBeforeCompile = function onBeforeCompileGlobal(shader) { Object.assign(shader.uniforms, U, this?.userData?.own); };
let ids = 0;
export function patch(material, fn, key = 'p' + ids++) {
  const prev = Object.prototype.hasOwnProperty.call(material, 'onBeforeCompile') ? material.onBeforeCompile : null, pk = Object.prototype.hasOwnProperty.call(material, 'customProgramCacheKey') ? material.customProgramCacheKey() : '';
  material.onBeforeCompile = function (shader, renderer) { Object.assign(shader.uniforms, U); prev?.call(this, shader, renderer); fn(shader, renderer); };
  material.customProgramCacheKey = () => pk + '|' + key;
  material.needsUpdate = true;
  return material;
}

// Wind for foliage that is lit by the engine (nature kit). Vertex colour alpha = sway weight; whole plants lean, tips flutter.
export function foliage(material, { sway = 0.06, flutter = 0.02, bend = false, translucency = 0.5, normalUp = 0 } = {}) {
  return patch(material, (s) => {
    s.uniforms.uSway = { value: new THREE.Vector4(sway, flutter, translucency, normalUp) };
    s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>
      uniform float uTime; uniform vec4 uWind, uSway, uHero;`)
      .replace('#include <beginnormal_vertex>', `#include <beginnormal_vertex>
      objectNormal = normalize( mix( objectNormal, vec3( 0.0, 1.0, 0.0 ), uSway.w ) );`)
      .replace('#include <project_vertex>', `
      vec4 wp4 = vec4( transformed, 1.0 );
      #ifdef USE_INSTANCING
        wp4 = instanceMatrix * wp4;
      #endif
      wp4 = modelMatrix * wp4;
      #if defined( USE_COLOR_ALPHA )
        float sw = color.a;
      #else
        float sw = 0.0;
      #endif
      float ph = dot( wp4.xz, vec2( 0.11, 0.07 ) );
      float gust = 0.55 + 0.45 * sin( uTime * 0.9 + ph * 1.7 ) + 0.25 * sin( uTime * 2.3 + ph * 4.1 );
      vec2 wo = uWind.xy * uWind.z * uSway.x * gust * sw;
      wo += uSway.y * sw * uWind.z * vec2( sin( uTime * 6.1 + wp4.y * 3.0 + wp4.x * 5.0 ), cos( uTime * 5.3 + wp4.z * 6.0 ) );
      ${bend ? `vec2 hd = wp4.xz - uHero.xz; float hh = exp( - dot( hd, hd ) * 1.1 ) * clamp( uHero.w * 0.12, 0.0, 1.0 ) * step( abs( wp4.y - uHero.y ), 1.8 );
      wo += normalize( hd + vec2( 0.001 ) ) * hh * 0.35 * sw; wp4.y -= hh * 0.12 * sw;` : ''}
      wp4.xz += wo; wp4.y -= dot( wo, wo ) * 0.35;
      vec4 mvPosition = viewMatrix * wp4;
      gl_Position = projectionMatrix * mvPosition;`);
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform vec4 uSway;')
      .replace('#include <color_fragment>', `
      #ifdef USE_COLOR
        diffuseColor.rgb *= vColor.rgb;
      #endif
      #ifdef USE_MAP
        { vec2 ts = vMapUv * vec2( textureSize( map, 0 ) ); float ml = 0.5 * log2( max( dot( dFdx( ts ), dFdx( ts ) ), dot( dFdy( ts ), dFdy( ts ) ) ) ); diffuseColor.a *= 1.0 + max( 0.0, ml ) * 0.22; }
      #endif`)
      .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>
      #if NUM_DIR_LIGHTS > 0
        { float back = max( dot( - geometryNormal, directionalLights[ 0 ].direction ), 0.0 ) * 0.6 + pow( max( dot( - geometryViewDir, directionalLights[ 0 ].direction ), 0.0 ), 4.0 );
          reflectedLight.directDiffuse += diffuseColor.rgb * directionalLights[ 0 ].color * back * uSway.z * 0.32; }
      #endif`);
  }, `fol${bend ? 1 : 0}`);
}
