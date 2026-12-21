// Uniforms shared by every material (time, wind, atmosphere) and the upgraded fog that uses them.
import * as THREE from 'three';

export const U = {
  uTime: { value: 0 },
  uWind: { value: new THREE.Vector4(1, 0.3, 0.6, 0) },             // direction xz, strength, gust
  uFogSun: { value: new THREE.Vector3(0.4, 0.5, -0.5).normalize() },
  uFogSunCol: { value: new THREE.Color('#ffe2b8') },
  uFogP: { value: new THREE.Vector4(0.0035, 0.02, 0, 1) },         // density, height falloff, base height, max opacity
  uFogQ: { value: new THREE.Vector4(8, 0.7, 0, 0) },               // sun glow exponent, sun glow amount
  uHero: { value: new THREE.Vector4(0, 0, 0, 0) },                 // rider position, speed (grass bends away)
  uCookie: { value: whiteTexture() }, uCookieP: { value: new THREE.Vector4(0, 0.05, 0.6, 60) },   // dappled light / cloud shadows: strength, scale (1/m), wind drift, fade distance
};
function whiteTexture() { const t = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1); t.needsUpdate = true; return t; }

THREE.ShaderChunk.fog_pars_vertex = /* glsl */`
#ifdef USE_FOG
  varying vec3 vFogV;
#endif`;
THREE.ShaderChunk.fog_vertex = /* glsl */`
#ifdef USE_FOG
  vFogV = transpose( mat3( viewMatrix ) ) * mvPosition.xyz;
#endif`;
THREE.ShaderChunk.fog_pars_fragment = /* glsl */`
#ifdef USE_FOG
  varying vec3 vFogV;
  uniform vec3 fogColor; uniform float fogNear; uniform float fogFar;
  uniform vec3 uFogSun, uFogSunCol; uniform vec4 uFogP, uFogQ;
  uniform sampler2D uCookie; uniform vec4 uCookieP; uniform float uTime;
  // Light falling through leaves or between clouds: a drifting pattern projected along the sun direction
  float cookieLight() {
    if ( uCookieP.x < 0.004 ) return 1.0;
    vec3 wp = cameraPosition + vFogV; vec2 q = ( wp.xz - uFogSun.xz / max( uFogSun.y, 0.2 ) * wp.y ) * uCookieP.y;
    float a = texture2D( uCookie, q + uTime * uCookieP.z * 0.01 ).r, b = texture2D( uCookie, q * 0.61 + 0.37 - uTime * uCookieP.z * 0.007 ).g;
    return mix( 1.0, a * 0.62 + b * 0.38, uCookieP.x );
  }
  float fogAmount( vec3 v ) {
    float d = length( v ), k = uFogP.y, a = uFogP.x * exp( - k * ( cameraPosition.y - uFogP.z ) ), t = v.y * k;
    float od = a * d * ( abs( t ) > 1e-3 ? ( 1.0 - exp( - t ) ) / t : 1.0 );
    return ( 1.0 - exp( - od ) ) * uFogP.w;
  }
  vec3 fogTint( vec3 v ) { float s = max( dot( normalize( v ), uFogSun ), 0.0 ); return mix( fogColor, uFogSunCol, pow( s, uFogQ.x ) * uFogQ.y ); }
#endif`;
THREE.ShaderChunk.fog_fragment = /* glsl */`
#ifdef USE_FOG
  gl_FragColor.rgb = mix( gl_FragColor.rgb, fogTint( vFogV ), fogAmount( vFogV ) );
#endif`;

{ // the first directional light (sun or moon) is filtered by the cookie
  const k = 'lights_fragment_begin', a = 'vDirectionalShadowCoord[ i ] ) : 1.0;\n\t\t#endif';
  if (!THREE.ShaderChunk[k].includes(a)) console.warn('three.js light chunk changed: cookie disabled');
  THREE.ShaderChunk[k] = THREE.ShaderChunk[k].replace(a, a + `
		#if defined( USE_FOG ) && ( UNROLLED_LOOP_INDEX == 0 )
		directLight.color *= cookieLight();
		#endif`);
}

// Every material receives the shared uniforms; `patch` adds a material-specific edit on top.
THREE.Material.prototype.onBeforeCompile = function onBeforeCompileGlobal(shader) { Object.assign(shader.uniforms, U); };
let ids = 0;
export function patch(material, fn, key = 'p' + ids++) {
  const prev = Object.prototype.hasOwnProperty.call(material, 'onBeforeCompile') ? material.onBeforeCompile : null, pk = Object.prototype.hasOwnProperty.call(material, 'customProgramCacheKey') ? material.customProgramCacheKey() : '';
  material.onBeforeCompile = function (shader, renderer) { Object.assign(shader.uniforms, U); prev?.call(this, shader, renderer); fn(shader, renderer); };
  material.customProgramCacheKey = () => pk + '|' + key;
  material.needsUpdate = true;
  return material;
}

// Wind for foliage. Vertex colour alpha = sway weight; whole plants lean with the gusts, tips flutter.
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
    // light shining through the leaves: a little sun from behind, tinted by the leaf colour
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
