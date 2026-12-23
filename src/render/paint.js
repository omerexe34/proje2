// Recolourable "paint" materials.
//
// Hero models (riders, bikes) name such materials PAINT_<slot>. Their base-colour texture is not a colour but a
// mask: black = colour 0 (main), red = colour 1 (secondary), green = colour 2 (accent), blue = colour 3 (logo/detail).
// This keeps one small texture per design and lets the garage recolour it freely.
// Shoes: white in the mask = not painted at all, the part's own colour (vertex colour): soles and socks.
//
// The hard paint of the bikes also has a finish per colour (FINISH in shine.js: metal under the colour, roughness of the skin, flakes, carbon weave). It is
// made of plain numbers, so a new paint never needs a new shader.
import * as THREE from 'three';

// Close up: edges of letters and stripes one pixel wide, however large the picture is drawn; what runs slowly from one colour into the other stays soft. size: points of the picture
export const CRISP = (size) => `{ vec2 q = vMapUv * ${size}; float near = 1.0 - smoothstep( 0.5, 1.2, max( length( dFdx( q ) ), length( dFdy( q ) ) ) ); vec3 steep = fwidth( paintMask ); paintMask = mix( paintMask, clamp( ( paintMask - 0.5 ) / max( steep, vec3( 0.03 ) ) + 0.5, 0.0, 1.0 ), near * smoothstep( 0.008, 0.024, steep ) ); }`;

export function applyPaint(material, colors, fin) {
  const u = material.userData.paint || (material.userData.paint = {
    c0: { value: new THREE.Color('#d8d8d8') }, c1: { value: new THREE.Color('#333333') },
    c2: { value: new THREE.Color('#ff4b1f') }, c3: { value: new THREE.Color('#ffffff') },
    ...(fin && { f0: { value: new THREE.Vector4() }, f1: { value: new THREE.Vector4() }, f2: { value: new THREE.Vector4() }, f3: { value: new THREE.Vector4() }, m: { value: 1 } }),
  });
  if (!material.userData.paintPatched) {
    material.userData.paintPatched = true; const hard = !!u.f0; const own = material.name === 'PAINT_Shoes', dark = material.name === 'PAINT_Gloves' && !!material.metalnessMap;
    if (material.map) { material.map.colorSpace = THREE.NoColorSpace; material.map.needsUpdate = true; }
    material.color.set('#ffffff');
    const prev = material.onBeforeCompile;
    material.onBeforeCompile = (shader, renderer) => {
      prev?.call(material, shader, renderer);
      Object.assign(shader.uniforms, { uC0: u.c0, uC1: u.c1, uC2: u.c2, uC3: u.c3, ...(hard && { uF0: u.f0, uF1: u.f1, uF2: u.f2, uF3: u.f3, uUvM: u.m }) });
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', '#include <common>\nuniform vec3 uC0, uC1, uC2, uC3;' + (hard ? ' uniform vec4 uF0, uF1, uF2, uF3; uniform float uUvM;' : ''))
        .replace('#include <map_fragment>', /* glsl */`
          vec3 paintCol = uC0;${hard ? ' vec4 paintFin = uF0;' : ''}
          #ifdef USE_MAP
            vec3 paintMask = texture2D( map, vMapUv ).rgb;
${hard ? `            ${CRISP('vec2( textureSize( map, 0 ) )')}
` : ''}            paintCol = mix( paintCol, uC1, paintMask.r );
            paintCol = mix( paintCol, uC2, paintMask.g );
            paintCol = mix( paintCol, uC3, paintMask.b );${hard ? `
            paintFin = mix( mix( mix( paintFin, uF1, paintMask.r ), uF2, paintMask.g ), uF3, paintMask.b );` : ''}
          ${!own ? '' : 'paintCol = mix( paintCol, vec3( 1.0 ), smoothstep( 0.3, 0.7, paintMask.r * paintMask.g * paintMask.b ) );'}
          ${!dark ? '' : 'paintCol = mix( paintCol, vec3( 0.016, 0.017, 0.0195 ), texture2D( metalnessMap, vMetalnessMapUv ).b );      // gloves: palm, rubber and elastic are charcoal in every colour set (blue of the ORM picture; the cloth has no metal)'}
          #endif
          diffuseColor.rgb *= paintCol;`);
    };
    const key = (Object.prototype.hasOwnProperty.call(material, 'customProgramCacheKey') ? material.customProgramCacheKey() : '') + '|paint' + (material.map ? 'M' : '') + (hard ? 'H' : '') + (own ? 'O' : '') + (dark ? 'D' : ''); material.customProgramCacheKey = () => key;
    material.needsUpdate = true;
  }
  if (colors) colors.forEach((c, i) => c && u['c' + i]?.value.set(c));
  if (fin && u.f0) for (let i = 0; i < 4; i++) u['f' + i].value.fromArray(fin[i] || fin[0]);
  return material;
}

// Applies { slotName: [c0, c1, c2, c3] } to every PAINT_<slotName> material below root.
export function paintModel(root, scheme) {
  root.traverse((o) => {
    if (!o.isMesh) return;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      if (!m.name.startsWith('PAINT_')) continue;
      applyPaint(m, scheme?.[m.name.slice(6)] || scheme?.['*']);
    }
  });
}
