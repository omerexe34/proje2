// Recolourable "paint" materials.
//
// Hero models (riders, bikes) name such materials PAINT_<slot>. Their base-colour texture is not a colour but a
// mask: black = colour 0 (main), red = colour 1 (secondary), green = colour 2 (accent), blue = colour 3 (logo/detail).
// This keeps one small texture per design and lets the garage recolour it freely.
import * as THREE from 'three';

export function applyPaint(material, colors) {
  const u = material.userData.paint || (material.userData.paint = {
    c0: { value: new THREE.Color('#d8d8d8') }, c1: { value: new THREE.Color('#333333') },
    c2: { value: new THREE.Color('#ff4b1f') }, c3: { value: new THREE.Color('#ffffff') },
  });
  if (!material.userData.paintPatched) {
    material.userData.paintPatched = true;
    if (material.map) { material.map.colorSpace = THREE.NoColorSpace; material.map.needsUpdate = true; }
    material.color.set('#ffffff');
    const prev = material.onBeforeCompile;
    material.onBeforeCompile = (shader, renderer) => {
      prev?.call(material, shader, renderer);
      Object.assign(shader.uniforms, { uC0: u.c0, uC1: u.c1, uC2: u.c2, uC3: u.c3 });
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', '#include <common>\nuniform vec3 uC0, uC1, uC2, uC3;')
        .replace('#include <map_fragment>', /* glsl */`
          vec3 paintCol = uC0;
          #ifdef USE_MAP
            vec3 paintMask = texture2D( map, vMapUv ).rgb;
            paintCol = mix( paintCol, uC1, paintMask.r );
            paintCol = mix( paintCol, uC2, paintMask.g );
            paintCol = mix( paintCol, uC3, paintMask.b );
          #endif
          diffuseColor.rgb *= paintCol;`);
    };
    const key = (Object.prototype.hasOwnProperty.call(material, 'customProgramCacheKey') ? material.customProgramCacheKey() : '') + '|paint' + (material.map ? 'M' : ''); material.customProgramCacheKey = () => key;
    material.needsUpdate = true;
  }
  if (colors) colors.forEach((c, i) => c && u['c' + i]?.value.set(c));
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
