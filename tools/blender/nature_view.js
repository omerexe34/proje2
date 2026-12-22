// Viewer hook for the nature kit: treats LEAF_* like the game does (vertex alpha = sway weight, not opacity; bent normals are
// not flipped on back faces; mip-aware alpha test; a little light shining through) and can lay out test scenes.
//   node tools/shot.mjs "dev/viewer.html?m=assets/models/kit_trees.glb&cams=side&hook=tools/blender/nature_view.js&scene=lods&t=fir_a" out.png --wait window.__ready
//   (several kits: m=assets/models/kit_trees.glb,assets/models/kit_plants.glb,…)
//   scene=lods&t=fir_a[&d=25]     LOD0, LOD1, LOD2 next to each other, seen from d metres
//   scene=row&t=a,b,c&gap=6       props in a row; d, h, up: camera; rot: turn every prop; floor=grass: a ground texture
//   scene=forest&trees=a,b&small=c,d&n=30&ns=200&far=40&seed=4&floor=forestfloor    a small wood, levels of detail by distance
//   raw=1                         the materials as they are in the file
import * as THREE from 'three';
import { MaterialLib } from '../../src/render/materials.js';

export function leaf(m, { trans = 0.35, graze = /impostor/.test(m.name) ? [.12, .45] : /broad/.test(m.name) ? [.03, .30] : [.01, .12] } = {}) {
  if (m.userData.leaf) return m; m.userData.leaf = true;
  m.alphaToCoverage = true; if (m.map) m.map.anisotropy = 4;
  m.onBeforeCompile = (s) => {
    s.fragmentShader = s.fragmentShader
      .replace('#include <color_fragment>', 'diffuseColor.rgb *= vColor.rgb;')
      .replace('#include <alphatest_fragment>', /* glsl */`
        { vec2 tx = vMapUv * vec2(textureSize(map, 0)); vec2 dx = dFdx(tx), dy = dFdy(tx);
          float mip = max(0., .5 * log2(max(dot(dx, dx), dot(dy, dy))));
          diffuseColor.a *= 1. + mip * .22;
          vec3 gn = normalize(cross(dFdx(vViewPosition), dFdy(vViewPosition))); diffuseColor.a *= smoothstep(${graze[0].toFixed(3)}, ${graze[1].toFixed(3)}, abs(dot(gn, normalize(vViewPosition))));
          diffuseColor.a = clamp((diffuseColor.a - alphaTest) / max(fwidth(diffuseColor.a), 1e-4) + .5, 0., 1.);
          if (diffuseColor.a < .02) discard; }`)
      .replace('#include <normal_fragment_begin>', THREE.ShaderChunk.normal_fragment_begin.replace('normal *= faceDirection;', ''))
      .replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\n material.specularColor = material.specularColorBlended = vec3(.018); material.specularF90 = .25;')
      .replace('#include <lights_fragment_end>', /* glsl */`#include <lights_fragment_end>
        #if NUM_DIR_LIGHTS > 0
        { vec3 L = directionalLights[0].direction; float t = saturate(dot(-normal, L) * .5 + .5) * .5 + pow(saturate(dot(-normalize(vViewPosition), L)), 4.) * .8;
          reflectedLight.directDiffuse += directionalLights[0].color * diffuseColor.rgb * vec3(1.15, 1.2, .55) * t * ${trans.toFixed(3)} * vColor.g * RECIPROCAL_PI; }
        #endif`);
  };
  m.customProgramCacheKey = () => 'leaf' + trans + graze; m.needsUpdate = true;
  return m;
}
const rnd = (s) => { let a = s >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };

export default async function hook({ scene, root, views, q }) {
  root.traverse((o) => { if (o.isMesh) for (const m of [].concat(o.material)) if (m.name.startsWith('LEAF_') && q.get('raw') !== '1') leaf(m); });
  const ground = scene.children.find((c) => c.geometry?.type === 'CircleGeometry'), sun = scene.children.find((c) => c.isDirectionalLight);
  if (ground && q.get('gcol')) ground.material.color.set('#' + q.get('gcol'));
  const mode = q.get('scene'); if (!mode) return;
  const kit = {}; for (const s of [...root.children]) { for (const c of [...s.children]) kit[c.name] = c; root.remove(s); }
  const put = (name, x, y, z, rot = 0, s = 1) => { const o = kit[name].clone(); o.position.set(x, y, z); o.rotation.y = rot; o.scale.setScalar(s); root.add(o); return o; };
  const light = (x, y, z, R) => { const d = sun.position.clone().sub(sun.target.position).normalize(); sun.target.position.set(x, y, z); sun.position.copy(sun.target.position).addScaledVector(d, R * 3); const c = sun.shadow.camera;
    Object.assign(c, { left: -R, right: R, top: R, bottom: -R, near: .1, far: R * 7 }); c.updateProjectionMatrix(); sun.shadow.normalBias = .03; sun.shadow.mapSize.set(4096, 4096); };
  const cam = (i, p, t) => { const c = views[i]; c.position.set(...p); c.near = .1; c.far = 600; c.lookAt(...t); c.userData.t.set(...t); };
  scene.children.find((c) => c.geometry?.type === 'SphereGeometry').scale.setScalar(8);
  if (ground) { ground.scale.setScalar(300 / ground.geometry.parameters.radius); ground.position.set(0, 0, 0); }
  if (q.get('floor')) { const lib = new MaterialLib({ base: '../assets/textures/' }), m = lib.get(q.get('floor')); await lib.ready(); const g = ground.geometry, u = g.attributes.uv; for (let i = 0; i < u.count; i++) u.setXY(i, u.getX(i) * 600, u.getY(i) * 600); ground.material = m; }
  if (mode === 'lods') {
    const t = q.get('t'), d = Number(q.get('d') || 25), b = new THREE.Box3().setFromObject(kit[t]), w = Math.max(b.max.x - b.min.x, b.max.z - b.min.z) * 1.05;
    ['', '_lod1', '_lod2'].forEach((l, i) => kit[t + l] && put(t + l, (i - 1) * w, 0, 0, Number(q.get('rot') || 0)));
    light(0, b.max.y / 2, 0, Math.max(w * 1.8, b.max.y)); const h = Math.min(b.max.y, d * .55);
    cam(0, [0, h * .45 + 1, d], [0, h * .5, 0]);
  } else if (mode === 'row') {
    const t = q.get('t').split(','), gap = Number(q.get('gap') || 6); t.forEach((n, i) => put(n, (i - (t.length - 1) / 2) * gap, 0, 0, Number(q.get('rot') || 0)));
    const d = Number(q.get('d') || 25), h = Number(q.get('h') || 3); light(0, h, 0, Math.max(gap * t.length * .6, h * 2)); cam(0, [0, h + Number(q.get('up') || 1), d], [0, h, 0]);
  } else if (mode === 'forest') {
    const r = rnd(Number(q.get('seed') || 5)), slope = Number(q.get('slope') || .12), H = (x, z) => -x * slope + (z < -6 ? (-6 - z) * .22 : 0) + Math.sin(x * .3 + z * .2) * .15;
    if (ground) { const g = new THREE.PlaneGeometry(240, 240, 160, 160).rotateX(-Math.PI / 2), p = g.attributes.position; for (let i = 0; i < p.count; i++) p.setY(i, H(p.getX(i), p.getZ(i))); const u = g.attributes.uv; for (let i = 0; i < u.count; i++) u.setXY(i, u.getX(i) * 240, u.getY(i) * 240);
      g.computeVertexNormals(); ground.geometry = g; ground.scale.setScalar(1); ground.receiveShadow = true; }
    const eye = [0, H(0, 0) + 2.4, 9], trees = (q.get('trees') || 'fir_a,fir_b,fir_c').split(','), small = (q.get('small') || '').split(',').filter(Boolean), done = [];
    const N = Number(q.get('n') || 40), far = Number(q.get('far') || 60);
    for (let i = 0, k = 0; k < N && i < 4000; i++) {
      const z = -4 - Math.pow(r(), 1.3) * far, x = (r() - .5) * (30 + -z * 1.5); if (done.some(([a, b]) => Math.hypot(a - x, b - z) < 3.4)) continue; done.push([x, z]); k++;
      const d = Math.hypot(x - eye[0], z - eye[2]), t = trees[Math.floor(r() * trees.length)], l = d < 25 ? '' : d < 60 ? '_lod1' : '_lod2'; put(kit[t + l] ? t + l : t, x, H(x, z) - .05, z, r() * 6.28, .85 + r() * .3);
    }
    for (let i = 0; i < Number(q.get('ns') || 80) && small.length; i++) { const z = 3 - Math.pow(r(), 1.2) * 26, x = (r() - .5) * (14 + -z * 1.2); if (Math.abs(z) < 1.1) continue; put(small[Math.floor(r() * small.length)], x, H(x, z) - .02, z, r() * 6.28, .8 + r() * .5); }
    light(0, 3, -14, 34); cam(0, eye, [1, H(1, 0) + 2.2, -6]);
    if (views[1]) cam(1, [-6, 6, 26], [2, 6, -20]);
    if (q.get('fog') !== '0') scene.fog = new THREE.Fog('#c3d3dc', 25, 170);
  }
  root.updateMatrixWorld(true); root.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = !/_lod2/.test(o.name + o.parent.name); });
}
