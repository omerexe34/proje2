// Shared tileable materials. Props reference them by material name "T_<name>" (optionally "T_<name>__rrggbb" for a
// tint), and are UV-mapped in metres: 1 UV unit = 1 m on the surface.
import * as THREE from 'three';

// tile: size of one texture repeat in metres. color: fallback colour while no texture file exists.
export const LIB = {
  soil:        { tile: 2.0, color: '#6b4a32', rough: 1.0 },
  forestfloor: { tile: 2.5, color: '#4b4a2c', rough: 1.0 },
  grass:       { tile: 2.5, color: '#5d7a34', rough: 1.0 },
  tuffsoil:    { tile: 3.0, color: '#d6b48c', rough: 1.0 },
  tuffrock:    { tile: 4.0, color: '#dcbc97', rough: 1.0 },
  rock:        { tile: 4.0, color: '#85827b', rough: 0.95 },
  gravel:      { tile: 2.5, color: '#8c857a', rough: 1.0 },
  snow:        { tile: 3.0, color: '#eef3fa', rough: 0.75 },
  ice:         { tile: 3.0, color: '#a9cfe2', rough: 0.25 },
  cobble:      { tile: 2.0, color: '#77736e', rough: 0.85 },
  stonewall:   { tile: 2.0, color: '#a2988a', rough: 0.95 },
  planks:      { tile: 2.0, color: '#9a7650', rough: 0.85 },
  bark:        { tile: 1.0, color: '#5b4636', rough: 1.0 },
  rooftile:    { tile: 2.0, color: '#b4552f', rough: 0.85 },
  plaster:     { tile: 2.0, color: '#e9e4da', rough: 0.95 },
  metal:       { tile: 1.0, color: '#c9cdd2', rough: 0.45, metal: 0.6 },
};

export class MaterialLib {
  constructor({ base = 'assets/textures/', anisotropy = 4, available = null } = {}) {
    this.base = base; this.anisotropy = anisotropy; this.available = available;
    this.tex = new Map(); this.mats = new Map(); this.pending = [];
  }
  texture(file, srgb) {
    if (this.tex.has(file)) return this.tex.get(file);
    const t = new THREE.Texture();
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = this.anisotropy;
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.flipY = true;
    this.pending.push(new Promise((ok) => {
      const img = new Image();
      img.onload = () => { t.image = img; t.needsUpdate = true; ok(true); };
      img.onerror = () => { t.userData.missing = true; ok(false); };
      img.src = this.base + file;
    }));
    this.tex.set(file, t);
    return t;
  }
  // vc: variant that multiplies the vertex colours
  get(name, tint, vc = false) {
    if (vc) { const b = this.get(name, tint), k = b.name + '|vc'; if (!this.mats.has(k)) { const c = b.clone(); c.name = b.name; c.vertexColors = true; this.mats.set(k, c); } return this.mats.get(k); }
    const key = name + (tint ? '__' + tint : '');
    if (this.mats.has(key)) return this.mats.get(key);
    const d = LIB[name] || { tile: 1, color: '#ff00ff', rough: 1 };
    const m = new THREE.MeshStandardMaterial({ name: 'T_' + key, roughness: d.rough, metalness: d.metal || 0 });
    const has = !this.available || this.available.has(name);
    if (has) {
      const rep = (t) => { t.repeat.setScalar(1 / d.tile); return t; };
      m.map = rep(this.texture(name + '_c.webp', true));
      m.normalMap = rep(this.texture(name + '_n.webp', false));
      m.roughnessMap = m.aoMap = rep(this.texture(name + '_r.webp', false));
      if (tint) m.color.set('#' + tint);
    } else m.color.set(tint ? '#' + tint : d.color);
    this.mats.set(key, m);
    return m;
  }
  // Swaps every "T_*" material below root for the shared one; keeps vertex-colour AO when the mesh has it.
  apply(root) {
    root.traverse((o) => {
      if (!o.isMesh) return;
      const swap = (m) => {
        if (!m.name.startsWith('T_')) return m;
        const [name, tint] = m.name.slice(2).split('__');
        const lib = this.get(name.replace(/\.\d+$/, ''), tint && tint.slice(0, 6));
        if (!o.geometry.attributes.color) return lib;
        return this.get(name.replace(/\.\d+$/, ''), tint && tint.slice(0, 6), true);
      };
      o.material = Array.isArray(o.material) ? o.material.map(swap) : swap(o.material);
    });
    return root;
  }
  // Resolves when all requested textures are in; materials whose files are missing fall back to a flat colour.
  async ready() {
    await Promise.all(this.pending);
    for (const m of this.mats.values()) {
      if (!m.map?.userData.missing) continue;
      const [name, tint] = m.name.slice(2).split('__');
      m.map = m.normalMap = m.roughnessMap = m.aoMap = null;
      m.color.set(tint ? '#' + tint.slice(0, 6) : LIB[name]?.color || '#ff00ff'); m.needsUpdate = true;
    }
  }
}
