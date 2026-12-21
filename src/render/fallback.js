// Simple stand-ins for props whose model file is missing: keeps every level playable whatever happens to the assets.
import * as THREE from 'three';
const cache = new Map();
const mat = (c, o = {}) => { const k = c + JSON.stringify(o); if (!cache.has(k)) cache.set(k, new THREE.MeshStandardMaterial({ color: c, roughness: 0.95, ...o })); return cache.get(k); };
const at = (g, x, y, z) => g.translate(x, y, z);
export function fallbackProp(name) {
  if (/^(fir|cypress|poplar)/.test(name)) { const h = /young/.test(name) ? 4 : 14, r = /cypress|poplar/.test(name) ? 1.1 : 2.6, c = /snow/.test(name) ? '#dfe9f2' : '#2f4a2b'; return [{ geometry: at(new THREE.CylinderGeometry(0.12, 0.24, h * 0.4, 7), 0, h * 0.2, 0), material: mat('#4d3b2c') }, { geometry: at(new THREE.ConeGeometry(r, h * 0.55, 9), 0, h * 0.42, 0), material: mat(c) }, { geometry: at(new THREE.ConeGeometry(r * 0.68, h * 0.45, 9), 0, h * 0.72, 0), material: mat(c) }]; }
  if (/^(beech|olive|tree)/.test(name)) return [{ geometry: at(new THREE.CylinderGeometry(0.16, 0.26, 5, 7), 0, 2.5, 0), material: mat('#5a4a3c') }, { geometry: at(new THREE.IcosahedronGeometry(3.1, 1), 0, 7.2, 0), material: mat('#5d7f35') }];
  if (/^(rock|boulder|cliff|scree)/.test(name)) { const s = /boulder/.test(name) ? 2 : /cliff/.test(name) ? 4.5 : 0.45; return [{ geometry: at(new THREE.DodecahedronGeometry(s, 0).scale(1.2, 0.8, 1), 0, s * 0.4, 0), material: mat('#807d76', { flatShading: true }) }]; }
  if (/^(log|stump|roots)/.test(name)) return [{ geometry: at(new THREE.CylinderGeometry(0.2, 0.22, 2.4, 9).rotateZ(Math.PI / 2), 0, 0.18, 0), material: mat('#5a4636') }];
  if (/^(grass|fern|flower|reeds|thistle|ivy|mushroom|shrub|rhodo)/.test(name)) { const big = /shrub|rhodo/.test(name); return [{ geometry: at(new THREE.ConeGeometry(big ? 0.6 : 0.16, big ? 0.9 : 0.3, 5), 0, big ? 0.4 : 0.14, 0), material: mat(/dry/.test(name) ? '#a8955a' : /purple|rhodo/.test(name) ? '#8a5a9a' : '#5f7d33') }]; }
  return [{ geometry: at(new THREE.BoxGeometry(0.6, 0.9, 0.6), 0, 0.45, 0), material: mat('#b08050') }];
}
