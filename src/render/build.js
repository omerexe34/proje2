// Small geometry builder for everything assembled at run time (wooden features, posts, fences, tape). UVs are metres.
import * as THREE from 'three';

const _q = new THREE.Quaternion(), _x = new THREE.Vector3(), _y = new THREE.Vector3(), _z = new THREE.Vector3(), _m = new THREE.Matrix4(), _p = new THREE.Vector3(), _n = new THREE.Vector3();
const FACES = [[1, 0, 0, 2, 1], [-1, 0, 0, 2, 1], [0, 1, 0, 0, 2], [0, -1, 0, 0, 2], [0, 0, 1, 0, 1], [0, 0, -1, 0, 1]];   // normal, u axis, v axis

export class Geo {
  constructor() { this.p = []; this.n = []; this.u = []; this.c = []; this.i = []; }
  get empty() { return !this.i.length; }
  vert(x, y, z, nx, ny, nz, u, v, c) { this.p.push(x, y, z); this.n.push(nx, ny, nz); this.u.push(u, v); this.c.push(c[0], c[1], c[2]); return this.p.length / 3 - 1; }
  // Box centred at c with full size s, rotated by q. uv runs along the longest local axis (wood grain). shade: [r,g,b]
  box(c, s, q, shade = [1, 1, 1], { grain = null, uo = 0, vo = 0, ao = 0 } = {}) {
    const S = [s.x ?? s[0], s.y ?? s[1], s.z ?? s[2]], g = grain ?? S.indexOf(Math.max(...S)), cc = [c.x ?? c[0], c.y ?? c[1], c.z ?? c[2]]; if (q) _q.copy(q); else _q.identity();
    for (const [nx, ny, nz, ua, va] of FACES) {
      const U = va === g ? va : ua, V = va === g ? ua : va, N = [nx, ny, nz], sg = nx + ny + nz, base = this.p.length / 3; _n.set(nx, ny, nz).applyQuaternion(_q);
      for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) { const l = [N[0] * S[0] / 2, N[1] * S[1] / 2, N[2] * S[2] / 2]; l[ua] = a * S[ua] / 2; l[va] = b * S[va] / 2; const uvu = l[U] + uo, uvv = l[V] + vo; _p.set(l[0], l[1], l[2]).applyQuaternion(_q); const k = 1 - ao * (l[1] < 0 ? 1 : 0); this.vert(_p.x + cc[0], _p.y + cc[1], _p.z + cc[2], _n.x, _n.y, _n.z, uvu, uvv, [shade[0] * k, shade[1] * k, shade[2] * k]); }
      const cw = (ua === 0 && va === 2) || (ua === 2 && va === 1) ? -1 : 1; if (sg * cw > 0) this.i.push(base, base + 1, base + 2, base, base + 2, base + 3); else this.i.push(base, base + 2, base + 1, base, base + 3, base + 2);
    }
    return this;
  }
  // Rectangular beam from a to b (THREE.Vector3), width w (sideways), height h
  beam(a, b, w, h, shade, opt) { _x.subVectors(b, a); const L = _x.length(); if (L < 1e-4) return this; _x.divideScalar(L); _z.set(0, 0, 1); if (Math.abs(_x.z) > 0.95) _z.set(1, 0, 0); _y.crossVectors(_z, _x).normalize(); _z.crossVectors(_x, _y); const q = new THREE.Quaternion().setFromRotationMatrix(_m.makeBasis(_x, _y, _z)); return this.box({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 }, [L, h, w], q, shade, opt); }
  // Round log from a to b
  log(a, b, r0, r1 = r0, sides = 8, shade = [1, 1, 1], { caps = true, capShade = null, uo = 0 } = {}) {
    const ax = new THREE.Vector3().subVectors(b, a), L = ax.length(); if (L < 1e-4) return this; ax.divideScalar(L); const t = Math.abs(ax.y) > 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0), e1 = new THREE.Vector3().crossVectors(ax, t).normalize(), e2 = new THREE.Vector3().crossVectors(ax, e1), base = this.p.length / 3, sl = (r0 - r1) / L;
    for (let k = 0; k <= sides; k++) { const an = k / sides * Math.PI * 2, c = Math.cos(an), s = Math.sin(an), nx = e1.x * c + e2.x * s, ny = e1.y * c + e2.y * s, nz = e1.z * c + e2.z * s, u = k / sides * Math.PI * 2 * r0; this.vert(a.x + nx * r0, a.y + ny * r0, a.z + nz * r0, nx + ax.x * sl, ny + ax.y * sl, nz + ax.z * sl, u, uo, shade); this.vert(b.x + nx * r1, b.y + ny * r1, b.z + nz * r1, nx + ax.x * sl, ny + ax.y * sl, nz + ax.z * sl, u, uo + L, shade); }
    for (let k = 0; k < sides; k++) { const q = base + k * 2; this.i.push(q, q + 2, q + 1, q + 1, q + 2, q + 3); }
    if (caps) for (const [P, r, sg] of [[a, r0, -1], [b, r1, 1]]) { const cs = capShade || shade, c0 = this.vert(P.x, P.y, P.z, ax.x * sg, ax.y * sg, ax.z * sg, 0, 0, cs); for (let k = 0; k <= sides; k++) { const an = k / sides * Math.PI * 2, c = Math.cos(an) * r, s = Math.sin(an) * r; this.vert(P.x + e1.x * c + e2.x * s, P.y + e1.y * c + e2.y * s, P.z + e1.z * c + e2.z * s, ax.x * sg, ax.y * sg, ax.z * sg, c, s, cs); } for (let k = 0; k < sides; k++) sg > 0 ? this.i.push(c0, c0 + 1 + k, c0 + 2 + k) : this.i.push(c0, c0 + 2 + k, c0 + 1 + k); }
    return this;
  }
  // Free quad (counter-clockwise from the visible side)
  quad(a, b, c, d, shade = [1, 1, 1], uv = null) { _x.subVectors(b, a); _y.subVectors(d, a); _n.crossVectors(_x, _y).normalize(); const w = _x.length(), h = _y.length(), t = uv || [[0, 0], [w, 0], [w, h], [0, h]], P = [a, b, c, d].map((p, k) => this.vert(p.x, p.y, p.z, _n.x, _n.y, _n.z, t[k][0], t[k][1], shade)); this.i.push(P[0], P[1], P[2], P[0], P[2], P[3]); return this; }
  geometry() { const g = new THREE.BufferGeometry(), nv = this.p.length / 3; g.setAttribute('position', new THREE.Float32BufferAttribute(this.p, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(this.n, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(this.u, 2)); g.setAttribute('color', new THREE.Float32BufferAttribute(this.c, 3)); g.setIndex(nv > 65535 ? new THREE.Uint32BufferAttribute(this.i, 1) : new THREE.Uint16BufferAttribute(this.i, 1)); g.normalizeNormals(); g.computeBoundingSphere(); return g; }
  mesh(material, { cast = true, receive = true } = {}) { const m = new THREE.Mesh(this.geometry(), material); m.castShadow = cast; m.receiveShadow = receive; return m; }
}
export const v3 = (x, y, z) => new THREE.Vector3(x, y, z);

// Text and simple graphics on canvas textures (signs, banners, gates)
export function canvasTexture(w, h, draw, { srgb = true, aniso = 4 } = {}) { const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h); const t = new THREE.CanvasTexture(c); t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.anisotropy = aniso; return t; }
