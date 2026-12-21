// Wooden features and other riding surfaces above the ground. Every style is a function (world, deck, rng) → Object3D;
// biomes add their own styles (roofs, stone bridges …) through biome.decks.
import * as THREE from 'three';
import { Geo, v3 } from './build.js';
import { DX } from '../game/track.js';
import { rng, clamp } from '../core/math.js';

const wood = (r, a = 0.72, b = 1.12) => { const k = r.range(a, b), w = r.range(-0.05, 0.05); return [k * (1 + w), k, k * (1 - w)]; };
// Samples the deck line by arc length: [{x, y, a, s}] every `step` metres
export function deckPath(d, step) { const P = []; let s = 0, next = 0; for (let i = 0; i < d.ys.length - 1; i++) { const x = d.x0 + i * DX, dy = d.ys[i + 1] - d.ys[i], L = Math.hypot(DX, dy), a = Math.atan2(dy, DX); while (next <= s + L + 1e-6) { const t = (next - s) / L; P.push({ x: x + DX * t, y: d.ys[i] + dy * t, a, s: next }); next += step; } s += L; } return P; }

// North-shore ladder bridge: split-log planks on two stringers, posts with cross braces down to the ground
export function ladder(world, d, r, { rail = false, gap = 0.022, plank = [0.10, 0.17], over = 0.12 } = {}) {
  const g = new Geo(), bark = new Geo(), hw = d.halfWidth, zq = new THREE.Quaternion(), ax = v3(0, 0, 1), P = deckPath(d, 0.05), at = (s) => P[clamp(Math.round(s / 0.05), 0, P.length - 1)], len = P[P.length - 1].s;
  for (let s = 0; s < len - 0.04;) { const w = r.range(...plank), p = at(s + w / 2), th = r.range(0.034, 0.05); zq.setFromAxisAngle(ax, p.a + r.range(-0.012, 0.012)); const L = hw * 2 + r.range(-0.04, over * 2), z = r.range(-0.05, 0.05); g.box({ x: p.x + Math.sin(p.a) * th / 2, y: p.y - Math.cos(p.a) * th / 2, z }, [w - gap * r.range(0.6, 1.4), th, L], zq, wood(r), { uo: r() * 7, vo: r() * 3 }); s += w; }
  // stringers
  for (const z of [-hw + 0.18, hw - 0.18]) for (let s = 0; s < len;) { const e = Math.min(len, s + 1.6), a = at(s), b = at(e), o = 0.13; bark.log(v3(a.x + Math.sin(a.a) * o, a.y - Math.cos(a.a) * o, z), v3(b.x + Math.sin(b.a) * o, b.y - Math.cos(b.a) * o, z), 0.075, 0.075, 7, wood(r, 0.8, 1), { uo: s, caps: s === 0 || e === len, capShade: [1.5, 1.3, 1.05] }); if (e >= len) break; s = e; }
  // posts
  for (let s = 0.35; s < len; s += r.range(2.0, 2.7)) {
    const p = at(s), feet = []; for (const sg of [-1, 1]) { const z = sg * (hw - 0.18), y0 = world.H(p.x, z) - 0.25, y1 = p.y - 0.16; if (y1 - y0 < 0.3) { feet.push(null); continue; } const lean = Math.min(0.35, (y1 - y0) * 0.05) * sg; bark.log(v3(p.x + r.range(-0.03, 0.03), world.H(p.x, z + lean) - 0.25, z + lean), v3(p.x, y1, z), 0.085, 0.072, 8, wood(r, 0.75, 1), { uo: r() * 5, caps: false }); feet.push([y0, y1, z, lean]); }
    if (feet[0] && feet[1]) { const h = feet[0][1] - Math.max(feet[0][0], feet[1][0]); bark.log(v3(p.x, p.y - 0.17, -hw - 0.02), v3(p.x, p.y - 0.17, hw + 0.02), 0.065, 0.06, 7, wood(r, 0.8, 1), { uo: r() * 5, capShade: [1.6, 1.4, 1.1] }); if (h > 1.5) for (let y = p.y - 0.35; y > p.y - h + 0.5; y -= 2.0) { const b = Math.max(p.y - h + 0.25, y - 1.7); g.beam(v3(p.x + 0.08, y, -hw + 0.12), v3(p.x + 0.08, b, hw - 0.12), 0.05, 0.10, wood(r), { uo: r() * 5 }); g.beam(v3(p.x - 0.08, y, hw - 0.12), v3(p.x - 0.08, b, -hw + 0.12), 0.05, 0.10, wood(r), { uo: r() * 5 }); } }
  }
  if (rail) for (const sg of [-1]) for (let s = 0.4; s < len; s += 1.9) { const p = at(s), q = at(Math.min(len, s + 1.9)), z = sg * (hw + 0.02); g.box({ x: p.x, y: p.y + 0.5, z }, [0.08, 1.1, 0.08], null, wood(r), { uo: r() * 5 }); g.beam(v3(p.x, p.y + 1.0, z), v3(q.x, q.y + 1.0, z), 0.05, 0.11, wood(r), { uo: r() * 5 }); g.beam(v3(p.x, p.y + 0.58, z), v3(q.x, q.y + 0.58, z), 0.04, 0.09, wood(r), { uo: r() * 5 }); }
  const o = new THREE.Group(); o.add(g.mesh(world.lib.get('planks', null, true)), bark.mesh(world.lib.get('bark', null, true))); return o;
}
// Solid wooden kicker with boarded sides
export function kicker(world, d, r) {
  const g = new Geo(), hw = d.halfWidth, P = deckPath(d, 0.05), len = P[P.length - 1].s, at = (s) => P[clamp(Math.round(s / 0.05), 0, P.length - 1)], zq = new THREE.Quaternion(), ax = v3(0, 0, 1);
  for (let s = 0; s < len - 0.05;) { const w = 0.14, p = at(s + w / 2); zq.setFromAxisAngle(ax, p.a); g.box({ x: p.x + Math.sin(p.a) * 0.02, y: p.y - Math.cos(p.a) * 0.02, z: 0 }, [w - 0.008, 0.04, hw * 2], zq, wood(r, 0.85, 1.1), { uo: r() * 7 }); s += w; }
  for (const sg of [-1, 1]) { const z = sg * (hw - 0.03); for (let s = 0.07; s < len; s += 0.15) { const p = at(s), y0 = world.H(p.x, z) - 0.15, y1 = p.y - 0.05; if (y1 - y0 > 0.12) g.box({ x: p.x, y: (y0 + y1) / 2, z }, [0.14, y1 - y0, 0.03], null, wood(r, 0.7, 1.05), { grain: 1, uo: r() * 7 }); } const q = at(len); g.box({ x: q.x - 0.05, y: q.y - 0.45, z: z * 0.98 }, [0.1, 0.9, 0.1], null, wood(r), {}); }
  return g.mesh(world.lib.get('planks', null, true));
}
export const DECKS = { ladder, bridge: (w, d, r) => ladder(w, d, r, { rail: true, plank: [0.16, 0.2], gap: 0.015 }), kicker };
export function buildDeck(world, d, i) { const f = world.biome.decks?.[d.style] || DECKS[d.style] || ladder; return f(world, d, rng(i * 977 + 13)); }
