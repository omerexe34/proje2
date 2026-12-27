// Ground beside a sloping road that is not the road itself: a yard cut into level terraces with walls (on a slanting sheet no stack of containers can stand straight), a pier in the water; and the shade of what stands
// there. It has plain daylight (the strip only covers the street): sun, shade and dirt are the colour of the points. All of it is two meshes for the whole trail (one tile for ground and walls, one for edges), made the way the
// street makes its own; done() at the end. Heights: `f` is a number or a function of x.
import { U } from './globals.js';
import { TILE } from './street.js';
const SCALE = { yard: 16, ...TILE } /* metres in one picture */, at = (f, x) => (typeof f === 'number' ? f : f(x)), mul = (c, k) => [c[0] * k, c[1] * k, c[2] * k], LINE = 0.005 /* painted lines over the lane, and over a patch */, LIFT = 0.009 /* the soft dark foot of things */, CAST = 0.020 /* hard shadows lie above it: where both met at the same height, light and dark flickered */;
// A polygon [[x, z, shade], …] cut off at the line axis = v; side 1 keeps what is larger
const cut = (P, axis, v, side) => { const O = []; for (let i = 0; i < P.length; i++) { const a = P[i], b = P[(i + 1) % P.length], da = (a[axis] - v) * side, db = (b[axis] - v) * side; if (da >= 0) O.push(a); if (da * db < 0) { const t = da / (da - db); O.push(a.map((q, k) => q + (b[k] - q) * t)); } } return O; };
export class Ground {
  // band: height in the picture (metres) from which walls take theirs; dry: the sun makes hard shadows (otherwise only the soft dark foot of things in the rain)
  constructor(street, { tile = 'concrete', edge = 'kerb', band = 0, dry = true, tint = [1, 1, 1] } = {}) {
    this.street = street; const S = this.S = Object.create(street); S.parts = new Map(); S.chunks = [{ parts: S.parts }]; this.t = SCALE[tile] || 4; this.e = SCALE[edge] || 4; this.band = band; this.dry = dry; this.tint = tint; const part = (n) => { const p = S._part(S.chunks[0], n, false, '#ffffff', true); p.tints.add('points'); p.list = []; return p; }; this.g = part(tile); this.k = part(edge);
    const s = street.world.sun, c = U.uShadowC.value; this.dir = [-s.x / s.y, -s.z / s.y]; this.shade = dry ? [c.x, c.y, c.z] : [0.45, 0.47, 0.5]; const m = this.shade, wall = (sun, sky) => m.map((q) => Math.min(1, (1 - q) * sun + q * sky + 0.05));      // (light on a wall: its share of the sun, a good half of the sky, some from the ground)
    this.face = dry ? { z: wall(s.z / s.y, 0.72), '-z': wall(0, 0.80), x: wall(s.x / s.y, 0.72), '-x': wall(0, 0.80) } : { z: [0.66, 0.66, 0.67], '-z': [0.60, 0.60, 0.62], x: [0.62, 0.62, 0.63], '-x': [0.62, 0.62, 0.63] };
  }
  _put(p, V, uv, C) { p.list.push([V, uv, C]); }
  // A sloping lane with painted lines [z0, z1] along it. Dark patches lie on top of the ground and hid them: each patch lays its piece of the line on itself again, in its own shade. The patches follow the very
  // pieces of the lane (knots), or they dip into it where it bends
  lane(x0, x1, z0, z1, f, lines, paint, { step = 2.4, ...o } = {}) {
    this.floor(x0, x1, z0, z1, f, { step, ...o }); for (const [c, d] of lines) this.floor(x0, x1, c, d, f, { edge: true, step, tint: paint, lift: LINE });
    const n = Math.max(1, Math.ceil((x1 - x0) / step)); this.road ||= { z0, z1, lines, paint, knots: [] }; for (let i = 0; i <= n; i++) { const x = x0 + (x1 - x0) * i / n; this.road.knots.push([x, f(x)]); }
  }
  // Two meshes out of everything, in pieces of four points, ordered along the road: the game draws only the stretch in view (city.js, _yards(): the first point of a piece is its near end, the second its far one)
  done() {
    for (const p of [this.g, this.k]) {
      const Q = []; for (const [V, uv, C] of p.list) for (let i = 1; i < V.length - 1; i += 2) { const a = [0, i, i + 1, Math.min(i + 2, V.length - 1)]; let r = 0, d = -1e9; for (let k = 0; k < 4; k++) { const e = V[a[(k + 1) % 4]][0] - V[a[k]][0]; if (e > d + 1e-6) { d = e; r = k; } } Q.push([Math.max(...a.map((k) => V[k][0])), [0, 1, 2, 3].map((k) => { const e = a[(k + r) % 4]; return [V[e], uv[e], C[e]]; })]); }
      Q.sort((a, b) => a[0] - b[0]); for (const [, q] of Q) { const n = p.P.length / 3; for (const [v, t, c] of q) { p.P.push(...v); p.T.push(...t); p.S.push(0, 0); p.W.push(0, 0, 0, 0); for (const k of c) p.C.push(Math.round(255 * Math.min(1, Math.max(0, k)))); p.C.push(255); } p.I.push(n, n + 1, n + 2, n, n + 2, n + 3); }
    }
    this.S._meshes(); for (const [k, p] of this.S.parts) this.street.parts.set('yard ' + k, p);
  }
  // Level or sloping ground between x0 and x1, in pieces of `step` metres where it follows a curve
  floor(x0, x1, z0, z1, f, { tint = this.tint, step = 3, edge = false, lift = 0 } = {}) {
    const n = typeof f === 'number' ? Math.max(1, Math.ceil((x1 - x0) / 9)) : Math.max(1, Math.ceil((x1 - x0) / step)), t = edge ? this.e : this.t, p = edge ? this.k : this.g;
    for (let i = 0; i < n; i++) { const a = x0 + (x1 - x0) * i / n, b = x0 + (x1 - x0) * (i + 1) / n, ya = at(f, a) + lift, yb = at(f, b) + lift; this._put(p, [[a, ya, z1], [b, yb, z1], [b, yb, z0], [a, ya, z0]], [[a / t, -z1 / t], [b / t, -z1 / t], [b / t, -z0 / t], [a / t, -z0 / t]], [tint, tint, tint, tint]); }
  }
  // Wall along the road at z, seen from the side `to` ('z': from larger z, '-z'); from lo(x) to hi(x). foot: height of the dark, dirty strip at its bottom
  along(x0, x1, z, lo, hi, to = 'z', { tint = this.tint, step = 3, foot = 0.5, edge = false } = {}) {
    const F = this.face[to].map((q, i) => q * tint[i]), D = mul(F, 0.55), n = Math.max(1, Math.ceil((x1 - x0) / step)), t = edge ? this.e : this.t, p = edge ? this.k : this.g, o = edge ? 0 : this.band;
    for (let i = 0; i < n; i++) {
      const a = x0 + (x1 - x0) * i / n, b = x0 + (x1 - x0) * (i + 1) / n, la = at(lo, a), lb = at(lo, b), ha = Math.max(la, at(hi, a)), hb = Math.max(lb, at(hi, b)); if (ha - la < 0.02 && hb - lb < 0.02) continue;
      const row = (ya, yb, Ya, Yb, c0, c1) => { const V = [[a, ya, z], [b, yb, z], [b, Yb, z], [a, Ya, z]], u = V.map(([x, y]) => [x / t, (o + y - Math.min(la, lb)) / t]), C = [c0, c0, c1, c1]; if (to === '-z') { V.reverse(); u.reverse(); C.reverse(); } this._put(p, V, u, C); };
      if (foot && Math.max(ha - la, hb - lb) > foot * 1.3) { const ma = Math.min(ha, la + foot), mb = Math.min(hb, lb + foot); row(la, lb, ma, mb, D, F); row(ma, mb, ha, hb, F, F); } else row(la, lb, ha, hb, foot ? D : F, F);
    }
  }
  // Wall across the road's direction at x, seen from smaller x ('-x') or larger x
  across(x, z0, z1, lo, hi, to = '-x', { tint = this.tint } = {}) {
    if (hi - lo < 0.02) return; const F = this.face[to].map((q, i) => q * tint[i]), D = mul(F, 0.6), t = this.t, V = [[x, lo, z0], [x, lo, z1], [x, hi, z1], [x, hi, z0]], u = V.map(([, y, z]) => [z / t, (this.band + y - lo) / t]), C = [D, D, F, F]; if (to === 'x') { V.reverse(); u.reverse(); C.reverse(); } this._put(this.g, V, u, C);
  }
  // One flat side of a simple body: points in order round it, turned away from the point `from`, lit after its direction
  side(V, from, tint, { edge = true } = {}) {
    const [a, b, c, d] = V, u = (d ? c : b).map((q, i) => q - a[i]), w = (d ? d.map((q, i) => q - b[i]) : c.map((q, i) => q - a[i]));      // (over the diagonals: two corners may lie in one point)
    let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]; const l = Math.hypot(...n); if (l < 1e-6) return; n = n.map((q) => q / l); if (n.reduce((m, q, i) => m + q * (a[i] - from[i]), 0) < 0) { V = [...V].reverse(); n = n.map((q) => -q); }
    const s = this.S.world.sun, k = Math.max(0, n[0] * s.x + n[1] * s.y + n[2] * s.z) / s.y, up = Math.max(0, n[1]), C = this.shade.map((q, i) => Math.min(1, this.dry ? (1 - q) * k + q * (0.76 + 0.24 * up) + 0.05 : 0.62 + 0.38 * up) * tint[i]).map((q) => Math.min(1, q)), t = edge ? this.e : this.t, f = Math.abs(n[1]) > 0.7 ? 1 : Math.abs(n[0]) > Math.abs(n[2]) ? 0 : 2; this._put(edge ? this.k : this.g, V, V.map((q) => (f === 1 ? [q[0] / t, -q[2] / t] : [q[2 - f] / t, q[1] / t])), V.map(() => C));
  }
  // A dark patch: polygon [[x, z, shade 0 … 1 (1: full daylight)], …] seen from above counter-clockwise or not, laid on the ground f, cut where that bends
  patch(P, f, { tint = this.tint, step = 2.4, lift = LIFT } = {}) {
    if (P.length < 3) return; let s = 0; for (let i = 0; i < P.length; i++) { const a = P[i], b = P[(i + 1) % P.length]; s += a[0] * b[1] - b[0] * a[1]; } if (s > 0) P = [...P].reverse(); const X = P.map((q) => q[0]), a = Math.min(...X), b = Math.max(...X), R = this.road, own = R && typeof f !== 'number' && P.every((q) => q[1] > R.z0 - 0.01 && q[1] < R.z1 + 0.01), cuts = [a]; if (own) for (const [x] of R.knots) if (x > cuts[cuts.length - 1] + 0.02 && x < b - 0.02) cuts.push(x); if (own) cuts.push(b); const n = own ? cuts.length - 1 : typeof f === 'number' ? 1 : Math.max(1, Math.ceil((b - a) / step)), from = (i) => (own ? cuts[i] : a + (b - a) * i / n), t = this.t, c = (k) => this.shade.map((q, i) => (q + (1 - q) * Math.max(0, k)) * tint[i] * (k < 0 ? 1 + k : 1));
    for (let i = 0; i < n; i++) {
      const Q = n === 1 ? P : cut(cut(P, 0, from(i), 1), 0, from(i + 1), -1); if (Q.length < 3) continue; let y = (x) => at(f, x) + lift; if (own) { const m = (from(i) + from(i + 1)) / 2, k = R.knots.findIndex(([x], j) => x <= m && R.knots[j + 1]?.[0] > m); if (k >= 0) { const [[p, u], [q, v]] = [R.knots[k], R.knots[k + 1]]; y = (x) => u + (v - u) * (x - p) / (q - p) + lift; } }
      this._put(this.g, Q.map(([x, z]) => [x, y(x), z]), Q.map(([x, z]) => [x / t, -z / t]), Q.map((q) => c(q[2])));
      if (own) for (const [z0, z1] of R.lines) { const L = cut(cut(Q, 1, z0, 1), 1, z1, -1); if (L.length > 2) this._put(this.k, L.map(([x, z]) => [x, y(x) + LINE, z]), L.map(([x, z]) => [x / this.e, -z / this.e]), L.map((q) => c(q[2]).map((v, i) => v / tint[i] * R.paint[i]))); }
    }
  }
  // Every shadow a hair higher than the one before: two that overlap never lie in the same plane
  _lift(from) { this.turn = ((this.turn || 0) + 1) % 6; return from + this.turn * 0.0007; }
  // The dark foot of a box that stands on the ground f: from `k` at its sides to daylight, `w` metres wide; sides: which of them are seen
  foot(x0, x1, z0, z1, f, { w = 0.6, k = -0.2, sides = ['-x', 'z', '-z', 'x'], tint } = {}) {
    const lift = this._lift(LIFT), q = (P) => this.patch(P, f, { tint, lift }), on = (s) => sides.includes(s); if (on('z')) q([[x0, z1, k], [x1, z1, k], [x1, z1 + w, 1], [x0, z1 + w, 1]]); if (on('-z')) q([[x0, z0, k], [x1, z0, k], [x1, z0 - w, 1], [x0, z0 - w, 1]]); if (on('-x')) q([[x0, z0, k], [x0, z1, k], [x0 - w, z1, 1], [x0 - w, z0, 1]]); if (on('x')) q([[x1, z0, k], [x1, z1, k], [x1 + w, z1, 1], [x1 + w, z0, 1]]);
    for (const [x, z, a, b, u, v] of [[x0, z1, -1, 1, '-x', 'z'], [x1, z1, 1, 1, 'x', 'z'], [x0, z0, -1, -1, '-x', '-z'], [x1, z0, 1, -1, 'x', '-z']]) if (on(u) && on(v)) q([[x, z, k], [x + a * w, z, 1], [x + a * w * 0.7, z + b * w * 0.7, 1], [x, z + b * w, 1]]);
  }
  // Round things: a soft dark spot
  spot(x, z, r, f, { k = -0.35, tint } = {}) { const n = 8, lift = this._lift(LIFT), R = [...Array(n)].map((_, i) => [x + r * Math.cos(i * 2 * Math.PI / n), z + r * Math.sin(i * 2 * Math.PI / n), 1]); for (let i = 0; i < n; i++) this.patch([[x, z, k], R[i], R[(i + 1) % n]], f, { tint, step: 9, lift }); }
  // The shadow that the sun makes of a box up to the height `top` (number or function of x), on the ground f, only inside x a … b and z c … d
  cast(x0, x1, z0, z1, top, f, { a = -1e9, b = 1e9, c = -1e9, d = 1e9, tint, k = -0.25 } = {}) {
    if (!this.dry) return; const [u, v] = this.dir, H = (x) => { x = Math.min(b, Math.max(a, x)); return Math.max(0, at(top, x) - at(f, x)); }, P = []; if (H((x0 + x1) / 2) < 0.05) return;
    const e = (x, z) => { let h = H(x); h = H(x + u * h); return [x + u * h, z + v * h, 0]; }, X = u < 0 ? x0 : x1, Z = v < 0 ? z0 : z1; P.push([[X, z0, k], [X, z1, k], e(X, z1), e(X, z0)], [[x0, Z, k], [x1, Z, k], e(x1, Z), e(x0, Z)]);
    for (const q of P) this.patch(cut(cut(cut(cut(q, 0, a, 1), 0, b, -1), 1, c, 1), 1, d, -1), f, { tint, lift: this._lift(CAST) });
  }
}
