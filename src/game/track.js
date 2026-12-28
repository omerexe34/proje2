// A trail: ground profile (uniformly sampled height field), decks (wooden ramps, bridges, roofs above the ground),
// surfaces, pickups, checkpoints and the feature list that the renderer decorates. TrackBuilder draws trails with a turtle.
import { clamp, lerp, smooth01, DEG, noise1, fbm1 } from '../core/math.js';
import { kitFacts } from './kitdata.js';

// mu: tyre grip, roll: rolling resistance, dust: particle style
export const SURF = [
  { id: 'dirt', mu: 1.05, roll: 0.016, dust: 'dirt' }, { id: 'grass', mu: 0.85, roll: 0.034, dust: 'grass' }, { id: 'rock', mu: 1.05, roll: 0.017, dust: 'stone' },
  { id: 'wood', mu: 0.92, roll: 0.011, dust: 'wood' }, { id: 'sand', mu: 0.74, roll: 0.036, dust: 'sand' }, { id: 'snow', mu: 0.56, roll: 0.026, dust: 'snow' },
  { id: 'ice', mu: 0.22, roll: 0.006, dust: 'ice' }, { id: 'cobble', mu: 0.92, roll: 0.017, dust: 'street' }, { id: 'metal', mu: 0.70, roll: 0.009, dust: 'spark' }, { id: 'tile', mu: 0.82, roll: 0.018, dust: 'tile' },
  { id: 'asphalt', mu: 1.05, roll: 0.012, dust: 'street' }, { id: 'concrete', mu: 1.0, roll: 0.012, dust: 'street' }, { id: 'stone', mu: 0.98, roll: 0.014, dust: 'lime' }, { id: 'water', mu: 0.5, roll: 0.2, dust: 'none' },
];
export const SURF_ID = Object.fromEntries(SURF.map((s, i) => [s.id, i]));

export const LANE = [-3.3, 1.15], NARROW = 0.3, EDGE = 2.1; const SIDES = [0, -2.2, 0.8, -1.4, -2.8, 0.4];
export const TUBE = 46, HIDE = 20;              // see Track.loop
const WALK = [-3.35, 1.45];                     // from the kerb to the edge: as far to the sides as somebody on foot goes
export const DX = 0.2;                         // sample spacing of ground and decks

export class Track {
  constructor(d) { Object.assign(this, d); this.n = this.hs.length; this.x0 = this.x0 || 0; this.length = this.finishX - this.startX; this._buildDeckIndex(); this._prepare(); this._hits = Array.from({ length: 12 }, () => ({})); }
  _buildDeckIndex() {
    const cell = this.cell = 4, m = this.deckGrid = new Map();
    this.rz = null; this.sides = this.decks.filter((d) => d.side);      // rz: where the rider is sideways; null = the riding line in the middle
    this.decks.forEach((d, i) => { d.x1 = d.x0 + (d.ys.length - 1) * DX; for (let c = Math.floor((d.x0 - 1) / cell); c <= Math.floor((d.x1 + 1) / cell); c++) { if (!m.has(c)) m.set(c, []); m.get(c).push(d); } void i; });
  }
  // Speed that clears each gap, and the places where a rider can be put back on the trail
  _prepare() {
    for (const f of this.features) if (f.lipX !== undefined && f.gap && f.angle && f.vmin === undefined && f.kind !== 'drop') { const a = f.angle * DEG, x = f.gap + 1.1, d = x * Math.tan(a) + (f.drop || 0); f.vmin = d > 0.2 ? Math.sqrt(10.4 * x * x / (2 * Math.cos(a) ** 2 * d)) * 1.05 : 16; }
    const lips = this.marks.filter((m) => m.type === 'lip').map((m) => m.x), roofs = (this.objects || []).filter((o) => o.solid); this.safe = [];     // never on a roof: from standstill the next one is too far
    for (let x = this.startX + 2; x < this.finishX - 6; x += 3) {
      if (roofs.some((o) => x > o.x - 7 && x < o.solid + 7) || lips.some((l) => l > x - 1 && l < x + 11) || this.features.some((f) => f.lipX !== undefined && x > f.lipX - 11 && x < f.lipX + (f.gap || 3) + 5)) continue; let ok = true, p = this.top(x - 2);
      for (let q = -1.6; q <= 7 && ok; q += 0.4) { const h = this.top(x + q), sl = (h - p) / 0.4; if (sl > 0.45 || sl < -0.75) ok = false; p = h; } if (ok) this.safe.push(x);
    }
  }
  // Rides without an end: the last TUBE metres (flat ground behind the finish) and the flat ground before the start are inside two tunnels that look the same. At `at` the rider is moved to
  // `to`, both HIDE metres before the way out; round = length of one round in metres
  get loop() { if (this._lo) return this._lo; const E = this.x0 + (this.n - 1) * DX; return (this._lo = { in: E - TUBE, end: E, at: E - HIDE, to: -HIDE, round: E, tube: TUBE }); }
  safeAfter(x) { for (const s of this.safe) if (s >= x) return s; return Math.min(x + 6, this.finishX - 3); }
  safeBefore(x) { let r = this.startX; for (const s of this.safe) { if (s > x) break; r = s; } return r; }
  decksAt(x) { return this.deckGrid.get(Math.floor(x / this.cell)) || EMPTY; }
  height(x) { const f = clamp((x - this.x0) / DX, 0, this.n - 1.001), i = f | 0; return lerp(this.hs[i], this.hs[i + 1], f - i); }
  // The street itself, without things that stand on it
  street(x) { const g = this.gs || this.hs, f = clamp((x - this.x0) / DX, 0, this.n - 1.001), i = f | 0; return lerp(g[i], g[i + 1], f - i); }
  // The way of somebody who drives or runs behind the rider (hunt.js, modes.js): the street, but where a roof, a bridge or a rock fills all of it along the top, and from roof to roof and across the water in a flat leap (`_drive` below)
  drive(x) { const g = this.ds || this.gs || this.hs, f = clamp((x - this.x0) / DX, 0, this.n - 1.001), i = f | 0; return lerp(g[i], g[i + 1], f - i); }
  // Up there he keeps to the middle, where the rider goes: at the sides are parapets, pots and slopes. z: where he would like to be, v: his speed (in time before it begins)
  mid(x, z, v) { for (const q of [0.6, v * 0.25, v * 0.5]) if (this.drive(x + q) - this.street(x + q) > 0.8) return clamp(z, -0.5, 0.5); return z; }
  leaps(x) { for (const h of this.holes || EMPTY) if (h.leap && x > h.x0 && x < h.x1) return true; return false; }
  deckHeight(d, x) { const f = (x - d.x0) / DX; if (f < 0 || f > d.ys.length - 1) return -Infinity; const i = Math.min(f | 0, d.ys.length - 2); return lerp(d.ys[i], d.ys[i + 1], f - i); }
  // Decks have a width: a ramp can be passed, a wall or a roof beside the street is only met by who is there. Beyond the edge of the street there is no ground
  _in(d) { const z = this.rz; return z === null || (d.side && this.plain) ? !d.side : z >= (d.zl ?? d.z0) && z <= d.z1; }
  _void() { return this.rz !== null && this.rz > EDGE ? 9 : 0; }
  // For those who run or drive along the street without riding on what stands there: where to be sideways at x, who would like to be at z and is at `now`. In time for his speed v he goes to
  // the side of a ramp, a truck or a container that has room (wide: half his own width) and keeps clear of a wall beside the street. more: further things in the way, { x0, x1, z0, z1 }
  round(x, z, now, v, wide, more = EMPTY) {
    const L = WALK[0], R = WALK[1]; let near = 1e9; for (let k = 0; k < 2; k++) for (const b of k ? more : this.bars || EMPTY) {
      if (x > b.x1 + 0.7 || b.x0 - x > near) continue; const a = b.z0 - wide, c = b.z1 + wide; if (z <= a || z >= c) continue; const to = a < L ? c : c > R ? a : now - a < c - now ? a : c; if (to < L || to > R) continue;
      if (x > b.x0 - 1.2 - v * (0.35 + Math.abs(now - to) / 2.2)) { z = to; near = b.x0 - x; }
    }
    for (const d of this.sides) if (d.z1 < 0 && z < d.z1 + 0.12 + wide && x < d.x1 + 0.4 && x > d.x0 - 1.2 - v * (0.35 + Math.abs(now - d.z1) / 2.2) && near > d.x0 - x) z = d.z1 + 0.12 + wide;
    return z;
  }
  // Gears that count for the star: those beside the street are extra
  // (own: the gears of the trail while a way of playing has put others in their place, see modes.js)
  get total() { return this._n ||= (this.own || this.gears).reduce((n, g) => n + (g.side ? 0 : 1), 0); }
  // The deck beside the riding line that is under (x, y, z), if there is one
  sideAt(x, y, z) { if (this.plain) return null; for (const d of this.sides) if (x >= d.x0 - 0.2 && x <= d.x1 + 0.2 && z >= (d.zl ?? d.z0) - 0.1 && z <= d.z1 + 0.1 && Math.abs(this.deckHeight(d, clamp(x, d.x0, d.x1)) - y) < 0.45) return d; return null; }
  // How far the rider may steer to the sides at x: [left, right] in z. Ramps, roofs and jumps pull the lane together, so nobody misses them.
  // free: the player steers alone; then only roofs, bridges and jumps over something solid do that, every other ramp can be passed.
  lane(x, out = this._ln || (this._ln = [0, 0]), free = false) {
    const W = this.width || LANE; let k = 0; for (const g of this._funnels()) { if (free && g.free) continue; if (x < g.x0 - 13 || x > g.x1 + 7) continue; k = Math.max(k, x < g.x0 ? smooth01((x - g.x0 + 13) / 11) : x > g.x1 ? 1 - smooth01((x - g.x1) / 7) : 1); }
    out[0] = lerp(W[0], -NARROW, k); out[1] = lerp(W[1], NARROW, k); return out;
  }
  _funnels() {
    if (this._fu) return this._fu; const O = this.objects || [], solid = (f) => O.some((o) => !o.side && o.x > f.lipX + 0.2 && o.x < f.x1 + 1) || this.height(f.x1 ?? f.lipX) > this.height(f.lipX + 0.6) + 0.3 || this.marks.some((m) => m.type === 'sea' && m.x > f.lipX && m.x < f.x1);
    return (this._fu = [...this.features.filter((f) => f.lipX !== undefined && f.kind !== 'drop').map((f) => ({ x0: Math.min(f.x0 ?? f.lipX, f.lipX - 2.5), x1: f.lipX + 1.5, free: !solid(f) })), ...O.filter((o) => o.ride).map((o) => ({ x0: o.ride[0] - (o.solid ? 6 : 2), x1: o.ride[1], free: this.features.some((f) => Math.abs(f.lipX - o.ride[1]) < 0.3 && f.kind === 'gap' && !solid(f)) }))]);
  }
  topBelow(x, y = Infinity) { let h = this.height(x) - this._void(); for (const d of this.decksAt(x)) { if (!this._in(d)) continue; const v = this.deckHeight(d, x); if (v > h && v <= y) h = v; } return h; }
  top(x) { return this.topBelow(x, Infinity); }
  // Mean slope at x, also across an edge: a jump from there goes forward
  lipAngle(x) { return Math.atan2(this.surfaceNear(x + 0.45) - this.surfaceNear(x - 0.45), 0.9); }
  // Slope at x. Next to an edge (a step, the end of a roof) only the flatter side counts, otherwise a bike there would be turned nose down.
  slopeAngle(x, onTop = false) {
    const e = 0.45, H = (q) => (onTop ? this.top(q) : this.surfaceNear(q)), m = H(x), f = H(x + e) - m, r = m - H(x - e); if (Math.abs(f - r) > 0.7) return Math.atan2(Math.abs(f) < Math.abs(r) ? f : r, e); return Math.atan2(f + r, 2 * e);
  }
  surfaceNear(x) { return this.topBelow(x, (this.refY ?? Infinity) + 0.5); }
  surfaceAt(x) { return this.sf[clamp(Math.round((x - this.x0) / DX), 0, this.n - 1)]; }
  killY(x) { return this.height(x) - 6; }

  _seg(n, cx, cy, r, x1, y1, x2, y2, surf, deck) {
    const dx = x2 - x1, dy = y2 - y1, t = clamp(((cx - x1) * dx + (cy - y1) * dy) / (dx * dx + dy * dy), 0, 1), px = x1 + dx * t, py = y1 + dy * t, ex = cx - px, ey = cy - py, d2 = ex * ex + ey * ey;
    if (d2 > r * r || n >= 12) return n; const d = Math.sqrt(d2), h = this._hits[n], L = Math.hypot(dx, dy), fx = -dy / L, fy = dx / L;                         // face normal (up side)
    if (ex * fx + ey * fy < 0) { h.nx = fx; h.ny = fy; h.pen = r + d; h.under = true; } else { if (d < 1e-6) { h.nx = fx; h.ny = fy; } else { h.nx = ex / d; h.ny = ey / d; } h.pen = r - d; h.under = false; }
    h.surf = surf; h.deck = deck; h.fx = fx; return n + 1;
  }
  // Contacts of a circle with ground and decks. Writes up to two {nx, ny, pen, surf, deck} into out and returns their number.
  collideCircle(cx, cy, r, vy, out) {
    this.refY = cy; const H = this._hits; let n = 0;
    let i0 = clamp(Math.floor((cx - r - this.x0) / DX), 0, this.n - 2), i1 = clamp(Math.floor((cx + r - this.x0) / DX), 0, this.n - 2);
    const off = this._void(), gh = this.height(cx) - off;
    if (cy < gh) {                                                                     // centre below ground: push straight out along the slope normal
      const s = (this.height(cx + 0.2) - this.height(cx - 0.2)) / 0.4, l = Math.hypot(1, s); const h = H[n++]; h.nx = h.fx = -s / l; h.ny = 1 / l; h.pen = r + (gh - cy) / l; h.surf = this.surfaceAt(cx); h.deck = false;
    } else for (let i = i0; i <= i1; i++) { const x = this.x0 + i * DX; n = this._seg(n, cx, cy, r, x, this.hs[i] - off, x + DX, this.hs[i + 1] - off, this.sf[i], false); }
    for (const d of this.decksAt(cx)) {
      if (cx < d.x0 - r || cx > d.x1 + r || !this._in(d)) continue;
      const y = this.deckHeight(d, clamp(cx, d.x0, d.x1)); if (cy < y - 0.12 || (cy < y + 0.05 && vy > 1)) continue;       // one-sided: ignore from below
      i0 = clamp(Math.floor((cx - r - d.x0) / DX), 0, d.ys.length - 2); i1 = clamp(Math.floor((cx + r - d.x0) / DX), 0, d.ys.length - 2);
      for (let i = i0; i <= i1; i++) { const x = d.x0 + i * DX; n = this._seg(n, cx, cy, r, x, d.ys[i], x + DX, d.ys[i + 1], d.surf, true); }
    }
    if (!n) return 0;
    // deepest contact first, then the one that differs most in direction
    let a = 0; for (let i = 1; i < n; i++) if (H[i].pen > H[a].pen) a = i;
    let b = -1, bd = 0.965; for (let i = 0; i < n; i++) { if (i === a) continue; const d = H[i].nx * H[a].nx + H[i].ny * H[a].ny; if (d < bd && H[i].pen > 0.003) { bd = d; b = i; } }
    copyHit(out[0], H[a]); if (b < 0) return 1; copyHit(out[1], H[b]); return 2;
  }
}
const EMPTY = [], TAU2 = Math.PI * 2;
const copyHit = (o, h) => { o.nx = h.nx; o.ny = h.ny; o.pen = h.pen; o.surf = h.surf; o.deck = h.deck; o.fx = h.fx; };

// ---------------------------------------------------------------------------------------------------------------- builder
// The turtle walks to the right. Angles in degrees, positive = uphill; lengths in metres measured along the ground.
export class TrackBuilder {
  constructor({ seed = 1, surface = 'dirt', rough = 1, kits = [] } = {}) {
    this.P = [[-30, 0]]; this.S = []; this.surf = surface; this.a = 0; this.seed = seed; this.rough = rough; this.roughAmp = 0.012;
    this.features = []; this.decks = []; this.gears = []; this.checkpoints = []; this.marks = []; this.zones = []; this.smash = []; this.boosts = []; this.hints = []; this.chases = []; this.hunts = []; this.people = []; this._deck = null; this.F = []; this.objects = []; this.vis = []; this.solids = []; this.kit = kitFacts(kits);
    this.go(30, 0);
  }
  get x() { return this.P[this.P.length - 1][0]; }
  get y() { return this.P[this.P.length - 1][1]; }
  _push(x, y, amp = this.roughAmp) { this.P.push([x, y]); this.S.push(this.surf); this.F.push(amp); }

  surface(name) { this.surf = name; return this; }
  roughness(amp) { this.roughAmp = amp; return this; }
  // Bend smoothly from the current angle to `angle` over `len`
  turn(angle, len = 4) { const a0 = this.a, n = Math.max(2, Math.ceil(len / 0.1)), d = len / n; let { x, y } = this; for (let i = 0; i < n; i++) { const a = lerp(a0, angle, smooth01((i + 0.5) / n)) * DEG; x += Math.cos(a) * d; y += Math.sin(a) * d; this._push(x, y); } this.a = angle; return this; }
  // Straight run; optionally change to `angle` first over a short blend
  go(len, angle = this.a, blend) { if (angle !== this.a) { const b = Math.min(len * 0.8, blend ?? Math.max(1.5, Math.abs(angle - this.a) * 0.14)); this.turn(angle, b); len -= b; } const a = this.a * DEG, n = Math.max(1, Math.ceil(len / 0.1)), d = len / n; let { x, y } = this; for (let i = 0; i < n; i++) { x += Math.cos(a) * d; y += Math.sin(a) * d; this._push(x, y); } return this; }
  // Gently undulating natural trail
  natural(len, angle, { amp = 0.35, wave = 11, bumps = 0 } = {}) {
    if (angle !== this.a) this.turn(angle, Math.min(6, len * 0.25));
    const a = Math.tan(angle * DEG), n = Math.ceil(len / 0.1), x0 = this.x, y0 = this.y, s = this.seed * 13 + this.P.length;
    for (let i = 1; i <= n; i++) { const d = i * 0.1, w = smooth01(d / 4) * smooth01((len - d) / 4); this._push(x0 + d, y0 + a * d + w * (amp * noise1(d / wave, s) + amp * 0.35 * noise1(d / wave * 2.7, s + 5) + bumps * noise1(d / 0.9, s + 9))); }
    this.a = angle; return this;
  }
  rollers(n, { h = 0.7, len = 7, angle = this.a } = {}) { this.feature('rollers', n * len); if (angle !== this.a) this.turn(angle, 3); const a = Math.tan(angle * DEG), x0 = this.x, y0 = this.y, L = n * len, m = Math.ceil(L / 0.1); for (let i = 1; i <= m; i++) { const d = i * 0.1; this._push(x0 + d, y0 + a * d + h * 0.5 * (1 - Math.cos(d / len * Math.PI * 2)) * 1); } return this.end(); }
  rocks(len, angle = this.a, amp = 0.13) { this.feature('rocks', len); const s = this.surf; this.surf = 'rock'; const a = Math.tan(angle * DEG); if (angle !== this.a) this.turn(angle, 2); const x0 = this.x, y0 = this.y, n = Math.ceil(len / 0.1), sd = this.seed * 7 + this.P.length; for (let i = 1; i <= n; i++) { const d = i * 0.1, w = smooth01(d / 1.5) * smooth01((len - d) / 1.5), b = noise1(d / 0.75, sd), c = noise1(d / 2.1, sd + 3); this._push(x0 + d, y0 + a * d + w * amp * (Math.max(0, b) * 1.7 + c * 0.9), 0.02); } this.surf = s; return this.end(); }
  steps(n, { h = 0.17, w = 0.55 } = {}) { this.feature('steps', n * w, { h, w, n }); const s = this.surf; for (let i = 0; i < n; i++) { let { x, y } = this; const m = Math.max(2, Math.round(w / 0.1)); for (let k = 1; k <= m; k++) this._push(x + w * k / m, y - (k === m ? h : 0), 0); } this.a = -Math.atan2(h, w) / DEG; this.surf = s; return this.end(); }
  // --- streets -------------------------------------------------------------------------------------------------------------
  // A flight of steps. The wheels follow a line over the noses with a light rattle; the picture shows real steps (see `line`).
  stairs(n, { h = 0.16, w = 0.38, rattle = 0.012, title, points } = {}) {
    this.feature('stairs', n * w, { h, w, n, title, points }); const i0 = this.P.length - 1, x0 = this.x, y0 = this.y, pts = [], m = Math.max(3, Math.round(w / 0.1));
    for (let k = 0; k < n; k++) { pts.push([x0 + k * w, y0 - (k + 1) * h, 0], [x0 + (k + 1) * w, y0 - (k + 1) * h, 1]); for (let j = 1; j <= m; j++) { const t = (k + j / m); this._push(x0 + t * w, y0 - t * h - rattle * (1 - Math.cos(t * TAU2)) * 0.5, 0); } }
    this.vis.push({ i0, i1: this.P.length - 1, pts }); this.a = -Math.atan2(h, w) / DEG; return this.end();
  }
  // A street that ends at a retaining wall and goes on h metres lower (h < 0: a ledge to climb, keep it small)
  ledge(h, w = 0.06) { const { x, y } = this, i0 = this.P.length - 1; this._push(x + w, y - h, 0); this.vis.push({ i0, i1: this.P.length - 1, pts: [[x + 0.002, y - h, 0], [x + w, y - h, 0]] }); return this; }
  // Riding line of a model from its kit; `top` gives one by hand (models that are still being made)
  _top(model, top) { const k = this.kit(model); if (k?.top && !top?.force) return { T: k.top, S: k.surf || 'wood' }; const T = top?.force || top; if (!T) throw new Error('no riding line for ' + model); return { T, S: 'wood' }; }
  // Puts a rideable model on the street. The bike rides on it, or below it when it arrives from below. `slope` tilts it with the street.
  // solid: a block that cannot be ridden through (container, garage): its front is a wall.
  ride(model, { dx = 0, dy = 0, y = null, z = 0, half = 1.2, slope = 0, top = null, surf = null, tint = null, solid = false } = {}) {
    const { T, S } = this._top(model, top), X = this.x + dx, Y = y ?? this.groundAt(X) + dy, id = SURF_ID[surf || S] ?? SURF_ID.wood, n = T.length, x1 = X + T[n - 1][0]; this.objects.push({ model, x: X, y: Y, z, slope, tint, solid: solid ? x1 : 0, ride: [X + T[0][0], x1] }); this.last = { x0: X + T[0][0], x1, y0: Y + T[0][1] + slope * T[0][0], y1: Y + T[n - 1][1] + slope * T[n - 1][0], angle: Math.atan2(T[n - 1][1] - T[n - 2][1] + slope * (T[n - 1][0] - T[n - 2][0]), T[n - 1][0] - T[n - 2][0]) / DEG };
    const at = (x) => { let k = 0; while (k < n - 2 && T[k + 1][0] < x) k++; const [ax, ay] = T[k], [bx, by] = T[k + 1]; return Y + lerp(ay, by, clamp((x - ax) / (bx - ax || 1), 0, 1)) + slope * x; };
    if (solid) { const flush = Math.abs(this.groundAt(X + T[0][0] - 0.12) - this.last.y0) < 0.35 ? 0.14 : 0; if (Math.abs(this.groundAt(X + T[0][0] - 0.07) - this.last.y0) < 0.03) this.objects[this.objects.length - 1].lap = 0.058; /* (it is drawn that much nearer: the street ends where a ledge begins, and through the hand's breadth between the two one looked at the dark front of the house) */ this.solids.push({ x0: X + T[0][0] - flush, x1, at: (x) => at(x - X), surf: id }); return this; }
    const i0 = Math.ceil((X + T[0][0]) / DX - 1e-6), i1 = Math.floor(x1 / DX + 1e-6), ys = []; for (let i = i0; i <= i1; i++) ys.push(at(i * DX - X)); if (ys.length < 2) throw new Error(model + ' is too short to ride on'); const d = { x0: i0 * DX, ys, surf: id, style: 'model', thick: 0.1, halfWidth: half, z0: z - half - 0.15, z1: z + half + 0.15, lipAngle: this.last.angle }; this.decks.push(d); this.lastDeck = d; return this;
  }
  // A take-off ramp that ends here: the street goes on below it. Whatever is built next is jumped over, until land() marks the spot to aim for.
  kicker(model, { top = null, title, points, name = 'jump', back = 0, ...o } = {}) {
    const { T } = this._top(model, top), len = T[T.length - 1][0] - T[0][0], sl = Math.tan(this.a * DEG); this.go(len + 0.15); this.ride(model, { dx: -len - 0.15 - T[0][0] - back, slope: sl, top, ...o }); const L = this.last; this._jump = { type: name, kind: 'gap', x0: L.x0, y0: L.y0, lipX: L.x1, lipY: L.y1, angle: L.angle, title, points }; this.marks.push({ type: 'lip', x: L.x1, y: L.y1, angle: L.angle }); return this;
  }
  // A second line beside the street: a wall, a roof, the roof of a parked bus … reached by steering or by a jump (transfer) and left the same way.
  // z: its middle (street −3.3 … 1.15; beyond 2.1 it stands below the edge of the street and is only reached through the air), half: half its width, y: world height or `up` above the street.
  // Its end has to lie above the street again (at least 0.2 m), so that everybody gets back.
  side(model, { dx = 0, y = null, up = 0, z = -2.6, half = 0.7, slope = 0, top = null, surf = null, tint = null, title = 'Transfer', points = 600, gears = 0, step = 1.6 } = {}) {
    const last = this.last, X = this.x + dx; this.ride(model, { dx, y: y ?? this.groundAt(X) + up, z, half, slope, top, surf, tint }); const d = this.lastDeck, o = this.objects[this.objects.length - 1]; Object.assign(d, { side: true, z, z0: z - half, z1: z + half, zl: z < 0 ? -9 : z - half, title, points }); /* zl: left of a wall there is only the pavement, no gap to fall into */ o.side = true; delete o.ride; const L = this.last; this.last = last;
    if (gears) for (let i = 0; i < gears; i++) { const q = (L.x0 + L.x1) / 2 + (i - (gears - 1) / 2) * step, f = clamp((q - L.x0) / (L.x1 - L.x0), 0, 1); this.gears.push({ x: q, y: lerp(L.y0, L.y1, f) + 1, z, side: true }); } return this;
  }
  // Somebody from the neighbourhood: a dayı on his stool or a dog that runs after the rider from here on, for `len` metres …
  hunt(kind, { dx = 0, z = -2.4, len = 90 } = {}) { this.hunts.push({ kind, x: this.x + dx, z, x1: this.x + dx + len }); return this; }
  // … and a teyze at her door who throws her slipper at whoever comes by
  folk(kind, { dx = 0, z = -3.7, dy = 0, yaw = 0 } = {}) { this.people.push({ kind, x: this.x + dx, z, dy, yaw }); return this; }
  // The spot to land on: `dx` metres from here, on top of whatever is there
  land({ dx = 0, y = null } = {}) { const x = this.x + dx, f = this._jump, h = y ?? this.groundAt(x); Object.assign(f, { gap: x - f.lipX, drop: f.lipY - h, x1: x, y1: h }); this.marks.push({ type: 'knuckle', x, y: h }); this.features.push(f); this._jump = null; return this; }
  // The end of a wall, roof or ledge that is ridden off: h metres down to a landing `gap` metres further on
  edge({ h, gap = 4, title, points, y = this.y, name = 'drop' }) { const x = this.x; this.marks.push({ type: 'lip', x, y, angle: this.a }); this.features.push({ type: name, kind: 'drop', lipX: x, lipY: y, h, gap, title, points, x0: x - 3, y0: y, x1: x + gap + 5, y1: y - h }); return this; }
  // A solid block (container, garage, terrace) that starts here with its riding line `up` metres above the street; the street goes on below it
  block(model, { up = 0, z = 0, top = null, surf = null, tint = null, slope = 0, half } = {}) { const { T } = this._top(model, top), len = T[T.length - 1][0] - T[0][0], y = this.y + up; this.ride(model, { dx: -T[0][0], y, z, slope, top, surf, tint, half, solid: true }); const t = this.last; this.go(len); this.roof = t; return this; }
  groundAt(x) { const P = this.P; let i = P.length - 1; if (x >= P[i][0]) return P[i][1] + Math.tan(this.a * DEG) * (x - P[i][0]); while (i > 0 && P[i - 1][0] > x) i--; const [ax, ay] = P[Math.max(0, i - 1)], [bx, by] = P[i]; return lerp(ay, by, clamp((x - ax) / (bx - ax || 1), 0, 1)); }
  // Exact line of the street for drawing: few straight pieces, real corners
  _line() {
    const X = [], Y = [], S = [], K = [], add = (x, y, s, k) => { X.push(x); Y.push(y); S.push(s); K.push(k); }, P = this.P; let i = 0, v = 0; const n = P.length - 1; X.push(P[0][0]); Y.push(P[0][1]);
    while (i < n) {
      const q = this.vis[v]; if (q && i === q.i0) { for (const [x, y, k] of q.pts) add(x, y, this.S[i], q.pts.length > 2 ? 1 : 0); i = q.i1; v++; continue; }
      let j = i + 1; const end = q ? q.i0 : n; while (j < end && this.S[j] === this.S[i] && P[j + 1][0] - P[i][0] < 2) { const [ax, ay] = P[i], [bx, by] = P[j + 1]; let ok = true; for (let k = i + 1; k <= j && ok; k++) ok = Math.abs(ay + (by - ay) * (P[k][0] - ax) / (bx - ax || 1) - P[k][1]) < 0.004; if (!ok) break; j++; }
      add(P[j][0], P[j][1], this.S[i], 0); i = j;
    }
    return { n: S.length, x: X, y: Y, surf: S, step: K };
  }
  // Vertical-ish face down
  cliff(h, w = 0.25) { let { x, y } = this; const n = Math.max(2, Math.ceil(h / 0.35)); for (let i = 1; i <= n; i++) this._push(x + w * i / n, y - h * i / n, 0); return this; }

  // --- jumps. The lip is an arc; what follows is up to the caller (gap, tabletop, stepdown) -----------------------------
  lip(angle, len, hold = 0.4) { this.turn(angle, len); this.go(hold, angle); return this; }
  // Classic dirt jump: take-off, gap (or table top), landing. gap/drop are measured lip to landing knuckle (drop > 0 = lower).
  jump({ angle = 28, up = 5, gap = 8, drop = 0.5, land = -26, down = 9, out = this.a, table = false, depth = 2.2, name = 'jump', lipSurf, landSurf, into = null, title, points } = {}) {
    const base = this.a, s = this.surf; if (into !== null) this.turn(into, 3);
    this.feature(name, 0, { kind: table ? 'table' : 'gap', angle, gap, drop, title, points }); if (lipSurf) this.surf = lipSurf;
    this.lip(angle, up); const lx = this.x, ly = this.y; this.mark('lip', { angle }); this.surf = s;
    if (table) { const n = Math.ceil(gap / 0.1); for (let i = 1; i <= n; i++) { const t = i / n; this._push(lx + gap * t, ly - drop * t - 0.25 * Math.sin(Math.PI * Math.min(1, t * 1.6)) * (t < 0.62 ? 1 : 0)); } }
    else {
      // the pit: down the back of the lip, a rounded floor, up the front of the landing
      const n = Math.ceil(gap / 0.1), y1 = ly - drop, floor = Math.min(ly, y1) - depth;
      for (let i = 1; i <= n; i++) { const t = i / n, side = 0.16, k = t < side ? smooth01(t / side) : t > 1 - side * 1.3 ? smooth01((1 - t) / (side * 1.3)) : 1, top = lerp(ly, y1, t); this._push(lx + gap * t, lerp(top, floor + 0.12 * noise1(i * 0.09, this.seed + 3), k), 0.02); }
    }
    this.mark('knuckle'); if (landSurf) this.surf = landSurf; this.a = land; this.go(down, land); this.surf = s; this.turn(out ?? base, Math.max(3.5, Math.abs((out ?? base) - land) * 0.17));
    return this.end({ lipX: lx, lipY: ly });
  }
  // Drop: ride off an edge, land on a slope `h` below and `gap` further
  drop({ h = 3, gap = 4, land = -30, down = 10, out = this.a, name = 'drop', edge = 'rock', lipAngle = -4, title, points } = {}) {
    const s = this.surf; this.feature(name, 0, { kind: 'drop', h, gap, title, points }); this.surf = edge; this.turn(lipAngle, 3); this.go(1.2); const lx = this.x, ly = this.y; this.mark('lip', { angle: lipAngle }); this.cliff(h * 0.82 + 0.6, 0.45);
    const y = this.y, tx = lx + gap, ty = ly - h, n = Math.max(3, Math.ceil((tx - this.x) / 0.1)), x0 = this.x; for (let i = 1; i <= n; i++) { const t = i / n; this._push(lerp(x0, tx, t), lerp(y, ty, smooth01(t)), 0.02); }
    this.mark('knuckle'); this.surf = s; this.a = land; this.go(down, land); this.turn(out, Math.max(3.5, Math.abs(out - land) * 0.17)); return this.end({ lipX: lx, lipY: ly });
  }
  // Canyon / road / river: deep hole of width `gap` cleared from a kicker
  canyon({ angle = 22, up = 6, gap = 16, drop = 3, depth = 14, land = -28, down = 14, out = this.a, name = 'canyon', lipSurf, title, points } = {}) { return this.jump({ angle, up, gap, drop, depth, land, down, out, name, lipSurf, title, points }); }

  // --- decks: a second turtle that starts at the current position ---------------------------------------------------------
  // fn receives a small turtle with go(len, angle), turn(angle, len), drop(h). opts: surf, style, thick, y (height above ground)
  deck({ surf = 'wood', style = 'ladder', y = 0.0, x = 0, thick = 0.12, z = 1.3 } = {}, fn) {
    const T = new DeckTurtle(this.x + x, this.y + y, this.a); fn(T); const n = Math.max(2, Math.round((T.P[T.P.length - 1][0] - T.P[0][0]) / DX)), ys = []; const x0 = Math.ceil(T.P[0][0] / DX) * DX;
    for (let i = 0; i <= n; i++) { const xx = x0 + i * DX; if (xx > T.P[T.P.length - 1][0] + 1e-6) break; ys.push(T.at(xx)); }
    const d = { x0, ys, surf: SURF_ID[surf], style, thick, halfWidth: z, z0: -z - 0.15, z1: z + 0.15, lipAngle: T.a }; this.decks.push(d); this.lastDeck = d; return this;
  }

  // --- objects -------------------------------------------------------------------------------------------------------------
  mark(type, data = {}) { this.marks.push({ type, x: this.x, y: this.y, ...data }); return this; }
  feature(type, len = 0, data = {}) { this._f = { type, x0: this.x, y0: this.y, ...data }; return this; }
  end(data = {}) { if (this._f) { Object.assign(this._f, { x1: this.x, y1: this.y }, data); this.features.push(this._f); this._f = null; } return this; }
  checkpoint() { this.checkpoints.push({ x: this.x }); return this; }
  // Gears to collect: along the ground (`h` above it) or on a jump arc (see `arc`)
  // z: side of the street; without it the lines change sides by themselves
  gearLine(n, { from = 1, step = 1.8, h = 1.1, z = null } = {}) { this._gq = this._gq || []; this._gq.push({ x: this.x + from, n, step, h, z }); return this; }
  // Ballistic arc from the last lip at speed v: the pickups show the ideal line
  gearArc(n, { v = 13, t0 = 0.18, t1 = 0.85, dt, up = 1.0, angle } = {}) { const lips = this.marks.filter((m) => m.type === 'lip'), l = lips[lips.length - 1]; this._ga = this._ga || []; this._ga.push({ l, n, v, t0, t1, dt, up, angle: angle ?? l.angle }); return this; }
  gear(dx, dy) { this.gears.push({ x: this.x + dx, y: this.y + dy }); return this; }
  // Things to ride through (pots, crates, snowmen …) and arrows that push
  smashable(kind, dx = 0, h = 0, n = 1, step = 0.9, z = 0) { for (let i = 0; i < n; i++) this.smash.push({ kind, x: this.x + dx + i * step, h, z }); return this; }
  boost(len = 5, v = 20) { this.boosts.push({ x0: this.x, x1: this.x + len, v }); return this.go(len); }
  // On-screen tip shown when the rider reaches this point (id is looked up by the user interface)
  hint(id, dx = 0) { this.hints.push({ id, x: this.x + dx }); return this; }
  // The same, just after the lip of the jump built last (the rider is in the air then)
  hintAir(id, dx = 1.2) { const f = [...this.features].reverse().find((q) => q.lipX !== undefined); if (f) this.hints.push({ id, x: f.lipX + dx }); return this; }
  // Something large follows from here on (avalanche): speed in m/s, gap = head start in metres. Call chase(null) where it ends.
  chase(opts) { if (opts) this.chases.push({ x0: this.x, x1: Infinity, speed: 13, gap: 26, ...opts }); else if (this.chases.length) this.chases[this.chases.length - 1].x1 = this.x; return this; }
  zone(name, len) { this.zones.push({ name, x0: this.x, x1: this.x + len }); return this; }
  finish(runout = 60) { this.finishX = this.x; this.mark('finish'); this.go(12, Math.min(-1, this.a)); this.turn(0, 10); this.go(runout, 0); return this; }

  // t.holes: where he leaps, and the edges behind which it goes down for good (leap: false)
  _drive(t) {
    const n = t.n, D = new Float32Array(n), at = (x) => clamp(Math.round((x - t.x0) / DX), 0, n - 1), E = Math.round(0.4 / DX), FAR = Math.round(11 / DX); t.holes = []; for (let i = 0; i < n; i++) D[i] = t.street(t.x0 + i * DX);
    for (const o of this.objects) { const f = o.side ? null : this.kit(o.model); if (!f || f.d < 4) continue; for (let i = at(o.x + f.x0), e = at(o.x + f.x0 + f.w); i <= e; i++) D[i] = Math.max(D[i], t.top(t.x0 + i * DX)); }
    for (let i = 0; i + E < n; i++) {
      if (D[i] - D[i + E] < 1.3) continue; while (D[i] - D[i + 1] < 0.12) i++; const a = i; let b = 0; for (let j = i + 1; j < Math.min(n - E, i + FAR) && !b; j++) if (D[j + E] - D[j] > 0.85) { b = j + E; while (D[b + 1] - D[b] > 0.12) b++; }
      if (b) for (let k = a + 1; k < b; k++) { const q = (k - a) / (b - a); D[k] = lerp(D[a], D[b], q) + 0.24 * (b - a) * DX * q * (1 - q); } else while (D[i] - D[i + 1] > 0.12) i++;
      t.holes.push({ x0: t.x0 + a * DX, x1: t.x0 + (b || i) * DX, leap: !!b }); if (b) i = b - 1;
    }
    // (up a wall, where the rider comes from a ramp: he leaps as well)
    for (let i = 0; i + E < n; i++) {
      if (D[i + E] - D[i] < 1.3) continue; let b = i + E; while (D[b + 1] - D[b] > 0.12) b++; const a = Math.max(0, b - Math.round(3.8 / DX)), y = D[a], h = D[b] - y; for (let k = a + 1; k < b; k++) { const q = (k - a) / (b - a); D[k] = Math.max(D[k], y + h * q * (1.75 - 0.75 * q)); }
      t.holes.push({ x0: t.x0 + a * DX, x1: t.x0 + b * DX, leap: true }); i = b;
    }
    t.holes.sort((a, b) => a.x0 - b.x0); return D;
  }

  build(meta = {}) {
    const P = this.P, x0 = P[0][0], n = Math.floor((P[P.length - 1][0] - x0) / DX), hs = new Float32Array(n + 1), sf = new Uint8Array(n + 1); let k = 0;
    for (let i = 0; i <= n; i++) { const x = x0 + i * DX; while (k < P.length - 2 && P[k + 1][0] < x) k++; const [ax, ay] = P[k], [bx, by] = P[k + 1], t = clamp((x - ax) / (bx - ax || 1), 0, 1); hs[i] = lerp(ay, by, t) + (this.F[k] || 0) * this.rough * (0.7 * noise1(x / 0.55, this.seed) + 0.6 * noise1(x / 1.7, this.seed + 4)); sf[i] = SURF_ID[this.S[k] || this.surf]; }
    const gs = hs.slice(); for (const q of this.solids) for (let i = Math.ceil((q.x0 - x0) / DX - 1e-6); i <= Math.floor((q.x1 - x0) / DX + 1e-6); i++) if (i >= 0 && i <= n) { const h = q.at(x0 + i * DX); if (h > hs[i]) { hs[i] = h; sf[i] = q.surf; } }
    const t = new Track({ x0, hs, gs, sf, decks: this.decks, features: this.features, marks: this.marks, checkpoints: this.checkpoints, zones: this.zones, boosts: this.boosts, hints: this.hints.sort((a, b) => a.x - b.x), smash: this.smash, chases: this.chases, hunts: this.hunts, people: this.people.map((o, id) => ({ ...o, id })), objects: this.objects, line: this._line(), gears: [], startX: 2, finishX: this.finishX ?? P[P.length - 1][0] - 20, seed: this.seed, ...meta });
    t.smash = t.smash.map((o, id) => ({ ...o, id, y: t.top(o.x) + o.h }));
    // What stands in the middle of the street and leaves room beside it: ramps, trucks, containers with the width they are drawn with. A roof or a bridge reaches over the whole street
    t.bars = this.objects.flatMap((o) => { const f = o.side ? null : this.kit(o.model); if (!f || !(f.d < 4)) return []; const x0 = o.x + f.x0, x1 = x0 + f.w; let up = -9; for (let x = x0; x <= x1; x += 0.5) up = Math.max(up, o.y + (o.slope || 0) * (x - o.x) + f.h - t.street(x)); return up > 0.25 ? [{ x0, x1, z0: (o.z || 0) - f.d / 2, z1: (o.z || 0) + f.d / 2 }] : []; }).sort((a, b) => a.x0 - b.x0);
    t.ds = this._drive(t);
    const g = [...this.gears]; (this._gq || []).forEach((q, j) => { const z = q.z ?? SIDES[j % SIDES.length]; for (let i = 0; i < q.n; i++) { const x = q.x + i * q.step, l = t.lane(x); g.push({ x, y: t.top(x) + q.h, z: clamp(z, l[0], l[1]) }); } });
    for (const q of this._ga || []) { const a = q.angle * DEG, vx = q.v * Math.cos(a), vy = q.v * Math.sin(a), T = airtime(t, q.l, vx, vy); for (let i = 0; i < q.n; i++) { const s = T * lerp(q.t0, q.t1, q.n > 1 ? i / (q.n - 1) : 0.5), x = q.l.x + vx * s; g.push({ x, y: q.l.y + q.up + vy * s - 5.2 * s * s }); } }
    t.gears = g.filter((o) => o.x < t.finishX).sort((a, b) => a.x - b.x).map((o, id) => ({ ...o, id })); return t;
  }
}
function airtime(t, l, vx, vy) { let s = 0.1; for (; s < 6; s += 0.03) if (l.y + vy * s - 5.2 * s * s < t.top(l.x + vx * s) && l.x + vx * s > l.x + 1) break; return s; }

class DeckTurtle {
  constructor(x, y, a) { this.P = [[x, y]]; this.a = a; }
  _add(d, a) { const [x, y] = this.P[this.P.length - 1]; this.P.push([x + Math.cos(a * DEG) * d, y + Math.sin(a * DEG) * d]); }
  go(len, angle = this.a) { if (angle !== this.a) { const b = Math.min(len * 0.6, 1.6); this.turn(angle, b); len -= b; } const n = Math.max(1, Math.ceil(len / 0.1)); for (let i = 0; i < n; i++) this._add(len / n, this.a); return this; }
  turn(angle, len = 2) { const a0 = this.a, n = Math.max(2, Math.ceil(len / 0.1)); for (let i = 0; i < n; i++) this._add(len / n, lerp(a0, angle, smooth01((i + 0.5) / n))); this.a = angle; return this; }
  at(x) { const P = this.P; let i = this._i || 0; if (P[i][0] > x) i = 0; while (i < P.length - 2 && P[i + 1][0] < x) i++; this._i = i; const [ax, ay] = P[i], [bx, by] = P[i + 1]; return lerp(ay, by, clamp((x - ax) / (bx - ax || 1), 0, 1)); }
}
void fbm1;
