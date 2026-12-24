// The low bank of earth on the uphill side of a trail (hill.js). From the meadow down to the lane: a brow that the rain has rounded, turf that hangs over it in tongues and single blades, the bare face,
// a foot of crumbled soil that thins out on the border of the lane; stones stick in it or have rolled to its foot, here and there a root. One mesh with one material and the two pictures the trail has
// anyway (soil and turf): its light, its shade and its softly wandering line stand in the corners, the shader is that of the meadow.
//   const B = bank({ S: (x) => height of the lane, top: (x) => height of the meadow's edge, zl, x0, x1, step, sun, reach })
//   → { P, V, L, I, span(a, b) }: corners, places in the pictures, light (sun, turf, brightness, 1), triangles, and which of them are to be drawn between two places
// The first two stretches before the camera are whole, everything behind them and all that the mirror shows is a slope of three strips without stones and blades.
import { smoothstep, noise2, lerp, clamp, clamp01, rng } from '../core/math.js';

// rows from the edge of the meadow down to under the lane: [share of the width, share of the height from above, turf, light of the sky, how much the row wanders]
const ROWS = [[0, 0, 1, 1, 0], [0.15, 0.05, 1, 1, 0.25], [0.29, 0.21, 0.70, 0.94, 0.8], [0.39, 0.46, 0.06, 0.70, 1], [0.61, 0.74, 0.02, 0.84, 1], [0.94, 0.95, 0.44, 0.93, 1], [1.22, 1, 1, 0.90, 0.6]], LAST = ROWS.length - 1;
const FAR = [0, 2, 4, 6], ALONG = 2.2;          // ALONG: one looks along the bank and sees it shortened: its picture is drawn out by as much, so that stones and cracks look as round as they are
const EYE = [-0.80, 0.42, 0.55], WIDE = [0.56, 0, 0.83];          // to the camera; across its line of sight

export function bank({ S, top, sun, shade = 0.55 /* a grey street in the shade, measured by the same street in the sun */, zl, x0, x1, step, part = 24, whole = 2, reach = 240, seed = 5 }) {
  const f = step / 4, n = Math.ceil((x1 - x0) / f), R = ROWS.length, P = [], V = [], L = [], ambient = shade ** 2.2, flat = Math.max(0.14, sun.y);
  // how bright a surface with this normal is, measured by the level ground beside it → [share of the sun, factor]
  const light = (nx, ny, nz, sky) => { const d = clamp((nx * sun.x + ny * sun.y + nz * sun.z) / flat, 0, 1.7), s = Math.min(1, d); return [s, (ambient * sky * (0.62 + 0.38 * ny) + (1 - ambient) * d * (0.55 + 0.45 * sky)) ** 0.4545 / (shade + (1 - shade) * s)]; };
  const put = (x, y, z, u, v, sunny, turf, bright) => { P.push(x, y, z); V.push(u, v); L.push(sunny, turf, bright, 1); return P.length / 3 - 1; };

  // --- the slope: R corners at every column -------------------------------------------------------------------------------------------------------------------------------------------------------------
  const Y = new Float32Array((n + 1) * R), Z = new Float32Array((n + 1) * R), high = new Float32Array(n + 1), W = new Float32Array((n + 1) * R);
  for (let i = 0; i <= n; i++) {
    const x = x0 + i * f, yt = top(x), yb = S(x), near = [S(x - f), S(x - f / 2), yb, S(x + f / 2), S(x + f)], low = near.some((v, q) => q && Math.abs(v - near[q - 1]) > 0.28) ? Math.min(...near) - 0.12 : yb - 0.045, fan = clamp01(0.40 + 0.8 * noise2(x / 1.9, 5.3, seed + 6) + 0.45 * noise2(x / 0.8, 9.1, seed + 7)), h = high[i] = yt - yb, g = Math.max(0, h), k = smoothstep(0.02, 0.30, g);
    const n1 = noise2(x / 2.9, 3.1, seed), n2 = noise2(x / 0.95, 7.7, seed + 1), slip = smoothstep(0.30, 0.85, noise2(x / 5.5, 1.2, seed + 3)), run = 0.12 + (0.40 + 0.07 * n1 + 0.12 * slip) * smoothstep(0, 0.5, g);
    for (let j = 0; j < R; j++) { const [w, d, t, , m] = ROWS[j], q = i * R + j, own = noise2(x / 0.47, j * 1.9, seed + 4);
      Z[q] = zl + run * w + k * m * (0.040 * n2 + 0.030 * own + (j === 5 ? 0.05 * slip + 0.10 * fan : j === LAST ? 0.42 * fan : 0)); Y[q] = j === LAST ? low : yt - g * d - (j && j < LAST ? k * m * 0.025 * own : 0) + (j === 5 ? 0.015 : 0);
      W[q] = clamp(t + (j === 2 ? 0.34 * n2 + 0.30 * own : j === 3 ? 0.34 * n2 + 0.22 * own - 0.05 : j === 5 ? 0.40 * n2 + 0.30 * own : 0), 0, 1); }      // (its foot runs out into the ground that the border of the lane has there too)
  }
  const at = (i, j) => { const q = clamp(i, 0, n) * R + j; return [x0 + clamp(i, 0, n) * f, Y[q], Z[q]]; }, cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], minus = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], unit = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const arc = new Float32Array((n + 1) * R), normal = (i, j) => { const v = unit(cross(minus(at(i, Math.max(0, j - 1)), at(i, Math.min(LAST, j + 1))), minus(at(i + 1, j), at(i - 1, j)))); return v[1] < 0 ? [-v[0], -v[1], -v[2]] : v; };
  for (let i = 0; i <= n; i++) { let a = 0; for (let j = 0; j < R; j++) { const q = i * R + j; if (j) a += Math.hypot(Y[q] - Y[q - 1], Z[q] - Z[q - 1]); arc[q] = a; const v = j ? normal(i, j) : [0, 1, 0], [s, b] = light(...v, ROWS[j][3]); put(x0 + i * f, Y[q], Z[q], x0 + i * f, -zl - a * ALONG, s, W[q], b); } }
  // for afar: its own corners, every six metres four times, the upper row a little behind the edge of the meadow, which is coarser there too
  const c0 = P.length / 3, nf = Math.ceil(n / 4); for (let k = 0; k <= nf; k++) { const i = Math.min(n, k * 4); for (const j of FAR) { const q = i * R + j, b = j ? 0 : 1; put(x0 + i * f, Y[q] + b * 0.02, Z[q] - b * 0.16, x0 + i * f, -zl - arc[q] * ALONG + b * 0.16, L[q * 4], j === 2 ? 0.6 : L[q * 4 + 1], L[q * 4 + 2]); } }

  // --- stones, blades and roots, stretch by stretch -----------------------------------------------------------------------------------------------------------------------------------------------------
  const cells = Math.round(part / f), many = Math.ceil(n / cells), fine = [], coarse = [];
  for (let c = 0; c < many; c++) {
    const I = [], C = [], i0 = c * cells, i1 = Math.min(n, i0 + cells), r = rng(seed * 977 + c * 31), F = [];
    for (let i = i0; i < i1; i++) if (Math.max(high[i], high[i + 1]) > 0.03) for (let j = 0; j < LAST; j++) { const a = i * R + j, b = a + R; I.push(a, a + 1, b, b, a + 1, b + 1); }
    for (let k = i0 / 4; k < Math.ceil(i1 / 4); k++) { const i = k * 4; if (Math.max(high[i], high[Math.min(n, i + 2)], high[Math.min(n, i + 4)]) > 0.03) for (let j = 0; j < 3; j++) { const a = c0 + k * 4 + j, b = a + 4; C.push(a, a + 1, b, b, a + 1, b + 1); } }
    const spot = (i, j) => { const a = i | 0, u = i - a, b = Math.min(j | 0, LAST - 1), v = j - b, p = at(a, b), q = at(a + 1, b), s = at(a, b + 1), t = at(a + 1, b + 1); return [0, 1, 2].map((k) => lerp(lerp(p[k], q[k], u), lerp(s[k], t[k], u), v)); };
    // stones: a six-sided foot and three corners above it, most of them small, in the face and at its foot
    for (let k = Math.round(part * 1.0); k > 0; k--) {
      const i = i0 + r() * (i1 - i0 - 1), rolled = r() < 0.45, j = rolled ? 4.7 + r() * 0.95 : 2.6 + r() * 2.1, size = 0.026 + 0.085 * r() ** 2.6, turn = r() * 6.28, long = 0.75 + 0.5 * r(), tone = 0.86 + 0.5 * r(), rag = [0, 0, 0, 0, 0, 0, 0, 0, 0].map(() => 0.78 + 0.44 * r()); if (high[Math.round(i)] < 0.07) continue;
      const o = spot(i, j), v = normal(Math.round(i), Math.min(5, Math.round(j))), e = unit(cross(v, [0, 0, 1])), g = cross(e, v), on = (a, s, t) => { const p = s * size * Math.cos(a) * long, q = s * size * Math.sin(a) / long; return [0, 1, 2].map((m) => o[m] + e[m] * p + g[m] * q + v[m] * size * t); }, foot = [], head = [], uv = [r() * 9, r() * 9];
      for (let m = 0; m < 6; m++) foot.push(on(turn + m * 1.047, 1.05 * rag[m], -0.22)); for (let m = 0; m < 3; m++) head.push(on(turn + 0.5 + m * 2.094, 0.62 * rag[6 + m], 0.52 + 0.28 * rag[8 - m]));
      const base = P.length / 3, mid = o.map((q, m) => q - v[m] * size * 0.25); for (const [m, q] of [...foot, ...head].entries()) { const [a, l] = light(...unit(minus(q, mid)), m < 6 ? 0.62 : 1); put(...q, uv[0] + q[0] - o[0], uv[1] + (q[1] - o[1] - q[2] + o[2]) * ALONG, a, 0, l * tone); }
      const t = (a, b, d) => { const A = P.slice((base + a) * 3, (base + a) * 3 + 3), B = P.slice((base + b) * 3, (base + b) * 3 + 3), D = P.slice((base + d) * 3, (base + d) * 3 + 3), q = cross(minus(B, A), minus(D, A)), w = minus(A.map((k, m) => (k + B[m] + D[m]) / 3), mid); if (q[0] * w[0] + q[1] * w[1] + q[2] * w[2] > 0) F.push(base + a, base + b, base + d); else F.push(base + a, base + d, base + b); };
      t(6, 7, 8); for (let m = 0; m < 3; m++) { t(2 * m, 2 * m + 1, 6 + m); t(2 * m + 1, (2 * m + 2) % 6, 6 + m); t((2 * m + 2) % 6, 6 + m, 6 + (m + 1) % 3); }
    }
    // blades: tufts along the brow, some hang over the bare earth, some stand
    for (let x = r() * 0.4; x < part; x += 0.34 + 0.46 * r()) {
      const i = i0 + x / f; if (i >= i1 - 0.5 || high[Math.round(i)] < 0.05) continue; const count = 3 + Math.floor(r() * 3), tone = 0.80 + 0.34 * r(), o = spot(i, 0.7 + 0.8 * r()), uv = [o[0], -zl - 0.1 + r() * 2];
      for (let m = 0; m < count; m++) { const hangs = r() < 0.68, w = 0.010 + 0.009 * r(), l = 0.09 + 0.12 * r(), a = (r() - 0.5) * 0.13, b = [o[0] + (r() - 0.5) * 0.16, o[1] - 0.012, o[2] + (r() - 0.5) * 0.05], tip = hangs ? [b[0] + a, b[1] - l * (0.45 + 0.5 * r()), b[2] + l * (0.40 + 0.4 * r())] : [b[0] + a, b[1] + l * 0.95, b[2] + 0.05 * r()]; const s = L[(Math.round(i) * R + 1) * 4], base = P.length / 3, up = minus(tip, b), q = cross(minus([b[0] + WIDE[0] * w, b[1], b[2] + WIDE[2] * w], b), up), right = q[0] * EYE[0] + q[1] * EYE[1] + q[2] * EYE[2] > 0 ? 1 : -1;
        put(b[0] - WIDE[0] * w * right, b[1], b[2] - WIDE[2] * w * right, uv[0], uv[1], s, 1, tone * 0.82); put(b[0] + WIDE[0] * w * right, b[1], b[2] + WIDE[2] * w * right, uv[0] + 0.03, uv[1], s, 1, tone * 0.82); put(...tip, uv[0] + 0.015, uv[1] + l, s, 1, tone * 1.22); F.push(base, base + 1, base + 2); }
    }
    // roots: dark and thin, out from under the turf and down over the earth
    for (let k = Math.round(part * 0.3); k > 0; k--) {
      const i = i0 + 1 + r() * (i1 - i0 - 3), w = 0.007 + 0.006 * r(), end = 3.1 + 1.6 * r(), lean = (r() - 0.5) * 1.6; if (high[Math.round(i)] < 0.2) continue; const base = P.length / 3; for (let m = 0; m < 4; m++) { const o = spot(clamp(i + lean * (m / 3) ** 1.5, i0, i1 - 1), lerp(1.9, end, m / 3)), q = w * (1 - m * 0.24), l = 0.028 - 0.010 * (m === 3 ? 2 : 0); for (const s of [-1, 1]) put(o[0] + s * WIDE[0] * q, o[1] + l * 0.8, o[2] + l + s * WIDE[2] * q, o[0] + s * 0.02, o[1] * ALONG, 0.55, 0, 0.42); } for (let m = 0; m < 3; m++) { const a = base + m * 2; F.push(a, a + 2, a + 1, a + 1, a + 2, a + 3); }
    }
    for (const q of F) I.push(q); fine.push(I); coarse.push(C);
  }

  // --- what is drawn: for every stretch the camera can stand in its triangles lie ready one after the other; before them once all of the light ones, for the mirror -----------------------------------------
  const I = [], from = [], start = [], ends = [], K = Math.ceil(reach / part) + 1, add = (A) => { for (const q of A) I.push(q); return I.length; };
  for (const C of coarse) { from.push(I.length); add(C); } from.push(I.length); fine.forEach((A, c) => { const e = []; start.push(I.length); for (let q = Math.max(0, c - 2); q < c; q++) add(coarse[q]);      // (behind the camera: it looks round at the finish and in the menu)
    for (let q = 0; q < K && c + q < many; q++) e.push(add(q < whole ? fine[c + q] : coarse[c + q])); ends.push(e); });
  const out = [0, 0], cell = (x) => clamp(Math.floor((x - x0) / part), 0, many - 1);
  const span = (a, b) => { const back = b - a < 100, p = cell(back ? a : a + 12), q = Math.max(p, cell(b)); if (back) { out[0] = from[p]; out[1] = from[q + 1] - from[p]; } else { out[0] = start[p]; out[1] = ends[p][Math.min(q - p, ends[p].length - 1)] - start[p]; } return out; };
  return { P, V, L, I, span, tris: { fine: fine.reduce((s, A) => s + A.length, 0) / 3, coarse: from[many] / 3, columns: n + 1, stretches: many } };
}
