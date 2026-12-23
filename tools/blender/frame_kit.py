"""Kit for bicycle frames: shells drawn in the side view, hydroformed tubes with weld beads, milled parts, one coil-over shock, letters, and the paint mask.

Used by bike_v.py (YAMAN) and bike_dh.py (BORAN); any other frame may use it, too. Axes as in bike.py: x forward, y up, z to the rider's right, metres.

Shells     A carbon part is drawn as outlines in the side view. chain() turns a control polygon into a curve: its edges stay exactly straight, corners have
           continuous curvature. Every corner carries a rim profile (rim()): crowned top face, rounded edge, bevel, ridge. Shell sweeps that profile along the
           outlines and closes the side with one smooth sheet (a thin plate) through all ridges and through free guide points. Mesh lines lie on every
           crease, normals come from the surface itself, so light runs along the edges in one clean line.
Tubes      tube_loft() builds a tube from rounded rectangles with crowned faces, bead() lays a stacked weld where it meets another part.
Paint      Livery draws on the true position of every texel, so graphics run across tubes and joints without a break. Letters are polygons (word()).
"""
import math, os
import numpy as np
import bike as B
from bike import Geo, cat, grid, lathe, sweep, catm, boxg, bolt, plate, circle, round_poly, basis, circ2, cap2, poly2, U2, outline, pair, face_normals, log

EMPTY = lambda: Geo(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3, 3)))
unit = lambda v: np.asarray(v, float) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-15)
left = lambda d: np.stack([-d[..., 1], d[..., 0]], -1)


# ======================================================================================================================
# Curves in the side view
# ======================================================================================================================
def rim(wm, zr, nb, cr=.0020, re=.0040, rr=.0014, rd=0.0, z0=0.0):
    """Rim profile, seen along the outline (n = distance inwards from the silhouette, z = to the side):
    wm half width of the top face, cr its crown, re rounding of its edge, then a bevel to the ridge at n = nb, z = zr, rounded by rr.
    rd = 1: a circular arc from the silhouette to the ridge instead. z0: where the profile starts (0 = middle of the bike, more = open)."""
    return (wm, zr, nb, cr, re, rr, rd, z0)


def arc_pts(c, r, a0, a1, n=None, prof=None):
    """Corners of a circular piece of an outline: centre c, radius r, from angle a0 to a1 (degrees)."""
    n = n or max(1, int(round(abs(a1 - a0) / 42))); st = math.radians((a1 - a0) / n); R = r / math.cos(st / 2); q = r * math.tan(abs(st) / 2) * .999; return [(c[0] + R * math.cos(math.radians(a0) + st * (i + .5)), c[1] + R * math.sin(math.radians(a0) + st * (i + .5)), q, prof) for i in range(n)]


class Chain:
    """V rows (x, y, q, profile): corners of the control polygon; the curve leaves the straight edge q before a corner and joins the next one q behind it.
    A row without a profile takes over what lies between its neighbours. Material lies on the left of the direction of travel."""

    def __init__(s, V, closed=False, ds=.028, da=11.0, extra=()):
        P = np.array([v[:2] for v in V], float); q = np.array([v[2] for v in V], float); m = len(P); s.closed = closed; s.V = V; pts, tan, knot, at = [], [], [], []
        edge = [(i, (i + 1) % m) for i in range(m if closed else m - 1)]; L = {e: np.linalg.norm(P[e[1]] - P[e[0]]) for e in edge}
        if not closed: q[0] = q[-1] = 0
        lim = np.ones(m)
        for (i, j), l in L.items():                                         # two corners share an edge: both give way
            if q[i] + q[j] > l * .9999: k = l * .9999 / (q[i] + q[j]); lim[i], lim[j] = min(lim[i], k), min(lim[j], k)
        q = q * lim
        def put(p, d, a): pts.append(p); tan.append(d); at.append(a)
        for i in range(m):
            if not closed and i in (0, m - 1): d = unit(P[1] - P[0]) if i == 0 else unit(P[-1] - P[-2]); knot.append(len(pts)); put(P[i], d, float(i))
            else:
                a, b = unit(P[i] - P[i - 1]), unit(P[(i + 1) % m] - P[i]); th = math.degrees(math.acos(np.clip(a @ b, -1, 1)))
                if q[i] < 1e-6 or th < .05: knot.append(len(pts)); put(P[i], unit(a + b), float(i))
                else:
                    c = [P[i] - a * q[i], P[i] - a * q[i] * .58, P[i] - a * q[i] * .18, P[i] + b * q[i] * .18, P[i] + b * q[i] * .58, P[i] + b * q[i]]; n = max(2, int(math.ceil(th / da)), int(math.ceil(2 * q[i] / (ds * 1.6)))); n += n % 2
                    t = np.linspace(0, 1, n + 1); t = .5 + (t - .5) * (1 + .0 * t) ; bern = [math.comb(5, k) * (1 - t) ** (5 - k) * t ** k for k in range(6)]; X = sum(w[:, None] * p for w, p in zip(bern, c)); dX = sum((math.comb(4, k) * (1 - t) ** (4 - k) * t ** k)[:, None] * (c[k + 1] - c[k]) for k in range(5)); knot.append(len(pts) + n // 2)
                    for p, d, u in zip(X, unit(dX), t): put(p, d, i - .5 + u)
            if closed or i < m - 1:                                         # the straight piece behind the corner
                j = (i + 1) % m; p0 = pts[-1]; e = unit(P[j] - P[i]); p1 = P[j] - e * (q[j] if (closed or j < m - 1) else 0); l = (p1 - p0) @ e; k = max(1, int(math.ceil(l / ds)))
                if l > 1e-5:
                    for u in np.arange(1, k) / k: put(p0 + (p1 - p0) * u, e, i + .5)
        X, T = np.array(pts), np.array(tan); keep = np.r_[True, np.linalg.norm(np.diff(X, axis=0), axis=1) > 2e-6]
        if closed and np.linalg.norm(X[-1] - X[0]) < 2e-6: keep[-1] = False
        ren = np.cumsum(keep) - 1; X, T = X[keep], T[keep]; knot = [int(ren[k]) for k in knot]; s.P, s.T, s.N = X, T, left(T); d = np.linalg.norm(np.diff(np.vstack([X, X[:1]]) if closed else X, axis=0), axis=1); s.s = np.r_[0, np.cumsum(d)]; s.len = s.s[-1]; s.s = s.s[:len(X)]; s.knot = [s.s[k] for k in knot]; s._par()

    def _par(s):
        from scipy.interpolate import PchipInterpolator
        k = [(a, v[3]) for a, v in zip(s.knot, s.V) if len(v) > 3 and v[3] is not None]
        if not k: s.par = None; return
        x, y = np.array([a for a, _ in k]), np.array([p for _, p in k], float); o = np.argsort(x); x, y = x[o], y[o]
        if len(x) == 1: s.par = np.repeat(y, len(s.P), 0); return
        if s.closed: x, y = np.r_[x[-2:] - s.len, x, x[:2] + s.len], np.vstack([y[-2:], y, y[:2]])
        g = np.r_[True, np.diff(x) > 1e-6]; s.par = PchipInterpolator(x[g], y[g])(np.clip(s.s, x[0], x[-1]))

    def refine(s, where):
        """More samples: where(p) -> True for the places (m,2) between two samples that need halving."""
        for _ in range(3):
            nx = np.vstack([s.P, s.P[:1]]) if s.closed else s.P; m_ = (nx[1:] + nx[:-1]) / 2; w = where(m_, np.linalg.norm(nx[1:] - nx[:-1], axis=1))
            if not w.any(): break
            X, T, S, R = [], [], [], []; n = len(s.P)
            for i in range(n):
                X.append(s.P[i]); T.append(s.T[i]); S.append(s.s[i]); R.append(s.par[i]); j = (i + 1) % n
                if i < len(w) and w[i]:                                     # cubic through both ends
                    h = np.linalg.norm(s.P[j] - s.P[i]); X.append((s.P[i] + s.P[j]) / 2 + h / 8 * (s.T[i] - s.T[j])); T.append(unit(1.5 * (s.P[j] - s.P[i]) / h - .25 * (s.T[i] + s.T[j]))); S.append((s.s[i] + (s.s[j] if j else s.len)) / 2); R.append((s.par[i] + s.par[j]) / 2)
            s.P, s.T, s.s, s.par = np.array(X), np.array(T), np.array(S), np.array(R); s.N = left(s.T)
        return s


NP = 8                                                # points of a rim profile


def rim_rows(c, zfun=None):
    """Points (n, NP, 2) of the profiles of a chain in the plane (inwards, z), tangents of the same shape, and the ridge corners (n, 2)."""
    wm, zr, nb, cr, re, rr, rd, z0 = (c.par[:, i:i + 1] for i in range(8)); z0 = z0 if zfun is None else np.maximum(z0, zfun(c.P)[:, None]); wm = np.maximum(wm, z0 + .0012); zr = np.maximum(zr, wm + .0004); w = wm - z0; re = np.minimum(re, .48 * w); st = lambda a, b: np.stack([a[:, 0], b[:, 0]], -1)
    u2 = 1 - re / np.maximum(w, 1e-6); d1 = unit(st(2 * cr * u2, w)); E = st(cr, wm); G = st(nb, zr); d2 = unit(G - E); L2 = np.linalg.norm(G - E, axis=1, keepdims=True); rr_ = np.minimum(rr, .4 * L2); re2 = np.minimum(re, L2 - rr_ * 1.3); re2 = np.maximum(re2, .2 * L2)
    p0, p1 = st(0 * cr, z0), st(cr * (.55 * u2) ** 2, z0 + w * .55 * u2); p2 = st(cr * u2 ** 2, z0 + w * u2); p5 = E + d2 * re2; p6 = G - d2 * rr_; p7 = st(nb + rr_, zr)
    bez = lambda t: (1 - t) ** 2 * p2 + 2 * t * (1 - t) * E + t * t * p5; P = np.stack([p0, p1, p2, bez(1 / 3), bez(2 / 3), p5, p6, p7], 1)
    ang = lambda d: np.arctan2(d[:, 1], d[:, 0]); a1, a2 = ang(d1), ang(d2); mix = lambda t: a1 + (a2 - a1) * t; T_ = lambda a: np.stack([np.cos(a), np.sin(a)], -1); T = np.stack([T_(np.full(len(a1), math.pi / 2)), unit(st(2 * cr * .55 * u2, w)), d1, T_(mix(1 / 3)), T_(mix(2 / 3)), d2, d2, d2], 1)
    if (rd > 1e-4).any():                                                   # circle through the start and the ridge, square to the middle plane at the start
        h = zr - z0; r = (nb ** 2 + h ** 2) / np.maximum(2 * nb, 1e-9); f = np.arctan2(h, r - nb); a = f * np.linspace(0, 1, NP)[None]; Pc = np.stack([r * (1 - np.cos(a)), z0 + r * np.sin(a)], -1); Tc = np.stack([np.sin(a), np.cos(a)], -1); k = rd[:, None]; P = P * (1 - k) + Pc * k; T = unit(T * (1 - k) + Tc * k); G = np.where(rd > .5, Pc[:, -1], G); P[:, -1, 0] = np.where(rd[:, 0] > .5, Pc[:, -1, 0], P[:, -1, 0])
    return P, T, G


def along(X, s, closed, length):
    """Derivative of rows X (n, ...) along the arc length s, central, exact for parabolas."""
    if closed: Xp, Xn, sp, sn = np.roll(X, 1, 0), np.roll(X, -1, 0), np.roll(s, 1), np.roll(s, -1); sp = sp.copy(); sn = sn.copy(); sp[0] -= length; sn[-1] += length
    else: Xp, Xn = np.concatenate([X[:1], X[:-1]]), np.concatenate([X[1:], X[-1:]]); sp, sn = np.r_[s[0], s[:-1]], np.r_[s[1:], s[-1]]
    e = [None] * (X.ndim - 1); h0, h1 = (s - sp)[(slice(None), *e)], (sn - s)[(slice(None), *e)]; d0, d1 = (X - Xp) / np.maximum(h0, 1e-12), (Xn - X) / np.maximum(h1, 1e-12); return np.where(h0 < 1e-9, d1, np.where(h1 < 1e-9, d0, (d0 * h1 + d1 * h0) / np.maximum(h0 + h1, 1e-12)))


class Plate:
    """Smooth sheet z(x, y) through points (n, 3): thin plate, exact, with gradient. kernel='cubic' bends without kinks at the points (calm reflections); smooth: one number or a function of the points."""

    def __init__(s, pts, smooth=0.0, kernel='thin_plate_spline'):
        from scipy.interpolate import RBFInterpolator
        p = np.asarray(pts, float); _, i = np.unique(np.round(p[:, :2] / 4e-4).astype(int), axis=0, return_index=True); p = p[np.sort(i)]; s.pts = p; s.f = RBFInterpolator(p[:, :2] * 10, p[:, 2] * 100, kernel=kernel, smoothing=smooth(p[:, :2]) if callable(smooth) else smooth)

    def __call__(s, q): return s.f(np.asarray(q, float).reshape(-1, 2) * 10) / 100

    def grad(s, q, h=2e-4): q = np.asarray(q, float).reshape(-1, 2); return np.stack([(s(q + d) - s(q - d)) / (2 * h) for d in np.eye(2) * h], -1)


def inside(P, q):
    """Which points q (m,2) lie in the polygon P."""
    x, y = q[:, 0], q[:, 1]; c = np.zeros(len(q), bool); j = len(P) - 1
    for i in range(len(P)):
        a, b = P[i], P[j]
        if a[1] != b[1]: c ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])
        j = i
    return c


def fill(loops, gap=.017, ang=0.0, seeds=None, bands=()):
    """Triangles of the region inside loops[0] and outside the others. Returns (points, faces); the points of the loops come first, in order. seeds: points that
    are set anyway; beside the lines `bands` (p0, p1) no others are added."""
    from mathutils.geometry import delaunay_2d_cdt
    from scipy.spatial import cKDTree
    b = np.concatenate(loops); lo, hi = b.min(0), b.max(0); c, d = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2 + gap; n = int(d / gap) + 1; g = np.arange(-n, n + 1); X, Y = np.meshgrid(g, g); H = np.stack([(X + .5 * (Y % 2)).ravel() * gap, Y.ravel() * gap * .866], 1); ca, sa = math.cos(ang), math.sin(ang); H = H @ np.array([[ca, sa], [-sa, ca]]) + c
    for p0, p1 in bands: e = p1 - p0; t = ((H - p0) @ e) / (e @ e); H = H[~((t > -.02) & (t < 1.02) & (np.abs((H - p0) @ left(e / np.linalg.norm(e))) < .060))]
    ns = 0 if seeds is None else len(seeds)
    if ns: from scipy.spatial import cKDTree as T_; H = H[T_(seeds).query(H)[0] > gap * .7] if len(H) else H; H = np.vstack([seeds, H])
    ok = inside(loops[0], H)
    for l in loops[1:]: ok &= ~inside(l, H)
    sd = (np.arange(len(H)) < ns)[ok]; H = H[ok]; dense = np.concatenate([np.linspace(p, q, max(2, int(np.linalg.norm(q - p) / (gap * .4))) + 1) for l in loops for p, q in zip(l, np.roll(l, -1, 0))]); H = H[cKDTree(dense).query(H)[0] > np.where(sd, .0012, gap * .55)] if len(H) else H; V = np.vstack([b, H]); E, o = [], 0
    for l in loops: k = len(l); E += [(o + i, o + (i + 1) % k) for i in range(k)]; o += k
    K = 50.0; from mathutils import Vector
    vs, _, fs, ov, _, _ = delaunay_2d_cdt([Vector(p) for p in (V * K).tolist()], E, [], 0, 1e-7); P = np.array([tuple(v) for v in vs]) / K; F = np.array(fs, int); src = np.array([q[0] if len(q) else -1 for q in ov]); m = P[F].mean(1); ok = inside(loops[0], m)
    for l in loops[1:]: ok &= ~inside(l, m)
    F = F[ok]; a = P[F]; ar = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]); F[ar < 0] = F[ar < 0][:, ::-1]; F = F[np.abs(ar) > 1e-10]
    if (src < 0).any(): log(f'    fill: {(src < 0).sum()} new points (edges cross)')
    R = np.where(src >= 0, src, 0); extra = np.flatnonzero(src < 0); V2 = V.copy()
    if len(extra): R[extra] = len(V2) + np.arange(len(extra)); V2 = np.vstack([V2, P[extra]])
    return V2, R[F]


def hit2(p, d, loops):
    """First crossing of the ray p + t d (t > 0) with polylines (n, 3) in the plane -> t, z there."""
    best = 9.0, 0.0
    for L, closed in loops:
        a = L; b = np.roll(L, -1, 0) if closed else L[1:]; a = a if closed else a[:-1]; e = b[:, :2] - a[:, :2]; w = a[:, :2] - p; den = d[0] * e[:, 1] - d[1] * e[:, 0]; ok = np.abs(den) > 1e-12; dn = np.where(ok, den, 1); t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / dn; u = (w[:, 0] * d[1] - w[:, 1] * d[0]) / dn; k = ok & (t > 1e-6) & (u >= -1e-9) & (u <= 1 + 1e-9)
        if k.any(): i = int(np.argmin(np.where(k, t, 9))); best = min(best, (float(t[i]), float(a[i, 2] + (b[i, 2] - a[i, 2]) * u[i])))
    return best


class Shell:
    """One side (z >= 0) of a part. parts: what bounds it, in order: ('rim', Chain) or ('cut', points (n,2)): a border without a rim. holes: closed chains.
    strips: (p0, p1, crown0, crown1, rows, step): along a tube the sheet is a clean band between its two ridges, bulged by crown; the mesh runs in rows along it.
    guides: more points (x, y, z) the sheet goes through. zfun(p) -> where the rim starts in z (openings). base(p) -> height of the middle plane (arms).
    dots: extra points (n,2) of the mesh. side = -1 builds the inner face of a sheet. rows: which points of the rim profile become mesh (all; fewer for small or hidden parts)."""

    def __init__(s, parts, holes=(), guides=(), strips=(), zfun=None, base=None, side=1, gap=.017, ang=0.0, smooth=0.0, rows=None, dots=None, kernel='thin_plate_spline'):
        s.pick = list(range(NP)) if rows is None else list(rows); s.base = base; s.side = side; s.parts, s.holes = parts, list(holes); rows = {}; pts = [np.asarray(guides, float).reshape(-1, 3)] if len(guides) else []; loops = []
        for c in [c for k, c in parts if k == 'rim'] + s.holes: P, T, G = rim_rows(c, zfun); rows[id(c)] = P, T; G = np.c_[c.P + c.N * G[:, :1], G[:, 1]]; pts.append(G); loops.append((G, c.closed))
        seeds = []
        for p0, p1, c0, c1, m, step in strips:
            p0, p1 = np.asarray(p0, float), np.asarray(p1, float); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L; n = left(d)
            for u in np.linspace(0, 1, max(2, int(round(L / .012)))):
                o = p0 + (p1 - p0) * u; (ta, za), (tb, zb) = hit2(o, n, loops), hit2(o, -n, loops); t = np.array([.12, .3, .5, .7, .88]); pts.append(np.c_[o + n * ((ta + tb) * t - tb)[:, None], zb + (za - zb) * t + (c0 + (c1 - c0) * u) * 4 * t * (1 - t)])
            for u in np.linspace(0, 1, max(2, int(round(L / step)) + 1)):
                o = p0 + (p1 - p0) * u; (ta, _), (tb, _) = hit2(o, n, loops), hit2(o, -n, loops); t = np.arange(1, m + 1) / (m + 1); seeds.append(o + n * ((ta + tb) * t - tb)[:, None])
        if dots is not None: seeds.append(np.asarray(dots, float))             # more points where the sheet bends in two directions
        s.seeds = np.concatenate(seeds) if seeds else np.zeros((0, 2)); s.bands = [(np.asarray(q[0], float), np.asarray(q[1], float)) for q in strips]; s.loops = loops; s.W = Plate(np.concatenate(pts), smooth, kernel); s.rows = rows; s.gap, s.ang = gap, ang

    def z(s, q): w = s.W(q); return w if s.base is None else s.base(q) + s.side * w

    def nrm(s, q, h=2e-4): q = np.asarray(q, float).reshape(-1, 2); g = np.stack([(s.z(q + d) - s.z(q - d)) / (2 * h) for d in np.eye(2) * h], -1); return unit(np.c_[-g, np.ones(len(q))]) * s.side

    def pieces(s, seeds=None):
        """The mesh in pieces with uvs in metres: [(Geo, 'rim')] with u along the outline and v along the profile, and (Geo, 'side') with u, v = x, y."""
        out = []; bord = {}
        for c in [c for k, c in s.parts if k == 'rim'] + s.holes:
            P, T = (q[:, s.pick] for q in s.rows[id(c)]); P = P.copy(); n = len(c.P); NP = len(s.pick); XY = c.P[:, None] + c.N[:, None] * P[..., :1]; P[:, -1, 1] = s.W(XY[:, -1]); Z = P[..., 1]
            if s.base is not None: Z = s.base(XY.reshape(-1, 2)).reshape(n, NP) + s.side * Z
            X = np.concatenate([XY, Z[..., None]], -1); Ts = along(X, c.s, c.closed, c.len); Tp = np.concatenate([c.N[:, None] * T[..., :1], T[..., 1:] * s.side], -1)
            if s.base is not None: b = np.stack([(s.base(XY.reshape(-1, 2) + d) - s.base(XY.reshape(-1, 2) - d)).reshape(n, NP) / 4e-4 for d in np.eye(2) * 2e-4], -1); Tp[..., 2] += (Tp[..., :2] * b).sum(-1)
            N = unit(np.cross(Ts, Tp)); want = np.concatenate([-c.N[:, None] * T[..., 1:], T[..., :1] * s.side], -1); N *= np.sign((N * want).sum(-1, keepdims=True) + 1e-12); N[:, -1] = s.nrm(XY[:, -1])
            if s.base is None: mid = X[:, 0, 2] < 1e-6; N[mid, 0, 2] = 0; N[:, 0] = unit(N[:, 0])
            m = n + 1 if c.closed else n; w = np.arange(m) % n; X, N = X[w], N[w]; U = np.r_[c.s, c.len] if c.closed else c.s; q = np.c_[np.zeros(m), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), 1)]; UV = np.stack([np.repeat(U[:, None], NP, 1), q], -1).reshape(-1, 2); step = max(1, int(np.ceil((m - 1) / np.ceil(U[-1] / .62)))) if U[-1] > .75 else m
            for a0 in range(0, m - 1, step):                                # long outlines go in lengths of about 60 cm, so that they fit the picture
                i = np.arange(a0, min(m - 1, a0 + step)); I, J = [q_.ravel() for q_ in np.meshgrid(i, np.arange(NP - 1), indexing='ij')]; f = lambda a, b: a * NP + b; a, b, d, e = f(I, J), f(I + 1, J), f(I + 1, J + 1), f(I, J + 1); V = X.reshape(-1, 3)
                alt = np.linalg.norm(V[a] - V[d], axis=1) > np.linalg.norm(V[b] - V[e], axis=1) + 1e-9; F = np.concatenate([np.where(alt[:, None], np.stack([a, b, e], 1), np.stack([a, b, d], 1)), np.where(alt[:, None], np.stack([b, d, e], 1), np.stack([a, d, e], 1))]); NV = N.reshape(-1, 3); fn, ar = face_normals(V, F)
                F = F[ar > 1e-12]; fn = fn[ar > 1e-12]; flip = (fn * NV[F].mean(1)).sum(1) < 0; F[flip] = F[flip][:, ::-1]; use, inv = np.unique(F, return_inverse=True); F2 = inv.reshape(-1, 3); out.append((Geo(V[use], F2, NV[F], UV[F]), 'rim'))
            bord[id(c)] = XY[:, -1]
        outer = np.concatenate([bord[id(c)] if k == 'rim' else np.asarray(c, float) for k, c in s.parts]); keep = np.linalg.norm(outer - np.roll(outer, 1, 0), axis=1) > 1e-6; outer = outer[keep]; V, F = fill([outer] + [bord[id(c)] for c in s.holes], s.gap, s.ang, s.seeds if seeds is None else seeds, s.bands); N = s.nrm(V); V3 = np.c_[V, s.z(V)]
        if s.side < 0: F = F[:, ::-1]
        out.append((Geo(V3, F, N[F], V[F]), 'side')); return out

    def build(s): return cat([g for g, _ in s.pieces()])


# ======================================================================================================================
# Tubes from rounded rectangles
# ======================================================================================================================
def rrect(top, bot, wt, wb, rt, rb, ct=0.0, cb=0.0, cs=0.0, k=3):
    """Section of a tube, points (m, 2) as (up, side) and unit normals, counter-clockwise from the middle of the top. top / bot: height above and below the axis,
    wt / wb: half width at the upper / lower corner, rt / rb corner radii, ct / cb / cs: how much top, bottom and sides bulge. Same number of points for all values."""
    A, Bt = np.array([top - ct, wt]), np.array([-(bot - cb), wb]); P, N = [], []
    def corner(c, d0, d1, r):                                               # arc between two directions of travel
        th = math.acos(np.clip(d0 @ d1, -1, 1)); q = r * math.tan(th / 2); p0, p1 = c - d0 * q, c + d1 * q; a0, a1 = math.atan2(d0[1], d0[0]), math.atan2(d1[1], d1[0]); a1 = a0 + ((a1 - a0 + math.pi) % (2 * math.pi) - math.pi); o = p0 + np.array([-d0[1], d0[0]]) * r * np.sign(a1 - a0)
        for t in np.linspace(0, 1, k + 1): a = a0 + (a1 - a0) * t; n = np.array([math.sin(a), -math.cos(a)]) * np.sign(a1 - a0); P.append(o + n * r); N.append(n)
    half = []; e = unit(Bt - A)
    d_top = unit(np.array([-2 * ct, wt])); d_bot = unit(np.array([-2 * cb, -wb])); s0, s1 = (unit(e + np.array([-e[1], e[0]]) * x) for x in (4 * cs / max(1e-6, np.linalg.norm(Bt - A)), -4 * cs / max(1e-6, np.linalg.norm(Bt - A))))
    P.append(np.array([top, 0.0])); N.append(np.array([1.0, 0])); corner(A, d_top, s0, rt); m = (A + Bt) / 2 + np.array([-e[1], e[0]]) * cs * (1 if (np.array([-e[1], e[0]]) @ np.array([0, 1])) > 0 else -1); nm = np.array([-e[1], e[0]]); nm = nm if nm[1] > 0 else -nm; P.append(m); N.append(nm); corner(Bt, s1, d_bot, rb); P.append(np.array([-bot, 0.0])); N.append(np.array([-1.0, 0]))
    P, N = np.array(P), np.array(N); N *= np.where((N * (P - P.mean(0) * [1, 0])).sum(1, keepdims=True) < 0, -1, 1); return np.vstack([P, P[-2:0:-1] * [1, -1]]), np.vstack([N, N[-2:0:-1] * [1, -1]])


class Tube:
    """A lofted tube: rows (x, y, z, section). path up vector: in the side view square to the axis. n: steps from row to row, one number or one for every gap."""

    def __init__(s, rows, n=4, lat=(0, 0, 1.0), k=3):
        C = np.array([r[:3] for r in rows], float); sec = np.array([r[3] for r in rows], float); m = len(C); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; from scipy.interpolate import PchipInterpolator, CubicSpline
        u = np.concatenate([np.linspace(a, b, q, endpoint=False) for a, b, q in zip(t[:-1], t[1:], [n] * (m - 1) if np.isscalar(n) else n)] + [[t[-1]]]); f = CubicSpline(t, C) if m > 2 else (lambda x, d=0: C[0] + (C[1] - C[0]) * (x / t[-1])[:, None] if not d else np.tile((C[1] - C[0]) / t[-1], (len(x), 1))); X = f(u); T = unit(f(u, 1)); S = PchipInterpolator(t, sec)(u); lat = np.asarray(lat, float); b = unit(lat - T * (T @ lat)[:, None]); up = np.cross(b, T); up *= np.sign(up[:, 1:2] + 1e-9) if abs(T[len(T) // 2, 1]) < .95 else 1
        R = [rrect(*q, k=k) for q in S]; s.X, s.T, s.up, s.b, s.u, s.S = X, T, up, b, u, S; P2 = np.array([r[0] for r in R]); N2 = np.array([r[1] for r in R]); s.P = X[:, None] + up[:, None] * P2[..., :1] + b[:, None] * P2[..., 1:]; d = along(s.P, u, False, u[-1]); tp = up[:, None] * -N2[..., 1:] + b[:, None] * N2[..., :1]; N = unit(np.cross(d, tp)); want = up[:, None] * N2[..., :1] + b[:, None] * N2[..., 1:]; s.N = N * np.sign((N * want).sum(-1, keepdims=True))

    def geo(s, caps=(False, False)):
        n, m = s.P.shape[:2]; I, J = [q.ravel() for q in np.meshgrid(np.arange(n - 1), np.arange(m), indexing='ij')]; f = lambda i, j: i * m + j % m; a, b, c, d = f(I, J), f(I + 1, J), f(I + 1, J + 1), f(I, J + 1); F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]); V, N = s.P.reshape(-1, 3), s.N.reshape(-1, 3); fn, _ = face_normals(V, F)
        fl = (fn * N[F].mean(1)).sum(1) < 0; F[fl] = F[fl][:, ::-1]; out = [Geo(V, F, N[F])]
        for i, on, sg in ((0, caps[0], -1), (-1, caps[1], 1)):
            if on: V2 = np.vstack([s.P[i], s.P[i].mean(0)]); F2 = np.array([(j, (j + 1) % m, m) for j in range(m)]); q, _ = face_normals(V2, F2); F2 = F2 if (q.mean(0) @ s.T[i]) * sg > 0 else F2[:, ::-1]; out.append(Geo(V2, F2, np.tile(s.T[i] * sg, (m, 3, 1))))
        return cat(out)


# ======================================================================================================================
# Meeting curves, weld beads, coves
# ======================================================================================================================
class Solid:
    """Triangle soup with rays and nearest points."""

    def __init__(s, *gs):
        from mathutils.bvhtree import BVHTree
        g = cat([Geo(q.V, q.F, np.zeros((len(q.F), 3, 3))) for q in gs]); s.g = g; s.t = BVHTree.FromPolygons(g.V.tolist(), g.F.tolist(), all_triangles=True)

    def near(s, p): from mathutils import Vector; r = [s.t.find_nearest(Vector(q)) for q in np.asarray(p, float).tolist()]; return np.array([tuple(q[0]) for q in r]), np.array([tuple(q[1]) for q in r])

    def ray(s, o, d, far=1.0):
        from mathutils import Vector
        r = [s.t.ray_cast(Vector(a), Vector(b), far) for a, b in zip(np.asarray(o, float).tolist(), np.asarray(d, float).tolist())]; return np.array([tuple(q[0]) if q[0] is not None else (np.nan,) * 3 for q in r]), np.array([q[3] if q[0] is not None else np.nan for q in r])


def meet(tube, solid, end=1, fine=3, reach=.12):
    """Closed curve where a Tube, coming from its middle, runs into a Solid at its end (1) or start (0). Returns points, unit directions back along the tube and normals of the tube."""
    P, N, X = tube.P, tube.N, tube.u; n, m = P.shape[:2]; order = np.arange(n) if end else np.arange(n)[::-1]; out, nn, tt = [], [], []; from scipy.interpolate import interp1d
    jj = np.arange(m * fine) / fine; lines = []
    for q in (P, N): w = np.concatenate([q, q[:, :1]], 1); lines.append(interp1d(np.arange(m + 1), w, axis=1)(jj)[order])
    L, M = lines
    for k in range(L.shape[1]):                                              # along every line of the tube: the last way in from outside
        l = L[:, k]; seg = np.linalg.norm(np.diff(l, axis=0), axis=1); s_ = np.r_[0, np.cumsum(seg)]; back = s_[-1] - reach; best = None
        i0 = max(0, int(np.searchsorted(s_, back)) - 1)
        for i in range(i0, len(l) - 1):
            d = l[i + 1] - l[i]; L_ = np.linalg.norm(d)
            if L_ < 1e-9: continue
            h, dist = solid.ray([l[i]], [d / L_], L_ + 1e-6)
            if not np.isnan(dist[0]): best = (h[0], unit(M[i, k] + (M[i + 1, k] - M[i, k]) * dist[0] / L_), -d / L_); break
        if best is None: out.append((np.nan,) * 3); nn.append((np.nan,) * 3); tt.append((np.nan,) * 3)
        else: out.append(best[0]); nn.append(best[1]); tt.append(best[2])
    out, nn, tt = np.array(out), np.array(nn), np.array(tt); ok = ~np.isnan(out[:, 0]); return out[ok], tt[ok], nn[ok]


def resample(P, step, closed=True, extra=()):
    Q = np.vstack([P, P[:1]]) if closed else P; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; n = max(6, int(round(s[-1] / step))); u = np.linspace(0, s[-1], n, endpoint=not closed); return [np.stack([np.interp(u, s, (np.vstack([A, A[:1]]) if closed else A)[:, i]) for i in range(A.shape[1])], 1) for A in (P, *extra)], s[-1]


def bead(P, tb, nt, solid, w=.0052, h=.0013, pitch=.0041, closed=True, seg=4, lean=.0016, wb=None, phase=0.0):
    """Weld along the curve P: tb direction back along the tube, nt its normal, solid: what it is welded to. A row of overlapping scales, each a crescent;
    the normals model the scales, so one row of faces per scale is enough. w: leg on the tube, wb: on the other part, h: how high it stands."""
    wb = wb or w; (P, tb, nt), L = resample(P, pitch, closed, (tb, nt)); tb, nt = unit(tb), unit(nt); n = len(P); T = along(P, np.arange(n) * L / n if closed else np.linspace(0, L, n), closed, L); T = unit(T); a = P + tb * w; a = a - nt * .0004
    side = unit(np.cross(T, nt)); q, qn = solid.near(P - tb * wb * .2 + nt * .001); out = unit(nt - tb * (nt * tb).sum(1, keepdims=True)); e = unit(out - qn * (out * qn).sum(1, keepdims=True)); b, bn = solid.near(P + e * wb); b = b - bn * .0004; rows, nrm = [], []
    for j in range(seg + 1):
        t = j / seg; m = a * (1 - t) + b * t; o = unit(nt * (1 - t) + bn * t); H = h * 4 * t * (1 - t); c = P * .0 + m + o * (H + .30 * np.linalg.norm(m - P, axis=1, keepdims=True) * 0); lx = lean * 4 * t * (1 - t); rows.append(c + T * lx); nrm.append(unit(o + (b - a) / (np.linalg.norm(b - a, axis=1, keepdims=True)) * (2 * t - 1) * 1.15))
    X = np.stack(rows, 1); N = np.stack(nrm, 1); idx = np.arange(n if closed else n - 1); F, NN = [], []; k = .62; V = X.reshape(-1, 3); f = lambda i, j: (i % n) * (seg + 1) + j
    for i in idx:
        i1 = (i + 1) % n
        for j in range(seg):
            c = f(i, j), f(i1, j), f(i1, j + 1), f(i, j + 1); w0, w1 = 4 * (j / seg) * (1 - j / seg), 4 * ((j + 1) / seg) * (1 - (j + 1) / seg); ns = [unit(N[i, j] - T[i] * k * (.35 + .65 * w0)), unit(N[i1, j] + T[i1] * k * (.35 + .65 * w0)), unit(N[i1, j + 1] + T[i1] * k * (.35 + .65 * w1)), unit(N[i, j + 1] - T[i] * k * (.35 + .65 * w1))]; F += [(c[0], c[1], c[2]), (c[0], c[2], c[3])]; NN += [(ns[0], ns[1], ns[2]), (ns[0], ns[2], ns[3])]
    F, NN = np.array(F), np.array(NN); fn, _ = face_normals(V, F); mean = N.reshape(-1, 3)[F].mean(1); fl = (fn * mean).sum(1) < 0; F[fl] = F[fl][:, ::-1]; NN[fl] = NN[fl][:, ::-1]; C = np.ones((n, seg + 1, 3)); C[:, [0, -1]] = .55; return Geo(V, F, NN, None, C.reshape(-1, 3))


def cove(P, tb, nt, solid, w=.007, wb=None, step=.006, closed=True, seg=4, dip=.55):
    """Hollow fillet in place of a weld: carbon and forged parts run into each other."""
    wb = wb or w; (P, tb, nt), L = resample(P, step, closed, (tb, nt)); tb, nt = unit(tb), unit(nt); n = len(P); a = P + tb * w - nt * .0002; q, qn = solid.near(P); out = unit(nt - tb * (nt * tb).sum(1, keepdims=True)); e = unit(out - qn * (out * qn).sum(1, keepdims=True)); b, bn = solid.near(P + e * wb); b = b - bn * .0002; rows, nrm = [], []; c = P + (a + b - 2 * P) * .10 * 0
    for j in range(seg + 1): t = j / seg; rows.append((1 - t) ** 2 * a + 2 * t * (1 - t) * (c * dip + (a + b) / 2 * (1 - dip)) + t * t * b); nrm.append(unit(nt * (1 - t) + bn * t))
    X, N = np.stack(rows, 1), np.stack(nrm, 1); V = X.reshape(-1, 3); m = seg + 1; I, J = [q.ravel() for q in np.meshgrid(np.arange(n if closed else n - 1), np.arange(seg), indexing='ij')]; f = lambda i, j: (i % n) * m + j; a, b, c, d = f(I, J), f(I + 1, J), f(I + 1, J + 1), f(I, J + 1); F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]); NV = N.reshape(-1, 3); fn, _ = face_normals(V, F); fl = (fn * NV[F].mean(1)).sum(1) < 0; F[fl] = F[fl][:, ::-1]; return Geo(V, F, NV[F])


# ======================================================================================================================
# Milled parts
# ======================================================================================================================
def nrm2(P, ang=35.0):
    """Normals of a closed polygon (counter-clockwise, outwards) at both ends of every edge i -> i+1: (n, 2, 2). Corners sharper than ang stay sharp."""
    e = np.roll(P, -1, 0) - P; n = unit(np.stack([e[:, 1], -e[:, 0]], 1)); p = np.roll(n, 1, 0); c = math.cos(math.radians(ang)); k = (n * p).sum(1) > c; a = np.where(k[:, None], unit(n + p), n); q = np.roll(n, -1, 0); k = (n * q).sum(1) > c; b = np.where(k[:, None], unit(n + q), n); return np.stack([a, b], 1)


def inset(P, d):
    """Polygon moved inwards by d (outwards if negative), corners mitred."""
    e = np.roll(P, -1, 0) - P; n = unit(np.stack([-e[:, 1], e[:, 0]], 1)); p = np.roll(n, 1, 0); m = n + p; return P + m * (d / np.maximum(.35, (m * n).sum(1)))[:, None]


def wall(P, z0, Q, z1, ang=35.0, inward=False):
    """Band between polygon P at z0 and polygon Q at z1 (same points); faces outwards, or into the hole."""
    n = len(P); N2 = nrm2(P, ang); j = (np.arange(n) + 1) % n; w = np.linalg.norm(Q - P, axis=1).mean() * np.sign(((Q - P) * -N2[:, 0]).sum(1).mean()); dz = z1 - z0; t = math.atan2(w * np.sign(dz), abs(dz)); f = lambda a: np.concatenate([a * math.cos(t), np.full((len(a), 1), math.sin(t) * 1.0)], 1); V = np.concatenate([np.c_[P, np.full(n, z0)], np.c_[Q, np.full(n, z1)]]); i = np.arange(n)
    F = np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]); a, b = f(N2[:, 0]), f(N2[:, 1]); N = np.concatenate([np.stack([a, b, b], 1), np.stack([a, b, a], 1)])
    if dz < 0: F = F[:, ::-1]; N = N[:, ::-1]
    if inward: F = F[:, ::-1]; N = -N[:, ::-1]; N[..., 2] *= -1
    return Geo(V, F, N)


def flat(loops, z, up=1, gap=None):
    """Flat face at height z: loops[0] minus the others. gap: with points inside, that far apart, so that the baked shade has something to stand on."""
    if gap: V, F = fill([ccw(q) for q in loops], gap); return Geo(np.c_[V, np.full(len(V), z)], F if up > 0 else F[:, ::-1], np.tile([0, 0, float(up)], (len(F), 3, 1)))
    from mathutils.geometry import delaunay_2d_cdt
    from mathutils import Vector
    b = np.concatenate(loops); E, o = [], 0
    for l in loops: k = len(l); E += [(o + i, o + (i + 1) % k) for i in range(k)]; o += k
    K = 100.0; vs, _, fs, _, _, _ = delaunay_2d_cdt([Vector(p) for p in (b * K).tolist()], E, [], 0, 1e-7); P = np.array([tuple(v) for v in vs]) / K; F = np.array(fs, int); m = P[F].mean(1); ok = inside(loops[0], m)
    for l in loops[1:]: ok &= ~inside(l, m)
    F = F[ok]; a = P[F]; ar = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]); F = np.where((ar * up < 0)[:, None], F[:, ::-1], F); return Geo(np.c_[P, np.full(len(P), z)], F, np.tile([0, 0, float(up)], (len(F), 3, 1)))


def ccw(P): P = np.asarray(P, float); q = np.roll(P, -1, 0); return P if (P[:, 0] * q[:, 1] - q[:, 0] * P[:, 1]).sum() > 0 else P[::-1]


def milled(out, z0, z1, cham=.0009, holes=(), pockets=(), back=True, hc=.0004, back_pockets=(), cut=None, gap=None):
    """Plate cut from solid: outline and through holes with a flat chamfer, pockets (polygon, depth) with walls, a small chamfer and a floor on the outer face (z1), back_pockets on the other.
    cut: (colour, colour of the chamfers), so that the edges look freshly cut."""
    if cut: a, b = cut_apart(milled(out, z0, z1, cham, holes, pockets, back, hc, back_pockets, gap=gap)); return cat([a.tint(cut[0]), b.tint(cut[1])])
    out = ccw(out); g = [wall(out, z0 + cham, out, z1 - cham), wall(out, z1 - cham, inset(out, cham), z1), wall(out, z0 + cham, inset(out, cham), z0) if back else EMPTY()]; top, bot = [inset(out, cham)], [inset(out, cham)]
    for h in holes: h = ccw(h); H = inset(h, -hc); g += [wall(h, z0 + hc, h, z1 - hc, inward=True), wall(h, z1 - hc, H, z1, inward=True), wall(h, z0 + hc, H, z0, inward=True)]; top.append(H); bot.append(H)
    for z, sg, ps, lst in ((z1, 1, pockets, top), (z0, -1, back_pockets, bot)):
        for p, d in ps: p = ccw(p); H = inset(p, -hc); lst.append(H); g += [wall(p, z - sg * d, p, z - sg * hc, inward=True), wall(p, z - sg * hc, H, z, inward=True), flat([p], z - sg * d, sg)]
    g.append(flat(top, z1, 1, gap))
    if back: g.append(flat(bot, z0, -1))
    return cat(g)


def pick_tris(g, k):
    """Only the triangles k (mask) of a piece without uvs."""
    v, f = np.unique(g.F[k], return_inverse=True); return Geo(g.V[v], f.reshape(-1, 3), g.N[k])


def cut_apart(g):
    """A milled piece without its chamfers, and the chamfers alone (for another colour or material)."""
    z = np.abs(g.N[..., 2]); k = (z[:, 0] > .3) & (z[:, 0] < .95) & (np.ptp(z, axis=1) < 1e-6); return pick_tris(g, ~k), pick_tris(g, k)


def blob(parts, tol=.0004, grow=0.0):
    """Outline of a smooth union in the plane. parts: fields f(x, y) as from circ2, cap2, poly2 or (field, blend)."""
    p = [q if i or not isinstance(q, tuple) else q[0] for i, q in enumerate(parts)]; f = U2(*p) if len(p) > 1 else p[0]; g = (lambda x, y: f(x, y) - grow) if grow else f; return ccw(outline(g, *parts_box(g), tol=tol))


def parts_box(f):
    """Bounds of a field f(x, y) < 0, found on a coarse grid."""
    x, y = np.meshgrid(np.arange(-.6, .62, .002), np.arange(-.12, .72, .002)); k = f(x.ravel(), y.ravel()).reshape(x.shape) < .001; return (x[k].min() - .004, y[k].min() - .004), (x[k].max() + .004, y[k].max() + .004)


def zipper(A, B, a, b, NA, NB):
    """Triangles between two polylines with different points; a, b: rising parameters that say who faces whom."""
    i = j = 0; F = []; na = len(A)
    while i < len(A) - 1 or j < len(B) - 1:
        if j == len(B) - 1 or (i < len(A) - 1 and a[i + 1] <= b[j + 1]): F.append((i, i + 1, na + j)); i += 1
        else: F.append((i, na + j + 1, na + j)); j += 1
    V, N = np.vstack([A, B]), np.vstack([NA, NB]); F = np.array(F); fn, ar = face_normals(V, F); F, fn = F[ar > 1e-13], fn[ar > 1e-13]; k = (fn * N[F].mean(1)).sum(1) < 0; F[k] = F[k][:, ::-1]; return Geo(V, F, N[F])


# ======================================================================================================================
# Letters. Logos are polygons, small print is a font of strokes
# ======================================================================================================================
WIDE = {  # wide and technical: straight cuts, no crossbar in the A, one floating bar instead (second list)
    'Y': (1.46, [[(0, 1), (.37, 1), (.73, .60), (1.09, 1), (1.46, 1), (.885, .355), (.885, 0), (.575, 0), (.575, .355)]], []),
    'A': (1.52, [[(0, 0), (.555, 1), (.965, 1), (1.52, 0), (1.165, 0), (.760, .735), (.355, 0)]], [[(.565, 0), (.665, .185), (.855, .185), (.955, 0)]]),
    'M': (1.66, [[(0, 0), (0, 1), (.335, 1), (.83, .435), (1.325, 1), (1.66, 1), (1.66, 0), (1.35, 0), (1.35, .565), (.965, .125), (.695, .125), (.31, .565), (.31, 0)]], []),
    'N': (1.44, [[(0, 0), (0, 1), (.335, 1), (1.13, .39), (1.13, 1), (1.44, 1), (1.44, 0), (1.105, 0), (.31, .61), (.31, 0)]], []),
}


def _st(w, *cuts): return w, cuts


STROKES = {  # box 4 x 6, strokes as polylines
    'A': (4.2, [[(0, 0), (2, 6), (2.2, 6), (4.2, 0)], [(.75, 2.1), (3.45, 2.1)]]), 'B': (4, [[(0, 0), (0, 6), (3.2, 6), (3.8, 5.4), (3.8, 3.7), (3.2, 3.1), (0, 3.1)], [(3.2, 3.1), (4, 2.4), (4, .7), (3.3, 0), (0, 0)]]), 'C': (4, [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1)]]), 'Ç': (4, [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1)], [(2, 0), (2, -1.3), (1.2, -1.5)]]),
    'D': (4, [[(0, 0), (0, 6), (2.8, 6), (4, 4.8), (4, 1.2), (2.8, 0), (0, 0)]]), 'E': (3.7, [[(3.7, 6), (0, 6), (0, 0), (3.7, 0)], [(0, 3.1), (3.1, 3.1)]]), 'F': (3.6, [[(3.6, 6), (0, 6), (0, 0)], [(0, 3), (3, 3)]]), 'G': (4, [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.9), (2.2, 2.9)]]), 'Ğ': (4, [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.9), (2.2, 2.9)], [(1, 7.9), (1.6, 7.2), (2.4, 7.2), (3, 7.9)]]),
    'H': (4, [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]]), 'I': (.4, [[(.2, 0), (.2, 6)]]), 'İ': (.4, [[(.2, 0), (.2, 6)], [(.2, 7.5), (.2, 7.6)]]), 'J': (3.4, [[(3.4, 6), (3.4, 1), (2.4, 0), (1, 0), (0, 1)]]), 'K': (4, [[(0, 0), (0, 6)], [(4, 6), (.9, 3), (4, 0)]]), 'L': (3.5, [[(0, 6), (0, 0), (3.5, 0)]]), 'M': (4.8, [[(0, 0), (0, 6), (2.4, 2.8), (4.8, 6), (4.8, 0)]]), 'N': (4, [[(0, 0), (0, 6), (4, 0), (4, 6)]]),
    'O': (4, [[(1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 1), (3, 0), (1, 0)]]), 'Ö': (4, [[(1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 1), (3, 0), (1, 0)], [(1.2, 7.5), (1.2, 7.6)], [(2.8, 7.5), (2.8, 7.6)]]), 'P': (4, [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 3.6), (3, 2.6), (0, 2.6)]]), 'R': (4, [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 3.8), (3, 2.8), (0, 2.8)], [(2.2, 2.8), (4, 0)]]), 'S': (4, [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 4), (1, 3.1), (3, 2.9), (4, 2), (4, 1), (3, 0), (1, 0), (0, 1)]]),
    'Ş': (4, [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 4), (1, 3.1), (3, 2.9), (4, 2), (4, 1), (3, 0), (1, 0), (0, 1)], [(2, 0), (2, -1.3), (1.2, -1.5)]]), 'T': (4, [[(0, 6), (4, 6)], [(2, 6), (2, 0)]]), 'U': (4, [[(0, 6), (0, 1), (1, 0), (3, 0), (4, 1), (4, 6)]]), 'Ü': (4, [[(0, 6), (0, 1), (1, 0), (3, 0), (4, 1), (4, 6)], [(1.2, 7.5), (1.2, 7.6)], [(2.8, 7.5), (2.8, 7.6)]]), 'V': (4.2, [[(0, 6), (2.1, 0), (4.2, 6)]]), 'X': (4, [[(0, 0), (4, 6)], [(0, 6), (4, 0)]]), 'Y': (4.2, [[(0, 6), (2.1, 3), (4.2, 6)], [(2.1, 3), (2.1, 0)]]), 'Z': (4, [[(0, 6), (4, 6), (0, 0), (4, 0)]]),
    '0': (4, [[(1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 1), (3, 0), (1, 0)]]), '1': (1.6, [[(0, 4.8), (1.4, 6), (1.4, 0)]]), '2': (4, [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 3.9), (0, .4), (0, 0), (4, 0)]]), '3': (4, [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3.1), (1.6, 3.1)], [(3, 3.1), (4, 2.2), (4, 1), (3, 0), (1, 0), (0, 1)]]), '4': (4, [[(3, 0), (3, 6), (0, 2), (0, 1.6), (4, 1.6)]]), '5': (4, [[(3.8, 6), (0, 6), (0, 3.4), (3, 3.4), (4, 2.5), (4, 1), (3, 0), (1, 0), (0, .9)]]), '6': (4, [[(3.6, 6), (1.2, 6), (0, 4.6), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.4), (3, 3.4), (0, 3.4)]]), '7': (4, [[(0, 6), (4, 6), (1.6, 0)]]), '8': (4, [[(1, 3.1), (.2, 4), (.2, 5.2), (1, 6), (3, 6), (3.8, 5.2), (3.8, 4), (3, 3.1), (1, 3.1), (0, 2.2), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.2), (3, 3.1)]]), '9': (4, [[(.4, 0), (2.8, 0), (4, 1.4), (4, 5), (3, 6), (1, 6), (0, 5), (0, 3.6), (1, 2.6), (4, 2.6)]]),
    ' ': (2.4, []), '-': (2.6, [[(0, 3), (2.6, 3)]]), '.': (.4, [[(.2, 0), (.2, .1)]]), '/': (2.8, [[(0, -.6), (2.8, 6.6)]]), '+': (3.2, [[(0, 3), (3.2, 3)], [(1.6, 1.4), (1.6, 4.6)]]), 'x': (2.6, [[(0, .6), (2.6, 3.8)], [(0, 3.8), (2.6, .6)]]), '|': (.4, [[(.2, -1), (.2, 7)]]),
}


def logo(text, font=WIDE, h=1.0, gap=.17, sx=1.0, slant=0.0, kern={'YA': -.42, 'AY': -.42, 'AM': -.05, 'MA': -.05, 'AN': -.05}):
    """Polygons of a word in a font of polygons -> (letters, extras, width). Starts at 0, stands on 0, h high."""
    P, E, x = [], [], 0.0
    for i, c in enumerate(text):
        w, a, b = font[c]; f = lambda q: np.stack([((np.array(q)[:, 0] + x) * sx + np.array(q)[:, 1] * slant) * h, np.array(q)[:, 1] * h], 1); P += [f(q) for q in a]; E += [f(q) for q in b]; x += w + gap + kern.get(text[i:i + 2], 0)
    return P, E, (x - gap) * sx * h


def strokes(text, h=1.0, gap=1.45, sx=1.0, slant=0.0):
    """Small print as line pieces (n, 4) -> (segments, width); h = height of a capital."""
    S, x, k = [], 0.0, h / 6
    for c in text:
        w, ps = STROKES[c]
        for p in ps: q = np.array(p, float); q = np.stack([((q[:, 0] + x) * sx + q[:, 1] * slant) * k, q[:, 1] * k], 1); S += [np.r_[a, b] for a, b in zip(q[:-1], q[1:])]
        x += w + gap
    return np.array(S), (x - gap) * sx * k


try: from numba import njit, prange
except ImportError: njit = lambda *a, **k: (lambda f: f) if not (a and callable(a[0])) else a[0]; prange = range


@njit(cache=True, parallel=True)
def _poly_sd(x, y, P, st):
    """Signed distance (inside negative, even-odd) from points to polygons P[st[i]:st[i+1]]."""
    out = np.empty(len(x), np.float32)
    for i in prange(len(x)):
        d, c = 1e9, False
        for k in range(len(st) - 1):
            a, b = st[k], st[k + 1]; j = b - 1
            for q in range(a, b):
                ex, ey = P[j, 0] - P[q, 0], P[j, 1] - P[q, 1]; wx, wy = x[i] - P[q, 0], y[i] - P[q, 1]; L = ex * ex + ey * ey; t = 0.0 if L < 1e-18 else min(1.0, max(0.0, (wx * ex + wy * ey) / L)); dx, dy = wx - ex * t, wy - ey * t; d = min(d, dx * dx + dy * dy)
                if (P[q, 1] > y[i]) != (P[j, 1] > y[i]) and x[i] < ex * (y[i] - P[q, 1]) / ey + P[q, 0]: c = not c
                j = q
        out[i] = -math.sqrt(d) if c else math.sqrt(d)
    return out


@njit(cache=True, parallel=True)
def _seg_d(x, y, S):
    out = np.empty(len(x), np.float32)
    for i in prange(len(x)):
        d = 1e9
        for k in range(len(S)):
            ex, ey = S[k, 2] - S[k, 0], S[k, 3] - S[k, 1]; wx, wy = x[i] - S[k, 0], y[i] - S[k, 1]; L = ex * ex + ey * ey; t = 0.0 if L < 1e-18 else min(1.0, max(0.0, (wx * ex + wy * ey) / L)); dx, dy = wx - ex * t, wy - ey * t; d = min(d, dx * dx + dy * dy)
        out[i] = math.sqrt(d)
    return out


@njit(cache=True)
def _raster(UV, X, size, tol, out, best, lab, k):
    """True position of the surface at every texel; triangles reach tol texels over their edges."""
    for t in range(len(UV)):
        ax, ay, bx, by, cx, cy = UV[t, 0, 0], UV[t, 0, 1], UV[t, 1, 0], UV[t, 1, 1], UV[t, 2, 0], UV[t, 2, 1]; e1x, e1y, e2x, e2y = bx - ax, by - ay, cx - ax, cy - ay; det = e1x * e2y - e1y * e2x
        if abs(det) < 1e-6: continue
        l0, l1, l2 = math.hypot(cx - bx, cy - by), math.hypot(e2x, e2y), math.hypot(e1x, e1y); a = abs(det); x0, x1 = max(0, int(math.floor(min(ax, bx, cx) - tol))), min(size - 1, int(math.ceil(max(ax, bx, cx) + tol))); y0, y1 = max(0, int(math.floor(min(ay, by, cy) - tol))), min(size - 1, int(math.ceil(max(ay, by, cy) + tol)))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                gx, gy = x - ax, y - ay; b1 = (gx * e2y - gy * e2x) / det; b2 = (gy * e1x - gx * e1y) / det; b0 = 1 - b1 - b2; sc = min(b0 * a / l0, b1 * a / l1, b2 * a / l2)
                if sc < -tol: continue
                sc = min(sc, 0.0)
                if sc > best[y, x]:
                    best[y, x] = sc; lab[y, x] = k
                    for q in range(3): out[y, x, q] = b0 * X[t, 0, q] + b1 * X[t, 1, q] + b2 * X[t, 2, q]


class Ink:
    """What a design draws on: texels with their true positions. M (n,3) is the mask: black colour 0, red 1, green 2, blue 3."""

    def __init__(s, P, px): s.P, s.px, s.M = P, px, np.zeros((len(P), 3), np.float32); s.x, s.y, s.z = P.T

    def put(s, k, d, where=None):
        """Colour k where the signed distance d (metres) is negative, with a soft edge of one texel."""
        a = np.clip(.5 - d / s.px, 0, 1).astype(np.float32); a = a if where is None else a * where; M = s.M; M *= (1 - a)[:, None]
        if k: M[:, k - 1] += a

    def poly(s, u, v, polys):
        """Signed distance to polygons in the coordinates u, v."""
        P = np.concatenate([np.asarray(p, float) for p in polys]); st = np.r_[0, np.cumsum([len(p) for p in polys])].astype(np.int64); lo, hi = P.min(0) - 3 * s.px, P.max(0) + 3 * s.px; k = (u > lo[0]) & (u < hi[0]) & (v > lo[1]) & (v < hi[1]); d = np.full(len(u), 1.0, np.float32)
        if k.any(): d[k] = _poly_sd(u[k].astype(float), v[k].astype(float), P, st)
        return d

    def text(s, k, u, v, text, h, weight=.16, where=None, sx=1.0, slant=0.0, center=False):
        """Small print, capitals h high, standing on v = 0 from u = 0."""
        S, w = strokes(text, h, sx=sx, slant=slant); u = u + w / 2 if center else u; r = weight * h / 2; m = (u > -h) & (u < w + h) & (v > -h * .6) & (v < h * 1.6); d = np.full(len(u), 1.0, np.float32)
        if m.any(): d[m] = _seg_d(u[m].astype(float), v[m].astype(float), S)
        s.put(k, d - r, where); return w


def maxrects(sizes, W, H):
    """Places rectangles (n,2) into W x H, no turning -> positions or None."""
    free = [(0, 0, W, H)]; pos = [None] * len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: (-max(sizes[i]), -min(sizes[i]))):
        w, h = sizes[i]; best = None
        for fx, fy, fw, fh in free:
            if w <= fw and h <= fh: sc = (min(fw - w, fh - h), max(fw - w, fh - h)); best = (sc, fx, fy) if best is None or sc < best[0] else best
        if best is None: return None
        _, x, y = best; pos[i] = x, y; new = []
        for fx, fy, fw, fh in free:
            if x >= fx + fw or x + w <= fx or y >= fy + fh or y + h <= fy: new.append((fx, fy, fw, fh)); continue
            if x > fx: new.append((fx, fy, x - fx, fh))
            if x + w < fx + fw: new.append((x + w, fy, fx + fw - x - w, fh))
            if y > fy: new.append((fx, fy, fw, y - fy))
            if y + h < fy + fh: new.append((fx, y + h, fw, fy + fh - y - h))
        free = [a for i_, a in enumerate(new) if not any(j != i_ and b[0] <= a[0] and b[1] <= a[1] and b[0] + b[2] >= a[0] + a[2] and b[1] + b[3] >= a[1] + a[3] and (b != a or j < i_) for j, b in enumerate(new))]
    return pos


class Canvas:
    """The paint mask of a frame. add() gives a piece its own field on the picture (uv in metres), solid() points it to a plain swatch. finish(design) packs the
    fields, finds the true position of every texel and lets design(tag, ink) draw. -> {key: Geo}, picture.
    run: so many texels the drawing runs on beyond the edge of a field; the leaner triangles of the ride (src/render/lists.js) take short cuts there."""

    def __init__(s, size=2048, plain=16, pad=3, run=34.0): s.size, s.plain, s.pad, s.run = size, plain, pad, run; s.f, s.flat = [], []

    def add(s, key, g, uv, tag='', dens=1.0, twin=None):
        """twin: a mirrored copy that shares the field."""
        if len(g.F): uv = np.asarray(uv, float); s.f.append([key, g, uv, tag, dens, twin])

    def solid(s, key, g, k=0): s.flat.append((key, g, k))

    def side(s, key, g, lines, tag='', dens=1.0, cut=None):
        """Side face, laid flat along the nearest of the lines {name: (p0, p1)}."""
        c = g.V[g.F].mean(1)[:, :2]; D, n = [], list(lines)
        for a, b in lines.values(): a, b = np.asarray(a, float), np.asarray(b, float); e = b - a; t = np.clip((c - a) @ e / (e @ e), 0, 1); D.append(np.linalg.norm(c - a - t[:, None] * e, axis=1))
        w = np.argmin(np.array(D), 0) if cut is None else cut(c, np.array(D))
        for i, k in enumerate(n):
            m = w == i; a, b = (np.asarray(q, float) for q in lines[k]); d = unit(b - a)
            if m.any(): q = Geo(g.V, g.F[m], g.N[m], None, None if g.C is None else (g.C if g.C.ndim == 2 else g.C[m])); X = q.V[q.F][..., :2] - a; s.add(key, q, np.stack([X @ d, X @ left(d)], -1), (tag, k), dens[k] if isinstance(dens, dict) else dens)

    def finish(s, design):
        n, pad = s.size, s.pad; box = [(uv.reshape(-1, 2).min(0), uv.reshape(-1, 2).max(0)) for _, _, uv, _, _, _ in s.f]; den = np.array([f[4] for f in s.f]); lo, hi, best = 200.0, 9000.0, None
        for _ in range(14):
            D = (lo + hi) / 2; sz = [tuple(np.ceil((b - a) * D * k).astype(int) + 2 * pad + 1) for (a, b), k in zip(box, den)]; p = maxrects(sz, n, n - s.plain) if max(max(q) for q in sz) <= n else None
            if p: lo, best = D, (D, p)
            else: hi = D
        D, pos = best; PM = np.zeros((n, n, 3), np.float32); bs = np.full((n, n), -99, np.float32); lab = np.full((n, n), -1, np.int32); out = {}; M = np.zeros((n, n, 3), np.float32); use = 0
        for i, ((key, g, uv, tag, k, twin), (a, b), (x, y)) in enumerate(zip(s.f, box, pos)):
            T = (uv - a) * D * k; T[..., 0] += x + pad; T[..., 1] = (b[1] - a[1]) * D * k - T[..., 1] + y + pad; _raster(T, g.V[g.F], n, s.run, PM, bs, lab, i); g.UV = (T + .5) / n; out.setdefault(key, []).append(g); use += np.prod((b - a) * D * k)
            if twin is not None: twin.UV = (g.UV if np.array_equal(twin.F[:9], g.F[:9]) else g.UV[:, ::-1]).copy(); out[key].append(twin)      # a mirrored piece counts its corners the other way round
        for i, f in enumerate(s.f):
            m = lab == i
            if m.any(): ink = Ink(PM[m].astype(float), 1 / (D * f[4])); design(f[3], ink); M[m] = ink.M
        for k in range(1, 4): M[n - s.plain:, k * s.plain:(k + 1) * s.plain] = np.eye(3)[k - 1]
        for key, g, k in s.flat: g.UV = np.broadcast_to(np.array([(k + .5) * s.plain / n, 1 - .5 * s.plain / n]), (len(g.F), 3, 2)).copy(); out.setdefault(key, []).append(g)
        def one(gs):                                                        # cat() keeps tints only if all have them
            for g in gs: g.C = np.ones((len(g.V), 3)) if g.C is None else g.C
            return cat(gs)
        log(f'  paint: {len(s.f)} fields, {D / 1000:.2f} px/mm at density 1, {use / n / n * 100:.0f} % of {n} x {n}'); return {k: one(v) for k, v in out.items()}, M


# ======================================================================================================================
# Chain guide: a plate on the shell of the bottom bracket, a skid under the ring, a slider where the chain meets it
# ======================================================================================================================
polar = lambda r, d: (r * math.cos(math.radians(d)), r * math.sin(math.radians(d)))


def skid(arms=((.0790, -38), (.0790, -86), (.0770, 96)), keep=None, z=.0489):
    """Back plate with one arm to every bolt (radius, angle), and the skid. keep: a field the plate stays out of."""
    f = U2(circ2((0, 0), .0320), *[(cap2((0, 0), polar(r, d), .0165 if d < 0 else .0120, .0098 if d < 0 else .0080), .013) for r, d in arms]); g = f if keep is None else (lambda x, y: B.smax(f(x, y), -keep(x, y), 0))
    a = [polar(.0766, d) for d in range(-98, -15, 9)] + [polar(.0800, -14), polar(.0850, -16)] + [polar(.0868, d) for d in range(-21, -100, -11)] + [polar(.0850, -101)]; return cat([plate(outline(g, (-.1, -.1), (.1, .1), tol=.0007), [circle(.0245, 18)], z, z + .0017, 0), plate(np.array(a), [], z - .0014, .0662, .0014, angle=30)])


def slider(circles, back=.0040):
    """A slotted cover with a rail over the chain, `back` metres before it runs onto the ring."""
    a, b = B.chain_path(circles)[-1][1]; d = (b - a) / np.linalg.norm(b - a); n = np.array([-d[1], d[0]]); c = b - d * back; o = lambda x, y: c + d * x + n * y; L = .0125
    face = [o(*q) for q in round_poly([(-L, -.0088), (L, -.0088), (L + .003, 0), (L, .0088), (-L, .0088), (-L - .003, 0)], .0040, 2)]; win = [o(*q) for q in round_poly([(-L * .55, -.0030), (L * .55, -.0030), (L * .55, .0030), (-L * .55, .0030)], .0028, 2)]
    return cat([plate(np.array(face), [np.array(win)], B.ZC + .0052, B.ZC + .0076, .0006), plate(np.array([o(*q) for q in ((-L, .0088), (L, .0088), (L * .82, .0060), (-L * .82, .0060))]), [], B.ZC - .0080, B.ZC + .0058, 0)])


def spacers(at=(55, 175, -65), z=.0506):
    """Three screws hold the back plate, each through a spacer that stands on the shell of the bottom bracket."""
    return cat([g for d in at for g in (lathe([(.0042, .0260), (.0042, z - .0010)], 7, (*polar(.0285, d), 0), angle=60).tint('#4a4c52'), B.bolt_lite((*polar(.0285, d), z), (0, 0, 1), .0037, .0013, 7))])


def skid_bolts(at=(55, 175, -65)): return cat([B.bolt_lite((*polar(.0818, d), .0660), (0, 0, 1), .0036, .0018, 8) for d in (-30, -57, -84)] + [spacers(at)])


# ======================================================================================================================
# Brake hose from the front frame to the swingarm
# ======================================================================================================================
def bow(seen, port, free, r=.0027):
    """It is fixed to the swingarm. Its piece inside the frame lies on the way that the port takes when one sits on the swingarm, so at every travel the hose glides through the port and never leaves it. seen(rear) -> x, y of the port seen from the swingarm; port: where it is at rest; free: points from there to the stay, the last one inside it."""
    L = np.array([[*seen(q), port[2]] for q in np.linspace(.200, 0, 6)[:-1]]); f = catm(np.vstack([L[-1:], [port], free]), 2)[2:]; path = np.vstack([L, f]); return sweep(path, np.interp(np.arange(len(path)), [0, 5], [.80 * r, r]), 6, caps=False, angle=100)


def collar(p, n, r=.0060): return lathe([(r, -.0040), (r, .0014), (.0027, .0030)], 9, p, n, angle=40)      # rubber ring where a hose goes through a skin


# ======================================================================================================================
# KARGI, the shock: a coil-over with its reservoir beside it, for any length
# ======================================================================================================================
B.PATCH.setdefault('rate', (.0460, .0052, 5200))      # print on the coil
_XZ = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # a plate drawn in the plane (x, z) of the shock


def art_kargi():
    """Label of the reservoir."""
    p = B.Art('can', '#1b1c1f', .34); W, H = p.W, p.H; f = lambda h: h; a = B.lettering('KARGI', .0074, .0030, .0062, wide=.92, t=.23, slant=.18, gap=.16); p.put(a[0], '#f4f4f1', holes=a[1]); x = .0030 + a[2] + .0024; p.put([[(x, .0062), (x + .0016, .0062), (x + .0030, .0136), (x + .0014, .0136)]], '#e23a22').put([[(x + .0026, .0062), (x + .0036, .0062), (x + .0050, .0136), (x + .0040, .0136)]], '#e23a22')
    for y, t in ((.0034, 'YAYLI ARKA AMORT'),): b = B.lettering(t, .0014, .0031, y, wide=.62, t=.17, gap=.22); p.put(b[0], '#aeb1b6', holes=b[1])
    for i in range(9): p.put([[(.0398 + i * .0010, .0034), (.0402 + i * .0010, .0034), (.0402 + i * .0010, .0034 + (.0026 if i % 4 == 0 else .0015)), (.0398 + i * .0010, .0034 + (.0026 if i % 4 == 0 else .0015))]], '#aeb1b6')
    return p


def art_rate():
    p = B.Art('rate', '#ffffff', .34); a = B.lettering('KARGI 450-75', .0033, .0030, .0010, wide=.80, t=.21, slant=.0, gap=.20); p.put(a[0], '#16171a', holes=a[1]); return p


B.ART['can'], B.ART['rate'] = art_kargi, art_rate


class Shock:
    """KARGI for an eye to eye length of L metres. Local frame: origin in the upper eye, Z down the shock, X towards the reservoir, Y across the bike.
    top, low: (half width, radius) of the eyes; can: x of the reservoir, where it begins and ends along Z; head: where the head ends and the thread begins; dials: on the reservoir's cap.
    neck: how far the barrel stays away from the upper eye, for frames that take the eye in. seg: corners of the wire in one turn.
    s0, s1: where the coil begins and ends, for RIG['spring'] = [s0, L - s1 as in the rig: s1]."""

    def __init__(s, L, top=(.0268, .0130), low=(.0117, .0126), can=(.0462, -.0150, .0960), head=.0290, coil=6.6, wire=.0053, rad=.0233, dial=1, neck=0.0, seg=16):
        s.L, s.top, s.low, s.can, s.hd, s.turns, s.wire, s.rad, s.dial, s.neck, s.seg = L, top, low, can, head, coil, wire, rad, dial, neck, seg; s.s0, s.s1 = head + .0150, L - .0335

    def head(s):
        """Milled head: eye, barrel and the arm that carries the reservoir."""
        cx, c0, c1 = s.can; w, r = s.top; cz = c0 + .0185; o = blob([circ2((0, 0), r + .0030), (cap2((0, .002), (0, .018 + s.neck), r + .0030, .0165), .006), (cap2((0, .0085), (cx, cz), .0118, .0135), .008)], tol=.0007); k = blob([cap2((.0175, .0085 + (cz - .0085) * .38), (cx - .0205, .0085 + (cz - .0085) * .56), .0050, .0058)], tol=.0004) if cx > .043 else None
        g = [milled(o, -.0122, .0122, .0018, pockets=[(k, .0030)] if k is not None else [], back_pockets=[(k, .0030)] if k is not None else []).xf(_XZ), lathe([(.0160, .0040 + s.neck), (.0190, .0044 + s.neck), (.0200, .0056 + s.neck), (.0200, s.hd - .0050), (.0191, s.hd - .0040), (.0200, s.hd - .0030), (.0200, s.hd), (.0168, s.hd + .0004)], 20, angle=30),
             lathe([(.0150, c0), (.0196, c0), (.0208, c0 + .0012), (.0208, c0 + .0332), (.0190, c0 + .0340)], 22, (cx, 0, 0), angle=30)]
        g.append(lathe([(.0095, c0 - .0006), (.0153, c0)], 14, (cx, 0, 0)) if s.dial else lathe([(0, c0 - .0012), (.0140, c0 - .0012), (.0152, c0 + .0002)], 16, (cx, 0, 0), angle=30))              # end of the reservoir: a ring behind the dial, without a dial a plain cap
        if w > .0130: g.append(lathe([(.0100, -w), (r - .0012, -w), (r, -w + .0012), (r, w - .0012), (r - .0012, w), (.0100, w)], 16, d=(0, 1, 0), angle=30))
        return cat(g)

    def body(s):
        """Threaded body and the reservoir."""
        cx, c0, c1 = s.can; h = s.hd; t = [(.0166, h - .001)]
        for i in range(3): z = h + .0014 + i * .0024; t += [(.0174, z), (.0166, z + .0012)]
        e = min(.1340, s.L - .078); return cat([lathe(t + [(.0171, s.s0 + .001), (.0171, e - .0050), (.0178, e - .0042), (.0178, e - .0010), (.0168, e), (.0075, e)], 18, angle=30), s.reservoir()])

    def _can(s):
        """Label on the reservoir: half its angle, its two ends along the shock, pieces of the label and of the plain skin between the two labels."""
        cx, c0, c1 = s.can; W, H = B.PATCH['can'][:2]; k = min(1.0, (c1 - .013 - c0 - .040) / W); m = (c0 + .040 + c1 - .012) / 2; a = H * k / .0196 / 2; return a, m - W * k / 2, m + W * k / 2, max(2, round(a / .165)), max(4, round((math.pi - 2 * a) / .325))

    def reservoir(s):
        """Turned can. The label is a piece of its skin, not a second layer: so it stays readable where the ride uses fewer triangles."""
        cx, c0, c1 = s.can; a, z1, z2, n1, n2 = s._can(); q = math.pi / 2; A = np.concatenate([np.r_[np.linspace(c - a, c + a, n1 + 1)[:-1], np.linspace(c + a, c + math.pi - a, n2 + 1)[:-1]] for c in (q, 3 * q)]); m = len(A)
        g = lathe([(.0190, c0 + .0335), (.0196, c0 + .0345), (.0196, c1 - .0022), (.0182, c1), (0, c1)], m, angle=30); th = np.arctan2(g.V[:, 1], g.V[:, 0]) % (2 * math.pi); i = np.round(th / (2 * math.pi / m)).astype(int) % m; d = np.where(np.hypot(g.V[:, 0], g.V[:, 1]) > 1e-6, A[i] - i * 2 * math.pi / m, 0)
        rot = lambda X, d: np.stack([X[..., 0] * np.cos(d) - X[..., 1] * np.sin(d), X[..., 0] * np.sin(d) + X[..., 1] * np.cos(d), X[..., 2]], -1); g.V, g.N = rot(g.V, d), rot(g.N, d[g.F]); M = g.V[g.F].mean(1); lab = (np.abs(np.hypot(M[:, 0], M[:, 1]) - .0196) < 9e-4) & (np.ptp(g.V[g.F][..., 2], axis=1) > .01) & (np.abs(M[:, 0]) < .0196 * math.sin(a)); out = [pick_tris(g, ~lab)]
        for c in (q, 3 * q):
            for za, zb in ((c0 + .0345, z1), (z2, c1 - .0022)): t = np.linspace(c - a, c + a, n1 + 1); X = np.stack([np.stack([.0196 * np.cos(t), .0196 * np.sin(t), np.full(n1 + 1, z)], -1) for z in (zb, za)]); out.append(B.grid(X, angle=60)); f = out[-1]; f.N = unit(f.V[f.F] * [1, 1, 0])
        return cat(out).move((cx, 0, 0))

    def accent(s):
        """Preload ring with notches, rings on the reservoir, the big dial."""
        cx, c0, c1 = s.can; z = s.s0; n = 10; a = np.linspace(0, 2 * math.pi, 4 * n, endpoint=False); r = .0281 - .0024 * (np.arange(4 * n) % 4 == 0); ring = plate(np.stack([r * np.cos(a), r * np.sin(a)], 1), [circle(.0168, 16)], z - .0064, z - .0004, .0008); g = [ring, *(lathe([(.0199, z), (.0199, z + .0028 - .0010 * i)], 22, (cx, 0, 0)) for i, z in enumerate((c0 + .0354, c1 - .0098)))]
        if s.dial: m = 14; a = np.linspace(0, 2 * math.pi, 2 * m, endpoint=False); r = np.where(np.arange(2 * m) % 2, .0112, .0122); g.append(plate(np.stack([r * np.cos(a), r * np.sin(a)], 1), [], -.0062, 0, .0008).move((cx, 0, c0)))
        return cat(g)

    def dials(s):
        """Small dial in the big one, valve cap: [(Geo, tint)]."""
        cx, c0, c1 = s.can; g = [(lathe([(.0036, c1 - .001), (.0036, c1 + .0050), (.0030, c1 + .0058), (0, c1 + .0058)], 10, (cx + .0075, 0, 0), angle=30), '#c9ccd1')]
        if s.dial: g.append((bolt((cx, 0, c0 - .0061), (0, 0, -1), .0064, .0034, segs=12, tint='#ffffff'), '#2f6fe0'))
        return g

    def helix(s, seg):
        """Angle and height along the middle of the wire. The pitch runs out at both ends and the wire dives into the plane of its seat there."""
        n = int(s.turns * seg) + 1; th = np.linspace(0, s.turns * 2 * math.pi, n); u = th / (2 * math.pi); pitch = np.clip(np.minimum(u, s.turns - u) / .8, .42, 1.0); z = np.r_[0, np.cumsum((pitch[1:] + pitch[:-1]) / 2)]; e = .10 * s.wire; return th, s.s0 + e + (s.s1 - s.s0 - 2 * e) * z / z[-1]

    def coil(s):
        """The spring; its last half turns are ground flat, as they lie on their seats."""
        th, z = s.helix(s.seg); g = sweep(np.stack([s.rad * np.cos(th), s.rad * np.sin(th), z], 1), s.wire, 6, caps=True, up=(0, 0, 1), angle=70); g.V[:, 2] = np.clip(g.V[:, 2], s.s0 - .0002, s.s1 + .0002); return g

    def rate(s):
        """Print on the outside of one turn of the coil, on either side."""
        th, z = s.helix(16); W, H = B.PATCH['rate'][:2]; out = []
        for c in (90, 270):
            t0 = math.radians(c + 360 * round((s.turns * 180 - c) / 360)); a = W / s.rad / 2
            def f(q, v): t = t0 + (q - .5) * 2 * a; zz = np.interp(t, th, z); k = (v - .5) * H / s.wire; R_ = s.rad + (s.wire + .00012) * np.cos(k); return np.stack([R_ * np.cos(t), R_ * np.sin(t), zz - (s.wire + .00012) * np.sin(k)], -1)
            U_, V_ = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 3), indexing='ij'); X = f(U_, V_); g = grid(X, uv=B.atlas_uv('rate', U_, V_), angle=60); nn, _ = face_normals(g.V, g.F); q = g.V[g.F].mean(1) * [1, 1, 0]
            if (nn * q).sum() < 0: g = grid(X, uv=B.atlas_uv('rate', 1 - U_, V_), angle=60); g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy(); g.N = None; g.normals(60)
            out.append(g)
        return cat(out)

    def shaft(s): return lathe([(.0070, min(.1340, s.L - .078) - .012), (.0070, s.L - .016)], 14)

    def foot(s):
        """Lower eye with its neck and the slotted seat of the coil."""
        L = s.L; w, r = s.low; o = blob([circ2((0, L), r + .0012), (cap2((0, L), (0, L - .020), .0098, .0112), .005)], tol=.0006); a = np.linspace(0, 2 * math.pi, 28, endpoint=False)
        return [(milled(o, -w, w, .0014).xf(_XZ), '#34363b'), (lathe([(.0122, L - .0236), (.0122, L - .0226), (.0270, L - .0252), (.0284, L - .0264), (.0284, L - .0322), (.0274, L - .0334), (.0180, L - .0334), (.0176, L - .0385), (.0076, L - .0385)], 24, angle=30), '#4b4e54'), (lathe([(.0110, L - .0228), (.0138, L - .0224), (.0138, L - .0186), (.0128, L - .0180), (.0100, L - .0180)], 14, angle=30), '#c51f24')]

    def bumper(s): L = s.L; return lathe([(.0070, L - .062), (.0114, L - .0605), (.0126, L - .0550), (.0112, L - .0500), (.0128, L - .0450), (.0128, L - .0400), (.0075, L - .0385)], 14)

    def label(s):
        cx, c0, c1 = s.can; W, H = B.PATCH['can'][:2]; k = min(1.0, (c1 - .013 - c0 - .040) / W); m = (c0 + .040 + c1 - .012) / 2; own = type(s).body is Shock.body or 'reservoir' in type(s).body.__code__.co_names; r, n = (.0196, s._can()[3]) if own else (.01972, 5); out = []          # a body of one's own without s.reservoir(): the label lies on top as before
        for sg in (1, -1): g = B.decal('can', lambda u, v: np.stack([cx + r * np.sin((v - .5) * H * k / r), sg * r * np.cos((v - .5) * H * k / r), m + sg * (u - .5) * W * k], -1), 1, n, lambda p: p * [0, 1.0, 0]); g.N = unit((g.V[g.F] - [cx, 0, 0]) * [1, 1, 0]); out.append(g)
        return cat(out)

    def parts(s, U, M, tint='#26282c'):
        """Every piece in its place between the eyes U and M, as (node, material, Geo)."""
        d = unit(np.asarray(M, float) - U); n = np.array([-d[1], d[0]]); n = n if s.side(d, n) else -n; X = np.array([[n[0], 0, d[0]], [n[1], 0, d[1]], [0, 1 if n[0] * d[1] - n[1] * d[0] < 0 else -1, 0.0]]); at = lambda g: g.xf(X, (U[0], U[1], 0))
        yield 'ShockBody', 'Ano', at(s.head()).tint(tint)
        yield 'ShockBody', 'Satin', at(s.body()).tint('#1b1c1f')
        yield 'ShockBody', 'Black', at(s.label())
        for g, c in s.dials(): yield 'ShockBody', 'Ano', at(g).tint(c)
        yield 'ShockBody', 'PAINT_Accent', at(s.accent())
        yield 'ShockSpring', 'PAINT_Spring', at(s.coil())
        yield 'ShockShaft', 'Polish', at(s.shaft()).tint('#d9dbde')
        for g, c in s.foot(): yield 'ShockShaft', 'Ano', at(g).tint(c)
        yield 'ShockShaft', 'Rubber', at(s.bumper()).tint('#d8a41c')

    up = True

    def side(s, d, n): return (n[1] > 0) == s.up


# ======================================================================================================================
# A leaner file
# ======================================================================================================================
def slim(path, keep=('PAINT_Frame', 'PAINT_Fork', 'PAINT_Rim', 'PAINT_Accent', 'PAINT_Stanchion')):
    """Rewrites a GLB with normals of 8 bytes (glossy paint, the materials in `keep`) or 4 bytes a corner instead of 12 (KHR_mesh_quantization, which three.js reads by itself)."""
    import struct, json
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); D = b[28 + n:]; fine = {}; V, A_ = j['bufferViews'], j['accessors']
    for m in j['meshes']:
        for p in m['primitives']:
            if A_[p['attributes']['NORMAL']]['componentType'] == 5126: fine[p['attributes']['NORMAL']] = j['materials'][p['material']]['name'] in keep
    new = {A_[i]['bufferView']: (i, f) for i, f in fine.items()}; out = bytearray()
    for i, v in enumerate(V):
        d = D[v['byteOffset']:v['byteOffset'] + v['byteLength']]
        if i in new:
            a, f = new[i]; q = np.frombuffer(d, np.float32).reshape(-1, 3); q = q / np.linalg.norm(q, axis=1, keepdims=True); t, k = (np.int16, 32767) if f else (np.int8, 127); d = np.c_[np.round(q * k), np.zeros(len(q))].astype(t).tobytes(); A_[a].update(componentType=5122 if f else 5120, normalized=True); v['byteStride'] = 8 if f else 4
        while len(out) % 4: out.append(0)
        v.update(byteOffset=len(out), byteLength=len(d)); out.extend(d)
    while len(out) % 4: out.append(0)
    for k in ('extensionsUsed', 'extensionsRequired'): j[k] = sorted({*j.get(k, []), 'KHR_mesh_quantization'})
    j['buffers'][0]['byteLength'] = len(out); J = json.dumps(j, separators=(',', ':'), ensure_ascii=False).encode(); J += b' ' * (-len(J) % 4); open(path, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(J) + len(out)) + struct.pack('<I4s', len(J), b'JSON') + J + struct.pack('<I4s', len(out), b'BIN\0') + out); log(f'  slim: {len(b) // 1024} -> {os.path.getsize(path) // 1024} KB')


def own_atlas(names=('saddle', 'dtg', 'stay', 'can', 'rate', 'link', 'zapt', 'mech', 'post'), n=1024, **more):
    """The atlas of a frame file: only the pictures it needs (the others are in bike_parts.glb). more: name=(patch, picture) for new ones. Call it before anything is built."""
    for k, (patch, art) in more.items(): B.PATCH[k] = patch; B.ART[k] = art
    use = {k: v for k, v in B.PATCH.items() if k in names or k in more}; B.ATLAS_N = n; B.ATLAS_K, at = B.pack_atlas(use, n); B.ATLAS = {**{k: at['fin_Black'] for k in B.PATCH}, **at}; log(f'  atlas: {len(use)} pictures at {B.ATLAS_K:.2f} of their size on {n}')


def atlas_images():
    """The pictures of own_atlas()."""
    full = B.ATLAS; d = full['fin_Black']; B.ATLAS = {k: v for k, v in full.items() if v != d or k == 'fin_Black'}
    try: return B.parts_images()
    finally: B.ATLAS = full
