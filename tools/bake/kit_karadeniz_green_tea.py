"""Tea hedges of the Karadeniz kit.

A hedge is first grown leaf by leaf: tens of thousands of real leaves (dark old ones, light new shoots standing on the plucked table), stems, neighbours
that shade it. Then rays carry what is seen from outside onto a cheap shell (about 110 triangles) and onto small cut-out sprigs that stand out of it
(two triangles each), so the outline is made of leaves too. The game only draws the shell and the sprigs.

A row is 3.0 m long (span) and consists of three bushes of 1 m, each with its own dome; the next piece stands at x + 3. Its ends are rounded and hide inside
the neighbour. All pieces have the same section at their ends, which is the notch between two bushes, so nobody sees where one piece stops."""
import math, time
import numpy as np
import atlas
from look import lin, tone
from noise import fbm
from trace import Scene, light

TAU = 2 * math.pi
HALF, CAP = 1.5, .24
ARC, RAD = 30.0, 3.0 / math.radians(30.0)                                        # the curved piece: 3 m along the middle line turn it by 30 degrees


def unit(a): return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
def step(x, a, b): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------------------------------- the section of a hedge
KNOTS = [(-.37, -.36), (-.43, -.12), (-.525, .08), (-.592, .25), (-.590, .40), (-.515, .55), (-.360, .660), (-.18, .716), (0, .730)]


def section():
    """Smooth outline of a hedge → points (y, z), normals, length (all along 400 steps, from the front foot over the top to the back foot)."""
    from scipy.interpolate import CubicSpline
    K = np.array(KNOTS + [(-y, z) for y, z in KNOTS[-2::-1]], float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]; t = np.linspace(0, s[-1], 401); P = CubicSpline(s, K)(t); d = np.gradient(P, axis=0); n = unit(np.column_stack([-d[:, 1], d[:, 0]])); return P, n, t


SEC, SNR, SLEN = section(); LEN = float(SLEN[-1])


class Shape:
    """Outline of one piece: three bushes, everyone with its own size; between them and at the ends the same notch."""
    def __init__(s, seed, bend=False): r = np.random.default_rng(seed); s.bend = bend; s.seed = seed; s.wb, s.hb, s.yb, s.fb = r.uniform(-.045, .055, 3), r.uniform(-.050, .045, 3), r.uniform(-.035, .035, 3), r.permutation([.84, 1.0, 1.14])

    def bush(s, x): t = np.clip(np.asarray(x, float) + HALF, 0, 2 * HALF - 1e-9); return np.abs(np.sin(np.pi * t)) ** .72, np.minimum(t.astype(int), 2)          # 0 in the notch … 1 in the middle, number of the bush

    def at(s, x, a):
        """Straight space: place and outward direction on the outline; a: 0 … 1 along the section."""
        x = np.asarray(x, float); i = np.clip(np.asarray(a, float), 0, 1) * 400; j = np.minimum(i.astype(int), 399); f = (i - j)[..., None]; P = SEC[j] * (1 - f) + SEC[j + 1] * f; n = SNR[j] * (1 - f) + SNR[j + 1] * f; c, k = s.bush(x); up = np.clip(P[..., 1] / .5, 0, 1); mid = np.clip((P[..., 1] + .15) / .45, 0, 1); y = P[..., 0] * (1 - .235 * (1 - c) * mid + s.wb[k] * c * mid) + s.yb[k] * c * up; z = P[..., 1] + (s.hb[k] * c - .140 * (1 - c)) * up
        return np.stack([x, y, z], -1), np.stack([np.zeros_like(x), n[..., 0], n[..., 1]], -1)

    def cap(s, side, q, a):
        """Rounded end: q 0 = middle … 1 = the section."""
        P, n = s.at(np.full(np.shape(a), side * HALF), a); c = np.array([side * HALF, 0, .30]); X = c + (P - c) * np.asarray(q)[..., None]; X[..., 0] = side * (HALF + CAP * (1 - np.asarray(q) ** 2.2)); N = n * (np.asarray(q)[..., None] * .75); N[..., 0] = side * (1.02 - .55 * np.asarray(q)); return X, unit(N)

    def turn(s, P, vec=False):
        """Straight space → place in the world (the curved piece bends towards +y)."""
        if not s.bend: return P
        P = np.asarray(P, float)
        if vec is False: t = P[..., 0] / RAD; r = RAD - P[..., 1]; return np.stack([r * np.sin(t), RAD - r * np.cos(t), P[..., 2]], -1)
        t = np.asarray(vec)[..., 0] / RAD; c, q = np.cos(t), np.sin(t); return np.stack([P[..., 0] * c - P[..., 1] * q, P[..., 0] * q + P[..., 1] * c, P[..., 2]], -1)


# ---------------------------------------------------------------------------------------------------- leaves
TV = np.array([0, .20, .20, .20, .50, .50, .50, .80, .80, .80, 1.0]); SV = np.array([0, -1, 0, 1, -1, 0, 1, -1, 0, 1, 0.0]); WV = np.array([0, .74, .74, .74, 1, 1, 1, .60, .60, .60, 0])
FACES = np.array([(0, 3, 2), (0, 2, 1), (2, 3, 6), (2, 6, 5), (1, 2, 5), (1, 5, 4), (5, 6, 9), (5, 9, 8), (4, 5, 8), (4, 8, 7), (8, 9, 10), (7, 8, 10)])
FEW = np.array([(0, 3, 10), (0, 10, 1)])


class Leaves:
    """A heap of single leaves. add(): arrays of foot points, directions, upper sides, lengths, widths."""
    def __init__(s): s.l = []

    def add(s, p, d, n, L, w, kind, tone_, fold=.30, bend=.18):
        p, d, n = (np.asarray(a, float) for a in (p, d, n)); m = len(p); f = lambda v: np.broadcast_to(np.asarray(v, float), (m,)); s.l.append((p, unit(d), n, f(L), f(w), f(kind), f(tone_), f(fold), f(bend)))

    def mesh(s):
        p, d, n, L, w, kind, tn, fold, bend = (np.concatenate(a) for a in zip(*s.l)); n = unit(n - d * (n * d).sum(1)[:, None]); sd = np.cross(d, n); m = len(p); e = lambda a: a[:, None, None]
        b = bend[:, None] * TV ** 2; side = (w[:, None] / 2 * WV * SV); c, q = np.cos(fold)[:, None], np.sin(fold)[:, None]; V = p[:, None] + d[:, None] * (L[:, None] * (TV - .35 * b * TV))[..., None] - n[:, None] * (L[:, None] * b)[..., None] + sd[:, None] * (side * c)[..., None] + n[:, None] * (np.abs(side) * q)[..., None]
        N = unit(n[:, None] * c[..., None] - sd[:, None] * (SV * q * .9)[..., None] + d[:, None] * (2 * bend[:, None] * TV)[..., None]); s.V = V.reshape(-1, 3); s.N = N.reshape(-1, 3); s.tri = (FACES[None] + np.arange(m)[:, None, None] * 11).reshape(-1, 3); s.leaf = np.repeat(np.arange(m), 12); s.kind = kind; s.tone = tn; s.t = np.tile(TV, m); s.s = np.tile(SV, m); del e; return s


OLD = [lin(c) for c in ('#1c4420', '#356a2c', '#4f8436')]
NEW = [lin(c) for c in ('#86b83a', '#aed44c', '#d2e67a')]
RUSTY = lin('#9a6a2c')
STEM, DARK = lin('#5b4a34'), lin('#16240f')


def pick(pal, t): t = np.clip(t, 0, 1)[:, None] * 2; return np.where(t < 1, pal[0] + (pal[1] - pal[0]) * t, pal[1] + (pal[2] - pal[1]) * (t - 1))


def leafcolor(kind, tn, s, t):
    """Colour of a point on a leaf. kind 0: old leaf, 1: new leaf, 2: stem, 3: the dark inside."""
    c = np.where((kind == 1)[:, None], pick(NEW, tn), pick(OLD, tn)); a = np.abs(s); rib = np.exp(-(a / .085) ** 2) * (1 - .5 * t); vein = .5 + .5 * np.cos((t * 7.5 - a * 2.4) * TAU); k = 1 + .30 * rib - .10 * vein * (a > .1) + .10 * (a > .86) - .16 * (1 - t) ** 2; c = c * k[:, None]; c = np.where((kind == 4)[:, None], RUSTY * (.7 + .8 * tn[:, None]) * k[:, None], c); c = np.where((kind == 2)[:, None], STEM * (.6 + .8 * tn[:, None]), c); return np.where((kind == 3)[:, None], DARK * (.4 + .9 * tn[:, None]), c)


def turned(r, n, lo, hi, m):
    """Directions leaning out of the outward direction n: lo … hi degrees away from it, any way round."""
    a = np.where(np.abs(n[:, 2:3]) < .9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]])); u = unit(np.cross(a, n)); v = np.cross(n, u); p = r.uniform(0, TAU, m); q = np.radians(r.uniform(lo, hi, m)); return n * np.cos(q)[:, None] + (u * np.cos(p)[:, None] + v * np.sin(p)[:, None]) * np.sin(q)[:, None]


def grow(sh, seed, flush=1.0, dens=1.0):
    """All leaves of one hedge in straight space. flush: how many new shoots stand on the table (0 … 1.3)."""
    r = np.random.default_rng(seed); L = Leaves(); up = np.array([0, 0, 1.0]); area = 2 * HALF * LEN

    def spots(n, lo=0.0, hi=1.0, caps=.055):
        """Places on the outline, a few of them on the rounded ends."""
        k = r.random(n) < caps * 2; x = r.uniform(-HALF - .02, HALF + .02, n); a = r.uniform(lo, hi, n); P, N = sh.at(x, a); m = int(k.sum()); sd = np.where(r.random(m) < .5, -1, 1); X, Y = np.zeros((m, 3)), np.zeros((m, 3)); q = np.sqrt(r.random(m))
        for g in (-1, 1): z = sd == g; X[z], Y[z] = sh.cap(g, q[z], a[k][z])
        P[k], N[k] = X, Y; return P, N
    lump = lambda P, f, o=0: fbm(np.asarray(P, np.float32), f, 3, .55, seed + o) - .5
    # old leaves, in several layers
    n = int(area * 1750 * dens); P, N = spots(n); depth = r.beta(1.1, 1.5, n) * .085; keep = r.random(n) < np.interp(P[:, 2], (-.34, -.16, .0, .12, .34, .8), (.0, .22, .52, .70, .95, 1.0)); P, N, depth = P[keep], N[keep], depth[keep]; n = len(P); P = P - N * depth[:, None] + N * (lump(P, 5)[:, None] * .055); topw = step(N[:, 2], .35, .85)[:, None]; D = unit(turned(r, N, 28, 82, n) + up * (.30 - .10 * topw)); U = unit(N * .55 + up * .75 + r.normal(0, .30, (n, 3))); ln = r.uniform(.058, .100, n) * np.interp(P[:, 2], (0, .7), (1.12, .92)); L.add(P, D, U, ln, ln * r.uniform(.40, .50, n), np.where(r.random(n) < .012, 4, 0), np.clip(r.beta(2.2, 2.2, n) * .75 + .06 + .9 * lump(P, 2.2, 5) + .16 * topw[:, 0] - depth * 2.2, 0, 1), r.uniform(.18, .42, n), r.uniform(.05, .32, n))
    # new shoots: two or three light leaves and a bud on a short stem
    n = int(area * 1180 * dens); P, N = spots(n, .12, .88); w = step(N[:, 2], .20, .70) * np.clip(.95 * flush * sh.fb[sh.bush(P[:, 0])[1]] + 1.5 * lump(P, 1.9, 9), .08, 1); w = np.maximum(w, .085 * step(P[:, 2], .12, .45)); keep = r.random(n) < w; P, N = P[keep], N[keep]; n = len(P); ax = unit(N * .55 + up * .62 + r.normal(0, .16, (n, 3))); h = r.uniform(.022, .060, n) * (.75 + .5 * np.clip(w[keep], 0, 1)); foot = P - N * .012 + N * (lump(P, 5)[:, None] * .055); tn = np.clip(r.normal(.46, .20, n) + .5 * lump(P, 3, 3), 0, 1); yaw = r.uniform(0, TAU, n)
    a = np.where(np.abs(ax[:, 2:3]) < .9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]])); u = unit(np.cross(a, ax)); v = np.cross(ax, u); L.add(foot, ax, u, h * 1.05, .0035, 1, tn * .3, .1, 0)
    for j, (el, sz, at) in enumerate(((52, 1.0, .35), (40, .92, .68), (26, .70, .95))):
        k = r.random(n) < (1, .95, .8)[j]; y = yaw + j * 2.4 + r.normal(0, .25, n); o = u * np.cos(y)[:, None] + v * np.sin(y)[:, None]; q = np.radians(el + r.normal(0, 9, n)); D = ax * np.cos(q)[:, None] + o * np.sin(q)[:, None]; U = ax * np.sin(q)[:, None] - o * np.cos(q)[:, None]; ln = r.uniform(.036, .060, n) * sz; L.add((foot + ax * (h * at)[:, None])[k], D[k], U[k], ln[k], (ln * r.uniform(.38, .46, n))[k], 1, np.clip(tn + .12 * j + r.normal(0, .08, n), 0, 1)[k], r.uniform(.30, .55, n)[k], r.uniform(-.05, .22, n)[k])
    L.add(foot + ax * (h * .95)[:, None], ax + r.normal(0, .12, (n, 3)), u, r.uniform(.016, .028, n), .0065, 1, .95, .5, 0)
    # stems between ground and leaves
    n = int(170 * dens); x = r.uniform(-HALF - .05, HALF + .05, n); y = r.normal(0, .16, n); p = np.column_stack([x, y, np.full(n, -.38)]); e = np.column_stack([x + r.normal(0, .14, n), y * 1.4 + r.choice([-1, 1], n) * r.uniform(.12, .42, n), r.uniform(.18, .42, n)]); ln = np.linalg.norm(e - p, axis=1); L.add(p, e - p, np.column_stack([r.normal(0, 1, n), r.normal(0, 1, n), np.zeros(n)]), ln, r.uniform(.014, .030, n), 2, r.uniform(.1, .9, n), .5, r.uniform(-.1, .1, n))
    m = L.mesh(); m.V = sh.turn(m.V); m.N = sh.turn(m.N, np.repeat(np.concatenate([a[0] for a in L.l]), 11, 0)) if sh.bend else m.N; return m


def endless(m, edge=.35):
    """Leaves near one end stand beyond the other end as well, so the piece can be repeated without a seam."""
    x = m.V[::11, 0]; V, N, T, L, t, q = [m.V], [m.N], [m.tri], [m.leaf], [m.t], [m.s]; o = len(m.V)
    for k, d in ((np.nonzero(x > HALF - edge)[0], -2 * HALF), (np.nonzero(x < edge - HALF)[0], 2 * HALF)): i = (k[:, None] * 11 + np.arange(11)).ravel(); V.append(m.V[i] + (d, 0, 0)); N.append(m.N[i]); T.append((FACES[None] + np.arange(len(k))[:, None, None] * 11).reshape(-1, 3) + o); L.append(np.repeat(k, 12)); t.append(m.t[i]); q.append(m.s[i]); o += len(i)
    m.V, m.N, m.tri, m.leaf, m.t, m.s = (np.concatenate(a) for a in (V, N, T, L, t, q)); return m


def hull(sh, k=.86, nx=26, na=30, low=.0):
    """Closed dark body inside the hedge (k < 1), or the outline itself as a neighbour (k = 1) → points, triangles."""
    X = np.r_[-HALF - CAP * .8, np.linspace(-HALF, HALF, nx), HALF + CAP * .8]; R = []
    for i, x in enumerate(X):
        a = np.linspace(low, 1 - low, na); P, _ = sh.at(np.full(na, np.clip(x, -HALF, HALF)), a); q = k if 0 < i < len(X) - 1 else k * .55; P = np.column_stack([np.full(na, x), P[:, 1] * q, np.where(P[:, 2] > 0, P[:, 2] * q, P[:, 2])]); R.append(P)
    V = sh.turn(np.concatenate(R)); T = []
    for i in range(len(X) - 1):
        for j in range(na - 1): a, b, c, d = i * na + j, i * na + j + 1, (i + 1) * na + j + 1, (i + 1) * na + j; T += [(a, c, b), (a, d, c)]
    for i, f in ((0, 1), (len(X) - 1, -1)): T += [(i * na, i * na + j, i * na + j + 1)[::f] for j in range(1, na - 1)]
    return V, np.array(T)


# ---------------------------------------------------------------------------------------------------- light on leaves
class Hedge:
    """The grown hedge with everything needed to light a point on it."""
    def __init__(s, sh, seed, look, flush, dens=1.0, gap=1.72, wrap=False):
        s.look, s.sh = look, sh; m = grow(sh, seed, flush, dens); m = endless(m) if wrap else m; V, T = hull(sh, .86, 43); s.nl = len(m.tri); s.m = m; s.V = np.concatenate([m.V, V]).astype(np.float32); s.tri = np.concatenate([m.tri, T + len(m.V)]); n = len(T); k = m.kind[m.leaf]; alb = np.concatenate([leafcolor(m.kind, m.tone, np.full(len(m.kind), .3), np.full(len(m.kind), .5))[m.leaf], np.tile(DARK, (n, 1))]); soft = np.concatenate([np.where(k == 1, .46, np.where(k == 0, .24, 0)), np.zeros(n)]); s.seen = Scene(s.V, s.tri, alb, soft)
        # neighbours: a row on either side, the same row going on beyond both ends, the ground between
        W, U = hull(Shape(seed + 50), .97, 8, 14); ex, ea = [], []
        for y in (-gap, gap): Z = W * (1, 1, .82); ex.append((Z + (0, y, 0) if not sh.bend else _arc(Z, y), U)); ea.append(lin('#4d7a2e'))
        g = 9.0; ex.append((np.array([(-g, -g, -.30), (g, -g, -.30), (g, g, -.30), (-g, g, -.30)]), np.array([(0, 1, 2), (0, 2, 3)]))); ea.append(lin('#4a4426')); on = []
        for q in (-1, 1): Z = W + (q * (2 * HALF + CAP + .02), 0, 0); on.append(Z if not sh.bend else sh.turn(Z))
        def scene(parts, cols): o = len(s.V); VV, TT, AA = [s.V], [s.tri], [alb]; [(VV.append(v), TT.append(t + o), AA.append(np.tile(c, (len(t), 1))), o := o + len(v)) for (v, t), c in zip(parts, cols)]; return Scene(np.concatenate(VV).astype(np.float32), np.concatenate(TT), np.concatenate(AA), np.concatenate([soft, np.zeros(sum(len(t) for _, t in parts))]))
        s.free = scene(ex, ea); s.row = scene(ex + [(v, U) for v in on], ea + [lin('#4d7a2e')] * 2)

    def rays(s, o, d, far):
        r = s.seen.sc.run(o.astype(np.float32), d.astype(np.float32), output=1); p = r['primID'].copy(); p[r['tfar'] > far] = -1; return p, r['u'], r['v']

    def shade(s, p, u, v, d, row, eye, n_sun=3, n_sky=40, seed=1):
        """Light that the hit points send back towards where the ray came from (d: ray directions)."""
        m, look = s.m, s.look; n = len(p); T = s.tri[p]; w = np.column_stack([1 - u - v, u, v]).astype(np.float32); X = np.einsum('ij,ijk->ik', w, s.V[T]); ng = s.seen.N[p]; f = np.where((ng * d).sum(1) > 0, -1.0, 1.0).astype(np.float32); ng = ng * f[:, None]; leaf = p < s.nl; N = ng.copy(); N[leaf] = np.einsum('ij,ijk->ik', w[leaf], m.N[T[leaf]]) * f[leaf, None]; N = unit(N); bad = (N * ng).sum(1) < .25; N[bad] = unit(N[bad] + ng[bad]); id_ = np.where(leaf, m.leaf[np.minimum(p, s.nl - 1)], 0); kind = np.where(leaf, m.kind[id_], 3); tn = np.where(leaf, m.tone[id_], .5); tt = np.where(leaf, (w * m.t[np.minimum(T, len(m.t) - 1)]).sum(1), .5); ss = np.where(leaf, (w * m.s[np.minimum(T, len(m.s) - 1)]).sum(1), .5); c = leafcolor(kind, tn, ss, tt)
        sc = s.row if row else s.free; sun = light(sc, look, X, N, ng, n_sun, 0, np.full(n, .004), .3, seed)[0]
        # light of the sky: for every triangle and side once, smoothed over the leaf
        key = p.astype(np.int64) * 2 + (f > 0); q, inv = np.unique(key, return_inverse=True); tq = q // 2; fq = np.where(q % 2, 1.0, -1.0)[:, None]; cen = s.V[s.tri[tq]].mean(1); nq = s.seen.N[tq] * fq; _, amb, ao, _ = light(sc, look, cen, nq, nq, 0, n_sky, None, .25, seed + 7); A = np.column_stack([amb, ao]); vid = (s.tri[tq] * 2 + (q % 2)[:, None]).ravel(); nv = len(s.V) * 2; cnt = np.bincount(vid, minlength=nv).clip(1); VA = np.column_stack([np.bincount(vid, np.repeat(A[:, j], 3), nv) / cnt for j in range(4)]); SA = np.einsum('ij,ijk->ik', w, VA[T * 2 + (f > 0)[:, None]]); amb, ao = SA[:, :3], SA[:, 3]
        L = look.dir.astype(np.float32); E = look.sun / math.pi; cs = np.clip((N * L).sum(1), 0, 1) * ((ng @ L) > 0); rad = c * (E * (cs * sun)[:, None] + amb)
        k = np.nonzero(leaf & (kind != 2) & (kind != 3) & ((ng @ L) < 0))[0]                   # sun shining through
        if len(k): th = sc.shade(X[k] - ng[k] * .003, np.broadcast_to(L, (len(k), 3))); tr = np.where((kind[k] == 1)[:, None], c[k] * np.array([1.12, 1.10, .55]), c[k] * np.array([1.2, 1.15, .5])); rad[k] += tr * E * (np.clip(-(ng[k] @ L), 0, 1) * th * np.where(kind[k] == 1, .62, .34))[:, None]
        # wet leaves: the sky mirrors in them
        k = np.nonzero(leaf & (kind != 2) & (kind != 3))[0]; r = np.random.default_rng(seed); vw = unit(eye[k] - X[k]); nn = unit(N[k] + r.normal(0, .09, (len(k), 3))); cv = (vw * nn).sum(1); g = cv > .02; k, vw, nn, cv = k[g], vw[g], nn[g], cv[g]; R = 2 * cv[:, None] * nn - vw; up = (R * ng[k]).sum(1) > 0; k, R, cv = k[up], R[up], cv[up]; hit, _ = sc.hit((X[k] + ng[k] * .003).astype(np.float32), R.astype(np.float32)); free = hit < 0; F = .045 + .955 * (1 - cv) ** 5 * .55; sky = np.zeros((len(k), 3)); sky[free] = look.env(R[free].astype(np.float32)); an = np.arccos(np.clip(R @ L, -1, 1)); sky += (look.sun * 1.15) * (np.exp(-(an / .20) ** 2) * free)[:, None]; rad[k] += np.minimum(sky, 5.0) * (F * np.where(kind[k] == 1, .75, 1.15))[:, None]
        return rad.astype(np.float32), ao


def _arc(W, y): t = W[:, 0] / RAD; r = RAD - (W[:, 1] + y); return np.stack([r * np.sin(t), RAD - r * np.cos(t), W[:, 2]], -1)


# ---------------------------------------------------------------------------------------------------- shell and sprigs
NODES = np.array([0, .150, .262, .352, .428, .5, .572, .648, .738, .850, 1.0])      # corners of the shell along the section


def nodes(n):
    """Corners of the shell along the section, so that it follows the outline well with few faces."""
    if n == 8: return np.array([0, .165, .295, .400, .5, .600, .705, .835, 1.0])
    if n == 4: return np.array([0, .30, .5, .70, 1.0])
    return NODES


class Patch:
    """A rectangle of the picture: size in metres (as it is seen), density factor and a function (u, v) → points, ray directions, reach."""
    def __init__(s, w, h, k, f, row=True, cut=False): s.w, s.h, s.k, s.f, s.row, s.cut = w, h, k, f, row, cut


def body_patch(sh, nx, na, k=1.0):
    """The shell from end to end as one rectangle; what is near the ground gets fewer pixels."""
    a = nodes(na); X = np.asarray(nx, float); nx = len(X) - 1; wt = np.array([.50 if (a[i] + a[i + 1]) / 2 < .13 or (a[i] + a[i + 1]) / 2 > .87 else 1.0 for i in range(na)]); v = np.r_[0, np.cumsum(np.diff(a) * wt)]; v /= v[-1]; us = (X + HALF) / (2 * HALF); G = np.stack([sh.at(np.full(na + 1, x), a)[0] for x in X]); GN = np.stack([sh.at(np.full(na + 1, x), a)[1] for x in X])                        # (nx + 1, na + 1, 3)

    def f(u, w):
        i = np.clip(np.searchsorted(us, u, 'right') - 1, 0, nx - 1); fu = ((u - us[i]) / (us[i + 1] - us[i]))[:, None]; j = np.clip(np.searchsorted(v, w, 'right') - 1, 0, na - 1); fv = ((w - v[j]) / (v[j + 1] - v[j]))[:, None]; b = lambda A: (A[i, j] * (1 - fu) + A[i + 1, j] * fu) * (1 - fv) + (A[i, j + 1] * (1 - fu) + A[i + 1, j + 1] * fu) * fv; P, N = b(G), unit(b(GN)); return sh.turn(P + N * .115), -(sh.turn(N, P) if sh.bend else N), np.full(len(u), .28)
    p = Patch(2 * HALF, LEN * float((np.diff(a) * wt).sum()), k, f); p.grid = (X, a, v, G); return p


END = Shape(0).at(np.full(401, HALF), np.linspace(0, 1, 401))[0][:, 1:]                       # section in the notch


def cap_patch(sh, side, k=.8):
    """A rounded end, seen along the row."""
    y0, y1, z0, z1 = -.60, .60, -.36, .74

    def f(u, w):
        y = y0 + (y1 - y0) * u; z = z1 + (z0 - z1) * w; c = np.array([0, .30]); q = np.zeros(len(u)); d = np.column_stack([y - c[0], z - c[1]]); an = np.arctan2(d[:, 1], -d[:, 0]); S = END - c; sa = np.arctan2(S[:, 1], -S[:, 0]); o = np.argsort(sa); R = np.interp(an, sa[o], np.linalg.norm(S, axis=1)[o], period=TAU); q = np.clip(np.linalg.norm(d, axis=1) / R, 0, 1.12); x = side * (HALF + CAP * (1 - np.minimum(q, 1))); P = np.column_stack([x, y, z]); N = np.column_stack([np.full(len(u), side * 1.0), y * .75, (z - .30) * .8]); N = unit(N); return sh.turn(P + N * .12), -(sh.turn(N, P) if sh.bend else N), np.full(len(u), .40)
    p = Patch(y1 - y0, z1 - z0, k, f, row=False); p.box = (y0, y1, z0, z1); return p


SW, SH_, DIP = .30, .165, .050                                                   # a sprig: width, height, how deep it stands in the shell


def sprig_spots(sh, seed, n):
    """Where the sprigs stand: all over the table, more of them along both shoulders, some on the sides → list of (x, a, yaw)."""
    r = np.random.default_rng(seed); o = []; got = []; tries = 0
    while len(o) < n and tries < 9000:
        tries += 1; q = r.random(); a = r.uniform(.33, .67) if q < .58 else r.choice([-1, 1]) * r.uniform(.17, .23) + .5 if q < .86 else r.choice([-1, 1]) * r.uniform(.25, .31) + .5; x = r.uniform(-HALF + .06, HALF - .06); P, _ = sh.at(np.array([x]), np.array([a])); P = P[0]; e = np.sqrt(((np.array(got).reshape(-1, 3) - P) ** 2).sum(1)).min() if got else 9
        if e < .30 * (1 - tries / 9500) * (100 / n) ** .5: continue
        got.append(P); yaw = r.uniform(-50, 50); o.append((x, a, yaw))
    return o


def sprig(sh, x, a, yaw):
    """→ foot, across, up, facing (straight space)."""
    P, N = (q[0] for q in sh.at(np.array([x]), np.array([a]))); t = math.radians(yaw); f = np.array([-math.cos(t), -math.sin(t), 0.0]); up = unit(N * .75 + np.array([0, 0, .55])); f = unit(f - up * (f @ up)); s_ = np.cross(up, f); return P - up * DIP, s_, up, f


def sprig_patch(sh, x, a, yaw, k=1.0):
    p, s_, up, f = sprig(sh, x, a, yaw)

    def g(u, w):
        q = p + s_ * ((u - .5) * SW)[:, None] + up * ((1 - w) * SH_)[:, None]; F = np.broadcast_to(f, q.shape); return sh.turn(q + F * .055), -(sh.turn(F, q) if sh.bend else F), np.full(len(u), .11)
    return Patch(SW, SH_, k, g, cut=True)


FAR = np.array([-1.5, -1.25, -.75, -.5, -.25, .25, .5, .75, 1.25, 1.5])         # sections of the simple pieces along the row: the same as those of the near ones


def finer(m):
    """The first bake gave the simple pieces only two sections per bush, seen from above their outline was a saw. Same picture, sections FAR → 80 triangles."""
    if len(m.tri) != 56: return m
    from kit_street import Baked
    sh = Shape(*dict(tea_row_a_far=(11, False), tea_row_b_far=(27, False), tea_row_curve_far=(41, True))[m.name]); a = nodes(4); X0 = np.linspace(-HALF, HALF, 7); old = np.stack([sh.at(np.full(5, x), a)[0] for x in X0]); P = m.V[m.tri]; U = np.full((7, 5, 2), np.nan); k = 0
    cells = lambda n: [[[(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)][g] for g in ((0, 1, 2, 0, 2, 3) if (i + j) % 2 else (0, 1, 3, 1, 2, 3))] for i in range(n) for j in range(4)]
    for c in cells(6):
        for n, g in enumerate(c): assert np.abs(sh.turn(old[g][None])[0] - P[k + n // 3, n % 3]).max() < 1e-5; U[g] = m.at[k + n // 3, n % 3]
        k += 2
    assert k == 48 and np.abs(U[3] - (U[0] + U[6]) / 2).max() < .01                # the picture runs evenly along the row
    G = np.stack([sh.at(np.full(5, x), a)[0] for x in FAR]); t = ((FAR + HALF) / (2 * HALF))[:, None, None]; Q = U[0][None] * (1 - t) + U[6][None] * t; V, A = [], []
    for c in cells(len(FAR) - 1): V += [sh.turn(G[g][None])[0] for g in c]; A += [Q[g] for g in c]
    o = Baked(); o.__dict__.update(m.__dict__); o.V = np.concatenate([np.array(V), P[48:].reshape(-1, 3)]); o.tri = np.arange(len(o.V)).reshape(-1, 3); o.at = np.concatenate([np.array(A), m.at[48:].reshape(-1, 2)]).reshape(-1, 3, 2); o.uvt = o.at / np.array(m.size, float); o.box = o.V.min(0), o.V.max(0); return o


def bake_tea(look, W, H, spp=4, dens=1.0, n_sky=40, verbose=True):
    """All tea hedges in one picture → list of baked models: tea_row_a, tea_row_b, tea_row_curve and their simple versions for far away."""
    from kit_street import Baked
    t0 = time.time(); specs = [('tea_row_a', 11, 1.0, False, 78), ('tea_row_b', 27, .86, False, 78), ('tea_row_curve', 41, .94, True, 78)]; hs = []; P = []; plan = []; NX = np.array([-1.5, -1.25, -.75, -.5, -.25, .25, .5, .75, 1.25, 1.5]); NA = 8
    for name, seed, flush, bend, n in specs:
        sh = Shape(seed, bend); h = Hedge(sh, seed, look, flush, dens); hs.append(h); body = len(P); P.append((body_patch(sh, NX, NA), h)); sp = sprig_spots(sh, seed + 1, n); plan.append(dict(name=name, body=body, sprigs=sp, h=h))
        if verbose: print(name, 'grown:', len(h.m.kind), 'leaves', len(h.tri), 'triangles', f'{time.time() - t0:.0f} s', flush=True)
    caps = {}
    for side in (-1, 1): caps[side] = len(P); P.append((cap_patch(hs[0].sh, side, .78), hs[0]))
    # sprigs: a few dozen are baked, by the part of the hedge where they stand; the others borrow the picture of the most similar one
    al = [(i, x, a, y) for i, q in enumerate(plan) for x, a, y in q['sprigs']]; F = np.array([((a - .5) * 9, math.cos(math.radians(y)) * .7, math.sin(math.radians(y)) * .7) for _, _, a, y in al]); r = np.random.default_rng(3); k = 40; c = F[r.choice(len(F), k, False)]
    for _ in range(20): z = ((F[:, None] - c[None]) ** 2).sum(2).argmin(1); c = np.array([F[z == j].mean(0) if (z == j).any() else F[r.integers(len(F))] for j in range(k)])
    D = ((F[:, None] - c[None]) ** 2).sum(2); rep = D.argmin(0); own = ((F[:, None] - F[rep][None]) ** 2).sum(2) + r.uniform(0, .25, (len(F), k)); own = own.argmin(1); sp0 = len(P)
    for j in rep: i, x, a, y = al[j]; P.append((sprig_patch(hs[i].sh, x, a, y, 1.10), hs[i]))
    # layout: the three shells stand upright side by side, ends and sprigs fill the strip below
    M = 3; size = np.array([(p.w * p.k, p.h * p.k) for p, _ in P]); B_ = [q['body'] for q in plan]; R_ = [i for i in range(len(P)) if i not in B_]; lo, hi, good = 20., 900., None
    for _ in range(16):
        s = math.sqrt(lo * hi); pos = [None] * len(P); x = 0
        for i in B_: pos[i] = (x, 0, True); x += size[i][1] * s + 2 * M
        y = max(size[i][0] for i in B_) * s + 2 * M; rest = atlas.pack(np.maximum(size[R_] * s, 2) + 2 * M, W, int(H - y)) if x <= W and y < H - 20 else None
        if rest is None: hi = s; continue
        for i, (a, b, rot) in zip(R_, rest): pos[i] = (a, b + y, rot)
        lo, good = s, (s, pos)
    s, pos = good; pic = np.zeros((H, W, 4), np.float32); full = np.zeros((H, W), bool); place = []; r = np.random.default_rng(9)
    if verbose: print(f'tea: {s:.0f} px/m', flush=True)
    for (p, h), (x0, y0, rot), sz in zip(P, pos, size):
        w, hh = sz * s; X, Y, w_, h_ = x0 + M, y0 + M, *((hh, w) if rot else (w, hh)); place.append((X, Y, w_, h_, rot)); ix0, ix1, iy0, iy1 = int(max(0, math.floor(X - 1))), int(min(W, math.ceil(X + w_ + 1))), int(max(0, math.floor(Y - 1))), int(min(H, math.ceil(Y + h_ + 1))); yy, xx = np.mgrid[iy0:iy1, ix0:ix1]; n = xx.size; acc = np.zeros((n, 3)); cnt = np.zeros(n); g = int(round(math.sqrt(spp)))
        O, Dn, FR = [], [], []
        for j in range(spp): a = (xx.ravel() + ((j % g) + r.random(n)) / g - X) / w_; b = (yy.ravel() + ((j // g) + r.random(n)) / g - Y) / h_; u, v = (b, 1 - a) if rot else (a, b); o, d, far = p.f(np.clip(u, 0, .99999), np.clip(v, 0, .99999)); O.append(o); Dn.append(d); FR.append(far)
        O, Dn, FR = np.concatenate(O), np.concatenate(Dn), np.concatenate(FR); q, u, v = h.rays(O, Dn, FR); q[(q >= h.nl) & p.cut] = -1; k = np.nonzero(q >= 0)[0]; eye = O[k] + unit(np.array([-14., -4., 4.])) * 12; eye[::2, 1] += 8; rad, _ = h.shade(q[k], u[k], v[k], Dn[k], p.row, eye, 3, n_sky, seed=int(r.integers(1e6))); t = k % n; cnt = np.bincount(t, minlength=n); acc = np.column_stack([np.bincount(t, np.minimum(rad[:, c], 4.0), n) for c in range(3)]) / cnt.clip(1)[:, None]; al_ = cnt / spp if p.cut else np.ones(n); A = np.column_stack([tone(acc, look.exposure), al_]).reshape(yy.shape + (4,)); pic[iy0:iy1, ix0:ix1] = A; full[iy0:iy1, ix0:ix1] = (cnt > 0).reshape(yy.shape)
    a = pic[..., 3].copy(); pic = atlas.spread(pic, full); pic[..., 3] = np.where(full, a, 0)
    for (p, h), (X, Y, w_, h_, rot) in zip(P, place):                            # shells are solid right up to their edges and a little beyond
        if not p.cut: pic[int(max(0, Y - 3)):int(Y + h_ + 3), int(max(0, X - 3)):int(X + w_ + 3), 3] = 1
    if verbose: print(f'tea: light {time.time() - t0:.0f} s', flush=True)

    def at(i, u, v):
        X, Y, w_, h_, rot = place[i]; u, v = np.asarray(u, float), np.asarray(v, float); return np.stack([X + (1 - v) * w_, Y + u * h_] if rot else [X + u * w_, Y + v * h_], -1)
    out = []; boxes = [cap_patch(hs[0].sh, 1).box]

    def model(name, q, nx, na, spr=True, extra=None):
        h = q['h']; sh = h.sh; V, T, A, AN = [], [], [], []; X, a0, v0, _ = P[q['body']][0].grid; a = nodes(na); vv = np.interp(a, a0, v0); xs = np.asarray(nx, float) if np.ndim(nx) else np.linspace(-HALF, HALF, nx + 1); nx = len(xs) - 1; us = (xs + HALF) / (2 * HALF); G = np.stack([sh.at(np.full(na + 1, x), a)[0] for x in xs])
        def tri(p, uv, w=(0, 0, 0)): T.append(np.arange(3) + 3 * len(T)); V.append(p); A.append(uv); AN.append(w)
        for i in range(nx):
            for j in range(na):
                c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]; p = [G[g] for g in c]; uv = [at(q['body'], us[g[0]], vv[g[1]]) for g in c]; dg = (0, 1, 2, 0, 2, 3) if (i + j) % 2 else (0, 1, 3, 1, 2, 3)
                for z in (0, 3): tri([p[g] for g in dg[z:z + 3]], [uv[g] for g in dg[z:z + 3]])
        y0, y1, z0, z1 = boxes[0]
        for side in (-1, 1):                                                   # rounded ends
            S = G[0] if side < 0 else G[-1]; m = np.array([side * (HALF + CAP), 0, .32]); uv = lambda p: at(caps[side], (p[1] - y0) / (y1 - y0), (z1 - p[2]) / (z1 - z0)); face = lambda c: tri(c if side > 0 else c[::-1], [uv(p) for p in (c if side > 0 else c[::-1])])
            if spr: Q = sh.cap(side, np.full(na + 1, .62), a)[0]; [(face([S[j], S[j + 1], Q[j + 1]]), face([S[j], Q[j + 1], Q[j]]), face([Q[j], Q[j + 1], m])) for j in range(na)]
            else: [face([S[j], S[j + 1], m]) for j in range(na)]
        if spr:
            for (x, a_, yaw) in q['sprigs']:
                j = sp0 + int(own[[i for i, z in enumerate(al) if z[0] == q['i'] and z[1:] == (x, a_, yaw)][0]]); p, s_, up, f = sprig(sh, x, a_, yaw); fl = r.random() < .5; g = [p - s_ * SW / 2, p + s_ * SW / 2, p + s_ * SW / 2 + up * SH_, p - s_ * SW / 2 + up * SH_]; uu = (1, 0, 0, 1) if fl else (0, 1, 1, 0); uv = [at(j, uu[i], (1, 1, 0, 0)[i]) for i in range(4)]
                for z in ((0, 1, 2), (0, 2, 3)): tri([g[i] for i in z], [uv[i] for i in z], [(0, 0, .20, .20)[i] for i in z])
        V, A = np.array(V, float), np.array(A, float); V = sh.turn(V); o = Baked(); o.V = V.reshape(-1, 3); o.tri = np.arange(len(V) * 3).reshape(-1, 3); o.at = A; o.uvt = A / np.array([W, H]); o.anim = np.column_stack([np.array(AN, np.float32).ravel(), np.zeros((len(AN) * 3, 2), np.float32)]) if spr else None; o.name = name; o.extras = dict(kind='hedge', span=3.0, **(extra or {})); o.box = o.V.min(0), o.V.max(0); o.cut = True; o.dens = s; o.rgba = pic; o.size = (W, H); o.mats = []; return o
    for i, q in enumerate(plan):
        q['i'] = i; ex = dict(angle=ARC, radius=round(RAD, 3)) if q['h'].sh.bend else {}; out.append(model(q['name'], q, NX, NA, True, ex))
    for i, q in enumerate(plan): out.append(model(q['name'] + '_far', q, FAR, 4, False, dict(angle=ARC, radius=round(RAD, 3)) if q['h'].sh.bend else {}))
    if verbose: print('tea:', {m.name: len(m.tri) for m in out}, f'{time.time() - t0:.0f} s', flush=True)
    return out


def bake_skin(look, W=1024, H=1024, spp=4, n_sky=40, seed=19, flush=.95):
    """Unrolled surface of an endless hedge for maps that draw their hedges themselves: u = metres along the row / 3 (repeats), v = 0 … 1 from
    the front foot over the top to the back foot. The light is in the picture. → (H, W, 3) 0 … 1."""
    sh = Shape(seed); h = Hedge(sh, seed, look, flush, 1.0, wrap=True); yy, xx = np.mgrid[0:H, 0:W]; n = W * H; r = np.random.default_rng(5); out = np.zeros((n, 3)); cnt = np.zeros(n); g = int(round(math.sqrt(spp)))
    for j in range(spp): u = (xx.ravel() + ((j % g) + r.random(n)) / g) / W; v = 1 - (yy.ravel() + ((j // g) + r.random(n)) / g) / H; P, N = sh.at(-HALF + 2 * HALF * u, v); p, a, b = h.rays(P + N * .115, -N, np.full(n, .30)); k = np.nonzero(p >= 0)[0]; eye = P[k] + unit(np.array([-14., -4., 4.])) * 12; eye[::2, 1] += 8; rad, _ = h.shade(p[k], a[k], b[k], -N[k], True, eye, 3, n_sky, seed=j + 1); cnt += np.bincount(k, minlength=n); out += np.column_stack([np.bincount(k, np.minimum(rad[:, c], 4.0), n) for c in range(3)])
    import atlas as A
    pic = np.concatenate([tone(out / cnt.clip(1)[:, None], look.exposure), (cnt > 0)[:, None]], 1).reshape(H, W, 4).astype(np.float32); return A.spread(pic, (cnt > 0).reshape(H, W))[..., :3]
