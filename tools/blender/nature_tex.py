"""Leaf atlases of the nature kit: every sprite is modelled needle by needle / leaf by leaf, rendered from above under flat
light, then packed. Sprites are cached as .npy in WORK/sprites, so single ones can be redone:
    python tools/blender/nature_tex.py fir_bough_a fir_side ...      (no names = everything that is missing)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nature_common import *

SPR = os.path.join(WORK, 'sprites')


# ------------------------------------------------------------------------------------------------------- needles and twigs
class Soup:
    """Collects triangles with per-vertex colours."""

    def __init__(self): self.V, self.F, self.C, self.n = [], [], [], 0

    def add(self, V, F, C):
        V = np.asarray(V, float).reshape(-1, 3); self.V.append(V); self.F.append(np.asarray(F, np.int64).reshape(-1, 3) + self.n)
        self.C.append(np.broadcast_to(np.asarray(C, float), (len(V), 3))); self.n += len(V)

    def obj(self, name='sprite'):
        return fast_mesh(name, np.concatenate(self.V), np.concatenate(self.F), np.concatenate(self.C), material=flat_material())


def blades(soup, B, D, U, L, W, C0, C1, bend=0.12):
    """Flat pointed blades (needles): base points B, directions D, face normals U, lengths L, widths W, colours base -> tip."""
    n = len(B); S = unit(np.cross(D, U)); U = np.cross(S, D); L = np.reshape(L, (-1, 1)); W = np.reshape(W, (-1, 1)) / 2
    m = B + D * L * 0.62 + U * L * bend * 0.5
    V = np.stack([B - S * W * 0.6, B + S * W * 0.6, m - S * W, m + S * W, B + D * L - U * L * bend * 0.2], 1)
    F = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]])[None] + np.arange(n)[:, None, None] * 5
    C = np.stack([C0, C0, (C0 + C1) / 2, (C0 + C1) / 2, C1], 1)
    soup.add(V.reshape(-1, 3), F.reshape(-1, 3), C.reshape(-1, 3))


def stick(soup, P, r0, r1, col, sides=5):
    P = np.asarray(P, float); T, N, B = path_frames(P); a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    r = np.linspace(r0, r1, len(P))[:, None, None]
    V = P[:, None] + r * (np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * B[:, None])
    i, j = np.meshgrid(np.arange(len(P) - 1), np.arange(sides), indexing='ij'); k = (j + 1) % sides
    a_, b_, c_, d_ = i * sides + j, i * sides + k, (i + 1) * sides + j, (i + 1) * sides + k
    F = np.concatenate([np.stack([a_, b_, d_], -1).reshape(-1, 3), np.stack([a_, d_, c_], -1).reshape(-1, 3)])
    soup.add(V.reshape(-1, 3), F, col)


def along(P, s):
    """Points and tangents at arc lengths s of a polyline."""
    P = np.asarray(P, float); d = np.linalg.norm(np.diff(P, axis=0), axis=1); L = np.concatenate([[0], np.cumsum(d)])
    i = np.clip(np.searchsorted(L, s, side='right') - 1, 0, len(P) - 2); f = ((s - L[i]) / np.maximum(d[i], 1e-9))[:, None]
    T = unit(np.gradient(P, axis=0))
    return P[i] * (1 - f) + P[i + 1] * f, unit(T[i] * (1 - f) + T[i + 1] * f)


def plen(P): return float(np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1).sum())


class Conifer:
    """Flat fir spray: axis -> laterals -> twigs, all clad in needles. +X out along the bough, +Z towards the viewer."""

    def __init__(self, seed, needle=0.036, width=0.0056, density=760, dark='#1f4229', light='#7a9e4e', wood='#6b5238', young=0.14, spread=1.0):
        self.r = np.random.default_rng(seed); self.s = Soup(); self.paths = []; self.needle, self.width, self.density = needle, width, density
        self.dark, self.light, self.wood, self.young, self.spread = hexlin(dark), hexlin(light), hexlin(wood), young, spread

    def needles(self, P, start=0.0, size=1.0, fresh=1.0, up=(0, 0, 1)):
        """Clads path P from arc length start; the last `young` metres carry bright new growth."""
        r = self.r; L = plen(P); n = int((L - start) * self.density); self.paths.append(np.asarray(P))
        if n < 4: return
        s = start + (L - start) * np.sort(r.random(n)); B, T = along(P, s); tip = np.clip((s - (L - self.young)) / self.young, 0, 1)
        end = np.clip((L - s) / (self.needle * 1.1), 0, 1)                    # needles close up around the bud
        up = np.asarray(up, float); S = unit(np.cross(T, up)); Up = np.cross(S, T)
        phi = np.where(r.random(n) < 0.55, r.choice([-1, 1], n) * r.normal(1.2, 0.35, n), r.normal(0, 0.75, n)) * self.spread   # combed to the sides, the rest on top
        a = np.radians(r.normal(52, 9, n)) * (0.35 + 0.65 * end)
        R = np.cos(phi)[:, None] * Up + np.sin(phi)[:, None] * S
        D = unit(np.cos(a)[:, None] * T + np.sin(a)[:, None] * R + r.normal(0, 0.07, (n, 3)))
        l = self.needle * size * r.normal(1, 0.12, n) * (0.72 + 0.28 * end)
        shade = r.normal(1, 0.16, n)[:, None]; t = (tip * fresh * 0.85 + r.random(n) * 0.12)[:, None]
        c = (self.dark * (1 - t) + self.light * t) * np.clip(shade, 0.55, 1.5)
        blades(self.s, B + R * 0.001, D, unit(R + Up * 0.8), l, self.width * size * r.normal(1, 0.1, n), c * 0.85, c * 1.12)

    def curve(self, p, d, L, bend, n=7, wob=0.03, lift=0.0):
        """Path from p along d that turns towards direction `bend` on its way."""
        d, b = unit(d), unit(bend); P = [np.asarray(p, float)]; h = L / (n - 1); q = self.r.normal(0, wob, 3) * np.array([1, 1, 0.5])
        for i in range(n - 1):
            t = (i + 0.5) / (n - 1); v = unit(d * (1 - t * 0.55) + b * t * 0.55 + q * math.sin(t * 5)); v[2] += lift * (t - 0.4); P.append(P[-1] + unit(v) * h)
        return np.array(P)

    def spray(self, P, half, bare=0.10, node=0.30, angle=58, wood=0.012, fresh=1.0, size=1.0, layer=0.02, peak=0.30, droop=0.0, rough=0.16, strong=0.0, twig=0.31, close=0.108):
        """A bough: main axis P with whole feathers as laterals (up to `half` metres long), one or two pairs per year's growth
        `node`. strong: chance of a lateral that competes with the main axis. twig, close: length and spacing of its twigs."""
        r = self.r; L = plen(P); up = np.array([0, 0, 1.0])
        stick(self.s, P, wood, wood * 0.22, self.wood * r.uniform(0.85, 1.1), 6)
        self.needles(P, L * (bare + 0.12), size, fresh)
        s = L * bare + r.uniform(0, node * 0.3); k = 0
        while s < L - 0.05:
            t = s / L; env = smooth(-0.10, peak, t) ** 0.8 * np.clip((1 - t) / (1 - peak), 0, 1) ** 0.8
            for side in (-1, 1):
                big = r.random() < strong and 0.1 < t < 0.6
                l = half * env * (r.uniform(1 - rough, 1 + rough) * (1.0 if k % 2 == 0 else r.uniform(0.45, 0.75)) + (0.35 if big else 0)) + 0.06
                q, T = along(P, np.array([min(s + r.normal(0, node * 0.08), L * 0.985)])); T = T[0]; S = np.cross(up, T) * side
                a = math.radians(angle + r.normal(0, 5) - 14 * t - (12 if big else 0)); z = r.normal(0, 0.018) + layer * r.uniform(-1, 1)
                d = unit(T * math.cos(a) + S * math.sin(a) + up * (z * 3 + droop * 0.4))
                C = self.curve(q[0], d, l, unit(T * 1.0 + S * 0.5 + up * droop), n=9, wob=0.05, lift=r.normal(-0.02, 0.05) + droop * 0.25); C[:, 2] += np.linspace(0, z, len(C))
                self.feather(C, min(l * 0.46, twig), close, side, fresh, size, r.random() < 0.22 and l > 0.4)
            s += node * 0.5 * r.uniform(0.85, 1.2) * (0.72 + 0.4 * (1 - t)); k += 1

    def feather(self, P, half, close, side, fresh, size, deep):
        """Lateral with twigs on both sides; on the long ones the twigs carry short twiglets again (deep = 1)."""
        r = self.r; L = plen(P); up = np.array([0, 0, 1.0]); stick(self.s, P, 0.0018 + 0.0035 * min(L, 0.8), 0.0011, self.wood * r.uniform(0.8, 1.1), 4)
        self.needles(P, min(0.02, L * 0.1), size, fresh); s = 0.03 + r.uniform(0, 0.03)
        while s < L - 0.03:
            t = s / L; env = smooth(-0.30, 0.25, t) * np.clip((1 - t) / 0.7, 0, 1) ** 0.7
            for sd in (-1, 1):
                l = half * env * r.uniform(0.72, 1.18) * (1.06 if sd == side else 0.92) + 0.028
                q, T = along(P, np.array([min(s + r.normal(0, 0.008), L * 0.98)])); T = T[0]; S = np.cross(up, T) * sd
                a = math.radians(r.normal(50, 5)); d = unit(T * math.cos(a) + S * math.sin(a) + up * r.normal(0.02, 0.10))
                C = self.curve(q[0], d, l, T, n=5, lift=r.normal(0, 0.06))
                if deep and l > 0.17: self.feather(C, 0.075, 0.075, sd, fresh, size * 0.96, 0)
                else: self.needles(C, 0.0, size * 0.95, fresh)
            s += close * r.uniform(0.8, 1.2) * (1.35 if deep else 1.0)


def snow_on(c, amount=0.40, r0=0.012, r1=0.030, seed=3, rime=0.35, res=0.0035):
    """Snow lying on the twigs of a Conifer as one soft height field, and rime on the needles next to it.
    amount: share of the twig length covered."""
    from scipy.ndimage import gaussian_filter as gf, distance_transform_edt as edt
    r = np.random.default_rng(seed); B, R = [], []; th = np.quantile(noise(np.random.default_rng(1).uniform(0, 40, (4000, 3))), 1 - amount)
    for P in c.paths:
        L = plen(P); s = np.arange(0.0, L, 0.006); q, T = along(P, s); k = noise(q * [11, 11, 3] + 7.3, seed) + 0.40 * noise(q * 35, seed + 1); on = k > th; q, k = q[on], k[on]
        if len(q): B.append(q); R.append((r0 + (r1 - r0) * np.clip((k - th) * 2.2, 0, 1)) * (1.2 if L > 0.45 else 1.0))
    B, R = np.concatenate(B), np.concatenate(R); lo, hi = B[:, :2].min(0) - 0.08, B[:, :2].max(0) + 0.08; n = np.ceil((hi - lo) / res).astype(int); H = np.full(n, -9.0)
    for (x, y, z), q in zip(B, R):
        m = int(q / res) + 1; i, j = int((x - lo[0]) / res), int((y - lo[1]) / res); I, J = np.mgrid[i - m:i + m + 1, j - m:j + m + 1]; d2 = ((I + 0.5) * res + lo[0] - x) ** 2 + ((J + 0.5) * res + lo[1] - y) ** 2
        h = np.where(d2 < q * q, z + 0.010 + np.sqrt(np.maximum(q * q - d2, 0)) * 0.7, -9.0); s_ = H[i - m:i + m + 1, j - m:j + m + 1]; np.maximum(s_, h, out=s_)
    M = gf((H > -1).astype(float), 1.6) > 0.5; w = gf(M.astype(float), 2.5) + 1e-6; h = gf(np.where(M & (H > -1), H, 0) * M, 2.5) / w; e = edt(M) * res
    X, Y = np.meshgrid((np.arange(n[0]) + 0.5) * res + lo[0], (np.arange(n[1]) + 0.5) * res + lo[1], indexing='ij'); q3 = np.stack([X, Y, np.zeros_like(X)], -1)
    h = h + 0.012 * np.sqrt(np.clip(e / 0.022, 0, 1)) - 0.012 + 0.004 * noise(q3 * 40, 5); V = np.stack([X, Y, h], -1).reshape(-1, 3); F = grid_faces(n[0], n[1]); F = F[M.ravel()[F].all(1)][:, :]
    used = np.unique(F); mp = np.full(len(V), -1); mp[used] = np.arange(len(used)); F = mp[F]; V = V[used]
    t = M.T                                                                # rime: needles near the snow turn white
    D = edt(~M) * res
    for i, (v, cc) in enumerate(zip(c.s.V, c.s.C)):
        if len(v) % 5: continue
        tip = v.reshape(-1, 5, 3)[:, 4, :2]; ij = np.clip(((tip - lo) / res).astype(int), 0, n - 1); d = D[ij[:, 0], ij[:, 1]]; w = np.clip(1 - d / 0.03, 0, 1) * rime + (r.random(len(tip)) < 0.06) * 0.4; w = np.repeat(w, 5)[:, None]
        c.s.C[i] = cc * (1 - w) + hexlin('#dfe7ef') * w
    c.s.smooth = fast_mesh('snow', V, F, colors=np.tile(hexlin('#e9eef5'), (len(V), 1)), smooth_shade=True, material=flat_material()) if len(F) else None
    return c


# ----------------------------------------------------------------------------------------------------------------- sprites
SPRITES = {}
def sprite(rect, px, **kw):
    def deco(f): SPRITES[f.__name__] = (f, rect, px, kw); return f
    return deco


def _snowy(seed, amount=0.40, **kw):
    c = Conifer(seed, dark='#22432b', light='#5f8445'); c.spray(_axis(2.62), kw.pop('half', 0.74), **kw); return snow_on(c, amount).s


def _axis(L, sag=0.02): return smooth_path([(0, 0, 0), (L * 0.33, 0, sag), (L * 0.67, 0, sag * 0.6), (L, 0, -sag)], 24)


@sprite((0, -0.72, 2.70, 0.72), (1024, 546))
def fir_bough_a():
    c = Conifer(11); c.spray(_axis(2.62), 0.78)
    return c.s


@sprite((0, -0.72, 2.70, 0.72), (1024, 546))
def fir_bough_b():
    c = Conifer(29); c.spray(_axis(2.62), 0.66, layer=0.03, peak=0.40, rough=0.28, angle=52, strong=0.35)
    return c.s


@sprite((0, -0.42, 2.0, 0.16), (1024, 297))
def fir_side():                                                           # the bough seen from its side: twigs hang from the axis
    c = Conifer(41); c.spray(_axis(1.94, 0.04), 0.62, layer=0.05, node=0.20, droop=-0.75, wood=0.010)
    c.s.V = [np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1) for v in c.s.V]
    return c.s


@sprite((0, -0.36, 1.05, 0.36), (512, 351))
def fir_sprig():
    c = Conifer(53); c.spray(_axis(1.0, 0.01), 0.40, bare=0.03, node=0.20, wood=0.006, layer=0.015, peak=0.34, twig=0.13, close=0.07)
    return c.s


@sprite((0, -0.72, 2.70, 0.72), (1024, 546))
def snow_bough_a(): return _snowy(11, 0.40)


@sprite((0, -0.72, 2.70, 0.72), (1024, 546))
def snow_bough_b(): return _snowy(29, 0.36, half=0.66, layer=0.03, peak=0.40, rough=0.28, angle=52, strong=0.35)


@sprite((0, -0.42, 2.0, 0.16), (1024, 297))
def snow_side():
    c = Conifer(41, dark='#22432b', light='#5f8445'); c.spray(_axis(1.94, 0.04), 0.62, layer=0.05, node=0.20, droop=-0.75, wood=0.010); snow_on(c, 0.34)
    c.s.V = [np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1) for v in c.s.V]; c.s.smooth.rotation_euler = (-math.pi / 2, 0, 0)
    return c.s


@sprite((0, -0.36, 1.05, 0.36), (512, 351))
def snow_sprig():
    c = Conifer(53, dark='#22432b', light='#5f8445'); c.spray(_axis(1.0, 0.01), 0.40, bare=0.03, node=0.20, wood=0.006, layer=0.015, peak=0.34, twig=0.13, close=0.07); return snow_on(c, 0.40, 0.012, 0.026).s


@sprite((0, -0.20, 1.80, 0.20), (900, 200))
def fir_dead():                                                           # bare lower branch with a few lichen beards
    c = Conifer(67); r = c.r; up = np.array([0, 0, 1.0]); P = smooth_path([(0, 0, 0), (0.6, 0.02, 0), (1.2, -0.02, 0), (1.76, 0.03, 0)], 20)
    grey, lich = hexlin('#7d7266'), hexlin('#93a083'); stick(c.s, P, 0.016, 0.004, grey, 6); s = 0.15
    while s < 1.72:
        for sd in (-1, 1):
            if r.random() < 0.25: continue
            q, T = along(P, np.array([s])); l = r.uniform(0.06, 0.26) * (1.1 - s / 2.2); a = math.radians(r.normal(62, 14))
            C = c.curve(q[0], unit(T[0] * math.cos(a) + np.cross(up, T[0]) * sd * math.sin(a)), l, T[0], n=6, wob=0.25); stick(c.s, C, 0.0065, 0.002, grey * r.uniform(0.8, 1.15), 4)
            for u in np.arange(0.3, 0.95, 0.035 / l):
                q2, T2 = along(C, np.array([u * l])); l2 = r.uniform(0.02, 0.08); C2 = c.curve(q2[0], unit(T2[0] * 0.6 + np.cross(up, T2[0]) * r.choice([-1, 1]) + up * r.normal(0, 0.2)), l2, T2[0], n=4, wob=0.3)
                stick(c.s, C2, 0.0035, 0.0015, grey * r.uniform(0.8, 1.2), 3)
                if r.random() < 0.3:                                      # beard lichen
                    n = 14; B = np.tile(C2[-1], (n, 1)); D = unit(r.normal(0, 1, (n, 3)) * [1, 1, 0.3]); k = np.tile(lich, (n, 1)) * r.uniform(0.8, 1.15, (n, 1)); blades(c.s, B, D, np.tile(up, (n, 1)), r.uniform(0.01, 0.03, n), np.full(n, 0.004), k, k)
        s += r.uniform(0.05, 0.12)
    return c.s


# ----------------------------------------------------------------------------------------------------------- broad leaves
def leaf_shape(outline, nu=18, nv=9, fold=0.22, curl=0.18, wave=0.0, waves=7, veins=8, vein_angle=0.55, vein=0.22, petiole=0.08, tooth=0.0):
    """Leaf of length 1 along +X, face up +Z. outline: list of (t, half width). Returns V, F, shade (brightness with veins)."""
    t = np.linspace(0, 1, nu); s = np.linspace(-1, 1, nv); o = np.array(outline, float); from scipy.interpolate import PchipInterpolator as P
    w = np.clip(P(o[:, 0], o[:, 1])(t), 0, None); T, S = np.meshgrid(t, s, indexing='ij'); Wd = w[:, None]
    edge = 1 + tooth * np.where(np.arange(nu)[:, None] % 2, 1, -1) * (np.abs(S) > 0.9)
    X = petiole + (1 - petiole) * T; Y = S * Wd * edge
    Z = np.abs(S) * Wd * fold - curl * T ** 2 * 0.6 + wave * np.sin(T * waves * math.pi + (S > 0) * 1.3) * np.abs(S) ** 2 * Wd
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    q = (T - vein_angle * np.abs(S) * Wd / max(w.max(), 1e-6) * 0.45) * veins; f = np.abs(q - np.round(q)); side = np.clip(1 - f / 0.16, 0, 1) * (np.abs(S) < 0.92) * (T > 0.04)
    mid = np.clip(1 - np.abs(S) * Wd / 0.018, 0, 1); shade = 1 + vein * side + vein * 1.6 * mid - 0.10 * (1 - side) * (np.abs(S) > 0.5)
    F = grid_faces(nu, nv)
    # petiole as a thin strip
    n = len(V); V = np.vstack([V, [[0, -0.008, 0], [0, 0.008, 0], [petiole * 1.1, -0.008, 0], [petiole * 1.1, 0.008, 0]]]); F = np.vstack([F, [[n, n + 2, n + 3], [n, n + 3, n + 1]]])
    return V, F, np.concatenate([shade.ravel(), np.full(4, 1.35)])


def put_leaves(soup, shape, B, D, U, L, col, col_edge=None, wide=1.0):
    """Instances of one leaf shape: base points, directions, face normals, lengths, colours (one per leaf)."""
    V, F, sh = shape; m, n = len(B), len(V); D = unit(D); S = unit(np.cross(U, D)); U = np.cross(D, S); L = np.reshape(np.broadcast_to(L, (m,)), (-1, 1, 1))
    P = B[:, None] + L * (V[None, :, :1] * D[:, None] + V[None, :, 1:2] * wide * S[:, None] + V[None, :, 2:] * U[:, None])
    c = np.asarray(col)[:, None] * sh[None, :, None]
    if col_edge is not None: c = c * (1 - (V[None, :, 0:1] ** 3) * 0.5) + np.asarray(col_edge) * (V[None, :, 0:1] ** 3) * 0.5
    soup.add(P.reshape(-1, 3), (F[None] + np.arange(m)[:, None, None] * n).reshape(-1, 3), c.reshape(-1, 3))


class Twig:
    """Branching spray with leaves, drawn in the XY plane, +Z towards the viewer."""

    def __init__(self, seed, shape, wood='#6d5a48'): self.r = np.random.default_rng(seed); self.s = Soup(); self.shape = shape; self.wood = hexlin(wood)

    def branch(self, p, a, L, bend=0.0, n=9, wob=0.10, z=0.0):
        """Curved path starting at p in direction angle a (radians in the XY plane)."""
        r = self.r; P = [np.asarray(p, float)]; k = r.normal(0, wob)
        for i in range(n - 1):
            t = (i + 0.5) / (n - 1); b = a + bend * t + k * math.sin(3.0 * t + 0.5) + r.normal(0, wob * 0.25); P.append(P[-1] + np.array([math.cos(b), math.sin(b), z * (0.6 - t)]) * L / (n - 1))
        return np.array(P)

    def leaves(self, P, step, L, colors, angle=52, flat=0.35, start=0.1, both=True, taper=0.35, jitter=0.10, droop=0.0, end=True, wide=1.0):
        """Leaves along a twig, alternating left and right. colors: two hex colours to pick between."""
        r = self.r; T = plen(P); s = np.arange(start * T, T, step); m = len(s)
        if not m: return
        s = np.clip(s + r.normal(0, step * 0.15, m), 0, T); B, D = along(P, s); up = np.array([0, 0, 1.0]); S = unit(np.cross(up, D)); sd = np.where(np.arange(m) % 2, 1, -1) * (1 if r.random() < 0.5 else -1)
        a = np.radians(r.normal(angle, 8, m)); d = D * np.cos(a)[:, None] + S * (sd * np.sin(a))[:, None] + up * (r.normal(0.02, jitter, m) - droop)[:, None]
        U = unit(up + r.normal(0, flat, (m, 3))); q = s / T; l = L * r.normal(1, 0.12, m) * (1 - taper * np.clip((q - 0.55) / 0.45, 0, 1) ** 2) * (0.75 + 0.25 * np.clip(q / 0.2, 0, 1))
        if end: B = np.vstack([B, P[-1:]]); d = np.vstack([d, D[-1:] + up * 0.05]); U = np.vstack([U, up + r.normal(0, flat, 3)]); l = np.append(l, L * 0.8); m += 1
        c0, c1 = hexlin(colors[0]), hexlin(colors[1]); k = np.clip(r.beta(1.6, 1.6, m), 0, 1)[:, None]; c = (c0 * (1 - k) + c1 * k) * r.normal(1, 0.10, (m, 1))
        put_leaves(self.s, self.shape, B + up * r.normal(0, 0.006, (m, 1)), d, unit(U), l, c, wide=wide)


BEECH = dict(outline=[(0, 0), (0.12, 0.16), (0.38, 0.30), (0.62, 0.27), (0.85, 0.12), (1, 0)], wave=0.10, waves=8, veins=8, fold=0.30)
POPLAR = dict(outline=[(0, 0.02), (0.05, 0.20), (0.20, 0.42), (0.36, 0.42), (0.62, 0.22), (0.85, 0.07), (1, 0)], veins=5, fold=0.18, petiole=0.28, vein_angle=0.8)
OLIVE = dict(outline=[(0, 0), (0.15, 0.055), (0.5, 0.095), (0.8, 0.06), (1, 0)], nu=9, nv=5, veins=1, vein=0.30, fold=0.45, curl=0.10, petiole=0.05)


def _beech(seed):
    c = Twig(seed, leaf_shape(**BEECH), '#75675a'); r = c.r; G = ('#3c6824', '#719c3b')
    A = c.branch((-0.02, 0, 0), 0.0, 1.10, bend=r.normal(0, 0.12), n=16, wob=0.05); stick(c.s, A, 0.0065, 0.002, c.wood); c.leaves(A, 0.050, 0.125, G, start=0.10)
    k = 1 if r.random() < 0.5 else -1
    for t in np.linspace(0.03, 0.88, 16):
        k = -k; q, T = along(A, np.array([t * plen(A)])); a = math.atan2(T[0][1], T[0][0]) + k * math.radians(r.normal(56 - 14 * t, 7)); L = 0.56 * (0.78 + 0.22 * smooth(0, 0.3, t)) * (1 - t) ** 0.45 * r.uniform(0.82, 1.12) + 0.08
        B = c.branch(q[0], a, L, bend=-k * r.uniform(0.1, 0.5), z=r.normal(0, 0.15)); stick(c.s, B, 0.0032, 0.0012, c.wood, 4); c.leaves(B, 0.050, 0.122, G, start=0.10)
        if L > 0.3:
            for u in (0.3, 0.55, 0.75):
                kk = r.choice([-1, 1]); q2, T2 = along(B, np.array([u * L])); C = c.branch(q2[0], math.atan2(T2[0][1], T2[0][0]) + kk * r.uniform(0.7, 1.0), L * 0.42, z=r.normal(0, 0.25)); stick(c.s, C, 0.002, 0.001, c.wood, 3); c.leaves(C, 0.052, 0.112, G, start=0.2)
    return c.s


@sprite((-0.02, -0.64, 1.26, 0.64), (560, 560))
def beech_a(): return _beech(5)


@sprite((-0.02, -0.64, 1.26, 0.64), (560, 560))
def beech_b(): return _beech(18)


@sprite((-0.02, -0.43, 1.36, 0.43), (700, 436))
def poplar_a():                                                           # steep twigs with shiny, long-stalked leaves
    c = Twig(23, leaf_shape(**POPLAR), '#8a7a64'); r = c.r; G = ('#44722a', '#86ab48'); A = c.branch((-0.02, 0, 0), 0, 1.24, bend=0.05, n=16, wob=0.04); stick(c.s, A, 0.007, 0.002, c.wood); c.leaves(A, 0.038, 0.118, G, start=0.1, flat=0.5, angle=60)
    k = 1
    for t in np.linspace(0.02, 0.86, 18):
        k = -k; q, T = along(A, np.array([t * plen(A)])); L = 0.58 * (1 - t) ** 0.5 * r.uniform(0.75, 1.1) + 0.06; B = c.branch(q[0], k * math.radians(r.normal(36, 5)), L, bend=-k * r.uniform(0.25, 0.5), z=r.normal(0, 0.18)); stick(c.s, B, 0.0035, 0.0012, c.wood, 4)
        c.leaves(B, 0.036, 0.112, G, start=0.10, flat=0.55, angle=62)
        if L > 0.3: q2, T2 = along(B, np.array([0.4 * L])); C = c.branch(q2[0], math.atan2(T2[0][1], T2[0][0]) - k * 0.6, L * 0.5, z=0.2); c.leaves(C, 0.045, 0.105, G, start=0.2, flat=0.55, angle=60)
    return c.s


@sprite((-0.02, -0.46, 0.94, 0.46), (500, 480))
def olive_a():
    c = Twig(31, leaf_shape(**OLIVE), '#8d8574'); r = c.r; G = ('#4a5c38', '#7a895c'); SIL = ('#8f9d83', '#b0bba2'); A = c.branch((-0.02, 0, 0), 0, 0.86, bend=0.05, n=14, wob=0.06); stick(c.s, A, 0.006, 0.0015, c.wood)
    def pair(P, step, L, start):
        for off, g in ((0, G), (step * 0.5, G), (step * 0.3, SIL)): c.leaves(P, step * (1.0 if g is G else 2.6), L, g, start=start + off / max(plen(P), 1e-3), angle=46, flat=0.6, jitter=0.25, taper=0.4, wide=1.15)
    pair(A, 0.030, 0.105, 0.08); k = 1
    for t in np.linspace(0.03, 0.9, 19):
        k = -k; q, T = along(A, np.array([t * plen(A)])); L = 0.44 * (0.8 + 0.2 * smooth(0, 0.25, t)) * (1 - t) ** 0.5 * r.uniform(0.75, 1.15) + 0.07; B = c.branch(q[0], math.atan2(T[0][1], T[0][0]) + k * math.radians(r.normal(52 - 14 * t, 7)), L, bend=-k * r.uniform(-0.1, 0.4), z=r.normal(0, 0.3), wob=0.12); stick(c.s, B, 0.003, 0.001, c.wood, 4); pair(B, 0.028, 0.100, 0.06)
    return c.s


@sprite((0, -0.36, 1.36, 0.36), (760, 402))
def cypress_a():                                                          # upright plume of scale-leaved twigs
    c = Conifer(71, needle=0.017, width=0.0060, density=1500, dark='#2a4a2c', light='#6d9150', young=0.055, spread=1.2); r = c.r; up = np.array([0, 0, 1.0])
    P = _axis(1.30, 0.01); stick(c.s, P, 0.010, 0.002, c.wood); c.needles(P, 0.2)
    def plume(P, half, close, lev):
        L = plen(P); s = 0.03
        while s < L - 0.02:
            t = s / L
            for sd in (-1, 1):
                l = half * smooth(-0.15, 0.25, t) * (1 - t) ** 0.6 * r.uniform(0.7, 1.2) + 0.03; q, T = along(P, np.array([s + r.normal(0, close * 0.2)])); T = T[0]; S = np.cross(up, T) * sd; a = math.radians(r.normal(30, 6))
                C = c.curve(q[0], unit(T * math.cos(a) + S * math.sin(a) + up * r.normal(0.03, 0.14)), l, T, n=6, lift=r.normal(0, 0.05))
                c.needles(C, 0.0, 0.95)
                if lev and l > 0.09: plume(C, l * 0.36, 0.034, lev - 1)
            s += close * r.uniform(0.75, 1.2)
    plume(P, 0.52, 0.062, 1)
    return c.s


def finish(a, gain=1.0, exposure=1.0, sharpen=1.0):
    """Premultiplied render -> straight alpha, brightness restored, firmer alpha."""
    a = unpremultiply(a); a[..., :3] *= exposure; a[..., 3] = np.clip((a[..., 3] - 0.5) * sharpen + 0.5, 0, 1) if sharpen != 1 else a[..., 3]
    a[..., 3] = np.clip(a[..., 3] * gain, 0, 1)
    return a


def make(name, samples=None, ss=2):
    import bkit
    f, rect, px, kw = SPRITES[name]; t = time.time(); bkit.reset(); so = f()
    n = sum(len(x) for x in so.F); so.V = [np.concatenate(so.V)]; V = so.V[0]; kw = dict(kw)
    if kw.pop('fit', True):                                                # nothing may touch the border of the picture (except the stalk at x = 0)
        k = [(b - 0.012 * (rect[2] - rect[0])) / m for b, m in ((rect[2], V[:, 0].max()), (rect[3], V[:, 1].max()), (-rect[1], -V[:, 1].min())) if m > 1e-6 and b > 0]
        V[:, :2] *= [min(1, k[0]), min(1, *k[1:])]
    so.F, so.C = [np.concatenate(so.F)], [np.concatenate(so.C)]; so.obj(); post = kw.pop('post', {})
    a = finish(render_sprite(rect, px, samples=samples or kw.pop('samples', 24), ss=ss, **kw), **post)
    os.makedirs(SPR, exist_ok=True); np.save(os.path.join(SPR, name + '.npy'), a.astype(np.float32))
    save_png(os.path.join(SPR, name + '.png'), on_bg(a))
    print(f'{name}: {n} tris, {time.time() - t:.1f} s, cover {a[..., 3].mean():.2f}, mean colour {lin2srgb((a[..., :3] * a[..., 3:]).sum((0, 1)) / a[..., 3].sum()) * 255}')


# ----------------------------------------------------------------------------------------------------------------- atlases
# name: ((width, height), { sprite: (x, y, w, h) in pixels, y down })
ATLAS = {
    'LEAF_fir': ((1024, 1024), {'fir_bough_a': (0, 0, 1024, 384), 'fir_bough_b': (0, 388, 1024, 356), 'fir_side': (0, 748, 636, 180),
                                'fir_sprig': (640, 748, 384, 276), 'fir_dead': (0, 932, 636, 92)}),
    'LEAF_firsnow': ((1024, 1024), {'snow_bough_a': (0, 0, 1024, 384), 'snow_bough_b': (0, 388, 1024, 356), 'snow_side': (0, 748, 636, 180),
                                    'snow_sprig': (640, 748, 384, 276), 'fir_dead': (0, 932, 636, 92)}),
    'LEAF_broad': ((1024, 1024), {'beech_a': (0, 0, 508, 508), 'beech_b': (512, 0, 512, 508), 'poplar_a': (0, 512, 560, 300), 'olive_a': (564, 512, 460, 440),
                                  'cypress_a': (0, 816, 560, 208)}),
}
_cache = {}


def load(name):
    if name not in _cache: _cache[name] = np.load(os.path.join(SPR, name + '.npy')).astype(float)
    return _cache[name]


def resize(a, w, h):
    """Area-correct resize of a straight-alpha linear image (works premultiplied)."""
    from PIL import Image
    p = np.concatenate([a[..., :3] * a[..., 3:], a[..., 3:]], -1)
    if (p.shape[1], p.shape[0]) != (w, h):
        p = np.stack([np.asarray(Image.fromarray(p[..., k].astype(np.float32), 'F').resize((w, h), Image.LANCZOS)) for k in range(4)], -1)
    p = np.clip(p, 0, None); return unpremultiply(p)


def pack(name):
    (W, H), place = ATLAS[name]; out = np.zeros((H, W, 4))
    for k, (x, y, w, h) in place.items(): out[y:y + h, x:x + w] = bleed(resize(load(k), w, h))
    # colour below everything that is still empty
    return bleed(out) if len(place) else out


def grade(a, gain=(1, 1, 1), sat=1.0, clarity=0.0, radius=5, open_=0.0, open_radius=3):
    """Colour and contrast of a packed atlas. clarity: local contrast of the brightness at `radius` pixels, so the picture keeps
    its structure in the smaller mipmaps; open_: the same for the alpha, which keeps the gaps between twigs open."""
    from scipy.ndimage import gaussian_filter as gf
    a = a.copy(); c, al = a[..., :3], a[..., 3]; l = (c * [0.2126, 0.7152, 0.0722]).sum(-1, keepdims=True); c = np.clip(l + (c - l) * sat, 0, None)
    if clarity:
        g = np.log(l[..., 0] + 0.01); w = gf(al, radius) + 1e-3; g0 = gf(g * al, radius) / w; k = np.clip(np.exp(clarity * (g - g0)), 0.35, 1.9) * al + (1 - al)
        c = c * k[..., None]
    if open_: a[..., 3] = np.clip(al + open_ * (al - gf(al, open_radius)) * (al < 0.995), 0, 1)
    a[..., :3] = c * np.array(gain); return a


GRADE = {'LEAF_firsnow': dict(gain=(1.05, 1.05, 1.05), clarity=0.25, radius=6, open_=0.5), 'LEAF_broad': dict(gain=(1.15, 1.12, 1.1), clarity=0.35, radius=6, open_=0.3), 'LEAF_fir': dict(gain=(1.3, 1.3, 1.35), clarity=0.55, radius=6, open_=0.5)}
QUALITY = {}


def images(names):
    """{ atlas name: WebP bytes } for the atlases among the material names."""
    out = {}
    for n in sorted(names):
        if n not in ATLAS: continue
        a = grade(pack(n), **GRADE.get(n, {})); f = os.path.join(WORK, n.lower() + '.webp'); b = webp_bytes(a, **QUALITY.get(n, {}))
        open(f, 'wb').write(b); save_png(os.path.join(WORK, n.lower() + '.png'), on_bg(a)); save_png(os.path.join(WORK, n.lower() + '.rgba.png'), a); out[n] = b; print(f'{n}: {len(b) / 1024:.0f} KB')
    return out


if __name__ == '__main__':
    names = [a for a in sys.argv[1:] if not a.startswith('-')]
    for n in names or [k for k in SPRITES if not os.path.exists(os.path.join(SPR, k + '.npy'))]: make(n)
