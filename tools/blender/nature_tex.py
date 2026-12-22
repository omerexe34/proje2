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

    def __init__(self, seed, needle=0.036, width=0.0056, density=760, dark='#1f4229', light='#7a9e4e', wood='#6b5238', young=0.14, spread=1.0, open=52):
        self.r = np.random.default_rng(seed); self.s = Soup(); self.paths = []; self.needle, self.width, self.density, self.open = needle, width, density, open
        self.dark, self.light, self.wood, self.young, self.spread = hexlin(dark), hexlin(light), hexlin(wood), young, spread

    def needles(self, P, start=0.0, size=1.0, fresh=1.0, up=(0, 0, 1)):
        """Clads path P from arc length start; the last `young` metres carry bright new growth."""
        r = self.r; L = plen(P); n = int((L - start) * self.density); self.paths.append(np.asarray(P))
        if n < 4: return
        s = start + (L - start) * np.sort(r.random(n)); B, T = along(P, s); tip = np.clip((s - (L - self.young)) / self.young, 0, 1)
        end = np.clip((L - s) / (self.needle * 1.1), 0, 1)                    # needles close up around the bud
        up = np.asarray(up, float); S = unit(np.cross(T, up)); Up = np.cross(S, T)
        phi = np.where(r.random(n) < 0.55, r.choice([-1, 1], n) * r.normal(1.2, 0.35, n), r.normal(0, 0.75, n)) * self.spread   # combed to the sides, the rest on top
        a = np.radians(r.normal(self.open, 9, n)) * (0.35 + 0.65 * end)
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


    def shoots(self, P, half, year=0.22, step=0.046, angle=55, peak=0.16, power=0.85, rough=0.20, weak=0.52, lift=0.05, fresh=1.0, wood=0.0034, sub=0.080, bare=0.0, tail=0.04):
        """Side twigs of a fir spray the way it grows: at the end of every `year` a pair of strong twigs that branch again,
        weaker ones in between. The uneven rim with its gaps is what makes the picture read as a fir from 20 m."""
        r = self.r; L = plen(P); up = np.array([0, 0, 1.0]); stick(self.s, P, wood, wood * 0.35, self.wood * r.uniform(0.85, 1.1), 5); self.needles(P, max(bare, 0.01) * L, 1.0, fresh)
        s = max(L * bare, 0.02) + r.uniform(0, step * 0.6); node = r.uniform(0.35, 0.75) * year
        while s < L - 0.028:
            t = s / L; env = half * np.interp(t, [0, peak, 1], [0.55, 1, 0]) ** power + tail; strong = s >= node
            if strong: node += year * r.uniform(0.85, 1.15) * (1.05 - 0.35 * t)
            for sd in (-1, 1):
                l = env * (r.uniform(1 - rough, 1 + rough * 0.6) if strong else weak * r.uniform(0.6, 1.35))
                if not strong and r.random() < 0.10: continue
                q, T = along(P, np.array([np.clip(s + r.normal(0, step * 0.16), 0, L * 0.99)])); T = T[0]; S = np.cross(up, T) * sd; a = math.radians(angle - 12 * t + r.normal(0, 5) - (5 if strong else 0))
                d = unit(T * math.cos(a) + S * math.sin(a) + up * r.normal(lift, 0.09)); C = self.curve(q[0], d, l, unit(T + S * 0.25), n=6, wob=0.06, lift=r.normal(0, 0.05))
                if l > 0.13:                                                # twiglets
                    stick(self.s, C, 0.0018, 0.0009, self.wood * r.uniform(0.8, 1.1), 3); u = 0.045 + r.uniform(0, 0.02)
                    while u < l - 0.035:
                        for e in (-1, 1):
                            l2 = min(sub, 0.55 * (l - u)) * r.uniform(0.65, 1.2) + 0.012; q2, T2 = along(C, np.array([u + r.normal(0, 0.006)])); T2 = T2[0]; S2 = np.cross(up, T2) * e; b = math.radians(r.normal(52, 6)); self.needles(self.curve(q2[0], unit(T2 * math.cos(b) + S2 * math.sin(b) + up * r.normal(0.03, 0.12)), l2, T2, n=4), 0.0, 0.94, fresh)
                        u += step * r.uniform(0.85, 1.25) * 1.12
                self.needles(C, 0.0, 0.97, fresh)
            s += step * r.uniform(0.8, 1.2)


def snow_on(c, amount=0.62, r0=0.014, r1=0.034, seed=3, rime=0.30, res=0.0032, reach=0.55, thick=0.020):
    """Snow lying on a Conifer: one soft height field that follows the twigs, broad near the axis and torn at the rim, where the
    green tips stick out; rime on the needles next to it. amount: share of the twig length covered; reach: how far out it lies."""
    from scipy.ndimage import gaussian_filter as gf, distance_transform_edt as edt
    r = np.random.default_rng(seed); B, R = [], []; Y = max(np.abs(np.concatenate(c.paths)[:, 1]).max(), 0.05)
    for P in c.paths:
        L = plen(P); s = np.arange(0.0, L, 0.005); q, T = along(P, s); far = np.abs(q[:, 1]) / Y; k = noise(q * [9, 9, 3] + 7.3, seed) * 0.55 + 0.30 * noise(q * 30, seed + 1) + (reach - far) * 0.9 + (0.25 if L > 0.45 else 0) - 0.55 * smooth(0.55, 1.0, s / L) * (L < 0.45); on = k > 0.45 - amount; q, k = q[on], k[on]
        if len(q): B.append(q); R.append((r0 + (r1 - r0) * np.clip((k - 0.45 + amount) * 1.3, 0, 1)) * (1.25 if L > 0.45 else 1.0))
    B, R = np.concatenate(B), np.concatenate(R); lo, hi = B[:, :2].min(0) - 0.08, B[:, :2].max(0) + 0.08; n = np.ceil((hi - lo) / res).astype(int); H = np.full(n, -9.0)
    for (x, y, z), q in zip(B, R):
        m = int(q / res) + 1; i, j = int((x - lo[0]) / res), int((y - lo[1]) / res); I, J = np.mgrid[i - m:i + m + 1, j - m:j + m + 1]; d2 = ((I + 0.5) * res + lo[0] - x) ** 2 + ((J + 0.5) * res + lo[1] - y) ** 2
        h = np.where(d2 < q * q, z + 0.010 + np.sqrt(np.maximum(q * q - d2, 0)) * 0.7, -9.0); s_ = H[i - m:i + m + 1, j - m:j + m + 1]; np.maximum(s_, h, out=s_)
    M = gf((H > -1).astype(float), 2.2) > 0.48; w = gf((M & (H > -1)).astype(float), 3.0) + 1e-4; h = gf(np.where(M & (H > -1), np.clip(H, -0.05, 0.09), 0.0), 3.0) / w; e = edt(M) * res; h = np.where(M, np.clip(h, -0.05, 0.09), 0)
    X, Y_ = np.meshgrid((np.arange(n[0]) + 0.5) * res + lo[0], (np.arange(n[1]) + 0.5) * res + lo[1], indexing='ij'); q3 = np.stack([X, Y_, np.zeros_like(X)], -1)
    h = h + thick * np.sqrt(np.clip(e / 0.045, 0, 1)) - thick * 0.5 + 0.006 * noise(q3 * 22, 5) + 0.003 * noise(q3 * 55, 6); V = np.stack([X, Y_, h], -1).reshape(-1, 3); F = grid_faces(n[0], n[1]); F = F[M.ravel()[F].all(1)][:, :]
    used = np.unique(F); mp = np.full(len(V), -1); mp[used] = np.arange(len(used)); F = mp[F]; V = V[used]
    D = edt(~M) * res                                                     # rime: needles near the snow turn white
    for i, (v, cc) in enumerate(zip(c.s.V, c.s.C)):
        if len(v) % 5: continue
        tip = v.reshape(-1, 5, 3)[:, 4, :2]; ij = np.clip(((tip - lo) / res).astype(int), 0, n - 1); d = D[ij[:, 0], ij[:, 1]]; w = np.clip(1 - d / 0.025, 0, 1) * rime + (r.random(len(tip)) < 0.05) * 0.4; w = np.repeat(w, 5)[:, None]
        c.s.C[i] = cc * (1 - w) + hexlin('#dfe7ef') * w
    if len(F): fast_mesh('snow', V, F, colors=np.tile(hexlin('#eef2f7'), (len(V), 1)), smooth_shade=True, material=flat_material())
    return c


# ----------------------------------------------------------------------------------------------------------------- sprites
SPRITES = {}
def sprite(rect, px, **kw):
    def deco(f): SPRITES[f.__name__] = (f, rect, px, kw); return f
    return deco


def _axis(L, sag=0.02): return smooth_path([(0, 0, 0), (L * 0.33, 0, sag), (L * 0.67, 0, sag * 0.6), (L, 0, -sag)], 24)


FIR = dict(needle=0.0215, width=0.0032, density=1350, dark='#25452a', light='#7c9f4e', wood='#6f5840', young=0.045, open=44)
SNOWFIR = dict(FIR, dark='#27432f', light='#648550')
FAN, SPINE = (0, -0.32, 1.12, 0.32), (0, -0.24, 2.40, 0.24)


def _fan(seed, bend=0.0, look=FIR, **kw):
    """A side spray, 1.08 m long: what hangs left and right of a bough."""
    c = Conifer(seed, **look); c.shoots(smooth_path([(0, 0, 0), (0.36, 0.012 * bend, 0.02), (0.72, -0.020 * bend, 0.012), (1.08, 0.03 * bend, -0.015)], 22), **{**dict(half=0.40), **kw}); return c


def _spine(seed, look=FIR):
    """The middle of a bough: bare wood near the trunk, short twigs, a full tip."""
    c = Conifer(seed, **look); c.shoots(_axis(2.34, 0.02), half=0.235, year=0.30, step=0.046, angle=58, peak=0.62, power=0.65, weak=0.66, wood=0.0095, bare=0.09, sub=0.07); return c


FANS = {'a': (101, 1.0, {}), 'b': (109, -1.4, dict(half=0.36, peak=0.30, rough=0.28, year=0.27)), 'c': (127, 1.8, dict(half=0.41, peak=0.10, rough=0.24, weak=0.45, angle=54, year=0.21)), 'd': (131, -0.6, dict(half=0.31, peak=0.36, weak=0.62, angle=50))}


@sprite(FAN, (560, 320))
def fir_fan_a(): return _fan(*FANS['a'][:2], **FANS['a'][2]).s


@sprite(FAN, (560, 320))
def fir_fan_b(): return _fan(*FANS['b'][:2], **FANS['b'][2]).s


@sprite(FAN, (560, 320))
def fir_fan_c(): return _fan(*FANS['c'][:2], **FANS['c'][2]).s


@sprite(FAN, (560, 320))
def fir_fan_d(): return _fan(*FANS['d'][:2], **FANS['d'][2]).s


@sprite(SPINE, (1024, 205))
def fir_spine(): return _spine(149).s


@sprite((0, -0.25, 1.0, 0.25), (460, 230))
def fir_top():                                                            # the leader: upright shoots in whorls
    c = Conifer(163, **FIR); c.shoots(smooth_path([(0, 0, 0), (0.5, 0.006, 0), (0.98, 0, 0)], 20), half=0.20, year=0.27, step=0.075, angle=50, peak=0.06, power=0.9, weak=0.34, wood=0.006, sub=0.05); return c.s


def _snow(k, amount): return snow_on(_fan(*FANS[k][:2], look=SNOWFIR, **FANS[k][2]), amount, seed=3 + ord(k)).s


@sprite(FAN, (560, 320))
def snow_fan_a(): return _snow('a', 0.62)


@sprite(FAN, (560, 320))
def snow_fan_b(): return _snow('b', 0.70)


@sprite(FAN, (560, 320))
def snow_fan_c(): return _snow('c', 0.58)


@sprite(FAN, (560, 320))
def snow_fan_d(): return _snow('d', 0.74)


@sprite(SPINE, (1024, 205))
def snow_spine(): return snow_on(_spine(149, SNOWFIR), 0.72, 0.016, 0.040, reach=0.7).s


@sprite((0, -0.25, 1.0, 0.25), (460, 230))
def snow_top():
    c = Conifer(163, **SNOWFIR); c.shoots(smooth_path([(0, 0, 0), (0.5, 0.006, 0), (0.98, 0, 0)], 20), half=0.20, year=0.27, step=0.075, angle=50, peak=0.06, power=0.9, weak=0.34, wood=0.006, sub=0.05); return snow_on(c, 0.45, 0.010, 0.024).s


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
                    n = 9; q3, _ = along(C2, r.uniform(0, l2, n)); g = unit(np.array([0.5, r.choice([-1.0, 1.0]), 0])); D = unit(g + r.normal(0, 0.22, (n, 3))); k = np.tile(lich, (n, 1)) * r.uniform(0.75, 1.1, (n, 1)); blades(c.s, q3, D, np.tile(up, (n, 1)), r.uniform(0.02, 0.055, n), np.full(n, 0.0032), k, k)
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
    c = Twig(23, leaf_shape(**POPLAR), '#8a7a64'); r = c.r; G = ('#426b2f', '#7d9d4d'); A = c.branch((-0.02, 0, 0), 0, 1.24, bend=0.05, n=16, wob=0.04); stick(c.s, A, 0.007, 0.002, c.wood); c.leaves(A, 0.038, 0.118, G, start=0.1, flat=0.5, angle=60)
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


# ------------------------------------------------------------------------------------------------- meadow plants, seen from the side
# Upright plants: +X right, +Y up, +Z towards the viewer. Fronds and reeds grow along +X like the boughs.
def grass_blades(soup, r, B, D, L, W, C0, C1, sag=0.8, n=10, fold=0.35, twist=0.5, down=(0, -1.0, 0)):
    """Bent, folded grass blades. B, D: base points and start directions; sag: how far the tips bend over; C0, C1: colours at base and tip."""
    m = len(B); down = np.asarray(down, float); L = np.broadcast_to(L, (m,)); W = np.broadcast_to(W, (m,)); sag = np.broadcast_to(sag, (m,)); t = np.linspace(0, 1, n); P = [np.asarray(B, float)]; T = [unit(D)]
    for k in range(1, n): d = unit(T[0] + down * (sag * t[k] ** 1.7)[:, None]); P.append(P[-1] + d * (L / (n - 1))[:, None]); T.append(d)
    P, T = np.stack(P, 1), np.stack(T, 1); face = unit(np.array([0, 0, 1.0]) + r.normal(0, twist, (m, 1, 3))); S = unit(np.cross(T, face)); N = np.cross(S, T); w = np.interp(t, [0, 0.15, 0.45, 0.75, 1], [0.55, 0.85, 1.0, 0.72, 0.04])[None, :, None] * W[:, None, None] / 2
    V = np.stack([P - S * w, P - N * w * fold * 2, P + S * w], 2).reshape(m, -1, 3); f = grid_faces(n, 3); c = np.asarray(C0)[:, None] * (1 - t[None, :, None]) + np.asarray(C1)[:, None] * t[None, :, None]
    c = np.repeat(c[:, :, None], 3, 2) * np.array([1.06, 0.86, 1.0])[None, None, :, None]; soup.add(V.reshape(-1, 3), (f[None] + np.arange(m)[:, None, None] * n * 3).reshape(-1, 3), c.reshape(-1, 3)); return P


def tones(r, n, a, b, var=0.12):
    """n colours between two hex tones, each a little brighter or darker."""
    k = r.beta(1.5, 1.5, n)[:, None]; return (hexlin(a) * (1 - k) + hexlin(b) * k) * np.clip(r.normal(1, var, (n, 1)), 0.5, 1.5)


def ear(soup, r, P, start, step, L, W, a, b, angle=24, awn=0.0, n=2):
    """Seed head on the upper end of the stalk P: overlapping grains, optionally with long awns."""
    T = plen(P); s = np.arange(start * T, T, step); B, D = along(P, s); m = len(s)
    for k in range(n):
        S = np.cross(D, [0, 0, 1.0]) * (1 if k % 2 else -1); d = unit(D * math.cos(math.radians(angle)) + S * math.sin(math.radians(angle)) + r.normal(0, 0.12, (m, 3))); taper = np.interp(s / T, [start, start + 0.3 * (1 - start), 1], [0.7, 1, 0.6])
        c = tones(r, m, a, b); up = np.tile([0, 0, 1.0], (m, 1)) + r.normal(0, 0.4, (m, 3)); blades(soup, B, d, unit(up), L * taper, np.full(m, W), c * 0.85, c * 1.1, bend=0.25)
        if awn: blades(soup, B + d * L * 0.5, unit(d + D * 0.8 + r.normal(0, 0.1, (m, 3))), unit(up), awn * r.uniform(0.7, 1.1, m), np.full(m, 0.0016), c, c * 1.25)


def tuft(seed, n=150, spread=0.10, h=(0.20, 0.44), w=0.0085, lean=0.34, sag=0.9, dark='#33501f', mid='#6e9238', tip='#a2b95a', dry=0.06, straw=('#b79f63', '#d6c48c'), fold=0.35):
    """Fan of grass blades growing from a clump."""
    r = np.random.default_rng(seed); so = Soup(); x = np.clip(r.normal(0, 0.55, n), -1.3, 1.3); B = np.column_stack([x * spread, r.uniform(-0.015, 0.0, n), r.normal(0, spread * 0.6, n)]); a = x * lean * 0.8 + r.normal(0, lean * 0.75, n)
    D = np.column_stack([np.sin(a), np.cos(a), r.normal(0, 0.28, n)]); L = r.uniform(h[0], h[1], n) * (1.10 - 0.25 * np.abs(x)) * (0.75 + 0.35 * r.random(n)); c0, c1 = tones(r, n, dark, mid), tones(r, n, mid, tip); k = r.random(n) < dry; s = tones(r, n, *straw); c0[k], c1[k] = s[k] * 0.8, s[k]
    grass_blades(so, r, B, D, L, w * r.uniform(0.7, 1.2, n), c0, c1, sag=np.abs(r.normal(sag, 0.35, n)), fold=fold); return so, r


def stalks(so, r, n, h, spread, lean, col, wd=0.0026, sag=0.25):
    """Thin stalks for seed heads and flowers; returns their paths."""
    x = (np.arange(n) + 0.5) / n * 2 - 1 + r.normal(0, 0.5 / n, n); x = x[r.permutation(n)]; out = []
    for i in range(n):
        a = x[i] * lean + r.normal(0, lean * 0.25); L = r.uniform(*h) * (1.05 - 0.18 * abs(x[i])); d = unit(np.array([math.sin(a), math.cos(a), r.normal(0, 0.25)])); P = [np.array([x[i] * spread, 0, r.normal(0, spread * 0.6)])]; g = r.uniform(0.3, 1.0) * sag
        for k in range(14): t = (k + 0.5) / 14; P.append(P[-1] + unit(d + np.array([d[0] * 0.6, -1, 0]) * g * t * t) * L / 14)
        P = np.array(P); stick(so, P, wd, wd * 0.55, tones(r, 1, *col)[0], 5); out.append(P)
    return out


def meadow(seed, n=330, W=0.37, h=(0.10, 0.36), w=0.0072, tufts=9, sag=0.85, dark='#4b6529', mid='#7d9a41', tip='#b0bd68', cool='#6f9350', dry=0.10, straw=('#b9a468', '#d6c691'), fan=1.0, low=0.30, tall=0.10):
    """A strip of meadow, seen a little from above: tufts of fine blades that fan out and bend over. Those behind are darker and
    stand higher in the picture; a dense layer of short ones hides all feet, so the card ends in a soft, uneven edge."""
    r = np.random.default_rng(seed); so = Soup(); xc = (np.arange(tufts) + 0.5) / tufts * 2 - 1 + r.normal(0, 0.35 / tufts, tufts); zc = r.permutation(np.linspace(-1, 1, tufts)); hc = r.uniform(0.72, 1.12, tufts) * (1.04 - 0.45 * np.abs(xc) ** 2.2); lc = xc * 0.16 + r.normal(0, 0.10, tufts)
    k = r.integers(0, tufts, n); short = r.random(n) < low; u = r.normal(0, 1, n); x = xc[k] * W * 0.93 + u * np.where(short, 0.045, 0.020); z = np.clip(zc[k] + r.normal(0, 0.22, n), -1, 1); back = 0.5 - 0.5 * z
    L = (h[0] + (h[1] - h[0]) * r.beta(2.0, 1.9, n)) * hc[k] * np.where(r.random(n) < tall, 1.30, 1.0); L = np.where(short, r.uniform(0.045, 0.11, n) * (1.1 - 0.4 * np.abs(x / W)), L); a = lc[k] + u * 0.20 * fan + r.normal(0, 0.15, n) * fan
    B = np.column_stack([x, -0.014 + 0.050 * back * r.uniform(0.5, 1.2, n) + 0.030 * np.abs(x / W) ** 2.5, z * 0.05]); D = np.column_stack([np.sin(a), np.cos(a), r.normal(0, 0.20, n)])
    c0, c1 = tones(r, n, dark, mid, 0.09), tones(r, n, mid, tip, 0.11); q = r.random(n) < 0.30; c1[q] = tones(r, int(q.sum()), cool, mid, 0.10); q = r.random(n) < dry; t = tones(r, n, *straw); c0[q] = c0[q] * 0.5 + t[q] * 0.4; c1[q] = t[q]
    sh = (0.42 + 0.62 * (1 - back) ** 0.8) * np.where(short, 0.80, 1.0); sh = sh[:, None]; grass_blades(so, r, B, D, L, w * r.uniform(0.55, 1.30, n) * np.where(short, 0.9, 1.0), c0 * sh * 0.80, c1 * sh, sag=np.abs(r.normal(sag, 0.35, n)) * np.clip(L / h[1] * 1.5, 0.4, 1.4), n=9, fold=0.30, twist=0.6); return so, r


@sprite((-0.42, -0.01, 0.42, 0.50), (680, 413))
def grass_a(): return meadow(3)[0]


@sprite((-0.40, -0.01, 0.40, 0.60), (640, 488))
def grass_b():
    so, r = meadow(8, 270, 0.34, (0.10, 0.32), 0.0066, 8, 0.80, dark='#526c2e', mid='#84a048', tip='#b9c474', dry=0.14)
    for P in stalks(so, r, 13, (0.32, 0.60), 0.27, 0.24, ('#8b9550', '#b3b072'), wd=0.0024, sag=0.6): ear(so, r, P, r.uniform(0.66, 0.76), 0.0065, 0.018, 0.0056, '#a0955c', '#c9bd86', angle=17)
    return so


@sprite((-0.42, -0.01, 0.42, 0.50), (680, 413))
def grass_dry_a(): return meadow(15, 330, 0.37, (0.09, 0.36), 0.0068, 9, 1.15, dark='#7c6838', mid='#b79a60', tip='#dfcb96', cool='#8f8d52', dry=0.25, straw=('#c9b37a', '#e3d3a2'), fan=1.25)[0]


@sprite((-0.40, -0.01, 0.40, 0.64), (640, 520))
def grass_dry_b():
    so, r = meadow(22, 250, 0.33, (0.09, 0.30), 0.0060, 8, 0.95, dark='#7e6a3c', mid='#b69a62', tip='#dccb9a', cool='#8c8a50', dry=0.25, straw=('#c9b37a', '#e3d3a2'), fan=1.15)
    for P in stalks(so, r, 14, (0.36, 0.62), 0.25, 0.26, ('#b89d62', '#d3bd86'), wd=0.0024, sag=0.55): ear(so, r, P, r.uniform(0.70, 0.80), 0.0072, 0.020, 0.0062, '#bf9f63', '#e2cf9c', angle=17, awn=0.050)
    return so


@sprite((0, -0.23, 2.25, 0.23), (1024, 210))
def reeds_a():                                                            # growth along +X
    r = np.random.default_rng(31); so = Soup(); up = np.array([0, 0, 1.0]); shape = leaf_shape([(0, 0.018), (0.12, 0.034), (0.45, 0.036), (0.8, 0.018), (1, 0)], nu=22, nv=5, fold=0.5, curl=0.25, petiole=0.0, veins=1, vein=0.12)
    for i in range(7):
        y = (i - 3) / 3 * 0.075 + r.normal(0, 0.008); L = r.uniform(1.55, 2.0); d = np.array([1, (i - 3) * 0.018 + r.normal(0, 0.02), 0]); P = np.array([[0, y, r.normal(0, 0.03)]]) + np.outer(np.linspace(0, L, 24), unit(d)) + np.outer(np.linspace(0, 1, 24) ** 2, [0, (i - 3) * 0.012, 0]); stick(so, P, 0.0055, 0.0022, tones(r, 1, '#8f9550', '#b9ac68')[0], 6)
        s = np.arange(0.22, L * 0.90, r.uniform(0.15, 0.19)); B, D = along(P, s); m = len(s); sd = np.where(np.arange(m) % 2, 1, -1); a = np.radians(r.normal(27, 6, m)); dd = D * np.cos(a)[:, None] + np.column_stack([0 * a, sd * np.sin(a), r.normal(0, 0.15, m)]); c = tones(r, m, '#55752f', '#94a552'); put_leaves(so, shape, B, dd, unit(up + r.normal(0, 0.3, (m, 3))), r.uniform(0.30, 0.46, m) * (1 - 0.25 * s / L), c, hexlin('#c2ae6c'))
        if i in (0, 2, 3, 5):                                             # feathery plume
            q = P[-1]; k = 230; t = np.sort(r.random(k)); B = q + np.outer(t * 0.24 - 0.06, unit(d)) + np.column_stack([0 * t, np.sin(t * 5 + i) * 0.004, 0 * t]); sd = r.choice([-1, 1], k); a = np.radians(r.normal(24, 9, k)); D = np.column_stack([np.cos(a), sd * np.sin(a), r.normal(0, 0.2, k)]); c = tones(r, k, '#7d6048', '#bfa07c'); blades(so, B, unit(D), np.tile(up, (k, 1)) + r.normal(0, 0.4, (k, 3)), r.uniform(0.03, 0.075, k) * np.interp(t, [0, 0.3, 1], [0.8, 1.15, 0.5]), np.full(k, 0.0036), c * 0.9, c * 1.2, bend=0.3)
    return so


# ------------------------------------------------------------------------------------------------------------------- flowers
PETAL = leaf_shape([(0, 0.05), (0.25, 0.11), (0.7, 0.155), (0.92, 0.10), (1, 0.03)], nu=9, nv=5, fold=0.15, curl=-0.10, petiole=0.0, veins=1, vein=0.06)
ROUND = leaf_shape([(0, 0.05), (0.3, 0.24), (0.65, 0.36), (0.9, 0.24), (1, 0.05)], nu=9, nv=7, fold=0.10, curl=0.25, petiole=0.0, veins=3, vein=0.10)
LANCE = leaf_shape([(0, 0.03), (0.25, 0.10), (0.55, 0.12), (0.85, 0.05), (1, 0)], nu=14, nv=5, fold=0.35, curl=0.3, petiole=0.05, veins=6, vein=0.12)


def dome(so, r, c, n, R, h, col, bumps=70):
    """Flower centre: a low dome set with little beads."""
    n = unit(n); a, b = path_frames(np.array([c, c + n * 0.01]))[1:]; a, b = a[0], b[0]; i = np.arange(bumps) + 0.5; q = np.sqrt(i / bumps); ph = i * 2.39996; X = c + np.outer(R * q * np.cos(ph), a) + np.outer(R * q * np.sin(ph), b) + np.outer(h * (1 - q ** 2), n); k = tones(r, bumps, *col, var=0.10) * (0.75 + 0.35 * q[:, None])
    for e in range(3): blades(so, X, unit(n + r.normal(0, 0.5, (bumps, 3))), np.tile(unit(a + b * (e - 1)), (bumps, 1)) + n * 0.2, np.full(bumps, R * 0.30), np.full(bumps, R * 0.26), k, k * 1.15, bend=0)


def daisy(so, r, c, n, R, petals, col, eye, droop=0.1, disc=0.30, shape=PETAL, wide=1.0, bumps=60):
    """Flower head at c that faces n."""
    n = unit(n); a, b = path_frames(np.array([c, c + n * 0.01]))[1:]; a, b = a[0], b[0]; ph = np.arange(petals) / petals * 2 * math.pi + r.normal(0, 0.06, petals); D = np.outer(np.cos(ph), a) + np.outer(np.sin(ph), b); dr = r.normal(droop, 0.07, petals)[:, None]
    put_leaves(so, shape, c + D * R * disc * 0.7, unit(D - n * dr), unit(n + D * dr), R * (1 - disc * 0.7) * r.uniform(0.9, 1.06, petals), tones(r, petals, *col, var=0.05), wide=wide); dome(so, r, c + n * R * 0.03, n, R * disc, R * 0.14, eye, bumps)


def basal(so, r, n, L, col, shape=LANCE, lean=0.9, spread=0.06, wide=1.0):
    """Leaves around the foot of a plant."""
    a = np.linspace(-1, 1, n) * lean + r.normal(0, 0.12, n); D = np.column_stack([np.sin(a), np.cos(a), r.normal(0.1, 0.35, n)]); B = np.column_stack([np.sin(a) * spread, 0 * a, r.normal(0, spread * 0.5, n)]); put_leaves(so, shape, B, unit(D), unit(np.column_stack([-np.cos(a) * 0.4, np.sin(np.abs(a)) * 0.5, np.ones(n)]) + r.normal(0, 0.3, (n, 3))), r.uniform(*L, n), tones(r, n, *col), wide=wide)


def facing(r, P, tilt=0.55, up=0.55): return unit(np.array([r.normal(0, tilt) + (P[-1][0]) * 1.4, up + r.normal(0, 0.2), 1.0]))


@sprite((-0.27, -0.01, 0.27, 0.50), (560, 529))
def flowers_yellow():                                                     # leopard's bane
    r = np.random.default_rng(4); so, _ = tuft(41, 60, 0.12, (0.10, 0.26), 0.007, 0.55, 0.9); basal(so, r, 17, (0.12, 0.22), ('#3f6a2c', '#7fa148'), wide=1.7, spread=0.08); P_ = stalks(so, r, 11, (0.24, 0.44), 0.10, 0.52, ('#5d7d38', '#86a04e'), wd=0.0030, sag=0.2)
    for P in P_:
        daisy(so, r, P[-1], facing(r, P), r.uniform(0.032, 0.040), 21, ('#f0b90f', '#ffd93a'), ('#c98508', '#e8a915'), droop=r.uniform(-0.1, 0.35)); q, T = along(P, np.array([plen(P) * 0.45])); put_leaves(so, LANCE, q, T + np.array([[r.choice([-1, 1]) * 0.9, 0, 0.2]]), np.array([[0, 0.3, 1.0]]), 0.07, tones(r, 1, '#4b7431', '#84a54c'), wide=1.8)
    return so


@sprite((-0.27, -0.01, 0.27, 0.42), (560, 446))
def flowers_white():                                                      # chamomile
    r = np.random.default_rng(6); so, _ = tuft(43, 60, 0.13, (0.08, 0.22), 0.0055, 0.6, 0.8)
    for P in stalks(so, r, 19, (0.18, 0.37), 0.13, 0.60, ('#5f8040', '#8ba45a'), wd=0.0022, sag=0.2):
        daisy(so, r, P[-1], facing(r, P), r.uniform(0.024, 0.030), 15, ('#f2f0e8', '#fffdf6'), ('#e0a010', '#ffcf2e'), droop=r.uniform(-0.05, 0.5), disc=0.36); T = plen(P); s = np.arange(0.12 * T, 0.75 * T, 0.018); B, D = along(P, s); m = len(s)
        for k in range(5): a = r.uniform(-1.2, 1.2, m); L = r.uniform(0.02, 0.05, m); blades(so, B, unit(D * np.cos(a)[:, None] + np.column_stack([np.sin(a), 0 * a, r.normal(0, 0.5, m)])), np.tile([0, 0, 1.0], (m, 1)) + r.normal(0, 0.4, (m, 3)), L, np.full(m, 0.0026), tones(r, m, '#4c7034', '#7f9d50'), tones(r, m, '#7f9d50', '#a3b86a'))
    return so


@sprite((-0.24, -0.01, 0.24, 0.56), (500, 594))
def flowers_purple():                                                     # larkspur-like spikes
    r = np.random.default_rng(9); so, _ = tuft(47, 60, 0.10, (0.12, 0.28), 0.007, 0.45, 0.8); basal(so, r, 12, (0.12, 0.20), ('#446b36', '#7c9a54'), spread=0.06)
    for P in stalks(so, r, 10, (0.34, 0.54), 0.09, 0.40, ('#5a7640', '#7d8f55'), wd=0.0030, sag=0.12):
        T = plen(P); st = r.uniform(0.42, 0.5); s = np.arange(st * T, T, 0.0085); B, D = along(P, s); m = len(s); k = np.interp(s / T, [st, 0.6, 0.9, 1.0], [0.9, 1.0, 0.55, 0.25])
        for i in range(m):
            a = i * 2.4; n = unit(np.array([math.sin(a), 0.35, 0.55 + 0.6 * math.cos(a)])); c = B[i] + n * 0.016 * k[i] + r.normal(0, 0.002, 3); R = 0.0185 * k[i]; b1 = unit(np.cross(n, [0.1, 1, 0])); b2 = np.cross(n, b1); ph = np.arange(5) * 1.2566 + r.uniform(0, 6); DD = np.outer(np.cos(ph), b1) + np.outer(np.sin(ph), b2)
            if n[2] < -0.1: continue
            put_leaves(so, ROUND, np.tile(c, (5, 1)), unit(DD + n * 0.35), unit(n - DD * 0.3), R, tones(r, 5, '#6a3fb0', '#a878dc', var=0.10)); blades(so, np.tile(c, (3, 1)), unit(n + r.normal(0, 0.3, (3, 3))), np.tile(b1, (3, 1)), np.full(3, R * 0.5), np.full(3, 0.003), np.tile(hexlin('#efe6ff'), (3, 1)), np.tile(hexlin('#fff6d0'), (3, 1)))
        q, T2 = along(P, np.array([0.18, 0.3]) * T); put_leaves(so, LANCE, q, T2 + np.array([[0.9, 0, 0.2], [-0.9, 0, 0.2]]), np.tile([0, 0.3, 1.0], (2, 1)), 0.08, tones(r, 2, '#4d7238', '#80a056'))
    return so


_lobes = [(0, 0.03)] + [x for i in range(7) for t, w in [(0.06 + i * 0.125, 0.16 + 0.10 * math.sin(math.pi * (i + 0.8) / 7.5)), (0.125 + i * 0.125, 0.035)] for x in [(t, w)]] + [(1.0, 0)]
THISTLE = leaf_shape(_lobes, nu=90, nv=7, fold=0.45, curl=0.25, petiole=0.0, veins=8, vein=0.30, vein_angle=0.2)


@sprite((-0.27, -0.01, 0.27, 0.94), (400, 704))
def thistle_a():
    r = np.random.default_rng(12); so = Soup(); G = ('#5a7349', '#93a47a'); z = np.array([0, 0, 1.0]); basal(so, r, 15, (0.20, 0.32), G, shape=THISTLE, lean=1.25, spread=0.02, wide=1.15)
    M = smooth_path([(0, 0, 0), (0.012, 0.3, 0), (-0.008, 0.6, 0.0), (0.006, 0.80, 0)], 20); stick(so, M, 0.0075, 0.0045, hexlin('#7f8f62'), 7); heads = [(M, 1.12)]
    for i, t in enumerate((0.36, 0.48, 0.60, 0.70, 0.80)):
        q, T = along(M, np.array([t * plen(M)])); sd = 1 if i % 2 else -1; L = 0.34 * (1.15 - t) + 0.10; B = [q[0]]; d = unit(np.array([sd * 0.85, 0.75, r.normal(0, 0.3)]))
        for k in range(10): B.append(B[-1] + unit(d + np.array([0, 1.0, 0]) * (k / 10)) * L / 10)
        B = np.array(B); stick(so, B, 0.0046, 0.0032, hexlin('#7f8f62'), 6); heads.append((B, r.uniform(0.8, 0.98)))
    for P, k in heads:                                                    # stem leaves with spines
        T = plen(P); s = np.arange(0.12 * T, 0.93 * T, 0.055); B, D = along(P, s); m = len(s); sd = np.where(np.arange(m) % 2, 1, -1); put_leaves(so, THISTLE, B, unit(D * 0.75 + np.column_stack([sd * 0.9, 0 * s, r.normal(0.1, 0.3, m)])), unit(np.tile([0, 0.5, 1.0], (m, 1)) + r.normal(0, 0.2, (m, 3))), np.interp(s / T, [0, 1], [0.17, 0.07]) * (1 if P is M else 0.62), tones(r, m, *G), wide=1.1)
        c = P[-1]; ax = unit(P[-1] - P[-3]); a, b = path_frames(np.array([c, c + ax * 0.01]))[1:]; a, b = a[0], b[0]; R = 0.027 * k; n = 240; i = np.arange(n) + 0.5; th = np.arccos(1 - 1.55 * i / n); ph = i * 2.39996                 # spiny ball of bracts, seen from below upwards
        d = np.outer(np.sin(th) * np.cos(ph), a) + np.outer(np.sin(th) * np.sin(ph), b) - np.outer(np.cos(th), ax); X = c + ax * R * 0.8 + d * R; cc = tones(r, n, '#6d8258', '#a5b38c'); blades(so, X, unit(d * 0.8 + ax * 0.9), d, np.full(n, R * 0.75), np.full(n, R * 0.26), cc * 0.8, cc * 1.35, bend=0.2)
        n = 420; q = np.sqrt(r.random(n)) * R * 0.75; ph = r.uniform(0, 6.283, n); d = np.outer(np.cos(ph), a) + np.outer(np.sin(ph), b); X = c + ax * R * 1.55 + d * q[:, None]; cc = tones(r, n, '#8d3fa0', '#cf82d8'); blades(so, X, unit(ax + d * (q / R * 0.95)[:, None] + r.normal(0, 0.08, (n, 3))), d + z * 0.2, np.full(n, R * 1.15) * r.uniform(0.75, 1.1, n), np.full(n, R * 0.075), cc * 0.7, cc * 1.15, bend=0.1)
    return so


# ---------------------------------------------------------------------------------------------------------- ferns and shrubs
PINNULE = leaf_shape([(0, 0.17), (0.2, 0.23), (0.6, 0.21), (0.88, 0.11), (1, 0.0)], nu=8, nv=5, fold=0.20, curl=0.10, petiole=0.0, veins=4, vein=0.10, tooth=0.10)


def frond(seed, L=0.95, W=0.150, pairs=29, dark='#2f5a22', light='#85ab48', gap=0.0088, stalk=0.07, rough=0.07, wide=1.0, peak=0.36, leaf=0.0185, taper=1.0):
    """Twice-pinnate fern frond along +X: tapering pinnae that touch and partly cover each other, darker towards the rib."""
    r = np.random.default_rng(seed); so = Soup(); up = np.array([0, 0, 1.0]); A = smooth_path([(0, 0, 0), (L * 0.4, 0.008, 0.01), (L * 0.8, -0.006, 0.005), (L, 0.004, 0)], 40); stick(so, A, 0.0040, 0.0010, hexlin('#8d8a4a'), 6)
    for i in range(pairs):
        t = i / (pairs - 1); s = L * (stalk + (0.985 - stalk) * (1 - (1 - t) ** 1.18)); q, T = along(A, np.array([s])); T = T[0]; k = np.interp(t, [0, peak * 0.5, peak, 0.62, 0.86, 1], [0.50, 0.88, 1.0, 0.78, 0.36, 0.05])
        for sd in (-1, 1):
            tone = r.uniform(0.82, 1.14); l = W * k * r.uniform(1 - rough, 1 + rough) + 0.006; a = math.radians(np.interp(t, [0, 0.5, 1], [88, 72, 44]) + r.normal(0, 4)); S = np.array([-T[1], T[0], 0]) * sd; z = r.normal(0, 0.09); d = unit(T * math.cos(a) + S * math.sin(a) + up * z); P = [q[0] + T * (0.006 * sd)]; c_ = r.uniform(0.25, 0.65)
            for j in range(10): P.append(P[-1] + unit(d + T * c_ * (j / 10) ** 1.5 - up * 0.25 * (j / 10) ** 2) * l / 10)
            P = np.array(P); stick(so, P, 0.0013, 0.0005, hexlin('#83934a'), 4); s2 = np.arange(gap * 0.4, l * 0.985, gap); B, D = along(P, s2); m = len(s2)
            if not m: continue
            u = s2 / l; pl = np.interp(u, [0, 0.10, 0.35, 0.75, 1], [0.92, 1, 0.90, 0.52, 0.16]) * min(leaf, 0.19 * l + 0.004)
            for e in (-1, 1): S2 = np.cross(up, D) * e; c = tones(r, m, dark, light, var=0.10) * (0.58 + 0.62 * u[:, None]) * tone * (0.88 + 0.22 * t); put_leaves(so, PINNULE, B, unit(D * 0.45 + S2 * 0.95 + up * r.normal(0, 0.14, (m, 1))), unit(up + r.normal(0, 0.24, (m, 3))), pl * r.uniform(0.88, 1.10, m), c, wide=wide)
    return so


@sprite((0, -0.170, 0.98, 0.170), (900, 312))
def fern_a(): return frond(2)


@sprite((0, -0.135, 0.84, 0.135), (760, 244))
def fern_b(): return frond(5, L=0.82, W=0.122, pairs=25, dark='#41682a', light='#97b557', gap=0.0092, stalk=0.12, rough=0.12, wide=0.95, peak=0.48, leaf=0.0170)


HAZEL = dict(outline=[(0, 0.06), (0.06, 0.24), (0.25, 0.37), (0.55, 0.42), (0.80, 0.28), (0.94, 0.07), (1, 0)], wave=0.08, waves=7, veins=7, fold=0.22, petiole=0.10, tooth=0.05)


@sprite((-0.02, -0.36, 0.76, 0.36), (548, 506))
def hazel_a():                                                            # young beech and hazel of the forest edge
    c = Twig(8, leaf_shape(**HAZEL), '#6f5f4c'); r = c.r; G = ('#365b26', '#7f9f47'); A = c.branch((-0.02, 0, 0), 0.0, 0.70, bend=0.10, n=14, wob=0.06); stick(c.s, A, 0.0048, 0.0016, c.wood); c.leaves(A, 0.034, 0.066, G, start=0.12, flat=0.40); k = 1
    for t in np.linspace(0.05, 0.90, 13):
        k = -k; q, T = along(A, np.array([t * plen(A)])); L = 0.37 * (1 - t) ** 0.55 * r.uniform(0.72, 1.18) + 0.05; B = c.branch(q[0], math.atan2(T[0][1], T[0][0]) + k * math.radians(r.normal(54 - 14 * t, 9)), L, bend=-k * r.uniform(0.0, 0.5), z=r.normal(0, 0.28)); stick(c.s, B, 0.0024, 0.0010, c.wood, 4); c.leaves(B, 0.031, 0.062, G, start=0.10, flat=0.45)
        if L > 0.2:
            for u in (0.35, 0.65): kk = r.choice([-1, 1]); q2, T2 = along(B, np.array([u * L])); C = c.branch(q2[0], math.atan2(T2[0][1], T2[0][0]) + kk * r.uniform(0.6, 1.0), L * 0.40, z=r.normal(0, 0.3)); stick(c.s, C, 0.0016, 0.0008, c.wood, 3); c.leaves(C, 0.031, 0.056, G, start=0.2, flat=0.5)
    return c.s


@sprite((0, -0.22, 0.62, 0.22), (460, 326))
def juniper_a():                                                          # creeping mountain juniper
    c = Conifer(77, needle=0.0125, width=0.0030, density=1700, dark='#27483a', light='#6f9468', wood='#7d5b40', young=0.035, spread=1.35, open=46); c.shoots(_axis(0.60, 0.01), half=0.235, year=0.10, step=0.030, angle=46, peak=0.22, power=0.8, rough=0.30, weak=0.62, wood=0.004, sub=0.055, lift=0.08); return c.s


@sprite((-0.01, -0.32, 0.68, 0.32), (500, 464))
def dry_a():                                                              # bare steppe shrub with a few curled leaves
    r = np.random.default_rng(14); so = Soup(); c = Twig(15, leaf_shape(**OLIVE), '#8c7a62'); c.r = r; c.s = so; wood = ('#7f6d56', '#b3a084')
    def grow(p, a, L, w, lev):
        P = c.branch(p, a, L, bend=r.normal(0, 0.35), n=8, wob=0.22, z=r.normal(0, 0.35)); stick(so, P, w, w * 0.55, tones(r, 1, *wood)[0], 5 if lev > 1 else 4)
        if lev:
            for t in np.linspace(0.18, 0.96, 5 if lev > 1 else 4): q, T = along(P, np.array([t * plen(P)])); grow(q[0], math.atan2(T[0][1], T[0][0]) + r.choice([-1, 1]) * r.uniform(0.45, 0.95), L * r.uniform(0.42, 0.66) * (1.1 - 0.4 * t), w * 0.62, lev - 1)
        else: c.leaves(P, 0.022, 0.026, ('#8b8450', '#b9aa74'), start=0.3, flat=0.9, angle=48, jitter=0.4, wide=1.6)
    for a in (-0.42, 0.0, 0.40): grow((0, 0, 0), a, 0.36, 0.0050, 3)
    return so


RHODO = dict(outline=[(0, 0.02), (0.15, 0.09), (0.45, 0.155), (0.7, 0.14), (0.9, 0.06), (1, 0)], nu=20, veins=11, vein=0.10, fold=0.30, curl=0.42, petiole=0.10, vein_angle=0.35)


@sprite((-0.20, -0.20, 0.20, 0.20), (420, 420))
def rhodo_leaves():                                                       # whorl of leaves around a bud, seen from the tip
    r = np.random.default_rng(19); so = Soup(); V, F, sh = leaf_shape(**RHODO); sh = np.where(np.abs(V[:, 1]) < 0.012, 1.55, sh); shape = (V, F, sh); up = np.array([0, 0, 1.0])
    for ring, (n, L, tilt, z) in enumerate(((8, 0.185, 0.10, -0.03), (7, 0.160, 0.30, 0.0), (5, 0.110, 0.65, 0.015))):
        ph = np.arange(n) / n * 2 * math.pi + ring * 0.5 + r.normal(0, 0.10, n); D = np.column_stack([np.cos(ph), np.sin(ph), np.full(n, tilt)]) + r.normal(0, 0.06, (n, 3)); put_leaves(so, shape, np.tile([0, 0, z], (n, 1)) + D * 0.012, unit(D), unit(up - D * tilt + r.normal(0, 0.18, (n, 3))), L * r.uniform(0.9, 1.05, n), tones(r, n, ('#2f5427', '#355c28', '#4a7431')[ring], ('#57853c', '#6a9a45', '#93b65a')[ring], var=0.08))
    return so


@sprite((-0.135, -0.135, 0.135, 0.135), (300, 300))
def rhodo_bloom():                                                        # dome of open bells
    r = np.random.default_rng(24); so = Soup(); up = np.array([0, 0, 1.0]); n = 19
    for i in range(n):
        u = (i + 0.5) / n; th = math.acos(1 - 0.95 * u); ph = i * 2.39996; d = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]); c = d * 0.082; d = unit(d + up * 0.25 + r.normal(0, 0.12, 3)); b1 = unit(np.cross(d, [0.2, 1, 0.1])); b2 = np.cross(d, b1); q = np.arange(5) * 1.25664 + r.uniform(0, 6); DD = np.outer(np.cos(q), b1) + np.outer(np.sin(q), b2)
        put_leaves(so, ROUND, np.tile(c, (5, 1)), unit(DD * 0.95 + d * 0.30), unit(d - DD * 0.25), 0.041 * r.uniform(0.92, 1.05), tones(r, 5, '#a35fc0', '#d79be6', var=0.06), hexlin('#efc4f5'), wide=1.15); k = tones(r, 26, '#7a3a94', '#8d4aa8'); t = r.uniform(0.004, 0.018, 26); w = r.normal(0, 0.35, 26)
        blades(so, c + d * 0.006 + (b1 * np.cos(q[0]) + b2 * np.sin(q[0]))[None] * t[:, None] + np.outer(w * 0.012, b2), np.tile(b1, (26, 1)), np.tile(d, (26, 1)), np.full(26, 0.003), np.full(26, 0.003), k, k)          # speckles
        m = 7; e = unit(d + r.normal(0, 0.22, (m, 3))); blades(so, np.tile(c, (m, 1)), e, np.tile(b1, (m, 1)), np.full(m, 0.032), np.full(m, 0.0016), np.tile(hexlin('#e9c8f0'), (m, 1)), np.tile(hexlin('#6d4a2a'), (m, 1)))
    return so


@sprite((-0.07, -0.26, 0.62, 0.26), (490, 370))
def ivy_a():                                                              # climbs along +X
    a5 = [(0, 0.16), (0.05, 0.40), (0.14, 0.36), (0.24, 0.30), (0.36, 0.52), (0.46, 0.40), (0.62, 0.20), (0.82, 0.09), (1, 0)]; c = Twig(26, leaf_shape(a5, nu=26, nv=9, veins=3, vein=0.42, fold=0.10, curl=0.12, petiole=0.16, vein_angle=1.3), '#6f5a40'); r = c.r; G = ('#2f5426', '#5f8c3c')
    for i, (y, a) in enumerate(((0.0, 0.0), (0.03, 0.42), (-0.03, -0.42), (0.05, 0.85), (-0.05, -0.85), (0.0, 0.2))):
        A = c.branch((-0.02, y * 0.3, 0), a, 0.58 * (1 - 0.32 * abs(a)), bend=-a * 0.7, n=16, wob=0.18, z=0.02 * i); stick(c.s, A, 0.0035, 0.0012, c.wood, 5); c.leaves(A, 0.032, 0.092, G, start=0.02, angle=62, flat=0.28, jitter=0.18, taper=0.45)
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
        k = [(b - 0.008 * (rect[2] - rect[0])) / m for b, m in ((rect[2], np.abs(V[:, 0]).max() if rect[0] < -0.1 else V[:, 0].max()), (rect[3], V[:, 1].max()), (-rect[1], -V[:, 1].min())) if m > 1e-6 and b > 0.05]        # upright plants may end below the ground line
        V[:, :2] *= [min(1, k[0]), min(1, *k[1:])]
    so.F, so.C = [np.concatenate(so.F)], [np.concatenate(so.C)]; so.obj(); post = kw.pop('post', {})
    a = finish(render_sprite(rect, px, samples=samples or kw.pop('samples', 24), ss=ss, **kw), **post)
    os.makedirs(SPR, exist_ok=True); np.save(os.path.join(SPR, name + '.npy'), a.astype(np.float32))
    save_png(os.path.join(SPR, name + '.png'), on_bg(a))
    print(f'{name}: {n} tris, {time.time() - t:.1f} s, cover {a[..., 3].mean():.2f}, mean colour {lin2srgb((a[..., :3] * a[..., 3:]).sum((0, 1)) / a[..., 3].sum()) * 255}')


# ----------------------------------------------------------------------------------------------------------------- atlases
# name: ((width, height), { sprite: (x, y, w, h) in pixels, y down })
ATLAS = {
    'LEAF_fir': ((1024, 1024), {'fir_fan_a': (0, 0, 510, 291), 'fir_fan_b': (514, 0, 510, 291), 'fir_fan_c': (0, 295, 510, 291), 'fir_fan_d': (514, 295, 510, 291), 'fir_spine': (0, 590, 1024, 205),
                                'fir_dead': (0, 799, 640, 92), 'fir_top': (644, 799, 380, 190)}),
    'LEAF_firsnow': ((1024, 1024), {'snow_fan_a': (0, 0, 510, 291), 'snow_fan_b': (514, 0, 510, 291), 'snow_fan_c': (0, 295, 510, 291), 'snow_fan_d': (514, 295, 510, 291), 'snow_spine': (0, 590, 1024, 205),
                                    'fir_dead': (0, 799, 640, 92), 'snow_top': (644, 799, 380, 190)}),
    'LEAF_broad': ((1024, 1024), {'beech_a': (0, 0, 508, 508), 'beech_b': (512, 0, 512, 508), 'poplar_a': (0, 512, 560, 300), 'olive_a': (564, 512, 460, 440),
                                  'cypress_a': (0, 816, 560, 208)}),
    'LEAF_grass': ((1024, 1024), {'grass_a': (508, 308), 'grass_dry_a': (508, 308), 'grass_b': (508, 387), 'grass_dry_b': (508, 413), 'reeds_a': (1024, 176)}),
    'LEAF_flower': ((1024, 1024), {'flowers_yellow': (500, 472), 'flowers_white': (514, 409), 'flowers_purple': (430, 511), 'thistle_a': (290, 510)}),
    'LEAF_shrub': ((1024, 1024), {'fern_a': (680, 270), 'fern_b': (560, 200), 'hazel_a': (370, 360), 'juniper_a': (310, 220), 'dry_a': (310, 288), 'rhodo_leaves': (300, 300), 'rhodo_bloom': (220, 220), 'ivy_a': (330, 268)}),
}


def arrange(size, items, pad=4):
    """Skyline packing: { name: (w, h) } -> { name: (x, y, w, h) }. Tall pictures first, then other orders until all fit."""
    W, H = size; r = np.random.default_rng(1); order = sorted(items, key=lambda k: (-items[k][1], -items[k][0], k))
    for _ in range(4000):
        sky = np.zeros(W + pad, int); out = {}
        for k in order:
            w, h = items[k]; x = min(range(0, W - w + 1, 2), key=lambda i: (sky[i:i + w].max(), i)); y = int(sky[x:x + w].max())
            if y + h > H: break
            out[k] = (x, y, w, h); sky[x:x + w + pad] = y + h + pad
        if len(out) == len(items): return out
        order = [order[i] for i in r.permutation(len(order))]
    raise ValueError(f'these pictures do not fit into {size}: {items}')


for _n, (_s, _p) in list(ATLAS.items()):
    if len(next(iter(_p.values()))) == 2: ATLAS[_n] = (_s, arrange(_s, _p))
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


GRADE = {'LEAF_shrub': dict(clarity=0.40, radius=5), 'LEAF_grass': dict(clarity=0.30, radius=4), 'LEAF_flower': dict(clarity=0.20, radius=4), 'LEAF_firsnow': dict(gain=(1.05, 1.05, 1.05), clarity=0.10, radius=6, open_=0.4), 'LEAF_broad': dict(gain=(1.15, 1.12, 1.1), clarity=0.35, radius=6, open_=0.3), 'LEAF_fir': dict(gain=(1.12, 1.10, 1.14), clarity=0.15, radius=6, open_=0.4)}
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
