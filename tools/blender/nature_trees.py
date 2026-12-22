"""kit_trees.glb: conifers and broadleaf trees of the nature kit. Run through nature.py (or directly while tuning:
    python tools/blender/nature_trees.py fir_a ...   writes tmp/nature/trees.glb with these props only)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nature_common import *
import nature_tex as tex

UP = np.array([0, 0, 1.0])


# ------------------------------------------------------------------------------------------------------------ bough cards
class Atlas:
    """Where the sprites sit in an atlas, with their outlines, so cards can be cut to the shape of the picture."""

    def __init__(self, name):
        self.name = name; self.size, self.place = tex.ATLAS[name]; self.out = {}; self.hulls = {}
        for k, (x, y, w, h) in self.place.items():
            a = tex.load(k)[..., 3] > 0.35; H, W = a.shape; f, rect, px, kw = tex.SPRITES[k]; ax = (rect[3] - 0) / (rect[3] - rect[1])
            rows = np.arange(H)[:, None]; mid = ax * H                                 # row of the axis (y = 0)
            top = np.where(a.any(0), mid - np.where(a, rows, H).min(0), 0); bot = np.where(a.any(0), np.where(a, rows, -1).max(0) + 1 - mid, 0)
            self.out[k] = (rect, np.maximum(top, 0) / H, np.maximum(bot, 0) / H, ax)

    def uv(self, k, u, v):
        """Sprite coordinates (u right 0..1, v up 0..1) -> atlas UV (v up)."""
        x, y, w, h = self.place[k]; W, H = self.size
        return np.stack([(x + np.asarray(u) * w) / W, 1 - (y + (1 - np.asarray(v)) * h) / H], -1)

    def extent(self, k, us, side):
        """Half width (fraction of the sprite height) that covers the picture around each row u, side = 0 up, 1 down."""
        o = self.out[k][1 + side]; n = len(o); r = []
        for i, u in enumerate(us):
            a = us[i - 1] if i else u; b = us[i + 1] if i + 1 < len(us) else u
            lo, hi = int(((a + u) / 2) * n), int(np.ceil(((b + u) / 2) * n)); r.append(o[max(lo, 0):max(hi, lo + 1) + 1].max() if hi > lo or lo < n else 0)
        return np.array(r)


    def hull(self, k):
        """The tightest trapezium around the picture: half widths (fractions of the sprite height) (up at u=0, up at u=1, down at 0, down at 1)."""
        if k not in self.hulls:
            r = []
            for side in (1, 2):
                o = self.out[k][side]; u = (np.arange(len(o)) + 0.5) / len(o); o = np.where(u < 0.06, np.minimum(o, 0.05), o); a = np.linspace(0.02, o.max() + 0.02, 40); b = np.maximum((o[None] - a[:, None] * (1 - u[None])) / u[None], 0.02).max(1); i = int((a + b).argmin()); r += [a[i], b[i]]
            ax = self.out[k][3]; self.hulls[k] = (min(r[0], ax), min(r[1], ax), min(r[2], 1 - ax), min(r[3], 1 - ax))
        return self.hulls[k]


def fold_strip(A, key, P, N, scale, rows, fold, mirror=False, key2=None, u0=0.0, u1=1.0, puff=0.75, dip=None):
    """A bough card: the sprite's axis follows path P, both halves hang down from it like a roof (fold = angle in radians, may
    be an array along the path). scale: metres per sprite height unit across. key2: other sprite for the second half."""
    P = np.asarray(P, float); T = unit(np.gradient(P, axis=0)); us = np.linspace(u0, u1, len(P)); S = unit(np.cross(N, T))
    fold = np.broadcast_to(np.asarray(fold, float), (len(P),)); V, UV, NN, F = [], [], [], []
    for sd in (0, 1):
        k = (key2 or key) if sd else key; src = sd ^ int(mirror); ax = 1 - A.out[k][3]          # axis height, v up
        e = np.maximum(A.extent(k, us, src), 0.012) * 1.04; e = np.minimum(e, (1 - ax if src == 0 else ax))
        s = 1 if sd == 0 else -1
        edge = P + (S * s * np.cos(fold)[:, None] - N * np.sin(fold)[:, None]) * (e * scale)[:, None]
        if dip is not None: edge[:, 2] -= dip * (e * scale)
        o = len(V) and sum(len(v) for v in V)
        V.append(np.stack([P, edge], 1).reshape(-1, 3))
        UV.append(np.stack([A.uv(k, us, np.full(len(us), ax)), A.uv(k, us, ax + (e if src == 0 else -e))], 1).reshape(-1, 2))
        NN.append(np.stack([N, unit(N * (1 - puff * 0.45) + S * s * puff)], 1).reshape(-1, 3))
        f = grid_faces(len(P), 2, o); F.append(f if sd else f[:, ::-1])
    return Geo(np.concatenate(V), np.concatenate(F), np.concatenate(UV), np.concatenate(NN))


def puff_card(A, key, p, g, f, L, W, lift=0.24, mirror=False):
    """A cushion of leaves in four triangles: the picture on a flat pyramid whose centre is raised towards f. g = growth direction."""
    x, y, w, h = A.place[key]; W_, H_ = A.size; s = np.cross(f, g); o, col = A.out[key], (0.03, 0.985)
    lo, hi = -o[2].max() * W, o[1].max() * W; ax = 1 - o[3]
    if mirror: pass
    m = -1 if mirror else 1; V, UV = [], []
    for u, v in ((col[0], lo), (col[1], lo), (col[1], hi), (col[0], hi)): V.append(p + g * (u - 0.5) * L + s * v * m - f * lift * 0.5 * (L + W) / 2); UV.append(A.uv(key, u, ax + v / W))
    V.append(p + g * 0.02 * L + s * (lo + hi) / 2 * m + f * lift * 0.5 * (L + W) / 2); UV.append(A.uv(key, 0.52, ax + (lo + hi) / 2 / W)); V = np.array(V)
    N = unit(V - (p - f * 0.55 * L)); F = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    return Geo(V, F if m > 0 else F[:, ::-1], np.array(UV), N)


def curtain(A, key, P, scale, rows, side=None, mirror=False):
    """A vertical card below / around the bough axis with the side view of the bough."""
    P = np.asarray(P, float); us = np.linspace(0, 1, len(P)); ax = 1 - A.out[key][3]
    e0 = np.minimum(np.maximum(A.extent(key, us, 0), 0.02) * 1.05, 1 - ax); e1 = np.minimum(np.maximum(A.extent(key, us, 1), 0.02) * 1.05, ax)
    top = P + UP * (e0 * scale)[:, None]; bot = P - UP * (e1 * scale)[:, None]
    V = np.stack([top, bot], 1).reshape(-1, 3); UV = np.stack([A.uv(key, us, ax + e0), A.uv(key, us, ax - e1)], 1).reshape(-1, 2)
    T = unit(np.gradient(P, axis=0)); S = unit(np.cross(T, UP))
    N = np.stack([np.tile(UP, (len(P), 1)), np.tile(-UP * 0.4, (len(P), 1)) + S * 0.1], 1).reshape(-1, 3)
    return Geo(V, grid_faces(len(P), 2), UV, N)


def spray_card(A, key, p, g, n, L, wide=1.0, mirror=False, bend=0.0, rows=2):
    """A flat side spray: the picture lies along g with its upper side towards n. bend: how far the tip hangs down (share of L)."""
    rect = A.out[key][0]; H = L / (rect[2] - rect[0]) * (rect[3] - rect[1]) * wide; ax = 1 - A.out[key][3]; a0, a1, b0, b1 = A.hull(key); g = unit(g); n = unit(n - g * (n @ g)); s = np.cross(n, g); m = -1 if mirror else 1
    V, UV, NN = [], [], []
    for i in range(rows):
        u = i / (rows - 1); c = p + g * L * u - n * bend * L * u * u; t = a0 + (a1 - a0) * u; d = b0 + (b1 - b0) * u
        V += [c + s * t * H * m, c - s * d * H * m]; UV += [A.uv(key, u, ax + t), A.uv(key, u, ax - d)]; NN += [n + g * bend * u * 1.6] * 2
    return Geo(np.array(V), grid_faces(rows, 2), np.array(UV), np.array(NN))


def spine_card(A, key, P, N, scale, mirror=False, u1=1.0):
    """The strip in the middle of a bough: follows its path P, faces N."""
    n = len(P); us = np.linspace(0, u1, n); ax = 1 - A.out[key][3]; up, dn = (np.minimum(np.maximum(A.extent(key, us, k), 0.03) * 1.03, (1 - ax, ax)[k]) for k in (0, 1)); T = unit(np.gradient(P, axis=0)); S = unit(np.cross(N, T)); m = -1 if mirror else 1
    V = np.stack([P + S * (up * scale * m)[:, None], P - S * (dn * scale * m)[:, None]], 1).reshape(-1, 3); UV = np.stack([A.uv(key, us, ax + up), A.uv(key, us, ax - dn)], 1).reshape(-1, 2)
    return Geo(V, grid_faces(n, 2), UV, np.repeat(N, 2, 0))


# ------------------------------------------------------------------------------------------------------------------- firs
class Fir:
    """Trunk with whorls of boughs. A bough is a narrow strip (its wood and short twigs) that carries flat side sprays; every
    spray hangs and turns a little differently, so the crown has real depth and its rim is made of finger-thin twigs."""

    def __init__(s, seed, H=16.0, R=3.0, base=2.0, whorl=0.60, n=5.0, r0=0.24, lean=0.15, ragged=0.20, droop=1.0, dead=9, taper=0.86, snow=0.0, fill=1.0, size=1.0, tint=(1, 1, 1)):
        s.__dict__.update(locals()); s.r = np.random.default_rng(seed); r = s.r
        z = np.linspace(0, 1, 12) ** 1.15; w = np.cumsum(r.normal(0, 1, (12, 2)), 0); w = (w - w[0]) / 12
        s.axis = smooth_path(np.column_stack([w[:, 0] * lean * 2, w[:, 1] * lean * 2, z * H]), 60)
        s.az = r.uniform(0, 6.28, 4); s.boughs = s.plan()

    def at(s, h):
        z = s.axis[:, 2]; return np.array([np.interp(h, z, s.axis[:, 0]), np.interp(h, z, s.axis[:, 1]), h])

    def radius(s, h):
        t = h / s.H; return s.r0 * (np.clip(1 - t, 0, 1) ** 1.05 * 0.97 + 0.03) + s.r0 * 0.55 * math.exp(-h / 0.28)

    def envelope(s, t, a):
        """Crown radius at relative crown height t (0 = lowest boughs) in direction a: a little lopsided, with weak and strong storeys."""
        belly = 0.74 + 0.26 * smooth(0, 0.14, t)
        lob = 1 + s.ragged * (0.6 * math.sin(a + s.az[0] + t * 3) + 0.4 * math.sin(2 * a + s.az[1] - t * 9) + 0.4 * math.sin(3 * a + s.az[2] + t * 17) + 0.45 * math.sin(t * 31 + s.az[3]))
        return s.R * belly * max(1 - t, 0.0) ** s.taper * lob + 0.20

    def plan(s):
        """List of boughs: height, azimuth, length, start and end elevation, crown height t, class."""
        r, B = s.r, []; h = s.base; ph = r.uniform(0, 6.28); E = lambda t, v: math.radians(np.interp(t, [0, 0.15, 0.5, 0.8, 1], v))
        while h < s.H - 0.45:
            t = (h - s.base) / (s.H - s.base); n = max(4, round(s.n * (1.08 - 0.22 * t) + r.uniform(-0.6, 0.6))); ph += 2.399 + r.normal(0, 0.2)
            for i in range(n):
                a = ph + 2 * math.pi * (i + r.normal(0, 0.12)) / n; L = s.envelope(t, a) * r.uniform(1 - s.ragged, 1 + s.ragged * 0.6)
                if r.random() < 0.07: L *= r.uniform(0.45, 0.7)                 # a broken or shaded one
                e0 = E(t, [-8, 2, 14, 34, 58]) + r.normal(0, 0.10) - s.snow * 0.20 * (1 - t * 0.6); e1 = E(t, [-30, -25, -12, 12, 48]) * s.droop + r.normal(0, 0.12) - s.snow * (0.10 + 0.16 * math.sin(math.pi * min(t * 1.4, 1))) * (1 - t * 0.5)
                B.append(dict(h=h + r.normal(0, 0.10) * (1 - t), a=a, L=L, e0=e0, e1=e1, t=t, k='main', sw=r.normal(0, 0.25)))
            step = s.whorl * (0.50 + 0.55 * (1 - t) ** 0.7) * r.uniform(0.85, 1.15)
            if t < 0.94:
                for i in range(3 if t < 0.55 else 2):                      # shaded inner twigs that close the crown around the trunk
                    B.append(dict(h=h + step * r.uniform(0, 1), a=ph + i * 2.1 + r.normal(0, 0.4), L=min(max(s.envelope(t, 0) * 0.62, 0.45), 1.45), e0=0, e1=0, t=t, k='core', sw=0))
                for i in range(int(round(n * (0.45 + 0.35 * t) * s.fill))):       # weaker boughs between the whorls
                    a = r.uniform(0, 6.28); L = s.envelope(t, a) * r.uniform(0.45, 0.80); B.append(dict(h=h + step * r.uniform(0.25, 0.75), a=a, L=L, e0=E(t, [-4, 2, 12, 30, 58]) + r.normal(0, 0.16), e1=E(t, [-32, -26, -14, 10, 45]) + r.normal(0, 0.18), t=t, k='fill', sw=r.normal(0, 0.35)))
            h += step
        return B

    def path(s, b, n):
        """Bough axis: leaves the trunk at e0, sinks to e1, the tip lifts again."""
        o = s.at(b['h']); d = np.array([math.cos(b['a']), math.sin(b['a']), 0]); q = np.linspace(0, 1, 25)
        e = b['e0'] + (b['e1'] - b['e0']) * smooth(0.05, 0.75, q) + math.radians(24) * smooth(0.70, 1.0, q) * (1 - b['t']) * (b['k'] != 'core')
        st = np.diff(q, prepend=0) * b['L']; swirl = b.get('sw', 0) * q
        dirs = np.outer(np.cos(e), d) + np.outer(np.sin(e), UP); dirs += np.outer(swirl, np.cross(UP, d)); P = o + np.cumsum(dirs * st[:, None], 0)
        P = np.vstack([np.interp(np.linspace(0, 1, n), q, P[:, k]) for k in range(3)]).T
        T = unit(np.gradient(P, axis=0)); side = unit(np.cross(UP, d)); N = unit(np.cross(T, side)); N *= np.sign(N[:, 2:] + 1e-9)
        return P, N, d

    def trunk(s, sides=8, rings=11):
        h = np.concatenate([[-0.25, 0.0, 0.16, 0.45], np.linspace(1.1, s.H - 0.05, rings - 4) if rings > 6 else np.linspace(1.6, s.H - 0.05, rings - 4)])
        P = np.array([s.at(max(x, 0)) + [0, 0, min(x, 0)] for x in h]); R = [s.radius(max(x, 0)) for x in h]; ph = s.az[3]
        wob = lambda k, a: 1 + (0.26 * np.cos(a * 4 + ph) + 0.16 * np.cos(a * 3 - ph)) * math.exp(-max(h[k], 0) / 0.30) if h[k] < 1.5 else np.ones_like(a)
        g = tube(P, R, sides, wobble=wob, sway=0.10 * (np.clip(h, 0, None) / s.H) ** 2); return g

    def dead_wood(s, A, r):
        """Bare, lichen-grown branch stubs below the living crown."""
        out = []
        for i in range(s.dead):
            h = r.uniform(0.35, 1.0) * s.base + 0.2; a = i * 2.4 + r.normal(0, 0.3); d = np.array([math.cos(a), math.sin(a), 0]); L = r.uniform(0.7, 1.5) * (0.55 + 0.45 * h / s.base)
            o = s.at(h); q = np.linspace(0, 1, 3)[:, None]; P = o + d * L * q - UP * L * (0.10 * q + 0.22 * q ** 2); ph = r.uniform(0, 3.14); S = unit(np.cross(UP, d)); w = L / 1.8 * 0.4 * 1.1
            V, UV = [], []
            X = S * math.cos(ph) + UP * math.sin(ph)
            for k in range(3): V += [P[k] + X * w / 2, P[k] - X * w / 2]; UV += [A.uv('fir_dead', q[k, 0], 1.0), A.uv('fir_dead', q[k, 0], 0.0)]
            g = Geo(V, grid_faces(3, 2), np.array(UV), np.tile(unit(d * 0.5 + UP * 0.6), (6, 1))); g.C[:, 3] = np.repeat([0, 0.05, 0.2], 2); out.append(g)
        return out

    def shade(s, g, b, bend=0.58):
        """Normals of a card: its own one mixed with the outward direction of the whole crown; sway weights."""
        rel = g.P - np.array([s.at(z) for z in np.clip(g.P[:, 2], 0, s.H)]); rad = np.linalg.norm(rel[:, :2], axis=1); R = max(s.envelope(b['t'], b['a']), 0.5)
        out = unit(np.column_stack([rel[:, 0], rel[:, 1], np.full(len(rel), 0.50 * max(b['L'], 0.6))])); g.N = unit(g.N * (1 - bend) + out * bend)
        g.C[:, 3] = np.clip(0.10 * (g.P[:, 2] / s.H) ** 2 + 0.75 * np.clip(rad / R, 0, 1.15) ** 1.6, 0, 1); return g.orient()


def sprites(f):
    """Atlas and names of the pictures for this tree: green or snowed in."""
    k = 'snow' if f.snow else 'fir'; return 'LEAF_firsnow' if f.snow else 'LEAF_fir', [f'{k}_fan_{c}' for c in 'abcd'], f'{k}_spine', f'{k}_top'


def fir_sprays(f, r):
    """Every card of the crown as numbers: (bough, kind, ...). Both models are built from this list, the far one from a part of it."""
    out = []; small = f.H < 7
    for b in f.boughs:
        L = b['L']; P, N, d = f.path(b, 25); T = unit(np.gradient(P, axis=0)); q = np.linspace(0, 1, 25); at = lambda M, u: np.array([np.interp(u, q, M[:, k]) for k in range(3)]); lat = dict(b=b)
        if b['k'] == 'core':
            side = np.cross(UP, d) * r.choice([-1, 1]); g = unit(side * r.uniform(0.5, 1.1) - UP * r.uniform(0.45, 1.0) + d * r.uniform(0.15, 0.45)); out.append(dict(b=b, k='core', p=f.at(b['h']) + d * L * r.uniform(0.16, 0.34) - g * L * 0.40, g=g, n=unit(d + UP * 0.35 + r.normal(0, 0.15, 3)), L=L * 1.1, w=1.35, i=int(r.integers(4)), m=bool(r.integers(2)))); continue
        long = L > (1.05 if not small else 0.75)
        if long: out.append(dict(b=b, k='spine', L=L, roll=r.uniform(0.15, 0.50) * r.choice([-1, 1]), m=bool(r.integers(2)), w=r.uniform(1.0, 1.25)))
        else: out.append(dict(b=b, k='tip', p=P[1], g=unit(P[-1] - P[1] + UP * 0.02), n=unit(N[12] + np.cross(UP, d) * r.uniform(0.25, 0.75) * r.choice([-1, 1])), L=L * 1.02, w=r.uniform(1.0, 1.25), i=int(r.integers(4)), m=bool(r.integers(2)), bend=0.0))
        if not long and L < (0.62 if not small else 0.34): continue
        step = (0.31 + 0.035 * L) * f.size if not small else 0.17; u = (0.20 if b['k'] == 'main' else 0.26) + r.uniform(0, 0.06); sd = 1 if r.random() < 0.5 else -1
        while u < 0.93:
            env = np.interp(u, [0.12, 0.34, 0.62, 0.86, 1], [0.72, 1.0, 0.86, 0.52, 0.30])
            for side in (sd, -sd):
                v = min(u + (0 if side == sd else 0.45 * step / L) + r.normal(0, 0.012), 0.96); l = min(0.48 * L, 1.05 if not small else 0.62) * env * r.uniform(0.80, 1.18) + 0.12; p, t, n = at(P, v), unit(at(T, v)), unit(at(N, v)); S = np.cross(n, t) * side; a = math.radians(62 - 24 * v + r.normal(0, 6))
                hang = np.interp(b['t'], [0, 0.5, 0.9], [0.56, 0.46, 0.16]) * r.uniform(0.45, 1.5); g = unit(t * math.cos(a) + S * math.sin(a) - UP * hang); m = unit(n + S * hang * 0.8 + r.normal(0, 0.20, 3)); out.append(dict(b=b, k='side', p=p - g * 0.03, g=g, n=m, L=l, w=r.uniform(1.10, 1.40), i=int(r.integers(4)), m=side < 0, v=v))
            u += step / L * r.uniform(0.85, 1.15)
    H = f.H; o = lambda h: f.at(h); a = r.uniform(0, 6); top = dict(h=H, a=0.0, L=0.7, t=1.0, k='top')
    for k in (0, 1): out.append(dict(b=top, k='top', p=o(H - 0.92 * (0.62 if small else 1)), g=UP + r.normal(0, 0.03, 3), n=np.array([math.cos(a + k * 1.57), math.sin(a + k * 1.57), 0.0]), L=1.12 * (0.62 if small else 1), w=1.0, m=False))
    for i in range(10):
        c = i / 10; e = a + i * 2.4 + r.normal(0, 0.2); d = np.array([math.cos(e), math.sin(e), 0]); el = math.radians(r.uniform(42, 60) - 14 * c); s_ = 0.62 if small else 1.0; out.append(dict(b=dict(top, a=e), k='tip', p=o(H - (0.30 + 0.62 * c) * s_), g=d * math.cos(el) + UP * math.sin(el), n=UP * math.cos(el) - d * math.sin(el), L=(0.30 + 0.30 * c) * s_, w=1.15, i=int(r.integers(4)), m=bool(r.integers(2))))
    return out


def fir_cards(f, A, sprays, rows=None, grow=1.0):
    """Cards of the listed sprays -> [(Geo, bough)]"""
    mat, fans, spine, top = sprites(f); out = []; rect = A.out[spine][0]
    for q in sprays:
        b = q['b']
        if q['k'] == 'spine':
            L = b['L']; n = rows or (4 if L > 2.2 else 3 if L > 1.3 else 2); P, N, d = f.path(b, n); T = unit(np.gradient(P, axis=0)); N = unit(N * math.cos(q['roll']) + np.cross(T, N) * math.sin(q['roll'])); g = spine_card(A, spine, P, N, L / (rect[2] - rect[0]) * (rect[3] - rect[1]) * q['w'] * (1.0 if L > 1.6 else 1.25) * grow ** 1.4, q['m'])
        else: g = spray_card(A, top if q['k'] == 'top' else fans[q['i']], q['p'], q['g'], q['n'], q['L'] * (grow if q['k'] == 'side' else 1 + (grow - 1) * 0.4), q['w'], q['m'])
        out.append((f.shade(g, b), b))
    return out


def fir_lod0(name, f, A):
    r = np.random.default_rng(f.seed + 1000); p = Prop(name); p.add('T_bark', f.trunk(sides=8 if f.H > 7 else 6)); mat = sprites(f)[0]; f.sprays = fir_sprays(f, r); leaves = fir_cards(f, A, f.sprays); snow = []
    if f.snow: snow = [pillow(f, q['b'], q['b']['L'] * (0.165 if q['b']['L'] > 1.2 else 0.20), r) for q in f.sprays if q['k'] == 'spine']
    for g in f.dead_wood(A, r): leaves.append((g, dict(L=9.0, t=0, a=0)))
    p.add(mat, merge([g for g, _ in leaves])); p.add('T_snow', merge(snow)); bake_tree(p, f, r, [(len(g.P), b) for g, b in leaves], mat); return p


def fir_lod1(name, f, A, base, budget=1080):
    """The same boughs from one to three large sprays each: the end of the bough and its two halves, which hang down like a roof."""
    r = np.random.default_rng(f.seed + 2000); p = Prop(name + '_lod1'); p.add('T_bark', f.trunk(6 if f.H > 7 else 4, 7 if f.H > 7 else 5)); mat = sprites(f)[0]; mains = [b for b in f.boughs if b['k'] == 'main']; k = 1.0 if f.H > 7 else 0.36
    if f.snow: p.add('T_snow', merge([pillow(f, b, b['L'] * 0.21, r, 1) for b in mains]))
    top = [q for q in f.sprays if q['k'] == 'top' or q['b']['k'] == 'top'][:7]; core = [q for q in f.sprays if q['k'] == 'core'][::2]; two = lambda b: b['L'] > 0.85 * k; need = lambda: len(top) + len(core) + sum(3 if two(b) else 1 for b in mains) - (budget - p.tris) // 2; out = []
    while need() > 0: mains.pop(int(np.argmin([b['L'] + 0.35 * r.random() for b in mains])))
    more = [b for b in f.boughs if b['k'] == 'fill' and b['t'] > 0.2][:max(0, -need())]
    for b in mains + more:
        P, N, d = f.path(b, 25); T = unit(np.gradient(P, axis=0)); L = b['L']; pick = lambda: dict(b=b, i=int(r.integers(4)), m=bool(r.integers(2)), w=r.uniform(1.15, 1.45)); full = b['k'] == 'main' and two(b); j = 8 if full else 1
        out.append(dict(pick(), k='tip', p=P[j], g=unit(P[-1] - P[j]), n=unit(N[14] + np.cross(UP, d) * r.uniform(0.45, 0.95) * r.choice([-1, 1])), L=L * (0.80 if full else 1.05)))
        if full:
            for sd in (-1, 1): S = np.cross(N[7], T[7]) * sd; a = math.radians(r.uniform(38, 54)); h = np.interp(b['t'], [0, 0.5, 0.9], [0.55, 0.50, 0.25]) * r.uniform(0.7, 1.3); out.append(dict(pick(), k='side', p=P[4], g=unit(T[7] * math.cos(a) + S * math.sin(a) - UP * h * 0.8), n=unit(N[7] + S * h), L=0.74 * L * r.uniform(0.85, 1.1), m=sd < 0))
    leaves = fir_cards(f, A, out, 2) + fir_cards(f, A, top + core, 2, 1.2); p.add(mat, merge([g for g, _ in leaves])); transfer(p, base); print(f'  {name}: {len(f.sprays)} sprays, far model {len(leaves)} cards'); return p


def transfer(p, base):
    """Copies baked vertex colours from the nearest vertices of the near model."""
    from scipy.spatial import cKDTree
    for m, g in p.parts.items():
        src = base.parts[m]; d, i = cKDTree(src.P).query(g.P, k=min(6, len(src.P))); w = 1 / (d + 0.05); w /= w.sum(1, keepdims=True)
        g.C[:, :3] = (src.C[i][..., :3] * w[..., None]).sum(1)


# --------------------------------------------------------------------------------------------------------------- impostors
IMP = os.path.join(WORK, 'impostors')
IMP_PX = 40.0                                                            # pixels per metre in the impostor atlas
IMP_SIZE = (2048, 1280)


def shoot(base, name, atlas_pngs, scale=1.0):
    """A flat picture (from the front) of a finished prop -> WORK/impostors/<name>.npy + frame in metres."""
    import bpy, bkit
    lo, hi = base.bounds(); R = max(-lo[0], hi[0]) * 1.01; z0, z1 = 0.0, hi[2] + 0.05; os.makedirs(IMP, exist_ok=True)
    w, h = [int(round(x * IMP_PX * scale / 4)) * 4 for x in (2 * R, z1 - z0)]; bkit.reset(); M = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])      # front of the tree towards +Z
    for m, g in base.parts.items():
        n = (g.N * UP).sum(1); b = 0.24 if kind(name) == 'broad' else 0.40; c = g.C[:, :3] * (1 - b + b * np.clip(n, -1, 1))[:, None]          # light from above, no left or right
        fast_mesh(m, g.P @ M.T, g.F, colors=c, uv=g.UV, material=flat_tex_material(m, atlas_pngs.get(m)))
    px = render_sprite((-R, z0, R, z1), (w, h), samples=12, ss=2); np.save(os.path.join(IMP, f'{name}.npy'), unpremultiply(px).astype(np.float32))
    json.dump(dict(R=R, z0=z0, z1=z1, w=w, h=h), open(os.path.join(IMP, name + '.json'), 'w')); save_png(os.path.join(IMP, name + '.png'), on_bg(unpremultiply(px)))


def flat_tex_material(name, png):
    """Unlit: texture x vertex colour with alpha test."""
    import bpy
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); N = nt.nodes.new; Lk = nt.links.new
    out, em, vc, mul = N('ShaderNodeOutputMaterial'), N('ShaderNodeEmission'), N('ShaderNodeVertexColor'), N('ShaderNodeMix')
    vc.layer_name = 'Col'; mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'; mul.inputs[0].default_value = 1.0
    A = [i for i in mul.inputs if i.type == 'RGBA']; Lk(vc.outputs['Color'], A[0]); Lk([o for o in mul.outputs if o.type == 'RGBA'][0], em.inputs[0])
    if png:
        t = N('ShaderNodeTexImage'); t.image = bpy.data.images.load(png); t.interpolation = 'Linear'; t.extension = 'EXTEND'; Lk(t.outputs['Color'], A[1])
        gt, tr, mx = N('ShaderNodeMath'), N('ShaderNodeBsdfTransparent'), N('ShaderNodeMixShader'); gt.operation = 'GREATER_THAN'; gt.inputs[1].default_value = 0.45
        Lk(t.outputs['Alpha'], gt.inputs[0]); Lk(gt.outputs[0], mx.inputs[0]); Lk(tr.outputs[0], mx.inputs[1]); Lk(em.outputs[0], mx.inputs[2]); Lk(mx.outputs[0], out.inputs[0])
    else:
        lib, _, tint = name[2:].partition('__'); A[1].default_value = (*(hexlin(T_COLOR.get(lib, '#888888')) * (hexlin(tint) if tint else 1)), 1); Lk(em.outputs[0], out.inputs[0])
    return m


def impostor_layout(names, size=IMP_SIZE, pad=6):
    """Shelf packing of all pictures, tallest first: { name: (x, y, w, h) }."""
    it = []
    for n in names: d = json.load(open(os.path.join(IMP, n + '.json'))); it.append((d['h'], d['w'], n))
    it.sort(key=lambda q: (-q[0], q[2])); x = y = row = 0; out = {}; todo = it
    while todo:                                                            # fill every shelf with what still fits
        i = next((i for i, (h, w, k) in enumerate(todo) if x + w <= size[0]), None)
        if i is None: x, y, row = 0, y + row + pad, 0; continue
        h, w, k = todo.pop(i); out[k] = (x, y, w, h); x += w + pad; row = max(row, h)
    if y + row > size[1]: raise ValueError(f'impostor atlas overflow: {y + row}')
    print(f'impostor atlas: {y + row} of {size[1]} rows used'); return out


PUNCH = {'fir': 0.9, 'snow': 0.40, 'broad': 0.80, 'snag': 0.5}                  # contrast and colour that make the pictures match the near models at 60 m (measured in the game's light)
DIM = {'fir': (0.66, 0.66, 0.66), 'snow': (0.74, 0.74, 0.74), 'broad': (0.66, 0.66, 0.66), 'snag': (0.80, 0.80, 0.80)}


def kind(name): return 'snow' if 'snow' in name else 'fir' if name.startswith('fir') else 'snag' if name.startswith('snag') else 'broad'


def impostor_image(place, size=IMP_SIZE):
    out = np.zeros((size[1], size[0], 4)); r = np.random.default_rng(4)
    for k, (x, y, w, h) in place.items():
        a = np.load(os.path.join(IMP, k + '.npy')).astype(float); w_ = a[..., 3]; l = (a[..., :3] * [0.2126, 0.7152, 0.0722]).sum(-1) + 1e-3
        m = np.exp((np.log(l) * w_).sum() / w_.sum()); a[..., :3] *= (np.clip(l / m, 0.1, 4)[..., None]) ** PUNCH[kind(k)]        # the contrast that sun and shadow give the near model
        if kind(k) == 'snow': d = np.clip(1.15 - l / m, 0, 1)[..., None]; a[..., :3] *= 1 + d * (np.array([0.62, 0.86, 1.22]) - 1)                     # blue shadows on snow
        a = bleed(a); a[..., 3] = np.clip((a[..., 3] - 0.15) / 0.45, 0, 1); e = 5; f = np.arange(e)[:, None] / e; a[h - e:, :, 3] *= np.where(np.abs(np.arange(w)[None] - w / 2) > w * 0.06, r.random((e, w)) > f * 0.9, 1)       # lowest twigs end in a ragged line, not in a ruled one
        out[y:y + h, x:x + w] = a
    return bleed(out)


def lod2(name, place, size=IMP_SIZE, planes=3):
    """Three crossed planes with the same picture, so nothing jumps where they meet. Each plane is a pair of quads 5 cm apart that
    face away from each other: whatever the camera sees is a front side with a proper normal."""
    d = json.load(open(os.path.join(IMP, name + '.json'))); R, z0, z1 = d['R'], d['z0'], d['z1']; G = []; dim = DIM[kind(name)]; x, y, w, h = place[name]
    for q in range(planes):
        a = math.pi * q / planes; s = np.array([math.cos(a), math.sin(a), 0]); f = np.array([math.sin(a), -math.cos(a), 0])
        for sd in (1, -1):
            V, U, N = [], [], []
            for z, v in ((z0, 0.0), (z1, 1.0)):
                for e, u in ((-1, 0.0), (1, 1.0)): V.append(s * e * R + UP * z + f * sd * 0.025); U.append([(x + 0.5 + u * (w - 1)) / size[0], 1 - (y + 0.5 + (1 - v) * (h - 1)) / size[1]]); N.append(unit(s * e * 0.62 + UP * (0.55 + 0.30 * v) + f * sd * 0.22))
            g = Geo(V, [[0, 1, 3], [0, 3, 2]], U, N); g.C[:] = [*dim, 0]; g.C[2:, 3] = 0.12; G.append(g.orient())
    return Prop(name + '_lod2').add('LEAF_impostor', merge(G))


def bake_tree(p, f, r, groups, mat='LEAF_fir', lo=0.34):
    """Vertex colours: sky visibility through the leaf cards, darker towards the trunk, a small tint per bough."""
    L = p.parts[mat]; T = p.parts['T_bark']; W = p.parts.get('T_snow')
    occ = [(L.P, L.F, 0.42), (T.P, T.F, 1.0)] + ([(W.P, W.F, 1.0)] if W else [])
    ao = ray_ao(L.P, L.N, occ, dist=2.6, samples=28, bias=0.06, up=0.7, hemisphere=True)
    rel = L.P - np.array([f.at(z) for z in np.clip(L.P[:, 2], 0, f.H)]); rad = np.linalg.norm(rel[:, :2], axis=1)
    env = np.concatenate([np.full(n, b['L']) for n, b in groups]); depth = np.clip(rad / np.maximum(env, 0.4), 0, 1)
    v = lo + (1 - lo) * np.clip(ao * 1.25, 0, 1) ** 0.9 * (0.45 + 0.55 * smooth(0.05, 0.75, depth))
    tint = np.concatenate([np.tile(np.array([1 + r.normal(0, 0.05), 1.0, 1 + r.normal(0, 0.08)]) * r.uniform(0.86, 1.0), (n, 1)) for n, b in groups])
    L.C[:, :3] = np.clip(v[:, None] * tint * np.array([0.97, 1.0, 0.95]) * np.array(f.tint), 0, 1)
    if W: a = np.clip(ray_ao(W.P, W.N, occ, dist=2.2, samples=28, bias=0.05, up=0.6) * 1.15, 0, 1)[:, None]; W.C[:, :3] = np.array([0.56, 0.66, 0.82]) * (1 - a) + a
    at = ray_ao(T.P, T.N, [(L.P, L.F, 0.42)], dist=3.0, samples=28, bias=0.05, up=0.3, ground=0.0)
    T.C[:, :3] = np.clip(0.35 + 0.65 * at, 0, 1)[:, None]


FIRS = {
    'fir_a': dict(seed=3, H=16.5, R=3.1, base=2.1, r0=0.25),
    'fir_b': dict(seed=8, H=19.0, R=3.2, base=3.0, r0=0.29, ragged=0.24, whorl=0.66, tint=(0.93, 0.97, 1.03)),
    'fir_c': dict(seed=21, H=13.5, R=2.7, base=1.3, r0=0.21, whorl=0.55, tint=(1.05, 1.0, 0.92)),
    'fir_young': dict(seed=33, H=4.3, R=1.28, base=0.22, r0=0.050, whorl=0.30, n=5.5, lean=0.05, dead=0, taper=0.95, tint=(1.03, 1.0, 0.90)),
    'fir_snow_a': dict(seed=5, H=16.0, R=3.0, base=1.9, r0=0.25, whorl=0.66, n=4.7, dead=5, snow=1.0, fill=0.42),
    'fir_snow_b': dict(seed=14, H=12.5, R=2.7, base=1.1, r0=0.20, whorl=0.60, n=5.0, dead=3, snow=1.0, fill=0.6),
}


# ------------------------------------------------------------------------------------------------------- broadleaf skeleton
def colonize(points, seeds, step=0.32, reach=3.0, kill=0.62, up=0.0, iters=220, seed=0):
    """Space colonisation: branches grow from the seed polyline towards attraction points. Returns nodes and parents."""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed); N = [np.asarray(p, float) for p in seeds]; par = [-1] + list(range(len(seeds) - 1)); A = np.asarray(points, float).copy()
    for it in range(iters):
        if not len(A): break
        d, i = cKDTree(np.array(N)).query(A); ok = d < reach
        if not ok.any(): reach *= 1.5; continue
        acc = {}
        for k in np.nonzero(ok)[0]: acc[i[k]] = acc.get(i[k], 0) + (A[k] - N[i[k]]) / (d[k] + 1e-9)
        new = []
        for k, v in acc.items():
            q = N[k] + unit(unit(v) + UP * up + r.normal(0, 0.12, 3)) * step
            new.append((k, q))
        base = len(N); have = cKDTree(np.array(N))
        for k, q in new:
            if have.query(q)[0] > step * 0.35: N.append(q); par.append(int(k))
        if len(N) == base: A = A[d > d.min() + 1e-6]
        d, _ = cKDTree(np.array(N)).query(A); A = A[d > kill]
    return np.array(N), np.array(par)


def pipe_radii(N, par, tip=0.012, power=2.35, r0=None):
    """Branch radii from the number of twigs they carry (pipe model), scaled so that the base has radius r0."""
    n = len(N); a = np.zeros(n); kids = [[] for _ in range(n)]
    for i in range(1, n): kids[par[i]].append(i)
    order = np.argsort(-np.array([0 if p < 0 else 1 for p in par]))
    # children always have larger indices than their parents
    for i in range(n - 1, -1, -1):
        a[i] = tip ** power if not kids[i] else sum(a[k] for k in kids[i])
        if kids[i]: a[i] = max(a[i], tip ** power)
    R = a ** (1 / power)
    if r0: R = tip + (R - tip) * (r0 - tip) / max(R[0] - tip, 1e-6)
    return R, kids


def chains(N, par, R, kids, rmin):
    """Splits the tree into paths that follow the thickest child; only branches thicker than rmin."""
    out, todo = [], [(0, None)]
    while todo:
        i, start = todo.pop(); path = [start, i] if start is not None else [i]
        while True:
            ks = sorted((k for k in kids[i] if R[k] > rmin), key=lambda k: -R[k])
            if not ks: break
            for k in ks[1:]: todo.append((k, i))
            i = ks[0]; path.append(i)
        if len(path) > 1: out.append(path)
    return out


def simplify(P, R, tol):
    """Ramer-Douglas-Peucker on a branch path; radii follow."""
    keep = {0, len(P) - 1}; st = [(0, len(P) - 1)]
    while st:
        a, b = st.pop()
        if b - a < 2: continue
        d = unit(P[b] - P[a]); q = P[a + 1:b] - P[a]; e = np.linalg.norm(q - np.outer(q @ d, d), axis=1); k = int(e.argmax())
        if e[k] > tol: keep.add(a + 1 + k); st += [(a, a + 1 + k), (a + 1 + k, b)]
    k = sorted(keep); return P[k], R[k]


def wood(N, par, R, kids, rmin, sides, tol, tile=1.0, flare=0.5, sway=0.12, root=None, trunk_wobble=None, trunk_rings=None):
    """Tubes for all branches; sides(r) = number of sides for a radius. The first chain is the trunk with a root flare."""
    g = []; top = N[:, 2].max()
    for c, ch in enumerate(chains(N, par, R, kids, rmin)):
        P, r = N[ch].copy(), R[ch].copy()
        for _ in range(2): P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
        if c: r[0] = min(r[0], r[1] * 1.25)
        if c == 0:
            z = P[:, 2]; hs = trunk_rings or [-0.25, 0, 0.15, 0.4, 0.9]; zz = [h for h in hs if h < z[-1]]; zi = np.concatenate([zz, z[z > zz[-1] + 0.45]])
            P = np.column_stack([np.interp(zi, z, P[:, 0]), np.interp(zi, z, P[:, 1]), zi]); r = np.interp(zi, z, r) * (1 + flare * np.exp(-np.maximum(zi, 0) / 0.33)); P2, r2 = simplify(P, r, tol)
            cut = max(1.0, zz[-1] + 1e-3) if trunk_rings else 1.0; low = zi < cut; keep = P2[P2[:, 2] >= cut]; P, r = np.vstack([P[low], keep]), np.concatenate([r[low], r2[P2[:, 2] >= cut]])
        else: P, r = simplify(P, r, tol)
        n = sides(r.max()); wob = trunk_wobble(P) if c == 0 and trunk_wobble else None
        g.append(tube(P, r, n, tile, sway=sway * (np.clip(P[:, 2], 0, None) / top) ** 2, wobble=wob, cap=r[-1] > 0.03))
    return merge(g)


# ----------------------------------------------------------------------------------------------------------- leafy crowns
def fib(n, seed=0):
    """n even directions on the sphere."""
    i = np.arange(n) + 0.5; ph = i * 2.399963 + seed * 1.7; z = 1 - 2 * i / n; q = np.sqrt(1 - z * z); return np.stack([q * np.cos(ph), q * np.sin(ph), z], 1)


class Crown:
    """A crown made of ellipsoid lobes, dressed with leaf cards."""

    def __init__(s, lobes, center, H, seed): s.L = [(np.asarray(c, float), np.asarray(r, float)) for c, r in lobes]; s.c = np.asarray(center, float); s.H = H; s.r = np.random.default_rng(seed)

    def inside(s, p, skip=-1):
        """How deep a point sits in the other lobes: 0 = surface, 1 = centre, negative outside."""
        d = [1 - np.linalg.norm((p - c) / r) for k, (c, r) in enumerate(s.L) if k != skip]; return max(d) if d else -1.0

    def cloud(s, n, seed=1):
        """Attraction points for the branches, mostly in the outer half of the lobes."""
        r = np.random.default_rng(seed); w = np.array([np.prod(q) ** (2 / 3) for _, q in s.L]); k = r.choice(len(s.L), n, p=w / w.sum()); d = unit(r.normal(size=(n, 3))); t = r.uniform(0.35, 0.92, n)[:, None]
        return np.array([s.L[i][0] for i in k]) + d * t * np.array([s.L[i][1] for i in k])

    def cards(s, A, keys, n, size, radial=0.4, droop=0.0, lift=0.26, zmin=1.5, inner=0.12, upright=0.0, jitter=0.5, depth=(0.70, 0.98), bend=0.3, wide=1.0, keep=0.25):
        """n leaf cushions spread evenly over the lobe surfaces. radial: share that points outwards (they make the silhouette), the
        others lie on the surface. upright: pull of the growth direction towards the sky."""
        r = s.r; out = []; w = np.array([np.prod(q) ** (2 / 3) for _, q in s.L]); m = 1.0; cand = []
        while len(cand) < n * (1 - inner) and m < 12:                       # as many even directions per lobe as it takes to fill the budget
            m *= 1.25; cand = []; cnt = np.maximum(3, np.round(w / w.sum() * n * m)).astype(int); r2 = np.random.default_rng(3)
            for k, (c, q) in enumerate(s.L):
                D = unit(fib(cnt[k], k) + r2.normal(0, 0.08, (cnt[k], 3))); P = c + D * q
                cand += [(k, d) for d, p in zip(D, P) if p[2] > zmin and s.inside(p, k) < keep]
        idx = r.permutation(len(cand))[:int(n * (1 - inner))]; jobs = [(cand[i][0], cand[i][1], r.uniform(*depth)) for i in idx]
        for i in range(n - len(jobs)): k = int(r.choice(len(s.L), p=w / w.sum())); jobs.append((k, unit(r.normal(size=3)), r.uniform(0.25, 0.6)))
        for k, d, t in jobs:
            c, q = s.L[k]; p = c + d * q * t; o = unit(unit(d / q) * 0.8 + unit(p - s.c) * 0.35); S = size * r.uniform(0.82, 1.2); key = keys[r.integers(len(keys))]; rect = A.out[key][0]
            if r.random() < radial: g = unit(o + r.normal(0, jitter * 0.6, 3) + UP * (upright - droop)); f = unit(np.cross(g, r.normal(size=3))); f = f if f @ (o * 0.3 + UP) > 0 else -f
            else:
                f = unit(o + r.normal(0, jitter * 0.55, 3)); g = unit(np.cross(f, np.cross(unit(r.normal(0, 1, 3) + UP * upright * 3), f))); g = unit(g + UP * (upright - droop) * 0.5); f = unit(f - g * (f @ g))
            G = puff_card(A, key, p, g, f, S, S / (rect[2] - rect[0]) * (rect[3] - rect[1]) * wide, lift * r.uniform(0.7, 1.3), bool(r.integers(2)))
            lob = unit((G.P - c) / q); cr = unit(G.P - s.c); G.N = unit(lob * 0.62 + cr * 0.42 + G.N * bend + UP * 0.10)
            G.C[:, 3] = np.clip(0.12 * (G.P[:, 2] / s.H) ** 2 + 0.22 + 0.55 * np.clip(((G.P - p) @ g) / S + 0.5, 0, 1), 0, 1)
            out.append((G, k))
        return out


def dress(p, mat, cards, r, wood_mat, dist=3.0, lo=0.30, op=0.40, tint=0.07, gain=1.22, samples=28, wlo=0.34):
    """Ambient occlusion and a little colour variation for a broadleaf tree."""
    G = merge([g for g, _ in cards]); p.add(mat, G); L = p.parts[mat]; T = p.parts.get(wood_mat)
    occ = [(L.P, L.F, op)] + ([(T.P, T.F, 1.0)] if T else [])
    ao = ray_ao(L.P, L.N, occ, dist=dist, samples=samples, bias=0.07, up=0.8); lk = {k: r.normal(0, tint * 0.7) for k in {k for _, k in cards}}
    v = lo + (1 - lo) * np.clip(ao * gain, 0, 1) ** 0.9
    t = np.concatenate([np.tile(np.array([1 + r.normal(0, tint) + lk[k], 1.0 + lk[k] * 0.5, 1 + r.normal(0, tint)]) * r.uniform(0.86, 1.0), (len(g.P), 1)) for g, k in cards])
    L.C[:, :3] = np.clip(v[:, None] * t * 0.97, 0, 1)
    if T: a = ray_ao(T.P, T.N, [(L.P, L.F, op)], dist=3.5, samples=28, bias=0.05, up=0.3, ground=0.0); T.C[:, :3] = np.clip(wlo + (1.04 - wlo) * a, 0, 1)[:, None]


def beech(name, A, seed, H, R, z0, n_lobes, r0, lean=0.0, cards=(760, 210), size=1.12):
    """Broad crown of rounded lobes on a smooth grey trunk that forks into rising limbs."""
    r = np.random.default_rng(seed); zc = z0 + (H - z0) * 0.47; hz = (H - z0) * 0.5; c = np.array([lean * H * 0.5, 0, zc]); lobes = [(c, np.array([R * 0.72, R * 0.72, hz * 0.80]))]
    for k, d in enumerate(fib(n_lobes, seed)):
        q = c + d * np.array([R * 0.66, R * 0.66, hz * 0.70]) * r.uniform(0.86, 1.08); s = r.uniform(0.32, 0.46) * R * (1.08 - 0.22 * abs(d[2])); lobes.append((q + r.normal(0, 0.2, 3), np.array([s * 1.12, s * 1.12, s * 0.86])))
    cr = Crown(lobes, c - UP * hz * 0.25, H, seed + 1); trunk = smooth_path([(0, 0, 0), (r.normal(0, 0.06), r.normal(0, 0.06), z0 * 0.5), (lean * z0 + r.normal(0, 0.1), r.normal(0, 0.1), z0 * 1.05)], 9)
    N, par = colonize(cr.cloud(420, seed + 2), trunk, step=0.42, reach=4.5, kill=0.85, up=0.22, seed=seed); Rr, kids = pipe_radii(N, par, 0.016, 2.2, r0)
    bark = 'T_plaster__8f8a7e'; ph = r.uniform(0, 6.28)
    wob = lambda P: (lambda k, a: 1 + (0.13 * np.cos(a * 5 + ph) + 0.10 * np.cos(a * 3 - ph)) * math.exp(-max(P[k, 2], 0) / 0.5) + 0.02 * np.cos(2 * a + P[k, 2]))
    out = []
    for lod in (0, 1):
        p = Prop(name + ('_lod1' if lod else '')); p.add(bark, wood(N, par, Rr, kids, (0.030, 0.062)[lod], (lambda q: 11 if q > 0.15 else 6 if q > 0.075 else 4) if not lod else (lambda q: 6 if q > 0.15 else 3), (0.05, 0.16)[lod], trunk_wobble=wob, tile=2.0))
        n = cards[lod]; cs = cr.cards(A, ('beech_a', 'beech_b'), n, size * (1.0, 1.75)[lod], radial=0.45, lift=0.17, zmin=z0 * 0.85, inner=(0.12, 0.06)[lod], droop=0.12)
        if not lod: dress(p, 'LEAF_broad', cs, r, bark); base = p
        else: p.add('LEAF_broad', merge([g for g, _ in cs])); transfer(p, base)
        out.append(p)
    return out


def poplar(name, A, seed=6, H=15.0, R=1.22):
    """Lombardy poplar (kavak): all branches rise steeply along the trunk."""
    r = np.random.default_rng(seed); prof = lambda t: np.interp(t, [0, 0.08, 0.30, 0.55, 0.80, 0.93, 1.0], [0.45, 0.72, 1.0, 0.92, 0.62, 0.34, 0.12]) * R; z0 = 1.1; lobes = []
    for t in np.linspace(0.05, 0.95, 9): lobes.append((np.array([0, 0, z0 + t * (H - z0)]), np.array([prof(t) * 0.78, prof(t) * 0.78, 1.25])))
    for i in range(26):
        t = 0.04 + 0.90 * (i + 0.5) / 26; a = i * 2.4 + r.normal(0, 0.3); q = prof(t) * 0.62; lobes.append((np.array([math.cos(a) * q, math.sin(a) * q, z0 + t * (H - z0)]), np.array([0.40, 0.40, r.uniform(1.0, 1.5)]) * (0.75 + 0.5 * prof(t) / R * 0.6)))
    cr = Crown(lobes, (0, 0, H * 0.35), H, seed + 1); z = np.array([-0.25, 0, 0.18, 0.5, 1.2, 3, 5.5, 8, 11, 14.2]); w = np.column_stack([0.10 * np.sin(z * 0.5 + 1), 0.10 * np.sin(z * 0.4), z])
    ph = r.uniform(0, 6.28); R0 = 0.23 * np.clip(1 - z / H, 0.04, 1) ** 0.9 * (1 + 0.6 * np.exp(-np.clip(z, 0, None) / 0.35)); wob = lambda k, a: 1 + (0.14 * np.cos(a * 4 + ph) + 0.08 * np.cos(7 * a)) * math.exp(-max(z[k], 0) / 0.7); out = []
    limbs = []
    for i in range(17):
        h = 1.0 + 9.8 * (i / 17) ** 1.1; a = i * 2.4 + r.normal(0, 0.3); d = np.array([math.cos(a), math.sin(a), 0]); L = r.uniform(2.2, 3.3) * (1 - 0.35 * i / 17); o = np.array([np.interp(h, z, w[:, 0]), np.interp(h, z, w[:, 1]), h]); q = prof((h + L * 0.6 - z0) / (H - z0)) * 0.62
        limbs.append((smooth_path([o, o + d * q * 0.55 + UP * L * 0.30, o + d * q * 0.95 + UP * L], 4), 0.052 * (1 - h / H) + 0.016))
    for lod in (0, 1):
        p = Prop(name + ('_lod1' if lod else '')); W = [tube(w[(0, 1, 3, 4, 5, 7, 9), :] if lod else w, R0[[0, 1, 3, 4, 5, 7, 9]] if lod else R0, (9, 6)[lod], wobble=None if lod else wob, sway=0.12 * (np.clip(z[[0, 1, 3, 4, 5, 7, 9]] if lod else z, 0, None) / H) ** 2)]
        if not lod: W += [tube(P, np.linspace(q, q * 0.35, 4), 4, sway=0.12 * (P[:, 2] / H) ** 2, cap=False) for P, q in limbs]
        p.add('T_bark', merge(W)); cs = cr.cards(A, ('poplar_a',), (790, 235)[lod], (1.02, 1.75)[lod], radial=0.45, zmin=0.9, inner=0.05, upright=1.25, jitter=0.38, lift=0.18, wide=(1.0, 0.9)[lod], keep=0.45)
        if not lod: dress(p, 'LEAF_broad', cs, r, 'T_bark', dist=1.8); base = p
        else: p.add('LEAF_broad', merge([g for g, _ in cs])); transfer(p, base)
        out.append(p)
    return out


def cypress(name, A, seed=12, H=12.0, R=0.92):
    """Mediterranean cypress: a dense dark flame of upright plumes."""
    r = np.random.default_rng(seed); prof = lambda t: np.interp(t, [0, 0.05, 0.25, 0.50, 0.75, 0.90, 1.0], [0.42, 0.68, 1.0, 0.95, 0.66, 0.36, 0.07]) * R; z0 = 0.45; lobes = []
    for i in range(46):
        t = 0.02 + 0.90 * ((i + 0.5) / 46) ** 0.95; a = i * 2.4 + r.normal(0, 0.3); q = prof(t) * r.uniform(0.58, 0.74); lobes.append((np.array([math.cos(a) * q, math.sin(a) * q, z0 + t * (H - z0)]), np.array([0.30, 0.30, r.uniform(0.85, 1.25)]) * (0.6 + 0.5 * prof(t) / R)))
    cr = Crown(lobes, (0, 0, H * 0.4), H, seed + 1); out = []; ph = r.uniform(0, 6)
    z = np.array([-0.2, 0, 0.2, 0.7, 2.0]); w = np.column_stack([0 * z, 0 * z, z]); R0 = np.array([0.24, 0.22, 0.17, 0.14, 0.12]); wob = lambda k, a: 1 + 0.12 * np.cos(a * 4 + ph) + 0.08 * np.cos(a * 7)
    for lod in (0, 1):
        p = Prop(name + ('_lod1' if lod else '')); p.add('T_bark', tube(w, R0, (8, 5)[lod], wobble=wob)); n, m = ((8, 9), (6, 6))[lod]; tz = np.append(np.linspace(0.012, 0.86, m - 1), 0.91); a = np.linspace(0, 2 * math.pi, n + 1)       # closed dark core: nothing shines through
        V, U, N = [], [], []
        for i, t in enumerate(tz):
            for j, b in enumerate(a): d = np.array([math.cos(b), math.sin(b), 0]); V.append(d * prof(t) * (0.62 if i < m - 1 else 0.02) + UP * (z0 + t * (H - z0))); U.append(A.uv('cypress_a', 0.24 + 0.34 * (0.5 - abs((j / n * 4) % 1 - 0.5)) * 2, 1 - A.out['cypress_a'][3] + 0.13 * (1 if i % 2 else -1))); N.append(unit(d + UP * 0.2))
        core = Geo(np.array(V), grid_faces(m, n + 1), np.array(U), np.array(N)).orient(); core.C[:, 3] = 0.12 * (core.P[:, 2] / H) ** 2
        cs = cr.cards(A, ('cypress_a',), (820, 225)[lod], (0.98, 1.62)[lod], radial=0.55, zmin=0.35, inner=0.0, upright=2.2, jitter=0.24, lift=0.14, wide=(1.05, 0.95)[lod], depth=(0.75, 1.02), keep=0.55)
        for i in range((9, 4)[lod]):                                       # the pointed tip
            b = i * 2.4; d = np.array([math.cos(b), math.sin(b), 0]); q = i / (9, 4)[lod]; S = (1.05, 1.3)[lod] * (0.75 + 0.4 * q); g = unit(UP + d * 0.10 * (0.3 + q)); f_ = unit(d - g * (d @ g)); G = puff_card(A, 'cypress_a', d * (0.03 + 0.13 * q) + UP * (H - 0.42 * S - 0.95 * q), g, f_, S, S * 0.36, 0.12)
            G.N = unit(G.N * 0.3 + unit(G.P * [1, 1, 0] + 1e-6) * 0.6 + UP * 0.35); G.C[:, 3] = 0.30; cs.append((G, -2))
        if not lod: dress(p, 'LEAF_broad', cs + [(core, -1)], r, 'T_bark', dist=1.2, op=0.5, lo=0.34, tint=0.045); base = p
        else: p.add('LEAF_broad', merge([g for g, _ in cs] + [core])); transfer(p, base)
        out.append(p)
    return out


def olive(name, A, seed=27, H=5.2, R=2.7):
    """Old olive: short, twisted, fluted trunk that splits early; airy silver-green cushions."""
    r = np.random.default_rng(seed); lobes = []
    for k, d in enumerate(fib(17, seed)):
        if d[2] < -0.55: continue
        c = np.array([0.15, 0, 3.05]) + d * np.array([R * 0.68, R * 0.68, 1.35]) * r.uniform(0.85, 1.1); q = r.uniform(0.60, 0.92); lobes.append((c, np.array([q * 1.15, q * 1.15, q * 0.78])))
    lobes.append((np.array([0.1, 0, 3.5]), np.array([1.2, 1.2, 0.9])))
    cr = Crown(lobes, (0.1, 0, 2.6), H, seed + 1); trunk = smooth_path([(0, 0, 0), (0.10, 0.05, 0.4), (-0.02, -0.05, 0.85), (0.16, 0.02, 1.25)], 6); N, par = colonize(cr.cloud(190, seed + 2), trunk, step=0.24, reach=3.0, kill=0.45, up=0.10, seed=seed)
    jig = np.random.default_rng(seed).normal(0, 0.035, N.shape); jig[:6] = 0; N = N + jig; Rr, kids = pipe_radii(N, par, 0.013, 2.15, 0.30); out = []
    wob = lambda P: (lambda k, a: 1 + 0.22 * np.cos(3 * a + P[k, 2] * 3.0) + 0.15 * np.cos(5 * a - P[k, 2] * 2.6 + 1) + 0.09 * np.cos(8 * a + P[k, 2] * 4) + 0.14 * math.sin(P[k, 2] * 7.5 + 0.6) * np.cos(a + P[k, 2] * 4))
    for lod in (0, 1):
        p = Prop(name + ('_lod1' if lod else '')); p.add('T_bark__d8d2c4', wood(N, par, Rr, kids, (0.022, 0.05)[lod], (lambda q: 20 if q > 0.2 else 8 if q > 0.09 else 5 if q > 0.05 else 4) if not lod else (lambda q: 8 if q > 0.2 else 4 if q > 0.09 else 3), (0.02, 0.08)[lod], flare=0.75, trunk_wobble=wob, trunk_rings=[-0.2, 0, 0.09, 0.2, 0.33, 0.47, 0.62, 0.77, 0.92, 1.07] if not lod else [-0.2, 0, 0.3, 0.8]))
        cs = cr.cards(A, ('olive_a',), (640, 215)[lod], (0.70, 1.12)[lod], radial=0.52, zmin=1.35, inner=0.08, droop=0.10, jitter=0.6, lift=0.18)
        if not lod: dress(p, 'LEAF_broad', cs, r, 'T_bark__d8d2c4', dist=1.5, lo=0.36, wlo=0.55); base = p
        else: p.add('LEAF_broad', merge([g for g, _ in cs])); transfer(p, base)
        out.append(p)
    return out


def snag(name, A, seed=19, H=8.6):
    """Dead fir trunk: silver wood, a sleeve of old bark low down, splintered top, broken branch stubs."""
    r = np.random.default_rng(seed); z = np.array([-0.25, 0.0, 0.16, 0.45, 1.1, 2.2, 3.5, 4.8, 6.0, 7.0, 7.7, 8.15]); w = np.column_stack([0.05 * np.sin(z * 0.7) + z * 0.012, 0.05 * np.sin(z * 0.5 + 1) - 0.05 * math.sin(1), z]); ph = r.uniform(0, 6.28)
    R0 = 0.245 * (1 - 0.055 * np.clip(z, 0, None)) * (1 + 0.65 * np.exp(-np.clip(z, 0, None) / 0.30)); wob = lambda k, a: 1 + (0.20 * np.cos(4 * a + ph) + 0.10 * np.cos(3 * a)) * math.exp(-max(z[k], 0) / 0.4) + 0.05 * np.cos(5 * a + z[k] * 0.8) + 0.03 * np.cos(9 * a); at = lambda h: np.array([np.interp(h, z, w[:, 0]), np.interp(h, z, w[:, 1]), h]); wd = 'T_rock__fbeedb'; out = []
    for lod in (0, 1):
        n = (12, 7)[lod]; ix = slice(None) if not lod else [0, 1, 3, 4, 6, 8, 11]; zz, R1, W = z[ix], R0[ix], w[ix]; k_of = lambda k: (np.arange(len(z))[ix])[k]; g = tube(W, R1, n, 2.0, wobble=lambda k, a: wob(k_of(k), a), cap=False); m = len(zz); jag = r.uniform(0.0, 0.75, n) * np.where(np.arange(n) % 3 == 0, 1.3, 0.55)
        top = np.arange((m - 1) * (n + 1), m * (n + 1)); g.P[top, 2] += np.append(jag, jag[0]); g.UV[:, 1] *= 0.22; c = at(z[-1]) - UP * 0.35       # splinters around a hollow
        rim = g.P[top]; inner = rim * 1.0; inner[:, :2] = c[:2] + (rim[:, :2] - c[:2]) * 0.72; inner[:, 2] -= 0.18; V = np.vstack([rim, inner, c[None]]); q = n + 1; F = [[j, j + 1, q + j + 1] for j in range(n)] + [[j, q + j + 1, q + j] for j in range(n)] + [[q + j, q + j + 1, 2 * q] for j in range(n)]
        cap = Geo(V, F, np.column_stack([V[:, 0], V[:, 2] * 0.3])).orient() if False else Geo(V, F, np.column_stack([V[:, 0], V[:, 2] * 0.3])); cap.N = unit(np.vstack([np.tile(UP, (q, 1)) + unit(rim - c) * 0.3, unit(c - inner) + UP * 0.5, UP[None]])); cap.C[q:, :3] = [0.42, 0.36, 0.30]; cap.C[-1, :3] = 0.2; cap.orient()
        parts = [g, cap]
        for i in range((15, 7)[lod]):
            h = r.uniform(1.4, 7.6); a = i * 2.4 + r.normal(0, 0.4); d = np.array([math.cos(a), math.sin(a), 0]); L = r.choice([0.14, 0.3, 0.6, 1.0]) * r.uniform(0.7, 1.3); e = r.uniform(-0.25, 0.15); q0 = np.interp(h, z, R0) * 0.6; o = at(h) + d * q0; b = 0.045 - 0.0035 * h + 0.012 * L
            P = smooth_path([o, o + d * L * 0.5 + UP * e * L * 0.5, o + d * L + UP * (e - 0.12) * L], 4 if L > 0.4 and not lod else 3 if not lod else 2); t = tube(P, np.linspace(b, b * 0.35, len(P)), (5, 3)[lod], 2.0); t.UV[:, 1] *= 0.3; parts.append(t)
        p = Prop(name + ('_lod1' if lod else '')); p.add(wd, merge(parts)); bz = np.array([-0.25, 0.0, 0.16, 0.45, 1.1, 2.0, 2.9, 3.6]) if not lod else np.array([-0.25, 0.0, 0.45, 1.6, 3.2]); q = len(bz)
        bark = tube(np.array([at(h) for h in bz]), np.interp(bz, z, R0) * 1.07 + 0.006, n, 1.0, wobble=lambda k, a: 1 + (0.20 * np.cos(4 * a + ph) + 0.10 * np.cos(3 * a)) * math.exp(-max(bz[k], 0) / 0.4) + 0.05 * np.cos(5 * a + bz[k] * 0.8), cap=False); e = r.uniform(-1.5, 0.9, n); e = np.append(e, e[0]); tt = np.arange((q - 1) * (n + 1), q * (n + 1)); t2 = tt - (n + 1)
        bark.P[tt, 2] += e; bark.P[t2, 2] += e * 0.55; bark.P[tt, :2] = at(3.4)[:2] + (bark.P[tt, :2] - at(3.4)[:2]) * 0.93; p.add('T_bark', bark)
        if not lod:
            dead = []
            for i in range(7):
                h = r.uniform(2.4, 7.4); a = i * 2.4 + 0.9; d = np.array([math.cos(a), math.sin(a), 0]); L = r.uniform(0.9, 1.6); f3 = Fir.__new__(Fir); o = at(h) + d * 0.12; S = unit(np.cross(UP, d)); X = unit(S * math.cos(a * 3) + UP * math.sin(a * 3)); hw = L / 1.8 * 0.4 * 0.55; V, UV = [], []
                for u in (0.0, 0.5, 1.0):
                    c = o + d * L * u - UP * L * (0.05 * u + 0.28 * u * u)
                    for v, sg in ((1.0, 1), (0.0, -1)): V.append(c + X * hw * sg); UV.append(A.uv('fir_dead', u, v))
                q_ = Geo(np.array(V), grid_faces(3, 2), np.array(UV), np.tile(unit(d * 0.4 + UP), (6, 1))); q_.C[:, 3] = np.repeat([0, 0.1, 0.3], 2); dead.append(q_)
            p.add('LEAF_fir', merge(dead)); T = p.parts
            for g in T.values(): g.C[:, :3] *= np.clip(0.30 + 0.78 * ray_ao(g.P, g.N, [(T[wd].P, T[wd].F, 1.0)], dist=0.8, samples=32, bias=0.03, up=0.2, ground=0.0), 0, 1)[:, None]
            base = p
        if not lod: g = T[wd]; a = np.arctan2(g.P[:, 1], g.P[:, 0]); g.C[:, :3] = np.clip(g.C[:, :3] * (1.0 + 0.30 * noise(np.column_stack([np.cos(a) * 2.6, np.sin(a) * 2.6, g.P[:, 2] * 0.30]), 7))[:, None], 0, 1)      # long streaks of the weather
        else: transfer(p, base)
        out.append(p)
    return out


BROAD = {
    'beech_a': lambda A: beech('beech_a', A, 4, 15.2, 4.9, 3.2, 15, 0.27),
    'beech_b': lambda A: beech('beech_b', A, 9, 12.0, 3.7, 2.6, 12, 0.20, lean=0.05, size=1.05),
    'poplar_a': lambda A: poplar('poplar_a', A), 'olive_a': lambda A: olive('olive_a', A), 'cypress_a': lambda A: cypress('cypress_a', A),
}
OTHER = {'snag_a': lambda A: snag('snag_a', A)}
ALL = ['fir_a', 'fir_b', 'fir_c', 'fir_young', 'fir_snow_a', 'fir_snow_b', 'snag_a', 'beech_a', 'beech_b', 'poplar_a', 'olive_a', 'cypress_a']


def make(n, atlas):
    """-> [base, _lod1] of one tree. atlas(name) -> Atlas"""
    if n in FIRS: f = Fir(**FIRS[n]); A = atlas('LEAF_firsnow' if f.snow else 'LEAF_fir'); b = fir_lod0(n, f, A); return [b, fir_lod1(n, f, A, b)]
    return list(BROAD[n](atlas('LEAF_broad')) if n in BROAD else OTHER[n](atlas('LEAF_fir')))


def finish(out):
    """[base, lod1, base, lod1, …] -> props with _lod2, impostor atlas as WebP. The pictures come from shoot()."""
    place = impostor_layout([b.name for b in out[::2]]); a = impostor_image(place); w = webp_bytes(a, quality=66, alpha_quality=40); save_png(os.path.join(WORK, 'leaf_impostor.png'), on_bg(a)); print(f'LEAF_impostor: {len(w) / 1024:.0f} KB'); props = []
    for b, l1 in zip(out[::2], out[1::2]): props += [b, l1, lod2(b.name, place)]
    return props, w


def pngs(): return {k: os.path.join(WORK, k.lower() + '.rgba.png') for k in tex.ATLAS}


def build(names):
    """While tuning: -> props, images"""
    at = {}; out = []
    for n in names:
        t = time.time(); b, l1 = make(n, lambda k: at.setdefault(k, Atlas(k))); out += [b, l1]; print(f'{n}: {b.tris} / {l1.tris} tris (wood {sum(g.tris for m, g in b.parts.items() if m[0] == "T")}), {time.time() - t:.1f} s', flush=True)
    img = tex.images({m for p in out for m in p.parts})
    for b in out[::2]:
        if '--keep' in sys.argv: break
        t = time.time(); shoot(b, b.name, pngs()); print(f'{b.name}: impostor {time.time() - t:.1f} s', flush=True)
    props, img['LEAF_impostor'] = finish(out); return props, img


if __name__ == '__main__':
    props, img = build([a for a in sys.argv[1:] if a[0] != '-'] or ALL)
    write_glb(os.path.join(TRY, 'trees.glb'), props, img)
