"""Plants of the street kit. Leaves are small pictures of whole twigs (drawn here, leaf by leaf, with the real leaf shapes) on slightly bent
cards. Hundreds of cards need only a few dozen baked pictures: first the light on every card is computed, then the cards are sorted into
groups with nearly the same light, and only one card of each group gets its own place in the picture (sharp leaves, small file).

    b = tree_plane(); d = bake_green([b, …], look, 1024)          # baked models for save_kit / show; one picture for all of them (BA_: cut-out)
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import bake as K
import kit_street_parts as P
import surf as S
from atlas import eyes
from kit_street_parts import C, Mat, canvas, mix, rand, rbox, sc, skin, spline, step, turn, write
from noise import cells
from shape import B, Mesh
from trace import Scene, light

TAU = 2 * math.pi


# ---------------------------------------------------------------------------------------------------- leaf shapes: outline (across, along), veins
def _polar(pts, n=0):
    """Half outline as (angle from the tip in degrees, radius) → closed outline around the base point (0, 0.06)."""
    h = [(r * math.sin(math.radians(a)), 0.06 + r * math.cos(math.radians(a)) * 0.94) for a, r in pts]; o = h + [(-x, y) for x, y in h[::-1] if abs(x) > 1e-6]; return P.spline(o, n, True) if n else np.array(o)


def _blade(w, tip=0.35, base=0.5, n=9):
    """Simple leaf of relative width w; tip, base: how full it is at both ends (small = pointed)."""
    t = np.linspace(0, 1, n); y = np.sin(np.pi * t ** (0.5 + 0.5 * base) * 1.0) ** (0.6 + tip); o = [(w / 2 * a, b) for a, b in zip(y, t)]; return np.array(o + [(-x, b) for x, b in o[-2:0:-1]])


SHAPES = dict(
    plane=(_polar([(0, 1.0), (6, 0.84), (11, 0.80), (13, 0.70), (22, 0.46), (30, 0.60), (36, 0.76), (43, 0.80), (47, 0.92), (54, 0.76), (60, 0.70), (68, 0.44), (78, 0.54), (88, 0.60), (97, 0.68), (106, 0.50), (124, 0.34), (150, 0.20), (180, 0.10)]), [(0, 1), (47, 0.9), (97, 0.62)], 0.085),
    fig=(_polar([(0, 1.0), (12, 0.95), (20, 0.78), (28, 0.50), (36, 0.62), (46, 0.88), (58, 0.86), (66, 0.66), (75, 0.45), (86, 0.56), (102, 0.62), (120, 0.52), (145, 0.36), (168, 0.26), (180, 0.10)], 3), [(0, 0.95), (50, 0.82), (100, 0.52)], 0.07),
    geranium=(_polar([(0, 0.86), (12, 0.92), (24, 0.84), (36, 0.92), (50, 0.86), (64, 0.94), (80, 0.88), (95, 0.95), (112, 0.88), (128, 0.92), (146, 0.84), (160, 0.72), (172, 0.40), (180, 0.10)], 3) * (0.62, 0.55) + (0, 0.42), [(0, 0.8), (50, 0.7), (100, 0.7)], 0.06),
    ivy=(_polar([(0, 1.0), (14, 0.72), (28, 0.52), (46, 0.72), (56, 0.60), (80, 0.52), (112, 0.62), (135, 0.42), (165, 0.24), (180, 0.10)], 2), [(0, 0.9), (46, 0.65), (112, 0.5)], 0.07),
    olive=(_blade(0.17, 0.1, 0.6), [(0, 0.95)], 0.05), blade=(_blade(0.30, 0.25, 0.7), [(0, 0.92)], 0.05), laurel=(_blade(0.36, 0.1, 0.5), [(0, 0.95)], 0.05), needle=(_blade(0.09, 0.2, 0.8, 5), [], 0.0), petal=(_blade(0.62, -0.25, 1.2, 9), [], 0.0), drop=(_blade(0.5, 0.1, 0.4, 7), [], 0.0))


class Spray:
    """Picture of a twig: colour (linear), relief in metres, alpha. Origin at the middle of the lower edge, y up, metres."""
    SS = 2

    def __init__(s, w, h, px=360, seed=1):
        s.W, s.H = w, h; s.k = px * s.SS / max(w, h); s.nx, s.ny = int(round(w * s.k)), int(round(h * s.k)); s.c = np.zeros((s.ny, s.nx, 3), np.float32); s.h = np.zeros((s.ny, s.nx), np.float32); s.a = np.zeros((s.ny, s.nx), np.float32); s.r = np.random.default_rng(seed)

    def _stamp(s, Q, col, relief, shadow=0.45, blur=0.010):
        """Q: outline in metres. col, relief: functions of the points (n, 2) inside."""
        q = np.column_stack([(Q[:, 0] + s.W / 2) * s.k, (s.H - Q[:, 1]) * s.k]); pad = int(blur * 3 * s.k) + 3; x0, y0 = np.maximum(0, np.floor(q.min(0)).astype(int) - pad); x1, y1 = np.minimum((s.nx, s.ny), np.ceil(q.max(0)).astype(int) + pad)
        if x1 - x0 < 2 or y1 - y0 < 2: return
        im = Image.new('L', (int(x1 - x0), int(y1 - y0)), 0); ImageDraw.Draw(im).polygon([tuple(p) for p in q - (x0, y0)], fill=255); m = np.asarray(im) > 127
        if shadow: sh = np.asarray(im.filter(ImageFilter.GaussianBlur(blur * s.k)), np.float32) / 255; w = s.c[y0:y1, x0:x1]; w *= (1 - shadow * sh * (~m) * (s.a[y0:y1, x0:x1] > 0))[..., None]
        yy, xx = np.nonzero(m)
        if not len(yy): return
        p = np.column_stack([(xx + x0 + .5) / s.k - s.W / 2, s.H - (yy + y0 + .5) / s.k]).astype(np.float32); s.c[yy + y0, xx + x0] = col(p); s.h[yy + y0, xx + x0] = relief(p); s.a[yy + y0, xx + x0] = 1

    def fits(s, Q, m=0.004): return Q[:, 0].min() > -s.W / 2 + m and Q[:, 0].max() < s.W / 2 - m and Q[:, 1].min() > 0 and Q[:, 1].max() < s.H - m

    def leaf(s, x, y, ang, L, shape, a, b, bright=1.0, squash=1.0, fold=0.22, dead=0.03, force=False, vein=0.35, ring=None):
        """One leaf: base at (x, y), tip towards ang (degrees clockwise from up). squash: seen at an angle, narrower."""
        O, V, mid = SHAPES[shape]; t = math.radians(ang); u, v = np.array([math.cos(t), -math.sin(t)]), np.array([math.sin(t), math.cos(t)]); Q = np.array([x, y]) + L * (O[:, :1] * squash * u + O[:, 1:] * v)
        if not s.fits(Q):
            if not force: return False
        r = s.r; A, B2 = C(a), C(b); k = r.random(); base = mix(A[None], B2[None], np.array([k]))[0] * bright * r.uniform(0.80, 1.20)
        if r.random() < dead: base = C(['#a8893a', '#8f6a30', '#b9a548'][r.integers(3)]) * bright * 0.9
        tl = r.normal(0, 0.20, 2); light_side = r.choice([-1, 1]); vs = [(math.sin(math.radians(q)) * l * sg, 0.06 + math.cos(math.radians(q)) * l * 0.94) for q, l in V for sg in ((1, -1) if q else (1,))]

        def loc(p): d = (p - (x, y)) / L; return (d @ u) / squash, d @ v

        def col(p):
            a_, b_ = loc(p); c = np.broadcast_to(base, (len(p), 3)).copy(); f = 1 + 0.10 * light_side * np.sign(a_) * step(np.abs(a_), 0.0, 0.03) + 0.16 * (b_ - 0.5); d = np.full(len(p), 9.0)
            for vx, vy in vs: q = np.clip((a_ * vx + (b_ - 0.06) * (vy - 0.06)) / (vx * vx + (vy - 0.06) ** 2 + 1e-9), 0, 1); d = np.minimum(d, np.hypot(a_ - q * vx, b_ - 0.06 - q * (vy - 0.06)) + 0.012 * q)
            if vs: g = step(d, 0.026, 0.010) * vein; c = c * (1 - g)[:, None] + np.minimum(c * 1.9 + 0.02, 0.6) * g[:, None]; n = 0.5 + 0.5 * np.sin((b_ * 34 + np.abs(a_) * 26)); f = f * (0.96 + 0.07 * n)
            if ring: e = np.hypot(a_, b_ - 0.45); f = f * (1 - 0.45 * step(np.abs(e - 0.24), 0.10, 0.03))
            return (c * f[:, None]).astype(np.float32)

        def rel(p): a_, b_ = loc(p); return ((tl[0] * a_ + tl[1] * (b_ - 0.5) - fold * np.abs(a_)) * L * 0.55).astype(np.float32)
        s._stamp(Q, col, rel); return True

    def twig(s, pts, r0, r1, color='#6d5a40'):
        """Tapering stalk through the points."""
        q = spline(pts, 5); d = np.gradient(q, axis=0); n = np.column_stack([-d[:, 1], d[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; w = np.linspace(r0, r1, len(q))[:, None]; col = C(color); s._stamp(np.concatenate([q + n * w, (q - n * w)[::-1]]), lambda p: np.broadcast_to(col, (len(p), 3)), lambda p: np.zeros(len(p), np.float32), 0.3, 0.005); return q

    def dot(s, x, y, r, a, b=None, bright=1.0, squash=1.0, hi=0.35):
        """Small round thing (fruit, bud, floret) with a soft highlight."""
        k = np.arange(14) * TAU / 14; Q = np.column_stack([x + r * squash * np.cos(k), y + r * np.sin(k)]); c0 = mix(C(a)[None], C(b or a)[None], np.array([s.r.random()]))[0] * bright

        def col(p): d = np.hypot((p[:, 0] - x) / squash, p[:, 1] - y) / r; e = np.hypot(p[:, 0] - x + 0.3 * r, p[:, 1] - y - 0.35 * r) / r; return (c0 * (1.08 - 0.45 * d ** 2 + hi * np.clip(1 - e * 1.6, 0, 1))[:, None]).astype(np.float32)
        s._stamp(Q, col, lambda p: (r * 0.8 * np.sqrt(np.maximum(0, 1 - ((p[:, 0] - x) ** 2 + (p[:, 1] - y) ** 2) / r ** 2))).astype(np.float32), 0.35, r * 0.4)

    def done(s):
        """→ (h, w, 5): colour, alpha, relief at half resolution; colours bleed into the holes."""
        from scipy import ndimage as nd
        a = s.a; m = a > 0; iy, ix = nd.distance_transform_edt(~m, return_distances=False, return_indices=True); c, h = s.c[iy, ix], s.h[iy, ix]; ny, nx = s.ny // s.SS * s.SS, s.nx // s.SS * s.SS; f = lambda q: q[:ny, :nx].reshape(ny // s.SS, s.SS, nx // s.SS, s.SS, *q.shape[2:]).mean((1, 3)); wa = f(a); cc = f(c * a[..., None]) / np.maximum(wa, 1e-6)[..., None]; cc = np.where(wa[..., None] > 0.02, cc, f(c)); return np.dstack([cc, wa, f(h)]).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- twigs
def twig_plane(seed):
    """Oriental plane: large lobed leaves on long stalks. Card 0.80 × 0.80 m."""
    s = Spray(0.80, 0.80, 400, seed); r = s.r; q = s.twig([(0, 0), (r.uniform(-.03, .03), 0.25), (r.uniform(-.08, .08), 0.52)], 0.006, 0.002); G_ = ('#40611f', '#85a63e'); n = 0
    for i in range(400):
        x, y = r.uniform(-0.34, 0.34), r.uniform(0.02, 0.72); a = math.degrees(math.atan2(x, y - 0.18)) + r.normal(0, 32); L = r.uniform(0.15, 0.21); n += s.leaf(x * 0.75, y, a, L, 'plane', *G_, bright=0.62, squash=r.uniform(0.7, 1.0))
        if n > 13: break
    n = 0
    for i in range(500):
        t = r.uniform(0.1, 1); p = q[int(t * (len(q) - 1))]; a = r.uniform(-125, 125) * (1.1 - 0.35 * t); st_ = r.uniform(0.03, 0.20); d = np.array([math.sin(math.radians(a)), math.cos(math.radians(a)) - 0.12]); e = p + d * st_; ok = s.leaf(e[0], e[1], a + r.normal(0, 22), r.uniform(0.15, 0.215), 'plane', *G_, bright=r.uniform(0.85, 1.12), squash=r.uniform(0.72, 1.0)); n += ok
        if ok and st_ > 0.08: s.twig([p, (p + e) / 2 + (0, 0.008), e], 0.0022, 0.0016, '#8f9a55')
        if n > 15: break
    return s.done()


def twig_fig(seed):
    s = Spray(0.80, 0.80, 400, seed); r = s.r; q = s.twig([(0, 0), (r.uniform(-.03, .03), 0.3), (r.uniform(-.06, .06), 0.5)], 0.012, 0.006, '#8a8472'); G_ = ('#3b6428', '#7aa446'); n = 0
    for i in range(300):
        x, y = r.uniform(-0.3, 0.3), r.uniform(0.0, 0.6); n += s.leaf(x * 0.8, y, math.degrees(math.atan2(x, y - 0.15)) + r.normal(0, 30), r.uniform(0.155, 0.20), 'fig', *G_, bright=0.60, squash=r.uniform(0.70, 1.0))
        if n > 13: break
    for i in range(3): p = q[int(r.uniform(.4, .95) * (len(q) - 1))]; s.dot(p[0] + r.choice([-1, 1]) * 0.028, p[1], 0.022, '#6f8f3a', '#5a3a4e')
    n = 0
    for i in range(400):
        t = r.uniform(0.2, 1); p = q[int(t * (len(q) - 1))]; a = r.uniform(-120, 120); st_ = r.uniform(0.04, 0.14); d = np.array([math.sin(math.radians(a)), math.cos(math.radians(a)) - 0.1]); e = p + d * st_; ok = s.leaf(e[0], e[1], a + r.normal(0, 20), r.uniform(0.155, 0.21), 'fig', *G_, bright=r.uniform(0.85, 1.12), squash=r.uniform(0.72, 1.0), dead=0.02); n += ok
        if n > 14: break
    return s.done()


def pinnate(s, x, y, ang, L, a, b, bright=1.0, n=6, leaflet=0.055, shape='blade', curve=22):
    """Compound leaf of the wisteria: pairs of leaflets along a bent stalk and one at the tip."""
    pts = []; t = math.radians(ang); p = np.array([x, y])
    for i in range(n + 1): pts.append(p.copy()); p = p + L / n * np.array([math.sin(t), math.cos(t)]); t += math.radians(curve / n) * (1 if ang >= 0 else -1)
    s.twig(pts, 0.0018, 0.0010, '#87964a')
    for i in range(1, n + 1):
        d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1])); l = leaflet * (1.05 - 0.35 * abs(i / n - 0.45))
        for sg in ((-1, 1) if i < n else (0,)): s.leaf(pts[i][0], pts[i][1], g + sg * 58 + s.r.normal(0, 7), l * (1.15 if sg == 0 else 1), shape, a, b, bright * s.r.uniform(0.86, 1.14), s.r.uniform(0.75, 1.05), dead=0.01, vein=0.2)


def twig_wisteria(seed):
    s = Spray(0.62, 0.62, 400, seed); r = s.r; G_ = ('#557c30', '#a5c054'); s.twig([(0, 0), (r.uniform(-.04, .04), 0.16), (r.uniform(-.05, .05), 0.3)], 0.004, 0.0015, '#6d5a40')
    for i in range(24): pinnate(s, r.uniform(-.13, .13), r.uniform(0.02, 0.34), r.uniform(-130, 130), r.uniform(0.16, 0.24), *G_, bright=0.52, n=6)
    for i in range(19): pinnate(s, r.uniform(-.08, .08), r.uniform(0.04, 0.36), r.uniform(-125, 125), r.uniform(0.17, 0.25), *G_, bright=r.uniform(0.9, 1.12), n=6)
    return s.done()


def raceme(seed, W=0.17, H=0.42):
    """Hanging flower of the wisteria; the card's upper edge is where it is fixed."""
    s = Spray(W, H, 420, seed); r = s.r; L = H - 0.02; s.twig([(0, H), (r.uniform(-.006, .006), H * 0.5), (r.uniform(-.01, .01), 0.02)], 0.0022, 0.0010, '#8a8f55')
    for ly in range(2):
        for i in range(150):
            t = 1 - i / 150; y = H - 0.012 - L * t; w = (W * 0.44) * math.sin(math.pi * min(1, (1 - t) * 0.86 + 0.14)) ** 0.6 * (1 - 0.72 * t ** 2.2); x = r.uniform(-1, 1) * w; k = t; a, b = ('#cdb9ea', '#a98fd8') if k < 0.45 else ('#9f82d2', '#7a5cb8') if k < 0.8 else ('#6b4da6', '#53408a'); br = (0.60 if ly == 0 else 1.0) * r.uniform(0.82, 1.18); sz = 0.013 * (1.15 - 0.55 * k)
            if k < 0.82: s.leaf(x, y, r.uniform(-60, 60), sz * 1.9, 'petal', a, b, br, 1.0, 0.1, 0.0, vein=0); s.dot(x + r.uniform(-.004, .004), y + 0.002, sz * 0.42, '#6a49a8', '#8a62bd', br)
            else: s.dot(x, y, sz * 0.62, a, b, br, 0.8)
    return s.done()


def twig_olive(seed):
    s = Spray(0.36, 0.36, 380, seed); r = s.r; G_ = ('#4d5f35', '#8f9c72')
    for ly, br in ((0, 0.55), (1, 1.0)):
        for k in range(5 if ly else 4):
            a0 = r.uniform(-62, 62); L = r.uniform(0.20, 0.30); t = math.radians(a0); p = np.array([r.uniform(-.03, .03), r.uniform(0.0, 0.06)]); pts = [p]; n = 9
            for i in range(n): t += math.radians(r.normal(0, 5) + 1.5 * np.sign(a0)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, 0.0020, 0.0008, '#7d7a62')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1]))
                for sg in ((-1, 1) if i < n else (0,)): s.leaf(*pts[i], g + sg * r.uniform(28, 62), r.uniform(0.042, 0.060), 'olive', *(('#a9b49a', '#c3ccb4') if r.random() < 0.18 else G_), br * r.uniform(0.85, 1.15), 1.0, 0.12, 0.01, vein=0.25)
            if ly and k % 2: i = r.integers(2, 7); s.dot(pts[i][0] + 0.010, pts[i][1] - 0.012, 0.0085, '#5b6b2a', '#33253a', 1, 0.8)
    return s.done()


def twig_cypress(seed):
    """Upright feathery spray."""
    s = Spray(0.24, 0.42, 400, seed); r = s.r; G_ = ('#22401f', '#4f7333')

    def grow(p, a, L, w, d, br):
        n = max(3, int(L / 0.012)); pts = [np.array(p, float)]; t = math.radians(a)
        for i in range(n): t += math.radians(r.normal(0, 3) - a * 0.03); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
        if all(abs(q[0]) < 0.115 and q[1] < 0.41 for q in pts): k = r.random(); s.twig(pts[::max(1, n // 3)] if n > 4 else pts, w, w * 0.45, '#%02x%02x%02x' % tuple(int(v) for v in np.clip((np.array((0x30, 0x56, 0x28)) * (1 - k) + np.array((0x70, 0x98, 0x46)) * k) * br ** 0.45, 0, 255)))
        if d:
            for i in range(1, n, 1): grow(pts[i], math.degrees(t) + r.choice([-1, 1]) * r.uniform(22, 44), L * r.uniform(0.26, 0.42) * (1.1 - 0.6 * i / n), w * 0.8, d - 1, br)
    for i in range(5): grow((r.uniform(-.05, .05), 0.0), r.uniform(-20, 20), r.uniform(0.22, 0.32), 0.0042, 1, 0.45)
    for i in range(6): grow((r.uniform(-.05, .05), r.uniform(0.0, 0.05)), r.uniform(-18, 18), r.uniform(0.24, 0.34), 0.0040, 1, 1.0)
    del G_; return s.done()


def twig_geranium(seed):
    s = Spray(0.24, 0.24, 360, seed); r = s.r; G_ = ('#3f6b25', '#84ab43')
    for ly, br, m in ((0, 0.52, 7), (1, 1.0, 7)):
        n = 0
        for i in range(200):
            x, y = r.uniform(-0.085, 0.085), r.uniform(0.0, 0.17); ok = s.leaf(x, y, math.degrees(math.atan2(x, y + .02)) * 0.7 + r.normal(0, 25), r.uniform(0.065, 0.088), 'geranium', *G_, br * r.uniform(0.88, 1.1), r.uniform(0.75, 1.0), 0.10, 0.03, ring=True, vein=0.25); n += ok
            if ok and ly: s.twig([(x * 0.3, max(0, y - .05)), (x, y + 0.004)], 0.0015, 0.0012, '#7f9a4a')
            if n >= m: break
    return s.done()


def umbel(seed, a, b):
    """Round flower head of a geranium with buds, 0.13 m."""
    s = Spray(0.14, 0.17, 340, seed); r = s.r; s.twig([(0, 0), (0.002, 0.05), (0, 0.095)], 0.0018, 0.0016, '#7f9a4a')
    for i in range(7): t = r.uniform(-100, 100); s.dot(0.052 * math.sin(math.radians(t)), 0.095 + 0.045 * math.cos(math.radians(t)) - 0.01, 0.0055, '#7f9a4a', a, 0.9, 0.7)
    for ly, br, m, R_ in ((0, 0.62, 11, 0.050), (1, 1.0, 13, 0.044)):
        for i in range(m):
            t = i * 2.39996 + seed; q = R_ * math.sqrt((i + .5) / m); x, y = q * math.sin(t), 0.098 + q * math.cos(t) * 0.92; g = r.uniform(0, 72); z = r.uniform(0.0165, 0.0205); w = br * r.uniform(0.88, 1.12)
            for k in range(5): s.leaf(x, y, g + 72 * k, z, 'petal', a, b, w, 1.0, 0.15, 0.0, vein=0)
            s.dot(x, y, 0.0025, '#f3e6c0', '#8a1420', w)
    return s.done()


def twig_lavender(seed):
    """Flower spikes above grey-green leaves. Card 0.26 × 0.46 m."""
    s = Spray(0.26, 0.46, 460, seed); r = s.r
    for ly, br, m in ((0, 0.6, 12), (1, 1.0, 13)):
        for i in range(m * 3): s.leaf(r.uniform(-.09, .09), r.uniform(0, 0.03), r.normal(0, 20), r.uniform(0.10, 0.20), 'needle', '#66785a', '#9fac86', br * r.uniform(0.85, 1.15), 0.9, 0.05, 0.02, vein=0)
        for i in range(m):
            x = r.uniform(-.075, .075); a = x * 260 + r.normal(0, 5); L = r.uniform(0.27, 0.40); t = math.radians(a); e = np.array([x + math.sin(t) * L, L * math.cos(t)]); s.twig([(x, 0), (x + math.sin(t) * L * 0.45, L * 0.5 * math.cos(t)), e], 0.0016, 0.0010, '#8b9c6c'); d = np.array([math.sin(t), math.cos(t)]); h = r.uniform(0.055, 0.085)
            for j in range(26): q = j / 26; p = e - d * h * (1 - q) + np.array([d[1], -d[0]]) * r.uniform(-1, 1) * 0.0078 * (1 - 0.55 * q); s.leaf(p[0], p[1], a + r.uniform(-75, 75), 0.0125, 'petal', '#6a4fa6', '#a78bd6', br * r.uniform(0.8, 1.2), 0.9, 0.1, 0.0, vein=0)
    return s.done()


# ---------------------------------------------------------------------------------------------------- cards
def scatter(c, k=0.11):
    """Light that wanders from leaf to leaf inside a crown (the baker follows only one bounce): keeps the shaded side green instead of black."""
    return c * np.asarray(P.Now.look.sun, np.float32) / math.pi * k


def twigs(name, pics, soft=0.42, rough=0.50, spec=0.30, relief=1.0):
    """Material of cards. pics: pictures from Spray.done(); uv: u + 2 · number of the picture, v."""
    avg = np.mean([(q[..., :3] * q[..., 3:4]).sum((0, 1)) / q[..., 3].sum() for q in pics], 0); pads = [np.pad(q, ((2, 2), (2, 2), (0, 0)), mode='edge') for q in pics]
    for q in pads: q[:2, :, 3] = 0; q[-2:, :, 3] = 0; q[:, :2, 3] = 0; q[:, -2:, 3] = 0

    def f(q):
        k = np.floor(q.uv[:, 0] / 2 + 1e-4).astype(int); u, v = np.clip(q.uv[:, 0] - 2 * k, 0, 1), np.clip(q.uv[:, 1], 0, 1); o = np.zeros((q.n, 5), np.float32)
        for i in np.unique(k): m = k == i; o[m] = S.sample(pads[i % len(pads)], u[m], v[m], False, 1.5)
        c = sc(o[:, :3], 0.86 + 0.28 * q.rnd); return dict(c=c, h=o[:, 4] * relief, paint=0.0, rough=rough, a=o[:, 3], emit=scatter(c))
    m = Mat(name, f, avg=avg * 0.8, rough=rough, spec=spec, soft=soft, cut=True); m.n = len(pics); return m


class Plant(B):
    """Mesh builder that remembers its cards."""
    def __init__(s, name, seed=1): super().__init__(name, seed); s.cards = []

    def card(s, p, d, n, w, h, m, group, out=None, bend=0.0, seg=2, wind=None, pic=None, keep=1.0, hang=False):
        """Card with its lower edge centred on p; d: direction in which the twig grows, n: rough direction of the visible side, out: direction
        for soft light (default n). bend: the tip leans away from n by that share of its length. hang: p is the middle of the upper edge."""
        p, d, n = (np.asarray(a, float) for a in (p, d, n)); d = d / np.linalg.norm(d); sd = np.cross(d, n); L = np.linalg.norm(sd); sd = np.array([1.0, 0, 0]) if L < 1e-5 else sd / L; n = np.cross(sd, d); out = n if out is None else np.asarray(out, float); out = out / (np.linalg.norm(out) + 1e-9)
        k = int(s.r.integers(m.n)) if pic is None else pic; f0 = len(s.f); rows = []; ts = np.linspace(0, 1, seg + 1); q0 = p - d * h if hang else p
        for t in ts: e = q0 + d * h * t - n * bend * h * (t * t if not hang else (1 - t) ** 2); rows.append((e - sd * w / 2, e + sd * w / 2))
        sid = s._sid(); old = s._an; s._an = (wind if wind is not None else 0.0, 0, 0)
        for i in range(seg): (a, b_), (c, e) = rows[i], rows[i + 1]; s.face((a, b_, e, c), m, ((2 * k, ts[i]), (2 * k + 1, ts[i]), (2 * k + 1, ts[i + 1]), (2 * k, ts[i + 1])), float(s.r.random()) if i == 0 else s.rn[-1], False, sid)
        s._an = old; M3 = s.M[:3, :3]; s.cards.append(dict(f0=f0, f1=len(s.f), out=M3 @ out, group=group, keep=keep, k=k))


def cards_of(b, m):
    """→ per card its triangles; sets soft normals: mostly the direction `out` (light of the whole crown), a little the card itself."""
    of = np.full(len(b.f), -1)
    for i, c in enumerate(b.cards): of[c['f0']:c['f1']] = i
    ci = of[m.poly]; k = np.nonzero(ci >= 0)[0]
    if len(k): O = np.array([c['out'] for c in b.cards])[ci[k]]; s_ = np.sign((m.fn[k] * O).sum(1)); q = m.cn[k] * 0.55 + O[:, None] * 0.75; q /= np.linalg.norm(q, axis=2, keepdims=True); m.cn[k] = q; del s_
    return ci


def around(m, n=14):
    """Places of a camera all around a plant, below, beside and above it."""
    lo, hi = m.V.min(0), m.V.max(0); c = (lo + hi) / 2; R_ = np.linalg.norm(hi - lo); return np.array([(c[0] + R_ * k * math.cos(TAU * (i + j * .5) / n), c[1] + R_ * k * math.sin(TAU * (i + j * .5) / n), lo[2] + z) for j, (k, z) in enumerate(((1.6, 0.6), (1.8, 0.5 * (hi[2] - lo[2])), (1.6, 1.6 * (hi[2] - lo[2])))) for i in range(n)], np.float32)


def bake_green(plants, look, size=1024, height=None, groups=None, budget=2400, ground=None, gap=44.0, n_sun=10, n_sky=24, quality=1.0, verbose=True, wall=None, bare=False, dense=None, **kw):
    """plants: builders (Plant). groups: {name of a card group: number of pictures}. budget: triangles per plant (or a dictionary by name).
    ground, wall: lists of meshes (or None) that stand around each plant and shade it (they are not baked).
    dense: {group: factor} more pixels per metre for some cards; materials of the wood may have their own factor `dens`.
    bare: the wood keeps every face that shows from any side, also between the leaves (the level turns trees round); True or the names of the plants."""
    groups = groups or {}; n = len(plants); full = []; info = []
    for i, b in enumerate(plants): m = b.mesh(); ci = cards_of(b, m); full.append(m); info.append(ci)
    # which cards the camera sees: rays from the camera lose 45 % at every card they pass
    keep = []
    for b, m, ci in zip(plants, full, info):
        nc = len(b.cards); see = np.zeros(nc); sc_ = Scene(m.V, m.tri, np.zeros((len(m.tri), 3))); E = eyes(m, 9, 16)[::2]; cards = np.nonzero(ci >= 0)[0]; T = m.V[m.tri[cards]]; own = ci[cards]
        for e in E:
            for w in ((.6, .2, .2), (.2, .6, .2), (.2, .2, .6)):
                p = np.einsum('ijk,j->ik', T, w); d = p - e; L = np.linalg.norm(d, axis=1); d /= L[:, None]; o = np.repeat(e[None], len(p), 0).astype(np.float64); left = L.copy(); tr = np.ones(len(p)); live = np.arange(len(p))
                for _ in range(6):
                    q, t = sc_.hit(o[live], d[live]); h = (q >= 0) & (t < left[live] - 0.03); tr[live[h]] *= np.where(ci[q[h]] >= 0, 0.50, 0.0); live = live[h]; t = t[h]
                    if not len(live): break
                    o[live] += d[live] * (t[:, None] + 0.004); left[live] -= t + 0.004
                np.add.at(see, own, tr * np.abs((d * m.fn[cards]).sum(1)))
        area = np.bincount(own, m.area[cards], nc); see = see / (3 * len(E)) / np.maximum(1, np.bincount(own, minlength=nc)) * np.sqrt(area / area.mean()) * np.array([c['keep'] for c in b.cards]); rest = m.tri[ci < 0]; free = bare is True or bool(bare) and m.name in bare; vis = K.visibility(m, around(m) if free else eyes(m), Scene(m.V, rest, np.zeros((len(rest), 3))) if free and len(rest) else sc_); solid = (ci < 0) & (vis > 0); bd = (budget.get(m.name, 2400) if isinstance(budget, dict) else budget) - solid.sum(); order = np.argsort(-see); tc = np.bincount(own, minlength=nc); cum = np.cumsum(tc[order]); on = np.zeros(nc, bool); on[order[(cum <= bd) & (see[order] > 1e-4)]] = True; keep.append((on, solid, see)); del rest
        if verbose: print(f'{m.name}: {solid.sum()} solid triangles, {on.sum()} of {nc} cards', flush=True)
    # light on every card that stays
    ex = [q for l in (ground, wall) if l for q in l if q is not None]; P_, N_, G_, own, plant, W_ = [], [], [], [], [], []
    shift = [np.array([i * gap, 0, 0]) for i in range(n)]; allm = Mesh.join([K._shift(m, o) for m, o in zip(full, shift)], 'green'); allm.lights = [(tuple(np.add(l[0], o)), tuple(np.add(l[1], o)), *l[2:]) for m, o in zip(full, shift) for l in getattr(m, 'lights', ())]; sc_ = K.scene_of(allm, ex); aci = np.concatenate(info); part = allm.part
    base = np.cumsum([0] + [len(b.cards) for b in plants]); gid = np.where(aci >= 0, aci + base[part], -1); on = np.concatenate([k[0] for k in keep]); see = np.concatenate([k[2] for k in keep]); cg = np.array([c['group'] for b in plants for c in b.cards]); cp = np.concatenate([[i] * len(b.cards) for i, b in enumerate(plants)]).astype(int); tr = np.nonzero((gid >= 0) & on[np.maximum(gid, 0)])[0]
    for w in ((.62, .19, .19), (.19, .62, .19), (.19, .19, .62)): w = np.array(w); P_.append(np.einsum('ijk,j->ik', allm.V[allm.tri[tr]], w)); q = np.einsum('ijk,j->ik', allm.cn[tr], w); N_.append(q / np.linalg.norm(q, axis=1, keepdims=True)); G_.append(allm.fn[tr]); own.append(gid[tr]); W_.append(np.einsum('ijk,j->ik', allm.uv[tr], w))
    P_, N_, G_, own, W_ = (np.concatenate(a) for a in (P_, N_, G_, own, W_)); G_ = np.where(((G_ * N_).sum(1) < 0)[:, None], -G_, G_); sun, amb, *_ = light(sc_, look, P_, N_, G_, 8, 20, np.full(len(P_), 0.08), 0.45, 3); L = look.dir; e = look.sun.mean() / math.pi * np.clip(N_ @ L, 0, 1) * sun; bk = np.clip(-(G_ @ L), 0, 1) * sc_.shade((P_ - G_ * 0.004).astype(np.float32), np.broadcast_to(L.astype(np.float32), P_.shape)) * look.sun.mean() / math.pi * 0.5; I = np.sqrt((e + bk + amb.mean(1)) * look.exposure); v = W_[:, 1] - 0.5; cnt = np.bincount(own, minlength=len(on)).clip(1); mean = np.bincount(own, I, len(on)) / cnt; warm = np.bincount(own, (e + bk) / (e + bk + amb.mean(1) + 1e-3), len(on)) / cnt; grad = np.bincount(own, (I - mean[own]) * v, len(on)) / cnt; F = np.column_stack([mean / (mean[on].std() + 1e-3), warm * 1.6, grad / (grad[on].std() + 1e-3) * 0.45]); r = np.random.default_rng(5)
    rep = np.full(len(on), -1); reps = []
    for g in np.unique(cg[on]):                                                # sort the cards of each group by light
        ids = np.nonzero(on & (cg == g))[0]; k = max(1, min(len(ids), int(round(groups.get(g, 24) * quality)))); X = F[ids]; c = X[r.choice(len(ids), k, False)]
        for _ in range(25):
            a = ((X[:, None] - c[None]) ** 2).sum(2).argmin(1)
            for j in range(k):
                if (a == j).any(): c[j] = X[a == j].mean(0)
                else: c[j] = X[r.integers(len(ids))]
        D = ((X[:, None] - c[None]) ** 2).sum(2); tk = []; order = np.argsort(c[:, 0])
        for j in order: s_ = D[:, j] - 0.02 * see[ids] / see[ids].max(); s_[tk] = 1e9; tk.append(int(s_.argmin()))
        tk = np.array(tk); c2 = X[tk]; D = ((X[:, None] - c2[None]) ** 2).sum(2) + r.uniform(0, 0.10, (len(ids), k)); rep[ids] = ids[tk[D.argmin(1)]]; rep[ids[tk]] = ids[tk]; reps += list(ids[tk])
    # bake the wood and one card of every group; all other cards stand around them
    solid = np.concatenate([k[1] for k in keep]); isrep = np.zeros(len(on), bool); isrep[reps] = True; km = solid | ((gid >= 0) & isrep[np.maximum(gid, 0)]); bm = object.__new__(Mesh); bm.__dict__.update(allm.__dict__); bm.keep(km); others = object.__new__(Mesh); others.__dict__.update(allm.__dict__); others.keep(~km & (gid >= 0)); others.lights = []; bm.off = np.array(shift)[part[km]]; bm.name = plants[0].name + '_set' if n > 1 or bare else plants[0].name
    old = K.visibility; K.visibility = lambda m, *a, **k: np.ones(len(m.tri), np.float32); rare = np.bincount(rep[rep >= 0], minlength=len(on)); wt = np.where(gid[km] >= 0, 1.0, kw.pop('wood', 0.62)) * np.array([getattr(x, 'dens', 1.0) for x in allm.mats])[allm.mat[km]]; bg = gid[km]
    if dense: wt = np.where(bg >= 0, np.array([dense.get(g, 1.0) for g in cg])[np.maximum(bg, 0)], wt)
    try: d = K.bake(bm, look, size, height, extra=[others, *ex], cull=False, weight=lambda q: wt, n_sun=n_sun, n_sky=n_sky, local=True, verbose=verbose, rounded=True, **kw)
    finally: K.visibility = old
    corner = {}                                                                # place in the picture of every corner of the baked cards
    for t in np.nonzero(bg >= 0)[0]:
        for j in range(3): u, v_ = d.uv[t, j]; corner[(bg[t], round(u % 2), round(float(v_), 3))] = d.at[t, j]

    def place(q, u, v):
        """Place of a card corner; cards of one group may be cut into different numbers of pieces."""
        k = (q, u, round(v, 3))
        if k not in corner: h = sorted(x[2] for x in corner if x[0] == q and x[1] == u); lo = max([x for x in h if x <= v] or h[:1]); hi = min([x for x in h if x >= v] or h[-1:]); t = (v - lo) / (hi - lo) if hi > lo else 0.0; corner[k] = corner[(q, u, lo)] * (1 - t) + corner[(q, u, hi)] * t
        return corner[k]
    out = []; del rare
    for i, (b, m, ci) in enumerate(zip(plants, full, info)):
        w = np.nonzero((d.part == i) & (bg < 0))[0]; c = np.nonzero((ci >= 0) & keep[i][0][np.maximum(ci, 0)])[0]; at = np.zeros((len(c), 3, 2)); flip = np.random.default_rng(i + 3).random(len(b.cards)) < 0.5
        for a, t in enumerate(c):
            g = ci[t] + base[i]; q = rep[g]
            for j in range(3): u, v_ = m.uv[t, j]; u = round(u % 2); u = 1 - u if flip[ci[t]] and q != g else u; at[a, j] = place(q, u, float(v_))
        o = object.__new__(Mesh); o.__dict__.update(d.__dict__); o.V = m.V; o.tri = np.concatenate([d.tri[w] - sum(len(x.V) for x in full[:i]), m.tri[c]]); o.at = np.concatenate([d.at[w], at]); o.uvt = o.at / np.array([d.size[0], d.size[1]]); o.anim = m.anim; o.name = m.name; o.extras = m.extras; o.box = m.V.min(0), m.V.max(0); o.atlas = d.name; o.cut = True
        for q in ('uv', 'poly', 'mat', 'rnd', 'smooth', 'area', 'fn', 'w', 'cn', 'part', 'off', 'isl'):
            if hasattr(o, q): delattr(o, q)
        out.append(o)
    if verbose: print(f'{d.name}: {len(reps)} baked cards for {int(on.sum())}', flush=True)
    return out


# ---------------------------------------------------------------------------------------------------- bark, pots
def bark_plane(name='bark_plane'):
    """Bark of the plane tree: smooth, coming off in thin plates; cream, olive and grey patches."""
    pal = np.array([C(x) for x in ('#d3caa8', '#b9b48c', '#9a9a74', '#857b66', '#6f6354')])

    def f(q):
        w = np.column_stack([q.fbm(5, 3, 0.6, 1), q.fbm(5, 3, 0.6, 2), q.fbm(5, 3, 0.6, 3)]) - .5; X = ((q.P + 0.10 * w) * (1, 1, 0.55)).astype(np.float32); f1, e, r, _ = cells(X, 0.115, 0.95, 7); _, e2, r2, _ = cells(X, 0.045, 0.95, 8); n = q.fbm(24, 4, 0.6, 4); low = step(q.z, 1.6, 0.0); k = np.clip(r * 0.85 + (r2 - .5) * 0.25 + low * 0.30, 0, 0.999); i = (k * len(pal)).astype(int); c = pal[i]; ed = step(e, 0.006, 0.0) * 0.5; c = sc(c, (1 - ed) * (0.82 + 0.36 * n)); c = sc(c, 1 - 0.10 * step(e2, 0.004, 0.0)); h = 0.006 * (4 - i) * 0 + 0.0045 * np.minimum(e / 0.01, 1) * (0.4 + r) + 0.003 * n; moss = step(q.fbm(3, 4, 0.6, 9) + 0.25 * low, 0.72, 0.92) * 0.5; c = mix(c, C('#5f6a38'), moss); return dict(c=sc(c, 1 - 0.55 * step(q.ao, 0.1, 0.9)), h=h, paint=0.0, rough=0.85)
    return Mat(name, f, avg='#9a937c', rough=0.85, spec=0.15)


def bark(name, color, dark, ridge=0.012, wide=0.03, spots=0.0, twist=0.0):
    """Bark with long ridges (olive, wisteria) or nearly smooth (fig). uv from tube(): v runs along the stem in pieces, so the ridges follow x, y."""
    A, D = C(color), C(dark)

    def f(q):
        a = np.arctan2(q.N[:, 1], q.N[:, 0]); n = q.fbm((3, 3, 1.3), 4, 0.6, 1); t = q.fbm((1 / wide, 1 / wide, 3.2), 4, 0.6, 2, ridged=True) if ridge else np.zeros(q.n); del a; fi = q.fbm(60, 3, 0.6, 3); c = mix(D, A, np.clip(t * 1.2 + (0.6 if not ridge else 0.1) + 0.3 * (n - .5), 0, 1)); c = sc(c, 0.80 + 0.25 * fi + 0.2 * n)
        if spots: _, _, r, _ = cells((q.P * (1, 1, 3.2)).astype(np.float32), 0.05, 0.9, 4); c = sc(c, 1 - 0.22 * (r > 0.75) * step(fi, 0.4, 0.6)); c = sc(c, 1 - 0.18 * step(np.abs(np.sin(q.z * 46 + 6 * n)), 0.15, 0.0))
        return dict(c=sc(c, 1 - 0.6 * step(q.ao, 0.1, 0.9)), h=ridge * t + 0.0012 * fi, paint=0.0, rough=0.88)
    del twist; return Mat(name, f, avg=(A + D) / 2, rough=0.88, spec=0.12)


def deep(name, a, b, size=0.055, soft=0.0):
    """Dark inside of a crown: leaves in the shade, seen between the outer ones."""
    A, B2 = C(a), C(b)
    def f(q): _, e, r, _ = cells(q.P, size, 0.95, 3); _, e2, r2, _ = cells(q.P, size * 0.55, 0.95, 4); k = r * 0.6 + r2 * 0.4; c = sc(mix(A, B2, k), 0.55 + 0.5 * step(e, 0, size * 0.25)); c = sc(c, 0.75 + 0.35 * step(e2, 0, size * 0.12)); c = c * 0.80; return dict(c=c, h=0.05 * k * size / 0.055 * 0.5, paint=0.0, rough=0.8, a=np.ones(q.n, np.float32), emit=scatter(c))
    return Mat(name, f, avg=(A + B2) * 0.25, rough=0.8, spec=0.1, soft=soft)


def soil(name='soil'):
    def f(q): n = q.fbm(30, 4, 0.6, 1); _, e, r, _ = cells(q.P, 0.018, 0.95, 2); c = sc(np.broadcast_to(C('#4a3626'), (q.n, 3)), 0.5 + 0.7 * n); c = mix(c, C('#8a7a66'), (r > 0.9) * 0.6); return dict(c=sc(c, 1 - 0.5 * step(q.ao, 0, 0.9)), h=0.012 * n + 0.004 * r, paint=0.0, rough=0.95)
    return Mat(name, f, avg='#3a2b1f', rough=0.95, spec=0.05)


def pot(b, x, y, z, r, h, m, sl, n=18, rim=True):
    """Turned clay pot with a thick rim, filled with soil."""
    turn_at = lambda prof, mt, k: _turn(b, x, y, z, prof, mt, k); p = [(r * 0.66, 0), (r * 0.70, 0.012), (r * 0.80, h * 0.35), (r * 0.93, h * 0.80)] + ([(r * 0.94, h * 0.82), (r * 1.04, h * 0.835), (r * 1.06, h * 0.86), (r * 1.06, h * 0.965), (r * 1.03, h)] if rim else [(r, h)]) + [(r * 0.90, h), (r * 0.86, h * 0.90)]; turn_at(p, m, n); turn_at([(r * 0.88, h * 0.90), (r * 0.5, h * 0.915), (0, h * 0.93)], sl, 9)


def _turn(b, x, y, z, prof, m, n):
    with b.at(x=x, y=y, z=z): turn(b, prof, m, n)


# ---------------------------------------------------------------------------------------------------- trees
def limb(b, pts, r0, r1, m, n=8, k=3, wob=0.0):
    """Branch: smooth path through the points that gets thinner; → path."""
    q = spline(pts, k); t = np.linspace(0, 1, len(q)); r = r0 + (r1 - r0) * t ** 0.85; b.tube(q, r * (1 + wob * np.sin(t * 17)), m, n); return q


def crown(b, lobes, count, m, group, w, h, center, wind, flat=0.55, low=-0.75, r=None, hang=0.25, bend=0.22, inner=0.0, spread=0.55):
    """Covers a crown made of round masses ((x, y, z), (rx, ry, rz)) with cards: most lie like shingles on the outside, some stand out of it.
    Only points on the outside of the whole crown get a card."""
    r = r or b.r; L = [(np.array(c, float), np.array(q, float)) for c, q in lobes]; area = np.array([q[0] * q[2] + q[1] * q[2] + q[0] * q[1] for _, q in L]); area = area / area.sum(); center = np.asarray(center, float); done = 0; ph = 0
    while done < count and ph < count * 30:
        ph += 1; j = int(r.choice(len(L), p=area)); c, q = L[j]; d = r.normal(0, 1, 3); d /= np.linalg.norm(d)
        if d[2] < low: continue
        k = r.uniform(0.80, 1.04) if r.random() > inner else r.uniform(0.45, 0.8); p = c + d * q * k
        if any(i != j and (((p - c2) / q2) ** 2).sum() < 0.72 for i, (c2, q2) in enumerate(L)): continue
        o = p - center; o /= np.linalg.norm(o) + 1e-9; nrm = d / q; nrm /= np.linalg.norm(nrm); up = np.array([0, 0, 1.0]); sc_ = r.uniform(0.82, 1.18)
        if r.random() < flat: g = up - nrm * (up @ nrm); g = g / (np.linalg.norm(g) + 1e-6) * r.choice([-1, 1], p=[0.6, 0.4]) + r.normal(0, spread, 3); face = nrm + r.normal(0, 0.28, 3) + up * 0.15; p0 = p - g / np.linalg.norm(g) * h * sc_ * 0.5
        else: g = nrm * 0.9 - up * hang + r.normal(0, 0.45, 3); face = np.cross(g, r.normal(0, 1, 3)) + nrm * 0.2 + up * 0.35; p0 = p - g / np.linalg.norm(g) * h * sc_ * 0.55
        b.card(p0, g, face, w * sc_, h * sc_, m, group, out=o * 0.8 + nrm * 0.5 + up * 0.10, bend=bend * r.uniform(0.3, 1.2), wind=wind); done += 1


def tree_plane(name='tree_plane', seed=81):
    """Oriental plane, about 7 m high, crown 5.6 m wide."""
    b = Plant(name, seed); r = b.r; bk = bark_plane(); tw = twigs('twig_plane', [twig_plane(seed * 10 + i) for i in range(6)]); dk = deep('plane_deep', '#33501c', '#6a8a38', 0.13)
    # trunk with a wide foot, the main branches leave at about 2.2 m
    k = 11; prof = ((0.0, 0.40, 0.05), (0.10, 0.325, 0.035), (0.35, 0.265, 0.015), (0.9, 0.235, 0.0), (1.5, 0.215, 0.0), (2.0, 0.225, 0.01), (2.35, 0.235, 0.03)); ax = lambda z: np.array([0.05 * math.sin(z * 1.3), 0.03 * math.sin(z * 1.7 + 1)]); rows = [[(ax(z)[0] + (R_ + fl * math.cos(5 * TAU * i / k + 1) + 0.012 * math.sin(i * 2.3 + z * 3)) * math.cos(TAU * i / k), ax(z)[1] + (R_ + fl * math.cos(5 * TAU * i / k + 1)) * math.sin(TAU * i / k), z - (0.06 if z == 0 else 0)) for i in range(k)] for z, R_, fl in prof]; skin(b, rows, bk, True); top = np.array([*ax(2.35), 2.35])
    ends = [(-1.55, -0.35, 4.35), (-0.55, 0.55, 5.55), (0.55, -0.35, 5.75), (1.60, 0.10, 4.55), (0.15, -1.15, 4.05), (0.2, 1.2, 4.5)]
    for i, e in enumerate(ends):
        e = np.array(e); mid = top + (e - top) * 0.45 + np.array([0, 0, 0.22]) + r.normal(0, 0.10, 3); q = limb(b, [top + (e - top) * np.array([0.05, 0.05, -0.05]), top + (e - top) * 0.16 + (0, 0, -0.02), mid, e], 0.145 if i < 4 else 0.11, 0.035, bk, 7 if i < 4 else 6, 3)
        for t, a in ((0.45, 1), (0.68, -1)): p = q[int(t * (len(q) - 1))]; d = (e - top); s_ = np.cross(d, (0, 0, 1.0)); s_ /= np.linalg.norm(s_); limb(b, [p, p + s_ * a * 0.35 + d * 0.10 + (0, 0, 0.15), p + s_ * a * 0.75 + d * 0.16 + (0, 0, 0.35)], 0.045, 0.015, bk, 4, 2)
    lobes = [((-1.55, -0.25, 4.15), (1.25, 1.10, 1.05)), ((1.60, 0.0, 4.30), (1.20, 1.10, 1.05)), ((0.05, -0.75, 4.35), (1.30, 1.05, 1.05)), ((-0.75, 0.15, 5.60), (1.20, 1.10, 1.10)), ((0.70, -0.05, 5.80), (1.15, 1.10, 1.05)), ((0.0, 0.10, 6.45), (0.95, 0.90, 0.80)), ((0.0, 1.0, 4.7), (1.5, 1.0, 1.2)), ((-2.15, 0.25, 3.70), (0.75, 0.75, 0.62)), ((2.20, 0.20, 3.85), (0.72, 0.75, 0.62))]
    for i, (c, q) in enumerate(lobes): b.blob(*c, q[0] * 0.70, q[1] * 0.70, q[2] * 0.68, dk, i + 3, 0.28, 7, 4) if i not in (5,) else b.blob(*c, q[0] * 0.6, q[1] * 0.6, q[2] * 0.6, dk, i, 0.28, 6, 3)
    wind = lambda p: 0.10 + 0.10 * max(0.0, p[2] - 2.5) + 0.05 * math.hypot(p[0], p[1]); crown(b, lobes, 900, tw, 'plane', 0.80, 0.80, (0, 0, 4.4), wind, flat=0.60, low=-0.72); b.extras = dict(kind='tree', trunk=0.3); return b


def tree_fig(name='tree_fig', seed=82):
    """Fig tree with several smooth grey stems, about 4 m high."""
    b = Plant(name, seed); r = b.r; bk = bark('bark_fig', '#aaa59a', '#7f7a6e', 0.0, spots=1.0); tw = twigs('twig_fig', [twig_fig(seed * 10 + i) for i in range(6)]); dk = deep('fig_deep', '#2f4d1e', '#5c7f36', 0.14); foot = np.array([0, 0, -0.05])
    b.tube([(0, 0, -0.08), (0, 0, 0.12), (0.02, 0, 0.34)], [0.30, 0.21, 0.17], bk, 9)
    for e, r0 in (((-1.05, -0.15, 2.35), 0.115), ((-0.25, 0.25, 2.85), 0.12), ((0.65, -0.20, 2.75), 0.12), ((1.25, 0.15, 2.05), 0.10), ((0.1, -0.75, 2.15), 0.085)):
        e = np.array(e); d = e - foot; q = limb(b, [foot + (0, 0, 0.12) + d * (0.04, 0.04, 0), foot + d * 0.25 + (d[0] * 0.10, d[1] * 0.1, 0.05), foot + d * 0.62 + (d[0] * 0.06, 0, 0.08) + r.normal(0, 0.06, 3), e], r0, 0.028, bk, 7, 3, 0.05)
        for t, a in ((0.5, 1), (0.72, -1)): p = q[int(t * (len(q) - 1))]; s_ = np.cross(d, (0, 0, 1.0)); s_ /= np.linalg.norm(s_) + 1e-9; limb(b, [p, p + s_ * a * 0.25 + d * 0.08, p + s_ * a * 0.45 + d * 0.16 + (0, 0, 0.18)], 0.035, 0.014, bk, 4, 2)
    lobes = [((-1.05, -0.10, 2.35), (0.85, 0.85, 0.72)), ((1.10, 0.05, 2.25), (0.85, 0.85, 0.75)), ((0.05, -0.50, 2.45), (0.95, 0.80, 0.78)), ((-0.35, 0.20, 3.05), (0.90, 0.85, 0.72)), ((0.55, 0.05, 3.15), (0.85, 0.85, 0.70)), ((0.0, 0.7, 2.5), (1.1, 0.7, 0.8))]
    for i, (c, q) in enumerate(lobes): b.blob(*c, q[0] * 0.66, q[1] * 0.66, q[2] * 0.62, dk, i + 3, 0.28, 7, 4)
    wind = lambda p: 0.06 + 0.10 * max(0.0, p[2] - 1.2) + 0.06 * math.hypot(p[0], p[1]); crown(b, lobes, 560, tw, 'fig', 0.74, 0.74, (0, 0, 2.3), wind, flat=0.55, low=-0.7); b.extras = dict(kind='tree', trunk=0.22); return b


def wisteria_wall(name='wisteria_wall', seed=83):
    """Old wisteria on a wall (plane y = 0): 4.2 m wide, 3.4 m high; the stem stands at the left, the flowers hang above a door or window."""
    b = Plant(name, seed); r = b.r; bk = bark('bark_wisteria', '#9a8a74', '#55483a', 0.014, 0.022); fo = twigs('twig_wisteria', [twig_wisteria(seed * 10 + i) for i in range(5)], soft=0.5); fl = twigs('raceme', [raceme(seed * 10 + i) for i in range(5)], soft=0.55, rough=0.7, spec=0.1); dk = deep('wisteria_deep', '#3a5426', '#7a9a44', 0.07)
    # two stems twisted around each other
    A = [(-1.55, -0.22, -0.05), (-1.50, -0.17, 0.5), (-1.62, -0.13, 1.1), (-1.48, -0.13, 1.7), (-1.30, -0.12, 2.2), (-0.75, -0.13, 2.45), (0.1, -0.12, 2.40), (1.0, -0.13, 2.55), (1.75, -0.11, 2.42)]; q = spline(A, 5); d = np.gradient(q, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); u = np.cross(d, (0, 1.0, 0)); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(d, u); t = np.linspace(0, 1, len(q)); R0 = 0.062 * (1 - 0.72 * t) + 0.008
    for ph, m_ in ((0, 1.0), (math.pi, 0.85)): a = t * 34 + ph; b.tube(q + (np.cos(a) * R0)[:, None] * u * 0.9 + (np.sin(a) * R0)[:, None] * w * 0.9, R0 * m_ * (1 + 0.1 * np.sin(t * 40)), bk, 6)
    b.tube(spline([(-1.58, -0.12, 1.25), (-1.80, -0.10, 1.75), (-1.95, -0.09, 2.3), (-1.7, -0.09, 2.8)], 4), 0.020, bk, 5); b.tube(spline([(-0.6, -0.12, 2.45), (-0.2, -0.10, 2.9), (0.6, -0.09, 3.05), (1.5, -0.09, 3.0)], 4), 0.018, bk, 5); b.tube([(-1.95, -0.055, 2.15), (2.05, -0.055, 2.18)], 0.004, P.shine('steel', '#6a6e72', 0.32, 6.0, 0.5), 3)
    lobes = [((-1.60, -0.22, 2.62), (0.62, 0.56, 0.52)), ((-0.85, -0.20, 2.78), (0.72, 0.58, 0.52)), ((-0.05, -0.18, 2.72), (0.72, 0.56, 0.50)), ((0.80, -0.20, 2.80), (0.70, 0.56, 0.50)), ((1.55, -0.16, 2.64), (0.62, 0.48, 0.44)), ((-1.92, -0.10, 2.10), (0.36, 0.36, 0.44)), ((0.35, -0.06, 3.12), (0.75, 0.26, 0.30)), ((-1.25, -0.06, 3.05), (0.5, 0.26, 0.28)), ((1.95, -0.05, 2.35), (0.26, 0.20, 0.34))]
    for i, (c, z) in enumerate(lobes[:5]): b.blob(c[0], -0.26, c[2], z[0] * 0.90, 0.24, z[2] * 0.72, dk, i, 0.22, 9, 5)
    ok = Plant('t', seed + 1); crown(ok, [((c[0], c[1], c[2]), z) for c, z in lobes], 430, fo, 'wist', 0.62, 0.62, (0, 0.8, 2.4), lambda p: 0.10 + 0.25 * min(1.0, max(0.0, -p[1])), flat=0.62, low=-0.9, hang=0.35, bend=0.25)
    b.v_keep = None
    for c in ok.cards:                                                         # only cards in front of the wall
        V = np.array([ok.v[i] for f in ok.f[c['f0']:c['f1']] for i in f])
        if V[:, 1].max() > 0.10: continue
        f0 = len(b.f); sid = b._sid()
        for f in range(c['f0'], c['f1']): b._an = (tuple(ok.anim[i][0] for i in ok.f[f])[0], 0, 0); b.face([(ok.v[i][0], min(-0.012, ok.v[i][1]), ok.v[i][2]) for i in ok.f[f]], fo, ok.uv[f], ok.rn[f], False, sid)
        b._an = (0.0, 0.0, 0.0); b.cards.append(dict(c, f0=f0, f1=len(b.f)))
    n = 0
    for i in range(1200):                                                      # flowers hang below and in front of the leaves
        c, z = lobes[int(r.integers(len(lobes)))]; x, y = c[0] + r.uniform(-1, 1) * z[0], -r.uniform(0.04, 0.72) ** 0.8; k = 1 - ((x - c[0]) / z[0]) ** 2 - max(0.0, (-y - 0.25) / 0.62) ** 2
        if k <= 0.05: continue
        zt = c[2] - z[2] * math.sqrt(k) * r.uniform(-0.45, 1.0); h = r.uniform(0.34, 0.58); a = r.uniform(-1.25, 0.5); b.card((x, y, zt), (r.normal(0, 0.05), r.normal(0, 0.05), 1.0), (math.sin(a), -math.cos(a), 0.0), h * 0.405, h, fl, 'raceme', out=(math.sin(a) * 0.5, -1.0, 0.45), bend=0.05, seg=1, wind=lambda p, zt=zt: 0.20 + 0.9 * max(0.0, zt - p[2]), hang=True, keep=3.0); n += 1
        if n >= 420: break
    b.extras = dict(kind='wall'); return b


# ---------------------------------------------------------------------------------------------------- planters
def oil_tin(name, bg, fg, title, sub):
    im = canvas(520, 600, bg); d = ImageDraw.Draw(im); d.rectangle([18, 18, 501, 581], outline=fg, width=7); d.rectangle([32, 32, 487, 567], outline=fg, width=3); write(im, title, (260, 122), 112, fg, 'BarlowCondensed-800i', max_width=430); d.ellipse([150, 196, 370, 416], fill=fg)
    for a in range(-60, 61, 20): t = math.radians(a); d.ellipse([260 + 74 * math.sin(t) - 15, 316 - 66 * math.cos(t) - 26, 260 + 74 * math.sin(t) + 15, 316 - 66 * math.cos(t) + 26], fill=bg)
    d.rectangle([252, 262, 268, 398], fill=bg); d.ellipse([226, 336, 264, 392], fill='#2f3d1c'); d.ellipse([262, 346, 298, 398], fill='#4f6428'); write(im, sub, (260, 474), 54, fg, 'BarlowCondensed-700', spacing=5, max_width=420); write(im, '18 LİTRE', (260, 532), 38, fg, 'BarlowCondensed-600', spacing=5); return P.printed(name, im, 0.75, 0.42, 0.4)


def planter_geranium(name='planter_geranium', seed=84):
    """Three old olive oil tins full of geraniums on a painted bench, 1.15 m wide. The print says what is in them, never a name: made-up names turned out to be real brands."""
    b = Plant(name, seed); r = b.r; sl = soil(); wd = P.timber('benchwood', '#5f8f8a', 0.7, 31); lf = twigs('twig_geranium', [twig_geranium(seed * 10 + i) for i in range(6)]); um = twigs('umbel', [umbel(1, '#b5121f', '#e2382c'), umbel(2, '#b5121f', '#e2382c'), umbel(3, '#c43a6a', '#ee8fae'), umbel(4, '#c43a6a', '#ee8fae'), umbel(5, '#e6e0d6', '#f7f3ea')], rough=0.7, spec=0.12)
    rbox(b, -0.60, 0.60, -0.17, 0.17, 0.235, 0.270, wd, 0.006, along='x')
    for x in (-0.48, 0.48): rbox(b, x - 0.02, x + 0.02, -0.15, 0.15, 0.0, 0.235, wd, 0.005, '', 'z')
    rbox(b, -0.46, 0.46, -0.012, 0.012, 0.11, 0.165, wd, 0.004)
    side = {}
    for i, (x, w, h, bg, fg, ti, su, cols, sd) in enumerate(((-0.385, 0.215, 0.255, '#c9a22c', '#5a1a12', 'Zeytinyağı', 'RİVİERA', (0, 1), 1), (-0.02, 0.225, 0.29, '#a3221c', '#f3e2b0', 'Zeytinyağı', 'NATÜREL SIZMA', (2, 3), 2), (0.365, 0.205, 0.235, '#2c5a44', '#f0dda2', 'Zeytinyağı', 'YEMEKLİK', (0, 1, 4), 3))):
        z = 0.270; m = oil_tin('tin%d' % i, bg, fg, ti, su); tin = side.setdefault(i, P.shine('tinside%d' % i, bg, 0.42, 1.2, 0.8, rust=0.7)); rz = P.shine('tinrim', '#8f8a7c', 0.4, 4, 0.8, rust=0.9)
        with b.at(x=x, z=z, rot=r.uniform(-7, 7)):
            d = 0.10; b.quad((-w / 2, -d, 0), (w / 2, -d, 0), (w / 2, -d, h), (-w / 2, -d, h), m); b.box(-w / 2, w / 2, -d, d, 0, h, tin, 'ftu'); b.quad((-w / 2, -d, h - .03), (w / 2, -d, h - .03), (w / 2, d, h - .03), (-w / 2, d, h - .03), sl)
            for zz in (0.004, h - 0.004): b.tube([(-w / 2 - .002, d, zz), (-w / 2 - .002, -d - .002, zz), (w / 2 + .002, -d - .002, zz), (w / 2 + .002, d, zz)], 0.0055, rz, 4)
            for k in range(54):                                                # leaves in a round mound
                a, e = r.uniform(0, TAU), r.uniform(0.05, 1.45); q = np.array([math.cos(a) * math.sin(e), math.sin(a) * math.sin(e) * 0.8, math.cos(e)]); R_ = r.uniform(0.02, 0.10); p = np.array([0, 0, h - 0.03]) + q * (R_, R_, 0.05); g = q * (1.0, 1.0, 0.75) + (0, 0, 0.35); s_ = r.uniform(0.85, 1.15); p = p + q * (0.045, 0.040, 0.05); b.card(p - g / np.linalg.norm(g) * 0.03, g + (0, 0, 0.25), q * 0.9 + (0, -0.30, 0.65) + r.normal(0, 0.18, 3), 0.150 * s_, 0.150 * s_, lf, 'ger', seg=1, out=q + (0, -0.25, 0.4), bend=0.20, wind=lambda p, h=h: 0.10 + 0.7 * max(0.0, p[2] - h))
            for k in range(17 if i != 1 else 20):
                a = r.uniform(0, TAU); e = r.uniform(0.05, 1.20); q = np.array([math.cos(a) * math.sin(e), math.sin(a) * math.sin(e) * 0.8 - 0.12, math.cos(e)]); p = np.array([0, 0, h]) + q * (0.13, 0.12, 0.125); s_ = r.uniform(0.85, 1.15); pc = int(cols[int(r.integers(len(cols)))]); b.card(p, q * (0.6, 0.6, 1) + (0, 0, 0.4), (q[0] * 0.5 - 0.35 + r.normal(0, .3), -1.0, 0.35), 0.110 * s_, 0.134 * s_, um, 'umb' + 'rrppw'[pc], out=q * 0.6 + (0, -0.6, 0.5), bend=0.12, seg=1, pic=pc, wind=lambda p: 0.22, keep=2.2)
    b.extras = dict(kind='prop'); return b


def planter_lavender(name='planter_lavender', seed=85):
    """Wooden box of lavender, 1.2 m wide."""
    b = Plant(name, seed); r = b.r; sl = soil(); wd = P.timber('planterwood', '#a57a4c', 0.55, 32); lf = twigs('twig_lavender', [twig_lavender(seed * 10 + i) for i in range(6)], rough=0.7, spec=0.12); w, d, h = 0.58, 0.17, 0.32; st = P.shine('strap', '#4b4a4a', 0.45, 4.0, 0.7, rust=0.5)
    for sy in (-1, 1):
        for i in range(3): z0 = 0.045 + i * 0.092; rbox(b, -w, w, sy * d - 0.011, sy * d + 0.011, z0, z0 + 0.087, wd, 0.004, 'b' if sy < 0 else 'f')
    for sx in (-1, 1):
        for i in range(3): z0 = 0.045 + i * 0.092; rbox(b, sx * (w - 0.012) - 0.010, sx * (w - 0.012) + 0.010, -d + 0.012, d - 0.012, z0, z0 + 0.087, wd, 0.004, '', 'y')
        for sy in (-1, 1): rbox(b, sx * (w - 0.03) - 0.03, sx * (w - 0.03) + 0.03, sy * d - 0.026, sy * d + 0.026, 0.0, h + 0.012, wd, 0.005, '', 'z')
    for x in (-0.19, 0.19): b.box(x - 0.016, x + 0.016, -d - 0.0155, -d - 0.010, 0.045, 0.32, st, 'b')
    b.quad((-w + .02, -d, h - .04), (w - .02, -d, h - .04), (w - .02, d, h - .04), (-w + .02, d, h - .04), sl)
    for i in range(85): x, y = r.uniform(-w + 0.08, w - 0.08), r.uniform(-0.11, 0.11); a = r.uniform(-0.8, 0.8); s_ = r.uniform(0.82, 1.12); b.card((x, y, h - 0.05), (x * 0.25 + r.normal(0, .10), y * 1.6 + r.normal(0, .08) - 0.03, 1.0), (math.sin(a), -math.cos(a), 0.1), 0.26 * s_, 0.46 * s_, lf, 'lav', out=(x * 0.3 + a * 0.2, -0.6, 0.8), bend=0.10 if y < 0 else 0.02, wind=lambda p: 0.8 * max(0.0, p[2] - h) ** 1.2)
    b.extras = dict(kind='prop'); return b


def planter_olive(name='planter_olive', seed=86):
    """Small olive tree in a big clay pot, 2.1 m high."""
    b = Plant(name, seed); r = b.r; sl = soil(); te = P.plain('potclay', '#b56a42', 0.85, 0.25, vary=0.25, dirt=0.7, grain=0.2); bk = bark('bark_olive', '#9c9282', '#4f473c', 0.016, 0.028); tw = twigs('twig_olive', [twig_olive(seed * 10 + i) for i in range(6)], soft=0.4, rough=0.45, spec=0.35); dk = deep('olive_deep', '#2f3a24', '#5f6d48', 0.05); pot(b, 0, 0, 0, 0.27, 0.46, te, sl, 18); top = None
    q = limb(b, [(0.02, 0, 0.38), (0.05, 0.01, 0.55), (-0.02, 0.0, 0.78), (0.03, 0, 1.02)], 0.062, 0.042, bk, 9, 3, 0.06); top = q[-1]
    for e in ((-0.30, -0.03, 1.40), (0.05, 0.10, 1.62), (0.32, -0.05, 1.45), (0.0, -0.20, 1.35)): e = np.array(e); limb(b, [top - (0, 0, 0.03), top + (e - top) * 0.45 + (0, 0, 0.04), e], 0.030, 0.008, bk, 5, 2)
    lobes = [((-0.27, -0.02, 1.45), (0.33, 0.32, 0.29)), ((0.28, -0.03, 1.48), (0.33, 0.32, 0.29)), ((0.0, -0.16, 1.42), (0.33, 0.28, 0.27)), ((0.02, 0.05, 1.76), (0.35, 0.33, 0.30)), ((0.0, 0.25, 1.5), (0.35, 0.25, 0.3))]
    for i, (c, z) in enumerate(lobes): b.blob(*c, z[0] * 0.62, z[1] * 0.62, z[2] * 0.62, dk, i, 0.3, 7, 4)
    crown(b, lobes, 330, tw, 'olive', 0.36, 0.36, (0, 0, 1.4), lambda p: 0.06 + 0.22 * max(0.0, p[2] - 1.1) + 0.15 * abs(p[0]), flat=0.45, low=-0.75, hang=0.05, bend=0.18, spread=0.7); b.extras = dict(kind='prop'); return b


def planter_cypress(name='planter_cypress', seed=87):
    """Slim cypress in a square concrete tub, 2.4 m high."""
    b = Plant(name, seed); r = b.r; sl = soil(); ct = S.concrete('tub', '#b8ae9e'); bk = bark('bark_cypress', '#8a7460', '#4a3a2c', 0.008, 0.02); tw = twigs('twig_cypress', [twig_cypress(seed * 10 + i) for i in range(6)], soft=0.25, rough=0.62, spec=0.2); dk = deep('cypress_deep', '#26401a', '#4a6b2e', 0.03); H0 = 0.40
    for z0, z1, w0, w1 in ((0.03, 0.32, 0.20, 0.245), (0.32, 0.40, 0.268, 0.268)): sh = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; [b.quad((a[0] * w0, a[1] * w0, z0), (c[0] * w0, c[1] * w0, z0), (c[0] * w1, c[1] * w1, z1), (a[0] * w1, a[1] * w1, z1), ct) for a, c in zip(sh, sh[1:] + sh[:1])]
    rbox(b, -0.268, 0.268, -0.268, 0.268, 0.30, H0, ct, 0.012, 't'); rbox(b, -0.17, 0.17, -0.17, 0.17, 0.0, 0.035, ct, 0.004, 't'); b.quad((-.268, -.268, H0), (.268, -.268, H0), (.225, -.225, H0 + .001), (-.225, -.225, H0 + .001), ct); b.quad((-.268, .268, H0), (-.268, -.268, H0), (-.225, -.225, H0 + .001), (-.225, .225, H0 + .001), ct); b.quad((-.23, -.23, H0 - .035), (.23, -.23, H0 - .035), (.23, .23, H0 - .035), (-.23, .23, H0 - .035), sl); b.tube([(0, 0, H0 - 0.04), (0.005, 0, H0 + 0.22)], [0.036, 0.030], bk, 7)
    R_ = lambda t: 0.245 * (math.sin(math.pi * min(1.0, 0.16 + 0.84 * t) ** 0.72) ** 0.75) * (1 - 0.10 * t) + 0.012; z0, z1 = H0 + 0.10, 2.38; k = 9; rows = [[(0.74 * R_(t) * math.cos(TAU * i / k) * (1 + 0.10 * math.sin(i * 2.2 + t * 9)), 0.74 * R_(t) * math.sin(TAU * i / k), z0 + (z1 - z0) * t * 0.94) for i in range(k)] for t in (0.0, 0.12, 0.35, 0.6, 0.82, 1.0)]; skin(b, rows, dk, True)
    for i in range(420):
        t = r.uniform(0, 1) ** 1.05; a = r.uniform(0, TAU); q = np.array([math.cos(a), math.sin(a), 0]); s_ = r.uniform(0.75, 1.1) * (1 - 0.32 * t); z = z0 - 0.02 + (z1 - z0 - 0.25) * t; p = q * R_(t) * r.uniform(0.62, 0.92) + (0, 0, z); tw_ = r.normal(0, 0.5); face = q * math.cos(tw_) + np.cross(q, (0, 0, 1)) * math.sin(tw_); b.card(p, q * r.uniform(0.10, 0.34) + (0, 0, 1) + r.normal(0, 0.10, 3), face, 0.24 * s_, 0.42 * s_, tw, 'cyp', out=q + (0, 0, 0.35), bend=-0.10, seg=1 if i % 2 else 2, wind=lambda p: 0.10 * max(0.0, p[2] - 0.6))
    b.extras = dict(kind='prop'); return b


GROUPS = dict(plane=44, fig=34, wist=26, raceme=22, ger=26, umbr=8, umbp=7, umbw=4, lav=18, olive=26, cyp=26)
