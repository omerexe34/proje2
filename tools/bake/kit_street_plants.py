"""Trees and planters of the street, second generation (kit_street.py uses these; the drawing of twigs, the cards and the baker of leaves come from kit_street_green.py).

A tree grows from the inside: trunk → limbs → a branch into every clump of leaves. A clump is a flattened cushion of twig pictures: they lie over its top like shingles, hang over its edge and
leave gaps to the next clump, so that one sees sky, shade and branches between them from every side, also from below and from behind."""
import math

import numpy as np
from PIL import ImageDraw

import kit_street_parts as P
import surf as S
from kit_street_green import SHAPES, Plant, Spray, bark, bark_plane, deep, limb, scatter, twigs
from kit_street_parts import C, Mat, canvas, mix, rbox, sc, spline, step, turn, write
from noise import cells

TAU = 2 * math.pi
UP = np.array([0, 0, 1.0])


def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-9)


def frame(a):
    """Two directions square to a."""
    a = unit(a); u = np.cross(a, (0, 1.0, 0) if abs(a[1]) < 0.9 else (1.0, 0, 0)); u = unit(u); return u, np.cross(a, u)


# ---------------------------------------------------------------------------------------------------- pictures of twigs
class Twig(Spray):
    """Spray with livelier leaves: a crease with a lit and a shaded half, fine side veins, a pale midrib, some leaves shine, some show their light underside, the rim is a little darker."""

    def leaf(s, x, y, ang, L, shape, a, b, bright=1.0, squash=1.0, fold=0.22, dead=0.008, force=False, vein=0.45, ring=None, shine=0.35, under=0.0, rim=0.16):
        O, V, mid = SHAPES[shape]; t = math.radians(ang); u, v = np.array([math.cos(t), -math.sin(t)]), np.array([math.sin(t), math.cos(t)]); Q = np.array([x, y]) + L * (O[:, :1] * squash * u + O[:, 1:] * v)
        if not s.fits(Q) and not force: return False
        r = s.r; k = r.random(); base = mix(C(a)[None], C(b)[None], np.array([k]))[0] * bright * r.uniform(0.84, 1.16); base = base * np.array([1 + 0.10 * (k - .5), 1.0, 1 - 0.14 * (k - .5)])
        if r.random() < dead: base = C(['#9aa03c', '#a8a24a', '#8a8f34'][r.integers(3)]) * bright * 0.9
        if r.random() < under: base = base * 0.72 + np.array([0.16, 0.19, 0.14]) * bright
        side = r.choice([-1, 1]); lit = r.uniform(0.10, 0.24); gl = r.random() < shine; gx, gy = side * r.uniform(0.10, 0.20), r.uniform(0.42, 0.66); tl = r.normal(0, 0.20, 2); vs = [(math.sin(math.radians(q)) * l * sg, 0.06 + math.cos(math.radians(q)) * l * 0.94) for q, l in V for sg in ((1, -1) if q else (1,))]; R_ = np.hypot(O[:, 0], O[:, 1] - 0.4).max()

        def loc(p): d = (p - (x, y)) / L; return (d @ u) / squash, d @ v

        def col(p):
            a_, b_ = loc(p); c = np.broadcast_to(base, (len(p), 3)).copy(); f = 1 + lit * side * np.tanh(a_ / 0.035) + 0.22 * (b_ - 0.55); d = np.full(len(p), 9.0)
            for vx, vy in vs: q = np.clip((a_ * vx + (b_ - 0.06) * (vy - 0.06)) / (vx * vx + (vy - 0.06) ** 2 + 1e-9), 0, 1); d = np.minimum(d, np.hypot(a_ - q * vx, b_ - 0.06 - q * (vy - 0.06)) + 0.014 * q)
            if vs: g = step(d, 0.030, 0.010) * vein; c = c * (1 - g)[:, None] + np.minimum(c * 2.0 + 0.03, 0.62) * g[:, None]; f = f * (1 - 0.10 * step(d, 0.075, 0.035) * (d > 0.028)); f = f * (0.95 + 0.09 * np.sin(b_ * 40 - np.abs(a_) * 34))
            if ring: e = np.hypot(a_, b_ - 0.45); f = f * (1 - 0.45 * step(np.abs(e - 0.24), 0.10, 0.03))
            f = f * (1 - rim * step(np.hypot(a_, b_ - 0.4) / R_, 0.72, 1.0)); c = c * f[:, None]
            if gl: g = np.exp(-((a_ - gx) / 0.10) ** 2 - ((b_ - gy) / 0.20) ** 2) * 0.55 * bright; c = c + (np.array([0.17, 0.21, 0.15]) * g[:, None])
            return c.astype(np.float32)

        def rel(p): a_, b_ = loc(p); return ((tl[0] * a_ + tl[1] * (b_ - 0.5) - fold * np.abs(a_)) * L * 0.55).astype(np.float32)
        s._stamp(Q, col, rel, 0.50, 0.012); return True


def _shoot(s, pts, r0, r1, color, shape, G, size, gap, bright, stalk, layer, squash=(0.70, 1.0), n0=0, every=1.0, droop=0.10, vein=0.45, stem='#8f9a55', **kw):
    """One shoot with leaves on both sides in turn, the largest in the middle, the youngest (light green) at the tip."""
    r = s.r; q = s.twig(pts, r0, r1, color); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); n = max(2, int(L[-1] / gap)); jobs = []
    for i in range(n0, n + 1):
        if r.random() > every: continue
        t = i / n; k = min(len(q) - 2, int(np.searchsorted(L, t * L[-1], 'right')) - 1); d = unit(q[k + 1] - q[k]); g = math.degrees(math.atan2(d[0], d[1])); sg = 1 if (i + layer) % 2 else -1; a = g + (sg * r.uniform(38, 82) * (1.05 - 0.45 * t) if i < n else r.normal(0, 10)); e = q[k] + np.array([math.sin(math.radians(a)), math.cos(math.radians(a)) - droop]) * stalk * r.uniform(0.6, 1.25) * (1 - 0.4 * t); jobs.append((q[k].copy(), e, a + r.normal(0, 13), size * r.uniform(0.82, 1.12) * (1 - 0.34 * t ** 3) * (0.86 if i == 0 else 1), t))
    order = sorted(range(len(jobs)), key=lambda j: r.random()); ok = 0
    for j in order:
        p, e, a, l, t = jobs[j]
        if s.leaf(e[0], e[1], a, l, shape, *G, bright * (0.92 + 0.22 * t) * r.uniform(0.90, 1.10), r.uniform(*squash), vein=vein, **kw):
            ok += 1
            if layer and stalk > 0.03: s.twig([p, (p + e) / 2 + (0, 0.006), e], 0.0021, 0.0015, stem)
    return ok


def twig_plane(seed):
    """End of a branch of the oriental plane: three or four shoots with large lobed leaves on long stalks, ragged outline. Card 0.84 × 0.84 m."""
    s = Twig(0.84, 0.84, 420, seed); r = s.r; G0, G1 = ('#385b20', '#5f8a30'), ('#5a842a', '#a9c552')
    for ly, br, G in ((0, 0.50, G0), (1, 0.78, G0), (2, 1.0, G1)):
        for a0 in ((-46, -8, 34) if ly == 0 else (-30, 22) if ly == 1 else (-40, 3, 44)):
            a = a0 + r.normal(0, 7); L = r.uniform(0.44, 0.56) if abs(a) < 20 else r.uniform(0.32, 0.46); t = math.radians(a); p = np.array([r.uniform(-.02, .02), 0.0 if abs(a) < 20 else r.uniform(0.02, 0.14)]); d = np.array([math.sin(t), math.cos(t)]); e = p + d * L; _shoot(s, [p, p + d * L * 0.5 + (r.normal(0, .02), 0.02), e], 0.0065, 0.0018, '#74644a', 'plane', G, 0.172 if ly else 0.185, 0.072, br, 0.075, ly, droop=0.12, shine=0.4, under=0.05)
    return s.done()


def twig_fig(seed):
    """Fig: thick grey shoot, big rough leaves with round lobes in a rosette at its end. Card 0.80 × 0.80 m."""
    s = Twig(0.80, 0.80, 420, seed); r = s.r; G0, G1 = ('#2f5421', '#548030'), ('#4c7a2e', '#97bb54')
    for ly, br, G in ((0, 0.50, G0), (1, 0.80, G0), (2, 1.0, G1)):
        for a0 in ((-48, 0, 42) if ly == 0 else (-24, 28) if ly == 1 else (-36, 8, 46)):
            a = a0 + r.normal(0, 8); L = r.uniform(0.34, 0.48); t = math.radians(a); p = np.array([r.uniform(-.02, .02), r.uniform(0.0, 0.10)]); d = np.array([math.sin(t), math.cos(t)]); e = p + d * L; _shoot(s, [p, p + d * L * 0.5 + (r.normal(0, .02), 0.03), e], 0.012, 0.006, '#8d8775', 'fig', G, 0.185, 0.085, br, 0.070, ly, (0.66, 1.0), droop=0.10, vein=0.5, stem='#9aa468', shine=0.25)
            if ly == 2 and r.random() < 0.6: q = p + d * L * r.uniform(0.5, 0.85); s.dot(q[0] + r.choice([-1, 1]) * 0.028, q[1], 0.021, '#6f8f3a', '#5a4a44')
    return s.done()


def twig_olive(seed):
    """Olive: thin arching shoots with narrow leaves in pairs, dark above, silver below. Card 0.40 × 0.40 m."""
    s = Twig(0.40, 0.40, 420, seed); r = s.r; G_ = ('#566b38', '#a3b07c')
    for ly, br in ((0, 0.52), (1, 0.8), (2, 1.05)):
        for a0 in ((-55, -12, 30) if ly == 0 else (-35, 14, 58) if ly == 1 else (-48, -6, 36)):
            a0 = a0 + r.normal(0, 8); L = r.uniform(0.24, 0.34); t = math.radians(a0); p = np.array([r.uniform(-.02, .02), r.uniform(0.0, 0.05)]); pts = [p]; n = 11
            for i in range(n): t += math.radians(r.normal(0, 4) + 2.0 * np.sign(a0)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, 0.0021, 0.0008, '#8a8468')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1]))
                for sg in ((-1, 1) if i < n else (0,)): s.leaf(*pts[i], g + sg * r.uniform(28, 60), r.uniform(0.044, 0.064) * (1.1 - 0.35 * i / n), 'olive', *(('#b4bfa6', '#d8dfca') if r.random() < 0.26 else G_), br * r.uniform(0.85, 1.15), 1.15, 0.12, 0.004, vein=0.3, shine=0.5, rim=0.05)
            if ly == 2: i = r.integers(3, 8); s.dot(pts[i][0] + 0.010, pts[i][1] - 0.013, 0.0090, '#5b6b2a', '#33253a', 1, 0.78)
    return s.done()


def twig_geranium(seed):
    """Round scalloped leaves with a dark ring, on long stalks from one foot. Card 0.27 × 0.27 m."""
    s = Twig(0.27, 0.27, 400, seed); r = s.r
    for ly, br, m, G in ((0, 0.48, 7, ('#274d1c', '#47732a')), (1, 0.76, 6, ('#33601f', '#5f8c33')), (2, 1.0, 6, ('#4a7c2a', '#92b84e'))):
        n = 0
        for i in range(260):
            x, y = r.uniform(-0.10, 0.10), r.uniform(0.02, 0.20); a = math.degrees(math.atan2(x, y + .03)) * 0.8 + r.normal(0, 22); L = r.uniform(0.062, 0.092); c = np.array([x, y + 0.03])
            if ly: s.twig([(x * 0.12, 0.0), (x * 0.55, y * 0.6), (x, y + 0.005)], 0.0016, 0.0012, '#86a052')
            ok = s.leaf(x, y, a, L, 'geranium', *G, br * r.uniform(0.88, 1.1), r.uniform(0.62, 1.0), 0.10, 0.01, ring=True, vein=0.32, shine=0.2); n += ok; del c
            if n >= m: break
    return s.done()


def umbel(seed, a, b):
    """Flower head of a geranium: some twenty open flowers with five petals, buds hanging at its rim, on a stalk. Card 0.15 × 0.19 m."""
    s = Twig(0.15, 0.19, 400, seed); r = s.r; s.twig([(0, 0), (0.003, 0.05), (0, 0.105)], 0.0019, 0.0016, '#86a052')
    for i in range(9): t = r.uniform(-150, 150); q = 0.052 * r.uniform(0.85, 1.1); e = np.array([q * math.sin(math.radians(t)), 0.108 + q * math.cos(math.radians(t))]); s.twig([(0, 0.105), e], 0.0009, 0.0007, '#86a052'); s.dot(e[0], e[1], 0.0052, '#86a052', a, 0.95, 0.7)
    for ly, br, m, R_ in ((0, 0.52, 13, 0.056), (1, 0.80, 11, 0.050), (2, 1.05, 10, 0.038)):
        for i in range(m):
            t = i * 2.39996 + seed + ly; q = R_ * math.sqrt((i + .5) / m); x, y = q * math.sin(t), 0.110 + q * math.cos(t) * 0.94; g = r.uniform(0, 72); z = r.uniform(0.0170, 0.0205); w = br * r.uniform(0.86, 1.10) * (1 + 0.10 * (y - 0.110) / R_); sq = r.uniform(0.78, 1.0)
            for k in range(5): s.leaf(x, y, g + 72 * k, z, 'petal', a, b, w, sq, 0.15, 0.0, vein=0, shine=0, rim=0.22)
            s.dot(x, y, 0.0026, '#f3e6c0', '#8a1420', w)
    return s.done()


def twig_lavender(seed):
    """Lavender: a fan of thin stalks; every spike is built of whorls of small florets with a gap below the topmost ones; narrow grey-green leaves at the foot. Card 0.30 × 0.50 m."""
    s = Twig(0.30, 0.50, 560, seed); r = s.r
    for ly, br, m in ((0, 0.52, 11), (1, 0.82, 9), (2, 1.05, 9)):
        for i in range(m * 4): s.leaf(r.uniform(-.10, .10), r.uniform(0, 0.05), r.normal(0, 24), r.uniform(0.09, 0.19), 'needle', '#5b6f4c', '#a3b088', br * r.uniform(0.80, 1.15), 0.85, 0.05, 0.01, vein=0, shine=0)
        for i in range(m):
            x = r.uniform(-.080, .080); a = x * 330 + r.normal(0, 5); L = r.uniform(0.27, 0.43); t = math.radians(a); e = np.array([x + math.sin(t) * L, L * math.cos(t)])
            if abs(e[0]) > 0.135: continue
            s.twig([(x, 0), (x + math.sin(t) * L * 0.42, L * 0.5 * math.cos(t)), e], 0.0015, 0.0010, '#93a66e'); d = np.array([math.sin(t), math.cos(t)]); nrm = np.array([d[1], -d[0]]); h = r.uniform(0.060, 0.090); rows = int(h / 0.0105); hue = r.random()
            for j in range(rows):
                q = j / max(1, rows - 1); c = e - d * h * (1 - q); w = 0.0088 * (0.75 + 0.35 * math.sin(math.pi * min(1, q * 1.1 + 0.1))) * (1 - 0.45 * q ** 3)
                if j == 0: c = c - d * 0.012
                for sg in (-1, 1, 0): p = c + nrm * w * sg * 0.75 + d * (0.002 if sg == 0 else 0); s.leaf(p[0], p[1] - 0.004, a + sg * r.uniform(34, 62), 0.0135 * (1.08 - 0.35 * q), 'petal', '#5d449a' if hue < .5 else '#6b4fae', '#a58ad8' if hue < .5 else '#b9a1e4', br * r.uniform(0.78, 1.15), 0.85, 0.1, 0.0, vein=0, shine=0, rim=0.3)
    return s.done()


# ---------------------------------------------------------------------------------------------------- crowns
def spots(r, lobes, count, gap, low=-0.35, thick=(0.86, 1.02), tries=6000):
    """Places of the clumps on a crown made of round masses ((x, y, z), (rx, ry, rz)): all over its outside, never in a pattern, with a distance of about `gap` to the next ones. → [(place, direction outwards)]"""
    L = [(np.array(c, float), np.array(q, float)) for c, q in lobes]; area = np.array([q[0] * q[2] + q[1] * q[2] + q[0] * q[1] for _, q in L]); area /= area.sum(); mid = sum(c * a for (c, _), a in zip(L, area)); out = []
    for _ in range(tries):
        c, q = L[int(r.choice(len(L), p=area))]; d = unit(r.normal(0, 1, 3))
        if d[2] < low: continue
        p = c + d * q * r.uniform(*thick)
        if any((((p - c2) / q2) ** 2).sum() < 0.74 for c2, q2 in L if c2 is not c): continue
        g = gap * r.uniform(0.86, 1.22)
        if any(np.linalg.norm((p - x) * (1, 1, 1.35)) < g for x, _ in out): continue
        out.append((p, unit(unit(d / q) * 0.6 + unit(p - mid) * 0.6)))
        if len(out) >= count: break
    return out


def tuft(b, c, out, size, n, w, h, m, group, wind, core=None, flat=0.56, hang=0.40, spread=0.24, lift=0.9, side=0.0, keep=1.0, cut=3):
    """One clump of leaves at the end of a branch: a cushion with its flat side up and a little outwards. Leaves lie over its top, stand out of its rim and hang over it."""
    r = b.r; ax = unit(unit(out) * 0.62 + UP * lift + r.normal(0, 0.12, 3)); u, v = frame(ax); ph = r.uniform(0, TAU)
    if core is not None: q = size * 0.52; b.blob(*(c - ax * size * 0.10), q, q, q * 0.50, core, int(r.integers(999)), 0.30, 6, 2)
    for i in range(n):
        t = (i + r.uniform(0.2, 0.8)) / n; th = math.acos(1 - 1.42 * t); a = ph + i * 2.39996 + r.normal(0, 0.30); rad = u * math.cos(a) + v * math.sin(a); d = ax * math.cos(th) * flat + rad * math.sin(th); p = c + d * size * r.uniform(0.50, 0.80); s = r.uniform(0.84, 1.16)
        g = rad * (0.45 + 0.6 * math.sin(th)) + ax * 0.55 * math.cos(th) - UP * hang * math.sin(th) + r.normal(0, spread, 3); f = unit(ax * math.cos(th) + rad * math.sin(th) * 0.8) + UP * 0.30 + r.normal(0, 0.24, 3); g = unit(g)
        if side and r.random() < side: f = np.cross(g, ax) * r.choice([-1, 1]) + unit(d) * 0.35                           # some twigs stand on edge: seen from the side they give the clump its depth
        b.card(p - g * h * s * 0.46, g, f, w * s, h * s, m, group, out=unit(d) * 0.62 + unit(out) * 0.42 + UP * 0.12, bend=r.uniform(0.10, 0.34), seg=1 if i % cut == 0 else 2, wind=wind, keep=keep)


def branches(b, paths, places, m, thick=0.6, tip=0.010, n=3, low=0.10, k=1):
    """A branch from the nearest fitting point of a limb into every clump. paths: [(points, radii)] of the limbs."""
    r = b.r; Q = np.concatenate([q for q, _ in paths]); R_ = np.concatenate([a for _, a in paths]); D = np.concatenate([np.gradient(q, axis=0) for q, _ in paths])
    for c, _ in places:
        d = c - Q; L = np.linalg.norm(d, axis=1); up = d[:, 2] / np.maximum(L, 1e-6); i = int((L * (1 + 1.2 * np.maximum(0, low - up)) + 0.25 * (R_ < 0.02)).argmin()); p, dr = Q[i], unit(D[i]); l = L[i]
        if l < 0.18: continue
        mid = p + dr * l * 0.26 + (c - p) * 0.38 + UP * l * 0.05 + r.normal(0, 0.05 * l, 3); e = c - UP * 0.10 - (c - p) * 0.06; limb(b, [p, mid, e], max(tip * 1.7, min(R_[i] * thick, 0.012 + 0.020 * l)), tip, m, n, k)


def tapered(b, pts, r0, r1, m, n=7, k=4, wob=0.0):
    """Limb that also gives back its radii, for branches()."""
    q = limb(b, pts, r0, r1, m, n, k, wob); return q, r0 + (r1 - r0) * np.linspace(0, 1, len(q)) ** 0.85


def tree_plane(name='tree_plane', seed=181):
    """Oriental plane, 7 m high, crown 5.6 m wide: flaking trunk, six limbs, some forty clumps with sky between them."""
    b = Plant(name, seed); r = b.r; bk = bark_plane(); tw = twigs('twig_plane', [twig_plane(seed * 10 + i) for i in range(7)], soft=0.50); dk = deep('plane_deep', '#2d4a14', '#587a2c', 0.12)
    k = 12; ax = lambda z: np.array([0.06 * math.sin(z * 1.25), 0.04 * math.sin(z * 1.6 + 1)]); prof = ((-0.06, 0.41, 0.055), (0.05, 0.345, 0.045), (0.22, 0.285, 0.025), (0.55, 0.250, 0.010), (1.1, 0.228, 0.0), (1.7, 0.214, 0.006), (2.12, 0.226, 0.016), (2.42, 0.215, 0.040)); rows = []
    for z, R_, fl in prof: rows.append([(ax(z)[0] + (R_ + fl * math.cos(5 * TAU * i / k + 1) + 0.010 * math.sin(i * 2.3 + z * 3)) * math.cos(TAU * i / k), ax(z)[1] + (R_ + fl * math.cos(5 * TAU * i / k + 1)) * math.sin(TAU * i / k), z) for i in range(k)])
    P.skin(b, rows, bk, True); top = np.array([*ax(2.3), 2.30]); paths = []
    ends = [((-1.70, -0.30, 4.10), 0.128), ((-0.72, 0.62, 5.55), 0.135), ((0.62, -0.42, 5.95), 0.142), ((1.78, 0.18, 4.35), 0.128), ((0.10, -1.45, 4.00), 0.110), ((0.45, 1.42, 4.35), 0.112)]
    for e, R_ in ends: e = np.array(e); d = e - top; f = unit((d[0], d[1], 0)); paths.append(tapered(b, [top + f * 0.03 - UP * 0.10, top + f * 0.17 + UP * 0.16, top + d * 0.42 + UP * 0.10 * np.linalg.norm(d) + r.normal(0, 0.07, 3), top + d * 0.74 + UP * 0.10 + r.normal(0, 0.09, 3), e], R_, 0.030, bk, 6, 2))
    lobes = [((-1.50, -0.25, 4.25), (1.15, 1.10, 0.95)), ((1.58, 0.05, 4.42), (1.12, 1.10, 0.95)), ((0.05, -1.05, 4.35), (1.25, 1.00, 0.95)), ((0.10, 1.10, 4.60), (1.35, 1.00, 1.00)), ((-0.70, 0.20, 5.55), (1.15, 1.10, 0.92)), ((0.72, -0.15, 5.85), (1.10, 1.05, 0.88))]
    c = spots(r, lobes, 40, 0.80, low=-0.42); extra = [((0.0, 0.0, 4.75), (0, 0, 1)), ((0.1, 0.1, 5.5), (0, 0, 1)), ((-2.02, 0.36, 3.72), (-1, 0.2, 0.1)), ((2.05, -0.26, 3.86), (1, -0.1, 0.1)), ((0.48, -1.62, 3.74), (0.2, -1, 0.1))]; c += [(np.array(p, float), unit(o)) for p, o in extra]
    branches(b, paths, c, bk); wind = lambda p: 0.10 + 0.10 * max(0.0, p[2] - 2.5) + 0.05 * math.hypot(p[0], p[1])
    for p, o in c: tuft(b, p, o, r.uniform(0.52, 0.76), int(r.integers(26, 32)), 0.80, 0.80, tw, 'plane', wind, dk, side=0.22)
    b.extras = dict(kind='tree', trunk=0.3); return b


def tree_fig(name='tree_fig', seed=182):
    """Fig tree, 4 m high: several smooth grey stems from one foot, broad low crown of big leaves."""
    b = Plant(name, seed); r = b.r; bk = bark('bark_fig', '#aaa59a', '#7f7a6e', 0.0, spots=1.0); tw = twigs('twig_fig', [twig_fig(seed * 10 + i) for i in range(6)], soft=0.48); dk = deep('fig_deep', '#294614', '#4b6d28', 0.13); foot = np.array([0, 0, 0.0]); paths = []
    b.tube([(0, 0, -0.08), (0, 0, 0.10), (0.02, 0, 0.30)], [0.29, 0.20, 0.15], bk, 10)
    for e, r0 in (((-1.25, -0.20, 2.30), 0.105), ((-0.35, 0.35, 3.00), 0.112), ((0.62, -0.30, 2.95), 0.115), ((1.35, 0.25, 2.15), 0.100), ((0.05, -1.00, 2.20), 0.085), ((0.20, 1.05, 2.35), 0.085)):
        e = np.array(e); d = e - foot; f = unit((d[0], d[1], 0)); paths.append(tapered(b, [foot + f * 0.05 + UP * 0.08, foot + d * 0.20 + f * 0.10 + UP * 0.05, foot + d * 0.55 + f * 0.12 + r.normal(0, 0.05, 3), foot + d * 0.80 + r.normal(0, 0.06, 3), e], r0, 0.026, bk, 7, 2, 0.05))
    lobes = [((-1.05, -0.12, 2.40), (0.85, 0.85, 0.66)), ((1.12, 0.10, 2.35), (0.85, 0.85, 0.68)), ((0.05, -0.72, 2.45), (0.95, 0.80, 0.70)), ((0.05, 0.80, 2.55), (1.00, 0.75, 0.72)), ((-0.35, 0.15, 3.08), (0.88, 0.85, 0.66)), ((0.55, -0.05, 3.15), (0.85, 0.85, 0.64))]
    c = spots(r, lobes, 25, 0.72, low=-0.45); c += [(np.array(p, float), unit(o)) for p, o in (((0.05, 0.05, 2.75), (0, 0, 1)), ((-1.62, 0.35, 1.95), (-1, 0.2, 0)), ((1.70, -0.30, 1.92), (1, -0.1, 0)), ((0.40, -1.38, 1.85), (0.2, -1, 0)))]
    branches(b, paths, c, bk, 0.55, 0.011); wind = lambda p: 0.06 + 0.10 * max(0.0, p[2] - 1.2) + 0.06 * math.hypot(p[0], p[1])
    for p, o in c: tuft(b, p, o, r.uniform(0.44, 0.62), int(r.integers(25, 31)), 0.74, 0.74, tw, 'fig', wind, dk, side=0.22, hang=0.45)
    b.extras = dict(kind='tree', trunk=0.22); return b


# ---------------------------------------------------------------------------------------------------- earth, clay, tins
def soil(name='soil'):
    """Potting earth: crumbs, bits of bark, a few light grains and fallen leaves, moist in the hollows."""
    def f(q):
        n = q.fbm(26, 4, 0.6, 1); _, e, r, _ = cells(q.P, 0.021, 0.95, 2); _, e2, r2, _ = cells((q.P * (1, 2.2, 1)).astype(np.float32), 0.013, 0.95, 5); c = sc(np.broadcast_to(C('#4b3828'), (q.n, 3)), 0.45 + 0.8 * n + 0.25 * (r - .5)); c = mix(c, C('#8a6a48'), (r2 > 0.86) * 0.65); c = mix(c, C('#cbbfa6'), ((r2 < 0.035) & (e2 > 0.001)) * 0.8); c = mix(c, C('#7f8a3a'), (r > 0.955) * 0.6)
        return dict(c=sc(c, (1 - 0.5 * step(q.ao, 0, 0.9)) * (0.55 + 0.45 * step(e, 0, 0.005))), h=0.012 * n + 0.007 * r * step(e, 0, 0.006), paint=0.0, rough=0.95)
    return Mat(name, f, avg='#3a2b1f', rough=0.95, spec=0.05)


def clay(name='potclay', color='#b8693f', deep_='#8f4a2c', chips=1.0):
    """Turned terracotta: rings of the potter's hand, white lime where water dries, moss at the foot, chipped edges that show fresh clay."""
    A, D = C(color), C(deep_)

    def f(q):
        n = q.fbm(7, 4, 0.6, 1); g = q.fbm(90, 3, 0.6, 2); ring_ = q.fbm((2.0, 2.0, 95.0), 3, 0.55, 3); c = mix(A, D, np.clip(0.42 * n + 0.45 * ring_ - 0.10, 0, 1)); c = sc(c, 0.86 + 0.22 * g); lime = step(q.fbm((9, 9, 3.4), 4, 0.62, 5) + 0.16 * step(q.z, 0.22, 0.02) + 0.10 * step(q.z, 0.34, 0.42), 0.66, 0.84) * 0.62; c = mix(c, C('#dcc9b2'), lime); moss = step(q.fbm(16, 4, 0.6, 6) + 0.35 * step(q.z, 0.12, 0.0), 0.74, 0.90) * 0.55; c = mix(c, C('#66703c'), moss)
        chip = step(q.edge, 0.42, 0.72) * step(q.fbm(24, 3, 0.6, 7), 0.52, 0.60) * chips; c = mix(c, C('#d98f62'), chip); c = sc(c, 1 - 0.62 * step(q.ao, 0.08, 0.85)); return dict(c=c, h=0.0014 * ring_ + 0.0007 * g - 0.004 * chip, paint=0.0, rough=0.86)
    return Mat(name, f, avg=mix(A[None], D[None], np.array([0.35]))[0], rough=0.86, spec=0.2)


def pot(b, x, y, z, r, h, m, sl, n=20):
    """Turned clay pot: foot, belly, two grooves, thick rolled rim; heaped earth inside."""
    with b.at(x=x, y=y, z=z):
        turn(b, [(r * 0.62, 0.0), (r * 0.69, 0.018), (r * 0.665, 0.040), (r * 0.80, h * 0.42), (r * 0.920, h * 0.785), (r * 1.040, h * 0.820), (r * 1.070, h * 0.875), (r * 1.050, h * 0.985), (r * 0.985, h), (r * 0.915, h * 0.975), (r * 0.890, h * 0.88)], m, n)
        turn(b, [(r * 0.895, h * 0.895), (r * 0.60, h * 0.940), (0, h * 0.972)], sl, 10)


def stud(b, x, y, z, r, m, rx=0.0, n=7):
    """Head of a screw or nail; rx: 90 = on a face that looks to the street, -90 = on the far side."""
    with b.at(x=x, y=y, z=z, rx=rx): turn(b, [(r, 0.0), (r * 0.86, r * 0.32), (0, r * 0.46)], m, n)


def oil_tin(name, bg, fg, title, sub, wear=0.8):
    """Printed side of an old olive oil tin: frame, name, a medal with an olive branch, litres; sharp print, scratches, rust in the corners."""
    im = canvas(760, 880, bg); d = ImageDraw.Draw(im); d.rectangle([22, 22, 737, 857], outline=fg, width=11); d.rectangle([44, 44, 715, 835], outline=fg, width=4); d.rectangle([44, 660, 715, 835], fill=fg)
    for x, y in ((60, 60), (700, 60), (60, 644), (700, 644)): d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=fg)
    write(im, title, (380, 146), 168, fg, 'BarlowCondensed-800i', max_width=620); d.ellipse([222, 252, 538, 568], fill=fg); d.ellipse([238, 268, 522, 552], outline=bg, width=5)
    d.line([(296, 508), (346, 432), (396, 366), (446, 316)], fill='#4a5a24', width=9)
    for i, (x, y, a) in enumerate(((330, 458, -70), (352, 424, 28), (372, 398, -74), (398, 366, 24), (416, 344, -78), (442, 318, 10), (318, 478, 40))):
        t = math.radians(a); l, w = 74, 15; q = [(x + math.sin(t) * l * k + math.cos(t) * w * math.sin(math.pi * k) * sg, y - math.cos(t) * l * k + math.sin(t) * w * math.sin(math.pi * k) * sg) for sg, ks in ((1, np.linspace(0, 1, 9)), (-1, np.linspace(1, 0, 9))) for k in ks]; d.polygon(q, fill='#5f7a2c' if i % 2 else '#4a6424')
    for x, y in ((408, 442), (450, 398), (372, 486)): d.ellipse([x - 21, y - 27, x + 21, y + 27], fill='#3a4a1c'); d.ellipse([x - 12, y - 19, x - 3, y - 6], fill='#93a860')
    write(im, sub, (380, 714), 82, bg, 'BarlowCondensed-700', spacing=6, max_width=600); write(im, '18 LİTRE', (380, 792), 58, bg, 'BarlowCondensed-600', spacing=8); return P.printed(name, im, wear, 0.40, 0.45)


# ---------------------------------------------------------------------------------------------------- planters
def planter_geranium(name='planter_geranium', seed=184):
    """Three old olive oil tins full of geraniums on a painted bench, 1.15 m wide."""
    b = Plant(name, seed); r = b.r; sl = soil(); wd = P.timber('benchwood', '#5f8f8a', 0.7, 31); lf = twigs('twig_geranium', [twig_geranium(seed * 10 + i) for i in range(6)], soft=0.44); red, pink, white = ('#a80f1c', '#ee3a2c'), ('#bb3266', '#f29ab8'), ('#ddd6cc', '#fbf8f0'); um = twigs('umbel', [umbel(1, *red), umbel(2, *red), umbel(3, *pink), umbel(4, *pink), umbel(5, *white)], rough=0.7, spec=0.12, soft=0.5)
    for y0, y1 in ((-0.172, -0.060), (-0.054, 0.054), (0.060, 0.172)): rbox(b, -0.60 + 0.004 * r.normal(), 0.60 + 0.004 * r.normal(), y0, y1, 0.238, 0.270, wd, 0.006, along='x')          # seat of three boards
    for x in (-0.48, 0.48):
        for y in (-0.125, 0.125): rbox(b, x - 0.024, x + 0.024, y - 0.022, y + 0.022, 0.0, 0.240, wd, 0.006, '', 'z')
        rbox(b, x - 0.018, x + 0.018, -0.165, 0.165, 0.196, 0.238, wd, 0.005, 't', 'y'); rbox(b, x - 0.013, x + 0.013, -0.110, 0.110, 0.070, 0.105, wd, 0.004, 'fb', 'y')
    rbox(b, -0.47, 0.47, -0.012, 0.012, 0.072, 0.103, wd, 0.004, 'lr'); st = P.shine('benchscrew', '#7d7a72', 0.42, 0, 0.5, rust=0.8)
    for x in (-0.48, 0.48):
        for y in (-0.115, 0.0, 0.115): stud(b, x, y, 0.2700, 0.0080, st, 0, 5)
    for i, (x, w, h, bg, fg, ti, su, cols) in enumerate(((-0.385, 0.215, 0.255, '#c9a22c', '#5a1a12', 'Körfez', 'ZEYTİNYAĞI', (0, 1)), (-0.02, 0.225, 0.29, '#a3221c', '#f3e2b0', 'Bağyolu', 'NATÜREL SIZMA', (2, 3)), (0.365, 0.205, 0.235, '#2c5a44', '#f0dda2', 'Yamaç', 'ZEYTİNYAĞI', (0, 1, 4)))):
        m = oil_tin('tin%d' % i, bg, fg, ti, su); tin = P.shine('tinside%d' % i, bg, 0.42, 1.2, 0.8, rust=0.7); rz = P.shine('tinrim', '#8f8a7c', 0.4, 4, 0.8, rust=0.9)
        with b.at(x=x, z=0.270, rot=r.uniform(-8, 8)):
            d, c = 0.10, 0.020; x0, x1 = -w / 2, w / 2; k = 2; arc = lambda cx, cy, a0: [(cx + c * math.cos(math.radians(a0 + 90 * j / k)), cy + c * math.sin(math.radians(a0 + 90 * j / k))) for j in range(k + 1)]; ring_ = arc(x1 - c, -d + c, -90) + arc(x1 - c, d - c, 0) + arc(x0 + c, d - c, 90) + arc(x0 + c, -d + c, 180); sid = b._sid(); n = len(ring_)
            b.quad((x0 + c, -d, 0), (x1 - c, -d, 0), (x1 - c, -d, h), (x0 + c, -d, h), m, smooth=sid); b.quad((x1 - c, d, 0), (x0 + c, d, 0), (x0 + c, d, h), (x1 - c, d, h), m, smooth=sid)                      # printed front and back, round corners
            for j in range(n):
                p, q = ring_[j], ring_[(j + 1) % n]
                if j in (2 * k + 1, n - 1) or abs(p[1] - q[1]) < 1e-9 and abs(p[0] - q[0]) > c * 2: continue
                b.quad((*p, 0), (*q, 0), (*q, h), (*p, h), tin, smooth=sid)
            for zz, rr in ((0.006, 0.0062), (h * 0.5 - h * 0.44, 0.0), (h - 0.006, 0.0066)):
                if rr: b.tube([(px * (1 + 0.003 / abs(x1)), py * 1.02, zz) for px, py in ring_], rr, rz, 4, closed=True)
            b.quad((x0 + .003, -d + .003, h - .035), (x1 - .003, -d + .003, h - .035), (x1 - .003, d - .003, h - .030), (x0 + .003, d - .003, h - .030), sl)
            for k_ in range(74):                                               # leaves: a full mound that hangs over the rim
                a, e = r.uniform(0, TAU), math.acos(1 - 1.12 * (k_ + r.random()) / 74); q = np.array([math.cos(a) * math.sin(e), math.sin(a) * math.sin(e) * 0.85, math.cos(e)]); s_ = r.uniform(0.80, 1.12); R_ = r.uniform(0.050, 0.095); p = np.array([0, 0, h + 0.012]) + q * (R_ * 1.12, R_, 0.080); up_ = np.array([0, 0, 1.0]) - q * q[2]; g = unit(up_ * r.uniform(0.55, 1.0) + q * r.uniform(0.05, 0.55) + r.normal(0, 0.30, 3)); b.card(p - g * 0.075, g, q * 1.0 + (0, 0, 0.35) + r.normal(0, 0.20, 3), 0.185 * s_, 0.185 * s_, lf, 'ger', seg=1 if k_ % 3 else 2, out=q + (0, -0.15, 0.45), bend=r.uniform(0.08, 0.28), wind=lambda p, h=h: 0.10 + 0.7 * max(0.0, p[2] - h))
            for k_ in range(22 if i != 1 else 26):                              # flower heads above them, on their stalks, some in bud
                a = k_ * 2.39996 + r.normal(0, .3); e = math.acos(1 - 0.85 * (k_ + r.random()) / 24); q = np.array([math.cos(a) * math.sin(e), math.sin(a) * math.sin(e) * 0.85, math.cos(e)]); p = np.array([0, 0, h]) + q * (0.105, 0.092, 0.070); s_ = r.uniform(0.80, 1.10); pc = int(cols[int(r.integers(len(cols)))]); g = unit(q * (0.75, 0.75, 1) + (0, 0, 0.45)); f = (q[0] * 0.5 + r.normal(0, .5), (-1.0 if q[1] < 0.35 or r.random() < 0.5 else 1.0), 0.45); b.card(p, g, f, 0.118 * s_, 0.150 * s_, um, 'umb' + 'rrppw'[pc], out=q * 0.7 + (0, -0.35, 0.6), bend=0.12, seg=1, pic=pc, wind=lambda p: 0.22, keep=2.4)
    b.extras = dict(kind='prop'); return b


def planter_lavender(name='planter_lavender', seed=185):
    """Wooden box of lavender, 1.2 m wide: boards on corner posts, a rim, iron straps with nails, plants in three rows."""
    b = Plant(name, seed); r = b.r; sl = soil(); wd = P.timber('planterwood', '#a57a4c', 0.55, 32); lf = twigs('twig_lavender', [twig_lavender(seed * 10 + i) for i in range(7)], rough=0.7, spec=0.12, soft=0.5); w, d, h = 0.58, 0.17, 0.32; st = P.shine('strap', '#4b4a4a', 0.45, 4.0, 0.7, rust=0.5)
    for sy in (-1, 1):
        for i in range(3): z0 = 0.040 + i * 0.090; j = 0.0025 * r.normal(0, 1, 2); rbox(b, -w + 0.004, w - 0.004, sy * d - 0.011 + j[0], sy * d + 0.011 + j[0], z0, z0 + 0.084, wd, 0.005, 'b' if sy < 0 else 'f')
    for sx in (-1, 1):
        for i in range(3): z0 = 0.040 + i * 0.090; rbox(b, sx * (w - 0.012) - 0.010, sx * (w - 0.012) + 0.010, -d + 0.012, d - 0.012, z0, z0 + 0.084, wd, 0.005, '', 'y')
        for sy in (-1, 1): rbox(b, sx * (w - 0.022) - 0.030, sx * (w - 0.022) + 0.030, sy * (d + 0.006) - 0.026, sy * (d + 0.006) + 0.026, 0.0, h - 0.018, wd, 0.007, '', 'z')
        rbox(b, sx * (w - 0.010) - 0.032, sx * (w - 0.010) + 0.032, -d - 0.034, d + 0.034, h - 0.020, h + 0.006, wd, 0.006, '', 'y')
    for sy in (-1, 1): rbox(b, -w + 0.022, w - 0.022, sy * (d + 0.002) - 0.032, sy * (d + 0.002) + 0.032, h - 0.020, h + 0.006, wd, 0.006, 'lr')
    for x in (-0.19, 0.19):
        for sy in (-1, 1): rbox(b, x - 0.016, x + 0.016, sy * (d + 0.0135) - 0.0022, sy * (d + 0.0135) + 0.0022, 0.040, h - 0.020, st, 0.001, 'b' if sy < 0 else 'f', 'z'); [stud(b, x, sy * (d + 0.0155), z, 0.0060, st, 90 * -sy) for z in (0.080, 0.170, 0.262)]
    b.quad((-w + .02, -d, h - .045), (w - .02, -d, h - .045), (w - .02, d, h - .040), (-w + .02, d, h - .040), sl)
    for i in range(150):
        row = i % 3; x = -w + 0.09 + (2 * w - 0.18) * ((i // 3) + r.uniform(0, 1)) / 50; y = (-0.105, 0.0, 0.105)[row] + r.normal(0, .018); a = r.uniform(-1.3, 1.3) + (math.pi if row == 2 and r.random() < 0.6 else 0); s_ = r.uniform(0.80, 1.10); lean = np.array([x * 0.22 + r.normal(0, .14), y * 1.9 + r.normal(0, .10), 1.0]); b.card((x, y, h - 0.055), lean, (math.sin(a), -math.cos(a), 0.12), 0.29 * s_, 0.485 * s_, lf, 'lav', out=(x * 0.3 + math.sin(a) * 0.35, -0.5 * math.cos(a) - 0.1, 0.8), bend=r.uniform(0.02, 0.14), seg=2 if i % 2 else 1, wind=lambda p: 0.8 * max(0.0, p[2] - h) ** 1.2)
    b.extras = dict(kind='prop'); return b


def planter_olive(name='planter_olive', seed=186):
    """Small old olive tree in a big clay pot, 2.1 m high: twisted trunk, open crown of silver green clumps."""
    b = Plant(name, seed); r = b.r; sl = soil(); te = clay(); bk = bark('bark_olive', '#9c9282', '#4f473c', 0.016, 0.028); tw = twigs('twig_olive', [twig_olive(seed * 10 + i) for i in range(6)], soft=0.42, rough=0.45, spec=0.35); dk = deep('olive_deep', '#26301a', '#48562f', 0.045); pot(b, 0, 0, 0, 0.27, 0.46, te, sl, 20); paths = []
    q = limb(b, [(0.03, 0, 0.38), (0.055, 0.01, 0.52), (-0.03, 0.01, 0.74), (0.035, 0, 0.98)], 0.066, 0.046, bk, 9, 3, 0.07); top = q[-1]
    for e, R_ in (((-0.36, -0.04, 1.34), 0.030), ((-0.05, 0.16, 1.70), 0.032), ((0.36, -0.06, 1.42), 0.030), ((0.02, -0.30, 1.36), 0.024), ((0.16, 0.22, 1.44), 0.022)): e = np.array(e); d = e - top; paths.append(tapered(b, [top - UP * 0.04, top + d * 0.30 + UP * 0.03, top + d * 0.68 + r.normal(0, 0.02, 3), e], R_, 0.009, bk, 5, 2))
    lobes = [((-0.30, -0.02, 1.42), (0.28, 0.28, 0.24)), ((0.31, -0.03, 1.48), (0.28, 0.28, 0.24)), ((0.0, -0.24, 1.42), (0.28, 0.24, 0.22)), ((0.0, 0.05, 1.78), (0.30, 0.29, 0.24)), ((0.05, 0.26, 1.52), (0.30, 0.24, 0.24))]
    c = spots(r, lobes, 19, 0.235, low=-0.40); c += [(np.array(p, float), unit(o)) for p, o in (((0, 0, 1.55), (0, 0, 1)), ((-0.50, 0.06, 1.24), (-1, 0, 0)), ((0.50, -0.10, 1.28), (1, 0, 0)))]; branches(b, paths, c, bk, 0.6, 0.0035)
    for i, (p, o) in enumerate(c): tuft(b, p, o, r.uniform(0.15, 0.21), int(r.integers(19, 24)), 0.36, 0.36, tw, 'olive', lambda p: 0.06 + 0.22 * max(0.0, p[2] - 1.1) + 0.15 * abs(p[0]), None if i % 2 else dk, side=0.30, hang=0.28, spread=0.30, cut=1)
    b.extras = dict(kind='prop'); return b


PLANTS = {'tree_plane': tree_plane, 'tree_fig': tree_fig, 'planter_geranium': planter_geranium, 'planter_lavender': planter_lavender, 'planter_olive': planter_olive}
GROUPS = dict(plane=46, fig=36, ger=30, umbr=9, umbp=8, umbw=4, lav=22, olive=30)          # pictures per kind of twig
DENSE = dict(plane=1.0, fig=1.0, ger=1.55, umbr=1.7, umbp=1.7, umbw=1.7, lav=1.45, olive=1.15)          # small plants are seen from close by: more pixels per metre
BUDGET = dict(tree_plane=4700, tree_fig=3900, planter_geranium=1800, planter_lavender=1200, planter_olive=2600)          # triangles
