"""Trees of the street, second generation (kit_street.py uses these; the drawing of twigs, the cards, the planters and the baker of leaves come from kit_street_green.py).

A tree grows from the inside: trunk → limbs → a branch into every clump of leaves. A clump is a flattened cushion of twig pictures: they lie over its top like shingles, hang over its edge and
leave gaps to the next clump, so that one sees sky, shade and branches between them from every side, also from below and from behind."""
import math

import numpy as np

import kit_street_parts as P
from kit_street_green import SHAPES, Plant, Spray, bark, bark_plane, deep, limb, twigs
from kit_street_parts import C, mix, step, turn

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
    """Oriental plane, 7 m high, crown 5.6 m wide: flaking trunk, six limbs, some thirty clumps with sky between them."""
    b = Plant(name, seed); r = b.r; bk = bark_plane(); tw = twigs('twig_plane', [twig_plane(seed * 10 + i) for i in range(7)], soft=0.50); dk = deep('plane_deep', '#2d4a14', '#587a2c', 0.12)
    k = 10; ax = lambda z: np.array([0.06 * math.sin(z * 1.25), 0.04 * math.sin(z * 1.6 + 1)]); prof = ((-0.06, 0.41, 0.055), (0.05, 0.345, 0.045), (0.22, 0.285, 0.025), (0.60, 0.248, 0.010), (1.5, 0.218, 0.0), (2.12, 0.226, 0.016), (2.42, 0.215, 0.040)); rows = []
    for z, R_, fl in prof: rows.append([(ax(z)[0] + (R_ + fl * math.cos(5 * TAU * i / k + 1) + 0.010 * math.sin(i * 2.3 + z * 3)) * math.cos(TAU * i / k), ax(z)[1] + (R_ + fl * math.cos(5 * TAU * i / k + 1)) * math.sin(TAU * i / k), z) for i in range(k)])
    P.skin(b, rows, bk, True); top = np.array([*ax(2.3), 2.30]); paths = []
    ends = [((-1.70, -0.30, 4.10), 0.128), ((-0.72, 0.62, 5.55), 0.135), ((0.62, -0.42, 5.95), 0.142), ((1.78, 0.18, 4.35), 0.128), ((0.10, -1.45, 4.00), 0.110), ((0.45, 1.42, 4.35), 0.112)]
    for e, R_ in ends: e = np.array(e); d = e - top; f = unit((d[0], d[1], 0)); paths.append(tapered(b, [top + f * 0.03 - UP * 0.10, top + f * 0.17 + UP * 0.16, top + d * 0.42 + UP * 0.10 * np.linalg.norm(d) + r.normal(0, 0.07, 3), top + d * 0.74 + UP * 0.10 + r.normal(0, 0.09, 3), e], R_, 0.030, bk, 5, 1))
    lobes = [((-1.50, -0.25, 4.25), (1.15, 1.10, 0.95)), ((1.58, 0.05, 4.42), (1.12, 1.10, 0.95)), ((0.05, -1.05, 4.35), (1.25, 1.00, 0.95)), ((0.10, 1.10, 4.60), (1.35, 1.00, 1.00)), ((-0.70, 0.20, 5.55), (1.15, 1.10, 0.92)), ((0.72, -0.15, 5.85), (1.10, 1.05, 0.88))]
    c = spots(r, lobes, 26, 0.98, low=-0.42); extra = [((0.0, 0.0, 4.75), (0, 0, 1)), ((0.1, 0.1, 5.5), (0, 0, 1)), ((-2.02, 0.36, 3.72), (-1, 0.2, 0.1)), ((2.05, -0.26, 3.86), (1, -0.1, 0.1)), ((0.48, -1.62, 3.74), (0.2, -1, 0.1))]; c += [(np.array(p, float), unit(o)) for p, o in extra]
    branches(b, paths, c, bk); wind = lambda p: 0.10 + 0.10 * max(0.0, p[2] - 2.5) + 0.05 * math.hypot(p[0], p[1])
    for p, o in c: tuft(b, p, o, r.uniform(0.62, 0.86), int(r.integers(14, 17)), 0.92, 0.92, tw, 'plane', wind, dk, side=0.20, cut=1)
    b.extras = dict(kind='tree', trunk=0.3); return b


def tree_fig(name='tree_fig', seed=182):
    """Fig tree, 4 m high: several smooth grey stems from one foot, broad low crown of big leaves."""
    b = Plant(name, seed); r = b.r; bk = bark('bark_fig', '#aaa59a', '#7f7a6e', 0.0, spots=1.0); tw = twigs('twig_fig', [twig_fig(seed * 10 + i) for i in range(6)], soft=0.48); dk = deep('fig_deep', '#294614', '#4b6d28', 0.13); foot = np.array([0, 0, 0.0]); paths = []
    b.tube([(0, 0, -0.08), (0, 0, 0.10), (0.02, 0, 0.30)], [0.29, 0.20, 0.15], bk, 8)
    for e, r0 in (((-1.25, -0.20, 2.30), 0.105), ((-0.35, 0.35, 3.00), 0.112), ((0.62, -0.30, 2.95), 0.115), ((1.35, 0.25, 2.15), 0.100), ((0.05, -1.00, 2.20), 0.085), ((0.20, 1.05, 2.35), 0.085)):
        e = np.array(e); d = e - foot; f = unit((d[0], d[1], 0)); paths.append(tapered(b, [foot + f * 0.05 + UP * 0.08, foot + d * 0.20 + f * 0.10 + UP * 0.05, foot + d * 0.55 + f * 0.12 + r.normal(0, 0.05, 3), foot + d * 0.80 + r.normal(0, 0.06, 3), e], r0, 0.026, bk, 5, 1, 0.05))
    lobes = [((-1.05, -0.12, 2.40), (0.85, 0.85, 0.66)), ((1.12, 0.10, 2.35), (0.85, 0.85, 0.68)), ((0.05, -0.72, 2.45), (0.95, 0.80, 0.70)), ((0.05, 0.80, 2.55), (1.00, 0.75, 0.72)), ((-0.35, 0.15, 3.08), (0.88, 0.85, 0.66)), ((0.55, -0.05, 3.15), (0.85, 0.85, 0.64))]
    c = spots(r, lobes, 23, 0.76, low=-0.45); c += [(np.array(p, float), unit(o)) for p, o in (((0.05, 0.05, 2.75), (0, 0, 1)), ((-1.62, 0.35, 1.95), (-1, 0.2, 0)), ((1.70, -0.30, 1.92), (1, -0.1, 0)), ((0.40, -1.38, 1.85), (0.2, -1, 0)))]
    branches(b, paths, c, bk, 0.55, 0.011); wind = lambda p: 0.06 + 0.10 * max(0.0, p[2] - 1.2) + 0.06 * math.hypot(p[0], p[1])
    for p, o in c: tuft(b, p, o, r.uniform(0.50, 0.70), int(r.integers(15, 18)), 0.82, 0.82, tw, 'fig', wind, dk, side=0.20, hang=0.45, cut=1)
    b.extras = dict(kind='tree', trunk=0.22); return b


PLANTS = {'tree_plane': tree_plane, 'tree_fig': tree_fig}
GROUPS = dict(plane=30, fig=24)          # pictures per kind of twig
DENSE = dict(plane=0.85, fig=0.85, ger=1.35, umbr=1.4, umbp=1.4, umbw=1.4, lav=1.3, olive=1.1)          # planters (kit_street_green.py) are seen from closer by than trees: more pixels per metre
BUDGET = dict(tree_plane=1880, tree_fig=1680, planter_geranium=640, planter_lavender=650, planter_olive=1840)          # triangles
