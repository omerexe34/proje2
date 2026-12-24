"""Second lines beside the flights of stairs: massive walls that one rides on. side_wall_9 and side_wall_6 stand on the LEFT of the riding line,
their top begins level with the top of the stairs and runs on level while the stairs go down on the right.

Origin: left start of the riding line, z = 0 is the top. The wall is 1.5 m wide (y -0.75 … +0.75) and goes 5 m down; y < 0 is the side of the
stairs. The same names look different in every light: rubble of old Istanbul, honey limestone in Mardin, concrete in the harbour, dry stone
with a plank path in the mountains."""
import math
import numpy as np
import kit_balat as KB
import kit_pots as KP
import kit_street_parts as P
import surf as S
from kit_street_parts import C, Mat, mix, rand, rbox, sat, sc, step, turn
from kit_street_race import CREAM, RED, over, tyres
from noise import cells, fbm
from shape import B, arch_pts

HW, DOWN = 0.75, -5.0                                                            # half the width, how far the body goes down


FOOT = -3.35                                                                     # the lower street stands at least this high at the end


def lowest(x): return -0.42 - 0.40 * x                                           # nothing below this line is ever seen: the stairs are above it


# ---------------------------------------------------------------------------------------------------- materials
def lichens(q, c, share, s, n):
    """Round crusts of pale grey and some ochre on old stone."""
    w = np.stack([q.fbm(7, 3, 0.6, s + 40 + k) for k in range(3)], 1) - 0.5; f1, _, r, _ = cells(q.P + w * 0.10, 0.20, 0.95, s + 43); n2 = q.fbm(26, 3, 0.6, s + 44); R = 0.015 + 0.075 * ((r * 7.3) % 1); k = step(f1 + (n2 - 0.5) * 0.035, R, R * 0.72) * (r < share); rim = step(np.abs(f1 - R * 0.8), 0.010, 0.003) * k
    lc = np.where((((r * 31.7) % 1) < 0.20)[:, None], C('#b98f45'), C('#b7b59f')); return mix(c, sc(lc, (0.62 + 0.60 * n2) * (1 + 0.16 * rim)), k * 0.72), k


def runs(q, spots, s):
    """Mask of the dark tongues that water leaves below spouts and joints on the side of the stairs. spots: (x, z, width, length)."""
    n, a = q.fbm((5, 5, .8), 4, .6, s + 31), np.zeros(q.n, np.float32)
    for x, z, w, l in spots: d = np.clip((z - q.z) / l, 0, 1.4); a = np.maximum(a, step(np.abs(q.x - x) / (w * (.35 + .75 * np.sqrt(d + .02))) + (n - .5) * 1.3, 1.0, .35) * (q.z < z) * step(d, 1.25, .35) * (q.y < 0))
    return a


def quarry(name, pal, seed=0, moss=0.4, lichen=0.35, wet=(), rust=(), tool=0.0, bed=0.0, vary=0.34, skin='#8a7a62', cracks=(), dark=0.0, warm=0.0):
    """Single stones (one random number each): own tone, grain, pits, crusts, moss that comes out of the joints. tool: marks of the chisel,
    bed: layers of the rock, cracks: x of broken cap stones."""
    pal_ = np.array([C(x) for x in pal]); avg = pal_.mean(0)

    def f(q):
        s = seed * 17 + 5; r = q.rnd; r2 = rand((r * 99991).astype(int), seed=s); o = (r * 53.0)[:, None] * np.array([[1, .7, .4]], np.float32); Pn = (q.P + o).astype(np.float32); up = np.clip(q.NG[:, 2], 0, 1)
        n = q.fbm(6.5, 5, 0.62, s + 1, P=Pn); mid = q.fbm(2.1, 3, 0.6, s + 2, P=Pn); fine = q.fbm(46, 3, 0.62, s + 3); big = q.fbm(0.6, 4, 0.6, s + 4)
        c = mix(pal_[(r * len(pal_) * 0.999).astype(int)], pal_[(r2 * len(pal_) * 0.999).astype(int)], step(mid, 0.42, 0.66) * 0.55); c = sc(c, (1 - vary / 2 + vary * r2) * (0.70 + 0.56 * n) * (0.90 + 0.20 * fine)); h = (n - 0.5) * 0.016 + (fine - 0.5) * 0.0045
        if bed: a = (r2 - 0.5) * 0.5; y = q.z * np.cos(a) + q.x * np.sin(a); L = fbm(np.column_stack([q.x * 1.5, q.y * 1.5, y * 22 + r * 40]).astype(np.float32), 1, 3, 0.6, s + 5); c = sc(c, 1 + bed * (L - 0.5) * 0.9 * (1 - up)); h = h + bed * (L - 0.5) * 0.016 * (1 - up)
        if tool:                                                               # rows of short strokes, every stone in its own direction
            a = (r2 - 0.5) * 1.1 + 1.35; u, v = q.u * np.cos(a) + q.v * np.sin(a), q.v * np.cos(a) - q.u * np.sin(a); t = np.sin(v * 2 * math.pi / 0.030 + (q.fbm(5, 2, 0.5, s + 6) - 0.5) * 5) * step(q.fbm(3.2, 4, 0.62, s + 7), 0.46, 0.62); h = h + tool * t * 0.0014; c = sc(c, 1 + 0.045 * tool * t)
        f1, _, r4, _ = cells(Pn, 0.038, 0.95, s + 8); pit = step(f1, 0.013 * r4, 0.005 * r4) * step(mid, 0.44, 0.62); c = sc(c, 1 - 0.48 * pit); h = h - 0.005 * pit
        for x in cracks: d = np.abs(q.x - x + 0.16 * np.sin(q.y * 3.1 + x) + (q.fbm(5, 4, 0.62, s + 9) - 0.5) * 0.22); k = step(d, 0.009, 0.003) * up; c = sc(c, 1 - 0.68 * k); h = h - 0.012 * k; c = sc(c, 1 + 0.12 * step(np.abs(d - 0.015), 0.012, 0.003) * up)
        c = mix(c, c * C('#f0c890') * 1.12, step(big, 0.48, 0.74) * warm); wall_ = 1 - up; under = np.exp(-np.minimum(q.up, 9) / 0.30) * wall_; st = q.fbm((6.0, 6.0, 0.35), 4, 0.62, s + 10); c = mix(c, c * C(skin) * 1.25, step(st, 0.46, 0.78) * (0.25 + 0.60 * under) * wall_)
        c, lk = lichens(q, c, lichen, s, n); w = runs(q, wet, s); c = mix(c, c * np.array((.36, .35, .32), np.float32), w * 0.80); ru = runs(q, rust, s + 3); c = mix(c, c * C('#c07a48') * 0.92, ru * 0.75)
        dirt = step(q.ao, 0.10, 0.80); c = c * mix(1.0, C('#7d6c55'), dirt * 0.62); mn = q.fbm(3.0, 6, 0.66, s + 11) + 0.20 * dirt + 0.10 * w + 0.05 * step(q.z, -1.0, -3.0); mk = step(mn, 0.72 - 0.10 * moss, 0.80 - 0.10 * moss) * min(1.0, moss * 1.8); mc = sc(mix(C('#46542a'), C('#8c9348'), q.fbm(18, 3, 0.6, s + 12)), 0.60 + 0.80 * fine); c = mix(c, mc, mk * 0.86); h = h + mk * 0.006 * (0.5 + fine)
        if dark: c = sc(c, 1 - dark * step(q.z, -0.4, -4.0))
        c = mix(c, sat(c, 0.82, 1.45) + 0.004, q.edge * 0.55 * (1 - mk)); return dict(c=c, h=h, paint=0.0, rough=0.9 - 0.16 * w)
    return Mat(name, f, avg=avg * 0.85, rough=0.9, spec=0.25)


def bed(name, color, seed=0, moss=0.5, depth=1.0):
    """What lies between the stones: crumbling lime mortar, earth, moss."""
    base = C(color)

    def f(q): s = seed * 11 + 2; n = q.fbm(9, 5, 0.65, s); fine = q.fbm(50, 3, 0.6, s + 1); c = sc(np.broadcast_to(base, (q.n, 3)), (0.45 + 0.85 * n) * (0.85 + 0.3 * fine)); k = step(q.fbm(2.3, 6, 0.66, s + 2), 0.62 - 0.14 * moss, 0.70 - 0.12 * moss); c = mix(c, sc(mix(C('#3f4d25'), C('#7f8a42'), n), 0.6 + 0.8 * fine), k * 0.85); return dict(c=c, h=(n - 0.5) * 0.02 * depth + fine * 0.003, paint=0.0, rough=0.95)
    return Mat(name, f, avg=base * 0.6, rough=0.95, spec=0.1)


def arrows(xs, color=CREAM, wear=0.58, half=0.46, t=0.125, x1=9.0, start=None, rub=0.30):
    """Race marking for over(): a row of chevrons in the riding direction, and the rubber that many tyres have left."""
    def fn(q):
        up = (q.NG[:, 2] > 0.6).astype(np.float32); o = []
        if start: o += [(step(np.abs(q.x - 0.30), 0.075, 0.069) * up * step(np.abs(q.y), 0.66, 0.65), start, 0.52)]
        for i, x in enumerate(xs): a = q.x - x + np.abs(q.y) * 1.0; o.append((step(np.abs(a), t, t - 0.008) * step(np.abs(q.y), half, half - 0.008) * up, color, wear + 0.05 * i))
        return o + [(tyres(q, -0.4, x1) * up, '#2b2a29', rub)]
    return fn


# ---------------------------------------------------------------------------------------------------- masonry
def inset(p, d): return P.offset(p, -d)


def pillow(b, p, y, d, k, mat, rnd=None, bulge=0.0):
    """One stone in a wall: outline p (x, z) at the depth y, its face d in front of it and k smaller all round."""
    rn = float(b.r.random()) if rnd is None else rnd; q = inset(p, k); n = len(p); sid = b._sid()
    for i in range(n): j = (i + 1) % n; b.face(((p[i][0], y, p[i][1]), (p[j][0], y, p[j][1]), (q[j][0], y - d, q[j][1]), (q[i][0], y - d, q[i][1])), mat, None, rn, False, sid)
    if bulge: c = q.mean(0); [b.face(((q[i][0], y - d, q[i][1]), (q[(i + 1) % n][0], y - d, q[(i + 1) % n][1]), (c[0], y - d - bulge, c[1])), mat, None, rn, False, sid) for i in range(n)]
    else: b.face([(u, y - d, v) for u, v in q], mat, None, rn, False, sid)


def outline(r, x0, x1, z0, z1, gap=0.010, jit=0.012, cut=0.6, size=0.22):
    """Irregular four-sided stone with broken corners inside the given cell."""
    g = gap / 2; j = lambda: jit * (r.random() - 0.35); K = [(x0 + g + j(), z0 + g + j()), (x1 - g - j(), z0 + g + j()), (x1 - g - j(), z1 - g - j()), (x0 + g + j(), z1 - g - j())]; m = min(x1 - x0, z1 - z0); o = []
    for i in range(4):
        a, p, c = np.array(K[i - 1]), np.array(K[i]), np.array(K[(i + 1) % 4])
        if r.random() < cut: o += [p + (a - p) / np.linalg.norm(a - p) * m * size * (0.4 + 0.9 * r.random()), p + (c - p) / np.linalg.norm(c - p) * m * size * (0.4 + 0.9 * r.random())]
        else: o.append(p)
    return np.array(o)


def rows_(r, z0, z1, h):
    """Heights of the courses from the top (z1) down to z0: [(low, high), …], growing towards the foot."""
    o, z = [], z1
    while z > z0 + 0.05: d = h[0] + (h[1] - h[0]) * r.random() + 0.035 * (z1 - z); d = z - z0 if z - z0 - d < h[0] * 0.7 else d; o.append((z - d, z)); z -= d
    return o


def around(c, holes, least=0.06):
    """What is left of a cell (xa, xb, za, zb) beside the holes: stones that fit up to their edges."""
    o = [c]
    for h in holes:
        n = []
        for a, e, l, t in o:
            if a >= h[1] or e <= h[0] or l >= h[3] or t <= h[2]: n.append((a, e, l, t)); continue
            n += [(a, h[0], l, t), (h[1], e, l, t)]; u, v = max(a, h[0]), min(e, h[1]); n += [(u, v, h[3], t), (u, v, l, h[2])]
        o = [q for q in n if q[1] - q[0] > least and q[3] - q[2] > least]
    return o


def rubble(b, rows, x0, x1, y, mat, d=(.030, .055), k=(.026, .042), wide=(1.15, 2.5), split=0.42, hide=None, holes=(), **kw):
    """Coursed rubble: in every course big stones, between them small ones lying on each other. x0(i), x1(i): ends of course i. hide(x): lower
    limit of what can be seen; holes (xa, xb, za, zb) stay free."""
    r = b.r
    for i, (za, zb) in enumerate(rows):
        x, e = x0(i), x1(i); h = zb - za
        while x < e - 0.02:
            w = h * (wide[0] + (wide[1] - wide[0]) * r.random() ** 1.4); w = e - x if e - x - w < h * 0.75 else w; cell = [(x, x + w, za, zb)]
            if h > 0.24 and r.random() < split: m = za + h * (0.36 + 0.28 * r.random()); u = x + w * (0.35 + 0.3 * r.random()); cell = [(x, x + w, za, m), (x, u, m, zb), (u, x + w, m, zb)] if r.random() < 0.5 else [(x, u, za, m), (u, x + w, za, m), (x, x + w, m, zb)]
            for a, c, l, t in cell:
                if hide and t < hide((a + c) / 2): continue
                for e_ in around((a, c, l, t), holes): kk = min(k[0] + (k[1] - k[0]) * r.random(), .30 * min(e_[1] - e_[0], e_[3] - e_[2])); pillow(b, outline(r, *e_, **kw), y, d[0] + (d[1] - d[0]) * r.random(), kk, mat)
            x += w


def quoins(b, rows, x, y, side, mat, w=(.34, .62), proud=0.055, dep=(.62, .36), r=0.02):
    """Corner stones, long and short in turn. side: +1 right end (x is the end face), → width in each course"""
    o = []
    for i, (za, zb) in enumerate(rows): W_ = w[1 - i % 2] + 0.05 * b.r.random(); D = dep[1 - i % 2]; a, c = (x - W_, x) if side > 0 else (x, x + W_); rbox(b, a + .006, c - (.006 if side < 0 else 0), y - proud, y + D, za + .006, zb - .006, mat, r, 'b', 'x'); o.append(W_)
    return o


def slab(b, p, z0, z1, r, mat, rnd=None):
    """Cap stone: outline p (x, y) counter-clockwise from above, worn round edges."""
    rn = float(b.r.random()) if rnd is None else rnd; sid = b._sid(); n = len(p); R = [(p, z0), (p, z1 - r), (inset(p, r * .30), z1 - r * .32), (inset(p, r), z1)]
    for (A, za), (D, zb) in zip(R[:-1], R[1:]):
        for i in range(n): j = (i + 1) % n; b.face(((*A[i], za), (*A[j], za), (*D[j], zb), (*D[i], zb)), mat, None, rn, False, sid)
    b.face([(*q, z1) for q in R[-1][0]], mat, None, rn, False, sid)
    for i in range(n):                                                         # the part that sticks out over the stairs, seen from below
        q, k = p[i], p[(i + 1) % n]
        if q[1] < -.66 and k[1] < -.66 and k[0] - q[0] > 1e-4: b.face(((q[0], q[1], z0), (q[0], -.655, z0), (k[0], -.655, z0), (k[0], k[1], z0)), mat, None, rn, False, 0)


def plan(r, x0, x1, y0, y1, gap=0.016, skew=(0, 0), wob=0.012, corner=0.035, chips=()):
    """Outline of a cap stone seen from above: straight cuts that are never quite straight, corners knocked off (chips: the badly broken ones)."""
    g = gap / 2; K = [(x0 + g + skew[0], y0), (x1 - g + skew[1], y0), (x1 - g - skew[1], y1), (x0 + g - skew[0], y1)]; o = []
    for i in range(4):
        a, p, c = (np.array(K[j % 4]) for j in (i - 1, i, i + 1)); k = corner * (0.5 + r.random()) * (2.6 if i in chips else 1); L = np.linalg.norm(c - p); m = int(L / 0.42); nn = np.array(((c - p)[1], -(c - p)[0])) / L; o += [p + (a - p) / np.linalg.norm(a - p) * k, p + (c - p) / L * k * (0.7 + .6 * r.random())]
        if m: o += [p + (c - p) * t + nn * wob * (r.random() * 1.6 - 1.2) for t in (np.arange(1, m + 1) + r.random(m) * .5 - .25) / (m + 1)]
    return np.array(o)


def caps(b, cuts, mat, h=0.21, r=0.026, half=HW, two=(), chips={}, gap=0.018, skew=0.022, corner=0.035):
    """The riding surface: thick stones lying across the wall. two: numbers of the stones that are made of two pieces; chips: broken corners."""
    q = b.r; sk = [0.0] + [skew * (2 * q.random() - 1) for _ in cuts[1:-1]] + [0.0]
    for i, (x0, x1) in enumerate(zip(cuts[:-1], cuts[1:])):
        y0, y1 = -half - .012 * q.random(), half + .012 * q.random(); hh = h * (0.92 + .16 * q.random()); s = (sk[i], sk[i + 1]); ch = chips.get(i, ())
        if i in two: m = (-0.14, 0.20)[i % 2] + .06 * q.random(); slab(b, plan(q, x0, x1, y0, m - .004, gap, s, corner=corner, chips=ch), -hh, 0, r, mat); slab(b, plan(q, x0, x1, m + .004, y1, gap, s, corner=corner), -hh, 0, r, mat)
        else: slab(b, plan(q, x0, x1, y0, y1, gap, s, corner=corner, chips=ch), -hh, 0, r, mat)


# ---------------------------------------------------------------------------------------------------- iron, plants
class G:
    """Things all walls share."""
    def __init__(g):
        g.iron = KB.plate('sw_iron', '#4a4744', 0.72, 3); g.fern = S.leaf('sw_fern', '#4f7a3a', '#8fae52', 3); g.ivy = S.leaf('sw_ivy', '#3f6a34', '#7d9f4c', 5); g.ivyb = KB.hedge('sw_ivyb', '#33582a', '#6a8f3a', 8, .10); g.grass = S.leaf('sw_grass', '#6f8440', '#b9b56a', 7); g.val = S.leaf('sw_val', '#5f8148', '#9ab56a', 8); g.pink = S.leaf('sw_pink', '#c65a78', '#e59aac', 4, dead=0); g.white = S.leaf('sw_white', '#e9e4d4', '#fbf8ee', 4, dead=0); g.dark = S.flat('sw_dark', '#181512', 0.95, dirt=0)


def cramps(b, xs, g, y=(-.40, .38)):
    """Iron cramps let into the cap stones across their joints, set in lead."""
    lead = S.flat('sw_lead', '#6d7073', .6, dirt=.5)
    for i, x in enumerate(xs):
        for v in (y if i % 2 else y[::-1][:1]):
            with b.at(x=x, y=v + .05 * b.r.normal(), rot=4 * b.r.normal()): b.face([(u, w, .0015) for u, w in ((-.105, -.034), (-.055, -.034), (-.04, -.022), (.04, -.022), (.055, -.034), (.105, -.034), (.105, .034), (.055, .034), (.04, .022), (-.04, .022), (-.055, .034), (-.105, .034))], lead); b.face([(u, w, .003) for u, w in ((-.092, -.022), (-.06, -.022), (-.045, -.011), (.045, -.011), (.06, -.022), (.092, -.022), (.092, .022), (.06, .022), (.045, .011), (-.045, .011), (-.06, .022), (-.092, .022))], g.iron)


def turn_y(b, x, y, z, r, h, m, n=8):
    with b.at(x=x, y=y, z=z, rx=90): turn(b, [(r, 0), (r * .9, h * .7), (0, h)], m, n)


def ring(b, x, z, y, g, R=0.115, r=0.017):
    """Iron ring for horses and boats, hanging on a forged eye in a plate."""
    b.prism([(x + q[0] * .085, z + q[1] * .085) for q in ((-1, -.55), (-.55, -1), (.55, -1), (1, -.55), (1, .55), (.55, 1), (-.55, 1), (-1, .55))], y - .016, y + .03, g.iron, 'y', caps='near'); [turn_y(b, x + a * .055, y - .016, z + c * .055, .012, .010, g.iron, 6) for a in (-1, 1) for c in (-1, 1)]
    b.tube([(x, y, z + .010), (x, y - .055, z + .022), (x, y - .070, z), (x, y - .050, z - .020), (x, y, z - .012)], .013, g.iron, 6); k = np.linspace(0, 2 * math.pi, 17)[:-1]; b.tube([(x + .022 + R * math.sin(a), y - .058 - .022 * (1 - math.cos(a)) * .5, z - .012 - R * (1 - math.cos(a))) for a in k], r, g.iron, 6, closed=True)


def spout(b, x, z, y, m, g, out=0.24, w=0.12):
    """Stone gutter that throws the water off the wall."""
    p = [(-w, -.10), (w, -.10), (w * 1.06, .045), (w * .56, .045), (w * .42, -.045), (-w * .42, -.045), (-w * .56, .045), (-w * 1.06, .045)]; b.prism([(x + u, z + v) for u, v in p], y - out, y + .05, m, 'y', caps='near'); b.quad((x - w * .56, y - .001, z - .045), (x + w * .56, y - .001, z - .045), (x + w * .56, y - .001, z + .06), (x - w * .56, y - .001, z + .06), g.dark)


def shelf(b, x0, x1, z, y, mat, out=0.13, h=0.09, n=2):
    """A little ledge on corbels."""
    rbox(b, x0, x1, y - out, y + .03, z - h, z, mat, .016, 'b')
    for i in range(n): x = x0 + (x1 - x0) * (i + .5) / n; b.prism([(y + .03, z - h - .15), (y + .03, z - h), (y - out * .72, z - h), (y - out * .45, z - h - .09), (y - .012, z - h - .15)], x - .05, x + .05, mat, 'x')


def sprig(b, x, z, y, g, n=16, s=1.0, flower=None, share=0.0, leaf=None):
    """Small cushion of a plant that lives in a joint (valerian, pellitory)."""
    r = b.r; pts = []
    for _ in range(int(n * 1.7)): a = r.uniform(0, 2 * math.pi); d = math.sqrt(r.random()) * .15 * s; pts.append((x + d * math.cos(a) * 1.25, y - .03 - .07 * s * r.random(), z + d * math.sin(a) + .03 * s))
    b.blob(x, y - .005, z, .085 * s, .035 * s, .06 * s, g.ivyb, int(r.integers(99)), .4, 7, 4)
    KB.leaves(b, pts, leaf or g.val, .066 * s, down=-.1, spread_=.8, flower=flower, share=share)


SEEN = (-.50, -.62, .60)                                                         # where the plants of the wall are looked at from: the rider comes from the left, on the stairs, higher up


def ivy(b, x, side=-1, long=2.45, k=1.):
    """Ivy that has climbed the wall from the street below: bare stems at the foot, cushions of leaves of uneven size that stand off the stones and turn to the light (that is where the rider comes from: on a card
    that lies flat on the wall he sees nothing but slivers), a branch along the joint under the cap stones, some of it over the edge onto them, young shoots that hang down again.
    x: where it goes over the cap; side: to which side the branch runs."""
    r = b.r; y = -.735; bark = KP.bark(); iv, st, dk = KP.leaf('ivy'), KP.leaf('strand'), KP.core(); s = side; look = (-.80, -.52, .30)
    [b.tube(p, q, bark, 5) for p, q in (([(x - .16 * s, y - .01, -long - .75), (x - .20 * s, y - .02, -long - .15), (x - .07 * s, y - .02, -long + .45), (x - .10 * s, y - .02, -1.2), (x + .02, y - .02, -.5)], [.030, .027, .022, .017, .012]), ([(x - .20 * s, y - .02, -long - .15), (x + .06 * s, y - .02, -long + .30), (x + .16 * s, y - .02, -1.45), (x + .10 * s, y - .02, -.8)], [.018, .016, .013, .009]), ([(x + .06 * s, y - .02, -long + .30), (x + .30 * s, y - .015, -long + .62), (x + .34 * s, y - .01, -long + 1.0)], [.012, .010, .006]))]
    f = (long - .55) / 1.9          # (a lower wall: the same plant, drawn together)
    with KP.sway(b, k=.45):
        for u, z, qx, qz, n in ((-.16, -1.98, .15, .20, 5), (.12, -1.62, .21, .24, 7), (-.14, -1.30, .24, .25, 7), (.22, -1.04, .25, .22, 7), (-.10, -.78, .30, .25, 9), (.26, -.52, .27, .22, 8), (-.16, -.36, .28, .21, 8), (.66, -.40, .22, .16, 6), (1.02, -.28, .18, .13, 5), (1.32, -.25, .12, .09, 3)):
            KP.bush(b, (x + u * s * k, y - .015, z * f - .06), np.array((qx, .125, qz)) * k, iv, n, .86 * k, look, up=0., droop=.75, face=.62, low=-.92, sink=.86, roll=.40, dark=dk, heart=.70, back=-.05, seg=(5, 2), rear=0)
        KP.bush(b, (x + .03 * s, y + .07, -.02), np.array((.34, .17, .115)) * k, iv, 9, .84 * k, (-.72, -.40, .56), up=.05, droop=.30, face=.55, low=-.6, roll=.5, dark=dk, heart=.70, seg=(5, 2), rear=1)
        for u, z, l, w in ((-.46, -.30, .66, .95), (.46, -.42, .74, 1.0), (.34, -1.12, .60, .85), (-.40, -.92, .62, .9), (.80, -.40, .52, .85), (1.16, -.30, .62, .9), (1.44, -.26, .40, .8)):
            q = x + u * s * k; o = r.normal(0, .035); KP.shoot(b, [(q, y - .02, z * f + .07), (q + .3 * o, y - .085, z * f - .02), (q + .7 * o, y - .075, z * f - l * .5), (q + o, y - .045, z * f - l)], look, st, w)


def cushion(b, x, z, y, s=1., flower=None, n=5):
    """What lives in a joint: a small cushion of leaves, over it blossoms with five petals."""
    q = np.array((.165, .075, .115)) * s; c = (x, y - .028 * s, z + .030 * s); KP.bush(b, c, q, KP.leaf('basil'), n, .66 * s, SEEN, dark=KP.core('light'), low=-.6, up=.45, heart=.62)
    if flower: KP.heads(b, (x, y - .034 * s, z + .040 * s), q * 1.05, KP.leaf(flower), max(3, round(5 * s)), .60 * s, SEEN, stand=1.1, side=1.1)


def weeds(b, x0, x1, y, z, g, n, h=.17):
    """Grass in a joint of the riding surface or along its edge."""
    for _ in range(n): x = b.r.uniform(x0, x1); yy = y + b.r.uniform(-.012, .012); q = h * (.45 + .8 * b.r.random()); d, e = b.r.normal(0, .05), b.r.normal(-.02, .05); w = .010 + .006 * b.r.random(); u = np.array([.004, w, 0]); p = np.array([x, yy, z]); b.face((p + u, p - u, p + (d, e, q)), g.grass, ((0, 0), (1, 0), (.5, 1))); o = np.cross(-2 * u, np.array((d, e, q)) - u); o = o / np.linalg.norm(o) * .0015; b.face((p - u - o, p + u - o, p + (d, e, q) - o), g.grass, ((0, 0), (1, 0), (.5, 1)))


def body(b, L, joint, back, y=-0.66, z1=-0.17, holes=(), end=.03, deep=0.0):
    """The core behind the stones: joints of the side of the stairs, the start, the far side and the end. holes: (xa, xb, za, zb) for niches.
    deep: so far the core lies behind the feet of the stones. At 0 they fall into one plane when the game simplifies the wall for afar, and flicker."""
    f = y + deep
    X = np.linspace(0, L, 4); [b.quad((u, f, l), (v, f, l), (v, f, t), (u, f, t), joint, .5) for p, q in zip(X[:-1], X[1:]) for u, v, l, t in around((p, q, DOWN, z1), holes, .001)]; b.quad((0, -y, DOWN), (0, f, DOWN), (0, f, z1), (0, -y, z1), back, .5); b.quad((L - .03, f, DOWN), (L - .03, -y, DOWN), (L - .03, -y, z1), (L - .03, f, z1), joint, .5); b.quad((L - end, -y, DOWN), (0, -y, DOWN), (0, -y, z1), (L - end, -y, z1), back, .5); b.quad((0, -y, DOWN), (L - end, -y, DOWN), (L - end, f, DOWN), (0, f, DOWN), back, .5); b.quad((0.02, -.72, -.020), (L - .02, -.72, -.020), (L - .02, .72, -.020), (0.02, .72, -.020), joint, .5)


def finish(b, L, surf='concrete', **kw):
    P.backs(b, ('sw_fern', 'sw_ivy*', 'sw_val', 'sw_pink', 'sw_white', 'sw_yellow', 'sw_bell', 'caper_*', 'petal*'), .001)      # leaves: seen from below, from the stairs and in the mirror
    b.anim = [(0.0, 0.0, 0.0)] * len(b.anim); b.mats = [KB.as_(m, f'{m.name}_{int(L)}') if m.name.startswith('sw_') else m for m in b.mats]; b.extras = dict(kind='wall', top=[[0.0, 0.0], [float(L), 0.0]], surf=surf, half=0.75, body=5.0, **kw); return b


# ---------------------------------------------------------------------------------------------------- old Istanbul (day and night)
OLDSTONE = ('#8f8674', '#a39a86', '#7c7363', '#b1a791', '#8a7a66', '#988f80', '#756f66', '#a58f74')


def end_wall(b, L, rows, mat, y=0.66, **kw):
    """Stones of the end that looks down the street, beside the corner stones."""
    with b.at(x=L - .03, rot=90): rubble(b, rows, lambda i: -.03 if i % 2 else -.29, lambda i: y - .02, 0.0, mat, split=.3, **kw)


def bricks(b, x0, x1, z0, z1, y, m, h=.062, w=.235, o=.035):
    """A hole that was mended with thin old bricks, laid one by one."""
    z, i = z0, 0
    while z + h <= z1 + .005:
        x = x0 - (w * .5 if i % 2 else 0) + b.r.random() * .02
        while x < x1 - .03:
            a, c = max(x, x0 - .05 * b.r.random()), min(x + w - .014, x1 + .05 * b.r.random())
            if c - a > .05: b.box(a, c, y - o - .012 * b.r.random(), y, z, z + h - .014, m, 'b')
            x += w
        z += h; i += 1


def istanbul(name, L, seed):
    nine = L > 7; b = B(name, seed); g = G(); wet = [(5.05, -.62, .20, 3.0), (7.95, -.25, .22, 1.4), (2.95, -.25, .10, .8)] if nine else [(3.95, -.25, .16, 1.7), (.55, -.25, .10, .9)]; rs = [(2.62, -.56, .07, .9)] if nine else [(1.62, -.46, .07, .7), (4.62, -.95, .10, 1.1)]
    m = quarry('sw_stone', OLDSTONE, 3, .42, .30, wet, rs, bed=.5, warm=.25, dark=.15); top = quarry('sw_cap', ('#8e8778', '#a49c8a', '#7f786a', '#988d78', '#aba28f', '#8b8577'), 4, .36, .50, cracks=(6.35,) if nine else (3.62,), tool=.8, vary=.30, warm=.3); cap = over(top, 'sw_capp', arrows((1.10, 1.95, 2.80) if nine else (.95, 1.75, 2.55), x1=L)); jm = bed('sw_mortar', '#a59780', 2, .45); back = S.stone('sw_back', 'rubble', OLDSTONE[:4], size=.32, seed=5, moss=.3); bk = KB.clay('sw_brick', '#966c59', '#6b4a3e', .6)
    rows = rows_(b.r, FOOT, -.19, (.25, .35)); body(b, L, jm, back); wq = quoins(b, rows, L, -.66, 1, m); wa = quoins(b, rows[:5], 0, -.66, -1, m, (.30, .52)); kw = dict(hide=lowest); x0, x1 = (lambda i: wa[i] if i < 5 else 0), (lambda i: L - wq[i])
    if nine:
        hole = (3.42, 4.32, -1.28, -.62); rubble(b, rows, x0, x1, -.66, m, holes=[hole, (4.90, 5.20, -.80, -.55)], **kw); bricks(b, *hole, -.66, bk)
        caps(b, [0, .98, 1.86, 2.95, 3.80, 4.92, 5.78, 6.92, 7.86, 9.0], cap, two=(3, 6), chips={1: (1,), 5: (0,), 7: (1,)}); cramps(b, (4.92, 7.86), g)
        ring(b, 2.62, -.50, -.72, g); spout(b, 5.05, -.64, -.66, m, g); shelf(b, 6.35, 7.25, -1.12, -.70, m); ivy(b, 8.30)
        [KB.fern(b, x, -.715, z, None, g.fern, 7, l) for x, z, l in ((1.12, -.30, .24), (5.32, -.86, .30), (2.72, -1.45, .27), (4.55, -1.62, .26), (7.62, -2.3, .30))]; cushion(b, 1.88, -.235, -.74, 1.05, 'pink', 6); cushion(b, 6.42, -1.09, -.79, .95, 'white', 6); cushion(b, 3.28, -.80, -.72, .75)
        [weeds(b, x - .015, x + .015, y, -.02, g, n) for x, y, n in ((.98, .64, 9), (1.86, -.66, 5), (3.80, .62, 8), (5.78, -.62, 6), (6.92, .60, 9))]; ties = ((6.80, -2.15),)
    else:
        xa, xb = 2.02, 3.32; rubble(b, rows, x0, x1, -.66, m, holes=[(xa - .16, xb + .16, -1.75, -.62)], **kw); KB.brick_arch(b, xa, xb, -1.18, .34, -.665, bk, .20, 13, .045, .5, jm); A_ = arch_pts(xa, xb, -1.18, .34, 13); b.face([(xa, -.672, -2.6), (xb, -.672, -2.6)] + [(p[0], -.672, p[1]) for p in A_[::-1]], KB.oldbrick('sw_fill', seed=5, lime=.5))
        caps(b, [0, 1.16, 2.02, 3.10, 4.06, 4.96, 6.0], cap, two=(1, 4), chips={2: (0,), 4: (1,)}); cramps(b, (3.10,), g, (.36, -.42))
        ring(b, 1.62, -.40, -.72, g, .10); ivy(b, 5.24, long=1.85, k=.88); [KB.fern(b, x, -.715, z, None, g.fern, 7, l) for x, z, l in ((.62, -.60, .25), (3.62, -.95, .30), (4.10, -1.75, .27))]; cushion(b, 2.04, -.235, -.74, 1.05, 'white', 6); cushion(b, 3.95, -.30, -.74, .9, 'pink')
        [weeds(b, x - .015, x + .015, y, -.02, g, n) for x, y, n in ((1.16, .62, 9), (2.02, -.66, 5), (4.06, .60, 8), (4.96, -.64, 6))]; ties = ((4.62, -.82),)
    for x, z in ties:
        with b.at(y=-.725): KB.tie(b, x, z, g.iron, .24, 9)
    end_wall(b, L, rows, m)
    if P.night(): [bulkhead(b, x, -.66, z, g) for x, z in (((.62, -.92), (4.62, -2.05), (7.35, -2.62)) if nine else ((.48, -1.0), (4.05, -2.2)))]
    return finish(b, L)


def bulkhead(b, x, y, z, g, power=3.2):
    """Round lamp in an iron cage that lights the wall and the steps beside it."""
    m = P.lampglass('sw_lamp', '#ffcf94', 5.0)
    with b.at(x=x, y=y, z=z, rx=90): turn(b, [(.135, 0), (.135, .045), (.105, .060)], g.iron, 14); turn(b, [(.100, .055), (.092, .10), (.055, .135), (0, .145)], m, 12)
    for a in (0, 90): b.tube([(x + .115 * math.cos(math.radians(a)) * k, y - .06 - .10 * math.sqrt(max(0, 1 - k * k)), z + .115 * math.sin(math.radians(a)) * k) for k in np.linspace(-1, 1, 9)], .008, g.iron, 4)
    b.light(x, y - .22, z, '#ffc98a', power, .05)


# ---------------------------------------------------------------------------------------------------- Mardin: cut limestone
def blocks(b, rows, x0, x1, y, mat, d=(.014, .024), k=.020, wide=(.36, .82), hide=None, holes=(), gap=.008):
    """Ashlar: cut stones of one height in every course, joints as thin as a knife, hardly two of one length."""
    r = b.r
    for i, (za, zb) in enumerate(rows):
        x, e = x0(i), x1(i)
        while x < e - .02:
            w = wide[0] + (wide[1] - wide[0]) * r.random(); w = e - x if e - x - w < wide[0] * .8 else w
            if not hide or zb > hide(x + w / 2):
                for q in around((x, x + w, za, zb), holes): pillow(b, outline(r, *q, gap=gap, jit=.002, cut=.22, size=.10), y, d[0] + (d[1] - d[0]) * r.random(), min(k, .3 * (q[1] - q[0])), mat)
            x += w


def moulding(b, L, z, prof, mat, y=-.66):
    """Band along the side of the stairs that also turns round the end. prof: (outwards, up) from bottom to top."""
    for (o0, h0), (o1, h1) in zip(prof[:-1], prof[1:]): b.quad((0, y - o0, z + h0), (L + o0, y - o0, z + h0), (L + o1, y - o1, z + h1), (0, y - o1, z + h1), mat, .5); b.quad((L + o0, y - o0, z + h0), (L + o0, -y, z + h0), (L + o1, -y, z + h1), (L + o1, y - o1, z + h1), mat, .5)


def mardin(name, L, seed):
    import kit_mardin_parts as MP
    nine = L > 7; b = B(name, seed); g = G(); wet = [(4.55, -.74, .15, 2.6), (7.35, -.45, .16, 1.6)] if nine else [(5.02, -.45, .15, 1.6)]; rs = [(3.72, -.78, .05, .7)] if nine else [(3.45, -.78, .05, .7)]
    m = quarry('sw_stone', MP.HONEY, 3, .10, .10, wet, rs, tool=.5, vary=.26, skin='#b09067', warm=.45); m2 = quarry('sw_trim', MP.PALE, 6, .06, .06, vary=.14, skin='#b09067', warm=.3); top = quarry('sw_cap', ('#cfbd97', '#dccca9', '#c2ae86', '#d5c39c', '#bca780'), 4, .10, .16, cracks=(6.70,) if nine else (3.35,), tool=.6, vary=.24, warm=.55); cap = over(top, 'sw_capp', arrows((1.10, 1.95, 2.80) if nine else (.95, 1.75, 2.55), '#b5361f', .50, x1=L, rub=.22)); jm = bed('sw_mortar', '#b39c74', 2, .05); back = S.stone('sw_back', 'ashlar', MP.HONEY[:4], size=.6, course=.29, seed=5); carve = MP.carved('sw_carved', 'braid', .15, .024, 5, .35, MP.PALE, tint=0.0)
    rows = [(-.43 - .29 * (i + 1), -.43 - .29 * i) for i in range(10)]; body(b, L, jm, back, holes=[(5.45, 6.35, -1.98, -.74)] if nine else (), deep=.06); wq = quoins(b, rows, L, -.66, 1, m, (.36, .66), .024, (.66, .38), .010); kw = dict(hide=lowest); x1 = lambda i: L - wq[i]
    # a carved band under the cap stones
    for u, v in ((0, L / 3), (L / 3, L * 2 / 3), (L * 2 / 3, L)): b.face(((u, -.685, -.385), (v, -.685, -.385), (v, -.685, -.235), (u, -.685, -.235)), carve, ((u, 0), (v, 0), (v, 1), (u, 1)), 0.0)
    b.face(((L + .025, -.685, -.385), (L + .025, .66, -.385), (L + .025, .66, -.235), (L + .025, -.685, -.235)), carve, ((0, 0), (1.345, 0), (1.345, 1), (0, 1)), 0.0); b.face(((L, -.685, -.385), (L + .025, -.685, -.385), (L + .025, -.685, -.235), (L, -.685, -.235)), carve, ((L, 0), (L + .025, 0), (L + .025, 1), (L, 1)), 0.0); b.quad((L - .03, -.73, -.176), (L + .07, -.73, -.176), (L + .07, .66, -.176), (L - .03, .66, -.176), m2, .5); moulding(b, L, -.445, [(.0, 0), (.040, .022), (.040, .046), (.025, .060)], m2); moulding(b, L, -.235, [(.025, 0), (.050, .018), (.070, .040), (.070, .060)], m2)
    if nine:
        xa, xb = 5.45, 6.35; niche = (xa - .16, xb + .16, -1.98, -.72); blocks(b, rows, lambda i: 0, x1, -.66, m, holes=[niche, (4.42, 4.68, -.86, -.62)], **kw); dove(b, xa, xb, -1.98, -1.18, .45, m, m2, g)
        caps(b, [0, 1.06, 2.18, 3.10, 4.22, 5.20, 6.28, 7.18, 8.12, 9.0], cap, two=(4,), chips={3: (1,), 7: (0,)}, r=.022, corner=.022); cramps(b, (3.10, 6.28), g)
        ring(b, 3.72, -.72, -.70, g); spout(b, 4.55, -.76, -.66, m2, g, .26); MP.caper(b, 2.75, -.50, .80, 3, -.70); MP.caper(b, 7.70, -.95, .95, 8, -.70); [KB.fern(b, x, -.68, z, None, g.fern, 6, l) for x, z, l in ((4.86, -1.05, .24),)]; [weeds(b, x - .012, x + .012, y, -.012, g, n, .14) for x, y, n in ((1.06, .66, 6), (4.22, .62, 6), (5.20, -.66, 5), (8.12, .60, 7))]
    else:
        xa, xb = 1.98, 2.88; niche = (xa - .16, xb + .16, -1.98, -.72); blocks(b, rows, lambda i: 0, x1, -.66, m, holes=[(3.86, 4.44, -1.30, -.72)], **kw); star(b, 4.15, -1.01, .29, m2, MP)
        caps(b, [0, .92, 1.98, 3.02, 3.90, 5.02, 6.0], cap, two=(3,), chips={1: (1,), 5: (0,)}, r=.022, corner=.022); cramps(b, (1.98,), g); ring(b, 3.45, -.72, -.70, g); MP.caper(b, 2.60, -.90, .90, 5, -.70); [weeds(b, x - .012, x + .012, y, -.012, g, n, .14) for x, y, n in ((.92, .62, 6), (3.02, -.66, 5), (5.02, .60, 6))]
    end_wall_cut(b, L, rows, m); return finish(b, L)


def end_wall_cut(b, L, rows, mat):
    with b.at(x=L - .02, rot=90): blocks(b, rows, lambda i: -.01 if i % 2 else -.27, lambda i: .66, 0.0, mat)


def dove(b, xa, xb, z0, zs, rise, m, m2, g):
    """Pointed niche with holes for pigeons, one of them at home."""
    import kit_mardin_parts as MP
    y = -.66; p = MP.pointed_arch(xa, xb, zs, rise, 10); o = MP.pointed_arch(xa - .15, xb + .15, zs, rise + .17, 10); e = y + .30; f = lambda q, v: (q[0], v, q[1]); sid = b._sid()
    for i in range(len(p) - 1): rn = .1 + .08 * i; b.face((f(p[i], y - .05), f(p[i + 1], y - .05), f(o[i + 1], y - .05), f(o[i], y - .05)), m2, None, rn); b.face((f(o[i], y - .05), f(o[i + 1], y - .05), f(o[i + 1], y), f(o[i], y)), m2, None, rn); b.face((f(p[i], e), f(p[i + 1], e), f(p[i + 1], y - .05), f(p[i], y - .05)), m, None, .4, False, sid)
    [rbox(b, u, u + .15, y - .05, y + .04, z0, zs, m2, .008, 'b') for u in (xa - .15, xb)]; b.quad((xa, y - .05, z0), (xa, e, z0), (xa, e, zs), (xa, y - .05, zs), m); b.quad((xb, e, z0), (xb, y - .05, z0), (xb, y - .05, zs), (xb, e, zs), m); b.face([(xa, e, z0), (xb, e, z0)] + [f(q, e) for q in p[::-1]], m, None, .3); [b.face([f(p[i], y), f(p[i + 1], y), (p[i + 1][0], y, -.74), (p[i][0], y, -.74)], m, None, .5) for i in range(len(p) - 1)]; rbox(b, xa - .2, xb + .2, y - .11, e, z0 - .10, z0, m2, .012, 'b')
    for x, z in ((xa + .25, zs - .42), (xb - .25, zs - .42), ((xa + xb) / 2, zs + .02)): b.face([(x - .075, e - .002, z), (x + .075, e - .002, z), (x + .075, e - .002, z + .13), (x, e - .002, z + .21), (x - .075, e - .002, z + .13)], g.dark); rbox(b, x - .11, x + .11, e - .09, e, z - .035, z, m2, .008, 'b')
    MP.pigeon(b, xb - .27, e - .10, zs - .42, -70, .85); MP.pigeon(b, xa + .22, y - .02, z0, 200, .9, False)


def star(b, x, z, r, m, MP):
    """Carved panel of an eight-pointed star in a moulded frame."""
    y = -.66; c = MP.carved('sw_star', 'star', 2 * r - .10, .034, 7, .35, MP.PALE, tint=0.0); q = r - .05; b.face(((x - q, y - .015, z - q), (x + q, y - .015, z - q), (x + q, y - .015, z + q), (x - q, y - .015, z + q)), c, ((0, 0), (2 * q, 0), (2 * q, 1), (0, 1)), 0.0)
    for a, e, l, t in ((x - r, x + r, z + r - .06, z + r), (x - r, x + r, z - r, z - r + .06), (x - r, x - r + .06, z - r, z + r), (x + r - .06, x + r, z - r, z + r)): rbox(b, a, e, y - .045, y + .01, l, t, m, .012, 'b')


# ---------------------------------------------------------------------------------------------------- harbour: concrete, steel, warning paint
def castin(name, seed=0, color='#a9a69d', boards=0.0, broom=0.0, wet=(), rust=(), spall=(), slabs=(), puddle=(), repair=()):
    """Harbour concrete. boards: marks of the formwork, broom: brushed riding surface, spall: (x, y or z, radius) with bare gravel and rusty
    iron, slabs: x of the joints, repair: (x, y, w, d) patches of darker mortar."""
    base = C(color)

    def f(q):
        s = seed * 13 + 7; up = np.clip(q.NG[:, 2], 0, 1); big = q.fbm(.55, 4, .6, s); mid = q.fbm(2.6, 5, .62, s + 1); fine = q.fbm(48, 3, .62, s + 2); f0, _, ag, _ = cells(q.P, .016, .95, s + 3); c = sc(mix(base * .80, base * 1.12, step(big, .28, .72)), (.80 + .40 * mid) * (.88 + .24 * fine) * (.95 + .10 * ag)); h = mid * .003 + fine * .0014
        if boards: k = np.floor(q.z / boards); fr = q.z / boards - k; r = rand(k, np.floor(q.x / 2.6 + rand(k, seed=s) * 3), seed=s); g_ = fbm(np.column_stack([q.x * 1.6, q.z * 40, r * 30]).astype(np.float32), 1, 3, .6, s + 4); e = step(np.minimum(fr, 1 - fr) * boards, .000, .006); c = sc(c, (.88 + .22 * r) * (.93 + .14 * g_) * (.72 + .28 * e)); h = h + r * .004 + g_ * .0016 + e * .004
        if broom: t = np.sin(q.x * 2 * math.pi / .012 + q.fbm(3, 3, .6, s + 5) * 6) * up; h = h + broom * t * .0010; c = sc(c, 1 + .035 * broom * t)
        f1, _, r1, _ = cells(q.P, .07, .95, s + 6); hole = step(f1, .008 * r1, .003 * r1) * (r1 > .5) * (1 - up); c = sc(c, 1 - .55 * hole); h = h - .004 * hole; w = np.stack([q.fbm(1.3, 5, .62, s + k) for k in (7, 8, 9)], 1) - .5; _, ed, _, _ = cells(q.P * np.array([1, 1, .7], np.float32) + w * .9, 1.7, .9, s + 10); k = step(ed, .008, .002) * step(big, .46, .58); c = sc(c, 1 - .62 * k); h = h - .008 * k
        for x, y, rad in spall:
            yy = np.where(up > .5, q.y, q.z); d = np.hypot(q.x - x, (yy - y) * 1.35) + (q.fbm(7, 5, .65, s + 11) - .5) * rad * 1.1; k = step(d, rad, rad * .93); f2, _, r2, _ = cells(q.P, .030, .9, s + 12); gc = sc(mix(C('#7b7164'), C('#b0a48f'), r2), .55 + .75 * step(f2, .018, .004)); bar = np.minimum(np.abs(yy - y - .35 * rad), np.abs(yy - y + .30 * rad)); b_ = step(bar, .012, .008) * step(d, rad * .75, rad * .6); gc = mix(gc, sc(C('#8a4a26'), .6 + .8 * fine), b_); halo = step(d, rad * 1.5, rad) * (1 - k); c = mix(c, c * C('#c98f62') * 1.1, halo * .5); c = mix(c, gc, k); h = np.where(k > .5, h - .022 + .008 * step(f2, .018, .004) + .014 * b_, h)
        for x, y, W_, D_ in repair: e = np.maximum(np.abs(q.x - x) - W_ / 2, np.abs(q.y - y) - D_ / 2) + (q.fbm(5, 3, .6, s + 13) - .5) * .03; k = step(e, .004, -.004) * up; c = mix(c, sc(np.broadcast_to(C('#77756f'), (q.n, 3)), .75 + .5 * mid), k); c = sc(c, 1 - .45 * step(np.abs(e), .010, .003) * up); h = h + .002 * k
        for x, y, rad in puddle: d = np.hypot((q.x - x) * .7, q.y - y) + (q.fbm(2.2, 4, .6, s + 14) - .5) * rad * 1.2; k = step(d, rad, rad * .6) * up; c = sc(c, 1 - .30 * k); c = sc(c, 1 + .10 * step(np.abs(d - rad), .03, .0) * up)
        a = runs(q, wet, s); c = mix(c, c * np.array((.42, .42, .38), np.float32), a * .75); ru = np.maximum(runs(q, rust, s + 3), step(q.fbm((7, 7, .3), 4, .6, s + 15), .60, .80) * np.exp(-np.minimum(q.up, 9) / .5) * (1 - up) * .5); c = mix(c, c * C('#b8683a') * .95, ru * .8); c, dd = S.weather(q, c, .35, -9, s, '#75695b', '#857d70'); c = c * mix(1.0, C('#6f6658'), step(q.ao, .12, .85) * .45); c = mix(c, base * 1.30, q.edge * .45); return dict(c=c, h=h, paint=0.0, rough=np.full(q.n, .86, np.float32))
    return Mat(name, f, avg=base * .88, rough=.86, spec=.25)


def warning(base, name, L, marks, side=True):
    """Yellow and black bands along both edges of the top and on the face of the slab, worn by tyres and ropes."""
    def fn(q):
        up = q.NG[:, 2] > .6; e = HW - .085 - np.abs(q.y); edge = up * step(e, .150, .144) + (~up) * (q.y < 0) * step(q.z, -.245, -.238) * (q.NG[:, 1] < -.5) * side; t = np.where(up, q.x - np.abs(q.y), q.x + q.z) / .36; k = edge * (np.floor(t) % 2 > 0); return [(edge, '#d9a021', .46), (k, '#232425', .44)] + marks(q)
    return over(base, name, fn)


def liman(name, L, seed):
    import kit_liman as KL
    nine = L > 7; b = B(name, seed); g = G(); J = [0, 2.25, 4.5, 6.75, 9.0] if nine else [0, 1.95, 4.0, 6.0]; wet = [(5.55, -.78, .16, 3.0)] if nine else [(4.72, -.78, .15, 2.4)]; rs = [(4.05, -.70, .06, 1.0), (7.3, -1.0, .12, 1.4)] if nine else [(2.35, -.70, .06, 1.0), (4.95, -.5, .10, 1.3)]
    m = castin('sw_cast', 3, '#a5a299', .145, wet=wet, rust=rs, spall=((3.35, -1.22, .23),) if nine else ((4.55, -1.70, .20),)); pil = castin('sw_pil', 4, '#afaca3'); top = castin('sw_cap', 5, '#84827a', 0, 1.0, spall=((6.05, -.44, .11),) if nine else ((3.10, .40, .10),), puddle=((5.35, .10, .34),) if nine else ((4.7, -.05, .30),), repair=((3.95, .12, .52, .38),) if nine else ((3.5, -.12, .42, .44),)); cap = warning(top, 'sw_capp', L, arrows((1.15, 2.00, 2.85) if nine else (1.0, 1.8, 2.6), '#dc8c10', .62, .40, x1=L, rub=.42)); steel = S.metal('sw_angle', '#6d7276', .55, 6, gloss=.42, bare=True); back = S.concrete('sw_back', '#8f8c84', .15, seed=3); tar = S.flat('sw_tar', '#2a2927', .9)
    y = -.66; body(b, L, tar, back, y + .02, end=0); r = b.r
    for i, (u, v) in enumerate(zip(J[:-1], J[1:])):                              # bays: a sunk panel with the marks of the boards between ribs
        a, c = u + (.0 if i == 0 else .13), v - .13; X = np.linspace(a, c, 4); [b.quad((p, y, DOWN), (q_, y, DOWN), (q_, y, -.26), (p, y, -.26), m, .5) for p, q_ in zip(X[:-1], X[1:])]
        for x in np.linspace(a + .30, c - .30, 3):
            for z in (-.72, -1.82, -2.92): z > lowest(x) - .1 and turn_y(b, x, y, z, .030, -.012, g.dark, 8)
        x0, x1 = (v - .13, v + .13) if i < len(J) - 2 else (v - .26, v); P_ = [(x0 - .045, y), (x0, y - .06), (x1, y - .06), (x1 + (.045 if i < len(J) - 2 else 0), y)]; [b.quad((*p, DOWN), (*q_, DOWN), (*q_, -.255), (*p, -.255), pil, .3 + .1 * i) for p, q_ in zip(P_[:-1], P_[1:])]
        if i < len(J) - 2: b.box(v - .008, v + .008, y - .0615, y - .055, DOWN, -.255, tar, 'bu')
    b.quad((L, y - .06, DOWN), (L, .66, DOWN), (L, .66, -.255), (L, y - .06, -.255), pil, .7)
    for u, v in zip(J[:-1], J[1:]): slab(b, plan(r, u, v, -HW + .012, HW - .012, .022, wob=0, corner=.012), -.255, 0, .014, cap)
    for s_ in (-1, 1):                                                          # steel angle that protects the edges, in lengths, with welded joints
        for u, v in zip(J[:-1], J[1:]):
            e0, e1 = u + .014, v - .014; p = [(HW - .075, .003), (HW + .004, .003), (HW + .010, -.004), (HW + .010, -.095), (HW, -.095)] if s_ > 0 else [(-HW, -.095), (-HW - .010, -.095), (-HW - .010, -.004), (-HW - .004, .003), (-HW + .075, .003)]
            for k_ in range(4): (y0, z0), (y1, z1) = p[k_], p[k_ + 1]; b.face(((e0, y1, z1), (e0, y0, z0), (e1, y0, z0), (e1, y1, z1)), steel, None, .5)
            [turn_at_top(b, x, s_ * (HW - .042), .003, .013, steel) for x in np.arange(e0 + .18, e1, .62)]
    tyre = KL.treadrubber(); chain = g.iron
    for x, z, R_ in (((3.05, -.98, .33), (7.35, -1.55, .36)) if nine else ((1.95 + .95, -1.25, .33),)): KL.tyre(b, x, y - .11, z, R_, .20, tyre); [b.tube([(x + k_ * .02, y - .115, z + R_ * .55), (x + k_ * .10, y - .06, -.42), (x + k_ * .11, y - .005, -.34)], .014, chain, 5) for k_ in (-1, 1)]
    xl = 6.05 if nine else 3.55                                                 # iron rungs up to the top
    for z in np.arange(-.42, DOWN, -.32): z > lowest(xl) - .3 and b.tube([(xl - .19, y + .01, z), (xl - .19, y - .12, z - .01), (xl + .19, y - .12, z - .01), (xl + .19, y + .01, z)], .014, g.iron, 6)
    xs = 4.05 if nine else 2.35; ring(b, xs, -.60, y, g, .13, .020); xd = 5.55 if nine else 4.72
    with b.at(x=xd, y=y, z=-.70, rx=94): turn(b, [(.075, 0), (.075, .15), (.060, .15), (.058, .02)], S.metal('sw_pipe', '#7b7f80', .8, 8, gloss=.5), 12); b.lathe([(.058, .03), (0, .03)], g.dark, 10)
    [weeds(b, x - .01, x + .01, yy, -.02, g, n, .15) for x, yy, n in ((J[1], .60, 9), (J[2], -.70, 7), (J[2], .66, 6))]; sprig(b, J[1] + .05, -.36, y - .06, g, 14, .8, S.leaf('sw_yellow', '#d9b02c', '#f0d357', 4, dead=0), .30); sprig(b, L - .5, -1.35, y, g, 12, .8); return finish(b, L)


def turn_at_top(b, x, y, z, r, m):
    with b.at(x=x, y=y, z=z): turn(b, [(r, 0), (r * .7, .002), (0, .0025)], m, 6)


# ---------------------------------------------------------------------------------------------------- mountains: dry stone and planks
def uludag(name, L, seed):
    nine = L > 7; b = B(name, seed); g = G(); r = b.r; wet = [(4.85, -.3, .22, 2.6)] if nine else [(3.4, -.3, .2, 2.0)]
    m = quarry('sw_stone', ('#8b8d86', '#74776f', '#a2a297', '#7f7a6c', '#918c7e', '#68706a', '#aaa79a'), 3, .95, .75, wet, bed=1.0, vary=.38, skin='#8b8a78'); earth_ = bed('sw_earth', '#43392c', 2, 1.1, 2.0); back = S.stone('sw_back', 'rubble', ('#8b8d86', '#74776f', '#a2a297'), size=.3, seed=5, moss=.6)
    wd = P.timber('sw_plank', '#a07a50', .62, 5, wear=.4, knots=1.0); deck = over(wd, 'sw_deck', arrows((1.10, 1.95, 2.80) if nine else (.95, 1.75, 2.55), CREAM, .60, x1=L, rub=.40)); bark = S.wood('sw_log', '#7d6448', 'u', 0, .7, 6); endg = P.timber('sw_end', '#b28a5c', .5, 8)
    rows, z = [], -.20
    while z > FOOT: h = .13 + .14 * r.random() + .04 * (-z); rows.append((z - h, z)); z -= h
    body(b, L, earth_, back, -.60, -.045); wq = []
    for i, (za, zb) in enumerate(rows): W_ = (.44, .74)[i % 2] + .1 * r.random(); D = (.70, .46)[i % 2]; wq.append(W_); pr = .05 + .05 * r.random(); rbox(b, L - W_, L + .02 * r.random(), -.62 - pr, -.62 + D, za + .008, zb - .008, m, .022, 'b')
    rubble(b, rows, lambda i: 0, lambda i: L - wq[i], -.61, m, (.045, .115), (.030, .050), (1.7, 4.4), .16, lowest, gap=.022, jit=.022, cut=.75, size=.28)
    with b.at(x=L - .03, rot=90): rubble(b, rows, lambda i: .10 if i % 2 == 0 else -.14, lambda i: .60, 0.0, m, (.02, .06), (.030, .045), (1.7, 4.0), .1, gap=.022, jit=.02, cut=.7)
    x, n = 0.0, 0                                                               # planks across, on two logs that lie in the wall
    while x < L - .01:
        w = .155 + .055 * r.random(); w = L - x if L - x - w < .13 else w; o0, o1 = -.74 - .055 * r.random(), .74 + .05 * r.random(); z = -.004 * r.random() if n % 5 == 3 else 0.0; rbox(b, x + .004, x + w - .005, o0, o1, z - .050, z, deck, .010, 'b', 'y', None, endg)
        for yy in (-.55, .55): b.r.random() < .92 and nail(b, x + w * (.35 + .3 * r.random()), yy + .02 * r.normal(), z, g.iron)
        x += w; n += 1
    for yy in (-.63, .63): b.tube([(-.05, yy, -.125), (L * .33, yy - .008, -.122), (L * .66, yy + .008, -.126), (L + .16, yy, -.124)], [.080, .074, .078, .072], bark, 9)
    for yy in (-.63, .63):
        with b.at(x=L + .16, y=yy, z=-.124, ry=90): turn(b, [(.072, 0), (0, .006)], endg, 10)
    steps_ = ((3.05, -.98), (3.62, -1.30), (4.19, -1.62)) if nine else ((2.55, -.90), (3.10, -1.22)); [rbox(b, x_, x_ + .46 + .1 * r.random(), -.86 - .04 * r.random(), -.55, z_ - .11, z_, m, .025, 'b') for x_, z_ in steps_]            # stones that stick out: the old way over the wall
    mossy = KB.hedge('sw_moss', '#4a6428', '#8aa046', 4, .035); [b.blob(x_, y_, z_, a, .05, .045, mossy, i, .35, 8, 4) for i, (x_, y_, z_, a) in enumerate(((.55, -.70, -.21, .20), (2.35, -.72, -.22, .26), (5.15, -.72, -.22, .30), (6.7, -.71, -.60, .16)) if nine else ((.65, -.70, -.21, .20), (3.9, -.72, -.22, .28)))]
    [KB.fern(b, x_, -.68, z_, None, g.fern, 8, l) for x_, z_, l in (((.95, -.42, .32), (2.62, -.75, .30), (4.85, -.50, .36), (6.05, -1.25, .34), (7.75, -.62, .32), (7.10, -2.2, .34)) if nine else ((1.05, -.45, .32), (3.45, -.55, .34), (4.55, -1.1, .33)))]
    blue = S.leaf('sw_bell', '#6a58c0', '#9a8ae0', 4, dead=0); yel = S.leaf('sw_yellow', '#e0b830', '#f5de6a', 4, dead=0); [sprig(b, x_, z_, -.70, g, 16, s_, f_, .45) for x_, z_, s_, f_ in (((1.62, -.30, .95, blue), (5.75, -.42, 1.0, g.white), (8.25, -.30, .9, yel)) if nine else ((1.75, -.30, .95, yel), (4.95, -.35, 1.0, blue)))]
    if nine: KB.creeper(b, [(7.15, -.16, .7), (7.10, -.60, .8), (7.22, -1.05, .5)], g, g.ivy, g.ivyb, .26, 40, .10, y=-.70, thick=.08)
    weeds(b, 0, L, -.70, -.19, g, 46 if nine else 32, .24); weeds(b, 0, L, .74, -.12, g, 26 if nine else 18, .22); ring(b, 2.35 if nine else 1.60, -.40, -.70, g, .10, .015); return finish(b, L, 'wood')


def nail(b, x, y, z, m): b.face([(x + .011 * math.cos(a), y + .011 * math.sin(a), z + .0015) for a in np.linspace(.4, 2 * math.pi + .4, 6)[:-1]], m)


STYLES = dict(balat=istanbul, istanbul=istanbul, mardin=mardin, liman=liman, uludag=uludag)


def wall(name, L, seed): return STYLES[P.Now.look.name if P.Now.look else 'balat'](name, L, seed)
def side_wall_9(name='side_wall_9', seed=901): return wall(name, 9.0, seed)
def side_wall_6(name='side_wall_6', seed=906): return wall(name, 6.0, seed)


PROPS = {'side_wall_9': side_wall_9, 'side_wall_6': side_wall_6}


def eyes(L=9.0):
    """Where the riding camera can be: on the wall, on the stairs beside it, and after the landing looking back."""
    o = [(x, y, z) for x in (-30, -14, -8, -4, 0, 3, 6) for y, z in ((0, 3.4), (-1.2, 2.6), (-2.6, 3.2), (-3.4, 1.4))] + [(x, -2.8, z) for x in (2, 5, 8) for z in (-.6, .8)] + [(L * k, y, z) for k in (.2, .5, .8) for y, z in ((-4, 1.5), (-10, 4), (-15, 5))] + [(L + 5, -1.6, .5), (L + 9, .4, 1.6), (L + 3, -2.6, -1), (-6, 2.0, 3.4), (1, 1.9, 3.2)]; return np.array(o, np.float32)


def weight(d):
    """Room in the picture: most for the riding surface, then the street side below its edge; almost none for the bed under the slabs and for what the stairs, the ground and the
    houses hide: the foot, the start and the far side."""
    c = d.V[d.tri].mean(1); n = d.fn; deep = c[:, 2] - lowest(c[:, 0]); big = np.bincount(d.poly, d.area)[d.poly] > 2; w = np.interp(c[:, 2], (-3.5, -1.6, -.3), (.55, .80, 1.0)) * np.interp(deep, (-.9, -.1), (.25, 1.0)); w = np.where(c[:, 2] > -.06, 1.40, w); w = np.where((n[:, 2] > .7) & (c[:, 2] > -.03), 1.6, w)
    w = np.where((c[:, 1] > .5) & (n[:, 1] > .5), .14, w); w = np.where((n[:, 1] > .5) & big, np.minimum(w, .10), w); w = np.where((n[:, 2] > .7) & big & (c[:, 2] < -.012), .12, w); w = np.where((n[:, 0] < -.8) & (c[:, 0] < .1), np.where(c[:, 2] > -.25, .4, .10), w); w = np.where((n[:, 0] > .8) & (c[:, 0] > 5.8), w * .7, w); w = np.where((c[:, 2] < -.10) & big, w * .55, w)
    return w * np.array([1.5 if hasattr(m, 'cut_') else 1. for m in d.mats])[d.mat]          # (single leaves need a finer picture than stones)
