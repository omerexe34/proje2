"""Second lines beside the flights of stairs: massive walls that one rides on. side_wall_9 and side_wall_6 stand on the LEFT of the riding line,
their top begins level with the top of the stairs and runs on level while the stairs go down on the right.

Origin: left start of the riding line, z = 0 is the top. The wall is 1.5 m wide (y -0.75 … +0.75) and goes 5 m down; y < 0 is the side of the
stairs. The same names look different in every light: rubble of old Istanbul, honey limestone in Mardin, concrete in the harbour, dry stone
with a plank path in the mountains."""
import math
import numpy as np
import kit_balat as KB
import kit_street_parts as P
import surf as S
from kit_street_parts import C, Mat, mix, rand, rbox, sat, sc, step, turn
from kit_street_race import CREAM, RED, over, tyres
from noise import cells, fbm
from shape import B, arch_pts

HW, DOWN = 0.75, -5.0                                                            # half the width, how far the body goes down


def lowest(x): return -0.75 - 0.50 * x                                           # nothing below this line is ever seen: the stairs are above it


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
            a = (r2 - 0.5) * 1.6 + 0.8; u, v = q.u * np.cos(a) + q.v * np.sin(a), q.v * np.cos(a) - q.u * np.sin(a); t = np.sin(v * 2 * math.pi / 0.030 + (q.fbm(5, 2, 0.5, s + 6) - 0.5) * 5) * step(q.fbm(9, 3, 0.6, s + 7), 0.34, 0.58); h = h + tool * t * 0.0016; c = sc(c, 1 + 0.07 * tool * t)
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


def arrows(xs, color=CREAM, wear=0.58, half=0.47, t=0.105, x1=9.0, start=None, rub=0.30):
    """Race marking for over(): a row of chevrons in the riding direction, and the rubber that many tyres have left."""
    def fn(q):
        up = (q.NG[:, 2] > 0.6).astype(np.float32); o = []
        if start: o += [(step(np.abs(q.x - 0.30), 0.075, 0.069) * up * step(np.abs(q.y), 0.66, 0.65), start, 0.52)]
        for i, x in enumerate(xs): a = q.x - x + np.abs(q.y) * 0.72; o.append((step(np.abs(a), t, t - 0.008) * step(np.abs(q.y), half, half - 0.008) * up, color, wear + 0.05 * i))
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
                if hide and t < hide((a + c) / 2) - 0.1: continue
                if any(a < q[1] - .03 and c > q[0] + .03 and l < q[3] - .03 and t > q[2] + .03 for q in holes): continue
                pillow(b, outline(r, a, c, l, t, **kw), y, d[0] + (d[1] - d[0]) * r.random(), k[0] + (k[1] - k[0]) * r.random(), mat)
            x += w


def quoins(b, rows, x, y, side, mat, w=(.34, .62), proud=0.055, dep=(.62, .36), r=0.02):
    """Corner stones, long and short in turn. side: +1 right end (x is the end face), → width in each course"""
    o = []
    for i, (za, zb) in enumerate(rows): W_ = w[1 - i % 2] + 0.05 * b.r.random(); D = dep[1 - i % 2]; a, c = (x - W_, x) if side > 0 else (x, x + W_); rbox(b, a + .006, c - (.006 if side < 0 else 0), y - proud, y + D, za + .006, zb - .006, mat, r, 'b' + ('l' if side > 0 else 'r'), 'x'); o.append(W_)
    return o


def slab(b, p, z0, z1, r, mat, rnd=None):
    """Cap stone: outline p (x, y) counter-clockwise from above, worn round edges."""
    rn = float(b.r.random()) if rnd is None else rnd; sid = b._sid(); n = len(p); R = [(p, z0), (p, z1 - r), (inset(p, r * .30), z1 - r * .32), (inset(p, r), z1)]
    for (A, za), (D, zb) in zip(R[:-1], R[1:]):
        for i in range(n): j = (i + 1) % n; b.face(((*A[i], za), (*A[j], za), (*D[j], zb), (*D[i], zb)), mat, None, rn, False, sid)
    b.face([(*q, z1) for q in R[-1][0]], mat, None, rn, False, sid)


def plan(r, x0, x1, y0, y1, gap=0.016, skew=(0, 0), wob=0.012, corner=0.035, chips=()):
    """Outline of a cap stone seen from above: straight cuts that are never quite straight, corners knocked off (chips: the badly broken ones)."""
    g = gap / 2; K = [(x0 + g + skew[0], y0), (x1 - g + skew[1], y0), (x1 - g - skew[1], y1), (x0 + g - skew[0], y1)]; o = []
    for i in range(4):
        a, p, c = (np.array(K[j % 4]) for j in (i - 1, i, i + 1)); k = corner * (0.5 + r.random()) * (2.6 if i in chips else 1); L = np.linalg.norm(c - p); m = int(L / 0.42); nn = np.array(((c - p)[1], -(c - p)[0])) / L; o += [p + (a - p) / np.linalg.norm(a - p) * k, p + (c - p) / L * k * (0.7 + .6 * r.random())]
        if m: o += [p + (c - p) * t + nn * wob * (r.random() * 1.6 - 1.2) for t in (np.arange(1, m + 1) + r.random(m) * .5 - .25) / (m + 1)]
    return np.array(o)


def caps(b, cuts, mat, h=0.21, r=0.026, half=HW, two=(), chips={}, gap=0.018, skew=0.022):
    """The riding surface: thick stones lying across the wall. two: numbers of the stones that are made of two pieces; chips: broken corners."""
    q = b.r; sk = [0.0] + [skew * (2 * q.random() - 1) for _ in cuts[1:-1]] + [0.0]
    for i, (x0, x1) in enumerate(zip(cuts[:-1], cuts[1:])):
        y0, y1 = -half - .012 * q.random(), half + .012 * q.random(); hh = h * (0.92 + .16 * q.random()); s = (sk[i], sk[i + 1]); ch = chips.get(i, ())
        if i in two: m = (-0.14, 0.20)[i % 2] + .06 * q.random(); slab(b, plan(q, x0, x1, y0, m - gap / 2, gap, s, chips=ch), -hh, 0, r, mat); slab(b, plan(q, x0, x1, m + gap / 2, y1, gap, s), -hh, 0, r, mat)
        else: slab(b, plan(q, x0, x1, y0, y1, gap, s, chips=ch), -hh, 0, r, mat)


# ---------------------------------------------------------------------------------------------------- iron, plants
class G:
    """Things all walls share."""
    def __init__(g):
        g.iron = KB.plate('sw_iron', '#4a4744', 0.72, 3); g.fern = S.leaf('sw_fern', '#4f7a3a', '#8fae52', 3); g.ivy = S.leaf('sw_ivy', '#3f6a34', '#7d9f4c', 5); g.ivyb = KB.hedge('sw_ivyb', '#33582a', '#6a8f3a', 8, .10); g.grass = S.leaf('sw_grass', '#6f8440', '#b9b56a', 7); g.val = S.leaf('sw_val', '#5f8148', '#9ab56a', 8); g.pink = S.leaf('sw_pink', '#c65a78', '#e59aac', 4, dead=0); g.white = S.leaf('sw_white', '#e9e4d4', '#fbf8ee', 4, dead=0); g.dark = S.flat('sw_dark', '#181512', 0.95, dirt=0)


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
    for i in range(n): x = x0 + (x1 - x0) * (i + .5) / n; b.prism([(y + .03, z - h - .15), (y + .03, z - h), (y - out * .72, z - h), (y - out * .45, z - h - .09), (y - .012, z - h - .15)][::-1], x - .05, x + .05, mat, 'x')


def sprig(b, x, z, y, g, n=16, s=1.0, flower=None, share=0.0, leaf=None):
    """Small cushion of a plant that lives in a joint (valerian, pellitory)."""
    r = b.r; pts = []
    for _ in range(n): a = r.uniform(0, 2 * math.pi); d = math.sqrt(r.random()) * .15 * s; pts.append((x + d * math.cos(a) * 1.25, y - .03 - .07 * s * r.random(), z + d * math.sin(a) + .03 * s))
    b.blob(x, y - .015, z, .11 * s, .055 * s, .085 * s, g.ivyb, int(r.integers(99)), .4, 7, 4)
    with b.moving(wind=.22): KB.leaves(b, pts, leaf or g.val, .085 * s, down=-.1, spread_=.8, flower=flower, share=share)


def weeds(b, x0, x1, y, z, g, n, h=.17):
    """Grass in a joint of the riding surface or along its edge."""
    with b.moving(wind=.2):
        for _ in range(n): x = b.r.uniform(x0, x1); yy = y + b.r.uniform(-.012, .012); q = h * (.45 + .8 * b.r.random()); d, e = b.r.normal(0, .05), b.r.normal(-.02, .05); w = .010 + .006 * b.r.random(); u = np.array([.004, w, 0]); p = np.array([x, yy, z]); b.face((p + u, p - u, p + (d, e, q)), g.grass, ((0, 0), (1, 0), (.5, 1))); b.face((p - u, p + u, p + (d, e, q)), g.grass, ((0, 0), (1, 0), (.5, 1)))


def body(b, L, joint, back, y=-0.66, z1=-0.17):
    """The core behind the stones: joints of the side of the stairs, the start, the far side and the end."""
    X = np.linspace(0, L, 4); [b.quad((p, y, DOWN), (q, y, DOWN), (q, y, z1), (p, y, z1), joint, .5) for p, q in zip(X[:-1], X[1:])]; b.quad((0, -y, DOWN), (0, y, DOWN), (0, y, z1), (0, -y, z1), back, .5); b.quad((L, y, DOWN), (L, -y, DOWN), (L, -y, z1), (L, y, z1), joint, .5); b.quad((L, -y, DOWN), (0, -y, DOWN), (0, -y, z1), (L, -y, z1), back, .5); b.quad((0.02, -.72, -.034), (L - .02, -.72, -.034), (L - .02, .72, -.034), (0.02, .72, -.034), joint, .5)


def finish(b, L, surf='concrete', **kw): b.extras = dict(kind='wall', top=[[0.0, 0.0], [float(L), 0.0]], surf=surf, half=0.75, body=5.0, **kw); return b


# ---------------------------------------------------------------------------------------------------- old Istanbul (day and night)
OLDSTONE = ('#8f8674', '#a39a86', '#7c7363', '#b1a791', '#8a7a66', '#988f80', '#756f66', '#a58f74')


def end_wall(b, L, rows, mat, y=0.66, **kw):
    """Stones of the end that looks down the street, beside the corner stones."""
    with b.at(x=L, rot=90): rubble(b, rows, lambda i: -.02 if i % 2 else -.28, lambda i: y - .02, 0.0, mat, split=.3, **kw)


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
    nine = L > 7; b = B(name, seed); g = G(); wet = [(5.05, -.62, .20, 3.0), (7.95, -.25, .22, 1.4), (2.95, -.25, .10, .8)] if nine else [(3.95, -.25, .16, 1.7), (.55, -.25, .10, .9)]; rs = [(2.05, -.62, .07, .9)] if nine else [(1.32, -.60, .07, .9), (4.62, -.95, .10, 1.1)]
    m = quarry('sw_stone', OLDSTONE, 3, .42, .30, wet, rs, bed=.5, warm=.25, dark=.15); top = quarry('sw_cap', ('#a59e8f', '#b6af9f', '#97907f', '#aba18d', '#beb6a4'), 4, .30, .42, cracks=(6.35,) if nine else (3.62,), tool=.8, vary=.24); cap = over(top, 'sw_capp', arrows((1.02, 1.80, 2.58) if nine else (.92, 1.66, 2.40), x1=L)); jm = bed('sw_mortar', '#a59780', 2, .45); back = S.stone('sw_back', 'rubble', OLDSTONE[:4], size=.32, seed=5, moss=.3); bk = KB.clay('sw_brick', '#a2694f', '#7a4c3c')
    rows = rows_(b.r, DOWN, -.19, (.25, .35)); body(b, L, jm, back); wq = quoins(b, rows, L, -.66, 1, m); wa = quoins(b, rows[:5], 0, -.66, -1, m, (.30, .52)); kw = dict(hide=lowest); x0, x1 = (lambda i: wa[i] if i < 5 else 0), (lambda i: L - wq[i])
    if nine:
        hole = (3.42, 4.32, -1.28, -.62); rubble(b, rows, x0, x1, -.66, m, holes=[hole, (4.90, 5.20, -.80, -.55)], **kw); bricks(b, *hole, -.66, bk)
        caps(b, [0, .98, 1.86, 2.95, 3.80, 4.92, 5.78, 6.92, 7.86, 9.0], cap, two=(3, 6), chips={1: (1,), 5: (0,), 7: (1,)})
        ring(b, 2.05, -.56, -.72, g); spout(b, 5.05, -.64, -.66, m, g); shelf(b, 6.35, 7.25, -1.12, -.70, m); KB.creeper(b, [(8.35, .02, .8), (8.30, -.45, 1.0), (8.42, -1.05, .9), (8.28, -1.65, .45)], g, g.ivy, g.ivyb, .30, 46, .12, y=-.74, thick=.09)
        [KB.fern(b, x, -.715, z, None, g.fern, 7, l) for x, z, l in ((.86, -.52, .26), (5.32, -.86, .30), (2.72, -1.45, .27), (4.55, -1.62, .26), (7.62, -2.3, .30))]; sprig(b, 2.98, -.235, -.74, g, 18, 1.0, g.pink, .42); sprig(b, 6.95, -1.05, -.80, g, 16, .9, g.white, .30); sprig(b, 1.30, -.98, -.72, g, 10, .7)
        [weeds(b, x - .015, x + .015, y, -.02, g, n) for x, y, n in ((.98, .64, 9), (1.86, -.66, 5), (3.80, .62, 8), (5.78, -.62, 6), (6.92, .60, 9))]; ties = ((6.80, -2.15),)
    else:
        xa, xb = 2.02, 3.32; rubble(b, rows, x0, x1, -.66, m, holes=[(xa - .16, xb + .16, -1.75, -.62)], **kw); KB.brick_arch(b, xa, xb, -1.18, .34, -.665, bk, .20, 13, .045, .5, jm); A_ = arch_pts(xa, xb, -1.18, .34, 13); b.face([(xa, -.672, -2.6), (xb, -.672, -2.6)] + [(p[0], -.672, p[1]) for p in A_[::-1]], KB.oldbrick('sw_fill', seed=5, lime=.5))
        caps(b, [0, 1.16, 2.02, 3.10, 4.06, 4.96, 6.0], cap, two=(1, 4), chips={2: (0,), 4: (1,)})
        ring(b, 1.32, -.55, -.72, g); KB.creeper(b, [(5.25, .02, .7), (5.30, -.40, .9), (5.18, -.9, .5)], g, g.ivy, g.ivyb, .26, 46, .11, y=-.74, thick=.08); [KB.fern(b, x, -.715, z, None, g.fern, 7, l) for x, z, l in ((.62, -.60, .25), (3.62, -.95, .30), (4.10, -1.75, .27))]; sprig(b, 2.04, -.235, -.74, g, 18, 1.0, g.white, .40); sprig(b, 3.95, -.30, -.74, g, 14, .85, g.pink, .35)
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


STYLES = dict(balat=istanbul, istanbul=istanbul)


def wall(name, L, seed): return STYLES[P.Now.look.name if P.Now.look else 'balat'](name, L, seed)
def side_wall_9(name='side_wall_9', seed=901): return wall(name, 9.0, seed)
def side_wall_6(name='side_wall_6', seed=906): return wall(name, 6.0, seed)


PROPS = {'side_wall_9': side_wall_9, 'side_wall_6': side_wall_6}


def eyes(L=9.0):
    """Where the riding camera can be: on the wall, on the stairs beside it, and after the landing looking back."""
    o = [(x, y, z) for x in (-30, -14, -8, -4, 0, 3, 6) for y, z in ((0, 3.4), (-1.2, 2.6), (-2.6, 3.2), (-3.4, 1.4))] + [(x, -2.8, z) for x in (2, 5, 8) for z in (-.6, .8)] + [(L * k, y, z) for k in (.2, .5, .8) for y, z in ((-4, 1.5), (-10, 4), (-15, 5))] + [(L + 5, -1.6, .5), (L + 9, .4, 1.6), (L + 3, -2.6, -1), (-6, 2.0, 3.4), (1, 1.9, 3.2)]; return np.array(o, np.float32)


def weight(d):
    """Room in the picture: most for the riding surface, then the street side below its edge, little for the foot, the start and the far side."""
    c = d.V[d.tri].mean(1); n = d.fn; w = np.interp(c[:, 2], (-4.0, -2.2, -1.1, -.25), (.30, .46, .74, .92)); w = np.where(c[:, 2] > -.06, 1.35, w); w = np.where((n[:, 2] > .7) & (c[:, 2] > -.02), 1.5, w); w = np.where((c[:, 1] > .5) & (n[:, 1] > .5), .32, w); w = np.where((n[:, 0] < -.8) & (c[:, 2] < -.3), .30, w); w = np.where(n[:, 0] > .8, w * .75, w); return np.where((c[:, 2] < -.10) & (np.bincount(d.poly, d.area)[d.poly] > 3), w * .45, w)
