"""Old walls and roofs of the town in real shape: plaster that has fallen off in ragged holes with single bricks behind it, coping stones that lie a little crooked, parapets with piers and
balusters, corrugated sheets that lie on each other one by one with their screws, and plain floors for the sharp pictures of the game (roof_tiles.py). Used by kit_galata.py.
Axes as everywhere in the bakery: x to the right, y into the picture, z up; walls stand in the plane y = 0 and face -y (turn them with b.at)."""
import math
import numpy as np
import surf as S
from surf import C, mix, sat, sc, step
from noise import cells, rand


def toward(b, pts, m, p, uv=None, rnd=None, smooth=0):
    """A face whose visible side looks towards the point p."""
    P = np.asarray(pts, float); n = sum((np.cross(P[i] - P[0], P[i + 1] - P[0]) for i in range(1, len(P) - 1)), np.zeros(3)); b.face(pts, m, uv, rnd, flip=float(n @ (np.asarray(p, float) - P.mean(0))) < 0, smooth=smooth)


# ---------------------------------------------------------------------------------------------------- materials
def underfloor(name, color, seed=0, detail=0.42, rough=0.7, wet=0.0):
    """Floor under the sharp picture of the game: only its mean colour, large stains and the light on it, without joints (they would show through as a second, blurred pattern). wet: puddles."""
    base = C(color)

    def f(q):
        if wet: w = q.fbm(0.62, 4, 0.55, seed + 7); pud = step(w, 0.66 - 0.10 * wet, 0.72 - 0.10 * wet); damp = step(w, 0.46 - 0.10 * wet, 0.70 - 0.10 * wet)
        else: pud = damp = np.zeros(q.n, np.float32)
        big = q.fbm(0.40, 4, 0.6, seed + 2); mid = q.fbm(1.3, 4, 0.6, seed + 3); st = step(q.fbm(0.9, 5, 0.65, seed + 5), 0.55, 0.70); return dict(c=sc(np.tile(np.asarray(base, np.float32), (q.n, 1)), (0.80 + 0.40 * step(big, 0.25, 0.75)) * (0.90 + 0.20 * mid) * (1 - 0.26 * st) * (1 - 0.40 * step(q.ao, 0.25, 0.9)) * (1 - 0.26 * damp) * (1 - 0.16 * pud)), h=mid * 0.0, paint=0.0, rough=mix(mix(np.full(q.n, rough, np.float32), 0.50, damp), 0.16, pud))
    m = S.Mat(name, f, avg=base, rough=rough, spec=0.35); m.detail = detail; return m


def clinker(name, pal=('#a55c43', '#944c38', '#b56f52', '#864533', '#bd8060', '#9b5540'), seed=0, dirt=0.4):
    """Single bricks: every one has its own colour (rnd), burnt spots, worn edges."""
    P = np.array([C(x) for x in pal])

    def f(q):
        s = seed * 19 + 3; o = q.rnd * 31; p = q.P + np.column_stack([o, o * 0.7, o * 1.3]).astype(np.float32); n = q.fbm(11, 4, 0.62, s, P=p); fi = q.fbm(60, 2, 0.5, s + 1, P=p); c = P[(q.rnd * len(P) * 0.999).astype(int)]; c = sc(c, (0.72 + 0.50 * n) * (0.90 + 0.20 * fi)); c = mix(c, C('#4c2c25'), step(n, 0.30, 0.18) * 0.5); lime = step(q.fbm(5, 4, 0.6, s + 2, P=p), 0.60, 0.74); c = mix(c, C('#cdbfac'), lime * 0.42); c = mix(c, c * 1.35, q.edge * 0.45); c = sc(c, 1 - dirt * 0.5 * step(q.ao, 0.2, 0.9)); return dict(c=c, h=n * 0.0035 + fi * 0.0008, paint=0.0, rough=0.9)
    return S.Mat(name, f, avg=P.mean(0) * 0.9, rough=0.9, spec=0.2)


def tin(name, seed=0, pitch=0.18, detail=1.0):          # (crisp: seen from three metres and more under the wheels)
    """Galvanised sheet after thirty winters. uv: metres from the upper end; metres across + 4 * (length in units of 5 cm). rnd: the sheet (its kind, its age). Zinc flowers, white bloom, dirt in the
    valleys, rust where water stands: at the laps, along the lower end, around the screws and from there down with the slope (along x)."""
    pal = np.array([C(x) for x in ('#a3a9aa', '#979d9f', '#aeb2b0', '#8c9294', '#a19d94', '#9ba19c', '#b4b6b1', '#7f8f8c', '#8f8a82')]); teal, red = C('#5f8a84'), C('#8b4a3c')

    def f(q):
        s = seed * 23 + 5; kn = np.floor(q.uv[:, 1] / 4); A = q.uv[:, 1] - 4 * kn; ln = kn * 0.05; L = q.uv[:, 0]; r = q.rnd; k = (r * 9973).astype(int); r1, r2, r3 = rand(k, seed=s), rand(k, seed=s + 1), rand(k, seed=s + 2); o = r * 57; p = (q.P + np.column_stack([o, o * 0.3, o * 0.7])).astype(np.float32); n = q.fbm(4.2, 5, 0.65, s, P=p); fi = q.fbm(70, 2, 0.5, s + 1, P=p); run = q.fbm((0.45, 9, 9), 4, 0.62, s + 2, P=p)
        c = pal[(r1 * len(pal) * 0.999).astype(int)]; fl = rand(np.floor(p[:, 0] * 26 + 2.2 * q.fbm(9, 2, 0.5, s + 6, P=p)), np.floor(p[:, 1] * 30 + 2.2 * n), seed=s + 3); c = sc(c, (0.93 + 0.13 * fl) * (0.84 + 0.30 * n) * (0.95 + 0.10 * fi)); bloom = step(q.fbm(2.1, 4, 0.6, s + 4, P=p), 0.56, 0.72); c = mix(c, C('#c9ccc8'), bloom * 0.40)
        pt = r2 > 0.86; paint = np.where((r3 > 0.45)[:, None], teal, red); hold = step(0.55 * n + 0.45 * run, 0.66, 0.56); c = np.where(pt[:, None], mix(c, sc(paint, 0.82 + 0.34 * n), hold * 0.92), c)
        va = 0.5 - 0.5 * np.cos(2 * math.pi * q.y / pitch); c = sc(c, 1 - va * (0.20 + 0.22 * step(run, 0.40, 0.70))); c = mix(c, C('#6d6354'), va * step(run, 0.52, 0.80) * 0.45); c = mix(c, c * 1.18, step(va, 0.12, 0.0) * (1 - pt * 0.4) * 0.8)                      # dirt in the valleys, crests rubbed bright
        end = np.exp(-np.maximum(ln - L, 0) / 0.10) + 0.8 * np.exp(-np.maximum(L, 0) / 0.05) + 0.45 * np.exp(-np.minimum(A, 1.0 - A).clip(0) / 0.035); sx = (L - 0.06) % 0.95; ny = (q.y / (2 * pitch) + 0.5) % 1 - 0.5; ny = ny * 2 * pitch; scr = np.exp(-(np.hypot(sx - np.where(sx > 0.5, 0.95, 0), ny) / 0.030) ** 2); tail = np.exp(-(ny / 0.016) ** 2) * step(sx, 0.0, 0.02) * step(sx, 0.55 * r2 + 0.12, 0.02) * step(n, 0.30, 0.55)
        age = 0.06 + 0.12 * r3 + 0.10 * (r1 > 0.86); t = 0.50 * n + 0.42 * run + 0.20 * end + 0.16 * scr + age - 0.05 * pt; ed = q.fbm(26, 3, 0.62, s + 9, P=p) - 0.5; k = step(t + ed * 0.10, 0.760, 0.795); halo = step(t + ed * 0.05, 0.64, 0.75); f1, _, r4, _ = cells(p, 0.021, 0.95, s + 8); k = np.maximum(k, step(f1, 0.0085 * r4, 0.0045 * r4) * (r4 > 0.40) * step(t, 0.55, 0.70) * 0.9); rc = mix(C('#4b2a1c'), C('#8d5133'), step(0.5 * fi + 0.5 * n, 0.32, 0.68)); rc = mix(rc, C('#a9704a'), step(fi, 0.62, 0.80) * 0.35)
        c = mix(c, c * C('#c79a72'), halo * 0.62); c = mix(c, c * C('#a06a45'), tail * 0.60); c = mix(c, rc, k * 0.90); c = mix(c, c * 1.45, step(ln - L, 0.012, 0.004) * (1 - k) * 0.7); c = sc(c, 1 - 0.45 * step(A, 0.014, 0.004)); c = sc(c, 1 - 0.45 * step(q.ao, 0.25, 0.95)); return dict(c=c, h=fi * 0.0003 + k * n * 0.0010, paint=0.0, rough=mix(np.full(q.n, 0.42, np.float32), 0.92, np.maximum(k, halo * 0.5)))
    m = S.Mat(name, f, avg=pal.mean(0) * 0.85, rough=0.5, spec=0.55); m.detail = detail; return m


# ---------------------------------------------------------------------------------------------------- walls
def _ragged(r, cx, cz, rx, rz, n):
    """Outline of a hole: angles and points, broken along the courses of the bricks here and there."""
    A = sorted(set([2 * math.pi * (i + 0.8 * (r.random() - 0.5)) / n for i in range(n)])); R = [0.66 + 0.32 * r.random() for _ in A]; R = [(R[i] * 2 + R[i - 1] + R[(i + 1) % n]) / 4 if i % 3 else R[i] for i in range(n)]; return [(a % (2 * math.pi), cx + rx * q * math.cos(a), cz + rz * q * math.sin(a)) for a, q in zip(A, R)]


def broken(b, x0, x1, z0, z1, m, holes=(), y=0.0, bricks=None, mortar=None, rim=None, t=0.024, course=0.074, long=0.225, seed=1, free=()):
    """Plastered wall in the plane y with holes [(cx, cz, rx, rz)] whose plaster has come off: the plaster has a thickness, behind it single bricks in their mortar, some stand out, some are gone."""
    r = np.random.default_rng(seed * 101 + 17); H = [(cx, cz, rx, rz, cx - rx * 1.06, cx + rx * 1.06, cz - rz * 1.06, cz + rz * 1.06) for cx, cz, rx, rz in holes] + [((a + c) / 2, (d + e) / 2, 0, 0, a, c, d, e) for a, c, d, e in free]; rim = rim or m

    def fill(a, c, d, e, hs):
        if a >= c - 1e-6 or d >= e - 1e-6: return
        if not hs: b.quad((a, y, d), (c, y, d), (c, y, e), (a, y, e), m); return
        if len(hs) > 1:
            for k in (4, 6):                                                       # a cut between two holes, upright or level
                q = sorted(hs, key=lambda h: h[k])
                for i in range(1, len(q)):
                    lo = max(h[k + 1] for h in q[:i])
                    if lo <= q[i][k]:
                        v = (lo + q[i][k]) / 2
                        if k == 4: fill(a, v, d, e, q[:i]); fill(v, c, d, e, q[i:])
                        else: fill(a, c, d, v, q[:i]); fill(a, c, v, e, q[i:])
                        return
            raise ValueError('holes lie on each other')
        cx, cz, rx, rz, h0, h1, k0, k1 = hs[0]; h0, h1, k0, k1 = max(h0, a), min(h1, c), max(k0, d), min(k1, e); fill(a, h0, d, e, []); fill(h1, c, d, e, []); fill(h0, h1, d, k0, []); fill(h0, h1, k1, e, [])
        if not rx: return                                                          # room for a window: the caller fills it
        n = 15; P = _ragged(r, cx, cz, rx, rz, n)
        P = [(w, min(max(u, h0 + 0.004), h1 - 0.004), min(max(v, k0 + 0.004), k1 - 0.004)) for w, u, v in P]; cor = [(h1, k1), (h0, k1), (h0, k0), (h1, k0)]; ca = [math.atan2(v - cz, u - cx) % (2 * math.pi) for u, v in cor]; ev = sorted([(w, 0, (u, v)) for w, u, v in P] + [(w, 1, q) for w, q in zip(ca, cor)])

        def out(w): cu, sv = math.cos(w), math.sin(w); s_ = min(((h1 - cx) / cu if cu > 1e-9 else (h0 - cx) / cu if cu < -1e-9 else 1e9), ((k1 - cz) / sv if sv > 1e-9 else (k0 - cz) / sv if sv < -1e-9 else 1e9)); return (cx + cu * s_, cz + sv * s_)
        pts = [e_ for e_ in ev if e_[1] == 0]
        for i, (w, _, p) in enumerate(pts):
            w1, _, p1 = pts[(i + 1) % len(pts)]; mid = [q for aw, kind, q in ev if kind and ((w < aw < w1) if w < w1 else (aw > w or aw < w1))]; mid.sort(key=lambda q: (math.atan2(q[1] - cz, q[0] - cx) - w) % (2 * math.pi)); ring = [p, out(w)] + mid + [out(w1), p1]
            b.face([(u, y, v) for u, v in ring], m); toward(b, [(p[0], y, p[1]), (p1[0], y, p1[1]), (p1[0], y + t, p1[1]), (p[0], y + t, p[1])], rim, (cx, y + t / 2, cz))
        b.quad((h0, y + t + 0.010, k0), (h1, y + t + 0.010, k0), (h1, y + t + 0.010, k1), (h0, y + t + 0.010, k1), mortar)
        j0, j1 = math.floor(k0 / course), math.ceil(k1 / course)
        for j in range(j0, j1):
            za, zb = j * course + 0.006, (j + 1) * course - 0.006; o = 0.5 * (j % 2) + 0.06 * (r.random() - 0.5); i0, i1 = math.floor(h0 / long - o), math.ceil(h1 / long - o)
            for i in range(i0, i1):
                xa, xb = max((i + o) * long + 0.006, h0), min((i + 1 + o) * long - 0.006, h1); zc = (max(za, k0) + min(zb, k1)) / 2
                if xb - xa < 0.03 or min(zb, k1) - max(za, k0) < 0.02 or ((min(max(cx, xa), xb) - cx) / rx) ** 2 + ((zc - cz) / rz) ** 2 > 1.0: continue
                q = r.random()
                if q < 0.07: continue                                                   # fallen out
                d_ = 0.004 + 0.007 * r.random() + (0.008 if q > 0.88 else 0); tl = 0.004 * (r.random() - 0.5); b.box(xa, xb, y + t + 0.012 - d_ - 0.004, y + t + 0.012, max(za, k0) + tl, min(zb, k1) + tl, bricks, 'bru')          # (its right end and its lower side are never seen from the street)
    fill(x0, x1, z0, z1, H)


def coping(b, x0, x1, y0, y1, z, m, h=0.075, length=0.62, over=0.0, seed=1, skip='u', bev=0.012):
    """Coping stones along x, each lies a little crooked, some have cracked in two."""
    r = np.random.default_rng(seed * 7 + 3); n = max(1, round((x1 - x0) / length)); W = r.uniform(0.80, 1.22, n); W = W / W.sum() * (x1 - x0); x = x0
    for w in W:
        parts = [(0, w)] if r.random() > 0.24 or w < 0.4 else (lambda q: [(0, q), (q, w)])(w * r.uniform(0.35, 0.65))
        for a, c in parts:
            e = 0.0035; cx = x + (a + c) / 2; l = (c - a) / 2 - e
            with b.at(x=cx, y=(y0 + y1) / 2, z=z - 0.004, rot=float(r.uniform(-1.0, 1.0)), rx=float(r.uniform(-0.7, 0.7)), ry=float(r.uniform(-0.5, 0.5))): b.bevbox(-l, l, -(y1 - y0) / 2 + float(r.uniform(-0.006, 0.006)), (y1 - y0) / 2, 0, h + float(r.uniform(-0.004, 0.006)), m, bev, skip)
        x += w


def pier(b, x, y, z, w, h, m, cap, ball=None, base=0.12):
    """Pier at the end of a parapet (centre x, y): plinth, shaft, moulded cap, on it a stone ball if asked for."""
    q = w / 2; b.box(x - q - 0.02, x + q + 0.02, y - q - 0.02, y + q + 0.02, z - 0.10, z + base, cap, 'u'); b.box(x - q, x + q, y - q, y + q, z + base, z + h - 0.10, m, 'tu'); b.box(x - q - 0.025, x + q + 0.025, y - q - 0.025, y + q + 0.025, z + h - 0.10, z + h - 0.06, cap, 't'); b.bevbox(x - q - 0.05, x + q + 0.05, y - q - 0.05, y + q + 0.05, z + h - 0.06, z + h + 0.01, cap, 0.014)
    if ball: b.lathe([(w * 0.26, 0), (w * 0.20, 0.03), (w * 0.24, 0.05), (w * 0.44, 0.11), (w * 0.50, 0.18), (w * 0.42, 0.26), (w * 0.22, 0.31), (0, 0.33)], ball, 12, x, y, z + h + 0.01)


BALUSTER = [(0.052, 0.0), (0.052, 0.035), (0.031, 0.060), (0.062, 0.150), (0.062, 0.200), (0.030, 0.365), (0.040, 0.395), (0.030, 0.425), (0.052, 0.445), (0.052, 0.470)]


def balusters(b, x0, x1, y0, y1, z, m, h=0.80, gap=0.205):
    """Stone balustrade between two piers: plinth, turned balusters, hand rail."""
    c = (y0 + y1) / 2; L = h - 0.11 - 0.09; k = L / 0.47; b.box(x0, x1, y0, y1, z - 0.10, z + 0.11, m, 'lru'); n = max(2, round((x1 - x0) / gap)); [b.lathe([(r, q * k) for r, q in BALUSTER], m, 7, x0 + (x1 - x0) * (i + 0.5) / n, c, z + 0.11) for i in range(n)]
    b.quad((x0, y1, z + 0.11 + L), (x1, y1, z + 0.11 + L), (x1, y0, z + 0.11 + L), (x0, y0, z + 0.11 + L), m); b.bevbox(x0, x1, y0 - 0.03, y1 + 0.03, z + h - 0.09, z + h, m, 0.016, 'lru')


# ---------------------------------------------------------------------------------------------------- roof of corrugated sheets
def sheets(b, x0, x1, zl, y0, y1, near, far, pitch=0.18, depth=0.045, wide=5, seed=1, split=2.2, seg=4, round_=0):
    """Corrugated sheets with waves along x, laid one by one from the right to the left like tiles: each covers the start of the next lower one, half a wave over or under its neighbour (12 mm apart: with 3 mm the covered end, dark as it is, lay in one plane with the sheet on top and came through as a black strip). A crest runs exactly along
    y = 0 at the height zl(x). near, far: materials before and behind y = split. Returns nothing; screws come with screws()."""
    r = np.random.default_rng(seed * 13 + 1); w0, w1 = math.floor(y0 / pitch), math.ceil(y1 / pitch); j = 0; coarse = seg             # round_: so many faces to a wave on the sheets before `split`
    for a in range(w0, w1, wide):
        c = min(a + wide, w1); cuts = [x0]; first = r.uniform(1.0, 2.1)
        while x1 - cuts[-1] > 2.7: cuts.append(cuts[-1] + (first if len(cuts) == 1 else r.uniform(1.95, 2.3)))
        cuts.append(x1); m = near if (a + wide / 2) * pitch < split else far; seg = round_ if round_ and m is near else coarse
        for i, (xa, xb) in enumerate(zip(cuts, cuts[1:])):
            last = i == len(cuts) - 2; e = xb + (0.0 if last else 0.13); xs = [xa, e]; rn = float(r.random()); up = 0.012 * (j % 2); dz = [up, up + (0.0 if last else 0.0055)]; ln = 4 * round((e - xa) / 0.05); sid = b._sid(); W = [q / seg for q in range(a * seg, c * seg + (seg // 2 if c < w1 else 0) + 1)]; f = lambda q: -depth * (0.5 - 0.5 * math.cos(2 * math.pi * q)); on = lambda q: 0.0 if abs(q) < 0.6 else 1.0          # (the crest under the wheels keeps its height)
            for p, q in zip(W, W[1:]):
                P = lambda x, g, d: (x, g * pitch, zl(x) + f(g) + d * on(g)); v0, v1 = (p - a) * pitch, (q - a) * pitch; b.face([P(xs[0], p, dz[0]), P(xs[1], p, dz[1]), P(xs[1], q, dz[1]), P(xs[0], q, dz[0])], m, [(0, v0 + ln), (e - xa, v0 + ln), (e - xa, v1 + ln), (0, v1 + ln)], rn, smooth=sid)
                if i == 0: T = (0, 0, -0.005); b.face([tuple(np.add(P(xa, q, 0), T)), tuple(np.add(P(xa, p, 0), T)), P(xa, p, dz[0]), P(xa, q, dz[0])], m, [(0.0, v1 + ln), (0.0, v0 + ln), (0.0, v0 + ln), (0.0, v1 + ln)], rn)          # the cut edge towards the rider who arrives
        j += 1


def edge_fill(b, x, zl, y0, y1, m, low=0.05, pitch=0.18, depth=0.045, seg=4, left=True):
    """What closes the waves at the end of the sheets: a board cut to their shape."""
    G = [q / seg for q in range(math.floor(y0 / pitch) * seg, math.ceil(y1 / pitch) * seg + 1)]
    for p, q in zip(G, G[1:]): f = lambda g: zl(x) - 0.004 - depth * (0.5 - 0.5 * math.cos(2 * math.pi * g)); b.face([(x, q * pitch, zl(x) - low), (x, p * pitch, zl(x) - low), (x, p * pitch, f(p)), (x, q * pitch, f(q))], m, flip=not left)


def screws(b, xs, zl, w0, w1, m, pitch=0.18, step_=2):
    """Roofing screws with their washers on every second crest."""
    for x in xs:
        for g in range(w0, w1, step_): b.lathe([(0.0145, 0.000), (0.0135, 0.0045), (0.0075, 0.0060), (0.0065, 0.0115), (0.0, 0.0125)], m, 6, x, g * pitch, zl(x) + 0.002)


# ---------------------------------------------------------------------------------------------------- side walls of houses (axes of the wall: x right, wall at y, street in front of it)
def course_stones(b, x0, x1, z0, z1, m, y=0.0, out=0.055, rows=2, length=0.62, seed=1, gap=0.010, bev=0.016, skip='bu'):
    """Courses of hewn stones in front of a wall: every stone has its own length and stands out by its own bit."""
    r = np.random.default_rng(seed * 29 + 11); h = (z1 - z0) / rows
    for j in range(rows):
        W = r.uniform(0.72, 1.30, max(1, round((x1 - x0) / length)) + j % 2); W[0] *= 0.55 if j % 2 else 1.0; X = x0 + (x1 - x0) * np.r_[0, np.cumsum(W) / W.sum()]
        for a, c in zip(X, X[1:]): b.bevbox(float(a) + gap / 2, float(c) - gap / 2, y - out - float(r.uniform(-0.012, 0.014)), y, z0 + j * h + gap / 2, z0 + (j + 1) * h - gap / 2, m, bev, skip)


def quoins(b, x, z0, z1, m, to=-1, long=0.52, short=0.33, h=0.40, o=0.045, first=0, over=0.0, bev=0.016, gap=0.010, y=0.0):
    """Corner stones at x, long and short in turn. to: side to which they reach (-1 left of x, 1 right of x); over: how far they stand round the corner."""
    n = max(1, round((z1 - z0) / h)); h = (z1 - z0) / n
    for i in range(n): L = long if (i + first) % 2 else short; a, c = (x - L, x + over) if to < 0 else (x - over, x + L); b.bevbox(a, c, y - o, y, z0 + i * h + gap / 2, z0 + (i + 1) * h - gap / 2, m, bev, 'b' if over else 'bl' if to > 0 else 'br')


def downpipe(b, x, z1, m, iron, z0=0.0, y=0.0, r=0.047, off=0.085, hopper=True):
    """Rain pipe: hopper, lengths with sockets and clamps, a cast-iron foot that throws the water on the pavement."""
    zf = z0 + 1.45; Y = y - off; b.tube([(x, Y, z1), (x, Y, zf)], r, m, 8); b.tube([(x, Y, zf + 0.05), (x, Y, z0 + 0.20), (x, Y - 0.05, z0 + 0.10), (x, Y - 0.16, z0 + 0.05)], r * 1.20, iron, 8, True)
    for i, z in enumerate(np.arange(zf + 1.75, z1 - 0.3, 1.9)): b.tube([(x, Y, z), (x, Y, z - 0.09)], r * 1.20, m, 8, True)
    for z in [zf - 0.45, *np.arange(zf + 1.30, z1 - 0.2, 1.9)]: b.box(x - r * 1.5, x + r * 1.5, Y - r * 1.30, y, z, z + 0.030, iron, 'b')
    if hopper: b.box(x - 0.075, x + 0.075, Y - 0.075, y, z1 - 0.02, z1 + 0.08, m, 'bt'); b.box(x - 0.13, x + 0.13, Y - 0.11, y, z1 + 0.08, z1 + 0.24, m, 'b'); b.box(x - 0.145, x + 0.145, Y - 0.125, y, z1 + 0.21, z1 + 0.25, m, 'b')


def gas_box(b, x, z, top, white, pipe, dark, y=0.0, w=0.44, h=0.54):
    """Box of the gas meter with a door, vents and the yellow pipe that climbs the wall in clamps."""
    b.bevbox(x, x + w, y - 0.20, y, z, z + h, white, 0.012, 'b'); b.box(x + 0.025, x + w - 0.025, y - 0.210, y - 0.20, z + 0.025, z + h - 0.03, white, 'b'); [b.box(x + 0.09, x + w - 0.09, y - 0.2125, y - 0.210, z + q, z + q + 0.012, dark, 'b') for q in (0.07, 0.10, 0.13, h - 0.13, h - 0.10)]; b.box(x + w - 0.075, x + w - 0.055, y - 0.222, y - 0.210, z + h * 0.45, z + h * 0.58, dark, 'b')
    p = x + 0.10; b.tube([(p, y - 0.07, z + h), (p, y - 0.07, top - 0.08), (p, y - 0.05, top), (p, y + 0.02, top + 0.02)], 0.019, pipe, 6); b.tube([(p, y - 0.07, z), (p, y - 0.07, z - 0.9)], 0.019, pipe, 6); b.box(p - 0.035, p + 0.035, y - 0.105, y - 0.035, z + h + 0.16, z + h + 0.23, pipe, ''); b.box(p - 0.075, p + 0.02, y - 0.118, y - 0.105, z + h + 0.185, z + h + 0.205, dark, 'b')
    for q in np.arange(z + h + 0.55, top - 0.2, 1.1): b.box(p - 0.032, p + 0.032, y - 0.094, y, float(q), float(q) + 0.022, dark, 'b')


def meter(b, x, z, iron, white, dark, y=0.0, up=1.5):
    """Old electricity box: sheet-iron door with a round window, conduit upwards."""
    b.bevbox(x, x + 0.34, y - 0.15, y, z, z + 0.46, white, 0.010, 'b'); b.box(x + 0.02, x + 0.32, y - 0.158, y - 0.15, z + 0.02, z + 0.44, white, 'b'); b.box(x + 0.09, x + 0.25, y - 0.1605, y - 0.158, z + 0.25, z + 0.37, dark, 'b'); b.box(x + 0.285, x + 0.300, y - 0.168, y - 0.158, z + 0.18, z + 0.25, iron, 'b')
    for q, d in ((0.10, 0.0), (0.20, 0.35)): b.tube([(x + q, y - 0.05, z + 0.46), (x + q, y - 0.05, z + 0.46 + up - d), (x + q + (0.0 if d == 0 else 0.30), y - 0.04, z + 0.52 + up - d)], 0.013, iron, 5)


IVY = [(0.0, -1.0, 0.0), (0.68, -0.20, 0.16), (0.50, 0.50, 0.12), (0.0, 0.30, 0.0)]                    # right half of a leaf: right, up, towards the viewer


def ivy(b, path, y, leaf, mass, stem, width=0.42, dens=1.0, seed=1, size=0.088, near=4.7, turn=1):
    """Ivy on a wall along the points path (x, z) which start at the top: stems, a dark undergrowth with a ragged rim, in front of it pointed leaves that hang one over the other like tiles; near the
    street they are folded along the middle. turn: side to which most of them look (-1 left, 1 right), where the rider comes from."""
    r = np.random.default_rng(seed * 53 + 9); P = np.array([p[:2] for p in path], float); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]; L = cum[-1]; ph = r.uniform(0, 6.28, 4)
    at = lambda s: (float(np.interp(s, cum, P[:, 0])), float(np.interp(s, cum, P[:, 1]))); hw = lambda s, g: width * (0.30 + 0.34 * min(1.0, s / L * 1.8)) * (1.0 + 0.30 * math.sin(s * 2.1 + ph[0] + g) + 0.20 * math.sin(s * 4.7 + ph[1] * g)) * min(1.0, 0.35 + (L - s) * 1.6, 0.30 + s * 1.3)
    for o in (-0.05, 0.06): b.tube([(at(L * t)[0] + o + 0.06 * math.sin(t * 17 + o * 40), y - 0.02, at(L * t)[1]) for t in np.linspace(0, 1, 9)], 0.017, stem, 3)
    n = max(3, round(L / 0.42)); S_ = np.linspace(0, L, n + 1); rows = []; sid = b._sid()
    for s in S_: x, z = at(s); a, c = hw(s, -1), hw(s, 1); j = r.uniform(0.80, 1.15, 2); rows.append([(x - a * j[0], y - 0.006, z + 0.05 * r.normal()), (x - a * 0.45, y - 0.055, z), (x + c * 0.45, y - 0.055, z + 0.04), (x + c * j[1], y - 0.006, z + 0.05 * r.normal())])
    for u, d in zip(rows, rows[1:]): [b.face([d[i], d[i + 1], u[i + 1], u[i]], mass, smooth=sid) for i in range(3)]
    m = int(sum(hw(s, -1) + hw(s, 1) for s in np.linspace(0, L, 60)) / 60 * L * 62 * dens); s = np.sort(r.uniform(0, L, m))[::-1]                          # from the bottom to the top: the upper ones cover the lower
    for i in range(m):
        x, z = at(s[i]); g = -1 if r.random() < 0.5 else 1; q = r.random() ** 0.55 * (1.12 if r.random() < 0.8 else 1.35); w = hw(s[i], g) * q; cx, cz = x + g * w, z + 0.06 * r.normal(); k = size * r.uniform(0.70, 1.30); yaw = -turn * min(1.15, max(-0.25, 0.42 + 0.40 * r.normal())); roll = 0.55 * r.normal() + g * 0.35 * q; pit = r.uniform(0.20, 0.75); d0 = 0.075 - 0.055 * min(1.0, q) + 0.03 * r.random(); rn = float(r.random())
        R_ = np.array([math.cos(roll), 0, math.sin(roll)]); U = np.array([-math.sin(roll), 0, math.cos(roll)]); N = np.array([0, -1.0, 0]); R_, N = R_ * math.cos(yaw) + N * math.sin(yaw), N * math.cos(yaw) - R_ * math.sin(yaw); U, N = U * math.cos(pit) - N * math.sin(pit), N * math.cos(pit) + U * math.sin(pit); c = np.array([cx, y - d0 - k * 0.55 * math.sin(pit), cz])
        if cz < near: [b.face([tuple(c + k * (R_ * p[0] * sg + U * p[1] + N * p[2])) for p in (IVY if sg > 0 else IVY[::-1])], leaf, [(0.5 + 0.5 * p[0] * sg, 0.5 + 0.5 * p[1]) for p in (IVY if sg > 0 else IVY[::-1])], rn) for sg in (1, -1)]
        else: b.face([tuple(c + k * 1.1 * (R_ * p[0] + U * p[1])) for p in ((0, -1), (0.66, -0.05), (0, 0.55), (-0.66, -0.05))], leaf, [(0.5, 0), (0.9, 0.5), (0.5, 0.8), (0.1, 0.5)], rn)
