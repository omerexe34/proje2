"""Washing on a line across the street. The cloth hangs from its pegs: the top edge sags between two of them, the outer corners drop, folds run out from every peg and close to long flutes further down,
the lower edge goes up and down with them. What the triangles are too coarse for (folds, creases, seams, hems, the piece that is turned over the line) is relief and colour of the material.
Everything in metres: x along the line, z down from it."""
import math
import numpy as np
import kit_street_parts as P
from kit_street_parts import C, Mat, mix, sc
from kit_street_things import Set, cut, pulley
from noise import fbm, step
from shape import B

PEGS = dict(sheet=(-.66, -.24, .22, .66), pillow=(-.27, .27), towel=(-.215, .215), tee=(-.19, .19), shirt=(-.17, .17), trousers=(-.165, .165), shorts=(-.16, .16), dress=(-.115, .115), sock=(0.,))
OVER = dict(sheet=.17, towel=.13, pillow=.11)                                    # what is turned over the line hangs down in front by this much
FLUTE = dict(sheet=.215, pillow=.20, towel=.165, tee=.18, shirt=.16, trousers=.17, shorts=.18, dress=.115, sock=.09)          # width of a long fold


def seg(x, z, a, b):
    """Distance to the piece of line a–b."""
    a, b = np.array(a, float), np.array(b, float); d = b - a; t = np.clip(((x - a[0]) * d[0] + (z - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1); return np.hypot(x - a[0] - d[0] * t, z - a[1] - d[1] * t)


def path(x, z, pts): return np.min([seg(x, z, a, b) for a, b in zip(pts, pts[1:])], 0)


def line(d, w): return step(d, w, w * .35)


def seams(kind, x, z, s):
    """What the tailor sewed: → (dark lines 0..1, second layer 0..1, light things such as buttons 0..1). s: size of the garment against its pattern."""
    x, z = x / s, z / s; n = len(x); o = np.zeros(n, np.float32); two = o.copy(); lit = o.copy(); ax = np.abs(x); st = .0065 / s
    if kind == 'tee':
        r = np.hypot(x, (z + .012) * 1.25); two = np.maximum(two, step(r, .104, .098)); o = np.maximum(o, line(np.abs(r - .102), st)); o = np.maximum(o, line(path(ax, z, [(.165, -.005), (.185, -.10), (.215, -.20)]), st)); o = np.maximum(o, line(path(ax, z, [(.372, -.158), (.282, -.257)]), st)); two = np.maximum(two, step(path(ax, z, [(.39, -.18), (.30, -.28)]), .036, .030)); o = np.maximum(o, line(np.abs(z + .637), st))
    elif kind == 'shirt':
        o = np.maximum(o, line(np.abs(ax - .018), st) * (z < -.03)); two = np.maximum(two, step(ax, .019, .016)); k = np.hypot(x, ((z + .10 + .045) % .092) - .046); lit = np.maximum(lit, step(k, .0085, .006) * (z < -.06) * (z > -.70)); co = (ax < .105 + .25 * (z + .02)) & (z > -.085 + ax * .5); two = np.maximum(two, co * 1.0); o = np.maximum(o, line(path(ax, z, [(.02, -.085), (.075, -.052), (.105, -.008)]), st * 1.5)); o = np.maximum(o, line(path(ax, z, [(.13, -.002), (.175, -.12), (.20, -.24)]), st)); o = np.maximum(o, line(path(ax, z, [(.348, -.445), (.258, -.485)]), st)); two = np.maximum(two, step(path(ax, z, [(.36, -.50), (.27, -.54)]), .058, .052)); px = np.maximum(np.abs(x - .095) - .046, np.abs(z + .285) - .056); o = np.maximum(o, line(np.abs(px), st)); two = np.maximum(two, step(px, .0, -.004)); o = np.maximum(o, line(np.abs(z + .245) + 9 * (px > 0), st))
    elif kind == 'trousers':
        o = np.maximum(o, line(np.abs(z + .042), st)); two = np.maximum(two, step(z, -.044, -.040)); o = np.maximum(o, line(path(x, z, [(.0, -.04), (.0, -.33)]), st)); o = np.maximum(o, line(path(x, z, [(.034, -.04), (.034, -.15), (.004, -.205)]), st)); o = np.maximum(o, line(path(ax, z, [(.105, -.045), (.135, -.13), (.205, -.165)]), st * 1.3)); two = np.maximum(two, step(z, -.968, -.972)); o = np.maximum(o, line(np.abs(z + .968), st)); lit = np.maximum(lit, step(np.hypot(x, z + .021), .010, .007)); loop = step(np.min([np.abs(ax - q) for q in (.062, .150)], 0), .007, .004) * (z > -.05); o = np.maximum(o, loop * .8)
    elif kind == 'shorts':
        o = np.maximum(o, line(np.abs(z + .036), st)); two = np.maximum(two, step(z, -.038, -.034)); o = np.maximum(o, line(path(x, z, [(.0, -.035), (.0, -.215)]), st)); o = np.maximum(o, line(path(ax, z, [(.115, -.04), (.165, -.155)]), st * 1.3)); o = np.maximum(o, line(path(ax, z, [(.22, -.352), (.045, -.372)]), st)); lit = np.maximum(lit, line(path(ax, z, [(.006, -.02), (.022, -.07), (.016, -.12)]), .009))
    elif kind == 'dress':
        o = np.maximum(o, line(np.abs(z + .38), st * 1.3)); two = np.maximum(two, step(np.abs(z + .372), .016, .012)); r = np.hypot(x / 1.05, (z + .0) * .85); two = np.maximum(two, step(r, .075, .070)); o = np.maximum(o, line(np.abs(z + .915), st)); two = np.maximum(two, step(z, -.915, -.920)); lit = np.maximum(lit, step(np.hypot(x, ((z + .13) % .062) - .031), .0075, .0055) * (z < -.09) * (z > -.35))
    elif kind == 'sock':
        o = np.maximum(o, line(np.abs(z + .042), st)); two = np.maximum(two, step(z, -.044, -.040)); lit = np.maximum(lit, step(x + .45 * z, .052, .046) * (z < -.27) * .8); lit = np.maximum(lit, step(np.hypot(x - .035, z + .315), .038, .032) * .8)
    elif kind == 'pillow':
        o = np.maximum(o, line(np.abs(x - .235), st)); lit = np.maximum(lit, step(np.hypot(x - .262, ((z + .02) % .13) - .065), .010, .007))
    return o, two, lit


def linen(m, kind, W, H, x0, seed, scale):
    """The cloth m as it hangs there: a material for one garment W x H metres (x0: its left edge, seen from the pegs' middle)."""
    pegs = [p * scale for p in PEGS[kind]]; lam = FLUTE[kind] * (.8 + .2 * scale); over = OVER.get(kind, 0.) * scale; out = np.array(cut(kind), float) * scale; big = kind == 'sheet'; r = np.random.default_rng(seed); ph = r.uniform(0, 6.28, 8); lean = r.uniform(-.25, .25)

    def height(u, v):
        x = u + x0; p = np.column_stack([u, v, np.full(len(u), seed * 1.37)]).astype(np.float32); n1 = fbm(p, (2.6, .8, 1), 3, .55, seed) - .5; n2 = fbm(p, (9, 4.2, 1), 4, .62, seed + 1) - .5; low = step(v, .03, .55 * H + .12); a = 2 * np.pi * ((u + lean * v * .5) / lam + 1.9 * n1) + ph[0]
        s = np.abs(np.sin(a / 2)); h = lam * .105 * (1 - (1 - s) ** 1.7) * (.16 + .84 * low); b_ = 2 * np.pi * ((u - lean * v) / (lam * .43) + 1.4 * n1) + ph[1]; h = h + lam * .022 * np.sin(b_) * step(n2, -.12, .16) * (.3 + .7 * low)
        for i, q in enumerate(pegs):                                             # rays out of the peg
            dx, dz = x - q, v + .012; rr = np.hypot(dx, dz); th = np.arctan2(dx, dz); h = h + .0105 * np.cos(th * (7.5 + (i * 3 + seed) % 3) + ph[2 + i % 4] + 3 * n1) * np.exp(-rr / (.17 + .10 * scale)) * step(rr, .008, .050)
        for i, (q0, q1) in enumerate(zip(pegs, pegs[1:])):                       # bows between two pegs
            c, w = (q0 + q1) / 2, (q1 - q0) / 2; t = (x - c) / w; k = np.clip(1 - t * t, 0, 1); d0 = min(.62 * w, .17); s_ = v / (d0 * k + .035); h = h + .0062 * np.cos(2 * np.pi * (s_ * 1.7 + 1.2 * n1) + ph[6]) * np.exp(-((s_ - .8) / .62) ** 2) * np.sqrt(k)
        h = h + n2 * .0075
        if big: h = h - .0022 * line(np.abs(v - H * .5 + .004 * np.sin(u * 9)), .014) - .0022 * line(np.abs(u - W * .5 + .004 * np.sin(v * 8)), .014)          # it was folded in the cupboard
        return h, s, n1, n2

    def f(q):
        a = m.f(q); u, v = q.uv[:, 0] * W, (1 - q.uv[:, 1]) * H; x, z = u + x0, -v; h, s, n1, n2 = height(u, v); e = .004; hu, hv = (height(u + e, v)[0] - h) / e, (height(u, v + e)[0] - h) / e
        d = path(x, z, [*out, out[0]]); dark, two, lit = seams(kind, x, z, scale); hem = step(d, .026, .023); dark = np.maximum(dark, line(np.abs(d - .0245), .0055) * .8); two = np.maximum(two, hem)
        valley = step(s, .55, .06) * step(v, .02, .30); side = np.clip(-hu * 1.25 - hv * .55, -.62, .62); c = sc(a['c'], np.clip(1 + .62 * side, .45, 1.5)); c = sc(c, 1 - .30 * valley); c = sc(c, .97 + .10 * (h / (lam * .105)).clip(0, 1))
        c = sc(c, 1 - .13 * two); c = sc(c, 1 - .42 * dark); c = mix(c, C('#efe9dc') * (.75 + .5 * m.avg.mean() ** .5), lit * .85); h = h + .0014 * two - .0012 * dark + .0016 * lit
        if over:                                                                 # the part that is turned over the line, and its shadow
            g = over * (.82 + .42 * n1 + .10 * np.sin(u * 7 + ph[7])) - v; k = step(g, -.002, .002); c = sc(c, 1 - .10 * k); c = sc(c, 1 - .36 * step(g, -.040, -.002) * (1 - k)); c = sc(c, 1 + .14 * line(np.abs(g - .004), .006)); h = h + .0035 * k
        return dict(a, c=c, h=h, rough=.93)
    return Mat(f'{m.name}_{kind}{seed}', f, avg=m.avg, rough=.93, spec=.06, soft=.62 if big else .46)


def dense(o, h):
    """Outline with points at most h apart."""
    o = np.asarray(o, float); r = []
    for a, b in zip(o, np.roll(o, -1, 0)): n = max(1, math.ceil(np.linalg.norm(b - a) / h - .25)); r += [a + (b - a) * i / n for i in range(n)]
    return np.array(r)


def drape(b, kind, m, at, scale, seed, fine=1.22):
    """One garment. at(x) → point on the line, x from the middle of the garment."""
    o = np.array(cut(kind), float) * scale; lo, hi = o.min(0), o.max(0); W, H = hi - lo; lam = FLUTE[kind] * 1.7 * (.8 + .2 * scale) if kind != 'sheet' else .40 * scale; step_ = (.105 if W > .8 else .082) * fine; tall = (.20 if W > .8 else .155) * fine; q = dense(o, step_ * 1.25); nx, nz = max(2, round(W / step_)), max(2, round(H / tall)); V, T = P.tri2d(q, [], np.linspace(lo[0], hi[0], nx + 1)[1:-1], np.linspace(lo[1], hi[1], nz + 1)[1:-1], .42); r = np.random.default_rng(seed + 100); ph = r.uniform(0, 6.28, 5); pegs = [p * scale for p in PEGS[kind]]; belly = r.uniform(-.05, .05); mat = linen(m, kind, W, H, lo[0], seed, scale); loose = r.uniform(.8, 1.15); turn_ = r.uniform(-.05, .05)

    def pt(p, off):
        x, v = p[0], -p[1]; d = v / H; k = min(1, d * 1.6)
        if x <= pegs[0]: sag = .42 * (pegs[0] - x)
        elif x >= pegs[-1]: sag = .42 * (x - pegs[-1])
        else: i = max(j for j in range(len(pegs)) if pegs[j] <= x); w = pegs[i + 1] - pegs[i]; t = (x - pegs[i]) / w; sag = min(.052, .125 * w) * loose * 4 * t * (1 - t)
        a = 2 * math.pi * x / lam + ph[0] + .5 * math.sin(2.4 * v + ph[1]); fl = math.sin(a) + .35 * math.sin(2.1 * a + ph[2]); y = (.006 + .036 * d ** .8 * min(1, W / .45)) * fl + belly * d * d + turn_ * x * d; s_ = x * (1 - .065 * k * min(1, W / .4)) + .010 * d * math.cos(a); c = at(s_)
        return (c[0], c[1] + y + off, c[2] - v * .985 - sag * math.exp(-v / .24) + d * (.017 * math.cos(a + .7) + .013 * math.sin(6.3 * x / max(W, .5) * 1.5 + ph[3])))
    thick = np.minimum(1, path(V[:, 0], V[:, 1], [*o, o[0]]) / (.35 * step_)) * .004          # (both sides meet at the edge: nothing to look into from below)
    for off, fl in ((-1, False), (1, True)):
        sid = b._sid(); A = [pt(p, off * k) for p, k in zip(V, thick)]
        for t in T: b.face([A[i] for i in t], mat, [tuple((V[i] - lo) / (hi - lo)) for i in t], .5, fl, sid)
    return pegs


def cloths():
    c = lambda n, *a, **k: P.cloth('kc_' + n, *a, hem=False, soft=.5, **k)
    return dict(white=c('w', '#f1eee6'), blue=c('b', '#5b8bbb', wash=.5), jean=c('j', '#3f5b80', wash=.7), mint=c('m', '#a3c9b4'), yellow=c('y', '#e8b94a'), dots=c('d', '#c9483c', '#f4ead6', 'dots', 8), check=c('c', '#efe9d8', '#7da07a', 'check', 7), floral=c('f', '#f0dfd0', '#c4607a', 'floral', 9, seed=4), towel=c('t', '#6aa6ad', '#f3e6cc', 'band'), lilac=c('l', '#a98fbd'), khaki=c('k', '#b09d72', wash=.4), rose=c('r', '#d9827a'), stripe=c('s', '#ece6d8', '#6a8fb8', 'thin', 9))


ROW = (('pillow', 'check', 1.), ('sheet', 'white', 1.), ('shirt', 'blue', 1.), ('shorts', 'khaki', 1.), ('towel', 'towel', 1.), ('towel', 'yellow', .8), ('tee', 'dots', .75), ('dress', 'lilac', 1.05), ('sheet', 'floral', .9), ('trousers', 'jean', .95), ('sock', 'rose', 1.), ('sock', 'rose', 1.), ('shirt', 'mint', 1.))


def laundry(name='laundry_9', seed=66, L=8.8, sag=.42, row=ROW):
    """A family's washing, 9 m wide (fixing points at x = ±4.5, z = 0)."""
    b = B(name, seed); s = Set(); c = cloths(); cord = P.plain('washline', '#d8d3c4', .7, .2); cord.dens = .16; f = lambda x: (x, 0., -sag * (1 - (2 * x / L) ** 2)); b.tube([f(x) for x in np.linspace(-L / 2, L / 2, 17)], .006, cord, 4); wide = [np.ptp(np.array(cut(k))[:, 0]) * z * (.86 if k in ('tee', 'shirt') else 1.) for k, _, z in row]; gap = (L * .93 - sum(wide)) / (len(row) - 1); x = -L * .465; clip = [P.plain('peg', '#c9a066', .8, .2), P.plain('peg_red', '#c2452f', .5, .3), P.plain('peg_blue', '#3f7fa6', .5, .3)]
    for i, ((k, n, z), w) in enumerate(zip(row, wide)):
        cx = x + w / 2; at = lambda u, cx=cx: f(cx + u)
        with b.moving(wind=lambda p: float(np.clip((f(p[0])[2] - p[2]) / .9, 0, 1)) * .75): pegs = drape(b, k, c[n], at, z, seed + i)
        for j, u in enumerate(pegs):                                             # pegs
            p = f(cx + u); b.box(p[0] - .0065, p[0] + .0065, p[1] - .012, p[1] + .012, p[2] - .052, p[2] + .025, clip[(i + j) % 3 if i % 3 else 0])
        x += w + gap
    [pulley(b, q * L / 2, 0, 0, s, q) for q in (-1, 1)]; b.extras = dict(kind='hang', span=9.0); return b
