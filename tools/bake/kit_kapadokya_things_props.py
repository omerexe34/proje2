"""Kit "kapadokya_things", part 4: what people left beside the trail: carpets on a rack, a low copper table with tea and cushions, a lantern, an ox cart,
an oven of clay, a ladder, a signpost, a rope fence, stones of tuff and basalt, three visitors with cameras."""
import copy, math
import numpy as np
import kit_kapadokya_things_balloon as BA
import kit_kapadokya_things_pots as PO
import kit_street_parts as P
import lettering as LT
import surf as S
from kit_kapadokya_things_balloon import cloth_, leather
from noise import cells, fbm, rand, step
from shape import B
from surf import C, Mat, mix, sat, sc

_M = {}


# ==================================================================================================== woven rugs
RUGS = (('#96281f', '#1d2f52', '#dcae5e', '#efe2c4', '#3c6a55'), ('#1f3c62', '#a83526', '#e3c17f', '#f0e6cf', '#8a5a2e'), ('#b4512a', '#33211b', '#e8c98c', '#f2e8d2', '#2b6772'), ('#64202e', '#c98a30', '#eedcb6', '#26414e', '#ad4a2e'), ('#2b5a4d', '#b63c2c', '#ebd6a4', '#1e2b36', '#d6993f'), ('#d8c39a', '#7c2a22', '#2a3f5c', '#f1e7d0', '#b9772f'))


def rug(seed, nx=36, ny=62):
    """Flat-woven rug of our own drawing: stepped motifs counted in knots. uv: 0..1 across, 0..1 along. Three layouts: medallions, bands, lattice."""
    k = f'rug{seed}'
    if k in _M: return _M[k]
    pal = np.array([C(c) for c in RUGS[seed % len(RUGS)]]); lay = seed % 3
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; i = np.clip(np.floor(np.abs(u - .5) * nx), 0, nx // 2 - 1); j = np.floor(v * ny); bx = nx // 2 - 1 - i; by = np.minimum(j, ny - 1 - j); a = np.zeros(q.n, int); sx = np.sign(u - .5)
        if lay == 0:
            per = (ny - 12) / 3; y = np.abs((j - 6) % per - per / 2); d = np.floor(i / 2) * 2 / 12 + np.floor(y / 2) * 2 / (per * .56)
            for lim, c in ((1.0, 1), (.80, 3), (.66, 2), (.50, 0), (.34, 3), (.17, 1)): a = np.where(d < lim, c, a)
            a = np.where((d >= 1.0) & (d < 1.17) & (np.floor(i / 2) % 2 == 0), 2, a); x2 = np.abs(i - 11); y2 = np.abs(y - per / 2); a = np.where((x2 + y2 < 4) & (d > 1.17), 2, a); a = np.where((x2 + y2 < 2) & (d > 1.17), 1, a)
        elif lay == 1:
            b_ = np.floor(j / 5).astype(int); y = j % 5; t = np.array([0, 1, 0, 2, 0, 3, 0, 1, 0, 4])[b_ % 10]; bg = np.array([1, 2, 0, 3, 1, 0, 4, 2, 0, 1])[b_ % 10]; fg = np.array([3, 0, 2, 1, 2, 3, 3, 1, 4, 3])[b_ % 10]; x = (i + 3 * (b_ % 2)) % 6; a = np.where(t == 0, bg, np.where(t == 1, np.where(np.abs(x - 2.5) + .5 > y, fg, bg), np.where(t == 2, np.where((x % 2 == 0) & (y > 0), fg, bg), np.where(t == 3, np.where(np.abs(np.abs(x - 2.5) - .5 - np.abs(y - 2)) < 1, fg, bg), np.where((x + y) % 3 == 0, fg, bg))))); a = np.where(y == 4, np.where(t == 0, 2, 0), a)
        else:
            y = (j + 0) % 12; x = i % 12; d = np.abs(x - 5.5) + np.abs(y - 5.5); a = np.where(d < 6, np.where((np.floor(i / 12) + np.floor(j / 12)) % 2 == 0, 1, 4), 0); a = np.where((d >= 5) & (d < 6.5), 2, a); a = np.where(d < 3.2, 3, a); a = np.where(d < 1.6, 0, a)
        if lay != 1:
            a = np.where(bx < 5, 1, a); z = np.abs((j % 6) - 2.5) - .5; a = np.where((bx < 5) & (bx >= 1) & (4 - bx >= z + .5), 3, a); a = np.where(bx == 5, 2, a); a = np.where(bx < 1, 0, a)
        a = np.where(by < 5, 0, a); a = np.where(by == 4, 2, a); a = np.where((by == 2) & (i % 3 > 0), 3, a); c = pal[a]; row = rand(np.floor(v * ny * 3).astype(int), seed=seed); c = sc(c, .84 + .22 * row); fi = np.sin(v * ny * 6 * math.pi) * .5 + .5; n = q.fbm(5, 4, .6, seed); c = sc(c, (.90 + .10 * fi) * (.86 + .26 * n)); c = mix(c, C('#c9b490') * .9, step(q.fbm(2.2, 4, .6, seed + 3), .62, .8) * .25); c = sc(c, 1 - .45 * step(q.ao, .1, .85)); L = P.Now.look.dir.astype(np.float32); del sx
        return dict(c=c, h=.0012 * fi, rough=.95, emit=c * P.Now.look.sun * (.05 * np.clip(-(q.N @ L), 0, 1) / math.pi)[:, None])
    _M[k] = Mat(k, f, avg=pal.mean(0) * .8, rough=.95, spec=.05); _M[k].dens = 1.25; return _M[k]


def drape(b, x0, x1, y, z, seed, front, back, r=.045, nu=4, wave=.02, fringe=True, wind=.0, lean=0.0):
    """Rug over a pole at (y, z): long side to −y."""
    m = rug(seed); w = x1 - x0; rr = np.random.default_rng(seed); ph = rr.uniform(0, 6); L = front + back + math.pi * r; S_ = np.r_[0, front * .33, front * .66, front, front + math.pi * r * .5, front + math.pi * r, L]
    def at(u, s):
        wv = wave * math.sin(u * 7 + ph) * min(1, max(0, (front - s) / front) + .15); x = x0 + w * u + .012 * math.sin(s * 3 + ph)
        if s < front: return (x, y - r - .006 + wv - lean * (front - s), z - (front - s))
        if s < front + math.pi * r: a = (s - front) / r; return (x, y - math.cos(a) * r, z + math.sin(a) * (r + .006))
        return (x, y + r + .006 + wv, z - (s - front - math.pi * r))
    sid = b._sid()
    with b.moving(wind=wind):
        for j in range(len(S_) - 1):
            for i in range(nu): u0, u1 = i / nu, (i + 1) / nu; q = (at(u0, S_[j]), at(u1, S_[j]), at(u1, S_[j + 1]), at(u0, S_[j + 1])); uv = ((u0, S_[j] / L), (u1, S_[j] / L), (u1, S_[j + 1] / L), (u0, S_[j + 1] / L)); b.face(q, m, uv, .5, False, sid); b.face([(p[0], p[1] + (.008 if S_[j] < front else -.008), p[2] - .004) for p in q[::-1]], m, uv[::-1], .5, False, sid + 1)
        if fringe:
            wl = P.plain('wool', '#e6dabd', .95, .05, vary=.15, scale=30); n = int(w / .055)
            for i in range(n): u = (i + .5) / n; p = np.array(at(u, 0)); e = p + (rr.uniform(-.012, .012), rr.uniform(-.008, .004), -.075); b.face((p + (-.014, 0, 0), e + (-.004, 0, 0), e + (.004, 0, 0), p + (.014, 0, 0)), wl)


def rolled(b, p, q, r, seed, n=9):
    """Rug rolled up: its pattern runs round the roll, a spiral on the ends."""
    p, q = np.asarray(p, float), np.asarray(q, float); m = rug(seed); d = q - p; L = np.linalg.norm(d); d /= L; u = np.cross(d, (0, 0, 1.0)) if abs(d[2]) < .9 else np.array([1.0, 0, 0]); u /= np.linalg.norm(u); w = np.cross(d, u); A = np.arange(n) * 2 * math.pi / n; pt = lambda e, a, k=1.0: e + (u * math.cos(a) + w * math.sin(a)) * r * k; sid = b._sid()
    for i in range(n): a, c = A[i], A[i] + 2 * math.pi / n; b.face((pt(p, a), pt(p, c), pt(q, c), pt(q, a)), m, ((0, i / n * .4), (0, (i + 1) / n * .4), (1, (i + 1) / n * .4), (1, i / n * .4)), .5, False, sid)
    sp = _spiral(); b.face([pt(q, a) for a in A], sp, [(.5 + .5 * math.cos(a), .5 + .5 * math.sin(a)) for a in A]); b.face([pt(p, a) for a in A[::-1]], sp, [(.5 + .5 * math.cos(a), .5 + .5 * math.sin(a)) for a in A[::-1]])


def _spiral():
    if 'spiral' in _M: return _M['spiral']
    def f(q): x, y = q.uv[:, 0] * 2 - 1, q.uv[:, 1] * 2 - 1; d = np.hypot(x, y); t = np.arctan2(y, x) / (2 * math.pi); k = (d * 5.5 - t) % 1; c = mix(C('#c8b28a'), C('#7a2a20'), step(np.abs(k - .5), .22, .12)); c = sc(c, .35 + .65 * step(np.abs(k), .02, .14)); return dict(c=sc(c, .7 + .3 * d), h=.004 * step(np.abs(k), .02, .2), rough=.95)
    _M['spiral'] = Mat('rollend', f, avg='#8a6a4a', rough=.95, spec=.05); return _M['spiral']


def carpet_rack():
    b = B('carpet_rack', 51); wd = P.timber('racktimber', '#8a6642', .55, 4); wl = P.timber('polewood', '#a5794a', .3, 6)
    for x in (-1.62, 1.62): b.tube([(x, -.52, 0), (x, -.04, 1.92)], [.040, .034], wd, 6, True); b.tube([(x, .56, 0), (x, .02, 1.96)], [.040, .034], wd, 6, True); b.tube([(x, -.36, .66), (x, .40, .66)], .022, wd, 5, True)
    b.tube([(-1.95, -.01, 1.88), (1.95, .0, 1.87)], .034, wl, 7, True); b.tube([(-1.90, -.42, .80), (1.90, -.42, .80)], .026, wl, 6, True)
    drape(b, -1.52, -.62, -.01, 1.90, 0, 1.52, .62, wind=.04); drape(b, -.56, .42, .0, 1.90, 4, 1.40, .70, wind=.04); drape(b, .50, 1.50, .0, 1.90, 2, 1.56, .60, wind=.04)
    drape(b, -1.10, -.30, -.42, .82, 1, .62, .40, .036, 3, .012); drape(b, .10, 1.06, -.42, .82, 5, .58, .42, .036, 3, .012)
    for i, (x, y, l, r, s, t) in enumerate(((1.92, -.30, 1.45, .10, 3, .10), (2.12, -.10, 1.30, .09, 0, .03), (2.05, .16, 1.55, .11, 1, -.05))): rolled(b, (x, y, .02), (x + t, y + .32, l), r, s, 9)
    for i, s in enumerate((2, 5, 0, 3, 4)): z = .06 + .062 * i; m = rug(s); w, d = .82 - .02 * (i % 3), .54 - .02 * (i % 2); P.rbox(b, -2.42 - w / 2 + .012 * i, -2.42 + w / 2 + .012 * i, -.10 - d / 2, -.10 + d / 2, z, z + .058, m, .022)
    P.rbox(b, -2.90, -1.96, -.42, .22, 0, .06, wd, .006); b.extras = dict(kind='prop'); return b


# ==================================================================================================== tea on the terrace
def etched(name='copperplate', c='#c4703a'):
    base = C(c)
    def f(q): x, y = q.uv[:, 0] * 2 - 1, q.uv[:, 1] * 2 - 1; d = np.hypot(x, y); t = np.arctan2(y, x) / (2 * math.pi) % 1; n = q.fbm(8, 4, .6, 2); hm = q.fbm(26, 2, .5, 3); k = step(np.abs(d - .86), .010, .005) + step(np.abs(d - .62), .010, .005) + step(np.abs(d - .34), .010, .005); a = np.abs((t * 16) % 1 - .5) * 2; k = np.maximum(k, step(np.abs(d - (.74 + .08 * (1 - a * 2) * 1.0)), .012, .005)); a = np.abs((t * 8) % 1 - .5) * 2; k = np.maximum(k, step(np.abs(d - (.60 - .24 * a ** 1.4)), .012, .005)); c = sc(np.broadcast_to(base, (q.n, 3)), (.72 + .5 * n) * (.92 + .16 * hm)); c = mix(c, C('#5a2c18') * .8, np.clip(k, 0, 1) * .75); c = mix(c, C('#6a8a70') * .6, step(n, .62, .8) * .2); return dict(c=c, h=.0008 * hm - .0006 * np.clip(k, 0, 1), rough=.30)
    return Mat(name, f, avg=base * .85, rough=.30, spec=1.1)


def tray(b, x, y, z, r, m, n=20):
    A = np.arange(n) * 2 * math.pi / n; sid = b._sid(); cop = copper(); [b.face(((x + r * math.cos(A[i]), y + r * math.sin(A[i]), z + .03), (x + r * .93 * math.cos(A[i]), y + r * .93 * math.sin(A[i]), z), (x + r * .93 * math.cos(A[i] + 2 * math.pi / n), y + r * .93 * math.sin(A[i] + 2 * math.pi / n), z), (x + r * math.cos(A[i] + 2 * math.pi / n), y + r * math.sin(A[i] + 2 * math.pi / n), z + .03)), cop, None, .5, False, sid) for i in range(n)]
    [b.face(((x + r * math.cos(A[i] + 2 * math.pi / n), y + r * math.sin(A[i] + 2 * math.pi / n), z + .03), (x + r * .97 * math.cos(A[i] + 2 * math.pi / n), y + r * .97 * math.sin(A[i] + 2 * math.pi / n), z - .012), (x + r * .97 * math.cos(A[i]), y + r * .97 * math.sin(A[i]), z - .012), (x + r * math.cos(A[i]), y + r * math.sin(A[i]), z + .03)), cop, None, .5, False, sid + 1) for i in range(n)]
    b.face([(x + r * .93 * math.cos(a), y + r * .93 * math.sin(a), z) for a in A], m, [(.5 + .5 * math.cos(a), .5 + .5 * math.sin(a)) for a in A])


def copper(): return P.plain('copperware', '#b96a3a', .32, 1.0, vary=.25, scale=9, edge=.7)
def silver(): return P.plain('teasteel', '#b9bcc0', .22, 1.1, vary=.08)
def china(): return P.plain('chinaware', '#f0ebe0', .25, .7, vary=.04)


def teaglass(b, x, y, z):
    """Tulip glass with tea on a saucer."""
    ch, te = china(), P.plain('teared', '#b4430f', .12, .9, .3, vary=.05, emit=.10); gl = P.plain('teaclear', '#dcd6c8', .10, 1.2, .3, vary=.03)
    with b.at(x=x, y=y, z=z): P.turn(b, [(.030, 0), (.058, .010), (.046, .010), (0, .007)], ch, 9); P.turn(b, [(.018, .010), (.029, .032), (.030, .046), (.022, .072), (.026, .092)], te, 7); P.turn(b, [(.026, .092), (.031, .108), (.026, .108), (0, .094)], gl, 7)


def cushion(b, x, y, z, w, d, h, m, rot=0, n=5, tilt=0):
    """Stuffed cushion with pinched corners."""
    with b.at(x=x, y=y, z=z, rot=rot, rx=tilt):
        def f(sg):
            def g(u, v): a, c = 2 * u - 1, 2 * v - 1; e = (1 - a ** 4) * (1 - c ** 4); p = 1 - .09 * (a * a * (1 - c * c) + 0) ; q = 1 - .09 * (c * c * (1 - a * a)); return (w / 2 * a * (1 - .07 * (1 - c * c) * abs(a) ** 6), d / 2 * c * (1 - .07 * (1 - a * a) * abs(c) ** 6), h * .5 + sg * h * .5 * max(0, e) ** .55)
            return g
        b.sheet(f(1), n, n, m); b.sheet(lambda u, v: f(-1)(1 - u, v), n, n, m)


def floor_table():
    """Low copper table on a rug between cushions: tea, two pots on top of each other, a plate of grapes, bread."""
    b = B('floor_table', 52); m = rug(0, 40, 64); fl = lambda u, v: (-1.30 + 2.60 * v, .86 - 1.72 * u, .012 + .006 * math.sin(v * 9) * math.sin(u * 5)); b.sheet(fl, 4, 6, m); wl = P.plain('wool', '#e6dabd', .95, .05, vary=.15, scale=30)
    for s in (-1, 1):
        for i in range(24): y = -.82 + 1.64 * i / 23; b.face(((s * 1.30, y - .016 * s, .012), (s * 1.39, y - .004 * s, .006), (s * 1.39, y + .004 * s, .006), (s * 1.30, y + .016 * s, .012)), wl)
    wd = P.timber('tablewood', '#6a4128', .2, 3); zt = .33
    for i in range(6): a = i * math.pi / 3; b.tube([(.29 * math.cos(a + .5), .29 * math.sin(a + .5), .01), (.29 * math.cos(a - .5), .29 * math.sin(a - .5), zt - .01)], .015, wd, 4); b.tube([(.29 * math.cos(a - .5), .29 * math.sin(a - .5), .01), (.29 * math.cos(a + .5), .29 * math.sin(a + .5), zt - .01)], .015, wd, 4)
    tray(b, 0, 0, zt, .47, etched(), 22); cp, st, ch = copper(), silver(), china()
    for x, y in ((-.28, -.14), (.02, -.31), (.30, -.05), (-.10, .28)): teaglass(b, x, y, zt)
    with b.at(x=.05, y=.02, z=zt): P.turn(b, [(.075, 0), (.105, .02), (.110, .07), (.085, .115), (.070, .12)], st, 12); P.turn(b, [(.062, .12), (.082, .14), (.080, .18), (.045, .205), (.02, .212), (.016, .232), (0, .238)], ch, 11); b.tube([(-.10, 0, .05), (-.155, 0, .09), (-.185, 0, .135)], [.017, .012, .008], st, 5); b.tube([(.075, 0, .19), (.135, 0, .185), (.135, 0, .13), (.08, 0, .14)], .008, ch, 4); b.tube([(-.076, 0, .155), (-.115, 0, .175), (-.135, 0, .20)], [.012, .009, .006], ch, 5); b.tube([(.10, 0, .10), (.165, 0, .095), (.165, 0, .03), (.105, 0, .03)], .009, st, 4)
    gp = PO.berries('grape_dk', '#3a1734', '#5f2a52'); PO.dish(b, .22, .22, zt + .004, .10, 5, 4); b.blob(.215, .315, zt + .045, .070, .055, .040, gp, 4, .3, 8, 5)
    br = P.plain('bread', '#c98a45', .8, .15, vary=.35, scale=10, edge=.4)
    for i, (x, y) in enumerate(((-.22, .12), (-.30, .05), (-.26, .13))): b.tube([(x + .055 * math.cos(a), y + .055 * math.sin(a), zt + .018 + .02 * i) for a in np.arange(9) * 2 * math.pi / 9], .017, br, 5, closed=True)
    for i, (x, y, w, d, h, s, rot, t) in enumerate(((-.86, -.36, .56, .56, .17, 1, 12, 0), (-.80, .42, .54, .54, .17, 4, -9, 0), (.86, .34, .56, .56, .17, 2, 8, 0), (.84, -.40, .54, .54, .17, 3, -14, 0), (-1.12, .10, .46, .40, .15, 5, 90, 62))): cushion(b, x, y, .02, w, d, h, rug(s), rot, 5, t)
    PO.vessel(b, 1.18, -.02, 0, .40, PO.JUG, .37, PO.ware(8), 12, 1, 30); b.extras = dict(kind='prop'); return b


# ==================================================================================================== iron and wood
def lantern_post():
    """Crooked post on a block of tuff with a lantern of iron and glass; a second one hangs lower."""
    b = B('lantern_post', 53); wd = P.timber('postwood', '#7d5c3e', .6, 5); ir = P.plain('forged', '#33302e', .5, .5, vary=.15, scale=8, edge=.6); gl = P.lampglass('lanternglass', '#ffca7a', 6.0); tf = tuffstone('basetuff'); stone(b, 0, 0, .10, .27, .25, .22, tf, 4, 74, flat=True)
    b.tube([(0, 0, .1), (.012, 0, .9), (-.012, .004, 1.8), (.0, 0, 2.62)], [.062, .056, .050, .044], wd, 7, True)
    def lamp(x, y, z, s):
        with b.at(x=x, y=y, z=z):
            b.tube([(0, 0, 0), (0, 0, -.07 * s)], .006, ir, 3); P.turn(b, [(.0, -.07 * s), (.03 * s, -.09 * s), (.105 * s, -.15 * s), (.125 * s, -.17 * s), (.11 * s, -.175 * s)][::-1], ir, 6); P.turn(b, [(.070 * s, -.40 * s), (.098 * s, -.175 * s)], gl, 6); P.turn(b, [(0, -.445 * s), (.05 * s, -.43 * s), (.082 * s, -.405 * s), (.070 * s, -.40 * s)], ir, 6)
            for i in range(6): a = i * math.pi / 3; b.tube([(.073 * s * math.cos(a), .073 * s * math.sin(a), -.40 * s), (.101 * s * math.cos(a), .101 * s * math.sin(a), -.175 * s)], .006, ir, 3)
        b.light(x, y, z - .30 * s, '#ffb863', .5, .05)
    b.tube([(.0, 0, 2.50), (-.10, -.18, 2.62), (-.20, -.42, 2.60), (-.22, -.52, 2.48), (-.20, -.50, 2.42)], .013, ir, 5); b.tube([(0, 0, 2.10), (-.09, -.17, 2.24), (-.17, -.36, 2.50)], .009, ir, 4); lamp(-.21, -.50, 2.44, 1.15); b.tube([(0, 0, 1.86), (.10, -.10, 1.94), (.22, -.20, 1.92), (.25, -.23, 1.84)], .011, ir, 5); lamp(.25, -.23, 1.86, .9); [b.tube([(.066 * math.cos(a), .066 * math.sin(a), z) for a in np.arange(7) * 2 * math.pi / 7], .010, ir, 3, closed=True) for z in (2.06, 2.50, 1.86)]
    b.extras = dict(kind='prop'); return b


def planked(m, joints, gap=.009):
    """The same wood, but made of several boards: every board with its own grain and tone, a dark gap between them (v of the uv = metres)."""
    f0 = m.f
    def f(q):
        v = q.uv[:, 1]; k = sum((v > j).astype(int) for j in joints); q2 = copy.copy(q); q2.rnd = (q.rnd + .383 * k) % 1.0; d = f0(q2); e = np.min([np.abs(v - j) for j in joints], 0); g = step(e, gap, gap * .45); d['c'] = sc(sc(d['c'], .86 + .20 * ((k * .618) % 1.0)), 1 - .82 * g); d['h'] = d.get('h', 0) - .006 * g; return d
    n = copy.copy(m); n.f = f; n.name = m.name + '_planks'; return n


def ox_cart():
    """Old ox cart: two heavy wheels of planks with iron tyres, a long forked beam that rests on the ground, side stakes, a load of pumpkins and straw."""
    b = B('ox_cart', 54); w1, w2 = P.timber('cartwood', '#7c5a3c', .75, 8), planked(P.timber('cartwheel', '#6e4e34', .75, 3), (.79, 1.20)); ir = P.plain('rustiron', '#6b4430', .8, .3, vary=.3, scale=12, edge=.5); R = .62
    for s in (-1, 1):
        with b.at(x=.15, y=s * .72, z=R, rx=90, rot=0):
            n = 20; A = np.arange(n) * 2 * math.pi / n; t = .055
            for sg in (-1, 1): q = [(R * .95 * math.cos(a), R * .95 * math.sin(a), sg * t) for a in A]; b.face(q if sg > 0 else q[::-1], w2, [(p[0], (p[1] + 1) * 1.0) for p in (q if sg > 0 else q[::-1])], .3)
            P.turn(b, [(R * .95, -t), (R, -t), (R, t), (R * .95, t)], ir, n); P.turn(b, [(.13, -t - .001), (.13, -.13), (.07, -.15), (0, -.15)][::-1], w1, 9); P.turn(b, [(.13, t), (.13, .13), (.07, .15), (0, .15)], w1, 9)
            for y in (-.30, .30): [P.rbox(b, -.42, .42, y - .045, y + .045, sg * t - (.03 if sg < 0 else 0), sg * t + (.03 if sg > 0 else 0), w1, .006) for sg in (-1, 1)]
    b.tube([(.15, -.86, R), (.15, .86, R)], .055, w1, 7, True)
    top = R + .10; L0, L1 = 1.35, -1.05
    for s in (-1, 1): b.tube([(L0, s * .46, top + .10), (.15, s * .42, top), (-1.1, s * .20, top - .20), (-2.55, s * .045, .16)], [.055, .06, .055, .045], w1, 6, True)
    b.tube([(-2.35, .0, .20), (-2.85, 0, .06)], [.06, .05], w1, 6, True); b.tube([(-2.62, -.46, .13), (-2.62, .46, .13)], [.05, .05], w1, 6, True)
    for i in range(5): y = -.40 + .20 * i; P.beam(b, (L1, y, top + .085 - .30 * 0), (L0 - .04, y, top + .175), .185, .035, w1, r=.006)
    for x in (L1 + .05, .15, L0 - .10): P.beam(b, (x, -.56, top + .05 + .038 * (x - L1)), (x, .56, top + .05 + .038 * (x - L1)), .07, .06, w1, r=.006)
    for x in (L1 + .08, -.45, .15, .75, L0 - .12):
        for s in (-1, 1): z = top + .12 + .038 * (x - L1); b.tube([(x, s * .52, z - .1), (x - .01, s * .60, z + .46)], [.022, .017], w1, 5, True)
    for s in (-1, 1): P.beam(b, (L1, s * .575, top + .42), (L0 - .02, s * .575, top + .50), .10, .028, w1, r=.005)
    st = PO.straw('strawload'); deck = lambda x: top + .098 + .0375 * (x - L1)
    def straw(x, y): u, v = min(1, max(0, (x - L1 + .02) / (L0 - L1 + .02))), min(1, max(0, (y + .53) / 1.06)); return deck(x) + (.21 + .035 * math.sin(u * 9 + v * 4) + .02 * math.sin(x * 21 + y * 17)) * min(1, math.sin(math.pi * v) ** .55) * min(1, 7 * min(u, 1 - u) + .12)
    b.sheet(lambda u, v: (L1 - .02 + (L0 - L1 + .02) * u + .03 * math.sin(v * 23), -.53 + 1.06 * v + .03 * math.sin(u * 31), straw(L1 - .02 + (L0 - L1 + .02) * u, -.53 + 1.06 * v)), 11, 7, st); r = np.random.default_rng(4); E_ = [(r.uniform(L1, L0), s * r.uniform(.40, .54)) for _ in range(34) for s in (-1, 1)] + [(L1 + r.uniform(-.02, .15), r.uniform(-.5, .5)) for _ in range(20)]
    PO.straws(b, [(x, y, straw(x, y) + .008) for x, y in E_], P.plain('strawstalk', '#c9a254', .8, .2, vary=.35, scale=20), (.10, .28), 5, .006, .8)
    o, y_, g = PO.pumpkinskins()
    PO.heap(b, ((-.72, -.23, .20, o, -10), (-.74, .20, .19, y_, 8), (-.31, .00, .23, o, 0), (.10, -.25, .20, y_, -8), (.12, .20, .21, o, 10), (.55, -.04, .22, g, 0), (.97, -.22, .19, o, -8), (.95, .21, .20, y_, 6), (-.56, .00, .19, g, 6), (.31, .00, .20, o, -6), (.77, .10, .17, y_, 10)), straw)
    stone(b, .74, -.72, .07, .13, .10, .10, tuffstone('basetuff'), 9, 34); b.extras = dict(kind='prop'); return b


def soot(name='ovenclay', color='#c08a5e'):
    """Clay mixed with straw, smoothed by hand; black above the mouth."""
    base = C(color)
    def f(q):
        n = q.fbm(3.0, 5, .62, 1); fi = q.fbm(34, 4, .62, 2); st = step(q.fbm((60, 60, 18), 2, .5, 3), .62, .72); c = sc(np.broadcast_to(base, (q.n, 3)), (.76 + .38 * n) * (.86 + .24 * fi)); c = mix(c, C('#dcbf83'), st * .35); cr, e, r, _ = cells(q.P + .05 * n[:, None], .30, .9, 4); c = sc(c, 1 - .55 * step(e, .006, .001)); d = np.hypot(q.x, (q.z - .55) * .8); k = step(d + .22 * (n - .5), .62, .24) * step(q.y, .1, -.2) * step(q.z, .30, .60); c = mix(c, C('#1b1512'), k * .92); c = sc(c, 1 - .5 * step(q.ao, .05, .8)); return dict(c=c, h=.012 * n + .003 * fi - .006 * step(e, .006, .001), rough=.95)
    return Mat(name, f, avg=base * .8, rough=.95, spec=.08)


def rock_oven():
    """Domed bread oven of clay on a bench of tuff blocks; fire inside, wood and a peel beside it, bread on a cloth."""
    b = B('rock_oven', 55); cl, tf = soot(), tuffstone('ovenstone', '#d9c3a2', '#c99f7f'); r = np.random.default_rng(3); R, zb = .80, .42
    for lay in range(2):
        x = -1.05 + .10 * lay; z0, z1 = .21 * lay, .21 * (lay + 1)
        while x < 1.0:
            w = r.uniform(.30, .46); w = min(w, 1.05 - x) if 1.05 - x - w > .16 else 1.05 - x; hewn(b, x + .004, x + w - .004, -.92, -.60, z0 + .004, z1 - .004, tf, r); x += w
    for s in (-1, 1): [hewn(b, s * 1.05 - (.30 if s > 0 else 0), s * 1.05 + (.30 if s < 0 else 0), y, y + .48, 0 + .21 * k, .21 + .21 * k - .006, tf, r) for k in range(2) for y in (-.60, -.10, .40)]
    b.quad((-1.02, -.88, zb), (1.02, -.88, zb), (1.02, .90, zb), (-1.02, .90, zb), cl)
    nu, nv = 18, 6; mouth = lambda a: 0
    def dome(i, j): a = -math.pi / 2 + (i + .5) * 2 * math.pi / nu; e = j / nv * math.pi / 2; w = 1 + .02 * math.sin(3 * a + j); return (R * w * math.cos(a) * math.cos(e) ** .85, .06 + R * w * math.sin(a) * math.cos(e) ** .85, zb + .74 * math.sin(e) ** .95)
    sid = b._sid()
    for j in range(nv):
        for i in range(nu):
            if j < 2 and i in (nu - 1, 0, nu - 2) and False: continue
            b.face((dome(i, j), dome(i + 1, j), dome(i + 1, j + 1), dome(i, j + 1)), cl, None, .5, False, sid)
    # the mouth: a raised arch with the dark inside and a glow of embers
    A = np.linspace(0, math.pi, 9); o = [(.30 * math.cos(a), .34 * math.sin(a)) for a in A]; p = [(.40 * math.cos(a), .45 * math.sin(a)) for a in A]; y0, y1 = -.86, -.60; sid = b._sid()
    for i in range(8):
        b.face([(p[i][0], y0, zb + p[i][1]), (o[i][0], y0, zb + o[i][1]), (o[i + 1][0], y0, zb + o[i + 1][1]), (p[i + 1][0], y0, zb + p[i + 1][1])][::-1], cl, None, .5, False, sid); b.face([(p[i][0], y0, zb + p[i][1]), (p[i + 1][0], y0, zb + p[i + 1][1]), (p[i + 1][0], y1 + .06, zb + p[i + 1][1]), (p[i][0], y1 + .06, zb + p[i][1])][::-1], cl, None, .5, False, sid + 1); b.face([(o[i][0], y0, zb + o[i][1]), (o[i][0], y1 - .02, zb + o[i][1]), (o[i + 1][0], y1 - .02, zb + o[i + 1][1]), (o[i + 1][0], y0, zb + o[i + 1][1])][::-1], cl, None, .5, False, sid + 2)
    em = embers(); b.face([(x, y1 - .015, zb + z) for x, z in o][::-1] + [], em, [(x / .6 + .5, z / .34) for x, z in o][::-1])
    for i, (a, L) in enumerate(((8, .62), (-6, .58), (3, .66), (12, .60), (-10, .64))): x = 1.36 + .13 * (i % 3) - .06 * (i // 3); z = .065 + .115 * (i // 3); log(b, (x, -.55 + .02 * i, z), (x + math.sin(math.radians(a)) * L, -.55 + L, z + .01), .058, i)
    wd = P.timber('peel', '#a5794a', .35, 2); b.tube([(-1.32, -.62, .02), (-1.02, .02, 1.42)], .017, wd, 5, True); P.beam(b, (-1.03, .00, 1.38), (-.93, .22, 1.78), .20, .014, wd, (0, 1, 0), .004)
    br = P.plain('bread', '#c98a45', .8, .15, vary=.35, scale=10, edge=.4); ct = P.cloth('breadcloth', '#e9dfc8', '#b8432f', 'thin', 9, soft=.1); b.sheet(lambda u, v: (.50 + .46 * u, -.90 + .34 * v, zb + .006 + .006 * math.sin(u * 8)), 3, 2, ct)
    for x, y in ((.62, -.76), (.84, -.72)): P.spheroid(b, x, y, zb + .04, .115, br, 10, 5, .42)
    PO.vessel(b, -1.40, -.40, 0, .46, PO.JAR, .36, PO.ware(1), 12, 2, 20); b.extras = dict(kind='prop'); return b


def embers():
    def f(q): x, y = q.uv[:, 0] * 2 - 1, q.uv[:, 1]; n = q.fbm(16, 4, .6, 2); k = step(y + .35 * (n - .5) + .18 * x * x, .42, .05); c = np.broadcast_to(C('#0d0a08'), (q.n, 3)).copy(); e = mix(C('#2a0a04') * .5, C('#ffb23c'), np.clip(k * (.35 + 1.0 * n), 0, 1)); return dict(c=c, h=0 * n, rough=.95, emit=e * (k * 2.4)[:, None] + C('#3a1206') * .35 * step(y, 1, .2)[:, None])
    return Mat('embers', f, avg='#5a2a12', rough=.95, spec=0)


def log(b, p, q, r, seed=0, n=7):
    bk = PO.deadbark('logbark', '#8a7058', '#3d2e22'); en = _logend(); p, q = np.asarray(p, float), np.asarray(q, float); PO.branch(b, [p, (p + q) / 2 + (0, 0, .004), q], [r, r * .97, r * .94], bk, n); d = (q - p) / np.linalg.norm(q - p); u = np.cross(d, (0, 0, 1.0)); u /= np.linalg.norm(u); w = np.cross(u, d); A = np.arange(n) * 2 * math.pi / n
    for e, s in ((q, 1), (p, -1)): f = [e + (u * math.cos(a) + w * math.sin(a)) * r * .97 for a in A]; t = [(.5 + .5 * math.cos(a), .5 + .5 * math.sin(a)) for a in A]; nrm = np.cross(f[1] - f[0], f[2] - f[1]); ok = (nrm @ d) * s > 0; b.face(f if ok else f[::-1], en, t if ok else t[::-1])


def _logend():
    if 'logend' in _M: return _M['logend']
    def f(q): x, y = q.uv[:, 0] * 2 - 1, q.uv[:, 1] * 2 - 1; d = np.hypot(x * 1.05 + .06, y); n = q.fbm(12, 3, .6, 1); rg = np.sin((d + .06 * n) * 34) * .5 + .5; c = sc(mix(C('#c79a62'), C('#94683c'), rg * .6), .8 + .3 * n); c = mix(c, C('#4a3524'), step(d, .88, .97)); a = np.arctan2(y, x); c = sc(c, 1 - .5 * step(np.abs(np.sin(a * 1.5 + .6)), .035, .0) * step(d, .1, .3)); return dict(c=c, h=.001 * rg, rough=.9)
    _M['logend'] = Mat('logend', f, avg='#a87c4c', rough=.9, spec=.1); return _M['logend']


def ladder_wood():
    """Ladder of two poles with rungs that were cut in and tied; leans to +y."""
    b = B('ladder_wood', 56); wd = PO.deadbark('ladderpole', '#9a8062', '#5a4430'); rp = P.plain('hemp', '#cbb48a', .92, .1, vary=.22, scale=26, edge=.2); H, lean = 3.3, .92; r = np.random.default_rng(2); pt = lambda s, t: np.array([s * (.25 - .035 * t) + .012 * math.sin(t * 5 + s), lean * t - lean / 2, H * t])
    for s in (-1, 1): PO.branch(b, [pt(s, t) for t in (0, .25, .5, .75, 1.0)], [.036, .034, .032, .030, .027], wd, 6)
    for i in range(10): t = .07 + .092 * i; a, c = pt(-1, t) + (-.07, -.024, r.uniform(-.012, .012)), pt(1, t) + (.07, -.024, r.uniform(-.012, .012)); PO.branch(b, [a, (a + c) / 2 + (0, .0, -.006), c], .019, wd, 5); [b.tube([pt(s, t) + (.0, -.050, .02), pt(s, t) + (.04 * s, 0, .0), pt(s, t) + (0, .040, -.02), pt(s, t) + (-.04 * s, 0, 0)], .008, rp, 3, closed=True) for s in (-1, 1)]
    b.extras = dict(kind='prop'); return b


# ==================================================================================================== signpost, fence
def board(text, name, ground='#e9d9b6', ink='#7a2a1e', w=1.3, h=.24, seed=1, font='BarlowCondensed-700'):
    """Hand painted board (uv 0..1): invented name of a place, a thin border, paint that came off along the grain."""
    k = 'board_' + name
    if k in _M: return _M[k]
    im = LT.canvas(int(w * 460), int(h * 460), ground); W_, H_ = im.size; LT.write(im, text, (W_ * .47, H_ * .52), int(H_ * .60), ink, font, max_width=W_ * .74); a = LT.art(im)[..., :3]; wood = C('#8f7355')
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; c = S.sample(a, u, v, False, 1.0)[:, :3]; g = fbm(np.column_stack([u * w * 1.2, v * h * 26, 0 * u + seed]).astype(np.float32), 1, 4, .62, seed); fi = q.fbm(40, 3, .6, seed); wd = sc(np.broadcast_to(wood, (q.n, 3)), .60 + .7 * g); e = np.minimum(np.minimum(u * w, (1 - u) * w), np.minimum(v, 1 - v) * h); off = step(g * .6 + fi * .4 + .20 * step(e, .03, 0), .62, .68); c = mix(sc(c, .84 + .22 * g), wd, off * .9); c = sc(c, 1 - .35 * step(q.ao, .1, .85)); return dict(c=c, h=-.0008 * off, rough=.8)
    _M[k] = Mat(k, f, avg=C(ground) * .8, rough=.8, spec=.2); _M[k].dens = 2.2; return _M[k]


def signpost_tuff():
    """Two arrow boards on a crooked post that stands in a heap of tuff stones."""
    b = B('signpost_tuff', 57); wd = PO.deadbark('signpole', '#8a7258', '#4a3828'); bk = P.timber('boardback', '#94765a', .6, 3); ir = P.plain('forged', '#33302e', .5, .5, vary=.15, scale=8, edge=.6); PO.branch(b, [(0, 0, -.1), (.015, 0, .8), (-.01, .01, 1.6), (.012, 0, 2.42)], [.062, .056, .050, .044], wd, 8)
    def arrow(z, L, h, dr, m, rot, tilt, y=-.075):
        with b.at(x=0, y=y, z=z, rot=rot, ry=tilt):
            x0, x1 = -L * .38, L * .62; x1 -= .13; o = [(x0, -h / 2), (x1, -h / 2), (x1 + .13, 0), (x1, h / 2), (x0, h / 2), (x0 + .03, 0)]; o = [(x * dr, zz) for x, zz in o]; o = o if dr > 0 else o[::-1]; W_ = L; u0 = -L * .38 if dr > 0 else -L * .62; f = [(x, -.018, zz) for x, zz in o]; b.face(f, m, [((x - u0) / W_, (zz + h / 2) / h) for x, zz in o], .5); b.face([(x, .018, zz) for x, zz in o[::-1]], bk, [(x, zz) for x, zz in o[::-1]], .4)
            for i in range(6): p, q = o[i], o[(i + 1) % 6]; b.face(((p[0], -.018, p[1]), (p[0], .018, p[1]), (q[0], .018, q[1]), (q[0], -.018, q[1])), bk, ((0, 0), (0, .036), (.2, .036), (.2, 0)), .4)
            for zz in (-h * .41, h * .41): b.tube([(0, -.024, zz), (0, -.016, zz)], .009, ir, 5, True)
    arrow(2.12, 1.34, .25, 1, board('BALON TEPESİ', 'balon', '#ead9b2', '#8a2a1c', 1.34, .25, 1), -7, -2); arrow(1.80, 1.26, .23, -1, board('ÇÖMLEKÇİ YOLU', 'comlek', '#2c5a6a', '#f1e6c8', 1.26, .23, 2), 8, 2.5); arrow(1.51, 1.10, .20, 1, board('GÜVERCİN KAYASI', 'guvercin', '#b9512c', '#f4e7c6', 1.10, .20, 3), 12, 1)
    tf = tuffstone('basetuff'); r = np.random.default_rng(5)
    for i, (x, y, z, a, c, h) in enumerate(((-.20, -.10, .10, .20, .17, .15), (.17, -.14, .09, .18, .16, .14), (.02, .20, .10, .21, .17, .14), (-.02, -.24, .06, .13, .11, .09), (.30, .10, .07, .13, .12, .10), (-.33, .12, .06, .12, .11, .09), (.05, .02, .24, .13, .12, .08))): stone(b, x, y, z, a, c, h, tf, 20 + i, 34)
    b.extras = dict(kind='prop'); return b


def rope_fence():
    """Three metres of rope between two short posts (put one after the other: the ropes meet)."""
    b = B('rope_fence', 58); wd = PO.deadbark('fencepole', '#93795c', '#4f3c2b'); rp = P.plain('hemp', '#cbb48a', .92, .1, vary=.22, scale=26, edge=.2); x = -1.5
    PO.branch(b, [(x, 0, -.12), (x + .01, .01, .45), (x - .012, 0, .98)], [.052, .047, .042], wd, 7); b.blob(x - .012, 0, .985, .042, .042, .018, wd, 3, .2, 7, 3); PO.branch(b, [(0.02, .01, -.12), (.0, 0, .45), (.02, .01, .90)], [.045, .042, .038], wd, 7); b.blob(.02, .01, .905, .038, .038, .016, wd, 3, .2, 7, 3)
    for z, sg in ((.86, .10), (.48, .08)):
        for x0, x1 in ((-1.5, .02), (.02, 1.5)): b.tube(P.rope((x0, -.045, z), (x1, -.045, z), sg, 6), .015, rp, 4)
        for q, rr in ((-1.5, .056), (.02, .050)): [b.tube([(q + rr * math.cos(a), rr * math.sin(a), z + dz) for a in np.arange(7) * 2 * math.pi / 7], .014, rp, 3, closed=True) for dz in (-.012, .014)]
    b.extras = dict(kind='prop'); return b


# ==================================================================================================== stones
def tuffstone(name='tuffstone', a='#e2cdaa', b_='#d3a48a', dark='#8a6a52'):
    """Tuff: soft pale ash stone with small holes, grains of dark pumice, bands of rose, a crust that weathers off."""
    if name in _M: return _M[name]
    A, B2, D = C(a), C(b_), C(dark)
    def f(q):
        n = q.fbm(2.2, 5, .62, 1); fi = q.fbm(34, 4, .62, 2); band = q.fbm((.8, .8, 4.5), 4, .6, 3); c = mix(sc(np.broadcast_to(A, (q.n, 3)), .80 + .30 * n), B2, step(band, .46, .66) * .75); w, e, r, ce = cells(q.P + .02 * fi[:, None], .055, .9, 4); pit = step(w, .017, .008) * (r > .45); gr = step(w, .010, .004) * (r <= .28); c = sc(c, 1 - .55 * pit); c = mix(c, C('#6f5a4c'), gr * .7); crust = step(n + .25 * q.N[:, 2] + .15 * q.edge, .62, .78); c = mix(c, C('#efe0c4'), crust * .45); li = step(q.fbm(8, 5, .65, 6), .64, .72) * step(q.N[:, 2], -.1, .5); c = mix(c, mix(C('#c98f3c'), C('#9a9a78'), r), li * .5); c = sc(c, .86 + .24 * fi); c = mix(c, D, step(q.ao, .75, .15) * .55); c = mix(c, C('#c9ad88'), step(q.z, .06, 0) * .5); return dict(c=c, h=.020 * n + .004 * fi - .006 * pit, rough=.96)
    _M[name] = Mat(name, f, avg=A * .85, rough=.96, spec=.06); return _M[name]


def basalt():
    """Lava from the cap of a fairy chimney: warm dark grey, full of small bubbles, rust along the old cracks, thin lichen on top, dust of tuff at the foot."""
    if 'basalt' in _M: return _M['basalt']
    def f(q):
        n = q.fbm(2.2, 5, .62, 1); fi = q.fbm(40, 4, .62, 2); mi = q.fbm(9, 5, .64, 3); w, e, r, _ = cells(q.P + .01 * fi[:, None], .026, .95, 4); c = sc(mix(C('#5b534e'), C('#8d8177'), step(.6 * n + .4 * mi, .34, .66)), .70 + .56 * fi); pore = step(w, .0085, .0035) * (r > .35); c = sc(c, 1 - .60 * pore); ru = step(np.abs(q.fbm(1.7, 5, .62, 5) - .5), .040, .012); c = mix(c, C('#8a5a3a'), ru * .45)
        li = step(.65 * mi + .35 * q.fbm(26, 4, .66, 7), .555, .60) * step(q.N[:, 2], -.05, .55); lc = mix(C('#b7b3a0'), C('#c08a3e'), step(q.fbm(2.4, 3, .6, 8), .52, .60)); c = mix(c, sc(lc, .70 + .5 * fi), li * .62); c = mix(c, C('#cdb08a') * .95, np.clip(step(q.z, .16, .0) * .6 + step(n + .5 * q.N[:, 2], .92, 1.1) * .35, 0, .8)); c = mix(c, c * 1.45, q.edge * .55); c = sc(c, 1 - .45 * step(q.ao, .1, .8)); return dict(c=c, h=.016 * n + .010 * mi + .003 * fi - .004 * pore, rough=.88)
    _M['basalt'] = Mat('basalt', f, avg='#6e655e', rough=.88, spec=.18); return _M['basalt']


def _ico(n):
    """Subdivided octahedron: directions and triangles."""
    V = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]; F = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]; P_, T = [], []
    for a, c, d in F:
        A, C_, D_ = (np.array(V[i], float) for i in (a, c, d)); k = {}
        for i in range(n + 1):
            for j in range(n + 1 - i): p = (A * (n - i - j) + C_ * i + D_ * j) / n; k[i, j] = len(P_); P_.append(p / np.linalg.norm(p))
        for i in range(n):
            for j in range(n - i): T.append((k[i, j], k[i + 1, j], k[i, j + 1])); (T.append((k[i + 1, j], k[i + 1, j + 1], k[i, j + 1])) if i + j < n - 1 else None)
    return np.array(P_), T


def stone(b, x, y, z, rx, ry, rz, m, seed=0, n=0, flat=False, cuts=11, soft=.030, rough=.045):
    """Broken stone: a body cut by random planes, edges a little worn, small steps of the layers. (x, y, z) = middle; n: triangles (0: by its size)."""
    from kit_crowd_reduce import reduce
    big = max(rx, ry, rz); n = n or int(np.clip(26 + 270 * (big - .05), 12, 190)); fine = 9 if n > 60 else 6 if n > 20 else 3; r = np.random.default_rng(seed); D, T = _ico(fine); N_ = r.normal(0, 1, (cuts, 3)); N_ /= np.linalg.norm(N_, axis=1, keepdims=True); N_ = np.concatenate([N_, [[0, 0, 1], [0, 0, -1]] if flat else [[.1, .1, 1]]]); h = np.r_[r.uniform(.70, 1.0, cuts), [.80, .80] if flat else [.86]]; k = D @ N_.T; q = np.where(k > .05, h / np.maximum(k, .05), 9.0)
    R = -soft * np.log(np.exp(-np.minimum(q, 3) / soft).sum(1)); R = np.minimum(R, 1.25) * (1 + rough * (fbm((D * 2.2 + seed * 3.7).astype(np.float32), 1, 3, .6, seed) - .5) * 2); Q = D * R[:, None] * (rx, ry, rz); a = r.uniform(0, 6.28); ca, sa = math.cos(a), math.sin(a); Q = Q @ np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]]) + (x, y, z)
    u, i = np.unique(np.round(Q, 6), axis=0, return_inverse=True); T = i.reshape(-1)[np.array(T)]; Q, T = (u, T) if len(T) <= n else reduce(u, T, n); sid = b._sid(); rn = float(r.random())
    for t in T: b.face((Q[t[0]], Q[t[1]], Q[t[2]]), m, None, rn, False, sid)


def hewn(b, x0, x1, y0, y1, z0, z1, m, r, c=.018):
    """Hand cut block with blunt edges."""
    P.rbox(b, x0, x1, y0, y1, z0, z1, m, c)


def tuff_stones_a():
    """Heap that fell from the wall of the valley: blocks up to 80 cm with their crumbs."""
    b = B('tuff_stones_a', 59); m = tuffstone(); r = np.random.default_rng(11)
    for i, (x, y, z, a, c, h) in enumerate(((-.30, .10, .26, .56, .46, .38), (.48, .22, .17, .40, .36, .27), (.22, -.36, .12, .28, .25, .19), (-.92, -.18, .11, .27, .23, .18), (1.02, -.16, .10, .24, .20, .16), (-.46, -.52, .06, .16, .14, .10), (.72, -.52, .05, .13, .12, .09), (-1.20, .24, .06, .15, .13, .10))): stone(b, x, y, z, a, c, h, m, 30 + i)
    for i in range(20): a, d = r.uniform(0, 6.28), r.uniform(.55, 1.45); s = r.uniform(.025, .07); stone(b, d * math.cos(a) * 1.05, d * math.sin(a) * .62 - .08, s * .5, s, s * .85, s * .7, m, 60 + i, 14, rough=.1)
    b.extras = dict(kind='rock'); return b


def tuff_stones_b():
    """Low scatter of stones and gravel for the edge of the trail."""
    b = B('tuff_stones_b', 60); m = tuffstone(); r = np.random.default_rng(12)
    for i, (x, y, z, a, c, h) in enumerate(((-.42, .06, .10, .27, .22, .17), (.10, .16, .07, .20, .17, .13), (.52, -.06, .09, .24, .20, .15), (-.06, -.20, .05, .13, .12, .09), (.86, .14, .05, .13, .11, .09), (-.86, -.10, .05, .14, .11, .08))): stone(b, x, y, z, a, c, h, m, 80 + i)
    for i in range(26): x, y = r.uniform(-1.2, 1.2), r.normal(0, .17); s = r.uniform(.020, .055); stone(b, x, y, s * .5, s, s * .85, s * .7, m, 90 + i, 12, rough=.1)
    b.extras = dict(kind='rock'); return b


def basalt_block():
    """Dark block of lava that rolled down from the cap rock."""
    b = B('basalt_block', 61); m = basalt(); stone(b, 0, .04, .36, .66, .54, .46, m, 5, 260, cuts=10, soft=.022, rough=.05); stone(b, .72, -.22, .13, .24, .20, .18, m, 6); stone(b, -.66, -.30, .09, .18, .15, .12, m, 7); stone(b, .30, -.52, .06, .12, .10, .08, m, 8); b.extras = dict(kind='rock'); return b


# ==================================================================================================== visitors
MODELS = dict(carpet_rack=carpet_rack, floor_table=floor_table, lantern_post=lantern_post, ox_cart=ox_cart, rock_oven=rock_oven, ladder_wood=ladder_wood, signpost_tuff=signpost_tuff, rope_fence=rope_fence,
              tuff_stones_a=tuff_stones_a, tuff_stones_b=tuff_stones_b, basalt_block=basalt_block)
