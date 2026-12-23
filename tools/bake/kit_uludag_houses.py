"""Huts, cable car and camp things of the mountain kit (uludag). Houses: left front corner at the origin, front in the plane y = 0, the
left end (gable) is what the rider sees first. Props: centre at the origin, length along x, front to -y."""
import math
import numpy as np
import kit_street_parts as P
import surf as S
from kit_street_parts import C, Mat, canvas, glyph, mix, rand, sc, step, write
from kit_street_race import CREAM, INK, RED
from kit_uludag_rocks import TAU, blades, rockform
from kit_uludag_wood import T, painted, tubes
from shape import B

BASE = -4.0


def rbox(b, x0, x1, y0, y1, z0, z1, mat, r=.008, skip='', along='x', rnd=None, end=None):
    """Like kit_street_parts.rbox, but thin boards stay plain boxes (12 instead of 44 triangles): houses are seen from further away."""
    d = sorted((x1 - x0, y1 - y0, z1 - z0))
    if d[1] >= .15 and d[0] >= .06 and d[2] >= .3 and not getattr(b, 'lite', False): return P.rbox(b, x0, x1, y0, y1, z0, z1, mat, r, skip, along, rnd, end)
    n = len(b.f); P.rbox(b, x0, x1, y0, y1, z0, z1, mat, 0., skip, along, rnd, end); k = n + sum(c not in skip for c in 'lrfbut')
    for l in (b.f, b.mi, b.uv, b.rn, b.sm): del l[k:]
    b.sm[n:] = [0] * (k - n)


def beam(b, p, q, w, h, mat, up=(0, 0, 1), r=.006, skip='', rnd=None, end=None):
    m, L = P.frame(p, q, up)
    with b.at(m=m): rbox(b, 0, L, -w / 2, w / 2, -h / 2, h / 2, mat, r, skip, 'x', rnd, end)


# ---------------------------------------------------------------------------------------------------- materials
def logwall(name, color='#7a5232', size=.24, seed=0, age=.35):
    """Wall of round logs lying on each other: rounded profile, dark joints, moss chinking, cracks. Runs along the wall."""
    A = C(color); grey = C('#9a8c7a')

    def f(q):
        u = np.where(np.abs(q.NG[:, 0]) > .7, q.P[:, 1], q.P[:, 0]); v = q.z / size + 40; k = np.floor(v); t = v - k; r = rand(k, 0 * k, seed=seed + 1); prof = np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, 1)); from noise import fbm; g = fbm(np.column_stack([u * .7 + r * 30, q.z * 26, k * 0]).astype(np.float32), 1, 4, .6, seed + 2); fi = fbm(np.column_stack([u * 3 + r * 30, q.z * 110, k * 0]).astype(np.float32), 1, 2, .5, seed + 3); crk = step(np.abs(t - .45 - .1 * np.sin(u * 1.1 + r * 20)), .035, .01) * step(fbm(np.column_stack([u * .8, k * 3.3, 0 * k]).astype(np.float32), 1, 3, .5, seed + 4), .48, .6); c = sc(np.broadcast_to(A, (q.n, 3)), (.62 + .62 * g) * (.80 + .4 * r) * (.86 + .28 * fi)); c = mix(c, grey * (.7 + .5 * g)[:, None], step(q.fbm(1.1, 4, .6, seed + 5), .45, .8) * age); c = sc(c, (.30 + .70 * step(prof, .12, .62)) * (1 - .6 * crk)); c = sc(c, 1 - .45 * step(q.ao, .1, .9)); return dict(c=c, h=.05 * prof + .003 * g - .01 * crk, paint=0., rough=.8)
    return Mat(name, f, avg=A * .75, rough=.8, spec=.15)


def shingle(name, color='#8a7258', seed=0, w=.16, h=.24, moss=.4):
    """Roof of split wooden shingles; rows run along x (or y), up the slope. uv in metres: u along the eave, v up the slope."""
    A = C(color)

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; j = np.floor(v / h); r0 = rand(j, 0 * j, seed=seed); x = u / w + r0 * 7; i = np.floor(x); fx, fy = x - i, v / h - j; r = rand(i, j, seed=seed + 1); r2 = rand(i, j, seed=seed + 2); lo = .10 * r2; gap = np.maximum(step(np.minimum(fx, 1 - fx), .06, .02), step(fy, lo + .05, lo)); from noise import fbm; g = fbm(np.column_stack([u * 60, v * 5, r * 9]).astype(np.float32), 1, 3, .6, seed + 3); c = sc(np.broadcast_to(A, (q.n, 3)), (.58 + .75 * r) * (.75 + .5 * g)); c = mix(c, sc(np.broadcast_to(C('#a9a294'), (q.n, 3)), .7 + .5 * g), .5 * step(r2, .35, .8)); m = step(q.fbm(1.0, 5, .62, seed + 4) + .12 * (1 - fy), .76 - .3 * moss, .86 - .3 * moss); c = mix(c, sc(np.broadcast_to(C('#6f8f3c'), (q.n, 3)), .6 + .6 * g), m * .85); c = sc(c, (1 - .72 * gap) * (.80 + .20 * step(fy, .0, .7)) * (1 - .45 * step(q.ao, .1, .9))); return dict(c=c, h=.022 * (1 - fy) + .006 * r - .016 * gap + .006 * m, paint=0., rough=.88)
    return Mat(name, f, avg=A * .75, rough=.88, spec=.12)


class H:
    """Materials of one house."""
    def __init__(s, seed, log='#7a4f2e', trim='#c49a68', shut='#8f2f22', roof='#8a7258'):
        s.r = np.random.default_rng(seed); s.t = T(); s.stone = S.stone(f'hs{seed}', 'rubble', ('#a29d91', '#888378', '#bab4a5', '#777268'), '#8a806e', .30, moss=.25, seed=seed); s.quoin = S.stone(f'hq{seed}', 'ashlar', ('#b9b2a2', '#a8a192', '#c6bfae'), '#8a806e', .5, .3, seed=seed + 1); s.log = logwall(f'hl{seed}', log, .22, seed); s.board = P.timber(f'hb{seed}', log, .35, seed + 2); s.dark = P.timber(f'hd{seed}', '#553a26', .35, seed + 3); s.trim = P.timber(f'ht{seed}', trim, .35, seed + 4); s.shut = P.timber(f'hv{seed}', '#8a6a48', .35, seed + 5, paint=shut, wear=.25); s.white = P.timber(f'hw{seed}', '#b0946c', .3, seed + 6, paint='#f1ead8', wear=.25); s.roof = shingle(f'hr{seed}', roof, seed + 7); s.glass = S.glass(f'hg{seed}', lit=.25, seed=seed); s.leaf = S.leaf(f'hf{seed}', '#3f7a2c', '#7fae48', soft=.4); s.red = S.flat(f'hger{seed}', '#d8301f', .6, .25); s.pink = S.flat(f'hgep{seed}', '#ee6a78', .6, .25); s.iron = s.t.iron


# ---------------------------------------------------------------------------------------------------- parts (in the plane y = 0, front to -y)
def gerani(b, k, x0, x1, y, z, n=None):
    """Flower box full of geraniums."""
    r = b.r; rbox(b, x0, x1, y - .20, y, z - .17, z, k.trim, .012); n = n or int((x1 - x0) * (17 if getattr(b, 'lite', False) else 27))
    for i in range(n):
        x, yy = r.uniform(x0 + .02, x1 - .02), y - r.uniform(.02, .20); d = np.array([r.normal(0, .6), -r.uniform(-.2, 1.1), r.uniform(.1, 1.2)]); d /= np.linalg.norm(d); p = np.array([x, yy, z]) + d * r.uniform(.02, .14); s = r.uniform(.07, .105); a = r.uniform(0, TAU); u = np.array([math.cos(a), .4 * math.sin(a) - .3, math.sin(a)]); u /= np.linalg.norm(u); w = np.cross(d, u); w /= np.linalg.norm(w) + 1e-9; b.quad(p - u * s - w * s * .7, p + u * s - w * s * .7, p + u * s + w * s * .7, p - u * s + w * s * .7, k.leaf)
    for i in range(int(n * .9)):
        x = r.uniform(x0, x1); m = k.red if r.random() < .78 else k.pink; p = np.array([x, y - r.uniform(.03, .26), z + r.uniform(-.06, .22)]); s = r.uniform(.036, .058); t = (p + (0, -s, 0), p + (s, 0, .2 * s), p + (0, 0, s), p + (-s, 0, .2 * s), p + (0, 0, -s)); b.quad(t[4], t[1], t[2], t[3], m)


def window(b, k, x, z, w=.95, h=1.2, y=0., depth=.14, shut=True, box=True, n=2, inset=True):
    """Window with frame, bars, sill, shutters, flower box. Returns its hole."""
    yg = y + depth if inset else y - .015; b.quad((x, yg, z), (x + w, yg, z), (x + w, yg, z + h), (x, yg, z + h), k.glass); f = .06; yf = yg - .05
    for a, e, c, d in ((x, x + f, z, z + h), (x + w - f, x + w, z, z + h), (x + f, x + w - f, z, z + f), (x + f, x + w - f, z + h - f, z + h)): b.box(a, e, yf, yg, c, d, k.white, 'b')
    for i in range(1, n): b.box(x + w * i / n - .025, x + w * i / n + .025, yf, yg, z + f, z + h - f, k.white, 'btu')
    b.box(x + f, x + w - f, yf + .015, yg, z + h * .62, z + h * .62 + .035, k.white, 'blr'); q = .09
    for a, e in ((x - q, x), (x + w, x + w + q)): rbox(b, a, e, y - .055, y + .02, z - .02, z + h + .02, k.trim, .008, 'b', 'z')
    rbox(b, x - q - .05, x + w + q + .05, y - .085, y + .02, z + h, z + h + .12, k.trim, .010, 'b'); rbox(b, x - q - .04, x + w + q + .04, y - .13, y + .02, z - .09, z - .01, k.trim, .010, 'b')
    if shut:
        s = w / 2 + .02
        for a in (x - q - s - .01, x + w + q + .01):
            for i in range(2): rbox(b, a + s * i / 2 + .004, a + s * (i + 1) / 2 - .004, y - .055, y - .02, z - .01, z + h + .02, k.shut, .004, 'bt', 'z')
            for zz in (z + .16, z + h - .26): b.box(a + .02, a + s - .02, y - .075, y - .055, zz, zz + .09, k.shut, 'b')
            b.quad((a, y - .015, z - .01), (a + s, y - .015, z - .01), (a + s, y - .015, z + h + .02), (a, y - .015, z + h + .02), k.dark)
    if box: gerani(b, k, x - .04, x + w + .04, y - .10, z - .02)
    return (x, x + w, z, z + h)


def door(b, k, x, z, w=1.05, h=2.1, y=0., depth=.18, wall=None):
    """Door of heavy boards with a small window. wall: thickness of a wall that is thinner than the door lies deep: the rest of the reveal is closed."""
    yg = y + depth; b.quad((x, yg, z), (x + w, yg, z), (x + w, yg, z + h), (x, yg, z + h), k.dark)
    for i in range(6): a = x + .05 + (w - .1) * i / 6; rbox(b, a + .003, a + (w - .1) / 6 - .003, yg - .05, yg - .01, z + .03, z + h - .05, k.shut, .005, 'b', 'z')
    for zz in (z + .35, z + h - .55): rbox(b, x + .07, x + w - .07, yg - .075, yg - .05, zz, zz + .13, k.trim, .006, 'b')
    b.quad((x + w * .34, yg - .055, z + 1.25), (x + w * .66, yg - .055, z + 1.25), (x + w * .66, yg - .055, z + 1.55), (x + w * .34, yg - .055, z + 1.55), k.glass)
    for a, e in ((x - .13, x), (x + w, x + w + .13)): rbox(b, a, e, y - .06, y + .02, z, z + h + .02, k.trim, .01, 'b', 'z')
    rbox(b, x - .20, x + w + .20, y - .09, y + .02, z + h, z + h + .16, k.trim, .012, 'b'); b.tube([(x + w - .16, yg - .06, z + .95), (x + w - .16, yg - .11, z + 1.0), (x + w - .16, yg - .11, z + 1.12), (x + w - .16, yg - .06, z + 1.17)], .012, k.iron, 5)
    if wall: c = y + wall - .005; b.quad((x, c, z), (x, yg, z), (x, yg, z + h), (x, c, z + h), k.trim, .5); b.quad((x + w, yg, z), (x + w, c, z), (x + w, c, z + h), (x + w, yg, z + h), k.trim, .5); b.quad((x, yg, z + h), (x + w, yg, z + h), (x + w, c, z + h), (x, c, z + h), k.trim, .5)
    return (x, x + w, z, z + h)


def slope(b, x0, x1, y0, z0, y1, z1, mat, k, t=.16, soffit=True, barge=True):
    """One roof slope: eave (y0, z0), ridge (y1, z1), between x0 and x1, with thickness, soffit and barge boards on the left."""
    L = math.hypot(y1 - y0, z1 - z0); o = b.r.uniform(0, 9); q = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z1), (x0, y1, z1)]; uv = [(o, 0), (o + x1 - x0, 0), (o + x1 - x0, L), (o, L)]; front = y1 > y0
    if not front: q, uv = [q[1], q[0], q[3], q[2]], [uv[1], uv[0], uv[3], uv[2]]
    b.face(q, mat, uv, .5); d = [(p[0], p[1], p[2] - t) for p in q]
    if soffit: b.face(d[::-1], k.board, None, .5)
    b.face((d[0], d[1], q[1], q[0]), k.dark, None, .4)
    if barge: beam(b, (x0 + .01, y0, z0 - t * .45), (x0 + .01, y1, z1 - t * .45), .07, t + .13, k.trim); beam(b, (x1 - .01, y0, z0 - t * .45), (x1 - .01, y1, z1 - t * .45), .07, t + .13, k.trim)


def gable_roof(b, k, w, D, h, rise, over=.85, side=.75, t=.15, rafters=True):
    """Saddle roof, ridge along x. h: height of the wall top at front and back."""
    s = rise / (D / 2); zr = h + rise + t; y0, z0 = -over, h - over * s + t; slope(b, -side, w + side, y0, z0, D / 2, zr, k.roof, k, t); slope(b, -side, w + side, D + over, z0, D / 2, zr, k.roof, k, t); tubes(b, (-side - .05, D / 2, zr + .02), (w + side + .05, D / 2, zr + .02), .075, .075, k.dark, k.t.end, 7)
    if rafters:
        n = int((w + 2 * side) / .8)
        for i in range(n + 1): x = -side + .18 + (w + 2 * side - .36) * i / n; beam(b, (x, y0 + .10, z0 - t - .06), (x, .1, h - .05), .09, .13, k.trim)
        for y in (0.06, D * .25, D / 2, D * .75, D - .06): z = h + min(y, D - y) * s - .10; rbox(b, -side + .06, .05, y - .08, y + .08, z - .14, z + .05, k.trim, .012, 'r')
    return z0, zr


def chimney(b, k, x, y, z0, z1, w=.62):
    b.box(x - w / 2, x + w / 2, y - w / 2, y + w / 2, z0, z1, k.stone, 'du'); rbox(b, x - w / 2 - .07, x + w / 2 + .07, y - w / 2 - .07, y + w / 2 + .07, z1, z1 + .12, k.quoin, .02); [b.box(x + a - .05, x + a + .05, y + c - .05, y + c + .05, z1 + .12, z1 + .34, k.stone, 'du') for a in (-w * .4, w * .4) for c in (-w * .4, w * .4)]; rbox(b, x - w / 2 - .10, x + w / 2 + .10, y - w / 2 - .10, y + w / 2 + .10, z1 + .34, z1 + .42, k.quoin, .02)


def firewood(b, k, x0, x1, z0, z1, y=0., d=.42, seed=0):
    """Stack of split logs against a wall."""
    r = np.random.default_rng(seed); z = z0 + .08; j = 0
    b.quad((x0, y - d + .10, z0), (x1, y - d + .10, z0), (x1, y - d + .10, z1 - .05), (x0, y - d + .10, z1 - .05), k.dark)
    while z < z1:
        x = x0 + (.085 if j % 2 else .0) + .08
        while x < x1 - .05:
            q = r.uniform(.078, .105); a = r.uniform(0, TAU); n = 5 if r.random() < .7 else 6; e = r.uniform(-.05, .03); P_ = [(x + q * math.cos(a + TAU * i / n) * 1.05, y - d + e, z + q * math.sin(a + TAU * i / n)) for i in range(n)]; b.face(P_, k.t.end, [((p[0] - x) * 1.5 + .05, (p[2] - z) * 1.5) for p in P_]); P2 = [(p[0], p[1] + .14, p[2]) for p in P_]
            for i in range(n):
                if P_[i][2] + P_[(i + 1) % n][2] > 2 * z - .02: b.face((P_[i], P_[(i + 1) % n], P2[(i + 1) % n], P2[i])[::-1], k.t.bark)
            x += .186
        z += .166; j += 1


def balcony(b, k, x0, x1, z, d=1.15, flowers=True, posts=True):
    """Timber balcony with cut-out boards, brackets and a geranium box along the rail."""
    rbox(b, x0, x1, -d, .02, z - .12, z, k.board, .012, 'b'); n = max(2, int((x1 - x0) / 1.5))
    for i in range(n + 1):
        x = x0 + .08 + (x1 - x0 - .16) * i / n; rbox(b, x - .07, x + .07, -d - .10, .05, z - .28, z - .12, k.trim, .012, 'b'); beam(b, (x, -.02, z - .95), (x, -d + .12, z - .26), .09, .10, k.trim); rbox(b, x - .05, x + .05, -d, -d + .10, z, z + 1.02, k.trim, .01, 'd', 'z')
    for zz in (z + .10, z + .90): rbox(b, x0, x1, -d - .015, -d + .075, zz, zz + .09, k.trim, .010)
    m = int((x1 - x0) / .21)
    for i in range(m): a = x0 + (x1 - x0) * (i + .12) / m; e = a + (x1 - x0) / m * .76; c = (a + e) / 2; q = (e - a) / 2; pr = [(c - q, z + .17), (c + q, z + .17), (c + q, z + .42), (c + q * .35, z + .53), (c + q, z + .64), (c + q, z + .92), (c - q, z + .92), (c - q, z + .64), (c - q * .35, z + .53), (c - q, z + .42)]; y = -d + .02; [b.face([(p[0], y, p[1]) for p in f_], k.board, [(p[1], p[0]) for p in f_], i / m) for f_ in (([pr[0], pr[1], pr[2], pr[3], pr[8], pr[9]], [pr[8], pr[3], pr[4], pr[5], pr[6], pr[7]]) if not getattr(b, 'lite', False) else ([pr[0], pr[1], pr[5], pr[6]],))]; b.quad((e, y + .03, z + .17), (a, y + .03, z + .17), (a, y + .03, z + .92), (e, y + .03, z + .92), k.board, .5 if getattr(b, 'lite', False) else None)
    for xx in (x0, x1 - .06):
        for i in range(5): y = -d + .14 + i * (d - .2) / 5; b.box(xx, xx + .05, y, y + (d - .2) / 5 * .74, z + .06, z + .92, k.board, 'du')
        rbox(b, xx - .01, xx + .07, -d + .08, .02, z + .90, z + .99, k.trim, .01, 'b', 'y')
    if flowers: gerani(b, k, x0 + .06, x1 - .06, -d - .03, z + .84)


def corner_logs(b, k, x, y, z0, z1, size=.22, L=.24, both=True):
    """Ends of the logs crossing at a corner."""
    j = 0
    for i in range(int((z1 - z0) / size)): z = (math.floor(z0 / size) + 1 + i + .5) * size; z < z1 and (tubes(b, (x - L, y + .11, z), (x + .02, y + .11, z), size * .47, size * .47, k.board, k.t.end, 8, caps=(True, False)) if i % 2 else tubes(b, (x + .11, y - L, z), (x + .11, y + .02, z), size * .47, size * .47, k.board, k.t.end, 8, caps=(True, False)))


def lamp(b, k, x, z, y=0.):
    b.tube([(x, y, z), (x, y - .26, z + .06), (x, y - .30, z - .02)], .014, k.iron, 5); b.lathe([(.11, -.10), (.02, -.02)], k.iron, 8, x, y - .30, z); b.lathe([(.0, -.26), (.055, -.24), (.07, -.10)], P.plain('lampglass', '#fff0cc', .3, .4, emit=1.2) if False else S.flat('lampg', '#fff0cc', .3, .05, emit=1.0), 8, x, y - .30, z); b.light(x, y - .34, z - .2, '#ffd2a0', .25)


def stones(b, k, pts, seed):
    for i, (x, y, q) in enumerate(pts): rockform(b, x, y, q * .2, q, q * .8, q * .6, k.t.rock, seed + i, 1, 9, .13, low=-.5)


def side(b, D): return b.at(x=0, y=D, rot=-90)


def closed(b, k, w, D, g, h, rise, lower=(), upper=(), loft=None, seed=1):
    """The right end and the back of a house: seen from the front right, from the valley and in the mirror. lower, upper: windows (distance from the
    front corner, height, width, height, shutters) in the stone and in the timber; loft: one in the gable. Own random numbers: the front stays as it was."""
    with P.apart(b, 9100 + seed):
        with b.at(x=w, y=0, rot=90):
            for z0, z1, m, d, L, tp in ((BASE, g, k.stone, .18, lower, None), (g, h, k.log, .14, upper, [(D / 2, h + rise)])):
                hs = [window(b, k, *q[:4], shut=q[4], box=False) for q in L]; b.wall(0, D, z0, z1, 0, hs, m, d, **(dict(top=tp) if tp else {}))
            for a, e in ((.0, .17), (D - .17, D)): b.box(a, e, -.035, .0, g, h - .05, k.trim, 'bu')
            if g > 1: beam(b, (-.05, -.03, g), (D + .05, -.03, g), .18, .22, k.trim); [b.box(a, a + (.46 if i % 2 else .30), -.035, .0, -.35 + .48 * i, .10 + .48 * i, k.quoin, 'b') for i in range(int((g + .35) / .48)) for a in ((.0),)]
            beam(b, (.1, -.04, h), (D - .1, -.04, h), .10, .16, k.trim)
            if loft: window(b, k, *loft, y=-.02, inset=False, shut=False, box=False)
        b.quad((w, D, BASE), (0, D, BASE), (0, D, g), (w, D, g), k.stone, .5); b.quad((w, D, g), (0, D, g), (0, D, h), (w, D, h), k.log, .5)


# ==================================================================================================== houses
def hut_a():
    """Mountain hut: stone below, dark timber above, balcony with geraniums, firewood under the eaves. 8.4 × 6.4 m, ridge 7.9 m."""
    b = B('hut_a', 201); k = H(201, '#74492a', shut='#2f6a4a'); w, D, g, h, rise = 8.4, 6.4, 2.75, 5.15, 2.15; hs = [window(b, k, 1.0, 1.0, 1.05, 1.15), door(b, k, 3.65, .18), window(b, k, 6.1, 1.0, 1.05, 1.15)]; b.wall(0, w, BASE, g, 0, hs, k.stone, .22); hs = [window(b, k, 1.15, g + .75, .95, 1.2, box=False), door(b, k, 3.7, g + .12, .95, 1.95, wall=.14), window(b, k, 6.25, g + .75, .95, 1.2, box=False)]; b.wall(0, w, g, h, 0, hs, k.log, .14); beam(b, (-.12, -.03, g), (w + .12, -.03, g), .22, .24, k.trim); balcony(b, k, .25, w - .25, g + .10)
    with side(b, D):                                                             # gable end towards the rider
        hs = [window(b, k, 3.75, 1.0, 1.0, 1.15)]; b.wall(0, D, BASE, g, 0, hs, k.stone, .22); hs = [window(b, k, 1.0, g + .80, 1.0, 1.2), window(b, k, 4.4, g + .80, 1.0, 1.2)]; b.wall(0, D, g, h, 0, hs, k.log, .14, top=[(D / 2, h + rise)]); beam(b, (-.12, -.03, g), (D + .12, -.03, g), .22, .24, k.trim); window(b, k, D / 2 - .45, h + .35, .9, .95, y=-.02, inset=False, shut=True, box=False); beam(b, (.1, -.05, h), (D - .1, -.05, h), .12, .16, k.trim)
        firewood(b, k, .30, 3.10, .0, 1.72, seed=3); rbox(b, .16, .30, -.52, .0, -.2, 1.95, k.dark, .01, 'b', 'z'); rbox(b, 3.10, 3.24, -.52, .0, -.2, 1.95, k.dark, .01, 'b', 'z'); q = [(.02, -.80, 1.92), (3.38, -.80, 1.92), (3.38, .0, 2.22), (.02, .0, 2.22)]; b.face(q, k.roof, [(0, 0), (3.36, 0), (3.36, .85), (0, .85)]); b.face([(p[0], p[1], p[2] - .06) for p in q[::-1]], k.board); b.quad((.02, -.80, 1.86), (3.38, -.80, 1.86), (3.38, -.80, 1.92), (.02, -.80, 1.92), k.trim); [b.face([(x, -.80, 1.86), (x, .0, 2.16), (x, .0, 2.22), (x, -.80, 1.92)][::sg], k.trim, None, .5) for x, sg in ((.02, -1), (3.38, 1))]; lamp(b, k, 5.35, 2.25)
        rbox(b, 5.55, 6.15, -.03, -.0, 1.35, 1.75, k.trim, .008); [b.tube([(5.62 + .16 * i, -.05, 1.62), (5.62 + .16 * i, -.07, 1.0)], .012, k.t.beam, 5) for i in range(4)]
    for z in (.55, 1.2, 1.85, 2.45): rbox(b, -.05, .42, -.05, .30, z - .30, z + (.0), k.quoin, .02, 'br'); rbox(b, -.05, .28, -.05, .46, z, z + .33, k.quoin, .02, 'br')
    corner_logs(b, k, 0, 0, g + .15, h); gable_roof(b, k, w, D, h, rise, .95, .80); chimney(b, k, 5.9, 4.2, h + .6, h + rise + 1.25)
    for i, (z, d) in enumerate(((.17, .95), (.0, 1.3))): rbox(b, 3.35 - i * .15, 5.0 + i * .15, -d, .0, z - .5, z, k.quoin, .02, 'b')
    rbox(b, 1.0, 2.6, -.55, -.12, .40, .47, k.trim, .012); [rbox(b, x, x + .08, -.50, -.16, -.3, .40, k.trim, .01) for x in (1.12, 2.40)]; stones(b, k, ((-.2, -.35, .32), (.55, -.4, .22), (8.2, -.4, .34), (5.7, -.35, .2), (-.35, 2.2, .3), (-.4, 5.6, .35)), 2010); blades(b, k.t.grass, [(0, -.12, 0), (w, -.12, 0)], 60, .30, 3); blades(b, k.t.grass, [(-.14, 0, 0), (-.14, D, 0)], 50, .30, 4, (-.5, 0, 0))
    closed(b, k, w, D, g, h, rise, [(3.9, 1.0, 1.0, 1.1, False)], [(1.0, g + .80, .95, 1.2, True), (4.3, g + .80, .95, 1.2, True)], (D / 2 - .4, h + .38, .8, .85), 1); b.extras = dict(kind='large', door=4.2, floors=2, wall=w); return b


def hut_b():
    """Small forest cabin of logs with a porch and a mossy shingle roof. 5.2 × 4.4 m."""
    b = B('hut_b', 202); k = H(202, '#8f6238', trim='#b98d5c', shut='#a5402a', roof='#7f6e54'); k.log = logwall('hl202b', '#8f6238', .24, 9); w, D, h, rise = 5.2, 4.4, 2.75, 1.75; hs = [window(b, k, .75, .95, .9, .95), door(b, k, 2.55, .10, .95, 1.95, wall=.14)]; b.wall(0, w, .18, h, 0, hs, k.log, .14); b.wall(0, w, BASE, .18, 0, [], k.stone, .1)
    with side(b, D): b.wall(0, D, BASE, .18, 0, [], k.stone, .1); hs = [window(b, k, 1.65, .95, 1.05, 1.0)]; b.wall(0, D, .18, h, 0, hs, k.log, .14, top=[(D / 2, h + rise)]); firewood(b, k, .15, 1.25, 0, .95, seed=5); firewood(b, k, 3.3, 4.25, 0, .72, seed=6); window(b, k, D / 2 - .3, h + .25, .6, .6, y=-.02, inset=False, shut=False, box=False, n=2); [b.tube([(D / 2 + sx * .02, -.05, 2.32), (D / 2 + sx * .10, -.09, 2.50), (D / 2 + sx * .28, -.12, 2.58), (D / 2 + sx * .34, -.14, 2.80)], [.022, .018, .014, .006], k.t.beam, 5) for sx in (-1, 1)]; [b.tube([(D / 2 + sx * .20, -.11, 2.55), (D / 2 + sx * .19, -.13, 2.74)], [.014, .005], k.t.beam, 5) for sx in (-1, 1)]
    corner_logs(b, k, 0, 0, .2, h, .24); z0, zr = gable_roof(b, k, w, D, h, rise, 1.35, .70); [tubes(b, (x, -1.12, -.4), (x, -1.12, z0 + .12), .075, .068, k.t.pole, None, 8) for x in (.0, w)]; rbox(b, -.15, w + .15, -1.22, .0, -.4, .10, k.board, .014, 'b'); [b.box(-.15, w + .15, -1.225 + i * .20, -1.215 + i * .20, .10, .103, k.dark, 'd') for i in range(1, 6)]
    for x0, x1 in ((.05, 1.95),): [tubes(b, (x0, -1.12, z), (x1, -1.12, z), .042, .040, k.t.pole, k.t.end, 7) for z in (.55, .98)]; tubes(b, (x1, -1.12, .1), (x1, -1.12, 1.08), .05, .045, k.t.pole, k.t.end, 7)
    tubes(b, (-.2, -1.12, z0 + .02), (w + .2, -1.12, z0 + .02), .075, .075, k.t.pole, k.t.end, 8); b.tube([(4.1, 3.0, h + .8), (4.1, 3.0, h + rise + .75)], .10, k.iron, 9); b.lathe([(.19, .0), (.02, .16)], k.iron, 9, 4.1, 3.0, h + rise + .82); b.face([(4.1 + .19 * math.cos(TAU * i / 9), 3.0 - .19 * math.sin(TAU * i / 9), h + rise + .82) for i in range(9)], k.iron, None, .5); lamp(b, k, 2.25, 2.0); stones(b, k, ((-.3, -1.3, .28), (5.3, -1.35, .3), (-.3, 1.0, .25), (-.3, 3.9, .3)), 2020); blades(b, k.t.grass, [(-.1, -1.3, 0), (w, -1.3, 0)], 55, .28, 5); blades(b, k.t.grass, [(-.14, 0, 0), (-.14, D, 0)], 40, .28, 6, (-.5, 0, 0))
    closed(b, k, w, D, .18, h, rise, (), [(1.6, .95, 1.0, 1.0, True)], (D / 2 - .3, h + .25, .6, .6), 2); b.extras = dict(kind='large', door=3.0, floors=1, wall=w); return b


def hut_c():
    """Mountain lodge: stone ground floor with an entrance porch, timber storey with two balconies, dormers, long shingle roof. 13.6 × 8 m, ridge 10 m."""
    b = B('hut_c', 203); b.lite = True; k = H(203, '#7d5030', trim='#cfa878', shut='#8a2c20', roof='#7a6a58'); w, D, g, h, rise = 13.6, 8.0, 3.25, 6.1, 2.75; hs = [window(b, k, .9, 1.05, 1.35, 1.35, shut=False), window(b, k, 3.1, 1.05, 1.35, 1.35, shut=False), door(b, k, 6.0, .18, 1.5, 2.3), window(b, k, 8.8, 1.05, 1.35, 1.35, shut=False), window(b, k, 11.1, 1.05, 1.35, 1.35, shut=False)]; b.wall(0, w, BASE, g, 0, hs, k.stone, .24); hs = [window(b, k, x, g + .85, 1.0, 1.35, box=False) for x in (1.2, 3.75, 6.3, 8.85, 11.4)]; b.wall(0, w, g, h, 0, hs, k.log, .14); beam(b, (-.14, -.04, g), (w + .14, -.04, g), .24, .28, k.trim); balcony(b, k, .30, 5.4, g + .12); balcony(b, k, 8.2, w - .30, g + .12)
    with side(b, D):
        hs = [window(b, k, 1.0, 1.05, 1.2, 1.35), window(b, k, 5.6, 1.05, 1.2, 1.35)]; b.wall(0, D, BASE, g, 0, hs, k.stone, .24); hs = [window(b, k, 1.15, g + .85, 1.0, 1.35, box=False), window(b, k, 3.5, g + .30, 1.0, 1.95, box=False, shut=False), window(b, k, 5.85, g + .85, 1.0, 1.35, box=False)]; b.wall(0, D, g, h, 0, hs, k.log, .14, top=[(D / 2, h + rise)]); beam(b, (-.14, -.04, g), (D + .14, -.04, g), .24, .28, k.trim); balcony(b, k, .7, D - .7, g + .12, .95); beam(b, (.1, -.06, h), (D - .1, -.06, h), .14, .18, k.trim); window(b, k, D / 2 - .55, h + .45, 1.1, 1.1, y=-.02, inset=False); im = canvas(1150, 330, None); glyph(im, 'mountain', (40, 50, 270, 280), CREAM); write(im, 'DAĞ EVİ', (700, 165), 250, CREAM, 'BarlowCondensed-700i', spacing=8, max_width=760); m = painted('lodge_sign', im, '#6f4a2c', .16, .2, 5); b.quad((2.75, -.09, 2.42), (5.25, -.09, 2.42), (5.25, -.09, 3.02), (2.75, -.09, 3.02), m); rbox(b, 2.69, 5.31, -.085, -.0, 2.36, 3.08, k.trim, .012); lamp(b, k, 2.45, 2.55); lamp(b, k, 5.55, 2.55); firewood(b, k, 2.75, 5.10, 0, 1.0, seed=8)
    for z in (.55, 1.2, 1.85, 2.5, 3.0): rbox(b, -.05, .50, -.05, .32, z - .32, z, k.quoin, .02, 'br'); rbox(b, -.05, .32, -.05, .52, z, z + .30, k.quoin, .02, 'br')
    corner_logs(b, k, 0, 0, g + .18, h); gable_roof(b, k, w, D, h, rise, 1.05, .95); s = rise / (D / 2)
    for x in (2.6, 6.8, 11.0):                                                   # dormers
        y = 1.05; zb = h + y * s + .15; ww, hh = 1.35, 1.0; b.wall(x - ww / 2, x + ww / 2, zb - .1, zb + hh, y, [window(b, k, x - .4, zb + .12, .8, .78, y=y, shut=False, box=False, depth=.10)], k.board, .10, top=[(x, zb + hh + .5)])
        for sx in (-1, 1): X = x + sx * ww / 2; q = [(X, y, zb - .1), (X, y, zb + hh), (X, y + (hh) / s, zb + hh)]; b.face(q if sx < 0 else q[::-1], k.board); a = (x + sx * (ww / 2 + .28), zb + hh - .20); ze = zb + hh + .52; y1 = 1.05 + (ze - zb) / s + .3; q = [(a[0], y - .30, a[1]), (a[0], y1 - .5, a[1]), (x, y1, ze), (x, y - .30, ze)]; uv = [(0, 0), (2, 0), (2, .85), (0, .85)]; b.face(q[::-1] if sx < 0 else q, k.roof, uv[::-1] if sx < 0 else uv); b.face([(p[0], p[1], p[2] - .08) for p in (q if sx < 0 else q[::-1])], k.board); b.face([(a[0], y - .30, a[1] - .08), (a[0], y1 - .5, a[1] - .08), (a[0], y1 - .5, a[1]), (a[0], y - .30, a[1])][::sx], k.trim, None, .5); beam(b, (a[0], y - .29, a[1] - .03), (x, y - .29, ze - .03), .05, .13, k.trim, up=(0, 1, 0) if False else (0, 0, 1))
    chimney(b, k, 4.6, 5.0, h + 1, h + rise + 1.35, .8); chimney(b, k, 9.6, 3.6, h + 1.2, h + rise + 1.2, .7)
    for x in (5.55, 7.95): tubes(b, (x, -1.75, -.5), (x, -1.75, 2.75), .12, .11, k.t.pole, None, 9); beam(b, (x, -1.75, 2.0), (x + (.55 if x < 6 else -.55), -1.75, 2.72), .08, .10, k.trim)          # porch
    beam(b, (5.3, -1.75, 2.82), (8.2, -1.75, 2.82), .16, .18, k.trim); zz = 4.05
    for sx in (-1, 1): q = [(6.75 + sx * 1.65, -2.05, 2.85), (6.75 + sx * 1.65, .0, 2.85), (6.75, .0, zz), (6.75, -2.05, zz)]; uv = [(0, 0), (2.05, 0), (2.05, 2), (0, 2)]; b.face(q[::-1] if sx < 0 else q, k.roof, uv[::-1] if sx < 0 else uv); b.face([(p[0], p[1], p[2] - .09) for p in (q if sx < 0 else q[::-1])], k.board); b.face([(6.75 + sx * 1.65, *p) for p in ((-2.05, 2.76), (.0, 2.76), (.0, 2.85), (-2.05, 2.85))][::sx], k.trim, None, .5); beam(b, (6.75 + sx * 1.65, -2.03, 2.80), (6.75, -2.03, zz - .05), .06, .16, k.trim)
    b.face(((5.5, -1.80, 2.9), (8.0, -1.80, 2.9), (6.75, -1.80, 3.86)), k.board)
    for i, d in enumerate((2.0, 2.4)): rbox(b, 5.2 - .2 * i, 8.3 + .2 * i, -d, .0, -.6 - .17 * i, .17 - .17 * i, k.quoin, .02, 'b')
    for x in (1.1, 3.3, 9.0, 11.3): rbox(b, x, x + 1.6, -.95, -.50, .42, .48, k.trim, .012); [rbox(b, x + a, x + a + .08, -.90, -.55, -.3, .42, k.trim, .01) for a in (.12, 1.40)]
    stones(b, k, ((-.3, -.4, .34), (5.0, -.5, .3), (8.7, -.5, .3), (13.5, -.5, .36), (-.4, 2.5, .32), (-.4, 7.0, .36)), 2030); blades(b, k.t.grass, [(0, -.12, 0), (5, -.12, 0)], 40, .30, 7); blades(b, k.t.grass, [(8.6, -.12, 0), (w, -.12, 0)], 40, .30, 8); blades(b, k.t.grass, [(-.14, 0, 0), (-.14, D, 0)], 50, .30, 9, (-.5, 0, 0))
    closed(b, k, w, D, g, h, rise, [(1.3, 1.05, 1.2, 1.35, False), (5.3, 1.05, 1.2, 1.35, False)], [(1.0, g + .85, 1.0, 1.35, True), (5.8, g + .85, 1.0, 1.35, True)], (D / 2 - .5, h + .45, 1.0, 1.05), 3); b.extras = dict(kind='large', door=6.75, floors=2, wall=w); return b


# ==================================================================================================== cable car
def steel(name, c, seed=0, wear=.12): return P.shine(name, c, .45, seed, .35, rust=wear)


def cable_pylon():
    """Lattice pylon, 14 m; two cables run along x at y = ±1.7, z = 14.05."""
    b = B('cable_pylon', 211); t = T(); g = steel('py_steel', '#8f9a9c', 3, .3); y_ = steel('py_yellow', '#e2b22c', 4, .2); H_ = 13.4; hw = lambda z: 1.02 - .66 * min(1, z / H_); con = S.concrete('pycon', '#b0aca2', seed=5); rbox(b, -1.35, 1.35, -1.35, 1.35, -1.2, .22, con, .05); zs = [0.2, 2.0, 3.7, 5.3, 6.8, 8.2, 9.5, 10.7, 11.8, 12.7, H_]
    for sx in (-1, 1):
        for sy in (-1, 1): b.tube([(sx * hw(z), sy * hw(z), z) for z in (0.2, H_)], .065, g, 6); b.box(sx * 1.0 - .17, sx * 1.0 + .17, sy * 1.0 - .17, sy * 1.0 + .17, .22, .28, t.iron)
    for i, (a, e) in enumerate(zip(zs[:-1], zs[1:])):
        p, q = hw(a), hw(e); m = y_ if i in (0,) else g
        for (x0, y0, x1, y1) in ((-1, -1, 1, -1), (1, 1, -1, 1), (-1, 1, -1, -1), (1, -1, 1, 1)): b.tube([(x0 * q, y0 * q, e), (x1 * q, y1 * q, e)], .030, g, 4); s = 1 if i % 2 else -1; b.tube([(x0 * p, y0 * p, a), (x1 * q, y1 * q, e)] if s > 0 else [(x1 * p, y1 * p, a), (x0 * q, y0 * q, e)], .034, m, 4)
    beam(b, (0, -2.25, H_ + .15), (0, 2.25, H_ + .15), .30, .30, g); [beam(b, (0, s * .30, H_ - 1.0), (0, s * 1.7, H_ + .05), .10, .12, g) for s in (-1, 1)]; rub = S.flat('rubber', '#2c2e30', .8, .1)
    for s in (-1, 1):
        y = s * 1.7; beam(b, (-1.0, y - .11 * s, H_ + .42), (1.0, y - .11 * s, H_ + .42), .05, .16, y_); beam(b, (0, y - .11 * s, H_ + .2), (0, y - .11 * s, H_ + .45), .14, .10, g, up=(1, 0, 0))
        for x in (-.84, -.50, -.17, .17, .50, .84):
            with b.at(x=x, y=y + .03, z=H_ + .44, rx=90): b.lathe([(0, -.05), (.13, -.05), (.155, -.045), (.13, 0.), (.155, .045), (.13, .05), (0, .05)], rub, 10); b.lathe([(.05, .05), (.05, .075), (0, .078)], y_, 8)
        for q in (-.42, .42): b.tube([(q, y + s * .32, H_ + .3), (q, y + s * .32, H_ + 1.2)], .02, y_, 5)
        b.tube([(-.95, y + s * .32, H_ + 1.2), (.95, y + s * .32, H_ + 1.2)], .02, y_, 5); rbox(b, -1.0, 1.0, y + s * .16 - .12, y + s * .16 + .22 * 1, H_ + .27, H_ + .30, g, .004)
    for i in range(34): z = .7 + i * .37; x = -hw(z) - .04; b.box(x - .05, x - .02, -.19, .19, z, z + .025, y_)
    for s in (-1, 1): b.tube([(-hw(.3) - .04, s * .20, .3), (-hw(H_) - .04, s * .20, H_)], .018, y_, 4)
    im = canvas(300, 300, '#f0e9d6'); d = P.ImageDraw.Draw(im) if hasattr(P, 'ImageDraw') else None; write(im, '7', (150, 150), 260, '#22303a', 'BarlowCondensed-700'); m = P.printed('py_no', im, .3, .5, .2) if True else d
    with b.at(x=-1.02 + .10, y=.36, z=0, rot=-90): b.quad((0, -.08, 2.55), (.72, -.08, 2.55), (.72, -.08, 3.27), (0, -.08, 3.27), m); b.box(-.02, .74, -.078, -.04, 2.53, 3.29, t.iron)
    blades(b, t.grass, [(-1.4, -1.42, 0), (1.4, -1.42, 0)], 30, .3, 5); blades(b, t.grass, [(-1.42, -1.4, 0), (-1.42, 1.4, 0)], 30, .3, 6, (-.5, 0, 0)); b.extras = dict(kind='prop', cable=[[-1.7, 14.02], [1.7, 14.02]]); return b


def cable_cabin():
    """Red gondola; origin on the cable, floor at z = -3.9, travels along x."""
    b = B('cable_cabin', 212); red = P.shine('cab_red', '#c22a1e', .22, 3, .12, rust=.0); wh = P.shine('cab_cream', '#f0e8d6', .25, 4, .1, rust=.0); ir = steel('cab_iron', '#5a6064', 5, .1); gl = S.glass('cab_glass', 'mixed', seed=6, tone_='#3a5468'); L, W_, z0, z1 = 1.05, .92, -3.85, -1.65; n = 24

    def ring(z, k, e=5.0): return [(L * k * np.sign(math.cos(a)) * abs(math.cos(a)) ** (2 / e), W_ * k * np.sign(math.sin(a)) * abs(math.sin(a)) ** (2 / e), z) for a in np.arange(n) * TAU / n + TAU / n / 2]
    rows = [ring(z, k) for z, k in ((z0, .72), (z0 + .10, .86), (z0 + .45, .965), (z0 + .95, 1.0))]; P.skin(b, rows, red, True); P.skin(b, [ring(z0 + .95, 1.0), ring(z0 + 1.02, 1.005)], wh, True); P.skin(b, [ring(z0 + 1.02, .965), ring(z1 - .22, .925)], gl, True); P.skin(b, [ring(z1 - .24, .955), ring(z1 - .14, .955), ring(z1 - .02, .86), ring(z1 + .05, .55)], red, True); b.face(ring(z1 + .05, .55), red); b.face(ring(z0, .72)[::-1], ir)
    for a in (.62, 1.22, 1.92, 2.52, 3.76, 4.36, 5.06, 5.66): c, s = math.cos(a), math.sin(a); f = lambda k: np.array([L * k * np.sign(c) * abs(c) ** .4, W_ * k * np.sign(s) * abs(s) ** .4]); p, q = f(.99), f(.95); b.tube([(*p, z0 + 1.0), (*q, z1 - .22)], .035, wh, 6)
    im = canvas(600, 300, None); glyph(im, 'mountain', (40, 40, 260, 260), CREAM); write(im, '12', (430, 150), 260, CREAM, 'BarlowCondensed-700i'); m = P.printed('cab_no', im, .1, .3, .4) if False else painted('cab_no', im, '#c22a1e', .9, .05, 3)
    for rot in (0, -90): 
        e = (W_ if rot == 0 else L) + .012
        with b.at(rot=rot): b.quad((-.42, -e, z0 + .50), (.42, -e, z0 + .50), (.42, -e, z0 + .90), (-.42, -e, z0 + .90), m)
    b.box(-.02, .02, -W_ - .015, -W_ + .02, z0 + .30, z1 - .24, ir); [b.tube([(s * .5, -W_ - .09, z0 + .22), (s * .5, -W_ - .09, z0 + 1.0)], .012, ir, 4) for s in (-1, 1)]; rbox(b, -L * .8, L * .8, -W_ - .10, -W_ * .8, z0 + .02, z0 + .07, ir, .01); [b.tube([(-L * .8 + .2 * i, -W_ - .09, z0 + .07), (-L * .8 + .2 * i, -W_ - .09, z0 + .55)], .009, ir, 4) for i in range(9)]; b.tube([(-L * .8, -W_ - .09, z0 + .55), (L * .8, -W_ - .09, z0 + .55)], .013, ir, 4)
    beam(b, (-.45, 0, z1 + .10), (.45, 0, z1 + .10), .14, .10, ir); b.tube([(0, 0, z1 + .1), (0, .0, -1.15), (0, .16, -.75), (0, .16, -.16)], .055, ir, 7); beam(b, (-.34, .12, -.10), (.34, .12, -.10), .07, .15, ir); [b.lathe([(0, -.03), (.07, -.03), (.055, 0), (.07, .03), (0, .03)], wh, 9) for _ in ()]
    for x in (-.24, .24):
        with b.at(x=x, y=.03, z=-.02, rx=90): b.lathe([(0, -.05), (.10, -.05), (.075, 0), (.10, .05), (0, .05)], ir, 10)
    b.extras = dict(kind='prop'); return b


def cable_station():
    """Valley station of the cable car: open hall of stone and timber with the big wheel, a cabin's height above the platform. 9 × 6 m."""
    b = B('cable_station', 213); k = H(213, '#8a5a34', trim='#c9a070', shut='#8a2c20', roof='#7a6a58'); w, D, h, rise = 9.0, 6.0, 5.2, 1.6; ir = steel('st_iron', '#59666a', 3, .2); red = P.shine('st_red', '#b52a1e', .3, 4, .2, rust=.1); b.wall(0, w, BASE, 1.05, 0, [(3.4, 5.2, .16, 1.05)], k.stone, .3); b.wall(5.9, w, 1.05, h, 0, [window(b, k, 6.7, 1.75, 1.5, 1.3, box=True, shut=False)], k.log, .14); b.box(5.9, 5.92, 0, D, 1.05, h, k.board, 'r')
    with side(b, D): b.wall(0, D, BASE, 1.05, 0, [], k.stone, .2); b.wall(0, D, h - .9, h, 0, [], k.board, .1, top=[(D / 2, h + rise)]); im = canvas(1500, 300, None); glyph(im, 'mountain', (40, 40, 260, 260), CREAM); write(im, 'TELEFERİK', (880, 150), 250, CREAM, 'BarlowCondensed-700i', spacing=8, max_width=1150); m = painted('st_sign', im, '#7a2a1e', .18, .2, 5); b.quad((1.2, -.13, h - .62), (4.8, -.13, h - .62), (4.8, -.13, h + .10), (1.2, -.13, h + .10), m); rbox(b, 1.13, 4.87, -.125, .0, h - .69, h + .17, k.trim, .012); [b.box(D * .5 + a - .05, D * .5 + a + .05, -.03, .02, h + .2, h + rise - abs(a) * rise / 3 - .1, k.trim) for a in (-1.2, -.6, 0, .6, 1.2)]
    for x in (.12, 3.0, 5.85): rbox(b, x - .12, x + .12, -.05, .20, 1.0, h, k.trim, .02, 'du', 'z'); beam(b, (x, .05, h - 1.0), (x + .75, .05, h - .08), .12, .13, k.trim); x > 1 and beam(b, (x, .05, h - 1.0), (x - .75, .05, h - .08), .12, .13, k.trim)
    rbox(b, -.10, .14, D - .25, D + .02, 1.0, h, k.trim, .02, 'du', 'z'); beam(b, (-.1, .06, h - .02), (w + .1, .06, h - .02), .20, .22, k.trim); beam(b, (.02, D, h - .92), (.02, 0, h - .92), .18, .20, k.trim); b.quad((0, .2, 1.05), (5.9, .2, 1.05), (5.9, D, 1.05), (0, D, 1.05), k.board); b.quad((5.9, D - .1, 1.05), (0, D - .1, 1.05), (0, D - .1, h), (5.9, D - .1, h), k.board) if False else b.quad((0, D - .1, 1.05), (5.9, D - .1, 1.05), (5.9, D - .1, h), (0, D - .1, h), k.board)
    cx, cy, cz = 3.0, 3.0, 3.35; b.tube([(cx + 1.7 * math.cos(a), cy + 1.7 * math.sin(a), cz) for a in np.arange(26) * TAU / 26], .10, red, 7, closed=True); [beam(b, (cx, cy, cz), (cx + 1.65 * math.cos(a), cy + 1.65 * math.sin(a), cz), .10, .14, red) for a in np.arange(8) * TAU / 8]; b.lathe([(0, -.22), (.32, -.22), (.32, .22), (.12, .30), (.12, 1.7), (0, 1.7)], ir, 12, cx, cy, cz); rbox(b, cx - .5, cx + .5, cy - .4, cy + .4, cz + .5, cz + 1.0, ir, .04)
    for x0, x1 in ((.25, 2.85), (3.15, 3.35)): [b.tube([(x0, .10, z), (x1, .10, z)], .025, red, 6) for z in (1.55, 2.0)]
    gable_roof(b, k, w, D, h, rise, .85, .85)
    for i in range(3): rbox(b, 3.2 - .1 * i, 5.4 + .1 * i, -.35 * (i + 1), .1, -.8, .82 - .33 * i, k.quoin, .02, 'b')
    lamp(b, k, 5.5, 3.6, -.05); stones(b, k, ((-.3, -.3, .3), (2.4, -.4, .26), (8.9, -.4, .3), (-.35, 4.0, .34)), 2130); blades(b, k.t.grass, [(0, -.1, 0), (3, -.1, 0)], 30, .3, 5); blades(b, k.t.grass, [(-.14, 0, 0), (-.14, D, 0)], 40, .3, 6, (-.5, 0, 0)); b.extras = dict(kind='large', door=4.3, floors=1, wall=w); return b


# ==================================================================================================== things
def woodpile():
    """Free-standing stack of firewood between posts, 2.4 m, with a small board roof."""
    b = B('woodpile', 221); k = H(221); firewood(b, k, -1.1, 1.1, .02, 1.12, y=.21, seed=1)
    with b.at(rot=180): firewood(b, k, -1.1, 1.1, .02, 1.12, y=.21, seed=2)
    b.quad((-1.1, -.09, 1.12), (1.1, -.09, 1.12), (1.1, .09, 1.12), (-1.1, .09, 1.12), k.dark, .5); b.quad((-1.1, .21, .02), (1.1, .21, .02), (1.1, -.21, .02), (-1.1, -.21, .02), k.dark, .5); b.quad((-1.1, -.21, .024), (1.1, -.21, .024), (1.1, .21, .024), (-1.1, .21, .024), k.dark, .5)
    for s in (-1, 1): b.quad((-1.1 * s, .068 * s, 1.0), (1.1 * s, .068 * s, 1.0), (1.1 * s, .068 * s, 1.15), (-1.1 * s, .068 * s, 1.15), k.dark, .5)      # inner ends of the top row
    for s in (-1, 1): b.box(s * 1.12 - .02, s * 1.12 + .02, -.24, .24, 0, 1.1, k.t.bark); [tubes(b, (s * 1.2, y, -.25), (s * 1.2, y, 1.42 if y < 0 else 1.60), .055, .05, k.t.pole, k.t.end, 7) for y in (-.26, .26)]
    for s in (-1, 1): beam(b, (s * 1.2, -.50, 1.42), (s * 1.2, .52, 1.73), .07, .08, k.trim)
    for i in range(4): y = -.50 + i * .25; z = 1.46 + (y + .5) * .30; rbox(b, -1.42, 1.42, y, y + .27, z + .02 * (i % 2), z + .035 + .02 * (i % 2), k.board, .006)
    b.extras = dict(kind='prop'); return b


def beehives():
    """Five painted hives on a beam, 3.3 m."""
    b = B('beehives', 222); t = T(); tn = P.shine('hive_tin', '#b9bfc2', .35, 5, .4, rust=.15); [tubes(b, (-1.7, y, .22), (1.7, y, .22), .07, .065, t.pole, t.end, 8) for y in (-.2, .2)]; [rockform(b, x, y, .06, .17, .15, .14, t.rock, 2220 + i, 1, 8, .12, low=-.2) for i, (x, y) in enumerate(((-1.4, -.2), (-1.4, .2), (0, -.2), (0, .2), (1.4, -.2), (1.4, .2)))]
    for i, c in enumerate(('#3f86b4', '#e3b63a', '#f0ead8', '#cf5b3a', '#6aa35a')):
        x = -1.32 + i * .66; m = P.timber(f'hive{i}', '#b0946c', .35, 60 + i, paint=c, wear=.30); d = P.timber(f'hived{i}', '#b0946c', .35, 70 + i, paint='#f0ead8' if i != 2 else '#3f86b4', wear=.3)
        with b.at(x=x, rot=float(b.r.uniform(-4, 4))): z1 = .62 if i % 2 else .82; rbox(b, -.24, .24, -.25, .25, .29, z1, m, .012); i % 2 or rbox(b, -.245, .245, -.255, .255, .56, .575, d, .003); rbox(b, -.27, .27, -.29, .28, z1, z1 + .07, d, .01); rbox(b, -.285, .285, -.31, .30, z1 + .07, z1 + .09, tn, .004); rbox(b, -.17, .17, -.35, -.25, .31, .33, d, .005); b.box(-.12, .12, -.256, -.25, .335, .365, t.dark, 'b'); [b.box(s * .247 - .012, s * .247 + .012, -.06, .06, z1 - .16, z1 - .13, t.dark) for s in (-1, 1)]; rockform(b, .05, 0, z1 + .12, .09, .07, .05, t.rock, 2230 + i, 1, 8, .1, low=-1)
    blades(b, t.grass, [(-1.7, -.15, 0), (1.7, -.15, 0)], 50, .28, 5); b.extras = dict(kind='prop'); return b


def fence_wood():
    """Pole fence, 2.6 m piece (post on the left)."""
    b = B('fence_wood', 223); t = T(); x = -1.3; tubes(b, (x, 0, -.4), (x + .015, 0, 1.12), .078, .066, t.pole, t.end, 8); tubes(b, (0, .02, -.4), (.02, .02, 1.0), .06, .052, t.pole, t.end, 7)
    for z, d in ((.92, .02), (.56, -.02), (.24, .015)): tubes(b, (x - .10, -.075, z), (1.42, -.075 + d, z + d), .050, .042, t.bark if z == .56 else t.pole, t.end, 7, 3, .03)
    tubes(b, (x + .1, -.13, .12), (.95, -.12, .95), .036, .03, t.pole, t.end, 6); [b.tube([(x + .09 * math.cos(a), .0 + .095 * math.sin(a) - .02, z) for a in np.linspace(0, TAU, 9)[:-1]], .012, t.rope, 4, closed=True) for z in (.90, .54)]; blades(b, t.grass, [(x - .2, 0, 0), (x + .2, 0, 0)], 14, .3, 5); blades(b, t.grass, [(-.2, 0, 0), (.2, 0, 0)], 12, .3, 6); b.extras = dict(kind='fence', span=2.6); return b


def signpost_trail():
    """Trail sign with three wooden arrows (Yayla, Dere, Zirve), readable for the rider who comes from -x, and a small roof."""
    b = B('signpost_trail', 224); t = T(); tubes(b, (0, 0, -.4), (.02, 0, 2.75), .085, .07, t.bark, t.end, 9)
    for i, (txt, z, s, a) in enumerate((('ZİRVE', 2.22, 1, 8), ('YAYLA', 1.80, -1, -6), ('DERE', 1.40, 1, -10))):
        L, h_ = 1.05, .30; im = canvas(int(L * 420), int(h_ * 420), None); write(im, txt, (im.size[0] * (.47 if s > 0 else .53), im.size[1] * .5), int(im.size[1] * .78), CREAM, 'BarlowCondensed-700i', spacing=5, max_width=im.size[0] * .72); m = painted(f'sign_{i}', im, ('#7a5030', '#8a5a34', '#6f4a2e')[i], .3, .2, i)
        with b.at(z=z, rot=-90 + a): x0, x1 = (-.18, L - .18) if s > 0 else (-L + .18, .18); tip = (x1 + .16, h_ / 2) if s > 0 else (x0 - .16, h_ / 2); y = -.12; pts = [(x0, 0), (x1, 0), tip, (x1, h_), (x0, h_)] if s > 0 else [(x0, 0), (x1, 0), (x1, h_), (x0, h_), tip]; b.face([(p[0], y, p[1]) for p in pts], m, [((p[0] - x0) / L, p[1] / h_) for p in pts]); b.face([(p[0], y + .045, p[1]) for p in pts[::-1]], t.board); n = len(pts); [b.face(((*pts[(j + 1) % n][:1], y, pts[(j + 1) % n][1]), (pts[j][0], y, pts[j][1]), (pts[j][0], y + .045, pts[j][1]), (pts[(j + 1) % n][0], y + .045, pts[(j + 1) % n][1])), t.board) for j in range(n)]; [b.box(q - .015, q + .015, y - .012, y, h_ * .5 - .015, h_ * .5 + .015, t.iron, 'b') for q in (-.05, .05)]
    from kit_uludag_wood import shingles
    with b.at(rot=90): shingles(b, -.32, .32, 2.62, P.timber('sp_sh', '#8f7454', .6, 3), .30, .20)
    [rockform(b, .26 * math.cos(a), .26 * math.sin(a), .05, .15, .13, .12, t.rock, 2240 + i, 1, 8, .12, low=-.2) for i, a in enumerate(np.arange(6) * TAU / 6)]; blades(b, t.grass, [(-.3, -.2, 0), (.3, -.2, 0)], 14, .3, 5); blades(b, t.grass, [(-.3, -.2, 0), (-.3, .3, 0)], 12, .3, 6, (-.5, 0, 0)); b.extras = dict(kind='prop'); return b


def picnic_table():
    b = B('picnic_table', 225); t = T()
    for i in range(5): y = -.38 + i * .155; rbox(b, -.95, .95, y, y + .145, .72, .765, t.board, .008)
    for s in (-1, 1):
        for i in range(2): y = s * .72 + (i - .5) * .15 - .07; rbox(b, -.95, .95, y, y + .14, .43, .47, t.board, .008)
        x = s * .68; beam(b, (x, -.80, .40), (x, .80, .40), .06, .10, t.dark); beam(b, (x, -.36, .69), (x, .36, .69), .06, .09, t.dark); beam(b, (x + .05, -.62, -.02), (x + .05, -.18, .70), .06, .10, t.dark); beam(b, (x + .05, .62, -.02), (x + .05, .18, .70), .06, .10, t.dark)
    cl = S.cloth('picnic_cloth', '#c8362a', '#f6f0e2', 'check', 8, soft=.3) if True else None; b.quad((-.45, -.40, .772), (.40, -.40, .772), (.40, .40, .772), (-.45, .40, .772), cl); b.quad((-.45, -.41, .60), (.40, -.41, .60), (.40, -.40, .772), (-.45, -.40, .772), cl); th = P.shine('thermos', '#3d7a5a', .3, 4, .4, rust=0.); b.lathe([(.045, 0), (.045, .22), (.03, .25), (.035, .26), (.035, .31), (0, .32)], th, 10, -.25, -.1, .772); en = P.shine('enamel', '#f2ede0', .3, 5, .1, rust=.05); [b.lathe([(.035, 0), (.04, .075), (.036, .075), (.03, .01), (0, .01)], en, 9, x, y, .772) for x, y in ((-.08, -.2), (.12, .1))]; br = S.flat('loaf', '#c08a4a', .8, .2); b.blob(.22, -.15, .81, .13, .07, .05, br, 3, .1, 8, 5); b.extras = dict(kind='prop'); return b


def tent_a():
    """Ridge tent, 2.6 m, opening to the left end (towards the rider), with guy lines."""
    b = B('tent_a', 226); t = T(); cl = P.canvas_mat('tent', '#e08a2a') if hasattr(P, 'canvas_mat') else P.cloth('tent', '#e08a2a', CREAM, 'plain', soft=.45); in_ = P.cloth('tent_in', '#a85f1c', CREAM, 'plain', soft=.35); gr = P.cloth('tent_ground', '#39586a', CREAM, 'plain', soft=.1); L, w, h = 1.3, 1.05, 1.42
    for s in (-1, 1):
        f = lambda u, v, s=s: (-L + 2 * L * u, s * w * (1 - v) * (1 + .05 * math.sin(math.pi * u)) - s * .06 * math.sin(math.pi * v) * (1), h * v - .07 * math.sin(math.pi * u) * v ** 2 + .02)
        if s < 0: P.cloth2(b, f, 8, 5, cl, in_, .008)
        else: P.cloth2(b, lambda u, v, f=f: f(1 - u, v), 8, 5, cl, in_, .008)
    b.face(((-L, -w, .02), (L, -w, .02), (L, w, .02), (-L, w, .02)), gr); b.face(((-L, w, .012), (L, w, .012), (L, -w, .012), (-L, -w, .012)), gr, None, .5); b.face(((L, -w, .02), (L, w, .02), (L, 0, h)), cl); [P.cloth2(b, lambda u, v, s=s: ((-L - .02 - .30 * u * (1 - v) , s * (w * (1 - v) - .52 * u * (1 - v) * 0 - 0), h * v + .02) if u == 0 else (-L - .02 - .42 * u * (1 - v), s * (w * (1 - v) + .20 * u * (1 - v)), h * v + .02)), 2, 4, cl, in_, .006) for s in (-1, 1)]; [tubes(b, (x, 0, 0), (x, 0, h + .10), .022, .02, t.pole, None, 6) for x in (-L - .02, L + .02)]
    for sx in (-1, 1): b.tube([(sx * L, 0, h + .05), (sx * (L + 1.0), 0, .03)], .008, t.rope, 4); [b.tube([(sx * L * .95, sy * w * .5, h * .5), (sx * L * 1.1, sy * (w + .55), .02)], .006, t.rope, 4) for sy in (-1, 1)]
    b.tube([(-1.02, 0, .07), (.55, .1, .09)], .16, P.cloth('sleepbag', '#2f7a72', CREAM, 'plain', soft=.4), 9, True); [rockform(b, x, y, .03, .10, .09, .08, t.rock, 2260 + i, 1, 7, .12, low=-.2) for i, (x, y) in enumerate(((-1.35, -1.12), (1.3, -1.12), (0, -1.15)))]; b.extras = dict(kind='prop'); return b


def campfire():
    """Ring of stones with charred logs, embers, a tripod with kettle and two sitting logs."""
    b = B('campfire', 227); t = T(); ash = S.flat('ash', '#5a544c', .95, .3); em = S.flat('ember', '#ff7a2a', .8, .4, emit=1.6); ch = S.flat('charred', '#2b2623', .9, .3); b.face([(.42 * math.cos(a), .42 * math.sin(a), .04) for a in np.arange(12) * TAU / 12], ash); [rockform(b, .52 * math.cos(a), .50 * math.sin(a), .06, .13 + .02 * math.sin(i * 3), .12, .11, t.rock, 2270 + i, 1, 8, .12, low=-.1) for i, a in enumerate(np.arange(11) * TAU / 11)]
    for a in np.arange(6) * TAU / 6 + .3: tubes(b, (.36 * math.cos(a), .36 * math.sin(a), .07), (.03 * math.cos(a), .03 * math.sin(a), .26), .042, .036, ch, None, 6)
    b.blob(0, 0, .09, .16, .15, .06, em, 3, .5, 9, 5); fl = S.flat('flame', '#ffb13a', .8, .3, emit=2.2)
    for i in range(7): a = i * TAU / 7; q = .06 + .05 * (i % 2); b.face(((q * math.cos(a) - .05, q * math.sin(a), .12), (q * math.cos(a) + .05, q * math.sin(a), .12), (q * .4 * math.cos(a), q * .4 * math.sin(a), .36 + .10 * (i % 3))), fl); b.face(((q * math.cos(a) + .05, q * math.sin(a), .12), (q * math.cos(a) - .05, q * math.sin(a), .12), (q * .4 * math.cos(a), q * .4 * math.sin(a), .36 + .10 * (i % 3))), fl)
    b.light(0, 0, .35, '#ff9a4a', .5)
    for a in (.4, 2.5, 4.6): tubes(b, (.72 * math.cos(a), .72 * math.sin(a), -.03), (-.06 * math.cos(a), -.06 * math.sin(a), 1.32), .026, .022, t.pole, t.end, 6)
    b.tube([(0, 0, 1.24), (0, 0, .82)], .008, t.iron, 4); b.lathe([(.05, 0), (.12, .03), (.13, .10), (.08, .18), (.03, .20), (0, .22)], t.iron, 10, 0, 0, .58); b.tube([(-.10, 0, .74), (0, 0, .85), (.10, 0, .74)], .009, t.iron, 4)
    from kit_uludag_rocks import trunk_x
    with b.at(y=1.05, rot=6): trunk_x(b, -.7, .7, 0, .17, .19, .17, t.bark, t.end, 5, 9, 3)
    with b.at(x=1.15, y=-.1, rot=84): trunk_x(b, -.55, .55, 0, .16, .18, .165, t.bark, t.end, 6, 9, 3)
    b.extras = dict(kind='prop'); return b


def spring_fountain():
    """Village fountain: stone back with an arch, spout, long trough hewn from a trunk's length of stone. 2.6 m."""
    b = B('spring_fountain', 228); t = T(); st = S.stone('foun', 'ashlar', ('#b7b0a0', '#a39c8d', '#c8c1b0', '#958f82'), '#8a806e', .52, .30, moss=.5, seed=8); sm = granite_smooth(); wt = Mat('water', lambda q: dict(c=.9 * mix(np.broadcast_to(C('#2f5a58'), (q.n, 3)), C('#8fc0c4'), step(q.fbm((3, 9, 1), 4, .6, 3), .4, .75)), h=.004 * q.fbm(16, 3, .5, 4), paint=0., rough=.05), avg='#3d6a68', rough=.05, spec=.6, coat=1.0)
    hole = [(-.55, .55, .55, 1.62, .42)]; b.wall(-1.3, 1.3, -.8, 1.75, .30, hole, st, .22, top=[(-1.3, 1.80), (-.7, 1.95), (0, 2.25), (.7, 1.95), (1.3, 1.80)]); b.quad((-.55, .52, .55), (.55, .52, .55), (.55, .52, 1.62), (-.55, .52, 1.62), sm); b.box(-1.3, 1.3, .30, .78, -.8, 1.75, st, 'fud'); b.quad((-1.3, .78, -.8), (1.3, .78, -.8), (1.3, .30, -.8), (-1.3, .30, -.8), st, .5); b.prism([(-1.3, 1.75), (1.3, 1.75), (1.3, 1.80), (.7, 1.95), (0, 2.25), (-.7, 1.95), (-1.3, 1.80)], .301, .78, st)
    for (x0, z0), (x1, z1) in zip([(-1.42, 1.82), (-.72, 1.99), (0, 2.30), (.72, 1.99)], [(-.72, 1.99), (0, 2.30), (.72, 1.99), (1.42, 1.82)]): beam(b, (x0, .52, z0), (x1, .52, z1), .66, .11, sm, r=.02)
    ir = steel('spout', '#a8783a', 4, .1); b.lathe([(.07, 0), (.05, .02), (0, .03)], ir, 10); b.tube([(0, .52, 1.12), (0, .30, 1.14), (0, .20, 1.08)], .028, ir, 7); wf = S.flat('waterfall', '#d8eef2', .15, .1); b.tube([(0, .20, 1.07), (0, .16, .92), (0, .13, .66), (0, .12, .52)], [.016, .018, .024, .03], wf, 6)
    x0, x1, y0, y1, z1 = -1.25, 1.25, -.52, .28, .58; i_ = .11; rbox(b, x0, x1, y0, y0 + i_, -.4, z1, sm, .025); rbox(b, x0, x0 + i_ * 1.2, y0, y1, -.4, z1, sm, .025); rbox(b, x1 - i_ * 1.2, x1, y0, y1, -.4, z1, sm, .025); b.quad((x0 + .1, y0 + .1, z1 - .09), (x1 - .1, y0 + .1, z1 - .09), (x1 - .1, y1 + .03, z1 - .09), (x0 + .1, y1 + .03, z1 - .09), wt); [b.tube([(.04 * k * math.cos(a), .12 + .034 * k * math.sin(a), z1 - .086) for a in np.arange(12) * TAU / 12], .005, wf, 4, closed=True) for k in (2, 3.6, 5.4)]
    im = canvas(900, 220, None); write(im, 'YAYLA SUYU', (450, 110), 190, '#4a4438', 'BarlowCondensed-600', spacing=16, max_width=800); m = painted('foun_txt', im, '#b9b2a2', 9., .1, 4); b.quad((-.62, .285, 1.68), (.62, .285, 1.68), (.62, .285, 1.86), (-.62, .285, 1.86), m); rbox(b, -.66, .66, .29, .31, 1.65, 1.89, sm, .006); cp = P.shine('cup', '#c08a4a', .25, 3, .5, rust=.05); b.lathe([(.03, 0), (.04, .07), (.034, .07), (0, .01)], cp, 9, .75, -.46, z1); b.lathe([(.12, 0), (.15, .24), (.14, .24), (.11, .02), (0, .02)], P.timber('bucket', '#a8835a', .4, 8), 12, 1.55, -.25, 0.); [b.tube([(1.55 + q * math.cos(a), -.25 + q * math.sin(a), z) for a in np.arange(14) * TAU / 14], .008, t.iron, 4, closed=True) for q, z in ((.127, .05), (.146, .19))]
    [rockform(b, x, y, .04, q, q * .8, q * .6, t.rock, 2280 + i, 1, 9, .12, low=-.2) for i, (x, y, q) in enumerate(((-1.45, -.2, .22), (-1.0, -.72, .15), (.3, -.75, .13), (1.35, -.65, .18), (-1.5, .5, .25)))]; blades(b, t.grass, [(-1.3, -.58, 0), (1.3, -.58, 0)], 50, .28, 5); blades(b, t.grass, [(-1.36, -.5, 0), (-1.36, .7, 0)], 26, .3, 6, (-.5, 0, 0)); b.extras = dict(kind='prop'); return b


def granite_smooth():
    from kit_uludag_rocks import granite
    return granite('hewn_stone', moss=.25, seed=21, soil=.1, crack=.2, c=('#a5a49c', '#b6b3a8', '#c9c5b6'))


PROPS = dict(hut_a=hut_a, hut_b=hut_b, hut_c=hut_c, cable_pylon=cable_pylon, cable_cabin=cable_cabin, cable_station=cable_station, woodpile=woodpile, beehives=beehives, fence_wood=fence_wood, signpost_trail=signpost_trail, picnic_table=picnic_table, tent_a=tent_a, campfire=campfire, spring_fountain=spring_fountain)
