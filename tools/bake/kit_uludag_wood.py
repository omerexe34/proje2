"""Timber of the mountain kit (uludag): natural take-off ramps, landing, fallen giant fir, barn roof, log bridge, gates, course tape.
Riding lines are those of kit_street_race.py (kick, down); blocks have their riding surface at z = 0 from x = 0 on, like the terraces."""
import math
import numpy as np
from PIL import ImageDraw
import kit_street_parts as P
import kit_street_race as R
import surf as S
from kit_street_parts import C, Mat, beam, canvas, glyph, mix, rbox, sc, spline, step, write
from kit_street_race import CREAM, FAR, INK, NEAR, RED, across, at, bale, deckmat, down, kick, over, pennant, title, top, tyres
from kit_uludag_rocks import TAU, bark_mat, blades, earth, granite, rings, rockform, trunk_x
from kit_street_event import Flutter, dens, flag, pennon
from noise import cells, fbm, rand
from shape import B


class T:
    """Materials shared by the timber things."""
    def __init__(s):
        s.bark = bark_mat(); s.end = rings(); s.pole = peeled(); s.beam = P.timber('mt_beam', '#9a744c', .35, 21); s.dark = P.timber('mt_dark', '#6f4f33', .4, 22); s.board = P.timber('mt_board', '#a8835a', .5, 23); s.rope = P.plain('mt_rope', '#d6c8a4', .9, .1, grain=.5); s.iron = P.shine('mt_iron', '#4a4c4e', .42, 3., .6, rust=.4); s.earth = earth('mt_earth', 3); s.rock = granite('mt_rock', moss=.7, seed=12, soil=.2); s.grass = S.leaf('blades', '#4a7030', '#98b050', soft=.5)


def peeled(name='mt_pole', c='#b08a60', d='#7d5b3c'):
    """Round timber without bark: long fibres, drying cracks, a few knots, greyed by the weather."""
    A, D = C(c), C(d)

    def f(q):
        u, v = q.uv[:, 0] * 5, q.uv[:, 1] * 7; o = q.rnd * 31; t = q.fbm(3.5, 4, .6, 3); fi = q.fbm((34, 34, 34), 3, .6, 4); a = fbm(np.column_stack([u * .6, v * 5, o]).astype(np.float32), 1, 4, .6, 5); k = step(fbm(np.column_stack([u * .5, v * 9, o + 3]).astype(np.float32), 1, 3, .5, 6), .66, .74); c_ = mix(D, A, np.clip(a * .9 + t * .5 - .1, 0, 1)); c_ = mix(c_, C('#a39a8b') * .9, step(q.fbm(1.7, 4, .6, 7), .42, .75) * .5); c_ = sc(c_, (.8 + .38 * fi) * (1 - .5 * k) * (.88 + .24 * q.rnd)); c_ = mix(c_, c_ * C('#8d9a5a') * 1.3, step(q.z, .25, 0.) * step(t, .4, .7) * .5 * (q.z > -.4)); return dict(c=sc(c_, 1 - .5 * step(q.ao, .1, .9)), h=.003 * a - .008 * k + .001 * fi, paint=0., rough=.8)
    return Mat(name, f, avg=A * .75, rough=.8, spec=.15)


def tubes(b, p, q, r0, r1, m, en=None, n=8, k=1, bend=0.0, caps=(True, True), cut=None):
    """Round timber from p to q with sawn ends; the grain runs along it (uv: u along, v around). cut: from this ring on another piece of the picture begins (long logs leave room unused there)."""
    p, q = np.asarray(p, float), np.asarray(q, float); t = q - p; L = np.linalg.norm(t); t = t / L; s = np.cross(t, (0, 0, 1.)) if abs(t[2]) < .9 else np.cross(t, (0, 1., 0)); s /= np.linalg.norm(s); u = np.cross(s, t); sid = b._sid(); rn = float(b.r.random()); ph = b.r.uniform(0, 6.28); rows = []; sd = b.r.uniform(-1, 1)
    for i in range(k + 1): f = i / k; c = p + t * L * f + (u * .3 + s * sd) * bend * math.sin(math.pi * f); rr = r0 + (r1 - r0) * f; rows.append([c + rr * (1 + .05 * math.sin(3 * TAU * j / n + ph)) * (s * math.cos(TAU * j / n) + u * math.sin(TAU * j / n)) for j in range(n)])
    for i in range(k):
        at_ = rows[i] if i != cut else [x - t * 5e-4 for x in rows[i]]
        for j in range(n): c = (j + 1) % n; b.face((at_[j], at_[c], rows[i + 1][c], rows[i + 1][j]), m, ((L * i / k, j / n), (L * i / k, (j + 1) / n), (L * (i + 1) / k, (j + 1) / n), (L * (i + 1) / k, j / n)), rn, True, sid)
    if en:
        for i, on in ((0, caps[0]), (k, caps[1])):
            if on: c = np.mean(rows[i], 0); Q = rows[i] if i == 0 else rows[i][::-1]; b.face(Q, en, [((x - c) @ s, (x - c) @ u) for x in Q], rn, False)
    return rows


def jointed(mat, w):
    """Logs side by side in one flat face each: their round edges and the dark joints between them are painted. Real gaps of a few millimetres are thinner than a point of the picture and glitter while one rides towards them."""
    def f(q):
        r = dict(mat.f(q)); up = q.NG[:, 2] > .5; d = np.minimum(q.uv[:, 1], w - q.uv[:, 1]); n = q.fbm(9, 3, .6, 71) - .5; j = step(d + n * .006, .013, .004) * up; e = step(d, .042, .008) * up; c = sc(r['c'], 1 - .40 * e); c = mix(c, C('#33261b'), j * .86); ch = step(q.fbm(23, 3, .6, 72), .60, .70) * step(d, .032, .014) * up * (1 - j); r['c'] = mix(c, C('#c9a878') * .9, ch * .45); r['h'] = r['h'] - .010 * j - .006 * e * e; return r
    return Mat(mat.name + '_j', f, avg=mat.avg, rough=mat.rough, spec=mat.spec)


def splits(b, line, mat, en, hw=1.2, w=.165, jit=.05, gap=0.):
    """Deck of split logs: flat side up, exactly on the riding line, round side with its bark down. The flat sides touch each other: a closed surface."""
    ub = P.timber('splitbark', '#6a5440', .55, 17); ub.dens = .4; top_ = jointed(mat, w)
    un = P.plain('mt_under', '#3d2e22', .9, .1)
    for (x0, z0), (x1, z1) in zip(line[:-1], line[1:]):                          # closed behind the round ends
        for y, sg in ((-hw + .014, 1), (hw - .014, -1)): b.face([(x0, y, z0 - .086), (x1, y, z1 - .086), (x1, y, z1 - .004), (x0, y, z0 - .004)][::sg], un, None, .5)
    for g, ((x0, z0), (x1, z1)) in enumerate(zip(line[:-1], line[1:])):
        L = math.hypot(x1 - x0, z1 - z0); n = max(1, round(L / w)); M4, _ = P.frame((x0, 0, z0), (x1, 0, z1))
        with b.at(m=M4):
            for i in range(n):
                a, e = L * i / n, L * (i + 1) / n; c, h = (a + e) / 2, (e - a) / 2; y0, y1 = -hw - jit * b.r.random(), hw + jit * b.r.random(); rn = float(b.r.random()); o = rn * 40; pr = [(a, 0.), (a + .006, -.040), (c - h * .55, -.085), (c + h * .55, -.085), (e - .006, -.040), (e, 0.)]
                b.face(((a, y0, 0), (e, y0, 0), (e, y1, 0), (a, y1, 0)), top_, ((o, 0), (o, w), (o + 2 * hw, w), (o + 2 * hw, 0)), rn)
                if (g, i) == (0, 0): b.face(((a, y1, 0), (a, y1, -.085), (a, y0, -.085), (a, y0, 0)), ub, ((o, 0), (o, .085), (o + 2 * hw, .085), (o + 2 * hw, 0)), rn)
                if (g, i) == (len(line) - 2, n - 1): b.face(((e, y0, 0), (e, y0, -.085), (e, y1, -.085), (e, y1, 0)), ub, ((o, 0), (o, .085), (o + 2 * hw, .085), (o + 2 * hw, 0)), rn)
                b.face([(u, y0, v) for u, v in pr[::-1]], en, [(u - c, v) for u, v in pr[::-1]], rn, True); b.face([(u, y1, v) for u, v in pr], en, [(u - c, v) for u, v in pr], rn, True); b.face(((a, y1, -.0855), (e, y1, -.0855), (e, y0, -.0855), (a, y0, -.0855)), un, None, rn)


def crib(b, line, t, XL, ys=(-1.06, 1.06), d=.25, x0=0.0, low=0.0, cross=True, front=True, earthfill=True):
    """Walls of stacked logs under a deck, with the ends of cross logs between them, filled with earth and stones."""
    r = b.r; top_z = lambda x: at(line, x) - .085; k = 0
    while True:
        z = low + d * .48 + k * d * .93; xs = [x for x in np.linspace(x0, XL, 160) if top_z(x) > z + d * .46]
        if not xs or max(xs) - min(xs) < .45: break
        a, e = min(xs) + .02, max(xs) + (.05 * r.random() if max(xs) > XL - .1 else 0)
        for y in ys: tubes(b, (a, y, z), (e + r.uniform(-.02, .08) * (e > XL - .1), y, z), d * .52, d * .47 + r.uniform(0, .015), t.pole if k % 3 != 1 else t.bark, t.end, 9, 1)
        if cross and k % 2 == 0:
            for x in np.arange(a + .35, e - .15, 1.15): x = x + r.uniform(-.1, .1); tubes(b, (x, ys[0] - .24 - .06 * r.random(), z + d * .47), (x, ys[1] + .22, z + d * .47), .075, .07, t.dark, t.end, 7)
        k += 1
    if earthfill:                                                                # cut along the deck: one straight edge would stand up through a hollow deck
        for y, sg, e in ((ys[0] + .05, 1, XL - .04), (ys[1] - .05, -1, XL - .1)):
            rn = float(b.r.random()); X = np.linspace(x0 + .1, e, 9); zt = [max(low - .09, top_z(x) - (.006 if 0 < i < 8 else .012)) for i, x in enumerate(X)]
            for i in range(8): q = [(X[i], y, low - .1), (X[i + 1], y, low - .1), (X[i + 1], y, zt[i + 1]), (X[i], y, zt[i])]; b.face(q[::sg], t.earth, None, rn)
    if earthfill: b.quad((x0 + .1, ys[1] - .05, low - .1), (XL - .04, ys[1] - .05, low - .1), (XL - .04, ys[0] + .05, low - .1), (x0 + .1, ys[0] + .05, low - .1), t.earth, .5)      # closed below: behind a drop one looks at it from underneath
    if front:
        if earthfill: b.face([(XL - .1, y, z) for y, z in ((ys[0] + .05, low - .1), (ys[1] - .05, low - .1), (ys[1] - .05, top_z(XL) - .012), (ys[0] + .05, top_z(XL) - .012))], t.earth, None, .5)      # behind the logs of the front
        j = 0
        while low + d * .5 + j * d * .95 + d * .5 < top_z(XL): z = low + d * .5 + j * d * .95; tubes(b, (XL - .10, ys[0] - .10, z), (XL - .10, ys[1] + .10, z), d * .48, d * .45, t.pole, t.end, 8); j += 1


def feet(b, t, pts, seed, s=1.0):
    """Stones and grass where a thing meets the ground."""
    for i, (x, y, q) in enumerate(pts): rockform(b, x, y, q * .25 * s, q * s, q * .8 * s, q * .62 * s, t.rock, seed + i, 1, 9, .13, low=-.25)


# ==================================================================================================== ramps
def kicker(name, h, angle, col, seed):
    b = B(name, seed); t = T(); line = kick(h, angle); XL = line[-1][0]; hw = 1.2; big = h > .9; arrows = [XL * k for k in ((.40, .62) if not big else (.34, .52, .70))]; deck = deckmat(name + '_deck', line, col, arrows, wood='#b4895a', seed=seed, age=.35); splits(b, line, deck, t.end, hw)
    b.quad((-.30, -1.15, -.03), (.02, -1.15, .004), (.02, 1.15, .004), (-.30, 1.15, -.03), earth('apron', 5, .0)); crib(b, line, t, XL, d=.25 if big else .22, x0=XL * .10)
    a = math.radians(angle); lip = P.timber(name + '_lip', '#b08a5c', .3, seed, paint=col, wear=.45); beam(b, (XL - .02, -hw - .06, h - .075), (XL - .02, hw + .06, h - .075), .05, .12, lip, r=.01)
    for s in (-1, 1): tubes(b, (XL * .62, s * 1.30, -.2), (XL * .62, s * 1.30, at(line, XL * .62) + .02), .065, .06, t.pole, t.end, 7); tubes(b, (XL - .16, s * 1.31, -.2), (XL - .16, s * 1.31, h + .10), .072, .065, t.pole, t.end, 7)
    if big: beam(b, (XL * .60, -1.31, .10), (XL - .18, -1.31, h - .22), .05, .07, t.dark)
    feet(b, t, ((XL * .30, -1.30, .20), (XL * .52, -1.42, .14), (XL - .26, -1.50, .22), (XL * .80, -1.45, .17), (XL * .4, 1.36, .22), (XL - .24, 1.48, .2)), seed); blades(b, t.grass, [(XL * .12, -1.24, 0), (XL * .95, -1.42, 0)], 46, .26, seed); blades(b, t.grass, [(XL * .12, 1.24, 0), (XL * .95, 1.42, 0)], 40, .26, seed + 1, (0, .5, 0))
    flag(b, XL - .16, 1.31, h, 1.05, pennon(name + '_flag', .58, .33, col, 'mountain', CREAM, None, 1.6), t.pole, Flutter(.58, .33, seed + 2)); del a; b.extras = dict(kind='ramp', top=top(line), surf='wood', lip=round(h, 3), angle=angle, half=1.2); return b


def kicker_log_s(): return kicker('kicker_log_s', .62, 17, RED, 131)
def kicker_log_m(): return kicker('kicker_log_m', 1.05, 25, RED, 132)
def kicker_log_l(): return kicker('kicker_log_l', 1.50, 31, RED, 133)


def landing_log(h=1.0, angle=22):
    b = B('landing_log', 134); t = T(); line = down(h, angle, 1.2, 2.8, 3.4); XL = line[-1][0]

    def fn(q):
        up = q.NG[:, 2] > .6; d = q.x; o = [(step(d, .50, .492) * up, RED, .45), (step(d, .50, .492) * (np.floor((q.y + 5 - (d - .25) * .8) / .24) % 2 > 0) * up, CREAM, .45), (step(np.abs(np.abs(q.y) - 1.10), .058, .052) * up * (d > .5), CREAM, .55)]
        for x in (1.75, 2.35): a = q.x - x + np.abs(q.y) * .62; o.append((step(np.abs(a), .125, .115) * step(np.abs(q.y), .70, .69) * up, CREAM, .60))
        return o + [(tyres(q, .3, XL) * up, '#2b2725', .25)]
    splits(b, line, over(P.timber('landing_log_w', '#b4895a', .35, 134, wear=.4), 'landing_log_deck', fn), t.end, 1.2); crib(b, line, t, XL, x0=.02, front=False)
    red = P.timber('landing_red', '#b08a5c', .3, 5, paint=RED, wear=.4); cr = P.timber('landing_cream', '#b08a5c', .3, 6, paint=CREAM, wear=.45)
    for j in range(4): z = .12 + j * .235; tubes(b, (-.02, -1.30, z), (-.02, 1.30, z), .125, .118, t.pole if j < 3 else t.bark, t.end, 9)
    for i in range(8): y = -1.08 + i * .309; b.quad((-.165, y + .30, .30), (-.165, y, .30), (-.165, y, .62), (-.165, y + .30, .62), red if i % 2 else cr); b.box(-.164, -.14, y, y + .30, .30, .62, t.dark, 'lr')
    with b.at(rot=90): [bale(b, y, .42, 0., 0 + 4 * i, _wd(), seed=60 + i) for i, y in enumerate((-.62, .42))]
    for s in (-1, 1): tubes(b, (.0, s * 1.33, -.2), (.0, s * 1.33, h + .12), .075, .068, t.pole, t.end, 7)
    feet(b, t, ((.55, -1.36, .2), (1.6, -1.40, .16), (2.7, -1.34, .22), (3.6, -1.35, .13), (1.1, 1.36, .2)), 134); blades(b, t.grass, [(.3, -1.38, 0), (4.4, -1.30, 0)], 60, .25, 5); blades(b, t.grass, [(.3, 1.38, 0), (4.4, 1.30, 0)], 45, .25, 6, (0, .5, 0)); b.extras = dict(kind='ramp', top=top(line), surf='wood', half=1.2); return b


_w = []
def _wd():
    if not _w: _w.append(R.W())
    return _w[0]


# ==================================================================================================== blocks
def sawn(name='sawn', L=12.0, hw=.6):
    """Side of a trunk sawn flat: growth rings that open into long arches, knots the grain flows around, drying cracks; cut across with the chain saw every hand's breadth so that tyres find a hold,
    earth in the cuts, a trodden track in the middle, moss creeping in from the bark."""
    A, D = C('#bd9464'), C('#85603a'); KN = [(.9, .30, .040), (2.35, -.24, .034), (3.9, .12, .030), (5.2, -.40, .045), (6.7, .36, .036), (8.05, -.08, .032), (9.3, .27, .042), (10.6, -.33, .036), (11.5, .10, .028)]

    def f(q):
        x, y = q.x, q.y; w = q.fbm((.7, 2.6, 1), 4, .6, 1) - .5; pull = np.zeros(q.n, np.float32); kr = np.full(q.n, 9., np.float32)
        for kx, ky, r in KN: e = np.hypot((x - kx) / 1.35, y - ky); pull += .030 * np.exp(-(e / (r * 2.1)) ** 2); kr = np.minimum(kr, e / r)
        dep = .20 + .060 * np.sin(x * .55 + .6) + .030 * np.sin(x * 1.3) + .05 * w; ring = np.sqrt(y ** 2 + dep ** 2) + pull + .0045 * (q.fbm((5, 26, 1), 3, .55, 2) - .5); t_ = (ring / .0175) % 1; late = step(t_, .42, .93) * (1 - step(t_, .955, 1.)); year = rand(np.floor(ring / .0175), 0 * x, seed=5)
        fi = fbm(np.column_stack([x * 3.2, y * 135, x * 0]).astype(np.float32), 1, 3, .55, 3); big = q.fbm(1.15, 4, .6, 7); c = mix(A, D, late * (.55 + .4 * year)); c = sc(c, (.80 + .34 * fi) * (.90 + .18 * year)); c = mix(c, C('#9c948a'), step(big, .46, .72) * .50); c = mix(c, C('#7c5433'), step(q.fbm(2.1, 4, .6, 8), .60, .78) * .35)
        kn = step(kr, 1.0, .82); c = mix(c, sc(np.broadcast_to(C('#6b4427'), (q.n, 3)), .72 + .5 * np.abs(np.sin(kr * 11))), kn * .9); c = mix(c, C('#3c2616'), step(np.abs(kr - 1.02), .12, .02) * .75); crk = np.zeros(q.n, np.float32)
        for y0, sl, x0, x1, wd in ((-.31, .012, .5, 3.6, .0070), (.16, -.010, 2.1, 5.3, .0080), (-.07, .008, 6.6, 10.2, .0070), (.33, .006, 8.1, 11.7, .0065), (-.42, -.006, 5.6, 8.2, .0060), (.44, -.008, .9, 3.2, .0060)): u = np.clip((x - x0) / (x1 - x0), 0, 1); tp = np.sqrt(np.maximum(4 * u * (1 - u), 0)) * wd * (.5 + 1.0 * q.fbm((3.3, 1, 1), 2, .5, 41)); crk = np.maximum(crk, step(np.abs(y - y0 - sl * (x - x0) - .034 * (q.fbm((2.2, .1, .1), 4, .6, 42) - .5)), tp, tp * .3) * (tp > .0012))
        # the cuts of the saw: each with a slant, a length and a depth of its own
        g = .23; k = np.floor((x + .10 * y) / g); cut = np.zeros(q.n, np.float32); lip = np.zeros(q.n, np.float32)
        for o in (-1, 0, 1): i = k + o; r1, r2, r3, r4 = (rand(i, 0 * i, seed=z) for z in (21, 22, 23, 24)); xc = (i + .5 + (r1 - .5) * .42) * g + (y - .05) * (r2 - .5) * .30 - .10 * y + .004 * np.sin(y * 21 + i); lo, hi = -.50 + .42 * r3, .50 - .42 * r4; inn = step(y, lo, lo + .05) * step(y, hi, hi - .05); e = np.abs(x - xc); cut = np.maximum(cut, step(e, .0050, .0014) * inn * (.40 + .60 * r1)); lip = np.maximum(lip, step(e, .015, .006) * inn)
        c = sc(c, 1 + .16 * lip * (1 - cut)); c = mix(c, C('#6b4e34'), np.clip(np.maximum(cut * .62, crk * .70), 0, 1)); worn = step(np.abs(y - .03 * np.sin(x)), .34, .08); c = mix(c, C('#cdb189') * .86, worn * .26 * (1 - cut)); c = mix(c, C('#5a4532'), step(q.fbm(6.5, 5, .62, 14) + .16 * worn, .60, .78) * .42)                        # earth from the tyres
        ty = tyres(q, 0, L); c = mix(c, C('#4b3a2a'), ty * .50); n = q.fbm(24, 4, .62, 9); e = step(np.abs(y) + (q.fbm(3.2, 5, .64, 8) - .5) * .62, hw - .10, hw + .03); c = mix(c, sc(np.broadcast_to(C('#696b34'), (q.n, 3)), .45 + 1.05 * n), e * .85)
        return dict(c=c, h=.0018 * (1 - late) + .0008 * fi - .010 * np.clip(crk, 0, 1) - .005 * cut + .010 * e * n + .004 * (big - .5), paint=0., rough=.85)
    m = Mat(name, f, avg=A * .75, rough=.85, spec=.12); m.dens = 2.0; return m


def rootskin(name='rootskin'):
    """Skin of roots that were in the ground until yesterday: brown, fine folds, dark earth in them, a scraped pale place here and there."""
    A, D = C('#8a6a4b'), C('#4d3827')

    def f(q): n = q.fbm(17, 4, .62, 1); g = q.fbm(46, 3, .6, 2, ridged=True); e = q.fbm(5.5, 5, .62, 3); c = mix(D, A, np.clip(n * 1.5 - .3, 0, 1)); c = sc(c, 1 - .38 * step(g, .45, .75)); c = mix(c, C('#5b4531'), step(e, .50, .68) * .8); c = mix(c, C('#a98a63'), step(e, .27, .18) * .6); return dict(c=sc(c, .55 + .45 * step(q.ao, .1, .8)), h=.004 * n - .004 * g, paint=0., rough=.95)
    return Mat(name, f, avg=(A + D) / 2, rough=.95, spec=.08)


def shelf_fungus():
    """Bracket fungus: zones of rust, ochre and brown, a pale rim. uv: distance from where it grows (0 … 1), angle."""
    def f(q): r = q.uv[:, 0]; n = q.fbm(38, 3, .6, 3); z = .5 + .5 * np.sin(r * 21 + 2.4 * (n - .5)); c = mix(C('#5d3d27'), C('#a9713c'), z * .8); c = mix(c, C('#d2a566'), step(r, .55, .8) * .7); c = mix(c, C('#efe2c4'), step(r, .84, .95)); c = mix(c, C('#cdbb98'), step(q.N[:, 2], .1, -.3) * .8); return dict(c=sc(c, .78 + .42 * n), h=.004 * z, paint=0., rough=.6)
    m = Mat('shelf_fungus', f, avg='#a07a4c', rough=.6, spec=.2); m.dens = 1.5; return m


def shelf(b, o, out, w, m, k=7):
    """One bracket: half a disc that stands out of the bark at `o`, level, thick where it grows, thin at the rim."""
    o = np.asarray(o, float); d = np.array([out[0], out[1], 0.]); d /= np.linalg.norm(d); sd = np.array([-d[1], d[0], 0]); sid = b._sid(); A_ = np.linspace(-1.62, 1.62, k); wob = [1 + .09 * math.sin(3.1 * a + o[0] * 9) for a in A_]; E = [o + sd * w * q * math.sin(a) + d * w * .92 * q * math.cos(a) for a, q in zip(A_, wob)]; M_ = [o + (e - o) * .55 + (0, 0, w * .26) for e in E]; t0 = o - d * w * .1 + (0, 0, w * .40); u0 = o - d * w * .1 - (0, 0, w * .20)
    for i in range(k - 1):
        a, c = i / (k - 1), (i + 1) / (k - 1); b.face((E[i], E[i + 1], M_[i + 1], M_[i]), m, ((1, a), (1, c), (.55, c), (.55, a)), .5, True, sid); b.face((M_[i], M_[i + 1], t0), m, ((.55, a), (.55, c), (0, a)), .5, True, sid); b.face((E[i + 1], E[i], u0), m, ((1, c), (1, a), (0, a)), .5, True)


def pebble(b, x, y, z, rx, ry, rz, m, seed, sub=1):
    """Stone worn round by water and frost: a few broad flats, soft edges between them, no facets."""
    from kit_uludag_rocks import ico
    r = np.random.default_rng(seed); D, F = ico(sub); N = r.normal(0, 1, (9, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True); h = r.uniform(.74, .95, 9); c = D @ N.T; t = np.where(c > .1, h / np.maximum(c, .1), 9.); R = -np.log(np.exp(-14 * np.minimum(t, 1.1)).sum(1) + math.exp(-14 * 1.08)) / 14; P = D * (R * (1 + .22 * (fbm((D * 1.6 + seed).astype(np.float32), 1, 3, .55, seed) - .5)))[:, None] * (rx, ry, rz); a = r.uniform(0, TAU); P = np.column_stack([P[:, 0] * math.cos(a) - P[:, 1] * math.sin(a) + x, P[:, 0] * math.sin(a) + P[:, 1] * math.cos(a) + y, P[:, 2] + z]); sid = b._sid(); q = float(r.random())
    for f in F: b.face([P[i] for i in f], m, None, q, True, sid)


def rootearth():
    """Dark soil of the root plate with fine roots and a few stones."""
    A = C('#4f3c2c')
    def f(q): n = q.fbm(9, 5, .62, 1); fr = step(np.abs(q.fbm((2.2, 6, 6), 4, .6, 2) - .5), .020, .004); fr2 = step(np.abs(q.fbm((2.2, 7, 5), 4, .6, 5) - .5), .016, .003); from noise import cells; f1, e, r, _ = cells(q.P, .13, .95, 3); st = step(f1, .034, .026) * (r > .80); c = sc(np.broadcast_to(A, (q.n, 3)), .45 + 1.05 * n); c = mix(c, sc(np.broadcast_to(C('#8a6e52'), (q.n, 3)), .7 + .6 * n), np.maximum(fr, fr2) * .8); c = mix(c, C('#8c867a'), st * .8); return dict(c=sc(c, 1 - .5 * step(q.ao, .1, .9)), h=.05 * n + .012 * np.maximum(fr, fr2) + .02 * st, paint=0., rough=.95)
    return Mat('rootearth', f, avg=A * .8, rough=.95, spec=.05)


def log_ride():
    """Fallen giant fir, 12 m: upper side sawn flat (z = 0, y -0.6 … 0.6), a rim of bark along it, round bark sides with moss and bracket fungi; at the left end the clod it tore out of the ground, round, with
    roots that bend and branch; it rests on earth and stones (to z = -4.5). In the picture deck and bark are cut in the middle: so they get nearly twice the points per metre."""
    from kit_uludag_green import bark_fir
    b = B('log_ride', 141); t = T(); r = b.r; bk = bark_fir('bark_giant', '#94816b', '#4e4035', .70, 1.15, True, '#6f6d38'); bk.dens = 1.15; rk = granite('logrock', moss=.42, seed=12, soil=.3, c=('#7d7567', '#958b7a', '#aaa08b'), mossy=('#56552a', '#87803f'), crack=.5, detail=.5); rk.dens = .8      # (olive moss and warm stone: on the side without sun only the blue sky lights them, and clean green turns to emerald there)
    L = 12.0; hw = .6; Rr = .87; n = 18; m = 14; half = m // 2; hz = sawn(); a0 = math.asin(hw / Rr); rows = []; ea = earth('logearth', 3, .8, '#6d5842', .72, ('#4c4c26', '#87833f')); ea.dens = .42; t.grass.dens = .55
    for i in range(m + 1):
        x = L * i / m; R_ = Rr * (1 + .30 * max(0, 1 - x / 1.6) ** 2 - .035 * i / m); zc = -math.sqrt(max(.01, (Rr * (1 - .035 * i / m)) ** 2 - hw ** 2)); row = []
        for k in range(n + 1):
            u = k / n; u = .5 * u + .5 * (.5 - .5 * math.cos(math.pi * u)); a = a0 + (TAU - 2 * a0) * u; bump = .030 * math.sin(x * 2.7 + 5 * a) + .024 * math.sin(x * 5.3 - 3 * a) + .028 * math.sin(3 * a + x * .7) + .020 * math.sin(7 * a + x * 1.9); y, z = -math.sin(a) * R_ * (1 + bump), zc + math.cos(a) * R_ * (1 + bump)
            if k in (0, n): s_ = -1 if k == 0 else 1; y, z = s_ * (hw + .012 * math.sin(x * 3 + s_)), 0.
            elif k in (1, n - 1): s_ = -1 if k == 1 else 1; y, z = s_ * (hw + .075 + .022 * math.sin(x * 4.1 + s_ * 2) + .012 * math.sin(x * 9.7)), -.020 - .014 * math.sin(x * 3.3 + s_)
            else: z = min(z, -.045)
            row.append((x + (.06 * math.sin(k * 2.1) if i == m else 0), y, z))
        rows.append(row)
    for h_ in range(2):
        sid = b._sid(); sd2 = b._sid()
        for i in range(h_ * half, half + h_ * (m - half)):
            o = np.array((-6e-4 if h_ and i == half else 0., 0, 0)); p0, p1 = [np.array(p) + o for p in rows[i]], [np.array(p) for p in rows[i + 1]]
            for k in range(n): b.face((p0[k], p1[k], p1[k + 1], p0[k + 1]), bk, None, .4, True, sid)
            b.face((p0[0], p1[0], p1[n], p0[n]), hz, None, .5, False, sd2)
    e = [(L, p[1], p[2]) for p in rows[m]]; b.face(e[::-1], t.end, [(p[1], p[2] + .6) for p in e][::-1], .5, True)
    # the clod: a thick plate of earth as it comes out of the ground with a flat root, torn and lumpy, trodden down where the wheels go over it
    root = rootskin(); root.dens = .95; plate = rootearth(); cz = -.68; lim = lambda y, z: min(z, -.075 + .55 * float(step(np.float64(abs(y)), .88, 1.35))); nu, nv = 9, 24; sid = b._sid(); G = []
    for i in range(nu + 1):
        th = math.radians(8 + 122 * (i / nu) ** .86); ring = []
        for j in range(nv): ph = TAU * j / nv; d = np.array([-math.cos(th) * .44, math.sin(th) * math.cos(ph) * 1.12, math.sin(th) * math.sin(ph) * 1.08]); k = 1 + .46 * (float(fbm(np.array([d * 1.5 + 3.1], np.float32), 1, 4, .6, 17)[0]) - .5) + .16 * (float(fbm(np.array([d * 4.2 + 1.7], np.float32), 1, 2, .6, 18)[0]) - .5); q = np.array([.12, 0, cz]) + d * k; q[2] = lim(q[1], q[2]); ring.append(q)
        G.append(ring)
    tip = sum(G[0]) / nv - np.array([.03, 0, 0])
    for j in range(nv):
        j1 = (j + 1) % nv; b.face((tip, G[0][j], G[0][j1]), plate, None, .5, True, sid)
        for i in range(nu): b.face((G[i][j], G[i + 1][j], G[i + 1][j1], G[i][j1]), plate, None, .5, True, sid)

    def grow(p, d, l, r0, sag, turn, k=4, sides=5):                              # a root: it wanders, sinks under its own weight and gets thin
        p = np.array(p, float); d = np.array(d, float); d /= np.linalg.norm(d); P_ = [p.copy()]; w = np.cross(d, (1., .2, .1)); w /= np.linalg.norm(w)
        for i in range(k): d = d + w * turn * (i + 1) / k * (.55 + .45 * math.sin(i * 2.3 + p[1] * 7)) + np.array([.10 * r.normal(), .12 * r.normal(), -sag * (i + 1) / k]); d /= np.linalg.norm(d); p = p + d * l / k; p[2] = lim(p[1], p[2]); P_.append(p.copy())
        q = spline(P_, 2); q[:, 2] = [lim(v[1], v[2]) for v in q]; b.tube(q, r0 * (1 - .86 * np.linspace(0, 1, len(q)) ** .8), root, sides); return q
    for i, ph in enumerate(np.radians([4, 34, 68, 108, 146, 178, 206, 236, 266, 298, 334])):          # 0: right, 90: up, 180: left. Out of the trunk, half buried in the face of the plate, then free beyond its rim, bent and pulled down by their own weight
        up = math.sin(ph) > .4; far = r.uniform(1.18, 1.72) * (.70 if up else 1.); R0 = r.uniform(.060, .108) * (.8 if up else 1.); turn = r.choice([-1, 1]) * r.uniform(.15, .55); P_ = []
        for x, f, w in ((-.40, .16, 0.), (-.47, .36, .1), (-.41, .56, .4), (-.27, .74, .3), (-.10, .88, .8), (r.uniform(-.25, .20), 1., 1.)): q = ph + turn * w + .075 * r.normal(); z = cz + math.sin(q) * far * f - (.30 * f ** 3 if not up else .30 * f ** 2); y = math.cos(q) * far * f * (1.12 if up else 1.); P_.append((x + .035 * r.normal(), y, lim(y, z) - (.06 if up else 0.)))
        q = spline(P_, 2); u = np.linspace(0, 1, len(q)); b.tube(q, R0 * (1 - .84 * u ** .85) * (1 + .16 * np.sin(u * 17 + i)), root, 5)
        for f, w in ((.60, 1 if i % 2 else -1),):
            j = int(f * (len(q) - 1)); v = q[j + 1] - q[j - 1]; v /= np.linalg.norm(v) + 1e-6; sdw = np.cross(v, (1., 0, 0)); sdw /= np.linalg.norm(sdw) + 1e-6; q2 = grow(q[j], v + sdw * w * r.uniform(.6, 1.1) + np.array([r.uniform(-.3, .1), 0, 0]), far * r.uniform(.26, .42), R0 * .40, .35, w * .5, 3, 4)
            v2 = q2[-1] - q2[-2]; grow(q2[len(q2) // 2], v2 - sdw * w * .02, far * .16, R0 * .16, .5, -w * .6, 2, 3)
    for i in range(12):                                                                                         # thin ones that hang from the rim
        ph = math.radians(r.uniform(182, 358)); y, z = math.cos(ph) * r.uniform(.8, 1.1), cz + math.sin(ph) * r.uniform(.75, 1.02); l = r.uniform(.25, .65); x = r.uniform(-.30, .10); b.tube([(x, y, z), (x + r.uniform(-.1, .1), y + r.uniform(-.12, .12), z - l * .55), (x + r.uniform(-.16, .16), y + r.uniform(-.2, .2), z - l)], [.016, .011, .004], root, 3)
    for i, (y, z, q) in enumerate(((-.98, -.50, .13), (.86, -.95, .15), (-.35, -1.35, .17), (.45, -.42, .10), (1.12, -.35, .11))): pebble(b, -.36 + .30 * abs(y), y, z, q, q * .85, q * .8, rk, 1500 + i)      # stones it brought up
    xs = np.linspace(-.6, L + .7, 15); sid = b._sid(); prof = [(-2.35, -4.6), (-1.75, -3.0), (-1.25, -1.95), (-.72, -1.30), (0, -1.15), (.72, -1.30), (1.25, -1.9), (1.75, -3.0), (2.3, -4.6)]; G = [[(x + .12 * math.sin(j * 3 + i), y * (1 + .10 * math.sin(i * 1.9 + j)), z - .12 - .20 * math.sin(i * 1.3 + j * .8) * (z > -4) - (.5 if i in (0, 14) and z > -4 else 0)) for j, (y, z) in enumerate(prof)] for i, x in enumerate(xs)]
    for i in range(14):
        for j in range(8): b.face((G[i][j], G[i + 1][j], G[i + 1][j + 1], G[i][j + 1]), ea, None, .5, False, sid)
    for i in (0, 14): b.face(G[i], ea, None, .5, i == 14)
    b.quad((-.6, 2.2, -4.7), (L + .7, 2.2, -4.7), (L + .7, -2.2, -4.7), (-.6, -2.2, -4.7), ea, .5)
    for i, (x, y, z, q) in enumerate(((.9, -1.25, -1.62, .42), (2.7, -1.10, -1.52, .32), (4.4, -1.35, -1.78, .52), (6.6, -1.10, -1.55, .31), (8.5, -1.32, -1.74, .48), (10.6, -1.12, -1.60, .38), (3.4, 1.22, -1.64, .43), (5.7, 1.15, -1.58, .30), (8.0, 1.27, -1.74, .48), (10.9, 1.15, -1.62, .36))): pebble(b, x, y, z, q * 1.15, q * .95, q * .78, rk, 1410 + i)
    for i, (x, a, l) in enumerate(((2.2, 1.35, .50), (4.9, 1.9, .40), (7.3, 1.25, .62), (9.6, 1.6, .5), (3.5, -1.5, .5), (8.3, -1.3, .55))):      # stubs of branches, thick where they leave the wood, broken off
        d = np.array([.16, -math.sin(a), math.cos(a)]); d /= np.linalg.norm(d); o = np.array([x, 0, -.63]); p = [o + d * (1, .80, .80), o + d * (1, .92, .92) + (.02, 0, 0), o + d * (.86 + l * .55) + (.05, 0, .03), o + d * (.86 + l) + (.12, 0, .10)]; b.tube(p, [.150, .092, .070, .052], bk, 7); tubes(b, p[3] - d * .01, p[3] + d * .035, .050, .040, t.end, t.end, 7, 1)
    fu = shelf_fungus()
    for i, (x, sd_) in enumerate(((1.55, 1), (3.0, -1), (4.15, 1), (6.05, 1), (7.0, -1), (9.05, 1), (10.35, -1), (11.2, 1))):                       # brackets: families of three or four, one above the other
        for j in range(3 + i % 2): a = .98 + .20 * j + .05 * math.sin(i * 3 + j); w = (.125, .150, .105, .075)[j] * (1 + .16 * math.sin(i * 1.7)); shelf(b, (x + (.10, -.07, .13, -.02)[j], sd_ * math.sin(a) * .865, -.63 + math.cos(a) * .865), (.12 * (-1) ** j, sd_), w, fu)
    blades(b, t.grass, [(0, -1.3, -1.75), (L, -1.3, -1.75)], 100, .34, 7); blades(b, t.grass, [(0, 1.3, -1.75), (L, 1.3, -1.75)], 70, .34, 8, (0, .5, 0)); b.extras = dict(kind='roof', top=[[0., 0.], [L, 0.]], surf='wood', half=.6, body=1.5); return b


def sod(name='sod', half=1.2):
    """Grass roof: turf of single blades, clover and flowers; in the middle it is worn away down to the planks on which one rides."""
    import copy
    from noise import cells, rand
    base = P.timber(name + '_wood', '#a08058', .6, 31); W1, L1 = .235, 2.6

    def f(q):
        # planks along the ride, joints and nails
        i = np.floor(q.y / W1); v = q.y - i * W1; sx = q.x / L1 + (i % 3) * .37; j = np.floor(sx); u = (sx - j) * L1; o = copy.copy(q); o.uv = np.column_stack([u, v]).astype(np.float32); o.rnd = rand(i.astype(int) * 7 + 90, j.astype(int) + 5, seed=9).astype(np.float32); r = base.f(o); jo = np.maximum(step(np.minimum(v, W1 - v), .0085, .0025), step(np.minimum(u, L1 - u), .007, .002)); na = step(np.hypot(np.minimum(u, L1 - u) - .06, np.minimum(v, W1 - v) - .045), .009, .004); ro = step(np.minimum(v, W1 - v), .030, .008)
        tr = step(np.abs(q.y), .62, .2); wood = sc(r['c'], (1 + .18 * tr) * (1 - .22 * ro)); wood = mix(wood, C('#2f241a'), np.maximum(jo * .88, na * .7))
        # turf: blades lie in all directions, lighter at their tips; darker tufts, dry spots
        n = q.fbm(5.5, 5, .62, 1); w = q.fbm(1.1, 4, .6, 2); way = q.fbm(7.5, 3, .6, 6); tilt = lambda a: np.column_stack([q.x * math.cos(a) + q.y * math.sin(a), q.y * math.cos(a) - q.x * math.sin(a), q.z]).astype(np.float32); bl = np.where(way > .5, q.fbm((130, 24, 24), 3, .6, 3, P=tilt(.5)), q.fbm((24, 130, 24), 3, .6, 4, P=tilt(.25))); tu = q.fbm(13, 4, .6, 5); lift = np.clip(.62 * bl + .55 * tu - .10, 0, 1); g = mix(C('#2b3d1b'), C('#627a34'), step(lift, .22, .58)); g = mix(g, C('#9ca550'), step(lift, .56, .80)); g = mix(g, C('#b0a558') * .9, step(w + .3 * (tu - .5), .56, .74) * .5); g = sc(g, .72 + .52 * n)
        _, ed, k2, _ = cells(q.P.astype(np.float32), .034, .95, 11); cl = step(q.fbm(2.3, 3, .55, 12), .55, .62) * step(ed, .002, .010); g = mix(g, sc(mix(C('#435f2b'), C('#7a9143'), k2), .8 + .4 * bl), cl * .75)      # clover
        f1, _, k1, _ = cells(q.P.astype(np.float32), .115, .95, 13); on = (k1 > .70) * step(q.fbm(1.6, 3, .55, 14), .44, .54); hue = (k1 * 17.3) % 1; fl = step(f1, .017, .010) * on; g = mix(g, np.where((hue < .5)[:, None], C('#f6f2e4'), np.where((hue < .85)[:, None], C('#f2cb3a'), C('#a67bd0'))), fl); g = mix(g, C('#e0a020'), step(f1, .007, .004) * on * (hue < .5))
        # the worn edge: blades hang over the planks, a shadow under them, earth and moss on the wood
        d = np.abs(q.y) - (.98 + (n - .5) * .62 + (w - .5) * .55 + (bl - .5) * .34 + (tu - .5) * .30); k = step(d, -.012, .012); sh = step(d, -.13, .0) * (1 - k); so = step(d + .4 * (q.fbm(9, 4, .6, 8) - .5), -.30, -.06) * (1 - k); wood = mix(wood, sc(np.broadcast_to(C('#5d4a30'), (q.n, 3)), .5 + .9 * tu), so * .72); wood = mix(wood, C('#66803a') * .8, step(q.fbm(16, 4, .62, 9), .60, .72) * step(d, -.60, -.10) * (1 - k) * .75); wood = sc(wood, 1 - .52 * sh)
        ty = tyres(q, 0, 9.4) * (1 - k); wood = mix(wood, C('#4b3a2a'), ty * .4)
        return dict(c=mix(wood, g, k), h=((r['h'] - .010 * jo) * (1 - k) + k * (.020 + .030 * lift + .010 * fl)).astype(np.float32), paint=0., rough=.9)
    m = Mat(name, f, avg='#7a8a4a', rough=.9, spec=.1); m.dens = 1.5; return m


def barn_roof():
    """Low barn: stone below, timber above; its flat roof of boards and turf is ridden (z = 0, x 0 … 9.4, y -1.9 … 3.6). Street 2.5 m below."""
    b = B('barn_roof', 151); t = T(); L = 9.4; y0, y1 = -1.75, 3.45; zs = -2.5; st = S.stone('barnstone', 'rubble', ('#9d998e', '#87837a', '#b5afa0', '#79766f'), '#7c725f', .34, moss=.45, seed=3); wd = P.timber('barnwood', '#8a5f3a', .45, 41); lt = P.timber('barnlight', '#b48a58', .4, 42); so = sod(); red = P.timber('barnred', '#8a6a48', .4, 43, paint='#a83a24', wear=.55); r = b.r
    nx = 16                                                                       # riding surface: strips, exactly level
    for i in range(nx): a, e = L * i / nx, L * (i + 1) / nx; b.face(((a, y0 - .22, 0), (e, y0 - .22, 0), (e, y1 + .22, 0), (a, y1 + .22, 0)), so, ((a, 0), (e, 0), (e, 5.6), (a, 5.6)), .5)
    for x, sg in ((0, -1), (L, 1)): b.face([(x, y0 - .22, -.03), (x, y1 + .22, -.03), (x, y1 + .22, 0), (x, y0 - .22, 0)][::sg], so, ((0, 0), (0, 5.6), (.03, 5.6), (.03, 0)), .5)      # cut edge of the turf above the end boards
    gb = P.timber('barnedge', '#7a583a', .55, 44); rbox(b, -.05, L + .05, y0 - .27, y0 - .20, -.26, .035, gb, .012); rbox(b, -.05, L + .05, y1 + .20, y1 + .27, -.26, .035, gb, .012); rbox(b, -.09, -.0, y0 - .27, y1 + .27, -.26, -.004, gb, .012, '', 'y'); rbox(b, L, L + .09, y0 - .27, y1 + .27, -.26, -.004, gb, .012, '', 'y')
    fr = S.leaf('blades', '#4a7030', '#98b050', soft=.5); blades(b, fr, [(0, y0 - .16, 0), (L, y0 - .16, 0)], 230, .24, 3); blades(b, fr, [(0, y1 + .12, 0), (L, y1 + .12, 0)], 130, .24, 4, (0, .3, 0))
    zt = -.30; zm = -1.45                                                       # walls: stone foot, log beam, boards
    b.quad((0, y1, -5), (L, y1, -5), (L, y0, -5), (0, y0, -5), t.dark)
    for i in range(int((y1 - y0) / .62) + 1): y = y0 + .18 + i * .62; tubes(b, (-.30, y, -.36), (.4, y, -.36), .085, .085, t.pole, t.end, 9, caps=(True, False))
    for i in range(int(L / .72) + 1): x = .22 + i * .72; x < L and tubes(b, (x, y0 - .24, -.36), (x, y0 + .3, -.36), .08, .08, t.pole, t.end, 8, caps=(True, False))
    b.quad((0, y1, -5), (0, y0, -5), (0, y0, zm), (0, y1, zm), st); b.quad((0, y0, -5), (L, y0, -5), (L, y0, zm), (0, y0, zm), st); b.quad((L, y0, -5), (L, y1, -5), (L, y1, zm), (L, y0, zm), st); b.quad((L, y0, zm), (L, y1, zm), (L, y1, zt), (L, y0, zt), wd, .5); b.quad((L, y1, -5), (0, y1, -5), (0, y1, zt), (L, y1, zt), wd)
    beam(b, (.03, y1 + .05, zm), (.03, y0 - .05, zm), .20, .18, t.beam); beam(b, (-.05, y0 + .03, zm), (L, y0 + .03, zm), .20, .18, t.beam); b.quad((0, y0, zt), (L, y0, zt), (L, y1, zt), (0, y1, zt), t.dark)

    def boards(o, u, x0, x1, z0, z1, holes=()):                                 # upright boards with cover strips on a wall
        n = round((x1 - x0) / .19)
        for i in range(n):
            a, e = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
            if any(h[0] - .02 < (a + e) / 2 < h[1] + .02 for h in holes): continue
            with b.at(m=o): rbox(b, a + .004, e - .004, -.03 - .008 * r.random(), .02, z0, z1, wd, .005, 'bu', 'z')
    from shape import R as Rot, T as Tr
    left = Tr(0, y1, 0) @ Rot('z', -90); W_ = y1 - y0; boards(left, 0, 0, W_, zm + .09, zt, [(1.55, 3.45)]); boards(Tr(0, y0, 0), 0, 0, L, zm + .09, zt, [(2.0, 2.9), (5.6, 6.5)])
    with b.at(m=left):                                                           # barn door on the left wall: the rider comes towards it
        x0, x1 = 1.55, 3.45; b.box(x0, x1, .02, .4, zs - .1, zt, t.dark, 'ft'); b.quad((x0, -.012, zs - .1), (x1, -.012, zs - .1), (x1, -.012, zt), (x0, -.012, zt), t.dark, .5); beam(b, (x0 - .07, -.05, zs - .2), (x0 - .07, -.05, zt), .12, .14, t.beam); beam(b, (x1 + .07, -.05, zs - .2), (x1 + .07, -.05, zt), .12, .14, t.beam); beam(b, (x0 - .2, -.06, zt - .06), (x1 + .2, -.06, zt - .06), .14, .14, t.beam)
        for k in range(2):
            c0, c1 = x0 + k * .95 + .01, x0 + (k + 1) * .95 - .01
            for i in range(5): a = c0 + (c1 - c0) * i / 5; rbox(b, a + .003, a + (c1 - c0) / 5 - .003, -.045, -.015, zs + .06, zt - .14, red, .005, 'b', 'z')
            for z in (zs + .30, zt - .42): rbox(b, c0 + .02, c1 - .02, -.075, -.045, z, z + .13, lt, .006, 'b')
            beam(b, (c0 + .08 if k else c1 - .08, -.06, zs + .42), (c1 - .08 if k else c0 + .08, -.06, zt - .44), .03, .12, lt, up=(0, 1, 0)); [rbox(b, (c0 if k == 0 else c1 - .32), (c0 + .32 if k == 0 else c1), -.085, -.075, z + .045, z + .085, t.iron, .003, 'b') for z in (zs + .30, zt - .42)]
        b.tube([(x0 + .86, -.08, zs + 1.0), (x0 + .86, -.12, zs + 1.06), (x0 + .86, -.12, zs + 1.2), (x0 + .86, -.08, zs + 1.26)], .012, t.iron, 5)
        hx = .72                                                                 # horse shoe, lantern, tools, milk cans beside the door
        b.tube([(hx + .11 * math.sin(a), -.04, -.92 + .13 * math.cos(a)) for a in np.linspace(-2.5, 2.5, 9) + math.pi], .016, t.iron, 5)
        for x, l in ((4.05, 1.5), (4.35, 1.35)): b.tube([(x, -.09, zs + .02), (x + .05, -.06, zs + l)], .017, t.beam, 6); 
        rbox(b, 3.93, 4.19, -.12, -.08, zs, zs + .12, t.iron, .004); [b.tube([(4.40 + d, -.07, zs + 1.35), (4.40 + d * 1.6, -.08, zs + 1.60)], .008, t.iron, 4) for d in (-.07, 0, .07)]
        can = P.shine('milkcan', '#8b9094', .32, 5, .5, rust=.2); [b.lathe([(.15, 0), (.16, .03), (.16, .38), (.09, .50), (.09, .58), (.115, .60), (.115, .64), (0, .66)], can, 12, x, -.32, zs) for x in (.42, .82)]
        bl = _wd(); bale(b, 1.02, -1.0, zs, 14, bl, seed=71); bale(b, .55, -.95, zs + .37, -8, bl, seed=72); bale(b, .1, -1.0, zs, 4, bl, seed=73)
    win = S.glass('barnglass', seed=4)
    with P.apart(b, 1511):                                                       # right end: log beam, boards, hay door; soffit behind the edge boards
        beam(b, (L - .03, y0 - .05, zm), (L - .03, y1 + .05, zm), .20, .18, t.beam)
        with b.at(x=L, y=0, rot=90):
            n = 14
            for i in range(n): a, e = y0 + W_ * i / n, y0 + W_ * (i + 1) / n; (.05 < (a + e) / 2 < 1.65) or b.box(a + .004, e - .004, -.028 - .010 * (i % 2), .0, zm + .09, zt, wd, 'bu')
            b.quad((.05, -.004, zm + .09), (1.65, -.004, zm + .09), (1.65, -.004, zt), (.05, -.004, zt), t.dark, .5)
            for i in range(6): a = .10 + 1.5 * i / 6; b.box(a + .004, a + .246, -.030, -.004, zm + .13, zt - .10, red, 'b')
            for z in (zm + .26, zt - .32): b.box(.12, 1.58, -.055, -.030, z, z + .11, lt, 'b')
            for a, e, z0, z1 in ((-.02, .10, zm + .09, zt), (1.60, 1.72, zm + .09, zt), (.10, 1.60, zt - .10, zt)): b.box(a, e, -.065, .0, z0, z1, t.beam, 'b')
        for a, e, c, d in ((0, L, y0 - .21, y0 + .35), (0, L, y1 - .35, y1 + .21), (-.01, .35, y0, y1), (L - .35, L + .01, y0, y1)): b.quad((a, d, -.255), (e, d, -.255), (e, c, -.255), (a, c, -.255), t.dark, .5)
    for a in (2.0, 5.6):                                                         # hatches on the front
        b.quad((a, y0 + .05, zm + .16), (a + .9, y0 + .05, zm + .16), (a + .9, y0 + .05, zt - .1), (a, y0 + .05, zt - .1), win); [rbox(b, x, x + .07, y0 - .05, y0 + .05, zm + .09, zt - .02, lt, .006, 'b', 'z') for x in (a - .05, a + .415, a + .88)]; [rbox(b, a - .08, a + .98, y0 - .07, y0 + .05, z, z + .07, lt, .006, 'b') for z in (zm + .10, zt - .10)]
    fx = 7.4                                                                     # firewood along the front, cart wheel
    for j in range(6):
        for i in range(13 - j % 2): q = .075 + .02 * r.random(); x = fx + .10 + i * .155 + (j % 2) * .078; x < L - .1 and tubes(b, (x, y0 - .46, zs + .08 + j * .135), (x, y0 - .02, zs + .08 + j * .135), q, q, t.bark, t.end, 6, caps=(True, False))
    cx, cz, cy = 4.6, zs + .55, y0 - .10; b.tube([(cx + .52 * math.cos(a), cy, cz + .52 * math.sin(a)) for a in np.linspace(0, TAU, 21)[:-1]], .035, t.beam, 6, closed=True); [b.tube([(cx + .07 * math.cos(a), cy, cz + .07 * math.sin(a)), (cx + .50 * math.cos(a), cy, cz + .50 * math.sin(a))], .019, t.beam, 5) for a in np.arange(10) * TAU / 10]; b.tube([(cx, cy - .10, cz), (cx, cy + .08, cz)], .075, t.beam, 8, True)
    blades(b, fr, [(0, y0 - .06, zs), (L, y0 - .06, zs)], 60, .3, 9); b.extras = dict(kind='roof', top=[[0., 0.], [L, 0.]], surf='wood', street=round(y0 - .3, 2), half=1.3, body=2.5); return b


def bridge_log():
    """Log bridge, 10 m: deck of split logs at z = 0 (y -1.3 … 1.3), low rails, three trestles down to z = -4.6."""
    b = B('bridge_log', 161); t = T(); L = 10.0; line = [(L * i / 5, 0.) for i in range(6)]

    def fn(q): up = q.NG[:, 2] > .6; return [(tyres(q, -.5, L) * up, '#2b2725', .25)]
    deck = over(P.timber('bridge_w', '#b08a5e', .55, 161, wear=.4), 'bridge_deck', fn); splits(b, line, deck, t.end, 1.36, .20, .07, .012); r = b.r
    for y in (-.95, 0., .95): tubes(b, (-.35, y, -.33), (L + .35, y, -.33), .245, .225, t.bark, t.end, 11, 4, .02)
    for s in (-1, 1):
        y = s * 1.46; xs = np.linspace(.25, L - .25, 6)
        for x in xs: tubes(b, (x, y, -.42), (x, y, .56), .070, .062, t.pole, t.end, 7)
        for i in range(5): tubes(b, (xs[i] - .16, y - s * .02, .50 + .015 * math.sin(i * 2)), (xs[i + 1] + .16, y - s * .02, .50 + .015 * math.sin(i * 2 + 2)), .062, .055, t.pole, t.end, 8, 2, .015)
        for x in xs: b.tube([(x + .085 * math.cos(a), y - s * .02 + .085 * math.sin(a) * .9, .47 + .05 * math.sin(a * 1)) for a in np.linspace(0, TAU, 9)[:-1]], .013, t.rope, 4, closed=True)
        tubes(b, (.02, s * 1.30, .055), (L - .02, s * 1.30, .055), .052, .050, t.pole, t.end, 7, 5, .01)                         # wheel guard
    for x in (.55, L / 2, L - .55):
        tubes(b, (x, -1.62, -.70), (x, 1.62, -.70), .155, .145, t.pole, t.end, 9)
        for s in (-1, 1): tubes(b, (x, s * 1.80, -4.7), (x, s * 1.05, -.80), .14, .12, t.pole, t.end, 8); tubes(b, (x - .02, s * .28, -4.7), (x, s * .24, -.80), .11, .10, t.pole, None, 7)
        beam(b, (x - .14, -1.62, -3.6), (x - .14, 1.10, -1.15), .05, .13, t.dark); beam(b, (x + .14, 1.62, -3.6), (x + .14, -1.10, -1.15), .05, .13, t.dark); tubes(b, (x - .12, -1.75, -3.35), (x - .12, 1.75, -3.35), .08, .075, t.pole, t.end, 7)
    for y in (-1.25, 1.25): tubes(b, (.6, y, -1.0), (2.3, y * .8, -.52), .07, .065, t.pole, None, 7); tubes(b, (L / 2, y, -1.0), (L / 2 - 1.7, y * .8, -.52), .07, .065, t.pole, None, 7); tubes(b, (L / 2, y, -1.0), (L / 2 + 1.7, y * .8, -.52), .07, .065, t.pole, None, 7); tubes(b, (L - .6, y, -1.0), (L - 2.3, y * .8, -.52), .07, .065, t.pole, None, 7)
    for i, (x, y, q) in enumerate(((.2, -1.7, .6), (.1, .3, .7), (.3, 1.6, .55), (-.2, -.7, .6), (L - .2, -1.6, .6), (L + .1, .5, .7))): rockform(b, x, y, -4.0, q, q * .9, q * .8, t.rock, 1610 + i, 1, 9, .12, low=-9)
    b.extras = dict(kind='bridge', top=[[0., 0.], [L, 0.]], surf='wood', half=1.25, body=4.5, wall=10.); return b


# ==================================================================================================== gates (posts at y = -1.9 and 4.8, lettering towards the rider who comes from -x)
def painted(name, im, wood='#a9835a', board=.2, wear=.35, seed=1):
    """Lettering painted on boards: the picture's alpha tells where the paint is."""
    base = S.wood(name + '_w', wood, 'u', board, .35, seed); pic = P.art(im)

    def f(q):
        r = base.f(q); t = S.sample(pic, np.clip(q.uv[:, 0], .001, .999), np.clip(q.uv[:, 1], .001, .999), False, 1.6); n = .6 * q.fbm(16, 5, .65, seed) + .4 * q.fbm(2.5, 4, .6, seed + 1); k = t[:, 3] * (1 - step(n, .80 - .3 * wear, .86 - .3 * wear)); lum = r['c'].mean(1) / max(1e-3, float(np.mean(base.avg))); return dict(r, c=mix(r['c'], sc(t[:, :3], np.clip(.72 + .28 * lum, .6, 1.2)), k * .94), paint=0., rough=.7)
    return Mat(name, f, avg=C(wood) * .8, rough=.75, spec=.2)


def signboard(name, text, w, h, fg=CREAM, bg=None, icon='mountain', sub=None, checker=False, px=380):
    im = canvas(int(w * px), int(h * px), bg); W, H = im.size; d = ImageDraw.Draw(im); m = int(H * .07); d.rectangle([m, m, W - m, H - m], outline=fg, width=max(3, int(H * .028)))
    if checker:
        s = H * .19
        for x0 in (m * 2, W - m * 2 - s * 3):
            for i in range(3):
                for j in range(4): d.rectangle([x0 + i * s, H * .12 + j * s, x0 + (i + 1) * s, H * .12 + (j + 1) * s], fill=CREAM if (i + j) % 2 else INK)
    n = P.width(text, H * .70, 'BarlowCondensed-700i', 6) if hasattr(P, 'width') else W * .5; s = H * .58 if icon else 0; n = min(n, W * (.56 if checker else .42)); x = (W - n - s * 1.2) / 2
    if icon: glyph(im, icon, (int(x), int(H * .20), int(x + s), int(H * .78)), fg)
    write(im, text, (x + s * 1.2 + n / 2, H * (.50 if not sub else .41)), int(H * (.72 if not sub else .56)), fg, 'BarlowCondensed-700i', spacing=6, max_width=n)
    if icon and not checker:
        for q, tx in ((.135, 'DİK İNİŞ'), (.865, 'HAYDİ!')): write(im, tx, (W * q, H * .50), int(H * .40), CREAM, 'BarlowCondensed-600', spacing=6, max_width=W * .20)
    if sub: write(im, sub, (W / 2, H * .82), int(H * .17), CREAM, 'BarlowCondensed-600', spacing=8, max_width=W * .6)
    return im


def shingles(b, x0, x1, z, m, d=.34, rise=.20, t=.028, n=None):
    """Little shingled roof over a sign (ridge along x, both slopes)."""
    r = b.r; n = n or int((x1 - x0) / .17)
    for s in (-1, 1):
        for k in range(2):
            for i in range(n): a = x0 + (x1 - x0) * i / n; e = x0 + (x1 - x0) * (i + 1) / n; f0, f1 = k * .46, k * .46 + .56 + r.uniform(-.03, .03); y0, z0 = s * d * f0, z + rise * (1 - f0) + .012 * (1 - k); y1, z1 = s * d * f1, z + rise * (1 - f1) + .012 * (1 - k) + .012; q = ((a + .006, y1, z1), (e - .006, y1, z1), (e - .006, y0, z0), (a + .006, y0, z0)); rn = float(r.random()); b.face(q, m, ((0, 0), (0, .16), (.2, .16), (.2, 0)), rn, s > 0); b.face(((a + .006, y1, z1 - t), (e - .006, y1, z1 - t), (e - .006, y1, z1), (a + .006, y1, z1)), m, ((0, 0), (.16, 0), (.16, .02), (0, .02)), rn, s > 0)
    b.box(x0 - .02, x1 + .02, -.03, .03, z + rise - .01, z + rise + .045, m)
    for s in (-1, 1): q = [(x0 + .01, s * d * 1.02, z - .026), (x1 - .01, s * d * 1.02, z - .026), (x1 - .01, 0, z + rise - .02), (x0 + .01, 0, z + rise - .02)]; b.face(q[::-1] if s < 0 else q, m, ((0, 0), (0, .3), (.3, .3), (.3, 0)), .3)      # its underside


def shake(name='mt_shake', k=3.2):
    """One split shingle of larch: fibres and drying cracks along it, silver grey where the weather gets at it, dark and damp at its lower end. uv: metres across, metres up from the lower end; rnd: every one has a colour of its own."""
    A, D, G_ = C('#94795a'), C('#523d2b'), C('#a69c8c')

    def f(q):
        u, v, o = q.uv[:, 0], q.uv[:, 1], q.rnd * 71; own = lambda k_: (q.rnd * k_) % 1; L = lambda su, sv, j, oc=4, **kw: fbm(np.column_stack([u * su + o, v * sv + o * .37, o * 1.7]).astype(np.float32), 1, oc, .6, 40 + j, **kw)
        g, fi = L(24, 2.0, 1), L(130, 8, 2, 3); c_ = mix(D, A, step(.55 * g + .45 * fi, .22, .62)); c_ = mix(c_, sc(np.broadcast_to(G_, (q.n, 3)), .62 + .62 * fi), step(own(3.71), .30, .85) * .72 * step(g, .22, .60)); crack = step(L(17, .8, 3, 3, ridged=True), .85, .95); damp = step(v + .02 * g, .060, .012); c_ = sc(c_, (.66 + .56 * own(7.13)) * (1 - .62 * crack) * (1 - .34 * damp) * (.88 + .24 * fi)); ms = step(q.fbm(3.1, 5, .62, 44) + .10 * step(v, .10, .0), .66, .78); c_ = mix(c_, sc(np.broadcast_to(C('#6b6a3c'), (q.n, 3)), .5 + .8 * fi), ms * .55); return dict(c=sc(c_, 1 - .55 * step(q.ao, .1, .85)), h=.0022 * g + .0010 * fi - .004 * crack + .002 * ms, paint=0., rough=.88)
    return dens(Mat(name, f, avg=A * .7, rough=.88, spec=.10), k, .6)


def roofed(b, x0, x1, z, name, seed, d=.36, rise=.20, rows=3, per=24):
    """Roof of split shingles over a gate: three courses on each side, every shingle a wedge with its own width, thickness and length, dark gaps between them, the lower edge uneven. The pattern comes back after `per` shingles; those that come back
    use the picture of the first one (b.twin: {face: (key, number of the face)}, kit_uludag.py), so that the picture has room for sharp wood. After the bake: tools/bake/shingles.py, else the roof is black from afar."""
    w = dens(P.timber('gate_eave', '#6f4f33', .4, 172), .6); m = shake(); dk = P.plain('gate_under', '#2b2018', .95, .1); r = np.random.default_rng(1720); S_ = math.hypot(d, rise); period = (x1 - x0) / 2; b.twin = getattr(b, 'twin', {})
    for s in (-1, 1):
        q = [(x0, s * d, z), (x1, s * d, z), (x1, 0, z + rise), (x0, 0, z + rise)]; b.face(q if s < 0 else q[::-1], dk, None, .5); e = [(x0, s * d, z - .045), (x1, s * d, z - .045), (x1, s * d, z), (x0, s * d, z)]; b.face(e if s < 0 else e[::-1], w, None, .5); u = [(p[0], p[1], p[2] - .045) for p in q]; b.face(u[::-1] if s < 0 else u, w, None, .5); g = [(x0, s * d, z - .045), (x0, s * d, z), (x0, 0, z + rise), (x0, 0, z + rise - .045)]; b.face(g[::-1] if s > 0 else g, w, None, .5); g = [(x1, *p[1:]) for p in g]; b.face(g if s > 0 else g[::-1], w, None, .5)
        n_ = np.array([0, s * rise / S_, d / S_]); at = lambda x, l, h, s=s, n_=n_: np.array([x, s * d * l / S_, z + rise * (1 - l / S_)]) + n_ * h      # l: metres down from the ridge, h: above the slope
        for c in range(rows):                                                      # 0: the uppermost course, it covers the heads of the next one
            wd = r.uniform(.6, 1.45, per); wd *= period / wd.sum(); E = np.concatenate([[0], np.cumsum(wd)]); one = [(r.uniform(-.016, .020), r.normal(0, .005), r.uniform(.020, .031), r.uniform(-.004, .004), float(r.random()), r.uniform(.0025, .0050)) for _ in range(per)]; off = c * .37 * period + (.21 * period if s > 0 else 0); l0, l1 = max(.012, S_ * c / rows - .014), S_ * (c + 1) / rows + (.030 if c == rows - 1 else .012); i = 0
            while True:
                n = i % per; a = x0 - off + (i // per) * period + E[n]; e = a + wd[n]; i += 1
                if e <= x0 + .02: continue
                if a >= x1 - .02: break
                full = a >= x0 and e <= x1; a, e = max(a, x0 - .012), min(e, x1 + .012); dl, sk, th, cup, rn, gp = one[n]; A, B_ = a + gp, e - gp; ll, lr = l1 + dl - sk, l1 + dl + sk; T0, T1 = at(A, l0, .004), at(B_, l0, .004); L0, L1 = at(A, ll, th + cup), at(B_, lr, th - cup); U0, U1 = at(A, ll, .000), at(B_, lr, .000)
                for k, (Q, uv) in enumerate((((L0, L1, T1, T0), ((0, 0), (B_ - A, 0), (B_ - A, lr - l0), (0, ll - l0))), ((U0, U1, L1, L0), ((0, .002), (B_ - A, .002), (B_ - A, .010), (0, .010))))):
                    if k and s > 0 and c < rows - 1: continue                      # (the side that the rider leaves behind)
                    key = (s, c, n, k); t = b.twin; idx = len(b.f); b.face(Q if s < 0 else Q[::-1], m, uv if s < 0 else uv[::-1], rn)
                    if full: t[idx] = key
    tubes(b, (x0 - .03, 0, z + rise + .022), (x1 + .03, 0, z + rise + .022), .045, .045, w, None, 6); [b.face([(x, .045 * math.cos(TAU * i / 12), z + rise + .022 + .045 * math.sin(TAU * i / 12)) for i in range(12)][::sg], w, None, .5) for x, sg in ((x0 - .03, -1), (x1 + .03, 1))]


# ---------------------------------------------------------------------------------------------------- what passes close to the lens: beam, bark, lashings, stones of the gates
def logskin(name='mt_log', girth=.80, seed=0, c='#b98f5c', d='#6f4a2b', k=2.6, age=.45):
    """Peeled log: long fibres that bend around the knots, drying cracks along it, brown strips of bast that the drawknife left, grey where the weather gets at it. uv as tubes() gives it: metres along, 0..1 around (girth: metres around)."""
    A, D = C(c), C(d)

    def f(q):
        u, v, o = q.uv[:, 0], q.uv[:, 1] * girth, q.rnd * 53 + seed; f1, _, kr, _ = cells(np.column_stack([u + o * 3.7, v * 1.5]).astype(np.float32), .62, .9, seed + 5); has = kr > .42; near = step(f1, .17, .0) * has; w = v + .034 * near; L = lambda su, sv, j, oc=4, **kw: fbm(np.column_stack([u * su, w * sv, o]).astype(np.float32), 1, oc, .6, seed + j, **kw)
        g = L(.8, 38, 1); fi = L(3.0, 170, 2, 3); big = q.fbm(1.7, 4, .6, 7); c_ = mix(D, A, step(.62 * g + .38 * fi, .26, .66)); c_ = sc(c_, (.82 + .36 * fi) * (.90 + .20 * big)); bast = step(L(.55, 9, 6), .60, .66) * step(fi, .30, .55); c_ = mix(c_, sc(np.broadcast_to(C('#7a4526'), (q.n, 3)), .7 + .5 * g), bast * .72); c_ = mix(c_, sc(np.broadcast_to(C('#a59c8e'), (q.n, 3)), .62 + .55 * fi), step(big, .44, .74) * age * (1 - .6 * bast))
        crack = step(L(.42, 14, 3, 3, ridged=True), .82, .93); fine = step(L(1.5, 52, 4, 3, ridged=True), .84, .95) * .55; cr = np.maximum(crack, fine) * (1 - .8 * near); rim = step(np.abs(f1 - .030), .010, .003) * has; core = step(f1, .031, .024) * has; c_ = mix(c_, C('#4a2c17'), core * (.62 + .3 * np.sin(f1 * 900))); c_ = mix(c_, C('#2a190e'), np.maximum(cr * .85, rim * .7)); foot = step(q.z, .30, 0.) * step(g, .35, .7) * (q.z > -.4); c_ = mix(c_, c_ * C('#8d9a5a') * 1.3, foot * .5)
        return dict(c=sc(c_, 1 - .5 * step(q.ao, .1, .9)), h=.0030 * g + .0012 * fi - .0075 * crack - .0025 * fine + .004 * core - .003 * rim, paint=0., rough=.8)
    return dens(Mat(name, f, avg=A * .75, rough=.8, spec=.14), k, .5)


def barkskin(name='gate_bark', k=1.75):
    """Bark of a gate post: plates with deep dark cracks, their edges flake off, lichen, moss only low down."""
    from kit_uludag_green import bark_fir
    m = bark_fir(name, '#8d7c67', '#4d3f33', .55, .66); base = m.f

    def f(q):
        r = base(q); X = np.column_stack([q.P[:, 0], q.P[:, 1], q.P[:, 2] * .30]).astype(np.float32); s = fbm(X, 34, 3, .6, 31, ridged=True); n = q.fbm(75, 2, .5, 32); k_ = step(s, .74, .92); r['c'] = sc(r['c'], (1 - .55 * k_) * (.84 + .32 * n)); r['c'] = mix(r['c'], C('#9a6a48'), step(q.fbm(12, 4, .6, 33), .60, .70) * .35 * (1 - k_)); r['h'] = r['h'] - .005 * k_ + .001 * n; return r
    m.f = f; return dens(m, k, .7)


def lashing(name='mt_lashing', turns=3, pitch=.052, c='#cbb685', k=3.):
    """Hemp rope wound around a post, turn beside turn: every rope is twisted of three strands, dark gaps between them, fluff. uv: metres around, 0..1 across all turns."""
    A = C(c)

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1] * turns; j = np.clip(np.floor(v), 0, turns - 1); x = (v - j - .5) * 2; body = np.sqrt(np.clip(1 - x * x, 0, 1)); s = np.abs(np.sin(math.pi * (u / pitch + .42 * x + j * .37))) ** .6; fi = q.fbm(120, 2, .5, 3); n = q.fbm(7, 3, .6, 4); c_ = sc(np.broadcast_to(A, (q.n, 3)), (.34 + .66 * step(body, .12, .75)) * (.52 + .48 * s) * (.80 + .40 * fi) * (.84 + .30 * n)); c_ = mix(c_, c_ * C('#8a7352') * 1.1, step(n, .5, .75) * .5); return dict(c=sc(c_, 1 - .5 * step(q.ao, .2, .95)), h=.014 * body + .006 * s * body, paint=0., rough=.95)
    return dens(Mat(name, f, avg=A * .7, rough=.95, spec=.05), k)


def lash(b, rows, z, m, h=.135, out=.030, tail=None):
    """Lashing around a post at the height z. rows: the rings of the post that tubes() gave back; tail: material of the loose end."""
    i = max(k for k in range(len(rows) - 1) if rows[k][0][2] <= z); t = (z - rows[i][0][2]) / (rows[i + 1][0][2] - rows[i][0][2]); Q = [np.asarray(p) * (1 - t) + np.asarray(q) * t for p, q in zip(rows[i], rows[i + 1])]; c = np.mean(Q, 0); n = len(Q); D = [(p - c) / np.linalg.norm(p - c) for p in Q]; sid = b._sid(); per = np.concatenate([[0], np.cumsum([np.linalg.norm(Q[(j + 1) % n] - Q[j]) for j in range(n)])]); prof = ((-.006, -.5, .0), (out, -.36, .10), (out, .36, .90), (-.006, .5, 1.))
    for (o0, z0, v0), (o1, z1, v1) in zip(prof[:-1], prof[1:]):
        for j in range(n): k = (j + 1) % n; b.face((Q[j] + D[j] * o0 + (0, 0, z0 * h), Q[k] + D[k] * o0 + (0, 0, z0 * h), Q[k] + D[k] * o1 + (0, 0, z1 * h), Q[j] + D[j] * o1 + (0, 0, z1 * h)), m, ((per[j], v0), (per[j + 1], v0), (per[j + 1], v1), (per[j], v1)), .5, True, sid)
    if tail: j = int(np.argmin([d[1] for d in D])); p = Q[j] + D[j] * (out + .008); b.tube([p, p + (.030, -.012, -.10), p + (.022, -.004, -.25)], [.015, .013, .011], tail, 4, caps=False)


def belt(b, c, r, w, m, n=10, out=.022):
    """Hemp rope wound around a lying log (along x) at c."""
    c = np.asarray(c, float); sid = b._sid(); D = [np.array([0, math.cos(a), math.sin(a)]) for a in np.arange(n) * TAU / n]; per = TAU * r / n; prof = ((-.5, -.004, 0.), (-.36, out, .12), (.36, out, .88), (.5, -.004, 1.))
    for (a0, o0, v0), (a1, o1, v1) in zip(prof[:-1], prof[1:]):
        for j in range(n): k = (j + 1) % n; b.face((c + D[j] * (r + o0) + (a0 * w, 0, 0), c + D[j] * (r + o1) + (a1 * w, 0, 0), c + D[k] * (r + o1) + (a1 * w, 0, 0), c + D[k] * (r + o0) + (a0 * w, 0, 0)), m, ((per * j, v0), (per * j, v1), (per * (j + 1), v1), (per * (j + 1), v0)), .5, True, sid)


def fieldstone(b, x, y, rx, ry, h, m, seed, n=7):
    """Stone from the field, worn round, half sunk into the ground."""
    r = np.random.default_rng(seed); ph = r.uniform(0, TAU, 3); rot = r.uniform(0, TAU); tilt = r.uniform(-.22, .22, 2); sid = b._sid(); rn = float(r.random()); R = lambda a, k: 1 + .13 * math.sin(2 * a + ph[0]) + .08 * math.sin(3 * a + ph[1] + k) + .05 * math.sin(5 * a + ph[2] + 2 * k)
    def ring(s, z, k): return [np.array((x + (rx * s * R(a, k) * math.cos(a)) * math.cos(rot) - (ry * s * R(a, k) * math.sin(a)) * math.sin(rot), y + (rx * s * R(a, k) * math.cos(a)) * math.sin(rot) + (ry * s * R(a, k) * math.sin(a)) * math.cos(rot), z * h * (1 + tilt[0] * math.cos(a) + tilt[1] * math.sin(a)))) for a in np.arange(n) * TAU / n + k * .22]
    G = [ring(.96, -.45, 0), ring(1.05, .22, .5), ring(.78, .78, 1)]; top_ = np.mean(G[2], 0) + (0, 0, .24 * h)
    for a, c in zip(G[:-1], G[1:]): [b.face((a[i], a[(i + 1) % n], c[(i + 1) % n], c[i]), m, None, rn, False, sid) for i in range(n)]
    [b.face((G[2][i], G[2][(i + 1) % n], top_), m, None, rn, False, sid) for i in range(n)]


def rag(name, col, k=2.):
    """Small three-cornered flag on a rope (uv: 0..1 along its upper edge, v = 0 at the tip): hem with a stitch, creases, bleached."""
    A = C(col); sd = sum(map(ord, name)) % 61

    def f(q): u, v = q.uv[:, 0], q.uv[:, 1]; e = np.minimum((v * .5 - np.abs(u - .5)) * .25, (1 - v) * .30); n = q.fbm(8, 4, .6, sd); hem = step(e, .017, .014); st = step(np.abs(e - .0125), .0024, .001); c = sc(np.broadcast_to(A, (q.n, 3)), (.84 + .30 * n) * (1 - .12 * hem) * (1 - .34 * st)); return dict(c=mix(c, c * .8 + .12, step(v, .35, 0.) * .35), h=.004 * n + .001 * hem, paint=0., rough=.92)
    return dens(Mat(name, f, avg=A * .8, rough=.92, spec=.08, soft=.34), k)


def loggate(name, seed, im_text, col, H=3.75, band=.78, icon='mountain', checker=False, twin=False, bg=None, sub=None):
    """Gate of whole trunks: posts with their bark, lashed with hemp rope, field stones around their feet, a peeled log as beam, painted board, shingle roof, flags."""
    b = B(name, seed); t = T(); posts = {}; c = (NEAR + FAR) / 2; half = (FAR - NEAR) / 2; near = logskin(seed=seed % 7, k=3.2); post = barkskin(k=2.1) if not twin else logskin('mt_logpost', .94, 3, k=1.5); band_ = lashing(k=1.9); stone = dens(granite('gate_stone', moss=.40, seed=12, soil=.35, detail=.75, soft=.025, crack=.5), 1.75); t.beam = dens(P.timber('mt_brace', '#9a744c', .35, 21), 1.7); dens(t.pole, .8); end = P.plain('mt_ropeend', '#a58c5a', .9, .1, grain=.6)
    with across(b, 0, c):
        for s in (-1, 1):
            x = s * half
            for y in ((-.0,) if not twin else (-.42, .42)):
                rows = tubes(b, (x, y, -1.2), (x, y * .8, H + band + .10), .165, .135, post, t.end, 11, 3, .02)
                if y <= 0: posts[s] = rows; [lash(b, rows, z, band_, tail=end if z < 1.5 else None) for z in (.97, 2.22)]
            if twin:
                for z0, z1 in ((.5, 1.6), (1.6, 2.7), (2.7, 3.7)): beam(b, (x, -.40, z0), (x, .40, z1), .06, .09, t.dark, up=(1, 0, 0)); beam(b, (x, .40, z0), (x, -.40, z1), .06, .09, t.dark, up=(1, 0, 0))
                [tubes(b, (x, -.62, z), (x, .62, z), .07, .065, t.pole, t.end, 7) for z in (.45, H - .15)]
            beam(b, (x - s * .08, 0., H - .78), (x - s * .95, 0., H + .02), .10, .12, t.beam); r = np.random.default_rng(seed * 3 + s)
            for i in range(6): a = -math.pi / 2 + (i - 2.5) * TAU / 6 + r.uniform(-.16, .16); q = (.235, .15, .20, .17, .225, .14)[(i + (s > 0)) % 6] * r.uniform(.92, 1.08); d = .10 + q * .80; fieldstone(b, x + (.10 + d) * math.cos(a), (.10 + d) * math.sin(a) * (1 if not twin else 1) + (0 if not twin else math.copysign(.40, math.sin(a))), q, q * r.uniform(.68, .86), q * r.uniform(.74, .98), stone, seed * 10 + i + 20 * (s > 0))
            F_ = Flutter(.62, .36, seed + 5 * s + 9); m = pennon(f'{name}_p{s}', .62, .36, RED if s < 0 else CREAM, 'mountain' if s < 0 else 'bike', CREAM if s < 0 else INK, None if s < 0 else RED, 2.3); z = H + band + .05; b.tube([(x, 0, z), (x, 0, z + .95)], [.015, .011], t.pole, 4)
            with b.moving(wind=lambda p, x=x: min(1., .7 * math.hypot(p[0] - x, p[1]) / .62 + .02)): P.cloth2(b, lambda u, v, x=x: F_.at(u, v) + (x + .004, 0, z + .93 - .18), 9, 1, m, None, .005)
        tubes(b, (-half - .42, -.02, H - .02), (half + .42, -.02, H - .02), .13, .12, near, t.end, 10, 4, .02, cut=2); belt(b, (0, -.02 + .3 * .02 * 0, H - .02), .128, .150, band_, 10); tubes(b, (-half - .30, 0, H + band + .04), (half + .30, 0, H + band + .04), .11, .10, t.pole, t.end, 9, 3, .015)
        w = 2 * half - .62; im = signboard(name, im_text, w, band - .20, CREAM, bg, icon, sub, checker); m = dens(painted(name + '_sign', im, '#8a6240' if bg is None else '#9a7450', .19, .28, seed), 4.7); x0, x1, z0, z1 = -w / 2, w / 2, H + .13, H + band - .07; y = -.19; b.face(((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)), m, ((0, 0), (1, 0), (1, 1), (0, 1)), .5)      # (in one piece: in two halves the picture of a red flag showed as a line between them)
        b.box(x0, x1, y + 1e-3, y + .05, z0, z1, t.dark, 'f')
        for i in range(5): x = x0 + .12 + (w - .24) * i / 4; b.box(x - .016, x + .016, y - .010, y, z1 - .07, z1 - .04, t.iron, 'b')
        roofed(b, -half - .34, half + .34, H + band + .13, name, seed); r = np.random.default_rng(seed + 77); sag = lambda x: H - .20 - .20 * math.sin(math.pi * (x + half - .3) / (2 * half - .6))
        for i in range(8):                                                       # little flags on a rope under the beam, each folded and blown its own way
            x = -half + .9 + i * (2 * half - 1.8) / 7; z = sag(x); ma = rag(f'{name}_b{i % 3}', (RED, CREAM, INK)[i % 3]); fo = r.choice((-1, 1)) * r.uniform(.020, .042); tx, ty = r.uniform(-.055, .055), r.uniform(-.05, .05); P4 = [np.array(p) for p in ((x - .125, -.022, sag(x - .125)), (x + tx * .2, -.022 + fo * .3, z), (x + .125, -.022, sag(x + .125)), (x + tx, -.022 + fo + ty, z - .30))]; uv = ((0, 1), (.5, 1), (1, 1), (.5, 0))
            with b.moving(wind=lambda p, z=z: max(0., (z - p[2]) * 1.4)):
                for tri in ((0, 3, 1), (1, 3, 2)): b.face([P4[k] + (0, -.002, 0) for k in tri], ma, [uv[k] for k in tri], .5); b.face([P4[k] + (0, .002, 0) for k in tri[::-1]], ma, [uv[k] for k in tri[::-1]], .5)
        tie = half - .13; b.tube([(x, -.022 - .115 * step(np.array(abs(x)), half - 1.15, half - .75), sag(max(-half + .3, min(half - .3, x))) + .10 * max(0., abs(x) - half + .3)) for x in np.concatenate([[-tie, -half + .3], np.linspace(-half + .75, half - .75, 9), [half - .3, tie]])], .008, t.rope, 3); [lash(b, posts[s], sag(s * (half - .3)) + .017, band_, h=.050, out=.014) for s in (-1, 1)]      # tied to the posts, in front of the braces
        for s in (-1, 1): blades(b, t.grass, [(s * half - .46, -.42, 0), (s * half - .15, -.52, 0), (s * half + .15, -.52, 0), (s * half + .46, -.42, 0)], 17, .24, seed + s); blades(b, t.grass, [(s * half - .45, .35, 0), (s * half + .45, .35, 0)], 11, .26, seed + s + 3)
    b.extras = dict(kind='gate', posts=[NEAR, FAR], clear=round(H - .2, 2)); return b


def start_gate(): return loggate('start_gate', 171, 'BAŞLA', RED)
def checkpoint_gate(): return loggate('checkpoint_gate', 172, 'ARA NOKTA', INK, 3.55, .72, 'bike', bg='#262d31')
def finish_arch(): return loggate('finish_arch', 173, 'BİTİŞ', RED, 3.95, .98, None, True, True, bg='#c93510', sub='DİK İNİŞ')


def tape_post():
    """Course tape between two posts, 2.6 m (put them end to end)."""
    b = B('tape_post', 181); t = T(); tp = S.cloth('tape', RED, CREAM, 'stripe', 9, soft=.5); x = -1.3; red = P.timber('tape_top', '#b08a5c', .3, 7, paint=RED, wear=.35); clamp = P.plain('tape_clamp', '#2f3134', .6, .3)      # (a rubber strap over the ends of both tapes)
    tubes(b, (x, 0, -.35), (x, 0, .84), .047, .042, t.pole, None, 7); tubes(b, (x, 0, .84), (x, 0, .99), .042, .041, red, None, 7); tubes(b, (x, 0, .99), (x, 0, 1.03), .041, .034, t.pole, t.end, 7, caps=(False, True))
    for z, sg in ((.90, .13), (.52, .09)):
        f = lambda u, v, z=z, sg=sg: (x - .025 + 2.65 * u, -.053 - .003 * u + .035 * math.sin(u * 9 + z * 5) * math.sin(math.pi * u), z - sg * 4 * u * (1 - u) + (v - .5) * .085 * (1 - .25 * abs(2 * u - 1) ** 6) + .013 * math.sin(u * 4 * math.pi))
        with b.moving(wind=lambda p: .35 * max(0., 1 - abs(p[0] / 1.3))): P.cloth2(b, f, 8, 1, tp, None, .004)
        tubes(b, (x, 0, z - .040), (x, 0, z + .040), .066, .064, clamp, None, 7); b.face([(x + .064 * math.cos(TAU * j / 7), .064 * math.sin(TAU * j / 7), z + .040) for j in range(7)], clamp, None, .5); b.face([(x + .066 * math.cos(TAU * j / 7), .066 * math.sin(TAU * j / 7), z - .040) for j in range(7)][::-1], clamp, None, .5)
    blades(b, t.grass, [(x - .15, 0, 0), (x + .15, 0, 0)], 10, .24, 3); blades(b, t.grass, [(x - .15, 0, 0), (x + .15, 0, 0)], 8, .22, 4, (0, .5, 0)); b.extras = dict(kind='fence', span=2.6); return b


def hay_bale(): b = B('hay_bale', 182); wd = _wd(); bale(b, 0, 0, 0, 0, wd, 1.05, .5, .42, 5, 70); b.quad((-.51, .22, .004), (.51, .22, .004), (.51, -.22, .004), (-.51, -.22, .004), wd.straw); b.extras = dict(kind='prop'); return b


PROPS = dict(kicker_log_s=kicker_log_s, kicker_log_m=kicker_log_m, kicker_log_l=kicker_log_l, landing_log=landing_log, log_ride=log_ride, barn_roof=barn_roof, bridge_log=bridge_log, start_gate=start_gate, checkpoint_gate=checkpoint_gate, finish_arch=finish_arch, tape_post=tape_post, hay_bale=hay_bale)
