"""Rider generator A, part 18: the clothes of Defne, Baran and Deniz: prints and sewing (same interface as rider_a_kit)."""
import math
import numpy as np
from rider_a_kit import *


def frame(c):
    """Everyday garment coordinates of a top: metres, masks, arc length along the arm."""
    b, s = c.b, c.s; x, y, z = c.x * s, c.y * s, c.z * s; J = b.J; L1 = np.linalg.norm(J['foreArmL'] - J['upperArmL']); sa, an, ra = limb(b.arm, c.P, (0, 0, 1), .10 * L1); return s, x, y, z, c.is_('front', 'back'), c.is_('front'), c.is_('back'), c.is_('collar'), c.is_('sleeve'), sa, an, ra, an * np.clip(ra, .02, .08), L1


def sew_top(c, h, hem=.019, sleeve_end=True, side=True):
    """Side seams, double-stitched hems, armhole, sleeve seam and collar rib that every top has."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); dj = np.abs(c.j - 15); k = c.i; kmax = c.i[slv].max(); e = (kmax - k) * (sa[slv].max() - sa[slv].min()) / max(kmax, 1)
    if side: h = h + body * seam(dj * .0155 * s, z + x, row=1) * (dj < 2)
    h = h + body * seam(c.i * .0175 * s - hem, x + y, w=.0009, depth=.0004, row=2, both=False) * (c.i < 4) + slv * seam(k * .0135 * s, c.j * .012, row=2) * (k < 3) + slv * seam(np.abs(((c.j - c.jseam + 13) % 26) - 13) * .010, sa, row=0)
    if sleeve_end: h = h + slv * seam(e - .020, c.j * .010, w=.0009, depth=.0004, row=2, both=False) * (e < .05)
    return h + col * ribs(c.j, 30 / 78, .0005) * step(.02, .3, c.i - c.itop) + (col | body) * seam((c.i - c.itop) * .0075 * s, c.j * .008, row=1, both=False) * (np.abs(c.i - c.itop) < 1.5), e


def folds_top(c, h, amp=1.0, seed=0):
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); ay = np.abs(y) / s; lo = step(.22, .10, z / s) * step(-.10, .02, z / s)
    h = h + body * amp * (.0022 * lo * wrinkle(z + .3 * np.abs(y), y, .032 * s, seed + 1) + .0017 * step(.05, .13, ay) * step(.45, .36, z / s) * step(.14, .24, z / s) * wrinkle(z * .8 + np.abs(y) * .9, y, .028 * s, seed + 2)); return h + slv * amp * .0018 * wrinkle(sa + .6 * av, av, .027 * s, seed + 3)


def ridge(u, seed, n=(3, 7, 17), a=(1, .45, .18)):
    """Jagged mountain line -1..1, periodic in u (radians)."""
    g = np.random.default_rng(seed); o = 0
    for k, w in zip(n, a): p = u * k / TAU + g.random(); q = np.abs((p % 1) * 2 - 1); o = o + w * (q * 2 - 1)
    return o / sum(a)


def mountain_jersey(c):
    """Defne: ridges in the lower half all the way round, a sun with the number between the shoulder blades."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); L = Layers(c.n); aa = c.px * 2; h = np.zeros(c.n); u = np.arctan2(y, -x + .01 * s)
    sun = np.hypot(y, z - .268 * s) - .098 * s; L.put(3, back * cov(sun, aa)); L.put(2, back * band(sun, .006, .0085, aa))
    for k, (c_, z0, am, sd) in enumerate(((2, .222, .055, 11), (0, .205, .055, 11), (1, .150, .050, 23))):
        r = z / s - (z0 + am * ridge(u, sd)); L.put(c_, body * cov(r * s, aa))
        if k == 2: L.put(2, body * band(r, -.0125, -.0100, aa / s)); L.put(3, body * band(r, -.040, -.0375, aa / s) * .0)
    r3 = z / s - (.070 + .040 * ridge(u, 37)); L.put(0, body * cov(r3 * s, aa) * .55)
    w = text(c.number, slant=.12); H = .098 * s; d = w.sdf(-y / H + w.width / 2, (z - .222 * s) / H) * H; L.put(1, back * cov(d - .0065, aa)); L.put(2, back * cov(d, aa))
    w = text('DEFNE'); H = .026 * s; L.put(1, back * cov(w.sdf(-y / H + w.width / 2, (z - .408 * s) / H) * H, aa)); w = text('DİK İNİŞ'); H = .036 * s; L.put(1, front * cov(w.sdf(y / H + w.width / 2, (z - .330 * s) / H) * H, aa))
    h, e = sew_top(c, h); L.put(1, slv * cov(e - .034, aa)); L.put(3, slv * band(e, .039, .047, aa)); L.put(1, col * 1.0); L.put(2, slv * band(e, .051, .0535, aa)); ink = np.clip(L.w[:, 2] + L.w[:, 3], 0, 1)
    h = folds_top(c, h, .9, 40); dm, _ = dimples(c.u, c.v, .0056, .0012, .0004); h += dm * (body | slv) * L.w[:, 0] * .9 + .00005 * np.sin(TAU * (c.u + c.v) / .0027) * np.sin(TAU * (c.u - c.v) / .0027); return L, h, .84 - .24 * ink


def tartan(L, m, u, v, aa, P=.074):
    """Woven check: each colour has a warp and a weft share, so crossings are full and single bands are half as deep."""
    U, W = u / P % 1, v / P % 1; bn = lambda q: band(q, .06, .46, aa / P); fine = lambda q: band(q, .235, .285, aa / P); L.put(1, m * np.clip(.50 * bn(U) + .50 * bn(W) - .04 * bn(U) * bn(W), 0, 1)); L.put(0, m * .55 * np.maximum(fine(U), fine(W))); hl = lambda q: band(q, .705, .745, aa / P); L.put(3, m * .62 * np.maximum(hl(U), hl(W))); hw = lambda q: band(q, .80, .815, aa / P) + band(q, .635, .650, aa / P); L.put(2, m * .30 * np.clip(hw(U) + hw(W), 0, 1)); L.put(1, m * band(U, 0, 1.01, .01) * .07 * (np.floor((u + v) / .0021) % 2))


def flannel(c):
    """Baran: brushed tartan shirt with a yoke, box pleat, button placket and chest pockets."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); L = Layers(c.n); aa = c.px * 2; h = np.zeros(c.n); w_ = (c.j - 15) * .0158 * s * np.where(c.P[:, 1] >= 0, 1, -1); lat = np.where(np.abs(c.j - 15) > 6, y + np.sign(y) * .004, w_ + np.sign(y) * .15 * s); zz = z + .012 * s * (np.abs(y) / s / .15) ** 2
    yk = z / s - (.392 - .10 * np.abs(y) / s); yoke = back & (yk > 0); tartan(L, body & ~yoke, lat + .018, zz + .008, aa); tartan(L, yoke, (lat + zz) * .7071, (lat - zz) * .7071, aa); tartan(L, slv, av + .02, sa, aa); tartan(L, col, c.j * .0085 * s, c.i * .0075 * s, aa)
    h, e = sew_top(c, h, hem=.012, sleeve_end=False); h = folds_top(c, h, 1.15, 60); h += back * seam(yk * s, y, row=2) * (np.abs(yk) < .02) + .0009 * yoke; pl = np.abs(y) - .016 * s; h += back * ~yoke * .0011 * step(.0010, -.0010, pl) * step(-.02, .02, z / s) - back * ~yoke * .0010 * np.exp(-(pl / .0014) ** 2)
    pk = np.abs(y) - .0145; h += front * (.0010 * step(.0008, -.0008, pk) + seam(pk + .0035, z, row=1, both=False) * (np.abs(pk) < .008)); bz = (z / .082) % 1 - .5; bt = np.hypot(y, bz * .082) - .0052; L.put(2, front * cov(bt, aa)); h += front * .0013 * step(.0006, -.0006, bt)
    px_, pz = np.abs(y) - .078 * s, z - .335 * s; pc = np.maximum(np.abs(px_) - .042 * s, np.maximum(pz - .040 * s, -pz - .046 * s + .30 * np.maximum(.020 * s - np.abs(px_ - 0), 0) * 0)); fl = np.maximum(np.maximum(np.abs(px_) - .043 * s, pz - .042 * s), .016 * s - pz - .012 * s * (1 - np.abs(px_) / (.043 * s))); h += front * (.0009 * step(.0006, -.0006, pc) + seam(pc + .0022, z + y, row=1, both=False) * (np.abs(pc) < .008) + .0011 * step(.0006, -.0006, fl)); b2 = np.hypot(px_, pz - .012 * s) - .0045; L.put(2, front * cov(b2, aa))
    h += .00006 * noise2(c.u, c.v, .0017) + .00007 * np.sin(TAU * (c.u + c.v) / .0024); return L, h, np.full(c.n, .93)


def noise2(u, v, p): return np.sin(TAU * u / p + 2.1 * np.sin(TAU * v / p * .37)) * np.sin(TAU * v / p * 1.13 + 1.7 * np.sin(TAU * u / p * .41))


def tee(c):
    """Deniz: oversized T-shirt, big goat print and the words round it on the back, small mark on the chest."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); L = Layers(c.n); aa = c.px * 2; h = np.zeros(c.n)
    zc = .305 * s; r = np.hypot(y, z - zc); L.put(2, back * cov(r - .100 * s, aa)); L.put(1, back * band(r / s, .088, .0915, aa / s)); g = goat(); H = .118 * s; L.put(1, back * cov(g.sdf(-y / H, (z - zc + .040 * s) / H) * H, aa)); w = text('KEÇİ'); H = .056 * s; d = w.sdf(-y / H + w.width / 2, (z - .130 * s) / H) * H; L.put(3, back * cov(d, aa)); L.put(2, back * band(z / s, .108, .115, aa / s) * (np.abs(y) < .085 * s))
    g = goat(); H = .036 * s; L.put(3, front * cov(g.sdf((y - .075 * s) / H, (z - .375 * s) / H) * H, aa)); w = text('16'); H = .080 * s; L.put(2, front * cov(np.abs(w.sdf(y / H + w.width / 2, (z - .215 * s) / H) * H + .004) - .0022, aa))
    h, e = sew_top(c, h); L.put(1, col * 1.0); L.put(3, slv * band(e, .034, .040, aa)); L.put(2, slv * band(e, .044, .056, aa)); h = folds_top(c, h, 1.35, 80); h += body * .0016 * step(.02, -.08, z / s) * wrinkle(y + x + .4 * z, z, .050 * s, 91); ink = np.clip(L.w[:, 1:].sum(1), 0, 1); h += .00006 * np.sin(TAU * c.u / .0016) * (1 - ink); return L, h, .92 - .22 * ink * (back | front)


# ---- trousers -----------------------------------------------------------------------------------------------------------------------
def frame_p(c):
    b, s = c.b, c.s; J = b.J; L1 = np.linalg.norm(J['shinL'] - J['thighL']); L2 = np.linalg.norm(J['footL'] - J['shinL']); sl, an, ra = limb(b.leg, c.P, (1, 0, 0), .02 * L1); leg = c.is_('leg'); av = an * np.clip(ra, .035, .11); bk = c.is_('back'); fr = np.cos(an - math.pi / 2); k = c.i; kmax = k[leg].max(); e = (kmax - k) * (sl[leg].max() - sl[leg].min()) / kmax; iv = ((an + 1.5 * math.pi) % TAU - math.pi) * np.clip(ra, .03, .11); return s, leg, bk, sl, an, ra, av, fr, iv, L1, L2, c.y * s, c.z * s, e


def seams_p(c, h, rows=1, hem=.016):
    s, leg, bk, sl, an, ra, av, fr, iv, L1, L2, y, z, e = frame_p(c); q = np.clip(ra, .03, .1); return h + leg * (seam(np.abs(an) * q, sl, row=rows) * (np.abs(an) < 1.2) + seam(np.abs(np.abs(an) - math.pi) * q, sl, row=rows) * (np.abs(an) > 1.9)) + leg * seam(e - hem, c.j * .009, w=.0009, depth=.0004, row=2, both=False) * (e < .05) + ~leg * seam(np.abs(y), z, row=rows) * (np.abs(y) < .01)


def pocket_back(c, w=.052, top=-.030, deep=.105):
    """Signed distance (m) to a five-sided back pocket on the seat of each side."""
    s, leg, bk, sl, an, ra, av, fr, iv, L1, L2, y, z, e = frame_p(c); P = c.P; u = np.abs(P[:, 1]) - .083 * s; v = P[:, 2] - c.b.h[2] - top * s; rear = P[:, 0] < -.02 * s; return np.where(rear, np.maximum(np.maximum(np.abs(u) - w * s * (1 + .10 * v / (deep * s)), v), -v - deep * s + .30 * np.maximum(.0, w * s - np.abs(u)) * -1 + .30 * w * s * 0 + np.abs(u) * .28), 1.0)


def shorts(c):
    """Defne: baggy ride shorts with a stretch yoke, zip pocket and a coloured flash at the hem."""
    s, leg, bk, sl, an, ra, av, fr, iv, L1, L2, y, z, e = frame_p(c); L = Layers(c.n); aa = c.px * 2; h = np.zeros(c.n); out = np.abs(an) < 1.75
    yk = z / s - (-.010 - .22 * np.abs(c.y)); L.put(1, bk * cov(-yk * s, aa)); L.put(2, bk * band(yk, -.006, -.002, aa / s)); from rider_a_native import poly
    A = poly(e / s, av / s, chaikin2(np.array([(-.02, -.110), (.050, -.100), (.135, .000), (.155, .050), (.100, .055), (.030, -.010), (-.02, -.030)]))) * s; L.put(1, leg * out * cov(A, aa)); L.put(2, leg * out * band(A, .003, .008, aa)); L.put(3, leg * out * band(A, .012, .0142, aa)); L.put(3, leg * band(e, .0, .012, aa)); w = text('KEÇİ'); H = .034 * s; L.put(2, bk * cov(w.sdf(-y / H + w.width / 2, (z - .012 * s) / H) * H, aa))
    h = seams_p(c, h, 1, .014); h += bk * seam(yk * s, y, row=2) * (np.abs(yk) < .02) + leg * out * seam(A, sl, w=.0008, depth=.00025, row=0); zp = np.maximum(np.abs(av - .030 * s) - .0035, np.abs(sl - .150 * s) - .055 * s); h += leg * out * (-.0009 * step(.0006, -.0006, zp) + .0006 * step(.0006, -.0006, zp + .0022) * np.sign(np.sin(sl * 6283 / 3))); L.put(1, leg * out * cov(zp, aa))
    h += leg * (.0024 * wrinkle(sl + .45 * av, av, .034 * s, 21) * step(.02, .10, sl / s) + .0012 * wrinkle(av + .3 * sl, sl, .040 * s, 22)); u, v = c.u, c.v; h += .00011 * (np.abs(np.sin(TAU * u / .0052)) ** 12 + np.abs(np.sin(TAU * v / .0052)) ** 12) + .00004 * np.sin(TAU * (u + v) / .0024); return L, h, .80 - .15 * np.clip(L.w[:, 2] + L.w[:, 3], 0, 1)


def canvas(c):
    """Baran: heavy work trousers: double front, back pockets, triple stitching, worn edges."""
    s, leg, bk, sl, an, ra, av, fr, iv, L1, L2, y, z, e = frame_p(c); L = Layers(c.n); aa = c.px * 2; h = np.zeros(c.n); te = sl - L1; pk = pocket_back(c, .056); front = leg & (fr > .05); dbl = np.maximum(np.maximum(-.235 * s - te, te - .165 * s), (.18 - fr) * .06)
    wear = .5 + .5 * noise2(c.u, c.v, .071); L.put(2, .20 * wear * step(.5, .95, fr) * leg * np.exp(-(te / (.10 * s)) ** 2)); L.put(1, .16 * (1 - wear) * step(.12, .02, e)); yk = z / s - (.002 - .16 * np.abs(c.y)); L.put(1, .10 * (pk < 0)); st = lambda d: band(np.abs(d), .0, .0009, .0006)
    for d in (pk + .0028, pk + .0062): L.put(2, .55 * st(d) * (np.abs(((c.u + c.v) / .0038) % 1 - .5) < .33))
    for d in (dbl + .003, dbl + .0065): L.put(2, .50 * leg * st(d) * (np.abs(((c.u + c.v) / .0038) % 1 - .5) < .33))
    q = np.clip(ra, .03, .1); 
    for o in (.004, .008): L.put(2, .45 * leg * st(np.abs(an) * q - o) * (np.abs((sl / .0038) % 1 - .5) < .33) * (np.abs(an) < 1.2))
    h = seams_p(c, h, 2, .014); h += .0011 * step(.0006, -.0006, pk) + seam(pk + .0028, c.u + c.v, row=2, both=False) * (np.abs(pk) < .01) + leg * (.0010 * step(.0006, -.0006, dbl) + seam(dbl + .003, sl + av, row=2, both=False) * (np.abs(dbl) < .012)) + bk * seam(yk * s, y, row=2) * (np.abs(yk) < .02)
    h += leg * (.0026 * np.exp(-((te + .004 * s) / (.065 * s)) ** 2) * step(.3, -.4, fr) * wrinkle(sl, av, .026 * s, 31) + .0028 * step(.17 * s, .30 * s, te) * wrinkle(sl + .4 * av, av, .032 * s, 32) + .0014 * wrinkle(sl * .7 + av * .7, av, .046 * s, 33)); tw = np.sin(TAU * (c.u + c.v) / .0026); h += .00008 * tw; return L, h, np.full(c.n, .90)


def jeans(c):
    """Deniz: slim washed jeans: whiskers, faded thighs, seat and knees, orange top-stitching, one ripped knee."""
    s, leg, bk, sl, an, ra, av, fr, iv, L1, L2, y, z, e = frame_p(c); L = Layers(c.n); aa = c.px * 2; h = np.zeros(c.n); te = sl - L1; n1 = .5 + .5 * noise2(c.u, c.v, .083); n2 = .5 + .5 * noise2(c.u + .3, c.v, .019); st = lambda d: band(np.abs(d), .0, .0010, .0006); dash = np.abs(((c.u + c.v) / .0038) % 1 - .5) < .33; q = np.clip(ra, .03, .1)
    L.put(1, np.full(c.n, .62)); fade = leg * (step(.35, .95, fr) * (.30 * step(.40, .20, np.abs(te / s + .16)) + .34 * np.exp(-(te / (.055 * s)) ** 2)) + .24 * step(-.45, -.95, fr) * step(.13, .03, sl / s) + .16 * step(-.5, -.95, fr) * np.exp(-((te - .10 * s) / (.06 * s)) ** 2)) + bk * .20 * step(.02, -.05, z / s); L.put(1, .25 * (1 - fade * 2).clip(0, 1) * (.5 + .5 * n1)); L.put(0, np.clip(2.2 * fade, 0, .8)); L.put(2, np.clip(fade * (.55 + .5 * n1 + .25 * n2), 0, .55))
    wh = wrinkle(sl, av, .024 * s, 47) * step(.11, .05, sl / s) * step(-.1, .6, fr) + .8 * wrinkle(sl, av, .020 * s, 48) * np.exp(-(te / (.05 * s)) ** 2) * step(.1, -.6, fr); L.put(2, .26 * leg * np.clip(wh, 0, 1)); pk = pocket_back(c, .050); yk = z / s - (.018 - .28 * np.abs(c.y)); L.put(1, .28 * (pk < 0) * (pk > -.006))
    for d in (pk + .0025, pk + .0060): L.put(3, .55 * st(d) * dash)
    arc = np.where(pk < -.008, np.abs((c.P[:, 2] - c.b.h[2]) / s + .080 + .35 * np.abs(np.abs(c.P[:, 1]) / s - .083)) * s, 1); L.put(3, .55 * st(arc) * dash); L.put(3, .5 * bk * np.maximum(st(yk * s - .003), st(yk * s - .0065)) * dash)
    for o in (.003, .0065): L.put(3, .22 * leg * st(np.abs(an) * q - o) * (np.abs(an) < 1.2) * (np.abs((sl / .0038) % 1 - .5) < .33))
    ow = leg * step(.010, .002, e); L.put(2, .35 * ow); rip = leg * (c.sg < 0) * step(1, .72, np.hypot((av - math.pi / 2 * q) / (.040 * s), (te - .006 * s) / (.017 * s)) + .20 * np.sin(av * 900)); L.put(3, .80 * rip * (np.abs((sl / .0030 + .3 * np.sin(av * 300)) % 1 - .5) < .36)); L.put(1, .5 * rip * (np.abs((sl / .0030 + .3 * np.sin(av * 300)) % 1 - .5) >= .36)); h -= .0010 * rip
    h = seams_p(c, h, 1, .010); h += .0010 * step(.0006, -.0006, pk) + seam(pk + .0025, c.u + c.v, row=2, both=False) * (np.abs(pk) < .01) + bk * seam(yk * s, y, row=2) * (np.abs(yk) < .02)
    h += leg * (.0026 * np.exp(-((te + .004 * s) / (.055 * s)) ** 2) * step(.3, -.4, fr) * wrinkle(sl, av, .020 * s, 41) + .0030 * step(.20 * s, .33 * s, te) * wrinkle(sl + .3 * av, av, .023 * s, 42) + .0012 * wrinkle(sl * .7 + av * .7, av, .038 * s, 43)); h += .00009 * np.sin(TAU * (c.u + c.v) / .0025); return L, h, np.full(c.n, .90)
