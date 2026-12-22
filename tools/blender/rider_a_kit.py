"""Rider generator A, part 15: what is printed on the clothes and sewn into them. Every function gets a `Ctx` with garment
coordinates per texel and returns paint layers, a height field in metres (seams, stitches, ribs, weave) and roughness."""
import math
import numpy as np
from rider_a_art import *
from rider_a_sdf import step, bump, ev
from rider_a_body import fold

TAU = 2 * math.pi


def arc(sw, P, w=.022):
    """Arc length along a limb without the jumps that the nearest point makes in the crook of a bent joint: a soft mean over the axis."""
    C = np.asarray(sw.C, np.float32); s = np.asarray(sw.s, np.float32); d = s[1] - s[0]; k = np.arange(1, int(.12 / d) + 2, dtype=np.float32) * d; T = np.asarray(sw.T, np.float32); C = np.concatenate([C[0] - T[0] * k[::-1, None], C, C[-1] + T[-1] * k[:, None]]); s = np.concatenate([s[0] - k[::-1], s, s[-1] + k]); o = np.empty(len(P), np.float32); P = np.asarray(P, np.float32); w = max(w, d * 1.2)
    for i in range(0, len(P), 40000): q = P[i:i + 40000]; D = (q * q).sum(1)[:, None] - 2 * q @ C.T + (C * C).sum(1)[None]; D -= D.min(1, keepdims=True); W = np.exp(-D / (2 * w * w)); o[i:i + 40000] = (W * s).sum(1) / W.sum(1)
    return o


def limb(sw, P, up, s0=0.0):
    """Coordinates on a limb: arc length from the joint, and signed distance round it from the outward line towards `up` (metres), plus radius."""
    d, s, u, w = sw.local(fold(P)); x = np.clip(s / (sw.s[1] - sw.s[0]), 0, len(sw.C) - 1.001); i = x.astype(int); f = (x - i)[:, None]; L = lambda A: A[i] * (1 - f) + A[i + 1] * f
    T, U, W = L(sw.T), L(sw.U), L(sw.W); q = u[:, None] * U + w[:, None] * W; o = np.array([0, 1, 0]) - T * T[:, 1:2]; o /= np.linalg.norm(o, axis=1, keepdims=True); t = np.asarray(up, float) - T * (T @ np.asarray(up, float))[:, None]; t -= o * np.einsum('ij,ij->i', t, o)[:, None]; t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = np.arctan2(np.einsum('ij,ij->i', q, t), np.einsum('ij,ij->i', q, o)); r = np.sqrt(u * u + w * w); return arc(sw, fold(P)) - s0, a, r


class Ctx:
    """b: body, P: rest position in the smooth cut, part: name per texel, i / j: row and column in the template, sg: +1 left / -1 right."""
    def __init__(self, b, at, P, part, i, j, name='', number='07'):
        self.b, self.at, self.P, self.part, self.i, self.j, self.name, self.number = b, at, P, part, i, j, name, number; self.px = at.px; self.n = len(P); self.u, self.v = (at.col + .5) * at.px, (at.row + .5) * at.px; self.sg = np.where(P[:, 1] >= 0, 1.0, -1.0); s = self.s = b.s
        self.x, self.y = P[:, 0] / s, P[:, 1] / s; self.z = (P[:, 2] - b.h[2]) / s
    def is_(self, *names): m = np.zeros(self.n, bool); [np.logical_or(m, np.char.startswith(self.part.astype(str), k), out=m) for k in names]; return m


# ---- sewing ------------------------------------------------------------------------------------------------------------------
def seam(d, along, w=.0011, depth=.00045, off=.0032, stitch=.0030, row=1, both=True):
    """Height of a seam at distance d (m): a groove with puckered edges and a row of stitches beside it."""
    a = np.abs(d); h = -depth * np.exp(-(d / w) ** 2) + depth * .55 * np.exp(-((a - w * 2.0) / (w * 1.5)) ** 2)
    for k in range(row):
        q = (a if both else d) - off - k * .0030; t = np.abs(((along / stitch + .5 * k) % 1) - .5) * 2; h = h + .00030 * np.exp(-(q / .00062) ** 2) * step(.92, .55, t) - .00012 * np.exp(-(q / .0014) ** 2)
    return h


def piping(d, r=.0011): return np.sqrt(np.maximum(r * r - np.minimum(np.abs(d), r) ** 2, 0)) * .55
def ribs(x, period, depth): return depth * (.5 + .5 * np.cos(TAU * x / period))
def dimples(x, y, p, r, depth):
    """Knitted air mesh: a hexagonal grid of small holes."""
    v = y / (p * .866); j = np.floor(v); best = np.full(len(x), 9., np.float32)
    for k in (0, 1): jj = j + k; xx = x / p - .5 * (jj % 2); d = np.hypot((xx - np.round(xx)) * p, (v - jj) * p * .866); best = np.minimum(best, d)
    return -depth * step(r * 1.45, r * .55, best), best


def wrinkle(u, v, per, seed=0, bend=.6, sharp=1.6):
    """Soft fold ridges 0..1 that run along v and repeat every `per` metres of u, wandering and forking a little."""
    g = np.random.default_rng(seed); a = g.uniform(0, TAU, 6); p = u / per + bend * (np.sin(v / per * .55 + a[0]) + .6 * np.sin(v / per * 1.15 + u / per * .7 + a[1])) + .25 * np.sin(v / per * 2.3 + a[2]); m = .5 + .5 * np.sin(u / per * 1.35 + v / per * .8 + a[3]); return (.5 + .5 * np.cos(math.pi * 2 * p * .5)) ** sharp * (.35 + .65 * m)


def around(c):
    """Lateral coordinate of a top or of trousers on the hips: 0 at the spine, about .24 at the side, .47 at the front, the same on both sides (units of s)."""
    return np.arctan2(np.abs(c.y), -(c.x + .012)) * .15


def shape(x, y, *q):
    """Signed distance to a polygon with straight, sharp edges."""
    from rider_a_native import poly
    return poly(np.asarray(x, np.float32), np.asarray(y, np.float32), np.array(q, float))


def number(L, on, txt, y, z, H, wide, aa, fill=2, line=1, key=3, slant=.16, weight=1.95, gap=.85):
    """Race number: heavy figures, a wide dark edge and a hairline outside it. y, z: metres from the middle of the foot line, H: height, wide: stretch."""
    w = text(txt, slant=slant, weight=weight, gap=gap); W = w.width * H * wide; k = 2 / (1 + wide); d = w.sdf((-y + W / 2 - .06 * H) / (H * wide), z / H) * H * (1 + wide) / 2; e = H * .062; L.put(key, on * cov(d - e * 1.55, aa)); L.put(line, on * cov(d - e * 1.12, aa)); L.put(fill, on * cov(d, aa)); return d


def race_jersey(c):
    """Factory kit: dark yoke, long blades that start on the chest and run back and down to the hem, spears on the sleeves, the number below the back protector."""
    b, s, n, px = c.b, c.s, c.n, c.px; L = Layers(n); aa = px * 1.6; au = aa / s; x, y, z = c.x * s, c.y * s, c.z * s; body = c.is_('front', 'back'); front = c.is_('front'); back = c.is_('back'); col = c.is_('collar'); slv = c.is_('sleeve'); h = np.zeros(n); rough = np.full(n, .80); t, zz = around(c), z / s
    # yoke: one angular edge all the way round, a screen of dots fades below it on the back
    ye = np.interp(t, [0, .085, .20, .30, .47], [.268, .345, .300, .335, .270]); yk = zz - ye; L.put(1, body * halftone(t + .5, zz, .0125, np.clip(1.05 + yk / .115, 0, 1)) * (yk < 0) * (t < .215) * (zz > .135)); L.put(1, body * cov(-yk, au)); tk = cov(.058 - .45 * yk - t, au); L.put(2, body * band(yk, -.0190, -.0055, au) * tk); L.put(3, body * band(yk, -.0275, -.0240, au) * tk)
    # blades
    A = shape(t, zz, (.50, .245), (.50, .125), (.300, .060), (.128, -.060), (.150, .020), (.215, .130), (.300, .190)); B = shape(t, zz, (.50, .100), (.50, .052), (.300, -.004), (.195, -.070), (.300, .034)); K = shape(t, zz, (.50, .270), (.50, .262), (.300, .206), (.205, .146), (.146, .050), (.197, .148), (.300, .214))
    L.put(1, body * cov(A, au)); L.put(2, body * cov(B, au)); L.put(3, body * cov(K, au)); C = shape(t, zz, (.50, .205), (.50, .180), (.300, .115), (.165, -.010), (.300, .135)); L.put(0, body * cov(C, au)); dark = np.clip(body * L.w[:, 1], 0, 1)
    # sleeves: a spear from the shoulder, its answer from the cuff
    sa, an, ra = limb(b.arm, c.P, (0, 0, 1), .10 * np.linalg.norm(b.J['foreArmL'] - b.J['upperArmL'])); L1 = np.linalg.norm(b.J['foreArmL'] - b.J['upperArmL']); L2 = np.linalg.norm(b.J['handL'] - b.J['foreArmL']); av = an * np.clip(ra, .02, .07); vv = av / s; u_ = np.abs(vv - .012); sp = sa / s - np.where(vv > .012, .285 - 2.6 * u_, .285 - 3.6 * u_).clip(.105)
    L.put(1, slv * cov(sp, au)); L.put(2, slv * band(sp, .010, .010 + .034 * step(.10, .0, u_) + .006, au)); L.put(3, slv * band(sp, .058, .0650 - .0085 * np.clip(u_ / .075, 0, 1.2), au) * (u_ < .085)); end = L1 + L2 - sa; e_ = end / s; cu = shape(e_, vv, (-.05, -.4), (.060, -.4), (.060, -.0625), (.225, -.014), (.060, .0345), (.060, .4), (-.05, .4)); L.put(1, slv * cov(cu, au)); L.put(2, slv * band(cu, .0036, .0070, au)); m_ = shape(e_, vv, (.085, -.0035), (.198, -.0135), (.085, -.0215)); L.put(0, slv * cov(m_, au)); dks = slv * L.w[:, 1]
    # number, small marks at the nape and on the chest
    number(L, back, c.number, y, z + .001 * s, .104 * s, 1.32, aa); g = bolt(); H = .0125 * s; L.put(2, back * cov(g.sdf(-y / H, (z - .452 * s) / H) * H, aa)); H = .015 * s; L.put(3, front * cov(g.sdf((y - .072 * s) / H, (z - .405 * s) / H) * H, aa))
    L.put(0, col * 1.0); L.put(2, (col | body) * cov(np.abs(c.i - c.itop) * .0085 - .0016, aa)); ink = L.w[:, 2] + L.w[:, 3]
    # ---- sewing ----
    dj = np.abs(c.j - 15); dist = dj * .0155 * s; h += body * seam(dist, z + x, row=1) * (dj < 2)
    i_hem = c.i * .0175 * s; h += body * (seam(i_hem - .019, x + y, w=.0009, depth=.00035, row=2, both=False)) * (c.i < 4)
    k = c.i; h += slv * seam(k * .0135 * s, c.j * .012, row=2) * (k < 3); cb = c.b_cuff
    h += slv * (step(cb + .001, cb - .001, end) * ribs(c.j, 26 / 72, .00055) + seam(end - cb, c.j * .009, row=1)); h += slv * seam((np.abs(((c.j - c.jseam + 13) % 26) - 13)) * .010, sa, row=0)
    h += col * ribs(c.j, 30 / 78, .0005) * step(0.02, .3, c.i - c.itop) + (col | body) * seam((c.i - c.itop) * .0075 * s, c.j * .008, row=1, both=False) * (np.abs(c.i - c.itop) < 1.5) * 1.0
    # wrinkles the simulation is too coarse for: across the small of the back, behind the armpits, round the elbow
    lo = step(.20, .10, z / s) * step(-.02, .04, z / s); h += back * (.0020 * lo * wrinkle(z + .25 * np.abs(y), y, .030 * s, 4) + .0014 * step(.06, .13, np.abs(y) / s) * step(.44, .36, z / s) * step(.16, .24, z / s) * wrinkle(z * .8 + np.abs(y) * .9, y, .026 * s, 5)); te = sa - L1; h += slv * (.0022 * np.exp(-(te / (.050 * s)) ** 2) * wrinkle(sa, av, .021 * s, 6) + .0012 * step(.05 * s, .09 * s, te) * wrinkle(sa + .5 * av, av, .026 * s, 7))
    _, _, qu, qw = b.arm.local(fold(c.P)); ph = np.arctan2(qw, -qu); pad = np.maximum(np.abs(te + .004 * s) / (.052 * s), np.abs(ph) / .95); pe = (pad - 1) * .045 * s; pa = slv * step(.0006, -.0006, pe); h += pa * (.0007 + .0007 * np.clip(np.cos(TAU * te / .0105), -.4, .6)) + slv * seam(pe + .001, sa + av, row=1, both=False) * (np.abs(pe) < .008)                    # quilted elbow patch
    mm = np.clip((dark + dks) * (1 - ink), 0, 1); u, vv = c.u, c.v; dm, _ = dimples(u, vv, .0058, .0013, .00042)
    fine = .00005 * np.sin(TAU * (u + vv) / .0027) * np.sin(TAU * (u - vv) / .0027); h += dm * mm + fine * (1 - mm) * (1 - .7 * ink) + .00010 * np.clip(ink, 0, 1)
    rough = .84 - .26 * np.clip(ink, 0, 1); return L, h, rough


def race_pants(c):
    b, s, n, px = c.b, c.s, c.n, c.px; L = Layers(n); aa = px * 2.0; J = b.J; L1 = np.linalg.norm(J['shinL'] - J['thighL']); L2 = np.linalg.norm(J['footL'] - J['shinL']); sl, an, ra = limb(b.leg, c.P, (1, 0, 0), .02 * L1); leg = c.is_('leg'); hip = ~leg; av = an * np.clip(ra, .035, .10); v = av / s; t = sl / s; z = c.z * s
    L.w[:] = 0; L.w[:, 1] = 1                                                                      # dark base
    out = np.abs(an) < 2.3; au = aa / s; A = shape(t, v, (-.10, -.080), (.060, -.074), (.355, .062), (.300, .074), (.200, .058), (.020, -.004), (-.10, -.030)) * s; L.put(0, out * cov(A, aa))                          # outer thigh: a blade from the hip that ends in front above the knee
    fd = np.clip((t - .02) / .25, 0, 1); L.put(1, out * (A < -.004) * speed(t, v - .46 * t, .0105, .20 + .8 * fd)); A2 = shape(t, v, (-.10, .000), (.030, .022), (.335, .094), (.030, .040), (-.10, .030)) * s; L.put(2, out * cov(A2, aa)); dash = np.abs(t / .0135 - np.round(t / .0135)) < .30; L.put(0, out * cov(np.maximum(A2 + .0046 * s, np.maximum(.175 - t, t - .262) * s), aa) * dash)      # one bold stripe, cut into a ladder near its end
    B = shape(t, v, (.500, -.052), (.575, -.062), (.850, .036), (.790, .040), (.620, .016), (.515, -.012)) * s; L.put(0, out * cov(B, aa)); L.put(2, out * cov(shape(t, v, (.520, .000), (.620, .030), (.840, .052), (.620, .040), (.525, .016)) * s, aa))                  # shin: the same again, smaller
    # what the camera behind sees: yoke with a stepped edge, a pair of blades down the back of the thigh, a spear on the calf
    y_ = c.y * s; ay = np.abs(c.y); yk = z / s - np.interp(ay, [0, .030, .075, .16], [-.052, -.046, -.004, -.030]); bk_ = c.is_('back'); L.put(0, bk_ * cov(-yk * s, aa)); L.put(2, bk_ * band(yk, -.0120, -.0040, au) * step(.030, .034, ay)); g = bolt(); H = .012 * s; L.put(2, bk_ * cov(g.sdf(-y_ / H, (z + .012 * s) / H) * H, aa))
    # nothing light runs along the folds: a broad dark panel with a fading screen on the thigh, chevrons across the calf
    iv = (an + 1.5 * math.pi) % TAU - math.pi; bv = iv * np.clip(ra, .03, .10) / s; ob = np.abs(bv); tk_ = (sl - L1) / s; cf = leg * (tk_ > .05)
    C_ = shape(tk_, bv, (.085, -.040), (.165, -.052), (.375, .000), (.165, .052), (.085, .040), (.055, .000)); L.put(0, cf * cov(C_ * s, aa)); ch = tk_ - .55 * ob; i_ = np.round((ch - .110) / .030).clip(0, 4)
    L.put(2, cf * cov(np.maximum(np.abs(ch - .110 - .030 * i_) - (.0072 - .0013 * i_), C_ + .0085) * s, aa)); L.put(3, cf * (i_ == 0) * cov(np.maximum(np.abs(ch - .110) - .0072, C_ + .0085) * s, aa))
    th_ = leg * (tk_ < -.09) * (sl > .015 * s); D_ = shape(sl / s, ob, (.010, .070), (.070, .078), (.300, .024), (.255, .006), (.070, .020), (.010, .030)); L.put(0, th_ * cov(D_ * s, aa)); L.put(1, th_ * (D_ < -.002) * halftone(sl / s, ob, .0125, np.clip((sl / s - .10) / .17, 0, .80)))
    ink = L.w[:, 2] + L.w[:, 3]; h = np.zeros(n)
    # ---- sewing ----
    kn = sl - L1; fr = np.cos(an - math.pi / 2)                                                      # 1 at the front of the leg, -1 behind
    pan = step(.30, .55, fr); r1 = pan * (step(-.105, -.098, kn) * step(-.045, -.052, kn) + step(.066, .073, kn) * step(.112, .105, kn)); rb = step(-.25, -.5, fr) * step(-.062, -.055, kn) * step(.062, .055, kn); rr = np.clip(r1 + rb, 0, 1)
    h += rr * ribs(kn + .010 * (1 - fr), .0088, .0009); edge = lambda q: seam(q, av, row=1)
    for e in (-.103, -.047, .068, .110): h += leg * pan * edge(kn - e)
    from rider_a_native import poly
    f_ = b.leg_front; t_ = J['shinL'] - J['thighL']; q_ = J['footL'] - J['shinL']; up_ = t_ / np.linalg.norm(t_) + q_ / np.linalg.norm(q_); up_ -= f_ * (up_ @ f_); up_ /= np.linalg.norm(up_); q = fold(c.P) - J['shinL']                              # knee cup: a shield drawn in the plane across the knee
    cap = poly(q @ np.cross(f_, up_) / s, q @ up_ / s, chaikin2(np.array([(-.030, -.078), (.030, -.078), (.054, -.048), (.054, .018), (.036, .072), (.016, .094), (-.016, .094), (-.036, .072), (-.054, .018), (-.054, -.048)]))) * s; on = leg & (q @ f_ > -.01); h += on * (seam(cap, sl + av, row=2) + .0009 * step(.0004, -.0030, cap) + .0006 * step(-.012, -.0135, cap))
    h += leg * seam((an) * np.clip(ra, .03, .1) + .040 * s, sl, row=1) * (np.abs(an) < 1.5) * step(L1 - .13, L1 - .15, sl) + leg * seam((np.abs(np.abs(an) - math.pi)) * np.clip(ra, .03, .1), sl, row=1)
    end = L1 + L2 - .012 * s - sl; cb = c.b_cuff; h += leg * (step(cb + .001, cb - .001, end) * ribs(c.j, 36 / 84, .0005) + seam(end - cb, c.j * .007, row=2, both=False)); h += seam(np.abs(A), sl + av, w=.0008, depth=.00025, row=0) * out
    te = sl - L1; h += leg * (.0024 * np.exp(-((te + .004 * s) / (.060 * s)) ** 2) * step(.3, -.4, fr) * wrinkle(sl, av, .022 * s, 11) + .0021 * step(.20 * s, .32 * s, te) * wrinkle(sl + .35 * av, av, .024 * s, 12) + .0013 * step(.12 * s, .03 * s, sl) * step(.2, -.4, fr) * wrinkle(sl * .8 + av * .6, av, .030 * s, 13)); h += c.is_('back') * seam(yk * s, y_, row=2) * (np.abs(yk) < .02)
    u, vv = c.u, c.v; tp_ = max(.0042, 4 * px); tw = np.sin(TAU * (u + vv) / tp_) + .5 * noise2(u, vv, .009); h += .00011 * tw * (1 - rr) * (1 - .4 * ink) + .0001 * np.clip(ink, 0, 1); q = out * cov(A + .004, .002) * (1 - ink); dm, _ = dimples(u, vv, .0062, .0013, .0004); h += dm * q * step(.02, .06, sl)
    return L, h, .84 - .12 * np.clip(ink, 0, 1) + .06 * rr + .035 * tw * (1 - rr)                     # stretch twill: matt, its ribs seen in relief and in gloss


def chaikin2(p):
    from rider_a_sdf import chaikin
    return chaikin(chaikin(p, 1), 1)


def race_shoes(S, G):
    from rider_a_native import poly
    P, at = G.P, G.at; n = len(P); L = Layers(n); aa = at.px * 2.0; x, y, z = P.T; h = np.zeros(n); L.w[:] = 0; L.w[:, 1] = 1; ay = np.abs(y); tong = G.on('tongue'); lace = G.on('laces'); up = ~lace & ~tong; sd = ay > .018
    pan = poly(x, z, chaikin2(np.array([(.084, .034), (.120, .060), (.158, .080), (.178, .076), (.152, .056), (.146, .034)]))); L.put(0, up * sd * cov(pan, aa)); L.put(2, up * sd * band(pan, -.0040, -.0016, aa))
    p2 = poly(x, z, chaikin2(np.array([(.060, .034), (.090, .058), (.118, .078), (.124, .074), (.100, .056), (.076, .034)]))); L.put(2, up * sd * cov(p2, aa)); toe = x - (.232 + 5.5 * y * y); heel = (.050 - x) + .35 * (z - .05); L.put(0, up * cov(-heel, aa) * band(z, 0, .089, aa)); L.put(2, up * band(heel, .0012, .0034, aa) * band(z, 0, .089, aa))
    an = ev(lambda Q: S.ankle(Q[:, 0], Q[:, 2]), P); gd = up & (ay > .011); L.put(1, gd * cov(an, aa)); L.put(3, gd * band(an, -.0062, -.0042, aa))                                                    # ankle guard with a coloured groove
    bp = ev(S.bumper, P); L.put(0, up * cov(-toe, aa) * (z > .034)); L.put(1, up * cov(bp, aa)); L.put(3, up * band(toe, -.0012, .0008, aa) * cov(-bp, aa) * (z > .034)); L.put(2, up * band(bp, .0008, .0026, aa))      # toe cap in the first colour over a dark rubber bumper
    ey = ev(S.eyelets, P); L.put(3, up * cov(ey - .0040, aa)); L.put(1, up * cov(ey - .0020, aa))                                                                                                              # eyelets
    g = bolt(); H_ = .0085; L.put(2, tong * (x < .125) * cov(g.sdf((y - .002) / H_, (z - .137) / H_) * H_, aa)); L.put(2, lace * 1.0)
    for d in (toe, -heel, pan): h += up * (bp > .001) * seam(d + .0022, y + z + x, w=.0006, depth=.0002, off=0, stitch=.0024, row=1)
    dm, _ = dimples(x, np.where(np.abs(G.Nh[:, 2]) > .6, y, z), .0050, .0011, .00045); vent = up & (toe < -.004) & (x > .182) & (z > .040) & (ey > .006) & (bp > .002); h += vent * dm
    h += lace * .00022 * np.sin(TAU * (y + (x + z) * .6) / .0022)
    ink = L.w[:, 2] + L.w[:, 0]; h += (up | tong) * (bp > 0) * .00005 * np.sin(TAU * (x + z) / .0021) * np.sin(TAU * (y - z) / .0021); return L, h, np.where(lace, .9, np.where(up & (bp < 0), .62, np.where(up & (ey < .004), .30, np.where(ink > .5, .55, .72))))
