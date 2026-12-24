"""Rider generator A, part 22: riding trousers of the four riders. Two things: the folds that are modelled on the simulated cloth (leg_folds) and the cut with its panels, prints and sewing (design).

What the player sees all the time is the back of the leg, so everything is laid out on a flat chart of it: x = way round the leg from the middle of its back (+ = outside), t = way down the
leg from the hip joint, both in metres of a rider 1.80 m tall. Panels are closed outlines in this chart with rounded corners and pointed ends. The mesh has twice as many rings as the old
trousers and the rings lie closer where the cloth folds (SPEC), so the big folds are geometry and not only shading.

Colours: c0 = main cloth, c1 = stretch panels (seat, inside of the leg, knee, cuff), c2 = lines and prints, c3 = contrast stitches and the little bolt.
"""
import numpy as np
from rider_a_kit import *
from rider_a_kit2 import frame_p
from rider_a_sdf import chaikin, step

F32 = np.float32
wrap = lambda v: (v + np.pi) % (2 * np.pi) - np.pi
# rings: pelvis, leg; where they lie closer (way down the leg 0..1, how much, how wide)
SPEC = dict(kaan=dict(rows=(9, 62)), defne=dict(rows=(9, 60)), baran=dict(rows=(9, 60), roll=None), deniz=dict(rows=(9, 60)))


def rings(u, ks): return 1 + .75 * np.exp(-((u - ks) / .075) ** 2) + .45 * np.exp(-((u - .97) / .06) ** 2) + .25 * np.exp(-((u - .22) / .12) ** 2)


# ---- folds --------------------------------------------------------------------------------------------------------------------------
def rolls(y, lam, g, sharp=.7, n=40):
    """Cloth pushed together: round backs, narrow valleys, every back a little different."""
    i = np.floor(y / lam); k = g.uniform(.62, 1.12, n); return np.abs(np.sin(np.pi * y / lam)) ** sharp * k[(i.astype(int) + n // 2) % n]


def wave(x, y, g, f=1.0):
    """Slow irregular wave, about -1..1."""
    p = g.uniform(0, 6.28, 4); return (np.sin(f * (31 * x + 9 * y) + p[0]) + np.sin(f * (17 * y - 13 * x) + p[1]) + .7 * np.sin(f * (47 * y + 21 * x) + p[2]) + .6 * np.sin(f * (58 * x - 35 * y) + p[3])) / 2.6


def leg_folds(b, P, amp=1.0, seed=11, loose=0.0):
    """Height of the folds over the simulated cloth. loose: 0 = stretch race cut, 1 = wide canvas."""
    from rider_a_dress import pull, dist
    s, J = b.s, b.J; L1, L2 = dist(J, 'shinL', 'thighL'), dist(J, 'footL', 'shinL'); sl, an, ra = limb(b.leg, P, (1, 0, 0), .02 * L1); kn = (sl - L1) / s; end = (L2 - (.088 if loose else .044) * s) / s; a = wrap(an + np.pi / 2); R = np.interp(kn, [-.40, -.25, -.1, .15, .3, .4], [.092, .084, .064, .057, .046, .042]); x = a * R; h = np.zeros(len(P)); w1 = 1 + .7 * loose
    for sd in (1, -1):
        o = P[:, 1] * sd > 0; g = np.random.default_rng(seed * 7 + sd); k_, a_, x_ = kn[o], a[o], x[o]; q = np.zeros(o.sum()); wv = wave(x_, k_, g); w2 = wave(x_ + .3, k_, g, .6)
        # hollow of the knee: rolls that run round the back of it and die out at the sides; behind the bent knee they lie on each other
        y = k_ + .004 * wv + .050 * x_ * np.sin(g.uniform(-1, 1)) - .9 * np.abs(x_) ** 1.6; m = np.exp(-(np.abs(k_ + .004) / .062) ** 3.2) * step(2.0, .8, np.abs(a_ - .1 + .25 * w2)); q += .0062 * w1 * m * (rolls(y + .11, .0265 * w1, g) - .30)
        # spare length stacks over the cuff, tilted, not all the way round
        y = k_ + .016 * np.sin(a_ + g.uniform(-.7, .7)) + .005 * wv; m = step(end - .135, end - .085, k_) * step(end - .018, end - .040, k_) * np.clip(.62 + .55 * np.cos(a_ - g.uniform(-.5, .5)) + .35 * w2, 0, 1); q += (.0044 + .0030 * loose) * m * (rolls(y + .2, .0250 * w1, g) - .35)
        # the cloth sits on the elastic cuff
        if not loose: d = k_ - (end - .040); q += .0042 * np.exp(-((d + .012) / .010) ** 2) + .0011 * np.cos(a_ * 15 + 2.2 * wv) * np.exp(-((d + .008) / .013) ** 2)
        # long pulls: under the seat to the outside of the knee, from the crotch across the back of the thigh, a few down the calf
        F = [(-.330, -1.25, -.150, .55, .0052, .012), (-.268, -1.30, -.092, .20, .0046, .012), (-.372, -.60, -.215, 1.05, .0044, .010), (-.300, 1.75, -.110, 1.05, .0040, -.010), (-.345, 3.30, -.240, 2.10, .0046, .008), (-.240, 3.90, -.120, 2.95, .0036, .006),
             (.105, .95, .255, -.35, .0044, .010), (.090, -.70, .215, .70, .0036, -.008), (.150, 2.30, .290, 1.25, .0036, .006), (.170, -1.75, .290, -.75, .0036, -.006)]
        if not loose: F = [(k0, c0, k1, c1, am * (1.35 if k1 < 0 else 1), bow) for k0, c0, k1, c1, am, bow in F] + [(-.314, -1.45, -.326, 1.05, .0062, .022), (-.286, -1.42, -.304, .62, .0052, .018), (-.318, -1.50, -.196, -.10, .0052, .010)]      # two creases that hang under the seat, one more out of the crotch
        for k0, c0, k1, c1, am, bow in F:
            k0, k1, c0, c1 = k0 + g.normal() * .008, k1 + g.normal() * .012, c0 + g.normal() * .14, c1 + g.normal() * .18; m = (c0 + c1) / 2; q += pull(k_, wrap(a_ - m) * R[o], k0, (c0 - m) * .062, k1, (c1 - m) * .062, .0075 * w1, .0150 * w1, am * (1 + .6 * loose) * g.uniform(.8, 1.2), bow)
        # soft dents everywhere
        q += .0011 * (1 + loose) * wave(x_, k_ * .8, g, 1.7) * step(.10, .02, np.abs(k_)); h[o] = q
    h = np.where(h > 0, .0105 * w1 * np.tanh(h / (.0105 * w1)), .0045 * w1 * np.tanh(h / (.0045 * w1))); return amp * s * h * step(-.42, -.34, kn) * (1 if loose else step(end + .004 - .036, end - .044, kn))


# ---- cut ----------------------------------------------------------------------------------------------------------------------------
class Chart:
    """Flat pattern of the leg (see above) on the texels."""
    def __init__(s, c):
        s.c = c; s.s, s.leg, s.bk, s.sl, s.an, s.ra, s.av, s.fr, iv, L1, L2, _, _, s.e = frame_p(c); s.t = s.sl / s.s; s.kn = (s.sl - L1) / s.s; s.a = wrap(s.an + np.pi / 2); q = np.linspace(-.05, .95, 51); i = np.clip(np.digitize(s.t, q), 1, 50); r = np.array([np.median(s.ra[(i == k) & s.leg]) / s.s if ((i == k) & s.leg).sum() > 20 else np.nan for k in range(1, 51)]); ok = np.isfinite(r); r = np.interp(np.arange(50), np.flatnonzero(ok), r[ok]); r = np.convolve(np.pad(r, 3, 'edge'), np.ones(7) / 7, 'valid')
        s.R = np.interp(s.t, (q[1:] + q[:-1]) / 2, r); s.x = s.a * s.R; s.xf = wrap(s.a - np.pi) * s.R; s.k0 = L1 / s.s; s.L = Layers(c.n); s.h = np.zeros(c.n); s.rough = np.full(c.n, .82); s.aa = c.px / s.s * 1.5; s.end = (s.t + s.e / s.s)[s.leg].max(); s.rib = np.zeros(c.n)

    def shape(s, pts, n=3, front=False):
        """Signed distance (metres / size, negative inside) to a closed outline; k = way from the knee."""
        from rider_a_native import poly
        p = np.array(pts, float); p[:, 1] += s.k0; return np.asarray(poly((s.xf if front else s.x).astype(F32), s.t.astype(F32), chaikin(p.astype(F32), n)), float)

    def fill(s, d, col, thick=0.0, rough=None, on=None):
        a = cov(d, s.aa) * (s.leg if on is None else on); s.L.put(col, a); s.h += thick * step(.0006, -.0006, d) * (s.leg if on is None else on)
        if rough is not None: s.rough = s.rough * (1 - a) + rough * a
        return a

    def sew(s, d, along, rows=2, col=None, on=None, both=True, w=.0009):
        """Flat seam along d = 0 with rows of stitches; col: they are sewn in this colour."""
        on = s.leg if on is None else on; m = on & (np.abs(d) < .014); q = d[m] * s.s; al = along[m]; s.h[m] += seam(q, al, w=w, depth=.00055, off=.0028, stitch=.0036, row=rows, both=both)
        if col is not None:
            a = np.zeros(s.c.n)
            for k in range(rows): e = (np.abs(q) if both else q) - .0028 - .0030 * k; a[m] = np.maximum(a[m], np.clip((.00062 - np.abs(e)) / (s.c.px * .8) + .5, 0, 1) * (np.abs(((al / .0036 + .5 * k) % 1) - .5) < .34))
            s.L.put(col, a * .9)

    def holes(s, d, pitch=.0066, r=.0014, col=1, ang=0.0):
        """Laser-cut holes inside an outline; towards its edge they get smaller."""
        X, Y = s.x * np.cos(ang) + s.t * np.sin(ang), s.t * np.cos(ang) - s.x * np.sin(ang); ph = pitch * .866; k = np.round(Y / ph); o = pitch / 2 * (k % 2); i = np.round((X - o) / pitch); q = np.hypot(X - o - i * pitch, Y - k * ph); rr = r * np.clip(-d / (pitch * 1.8), .45, 1); a = np.clip((rr - q) / (s.aa * .6) + .5, 0, 1) * (d < -r) * s.leg; s.L.put(col, a * .95); s.h += s.leg * (d < -r) * (.00035 * np.exp(-((q - rr - .0007) / .0006) ** 2) - .0009 * a); s.rough += .12 * a


def cuff(C, wide, col=1, tab=2):
    """Elastic rib cuff with a flat seam, on the outer back a small tab."""
    c, s = C.c, C.s; e = C.e / s; on = C.leg; C.L.put(col, on * cov(e - wide, C.aa)); k = np.cos(c.j * 2 * np.pi * 84 / 36); m = on * step(wide - .0010, wide - .0035, e); C.h += m * .00075 * np.sign(k) * np.abs(k) ** .7; C.rough += .06 * m; C.sew(np.where(on, e - wide, 9), c.j * .0073 * s, 1, 3, both=False)
    C.h -= on * .0005 * np.exp(-((e - .0045) / .0011) ** 2)
    if tab: d = np.maximum(np.abs(C.x - .026) - .0065, np.abs(e - wide - .0015) - .0105); C.fill(d, tab, .0009, .6); C.sew(np.where(d < .006, d + .0040, 9), C.x + C.t, 1, 3)


def knee(C, col=None):
    """Pre-bent knee: a panel of its own with stretch ribs above and below."""
    d = C.shape([(-.036, -.082), (.036, -.082), (.060, -.046), (.060, .026), (.042, .088), (-.042, .088), (-.060, .026), (-.060, -.046)], 3, True); C.sew(d, C.sl + C.av, 2, None); C.h += C.leg * .0008 * step(.0010, -.0030, d)
    if col is not None: C.fill(d, col)
    for lo, hi in ((-.150, -.088), (.094, .150)): m = C.leg * step(.70, .95, C.fr) * step(lo, lo + .006, C.kn) * step(hi, hi - .006, C.kn) * (d > .003); C.h += m * ribs(C.sl, .0076, .0010); C.rib = np.maximum(C.rib, m)


def stretch(C, d, zone, on=None):
    """Ribbed stretch cloth inside a panel."""
    m = (C.leg if on is None else on) * step(-.0015, -.0045, d) * zone; C.h += m * ribs(C.sl, .0060, .00085); C.rib = np.maximum(C.rib, m)


def pocket(C, x0=.066, t0=-.255, L=.115, col=1, front=False):
    """Zip pocket on the outer thigh with a welded edge and a little puller."""
    s = C.s; x = C.x - x0 - (C.kn - t0) * .10; d = np.maximum(np.abs(x) - .0030, np.abs(C.kn - t0) - L / 2); on = C.leg; z = on * step(.0006, -.0006, d); C.h += on * (.0009 * np.exp(-((d - .0032) / .0014) ** 2)) - z * .0009 + z * .0008 * (np.abs(x) < .0016) * np.sign(np.sin(C.sl * 6283 / 3.0)); C.L.put(col, on * cov(d, C.aa)); C.L.put(3, on * .55 * (np.abs(x) < .0013) * (np.sin(C.sl * 6283 / 3.0) > 0)); p = np.maximum(np.abs(x) - .0024, np.abs(C.kn - t0 + L / 2 - .010) - .008); C.L.put(2, on * cov(p, C.aa)); C.h += on * .0014 * step(.0006, -.0006, p); C.sew(d - .0062, C.sl, 1, 3, both=False)


def back_waist(C, col=1):
    """Ribbed stretch yoke at the lower back, seat in the colour of the stretch panels."""
    c = C.c; yk = c.z - np.interp(np.abs(c.y), [0, .05, .16], [-.020, -.010, .012]); C.L.put(col, C.bk * 1.0); C.sew(np.where(C.bk, yk, 9), c.y * C.s, 2, 3, on=C.bk); m = C.bk * step(0, .003, yk); C.h += m * ribs(c.z * C.s, .0072, .0009); C.rib = np.maximum(C.rib, m)


def dots(C, d, pitch=.0085, r=.0019, col=2):
    """Raised grip print inside an outline; towards its edge the dots get smaller."""
    ph = pitch * .866; k = np.round(C.t / ph); o = pitch / 2 * (k % 2); i = np.round((C.x - o) / pitch); q = np.hypot(C.x - o - i * pitch, C.t - k * ph); rr = r * np.clip(-d / (pitch * 4), .35, 1); a = np.clip((rr - q) / (C.aa * .6) + .5, 0, 1) * (d < -r) * C.leg; C.L.put(col, a * .9); C.h += .00055 * a * np.sqrt(np.clip(1 - (q / rr) ** 2, 0, 1)); C.rough -= .18 * a


def seat(C, p, patch=0, thread=3, grip=2):
    """Where he meets the saddle: a patch of tougher cloth from the yoke over the seat to the inside of the thigh, bounded outside by the seam p that is there already; double seams, raised grip print, one seam down the middle."""
    c = C.c; yk = c.z - np.interp(np.abs(c.y), [0, .05, .16], [-.020, -.010, .012]); C.fill(yk, patch, 0, .78, on=C.bk); C.sew(np.where(C.bk & (yk < 0), c.y, 9), c.z * C.s, 2, thread, on=C.bk)
    d = np.maximum(C.shape([(-.34, -.62), (.30, -.62), (.30, -.372), (.100, -.352), (.040, -.318), (-.010, -.272), (-.060, -.232), (-.120, -.214), (-.34, -.208)], 4), p); low = np.where(p < -.006, d, 9.); C.fill(d, patch, .0006, .78); C.sew(np.where(low < 9, low + .0022, 9), C.x * C.s, 2, thread)
    dots(C, np.maximum(np.maximum(d + .010, p + .016), -.395 - C.kn), col=grip)


def leg_seams(C, col=None):
    """Seam along the inside and the outside of the leg."""
    for a0 in (np.pi / 2, -np.pi / 2): C.sew(wrap(C.a - a0) * C.R, C.sl, 1, col)


def mark_at(C, x, k, H, col=3):
    from rider_a_art import bolt
    C.L.put(col, C.leg * (np.abs(C.a - .6) < 1.6) * cov(bolt().sdf((C.x - x) / H, -(C.kn - k) / H) * H, C.aa))


def finish(C, base=.82):
    c = C.c; ink = np.clip(C.L.w[:, 2] + C.L.w[:, 3], 0, 1); u, v = c.u, c.v; p = max(.0034, 4 * c.px); tw = np.sin(TAU * (u + v) / p); q = np.sin(TAU * u / p) * np.sin(TAU * v / p); st = np.clip(C.L.w[:, 1], 0, 1) * (1 - C.rib); plain = (1 - C.rib) * (1 - .8 * ink)
    C.h += plain * ((1 - st) * .00010 * tw + st * .00013 * q); return C.L, C.h, np.clip(C.rough + .05 * C.rib + .02 * tw * plain, .3, .97)


def kaan(c):
    """Race cut: a dark stretch panel sweeps from the seat to the inside of the knee and down the calf, a long pointed blade on the calf, another one down the thigh that runs out in dots."""
    C = Chart(c); p = C.shape([(-.32, -.62), (.150, -.62), (.120, -.42), (.075, -.285), (.022, -.170), (-.024, -.085), (-.040, 0), (-.032, .085), (-.020, .180), (-.026, .300), (-.032, .52), (-.32, .52)]); p = np.maximum(p, (-2.45 - C.a) * C.R); C.fill(p, 1); back_waist(C); C.fill(np.abs(p - .0040) - .0014, 2, .0004, .6, on=C.leg & (C.a > -1.9)); C.sew(p + .0022, C.sl, 2, 3); seat(C, p, 0, 3, 3); stretch(C, p, step(-.105, -.085, C.kn) * step(.085, .065, C.kn))
    b1 = C.shape([(.066, .060), (.076, .120), (.066, .200), (.040, .285), (.018, .340), (.010, .352), (.012, .330), (.028, .260), (.042, .180), (.052, .110), (.060, .070)], 3); C.fill(b1, 2, .0006, .58); b2 = C.shape([(.040, .105), (.044, .130), (.028, .215), (.006, .295), (.001, .300), (.003, .285), (.018, .215), (.032, .140), (.036, .115)], 3); C.fill(b2, 3, .0005, .58)
    d1 = C.shape([(.120, -.60), (.092, -.60), (.080, -.36), (.066, -.24), (.057, -.165), (.053, -.128), (.0515, -.120), (.0525, -.130), (.066, -.150), (.084, -.24), (.104, -.36)], 3); C.fill(d1, 2, .0006, .58)
    for i in range(5): C.fill(np.hypot(C.x - (.0505 - .0016 * i), C.kn + .104 - .0105 * i) - (.0032 - .00042 * i), 2, .0004, .58)
    C.holes(C.shape([(-.018, .130), (.020, .140), (.012, .230), (-.010, .290), (-.018, .220)], 3), .0092, .0021, 1); C.holes(C.shape([(.090, -.330), (.034, -.150), (.012, -.120), (.030, -.200), (.066, -.300)], 3), .0092, .0021, 1); leg_seams(C); knee(C); pocket(C, .108, -.265); cuff(C, .036); mark_at(C, .070, .036, .0105); return finish(C)


def defne(c):
    """Slim cut: one long S from the outer hip across the back of the thigh to the inside of the knee and out again over the calf, a fine line follows it."""
    C = Chart(c); p = C.shape([(-.32, -.62), (.115, -.62), (.090, -.40), (.052, -.27), (.006, -.170), (-.034, -.085), (-.044, 0), (-.030, .075), (.002, .150), (.024, .215), (.028, .280), (.022, .52), (-.32, .52)], 4); p = np.maximum(p, (-2.45 - C.a) * C.R); C.fill(p, 1); back_waist(C); C.fill(np.abs(p - .0068) - .0017, 2, .0004, .58, on=C.leg & (C.a > -1.9)); C.fill(np.abs(p - .0128) - .0007, 3, .0003, .58, on=C.leg & (C.a > -1.9) & (C.kn > .06)); C.sew(p + .0022, C.sl, 2, None); seat(C, p, 1, 3, 2); stretch(C, p, step(-.105, -.085, C.kn) * step(.075, .055, C.kn))
    for i in range(3): x = .094 - .013 * i - (C.kn + .30) * .10; C.fill(np.maximum(np.abs(C.x - x) - (.0026 - .0005 * i), np.abs(C.kn + .36 + .022 * i) - .215 + .0 * i), 2 if i == 0 else 1, .0004, .58)
    C.holes(C.shape([(.064, .085), (.080, .110), (.074, .200), (.052, .285), (.044, .200), (.034, .150)], 3), .0088, .0020, 1); leg_seams(C); knee(C); pocket(C, .112, -.245, .100); cuff(C, .036); mark_at(C, .066, .040, .0095); return finish(C)


def deniz(c):
    """Park trousers: dark yoke with a point under the seat, calves in the second colour behind two slanted stripes, cargo pocket."""
    C = Chart(c); p = C.shape([(-.40, -.62), (.40, -.62), (.40, -.40), (.130, -.375), (.050, -.305), (.004, -.262), (-.040, -.285), (-.40, -.33)], 3); C.fill(p, 1); back_waist(C); C.sew(np.where(C.bk, C.c.y, 9), C.c.z * C.s, 2, 2, on=C.bk); dots(C, np.maximum(p + .012, -.395 - C.kn), col=2); C.sew(p + .0022, C.x * C.s, 2, 2); q = C.kn - .148 + .42 * C.x; q = np.where(np.abs(C.a) < 2.3, q, .148 * 0 + C.kn - .148 + .42 * 2.3 * C.R * np.sign(C.a)); C.fill(-q * .92, 1); C.sew(-q * .92 + .0022, C.x * C.s, 2, 2)
    for lo, hi, col in ((.0130, .0300, 2), (.0375, .0440, 3)):      # below the seam: above it the folds of the knee hollow broke them into a zebra pattern
        C.fill(np.maximum(np.maximum(q - hi, lo - q) * .92, np.maximum(C.a - 2.2, -.62 - C.a) * C.R), col, .0006, .58)
    i = C.shape([(-.30, -.20), (-.090, -.20), (-.062, -.10), (-.056, 0), (-.060, .10), (-.30, .10)], 3); i = np.maximum(i, (-2.4 - C.a) * C.R); C.fill(i, 1); C.sew(i + .0022, C.sl, 1, None); stretch(C, i, step(-.10, -.08, C.kn) * step(.08, .06, C.kn))
    box = lambda x0, k0, w, h_, r: (lambda q, v: np.hypot(np.maximum(q, 0), np.maximum(v, 0)) + np.minimum(np.maximum(q, v), 0) - r)(np.abs(C.x - x0) - w + r, np.abs(C.kn - k0) - h_ + r)          # one cargo pocket: bag and flap with round corners, two rows of thread in the shade of the cloth, nothing crosses
    d, fl = box(.112, -.215, .046, .066, .012), box(.112, -.262, .049, .023, .007); C.h += C.leg * (.0018 * step(.0010, -.0010, d) + .0014 * step(.0008, -.0008, fl)); C.rough -= .04 * C.leg * step(.0006, -.0006, np.abs(fl) - .0012); C.sew(np.where(fl > .0010, d + .0022, 9), C.x + C.sl, 1, 1, both=False); C.sew(np.where(C.kn > -.262, fl + .0020, 9), C.x + C.sl, 2, 1, both=False); C.fill(box(.112, -.246, .0052, .0085, .002), 2, .0008, .6)
    C.holes(C.shape([(-.022, .226), (.040, .200), (.050, .252), (.030, .312), (-.018, .312)], 3), .0092, .0021, 0); leg_seams(C); knee(C); cuff(C, .036); mark_at(C, .040, .115 - .42 * .040 - .075, .0110); return finish(C)


SEAT = .20          # share of the dark partner colour in the double seat: seen from behind a strong contrast looked like a stain


def baran(c):
    """Work trousers of heavy canvas: one double seat, sewn on with two straight rows, a little darker than the cloth; double knees, triple stitched seams, hammer loop, wide turned hem."""
    C = Chart(c); s = C.s; hem = .030; wear = .5 + .5 * noise2(c.u, c.v, .055); e = C.e / s; C.L.put(1, C.bk * 0.0)
    p = C.shape([(-.40, -.62), (.40, -.62), (.40, -.42), (.112, -.40), (.104, -.268), (.092, -.252), (-.40, -.252)], 1); p = np.maximum(p, (-2.5 - C.a) * C.R); a_ = cov(p, C.aa) * C.leg; C.L.put(1, SEAT * a_); C.h += .0011 * step(.0006, -.0006, p) * C.leg; C.L.put(1, SEAT * C.bk); C.sew(p + .0030, C.x * s + C.sl, 2, 2)          # colour and height of the panel on both legs alike, its lower edge level
    k = C.shape([(-.066, -.170), (.066, -.170), (.078, -.120), (.070, .150), (-.070, .150), (-.078, -.120)], 2, True); C.fill(k, 1, .0011); C.sew(k + .0024, C.x * s + C.sl, 2, 2)
    o = wrap(C.a - np.pi / 2) * C.R; [C.sew(np.where(np.abs(o) < .02, o - z, 9), C.sl, 1, 2, both=False) for z in (.0, .0065)]; C.h += C.leg * .0010 * step(-.0012, .0002, o) * step(.0135, .0120, o); C.sew(wrap(C.a + np.pi / 2) * C.R, C.sl, 1, None)
    l = np.maximum(np.abs(C.x - .148 - .4 * (C.kn + .2)) - .0095, np.abs(C.kn + .205) - .055); C.fill(l, 0, .0024); C.sew(l + .0024, C.sl, 1, 2); 
    for kk in (-.258, -.152): C.L.put(3, C.leg * .9 * cov(np.maximum(np.abs(C.x - .148 - .4 * (C.kn + .2)) - .0075, np.abs(C.kn - kk) - .0012), C.aa))
    C.sew(np.where(C.leg, e - hem, 9), c.j * .0085 * s, 2, 2, both=False); C.h += C.leg * .0012 * step(hem + .0006, hem - .0008, e); C.h += C.leg * .0009 * wrinkle(c.j * .0085 * s, C.sl, .013 * s, 31) * step(hem + .004, hem - .004, e)                       # the hem puckers a little along its seam
    fade = C.leg * (.55 * np.exp(-((C.kn + .01) / .07) ** 2) * step(.55, .95, C.fr) + .30 * step(.010, .001, e)) * wear; C.L.put(2, .35 * fade); C.rough[:] = .91; tw = np.sin(TAU * (c.u + c.v) / max(.0030, 4 * c.px)); C.h += .00012 * tw; return C.L, C.h, C.rough


DESIGN = dict(kaan=kaan, defne=defne, deniz=deniz, baran=baran)


def even_hem(D, turns=160, reach=.060):
    """A free hem (no cuff) hangs in soft waves instead of corners: its edge is evened out along itself, the cloth above follows less and less. D: result of the simulation (fine quads D.f.Q, places D.x). Returns the sharpest turn of the edge before and after, in degrees."""
    Q, X = D.f.Q, D.x.astype(float); E = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]); k = np.sort(E, 1); u, inv, n = np.unique(k, axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(-1); B = E[n[inv] == 1]; nxt = dict(B.tolist()); loops = []; seen = set()
    for a in nxt:
        if a in seen: continue
        L = [a]; seen.add(a)
        while nxt[L[-1]] not in seen: L.append(nxt[L[-1]]); seen.add(L[-1])
        loops.append(np.array(L))
    hems = sorted(loops, key=lambda L: X[L, 2].mean())[:2]; out = []; kd = __import__('scipy.spatial', fromlist=['cKDTree']).cKDTree
    def sharp(P): a = np.roll(P, -1, 0) - P; a = a[np.linalg.norm(a, axis=1) > 1e-6]; a /= np.linalg.norm(a, axis=1, keepdims=True); return float(np.degrees(np.arccos(np.clip((a * np.roll(a, -1, 0)).sum(1), -1, 1))).max())
    for L in hems:
        P = X[L]; q = P.copy()
        for _ in range(turns): q = (np.roll(q, 1, 0) + 2 * q + np.roll(q, -1, 0)) / 4
        q += (P.mean(0) - q.mean(0)); c = q.mean(0); q = c + (q - c) * (np.linalg.norm(P - c, axis=1).mean() / np.linalg.norm(q - c, axis=1).mean()); d, i = kd(P).query(X, k=3); w = 1 / (d + 1e-4) ** 2; w /= w.sum(1, keepdims=True); f = np.clip(1 - d[:, 0] / reach, 0, 1); f = f * f * (3 - 2 * f); mv = ((q - P)[i] * w[..., None]).sum(1) * f[:, None]; mv[L] = q - P; X += mv; out.append((round(sharp(P)), round(sharp(X[L])), round(float(np.linalg.norm(q - P, axis=1).max() * 1e3), 1)))
    D.x = X.astype(D.x.dtype); return out
