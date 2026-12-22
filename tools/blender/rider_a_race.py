"""Rider generator A, part 19: the race clothes of Kaan, Defne and Deniz: calm, large colour fields, one clean line, a big number on the lower back (below the
back protector), knitted air mesh, bonded and stitched seams; race trousers with stretch panels, zip pocket and laser-cut vents. Same interface as rider_a_kit.

Colours: c0 = the colour the player picks and always the largest field, c1 = the dark partner (yoke, side and stretch panels), c2 = figure and line, c3 = only the
small bolt. The number is c2 with one broad edge in c1: that is readable in every colourway of src/game/garage.js.
"""
import math
import numpy as np
from rider_a_kit import *
from rider_a_kit2 import frame, frame_p
from rider_a_sdf import chaikin


def soft(x, y, q, n=2):
    """Signed distance to a polygon with slightly rounded corners."""
    from rider_a_native import poly
    return poly(np.asarray(x, np.float32), np.asarray(y, np.float32), chaikin(np.array(q, float), n))


def figure(c, L, back, y, z, foot=-.030, H=.132, wide=1.12):
    s = c.s; H = H * s; w = text(c.number, slant=.12, weight=1.80, gap=.80); W = w.width * H * wide; d = w.sdf((-y + W / 2 - .04 * H) / (H * wide), (z - foot * s) / H) * H * (1 + wide) / 2; aa = c.px * 1.5; L.put(1, back * cov(d - H * .078, aa)); L.put(2, back * cov(d, aa)); return d


def mark(c, L, on, u, v, H, k=3): L.put(k, on * cov(bolt().sdf(u / H, v / H) * H, c.px * 1.6))


def sew(c, h, hem=.018, cuff=0.0):
    """Flat-locked side seams with two rows of stitches, set-in sleeves, double hem, tidy collar."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); dj = np.abs(c.j - 15); k = c.i; kmax = c.i[slv].max(); e = (kmax - k) * (sa[slv].max() - sa[slv].min()) / max(kmax, 1); hm = c.i * c.hemstep * s - hem
    h = h + body * seam(dj * .0155 * s, z + x, w=.0009, depth=.0004, off=.0026, row=2) * (dj < 2) + body * (seam(hm, x + y, w=.0008, depth=.00035, off=.0022, row=2, both=False) + .0004 * step(.0005, -.0005, hm)) * (c.i < 4)
    h = h + slv * seam(k * .0135 * s, c.j * .012, w=.0009, depth=.0004, off=.0026, row=2) * (k < 3) + slv * seam(np.abs(((c.j - c.jseam + 13) % 26) - 13) * .010, sa, row=0)
    h = h + (slv * seam(e - .020, c.j * .010, w=.0008, depth=.00035, off=.0022, row=2, both=False) * (e < .05) if not cuff else slv * (step(cuff + .001, cuff - .001, e) * ribs(c.j, 26 / 72, .0005) + seam(e - cuff, c.j * .009, w=.0008, depth=.0004, row=1)))
    return h + col * ribs(c.j, 30 / 78, .00045) * step(.02, .3, c.i - c.itop) + (col | body) * seam((c.i - c.itop) * .0075 * s, c.j * .008, row=1, both=False) * (np.abs(c.i - c.itop) < 1.5), e


def crease(x, y, x0, y0, x1, y1, w, am, tail=1.35):
    """One tension fold: a ridge along the line from 0 to 1 that swells quickly and dies out slowly, steep on one side."""
    dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy; t = ((x - x0) * dx + (y - y0) * dy) / L2; d = ((x - x0) * dy - (y - y0) * dx) / math.sqrt(L2); d = d + w * .9 * np.sin(np.clip(t, 0, 1) * 2.4 + x0 * 40); q = d / (w * (1 + .5 * np.clip(t, 0, 1))); q = np.where(q > 0, q * 1.45, q * .80); return am * np.exp(-q * q) * np.clip(np.sin(math.pi * np.clip(t, 0, 1) ** (1 / tail)), 0, 1) ** .8


def drape(c, amp=1.0):
    """The few folds a loose race jersey shows on a rider who leans forward: from the armpits towards the hips, and flat ones that stack in the small of the back."""
    s = c.s; t, zz = around(c), c.z; body = c.is_('front', 'back'); h = np.zeros(c.n); g = np.random.default_rng(len(c.name) * 7 + 3)
    for sd in (1, -1):
        o = (c.sg == sd); q = np.zeros(c.n)
        for a in ((.165, .335, .085, .150, .011, .0026), (.185, .300, .120, .075, .012, .0024), (.200, .260, .150, .020, .011, .0020), (.265, .330, .400, .205, .012, .0024), (.255, .285, .370, .120, .012, .0024), (.250, .230, .330, .045, .011, .0020), (.075, .115, -.005, .085, .009, .0016), (.100, .070, .010, .035, .009, .0014)):
            j = g.normal(0, .007, 4); q = q + crease(t, zz, a[0] + j[0], a[1] + j[1], a[2] + j[2], a[3] + j[3], a[4], a[5])
        h = h + o * q
    return h * body * amp * 1.9 * s


def knit(c, mesh, plain=1.0, ink=0.0):
    """Air mesh where `mesh` is 1, elsewhere a fine smooth knit; printed areas are flatter."""
    u, v = c.u, c.v; dm, _ = dimples(u, v, .0052, .00115, .00034); return dm * mesh * (1 - .7 * ink) + .00006 * np.sin(TAU * (u + v) / .0027) * np.sin(TAU * (u - v) / .0027) * (1 - mesh) * plain * (1 - .6 * ink)


def finish_top(c, L, h, slv):
    ink = np.clip(L.w[:, 2] + L.w[:, 3], 0, 1); dark = np.clip(L.w[:, 1], 0, 1); mesh = np.clip(dark, 0, 1) * (1 - c.is_('collar')); return L, h + knit(c, mesh, 1, ink), .82 - .20 * ink - .04 * (1 - mesh)


def factory(c):
    """Kaan: one large field over back, chest and upper arms; a dark yoke that comes down to a point between the shoulder blades with one line along it, dark flanks, dark forearms cut off at a slant below the elbow."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); L = Layers(c.n); aa = c.px * 1.6; au = aa / s; t, zz = around(c), c.z
    yk = soft(t, zz, [(-.30, .160), (.0, .268), (.110, .352), (.175, .420), (.300, .432), (.385, .385), (.470, .318), (.60, .220), (.60, .80), (-.30, .80)], 1); fl = soft(t, zz, [(.232, .330), (.216, .200), (.206, .060), (.178, -.060), (.148, -.260), (.345, -.260), (.312, -.060), (.286, .060), (.272, .200), (.262, .330), (.247, .372)])
    L.put(1, body * cov(np.minimum(yk, fl), au)); L.put(2, body * band(yk, .0100, .0190, au) * cov(-(fl - .012), au)); figure(c, L, back, y, z)
    cut = sa / s - (.372 - .042 * np.sin(an - .4)); L.put(1, slv * cov(-cut, au)); L.put(2, slv * band(-cut, .0095, .0180, au)); L.put(1, slv * cov(sa / s - (.050 + .022 * np.sin(an)), au)); h, e = sew(c, np.zeros(c.n), cuff=c.b_cuff); L.put(1, slv * cov(e - c.b_cuff, aa)); L.put(1, col * 1.0)
    mark(c, L, back, -y, z - .440 * s, .0125 * s); mark(c, L, front, y - .070 * s, z - .300 * s, .0140 * s); return finish_top(c, L, h + drape(c), slv)


def wind_jersey(c):
    """Defne: one bright field that narrows at the waist; dark flanks sweep from the armpits round to the back of the hem, each with one line along it; dark collar yoke and cuffs."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); L = Layers(c.n); aa = c.px * 1.6; au = aa / s; t, zz = around(c), c.z
    fl = np.minimum(soft(t, zz, [(.250, .400), (.196, .290), (.158, .190), (.142, .110), (.148, .020), (.176, -.090), (.196, -.260), (.300, -.260)]), soft(t, zz, [(.250, .400), (.300, -.260), (.352, -.260), (.340, -.060), (.322, .060), (.312, .170), (.290, .300)])); L.put(1, body * cov(fl, au)); L.put(2, back * band(fl, .0090, .0090 + .0095 * step(-.10, .06, zz) * step(.33, .22, zz), au) * (t < .235) * (zz < .33) * (zz > -.10))
    yk = np.interp(t, [0, .10, .22, .36, .50], [.418, .428, .452, .428, .400]) - zz; L.put(1, body * cov(yk, au)); figure(c, L, back, y, z, H=.128, wide=1.06)
    h, e = sew(c, np.zeros(c.n)); L.put(1, slv * cov(e / s - .030, au)); L.put(1, col * 1.0); mark(c, L, back, -y, z - .456 * s, .0115 * s); mark(c, L, front, y - .066 * s, z - .350 * s, .0135 * s); return finish_top(c, L, h + drape(c, .9), slv)


def park(c):
    """Deniz: dark raglan shoulders and sleeves, one broad band round the ribs with a narrow dark one below it."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); L = Layers(c.n); aa = c.px * 1.6; au = aa / s; t, zz = around(c), c.z
    rg = np.interp(t, [0, .06, .115, .19, .30, .385, .43, .50], [.520, .470, .400, .300, .300, .390, .450, .500]) - zz; L.put(1, body * cov(rg * .72, au)); L.put(1, slv * 1.0); L.put(2, body * band(zz, .200, .246, au)); L.put(1, body * band(zz, .174, .188, au)); figure(c, L, back, y, z, foot=-.036, H=.140)
    h, e = sew(c, np.zeros(c.n)); L.put(2, slv * band(e / s, .030, .046, au)); L.put(1, col * 1.0); mark(c, L, back, -y, z - .452 * s, .0115 * s); mark(c, L, front, y - .066 * s, z - .280 * s, .0135 * s); return finish_top(c, L, h + drape(c, 1.15), slv)


# ---- trousers -----------------------------------------------------------------------------------------------------------------------
def race_pants(c):
    """Stretch race trousers: dark ribbed yoke at the back, dark inner leg that runs through the hollow of the knee, one line down the thigh, zip pocket, vents, narrow cuff."""
    s, leg, bk, sl, an, ra, av, fr, iv, L1, L2, y, z, e = frame_p(c); L = Layers(c.n); aa = c.px * 1.8; au = aa / s; b = c.b; J = b.J; n = c.n; h = np.zeros(n); kn = (sl - L1) / s; t = sl / s; q = np.clip(ra, .035, .10) / s; ai = np.abs(an); who = c.name
    # inner panel: between its edges on the front and on the back of the leg; behind the knee it takes the whole hollow
    eb = np.interp(t, [0, .10, .24, .33, .38, .43, .49, .56, .70, .90], [2.35, 2.25, 2.20, 1.80, 1.25, 1.15, 1.45, 2.00, 2.25, 2.35]); ef = np.interp(t, [0, .12, .30, .42, .55, .90], [2.45, 2.50, 2.62, 2.66, 2.55, 2.45]); inn = np.where(an < 0, eb, ef) - ai; inn = inn * q; L.put(1, leg * cov(inn * .9, au))
    yk = c.z - np.interp(np.abs(c.y), [0, .05, .16], [-.020, -.010, .012]); L.put(1, bk * cov(-yk, au))
    # one line on the thigh, cut off at a slant above the knee guard; one short echo on the calf, where the camera behind sees it
    v = av / s; side = {'kaan': .000, 'defne': -.012, 'deniz': .006}.get(who, 0); d = np.abs(v - side - .030 * step(.02, .34, t)) - {'kaan': .0060, 'defne': .0045, 'deniz': .0110}.get(who, .006); d = np.maximum(d, np.maximum(t + .5 * v - .315, .035 - t)); L.put(2, leg * cov(d, au))
    d2 = np.maximum(np.abs(v + .022) - {'deniz': .0095}.get(who, .0058), np.maximum(t - .5 * v - .765, .600 - t + .5 * v)); L.put(2, leg * cov(d2, au)); L.put(1, leg * cov(e - .034 * s, aa)); mark(c, L, leg & (np.abs(an - .9) < 1.2), (av - .062 * s), sl - .085 * s, .0125 * s, 3)
    # ---- sewing ----
    from rider_a_native import poly
    ln = lambda dd, al, rows=1: seam(dd, al, w=.0009, depth=.0004, off=.0026, row=rows); h += leg * ln(inn * s, sl, 2) * (np.abs(inn) < .015) + bk * ln(yk * s, y, 2) * (np.abs(yk) < .015); f_ = b.leg_front; T_ = J['shinL'] - J['thighL']; Q_ = J['footL'] - J['shinL']; up_ = T_ / np.linalg.norm(T_) + Q_ / np.linalg.norm(Q_); up_ -= f_ * (up_ @ f_); up_ /= np.linalg.norm(up_); P = fold(c.P) - J['shinL']; on = leg & (P @ f_ > -.012)
    cap = poly(P @ np.cross(f_, up_) / s, P @ up_ / s, chaikin2(np.array([(-.034, -.078), (.034, -.078), (.058, -.044), (.058, .024), (.040, .086), (-.040, .086), (-.058, .024), (-.058, -.044)]))); h += on * (ln(cap * s, sl + av, 2) + .0006 * step(.0008, -.0024, cap * s))                       # pre-bent knee: a panel of its own
    rb = np.clip(bk * step(0, .003, yk) + leg * step(.002, -.001, -(-inn)) * 0 + leg * (an < 0) * step(.0, -.003, inn) * step(-.085, -.070, kn) * step(.075, .060, kn), 0, 1); h += rb * ribs(np.where(bk, c.z * s, sl), .0072, .0008)                                                   # stretch ribs in the hollow of the knee and at the back of the waist
    fa = step(.55, .75, fr); r1 = on * fa * (cap > .004) * step(-.150, -.142, kn) * step(-.078, -.086, kn); h += r1 * ribs(sl, .0072, .0008) + on * fa * (ln((kn + .150) * s, av) + ln((kn + .074) * s, av)) * (cap > .002)
    zp = np.maximum(np.abs(av - .058 * s + (sl - .19 * s) * .12) - .0032, np.abs(sl - .195 * s) - .062 * s); zo = leg & (np.abs(an) < 1.5); h += zo * (-.0008 * step(.0005, -.0005, zp) + .0006 * step(.0005, -.0005, zp + .0020) * np.sign(np.sin(sl * 6283 / 2.8)) + .0005 * np.exp(-((zp - .0030) / .0012) ** 2)); L.put(1, zo * cov(zp, aa))      # zip
    ve = soft(t, v, [(.105, -.050), (.235, -.040), (.255, -.062), (.120, -.082)]); p_ = .0072; i_, j_ = np.round(sl / p_), np.round((av + .5 * p_ * (np.round(sl / p_) % 2)) / p_); ho = np.hypot(sl - i_ * p_, (av + .5 * p_ * (i_ % 2)) - j_ * p_) - .0016; ho = np.maximum(ho, (ve + .003) * s); vo = leg & (an < 0) & (ai < 2.2); h += -.0006 * vo * step(.0004, -.0005, ho); L.put(1, vo * .9 * cov(ho, aa))        # laser-cut vents
    h += leg * (step(.034 * s + .001, .034 * s - .001, e) * ribs(c.j, 36 / 84, .0004) + ln(e - .034 * s, c.j * .007) * (e < .06))
    # ---- folds: in the crook of the hip, stacked above and below the hollow of the knee, a few drawn out along the calf ----
    g = np.random.default_rng(17)
    for sd in (1, -1):
        o = leg & (c.sg == sd); w = np.zeros(n)
        for a in ((-.095, -.95, -.030, .10, .010, .0022), (-.062, -.70, -.105, .35, .010, .0022), (.060, -.85, .025, .20, .010, .0022), (.095, -.75, .140, .40, .011, .0022), (.150, -.60, .265, .30, .012, .0018), (-.150, -.60, -.240, .45, .013, .0020), (-.120, 1.30, -.260, .55, .014, .0014)):
            j = g.normal(0, .010, 2); w = w + crease(kn, (an + math.pi / 2) * q, a[0] + j[0], (a[1] + .9) * .07 - .03, a[2] + j[1], a[3] * .10 + .02, a[4], a[5])
        for a in ((.030, .020, .115, .100, .012, .0022), (.050, .090, .130, .010, .012, .0018)): w = w + crease(t, (an - math.pi / 2) * q, a[0], a[1] - .04, a[2], a[3] - .04, a[4], a[5]) * step(-.2, .3, fr)
        h += o * w * s
    ink = np.clip(L.w[:, 2] + L.w[:, 3], 0, 1); u, vv = c.u, c.v; tp_ = max(.0040, 4 * c.px); tw = np.sin(TAU * (u + vv) / tp_); h += .00009 * tw * (1 - rb) * (1 - .6 * ink); return L, h, .80 - .12 * ink + .06 * rb + .025 * tw * (1 - rb)


# ---- shoes --------------------------------------------------------------------------------------------------------------------------
def ride_shoes(S, G):
    """Flat-pedal shoe: plain upper in the main colour, one dark moulded guard round toe, sides and heel, dark tongue, laces and strap; the accent only on the heel loop and the bolt."""
    P, at = G.P, G.at; n = len(P); L = Layers(n); aa = at.px * 2; x, y, z = P.T; h = np.zeros(n); ay = np.abs(y); tong, lace = G.on('tongue'), G.on('laces'); up = ~lace & ~tong; ov = ev(S.overlay, P); top = S.topline(x) - z; ey = ev(S.eyelets, P); lz = ev(S.lace_zone, P)
    L.put(1, up * cov(ov, aa)); L.put(1, up * cov(top - .0100, aa) * step(.112, .108, x)); L.put(1, tong * 1.0); L.put(1, lace * 1.0); L.put(1, up * cov(ey - .0036, aa)); L.put(1, up * (lz < .0165) * step(.222, .218, x) * (z > .06)); tab = np.maximum(np.maximum(ay - .0085, .092 - z), x - .030); L.put(2, up * cov(tab, aa))
    H = .0075; L.put(2, up * (y > .02) * cov(bolt().sdf(-(x - .122) / H, (z - .066) / H) * H, aa))
    line = lambda d, w=.0006: seam(d, x + y + z, w=w, depth=.0002, off=0, stitch=.0024, row=1); h += up * (line(ov - .0026) * (ov > .0004) * (ov < .01) + line(top - .0100) * (x < .11) + line(lz - .0305) * (z > .062) * (x < .21) * (x > .10))
    side = up & (ov > .006) & (ay > .012); dm, _ = dimples(x + .3 * z, np.where(np.abs(G.Nh[:, 2]) > .6, y, z), .0050, .0011, .00045); zone = side & (((x > .150) & (x < .222) & (lz > .034)) | ((x > .062) & (x < .094) & (z > .060) & (top > .016))); h += zone * dm
    h += lace * .00016 * np.sin(TAU * (y + (x + z) * .6) / .0022) + (up & (ov > 0) & ~zone) * .00005 * noise2(x + z, y + z, .0030) + (up & (ov < 0)) * .00004 * noise2(x + z, y + z, .0019); return L, h, np.where(lace | tong, .88, np.where(up & (ov < 0), .66, np.where(up & (ey < .0036), .45, .74)))
