"""Rider generator A, part 19: the race clothes of Kaan, Defne and Deniz: calm, large colour fields, one clean line, a big number on the lower back (below the
back protector), knitted air mesh, bonded and stitched seams; race trousers with stretch panels, zip pocket and laser-cut vents. Same interface as rider_a_kit.

Colours: c0 = the colour the player picks and always the largest field, c1 = the dark partner (yoke, side and stretch panels), c2 = figure and line, c3 = only the
small bolt. The number is c2 with one broad edge in c1: that is readable in every colourway of src/game/garage.js.
"""
import math
from functools import lru_cache
import numpy as np
from rider_a_kit import *
from rider_a_kit2 import frame, frame_p
from rider_a_sdf import chaikin


def soft(x, y, q, n=2):
    """Signed distance to a polygon with slightly rounded corners."""
    from rider_a_native import poly
    return poly(np.asarray(x, np.float32), np.asarray(y, np.float32), chaikin(np.array(q, float), n))


# figures of the race number: closed outlines with cut corners, height 1 (outline, holes)
FIG = {'0': ([(0, .16), (.16, 0), (.46, 0), (.62, .16), (.62, .84), (.46, 1), (.16, 1), (0, .84)], [[(.205, .25), (.255, .20), (.365, .20), (.415, .25), (.415, .75), (.365, .80), (.255, .80), (.205, .75)]]),
       '1': ([(.13, 0), (.345, 0), (.345, 1), (.17, 1), (0, .87), (0, .66), (.13, .74)], []),
       '3': ([(0, 0), (.46, 0), (.62, .15), (.62, .40), (.535, .51), (.62, .62), (.62, .86), (.46, 1), (0, 1), (0, .80), (.36, .80), (.415, .745), (.415, .665), (.36, .61), (.14, .61), (.14, .41), (.36, .41), (.415, .355), (.415, .255), (.36, .20), (0, .20)], []),
       '4': ([(.335, 0), (.55, 0), (.55, .20), (.67, .20), (.67, .40), (.55, .40), (.55, 1), (.29, 1), (0, .42), (0, .20), (.335, .20)], [[(.335, .40), (.335, .73), (.175, .40)]]),
       '6': ([(.16, 0), (.46, 0), (.62, .16), (.62, .46), (.46, .62), (.205, .62), (.205, .75), (.255, .80), (.60, .80), (.60, 1), (.16, 1), (0, .84), (0, .16)], [[(.205, .25), (.255, .20), (.365, .20), (.415, .25), (.415, .375), (.365, .43), (.205, .43)]]),
       '7': ([(.09, 0), (.32, 0), (.62, .77), (.62, 1), (0, 1), (0, .79), (.38, .79)], [])}


@lru_cache(None)
def digits(t, slant=.12, gap=.175):
    from rider_a_art import Stamp
    x = 0; P, H = [], []
    for c in t: o, h = FIG[c]; f = lambda q: [(a + x + slant * b_, b_) for a, b_ in q]; P.append(f(o)); H += [f(q) for q in h]; x += max(a for a, _ in o) + gap
    return Stamp(P, (0, 0, x - gap, 1.0), 360, H)


def figure(c, L, back, y, z, foot=-.030, H=.132, wide=1.12):
    s = c.s; H = H * s; w = digits(c.number); W = w.width * H * wide; d = w.sdf((-y + W / 2 - .04 * H) / (H * wide), (z - foot * s) / H) * H * (1 + wide) / 2; aa = c.px * 1.2; L.put(1, back * cov(d - H * .072, aa)); L.put(2, back * cov(d, aa)); c.plate = back * step(H * .11, H * .085, d); return d


def mark(c, L, on, u, v, H, k=3): L.put(k, on * cov(bolt().sdf(u / H, v / H) * H, c.px * 1.6))


def sew(c, h, hem=.018, cuff=0.0):
    """Flat-locked side seams with two rows of stitches, set-in sleeves, double hem, tidy collar."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); dj = np.abs(c.j - 15); k = c.i; kmax = c.i[slv].max(); e = (kmax - k) * (sa[slv].max() - sa[slv].min()) / max(kmax, 1); hm = c.i * c.hemstep * s - hem
    h = h + body * seam(dj * .0155 * s, z + x, w=.0009, depth=.0004, off=.0026, row=2) * (dj < 2) + body * (seam(hm, x + y, w=.0008, depth=.00035, off=.0022, row=2, both=False) + .0004 * step(.0005, -.0005, hm)) * (c.i < 4)
    h = h + slv * seam(k * .0135 * s, c.j * .012, w=.0009, depth=.0004, off=.0026, row=2) * (k < 3) + slv * seam(np.abs(((c.j - c.jseam + 13) % 26) - 13) * .010, sa, row=0)
    h = h + (slv * seam(e - .020, c.j * .010, w=.0008, depth=.00035, off=.0022, row=2, both=False) * (e < .05) if not cuff else slv * (step(cuff + .001, cuff - .001, e) * ribs(c.j, 26 / 72, .0005) + seam(e - cuff, c.j * .009, w=.0008, depth=.0004, row=1)))
    return h + col * ribs(c.j, 30 / 78, .00045) * step(.02, .3, c.i - c.itop) + (col | body) * seam((c.i - c.itop) * .0075 * s, c.j * .008, row=1, both=False) * (np.abs(c.i - c.itop) < 1.5), e


def knit(c, mesh, plain=1.0, ink=0.0):
    """Air mesh where `mesh` is 1, elsewhere a fine smooth knit; printed areas are flatter."""
    u, v = c.u, c.v; dm, _ = dimples(u, v, .0052, .00115, .00034); return dm * mesh * (1 - .7 * ink) + .00006 * np.sin(TAU * (u + v) / .0027) * np.sin(TAU * (u - v) / .0027) * (1 - mesh) * plain * (1 - .6 * ink)


def finish_top(c, L, h, slv):
    ink = np.clip(L.w[:, 2] + L.w[:, 3], 0, 1); dark = np.clip(L.w[:, 1], 0, 1); mesh = np.clip(dark, 0, 1) * (1 - c.is_('collar')) * (1 - getattr(c, 'plate', 0)) * (1 - (1 - np.clip(slv, 0, 1)) * step(.265, .300, around(c)) * step(.06, .12, c.z)); return L, h + knit(c, mesh, 1, ink), .94 - .12 * ink - .03 * (1 - mesh)


def factory(c):
    """Kaan: one large field over back, chest and upper arms; a dark yoke that comes down to a point between the shoulder blades with one line along it (it runs up to the ridge of the shoulder: no colour edge crosses the seam of the sleeve), dark flanks that narrow to a stripe and run out over the front of the hip (from behind the hips stay bright), dark forearms that begin at a slant above the elbow, a red stripe down each and a light ring before the cuff."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); L = Layers(c.n); aa = c.px * 1.6; au = aa / s; t, zz = around(c), c.z
    yk = soft(t, zz, [(-.30, .160), (.0, .268), (.058, .312), (.112, .370), (.158, .436), (.200, .505), (.245, .560), (.292, .505), (.345, .436), (.400, .378), (.470, .318), (.60, .220), (.60, .80), (-.30, .80)], 1); fl = soft(t, zz, [(.232, .330), (.220, .240), (.227, .172), (.250, .114), (.277, .062), (.294, .004), (.303, -.060), (.308, -.200), (.350, -.200), (.344, -.050), (.334, .010), (.318, .074), (.300, .132), (.286, .190), (.275, .255), (.262, .330), (.247, .372)])
    L.put(1, body * cov(np.minimum(yk, fl), au)); L.put(2, body * band(yk, .0100, .0190, au) * cov(-(fl - .012), au)); figure(c, L, back, y, z)
    el = float((c.b.J['upperArmL'] - c.b.arm.C[0]) @ c.b.arm.T[0]) + L1; cut = sa / s - (el / s - .062 + .010 * np.cos(an));          # the dark forearm begins above the elbow: from behind the bent arm must not end in a bright round cap
    L.put(1, slv * cov(-cut, au)); L.put(2, slv * band(-cut, .0095, .0180, au)); h, e = sew(c, np.zeros(c.n), cuff=c.b_cuff); L.put(0, slv * cov(np.maximum(np.abs(av) - .0065 * s, np.maximum(.040 * s - cut * s, c.b_cuff + .030 * s - e)), aa)); L.put(1, slv * cov(e - c.b_cuff, aa)); L.put(2, slv * band(e, c.b_cuff + .003, c.b_cuff + .012, aa)); L.put(1, col * 1.0)
    mark(c, L, back, -y, z - .440 * s, .0125 * s); mark(c, L, front, y - .070 * s, z - .300 * s, .0140 * s); return finish_top(c, L, h, slv)


def wind_jersey(c):
    """Defne: one bright garment. From behind the lower back is white from side seam to side seam; a slim dark panel grows out of the armpit and runs out to a point at the very side of the waist, one line of colour follows its
    edge and goes on down to the hem; dark collar yoke, narrow dark hems on the sleeves."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); L = Layers(c.n); aa = c.px * 1.6; au = aa / s; t, zz = around(c), c.z
    fl = soft(t, zz, [(.262, .345), (.254, .260), (.254, .180), (.262, .110), (.276, .050), (.291, -.004), (.303, .050), (.312, .120), (.318, .200), (.318, .280), (.308, .345)]); L.put(1, body * cov(fl, au))
    ln = t - np.interp(zz, [-.20, -.004, .050, .110, .180, .260, .345], [.292, .283, .267, .253, .245, .245, .252]); L.put(2, body * band(ln, -.0038, .0038, au) * step(.330, .270, zz))
    yk = np.interp(t, [0, .10, .22, .36, .50], [.418, .428, .452, .428, .400]) - zz; L.put(1, body * cov(yk, au)); figure(c, L, back, y, z, H=.128, wide=1.06)
    h, e = sew(c, np.zeros(c.n)); L.put(1, slv * cov(e / s - .010, au)); L.put(1, col * 1.0); mark(c, L, back, -y, z - .456 * s, .0115 * s); mark(c, L, front, y - .066 * s, z - .350 * s, .0135 * s); return finish_top(c, L, h, slv)


def park(c):
    """Deniz: raglan shoulders and sleeves of mesh with a bright piping, two lines that echo it over the shoulder blades, an airy panel down the spine, one broad band round the ribs with a narrow one below it."""
    s, x, y, z, body, front, back, col, slv, sa, an, ra, av, L1 = frame(c); L = Layers(c.n); aa = c.px * 1.6; au = aa / s; t, zz = around(c), c.z
    rg = np.interp(t, [0, .06, .115, .19, .30, .385, .43, .50], [.520, .470, .400, .300, .300, .390, .450, .500]) - zz; q = rg * .72; sp = np.abs(y) / s - np.interp(zz, [.24, .34, .46], [.022, .030, .046]); L.put(1, back * (.85 * band(q, .0170, .0265, au) + .60 * band(q, .0350, .0400, au)) * cov(-(sp - .010), au)); L.put(1, .80 * back * cov(sp, au) * step(.246, .256, zz)); L.put(1, body * cov(q, au)); L.put(3, back * band(q, .0005, .0052, au)); L.put(1, slv * 1.0); L.put(2, body * band(zz, .200, .246, au)); L.put(1, body * band(zz, .174, .188, au)); figure(c, L, back, y, z, foot=-.018, H=.136)
    h, e = sew(c, np.zeros(c.n)); h += back * (seam(sp * s, z, w=.0011, depth=.0005, off=.0030, row=2) * (np.abs(sp) < .012) * (zz > .250) * (q > 0) + seam(q * s, z + x, w=.0011, depth=.0006, off=.0030, row=2) * (np.abs(q) < .012)); L.put(2, slv * band(e / s, .030, .046, au)); L.put(1, col * 1.0); mark(c, L, back, -y, z - .452 * s, .0115 * s); mark(c, L, front, y - .066 * s, z - .280 * s, .0135 * s); return finish_top(c, L, h, slv)


# ---- trousers -----------------------------------------------------------------------------------------------------------------------
def race_pants(c):
    """Stretch race trousers: dark ribbed yoke at the back, dark inner leg that runs through the hollow of the knee, one line down the thigh, zip pocket, vents, narrow cuff."""
    s, leg, bk, sl, an, ra, av, fr, iv, L1, L2, y, z, e = frame_p(c); L = Layers(c.n); aa = c.px * 1.8; au = aa / s; b = c.b; J = b.J; n = c.n; h = np.zeros(n); kn = (sl - L1) / s; t = sl / s; q = np.clip(ra, .035, .10) / s; ai = np.abs(an); who = c.name
    # inner panel: between its edges on the front and on the back of the leg; behind the knee it takes the whole hollow
    eb = np.interp(t, [0, .10, .24, .33, .38, .43, .49, .56, .70, .90], [2.35, 2.25, 2.20, 1.80, 1.25, 1.15, 1.45, 2.00, 2.25, 2.35]); ef = np.interp(t, [0, .12, .30, .42, .55, .90], [2.45, 2.50, 2.62, 2.66, 2.55, 2.45]); inn = np.where(an < 0, eb, ef) - ai; inn = inn * q; L.put(1, leg * cov(inn * .9, au))
    yk = c.z - np.interp(np.abs(c.y), [0, .05, .16], [-.020, -.010, .012]); L.put(1, bk * cov(-yk, au))
    # one line on the thigh, cut off at a slant above the knee guard; one short echo on the calf, where the camera behind sees it
    v = av / s; side = {'kaan': .000, 'defne': -.012, 'deniz': .006}.get(who, 0); d = np.abs(v - side - .030 * step(.02, .34, t)) - {'kaan': .0060, 'defne': .0045, 'deniz': .0110}.get(who, .006); d = np.maximum(d, np.maximum(t + .5 * v - .315, .150 + .5 * v - t)); L.put(2, leg * cov(d, au))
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
