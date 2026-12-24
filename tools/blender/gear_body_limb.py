"""Knee guards on the whole leg, moulded with gear_body_relief.py: 'hafif' = knitted sleeve with a soft jointed pad, 'sert' = hard cup over a short shin plate, 'uzun' = hard cup and long shin plate.
Half a sleeve is modelled (u = 0 in front ... E behind, mm; v = 0 at the knee joint, up to the thigh), the other half is its mirror image; right and left leg share triangles and picture."""
from gear_body_vest import *

E = 240.0; TURN = ('turn', E / 180); ALLQ = (slice(0, None), slice(0, None))


def sleeve(v0, v1, k=0, h=2.6, code=('s', 1.3), rough=.90, pitch=2.0):
    """A knitted tube from v0 to v1 with rims that turn under."""
    k = k or K * 1.16; w, hh = (int(math.ceil(x / 16)) * 16 for x in ((v1 - v0 + 26) * k + 16, (E + 3) * k)); S = Sheet(w, hh); r = Relief(S, TURN, (-1, E + 1.5, v0 - 13, v1 + 13), (0, 0), k, 1, 1, 'legR'); n = 15; u = np.linspace(0, E, n + 1); m = int(round((v1 - v0) / 18)); v = np.linspace(v0, v1, m + 1)
    dom = np.vstack([np.c_[u, np.full(n + 1, float(v0))], np.c_[np.full(m - 1, E), v[1:-1]], np.c_[u[::-1], np.full(n + 1, float(v1))]]); r.body(np.array([(-E - 90, v0), (E + 90, v0), (E + 90, v1), (-E - 90, v1)], float), dom, h, 2.2, rough, code, under=(-12.0, 11.0)); r.seam_u = E; r.knit(ALLQ, np.clip(-r.dist / 2, 0, 1), pitch, .16, rough); r.ends = (v0, v1); return S, r


def cuff(r, a, b, code=1, mm=.9, pitch=3.0):
    """Ribbed end of the sleeve."""
    s = ((r.V > a) & (r.V < b)).astype(np.float32); s = ndi.gaussian_filter(s, .35 / r.px); r.H += mm * s; r.E -= mm * s; r.paint(s, code, .88); r.ribs(ALLQ, s, r.U, pitch, .75)
    for v in (a, b):
        if min(abs(v - x) for x in r.ends) > 3: r.groove(np.array([(-20, v), (E + 20, v)], float), 1.4, -.7)


def grip(r, v, w=9.0, code=2):
    """Silicone band: glossy little lozenges in two staggered rows on a smooth strip."""
    s = np.clip((w / 2 - np.abs(r.V - v)) / .5, 0, 1); r.H += .5 * s; r.E -= .5 * s; r.paint(s, 0, .55); p = 6.0
    for j, dv in ((0, -w * .2), (.5, w * .2)): x = np.abs(((r.U / p + j) % 1) - .5) * p; d = x / 2.3 + np.abs(r.V - v - dv) / (w * .20) - 1; z = np.clip(-d * 2.4, 0, 1); r.H += .7 * z; r.E -= .7 * z; r.paint(np.clip(.5 - d * 6, 0, 1) * s, code, .28)


def meshy(r, P, code=1, pitch=3.2, a=.9):
    """Airy window bound by a flat seam."""
    q = r.win(P, 4); d = r.sd(P, q=q); c = np.clip(-d / .8, 0, 1); r.net(q, c * a, code, .85, .9, pitch); s = np.clip(1.4 - np.abs(d), 0, 1); r.H[q] += .8 * s; r.E[q] -= .8 * s; r.paint(np.clip(1.6 - np.abs(d), 0, 1), 1, .8, q); r.stitch(off(P, 3.2), code=None, step=3.4)


def band_(r, v, w=24, u0=44.0, t=70.0, code='k', stripe=(7.5, 2.0, 2), tab=True, mm=1.7):
    """Elastic strap that runs round behind the leg; a hook tab closes it on both sides."""
    r.webbing([(u0, v), (120, v), (E + 14, v)], w, mm, 0, code=code, soft=2.5, stripe=stripe, hmax=17, pitch=2.4)
    if tab:
        P = poly([(t, v - w / 2 - 2, 4), (t + 40, v - w / 2 - 1, 7), (t + 46, v, 7), (t + 40, v + w / 2 + 1, 7), (t, v + w / 2 + 2, 4)], 4); r.plate(P, lambda u, vv: r.top + 2.3 + 0 * u, 1.4, 1.2, 4.0, 1, .72, round_=True, turn=30, hmax=22); r.stitch(off(P, -3), code=2, step=3.4); r.step(off(poly([(t + 30, v - 5, 2), (t + 39, v - 5, 4), (t + 39, v + 5, 4), (t + 30, v + 5, 2)], 2), 0), .8, .8, 2, .40)


def joint(cups, span=66.0):
    """Skin weights of a sleeve: like the cloth, but hard plates stay stiff. cups: [(outline, bone or 'knee', mm of soft transition)]"""
    def make(sd):
        def w(q):
            q = np.asarray(q, float); W = shell('leg' + sd, 'kaan').weights(q, TURN, span, 'sleeve'); a = np.c_[np.abs(q[:, 0]), q[:, 1]]
            for P, b, m in cups: d = poly_dist(P, a) * np.where(inside(P, a), -1, 1); x = (1 - sstep(1.0, m, d))[:, None]; G = np.zeros(len(BONES)); G[BI[b + sd]] = 1; W = W * (1 - x) + G * x
            return W
        return w
    return make


FLAT, SNUG = .72, 3.5                                                           # share of the modelled height that is left above the knitted sleeve; how much tighter both rims are (mm)


def snug(ends):
    """Both ends of the sleeve hug the leg: they are narrower than the rest of it."""
    a, b = ends; return lambda who, q: -SNUG * np.maximum(sstep(a + 30, a + 6, q[:, 1]), sstep(b - 30, b - 6, q[:, 1]))


def pair(name, S, r, weights, **k):
    r.use(.22); r.mesh(edge=None, wall=lambda p: p[0] > E - .5, **k); r.bake(None, name=name); its = {}
    for d in 'RL': I = Item(None); I.name = f'{name}_{d}'; r.place(I, places=[('leg' + d, TURN, 1, 0, 0, weights(d))]); its[f'{name}_{d}'] = (I, 'Knee'); [(setattr(p, 'H', np.where(p.H > 4, 4 + (p.H - 4) * FLAT, p.H)), setattr(p, 'fit', snug(r.ends))) for p in I.parts]
    print('  ', name, r.tris, 'triangles', flush=True); return S, its


def hafif():
    """Knitted sleeve, soft pad of lapping segments with a moulded cap, airy window behind the knee, one strap."""
    S, r = sleeve(-152, 120); r.top = 5.0; cuff(r, 96, 121); cuff(r, -153, -130); grip(r, 88.5)
    meshy(r, P0([(150, 58, 14), (E + 40, 58, 0), (E + 40, -92, 0), (158, -92, 14), (138, -20, 40)]), 1)
    for v in (40, 8, -24, -56): p = P0([(80 - abs(v + 8) * .10, v - 12, 6), (108 - abs(v + 8) * .12, v - 12, 7), (112 - abs(v + 8) * .12, v, 7), (108 - abs(v + 8) * .12, v + 12, 7), (80 - abs(v + 8) * .10, v + 12, 6)]); r.plate(p, 7.0, 3.2, 3.0, 4.0, 1, .86, round_=True, turn=30, wear=0)
    base = half([(0, 78, 40), (40, 70, 28), (62, 30, 34), (62, -26, 36), (50, -84, 30), (30, -118, 22), (0, -126, 40)]); r.plate(base, lambda u, v: 10.0 - 2.4 * (u / 62) ** 2, 5.0, 4.6, 4.0, 's', .88, round_=True, wear=0, turn=22); r.stitch(off(base, -5.5), code=2, step=3.8)
    seg = [([(0, -88, 6), (24, -84, 7), (34, -92, 8), (24, -112, 9), (0, -117, 14)], 12.5), ([(0, -62, 6), (32, -57, 8), (43, -66, 9), (36, -90, 9), (0, -96, 14)], 13.2), ([(0, -36, 6), (38, -31, 9), (50, -42, 10), (44, -66, 10), (0, -72, 14)], 14.0), ([(0, 72, 26), (32, 66, 14), (48, 44, 12), (42, 30, 9), (0, 38, 10)], 13.4)]
    for P, h in seg: P = half(P); r.plate(P, lambda u, v, h=h: h - 2.6 * (u / 50) ** 2, 1.8, 1.6, 5.0, 0, .66, turn=22); r.groove(off(P, -4.2), 1.1, -.4, True)
    cap = half([(0, 48, 20), (30, 42, 16), (50, 18, 18), (50, -12, 18), (34, -40, 14), (0, -47, 18)]); top = lambda u, v: 17.2 - 3.4 * (u / 50) ** 2 - .9 * ((v - 2) / 46) ** 2; f = framed(r, cap, top, 7.0, 1.3, 1, .46, 2.2, 2)
    for sg in (0,): slats(r, [(9, 32), (27, 28), (40, 14), (40, -9), (28, -28), (9, -33)], 8.0, -30, 'k', 13.5, 6.4, .42, 1.0, 1.8, least=9)
    r.emblem(MARK, (0, 2), 9.5, .7); band_(r, 66, 24, 40, 84); return pair('knee_hafif', S, r, joint([]), tol=.45, size=30)


def cup(r, dv=0.0):
    """Hard knee cup: dome with a sunk vented field, a glossy keel."""
    P = half([(0, 78, 30), (34, 72, 24), (56, 40, 26), (60, 2, 26), (50, -34, 20), (30, -50, 16), (0, -55, 22)]); top = lambda u, v: 21.5 - 6.0 * (u / 60) ** 2 - 3.0 * ((v - 10) / 62) ** 2; framed(r, P, top, 8.5, 1.6, 0, .50, 2.4, 2); slats(r, [(12, 60), (30, 55), (45, 34), (48, 4), (39, -24), (26, -36), (12, -40)], 7.0, -40, 2, 16.5, 8.6, .50, .62, 2.2, least=12)
    k = half([(0, 63, 4), (6, 62, 4), (9, 30, 20), (8, -24, 14), (4, -42, 4), (0, -43, 3)]); r.plate(k, lambda u, v: top(u, v) + 2.0 - .14 * u, 1.2, 1.0, 5.0, 1, GLOSS, turn=26); r.emblem(MARK, (0, 34), 6.6, .6); return P


def shin(r, y1, y0, w1, w0, n=0):
    """Shin plate below the cup with a keel and vents."""
    P = half([(0, y1, 10), (w1 * .7, y1 + 2, 14), (w1, y1 - 12, 14), (w0, y0 + 22, 18), (w0 * .55, y0 + 3, 14), (0, y0, 16)]); top = lambda u, v: 15.5 - 4.6 * (u / w1) ** 2 + 2.0 * sstep(y0 + 60, y0, v) * 0; framed(r, P, top, 7.5, 1.5, 0, .50, 2.2, 2); a, b = w1 - 14, w0 - 13; slats(r, [(11, y1 - 26), (a, y1 - 24), (b, y0 + 24), (b * .7, y0 + 16), (11, y0 + 15)], 6.0, y0 - 6, 2, 16.5, 8.6, .50, .62, 2.2, least=12)
    k = half([(0, y1 - 22, 4), (7, y1 - 23, 5), (6, y0 + 20, 14), (3, y0 + 9, 3), (0, y0 + 8, 2)]); r.plate(k, lambda u, v: top(u, v) + 1.8 - .14 * u, 1.2, 1.0, 5.0, 1, GLOSS, turn=26); return P


def sert():
    """Hard cup that laps over a short shin plate, side pads, two straps."""
    S, r = sleeve(-158, 120); r.top = 5.2; cuff(r, 100, 121); cuff(r, -159, -138); meshy(r, P0([(150, 52, 14), (E + 40, 52, 0), (E + 40, -84, 0), (158, -84, 14), (138, -16, 40)]), 1)
    base = half([(0, 88, 40), (44, 80, 30), (72, 40, 34), (74, -20, 36), (64, -90, 30), (42, -132, 24), (0, -138, 40)]); r.plate(base, lambda u, v: 9.6 - 2.6 * (u / 72) ** 2, 5.0, 4.6, 4.0, 's', .88, round_=True, wear=0, turn=22); r.stitch(off(base, -5.5), code=None, step=3.8)
    for v in (36, 4, -28): p = P0([(86, v - 13, 6), (112, v - 12, 8), (116, v, 8), (112, v + 12, 8), (86, v + 13, 6)]); r.plate(p, 8.0, 3.4, 3.2, 4.0, 1, .86, round_=True, turn=30, wear=0)
    band_(r, 78, 26, 44, 88); band_(r, -108, 26, 40, 84); s = shin(r, -34, -130, 48, 34); c = cup(r)
    for x in ((50.5, -14),): r.screw(x, 3.4)
    return pair('knee_sert', S, r, joint([(s, 'shin', 22.0), (c, 'knee', 20.0)]), tol=.45, size=30)


def uzun():
    """Knee and shin: hard cup, long shin plate down to the ankle, three straps."""
    S, r = sleeve(-340, 120, K * 1.06); r.top = 5.2; cuff(r, 100, 121); cuff(r, -341, -322); meshy(r, P0([(150, 52, 14), (E + 40, 52, 0), (E + 40, -84, 0), (158, -84, 14), (138, -16, 40)]), 1)
    base = half([(0, 88, 40), (44, 80, 30), (72, 40, 34), (74, -20, 36), (70, -110, 60), (60, -240, 40), (40, -312, 26), (0, -318, 40)]); r.plate(base, lambda u, v: 9.6 - 2.6 * (u / 72) ** 2, 5.0, 4.6, 4.0, 's', .88, round_=True, wear=0, turn=22); r.stitch(off(base, -5.5), code=None, step=3.8)
    for v in (36, 4, -28): p = P0([(86, v - 13, 6), (112, v - 12, 8), (116, v, 8), (112, v + 12, 8), (86, v + 13, 6)]); r.plate(p, 8.0, 3.4, 3.2, 4.0, 1, .86, round_=True, turn=30, wear=0)
    band_(r, 78, 26, 44, 88); band_(r, -118, 26, 44, 88); band_(r, -272, 26, 40, 88); s = shin(r, -34, -310, 52, 34); c = cup(r); r.screw((50.5, -14), 3.4)
    return pair('knee_uzun', S, r, joint([(s, 'shin', 22.0), (c, 'knee', 20.0)]), tol=.5, size=34)


ALL = dict(knee_hafif=hafif, knee_sert=sert, knee_uzun=uzun)
