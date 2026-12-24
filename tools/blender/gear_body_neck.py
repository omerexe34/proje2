"""Neck brace and hip pack, moulded with gear_body_relief.py: a carbon ring on a foam collar with struts in front and behind; a pouch on a wide belt with a bottle in its holder."""
from gear_body_vest import *


def tube(S, at, k, side, u1, v0, v1, sh='torso', pad_v=13, **o):
    """Relief of half a closed tube (u = 0 .. u1, its mirror image closes it)."""
    r = Relief(S, side, (-1, u1 + 1.5, v0 - pad_v, v1 + pad_v), at, k, 1, 1, sh, True, **o); r.seam_u = float(u1); return r


def dom_(u1, lo, hi, n, m=2):
    """Domain of half a tube between two border lines lo(u), hi(u)."""
    u = np.linspace(0, u1, n + 1); t = np.linspace(0, 1, m + 1)[1:-1]; return np.vstack([np.c_[u, lo(u)], np.c_[np.full(len(t), float(u1)), lo(u1) + (hi(u1) - lo(u1)) * t], np.c_[u[::-1], hi(u[::-1])]])


def wide(u1, lo, hi, n=80):
    """The same band running on beyond both seams (for distances to its border)."""
    u = np.linspace(-.25 * u1, 1.25 * u1, n); w = np.where(np.abs(u) > u1, 2 * u1 - np.abs(u), np.abs(u)); return np.vstack([np.c_[u, lo(w)], np.c_[u[::-1], hi(w[::-1])]])


def carbon(r, q, a, pitch=4.2, rough=.26):
    """Twill of carbon fibre under clear varnish."""
    x, y = r.U[q] / pitch, r.V[q] / pitch; i, j = np.floor(x), np.floor(y); up = ((i + j) % 4) < 2; f = np.where(up, x - i, y - j); t = np.sin(math.pi * np.clip(f, 0, 1)); r.paint(a, 'k', rough, q); r.A[q] += a * np.where(up, .05 + .10 * t, .015 + .05 * t); z = a * .10 * t; r.H[q] += z; r.E[q] -= z; r.R[q] += a * np.where(up, .05, 0)


# ---------------------------------------------------------------------------------------------------------------- neck brace
def neck():
    """Ring of carbon on a soft collar, hinged struts on chest and back. neck_karbon_over: the same, lifted onto a chest protector."""
    k = K; c = 330 / 180; E = 330; S = Sheet(int(math.ceil(352 * k / 16)) * 16, int(math.ceil(178 * k / 16)) * 16); vc = lambda u: 493 + 34 * np.abs(np.sin(np.radians(np.clip(np.abs(u) / c, 0, 180)))) ** 1.3 + 13 * np.abs(u) / E; wd = lambda u: 1 - .14 * np.sin(np.radians(np.clip(np.abs(u) / c, 0, 180)))
    r = Relief(S, ('turn', c), (-1, E + 1.5, 456, 568), (0, 0), k, 1, 1, 'torso', True, swap=True); r.seam_u = float(E); lo, hi = lambda u: vc(u) - 25 * wd(u), lambda u: vc(u) + 18 * wd(u); D = r.V - vc(r.U).astype(np.float32)
    r.body(wide(E, lo, hi), dom_(E, lo, hi, 22, 4), 10.5, 4.6, .88, 's', under=(-6.0, 9.0)); cover(r, 2.9); r.stitch(np.c_[np.linspace(-8, E + 8, 90), lo(np.clip(np.linspace(-8, E + 8, 90), 0, E)) + 4.0], False, code=None, step=3.6)
    P = wide(E, lambda u: lo(u) + 6.5, lambda u: hi(u) - 4.5); mid = lambda u, v: 24.5 - 9.0 * np.clip(np.abs(v - vc(u) + 4) / 18, 0, 1) ** 2.4; d, q = r.plate(P, mid, 2.0, 1.8, 6.0, 'k', .28, round_=False, hmax=18, turn=20); a = r.cov(d + .4); carbon(r, q, a)
    rim = wide(E, lambda u: lo(u) + 9.0, lambda u: hi(u) - 7.0); r.groove(rim, 2.6, -.45, True, .3, None, 0, .34)                    # coloured inlay all round
    for u0, u1, code in ((104, 226, 0),):                                     # side fields with coloured strokes
        X = np.linspace(u0, u1, 14); F = ccw(round_poly([*[(u, vc(u) - 9.5) for u in X], *[(u, vc(u) + 5.5) for u in X[::-1]]], 3)); r.step(F, -.8, .8, code, .42, True, hmax=20); [r.step(P0([(x, vc(x) - 7.4, .6), (x + 5, vc(x + 5) - 7.4, .6), (x + 9, vc(x + 9) - 2, .6), (x + 5, vc(x + 5) + 3.4, .6), (x, vc(x) + 3.4, .6), (x + 4, vc(x + 4) - 2, .6)], .6), .5, .5, 2, .30) for x in (116, 127, 138, 180, 191, 202)]
    for u in (24, 92, 240, 306): r.screw((u, vc(u) - 3), 3.6)
    r.use(.16); r.mesh(tol=.5, size=30, edge=None, wall=lambda p: p[0] > E - .5); r.bake(None, name='ring')
    # struts: back and front, a soft foot under the long one
    y = 116 * k; foot = half([(0, 388, 16), (32, 388, 16), (34, 336, 18), (0, 328, 20)]); b = Relief(S, 'back', (-1, 58, 322, 396), (0, y), k, 1, 1); b.body(foot, None, 8.0, 4.0, .88, 's', under=(-6.0, 7.0)); cover(b, 2.9); b.tape(4.6, a=.12); b.mesh(tol=.6, size=30); b.bake(None, name='foot')
    st = half([(0, 512, 12), (34, 510, 14), (39, 478, 18), (26, 440, 26), (22, 392, 22), (18, 354, 14), (0, 345, 16)]); hb = lambda u, v: 13.5 - 3 * sstep(480, 380, v) + 8.0 * sstep(470, 505, v); s = Relief(S, 'back', (-1, 48, 338, 520), (76 * k, y), k, 1, 1); s.body(st, None, hb, 1.8, .28, 'k', thin_=6.0); carbon(s, ALLQ_, s.cov(s.dist + .3)); s.groove(off(st, -3.6), 2.6, -.45, True, .3, None, 0, .34)
    s.opening(half([(0, 474, 5), (8, 473, 5), (5.5, 440, 4), (0, 438, 4)]), lambda u, v: hb(u, v) - 5, .6, .8, 3.0, None, 'k'); s.step(half([(0, 428, 6), (13, 427, 6), (11, 368, 7), (0, 360, 6)]), -.8, .8, 0, .40, True); s.emblem(MARK, (0, 412), 7.4, .7); [s.step(half([(0, 372 + 9 * j, .5), (8.6, 379 + 9 * j, .5), (8.8, 383 + 9 * j, .5), (0, 376 + 9 * j, .5)], .5), .5, .5, cc, .34) for j, cc in enumerate((1, 1, 2))]; s.screw((24, 494), 4.4); s.use(.16); s.mesh(tol=.5, size=30); s.bake(None, name='back strut')
    fs = half([(0, 498, 12), (36, 496, 14), (43, 466, 18), (28, 432, 18), (0, 424, 18)]); hf = lambda u, v: 13 + 7 * sstep(468, 494, v); g = Relief(S, 'front', (-1, 52, 416, 506), (260 * k, y), k, 1, 1); g.body(fs, None, hf, 1.8, .28, 'k', thin_=7.0); carbon(g, ALLQ_, g.cov(g.dist + .3)); g.groove(off(fs, -3.6), 2.6, -.45, True, .3, None, 0, .34); fi = half([(0, 484, 6), (22, 482, 6), (27, 464, 8), (17, 444, 8), (0, 439, 6)]); g.step(fi, -.8, .8, 0, .40, True); g.emblem(MARK, (0, 463), 8.4, .7); g.screw((30, 484), 4.0); g.use(.16); g.mesh(tol=.5, size=30); g.bake(None, name='front strut'); its = {}
    for nm, over in (('neck_karbon', 0.0), ('neck_karbon_over', 14.0)):
        I = Item(None); I.name = nm; ab = lambda q: np.abs(q[:, 0]) / c
        for rel, side, rg, ct, lift in ((r, ('turn', c), 0.0, None, lambda q: over * (.55 + .45 * np.maximum(sstep(120, 170, ab(q)), sstep(40, 10, ab(q))))), (b, 'back', .7, None, lambda q: over), (s, 'back', .7, None, lambda q: over), (g, 'front', .7, None, lambda q: over * .9)):
            for p in rel.place(I, rigid=rg, places=[('torso', side, 1, 0, 0, None)]): p.H = p.H + lift(p.Q)
        its[nm] = (I, 'Neck')
    print('   ring', r.tris, 'foot', b.tris, 'struts', s.tris, g.tris); return S, its


ALLQ_ = (slice(0, None), slice(0, None))


# ------------------------------------------------------------------------------------------------------------------ hip pack
class Bottle:
    """A round bottle that stands beside the pouch: u in mm round it (0 = outside), v in mm from its bottom, h outwards. Fixed to the hips."""
    R0 = 31.0

    def __init__(self, r): self.t = shell('torso', r); p, n = self.t.at([(150, -2), (150, 6), (158, -2)], 36.0, 'back'); a = unit(p[1] - p[0]); a = unit(a + np.array([.0, 0, 0]) + .16 * unit(p[2] - p[0])); self.o, self.a = p[0], a; self.n = unit(n[0] - a * (a @ n[0])); self.s = np.cross(a, self.n)

    def at(self, q, h=0.0, side=None): q = np.asarray(q, float); t = q[:, 0] / self.R0; d = np.cos(t)[:, None] * self.n + np.sin(t)[:, None] * self.s; return self.o + self.a * q[:, 1:2] + d * (self.R0 + np.broadcast_to(np.asarray(h, float), (len(q),)))[:, None], d

    def weights(self, q, side=None): return np.repeat(self.t.weights([(110, 52)], 'back'), len(q), 0)


def pack():
    """Pouch of tear-proof cloth with a zipped front pocket and side straps, padded wings, webbing belt, a bottle in an elastic holder."""
    for r_ in RIDERS: _shells['bottle', r_] = Bottle(r_)
    k = K; S = Sheet(int(math.ceil(364 * k / 16)) * 16, int(math.ceil(167 * k / 16)) * 16); I = Item(None); I.name = 'pack_kucuk'; E = 500.0
    belt = Relief(S, ('turn', E / 180), (-1, E + 1.5, 52 - 21, 52 + 21), (0, 0), k * .62, 1, 1, 'torso', True, swap=True); belt.seam_u = E; lo, hi = (lambda u: 0 * np.asarray(u, float) + 35.0), (lambda u: 0 * np.asarray(u, float) + 69.0); belt.body(wide(E, lo, hi), dom_(E, lo, hi, 40, 2), 2.8, .9, .8, 'k', thin_=3.0); belt.weave(ALLQ_, belt.cov(belt.dist), belt.U, belt.V - 52, 34, 3.0, .05, (11.5, 2.2, 2))
    for u in (62, 74): belt.plate(P0([(u - 3.4, 32.5, 1.5), (u + 3.4, 32.5, 1.5), (u + 3.4, 71.5, 1.5), (u - 3.4, 71.5, 1.5)]), 5.6, 1.0, .9, 5, 'k', .5)
    belt.plate(half([(0, 74, 5), (19, 74, 5), (27, 66, 6), (27, 38, 6), (19, 30, 5), (0, 30, 5)]), 9.5, 1.8, 1.6, 6, 'k', .42); belt.opening(half([(0, 67, 3), (12, 67, 3), (12, 37, 3), (0, 37, 3)]), 6.0, .8, .8, 4, None, 'k'); belt.plate(half([(0, 64, 2), (8, 64, 2), (8, 40, 2), (0, 40, 2)]), 8.6, .9, .8, 5, 2, .36); belt.mesh(tol=.96, size=30, edge=None, wall=lambda p: p[0] > E - .5); belt.bake(I, places=[('torso', ('turn', E / 180), 1, 0, 0, None)], name='belt')
    for x in I.parts: x.soft = np.ones(len(x.Q), bool); b_ = np.abs(x.Q[:, 0]) * 180 / E; x.Q[:, 1] += 75 * sstep(106, 42, b_); x.H += 4.0 * sstep(112, 98, b_) + 4.0 * sstep(60, 78, b_) * sstep(112, 98, b_)          # from the small of the back up to the waist in front: lower down the buckle hung between the thighs of a bent rider and the straps ended in his legs
    y0 = 46 * .62 * k + 2; bag = half([(0, 100, 30), (64, 100, 32), (92, 82, 26), (95, 38, 26), (80, 4, 24), (0, -3, 30)]); p = Relief(S, 'back', (-1, 206, -18, 116), (0, y0), k, 1, 1, swap=True); wing = P0([(84, 22, 8), (150, 27, 18), (198, 37, 14), (198, 68, 14), (150, 79, 18), (84, 86, 8)])
    full = half([(0, 104, 24), (70, 104, 30), (98, 86, 12), (150, 79, 20), (199, 68, 14), (199, 37, 14), (150, 27, 20), (100, 24, 12), (84, 0, 22), (0, -7, 30)]); p.body(full, None, 6.6, 3.2, .88, 's', under=(-5.0, 7.0)); cover(p, 3.2); p.tape(5.0, a=.12)
    pil = lambda q_, P, top, w, n=2.6: top * (1 - (1 - np.clip(-p.sd(P, q=q_) / w, 0, 1)) ** n)
    q = p.win(bag, 6); d = p.sd(bag, q=q); H = 6.6 + (40 + 6 * (1 - (p.U[q] / 94) ** 2) - 8 * sstep(58, 100, p.V[q])) * (1 - (1 - np.clip(-d / 30, 0, 1)) ** 2.7); p.H[q] = np.where(d < 0, H, p.H[q]).astype(np.float32); p.E[q] = np.where(d < 0, 0, p.E[q]); p.hide(off(bag, .5)); [p.loop(off(bag, -x), 24, 18, True) for x in (0, 1.6, 4.5, 10, 18, 28)]; a = p.cov(d) * 1.0; p.paint(a, 0, .84, q); p.O[q] += (1 - p.O[q]) * a
    x, y = p.U[q] / 1.6, p.V[q] / 1.6; z = a * .11 * np.where((np.floor(x) + np.floor(y)) % 2 > 0, np.sin(math.pi * (x % 1)), np.sin(math.pi * (y % 1))); p.H[q] += z; p.E[q] -= z                                                                                      # canvas
    zip_ = np.array([(-88, 58), (-60, 78), (-30, 84), (0, 85), (30, 84), (60, 78), (88, 58)], float); q, d, t, s_ = p.along(spline(zip_), 8); m = np.clip((4.4 - d) / .5, 0, 1); p.H[q] += -.9 * m; p.E[q] += .9 * m; p.paint(np.clip(4.6 - d, 0, 1), 'k', .6, q); th = np.clip((1.9 - d) / .3, 0, 1) * np.clip(np.cos(2 * math.pi * t / 2.6) * 2 + .6, 0, 1); p.H[q] += .7 * th; p.E[q] -= .7 * th; p.paint(th, 'm', .38, q); p.O[q] *= 1 - .4 * m * (1 - th)
    poc = half([(0, 62, 14), (54, 61, 16), (66, 42, 18), (55, 14, 16), (0, 9, 18)]); base = lambda u, v: 57.0 + 4.0 * (1 - (u / 66) ** 2); p.plate(poc, base, 7.0, 6.4, 4.0, 1, .84, round_=True, wear=0, turn=20); p.stitch(off(poc, -7.5), code=2, step=3.6); em = half([(0, 50, 9), (30, 49, 9), (36, 36, 9), (28, 22, 9), (0, 19, 9)]); p.plate(em, 62.4, 1.6, 1.3, 5.0, 0, .34, turn=26); p.step(off(em, -3), -.5, .6, None, .28); p.emblem(MARK, (0, 35), 10.5, .8)
    p.use(.12); p.mesh(tol=.6, size=30); p.bake(I, name='pouch')
    L = 152.0; R = Bottle.R0; Eb = math.pi * R; prof = np.array([(-1, -12), (3, -2.6), (8, 0), (58, .6), (60, .2), (64, 0), (104, 0), (112, -3), (119, -9), (121, -10), (122, -8), (133, -8), (136, -9.5), (138, -17), (146, -18), (150, -20), (152, -27)], float); hb = lambda v: np.interp(v, prof[:, 0], prof[:, 1])
    b = Relief(S, 'turn', (-1, Eb + 1.5, -6, 160), (208 * k, y0), k * .92, 1, 1, 'bottle', True); b.seam_u = Eb; b.out = dom_(Eb, lambda u: 0 * np.asarray(u, float), lambda u: 0 * np.asarray(u, float) + 152, 9, 10); b.H[:] = hb(b.V); b.rim = None; b.dist = np.full(b.H.shape, -30, np.float32)
    lvl = lambda v, soft=False: (b.lines.append(np.c_[np.linspace(0, Eb, 10), np.full(10, float(v))]), b.soft.append(bool(soft))); [lvl(v, s) for v, s in ((3, 1), (8, 1), (58, 1), (64, 1), (104, 1), (112, 1), (119, 0), (122, 0), (133, 0), (136, 0), (138, 0), (150, 0))]
    b.paint(np.ones_like(b.H), 3, .40); b.paint(((b.V > 119) & (b.V < 137)).astype(np.float32), 2, .42); b.paint((b.V >= 137).astype(np.float32), 'k', .5); w = ((b.V > 122.5) & (b.V < 132.5)).astype(np.float32); b.ribs(ALLQ_, w, b.U, Eb / 24, .9)
    hold = (b.V < 60).astype(np.float32); b.net(ALLQ_, hold, 's', .9, .9, Eb / 26); e = ((b.V > 52) & (b.V < 63)).astype(np.float32); b.H += .9 * e; b.E -= .9 * e; b.paint(e, 1, .8); b.ribs(ALLQ_, e, b.V, 2.2, .4)
    for v in (76, 82, 88): b.groove(np.array([(-10, v), (Eb + 10, v)], float), 1.8, -.7)
    for x, cc in ((10, 0), (22, 0), (34, 1)): b.step(P0([(x, 93, .8), (x + 7, 93, .8), (x + 13, 103, .8), (x + 6, 103, .8)], .8), .15, .4, cc, .34)
    b.use(.10); b.mesh(tol=.5, size=22, edge=None); b.bake(I, places=[('bottle', 'turn', 1, 0, 0, lambda q: _shells['bottle', 'kaan'].weights(q))], name='bottle'); I.parts[-1].soft = np.ones(len(I.parts[-1].Q), bool); print('   belt', belt.tris, 'pouch', p.tris, 'bottle', b.tris); return S, dict(pack_kucuk=(I, 'Pack'))          # soft: the webbing lies on the shirt as it was fitted and has its weights, pressing would only crumple the hem below it; the bottle stands free beside the pouch; its bottom, which looks down, drew the tail of a shirt on a round seat up to itself and the trousers looked out


from gear_body_base import _shells  # noqa: E402
ALL = dict(neck_karbon=neck, pack_kucuk=pack)
