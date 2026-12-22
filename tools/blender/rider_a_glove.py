"""Rider generator A, part 19: the race glove. Dark stretch cloth on the upper hand, a neoprene cuff with a pull tab strap, one bright moulded panel that runs over
the knuckles, bright fingers with a raised pad between the joints, a thin black palm with an overlay on the thumb and curved grip bars on the first two fingers.

Everything raised or sewn is one height function of the open, flat hand (`Relief`): it moves the fine mesh, from which the game mesh is fitted in both poses,
and it is baked into the normal map. Rows of the mesh lie in pairs on the big edges, so these keep a real step. Strap and rim of the cuff are `Plate`s: patches laid over the hand by rays.
"""
import math
import numpy as np
from rider_a_art import Layers, band, cov, bolt
from rider_a_hand import Hand
from rider_a_sdf import *
from rider_a_spec import V, nrm

TAU = 2 * math.pi
unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-20)
MM = .001


class RaceHand(Hand):
    """The hand inside a padded glove: fuller fingers than the plain hand, knuckles that stand out in the fist, more rows where the glove has edges."""
    FING = [((.0920, -.0325, .0030), (.0465, .0275, .0245), (.0128, .0129, .0126, .0117), -8.0),
            ((.0965, -.0099, .0055), (.0500, .0310, .0262), (.0129, .0130, .0127, .0119), -2.0),
            ((.0930, .0127, .0042), (.0470, .0290, .0255), (.0127, .0127, .0124, .0116), 5.0),
            ((.0850, .0345, .0020), (.0395, .0235, .0228), (.0120, .0118, .0115, .0108), 13.0)]
    YB, XW = (-.0448, -.0212, .0014, .0236, .0465), (.107, .1125, .1145, .1105, .0990)
    THUMB_R = (.0174, .0148, .0139, .0118)
    ROWS = (-.0480, -.0420, -.0350, -.0270, -.0166, -.0140, -.005, .005, .016, .027, .038, .0455, .0482, .062, .076, .0905); TH = 7
    TIP = ((.0112, .985), (.0068, .93), (.0033, .74), (.0010, .42))
    FIST = [(30, 45, 34), (69, 97, 52), (58, 98, 47), (41, 100, 34)]                             # each phalanx lies against the grip and is pressed flat by some millimetres
    PAIR = (11, 12)                                              # the rows on both sides of the panel's rear edge
    def stops(self, s0, seg, tot): a, b = seg[0], seg[0] + seg[1]; return np.concatenate([np.linspace(s0, a - .0100, 2 if a < .042 else 3), a + np.array([-.0060, -.0021, .0021, .0060]), [a + .0050 + (seg[1] - .0098) * .5], b + np.array([-.0048, 0, .0048]), [tot - q for q, _ in self.TIP]])
    CUFF = (4, 5)                                                # and of the cuff's front edge

    def finger(self, P, f, ang, grow=0.):
        d = super().finger(P, f, ang, grow); p, D, lat = self.chain(f, ang); u = nrm(V(0, 0, 1) + np.cross(D[0], lat)); return smin(d, sphere(P, p[0] + u * .0012 - V(.001, 0, 0), self.FING[f][2][0] * 1.03), .005)

    def template(self):
        """The plain template, then the paired rows are laid on the edges of the glove and the rest evens out round them."""
        from rider_a_mesh import relax
        m = super().template(); r = self.ring; X = m.V; f = lambda P: self.solid(P, self.OPEN, self.THUMB_OPEN); on, to = [], []
        for i, dx in zip(self.PAIR, (-.0011, .0011)):
            for j in range(14): on.append(r[i][j]); to.append((0, dx))
        for i, dx in zip(self.CUFF, (-.0011, .0011)):
            for j in range(30): on.append(r[i][j]); to.append((1, dx))
        on = np.array(on); kind, dx = np.array(to).T
        for _ in range(8):
            Y = X[on]; Y[:, 0] = np.where(kind == 0, panel_x(Y[:, 1]), cuff_x(Y[:, 1])) + dx; g = grad(f, Y, 6e-4); g[:, 0] = 0; Y -= g * np.clip(ev(f, Y) / np.maximum((g * g).sum(1), .1), -.004, .004)[:, None]; X[on] = Y
        fx = np.concatenate([on, self.cuffloop]); m.V = X; relax(m, f, 40, fx, w=.6, project=2, h=6e-4); dig = m.key('dig').astype(int); m.V = self.onto(m.V, dig, self.OPEN, self.THUMB_OPEN, False, 3); return m

    def onto(self, X, dig, ang, thumb, grip, it, clip=.003):
        """Every point onto its own digit, not onto the hand as a whole: neighbouring fingers may touch without growing together."""
        X = X.copy()
        for g in range(6):
            i = np.where(dig == g)[0]; f = lambda P: self.solid(P, ang, thumb, only=g if g < 5 else None, grip=grip)
            for _ in range(it): d = ev(f, X[i]); q = grad(f, X[i], 5e-4); X[i] -= q * np.clip(d / np.maximum((q * q).sum(1), .25), -clip, clip)[:, None]
        return X

    def pose(self, ang, thumb, grip=False, wrap=6):
        """As before, then folded-over places (inside of bent joints) are drawn smooth."""
        X = super().pose(ang, thumb, grip, wrap); m = self.m; Q = m.Q; dig = m.key('dig').astype(int); A = m.adjacency(); f = lambda P: self.solid(P, ang, thumb, grip=grip); from scipy import sparse; A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        for it in range(24):
            n = np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]]); own = np.zeros((len(Q), 3))
            for g in range(6): o = np.array([dig[q].min() for q in Q]) == g; own[o] = grad(lambda P: self.solid(P, ang, thumb, only=g if g < 5 else None), X[Q[o]].mean(1), 1e-3)
            bad = np.einsum('ij,ij->i', unit(n), unit(own)) < .15
            if not bad.any(): break
            v = np.zeros(len(X)); v[Q[bad].ravel()] = 1; v = np.clip(A @ v + v, 0, 1)[:, None]; v[self.cuffloop] = 0; X = X + v * .6 * (A @ X - X)
            if it < 16: X = X * (1 - v) + v * self.onto(X, dig, ang, thumb, grip, 1, .002)
        self.left = int(bad.sum()); return X


def panel_x(y): return .0452 + .0030 * np.exp(-((y - .004) / .030) ** 2) - .06 * (y - .004)      # rear edge of the moulded panel: a slight arch, further back on the outer side
def cuff_x(y): return -.0140 + .05 * y                            # front edge of the neoprene cuff
def lap(c, y): return c + .0150 - .24 * y                          # edge of the cuff's upper layer: runs aslant, further back on the thumb side
def scallop_x(H, y):
    """Front edge of the panel: one bow over the root of every finger, a cusp above every web."""
    yb, xw = np.array(H.YB), np.array(H.XW); w = np.interp(y, yb, xw); i = np.clip(np.searchsorted(yb, y) - 1, 0, 3); t = np.clip((y - yb[i]) / (yb[i + 1] - yb[i]), 0, 1); return w - .0108 + .0052 * np.maximum(1 - (2 * t - 1) ** 2, 0) ** .75


class Where:
    """Where every point of the glove lies, measured on the open flat hand. D: 0-3 fingers, 4 thumb, 5 palm; s: length along a digit, a: angle round it from its back towards
    the little finger, v: metres across its back; bk: back of the hand; e: distance to the nearest sewn edge."""
    def __init__(self, H, P, D, bk, e=None):
        self.H, self.P, self.D, self.bk, self.n = H, P, D, bk, len(P); self.e = np.full(self.n, 1.0) if e is None else e; s, a, r = np.zeros(self.n), np.zeros(self.n), np.full(self.n, .012)
        for i in range(5):
            o = np.where(D == i)[0]
            if not len(o): continue
            X = P[o]
            if i < 4: p, d, lat = H.chain(i, H.OPEN[i]); L = H.FING[i][1]; lats = [lat] * 3
            else: p = H.THUMB_OPEN; d = [nrm(p[k + 1] - p[k]) for k in range(3)]; L = [np.linalg.norm(p[k + 1] - p[k]) for k in range(3)]; lats = [nrm(np.cross(V(-.30, -.35, 1.0), q)) for q in d]
            k = np.where((X - p[1]) @ nrm(d[0] + d[1]) < 0, 0, np.where((X - p[2]) @ nrm(d[1] + d[2]) < 0, 1, 2)); q = X - np.array(p)[k]; dk = np.array(d)[k]; lk = np.array(lats)[k]; uk = np.cross(dk, lk); s[o] = np.concatenate([[0], np.cumsum(L)])[k] + np.einsum('ij,ij->i', q, dk); x, y = np.einsum('ij,ij->i', q, uk), np.einsum('ij,ij->i', q, lk); a[o] = np.arctan2(y, x); r[o] = np.hypot(x, y)
        self.s, self.a, self.v, self.r = s, a, a * r, r


# ---- form ------------------------------------------------------------------------------------------------------------------------
def rbox(x, y, hx, hy, r): qx, qy = np.abs(x) - hx + r, np.abs(y) - hy + r; return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
def lift(d, h, w): return h * step(w * .5, -w * .5, d)            # a plateau of height h inside d = 0 whose flank is w wide
def dome(d, h, w): t = np.clip(-d / w, 0, 1); return h * np.sqrt(np.maximum(1 - (1 - t) ** 2, 0))     # cushion: steep at the edge, level after w metres
def rut(d, w, h): return -h * np.exp(-(d / w) ** 2)
def thread(d, along, off, p=.0030, h=.00028):
    """A row of stitches at distance off from an edge: each stitch a small grain sunk in its own dent."""
    q = d - off; t = np.abs(((along / p) % 1) - .5) * 2; return h * np.exp(-(q / .00042) ** 2) * step(.86, .50, t) - h * .75 * np.exp(-(q / .0011) ** 2)


def knuckles(H, w):
    """The pads on the panel: one shield over the index knuckle, one broad cushion over the other three. Distance to the nearest (negative inside) and the valleys of the broad one (0..1)."""
    x, y = w.P[:, 0], w.P[:, 1]; best = np.full(w.n, 1.0); val = np.zeros(w.n); yb = H.YB; x0 = panel_x(y) + .0056; sl = lambda i: math.tan(math.radians(H.FING[i][3] * .8)); mid = lambda i: (yb[i] + yb[i + 1]) / 2 + (.0010, 0, 0, -.0012)[i]
    c = mid(0); x1 = scallop_x(H, np.array([c]))[0] - .0052; u = np.clip((x - x1 + .0190) / .0194, 0, 1); best = np.maximum(np.maximum(np.abs(y - c - (x - H.FING[0][0][0]) * sl(0)) - .0099 * np.sqrt(np.maximum(1 - u ** 2.4, 0)), x0 - x), x - x1)
    ya, yb_ = mid(1) - .0102 + (x - .095) * sl(1), mid(3) + .0094 + (x - .085) * sl(3); q = np.stack([ya - y, y - yb_, x - scallop_x(H, y) + .0056, x0 - .0030 - x]); d = -np.log(np.exp(-np.clip(-q, -.02, .05) / .0012).sum(0)) * -.0012; best = np.minimum(best, d)
    for i in (2, 3): ym = (mid(i - 1) + mid(i)) / 2 + (x - H.FING[i][0][0]) * (sl(i - 1) + sl(i)) / 2; val = np.maximum(val, np.exp(-((y - ym) / .0052) ** 2) * step(.056, .080, x))
    return best, val


def pads(H, w):
    """The raised pad on the back of a finger: long and shallow, it narrows towards the first joint; a hint of a second one follows. Distances to both."""
    d, d2 = np.full(w.n, 1.0), np.full(w.n, 1.0)
    for i, (b, L, R, sp) in enumerate(H.FING):
        o = w.D == i; a0, a1 = .0165, L[0] - .0050; b0, b1 = L[0] + .0066, L[0] + L[1] - .0040; hw = R[1] * (.70 - .10 * np.clip((w.s - a0) / (a1 - a0), 0, 1)); d = np.where(o, rbox(w.s - (a0 + a1) / 2, w.v, (a1 - a0) / 2, hw, .0030), d); d2 = np.where(o, rbox(w.s - (b0 + b1) / 2, w.v, (b1 - b0) / 2, R[1] * .60, .0030), d2)
    return d, d2


def relief(w):
    """Everything that is thick enough to see from the side (metres above the hand): the panel and its shields, finger pads, cuff, folds at the joints."""
    H, x, y, D, bk = w.H, w.P[:, 0], w.P[:, 1], w.D, w.bk; h = np.zeros(w.n); palm = D == 5; top = palm & bk; fin = D < 4
    # neoprene cuff: two layers, the edge of the upper one runs aslant round the wrist
    c = x - cuff_x(y); h += palm * lift(c, 1.7 * MM, .0014); up = lap(c, y); h += palm * lift(up, .95 * MM, .0010)
    # panel
    A = np.maximum(panel_x(y) - x, x - scallop_x(H, y)); w.A = np.where(top, A, 1.0); h += top * (lift(panel_x(y) - x, 1.75 * MM, .0016) * step(.0011, -.0011, x - scallop_x(H, y))); k, val = knuckles(H, w); w.K = np.where(top, k, 1.0); w.val = top * val * (k < 0); h += top * (dome(k, 1.05 * MM, .0034) + val * step(0, -.005, k) * 1.5 * MM)
    q, q2 = pads(H, w); w.Q = np.where(fin, np.minimum(q, q2), 1.0); h += fin * (dome(q, .55 * MM, .0028) + dome(q2, .34 * MM, .0030))
    # folds: bellows over the joints, deep creases inside
    for f, (b, L, R, sp) in enumerate(H.FING):
        o = D == f
        for j, r_ in ((L[0], 1.0), (L[0] + L[1], .8)):
            t = w.s - j; ba = np.cos(np.clip(w.a, -1.6, 1.6)); h += o * np.maximum(ba, 0) * r_ * (.17 * MM * np.exp(-(t / .0042) ** 2) * np.cos(TAU * t / .0050 + 1.3 * np.sin(w.a * 1.4 + 2 * f + j * 90) + f) - .16 * MM * np.exp(-(t / .0036) ** 2)); h -= o * np.maximum(-np.cos(w.a), 0) * r_ * .9 * MM * (np.exp(-((t + .0018) / .0010) ** 2) + .7 * np.exp(-((t - .0022) / .0010) ** 2))
    return h


# ---- paint and small relief ------------------------------------------------------------------------------------------------------------
def cloth(u, v, p, h): return h * np.sin(TAU * u / p) * np.sin(TAU * v / p)
def soft(P, p, s=0):
    """Slow unevenness of worn cloth, -1..1."""
    g = np.random.default_rng(s); o = np.zeros(len(P))
    for k in range(5): d = nrm(g.normal(size=3)); o += np.sin(P @ d * TAU / (p * g.uniform(.7, 1.5)) + g.uniform(0, 6))
    return o / 5


def paint_glove(w, px):
    """Colours, seams, stitches and weave of the glove. Returns layers, height, roughness."""
    H, P, D, bk, e = w.H, w.P, w.D, w.bk, w.e; x, y, z = P.T; n = w.n; L = Layers(n); aa = px * 1.5; h = np.zeros(n); rough = np.full(n, .86); palm = D == 5; top = palm & bk; fin = D < 4; th = D == 4; L.w[:] = 0; L.w[:, 1] = 1; A, K, Q = w.A, w.K, w.Q
    # panel: rubbery skin over foam; its rear edge is a rolled lip, the front one is sewn down twice
    pan = top * cov(A, aa); L.put(0, top * cov(panel_x(y) - .0009 - x, aa)); back = panel_x(y) - x; sc = x - scallop_x(H, y); al = y + .3 * x
    h += top * (rut(back - .0009, .0007, .45 * MM) + .40 * MM * np.exp(-((back + .0019) / .0011) ** 2)); h += top * (back < 0) * (rut(sc, .0008, .55 * MM) + thread(-sc, al, .0021) + thread(-sc, al + .0015, .0036) + .3 * MM * np.exp(-((sc - .0016) / .0010) ** 2))
    h += top * (rut(K - .0004, .0006, .55 * MM) + rut(K + .0026, .00045, .14 * MM) * (K < 0)); rough = np.where(pan > .5, .70, rough); rough = np.where(top & (K < 0), .60, rough)
    # fingers: bright all round except for the strip inside, which is palm leather with a piped edge
    ad = np.abs(w.a); r = w.r; strip = (ad - math.radians(133)) * r; tipd = np.zeros(n)
    for f, (b, Ls, R, sp) in enumerate(H.FING): o = D == f; tipd[o] = sum(Ls) - w.s[o]
    strip = np.minimum(strip, tipd - .0026); leaf = fin * cov(-strip, aa); L.put(0, fin); L.put(1, leaf); h += fin * (.50 * MM * np.exp(-((strip + .0006) / .0009) ** 2) + rut(strip - .0006, .0006, .40 * MM) + thread(strip, w.s, .0022, .0026, .2 * MM)); rough = np.where(fin, np.where(strip > 0, .72, .86), rough)
    h += fin * bk * (rut(Q - .0003, .0007, .24 * MM * np.where(w.s < .046, 1, .40)))
    # grip bars on the first two fingers: short, curved, longer towards the tip, a full cap at the end
    for f in (0, 1):
        Ls = H.FING[f][1]; tot = sum(Ls); vv = (math.pi - ad) * r; q = tot - w.s + 50 * vv * vv; q = q - np.sign(w.a) * vv * .16; on = (D == f) * cov(.0011 - strip, aa); g = np.zeros(n)
        for a_, b_, wd in ((-.01, .0180, 1), (.0204, .0296, 1), (.0318, .0390, .94), (.0410, .0458, .80)): g = np.maximum(g, cov(np.maximum(np.maximum(a_ - q, q - b_), vv - r * math.radians(50) * wd), aa))
        g = g * on; L.put(3, g); h += .32 * MM * g; rough = np.where(g > .5, .45, rough)
    # thumb: stretch cloth on its back, a tough overlay on the side of the grip
    ov = ~bk & (th | (palm & (y < -.014) & (x > .010))); h += th * ~bk * cloth(x + y, x - y, .0032, .05 * MM)
    # palm: thin leather in three pieces, creased where the hand folds
    pf = palm & ~bk & (x > cuff_x(y)); s1 = y + .0120 - .30 * (x - .010) - 6.0 * (x - .040) ** 2; h += pf * (x > .004) * (rut(s1, .0008, .55 * MM) + .28 * MM * np.exp(-((s1 - .0016) / .0009) ** 2) + thread(s1, x, .0028, .0028)); s2 = x - .078 - .10 * y; h += pf * (rut(s2, .0010, .30 * MM) + rut(x - .060 + .35 * y, .0016, .22 * MM) * step(.02, -.01, y))
    leather = pf | (fin & (strip > 0)) | (th & ~bk); rough = np.where(leather & (rough > .5), .72, rough); h += leather * .05 * MM * soft(P, .0032, 4)
    # the sewn edges between back and palm
    dg = fin | palm | th; al = np.where(palm, x, w.s); h += dg * (x > -.012) * (rut(e, .0009, .75 * MM) + .34 * MM * np.exp(-((e - .0018) / .0009) ** 2) + thread(e, al, .0033, .0028, .22 * MM))
    # cuff: smooth neoprene, bound edges
    c = x - cuff_x(y); cf = palm & (c < 0); up = lap(c, y); ang = np.arctan2(y, z + .001) * .028; h += palm * (rut(c - .0010, .0008, .40 * MM) + thread(-c, ang, .0026, .0028, .24 * MM) + rut(up - .0006, .0006, .30 * MM) + thread(-up, ang, .0020, .0028, .24 * MM)); h += cf * (up < 0) * .10 * MM * np.sin(TAU * up / .0026); rough = np.where(cf, .82, rough); L.put(0, cf * .015); L.put(2, palm * band(up, -.0008, .0010, aa) * 0)
    h += (palm & (x < -.0500)) * 0
    # dark cloth: fine knit; the mark, small and raised
    knit = (top & (back > 0) & (c > 0)) | (th & bk); h += knit * (cloth(x + .3 * y, y, .0024, .05 * MM) + .42 * MM * soft(P * [1.7, .6, .6], .015, 2)); m = bolt(); Hh = .0074; q = m.sdf(-(y - .003) / Hh, (x - .0155) / Hh) * Hh; g = top * cov(q, aa); L.put(0, g); h += top * dome(q, .55 * MM, .0009); rough = np.where(g > .5, .5, rough)
    # nothing on a worn glove is quite even
    knb = (fin & (strip < 0)) | (pan > .5); h += (knb & ~(pan > .5)) * cloth(np.where(fin, w.s, x), np.where(fin, w.v, y), .0019, .06 * MM); L.put(1, knb * np.clip(.030 + .030 * soft(P, .0030, 8) + .025 * soft(P, .019, 9), 0, .1)); h += .10 * MM * soft(P, .011, 1) * (dg & (K > 0)) + (fin & bk & (Q > 0)) * .16 * MM * soft(P * [1.4, .8, 1], .008, 3); return L, h, rough


# ---- parts laid over the wrist ---------------------------------------------------------------------------------------------------------
class Cuff:
    """The wrist: at(angle from the back of the hand towards the little finger, x)."""
    def __init__(self, f): self.f = f
    def at(self, a, x):
        from rider_a_garment import ray_hit
        D = np.stack([0 * a, np.sin(a) * 1.0, np.cos(a)], 1); return ray_hit(self.f, np.stack([x, 0 * a, 0 * a], 1), D, far=.060, n=30), D


class Plate:
    """kind: what it is for the paint; place(a, b) → two surface coordinates; height(a, b) in metres; As, Bs: rows of game vertices; wrap: closed along b. a = -1..1 across, b = 0..1 along."""
    def __init__(self, kind, track, place, height, As, Bs, dens=1.35, wrap=False): self.kind, self.track, self.place, self.height, self.As, self.Bs, self.dens, self.wrap = kind, track, place, height, np.array(As, float), np.array(Bs, float), dens, wrap
    def pos(self, a, b): X, D = self.track.at(*self.place(a, b)); return X + D * self.height(a, b)[:, None], D

    def low(self):
        A, B = np.meshgrid(self.As, self.Bs); X, D = self.pos(A.ravel(), B.ravel()); r, c = A.shape; I = np.arange(r * c).reshape(r, c); Q = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4); n = np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]]); ab = np.stack([A.ravel(), B.ravel()], 1); m = slice(None)
        if self.kind == 'rim': m = self.As[I[:-1, :-1].ravel() % c] >= .2                        # which way is out: ask the outer side of the rim
        return X, (Q if np.sum((n * D[Q].mean(1))[m]) > 0 else Q[:, ::-1]), ab

    def fine(self, m=81, k=121):
        """Dense surface: positions, normals (grids over b, a) and triangles."""
        a, b = np.linspace(-1, 1, m), np.linspace(0, 1, k); A, B = np.meshgrid(a, b); X, D = self.pos(A.ravel(), B.ravel()); X = X.reshape(k, m, 3); da, db = np.gradient(X, axis=1), np.gradient(X, axis=0); N = unit(np.cross(da, db)); s = (N.reshape(-1, 3) * D).sum(1); N = N if np.sum(s[A.ravel() > .2] if self.kind == 'rim' else s) > 0 else -N; I = np.arange(k * m).reshape(k, m)
        return X, N, np.concatenate([np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:]], -1).reshape(-1, 3), np.stack([I[:-1, :-1], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 3)])


def look(G, a, b):
    """Bilinear lookup in a grid over b (rows, 0..1) and a (columns, -1..1)."""
    k, m = G.shape[:2]; y = np.clip(b * (k - 1), 0, k - 1.001); x = np.clip((a + 1) / 2 * (m - 1), 0, m - 1.001); i, j = y.astype(int), x.astype(int); u, v = (y - i)[:, None], (x - j)[:, None]; return (G[i, j] * (1 - v) + G[i, j + 1] * v) * (1 - u) + (G[i + 1, j] * (1 - v) + G[i + 1, j + 1] * v) * u


S0, S1, SX, SW = math.radians(-158), math.radians(28), -.0395, .0108      # the strap: from the palm round the thumb side to the back of the wrist; its middle line and half width


def plates(H, ang, thumb, grip):
    cf = Cuff(lambda X: H.solid(X, ang, thumb, grip=grip)); base = 2.7 * MM          # the cuff itself stands this far above the hand
    def strap_h(a, b): e = np.interp(np.abs(a), [0, .80, .93, 1], [1.7, 1.7, 1.35, -.6]) * MM; g = np.interp(b, [0, .02, .06, .73, .76, .97, .99, 1], [-.5, .7, 1, 1, 1.30, 1.30, .9, -.5]); return base + np.where(g < 0, -.6 * MM, e * np.where(e > 0, g, 1))
    end = lambda b: np.interp(b, [0, .45, .74, .93, .98, 1], [1, 1, .80, .60, .50, .38])
    strap = Plate('strap', cf, lambda a, b: (S0 + (S1 - S0) * b, SX + a * SW * end(b) + .0150 * step(.30, 1.05, b)), strap_h, [-1, -.84, .84, 1], [0, .05, .16, .28, .40, .50, .60, .69, .76, .86, .96, 1], 1.0)
    rx, rh = lambda a: np.interp(a, [-1, -.40, -.18, .08, .32, 1], [-.0360, -.0560, -.0582, -.0584, -.0570, -.0440]), lambda a: np.interp(a, [-1, -.40, -.18, .08, .32, 1], [-2.0, -1.9, -1.1, 1.4, 2.75, 1.65]) * MM
    rim = Plate('rim', cf, lambda a, b: (b * TAU, rx(a) + .0075 * np.sin(b * TAU) * step(1.2, -.1, a)), lambda a, b: rh(a), [-1, -.40, -.18, .08, .32, 1], np.linspace(0, 1, 25), .55, wrap=True); return [strap, rim]


def paint_plate(kind, a, b, n):
    L = Layers(n); L.w[:] = 0; h = np.zeros(n); rough = np.full(n, .8)
    if kind == 'strap':
        L.w[:, 1] = 1; L.put(2, (b > .745) * 1.0); x, y = a * SW, b * .078; ed = (1 - np.abs(a)) * SW * .8; rough[:] = .62; h += thread(ed, y, .0026, .0030, .26 * MM) + rut(b * .078 - .0581, .0006, .35 * MM); tab = b > .745; h += tab * (np.abs(a) < .72) * .35 * MM * step(-.3, .3, np.sin(TAU * y / .0026)); h += .03 * MM * np.sin(x * 4200) * np.sin(y * 4200)
    else: L.w[:, 1] = 1; h += rut((a - .62) * .008, .0006, .3 * MM); h += .07 * MM * np.sin(b * TAU * 70) * (a < 0)
    return L, h, rough


# ---- the whole glove -----------------------------------------------------------------------------------------------------------------
def cuff_fit(G, J, F, b, k):
    """How much the cuff is taken in towards the thumb and towards the little finger (factors of y) so that it sits on this rider's wrist."""
    R, o = G.hand_frame(J, F, 'L', k); t = np.linspace(0, .06, 241); out = []
    for sg in (-1, 1): P = np.stack([0 * t - .050, sg * t, 0 * t], 1) @ R.T + o; ins = t[b.arms(P.astype(F32)) < 0]; out.append(float(np.clip(((ins.max() if len(ins) else 0) + .0026) / .0329, .78, 1)))
    return out


def take_in(y, x, f): return y * (1 + (np.where(y < 0, f[0], f[1]) - 1) * step(-.030, -.046, x))


def denser(m, f, H):
    """The game mesh of the hand: every quad as two triangles, but round the backs of the fingers and over the knuckles, where the outline shows, the edges across are halved.
    Returns triangles, their quad, the place (s, t) of each corner in the quad, and for every vertex its number in the fine mesh."""
    Q, n, k = m.Q, len(m.V), f.k; dig, s, a, i, j = (np.nan_to_num(m.key(q), nan=-9) for q in ('dig', 's', 'a', 'i', 'j')); e0, e1 = Q, np.roll(Q, -1, 1); up = lambda v: (a[v] >= 10) | ((a[v] >= 0) & (a[v] <= 5))
    cut = ((dig[e0] < 5) & (dig[e0] == dig[e1]) & (np.abs(s[e0] - s[e1]) < 1e-7) & np.where(dig[e0] < 4, up(e0) & up(e1), (s[e0] > .045) & (a[e0] >= 0) & (a[e1] >= 0))) | ((dig[e0] == 5) & (dig[e1] == 5) & (i[e0] == i[e1]) & (i[e0] >= H.PAIR[0]) & (np.maximum(j[e0], j[e1]) <= 12) & (j[e0] != j[e1]))
    qs, es = np.nonzero(cut); key = np.sort(np.stack([e0[qs, es], e1[qs, es]], 1), 1); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); h = k // 2; g = np.array([[0, h], [h, k], [k, h], [h, 0]]); fine = f.grid[qs[first], g[es[first], 0], g[es[first], 1]]
    mid = np.full(Q.shape, -1); mid[qs, es] = n + inv; C, M = np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]), np.array([[.5, 0], [1, .5], [.5, 1], [0, .5]]); T, qi, st = [], [], []; T0, q0, c0 = m.tris(); plain = ~cut.any(1)[q0]
    for q in np.where(cut.any(1))[0]:
        s0 = int(np.nonzero(cut[q])[0][0]); P = []                               # a fan from the first new point
        for z in range(4):
            e = (s0 + z) % 4
            if mid[q, e] >= 0: P.append((mid[q, e], M[e]))
            P.append((Q[q, (e + 1) % 4], C[(e + 1) % 4]))
        for z in range(1, len(P) - 1): T.append([P[0][0], P[z][0], P[z + 1][0]]); st.append([P[0][1], P[z][1], P[z + 1][1]]); qi.append(q)
    return np.vstack([T0[plain], T]), np.concatenate([q0[plain], qi]), np.concatenate([C[c0[plain]], st]), np.concatenate([np.arange(n), fine]), np.unique(key)


BLACK = .20                                                       # palm leather: the dark colour of the glove, darker still


def build(G, size=1024):
    """Stage `gloves` of rider_a.py; G is that module."""
    from rider_a_cloth import fit; from rider_a_mesh import Fine, quad_normals; from scipy.ndimage import distance_transform_edt; import rider_a_native as NV; BK = G.BK; log = G.log
    J, E, F, b = G.base(); k = b.s * G.R_.hand / 1.04; H = RaceHand(); m = H.template(); n = len(m.V); Q = m.Q; f = Fine(Q, n, 3); poses = dict(fist=(H.FIST, H.THUMB_FIST, True), open=(H.RELAX, H.THUMB_OPEN, False)); low, hi, base_, pl = {}, {}, {}, {}
    if G.os.environ.get('FLAT'): poses['flat'] = (H.OPEN, H.THUMB_OPEN, False)
    Tg, qg, sg, fi, dv = denser(m, f, H); ng = len(fi); log('gloves', len(Q), 'quads, flipped', H.badq); dig = m.key('dig').astype(int); part = m.part; pd = np.where(part == 'th', 4, 5)
    for i in range(4): pd[part == 'f%d' % i] = i
    backq = np.cross(m.V[Q[:, 2]] - m.V[Q[:, 0]], m.V[Q[:, 3]] - m.V[Q[:, 1]])[:, 2] > 0; u0 = BK.unwrap(m.V, Q, np.array(H.seams()), size, margin=4, pack=False); il = BK.islands(Q, u0); isb = np.array([backq[il == i].mean() > .5 for i in range(il.max() + 1)])[il]
    fq = f.grid.reshape(len(Q), -1); Dv = np.round(f.B @ (dig == np.arange(6)[:, None]).T.astype(float)).argmax(1); Df, bf = np.zeros(f.n, int), np.zeros(f.n, bool); Df[fq] = pd[:, None]; bf[fq] = isb[:, None]; XF = f.C @ m.V; wf = Where(H, XF, Df, bf); hf = relief(wf); hf = G.smooth_f(f, hf, 1)
    for nm, (a, t, g) in poses.items():
        X = f.C @ H.pose(a, t, g)
        X = H.onto(X, Dv, a, t, g, 2, .0012); log(nm, 'folded quads left', H.left)
        for _ in range(2): X = np.stack([G.smooth_f(f, X[:, c], 1) for c in range(3)], 1)
        N0 = quad_normals(X, f.Q); base_[nm] = N0; Y = X + N0 * hf[:, None]
        if g:                                                            # nothing may stand inside the grip
            q = Y - H_GRIP; r = np.hypot(q[:, 0], q[:, 2]); bad = r < H_RG; Y[bad, 0] = H_GRIP[0] + q[bad, 0] / r[bad] * H_RG; Y[bad, 2] = H_GRIP[2] + q[bad, 2] / r[bad] * H_RG
        hi[nm] = Y; low[nm] = fit(f, m, Y, .05, .25); low[nm][dv] = .35 * low[nm][dv] + .65 * Y[dv]; low[nm] = np.vstack([low[nm], Y[fi[n:]]]); pl[nm] = plates(H, a, t, g)
    # one mesh: glove first, then strap and rim
    lows = {nm: [p.low() for p in pl[nm]] for nm in poses}; PL = pl['fist']; ab = np.zeros((ng, 2)); which = np.full(len(Q), -1); QA = [Q]; off = n; dens = [np.where(isb, 1.22, .92)]; VV = {nm: [low[nm]] for nm in poses}
    for i, (X, q, uv) in enumerate(lows['fist']): QA.append(q + off); [VV[nm].append(lows[nm][i][0]) for nm in poses]; which = np.concatenate([which, np.full(len(q), i)]); ab = np.vstack([ab, uv]); dens.append(np.full(len(q), PL[i].dens)); off += len(X)
    QA = np.vstack(QA); VV = {nm: np.vstack(v) for nm, v in VV.items()}; nq = len(Q); q2 = QA[nq:] + ng - n; T = np.vstack([Tg, np.concatenate([q2[:, [0, 1, 2]], q2[:, [0, 2, 3]]])]); qi = np.concatenate([qg, np.tile(np.arange(nq, len(QA)), 2)]); C_ = np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]); stc = np.concatenate([sg, np.tile(C_[[0, 1, 2]], (len(q2), 1, 1)), np.tile(C_[[0, 2, 3]], (len(q2), 1, 1))])
    N = {nm: smooth_wrap(vnormals(VV[nm], T), VV['fist'], ng) for nm in poses}; flat = np.vstack([m.V, VV['fist'][ng:] + [0, 0, .3]]); uvq = BK.unwrap(flat, QA, np.array(H.seams()), size, margin=4, scale=np.concatenate(dens)); s_, t_ = stc[..., 0], stc[..., 1]; cw = np.stack([(1 - s_) * (1 - t_), s_ * (1 - t_), s_ * t_, (1 - s_) * t_], -1); uvc = np.einsum('nck,nkj->ncj', cw, uvq[qi]); at = BK.Atlas(size, VV['open'], T, N['open'], uvc); q = qi[at.t]; log('gloves', len(T), 'triangles, texel', round(at.px * 1000, 2), 'mm')
    base = which[q] < 0; st = np.einsum('nk,nkj->nj', at.b[base], stc[at.t[base]]); qb = q[base]; S = lambda A: f.sample(A, qb, st[:, 0], st[:, 1]); P0 = S(XF)
    on = np.zeros((size, size), bool); on[at.row, at.col] = True; px_ = 1 / np.sqrt(np.linalg.norm(np.cross(at.gu, at.gv), axis=1)) / size; edge = (distance_transform_edt(on)[at.row, at.col] * px_)[base]
    w = Where(H, P0, pd[qb], isb[qb], edge); hb = relief(w); La, ha, ra = paint_glove(w, at.px); NN = len(at.t); mask = np.zeros((NN, 4), F32); h, rough, nh, Pt = np.zeros(NN), np.zeros(NN), at.N.copy(), at.P.copy(); hs = np.zeros(NN); mask[base], h[base], hs[base], rough[base], Pt[base] = La.w, hb + ha, ha, ra, S(hi['open']); nh[base] = BK.unit(S(base_['open'])); uvt = at.corner(ab[T]); fin = [p.fine() for p in pl['open']]
    for i, p in enumerate(PL): o = which[q] == i; a_, b_ = uvt[o, 0], uvt[o, 1]; l_, h_, r_ = paint_plate(p.kind, a_, b_, len(a_)); mask[o], h[o], hs[o], rough[o], nh[o], Pt[o] = l_.w, h_, h_, r_, unit(look(fin[i][1], a_, b_)), look(fin[i][0], a_, b_)
    nh = at.bump(nh, h); vs, ts, off = [hi['open']], [G.tri(f.Q)], f.n
    for X, _, t in fin: vs.append(X.reshape(-1, 3)); ts.append(t + off); off += X.shape[0] * X.shape[1]
    # occlusion: closed fist and open hand mixed, so that neither pose carries the shadows of the other
    Nh = quad_normals(hi['fist'], f.Q); bvh = NV.BVH(np.vstack(vs), np.vstack(ts)); aot = np.clip(BK.low_ao(at, bvh, size // 2, 64, .016, .0004, Pt, at.N), 0, 1) ** 1.15; ao = G.smooth_f(f, NV.BVH(hi['fist'], G.tri(f.Q)).ao(hi['fist'], Nh, 48, .030, .0010), 2)[fi]; ao = .5 * ao + .5 * G.smooth_f(f, NV.BVH(hi['open'], G.tri(f.Q)).ao(hi['open'], quad_normals(hi['open'], f.Q), 48, .030, .0010), 2)[fi]; log('gloves baked', round(float(aot.mean()), 2))
    cr = np.clip(-hs / (.45 * MM), 0, 1) * .22 + np.clip(.92 - aot, 0, 1) * .30; LL = Layers(NN); LL.w = mask; LL.w = np.column_stack([mask[:, 0] * (1 - cr), mask[:, 1] + mask[:, 0] * cr, mask[:, 2:]]); groove = np.clip(1 + np.minimum(hs, 0) / .0010, .40, 1); img = dict(mask=at.texture(LL.mask()), normal=at.normal_texture(nh), orm=at.texture(np.stack([aot * groove, rough, 0 * aot], 1), size // 2)); vi, uv, Ti = BK.split(VV['fist'], T, uvc); acc = {k_: [] for k_ in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W', 'oR', 'oRn', 'oL', 'oLn')}; off = 0
    # vertex colours: soft shade, and the palm leather as a darker tone of the second colour. A corner belongs to the chart it lies on, so back and palm part cleanly
    cq = np.zeros(len(vi), int); cq[Ti.ravel()] = np.repeat(qi, 3); vb = vi < ng; MV = np.vstack([m.V, XF[fi[n:]]]); wv = Where(H, MV[vi[vb]], pd[cq[vb]], isb[cq[vb]]); relief(wv); lea = np.zeros(vb.sum()); ad = np.abs(wv.a); xv, yv = wv.P[:, 0], wv.P[:, 1]
    lea = np.where((wv.D == 5) & ~wv.bk, step(-.0145, -.0120, xv - .05 * yv), 0); lea = np.where((wv.D < 4) & ~wv.bk, np.where((ad > 2.2) | (wv.s < .013), 1, 0), lea); lea = np.where(wv.D == 4, np.where(wv.bk, .85 * step(.006, .026, wv.s), 1), lea); prn = (wv.D < 2) & (wv.s > np.where(wv.D == 0, sum(H.FING[0][1]), sum(H.FING[1][1])) - .0480); lea = np.where(prn, 0, lea)
    col = np.full(len(vi), .95); col[vb] = (.46 + .54 * np.clip(ao[vi[vb]], 0, 1) ** 1.1) * (1 - (1 - BLACK) * lea) * np.where((wv.D == 5) & (xv > -.0130 + .05 * yv) | (wv.D == 4), .70, 1); x = np.concatenate([MV[:, 0], VV['fist'][ng:, 0]])[vi]
    if (G.R_.top.get('sleeve') or 0) > .9:                              # a long sleeve ends right behind the strap: the end of the cuff lies under it
        cf = cuff_fit(G, J, F, b, k)
        for V_ in VV.values(): V_[:, 1] = take_in(V_[:, 1], V_[:, 0], cf); V_[:, 1:] *= 1 - .24 * step(-.0400, -.0500, V_[:, :1])
    else:
        cf = cuff_fit(G, J, F, b, k)
        for V_ in VV.values(): V_[:, 1] = np.where(V_[:, 0] < -.028, take_in(V_[:, 1], V_[:, 0], cf), V_[:, 1]); V_[:, 1:] *= 1 + .07 * step(-.050, -.064, V_[:, :1])     # the hem opens a little over the bare arm
    for S_ in 'RL':
        R, o = G.hand_frame(J, F, S_, k); Rn = R / k; toW = lambda X: X @ R.T + o; V1, V2 = toW(VV['fist'])[vi], toW(VV['open'])[vi]; n1, n2 = N['fist'][vi] @ Rn.T, N['open'][vi] @ Rn.T; fa = step(-.004, -.034, x); J_ = np.zeros((len(vi), 4), int); W_ = np.zeros((len(vi), 4)); J_[:, 0], J_[:, 1] = G.BI['hand' + S_], G.BI['foreArm' + S_]; W_[:, 0], W_[:, 1] = 1 - fa, fa
        acc['V'].append(V1); acc['N'].append(n1); acc['T'].append((Ti if np.linalg.det(Rn) > 0 else Ti[:, ::-1]) + off); acc['UV'].append(uv); acc['COL'].append(np.stack([col, col, col, 0 * col], 1)); acc['J'].append(J_); acc['W'].append(W_); z0 = np.zeros_like(V1)
        for t in 'RL': acc['o' + t].append(V2 - V1 if t == S_ else z0); acc['o' + t + 'n'].append(n2 - n1 if t == S_ else z0)
        off += len(vi)
    a = {k_: np.concatenate(v) for k_, v in acc.items()}; G.put('part_gloves', dict(name='PAINT_Gloves', targets=('openR', 'openL'), prims=[dict(mat='PAINT_Gloves', M=dict(openR=(a['oR'], a['oRn']), openL=(a['oL'], a['oLn'])), **{k_: a[k_] for k_ in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W')})], img=img, flat=dict(V=VV, N=N, T=Ti, vi=vi, uv=uv))); log('gloves done', len(a['T']), 'triangles')


from rider_a_hand import GRIP as H_GRIP, RG as H_RG


def smooth_wrap(N, V_, n):
    """Vertices of strap and rim that share a place share a normal (the ring closes on itself)."""
    k = np.round(V_[n:] * 2e5).astype(np.int64); _, i = np.unique(k, axis=0, return_inverse=True); i = i.ravel(); S = np.stack([np.bincount(i, N[n:, c]) for c in range(3)], 1); o = N.copy(); o[n:] = unit(S)[i]; return o
