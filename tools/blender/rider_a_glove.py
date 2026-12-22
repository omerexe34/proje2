"""Rider generator A, part 19: the race glove. Moulded parts that lie on the hand of rider_a_hand.py (knuckle guard, finger armour, thumb guard, cuff strap,
binding) and everything that is printed, sewn and moulded into the glove itself.

A moulded part is a `Plate`: a patch laid over the hand by rays, measured in millimetres of surface, so it keeps its size in the fist and in the open hand.
Its height is an exact function; the few game vertices sit on it and the texture carries the rest. a = -1..1 across, b = 0..1 along (towards the finger tip).
"""
import math
import numpy as np
from rider_a_art import Layers, band, cov, bolt, halftone
from rider_a_sdf import *
from rider_a_spec import V, nrm

TAU = 2 * math.pi
lerp = lambda x, xs, ys: np.interp(x, xs, ys)
unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-20)


class Track:
    """The back of one digit from the middle of the hand to the tip: a centre line with normals. at(u, v) = surface point u metres past the mark, v metres sideways."""
    def __init__(self, f, J, lat, r, mark, R=None, soft=.006, n=260):
        self.f, self.r, self.R = f, r, R or r; J = np.array(J, float); D = unit(np.diff(J, axis=0)); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(J, axis=0), axis=1))]); s = np.linspace(0, L[-1], n); lat = np.array(lat, float) if np.ndim(lat) == 2 else np.tile(lat, (len(D), 1))
        C = np.stack([np.interp(s, L, J[:, k]) for k in range(3)], 1); i = np.clip(np.searchsorted(L, s, side='right') - 1, 0, len(D) - 1); up = np.cross(D, lat); k = np.exp(-.5 * ((s[:, None] - s[None]) / soft) ** 2); k /= k.sum(1, keepdims=True); self.N = unit(k @ up[i]); self.C = k @ C; self.Y = unit(k @ lat[i]); self.Y = unit(self.Y - self.N * (self.Y * self.N).sum(1, keepdims=True))
        X = self._hit(self.C, self.N); A = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]); self.s = s; self.A = A - np.interp(mark, s, A)

    def _hit(self, O, D):
        from rider_a_garment import ray_hit
        return ray_hit(self.f, O, D, far=.036, n=30)

    def at(self, u, v):
        s = np.interp(u, self.A, self.s); q = lambda A: np.stack([np.interp(s, self.s, A[:, k]) for k in range(3)], 1); N, Y = q(self.N), q(self.Y); a = v / self.R; O = q(self.C) - N * (self.R - self.r); D = N * np.cos(a)[:, None] + Y * np.sin(a)[:, None]; return self._hit(O, D), D


class Cuff:
    """The wrist: at(angle from the back of the hand towards the little finger, x)."""
    def __init__(self, f): self.f = f
    def at(self, a, x):
        from rider_a_garment import ray_hit
        D = np.stack([0 * a, np.sin(a) * 1.0, np.cos(a)], 1); return ray_hit(self.f, np.stack([x, 0 * a, 0 * a], 1), D, far=.060, n=30), D


class Plate:
    """kind: what it is for the paint; place(a, b) → two surface coordinates; height(a, b) in metres; As, Bs: rows of game vertices; wrap: closed along b."""
    def __init__(self, kind, track, place, height, As, Bs, dens=1.35, wrap=False): self.kind, self.track, self.place, self.height, self.As, self.Bs, self.dens, self.wrap = kind, track, place, height, np.array(As, float), np.array(Bs, float), dens, wrap
    def pos(self, a, b, sub=0.0): X, D = self.track.at(*self.place(a, b)); return X + D * (self.height(a, b) if sub == 0 else 0 * a + sub)[:, None], D

    def low(self):
        A, B = np.meshgrid(self.As, self.Bs); X, D = self.pos(A.ravel(), B.ravel()); r, c = A.shape; I = np.arange(r * c).reshape(r, c); Q = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4); n = np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]]); ab = np.stack([A.ravel(), B.ravel()], 1)
        return X, (Q if np.sum(n * D[Q].mean(1)) > 0 else Q[:, ::-1]), ab

    def fine(self, m=81, k=121):
        """Dense surface: positions, normals (grids over b, a) and triangles."""
        a, b = np.linspace(-1, 1, m), np.linspace(0, 1, k); A, B = np.meshgrid(a, b); X, D = self.pos(A.ravel(), B.ravel()); X = X.reshape(k, m, 3); da, db = np.gradient(X, axis=1), np.gradient(X, axis=0); N = unit(np.cross(da, db)); N = N if np.sum(N.reshape(-1, 3) * D) > 0 else -N; I = np.arange(k * m).reshape(k, m)
        return X, N, np.concatenate([np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:]], -1).reshape(-1, 3), np.stack([I[:-1, :-1], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 3)])


def look(G, a, b):
    """Bilinear lookup in a grid over b (rows, 0..1) and a (columns, -1..1)."""
    k, m = G.shape[:2]; y = np.clip(b * (k - 1), 0, k - 1.001); x = np.clip((a + 1) / 2 * (m - 1), 0, m - 1.001); i, j = y.astype(int), x.astype(int); u, v = (y - i)[:, None], (x - j)[:, None]; return (G[i, j] * (1 - v) + G[i, j + 1] * v) * (1 - u) + (G[i + 1, j] * (1 - v) + G[i + 1, j + 1] * v) * u


class RaceHand:
    """Mixin for Hand: shorter cuff, rounder finger tips than the plain hand has."""
    ROWS = (-.050, -.041, -.031, -.020, -.008, .006, .020, .034, .048, .062, .077, .091); TIP = ((.0096, .96), (.0054, .82), (.0020, .52))


# ---- the moulded parts ----------------------------------------------------------------------------------------------------------
SINK = -.0011
POD_L = (.0290, .0305, .0290, .0255)                             # length of the four knuckle pods, index to little finger
POD_W = (.0088, .0091, .0088, .0080)                             # their half widths
RIBS = (.045, .34, .385, .43, .655, .70, .745, .945)            # start and end of the three ribs, with the bottoms of the grooves between them


def pod_shape(b): return lerp(b, [0, .045, .36, .70, .945, 1], [.50, .66, 1.0, .86, .50, .34])
def pod_height(a, b):
    """Three overlapping scales that rise towards the wrist: what a camera behind the rider sees is their steep rear edge."""
    e = lerp(np.abs(a), [0, .56, .80, 1], [1.0, .90, .72, 0]); r = RIBS; t = lerp(b, [0, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], 1], [0, .0043, .0030, .0014, .0044, .0028, .0013, .0036, .0018, 0]); return np.where((b <= 0) | (b >= 1) | (np.abs(a) >= 1), SINK, t * e)


def bone_height(H, g=(.47, .53)):
    """Finger armour: a bar with one flex groove (g) or none."""
    def f(a, b):
        e = lerp(np.abs(a), [0, .62, 1], [1.0, .86, 0]); t = lerp(b, [0, .13, g[0] - .06, sum(g) / 2, g[1] + .06, .87, 1], [0, H, H * .86, H * .28, H, H * .72, 0]) if g else lerp(b, [0, .16, .84, 1], [0, H, H * .72, 0]); return np.where((b <= 0) | (b >= 1) | (np.abs(a) >= 1), SINK * .7, t * e)
    return f


def plates(H, ang, thumb, grip):
    """All moulded parts on the hand in one pose."""
    P = []; whole = lambda X: H.solid(X, ang, thumb, grip=grip)
    for i in range(4):
        b0, Ls, Rr, sp = H.FING[i]; b0 = V(*b0); p, D, lat = H.chain(i, ang[i]); back = V(.004, b0[1] * .56, -.001); dm = nrm(b0 - back); lm = nrm(np.cross(V(0, 0, 1), dm)); only = (lambda i_: lambda X: H.solid(X, ang, thumb, only=i_, grip=grip))(i)
        t = Track(whole, [b0 - dm * .050, p[0], p[1]], [lm, lat], Rr[0], .050, R=.019, soft=.0065); L_, W_ = POD_L[i], POD_W[i]
        P.append(Plate('pod%d' % i, t, (lambda L_, W_: lambda a, b: (-.0150 + b * L_ - .0016 * a * a, a * W_ * pod_shape(b)))(L_, W_), pod_height, [-1, -.62, 0, .62, 1], [0, RIBS[0], RIBS[1], RIBS[2], RIBS[3], RIBS[4], RIBS[5], RIBS[6], RIBS[7], 1], 1.45))
        t = Track(only, p, lat, Rr[1] * 1.02, 0, soft=.004); s1, s2 = Ls[0], Ls[0] + Ls[1]; A0 = lambda s, t=t: np.interp(s, t.s, t.A)
        l1 = (.0185, .0190, .0185, .0150)[i]; c1 = A0(s1 * (.64 if i else .66)); w = lambda b: lerp(b, [0, .14, .8, 1], [.62, .92, .80, .60]); P.append(Plate('bone%d' % i, t, (lambda c1, l1, k: lambda a, b: (c1 + (b - .5) * l1 + .0012 * (1 - a * a), a * k * w(b)))(c1, l1, Rr[1] * .74), bone_height(.0022), [-1, -.58, .58, 1], [0, .13, .41, .5, .59, .87, 1]))
        l2 = (.0125, .0135, .0130, .0105)[i]; c2 = A0(s1 + Ls[1] * .56); P.append(Plate('tip%d' % i, t, (lambda c2, l2, k: lambda a, b: (c2 + (b - .5) * l2 + .0010 * (1 - a * a), a * k * w(b)))(c2, l2, Rr[2] * .72), bone_height(.0017, None), [-1, -.55, .55, 1], [0, .16, .84, 1]))
    J = [np.array(q, float) for q in thumb]; d = unit(np.diff(np.array(J), axis=0)); up = V(-.30, -.35, 1.0); lt = [nrm(np.cross(up, q)) for q in d]; only = lambda X: H.solid(X, ang, thumb, only=4, grip=grip); t = Track(only, J, lt, H.THUMB_R[1], 0, soft=.005); c = np.interp(np.linalg.norm(J[1] - J[0]) + np.linalg.norm(J[2] - J[1]) * .50, t.s, t.A)
    P.append(Plate('thumb', t, lambda a, b: (c + (b - .5) * .0210 + .0014 * (1 - a * a), a * .0088 * lerp(b, [0, .14, .8, 1], [.62, .94, .80, .58])), bone_height(.0022), [-1, -.58, .58, 1], [0, .13, .41, .5, .59, .87, 1]))
    # strap over the back of the wrist, its pull end lies on the side of the little finger; binding round the opening of the cuff
    cf = Cuff(whole); a0, a1 = math.radians(-62), math.radians(56)
    def strap_h(a, b): e = lerp(np.abs(a), [0, .80, .90, 1], [.0017, .0017, .0021, .0008]); tip = .0007 * step(.80, .83, b) * step(.99, .97, b); return np.where((b <= 0) | (b >= 1) | (np.abs(a) >= 1), -.0009, (e + tip) * lerp(b, [0, .025, .965, 1], [.6, 1, 1, .5]))
    P.append(Plate('strap', cf, lambda a, b: (a0 + (a1 - a0) * b - .05 * a * step(.5, 1, b), -.0170 + a * .0098 * lerp(b, [0, .72, .86, 1], [1, 1, .92, .58]) + .0030 * step(.3, 1, b)), strap_h, [-1, -.90, .90, 1], [0, .03, .22, .41, .60, .80, .83, .965, 1], 1.15))
    P.append(Plate('bind', cf, lambda a, b: (b * TAU, lerp(a, [-1, -.45, .45, 1], [-.0496, -.0512, -.0458, -.0446])), lambda a, b: lerp(a, [-1, -.45, .45, 1], [-.0024, .0013, .0015, -.0010]), [-1, -.45, .45, 1], np.linspace(0, 1, 21), .55, wrap=True)); return P


# ---- paint and relief --------------------------------------------------------------------------------------------------------------
def dots(x, y, p, r, depth):
    from rider_a_kit import dimples
    return dimples(x, y, p, r, depth)


def paint_plate(kind, a, b, n):
    """What a moulded part looks like: layers, extra relief, roughness."""
    L = Layers(n); L.w[:] = 0; L.w[:, 1] = 1; h = np.zeros(n); rough = np.full(n, .46); aa = .10
    if kind.startswith('pod'):
        r = RIBS; tops = [(r[0], r[1]), (r[3], r[4]), (r[6], r[7])]
        for k, (s, e) in enumerate(tops): m = (b - s) / (e - s); L.put(2 if k == 0 else 0, band(np.abs(a), -1, .50, aa) * band(m, .16, .80, .10))
        h += .00004 * np.sin(a * 60) * np.sin(b * 90)
    elif kind[:4] in ('bone', 'tip0', 'tip1', 'tip2', 'tip3'): L.put(0 if kind[:4] == 'bone' else 1, band(np.abs(a), -1, .52, aa) * band(b, .17, .82, .05)); L.put(1, band(b, .42, .58, .03) if kind[:4] == 'bone' else 0 * a)
    elif kind == 'thumb': L.put(0, band(np.abs(a), -1, .52, aa) * band(b, .17, .82, .05)); L.put(1, band(b, .42, .58, .03))
    elif kind == 'strap':
        x, y = (a * .0098), (b - .5) * .058; L.put(3, band(np.abs(a), -1, .80, .05) * band(b, .035, .80, .012)); m = bolt(); H = .0066; L.put(1, cov(m.sdf(-(y + .0070) / H, x / H) * H, .0005)); rough = np.where((np.abs(a) > .8) | (b > .8), .82, .74); q = b > .82
        h += np.where(q, .00045 * step(.2, -.2, np.sin(b * 260)), .00006 * np.sin(x * 5200) * np.sin(y * 5200)); st = np.minimum(.80 - np.abs(a), .3) * .0098; h += ~q * (.00022 * np.exp(-((st - .0012) / .00035) ** 2) * step(.9, .5, np.abs((y / .0026) % 1 - .5) * 2)); L.put(2, q * band(b, .905, .925, .006) * 0)
    elif kind == 'bind': rough[:] = .85; h += .00018 * np.sin(b * TAU * 60) * (np.abs(a) < .5)
    return L, h, rough


def paint_glove(H, at, P, D, sf, bk, edge, guard):
    """The glove itself. P: open hand (metres), D: 0-3 fingers, 4 thumb, 5 palm, sf: length along the digit, bk: back of the hand, edge: distance to the
    nearest seam, guard: distance to the moulded knuckles. Returns layers, height, roughness."""
    from rider_a_kit import seam, ribs; from rider_a_native import poly
    n = len(P); L = Layers(n); aa = at.px * 1.6; x, y, z = P.T; L.w[:] = 0; L.w[:, 1] = 1; h = np.zeros(n); rough = np.full(n, .84); palm = D == 5; top = palm & bk; fin = D < 4; pg = lambda *q: poly(x, y, np.array(q, float))
    # back of the hand: coloured mesh panel, cut by a dark slash with a light blade and a keyline; everything runs from the outer wrist to the index knuckle
    A = pg((-.0035, -.0195), (.024, -.0290), (.066, -.0385), (.0860, -.0400), (.0925, -.030), (.0965, -.006), (.0915, .016), (.0820, .0390), (.060, .0365), (.028, .0285), (-.0035, .0165)); L.put(0, top * cov(A, aa))
    c, s = math.cos(math.radians(-31)), math.sin(math.radians(-31)); u, v = x * c + y * s, -x * s + y * c                                      # along and across the slash
    fade = halftone(u, v, .0040, np.clip((u - .010) / .062, 0, 1) * step(.040, .030, v)); L.put(1, top * (A < -.0008) * fade * (v > .0185)); sl = lambda v0, w0, w1, u0, u1: np.maximum(np.maximum(np.abs(v - v0 - .10 * (u - .03)) - np.interp(u, [u0, u1], [w0, w1]), u0 - u), u - u1)
    L.put(1, top * cov(sl(.0135, .0032, .0085, -.02, .12), aa)); L.put(2, top * cov(sl(.0155, .0004, .0046, .000, .092), aa)); L.put(3, top * cov(sl(.0070, .0007, .0007, .006, .12), aa) * (A < -.001))
    vent = top & (A < -.0012); d1, _ = dots(x, y, .0033, .00095, .00055); solid = np.clip(L.w[:, 2] + L.w[:, 3], 0, 1); h += vent * d1 * (1 - solid) + .0002 * solid; h += top * (seam(A, x * 1.3 + y, w=.0008, depth=.0005, off=.0022, stitch=.0024, row=1, both=False) + .0005 * step(-.0004, .0006, A))
    # outer edge of the hand and the thumb crotch: stretch ribs, a light flash that shows from the side and from behind
    side = palm & (np.abs(y) > .030) & (x > .004) & (x < .088) & ((A > .0015) | ~bk); q = palm & (y > .026) & ((A > .0030) | ~bk); fl = np.maximum(np.maximum(.020 - x, x - .074), np.abs(z + .0015 - .05 * (x - .05)) - np.interp(x, [.020, .060, .074], [.0010, .0052, .0040])); L.put(2, q * cov(fl, aa)); h += side * ribs(x + .4 * z, .0036, .0005) * (1 - q * cov(fl, aa))
    # fingers: panels sewn along the sides, stretch pleats over the joints, pads with creases and a silicone print on the lever fingers
    for f, (b0, Ls, R, sp) in enumerate(H.FING):
        o = D == f; v_ = (y - b0[1]) * math.cos(math.radians(sp)) - (x - b0[0]) * math.sin(math.radians(sp)); s2 = Ls[0] + Ls[1]
        for j, w_ in ((Ls[0], .0062), (s2, .0048)):
            m = np.clip(1 - np.abs(sf - j) / w_, 0, 1); h += o * bk * .0004 * np.sqrt(m) * np.cos(TAU * (sf - j) / .0026); h -= o * ~bk * .0010 * (np.exp(-((sf - j + .0016) / .0009) ** 2) + .7 * np.exp(-((sf - j - .0022) / .0009) ** 2))
        pad = o & ~bk & (sf > s2 + .003); h += pad * .00035 * step(-.1, .5, np.sin(TAU * (sf + v_) / .0030) * np.sin(TAU * (sf - v_) / .0030))
        if f < 2:
            sil = o & ~bk & (sf > Ls[0] + .004); k = np.abs(((sf + .7 * np.abs(v_)) / .0044) % 1 - .5) - .17; g = sil * step(.05, -.05, k) * step(.0060, .0052, np.abs(v_)) * (np.abs(sf - s2) > .003); L.put(0, g * (f == 0)); h += .0004 * g; rough = np.where(g > .5, .38, rough)
        cap = o & bk & (sf > s2 + .0055); h += o * bk * seam(sf - s2 - .0062 - .25 * np.abs(v_), v_, w=.0006, depth=.0003, off=.0014, stitch=.0022, row=1, both=False)
    # thumb: overlay of tough suede towards the grip, sewn on twice
    th = D == 4; o = np.maximum(.052 - sf, sf - .092); L.put(0, th & ~bk & (o < 0)) if False else None; h += th * ~bk * (.0007 * step(.0004, -.0006, o) + seam(o + .0024, y + z, w=.0005, depth=.0002, off=0, stitch=.0024, row=2, both=False) * (np.abs(o) < .008)) + th * ~bk * (o < -.001) * .00035 * np.sin(TAU * (x + y) / .0030) * np.sin(TAU * (x - y) / .0030)
    # sewn edges of all panels
    dg = D < 5; al = np.where(palm, x + .3 * y, sf); h += -.0008 * np.exp(-(edge / .0007) ** 2) * (dg | palm) + .00042 * np.exp(-((edge - .0016) / .0008) ** 2) + dg * .00022 * np.exp(-((edge - .0030) / .0004) ** 2) * step(.9, .5, np.abs((al / .0024) % 1 - .5) * 2)
    # palm: perforated suede with a silicone chevron print
    pf = palm & ~bk; dm, _ = dots(x, y, .0046, .0009, .0004); ch = np.abs(((x - .6 * np.abs(y - .004)) / .0092) % 1 - .5) - .23; g = pf * step(.05, -.05, ch) * step(.018, .024, x) * step(.086, .080, x) * step(.034, .031, np.abs(y - .003)); h += pf * (dm * (1 - g) + .0005 * g); L.put(0, g); rough = np.where(g > .5, .40, rough)
    # cuff: knitted elastic, a light line at its edge
    cf = palm & (x < .001); h += cf * ribs(np.arctan2(y, z) * .028, .0027, .0007) * step(.001, -.002, x) + palm * seam(x - .0010, y + z, row=1); L.put(2, cf * band(x, -.0435, -.0412, aa)); L.put(0, cf * band(x, -.0395, -.0350, aa))
    # moulded flange that holds the knuckle guard
    fg = (palm | fin) & bk; g = fg * step(.0050, .0041, guard); L.put(1, g); h = h * (1 - g) + g * .0010 + fg * .0002 * np.exp(-((guard - .0061) / .0005) ** 2); rough = np.where(g > .5, .5, rough); ink = np.clip(L.w[:, 0] * 0 + L.w[:, 2] + L.w[:, 3], 0, 1)
    h += .00005 * np.sin(TAU * (x + y) / .0021) * np.sin(TAU * (x - y) / .0021) * (1 - g); return L, h, np.where((ink > .5) & (g < .5) & (rough > .6), .56, rough)


# ---- the whole glove -----------------------------------------------------------------------------------------------------------------
def cuff_fit(G, J, F, b, k):
    """How much the cuff is taken in towards the thumb and towards the little finger (factors of y) so that it sits on this rider's wrist."""
    R, o = G.hand_frame(J, F, 'L', k); t = np.linspace(0, .06, 241); out = []
    for sg in (-1, 1): P = np.stack([0 * t - .050, sg * t, 0 * t], 1) @ R.T + o; ins = t[b.arms(P.astype(F32)) < 0]; out.append(float(np.clip(((ins.max() if len(ins) else 0) + .0026) / .0329, .78, 1)))
    return out


def take_in(y, x, f): return y * (1 + (np.where(y < 0, f[0], f[1]) - 1) * step(-.030, -.046, x))


def build(G, size=1024):
    """Stage `gloves` of rider_a.py; G is that module."""
    from rider_a_hand import Hand; from rider_a_cloth import fit; from rider_a_mesh import Fine, quad_normals; from scipy.ndimage import distance_transform_edt; from scipy.spatial import cKDTree; import rider_a_native as NV; BK = G.BK; log = G.log
    J, E, F, b = G.base(); k = b.s * G.R_.hand / 1.04; H = type('Glove', (RaceHand, Hand), {})(); m = H.template(); n = len(m.V); Q = m.Q; f = Fine(Q, n, 2); poses = dict(fist=(H.FIST, H.THUMB_FIST, True), open=(H.RELAX, H.THUMB_OPEN, False)); low, hi, pl = {}, {}, {}
    dig = m.key('dig').astype(int); log('gloves', len(Q), 'quads, flipped', H.badq)
    for nm, (a, t, g) in poses.items():
        X = f.C @ H.pose(a, t, g); fn = lambda P: H.solid(P, a, t, grip=g)
        for _ in range(2): d = ev(fn, X); gr = grad(fn, X, 4e-4); X = X - gr * np.clip(d / np.maximum((gr * gr).sum(1), .3), -.0012, .0012)[:, None]
        hi[nm] = (X, quad_normals(X, f.Q)); low[nm] = fit(f, m, X, .05, .4); pl[nm] = plates(H, a, t, g)
    # one mesh: glove first, then the moulded parts
    lows = {nm: [p.low() for p in pl[nm]] for nm in poses}; PL = pl['fist']; ab = np.zeros((n, 2)); which = np.full(len(Q), -1); QA = [Q]; off = n; dens = [np.ones(len(Q))]; VV = {nm: [low[nm]] for nm in poses}; pv = []
    for i, (X, q, uv) in enumerate(lows['fist']): QA.append(q + off); [VV[nm].append(lows[nm][i][0]) for nm in poses]; which = np.concatenate([which, np.full(len(q), i)]); ab = np.vstack([ab, uv]); dens.append(np.full(len(q), PL[i].dens)); pv.append(off); off += len(X)
    QA = np.vstack(QA); VV = {nm: np.vstack(v) for nm, v in VV.items()}; T0, qi, ci = m.tris(low['fist']); nq = len(Q); q2 = QA[nq:]; T = np.vstack([T0, np.concatenate([q2[:, [0, 1, 2]], q2[:, [0, 2, 3]]])]); qi = np.concatenate([qi, np.tile(np.arange(nq, len(QA)), 2)]); ci = np.vstack([ci, np.tile([0, 1, 2], (len(q2), 1)), np.tile([0, 2, 3], (len(q2), 1))])
    N = {nm: smooth_wrap(vnormals(VV[nm], T), VV['fist'], n) for nm in poses}; dens = np.concatenate(dens); back = np.concatenate([np.cross(m.V[Q[:, 2]] - m.V[Q[:, 0]], m.V[Q[:, 3]] - m.V[Q[:, 1]])[:, 2] > 0, np.zeros(len(q2), bool)]); isl0 = None
    flat = np.vstack([m.V, VV['fist'][n:] + [0, 0, .3]]); u0 = BK.unwrap(flat, QA, np.array(H.seams()), size, margin=4, pack=False); il = BK.islands(QA, u0); isb = np.array([back[(il == i) & (which < 0)].mean() > .5 if ((il == i) & (which < 0)).any() else False for i in range(il.max() + 1)]); part = np.concatenate([m.part, np.full(len(q2), 'plate')])
    dens[:nq] = np.where(isb[il[:nq]], 1.28, np.where(part[:nq] == 'th', .85, .80)); uvq = BK.unwrap(flat, QA, np.array(H.seams()), size, margin=4, scale=dens); uvc = uvq[qi[:, None], ci]; at = BK.Atlas(size, VV['fist'], T, N['fist'], uvc); q = qi[at.t]; log('gloves', len(np.unique(il)), 'charts,', len(T), 'triangles, texel', round(at.px * 1000, 2), 'mm')
    base = which[q] < 0; cs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float); st = np.einsum('nk,nkj->nj', at.b[base], cs[ci[at.t[base]]]); qb = q[base]; S = lambda A: f.sample(A, qb, st[:, 0], st[:, 1]); P0 = S(f.C @ m.V); pt = m.part[qb]; D = np.full(len(qb), 5); D[pt == 'th'] = 4
    for i in range(4): D[pt == 'f%d' % i] = i
    sf = np.zeros(len(qb))
    for i in range(4): p_, d_, _ = H.chain(i, H.OPEN[i]); L_ = H.FING[i][1]; o = D == i; X_ = P0[o]; c = [(X_ - p_[j]) @ d_[j] for j in range(3)]; sf[o] = np.where((X_ - p_[1]) @ nrm(d_[0] + d_[1]) < 0, c[0], np.where((X_ - p_[2]) @ nrm(d_[1] + d_[2]) < 0, L_[0] + c[1], L_[0] + L_[1] + c[2]))
    TJ = H.THUMB_OPEN; o = D == 4; dd, tt = nearest_on_polyline(P0[o].astype(F32), np.array(TJ)); sf[o] = np.interp(tt, np.arange(4), np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.array(TJ), axis=0), axis=1))])); bk = isb[il[qb]]
    on = np.zeros((size, size), bool); on[at.row, at.col] = True; px_ = 1 / np.sqrt(np.linalg.norm(np.cross(at.gu, at.gv), axis=1)) / size; edge = (distance_transform_edt(on)[at.row, at.col] * px_)[base]; edge = np.where(P0[:, 0] < -.044, 1, edge)
    Xf, Nf = hi['fist']; fin = [p.fine() for p in PL]; foot = np.vstack([p.pos(*(g.ravel() for g in np.meshgrid(np.linspace(-1, 1, 51), np.linspace(0, 1, 91))), sub=1e-9)[0] for p in PL if p.kind.startswith('pod')]); guard = cKDTree(foot).query(S(Xf))[0]
    La, ha, ra = paint_glove(H, SubAtlas(at, base), P0, D, sf, bk, edge, guard); NN = len(at.t); mask = np.zeros((NN, 4), F32); h, rough, nh, Pt = np.zeros(NN), np.zeros(NN), at.N.copy(), at.P.copy(); mask[base], h[base], rough[base], nh[base], Pt[base] = La.w, ha, ra, BK.unit(S(Nf)), S(Xf); uvt = at.corner(ab[T])
    # the closing column of the ring runs to b = 1, not back to 0
    for i, p in enumerate(PL): o = which[q] == i; a_, b_ = uvt[o, 0], uvt[o, 1]; l_, h_, r_ = paint_plate(p.kind, a_, b_, len(a_)); mask[o], h[o], rough[o], nh[o], Pt[o] = l_.w, h_, r_, unit(look(fin[i][1], a_, b_)), look(fin[i][0], a_, b_)
    nh = at.bump(nh, h); vs, ts, off = [Xf], [G.tri(f.Q)], len(Xf)
    for X, _, t in fin: vs.append(X.reshape(-1, 3)); ts.append(t + off); off += X.shape[0] * X.shape[1]
    bvh = NV.BVH(np.vstack(vs), np.vstack(ts)); aot = np.clip(BK.low_ao(at, bvh, size // 2, 64, .022, .0006, Pt, at.N) ** 1.15, 0, 1); ao = G.smooth_f(f, NV.BVH(Xf, G.tri(f.Q)).ao(Xf, Nf, 48, .035, .0012), 2)[:n]; log('gloves baked', round(float(aot.mean()), 2))
    LL = Layers(NN); LL.w = mask; groove = np.clip(1 + np.minimum(h, 0) / .0010, .45, 1); img = dict(mask=at.texture(LL.mask()), normal=at.normal_texture(nh), orm=at.texture(np.stack([aot * groove, rough, 0 * aot], 1), size // 2)); vi, uv, Ti = BK.split(VV['fist'], T, uvc); acc = {k_: [] for k_ in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W', 'oR', 'oRn', 'oL', 'oLn')}; off = 0
    col = np.concatenate([.42 + .58 * np.clip(ao, 0, 1) ** 1.1, np.full(len(ab) - n, .94)]); x = np.concatenate([m.V[:, 0], VV['fist'][n:, 0]])[vi]; x = np.where(vi < n, x, np.where(x < .02, x, .1))
    if G.R_.top.get('sleeve') == 1.0:                                       # a tight jersey cuff lies over the glove: its hidden end is drawn in
        for V_ in VV.values(): q = V_[:, 0] < -.012; V_[q, 1:] *= (1 - .20 * step(-.0185, -.028, V_[q, :1])); V_[:, 0] = np.where(q & (V_[:, 0] < -.040), V_[:, 0] * .5 - .020, V_[:, 0])
    else:
        cf = cuff_fit(G, J, F, b, k)
        for V_ in VV.values(): V_[:, 1] = np.where(V_[:, 0] < -.028, take_in(V_[:, 1], V_[:, 0], cf), V_[:, 1])
    for S_ in 'RL':
        R, o = G.hand_frame(J, F, S_, k); Rn = R / k; toW = lambda X: X @ R.T + o; V1, V2 = toW(VV['fist'])[vi], toW(VV['open'])[vi]; n1, n2 = N['fist'][vi] @ Rn.T, N['open'][vi] @ Rn.T; fa = step(-.004, -.034, x); J_ = np.zeros((len(vi), 4), int); W_ = np.zeros((len(vi), 4)); J_[:, 0], J_[:, 1] = G.BI['hand' + S_], G.BI['foreArm' + S_]; W_[:, 0], W_[:, 1] = 1 - fa, fa
        c = col[vi]; acc['V'].append(V1); acc['N'].append(n1); acc['T'].append((Ti if np.linalg.det(Rn) > 0 else Ti[:, ::-1]) + off); acc['UV'].append(uv); acc['COL'].append(np.stack([c, c, c, 0 * c], 1)); acc['J'].append(J_); acc['W'].append(W_); z0 = np.zeros_like(V1)
        for t in 'RL': acc['o' + t].append(V2 - V1 if t == S_ else z0); acc['o' + t + 'n'].append(n2 - n1 if t == S_ else z0)
        off += len(vi)
    a = {k_: np.concatenate(v) for k_, v in acc.items()}; G.put('part_gloves', dict(name='PAINT_Gloves', targets=('openR', 'openL'), prims=[dict(mat='PAINT_Gloves', M=dict(openR=(a['oR'], a['oRn']), openL=(a['oL'], a['oLn'])), **{k_: a[k_] for k_ in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W')})], img=img, flat=dict(V=VV, N=N, T=Ti, vi=vi, uv=uv))); log('gloves done', len(a['T']), 'triangles')


class SubAtlas:
    """What the paint needs to know of an atlas, for some of its texels."""
    def __init__(self, at, m): self.px = at.px


def smooth_wrap(N, V_, n):
    """Vertices of the moulded parts that share a place share a normal (the ring closes on itself)."""
    k = np.round(V_[n:] * 2e5).astype(np.int64); _, i = np.unique(k, axis=0, return_inverse=True); i = i.ravel(); S = np.stack([np.bincount(i, N[n:, c]) for c in range(3)], 1); o = N.copy(); o[n:] = unit(S)[i]; return o
