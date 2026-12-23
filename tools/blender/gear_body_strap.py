"""Shoulder straps and buckles of the chest protectors, measured on the body: above the collar bones the flat charts of gear_body_relief.py are stretched crosswise (1.7 : 1), so a strap drawn there
gets wide, slanted and angular. A Strap knows its middle line on Kaan's shell in true millimetres; outline, padding, webbing and buckle are placed by (t = way along it, s = across, + towards the arm)."""
import math
import numpy as np
import scipy.ndimage as ndi
from scipy.interpolate import LinearNDInterpolator
from gear_body_base import *
from gear_body_relief import quarter_back, unit, sstep, ccw, off, spline

SHOULDER = 134.0                                                               # mm from the middle of the body to the strap on top of the shoulder


class Strap:
    D = np.arange(-51.0, 51.1, 3.0)

    def __init__(self, side, start, top=SHOULDER):
        """side: front or back chart; start: chart point below the plate where the strap begins."""
        self.side = side; self.q = quarter if side == 'front' else quarter_back; sh = shell('torso', 'kaan'); X = lambda p: sh.at(p, 7.0, side)[0]; A = X([start])[0]; xa, za = abs(A[0]), abs(A[2])
        way = lambda x: top - (top - za) * np.clip(np.abs(x) / xa, 0, 1.3) ** 2                                     # seen from above: straight over the shoulder, then in a soft bow to the plate
        c = np.array([245.0, 418.0]); a0 = math.degrees(math.atan2(start[1] - c[1], start[0] - c[0])); th = np.radians(np.linspace(a0, 72, 170)); rho = np.arange(40.0, 215.0, 1.5); E = np.stack([np.cos(th), np.sin(th)], 1); G = c + E[:, None] * rho[None, :, None]; Z = X(G.reshape(-1, 2)); f = (np.abs(Z[:, 2]) - way(Z[:, 0])).reshape(len(th), -1)
        P = []
        for i in range(len(th)):
            k = np.nonzero((f[i, :-1] > 0) & (f[i, 1:] <= 0))[0]
            if len(k): k = k[-1] if not P else k[np.argmin(np.linalg.norm(G[i, k] - P[-1], axis=1))]; w = f[i, k] / (f[i, k] - f[i, k + 1]); P.append(G[i, k] * (1 - w) + G[i, k + 1] * w)
        P = np.array(P); P[0] = start; P = np.stack([ndi.gaussian_filter1d(P[:, k], 5, mode='nearest') for k in (0, 1)], 1); qv = np.array([self.q(v) for v in P[:, 1]]); n = np.nonzero(P[:, 0] >= qv)[0]; n = n[0] if len(n) else len(P) - 1; w = np.clip((qv[n - 1] - P[n - 1, 0]) / ((P[n, 0] - qv[n]) - (P[n - 1, 0] - qv[n - 1])), 0, 1); e = P[n - 1] * (1 - w) + P[n] * w; P = np.vstack([P[:n], e, e + [12, 0], e + [24, 0], e + [36, 0], e + [48, 0]])
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X(P), axis=0), axis=1))]; self.t = np.arange(0, l[-1], 2.0); P = np.stack([np.interp(self.t, l, P[:, k]) for k in (0, 1)], 1); P = np.stack([ndi.gaussian_filter1d(P[:, k], 4, mode='nearest') for k in (0, 1)], 1); self.end = float(np.interp(1.0, [0, 1], [0, l[n]])); self.P = P
        C, N = sh.at(P, 7.0, side); T = unit(np.gradient(C, axis=0)); L = unit(np.cross(T, N)); L *= np.sign(L[:, 2:3] * C[:, 2:3]); U = np.zeros((len(P), len(self.D), 2)); m = len(self.D) // 2; U[:, m] = P
        for sg in (1, -1):
            p = P.copy()
            for j in range(1, m + 1):
                for _ in range(2):                                             # a small step, half in each round
                    x0 = X(p); a, b = X(p + [.6, 0]) - x0, X(p + [0, .6]) - x0; J = np.stack([a, b], -1) / .6; d = np.einsum('nij,nj->ni', np.linalg.pinv(J), L * sg * 1.5); p = p + d
                U[:, m + sg * j] = p
        self.U = np.stack([ndi.gaussian_filter(U[..., k], [2, 0], mode='nearest') for k in (0, 1)], -1); self._f = None

    def at(self, t, s):
        """Chart points."""
        t, s = np.broadcast_arrays(np.asarray(t, float), np.asarray(s, float)); i, j = t.reshape(-1) / 2.0, (s.reshape(-1) - self.D[0]) / 3.0; return np.stack([ndi.map_coordinates(self.U[..., k], [i, j], order=1, mode='nearest') for k in (0, 1)], 1)

    def of(self, q):
        """(t, s) of chart points; far away: s = 99."""
        if self._f is None: n = self.U.shape[:2]; self._f = LinearNDInterpolator(self.U.reshape(-1, 2), np.stack([np.repeat(self.t, n[1]), np.tile(self.D, n[0])], 1))
        r = self._f(np.asarray(q, float)); r[np.isnan(r[:, 0])] = (-99, 99); return r

    # ---- edges: neck side a(t), arm side b(t), mm from the middle line; from t = far on both are w
    def shape(self, w, neck, arm, far=100.0, pad=3.2, sewn=60.0, blend=(58, 86)):
        """neck = (t, mm beside the middle line) where the neck line begins, arm = the same for the arm hole."""
        g = lambda e: (lambda t: w + max(0.0, e[1] - w) * np.clip((far - t) / (far - e[0]), 0, 1.15) ** 2); self.w, self.a, self.b, self.far, self.pad, self.sewn, self.neck, self.arm, self.blend = w, g(neck), g(arm), far, pad, sewn, neck, arm, blend
        c = np.zeros(len(self.t))                                               # shortest bend of the four riders decides how long the triangles may be
        for r in RIDERS:
            for s in (-.8 * w, 0, .8 * w):
                C = shell('torso', r).at(self.at(self.t, s), 9.0, self.side)[0]; C = np.stack([ndi.gaussian_filter1d(C[:, k], 2.5) for k in range(3)], 1); T = unit(np.gradient(C, axis=0)); c = np.maximum(c, np.linalg.norm(np.gradient(T, axis=0), axis=1) / 2.0)
        self.L = ndi.gaussian_filter1d(np.clip(np.sqrt(8 * .32 / np.maximum(c, 1e-4)), 9.5, 28.0), 2); k = np.r_[0, np.cumsum(2.0 / self.L)]; self.n = lambda t: np.interp(t, np.r_[self.t, self.t[-1] + 2], k); e = float(self.n(self.end)); m = np.arange(int(e)) + e % 1; self.rows = np.interp(m, k, np.r_[self.t, self.t[-1] + 2]); return self

    def outline(self, p0, p1, half):
        """Vest half from the neck line p0 and the arm hole p1: the strap runs on past the middle of the shoulder. -> outline"""
        t0 = self.neck[0]; e = self.end + 34; ta, tb = np.arange(t0 + 34, e, 5.0), np.arange(e, 121, -5.0); A = self.at(ta, -self.a(ta)); B = self.at(tb, self.w); c = self.at(t0, -self.a(t0))[0]
        q0, q1 = np.array(p1[0][:2], float), self.at(118, self.w)[0]; l = np.linalg.norm(q1 - q0); d0, d1 = unit(q0 - np.array(p1[1][:2], float)) * l, unit(self.at(123, self.w)[0] - q1) * l; x = np.linspace(0, 1, 18)[:, None]; C = (2 * x ** 3 - 3 * x * x + 1) * q0 + (x ** 3 - 2 * x * x + x) * d0 + (3 * x * x - 2 * x ** 3) * q1 + (x ** 3 - x * x) * d1          # the arm hole runs into the strap in one curve
        r = self.of(C); r = r[r[:, 0] > 0]; r = r[np.argsort(r[:, 0])]; self.b = lambda t: np.interp(t, r[:, 0], r[:, 1]); P = half([*p0, (*c, 24), *[(*q, 0) for q in A], *[(*q, 0) for q in B], *[(*q, 0) for q in C[::-1]], *p1[1:]])
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1))]; x = np.arange(0, l[-1], 1.5); P = np.stack([np.interp(x, l, np.r_[P[:, k], P[0, k]]) for k in (0, 1)], 1); Q = np.stack([ndi.gaussian_filter1d(P[:, k], 5.0, mode='wrap') for k in (0, 1)], 1); w = (sstep(430, 450, P[:, 1]) * sstep(14, 40, np.abs(P[:, 0])))[:, None]; return P * (1 - w) + Q * w

    def field(self, r):
        """(t, s) for every pixel of a relief."""
        z = 5; u, v = r.u[::z].astype(float), r.v[::z].astype(float); g = self.of(np.stack(np.meshgrid(u, v, indexing='ij'), -1).reshape(-1, 2)).reshape(len(u), len(v), 2); ii, jj = np.meshgrid(np.arange(len(r.u)) / z, np.arange(len(r.v)) / z, indexing='ij'); self.T, self.S = (ndi.map_coordinates(g[..., k], [ii, jj], order=1, mode='nearest').astype(np.float32) for k in (0, 1)); r.strap = self; return self

    def edge(self, q, d):
        """Signed distance in true millimetres on the strap, the chart's own one below it."""
        t, s = self.T[q], self.S[q]; w = sstep(*self.blend, t) * (np.abs(s) < 50); return np.where(w > 0, d * (1 - w) + np.maximum(-self.a(t) - s, s - self.b(t)) * w, d).astype(np.float32)

    def dome(self, q):
        """Height of the padding above the foam."""
        t, s = self.T[q], self.S[q]; a, b = self.a(t), self.b(t); x = np.where(s < 0, -s / a, s / b); return self.pad * np.clip(1 - x * x, 0, 1) * sstep(self.sewn, self.sewn + 14, t)

    def thin(self, Q, hmax=24.0, turn=26.0, nmin=6):
        """thin() of gear_body_base.py that also sees how strongly the strap is bent on the body."""
        Q = np.asarray(Q, float); d = np.roll(Q, -1, 0) - Q; l = np.linalg.norm(d, axis=1); k = l > 1e-6; Q, d, l = Q[k], d[k], l[k]; a = np.arctan2(d[:, 1], d[:, 0]); t = np.degrees(np.abs((a - np.roll(a, 1) + math.pi) % (2 * math.pi) - math.pi)); r = self.of(Q); n = self.n(r[:, 0]); g = np.abs(np.roll(n, -1) - n) * ((r[:, 0] > 0) & (np.roll(r[:, 0], -1) > 0))
        c = np.r_[0, np.cumsum(np.maximum(l / hmax, g) + np.roll(t, -1) / turn * np.where(r[:, 0] > self.far, .3, np.where(r[:, 0] > 5, 1.5, 1)))]; n = max(nmin, int(math.ceil(c[-1]))); s = np.linspace(0, c[-1], n + 1)[:-1]; P = np.vstack([Q, Q[:1]]); return np.stack([np.interp(s, c, P[:, i]) for i in (0, 1)], 1)

    def close(self, Q, n=7):
        """Right half of the outline, cut off in the middle of the shoulder by a row of points that both halves share."""
        r = self.of(Q); k = (r[:, 0] > self.end - 4) & (np.abs(r[:, 1]) < 50); i = np.nonzero(k)[0]; i0, i1 = i[0], i[-1]; s = np.linspace(-self.w, self.w, n); s = s if r[i0 - 1, 1] < 0 else s[::-1]; row = self.at(np.full(n, self.end), s); return np.vstack([Q[:i0], row, Q[i1 + 1:]]), np.arange(i0, i0 + n)

    def inner(self):
        """Free points on the strap."""
        return np.vstack([self.at(np.full(3, t), np.array([-.5, 0, .5]) * self.w) for t in self.rows if t > self.sewn])

    def meets(self, P): r = self.of(np.c_[np.abs(P[:, 0]), P[:, 1]]); return (np.abs(r[:, 0] - self.end) < .8) & (np.abs(r[:, 1]) < self.w + 2)

    # ---- what lies on it
    def web(self, r, t0, t1, w=25.0, mm=1.3, stripe=(8.2, 2.0, 2), code='k', box=(16.0, 3.0), edge=.8):
        """Woven strap, sewn on with a box of stitches at its end; in the pictures only, no triangles."""
        t, s = self.T, self.S; e = np.maximum(np.maximum(np.abs(s) - w / 2, t0 - t), t - t1); i, j = np.nonzero(e < 5); q = slice(i.min(), i.max() + 1), slice(j.min(), j.max() + 1); e, t, s = e[q], t[q], s[q]; H = r.H[q].copy(); base = H + r.E[q]; Z = base + mm - edge * np.clip(1 + e / edge, 0, 1) ** 2 - np.maximum(e, 0) * 5; m = (Z > H) & (e < 3); r.H[q] = np.where(m, Z, H); r.E[q] = np.where(m, base - Z, r.E[q])
        a = r.cov(e) * m; r.paint(a, code, .80, q); r.O[q] += (1 - r.O[q]) * a; r.wearable[q] *= 1 - a; r.weave(q, a, t, s, w, 2.3, .05, stripe, True); r.O[q] *= 1 - .45 * np.clip(1 - np.maximum(e, 0) / 2.2, 0, 1) * (e > 0)
        if box: a0, a1, y = t1 - box[0], t1 - box[1], w / 2 - 4.5; self.sew(r, q, [(a0, -y), (a1, -y), (a1, y), (a0, y), (a0, -y), (a1, y), (a1, -y), (a0, y)], a, code=(stripe[2], .8))
        return self

    def sew(self, r, q, L, m, step=3.0, code=None):
        t, s = self.T[q], self.S[q]; D = np.full(t.shape, 99.0); Y = np.zeros(t.shape); o = 0.0
        for (x0, y0), (x1, y1) in zip(L[:-1], L[1:]): l = math.hypot(x1 - x0, y1 - y0); f = np.clip(((t - x0) * (x1 - x0) + (s - y0) * (y1 - y0)) / l / l, 0, 1); d = np.hypot(t - x0 - f * (x1 - x0), s - y0 - f * (y1 - y0)); k = d < D; D = np.where(k, d, D); Y = np.where(k, o + f * l, Y); o += l
        r.seam(q, D, Y, m, step, code, .6, .3)

    def pillows(self, r, t0, pitch=17.0, mm=1.5, rim=8.0):
        """The padding is quilted across: soft rolls with a seam between them, spaced from the middle of the shoulder so that front and back go on evenly."""
        t, s = self.T, self.S; i, j = np.nonzero((t > t0) & (np.abs(s) < self.w)); q = slice(i.min(), i.max() + 1), slice(j.min(), j.max() + 1); t, s = t[q], s[q]; x = (t - self.end) / pitch + .5; n = np.round(x); d = np.abs(x - n) * pitch; m = np.clip((self.w - rim - np.abs(s)) / 5, 0, 1) * np.clip((t - t0) / 3, 0, 1); z = -mm * np.clip(1 - d / (pitch * .5), 0, 1) ** 2.6 * m; r.H[q] += z; r.E[q] -= z; r.O[q] *= 1 - .45 * m * np.clip(1 - d / 3.2, 0, 1) ** 1.5; r.seam(q, d, s, np.clip(m * 3, 0, 1), 3.6, None, .55, .25)

    def shade(self, r, t0, t1, y, w=25.0, dark=.55, far=7.0):
        """Shadow of a buckle on the cloth beside the webbing."""
        t, s = self.T, self.S; e = np.hypot(np.maximum(np.maximum(t0 - t, t - t1), 0), np.maximum(np.abs(s) - y, 0)); q = (e < far) & (np.abs(s) > w / 2 + .1) & (t > 0); r.O[q] *= 1 - dark * (1 - e[q] / far) ** 1.5

    def join(self, r):
        """Seam across, where the strap is sewn to the vest."""
        t, s = self.T, self.S; i, j = np.nonzero((np.abs(t - self.sewn) < 8) & (np.abs(s) < 60)); q = slice(i.min(), i.max() + 1), slice(j.min(), j.max() + 1); t, s = t[q], s[q]; m = np.clip((r.dist[q] + 6.5) / -1.0, 0, 1) * (np.abs(s) < 60); d = np.abs(t - self.sewn); z = -1.1 * np.clip(1 - d / 2.0, 0, 1) ** 1.5 * m; r.H[q] += z; r.E[q] -= z; r.O[q] *= 1 - .5 * m * np.clip(1 - d / 2.6, 0, 1); r.seam(q, np.abs(t - self.sewn - 3.4), s, m, 3.6, None, .55, .25)

    def region(self, t0, w=42.0): t = np.arange(t0, self.end + 30, 8.0); return ccw(np.vstack([self.at(t, -w), self.at(t[::-1], w)]))


# ------------------------------------------------------------------------------------------------------------------ buckles
def rp(P):
    """Closed outline from corners (x, y, radius, pieces of its arc)."""
    C = np.array([p[:2] for p in P], float); o = []
    for i, (x, y, r, n) in enumerate(P):
        p = C[i]; a, b = unit(C[i - 1] - p), unit(C[(i + 1) % len(C)] - p); th = math.acos(float(np.clip(a @ b, -1, 1)))
        if r <= 0 or th > math.pi - .05: o.append(p); continue
        l = r / math.tan(th / 2); c = p + unit(a + b) * r / math.sin(th / 2); u, v = p + a * l - c, p + b * l - c; t0 = math.atan2(u[1], u[0]); dt = (math.atan2(v[1], v[0]) - t0 + math.pi) % (2 * math.pi) - math.pi; o += [c + r * np.array([math.cos(t0 + dt * k / n), math.sin(t0 + dt * k / n)]) for k in range(n + 1)]
    return ccw(np.array(o))


both = lambda h: rp([*h, *[(-x, y, r, n) for x, y, r, n in h[::-1]]])           # right half from top to bottom -> whole outline
slot = lambda x, y0, y1: np.array([(-x, y0), (x, y0), (x, y1), (-x, y1)], float)


class Buckle:
    """Plastic parts of real triangles on a strap, with the webbing running through. Own coordinates in mm: x across the strap, y along it, z above it. They take their colour from plain patches of the sheet, so nothing is blurred close up."""
    def __init__(self, S): self.S = S; self.p, self.b = Part('torso', 'front'), Part('torso', 'front')

    def patch(self, i): return lambda q: np.tile([1 - 7 / self.S.W, (16 * i + 7) / self.S.H], (len(q), 1))

    def block(self, out, z, base=0.0, c=1.2, drop=None, holes=(), patch=2, k=.5, hole=(.8, .7), wall=True): plate(self.p, out, z, base, holes=holes, raw=True, size=0, uv=self.patch(patch), prof=[(c, 0.0), (0.0, drop or c * .85)] if wall else [(c, 0.0)], hole_prof=[(hole[0], 0.0), (0.0, hole[1])], wall_k=k)

    def band(self, pts, w, th=1.3, start=0):
        """pts: (y, height of the upper side, brightness); start: the end (0 or -1) where it lies on the strap, from there on its picture goes on evenly."""
        y, z, k = np.array(pts, float).T; l = np.r_[0, np.cumsum(np.hypot(np.diff(y), np.diff(z)))]; Y = y[0] + l if start == 0 else y[-1] - (l[-1] - l); n = len(y); f = [t for i in range(n - 1) for t in ((i, n + i, n + i + 1), (i, n + i + 1, i + 1))]; x = w / 2; a = np.full(n, x); P = self.b
        for g, (x0, z0, x1, z1, k1) in enumerate(((-a, z, a, z, 1), (a, z, a + .2, z - th, .6), (-a - .2, z - th, -a, z, .6))): o = P.add(np.r_[np.c_[x0, y], np.c_[x1, y]], np.r_[z0, z1], np.r_[np.c_[x0, Y], np.c_[x1, Y]], f, g + 10 * int(P.G.max() // 10 + 1 if len(P.G) and g == 0 else (P.G.max() // 10 if len(P.G) else 0)), np.r_[k * (1 if g < 2 else k1), k * (1 if g == 2 else k1)])

    def put(self, item, r, at, k=1.0, weights=None, fit=None, near=30.0, far=40.0):
        """at(x, y) -> chart; k: size."""
        hb = float(np.median(r.high(at(np.array([-9, 0, 9, -9, 0, 9.0]) * k, np.array([-22, -22, -22, 18, 18, 18.0]) * k)))); n = 0
        for P, rigid in ((self.p, 1.0), (self.b, 0.0)):
            if not len(P.F): continue
            q = at(P.Q[:, 0] * k, P.Q[:, 1] * k); h = hb + P.H * k; U = P.U
            if P is self.b: w = 1 - sstep(near, far, np.abs(P.Q[:, 1])); h = P.H * k + r.high(q) * (1 - w) + hb * w; U = r.uv(at(P.U[:, 0] * k, P.U[:, 1] * k))
            for sg in (1, -1): m = item.part('torso', r.side, rigid=rigid, weights=weights, centre=at(np.zeros(1), np.zeros(1))[0] * [sg, 1]); m.baked = True; m.fit = fit; m.add(q * [sg, 1], h, U, P.F if sg > 0 else P.F[:, ::-1], 0, P.K); m.G = P.G.copy(); n += len(P.F)
        print('   buckle', n, 'triangles on both sides', flush=True); return self


def side_release(S, w=25.0):
    """Side release buckle: housing with a bar for the sewn strap, tongue with two prongs that show in the side windows, ladder bars for the strap from below."""
    B = Buckle(S); x = w / 2
    B.block(both([(15.4, 25, 3.0, 3), (17.4, 14.2, 1.3, 1), (12.2, 12.4, 1.4, 1), (12.2, .4, 1.4, 1), (17.2, -1.4, 1.4, 1), (16.0, -8.2, 1.8, 2)]), lambda q: 8.4 - 2.0 * sstep(13, 17.5, q[:, 1]), .8, 1.3, 1.1, [slot(13.3, 16.8, 21.0)])
    B.block(both([(5.2, 10.6, 1.4, 1), (7.4, -4.4, 1.4, 1)]), 9.2, 8.3, .9, .85, wall=False)
    for s in (1, -1): B.block(rp([(s * a, b, r, n) for a, b, r, n in ((12.4, 1.5, 0, 1), (16.8, 1.9, 1.2, 1), (19.4, 6.0, 2.6, 2), (18.4, 11.4, 1.4, 1), (12.4, 11.4, 0, 1))]), 7.0, 1.0, 1.0, .9, patch=3)
    B.block(both([(9.8, -7.4, 0, 1), (9.8, -10.4, 0, 1)]), 5.2, 1.0, .5, .5)
    B.block(both([(16.8, -9.6, 1.8, 1), (17.3, -32.0, 3.6, 3)]), lambda q: 6.8 + 1.0 * sstep(-26, -30, q[:, 1]) + .5 * sstep(-14, -10.5, q[:, 1]), 1.5, 1.2, 1.0, [slot(13.3, -17.2, -12.8), slot(13.3, -26.2, -21.8)])
    B.band([(-39, -.5, 1), (-35, 1.0, 1), (-31, 1.4, .8), (-27, 1.7, .45), (-25.2, 3.0, .6), (-22.9, 7.4, .9), (-21.2, 8.3, 1), (-17.8, 8.3, 1), (-16.1, 7.4, .9), (-14.2, 3.0, .5), (-12.4, 1.4, .3)], w)
    B.band([(17.3, 1.8, .3), (18.6, 4.6, .55), (20.4, 7.3, .9), (22.2, 8.0, 1), (24.6, 7.7, 1), (27.4, 6.2, .95), (31, 3.9, .9), (35, 1.6, .95), (40, -.5, 1)], w, start=-1); return B


def ladder(S, w):
    """Plain frame with a middle bar: the strap comes up through one window, over the bar and down again."""
    B = Buckle(S); x = w / 2 + 4.4; B.block(rp([(-x, -13.4, 3.0, 2), (x, -13.4, 3.0, 2), (x, 13.4, 3.0, 2), (-x, 13.4, 3.0, 2)]), 5.4, -.6, 1.3, 1.1, [slot(w / 2 + .7, -9.2, -3.0), slot(w / 2 + .7, 3.0, 9.2)]); B.band([(-10.5, .2, .4), (-8.0, 1.2, .5), (-4.0, 5.6, .9), (-2.4, 6.8, 1), (2.4, 6.8, 1), (4.0, 5.6, .9), (8.0, 1.2, .5), (10.5, .2, .4)], w - .6); return B
