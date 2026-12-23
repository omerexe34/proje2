"""Geometry engine of the headgear kit (used by gear_head.py; see there for how to run).

Everything is modelled in the game's axes (X forward, Y up, Z = rider's right) and in MILLIMETRES around the head centre.

Idea: a shell is an implicit surface F(p) = 0, looked at along rays (from the head centre, from an axis, ...). That gives a 2D
parameter domain "q" in which vents, ports, creases and panels are plain outlines. The domain is triangulated with those outlines
as constraints, so every vertex sits exactly on the designed surface and carries its exact normal; bevels and vent walls are extra
loops with their own normals. Result: few triangles, crisp but soft edges and perfectly clean reflections.
"""
import math
import numpy as np
try:
    import bpy  # noqa: F401  (makes mathutils importable)
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.geometry import delaunay_2d_cdt
except ImportError:                                            # a machine without Blender: enough for the helmets of gear_head_make.py
    Vector, BVHTree = tuple, None

    def delaunay_2d_cdt(V, E, F, kind, eps, ids):
        """Cuts one closed outline (points in order) into triangles, ear by ear."""
        Q = [tuple(v) for v in V]; n = len(Q); side = lambda a, b, c: (Q[b][0] - Q[a][0]) * (Q[c][1] - Q[a][1]) - (Q[b][1] - Q[a][1]) * (Q[c][0] - Q[a][0]); L = list(range(n)); T = []
        if sum(Q[i][0] * Q[(i + 1) % n][1] - Q[(i + 1) % n][0] * Q[i][1] for i in range(n)) < 0: L.reverse()
        while len(L) > 3:
            best = None
            for k in range(len(L)):
                a, b, c = L[k - 1], L[k], L[(k + 1) % len(L)]; s = side(a, b, c)
                if s <= 0 or any(side(a, b, p) >= 0 and side(b, c, p) >= 0 and side(c, a, p) >= 0 for p in L if p not in (a, b, c)): continue
                q = s / max((Q[c][0] - Q[a][0]) ** 2 + (Q[c][1] - Q[a][1]) ** 2, 1e-12)          # fat ears first
                if best is None or q > best[0]: best = q, k
            k = best[1] if best else 0; T.append((L[k - 1], L[k], L[(k + 1) % len(L)])); L.pop(k)
        T.append(tuple(L)); return Q, E, T, [[i] for i in range(n)], [], []
from scipy.spatial import Delaunay, cKDTree

RAD = math.pi / 180


# ---------------------------------------------------------------------------------------------------------------- fields
def smax(a, b, k):
    """Smooth maximum (intersection), C2; k = width of the blend in mm."""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.maximum(a, b) + h * h * h * k / 6


def smin(a, b, k):
    return -smax(-a, -b, k)


def sell(p, c, r, n=2.0):
    """Superellipsoid as an approximate distance (exact to first order at the surface). n: exponent or (nx, ny, nz)."""
    x = np.abs(p - np.asarray(c, float)) / np.asarray(r, float)
    n = np.broadcast_to(np.asarray(n, float), (3,))
    if np.all(n == n[0]):
        e = n[0]
        s = np.sum(x ** e, axis=-1) + 1e-12
        g = s ** (1 / e)
        dg = (s ** (1 / e - 1))[..., None] * x ** (e - 1) / np.asarray(r, float)
    else:                                                    # mixed exponents: use the level set of sum |x|^n directly
        s = np.sum(x ** n, axis=-1) + 1e-12
        m = n.mean(); g = s ** (1 / m)
        dg = (s ** (1 / m - 1))[..., None] * (n / m) * x ** (n - 1) / np.asarray(r, float)
    return (g - 1) / (np.linalg.norm(dg, axis=-1) + 1e-9)


def plane(p, n, d):
    n = np.asarray(n, float); n = n / np.linalg.norm(n)
    return p @ n - d


def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def interp(x, xs, ys):
    """Smooth (monotone cubic) 1D interpolation, constant outside."""
    from scipy.interpolate import PchipInterpolator
    xs = np.asarray(xs, float); f = PchipInterpolator(xs, ys)
    return f(np.clip(x, xs[0], xs[-1]))


def capsule(p, a, b, ra, rb=None):
    a, b = np.asarray(a, float), np.asarray(b, float); rb = ra if rb is None else rb
    ab = b - a; t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)


# -------------------------------------------------------------------------------------------------------------- surfaces
class Surf:
    """Base: subclasses give rays(q) -> origin, direction; F is negative inside. The ray lengths are baked once into a C2 spline over the
    domain box (lo, hi), after which positions, derivatives and normals are fast and smooth."""
    lo, hi, step = (-128, -128), (128, 128), 0.45

    def __init__(self, F, tmax=320.0, lo=None, hi=None, step=None):
        self.F, self.tmax, self._t = F, tmax, None
        if lo is not None: self.lo, self.hi = lo, hi
        if step: self.step = step

    def _solve(self, q, it=16):
        """Ray length to the surface: coarse bracket + Illinois false position."""
        O, D = self.rays(q); a, b = np.zeros(len(q)), np.full(len(q), self.tmax); f = lambda t: self.F(O + D * t[:, None])
        for _ in range(5):
            m = (a + b) / 2; ins = f(m) < 0; a = np.where(ins, m, a); b = np.where(ins, b, m)
        fa, fb = f(a), f(b); side = np.zeros(len(q), int)
        for _ in range(it):
            m = np.where(np.abs(fb - fa) > 1e-12, (a * fb - b * fa) / (fb - fa + 1e-30), (a + b) / 2); m = np.where((m <= a) | (m >= b), (a + b) / 2, m); fm = f(m); ins = fm < 0
            fb = np.where(ins & (side == -1), fb / 2, fb); fa = np.where(~ins & (side == 1), fa / 2, fa); side = np.where(ins, -1, 1)
            a, fa = np.where(ins, m, a), np.where(ins, fm, fa); b, fb = np.where(ins, b, m), np.where(ins, fb, fm)
        return np.where(np.abs(fa) < np.abs(fb), a, b)

    def bake(self):
        from scipy.interpolate import RectBivariateSpline
        gx, gy = (np.arange(l, h + self.step, self.step) for l, h in zip(self.lo, self.hi)); G = np.stack(np.meshgrid(gx, gy, indexing='ij'), -1).reshape(-1, 2)
        t = np.concatenate([self._solve(G[i:i + 60000]) for i in range(0, len(G), 60000)])
        self._t = RectBivariateSpline(gx, gy, t.reshape(len(gx), len(gy)), s=0)
        return self

    def P(self, q, off=0.0):
        if self._t is None: self.bake()
        q = np.atleast_2d(np.asarray(q, float)); O, D = self.rays(q)
        X = self.fix(q, O + D * self._t.ev(q[:, 0], q[:, 1])[:, None])
        if np.ndim(off) or off: X = X + self.N(q) * (np.asarray(off, float).reshape(-1, 1) if np.ndim(off) else off)
        return X

    def fix(self, q, X):
        return X

    def jac(self, q, h=0.02):
        q = np.atleast_2d(np.asarray(q, float)); ex, ey = np.array([h, 0]), np.array([0, h])
        return np.stack([(self.P(q + ex) - self.P(q - ex)) / (2 * h), (self.P(q + ey) - self.P(q - ey)) / (2 * h)], 2)   # (n,3,2)

    def N(self, q):
        q = np.atleast_2d(np.asarray(q, float)); J = self.jac(q); n = np.cross(J[:, :, 0], J[:, :, 1]); _, D = self.rays(q)
        n = np.where((np.sum(n * D, 1) < 0)[:, None], -n, n); n[self.on_mid(q), 2] = 0
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)

    def on_mid(self, q):
        return np.zeros(len(q), bool)

    def move(self, q, d3):
        """Domain step that corresponds to the small tangential 3D step d3."""
        J = self.jac(q)
        A = np.einsum('nki,nkj->nij', J, J) + np.eye(2) * 1e-9; b = np.einsum('nki,nk->ni', J, d3)
        return np.asarray(q, float) + np.linalg.solve(A, b[..., None])[..., 0]


class Dome(Surf):
    """Star-shaped surface seen from centre c. q = fisheye side view in degrees: (forward, up), |q| = angle from +Z; the
    symmetry plane is the circle |q| = 90, and only the half z >= 0 is modelled."""
    def __init__(self, F, c=(0, 0, 0), tmax=320.0, step=0.45):
        super().__init__(F, tmax, step=step); self.c = np.asarray(c, float)

    def rays(self, q):
        th = np.hypot(q[:, 0], q[:, 1]); s = np.where(th < 1e-6, RAD, np.sin(th * RAD) / np.maximum(th, 1e-9))
        z = np.cos(th * RAD); z[self.on_mid(q)] = 0
        return np.broadcast_to(self.c, (len(q), 3)), np.stack([q[:, 0] * s, q[:, 1] * s, z], 1)

    def on_mid(self, q):
        return np.abs(np.hypot(q[:, 0], q[:, 1]) - 90) < 1e-3

    def fix(self, q, X):
        X[self.on_mid(q), 2] = 0
        return X

    def q(self, X):
        """Domain coordinates of 3D points (projected radially)."""
        d = np.atleast_2d(np.asarray(X, float)) - self.c; d = d / np.linalg.norm(d, axis=1, keepdims=True)
        th = np.arccos(np.clip(d[:, 2], -1, 1)) / RAD; r = np.hypot(d[:, 0], d[:, 1]) + 1e-12
        return np.stack([d[:, 0] / r * th, d[:, 1] / r * th], 1)

    # orthographic drawing aids: give points as seen in a view and get domain coordinates
    def _cast(self, O, D, far=400):
        t = np.linspace(0, far, 201); lo = np.zeros(len(O)); hit = np.zeros(len(O), bool)
        for a, b in zip(t[:-1], t[1:]):
            ins = (self.F(O + D * b) < 0) & ~hit
            lo[ins] = a; hit |= ins
        hi = lo + far / 200
        for _ in range(24):
            m = (lo + hi) / 2; ins = self.F(O + D * m[:, None]) < 0
            hi = np.where(ins, m, hi); lo = np.where(ins, lo, m)
        if not hit.all(): raise ValueError(f'outline leaves the shell at {np.asarray(O)[~hit][:4]}')
        return O + D * lo[:, None]

    def side(self, xy):  a = np.asarray(xy, float); return self.q(self._cast(np.c_[a, np.full(len(a), 200.)], np.array([0, 0, -1.])))
    def front(self, zy): a = np.asarray(zy, float); return self.q(self._cast(np.c_[np.full(len(a), 300.), a[:, 1], a[:, 0]], np.array([-1., 0, 0])))
    def rear(self, zy):  a = np.asarray(zy, float); return self.q(self._cast(np.c_[np.full(len(a), -300.), a[:, 1], a[:, 0]], np.array([1., 0, 0])))
    def top(self, xz):   a = np.asarray(xz, float); return self.q(self._cast(np.c_[a[:, 0], np.full(len(a), 300.), a[:, 1]], np.array([0, -1., 0])))
    def under(self, xz): a = np.asarray(xz, float); return self.q(self._cast(np.c_[a[:, 0], np.full(len(a), -300.), a[:, 1]], np.array([0, 1., 0])))

    def beyond(self, q): return np.hypot(q[:, 0], q[:, 1]) - 90
    def snap(self, q): return q * (90 / np.linalg.norm(q, axis=1, keepdims=True))

    def tmid(self, q):
        a = math.atan2(q[1], q[0]) / RAD
        return a + 360 if a < -90 else a

    def midq(self, t):
        return 90 * np.stack([np.cos(np.asarray(t) * RAD), np.sin(np.asarray(t) * RAD)], 1)

    def _snap(self, q, mid):
        if np.any(mid): q[mid] *= 90 / np.linalg.norm(q[mid], axis=1, keepdims=True)
        return q

    def cyl(self, pts, R=130.0, x0=0.0):
        """Domain points from 'unrolled' coordinates (s, y): s = arc in mm at radius R around the vertical axis from the front centre
        (quarter turn = 204 mm, back centre = 408 mm), y = height in mm."""
        a = np.asarray(pts, float); al = a[:, 0] / R; al = np.where(np.abs(al - math.pi) < 0.006, math.pi, al); over = (al < -1e-9) | (al > math.pi + 1e-6); al = np.where(al < 0, -al, np.where(al > math.pi, 2 * math.pi - al, al)); D = np.stack([np.cos(al), 0 * al, np.sin(al)], 1); O = np.stack([np.full(len(a), x0), a[:, 1], 0 * al], 1)
        lo, hi = np.zeros(len(a)), np.full(len(a), self.tmax)
        for _ in range(34):
            m = (lo + hi) / 2; ins = self.F(O + D * m[:, None]) < 0; lo = np.where(ins, m, lo); hi = np.where(ins, hi, m)
        X = O + D * lo[:, None]; mid = (al < 1e-9) | (np.abs(al - math.pi) < 1e-6); X[mid, 2] = 0; q = self._snap(self.q(X), mid)
        r = np.linalg.norm(q, axis=1); q[over] *= ((180 - r) / r)[over, None]          # beyond the symmetry plane: mirrored point
        return q

    def cut(self, yf, n=180, x0=0.0, y0=-60.0):
        """Outline of the opening made by cutting the shell with the sheet y = yf(x, |z|); runs from the front centre to the back centre."""
        al = np.linspace(0, math.pi, n); lo, hi = np.zeros(n), np.full(n, 89.0 * RAD)

        def ray(b):
            D = np.stack([np.cos(al) * np.cos(b), -np.sin(b), np.sin(al) * np.cos(b)], 1); O = np.broadcast_to(np.array([x0, y0, 0.]), D.shape); a, c = np.zeros(n), np.full(n, self.tmax)
            for _ in range(32):
                m = (a + c) / 2; ins = self.F(O + D * m[:, None]) < 0; a = np.where(ins, m, a); c = np.where(ins, c, m)
            return O + D * a[:, None]
        for _ in range(26):
            m = (lo + hi) / 2; X = ray(m); up = X[:, 1] > yf(X[:, 0], np.abs(X[:, 2])); lo = np.where(up, m, lo); hi = np.where(up, hi, m)
        X = ray(lo); X[[0, -1], 2] = 0; mid = np.zeros(n, bool); mid[[0, -1]] = True
        return self._snap(self.q(X), mid)

    def polar(self, pt):
        """(phi, theta) in degrees: phi = direction in the side view (0 front, 90 up, 180 back), theta = angle from the side."""
        a = np.asarray(pt, float)
        return np.stack([a[:, 1] * np.cos(a[:, 0] * RAD), a[:, 1] * np.sin(a[:, 0] * RAD)], 1)

    def local(self, q0, ang=0.0, along=(1, 0, 0)):
        """Local drawing plane at q0: returns f(points in mm) -> q. First axis = `along` projected on the surface, turned by ang degrees
        (towards 'up' on the right side of the helmet)."""
        q0 = np.atleast_2d(np.asarray(q0, float)); X, N = self.P(q0)[0], self.N(q0)[0]
        a = np.asarray(along, float); e1 = a - N * (a @ N); e1 /= np.linalg.norm(e1); e2 = np.cross(N, e1)
        c, s = math.cos(ang * RAD), math.sin(ang * RAD); u, v = e1 * c + e2 * s, -e1 * s + e2 * c

        def f(ab):
            ab = np.atleast_2d(np.asarray(ab, float)); return self.q(X + ab[:, :1] * u + ab[:, 1:] * v)
        return f


class Tunnel(Surf):
    """Surface around an axis parallel to X through (y0, 0): q = (x mm, angle in degrees from up towards +Z, times `k` mm)."""
    def __init__(self, F, y0=0.0, k=2.0, tmax=300.0, lean=0.0, x0=0.0, lo=(-200, -240), hi=(260, 240), step=1.0):
        super().__init__(F, tmax, lo, hi, step); self.y0, self.k, self.lean, self.x0 = y0, k, lean, x0

    def rays(self, q):
        a = q[:, 1] / self.k * RAD; s, c = np.sin(a), np.cos(a); s[self.on_mid(q)] = 0
        O = np.stack([q[:, 0], self.y0 + (q[:, 0] - self.x0) * self.lean, np.zeros(len(q))], 1)
        return O, np.stack([np.zeros(len(q)), c, s], 1)

    mid_axis = 1

    def beyond(self, q): return -q[:, 1]
    def snap(self, q): return q * [1, 0]
    def tmid(self, q): return q[0]
    def midq(self, t): return np.stack([np.asarray(t, float), np.zeros(len(t))], 1)

    def on_mid(self, q):
        return np.abs(q[:, 1]) < 1e-6

    def fix(self, q, X):
        X[self.on_mid(q), 2] = 0
        return X

    def q(self, X):
        X = np.atleast_2d(np.asarray(X, float)); y = X[:, 1] - self.y0 - (X[:, 0] - self.x0) * self.lean
        return np.stack([X[:, 0], np.arctan2(X[:, 2], y) / RAD * self.k], 1)

    def top(self, xz, y=None):
        """Domain points whose surface point has the given x and z (seen from above)."""
        a = np.asarray(xz, float); lo, hi = np.zeros(len(a)), np.full(len(a), 89.0 if y is None else y) * self.k
        for _ in range(40):
            m = (lo + hi) / 2; far = self.P(np.c_[a[:, 0], m])[:, 2] > a[:, 1]
            hi = np.where(far, m, hi); lo = np.where(far, lo, m)
        out = np.c_[a[:, 0], (lo + hi) / 2]; out[a[:, 1] < 1e-6, 1] = 0
        return out

    def side(self, xy):
        """Domain points whose surface point has the given x and y (seen from the side)."""
        a = np.asarray(xy, float); lo, hi = np.zeros(len(a)), np.full(len(a), 150.0) * self.k
        for _ in range(40):
            m = (lo + hi) / 2; low = self.P(np.c_[a[:, 0], m])[:, 1] < a[:, 1]; hi = np.where(low, m, hi); lo = np.where(low, lo, m)
        return np.c_[a[:, 0], (lo + hi) / 2]


class Wrap(Surf):
    """Surface around a vertical axis (x0, 0): q = (arc mm at radius R from the front centre towards +Z, height y mm)."""
    def __init__(self, F, x0=0.0, R=100.0, tmax=300.0, tilt=0.0, lo=(-150, -90), hi=(150, 90), step=0.8):
        super().__init__(F, tmax, lo, hi, step); self.x0, self.R, self.tilt = x0, R, tilt

    def rays(self, q):
        a = q[:, 0] / self.R; s, c = np.sin(a), np.cos(a); s[self.on_mid(q)] = 0
        O = np.stack([np.full(len(q), self.x0) + q[:, 1] * self.tilt, q[:, 1], np.zeros(len(q))], 1)
        return O, np.stack([c, np.zeros(len(q)), s], 1)

    mid_axis = 0

    def beyond(self, q): return -q[:, 0]
    def snap(self, q): return q * [0, 1]
    def tmid(self, q): return q[1]
    def midq(self, t): return np.stack([np.zeros(len(t)), np.asarray(t, float)], 1)

    def on_mid(self, q):
        return np.abs(q[:, 0]) < 1e-6

    def fix(self, q, X):
        X[self.on_mid(q), 2] = 0
        return X

    def q(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return np.stack([np.arctan2(X[:, 2], X[:, 0] - self.x0 - X[:, 1] * self.tilt) * self.R, X[:, 1]], 1)


# --------------------------------------------------------------------------------------------------------------- 2D curves
def round_poly(pts, r=3.0, closed=True, step=0.35, seg=8.0):
    """Polygon with filleted corners as a dense polyline. pts: (x, y) or (x, y, corner radius)."""
    R = np.array([p[2] if len(p) > 2 else r for p in pts], float); P = np.array([p[:2] for p in pts], float)
    n, out = len(P), []
    for i in range(n):
        if not closed and i in (0, n - 1): out.append(P[i][None]); continue
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        u, v = a - b, c - b; lu, lv = np.linalg.norm(u), np.linalg.norm(v); u, v = u / lu, v / lv
        ang = math.acos(np.clip(u @ v, -1, 1))
        if ang > math.pi - 0.02 or R[i] <= 0: out.append(b[None]); continue
        t = min(R[i] / math.tan(ang / 2), 0.48 * lu, 0.48 * lv); rr = t * math.tan(ang / 2)
        m = (u + v) / np.linalg.norm(u + v); ctr = b + m * (rr / math.sin(ang / 2))
        a0 = math.atan2(*(b + u * t - ctr)[::-1]); a1 = math.atan2(*(b + v * t - ctr)[::-1])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        k = max(4, int(abs(da) / 0.12)); A = a0 + da * np.linspace(0, 1, k + 1)
        out.append(ctr + rr * np.stack([np.cos(A), np.sin(A)], 1))
    Q = np.concatenate(out)
    if closed: Q = np.vstack([Q, Q[:1]])
    # subdivide long straight parts so that they can be bent over the surface
    res = []
    for a, b in zip(Q[:-1], Q[1:]):
        k = max(1, int(np.linalg.norm(b - a) / (step * seg))); res.append(a + (b - a) * np.linspace(0, 1, k, endpoint=False)[:, None])
    if not closed: res.append(Q[-1:])
    return np.concatenate(res)


def spline(pts, closed=False, n=24, tension=0.5):
    """Dense centripetal Catmull-Rom through the points."""
    P = np.asarray(pts, float); m = len(P); out = []
    for i in range(m if closed else m - 1):
        p1, p2 = P[i], P[(i + 1) % m]
        p0 = P[i - 1] if closed or i > 0 else 2 * p1 - p2
        p3 = P[(i + 2) % m] if closed or i + 2 < m else 2 * p2 - p1
        d1, d2, d3 = (max(np.linalg.norm(a - b), 1e-6) ** 0.5 for a, b in ((p1, p0), (p2, p1), (p3, p2)))
        t0, t1, t2, t3 = 0, d1, d1 + d2, d1 + d2 + d3
        t = np.linspace(t1, t2, n, endpoint=False)[:, None]
        A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1; A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2; B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        out.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    if not closed: out.append(P[-1:])
    return np.concatenate(out)


def capsule2d(length, w0, w1=None, n=8, skew=0.0):
    """Closed slot outline, centred, long axis = first coordinate; widths at both ends."""
    w1 = w0 if w1 is None else w1; L = length / 2
    a = np.linspace(-90, 90, n + 1) * RAD; b = np.linspace(90, 270, n + 1) * RAD
    A = np.c_[L - w1 / 2 + np.cos(a) * w1 / 2, np.sin(a) * w1 / 2]; B = np.c_[-L + w0 / 2 + np.cos(b) * w0 / 2, np.sin(b) * w0 / 2]
    Q = np.vstack([A, B]); Q[:, 0] += Q[:, 1] * skew
    return round_poly(Q, 0)


def area2(Q):
    x, y = Q[:, 0], Q[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def ccw(Q):
    return Q if area2(Q) > 0 else Q[::-1]


def inside(poly, pts):
    """Even-odd point in polygon, vectorised."""
    pts = np.atleast_2d(pts); x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    a, b = poly, np.roll(poly, -1, 0); ay, by = a[:, 1][None], b[:, 1][None]; ax, bx = a[:, 0][None], b[:, 0][None]
    cond = (ay > y) != (by > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = (bx - ax) * (y - ay) / (by - ay) + ax
    return (np.sum(cond & (x < xi), axis=1) % 2) == 1


def poly_dist(poly, pts, closed=True):
    """Unsigned distance of points to a polyline."""
    a = poly if closed else poly[:-1]; b = np.roll(poly, -1, 0) if closed else poly[1:]
    pts = np.atleast_2d(pts); out = np.full(len(pts), 1e9)
    for i in range(0, len(pts), 4096):
        p = pts[i:i + 4096, None]; ab = (b - a)[None]; t = np.clip(np.sum((p - a) * ab, -1) / (np.sum(ab * ab, -1) + 1e-12), 0, 1)
        out[i:i + 4096] = np.min(np.linalg.norm(p - a - t[..., None] * ab, axis=-1), axis=1)
    return out


def resample(surf, Q, closed=True, hmax=10.0, turn=28.0, nmin=6, off=0.0):
    """Chooses few points on a dense outline: at most hmax mm apart, at most `turn` degrees of bend per segment (measured in 3D)."""
    Q = np.asarray(Q, float)
    D = np.vstack([Q, Q[:1]]) if closed else Q
    X = surf.P(D, off); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(L) > 1e-6]); D, X, L = D[keep], X[keep], L[keep]
    m = max(200, int(L[-1] / 0.35)); s = np.linspace(0, L[-1], m + 1)
    X = np.stack([np.interp(s, L, X[:, i]) for i in range(3)], 1); D = np.stack([np.interp(s, L, D[:, i]) for i in range(2)], 1)
    T = np.diff(X, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    if closed: bend = np.arccos(np.clip(np.sum(T * np.roll(T, 1, 0), 1), -1, 1)); bend = np.append(bend, bend[0])
    else: bend = np.concatenate([[0], np.arccos(np.clip(np.sum(T[1:] * T[:-1], 1), -1, 1)), [0]])
    ds = L[-1] / m; k = max(1, int(1.0 / ds)); ker = np.ones(2 * k + 1) / (2 * k + 1)
    bend = np.convolve(np.pad(bend, k, mode='wrap' if closed else 'edge'), ker, 'valid')
    cost = np.maximum(ds / hmax, bend / (turn * RAD)); C = np.concatenate([[0], np.cumsum((cost[1:] + cost[:-1]) / 2)])
    n = max(nmin, int(math.ceil(C[-1])))
    t = np.linspace(0, C[-1], n + 1)
    if closed:                                        # start at the sharpest corner so that corners are hit
        sh = C[np.argmax(bend[:-1])]; t = np.sort((t[:-1] + sh) % C[-1])
    out = np.stack([np.interp(t, C, D[:, i]) for i in range(2)], 1)
    if not closed: out[0], out[-1] = Q[0], Q[-1]
    return out


# ------------------------------------------------------------------------------------------------------------------ mesh
class Mesh:
    """Indexed triangles with position, normal, uv, vertex colour (linear multiplier) and a material name per face."""
    def __init__(self):
        self.P, self.N, self.UV, self.C, self.F, self.M, self.T = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3)), np.zeros((0, 3), int), [], []

    def add(self, P, N, F, mat, uv=None, col=None, tag=''):
        o = len(self.P); P = np.asarray(P, float); F = np.asarray(F, int).reshape(-1, 3)
        self.P = np.vstack([self.P, P]); self.N = np.vstack([self.N, np.asarray(N, float)])
        self.UV = np.vstack([self.UV, np.zeros((len(P), 2)) if uv is None else np.asarray(uv, float)])
        self.C = np.vstack([self.C, np.ones((len(P), 3)) if col is None else np.broadcast_to(np.asarray(col, float), (len(P), 3))])
        self.F = np.vstack([self.F, F + o]); self.M += [mat] * len(F); self.T += [tag] * len(F)
        return o

    def merge(self, m):
        o = len(self.P); self.P = np.vstack([self.P, m.P]); self.N = np.vstack([self.N, m.N]); self.UV = np.vstack([self.UV, m.UV])
        self.C = np.vstack([self.C, m.C]); self.F = np.vstack([self.F, m.F + o]); self.M += m.M; self.T += m.T
        return self

    def mirrored(self, flip_u=None):
        """Copy on the rider's left side. flip_u: {tag: (u0, u1)} -> faces with that tag get u mirrored inside [u0, u1] (readable text)."""
        m = Mesh(); s = np.array([1, 1, -1.0]); m.P, m.N, m.UV, m.C = self.P * s, self.N * s, self.UV.copy(), self.C.copy()
        m.F, m.M, m.T = self.F[:, ::-1].copy(), list(self.M), list(self.T)
        for tag, (a, b) in (flip_u or {}).items():
            idx = np.unique(m.F[[i for i, t in enumerate(m.T) if t == tag]].ravel()) if tag in m.T else []
            if len(idx): m.UV[idx, 0] = a + b - m.UV[idx, 0]
        return m

    def transform(self, R=None, t=None, s=1.0):
        if R is not None: R = np.asarray(R, float); self.P = self.P @ R.T; self.N = self.N @ R.T
        self.P = self.P * s
        if t is not None: self.P = self.P + np.asarray(t, float)
        return self

    def orient(self):
        """Makes the winding agree with the vertex normals."""
        a, b, c = (self.P[self.F[:, i]] for i in range(3)); fn = np.cross(b - a, c - a); vn = self.N[self.F].sum(1)
        bad = np.sum(fn * vn, 1) < 0; self.F[bad] = self.F[bad][:, ::-1]
        return self

    def clean(self, eps=1e-9):
        """Drops degenerate faces and unused vertices."""
        a, b, c = (self.P[self.F[:, i]] for i in range(3)); ar = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        k = ar > eps; self.F = self.F[k]; self.M = [m for m, x in zip(self.M, k) if x]; self.T = [m for m, x in zip(self.T, k) if x]
        used = np.unique(self.F); mp = np.full(len(self.P), -1); mp[used] = np.arange(len(used))
        for n in ('P', 'N', 'UV', 'C'): setattr(self, n, getattr(self, n)[used])
        self.F = mp[self.F]
        return self

    @property
    def tris(self):
        return len(self.F)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def grid_faces(n, m, closed=False, flip=False):
    """Triangles between n loops of m points each (loop-major indexing)."""
    F = []
    for i in range(n - 1):
        for j in range(m if closed else m - 1):
            k = (j + 1) % m; a, b, c, d = i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j
            F += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
    F = np.array(F, int).reshape(-1, 3)
    return F[:, ::-1] if flip else F


def strips(mesh, loops, mat, closed=True, tag='', colour=None):
    """Joins consecutive loops [(P, N, UV)] by quads; each loop is one ring of vertices (smooth across the strip)."""
    m = len(loops[0][0])
    P = np.concatenate([l[0] for l in loops]); N = np.concatenate([l[1] for l in loops]); U = np.concatenate([l[2] for l in loops])
    if closed:                                            # duplicate the seam so that tiled textures do not run backwards
        n = len(loops); idx = np.concatenate([np.r_[np.arange(m), 0] + i * m for i in range(n)])
        P, N, U = P[idx], N[idx], U[idx].copy(); m += 1
        for i, l in enumerate(loops):
            if len(l) > 3 and l[3] is not None: U[i * m + m - 1] = l[3]
    F = grid_faces(len(loops), m)
    if colour is not None: C = np.concatenate([np.broadcast_to(np.asarray(c, float).reshape(-1, 1) if np.ndim(c) == 1 and len(np.atleast_1d(c)) != 3 else np.asarray(c, float), (m, 3)) for c in colour])
    else: C = None
    o = len(mesh.F)
    mesh.add(P, N, F, mat, U, C, tag)
    # orient by normals
    f = mesh.F[o:]; a, b, c = (mesh.P[f[:, i]] for i in range(3)); fn = np.cross(b - a, c - a); vn = mesh.N[f].sum(1)
    bad = np.sum(fn * vn, 1) < 0; f[bad] = f[bad][:, ::-1]
    return mesh


def stitch(mesh, A, B, mat, closed=False, tag=''):
    """Triangles between two loops (P, N, UV) with different numbers of points (both run the same way)."""
    n, m = len(A[0]), len(B[0]); F, i, j = [], 0, 0; a, b = np.asarray(A[0]), np.asarray(B[0])
    if closed: b0 = int(np.argmin(np.linalg.norm(b - a[0], axis=1))); B = [np.roll(np.asarray(x), -b0, 0) for x in B[:3]]; b = B[0]
    I, J = (n, m) if closed else (n - 1, m - 1)
    while i < I or j < J:
        da = np.linalg.norm(a[(i + 1) % n] - b[j % m]) if i < I else 1e9; db = np.linalg.norm(a[i % n] - b[(j + 1) % m]) if j < J else 1e9
        if da <= db: F.append((i % n, (i + 1) % n, n + j % m)); i += 1
        else: F.append((i % n, n + (j + 1) % m, n + j % m)); j += 1
    P, N, F = np.vstack([A[0], B[0]]), np.vstack([A[1], B[1]]).copy(), np.array(F); fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    if np.sum(fn * N[F].sum(1)) < 0: F, fn = F[:, ::-1], -fn
    g = np.zeros_like(P)
    for k in range(3): np.add.at(g, F[:, k], fn)
    ends = np.abs(P[:, 2]) < 1e-6; g[ends, 2] = 0; N[:n] = unit(g[:n]); low = np.sum(unit(g) * N, 1) < 0.35; N[low] = unit(g[low])          # normals follow the real slope
    t = Mesh(); t.add(P, N, F, mat, np.vstack([A[2], B[2]]), None, tag); t.orient()
    return mesh.merge(t)


def loft(mesh, loops, mat, uv, ref, closed=False, tag=''):
    """Skins matching loops (k, m, 3) with numeric smooth normals. uv: function (i, along, across) or array; ref: rough outward directions (3,) or like loops."""
    G = np.asarray(loops, float); k, m = G.shape[:2]
    du = (np.roll(G, -1, 1) - np.roll(G, 1, 1)) if closed else np.gradient(G, axis=1); dv = np.gradient(G, axis=0) if k > 1 else du
    N = np.cross(du, dv); N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-12; r = np.broadcast_to(np.asarray(ref, float), G.shape)
    if np.sum(N * r) < 0: N = -N
    if not closed:                                        # symmetric at the centre plane
        for j in (0, -1):
            if np.all(np.abs(G[:, j, 2]) < 1e-6): N[:, j, 2] = 0; N[:, j] /= np.linalg.norm(N[:, j], axis=1, keepdims=True) + 1e-12
    L = np.concatenate([np.zeros((k, 1)), np.cumsum(np.linalg.norm(np.diff(G, axis=1), axis=2), axis=1)], 1).mean(0); A = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=2).mean(1))])
    ring = []
    for i in range(k):
        U = uv(L, np.full(m, A[i])); e = uv(np.array([L[-1] + np.linalg.norm(G[i, 0] - G[i, -1])]), np.array([A[i]]))[0]; ring.append((G[i], N[i], U, e))
    if mesh is not None: strips(mesh, ring, mat, closed, tag)
    return ring


# ---------------------------------------------------------------------------------------------------- trimmed surface mesher
class Outline:
    """A resampled outline on a surface with its local frames.  q: points; X: positions; T: tangent; N: surface normal; S: in-surface
    direction into the material (away from the hole).  Closed outlines are holes by default (hole=False: the rim of a plate, S points
    to its inside).  Open outlines start and end on the symmetry plane; `into` = a domain point on the material side."""
    def __init__(self, surf, q, closed=True, hole=True, into=None, hmax=10.0, turn=28.0, nmin=6, dense=False):
        self.surf, self.closed = surf, closed
        q = np.asarray(q, float)
        if closed: q = ccw(q)
        self.q = q if dense else resample(surf, q, closed, hmax, turn, nmin)
        self.X = surf.P(self.q); self.N = surf.N(self.q)
        X = self.X; n = len(X)
        if closed: a, b = np.roll(X, 1, 0), np.roll(X, -1, 0)
        else: a, b = np.vstack([X[:1], X[:-1]]), np.vstack([X[1:], X[-1:]])
        u, v = X - a, b - X; lu, lv = np.linalg.norm(u, axis=1, keepdims=True), np.linalg.norm(v, axis=1, keepdims=True)
        T = u / (lu + 1e-9) + v / (lv + 1e-9)
        self.mid = surf.on_mid(self.q)
        if not closed: T[self.mid, :2] = 0                # symmetric across the centre plane
        self.T = unit(T - self.N * np.sum(T * self.N, 1, keepdims=True))
        d = np.where(lu > 1e-6, u / (lu + 1e-9), v / (lv + 1e-9))
        self.mitre = 1 / np.clip(np.abs(np.sum(d * self.T, 1)), 0.6, 1); self.mitre[self.mid] = 1
        J = surf.jac(self.q); ori = np.sum(np.cross(J[:, :, 0], J[:, :, 1]) * self.N, 1).sum()
        S = np.cross(self.N, self.T) * (1 if ori >= 0 else -1)          # left of the direction of travel = inside of a CCW outline
        if closed: S = -S if hole else S
        elif into is not None:
            R = surf.P(np.atleast_2d(into))[0]; k = n // 2
            if (R - X[k]) @ S[k] < 0: S = -S
        S[self.mid, 2] = 0; self.S = unit(S)
        L = np.linalg.norm(np.diff(np.vstack([X, X[:1]]) if closed else X, axis=0), axis=1)
        self.L = np.concatenate([[0], np.cumsum(L)])      # arc length, one more entry than points when closed

    def __len__(self):
        return len(self.X)

    def _untangle(self, old, new):
        """Offsets larger than a corner radius fold over: merge the points of reversed segments."""
        n = len(new); new = new.copy()
        for _ in range(12):
            a = np.arange(n if self.closed else n - 1); b = (a + 1) % n
            bad = np.sum((new[b] - new[a]) * (old[b] - old[a]), 1) < 0
            if not bad.any(): break
            for i in np.where(bad)[0]:
                j = (i + 1) % n; m = (new[i] + new[j]) / 2
                if not self.closed and i == 0: m = new[0].copy()
                if not self.closed and j == n - 1: m = new[-1].copy()
                new[i] = new[j] = m
        return new

    def at(self, s=0.0, n=0.0):
        """Points moved s mm into the material and n mm along the surface normal (flat offsets, good for a few mm)."""
        s = np.broadcast_to(np.asarray(s, float), (len(self.X),))[:, None]; n = np.broadcast_to(np.asarray(n, float), (len(self.X),))[:, None]
        Y = self.X + self.S * s * self.mitre[:, None]
        if np.abs(s).max() > 1.0: Y = self._untangle(self.X, Y)
        return Y + self.N * n

    def qoff(self, s):
        """Domain points of the outline moved s mm along the surface into the material."""
        q = self.surf.move(self.q, self.S * (np.broadcast_to(np.asarray(s, float), (len(self.X),)) * self.mitre)[:, None])
        if self.mid.any() and getattr(self.surf, 'mid_axis', None) is None: q[self.mid] *= 90 / np.linalg.norm(q[self.mid], axis=1, keepdims=True)
        elif self.mid.any() and getattr(self.surf, 'mid_axis', None) is not None: q[self.mid, self.surf.mid_axis] = 0
        return self._untangle(self.q, q) if np.abs(s).max() > 1.0 else q

    def dir(self, a):
        """Unit normal: 0 = surface normal, 90 = facing the hole, 180 = down into the shell, -90 = into the material."""
        a = np.broadcast_to(np.asarray(a, float), (len(self.X),))[:, None] * RAD
        return unit(self.N * np.cos(a) - self.S * np.sin(a))

    def uv(self, v, su=1.0, sv=1.0, u0=0.0, v0=0.0):
        """uv along the outline: (arc length * su, v * sv); returns (uv, uv of the closing point)."""
        u = self.L[:len(self.X)] * su + u0
        return np.c_[u, np.full(len(u), v * sv + v0)], np.array([self.L[-1] * su + u0, v * sv + v0])


BEND = 42.0      # weight of the normals in the 6D embedding (mm per radian): bigger = more triangles across tight bends


def embed(surf, q, bend=None):
    """Position + weighted normal. Even spacing in this 6D space means small steps across tight bends and long ones along them."""
    return np.concatenate([surf.P(q), surf.N(q) * (BEND if bend is None else bend)], 1)


def poisson(surf, dom, avoid, size, seed=3, dens=45, bend=None):
    """Blue-noise points inside the domain, evenly spaced in the 6D embedding. avoid = (embedded boundary points, their spacing)."""
    rng = np.random.default_rng(seed); h = 0.05

    def sample(n):
        Q = rng.random((n, 2)) * (dom.hi - dom.lo) + dom.lo; Q = Q[dom(Q)]
        if not len(Q): return Q, np.zeros((0, 6)), np.zeros(0), np.zeros(0)
        X = embed(surf, Q, bend); u = (embed(surf, Q + [h, 0], bend) - X) / h; v = (embed(surf, Q + [0, h], bend) - X) / h
        A = np.sqrt(np.maximum(np.sum(u * u, 1) * np.sum(v * v, 1) - np.sum(u * v, 1) ** 2, 1e-12))
        return Q, X, A, size(Q, X) if callable(size) else np.full(len(Q), float(size))
    Q, X, A, H = sample(1500); box = np.prod(dom.hi - dom.lo); cells = np.sum(A / H ** 2) * box / 1500
    if cells * dens > 1500: Q, X, A, H = sample(int(min(cells * dens * box / max(box * len(Q) / 1500, 1e-6), 60000)))
    if not len(Q) or cells < 0.6: return Q[:0]
    order = np.argsort(-A / H ** 2 * rng.random(len(Q)) ** 0.35)
    FP, FH = avoid; d, i = cKDTree(FP).query(X); H = np.minimum(H, FH[i] * 0.9 + d * 0.6); ok = d > 0.62 * H
    acc = []; tr = cKDTree(X); blocked = np.zeros(len(Q), bool)
    for j in order:
        if not ok[j] or blocked[j]: continue
        acc.append(j); nb = np.array(tr.query_ball_point(X[j], 0.86 * H[j]), int)
        if len(nb): blocked[nb[np.linalg.norm(X[nb] - X[j], axis=1) < 0.86 * np.minimum(H[j], H[nb])]] = True
    return Q[acc]


class Domain:
    def __init__(self, outer, holes=()):
        self.outer, self.holes = np.asarray(outer, float), [np.asarray(h, float) for h in holes]
        self.lo, self.hi = self.outer.min(0), self.outer.max(0)

    def __call__(self, q):
        r = inside(self.outer, q)
        for h in self.holes: r &= ~inside(h, q)
        return r


class FreeDomain(Domain):
    """Where free points may go: the domain without the edge zones of relief panels (those are meshed by their rails alone)."""
    def __init__(self, dom, surf):
        self.d, self.s, self.lo, self.hi = dom, surf, dom.lo, dom.hi

    def __call__(self, q):
        r = self.d(q); z = getattr(self.s, 'edge_zone', None)
        if z is not None and r.any(): r[r] &= ~z(q[r])
        return r


def tri_mesh(surf, outer, holes=(), lines=(), size=16.0, seed=3, relax=14, bend=None):
    """Triangulates the part of the surface inside `outer` (closed polygon in q) and outside `holes`. Boundary points are kept exactly
    and come first: outer, then every hole, then lines (creases). Returns q, X, N, faces (outward by surf normal), index ranges."""
    parts = [np.asarray(outer, float)] + [np.asarray(h, float) for h in holes]; dom = Domain(outer, holes)
    lines = [np.asarray(l, float) for l in lines if len(l) > 1]
    B = np.vstack(parts + lines) if lines else np.vstack(parts)
    rngs, o, E = [], 0, []
    for p in parts:
        rngs.append((o, o + len(p))); E += [(o + i, o + (i + 1) % len(p)) for i in range(len(p))]; o += len(p)
    for l in lines:
        rngs.append((o, o + len(l))); E += [(o + i, o + i + 1) for i in range(len(l) - 1)]; o += len(l)
    XB = embed(surf, B, bend); hb = np.zeros(len(B)); cnt = np.zeros(len(B))
    for a, b in E:
        d = np.linalg.norm(XB[a] - XB[b]); hb[a] += d; hb[b] += d; cnt[a] += 1; cnt[b] += 1
    hb /= np.maximum(cnt, 1)
    sz = size if callable(size) else (lambda q, x: np.full(len(q), float(size)))
    free = FreeDomain(dom, surf); I = poisson(surf, free, (XB, hb), sz, seed, bend=bend)
    tree = cKDTree(XB)
    for it in range(relax if len(I) else 0):              # Lloyd-like smoothing in the embedding
        A = np.vstack([B, I]); X = np.vstack([XB, embed(surf, I, bend)]); tri = Delaunay(A).simplices
        tri = tri[dom(A[tri].mean(1))]
        u, v = X[tri[:, 1]] - X[tri[:, 0]], X[tri[:, 2]] - X[tri[:, 0]]
        w = np.maximum(np.sum(u * u, 1) * np.sum(v * v, 1) - np.sum(u * v, 1) ** 2, 1e-12) ** 0.4
        cen = A[tri].mean(1); acc, ws = np.zeros_like(A), np.zeros(len(A))
        for k in range(3): np.add.at(acc, tri[:, k], cen * w[:, None]); np.add.at(ws, tri[:, k], w)
        new = acc / np.maximum(ws, 1e-9)[:, None]; new = np.where(ws[:, None] > 0, new, A)[len(B):]
        J = I + (new - I) * 0.7; Xn = embed(surf, J, bend); d, ii = tree.query(Xn)
        ok = free(J) & (d > 0.5 * np.minimum(hb[ii], sz(J, Xn))); I = np.where(ok[:, None], J, I)
    A = np.vstack([B, I]) if len(I) else B
    sc = 1.0 / max(np.ptp(A, axis=0).max(), 1e-9)
    ov, _, of, orig, _, _ = delaunay_2d_cdt([Vector(p) for p in (A - A.min(0)) * sc], E, [], 0, 1e-9, True)
    mp, new = [], []                                      # crossing rails create extra vertices
    for i, o_ in enumerate(orig):
        if o_: mp.append(o_[0])
        else: mp.append(len(A) + len(new)); new.append(np.array(ov[i]) / sc + A.min(0))
    F = np.array([[mp[i] for i in f] for f in of], int)
    if new: A = np.vstack([A, new])
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]; F = F[dom(A[F].mean(1))]
    X, N = surf.P(A), surf.N(A)
    fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); bad = np.sum(fn * N[F].sum(1), 1) < 0; F[bad] = F[bad][:, ::-1]
    F = flip_edges(X, N, F, set(tuple(sorted(e)) for e in E), bend)
    return A, X, N, F, rngs


def flip_edges(X, N, F, fixed, bend=None, sweeps=8):
    """Edge flips towards triangles that are well shaped in the embedding and agree with the vertex normals (cleaner reflections)."""
    F = [tuple(int(i) for i in f) for f in F]; Y = np.concatenate([X, N * (BEND if bend is None else bend)], 1); memo = {}

    def cost(a, b, c):
        key = (a, b, c) if a < b and a < c else (b, c, a) if b < c else (c, a, b)
        if key in memo: return memo[key]
        n = np.cross(X[b] - X[a], X[c] - X[a]); A = math.sqrt(n @ n); r = 1e3
        if A > 1e-9:
            al = (N[a] + N[b] + N[c]) @ n / (3 * A)
            if al > 0.2:
                u, v, w = Y[b] - Y[a], Y[c] - Y[a], Y[c] - Y[b]; uu, vv = u @ u, v @ v
                r = (uu + vv + w @ w) / math.sqrt(max(uu * vv - (u @ v) ** 2, 1e-9)) + (1 - al) * 20
        memo[key] = r
        return r
    for _ in range(sweeps):
        edge = {}
        for i, f in enumerate(F):
            for k in range(3): edge.setdefault((min(f[k], f[(k + 1) % 3]), max(f[k], f[(k + 1) % 3])), []).append(i)
        done, n = set(), 0
        for e, fs in edge.items():
            if len(fs) != 2 or e in fixed or fs[0] in done or fs[1] in done: continue
            f, g = F[fs[0]], F[fs[1]]
            c = next(v for v in f if v not in e); d = next(v for v in g if v not in e)
            k = f.index(c); a, b = f[(k + 1) % 3], f[(k + 2) % 3]           # f = (c, a, b)
            if (min(c, d), max(c, d)) in edge: continue
            if cost(c, a, d) + cost(c, d, b) < cost(c, a, b) + cost(d, b, a) - 1e-3:
                F[fs[0]], F[fs[1]] = (c, a, d), (c, d, b); done.update(fs); n += 1
        if not n: break
    return np.array(F, int)


def mid_ends(surf, lines):
    """Puts line ends that lie on the symmetry plane exactly onto it; returns the lines and the plane parameters of these ends."""
    out, ts = [], []
    for l in lines:
        l = np.array(l, float); on = surf.on_mid(l)
        for i in (0, -1):
            if on[i]: t = surf.tmid(l[i]); l[i] = surf.midq(np.array([t]))[0]; ts.append(t)
        out.append(l)
    return out, ts


def half_poly(surf, main, crossing=(), h=12.0, turn=12.0, extra=()):
    """Closed polygon of the modelled half: the open outline `main` (both ends on the symmetry plane), closed along the symmetry plane, with
    the open outlines `crossing` (vents and ports that cross the plane) cut out. Returns the polygon and, for main and every crossing
    line, the polygon indices of its points in the line's own order."""
    main = np.asarray(main, float); t0, t1 = surf.tmid(main[-1]), surf.tmid(main[0]); sg = 1 if t1 > t0 else -1
    items = []
    for i, q in enumerate(crossing):
        q = np.asarray(q, float); a, b = surf.tmid(q[0]), surf.tmid(q[-1]); idx = np.arange(len(q))
        if (b - a) * sg < 0: a, b, q, idx = b, a, q[::-1], idx[::-1]
        items.append((a * sg, a, b, q, idx, i))
    items.sort(key=lambda t: t[0])
    poly, out, n, cur = [main], [np.arange(len(main))] + [None] * len(items), len(main), t0

    def path(a, b):
        ts = sorted((t for t in extra if min(a, b) + 1e-4 < t < max(a, b) - 1e-4), reverse=a > b); out, c = [np.zeros((0, 2))], a
        for t in ts + [b]:
            if abs(t - c) > 1e-4: v = np.linspace(c, t, max(24, int(abs(t - c) * 4))); out.append(resample(surf, surf.midq(v), False, h, turn, 1)[1:-1])
            if t != b: out.append(surf.midq(np.array([t])))
            c = t
        return np.vstack(out)
    for _, a, b, q, idx, i in items:
        P = path(cur, a); poly.append(P); n += len(P); k = np.empty(len(q), int); k[idx] = np.arange(n, n + len(q)); out[i + 1] = k
        poly.append(q); n += len(q); cur = b
    poly.append(path(cur, t1))
    return np.concatenate(poly), out


def clip_lines(lines, polys, surf, gap=1.6):
    """Cuts polylines where they come closer than `gap` mm to the outlines in polys, leave the outer one or enter a hole. polys: list of
    (q, is_hole). Ends that are vertices of the outer polygon on the symmetry plane are kept."""
    out = []; XP = [surf.P(np.asarray(p, float)) for p, _ in polys]
    for l in lines:
        l = np.asarray(l, float); X = surf.P(l); ok = np.ones(len(l), bool); on = surf.on_mid(l)
        for (p, hole), x in zip(polys, XP):
            p = np.asarray(p, float); m = surf.on_mid(p); e = ~(m & np.roll(m, -1)) if not hole else np.ones(len(p), bool); d = poly_dist3(x, X, edges=e)
            k = (inside(p, l) != hole) & (d > gap)
            if not hole and on.any(): k |= on & (d > 0.6) & np.array([np.abs(p - a).sum(1).min() < 1e-5 for a in l])
            ok &= k
        k = 0
        while k < len(l):
            if not ok[k]: k += 1; continue
            e = k
            while e + 1 < len(l) and ok[e + 1]: e += 1
            if e > k: out.append(l[k:e + 1])
            k = e + 1
    return out


def poly_dist3(poly, pts, closed=True, edges=None):
    a = poly; b = np.roll(poly, -1, 0)
    if not closed: a, b = a[:-1], b[:-1]
    if edges is not None: a, b = a[edges], b[edges]
    ab = (b - a)[None]; p = np.asarray(pts)[:, None]; t = np.clip(np.sum((p - a) * ab, -1) / (np.sum(ab * ab, -1) + 1e-12), 0, 1)
    return np.min(np.linalg.norm(p - a - t[..., None] * ab, axis=-1), axis=1)


# -------------------------------------------------------------------------------------------------------- derived surfaces
class Offset(Surf):
    """A surface moved along its normals by d mm (number or function of q). flip = the visible side is the inside."""
    def __init__(self, base, d, flip=False):
        self.b, self.d, self.flip = base, d, flip
        for k in ('midq', 'tmid', 'mid_axis', 'beyond', 'snap', 'rays'):
            if hasattr(base, k): setattr(self, k, getattr(base, k))

    def on_mid(self, q): return self.b.on_mid(q)

    def P(self, q, off=0.0):
        q = np.atleast_2d(np.asarray(q, float)); d = self.d(q) if callable(self.d) else self.d
        return self.b.P(q, d + (-off if self.flip else off))

    def N(self, q):
        q = np.atleast_2d(np.asarray(q, float))
        if callable(self.d):                               # tilt by the slope of the offset
            h = 0.05; g = np.stack([(self.d(q + [h, 0]) - self.d(q - [h, 0])) / (2 * h), (self.d(q + [0, h]) - self.d(q - [0, h])) / (2 * h)], 1)
            J = self.b.jac(q); A = np.einsum('nki,nkj->nij', J, J) + np.eye(2) * 1e-9
            n = unit(self.b.N(q) - np.einsum('nki,ni->nk', J, np.linalg.solve(A, g[..., None])[..., 0])); n[self.on_mid(q), 2] = 0; n = unit(n)
        else: n = self.b.N(q)
        return -n if self.flip else n


class Relief(Surf):
    """A surface with crisp-edged panels: every region is an outline in q with a depth (mm, + = recessed, - = raised; number or function of the
    3D position on the base surface) and an edge width. Edges come with three rails (upper edge, wall, lower edge) for the mesher."""
    def __init__(self, base, step=0.3):
        self.base, self.step, self.reg = base, step, []

    def __getattr__(self, k):                             # drawing aids (side, top, cyl, local, ...) come from the base surface
        if k in ('base', '_t'): raise AttributeError(k)
        return getattr(self.base, k)

    def rays(self, q): return self.base.rays(q)
    def on_mid(self, q): return self.base.on_mid(q)
    def fix(self, q, X): return self.base.fix(q, X)

    def add(self, outline, depth, w=2.2, margin=8.0, hmax=9.0, turn=26.0, rails=True, fade=None):
        """outline: dense closed polygon in q; it may cross the symmetry circle (|q| > 90 is the other side)."""
        from scipy.interpolate import RectBivariateSpline
        Q = ccw(np.asarray(outline, float)); lo, hi = Q.min(0) - margin, Q.max(0) + margin
        gx, gy = (np.arange(l, h + self.step, self.step) for l, h in zip(lo, hi)); G = np.stack(np.meshgrid(gx, gy, indexing='ij'), -1).reshape(-1, 2)
        XG = self.base.P(G); D = np.vstack([Q, Q[:1]]); XO = self.base.P(D)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(XO, axis=0), axis=1))]); s = np.arange(0, L[-1], 0.25)
        XO = np.stack([np.interp(s, L, XO[:, i]) for i in range(3)], 1)
        d, _ = cKDTree(XO).query(XG); d = np.where(inside(Q, G), -d, d)
        r = dict(Q=Q, lo=lo, hi=hi, w=w, sd=RectBivariateSpline(gx, gy, d.reshape(len(gx), len(gy)), s=0))
        if callable(depth): r['dep'] = RectBivariateSpline(gx, gy, np.asarray(depth(XG), float).reshape(len(gx), len(gy)), s=0)
        else: r['dep'] = float(depth)
        r.update(rails=rails, hmax=hmax, turn=turn); self.reg.append(r)
        return self

    def edge_zone(self, q, gap=1.2):
        z = np.zeros(len(q), bool)
        for r in self.reg:
            if not r['rails']: continue
            k = np.all((q > r['lo'] + 0.01) & (q < r['hi'] - 0.01), axis=1)
            if not k.any(): continue
            sd = r['sd'].ev(q[k, 0], q[k, 1]); dep = r['dep'].ev(q[k, 0], q[k, 1]) if not isinstance(r['dep'], float) else r['dep']
            z[k] |= (sd < gap) & (sd > -r['w'] - gap) & (np.abs(dep) > 0.4)
        return z

    def height(self, q, grad=False):
        """Total inward displacement (and its q gradient)."""
        R = np.zeros(len(q)); G = np.zeros((len(q), 2))
        for r in self.reg:
            k = np.all((q > r['lo'] + 0.01) & (q < r['hi'] - 0.01), axis=1)
            if not k.any(): continue
            x, y = q[k, 0], q[k, 1]; sd = r['sd'].ev(x, y); t = np.clip(-sd / r['w'], 0, 1); s = t * t * (3 - 2 * t)
            dep = r['dep'].ev(x, y) if not isinstance(r['dep'], float) else r['dep']
            R[k] += dep * s
            if grad:
                ds = 6 * t * (1 - t) * (-1 / r['w'])
                for a in (0, 1):
                    g = dep * ds * r['sd'].ev(x, y, dx=1 - a, dy=a)
                    if not isinstance(r['dep'], float): g = g + s * r['dep'].ev(x, y, dx=1 - a, dy=a)
                    G[k, a] += g
        return (R, G) if grad else R

    def P(self, q, off=0.0):
        q = np.atleast_2d(np.asarray(q, float)); X = self.base.P(q); X = X - self.base.N(q) * self.height(q)[:, None]
        X = self.fix(q, X)
        if np.ndim(off) or off: X = X + self.N(q) * (np.asarray(off, float).reshape(-1, 1) if np.ndim(off) else off)
        return X

    def N(self, q):
        q = np.atleast_2d(np.asarray(q, float)); n = self.base.N(q); R, g = self.height(q, True)
        J = self.base.jac(q); A = np.einsum('nki,nkj->nij', J, J) + np.eye(2) * 1e-9
        n = n + np.einsum('nki,ni->nk', J, np.linalg.solve(A, g[..., None])[..., 0]); n[self.on_mid(q), 2] = 0
        return unit(n)

    def rails(self):
        """Constraint polylines along all panel edges (only where the step is at least 0.4 mm high)."""
        out = []
        for r in self.reg:
            if not r['rails']: continue
            Q = r['Q']; th = self.base.beyond(Q)
            if (th > 0).any():                             # keep the part on the modelled half
                k = np.roll(np.arange(len(Q)), -int(np.argmax((th > 0) & (np.roll(th, -1) <= 0))) - 1); Qr, t = Q[k], th[k]; n = int(np.argmax(t > 0)) if (t > 0).any() else len(t)
                cr = lambda a, b: a + (b - a) * (0 - self.base.beyond(a[None])[0]) / (self.base.beyond(b[None])[0] - self.base.beyond(a[None])[0])
                q = np.vstack([cr(Q[k[-1]], Qr[0]), Qr[:n], cr(Qr[n - 1], Qr[n])]); q[[0, -1]] = self.base.snap(q[[0, -1]])
                ol = Outline(self.base, q, False, into=None, hmax=r['hmax'], turn=r['turn'])
                m = len(ol) // 2; probe = ol.q[m] + (ol.surf.move(ol.q[m:m + 1], ol.S[m:m + 1])[0] - ol.q[m])
                if inside(Q, probe[None])[0]: ol.S = -ol.S
            else: ol = Outline(self.base, Q, True, hmax=r['hmax'], turn=r['turn'])
            for s in (0.2, -r['w'] / 2, -r['w'] - 0.2):
                l = ol.qoff(s)
                dep = r['dep'].ev(l[:, 0], l[:, 1]) if not isinstance(r['dep'], float) else np.full(len(l), r['dep']); keep = np.abs(dep) > 0.4
                if ol.closed: l, keep = np.vstack([l, l[:1]]), np.append(keep, keep[0])
                k = 0
                while k < len(l):
                    if not keep[k]: k += 1; continue
                    e = k
                    while e + 1 < len(l) and keep[e + 1]: e += 1
                    if e > k: out.append(l[k:e + 1])
                    k = e + 1
        return out


def crease_lines(surf, diff, valid, k, levels=(-0.62, 0.0, 0.62), step=1.0, hmax=13.0, turn=20.0, lo=(-91, -91), hi=(91, 91)):
    """Rails along a crease of the implicit surface: contours of diff(p) = fa - fb on the surface, where valid(p) is true."""
    from skimage.measure import find_contours
    gx, gy = np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step); G = np.stack(np.meshgrid(gx, gy, indexing='ij'), -1).reshape(-1, 2)
    X = surf.P(G); D = diff(X).reshape(len(gx), len(gy)); out = []
    for lv in levels:
        for c in find_contours(D, lv * k):
            q = np.stack([np.interp(c[:, 0], np.arange(len(gx)), gx), np.interp(c[:, 1], np.arange(len(gy)), gy)], 1)
            ok = valid(surf.P(q)) & (np.hypot(q[:, 0], q[:, 1]) < 90.0); j = 0
            while j < len(q):
                if not ok[j]: j += 1; continue
                e = j
                while e + 1 < len(q) and ok[e + 1]: e += 1
                if e - j > 6: out.append(resample(surf, q[j:e + 1], False, hmax, turn, 2))
                j = e + 1
    return out


# ------------------------------------------------------------------------------------------------------------- vertex AO
def point_ao(X, N, occluders, rays=64, dist=80.0, lift=0.8):
    """Cosine-weighted visibility of surface points against occluder meshes (0 dark .. 1 open)."""
    V, F, o = [], [], 0
    for m in occluders: V += [Vector(p) for p in m.P]; F += [tuple(int(i) + o for i in f) for f in m.F]; o += len(m.P)
    bvh = BVHTree.FromPolygons(V, F); k = np.arange(rays) + 0.5; ph = k * math.pi * (3 - math.sqrt(5)); r = np.sqrt(k / rays); base = np.stack([r * np.cos(ph), r * np.sin(ph), np.sqrt(1 - r * r)], 1); out = np.ones(len(X))
    for i, (p, n) in enumerate(zip(X, N)):
        a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.8 else np.array([0, 1.0, 0]); t = np.cross(n, a); t /= np.linalg.norm(t); D = base @ np.stack([t, np.cross(n, t), n]); org = Vector(p + n * lift); hit = 0.0
        for d in D:
            h = bvh.ray_cast(org, Vector(d), dist)[3]
            if h is not None: hit += 1 - (h / dist) ** 0.8
        out[i] = 1 - hit / rays
    return out


def vertex_ao(mesh, occluders=(), rays=96, dist=90.0, seed=5, lift=0.6, mask=None):
    """Cosine-weighted visibility of every vertex (0 dark .. 1 open), rays up to `dist` mm against the mesh itself plus occluder meshes."""
    if BVHTree is None:                                            # without Blender (GitHub): the same rays through Embree
        from gear_head_sdf import Rays
        q = Rays([(m.P, m.F) for m in (mesh, *occluders)], False).ao(mesh.P, mesh.N, rays, dist, lift); return q if mask is None else np.where(mask, q, 1.0)
    V, F, o = [], [], 0
    for m in (mesh, *occluders):
        V += [Vector(p) for p in m.P]; F += [tuple(int(i) + o for i in f) for f in m.F]; o += len(m.P)
    bvh = BVHTree.FromPolygons(V, F)
    k = np.arange(rays) + 0.5; ph = k * math.pi * (3 - math.sqrt(5)); r = np.sqrt(k / rays); z = np.sqrt(1 - r * r)
    base = np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)
    out = np.ones(len(mesh.P)); cache = {}
    for i, (p, n) in enumerate(zip(mesh.P, mesh.N)):
        if mask is not None and not mask[i]: continue
        key = (round(p[0], 2), round(p[1], 2), round(abs(p[2]), 2), round(n[0], 2), round(n[1], 2), round(abs(n[2]), 2))
        if key in cache: out[i] = cache[key]; continue
        a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.8 else np.array([0, 1.0, 0]); t = np.cross(n, a); t /= np.linalg.norm(t); b = np.cross(n, t)
        D = base @ np.stack([t, b, n]); org = Vector(p + n * lift); hit = 0.0
        for d in D:
            loc = bvh.ray_cast(org, Vector(d), dist)
            if loc[3] is not None: hit += 1 - (loc[3] / dist) ** 0.8
        out[i] = cache[key] = 1 - hit / rays
    return out


def overlaps(a, b, shrink=0.0):
    """Number of intersecting triangle pairs of two meshes."""
    def tree(m, s):
        P = m.P - m.N * s if s else m.P
        return BVHTree.FromPolygons([Vector(p) for p in P], [tuple(int(i) for i in f) for f in m.F])
    return len(tree(a, shrink).overlap(tree(b, shrink)))
