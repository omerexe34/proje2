"""Rider generator A, part 3: signed-distance toolkit (numpy). Negative inside. Points are (n,3) float32 arrays."""
import numpy as np
from skimage import measure

F32 = np.float32
CH = 48000                                   # points per chunk: keeps every temporary inside the CPU cache


def ev(f, P):
    """Evaluates f on many points in cache-sized chunks."""
    P = np.asarray(P, F32)
    if len(P) <= CH: return np.asarray(f(P), F32)
    return np.concatenate([np.asarray(f(P[i:i + CH]), F32) for i in range(0, len(P), CH)])


def grad(f, P, e=4e-4):
    """Central-difference gradient (not normalised)."""
    P = np.asarray(P, F32); g = np.empty_like(P)
    for k in range(3):
        d = np.zeros(3, F32); d[k] = e
        g[:, k] = (ev(f, P + d) - ev(f, P - d)) / (2 * e)
    return g


# ---- combining ---------------------------------------------------------------------------------------------------
def smin(a, b, k):
    if np.isscalar(k) and k <= 0: return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * h * k * (1 / 6)
def smax(a, b, k): return -smin(-a, -b, k)
def cut(a, b, k=0.0): return smax(a, -b, k)                     # a minus b
def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mix(a, b, t): return a + (b - a) * t
def bump(x, c, w): return np.exp(-((x - c) / w) ** 2)


# ---- primitives --------------------------------------------------------------------------------------------------
def length(P): return np.sqrt(np.einsum('ij,ij->i', P, P))
def sphere(P, c, r): return length(P - np.asarray(c, F32)) - r
def ellipsoid(P, c, r, R=None):
    """R: 3x3 with the ellipsoid's axes as columns."""
    q = P - np.asarray(c, F32)
    if R is not None: q = q @ np.asarray(R, F32)
    r = np.asarray(r, F32); k0 = length(q / r); k1 = length(q / (r * r))
    return np.where(k0 < 1e-3, -r.min(), k0 * (k0 - 1) / np.maximum(k1, 1e-6))
def box(P, c, h, r=0.0, R=None):
    """h: half sizes, r: edge radius (inside the half sizes)."""
    q = P - np.asarray(c, F32)
    if R is not None: q = q @ np.asarray(R, F32)
    d = np.abs(q) - (np.asarray(h, F32) - r)
    return length(np.maximum(d, 0)) + np.minimum(d.max(1), 0) - r
def plane(P, c, n):
    n = np.asarray(n, float); n = n / np.linalg.norm(n)
    return (P - np.asarray(c, F32)) @ n.astype(F32)
def capsule(P, a, b, ra, rb=None):
    """Round cone (approximate: radius interpolated along the axis)."""
    a, b = np.asarray(a, F32), np.asarray(b, F32); rb = ra if rb is None else rb
    ab = b - a; q = P - a; t = np.clip(q @ ab / (ab @ ab), 0, 1)
    return length(q - t[:, None] * ab) - (ra + (rb - ra) * t)
def polyline(P, pts, r, closed=False):
    """Tube through pts; r scalar or per point. Also returns nothing else: use nearest_on_polyline for the parameter."""
    d, t = nearest_on_polyline(P, pts, closed); r = np.asarray(r, F32)
    return d - (r if r.ndim == 0 else np.interp(t, np.arange(len(r)), r).astype(F32))
def nearest_on_polyline(P, pts, closed=False):
    pts = np.asarray(pts, F32); n = len(pts); best = np.full(len(P), 1e9, F32); T = np.zeros(len(P), F32)
    for i in range(n if closed else n - 1):
        a, b = pts[i], pts[(i + 1) % n]; ab = b - a; q = P - a
        t = np.clip(q @ ab / max(float(ab @ ab), 1e-12), 0, 1); d = length(q - t[:, None] * ab)
        m = d < best; best = np.where(m, d, best); T = np.where(m, i + t, T)
    return best, T


def poly2(X, Y, pts):
    """Exact signed distance to a closed 2D polygon (pts: (n,2)); negative inside."""
    from rider_a_native import poly
    return poly(X, Y, pts)
def chaikin(pts, n=2, closed=True):
    """Corner cutting: turns a control polygon into a smooth outline."""
    P = np.asarray(pts, float)
    for _ in range(n):
        Q = np.roll(P, -1, 0) if closed else P[1:]; A = P if closed else P[:-1]
        R = np.empty((2 * len(A), P.shape[1])); R[0::2] = .75 * A + .25 * Q; R[1::2] = .25 * A + .75 * Q
        P = R if closed else np.vstack([P[:1], R, P[-1:]])
    return P
def extrude(d2, z, h, r=0.0):
    """2D distance d2 extruded to |z| < h with edge radius r."""
    a = d2 + r; b = np.abs(z) - h + r
    return np.minimum(np.maximum(a, b), 0) + np.sqrt(np.maximum(a, 0) ** 2 + np.maximum(b, 0) ** 2) - r


# ---- swept profiles: limbs and torso ---------------------------------------------------------------------------------
class Sweep:
    """A body part as a table of cross-sections along a curved axis.

    pts:  (n,3) axis points;  front: direction that counts as "front" (made perpendicular to the axis at each station)
    rows: per axis point (front, back, left/outer, right/inner radius[, superellipse power])
    The value returned is close to a distance near the surface. The ends are closed with round caps.
    """
    def __init__(self, pts, front, rows, dense=40, side=None):
        pts = np.asarray(pts, float); rows = np.asarray(rows, float); n = len(pts)
        if rows.shape[1] == 4: rows = np.hstack([rows, np.full((n, 1), 2.0)])
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        from scipy.interpolate import PchipInterpolator, CubicSpline
        s = np.linspace(0, L[-1], dense)
        self.C = (CubicSpline(L, pts)(s) if n > 2 else pts[0] + (pts[1] - pts[0]) * (s / L[-1])[:, None]).astype(F32)
        self.R = PchipInterpolator(L, rows)(s).astype(F32); self.s = s; self.len = L[-1]
        T = np.gradient(self.C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        fr = np.asarray(front, float); fr = np.broadcast_to(fr, (n, 3)) if fr.ndim == 1 else fr
        fr = np.stack([np.interp(s, L, fr[:, k]) for k in range(3)], 1)
        U = fr - T * np.einsum('ij,ij->i', fr, T)[:, None]; U /= np.linalg.norm(U, axis=1, keepdims=True)
        self.T, self.U = np.ascontiguousarray(T, F32), np.ascontiguousarray(U, F32); self.W = np.ascontiguousarray(np.cross(T, U), F32)     # W: "side" axis = T x U
        self.C, self.R = np.ascontiguousarray(self.C), np.ascontiguousarray(self.R)

    def local(self, P):
        """distance, arc length s (extrapolated past the ends) and section coordinates u (front), w (side)."""
        from rider_a_native import sweep
        return sweep(P, self.C, self.T, self.U, self.W, self.R, float(self.s[1] - self.s[0]))

    def __call__(self, P, grow=0.0): return self.local(P)[0] - grow


# ---- meshing ------------------------------------------------------------------------------------------------------
def volume(f, lo, hi, h, block=8, slack=1.5):
    """Samples f on a grid, but only in blocks near the surface; elsewhere a value with the right sign."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); nb = np.maximum(1, np.ceil((hi - lo) / (h * block)).astype(int)); n = nb * block + 1
    I = np.stack(np.meshgrid(*[np.arange(k) for k in nb], indexing='ij'), -1).reshape(-1, 3)
    d = ev(f, lo + (I + 0.5) * block * h); far = np.abs(d) > slack * np.sqrt(3) / 2 * block * h
    vol = np.pad(np.repeat(np.repeat(np.repeat(d.reshape(nb), block, 0), block, 1), block, 2), ((0, 1),) * 3, mode='edge').astype(F32)
    o = np.arange(block + 1); O = np.stack(np.meshgrid(o, o, o, indexing='ij'), -1).reshape(-1, 3); A = I[~far] * block
    for i in range(0, len(A), 64):
        Q = (A[i:i + 64, None] + O[None]).reshape(-1, 3); vol[Q[:, 0], Q[:, 1], Q[:, 2]] = ev(f, lo + Q * h)
    return vol, lo


def mesh(f, lo, hi, h, block=8, slack=1.5, polish=2, level=0.0):
    """Isosurface of f as (V, T). polish: Newton steps that pull the vertices exactly onto the surface."""
    vol, lo = volume((lambda P: f(P) - level) if level else f, lo, hi, h, block, slack)
    V, T, _, _ = measure.marching_cubes(vol, 0.0, spacing=(h, h, h)); V = V + lo
    for _ in range(polish):
        d = ev(f, V) - level; g = grad(f, V, h * .4); g2 = np.maximum((g * g).sum(1), .05); st = np.clip(d / g2, -h, h)
        V = V - g * st[:, None]
    return V.astype(np.float64), T.astype(np.int64)


def grid(f, lo, hi, h):
    """Dense sample grid (values, origin, cell) for the cloth collider."""
    n = np.ceil((np.asarray(hi) - np.asarray(lo)) / h).astype(int) + 1
    G = np.empty(n, F32); y, z = np.meshgrid(np.arange(n[1]), np.arange(n[2]), indexing='ij'); base = np.stack([np.zeros(y.size), y.ravel(), z.ravel()], 1) * h + np.asarray(lo)
    for i in range(0, n[0], 4):
        k = min(4, n[0] - i); P = np.concatenate([base + [j * h, 0, 0] for j in range(i, i + k)]); G[i:i + k] = ev(f, P).reshape(k, n[1], n[2])
    return G, np.asarray(lo, float), float(h)


def components(V, T, keep=1):
    """Keeps the largest connected pieces."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    n = len(V); E = np.concatenate([T[:, :2], T[:, 1:]]); _, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)), False)
    c = np.bincount(lab[T[:, 0]]); ok = np.argsort(-c)[:keep]; m = np.isin(lab[T[:, 0]], ok); T = T[m]; u, inv = np.unique(T, return_inverse=True)
    return V[u], inv.reshape(T.shape)


def vnormals(V, T):
    """Angle-weighted vertex normals."""
    V = np.asarray(V, float); P = V[T]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    N = np.zeros_like(V)
    for k in range(3):
        a = P[:, (k + 1) % 3] - P[:, k]; b = P[:, (k + 2) % 3] - P[:, k]
        c = np.einsum('ij,ij->i', a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-20)
        w = np.arccos(np.clip(c, -1, 1))[:, None]
        for j in range(3): N[:, j] += np.bincount(T[:, k], (n * w)[:, j], len(V))
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-20)
