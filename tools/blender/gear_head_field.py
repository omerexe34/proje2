"""Fast fields for the helmets: every form is a scalar function f(x, y, z) -> distance (mm, negative inside), compiled by numba. Game axes, only the right half (z >= 0).

Used by gear_head_forms.py (the six helmets) and gear_head_make.py (field -> dense mesh -> light mesh -> atlas -> maps).
Lines of a design are smooth curves (`curve`) or outlines with rounded corners (`outline`): no straight pieces that meet in a kink, so that the light runs
along every crease without a jump. Edges are true fillets (`rmax`, `rmin`: circle of radius r), wide blends are C2 (`smx`, `smn`).
"""
import json, math, os, struct, subprocess, tempfile
os.environ.setdefault('NUMBA_NUM_THREADS', '2')
import numba as nb
import numpy as np

RAD = math.pi / 180
jit = nb.njit(fastmath=True, error_model='numpy')


# ------------------------------------------------------------------------------------------------------------------ scalar tools
@jit
def rmax(a, b, r):
    """Intersection with an edge of radius r."""
    u, v = a + r, b + r
    return math.sqrt(u * u + v * v) - r if u > 0 and v > 0 else max(a, b)


@jit
def rmin(a, b, r):
    """Union with a hollow corner of radius r."""
    u, v = r - a, r - b
    return r - math.sqrt(u * u + v * v) if u > 0 and v > 0 else min(a, b)


@jit
def smx(a, b, k):
    h = max(k - abs(a - b), 0.0) / k; return max(a, b) + h * h * h * k / 6


@jit
def smn(a, b, k):
    h = max(k - abs(a - b), 0.0) / k; return min(a, b) - h * h * h * k / 6


@jit
def step(a, b, x):
    """0 at a, 1 at b, smooth (C2)."""
    t = min(max((x - a) / (b - a), 0.0), 1.0); return t * t * t * (t * (6 * t - 15) + 10)


@jit
def ell(x, y, z, rx, ry, rz, n):
    """Superellipsoid around the origin, first-order distance."""
    a, b, c = abs(x) / rx, abs(y) / ry, abs(z) / rz; s = a ** n + b ** n + c ** n + 1e-12; g = s ** (1 / n); f = g / s
    da, db, dc = f * a ** (n - 1) / rx, f * b ** (n - 1) / ry, f * c ** (n - 1) / rz; return (g - 1) / (math.sqrt(da * da + db * db + dc * dc) + 1e-9)


@jit
def ell2(x, z, rx, rz, n):
    a, b = abs(x) / rx, abs(z) / rz; s = a ** n + b ** n + 1e-12; g = s ** (1 / n); f = g / s; da, db = f * a ** (n - 1) / rx, f * b ** (n - 1) / rz; return (g - 1) / (math.sqrt(da * da + db * db) + 1e-9)


@jit
def tab(T, x):
    """Value of a `curve` at x."""
    n = len(T) - 2; u = (x - T[0]) * T[1]
    if u <= 0: return T[2]
    if u >= n - 1: return T[n + 1]
    i = int(u); t = u - i; p1, p2 = T[i + 2], T[i + 3]; p0 = T[i + 1] if i > 0 else 2 * p1 - p2; p3 = T[i + 4] if i + 2 < n else 2 * p2 - p1
    return p1 + .5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)))


@jit
def poly(px, py, Q):
    """Signed distance to an `outline`, negative inside (far away: distance to its box)."""
    dx, dy = max(Q[0, 0] - px, px - Q[1, 0]), max(Q[0, 1] - py, py - Q[1, 1])
    if dx > 30 or dy > 30: return max(dx, dy)
    best = 1e18; ins = False
    for j in range(2, len(Q) - 1):
        ax, ay, ex, ey = Q[j, 0], Q[j, 1], Q[j + 1, 0] - Q[j, 0], Q[j + 1, 1] - Q[j, 1]; wx, wy = px - ax, py - ay; t = min(1.0, max(0.0, (wx * ex + wy * ey) / (ex * ex + ey * ey + 1e-12))); ux, uy = wx - t * ex, wy - t * ey; d = ux * ux + uy * uy
        if d < best: best = d
        if (ay > py) != (ay + ey > py) and px < ax + ex * (py - ay) / ey: ins = not ins
    return -math.sqrt(best) if ins else math.sqrt(best)


@jit
def line(px, py, Q):
    """Distance to an open line (rows 2 …) and the side: positive on the left of its direction."""
    best = 1e18; s = 1.0
    for j in range(2, len(Q) - 1):
        ax, ay, ex, ey = Q[j, 0], Q[j, 1], Q[j + 1, 0] - Q[j, 0], Q[j + 1, 1] - Q[j, 1]; wx, wy = px - ax, py - ay; t = min(1.0, max(0.0, (wx * ex + wy * ey) / (ex * ex + ey * ey + 1e-12))); ux, uy = wx - t * ex, wy - t * ey; d = ux * ux + uy * uy
        if d < best - 1e-9: best = d; s = 1.0 if ex * wy - ey * wx > 0 else -1.0
    return s * math.sqrt(best)


# ------------------------------------------------------------------------------------------------------------------ curves and outlines
def curve(*pts, soft=1.5):
    """Smooth function through (x, y) points, constant outside: table for `tab`."""
    from scipy.interpolate import Akima1DInterpolator, PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    p = np.array(sorted(pts), float); x = np.arange(p[0, 0], p[-1, 0] + 1, 1.0); f = (Akima1DInterpolator if len(p) > 4 else PchipInterpolator)(p[:, 0], p[:, 1]) if len(p) > 2 else lambda q: np.interp(q, p[:, 0], p[:, 1]); y = f(np.minimum(x, p[-1, 0]))
    if soft: y = 2 * y - 0 * y if soft < 0 else gaussian_filter1d(np.r_[2 * y[0] - y[12:0:-1], y, 2 * y[-1] - y[-2:-14:-1]], soft)[12:-12] if len(y) > 14 else y
    return np.r_[p[0, 0], 1.0, y]


def boxed(q): q = np.asarray(q, float); return np.ascontiguousarray(np.vstack([q.min(0), q.max(0), q]))


def outline(pts, r=3.0, grow=0.0):
    """Closed outline with rounded corners (x, y[, radius]) for `poly`; sides may bulge: (x, y, radius, bulge of the side that starts here in mm)."""
    P = [tuple(p) + (r, 0.0)[len(p) - 2:] for p in pts]; n = len(P); q = np.array([p[:2] for p in P]); s = 1 if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) > 0 else -1
    # sides as arcs (through a bulge) of up to 16 pieces, corners as circles between them
    side = []
    for i in range(n):
        a, b, h = q[i], q[(i + 1) % n], P[i][3]; m = 1 if abs(h) < 1e-6 else 24; t = np.linspace(0, 1, m + 1)[:, None]; e = b - a; nn = np.array([e[1], -e[0]]) / np.linalg.norm(e) * s; side.append(a + e * t + nn * h * 4 * t * (1 - t))
    out = []
    for i in range(n):
        A, B, rr = side[i - 1], side[i], P[i][2]
        if rr <= 0: out.append([B[0]]); continue
        # circle that touches both sides: found on finely divided sides
        fa, fb = _fine(A)[::-1], _fine(B); u, v = fa[1] - fa[0], fb[1] - fb[0]; ang = math.acos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))
        if ang > math.pi - .03: out.append([B[0]]); continue
        ta = min(rr / math.tan(ang / 2), .48 * _len(fa), .48 * _len(fb)); pa, pb = _at(fa, ta), _at(fb, ta); c = q[i]; k = max(5, int((math.pi - ang) / .10)); w = math.cos((math.pi - ang) / 2); t = np.linspace(0, 1, k + 1)[:, None]
        out.append(((1 - t) ** 2 * pa + 2 * w * t * (1 - t) * c + t ** 2 * pb) / ((1 - t) ** 2 + 2 * w * t * (1 - t) + t ** 2))          # exact arc between straight sides
    Q = []
    for i in range(n):
        Q.extend(np.asarray(out[i], float)); S = side[i]
        if len(S) > 2: a, b = np.asarray(out[i][-1], float), np.asarray(out[(i + 1) % n][0], float); L0 = np.linalg.norm(S - a, axis=1).argmin(); L1 = np.linalg.norm(S - b, axis=1).argmin(); Q.extend(S[L0 + 1:max(L1, L0 + 1)])
    Q = np.array(Q); Q = Q[np.r_[True, np.linalg.norm(np.diff(Q, axis=0), axis=1) > 1e-3]]
    if grow:
        d = np.roll(Q, -1, 0) - np.roll(Q, 1, 0); d /= np.linalg.norm(d, axis=1, keepdims=True); Q = Q + np.c_[d[:, 1], -d[:, 0]] * s * grow
    return boxed(np.vstack([Q, Q[:1]]))


def _fine(S): t = np.linspace(0, len(S) - 1, 200); return np.stack([np.interp(t, np.arange(len(S)), S[:, i]) for i in (0, 1)], 1)
def _len(S): return np.linalg.norm(np.diff(S, axis=0), axis=1).sum()


def _at(S, d): L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]; return np.array([np.interp(d, L, S[:, i]) for i in (0, 1)])


def flow(*pts, n=160, closed=False):
    """Smooth line through points (x, y) for `line`."""
    from scipy.interpolate import CubicSpline
    p = np.array(pts, float); p = np.vstack([p, p[:1]]) if closed else p; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** .6)]; return boxed(CubicSpline(t, p, bc_type='periodic' if closed else 'natural')(np.linspace(0, t[-1], n)))


# ------------------------------------------------------------------------------------------------------------------ many points at once
_ev = {}


def many(f):
    """f(x, y, z) for arrays: g(P) -> values."""
    if f not in _ev:
        @nb.njit(parallel=True, fastmath=True, error_model='numpy')
        def run(P):
            out = np.empty(len(P))
            for i in nb.prange(len(P)): out[i] = f(P[i, 0], P[i, 1], abs(P[i, 2]))
            return out

        @nb.njit(parallel=True, fastmath=True, error_model='numpy')
        def slope(P, e):
            out = np.empty((len(P), 3))
            for i in nb.prange(len(P)):
                x, y, z = P[i, 0], P[i, 1], P[i, 2]; out[i, 0] = (f(x + e, y, abs(z)) - f(x - e, y, abs(z))) / (2 * e); out[i, 1] = (f(x, y + e, abs(z)) - f(x, y - e, abs(z))) / (2 * e); out[i, 2] = (f(x, y, abs(z + e)) - f(x, y, abs(z - e))) / (2 * e)
            return out
        _ev[f] = run, slope
    run, slope = _ev[f]; g = lambda P: run(np.ascontiguousarray(P, float)); g.slope = lambda P, e=.15: slope(np.ascontiguousarray(P, float), e); return g


def unit(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def drop(f, P, it=3, e=.15, reach=1.0):
    """Moves points along the slope of f onto f = 0. -> points, normals"""
    P = np.array(P, float); mid = np.abs(P[:, 2]) < 1e-6
    for _ in range(it):
        G = f.slope(P, e); G[mid, 2] = 0; g2 = np.maximum(np.sum(G * G, 1), .09); P = P - G * np.clip(f(P) / g2, -reach, reach)[:, None]; P[mid, 2] = 0
    G = f.slope(P, e); G[mid, 2] = 0; return P, unit(G)


def dense(f, h=1.0, lo=(-190, -175), hi=(250, 175), wide=150.0, it=3):
    """Marching cubes in a narrow band, then every point is moved onto the exact surface. Half that ends on z = 0. -> P, N, F"""
    from skimage.measure import marching_cubes
    b = 6; H = h * b; lo = np.array([*lo, 0.0]); hi = np.array([*hi, wide]); nc = np.ceil((hi - lo) / H).astype(int); C = np.stack(np.meshgrid(*[np.arange(n) for n in nc], indexing='ij'), -1).reshape(-1, 3); d = f(lo + (C + .5) * H); near = np.abs(d) < H * 1.05 + 1.5
    N = nc * b + 1; V = np.repeat(np.repeat(np.repeat(d.reshape(nc).astype(np.float32), b, 0), b, 1), b, 2); V = np.pad(V, ((0, 1),) * 3, mode='edge'); mask = np.zeros(N, bool)
    for q in C[near] * b: mask[q[0]:q[0] + b + 1, q[1]:q[1] + b + 1, q[2]:q[2] + b + 1] = True
    J = np.argwhere(mask); V[mask] = f(lo + J * h); P, F, _, _ = marching_cubes(V, 0.0, spacing=(h,) * 3, allow_degenerate=False); P = P + lo; F = F.astype(np.int64); m0 = P[:, 2] < 1e-6; P[m0, 2] = 0; P[~m0, 2] = np.maximum(P[~m0, 2], 1e-3)
    Q, Nn = drop(f, P, it, reach=.6 * h); P = Q; P[~m0, 2] = np.maximum(P[~m0, 2], 1e-4); a = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    if np.sum(a * Nn[F].mean(1)) < 0: F = F[:, ::-1]
    return P, Nn, F


HERE = os.path.dirname(os.path.abspath(__file__))


def light(jobs):
    """Fewer triangles with the points of the dense mesh (tools/blender/gear_head_light.mjs: meshoptimizer; counts how far surface AND normal move).
    jobs: [dict(P, N, F, tris, normal weight, W = importance per point)] -> [(P, N, F)]"""
    with tempfile.TemporaryDirectory() as d:
        L = []
        for i, j in enumerate(jobs):
            P, N, F = (np.ascontiguousarray(j[k]) for k in 'PNF'); W = np.asarray(j.get('W', np.ones(len(P)))); p = os.path.join(d, str(i)); P.astype('<f4').tofile(p + 'p'); (N * W[:, None]).astype('<f4').tofile(p + 'n'); F.astype('<u4').tofile(p + 'f'); L.append(dict(f=p, tris=int(j['tris']), w=float(j.get('nw', .5)), err=float(j.get('err', 1.0))))
        json.dump(L, open(os.path.join(d, 'jobs.json'), 'w')); subprocess.run(['node', os.path.join(HERE, 'gear_head_light.mjs'), os.path.join(d, 'jobs.json')], check=True); out = []
        for i, j in enumerate(jobs): F = np.fromfile(os.path.join(d, f'{i}o'), '<u4').reshape(-1, 3).astype(np.int64); u, inv = np.unique(F, return_inverse=True); out.append((np.asarray(j['P'])[u], np.asarray(j['N'])[u], inv.reshape(-1, 3)))
    return out
