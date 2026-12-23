"""Building blocks of the street kit: beams, rounded boxes, turned parts, bent sheets with holes, vehicle shells, and the materials that
only street furniture, vehicles and race dressing need. Axes as everywhere: x right, y into the picture, z up; metres."""
import math
from contextlib import contextmanager
import numpy as np
from scipy.spatial import Delaunay
import surf as S
from surf import C, Mat, mix, sample, sat, sc
from noise import cells, fbm, rand, step
from lettering import art, canvas, width, write  # noqa: F401


class Now:
    """The light of the picture that is being baked: materials and models look here for night and day."""
    look = None; lit = 0.0                                                      # lit: share of lights that are on (0 by day)


def night(): return Now.lit > 0


# ---------------------------------------------------------------------------------------------------- curves
def spline(P, n=6, closed=False):
    """Smooth curve through the points (Catmull-Rom), n pieces between two points."""
    P = np.asarray(P, float); m = len(P); out = []
    for i in range(m if closed else m - 1):
        p1, p2 = P[i], P[(i + 1) % m]; p0 = P[i - 1] if i or closed else 2 * p1 - p2; p3 = P[(i + 2) % m] if i < m - 2 or closed else 2 * p2 - p1
        for k in range(n): t = k / n; out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    if not closed: out.append(P[-1])
    return np.array(out)


def rrect(x0, x1, y0, y1, r, n=3):
    """Rounded rectangle, counter-clockwise. r: one radius or four (lower left, lower right, upper right, upper left)."""
    r = (r,) * 4 if np.isscalar(r) else r; out = []
    for (cx, cy, a), q in zip(((x0 + r[0], y0 + r[0], 180), (x1 - r[1], y0 + r[1], 270), (x1 - r[2], y1 - r[2], 0), (x0 + r[3], y1 - r[3], 90)), r):
        if q < 1e-6: out.append((cx, cy)); continue
        for k in range(n + 1): t = math.radians(a + 90 * k / n); out.append((cx + q * math.cos(t), cy + q * math.sin(t)))
    return np.array(out)


def rpoly(P, r, n=3):
    """Any convex or concave polygon with rounded corners. r: one radius or one per corner."""
    P = np.asarray(P, float); m = len(P); r = [r] * m if np.isscalar(r) else r; out = []
    for i in range(m):
        a, p, c = P[i - 1], P[i], P[(i + 1) % m]; u, v = a - p, c - p; lu, lv = np.linalg.norm(u), np.linalg.norm(v); u /= lu; v /= lv; q = r[i]
        if q < 1e-6: out.append(p); continue
        h = math.acos(np.clip(u @ v, -1, 1)) / 2; d = min(q / math.tan(h), lu * 0.48, lv * 0.48); A, B2 = p + u * d, p + v * d
        for k in range(n + 1): t = k / n; out.append((1 - t) ** 2 * A + 2 * t * (1 - t) * (p * 0.92 + (A + B2) * 0.04) + t * t * B2)
    return np.array(out)


def circle(x, y, r, n=20, a0=0.0): k = np.radians(a0) + np.arange(n) * 2 * math.pi / n; return np.column_stack([x + r * np.cos(k), y + r * np.sin(k)])


def offset(P, d):
    """Closed counter-clockwise polygon moved outwards by d."""
    P = np.asarray(P, float); e = np.roll(P, -1, 0) - P; e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12; n = np.column_stack([e[:, 1], -e[:, 0]]); m = n + np.roll(n, 1, 0); m /= np.maximum((m * m).sum(1, keepdims=True) / 2, 0.45); return P + m * d


def inside(poly, p):
    poly, p = np.asarray(poly), np.asarray(p); x, y = p[:, 0], p[:, 1]; a, b = poly, np.roll(poly, -1, 0); r = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 == y1: continue
        k = (y0 > y) != (y1 > y); r ^= k & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return r


def segdist(p, a, b):
    """Distance of points (n, 2) to the segment a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; t = np.clip(((p - a) @ d) / (d @ d + 1e-20), 0, 1); return np.linalg.norm(p - a - t[:, None] * d, axis=1)


def tri2d(outline, holes, xs, ys, pad=0.45):
    """Triangles of a polygon with holes: all outline points stay, inner points come from the grid xs × ys. → points, triangles (counter-clockwise)"""
    outline = np.asarray(outline, float); holes = [np.asarray(h, float) for h in holes]; g = np.array([(x, y) for x in xs for y in ys], float).reshape(-1, 2); hh = min(np.median(np.diff(xs)) if len(xs) > 1 else 1e9, np.median(np.diff(ys)) if len(ys) > 1 else 1e9)
    k = inside(outline, g)
    for h in holes: k &= ~inside(h, g)
    g = g[k]
    for q in [outline, *holes]:
        for a, b in zip(q, np.roll(q, -1, 0)):
            if not len(g): break
            m = (a + b) / 2; L = np.linalg.norm(b - a); g = g[(np.linalg.norm(g - m, axis=1) > L * 0.56) & (segdist(g, a, b) > min(pad * hh, 0.6 * L + 0.004))]
    loops = [[tuple(p) for p in q] for q in (outline, *holes)]
    for _ in range(6):                                                         # outline edges that the triangulation misses are halved until all of them exist
        P = np.concatenate([np.array(l) for l in loops] + [g]); key = np.round(P * 1e5).astype(np.int64); _, i, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.reshape(-1); Q = P[i]; t = Delaunay(Q).simplices; E = {(min(a, b), max(a, b)) for q in t for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[0]))}; o = 0; miss = False; new = []
        for l in loops:
            n = len(l); out = []
            for k in range(n):
                a, b = inv[o + k], inv[o + (k + 1) % n]; out.append(l[k])
                if a != b and (min(a, b), max(a, b)) not in E: out.append(((l[k][0] + l[(k + 1) % n][0]) / 2, (l[k][1] + l[(k + 1) % n][1]) / 2)); miss = True
            o += n; new.append(out)
        if not miss: break
        loops = new
    P = Q; c = P[t].mean(1); k = inside(outline, c)
    for h in holes: k &= ~inside(h, c)
    t = t[k]; a, b, c = P[t[:, 0]], P[t[:, 1]], P[t[:, 2]]; ar = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); t = np.where((ar < 0)[:, None], t[:, ::-1], t); return P, t[np.abs(ar) > 1e-9]


def dense(P, most=0.35):
    """Closed polygon with long edges divided (windows in curved sides follow the bend)."""
    P = np.asarray(P, float); out = []
    for a, b in zip(P, np.roll(P, -1, 0)): n = max(1, int(math.ceil(np.linalg.norm(b - a) / most - 1e-6))); out += [a + (b - a) * k / n for k in range(n)]
    return np.array(out)


# ---------------------------------------------------------------------------------------------------- solids
def frame(p, q, up=(0, 0, 1)):
    """Matrix with x from p to q and z as close to `up` as possible; and the length."""
    p, q = np.asarray(p, float), np.asarray(q, float); t = q - p; L = np.linalg.norm(t); t = t / L; s = np.cross(np.asarray(up, float), t); n = np.linalg.norm(s)
    if n < 1e-5: s = np.cross((0, 1.0, 0), t); n = np.linalg.norm(s)
    s = s / n; m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = t, s, np.cross(t, s), p; return m, L


def rbox(b, x0, x1, y0, y1, z0, z1, mat, r=0.008, skip='', along='x', rnd=None, end=None):
    """Box with softly rounded edges. uv in metres with u along `along` (wood grain). skip like B.box; end: material of the two ends (end grain)."""
    r = min(r, (x1 - x0) * .4, (y1 - y0) * .4, (z1 - z0) * .4); X, Y, Z = (x0, x1), (y0, y1), (z0, z1); has = {'x': ('l' not in skip, 'r' not in skip), 'y': ('f' not in skip, 'b' not in skip), 'z': ('u' not in skip, 't' not in skip)}; sid = b._sid(); rn = float(b.r.random()) if rnd is None else rnd; o = (rn * 7919) % 40
    def pt(f, i, j, k):
        """Corner (i, j, k) of the face f ('x', 'y', 'z'): moved inwards along the other two axes."""
        a = X[i] + (0 if f == 'x' or not has['x'][i] else (r if i == 0 else -r)); c = Y[j] + (0 if f == 'y' or not has['y'][j] else (r if j == 0 else -r)); d = Z[k] + (0 if f == 'z' or not has['z'][k] else (r if k == 0 else -r)); return (a, c, d)
    ax = 'xyz'.index(along); O = (x0, y0, z0)
    def put(P, m, n):
        w = 1 if n == 2 and ax != 1 else (2 if n != 2 and ax != 2 else 0); w = {0: (1 if n == 2 else 2), 1: (0 if n == 2 else 2), 2: (0 if n == 1 else 1)}[ax]
        b.face(P, m, [(p[ax] - O[ax] + o, p[w] - O[w] + o * .37 + n * .5) for p in P], rn, False, sid)
    em = end or mat
    for i, f, m in ((0, True, 0), (1, False, 0)):
        if has['x'][i]: P = [pt('x', i, 0, 0), pt('x', i, 1, 0), pt('x', i, 1, 1), pt('x', i, 0, 1)]; put(P[::-1] if f else P, em if ax == 0 else mat, 0)
        if has['y'][i]: P = [pt('y', 0, i, 0), pt('y', 1, i, 0), pt('y', 1, i, 1), pt('y', 0, i, 1)]; put(P if f else P[::-1], em if ax == 1 else mat, 1)
        if has['z'][i]: P = [pt('z', 0, 0, i), pt('z', 1, 0, i), pt('z', 1, 1, i), pt('z', 0, 1, i)]; put(P[::-1] if f else P, em if ax == 2 else mat, 2)
    for i in (0, 1):
        for j in (0, 1):
            sg = (i == j)
            if has['x'][i] and has['y'][j]: P = [pt('x', i, j, 0), pt('y', i, j, 0), pt('y', i, j, 1), pt('x', i, j, 1)]; put(P if sg else P[::-1], mat, 1)
            if has['y'][i] and has['z'][j]: P = [pt('y', 0, i, j), pt('z', 0, i, j), pt('z', 1, i, j), pt('y', 1, i, j)]; put(P[::-1] if not sg else P, mat, 1)
            if has['x'][i] and has['z'][j]: P = [pt('z', i, 0, j), pt('x', i, 0, j), pt('x', i, 1, j), pt('z', i, 1, j)]; put(P[::-1] if not sg else P, mat, 2)
            for k in (0, 1):
                if has['x'][i] and has['y'][j] and has['z'][k]: P = [pt('x', i, j, k), pt('y', i, j, k), pt('z', i, j, k)]; put(P[::-1] if (i + j + k) % 2 == 0 else P, mat, 1)


def beam(b, p, q, w, h, mat, up=(0, 0, 1), r=0.006, skip='', rnd=None, end=None):
    """Squared timber or bar from p to q: w wide (level), h high; the grain runs along it."""
    m, L = frame(p, q, up)
    with b.at(m=m): rbox(b, 0, L, -w / 2, w / 2, -h / 2, h / 2, mat, r, skip, 'x', rnd, end)


def cyl(b, p, q, r, mat, n=10, caps=True): b.tube([p, q], r, mat, n, caps)


def turn(b, prof, mat, n=20, a0=0.0, a1=360.0, smooth=True, sharp=False):
    """Turned part around the local z axis. prof: (radius, height[, material of the piece that ends here]) with the outside visible when
    going upwards. uv: u = angle in turns, v = metres along the profile."""
    full = a1 - a0 >= 360; m = n if full else n + 1; k = np.radians(a0 + (a1 - a0) * np.arange(m) / n); c, s = np.cos(k), np.sin(k); sid = b._sid(); ln = 0.0; rn = float(b.r.random())
    for i in range(len(prof) - 1):
        (r0, h0), (r1, h1) = prof[i][:2], prof[i + 1][:2]; ma = prof[i + 1][2] if len(prof[i + 1]) > 2 else mat; d = math.hypot(r1 - r0, h1 - h0); sd = (sid + 2 * i if sharp else sid) if smooth else 0
        if sharp: b._sid()
        for a in range(n):
            e = (a + 1) % m; u0, u1 = a / n, (a + 1) / n; A, B2, C2, D = (r0 * c[a], r0 * s[a], h0), (r0 * c[e], r0 * s[e], h0), (r1 * c[e], r1 * s[e], h1), (r1 * c[a], r1 * s[a], h1); t = ((u0, ln), (u1, ln), (u1, ln + d), (u0, ln + d))
            if r0 < 1e-6 and r1 < 1e-6: continue
            if r0 < 1e-6: b.face((A, C2, D), ma, (t[0], t[2], t[3]), rn, False, sd)
            elif r1 < 1e-6: b.face((A, B2, C2), ma, t[:3], rn, False, sd)
            else: b.face((A, B2, C2, D), ma, t, rn, False, sd)
        ln += d


def skin(b, rows, mat, closed=False, uv=None, two=False, rnd=0.5, flip=False, soft=True):
    """Surface through rows of points (all rows equally long); visible side: along a row to the right, next row upwards."""
    sid = b._sid(); m = len(rows); n = len(rows[0])
    for j in range(m - 1):
        for i in range(n if closed else n - 1):
            k = (i + 1) % n; t = ((i / (n - 1 + closed), j / (m - 1)), ((i + 1) / (n - 1 + closed), j / (m - 1)), ((i + 1) / (n - 1 + closed), (j + 1) / (m - 1)), (i / (n - 1 + closed), (j + 1) / (m - 1))); t = [(uv[0] * a, uv[1] * c) for a, c in t] if uv else t; q = (rows[j][i], rows[j][k], rows[j + 1][k], rows[j + 1][i]); ma = mat(i, j) if callable(mat) else mat; b.face(q, ma, t, rnd, flip, sid if soft else 0)
            if two: b.face(q[1:] + q[:1], ma, [*t[1:], t[0]], rnd, not flip, sid + 1 if soft else 0)      # along the same diagonal as the front


def sweep(b, path, prof, mat, closed=False, up=(0, 0, 1), caps=False, uvk=1.0):
    """A cross-section dragged along a path. prof: points (sideways to the right of the path seen from above, up), counter-clockwise when
    drawn with the right side to the right."""
    P = np.asarray(path, float); m = len(P); rows = []; up = np.asarray(up, float); sid = b._sid(); ln = [0.0]; n = len(prof)
    for i in range(m):
        a = P[i - 1] if i or closed else P[i]; c = P[(i + 1) % m] if i < m - 1 or closed else P[i]; t = c - a; t /= np.linalg.norm(t); s = np.cross(t, up); s /= np.linalg.norm(s) + 1e-12; u = np.cross(s, t); k = 1.0
        if (i and i < m - 1) or closed: d1 = P[i] - a; d1 /= np.linalg.norm(d1); k = 1 / max(0.5, abs(d1 @ t))
        rows.append([P[i] + s * x * k + u * z for x, z in prof]); ln.append(ln[-1] + (np.linalg.norm(P[(i + 1) % m] - P[i]) if i < m - 1 or closed else 0))
    for i in range(m if closed else m - 1):
        A, D = rows[i], rows[(i + 1) % m]
        for j in range(n): e = (j + 1) % n; b.face((A[j], D[j], D[e], A[e]), mat, ((ln[i] * uvk, j / n), (ln[i + 1] * uvk, j / n), (ln[i + 1] * uvk, (j + 1) / n), (ln[i] * uvk, (j + 1) / n)), 0.5, False, sid)
    if caps: b.face(rows[0], mat); b.face(rows[-1][::-1], mat)


def rope(p, q, sag, n=12):
    p, q = np.asarray(p, float), np.asarray(q, float); return [p + (q - p) * t - np.array([0, 0, sag * 4 * t * (1 - t)]) for t in np.linspace(0, 1, n + 1)]


def spheroid(b, x, y, z, r, mat, n=8, m=4, sq=1.0, top=True, rnd=None):
    """Fruit, knobs, heads: a ball (only the upper part when top) with one random number, so that every piece has its own colour."""
    rn = float(b.r.random()) if rnd is None else rnd; sid = b._sid(); lo = -0.35 if top else -math.pi / 2; rows = []; t0 = b.r.random() * 6.28
    for j in range(m + 1): e = lo + (math.pi / 2 - lo) * j / m; rows.append([(x + r * math.cos(e) * math.cos(t0 + 2 * math.pi * i / n), y + r * math.cos(e) * math.sin(t0 + 2 * math.pi * i / n), z + r * sq * math.sin(e)) for i in range(n)])
    for j in range(m):
        for i in range(n):
            k = (i + 1) % n; uv = ((i / n, j / m), ((i + 1) / n, j / m), ((i + 1) / n, (j + 1) / m), (i / n, (j + 1) / m))
            if j == m - 1: b.face((rows[j][i], rows[j][k], (x, y, z + r * sq)), mat, uv[:3], rn, False, sid)
            else: b.face((rows[j][i], rows[j][k], rows[j + 1][k], rows[j + 1][i]), mat, uv, rn, False, sid)


def plate(b, x0, x1, z0, z1, y, mat, t=0.01, edge=None, r=0.0):
    """Upright sign board facing the street, picture on the front."""
    if r:
        P = rrect(x0, x1, z0, z1, r); b.face([(p[0], y, p[1]) for p in P], mat, [((p[0] - x0) / (x1 - x0), (p[1] - z0) / (z1 - z0)) for p in P])
        for a, c in zip(P, np.roll(P, -1, 0)): b.quad((c[0], y, c[1]), (a[0], y, a[1]), (a[0], y + t, a[1]), (c[0], y + t, c[1]), edge or mat)
    else: b.quad((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1), mat); b.box(x0, x1, y + 1e-4, y + t, z0, z1, edge or mat, 'f')


# ---------------------------------------------------------------------------------------------------- vehicle shells
class Shell:
    """A rounded box bent by `warp` (x, y, z) → (x, y, z): the body of a vehicle. Faces: 'f' street side (flat coordinates x, z), 't' roof (x, y),
    'l' left end (y, z), 'r' right end (y, z), 'b' far side (x, z). Holes are cut exactly; trims, frames and panes follow the bent surface.
    Every face hands its flat coordinates to the material as uv (+100 per face: f 0, t 100, l 200, r 300, b 400) → panel lines."""
    ID = dict(f=0, t=100, l=200, r=300, b=400)

    def __init__(s, b, x, y, z, rx, ry, rz, warp=None, nx=10, ny=6, nz=5, xs=None, ys=None, zs=None, m=3):
        s.b = b; s.x, s.y, s.z = x, y, z; s.rx, s.ry, s.rz = rx, ry, rz; s.warp = warp or (lambda x, y, z: (x, y, z)); s.m = m; s.sid = b._sid()
        lin = lambda a, c, n, own: np.array(own if own is not None else np.linspace(a, c, n + 1)); s.xs = lin(x[0] + rx, x[1] - rx, nx, xs); s.ys = lin(y[0] + ry, y[1] - ry, ny, ys); s.zs = lin(z[0], z[1] - rz, nz, zs)

    def pt(s, f, a, c, out=0.0):
        """Point of a face at its flat coordinates, `out` metres above the surface."""
        q = (a, s.y[0] - out, c) if f == 'f' else (a, s.y[1] + out, c) if f == 'b' else (s.x[0] - out, a, c) if f == 'l' else (s.x[1] + out, a, c) if f == 'r' else (a, c, s.z[1] + out); return s.warp(*q)

    def mat(s, f, a, c, out=0.0, e=0.01):
        """Matrix at a point of a face: local x along the face to the right (seen from outside), z up along the face (roof: into the picture), −y outwards."""
        sg = -1 if f in 'lb' else 1; p, u, v = (np.array(s.pt(f, *q, out)) for q in ((a, c), (a + e * sg, c), (a, c + e))); u = u - p; u /= np.linalg.norm(u); v = v - p; v -= u * (v @ u); v /= np.linalg.norm(v); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = u, np.cross(v, u), v, p; return M

    def _put(s, f, P, m, uv, rnd=0.5): s.b.face(P, m, [(a + s.ID[f], c) for a, c in uv], rnd, f in 'lb', s.sid)

    def face(s, f, mat, holes=(), only=None):
        """One side with holes (polygons in flat coordinates). A hole may cross the lower edge (wheel arches). only: ranges of the first flat
        coordinate that are built (hood and boot without the part below the cabin)."""
        A, Z = (s.xs, s.zs) if f in 'fb' else (s.ys, s.zs) if f in 'lr' else (s.xs, s.ys)
        if not len(holes):
            for i in range(len(A) - 1):
                if only and not any(a0 - 1e-6 <= (A[i] + A[i + 1]) / 2 <= a1 for a0, a1 in only): continue
                for j in range(len(Z) - 1): uv = ((A[i], Z[j]), (A[i + 1], Z[j]), (A[i + 1], Z[j + 1]), (A[i], Z[j + 1])); s._put(f, [s.pt(f, *q) for q in uv], mat, uv)
            return
        edge = [(a, Z[0]) for a in A[:-1]] + [(A[-1], c) for c in Z[:-1]] + [(a, Z[-1]) for a in A[:0:-1]] + [(A[0], c) for c in Z[:0:-1]]; out = np.array(edge, float); inner = []
        for h in holes:
            h = np.asarray(h, float); low = h[:, 1] < Z[0] - 1e-9
            if low.any():                                                      # an arch: replaces a part of the lower edge
                k = np.nonzero(~low)[0]; g = np.nonzero(np.diff(k) > 1)[0]; k = np.concatenate([k[g[0] + 1:], k[:g[0] + 1]]) if len(g) else k; q = h[k]; f0, f1 = h[k[0] - 1], h[(k[-1] + 1) % len(h)]; cr = lambda p, o: p + (o - p) * ((p[1] - Z[0]) / (p[1] - o[1])); q = np.concatenate([[cr(q[0], f0)], q, [cr(q[-1], f1)]]); q = q[::-1] if q[0, 0] > q[-1, 0] else q
                lowr = np.abs(out[:, 1] - Z[0]) < 1e-9; drop = lowr & (out[:, 0] > q[0, 0] - 0.02) & (out[:, 0] < q[-1, 0] + 0.02); keep = ~drop; i = np.nonzero(keep & lowr & (out[:, 0] < q[0, 0]))[0]; i = i[-1] + 1 if len(i) else 0; out = np.concatenate([out[:i][keep[:i]], q, out[i:][keep[i:]]])
            else: inner.append(h)
        P, t = tri2d(out, inner, A[1:-1], Z[1:-1])
        for q in t: uv = P[q]; s._put(f, [s.pt(f, *c) for c in uv], mat, uv)

    def rounds(s, mat, skip=''):
        """The rounded edges: upright corners fl, fr, bl, br and the roof edge."""
        (x0, x1), (y0, y1), (z0, z1) = s.x, s.y, s.z; rx, ry, rz, m = s.rx, s.ry, s.rz, s.m; ang = np.linspace(0, math.pi / 2, m + 1); lx = rx * math.pi / 2; lz = rz * math.pi / 2
        for cx, sx, cy, sy, nm in ((x0 + rx, -1, y0 + ry, -1, 'fl'), (x1 - rx, 1, y0 + ry, -1, 'fr'), (x0 + rx, -1, y1 - ry, 1, 'bl'), (x1 - rx, 1, y1 - ry, 1, 'br')):
            if nm in skip: continue
            fl = sx * sy < 0; fc = 'f' if sy < 0 else 'b'
            col = lambda a, z, e=0.0: s.warp(cx + sx * rx * math.sin(a) * math.cos(e), cy + sy * ry * math.cos(a) * math.cos(e), z); uvx = lambda a: cx + sx * a / (math.pi / 2) * lx
            for i in range(m):
                a0, a1 = ang[i], ang[i + 1]
                for j in range(len(s.zs) - 1): zz0, zz1 = s.zs[j], s.zs[j + 1]; P = [col(a0, zz0), col(a1, zz0), col(a1, zz1), col(a0, zz1)]; uv = [(uvx(a0), zz0), (uvx(a1), zz0), (uvx(a1), zz1), (uvx(a0), zz1)]; s.b.face(P, mat, [(p + s.ID[fc], q) for p, q in uv], 0.5, not fl, s.sid)
                for j in range(m): e0, e1 = ang[j], ang[j + 1]; zt = z1 - rz; P = [col(a0, zt + rz * math.sin(e0), e0), col(a1, zt + rz * math.sin(e0), e0), col(a1, zt + rz * math.sin(e1), e1), col(a0, zt + rz * math.sin(e1), e1)]; uv = [(uvx(a0), zt + e0 * rz), (uvx(a1), zt + e0 * rz), (uvx(a1), zt + e1 * rz), (uvx(a0), zt + e1 * rz)]; s.b.face(P, mat, [(p + s.ID[fc], q) for p, q in uv], 0.5, not fl, s.sid)
        for j in range(m):
            e0, e1 = ang[j], ang[j + 1]
            for i in range(len(s.xs) - 1):
                a, c = s.xs[i], s.xs[i + 1]
                for sy, yc, f in ((-1, y0 + ry, 'f'), (1, y1 - ry, 'b')): g = lambda x, e: s.warp(x, yc + sy * ry * math.cos(e), z1 - rz + rz * math.sin(e)); P = [g(a, e0), g(c, e0), g(c, e1), g(a, e1)]; uv = [(a, z1 - rz + e0 * rz), (c, z1 - rz + e0 * rz), (c, z1 - rz + e1 * rz), (a, z1 - rz + e1 * rz)]; s.b.face(P, mat, [(p + s.ID[f], q) for p, q in uv], 0.5, sy > 0, s.sid)
            for i in range(len(s.ys) - 1):
                a, c = s.ys[i], s.ys[i + 1]
                for sx, xc, f in ((-1, x0 + rx, 'l'), (1, x1 - rx, 'r')): g = lambda y, e: s.warp(xc + sx * rx * math.cos(e), y, z1 - rz + rz * math.sin(e)); P = [g(a, e0), g(c, e0), g(c, e1), g(a, e1)]; uv = [(a, z1 - rz + e0 * rz), (c, z1 - rz + e0 * rz), (c, z1 - rz + e1 * rz), (a, z1 - rz + e1 * rz)]; s.b.face(P, mat, [(p + s.ID[f], q) for p, q in uv], 0.5, sx < 0, s.sid)

    def ring(s, f, P, prof, mat, closed=True):
        """Frame around a hole (or a trim along an open line): prof = (sideways away from the hole, above the surface), from outside to inside."""
        P = np.asarray(P, float); n = len(P); sid = s.b._sid()
        if closed: rows = [[s.pt(f, *q, h) for q in (offset(P, o) if o else P)] for o, h in prof]
        else: e = np.gradient(P, axis=0); e /= np.linalg.norm(e, axis=1, keepdims=True); nn = np.column_stack([e[:, 1], -e[:, 0]]); rows = [[s.pt(f, *q, h) for q in P + nn * o] for o, h in prof]
        for k in range(len(rows) - 1):
            for i in range(n if closed else n - 1): j = (i + 1) % n; s.b.face((rows[k][i], rows[k][j], rows[k + 1][j], rows[k + 1][i]), mat, None, 0.5, f in 'lb', sid)

    def pane(s, f, P, depth, mat, rnd=0.5, grid=None):
        """Glass (or a sunk panel) in a hole; uv 0..1 over its bounding box. grid: numbers of cells for bent panes."""
        P = np.asarray(P, float); lo, hi = P.min(0), P.max(0)
        if grid: Q, t = tri2d(P, [], np.linspace(lo[0], hi[0], grid[0] + 1)[1:-1], np.linspace(lo[1], hi[1], grid[1] + 1)[1:-1], 0.3)
        else: Q, t = P, [list(range(len(P)))]
        sid = s.b._sid()
        uv = (Q - lo) / (hi - lo); uv[:, 0] = 1 - uv[:, 0] if f in 'lb' else uv[:, 0]
        for q in t: s.b.face([s.pt(f, *Q[i], -depth) for i in q], mat, [tuple(uv[i]) for i in q], rnd, f in 'lb', sid if grid else 0)

    def window(s, f, P, mat, seal, depth=0.028, lip=0.014, up=0.008, grid=None, rnd=0.5, chrome=None):
        """Pane, rubber seal and (chrome) frame in one go."""
        if chrome: s.ring(f, P, [(lip + 0.016, 0.0), (lip + 0.010, up + 0.003), (lip - 0.002, up)], chrome)
        s.ring(f, P, [(lip, up if chrome else 0.001), (0.0, up * 0.7), (-0.004, -depth)], seal); s.pane(f, offset(P, -0.003), depth, mat, rnd, grid)

    def ridge(s, deg=50):
        """Riding line over the roof at y = 0 (from left to right, exactly on mesh edges): the roof and the rounded edges down to `deg` degrees."""
        (x0, x1), (z0, z1) = s.x, s.z; a = [t for t in np.linspace(0, math.pi / 2, s.m + 1) if math.degrees(math.pi / 2 - t) <= deg]; L = [s.warp(x0 + s.rx - s.rx * math.cos(t), 0.0, z1 - s.rz + s.rz * math.sin(t)) for t in a]; Rr = [s.warp(x1 - s.rx + s.rx * math.cos(t), 0.0, z1 - s.rz + s.rz * math.sin(t)) for t in a[::-1]]; mid = [s.warp(x, 0.0, z1) for x in s.xs[1:-1]]; assert abs(s.ys).min() < 1e-9, 'the roof needs a row of points at y = 0'; return [[round(float(p[0]), 4), round(float(p[2]), 4)] for p in L + mid + Rr]

    def around(s, z, out=0.0, ya=None, end='l', m=4, off=0.0):
        """Path at height z around one end of the vehicle, from the street side to the far side (bumpers)."""
        y0, y1 = s.y; ya = s.xs[1] if ya is None else ya; x, sx = (s.x[0], -1) if end == 'l' else (s.x[1], 1); cx = x - sx * s.rx; p = [(ya, y0 - out)]
        p += [(cx + sx * (s.rx + out) * math.sin(a), y0 + s.ry - (s.ry + out) * math.cos(a)) for a in np.linspace(0, math.pi / 2, m + 1)]; p += [(x + sx * out, y) for y in s.ys[1:-1]]; q = [(cx + sx * (s.rx + out) * math.cos(a), y1 - s.ry + (s.ry + out) * math.sin(a)) for a in np.linspace(0, math.pi / 2, m + 1)]; p += q + [(ya, y1 + out)]; return [np.array(s.warp(a, c, z)) + np.array([sx * off, 0, 0]) for a, c in p]


# ---------------------------------------------------------------------------------------------------- materials
def _lines(uv, lines, w=0.0035):
    """Nearness 0..1 to a set of polylines given in the flat coordinates of a shell; lines: {'f': [[(a, c), …], …]}; and the plain distance."""
    d = np.full(len(uv), 9.0, np.float32); fid = np.round(uv[:, 0] / 100).astype(int); a = uv.copy(); a[:, 0] -= fid * 100
    for f, ls in (lines or {}).items():
        k = np.nonzero(fid == Shell.ID[f] // 100)[0]
        if not len(k): continue
        p = a[k].astype(np.float64); e = np.full(len(k), 9.0)
        for l in ls:
            for q0, q1 in zip(l[:-1], l[1:]): e = np.minimum(e, segdist(p, q0, q1))
        d[k] = e
    return step(d, w * 1.5, w * 0.6), d


def carpaint(name, color='#efeae0', tint=1.0, second=None, lines=None, dust=0.5, rust=0.0, rough=0.20, seed=0, low=0.22, high=0.70, fade=0.25, gap=0.0095, extra=None, decals=()):
    """Lacquered sheet metal with panel gaps, dust that rises from the street, faded roof and rust at the edges. second: (colour, function (q,
    a, c, face) → 0..1, tint) for two-tone paint and stripes; extra: function (q, a, c, face) → list of (mask, colour, relief); decals: (face,
    x0, x1, z0, z1, PIL picture) painted on the metal."""
    base = C(color); pics = [(Shell.ID[d[0]] // 100, *d[1:5], art(d[5])) for d in decals]

    def f(q):
        s = seed * 41 + 9; fid = np.round(q.uv[:, 0] / 100).astype(int); a, v = q.uv[:, 0] - fid * 100, q.uv[:, 1]; big = q.fbm(1.1, 4, 0.6, s); mid = q.fbm(5, 4, 0.62, s + 1); fine = q.fbm(60, 3, 0.6, s + 2); c = np.broadcast_to(base, (q.n, 3)).astype(np.float32); pm = np.full(q.n, tint, np.float32); h = np.zeros(q.n, np.float32)
        if second:
            for col, fn, tn in ([second] if not isinstance(second, list) else second): k = np.asarray(fn(q, a, v, fid), np.float32); c = mix(c, C(col), k); pm = pm * (1 - k) + tn * k
        c = sc(c, 0.97 + 0.06 * big); topf = step(q.NG[:, 2], 0.55, 0.95); c = mix(c, sat(c, 0.90, 1.05), fade * topf); ro = np.full(q.n, rough, np.float32) + 0.10 * topf * fade + 0.05 * (mid - .5)
        if extra:
            for k, col, rel in extra(q, a, v, fid): c = mix(c, C(col), k); pm = pm * (1 - k); h = h + rel * k
        for fc, x0, x1, z0, z1, im in pics:
            k = np.nonzero((fid == fc) & (a > x0) & (a < x1) & (v > z0) & (v < z1))[0]
            if len(k): uu = (a[k] - x0) / (x1 - x0); t = sample(im, 1 - uu if fc in (2, 4) else uu, (v[k] - z0) / (z1 - z0), False, im.shape[1] / (x1 - x0) * 0.007); w = np.zeros(q.n, np.float32); w[k] = t[:, 3] * step(mid[k] * 0.7 + fine[k] * 0.3, 0.80, 0.66); pc = c.copy(); pc[k] = t[:, :3]; c = mix(c, pc, w); pm = pm * (1 - w)
        g, d = _lines(q.uv, lines, gap); near = step(d, 0.030, 0.004); c = sc(c, 1 - 0.22 * near); c = mix(c, C('#15161a'), g * 0.94); pm = pm * (1 - g); h = h - 0.004 * g; ro = ro + 0.5 * g
        if rust:
            t = q.fbm(7, 6, 0.66, s + 3) + q.edge * 0.10 + near * 0.05 + step(q.z, 0.75, 0.25) * 0.10 + q.ao * 0.05; t0 = 0.94 - 0.26 * rust; k = step(t, t0, t0 + 0.035); halo = step(t, t0 - 0.07, t0) * 0.7; rc = mix(C('#4e2715'), C('#9c5428'), step(fine, 0.35, 0.65)); c = mix(c, c * C('#c08a5c'), halo); c = mix(c, rc, k); pm = pm * (1 - k); ro = np.maximum(ro, k * 0.9); h = h + 0.0006 * k * fine
        splash = step(q.z + (big - .5) * 0.5 + (mid - .5) * 0.2, high, low); film = (0.10 + 0.22 * step(big * 0.6 + mid * 0.4, 0.40, 0.66)) * topf; run = step(q.fbm((16, 16, 0.9), 4, 0.6, s + 5), 0.52, 0.74) * (1 - topf) * step(np.minimum(q.up, 3), 0.9, 0.0) * 0.6
        k = np.clip(dust * (0.85 * splash + film + 0.30 * run) + q.ao * 0.35 * dust, 0, 0.85) * (1 - 0.8 * g); c = mix(c, sc(mix(C('#9a8a72'), C('#7d6c56'), fine), 0.85 + 0.3 * mid), k); pm = pm * (1 - 0.9 * k); ro = ro + k * 0.55
        return dict(c=c, h=h, paint=pm, rough=np.clip(ro, 0.08, 0.95))
    m = Mat(name, f, avg=base * 0.85, rough=rough, spec=0.85, coat=0.62); m.clear = 1.0; return m


def shine(name, color='#5c6064', rough=0.14, spec=8.5, dirt=0.35, seed=0, rust=0.0):
    """Chrome and polished metal: mostly mirror."""
    base = C(color)

    def f(q):
        n = q.fbm(9, 4, 0.6, seed + 1); c = sc(np.broadcast_to(base, (q.n, 3)), 0.8 + 0.4 * n); k = np.clip(q.ao * 0.8 + step(n, 0.60, 0.75) * 0.5, 0, 1) * dirt; c = mix(c, C('#6d5f4c') * 0.7, k); r = rough + 0.35 * k
        if rust: t = q.fbm(12, 5, 0.65, seed + 3) + q.ao * 0.10; g = step(t, 0.86 - 0.24 * rust, 0.90 - 0.24 * rust); c = mix(c, C('#7a4322'), g); r = r + g * 0.6
        return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=r)
    return Mat(name, f, avg='#a7abae', rough=rough, spec=spec)


def plain(name, color, rough=0.5, spec=0.4, coat=0.0, tint=0.0, vary=0.10, dirt=0.35, emit=0.0, grain=0.0, scale=3.0, soft=0.0, edge=0.35):
    """Plastic, enamel, rubber, painted parts: one colour with believable dirt in the corners and lighter edges."""
    base = C(color); sd = sum(map(ord, name)) % 97

    def f(q):
        n = q.fbm(scale, 4, 0.6, sd); fi = q.fbm(90, 2, 0.5, sd + 1); c = sc(np.broadcast_to(base, (q.n, 3)), (1 - vary + 2 * vary * n) * (0.97 + 0.06 * q.rnd) * (1 - grain / 2 + grain * fi)); k = np.clip(step(q.ao, 0.12, 0.8) * 0.9 + step(n, 0.58, 0.78) * 0.35, 0, 1) * dirt; c = mix(c, c * C('#8d7c66') * 0.9 + C('#8d7c66') * 0.05, k); c = mix(c, c * 1.3 + 0.01, q.edge * edge); return dict(c=c, h=fi * 0.0006 * grain, paint=tint * (1 - 0.7 * k), rough=np.clip(rough + 0.3 * k, 0.05, 0.98), emit=np.broadcast_to(base * emit, (q.n, 3)) if emit else None)
    m = Mat(name, f, avg=base * 0.95, rough=rough, spec=spec, coat=coat, soft=soft); m.clear = 1.0 if coat else 0.0; return m


def timber(name, color='#a9794c', age=0.35, seed=0, tint=0.0, paint=None, wear=0.5, nails=None, knots=1.0, rough=0.72):
    """Sawn wood for beam(), rbox(): the grain follows uv (u metres along the piece, v across); every piece has its own tone. paint: colour of a
    worn coat of paint (tint: the level may change it)."""
    base = C(color); P = None if paint is None else C(paint)

    def f(q):
        s = seed * 13 + 3; u, v = q.uv[:, 0].astype(np.float32), q.uv[:, 1].astype(np.float32); o = q.rnd * 61; w = fbm(np.column_stack([u * 1.1, v * 3, o]), 1, 3, 0.5, s) - 0.5; d = np.full(q.n, 1.0, np.float32); kk = np.zeros(q.n, np.float32)
        if knots: f1, _, r, ctr = cells(np.column_stack([u * 1.0 + o * 3.1, v * 4.5]).astype(np.float32), 0.62, 0.9, s + 5); kk = step(f1, 0.055, 0.02) * (r > 0.52) * knots; w = w + step(f1, 0.24, 0.0) * (r > 0.52) * 0.35
        g = fbm(np.column_stack([u * 0.9, v * 26 + w * 7, o]), 1, 4, 0.62, s + 1); fi = fbm(np.column_stack([u * 7, v * 260, o]), 1, 2, 0.5, s + 2); r2 = rand((q.rnd * 9999).astype(int), seed=s); c = sc(mix(base * 0.58, base * 1.20, step(g, 0.24, 0.76)), (0.80 + 0.40 * r2) * (0.88 + 0.24 * fi)); c = mix(c, base * 0.26, kk * 0.8); big = q.fbm(1.3, 4, 0.6, s + 4); grey = step(big + (r2 - .5) * 0.3, 0.30, 0.85) * age; c = mix(c, sat(c, 0.30, 1.10), grey); h = g * 0.0014 + fi * 0.0007; pm = np.zeros(q.n, np.float32); ro = np.full(q.n, rough, np.float32)
        if P is not None: t = 0.5 * q.fbm(17, 4, 0.62, s + 6) + 0.35 * q.fbm(3.5, 4, 0.6, s + 7) + 0.15 * g + q.edge * (0.08 + 0.20 * wear); t0 = 0.86 - 0.30 * wear; ch = step(t, t0, t0 + 0.03); pc = sc(np.broadcast_to(P, (q.n, 3)), (0.90 + 0.16 * big) * (0.95 + 0.10 * r2) * (0.94 + 0.12 * fi)); c = mix(pc, c, ch); pm = tint * (1 - ch); h = h - 0.0012 * ch; ro = 0.52 + 0.3 * ch
        if nails is not None: ny, dx = nails; e = np.min([np.abs(q.y - y) for y in ny], 0); vv = np.abs(v - np.round((v - 0.03) / dx) * dx - 0.03) if dx else np.zeros(q.n); k = step(np.hypot(e, vv), 0.008, 0.004); c = mix(c, C('#3b3632'), k * 0.8); h = h - 0.001 * k
        c, dd = S.weather(q, c, age * 0.8, 0.45, s); c = mix(c, c * 1.35 + 0.01, q.edge * 0.4); return dict(c=c, h=h, paint=pm * (1 - 0.6 * dd), rough=ro)
    return Mat(name, f, avg=(base if P is None else P) * 0.85, rough=rough, spec=0.3)


def rubber(name='rubber', color='#2a2b2e', tread=0, dust=0.4, v0=0.075, v1=0.24):
    """Tyres. uv from turn(): u turns, v metres along the profile; tread: number of blocks around the wheel (0 = smooth) between v0 and v1."""
    def f(q):
        n = q.fbm(8, 4, 0.6, 3); c = sc(np.broadcast_to(C(color), (q.n, 3)), 0.85 + 0.3 * n); h = np.zeros(q.n, np.float32)
        if tread: v = q.uv[:, 1]; a = (q.uv[:, 0] * tread + 0.25 * np.floor((v - v0) / 0.03)) % 1; k = step(np.minimum(a, 1 - a), 0.15, 0.08) * step(v, v0, v0 + 0.01) * step(v, v1, v1 - 0.01); g = step(np.abs(v - v1 - 0.045), 0.004, 0.001); h = -0.004 * k - 0.001 * g; c = sc(c, (1 - 0.40 * k) * (1 - 0.25 * g))
        k = np.clip(step(q.fbm(2.4, 5, 0.62, 5), 0.40, 0.72) + step(q.z, 0.22, 0.0) * 0.6, 0, 1) * dust; c = mix(c, C('#8a7a64'), k); return dict(c=c, h=h, paint=0.0, rough=0.82)
    return Mat(name, f, avg='#2c2c2e', rough=0.82, spec=0.35)


def lens(name, color='#dfe6ea', ribs=14, glow=0.0, dark=0.45):
    """Lamp glass with a reflector behind it. uv from turn() or 0..1 over the lamp."""
    base = C(color)

    def f(q):
        r = 0.72 + 0.28 * np.cos(q.P[:, 1] * 2 * math.pi * 38) if ribs else np.ones(q.n); k = step(q.fbm(6, 3, 0.6, 3), 0.3, 0.7); c = sc(np.broadcast_to(base, (q.n, 3)), (dark + (1 - dark) * r * (0.6 + 0.4 * k)) * (0.75 + 0.5 * np.clip(q.N[:, 2] + 0.3, 0, 1))); return dict(c=c, h=0.0012 * r, paint=0.0, rough=0.10, emit=np.broadcast_to(base * glow, (q.n, 3)) if glow else None)
    return Mat(name, f, avg=base * 0.7, rough=0.1, spec=1.0, coat=1.0)


def headlamp(name, r, color='#eef3f5'):
    """Headlamp seen through its fluted glass: a mirror bowl that shows the sky below and the dark street above, the bulb in the middle.
    uv from turn(): u = angle in turns, v = metres from the rim (glass of radius r)."""
    base = C(color)

    def f(q):
        rad = np.clip(1 - q.uv[:, 1] / (r * 1.09), 0, 1); a = q.uv[:, 0] * 2 * math.pi; X, Z = rad * np.cos(a), rad * np.sin(a); fl = 0.5 + 0.5 * np.cos(X * 2 * math.pi * 7); n = q.fbm(14, 3, 0.6, 4)
        c = mix(C('#30363d'), base, step(-Z + 0.22 * (rad - 0.5) + 0.10 * (fl - 0.5), -0.30, 0.42)); c = sc(c, (0.80 + 0.26 * fl) * (0.92 + 0.16 * n)); c = mix(c, C('#2a2d31'), step(rad, 0.86, 0.95) * 0.75); c = mix(c, C('#59646c'), step(np.abs(rad - 0.27), 0.07, 0.02) * 0.65); c = mix(c, C('#fff6dc'), step(rad, 0.20, 0.10) * 0.9)
        c = mix(c, C('#fdfefe'), step(np.hypot(X + 0.34, Z - 0.42), 0.17, 0.08) * 0.75); return dict(c=c, h=0.0010 * fl, paint=0.0, rough=0.08)
    return Mat(name, f, avg=base * 0.6, rough=0.08, spec=0.7, coat=0.5)


def matte(m, rough=0.86):
    """The same paint without its lacquer: roofs that weather and are ridden (the baked mirror image of the sky would hide everything on them)."""
    def f(q): s = m.f(q); s['rough'] = np.full(q.n, rough, np.float32); return s
    return Mat(m.name + '_matte', f, avg=m.avg, rough=rough, spec=0.2)


def roofwear(q, a, y, on, seams, x0, x1, half, panel=None):
    """Marks on a metal roof that is ridden: welded seams with rivets, dust along them, scuffs of tyres along the middle. on: mask of the roof;
    a, y: metres along and across; panel: colour of a rough, painted walkway between ±half. → entries for carpaint(extra=…)."""
    d = np.min([np.abs(a - s) for s in seams], 0); riv = np.hypot(((y / 0.11 + 0.5) % 1 - 0.5) * 0.11, d - 0.032); n = q.fbm(2.2, 5, 0.62, 41); fi = q.fbm((1.2, 26, 8), 4, 0.6, 43); side = step(np.abs(y), half * 0.82, half * 0.95)
    tr = np.exp(-((y + 0.10 + 0.10 * np.sin(a * 1.1)) / 0.045) ** 2) + 0.8 * np.exp(-((y - 0.14 + 0.07 * np.sin(a * 0.8 + 2)) / 0.040) ** 2); tr = tr * step(fi, 0.40, 0.66)
    walk = [] if panel is None else [(on * step(np.abs(y), half + 0.004, half - 0.004) * step(np.minimum(a - x0, x1 - a), 0.10, 0.108) * (0.80 + 0.16 * step(n, 0.68, 0.40)), panel, 0.0015)]
    return walk + [(on * step(n + 0.14 * step(d, 0.16, 0.0) + 0.20 * side, 0.52, 0.90) * 0.40, '#7a6b55', 0.0), (on * step(d, 0.007, 0.003) * 0.85, '#4a453d', -0.004), (on * step(riv, 0.011, 0.007) * 0.45, '#6f6a60', 0.003), (on * tr * 0.42, '#3a3733', 0.0)]


def lampglass(name, color='#ffd9a0', power=5.0, off='#efe9dc', coat=1.0, shine_=1.0):
    """Lamp glass: milky by day; at night (Now.lit) it glows and lights its neighbours a little. The real light comes from B.light()."""
    a, w = C(off), C(color); on = night()

    def f(q):
        n = q.fbm(5, 3, 0.6, 3); c = sc(np.broadcast_to(a, (q.n, 3)), (0.86 + 0.2 * n) * (1 - 0.35 * step(q.ao, 0.1, 0.8))); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=0.16, emit=sc(np.broadcast_to(w * power, (q.n, 3)), 0.75 + 0.5 * n) if on else None)
    m = Mat(name, f, avg=a * 0.9, rough=0.16, spec=0.6, coat=coat, soft=1.0 if on else 0.25)
    if on: m.glow = w * power * 0.25 * shine_
    return m


def wicker(name, color='#b98a4e', w=0.022, seed=0):
    """Woven basket: uv in metres."""
    base = C(color)

    def f(q):
        u, v = q.uv[:, 0] / w, q.uv[:, 1] / (w * 0.55); i, j = np.floor(u), np.floor(v); o = (i + j) % 2; fu, fv = u - i, v - j; arch = np.sin(math.pi * np.where(o > 0, fu, fv)); side = np.sin(math.pi * np.where(o > 0, fv, fu)) ** 0.5; k = np.where(o > 0, arch * side, arch * side * 0.8); r = rand(i, j, seed=seed); c = sc(np.broadcast_to(base, (q.n, 3)), (0.35 + 0.75 * k) * (0.8 + 0.4 * r)); c = sc(c, 1 - 0.4 * step(q.ao, 0.1, 0.8)); return dict(c=c, h=0.004 * k, paint=0.0, rough=0.75)
    return Mat(name, f, avg=base * 0.65, rough=0.75, spec=0.3)


def fruit(name, a, b=None, rough=0.42, spots=0.0, spot='#8a5a28', stem=None, vary=0.22, coat=0.0):
    """Skin of fruit and vegetables: every piece (rnd) between the colours a and b, a stem spot at the top (uv v = 1)."""
    A, B2 = C(a), C(b or a)

    def f(q):
        r = q.rnd; r2 = rand((r * 99991).astype(int), seed=3); c = mix(A, B2, r); c = sc(c, 1 - vary + 2 * vary * r2); n = q.fbm(38, 3, 0.6, 1); c = sc(c, 0.92 + 0.16 * n)
        if spots: c = mix(c, C(spot), step(q.fbm(28, 4, 0.65, 5) + (r2 - .5) * 0.2, 0.70 - 0.12 * spots, 0.78 - 0.12 * spots) * 0.6)
        if stem: c = mix(c, C(stem), step(q.uv[:, 1], 0.90, 0.97))
        c = sc(c, 1 - 0.45 * step(q.ao, 0.15, 0.9)); return dict(c=c, h=n * 0.0008, paint=0.0, rough=rough)
    return Mat(name, f, avg=(A + B2) * 0.45, rough=rough, spec=0.45, coat=coat)


def printed(name, im, age=0.3, rough=0.5, gloss=0.0, emit=0.0, tint=0.0, lod=1.0):
    """Sign with a picture: like surf.printed, with lacquer (gloss) and chips."""
    m = S.printed(name, art(im) if not isinstance(im, np.ndarray) else im, age, rough, emit, tint, lod, seed=sum(map(ord, name)) % 89); m.coat = gloss; return m


def cloth(name, a, b='#f1ead9', pattern='plain', n=6, tint=0.0, soft=0.30, along='u', weave=0.0, seed=0, hem=True, wash=0.0):
    """Fabric with seams and soft wrinkles (uv 0..1 over the piece)."""
    A, B2 = C(a), C(b)

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; w, o = (u, v) if along == 'u' else (v, u)
        k = {'stripe': lambda: ((w * n) % 1 < 0.5), 'thin': lambda: ((w * n) % 1 < 0.22), 'check': lambda: ((w * n) % 1 < 0.5) * 0.5 + ((o * n) % 1 < 0.5) * 0.5, 'chess': lambda: (np.floor(w * n) + np.floor(o * n)) % 2, 'band': lambda: (np.abs(v - 0.14) < 0.045) | (np.abs(v - 0.26) < 0.02), 'dots': lambda: np.hypot((w * n) % 1 - .5, (o * n + np.floor(w * n) % 2 * .5) % 1 - .5) < 0.27, 'floral': lambda: _floral(u, v, n, seed), 'plain': lambda: np.zeros(q.n)}[pattern](); n1 = q.fbm((5, 5, 2.0), 4, 0.6, seed + 1); fi = q.fbm(150, 2, 0.5, seed + 2); c = mix(A, B2, np.asarray(k, np.float32)); c = sc(c, (0.90 + 0.18 * n1) * (0.95 + 0.10 * fi)); h = n1 * 0.010 + fi * 0.0004
        if hem: e = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)); s = step(e, 0.030, 0.026) * step(e, 0.018, 0.022); c = sc(c, 1 - 0.16 * s)
        if wash: c = mix(c, sat(c, 0.7, 1.15), step(n1, 0.45, 0.65) * wash)
        c = mix(c, c * C('#a39683'), step(q.ao, 0.3, 0.9) * 0.35); return dict(c=c, h=h, paint=tint, rough=0.92)
    return Mat(name, f, avg=A * 0.65 + B2 * 0.30, rough=0.92, spec=0.08, soft=soft)


def _floral(u, v, n, seed): f1, _, r, _ = cells(np.column_stack([u, v]).astype(np.float32), 1 / n, 0.8, seed); return (f1 * n < 0.30) & (r > 0.25)


def crust(name='simit'):
    """Simit: dark golden dough with sesame."""
    def f(q): n = q.fbm(16, 4, 0.6, 3); c = mix(C('#7a3d14'), C('#c47a2e'), step(n + 0.35 * q.N[:, 2] - 0.1, 0.25, 0.85)); _, e, r, _ = cells(q.P, 0.0085, 0.95, 4); k = step(e, 0.0006, 0.0018) * (r > 0.38); c = mix(c, sc(np.broadcast_to(C('#ecd3a0'), (q.n, 3)), 0.8 + 0.4 * r), k * 0.85); c = sc(c, 1 - 0.5 * step(q.ao, 0.1, 0.8)); return dict(c=c, h=k * 0.0015, paint=0.0, rough=0.5)
    return Mat(name, f, avg='#a8692c', rough=0.5, spec=0.4)


def cabin(name, W, belt, roof, seats=(), wheel=None, far=(), tone='#23272b', seat='#5b4a3c', front=None, lit=0.0, tint='#cfe0dc', eye=(-3.6, -12.5, 3.1), ends=None, head=True):
    """Vehicle glass with a real inside: the view ray goes on behind the pane and meets seat backs, the steering wheel, the far wall and, through
    the far windows, the street behind. W: half width, belt and roof: heights; seats: (x, y0, y1, z top, lean) backs; wheel: (x, y, z, radius);
    far: windows of the far side (x0, x1); ends: x of the two ends of the cabin; lit: light inside (tram at night)."""
    E = np.array(eye, np.float32)

    def ahead(P_, n):
        d = P_ - np.array((-15.0, -5.0, 3.4), np.float32); d /= np.linalg.norm(d, axis=1, keepdims=True); m = len(P_); lk = Now.look; x1 = ends[1] if ends and ends[1] < 8 else belt * 0 + (max([s[0] for s in seats], default=0) + 0.9); at = lambda x: (P_[:, 1] + d[:, 1] * (x - P_[:, 0]) / d[:, 0], P_[:, 2] + d[:, 2] * (x - P_[:, 0]) / d[:, 0]); em = np.zeros((m, 3), np.float32)
        y, z = at(x1); ts = (np.sign(d[:, 1]) * (W - 0.03) - P_[:, 1]) / np.where(np.abs(d[:, 1]) < 1e-3, 1e-3, d[:, 1]); zs = P_[:, 2] + d[:, 2] * ts; side = np.abs(y) > W - 0.03; zz = np.where(side, zs, z); xx = P_[:, 0] + d[:, 0] * ts; wins = np.zeros(m, bool)
        for a, e in far: wins |= (xx > a) & (xx < e)
        see = np.where(side, wins, np.abs(y) < W * 0.72) & (zz > belt + 0.04) & (zz < roof - 0.12); c = sc(mix(C(tone) * 0.8, C(tone) * 2.0, step(zz, belt - 0.5, roof)), 0.8 + 0.4 * n); c = np.where((zz > roof - 0.06)[:, None], C('#7f7a70') * 0.45, c)
        if lk is not None: em = np.where(see[:, None], (lk.wall * (lk.mid * lk.power * 0.5 + lk.sun * 0.10) * 0.55 + lk.mid * lk.power * 0.18) * C(tint), em)
        for sx, y0, y1, zt, _ in sorted(seats, key=lambda s: -s[0]):
            y, z = at(sx); e = np.minimum(np.minimum(y - y0, y1 - y), zt - z - 0.6 * np.maximum(0, np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2 + 0.09)); k = e > 0; hr = (np.abs(y - (y0 + y1) / 2) < 0.12) & (z < zt + 0.17) & (z > zt + 0.03) & head; g = (0.45 + 0.75 * step(z, belt - 0.1, zt)) * (0.75 + 0.25 * step(e, 0.0, 0.05)); c = np.where((k | hr)[:, None], sc(np.broadcast_to(C(seat), (m, 3)), g), c); em = np.where((k | hr)[:, None], 0, em)
        if wheel is not None: wx, wy, wz, wr = wheel; y, z = at(wx); rr = np.hypot(y - wy, (z - wz) / 0.8); k = (np.abs(rr - wr) < 0.020) | ((np.abs(z - wz) < 0.018) & (rr < wr)); c = np.where(k[:, None], C('#17181a'), c); em = np.where(k[:, None], 0, em)
        y, z = at(P_[:, 0].max() + 0.18); k = z < belt + 0.05 + 0.03 * np.cos(y * 5); c = np.where(k[:, None], C('#2a2a2c'), c); em = np.where(k[:, None], 0, em)
        if lit and night(): em = em * 0.3 + sc(np.broadcast_to(C('#ffcf8a') * lit, (m, 3)), 0.5 + 0.6 * step(zz, belt, roof)) * (c / (c.max() + 1e-3) * 0.7 + 0.3)
        return c, em

    def f(q):
        d = q.P - E; d /= np.linalg.norm(d, axis=1, keepdims=True); n = q.fbm(2.2, 3, 0.6, 3); c = np.broadcast_to(C(tone), (q.n, 3)).astype(np.float32); em = np.zeros((q.n, 3), np.float32); lk = Now.look; side = C(tone)
        t = (W - 0.03 - q.P[:, 1]) / np.maximum(d[:, 1], 1e-3); X, Z = q.P[:, 0] + d[:, 0] * t, q.P[:, 2] + d[:, 2] * t; e0, e1 = ends or (-1e9, 1e9); out = (X < e0) | (X > e1); hole = np.zeros(q.n, bool)
        for x0, x1 in far: hole |= (X > x0) & (X < x1) & (Z > belt + 0.02) & (Z < roof - 0.10)
        wall = mix(side * 0.7, side * 1.6, step(Z, belt - 0.5, roof)); c = sc(wall, 0.8 + 0.4 * n); c = np.where((Z > roof - 0.06)[:, None], C('#7f7a70') * 0.5, c)
        if lk is not None: g = lk.env(d.astype(np.float32)); wl = lk.wall * (lk.mid * lk.power * 0.5 + lk.sun * 0.10); see = np.where((d[:, 2] > -0.16)[:, None], wl * 0.85 + g * 0.15, lk.street * (lk.sun * 0.10 + lk.mid * 0.4)) * C(tint); k = (hole | out); em = np.where(k[:, None], sc(see, 0.55 + 0.35 * n), em); c = np.where(k[:, None], c * 0.4, c)
        for i, (sx, y0, y1, zt, lean) in enumerate(sorted(seats, key=lambda s: -s[1])):          # from far to near: upright backs, seen as thick rounded boards
            sy = (y0 + y1) / 2; ts = (sy - q.P[:, 1]) / np.maximum(d[:, 1], 1e-3); x, z = q.P[:, 0] + d[:, 0] * ts, q.P[:, 2] + d[:, 2] * ts; u = x - sx - lean * (z - belt); th = 0.075 + 0.035 * step(z, zt, belt - 0.2); k = (np.abs(u) < th) & (z < zt - 0.8 * np.maximum(0, np.abs(u) - th + 0.05) ** 1.0) & (z < zt) & (ts > 0); hr = (np.abs(u) < 0.05) & (z < zt + 0.17) & (z > zt + 0.03) & head; lgt = 0.55 + 0.9 * step(u, th, -th) * 0.6 + 0.5 * step(z, belt, zt); sg = sc(np.broadcast_to(C(seat), (q.n, 3)), lgt * (0.55 + 0.45 * (sy < 0))); c = np.where((k | hr)[:, None], sg, c); em = np.where((k | hr)[:, None], 0, em)
        if wheel is not None: wx, wy, wz, wr = wheel; ts = (wy - q.P[:, 1]) / np.maximum(d[:, 1], 1e-3); x, z = q.P[:, 0] + d[:, 0] * ts - wx, q.P[:, 2] + d[:, 2] * ts - wz; rr = np.hypot((x - 0.45 * z) / 0.42, z); k = (np.abs(rr - wr) < 0.022); c = np.where(k[:, None], C('#17181a'), c); em = np.where(k[:, None], 0, em)
        if lit and night(): em = em * 0.3 + sc(np.broadcast_to(C('#ffcf8a') * lit, (q.n, 3)), (0.35 + 0.9 * step(Z, belt - 0.2, roof)) * (0.8 + 0.4 * n)) * (c / (c.max() + 1e-3) * 0.7 + 0.3)
        k = np.nonzero(q.NG[:, 0] < -0.5)[0]                                     # windscreen: seen from behind the rider, along the street
        if len(k): c[k], em[k] = ahead(q.P[k], n[k])
        dirt_ = step(q.uv[:, 1], 0.16, 0.0) * 0.5 + step(q.fbm(3, 4, 0.6, 9), 0.5, 0.75) * 0.25; c = mix(c, C('#9b8f7c') * 0.6, dirt_ * 0.35); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=0.05, emit=em)
    return Mat(name, f, avg='#3a4249', rough=0.05, spec=0.6, coat=1.0)


def ring(x, y, z, w, h, p=2.4, n=12):
    """Cross-section (y, z) of a loft at x: a super-ellipse, w half width, h half height; from the top down the street side."""
    t = np.arange(n) * 2 * math.pi / n; s, c = np.sin(t), np.cos(t); q = 2 / p; return [(x, y - w * math.copysign(abs(a) ** q, a), z + h * math.copysign(abs(k) ** q, k)) for a, k in zip(s, c)]


def loft(b, rings, mat, caps=(True, True), uv=None):
    """Closed skin through rings that follow each other to the right (+x); caps: flat ends."""
    skin(b, rings, mat, True, uv)
    if caps[0]: b.face(rings[0][::-1], mat, [(p[1], p[2]) for p in rings[0][::-1]])
    if caps[1]: b.face(rings[-1], mat, [(p[1], p[2]) for p in rings[-1]])


def rush(name='rush', color='#c9a765', n=13, seed=0):
    """Seat woven from rush: four triangles of strands (uv 0..1)."""
    base = C(color)

    def f(q):
        a, d = np.abs(q.uv[:, 0] - .5), np.abs(q.uv[:, 1] - .5); w = np.maximum(a, d) * 2 * n; k = np.floor(w); fr = w - k; side = (a > d) * 2 + (np.where(a > d, q.uv[:, 0], q.uv[:, 1]) > .5); r = rand(k.astype(int), side, seed=seed); s = np.sin(math.pi * fr) ** 0.6; g = q.fbm((40, 40, 40), 3, 0.6, seed); c = sc(mix(base * 0.7, base * 1.15, r), (0.35 + 0.70 * s) * (0.75 + 0.5 * g)); c = sc(c, 1 - 0.35 * step(np.abs(a - d) * n, 0.35, 0.0)); return dict(c=sc(c, 1 - 0.5 * step(q.ao, 0.1, 0.8)), h=0.004 * s, paint=0.0, rough=0.8)
    return Mat(name, f, avg=base * 0.7, rough=0.8, spec=0.25)


def basket(b, x, y, z, r0, r1, h, mat, n=14, rim=0.012, oval=1.0, inner=None):
    """Woven basket with an inside; uv in metres for wicker()."""
    k = np.arange(n + 1) * 2 * math.pi / n; L = 2 * math.pi * (r0 + r1) / 2; sid = b._sid(); m = 3
    pt = lambda i, r, zz: (x + r * math.cos(k[i]), y + r * oval * math.sin(k[i]), zz)
    for i in range(n):
        for j in range(m): a, c = j / m, (j + 1) / m; ra, rc = r0 + (r1 - r0) * a ** 0.8, r0 + (r1 - r0) * c ** 0.8; b.face((pt(i, ra, z + h * a), pt(i + 1, ra, z + h * a), pt(i + 1, rc, z + h * c), pt(i, rc, z + h * c)), mat, ((L * i / n, h * a), (L * (i + 1) / n, h * a), (L * (i + 1) / n, h * c), (L * i / n, h * c)), 0.5, False, sid)
        b.face((pt(i + 1, r1 * .97, z + h), pt(i, r1 * .97, z + h), pt(i, r0 + (r1 - r0) * .5, z + h * .45), pt(i + 1, r0 + (r1 - r0) * .5, z + h * .45)), inner or mat, ((0, h), (L / n, h), (L / n, 0), (0, 0)), 0.5, True, sid + 1)
    b.face([pt(i, r0 + (r1 - r0) * .5, z + h * .45) for i in range(n)], inner or mat, None, 0.5)
    b.tube([pt(i, r1, z + h) for i in range(n)], rim, mat, 5, closed=True)


def glyph(im, kind, box, color, width_=8):
    """Simple drawings for signs and posters (PIL): 'bike', 'cat', 'tulip', 'ferry', 'tea', 'sun', 'mountain', 'fish', 'note'. box: x0, y0, x1, y1."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(im); x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0; X = lambda u: x0 + u * w; Y = lambda v: y0 + v * h; lw = max(2, int(width_)); E = lambda cx, cy, r, **k: d.ellipse([X(cx) - r * w, Y(cy) - r * w, X(cx) + r * w, Y(cy) + r * w], **k); Lx = lambda *p, **k: d.line([(X(a), Y(c)) for a, c in p], fill=k.get('fill', color), width=k.get('width', lw), joint='curve'); G = lambda *p, **k: d.polygon([(X(a), Y(c)) for a, c in p], fill=k.get('fill', color))
    if kind == 'bike': E(0.22, 0.72, 0.20, outline=color, width=lw); E(0.78, 0.72, 0.20, outline=color, width=lw); Lx((0.22, 0.72), (0.40, 0.42), (0.66, 0.40), (0.48, 0.72), (0.22, 0.72)); Lx((0.48, 0.72), (0.38, 0.34)); Lx((0.30, 0.33), (0.46, 0.33)); Lx((0.78, 0.72), (0.63, 0.28), (0.72, 0.24))
    elif kind == 'cat': G((0.18, 1.0), (0.22, 0.62), (0.30, 0.50), (0.26, 0.12), (0.40, 0.24), (0.58, 0.24), (0.72, 0.12), (0.70, 0.46), (0.80, 0.70), (0.84, 1.0)); E(0.40, 0.36, 0.035, fill='#f6efdc'); E(0.58, 0.36, 0.035, fill='#f6efdc')
    elif kind == 'tulip': G((0.28, 0.10), (0.42, 0.24), (0.50, 0.04), (0.58, 0.24), (0.72, 0.10), (0.76, 0.40), (0.62, 0.58), (0.38, 0.58), (0.24, 0.40)); Lx((0.5, 0.56), (0.5, 1.0)); G((0.5, 0.95), (0.80, 0.55), (0.68, 0.90)); G((0.5, 0.95), (0.20, 0.60), (0.34, 0.92))
    elif kind == 'ferry': G((0.04, 0.60), (0.96, 0.60), (0.86, 0.80), (0.14, 0.80)); G((0.18, 0.44), (0.80, 0.44), (0.80, 0.57), (0.18, 0.57)); G((0.30, 0.30), (0.66, 0.30), (0.66, 0.41), (0.30, 0.41)); G((0.44, 0.08), (0.54, 0.08), (0.54, 0.28), (0.44, 0.28)); [Lx((0.02 + 0.24 * i, 0.90), (0.10 + 0.24 * i, 0.86), (0.18 + 0.24 * i, 0.90), (0.26 + 0.24 * i, 0.86)) for i in range(3)]
    elif kind == 'tea': G((0.32, 0.10), (0.68, 0.10), (0.60, 0.42), (0.66, 0.74), (0.34, 0.74), (0.40, 0.42)); d.ellipse([X(0.14), Y(0.74), X(0.86), Y(0.92)], fill=color)
    elif kind == 'sun': E(0.5, 0.5, 0.24, fill=color); [Lx((0.5 + 0.32 * math.cos(a), 0.5 + 0.32 * math.sin(a)), (0.5 + 0.46 * math.cos(a), 0.5 + 0.46 * math.sin(a))) for a in np.arange(12) * math.pi / 6]
    elif kind == 'mountain': G((0.0, 0.95), (0.34, 0.20), (0.52, 0.56), (0.66, 0.34), (1.0, 0.95)); G((0.34, 0.20), (0.24, 0.42), (0.32, 0.38), (0.37, 0.45), (0.43, 0.38), fill='#f6efdc')
    elif kind == 'fish': d.ellipse([X(0.08), Y(0.30), X(0.74), Y(0.72)], fill=color); G((0.68, 0.51), (0.96, 0.26), (0.96, 0.76)); E(0.22, 0.46, 0.03, fill='#f6efdc')
    elif kind == 'note': E(0.28, 0.80, 0.13, fill=color); E(0.74, 0.70, 0.13, fill=color); Lx((0.40, 0.80), (0.40, 0.20), (0.86, 0.10), (0.86, 0.70))


def cloth2(b, f, nu, nv, mat, back=None, t=0.004, uvs=(1, 1)):
    """Cloth with two sides that lie t metres apart (coincident faces would disturb each other in the bake). f(u, v) as in B.sheet."""
    G = np.array([[f(i / nu, j / nv) for i in range(nu + 1)] for j in range(nv + 1)], float); du, dv = np.gradient(G, axis=1), np.gradient(G, axis=0); n = np.cross(du, dv); n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12
    for k, m, fl in ((0.5, mat, False), (-0.5, back or mat, True)):
        H = G + n * t * k; sid = b._sid()
        for j in range(nv):
            for i in range(nu):
                q = (H[j, i], H[j, i + 1], H[j + 1, i + 1], H[j + 1, i]); w = [((i + a) / nu * uvs[0], (j + c) / nv * uvs[1]) for a, c in ((0, 0), (1, 0), (1, 1), (0, 1))]
                b.face(q[1:] + q[:1] if fl else q, m, w[1:] + w[:1] if fl else w, 0.5, fl, sid)      # the back is split along the same diagonal as the front, otherwise the two cut through each other


# ---------------------------------------------------------------------------------------------------- sides that are seen from the valley, from below and in the mirror
@contextmanager
def apart(b, seed=9001):
    """New parts built inside draw their own random numbers: everything that is built after them stays exactly as it was."""
    old, b.r = b.r, np.random.default_rng(seed)
    try: yield b
    finally: b.r = old


def lid(b, n, mat, pieces=1, first=False, rnd=0.5):
    """Closes the open end of the tube that was built last (n sides, `pieces` lengths; first: its beginning). Draws no random number."""
    k = len(b.f) - n * (pieces if first else 1); ring = [b.v[b.f[k + i][(3 if b.flipped else 0) if first else (0 if b.flipped else 3)]] for i in range(n)]; i0 = len(b.v); b.v += ring; b.anim += [b.anim[b.f[k + i][0]] for i in range(n)]
    f = list(range(i0, i0 + n)); b.f.append(f[::-1] if first != b.flipped else f); b.mi.append(b.mat(mat)); b.uv.append([(0.0, 0.0)] * n); b.rn.append(rnd); b.sm.append(0)


def backs(b, names=None, t=0.003, start=0, end=None, where=None, mat=None):
    """Gives thin things (leaves, boards, flags, straps) a back: every face from `start` to `end` whose material is one of `names` ('x*': begins with x)
    once more, turned round, t metres behind the front, split along the same diagonal. where(centre, normal) → bool picks; mat: another material."""
    end = len(b.f) if end is None else end; ok = lambda q: names is None or any(q == k or (k[-1] == '*' and q.startswith(k[:-1])) for k in names); pick = [i for i in range(start, end) if ok(b.mats[b.mi[i]].name)]; N = {}; K = {}; S_ = {}
    for i in pick:
        P_ = np.array([b.v[k] for k in b.f[i]]); n = np.zeros(3)
        for k in range(1, len(P_) - 1): n += np.cross(P_[k] - P_[0], P_[k + 1] - P_[0])
        K[i] = (P_, n)
        for p in P_: k = (b.sm[i] or -i - 1, *np.round(p * 5000).astype(int).tolist()); N[k] = N.get(k, 0) + n
    for i in pick:
        P_, n = K[i]; L = np.linalg.norm(n)
        if L < 1e-10 or (where and not where(P_.mean(0), n / L)): continue
        o = [0, *range(len(P_) - 1, 0, -1)]; base = len(b.v)
        for j in o:
            q = N[(b.sm[i] or -i - 1, *np.round(P_[j] * 5000).astype(int).tolist())]; l = np.linalg.norm(q); q = q / l if l > 1e-10 else n / L; q = q if q @ n > 0.3 * L else n / L; b.v.append(tuple(P_[j] - q * t)); b.anim.append(b.anim[b.f[i][j]])
        if b.sm[i] and b.sm[i] not in S_: S_[b.sm[i]] = b._sid()
        b.f.append(list(range(base, base + len(o)))); b.mi.append(b.mat(mat) if mat else b.mi[i]); b.uv.append([b.uv[i][j] for j in o]); b.rn.append(b.rn[i]); b.sm.append(S_[b.sm[i]] if b.sm[i] else 0)


def kilim(name, seed=0, palette=('#a8322a', '#e8d9b4', '#23415c', '#d39a35', '#3b2520'), n=5, m=7):
    """Woven rug pattern: bands with stepped diamonds and zigzags (uv 0..1)."""
    pal = np.array([C(c) for c in palette])

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; k = np.floor(v * m).astype(int); fv = v * m - k; a = np.abs(((u * n + 0.5 * (k % 2)) % 1) - .5) * 2; d = np.abs(fv - .5) * 2; st = np.floor((a * 0.9 + d) * 5) / 5; r = rand(k, seed=seed); c = pal[(k + seed) % 3 * 0 + np.where(k % 3 == 1, 2, 0)]; c = np.where((st < 0.8)[:, None], pal[np.where(k % 3 == 1, 3, 1)], c); c = np.where((st < 0.5)[:, None], pal[np.where(r > .5, 4, 2)], c); c = np.where((st < 0.2)[:, None], pal[3], c); band = np.minimum(fv, 1 - fv) < 0.07; c = np.where(band[:, None], pal[4], c); zz = (np.abs(((u * n * 3) % 1) - .5) * 2 > fv * 4) & (fv < 0.25) & ~band; c = np.where((zz & (k % 2 == 0))[:, None], pal[1], c)
        e = np.minimum(np.minimum(u, 1 - u) * 1.2, np.minimum(v, 1 - v)); c = np.where((e < 0.035)[:, None], pal[4], c); w = 0.80 + 0.30 * rand(np.floor(v * 160).astype(int), np.floor(u * 60).astype(int), seed=seed); n1 = q.fbm(5, 4, 0.6, seed); c = sc(c, w * (0.85 + 0.25 * n1)); c = sc(c, 1 - 0.45 * step(q.ao, 0.15, 0.9)); return dict(c=c, h=0.0008 * w, paint=0.0, rough=0.95)
    return Mat(name, f, avg=pal[:3].mean(0) * 0.9, rough=0.95, spec=0.05)
