"""KEÇİ "Sarp 200": the hero downhill bike -> assets/models/bike_dh.glb

    PY=/tmp/claude-0/s/937855865124/scratchpad/venv/bin/python
    $PY tools/blender/bike.py                 # everything (about 4 min from scratch, seconds when the part cache is warm)
    $PY tools/blender/bike.py --parts frame,swingarm --out tmp/bike/x.glb     # only some parts, for previews
    $PY tools/blender/bike.py --warm 50       # fill the part cache for at most ~50 s, then stop (repeat until "cache warm")

How it works. Filleted parts (frame, swingarm, crowns, lowers, cranks, levers ...) are sculpted as signed distance fields
with smooth blends, meshed with marching cubes, decimated, and get their exact normals back from the field, so a light mesh
still shades like the dense one. Turned, milled and swept parts are built directly. All geometry is written in GAME axes
(x forward, y up, z to the rider's right = towards the camera), origin = bottom bracket, and converted on export.
Results of slow steps are cached in $BIKE_CACHE (default: <system temp>/keci_bike_cache), keyed by their source code.
"""
import os, sys, math, time, hashlib, inspect, tempfile, argparse, subprocess
import numpy as np
from skimage import measure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh
import bkit

ROOT = bkit.ROOT
CACHE = os.environ.get('BIKE_CACHE', os.path.join(tempfile.gettempdir(), 'keci_bike_cache'))
T0 = time.time()

# ======================================================================================================================
# Hard points (contract section 4) and suspension layout. bikeRig.js reads the moving ones back from the node origins.
# ======================================================================================================================
#<hard>
A = np.array([-0.440, 0.010])                       # rear axle
FA = np.array([0.815, 0.010])                       # front axle
RT = 0.360                                          # tyre outer radius
S0 = np.array([0.7738, -0.0105])                    # a point on the steering axis (the foot of the front axle)
SU = np.array([-0.4462, 0.8949]); SU = SU / np.linalg.norm(SU)          # steering axis, up
SF = np.array([SU[1], -SU[0]])                      # square to it, forward


def Q(t, w=0.0, z=0.0):
    """Fork space -> bike space: t along the steering axis from the axle foot, w forward of the axis."""
    p = S0 + t * SU + w * SF
    return np.array([p[0], p[1], z])


# Linkage: high main pivot P (the idler turns on it) -> swingarm -> dog-bone T-S -> rocker on R -> trunnion U -> shock -> M.
# Leverage 3.10 -> 2.38 over 200 mm, 73.5 mm of shock stroke, 226 mm eye to eye.
P = np.array([-0.015, 0.150])
T = np.array([-0.141, 0.241])
S = np.array([-0.1113, 0.273])
R = np.array([-0.052, 0.255])
U = np.array([-0.027, 0.316])
M = np.array([0.0735, 0.1135])
ZC = 0.0575                                         # chain line
CLAMP = np.array([0.488, 0.668])                    # handlebar clamp
STZ, STW = 0.078, 0.028                             # stanchion centres: +-z, w
T_HT0, T_HT1 = 0.587, 0.690                         # head tube from / to
T_LOW = 0.340                                       # top of the lowers at full extension
#</hard>
_src = open(os.path.abspath(__file__), encoding='utf-8').read()
HARD = _src[_src.index('#<hard>'):_src.index('#</hard>')]

# ======================================================================================================================
# Geometry container (triangles, game axes)
# ======================================================================================================================


class Geo:
    """V (n,3); F (m,3); N corner normals (m,3,3) or None; UV corner uvs (m,3,2) or None; C vertex tint (n,3), linear."""

    def __init__(s, V, F, N=None, UV=None, C=None):
        s.V = np.asarray(V, float).reshape(-1, 3); s.F = np.asarray(F, int).reshape(-1, 3)
        s.N, s.UV, s.C = N, UV, C

    @property
    def tris(s): return len(s.F)

    def copy(s): return Geo(s.V.copy(), s.F.copy(), None if s.N is None else s.N.copy(), None if s.UV is None else s.UV.copy(), None if s.C is None else s.C.copy())

    def tint(s, c):
        s.C = np.tile(np.asarray(bkit.lin(c) if isinstance(c, str) else c, float), (len(s.V), 1)); return s

    def move(s, d): s.V = s.V + np.asarray(d, float); return s

    def xf(s, M3, o=(0, 0, 0)):
        """V -> M3 @ V + o (rows of M3.T are the images of the axes). Mirrors flip the winding."""
        M3 = np.asarray(M3, float)
        s.V = s.V @ M3.T + np.asarray(o, float)
        if s.N is not None:
            n = s.N @ np.linalg.inv(M3); s.N = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)
        if np.linalg.det(M3) < 0:
            s.F = s.F[:, ::-1].copy()
            if s.N is not None: s.N = s.N[:, ::-1].copy()
            if s.UV is not None: s.UV = s.UV[:, ::-1].copy()
        return s

    def mirror_z(s): return s.copy().xf(np.diag([1, 1, -1.0]))

    def rz(s, a, c=(0, 0)):
        """Rotate about a z-parallel axis through c."""
        k, n = math.cos(a), math.sin(a); c = np.array([c[0], c[1], 0.0])
        s.move(-c); s.xf(np.array([[k, -n, 0], [n, k, 0], [0, 0, 1.0]])); return s.move(c)

    def normals(s, angle=38.0):
        """Fills N by smoothing across edges flatter than angle, weighted by face area x corner angle."""
        s.N = crease_normals(s.V, s.F, angle); return s


def cat(gs):
    gs = [g for g in gs if g is not None and len(g.F)]
    if not gs: return Geo(np.zeros((0, 3)), np.zeros((0, 3), int))
    off = np.cumsum([0] + [len(g.V) for g in gs])
    for g in gs:
        if g.N is None: g.normals()
    uv = any(g.UV is not None for g in gs); col = any(g.C is not None for g in gs)
    return Geo(np.concatenate([g.V for g in gs]), np.concatenate([g.F + o for g, o in zip(gs, off)]),
               np.concatenate([g.N for g in gs]),
               np.concatenate([g.UV if g.UV is not None else np.full((len(g.F), 3, 2), np.nan) for g in gs]) if uv else None,
               np.concatenate([g.C if g.C is not None else np.ones((len(g.V), 3)) for g in gs]) if col else None)


def face_normals(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a); L = np.linalg.norm(n, axis=1)
    return n / (L[:, None] + 1e-20), L / 2


def crease_normals(V, F, angle=38.0):
    fn, ar = face_normals(V, F)
    X = V[F]                                                            # corner angles
    ang = np.empty((len(F), 3))
    for i in range(3):
        e1 = X[:, (i + 1) % 3] - X[:, i]; e2 = X[:, (i + 2) % 3] - X[:, i]
        c = (e1 * e2).sum(1) / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) + 1e-20)
        ang[:, i] = np.arccos(np.clip(c, -1, 1))
    key = np.round(V / 1e-6).astype(np.int64)                            # weld by position
    _, wid = np.unique(key, axis=0, return_inverse=True); wid = wid.ravel()
    cv = wid[F].ravel(); cf = np.repeat(np.arange(len(F)), 3); w = (ang * ar[:, None]).ravel()
    order = np.argsort(cv, kind='stable'); cv_s = cv[order]
    start = np.flatnonzero(np.r_[True, cv_s[1:] != cv_s[:-1]]); cnt = np.diff(np.r_[start, len(cv_s)])
    out = np.zeros((len(cv), 3)); ca = math.cos(math.radians(angle))
    for k in np.unique(cnt):                                            # all vertices with k corners at once
        st = start[cnt == k]; idx = order[st[:, None] + np.arange(k)]     # (q,k)
        n = fn[cf[idx]]; ww = w[idx]
        d = np.einsum('qia,qja->qij', n, n) > ca
        r = np.einsum('qij,qj,qja->qia', d, ww, n)
        out[idx.ravel()] = r.reshape(-1, 3)
    L = np.linalg.norm(out, axis=1, keepdims=True); bad = L[:, 0] < 1e-14
    out[bad] = fn[cf[bad]]; L[bad] = 1
    return (out / L).reshape(-1, 3, 3)


# ======================================================================================================================
# Direct builders: grids, lathes, sweeps, plates, bolts
# ======================================================================================================================
def grid(Pt, closed_u=False, closed_v=False, uv=None, angle=38.0, flip=False):
    """Pt (nu,nv,3) -> triangulated grid. uv: optional (nu+cu, nv+cv, 2)."""
    nu, nv = Pt.shape[:2]
    iu = np.arange(nu if closed_u else nu - 1); iv = np.arange(nv if closed_v else nv - 1)
    I, J = [a.ravel() for a in np.meshgrid(iu, iv, indexing='ij')]
    f = lambda i, j: (i % nu) * nv + (j % nv)
    a, b, c, d = f(I, J), f(I + 1, J), f(I + 1, J + 1), f(I, J + 1)
    F = np.stack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)], 1).reshape(-1, 3)
    UV = None
    if uv is not None:
        g = lambda i, j: uv[i, j]
        UV = np.stack([np.stack([g(I, J), g(I + 1, J), g(I + 1, J + 1)], 1), np.stack([g(I, J), g(I + 1, J + 1), g(I, J + 1)], 1)], 1).reshape(-1, 3, 2)
    V = Pt.reshape(-1, 3)
    if flip:
        F = F[:, ::-1].copy()
        if UV is not None: UV = UV[:, ::-1].copy()
    g = Geo(V, F, None, UV)
    n, ar = face_normals(V, F); ok = ar > 1e-13                             # drop collapsed triangles (poles)
    if not ok.all(): g.F = F[ok]; g.UV = None if UV is None else UV[ok]
    g.normals(angle); return g


AX = {'z': np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]]), 'x': np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.0]]), 'y': np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.0]])}


def basis(d, up=(0, 1, 0)):
    """3x3 whose columns are (X, Y, Z) with Z along d."""
    d = np.asarray(d, float); d = d / np.linalg.norm(d); up = np.asarray(up, float)
    if abs(up @ d) > 0.98 * np.linalg.norm(up): up = np.array([1.0, 0, 0])
    x = np.cross(up, d); x /= np.linalg.norm(x)
    return np.stack([x, np.cross(d, x), d], 1)


def lathe(prof, segs=24, at=(0, 0, 0), d=(0, 0, 1), angle=38.0, phase=0.0, uv=None):
    """prof: [(radius, height)...] turned about axis d through at; heights run along d."""
    pr = np.asarray(prof, float); a = np.linspace(0, 2 * math.pi, segs, endpoint=False) + phase
    Pt = np.stack([pr[:, None, 0] * np.cos(a), pr[:, None, 0] * np.sin(a), np.repeat(pr[:, 1:2], segs, 1)], -1)
    g = grid(Pt, closed_v=True, angle=angle, uv=uv)
    c = Pt.reshape(-1, 3).mean(0); n, ar = face_normals(g.V, g.F)            # outward test by signed volume
    if (np.einsum('ij,ij->i', g.V[g.F[:, 0]] - c, n) * ar).sum() < 0:
        g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]; g.UV = None if g.UV is None else g.UV[:, ::-1].copy()
    return g.xf(basis(d), at)


def catm(pts, n=8, closed=False): return bkit.catmull(pts, n, closed)


def sweep(path, r, segs=8, caps=True, angle=60.0, up=(0, 1, 0), prof=None, closed=False):
    """Tube along a dense path; r scalar, (n,) or (n,2); prof optional (k,2) unit section."""
    Pt = np.asarray(path, float); n = len(Pt)
    if closed:
        T_ = np.roll(Pt, -1, 0) - np.roll(Pt, 1, 0)
    else: T_ = np.gradient(Pt, axis=0)
    T_ /= np.linalg.norm(T_, axis=1, keepdims=True) + 1e-12
    up = np.asarray(up, float); nn = up - T_[0] * (up @ T_[0])
    if np.linalg.norm(nn) < 1e-3: nn = np.array([1.0, 0, 0]) - T_[0] * T_[0][0]
    N = [nn / np.linalg.norm(nn)]
    for i in range(1, n):
        v = N[-1] - T_[i] * (N[-1] @ T_[i]); N.append(v / np.linalg.norm(v))
    N = np.array(N); B = np.cross(T_, N)
    rr = np.asarray(r, float)
    rr = np.full((n, 2), float(r)) if rr.ndim == 0 else (np.stack([rr, rr], 1) if rr.ndim == 1 else rr)
    if prof is None:
        a = np.linspace(0, 2 * math.pi, segs, endpoint=False); prof = np.stack([np.cos(a), np.sin(a)], 1)
    prof = np.asarray(prof, float); k = len(prof)
    X = Pt[:, None] + N[:, None] * (prof[None, :, :1] * rr[:, None, :1]) + B[:, None] * (prof[None, :, 1:] * rr[:, None, 1:])
    if caps and not closed: X = np.concatenate([np.repeat(X[:1].mean(1, keepdims=True), k, 1), X, np.repeat(X[-1:].mean(1, keepdims=True), k, 1)])
    return grid(X, closed_u=closed, closed_v=True, angle=angle, flip=True)


def boxg(size, at=(0, 0, 0), B=None, bev=0.0, angle=30.0):
    """Box with one chamfer ring per edge (44 triangles, 12 without bevel)."""
    h = np.asarray(size, float) / 2
    if bev <= 0:
        V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
        q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        F = [t for a, b, c, d in q for t in ((a, b, c), (a, c, d))]
        g = Geo(V, F)
    else:
        V, F = [], []; idx = {}
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    s_ = np.array([sx, sy, sz])
                    for ax in range(3):
                        v = s_ * (h - bev); v[ax] = s_[ax] * h[ax]; idx[(sx, sy, sz, ax)] = len(V); V.append(v)
        for ax in range(3):
            b_, c_ = [(1, 2), (2, 0), (0, 1)][ax]
            for s1 in (-1, 1):
                def k(sb, sc, a_=ax):
                    s_ = [0, 0, 0]; s_[ax] = s1; s_[b_] = sb; s_[c_] = sc; return idx[(*s_, a_)]
                F += [(k(-1, -1), k(1, -1), k(1, 1)), (k(-1, -1), k(1, 1), k(-1, 1))]
            for sb in (-1, 1):                                             # edge chamfers parallel to ax
                for sc in (-1, 1):
                    def e(sa, a_):
                        s_ = [0, 0, 0]; s_[ax] = sa; s_[b_] = sb; s_[c_] = sc; return idx[(*s_, a_)]
                    F += [(e(-1, b_), e(1, b_), e(1, c_)), (e(-1, b_), e(1, c_), e(-1, c_))]
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1): F.append(tuple(idx[(sx, sy, sz, ax)] for ax in range(3)))
        g = Geo(V, F)
    n, _ = face_normals(g.V, g.F); out = np.einsum('ij,ij->i', n, g.V[g.F].mean(1)) < 0     # convex: orient outwards
    g.F[out] = g.F[out][:, ::-1]
    g.normals(angle)
    if B is not None: g.xf(B)
    return g.move(at)


def circle(r, n, c=(0, 0), phase=0.0):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False) + phase
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def round_poly(pts, r, n=4):
    """Polygon with corners rounded to radius r (scalar or per corner), n segments each."""
    Pt = np.asarray(pts, float); m = len(Pt); rr = np.broadcast_to(np.asarray(r, float), (m,)); out = []
    for i in range(m):
        p, a, b = Pt[i], Pt[i - 1], Pt[(i + 1) % m]
        u, v = a - p, b - p; lu, lv = np.linalg.norm(u), np.linalg.norm(v); u, v = u / lu, v / lv
        th = math.acos(np.clip(u @ v, -1, 1)); q = min(rr[i] / math.tan(th / 2), 0.49 * lu, 0.49 * lv)
        if q < 1e-5 or th > math.pi - 0.02: out.append(p); continue
        p0, p1 = p + u * q, p + v * q
        for t in np.linspace(0, 1, n + 1):                                   # quadratic corner, close to an arc
            out.append((1 - t) ** 2 * p0 + 2 * t * (1 - t) * p + t * t * p1)
    return np.array(out)


def plate(outline, holes=(), z0=0.0, z1=0.004, cham=0.0008, res=0, back=True, angle=30.0):
    """Extruded 2D shape with holes and a chamfered (or rounded, res > 0) edge, via Blender's curve filler."""
    cu = bpy.data.curves.new('_p', 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'
    cham = min(cham, (z1 - z0) / 2 - 1e-5)
    cu.extrude = max((z1 - z0) / 2 - cham, 0); cu.bevel_depth = cham; cu.bevel_resolution = res; cu.offset = -cham
    K = 100.0                                                               # the filler works better on larger numbers
    cu.extrude *= K; cu.bevel_depth *= K; cu.offset *= K
    for poly in (outline, *holes):
        sp = cu.splines.new('POLY'); sp.points.add(len(poly) - 1); sp.use_cyclic_u = True
        for i, q in enumerate(poly): sp.points[i].co = (q[0] * K, q[1] * K, 0, 1)
    o = bpy.data.objects.new('_p', cu); bpy.context.collection.objects.link(o)
    dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    V, F = mesh_arrays(me); bpy.data.objects.remove(o); bpy.data.curves.remove(cu); bpy.data.meshes.remove(me)
    V = V / K; V[:, 2] += (z0 + z1) / 2
    V, F = weld(V, F, 1e-6)
    g = Geo(V, F)
    if not back:
        n, _ = face_normals(g.V, g.F); g.F = g.F[~((n[:, 2] < -0.99))]
    return g.normals(angle)


def weld(V, F, eps=1e-6):
    key = np.round(V / eps).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    F = inv.ravel()[F]; ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return V[first], F[ok]


def mesh_arrays(me):
    me.calc_loop_triangles()
    V = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', V)
    F = np.empty(len(me.loop_triangles) * 3, dtype=np.int32); me.loop_triangles.foreach_get('vertices', F)
    return V.reshape(-1, 3).copy(), F.reshape(-1, 3).astype(int)


def make_mesh(name, V, F):
    me = bpy.data.meshes.new(name); m = len(F)
    me.vertices.add(len(V)); me.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    me.loops.add(m * 3); me.loops.foreach_set('vertex_index', np.asarray(F, np.int32).ravel())
    me.polygons.add(m); me.polygons.foreach_set('loop_start', np.arange(0, m * 3, 3, dtype=np.int32))
    me.update(calc_edges=True); return me


STEEL, DARK, TI, ALU, BLK = '#b4b6b9', '#55585d', '#a59d92', '#c4c8cc', '#2b2c2f'


def bolt(at, d, r=0.004, h=0.003, hexr=None, segs=10, tint=DARK, washer=0.0, sock=True):
    """Socket-head cap screw: head standing h above `at` along d, with a dark hexagon socket."""
    pr = []
    if washer: pr += [(washer, 0), (washer, 0.0008), (r, 0.0008)]
    else: pr += [(r, -0.001)]
    pr += [(r, h - r * 0.22), (r - r * 0.22, h)]
    if not sock: pr.append((0, h))
    g = lathe(pr, segs, at, d, angle=30).tint(tint)
    if not sock: return g
    q = (hexr or r * 0.55); B = basis(d); at = np.asarray(at, float)
    cap = plate(circle(r * 0.785, segs), [circle(q, 6)], 0, 0.0001, 0.0, back=False)
    cap.V[:, 2] = h; cap.xf(B, at).tint(tint)
    a = np.linspace(0, 2 * math.pi, 6, endpoint=False); ring = lambda rr, z: np.stack([rr * np.cos(a), rr * np.sin(a), np.full(6, z)], 1)
    dp = min(r * 0.6, h * 0.8); w = grid(np.stack([ring(q, h), ring(q, h - dp), ring(0, h - dp)]), closed_v=True, angle=20)
    n, _ = face_normals(w.V, w.F)
    if n[w.V[w.F].mean(1)[:, 2] < h - dp * 0.95][:, 2].mean() < 0: w.F = w.F[:, ::-1].copy(); w.N = -w.N[:, ::-1]
    w.xf(B, at).tint(tuple(0.35 * c for c in bkit.lin(tint)))
    return cat([g, cap, w])


# ======================================================================================================================
# Signed distance fields. A field is a function (n,3) -> (n,).
# ======================================================================================================================
def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k): return -smin(-a, -b, k)


def union(first, *rest):
    """union(f, (g, k), (h, k2), ...): smooth unions in order."""
    def f(p):
        d = first(p)
        for g, k in rest: d = smin(d, g(p), k)
        return d
    return f


def cut(first, *rest):
    """cut(f, (g, k), ...): smooth subtractions."""
    def f(p):
        d = first(p)
        for g, k in rest: d = smax(d, -g(p), k)
        return d
    return f


def both(a, b, k=0.0): return lambda p: smax(a(p), b(p), k)


def mir(f): return lambda p: f(np.stack([p[:, 0], p[:, 1], np.abs(p[:, 2])], 1))          # mirrored to both sides


def flipz(f): return lambda p: f(p * np.array([1, 1, -1.0]))


def frame_of(f, o, X, Y, Z):
    """Evaluate f in a local frame with origin o and unit axes X, Y, Z."""
    B = np.stack([X, Y, Z], 1).astype(float); o = np.asarray(o, float)
    return lambda p: f((p - o) @ B)


def rbox2(x, y, hx, hy, r):
    qx, qy = np.abs(x) - hx + r, np.abs(y) - hy + r
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def cyl(a, b, r0, r1=None, rc=0.0015):
    """Capped cylinder / cone from a to b with rounded rims."""
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); d = (b - a) / L; r1 = r0 if r1 is None else r1
    def f(p):
        q = p - a; s_ = q @ d; rad = np.linalg.norm(q - s_[:, None] * d, axis=1)
        rr = r0 + (r1 - r0) * np.clip(s_ / L, 0, 1)
        qx, qy = np.abs(s_ - L / 2) - L / 2 + rc, rad - rr + rc
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rc
    return f


def cylz(c, r, z0, z1, rc=0.0015): return cyl((c[0], c[1], z0), (c[0], c[1], z1), r, None, rc)


def ball(c, r): c = np.asarray(c, float); return lambda p: np.linalg.norm(p - c, axis=1) - r


def ell(c, rad):
    c, rad = np.asarray(c, float), np.asarray(rad, float)
    def f(p):
        q = (p - c) / rad; k0 = np.linalg.norm(q, axis=1); k1 = np.linalg.norm(q / rad, axis=1)
        return k0 * (k0 - 1) / np.maximum(k1, 1e-9)
    return f


def boxf(c, h, r=0.001, B=None):
    c, h = np.asarray(c, float), np.asarray(h, float)
    def f(p):
        q = p - c
        if B is not None: q = q @ B
        q = np.abs(q) - h + r
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r
    return f


def poly2(pts):
    Pt = np.asarray(pts, float); Qt = np.roll(Pt, -1, 0)
    def f(x, y):
        d2 = np.full(len(x), 1e9); s_ = np.ones(len(x))
        for a, b in zip(Pt, Qt):
            ex, ey = b - a; wx, wy = x - a[0], y - a[1]
            t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey + 1e-20), 0, 1)
            d2 = np.minimum(d2, (wx - ex * t) ** 2 + (wy - ey * t) ** 2)
            c1, c2, c3 = y >= a[1], y < b[1], ex * wy > ey * wx
            s_ = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s_, s_)
        return s_ * np.sqrt(d2)
    return f


def prism(pts, z0, z1, r=0.0015, zfn=None):
    """Extruded polygon with all edges rounded by r. zfn(x, y) -> (zmid, halfthickness) for shaped plates."""
    g = poly2(pts); zm, hz = (z0 + z1) / 2, (z1 - z0) / 2
    def f(p):
        a = g(p[:, 0], p[:, 1]) + r
        m_, h_ = (zm, hz) if zfn is None else zfn(p[:, 0], p[:, 1])
        b = np.abs(p[:, 2] - m_) - h_ + r
        return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r
    return f


def tube(ctrl, lat=(0, 0, 1), n=5, taper=0.0):
    """Swept rounded-rectangle tube. ctrl rows: x, y, z, half height (in plane), half width (along lat), corner radius.
    taper > 0 makes the upper side narrower than the lower one."""
    C = catm(ctrl, n); X = C[:, :3]; at = C[:, 3:]; lat = np.asarray(lat, float)
    a, d = X[:-1], np.diff(X, axis=0); L2 = (d * d).sum(1); ad = (a * d).sum(1); aa = (a * a).sum(1)
    Tn = np.gradient(X, axis=0); Tn /= np.linalg.norm(Tn, axis=1, keepdims=True)
    te = [Tn[0], Tn[-1]]; ends = [X[0], X[-1]]; m = len(a)
    ka = X[:-1:n]; kd = np.vstack([ka[1:], X[-1:]]) - ka; kl = (kd * kd).sum(1); reach = at[:, :2].max() * 1.25 + 0.004   # coarse skeleton
    def f(p):                                                              # far points only need a rough distance
        q = p[:, None] - ka; t = np.clip((q * kd).sum(-1) / kl, 0, 1); q -= t[..., None] * kd
        out = np.sqrt((q * q).sum(-1).min(1)) - reach; near = out < 0.034
        if near.any(): out[near] = exact(p[near])
        return out
    def exact(p):
        pd = p @ d.T; t = np.clip((pd - ad) / L2, 0, 1)
        d2 = (p * p).sum(1)[:, None] - 2 * p @ a.T + aa - 2 * t * (pd - ad) + t * t * L2
        i = d2.argmin(1); k = np.arange(len(p)); tt = t[k, i][:, None]
        c = a[i] + d[i] * tt; s_ = at[i] * (1 - tt) + at[i + 1] * tt; tn = Tn[i] * (1 - tt) + Tn[i + 1] * tt
        tn /= np.linalg.norm(tn, axis=1, keepdims=True)
        b = lat - tn * (tn @ lat)[:, None]; b /= np.linalg.norm(b, axis=1, keepdims=True); nn = np.cross(b, tn)
        q = p - c; qn = (q * nn).sum(1); qb = (q * b).sum(1)
        hw = s_[:, 1] * (1 - taper * np.clip(qn / s_[:, 0], -1, 1)) if taper else s_[:, 1]
        r = np.minimum(s_[:, 2], np.minimum(s_[:, 0], hw) * 0.999)
        e = rbox2(qn, qb, s_[:, 0], hw, r)
        g = (i + tt[:, 0]) / m                                               # flat end caps
        for j, sg in ((0, -1), (1, 1)):
            near = g < 0.25 if j == 0 else g > 0.75
            ax = sg * ((p - ends[j]) @ te[j])
            e = np.where(near, np.hypot(np.maximum(e, 0), np.maximum(ax, 0)) + np.minimum(np.maximum(e, ax), 0), e)
        return e
    return f


def grad(f, p, h=2e-4):
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1.0]])
    g = sum(v * chunked(f, p + v * h)[:, None] for v in k)
    return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-20)


def chunked(f, p, n=60000): return np.concatenate([f(p[i:i + n]) for i in range(0, len(p), n)]) if len(p) else np.zeros(0)


def mesh_field(f, lo, hi, h, block=6):
    """Marching cubes that evaluates the field only near its surface."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    nb = np.maximum(np.ceil((hi - lo) / (h * block)).astype(int), 1); H = h * block
    cc = np.stack(np.meshgrid(*[lo[i] + (np.arange(nb[i]) + 0.5) * H for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
    dc = chunked(f, cc).reshape(nb); act = np.abs(dc) < H * 0.5 * math.sqrt(3) * 1.35 + 2 * h
    n = nb * block + 1; ix = [np.minimum(np.arange(n[i]) // block, nb[i] - 1) for i in range(3)]
    vol = dc[np.ix_(*ix)].astype(np.float32); m = act[np.ix_(*ix)]
    for ax in range(3):                                                     # grid points on block borders belong to both blocks
        s0 = [slice(None)] * 3; s0[ax] = slice(block, None, block); s1 = [slice(None)] * 3; s1[ax] = slice(block - 1, None, block)
        k = min(m[tuple(s0)].shape[ax], m[tuple(s1)].shape[ax]); s0b = [slice(None)] * 3; s0b[ax] = slice(0, k)
        m[tuple(s0)][tuple(s0b)] |= m[tuple(s1)][tuple(s0b)]
    I = np.argwhere(m); vol[m] = chunked(f, lo + I * h)
    V, F, _, _ = measure.marching_cubes(vol, 0.0, spacing=(h, h, h))
    return V + lo, F.astype(int)                                            # outward winding for "negative inside"


def decimate(V, F, target):
    if len(F) <= target: return V, F
    me = make_mesh('_d', V, F); size = float(np.ptp(V, axis=0).max())
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=size * 2e-5); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new('_d', me); bpy.context.collection.objects.link(o)
    for _ in range(3):                                                      # the collapse sometimes stops early: go on from where it stopped
        me = o.data; n = sum(len(p.vertices) - 2 for p in me.polygons)
        if n <= target * 1.02: break
        md = o.modifiers.new('d', 'DECIMATE'); md.ratio = target / n; md.use_collapse_triangulate = True
        dg = bpy.context.evaluated_depsgraph_get(); m2 = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); o.data = m2
    V2, F2 = mesh_arrays(o.data); bpy.data.objects.remove(o); return V2, F2


def quadflow_here(V, F, quads):
    """Curvature-aligned quads (as triangles). The operator rejects edges below 0.1 mm, hence the scale."""
    K = 200.0; V, F = weld(V, F, 2e-5); me = make_mesh('_q', V * K, F)
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-3); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new('_q', me); bpy.context.collection.objects.link(o); bkit.select(o)
    r = bpy.ops.object.quadriflow_remesh(use_mesh_symmetry=False, use_preserve_sharp=False, use_preserve_boundary=True, preserve_attributes=False,
                                         smooth_normals=False, mode='FACES', target_faces=int(quads), seed=0)
    V2, F2 = mesh_arrays(o.data); bpy.data.objects.remove(o)
    return (V2 / K, F2) if r == {'FINISHED'} else None


def quadflow(V, F, quads):
    """QuadriFlow never returns for a few unlucky inputs, so it runs in a child process and gets a slightly different target then."""
    d = tempfile.mkdtemp(prefix='bikeq'); a, b = os.path.join(d, 'a.npz'), os.path.join(d, 'b.npz'); np.savez(a, V=V, F=F)
    for k in range(4):
        try:
            subprocess.run([sys.executable, os.path.abspath(__file__), '--quad', a, b, str(int(quads * (1 + .09 * k)))], timeout=45, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(b):
                with np.load(b) as z: return z['V'], z['F']
        except subprocess.TimeoutExpired: log('    quadriflow stalled, retrying with another target')
    log('    quadriflow failed, decimating the raw mesh'); return V, F


def sculpt(f, lo, hi, h, tris, sym=False, crease=26.0, keep=None, quad=0.0):
    """Field -> light mesh with exact normals. sym: build the z >= 0 half and mirror it. keep(centroids) -> bool filters faces.
    quad > 0: first remesh to curvature-aligned quads (quad x tris of them) so long highlights stay clean, then decimate."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    if sym: lo[2] = 0.0
    V, F = mesh_field(f, lo, hi, h); n0 = len(F); half = tris // 2 if sym else tris
    if quad:
        V, F = quadflow(V, F, quad * half); e = V[:, 2] < h * 0.45 if sym else None
        for _ in range(2): V = V - grad(f, V) * np.clip(chunked(f, V), -2 * h, 2 * h)[:, None]
        if sym: V[e, 2] = 0.0
    V, F = decimate(V, F, half)
    edge = V[:, 2] < h * 0.3 if sym else None
    for _ in range(2):
        d = chunked(f, V); V = V - grad(f, V) * np.clip(d, -h, h)[:, None]
    if sym: V[edge, 2] = 0.0
    if keep is not None: F = F[keep(V[F].mean(1))]
    nv = grad(f, V); X = V[F]; cen = X.mean(1, keepdims=True)
    q = X + 0.16 * (cen - X); nc = grad(f, q.reshape(-1, 3)).reshape(-1, 3, 3); nv = nv[F]
    same = (nc * nv).sum(-1) > math.cos(math.radians(crease))
    fn, _ = face_normals(V, F)
    # at real creases use the mean of the corner normals that agree with each other (falls back on the field normal of the face side)
    N = np.where(same[..., None], nv, nc)
    if (~same).any():
        ck = F[~same]; cn = nc[~same]; order = np.argsort(ck); ck, cn_s = ck[order], cn[order]; res = np.empty_like(cn)
        st = np.flatnonzero(np.r_[True, ck[1:] != ck[:-1]]); en = np.r_[st[1:], len(ck)]
        for a_, b_ in zip(st, en):
            n_ = cn_s[a_:b_]; w = (n_ @ n_.T > math.cos(math.radians(22))).astype(float) @ n_
            res[a_:b_] = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-12)
        inv = np.empty_like(res); inv[order] = res; N[~same] = inv
    bad = (N * fn[:, None]).sum(-1) < 0.05; N[bad] = np.repeat(fn[:, None], 3, 1)[bad]
    g = Geo(V, F, N)
    if sym: g = cat([g, g.mirror_z()])
    log(f'    sculpt {n0} -> {len(g.F)} tris')
    return g


def log(*a): print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)


DEADLINE = [None]


class OutOfTime(Exception): pass


def cached(fn):
    """Disk cache keyed by the source of the function and of everything in this module that it uses (functions and constants)."""
    def w(*a, **k):
        key = hashlib.sha1((footprint(fn) + repr(a) + repr(sorted(k.items()))).encode()).hexdigest()[:16]
        path = os.path.join(CACHE, f'{fn.__name__}_{key}.npz')
        if os.path.exists(path):
            with np.load(path) as z: return Geo(z['V'], z['F'], z['N'], z['UV'] if 'UV' in z else None, z['C'] if 'C' in z else None)
        if DEADLINE[0] and time.time() - T0 > DEADLINE[0]: raise OutOfTime(fn.__name__)
        t = time.time(); g = fn(*a, **k)
        if g.N is None: g.normals()
        os.makedirs(CACHE, exist_ok=True)
        np.savez(path + '.tmp.npz', **{n: v for n, v in dict(V=g.V, F=g.F, N=g.N, UV=g.UV, C=g.C).items() if v is not None}); os.replace(path + '.tmp.npz', path)
        log(f'  {fn.__name__}{a if a else ""}: {g.tris} tris in {time.time() - t:.1f}s'); return g
    w.__name__ = fn.__name__; w.__wrapped__ = fn; return w


def footprint(fn, seen=None):
    seen = {} if seen is None else seen; fn = getattr(fn, '__wrapped__', fn); g = globals()
    if fn.__name__ in seen: return ''
    seen[fn.__name__] = 1; out = [inspect.getsource(fn)]; stack = [fn.__code__]; names = set()
    while stack:
        c = stack.pop(); names |= set(c.co_names); stack += [q for q in c.co_consts if inspect.iscode(q)]
    for n in sorted(names):
        v = g.get(n)
        if n in ('log', 'DEADLINE', 'CACHE', 'T0', 'NODES', 'MATS', 'PARTS') or v is None: continue
        if inspect.isfunction(v):
            if v.__module__ == __name__: out.append(footprint(v, seen))
        elif isinstance(v, (np.ndarray, list, tuple, dict, float, int, str)) and n not in seen: seen[n] = 1; out.append(n + repr(v))
        elif inspect.isclass(v) and v.__module__ == __name__ and n not in seen: seen[n] = 1; out.append(n)
    return '\n'.join(out)


# ======================================================================================================================
# Front triangle
# ======================================================================================================================
SHOCK_D = (U - M) / np.linalg.norm(U - M)            # shock axis, lower eye -> trunnion


def f_front():
    dt = tube([(0.5035, 0.5455, 0, .0410, .0240, .015), (0.4320, 0.4840, 0, .0370, .0260, .015), (0.3000, 0.3350, 0, .0340, .0290, .0145),
               (0.1600, 0.1750, 0, .0355, .0315, .0150), (0.0650, 0.0640, 0, .0385, .0345, .0160), (0.0060, 0.0020, 0, .0320, .0360, .0140)])
    tt = tube([(0.4820, 0.5865, 0, .0280, .0235, .012), (0.3600, 0.5290, 0, .0210, .0215, .0105), (0.1500, 0.4390, 0, .0176, .0205, .0095),
               (-0.0200, 0.3740, 0, .0172, .0192, .0095), (-0.1080, 0.3445, 0, .0172, .0182, .0095)])
    st = tube([(-0.1315, 0.3960, 0, .0186, .0186, .0185), (-0.1000, 0.3342, 0, .0190, .0192, .0186), (-0.0600, 0.2557, 0, .0205, .0225, .0125),
               (-0.0200, 0.1772, 0, .0230, .0262, .0125), (0.0250, 0.0889, 0, .0240, .0285, .0125), (0.0480, 0.0437, 0, .0200, .0300, .0125)])
    ht = tube([(*Q(t)[:2], 0, r, r, r) for t, r in ((T_HT0, .0292), (.603, .0284), (.630, .0262), (.662, .0256), (.680, .0268), (T_HT1, .0272))])
    gus = tube([(0.4700, 0.5560, 0, .0240, .0150, .008), (0.4150, 0.5160, 0, .0240, .0135, .008), (0.3680, 0.4800, 0, .0180, .0105, .008)])
    low = prism(round_poly([(-0.032, 0.160), (-0.034, 0.070), (-0.026, 0.006), (0.030, -0.018), (0.080, 0.050), (0.028, 0.120)], .010), -.0265, .0265, .009)
    bb = cylz((0, 0), .0272, -.0415, .0415, .0025)
    pb = cylz(P, .0272, -.0300, .0300, .0020)
    rb = cylz(R, .0180, -.0272, .0272, .0020)
    port = mir(frame_of(ell((0, 0, 0), (.022, .0088, .0060)), (0.4560, 0.5110, 0.0245), (.70, .714, 0), (-.714, .70, 0), (0, 0, 1)))
    body = union(dt, (st, .026), (tt, .026), (low, .020), (ht, .016), (gus, .026), (bb, .016), (pb, .014), (rb, .012), (port, .008))
    a, b = M + SHOCK_D * 0.020, U + SHOCK_D * 0.03
    tunnel = cyl((*a, 0), (*b, 0), .0335, None, .010)                       # room for the coil: scoops seat tube and down tube
    return cut(body, (tunnel, .010), (cylz(M, .0215, -.0140, .0140, .004), .006))


@cached
def g_front(tris=6800, h=0.0019):
    return sculpt(f_front(), (-0.160, -0.045, -0.050), (0.545, 0.640, 0.050), h, tris, sym=True, quad=1.9)


# ======================================================================================================================
# Swingarm: one piece, asymmetric. Right: dropped chainstay under the chain. Left: straight stay, brake mount.
# The front struts follow the tyre at r = 0.386 so the yoke between them clears it; everything beside the tyre keeps |z| > 0.0365.
# ======================================================================================================================
def arc(th, r=0.386): a = math.radians(th); return A[0] + r * math.cos(a), A[1] + r * math.sin(a)


def f_swing_side(right):
    s = 1.0 if right else -1.0
    if right:
        cs = [(-0.0150, 0.1500, .0405, .0235, .0080, .006), (-0.0600, 0.1310, .0425, .0225, .0085, .007), (-0.1200, 0.1050, .0458, .0205, .0090, .007),
              (-0.2000, 0.0745, .0505, .0185, .0095, .0075), (-0.3000, 0.0455, .0640, .0165, .0095, .0075), (-0.3800, 0.0230, .0790, .0155, .0085, .007), (-0.4380, 0.0105, .0850, .0165, .0070, .006)]
    else:
        cs = [(-0.0150, 0.1500, .0405, .0245, .0080, .006), (-0.0600, 0.1345, .0425, .0240, .0085, .007), (-0.1200, 0.1125, .0458, .0225, .0090, .007),
              (-0.2000, 0.0845, .0510, .0205, .0095, .0075), (-0.2900, 0.0545, .0680, .0180, .0085, .007), (-0.3500, 0.0350, .0795, .0165, .0080, .0065), (-0.4380, 0.0105, .0850, .0165, .0070, .006)]
    ss = [(*T, .0428, .0125, .0055, .005), (-0.1650, 0.2235, .0438, .0125, .0070, .006), (-0.2150, 0.1860, .0475, .0120, .0080, .0065),
          (-0.2750, 0.1420, .0580, .0118, .0080, .0065), (-0.3350, 0.0960, .0720, .0118, .0080, .0065), (-0.3850, 0.0535, .0815, .0125, .0075, .006), (-0.4380, 0.0105, .0850, .0150, .0070, .006)]
    br = [(*arc(15.5), .0425, .0110, .0075, .006), (*arc(22), .0428, .0095, .0070, .006), (*arc(30), .0428, .0090, .0065, .006), (*arc(36.6), .0428, .0105, .0055, .005)]
    z = lambda rows: [(x, y, s * zz, hn, hw, r) for x, y, zz, hn, hw, r in rows]
    zz = lambda a, b: sorted((s * a, s * b))
    body = union(tube(z(cs)), (tube(z(ss)), .014), (tube(z(br)), .014), (cylz(P, .0262, *zz(.0325, .0485), .0020), .010),
                 (cylz(T, .0125, *zz(.0375, .0480), .0015), .006), (cylz(A, .0205, *zz(.0790, .0912), .0020), .012))
    if not right:                                                           # brake mount: two posts carried by the seatstay
        c = lambda th, r: (A[0] + r * math.cos(math.radians(th)), A[1] + r * math.sin(math.radians(th)))
        web = prism(round_poly([c(32, .040), c(37, .118), c(52, .1130), c(66, .0980), c(92, .0860), c(100, .0720), c(70, .0560)], .008), -.0865, -.0775, .0030)
        body = union(body, (web, .012))
    return body


def f_swing():
    yoke = tube([(*arc(20.5, .3875), z, hn, hw, .008) for z, hn, hw in ((-.046, .030, .0085), (-.024, .024, .0080), (0, .021, .0078), (.024, .024, .0080), (.046, .030, .0085))], lat=(-.945, -.33, 0))
    arm = union(f_swing_side(True), (f_swing_side(False), 0.0), (yoke, .018))
    seat = lambda c, r, z: mir(cylz(c, r, z, z + .03, .0008))                 # flat machined seats for the pivot covers and dog-bones
    return cut(arm, (seat(P, .0236, .0480), .0012), (seat(T, .0128, .0482), .0010), (mir(cylz(P, .0300, -.0312, .0312, .0008)), .0015))


@cached
def g_swing(tris=5200, h=0.0017):
    return sculpt(f_swing(), (-0.470, -0.020, -0.096), (0.020, 0.265, 0.096), h, tris, quad=1.7)


# ======================================================================================================================
# 2D outlines from fields: crisp milled plates with soft inner corners
# ======================================================================================================================
def circ2(c, r): return lambda x, y: np.hypot(x - c[0], y - c[1]) - r


def cap2(a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L2 = d @ d
    def f(x, y):
        t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / L2, 0, 1)
        return np.hypot(x - a[0] - d[0] * t, y - a[1] - d[1] * t) - (ra + (rb - ra) * t)
    return f


def U2(first, *rest):
    def f(x, y):
        d = first(x, y)
        for g, k in rest: d = smin(d, g(x, y), k)
        return d
    return f


def outline(f, lo, hi, h=0.0004, tol=0.00016, shrink=0.0):
    """Largest zero contour of a 2D field as a simplified polygon."""
    x, y = np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h); X, Y = np.meshgrid(x, y, indexing='ij')
    D = f(X.ravel(), Y.ravel()).reshape(X.shape) + shrink
    c = max(measure.find_contours(D, 0.0), key=len); c = measure.approximate_polygon(c, tol / h)[:-1]
    return c * h + np.asarray(lo)


# ======================================================================================================================
# Linkage and frame hardware
# ======================================================================================================================
@cached
def g_rocker():
    """Two milled plates, a V of two goat horns: rear horn to the dog-bone, front horn to the shock trunnion."""
    o2 = U2(cap2(R, S, .0165, .0098), (cap2(R, U, .0165, .0120), .022), (circ2(S, .0118), .006), (circ2(U, .0142), .006))
    lo, hi = np.minimum(np.minimum(R, S), U) - .03, np.maximum(np.maximum(R, S), U) + .03
    out = outline(o2, lo, hi, tol=.00022)
    mid = lambda a, b, t: a + (b - a) * t
    w1 = outline(cap2(mid(R, S, .42), mid(R, S, .68), .0056, .0042), lo, hi, tol=.0003)
    w2 = outline(cap2(mid(R, U, .40), mid(R, U, .62), .0058, .0048), lo, hi, tol=.0003)
    pl = plate(out, [w1, w2], .0287, .0382, .0011)
    boss = lathe([(.0118, .0375), (.0118, .0474), (.0108, .0482), (0, .0482)], 18, (S[0], S[1], 0))
    ring = lathe([(.0148, .0380), (.0148, .0392), (.0140, .0398), (0, .0398)], 20, (R[0], R[1], 0))
    g = cat([pl, boss, ring]); return cat([g, g.mirror_z()])


@cached
def g_dogbone():
    o2 = U2(cap2(T, S, .0072, .0072), (circ2(T, .0112), .008), (circ2(S, .0112), .008)); lo, hi = np.minimum(T, S) - .02, np.maximum(T, S) + .02
    g = plate(outline(o2, lo, hi, tol=.0002), [], .0490, .0572, .0010); return cat([g, g.mirror_z()])


def pair(g): return cat([g, g.mirror_z()])


def g_link_bolts():
    b = lambda p, z, r, h: bolt((p[0], p[1], z), (0, 0, 1), r, h, segs=12)
    return pair(cat([b(T, .0572, .0070, .0030), b(S, .0572, .0070, .0030)]))


def g_rocker_bolts():
    return pair(cat([bolt((*R, .0398), (0, 0, 1), .0098, .0032, segs=14), bolt((*U, .0382), (0, 0, 1), .0092, .0034, segs=14)]))


# ---- shock. Local frame: origin U, X = forward (reservoir side), Y = towards the camera, Z = down the shock towards M
SH_D = (M - U) / np.linalg.norm(M - U); SH_N = np.array([-SH_D[1], SH_D[0]]); SH_L = float(np.linalg.norm(M - U))
SH_B = np.array([[SH_N[0], 0, SH_D[0]], [SH_N[1], 0, SH_D[1]], [0, 1, 0.0]])
SPRING0, SPRING1 = .0440, SH_L - .0335               # coil from / to, measured from U at full extension


def shk(g): return g.xf(SH_B, (U[0], U[1], 0))


@cached
def g_shock_head():
    f = union(cyl((0, -.0268, 0), (0, .0268, 0), .0132, None, .0012), (cyl((0, 0, -.0135), (0, 0, .0300), .0222, None, .0025), .006),
              (boxf((.0240, 0, .0010), (.0240, .0135, .0120), .004), .008), (cyl((.0462, 0, -.0170), (.0462, 0, .0200), .0208, None, .0030), .006),
              (cyl((.0235, .0, -.0060), (.0235, .0215, -.0060), .0068, None, .001), .003))
    return shk(sculpt(f, (-.026, -.030, -.022), (.070, .030, .034), .0010, 1000))


def g_shock_dark():
    """Body, reservoir can, preload collar."""
    thr = [(.0172, .028)]
    for i in range(4): z = .0295 + i * .0021; thr += [(.0176, z), (.0168, z + .00105)]
    body = lathe(thr + [(.0172, .0470), (.0172, .1330), (.0150, .1340), (0, .1340)], 22)
    can = lathe([(.0195, .018), (.0195, .0905), (.0185, .0920), (.0185, .0935), (.0150, .0955), (0, .0955)], 24, (.0462, 0, 0))
    return shk(cat([body, can]))


def g_shock_accent():
    n = 10; prof = []
    ring = [(circle(.0282, 40), .0385, .0442)]
    a = np.linspace(0, 2 * math.pi, 60, endpoint=False); r = .0286 - .0022 * (np.cos(a * n) > .55)
    collar = plate(np.stack([r * np.cos(a), r * np.sin(a)], 1), [circle(.0170, 20)], .0378, .0440, .0008)
    band = lathe([(.0199, .024), (.0199, .0275)], 24, (.0462, 0, 0)); band2 = lathe([(.0199, .083), (.0199, .0865)], 24, (.0462, 0, 0))
    k1 = lathe([(.0056, .0210), (.0062, .0225), (.0062, .0262), (.0050, .0272), (0, .0272)], 12, (.0235, 0, -.0060), (0, 1, 0), angle=30)
    k2 = lathe([(.0075, 0), (.0080, .001), (.0080, .0045), (.0068, .0055), (0, .0055)], 14, (.0462, 0, -.0170), (0, 0, -1), angle=30)
    return shk(cat([collar, band, band2, k1, k2]))


def coil(turns, r, wire, z0, z1, segs=16, k=8):
    """Compression spring with closed ends: the pitch runs out over the first and last three quarters of a turn."""
    n = int(turns * segs) + 1; th = np.linspace(0, turns * 2 * math.pi, n); u = th / (2 * math.pi)
    e = .8; pitch = np.clip(np.minimum(u, turns - u) / e, 0.42 / 1.0, 1.0); z = np.concatenate([[0], np.cumsum((pitch[1:] + pitch[:-1]) / 2)])
    z = z0 + wire + (z1 - z0 - 2 * wire) * z / z[-1]
    return sweep(np.stack([r * np.cos(th), r * np.sin(th), z], 1), wire, k, caps=True, up=(0, 0, 1), angle=70)


def g_spring(): return shk(coil(6.6, .0232, .0053, SPRING0, SPRING1, 16, 7))


def g_shaft():
    """Lives at M: eyelet, lower spring perch, shaft."""
    L = SH_L; at = (0, 0, L)
    eye = lathe([(.0060, -.0125), (.0122, -.0125), (.0130, -.0117), (.0130, .0117), (.0122, .0125), (.0060, .0125)], 20, at, (0, 1, 0))
    neck = lathe([(.0105, L - .008), (.0125, L - .018), (.0130, L - .024), (.0090, L - .024)], 18)
    perch = lathe([(.0130, L - .0235), (.0278, L - .0258), (.0286, L - .0268), (.0286, L - .0325), (.0278, L - .0335), (.0180, L - .0335), (.0175, L - .0385), (.0075, L - .0385)], 28)
    return shk(cat([eye.tint(DARK), neck.tint(DARK), perch.tint('#3a3b3e'), lathe([(.0070, .100), (.0070, L - .012)], 14).tint('#d9dbde')]))


def g_bumper(): L = SH_L; return shk(lathe([(.0070, L - .062), (.0118, L - .0605), (.0128, L - .055), (.0115, L - .050), (.0130, L - .045), (.0130, L - .040), (.0075, L - .0385)], 16))


def g_shock_mount():
    """Milled clevis for the lower eye, sunk into the down tube."""
    n = np.array([-.7526, .6585]); t = np.array([.6585, .7526])
    o2 = U2(circ2(M, .0142), (poly2([M - n * .040 - t * .024, M - n * .040 + t * .024, M - n * .010 + t * .0135, M + n * .002 + t * .010, M + n * .002 - t * .010, M - n * .010 - t * .0135]), .010))
    g = plate(outline(o2, M - .05, M + .05, tol=.0002), [], .0140, .0232, .0010); return pair(g)


def g_frame_metal():
    out = [pair(bolt((*M, .0232), (0, 0, 1), .0078, .0030, segs=14)), bolt((*P, -.0522), (0, 0, -1), .0105, .0030, segs=16)]
    b0 = np.array([-.0905, .3158]); return cat(out)


def g_frame_accent():
    """Pivot covers, bottom bracket cups, headset rings, seat clamp."""
    piv = lathe([(.0222, .0480), (.0222, .0492), (.0212, .0502), (.0120, .0502)], 28, (*P, 0))
    pvl = lathe([(.0222, -.0480), (.0222, -.0492), (.0205, -.0506), (.0150, -.0506), (.0140, -.0522), (0, -.0522)], 28, (*P, 0))
    ax = np.array([-.4540, .8910]); top = np.array([-.1315, .3960])
    col = lathe([(.0186, -.0165), (.0213, -.0160), (.0221, -.0150), (.0221, -.0030), (.0213, -.0015), (.0160, -.0015)], 28, (*top, 0), (*ax, 0))
    ear = boxg((.0125, .0125, .0150), (*(top - ax * .0095 - np.array([ax[1], -ax[0]]) * .0240), 0), np.stack([[ax[1], -ax[0], 0], [*ax, 0], [0, 0, 1]], 1), .0012)
    hs = [lathe([(.0293, T_HT0 + .001), (.0300, T_HT0), (.0300, T_HT0 - .0030), (.0285, T_HT0 - .0042), (0, T_HT0 - .0042)], 32, (*S0, 0), (*SU, 0)),
          lathe([(.0273, T_HT1 - .001), (.0283, T_HT1), (.0283, T_HT1 + .0025), (.0262, T_HT1 + .0040), (0, T_HT1 + .0040)], 32, (*S0, 0), (*SU, 0))]
    return cat([piv, pvl, col, ear, *hs])


def g_frame_black():
    cups = pair(lathe([(.0230, .0410), (.0236, .0418), (.0236, .0440), (.0222, .0452), (.0212, .0478), (.0150, .0480)], 24))
    top, cl = np.array([-.1315, .3960]), np.array([-.1650, .4620]); d = (cl - top) / np.linalg.norm(cl - top)
    post = lathe([(.0155, -.020), (.0155, .0560), (.0150, .0600), (0, .0610)], 24, (*top, 0), (*d, 0))
    return cat([cups, post])


# ======================================================================================================================
# Wheels (spin axis z, built around the origin, then moved to the axle)
# ======================================================================================================================
RIM_R = .3055                                         # rim edge
CASING = [(.3010, .0140), (.3065, .0180), (.3135, .0241), (.3225, .0284), (.3320, .0293), (.3410, .0262), (.3490, .0178), (.3532, 0)]
CROWN = [(.3600, 0), (.3596, .0075), (.3584, .0135), (.3562, .0195), (.3528, .0250), (.3478, .0300), (.3425, .0318)]      # surface through the knob tops


def prof_at(prof, z):
    q = np.array(prof); q = q[np.argsort(q[:, 1])]; return float(np.interp(z, q[:, 1], q[:, 0]))


SEG = 48
RUBBER = '#343536'


def ring_pt(r, z, a): return np.array([r * math.cos(a), r * math.sin(a), z])


def tyre_uv(r):
    """v across the lettering strip on the sidewall (r .3040 -> .3420), None on the tread."""
    return (r - .3040) / .0380


def g_casing():
    """Tyre body; the sidewalls carry four different lettering strips per turn (rows 0-3 of the 'Rubber' atlas)."""
    half = CASING; full = [(r, -z) for r, z in half] + [(r, z) for r, z in half[-2::-1]]
    a = -np.arange(SEG + 1) / SEG * 2 * math.pi                              # clockwise seen from the right: lettering reads left to right
    pr = np.array(full); Pt = np.stack([pr[:, None, 0] * np.cos(a), pr[:, None, 0] * np.sin(a), np.repeat(pr[:, 1:2], SEG + 1, 1)], -1)
    g = grid(Pt[:, :-1], closed_v=True, angle=80); c = Pt.reshape(-1, 3)
    n, ar = face_normals(g.V, g.F); cen = g.V[g.F].mean(1); core = cen / np.linalg.norm(cen[:, :2], axis=1)[:, None] * .327; core[:, 2] = 0
    if (np.einsum('ij,ij->i', cen - core, n) * ar).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
    V = g.V[g.F]; r = np.hypot(V[..., 0], V[..., 1]); th = np.mod(-np.arctan2(V[..., 1], V[..., 0]), 2 * math.pi) / (2 * math.pi)
    thc = th.mean(1, keepdims=True); span = th.max(1, keepdims=True) - th.min(1, keepdims=True)
    th = np.where((span > .5) & (th < .5), th + 1, th); thc = np.where(span > .5, th.mean(1, keepdims=True), th.mean(1, keepdims=True))
    q = np.floor(thc * 4); u = th * 4 - q; q = np.mod(q, 4)
    left = cen[:, 2:3] < 0; u = np.where(left, 1 - u, u)                       # mirrored side: flip so that text is not mirrored
    v = np.clip((r - .3040) / .0380, 0, 1); side = (r.max(1, keepdims=True) < .3445) & (r.min(1, keepdims=True) > .3005)
    U_ = np.where(side, u, .03); V_ = np.where(side, 1 - (q + 1 - (.04 + .92 * v)) / 8, .06)            # rows from the top, 8 rows per atlas
    g.UV = np.stack([U_, V_], -1); return g.tint((1, 1, 1))


def g_knobs():
    """'Krampon Toros' tread: ramped centre pairs, one angled transition knob, tall side blocks."""
    N = 32; du = 2 * math.pi / N; V, F = [], []
    crown = [(r, abs(q)) for r, q in CROWN]; cas = [(r, z_) for r, z_ in CASING if r > .328]
    def knob(phi, zc, w, l, yaw=0.0, ramp=0.0, drop=0.0, cut_=0.0):
        """zc, w, l in metres on the tread; ramp lowers the leading edge; drop lowers the knob; yaw in degrees."""
        k = len(V); cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); top, base = [], []
        for (a, b) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x, z = a * l / 2, b * w / 2
            if cut_ and b * (1 if zc >= 0 else -1) < 0: x *= 1 - cut_           # tapered towards the centre
            X, Z = cy * x - sy * z, sy * x + cy * z
            zt = np.clip(zc + Z, -.0318, .0318); rt = prof_at(crown, abs(zt)) - drop - (ramp if a > 0 else 0)
            top.append(ring_pt(rt, zt, -(phi + X / .358)))
            zb = np.clip(zc + Z * 1.10, -.0290, .0290); rb = prof_at(cas, abs(zb)) - .0014
            base.append(ring_pt(rb, zb, -(phi + X * 1.14 / .352)))
        V.extend(top + base)
        q = [(0, 1, 2, 3)] + [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)]
        for a, b, c, d in q: F.extend([(k + a, k + b, k + c), (k + a, k + c, k + d)])
    for i in range(N):
        o = i * du
        for sg in (-1, 1):
            knob(o + du * .00, sg * .0076, .0122, .0190, sg * 5, ramp=.0018)
            knob(o + du * .50, sg * .0070, .0104, .0215, -sg * 9, ramp=.0018)
            knob(o + du * .26, sg * .0192, .0088, .0172, sg * 20, drop=.0005)
            knob(o + du * .02, sg * .0284, .0096, .0196, 0, cut_=.22)
            knob(o + du * .52, sg * .0287, .0090, .0176, 0)
    V, F = np.array(V), np.array(F); n, _ = face_normals(V, F); cen = V[F].mean(1)
    k0 = np.repeat(V.reshape(-1, 8, 3).mean(1), 10, 0); fl = np.einsum('ij,ij->i', n, cen - k0) < 0; F[fl] = F[fl][:, ::-1]
    return Geo(V, F).normals(15)


def g_rim():
    """Decal strip on both walls: u along the text (three repeats), v outwards."""
    half = [(.3050, .0140), (.3062, .0170), (.3046, .0184), (.2935, .0179), (.2872, .0135), (.2848, .0045)]
    pr = np.array([(r, -z) for r, z in half] + [(r, z) for r, z in half[::-1]]); a = -np.arange(SEG) / SEG * 2 * math.pi
    Pt = np.stack([pr[:, None, 0] * np.cos(a), pr[:, None, 0] * np.sin(a), np.repeat(pr[:, 1:2], SEG, 1)], -1)
    g = grid(Pt, closed_v=True, angle=33); n, ar = face_normals(g.V, g.F); cen = g.V[g.F].mean(1)
    core = cen / np.linalg.norm(cen[:, :2], axis=1)[:, None] * .297; core[:, 2] = 0
    if (np.einsum('ij,ij->i', cen - core, n) * ar).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
    V = g.V[g.F]; cen = V.mean(1); r = np.hypot(V[..., 0], V[..., 1]); th = np.mod(-np.arctan2(V[..., 1], V[..., 0]), 2 * math.pi) / (2 * math.pi)
    span = th.max(1, keepdims=True) - th.min(1, keepdims=True); th = np.where((span > .5) & (th < .5), th + 1, th)
    u = th * 3; u = np.where(cen[:, 2:3] < 0, -u, u); v = np.clip((r - .2872) / (.3050 - .2872), .02, .98)
    wall = (np.abs(cen[:, 2:3]) > .0150) & (r.min(1, keepdims=True) > .2865)
    g.UV = np.stack([u, np.where(wall, v, .02)], -1); return g


def spokes(zr, zl, rf=.0292):
    """32 spokes, three-cross. zr / zl: flange planes. Returns (spokes, nipples)."""
    sp, ni = [], []
    for side, zf, ph in ((1, zr, 0.0), (-1, zl, math.pi / 16)):
        for k in range(16):
            th = k * math.pi / 8 + ph; lead = 1 if k % 2 == 0 else -1; hub = th + lead * 3 * math.pi / 8
            zz = zf + (.0014 if lead > 0 else -.0014)
            a = ring_pt(rf, zz, hub); b = ring_pt(.2856, side * .0030, th); d = (b - a) / np.linalg.norm(b - a)
            sp.append(sweep(np.array([a - d * .002, b]), .00120, 4, caps=False, up=(0, 0, 1), angle=100))
            ni.append(sweep(np.array([b - d * .0120, b + d * .003]), np.array([.0016, .0026]), 5, caps=False, up=(0, 0, 1), angle=100))
    return cat(sp), cat(ni)


def hub(prof): return lathe(prof, 22, angle=32)


def g_hub_f():
    """110 x 20 front hub: rotor side at z < 0."""
    return hub([(.0125, .0545), (.0168, .0540), (.0178, .0440), (.0322, .0425), (.0333, .0412), (.0333, .0386), (.0318, .0373), (.0200, .0310), (.0180, .0050), (.0190, -.0170), (.0225, -.0235),
                (.0320, -.0250), (.0333, -.0262), (.0333, -.0290), (.0232, -.0310), (.0225, -.0390), (.0165, -.0400), (.0165, -.0540), (.0125, -.0545)])


def g_hub_r():
    """157 x 12 rear hub: cassette body on the right."""
    return hub([(.0085, .0780), (.0150, .0775), (.0165, .0740), (.0165, .0440), (.0325, .0350), (.0338, .0338), (.0338, .0302), (.0322, .0288), (.0235, .0230), (.0203, .0100), (.0203, -.0100),
                (.0320, -.0365), (.0338, -.0380), (.0338, -.0410), (.0245, -.0440), (.0235, -.0610), (.0165, -.0622), (.0160, -.0775), (.0085, -.0780)])


def g_rotor():
    """200 mm two-piece rotor around z = 0: wavy steel ring with slots on a milled carrier."""
    a = np.linspace(0, 2 * math.pi, 64, endpoint=False); ro = .1000 - .0012 * (1 - np.cos(a * 16)); out = np.stack([ro * np.cos(a), ro * np.sin(a)], 1)
    ai = np.linspace(0, 2 * math.pi, 32, endpoint=False); ri = .0820 + .0010 * np.cos(ai * 8); inn = np.stack([ri * np.cos(ai), ri * np.sin(ai)], 1)
    holes = [inn]
    for i in range(24):                                                     # slanted slots, two rows
        t = i * 2 * math.pi / 24; r = .0882 if i % 2 else .0936; l = .0060 if i % 2 else .0046; w = .0019
        c = np.array([r * math.cos(t), r * math.sin(t)]); e = np.array([-math.sin(t + .6), math.cos(t + .6)]); n = np.array([e[1], -e[0]])
        holes.append(np.array([c + e * l + n * w * .4, c - e * l + n * w, c - e * l - n * w * .4, c + e * l - n * w]))
    return plate(out, holes, -.0009, .0009, 0.0)


def g_rotor_carrier():
    f = circ2((0, 0), .0265); parts_ = []
    for i in range(8):
        t = i * math.pi / 4; q = lambda r, d: (r * math.cos(t + d), r * math.sin(t + d)); parts_.append((cap2(q(.0245, -.38), q(.0838, .10), .0044, .0038), .006))
    o = outline(U2(f, *parts_), (-.095, -.095), (.095, .095), tol=.0007); return plate(o, [circle(.0170, 16)], -.0017, .0017, 0)


def g_rotor_bits():
    """Rivets and centre-lock ring."""
    out = [lathe([(.0036, -.0024), (.0036, .0024), (0, .0026)], 6, (.0838 * math.cos(i * math.pi / 4 + .10), .0838 * math.sin(i * math.pi / 4 + .10), 0)) for i in range(8)]
    return cat(out + [lathe([(.0225, -.0010), (.0225, -.0040), (.0205, -.0052), (.0150, -.0052)], 20)])


def cog(t, z, th, r0, back=False):
    """Sprocket with t teeth, outer face at z, thickness th, hollow inside r0."""
    rp = .0127 / (2 * math.sin(math.pi / t)); d = math.pi / t; pts = []
    for q in np.arange(t) * 2 * d: pts += [((rp - .0034), q - d * .55), ((rp + .0030), q - d * .17), ((rp + .0030), q + d * .17), ((rp - .0034), q + d * .55)]
    o = np.array([(r * math.cos(x), r * math.sin(x)) for r, x in pts]); return plate(o, [circle(r0, 16)], z - th, z, 0, back=back, angle=25)


def g_cassette():
    """10-12-14-16-18-21-24, outer cog first; the chain runs on the 18."""
    T_ = [10, 12, 14, 16, 18, 21, 24]; out = []; rp = lambda t: .0127 / (2 * math.sin(math.pi / t))
    for i, t in enumerate(T_):
        z = .0736 - i * .0039 + .0008; g = cog(t, z, .0017, max(rp(t) - .0125, .0085), back=i == 6); out.append(g.tint('#8f9296' if i % 2 else '#a7aaae'))
        if i < 6: r = max(rp(t) - .0085, .0125); out.append(lathe([(r, z - .0039), (r, z - .0012)], 16).tint('#3d3f43'))
    out.append(lathe([(.0120, .0740), (.0120, .0762), (.0105, .0772), (.0085, .0772)], 16).tint('#2e2f32')); return cat(out)


def g_axles_r():
    """12 mm rear axle ends (on the swingarm)."""
    r = cat([lathe([(.0125, .0905), (.0125, .0925), (.0112, .0940), (0, .0940)], 20), bolt((0, 0, .0935), (0, 0, 1), .0075, .0022, segs=14)])
    l = cat([lathe([(.0135, -.0905), (.0135, -.0925), (.0120, -.0945), (0, -.0945)], 20), bolt((0, 0, -.0940), (0, 0, -1), .0075, .0022, segs=14)])
    return cat([r, l]).move((*A, 0))


def at(g, c): return g.move((c[0], c[1], 0))


# ======================================================================================================================
# Fork. Built in fork space: X = w (forward of the steering axis), Y = t (up along it), Z = z.
# ======================================================================================================================
FK3 = np.array([[SF[0], SU[0], 0], [SF[1], SU[1], 0], [0, 0, 1.0]])


def fk(g): return g.xf(FK3, (*S0, 0))


def f_lowers():
    r_ = lambda t, r, w=STW: (w, t, STZ, r, r, r)
    leg = tube([r_(-.0200, .0196, .0300), r_(.0150, .0215, .0290), (STW, .0700, STZ, .0228, .0224, .021), r_(.1500, .0226), r_(.2300, .0231), r_(.2850, .0238), r_(.3120, .0254), r_(.3385, .0258)], lat=(0, 0, 1))
    clampv = cyl((.046, 0, .0562), (.046, 0, .0985), .0182, None, .0025)
    fin = prism(round_poly([(.030, -.026), (.060, -.020), (.066, .004), (.052, .060), (.030, .075), (.012, .020)], .008), .0640, .0915, .006)
    arch = tube([(.0430, .2700, .0700, .0090, .0120, .006), (.0470, .3120, .0705, .0085, .0125, .006), (.0530, .3480, .0635, .0075, .0130, .006), (.0590, .3740, .0460, .0068, .0125, .0055), (.0615, .3860, .0230, .0064, .0115, .005), (.0620, .3890, 0, .0062, .0110, .005)], lat=(1, 0, 0), n=6)
    rib = tube([(.0520, .3060, .0720, .0045, .0040, .003), (.0610, .3580, .0600, .0050, .0040, .003), (.0660, .3870, .0300, .0050, .0040, .003), (.0670, .3935, 0, .0050, .0040, .003)], lat=(1, 0, 0), n=6)
    body = union(leg, (clampv, .012), (fin, .012), (arch, .016), (rib, .006))
    # hollow back of the arch and a relief on the outer face of the dropout
    hollow = tube([(.0330, .3300, .0640, .0036, .0100, .003), (.0440, .3690, .0420, .0034, .0095, .003), (.0470, .3820, .0200, .0032, .0090, .003), (.0475, .3845, 0, .0032, .0090, .003)], lat=(1, 0, 0), n=6)
    return cut(body, (cyl((.046, 0, .0905), (.046, 0, .12), .0120, None, .001), .0015), (hollow, .003), (cyl((.046, 0, -.01), (.046, 0, .0558), .030, None, .001), .002))


@cached
def g_lowers(tris=3600, h=0.0020): return fk(sculpt(f_lowers(), (-.004, -.050, 0), (.082, .410, .108), h, tris, sym=True, quad=1.8))


def g_lowers_black():
    """Wipers, fender, foot nuts."""
    wip = lathe([(.0262, .3375), (.0268, .3385), (.0268, .3420), (.0246, .3450), (.0232, .3475), (.0212, .3485), (.0201, .3485)], 26, (STW, 0, STZ), (0, 1, 0))
    nut = lathe([(.0100, -.0205), (.0100, -.0250), (.0085, -.0265), (0, -.0265)], 12, (.030, 0, STZ), (0, 1, 0), angle=30)
    # fender: thin shell around the tyre
    th = np.radians(np.linspace(76, 116, 15)); ws = np.interp(np.linspace(0, 1, 15), [0, .12, .5, .88, 1], [.020, .037, .0425, .037, .022]); v = np.linspace(-1, 1, 9)
    def shell(dr): return np.array([[(.046 + (.3745 + dr - .0215 * abs(q) ** 2.4) * math.cos(t), (.3745 + dr - .0215 * abs(q) ** 2.4) * math.sin(t), w * q) for q in v] for t, w in zip(th, ws)])
    a, b = grid(shell(0), angle=60), grid(shell(-.0016), angle=60, flip=True)
    n, _ = face_normals(a.V, a.F)
    if n[:, 1].mean() < 0:
        for q in (a, b): q.F = q.F[:, ::-1].copy(); q.N = -q.N[:, ::-1]
    A_, B_ = shell(0), shell(-.0016); rim = lambda X: np.concatenate([X[0, :], X[1:, -1], X[-1, -2::-1], X[-2:0:-1, 0]])
    e = grid(np.stack([rim(A_), rim(B_)]), closed_v=True, angle=60, flip=False); c = np.array([.046, .37, 0]); n, _ = face_normals(e.V, e.F)
    if np.einsum('ij,ij->i', n, e.V[e.F].mean(1) - c).mean() < 0: e.F = e.F[:, ::-1].copy(); e.N = -e.N[:, ::-1]
    tie = [boxg((.0030, .0165, .0060), (.0790, .3890, z), None, .0008) for z in ()]
    return fk(cat([pair(cat([wip, nut])), a, b, e, *tie]))


def g_lowers_metal():
    r = cat([lathe([(.0115, .0890), (.0115, .0925), (.0100, .0938), (0, .0938)], 18, (.046, 0, 0)), bolt((.046, 0, .0936), (0, 0, 1), .0070, .0018, segs=12)])
    pin = [bolt((.0290, t, .0990 - .003), (0, 0, 1), .0034, .0030, segs=8) for t in ()]
    pinch = [bolt((.0630, t, STZ + z), (1, 0, 0), .0036, .0036, segs=9) for t in (-.0065, .0065) for z in (.0060,)]
    return fk(cat([r, r.mirror_z(), *pinch, *[q.mirror_z() for q in pinch]]))


def plan(f2, z0, z1, r):
    """Field: 2D shape in the (w, z) plane, extruded along t from z0 to z1 with edges rounded by r."""
    m_, h = (z0 + z1) / 2, (z1 - z0) / 2
    def f(p):
        a = f2(p[:, 0], p[:, 2]) + r; b = np.abs(p[:, 1] - m_) - h + r
        return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r
    return f


def f_crown(lower):
    c0, c1 = (.5670, .5828) if lower else (.6945, .7085)                    # centre plate
    k0, k1 = (.5560, .5828) if lower else (.6880, .7140)                    # stanchion clamps
    arm = U2(circ2((0, 0), .0300), (poly2(round_poly([(-.0180, 0), (-.0150, .026), (.0060, .062), (.0060, .080), (.0440, .080), (.0430, .056), (.0370, .030), (.0370, 0)], .006, 3)), .012))
    web = plan(arm, c0, c1, .0016)
    cl = cyl((STW, k0, STZ), (STW, k1, STZ), .0272, None, .0018)
    ear = boxf((STW - .0265, (k0 + k1) / 2, STZ + .0045), (.0065, (k1 - k0) / 2 - .0008, .0105), .0016)
    body = union(web, (cl, .007), (ear, .004))
    top = c1; pk = poly2(round_poly([(-.0010, .0330), (.0100, .0510), (.0370, .0510), (.0310, .0330)], .004, 3)); rel = plan(pk, top - .0050, top + .02, .0012)
    low = plan(poly2(round_poly([(.0020, .0350), (.0120, .0520), (.0350, .0520), (.0290, .0350)], .004, 3)), c0 - .02, c0 + .0045, .0012)
    slot = boxf((STW - .030, (k0 + k1) / 2, STZ + .0045), (.0120, .03, .0008), .0002)
    cuts = [(rel, .0012), (low, .0012), (slot, .0004)]
    if lower: cuts.append((cyl((.046, .2, -.045), (.046, .2, .045), .3705, None, .001), .003))        # relief for tyre and fender at full travel
    return cut(body, *cuts)


@cached
def g_crowns():
    lo = sculpt(f_crown(True), (-.046, .550, 0), (.064, .588, .110), .00105, 1300, sym=True, crease=24)
    up = sculpt(f_crown(False), (-.046, .684, 0), (.064, .718, .110), .00105, 1300, sym=True, crease=24)
    return fk(cat([lo, up]))


def g_crown_bolts():
    out = []
    for t in (.5625, .5765, .6945, .7078): out.append(bolt((STW - .0270, t, STZ + .0148), (0, 0, 1), .0036, .0034, segs=9))
    return fk(pair(cat(out)))


def g_stanchions():
    return fk(pair(lathe([(.0200, .110), (.0200, .7165), (.0190, .7180), (0, .7180)], 28, (STW, 0, STZ), (0, 1, 0))))


def g_fork_accent():
    """Top caps, steerer cap."""
    cap = lathe([(.0188, .7165), (.0188, .7192), (.0176, .7206), (.0125, .7206), (.0115, .7215), (.0115, .7258), (.0100, .7270), (0, .7270)], 22, (STW, 0, STZ), (0, 1, 0), angle=30)
    cap2_ = lathe([(.0188, .7165), (.0188, .7192), (.0176, .7206), (.0090, .7206), (.0085, .7250), (.0070, .7260), (0, .7260)], 22, (STW, 0, -STZ), (0, 1, 0), angle=30)
    st = lathe([(.0165, .7080), (.0165, .7108), (.0152, .7120), (0, .7120)], 24, (0, 0, 0), (0, 1, 0))
    return fk(cat([cap, cap2_, st]))


def g_bumpers():
    """Rubber frame bumpers on the stanchions."""
    b = lathe([(.0202, .6170), (.0236, .6176), (.0246, .6190), (.0246, .6350), (.0236, .6364), (.0202, .6370)], 22, (STW, 0, STZ), (0, 1, 0))
    k = boxg((.0120, .0170, .0150), (STW - .0225, .6270, STZ - .0050), None, .0020); return fk(pair(cat([b, k])))


BARW, BART = .0474, .7345                             # bar clamp in fork space


@cached
def g_stem():
    f = union(cyl((BARW, BART, -.0305), (BARW, BART, .0305), .0236, None, .0016),
              (prism([(-.004, .7090), (.060, .7090), (.064, .7180), (.052, .7300), (.030, .7330), (.016, .7230), (-.004, .7170)], -.0265, .0265, .0020), .006))
    f = cut(f, (boxf((.0560, .7400, 0), (.036, .0330, .0105), .003), .002), (boxf((.0060, .7260, 0), (.020, .0100, .0190), .003), .002),
            (boxf((BARW + .0030, BART + .010, 0), (.0007, .040, .05), .0002), .0004), (cyl((0, .70, 0), (0, .73, 0), .0185, None, .001), .001))
    return fk(sculpt(f, (-.012, .700, 0), (.078, .762, .034), .0009, 1150, sym=True, crease=24))


def g_stem_bolts():
    out = [bolt((BARW + .0222, BART + dy, sz * .0205), (1, 0, 0), .0032, .0028, segs=9) for dy in (-.0135, .0135) for sz in (-1, 1)]
    out += [bolt((.0120, .7175, sz * .0225), (0, 1, 0), .0030, .0020, segs=9) for sz in (-1, 1)]
    return fk(cat(out))


BAR = [(.4880, .6680, 0), (.4880, .6680, .0360), (.4877, .6692, .0580), (.4866, .6745, .0850), (.4846, .6812, .1130), (.4817, .6858, .1420), (.4782, .6884, .1700), (.4669, .6939, .2500), (.4550, .7000, .3350), (.4459, .7046, .4000)]


def bar_at(z):
    """Point and unit direction (towards the bar end) on the right half of the bar."""
    c = catm(BAR, 12); i = np.interp(abs(z), c[:, 2], np.arange(len(c))); k = int(min(i, len(c) - 2)); p = c[k] + (c[k + 1] - c[k]) * (i - k)
    d = c[min(k + 2, len(c) - 1)] - c[max(k - 1, 0)]; d /= np.linalg.norm(d)
    return (p, d) if z >= 0 else (p * [1, 1, -1], d * [1, 1, -1])


def g_bar():
    c = catm(BAR, 3)[:-3]; r = np.interp(c[:, 2], [.034, .100, .125], [.0175, .0122, .0111]); keep = np.r_[True, np.linalg.norm(np.diff(c, axis=0), axis=1) > .004]; c, r = c[keep], r[keep]
    c2 = np.concatenate([(c * [1, 1, -1])[:0:-1], c]); r2 = np.concatenate([r[:0:-1], r]); return sweep(c2, r2, 12, caps=False, angle=50)


GRIP0, GRIP1 = .2640, .3985


def g_grips():
    p0, _ = bar_at(GRIP0); p1, _ = bar_at(GRIP1); d = (p1 - p0) / np.linalg.norm(p1 - p0); L = np.linalg.norm(p1 - p0)
    pr = [(.0120, .0085), (.0143, .0085)]; n = 15; z0, z1 = .0100, L - .0100; w = (z1 - z0) / n
    for i in range(n): z = z0 + i * w; hi = .0163 if i % 5 else .0168; pr += [(.0143, z + w * .02), (hi, z + w * .22), (hi, z + w * .78)]
    pr += [(.0143, z1), (.0152, z1 + .0010)]
    return pair(lathe(pr, 12, p0, d, angle=32))


def g_grip_rings():
    p0, _ = bar_at(GRIP0); p1, _ = bar_at(GRIP1); d = (p1 - p0) / np.linalg.norm(p1 - p0); L = np.linalg.norm(p1 - p0)
    a = lathe([(.0112, 0), (.0166, 0), (.0174, .0008), (.0174, .0076), (.0166, .0084), (.0140, .0084)], 20, p0, d, angle=30)
    b = lathe([(.0140, L - .0095), (.0166, L - .0095), (.0174, L - .0087), (.0174, L - .0014), (.0162, L), (.0100, L + .0010), (0, L + .0010)], 20, p0, d, angle=30)
    return pair(cat([a, b]))


# brake levers: plane E = forward and down from the bar
LE = np.array([math.cos(math.radians(-33)), math.sin(math.radians(-33)), 0.0]); LN = np.array([-LE[1], LE[0], 0.0])


def lv(z, e, n=0.0): p, _ = bar_at(z); return p + LE * e + LN * n


@cached
def g_lever_body():
    a, b, r0, r1 = lv(.1880, .0275), lv(.2560, .0270), lv(.1840, .0290, -.0025), lv(.2280, .0285, -.0025); c, d = bar_at(.2300)
    f = union(cyl(a, b, .0092, .0098, .0025), (cyl(r0, r1, .0122, None, .0040), .006), (cyl(c - d * .0065, c + d * .0065, .0162, None, .0015), .006), (cyl(lv(.2440, .0290), lv(.2560, .0440), .0072, .0066, .002), .006))
    f = cut(f, (cyl(c - d * .03, c + d * .03, .0112, None, .0002), .0004))
    lo, hi = np.minimum(a, b) - .022, np.maximum(a, b) + .024; hi[0] += .02; lo[0] -= .02; lo[1] -= .012; hi[1] += .010
    return pair(sculpt(f, lo, hi, .0010, 560, crease=30))


def g_lever_blade():
    c = catm([lv(.2520, .0400), lv(.2580, .0500), lv(.2760, .0590), lv(.3020, .0610), lv(.3260, .0600), lv(.3440, .0630), lv(.3530, .0705)], 4)
    n = len(c); u = np.linspace(0, 1, n); r = np.stack([np.interp(u, [0, .2, .8, 1], [.0062, .0050, .0056, .0040]), np.interp(u, [0, .2, .8, 1], [.0040, .0024, .0026, .0030])], 1)
    a = np.linspace(0, 2 * math.pi, 8, endpoint=False) + math.pi / 8
    g = sweep(c, r * 1.08, 8, up=LN, angle=40, prof=np.stack([np.cos(a), np.sin(a)], 1)); return pair(g)


def g_lever_bits():
    p = lv(.2500, .0425); piv = lathe([(.0042, -.0085), (.0042, .0085), (.0030, .0095), (0, .0095)], 10, p, LN); c, d = bar_at(.2300)
    b = bolt(c + LN * .0145 - LE * .004, LN, .0030, .0028, segs=9); adj = lathe([(.0052, 0), (.0056, .0010), (.0056, .0055), (.0045, .0065), (0, .0065)], 10, lv(.2585, .0290), bar_at(.25)[1], angle=30)
    return pair(cat([piv, b, adj]))


@cached
def g_shifter():
    """Seven-speed trigger, right side, tucked under the bar inboard of the brake."""
    p, d = bar_at(.1640); dn = np.array([-.25, -.968, 0]); fw = np.array([.968, -.25, 0]); q = lambda z, a, b: p + d * z + dn * a + fw * b
    f = union(cyl(p - d * .0060, p + d * .0060, .0160, None, .0015), (boxf(q(.006, .0265, .004), (.0170, .0090, .0190), .0050, np.stack([fw, dn, np.cross(fw, dn)], 1)), .007), (cyl(q(-.020, .0260, .012), q(-.034, .0230, .016), .0048, .0040, .001), .004))
    f = cut(f, (cyl(p - d * .03, p + d * .03, .0112, None, .0002), .0004))
    body = sculpt(f, p + [-.032, -.048, -.044], p + [.036, .024, .034], .0011, 500, crease=30)
    def paddle(pts, w): c = catm(pts, 3); return sweep(c, np.stack([np.interp(np.linspace(0, 1, len(c)), [0, .7, 1], [.0030, w, w * .8]), np.full(len(c), .0017)], 1), 8, up=d, angle=40)
    p1 = paddle([q(.010, .0330, -.002), q(.022, .0370, -.014), q(.034, .0360, -.026), q(.042, .0320, -.034)], .0075); p2 = paddle([q(.006, .0360, .006), q(.018, .0420, .000), q(.030, .0430, -.010)], .0062)
    return cat([body, p1, p2])


# number plate, in fork space
PL_W, PL_H, PL_C = .188, .160, (.0880, .6930)


def g_plate():
    """Front face of the number plate: uv 0..1 over the whole plate, u to the reader's right."""
    pts = round_poly([(-.094, .080), (.094, .080), (.094, -.030), (.062, -.080), (-.062, -.080), (-.094, -.030)], .014, 3); q = np.linspace(-1, 1, 11)
    # columns across the width, clipped to the outline from below; every column has 5 points
    top, bot = [], []
    for z in q * .0938:
        y = []
        for a, b in zip(pts, np.roll(pts, -1, 0)):
            if (a[0] - z) * (b[0] - z) <= 0 and a[0] != b[0]: y.append(a[1] + (b[1] - a[1]) * (z - a[0]) / (b[0] - a[0]))
        top.append(max(y)); bot.append(min(y))
    g2 = np.array([[(z, b + (t - b) * v) for v in np.linspace(0, 1, 6)] for z, t, b in zip(q * .0938, top, bot)]); z, t = g2[..., 0], g2[..., 1]
    uv = np.stack([(.094 - z) / PL_W, (t + .080) / PL_H], -1); X = np.stack([PL_C[0] + .0016 - z ** 2 / (2 * .26) - np.maximum(0, -t - .02) ** 2 * 2.0, PL_C[1] + t, z], -1)
    g = grid(X, uv=uv, angle=60); n, _ = face_normals(g.V, g.F)
    if n[:, 0].mean() < 0: g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy()
    return fk(g.normals(60))


def g_plate_back():
    f = g_plate(); g = f.copy(); g.UV = None; n = g.N.copy(); nf = np.array([SF[0], SF[1], 0]) * .0018
    g.V = g.V - nf; g.F = g.F[:, ::-1].copy(); g.N = -n[:, ::-1]
    e = np.concatenate([f.F[:, [0, 1]], f.F[:, [1, 2]], f.F[:, [2, 0]]]); u, c = np.unique(np.sort(e, 1), axis=0, return_counts=True); bd = {tuple(q) for q in u[c == 1]}; b = np.array([q for q in e if tuple(sorted(q)) in bd])
    k = len(b); rim = Geo(np.concatenate([f.V[b[:, 0]], f.V[b[:, 1]], f.V[b[:, 1]] - nf, f.V[b[:, 0]] - nf]), np.concatenate([np.stack([np.arange(k) + k, np.arange(k), np.arange(k) + 3 * k], 1), np.stack([np.arange(k) + k, np.arange(k) + 3 * k, np.arange(k) + 2 * k], 1)])).normals(50)
    ties = []                                                               # zip ties around the bar
    for sg in (-1, 1):
        c = np.array([BARW, BART, sg * .046]); a = np.linspace(0, 2 * math.pi, 14, endpoint=False)
        ties.append(fk(sweep(np.stack([c[0] + .0175 + .0370 * np.cos(a), c[1] - .002 + .0205 * np.sin(a), np.full(14, c[2])], 1), np.array([[.0009, .0022]] * 14), 4, closed=True, up=(1, 0, 0), angle=30)))
    return cat([g, rim, *ties])


# ======================================================================================================================
# Chain path. bikeRig.js contains the same solver, so the static chain in the GLB and the animated one coincide.
# ======================================================================================================================
PITCH = .0127
N_RING, N_COG, N_IDLER, N_JOCKEY = 34, 18, 18, 12
rad = lambda n: n * PITCH / (2 * math.pi)
DG = A + np.array([.0060, -.0670])                    # guide (upper) jockey centre
CAGE_L, CAGE_A = .0560, math.radians(-57)             # jockey distance, cage angle at rest (from +x)
DT_ = DG + CAGE_L * np.array([math.cos(CAGE_A), math.sin(CAGE_A)])


def chain_path(circles):
    """circles: [(centre, radius, sign)] in travel order, sign +1 = clockwise. Returns segments [(kind, data, length)]."""
    n = len(circles); out_a, in_a, seg = [0] * n, [0] * n, []
    lines = []
    for i in range(n):
        (c1, r1, s1), (c2, r2, s2) = circles[i], circles[(i + 1) % n]; d = np.asarray(c2, float) - c1; D = np.linalg.norm(d)
        th = math.atan2(d[1], d[0]) + math.asin((s2 * r2 - s1 * r1) / D); rg = np.array([math.sin(th), -math.cos(th)])
        a, b = c1 - s1 * r1 * rg, c2 - s2 * r2 * rg; lines.append((a, b)); out_a[i] = math.atan2(*(a - c1)[::-1]); in_a[(i + 1) % n] = math.atan2(*(b - c2)[::-1])
    for i in range(n):                                                      # arc on i, then the line to i + 1
        c, r, s_ = circles[i]; sw = (in_a[i] - out_a[i]) * s_ % (2 * math.pi)
        seg.append(('arc', (np.asarray(c, float), r, in_a[i], -s_), sw * r)); a, b = lines[i]; seg.append(('line', (a, b), float(np.linalg.norm(b - a))))
    return seg


def path_point(seg, s_):
    L = sum(q[2] for q in seg); s_ %= L
    for kind, d, l in seg:
        if s_ <= l:
            if kind == 'line': return d[0] + (d[1] - d[0]) * (s_ / l)
            c, r, a0, sg = d; a = a0 + sg * s_ / r; return c + r * np.array([math.cos(a), math.sin(a)])
        s_ -= l
    return seg[0][1][0]


def chain_circles(da=0.0):
    return [(np.zeros(2), rad(N_RING), 1), (DG + CAGE_L * np.array([math.cos(CAGE_A + da), math.sin(CAGE_A + da)]), rad(N_JOCKEY), 1), (DG, rad(N_JOCKEY), -1), (A, rad(N_COG), 1), (P, rad(N_IDLER), 1)]


def solve_cage():
    """Cage angle that makes the chain an exact, even number of links long."""
    L = lambda da: sum(q[2] for q in chain_path(chain_circles(da))); n = int(round(L(0) / PITCH / 2)) * 2; lo, hi = -.6, .6
    f = lambda da: L(da) - n * PITCH
    if f(lo) * f(hi) > 0: raise SystemExit(f'chain cannot close: {L(lo) / PITCH} {L(hi) / PITCH}')
    for _ in range(60):
        m_ = (lo + hi) / 2
        if f(lo) * f(m_) <= 0: hi = m_
        else: lo = m_
    return (lo + hi) / 2, n


def link_geo():
    """One link along +x from roller to roller: two figure-eight plates and the roller. Odd links are scaled to .72 in z (inner plates)."""
    r, w, L = .0043, .0031, PITCH; e = np.radians([128, 172, -172, -128])            # corners of the left end, from the top down
    lf = [(r * math.cos(t), r * math.sin(t)) for t in e]; rt = [(L - x, y) for x, y in lf[::-1]]; o = np.array(lf + [(L / 2, -w)] + rt + [(L / 2, w)])   # counter-clockwise
    k = len(o); V, F = [], []; long_ = [3, 4, 8, 9]                                 # edges that get a thickness: the long sides only
    for sg in (1, -1):
        b = len(V); V += [(x, y, sg * .0034) for x, y in o] + [(x, y, sg * .0021) for x, y in o]
        f = [(b, b + i, b + i + 1) for i in range(1, k - 1)] + [t for i in long_ for t in ((b + i, b + k + i, b + k + (i + 1) % k), (b + i, b + k + (i + 1) % k, b + (i + 1) % k))]
        F += f if sg > 0 else [t[::-1] for t in f]
    g = Geo(V, F).normals(30).tint('#8c8f93'); a = np.arange(5) * 2 * math.pi / 5
    R_ = np.stack([.0039 * np.cos(a), .0039 * np.sin(a)], 1); Vr = np.concatenate([np.c_[R_, np.full(5, .0024)], np.c_[R_, np.full(5, -.0024)]])
    Fr = np.array([t for i in range(5) for t in ((i, i + 5, (i + 1) % 5 + 5), (i, (i + 1) % 5 + 5, (i + 1) % 5))]); return cat([g, Geo(Vr, Fr).normals(80).tint('#5d6064')])


def chain_static():
    da, n = solve_cage(); seg = chain_path(chain_circles(da)); base = link_geo(); out = []
    for i in range(n):
        a, b = path_point(seg, i * PITCH), path_point(seg, (i + 1) * PITCH); t = math.atan2(*(b - a)[::-1]); g = base.copy(); g.V[:, 2] *= .72 if i % 2 else 1.0
        k, m_ = math.cos(t), math.sin(t); out.append(g.xf(np.array([[k, -m_, 0], [m_, k, 0], [0, 0, 1.0]]), (a[0], a[1], ZC)))
    return out[0], cat(out[1:])


CAGE_DA, N_LINKS = solve_cage()
DT_ = DG + CAGE_L * np.array([math.cos(CAGE_A + CAGE_DA), math.sin(CAGE_A + CAGE_DA)])


# ======================================================================================================================
# Drivetrain
# ======================================================================================================================
def ring_outline(t, wide=True):
    rp = PITCH / (2 * math.sin(math.pi / t)); d = math.pi / t; pts = []
    for i in range(t):
        q = i * 2 * d; k = (.20 if i % 2 else .11) if wide else .15; e = (.0033 if i % 2 else .0030)
        pts += [((rp - .0036), q - d * .50), ((rp + e), q - d * k), ((rp + e), q + d * k), ((rp - .0036), q + d * .50)]
    return np.array([(r * math.cos(x), r * math.sin(x)) for r, x in pts])


def g_chainring():
    """34T narrow-wide, direct mount, five windows."""
    win = []
    for i in range(5):
        c = i * 2 * math.pi / 5 + .3; q = lambda r, a: (r * math.cos(c + a), r * math.sin(c + a))
        win.append(round_poly([q(.0575, -.44), q(.0600, 0), q(.0575, .44), q(.0330, .30), q(.0310, 0), q(.0330, -.30)], .006, 2))
    g = plate(ring_outline(N_RING), win, ZC - .0016, ZC + .0016, 0, angle=25); hubr = lathe([(.0285, ZC + .0010), (.0270, ZC + .0060), (.0200, ZC + .0070)], 24)
    return cat([g, hubr])


def g_idler():
    """18T pulley on the main pivot: steel teeth on an anodised body."""
    win = [circle(.0052, 8, (.0205 * math.cos(q), .0205 * math.sin(q))) for q in np.arange(6) * math.pi / 3]
    g = plate(ring_outline(N_IDLER, False), win, ZC - .0014, ZC + .0014, 0, angle=25).tint('#b3b6ba')
    hub_ = lathe([(.0148, .0500), (.0148, ZC + .0014), (.0142, ZC + .0036), (.0125, ZC + .0042)], 20).tint('#3b3d41')
    return cat([g, hub_]).move((*P, 0))


@cached
def g_crank_arm():
    """Right arm along +x. Milled look: crisp edges, long pocket, stepped bosses."""
    zc = lambda x: .0722 + .0086 * np.clip(x / .165, -.2, 1.1); ht = lambda x: .0097 - .0020 * np.clip(x / .165, 0, 1)
    o2 = U2(cap2((0, 0), (.165, 0), .0190, .0118), (circ2((0, 0), .0218), .012), (circ2((.165, 0), .0142), .010))
    def f(p):
        a = o2(p[:, 0], p[:, 1]) + .0022; b = np.abs(p[:, 2] - zc(p[:, 0])) - ht(p[:, 0]) + .0022
        return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - .0022
    pk = cap2((.0440, 0), (.1300, 0), .0108, .0062)
    def pocket(p): return np.maximum(pk(p[:, 0], p[:, 1]), (zc(p[:, 0]) + ht(p[:, 0]) - .0040) - p[:, 2])
    pk2 = cap2((.0400, 0), (.1300, 0), .0110, .0066)
    def pocket2(p): return np.maximum(pk2(p[:, 0], p[:, 1]), p[:, 2] - (zc(p[:, 0]) - ht(p[:, 0]) + .0050))
    f = cut(f, (pocket, .0016), (pocket2, .0016), (cylz((0, 0), .0130, .0785, .1, .0008), .0010), (cylz((.165, 0), .0098, .0868, .1, .0005), .0006))
    return sculpt(f, (-.024, -.024, .058), (.182, .024, .092), .00105, 1050, crease=24)


CRANK_L = np.diag([-1.0, -1.0, -1.0])


def g_crank_black():
    r = g_crank_arm(); return cat([r, r.copy().xf(CRANK_L)])


def g_crank_accent():
    c = lathe([(.0122, .0780), (.0122, .0806), (.0112, .0816), (.0062, .0816)], 22, angle=30); ring = lathe([(.0230, .0496), (.0236, .0506), (.0236, .0545), (.0230, .0555)], 26, angle=30)
    return cat([c, c.copy().xf(CRANK_L), ring, ring.copy().xf(CRANK_L)])


def g_crank_metal():
    b = bolt((0, 0, .0800), (0, 0, 1), .0066, .0012, segs=12); sp = lathe([(.0150, -.0640), (.0150, .0640)], 20); ins = lathe([(.0096, .0850), (.0096, .0874), (.0080, .0880), (.0060, .0880)], 14, (.165, 0, 0))
    return cat([b.tint(DARK), b.copy().xf(CRANK_L).tint(DARK), sp.tint(DARK), ins.tint(STEEL), ins.copy().xf(CRANK_L).tint(STEEL)])


def g_pedal():
    """Right pedal around its own centre (+-.052 in z, +-.0525 in x): thin concave platform, pins, axle."""
    o = round_poly([(-.0525, -.036), (-.0440, -.052), (.0440, -.052), (.0525, -.036), (.0525, .036), (.0440, .052), (-.0440, .052), (-.0525, .036)], .006, 1)
    w = [round_poly([(sx * .0125, -.0400), (sx * .0385, -.0400), (sx * .0440, -.0300), (sx * .0440, -.0045), (sx * .0125, -.0045)][::sx], .004, 1) for sx in (1, -1)]
    w += [round_poly([(sx * .0125, .0400), (sx * .0385, .0400), (sx * .0440, .0300), (sx * .0440, .0045), (sx * .0125, .0045)][::-sx], .004, 1) for sx in (1, -1)]
    g = plate(o, w, -.0068, .0068, .0012, angle=30); g.xf(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]]))     # (x, y, z) -> (x, z, -y)
    g.V[:, 1] *= 1 + .16 * (np.abs(g.V[:, 0]) / .0525) ** 2 - .06                  # a little concave
    g.normals(30); ax = lathe([(.0092, -.0525), (.0100, -.0505), (.0086, -.0470), (.0084, .0505), (.0066, .0525), (0, .0525)], 12, angle=35)
    return cat([g, ax])


def g_pedal_pins():
    pts = [(sx * .0470, z) for sx in (-1, 1) for z in (-.030, -.010, .010, .030)] + [(sx * .0270, z) for sx in (-1, 1) for z in (-.0462, .0462)]
    out = [lathe([(.0021, .0055), (.0018, .0116), (0, .0119)], 5, (x, 0, z), (0, sy, 0), angle=40) for x, z in pts for sy in (-1, 1)]
    out.append(lathe([(.0072, -.0630), (.0072, -.0580), (.0098, -.0578), (.0098, -.0535), (.0080, -.0520)], 10, angle=30)); return cat(out)


def g_bash_plate():
    """Chain guide on the BB: back plate, skid plate below the ring, lower and upper sliders."""
    q = lambda r, d: (r * math.cos(math.radians(d)), r * math.sin(math.radians(d)))
    back = U2(circ2((0, 0), .0335), (cap2((0, 0), q(.0790, -40), .0170, .0100), .014), (cap2((0, 0), q(.0790, -84), .0170, .0100), .014), (cap2((0, 0), q(.0780, 46), .0125, .0080), .012), (cap2((0, 0), q(.0800, -121), .0130, .0085), .012))
    return back


@cached
def g_guide():
    q = lambda r, d: (r * math.cos(math.radians(d)), r * math.sin(math.radians(d)))
    pl = plate(outline(g_bash_plate(), (-.1, -.1), (.1, .1), tol=.0003), [circle(.0245, 24)], .0470, .0502, .0006)
    arcp = [q(.0766, d) for d in range(-96, -9, 6)] + [q(.0800, -7), q(.0850, -9)] + [q(.0868, d) for d in range(-14, -96, -6)] + [q(.0850, -99)]
    skid = plate(np.array(arcp), [], .0475, .0662, .0016, res=1, angle=40); return cat([pl, skid])


def g_guide_accent():
    """Chain guides: a slotted cover plate with sliders above and below the chain, at the top and at the bottom of the ring."""
    seg = chain_path(chain_circles(CAGE_DA)); out = []
    def guide(c, d, L):
        n = np.array([-d[1], d[0]]); o = lambda x, y: c + d * x + n * y; L2 = L / 2
        face = [o(*q) for q in round_poly([(-L2, -.0088), (L2, -.0088), (L2 + .003, 0), (L2, .0088), (-L2, .0088), (-L2 - .003, 0)], .0040, 2)]; win = [o(*q) for q in round_poly([(-L2 * .55, -.0030), (L2 * .55, -.0030), (L2 * .55, .0030), (-L2 * .55, .0030)], .0028, 2)]
        out.append(plate(np.array(face), [np.array(win)], ZC + .0052, ZC + .0076, .0006))
        for sg in (1, -1):
            bar_ = [o(*q) for q in ((-L2, sg * .0088), (L2, sg * .0088), (L2 * .82, sg * .0060), (-L2 * .82, sg * .0060))][::sg]; out.append(plate(np.array(bar_), [], ZC - .0095, ZC + .0058, 0))
    a, b = seg[1][1]; d = (b - a) / np.linalg.norm(b - a); guide(a + d * .040, d, .026)          # lower run, just behind the ring
    a, b = seg[-1][1]; d = (b - a) / np.linalg.norm(b - a); guide(b - d * .012, d, .022)         # where the chain comes down to the ring
    return cat(out)


def g_guide_bolts():
    q = lambda r, d: (r * math.cos(math.radians(d)), r * math.sin(math.radians(d)), .0502)
    return cat([bolt(q(.0290, d), (0, 0, 1), .0040, .0022, segs=9) for d in (75, 195, 315)] + [bolt((*q(.0818, d)[:2], .0660), (0, 0, 1), .0036, .0018, segs=9) for d in (-24, -52, -80)])


def g_idler_guard():
    """Black arc over the idler that keeps the chain on, bolted to the pivot."""
    o = [(P[0] + r * math.cos(math.radians(d)), P[1] + r * math.sin(math.radians(d))) for r, ds in ((.0432, range(28, 137, 9)), (.0472, range(136, 27, -9))) for d in ds]
    arcg = plate(np.array(o), [], .0508, .0640, .0010); return cat([arcg])


def g_pivot_bolt():
    return cat([bolt((*P, .0616), (0, 0, 1), .0105, .0038, segs=16)])


@cached
def g_derailleur():
    """Fixed part: hanger, B-knuckle, parallelogram, clutch housing."""
    H = A + np.array([-.0060, -.0290]); h3 = lambda z: (*H, z); g3 = lambda z: (*DG, z)
    hanger = plate(outline(U2(cap2(A, H, .0125, .0095), (circ2(H, .0110), .004)), A - .06, A + .04, tol=.0003), [], .0800, .0870, .0010)
    def bar_(a, b, w, t): d = np.array(b) - a; L = np.linalg.norm(d); d = d / L; y = np.array([0, 0, 1.0]); y = y - d * (y @ d); y /= np.linalg.norm(y); return boxf((np.array(a) + b) / 2, (L / 2, w, t), .0024, np.stack([d, np.cross(y, d), y], 1))
    para = union(bar_(np.array([*(H + [.002, -.004]), .0945]), np.array([*(DG + [-.002, .004]), .0870]), .0105, .0040), (bar_(np.array([*(H + [.0, -.002]), .0850]), np.array([*(DG + [0, .002]), .0740]), .0070, .0050), .003))
    f = union(cyl(h3(.0790), h3(.0985), .0118, None, .0022), (cyl(g3(.0655), g3(.0905), .0170, None, .0030), .003), (para, .004)); lo = np.minimum(H, DG) - .024; hi = np.maximum(H, DG) + .024
    return cat([sculpt(f, (*lo, .062), (*hi, .102), .0010, 900, crease=26), hanger])


def g_derailleur_bits():
    H = A + np.array([-.0060, -.0290]); return cat([bolt((*H, .0983), (0, 0, 1), .0072, .0018, segs=12), bolt((*DG, .0903), (0, 0, 1), .0090, .0016, segs=14)])


def jockey(c):
    o = ring_outline(N_JOCKEY, False); w = [circle(.0038, 5, (.0138 * math.cos(q), .0138 * math.sin(q))) for q in np.arange(5) * 2 * math.pi / 5]
    return plate(o, w, ZC - .0014, ZC + .0014, 0, angle=25).move((*c, 0))


def g_cage():
    """Short cage with both jockey wheels, at the solved rest angle."""
    G, Tp = DG, DT_; lo, hi = np.minimum(G, Tp) - .03, np.maximum(G, Tp) + .03; mid = (G + Tp) / 2; d = (Tp - G) / CAGE_L
    f2 = U2(cap2(G, Tp, .0082, .0082), (circ2(G, .0122), .006), (circ2(Tp, .0122), .006)); hole = outline(cap2(mid - d * .010, mid + d * .010, .0042, .0042), lo, hi, tol=.0006); o = outline(f2, lo, hi, tol=.0005)
    pl = [plate(o, [hole], z0, z1, 0) for z0, z1 in ((ZC - .0060, ZC - .0046), (ZC + .0046, ZC + .0060))]
    b = [lathe([(.0060, ZC + .0058), (.0054, ZC + .0074), (0, ZC + .0074)], 9, (*c, 0), angle=30) for c in (G, Tp)]
    return cat([*[q.tint('#2f3033') for q in pl], jockey(G).tint('#1f2022'), jockey(Tp).tint('#1f2022'), *[q.tint(STEEL) for q in b]])


# ======================================================================================================================
# Saddle
# ======================================================================================================================
SAD = [  # x, top y, half width, skirt scale
    (-.2750, .4990, .0400, .45), (-.2715, .5030, .0540, .75), (-.2600, .5062, .0650, .95), (-.2400, .5064, .0672, 1.0), (-.2150, .5050, .0625, 1.0), (-.1900, .5040, .0520, 1.0),
    (-.1650, .5038, .0400, 1.0), (-.1400, .5046, .0300, .95), (-.1150, .5058, .0238, .90), (-.0900, .5068, .0210, .85), (-.0680, .5066, .0192, .80), (-.0520, .5046, .0165, .70), (-.0430, .5012, .0120, .55), (-.0395, .4965, .0060, .30)]
SEC = [(0, 0), (.16, 0), (.34, -.0004), (.56, -.0016), (.76, -.0046), (.90, -.0100), (.98, -.0175), (1.0, -.0245), (.965, -.0300), (.70, -.0290), (0, -.0260)]


def g_saddle():
    """Top uv = plan view: u along the length (tail 0, nose 1), v across, for the graphic in the 'Black' atlas (see BLK_SADDLE)."""
    st = catm(SAD, 2); x = st[:, 0]; rows = []
    for (x_, y_, w_, k_) in st:
        gr = .0026 * np.clip(min((x_ + .262) / .03, (-.075 - x_) / .03), 0, 1); half = [(w_ * a, y_ + b * k_ - (gr if i == 0 else gr * .45 if i == 1 else 0)) for i, (a, b) in enumerate(SEC)]
        rows.append([(x_, y, z) for z, y in half] + [(x_, y, -z) for z, y in half[-2:0:-1]])
    Pt = np.array(rows); g = grid(Pt, closed_v=True, angle=45); n, ar = face_normals(g.V, g.F); c = np.array([-.16, .488, 0]); cen = g.V[g.F].mean(1)
    if (np.einsum('ij,ij->i', cen - c, n) * ar).sum() < 0: g.F = g.F[:, ::-1].copy()
    ends = []
    for i, fl in ((0, 1), (-1, -1)):                                        # close tail and nose
        k = Pt.shape[1]; V = np.concatenate([Pt[i], Pt[i].mean(0)[None]]); F = np.array([(j, (j + 1) % k, k) for j in range(k)]); nn, _ = face_normals(V, F)
        if nn[:, 0].mean() * (-1 if i == 0 else 1) < 0: F = F[:, ::-1]
        ends.append(Geo(V, F))
    g = Geo(np.concatenate([g.V] + [e.V for e in ends]), np.concatenate([g.F, ends[0].F + len(g.V), ends[1].F + len(g.V) + len(ends[0].V)])).normals(48)
    X = g.V[g.F]; g.UV = np.stack([(X[..., 0] + .277) / .240, .5 + X[..., 2] / .150], -1); return g


def g_saddle_rails():
    out = []
    for sg in (-1, 1):
        c = catm([(-.0600, .4920, sg * .0060), (-.0720, .4880, sg * .0100), (-.1000, .4762, sg * .0185), (-.1250, .4715, sg * .0220), (-.2050, .4712, sg * .0225), (-.2300, .4745, sg * .0250), (-.2560, .4860, sg * .0300), (-.2640, .4900, sg * .0310)], 2)
        out.append(sweep(c, .0035, 6, caps=False))
    return cat(out)


@cached
def g_saddle_clamp():
    f = union(boxf((-.1650, .4640, 0), (.0190, .0060, .0265), .0030), (boxf((-.1650, .4750, 0), (.0150, .0034, .0262), .0020), .001), (cyl((-.1590, .4500, 0), (-.1650, .4620, 0), .0158, .0170, .002), .006))
    return cat([sculpt(f, (-.190, .444, -.030), (-.140, .482, .030), .0011, 420, crease=26), *[bolt((-.1650 + d, .4776, 0), (0, 1, 0), .0038, .0032, segs=9) for d in (-.0095, .0095)]])


# ======================================================================================================================
# Brakes, hoses, guards
# ======================================================================================================================
@cached
def g_caliper():
    """Four-piston caliper. Local: X tangential, Y outwards from the hub, Z axial, rotor plane z = 0."""
    f = union(boxf((0, .0020, 0), (.0300, .0140, .0165), .0060), (boxf((-.0330, .0060, -.0060), (.0080, .0070, .0070), .0030), .005), (boxf((.0330, .0060, -.0060), (.0080, .0070, .0070), .0030), .005),
              (cyl((.0120, .001, -.0185), (.0120, .001, .0185), .0098, None, .002), .002), (cyl((-.0120, .001, -.0185), (-.0120, .001, .0185), .0098, None, .002), .002))
    f = cut(f, (boxf((0, -.0060, 0), (.040, .0150, .0022), .0004), .0006), (boxf((0, .0160, 0), (.0150, .0060, .0100), .0020), .0010))
    return sculpt(f, (-.044, -.018, -.022), (.044, .020, .022), .0010, 560, crease=26)


def g_caliper_fins():
    return cat([boxg((.0260, .0090, .0012), (0, .0150, z), None, 0) for z in (-.0066, -.0040, -.0014, .0014, .0040, .0066)] + [bolt((x, .0128, -.0060), (0, 1, 0), .0042, .0030, segs=9) for x in (-.0350, .0350)])


def cal_xf(c, r, th, z):
    """Caliper frame -> bike: centre r from hub c at angle th."""
    e = np.array([math.cos(th), math.sin(th)]); return np.array([[e[1], e[0], 0], [-e[0], e[1], 0], [0, 0, 1.0]]), (c[0] + r * e[0], c[1] + r * e[1], z)


CAL_R = cal_xf(A, .0860, math.radians(83), -.0630)
_fd = SF * math.cos(math.radians(124)) + SU * math.sin(math.radians(124)); CAL_F = cal_xf(FA, .0860, math.atan2(_fd[1], _fd[0]), -.0405)


@cached
def g_front_mount():
    """Post mount on the left lower."""
    c = lambda w, t: (w, t); f = union(prism(round_poly([(.0300, .0340), (-.0150, .0290), (-.0300, .0540), (-.0180, .1080), (.0050, .1190), (.0300, .1180)], .008), -.0640, -.0545, .0025), (tube([(STW, .030, -STZ, .0205, .0205, .020), (STW, .120, -STZ, .0205, .0205, .020)]), .010))
    return fk(sculpt(f, (-.034, .024, -.100), (.052, .126, -.050), .0013, 360, crease=28, keep=lambda q: ~((q[:, 0] > .034) | ((q[:, 2] < -.0790)))))


HOSES = {  # cubic Bezier control points: (node of the first two, node of the last two, radius, points in bike space)
    'hose0': ('ForkUpper', 'Frame', .0027, [lv(.1840, .0265), lv(.1200, .0420), (.5080, .5560, -.0580), (.4640, .5190, -.0330)]),
    'hose1': ('ForkUpper', 'Frame', .0024, [bar_at(.1300)[0] + [.0060, -.0230, 0], bar_at(.0700)[0] + [.0420, -.0330, 0], (.5160, .5480, -.0480), (.4560, .5080, -.0330)]),
    'hose2': ('ForkUpper', 'ForkUpper', .0027, [lv(-.1840, .0265), lv(-.1100, .0560), Q(.6500, .0640, -.1160), Q(.5760, .0400, -.1100)]),
    'hose3': ('ForkUpper', 'ForkLower', .0027, [Q(.5760, .0400, -.1100), Q(.4900, .0300, -.1120), Q(.3700, .0050, -.1080), Q(.2900, .0060, -.0960)]),
}


def bez(c, n): c = [np.asarray(q, float) for q in c]; t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t * t * c[2] + t ** 3 * c[3]


def g_hoses(): return cat([sweep(bez(c, 17), r, 6, caps=False) for _, _, r, c in HOSES.values()])


def g_lower_hose():
    """Front brake hose along the left lower, and its clips."""
    M3, o = CAL_F; cal = lambda x, y, z: tuple(M3 @ np.array([x, y, z]) + o)
    c = catm([Q(.2900, .0060, -.0960), Q(.2400, .0070, -.0915), Q(.1800, .0060, -.0880), Q(.1400, .0010, -.0800), Q(.1230, -.0100, -.0640), cal(.0400, .0100, -.0100)], 4)
    clip = [fk(boxg((.0120, .0080, .0070), (.0075, t, z), None, .0015)) for t, z in ((.2850, -.0955), (.1900, -.0890))]
    cr = fk(boxg((.0100, .0100, .0090), (.0400, .5760, -.1085), None, .0015))
    return cat([sweep(c, .0027, 6, caps=False), *clip])


def g_crown_clip(): return fk(boxg((.0110, .0110, .0100), (.0395, .5755, -.1075), None, .0015))


def g_ports():
    """Rubber grommets of the internal routing."""
    out = []
    for z, at_ in ((-1, (.4640, .5190)), (-1, (.4560, .5080)), (1, (.4600, .5135))):
        out.append(lathe([(.0052, -.004), (.0052, .0016), (.0040, .0030), (.0026, .0034)], 12, (*at_, z * .0300), (.35, .25, z), angle=40))
    return cat(out)


def g_swing_lines():
    """Shift cable and rear brake hose where they leave the swingarm."""
    M3, o = CAL_R; cal = lambda x, y, z: tuple(M3 @ np.array([x, y, z]) + o); H = A + np.array([-.0060, -.0290])
    sh = catm([(-.3850, .0170, .0880), (-.4150, .0060, .0945), (-.4520, -.0010, .0990), (-.4720, -.0160, .0990), (-.4700, -.0380, .0960), (H[0] - .0060, H[1] - .0140, .0930)], 4)
    br = catm([(-.3050, .1210, -.0700), (-.3250, .1230, -.0760), (-.3600, .1160, -.0790), cal(.0420, .0100, -.0100)], 4)
    fer = lathe([(.0033, 0), (.0033, .010), (.0024, .0115)], 8, sh[-1], sh[-1] - sh[-2])
    return cat([sweep(sh, .0024, 6), sweep(br, .0027, 6), fer])


@cached
def g_dt_guard():
    """Moulded guard under the down tube and the bottom bracket."""
    fr = f_front(); d = np.array([.6585, .7526]); n = np.array([-.7526, .6585])
    reg = [d * s_ + n * o for s_, o in ((.018, -.0140), (.050, -.0140), (.330, -.0160), (.352, -.0300), (.345, -.060), (.020, -.070), (-.040, -.055), (-.030, -.022))]
    rg = prism(round_poly(reg, .010), -.08, .08, .002)
    def f(p):
        s_ = p[:, 0] * d[0] + p[:, 1] * d[1]; rib = .0010 * np.clip(np.sin(s_ * 2 * math.pi / .034) * 3, -1, 1) * (np.abs(s_ - .19) < .118)
        return smax(fr(p) - .0024 - rib, rg(p), .0012)
    return sculpt(f, (-.045, -.050, -.045), (.290, .240, .045), .0016, 800, sym=True, crease=30, keep=lambda q: chunked(fr, q) > .0004)


def g_stay_guard():
    """Rubber noise guard on top of the right chainstay: a strip with raised blocks."""
    c = catm([(-.3450, .0350, .0713), (-.3000, .0455, .0640), (-.2000, .0745, .0505), (-.1200, .1050, .0458), (-.0850, .1200, .0436)], 24); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    hh = np.interp(c[:, 0], [-.38, -.30, -.20, -.12, -.06], [.0155, .0165, .0185, .0205, .0225]); hw = np.full(len(c), .0092)
    T_ = np.gradient(c, axis=0); T_ /= np.linalg.norm(T_, axis=1)[:, None]; lat = np.array([0, 0, 1.0]) - T_ * T_[:, 2:3]; lat /= np.linalg.norm(lat, axis=1)[:, None]; up = np.cross(lat, T_); up *= np.sign(up[:, 1:2])
    at_ = lambda q: [np.array([np.interp(q, s_, X[:, i]) for i in range(3)]) for X in (c, T_, lat, up)] + [np.interp(q, s_, hh), np.interp(q, s_, hw)]
    sec = [(1.02, -.10), (1.04, .45), (.80, .93), (.42, 1.085), (-.42, 1.085), (-.80, .93), (-1.04, .45), (-1.02, -.10)]; rows = []
    for q in np.linspace(0, s_[-1], 14):
        o, t, l, u, h_, w_ = at_(q); rows.append([o + l * a * (w_ + .0004) + u * b * (h_ + .0004) for a, b in sec])
    g = grid(np.array(rows), angle=50); n, _ = face_normals(g.V, g.F); cc = np.interp(g.V[g.F].mean(1)[:, 0], c[:, 0], np.arange(len(c))).astype(int)
    if np.einsum('ij,ij->i', n, up[cc]).mean() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
    V, F = [], []; m = 11
    for i in range(m):                                                      # blocks
        o, t, l, u, h_, w_ = at_(s_[-1] * (.05 + .90 * i / (m - 1))); k = len(V)
        for lv_, dl, dw in ((h_ + .0052, .0052, .0058), (h_ + .0006, .0070, .0076)): V += [o + u * lv_ + t * a * dl + l * b * dw for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        F += [t_ for a, b, c_, d in [(0, 1, 2, 3)] + [(j, j + 4, (j + 1) % 4 + 4, (j + 1) % 4) for j in range(4)] for t_ in ((k + a, k + b, k + c_), (k + a, k + c_, k + d))]
    V, F = np.array(V), np.array(F); n, _ = face_normals(V, F); fl = np.einsum('ij,ij->i', n, V[F].mean(1) - np.repeat(V.reshape(-1, 8, 3).mean(1), 10, 0)) < 0; F[fl] = F[fl][:, ::-1]
    return cat([g, Geo(V, F).normals(15)])


# ======================================================================================================================
# Assembly: every piece is (node, material, Geo). Nodes: name -> (parent, origin)
# ======================================================================================================================
NODES = {
    'Bike': (None, (0, 0, 0)),
    'Frame': ('Bike', (0, 0, 0)),
    'Swingarm': ('Bike', (*P, 0)),
    'Rocker': ('Bike', (*R, 0)),
    'Link': ('Bike', (*T, 0)),
    'ShockBody': ('Bike', (*U, 0)),
    'ShockShaft': ('Bike', (*M, 0)),
    'RearAxle': ('Swingarm', (*A, 0)),
    'RearWheel': ('RearAxle', (*A, 0)),
    'Cassette': ('RearAxle', (*A, 0)),
    'DerCage': ('Swingarm', (*DG, 0)),
    'Idler': ('Bike', (*P, 0)),
    'Crank': ('Bike', (0, 0, 0)),
    'PedalR': ('Crank', (.165, 0, .150)),
    'PedalL': ('Crank', (-.165, 0, -.150)),
    'Chain': ('Bike', (0, 0, 0)),
    'ChainLink': ('Bike', (0, 0, 0)),
    'Hoses': ('Bike', (0, 0, 0)),
    'Steer': ('Bike', (*Q(.7045)[:2], 0)),
    'ForkUpper': ('Steer', (*Q(.7045)[:2], 0)),
    'ForkLower': ('Steer', (*FA, 0)),
    'FrontWheel': ('ForkLower', (*FA, 0)),
    'ShockSpring': ('ShockBody', (*(U + SH_D * SPRING0), 0), math.atan2(-SH_D[1], -SH_D[0]) - math.pi / 2),       # local +Y points up the shock
}
MATS = {                                              # name: (base colour, roughness, metalness)
    'PAINT_Frame': ('#ffffff', .30, 0.0),
    'PAINT_Fork': ('#ffffff', .32, 0.0),
    'PAINT_Rim': ('#ffffff', .42, 0.0),
    'PAINT_Accent': ('#ffffff', .30, 0.85),
    'PAINT_Spring': ('#ffffff', .34, 0.0),
    'Metal': ('#ffffff', .30, 1.0),
    'Black': ('#ffffff', .50, 0.0),
    'Rubber': ('#ffffff', .82, 0.0),
    'Gold': ('#e2a94f', .16, 1.0),
    'Plate': ('#f2f2ee', .45, 0.0),
}
PARTS = {}


def part(name):
    def d(fn): PARTS[name] = fn; return fn
    return d


@part('frame')
def p_frame():
    yield 'Frame', 'PAINT_Frame', g_front()
    yield 'Frame', 'Metal', g_frame_metal()
    yield 'Frame', 'PAINT_Accent', g_frame_accent()
    yield 'Frame', 'Black', cat([g_frame_black(), g_shock_mount()]).tint(BLK)


@part('swingarm')
def p_swing(): yield 'Swingarm', 'PAINT_Frame', g_swing()


@part('linkage')
def p_linkage():
    yield 'Rocker', 'PAINT_Accent', g_rocker()
    yield 'Rocker', 'Metal', g_rocker_bolts()
    yield 'Link', 'Black', g_dogbone().tint(BLK)
    yield 'Link', 'Metal', g_link_bolts()


@part('shock')
def p_shock():
    yield 'ShockBody', 'Black', cat([g_shock_head(), g_shock_dark()]).tint(BLK)
    yield 'ShockBody', 'PAINT_Accent', g_shock_accent()
    yield 'ShockSpring', 'PAINT_Spring', g_spring()
    yield 'ShockShaft', 'Metal', g_shaft()
    yield 'ShockShaft', 'Rubber', g_bumper().tint('#e8b21c')


def wheel(node, c, hubg, zr, zl, rot_z):
    sp, ni = spokes(zr, zl)
    yield node, 'Rubber', at(cat([g_casing(), g_knobs().tint(RUBBER)]), c)
    yield node, 'PAINT_Rim', at(g_rim(), c)
    yield node, 'PAINT_Accent', at(hubg, c)
    yield node, 'Metal', at(cat([sp.tint('#54565a'), ni.tint(ALU), g_rotor().move((0, 0, rot_z)).tint('#a9abad'), g_rotor_carrier().move((0, 0, rot_z)).tint('#1c1d20'), g_rotor_bits().move((0, 0, rot_z)).tint('#8d9094')]), c)


@part('wheels')
def p_wheels():
    yield from wheel('RearWheel', A, g_hub_r(), .0320, -.0394, -.0630)
    yield from wheel('FrontWheel', FA, g_hub_f(), .0400, -.0275, -.0405)
    yield 'Cassette', 'Metal', at(g_cassette(), A)
    yield 'Swingarm', 'Metal', g_axles_r().tint(DARK)


@part('drivetrain')
def p_drive():
    yield 'Crank', 'Black', g_crank_black().tint(BLK)
    yield 'Crank', 'Metal', cat([g_chainring().tint('#3a3c40'), g_crank_metal()])
    yield 'Crank', 'PAINT_Accent', g_crank_accent()
    pd = g_pedal().tint('#26272a'); pin = g_pedal_pins().tint('#9a9da1'); r = cat([pd, pin]); l = r.copy().xf(np.diag([1, 1, -1.0]))
    yield 'PedalR', 'Metal', r.move((.165, 0, .150))
    yield 'PedalL', 'Metal', l.move((-.165, 0, -.150))
    yield 'Idler', 'Metal', g_idler()
    first, rest = chain_static()
    yield 'ChainLink', 'Metal', first
    yield 'Chain', 'Metal', rest
    yield 'Frame', 'Black', cat([g_guide(), g_idler_guard()]).tint(BLK)
    yield 'Frame', 'PAINT_Accent', g_guide_accent()
    yield 'Frame', 'Metal', cat([g_guide_bolts(), g_pivot_bolt()])
    yield 'Swingarm', 'Black', g_derailleur().tint(BLK)
    yield 'Swingarm', 'Metal', g_derailleur_bits()
    yield 'DerCage', 'Metal', g_cage()


@part('saddle')
def p_saddle():
    yield 'Frame', 'Black', cat([g_saddle(), g_saddle_clamp()]).tint(BLK)
    yield 'Frame', 'Metal', g_saddle_rails().tint(TI)


@part('brakes')
def p_brakes():
    cal, fin = g_caliper().tint(BLK), g_caliper_fins().tint(ALU)
    yield 'Swingarm', 'Black', cal.copy().xf(*CAL_R)
    yield 'Swingarm', 'Metal', fin.copy().xf(*CAL_R)
    yield 'ForkLower', 'Black', cal.copy().xf(*CAL_F)
    yield 'ForkLower', 'Metal', fin.copy().xf(*CAL_F)
    yield 'ForkLower', 'PAINT_Fork', g_front_mount()
    yield 'ForkLower', 'Black', g_lower_hose().tint('#1f2022')
    yield 'ForkUpper', 'Black', g_crown_clip().tint(BLK)
    yield 'Swingarm', 'Black', g_swing_lines().tint('#1f2022')
    yield 'Hoses', 'Black', g_hoses().tint('#1f2022')


@part('guards')
def p_guards():
    yield 'Frame', 'Rubber', cat([g_dt_guard(), g_ports()]).tint('#2e2f31')
    yield 'Swingarm', 'Rubber', g_stay_guard().tint('#2e2f31')


@part('fork')
def p_fork():
    yield 'ForkLower', 'PAINT_Fork', g_lowers()
    yield 'ForkLower', 'Black', g_lowers_black().tint(BLK)
    yield 'ForkLower', 'Metal', g_lowers_metal().tint(DARK)
    yield 'ForkUpper', 'Black', cat([g_crowns(), g_bumpers()]).tint(BLK)
    yield 'ForkUpper', 'Gold', g_stanchions()
    yield 'ForkUpper', 'Metal', g_crown_bolts()
    yield 'ForkUpper', 'PAINT_Accent', g_fork_accent()


@part('cockpit')
def p_cockpit():
    yield 'ForkUpper', 'Black', cat([g_stem(), g_bar(), g_lever_body(), g_shifter()]).tint(BLK)
    yield 'ForkUpper', 'Rubber', g_grips().tint('#2a2b2c')
    yield 'ForkUpper', 'PAINT_Accent', cat([g_grip_rings(), g_lever_bits()])
    yield 'ForkUpper', 'Metal', cat([g_stem_bolts(), g_lever_blade().tint('#3c3d41')])
    yield 'ForkUpper', 'Plate', g_plate()
    yield 'ForkUpper', 'Black', g_plate_back().tint(BLK)


def assemble(names):
    bucket = {}
    for n in names:
        for node, mat_, g in PARTS[n](): bucket.setdefault((node, mat_), []).append(g)
    return {k: cat(v) for k, v in bucket.items()}


def to_blender(bucket):
    B3 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])                      # game -> Blender axes
    objs = {}
    for name, nd in NODES.items():
        parent, o, rot = (*nd, 0.0)[:3]; k_, n_ = math.cos(rot), math.sin(rot); L3 = np.array([[k_, -n_, 0], [n_, k_, 0], [0, 0, 1.0]])     # local -> bike
        prims = [(m, g) for (n, m), g in bucket.items() if n == name]
        prims.sort(key=lambda q: list(MATS).index(q[0]))
        if prims:
            Vs, Fs, Ns, Us, Cs, mi, off = [], [], [], [], [], [], 0
            for i, (m, g) in enumerate(prims):
                Vs.append((g.V - np.array(o)) @ L3); Fs.append(g.F + off); off += len(g.V); Ns.append(g.N @ L3)
                Us.append(g.UV if g.UV is not None else np.zeros((len(g.F), 3, 2)))
                Cs.append((g.C if g.C is not None else np.ones((len(g.V), 3)))[g.F] if g.C is None or g.C.ndim == 2 else g.C)
                mi.append(np.full(len(g.F), i, np.int32))
            V, F, N = np.concatenate(Vs) @ B3.T, np.concatenate(Fs), np.concatenate(Ns) @ B3.T
            me = make_mesh(name, V, F)
            for m, _ in prims:
                c, r, k = MATS[m]; me.materials.append(bpy.data.materials.get(m) or bkit.mat(m, c, r, k))
            me.polygons.foreach_set('material_index', np.concatenate(mi)); me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
            if any(g.UV is not None for _, g in prims):
                me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.concatenate(Us).astype(np.float32).ravel())
            col = np.concatenate(Cs).reshape(-1, 3); lay = me.color_attributes.new(name='Color', type='BYTE_COLOR', domain='CORNER')
            lay.data.foreach_set('color', np.concatenate([col, np.ones((len(col), 1))], 1).astype(np.float32).ravel())
            me.color_attributes.active_color = lay
            me.normals_split_custom_set(N.reshape(-1, 3).tolist())
            ob = bpy.data.objects.new(name, me)
        else:
            ob = bpy.data.objects.new(name, None)
        bpy.context.collection.objects.link(ob)
        po = np.array(NODES[parent][1]) if parent else np.zeros(3)
        ob.location = tuple(B3 @ (np.array(o, float) - po)); objs[name] = ob
        if rot: ob.rotation_euler = (0, -rot, 0)                                 # game +z is Blender -y
        if parent: ob.parent = objs[parent]
    return objs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default=','.join(PARTS)); ap.add_argument('--out', default='assets/models/bike_dh.glb')
    ap.add_argument('--warm', type=float, default=0); ap.add_argument('--quad', nargs=3); a = ap.parse_args()
    bkit.reset()
    if a.quad:                                                              # child process of quadflow()
        with np.load(a.quad[0]) as z: r = quadflow_here(z['V'], z['F'], int(a.quad[2]))
        if r: np.savez(a.quad[1], V=r[0], F=r[1])
        return
    if a.warm: DEADLINE[0] = a.warm
    try: bucket = assemble(a.parts.split(','))
    except OutOfTime as e: log('cache not complete yet, next:', e); return
    if a.warm: log('cache warm'); return
    n = {k: g.tris for k, g in bucket.items()}
    objs = to_blender(bucket)
    bkit.export_glb(a.out, [objs['Bike']], quality=90)
    for k in sorted(n): print('   ', k, n[k])
    log('total', sum(n.values()), 'tris,', len(n), 'draw calls')


if __name__ == '__main__': main()
