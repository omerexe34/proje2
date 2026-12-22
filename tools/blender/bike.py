"""The hero downhill bike -> assets/models/bike_dh.glb

    PY=/tmp/claude-0/s/937855865124/scratchpad/venv/bin/python
    $PY tools/blender/bike.py                 # everything (1 to 4 min from scratch, about 25 s when the part cache is warm)
    $PY tools/blender/bike.py --parts frame,swingarm --out tmp/bike/x.glb     # only some parts, for previews
    $PY tools/blender/bike.py --warm 50       # fill the part cache for at most ~50 s, then stop (repeat until "cache warm")

The cold build is split into cached steps; each --warm call works until the time is up, so no single command has to run long.
Cache: $BIKE_CACHE (default <system temp>/dh_bike_cache), keyed by the source of every function and constant a step uses.

How it works
  Shapes    Filleted parts (frame, swingarm, crowns, lowers, cranks, levers ...) are signed distance fields with smooth
            blends: marching cubes -> QuadriFlow / decimation -> projected back onto the field, which also gives the exact
            normals, so a light mesh shades like the dense one. Turned, milled and swept parts are built directly.
  Axes      Game axes throughout: x forward, y up, z to the rider's right (towards the camera), origin = bottom bracket.
  Finish    finish() drops faces that nothing can see in any pose and bakes ambient occlusion into the vertex colours.
  Livery    PAINT_* textures are masks, not colours: red, green and blue pick colour 2, 3 and 4 of the scheme, black colour 1
            (src/render/paint.js). frame_paint() draws the frame artwork at the true position of each texel, so stripes run
            across tubes and junctions without a break. The bike carries no words and no names, only graphics (slashes, speed
            lines, ticks) and, small, the bolt mark BOLT; the race number is drawn by the rig.
  Export    write_glb() writes the file itself: one mesh per moving node and material, the chain as GPU instances, WebP
            textures. Node Bike carries extras.rig (pivots, spring, chain path, hoses) for src/render/bikeRig.js.
"""
import os, sys, math, time, hashlib, inspect, tempfile, argparse, subprocess
import numpy as np
from skimage import measure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh
import bkit

ROOT = bkit.ROOT
CACHE = os.environ.get('BIKE_CACHE', os.path.join(tempfile.gettempdir(), 'dh_bike_cache'))
T0 = time.time()

# ======================================================================================================================
# Hard points (contract section 4) and suspension layout. bikeRig.js reads the moving ones back from the node origins.
# ======================================================================================================================
A = np.array([-0.440, 0.010])                       # rear axle
FA = np.array([0.815, 0.010])                       # front axle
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
STZ, STW = 0.078, 0.028                             # stanchion centres: +-z, w
T_HT0, T_HT1 = 0.587, 0.690                         # head tube from / to

# ======================================================================================================================
# Geometry container (triangles, game axes)
# ======================================================================================================================


class Geo:
    """V (n,3); F (m,3); N corner normals (m,3,3) or None; UV corner uvs (m,3,2) or None; C vertex tint (n,3), linear;
    keep (m,) True for faces that drop_hidden() must not touch."""

    def __init__(s, V, F, N=None, UV=None, C=None, keep=None):
        s.V = np.asarray(V, float).reshape(-1, 3); s.F = np.asarray(F, int).reshape(-1, 3)
        s.N, s.UV, s.C, s.keep = N, UV, C, keep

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
    uv = any(g.UV is not None for g in gs); col = any(g.C is not None for g in gs); kp = any(g.keep is not None for g in gs)
    return Geo(np.concatenate([g.V for g in gs]), np.concatenate([g.F + o for g, o in zip(gs, off)]),
               np.concatenate([g.N for g in gs]),
               np.concatenate([g.UV if g.UV is not None else np.full((len(g.F), 3, 2), np.nan) for g in gs]) if uv else None,
               np.concatenate([g.C if g.C is not None else np.ones((len(g.V), 3)) for g in gs]) if col else None,
               np.concatenate([g.keep if g.keep is not None else np.zeros(len(g.F), bool) for g in gs]) if kp else None)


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


def annulus(outer, inner, z=0.0):
    """Flat ring between two counter-clockwise polygons of any point counts, facing +z."""
    o, i = np.asarray(outer, float), np.asarray(inner, float); a = lambda p: np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * math.pi)
    o, i = o[np.argsort(a(o))], i[np.argsort(a(i))]; ao, ai = np.r_[a(o), a(o)[0] + 2 * math.pi], np.r_[a(i), a(i)[0] + 2 * math.pi]
    n, m = len(o), len(i); F, x, y = [], 0, 0
    while x < n or y < m:
        if y >= m or (x < n and ao[x + 1] <= ai[y + 1]): F.append((x % n, (x + 1) % n, n + y % m)); x += 1
        else: F.append((x % n, n + (y + 1) % m, n + y % m)); y += 1
    V = np.concatenate([o, i]); return Geo(np.c_[V, np.full(len(V), z)], F).normals(30)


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


STEEL, DARK, TI, ALU, BLK = '#b4b6b9', '#55585d', '#a59d92', '#c4c8cc', '#212225'


def bolt(at, d, r=0.004, h=0.003, hexr=None, segs=10, tint=DARK, washer=0.0, sock=True):
    """Socket-head cap screw: head standing h above `at` along d, with a dark hexagon socket (8 x segs + 24 triangles or less)."""
    pr = [(washer, 0), (washer, 0.0008), (r, 0.0008)] if washer else [(r, -0.0008)]
    pr += [(r, h - r * 0.22), (r - r * 0.22, h)]
    if not sock: pr.append((0, h))
    g = lathe(pr, segs, at, d, angle=30).tint(tint)
    if not sock: return g
    q = (hexr or r * 0.55); B = basis(d); at = np.asarray(at, float); dp = min(r * 0.6, h * 0.8)
    a = np.linspace(0, 2 * math.pi, 6, endpoint=False); hx = np.stack([q * np.cos(a), q * np.sin(a)], 1)
    b = np.linspace(0, 2 * math.pi, segs, endpoint=False); cap = annulus(np.stack([r * .78 * np.cos(b), r * .78 * np.sin(b)], 1), hx, h).xf(B, at).tint(tint)
    V = np.concatenate([np.c_[hx, np.full(6, h)], np.c_[hx, np.full(6, h - dp)]])
    F = [t for i in range(6) for t in ((i, i + 6, (i + 1) % 6 + 6), (i, (i + 1) % 6 + 6, (i + 1) % 6))]; F = [t[::-1] for t in F] + [(6, 6 + i, 7 + i) for i in range(1, 5)]
    w = Geo(V, F).normals(20).xf(B, at).tint(tuple(0.35 * c for c in bkit.lin(tint)))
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


def ext2(f2, z0, z1, r=0.0015):
    """2D field extruded along z with rounded edges."""
    zm, hz = (z0 + z1) / 2, (z1 - z0) / 2
    def f(p):
        a = f2(p[:, 0], p[:, 1]) + r; b = np.abs(p[:, 2] - zm) - hz + r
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


def raysurf(f, c, d, far=.075):
    """Distance from points c (inside) along unit directions d to where they leave the field f."""
    c, d = np.asarray(c, float).reshape(-1, 3), np.asarray(d, float).reshape(-1, 3); ts = np.linspace(0, far, 60); hi = np.full(len(c), far); lo = np.zeros(len(c)); done = np.zeros(len(c), bool)
    for a, b in zip(ts[:-1], ts[1:]):
        out = (chunked(f, c + d * b) > 0) & ~done; lo[out] = a; hi[out] = b; done |= out
        if done.all(): break
    for _ in range(12):
        m_ = (lo + hi) / 2; ins = chunked(f, c + d * m_[:, None]) < 0; lo = np.where(ins, m_, lo); hi = np.where(ins, hi, m_)
    return (lo + hi) / 2


def shell(f, C, D, L, off, cols=(0, 25, 41, 57), angle=28, patch=None):
    """Moulded cover on a field: row i has centre C[i], middle direction D[i], lateral axis L[i] and half angle off[i][0] (rad);
    off[i][1] is its thickness. cols: where the profile needs vertices (degrees). Edges sink into the surface. patch: atlas patch for the
    whole cover, u along the rows, v across."""
    X = []; k0 = np.radians(cols)
    for c, d, l, (lim, th) in zip(C, D, L, off):
        a = np.r_[k0 * min(1, lim * .86 / k0[-1]), lim * .95, lim]; a = np.r_[-a[:0:-1], a]; dr = np.cos(a)[:, None] * d + np.sin(a)[:, None] * l
        e = np.zeros(len(a), bool); e[[0, -1]] = True; X.append((c, dr, np.where(e, min(th, -.0012), th)))
    n_ = len(X[0][1]); k = raysurf(f, np.repeat(np.array([x[0] for x in X]), n_, 0), np.concatenate([x[1] for x in X])).reshape(-1, n_)
    P_ = np.array([c + dr * (q + t)[:, None] for (c, dr, t), q in zip(X, k)]); uv = None
    if patch:                                                               # true lengths along both directions, scaled to the patch
        w, h = PATCH[patch][:2]; m = n_ // 2; s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_[:, m], axis=0), axis=1))]; v = np.concatenate([np.zeros((len(P_), 1)), np.cumsum(np.linalg.norm(np.diff(P_, axis=1), axis=2), 1)], 1); v -= v[:, m:m + 1]
        uv = atlas_uv(patch, np.clip(np.repeat(s_[:, None], n_, 1) / w, 0, 1), np.clip(.5 + v / h, 0, 1))
    g = grid(P_, angle=angle, uv=uv); n, ar = face_normals(g.V, g.F); m = np.repeat(np.asarray(C, float), n_, 0)[g.F].mean(1)
    if (np.einsum('ij,ij->i', n, g.V[g.F].mean(1) - m) * ar).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]; g.UV = None if g.UV is None else g.UV[:, ::-1].copy()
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


# tube control rows: x, y, z, half height, half width, corner radius
DT_ROWS = [(0.5035, 0.5455, 0, .0410, .0240, .015), (0.4320, 0.4840, 0, .0370, .0260, .015), (0.3000, 0.3350, 0, .0340, .0290, .0145),
           (0.1600, 0.1750, 0, .0355, .0315, .0150), (0.0650, 0.0640, 0, .0385, .0345, .0160), (0.0060, 0.0020, 0, .0320, .0360, .0140)]
TT_ROWS = [(0.4820, 0.5865, 0, .0280, .0235, .012), (0.3600, 0.5290, 0, .0210, .0215, .0105), (0.1500, 0.4390, 0, .0176, .0205, .0095),
           (-0.0200, 0.3740, 0, .0172, .0192, .0095), (-0.1080, 0.3445, 0, .0172, .0182, .0095)]
ST_ROWS = [(-0.1315, 0.3960, 0, .0186, .0186, .0185), (-0.1000, 0.3342, 0, .0190, .0192, .0186), (-0.0600, 0.2557, 0, .0205, .0225, .0125),
           (-0.0200, 0.1772, 0, .0230, .0262, .0125), (0.0250, 0.0889, 0, .0240, .0285, .0125), (0.0480, 0.0437, 0, .0200, .0300, .0125)]
HT_ROWS = [(T_HT0, .0292), (.603, .0284), (.630, .0262), (.662, .0256), (.680, .0268), (T_HT1, .0272)]


def f_front():
    dt, tt, st = tube(DT_ROWS), tube(TT_ROWS), tube(ST_ROWS)
    ht = tube([(*Q(t)[:2], 0, r, r, r) for t, r in HT_ROWS])
    gus = tube([(0.4700, 0.5560, 0, .0240, .0150, .008), (0.4150, 0.5160, 0, .0240, .0135, .008), (0.3680, 0.4800, 0, .0180, .0105, .008)])
    low = prism(round_poly([(-0.032, 0.160), (-0.034, 0.070), (-0.026, 0.006), (0.030, -0.018), (0.080, 0.050), (0.028, 0.120)], .010), -.0265, .0265, .009)
    bb = cylz((0, 0), .0272, -.0415, .0415, .0025)
    pb = cylz(P, .0272, -.0300, .0300, .0020)
    rb = cylz(R, .0180, -.0272, .0272, .0020)
    body = union(dt, (st, .026), (tt, .026), (low, .020), (ht, .016), (gus, .026), (bb, .016), (pb, .014), (rb, .012))
    a, b = M + SHOCK_D * 0.020, U + SHOCK_D * 0.03
    tunnel = cyl((*a, 0), (*b, 0), .0335, None, .010)                       # room for the coil: scoops seat tube and down tube
    return cut(body, (tunnel, .010), (cylz(M, .0215, -.0140, .0140, .004), .006))


@cached
def g_front(tris=5400, h=0.0019):
    return sculpt(f_front(), (-0.160, -0.045, -0.050), (0.545, 0.640, 0.050), h, tris, sym=True, quad=1.8)


# ======================================================================================================================
# Swingarm: one piece, asymmetric. Right: dropped chainstay under the chain. Left: straight stay, brake mount.
# The front struts follow the tyre at r = 0.386 so the yoke between them clears it; everything beside the tyre keeps |z| > 0.0365.
# ======================================================================================================================
def arc(th, r=0.386): a = math.radians(th); return A[0] + r * math.cos(a), A[1] + r * math.sin(a)


CS_R = [(-0.0150, 0.1500, .0394, .0235, .0069, .006), (-0.0600, 0.1310, .0422, .0225, .0082, .007), (-0.1200, 0.1050, .0458, .0205, .0090, .007),
        (-0.2000, 0.0745, .0505, .0185, .0095, .0075), (-0.3000, 0.0455, .0640, .0165, .0095, .0075), (-0.3800, 0.0230, .0790, .0155, .0085, .007), (-0.4380, 0.0105, .0850, .0165, .0070, .006)]
CS_L = [(-0.0150, 0.1500, .0394, .0245, .0069, .006), (-0.0600, 0.1345, .0422, .0240, .0082, .007), (-0.1200, 0.1125, .0458, .0225, .0090, .007),
        (-0.2000, 0.0845, .0510, .0205, .0095, .0075), (-0.2900, 0.0545, .0680, .0180, .0085, .007), (-0.3500, 0.0350, .0795, .0165, .0080, .0065), (-0.4380, 0.0105, .0850, .0165, .0070, .006)]
SS_ROWS = [(*T, .0420, .0125, .0047, .0045), (-0.1650, 0.2235, .0434, .0125, .0066, .006), (-0.2150, 0.1860, .0475, .0120, .0080, .0065),
           (-0.2750, 0.1420, .0580, .0118, .0080, .0065), (-0.3350, 0.0960, .0720, .0118, .0080, .0065), (-0.3850, 0.0535, .0815, .0125, .0075, .006), (-0.4380, 0.0105, .0850, .0150, .0070, .006)]


def on_stay(rows, x):
    """Centre line of a stay (rows x, y, z, ...) at x -> x, y."""
    c = catm(rows, 10); c = c[np.argsort(c[:, 0])]; return np.array([x, np.interp(x, c[:, 0], c[:, 1])])


DROP_Z = .0936                                        # outer face of the dropout plates


@cached
def g_dropouts():
    """Milled dropout plate on the outside of either side: carries the axle and ties the ends of both stays together."""
    out = []
    for sg, cs in ((1, CS_R), (-1, CS_L)):
        a, b = on_stay(cs, -.3960), on_stay(SS_ROWS, -.4030); f = U2(circ2(A, .0208), (cap2(A, a, .0150, .0088), .012), (cap2(A, b, .0150, .0086), .012)); lo, hi = A - .03, A + .07
        g = plate(outline(f, lo, hi, tol=.00022), [], .0850, DROP_Z, .0013, back=False); out.append(g if sg > 0 else g.mirror_z())
    return cat(out)


def g_dropout_bolts():
    out = []
    for sg, cs in ((1, CS_R), (-1, CS_L)):
        for p in (on_stay(cs, -.3985), on_stay(SS_ROWS, -.4052)): out.append(bolt((*p, sg * DROP_Z), (0, 0, sg), .0042, .0016, segs=10))
    return cat(out)


def g_bracket_bolts():
    q = lambda x, y: tuple((CAL_R[0] @ np.array([x, y, 0]) + CAL_R[1])[:2]); c = lambda th, r: (A[0] + r * math.cos(math.radians(th)), A[1] + r * math.sin(math.radians(th)))
    return cat([bolt((*p, -.0858), (0, 0, -1), r, .0024, segs=12, tint='#a5a9ae') for p, r in [(c(84, .0270), .0050)]])


@cached
def g_brake_bracket():
    """Post mount of the rear caliper on the left: a slim milled strut from the dropout to the rear post; the front post stands on the seatstay. A turned foot under either."""
    q = lambda x, y: tuple((CAL_R[0] @ np.array([x, y, 0]) + CAL_R[1])[:2]); c = lambda th, r: (A[0] + r * math.cos(math.radians(th)), A[1] + r * math.sin(math.radians(th))); lo, hi = A - .04, A + .14
    f = U2(cap2(q(-.0350, -.0100), q(-.0315, -.0200), .0078, .0074), (cap2(q(-.0315, -.0200), c(84, .0270), .0074, .0104), .010), (cap2(c(84, .0270), c(58, .0330), .0100, .0070), .010)); g = plate(outline(f, lo, hi, tol=.00025), [], -.0862, -.0772, .0013)
    B = np.stack([[*CAL_R[0][:2, 0], 0], [0, 0, 1], [*CAL_R[0][:2, 1], 0]], 1)
    feet = cat([lathe([(.0082, -.0255 if x > 0 else -.0225), (.0082, -.0044), (.0074, -.0036), (0, -.0036)], 14, (*q(x, 0), -.0695), B[:, 2], angle=30) for x in (.0365, -.0365)])
    feet.V[:, 2] = np.minimum(feet.V[:, 2], -.0652); return cat([g, feet])        # flat towards the disc: a good millimetre of air


def f_swing_side(right):
    s = 1.0 if right else -1.0; cs = CS_R if right else CS_L; ss = SS_ROWS
    br = [(*arc(15.5), .0425, .0110, .0075, .006), (*arc(22), .0428, .0095, .0070, .006), (*arc(30), .0428, .0090, .0065, .006), (*arc(36.6), .0420, .0105, .0047, .0045)]
    z = lambda rows: [(x, y, s * zz, hn, hw, r) for x, y, zz, hn, hw, r in rows]
    zz = lambda a, b: sorted((s * a, s * b))
    return union(tube(z(cs)), (tube(z(ss)), .014), (tube(z(br)), .014), (cylz(P, .0262, *zz(.0325, .0480), .0020), .012), (cylz(T, .0125, *zz(.0375, .0482), .0015), .006), (cylz(A, .0190, *zz(.0790, .0900), .0020), .014))


def f_swing():
    yoke = tube([(*arc(20.5, .3875), z, hn, hw, .008) for z, hn, hw in ((-.046, .030, .0085), (-.024, .024, .0080), (0, .021, .0078), (.024, .024, .0080), (.046, .030, .0085))], lat=(-.945, -.33, 0))
    arm = union(f_swing_side(True), (f_swing_side(False), 0.0), (yoke, .018))
    seat = lambda c, r, z: mir(cylz(c, r, z, z + .03, .0008))                 # flat machined seats for the pivot covers and dog-bones
    return cut(arm, (seat(P, .0290, .0480), .0012), (seat(T, .0145, .0482), .0010), (mir(cylz(P, .0300, -.0312, .0312, .0008)), .0015))


@cached
def g_swing(tris=4000, h=0.0017):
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
    """Two milled plates, a closed triangle between the frame pivot R, the dog-bone S and the shock trunnion U, with one window."""
    Cm = (R + S + U) / 3; web = [Cm + (q - Cm) * .98 for q in (R, S, U)]; pull = lambda a, b, d: (a + b) / 2 + (Cm - (a + b) / 2) * d
    o2 = U2(poly2([web[0], pull(R, S, .02), web[1], pull(S, U, -.10), web[2], pull(R, U, .02)]), (circ2(R, .0180), .016), (circ2(S, .0118), .012), (circ2(U, .0142), .012))
    lo, hi = np.minimum(np.minimum(R, S), U) - .03, np.maximum(np.maximum(R, S), U) + .03
    out = outline(o2, lo, hi, tol=.00045)
    wf = poly2([Cm + (q - Cm) * k for q, k in ((R, .06), (S, .36), (U, .33))]); win = outline(lambda x, y: wf(x, y) - .0036, lo, hi, tol=.0004)
    pl = plate(out, [win], .0287, .0382, .0011)                             # milled from 9.5 mm plate
    boss = lathe([(.0118, .0375), (.0118, .0474), (.0108, .0482), (0, .0482)], 18, (S[0], S[1], 0))
    ring = lathe([(.0148, .0380), (.0148, .0392), (.0140, .0398), (0, .0398)], 20, (R[0], R[1], 0))
    g = cat([pl, boss, ring]); return cat([g, g.mirror_z()])


@cached
def g_dogbone():
    o2 = U2(cap2(T, S, .0072, .0072), (circ2(T, .0112), .008), (circ2(S, .0112), .008)); lo, hi = np.minimum(T, S) - .02, np.maximum(T, S) + .02
    g = plate(outline(o2, lo, hi, tol=.0004), [], .0490, .0572, .0010); return cat([g, g.mirror_z()])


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
    return shk(sculpt(f, (-.026, -.030, -.022), (.070, .030, .034), .0010, 860))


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
    a = np.linspace(0, 2 * math.pi, 4 * n, endpoint=False); r = .0286 - .0024 * (np.arange(4 * n) % 4 == 0)
    collar = plate(np.stack([r * np.cos(a), r * np.sin(a)], 1), [circle(.0170, 16)], .0378, .0440, .0008)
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


def g_spring(): return shk(coil(6.6, .0232, .0053, SPRING0, SPRING1, 15, 7))


def g_shaft():
    """Lives at M: eyelet, lower spring perch, shaft."""
    L = SH_L; at = (0, 0, L)
    eye = lathe([(.0060, -.0125), (.0122, -.0125), (.0130, -.0117), (.0130, .0117), (.0122, .0125), (.0060, .0125)], 20, at, (0, 1, 0))
    neck = lathe([(.0105, L - .008), (.0125, L - .018), (.0130, L - .024), (.0090, L - .024)], 18)
    perch = lathe([(.0130, L - .0235), (.0278, L - .0258), (.0286, L - .0268), (.0286, L - .0325), (.0278, L - .0335), (.0180, L - .0335), (.0175, L - .0385), (.0075, L - .0385)], 28)
    return shk(cat([eye.tint(DARK), neck.tint(DARK), perch.tint('#3a3b3e'), lathe([(.0070, .100), (.0070, L - .012)], 14).tint('#d9dbde')]))


def g_bumper(): L = SH_L; return shk(lathe([(.0070, L - .062), (.0118, L - .0605), (.0128, L - .055), (.0115, L - .050), (.0130, L - .045), (.0130, L - .040), (.0075, L - .0385)], 16))


def g_frame_metal():
    z = float(raysurf(f_front(), [(*M, .016)], [(0, 0, 1)], .05)[0]) + .016 - .0008; seat_ = lathe([(.0110, z - .002), (.0110, z + .0012), (.0100, z + .0022), (.0060, z + .0022)], 16, (*M, 0))
    return cat([pair(cat([seat_, bolt((*M, z + .0018), (0, 0, 1), .0076, .0030, segs=12)])), bolt((*P, -.0522), (0, 0, -1), .0105, .0030, segs=16)])


def g_collar_bolt():
    ax = np.array([-.4540, .8910]); top = np.array([-.1315, .3960]); p = top - ax * .0056 - np.array([ax[1], -ax[0]]) * .0252; return bolt((*p, .0068), (0, 0, 1), .0038, .0030, segs=9)


def g_frame_accent():
    """Pivot covers, bottom bracket cups, headset rings, seat clamp."""
    piv = lathe([(.0248, .0478), (.0248, .0492), (.0238, .0502), (.0120, .0502)], 28, (*P, 0))
    pvl = lathe([(.0248, -.0478), (.0248, -.0492), (.0230, -.0507), (.0150, -.0507), (.0140, -.0522), (0, -.0522)], 28, (*P, 0))
    ax = np.array([-.4540, .8910]); top = np.array([-.1315, .3960]); nx = np.array([ax[1], -ax[0]])
    col = lathe([(.0186, -.0135), (.0211, -.0132), (.0219, -.0122), (.0219, .0010), (.0211, .0020), (.0158, .0020)], 28, (*top, 0), (*ax, 0), angle=30)       # its lip closes over the end of the seat tube
    B = np.stack([[*nx, 0], [*ax, 0], [0, 0, 1]], 1); ears = [boxg((.0125, .0110, .0056), (*(top - ax * .0056 - nx * .0238), s * .0040), B, .0010) for s in (1, -1)]
    hs = [lathe([(.0293, T_HT0 + .001), (.0300, T_HT0), (.0300, T_HT0 - .0030), (.0285, T_HT0 - .0042), (0, T_HT0 - .0042)], 32, (*S0, 0), (*SU, 0)),
          lathe([(.0273, T_HT1 - .001), (.0283, T_HT1), (.0283, T_HT1 + .0025), (.0262, T_HT1 + .0040), (0, T_HT1 + .0040)], 32, (*S0, 0), (*SU, 0))]
    return cat([piv, pvl, col, *ears, *hs])


def g_frame_black():
    cups = pair(lathe([(.0230, .0410), (.0236, .0418), (.0236, .0440), (.0222, .0452), (.0212, .0478), (.0150, .0480)], 24))
    top, cl = np.array([-.1315, .3960]), np.array([-.1731, .4780]); d = (cl - top) / np.linalg.norm(cl - top)
    post = lathe([(.0155, -.020), (.0155, .0740), (.0150, .0780), (0, .0790)], 24, (*top, 0), (*d, 0))
    return cat([cups, post])


# ======================================================================================================================
# Hardware atlas. Everything that is not paint shares one material, 'Parts' (base colour, roughness / metalness, normal map). A finish is a tiny
# flat patch: a part gets its roughness and metalness from where its uvs point, not from a material of its own, which saves draw calls.
# The other patches carry graphics and relief; art() further down draws them.
# ======================================================================================================================
ANO = '#4b4a4b'                                       # black anodised aluminium, for the metallic finishes
FIN = {  # finish: (roughness, metalness)
    'Black': (.50, 0), 'Satin': (.40, 0), 'Cast': (.60, 0), 'Gloss': (.24, 0), 'Rubber': (.84, 0), 'Soft': (.70, 0), 'Metal': (.32, 1), 'Brushed': (.44, 1), 'Polish': (.16, 1), 'Ano': (.36, 1), 'AnoMatt': (.50, 1)}


ATLAS_N = 1024


def fin(g, finish, col=None):
    """Finish and colour of a piece that is joined with others; both stay when the whole is given another finish later (tint() would still replace the colour)."""
    if col is not None: g.tint(col)
    return on_finish(g, finish)


PATCH = {  # name: (width m, height m, pixels per metre)
    **{f'tyre{i}': (2 * math.pi * .323 / 8, .038, 2500) for i in range(4)}, 'knob0': (.0205, .0140, 3800), 'knob1': (.0180, .0104, 3800), 'rotor': (2 * math.pi * .0898 / 8, .0225, 4500), 'link': (.0217, .0090, 6500),
    'saddle': (.238, .190, 2100), 'grip': (.1165, 2 * math.pi * .0163, 2000), 'dtg': (.362, .104, 1500), 'stay': (.292, .072, 1700), 'can': (.0520, .0197, 4500), 'bar': (.0940, .0110, 4400), 'crank': (.0740, .0112, 4600), 'fender': (.0700, .0700, 2800)}


ROT0, ROT1, ROT_T = .0785, .1010, .0009               # brake track: radii covered by the patch 'rotor', half thickness


def pack_atlas(items, n, pad=4):
    """Free-rectangle packing, tallest first. Returns the uniform scale that fits and {name: (x, y, w, h)} without the padding."""
    k = 1.0
    while True:
        size = {a: (int(math.ceil(w * d * k)), int(math.ceil(h * d * k))) for a, (w, h, d) in items.items()}; size.update({'fin_' + f: (4, 4) for f in FIN}); free = [(0, 0, n, n)]; pos = {}
        for a in sorted(size, key=lambda q: (-max(size[q]), -min(size[q]), q)):
            w, h = size[a][0] + 2 * pad, size[a][1] + 2 * pad; best = min(((min(fw - w, fh - h), max(fw - w, fh - h), x, y) for x, y, fw, fh in free if fw >= w and fh >= h), default=None)
            if best is None: break
            x, y = best[2:]; pos[a] = (x + pad, y + pad, *size[a]); cut_ = []
            for fx, fy, fw, fh in free:                                     # what is left of every free rectangle
                if x >= fx + fw or x + w <= fx or y >= fy + fh or y + h <= fy: cut_.append((fx, fy, fw, fh)); continue
                cut_ += [r for r in ((fx, fy, x - fx, fh), (x + w, fy, fx + fw - x - w, fh), (fx, fy, fw, y - fy), (fx, y + h, fw, fy + fh - y - h)) if r[2] > 0 and r[3] > 0]
            free = [r for i, r in enumerate(cut_) if not any(i != j and r[0] >= q[0] and r[1] >= q[1] and r[0] + r[2] <= q[0] + q[2] and r[1] + r[3] <= q[1] + q[3] and (r != q or i > j) for j, q in enumerate(cut_))]
        else: return k, pos
        k *= .985


ATLAS_K, ATLAS = pack_atlas(PATCH, ATLAS_N)


def atlas_uv(name, u, v):
    """u, v in 0..1 of a patch, v up."""
    x, y, w, h = ATLAS[name]; return np.stack([(x + .5 + np.asarray(u) * (w - 1)) / ATLAS_N, (y + .5 + (1 - np.asarray(v)) * (h - 1)) / ATLAS_N], -1)


def on_finish(g, fin):
    """Gives every corner without uvs the finish."""
    uv = np.full((len(g.F), 3, 2), np.nan) if g.UV is None else g.UV; g.UV = np.where(np.isnan(uv[..., :1]), atlas_uv('fin_' + fin, .5, .5), uv); return g


TYRE_V0, TYRE_V1 = .3040, .3420                       # sidewall strips: from / to radius; four of them, each an eighth of a turn, used twice


# ======================================================================================================================
# Wheels (spin axis z, built around the origin, then moved to the axle)
# ======================================================================================================================
CASING = [(.3010, .0140), (.3065, .0180), (.3135, .0241), (.3225, .0284), (.3320, .0293), (.3410, .0262), (.3490, .0178), (.3532, 0)]
CROWN = [(.3600, 0), (.3596, .0075), (.3584, .0135), (.3562, .0195), (.3528, .0250), (.3478, .0300), (.3425, .0318)]      # surface through the knob tops


def prof_at(prof, z):
    q = np.array(prof); q = q[np.argsort(q[:, 1])]; return float(np.interp(z, q[:, 1], q[:, 0]))


SEG = 48
RUBBER = '#2b2c2e'


def ring_pt(r, z, a): return np.array([r * math.cos(a), r * math.sin(a), z])


def g_casing():
    """Tyre body; the sidewalls carry the patches tyre0 to tyre3, each an eighth of a turn long."""
    pr = np.array([(r, -z) for r, z in CASING] + [(r, z) for r, z in CASING[-2::-1]]); a = -np.arange(SEG) / SEG * 2 * math.pi          # clockwise seen from the right
    Pt = np.stack([pr[:, None, 0] * np.cos(a), pr[:, None, 0] * np.sin(a), np.repeat(pr[:, 1:2], SEG, 1)], -1); g = grid(Pt, closed_v=True, angle=80)
    n, ar = face_normals(g.V, g.F); cen = g.V[g.F].mean(1); core = cen / np.linalg.norm(cen[:, :2], axis=1)[:, None] * .327; core[:, 2] = 0
    if (np.einsum('ij,ij->i', cen - core, n) * ar).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
    V = g.V[g.F]; r = np.hypot(V[..., 0], V[..., 1]); th = np.mod(-np.arctan2(V[..., 1], V[..., 0]) / (2 * math.pi), 1) * 8; th = np.where((np.ptp(th, axis=1)[:, None] > 4) & (th < 4), th + 8, th)
    q = np.floor(th.mean(1, keepdims=True) + 1e-9); u = np.clip(th - q, 0, 1)
    v = np.clip((r - TYRE_V0) / (TYRE_V1 - TYRE_V0), 0, 1); side = (r.max(1) < .3445) & (r.min(1) > .3005); uv = np.full((len(V), 3, 2), np.nan)
    for i in range(4): m = side & (q[:, 0] % 4 == i); uv[m] = atlas_uv(f'tyre{i}', u[m], v[m])
    C = np.ones((len(V), 3)); C[~side] = bkit.lin('#1c1d1f')
    g.V, g.F, g.C, g.UV = V.reshape(-1, 3), np.arange(len(V) * 3).reshape(-1, 3), np.repeat(C, 3, 0), uv; g.keep = np.ones(len(g.F), bool); return g


def g_knobs():
    """Downhill tread. One pitch is 73 mm: a wide and a narrow pair of ramped centre blocks, two transition blocks turned against each other,
    two tall side blocks of different length. The tops carry sipes and worn edges (patches knob0, knob1)."""
    N = 31; du = 2 * math.pi / N; V, F, UV = [], [], []; none = [(math.nan, math.nan)] * 3
    crown = [(r, abs(q)) for r, q in CROWN]; cas = [(r, z_) for r, z_ in CASING if r > .328]
    def knob(phi, zc, w, l, yaw=0.0, ramp=0.0, drop=0.0, cut_=0.0, tex='knob0', lean=1.12):
        """zc, w, l in metres on the tread; ramp lowers the leading edge; drop lowers the knob; yaw in degrees; lean: how much wider the foot is."""
        k = len(V); cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); top, base = [], []; sg = 1 if zc >= 0 else -1
        for (a, b) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x, z = a * l / 2, b * w / 2
            if cut_ and b * sg < 0: x *= 1 - cut_                               # tapered towards the centre
            X, Z = cy * x - sy * z, sy * x + cy * z
            zt = np.clip(zc + Z, -.0322, .0322); rt = prof_at(crown, abs(zt)) - drop - (ramp if a > 0 else 0)
            top.append(ring_pt(rt, zt, -(phi + X / .358)))
            zb = np.clip(zc + Z * 1.10, -.0290, .0290); rb = prof_at(cas, abs(zb)) - .0014
            base.append(ring_pt(rb, zb, -(phi + (X * lean + (.0012 if a > 0 and ramp else 0)) / .352)))
        V.extend(top + base); t = [tuple(atlas_uv(tex, (a + 1) / 2, (b * sg + 1) / 2)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for a, b, c, d in [(0, 1, 2, 3)] + [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)]:
            F.extend([(k + a, k + b, k + c), (k + a, k + c, k + d)]); UV.extend([[t[a], t[b], t[c]], [t[a], t[c], t[d]]] if b < 4 else [none, none])
    for i in range(N):
        o = i * du
        for sg in (-1, 1):
            knob(o + du * .00, sg * .0080, .0138, .0190, sg * 4, ramp=.0022)
            knob(o + du * .50, sg * .0066, .0112, .0205, -sg * 8, ramp=.0022)
            knob(o + du * .27, sg * .0186, .0092, .0168, sg * 24, drop=.0004, tex='knob1')
            knob(o + du * .77, sg * .0196, .0084, .0150, -sg * 14, drop=.0004, tex='knob1')
            knob(o + du * .02, sg * .0290, .0100, .0205, 0, cut_=.26, tex='knob1')
            knob(o + du * .52, sg * .0293, .0090, .0170, 0, tex='knob1')
    V, F, UV = np.array(V), np.array(F), np.array(UV); n, _ = face_normals(V, F); cen = V[F].mean(1)
    k0 = np.repeat(V.reshape(-1, 8, 3).mean(1), 10, 0); fl = np.einsum('ij,ij->i', n, cen - k0) < 0; F[fl] = F[fl][:, ::-1]; UV[fl] = UV[fl][:, ::-1]
    top = ~np.isnan(UV[:, 0, 0]); X = V[F]; C = np.where(top[:, None, None], 1.0, np.array(bkit.lin(RUBBER))[None, None]); g = Geo(X.reshape(-1, 3), np.arange(len(F) * 3).reshape(-1, 3), Geo(V, F).normals(15).N, UV)
    foot = np.isin(F, np.flatnonzero(np.arange(len(V)) % 8 >= 4)); C = np.broadcast_to(C, (len(F), 3, 3)).copy(); C[foot] *= .55; g.C = C.reshape(-1, 3); return g          # darker down in the grooves


def g_rim():
    """Decal strip on both walls: u along the rim (three repeats, both sides point the same way round), v outwards."""
    half = [(.3050, .0140), (.3062, .0170), (.3046, .0184), (.2935, .0179), (.2872, .0135), (.2848, .0045)]
    pr = np.array([(r, -z) for r, z in half] + [(r, z) for r, z in half[::-1]]); a = -np.arange(SEG) / SEG * 2 * math.pi
    Pt = np.stack([pr[:, None, 0] * np.cos(a), pr[:, None, 0] * np.sin(a), np.repeat(pr[:, 1:2], SEG, 1)], -1)
    g = grid(Pt, closed_v=True, angle=33); n, ar = face_normals(g.V, g.F); cen = g.V[g.F].mean(1)
    core = cen / np.linalg.norm(cen[:, :2], axis=1)[:, None] * .297; core[:, 2] = 0
    if (np.einsum('ij,ij->i', cen - core, n) * ar).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
    V = g.V[g.F]; cen = V.mean(1); r = np.hypot(V[..., 0], V[..., 1]); th = np.mod(-np.arctan2(V[..., 1], V[..., 0]), 2 * math.pi) / (2 * math.pi)
    span = th.max(1, keepdims=True) - th.min(1, keepdims=True); th = np.where((span > .5) & (th < .5), th + 1, th)
    u = th * 3; v = np.clip((r - .2872) / (.3050 - .2872), .02, .98)
    wall = (np.abs(cen[:, 2:3]) > .0145) & (r.min(1, keepdims=True) > .2865)
    g.UV = np.stack([u, np.where(wall, v, .02)], -1); return g


def spokes(zr, zl, rf=.0262):
    """32 spokes, three-cross. zr / zl: flange planes. Returns (spokes, nipples, elbows, heads, holes): every spoke comes out of a hole on one
    side of the flange, its head sits on the other."""
    sp, ni, el, hd, hole = [], [], [], [], []
    for side, zf, ph in ((1, zr, 0.0), (-1, zl, math.pi / 16)):
        for k in range(16):
            th = k * math.pi / 8 + ph; lead = 1 if k % 2 == 0 else -1; hub = th + lead * 3 * math.pi / 8
            a = ring_pt(rf, zf + lead * (.0035 if lead * side > 0 else .0026), hub); b = ring_pt(.2856, side * .0030, th); d = (b - a) / np.linalg.norm(b - a)      # the outer ones lean over the edge of the flange
            sp.append(sweep(np.array([a - d * .0010, b]), .00108, 4, caps=False, up=(0, 0, 1), angle=100)); el.append(sweep(np.array([ring_pt(rf, zf + lead * .0010, hub), a + (0, 0, lead * .0010)]), .00108, 4, caps=False, up=d, angle=100))
            hd.append(lathe([(.0023, .0010), (0, .0023)], 5, ring_pt(rf, zf, hub), (0, 0, -lead), angle=40))
            ni.append(sweep(np.array([b - d * .0125, b + d * .003]), np.array([.0015, .0024]), 5, caps=False, up=(0, 0, 1), angle=100))
    hole = [Geo(np.zeros((0, 3)), np.zeros((0, 3), int))]
    return [cat(q) for q in (sp, ni, el, hd, hole)]


def hub(prof, segs=20): return fin(lathe(prof, segs, angle=30), 'Ano', ANO)


def flange(z, r, out, inn):
    """Milled spoke flange round z from its right to its left side: flat faces, broken edges, a recess at the foot. out / inn: radius of the barrel there."""
    return [(out, z + .0034), (out + .0022, z + .0013), (r - .0011, z + .0013), (r, z + .0003), (r, z - .0003), (r - .0011, z - .0013), (inn + .0022, z - .0013), (inn, z - .0034)]


def g_hub_f():
    """110 x 20 front hub: rotor side at z < 0. Slim waisted barrel, thin drilled flanges, polished end caps."""
    caps = [fin(lathe([(.0128, s * .0545), (.0134, s * .0538), (.0134, s * .0478)], 14, angle=30), 'Metal', '#8d9095') for s in (1, -1)]
    return cat([hub([(.0150, .0485), (.0160, .0478), (.0166, .0440), *flange(.0400, .0302, .0168, .0172), (.0150, .0300), (.0142, .0070), (.0150, -.0150), *flange(-.0275, .0302, .0178, .0196), (.0196, -.0345), (.0160, -.0350), (.0160, -.0485)]), *caps])


def g_hub_r():
    """157 x 12 rear hub: freehub with the cassette on the right, centre-lock rotor seat on the left."""
    body = hub([(.0150, .0390), (.0172, .0386), *flange(.0320, .0306, .0180, .0186), (.0160, .0205), (.0148, -.0020), (.0160, -.0270), *flange(-.0394, .0306, .0188, .0200), (.0200, -.0560), (.0160, -.0565), (.0160, -.0700)])
    ends = [fin(lathe([(.0162, .0490), (.0162, .0390)], 18, angle=30), 'Ano', '#2f3034')] + [fin(lathe([(.0118, s * a), (.0126, s * (a - .0008)), (.0126, s * b)], 14, angle=30), 'Metal', '#8d9095') for s, a, b in ((1, .0790, .0760), (-1, .0775, .0700))]
    return cat([body, *ends])


def g_rotor():
    """200 mm two-piece rotor around z = 0: the wavy steel track. Its holes come from the alpha of the patch 'rotor', an eighth of a turn."""
    n = 64; k = np.arange(n + 1); a = k * 2 * math.pi / n; ro = .0999 - .0009 * (1 - np.cos(a * 8)); ri = .0822 - .0022 * np.maximum(np.cos(a * 8), 0) ** 3; P2 = lambda r, z: np.stack([r * np.cos(a), r * np.sin(a), np.full(n + 1, z)], -1)
    uf = np.repeat(np.arange(n) % 8, 2) / 8; vf = lambda r: (r - ROT0) / (ROT1 - ROT0); out = []
    for z in (ROT_T, -ROT_T):                                               # faces
        g = grid(np.stack([P2(ri, z), P2(ro, z)]), angle=20, flip=z < 0); X = g.V[g.F]; r = np.hypot(X[..., 0], X[..., 1]); q = np.mod(np.arctan2(X[..., 1], X[..., 0]) / (2 * math.pi) * 8 + 1e-7, 8); m = np.floor(np.sort(q, 1)[:, 1:2]); m = np.where(np.ptp(q, axis=1)[:, None] > 4, 7, np.floor(q.mean(1, keepdims=True)))
        u = np.where(q < m - .5, q + 8, q) - m; g.UV = atlas_uv('rotor', np.clip(u, 0, 1), vf(r)); g.tint((1, 1, 1))
        if (face_normals(g.V, g.F)[0][:, 2] * z < 0).mean() > .5: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]; g.UV = g.UV[:, ::-1].copy()
        out.append(g)
    solid = atlas_uv('fin_Brushed', .5, .5)
    for r, s in ((ro, 1), (ri, -1)):                                        # rims
        g = grid(np.stack([P2(r, -ROT_T), P2(r, ROT_T)]), angle=60); f, _ = face_normals(g.V, g.F); c = g.V[g.F].mean(1)
        if ((f[:, :2] * c[:, :2]).sum(1) * s < 0).mean() > .5: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
        g.UV = np.tile(solid, (len(g.F), 3, 1)); out.append(g.tint('#74777c'))
    return cat(out)


def g_rotor_carrier():
    """Milled aluminium spider: slim swept arms."""
    f = circ2((0, 0), .0250); parts_ = []
    for i in range(8):
        t = i * math.pi / 4; q = lambda r, d: (r * math.cos(t + d), r * math.sin(t + d)); c = [q(r, -.62 * (1 - (r - .024) / .0572) ** 1.6) for r in (.0240, .0360, .0500, .0650, .0812)]
        parts_ += [(cap2(a, b, ra, rb), .004 if j == 0 else 0) for j, (a, b, ra, rb) in enumerate(zip(c[:-1], c[1:], (.0040, .0030, .0026, .0026), (.0030, .0026, .0026, .0036)))]
    o = outline(U2(f, *parts_), (-.095, -.095), (.095, .095), tol=.0007); return plate(o, [circle(.0170, 14)], -.0016, .0016, 0)


def g_rotor_bits():
    """Rivets and centre-lock ring."""
    out = [lathe([(0, -.0025), (.0034, -.0021), (.0034, .0021), (0, .0025)], 6, (.0812 * math.cos(i * math.pi / 4), .0812 * math.sin(i * math.pi / 4), 0), angle=60) for i in range(8)]
    a = np.linspace(0, 2 * math.pi, 28, endpoint=False); r = .0222 - .0011 * (np.arange(28) % 2); return cat(out + [plate(np.stack([r * np.cos(a), r * np.sin(a)], 1), [circle(.0150, 14)], -.0050, -.0014, 0)])


def cog(t, z, th, r0, back=False, col='#a3a6ab'):
    """Cassette sprocket with t teeth, outer face at z, thickness th, hollow inside r0. Darker towards the next smaller cog."""
    rp = PITCH / (2 * math.sin(math.pi / t)); d = math.pi / t; pts = []
    for q in np.arange(t) * 2 * d: pts += [((rp - .0038), q - d * .72), ((rp + .0026), q - d * .20), ((rp + .0026), q + d * .20), ((rp - .0038), q + d * .72)]
    o = np.array([(r * math.cos(x), r * math.sin(x)) for r, x in pts]); g = plate(o, [circle(r0, 12)], z - th, z, 0, back=back, angle=25); q = np.hypot(g.V[:, 0], g.V[:, 1]); g.C = np.interp(q, [r0 + .001, rp - .0040, rp + .0020], [.12, .55, 1.0])[:, None] * np.array(bkit.lin(col)); return g


def g_cassette():
    """10-12-14-16-18-21-24, outer cog first; the chain runs on the 18. Nickel plated cogs on dark carriers, the largest one black."""
    T_ = [10, 12, 14, 16, 18, 21, 24]; out = []; rp = lambda t: PITCH / (2 * math.sin(math.pi / t))
    for i, t in enumerate(T_):
        z = .0736 - i * .0039 + .0008; out.append(fin(cog(t, z, .0017, max(rp(t) - .0105, .0085), back=i == 6, col='#5a5856' if i == 6 else '#a9abae' if i % 2 else '#c0c2c5'), 'Ano' if i == 6 else 'Metal'))
        if i < 6: r = max(rp(t) - .0072, .0125); out.append(lathe([(r, z - .0039), (r, z - .0012)], 14).tint('#1a1b1d'))
    out.append(fin(lathe([(.0132, .0740), (.0132, .0758), (.0120, .0768), (.0085, .0768)], 18, angle=30), 'Ano', '#5a5c61')); return cat(out)


def g_axles_r():
    """12 mm rear axle ends (on the swingarm)."""
    r = cat([lathe([(.0150, DROP_Z - .001), (.0150, DROP_Z + .0014), (.0140, DROP_Z + .0024), (.0100, DROP_Z + .0024), (.0086, DROP_Z + .0008)], 20), bolt((0, 0, DROP_Z + .0006), (0, 0, 1), .0086, .0018, segs=12)])
    return cat([r, r.mirror_z()]).move((*A, 0))


def at(g, c): return g.move((c[0], c[1], 0))


# ======================================================================================================================
# Fork. Built in fork space: X = w (forward of the steering axis), Y = t (up along it), Z = z.
# ======================================================================================================================
FK3 = np.array([[SF[0], SU[0], 0], [SF[1], SU[1], 0], [0, 0, 1.0]])


def fk(g): return g.xf(FK3, (*S0, 0))


AXW = .046                                            # the axle sits this far in front of the steering axis


FEN_R, FEN = .3665, (72, 124)                         # fender: radius of its crown from the axle, from / to angle (degrees from forward)


def fender_pt(t, q, off=0.0):
    """t: angle in degrees, q: -1 (left edge) to 1. Follows the tyre section; narrow under the arch, wide between the legs, rounded ends."""
    t = np.asarray(t, float); q = np.asarray(q, float); u = (t - FEN[0]) / (FEN[1] - FEN[0]); w = np.interp(t, [FEN[0], 80, 90, 98, 110, FEN[1]], [.0300, .0365, .0375, .0425, .0440, .0400])
    w = w * np.minimum(1, .45 + .55 * np.sqrt(np.clip(np.minimum(u / .13, (1 - u) / .16), 0, 1))); z = w * q; r = FEN_R + off - .0190 * np.abs(z / .040) ** 2.6 + .0022 * np.clip(1 - np.abs(z) / .007, 0, 1); a = np.radians(t)
    return np.stack([AXW + r * np.cos(a), r * np.sin(a), z], -1)


def g_fender():
    """Moulded mudguard, 1.4 mm thick, close to the tyre; bolted under the arch."""
    t = np.r_[FEN[0], np.linspace(FEN[0] + 1.6, FEN[1] - 2.2, 11), FEN[1]]; q = np.array([-1, -.80, -.55, -.28, 0, .28, .55, .80, 1.0]); T_, Q_ = np.meshgrid(t, q, indexing='ij'); X, Y = fender_pt(T_, Q_), fender_pt(T_, Q_, -.0014); a, b = grid(X, angle=50), grid(Y, angle=50, flip=True); n, _ = face_normals(a.V, a.F)
    if n[:, 1].mean() < 0:
        for g in (a, b): g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
    rim = lambda P_: np.concatenate([P_[0, :], P_[1:, -1], P_[-1, -2::-1], P_[-2:0:-1, 0]]); e = grid(np.stack([rim(X), rim(Y)]), closed_v=True, angle=50); c = X.mean((0, 1)); n, _ = face_normals(e.V, e.F)
    if np.einsum('ij,ij->i', n * [1, 0, 1], e.V[e.F].mean(1) - c).mean() < 0: e.F = e.F[:, ::-1].copy(); e.N = -e.N[:, ::-1]
    return cat([a, b, e])


# ---- crowns: milled plates in the (w, z) plane with pockets, turned clamps around the stanchions, two pinch bolts each
CROWN_PL = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0.0]])                    # plate space (x, y, height) -> fork space (w, t, z)


CROWNS = {'lower': (.5708, .5826, .5562, .5826), 'upper': (.6960, .7088, .6884, .7140)}      # plate from / to, clamps from / to


def crown_shape(lower):
    side = lambda x, y: np.abs(y)
    f0 = U2(circ2((0, 0), .0290), (lambda x, y: cap2((.0110, .0200), (STW - .002, STZ - .0100), .0215, .0180)(x, side(x, y)), .012), (lambda x, y: circ2((STW, STZ), .0262)(x, side(x, y)), .006))
    return f0


def f_lowers():
    r_ = lambda t, r, w=STW: (w, t, STZ, r, r, r)
    leg = tube([r_(-.0165, .0170, .0305), r_(.0000, .0190, .0295), r_(.0300, .0212, .0282), r_(.0700, .0224), r_(.1500, .0226), r_(.2300, .0231), r_(.2850, .0238), r_(.3120, .0252), r_(.3385, .0256)], lat=(0, 0, 1))
    lug = cyl((AXW, 0, .0560), (AXW, 0, .0955), .0186, None, .0020)                                      # axle clamp in front of the leg
    web = ext2(U2(cap2((AXW, 0), (.0320, .0420), .0165, .0130), (cap2((AXW - .002, .004), (.0330, .0720), .0100, .0060), .010)), .0660, .0900, .0050)
    row = [(.0800, .0290, .2060, .0110, .0080), (.0800, .0385, .2560, .0140, .0100), (.0752, .0445, .2980, .0135, .0108), (.0668, .0505, .3390, .0118, .0112), (.0500, .0548, .3715, .0104, .0112), (.0260, .0566, .3880, .0098, .0110)]
    arch = tube([(w, t, z, a, b, .0042) for z, w, t, a, b in row] + [(.0570, .3925, 0, .0096, .0110, .0042)] + [(w, t, -z, a, b, .0042) for z, w, t, a, b in row[::-1]], lat=(1, 0, 0), n=6)
    body = union(mir(union(leg, (lug, .010), (web, .008))), (arch, .013))
    # back of the arch: a deep channel with a rib left in the middle
    chan = tube([(w - .0125, t, z, a - .0042, .0075, .0025) for z, w, t, a, b in row[2:]] + [(.0445, .3925, .0050, .0054, .0075, .0025)], lat=(1, 0, 0), n=6)
    return cut(body, (mir(chan), .0016), (mir(cyl((AXW, 0, .0900), (AXW, 0, .12), .0128, None, .0008)), .0010), (cyl((AXW, 0, -.0556), (AXW, 0, .0556), .030, None, .001), .0020))


@cached
def g_lowers(tris=3400, h=0.0018): return fk(sculpt(f_lowers(), (-.004, -.050, 0), (.082, .415, .108), h, tris, sym=True, quad=1.7))


def g_lowers_black():
    """Wipers, foot nuts, fender."""
    wip = lathe([(.0258, .3380), (.0267, .3390), (.0267, .3420), (.0236, .3470), (.0212, .3484), (.0201, .3484)], 20, (STW, 0, STZ), (0, 1, 0))
    nut = lathe([(.0092, -.0150), (.0092, -.0215), (.0078, -.0232), (0, -.0232)], 10, (.0300, 0, STZ), (0, 1, 0), angle=30)
    return fk(cat([pair(cat([wip, nut])), g_fender()]))


def g_lowers_metal():
    """Axle ends in their clamps, pinch bolts with the slot between them, fender bolts."""
    ring_ = fin(lathe([(.0126, .0880), (.0126, .0948), (.0118, .0957), (.0092, .0957), (.0084, .0940), (.0030, .0940)], 20, (AXW, 0, 0)), 'Ano', '#5f6166'); hexa = bolt((AXW, 0, .0936), (0, 0, 1), .0080, .0014, segs=12)
    pinch = [bolt((AXW + .0175, t, z), (1, 0, 0), .0036, .0030, segs=8, tint='#a5a9ae') for t, z in ((-.0050, .0690), (-.0050, .0830))]; d = np.array([math.cos(math.radians(20)), math.sin(math.radians(20)), 0])
    slot = fin(boxg((.0016, .0070, .0400), (AXW + .0060, -.0155, .0760)), 'Rubber', '#050505')
    fb = [bolt((.0562 + .0105, .3915, 0), d, .0030, .0020, segs=8, sock=False)] + [bolt((.0525 + .0112, .3655, sg * .0545), (1, 0, 0), .0028, .0020, segs=8, sock=False) for sg in (1, -1)]
    side = cat([ring_, hexa, *pinch, slot]); return fk(cat([side, side.mirror_z(), *fb]))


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


def crown_clamp(k0, k1):
    """Stanchion clamp (z > 0), one piece with its two ears: open at the back, where the pinch bolts pull the slot together."""
    s, r, e = .0008, .0276, .0066                                            # half slot, outer radius, half width over both ears
    a = np.linspace(math.pi - math.asin(e / r), -math.pi + math.asin(e / r), 22); x0 = -.0385
    o = [(r * math.cos(q), r * math.sin(q)) for q in a] + [(x0 + .0016, -e), (x0, -e + .0016), (x0, -s)]
    b = np.linspace(-math.pi + math.asin(s / .0203), math.pi - math.asin(s / .0203), 11); o += [(.0203 * math.cos(q), .0203 * math.sin(q)) for q in b] + [(x0, s), (x0, e - .0016), (x0 + .0016, e)]
    return plate(np.array(o)[::-1], [], k0, k1, .0012, angle=32).xf(CROWN_PL).move((STW, 0, STZ))


@cached
def g_crowns():
    """Two milled plates with a pocket in each arm and split clamps for the pinch bolts."""
    out = []
    for name, (c0, c1, k0, k1) in CROWNS.items():
        f = crown_shape(name == 'lower'); lo, hi = (-.045, -.115), (.070, .115); o = outline(f, lo, hi, tol=.0011)
        pk = lambda g, sg: U2(cap2((.0135, sg * .0390), (.0315, sg * .0345), .0046 + g, .0040 + g), (cap2((.0135, sg * .0390), (.0200, sg * .0500), .0046 + g, .0034 + g), .004)); win = [outline(pk(0, sg), lo, hi, tol=.0009) for sg in (1, -1)]
        fl = [plate(outline(pk(.0015, sg), lo, hi, tol=.0009), [], c0 + .0030, c1 - .0060, 0, back=False) for sg in (1, -1)]
        pl = cat([plate(o, win, c0, c1, .0016), *fl]).xf(CROWN_PL)
        if name == 'lower': boss = lathe([(.0300, c0 + .001), (.0300, c0 - .0014), (.0284, c0 - .0022), (.0200, c0 - .0022)], 18, (0, 0, 0), (0, 1, 0))
        else: boss = lathe([(.0215, c1 - .001), (.0215, c1 + .0010), (.0205, c1 + .0018), (.0150, c1 + .0018)], 24, (0, 0, 0), (0, 1, 0))
        out += [pl, boss, pair(crown_clamp(k0, k1))]
    return fk(cat(out))


def g_crown_bolts():
    out = []
    for c0, c1, k0, k1 in CROWNS.values():
        for t in (k0 + .0064, k1 - .0064): out.append(bolt((STW - .0330, t, STZ + .0062), (0, 0, 1), .0036, .0032, segs=9, tint='#b9bcc0'))
    return fk(pair(cat(out)))


def g_stanchions():
    return fk(pair(lathe([(.0200, .226), (.0200, .7165), (.0190, .7180), (0, .7180)], 28, (STW, 0, STZ), (0, 1, 0))))


def g_fork_accent():
    """Dials in the middle of the top caps, compression on the right, rebound on the left."""
    r = lathe([(.0100, .7196), (.0104, .7206), (.0104, .7238), (.0092, .7250), (0, .7250)], 16, (STW, 0, STZ), (0, 1, 0), angle=30)
    l = lathe([(.0082, .7196), (.0086, .7206), (.0086, .7252), (.0074, .7262), (0, .7262)], 14, (STW, 0, -STZ), (0, 1, 0), angle=30); return fk(cat([r, l]))


def g_bumpers():
    """Rubber frame bumpers on the stanchions."""
    b = lathe([(.0202, .6170), (.0243, .6180), (.0243, .6360), (.0202, .6370)], 16, (STW, 0, STZ), (0, 1, 0), angle=30)
    k = boxg((.0120, .0170, .0150), (STW - .0225, .6270, STZ - .0050), None, .0020); return fk(pair(cat([b, k])))


def g_fork_caps():
    """Black top caps with a hexagon, steerer cap with its bolt."""
    out = []
    for sg in (1, -1):
        out.append(fin(lathe([(.0192, .7160), (.0192, .7186), (.0180, .7196), (.0136, .7196)], 24, (STW, 0, sg * STZ), (0, 1, 0), angle=30), 'Ano', ANO)); hx = circle(.0150, 6, phase=.3)
        out.append(fin(plate(hx, [], .7190, .7212, .0006, back=False).xf(CROWN_PL).move((STW, 0, sg * STZ)), 'Ano', '#5f6166'))
    st = fin(lathe([(.0158, .7098), (.0158, .7112), (.0146, .7122), (.0104, .7122)], 22, (0, 0, 0), (0, 1, 0), angle=30), 'Ano', '#5f6166')
    return fk(cat([*out, st, fin(bolt((0, .7108, 0), (0, 1, 0), .0072, .0016, segs=14), 'Metal', '#8d9095')]))


BARW, BART = .0474, .7345                             # bar clamp in fork space


@cached
def g_stem():
    """Direct mount stem: two milled uprights, a bridge between them, a cap in front of the bar with a real gap."""
    lo, hi = (-.02, .700), (.085, .765); c = (BARW, BART); body = U2(circ2(c, .0243), (poly2(round_poly([(.0070, .7100), (.0590, .7100), (.0590, .7165), (.0520, .7300), (.0300, .7400), (.0200, .7230), (.0070, .7170)], .004, 3)), .006))
    split = BARW + .0050; rear = outline(lambda x, y: np.maximum(np.maximum(body(x, y), -circ2(c, .0177)(x, y)), x - split), lo, hi, tol=.00038); front = outline(lambda x, y: np.maximum(np.maximum(circ2(c, .0243)(x, y), -circ2(c, .0177)(x, y)), split + .0012 - x), lo, hi, tol=.00038)
    lug = [boxg((.0085, .0085, .0168), (BARW + .0075, BART + s * .0232, 0), None, .0016) for s in (1, -1)]
    g = cat([plate(rear, [], -.0085, .0085, .0014), plate(front, [], -.0085, .0085, .0014), *lug]); bridge = boxg((.0440, .0050, .0240), (.0340, .7125, 0), None, .0012)
    return fk(cat([g.copy().move((0, 0, .0195)), g.move((0, 0, -.0195)), bridge]))


def g_stem_bolts():
    out = [bolt((BARW + .0117, BART + s * .0232, sz * .0195), (1, 0, 0), .0032, .0030, segs=9, tint='#b9bcc0') for s in (-1, 1) for sz in (-1, 1)]
    out += [bolt((.0135, .7185, sz * .0195), (.18, .98, 0), .0034, .0030, segs=10, tint='#b9bcc0') for sz in (-1, 1)]
    return fk(cat(out))


BAR = [(.4880, .6680, 0), (.4880, .6680, .0360), (.4877, .6692, .0580), (.4866, .6745, .0850), (.4846, .6812, .1130), (.4817, .6858, .1420), (.4782, .6884, .1700), (.4669, .6939, .2500), (.4550, .7000, .3350), (.4459, .7046, .4000)]


def bar_at(z):
    """Point and unit direction (towards the bar end) on the right half of the bar."""
    c = catm(BAR, 12); i = np.interp(abs(z), c[:, 2], np.arange(len(c))); k = int(min(i, len(c) - 2)); p = c[k] + (c[k + 1] - c[k]) * (i - k)
    d = c[min(k + 2, len(c) - 1)] - c[max(k - 1, 0)]; d /= np.linalg.norm(d)
    return (p, d) if z >= 0 else (p * [1, 1, -1], d * [1, 1, -1])


def g_bar():
    c = catm(BAR, 2)[:-2]; r = np.interp(c[:, 2], [.034, .100, .125], [.0175, .0122, .0111]); keep = np.r_[True, np.linalg.norm(np.diff(c, axis=0), axis=1) > .009]; c, r = c[keep], r[keep]
    c2 = np.concatenate([(c * [1, 1, -1])[:0:-1], c]); r2 = np.concatenate([r[:0:-1], r]); return sweep(c2, r2, 12, caps=False, angle=50)


GRIP0, GRIP1 = .2640, .3985


def g_grips():
    """Lock-on grips; the rubber pattern is the patch 'grip', once around."""
    p0, _ = bar_at(GRIP0); p1, _ = bar_at(GRIP1); d = (p1 - p0) / np.linalg.norm(p1 - p0); L = np.linalg.norm(p1 - p0); pr = [(.0120, .0085), (.0152, .0086), (.0162, .0110), (.0163, L * .5), (.0162, L - .0112), (.0152, L - .0096)]; n = 16; w = PATCH['grip'][0]
    uv = np.array([[atlas_uv('grip', np.clip((z - .0085) / w, 0, 1), k / n) for k in range(n + 1)] for _, z in pr]); return pair(lathe(pr, n, p0, d, angle=40, uv=uv))


def g_grip_rings():
    """The clamp of each grip in the accent colour, on the inside."""
    p0, _ = bar_at(GRIP0); p1, _ = bar_at(GRIP1); d = (p1 - p0) / np.linalg.norm(p1 - p0)
    return pair(lathe([(.0112, 0), (.0166, 0), (.0174, .0009), (.0174, .0072), (.0164, .0082), (.0140, .0086)], 16, p0, d, angle=30))


# brake levers: plane E = forward and down from the bar
LE = np.array([math.cos(math.radians(-33)), math.sin(math.radians(-33)), 0.0]); LN = np.array([-LE[1], LE[0], 0.0])


def lv(z, e, n=0.0): p, _ = bar_at(z); return p + LE * e + LN * n


def g_grip_ends():
    """Closed rubber ends of the grips and the small screw of the inner clamp."""
    p0, _ = bar_at(GRIP0); p1, _ = bar_at(GRIP1); d = (p1 - p0) / np.linalg.norm(p1 - p0); L = np.linalg.norm(p1 - p0); u = np.cross(d, [1.0, 0, 0]); u /= np.linalg.norm(u) * np.sign(u[1])
    b = lathe([(.0152, L - .0096), (.0176, L - .0086), (.0176, L - .0022), (.0164, L - .0003), (.0115, L - .0003), (0, L - .0011)], 16, p0, d, angle=40)
    return pair(cat([fin(b, 'Rubber', '#202123'), fin(bolt(p0 + d * .0042 + u * .0158, u, .0024, .0020, segs=7), 'Metal', '#b9bcc0')]))


def lever_box():
    """Axes of the right brake lever: along the bar, square to it in the plane of the blade, out of that plane."""
    x = bar_at(.2250)[1]; n = LN - x * (LN @ x); n /= np.linalg.norm(n); return np.stack([x, np.cross(n, x), n], 1)


@cached
def g_lever_body():
    """Slim master cylinder, reservoir with a screwed lid on top of it, hinged clamp."""
    a, b = lv(.1870, .0268), lv(.2560, .0268); c, d = bar_at(.2300); B = lever_box(); rc = lv(.2130, .0290, .0060)
    f = union(cyl(a, b, .0074, .0080, .0020), (boxf(rc, (.0200, .0098, .0075), .0036, B), .005), (cyl(lv(.2440, .0285), lv(.2560, .0440), .0066, .0058, .0015), .005), (cyl(lv(.2300, .0140), lv(.2300, .0270), .0070, None, .0015), .005))
    f = cut(f, (cyl(c - d * .05, c + d * .05, .0125, None, .0002), .0004))
    lo, hi = np.minimum(a, b) - .022, np.maximum(a, b) + .024; hi[0] += .02; lo[0] -= .02; lo[1] -= .012; hi[1] += .014
    body = fin(sculpt(f, lo, hi, .0010, 280, crease=30), 'Ano', ANO)
    lid = fin(boxg((.0372, .0172, .0024), rc + B[:, 2] * .0082, B, .0009), 'Satin', '#161719'); scr = [fin(bolt(rc + B[:, 2] * .0092 + B[:, 0] * s, B[:, 2], .0021, .0009, segs=6, sock=False), 'Metal', '#a5a9ae') for s in (-.0152, .0152)]
    band = fin(lathe([(.0112, -.0056), (.0142, -.0056), (.0150, -.0048), (.0150, .0048), (.0142, .0056), (.0112, .0056)], 18, c, d, angle=30), 'Ano', ANO); cap = fin(lathe([(.0060, 0), (.0064, .0008), (.0064, .0058), (.0052, .0068), (0, .0068)], 10, a, a - b, angle=30), 'Ano', '#5f6166')
    return pair(cat([body, lid, *scr, band, cap]))


def g_lever_blade():
    """One-finger blade: thin in the middle, hooked at the tip."""
    c = catm([lv(.2520, .0400), lv(.2590, .0505), lv(.2760, .0575), lv(.3020, .0590), lv(.3260, .0588), lv(.3420, .0612), lv(.3500, .0668)], 2)
    n = len(c); u = np.linspace(0, 1, n); r = np.stack([np.interp(u, [0, .2, .5, .85, 1], [.0056, .0058, .0062, .0064, .0050]), np.interp(u, [0, .2, .8, 1], [.0044, .0026, .0024, .0034])], 1)
    a = np.linspace(0, 2 * math.pi, 8, endpoint=False) + math.pi / 8
    g = sweep(c, r * 1.08, 8, up=LN, angle=40, prof=np.stack([np.cos(a), np.sin(a)], 1)); return pair(g)


def g_lever_bits():
    """Pivot, clamp screw, dial for the reach."""
    p = lv(.2500, .0425); piv = lathe([(.0038, -.0078), (.0038, .0078), (.0028, .0086), (0, .0086)], 10, p, LN); c, d = bar_at(.2300)
    b = bolt(c + LN * .0136 - LE * .004, LN, .0028, .0026, segs=8, tint='#b9bcc0'); adj = lathe([(.0046, 0), (.0050, .0010), (.0050, .0048), (.0040, .0056), (0, .0056)], 10, lv(.2575, .0275), bar_at(.25)[1], angle=30)
    return pair(cat([piv.tint('#a5a9ae'), b, adj.tint(ANO)]))


@cached
def g_shifter():
    """Seven-speed trigger, right side, tucked under the bar inboard of the brake."""
    p, d = bar_at(.1640); dn = np.array([-.25, -.968, 0]); fw = np.array([.968, -.25, 0]); q = lambda z, a, b: p + d * z + dn * a + fw * b
    f = union(cyl(p - d * .0060, p + d * .0060, .0160, None, .0015), (cyl(q(.006, .0160, .006), q(.006, .0340, .006), .0200, .0178, .0050), .006), (cyl(q(.006, .0330, .006), q(.006, .0362, .006), .0118, None, .0012), .0015), (cyl(q(-.008, .0250, .012), q(-.032, .0225, .017), .0062, .0040, .0012), .005))
    f = cut(f, (cyl(p - d * .03, p + d * .03, .0112, None, .0002), .0004))
    body = sculpt(f, p + [-.036, -.050, -.044], p + [.040, .024, .038], .0011, 440, crease=30)
    def paddle(pts, w): c = catm(pts, 3); return sweep(c, np.stack([np.interp(np.linspace(0, 1, len(c)), [0, .7, 1], [.0030, w, w * .8]), np.full(len(c), .0017)], 1), 8, up=d, angle=40)
    p1 = paddle([q(.010, .0330, -.002), q(.022, .0370, -.014), q(.034, .0360, -.026), q(.042, .0320, -.034)], .0075); p2 = paddle([q(.006, .0360, .006), q(.018, .0420, .000), q(.030, .0430, -.010)], .0062)
    return cat([body, p1, p2])


# number plate, in fork space
PL_W, PL_H, PL_C = .188, .160, (.0880, .6930)


def g_plate():
    """Front face of the number plate: uv 0..1 over the whole plate, u to the reader's right."""
    pts = round_poly([(-.094, .080), (.094, .080), (.094, -.030), (.062, -.080), (-.062, -.080), (-.094, -.030)], .014, 5)
    zz = np.array([-.0938, -.0915, -.087, -.080, -.070, -.060, -.052, -.035, -.012]); zz = np.r_[zz, -zz[::-1]]; top, bot = [], []
    for z in zz:                                                           # columns across the width, clipped to the outline
        y = [a[1] + (b[1] - a[1]) * (z - a[0]) / (b[0] - a[0]) for a, b in zip(pts, np.roll(pts, -1, 0)) if (a[0] - z) * (b[0] - z) <= 0 and a[0] != b[0]]
        top.append(max(y)); bot.append(min(y))
    g2 = np.array([[(z, b + (t - b) * v) for v in (0, .3, .6, 1)] for z, t, b in zip(zz, top, bot)]); z, t = g2[..., 0], g2[..., 1]
    uv = np.stack([(.094 - z) / PL_W, (.080 - t) / PL_H], -1); X = np.stack([PL_C[0] + .0016 - z ** 2 / (2 * .26) - np.maximum(0, -t - .02) ** 2 * 2.0, PL_C[1] + t, z], -1)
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
        z = sg * .0540; b = bar_at(z)[0]; cx, cy = (b[0] - S0[0]) * SF[0] + (b[1] - S0[1]) * SF[1], (b[0] - S0[0]) * SU[0] + (b[1] - S0[1]) * SU[1]; R_ = .0172; w1 = PL_C[0] - z * z / .52 + .0030
        pt = [(cx + R_ * math.cos(q), cy + R_ * math.sin(q)) for q in np.radians([75, 115, 155, 205, 245, 285])] + [(w1 - .0024, cy + .0010), (w1, cy + .0026), (w1, cy + .0110), (w1 - .0024, cy + .0126)]      # round the bar, then to the plate
        ties.append(fin(fk(sweep(np.array([(*q, z) for q in pt]), np.array([[.0007, .0017]] * len(pt)), 4, closed=True, up=(1, 0, 0), angle=30)), 'Black', '#101112'))
    return cat([g.tint(BLK), rim.tint(BLK), *ties])


# ======================================================================================================================
# Chain path. bikeRig.js contains the same solver, so the static chain in the GLB and the animated one coincide.
# ======================================================================================================================
PITCH = .0127


CHAIN_DARK = .60                                      # the inner links are darker by this factor (instance colour in the rig)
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
    """One link along +x from roller to roller: two figure-eight plates (patch 'link': edge, pins) and the roller. Odd links are scaled to .72 in z (inner plates)."""
    r, w, L = .0045, .0034, PITCH; e = np.radians([126, 171, -171, -126])            # corners of the left end, from the top down
    lf = [(r * math.cos(t), r * math.sin(t)) for t in e]; rt = [(L - x, y) for x, y in lf[::-1]]; o = np.array(lf + [(L / 2, -w)] + rt + [(L / 2, w)])   # counter-clockwise
    k = len(o); V, F, UV = [], [], []; uv = atlas_uv('link', (o[:, 0] + r) / (L + 2 * r), (o[:, 1] + r) / (2 * r)); s = atlas_uv('fin_Metal', .5, .5)
    for sg in (1, -1):
        b = len(V); V += [(x, y, sg * .0034) for x, y in o] + [(x, y, sg * .0019) for x, y in o]
        f = [(0, i, i + 1) for i in range(1, k - 1)]; e_ = [t for i, j in ((3, 5), (8, 0)) for t in ((i, k + i, k + j), (i, k + j, j))]       # thickness on the long sides only
        for t, tx in [(q, True) for q in f] + [(q, False) for q in e_]:
            t = t if sg > 0 else t[::-1]; F.append([b + q for q in t]); UV.append([uv[q] if tx else s for q in t])
    n = len(F); g = Geo(V, F, None, np.array(UV)).normals(30); c = np.ones((len(V), 3)); g = Geo(g.V[g.F].reshape(-1, 3), np.arange(n * 3).reshape(-1, 3), g.N, g.UV, np.repeat(np.where(np.isclose(g.UV[:, :1, 0], s[0]), .30, 1.0), 9, 1).reshape(-1, 3))
    a = np.arange(5) * 2 * math.pi / 5; R_ = np.stack([.0039 * np.cos(a), .0039 * np.sin(a)], 1); Vr = np.concatenate([np.c_[R_, np.full(5, .0022)], np.c_[R_, np.full(5, -.0022)]])
    Fr = np.array([t for i in range(5) for t in ((i, i + 5, (i + 1) % 5 + 5), (i, (i + 1) % 5 + 5, (i + 1) % 5))]); return cat([g, on_finish(Geo(Vr, Fr).normals(80).tint('#7c7f84'), 'Metal')])


def chain_instances():
    """The chain as instances of one link: (link, translations, z rotations, scales, colours)."""
    seg = chain_path(chain_circles(CAGE_DA)); off = (seg[0][1][2] - 3 * math.pi / N_RING) * rad(N_RING) % (2 * PITCH); p = np.array([path_point(seg, i * PITCH + off) for i in range(N_LINKS + 1)]); d = np.diff(p, axis=0); odd = np.arange(N_LINKS) % 2
    return link_geo(), np.c_[p[:-1], np.full(N_LINKS, ZC)], np.arctan2(d[:, 1], d[:, 0]), np.c_[np.ones((N_LINKS, 2)), np.where(odd, .72, 1.0)], np.repeat(np.where(odd, CHAIN_DARK, 1.0)[:, None], 3, 1)


CAGE_DA, N_LINKS = solve_cage()
DT_ = DG + CAGE_L * np.array([math.cos(CAGE_A + CAGE_DA), math.sin(CAGE_A + CAGE_DA)])


# ======================================================================================================================
# Drivetrain
# ======================================================================================================================
def teeth(t, tip, tw, root=.0037, wide=0.0):
    """Sprocket outline with t teeth: round valleys, tips `tip` above the pitch circle and 2 tw of half a pitch wide; wide: every other tooth is wider."""
    rp = PITCH / (2 * math.sin(math.pi / t)); d = math.pi / t; pts = []
    for i in range(t): q = i * 2 * d; k = tw + (wide if i % 2 else 0); pts += [(rp - root, q - d), (rp - root * .45, q - d * (.50 + k * .3)), (rp + tip, q - d * k), (rp + tip, q + d * k), (rp - root * .45, q + d * (.50 + k * .3))]
    return np.array([(r * math.cos(x), r * math.sin(x)) for r, x in pts])


def g_idler_hub():
    """Black bearing carrier of the pulley."""
    return lathe([(.0148, .0500), (.0148, ZC + .0022), (.0142, ZC + .0036), (.0125, ZC + .0042)], 22, angle=30).tint('#202124').move((*P, 0))


def g_idler_disc():
    """Anodised centre of the pulley with six windows."""
    win = [round_poly([(r * math.cos(q + a), r * math.sin(q + a)) for r, a in ((.0226, -.30), (.0226, .30), (.0168, .26), (.0168, -.26))], .0022, 2) for q in np.arange(6) * math.pi / 3 + .2]
    return plate(circle(.0278, 28), win, ZC - .0024, ZC + .0024, 0, angle=30, back=False).move((*P, 0))



def g_chainring():
    """34T narrow-wide, direct mount, five windows with a stepped edge."""
    win = []; c0 = lambda c, r, a: (r * math.cos(c + a), r * math.sin(c + a))
    for i in range(5): c = i * 2 * math.pi / 5 + .3; win.append(round_poly([c0(c, .0555, -.47), c0(c, .0580, 0), c0(c, .0555, .47), c0(c, .0335, .33), c0(c, .0335, -.33)], .006, 1))
    g = plate(teeth(N_RING, .0026, .20, wide=.10), win, ZC - .0016, ZC + .0016, 0, angle=25); rib = plate(circle(.0622, 36), win, ZC + .0010, ZC + .0030, 0, back=False)
    hubr = lathe([(.0285, ZC + .0020), (.0276, ZC + .0060), (.0200, ZC + .0070)], 24); return cat([fin(g, 'Metal', '#6f7277'), fin(rib, 'Ano', '#3c3d41'), fin(hubr, 'Ano', '#3c3d41')])


def g_idler():
    """18T pulley on the main pivot: steel teeth."""
    g = plate(teeth(N_IDLER, .0024, .22), [circle(.0268, 28)], ZC - .0014, ZC + .0014, 0, angle=25).tint('#6b6f75'); return on_finish(g, 'Brushed').move((*P, 0))


@cached
def g_crank_arm():
    """Right arm along +x: hollow carbon, a flat face with crisp edges that runs out into round bosses."""
    zc = lambda x: .0722 + .0086 * x / .165
    f = union(tube([(x, 0, zc(x), hn, hw, r) for x, hn, hw, r in ((-.004, .0196, .0100, .009), (.0200, .0190, .0100, .0075), (.0450, .0158, .0097, .0050), (.0850, .0136, .0092, .0042), (.1300, .0121, .0086, .0042), (.1520, .0122, .0082, .0055), (.1690, .0128, .0078, .0085))]),
              (cylz((0, 0), .0212, .0622, .0818, .0030), .008), (cylz((.165, 0), .0143, .0730, .0884, .0030), .006))
    f = cut(f, (cylz((0, 0), .0135, .0795, .1, .0008), .0010), (cylz((.165, 0), .0098, .0868, .1, .0005), .0006), (cap3((.0400, .0585), (.1250, .0655), .0060), .003))
    return sculpt(f, (-.026, -.024, .056), (.184, .024, .092), .00105, 620, crease=24)


CRANK_L = np.diag([-1.0, -1.0, -1.0])


def g_crank_black():
    r = g_crank_arm(); return cat([r, r.copy().xf(CRANK_L)])


def cap3(a, b, r):
    """Capsule in the plane y = 0 between (x, z) a and b: the long hollow on the back of the crank."""
    a, b = np.array([a[0], 0, a[1]]), np.array([b[0], 0, b[1]]); d = b - a; L = d @ d
    return lambda p: np.linalg.norm((p - a - np.clip(((p - a) @ d) / L, 0, 1)[:, None] * d) * [1, .8, 1], axis=1) - r


def g_crank_accent():
    ring = lathe([(.0230, .0496), (.0236, .0506), (.0236, .0545), (.0230, .0555)], 26, angle=30); return cat([ring, ring.copy().xf(CRANK_L)])


def g_crank_metal():
    c = fin(lathe([(.0132, .0786), (.0132, .0806), (.0122, .0816), (.0062, .0816)], 16, angle=30), 'Ano', '#5f6166')
    b = bolt((0, 0, .0800), (0, 0, 1), .0066, .0012, segs=12, tint='#8d9095'); sp = lathe([(.0150, -.0640), (.0150, .0640)], 12); ins = lathe([(.0098, .0862), (.0098, .0880), (.0090, .0888), (.0068, .0888), (.0060, .0872)], 14, (.165, 0, 0), angle=30); ins2 = lathe([(.0110, .0722), (.0110, .0736)], 16, (.165, 0, 0))
    r = cat([c, b, ins.tint('#c4c8cc'), ins2.tint('#8d9095')]); return cat([r, r.copy().xf(CRANK_L), sp.tint(DARK)])


def g_pedal():
    """Right pedal around its own centre (+-.052 in z, +-.0525 in x): thin concave platform with four windows, pins, axle."""
    o = round_poly([(-.0525, -.034), (-.0430, -.052), (.0430, -.052), (.0525, -.034), (.0525, .034), (.0430, .052), (-.0430, .052), (-.0525, .034)], .007, 2)
    w = [round_poly([(sx * .0120, -.0415), (sx * .0385, -.0415), (sx * .0455, -.0290), (sx * .0455, -.0040), (sx * .0120, -.0040)][::sx], .004, 1) for sx in (1, -1)]
    w += [round_poly([(sx * .0120, .0415), (sx * .0385, .0415), (sx * .0455, .0290), (sx * .0455, .0040), (sx * .0120, .0040)][::-sx], .004, 1) for sx in (1, -1)]
    g = plate(o, w, -.0060, .0060, .0017, angle=30); g.xf(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]]))     # (x, y, z) -> (x, z, -y)
    g.V[:, 1] *= .84 + .32 * (np.abs(g.V[:, 0]) / .0525) ** 2                      # concave: thin in the middle, thicker at the front and rear edge
    g.normals(30); ax = lathe([(.0086, -.0530), (.0096, -.0505), (.0080, -.0440), (.0078, .0440), (.0088, .0500), (.0080, .0532), (0, .0532)], 12, angle=35)
    return cat([g, ax])


def g_pedal_pins():
    pts = [(sx * .0484, z) for sx in (-1, 1) for z in (-.031, -.0105, .0105, .031)] + [(sx * .0270, z) for sx in (-1, 1) for z in (-.0466, .0466)]
    out = [lathe([(.0020, .0050), (.0016, .0112), (0, .0115)], 5, (x, 0, z), (0, sy, 0), angle=40).tint('#b9bcc0') for x, z in pts for sy in (-1, 1)]
    out.append(lathe([(.0066, -.0640), (.0066, -.0580), (.0092, -.0578), (.0092, -.0535), (.0080, -.0520)], 12, angle=30).tint('#8d9095')); out.append(bolt((0, 0, .0528), (0, 0, 1), .0052, .0010, segs=8, tint='#8d9095')); return cat(out)


def g_bash_plate():
    """Chain guide on the BB: back plate, skid plate below the ring, lower and upper sliders."""
    q = lambda r, d: (r * math.cos(math.radians(d)), r * math.sin(math.radians(d)))
    back = U2(circ2((0, 0), .0335), (cap2((0, 0), q(.0790, -40), .0170, .0100), .014), (cap2((0, 0), q(.0790, -84), .0170, .0100), .014), (cap2((0, 0), q(.0780, 46), .0125, .0080), .012), (cap2((0, 0), q(.0800, -121), .0130, .0085), .012))
    return back


@cached
def g_guide():
    q = lambda r, d: (r * math.cos(math.radians(d)), r * math.sin(math.radians(d)))
    pl = plate(outline(g_bash_plate(), (-.1, -.1), (.1, .1), tol=.0006), [circle(.0245, 18)], .0470, .0502, 0)
    arcp = [q(.0766, d) for d in range(-96, -9, 8)] + [q(.0800, -7), q(.0850, -9)] + [q(.0868, d) for d in range(-14, -96, -8)] + [q(.0850, -99)]
    skid = plate(np.array(arcp), [], .0475, .0662, .0014, angle=30); return cat([pl, skid])


def g_chain_guides():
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


DER_H = A + np.array([-.0060, -.0290])                # hanger bolt


def cyl_mesh(a, b, r, n):
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); return lathe([(0, 0), (r * .8, 0), (r, r * .2), (r, L - r * .2), (r * .8, L), (0, L)], n, a, b - a, angle=30)


@cached
def g_derailleur():
    """Fixed part: hanger, upper knuckle with the cable stop, both links of the parallelogram with their pins, lower knuckle with the clutch."""
    H = DER_H; lo, hi = A - .08, A + .05; out = [fin(plate(outline(U2(cap2(A, H, .0125, .0092), (circ2(H, .0108), .004)), lo, hi, tol=.0003), [], .0795, .0868, .0010), 'Metal', '#75787d')]
    out.append(fin(lathe([(.0060, .0862), (.0114, .0862), (.0120, .0870), (.0120, .0946), (.0110, .0960), (.0085, .0960)], 22, (*H, 0), angle=30), 'Ano', ANO))
    def link(a, b, ra, rb, th, win, col, finish='Ano'):                     # plate from a to b (3D points of its middle plane)
        a, b = np.array(a), np.array(b); L = np.linalg.norm(b - a); x = (b - a) / L; y = np.cross([0, 0, 1.0], x); y /= np.linalg.norm(y); B = np.stack([x, y, np.cross(x, y)], 1); f = cap2((0, 0), (L, 0), ra, rb); q0, q1 = (-.03, -.03), (L + .03, .03)
        w = [outline(cap2((L * .32, 0), (L * .70, 0), ra * win, rb * win), q0, q1, tol=.0002)] if win else []; g = fin(plate(outline(f, q0, q1, tol=.0002), w, -th / 2, th / 2, .0013).xf(B, a), finish, col)
        pins = [fin(lathe([(.0030, 0), (.0030, .0006), (.0022, .0010), (0, .0010)], 8, p + B[:, 2] * th / 2, B[:, 2], angle=30), 'Metal', '#b9bcc0') for p in (a + x * .0005, b - x * .0005)] if win else []
        return [g, *pins] + ([fin(plate(outline(cap2((L * .32, 0), (L * .70, 0), ra * win + .001, rb * win + .001), q0, q1, tol=.0004), [], -th / 2 + .0004, -th / 2 + .0016, 0).xf(B, a), 'Black', '#0e0f10')] if win else [])
    out += link((*(H + [-.0075, -.0070]), .0918), (*(DG + [-.0092, .0120]), .0856), .0072, .0082, .0060, .46, '#63666b'); out += link((*(H + [.0048, -.0030]), .0808), (*(DG + [.0030, .0060]), .0748), .0076, .0084, .0060, 0, BLK, 'Satin')
    n = 24; q = np.linspace(0, 2 * math.pi, n, endpoint=False); r = .0168 - .0008 * (np.arange(n) % 2) * (np.abs(np.mod(q + .9 + math.pi, 2 * math.pi) - math.pi) < 1.9)       # ribbed clutch housing
    out.append(fin(plate(np.stack([r * np.cos(q), r * np.sin(q)], 1), [], .0655, .0846, .0020).move((*DG, 0)), 'Satin', BLK)); out.append(fin(lathe([(.0138, .0840), (.0138, .0862), (.0126, .0874), (.0095, .0874)], 24, (*DG, 0), angle=30), 'Ano', '#63666b'))
    lever = fin(plate(outline(cap2((0, 0), (.0110, -.0060), .0038, .0028), (-.02, -.03), (.03, .02), tol=.0002), [], .0838, .0866, .0007).move((*(DG + [.0085, -.0110]), 0)), 'Ano', '#63666b')
    stop = fin(cyl_mesh((*(H + [-.0085, -.0128]), .0905), (*(H + [-.0125, -.0215]), .0905), .0036, 10), 'Ano', ANO); return cat([*out, lever, stop])


def g_derailleur_bits():
    return cat([bolt((*DER_H, .0954), (0, 0, 1), .0066, .0018, segs=14, tint='#6f7277'), bolt((*DG, .0868), (0, 0, 1), .0062, .0014, segs=12, tint='#6f7277')])


def jockey(c):
    """Pulley of the cage with 12 low teeth, around c."""
    w = [circle(.0042, 6, (.0136 * math.cos(q), .0136 * math.sin(q))) for q in np.arange(5) * 2 * math.pi / 5]; g = plate(teeth(N_JOCKEY, .0008, .30, .0034), w, ZC - .0014, ZC + .0014, 0, angle=25).tint('#1f2022')
    return cat([on_finish(g, 'Satin'), on_finish(lathe([(.0064, ZC - .0032), (.0064, ZC + .0032)], 12).tint('#5d6167'), 'Brushed')]).move((*c, 0))


def g_cage():
    """Short cage at the solved rest angle: two plates and the pulley bolts."""
    G, Tp = DG, DT_; lo, hi = np.minimum(G, Tp) - .03, np.maximum(G, Tp) + .03; d = (Tp - G) / CAGE_L; s_ = np.array([-d[1], d[0]]); mid = (G + Tp) / 2; out = []
    f2 = U2(cap2(G, Tp, .0100, .0080), (circ2(G, .0128), .006), (circ2(Tp, .0100), .006)); wn = [outline(cap2(mid - d * .0125, mid + d * .0135, .0056, .0046), lo, hi, tol=.0003)]; o = outline(f2, lo, hi, tol=.0003)
    for z0, z1, c in ((ZC - .0064, ZC - .0044, '#3c3d41'), (ZC + .0044, ZC + .0064, '#75787d')): out.append(fin(plate(o, wn, z0, z1, .0006, angle=25), 'Ano', c))
    pin = plate(outline(cap2(mid + s_ * .0100 - d * .004, mid + s_ * .0100 + d * .004, .0020, .0020), lo, hi, tol=.0003), [], ZC - .0050, ZC + .0050, 0); out.append(fin(pin, 'Satin', '#2b2c2f'))
    out += [fin(bolt((*c, ZC + .0060), (0, 0, 1), .0052, .0014, segs=10, tint='#b9bcc0'), 'Metal') for c in (Tp,)]; return cat(out)


# ======================================================================================================================
# Saddle
# ======================================================================================================================
SAD_X0, SAD_X1 = -.2640, -.0380                      # what the patch 'saddle' covers


SAD = [  # x, top y, half width, height of the skirt (scale of SEC). At full travel the tyre passes 3 mm below the tail
    (-.2626, .5226, .0290, .34), (-.2618, .5250, .0440, .50), (-.2582, .5274, .0580, .66), (-.2510, .5282, .0660, .76), (-.2398, .5264, .0696, .82), (-.2270, .5236, .0690, .84), (-.2150, .5212, .0648, .84), (-.1950, .5186, .0550, .82), (-.1720, .5170, .0430, .79), (-.1480, .5168, .0325, .76), (-.1220, .5176, .0252, .73), (-.0950, .5184, .0212, .70), (-.0700, .5178, .0192, .66), (-.0540, .5156, .0168, .60), (-.0445, .5126, .0128, .50), (-.0400, .5092, .0074, .36)]
SEC = [(0, 0), (.13, 0), (.28, -.0004), (.46, -.0014), (.64, -.0036), (.79, -.0070), (.90, -.0118), (.965, -.0168), (1.0, -.0222), (1.0, -.0262), (.95, -.0285), (.60, -.0262), (0, -.0245)]


def g_saddle():
    """Shell and padding in one. The cover carries the patch 'saddle': u along the bike, v across, measured on the surface."""
    st = catm(SAD, 2); rows, vs = [], []; top = 10                              # points 0 to `top` of SEC are cover, the rest is the base
    for (x_, y_, w_, k_) in st:
        ch = .0030 * np.clip(min((x_ + .249) / .03, (-.085 - x_) / .03), 0, 1); half = [(w_ * a, y_ + b * k_ - (ch if i == 0 else ch * .55 if i == 1 else ch * .08 if i == 2 else 0)) for i, (a, b) in enumerate(SEC)]
        rows.append([(x_, y, z) for z, y in half] + [(x_, y, -z) for z, y in half[-2:0:-1]]); h = np.array(half); s_ = np.r_[0, np.cumsum(np.hypot(*np.diff(h, axis=0).T))]; vs.append(np.r_[s_, -s_[-2:0:-1], 0])
    Pt, vs = np.array(rows), np.array(vs); n = Pt.shape[1]; h = PATCH['saddle'][1]; U_ = np.repeat((Pt[:, :1, 0] - SAD_X0) / (SAD_X1 - SAD_X0), n + 1, 1); uv = atlas_uv('saddle', np.clip(U_, 0, 1), np.clip(.5 - vs / h, 0, 1)); g = grid(Pt, closed_v=True, angle=50, uv=uv)
    j = np.tile(np.repeat(np.arange(n), 2), len(Pt) - 1); a, ar = face_normals(g.V, g.F); c = np.array([-.16, .504, 0]); cen = g.V[g.F].mean(1)
    if len(j) != len(g.F): raise SystemExit('saddle: collapsed faces')
    if (np.einsum('ij,ij->i', cen - c, a) * ar).sum() < 0: g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy()
    base = (j >= top) & (j < n - top); g.UV[base] = np.nan; ends = []
    for i in (0, -1):                                                       # close tail and nose
        V = np.concatenate([Pt[i], Pt[i].mean(0)[None]]); F = np.array([(q, (q + 1) % n, n) for q in range(n)]); nn, _ = face_normals(V, F)
        if nn[:, 0].mean() * (-1 if i == 0 else 1) < 0: F = F[:, ::-1]
        ends.append(Geo(V, F))
    m = len(g.V); g2 = Geo(np.concatenate([g.V] + [e.V for e in ends]), np.concatenate([g.F, ends[0].F + m, ends[1].F + m + len(ends[0].V)])).normals(50); k = len(ends[0].F) + len(ends[1].F)
    UV = np.concatenate([g.UV, np.full((k, 3, 2), np.nan)]); C = np.where(np.isnan(UV[:, :1, 0]), np.array(bkit.lin('#1b1c1e'))[None], 1.0); X = g2.V[g2.F]; return Geo(X.reshape(-1, 3), np.arange(len(X) * 3).reshape(-1, 3), g2.N, UV, np.repeat(C, 3, 0))


def g_saddle_trim():
    """Thin coloured line round the tail of the saddle, where the camera behind the rider looks."""
    r = [(x_, y_ - .0240 * k_, w_ + .0004) for x_, y_, w_, k_ in SAD[:6]]; c = catm([(x_, y_, -z) for x_, y_, z in r[::-1]] + [(r[0][0] - .0008, r[0][1], 0)] + [(x_, y_, z) for x_, y_, z in r], 1); n = len(c); e = np.minimum(1, .15 + np.minimum(np.arange(n), n - 1 - np.arange(n)) / 2.5)
    return sweep(c, np.stack([.0017 * e, .0013 * e], 1), 6, caps=True)


def g_saddle_rails():
    out = []
    for sg in (-1, 1):
        c = catm([(-.0600, .5110, sg * .0060), (-.0720, .5050, sg * .0100), (-.1000, .4922, sg * .0185), (-.1250, .4875, sg * .0220), (-.2050, .4872, sg * .0225), (-.2270, .4925, sg * .0260), (-.2420, .5040, sg * .0310), (-.2500, .5130, sg * .0340)], 2)
        out.append(sweep(c, .0035, 7, caps=False))
    return cat(out)


@cached
def g_saddle_clamp():
    """Two-bolt head: cradle on the post, a yoke over either rail."""
    f = union(boxf((-.1731, .4795, 0), (.0170, .0045, .0250), .0020), (cyl((-.1660, .4640, 0), (-.1731, .4780, 0), .0156, .0170, .002), .006))
    top = [fin(boxg((.0270, .0052, .0105), (-.1731, .4915, sg * .0222), None, .0016), 'Ano', '#5f6166') for sg in (1, -1)] + [fin(boxg((.0110, .0046, .0380), (-.1731 + d, .4925, 0), None, .0014), 'Ano', '#5f6166') for d in (-.0105, .0105)]
    return cat([fin(sculpt(f, (-.198, .456, -.030), (-.148, .488, .030), .0011, 280, crease=26), 'Ano', ANO), *top, *[fin(bolt((-.1731 + d, .4946, 0), (0, 1, 0), .0036, .0030, segs=9, tint='#b9bcc0'), 'Metal') for d in (-.0105, .0105)]])


# ======================================================================================================================
# Brakes, hoses, guards
# ======================================================================================================================
CAL_TAN = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0.0]])                     # (x, z, y) -> caliper frame
def g_caliper():
    """Four-piston caliper, two bolted halves with an open window for the pads. Local: X tangential, Y outwards from the hub, Z axial, rotor plane z = 0."""
    o = round_poly([(-.0265, -.0128), (.0265, -.0128), (.0318, -.0045), (.0306, .0110), (.0240, .0185), (.0150, .0185), (.0122, .0128), (-.0122, .0128), (-.0150, .0185), (-.0240, .0185), (-.0306, .0110), (-.0318, -.0045)], [.006, .006, .006, .007, .005, .003, .002, .002, .003, .005, .007, .006], 1); out = []
    for s in (-1, 1):
        out += [plate(o, (), *sorted((s * .0022, s * .0142)), .0021), *[lathe([(.0102, .0136), (.0102, .0156), (.0092, .0166), (.0070, .0166), (.0064, .0156), (0, .0156)], 12, (x, .0005, 0), (0, 0, s), angle=30) for x in (-.0125, .0125)]]
    out += [boxg((.0100, .0060, .0052), (x, .0151, 0)) for x in (-.0198, .0198)]
    for sg in (-1, 1):                                                      # ears of the post mount, flat towards the disc
        e = plate(outline(cap2((sg * .0270, -.0062), (sg * .0365, -.0065), .0070, .0082), (-.06, -.03), (.06, .03), tol=.0003), [], -.0034, .0075, .0012).xf(CAL_TAN); e.V[:, 2] = np.minimum(e.V[:, 2], -.0022); out.append(e)
    out.append(lathe([(.0056, .0180), (.0060, .0188), (.0060, .0236), (.0052, .0244), (0, .0244)], 12, (.0205, 0, -.0078), (0, 1, 0), angle=30)); return cat(out)                                  # banjo


def g_caliper_fins():
    pads = [fin(boxg((.0215, .0110, .0011), (0, .0160, z)), 'Metal', '#a5a9ae') for z in (-.0074, -.0042, .0042, .0074)]; b = [bolt((x, .0073, -.0065), (0, 1, 0), .0046, .0036, segs=10, tint='#b9bcc0') for x in (-.0365, .0365)]
    return cat([*pads, *b, bolt((.0205, .0242, -.0078), (0, 1, 0), .0038, .0014, segs=8, tint='#b9bcc0'), *[bolt((x, .0070, -.0140), (0, 0, -1), .0026, .0012, segs=7, tint='#8d9095', sock=False) for x in (-.0262, .0262)]])


def fitting(p, d): return lathe([(.0045, 0), (.0045, .0055), (.0036, .0066), (.0036, .0105), (.0029, .0118)], 8, p, d)       # hose end on a caliper


def cal_xf(c, r, th, z):
    """Caliper frame -> bike: centre r from hub c at angle th."""
    e = np.array([math.cos(th), math.sin(th)]); return np.array([[e[1], e[0], 0], [-e[0], e[1], 0], [0, 0, 1.0]]), (c[0] + r * e[0], c[1] + r * e[1], z)


# A frame with its own swing lines ends the hose at CAL_IN (caliper space, coming along +x). The caliper stands on g_brake_bracket() with g_bracket_bolts(), or on feet of the frame at x +-.0365
CAL_IN = (.0255, .0215, -.0078)
CAL_R = cal_xf(A, .0860, math.radians(72), -.0630)
_fd = SF * math.cos(math.radians(124)) + SU * math.sin(math.radians(124)); CAL_F = cal_xf(FA, .0860, math.atan2(_fd[1], _fd[0]), -.0405)


def g_front_mount():
    """Post mount on the left lower: a milled bracket for the caliper."""
    f = U2(cap2((.0180, .0420), (-.0190, .0500), .0125, .0085), (cap2((-.0190, .0500), (-.0215, .1010), .0085, .0080), .010), (cap2((-.0215, .1010), (.0180, .1230), .0080, .0125), .010), (cap2((.0180, .0420), (.0180, .1230), .0125, .0125), .008))
    lo, hi = (-.045, .02), (.050, .150); hole = outline(cap2((-.0020, .0690), (-.0010, .0930), .0068, .0062), lo, hi, tol=.0003); return fk(plate(outline(f, lo, hi, tol=.0005), [hole], -.0665, -.0560, .0014))


HOSES = {  # cubic Bezier control points: (node of the first two, node of the last two, radius, points in bike space)
    'hose0': ('ForkUpper', 'Frame', .0027, [lv(.1840, .0265), lv(.1200, .0420), (.5080, .5560, -.0580), (.4640, .5190, -.0330)]),
    'hose1': ('ForkUpper', 'Frame', .0024, [bar_at(.1300)[0] + [.0060, -.0230, 0], bar_at(.0700)[0] + [.0420, -.0330, 0], (.5160, .5480, -.0480), (.4560, .5080, -.0330)]),
    'hose2': ('ForkUpper', 'ForkUpper', .0027, [lv(-.1840, .0265), lv(-.1100, .0560), Q(.6500, .0640, -.1160), Q(.5760, .0400, -.1100)]),
    'hose3': ('ForkUpper', 'ForkLower', .0027, [Q(.5760, .0400, -.1100), Q(.4900, .0300, -.1120), Q(.3700, .0050, -.1080), Q(.2900, .0060, -.0960)]),
}


def bez(c, n): c = [np.asarray(q, float) for q in c]; t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t * t * c[2] + t ** 3 * c[3]


def g_hoses(): return cat([sweep(bez(c, 14), r, 5, caps=False, angle=100) for _, _, r, c in HOSES.values()])


def g_lower_hose():
    """Front brake hose along the left lower, and its clips."""
    M3, o = CAL_F; d = M3 @ np.array([.67, .74, 0]); p = M3 @ np.array([.0205, .0215, -.0078]) + o + d * .0050
    c = catm([Q(.2900, .0060, -.0960), Q(.2400, .0070, -.0915), Q(.1900, .0060, -.0860), Q(.1660, .0040, -.0755), Q(.1450, .0035, -.0620), Q(.1280, .0070, -.0520), p + d * .0110], 4)
    clip = [fk(boxg((.0120, .0080, .0070), (.0075, t, z), None, .0015)) for t, z in ((.2850, -.0955), (.1900, -.0870))]
    return cat([sweep(c, .0027, 6, caps=False), fitting(p, d), *clip])


def g_crown_clip(): return fk(boxg((.0110, .0110, .0100), (.0395, .5755, -.1075), None, .0015))


def g_ports():
    """Rubber grommets of the internal routing."""
    out = []
    for z, at_ in ((-1, (.4640, .5190)), (-1, (.4560, .5080)), (1, (.4600, .5135))):
        zs = z * float(raysurf(f_front(), [(*at_, 0)], [(0, 0, 1)], .05)[0]); n = grad(f_front(), np.array([[*at_, zs]]))[0]
        out.append(lathe([(.0068, -.0030), (.0068, .0006), (.0058, .0016), (.0040, .0018), (.0030, .0010)], 14, (*at_, zs), n, angle=40))
    return cat(out)


def g_swing_lines():
    """Shift cable and rear brake hose where they leave the swingarm."""
    M3, o = CAL_R; cal = lambda x, y, z: tuple(M3 @ np.array([x, y, z]) + o); H = A + np.array([-.0060, -.0290])
    sh = catm([(-.3585, .0285, .0720), (-.3670, .0260, .0840), (-.3820, .0200, .0932), (-.4150, .0060, .0950), (-.4520, -.0010, .0990), (-.4720, -.0160, .0990), (-.4700, -.0380, .0960), (H[0] - .0060, H[1] - .0140, .0930)], 3)
    br = catm([(-.3010, .1195, -.0590), (-.3070, .1215, -.0690), (-.3180, .1235, -.0740), (-.3380, .1175, -.0735), cal(.0520, .0225, -.0080), cal(.0365, .0215, -.0078)], 4)
    fer = lathe([(.0033, 0), (.0033, .010), (.0024, .0115)], 8, sh[-1], sh[-1] - sh[-2])
    def port(path, f):                                                      # grommet where the line comes through the skin of the stay
        d = f(path); i = int(np.argmax((d[:-1] < .0008) & (d[1:] >= .0008))); k = (.0008 - d[i]) / (d[i + 1] - d[i]); t = path[i + 1] - path[i]; n = grad(f, (path[i] + t * k)[None])[0]
        return lathe([(.0064, -.0040), (.0064, .0008), (.0053, .0024), (.0026, .0030)], 12, path[i] + t * k, n / np.linalg.norm(n) + .45 * t / np.linalg.norm(t), angle=40)
    return cat([sweep(sh, .0024, 6), port(sh, f_swing_side(True)), sweep(br, .0027, 6, caps=False), port(br, f_swing_side(False)), fitting(cal(*CAL_IN), M3 @ np.array([1.0, 0, 0])), fer])


@cached
def g_dt_guard():
    """Moulded guard under the bottom bracket and the down tube; the pads are relief in the patch 'dtg'."""
    d = np.array([.6585, .7526, 0]); a0 = math.atan2(-.6585, .7526); C, D, off = [], [], []; z = np.array([0, 0, 1.0]); th = .0030
    def row(s_, a, lim, t): C.append(d * max(s_, 0)); D.append(np.array([math.cos(a), math.sin(a), 0])); off.append((math.radians(lim), t))
    row(0, a0 - 1.00, 44, -.0012); row(0, a0 - .95, 46, th); row(0, a0 - .62, 48, th); row(0, a0 - .28, 50, th); row(.012, a0, 52, th)
    for s_, lim in ((.040, 56), (.080, 68), (.120, 77), (.170, 78), (.220, 78), (.262, 74), (.292, 62), (.308, 46), (.3140, 30)): row(s_, a0, lim, th)
    row(.3152, a0, 26, -.0012); return shell(f_front(), C, D, [z] * len(C), off, cols=(0, 22, 40, 58), angle=35, patch='dtg')


@cached
def g_stay_guard():
    """Rubber noise guard on top of the right chainstay; ribs come from the patch 'stay'."""
    f = f_swing_side(True); c = catm([(-.3480, .0342, .0718), (-.3000, .0455, .0640), (-.2000, .0745, .0505), (-.1200, .1050, .0458), (-.0880, .1185, .0436)], 24); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    T_ = np.gradient(c, axis=0); T_ /= np.linalg.norm(T_, axis=1)[:, None]; lat = np.array([0, 0, 1.0]) - T_ * T_[:, 2:3]; lat /= np.linalg.norm(lat, axis=1)[:, None]; up = np.cross(lat, T_); up *= np.sign(up[:, 1:2])
    at_ = lambda q: [np.array([np.interp(q, s_, X[:, i]) for i in range(3)]) for X in (c, T_, lat, up)]; Ls = s_[-1]; th = .0030
    st = [(0, 50, -.0012), (.0012, 56, th), (.006, 76, th), (.014, 96, th), *[(q, 108, th) for q in np.linspace(.040, Ls - .040, 8)], (Ls - .014, 96, th), (Ls - .006, 76, th), (Ls - .0012, 56, th), (Ls, 50, -.0012)]
    rows = [at_(q[0]) for q in st]; return shell(f, [r[0] for r in rows], [r[3] for r in rows], [r[2] for r in rows], [(math.radians(q[1]), q[2]) for q in st], cols=(0, 24, 44, 64, 84), angle=40, patch='stay')


# ======================================================================================================================
# Graphics: the liveries. No words anywhere: long tapering slashes, speed lines, short ticks, and the bolt mark in a few small places.
# Paint masks: black = colour 0, red = colour 1, green = colour 2, blue = colour 3 (src/render/paint.js)
# ======================================================================================================================
BOLT = [(-.62, .95), (.38, .95), (.10, .22), (.66, .22), (-.42, -.95), (-.12, -.12), (-.66, -.12)]          # the mark: a steep line down a stair, y up


def bolt_mark(h, x=0.0, y=0.0): return [[(x + a * h / 1.9, y + b * h / 1.9) for a, b in BOLT]]             # h = height


def bar4(x, y, w, h, slant=.45):
    """Parallelogram: x, y = middle, w along x, h along y; slant = shift in x per y."""
    k = h / 2; return [(x - w / 2 - k * slant, y - k), (x + w / 2 - k * slant, y - k), (x + w / 2 + k * slant, y + k), (x - w / 2 + k * slant, y + k)]


def ticks(x, y, w, h, pitch, n, slant=.45, shrink=0.0):
    """n parallelograms in a row, each `shrink` narrower than the one before."""
    return [bar4(x + i * pitch, y, w * (1 - shrink * i), h, slant) for i in range(n)]


class Decal:
    """Coverage image with a metric frame: call with x, y in metres."""

    def __init__(s, cov, x0, y0, ppm): s.c, s.x0, s.y0, s.p = np.pad(cov, 2), x0 - 2 / ppm, y0 - 2 / ppm, ppm

    def __call__(s, x, y):                                                  # row 0 is the lowest one
        from scipy.ndimage import map_coordinates
        return map_coordinates(s.c, [(np.asarray(y) - s.y0) * s.p - .5, (np.asarray(x) - s.x0) * s.p - .5], order=1, mode='constant')


def raster(polys, holes=(), ppm=6000):
    """Union of polygons (metres) minus holes -> Decal. ppm should be about 1.3 pixels per texel of the target, or edges turn into steps."""
    from PIL import Image, ImageDraw
    ss = max(4, math.ceil(24000 / ppm))
    al = np.concatenate([np.asarray(p, float) for p in polys]); lo, hi = al.min(0) - 3 / ppm, al.max(0) + 3 / ppm; n = np.ceil((hi - lo) * ppm).astype(int)
    im = Image.new('L', (int(n[0]) * ss, int(n[1]) * ss)); dr = ImageDraw.Draw(im)
    for p in polys: dr.polygon([tuple(q) for q in (np.asarray(p, float) - lo) * ppm * ss], fill=255)
    for p in holes: dr.polygon([tuple(q) for q in (np.asarray(p, float) - lo) * ppm * ss], fill=0)
    a = np.asarray(im, np.float32).reshape(n[1], ss, n[0], ss).mean((1, 3)) / 255; return Decal(a, lo[0], lo[1], ppm)


def cover(d, px): return np.clip(.5 - d / px, 0, 1)                         # signed distance -> anti-aliased coverage


def over(M, k, a):
    """Paint colour k (0-3) with coverage a. Lower colours stay underneath, so edges never show colour 0 in between."""
    if k == 0: M *= (1 - a)[..., None]; return
    for j in range(k, 3): M[..., j] *= 1 - a
    M[..., k - 1] += a * (1 - M[..., k - 1])


class Strip:
    """A tube unrolled around its side face: s along the centre line, h across (0 = middle of the side, beyond +-H it bends over the edge)."""

    def __init__(s, name, rows, side, stay=False):
        C = catm(rows, 10); s.name, s.side, s.stay = name, side, stay; s.X = C[:, :2]; s.zc = C[:, 2]; s.H, s.W = C[:, 3], C[:, 4]
        d = np.diff(s.X, axis=0); s.L = np.r_[0, np.cumsum(np.linalg.norm(d, axis=1))]; s.d0, s.d1 = d[0] / np.linalg.norm(d[0]), d[-1] / np.linalg.norm(d[-1])

    def project(s, p):
        """(s, n, index weights) of points (x, y)."""
        a, d = s.X[:-1], np.diff(s.X, axis=0); L2 = (d * d).sum(1); q = p[:, None, :2] - a; t = (q * d).sum(-1) / L2; t = np.clip(t, np.r_[-99, np.zeros(len(a) - 1)], np.r_[np.ones(len(a) - 1), 99])
        r = q - t[..., None] * d; i = (r * r).sum(-1).argmin(1); k = np.arange(len(p)); tt, dd = t[k, i], d[i] / np.sqrt(L2[i])[:, None]
        n = dd[:, 0] * r[k, i, 1] - dd[:, 1] * r[k, i, 0]; return s.L[i] + tt * np.sqrt(L2[i]), n

    def at(s, S, h):
        """Texture point -> bike x, y (n is clipped to the tube)."""
        i = np.clip(np.searchsorted(s.L, S) - 1, 0, len(s.L) - 2); d = (s.X[i + 1] - s.X[i]) / (s.L[i + 1] - s.L[i])[..., None]; H = np.interp(S, s.L, s.H); n = np.clip(h, -H, H)
        p = s.X[i] + d * (S - s.L[i])[..., None] + np.stack([-d[..., 1], d[..., 0]], -1) * n[..., None]; return p[..., 0], p[..., 1]

    def uv(s, V, inner=None):
        """V (m,3,3) triangle corners -> (m,3) s and h."""
        p = V.reshape(-1, 3); S, n = s.project(p); H, W, zc = (np.interp(S, s.L, q) for q in (s.H, s.W, s.zc)); l = (p[:, 2] - zc) * s.side; e = np.abs(n); n = np.sign(n) * np.where(e > H, H + .25 * (e - H), e)       # webs beyond the silhouette are squeezed
        h = n + np.sign(n) * np.clip(W - np.maximum(l, 0), 0, W) * (np.abs(n) > H * .55); c = np.repeat(np.sign(n.reshape(-1, 3).sum(1)), 3)
        h = np.where(l < 0, c * (np.where(np.abs(n) > H * .55, np.abs(n), H) + W), h); S, h = S.reshape(-1, 3), h.reshape(-1, 3)                 # corners beyond the middle stay on their triangle's side
        if inner is not None: h = np.where(inner[:, None], (H + W).reshape(-1, 3), h)
        return S, h

    def dist(s, c):
        S, n = s.project(c); return np.hypot(n, c[:, 2] - np.interp(S, s.L, s.zc)) - np.interp(S, s.L, np.maximum(s.H, s.W))


# ---- frame livery ----------------------------------------------------------------------------------------------------
FRONT_STRIPS = [Strip(n, r, sd) for sd in (1, -1) for n, r in (('dt', DT_ROWS[::-1]), ('tt', TT_ROWS[::-1]), ('st', ST_ROWS[::-1]), ('ht', [(*Q(t)[:2], 0, r, r) for t, r in HT_ROWS]))]
SWING_STRIPS = [Strip(n + i, [(x, y, sd * z, a, b) for x, y, z, a, b, _ in r[::-1]], sd * k) for i, k in (('', 1), ('_in', -1)) for sd, cs in ((1, CS_R), (-1, CS_L)) for n, r in (('cs', cs), ('ss', SS_ROWS))]      # outer, then inner halves


def lean(x, y, deg): a = math.radians(deg); return x * math.sin(a) - y * math.cos(a)        # constant along lines at `deg` from the ground


def stripes(M, q, px, spec):
    """spec: (from, to, colour) along the coordinate q."""
    for a, b, k in spec: over(M, k, cover(np.maximum(a - q, q - b), px))


def below(S, h, line):
    """Signed distance to the region under a polyline (s, h) of the unrolled tube; negative = under it. Steps may lean over."""
    L = [(-9, line[0][1]), *line, (9, line[-1][1])]; f = poly2([(-9, -9), *L, (9, -9)][::-1]); return f(S.ravel(), h.ravel()).reshape(S.shape)


def speed_lines(S, h, a, b, pitch, slant, px, lo=.0, hi=.82):
    """Slanted lines whose width grows from `lo` at s = a to `hi` at s = b (share of the pitch)."""
    q = S - slant * h; c = (np.floor(q / pitch) + .5) * pitch; w = np.interp(c, [min(a, b), max(a, b)], [lo, hi] if a < b else [hi, lo]) * pitch
    return cover(np.abs(q - c) - w / 2, px) * (w > .0004) * (c > min(a, b)) * (c < max(a, b))


DT_EDGE = [(.055, -.060), (.330, -.0185), (.312, .0075), (.560, .0400), (.548, .0660), (.640, .0800)]            # down tube: dark below this line; the jog is the step of the bolt
TT_EDGE = [(.010, .0372), (.250, .0135), (.236, .0040), (.500, -.0190), (.560, -.0600)]                          # top tube: dark above it


def livery(st, S, h, px, x, y):
    """Colour weights of one strip of the frame. x, y: position of every texel in the side view; borders that cross from one strip to
    the next are functions of x, y only, so they meet exactly at the seams. Left and right are mirror images."""
    M = np.zeros((*S.shape, 3))
    def put(k, *polys, keep=None): c = raster(polys, (), 2 / px)(S, h); over(M, k, c if keep is None else c * keep)
    e = math.radians(48.5); q = np.minimum(lean(x, y, 60) - lean(.372, .533, 60), (x - .352) * math.cos(e) + (y - .498) * math.sin(e)); head = cover(-q, px)       # q > 0: head tube and gusset are dark, its tip sits in the crotch of top and down tube
    if st.name == 'dt':
        d = below(S, h, DT_EDGE); over(M, 1, speed_lines(S, h, .205, .395, .0092, .9, px) * cover(-d, px) * cover(h - .060, px))                                         # speed lines run into the dark wedge
        over(M, 2, cover(d - .0062, px)); over(M, 1, cover(d, px)); over(M, 1, head)
        put(3, [(.338, -.0215), (.560, .0270), (.612, .0270), (.556, -.0050)])                                                                                          # three nested slashes
        put(2, [(.392, -.0262), (.549, -.0098), (.524, -.0240)]); put(0, [(.300, -.0400), (.517, -.0285), (.494, -.0415)])
        put(3, bar4(.6330, .0165, .0120, .0290, 1.72)); put(2, bar4(.6540, .0165, .0060, .0290, 1.72))
    if st.name == 'tt':
        up = h - np.interp(S, st.L, st.H) - np.interp(S, st.L, st.W); top = lambda k, *p: over(M, k, raster(p, (), 2 / px)(S, up))                                       # up = 0: middle of the top side
        d = -below(S, h, TT_EDGE); over(M, 2, cover(d - .0042, px)); over(M, 1, cover(d, px)); over(M, 1, head)
        put(3, [(.270, .0068), (.505, .0075), (.480, -.0060)]); put(2, [(.330, .0125), (.520, .0165), (.514, .0118)])
        put(1, *ticks(.062, -.004, .0110, .0170, .0165, 3, .8, .28))
        top(3, [(.330, -.0030), (.565, -.0040), (.535, -.0150)]); top(2, [(.225, -.0012), (.318, -.0022), (.300, -.0068)])
    if st.name in ('dt', 'st', 'tt'):                                       # seat tube: dark above a long slash that runs down its back edge
        t = lean(-.0930, .3200, 22.3) - lean(x, y, 22.3); f = np.maximum(lean(x, y, 80) - lean(-.004, .105, 80), t); on = 1.0 if st.name == 'st' else (y > .10) * (x < .02) if st.name == 'dt' else (x < -.03) * 1.0
        for a, b, k in ((-9, 0, 1), (.0035, .0085, 2)): over(M, k, cover(np.maximum(a - f, f - b), px) * on)
    if st.name == 'ht': over(M, 1, np.ones(S.shape)); stripes(M, S - .35 * np.abs(h), px, [(-.0060, -.0025, 2)])
    return M


def livery_swing(st, S, h, px, x, y):
    """Stays: the dark dropout end runs forward in two spikes, along the top of the seatstay and the bottom of the chainstay."""
    M = np.zeros((*S.shape, 3))
    def put(k, *polys): over(M, k, raster(polys, (), 2 / px)(S, h))
    if st.name.startswith('ss'):
        d = -below(S, h, [(.075, -.060), (.120, -.0065), (.108, -.0010), (.330, .0195), (.420, .060)]); over(M, 2, cover(d - .0045, px)); over(M, 1, cover(d, px))
        put(3, [(.100, .0050), (.235, .0120), (.122, .0005)])
        H = np.interp(S, st.L, st.H); e = np.maximum(H * .72 - h, np.maximum(.050 - S, S - st.L[-1] + .030)); over(M, 2, cover(e, px)); over(M, 1, cover(np.maximum(e, np.minimum(np.abs(S - .086), np.abs(S - .098)) - .0032), px))      # back of the stay in the accent colour: it faces the camera
    else:
        d = below(S, h, [(.085, .060), (.140, .0070), (.128, .0010), (.400, -.0290), (.470, -.060)]); over(M, 2, cover(d - .0048, px)); over(M, 1, cover(d, px))
        put(3, [(.098, -.0060), (.235, -.0105), (.126, .0008)])
    return M


def head_badge(st, S, h, px, M):
    """The mark on the front of the head tube: every side paints its half."""
    H, W = np.interp(S, st.L, st.H), np.interp(S, st.L, st.W); l = -(H + W + h) * st.side; over(M, 3, raster(bolt_mark(.0360), (), 2 / px)(l, S - .0350)); return M          # low enough to show under the number plate


def pack(strips, tris, size, pad=6, plain=48):
    """Shelf packing of the used part of every strip. Returns (texels per metre, {index: (s0, h0, column, row)}, height used)."""
    box = [(q[0].min(), q[0].max(), q[1].min(), q[1].max()) for q in tris]; D = 4000.0
    order = sorted(range(len(strips)), key=lambda i: -(box[i][3] - box[i][2]))
    while True:
        x = y = 0; row = 0; pos = {}; left = list(order)
        while left:                                                         # next strip that still fits into this shelf, highest first
            for i in left:
                w, h = int((box[i][1] - box[i][0]) * D) + 2 * pad, int((box[i][3] - box[i][2]) * D) + 2 * pad
                if x + w <= size: break
            else:
                if x == 0: pos = None; break
                y += row; x = row = 0; continue
            pos[i] = (box[i][0] - pad / D, box[i][2] - pad / D, x, y, w, h); x += w; row = max(row, h); left.remove(i)
        if pos is not None and y + row + plain <= size: return D, pos
        D *= .985


def paint_uv(g, strips, D, pos, size, tag, plain):
    """Corner uvs of a Geo from its strips; tag: strip index per triangle, -1 - k = plain colour k."""
    V = g.V[g.F]; UV = np.zeros((len(V), 3, 2)); fn, _ = face_normals(g.V, g.F)
    for i, st in enumerate(strips):
        m = tag == i
        if not m.any(): continue
        inner = (fn[m][:, 2] * st.side < -.35) | ((V[m][:, :, 2].mean(1) - np.interp(st.project(V[m].mean(1))[0], st.L, st.zc)) * st.side < 0) if st.stay else None
        S, h = st.uv(V[m], inner); s0, h0, cx, cy = pos[i][:4]; UV[m] = np.stack([(cx + (S - s0) * D) / size, (cy + (h - h0) * D) / size], -1)
    for k in range(4): UV[tag == -1 - k] = ((k + .5) * plain / size, 1 - .5 * plain / size)
    g.UV = UV; return g


def position_map(gs, size, tol=1.6):
    """x and y of the surface at every texel of the mask (nan where no triangle is near)."""
    out = np.full((size, size, 2), np.nan, np.float32); best = np.full((size, size), -9.0, np.float32)
    for g in gs:
        T_ = g.UV * size - .5; X = g.V[g.F][:, :, :2]; e1, e2 = T_[:, 1] - T_[:, 0], T_[:, 2] - T_[:, 0]; det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; lo = np.clip(np.floor(T_.min(1) - tol).astype(int), 0, size - 1); hi = np.clip(np.ceil(T_.max(1) + tol).astype(int), 0, size - 1)
        ln = np.stack([np.linalg.norm(T_[:, 2] - T_[:, 1], axis=1), np.linalg.norm(e2, axis=1), np.linalg.norm(e1, axis=1)], 1)
        for i in np.nonzero(np.abs(det) > .02)[0]:
            (x0, y0), (x1, y1) = lo[i], hi[i]; gx, gy = np.meshgrid(np.arange(x0, x1 + 1) - T_[i, 0, 0], np.arange(y0, y1 + 1) - T_[i, 0, 1]); b1 = (gx * e2[i, 1] - gy * e2[i, 0]) / det[i]; b2 = (gy * e1[i, 0] - gx * e1[i, 1]) / det[i]; b0 = 1 - b1 - b2
            a = abs(det[i]); sc = np.minimum(np.minimum(b0 * a / ln[i, 0], b1 * a / ln[i, 1]), b2 * a / ln[i, 2]); w = slice(y0, y1 + 1), slice(x0, x1 + 1); m = (sc > -tol) & (np.minimum(sc, 0) > best[w])      # distance to the nearest edge in texels
            if m.any(): best[w][m] = np.minimum(sc, 0)[m]; out[w][m] = (b0[m][:, None] * X[i, 0] + b1[m][:, None] * X[i, 1] + b2[m][:, None] * X[i, 2])
    return out


def frame_paint(front, swing, size=2048):
    """uvs for the painted frame parts and their mask image."""
    strips = FRONT_STRIPS + SWING_STRIPS; nf = len(FRONT_STRIPS); tags, tris = [], [[] for _ in strips]
    for g, idx in ((front, range(nf)), (swing, range(nf, len(strips)))):
        V = g.V[g.F]; c = V.mean(1); D_ = np.full((len(c), len(strips) + 3), 9.0)
        for i in idx:
            if not strips[i].name.endswith('_in'): ok = c[:, 2] * strips[i].side >= 0; D_[ok, i] = strips[i].dist(c[ok])
            if strips[i].name in ('dt', 'tt'): D_[strips[i].project(c)[0] > strips[i].L[-1], i] = 9.0          # beyond the steering axis everything is head tube
        if g is swing:                                                      # brace, yoke and brake bracket carry no graphics
            br = catm([(*arc(t), z) for t, z in ((15.5, .0425), (22, .0428), (36.6, .0428))], 6); a = np.abs(c[:, 2]); D_[:, -1] = np.linalg.norm(np.c_[c[:, :2], a][:, None] - br, axis=2).min(1) - .0098
            yk = np.array([(*arc(20.5, .3875), z) for z in np.linspace(0, .032, 8)]); D_[:, -2] = np.linalg.norm(np.c_[c[:, :2], a][:, None] - yk, axis=2).min(1) - .012
            w = (c[:, 2] < -.0772) & (np.hypot(c[:, 0] - A[0], c[:, 1] - A[1]) > .032); f = lambda th, r: (A[0] + r * math.cos(math.radians(th)), A[1] + r * math.sin(math.radians(th)))
            wb = np.minimum(cap2(f(55, .108), f(104, .0930), .010, .010)(c[:, 0], c[:, 1]), cap2(f(104, .0930), f(80, .045), .010, .012)(c[:, 0], c[:, 1])); D_[w, -3] = wb[w] - .004
        t = D_.argmin(1); tag = np.where(t < len(strips), t, np.where(t == len(strips), -2, -1)); tags.append(tag)          # bracket: colour 1
        if g is swing:                                                      # faces towards the wheel go to the inner strips
            fn, _ = face_normals(g.V, g.F)
            for i in range(nf, nf + 4): m = tag == i; st = strips[i]; q, _ = st.project(c); m &= ((c[:, 2] - np.interp(q, st.L, st.zc)) * st.side < 0) | (fn[:, 2] * st.side < -.35); tag[m] = i + 4
        for i in idx:
            if (tag == i).any(): q = strips[i].uv(V[tag == i], None); tris[i] = [q[0], np.clip(q[1], -.079, .079)]
    D, pos = pack(strips, tris, size); M = np.zeros((size, size, 3), np.float32); px = 1.5 / D
    res = [paint_uv(g, strips, D, pos, size, t, 48) for g, t in zip((front, swing), tags)]; PM = position_map([Geo(g.V, g.F[t >= 0], g.N[t >= 0], g.UV[t >= 0]) for g, t in zip(res, tags)], size)
    for i, st in enumerate(strips):
        s0, h0, cx, cy, w, h = pos[i]; S, hh = np.meshgrid(s0 + (np.arange(w) + .5) / D, h0 + (np.arange(h) + .5) / D); x, y = st.at(S, hh); p = PM[cy:cy + h, cx:cx + w]; k = ~np.isnan(p[..., 0]); x, y = np.where(k, p[..., 0], x), np.where(k, p[..., 1], y)
        m = (livery if i < nf else livery_swing)(st, S, hh, px, x, y)
        if st.name == 'ht': m = head_badge(st, S, hh, px, m)
        M[cy:cy + h, cx:cx + w] = m
    for k in range(1, 4): M[size - 48:, k * 48:(k + 1) * 48] = np.eye(3)[k - 1]
    log(f'  frame mask: {D / 1000:.2f} px/mm')
    return res, M


def save_mask(M, path):
    from PIL import Image
    Image.fromarray(np.round(np.clip(M, 0, 1) * 255).astype(np.uint8)).save(path, lossless=True, quality=100, method=6); return path


# ---- fork, rims, tyres, small decals -----------------------------------------------------------------------------------
LEG_ROWS = [(-.0350, 0, .0196), (.0150, 0, .0215), (.0700, 0, .0226), (.1500, 0, .0226), (.2300, 0, .0231), (.2850, 0, .0238), (.3120, 0, .0254), (.3450, 0, .0258)]
FORK_STRIPS = [Strip('leg', [(t, w, sd * STZ, q, q) for t, w, q in LEG_ROWS], sd, True) for sd in (1, -1)]


def fork_paint(gs, size=1024):
    """Lowers: a long broken slash down both legs. Works in a frame with x = up the leg, y = backwards from its axis."""
    st = FORK_STRIPS; loc = []; tags = []; tris = [[], []]
    for g in gs:
        q = g.V - [S0[0], S0[1], 0]; l = Geo(np.stack([q[:, 0] * SU[0] + q[:, 1] * SU[1], STW - (q[:, 0] * SF[0] + q[:, 1] * SF[1]), q[:, 2]], 1), g.F); c = l.V[l.F].mean(1); d = np.stack([np.where(c[:, 2] * a.side > 0, a.dist(c), 9) for a in st], 1)
        t = np.where((d.min(1) < .0045) & (c[:, 0] > .004) & (c[:, 0] < .342), d.argmin(1), -1); loc.append(l); tags.append(t)
    for i in (0, 1): a = np.concatenate([st[i].uv(l.V[l.F][t == i], None) for l, t in zip(loc, tags) if (t == i).any()], 1); tris[i] = [a[0], np.clip(a[1], -.0505, .0505)]
    D, pos = pack(st, tris, size, plain=32); M = np.zeros((size, size, 3), np.float32); px = 1.5 / D
    for i, a in enumerate(st):
        s0, h0, cx, cy, w, h = pos[i]; S, hh = np.meshgrid(s0 + (np.arange(w) + .5) / D, h0 + (np.arange(h) + .5) / D); m = np.zeros((*S.shape, 3)); put = lambda k, *p: over(m, k, raster(p, (), 2 / px)(S, hh))
        # hh > 0: towards the back of the leg. The slash starts behind the wiper, comes round the outside and ends in front of the axle
        put(2, [(.345, .0440), (.345, -.0098), (.154, -.0098), (.170, -.0206), (.030, -.0384), (.118, .0100), (.100, .0230)]); put(1, [(.345, .0440), (.345, -.0072), (.150, -.0074), (.166, -.0179), (.046, -.0330), (.118, .0100), (.100, .0230)])
        put(3, [(.318, .0150), (.172, .0040), (.306, .0070)]); put(2, bar4(.3260, .0125, .0050, .0085, 1.4)); M[cy:cy + h, cx:cx + w] = m
    for k in range(1, 4): M[size - 32:, k * 32:(k + 1) * 32] = np.eye(3)[k - 1]
    for g, l, t in zip(gs, loc, tags): paint_uv(l, st, D, pos, size, t, 32); g.UV = l.UV
    return gs, M


RIM_REP = 3                                           # decal repeats per turn, as in g_rim


def rim_mask(w=1024, h=64):
    """One repeat: length 2 pi .296 / RIM_REP, height .0178 m. Row 0 is the inner edge, the flat wall starts at a third. One quiet group per repeat: a thin
    line that swells into a wedge, two bars in the accent colour; the rest of the rim stays bare."""
    L, H = 2 * math.pi * .296 / RIM_REP, .0178; X, Y = np.meshgrid((np.arange(w) + .5) / w * L, (np.arange(h) + .5) / h * H); M = np.zeros((h, w, 3), np.float32); px = L / w * 1.5; m = .0112
    put = lambda k, *p: over(M, k, raster(p, (), 2 / px)(X, Y))
    put(3, [(.070, m - .0032), (.196, m - .0040), (.2005, m + .0024), (.150, m + .0010)]); put(2, bar4(.2110, m - .0008, .0085, .0064, .7)); put(1, bar4(.2235, m - .0008, .0050, .0064, .7)); return M



def srgb(a): a = np.clip(a, 0, 1); return np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055)


def save_color(a, path, q=90, alpha=None):
    from PIL import Image
    a = srgb(a); a = a if alpha is None else np.concatenate([a, np.clip(alpha, 0, 1)[..., None]], -1); Image.fromarray(np.round(a * 255).astype(np.uint8)).save(path, quality=q, method=6); return path


def plate_image(w=512, h=436):
    """Number plate overlay for fixed print, coverage in alpha: empty, the plate is clean. The rig draws field, panels and number."""
    a = np.zeros((h, w)); return np.stack([a + 1, a + 1, a + 1, a], -1)


def decal(name, fn, nu, nv, out):
    """Curved patch: fn(u, v) -> points (u, v in 0..1 arrays), out(points) -> rough outward directions."""
    U_, V_ = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing='ij'); X = fn(U_, V_); g = grid(X, uv=atlas_uv(name, U_, V_), angle=60); n, _ = face_normals(g.V, g.F)
    if (n * out(g.V[g.F].mean(1))).sum() < 0: raise SystemExit(f'decal {name}: u x v must point outwards')
    return g.tint((1, 1, 1))


def d_can():
    """Reservoir label, once per side, along the can."""
    c = np.array([.0462, 0, .0555]); r = .01962; w, h = PATCH['can'][:2]; out = []
    for sg in (1, -1): out.append(shk(decal('can', lambda u, v: np.stack([c[0] + r * np.sin((v - .5) * h / r), sg * r * np.cos((v - .5) * h / r), c[2] + sg * (u - .5) * w], -1), 1, 5, lambda p: p * [0, 1.0, 0])))
    return cat(out)


def d_crank():
    w, h = PATCH['crank'][:2]; z = lambda x: .0842 + .0400 * (x - .045) + .0005
    g = decal('crank', lambda u, v: np.stack([.0480 + u * w, (v - .5) * h, z(.0480 + u * w)], -1), 1, 1, lambda p: np.tile([0, 0, 1.0], (len(p), 1))); return cat([g, g.copy().xf(np.diag([-1, 1, -1.0]))])


def d_bar():
    """Marks on the bar left and right of the stem, seen from the saddle."""
    w, h = PATCH['bar'][:2]; out = []
    for sg in (1, -1):
        def fn(u, v):
            z = sg * (.1050) + (u - .5) * w; q = np.array([bar_at(k)[0] for k in z.ravel()]).reshape(*z.shape, 3); r = np.interp(np.abs(z), [.034, .100, .125], [.0175, .0122, .0111]) + .00025; a = math.radians(118) - (v - .5) * h / r
            return q + np.stack([r * np.cos(a), r * np.sin(a), 0 * r], -1)
        out.append(decal('bar', fn, 7, 3, lambda p: np.tile([math.cos(math.radians(118)), math.sin(math.radians(118)), 0], (len(p), 1))))
    return cat(out)


def d_fender():
    w, h = PATCH['fender'][:2]
    return fk(decal('fender', lambda u, v: fender_pt(109.5 - (v - .5) * h / FEN_R * 180 / math.pi, (u - .5) * w / np.interp(109.5 - (v - .5) * h / FEN_R * 180 / math.pi, [98, 110, 124], [.0425, .0440, .0400]), .0005), 8, 5, lambda p: np.tile([0, 1.0, 0], (len(p), 1))))



# ---- the atlas pictures ------------------------------------------------------------------------------------------------
class Art:
    """One patch while it is being drawn. X to the right, Y up, both in metres; c linear colour, r roughness, m metalness, z height in metres."""

    def __init__(s, name, base, rough, metal=0.0):
        x, y, w, h = ATLAS[name]; s.name, (s.W, s.H, _) = name, PATCH[name]; s.X, s.Y = np.meshgrid((np.arange(w) + .5) / w * s.W, (h - np.arange(h) - .5) / h * s.H); s.px = s.W / w
        s.c = np.tile(np.array(bkit.lin(base)), (h, w, 1)); s.r, s.m, s.z, s.a = np.full((h, w), float(rough)), np.full((h, w), float(metal)), np.zeros((h, w)), np.ones((h, w))

    def ink(s, a, col=None, rough=None, metal=None, z=0.0):
        """Coverage a: blends colour, roughness and metalness, adds height."""
        a = np.asarray(a, float)
        if col is not None: s.c += a[..., None] * ((np.array(bkit.lin(col)) if isinstance(col, str) else np.asarray(col, float)) - s.c)
        if rough is not None: s.r += a * (rough - s.r)
        if metal is not None: s.m += a * (metal - s.m)
        s.z += a * z; return s

    def mask(s, polys, x=0.0, y=0.0, holes=()): return raster([np.asarray(q, float) for q in polys], [np.asarray(q, float) for q in holes], 1.5 / s.px)(s.X - x, s.Y - y)

    def put(s, polys, col=None, x=0.0, y=0.0, holes=(), **k): return s.ink(s.mask(polys, x, y, holes), col, **k)

    def cov(s, d): return cover(d, s.px)                                   # signed distance (metres, negative inside) -> coverage


def art_tyre(i):
    """Sidewall strip i; Y = 0 at the rim, X clockwise seen from the right. Moulded ribs and blocks and one thin line."""
    p = Art(f'tyre{i}', '#36373a', .84); hot, dim, line = '#a9abad', '#5b5d61', '#4a4b4f'; X, Y = p.X, p.Y
    for y in (.0035, .0275): p.ink(p.cov(np.abs(Y - y) - .0005), line, z=.0004)                                  # moulding lines
    k = np.sin(X / p.W * 2 * math.pi * 60) > .2; p.ink(p.cov(np.abs(Y - .0368) - .0011) * k * .55, dim)
    p.ink(p.cov(np.abs(Y - .0252) - .00045), '#85878a', z=.0002); a, b = .0070, .0222; m, h = (a + b) / 2, b - a
    if i % 2 == 0:                                                          # raised blocks, tone on tone: one long dagger and shorter ones behind it
        p.put([[(.030, a), (.150, a), (.159, b), (.100, b)]], dim, z=.0006); p.put(ticks(.1665, m, .0092, h, .0145, 5, .6, .16), dim, z=.0006)
    else:                                                                   # ribs
        q = X - .6 * (Y - m); c = (np.floor(q / .0052) + .5) * .0052; e = np.interp(c, [0, .06, p.W - .06, p.W], [.15, .55, .55, .15]) * .0052; top = np.interp(c, [0, .5 * p.W, p.W], [h / 2, h * .28, h / 2]); p.ink(p.cov(np.maximum(np.abs(q - c) - e / 2, np.abs(Y - m) - top)), line, z=.0005)
    return p


def art_knob(i):
    """Knob tops: X along the rolling direction, Y outwards. Worn, lighter edges, a leading edge ground down, open sipes."""
    p = Art(f'knob{i}', '#37383a', .88); X, Y = p.X, p.Y; e = np.minimum(np.minimum(X, p.W - X), np.minimum(Y, p.H - Y)); rng = np.random.default_rng(3 + i); from_ = np.clip(1 - e / .0014, 0, 1)
    p.c *= (1 + .10 * (rng.random(X.shape) - .5))[..., None]; p.ink(from_ * .75, '#57585b', .80, z=-.0004); p.ink(np.clip(1 - (p.W - X) / .0045, 0, 1) * .35, '#57585b')
    cuts = [np.maximum(np.abs(X - p.W * q), .0012 - Y) for q in (.35, .64)] if i == 0 else [np.maximum(np.abs(Y - p.H * .50), np.abs(X - p.W * .46) - p.W * .36)]
    for d in cuts: p.ink(p.cov(d - .00050), '#0c0c0d', .95, z=-.0012)
    return p


def art_rotor():
    """An eighth of the brake track; Y = radius - ROT0. Used steel, drilled in slanted rows of three with a slot between the rows."""
    p = Art('rotor', '#9c9fa4', .32, 1.0); X, Y = p.X, p.Y; rng = np.random.default_rng(5); n = p.X.shape[0]; ring_ = np.interp(np.arange(n), np.arange(0, n, 1.7), rng.normal(0, 1, len(np.arange(0, n, 1.7))))[:, None]
    p.c *= (1 + .10 * ring_)[..., None]; p.r += .05 * ring_; p.z += .00001 * ring_; p.ink(np.clip((.0052 - Y) / .0010, 0, 1), '#5a5d62', .46)                                                # turned shoulder outside the pads' reach
    s = p.W / 4; d = np.full(X.shape, 9.0)
    for y, r, off in ((.0076, .0018, .00), (.0122, .0021, .20), (.0168, .0018, .40)): q = np.mod(X - off * s + s / 2, s) - s / 2; d = np.minimum(d, np.hypot(q, Y - y) - r)
    u = np.mod(X - .62 * s - (Y - .0095) * .55 + s / 2, s) - s / 2; d = np.minimum(d, np.hypot(u, np.maximum(np.abs(Y - .0105) - .0030, 0)) - .0010)
    p.ink(p.cov(d - .0005) * .6, '#3b3d41'); p.a = p.cov(-d); return p


def art_link():
    """Chain plate with its two pins; X = 0 at the left end."""
    p = Art('link', '#8c8f95', .34, .95); X, Y = p.X - .0045, p.Y - .0045; L = PITCH; h = np.interp(X, [-.0045, 0, L / 2, L, L + .0045], [.0045, .0045, .0034, .0045, .0045]); e = np.minimum(h - np.abs(Y), np.minimum(np.where(X < 0, .0045 - np.hypot(X, Y), 9), np.where(X > L, .0045 - np.hypot(X - L, Y), 9)))
    p.ink(np.clip(1 - e / .0007, 0, 1), '#c6c9cd', .24, z=-.0002)
    for x in (0, L): d = np.hypot(X - x, Y); p.ink(p.cov(np.abs(d - .0023) - .0003), '#34363a', .5); p.ink(p.cov(d - .0019), '#b9bcc1', .22, z=.0002); p.ink(p.cov(d - .0008), '#6d7075')
    return p


CREAM, GREY = '#e9e7e0', '#85888d'                      # fixed colours of the small marks: neutral, so they go with every paint scheme


def art_saddle():
    """Cover of the saddle; X = 0 at the tail, Y = middle of the patch on the centre line."""
    p = Art('saddle', '#26272a', .62); X, Y = p.X, p.Y; v = np.abs(Y - p.H / 2); cv = lambda pts: np.interp(X, *np.array(pts).T)
    inner = cv([(0, .012), (.02, .029), (.05, .0335), (.085, .0245), (.13, .0140), (.18, .0105), (.215, .0085), (.236, .0040)]); outer = cv([(0, .028), (.02, .052), (.05, .0600), (.085, .0460), (.13, .0290), (.18, .0225), (.215, .0185), (.236, .0110)])

    p.ink(p.cov(outer - v), '#303236', .50)                                                                              # smooth side panels
    for q in (inner, outer): p.ink(p.cov(np.abs(v - q) - .0009), '#17181a', .8, z=-.0004); p.ink(p.cov(np.abs(v - q + .0024) - .00028) * (np.mod(X, .0042) < .0027), '#8d8f93', .7, z=.0002)       # seams and stitches
    s = .0052; q = np.hypot(np.mod(X + .5 * s * np.mod(np.floor((Y - p.H / 2) / (s * .866) + .5), 2), s) - s / 2, np.mod(Y - p.H / 2 + s * .433, s * .866) - s * .433); hole = p.cov(q - .00085) * (v < inner - .0032) * (X > .062) * (X < .218)
    p.ink(hole, '#0f1011', .9, z=-.0006); up = lambda ps, sg=1: [np.array([[w[1], sg * w[0]] for w in q_]) for q_ in ps]          # drawn upright as seen from behind
    for sg in (1, -1): p.put(up([[(.0165, .011), (.0205, .011), (.0372, .052), (.0360, .052)]], sg), '#5a5d62', 0, p.H / 2, rough=.45, z=.0004); p.put(up([[(.0228, .011), (.0246, .011), (.0345, .034)]], sg), CREAM, 0, p.H / 2, rough=.5)
    return p.put(up(bolt_mark(.0100), -1), CREAM, .0300, p.H / 2, rough=.5)


def art_grip():
    """X along the bar from the inside, Y once around (0 = towards the top)."""
    p = Art('grip', '#26272a', .80); X, Y = p.X, p.Y; s = .0066; a, b = np.mod(X + Y, s) - s / 2, np.mod(X - Y, s) - s / 2; dia = np.minimum(np.abs(a), np.abs(b)); palm = p.cov(np.abs(Y - p.H * .25) - p.H * .235)
    p.ink(palm * p.cov(.0011 - dia) * 1.0, '#303135', .72, z=.0008); rib = p.cov(np.abs(np.mod(X, .0046) - .0023) - .0013); p.ink((1 - palm) * rib, '#303135', .72, z=.0010)
    pad = np.maximum(np.abs(X - p.W * .5) - .0230, np.abs(Y - p.H * .25) - .0066); p.ink(p.cov(pad), '#1d1e20', .7, z=-.0002); return p.put(ticks(p.W * .5 - .0150, p.H * .25, .0045, .0080, .0075, 5, .7), '#303135', rough=.66, z=.0009)


def art_dtg():
    """Down tube guard: raised pads; X = 0 under the bottom bracket."""
    p = Art('dtg', '#242527', .78); X, Y = p.X, p.Y - p.H / 2; L = .046; u = X - np.abs(Y) * .55; q = np.mod(u, L) - L / 2; w = np.interp(X, [0, .04, .10, .17, .30, .36], [.022, .024, .040, .046, .040, .018])
    d = np.maximum(np.abs(q) - L * .40, np.abs(Y) - w); mid = np.abs(Y) - .0016; d = np.maximum(d, -mid); p.ink(np.clip(.5 - d / .0016, 0, 1), '#2f3033', .66, z=.0016)
    for k in (-.30, 0, .30): p.ink(np.clip(.5 - (np.abs(q - k * L * .8) - .0011) / .0008, 0, 1) * (d < -.004), '#1c1d1f', .85, z=-.0009)
    return p


def art_stay():
    """Chainstay guard: transverse ribs with a smooth middle strip."""
    p = Art('stay', '#242527', .80); X, Y = p.X, p.Y - p.H / 2; L = .0150; q = np.mod(X, L) - L / 2; e = np.minimum(X, p.W - X); d = np.maximum(np.abs(q) - L * .33, np.abs(Y) - .0135 + np.abs(q) * .3)
    return p.ink(np.clip(.5 - d / .0012, 0, 1) * (e > .008), '#323337', .68, z=.0022)


def art_can():
    """Reservoir: a broken slash and a small volume scale."""
    p = Art('can', '#26272a', .30); p.put([[(.0050, .0128), (.0360, .0128), (.0392, .0168)]], CREAM).put([bar4(.0420, .0148, .0040, .0040, .8)], CREAM); p.put([[(.0120, .0085), (.0330, .0085), (.0356, .0112)]], GREY)
    for i in range(9): p.put([bar4(.0090 + i * .0042, .0046, .0005, .0032 if i % 4 == 0 else .0018, 0)], GREY)
    return p


def art_bar():
    """Handlebar: a thin slash towards the grip and the scale for cutting it to length."""
    p = Art('bar', BLK, .40); p.put([[(.0140, .0042), (.0480, .0042), (.0500, .0066)]], CREAM); p.put(ticks(.0535, .0054, .0022, .0024, .0040, 2, .8, .3), CREAM)
    for i in range(6): p.put([bar4(.0720 + i * .0030, .0054, .0004, .0040 if i % 5 == 0 else .0024, 0)], GREY)
    return p


def art_crank():
    p = Art('crank', '#17181a', .22); p.put(bolt_mark(.0076), CREAM, .0085, .0056); p.put([[(.0190, .0040), (.0480, .0040), (.0504, .0072)]], CREAM); return p.put(ticks(.0550, .0056, .0030, .0032, .0052, 2, .7, .35), GREY)


def art_fender():
    """Two slashes that run together towards the tip, mirrored about the ridge."""
    p = Art('fender', BLK, .50)
    for sg in (1, -1): f = lambda q: [[(p.W / 2 + sg * x, y) for x, y in q]]; p.put(f([(.0110, .066), (.0290, .066), (.0045, .006)]), CREAM); p.put(f([(.0040, .066), (.0080, .066), (.0030, .032)]), GREY)
    return p


def parts_images():
    """Base colour, glTF occlusion-roughness-metalness and normal map of the atlas, each (n, n, 3), the first one in linear light; and its alpha."""
    n = ATLAS_N; base, orm, nor = np.tile(np.array(bkit.lin(BLK)), (n, n, 1)), np.tile([1.0, .5, 0.0], (n, n, 1)), np.tile([.5, .5, 1.0], (n, n, 1)); alpha = np.ones((n, n)); used = set()
    def paste(name, c, r, m, z, px, a=None):
        x, y, w, h = ATLAS[name]; gy, gx = np.gradient(z, px) if z.any() else (np.zeros_like(z), np.zeros_like(z)); k = np.sqrt(1 + gx * gx + gy * gy); nn = np.stack([.5 - .5 * gx / k, .5 + .5 * gy / k, .5 + .5 / k], -1); e = 4; s_ = slice(y - e, y + h + e), slice(x - e, x + w + e)
        q = lambda a: np.pad(a, ((e, e), (e, e)) + ((0, 0),) * (a.ndim - 2), mode='edge'); base[s_] = q(c); orm[s_] = q(np.stack([np.ones_like(r), r, m], -1)); nor[s_] = q(nn); used.add(name)
        if a is not None: alpha[s_] = q(a)
    for f, (r, m) in FIN.items(): paste('fin_' + f, np.ones((4, 4, 3)), np.full((4, 4), r), np.full((4, 4), float(m)), np.zeros((4, 4)), 1)
    for p in [*(art_tyre(i) for i in range(4)), art_knob(0), art_knob(1), art_rotor(), art_link(), art_saddle(), art_grip(), art_dtg(), art_stay(), art_can(), art_bar(), art_crank(), art_fender()]: paste(p.name, np.clip(p.c, 0, 1), np.clip(p.r, .04, 1), np.clip(p.m, 0, 1), p.z, p.px, p.a)
    if used != set(ATLAS): raise SystemExit(f'atlas patches without a picture: {set(ATLAS) - used}')
    return base, orm, nor, alpha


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
    'JockeyG': ('DerCage', (*DG, 0)),
    'JockeyT': ('DerCage', (*DT_, 0)),
    'Idler': ('Bike', (*P, 0)),
    'Crank': ('Bike', (0, 0, 0)),
    'PedalR': ('Crank', (.165, 0, .150)),
    'PedalL': ('Crank', (-.165, 0, -.150)),
    'Chain': ('Bike', (0, 0, 0)),
    'Hoses': ('Bike', (0, 0, 0)),
    'saddle': ('Frame', (-.2150, .5210, 0)),
    'Steer': ('Bike', (*Q(.7045)[:2], 0)),
    'ForkUpper': ('Steer', (*Q(.7045)[:2], 0)),
    'ForkLower': ('Steer', (*FA, 0)),
    'FrontWheel': ('ForkLower', (*FA, 0)),
    'LeverR': ('ForkUpper', tuple(lv(.2500, .0425))),                       # brake levers, turning about LN: the rig pulls them
    'LeverL': ('ForkUpper', tuple(lv(.2500, .0425) * [1, 1, -1])),
    'gripR': ('Steer', (.4550, .7000, .3350)),
    'gripL': ('Steer', (.4550, .7000, -.3350)),
    'plate': ('ForkUpper', tuple(Q(PL_C[1], PL_C[0]))),
    'NumberPlate': ('ForkUpper', tuple(Q(BART, BARW))),                    # turns about the bar: the rig folds it up when the bars spin past the frame
    'ShockSpring': ('ShockBody', (*(U + SH_D * SPRING0), 0), math.atan2(-SH_D[1], -SH_D[0]) - math.pi / 2),       # local +Y points up the shock
}
MATS = {                                              # name: (base colour, roughness, metalness)
    'PAINT_Frame': ('#ffffff', .30, 0.0),
    'PAINT_Fork': ('#ffffff', .32, 0.0),
    'PAINT_Rim': ('#ffffff', .42, 0.0),
    'PAINT_Accent': ('#ffffff', .30, 0.85),
    'PAINT_Spring': ('#ffffff', .34, 0.0),
    'PAINT_Stanchion': ('#ffffff', .16, 1.0),         # polished fork tubes, coloured by the paint of the bike
    'Parts': ('#ffffff', 1.0, 1.0),                   # hardware, everything named in FIN: roughness and metalness come from the atlas
    'Rotor': ('#ffffff', 1.0, 1.0),                   # brake tracks: the same atlas, its alpha cuts the holes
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
    yield 'Frame', 'Black', g_frame_black().tint(BLK)


@part('swingarm')
def p_swing():
    yield 'Swingarm', 'PAINT_Frame', g_swing()
    yield 'Swingarm', 'Ano', cat([g_dropouts(), g_brake_bracket()]).tint(ANO)
    yield 'Swingarm', 'Metal', cat([g_dropout_bolts(), g_bracket_bolts()])


@part('linkage')
def p_linkage():
    yield 'Rocker', 'PAINT_Accent', g_rocker()
    yield 'Rocker', 'Metal', g_rocker_bolts()
    yield 'Link', 'Black', cat([g_dogbone().tint(BLK), g_link_bolts()])


@part('shock')
def p_shock():
    yield 'ShockBody', 'Black', cat([cat([g_shock_head(), g_shock_dark()]).tint(BLK), d_can()])
    yield 'ShockBody', 'PAINT_Accent', g_shock_accent()
    yield 'ShockSpring', 'PAINT_Spring', g_spring()
    yield 'ShockShaft', 'Metal', g_shaft()
    yield 'ShockShaft', 'Rubber', g_bumper().tint('#e8b21c')


def wheel(node, c, hubg, zr, zl, rot_z):
    sp, ni, el, hd, hole = spokes(zr, zl)
    yield node, 'Rubber', at(cat([g_casing(), g_knobs()]), c)
    yield node, 'PAINT_Rim', at(g_rim(), c)
    yield node, 'Ano', at(hubg, c)
    yield node, 'Metal', at(cat([sp.tint('#3f4145'), el.tint('#3f4145'), ni.tint(ALU), hd.tint('#a5a9ae')]), c)
    yield node, 'Rotor', at(g_rotor().move((0, 0, rot_z)), c)
    yield node, 'Ano', at(g_rotor_carrier().move((0, 0, rot_z)).tint('#393a3e'), c)
    yield node, 'Brushed', at(g_rotor_bits().move((0, 0, rot_z)).tint('#8d9095'), c)


@part('wheels')
def p_wheels():
    yield from wheel('RearWheel', A, g_hub_r(), .0320, -.0394, -.0630)
    yield from wheel('FrontWheel', FA, g_hub_f(), .0400, -.0275, -.0405)
    yield 'Cassette', 'Metal', at(g_cassette(), A)
    yield 'Swingarm', 'Metal', g_axles_r().tint(DARK)


@part('drivetrain')
def p_drive():
    yield 'Crank', 'Gloss', cat([g_crank_black().tint('#17181a'), d_crank()])
    yield 'Crank', 'Metal', cat([g_chainring(), g_crank_metal(), fin(g_crank_accent(), 'Ano', '#5f6166')])
    pd = fin(g_pedal(), 'Ano', '#434549'); pin = g_pedal_pins(); r = cat([pd, pin]); l = r.copy().xf(np.diag([1, 1, -1.0]))
    yield 'PedalR', 'Metal', r.move((.165, 0, .150))
    yield 'PedalL', 'Metal', l.move((-.165, 0, -.150))
    yield 'Idler', 'Metal', g_idler()
    yield 'Idler', 'Satin', g_idler_hub()
    yield 'Idler', 'PAINT_Accent', g_idler_disc()
    yield 'Frame', 'Black', cat([cat([g_guide(), g_idler_guard()]).tint(BLK), g_chain_guides().tint('#1a1b1d')])
    yield 'Frame', 'Metal', cat([g_guide_bolts(), g_pivot_bolt()])
    yield 'Swingarm', 'Satin', g_derailleur()
    yield 'Swingarm', 'Metal', g_derailleur_bits()
    yield 'DerCage', 'Metal', g_cage()
    yield 'JockeyG', 'Metal', jockey(DG)
    yield 'JockeyT', 'Metal', jockey(DT_)


@part('saddle')
def p_saddle():
    yield 'Frame', 'Black', cat([g_saddle(), g_saddle_clamp()])
    yield 'Frame', 'PAINT_Accent', g_saddle_trim()
    yield 'Frame', 'Metal', g_collar_bolt()
    yield 'Frame', 'Metal', g_saddle_rails().tint('#b5ada2')


@part('brakes')
def p_brakes():
    cal, fins = fin(g_caliper(), 'Ano', ANO), g_caliper_fins()
    yield 'Swingarm', 'Ano', cal.copy().xf(*CAL_R)
    yield 'Swingarm', 'Metal', fins.copy().xf(*CAL_R)
    yield 'ForkLower', 'Ano', cal.copy().xf(*CAL_F)
    yield 'ForkLower', 'Metal', fins.copy().xf(*CAL_F)
    yield 'ForkLower', 'PAINT_Fork', g_front_mount()
    yield 'ForkLower', 'Black', g_lower_hose().tint('#18191b')
    yield 'ForkUpper', 'Black', g_crown_clip().tint(BLK)
    yield 'Swingarm', 'Black', g_swing_lines().tint('#18191b')
    yield 'Hoses', 'Black', g_hoses().tint('#18191b')


@part('guards')
def p_guards():
    yield 'Frame', 'Rubber', cat([g_dt_guard(), g_ports().tint('#242527')])
    yield 'Swingarm', 'Rubber', g_stay_guard()


@part('fork')
def p_fork():
    yield 'ForkLower', 'PAINT_Fork', g_lowers()
    yield 'ForkLower', 'Black', cat([g_lowers_black().tint(BLK), d_fender()])
    yield 'ForkLower', 'Metal', g_lowers_metal()
    yield 'ForkUpper', 'Ano', g_crowns().tint(ANO)
    yield 'ForkUpper', 'Rubber', g_bumpers().tint('#1f2022')
    yield 'ForkUpper', 'PAINT_Stanchion', g_stanchions()
    yield 'ForkUpper', 'Metal', g_crown_bolts()
    yield 'ForkUpper', 'Ano', g_fork_caps()
    yield 'ForkUpper', 'PAINT_Accent', g_fork_accent()


@part('cockpit')
def p_cockpit():
    yield 'ForkUpper', 'Ano', g_stem().tint(ANO)
    yield 'ForkUpper', 'Satin', cat([g_bar().tint(BLK), d_bar()])
    yield 'ForkUpper', 'Ano', g_lever_body()
    yield 'ForkUpper', 'Black', g_shifter().tint(BLK)
    yield 'ForkUpper', 'Rubber', g_grips()
    yield 'ForkUpper', 'Rubber', g_grip_ends()
    yield 'ForkUpper', 'PAINT_Accent', g_grip_rings()
    yield 'ForkUpper', 'Metal', cat([g_lever_bits(), g_stem_bolts()])
    b = g_lever_blade().tint(ANO); z = b.V[b.F][..., 2].mean(1)
    for n, m in (('LeverR', z > 0), ('LeverL', z < 0)): yield n, 'Ano', Geo(b.V, b.F[m], b.N[m], None, b.C)
    yield 'NumberPlate', 'Plate', g_plate()
    yield 'NumberPlate', 'Black', g_plate_back()


def assemble(names):
    """All pieces, joined per node and material. Finishes (FIN) become the material 'Parts'."""
    bucket = {}
    for n in names:
        for node, mat_, g in PARTS[n]():
            if mat_ in FIN: g, mat_ = on_finish(g, mat_), 'Parts'
            bucket.setdefault((node, mat_), []).append(g)
    return {k: cat(v) for k, v in bucket.items()}


# ======================================================================================================================
# Finish: drop faces nobody can see, bake ambient occlusion into the vertex colours, lay out paint, write the GLB
# ======================================================================================================================
CLUSTERS = [('Frame', 'Swingarm', 'Rocker', 'Link', 'ShockBody', 'ShockShaft', 'ShockSpring', 'Idler'), ('ForkUpper', 'ForkLower', 'NumberPlate', 'LeverR', 'LeverL'), ('RearWheel', 'Cassette'), ('FrontWheel',), ('Crank',), ('PedalR',), ('PedalL',), ('DerCage', 'JockeyG', 'JockeyT')]


def bvh_of(gs):
    from mathutils.bvhtree import BVHTree
    g = cat([Geo(q.V, q.F, np.zeros((len(q.F), 3, 3))) for q in gs]); return BVHTree.FromPolygons(g.V.tolist(), g.F.tolist(), all_triangles=True)


def fib_dirs(n):
    """Cosine-weighted directions around +z."""
    i = np.arange(n) + .5; r = np.sqrt(i / n); a = i * math.pi * (3 - math.sqrt(5)); return np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - i / n)], 1)


def frames(N):
    up = np.where(np.abs(N[:, 1:2]) < .9, [[0, 1.0, 0]], [[1.0, 0, 0]]); X = np.cross(up, N); X /= np.linalg.norm(X, axis=1, keepdims=True); return X, np.cross(N, X)


BARY = np.array([(1, 1, 1), (.82, .06, .06), (.06, .82, .06), (.06, .06, .82), (.48, .48, .04), (.04, .48, .48), (.48, .04, .48)]); BARY /= BARY.sum(1, keepdims=True)


def drop_hidden(gs):
    """Per Geo the indices of the triangles from which a ray leaves the rigid group; the others (bolt bottoms, tube ends inside other parts ...)
    can go. A quick look first, a thorough one (7 points x 90 rays) at whatever seems hidden, so that narrow gaps do not turn into holes."""
    from mathutils import Vector
    tree = bvh_of(gs); rc = tree.ray_cast; out = []
    for g in gs:
        X = g.V[g.F]; N, ar = face_normals(g.V, g.F); T_, B_ = frames(N); keep = np.zeros(len(g.F), bool) if g.keep is None else g.keep.copy()
        for bary, n in ((BARY[:4], 22), (BARY, 90)):
            D = fib_dirs(n); todo = np.flatnonzero(~keep & (ar > 1e-12)); pts = np.einsum('pk,mkj->mpj', bary, X[todo]) + N[todo][:, None] * 2e-4; dirs = D[None, :, :1] * T_[todo][:, None] + D[None, :, 1:2] * B_[todo][:, None] + D[None, :, 2:] * N[todo][:, None]
            for i, ps, ds in zip(todo.tolist(), pts.tolist(), dirs.tolist()):
                for p in ps:
                    p = Vector(p)
                    if any(rc(p, d)[0] is None for d in ds): keep[i] = True; break
        out.append(np.flatnonzero(keep & (ar > 1e-12)))
    return out


def ao_corners(gs, occ, n=44, far=.10):
    """Ambient occlusion per triangle corner, (m,3) in 0..1."""
    from mathutils import Vector
    tree = bvh_of(occ); D = fib_dirs(n); out = []
    for g in gs:
        P_, N = g.V[g.F].reshape(-1, 3), g.N.reshape(-1, 3); key = np.round(np.c_[P_ / 2e-5, N * 12]).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); p, nn = P_[first], N[first]
        T_, B_ = frames(nn); dirs = D[None, :, :1] * T_[:, None] + D[None, :, 1:2] * B_[:, None] + D[None, :, 2:] * nn[:, None]; o = p + nn * 6e-4; rc = tree.ray_cast; a = np.empty(len(p))
        for i, (q, ds) in enumerate(zip(o.tolist(), dirs.tolist())):
            q = Vector(q); s_ = 0.0
            for d in ds:
                h = rc(q, d, far)[3]
                if h is not None: s_ += 1 - h / far
            a[i] = 1 - s_ / n
        F = inv.ravel().reshape(-1, 3); e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])      # some smoothing between neighbours
        for _ in range(5): w = np.bincount(e[:, 0], minlength=len(a)); a = .5 * a + .5 * np.bincount(e[:, 0], a[e[:, 1]], minlength=len(a)) / np.maximum(w, 1)
        out.append(a[F])
    return out


def finish(bucket):
    """Hidden faces per rigid node, then occlusion per group of neighbours. Every step is cached on its own geometry, so a change to one
    part only costs its own groups, and --warm can stop between two steps."""
    keys = sorted(bucket); out = {}
    def step(tag, fns, ks, gs, make):
        h = hashlib.sha1(''.join(inspect.getsource(f) for f in fns).encode())
        for k, g in zip(ks, gs): h.update(repr(k).encode()); h.update(np.round(g.V, 7).tobytes()); h.update(g.F.tobytes()); h.update(b'' if g.keep is None else g.keep.tobytes())
        path = os.path.join(CACHE, f'{tag}_{h.hexdigest()[:16]}.npz')
        if not os.path.exists(path):
            if DEADLINE[0] and time.time() - T0 > DEADLINE[0]: raise OutOfTime(f'{tag} {ks[0][0]}')
            r = make(); os.makedirs(CACHE, exist_ok=True); np.savez(path + '.tmp.npz', *r); os.replace(path + '.tmp.npz', path); log(f'  {tag}: {", ".join(dict.fromkeys(k[0] for k in ks))}')
        with np.load(path) as z: return [z[f'arr_{i}'] for i in range(len(ks))]
    for node in dict.fromkeys(k[0] for k in keys):
        ks = [k for k in keys if k[0] == node]; gs = [bucket[k] for k in ks]
        if node in ('Hoses', 'Chain'): out.update(zip(ks, gs)); continue
        for k, g, i in zip(ks, gs, step('hidden', (drop_hidden, fib_dirs), ks, gs, lambda: drop_hidden(gs))): out[k] = Geo(g.V, g.F[i], g.N[i], None if g.UV is None else g.UV[i], g.C)
    for cl in CLUSTERS:
        ks = [k for k in keys if k[0] in cl]; gs = [out[k] for k in ks]
        if not ks: continue
        for g, a in zip(gs, step('occlusion', (ao_corners, fib_dirs), ks, gs, lambda: [a.astype(np.float32) for a in ao_corners(gs, gs)])):
            a = np.clip(a.astype(float), 0, 1); a = .27 + .73 * a ** 1.15; C = np.ones((len(g.F), 3, 3)) if g.C is None else g.C[g.F]; g.C = C * a[..., None]
    return out


RIG = {  # everything bikeRig.js needs to know; written into the GLB as extras of the node 'Bike'
    **{k: [round(float(q), 5) for q in v] for k, v in dict(P=P, T=T, S=S, R=R, U=U, M=M, A=A, FA=FA, SU=SU, HT=Q(.7045)[:2]).items()}, 'lever': [round(float(q), 5) for q in LN], 'spring': [SPRING0, round(SPRING1, 5)],
    'chain': {'pitch': PITCH, 'links': N_LINKS, 'z': ZC, 'ring': N_RING, 'cog': N_COG, 'idler': N_IDLER, 'jockey': N_JOCKEY, 'guide': [round(float(q), 5) for q in DG], 'cage': [CAGE_L, round(CAGE_A + CAGE_DA, 6)], 'inner': [.72, CHAIN_DARK]},
    'hoses': [{'a': a, 'b': b, 'r': r, 'p': [[round(float(v), 5) for v in q] for q in p]} for a, b, r, p in HOSES.values()], 'rest': [[round(float(v), 5) for v in Q(.6250, .0900, .0100)], [round(float(v), 5) for v in Q(.5760, .0420, .0150)]],
}


def write_glb(path, bucket, tex, chain):
    """Minimal glTF writer: every node with its pivot, one primitive per material, plain accessors, WebP textures, the chain as instances."""
    import json, struct
    blob = bytearray(); views, accs = [], []
    def view(b, target=None):
        while len(blob) % 4: blob.append(0)
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(b), **({'target': target} if target else {})}); blob.extend(b); return len(views) - 1
    CT = {np.dtype(np.float32): 5126, np.dtype(np.uint16): 5123, np.dtype(np.uint32): 5125, np.dtype(np.uint8): 5121}
    def acc(a, target=None, norm=False, mm=False):
        a = np.ascontiguousarray(a); d = {'bufferView': view(a.tobytes(), target), 'componentType': CT[a.dtype], 'count': len(a), 'type': 'SCALAR' if a.ndim == 1 else f'VEC{a.shape[1]}'}
        if norm: d['normalized'] = True
        if mm: d['min'], d['max'] = a.min(0).tolist(), a.max(0).tolist()
        accs.append(d); return len(accs) - 1
    images, textures, mats, mid, tid = [], [], [], {}, {}
    for m in MATS:
        if not any(k[1] == m for k in bucket) and not (chain and m == 'Parts'): continue
        c, r, k = MATS[m]; pbr = {'baseColorFactor': [*[round(float(v), 5) for v in bkit.lin(c)[:3]], 1], 'metallicFactor': k, 'roughnessFactor': r}; d = {'name': m, 'pbrMetallicRoughness': pbr}
        for slot, file in tex.get(m, {}).items():
            if file not in tid:
                images.append({'mimeType': 'image/webp', 'name': os.path.basename(file)[:-5], 'bufferView': view(open(file, 'rb').read())}); textures.append({'sampler': 0, 'extensions': {'EXT_texture_webp': {'source': len(images) - 1}}}); tid[file] = len(textures) - 1
            (d if slot == 'normalTexture' else pbr)[slot] = {'index': tid[file]}
        if m == 'Rotor': d.update(alphaMode='MASK', alphaCutoff=.5)
        mid[m] = len(mats); mats.append(d)
    def prim(g, m, o, R3):
        P_ = ((g.V[g.F] - o) @ R3).reshape(-1, 3).astype(np.float32); N = (g.N @ R3).reshape(-1, 3); N = np.round(N, 3).astype(np.float32); C = np.ones((len(g.F), 3, 3)) if g.C is None else (g.C[g.F] if g.C.ndim == 2 else g.C); dark = m == 'Parts'
        q = 65535 if dark else 255; C = np.round(np.clip(C.reshape(-1, 3), 0, 1) * q).astype(np.uint16 if dark else np.uint8); C = np.c_[C, np.full(len(C), q, C.dtype)]
        cols = [np.round(P_ / 1e-6).astype(np.int64), np.round(N * 1000).astype(np.int64), C.astype(np.int64)]; UV = None
        if m in tex:
            UV = g.UV.reshape(-1, 2) if g.UV is not None else np.full((len(P_), 2), np.nan); bad = np.isnan(UV[:, 0])
            if bad.any(): raise SystemExit(f'{m}: {bad.sum()} corners without uvs')
            UV = np.round(UV * 65535).astype(np.uint16) if UV.min() >= 0 and UV.max() <= 1 else UV.astype(np.float32); cols.append(np.round(UV.astype(float) * (1 if UV.dtype == np.uint16 else 1e5)).astype(np.int64))
        _, first, inv = np.unique(np.concatenate(cols, 1), axis=0, return_index=True, return_inverse=True); order = np.argsort(first); rank = np.empty(len(order), int); rank[order] = np.arange(len(order)); first = first[order]; idx = rank[inv.ravel()]
        F = idx.reshape(-1, 3); F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]; stat[0] += len(F); stat[1] += len(first)
        at = {'POSITION': acc(P_[first], 34962, mm=True), 'NORMAL': acc(N[first] / np.linalg.norm(N[first], axis=1, keepdims=True), 34962)}
        if UV is not None: at['TEXCOORD_0'] = acc(UV[first], 34962, norm=UV.dtype == np.uint16)
        at['COLOR_0'] = acc(C[first], 34962, norm=True); return {'attributes': at, 'indices': acc(F.ravel().astype(np.uint16 if len(first) < 65536 else np.uint32), 34963), 'material': mid[m]}
    stat = [0, 0, 0]; names = list(NODES); nodes, meshes = [], []
    for n in names:
        parent, o, rot = (*NODES[n], 0.0)[:3]; k, s_ = math.cos(rot), math.sin(rot); R3 = np.array([[k, -s_, 0], [s_, k, 0], [0, 0, 1.0]]); po = np.array(NODES[parent][1], float) if parent else np.zeros(3)
        d = {'name': n}; t = np.round(np.array(o, float) - po, 6)
        if n == 'Bike': d['extras'] = {'rig': RIG}
        if t.any(): d['translation'] = t.tolist()
        if rot: d['rotation'] = [0, 0, round(math.sin(rot / 2), 7), round(math.cos(rot / 2), 7)]
        ps = sorted((k_ for k_ in bucket if k_[0] == n), key=lambda q: list(MATS).index(q[1]))
        if ps: meshes.append({'name': n, 'primitives': [prim(bucket[q], q[1], np.array(o, float), R3) for q in ps]}); d['mesh'] = len(meshes) - 1; stat[2] += len(ps)
        if n == 'Chain' and chain:
            link, T_, Rz, Sc, Cc = chain; one = len(link.F); meshes.append({'name': n, 'primitives': [prim(link, 'Parts', np.zeros(3), np.eye(3))]}); d['mesh'] = len(meshes) - 1; stat[2] += 1; stat[0] += one * (len(T_) - 1)
            Rq = np.stack([0 * Rz, 0 * Rz, np.sin(Rz / 2), np.cos(Rz / 2)], 1); d['extensions'] = {'EXT_mesh_gpu_instancing': {'attributes': {'TRANSLATION': acc(T_.astype(np.float32)), 'ROTATION': acc(Rq.astype(np.float32)), 'SCALE': acc(Sc.astype(np.float32)), '_COLOR_0': acc(Cc.astype(np.float32))}}}
        ch = [names.index(c) for c in names if NODES[c][0] == n]
        if ch: d['children'] = ch
        nodes.append(d)
    ext = (['EXT_texture_webp'] if images else []) + (['EXT_mesh_gpu_instancing'] if chain else [])
    js = {'asset': {'version': '2.0', 'generator': 'bike.py'}, 'scene': 0, 'scenes': [{'name': 'bike_dh', 'nodes': [0]}], 'nodes': nodes, 'meshes': meshes, 'materials': mats, 'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': 0}]}
    if images: js.update(images=images, textures=textures, samplers=[{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}])
    if ext: js['extensionsUsed'] = js['extensionsRequired'] = ext
    while len(blob) % 4: blob.append(0)
    js['buffers'][0]['byteLength'] = len(blob); j = json.dumps(js, separators=(',', ':'), ensure_ascii=False).encode(); j += b' ' * (-len(j) % 4)
    path = path if os.path.isabs(path) else os.path.join(ROOT, path); os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(blob)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
    log(f'{path}: {os.path.getsize(path) / 1024:.0f} KB, {stat[0]} triangles, {stat[1]} vertices, {stat[2]} draw calls')



def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default=','.join(PARTS)); ap.add_argument('--out', default='assets/models/bike_dh.glb')
    ap.add_argument('--warm', type=float, default=0); ap.add_argument('--fast', action='store_true', help='no hidden-face removal, no occlusion'); ap.add_argument('--quad', nargs=3); a = ap.parse_args()
    bkit.reset()
    if a.quad:                                                              # child process of quadflow()
        with np.load(a.quad[0]) as z: r = quadflow_here(z['V'], z['F'], int(a.quad[2]))
        if r: np.savez(a.quad[1], V=r[0], F=r[1])
        return
    if a.warm: DEADLINE[0] = a.warm
    try:
        bucket = assemble(a.parts.split(','))
        if not a.fast: bucket = finish(bucket)
    except OutOfTime as e: log('cache not complete yet, next:', e); return
    if a.warm: log('cache warm'); return
    tmp = os.path.join(CACHE, 'tex'); os.makedirs(tmp, exist_ok=True); tex = {}; f = lambda n: os.path.join(tmp, n + '.webp'); BC = 'baseColorTexture'
    kf = [('Frame', 'PAINT_Frame'), ('Swingarm', 'PAINT_Frame')]
    if all(k in bucket for k in kf): (bucket[kf[0]], bucket[kf[1]]), M = frame_paint(*(bucket[k] for k in kf)); tex['PAINT_Frame'] = {BC: save_mask(M, f('PAINT_Frame'))}
    k = ('ForkLower', 'PAINT_Fork')
    if k in bucket: _, M = fork_paint([bucket[k]]); tex['PAINT_Fork'] = {BC: save_mask(M, f('PAINT_Fork'))}
    if any(k[1] == 'PAINT_Rim' for k in bucket): tex['PAINT_Rim'] = {BC: save_mask(rim_mask(), f('PAINT_Rim'))}
    base, orm, nor, alpha = parts_images(); tex['Parts'] = tex['Rotor'] = {BC: save_color(base, f('Parts'), 92, alpha), 'metallicRoughnessTexture': save_mask(orm, f('Parts_orm')), 'normalTexture': save_mask(nor, f('Parts_normal'))}
    if any(k[1] == 'Plate' for k in bucket):
        from PIL import Image
        Image.fromarray(np.round(plate_image() * 255).astype(np.uint8), 'RGBA').save(f('Plate'), lossless=True, quality=100, method=6, exact=True); tex['Plate'] = {BC: f('Plate')}
    for k in sorted(bucket): print('   ', k, bucket[k].tris)
    write_glb(a.out, bucket, tex, chain_instances() if 'drivetrain' in a.parts else None)
    print('    textures KB:', {os.path.basename(v)[:-5]: os.path.getsize(v) // 1024 for t in tex.values() for v in t.values()})


if __name__ == '__main__': main()
