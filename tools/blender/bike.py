"""The hero downhill bike -> assets/models/bike_dh.glb

    PY=python3      # 3.13 with tools/bake/requirements.txt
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
import os, sys, math, time, json, hashlib, inspect, tempfile, argparse, subprocess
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
    """Bolt of the brake strut, above the edge of the stay."""
    q = lambda x, y: np.array((CAL_R[0] @ np.array([x, y, 0]) + CAL_R[1])[:2]); a = A + .0270 * np.array([math.cos(math.radians(84)), math.sin(math.radians(84))]); d = q(-.0315, -.0200) - a
    return bolt((*(a + d / np.linalg.norm(d) * .0078), -.0858), (0, 0, -1), .0050, .0024, segs=12, tint='#a5a9ae')


@cached
def g_brake_bracket():
    """Post mount of the rear caliper on the left: a slim milled strut from the dropout to the rear post; the front post stands on the seatstay. A turned foot under either."""
    q = lambda x, y: tuple((CAL_R[0] @ np.array([x, y, 0]) + CAL_R[1])[:2]); c = lambda th, r: (A[0] + r * math.cos(math.radians(th)), A[1] + r * math.sin(math.radians(th))); lo, hi = A - .04, A + .14
    f = U2(cap2(q(-.0350, -.0100), q(-.0315, -.0200), .0078, .0074), (cap2(q(-.0315, -.0200), c(84, .0270), .0074, .0104), .010), (cap2(c(84, .0270), c(58, .0330), .0100, .0070), .010)); g = plate(outline(f, lo, hi, tol=.00025), [], -.0862, -.0772, .0013)
    B = np.stack([[*CAL_R[0][:2, 0], 0], [0, 0, 1], [*CAL_R[0][:2, 1], 0]], 1)
    feet = cat([lathe([(0, -.0255 if x > 0 else -.0225), (.0082, -.0255 if x > 0 else -.0225), (.0082, -.0044), (.0074, -.0036), (0, -.0036)], 14, (*q(x, 0), -.0695), B[:, 2], angle=30) for x in (.0365, -.0365)])
    feet.V[:, 2] = np.minimum(feet.V[:, 2], -.0668); return cat([g, feet])        # flat towards the disc: a good millimetre of air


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


def cut_edges(g, col='#7d8085', finish='Metal', ax=(0, 0, 1), lo=.30, hi=.97):
    """The chamfers of a milled piece (faces that lean against its axis) in a finish of their own, as if cut after anodising. The piece must have its colour already."""
    n, _ = face_normals(g.V, g.F); k = np.abs(n @ np.asarray(ax, float)); m = (k > lo) & (k < hi)
    a, b = [Geo(g.V, g.F[s], g.N[s], None if g.UV is None else g.UV[s], g.C) for s in (~m, m)]; return cat([a, fin(Geo(b.V.copy(), b.F, b.N), finish, col)])


def lid(o, holes=(), z0=0.0, z1=.004, cham=.001, up=True, back=False, angle=32.0):
    """plate() with a chamfer on one side only: at z1, or at z0 with up=False. The other side stays open, or gets a plain face with back=True."""
    g = plate(o, holes, z0, z1, cham, angle=angle); s, lo = (1, z0) if up else (-1, z1); n, _ = face_normals(g.V, g.F); k = np.abs(n[:, 2]); low = (g.V[g.F].mean(1)[:, 2] - (z0 + z1) / 2) * s < 0; m = low & (k > .3) & ((k < .99) | (not back)); e = np.abs(g.V[:, 2] - lo - s * min(cham, (z1 - z0) / 2 - 1e-5)) < 1e-6; g.V[e, 2] = lo
    if back:                                             # the plain face reaches to the wall: every corner of it moves to the nearest one of the wall
        q = np.unique(g.F[m]); a, b = q[~e[q]], q[e[q]]; g.V[a] = g.V[b[np.argmin(np.linalg.norm(g.V[a][:, None] - g.V[b][None], axis=2), 1)]]
    return Geo(g.V, g.F[~m]).normals(angle)


def thin(P, tol=.00012):
    """Which rows of a grid (or points of a path, with its radii as further columns) are needed: all others lie within tol on the straight line between their neighbours."""
    P = np.asarray(P, float); P = P.reshape(len(P), -1); w = P.reshape(len(P), -1, P.shape[1] if P.shape[1] < 6 else 3); keep = [0]; i, n = 0, len(P)
    while i < n - 1:
        j = i + 1
        while j + 1 < n:
            d = P[j + 1] - P[i]; t = np.clip(((P[i + 1:j + 1] - P[i]) @ d) / max(d @ d, 1e-18), 0, 1)
            if np.linalg.norm(w[i + 1:j + 1] - (w[i] + t[:, None, None] * (w[j + 1] - w[i])), axis=-1).max() > tol: break
            j += 1
        keep.append(j); i = j
    return np.array(keep)


def box2(c, h, r):
    """2D field of a rounded rectangle."""
    return lambda x, y: np.hypot(np.maximum(np.abs(x - c[0]) - h[0] + r, 0), np.maximum(np.abs(y - c[1]) - h[1] + r, 0)) + np.minimum(np.maximum(np.abs(x - c[0]) - h[0], np.abs(y - c[1]) - h[1]) + r, 0) - r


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
ANO = '#58575b'                                       # black anodised aluminium, for the metallic finishes
FIN = {  # finish: (roughness, metalness)
    'Black': (.50, 0), 'Satin': (.40, 0), 'Cast': (.60, 0), 'Gloss': (.24, 0), 'Rubber': (.84, 0), 'Soft': (.70, 0), 'Metal': (.32, 1), 'Brushed': (.44, 1), 'Polish': (.16, 1), 'Ano': (.36, 1), 'AnoMatt': (.50, 1)}


ATLAS_N, ATLAS_M = 1024, None                          # width of the picture; its height where it is not square


def fin(g, finish, col=None):
    """Finish and colour of a piece that is joined with others; both stay when the whole is given another finish later (tint() would still replace the colour)."""
    if col is not None: g.tint(col)
    return on_finish(g, finish)


PATCH = {  # name: (width m, height m, pixels per metre)
    'tyre0': (2 * math.pi * .320 / 8, .0475, 3000), 'tyre1': (2 * math.pi * .320 / 8, .0475, 1500), 'tyre2': (2 * math.pi * .320 / 8, .0475, 2200), 'tread': (.0640, .0330, 5200), 'floor': (2 * math.pi * .3490 / 32, .0600, 2000), 'rotor': (2 * math.pi * .0898 / 8, .0225, 4500), 'link': (.0217, .0090, 11000), 'hub': (.0300, .0094, 4000), 'pedal': (.0560, .0070, 4000), 'mech': (.0300, .0074, 9000), 'post': (.0560, .0092, 6000),
    'saddle': (.238, .190, 3200), 'grip': (.1165, 2 * math.pi * .0163, 2000), 'dtg': (.362, .104, 2200), 'stay': (.292, .072, 2400), 'can': (.0520, .0197, 8000), 'bar': (.0940, .0110, 4800), 'stem': (.0370, .0150, 4200), 'zapt': (.0330, .0140, 7000), 'crank': (.0740, .0112, 4600), 'stem_marks': (.0580, .0116, 7000)}


ROT0, ROT1, ROT_T = .0785, .1010, .00095              # brake track of the 200 mm rotor: radii covered by the patch 'rotor', half thickness


def pack_atlas(items, n, pad=4, m=None):
    """Free-rectangle packing, tallest first. Returns the uniform scale that fits and {name: (x, y, w, h)} without the padding."""
    k = 1.0; items = {a: q for a, q in items.items() if q[2] > 0}
    while True:
        size = {a: (int(math.ceil(w * d * k)), int(math.ceil(h * d * k))) for a, (w, h, d) in items.items()}; size.update({'fin_' + f: (4, 4) for f in FIN}); free = [(0, 0, n, m or n)]; pos = {}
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
    x, y, w, h = ATLAS[name]; return np.stack([(x + .5 + np.asarray(u) * (w - 1)) / ATLAS_N, (y + .5 + (1 - np.asarray(v)) * (h - 1)) / (ATLAS_M or ATLAS_N)], -1)


def on_finish(g, fin):
    """Gives every corner without uvs the finish."""
    uv = np.full((len(g.F), 3, 2), np.nan) if g.UV is None else g.UV; g.UV = np.where(np.isnan(uv[..., :1]), atlas_uv('fin_' + fin, .5, .5), uv); return g


# ======================================================================================================================
# Wheels (spin axis z, built around the origin, then moved to the axle)
# ======================================================================================================================
CASING = [(.2966, .0156), (.3060, .0253), (.3190, .0305), (.3322, .0299), (.3405, .0262), (.3490, .0166), (.3536, 0)]      # tyre body, from the rim to the crown: 27.5 x 2.5 on a wide rim, 61 mm wide without the knobs
CROWN = [(.3600, 0), (.3597, .0070), (.3586, .0135), (.3566, .0195), (.3535, .0248), (.3498, .0288), (.3448, .0325)]      # surface through the knob tops: square shoulders


def crown_normal(z):
    """Slope of the surface through the knob tops at z: (outwards from the axle, sideways)."""
    z = np.asarray(z, float); q = np.array(CROWN); s = np.interp(np.abs(z), (q[1:, 1] + q[:-1, 1]) / 2, -np.diff(q[:, 0]) / np.diff(q[:, 1])); l = np.hypot(1, s); return 1 / l, np.sign(z) * s / l


def prof_at(prof, z):
    q = np.array(prof); q = q[np.argsort(q[:, 1])]; return float(np.interp(z, q[:, 1], q[:, 0]))


SEG = 128                                             # corners of tyre and rim: close to the camera of the workshop 64 were seen one by one; the ride takes out what it does not need (lists.js)
RUBBER = '#26272a'


def outward(g, r0=.0):
    """Turns faces so that they look away from the circle of radius r0 around the axle (or from its axis)."""
    n, ar = face_normals(g.V, g.F); cen = g.V[g.F].mean(1); core = cen * [1, 1, 0]; core *= (r0 / np.maximum(np.linalg.norm(core, axis=1), 1e-9))[:, None]
    if (np.einsum('ij,ij->i', cen - core, n) * ar).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = None if g.N is None else -g.N[:, ::-1]; g.UV = None if g.UV is None else g.UV[:, ::-1].copy()
    return g


def turned(pr, n=None):
    """Closed ring of a section [(radius, z)…] around the axle, first point at 3 o'clock, going clockwise seen from the right."""
    n = n or SEG; pr = np.asarray(pr, float); a = -np.arange(n) / n * 2 * math.pi; return np.stack([pr[:, None, 0] * np.cos(a), pr[:, None, 0] * np.sin(a), np.repeat(pr[:, 1:2], n, 1)], -1)


def turn_of(V):
    """Corner positions -> share of a turn, clockwise as seen from the side the triangle lies on; no jump inside a triangle."""
    th = np.mod(-np.arctan2(V[..., 1], V[..., 0]) / (2 * math.pi), 1); th = np.where((np.ptp(th, axis=1)[:, None] > .5) & (th < .5), th + 1, th); left_ = V[..., 2].mean(1)[:, None] < 0; return np.where(left_, 1 - th, th), left_


TYRE_SEQ = (0, 1, 1, 1, 2, 1, 1, 1)                   # sidewall strips in the order of the eighths of a turn, from the valve on: the large name stands at the valve, the small one opposite, smooth rubber between them


def ring_pt(r, z, a): return np.array([r * math.cos(a), r * math.sin(a), z])


def g_casing():
    """Tyre body. Each eighth of a turn of the sidewalls carries one of the patches tyre0 (name), tyre1 (smooth), tyre2 (small print), readable from its own side; the ground between the knobs carries 'floor', one pitch of the tread after the other."""
    pr = np.array([(r, -z) for r, z in CASING] + [(r, z) for r, z in CASING[-2::-1]]); g = outward(grid(turned(pr), closed_v=True, angle=80), .325); k = len(CASING); s_ = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(CASING), axis=0).T))]
    V = g.V[g.F]; r = np.hypot(V[..., 0], V[..., 1]); row = np.abs(r[..., None] - np.array(CASING)[:, 0]).argmin(-1); side = row.max(1) <= k - 3; t0, left_ = turn_of(V); th = (np.where(left_, 1 - t0, t0) + VALVE / (2 * math.pi)) * 8 + .5; q = np.floor(th.mean(1, keepdims=True) + 1e-9); u = np.clip(th - q, 0, 1); u = np.where(left_, 1 - u, u); v = np.clip((s_[row] - s_[0] - .0022) / PATCH['tyre0'][1], 0, 1); uv = np.full((len(V), 3, 2), np.nan)
    for i in range(8): m = side & (q[:, 0] % 8 == i); uv[m] = atlas_uv(f'tyre{TYRE_SEQ[i]}', u[m], v[m])
    tf = np.mod(-np.arctan2(V[..., 1], V[..., 0]) / (2 * math.pi), 1); tf = np.where((np.ptp(tf, axis=1)[:, None] > .5) & (tf < .5), tf + 1, tf) * 32; qf = np.floor(tf.mean(1, keepdims=True)); m = ~side; uv[m] = atlas_uv('floor', np.clip(tf - qf, 0, 1)[m], np.clip(.5 + np.sign(V[..., 2]) * (s_[-1] - s_[row]) / PATCH['floor'][1], 0, 1)[m])
    g.V, g.F, g.C, g.UV = V.reshape(-1, 3), np.arange(len(V) * 3).reshape(-1, 3), np.ones((len(V) * 3, 3)), uv; g.keep = np.ones(len(g.F), bool); return g


def _turned(l, w, deg, x, z): a = math.radians(deg); return [(x + u * math.cos(a) - v * math.sin(a), z + u * math.sin(a) + v * math.cos(a)) for u, v in ((l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2), (-l / 2, -w / 2))]


TREAD = {
    'c1': (.00, 0, [(8.2, 1.5), (5.6, 14.4), (-6.8, 15.4), (-8.0, 1.5)], (5.0, 2.5), (9.6, 1.0)),
    'c2': (.50, 0, [(6.2, 2.4), (8.8, 12.2), (-6.8, 13.6), (-9.2, 2.4)], (4.6, 2.4), (29.6, -.6)),
    't1': (.25, .5, _turned(14.6, 8.4, 27, .4, 18.9), (3.6, 1.6), (10.0, 5.4)),
    't2': (.75, .5, _turned(13.2, 8.2, -17, -.4, 19.2), (3.4, 1.6), (29.2, 3.6)),
    's1': (.00, .5, [(2.4, 27.2), (3.2, 22.8), (10.8, 23.4), (10.8, 32.5), (-10.4, 32.5), (-10.4, 26.4)], None, (52.6, -21.6)),
    's2': (.50, .5, [(8.6, 24.0), (8.0, 32.3), (-8.2, 32.3), (-8.6, 24.0)], None, (52.6, -7.0))}      # turn, turn of the other side, outline in mm (rolling direction, sideways), ground-down front edge (length, depth), place in the picture


def g_knobs():
    """Downhill tread of real blocks: pairs of centre knobs with ground-down front edges, turned transition knobs, large side knobs of L shape whose outer walls are undercut. Tops carry the patch 'tread' (steps, sipes, worn edges) and are lit as one curved surface; the light runs softly over the upper edge into the walls."""
    N = 32; du = 2 * math.pi / N; crown = [(r, z) for r, z in CROWN]; cas = [(r, z) for r, z in CASING if r > .332]; w, h = PATCH['tread'][:2]; Vs, Ns, Us, Cs = [], [], [], []; hi, lo = np.array(bkit.lin('#2f3033')), np.array(bkit.lin('#171718')); nan2 = (math.nan, math.nan)
    for name, (ph, off, poly, ramp, pic) in TREAD.items():
        P0 = np.array(poly) * 1e-3; n = len(P0); e = np.roll(P0, -1, 0) - P0; m = np.stack([e[:, 1], -e[:, 0]], 1); m /= np.linalg.norm(m, axis=1)[:, None]
        if (P0[:, 0] * e[:, 1] - P0[:, 1] * e[:, 0]).sum() < 0: P0 = P0[::-1].copy() if not ramp else P0; e = np.roll(P0, -1, 0) - P0; m = np.stack([e[:, 1], -e[:, 0]], 1); m /= np.linalg.norm(m, axis=1)[:, None]; m = -m if (P0[:, 0] * e[:, 1] - P0[:, 1] * e[:, 0]).sum() < 0 else m
        q = m + np.roll(m, 1, 0); foot = P0 + q / np.maximum((q * q).sum(1), .8)[:, None] * 2 * .0014; foot[:, 1] = np.minimum(foot[:, 1], .0291)                       # draft of the walls; the outer walls lean in towards the foot
        loop = [(P0[i], 0.0) for i in range(n)]; tops = [tuple(range(n))]; under = [(i, m[i - 1], m[i]) for i in range(n)]
        if ramp:                                                            # corners 0, 1 are the front edge
            l, d = np.array(ramp) * 1e-3; a, b = P0[0] + (P0[3] - P0[0]) * l / np.linalg.norm(P0[3] - P0[0]), P0[1] + (P0[2] - P0[1]) * l / np.linalg.norm(P0[2] - P0[1])
            loop = [(P0[0], d), (P0[1], d), (b, 0), (P0[2], 0), (P0[3], 0), (a, 0)]; tops = [(0, 1, 2, 5), (5, 2, 3, 4)]
        nl = len(loop); wn = []                                              # normal of the wall behind every edge of the outline
        for i in range(nl): d_ = loop[(i + 1) % nl][0] - loop[i][0]; k = int(np.argmax([(np.array([d_[1], -d_[0]]) / np.linalg.norm(d_)) @ mm for mm in m])) if True else 0; k = int(np.argmax(np.abs([(np.array([d_[1], -d_[0]]) / np.linalg.norm(d_)) @ mm for mm in m]) - 9 * np.array([np.abs((loop[i][0] - P0[j]) @ m[j]) > 1e-5 or np.abs((loop[(i + 1) % nl][0] - P0[j]) @ m[j]) > 1e-5 for j in range(n)]))); wn.append(k)
        near = lambda p: int(np.argmin(np.linalg.norm(P0 - p, axis=1)))
        for sg in (1, -1):
            for it in range(N):
                f0 = (it + ph + (off if sg < 0 else 0)) * du
                def pt(x, z, d=0.0, floor=False): a = -(f0 + x / .358); r = (prof_at(cas, min(z, .0299)) - .0011) if floor else prof_at(crown, z) - d; return np.array([r * math.cos(a), r * math.sin(a), sg * z])
                def nt(x, z, tilt=0.0): a = -(f0 + x / .358); c, s = crown_normal(z); v = np.array([c * math.cos(a), c * math.sin(a), sg * s]); t = np.array([math.sin(a), -math.cos(a), 0]); return v + t * tilt                  # t: rolling direction
                def nw(k, x, z, up): a = -(f0 + x / .358); c, s = crown_normal(z); t = np.array([math.sin(a), -math.cos(a), 0]); u_ = np.array([math.cos(a), math.sin(a), 0]); v = t * m[k][0] + np.array([0, 0, sg * m[k][1]]) + u_ * up; return v / np.linalg.norm(v)
                top = [pt(*p, d) for p, d in loop]; uvs = [atlas_uv('tread', (p[0] * 1e3 + pic[0]) * 1e-3 / w, (p[1] * 1e3 + pic[1]) * 1e-3 / h) for p, _ in loop]
                for j, poly_ in enumerate(tops):
                    tilt = ramp[1] / ramp[0] * .85 if ramp and j == 0 else 0; ns = [nt(*loop[i][0], tilt) for i in poly_]; ns = [v / np.linalg.norm(v) for v in ns]
                    for i in range(1, len(poly_) - 1):
                        t = (0, i, i + 1); Vs.append([top[poly_[x]] for x in t]); Ns.append([ns[x] for x in t]); Us.append([uvs[poly_[x]] for x in t]); Cs.append(np.ones((3, 3)))
                for i in range(nl):
                    j = (i + 1) % nl; k = wn[i]; (p, d), (p2, d2) = loop[i], loop[j]; ia, ib = near(p), near(p2)
                    if ramp and i in (1, 2): fa, fb = (foot[1], None) if i == 1 else (foot[1], foot[2])
                    elif ramp and i in (4, 5): fa, fb = (foot[3], None) if i == 4 else (foot[3], foot[0])
                    else: fa, fb = foot[ia], foot[ib]
                    A_, B_ = pt(*p, d), pt(*p2, d2); FA_ = pt(*fa, floor=True); na, nb, nfa = nw(k, *p, .45), nw(k, *p2, .45), nw(k, *fa, .30)
                    if fb is None: Vs.append([A_, B_, FA_]); Ns.append([na, nb, nfa]); Us.append([nan2] * 3); Cs.append(np.array([hi, hi, lo]))
                    else: FB_ = pt(*fb, floor=True); nfb = nw(k, *fb, .30); Vs += [[A_, B_, FB_], [A_, FB_, FA_]]; Ns += [[na, nb, nfb], [na, nfb, nfa]]; Us += [[nan2] * 3] * 2; Cs += [np.array([hi, hi, lo]), np.array([hi, lo, lo])]
    V, N_, U, C = np.array(Vs), np.array(Ns), np.array(Us, float), np.array(Cs); f = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]); bad = (f * N_.mean(1)).sum(1) < 0; V[bad], N_[bad], U[bad], C[bad] = V[bad][:, ::-1], N_[bad][:, ::-1], U[bad][:, ::-1], C[bad][:, ::-1]
    return Geo(V.reshape(-1, 3), np.arange(len(V) * 3).reshape(-1, 3), N_, U, C.reshape(-1, 3))


def rubber(p, amp=.10, seed=3, z=1.2e-5):
    """Skin of moulded rubber on a patch: soft cloudy differences of brightness and a fine grain."""
    from scipy.ndimage import gaussian_filter as gf; rng = np.random.default_rng(seed); n = lambda s: (lambda a: (a - a.mean()) / (a.std() + 1e-9))(gf(rng.random(p.X.shape), s / (p.px * 1e3), mode='wrap')); a, b = n(.12), n(2.2); p.c *= np.clip(1 + amp * (.5 * a + .6 * b), .4, 2)[..., None]; p.r += .03 * b; p.z += z * a; return p


def seg_d(X, Y, a, b):
    """Distance from the stretch a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / (d @ d), 0, 1); return np.hypot(X - a[0] - d[0] * t, Y - a[1] - d[1] * t)


RIM = [(.2986, .0156), (.2979, .0169), (.2922, .0177), (.2866, .0170), (.2800, .0126), (.2776, .0050)]           # half section: lip, wall with the stickers (a little convex: a flat one mirrors one single spot of the room all the way round), shoulder, spoke bed. 35 mm wide, 21 mm deep
RIM_W = RIM[3][0], RIM[1][0]                          # the wall, from / to


def ring_marks(P, m):
    """Which points of rim, tyre and brake disc (P: from the axle) stay in the lighter model of a ride (lists.js): the rows that draw a line all the way round, everything between them goes. What one sees as a line in another colour (both edges of the
    rim wall, the end of a coloured side wall) keeps all 128 corners, both edges of the spoke bed 64, the hidden rows 64 or 32, all of them at the same angles and at the cuts of the pictures (48 uneven ones drew kinked polygons). Disc: 48 corners
    outside, inside every second one and the noses at the rivets. The file says so with an opacity of 254 / 255."""
    r, z = np.hypot(P[:, 0], P[:, 1]), np.abs(P[:, 2]); a = np.arctan2(P[:, 1], P[:, 0]) / (2 * math.pi); at_ = lambda n, step=1: np.round(a * n).astype(int) % step == 0
    if m == 'Rotor': R_ = r.max(); return np.where(r > R_ - .0004, at_(96, 2), at_(56, 2) | (r < R_ - .0204))
    on = np.zeros(len(P), bool)
    for prof, i, step in ((RIM, 1, 1), (RIM, 3, 1), (RIM, 4, 2), (RIM, 5, 2)) if m == 'PAINT_Rim' else ((CASING, 0, 2), (CASING, 2, 1), (CASING, 4, 2), (CASING, 5, 4), (CASING, 6, 4)):
        on |= (np.abs(r - prof[i][0]) < 3e-5) & (np.abs(z - prof[i][1]) < 3e-5) & at_(SEG, step)
    return on


def g_rim():
    """Rim. Its walls carry the picture PAINT_Rim (rim_mask): u is the place in a quarter of a turn, readable from either side, v the row of the picture and the height in the wall; the rest of the rim has the plain colour.
    The row in the middle of the wall only bends the light: its corners move to the lower edge, and the wall is one strip from edge to edge. With it the lighter model of a ride hung triangles on either edge alone, and the ring next to the tyre ran along their chords."""
    pr = np.array([(r, -z) for r, z in RIM] + [(r, z) for r, z in RIM[::-1]]); g = outward(grid(turned(pr), closed_v=True, angle=30), .291); V, N = g.V[g.F], g.N.reshape(-1, 3, 3).copy(); r = np.hypot(V[..., 0], V[..., 1])
    mid, low = (np.abs(r - RIM[i][0]) < 1e-6 for i in (2, 3)); go = mid.any(1) & low.any(1); a = V[..., :2] / r[..., None]; s = np.sign(V[..., 2]); q = low & go[:, None]; n = float((N[q][:, :2] * a[q]).sum(1).mean()), float(np.abs(N[q][:, 2]).mean())
    V[mid] = np.c_[a[mid] * RIM[3][0], s[mid] * RIM[3][1]]; N[mid] = np.c_[a[mid] * n[0], s[mid] * n[1]]; V, N = V[~go], N[~go]; g = Geo(V.reshape(-1, 3), np.arange(len(V) * 3).reshape(-1, 3), N); r = np.hypot(V[..., 0], V[..., 1]); wall = r.min(1, keepdims=True) > .2860
    t, left_ = turn_of(V); th = (np.where(left_, 1 - t, t) + VALVE / (2 * math.pi)) * 4 + .5; q = np.floor(th.mean(1, keepdims=True) + 1e-9); u = np.clip(th - q, 0, 1); u = np.where(left_, 1 - u, u)
    v = RIM_V[0] + (RIM_V[1] - RIM_V[0]) * np.clip((r - RIM_W[0]) / (RIM_W[1] - RIM_W[0]), 0, 1); g.UV = np.stack([u, ((np.mod(q, 4) != 0) + np.where(wall, v, .04)) / 2], -1); return g


VALVE = -math.pi / 2 - math.pi / 32                   # its angle, between two spokes, at the bottom when the wheel stands


def g_valve():
    """Tubeless valve with its nut and cap."""
    p = ring_pt(.2790, 0, VALVE); d = ring_pt(-1, 0, VALVE); return cat([fin(lathe([(.0060, .0008), (.0060, .0030), (.0050, .0040), (.0031, .0042), (.0031, .0220)], 12, p, d, angle=30), 'Ano', '#8d9095'), fin(lathe([(.0034, .0212), (.0039, .0216), (.0039, .0352), (.0030, .0392), (0, .0400)], 12, p, d, angle=35), 'Ano', '#3a3b3f')])


def spokes(zr, zl, rf=.0262):
    """32 bladed spokes, three-cross. zr / zl: flange planes. Returns (spokes, nipples, elbows, heads, holes): every spoke comes out of a hole on one
    side of the flange, its head sits on the other."""
    sp, ni, el, hd, hole = [], [], [], [], []
    for side, zf, ph in ((1, zr, 0.0), (-1, zl, math.pi / 16)):
        for k in range(16):
            th = k * math.pi / 8 + ph; lead = 1 if k % 2 == 0 else -1; hub = th + lead * 3 * math.pi / 8
            a = ring_pt(rf, zf + lead * (.0035 if lead * side > 0 else .0026), hub); b = ring_pt(.2784, side * .0030, th); d = (b - a) / np.linalg.norm(b - a)      # the outer ones lean over the edge of the flange
            sp.append(sweep(np.array([a - d * .0010, b]), .00112, 5, caps=False, up=(0, 0, 1), angle=100)); el.append(sweep(np.array([ring_pt(rf, zf + lead * .0006, hub), ring_pt(rf, zf + lead * .0021, hub), a + d * .0014]), .00122, 5, caps=False, up=d, angle=100))
            hd.append(lathe([(.0026, .0008), (.0020, .0018), (0, .0022)], 7, ring_pt(rf, zf, hub), (0, 0, -lead), angle=50))
            ni.append(sweep(np.array([b - d * .0128, b - d * .0118, b - d * .0050, b + d * .0010]), np.array([.0015, .0019, .0019, .0025]), 6, caps=False, up=(0, 0, 1), angle=50))
    hole = [Geo(np.zeros((0, 3)), np.zeros((0, 3), int))]
    return [cat(q) for q in (sp, ni, el, hd, hole)]


def hub(prof, segs=28): return fin(lathe(prof, segs, angle=30), 'Ano', ANO)


def hub_print(r, z0, z1, side=1, seg=8):
    """Name of the wheels round the slim part of a hub, twice; readable from either side."""
    w, h = PATCH['hub'][:2]; half = w / 2 / r; zc = (z0 + z1) / 2; out = []
    for k in (0, 1): a0 = k * math.pi + .6; out.append(decal('hub', lambda u, v: np.stack([(r + .00016) * np.cos(a0 + (v - .5) * h / r), (r + .00016) * np.sin(a0 + (v - .5) * h / r), zc - (u - .5) * w], -1), 1, 5, lambda p: p * [1.0, 1.0, 0]))
    return cat(out)


def art_hub():
    """HALKA in light grey on black anodising, between fine turned lines."""
    p = Art('hub', ANO, .36, 1.0); P_, H_, u = lettering('HALKA', .0047, p.W / 2, p.H / 2 - .00235, wide=.92, t=.22, slant=.20, gap=.24, align=.5); p.ink(p.mask(P_, holes=H_), '#e4e5e6', .5, 0.0); return p


def flange(z, r, out, inn):
    """Milled spoke flange round z from its right to its left side: flat faces, broken edges, a recess at the foot. out / inn: radius of the barrel there."""
    return [(out, z + .0034), (out + .0022, z + .0013), (r - .0009, z + .0013), (r, z), (r - .0009, z - .0013), (inn + .0022, z - .0013), (inn, z - .0034)]


def g_hub_f():
    """110 x 20 front hub: rotor side at z < 0. Waisted barrel, drilled flanges, six-bolt seat for the rotor, polished end caps."""
    caps = [fin(lathe([(.0112, s * .0550), (.0140, s * .0550), (.0146, s * .0544), (.0146, s * .0478)], 24, angle=30), 'Metal', '#9a9da2') for s in (1, -1)]
    return cat([hub([(.0160, .0486), (.0186, .0480), (.0192, .0440), *flange(.0400, .0305, .0192, .0190), (.0160, .0270), (.0150, .0215), (.0150, -.0085), *flange(-.0275, .0305, .0182, .0200), (.0205, -.0325), (.0266, -.0338), (.0266, -.0386), (.0160, -.0386), (.0160, -.0486)]), hub_print(.0150, -.0085, .0215), *caps])


def g_hub_r():
    """157 x 12 rear hub: freehub with the cassette on the right, six-bolt seat for the rotor on the left."""
    body = hub([(.0150, .0390), (.0178, .0386), *flange(.0320, .0309, .0186, .0192), (.0166, .0200), (.0156, .0140), (.0156, -.0210), *flange(-.0394, .0309, .0192, .0200), (.0205, -.0530), (.0266, -.0560), (.0266, -.0611), (.0160, -.0611), (.0160, -.0700)])
    ends = [fin(lathe([(.0162, .0490), (.0162, .0390)], 18, angle=30), 'Ano', '#2f3034')] + [fin(lathe([(.0118, s * a), (.0126, s * (a - .0008)), (.0126, s * b)], 18, angle=30), 'Metal', '#8d9095') for s, a, b in ((1, .0790, .0760),)] + [fin(lathe([(.0118, -.0788), (.0126, -.0780), (.0126, -.0710), (.0161, -.0700)], 18, angle=30), 'Metal', '#8d9095')]
    return cat([body, hub_print(.0156, -.0210, .0140), *ends])


def g_rotor(R_=.0999):
    """Two-piece rotor around z = 0: the steel track of outer radius R_, riveted to its spider in six places. The slots come from the alpha of the patch 'rotor', an eighth of a turn."""
    o = R_ - .0999; ao = np.arange(96) * 2 * math.pi / 96; ro = np.full(96, R_); n = 56; ai = np.arange(n) * 2 * math.pi / n; ri = .0826 + o - .0046 * np.maximum(np.cos(ai * 6), 0) ** 6
    P = np.concatenate([np.stack([ro * np.cos(ao), ro * np.sin(ao)], 1), np.stack([ri * np.cos(ai), ri * np.sin(ai)], 1)]); A = np.concatenate([ao, ai]); m = len(ao); F = []; i = j = 0          # a strip between both edges
    while i < m or j < n:
        a, b = (ao[i + 1] if i + 1 < m else 2 * math.pi) if i < m else 9, (ai[j + 1] if j + 1 < n else 2 * math.pi) if j < n else 9
        if a <= b: F.append((i % m, (i + 1) % m, m + j % n)); i += 1
        else: F.append((i % m, m + (j + 1) % n, m + j % n)); j += 1
    F = np.array(F); vf = lambda r: np.clip((r - o - ROT0) / (ROT1 - ROT0), 0, 1); out = []; q = A[F] / (math.pi / 4); q = np.where(q < q.max(1, keepdims=True) - 4, q + 8, q); k = np.floor(q.mean(1, keepdims=True)); u = np.clip(q - k, 0, 1); r = np.hypot(*P.T)[F]
    for z in (ROT_T, -ROT_T):
        g = Geo(np.c_[P, np.full(len(P), z)], F if z > 0 else F[:, ::-1]); uv = atlas_uv('rotor', u, vf(r)); g.UV = uv if z > 0 else uv[:, ::-1]; f, _ = face_normals(g.V, g.F)
        if (f[:, 2] * z < 0).mean() > .5: g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy()
        g.normals(20); out.append(g.tint((1, 1, 1)))
    solid = atlas_uv('fin_Brushed', .5, .5)
    for a, rr, sg, col in ((ao, ro, 1, '#94979c'), (ai, ri, -1, '#5c5f64')):                                                # rims
        a, rr = np.append(a, a[0] + 2 * math.pi), np.append(rr, rr[0]); g = grid(np.stack([np.stack([rr * np.cos(a), rr * np.sin(a), np.full(len(a), z)], -1) for z in (-ROT_T, ROT_T)]), angle=40); f, _ = face_normals(g.V, g.F); c = g.V[g.F].mean(1)
        if ((f[:, :2] * c[:, :2]).sum(1) * sg < 0).mean() > .5: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
        g.UV = np.tile(solid, (len(g.F), 3, 1)); out.append(g.tint(col))
    return cat(out)


ROT_F = .1099                                         # outer radius of the front rotor: 220 mm


ROT_B = .0220                                         # radius of the circle of the six bolts


def g_rotor_carrier(R_=.0999):
    """Milled aluminium spider: six swept arms, a hole between bolt and arm to save weight."""
    f = circ2((0, 0), .0262); parts_ = []; r1 = R_ - .0195
    for i in range(6):
        t = i * math.pi / 3; q = lambda r, d: (r * math.cos(t + d), r * math.sin(t + d)); c = [q(r, -.50 * (1 - (r - .026) / (r1 - .026)) ** 1.5) for r in np.linspace(.0260, r1, 5)]
        parts_ += [(cap2(a, b, ra, rb), .006 if j == 0 else 0) for j, (a, b, ra, rb) in enumerate(zip(c[:-1], c[1:], (.0056, .0042, .0037, .0034), (.0042, .0037, .0034, .0046)))]
    lo = (-r1 - .01, -r1 - .01); o = outline(U2(f, *parts_), lo, (-lo[0], -lo[1]), tol=.0006); return cut_edges(fin(plate(o, [circle(.0165, 20)], -.0018, .0018, .0006), 'Ano', '#55575c'), '#a5a8ad', 'Ano')


def bolt_lite(at, d, r, h, segs=10, tint=DARK):
    """Small screw seen from a distance: rounded head with a dark star-shaped socket."""
    q = r * .52; a = np.linspace(0, 2 * math.pi, 6, endpoint=False); hx = np.stack([q * np.cos(a), q * np.sin(a)], 1); b = np.linspace(0, 2 * math.pi, segs, endpoint=False); at = np.asarray(at, float)
    cap = annulus(np.stack([r * .80 * np.cos(b), r * .80 * np.sin(b)], 1), hx, h).xf(basis(d), at).tint(tint); w = Geo(np.c_[hx, np.full(6, h)], [(0, i, i + 1) for i in range(1, 5)]).normals(20).xf(basis(d), at).tint(tuple(.06 * c for c in bkit.lin(tint)))
    return cat([lathe([(r, -.0008), (r, h * .55), (r * .80, h)], segs, at, d, angle=40).tint(tint), cap, w])


def g_rotor_bits(R_=.0999):
    """Six rivets at the ends of the arms and six bolts on the hub."""
    r1 = R_ - .0195; c = lambda r, i, o=0: (r * math.cos(i * math.pi / 3 + o), r * math.sin(i * math.pi / 3 + o)); out = [lathe([(0, -.0026), (.0022, -.0026), (.0038, -.0018), (.0038, .0018), (.0022, .0026), (0, .0026)], 10, (*c(r1, i), 0), angle=40) for i in range(6)]
    return cat(out + [bolt_lite((*c(ROT_B, i, .26), -.0018), (0, 0, -1), .0042, .0026, 10, '#a5a9ae') for i in range(6)])


def cog(t, z, th, r0, back=False, col='#a3a6ab'):
    """Cassette sprocket with t teeth, outer face at z, thickness th, hollow inside r0: round valleys, short square teeth that are ground thinner towards the tip, bright tips, dark towards the next smaller cog."""
    rp = PITCH / (2 * math.sin(math.pi / t)); d = math.pi / t; ro = .0039; pts = []
    for q in np.arange(t) * 2 * d:                                          # tooth at q, valley of the roller at q + d
        s = np.arcsin(np.clip(ro / rp * np.array([.94, .50]), -1, 1)); lo = [rp - ro * .34, rp - ro * .87]; tip = .00115 / rp; mid = .00205 / rp
        pts += [(lo[1], q - d + s[1]), (lo[0], q - d + s[0]), (rp + .0009, q - mid), (rp + .0021, q - tip), (rp + .0021, q + tip), (rp + .0009, q + mid), (lo[0], q + d - s[0]), (lo[1], q + d - s[1])]
    o = np.array([(r * math.cos(x), r * math.sin(x)) for r, x in pts]); g = plate(o, [circle(r0, 14)], z - th, z, 0, back=back, angle=25); q = np.hypot(g.V[:, 0], g.V[:, 1]); k = np.clip((q - rp + .0012) / .0033, 0, 1); m = z - th / 2; g.V[:, 2] = m + (g.V[:, 2] - m) * (1 - .45 * k); g.normals(28)
    g.C = np.interp(q, [r0 + .001, rp - .0062, rp - .0030, rp + .0019], [.10, .46, .80, 1.18])[:, None] * np.array(bkit.lin(col)); return g


def g_cassette():
    """10-12-14-16-18-21-24, outer cog first; the chain runs on the 18. Nickel plated cogs, the largest one black, dark spacers between them, a notched lock ring."""
    T_ = [10, 12, 14, 16, 18, 21, 24]; out = []; rp = lambda t: PITCH / (2 * math.sin(math.pi / t))
    for i, t in enumerate(T_):
        z = .0736 - i * .0039 + .0008; out.append(fin(cog(t, z, .0018, max(rp(t) - .0112, .0085), back=i == 6, col='#4a4c51' if i == 6 else '#83868b'), 'Ano' if i == 6 else 'Brushed'))
        if i < 6: r = max(rp(t) - .0076, .0125); out.append(lathe([(r, z - .0039), (r, z - .0012)], 16).tint('#141517'))
    a = np.arange(48) * 2 * math.pi / 48; rr = np.where(np.arange(48) % 4 < 2, .0138, .0129); ring = plate(np.stack([rr * np.cos(a), rr * np.sin(a)], 1), [circle(.0086, 16)], .0742, .0766, .0004, angle=30); out.append(fin(ring, 'Ano', '#5f6166')); out.append(fin(lathe([(.0086, .0762), (.0086, .0700)], 16, angle=30), 'Ano', '#202124'))
    zb = .0736 - 6 * .0039 - .0005; r = rp(24) - .0104; out.append(fin(lathe([(.0130, zb), (r - .0010, zb), (r, zb + .0010)], 18, angle=30), 'Ano', '#2a2c30')); return cat(out)              # last: the carrier closes the cassette towards the spokes


def g_axles_r():
    """12 mm rear axle ends (on the swingarm)."""
    r = cat([lathe([(.0150, DROP_Z - .001), (.0150, DROP_Z + .0014), (.0140, DROP_Z + .0024), (.0100, DROP_Z + .0024), (.0079, DROP_Z + .0008)], 20), bolt((0, 0, DROP_Z + .0006), (0, 0, 1), .0086, .0018, segs=12)])
    return cat([r, r.mirror_z()]).move((*A, 0))


def at(g, c): return g.move((c[0], c[1], 0))


# ======================================================================================================================
# Fork. Built in fork space: X = w (forward of the steering axis), Y = t (up along it), Z = z.
# ======================================================================================================================
FK3 = np.array([[SF[0], SU[0], 0], [SF[1], SU[1], 0], [0, 0, 1.0]])


def fk(g): return g.xf(FK3, (*S0, 0))


AXW = .046                                            # the axle sits this far in front of the steering axis


# ---- crowns: milled plates in the (w, z) plane with pockets, turned clamps around the stanchions, two pinch bolts each
CROWN_PL = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0.0]])                    # plate space (x, y, height) -> fork space (w, t, z)


CROWNS = {'lower': (.5668, .5850, .5512, .5906), 'upper': (.6952, .7096, .6858, .7160)}      # plate from / to, clamps from / to


LEG = [(-.0385, .0156), (-.0230, .0186), (.0050, .0206), (.0400, .0214), (.1000, .0219), (.1800, .0223), (.2500, .0227), (.2920, .0232), (.3190, .0236), (.3270, .0246), (.3445, .0248)]      # lower leg: height above the axle, radius


def leg_pt(t, deg, off=.0034, side=-1):
    """Point near the surface of a lower leg (bike space): height t, angle from the front (0) over the outside (90) to the back (180), distance off the skin."""
    r = float(np.interp(t, *zip(*LEG))) + off; a = math.radians(deg); return Q(t, STW + r * math.cos(a), side * (STZ + r * math.sin(a)))


ARCH = [(.0800, .0300, .2540, .0110, .0085), (.0797, .0420, .2830, .0134, .0106), (.0752, .0545, .3085, .0138, .0118), (.0655, .0650, .3370, .0126, .0121), (.0500, .0682, .3695, .0115, .0125), (.0258, .0700, .3885, .0106, .0125)]      # z, w, t, half height, half depth; far enough in front to pass the lower crown when the fork is pushed in all the way


def tube_grid(ctrl, lat=(0, 0, 1), n=5, corner=4, angle=60.0, caps=False):
    """The skin of tube(ctrl, lat, n) as a regular grid: `corner` points on each rounded corner, long edges along the path."""
    C = catm(ctrl, n); X = C[:, :3]; lat = np.asarray(lat, float); Tn = np.gradient(X, axis=0); Tn /= np.linalg.norm(Tn, axis=1, keepdims=True)
    b = lat - Tn * (Tn @ lat)[:, None]; b /= np.linalg.norm(b, axis=1, keepdims=True); nn = np.cross(b, Tn); a = np.linspace(0, math.pi / 2, corner); P_ = []
    for x, u, v, (h, w, r) in zip(X, nn, b, C[:, 3:]):
        r = min(r, .999 * min(h, w)); q = [(su * (h - r) + r * math.cos(k0 + k), sv * (w - r) + r * math.sin(k0 + k)) for k0, su, sv in ((0, 1, 1), (math.pi / 2, -1, 1), (math.pi, -1, -1), (1.5 * math.pi, 1, -1)) for k in a]; P_.append([x + u * i + v * j for i, j in q])
    g = grid(np.array(P_), closed_v=True, angle=angle); n_, ar = face_normals(g.V, g.F); m = np.repeat(X, 4 * corner, 0)[g.F].mean(1)
    if (np.einsum('ij,ij->i', g.V[g.F].mean(1) - m, n_) * ar).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
    return g


def clip(g, s, lap=0.0):
    """Keeps the part of a mesh where the vertex value s <= lap, new vertices on the border. Returns the mesh without normals."""
    s = np.asarray(s, float) - lap; V, F = [g.V], []; n = len(g.V); new = {}
    def mid(i, j):
        k = (min(i, j), max(i, j))
        if k not in new: t = s[k[0]] / (s[k[0]] - s[k[1]]); new[k] = n + len(new); V.append((g.V[k[0]] * (1 - t) + g.V[k[1]] * t)[None])
        return new[k]
    for f in g.F:
        m = s[f] <= 0; c = m.sum()
        if c == 3: F.append(f)
        elif c == 1: i = int(np.argmax(m)); a, b, c_ = np.roll(f, -i); F.append((a, mid(a, b), mid(a, c_)))
        elif c == 2: i = int(np.argmin(m)); a, b, c_ = np.roll(f, -i); p, q = mid(a, b), mid(a, c_); F += [(p, b, c_), (p, c_, q)]
    F = np.array(F, int).reshape(-1, 3); V = np.concatenate(V); u, i = np.unique(F, return_inverse=True); g = Geo(V[u], i.reshape(-1, 3)); return Geo(g.V, g.F[face_normals(g.V, g.F)[1] > 1e-12])


def cast(pieces, k, lap=.0004):
    """Joins regular grids like a casting: pieces = [(grid, its field), …]. Every grid is laid on the smooth union (radius k) of all fields and ends where the next piece takes over;
    the normals come from the union, so reflections run over the seam without a mark. Far from a seam a grid keeps its own normals and edges."""
    from scipy.spatial import cKDTree
    fs = [f for _, f in pieces]; out = []
    def U(p):
        d = fs[0](p)
        for f in fs[1:]: d = smin(d, f(p), k)
        return d
    for i, (g, f) in enumerate(pieces):
        o0 = g
        def own(p): return chunked(f, p) - np.min([chunked(q, p) for j, q in enumerate(fs) if j != i], 0)
        far = own(g.V) < -k * 1.02; V = g.V.copy()
        for _ in range(8): d = chunked(U, V[~far]); V[~far] -= grad(U, V[~far]) * np.clip(d, -.004, .004)[:, None]
        q = clip(Geo(V, g.F), own(V), lap); m = own(q.V) > -k * 1.02
        for _ in range(3): d = chunked(U, q.V[m]); q.V[m] -= grad(U, q.V[m]) * np.clip(d, -.002, .002)[:, None]
        N = np.repeat(face_normals(q.V, q.F)[0][:, None], 3, 1); nu = grad(U, q.V[m]); full = np.zeros((len(q.V), 3)); full[m] = nu; mf = m[q.F]; N[mf] = full[q.F][mf]
        tr = cKDTree(o0.V[o0.F].reshape(-1, 3)); cn = o0.N.reshape(-1, 3)                                     # away from the seam: the corner normals of the grid itself
        ff = face_normals(q.V, q.F)[0]
        for t, c in np.argwhere(~mf):
            j = tr.query_ball_point(q.V[q.F[t, c]], 1e-7)
            if j: kk = cn[j]; N[t, c] = kk[np.argmax(kk @ ff[t])]
        out.append(Geo(q.V, q.F, N))
    return cat(out)


def f_leg(): return tube([(STW, t, STZ, r, r, r) for t, r in LEG], lat=(0, 0, 1), n=8)


def leg_grid():
    """Lower leg (z > 0) as a turned part; rings close together where the arch runs into it."""
    t, r = np.array(LEG).T; tt = np.r_[t[0], -.0280, -.0140, 0, .0140, .0300, .0800, .1300, .1750, np.arange(.1930, .3440, .0137), t[-1]]; C = catm([(STW, a, STZ, q) for a, q in LEG], 12); prof = [(float(np.interp(a, C[:, 1], C[:, 3])), a) for a in tt]
    prof = [(0, t[0]), (prof[0][0] - .0022, t[0]), (prof[0][0], t[0] + .0022)] + prof[1:-1] + [(prof[-1][0], t[-1] - .0002), (.0204, t[-1])]; return lathe(prof, 22, (STW, 0, STZ), (0, 1, 0), angle=30)


def arch_ctrl(): return [(w, t, z, a, b, .0060) for z, w, t, a, b in ARCH] + [(.0705, .3930, 0, .0106, .0125, .0060)] + [(w, t, -z, a, b, .0060) for z, w, t, a, b in ARCH[::-1]]


def arch_frames(n=3):
    """Stations along the arch: middle, outwards, forwards, half height, half depth."""
    C = catm(arch_ctrl(), n); X = C[:, :3]; Tn = np.gradient(X, axis=0); Tn /= np.linalg.norm(Tn, axis=1, keepdims=True); b = np.array([1.0, 0, 0]) - Tn * Tn[:, :1]; b /= np.linalg.norm(b, axis=1, keepdims=True); return X, np.cross(b, Tn), b, C[:, 3], C[:, 4]


ARCH_IN, ARCH_WALL, ARCH_DEEP = 12, .0028, .0108      # the hollow back runs from this station to its mirror image; thickness of its walls, depth


def arch_grid():
    """Skin of the arch. Beside the legs a round casting whose front edge grows sharper upwards; between them a flat band with a broad facet in front and a back that is hollow between two walls."""
    X, o, f, H, W = arch_frames(); n = len(X); i = np.minimum(np.arange(n), n - 1 - np.arange(n)); S = np.where(np.arange(12) < 6, np.clip((i[:, None] - 3) / 4, 0, 1), np.clip((i[:, None] - 9.5) / 2.5, 0, 1)); r, m, t, d = .0060, .0060 * (1 - math.sqrt(.5)), ARCH_WALL, ARCH_DEEP; rows = []
    for x, u, v, h, w, s in zip(X, o, f, H, W, S):
        soft = np.array([(h, w - r), (h - m, w - m), (h - r, w), (-h + r, w), (-h + m, w - m), (-h, w - r), (-h, -w + r), (-h + m, -w + m), (-h + r, -w), (h - r, -w), (h - m, -w + m), (h, -w + r)])
        hard = np.array([(h, w - .0044), (h - .0022, w - .0022), (h - .0044, w), (-h + .0030, w), (-h + .0015, w - .0015), (-h, w - .0030), (-h, -w), (-h + t, -w), (-h + t + .0012, -w + d), (h - t - .0012, -w + d), (h - t, -w), (h, -w)]); q = soft + (hard - soft) * s[:, None]; rows.append(x + q[:, :1] * u + q[:, 1:] * v)
    g = grid(np.array(rows), closed_v=True, angle=24); nf, ar = face_normals(g.V, g.F); mid = np.repeat(X, 12, 0)[g.F].mean(1)
    if (np.einsum('ij,ij->i', g.V[g.F].mean(1) - mid, nf) * ar).sum() < 0: g.F = g.F[:, ::-1].copy()
    a, b = np.divmod(g.F, 12); k = S[a, b][..., None]; smooth, crisp = g.copy().normals(60).N, g.normals(24).N; N = smooth * (1 - k) + crisp * k; g.N = N / np.linalg.norm(N, axis=2, keepdims=True); return g


def arch_ribs(k=6):
    """The ribs in its back: a zigzag from wall to wall, from the floor nearly up to the edge."""
    X, o, f, H, W = arch_frames(); e = np.arange(len(X)); at_ = lambda A_, u: np.stack([np.interp(u, e, c) for c in A_.T]) if A_.ndim == 2 else float(np.interp(u, e, A_)); V, F = [], []; q = np.linspace(ARCH_IN + .25, len(X) - 1.25 - ARCH_IN, k + 1); t = ARCH_WALL
    for i, (a, b) in enumerate(zip(q[:-1], q[1:])):
        P_ = []
        for u, s in ((a, 1 if i % 2 else -1), (b, -1 if i % 2 else 1)): h, w, y = at_(H, u), at_(W, u), at_(f, u); P_.append((at_(X, u) + at_(o, u) * s * (h - t - .0004), y, w))
        r = P_[1][0] - P_[0][0]; r /= np.linalg.norm(r); c = np.cross(P_[0][1], r); c /= np.linalg.norm(c); j = len(V) * 8; V.append([p + y * z + c * sg * th for p, y, w in P_ for z, th in ((-w + .0016, .0010), (-w + ARCH_DEEP + .0002, .0016)) for sg in (1, -1)])
        F += [(j + x, j + y, j + z) for a_, b_, c_, d_ in ((0, 1, 5, 4), (0, 4, 6, 2), (1, 3, 7, 5)) for x, y, z in ((a_, b_, c_), (a_, c_, d_))]
    g = Geo(np.array(V).reshape(-1, 3), np.array(F)); nf, _ = face_normals(g.V, g.F); c = np.array(V).mean(1)[np.repeat(np.arange(k), 6)]
    m = ((g.V[g.F].mean(1) - c) * nf).sum(1) < 0; g.F[m] = g.F[m][:, ::-1]; return g.normals(20)


LUG_Z = (.0562, .1007)


def lug():
    """Axle clamp (z > 0): the barrel round the axle with its field, and the two lips of the slot in front of it, where the pinch bolts sit."""
    z0, z1 = LUG_Z; r = .0204; bar = lathe([(.0131, z0), (r - .0016, z0), (r, z0 + .0016), (r, z0 + .0120), (r, z1 - .0130), (r, z1 - .0016), (r - .0016, z1), (.0131, z1), (.0131, z1 - .0060)], 24, (AXW, 0, 0), (0, 0, 1), angle=30); f = cyl((AXW, 0, z0), (AXW, 0, z1), r, None, .0012)
    lip = lambda s_: plate(outline(lambda x, y: np.maximum(box2((AXW + .0175, s_ * .0054), (.0125, .0044), .0030)(x, y), -circ2((AXW, 0), .0160)(x, y)), (.04, -.02), (.09, .02), tol=.0003), [], z0 + .0010, z1 - .0010, .0014, angle=32)
    return bar, f, cat([lip(1), lip(-1)])


@cached
def g_lowers():
    """Lower legs and arch, joined like a casting; axle clamps."""
    leg, fl = leg_grid(), mir(f_leg()); arch, fa = arch_grid(), tube(arch_ctrl(), lat=(1, 0, 0), n=26); g = cast([(pair(leg), fl), (arch, fa)], .016)
    bar, fb, lips = lug(); g = cast([(g, lambda p: smin(fl(p), fa(p), .016)), (pair(bar), mir(fb))], .009)
    c = STW + np.sqrt(np.maximum(0, .0292 ** 2 - (np.abs(g.V[:, 2]) - STZ) ** 2)); m = (g.V[:, 1] > .3460) & (g.V[:, 0] > STW + .012) & (g.V[:, 0] < c); g.V[m, 0] = c[m]      # the foot of the arch stays in front of the lower crown, which passes behind it when the fork bottoms out
    return fk(cat([g, arch_ribs(), pair(lips), g_bands()]))


BAND = .2126, .2160                                   # the coloured ring round the legs, under the foot of the arch: from / to
def g_bands():
    """The ring round either leg, a hair proud of it, with the corners of the leg itself: painted on, it would end where the skin of the arch begins."""
    a, b = BAND; r = [float(np.interp(t, *zip(*LEG))) for t in BAND]; return pair(lathe([(r[0] - .0006, a), (r[0] + .0004, a + .0002), (r[1] + .0004, b - .0002), (r[1] - .0006, b)], 22, (STW, 0, STZ), (0, 1, 0), angle=30))


def g_lowers_black():
    """Wiper seals with their spring, foot nuts."""
    wip = lathe([(.0238, .3398), (.0271, .3398), (.0281, .3408), (.0281, .3454), (.0274, .3466), (.0240, .3474), (.0236, .3488), (.0225, .3497), (.0203, .3508)], 32, (STW, 0, STZ), (0, 1, 0), angle=32)      # it stands 3 mm proud of the leg: both have corners, and at the same radius they came through each other like the teeth of a saw
    nut = lathe([(.0154, -.0368), (.0154, -.0394), (.0145, -.0404), (.0108, -.0408), (.0100, -.0400), (0, -.0400)], 28, (STW, 0, STZ), (0, 1, 0), angle=30)
    return fk(pair(cat([wip, nut])))


def g_fender():
    """Small mudguard under the brace: a thin shell that follows the tyre 13 mm above its knobs, its rim turned down at the sides; it ends in front of the lower crown, which comes past when the fork is pushed in."""
    A_ = np.radians([.8, 2.6, 5.2, 7.8, 9.8, 10.6]); W = np.array([.0270, .0345, .0372, .0350, .0275, .0150]); X = np.array([-1, -.78, -.36, .36, .78, 1]); rows = lambda d: np.array([[((AXW + r * math.sin(a)), r * math.cos(a), x * w) for x in X for r in (.3752 - d - 9.5 * (x * w) ** 2,)] for a, w in zip(A_, W)])
    o, i = rows(0), rows(.0018); g = []; flip = lambda q, a: Geo(q.V, q.F[:, ::-1].copy()).normals(a)
    for q, sg in ((o, 1), (i, -1)): p = grid(q, angle=60); n, _ = face_normals(p.V, p.F); g.append(p if n[:, 1].mean() * sg > 0 else flip(p, 60))
    ring_ = [(0, j) for j in range(5)] + [(k, 5) for k in range(5)] + [(5, j) for j in range(5, 0, -1)] + [(k, 0) for k in range(5, 0, -1)]; e = grid(np.array([[q[a] for a in ring_] for q in (o, i)]), closed_v=True, angle=40); n, _ = face_normals(e.V, e.F); c = e.V[e.F].mean(1) - o.reshape(-1, 3).mean(0); e = e if (n * c).sum(1).mean() > 0 else flip(e, 40)
    pin = lathe([(.0058, 0), (.0058, .0150)], 10, (.0705, .3700, .0135), (0, 1, 0)); return fk(cat([*g, e, pair(pin)]))


def g_lowers_metal():
    """Axle with its head, pinch bolts, bleeders on the back of the legs, ribbed rebound knob under the right leg, bolt of the air shaft under the left one."""
    ring_ = fin(lathe([(.0126, .0950), (.0126, .1010), (.0117, .1020), (.0098, .1020), (.0092, .1012), (.0086, .1002), (.0030, .1002)], 26, (AXW, 0, 0), angle=30), 'Ano', '#6a6c71'); hexa = bolt((AXW, 0, .0998), (0, 0, 1), .0084, .0016, segs=14, tint='#8d9095')
    pinch = [fin(bolt((AXW + .0205, .0092, z), (0, 1, 0), .0040, .0032, segs=10, tint='#b9bcc0'), 'Metal') for z in (.0690, .0890)]
    bleed = fin(lathe([(.0052, -.0010), (.0052, .0010), (.0030, .0018), (0, .0024)], 12, (STW - .0239, .3320, STZ), (-1, 0, 0), angle=30), 'Ano', '#8d9095')
    reb = knurled([(.0068, -.0398), (.0078, -.0412), (.0092, -.0422), (.0092, -.0486), (.0080, -.0498), (.0050, -.0502), (.0044, -.0494), (0, -.0494)], 14, .0009, (STW, 0, STZ), (0, 1, 0), '#b3202c')
    air = fin(bolt((STW, -.0402, -STZ), (0, -1, 0), .0072, .0030, segs=14, tint='#8d9095'), 'Ano')
    side = cat([ring_, hexa, *pinch, bleed]); return fk(cat([side, side.mirror_z(), reb, air]))


def plan(f2, z0, z1, r):
    """Field: 2D shape in the (w, z) plane, extruded along t from z0 to z1 with edges rounded by r."""
    m_, h = (z0 + z1) / 2, (z1 - z0) / 2
    def f(p):
        a = f2(p[:, 0], p[:, 2]) + r; b = np.abs(p[:, 1] - m_) - h + r
        return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r
    return f


def crown_plan(x, y):
    """Outline of a crown in the (w, z) plane: hub, two arms bending forward, seats of the clamps."""
    y = np.abs(y); return U2(circ2((0, 0), .0300), (cap2((.0070, .0160), (STW - .0010, STZ - .0130), .0250, .0205), .014), (circ2((STW, STZ), .0268), .010))(x, y)


def crown_clamp(k0, k1):
    """Stanchion clamp (z > 0), one piece with its two ears: open at the back, where the pinch bolts pull the slot together."""
    s, r, e = .0009, .0279, .0078                                            # half slot, outer radius, half width over both ears
    a = np.linspace(math.pi - math.asin(e / r), -math.pi + math.asin(e / r), 19); x0 = -.0405
    o = [(r * math.cos(q), r * math.sin(q)) for q in a] + [(x0 + .0020, -e), (x0, -e + .0020), (x0, -s)]
    b = np.linspace(-math.pi + math.asin(s / .0203), math.pi - math.asin(s / .0203), 8); o += [(.0203 * math.cos(q), .0203 * math.sin(q)) for q in b] + [(x0, s), (x0, e - .0020), (x0 + .0020, e)]
    return plate(np.array(o)[::-1], [], k0, k1, .0015, angle=32).xf(CROWN_PL).move((STW, 0, STZ))


@cached
def g_crowns():
    """Two crowns milled from the solid: a thick plate with a deep pocket in each arm (a second, smaller one below), a hub around the steerer, and split clamps."""
    out = []; lo, hi = (-.045, -.120), (.070, .120)
    for name, (c0, c1, k0, k1) in CROWNS.items():
        low = name == 'lower'; o = outline(crown_plan if low else U2(crown_plan, (box2((.0135, 0), (.0285, .0322), .008), .005)), lo, hi, tol=.00035)
        def pk(sg, g=0.0): return lambda x, y: smax(smax(smax(crown_plan(x, y) + .0046 - g, .0342 - g - np.hypot(x, y), .005), .0318 - g - np.hypot(x - STW, y - sg * STZ), .005), (.016 if low else .0350) - sg * y, .004)
        win = [outline(pk(sg), lo, hi, tol=.00035) for sg in (1, -1)]; z = (c0 + .0052, c1 - .0070) if low else (c0 + .0030, c1 - .0060); fl = [plate(outline(pk(sg, .0014), lo, hi, tol=.0008), [], *z, 0) for sg in (1, -1)]
        pl = cat([plate(o, win, c0, c1, .0017) if low else lid(o, win, c0, c1, .0017, back=True), *fl]).xf(CROWN_PL)
        if low: boss = lathe([(.0262, c0 + .001), (.0262, c0 - .0018), (.0248, c0 - .0030), (.0190, c0 - .0030), (.0180, c0 - .0016), (0, c0 - .0016)], 24, (0, 0, 0), (0, 1, 0), angle=30)
        else: boss = lathe([(.0225, c1 - .001), (.0225, c1 + .0012), (.0214, c1 + .0022), (.0150, c1 + .0022)], 28, (0, 0, 0), (0, 1, 0), angle=30)
        out += [pl, boss, pair(crown_clamp(k0, k1))]
    out.append(boxg((NAME_W - .0312, .0132, .0535), ((NAME_W + .0312) / 2, sum(CROWNS['lower'][:2]) / 2, 0), None, .0010)); return fk(cat(out))


def g_crown_bolts():
    out = []
    for c0, c1, k0, k1 in CROWNS.values():
        for t in (k0 + .0090, k1 - .0090): out.append(bolt((STW - .0342, t, STZ + .0076), (0, 0, 1), .0042, .0036, segs=8, tint='#b9bcc0'))
    return fk(pair(cat(out)))


NAME_W = .0378                                        # front of the flat bar on the lower crown that carries the name: the crown itself is hollow there, and in the lighter model of a ride its skin came through the letters


def d_marks():
    """Laser print: name on the front of the lower crown, torque beside its pinch bolts."""
    c0, c1, k0, k1 = CROWNS['lower']; W, H = PATCH['stem_marks'][:2]; L, y0 = .0500, .0046; a = .5 - L / W / 2; zs = (L / 2, -L / 2); m = (c0 + c1) / 2; h = (H - y0) / 2
    g = grid(np.array([[(NAME_W + .0002, m + s * h, z) for s in (-1, 1)] for z in zs]), uv=np.array([[atlas_uv('stem_marks', a + (L / 2 - z) / W, v) for v in (y0 / H, 1.0)] for z in zs]), angle=60); n, _ = face_normals(g.V, g.F)
    if n[:, 0].mean() < 0: g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy(); g.normals(60)
    b = [sticker('stem_marks', (STW - .0337, (k0 + k1) / 2, s * (STZ + .0078)), (0, -s, 0), (1, 0, 0), .74, (0, 0, .0124 / W, .0044 / H)) for s in (1, -1)]; return fk(cat([g.tint((1, 1, 1)), *b]))


def g_stanchions():
    """40 mm tubes."""
    return fk(pair(lathe([(.0200, .226), (.0200, .7170), (.0190, .7184), (0, .7184)], 32, (STW, 0, STZ), (0, 1, 0))))


def knurled(prof, n, depth, at_, d, tint, finish='Ano'):
    """Turned knob with n grooves on its largest radius."""
    pr = np.asarray(prof, float); a = np.arange(2 * n) * math.pi / n; R_ = pr[:, 0].max(); k = np.where(np.isclose(pr[:, 0], R_, atol=3e-4)[:, None] & (np.arange(2 * n) % 2 == 1)[None], depth, 0.0); r = pr[:, :1] - k
    g = grid(np.stack([r * np.cos(a), r * np.sin(a), np.repeat(pr[:, 1:2], 2 * n, 1)], -1), closed_v=True, angle=28); n_, ar = face_normals(g.V, g.F)
    if (np.einsum('ij,ij->i', g.V[g.F].mean(1) - [0, 0, pr[:, 1].mean()], n_) * ar).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
    return fin(g.xf(basis(d), at_), finish, tint)


def g_fork_accent():
    """Dials on the damper (right): fast compression outside, slow compression on top of it; ring of the air side (left)."""
    c = (STW, 0, STZ); r = knurled([(.0118, .7202), (.0132, .7206), (.0132, .7252), (.0122, .7262), (.0070, .7262)], 12, .0010, c, (0, 1, 0), '#ffffff')
    l = lathe([(.0150, .7200), (.0156, .7204), (.0156, .7222), (.0148, .7228), (.0068, .7229)], 20, (STW, 0, -STZ), (0, 1, 0), angle=30); r.UV = None; return fk(cat([r, l]))


def g_bumpers():
    """Rubber frame bumpers on the stanchions."""
    b = lathe([(.0202, .6170), (.0236, .6172), (.0245, .6184), (.0245, .6210), (.0239, .6216), (.0239, .6324), (.0245, .6330), (.0245, .6356), (.0236, .6368), (.0202, .6370)], 24, (STW, 0, STZ), (0, 1, 0), angle=35)
    k = boxg((.0120, .0170, .0150), (STW - .0225, .6270, STZ - .0050), None, .0020); return fk(pair(cat([b, k])))


def g_fork_caps():
    """Black top caps, the small dial of the damper, the valve cap of the air side, steerer cap with its bolt."""
    out = []
    for sg in (1, -1): out.append(fin(lathe([(.0198, .7158), (.0198, .7192), (.0186, .7204), (.0116, .7204)], 24, (STW, 0, sg * STZ), (0, 1, 0), angle=30), 'Ano', ANO))
    out.append(knurled([(.0062, .7258), (.0076, .7264), (.0076, .7302), (.0066, .7310), (0, .7310)], 8, .0008, (STW, 0, STZ), (0, 1, 0), '#8d9095')); out.append(knurled([(.0070, .7226), (.0082, .7230), (.0082, .7278), (.0070, .7288), (0, .7288)], 9, .0007, (STW, 0, -STZ), (0, 1, 0), '#5f6166'))
    st = fin(lathe([(.0170, .7100), (.0170, .7120), (.0156, .7132), (.0070, .7132)], 20, (0, 0, 0), (0, 1, 0), angle=30), 'Ano', '#5f6166')
    return fk(cat([*out, st, fin(bolt((0, .7130, 0), (0, 1, 0), .0076, .0016, segs=14), 'Metal', '#8d9095')]))


def to_fork(p):
    """Bike space -> fork space (w, t, z)."""
    q = np.asarray(p, float) - [S0[0], S0[1], 0]; return np.stack([q[..., 0] * SF[0] + q[..., 1] * SF[1], q[..., 0] * SU[0] + q[..., 1] * SU[1], q[..., 2]], -1)


BARW, BART = .0474, .7345                             # bar clamp in fork space


STEM_IN, STEM_OUT = .0185, .0305                      # the cheeks of the stem: |z| from, to


STEM_FACE = [(.0186, .7178), (.0260, .7375)]          # the slope between the cheeks that looks at the rider: (w, t) from, to


@cached
def g_stem():
    """BOYNUZ: direct-mount stem milled from one block. Two cheeks stand on the upper crown beside the steerer and carry the clamp; the bridge between them is set back, the face plate is one piece with two windows."""
    c = (BARW, BART); lo, hi = (-.022, .698), (.080, .768); s0 = BARW + .0060; bore = circ2(c, .0177); lug = [(cap2((BARW - .0040, BART + s * .0248), (BARW + .0148, BART + s * .0248), .0053, .0050), .0025) for s in (1, -1)]
    foot = poly2(round_poly([(-.0130, .7095), (.0416, .7095), (.0440, .7190), (.0350, .7480), (.0290, .7470), (.0150, .7215), (.0085, .7176), (-.0130, .7176)], [.001, .001, .002, .004, .004, .012, .008, .003], 3))
    cheek = lambda x, y: np.maximum(U2(circ2(c, .0243), (foot, .003), *lug)(x, y), -bore(x, y)); a, b = STEM_FACE; back_ = poly2([(a[0], .7095), (.0416, .7095), (.0416, .7480), (b[0] + .0050, .7450), b, a]); mid = lambda x, y: np.maximum(U2(circ2(c, .0212), (back_, .002))(x, y), -bore(x, y))
    cut2 = lambda f, sg, x0: outline(lambda x, y: np.maximum(f(x, y), sg * (x - x0)), lo, hi, tol=.0005); ed = lambda g: cut_edges(fin(g, 'Ano', ANO))
    r = cat([plate(cut2(cheek, 1, s0), [], STEM_IN, STEM_OUT, .0011, angle=32), plate(cut2(cheek, -1, s0 + .0014), [], STEM_IN, STEM_OUT, .0011, angle=32)])
    m = cat([plate(cut2(mid, 1, s0), [], -STEM_IN - .001, STEM_IN + .001, 0, angle=32), plate(cut2(lambda x, y: np.maximum(np.maximum(circ2(c, .0222)(x, y), -bore(x, y)), np.abs(y - BART) - .0125), -1, s0 + .0014), [], -STEM_IN - .001, STEM_IN + .001, 0, angle=32)])
    return fk(cat([pair(ed(r)), fin(m, 'Ano', '#3a3a3c')]))


def g_stem_bolts():
    z = (STEM_IN + STEM_OUT) / 2; out = [bolt((BARW + .0148, BART + s * .0248, z), (1, 0, 0), .0036, .0034, segs=8, tint='#b9bcc0') for s in (-1, 1)] + [bolt((w, .7172, z), (0, 1, 0), .0044, .0040, segs=9, tint='#b9bcc0') for w in (-.0068, .0070)]
    return fk(pair(cat(out)))


def d_stem():
    """BOYNUZ on the slope of the stem, read by the rider."""
    w, h = PATCH['stem'][:2]; a, b = [np.array([q[0], q[1], 0]) for q in STEM_FACE]; d = (b - a) / np.linalg.norm(b - a); n = np.array([-d[1], d[0], 0]); m = (a + b) / 2
    return fk(decal('stem', lambda u, v: m + n * .0003 + d * ((v - .5) * h)[..., None] + np.array([0, 0, 1.0]) * ((u - .5) * w)[..., None], 1, 1, lambda p: np.tile(n, (len(p), 1))))


BAR = [(.4880, .6680, 0), (.4880, .6680, .0360), (.4877, .6692, .0580), (.4866, .6745, .0850), (.4846, .6812, .1130), (.4817, .6858, .1420), (.4782, .6884, .1700), (.4669, .6939, .2500), (.4550, .7000, .3350), (.4459, .7046, .4000)]


def bar_at(z):
    """Point and unit direction (towards the bar end) on the right half of the bar."""
    c = catm(BAR, 12); i = np.interp(abs(z), c[:, 2], np.arange(len(c))); k = int(min(i, len(c) - 2)); p = c[k] + (c[k + 1] - c[k]) * (i - k)
    d = c[min(k + 2, len(c) - 1)] - c[max(k - 1, 0)]; d /= np.linalg.norm(d)
    return (p, d) if z >= 0 else (p * [1, 1, -1], d * [1, 1, -1])


def g_bar():
    c = catm(BAR, 2)[:-2]; r = np.interp(c[:, 2], [.034, .100, .125], [.0175, .0122, .0111]); keep = thin(np.c_[c, r], .00025); c, r = c[keep], r[keep]
    c2 = np.concatenate([(c * [1, 1, -1])[:0:-1], c]); r2 = np.concatenate([r[:0:-1], r]); return sweep(c2, r2, 12, caps=False, angle=50)


GRIP0, GRIP1 = .2640, .3985


def g_grips():
    """Lock-on grips, slightly barrelled; the rubber pattern is the patch 'grip', once around."""
    p0, _ = bar_at(GRIP0); p1, _ = bar_at(GRIP1); d = (p1 - p0) / np.linalg.norm(p1 - p0); L = np.linalg.norm(p1 - p0); pr = [(.0120, .0085), (.0150, .0086), (.0161, .0097), (.0161, .0360), (.0165, L * .52), (.0162, L - .0190), (.0163, L - .0104)]; n = 26; w = PATCH['grip'][0]
    uv = np.array([[atlas_uv('grip', np.clip((z - .0085) / w, 0, 1), k / n) for k in range(n + 1)] for _, z in pr]); return pair(lathe(pr, n, p0, d, angle=40, uv=uv))


def g_grip_rings():
    """The clamp of each grip in the accent colour, on the inside: turned ring with a groove, broken edges."""
    p0, _ = bar_at(GRIP0); p1, _ = bar_at(GRIP1); d = (p1 - p0) / np.linalg.norm(p1 - p0)
    return pair(lathe([(.0112, 0), (.0164, 0), (.0174, .0010), (.0174, .0030), (.0170, .0034), (.0170, .0042), (.0174, .0046), (.0174, .0074), (.0165, .0084), (.0140, .0087)], 26, p0, d, angle=30))


# brake levers: plane E = forward and down from the bar
LE = np.array([math.cos(math.radians(-33)), math.sin(math.radians(-33)), 0.0]); LN = np.array([-LE[1], LE[0], 0.0])


def lv(z, e, n=0.0): p, _ = bar_at(z); return p + LE * e + LN * n


LEVER_Z = .2050                                      # clamp of the brake levers on the bar: so far inside that the index finger of a hand on the grip lies on the hooked end of the blade, not beside the pivot
LEVER_P = lv(LEVER_Z + .0200, .0425)                   # pivot of the blade


def g_grip_ends():
    """Outer ends of the grips: a thick rubber ring, in it a turned plug with its bolt; the small screw of the inner clamp in its boss."""
    p0, _ = bar_at(GRIP0); p1, _ = bar_at(GRIP1); d = (p1 - p0) / np.linalg.norm(p1 - p0); L = np.linalg.norm(p1 - p0); u = np.cross(d, [1.0, 0, 0]); u /= np.linalg.norm(u) * np.sign(u[1])
    b = lathe([(.0150, L - .0106), (.0172, L - .0100), (.0179, L - .0088), (.0179, L - .0030), (.0170, L - .0008), (.0154, L), (.0140, L - .0004), (.0134, L - .0022)], 26, p0, d, angle=50); c = lathe([(.0136, L - .0022), (.0136, L - .0010), (.0128, L - .0004), (.0070, L - .0004), (.0058, L - .0010)], 24, p0, d, angle=30)
    return pair(cat([fin(b, 'Rubber', '#232427'), fin(c, 'Ano', '#5f6166'), fin(bolt(p0 + d * (L - .0016), d, .0050, .0008, segs=14), 'Metal', '#8d9095'), fin(boxg((.0070, .0052, .0062), p0 + d * .0042 + u * .0160, np.stack([np.cross(u, d), u, d], 1), .0010), 'Ano', '#2a2b2e'), fin(bolt(p0 + d * .0042 + u * .0186, u, .0023, .0008, segs=9), 'Metal', '#b9bcc0')]))


def lever_box():
    """Axes of the right brake lever: along the bar outwards, forward and down in the plane of the blade, out of that plane."""
    x = bar_at(LEVER_Z - .0050)[1]; n = LN - x * (LN @ x); n /= np.linalg.norm(n); return np.stack([x, np.cross(n, x), n], 1)


def lever_xf(): return lever_box(), bar_at(LEVER_Z)[0]


def bar_clamp(r, w, lug, gap=.0010):
    """Clamp ring around the x axis (the bar) with a lug towards -y, slotted there."""
    a = math.asin(gap / 2 / r); q = lambda R_, t: [(-R_ * math.cos(k), R_ * math.sin(k)) for k in t]; e = .0056; ro = r + .0036; b = math.asin(e / ro)
    o = np.array([(-ro - lug, gap / 2), (-ro - lug, e - .0012), (-ro - lug + .0012, e)] + q(ro, np.linspace(b, 2 * math.pi - b, 20)) + [(-ro - lug + .0012, -e), (-ro - lug, -e + .0012), (-ro - lug, -gap / 2)] + q(r, np.linspace(2 * math.pi - a, a, 11)))
    f = 1 if sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(o, np.roll(o, -1, 0))) > 0 else -1; return plate(o[::f], [], -w / 2, w / 2, .0009, angle=34).xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.0]]))


LEVER_LID = (-.0135, .0278, .0178)                    # middle of the lid of the reservoir, in the axes of lever_xf()


@cached
def g_lever_body():
    """ZAPT master cylinder: turned barrel parallel to the bar with a collar and cut rings, square reservoir with a screwed lid on top of it, fork for the blade, slotted clamp."""
    M3, o = lever_xf(); X = (1, 0, 0); A_ = lambda g, c=ANO: fin(g, 'Ano', c); ed = lambda g, ax=(0, 0, 1): cut_edges(g, ax=ax, col='#8b8d92', finish='Ano'); pv = (LEVER_P - o) @ M3; lx, ly, lz = LEVER_LID; out = []
    out.append(A_(lathe([(0, -.0440), (.0056, -.0440), (.0062, -.0430), (.0062, -.0390), (.0084, -.0374), (.0084, -.0338), (.0079, -.0334), (.0079, -.0322), (.0084, -.0318), (.0084, .0085), (.0076, .0100), (.0076, .0218), (.0062, .0228), (0, .0228)], 20, (0, ly, 0), X, angle=34)))
    out.append(ed(A_(lid(round_poly([(-.0212, -.0100), (.0212, -.0100), (.0212, .0100), (-.0212, .0100)], .0046, 4), [], .0010, lz - .0012, .0014, angle=34).move((lx, ly, 0)))))
    out.append(cut_edges(fin(lid(round_poly([(-.0204, -.0092), (.0204, -.0092), (.0204, .0092), (-.0204, .0092)], .0040, 4), [], lz - .0014, lz, .0005, angle=34).move((lx, ly, 0)), 'Satin', '#161719'), '#b0b3b8'))
    out += [fin(bolt((lx + s * .0172, ly + t * .0062, lz - .0002), (0, 0, 1), .0018, .0008, segs=9), 'Metal', '#b9bcc0') for s in (-1, 1) for t in (-1, 1)]
    ear = outline(U2(cap2((.0080, ly - .0010), (.0170, ly + .0030), .0070, .0070), (cap2((.0170, ly + .0030), pv[:2], .0070, .0062), .004)), (-.02, 0), (.06, .07), tol=.0003); out += [ed(A_(lid(ear, [], *q, .0008, up=u_, back=True, angle=34))) for q, u_ in (((.0050, .0082), True), ((-.0082, -.0050), False))]
    out.append(A_(boxg((.0120, .0130, .0120), (0, .0165, 0), None, .0016))); out.append(ed(A_(bar_clamp(.0113, .0112, .0092)), ax=(1, 0, 0))); return pair(cat(out).xf(M3, o))


def g_lever_blade():
    """One-finger blade cut from plate: a boss at the pivot, holes in the root, a slim waist, a hook at the tip."""
    M3, o = lever_xf(); pv = ((LEVER_P - o) @ M3)[:2]; c = catm([(*pv, 0), (.0270, .0505, 0), (.0400, .0562, 0), (.0520, .0582, 0), (.0700, .0584, 0), (.0860, .0600, 0), (.0960, .0640, 0), (.1010, .0690, 0)], 5)[:, :2]
    s_ = np.linspace(0, 1, len(c)); r = np.interp(s_, [0, .12, .3, .55, .8, .93, 1], [.0066, .0062, .0052, .0041, .0036, .0038, .0034]); f = U2(cap2(c[0], c[1], r[0], r[1]), *[(cap2(c[i], c[i + 1], r[i], r[i + 1]), .0) for i in range(1, len(c) - 1)])
    k = np.linspace(.20, .50, 4); hol = [circle(q_, 10, (float(np.interp(t, s_, c[:, 0])), float(np.interp(t, s_, c[:, 1])))) for t, q_ in zip(k[:3], (.0026, .0024, .0018))]              # no smaller air than this between their chamfers and the one of the blade, or the filler leaves its face open
    g = plate(outline(f, (0, .02), (.14, .09), tol=.00028), hol, -.0046, .0046, .0013, angle=34); return pair(g.xf(M3, o))


def g_lever_bits():
    """Pivot pin, clamp screw, the fitting of the hose with its nut."""
    M3, o = lever_xf(); pv = (LEVER_P - o) @ M3; ly = LEVER_LID[1]
    out = [lathe([(.0040, -.0090), (.0040, .0084), (.0032, .0092), (.0018, .0092), (.0014, .0084), (0, .0084)], 14, (pv[0], pv[1], 0), (0, 0, 1), angle=30).tint('#b9bcc0'), bolt((0, -.0195, .0050), (0, 0, 1), .0032, .0030, segs=12, tint='#b9bcc0'), lathe([(.0043, 0), (.0043, .0036), (.0038, .0042)], 6, (-.0440, ly, 0), (-1, 0, 0), angle=30).tint('#8d9095'), lathe([(.0036, .0036), (.0036, .0062), (.0029, .0070), (.0029, .0098)], 12, (-.0440, ly, 0), (-1, 0, 0), angle=30).tint('#55585d')]
    return pair(cat(out).xf(M3, o))


def g_lever_dial():
    """Reach dial, in the colour of the small parts."""
    M3, o = lever_xf(); g = knurled([(.0030, .0222), (.0052, .0230), (.0052, .0274), (.0044, .0282), (0, .0282)], 9, .0006, (0, LEVER_LID[1], 0), (1, 0, 0), '#ffffff'); g.UV = None; return pair(g.xf(M3, o))


def d_levers():
    """ZAPT on both lids, read by the rider."""
    w, h = PATCH['zapt'][:2]; M3, o = lever_xf(); lx, ly, lz = LEVER_LID; out = []
    for sg in (1, -1):
        k = np.array([1, 1, sg]); m, X_, Y_, n = (o + M3 @ np.array([lx, ly, lz + .0002])) * k, M3[:, 0] * sg * k, M3[:, 1] * k, M3[:, 2] * k
        out.append(decal('zapt', lambda u, v: m + X_ * ((u - .5) * w * .92)[..., None] + Y_ * ((v - .5) * h * .92)[..., None], 1, 1, lambda p: np.tile(n, (len(p), 1))))
    return cat(out)


SHIFT_TAIL = .0440, 40.0                              # where the cable leaves the shifter: distance from the middle of its pod, angle backwards from the bar


def shifter_box():
    """Axes of the shifter (along the bar outwards, forward, across), its origin on the bar and the side the pod hangs on."""
    p, d = bar_at(.1640); dn = np.array([-.30, -.954, 0]); dn -= d * (dn @ d); dn /= np.linalg.norm(dn); fw = np.cross(dn, d); fw *= np.sign(fw[0]); M3 = np.stack([d, fw, np.cross(d, fw)], 1); return M3, p, np.sign(M3[:, 2] @ dn)


@cached
def g_shifter():
    """Seven-speed trigger on the right, under the bar and inboard of the brake: a flat pod with a cover, clamp, thumb paddle, release and the barrel adjuster of the cable."""
    M3, p, s = shifter_box(); z = lambda a, b: tuple(sorted((s * a, s * b))); lo, hi = (-.06, -.06), (.07, .06); L, k = SHIFT_TAIL; t = np.array([-math.cos(math.radians(k)), -math.sin(math.radians(k))]); m = np.array([.004, .003])
    pod = outline(U2(circ2(m, .0178), (cap2(m, m + t * .0255, .0112, .0062), .006)), lo, hi, tol=.0006); out = [cut_edges(fin(lid(pod, [], *z(.0185, .0315), .0024, up=s > 0, back=True, angle=34), 'Ano', ANO), '#5f6166', 'Ano'), fin(lid(outline(circ2((.004, .003), .0132), lo, hi, tol=.0004), [], *z(.0310, .0330), .0007, up=s > 0, angle=34), 'Satin', '#161719')]
    out.append(fin(boxg((.0110, .0180, .0100), (.0020, .0010, s * .0160), None, .0018), 'Ano', ANO)); out.append(cut_edges(fin(bar_clamp(.0113, .0104, .0088), 'Ano', ANO), '#77797d', 'Ano', ax=(1, 0, 0)))
    def pad(c, w, zz, th): return fin(lid(outline(U2(*[(cap2(a, b, ra, rb), .003) if i else cap2(a, b, ra, rb) for i, (a, b, ra, rb) in enumerate(zip(c[:-1], c[1:], w[:-1], w[1:]))]), lo, hi, tol=.0007), [], *z(zz, zz + th), .0008, up=s > 0, back=True, angle=34), 'Satin', '#26272a')
    out.append(pad([(.004, .003), (.0120, -.0140), (.0230, -.0265), (.0360, -.0310)], [.0062, .0048, .0062, .0078], .0328, .0038)); out.append(pad([(.004, .003), (.0200, .0060), (.0360, .0030)], [.0060, .0044, .0060], .0364, .0036)); out.append(fin(bolt((0, -.0193, .0050), (0, 0, 1), .0030, .0028, segs=8), 'Metal', '#b9bcc0'))
    out.append(knurled([(.0030, .0300), (.0042, .0306), (.0042, .0390), (.0034, .0398), (.0026, .0398)], 7, .0006, (*m, s * .0250), (*t, 0), '#5f6166')); return cat(out).xf(M3, p)


# number plate, in fork space
PL_W, PL_H, PL_C = .148, .126, (.0830, .7030)


def art_stem():
    """Slope of the stem: the name engraved in the black."""
    p = Art('stem', '#3a3a3c', .36, 1.0); P_, H_, _ = lettering('BOYNUZ', .0052, p.W / 2, p.H / 2 - .0026, wide=.78, t=.22, slant=.16, gap=.20, align=.5); return p.ink(p.mask(P_, holes=H_), '#e4e5e6', .5, 0.0, z=-.0001)


def art_zapt():
    """Lids and calipers: the name of the brakes."""
    p = Art('zapt', '#161719', .40); P_, H_, u = lettering('ZAPT', .0066, p.W / 2, p.H / 2 - .0033, wide=.90, t=.24, slant=.28, gap=.20, align=.5); return p.ink(p.mask(P_, holes=H_), '#f0ede6', .5)


def g_plate():
    """Front face of the number plate: uv 0..1 over the whole plate, u to the reader's right."""
    k = PL_W / .188; pts = round_poly([(-.094, .080), (.094, .080), (.094, -.030), (.062, -.080), (-.062, -.080), (-.094, -.030)], .014, 5) * k
    zz = np.array([-.0938, -.0915, -.087, -.080, -.070, -.060, -.052, -.035, -.012]) * k; zz = np.r_[zz, -zz[::-1]]; top, bot = [], []
    for z in zz:                                                           # columns across the width, clipped to the outline
        y = [a[1] + (b[1] - a[1]) * (z - a[0]) / (b[0] - a[0]) for a, b in zip(pts, np.roll(pts, -1, 0)) if (a[0] - z) * (b[0] - z) <= 0 and a[0] != b[0]]
        top.append(max(y)); bot.append(min(y))
    g2 = np.array([[(z, b + (t - b) * v) for v in (0, .3, .6, 1)] for z, t, b in zip(zz, top, bot)]); z, t = g2[..., 0], g2[..., 1]
    uv = np.stack([(PL_W / 2 - z) / PL_W, (PL_H / 2 - t) / PL_H], -1); X = np.stack([PL_C[0] + .0016 - z ** 2 / (2 * .26) - np.maximum(0, -t - .02) ** 2 * 2.0, PL_C[1] + t, z], -1)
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
    """One link along +x from roller to roller: two plates with round ends and a waist (patch 'link': edges, pins), with their thickness, and the roller. Odd links are scaled to .72 in z (inner plates)."""
    r, w, L = .0045, .0034, PITCH; e = np.radians([112, 143, 180, -143, -112]); lf = [(r * math.cos(t), r * math.sin(t)) for t in e]; rt = [(L - x, y) for x, y in lf[::-1]]; o = np.array(lf + [(L / 2, -w)] + rt + [(L / 2, w)])                  # corners of the left end from the top down, then the right one: counter-clockwise
    k = len(o); uv = atlas_uv('link', (o[:, 0] + r) / (L + 2 * r), (o[:, 1] + r) / (2 * r)); s = atlas_uv('fin_Metal', .5, .5); out = []
    for sg in (1, -1):
        cap = lambda z, tx, c: Geo(np.c_[o, np.full(k, z)], [(0, i, i + 1) if z * sg > .0025 and sg > 0 or z * sg < .0025 and sg < 0 else (0, i + 1, i) for i in range(1, k - 1)]).normals(30).tint(c)
        a = cap(sg * .0034, True, (1, 1, 1)); a.UV = uv[a.F]; b = cap(sg * .0023, False, '#6b6d72'); b.UV = np.tile(s, (len(b.F), 3, 1)); out += [a, b]
        V = np.concatenate([np.c_[o, np.full(k, sg * .0034)], np.c_[o, np.full(k, sg * .0023)]]); F = [t for i in range(k) for t in ((i, k + i, k + (i + 1) % k), (i, k + (i + 1) % k, (i + 1) % k))]; F = F if sg > 0 else [t[::-1] for t in F]; q = Geo(V, F).normals(60).tint('#a9acb1'); q.UV = np.tile(s, (len(q.F), 3, 1)); out.append(q)
    m = 7; a = (np.arange(m) + .5) * 2 * math.pi / m; R_ = np.stack([.0039 * np.cos(a), .0039 * np.sin(a)], 1); Vr = np.concatenate([np.c_[R_, np.full(m, .0023)], np.c_[R_, np.full(m, -.0023)]])
    Fr = np.array([t for i in range(m) for t in ((i, i + m, (i + 1) % m + m), (i, (i + 1) % m + m, (i + 1) % m))]); return cat([*out, on_finish(Geo(Vr, Fr).normals(80).tint('#84868b'), 'Metal')])


def printed(name, g, at, lift=.00018):
    """Print that lies on a surface like paint: the piece of the mesh g inside the patch, lifted by a hair. at(points) -> (u, v, outwards), u and v 0..1 inside.
    Shade and normals of g come to it in lay_labels()."""
    u, v, o = at(g.V); Q = np.c_[g.V + o * lift, u, v]; T = [Q[f] for f in g.F if np.abs(Q[f][:, 3:] - .5).max() < 4]
    for ax, s in ((3, -1), (3, 1), (4, -1), (4, 1)):
        out = []
        for p in T:
            d = s * (p[:, ax] - .5) - .5; q = []
            for i in range(len(p)):
                j = (i + 1) % len(p)
                if d[i] <= 0: q.append(p[i])
                if (d[i] < 0) != (d[j] < 0) and d[i] != 0 and d[j] != 0: q.append(p[i] + (p[j] - p[i]) * d[i] / (d[i] - d[j]))
            if len(q) > 2: out.append(np.array(q))
        T = out
    V, F = [], []
    for p in T: n = sum(map(len, V)); V.append(p); F += [(n, n + i, n + i + 1) for i in range(1, len(p) - 1)]
    V = np.concatenate(V); F = np.array(F); F = F[face_normals(V[:, :3], F)[1] > 1e-11]; return Geo(V[:, :3], F, None, atlas_uv(name, V[F][..., 3], V[F][..., 4])).normals(30).tint((1, 1, 1))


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
    """34T narrow-wide, direct mount: a black ring with teeth worn bright, five windows with a cut edge, a raised rim inside the teeth."""
    win = []; c0 = lambda c, r, a: (r * math.cos(c + a), r * math.sin(c + a)); rp = PITCH / (2 * math.sin(math.pi / N_RING))
    for i in range(5): t = i * 2 * math.pi / 5 + .35; win.append(round_poly([c0(t, .0545, -.46), c0(t, .0560, -.23), c0(t, .0565, 0), c0(t, .0560, .23), c0(t, .0545, .46), c0(t, .0300, .28), c0(t, .0288, 0), c0(t, .0300, -.28)], .0055, 3))
    g = plate(teeth(N_RING, .0028, .17, wide=.10), win, ZC - .0016, ZC + .0016, 0, angle=25); q = np.hypot(g.V[:, 0], g.V[:, 1]); k = np.clip((q - rp + .0012) / .0038, 0, 1); a = np.mod(np.arctan2(g.V[:, 1], g.V[:, 0]) / (2 * math.pi) * N_RING + .5, 2) < 1; g.V[:, 2] = ZC + (g.V[:, 2] - ZC) * (1 - k * np.where(a, .30, .55)); g.normals(28); g = tips(g, rp - .0050, rp + .0010, '#333437', '#b5b8bd')
    rib = cut_edges(fin(lid(circle(.0612, 48), win, ZC + .0004, ZC + .0030, .0009, angle=30), 'Ano', '#333437'), '#8d9095', 'Ano'); return cat([fin(g, 'Metal'), rib])


def g_idler():
    """18T pulley on the main pivot: steel teeth."""
    g = plate(teeth(N_IDLER, .0024, .22), [circle(.0268, 28)], ZC - .0014, ZC + .0014, 0, angle=25).tint('#6b6f75'); return on_finish(g, 'Brushed').move((*P, 0))


@cached
def g_crank_arm():
    """Right arm along +x, milled from the solid: slim waist, a long pocket with a floor in the outer face, rims that run round both bosses."""
    f = U2(circ2((0, 0), .0210), (cap2((.0100, 0), (.1580, 0), .0166, .0120), .012), (circ2((.165, 0), .0150), .007)); lo, hi = (-.03, -.03), (.19, .03); o = outline(f, lo, hi, tol=.0005)
    pk = lambda x, y: smax(smax(f(x, y) + .0044, .0262 - np.hypot(x, y), .004), .0205 - np.hypot(x - .165, y), .004); win = outline(pk, lo, hi, tol=.0005)
    g = cat([plate(o, [], -.0085, .0040, .0018, angle=32), plate(o, [win], .0004, .0085, .0015, angle=32)]); g = cut_edges(fin(g, 'Ano', ANO), '#77797d', 'Ano'); k = 1 - .16 * g.V[:, 0] / .165; g.V[:, 2] = crank_z(g.V[:, 0]) + g.V[:, 2] * k; return g


CRANK_L = np.diag([-1.0, -1.0, -1.0])


def g_crank_black():
    r = g_crank_arm(); return cat([r, r.copy().xf(CRANK_L)])


def tips(g, r0, r1, dark, light, c=(0, 0)):
    """Teeth worn bright by the chain: colour from `dark` at radius r0 to `light` at r1."""
    q = np.clip((np.hypot(g.V[:, 0] - c[0], g.V[:, 1] - c[1]) - r0) / (r1 - r0), 0, 1)[:, None]; g.C = np.array(bkit.lin(dark)) * (1 - q) + np.array(bkit.lin(light)) * q; return g


def cap3(a, b, r):
    """Capsule in the plane y = 0 between (x, z) a and b: the long hollow on the back of the crank."""
    a, b = np.array([a[0], 0, a[1]]), np.array([b[0], 0, b[1]]); d = b - a; L = d @ d
    return lambda p: np.linalg.norm((p - a - np.clip(((p - a) @ d) / L, 0, 1)[:, None] * d) * [1, .8, 1], axis=1) - r


def g_crank_accent():
    ring = lathe([(.0204, .0480), (.0236, .0500), (.0236, .0545), (.0226, .0555), (.0149, .0556)], 20, angle=30); return cat([ring, ring.copy().xf(CRANK_L)])


def g_crank_metal():
    c = fin(lathe([(.0132, .0786), (.0132, .0806), (.0122, .0816), (.0062, .0816)], 16, angle=30), 'Ano', '#5f6166')
    b = bolt((0, 0, .0800), (0, 0, 1), .0066, .0012, segs=12, tint='#8d9095'); sp = lathe([(.0150, -.0640), (.0150, .0640)], 12); ins = lathe([(.0098, .0862), (.0098, .0880), (.0090, .0888), (.0068, .0888), (.0060, .0872)], 14, (.165, 0, 0), angle=30); ins2 = lathe([(.0110, .0722), (.0110, .0736)], 16, (.165, 0, 0))
    r = cat([c, b, ins.tint('#c4c8cc'), ins2.tint('#8d9095')]); return cat([r, r.copy().xf(CRANK_L), sp.tint(DARK)])


def g_pedal():
    """Right pedal around its own centre (+-.052 in z, +-.0525 in x): thin concave platform milled from the solid, windows with bright cut edges, the tunnel of the axle, bosses round the pins."""
    o = round_poly([(-.0525, -.034), (-.0430, -.052), (.0430, -.052), (.0525, -.034), (.0525, .034), (.0430, .052), (-.0430, .052), (-.0525, .034)], .010, 4)
    w = [round_poly([(sx * .0130, -.0410), (sx * .0372, -.0410), (sx * .0432, -.0290), (sx * .0432, -.0050), (sx * .0130, -.0050)][::sx], .0045, 3) for sx in (1, -1)]
    w += [round_poly([(sx * .0130, .0410), (sx * .0372, .0410), (sx * .0432, .0290), (sx * .0432, .0050), (sx * .0130, .0050)][::-sx], .0045, 3) for sx in (1, -1)]
    g = cut_edges(fin(plate(o, w, -.0062, .0062, .0016, angle=30), 'Ano', '#434549'), '#94979c', 'Ano'); g.xf(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]]))     # (x, y, z) -> (x, z, -y)
    g.V[:, 1] *= .80 + .36 * (np.abs(g.V[:, 0]) / .0525) ** 2                      # concave: thin in the middle, thicker at the front and rear edge
    ax = fin(lathe([(.0088, -.0530), (.0098, -.0505), (.0083, -.0440), (.0081, .0440), (.0091, .0500), (.0082, .0532), (0, .0532)], 16, angle=35), 'Ano', '#3a3c40')
    bs = [fin(lathe([(.0036, -.0066), (.0036, .0066)], 8, (x, 0, z), (0, 1, 0), angle=60), 'Ano', '#434549') for x, z in PED_PINS if abs(x) < .04]; return cat([g, ax, *bs])

PED_PINS = [(sx * .0484, z) for sx in (-1, 1) for z in (-.031, -.0105, .0105, .031)] + [(sx * .0262, z) for sx in (-1, 1) for z in (-.0468, .0468)]


def g_pedal_pins():
    """Ten screwed pins on either side with a hexagon at the foot, the wrench flats of the axle, the cap of the bearing."""
    out = []
    for x, z in PED_PINS:
        for sy in (-1, 1): h = .0062 * (.80 + .36 * (abs(x) / .0525) ** 2) - .0006; out.append(lathe([(.0028, h), (.0028, h + .0014), (.0019, h + .0016), (.0017, .0114), (.0009, .0120), (0, .0120)], 6, (x, 0, z), (0, sy, 0), angle=40).tint('#c4c7cb'))
    out.append(lathe([(.0066, -.0640), (.0066, -.0585), (.0094, -.0583), (.0094, -.0533), (.0082, -.0518)], 16, angle=30).tint('#9a9da2')); out.append(bolt((0, 0, .0528), (0, 0, 1), .0056, .0012, segs=12, tint='#9a9da2')); return cat(out)


def art_pedal():
    """Name on the front and rear edge of the pedal, cut by a laser."""
    p = Art('pedal', '#434549', .36, 1.0); P_, H_, u = lettering('BİLEK', .0052, p.W / 2, p.H / 2 - .0026, wide=1.0, t=.21, slant=.20, gap=.22, align=.5); p.ink(p.mask(P_, holes=H_), '#dfe1e3', .5, 0.0)
    for sg in (1, -1): x = p.W / 2 + sg * (u / 2 + .0040); p.put(ticks(min(x, x + sg * .0070), p.H / 2, .0015, .0052, .0028, 3, .20), '#94979c', rough=.45)
    return p


def d_pedal():
    """The name on both long edges of the right pedal."""
    w, h = PATCH['pedal'][:2]; out = []
    for sg in (1, -1): out.append(decal('pedal', lambda u, v: np.stack([np.full(u.shape, sg * .05268), (v - .5) * h, -sg * (u - .5) * w], -1), 1, 1, lambda p: p * [1.0, 0, 0]))
    return cat(out)


def g_bash_plate():
    """Chain guide on the BB: back plate that carries the skid plate below the ring and the guides."""
    q = lambda r, d: (r * math.cos(math.radians(d)), r * math.sin(math.radians(d)))
    back = U2(circ2((0, 0), .0335), (cap2((0, 0), q(.0790, -40), .0170, .0100), .014), (cap2((0, 0), q(.0790, -84), .0170, .0100), .014), (cap2((0, 0), q(.0780, 46), .0125, .0080), .012), (cap2((0, 0), q(.0800, -121), .0130, .0085), .012))
    return back


@cached
def g_guide():
    """Back plate and skid plate; the skid plate is hollowed between its three bolts."""
    q = lambda r, d: (r * math.cos(math.radians(d)), r * math.sin(math.radians(d)))
    pl = plate(outline(g_bash_plate(), (-.1, -.1), (.1, .1), tol=.0006), [circle(.0245, 18)], .0470, .0502, 0)
    arcp = [q(.0762, d) for d in range(-98, -7, 9)] + [q(.0800, -5), q(.0850, -7)] + [q(.0872, d) for d in range(-12, -100, -8)] + [q(.0850, -102)]
    slots = [[q(.0795, d) for d in np.linspace(a, a + 14, 3)] + [q(.0842, d) for d in np.linspace(a + 14, a, 3)] for a in (-73, -45)]
    return cat([pl, lid(np.array(arcp), [], .0475, .0625, .0014, up=False, angle=30), lid(np.array(arcp), [np.array(s) for s in slots], .0625, .0664, .0012, angle=30)])


def g_chain_guides():
    """Upper guide: a cover with a window and sliders above and below the chain. Lower guide: a toothless roller behind the ring under a cover."""
    seg = chain_path(chain_circles(CAGE_DA)); out = []; fr = lambda c, d: (lambda x, y: c + d * x + np.array([-d[1], d[0]]) * y)
    a, b = seg[-1][1]; d = (b - a) / np.linalg.norm(b - a); o = fr(b - d * .012, d); L = .0150                                      # where the chain comes down to the ring
    face = [o(*q) for q in round_poly([(-L, -.0085), (L * .8, -.0085), (L, -.0020), (L, .0062), (L * .7, .0100), (-L, .0100), (-L - .0030, .0010)], .0035, 2)]; win = [o(*q) for q in round_poly([(-L * .62, -.0030), (L * .55, -.0030), (L * .55, .0034), (-L * .62, .0034)], .0030, 2)]
    out.append(plate(np.array(face), [np.array(win)], ZC + .0050, ZC + .0080, .0010, angle=32))
    for s in (1, -1): out.append(plate(np.array([o(*q) for q in ((-L, s * .0092), (L * .8, s * .0092), (L * .7, s * .0062), (-L * .9, s * .0062))][::s]), [], ZC - .0095, ZC + .0056, 0))
    a, b = seg[1][1]; d = (b - a) / np.linalg.norm(b - a); o = fr(a + d * .036, d); s = 1 if np.linalg.norm(o(0, .01)) > np.linalg.norm(o(0, -.01)) else -1; c = o(0, s * (.0110 + .0044))           # lower run, just behind the ring
    out.append(lathe([(.0060, ZC - .0062), (.0118, ZC - .0060), (.0118, ZC - .0036), (.0104, ZC - .0030), (.0104, ZC + .0030), (.0118, ZC + .0036), (.0118, ZC + .0060), (.0060, ZC + .0062)], 16, (*c, 0), angle=30))
    out.append(plate(outline(U2(cap2(c, .0800 * c / np.linalg.norm(c), .0074, .0066), (cap2(.0800 * c / np.linalg.norm(c), np.array([.0800 * math.cos(math.radians(-99)), .0800 * math.sin(math.radians(-99))]), .0060, .0052), .004)), c - .06, c + .08, tol=.0005), [], ZC + .0066, ZC + .0090, .0008, angle=32))
    return cat(out)


def g_guide_bolts():
    q = lambda r, d: (r * math.cos(math.radians(d)), r * math.sin(math.radians(d)), .0502); seg = chain_path(chain_circles(CAGE_DA)); a, b = seg[1][1]; d = (b - a) / np.linalg.norm(b - a); n = np.array([-d[1], d[0]]); m = a + d * .036; s = 1 if np.linalg.norm(m + n * .01) > np.linalg.norm(m - n * .01) else -1; c = m + n * s * .0154
    a, b = seg[-1][1]; d = (b - a) / np.linalg.norm(b - a); n = np.array([-d[1], d[0]]); top = b - d * .012 + n * .0078
    return cat([bolt(q(.0290, d_), (0, 0, 1), .0040, .0022, segs=8) for d_ in (75, 195, 315)] + [bolt((*q(.0818, d_)[:2], .0660), (0, 0, 1), .0036, .0018, segs=8) for d_ in (-18, -52, -84)] + [bolt((*c, ZC + .0088), (0, 0, 1), .0050, .0016, segs=9, tint='#a5a9ae')])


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
    """Fixed part: hanger, upper knuckle, both links of the parallelogram (the outer one is a broad forged body with a sunk panel), lower knuckle with the clutch and its switch."""
    H = DER_H; lo, hi = A - .08, A + .05; out = [fin(plate(outline(U2(cap2(A, H, .0125, .0092), (circ2(H, .0108), .004)), lo, hi, tol=.0003), [], .0795, .0868, .0010), 'Metal', '#8d9095')]
    out.append(fin(lathe([(.0060, .0862), (.0124, .0862), (.0133, .0872), (.0133, .0900), (.0128, .0904), (.0128, .0912), (.0133, .0916), (.0133, .0946), (.0121, .0962), (.0085, .0962)], 24, (*H, 0), angle=30), 'Ano', ANO))
    def link(a, b, ra, rb, th, col, panel):                                 # body from a to b (3D points of its middle plane)
        a, b, x, y, B, L = link_axes(a, b); f = U2(cap2((0, 0), (L, 0), ra, rb), (circ2((L * .5, 0), (ra + rb) / 2 * .92), .010)); q0, q1 = (-.03, -.03), (L + .03, .03); o = outline(f, q0, q1, tol=.00022)
        if not panel: return [cut_edges(fin(plate(o, [], -th / 2, th / 2, .0008).xf(B, a), 'Ano', '#3a3b3f'), '#77797d', 'Ano', ax=B[:, 2])]
        w = outline(lambda u, v: f(u, v) + .0034, q0, q1, tol=.0002); pins = [fin(bolt(p + B[:, 2] * (th / 2 + .0002), B[:, 2], .0034, .0016, segs=12, tint='#b9bcc0'), 'Metal') for p in (a, b)]
        return [cut_edges(fin(plate(o, [], -th / 2, th / 2, .0018, angle=32).xf(B, a), 'Ano', col), '#d3d6da', 'Ano', ax=B[:, 2]), fin(plate(w, [], th / 2 - .0006, th / 2 + .0006, .0005).xf(B, a), 'Satin', '#17181a'), *pins]
    out += link(*MECH_OUT, .0094, .0104, .0074, '#8d9095', True); out += link((*(H + [.0048, -.0030]), .0808), (*(DG + [.0030, .0060]), .0748), .0076, .0084, .0060, BLK, False)
    out.append(fin(lathe([(.0100, .0655), (.0172, .0655), (.0180, .0664), (.0180, .0800), (.0168, .0822), (.0140, .0828), (.0140, .0850), (.0128, .0864), (.0070, .0864)], 28, (*DG, 0), angle=30), 'Ano', ANO)); out += [fin(lathe([(.0180, z - .0005), (.0185, z), (.0185, z + .0016), (.0180, z + .0021)], 28, (*DG, 0), angle=30), 'Ano', c) for z, c in ((.0690, '#8d9095'), (.0745, '#8d9095'))]
    lever = cut_edges(fin(plate(outline(cap2((0, 0), (.0135, -.0080), .0046, .0032), (-.02, -.03), (.03, .02), tol=.0002), [], .0816, .0850, .0008).move((*(DG + [.0095, -.0095]), 0)), 'Ano', '#8d9095'), '#d3d6da', 'Ano')
    (x0, y0), (x1, _) = BARREL; stop = [fin(lathe([(.0044, -.0040), (.0044, .0030), (.0033, .0036), (.0033, .0052)], 10, (x0, y0, BARREL_Z), (-1, 0, 0), angle=30), 'Ano', ANO), knurled([(.0034, .0050), (.0042, .0054), (.0042, .0106), (.0034, .0112), (.0030, x0 - x1), (.0020, x0 - x1)], 8, .0006, (x0, y0, BARREL_Z), (-1, 0, 0), '#8d9095')]      # adjuster of the cable
    return cat([*out, lever, *stop])

MECH_OUT = (*(DER_H + [-.0080, -.0075]), .0918), (*(DG + [-.0084, .0118]), .0862)       # middle line of the outer link of the parallelogram


def link_axes(a, b):
    """Axes of a link of the parallelogram: along it, across, outwards."""
    a, b = np.array(a), np.array(b); L = np.linalg.norm(b - a); x = (b - a) / L; y = np.cross([0, 0, 1.0], x); y /= np.linalg.norm(y); return a, b, x, y, np.stack([x, y, np.cross(x, y)], 1), L


def d_mech():
    """Name of the gears on the panel of the outer link."""
    a, b, x, y, B, L = link_axes(*MECH_OUT); s = 1 if x[0] > 0 else -1; return sticker('mech', a + x * L * .5 + B[:, 2] * (.0074 / 2 + .0006), x * s, y * s)


def art_post():
    """Back of the seat post: the name along it and the scale for its height, laser grey on matt black."""
    p = Art('post', BLK, .50); P_, H_, u = lettering('BOYNUZ', .0062, .0010, p.H / 2 - .0031, wide=.95, t=.21, slant=.14, gap=.22); p.ink(p.mask(P_, holes=H_), '#6f7073', .55)
    for i in range(9): x = u + .0060 + i * .0022; h = .0034 if i % 4 == 0 else .0020; p.put([np.array([(x, p.H / 2 - h), (x + .00045, p.H / 2 - h), (x + .00045, p.H / 2 + h), (x, p.H / 2 + h)])], '#5f6063', rough=.55)
    return p


def post_print(foot, d, s0, r=.0155):
    """That print on a post that stands on `foot` along d (both in the plane of the bike), from s0 upwards, on the side that looks backwards."""
    w, h = PATCH['post'][:2]; foot, d = np.asarray(foot, float), np.asarray(d, float); n = np.array([-abs(d[1]), abs(d[0]) * (1 if d[0] * d[1] > 0 else -1)]); n = n if abs(n @ d) < 1e-6 else np.array([-d[1], d[0]]); n = n if n[0] < 0 else -n
    def at_(u, v): a = (v - .5) * h / (r + .00016); c = foot + np.multiply.outer(s0 + u * w, d) + np.multiply.outer(np.ones_like(u), n) * ((r + .00016) * np.cos(a))[..., None]; return np.concatenate([c, ((r + .00016) * np.sin(a))[..., None]], -1)
    m = foot + d * s0; f = lambda p: np.c_[p[:, :2] - (m + np.outer((p[:, :2] - m) @ d, d)), p[:, 2]]
    try: return decal('post', at_, 1, 5, f)
    except SystemExit: return decal('post', lambda u, v: at_(u, 1 - v), 1, 5, f)


def art_mech():
    """KIVRAK, the invented maker of the gears, printed on the black panel between the two pivots."""
    p = Art('mech', '#17181a', .40); P_, H_, u = lettering('KIVRAK', .0016, p.W / 2 + .0016, p.H / 2 - .0008, wide=.80, t=.22, slant=.18, gap=.22, align=.5); p.ink(p.mask(P_, holes=H_), CREAM, .45); return p


def g_derailleur_bits():
    """Mounting bolt, bolt of the clutch, the two small limit screws and the clamp of the cable."""
    a, b, x, y, B, L = link_axes(*MECH_OUT); H = DER_H; return cat([bolt((*H, .0956), (0, 0, 1), .0074, .0018, segs=16, tint='#a5a9ae'), bolt((*DG, .0858), (0, 0, 1), .0060, .0014, segs=14, tint='#a5a9ae'), *[bolt((*(H + [.0105, -.0040 - .0050 * i]), .0930), (1, -.15, 0), .0019, .0022, segs=8, tint='#b9bcc0') for i in (0, 1)]])


def jockey(c):
    """Pulley of the cage with 12 teeth, drilled, with a sealed bearing in the middle, around c."""
    w = [circle(.0036, 9, (.0132 * math.cos(q), .0132 * math.sin(q))) for q in np.arange(6) * math.pi / 3]; g = plate(teeth(N_JOCKEY, .0014, .22, .0034), w, ZC - .0014, ZC + .0014, .0003, angle=25).tint('#26272a')
    return cat([on_finish(g, 'Satin'), on_finish(lathe([(.0074, ZC - .0045), (.0074, ZC + .0045)], 16).tint('#8d9095'), 'Brushed')]).move((*c, 0))


def g_cage():
    """Short cage at the solved rest angle: two drilled plates with bright cut edges and the pulley bolts."""
    G, Tp = DG, DT_; lo, hi = np.minimum(G, Tp) - .03, np.maximum(G, Tp) + .03; d = (Tp - G) / CAGE_L; s_ = np.array([-d[1], d[0]]); mid = (G + Tp) / 2; out = []
    f2 = U2(cap2(G, Tp, .0104, .0084), (circ2(G, .0128), .006), (circ2(Tp, .0104), .006)); wn = [outline(cap2(mid + d * a, mid + d * b, ra, rb), lo, hi, tol=.0002) for a, b, ra, rb in ((-.0110, -.0010, .0060, .0056), (.0110, .0150, .0050, .0046))]; o = outline(f2, lo, hi, tol=.0002)
    for z0, z1, c, e in ((ZC - .0066, ZC - .0044, '#3c3d41', '#77797d'), (ZC + .0044, ZC + .0066, ANO, '#b9bcc0')): out.append(cut_edges(fin(lid(o, wn, z0, z1, .0006, back=True, angle=25), 'Ano', c), e, 'Ano'))
    pin = plate(outline(cap2(mid + s_ * .0104 - d * .004, mid + s_ * .0104 + d * .004, .0020, .0020), lo, hi, tol=.0003), [], ZC - .0050, ZC + .0050, 0); out.append(fin(pin, 'Satin', '#2b2c2f'))
    out += [fin(bolt((*c, ZC + .0062), (0, 0, 1), .0054, .0014, segs=14, tint='#b9bcc0'), 'Metal') for c in (Tp,)]; return cat(out)


# ======================================================================================================================
# Saddle
# ======================================================================================================================
SAD_X0, SAD_X1 = -.2640, -.0380                      # what the patch 'saddle' covers


SAD = [  # x, top y, half width, height of the skirt (scale of SEC). At full travel the tyre passes 3 mm below the tail
    (-.2626, .5226, .0290, .34), (-.2618, .5250, .0440, .50), (-.2582, .5274, .0580, .66), (-.2510, .5282, .0660, .76), (-.2398, .5264, .0696, .82), (-.2270, .5236, .0690, .84), (-.2150, .5212, .0648, .84), (-.1950, .5186, .0550, .82), (-.1720, .5170, .0430, .79), (-.1480, .5168, .0325, .76), (-.1220, .5176, .0252, .73), (-.0950, .5184, .0212, .70), (-.0700, .5178, .0192, .66), (-.0540, .5156, .0168, .60), (-.0445, .5126, .0128, .50), (-.0400, .5092, .0074, .36)]
SEC = [(0, 0), (.13, 0), (.28, -.0004), (.46, -.0014), (.64, -.0036), (.79, -.0070), (.90, -.0118), (.965, -.0168), (1.0, -.0222), (1.0, -.0262), (.95, -.0285), (.60, -.0262), (0, -.0245)]


def g_saddle_base():
    """Under the saddle: two long ribs of the shell, a web between them and the moulded sockets that hold the rails at nose and tail."""
    y = lambda x: float(np.interp(x, [-.245, -.235, -.220, -.200, -.170, -.140, -.110, -.080], [.5075, .5047, .5012, .4986, .4970, .4977, .4995, .5004])); out = []; X = [-.2400, -.2280, -.2140, -.1960, -.1700, -.1400, -.1130, -.0900]
    for sg in (1, -1):
        out.append(sweep(np.array([(x, y(x) - .0006, sg * float(np.interp(x, [-.24, -.17, -.09], [.0185, .0125, .0075]))) for x in X]), np.stack([np.full(8, .0010), np.interp(np.arange(8), [0, 1, 6, 7], [.0004, .0026, .0026, .0004])], 1), 4, angle=30))
        out.append(lathe([(.0036, -.0075), (.0056, -.0070), (.0062, -.0050), (.0080, .0085), (.0074, .0098), (0, .0104)], 12, (-.2440, .5058, sg * .0318), np.array([-.0135, .0112, sg * .0046]) / .0181, angle=35))
    out += [boxg((.0016, .0050, w), (x, y(x) - .0006, 0), None, .0004) for x, w in ((-.2220, .0330), (-.1960, .0290))]; out.append(boxg((.0230, .0105, .0235), (-.0690, .5025, 0), None, .0026)); return cat([g.tint('#26272a') for g in out])


def g_saddle():
    """The saddle: cover and shell, ribs and sockets under it."""
    return cat([g_saddle_shell(), g_saddle_base()])


@cached
def g_saddle_shell():
    """Shell and padding in one. The cover carries the patch 'saddle': u along the bike, v across, measured on the surface."""
    st = catm(SAD, 2); st = st[thin(np.c_[st[:, :3], st[:, 1] - .03 * st[:, 3], st[:, 2], st[:, 0]], .00022)]; rows, vs = [], []; top = 10                              # points 0 to `top` of SEC are cover, the rest is the base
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
    """Thin coloured line round the tail of the saddle (no bike wears it at the moment: the saddles are plain black)."""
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


def sticker(name, m, X_, Y_, k=1.0, box=(0, 0, 1, 1)):
    """Flat piece `box` (u0, v0, u1, v1) of a patch, k times its size, its middle at m, text along X_, up along Y_."""
    if ATLAS.get(name, ATLAS['fin_Black']) == ATLAS['fin_Black']: return Geo(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3, 3)), np.zeros((0, 3, 2)), np.zeros((0, 3)))                 # this file has no such picture
    w, h = PATCH[name][:2]; X_, Y_ = np.asarray(X_, float), np.asarray(Y_, float); a, b = (box[2] - box[0]) * w * k / 2, (box[3] - box[1]) * h * k / 2; m = np.asarray(m, float); n = np.cross(X_, Y_)
    V = np.array([m - X_ * a - Y_ * b, m + X_ * a - Y_ * b, m + X_ * a + Y_ * b, m - X_ * a + Y_ * b]) + n / np.linalg.norm(n) * .0002; q = atlas_uv(name, np.array([box[0], box[2], box[2], box[0]]), np.array([box[1], box[1], box[3], box[3]]))
    return Geo(V, [(0, 1, 2), (0, 2, 3)], None, np.array([q[[0, 1, 2]], q[[0, 2, 3]]])).normals().tint((1, 1, 1))


def caliper_all():
    """ZAPT: four-piston caliper of two bolted halves with an open window for the pads and their cooling fins. Local: X tangential, Y outwards from the hub, Z axial, rotor plane z = 0. Returns the black body and everything with a colour of its own."""
    o = round_poly([(-.0262, -.0142), (.0262, -.0142), (.0324, -.0068), (.0324, .0058), (.0262, .0180), (.0158, .0180), (.0128, .0126), (-.0128, .0126), (-.0158, .0180), (-.0262, .0180), (-.0324, .0058), (-.0324, -.0068)], [.004, .004, .005, .005, .004, .003, .002, .002, .003, .004, .005, .005], 3); i_ = outline(lambda x, y: poly2(o)(x, y) + .0030, (-.04, -.03), (.04, .03), tol=.00022)
    A_ = lambda g: cut_edges(fin(g, 'Ano', ANO), '#8d9095', 'Metal'); body, bits = [], []
    for s in (-1, 1):
        z = lambda a, b: sorted((s * a, s * b)); body += [lid(o, (), *z(.0021, .0118), .0014, up=s > 0, back=True), lid(i_, (), *z(.0100, .0146), .0016, up=s > 0)]
        bits += [fin(lathe([(.0084, .0142), (.0084, .0156), (.0076, .0164), (.0052, .0164), (.0046, .0156), (0, .0156)] if s < 0 else [(.0084, .0142), (.0082, .0156), (.0070, .0164), (0, .0164)], 18, (x, -.0042, 0), (0, 0, s), angle=30), 'Ano', '#9a9da2') for x in (-.0112, .0112)]
        bits += [fin(lathe([(.0013, .0157 if s < 0 else .0165), (0, .0157 if s < 0 else .0165)], 6, (x + a * .0030, -.0042, 0), (0, 0, s)), 'Black', '#0c0c0d') for x in (-.0112, .0112) for a in (-1, 1)]          # holes for the key of the piston caps
        bits.append(sticker('zapt', (0, .0061, s * .0146), (s, 0, 0), (0, 1, 0), .60, (.06, .22, .985, .78)))
        bits += [fin(bolt((x, .0052, s * .0144), (0, 0, s), .0031, .0016, segs=12), 'Metal', '#a5a9ae') for x in (-.0236, .0236)]
    body += [boxg((.0092, .0062, .0052), (x, .0144, 0)) for x in (-.0208, .0208)]
    for sg in (-1, 1):                                                      # ears of the post mount, flat towards the disc
        e = plate(outline(cap2((sg * .0270, -.0062), (sg * .0365, -.0065), .0070, .0082), (-.06, -.03), (.06, .03), tol=.0003), [], -.0034, .0075, .0012).xf(CAL_TAN); e.V[:, 2] = np.minimum(e.V[:, 2], -.0022); body.append(e)
    bits += [fin(lathe([(.0056, .0180), (.0060, .0188), (.0060, .0236), (.0052, .0244), (0, .0244)], 18, (.0205, 0, -.0078), (0, 1, 0), angle=30), 'Ano', '#5f6166'), fin(lathe([(.0066, .0196), (.0066, .0204)], 18, (.0205, 0, -.0078), (0, 1, 0), angle=30), 'Metal', '#b08d57'), fin(lathe([(.0066, .0204), (.0060, .0204)], 18, (.0205, 0, -.0078), (0, 1, 0), angle=30), 'Metal', '#b08d57')]      # banjo on its copper ring
    bits.append(fin(lathe([(.0030, .0176), (.0030, .0200), (.0020, .0204), (.0020, .0226), (.0026, .0230), (.0026, .0244), (.0016, .0250), (0, .0250)], 10, (-.0208, 0, .0052), (0, 1, 0), angle=35), 'Metal', '#c4c7cb'))                      # bleed nipple
    g = cat([fin(q, 'Ano', ANO) for q in body]); n, _ = face_normals(g.V, g.F); k = np.abs(n[:, 2]); m = (k > .30) & (k < .97) & (np.abs(g.V[g.F][..., 2]).min(1) > .0085); a = lambda q: Geo(g.V.copy(), g.F[q], g.N[q], g.UV[q], g.C)
    b = a(m); b.UV = None; pads = [fin(plate([(-.0100, .0100), (.0100, .0100), (.0100, .0165), (.0080, .0198), (-.0080, .0198), (-.0100, .0165)], [circle(.0022, 8, (0, .0172))], zz - .0005, zz + .0005, 0), 'Metal', '#a5a9ae') for zz in (-.0066, .0066)] + [fin(boxg((.0180, .0090, .0014), (0, .0145, zz)), 'Metal', '#6a6458') for zz in (-.0040, .0040)]
    fins = [fin(plate(round_poly([(-.0088, -.0034), (.0088, -.0034), (.0098, .0014), (.0080, .0034), (-.0080, .0034), (-.0098, .0014)], .0012, 1), [], y, y + .0008, .0002).xf(np.array([[1, 0, 0], [0, 0, 1], [0, 1.0, 0]]), (0, 0, sg * .0062)), 'Ano', '#a9acb1') for sg in (-1, 1) for y in (.0202, .0220, .0238)] + [fin(boxg((.0100, .0052, .0020), (0, .0218, sg * .0062)), 'Ano', '#8d9095') for sg in (-1, 1)]      # cooling fins of the pads
    pin = fin(lathe([(.0013, -.0128), (.0013, .0128)], 8, (0, .0172, 0), (0, 0, 1)), 'Metal', '#b9bcc0'); return a(~m), cat([fin(b, 'Ano', '#a5a8ad'), *bits, *pads, *fins, pin, *[bolt((x, .0073, -.0065), (0, 1, 0), .0046, .0036, segs=14, tint='#b9bcc0') for x in (-.0365, .0365)], bolt((.0205, .0242, -.0078), (0, 1, 0), .0038, .0014, segs=12, tint='#b9bcc0')])
def g_caliper(): return caliper_all()[0]


def g_caliper_fins(): return caliper_all()[1]


def crank_z(x): return .0722 + .0086 * np.asarray(x, float) / .165          # middle of the arm: it leans outwards


def fitting(p, d): return lathe([(0, -.0010), (.0045, -.0010), (.0045, .0055), (.0036, .0066), (.0036, .0105), (.0029, .0118), (0, .0119)], 8, p, d)       # hose end on a caliper


def cal_xf(c, r, th, z):
    """Caliper frame -> bike: centre r from hub c at angle th."""
    e = np.array([math.cos(th), math.sin(th)]); return np.array([[e[1], e[0], 0], [-e[0], e[1], 0], [0, 0, 1.0]]), (c[0] + r * e[0], c[1] + r * e[1], z)


# A frame with its own swing lines ends the hose at CAL_IN (caliper space, coming along +x). The caliper stands on g_brake_bracket() with g_bracket_bolts(), or on feet of the frame at x +-.0365
CAL_IN = (.0255, .0215, -.0078)
CAL_R = cal_xf(A, .0860, math.radians(72), -.0630)
_fd = SF * math.cos(math.radians(124)) + SU * math.sin(math.radians(124)); CAL_F = cal_xf(FA, .0860 + ROT_F - .0999, math.atan2(_fd[1], _fd[0]), -.0405)


HOSE_BEND = {'hose0': ((-.031, .698, .134), (-.031, .698, .134)), 'hose1': ((-.034, .680, .070), (-.033, .677, .055))}      # fork space, for a port on the right / left side of the frame


def hose_bend(h, port):
    """Third control point of a hose that ends in the frame at `port` (bike space): with it the hose runs behind the right stanchion and clears crown, bar and stem by 5 mm or more."""
    w, t, z = HOSE_BEND[h][0 if port[2] > 0 else 1]; return Q(t, w, z)


def hose_start(h):
    """First two control points: rear brake hose at the fitting of the right lever, shift cable at the barrel adjuster."""
    if h == 'hose0': M3, o = lever_xf(); a = o + M3 @ np.array([-.0535, LEVER_LID[1], 0]); return [a, a - M3[:, 0] * .051]
    M3, p, s = shifter_box(); L, k = SHIFT_TAIL; k = math.radians(k); d = -M3[:, 0] * math.cos(k) - M3[:, 1] * math.sin(k); a = p + M3 @ np.array([.004, .003, s * .0250]) + d * (L - .0050); return [a, a + d * .053]


@cached
def g_front_mount():
    """Post mount on the left lower: two posts under the ears of the caliper, tied to the leg by a web."""
    M3, o = CAL_F; c = lambda x, y, z=-.0066: to_fork(M3 @ np.array([x, y, z]) + o); a1, a0, b1, b0 = c(.0365, -.0036), c(.0365, -.0200), c(-.0365, -.0036), c(-.0365, -.0200)
    L = lambda t, w=STW - .004, z=-STZ + .0060: np.array([w, t, z]); ta, tb = a1[1], b0[1] - .004
    f = union(cyl(a0, a1, .0088, .0080, .0008), (cyl(L(ta - .010), a0, .0125, .0088, .003), .008), (cyl(b0, b1, .0088, .0080, .0008), .002), (cyl(L(tb), b0 + (b1 - b0) * .2, .0125, .0085, .003), .008), (cyl(L(tb), L(ta - .010), .0110, None, .003), .010), (cyl(b0, a0, .0062, .0058, .003), .010))
    lo, hi = np.minimum(np.minimum(a0, b0), L(tb)) - .018, np.maximum(np.maximum(a1, b1), L(ta)) + .018; return fk(sculpt(f, lo, hi, .0013, 420, crease=28))


def hose_heads():
    """What the shared file says about the hoses: their points on the fork; the rig lays them over those of a frame file, so both always fit together."""
    f = lambda p: [[round(float(v), 5) for v in q] for q in p]; return [{'p': f(c[:2]), 'c': f([hose_bend(k, (0, 0, 1)), hose_bend(k, (0, 0, -1))])} if k in HOSE_BEND else {'p': f(c)} for k, (a, b, r, c) in HOSES.items()]


HOSES = {  # cubic Bezier control points: (node of the first two, node of the last two, radius, points in bike space)
    'hose0': ('ForkUpper', 'Frame', .0027, [*hose_start('hose0'), hose_bend('hose0', (0, 0, 1)), (.4640, .5190, .0330)]),
    'hose1': ('ForkUpper', 'Frame', .0024, [*hose_start('hose1'), hose_bend('hose1', (0, 0, 1)), (.4560, .5080, .0330)]),
    'hose2': ('ForkUpper', 'ForkUpper', .0027, [(hose_start('hose0')[0] * [1, 1, -1]), ((hose_start('hose0')[0] * .29 + hose_start('hose0')[1] * .71) * [1, 1, -1]), Q(.6500, .0640, -.1160), Q(.5710, .0400, -.1090)]),
    'hose3': ('ForkUpper', 'ForkLower', .0027, [Q(.5710, .0400, -.1090), Q(.4900, .0330, -.1190), leg_pt(.3900, 128, .0130), leg_pt(.3050, 142)]),
}


def bez(c, n): c = [np.asarray(q, float) for q in c]; t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t * t * c[2] + t ** 3 * c[3]


def g_hoses(): return cat([sweep(bez(c, 14), r, 5, caps=False, angle=100) for _, _, r, c in HOSES.values()])


def g_lower_hose():
    """Front brake hose down the back of the left lower, held by two bolted clips; from there one soft bend leads it into its fitting on the caliper."""
    M3, o = CAL_F; d = M3 @ np.array([.67, .74, 0]); p = M3 @ np.array([.0205, .0215, -.0078]) + o + d * .0050; e, k = to_fork(p + d * .0104), np.array([SF @ d[:2], SU @ d[:2], 0]); up = lambda a, z: Q(*(lambda q: (q[1], q[0], z))(e + k * a))
    c = catm([leg_pt(.3050, 142), leg_pt(.2700, 146), leg_pt(.2350, 153), Q(.1980, .0008, -.0752), Q(.1660, -.0012, -.0592), up(.0200, -.0504), up(.0070, -.0484), up(0, e[2])], 3); clip = []
    for t, a in ((.2900, 144), (.2380, 152)):
        q = leg_pt(t, a, .0022); n = leg_pt(t, a, .0100) - q; n /= np.linalg.norm(n); B = np.stack([np.cross([SU[0], SU[1], 0], n), [SU[0], SU[1], 0], n], 1); clip += [boxg((.0165, .0090, .0072), q, B, .0016).tint('#18191b'), fin(bolt(q + B[:, 0] * .0052 + n * .0034, n, .0024, .0012, segs=6, sock=False), 'Metal', '#a5a9ae')]
    return cat([sweep(c[thin(c, .0002)], .0027, 6, caps=False, angle=100).tint('#18191b'), fitting(p, d).tint('#4a4c51'), *clip])


BARREL = DER_H + np.array([-.0100, -.0215]), DER_H + np.array([-.0230, -.0215])      # the adjuster of the shift cable on the back of the gears: from the body to its open end


def shift_loop(r=.0180, z=.0990, n=7, a0=90):
    """The last bend of every shift cable: from above the gears back and round into the barrel, points of one circle that ends in the axis of the barrel. a0: where on the circle it begins, 90 on top, 180 behind."""
    e = BARREL[1]; a = np.radians(np.linspace(a0, 262, n)); q = np.linspace(0, 1, n); q = q * q * (3 - 2 * q); return [*[(e[0] - .0010 + r * math.cos(i), e[1] + r + r * math.sin(i), z + (BARREL_Z - z) * k) for i, k in zip(a, q)], (e[0] + .0020, e[1], BARREL_Z)]


BARREL_Z = .0918


def port_oval(p, n, along, k=1.0):
    """Oval port of rubber where a line goes into a tube: a low rim with a soft edge, longer along the line; p on the skin, n out of it."""
    n = np.asarray(n, float) / np.linalg.norm(n); t = np.asarray(along, float); t = t - n * (t @ n); t /= np.linalg.norm(t); g = lathe([(1.0, -.0030), (1.0, .0003), (.90, .0013), (.72, .0014), (.50, .0004), (0, .0006)], 11, angle=40); g.xf(np.diag([.0112 * k, .0060 * k, 1.0])); return g.xf(np.stack([t, np.cross(n, t), n], 1), p)


def line_clip(p, n, along, r=.0027):
    """Clip that holds a line on a tube: a small saddle over it with a bolt beside it; p on the skin below the line."""
    n = np.asarray(n, float) / np.linalg.norm(n); t = np.asarray(along, float); t = t - n * (t @ n); t /= np.linalg.norm(t); b = np.cross(n, t); return cat([boxg((.0074, .0094, 2 * r + .0022), np.asarray(p, float) + n * (r + .0002), np.stack([t, b, n], 1), .0014), boxg((.0070, .0070, .0026), np.asarray(p, float) + n * .0009 + b * .0066, np.stack([t, b, n], 1), .0008)])


def rear_line(deg, crown, lands, clip, port, r=.0027):
    """Rear brake hose, the same way on every frame: out of a fitting on the caliper that points deg above the horizon, in one bend down to the crown of the stay, along it under a clip and through an oval port into it. crown(x) -> point on the middle of the upper edge of the left stay, normal; lands, clip, port: x of the places."""
    M3, o = CAL_R; o = np.asarray(o, float); a = math.radians(deg); d = np.array([math.cos(a), math.sin(a), 0]); p = M3 @ np.array([.0205, .0215, -.0078]) + o + d * .0050; e = p + d * .0104; on = lambda x, h: (lambda c, n: c + n * h)(*crown(x)); L = on(lands, r + .0002); t = on(lands + .004, r + .0002) - on(lands - .004, r + .0002); t /= np.linalg.norm(t); w = np.linalg.norm(L - e)
    u = np.linspace(0, 1, 7)[1:-1, None]; h = .42 * w; B_ = (1 - u) ** 3 * e + 3 * (1 - u) ** 2 * u * (e + d * h) + 3 * (1 - u) * u * u * (L - t * h) + u ** 3 * L; q = np.vstack([p + d * .0070, e, B_, L, on((lands * .4 + clip * .6), r), on(clip, r), on(clip * .55 + port * .45, r - .0001), on(port - .0040, r * .60), on(port + .0040, -.0012), on(port + .0130, -.0062)]); c = catm(q, 2); c = c[thin(c, .0002)]
    k, n = crown(port); k2 = crown(port + .003)[0] - crown(port - .003)[0]; kc, nc = crown(clip); kt = crown(clip + .003)[0] - crown(clip - .003)[0]
    return cat([sweep(c, r, 6, caps=False, angle=100).tint('#18191b'), port_oval(k - n * .0002, n, k2).tint('#1f2022'), line_clip(kc, nc, kt, r).tint('#26272a'), fitting(p, d).tint('#4a4c51')])


def g_crown_clip(): return fk(boxg((.0120, .0130, .0110), (.0400, .5710, -.1080), None, .0018))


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
    a, b = sh[thin(sh, .00025)], br[thin(br, .00025)]; return cat([sweep(a, .0024, 5, angle=100), port(sh, f_swing_side(True)), sweep(b, .0027, 5, caps=False, angle=100), port(br, f_swing_side(False)), fitting(cal(*CAL_IN), M3 @ np.array([1.0, 0, 0])), fer])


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


def thick(pts, t, closed=False):
    """Polyline with mitred corners -> outline(s). closed: returns (outer, inner)."""
    p = np.asarray(pts, float); n = len(p); d = np.diff(np.r_[p, p[:1]] if closed else p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); m = np.stack([-d[:, 1], d[:, 0]], 1); L, R_ = [], []
    for i in range(n):
        a, b = (m[i - 1], m[i % len(m)]) if closed or 0 < i < n - 1 else ((m[0], m[0]) if i == 0 else (m[-1], m[-1])); q = a + b; q = q / max(q @ q / 2, .35) ; L.append(p[i] + q * t / 2); R_.append(p[i] - q * t / 2)
    return (np.array(L), np.array(R_)) if closed else [np.array(L + R_[::-1])]


def glyph(ch, w, t, c):
    """(polygons, holes, width) of one letter of height 1: w width, t stroke, c cut corner."""
    h, v = t / 2, t * .46; L, R_, B_, T_, M_ = h, w - h, v, 1 - v, .5; P_, H_ = [], []; mid = w / 2
    def s(*p, th=t): P_.extend(thick(p, th))
    def dg(a, b, th=None):                                                 # diagonal cut level at foot and top
        k = (th or t * .96) * math.hypot(1, (b[0] - a[0]) / (b[1] - a[1])) / 2; P_.append(np.array([(a[0] - k, a[1]), (a[0] + k, a[1]), (b[0] + k, b[1]), (b[0] - k, b[1])]))
    def loop(x0, y0, x1, y1, cs):                                          # ring with cut corners; cs: lower left, lower right, upper right, upper left
        q = [(x0 + cs[0], y0), (x1 - cs[1], y0), (x1, y0 + cs[1]), (x1, y1 - cs[2]), (x1 - cs[2], y1), (x0 + cs[3], y1), (x0, y1 - cs[3]), (x0, y0 + cs[0])]; q = [a for i, a in enumerate(q) if i == 0 or np.hypot(a[0] - q[i - 1][0], a[1] - q[i - 1][1]) > 1e-6]
        if np.hypot(q[0][0] - q[-1][0], q[0][1] - q[-1][1]) < 1e-6: q.pop()
        a, b = thick(q, t * .96, True); o, i = (a, b) if np.ptp(a[:, 0]) > np.ptp(b[:, 0]) else (b, a); P_.append(o); H_.append(i)
    base = {'İ': 'I', 'Ş': 'S', 'Ç': 'C', 'Ö': 'O', 'Ü': 'U', 'Ğ': 'G'}.get(ch, ch)
    if base == 'I': w = t; s((h, 0), (h, 1))
    elif base == 'T': s((0, T_), (w, T_)); s((mid, 0), (mid, 1))
    elif base == 'H': s((L, 0), (L, 1)); s((R_, 0), (R_, 1)); s((L, M_), (R_, M_))
    elif base == 'L': s((L, 1), (L, B_), (w, B_))
    elif base == 'E': s((w, T_), (L, T_), (L, B_), (w, B_)); s((L, M_), (w * .92, M_))
    elif base == 'F': s((w, T_), (L, T_), (L, 0)); s((L, M_), (w * .90, M_))
    elif base == 'K': s((L, 0), (L, 1)); dg((L + t * .55, .36), (w - t * .66, 1)); dg((w - t * .62, 0), (L + t * 1.15, .60))
    elif base == 'A': dg((t * .56, 0), (mid - t * .10, 1)); dg((w - t * .56, 0), (mid + t * .10, 1)); s((w * .24, .26), (w * .76, .26))
    elif base == 'V': dg((mid - t * .10, 0), (t * .56, 1)); dg((mid + t * .10, 0), (w - t * .56, 1))
    elif base == 'Y': dg((mid, .36), (t * .60, 1)); dg((mid, .36), (w - t * .60, 1)); s((mid, 0), (mid, .52))
    elif base == 'N': s((L, 0), (L, 1)); s((R_, 0), (R_, 1)); dg((R_ - t * .05, 0), (L + t * .05, 1))
    elif base == 'M': s((L, 0), (L, 1)); s((R_, 0), (R_, 1)); dg((mid, .22), (L + t * .10, 1)); dg((mid, .22), (R_ - t * .10, 1))
    elif base == 'm': w = w * 1.15; R_ = w - h; s((L, 0), (L, .74)); s((L, .74 - v), (R_ - c * .6, .74 - v), (R_, .74 - v - c * .6), (R_, 0)); s((w / 2, 0), (w / 2, .74 - v))
    elif base == 'X': dg((t * .6, 0), (w - t * .6, 1)); dg((w - t * .6, 0), (t * .6, 1))
    elif base == 'Z': s((0, T_), (w, T_)); s((0, B_), (w, B_)); dg((t * .74, t * .5), (w - t * .74, 1 - t * .5))
    elif base in 'O0': loop(L, B_, R_, T_, (c,) * 4)
    elif base == 'D': loop(L, B_, R_, T_, (0, c * 1.3, c * 1.3, 0))
    elif base == 'P': s((L, 0), (L, 1)); loop(L, .40, R_, T_, (0, c, c, 0))
    elif base == 'R': s((L, 0), (L, 1)); loop(L, .42, R_, T_, (0, c, c, 0)); dg((w - t * .60, 0), (w * .46, .44))
    elif base == 'B': loop(L, B_, R_, .52, (0, c, c, 0)); loop(L, .52, R_ - t * .12, T_, (0, c, c, 0))
    elif base == 'U': s((L, 1), (L, B_ + c), (L + c, B_), (R_ - c, B_), (R_, B_ + c), (R_, 1))
    elif base == 'C': s((w, T_), (L + c, T_), (L, T_ - c), (L, B_ + c), (L + c, B_), (w, B_))
    elif base == 'G': s((w, T_), (L + c, T_), (L, T_ - c), (L, B_ + c), (L + c, B_), (R_, B_), (R_, .50), (w * .50, .50))
    elif base == 'S': s((w * .97, T_), (L + c, T_), (L, T_ - c), (L, M_ + c), (L + c, M_), (R_ - c, M_), (R_, M_ - c), (R_, B_ + c), (R_ - c, B_), (w * .03, B_))
    elif base == '1': s((0, .80), (w * .34, T_), (w * .34 + h, T_)); s((w * .34 + h, 0), (w * .34 + h, 1)); w = w * .34 + t
    elif base == '2': s((0, T_), (R_ - c, T_), (R_, T_ - c), (R_, M_ + c), (R_ - c, M_), (L + c, M_), (L, M_ - c), (L, B_), (w, B_))
    elif base == '3': s((0, T_), (R_ - c, T_), (R_, T_ - c), (R_, B_ + c), (R_ - c, B_), (0, B_)); s((w * .22, M_), (R_, M_))
    elif base == '4': s((L, 1), (L, .34), (w, .34)); s((R_ - t * .22, 0), (R_ - t * .22, .72))
    elif base == '5': s((w * .97, T_), (L, T_), (L, .54), (R_ - c, .54), (R_, .54 - c), (R_, B_ + c), (R_ - c, B_), (0, B_))
    elif base == '6': loop(L, B_, R_, .54, (c,) * 4); s((w * .94, T_), (L + c, T_), (L, T_ - c), (L, .30))
    elif base == '7': s((0, T_), (w, T_)); dg((w * .34, 0), (w - t * .66, 1 - t * .5))
    elif base == '8': loop(L, B_, R_, .52, (c,) * 4); loop(L + t * .06, .52, R_ - t * .06, T_, (c,) * 4)
    elif base == '9': loop(L, .46, R_, T_, (c,) * 4); s((w * .06, B_), (R_ - c, B_), (R_, B_ + c), (R_, .70))
    elif base == '.': w = t; P_.append(np.array([(0, 0), (t, 0), (t, t), (0, t)]))
    elif base == '-': w = w * .62; s((0, M_), (w, M_))
    elif base == '×': w = w * .72; dg((t * .6, .14), (w - t * .6, .72)); dg((w - t * .6, .14), (t * .6, .72))
    elif base == '>': w = w * .70; dg((t * .5, .06), (w - t * .5, .50)); dg((w - t * .5, .50), (t * .5, .94))
    elif base == ' ': w = w * .55
    else: raise SystemExit(f'no letter {ch!r}')
    if ch == 'İ': P_.append(np.array([(0, 1.14), (t, 1.14), (t, 1.14 + t * .9), (0, 1.14 + t * .9)]))
    elif ch in 'ÖÜ': P_.extend(np.array([(x, 1.12), (x + t, 1.12), (x + t, 1.12 + t * .85), (x, 1.12 + t * .85)]) for x in (w * .5 - t * 1.35, w * .5 + t * .35))
    elif ch in 'ŞÇ': P_.append(np.array([(mid - t * .30, -.05), (mid + t * .60, -.05), (mid + t * .15, -.27), (mid - t * .65, -.27)]))
    return P_, H_, w


def lettering(text, h, x=0.0, y=0.0, wide=.62, t=.19, cut_=.13, gap=.13, slant=0.0, align=0.0):
    """Text of height h with its foot at y -> (polygons, holes, width) in metres. wide, t, cut_, gap: letter width, stroke, cut corner and distance in heights; slant: shift in x per y;
    align: 0 = begins at x, .5 = centred on x, 1 = ends there."""
    P_, H_, u = [], [], 0.0
    for i, ch in enumerate(text):
        a, b, w = glyph(ch, wide * (1.22 if ch in 'M' else 1.0), t, cut_); f = lambda q: np.c_[(q[:, 0] + u + slant * q[:, 1]) * h, q[:, 1] * h]; P_ += [f(q) for q in a]; H_ += [f(q) for q in b]; u += w + gap
    u = (u - gap) * h; o = np.array([x - align * u, y]); return [q + o for q in P_], [q + o for q in H_], u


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


def save_steps(M, path, q, mid=0):
    """A picture of numbers (normals, roughness) in steps of q / 255: nobody sees them, and the file is a quarter smaller. mid: a value that stays as it is."""
    return save_mask((np.round((np.round(np.clip(M, 0, 1) * 255) - mid) / q) * q + mid) / 255, path)


def save_mask(M, path):
    from PIL import Image
    Image.fromarray(np.round(np.clip(M, 0, 1) * 255).astype(np.uint8)).save(path, lossless=True, quality=100, method=6); return path


# ---- fork, rims, tyres, small decals -----------------------------------------------------------------------------------
LEG_ROWS = [(-.0385, 0, .0170), (-.0230, 0, .0188), *[(t, 0, r) for t, r in LEG[2:-1]], (.3480, 0, .0249)]
FORK_STRIPS = [Strip('leg', [(t, w, sd * STZ, q, q) for t, w, q in LEG_ROWS], sd, True) for sd in (1, -1)]


MARK_Y = -.0074                                       # the mark on the legs, from the outermost line of the leg round towards the front
def fork_paint(gs, size=1024):
    """Lowers: plain legs with one calm mark on the outside, as on a race fork: model and size (YAY 203) in colour 2 (accent) and the maker (KARGI) under it in colour 3 (lettering), standing upright across the leg, a hand's turn towards the front, so that all of it is seen from beside and from half in front; the ring above it (g_bands) in colour 1. Works in a frame with x = up the leg, y = backwards
    from its axis."""
    st = FORK_STRIPS; loc = []; tags = []; tris = [[], []]; fa, fl = tube(arch_ctrl(), lat=(1, 0, 0), n=10), f_leg()
    for g in gs:
        q = g.V - [S0[0], S0[1], 0]; l = Geo(np.stack([q[:, 0] * SU[0] + q[:, 1] * SU[1], STW - (q[:, 0] * SF[0] + q[:, 1] * SF[1]), q[:, 2]], 1), g.F); c = l.V[l.F].mean(1); d = np.stack([np.where(c[:, 2] * a.side > 0, a.dist(c), 9) for a in st], 1)
        p = np.c_[STW - c[:, 1], c[:, 0], np.abs(c[:, 2])]; leg = chunked(fl, p) < chunked(fa, p)
        t = np.where(leg & (d.min(1) < .0048) & (c[:, 0] > .004) & (c[:, 0] < .345), d.argmin(1), -1); ring_ = (c[:, 0] > BAND[0] - 1e-5) & (c[:, 0] < BAND[1] + 1e-5) & (np.hypot(c[:, 1], np.abs(c[:, 2]) - STZ) > np.interp(c[:, 0], *zip(*LEG)) * math.cos(math.pi / 22) + .00022); t[ring_] = -2; loc.append(l); tags.append(t)
    for i in (0, 1): a = np.concatenate([st[i].uv(l.V[l.F][t == i], None) for l, t in zip(loc, tags) if (t == i).any()], 1); tris[i] = [a[0], np.clip(a[1], -.0535, .0535)]
    D, pos = pack(st, tris, size, plain=32); M = np.zeros((size, size, 3), np.float32); px = 1.5 / D
    for i, a in enumerate(st):
        s0, h0, cx, cy, w, h = pos[i]; S, hh = np.meshgrid(s0 + (np.arange(w) + .5) / D, h0 + (np.arange(h) + .5) / D); m = np.zeros((*S.shape, 3)); put = lambda k, *p, holes=(): over(m, k, raster(p, holes, 2 / px)(S, hh)); sg = 1 if i == 0 else -1
        def text(k, s, h, x, **kw): P_, Q_, u = lettering(s, h, 0, 0, align=.5, **kw); f = lambda q: np.c_[x + q[:, 1], MARK_Y - sg * q[:, 0]]; put(k, *[f(q) for q in P_], holes=[f(q) for q in Q_])      # reads forwards from outside, on either side
        text(2, 'YAY', .0088, .1968, wide=.88, t=.24, gap=.18); text(2, '203', .0060, .1880, wide=1.26, t=.29, gap=.28); text(3, 'KARGI', .0052, .1796, wide=.86, t=.29, gap=.26)
        M[cy:cy + h, cx:cx + w] = m
    for k in range(1, 4): M[size - 32:, k * 32:(k + 1) * 32] = np.eye(3)[k - 1]
    for g, l, t in zip(gs, loc, tags): paint_uv(l, st, D, pos, size, t, 32); g.UV = l.UV
    return gs, M


RIM_V = .09, .91                                      # part of the height of a row that lies on the flat wall of the rim


def rim_mask(w=2048, h=96):
    """The wall of a rim, 11 mm high, in two rows that are a quarter of a turn long: the quarter with the valve in its middle, then any other one; a row begins next to the spokes. Calm, like a real race wheel: colour 1: a long block on either side of the valve and a short one in the
    other quarters; colour 2: the maker's block at the valve; colour 3: a thin ring next to the tyre. A paint hides what it does not want by giving it the colour of the rim."""
    L, H, n = 2 * math.pi * .2923 / 4, RIM_W[1] - RIM_W[0], h // 2; X, Y = np.meshgrid((np.arange(w) + .5) / w * L - L / 2, ((np.arange(n) + .5) / n - RIM_V[0]) / (RIM_V[1] - RIM_V[0]) * H); M = np.zeros((h, w, 3), np.float32); lo, hi, k = .0012, .0082, .55
    put = lambda i, c, p, holes=(): over(M[i * n:(i + 1) * n], c, raster(p, holes, 1.3 * w / L)(X, Y)); block = lambda a, b: [(a, lo), (b, lo), (b + k * (hi - lo), hi), (a + k * (hi - lo), hi)]
    for a, b in ((.0330, .0830), (.0860, .0885), (.0915, .0940)): put(0, 1, [block(a, b), [(-x, y) for x, y in block(a, b)]])
    put(1, 1, [[(-.0130, lo), (.0130, lo), (.0130 + k * .007, hi), (-.0130 + k * .007, hi)]]); P_, Q_, _ = lettering('HALKA', .0036, 0, (lo + hi) / 2 - .0018, wide=1.05, t=.24, gap=.28, slant=.0, cut_=.16, align=.5)
    put(0, 2, [[(-.0185, lo), (.0185, lo), (.0185, hi), (-.0185, hi)]] + Q_, P_)
    for i in (0, 1): put(i, 3, [[(-L, .0089), (L, .0089), (L, .0108), (-L, .0108)]])
    return M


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
    """The name in the pocket of either arm."""
    out = []; m = lambda x: np.array([x, 0, float(crank_z(x)) + .0040 * (1 - .16 * x / .165)]); X_ = m(.14) - m(.04); X_ /= np.linalg.norm(X_); g = sticker('crank', m(.0850), X_, (0, 1, 0)); return cat([g, g.copy().xf(np.diag([-1, 1, -1.0]))])


def d_bar():
    """Marks on the bar left and right of the stem, seen from the saddle."""
    w, h = PATCH['bar'][:2]; g = g_bar(); c = catm(BAR, 12); out = []
    for sg in (1, -1):
        def at(P):
            z = P[:, 2] * sg; m = np.stack([np.interp(z, c[:, 2], c[:, k]) for k in (0, 1)], 1); o = P[:, :2] - m; r = np.interp(np.clip(z, 0, None), [.034, .100, .125], [.0175, .0122, .0111]); a = np.arctan2(o[:, 1], o[:, 0]); d = (math.radians(118) - a + math.pi) % (2 * math.pi) - math.pi
            return sg * (P[:, 2] - sg * .1050) * (1 if sg > 0 else -1) / w + .5, d * r / h + .5, np.c_[o / np.linalg.norm(o, axis=1, keepdims=True), 0 * z]
        out.append(printed('bar', g, at))
    return cat(out)



# ---- the atlas pictures ------------------------------------------------------------------------------------------------
class Art:
    """One patch while it is being drawn. X to the right, Y up, both in metres; c linear colour, r roughness, m metalness, z height in metres."""

    def __init__(s, name, base, rough, metal=0.0):
        x, y, w, h = ATLAS[name]; s.name, (s.W, s.H, _) = name, PATCH[name]; s.X, s.Y = np.meshgrid((np.arange(w) + .5) / w * s.W, (h - np.arange(h) - .5) / h * s.H); s.px = s.W / w
        s.c = np.tile(np.array(bkit.lin(base)), (h, w, 1)); s.r, s.m, s.z, s.a = np.full((h, w), float(rough)), np.full((h, w), float(metal)), np.zeros((h, w)), np.ones((h, w)); s.o = np.ones((h, w))      # o: what takes a colour from the paint of the bike, 1 nothing, .5 the wall of a tyre, 0 its lettering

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


TYRE_WALL = '#26272a'                                 # the rig divides by it when a paint colours the wall (src/render/bikeRig.js)


def art_tyre(i):
    """Sidewall strip i, an eighth of a turn; Y = 0 at the rim, X clockwise seen from its own side. 0: the name, large, next to the rim; 1: smooth; 2: the name once more, small, and the size. Smooth black rubber with a soft sheen, fine rings at the bead and a moulded edge below the knobs.
    The colours of wall and lettering come from the paint of the bike: `o` says where they are."""
    p = Art(f'tyre{i}', TYRE_WALL, .58); X, Y, W = p.X, p.Y, p.W; rng = np.random.default_rng(8 + i); n = rng.random(X.shape) - .5; edge = .0322; p.c *= (1 + .16 * n)[..., None]; p.r += .10 * np.clip(1 - Y / .006, 0, 1); p.o -= .5 * p.cov(Y - edge)
    for y in (.0016, .0032): p.z += .00035 * p.cov(np.abs(Y - y) - .00035)
    p.z += .0005 * np.clip(1 - np.abs(Y - .0066) / .0006, 0, 1) + .0008 * np.clip((Y - edge + .0004) / .0008, 0, 1); p.ink(p.cov(edge - Y), '#232427', .80)
    q = X * 60 / W; c = np.mod(q, 1) - .5; p.ink(p.cov((np.abs(c) - .30) * W / 60) * p.cov(np.abs(Y - .0360) - .0020), '#2b2c2f', z=.0006)              # short ribs under the side knobs: always a whole number of them
    def text(s, h, x, y, z=.00015, **k): P_, H_, u = lettering(s, h, x, y, **k); a = p.mask(P_, holes=H_); p.o *= 1 - a; p.r += a * .10; p.z += a * z; return u
    if i == 0: text('TIRTIK', .0185, W / 2, .0084, wide=1.42, t=.27, gap=.27, cut_=.16, align=.5)
    if i == 2: u = text('TIRTIK', .0112, W / 2 - .0560, .0120, wide=1.20, t=.27, gap=.24, cut_=.16); text('DH', .0052, W / 2 - .0560 + u + .0070, .0180, wide=.90, t=.22, gap=.26); text('27.5×2.50', .0045, W / 2 - .0560 + u + .0070, .0120, wide=.72, t=.17, gap=.2)
    return p


def art_tread():
    """Tops of the six kinds of knobs, each where TREAD puts it: worn, slightly lighter and rounded edges, steps on the ground-down front edge, open sipes with soft lips, a grain that breaks the light."""
    p = rubber(Art('tread', '#28292b', .76), .11); X, Y = p.X * 1e3, p.Y * 1e3; px = p.px * 1e3; worn = np.array(bkit.lin('#505154'))
    for n, (_, _, poly, ramp, (ox, oy)) in TREAD.items():
        P0 = np.array(poly) + (ox, oy); d = poly2(P0)(X.ravel(), Y.ravel()).reshape(X.shape); ins = d < .6; e = np.clip(1 + d / .75, 0, 1); p.z -= ins * (1 - np.sqrt(np.clip(1 - e ** 2, 0, 1))) * .00062; p.c += (ins * .55 * np.clip(1 + d / .50, 0, 1) ** 1.5)[..., None] * (worn - p.c); p.r += ins * .06 * e; o = np.array((ox, oy)); at_ = lambda *q: o + q; c = P0.mean(0)
        def sipe(a, b, w=.42, deep=.0022): s = seg_d(X, Y, a, b); p.z -= deep * np.clip((w + .30 - s) / .34, 0, 1) * ins; p.c *= (1 - .93 * np.clip(.5 - (s - w) / px, 0, 1) * ins)[..., None]; p.c += (.14 * np.exp(-((s - w - .32) / .22) ** 2) * ins)[..., None] * (worn - p.c)
        if ramp:                                                            # steps across the ramp, parallel to the front edge
            f0, f1 = P0[0], P0[1]; t = (f1 - f0) / np.linalg.norm(f1 - f0); nn = np.array([-t[1], t[0]]); nn = nn if (c - f0) @ nn > 0 else -nn; q = (X - f0[0]) * nn[0] + (Y - f0[1]) * nn[1]; along = (X - f0[0]) * t[0] + (Y - f0[1]) * t[1]; L_ = np.linalg.norm(f1 - f0); k = 3 if n[0] == 'c' else 2
            for i in range(k): y = ramp[0] * (i + .75) / (k + .15); g_ = np.maximum(np.abs(q - y) - .34, np.abs(along - L_ / 2) - L_ / 2 + 1.5); p.z -= .0007 * np.clip(.5 - g_ / .30, 0, 1) * ins; p.c *= (1 - .55 * np.clip(.5 - g_ / px / 1.5, 0, 1) * ins)[..., None]
            p.c *= (1 - .10 * np.clip(.5 - (q - ramp[0]) / .5, 0, 1) * ins)[..., None]
        if n == 'c1': sipe(at_(-3.4, 3.8), at_(-3.2, 13.0))
        elif n == 'c2': sipe(at_(-8.6, 7.9), at_(1.2, 7.4)); sipe(at_(-3.6, 4.6), at_(-3.4, 5.6), .30, .001)
        elif n[0] == 't': a = math.radians(27 if n == 't1' else -17); u = np.array([math.cos(a), math.sin(a)]); sipe(c - u * 5.4, c + u * 1.6)
        elif n == 's1': sipe(at_(-7.6, 29.5), at_(7.6, 29.5)); sipe(at_(-3.6, 26.0), at_(-3.6, 28.2), .34, .0014)
        else: sipe(at_(-.2, 23.0), at_(-.2, 30.0)); [sipe(at_(x, 31.0), at_(x + .01, 32.6), .28, .0010) for x in (-5.0, 4.8)]
    return p


def art_floor():
    """The ground between the knobs, one pitch long (X) and from shoulder to shoulder: dark matt rubber, darker still at the feet of the knobs, with the thin webs, hairs and the seam of the mould."""
    p = rubber(Art('floor', '#1e1e21', .90), .13, 7, 2.0e-5); W, H = p.W * 1e3, p.H * 1e3; X, Y = p.X * 1e3, p.Y * 1e3 - H / 2; cz = np.array([0, 16.6, 26.2, 29.9]); cs = np.array([0, 17.2, 30.0, 39.2]); sg = np.sign(Y); d = np.full(X.shape, 99.0)
    for name, (ph, off, poly, _, _) in TREAD.items():
        P0 = np.array(poly, float); P0[:, 1] = np.interp(P0[:, 1], cz, cs)
        for side in (1, -1):
            x0 = ((ph + (off if side < 0 else 0)) % 1) * W
            for s in (-W, 0, W): Q_ = P0 + (x0 + s, 0); d = np.minimum(d, poly2(Q_)(X.ravel(), (Y * side).ravel()).reshape(X.shape))
    p.c *= (1 - .80 * np.exp(-np.clip(d, 0, None) / 1.5))[..., None]; p.z += .0009 * np.exp(-np.clip(d, 0, None) / .55)                                # soft foot of every knob
    lift = np.array(bkit.lin('#2e2e31')); far = np.clip((d - .8) / .8, 0, 1)
    def rib(s, w=.22, z=.00035): a = np.clip(.5 - (s - w) / .16, 0, 1) * far; p.z += a * z; p.c += (.8 * a)[..., None] * (lift - p.c)
    rib(np.abs(Y), .16, .0002)
    for k in range(8): x = (k + .5) / 8 * W; rib(np.abs(np.mod(X - x - np.abs(Y) * .45 + W / 2, W) - W / 2) + 9 * (np.abs(np.abs(Y) - 22.5) > 6.5), .20)
    for k in range(4):
        x = (k * .5 + .25) % 1 * W; rib(np.minimum(seg_d(np.mod(X - x + W / 2, W) - W / 2, np.abs(Y), (-3.0, 0), (1.5, 4.2)), seg_d(np.mod(X - x + W / 2, W) - W / 2, np.abs(Y), (0, 0), (4.5, 4.2))), .24)
    return p


def art_rotor():
    """An eighth of the brake track; Y = radius - ROT0. Used steel: brushed all round, darkened where the pads run, slanted slots right through it that have a broken edge."""
    p = Art('rotor', '#a3a6aa', .32, 1.0); X, Y = p.X, p.Y; rng = np.random.default_rng(5); n = p.X.shape[0]; f = lambda s: np.interp(np.arange(n), np.arange(0, n + s, s), rng.normal(0, 1, len(np.arange(0, n + s, s))))[:, None]; ring_ = .7 * f(1.4) + .5 * f(5.0)
    p.c *= np.clip(1 + .10 * ring_, .5, 1.4)[..., None]; p.r += .05 * ring_; p.z += .000006 * ring_; p.ink(np.clip((.0056 - Y) / .0005, 0, 1), '#5c5f64', .42); p.ink(np.clip((Y - .0204) / .0004, 0, 1), '#c4c7cb', .26)                 # inner shoulder, bright outer edge
    s = p.W / 4; k = .92; d = np.min([seg_d(np.mod(X + s / 2, s) - s / 2 + i * s, Y - .0130, (-.0043 * k, -.0043), (.0043 * k, .0043)) for i in (-1, 0, 1)], 0) - .00155
    p.ink(np.clip(.5 - (np.abs(d - .00045) - .00030) / .00016, 0, 1) * .75, '#55575b', .4, z=-.00012); p.a = p.cov(-d); return p


def art_link():
    """Side of a chain plate; X = 0 at the left end: brushed nickel, rolled edge, the riveted heads of the two pins in their stamped seats, a small mark on the waist."""
    from scipy.ndimage import gaussian_filter1d as g1; p = Art('link', '#b9bcc0', .34, .96); X, Y = p.X - .0045, p.Y - .0045; L = PITCH; rng = np.random.default_rng(4); n = g1(rng.normal(0, 1, p.X.shape), 9, axis=1, mode='wrap'); n /= n.std(); p.c *= (1 + .05 * n)[..., None]; p.r += .05 * n
    e = -np.minimum(np.minimum(np.hypot(X, Y), np.hypot(X - L, Y)) - .0045, np.maximum(np.abs(Y) - .0034 - .0016 * np.clip(np.abs(X - L / 2) / (L / 2), 0, 1) ** 2, np.abs(X - L / 2) - L / 2)); k = np.clip(1 - e / .00065, 0, 1); p.ink(k * .8, '#dcdee1', .26); p.z -= k ** 2 * .00030
    for x in (0, L):
        d = np.hypot(X - x, Y); p.ink(np.clip(.5 - (np.abs(d - .00255) - .00030) / .00016, 0, 1), '#4a4c50', .5, z=-.00016); p.ink(p.cov(d - .00205), '#c9ccd0', .22); p.z += .00026 * np.sqrt(np.clip(1 - (d / .00205) ** 2, 0, 1)); p.ink(np.clip(.5 - (np.abs(d - .00110) - .00012) / .00010, 0, 1) * .8, '#5b5d61', .4, z=-.00010); p.ink(p.cov(d - .00055), '#8d9095', .4)
    p.put(ticks(L / 2, 0, .00062, .0026, .00125, 2, .35, .0), '#6d7075', rough=.5); return p


CREAM, GREY = '#e9e7e0', '#85888d'                      # fixed colours of the small marks: neutral, so they go with every paint scheme


def art_saddle():
    """Cover of the saddle; X = 0 at the tail, Y = middle of the patch on the centre line."""
    p = Art('saddle', '#1e1f21', .60); X, Y = p.X, p.Y; v = np.abs(Y - p.H / 2); cv = lambda pts: np.interp(X, *np.array(pts).T)
    inner = cv([(0, .012), (.02, .029), (.05, .0335), (.085, .0245), (.13, .0140), (.18, .0105), (.215, .0085), (.236, .0040)]); outer = cv([(0, .028), (.02, .052), (.05, .0600), (.085, .0460), (.13, .0290), (.18, .0225), (.215, .0185), (.236, .0110)])

    p.ink(p.cov(outer - v), '#242528', .46)                                                                              # smooth side panels
    for q in (inner, outer): p.ink(p.cov(np.abs(v - q) - .0009), '#111214', .8, z=-.0004); p.ink(p.cov(np.abs(v - q + .0024) - .00028) * (np.mod(X, .0042) < .0027), '#3a3b3f', .7, z=.0002)       # seams and stitches
    s = .0052; q = np.hypot(np.mod(X + .5 * s * np.mod(np.floor((Y - p.H / 2) / (s * .866) + .5), 2), s) - s / 2, np.mod(Y - p.H / 2 + s * .433, s * .866) - s * .433); hole = p.cov(q - .00085) * (v < inner - .0032) * (X > .062) * (X < .218)
    p.ink(hole, '#0f1011', .9, z=-.0006); up = lambda ps, sg=1: [np.array([[w[1], sg * w[0]] for w in q_]) for q_ in ps]          # drawn upright as seen from behind
    for sg in (1, -1): p.put(up([[(.0165, .011), (.0205, .011), (.0372, .052), (.0360, .052)]], sg), '#2f3033', 0, p.H / 2, rough=.40, z=.0004)
    return p.put(up(bolt_mark(.0100), -1), '#4a4b4f', .0300, p.H / 2, rough=.45, z=.0002)      # tone in tone


def art_grip():
    """X along the bar from the inside, Y once around (0 = towards the top). Mushroom rings for thumb and forefinger at the inner end, a waffle of soft blocks under the palm, wavy ribs under the fingers, a smooth field with the moulded name."""
    p = rubber(Art('grip', '#1c1d1f', .84), .10, 9, .8e-5); X, Y = p.X, p.Y; H = p.H; top = np.array(bkit.lin('#36373b')); pad = np.zeros(X.shape); ed = lambda d, w=.00042: np.clip(.5 - d / w, 0, 1)
    ring_ = X < .0285; end = X > p.W - .0050; half = np.minimum(np.abs(Y - H * .25), H - np.abs(Y - H * .25)) < H * .245
    a = ed(np.abs(np.mod(X - .0012, .0034) - .0017) - .00105) * ring_                                                                    # rings
    sx, sy = .0058, H / 18; row = np.floor(X / sx); qx, qy = np.mod(X, sx) - sx / 2, np.mod(Y + (row % 2) * sy / 2, sy) - sy / 2; b = ed(np.hypot(np.maximum(np.abs(qx) - .0013, 0), np.maximum(np.abs(qy) - .0011, 0)) - .00095) * ~ring_ * ~end * half      # waffle
    q = np.mod(X + .0011 * np.sin(Y / H * 2 * math.pi * 9), .0036) - .0018; c = ed(np.abs(q) - .00108) * ~ring_ * ~end * ~half                                    # wavy ribs
    pad = np.maximum(np.maximum(a, b), np.maximum(c, end * 1.0)); fx, fy = X - .0640, np.minimum(np.abs(Y - H * .25), H); field = np.maximum(np.abs(fx) - .0215, fy - .0056); pad = np.where(field < .0010, 0, pad); pad = np.maximum(pad, ed(field))
    p.z += .0010 * pad; p.c += (pad * .9)[..., None] * (top - p.c); p.r -= .10 * pad; dots = ed(np.hypot(qx, qy) - .00045) * b; p.z -= .0004 * dots; p.c *= (1 - .45 * dots)[..., None]
    P_, H_, _ = lettering('BOYNUZ', .0062, .0640, H * .25 - .0031, wide=.95, t=.22, slant=.16, gap=.22, align=.5); m = p.mask(P_, holes=H_); p.ink(m, '#77797d', .7, z=.0004); return p


def art_marks():
    """Small print cut into the black of the crowns by a laser: name of the fork above, torque of the pinch bolts below."""
    p = Art('stem_marks', ANO, .36, 1.0); P_, H_, u = lettering('KARGI', .0043, 0, 0, wide=.95, t=.21, slant=.18, gap=.22); Q_, K_, w = lettering('203', .0043, 0, 0, wide=.95, t=.21, slant=.18, gap=.22); x = (p.W - u - w - .0026) / 2; y = .0057
    p.ink(p.mask(P_, x, y, H_), '#d3d5d8', .5, 0.0); p.ink(p.mask(Q_, x + u + .0026, y, K_), '#d3d5d8', .5, 0.0); P_, H_, _ = lettering('5 Nm', .0030, .0062, .0008, wide=.80, t=.17, slant=0, gap=.24, align=.5); return p.ink(p.mask(P_, holes=H_), '#b9bcc0', .5, 0.0)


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
    """Reservoir: a broken slash and three wide ticks (a fine scale blurs into something that reads as lettering)."""
    p = Art('can', '#26272a', .30); p.put([[(.0050, .0128), (.0360, .0128), (.0392, .0168)]], CREAM).put([bar4(.0420, .0148, .0040, .0040, .8)], CREAM)
    p.put(ticks(.0330, .0070, .0030, .0040, .0050, 3, .8, .2), GREY)
    return p


def art_bar():
    """Handlebar: the name as the rider sees it, with three bars on either side."""
    p = Art('bar', BLK, .40); P_, H_, u = lettering('BOYNUZ', .0084, p.W / 2, p.H / 2 - .0042, wide=.92, t=.22, slant=.16, gap=.22, align=.5); p.ink(p.mask(P_, holes=H_), '#a3a5a8', .5)
    return p


def art_crank():
    """Floor of the pocket in the crank arm: the name of the arm and its length."""
    p = Art('crank', ANO, .36, 1.0); P_, H_, u = lettering('BİLEK', .0078, .0060, p.H / 2 - .0039, wide=.95, t=.23, slant=.20, gap=.20); p.ink(p.mask(P_, holes=H_), '#e4e5e6', .5, 0.0); P_, H_, _ = lettering('165', .0044, p.W - .0050, p.H / 2 - .0022, wide=.80, t=.20, slant=.20, gap=.22, align=1.0); return p.ink(p.mask(P_, holes=H_), '#a5a9ae', .5, 0.0)


def parts_images():
    """Base colour, glTF occlusion-roughness-metalness and normal map of the atlas, each (n, n, 3), the first one in linear light; and its alpha."""
    n = (ATLAS_M or ATLAS_N, ATLAS_N); base, orm, nor = np.tile(np.array(bkit.lin(BLK)), (*n, 1)), np.tile([1.0, .5, 0.0], (*n, 1)), np.tile([.5, .5, 1.0], (*n, 1)); alpha = np.ones(n); used = set()
    def paste(name, c, r, m, z, px, a=None, o=None):                                # normals as slopes over a constant blue in steps of 1/64: a third smaller
        x, y, w, h = ATLAS[name]; gy, gx = np.gradient(z, px) if z.any() else (np.zeros_like(z), np.zeros_like(z)); st = lambda a: .5 + np.round(np.clip(a, -1, 1) * 63.75) / 127.5; nn = np.stack([st(-gx), st(gy), np.ones_like(gx)], -1); e = 4; s_ = slice(y - e, y + h + e), slice(x - e, x + w + e)
        q = lambda a: np.pad(a, ((e, e), (e, e)) + ((0, 0),) * (a.ndim - 2), mode='edge'); base[s_] = q(c); orm[s_] = q(np.stack([np.ones_like(r) if o is None else o, r, m], -1)); nor[s_] = q(nn); used.add(name)
        if a is not None: alpha[s_] = q(a)
    for f, (r, m) in FIN.items(): paste('fin_' + f, np.ones((4, 4, 3)), np.full((4, 4), r), np.full((4, 4), float(m)), np.zeros((4, 4)), 1)
    for name, fn in ART.items():
        if name in ATLAS: p = fn(); paste(p.name, np.clip(p.c, 0, 1), np.clip(p.r, .04, 1), np.clip(p.m, 0, 1), p.z, p.px, p.a, p.o)
    if used != set(ATLAS): raise SystemExit(f'atlas patches without a picture: {set(ATLAS) - used}')
    return base, orm, nor, alpha


ART = {'tyre0': lambda: art_tyre(0), 'tyre1': lambda: art_tyre(1), 'tyre2': lambda: art_tyre(2), 'tread': art_tread, 'floor': art_floor, 'rotor': art_rotor, 'link': art_link, 'saddle': art_saddle, 'grip': art_grip, 'dtg': art_dtg, 'stay': art_stay, 'can': art_can, 'bar': art_bar, 'stem': art_stem, 'zapt': art_zapt, 'crank': art_crank, 'stem_marks': art_marks, 'hub': art_hub, 'pedal': art_pedal, 'mech': art_mech, 'post': art_post}      # who draws which patch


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
    'LeverR': ('ForkUpper', tuple(LEVER_P)),                       # brake levers, turning about LN: the rig pulls them
    'LeverL': ('ForkUpper', tuple(LEVER_P * [1, 1, -1])),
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


def wheel(node, c, hubg, zr, zl, rot_z, rot_r=.0999):
    sp, ni, el, hd, hole = spokes(zr, zl)
    yield node, 'Rubber', at(cat([g_casing(), g_knobs()]), c)
    yield node, 'PAINT_Rim', at(g_rim(), c)
    yield node, 'Ano', at(cat([hubg, g_valve()]), c)
    yield node, 'Metal', at(cat([sp.tint('#4a4c51'), el.tint('#77797d'), ni.tint('#3a3b3f'), hd.tint('#8d9095')]), c)
    yield node, 'Rotor', at(g_rotor(rot_r).move((0, 0, rot_z)), c)
    yield node, 'Ano', at(g_rotor_carrier(rot_r).move((0, 0, rot_z)), c)
    yield node, 'Brushed', at(g_rotor_bits(rot_r).tint('#a5a9ae').move((0, 0, rot_z)), c)


@part('wheels')
def p_wheels():
    yield from wheel('RearWheel', A, g_hub_r(), .0320, -.0394, -.0630)
    yield from wheel('FrontWheel', FA, g_hub_f(), .0400, -.0275, -.0405, ROT_F)
    yield 'Cassette', 'Metal', at(g_cassette(), A)
    yield 'Swingarm', 'Metal', g_axles_r().tint(DARK)


@part('drivetrain')
def p_drive():
    yield 'Crank', 'Ano', cat([g_crank_black(), d_crank()])
    yield 'Crank', 'Metal', cat([g_chainring(), g_crank_metal(), fin(g_crank_accent(), 'Ano', '#5f6166')])
    r = cat([g_pedal(), fin(g_pedal_pins(), 'Metal')]); l = cat([r.copy().xf(np.diag([1, 1, -1.0])), d_pedal()]); r = cat([r, d_pedal()])
    yield 'PedalR', 'Metal', r.move((.165, 0, .150))
    yield 'PedalL', 'Metal', l.move((-.165, 0, -.150))
    yield 'Idler', 'Metal', g_idler()
    yield 'Idler', 'Satin', g_idler_hub()
    yield 'Idler', 'PAINT_Accent', g_idler_disc()
    yield 'Frame', 'Black', cat([cat([g_guide(), g_idler_guard()]).tint(BLK), g_chain_guides().tint('#1a1b1d')])
    yield 'Frame', 'Metal', cat([g_guide_bolts(), g_pivot_bolt()])
    yield 'Swingarm', 'Satin', cat([g_derailleur(), d_mech()])
    yield 'Swingarm', 'Metal', g_derailleur_bits()
    yield 'DerCage', 'Metal', g_cage()
    yield 'JockeyG', 'Metal', jockey(DG)
    yield 'JockeyT', 'Metal', jockey(DT_)


@part('saddle')
def p_saddle():
    yield 'Frame', 'Black', cat([g_saddle(), g_saddle_clamp()])
    yield 'Frame', 'Metal', g_collar_bolt()
    yield 'Frame', 'Ano', g_saddle_rails().tint('#3a3b3f')


@part('brakes')
def p_brakes():
    cal, fins = fin(g_caliper(), 'Ano', ANO), g_caliper_fins()
    yield 'Swingarm', 'Ano', cal.copy().xf(*CAL_R)
    yield 'Swingarm', 'Metal', fins.copy().xf(*CAL_R)
    yield 'ForkLower', 'Ano', cal.copy().xf(*CAL_F)
    yield 'ForkLower', 'Metal', fins.copy().xf(*CAL_F)
    yield 'ForkLower', 'PAINT_Fork', g_front_mount()
    yield 'ForkLower', 'Black', g_lower_hose()
    yield 'ForkUpper', 'Black', g_crown_clip().tint(BLK)
    yield 'Swingarm', 'Black', g_swing_lines()
    yield 'Hoses', 'Black', g_hoses().tint('#18191b')


@part('guards')
def p_guards():
    yield 'Frame', 'Rubber', cat([g_dt_guard(), g_ports().tint('#242527')])
    yield 'Swingarm', 'Rubber', g_stay_guard()


@part('fork')
def p_fork():
    yield 'ForkLower', 'PAINT_Fork', g_lowers()
    yield 'ForkLower', 'Black', cat([g_lowers_black(), g_fender()]).tint(BLK)
    yield 'ForkLower', 'Metal', g_lowers_metal()
    yield 'ForkUpper', 'Ano', g_crowns().tint(ANO)
    yield 'ForkUpper', 'Rubber', g_bumpers().tint('#1f2022')
    yield 'ForkUpper', 'PAINT_Stanchion', g_stanchions()
    yield 'ForkUpper', 'Metal', g_crown_bolts()
    yield 'ForkUpper', 'Ano', cat([g_fork_caps(), d_marks()])
    yield 'ForkUpper', 'PAINT_Accent', g_fork_accent()


@part('cockpit')
def p_cockpit():
    yield 'ForkUpper', 'Ano', cat([g_stem(), d_stem()])
    yield 'ForkUpper', 'Satin', cat([g_bar().tint(BLK), d_bar(), d_levers()])
    yield 'ForkUpper', 'Ano', cat([g_lever_body(), g_shifter()])
    yield 'ForkUpper', 'Rubber', g_grips()
    yield 'ForkUpper', 'Rubber', g_grip_ends()
    yield 'ForkUpper', 'PAINT_Accent', cat([g_grip_rings(), g_lever_dial()])
    yield 'ForkUpper', 'Metal', cat([g_lever_bits(), g_stem_bolts()])
    b = cut_edges(fin(g_lever_blade(), 'Ano', ANO), '#77797d', 'Ano', ax=lever_box()[:, 2]); z = b.V[b.F][..., 2].mean(1)
    for n, m in (('LeverR', z > 0), ('LeverL', z < 0)): yield n, 'Ano', Geo(b.V, b.F[m], b.N[m], b.UV[m], b.C)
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
    can go. A quick look first, a thorough one (7 points x 90 rays) at whatever seems hidden, so that narrow gaps do not turn into holes; long triangles
    are searched along their whole length, for they may show only a corner (the floor of a pocket under its rim)."""
    from mathutils import Vector
    tree = bvh_of(gs); rc = tree.ray_cast; out = []; net = lambda n: np.array([(3 * i + 1, 3 * k + 1, 3 * (n - i - k) - 2) for i in range(n) for k in range(n - i)], float) / (3 * n)
    for g in gs:
        X = g.V[g.F]; N, ar = face_normals(g.V, g.F); T_, B_ = frames(N); keep = np.zeros(len(g.F), bool) if g.keep is None else g.keep.copy(); L = np.linalg.norm(X - np.roll(X, -1, 1), axis=2).max(1)
        for bary, n, lo, hi in ((BARY[:4], 22, 0, 9), (BARY, 90, 0, 9), (net(6), 22, .012, .035), (net(14), 22, .035, 9)):
            D = fib_dirs(n); todo = np.flatnonzero(~keep & (ar > 1e-12) & (L > lo) & (L <= hi)); pts = np.einsum('pk,mkj->mpj', bary, X[todo]) + N[todo][:, None] * 2e-4; dirs = D[None, :, :1] * T_[todo][:, None] + D[None, :, 1:2] * B_[todo][:, None] + D[None, :, 2:] * N[todo][:, None]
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


LABELS = ['zapt', 'stem', 'crank', 'stem_marks', 'bar', 'hub', 'pedal', 'mech']                       # patches that lie on a flat face as a label


def lay_labels(ks, gs, ao):
    """Flat labels (see sticker) take the shade and the curve of the surface right under them, so nobody sees where they end."""
    rc = [np.sort(atlas_uv(n, np.array([0., 1.]), np.array([0., 1.])), 0) for n in LABELS if ATLAS.get(n, ATLAS['fin_Black']) != ATLAS['fin_Black']]; ao = [np.array(a, float) for a in ao]
    if not rc: return ao
    V = np.concatenate([g.V[g.F] for g in gs]); A = np.concatenate(ao); N = np.concatenate([g.N for g in gs]); q = np.concatenate([np.full((len(g.F), 2), np.nan) if g.UV is None or k[1] != 'Parts' else g.UV.mean(1) for k, g in zip(ks, gs)]); on = np.any([((q > r[0]) & (q < r[1])).all(1) for r in rc], 0)
    a, u, v = V[~on, 0], V[~on, 1] - V[~on, 0], V[~on, 2] - V[~on, 0]; n = np.cross(u, v); l = np.linalg.norm(n, axis=1, keepdims=True); n = n / np.maximum(l, 1e-15); B, M = A[~on], N[~on]
    for f in np.flatnonzero(on):
        nf = np.cross(V[f, 1] - V[f, 0], V[f, 2] - V[f, 0]); nf /= np.linalg.norm(nf)
        for k in range(3):
            w = V[f, k] - a; d = (w * n).sum(1); i = np.flatnonzero((d > -1e-5) & (d < .0008) & (n @ nf > .97))
            if not len(i): continue
            uu, uv, vv, wu, wv = [(p[i] * r[i]).sum(1) for p, r in ((u, u), (u, v), (v, v), (w, u), (w, v))]; e = np.maximum(uu * vv - uv * uv, 1e-20); s, t = (vv * wu - uv * wv) / e, (uu * wv - uv * wu) / e; b = np.stack([1 - s - t, s, t], 1); j = int(np.argmax(b.min(1)))
            if b[j].min() < -.05: continue
            c = np.clip(b[j], 0, 1); A[f, k] = c @ B[i[j]] / c.sum(); m = c @ M[i[j]]; m /= np.linalg.norm(m)
            if m @ nf > .8: N[f, k] = m
    at = np.cumsum([len(g.F) for g in gs])[:-1]
    for g, m in zip(gs, np.split(N, at)): g.N = m
    return np.split(A, at)


def shared_meshes():
    """The parts of bike_parts.glb in their places at rest, [Geo]."""
    import json, struct
    path = os.path.join(ROOT, 'assets/models/bike_parts.glb')
    if not os.path.exists(path): return []
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); D = b[28 + n:]; out = []
    def arr(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; T, k = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a['componentType']], 1 if a['type'] == 'SCALAR' else 3; return np.frombuffer(D, T, a['count'] * k, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    for q in j['nodes']:
        if 'mesh' in q and q['name'] in NODES and q['name'] not in ('Hoses', 'Chain'):
            for m in j['meshes'][q['mesh']]['primitives']: V, F = arr(m['attributes']['POSITION']).astype(float) + np.array(NODES[q['name']][1], float), arr(m['indices']).reshape(-1, 3).astype(int); out.append(Geo(V, F, np.zeros((len(F), 3, 3))))
    return out


def uncovered(out, H, who):
    """Of the triangles H = {key: numbers} those from which a ray gets away from the whole bike at rest: a frame that has changed since the list was made may have uncovered some."""
    from mathutils import Vector
    rc = bvh_of([g for g in out.values() if len(g.F)] + ([] if who == 'parts' else shared_meshes())).ray_cast; D = fib_dirs(120); net = lambda n: np.array([(3 * i + 1, 3 * k + 1, 3 * (n - i - k) - 2) for i in range(n) for k in range(n - i)], float) / (3 * n); bare = {}
    for k, ix in H.items():
        g = out[k]; N, _ = face_normals(g.V, g.F); T_, B_ = frames(N); bare[k] = []
        for i in ix.tolist():
            X = g.V[g.F[i]]; long_ = np.linalg.norm(X - np.roll(X, -1, 0), axis=1).max(); dirs = (D[:, :1] * T_[i] + D[:, 1:2] * B_[i] + D[:, 2:] * N[i]).tolist()
            if any(rc(Vector(p), d)[0] is None for p in ((BARY if long_ < .012 else net(8)) @ X + N[i] * 2e-4).tolist() for d in dirs): bare[k].append(i)
    return bare


def drop_unseen(out, who):
    """Takes out what no ray from outside reached on the whole bike, in twelve poses with travel, steering, turning wheels and cranks: insides of hub, cassette, eyes and cups. bike_unseen.json holds middle (.01 mm) and direction (%) of every such triangle; one that has changed since then is not found and simply stays, and so does one that has come to light because something else has changed (uncovered)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bike_unseen.json'); L = json.load(open(path)).get(who, []) if os.path.exists(path) else []
    if not L: return out
    from scipy.spatial import cKDTree
    L = np.array(L, float); t = cKDTree(L[:, :3] * 1e-5); n = L[:, 3:] / 100; cut = 0; H = {}
    for k, g in out.items():
        if k[0] in ('Hoses', 'Chain') or not len(g.F): continue
        d, i = t.query(g.V[g.F].mean(1), k=min(4, len(L)), distance_upper_bound=.00012); f, _ = face_normals(g.V, g.F); ok = np.isfinite(d); H[k] = np.flatnonzero((ok & (np.einsum('ij,ikj->ik', f, n[np.where(ok, i, 0)]) > .97)).any(1))
    bare = uncovered(out, H, who); log(f'  of {sum(map(len, H.values()))} triangles that nobody saw {sum(map(len, bare.values()))} have come to light and stay')
    for k in H:
        g = out[k]; m = np.ones(len(g.F), bool); m[np.setdiff1d(H[k], bare[k])] = False; cut += (~m).sum()
        out[k] = Geo(g.V, g.F[m], g.N[m], None if g.UV is None else g.UV[m], g.C[m] if g.C is not None and g.C.ndim == 3 else g.C)
    log(f'  never seen: {cut} of {len(L)} triangles taken out'); return out


def seal(out, gap=1.3e-4):
    """Corners that lie inside the open edge of a neighbour (cut eyes, their caps, borders between two materials): the wall behind shone through there as a dotted line. The edge gets the same corner."""
    from scipy.spatial import cKDTree
    put = 0
    def rim(g):
        _, at = np.unique(np.round(g.V / 2e-6).astype(np.int64), axis=0, return_inverse=True); T = at.ravel()[g.F]; E = np.sort(np.stack([T, np.roll(T, -1, 1)], 2), 2).reshape(-1, 2); _, inv, c = np.unique(E, axis=0, return_inverse=True, return_counts=True); i, s = np.argwhere(c[inv.ravel()].reshape(-1, 3) == 1).T; return i, s, g.V[g.F[i, s]], g.V[g.F[i, (s + 1) % 3]]
    for node in dict.fromkeys(k[0] for k in out):
        if node in ('Hoses', 'Chain') or node.endswith('Wheel'): continue
        ks = [k for k in out if k[0] == node and len(out[k].F)]; W = np.concatenate([np.concatenate(rim(out[k])[2:]) for k in ks] + [np.zeros((0, 3))])
        if not len(W): continue
        W = W[np.unique(np.round(W / 2e-6).astype(np.int64), axis=0, return_index=True)[1]]; tree = cKDTree(W)
        for k in ks:
            for _ in range(8):
                g = out[k]; i, s, a, b = rim(g); L = np.linalg.norm(b - a, axis=1); hit = {}
                for q, near in enumerate(tree.query_ball_point((a + b) / 2, L / 2)):
                    if i[q] in hit or L[q] < 4e-4: continue
                    p = W[near]; d = (b[q] - a[q]) / L[q]; t = (p - a[q]) @ d; ok = np.flatnonzero((t > 1e-4) & (t < L[q] - 1e-4) & (np.linalg.norm(p - a[q] - t[:, None] * d, axis=1) < gap))
                    if len(ok): j = ok[np.argmin(np.abs(t[ok] - L[q] / 2))]; hit[i[q]] = (s[q], p[j], t[j] / L[q])
                if not hit: break
                f = np.array(list(hit)); s = np.array([h[0] for h in hit.values()]); w = np.array([h[2] for h in hit.values()]); r = np.arange(len(f)); o = np.stack([s, (s + 1) % 3, (s + 2) % 3], 1); put += len(f)
                def cut(A):
                    if A is None: return None
                    A = A[g.F] if A.ndim == 2 else A; c = A[f[:, None], o]; m = c[:, 0] + (c[:, 1] - c[:, 0]) * w[:, None]; B = A.copy(); B[f] = np.stack([c[:, 0], m, c[:, 2]], 1); return np.concatenate([B, np.stack([m, c[:, 1], c[:, 2]], 1)])
                N = cut(g.N); UV, C = cut(g.UV), cut(g.C); F = g.F.copy(); c = F[f[:, None], o]; m = len(g.V) + r; F[f] = np.stack([c[:, 0], m, c[:, 2]], 1); F = np.concatenate([F, np.stack([m, c[:, 1], c[:, 2]], 1)])
                out[k] = Geo(np.concatenate([g.V, [h[1] for h in hit.values()]]), F, None if N is None else N / (np.linalg.norm(N, axis=2, keepdims=True) + 1e-12), UV, C)
    log(f'  {put} corners set into the edges of neighbours'); return out


def finish(bucket, who='parts'):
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
        for g, a in zip(gs, lay_labels(ks, gs, step('occlusion', (ao_corners, fib_dirs), ks, gs, lambda: [a.astype(np.float32) for a in ao_corners(gs, gs)]))):
            a = np.clip(a.astype(float), 0, 1); a = .27 + .73 * a ** 1.15; C = np.ones((len(g.F), 3, 3)) if g.C is None else g.C[g.F]; g.C = C * a[..., None]
    return seal(drop_unseen(out, who))


def shared_atlas():
    """bike_parts.glb needs no pictures of the frame files: a large picture of its own, sharp enough for the zoom of the workshop."""
    global ATLAS, ATLAS_K, ATLAS_N, ATLAS_M
    ATLAS_N, ATLAS_M = 2048, 1024
    for n in ('saddle', 'dtg', 'stay', 'can', 'rate', 'mech', 'post'): PATCH.pop(n, None)
    for n, k in (('tyre0', 5400), ('tyre1', 3000), ('tyre2', 5400), ('tread', 9000), ('floor', 4600), ('rotor', 11000), ('link', 9000), ('grip', 5200), ('bar', 10500), ('stem', 9500), ('zapt', 13000), ('crank', 9000), ('stem_marks', 12000), ('hub', 9000), ('pedal', 9500)): PATCH[n] = (*PATCH[n][:2], k)
    ATLAS_K, ATLAS = pack_atlas(PATCH, ATLAS_N, m=ATLAS_M); log(f'  atlas: {len(PATCH)} pictures at {ATLAS_K:.2f} of their size')


RIG = {  # everything bikeRig.js needs to know; written into the GLB as extras of the node 'Bike'
    **{k: [round(float(q), 5) for q in v] for k, v in dict(P=P, T=T, S=S, R=R, U=U, M=M, A=A, FA=FA, SU=SU, HT=Q(.7045)[:2]).items()}, 'lever': [round(float(q), 5) for q in LN], 'spring': [SPRING0, round(SPRING1, 5)],
    'chain': {'pitch': PITCH, 'links': N_LINKS, 'z': ZC, 'ring': N_RING, 'cog': N_COG, 'idler': N_IDLER, 'jockey': N_JOCKEY, 'guide': [round(float(q), 5) for q in DG], 'cage': [CAGE_L, round(CAGE_A + CAGE_DA, 6)], 'inner': [.72, CHAIN_DARK]},
    'hoses': [{'a': a, 'b': b, 'r': r, 'p': [[round(float(v), 5) for v in q] for q in p]} for a, b, r, p in HOSES.values()], 'rest': [[round(float(v), 5) for v in Q(.6250, .0900, .0100)], [round(float(v), 5) for v in Q(.5760, .0420, .0150)]],
}


SHARED = ('ForkUpper', 'ForkLower', 'FrontWheel', 'RearWheel', 'Cassette', 'Crank', 'PedalR', 'PedalL', 'LeverR', 'LeverL', 'NumberPlate')      # the same on every bike: they live once in bike_parts.glb


def split(bucket, shared): return {k: g for k, g in bucket.items() if (k[0] in SHARED) == shared}


def write_glb(path, bucket, tex, chain, shared=False, marks=None):
    """Minimal glTF writer: every node with its pivot, one primitive per material, plain accessors, WebP textures, the chain as instances.
    shared: the file with the parts of all bikes, a flat list of nodes without places (src/render/bikeRig.js hangs them into the nodes of a frame). marks(node, material, uv): further points that stay in the lighter model, see ring_marks."""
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
    def prim(g, m, o, R3, n=''):
        P_ = ((g.V[g.F] - o) @ R3).reshape(-1, 3).astype(np.float32); N = (g.N @ R3).reshape(-1, 3); none = np.linalg.norm(N, axis=1) < .5; N[none] = np.repeat(face_normals(g.V, g.F)[0] @ R3, 3, 0)[none]; N = np.round(N, 3).astype(np.float32); C = np.ones((len(g.F), 3, 3)) if g.C is None else (g.C[g.F] if g.C.ndim == 2 else g.C); dark = m == 'Parts'
        q = 65535 if dark else 255; C = np.round(np.clip(C.reshape(-1, 3), 0, 1) * q).astype(np.uint16 if dark else np.uint8); C = np.c_[C, np.full(len(C), q, C.dtype)]; on = ring_marks(P_, m) if n.endswith('Wheel') else marks(n, m, g.UV.reshape(-1, 2)) if marks and g.UV is not None else None; C[:, 3] -= 0 if on is None else (on * (q // 255)).astype(C.dtype)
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
    stat = [0, 0, 0]; names = ['BikeParts', *SHARED] if shared else list(NODES); nodes, meshes = [], []
    for n in names:
        if n == 'BikeParts': nodes.append({'name': n, 'children': list(range(1, len(names))), 'extras': {'hoses': hose_heads()}}); continue
        parent, o, rot = (*NODES[n], 0.0)[:3]; k, s_ = math.cos(rot), math.sin(rot); R3 = np.array([[k, -s_, 0], [s_, k, 0], [0, 0, 1.0]]); po = np.array(NODES[parent][1], float) if parent else np.zeros(3)
        d = {'name': n}; t = np.round(np.array(o, float) - po, 6)
        if n == 'Bike': d['extras'] = {'rig': RIG}
        if t.any() and not shared: d['translation'] = t.tolist()
        if rot and not shared: d['rotation'] = [0, 0, round(math.sin(rot / 2), 7), round(math.cos(rot / 2), 7)]
        ps = sorted((k_ for k_ in bucket if k_[0] == n), key=lambda q: list(MATS).index(q[1]))
        if ps: meshes.append({'name': n, 'primitives': [prim(bucket[q], q[1], np.array(o, float), R3, n) for q in ps]}); d['mesh'] = len(meshes) - 1; stat[2] += len(ps)
        if n == 'Chain' and chain:
            link, T_, Rz, Sc, Cc = chain; one = len(link.F); meshes.append({'name': n, 'primitives': [prim(link, 'Parts', np.zeros(3), np.eye(3))]}); d['mesh'] = len(meshes) - 1; stat[2] += 1; stat[0] += one * (len(T_) - 1)
            Rq = np.stack([0 * Rz, 0 * Rz, np.sin(Rz / 2), np.cos(Rz / 2)], 1); d['extensions'] = {'EXT_mesh_gpu_instancing': {'attributes': {'TRANSLATION': acc(T_.astype(np.float32)), 'ROTATION': acc(Rq.astype(np.float32)), 'SCALE': acc(Sc.astype(np.float32)), '_COLOR_0': acc(Cc.astype(np.float32))}}}
        ch = [] if shared else [names.index(c) for c in names if NODES[c][0] == n]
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
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default=','.join(PARTS)); ap.add_argument('--out'); ap.add_argument('--shared', action='store_true', help='fork, wheels, cranks, bar …: bike_parts.glb'); ap.add_argument('--whole', action='store_true', help='frame and shared parts in one file, for previews')
    ap.add_argument('--warm', type=float, default=0); ap.add_argument('--fast', action='store_true', help='no hidden-face removal, no occlusion'); ap.add_argument('--quad', nargs=3); a = ap.parse_args()
    bkit.reset(); a.out = a.out or f'assets/models/bike_{"parts" if a.shared else "dh"}.glb'
    if a.shared: shared_atlas()
    if a.quad:                                                              # child process of quadflow()
        with np.load(a.quad[0]) as z: r = quadflow_here(z['V'], z['F'], int(a.quad[2]))
        if r: np.savez(a.quad[1], V=r[0], F=r[1])
        return
    if a.warm: DEADLINE[0] = a.warm
    try:
        bucket = assemble(a.parts.split(',')); bucket = bucket if a.whole else split(bucket, a.shared)
        if not a.fast: bucket = finish(bucket)
    except OutOfTime as e: log('cache not complete yet, next:', e); return
    if a.warm: log('cache warm'); return
    tmp = os.path.join(CACHE, 'tex'); os.makedirs(tmp, exist_ok=True); tex = {}; f = lambda n: os.path.join(tmp, n + '.webp'); BC = 'baseColorTexture'
    kf = [('Frame', 'PAINT_Frame'), ('Swingarm', 'PAINT_Frame')]
    if all(k in bucket for k in kf): (bucket[kf[0]], bucket[kf[1]]), M = frame_paint(*(bucket[k] for k in kf)); tex['PAINT_Frame'] = {BC: save_mask(M, f('PAINT_Frame'))}
    k = ('ForkLower', 'PAINT_Fork')
    if k in bucket: _, M = fork_paint([bucket[k]]); tex['PAINT_Fork'] = {BC: save_mask(M, f('PAINT_Fork'))}
    if any(k[1] == 'PAINT_Rim' for k in bucket): tex['PAINT_Rim'] = {BC: save_mask(rim_mask(), f('PAINT_Rim'))}
    base, orm, nor, alpha = parts_images(); tex['Parts'] = tex['Rotor'] = {BC: save_color(base, f('Parts'), 92, alpha), 'metallicRoughnessTexture': save_steps(orm, f('Parts_orm'), 4), 'normalTexture': save_steps(nor, f('Parts_normal'), 4, 128)}
    if any(k[1] == 'Plate' for k in bucket):
        from PIL import Image
        Image.fromarray(np.round(plate_image() * 255).astype(np.uint8), 'RGBA').save(f('Plate'), lossless=True, quality=100, method=6, exact=True); tex['Plate'] = {BC: f('Plate')}
    for k in sorted(bucket): print('   ', k, bucket[k].tris)
    write_glb(a.out, bucket, tex, chain_instances() if 'drivetrain' in a.parts and not a.shared else None, a.shared)
    if a.shared: import frame_kit; frame_kit.slim(os.path.join(ROOT, a.out))
    print('    textures KB:', {os.path.basename(v)[:-5]: os.path.getsize(v) // 1024 for t in tex.values() for v in t.values()})


if __name__ == '__main__': main()
