"""Kapadokya kit → assets/models/kit_kapadokya.glb : fairy chimneys, rose-valley ridges, carved houses, potter's yard, balloons, animals.

  PY=/tmp/claude-0/s/937855865124/scratchpad/venv/bin/python
  $PY tools/blender/kit_kapadokya.py                 build everything that is not cached yet, then pack the GLB
  $PY tools/blender/kit_kapadokya.py chimney_a …     rebuild these props (a prefix with * works), then pack
  $PY tools/blender/kit_kapadokya.py --clean         forget the cache first
Every prop is built on its own (5-20 s) and kept as arrays in $KIT_WORK, so single props can be redone quickly. Deterministic.

Rocks are signed distance fields (numpy) → marching cubes → decimated, with the normals of the exact field; doors and windows
are cut with booleans. Materials: T_* from the shared library (the biome gives T_tuffrock its rock strata), M_* plain with vertex colours.
"""
import math, os, sys, time, fnmatch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy, bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from skimage import measure
from scipy import ndimage
import bkit as K
from bkit import lin

WORK = os.environ.get('KIT_WORK', '/tmp/claude-0/s/937855865124/scratchpad/kapadokya/kit')
OUT = 'assets/models/kit_kapadokya.glb'
TAU = 2 * math.pi


# ================================================================================================================= noise
_P = {}
_G = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1], [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1], [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1]], np.float32)


def noise(x, y, z, seed=0):
    """Gradient noise, about -1..1, any array shape."""
    if seed not in _P: p = np.random.default_rng(seed + 911).permutation(256); _P[seed] = np.concatenate([p, p, p[:2]])
    p = _P[seed]; x, y, z = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32), np.asarray(z, np.float32))
    ix, iy, iz = (np.floor(v).astype(np.int32) for v in (x, y, z)); fx, fy, fz = x - ix, y - iy, z - iz; ix &= 255; iy &= 255; iz &= 255
    u, v, w = (f * f * f * (f * (f * 6 - 15) + 10) for f in (fx, fy, fz)); out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                g = _G[p[p[p[ix + a] + ((iy + b) & 255)] + ((iz + c) & 255)] & 15]
                out = out + (g[..., 0] * (fx - a) + g[..., 1] * (fy - b) + g[..., 2] * (fz - c)) * (u if a else 1 - u) * (v if b else 1 - v) * (w if c else 1 - w)
    return out


def fbm(x, y, z, octaves=4, seed=0, gain=0.5):
    a, s, out = 1.0, 0.0, 0
    for o in range(octaves): out = out + a * noise(x, y, z, seed + o * 13); s += a; a *= gain; x, y, z = x * 2.03 + 7.7, y * 2.03 + 3.1, z * 2.03 + 5.9
    return out / s


def n1(x, seed=0): return noise(np.asarray(x, float), 0.37, 0.71, seed)
def sstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mix(a, b, t): return a + (b - a) * t
def smin(a, b, k): h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1); return mix(b, a, h) - k * h * (1 - h)
def smax(a, b, k): return -smin(-a, -b, k)


# ================================================================================================================ meshes
def mat(name, color='#cccccc', rough=0.9, metal=0.0, **kw):
    m = K.mat(name, color, rough, metal, **kw)
    return m


T_COL = {'tuffrock': '#dcbc97', 'rock': '#85827b', 'stonewall': '#a2988a', 'planks': '#9a7650', 'plaster': '#e9e4da', 'bark': '#5b4636', 'metal': '#c9cdd2', 'tuffsoil': '#d6b48c'}
def T(name, tint=None): return mat('T_' + name + ('__' + tint if tint else ''), '#' + tint if tint else T_COL[name], 0.95)


def fast_obj(name, V, F, material=None):
    V = np.asarray(V, np.float32); F = np.asarray(F, np.int32); me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(len(F), dtype=np.int32) * F.shape[1]); me.update(calc_edges=True)
    o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o)
    if material: me.materials.append(material)
    return o


def verts(o): a = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', a); return a.reshape(-1, 3)
def loops_v(o): a = np.empty(len(o.data.loops), np.int32); o.data.loops.foreach_get('vertex_index', a); return a
def loop_mat(o):
    me = o.data; mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi); lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt); return np.repeat(mi, lt)


def set_tint(o, c, alpha=None):
    """Loop colours (linear) into the layer 'Tint'. c: one colour, or an array per vertex or per loop."""
    me = o.data; n = len(me.loops); c = np.asarray(lin(c) if isinstance(c, (str, tuple, list)) else c, np.float32)
    if c.ndim == 1: c = np.tile(c[:3], (n, 1))
    elif len(c) != n: c = c[loops_v(o)]
    lay = me.color_attributes.get('Tint') or me.color_attributes.new(name='Tint', type='FLOAT_COLOR', domain='CORNER')
    a = np.ones(n, np.float32) if alpha is None else np.broadcast_to(np.asarray(alpha, np.float32), (n,)) if np.ndim(alpha) == 0 or len(alpha) == n else np.asarray(alpha, np.float32)[loops_v(o)]
    lay.data.foreach_set('color', np.column_stack([c[:, :3], a]).astype(np.float32).ravel()); return o


def get_tint(o):
    n = len(o.data.loops); a = np.ones(n * 4, np.float32); l = o.data.color_attributes.get('Tint')
    if l: l.data.foreach_get('color', a)
    return a.reshape(-1, 4)


def world_uv(o, scale=1.0, cyl=None):
    """UVs in metres: projected along the dominant axis of each face, or wrapped around a vertical axis cyl = (x, y, radius)."""
    me = o.data; V = verts(o); lv = loops_v(o); nf = len(me.polygons); fn = np.empty(nf * 3, np.float32); me.polygons.foreach_get('normal', fn); fn = fn.reshape(-1, 3); lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
    N = np.abs(np.repeat(fn, lt, 0)); P = V[lv]; ax = np.argmax(N * [1, 1, 1.0], 1)
    uv = np.where((ax == 0)[:, None], P[:, [1, 2]], np.where((ax == 1)[:, None], P[:, [0, 2]], P[:, [0, 1]]))
    if cyl:
        th = np.arctan2(P[:, 0] - cyl[0], -(P[:, 1] - cyl[1])); fc = np.repeat(np.arange(nf), lt); m = np.zeros(nf); np.maximum.at(m, fc, th); th = np.where((m[fc] > 2) & (th < -1), th + TAU, th)
        uv = np.where((N[:, 2] < 0.85)[:, None], np.stack([th * cyl[2], P[:, 2]], 1), uv)
    lay = me.uv_layers.get('UVMap') or me.uv_layers.new(name='UVMap'); lay.data.foreach_set('uv', (uv * scale).astype(np.float32).ravel()); return o


def decimate(o, tris):
    n = sum(len(p.vertices) - 2 for p in o.data.polygons)
    if n > tris: K.modifier(o, 'DECIMATE', ratio=tris / n, use_collapse_triangulate=True)
    return o


class Iso:
    """A solid given by a field (negative inside) on a regular grid. Meshes at any triangle count share the exact normals and AO."""

    def __init__(self, f, lo, hi, h):
        self.lo = np.asarray(lo, float); self.h = h; ax = [np.arange(a, b + h, h, dtype=np.float32) for a, b in zip(lo, hi)]; X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
        D = np.broadcast_to(np.asarray(f(X, Y, Z), np.float32), [len(a) for a in ax]).copy()
        for s in ((0, slice(None), slice(None)), (-1, slice(None), slice(None)), (slice(None), 0, slice(None)), (slice(None), -1, slice(None)), (slice(None), slice(None), 0), (slice(None), slice(None), -1)): D[s] = np.maximum(D[s], h * 0.5)
        self.D = D; S = ndimage.gaussian_filter(D, 0.8); self.G = np.stack(np.gradient(S, h)); inside = D < 0; self.E = (ndimage.distance_transform_edt(~inside) * h).astype(np.float32)
        V, F, _, _ = measure.marching_cubes(D, 0.0, spacing=(h, h, h)); self.V, self.F = V + self.lo, F[:, ::-1]

    def at(self, A, P, order=1): return ndimage.map_coordinates(A, ((P - self.lo) / self.h).T, order=order, mode='nearest')
    def normals(self, P): n = np.stack([self.at(g, P) for g in self.G], 1); return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)

    def ao(self, P, N, dist=1.6, taps=5, k=1.0, ground=True):
        o = np.zeros(len(P)); w = 0
        for i in range(1, taps + 1):
            d = dist * (i / taps) ** 1.4; q = P + N * d; e = self.at(self.E, q)
            if ground: e = np.minimum(e, np.maximum(0, q[:, 2]) + 0.02)
            wi = 0.8 ** i; o += wi * np.clip(1 - e / d, 0, 1); w += wi
        return np.clip(1 - k * o / w, 0, 1)

    def mesh(self, name, tris, material, tint=None, ao=0.85, dist=1.6, keep_below=None):
        o = fast_obj(name, self.V, self.F, material); decimate(o, tris)
        if keep_below is not None:                      # throw away what is under the ground
            bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(v.co.z < keep_below for v in f.verts)], context='FACES'); bm.to_mesh(o.data); bm.free()
        V = verts(o); N = self.normals(V); o.data.polygons.foreach_set('use_smooth', np.ones(len(o.data.polygons), bool)); o['iso'] = 1
        a = self.ao(V, N, dist, k=ao); c = np.ones((len(V), 3)) if tint is None else np.asarray(tint(V, N) if callable(tint) else np.tile(lin(tint), (len(V), 1)))
        set_tint(o, c * a[:, None]); lay = o.data.attributes.new('sn', 'FLOAT_VECTOR', 'POINT'); lay.data.foreach_set('vector', N.astype(np.float32).ravel()); return o


# ----------------------------------------------------------------------------------------------------- shapes of soft rock
def column(X, Y, Z, c, H, prof, seed, lean=(0, 0), flutes=2.2, depth=0.16, rough=0.22, ledge=0.07, bend=0.25, oval=(1, 1, 0)):
    """Field of a tuff cone or column: profile (height fraction → radius), vertical rills, hard layers, lean and bend."""
    t = np.clip(Z / H, 0, 1.2); px, pr = zip(*prof); zz = np.linspace(0, 1.2, 200); r1 = np.interp(zz, px, pr); r1 = ndimage.gaussian_filter1d(r1, 6, mode='nearest'); R = np.interp(t, zz, r1)
    ax = c[0] + lean[0] * Z + bend * n1(Z * 0.16 + seed, seed); ay = c[1] + lean[1] * Z + bend * n1(Z * 0.16 + seed + 9, seed + 1)
    dx, dy = X - ax, Y - ay
    if oval[2]: ca, sa = math.cos(oval[2]), math.sin(oval[2]); dx, dy = dx * ca + dy * sa, dy * ca - dx * sa
    dx, dy = dx / oval[0], dy / oval[1]; rho = np.sqrt(dx * dx + dy * dy) + 1e-5; cu, su = dx / rho, dy / rho
    g = noise(cu * flutes, su * flutes, Z * 0.045 + seed * 1.7, seed + 2); groove = np.exp(-(g / 0.13) ** 2); g2 = noise(cu * flutes * 2.3, su * flutes * 2.3, Z * 0.09 + seed, seed + 3); groove2 = np.exp(-(g2 / 0.16) ** 2)
    k = mix(1.0, 0.35, sstep(0.55, 1.0, t)); hard = n1(Z * 0.9 + seed, seed + 4) + 0.6 * n1(Z * 2.3 + seed, seed + 5)
    r = R * (1 - k * (depth * groove + depth * 0.45 * groove2)) + ledge * hard + rough * fbm(X * 0.42, Y * 0.42, Z * 0.3, 3, seed + 6) * np.minimum(1, R)
    return (rho - r) * 0.8


def basalt(X, Y, Z, c, r, h, seed, tilt=(0, 0), cuts=9, point=0.35):
    """Dark cap stone: a rough block, wider than the neck, flat below, faceted by random planes."""
    x, y, z = X - c[0], Y - c[1], Z - c[2]; z = z - tilt[0] * x - tilt[1] * y; rho = np.sqrt(x * x + y * y)
    t = np.clip(z / h, 0, 1); d = rho - r * (1 - t ** 1.3 * (1 - point)) * (1 + 0.10 * noise(x / r * 1.2, y / r * 1.2, 0.3, seed)); d = smax(d, -z - 0.10 * noise(x * 1.3, y * 1.3, 0.1, seed + 1), 0.12); d = smax(d, z - h * (1 + 0.15 * noise(x / r, y / r, 0.7, seed + 2)), 0.25)
    R = np.random.default_rng(seed)
    for _ in range(cuts): a, b = R.uniform(0, TAU), R.uniform(-0.15, 0.9); n = (math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)); d = smax(d, x * n[0] + y * n[1] + (z - h * 0.4) * n[2] - r * R.uniform(0.72, 0.98), 0.06)
    return d + 0.05 * fbm(x * 1.7, y * 1.7, z * 1.7, 3, seed + 3)


# tuff tint: slightly darker, warmer foot, streaks of dark lichen under the caps
def tuff_tint(H, streak=0.0, seed=0, foot=0.8):
    def f(V, N):
        x, y, z = V.T; k = 1 - 0.10 * np.exp(-z / foot); s = np.clip(noise(x * 1.6, y * 1.6, z * 0.12, seed + 40), 0, 1) * streak * sstep(H * 0.45, H, z); v = 1 + 0.10 * fbm(x * 0.5, y * 0.5, z * 0.8, 3, seed + 41)
        c = np.stack([k * v * (1 - 0.75 * s), k * v * (1 - 0.80 * s), k * v * (1 - 0.72 * s)], 1); return c
    return f


def basalt_tint(seed=0):
    def f(V, N):
        x, y, z = V.T; v = 1 + 0.28 * fbm(x * 0.9, y * 0.9, z * 0.9, 3, seed + 50); up = np.clip(N[:, 2], 0, 1); a = np.array(lin('#8d7466')); b = np.array(lin('#b79a80')); return (a + (b - a) * (up * 0.55)[:, None]) * v[:, None]
    return f


# ================================================================================================= props: fairy chimneys
CAPPED = [(0, 1.55), (0.05, 1.22), (0.18, 1.0), (0.45, 0.92), (0.72, 0.80), (0.90, 0.56), (1.0, 0.46), (1.2, 0.4)]
TENT = [(0, 1.35), (0.06, 1.12), (0.25, 0.82), (0.5, 0.52), (0.75, 0.27), (0.93, 0.10), (1.0, 0.03), (1.2, -0.3)]
SLIM = [(0, 1.9), (0.05, 1.35), (0.16, 1.0), (0.5, 0.86), (0.78, 0.74), (0.93, 0.52), (1.0, 0.12), (1.2, -0.6)]
def scaled(prof, r): return [(t, v * r) for t, v in prof]


def build_rock(name, cols, caps, lo, hi, h, tris, k=0.7, seed=0, streak=0.5, cap_tris=0.18, lods=(0.28, 0.09)):
    """Smooth union of columns [(centre, H, prof, seed, kwargs)] with basalt caps [(x, y, z, r, h, seed, tilt)]; returns the LOD objects."""
    def f(X, Y, Z):
        d = None
        for c, H, prof, s, kw in cols: q = column(X, Y, Z, c, H, prof, s, **kw); d = q if d is None else smin(d, q, k)
        return d
    I = Iso(f, lo, hi, h); H = max(c[1] for c in cols); C = None
    if caps: C = Iso(lambda X, Y, Z: np.minimum.reduce([basalt(X, Y, Z, q[:3], q[3], q[4], q[5], q[6]) for q in caps]), (min(q[0] - q[3] * 1.4 for q in caps), min(q[1] - q[3] * 1.4 for q in caps), min(q[2] for q in caps) - 0.8), (max(q[0] + q[3] * 1.4 for q in caps), max(q[1] + q[3] * 1.4 for q in caps), max(q[2] + q[4] for q in caps) + 0.7), min(h, 0.1))
    out = []
    for l, m in enumerate((1.0, *lods)):
        parts = [I.mesh(name + '_b', int(tris * m * (1 - cap_tris if caps else 1)), T('tuffrock'), tuff_tint(H, streak, seed), keep_below=-0.35)]; world_uv(parts[0], cyl=(cols[0][0][0], cols[0][0][1], cols[0][2][2][1]))
        if C: q = C.mesh(name + '_c', int(tris * m * cap_tris), T('rock', '9a8478'), basalt_tint(seed), ao=0.5, dist=0.6); world_uv(q, 0.8); parts.append(q)
        out.append((name if l == 0 else f'{name}_lod{l}', finish(name, parts)))
    return out


# --------------------------------------------------------------------------------------------- putting a prop together
def finish(name, parts, sharp=None):
    """Joins the parts and writes the final corner normals: exact field normals on rock, angle-smoothed elsewhere."""
    parts = [p for p in parts if p]
    for p in parts:
        if not p.data.color_attributes.get('Tint'): set_tint(p, (1, 1, 1))
        if not p.data.uv_layers: world_uv(p)
        for l in list(p.data.uv_layers)[1:]: p.data.uv_layers.remove(l)
        p.data.uv_layers[0].name = 'UVMap'
        if not p.data.attributes.get('sn'): p.data.attributes.new('sn', 'FLOAT_VECTOR', 'POINT')
    o = K.join(name, parts) if len(parts) > 1 else parts[0]; o.name = name; return o


def arrays(o):
    """Blender object → {material: (P, N, UV, C, F)} with merged corners."""
    me = o.data; bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(me); bm.free(); me.update(); n = len(me.loops); lv = loops_v(o)
    cn = np.empty(n * 3, np.float32); me.corner_normals.foreach_get('vector', cn); cn = cn.reshape(-1, 3); sn = np.zeros(len(me.vertices) * 3, np.float32); me.attributes['sn'].data.foreach_get('vector', sn); sn = sn.reshape(-1, 3)[lv]; has = np.linalg.norm(sn, axis=1) > 0.5
    fn = np.empty(len(me.polygons) * 3, np.float32); me.polygons.foreach_get('normal', fn); fn = np.repeat(fn.reshape(-1, 3), 3, 0); ok = has & ((sn * fn).sum(1) > 0.35)       # after a cut the old normals only count on the old surface
    N = np.where(ok[:, None], sn, cn); uv = np.empty(n * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2); C = get_tint(o); P = verts(o)[lv]; mi = loop_mat(o); out = {}
    for k, m in enumerate(me.materials):
        s = mi == k
        if not s.any(): continue
        key = np.column_stack([np.round(P[s] * 2000), np.round(N[s] * 60), np.round(uv[s] * 500), np.round(C[s] * 250)]).astype(np.int64); _, ix, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        nn = N[s][ix]; nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9; out[m.name] = [P[s][ix], nn, uv[s][ix], C[s][ix], inv.reshape(-1, 3).astype(np.int32)]
    return out


def save(name, o):
    A = arrays(o); d = {}
    for m, (P, N, U, C, F) in A.items(): d.update({m + '|P': P.astype(np.float32), m + '|N': N.astype(np.float32), m + '|U': U.astype(np.float32), m + '|C': C.astype(np.float32), m + '|F': F})
    np.savez(os.path.join(WORK, name + '.npz'), **d); print(f'  {name}: ' + ', '.join(f'{m} {len(v[4])}' for m, v in A.items()))


# ================================================================================================================= props
PROPS = {}
def prop(*names):
    def deco(f):
        for n in names: PROPS[n] = f
        return f
    return deco


@prop('chimney_a')
def chimney_a(name): return build_rock(name, [((0, 0), 10.2, scaled(CAPPED, 1.75), 3, dict(lean=(0.012, 0.0)))], [(0.12, 0, 9.75, 1.5, 2.5, 5, (0.06, 0.03))], (-3.6, -3.6, -0.8), (3.8, 3.6, 11.5), 0.12, 3600, seed=3)


@prop('chimney_b')
def chimney_b(name): return build_rock(name, [((-1.0, 0.1), 9.4, scaled(CAPPED, 1.55), 11, dict(lean=(-0.03, 0.0))), ((1.35, -0.25), 7.4, scaled(CAPPED, 1.35), 12, dict(lean=(0.035, 0.01)))], [(-1.28, 0.1, 9.0, 1.32, 2.2, 6, (-0.10, 0.03)), (1.62, -0.2, 7.05, 1.15, 1.8, 7, (0.12, -0.04))], (-4.2, -3.6, -0.8), (4.4, 3.6, 10.6), 0.12, 4400, seed=11)


@prop('chimney_c')
def chimney_c(name): return build_rock(name, [((-1.75, 0.2), 11.4, scaled(CAPPED, 1.65), 21, dict(lean=(-0.03, 0.0))), ((0.55, 0.35), 13.2, scaled(CAPPED, 1.75), 22, dict(lean=(0.0, 0.0))), ((2.55, -0.45), 9.6, scaled(CAPPED, 1.45), 23, dict(lean=(0.035, -0.01)))], [(-2.1, 0.2, 10.95, 1.4, 2.3, 8, (-0.08, 0.02)), (0.6, 0.35, 12.75, 1.5, 2.7, 9, (0.03, 0.05)), (2.9, -0.55, 9.2, 1.25, 1.9, 10, (0.13, 0.0))], (-5.2, -4.0, -0.8), (5.8, 4.0, 14.6), 0.14, 5600, seed=21)


@prop('chimney_d')
def chimney_d(name): return build_rock(name, [((0, 0), 5.4, scaled(CAPPED, 1.15), 31, dict(lean=(0.03, 0), rough=0.16))], [(0.16, 0, 5.05, 1.12, 1.35, 11, (0.16, 0.05))], (-2.6, -2.6, -0.8), (2.8, 2.6, 6.4), 0.09, 2200, seed=31)


@prop('chimney_e')
def chimney_e(name): return build_rock(name, [((0, 0), 11.5, scaled(SLIM, 1.35), 41, dict(lean=(-0.015, 0), depth=0.10)), ((2.3, 0.9), 8.4, scaled(SLIM, 1.1), 42, dict(lean=(0.02, 0), depth=0.10))], [], (-3.6, -3.4, -0.8), (5.2, 4.2, 12.4), 0.13, 3600, seed=41, streak=0.8)


@prop('cone_a')
def cone_a(name): return build_rock(name, [((0, 0), 12.5, scaled(TENT, 3.4), 51, dict(depth=0.13, flutes=2.6)), ((3.0, 1.2), 7.0, scaled(TENT, 2.3), 52, dict(depth=0.13))], [], (-5.6, -5.4, -0.8), (7.0, 5.6, 13.4), 0.17, 3800, seed=51, k=1.0)


@prop('cone_b')
def cone_b(name): return build_rock(name, [((-2.6, 0.4), 8.4, scaled(TENT, 2.5), 61, dict(depth=0.13)), ((0.9, 0.2), 14.2, scaled(TENT, 3.3), 62, dict(depth=0.14, flutes=2.6, lean=(0.02, 0))), ((4.4, 0.5), 9.6, scaled(TENT, 2.6), 63, dict(depth=0.13)), ((-5.4, 0.7), 5.6, scaled(TENT, 1.9), 64, {})], [], (-8.6, -5.4, -0.8), (8.6, 5.8, 15.2), 0.2, 5200, seed=61, k=1.1)


# ----------------------------------------------------------------------------------------------------------------- driver
def lods_of(r): return r if isinstance(r, list) else [r]


def build(names):
    os.makedirs(WORK, exist_ok=True)
    for n in names:
        t = time.time(); K.reset(); r = PROPS[n](n); r = r if isinstance(r, list) else [(n, r)]
        for nm, o in r: save(nm, o)
        print(f'{n}: {time.time() - t:.1f} s', flush=True)


def pack():
    K.reset(); files = sorted(f for f in os.listdir(WORK) if f.endswith('.npz')); known = set(PROPS); tris = 0
    for f in files:
        nm = f[:-4]
        if nm.split('_lod')[0] not in known: continue
        d = np.load(os.path.join(WORK, f)); mats = sorted({k.split('|')[0] for k in d.files}); P, N, U, C, F, M, off = [], [], [], [], [], [], 0
        for i, m in enumerate(mats): p, n, u, c, q = (d[m + '|' + k] for k in 'PNUCF'); P.append(p); N.append(n); U.append(u); C.append(c); F.append(q + off); M.append(np.full(len(q), i)); off += len(p)
        P, N, U, C, F, M = map(np.concatenate, (P, N, U, C, F, M)); o = fast_obj(nm, P, F); me = o.data; tris += len(F)
        for m in mats:
            base, _, tint = m.partition('__'); me.materials.append(PACK.get(m) and PACK[m]() or (T(base[2:], tint or None) if m.startswith('T_') else mat(m, '#ffffff', 0.85)))
        me.polygons.foreach_set('material_index', M.astype(np.int32)); me.polygons.foreach_set('use_smooth', np.ones(len(F), bool)); lv = F.ravel(); me.uv_layers.new(name='UVMap').data.foreach_set('uv', U[lv].astype(np.float32).ravel())
        lay = me.color_attributes.new(name='Color', type='BYTE_COLOR', domain='CORNER'); lay.data.foreach_set('color', np.clip(C[lv], 0, 1).astype(np.float32).ravel()); me.color_attributes.active_color = lay
        me.normals_split_custom_set(N[lv]); me.update()
    path = os.path.join(K.ROOT, OUT); os.makedirs(os.path.dirname(path), exist_ok=True); bpy.ops.object.select_all(action='SELECT')
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_yup=True, export_apply=False, export_animations=False, export_skins=False, export_morph=False, export_tangents=False, export_image_format='WEBP', export_image_quality=84, export_cameras=False, export_lights=False, export_vertex_color='ACTIVE', export_all_vertex_colors=False, export_extras=False, export_meshopt_compression_enable=True, export_meshopt_extension='EXT_meshopt_compression')
    print(f'{OUT}: {os.path.getsize(path) / 1024:.0f} KB, {tris} triangles in {len(files)} meshes')


PACK = {}

if __name__ == '__main__':
    a = sys.argv[1:]
    if '--clean' in a:
        for f in os.listdir(WORK) if os.path.isdir(WORK) else []: os.remove(os.path.join(WORK, f))
    want = [n for n in PROPS if any(fnmatch.fnmatch(n, p) for p in a if not p.startswith('--'))] if any(not p.startswith('--') for p in a) else [n for n in PROPS if not os.path.exists(os.path.join(WORK, n + '.npz'))]
    if '--pack' not in a or want: build(want)
    pack()
