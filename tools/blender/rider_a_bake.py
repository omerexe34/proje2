"""Rider generator A, part 14: UV charts (Blender's unwrapper and packer), decimation of the hard gear, and texture baking.

Baking is analytic: cloth texels look up the simulated surface through the shared quad parametrisation, gear texels march the
distance field. Tangent frames follow three.js (derivative-based), so what is baked is exactly what the shader rebuilds.
"""
import math
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
import rider_a_native as N
from rider_a_sdf import ev, grad, vnormals, F32


# ---- Blender helpers -----------------------------------------------------------------------------------------------------
def _obj(V, F):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True); me = bpy.data.meshes.new('m'); me.from_pydata(np.asarray(V, float).tolist(), [], [list(map(int, f)) for f in F]); me.update(); o = bpy.data.objects.new('m', me); bpy.context.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o; o.select_set(True); return bpy, o


def decimate(V, T, target, symmetry=False, planar=0.0):
    """Edge-collapse decimation. Returns (V, T)."""
    bpy, o = _obj(V, T); m = o.modifiers.new('d', 'DECIMATE'); m.ratio = min(1.0, target / len(T)); m.use_symmetry = symmetry; m.symmetry_axis = 'Y'; m.use_collapse_triangulate = True
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); W = np.empty(len(e.vertices) * 3); e.vertices.foreach_get('co', W); e.calc_loop_triangles(); F = np.empty(len(e.loop_triangles) * 3, int); e.loop_triangles.foreach_get('vertices', F); return W.reshape(-1, 3), F.reshape(-1, 3)


def unwrap(V, F, seams, size, margin=5, method='MINIMUM_STRETCH', scale=None, smart=None, rotate=True, pack=True):
    """F: (m,3) or (m,4) faces; seams: iterable of vertex pairs; scale: per-face relative texel density. Returns UVs per face corner (v up)."""
    k = F.shape[1]; bpy, o = _obj(V, F); me = o.data; assert len(me.polygons) == len(F), 'degenerate faces'
    if seams is not None and len(seams):
        S = set((min(a, b), max(a, b)) for a, b in np.asarray(seams).tolist()); ev_ = np.empty(len(me.edges) * 2, int); me.edges.foreach_get('vertices', ev_); me.edges.foreach_set('use_seam', [(min(a, b), max(a, b)) in S for a, b in ev_.reshape(-1, 2).tolist()])
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    if smart: bpy.ops.uv.smart_project(angle_limit=math.radians(smart), island_margin=0, area_weight=.6, correct_aspect=False)
    else: bpy.ops.uv.unwrap(method=method, margin=0, correct_aspect=False)
    bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode='OBJECT'); L = me.uv_layers.active.uv; uv = np.empty(len(L) * 2, np.float32); L.foreach_get('vector', uv); uv = uv.reshape(-1, k, 2).astype(float)
    if scale is not None:
        isl = islands(F, uv); sc = np.bincount(isl, scale) / np.bincount(isl); uv = uv * sc[isl][:, None, None]
    if pack:
        me.uv_layers.active.uv.foreach_set('vector', uv.astype(np.float32).ravel()); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.uv.select_all(action='SELECT')
        bpy.ops.uv.pack_islands(udim_source='CLOSEST_UDIM', rotate=rotate, rotate_method='ANY' if rotate else 'AXIS_ALIGNED', scale=True, merge_overlap=False, margin_method='FRACTION', margin=margin / size, shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT')
        me.uv_layers.active.uv.foreach_get('vector', w := np.empty(uv.size, np.float32)); uv = w.reshape(-1, k, 2).astype(float)
    return uv


def islands(F, uv):
    """UV island number per face: faces sharing an edge with identical UVs."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    k = F.shape[1]; q = np.round(uv.reshape(-1, 2) * 1e6).astype(np.int64); key = np.column_stack([F.reshape(-1), q]); _, c = np.unique(key, axis=0, return_inverse=True); c = c.reshape(-1, k); n = c.max() + 1; E = np.concatenate([c[:, [i, (i + 1) % k]] for i in range(k)])
    _, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)), False); return lab[c[:, 0]]


def split(V, T, uvc, extra=()):
    """Splits vertices at UV seams. Returns vertex index of each new vertex, its UV, and the triangles in new indices."""
    key = np.column_stack([T.reshape(-1).astype(np.int64), np.round(uvc.reshape(-1, 2) * 2 ** 20).astype(np.int64), *[np.asarray(e).reshape(-1).astype(np.int64) for e in extra]]); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); return T.reshape(-1)[first], uvc.reshape(-1, 2)[first], inv.reshape(-1, 3)


# ---- atlas -----------------------------------------------------------------------------------------------------------------
class Atlas:
    """All texels of one texture: which triangle they belong to, where they are, and their three.js tangent frame."""
    def __init__(self, size, V, T, Nv, uvc):
        self.size = size; idm, bc = N.raster(uvc, size, size); self.row, self.col = np.nonzero(idm >= 0); self.t = idm[self.row, self.col]; self.b = bc[self.row, self.col].astype(float); self.T, self.uvc = T, uvc
        b, t = self.b, self.t; tri = V[T]; e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]; n = np.cross(e1, e2); A = np.linalg.norm(n, axis=1) + 1e-20; n /= A[:, None]; d1, d2 = uvc[:, 1] - uvc[:, 0], uvc[:, 2] - uvc[:, 0]
        r1, r2 = np.cross(e2, n) / A[:, None], np.cross(n, e1) / A[:, None]; self.gu, self.gv = (d1[:, :1] * r1 + d2[:, :1] * r2)[t], (d1[:, 1:] * r1 + d2[:, 1:] * r2)[t]                      # exact gradients of u and v on the triangle
        self.P = np.einsum('nk,nkj->nj', b, tri[t]); m = np.einsum('nk,nkj->nj', b, Nv[T][t]); self.N = m = m / np.linalg.norm(m, axis=1, keepdims=True); c1, c2 = np.cross(e2[t], m), np.cross(m, e1[t])
        U, W = d1[t, :1] * c1 + d2[t, :1] * c2, d1[t, 1:] * c1 + d2[t, 1:] * c2; s = 1 / np.sqrt(np.maximum(np.maximum((U * U).sum(1), (W * W).sum(1)), 1e-30)); self.U, self.W = U * s[:, None], W * s[:, None]; self.isl = islands(T, uvc)[t]
        self.px = 1 / math.sqrt(float(np.mean(np.linalg.norm(np.cross(self.gu, self.gv), axis=1)))) / size                    # mean texel size in metres

    def corner(self, a):
        """Interpolates values given per triangle corner (nt,3[,k])."""
        a = np.asarray(a, float)[self.t]; return np.einsum('nk,nk...->n...', self.b, a)

    def image(self, a, fill=0.0):
        a = np.asarray(a); im = np.full((self.size, self.size) + a.shape[1:], fill, np.float32); im[self.row, self.col] = a; return im

    def bump(self, n, h, scale=1.0):
        """Tilts the normals n by the gradient of the height field h (metres per texel sample)."""
        S = self.size; H = np.zeros((S + 2, S + 2), np.float32); I = np.full((S + 2, S + 2), -1, np.int32); r, c = self.row + 1, self.col + 1; H[r, c] = h; I[r, c] = self.isl
        def d(dr, dc): a, b = I[r + dr, c + dc] == self.isl, I[r - dr, c - dc] == self.isl; return (np.where(a, H[r + dr, c + dc], h) - np.where(b, H[r - dr, c - dc], h)) / np.maximum(a.astype(np.int8) + b, 1) * S
        g = d(0, 1)[:, None] * self.gu + d(1, 0)[:, None] * self.gv; g -= n * np.einsum('ij,ij->i', g, n)[:, None]; o = n - g * scale; return o / np.linalg.norm(o, axis=1, keepdims=True)

    def tangent(self, n):
        """Object-space normals → what the shader needs (x, y, z)."""
        z = np.einsum('ij,ij->i', n, self.N); a, b, c = ((self.U * self.U).sum(1), (self.U * self.W).sum(1), (self.W * self.W).sum(1)); p, q = np.einsum('ij,ij->i', n, self.U), np.einsum('ij,ij->i', n, self.W); det = np.maximum(a * c - b * b, 1e-12)
        o = np.stack([(p * c - q * b) / det, (q * a - p * b) / det, np.maximum(z, .08)], 1); return o / np.linalg.norm(o, axis=1, keepdims=True)

    def fill(self, im):
        """Extends every chart outwards so that mipmaps never pick up background."""
        m = np.ones((self.size, self.size), bool); m[self.row, self.col] = False; i = distance_transform_edt(m, return_distances=False, return_indices=True); return im[i[0], i[1]]

    def texture(self, a, size=None):
        """(n,k) values 0..1 → PIL image with row 0 = top (v = 1)."""
        a = np.asarray(a, np.float32); im = self.fill(self.image(a))
        for k in range(im.shape[2] if im.ndim == 3 else 0):                                         # undefined values: copy the nearest defined one
            m = np.isnan(im[..., k])
            if m.all(): im[..., k] = 0
            elif m.any(): i = distance_transform_edt(m, return_distances=False, return_indices=True); im[..., k] = im[i[0], i[1], k]
        im = Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)[::-1]); return im.resize((size, size), Image.BOX) if size and size != self.size else im

    def normal_texture(self, n): return self.texture(self.tangent(n) * .5 + .5)


def march(f, P, D, h, n=7, refine=4):
    """First surface met when walking from P + D h to P - D h. Returns points; texels without a hit are projected by the gradient."""
    m = len(P); ts = np.linspace(h, -h, n); hi = np.full(m, h); lo = np.full(m, -h); done = np.zeros(m, bool); prev = ev(f, P + D * h)
    dl = np.zeros(m, F32); dh = prev.copy()
    for t in ts[1:]:
        i = np.where(~done)[0]
        if not len(i): break
        d = ev(f, P[i] + D[i] * t); hit = (d < 0) & (dh[i] >= 0); j = i[hit]; lo[j] = t; dl[j] = d[hit]; done[j] = True; k = i[~hit]; hi[k] = t; dh[k] = d[~hit]
    x = np.zeros(m); i = np.where(done)[0]
    for _ in range(refine):
        t = hi[i] + (lo[i] - hi[i]) * np.clip(dh[i] / np.maximum(dh[i] - dl[i], 1e-9), .05, .95); d = ev(f, P[i] + D[i] * t[:, None]); neg = d < 0; lo[i] = np.where(neg, t, lo[i]); dl[i] = np.where(neg, d, dl[i]); hi[i] = np.where(neg, hi[i], t); dh[i] = np.where(neg, dh[i], d); x[i] = t
    X = P + D * x[:, None]; j = np.where(~done)[0]
    for _ in range(3):
        if len(j): d = ev(f, X[j]); g = grad(f, X[j], 5e-4); X[j] -= g * np.clip(d / np.maximum((g * g).sum(1), .05), -h, h)[:, None]
    return X, done


def unit(v): return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


def low_ao(at, bvh, size=512, ns=48, dist=.05, bias=.0012, P=None, Nn=None):
    """Ambient occlusion at a reduced texel density, brought back to full size smoothly."""
    q = at.size // size; P = at.P if P is None else P; Nn = at.N if Nn is None else Nn; key = (at.row // q) * size + at.col // q; key = key * 64 + at.isl % 64; u, first, inv = np.unique(key, return_index=True, return_inverse=True); a = bvh.ao(P[first], Nn[first], ns, dist, bias)
    im = np.zeros((at.size, at.size), np.float32); w = np.zeros_like(im); im[at.row, at.col] = a[inv]; w[at.row, at.col] = 1; s = q * .75 + .5; return (gaussian_filter(im, s) / np.maximum(gaussian_filter(w, s), 1e-4))[at.row, at.col]


def pack(V, F, uv, size, margin=4):
    """Packs charts that already have their final relative scale."""
    k = F.shape[1]; bpy, o = _obj(V, F); me = o.data; assert len(me.polygons) == len(F), 'degenerate faces'; me.uv_layers.new(name='uv'); me.uv_layers.active.uv.foreach_set('vector', np.asarray(uv, np.float32).ravel()); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(udim_source='CLOSEST_UDIM', rotate=True, rotate_method='ANY', scale=True, merge_overlap=False, margin_method='FRACTION', margin=margin / size, shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT'); w = np.empty(np.asarray(uv).size, np.float32); me.uv_layers.active.uv.foreach_get('vector', w); return w.reshape(-1, k, 2).astype(float)
