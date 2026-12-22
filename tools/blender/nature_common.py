"""Shared code of the nature-kit generators (nature.py): triangle meshes as numpy arrays, noise, ambient occlusion with
see-through foliage, sprite rendering for the leaf atlases, and a compact GLB writer.

Everything here works in Blender axes (Z up, the camera looks from -Y); write_glb() converts to the game's axes.
"""
import io, json, math, os, struct, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
WORK = os.environ.get('NATURE_WORK') or os.path.join(ROOT, 'tmp', 'nature_cache')   # intermediate pictures (cache)
MODELS = os.path.join(ROOT, 'assets', 'models')
TRY = os.environ.get('NATURE_TRY') or os.path.join(ROOT, 'tmp', 'nature')          # single props while tuning (nature_trees.py fir_a …)
DRAFT = bool(os.environ.get('NATURE_DRAFT'))                                         # fewer rays for a quick look


# ---------------------------------------------------------------------------------------------------------------- colour
def srgb2lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin2srgb(c):
    c = np.clip(np.asarray(c, float), 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def hexlin(h):
    h = h.lstrip('#')
    return srgb2lin(np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255)


def mix(a, b, t):
    t = np.asarray(t, float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ndim(t) and (a.ndim and a.shape[-1] == 3 or b.ndim and b.shape[-1] == 3) and t.shape[-1:] != (3,) or (np.ndim(t) and t.ndim < max(a.ndim, b.ndim)):
        t = t[..., None]
    return a + (b - a) * t


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------------------------------------------------- noise
def _h(ix, iy, iz, seed):
    """Integer lattice hash -> uint32 (vectorised)."""
    with np.errstate(over='ignore'):
        h = (ix.astype(np.uint32) * np.uint32(374761393) + iy.astype(np.uint32) * np.uint32(668265263)
             + iz.astype(np.uint32) * np.uint32(2147483647 - 1274126177) + np.uint32(seed & 0xffffffff) * np.uint32(3266489917))
        h ^= h >> np.uint32(15); h *= np.uint32(2246822519)
        h ^= h >> np.uint32(13); h *= np.uint32(3266489917)
        h ^= h >> np.uint32(16)
    return h


_G = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
               [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1], [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1]], float)


def noise(p, seed=0):
    """Perlin gradient noise, p (...,3) -> about -1..1."""
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64); f = p - i
    u = f * f * f * (f * (f * 6 - 15) + 10)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                g = _G[_h(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed) & np.uint32(15)]
                d = f - np.array([dx, dy, dz], float)
                w = ((u[..., 0] if dx else 1 - u[..., 0]) * (u[..., 1] if dy else 1 - u[..., 1]) * (u[..., 2] if dz else 1 - u[..., 2]))
                out = out + w * (g * d).sum(-1)
    return out * 1.15


def fbm(p, octaves=4, seed=0, gain=0.5, lac=2.03):
    p = np.asarray(p, float); a, s, out = 1.0, 0.0, 0
    for o in range(octaves):
        out = out + a * noise(p, seed + o * 17); s += a; a *= gain; p = p * lac + 11.7
    return out / s


def ridged(p, octaves=4, seed=0, gain=0.5, lac=2.03):
    p = np.asarray(p, float); a, s, out = 1.0, 0.0, 0
    for o in range(octaves):
        out = out + a * (1 - np.abs(noise(p, seed + o * 17)) * 2); s += a; a *= gain; p = p * lac + 5.3
    return out / s


def worley(p, seed=0, jitter=0.9):
    """Cellular noise: returns F1, F2 and a random value of the nearest cell."""
    p = np.asarray(p, float); i = np.floor(p).astype(np.int64)
    f1 = np.full(p.shape[:-1], 9.0); f2 = f1.copy(); cid = np.zeros(p.shape[:-1])
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = i + np.array([dx, dy, dz])
                r = [(_h(c[..., 0], c[..., 1], c[..., 2], seed + k) / 4294967296.0) for k in (1, 2, 3, 4)]
                q = c + 0.5 + (np.stack(r[:3], -1) - 0.5) * jitter
                d = np.linalg.norm(q - p, axis=-1)
                near = d < f1
                f2 = np.where(near, f1, np.minimum(f2, d)); cid = np.where(near, r[3], cid); f1 = np.where(near, d, f1)
    return f1, f2, cid


# --------------------------------------------------------------------------------------------------------------- vectors
def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def rot(axis, a):
    """Rotation matrix about a unit axis."""
    x, y, z = unit(axis); c, s = math.cos(a), math.sin(a); t = 1 - c
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def smooth_path(pts, n):
    """n points of a Catmull-Rom curve through pts, equally spaced in the parameter."""
    P = np.asarray(pts, float); m = len(P)
    t = np.linspace(0, m - 1, n); i = np.minimum(t.astype(int), m - 2); f = (t - i)[:, None]
    p1, p2 = P[i], P[i + 1]
    p0 = np.where((i > 0)[:, None], P[np.maximum(i - 1, 0)], 2 * p1 - p2)
    p3 = np.where((i + 2 < m)[:, None], P[np.minimum(i + 2, m - 1)], 2 * p2 - p1)
    return 0.5 * (2 * p1 + (p2 - p0) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * f ** 3)


def path_frames(P, up=(0, 0, 1)):
    """Rotation-minimising frames: tangent, normal (as close to up as possible at the start), binormal = T x N."""
    P = np.asarray(P, float); T = unit(np.gradient(P, axis=0)); up = np.asarray(up, float)
    n = up - T[0] * up.dot(T[0])
    if np.linalg.norm(n) < 1e-3: n = np.array([1.0, 0, 0]) - T[0] * T[0][0]
    N = [unit(n)]
    for i in range(1, len(P)): N.append(unit(N[-1] - T[i] * N[-1].dot(T[i])))
    N = np.array(N)
    return T, N, np.cross(T, N)


# ---------------------------------------------------------------------------------------------------------------- meshes
class Geo:
    """Indexed triangles: P positions, N normals, UV, C linear colour + alpha (sway weight), F faces."""

    def __init__(self, P, F, UV=None, N=None, C=None):
        self.P = np.asarray(P, float).reshape(-1, 3); n = len(self.P)
        self.F = np.asarray(F, np.int64).reshape(-1, 3)
        self.UV = np.zeros((n, 2)) if UV is None else np.asarray(UV, float).reshape(-1, 2)
        self.C = np.tile([1.0, 1, 1, 0], (n, 1)) if C is None else np.asarray(C, float).reshape(-1, 4)
        self.N = self.smooth_normals() if N is None else unit(N).reshape(-1, 3)

    def face_normals(self):
        a, b, c = (self.P[self.F[:, k]] for k in range(3))
        return np.cross(b - a, c - a)

    def smooth_normals(self):
        fn = self.face_normals(); N = np.zeros_like(self.P)
        for k in range(3): np.add.at(N, self.F[:, k], fn)
        return unit(N)

    def copy(self): return Geo(self.P.copy(), self.F.copy(), self.UV.copy(), self.N.copy(), self.C.copy())

    def transform(self, M=None, t=(0, 0, 0), s=1.0):
        if M is not None: self.P = self.P @ np.asarray(M).T; self.N = self.N @ np.asarray(M).T
        self.P = self.P * s + np.asarray(t, float)
        return self

    def orient(self):
        """Winds every triangle so that its front agrees with the (custom) vertex normals."""
        fn = self.face_normals(); m = self.N[self.F].mean(1)
        flip = (fn * m).sum(1) < 0
        self.F[flip] = self.F[flip][:, ::-1]
        return self

    @property
    def tris(self): return len(self.F)


def merge(geos):
    geos = [g for g in geos if g is not None and len(g.F)]
    if not geos: return None
    off = np.cumsum([0] + [len(g.P) for g in geos[:-1]])
    return Geo(np.concatenate([g.P for g in geos]), np.concatenate([g.F + o for g, o in zip(geos, off)]),
               np.concatenate([g.UV for g in geos]), np.concatenate([g.N for g in geos]), np.concatenate([g.C for g in geos]))


def grid_faces(nu, nv, off=0):
    """Two triangles per cell of an (nu, nv) vertex grid stored row by row (u outer)."""
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing='ij')
    a = (i * nv + j).ravel() + off; b = a + 1; c = a + nv; d = c + 1
    return np.concatenate([np.stack([a, c, d], 1), np.stack([a, d, b], 1)])


def tube(P, R, sides=8, uv_tile=1.0, v0=0.0, color=None, sway=None, cap=True, twist=0.0, wobble=None, lobes=None):
    """Bark tube along P with radii R. U runs around in whole tiles (so the seam is invisible), V along in metres.
    wobble(k, a) may return a radius factor for ring k and the angles a."""
    P = np.asarray(P, float); n = len(P); R = np.broadcast_to(np.asarray(R, float), (n,)).copy()
    T, N, B = path_frames(P)
    a = np.linspace(0, 2 * math.pi, sides + 1)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    circ = max(1, round(2 * math.pi * R.max() * 0.85 / uv_tile)) * uv_tile
    V, U, NN = [], [], []
    for k in range(n):
        ang = a + twist * L[k]
        r = R[k] * (wobble(k, ang) if wobble else 1.0)
        d = np.outer(np.cos(ang), N[k]) + np.outer(np.sin(ang), B[k])
        V.append(P[k] + d * np.reshape(r, (-1, 1))); NN.append(d)
        U.append(np.stack([a / (2 * math.pi) * circ, np.full(sides + 1, v0 + L[k])], 1))
    V = np.concatenate(V); F = grid_faces(n, sides + 1)[:, ::-1]
    if cap and R[-1] > 1e-4:
        c = len(V); V = np.vstack([V, P[-1] + T[-1] * R[-1] * 0.3]); U.append(np.array([[circ / 2, v0 + L[-1]]]))
        F = np.vstack([F, [[(n - 1) * (sides + 1) + j, (n - 1) * (sides + 1) + j + 1, c] for j in range(sides)]])
        NN.append(T[-1:])
    g = Geo(V, F, np.concatenate(U), np.concatenate(NN))
    # smooth normals, welded across the UV seam
    sn = g.smooth_normals()
    for k in range(n):
        i0, i1 = k * (sides + 1), k * (sides + 1) + sides; s = unit(sn[i0] + sn[i1]); sn[i0] = sn[i1] = s
    g.N = sn
    if (g.N * np.concatenate(NN)).sum() < 0: g.F = g.F[:, ::-1]; g.N = -g.N
    if color is not None: g.C[:, :3] = color
    if sway is not None:
        w = np.repeat(np.broadcast_to(np.asarray(sway, float), (n,)), sides + 1)
        g.C[:len(w), 3] = w; g.C[len(w):, 3] = w[-1]
    return g


class Prop:
    """One top-level node: { material name: Geo }."""

    def __init__(self, name): self.name, self.parts = name, {}

    def add(self, mat, geo):
        if geo is not None and len(geo.F): self.parts[mat] = merge([self.parts.get(mat), geo])
        return self

    @property
    def tris(self): return sum(g.tris for g in self.parts.values())

    def bounds(self):
        P = np.concatenate([g.P for g in self.parts.values()])
        return P.min(0), P.max(0)


# ---------------------------------------------------------------------------------------------------------- Blender bridge
def fast_mesh(name, V, F, colors=None, uv=None, smooth_shade=False, material=None):
    """Triangle arrays -> Blender object, quick for millions of triangles. colors: per-vertex linear RGB(A) -> attribute 'Col'."""
    import bpy
    V = np.asarray(V, np.float32); F = np.asarray(F, np.int32); me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
    me.loops.add(len(F) * 3); me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(len(F), dtype=np.int32) * 3)
    if smooth_shade: me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    me.update(calc_edges=True)
    if colors is not None:
        c = np.asarray(colors, np.float32)
        if c.shape[1] == 3: c = np.hstack([c, np.ones((len(c), 1), np.float32)])
        me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', c.ravel())
    if uv is not None:
        me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(uv, np.float32)[F.ravel()].ravel())
    o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o)
    if material: me.materials.append(material)
    return o


def mesh_arrays(o):
    """Blender object (modifiers evaluated) -> vertices, triangles."""
    import bpy
    ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = ev.to_mesh(); me.calc_loop_triangles()
    V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V)
    F = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', F)
    ev.to_mesh_clear()
    return V.reshape(-1, 3).astype(float), F.reshape(-1, 3).astype(np.int64)


def flat_material(name='Flat'):
    """Matte material that shows the 'Col' vertex colours."""
    import bpy
    m = bpy.data.materials.get(name)
    if m: return m
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); d = nt.nodes.new('ShaderNodeBsdfDiffuse'); a = nt.nodes.new('ShaderNodeVertexColor')
    a.layer_name = 'Col'; nt.links.new(a.outputs['Color'], d.inputs['Color']); nt.links.new(d.outputs[0], out.inputs[0])
    return m


def render_sprite(rect, px, samples=24, ss=2, world=1.0, up_boost=0.0, cam_z=50.0):
    """Orthographic picture of the scene seen from +Z. rect = (x0, y0, x1, y1) in metres, px = (w, h) of the result.
    Flat white light. Returns float (h, w, 4), premultiplied linear colour, row 0 = top (y1)."""
    import bpy
    s = bpy.context.scene; x0, y0, x1, y1 = rect; W, H = px
    cam = bpy.data.objects.new('_c', bpy.data.cameras.new('_c')); s.collection.objects.link(cam); s.camera = cam
    cam.data.type = 'ORTHO'; cam.data.ortho_scale = max(x1 - x0, y1 - y0); cam.location = ((x0 + x1) / 2, (y0 + y1) / 2, cam_z)
    cam.data.clip_end = cam_z * 3; cam.data.sensor_fit = 'HORIZONTAL' if x1 - x0 >= y1 - y0 else 'VERTICAL'
    s.world.use_nodes = True; nt = s.world.node_tree; nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground'); nt.links.new(bg.outputs[0], o.inputs[0])
    bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = world
    if up_boost:        # a little more light from the viewer's side: reads as depth, has no left/right direction
        g = nt.nodes.new('ShaderNodeNewGeometry'); sep = nt.nodes.new('ShaderNodeSeparateXYZ'); m = nt.nodes.new('ShaderNodeMath')
        nt.links.new(g.outputs['Incoming'], sep.inputs[0]); m.operation = 'MULTIPLY_ADD'; nt.links.new(sep.outputs[2], m.inputs[0])
        m.inputs[1].default_value = -up_boost; m.inputs[2].default_value = world; nt.links.new(m.outputs[0], bg.inputs[1])
    s.render.film_transparent = True; s.render.resolution_x, s.render.resolution_y = W * ss, H * ss; s.render.resolution_percentage = 100
    s.render.pixel_aspect_x = 1; s.render.pixel_aspect_y = ((y1 - y0) / H) / ((x1 - x0) / W)
    if s.render.pixel_aspect_y < 1: s.render.pixel_aspect_x, s.render.pixel_aspect_y = 1 / s.render.pixel_aspect_y, 1
    s.cycles.samples = samples; s.cycles.use_denoising = False; s.cycles.use_adaptive_sampling = False
    s.cycles.max_bounces = 4; s.cycles.diffuse_bounces = 3; s.cycles.transparent_max_bounces = 64; s.cycles.filter_width = 1.0
    s.cycles.seed = 1; s.view_settings.view_transform = 'Raw'
    im = s.render.image_settings; im.file_format = 'OPEN_EXR'; im.color_mode = 'RGBA'; im.color_depth = '16'
    f = os.path.join(WORK, f'_sprite_{os.getpid()}.exr'); s.render.filepath = f
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(f, check_existing=False); a = np.empty(W * ss * H * ss * 4, np.float32); img.pixels.foreach_get(a)
    bpy.data.images.remove(img); os.remove(f); bpy.data.objects.remove(cam)
    a = a.reshape(H * ss, W * ss, 4)[::-1].astype(np.float32)
    return a.reshape(H, ss, W, ss, 4).mean((1, 3))


# ---------------------------------------------------------------------------------------------------------------- images
def unpremultiply(a):
    rgb = a[..., :3] / np.maximum(a[..., 3:], 1e-4)
    return np.concatenate([rgb, a[..., 3:]], -1)


def bleed(a, power=1.0):
    """Fills the colour under transparent pixels from their surroundings (push-pull pyramid), so mipmaps get no fringes.
    a: straight-alpha linear RGBA."""
    from scipy.ndimage import zoom
    h, w = a.shape[:2]; lv = [(a[..., :3] * a[..., 3:] ** power, a[..., 3:] ** power)]
    while min(lv[-1][0].shape[:2]) > 2:
        c, m = lv[-1]; H, W = c.shape[0] // 2 * 2, c.shape[1] // 2 * 2
        f = lambda x: x[:H, :W].reshape(H // 2, 2, W // 2, 2, -1).sum((1, 3))
        lv.append((f(c), f(m)))
    acc = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)
    for c, m in lv[-2::-1]:
        up = np.repeat(np.repeat(acc, 2, 0), 2, 1)
        if up.shape[:2] != c.shape[:2]: up = np.pad(up, ((0, c.shape[0] - up.shape[0]), (0, c.shape[1] - up.shape[1]), (0, 0)), mode='edge')
        # soften the block pattern of the up-sampled level
        up = (up + np.roll(up, 1, 0) + np.roll(up, -1, 0) + np.roll(up, 1, 1) + np.roll(up, -1, 1)) / 5
        k = np.clip(m, 0, 1); acc = c / np.maximum(m, 1e-6) * k + up * (1 - k)
    out = a.copy(); t = np.clip(a[..., 3:] * 4, 0, 1); out[..., :3] = a[..., :3] * t + acc * (1 - t)
    return out


def save_png(path, a, linear=True):
    from PIL import Image
    a = np.asarray(a, float).copy()
    if linear: a[..., :3] = lin2srgb(a[..., :3])
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


def webp_bytes(a, quality=77, linear=True, alpha_quality=50):
    """Straight-alpha image -> WebP bytes; exact keeps the bled colours below transparent pixels."""
    from PIL import Image
    a = np.asarray(a, float).copy()
    if linear: a[..., :3] = lin2srgb(a[..., :3])
    b = io.BytesIO(); im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    im.save(b, 'WEBP', quality=quality, method=6, exact=True, alpha_quality=alpha_quality)
    return b.getvalue()


def on_bg(a, bg=(0.42, 0.5, 0.58)):
    """Straight-alpha linear RGBA over a flat background, for looking at sprites."""
    return np.concatenate([a[..., :3] * a[..., 3:] + np.array(bg) * (1 - a[..., 3:]), np.ones_like(a[..., 3:])], -1)


# -------------------------------------------------------------------------------------------------------------------- AO
def ray_ao(points, normals, occluders, dist=3.0, samples=40, bias=0.03, seed=5, up=0.35, ground=None, hemisphere=True):
    """Sky visibility 0..1 for each point. occluders: list of (V, F, opacity); opacity < 1 lets part of the light through
    each hit (leaf cards). up: extra weight of light from above."""
    import bpy                                    # makes mathutils importable
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    samples = 8 if DRAFT else samples; rng = np.random.default_rng(seed); D = unit(rng.normal(size=(samples, 3)))
    trees = [(BVHTree.FromPolygons([Vector(v) for v in V], [tuple(map(int, f)) for f in F]), op) for V, F, op in occluders if len(F)]
    out = np.ones(len(points)); Dv = [Vector(d) for d in D]
    for i, (p, n) in enumerate(zip(points, normals)):
        acc = w = 0.0; c = D @ n
        for k in range(samples):
            q = Dv[k]; ck = c[k]
            if hemisphere and ck < 0: q = -q; ck = -ck
            wk = (0.35 + 0.65 * ck if hemisphere else 1.0) * (1 + up * q.z); w += wk; t = 1.0
            for tree, op in trees:
                o = Vector(p) + q * bias; left = dist
                for _ in range(4):
                    loc, _, _, h = tree.ray_cast(o, q, left)
                    if h is None: break
                    t *= 1 - op * (1 - (dist - left + h) / dist * 0.7)
                    if t < 0.03: t = 0; break
                    left -= h + bias
                    if left <= 0: break
                    o = loc + q * bias
                if not t: break
            if ground is not None and q.z < -0.05 and (p[2] - ground) / -q.z < dist: t *= 0.45
            acc += wk * t
        out[i] = acc / w
    return out


# --------------------------------------------------------------------------------------------------------------------- GLB
T_COLOR = {'bark': '#5b4636', 'rock': '#85827b', 'snow': '#eef3fa', 'ice': '#a9cfe2', 'soil': '#6b4a32', 'planks': '#9a7650',
           'plaster': '#e9e4da', 'forestfloor': '#4b4a2c', 'grass': '#5d7a34', 'gravel': '#8c857a'}
T_ROUGH = {'snow': 0.75, 'ice': 0.25, 'rock': 0.95}


def write_glb(path, props, images=None, leaf_rough=0.95, cutoff=0.5):
    """props: list of Prop. images: { 'LEAF_x': webp bytes }. Attributes: float positions, 8-bit normals
    (KHR_mesh_quantization, no decoder needed), float UVs in metres for
    T_* materials, 16-bit normalised UVs for LEAF_* atlases, 8-bit linear COLOR_0 (alpha = sway)."""
    images = images or {}; bin_, views, acc, meshes, nodes = bytearray(), [], [], [], []
    mats, mat_ix, texs, imgs = [], {}, [], []

    def view(b, target=None, stride=0):
        while len(bin_) % 4: bin_.append(0)
        v = {'buffer': 0, 'byteOffset': len(bin_), 'byteLength': len(b)}
        if stride: v['byteStride'] = stride
        if target: v['target'] = target
        bin_.extend(b); views.append(v); return len(views) - 1

    def accessor(a, ct, kind, target, norm=False, mm=False):
        d = {'bufferView': view(a.tobytes(), target), 'componentType': ct, 'count': len(a) if kind != 'SCALAR' else a.size, 'type': kind}
        if norm: d['normalized'] = True
        if mm: d['min'] = [float(x) for x in a.min(0)]; d['max'] = [float(x) for x in a.max(0)]
        acc.append(d); return len(acc) - 1

    def normals(N):                                                         # 8 bit per axis are plenty and save 1 MB over the three kits
        a = np.zeros((len(N), 4), np.int8); a[:, :3] = np.round(N * 127)
        acc.append({'bufferView': view(a.tobytes(), 34962, 4), 'componentType': 5120, 'count': len(a), 'type': 'VEC3', 'normalized': True}); return len(acc) - 1

    def material(name):
        if name in mat_ix: return mat_ix[name]
        m = {'name': name, 'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': leaf_rough}}; p = m['pbrMetallicRoughness']
        if name.startswith('T_'):
            lib, _, tint = name[2:].partition('__')
            p['baseColorFactor'] = [round(float(x), 5) for x in hexlin('#' + tint if tint else T_COLOR.get(lib, '#888888'))] + [1]
            p['roughnessFactor'] = T_ROUGH.get(lib, 1.0)
        else:
            if name in images:
                imgs.append({'bufferView': view(images[name]), 'mimeType': 'image/webp', 'name': name.lower()})
                texs.append({'sampler': 0, 'extensions': {'EXT_texture_webp': {'source': len(imgs) - 1}}})
                p['baseColorTexture'] = {'index': len(texs) - 1}
            m.update(alphaMode='MASK', alphaCutoff=cutoff, doubleSided=True)
        mats.append(m); mat_ix[name] = len(mats) - 1
        return mat_ix[name]

    def weld(P, N, uv, C, F):
        """One vertex for all corners that agree in everything (float32 / 8-bit exact); vertices without a triangle go."""
        key = np.concatenate([np.round(P * 1e4), np.round(N * 127), np.round(uv * 8192), C], 1).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first); rank = np.empty(len(order), np.int64); rank[order] = np.arange(len(order)); i = first[order]; F = rank[inv.ravel()][F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
        u = np.unique(F); mp = np.zeros(len(i), np.int64); mp[u] = np.arange(len(u)); i = i[u]; return P[i], N[i], uv[i], C[i], mp[F]

    for pr in props:
        prims = []
        for mname, g in pr.parts.items():
            C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # Blender (x, y, z) -> game (x, z, -y)
            P = (g.P @ C.T).astype(np.float32); N = unit(g.N @ C.T).astype(np.float32)
            uv = g.UV.copy()                                                # tiles: v up (the engine loads them with flipY)
            if mname.startswith('LEAF'): uv[:, 1] = 1 - uv[:, 1]            # atlases in the GLB: glTF's v runs down
            col = (np.clip(g.C, 0, 1) * 255 + 0.5).astype(np.uint8); P, N, uv, col, F = weld(P, N, uv, col, g.F)
            if np.linalg.norm(N, axis=1).min() < 0.9: raise ValueError(f'{pr.name}: vertices without a normal')
            at = {'POSITION': accessor(P, 5126, 'VEC3', 34962, mm=True), 'NORMAL': normals(N)}
            if mname.startswith('LEAF'):
                at['TEXCOORD_0'] = accessor((np.clip(uv, 0, 1) * 65535 + 0.5).astype(np.uint16), 5123, 'VEC2', 34962, True)
            else: at['TEXCOORD_0'] = accessor(uv.astype(np.float32), 5126, 'VEC2', 34962)
            at['COLOR_0'] = accessor(col, 5121, 'VEC4', 34962, True)
            ix = F.ravel(); ix = ix.astype(np.uint16 if len(P) < 65535 else np.uint32)
            prims.append({'attributes': at, 'indices': accessor(ix, 5123 if ix.dtype == np.uint16 else 5125, 'SCALAR', 34963), 'material': material(mname)})
        meshes.append({'name': pr.name, 'primitives': prims}); nodes.append({'name': pr.name, 'mesh': len(meshes) - 1})
    while len(bin_) % 4: bin_.append(0)
    j = {'asset': {'version': '2.0', 'generator': 'Dik Inis nature kit'}, 'scene': 0, 'scenes': [{'nodes': list(range(len(nodes)))}],
         'nodes': nodes, 'meshes': meshes, 'materials': mats, 'accessors': acc, 'bufferViews': views, 'buffers': [{'byteLength': len(bin_)}]}
    if imgs:
        j.update(images=imgs, textures=texs, samplers=[{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}])
    j['extensionsUsed'] = j['extensionsRequired'] = ['KHR_mesh_quantization'] + (['EXT_texture_webp'] if imgs else [])
    js = json.dumps(j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(bin_)))
        f.write(struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(bin_), 0x004E4942) + bytes(bin_))
    tex = sum(len(b) for b in images.values())
    print(f'wrote {path}: {os.path.getsize(path) / 1024:.0f} KB ({tex / 1024:.0f} KB of it leaf textures), {len(props)} nodes, {sum(p.tris for p in props)} tris')
