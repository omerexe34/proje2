"""patch: models a square patch of ground in Blender, wrapped across its borders, and renders it straight from above.

    P = Patch(size=2.0, res=2048, samples=12, seed=3)
    P.ground(height_array, material)                 # periodic height field (row 0 = top)
    P.scatter('stones', templates, inst, material)   # thousands of merged copies; everything near a border is repeated
    out = P.render()                                 # dict of float32 arrays: col, nor, h, ao, mask, aux (row 0 = top)

Blender axes here: x = U, y = V, z = height. Materials are Diffuse BSDFs whose colour comes from node graphs built with `NK`.
"""
import math, os, struct, sys, time
import numpy as np
import bpy
from texkit import F, SCRATCH, lin

THREADS = int(os.environ.get('BKIT_THREADS', '2'))


# ---------------------------------------------------------------- EXR (uncompressed scan lines, written by Blender)
def read_exr(path):
    d = open(path, 'rb').read(); p = 8; ch = []; w = h = 0
    while d[p] != 0:
        e = d.index(b'\0', p); name = d[p:e].decode(); p = e + 1
        e = d.index(b'\0', p); p = e + 1
        size = struct.unpack_from('<i', d, p)[0]; p += 4; v = d[p:p + size]; p += size
        if name == 'channels':
            q = 0
            while v[q] != 0:
                e = v.index(b'\0', q); n = v[q:e].decode(); t = struct.unpack_from('<i', v, e + 1)[0]; ch.append((n, t)); q = e + 17
        elif name == 'compression' and v[0] != 0: raise ValueError('compressed EXR')
        elif name == 'dataWindow': x0, y0, x1, y1 = struct.unpack('<4i', v); w, h = x1 - x0 + 1, y1 - y0 + 1
    p += 1; off = np.frombuffer(d, '<u8', h, p); lens = [2 if t == 1 else 4 for _, t in ch]; row = sum(lens) * w
    raw = np.stack([np.frombuffer(d, np.uint8, row, int(o) + 8) for o in off]); out = {}; q = 0
    for (n, t), l in zip(ch, lens):
        out[n] = raw[:, q:q + l * w].copy().view('<f2' if t == 1 else '<f4').astype(F); q += l * w
    return out


# ---------------------------------------------------------------- node graphs
class NK:
    """Tiny node-graph builder. Sockets go in and out; plain numbers / tuples / '#hex' work as inputs too."""
    def __init__(s, name):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear()

    def new(s, kind, **kw):
        n = s.t.nodes.new(kind)
        for k, v in kw.items(): setattr(n, k, v)
        return n

    def put(s, sock, v):
        if v is None: return
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock); return
        if isinstance(v, str): v = tuple(float(c) for c in lin(v))
        if hasattr(sock.default_value, '__len__'):
            k = len(sock.default_value); v = (v,) * k if np.isscalar(v) else tuple(v); v = v + (1.0,) * (k - len(v))
        sock.default_value = v

    def attr(s, name, out='Vector'):
        return s.new('ShaderNodeAttribute', attribute_name=name).outputs[out]

    def math(s, op, a, b=None, c=None, clamp=False):
        n = s.new('ShaderNodeMath', operation=op, use_clamp=clamp)
        for sock, v in zip(n.inputs, (a, b, c)): s.put(sock, v)
        return n.outputs[0]

    def vmath(s, op, a, b=None, scale=None):
        n = s.new('ShaderNodeVectorMath', operation=op); s.put(n.inputs[0], a)
        if b is not None: s.put(n.inputs[1], b)
        if scale is not None: s.put(n.inputs['Scale'], scale)
        return n.outputs['Value'] if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else n.outputs[0]

    def noise(s, vec, scale, detail=4, rough=.55, dist=0.0, out=0):
        n = s.new('ShaderNodeTexNoise'); s.put(n.inputs['Vector'], vec)
        for k, v in (('Scale', scale), ('Detail', detail), ('Roughness', rough), ('Distortion', dist)): s.put(n.inputs[k], v)
        return n.outputs[out]

    def voronoi(s, vec, scale, feature='F1', out='Distance', rand=1.0):
        n = s.new('ShaderNodeTexVoronoi', feature=feature); s.put(n.inputs['Vector'], vec); s.put(n.inputs['Scale'], scale); s.put(n.inputs['Randomness'], rand)
        return n.outputs[out]

    def ramp(s, x, stops, interp='LINEAR'):
        n = s.new('ShaderNodeValToRGB'); s.put(n.inputs[0], x); r = n.color_ramp; r.interpolation = interp
        while len(r.elements) < len(stops): r.elements.new(.5)
        for e, (p, c) in zip(r.elements, stops):
            e.position = p; e.color = (*(lin(c) if isinstance(c, str) else (c,) * 3 if np.isscalar(c) else c), 1)
        return n.outputs[0]

    def rng(s, x, a, b, c=0.0, d=1.0, smooth=True):
        n = s.new('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR')
        for k, v in zip(range(5), (x, a, b, c, d)): s.put(n.inputs[k], v)
        return n.outputs[0]

    def mix(s, a, b, t, mode='MIX'):
        n = s.new('ShaderNodeMix', data_type='RGBA', blend_type=mode, clamp_factor=True)
        s.put(n.inputs[0], t); s.put(n.inputs[6], a); s.put(n.inputs[7], b); return n.outputs[2]

    def scale(s, col, f): return s.vmath('SCALE', col, scale=f)

    def bump(s, h, dist, strength=1.0, normal=None):
        n = s.new('ShaderNodeBump'); s.put(n.inputs['Height'], h); s.put(n.inputs['Distance'], dist); s.put(n.inputs['Strength'], strength); s.put(n.inputs['Normal'], normal)
        return n.outputs[0]

    def finish(s, color, normal=None, mask=(0, 0, 0), aux=None):
        """mask: class weights written to the mask pass; aux: optional extra colour pass."""
        b = s.new('ShaderNodeBsdfDiffuse'); s.put(b.inputs['Color'], color); s.put(b.inputs['Normal'], normal)
        o = s.new('ShaderNodeOutputMaterial'); s.t.links.new(b.outputs[0], o.inputs[0])
        g = s.new('ShaderNodeNewGeometry'); z = s.new('ShaderNodeSeparateXYZ'); s.t.links.new(g.outputs['Position'], z.inputs[0])
        s.put(s.new('ShaderNodeOutputAOV', aov_name='hgt').inputs['Value'], z.outputs[2])
        s.put(s.new('ShaderNodeOutputAOV', aov_name='mask').inputs['Color'], mask)
        if aux is not None: s.put(s.new('ShaderNodeOutputAOV', aov_name='aux').inputs['Color'], aux)
        return s.m


# ---------------------------------------------------------------- meshes
def make_mesh(name, V, faces, mat, smooth=True, **attrs):
    """V (n,3); faces: (m,3) or (m,4) array or a list of such arrays. attrs: per-vertex arrays (n,), (n,3)."""
    faces = [np.asarray(f, np.int32) for f in (faces if isinstance(faces, list) else [faces]) if len(f)]
    me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', np.asarray(V, F).ravel())
    loops = np.concatenate([f.ravel() for f in faces]); tot = np.concatenate([np.full(len(f), f.shape[1]) for f in faces])
    me.loops.add(len(loops)); me.loops.foreach_set('vertex_index', loops)
    me.polygons.add(len(tot)); me.polygons.foreach_set('loop_start', (np.cumsum(tot) - tot).astype(np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', np.full(len(tot), bool(smooth)))
    for k, a in attrs.items():
        a = np.asarray(a, F); t = me.attributes.new(k, 'FLOAT' if a.ndim == 1 else 'FLOAT_VECTOR', 'POINT')
        t.data.foreach_set('value' if a.ndim == 1 else 'vector', a.ravel())
    if mat: me.materials.append(mat)
    o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o); return o


def rot_xyz(rx, ry, rz):
    """Rotation matrices (k,3,3), applied in the order x, y, z."""
    rx, ry, rz = np.broadcast_arrays(*(np.asarray(a, float) for a in (rx, ry, rz)))
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    return np.stack([np.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], -1),
                     np.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], -1),
                     np.stack([-sy, cy * sx, cy * cx], -1)], -2)


def tilt_to(normals, rz):
    """Rotations that spin about z by rz, then tilt z onto the given unit normals (k,3)."""
    n = np.asarray(normals, float); z = np.array([0, 0, 1.0]); v = np.cross(np.broadcast_to(z, n.shape), n); c = n[:, 2]
    K = np.zeros((len(n), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
    T = np.eye(3) + K + K @ K / (1 + c)[:, None, None]
    return T @ rot_xyz(0, 0, rz)


def icosphere(sub):
    import bmesh
    bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    V = np.array([v.co for v in bm.verts]); f = np.array([[v.index for v in p.verts] for p in bm.faces]); bm.free(); return V, f


def vnoise(P, seed, scale=1.0, octaves=3):
    """Smooth value-ish noise for points (n,3), about -1..1 (sum of random plane waves)."""
    rng = np.random.default_rng(seed); out = 0; amp = 1; tot = 0
    for o in range(octaves):
        k = rng.normal(size=(7, 3)) * scale * 2 ** o; ph = rng.random(7) * 6.283
        out = out + amp * np.sin(P @ k.T + ph).sum(1) / 3.0; tot += amp; amp *= .5
    return out / tot


def stone(seed, sub=4, planes=14, sharp=26.0, flat=.7, elong=1.25, rough=.03, spread=.22):
    """Angular stone of about unit radius: a sphere cut by random planes (soft minimum keeps the edges slightly worn)."""
    rng = np.random.default_rng(seed); V, f = icosphere(sub)
    n = rng.normal(size=(planes, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
    for _ in range(30):                                                         # spread the cutting planes evenly
        d = n[:, None] - n[None]; r = np.linalg.norm(d, axis=2) + np.eye(planes) * 9; n += (d / r[..., None] ** 3).sum(1) * .02; n /= np.linalg.norm(n, axis=1, keepdims=True)
    h = .78 + rng.normal(size=planes) * spread * .6; c = np.maximum(V @ n.T, 1e-3) / np.clip(h, .45, 1.2)
    r = 1 / (np.log(np.exp(c * sharp).sum(1)) / sharp); P = V * np.minimum(r, 1.25)[:, None]
    P += V * (vnoise(V, seed + 9, 3.0, 4) * rough)[:, None]
    P *= np.array([elong ** .5, 1 / elong ** .5, flat]); return P / np.abs(P[:, :2]).max(), f


def pebble(seed, sub=3, flat=.6, elong=1.25, lump=.12):
    """Water-worn stone of about unit radius."""
    rng = np.random.default_rng(seed); V, f = icosphere(sub); p = 2.3 + rng.random() * .7
    P = np.sign(V) * np.abs(V) ** (2 / p); P = V * np.linalg.norm(P, axis=1, keepdims=True) ** .6
    P = P * (1 + vnoise(V, seed + 5, 1.3, 2) * lump)[:, None]; P *= np.array([elong ** .5, 1 / elong ** .5, flat]); return P / np.abs(P[:, :2]).max(), f


def tube(path, radii, segs=6, cap=True):
    """Tapered tube along a polyline (n,3)."""
    P = np.asarray(path, float); n = len(P); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    up = np.array([0, 0, 1.0]); A = np.cross(T, up); bad = np.linalg.norm(A, axis=1) < 1e-3; A[bad] = [1, 0, 0]; A /= np.linalg.norm(A, axis=1, keepdims=True); B = np.cross(A, T)
    a = np.arange(segs) * 2 * np.pi / segs; R = np.broadcast_to(np.asarray(radii, float), (n,))
    V = (P[:, None] + (A[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]) * R[:, None, None]).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(segs), indexing='ij'); k = (j + 1) % segs
    f = np.stack([i * segs + j, i * segs + k, (i + 1) * segs + k, (i + 1) * segs + j], -1).reshape(-1, 4)
    if cap:
        m = len(V); V = np.vstack([V, P[:1], P[-1:]]); j = np.arange(segs); k = (j + 1) % segs; z = (n - 1) * segs
        f = np.vstack([f, np.stack([k, j, np.full(segs, m), np.full(segs, m)], 1), np.stack([z + j, z + k, np.full(segs, m + 1), np.full(segs, m + 1)], 1)])
        q = f[f[:, 2] != f[:, 3]]; t = f[f[:, 2] == f[:, 3]][:, :3]; return V, [q, t]
    return V, [f]


# ---------------------------------------------------------------- the patch
class Patch:
    def __init__(s, size, res=1024, samples=16, margin=.25, ao=.1, seed=1):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        s.size, s.res, s.margin, s.seed = size, res, margin, seed; s.t0 = time.time(); s.tris = 0
        sc = s.sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = samples
        sc.cycles.use_adaptive_sampling = False; sc.cycles.use_denoising = False; sc.cycles.seed = seed
        sc.render.threads_mode = 'FIXED'; sc.render.threads = THREADS; sc.render.resolution_x = sc.render.resolution_y = res
        for k in ('max_bounces', 'diffuse_bounces', 'glossy_bounces', 'transmission_bounces'): setattr(sc.cycles, k, 0)
        sc.cycles.pixel_filter_type = 'BLACKMAN_HARRIS'; sc.cycles.filter_width = 1.5
        w = sc.world = bpy.data.worlds.new('w'); w.light_settings.distance = ao or .1
        cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); cam.data.type = 'ORTHO'; cam.data.ortho_scale = size
        cam.location = (size / 2, size / 2, 5); cam.data.clip_end = 20; sc.collection.objects.link(cam); sc.camera = cam
        i = sc.render.image_settings; i.media_type = 'MULTI_LAYER_IMAGE'; i.file_format = 'OPEN_EXR_MULTILAYER'; i.color_depth = '32'; i.exr_codec = 'NONE'; i.use_exr_interleave = True
        vl = sc.view_layers[0]; vl.use_pass_normal = vl.use_pass_diffuse_color = True; vl.use_pass_ambient_occlusion = bool(ao); vl.use_pass_combined = False
        for n, t in (('hgt', 'VALUE'), ('mask', 'COLOR'), ('aux', 'COLOR')): a = vl.aovs.add(); a.name = n; a.type = t

    def ground(s, H, mat, n=None, **attrs):
        """Periodic height field, repeated `margin` beyond the tile. attrs: extra (n,n) or (n,n,3) arrays as vertex attributes."""
        from texkit import resize
        n = n or H.shape[0]; H = resize(H, n) if H.shape[0] != n else H; m = int(math.ceil(s.margin / s.size * n)) + 1
        j = np.arange(-m, n + m + 1); x = (j + .5) * s.size / n; X, Y = np.meshgrid(x, s.size - x)
        ix = np.ix_(j % n, j % n); V = np.stack([X, Y, H[ix]], -1).reshape(-1, 3); k = len(j)
        a = (np.arange(k - 1)[:, None] * k + np.arange(k - 1)[None]).ravel(); f = np.stack([a, a + k, a + k + 1, a + 1], 1)
        at = {q: (resize(v, n)[ix]).reshape(-1, *v.shape[2:]) for q, v in attrs.items()}
        s.tris += 2 * len(f); s.H = H
        return make_mesh('ground', V, f, mat, True, loc=V, **at)

    def height_at(s, xy, H=None):
        from scipy import ndimage as ndi
        H = s.H if H is None else H; n = H.shape[0]
        return ndi.map_coordinates(H, [(1 - xy[:, 1] / s.size) * n - .5, xy[:, 0] / s.size * n - .5], order=1, mode='grid-wrap')

    def scatter(s, name, templates, inst, mat, smooth=True):
        """templates: [(V, F, optional dict of per-vertex arrays)]; inst: t (k,) template index, p (k,3), R (k,3,3), s (k,) or (k,3),
        plus per-instance attributes (k,) or (k,3), e.g. col, seed. Adds the wrapped copies. Vertex attributes: loc = scaled local
        coordinates shifted by the seed, plus everything given."""
        k = len(inst['p']); t = np.asarray(inst.get('t', np.zeros(k, int))); S = np.asarray(inst.get('s', np.ones(k)), float)
        S = np.repeat(S[:, None], 3, 1) if S.ndim == 1 else S; R = inst.get('R'); R = np.broadcast_to(np.eye(3), (k, 3, 3)) if R is None else R
        seed = np.asarray(inst.get('seed', np.arange(k) * 1.37), float); p = np.asarray(inst['p'], float)
        extra = {q: np.asarray(v, F) for q, v in inst.items() if q not in ('t', 'p', 'R', 's')}; extra['seed'] = seed.astype(F)
        rad = np.array([np.linalg.norm(T[0], axis=1).max() for T in templates])[t] * S.max(1); Vs, Fs, At, off = [], {3: [], 4: []}, {}, 0
        for ti, T in enumerate(templates):
            V, fs = np.asarray(T[0], float), T[1]; fs = fs if isinstance(fs, list) else [fs]; pv = T[2] if len(T) > 2 else {}
            sel = np.where(t == ti)[0]
            if not len(sel): continue
            ids, pos = [], []
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    q = p[sel] + [ox * s.size, oy * s.size, 0]; r = rad[sel] + s.margin
                    ok = (q[:, 0] > -r) & (q[:, 0] < s.size + r) & (q[:, 1] > -r) & (q[:, 1] < s.size + r); ids.append(sel[ok]); pos.append(q[ok])
            ids = np.concatenate(ids); pos = np.concatenate(pos); m = len(ids); nv = len(V)
            L = V[None] * S[ids][:, None]; W = np.einsum('kij,knj->kni', R[ids], L) + pos[:, None]; Vs.append(W.reshape(-1, 3))
            for f in fs:
                if len(f): f = np.asarray(f); Fs[f.shape[1]].append((f[None] + (np.arange(m) * nv)[:, None, None] + off).reshape(-1, f.shape[1])); s.tris += len(f) * m * (f.shape[1] - 2)
            off += nv * m; sh = np.stack([np.sin(seed[ids] * 12.9) * 43, np.sin(seed[ids] * 7.1 + 1) * 37, np.sin(seed[ids] * 3.7 + 2) * 41], 1)
            At.setdefault('loc', []).append((L + sh[:, None]).reshape(-1, 3))
            for q, v in extra.items(): At.setdefault(q, []).append(np.repeat(v[ids], nv, 0))
            for q, v in pv.items(): At.setdefault(q, []).append(np.tile(np.asarray(v, F), (m,) + (1,) * (np.ndim(v) - 1)))
        fs = [np.concatenate(v) for v in Fs.values() if v]
        return make_mesh(name, np.concatenate(Vs), fs, mat, smooth, **{q: np.concatenate(v) for q, v in At.items()})

    def render(s, tag='patch', keep=False):
        path = os.path.join(SCRATCH, f'_{tag}_{os.getpid()}.exr'); s.sc.render.filepath = path; t = time.time()
        out = os.dup(1); null = os.open(os.devnull, os.O_WRONLY); sys.stdout.flush(); os.dup2(null, 1)   # Cycles is chatty
        try: bpy.ops.render.render(write_still=True)
        finally: os.dup2(out, 1); os.close(null); os.close(out)
        e = read_exr(path); keep or os.remove(path); g = lambda pre, ax: np.stack([next(v for k, v in e.items() if k.endswith(f'{pre}.{a}')) for a in ax], -1)
        try: h = next(v for k, v in e.items() if '.hgt.' in k)
        except StopIteration: raise KeyError(sorted(e))
        r = dict(col=g('Diffuse Color', 'RGB'), nor=g('Normal', 'XYZ'), h=h, mask=g('mask', 'RGB'), aux=g('aux', 'RGB'))
        if s.sc.view_layers[0].use_pass_ambient_occlusion: r['ao'] = g('Ambient Occlusion', 'RGB')[..., 0]
        print(f'{tag}: {s.tris / 1e6:.2f} M tris, build {t - s.t0:.1f}s, render {time.time() - t:.1f}s', flush=True)
        return r


def save(tag, out):
    """Render passes cached between the render and the grading step."""
    os.makedirs(SCRATCH, exist_ok=True); np.savez(os.path.join(SCRATCH, f'{tag}.npz'), **{k: v.astype(np.float16 if k != 'h' else F) for k, v in out.items()})


def load(tag):
    d = np.load(os.path.join(SCRATCH, f'{tag}.npz')); return {k: d[k].astype(F) for k in d.files}
