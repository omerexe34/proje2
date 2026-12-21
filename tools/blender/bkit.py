"""Small helper kit shared by the Blender model generators (run with a Python that has `bpy`, version 5.x).

Conventions: metres, Blender Z-up, forward = +X, the game camera looks from -Y (Blender "Front" view), so a rider or
bike faces right in the front view. The glTF exporter turns this into the game's axes: X forward, Y up, Z to camera.
"""
import math, os, sys, time
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix, Quaternion

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
THREADS = int(os.environ.get('BKIT_THREADS', '2'))      # the machine is shared: keep Cycles on two threads


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.device = 'CPU'
    s.render.threads_mode = 'FIXED'
    s.render.threads = THREADS
    s.world = bpy.data.worlds.new('World')
    return s


def mat(name, color=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, **kw):
    """Principled material. color is linear RGB or '#rrggbb' (sRGB). Extra keys: emission, emission_strength, coat, sheen, alpha."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*lin(color), 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    if 'emission' in kw:
        b.inputs['Emission Color'].default_value = (*lin(kw['emission']), 1)
        b.inputs['Emission Strength'].default_value = kw.get('emission_strength', 1.0)
    if 'coat' in kw: b.inputs['Coat Weight'].default_value = kw['coat']
    if 'sheen' in kw: b.inputs['Sheen Weight'].default_value = kw['sheen']
    if 'alpha' in kw: b.inputs['Alpha'].default_value = kw['alpha']
    m.diffuse_color = (*lin(color), 1)
    return m


def lin(c):
    if isinstance(c, str):
        c = c.lstrip('#')
        c = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c)
    return tuple(c[:3])


def obj_from(name, verts, faces, material=None, smooth=True, uvs=None, parent=None):
    """verts: (n,3); faces: list of index tuples; uvs: per-loop (sum(len(f)),2)."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    if uvs is not None:
        lay = me.uv_layers.new(name='UVMap')
        lay.data.foreach_set('uv', np.asarray(uvs, dtype=np.float32).ravel())
    if material: me.materials.append(material)
    me.validate(); me.update()
    if smooth: me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    if parent: o.parent = parent
    return o


def empty(name, loc=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = 0.05
    o.location = loc
    bpy.context.collection.objects.link(o)
    if parent: o.parent = parent
    return o


def catmull(pts, n=8, closed=False):
    """Dense Catmull-Rom (centripetal enough for tubes) through pts; returns (m,k) array."""
    P = np.asarray(pts, float)
    m = len(P)
    out = []
    rng = range(m if closed else m - 1)
    for i in rng:
        p1, p2 = P[i], P[(i + 1) % m]
        p0 = P[(i - 1) % m] if closed or i > 0 else 2 * p1 - p2
        p3 = P[(i + 2) % m] if closed or i + 2 < m else 2 * p2 - p1
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    if not closed: out.append(P[-1])
    return np.array(out)


def frames(path, up=(0, 0, 1)):
    """Rotation-minimising frames (tangent, normal, binormal) along a polyline."""
    P = np.asarray(path, float)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    up = np.asarray(up, float)
    n = up - T[0] * up.dot(T[0])
    if np.linalg.norm(n) < 1e-4:
        n = np.array([1.0, 0, 0]) - T[0] * T[0][0]
    N = [n / np.linalg.norm(n)]
    for i in range(1, len(P)):
        v = N[-1] - T[i] * N[-1].dot(T[i])
        N.append(v / (np.linalg.norm(v) + 1e-12))
    N = np.array(N)
    return T, N, np.cross(T, N)


def loft(name, path, radii, segs=16, material=None, up=(0, 0, 1), caps=True, power=2.0, profile=None, uv_scale=1.0, parent=None):
    """Sweeps a (super)elliptic section along path. radii: scalar, (n,) or (n,2) = (along normal, along binormal).
    power > 2 gives squarer sections (hydroformed tubes). profile: optional (k,2) unit section instead."""
    P = np.asarray(path, float)
    n = len(P)
    R = np.broadcast_to(np.asarray(radii, float).reshape(-1, 1) if np.ndim(radii) == 1 else np.asarray(radii, float), (n, 2)) if np.ndim(radii) else np.full((n, 2), float(radii))
    T, N, B = frames(P, up)
    if profile is None:
        a = np.linspace(0, 2 * math.pi, segs, endpoint=False)
        c, s = np.cos(a), np.sin(a)
        prof = np.stack([np.sign(c) * np.abs(c) ** (2 / power), np.sign(s) * np.abs(s) ** (2 / power)], 1)
    else:
        prof = np.asarray(profile, float); segs = len(prof)
    V = (P[:, None] + N[:, None] * (prof[None, :, :1] * R[:, None, :1]) + B[:, None] * (prof[None, :, 1:] * R[:, None, 1:])).reshape(-1, 3)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.vstack([prof, prof[:1]]) * R.mean(0), axis=0), axis=1))])
    F, U = [], []
    for i in range(n - 1):
        for j in range(segs):
            k = (j + 1) % segs
            F.append((i * segs + j, i * segs + k, (i + 1) * segs + k, (i + 1) * segs + j))
            U += [(per[j], L[i]), (per[j + 1], L[i]), (per[j + 1], L[i + 1]), (per[j], L[i + 1])]
    if caps:
        F.append(tuple(range(segs))[::-1]); U += [tuple(prof[j] * R[0]) for j in range(segs)][::-1]
        F.append(tuple((n - 1) * segs + j for j in range(segs))); U += [tuple(prof[j] * R[-1]) for j in range(segs)]
    o = obj_from(name, V, F, material, True, np.array(U) * uv_scale, parent)
    fix_normals(o)
    return o


def revolve(name, profile, segs=32, material=None, axis='Y', smooth=True, parent=None):
    """Lathe: profile is a list of (radius, height). axis is the spin axis ('Y' = across the bike: wheels, hubs, rotors)."""
    prof = np.asarray(profile, float)
    a = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    V = []
    for r, h in prof:
        c, s = r * np.cos(a), r * np.sin(a)
        z = np.full(segs, h)
        V.append(np.stack({'Y': (c, z, s), 'Z': (c, s, z), 'X': (z, c, s)}[axis], 1))
    V = np.concatenate(V)
    F, U = [], []
    n = len(prof)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))])
    for i in range(n - 1):
        for j in range(segs):
            k = (j + 1) % segs
            F.append((i * segs + j, i * segs + k, (i + 1) * segs + k, (i + 1) * segs + j))
            r = max(prof[i][0], prof[i + 1][0])
            u0, u1 = r * a[j], r * (a[j] + 2 * math.pi / segs)
            U += [(u0, L[i]), (u1, L[i]), (u1, L[i + 1]), (u0, L[i + 1])]
    o = obj_from(name, V, F, material, smooth, np.array(U), parent)
    merge_doubles(o); fix_normals(o)
    return o


def merge_doubles(o, dist=1e-6):
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-7)
    bm.to_mesh(o.data); bm.free(); o.data.update()


def fix_normals(o):
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data); bm.free(); o.data.update()


def select(*objs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def modifier(o, kind, apply=True, **kw):
    m = o.modifiers.new(kind.lower(), kind)
    for k, v in kw.items(): setattr(m, k, v)
    if apply:
        select(o)
        bpy.ops.object.modifier_apply(modifier=m.name)
    return o


def auto_smooth(o, angle=35):
    """Marks edges sharper than angle (degrees) as sharp, so hard-surface parts shade correctly in glTF."""
    select(o)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle))
    return o


def bevel(o, width=0.002, segments=2, angle=35):
    return modifier(o, 'BEVEL', width=width, segments=segments, limit_method='ANGLE', angle_limit=math.radians(angle), harden_normals=False)


def box(name, size, loc=(0, 0, 0), material=None, bevel_w=0.0, segs=2, parent=None):
    x, y, z = (s / 2 for s in size)
    V = [(sx * x, sy * y, sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    U = []
    for f in F:                                    # UVs in metres, projected along the dominant axis
        P = np.array([V[i] for i in f]); ax = int(np.argmin(np.ptp(P, axis=0)))
        U += [tuple(p[[i for i in range(3) if i != ax]]) for p in P]
    o = obj_from(name, V, F, material, False, np.array(U), parent)
    fix_normals(o); o.location = loc
    if bevel_w: bevel(o, bevel_w, segs)
    return o


def join(name, objs):
    objs = [o for o in objs if o]
    select(*objs)
    bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name; o.data.name = name
    return o


def apply_transform(o, loc=True, rot=True, scale=True):
    select(o)
    bpy.ops.object.transform_apply(location=loc, rotation=rot, scale=scale)


def tri_count(objs=None):
    n = 0
    for o in objs or bpy.context.scene.objects:
        if o.type == 'MESH':
            o.data.calc_loop_triangles(); n += len(o.data.loop_triangles)
    return n


def bake_ao_vertex(objs, samples=48, dist=0.6, strength=1.0, layer='Color'):
    """Cheap ambient occlusion into a vertex-colour layer (ray cast against all objs + ground plane at z=0)."""
    from mathutils.bvhtree import BVHTree
    rng = np.random.default_rng(7)
    d = rng.normal(size=(samples, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    V, F, off = [], [], 0
    for o in objs:
        M = o.matrix_world
        V += [M @ v.co for v in o.data.vertices]
        F += [tuple(i + off for i in p.vertices) for p in o.data.polygons]
        off += len(o.data.vertices)
    bvh = BVHTree.FromPolygons(V, F)
    for o in objs:
        M, N3 = o.matrix_world, o.matrix_world.to_3x3().inverted().transposed()
        ao = np.ones(len(o.data.vertices))
        for i, v in enumerate(o.data.vertices):
            n = (N3 @ v.normal).normalized(); p = M @ v.co + n * 0.004; hit = 0.0; w = 0.0
            for q in d:
                q = Vector(q)
                c = q.dot(n)
                if c < 0: q = -q; c = -c
                w += c
                loc, _, _, t = bvh.ray_cast(p, q, dist)
                if t is not None: hit += c * (1 - t / dist)
                elif q.z < 0 and p.z / -q.z < dist: hit += c * (1 - (p.z / -q.z) / dist) * 0.8
            ao[i] = max(0.0, 1 - strength * hit / max(w, 1e-6))
        me = o.data
        lay = me.color_attributes.get(layer) or me.color_attributes.new(name=layer, type='BYTE_COLOR', domain='CORNER')
        old = np.ones(len(me.loops) * 4, dtype=np.float32)
        if lay.data and len(lay.data) == len(me.loops): lay.data.foreach_get('color', old)
        vi = np.empty(len(me.loops), dtype=np.int32); me.loops.foreach_get('vertex_index', vi)
        old = old.reshape(-1, 4)
        if old[:, :3].max() == 0: old[:, :3] = 1
        old[:, :3] *= ao[vi][:, None]; old[:, 3] = 1
        lay.data.foreach_set('color', old.ravel().astype(np.float32))
        me.color_attributes.active_color = lay


def export_glb(path, objs=None, skins=False, morphs=False, image='WEBP', quality=88, apply=True, tangents=False):
    """Exports objs (with their children), or the whole scene, to an absolute or repo-relative path."""
    path = path if os.path.isabs(path) else os.path.join(ROOT, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    def pick(o):
        o.hide_set(False); o.select_set(True)
        for c in o.children: pick(c)
    for o in objs or [o for o in bpy.context.scene.objects if o.parent is None and o.type in {'MESH', 'EMPTY', 'ARMATURE'}]: pick(o)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_yup=True, export_apply=apply,
                              export_animations=False, export_skins=skins, export_morph=morphs, export_tangents=tangents,
                              export_image_format=image, export_image_quality=quality, export_cameras=False, export_lights=False,
                              export_vertex_color='ACTIVE', export_all_vertex_colors=False, export_extras=False)
    print(f'exported {path}: {os.path.getsize(path) / 1024:.0f} KB, {tri_count()} tris in scene')


def preview(path, cams=('side', 'front34'), samples=16, size=(640, 480), target=None, dist=None, denoise=False):
    """Quick Cycles contact sheet of the current scene. cams: names below or (azimuth, elevation) in degrees."""
    from PIL import Image
    s = bpy.context.scene
    pre = {'side': (0, 6), 'other': (180, 6), 'front34': (48, 14), 'rear34': (-48, 14), 'front': (90, 6), 'rear': (-90, 6), 'top': (0, 85)}
    pts = np.array([list(o.matrix_world @ Vector(c)) for o in s.objects if o.type == 'MESH' and not o.hide_render for c in o.bound_box])
    lo, hi = pts.min(0), pts.max(0); ctr = Vector(target) if target else Vector((lo + hi) / 2); R = dist or np.linalg.norm(hi - lo) / 2
    cam = bpy.data.objects.new('_cam', bpy.data.cameras.new('_cam')); cam.data.lens = 60; s.collection.objects.link(cam); s.camera = cam
    sun = bpy.data.objects.new('_sun', bpy.data.lights.new('_sun', 'SUN')); sun.data.energy = 3.2; sun.data.angle = 0.05
    sun.rotation_euler = (math.radians(42), math.radians(-24), 0); s.collection.objects.link(sun)
    s.world.use_nodes = True; bg = s.world.node_tree.nodes.get('Background') or s.world.node_tree.nodes.new('ShaderNodeBackground')
    bg.inputs[0].default_value = (0.55, 0.68, 0.85, 1); bg.inputs[1].default_value = 0.7
    s.render.resolution_x, s.render.resolution_y = size; s.cycles.samples = samples; s.cycles.use_denoising = denoise
    s.view_settings.view_transform = 'AgX'
    ims = []
    for i, c in enumerate(cams):
        az, el = (math.radians(v) for v in (pre[c] if isinstance(c, str) else c))
        d = R * 3.6
        cam.location = ctr + Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * d
        cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()
        f = f'{path}.{i}.png'; s.render.filepath = f
        bpy.ops.render.render(write_still=True)
        ims.append(Image.open(f).convert('RGB')); os.remove(f)
    k = math.ceil(math.sqrt(len(ims))); sheet = Image.new('RGB', (size[0] * k, size[1] * math.ceil(len(ims) / k)))
    for i, im in enumerate(ims): sheet.paste(im, ((i % k) * size[0], (i // k) * size[1]))
    sheet.save(path)
    for o in (cam, sun): bpy.data.objects.remove(o)
    print('preview', path)
