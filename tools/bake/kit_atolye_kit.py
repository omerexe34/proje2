"""Shapes and surfaces for the workshop (kit_atolye.py): boxes, turned parts, bent tubes, plates cut from sheet, and materials made of noise.
Axes: x right, y into the room (away from the camera), z up; metres."""
import math
import numpy as np
import bpy, bmesh
from mathutils import Matrix, Vector

MATS = {}


# ---- surfaces ------------------------------------------------------------------------------------------------------------
class Nodes:
    """Short way to write a node graph."""
    def __init__(s, m): s.t = m.node_tree; s.N = s.t.nodes; s.L = s.t.links

    def new(s, kind, **k):
        n = s.N.new('ShaderNode' + kind)
        for a, v in k.items(): setattr(n, a, v)
        return n

    def put(s, sock, v):
        if v is None: return
        if hasattr(v, 'is_linked') or isinstance(v, bpy.types.NodeSocket): s.L.new(v, sock)
        elif isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == 'RGBA': sock.default_value = (*v, 1)
        else: sock.default_value = v

    def pos(s): return s.new('TexCoord').outputs['Object']

    def world(s): return s.new('NewGeometry').outputs['Position']

    def scale(s, v, k, rot=(0, 0, 0), move=(0, 0, 0)):
        n = s.new('Mapping'); s.put(n.inputs['Vector'], v); n.inputs['Scale'].default_value = k if isinstance(k, tuple) else (k, k, k); n.inputs['Rotation'].default_value = rot; n.inputs['Location'].default_value = move; return n.outputs[0]

    def noise(s, v, scale=5.0, detail=4.0, rough=0.55, warp=0.0):
        n = s.new('TexNoise'); s.put(n.inputs['Vector'], v); n.inputs['Scale'].default_value = scale; n.inputs['Detail'].default_value = detail; n.inputs['Roughness'].default_value = rough; n.inputs['Distortion'].default_value = warp; return n.outputs['Factor']

    def cells(s, v, scale=5.0, feature='F1', out='Distance'):
        n = s.new('TexVoronoi', feature=feature); s.put(n.inputs['Vector'], v); n.inputs['Scale'].default_value = scale; return n.outputs[out]

    def ramp(s, v, *stops):
        n = s.new('ValToRGB'); s.put(n.inputs[0], v); e = n.color_ramp.elements
        while len(e) < len(stops): e.new(0.5)
        for q, (p, c) in zip(e, stops): q.position = p; q.color = (*c, 1) if isinstance(c, (tuple, list)) else (c, c, c, 1)
        return n.outputs[0]

    def range(s, v, a, b, c, d):
        n = s.new('MapRange'); s.put(n.inputs[0], v)
        for i, q in enumerate((a, b, c, d)): n.inputs[i + 1].default_value = q
        return n.outputs[0]

    def math(s, op, a, b=0.0, clamp=False):
        n = s.new('Math', operation=op, use_clamp=clamp); s.put(n.inputs[0], a); s.put(n.inputs[1], b); return n.outputs[0]

    def mix(s, k, a, b, how='MIX'):
        n = s.new('Mix', data_type='RGBA', blend_type=how); s.put(n.inputs[0], k); s.put(n.inputs[6], a); s.put(n.inputs[7], b); return n.outputs[2]

    def bump(s, h, strength=0.3, dist=0.004, normal=None):
        n = s.new('Bump'); s.put(n.inputs['Height'], h); n.inputs['Strength'].default_value = strength; n.inputs['Distance'].default_value = dist
        if normal is not None: s.put(n.inputs['Normal'], normal)
        return n.outputs[0]

    def split(s, v): n = s.new('SeparateXYZ'); s.put(n.inputs[0], v); return n.outputs


def material(name, color=(0.5, 0.5, 0.5), rough=0.5, metal=0.0, coat=0.0, fn=None, spec=0.5, **more):
    """fn(nodes) → dict with replaced inputs of the surface: color, rough, normal, metal …"""
    if name in MATS: return MATS[name]
    m = bpy.data.materials.new(name); m.use_nodes = True; n = Nodes(m); b = next(q for q in n.N if q.type == 'BSDF_PRINCIPLED'); q = dict(color=color, rough=rough, metal=metal, coat=coat, spec=spec, **more)
    if fn: q.update(fn(n) or {})
    for k, v in q.items(): n.put(b.inputs[dict(color='Base Color', rough='Roughness', metal='Metallic', normal='Normal', coat='Coat Weight', coat_rough='Coat Roughness', spec='Specular IOR Level', glass='Transmission Weight', ior='IOR', sheen='Sheen Weight', glow='Emission Color', power='Emission Strength', sub='Subsurface Weight', alpha='Alpha', aniso='Anisotropic')[k]], v)
    MATS[name] = m; return m


def light(name, color, power):
    if name in MATS: return MATS[name]
    m = bpy.data.materials.new(name); m.use_nodes = True; n = Nodes(m); n.N.clear(); e = n.new('Emission'); n.put(e.inputs[0], color); n.put(e.inputs[1], power); n.L.new(e.outputs[0], n.new('OutputMaterial').inputs[0]); MATS[name] = m; return m


# ---- shapes --------------------------------------------------------------------------------------------------------------
KEEP = {}      # name → how the object goes into the game: 'full', 'box', '' (only painted on what is behind it)


def add(name, V, F, mat, smooth=False, keep='', at=None, rot=None, uv=None):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F]); me.validate(); me.update(); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    if mat: me.materials.append(mat)
    if smooth:
        for p in me.polygons: p.use_smooth = True
    if uv is not None:
        l = me.uv_layers.new(name='uv'); a = np.asarray(uv, np.float32)[[i for p in me.polygons for i in p.vertices]]; l.data.foreach_set('uv', a.reshape(-1))
    place(o, at, rot); KEEP[o.name] = keep; return o


def place(o, at=None, rot=None):
    M = Matrix.Identity(4)
    if rot is not None:
        for a, ax in zip(rot, 'XYZ'): M = Matrix.Rotation(math.radians(a), 4, ax) @ M
    if at is not None: M = Matrix.Translation(at) @ M
    o.matrix_world = M @ o.matrix_world; return o


def bevel(o, w, n=2, angle=40):
    m = o.modifiers.new('b', 'BEVEL'); m.width = w; m.segments = n; m.limit_method = 'ANGLE'; m.angle_limit = math.radians(angle); m.harden_normals = False
    for p in o.data.polygons: p.use_smooth = True
    o.data.set_sharp_from_angle(angle=math.radians(50)); return o


def box(name, x0, x1, y0, y1, z0, z1, mat, b=0.003, keep='', at=None, rot=None):
    V = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]; F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]; o = add(name, V, F, mat, keep=keep, at=at, rot=rot); return bevel(o, b) if b else o


def lathe(name, P, mat, n=40, at=None, rot=None, keep='', smooth=True, closed=False, cap=True):
    """P: (radius, height) from bottom to top, turned about z."""
    V = []; F = []; m = len(P)
    for i in range(n):
        a = 2 * math.pi * i / n; V += [(r * math.cos(a), r * math.sin(a), z) for r, z in P]
    for i in range(n):
        j = (i + 1) % n
        for k in range(m if closed else m - 1): q = (k + 1) % m; F.append((i * m + k, j * m + k, j * m + q, i * m + q))
    if cap and not closed:
        if P[0][0] > 1e-6: F.append(tuple(i * m for i in range(n))[::-1])
        if P[-1][0] > 1e-6: F.append(tuple(i * m + m - 1 for i in range(n)))
    o = add(name, V, F, mat, smooth, keep, at, rot)
    if smooth: o.data.set_sharp_from_angle(angle=math.radians(35))
    return o


def frame_along(P, closed=False):
    P = [Vector(p) for p in P]; n = len(P); T = [((P[(i + 1) % n] if closed or i < n - 1 else P[i]) - (P[i - 1] if closed or i > 0 else P[i])).normalized() for i in range(n)]; u = Vector((0, 0, 1)) if abs(T[0].z) < 0.9 else Vector((1, 0, 0)); U = []
    for t in T: u = (u - t * u.dot(t)).normalized(); U.append(u.copy())
    return P, T, U


def tube(name, P, r, mat, n=12, closed=False, keep='', at=None, rot=None):
    P, T, U = frame_along(P, closed); R = r if hasattr(r, '__len__') else [r] * len(P); V = []; F = []; m = len(P)
    for p, t, u, q in zip(P, T, U, R): w = t.cross(u); V += [p + (u * math.cos(2 * math.pi * k / n) + w * math.sin(2 * math.pi * k / n)) * q for k in range(n)]
    for i in range(m if closed else m - 1):
        j = (i + 1) % m
        for k in range(n): F.append((i * n + k, i * n + (k + 1) % n, j * n + (k + 1) % n, j * n + k))
    if not closed: F += [tuple(range(n))[::-1], tuple(range((m - 1) * n, m * n))]
    o = add(name, V, F, mat, True, keep, at, rot); o.data.set_sharp_from_angle(angle=math.radians(50)); return o


def rod(name, a, b, r, mat, n=16, keep='', **k): return tube(name, [a, b], r, mat, n, keep=keep, **k)


def ring(name, R, r, mat, at=None, rot=None, n=64, m=14, keep='', flat=1.0):
    return tube(name, [(R * math.cos(2 * math.pi * i / n), R * math.sin(2 * math.pi * i / n), 0) for i in range(n)], r, mat, m, True, keep, at, rot)


def curve(P, n=8):
    """Smooth line through points (Catmull-Rom)."""
    P = [np.array(p, float) for p in P]; Q = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]; o = []
    for i in range(1, len(Q) - 2):
        for k in range(n): t = k / n; a, b, c, d = Q[i - 1:i + 3]; o.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return o + [P[-1]]


def plate(name, lines, t, mat, b=0.0008, at=None, rot=None, keep='', res=2):
    """Sheet cut along closed outlines in the plane x-z (first outside, others holes), thickness t along y."""
    c = bpy.data.curves.new(name, 'CURVE'); c.dimensions = '2D'; c.fill_mode = 'BOTH'; c.extrude = max(t / 2 - b, 1e-5); c.bevel_depth = b; c.bevel_resolution = res; c.offset = -b
    for L in lines: s = c.splines.new('POLY'); s.points.add(len(L) - 1); s.use_cyclic_u = True; [setattr(p, 'co', (x, z, 0, 1)) for p, (x, z) in zip(s.points, L)]
    o = bpy.data.objects.new(name, c); bpy.context.scene.collection.objects.link(o); c.materials.append(mat); o.matrix_world = Matrix.Rotation(math.pi / 2, 4, 'X'); place(o, at, rot); KEEP[o.name] = keep; return o


def arc(cx, cz, r, a0, a1, n=16): return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cz + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def hexagon(cx, cz, af, turn=0): R = af / math.sqrt(3); return [(cx + R * math.cos(math.radians(60 * i + turn)), cz + R * math.sin(math.radians(60 * i + turn))) for i in range(6)]


def group(objs, at=None, rot=None, size=1.0):
    M = Matrix.Identity(4)
    if rot is not None:
        for a, ax in zip(rot, 'XYZ'): M = Matrix.Rotation(math.radians(a), 4, ax) @ M
    M = Matrix.Translation(at or (0, 0, 0)) @ M @ Matrix.Scale(size, 4)
    for o in objs: o.matrix_world = M @ o.matrix_world
    return objs


class Made:
    """with Made() as L: … → L.all lists what was built meanwhile."""
    def __enter__(s): s.old = set(bpy.data.objects); s.all = []; return s
    def __exit__(s, *a): s.all = [o for o in bpy.data.objects if o not in s.old]; return False
