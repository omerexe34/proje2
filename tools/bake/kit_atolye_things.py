"""What stands, lies and hangs in the workshop: tools, wheels, truing stand, tea, plants, kilim. Shapes: kit_atolye_kit.py"""
import math
import numpy as np
import bpy
from shapely.geometry import Polygon, Point, LineString, box as rect
from shapely.ops import unary_union
from kit_atolye_kit import *

R = np.random.default_rng(23)


# ---- materials -----------------------------------------------------------------------------------------------------------
def wood(name, a, b, grain=(1, 9, 9), size=9.0, rough=0.45, coat=0.0, wear=0.0, dark=None):
    def fn(n):
        p = n.scale(n.pos(), grain); big = n.noise(p, size * 0.35, 3, 0.5, 0.6); w = n.new('TexWave', wave_type='BANDS', bands_direction='Y'); n.put(w.inputs['Vector'], n.scale(n.pos(), grain)); w.inputs['Scale'].default_value = size * 0.5; w.inputs['Distortion'].default_value = 7.0; w.inputs['Detail'].default_value = 3.0; w.inputs['Detail Scale'].default_value = 1.2
        fine = n.noise(n.scale(n.pos(), tuple(g * (6 if g > 2 else 1.5) for g in grain)), size * 2, 5, 0.65); k = n.math('ADD', n.math('MULTIPLY', w.outputs['Factor'], 0.45), n.math('MULTIPLY', big, 0.6)); c = n.mix(n.range(k, 0.2, 0.85, 0, 1), a, b); c = n.mix(n.range(fine, 0.42, 0.75, 0, 0.42), c, tuple(q * 0.45 for q in b))
        if wear: s = n.noise(n.pos(), 3.1, 6, 0.65); c = n.mix(n.range(s, 0.56, 0.74, 0, wear), c, dark or tuple(q * 0.3 for q in b))
        return dict(color=c, rough=n.range(fine, 0.3, 0.8, rough - 0.08, rough + 0.12), normal=n.bump(n.math('ADD', fine, k), 0.16, 0.002), coat=coat, coat_rough=0.18)
    return material(name, fn=fn)


def M():
    """Everything that is used more than once."""
    m = {}
    m['steel'] = material('steel', (0.62, 0.62, 0.61), 0.26, 1, fn=lambda n: dict(rough=n.range(n.noise(n.pos(), 60, 3), 0.3, 0.7, 0.18, 0.36)))
    m['chrome'] = material('chrome', (0.72, 0.72, 0.72), 0.12, 1); m['alu'] = material('alu', (0.70, 0.70, 0.71), 0.34, 1); m['black'] = material('black', (0.018, 0.018, 0.02), 0.42); m['iron'] = material('iron', (0.025, 0.026, 0.028), 0.5, 0, fn=lambda n: dict(rough=n.range(n.noise(n.pos(), 25), 0.3, 0.7, 0.38, 0.6)))
    m['rubber'] = material('rubber', (0.020, 0.020, 0.021), 0.72, spec=0.35); m['copper'] = material('copper', (0.80, 0.36, 0.20), 0.24, 1, fn=lambda n: dict(normal=n.bump(n.cells(n.pos(), 95), 0.35, 0.002), color=n.mix(n.range(n.noise(n.pos(), 14), 0.4, 0.7, 0, 0.5), (0.80, 0.36, 0.20), (0.46, 0.18, 0.10))))
    m['brass'] = material('brass', (0.76, 0.52, 0.20), 0.26, 1); m['white'] = material('white', (0.76, 0.75, 0.72), 0.3); m['porcelain'] = material('porcelain', (0.80, 0.79, 0.76), 0.12, coat=0.5)
    for k, c in dict(red=(0.55, 0.035, 0.025), blue=(0.03, 0.12, 0.36), yellow=(0.72, 0.42, 0.03), green=(0.05, 0.20, 0.11), orange=(0.72, 0.19, 0.02), teal=(0.06, 0.24, 0.25), cream=(0.74, 0.66, 0.50)).items(): m[k] = material('paint_' + k, c, 0.36, coat=0.3)
    m['oak'] = wood('oak', (0.52, 0.33, 0.17), (0.33, 0.185, 0.085), rough=0.42, coat=0.25); m['bench'] = wood('bench', (0.47, 0.29, 0.145), (0.27, 0.15, 0.07), (1, 7, 7), 7, 0.4, 0.3, 0.55, (0.08, 0.05, 0.03)); m['birch'] = wood('birch', (0.70, 0.52, 0.31), (0.56, 0.38, 0.20), (1, 1, 7), 4.2, 0.48, 0.12)
    m['pine'] = wood('pine', (0.62, 0.42, 0.22), (0.44, 0.27, 0.12), (1, 8, 8), 6, 0.6); m['card'] = material('card', (0.42, 0.28, 0.16), 0.85, fn=lambda n: dict(color=n.mix(n.noise(n.pos(), 9, 5), (0.46, 0.31, 0.18), (0.36, 0.23, 0.13))))
    m['glass'] = material('glass', (1, 1, 1), 0.0, glass=1.0, ior=1.45); m['tea'] = material('tea', (0.62, 0.085, 0.012), 0.02, glass=0.85, ior=1.34); m['leaf'] = material('leaf', (0.07, 0.17, 0.035), 0.5, sub=0.25, fn=lambda n: dict(color=n.mix(n.noise(n.world(), 21, 2), (0.045, 0.13, 0.03), (0.13, 0.26, 0.055)))); m['soil'] = material('soil', (0.035, 0.022, 0.014), 0.95)
    m['cloth'] = material('cloth', (0.10, 0.19, 0.30), 0.9, sheen=0.4); m['carbon'] = material('carbon', (0.02, 0.021, 0.023), 0.28, coat=1.0); m['rim'] = material('rimblack', (0.022, 0.022, 0.024), 0.33, coat=0.4)
    return m


# ---- tools: cut from sheet, hanging in the plane x-z, top at z = 0 --------------------------------------------------------------
def outlines(shape):
    P = [shape] if shape.geom_type == 'Polygon' else list(shape.geoms); return [[list(r.coords)[:-1] for r in [p.exterior, *p.interiors]] for p in P]


def cut(name, shape, t, mat, at=None, rot=None, b=0.0010, keep=''):
    return [plate(name, L, t, mat, b, at, rot, keep) for L in outlines(shape)]


def soft(s, r): return s.buffer(r, 6).buffer(-2 * r, 6).buffer(r, 6)


def spanner(m, L, af, at, rot=None, mat='chrome'):
    w = af * 0.62; h = af * 1.12; top = -h; low = -L + af; body = Polygon([(-w * 0.42, top), (w * 0.42, top), (w * 0.5, low), (-w * 0.5, low)]); head = Point(0, top).buffer(h, 24); ring_ = Point(0, low).buffer(af * 0.88, 24); s = soft(unary_union([body, head, ring_]), af * 0.12)
    jaw = LineString([(0, top - af * 0.15), (af * 0.55, top + h * 1.6)]).buffer(af * 0.5, cap_style='square'); hole = Polygon(hexagon(0, low, af, 30)); return cut('spanner', s.difference(jaw).difference(hole), 0.0065 if af > 0.014 else 0.005, m[mat], at, rot)


def hexkey(m, L, d, at, grip, rot=None):
    o = [rod('hex', (0, 0, -0.03), (0, 0, -L), d / 2, m['chrome'], 6)]; o.append(tube('hexT', [(-0.045, 0, -0.012), (0.045, 0, -0.012)], 0.0095, m[grip], 14)); o.append(rod('hexN', (0, 0, -0.012), (0, 0, -0.042), 0.0075, m[grip], 14)); return [place(q, at, rot) for q in o]


def driver(m, L, grip, at, rot=None, d=0.006):
    P = [(0.0, 0), (0.011, -0.002), (0.0145, -0.012), (0.0145, -0.05), (0.0125, -0.07), (0.0145, -0.09), (0.0105, -0.105), (0.006, -0.112)]; o = [lathe('grip', P[::-1], m[grip], 20), rod('blade', (0, 0, -0.11), (0, 0, -L), d / 2, m['chrome'], 12)]; return [place(q, at, rot) for q in o]


def plier(m, L, grip, at, rot=None, wide=0.026, nose=0.05):
    o = []; pv = -nose
    for s in (-1, 1):
        jaw = Polygon([(0.0006 * s, 0), (0.007 * s, -0.004), (wide * 0.5 * s, pv + 0.012), (wide * 0.52 * s, pv - 0.014), (-0.004 * s, pv - 0.022), (-0.004 * s, pv + 0.006), (0.0006 * s, pv + 0.016)]); o += cut('jaw', soft(jaw.buffer(0), 0.0012), 0.008, m['steel'])
        P = curve([(-0.002 * s * -1, 0, pv - 0.012), (0.013 * s, 0, pv - 0.035), (0.021 * s, 0, pv - (L - nose) * 0.5), (0.017 * s, 0, -L + 0.012), (0.018 * s, 0, -L)], 5); o.append(tube('handle', P, [0.0055] * (len(P) - 1) + [0.004], m[grip], 12))
    o.append(rod('pin', (0, -0.0065, pv), (0, 0.0065, pv), 0.0058, m['chrome'], 16)); return [place(q, at, rot) for q in o]


def hammer(m, at, head='steel', rot=None):
    o = [tube('shaft', curve([(0, 0, 0.0), (0, 0, -0.1), (0, 0, -0.21), (0, 0, -0.30)], 4), [0.0085, 0.0085, 0.009, 0.0095, 0.010, 0.0105, 0.0115, 0.012, 0.0125, 0.013, 0.0125, 0.0125, 0.009], m['oak'], 14)]
    o.append(lathe('head', [(0.0, -0.055), (0.015, -0.055), (0.0165, -0.052), (0.0165, -0.034), (0.012, -0.028), (0.012, 0.02), (0.0155, 0.028), (0.0155, 0.05), (0.013, 0.054), (0, 0.054)], m[head], 24, rot=(0, 90, 0), at=(0, 0, -0.014))); return [place(q, at, rot) for q in o]


def whip(m, at, rot=None):
    o = cut('whip', soft(unary_union([rect(-0.0125, -0.30, 0.0125, -0.02), Point(0, -0.022).buffer(0.0125)]), 0.002).difference(Point(0, -0.285).buffer(0.005)), 0.005, m['steel']); P = [(0.0, 0, -0.03)] + [(0.022 + 0.011 * math.sin(i * 0.35), 0, -0.035 - 0.0127 * i) for i in range(12)]; o += [box('link', p[0] - 0.0045, p[0] + 0.0045, -0.005, 0.003, p[2] - 0.0058, p[2] + 0.0058, m['alu'], 0.0015) for p in P]; return [place(q, at, rot) for q in o]


def adjustable(m, L, at, rot=None):
    s = unary_union([Polygon([(-0.011, -0.03), (0.011, -0.03), (0.0145, -L), (-0.0145, -L)]), Polygon([(-0.026, 0.0), (-0.012, 0.002), (-0.010, -0.018), (0.008, -0.022), (0.012, -0.002), (0.024, -0.006), (0.026, -0.030), (0.010, -0.055), (-0.012, -0.055), (-0.028, -0.028)])]); s = soft(s, 0.0018).difference(Point(0, -L + 0.014).buffer(0.0055)); return cut('adjust', s, 0.011, m['chrome'], at, rot, 0.0014) + [place(rod('worm', (0.006, 0, -0.036), (0.016, 0, -0.026), 0.0055, m['steel'], 12), at, rot)]


def saw(m, at, rot=None):
    blade = Polygon([(0, 0), (0.36, 0.012), (0.36, 0.045), (0, 0.10)]); grip = soft(Polygon([(-0.012, -0.015), (-0.07, -0.02), (-0.115, 0.01), (-0.10, 0.10), (-0.06, 0.125), (0.02, 0.105), (0.045, 0.04), (0.02, -0.01)]), 0.008).difference(soft(Polygon([(-0.082, 0.02), (-0.035, 0.012), (-0.022, 0.05), (-0.035, 0.085), (-0.075, 0.08)]), 0.006)); return cut('saw', blade, 0.0014, m['steel'], at, rot, 0.0002) + cut('sawgrip', grip, 0.02, m['oak'], at, rot, 0.004)


def coil(m, at, r=0.085, n=5, mat='black', rot=None):
    P = [((r + 0.004 * math.sin(i * 0.9)) * math.cos(i * 2 * math.pi / 40), (i / 40 - n / 2) * 0.0055, (r + 0.004 * math.cos(i * 0.7)) * math.sin(i * 2 * math.pi / 40)) for i in range(40 * n)]; return [tube('coil', P, 0.0026, m[mat], 8, at=at, rot=rot)]


def brush(m, at, rot=None):
    o = [box('stock', -0.018, 0.018, -0.009, 0.009, -0.16, 0, m['pine'], 0.004), box('hair', -0.0165, 0.0165, -0.007, 0.007, -0.205, -0.16, m['card'], 0.002)]; return [place(q, at, rot) for q in o]


# ---- wheels ------------------------------------------------------------------------------------------------------------------
def tyre(m, at=None, rot=None, R0=0.329, w=0.031, keep=''):
    """Axis along y. Knobs come from the surface: rows across the tread, larger ones on the shoulders."""
    def fn(n):
        s = n.split(n.pos()); a = n.new('Math', operation='ARCTAN2'); n.put(a.inputs[0], s['X']); n.put(a.inputs[1], s['Z']); r = n.math('SQRT', n.math('ADD', n.math('MULTIPLY', s['X'], s['X']), n.math('MULTIPLY', s['Z'], s['Z']))); y = n.math('ABSOLUTE', s['Y'])
        u = n.math('FRACT', n.math('ADD', n.math('MULTIPLY', a.outputs[0], 84 / (2 * math.pi)), n.math('MULTIPLY', n.math('FLOOR', n.math('MULTIPLY', y, 82.0)), 0.5))); v = n.math('FRACT', n.math('MULTIPLY', y, 82.0)); k = n.math('MULTIPLY', n.range(n.math('ABSOLUTE', n.math('SUBTRACT', u, 0.5)), 0.30, 0.36, 1, 0), n.range(n.math('ABSOLUTE', n.math('SUBTRACT', v, 0.5)), 0.32, 0.40, 1, 0)); k = n.math('MULTIPLY', k, n.range(r, R0 + 0.006, R0 + 0.012, 0, 1))
        return dict(normal=n.bump(k, 1.0, 0.006), color=n.mix(k, (0.012, 0.012, 0.013), (0.026, 0.026, 0.027)))
    t = material('tyre', (0.02, 0.02, 0.02), 0.75, spec=0.3, fn=fn); P = [(R0 + w * math.sin(math.radians(a)) * (1.0 if a > 0 else 0.9), w * 1.04 * math.cos(math.radians(a))) for a in np.linspace(-58, 238, 25)]; o = lathe('tyre', P, t, 96, rot=(90, 0, 0), keep=keep, cap=False); bpy.context.view_layer.update(); return [place(q, at, rot) for q in [bake(o)]]


def bake(o):
    """Turns the placement into the shape itself, so that patterns in object space keep their axis."""
    o.data.transform(o.matrix_world); o.matrix_world = Matrix.Identity(4); return o


def wheel(m, at=None, rot=None, tyred=True, rim='rim', hub='alu', spokes=32, keep='', nipple=None):
    o = []
    if tyred: o += tyre(m, keep=keep)
    P = [(0.2985, 0.0165), (0.2985, 0.0135), (0.2925, 0.0125), (0.288, 0.0), (0.2925, -0.0125), (0.2985, -0.0135), (0.2985, -0.0165), (0.289, -0.0165), (0.2775, -0.0085), (0.2775, 0.0085), (0.289, 0.0165)]; o.append(bake(lathe('rim', P, m[rim], 96, rot=(90, 0, 0), keep=keep, closed=True)))
    H = [(0.0085, -0.055), (0.0085, -0.045), (0.018, -0.044), (0.029, -0.038), (0.029, -0.0345), (0.017, -0.031), (0.0145, 0), (0.017, 0.031), (0.029, 0.0345), (0.029, 0.038), (0.018, 0.044), (0.0085, 0.045), (0.0085, 0.055)]; o.append(bake(lathe('hub', H, m[hub], 32, rot=(90, 0, 0), keep=keep)))
    V = []; F = []
    for i in range(spokes):
        a = 2 * math.pi * i / spokes; s = 1 if i % 2 else -1; b = a + (1 if (i // 2) % 2 else -1) * math.radians(66); p = Vector((0.027 * math.cos(b), s * 0.036, 0.027 * math.sin(b))); q = Vector((0.279 * math.cos(a), s * 0.004, 0.279 * math.sin(a))); d = (q - p).normalized(); u = d.cross(Vector((0, 1, 0))).normalized(); w = d.cross(u); k = len(V)
        for c in (p, q): V += [c + (u * math.cos(t) + w * math.sin(t)) * 0.0015 for t in (0, 1.571, 3.1416, 4.712)]
        F += [(k + j, k + (j + 1) % 4, k + 4 + (j + 1) % 4, k + 4 + j) for j in range(4)]
    o.append(add('spokes', V, F, m['steel'], True, keep)); return [place(q, at, rot) for q in o]


def truing(m, at, rot=None):
    """Truing stand with a rim in it: heavy foot, two arms that carry the axle, feelers at the rim."""
    with Made() as L:
        box('foot', -0.13, 0.13, -0.10, 0.10, 0, 0.022, m['teal'], 0.006, 'full'); box('neck', -0.045, 0.045, -0.085, 0.085, 0.022, 0.05, m['teal'], 0.006, 'full')
        for s in (-1, 1): cut('arm', soft(Polygon([(-0.03, 0.04), (0.03, 0.04), (0.022, 0.20), (0.014, 0.385), (0.0045, 0.395), (0.0045, 0.38), (-0.0045, 0.38), (-0.0045, 0.395), (-0.014, 0.385), (-0.022, 0.20)]), 0.0015), 0.009, m['teal'], (0, s * 0.062, 0), keep='full')
        rod('gauge', (0.0, -0.05, 0.10), (0.12, -0.05, 0.13), 0.006, m['chrome'], 12); box('feel', 0.10, 0.135, -0.03, 0.03, 0.118, 0.142, m['steel'], 0.003); rod('knob', (0.0, -0.07, 0.10), (0.0, -0.095, 0.10), 0.015, m['black'], 20)
        wheel(m, (0, 0, 0.383), (0, 17, 0), False, 'alu', 'red')
    return group(L.all, at, rot)


# ---- tea -----------------------------------------------------------------------------------------------------------------------
def teaglass(m, at, full=0.72):
    P = [(0.0, 0.0), (0.019, 0.0), (0.0215, 0.003), (0.0225, 0.012), (0.0215, 0.024), (0.0175, 0.040), (0.0165, 0.048), (0.0185, 0.062), (0.0240, 0.084), (0.0262, 0.093)]; I = [(max(r - 0.0017, 0), max(z, 0.007)) for r, z in P]; o = [lathe('glass', P + I[::-1][:-1] + [(0, 0.007)], m['glass'], 32, at)]; top = 0.007 + 0.086 * full; T = [(max(r - 0.0019, 0), z) for r, z in I if z <= top]; r = np.interp(top, [z for _, z in I], [q for q, _ in I]) - 0.0019; o.append(lathe('tea', T + [(r, top), (0, top)], m['tea'], 32, at)); return o


def saucer(m, at, rim='red'):
    x, y, z = at; o = [lathe('saucer', [(0.0, 0.002), (0.022, 0.002), (0.030, 0.004), (0.052, 0.013), (0.054, 0.014), (0.0525, 0.016), (0.030, 0.0075), (0.022, 0.0055), (0, 0.0055)], m['porcelain'], 40, at), ring('line', 0.047, 0.0011, m[rim], (x, y, z + 0.0142), n=48, m=6)]; o += [tube('spoon', curve([(x + 0.026, y - 0.034, z + 0.0125), (x + 0.032, y - 0.004, z + 0.0125), (x + 0.036, y + 0.03, z + 0.017), (x + 0.040, y + 0.062, z + 0.021)], 4), [0.0045, 0.006, 0.0045, 0.002] + [0.0013] * 9, m['chrome'], 8)]; return o


def teatray(m, at, rot=None):
    """Hanging tray, as the tea boy carries it: copper, three arms, a ring on top."""
    with Made() as L:
        lathe('tray', [(0.0, 0.0), (0.158, 0.0), (0.168, 0.006), (0.172, 0.024), (0.1745, 0.0255), (0.175, 0.0235), (0.171, 0.004), (0.160, -0.003), (0, -0.003)], m['copper'], 64)
        for i in range(3): a = math.radians(90 + 120 * i); c, s = math.cos(a), math.sin(a); tube('arm', curve([(0.168 * c, 0.168 * s, 0.015), (0.165 * c, 0.165 * s, 0.12), (0.105 * c, 0.105 * s, 0.23), (0.018 * c, 0.018 * s, 0.30), (0.0, 0.0, 0.315)], 6), 0.0026, m['brass'], 8)
        ring('hang', 0.017, 0.0024, m['brass'], (0, 0, 0.333), (90, 0, 0), 28, 8); lathe('boss', [(0, 0.305), (0.008, 0.307), (0.008, 0.318), (0, 0.321)], m['brass'], 16)
        for i, a in enumerate((20, 110, 200, 290)): p = (0.093 * math.cos(math.radians(a)), 0.093 * math.sin(math.radians(a)), 0.0); saucer(m, p, 'red' if i % 2 else 'blue'); teaglass(m, (p[0], p[1], 0.0055), 0.8 - 0.05 * i)
        for x, y, a in ((0.0, 0.004, 12), (0.013, -0.012, 50), (-0.013, -0.008, 70)): box('sugar', x - 0.0055, x + 0.0055, y - 0.0055, y + 0.0055, 0.0005, 0.0115, m['white'], 0.0008, at=None)
    return group(L.all, at, rot)


def kettle(m, at, rot=None):
    with Made() as L:
        lathe('low', [(0.0, 0.0), (0.088, 0.0), (0.098, 0.006), (0.106, 0.045), (0.102, 0.085), (0.080, 0.118), (0.062, 0.128), (0.062, 0.133), (0, 0.133)], m['chrome'], 56); lathe('high', [(0.0, 0.133), (0.058, 0.133), (0.066, 0.140), (0.074, 0.172), (0.070, 0.200), (0.052, 0.222), (0.050, 0.226), (0, 0.226)], m['chrome'], 48); lathe('lid', [(0.050, 0.226), (0.048, 0.231), (0.022, 0.241), (0.007, 0.243), (0.006, 0.250), (0.012, 0.258), (0.009, 0.267), (0, 0.269)], m['chrome'], 40)
        tube('spout', curve([(0.095, 0, 0.045), (0.130, 0, 0.066), (0.150, 0, 0.100), (0.166, 0, 0.128)], 5), [0.020 - 0.0008 * i for i in range(16)], m['chrome'], 16); tube('spout2', curve([(0.066, 0, 0.160), (0.092, 0, 0.176), (0.106, 0, 0.200), (0.119, 0, 0.222)], 5), [0.014 - 0.0006 * i for i in range(16)], m['chrome'], 14)
        tube('grip', curve([(-0.098, 0, 0.088), (-0.150, 0, 0.098), (-0.158, 0, 0.060), (-0.150, 0, 0.022), (-0.103, 0, 0.026)], 6), 0.0085, m['black'], 12); tube('grip2', curve([(-0.068, 0, 0.200), (-0.112, 0, 0.206), (-0.118, 0, 0.178), (-0.108, 0, 0.150), (-0.070, 0, 0.152)], 6), 0.0070, m['black'], 12)
    return group(L.all, at, rot)


# ---- plants ---------------------------------------------------------------------------------------------------------------------
def leaves(m, name, at, n, r, h, size, droop=0.0, mat='leaf', seed=1):
    g = np.random.default_rng(seed); V = []; F = []
    for i in range(n):
        a = g.uniform(0, 2 * math.pi); q = g.uniform(0.15, 1) ** 0.6; z = h * (0.25 + 0.75 * g.uniform() ** 0.7) * (1 - 0.35 * q); c = np.array([r * q * math.cos(a), r * q * math.sin(a), z - droop * q * q * g.uniform(0.3, 1.2)]); s = size * g.uniform(0.6, 1.25); d = np.array([math.cos(a + g.normal() * 0.7), math.sin(a + g.normal() * 0.7), g.uniform(-0.5, 0.55) - droop * 0.8]); d /= np.linalg.norm(d); u = np.cross(d, [0, 0, 1]); u /= np.linalg.norm(u) + 1e-9; w = np.cross(u, d); k = len(V); W = [0.0, 0.62, 0.95, 0.72, 0.0]; B = [0, 0.03, 0.03, -0.03, -0.16]
        for j in range(5):
            t = j / 4; mid = c + d * s * t + w * s * B[j]
            V += [mid - u * s * 0.40 * W[j] + w * s * 0.10 * W[j], mid, mid + u * s * 0.40 * W[j] + w * s * 0.10 * W[j]]
        for j in range(4):
            for e in (0, 1): F.append((k + j * 3 + e, k + j * 3 + e + 1, k + j * 3 + 4 + e, k + j * 3 + 3 + e))
    return add(name, V, F, m[mat], True, '', at)


def tinpot(m, at, colors=('yellow', 'green', 'red'), r=0.055, h=0.125, kind=0, seed=3):
    """Old oil tin with a plant in it."""
    x, y, z = at; o = [lathe('tin', [(0, 0), (r, 0), (r + 0.0015, 0.002), (r + 0.0015, 0.005), (r, 0.007), (r, h * 0.3)], m[colors[0]], 40, at), lathe('tin2', [(r + 0.0002, h * 0.3), (r + 0.0002, h * 0.72)], m[colors[1]], 40, at), lathe('tin3', [(r, h * 0.72), (r, h - 0.006), (r + 0.002, h - 0.004), (r + 0.002, h), (r - 0.002, h), (r - 0.002, h - 0.02)], m[colors[0]], 40, at), ring('band', r + 0.0008, 0.0016, m[colors[2]], (x, y, z + h * 0.3), n=48, m=6), ring('band', r + 0.0008, 0.0016, m[colors[2]], (x, y, z + h * 0.72), n=48, m=6), lathe('soil', [(0, h - 0.014), (r - 0.002, h - 0.016)], m['soil'], 24, at)]
    if kind == 0: o.append(leaves(m, 'basil', (x, y, z + h - 0.02), 240, 0.12, 0.20, 0.036, 0.0, seed=seed))
    elif kind == 1: o.append(leaves(m, 'ivy', (x, y, z + h - 0.03), 230, 0.15, 0.12, 0.045, 0.17, seed=seed))
    else:
        g = np.random.default_rng(seed); o.append(leaves(m, 'geranium', (x, y, z + h - 0.02), 150, 0.12, 0.17, 0.05, 0.0, seed=seed))
        for i in range(6): a = g.uniform(0, 6.28); q = g.uniform(0.02, 0.09); c = (x + q * math.cos(a), y + q * math.sin(a), z + h + g.uniform(0.15, 0.235)); o.append(rod('stem', (x + q * 0.3 * math.cos(a), y, z + h), c, 0.0016, m['leaf'], 6)); o.append(leaves(m, 'bloom', (c[0], c[1], c[2] - 0.012), 26, 0.022, 0.026, 0.017, 0.0, 'red', seed + i))
    return o


# ---- kilim -----------------------------------------------------------------------------------------------------------------------
def kilim_picture(path, W=300, H=440):
    """Woven pattern, one point per knot group: stepped diamonds with hooks, a toothed border, colours of plant dyes, faded and worn."""
    C = np.array([(0.40, 0.075, 0.050), (0.045, 0.075, 0.155), (0.70, 0.60, 0.44), (0.56, 0.30, 0.085), (0.055, 0.040, 0.034), (0.10, 0.19, 0.165), (0.55, 0.20, 0.13)]); Y, X = np.mgrid[0:H, 0:W]; x = np.abs(X - W / 2 + 0.5); y = Y.astype(float); K = np.zeros((H, W), int)
    e = np.minimum(np.minimum(X, W - 1 - X), np.minimum(Y, H - 1 - Y)); per = 110; yy = np.abs((y - H / 2 + per * 2.5) % per - per / 2); s = 5; d = np.floor(x / s) + np.floor(yy / s) * 1.15; field = e >= 44
    for lo, hi, c in ((0, 2, 2), (2, 4, 0), (4, 6.5, 3), (6.5, 8, 4), (8, 11.5, 2), (11.5, 13, 1), (13, 16.5, 5), (16.5, 18, 2)): K[field & (d >= lo) & (d < hi)] = c
    side = field & (d >= 18); hook = (np.floor(x / s) % 4 < 2) & (np.floor(yy / s) % 4 < 1); K[side] = 0; K[side & hook] = 3; sx = np.abs(x - 78); sm = np.floor(sx / 4) + np.floor(np.abs((y - H / 2) % per - per / 2) / 4); m = side & (sm < 7); K[m] = np.where(sm[m] < 2, 0, np.where(sm[m] < 4, 2, np.where(sm[m] < 5, 4, 1)))
    b = (e >= 14) & (e < 40); t = np.where(np.minimum(X, W - 1 - X) < np.minimum(Y, H - 1 - Y), Y, X); q = (t % 26); tooth = np.floor(np.abs(q - 13) / 3) * 3 + (e - 14) * 0.95 < 13; tooth2 = np.floor(np.abs(((t + 13) % 26) - 13) / 3) * 3 + (39 - e) * 0.95 < 13; K[b] = 2; K[b & tooth] = 1; K[b & tooth2] = 0; K[(e >= 12) & (e < 14)] = 4; K[(e >= 40) & (e < 42)] = 4; K[(e >= 42) & (e < 44)] = 3; K[e < 12] = 0; K[(e < 12) & (e >= 8) & (t % 8 < 4)] = 3; K[e < 4] = 4
    P = C[K]; g = np.random.default_rng(5); row = np.repeat(np.cumsum(g.normal(0, 0.05, H // 4 + 1)), 4)[:H]; row -= np.convolve(row, np.ones(61) / 61, 'same'); P = P * (1 + 0.9 * row[:, None, None]) * g.normal(1, 0.10, (H, W, 1)); z = g.normal(size=(H // 20 + 3, W // 20 + 3))
    from scipy.ndimage import zoom, gaussian_filter
    z = zoom(z, 20, order=3)[:H, :W]; wear = np.clip(gaussian_filter(z, 3) * 0.35 + 0.18, 0, 0.55)[..., None]; P = P * (1 - wear) + np.array((0.42, 0.33, 0.24)) * wear; P = np.repeat(np.repeat(np.clip(P, 0, 1), 4, 0), 4, 1); H4, W4 = P.shape[:2]; yy, xx = np.mgrid[0:H4, 0:W4]; P = P * (0.80 + 0.20 * np.abs(np.sin(yy * math.pi / 4)))[..., None] * (0.93 + 0.07 * (xx % 4 > 0))[..., None]
    from PIL import Image
    Image.fromarray((np.clip(P, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(path); return path


def kilim(path, x, y, w, l, turn, keep='full'):
    n, k = 26, 40; g = np.random.default_rng(9); V = []; U = []; F = []; a = math.radians(turn)
    for j in range(k + 1):
        for i in range(n + 1): u, v = i / n, j / k; p, q = (u - 0.5) * w * (1 + 0.012 * math.sin(v * 7)), (v - 0.5) * l * (1 + 0.01 * math.sin(u * 5)); e = min(u, 1 - u, v, 1 - v); V.append((x + p * math.cos(a) - q * math.sin(a), y + p * math.sin(a) + q * math.cos(a), 0.0055 + 0.0035 * math.sin(p * 9 + 2 * q) * math.sin(q * 7) + (0.006 * math.sin(u * 23) ** 2 if v in (0, 1) else 0))); U.append((u, v))
    for j in range(k):
        for i in range(n): F.append((j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i))
    def fn(q): t = q.new('TexImage'); t.image = bpy.data.images.load(path); u = q.new('UVMap'); q.put(t.inputs[0], u.outputs[0]); return dict(color=t.outputs[0], normal=q.bump(q.noise(q.pos(), 260, 2), 0.35, 0.002))
    o = add('kilim', V, F, material('kilim', rough=0.95, sheen=0.25, spec=0.15, fn=fn), True, keep, uv=U); s = o.modifiers.new('t', 'SOLIDIFY'); s.thickness = 0.005; s.offset = -1; W = []; G = []
    for v in (0, 1):
        for i in range(150): u = (i + g.uniform(-0.3, 0.3)) / 149; p, q = (u - 0.5) * w, (v - 0.5) * l; L = g.uniform(0.045, 0.065) * (1 if v else -1); s = g.normal() * 0.012; b = len(W); W += [(p - 0.0013, q, 0.006), (p + 0.0013, q, 0.006), (p + s * 0.5 + 0.0013, q + L * 0.5, 0.006), (p + s * 0.5 - 0.0013, q + L * 0.5, 0.006), (p + s + 0.0010, q + L, 0.0025), (p + s - 0.0010, q + L, 0.0025)]; G += [(b, b + 1, b + 2, b + 3), (b + 3, b + 2, b + 4, b + 5)]
    add('fringe', W, G, material('fringe', (0.62, 0.52, 0.38), 0.95), True, '', (x, y, 0), (0, 0, turn)); return o


# ---- bench and floor ---------------------------------------------------------------------------------------------------------------
def vise(m, at, rot=None):
    with Made() as L:
        box('base', -0.06, 0.06, -0.075, 0.075, 0, 0.03, m['green'], 0.006, 'full'); box('body', -0.038, 0.038, -0.05, 0.10, 0.03, 0.115, m['green'], 0.012, 'full'); box('back', -0.062, 0.062, -0.045, -0.005, 0.085, 0.145, m['green'], 0.006, 'full'); box('front', -0.062, 0.062, -0.105, -0.065, 0.065, 0.145, m['green'], 0.008, 'full'); box('jaw', -0.062, 0.062, -0.012, -0.004, 0.12, 0.15, m['steel'], 0.001); box('jaw2', -0.062, 0.062, -0.074, -0.066, 0.12, 0.15, m['steel'], 0.001)
        rod('screw', (0, -0.02, 0.078), (0, -0.165, 0.078), 0.011, m['steel'], 18); rod('boss', (0, -0.145, 0.078), (0, -0.185, 0.078), 0.017, m['steel'], 20); rod('bar', (-0.085, -0.172, 0.118), (0.085, -0.172, 0.038), 0.0055, m['chrome'], 12)
        for s in (-1, 1): lathe('ball', [(0, -0.01), (0.008, -0.006), (0.0098, 0), (0.008, 0.006), (0, 0.01)], m['black'], 14, (s * 0.088, -0.172, 0.078 - s * 0.041))
    return group(L.all, at, rot)


def chainring(m, at, rot=None, teeth=34, mat='black'):
    r = teeth * 0.0127 / (2 * math.pi); P = []
    for i in range(teeth * 6): a = 2 * math.pi * i / (teeth * 6); k = 0.5 + 0.5 * math.cos(a * teeth); P.append(((r - 0.0035 + 0.0072 * k ** 1.5) * math.cos(a), (r - 0.0035 + 0.0072 * k ** 1.5) * math.sin(a)))
    s = Polygon(P).difference(Point(0, 0).buffer(r - 0.016, 32)); arms = unary_union([LineString([(0, 0), ((r - 0.012) * math.cos(t), (r - 0.012) * math.sin(t))]).buffer(0.008) for t in np.radians([90, 162, 234, 306, 18])] + [Point(0, 0).buffer(0.024)]).difference(Point(0, 0).buffer(0.015)); return cut('ring', soft(unary_union([s, arms]), 0.0006), 0.004, m[mat], at, rot, 0.0005)


def disc(m, at, rot=None, r=0.1015):
    s = Point(0, 0).buffer(r, 48).difference(Point(0, 0).buffer(r - 0.017, 48)); s = unary_union([s] + [LineString([(0.024 * math.cos(t), 0.024 * math.sin(t)), ((r - 0.012) * math.cos(t + 0.45), (r - 0.012) * math.sin(t + 0.45))]).buffer(0.0042) for t in np.arange(6) * math.pi / 3] + [Point(0, 0).buffer(0.028).difference(Point(0, 0).buffer(0.018))]); s = s.difference(unary_union([Point((r - 0.0085 + 0.004 * ((i % 3) - 1)) * math.cos(i * 0.1309), (r - 0.0085 + 0.004 * ((i % 3) - 1)) * math.sin(i * 0.1309)).buffer(0.0022, 4) for i in range(48)])); return cut('disc', s, 0.002, m['steel'], at, rot, 0.0002)


def cassette(m, at, rot=None):
    with Made() as L:
        for i, t in enumerate((11, 13, 15, 17, 19, 22, 25)): r = t * 0.0127 / (2 * math.pi); lathe('cog', [(0.017, 0), (r - 0.002, 0), (r + 0.002, 0.0004), (r + 0.002, 0.0014), (r - 0.002, 0.0018), (0.017, 0.0018)], m['chrome'], 60, (0, 0, (6 - i) * 0.0044)); lathe('gap', [(0.017, 0), (0.022, 0), (0.022, 0.0044), (0.017, 0.0044)], m['black'], 32, (0, 0, (6 - i) * 0.0044))
    return group(L.all, at, rot)


def spring(m, at, rot=None, mat='orange', r=0.026, L=0.13, n=7):
    P = [(r * math.cos(t), r * math.sin(t), L * i / (n * 24)) for i in range(n * 24 + 1) for t in [2 * math.pi * i / 24]]; return [tube('spring', P, 0.0048, m[mat], 12, at=at, rot=rot)]


def bottle(m, at, mat='red', r=0.028, h=0.16, cap='black'):
    return [lathe('bottle', [(0, 0), (r - 0.003, 0), (r, 0.004), (r, h * 0.68), (r * 0.82, h * 0.78), (0.010, h * 0.84), (0.010, h * 0.88), (0, h * 0.88)], m[mat], 32, at), lathe('cap', [(0.0125, h * 0.86), (0.0125, h * 0.94), (0.005, h * 0.96), (0.003, h * 1.08), (0, h * 1.08)], m[cap], 20, at), lathe('label', [(r + 0.0003, h * 0.18), (r + 0.0003, h * 0.55)], m['cream'], 32, at)]


def crate(m, x0, x1, y0, y1, z0, z1, mat='pine'):
    h = (z1 - z0 - 0.02) / 3
    for i in range(3):
        a = z0 + i * (h + 0.01)
        for y in (y0, y1 - 0.012): box('slat', x0, x1, y, y + 0.012, a, a + h, m[mat], 0.002)
        for x in (x0, x1 - 0.012): box('slat', x, x + 0.012, y0 + 0.012, y1 - 0.012, a, a + h, m[mat], 0.002)
    for x in (x0 + 0.013, x1 - 0.034):
        for y in (y0 + 0.013, y1 - 0.034): box('post', x, x + 0.021, y, y + 0.021, z0, z1, m[mat], 0.002)
    box('ground', x0 + 0.01, x1 - 0.01, y0 + 0.01, y1 - 0.01, z0, z0 + 0.01, m[mat], 0); o = box('hull', x0, x1, y0, y1, z0, z1, None, 0, 'only'); o.hide_render = True; return o


def rag(m, at, w=0.26, d=0.18, mat='cloth', seed=4, rot=None):
    n, k = 44, 32; g = np.random.default_rng(seed); ph = g.uniform(0, 6, 12); V = []; F = []
    for j in range(k + 1):
        for i in range(n + 1): u, v = i / n - 0.5, j / k - 0.5; e = 0.5 + 0.5 * math.sin(9 * u + 5 * v + ph[0]) ; h = 0.012 * abs(math.sin(8 * u + 6 * v + ph[1])) + 0.010 * abs(math.sin(-6 * u + 11 * v + ph[2])) + 0.006 * abs(math.sin(19 * u + 4 * v + ph[3])); h *= 1 - 1.4 * (abs(u) ** 3 + abs(v) ** 3) * 2; V.append((u * w + 0.012 * math.sin(7 * v + ph[4]), v * d + 0.012 * math.sin(8 * u + ph[5]), max(h, 0) + 0.003))
    for j in range(k):
        for i in range(n): F.append((j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i))
    o = add('rag', V, F, m[mat], True, '', at, rot); s = o.modifiers.new('t', 'SOLIDIFY'); s.thickness = 0.0015; return [o]


def pump(m, at, rot=None):
    with Made() as L: box('foot', -0.11, 0.11, -0.03, 0.03, 0, 0.018, m['black'], 0.006); rod('barrel', (0, 0, 0.018), (0, 0, 0.52), 0.017, m['red'], 24); rod('stick', (0, 0, 0.52), (0, 0, 0.60), 0.006, m['chrome'], 12); tube('grip', [(-0.09, 0, 0.605), (-0.03, 0, 0.61), (0.03, 0, 0.61), (0.09, 0, 0.605)], 0.013, m['oak'], 14); lathe('gauge', [(0, 0), (0.034, 0), (0.036, 0.006), (0.036, 0.022), (0, 0.022)], m['black'], 28, (0, -0.030, 0.075), (90, 0, 0)); tube('hose', curve([(0.02, 0, 0.04), (0.10, -0.02, 0.10), (0.12, 0, 0.35), (0.06, 0, 0.52), (0.02, 0, 0.40), (0.024, 0, 0.18)], 8), 0.005, m['black'], 10)
    return group(L.all, at, rot)


def stool(m, at, rot=None):
    with Made() as L:
        lathe('seat', [(0, 0.60), (0.155, 0.60), (0.165, 0.606), (0.165, 0.632), (0.150, 0.640), (0, 0.634)], m['oak'], 48, keep='full')
        for i in range(4): a = math.radians(45 + 90 * i); rod('leg', (0.105 * math.cos(a), 0.105 * math.sin(a), 0.60), (0.175 * math.cos(a), 0.175 * math.sin(a), 0.0), 0.010, m['iron'], 12, 'full')
        ring('foot', 0.152, 0.0065, m['iron'], (0, 0, 0.20), n=48, m=8)
    return group(L.all, at, rot)
