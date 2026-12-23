"""Atölye: the workshop in which the bikes are shown (src/render/showroom.js).

The room is modelled in full, lit by its own lamps and the day outside, and seen once from the place of the camera. The game lays that picture over
the same shapes (thinned), so everything stands at its true depth and costs a few draw calls. A second picture, all around the stand, is what paint and metal mirror.

  python tools/bake/kit_atolye.py --view room --size 0.35 --samples 32 --out x.png     quick look (room | low | all | env)
  python tools/bake/kit_atolye.py --bake <dir>                                        both pictures in full size, as arrays
  python tools/bake/kit_atolye.py --pack <dir>                                        shapes + pictures → assets/models/kit_atolye.glb
Needs bpy and shapely. Axes: x right, y into the room, z up; the stand is at 0, 0 (game: x, z, -y)."""
import argparse, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bpy
from mathutils import Matrix, Vector
from kit_atolye_kit import *
import kit_atolye_kit as K
import kit_atolye_things as T
from shapely.geometry import Polygon, box as rect

EYE = (0.0, -6.4, 1.25); WIDE = 0.335; UP, KNEE, DOWN = 0.30, 0.34, 0.66      # place of the camera; edges of the picture as tangents, measured level. Below the knee (mostly hidden by the interface) it is three times coarser
WIDTH = 1700; TALL = [round(WIDTH * (UP + KNEE) / (2 * WIDE)), round(WIDTH * (DOWN - KNEE) / (6 * WIDE))]
BACK = 4.0; HIGH = 3.45; SIDE = 3.7; FRONT = -8.3; STAND = (0.96, 0.085)     # walls; stand: radius, height


# ---- the room ------------------------------------------------------------------------------------------------------------------
def surfaces(m):
    def brick(n):
        s = n.split(n.world()); c = n.new('CombineXYZ'); n.put(c.inputs[0], s['X']); n.put(c.inputs[1], s['Z']); w = n.new('VectorMath', operation='ADD'); n.put(w.inputs[0], c.outputs[0]); q = n.new('VectorMath', operation='SCALE'); nn = n.new('TexNoise'); n.put(nn.inputs['Vector'], n.world()); nn.inputs['Scale'].default_value = 9; n.put(q.inputs[0], nn.outputs['Color']); q.inputs['Scale'].default_value = 0.006; n.put(w.inputs[1], q.outputs[0])
        b = n.new('TexBrick'); n.put(b.inputs['Vector'], w.outputs[0]); b.inputs['Scale'].default_value = 1; b.inputs['Brick Width'].default_value = 0.215; b.inputs['Row Height'].default_value = 0.068; b.inputs['Mortar Size'].default_value = 0.0055; b.inputs['Mortar Smooth'].default_value = 0.35; b.inputs['Bias'].default_value = 0.0
        for k, v in (('Color1', (0, 0, 0)), ('Color2', (1, 1, 1)), ('Mortar', (0.5, 0.5, 0.5))): n.put(b.inputs[k], v)
        f = b.outputs['Factor']; big = n.noise(n.world(), 1.3, 5, 0.62); fine = n.noise(n.world(), 26, 6, 0.7); mid = n.noise(n.world(), 7, 4, 0.6); each = b.outputs['Color']; raw = n.ramp(each, (0.0, (0.43, 0.20, 0.125)), (0.35, (0.55, 0.30, 0.19)), (0.7, (0.62, 0.40, 0.27)), (1.0, (0.47, 0.25, 0.17))); raw = n.mix(n.range(fine, 0.35, 0.7, 0, 0.5), raw, (0.68, 0.52, 0.40))
        # white lime, worn off where the wall is rough and near the edges of single bricks
        t = n.math('ADD', n.math('MULTIPLY', big, 0.75), n.math('ADD', n.math('MULTIPLY', mid, 0.40), n.math('MULTIPLY', each, 0.16))); lime = n.range(t, 0.55, 0.72, 0.90, 0.22); c = n.mix(lime, raw, n.mix(mid, (0.79, 0.75, 0.68), (0.70, 0.655, 0.585))); c = n.mix(f, c, (0.66, 0.62, 0.55)); h = n.math('SUBTRACT', n.math('MULTIPLY', fine, 0.45), f)
        return dict(color=c, rough=0.86, normal=n.bump(h, 0.85, 0.008))
    m['brick'] = material('brick', fn=brick, spec=0.25)
    def plaster(a, b):
        def fn(n): p = n.world(); big = n.noise(p, 0.9, 5, 0.6); mid = n.noise(p, 5, 5, 0.6, 1.0); return dict(color=n.mix(n.range(n.math('ADD', big, n.math('MULTIPLY', mid, 0.4)), 0.45, 0.95, 0, 1), a, b), rough=0.78, normal=n.bump(n.math('ADD', mid, n.math('MULTIPLY', n.noise(p, 60, 4), 0.12)), 0.22, 0.006))
        return fn
    m['plaster'] = material('plaster', fn=plaster((0.72, 0.685, 0.62), (0.63, 0.59, 0.525)), spec=0.3); m['lower'] = material('lower', fn=plaster((0.60, 0.575, 0.52), (0.53, 0.505, 0.455)), spec=0.35); m['ceiling'] = material('ceiling', (0.62, 0.59, 0.54), 0.9)
    def floor(n):
        p = n.world(); big = n.noise(p, 0.75, 6, 0.62, 0.8); mid = n.noise(p, 4.5, 6, 0.66, 1.2); dots = n.cells(p, 85, 'F1', 'Color'); g = n.split(dots)['X']; c = n.mix(n.range(n.math('ADD', n.math('MULTIPLY', big, 0.7), n.math('MULTIPLY', mid, 0.45)), 0.36, 0.80, 0, 1), (0.335, 0.315, 0.285), (0.475, 0.455, 0.42)); c = n.mix(n.range(g, 0.0, 1.0, 0.0, 0.16), c, (0.60, 0.575, 0.53)); s = n.split(p)
        gap = n.math('MAXIMUM', n.range(n.math('ABSOLUTE', n.math('SUBTRACT', n.math('FRACT', n.math('DIVIDE', n.math('ADD', s['X'], 21.25), 2.5)), 0.5)), 0.4985, 0.4992, 0, 1), n.range(n.math('ABSOLUTE', n.math('SUBTRACT', n.math('FRACT', n.math('DIVIDE', n.math('ADD', s['Y'], 20.9), 2.5)), 0.5)), 0.4985, 0.4992, 0, 1)); c = n.mix(gap, c, (0.10, 0.095, 0.085))
        return dict(color=c, rough=n.range(n.math('ADD', mid, n.math('MULTIPLY', big, 0.5)), 0.5, 1.0, 0.13, 0.30), normal=n.bump(n.math('SUBTRACT', n.math('MULTIPLY', mid, 0.25), gap), 0.10, 0.003))
    m['floor'] = material('floor', fn=floor, spec=0.5, coat=0.35, coat_rough=0.10); m['top'] = material('standtop', (0.60, 0.585, 0.55), 0.30, coat=0.25, coat_rough=0.12); m['ply'] = material('ply', fn=lambda n: dict(color=n.mix(n.math('GREATER_THAN', n.math('FRACT', n.math('MULTIPLY', n.split(n.world())['Z'], 170)), 0.52), (0.66, 0.47, 0.27), (0.36, 0.22, 0.11)), rough=0.5), coat=0.2)
    def outside(n):
        """What stands behind the window, out of focus: evening-warm sky, the crown of a plane tree, the light wall of the house across."""
        p = n.world(); s = n.split(p); sky = n.ramp(n.range(s['Z'], 1.2, 4.2, 0, 1), (0.0, (1.0, 0.90, 0.74)), (0.45, (0.86, 0.93, 0.98)), (1.0, (0.50, 0.72, 1.0))); house = n.mix(n.range(n.noise(p, 2.0, 3), 0.3, 0.7, 0, 1), (0.56, 0.42, 0.27), (0.48, 0.34, 0.21)); w = n.math('MULTIPLY', n.math('LESS_THAN', n.math('ABSOLUTE', n.math('SUBTRACT', n.math('FRACT', n.math('MULTIPLY', s['X'], 0.95)), 0.5)), 0.17), n.math('LESS_THAN', n.math('ABSOLUTE', n.math('SUBTRACT', s['Z'], 1.42)), 0.42)); house = n.mix(w, house, (0.10, 0.13, 0.15)); c = n.mix(n.math('LESS_THAN', n.math('ADD', s['Z'], n.math('MULTIPLY', s['X'], 0.10)), 2.05), sky, house)
        e = n.math('ADD', n.noise(p, 2.4, 6, 0.72), n.math('MULTIPLY', n.math('ADD', s['X'], 1.35), 0.42)); leaf = n.mix(n.range(n.noise(p, 8, 5, 0.75), 0.34, 0.68, 0, 1), (0.018, 0.040, 0.012), (0.185, 0.245, 0.060)); leaf = n.mix(n.range(n.noise(p, 17, 3, 0.7), 0.62, 0.72, 0, 0.8), leaf, (0.62, 0.66, 0.34)); return n.mix(n.range(e, 0.60, 0.66, 1, 0), c, leaf)
    o = bpy.data.materials.new('outside'); o.use_nodes = True; n = Nodes(o); n.N.clear(); e = n.new('Emission'); n.put(e.inputs[0], outside(n)); e.inputs[1].default_value = 5.2; n.L.new(e.outputs[0], n.new('OutputMaterial').inputs[0]); m['outside'] = o; return m


def window(m, x0, x1, z0, z1, nx=3, nz=4):
    y = BACK + 0.17; f = m['iron']
    for x in (x0, x1): box('frame', x - 0.022, x + 0.022, y - 0.03, y + 0.03, z0, z1, f, 0.003, 'full')
    for z in (z0, z1): box('frame', x0 + 0.0, x1 - 0.0, y - 0.03, y + 0.03, z - 0.022, z + 0.022, f, 0.003, 'full')
    for i in range(1, nx): x = x0 + (x1 - x0) * i / nx; box('bar', x - 0.012, x + 0.012, y - 0.022, y + 0.022, z0, z1, f, 0.002, 'full')
    for i in range(1, nz): z = z0 + (z1 - z0) * i / nz; box('bar', x0, x1, y - 0.022, y + 0.022, z - 0.012, z + 0.012, f, 0.002, 'full')
    a = x0 + (x1 - x0) / nx; c = z0 + (z1 - z0) * 2 / nz                # the part that opens, with its latch
    for x in (a + 0.02, a + (x1 - x0) / nx - 0.02): box('sash', x - 0.010, x + 0.010, y - 0.034, y + 0.0, z0 + 0.03, c - 0.01, f, 0.002)
    for z in (z0 + 0.035, c - 0.02): box('sash', a + 0.02, a + (x1 - x0) / nx - 0.02, y - 0.034, y, z - 0.010, z + 0.010, f, 0.002)
    rod('latch', (a + 0.045, y - 0.05, z0 + 0.34), (a + 0.13, y - 0.055, z0 + 0.34), 0.006, m['brass'], 12); lathe('latchplate', [(0, 0), (0.014, 0), (0.014, 0.012), (0, 0.012)], m['brass'], 18, (a + 0.045, y - 0.036, z0 + 0.34), (90, 0, 0))
    o = box('pane', x0, x1, y - 0.002, y + 0.002, z0, z1, material('pane', (1, 1, 1), 0.02, glass=1.0, ior=1.02), 0); o.visible_shadow = False


def room(m):
    x0, x1, z0, z1 = -1.80, -0.30, 1.10, 2.86; D = 0.36; b = BACK          # window opening
    def wall(name, x, X, z, Z, mat): return add(name, [(x, b, z), (X, b, z), (X, b, Z), (x, b, Z)], [(0, 1, 2, 3)], mat, keep='full')
    low = 1.02
    wall('wall', -SIDE, x0, low, HIGH, m['brick']); wall('wall', x1, SIDE, low, HIGH, m['brick']); wall('wall', x0, x1, z1, HIGH, m['brick']); wall('wall', x0, x1, low, z0, m['brick']); box('wainscot', -SIDE, SIDE, b - 0.014, b + 0.02, 0.10, low, m['lower'], 0.004, 'full'); box('ledge', -SIDE, SIDE, b - 0.030, b + 0.01, low - 0.004, low + 0.026, m['oak'], 0.004, 'full'); box('skirting', -SIDE, SIDE, b - 0.026, b + 0.01, 0, 0.10, material('skirt', (0.17, 0.165, 0.155), 0.5), 0.004, 'full')
    for name, V in (('reveal', [(x0, b, z0), (x0, b + D, z0), (x0, b + D, z1), (x0, b, z1)]), ('reveal', [(x1, b, z1), (x1, b + D, z1), (x1, b + D, z0), (x1, b, z0)]), ('reveal', [(x0, b, z1), (x0, b + D, z1), (x1, b + D, z1), (x1, b, z1)])): add(name, V, [(0, 1, 2, 3)], m['plaster'], keep='full')
    box('sill', x0 - 0.06, x1 + 0.06, b - 0.11, b + D, z0 - 0.035, z0, m['oak'], 0.006, 'full'); window(m, x0, x1, z0, z1); add('outside', [(-5, b + 1.5, -0.5), (3.5, b + 1.5, -0.5), (3.5, b + 1.5, 5.0), (-5, b + 1.5, 5.0)], [(0, 1, 2, 3)], m['outside'], keep='full').visible_shadow = False
    add('floor', [(-SIDE, FRONT, 0), (SIDE, FRONT, 0), (SIDE, b, 0), (-SIDE, b, 0)], [(0, 1, 2, 3)], m['floor'], keep='floor')
    for s in (-1, 1): add('side', [(s * SIDE, FRONT, 0), (s * SIDE, b, 0), (s * SIDE, b, HIGH), (s * SIDE, FRONT, HIGH)], [(0, 1, 2, 3)[::s]], m['plaster'], keep='full')
    add('ceiling', [(-SIDE, FRONT, HIGH), (-SIDE, b, HIGH), (SIDE, b, HIGH), (SIDE, FRONT, HIGH)], [(0, 1, 2, 3)], m['ceiling'], keep='full')
    for i in range(8): y = FRONT + 0.9 + i * 1.62; box('beam', -SIDE, SIDE, y - 0.07, y + 0.07, HIGH - 0.20, HIGH, m['bench'], 0.006, 'full' if y > 0 else '')
    # shop front behind the camera: three tall windows
    add('front', [(-SIDE, FRONT, 0), (SIDE, FRONT, 0), (SIDE, FRONT, HIGH), (-SIDE, FRONT, HIGH)], [(3, 2, 1, 0)], material('front', (0.26, 0.24, 0.22), 0.7)); g = light('shopfront', (1.0, 0.985, 0.96), 2.6)
    for i in range(3): c = -2.15 + 2.15 * i; add('shop', [(c - 0.92, FRONT + 0.03, 0.55), (c + 0.92, FRONT + 0.03, 0.55), (c + 0.92, FRONT + 0.03, 2.95), (c - 0.92, FRONT + 0.03, 2.95)], [(3, 2, 1, 0)], g); box('mullion', c - 0.02, c + 0.02, FRONT + 0.03, FRONT + 0.08, 0.55, 2.95, m['iron'], 0); box('mullion', c - 0.92, c + 0.92, FRONT + 0.03, FRONT + 0.08, 2.12, 2.16, m['iron'], 0)


def lamps(m):
    g = light('strip', (1.0, 0.93, 0.83), 34.0)
    def strip(a, c, z, w=0.055, name='lamp', p=g, hang=True, keep=''):
        x, y = min(a[0], c[0]), min(a[1], c[1]); X, Y = max(a[0], c[0]), max(a[1], c[1]); along = X - x > Y - y; e = w / 2; q = (x, X, y - e, y + e) if along else (x - e, x + e, y, Y); box(name + 'body', q[0], q[1], q[2], q[3], z, z + 0.055, m['alu'], 0.003, keep); box(name, q[0] + 0.004, q[1] - 0.004, q[2] + 0.004, q[3] - 0.004, z - 0.008, z - 0.0005, p, 0.002)
        if hang:
            for t in (0.12, 0.88): px, py = x + (X - x) * t, y + (Y - y) * t; rod('wire', (px, py, z + 0.05), (px, py, HIGH), 0.0018, m['black'], 6)
    for y in (-1.30, 1.30): strip((-1.75, y), (1.75, y), 2.74)
    for x in (-1.95, 1.95): strip((x, -1.15), (x, 1.15), 2.74)
    strip((0.74, BACK - 0.20), (2.16, BACK - 0.20), 2.50, 0.05, 'wall', light('worklight', (1.0, 0.86, 0.68), 13.0), False, 'full')
    for x in (0.9, 2.0): rod('arm', (x, BACK, 2.56), (x, BACK - 0.2, 2.545), 0.007, m['black'], 10)
    # large soft light in front, left and high: the main light of the bike
    def soft(name, at, to, w, h, p):
        d = (Vector(to) - Vector(at)).normalized(); u = d.cross(Vector((0, 0, 1))).normalized(); v = u.cross(d); c = Vector(at); add(name, [c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2, c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2], [(0, 1, 2, 3)], light(name, (1.0, 0.965, 0.92), p))
    soft('key', (-2.35, -3.1, 2.72), (0, 0, 0.6), 1.5, 0.95, 11.0); soft('fill', (2.7, -3.5, 2.0), (0, 0, 0.6), 0.55, 1.7, 3.2)
    s = bpy.data.lights.new('sun', 'SUN'); s.energy = 9.0; s.angle = math.radians(1.6); s.color = (1.0, 0.86, 0.66); o = bpy.data.objects.new('sun', s); bpy.context.scene.collection.objects.link(o); d = Vector((0.16, -math.cos(math.radians(46)), -math.sin(math.radians(46)))); o.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()


def toolwall(m):
    x0, x1, z0, z1 = 0.66, 2.24, 1.36, 2.36; y = BACK - 0.022; f = y - 0.022; box('panel', x0, x1, f, y, z0, z1, m['birch'], 0.003, 'full'); mm = 0.001
    for x in (x0 + 0.05, x1 - 0.05): box('batten', x - 0.02, x + 0.02, y, BACK, z0, z1, m['pine'], 0)
    for x, z in ((x0 + 0.05, z0 + 0.05), (x1 - 0.05, z0 + 0.05), (x0 + 0.05, z1 - 0.05), (x1 - 0.05, z1 - 0.05)): lathe('screw', [(0, 0), (0.008, 0), (0.006, 0.003), (0, 0.004)], m['brass'], 14, (x, f, z), (90, 0, 0))
    def peg(x, z, l=0.03): rod('peg', (x, f, z), (x, f - l, z + 0.004), 0.003, m['black'], 8)
    g = f - 0.012
    for i, (L, a) in enumerate(((0.125, 8), (0.137, 9), (0.150, 10), (0.163, 11), (0.176, 12), (0.189, 13), (0.202, 14), (0.215, 15), (0.232, 17), (0.250, 19))): x = 0.735 + i * 0.044 + i * i * 0.0006; T.spanner(m, L, a * mm, (x, g, 2.300)); peg(x, 2.300 - L + a * mm * 0.8 - a * mm * 0.9, 0.018)
    for i, (L, d, c) in enumerate(((0.15, 2.5, 'red'), (0.16, 3, 'red'), (0.17, 4, 'red'), (0.18, 5, 'red'), (0.19, 6, 'red'), (0.20, 8, 'red'))): x = 1.325 + i * 0.052 * 1.06; T.hexkey(m, L, d * mm * 1.25, (x, g, 2.305), c); peg(x - 0.02, 2.292, 0.02)
    box('rail', 1.69, 2.19, f - 0.034, f, 2.262, 2.274, m['oak'], 0.002)
    for i, (L, c) in enumerate(((0.21, 'yellow'), (0.24, 'yellow'), (0.27, 'yellow'), (0.22, 'black'), (0.25, 'black'))): T.driver(m, L, c, (1.735 + i * 0.05, f - 0.019, 2.335))
    T.hammer(m, (2.045, g, 2.315)); T.hammer(m, (2.145, g, 2.315), 'orange')
    # second row
    for i, (L, c, w, nz) in enumerate(((0.17, 'red', 0.028, 0.045), (0.20, 'blue', 0.026, 0.065), (0.19, 'red', 0.034, 0.038), (0.23, 'black', 0.034, 0.05))): x = 0.75 + i * 0.092; T.plier(m, L, c, (x, g, 2.000), None, w, nz); peg(x, 1.985 - nz, 0.02)
    T.adjustable(m, 0.25, (1.125, g, 2.000), (0, 4, 0)); T.adjustable(m, 0.20, (1.205, g, 2.000), (0, 4, 0)); T.whip(m, (1.29, g, 2.005)); T.whip(m, (1.365, g, 2.005))
    for i in range(3): T.brush(m, (1.47 + i * 0.05, g, 1.995))
    T.coil(m, (1.72, g, 1.905), 0.088, 6, 'black'); T.coil(m, (1.93, g, 1.905), 0.082, 4, 'red'); peg(1.72, 1.985, 0.05); peg(1.93, 1.98, 0.05)
    lathe('tape', [(0.030, -0.012), (0.048, -0.012), (0.048, 0.012), (0.030, 0.012)], m['blue'], 40, (2.11, g - 0.004, 1.955), (90, 0, 0), closed=True); lathe('tape', [(0.030, -0.009), (0.045, -0.009), (0.045, 0.009), (0.030, 0.009)], m['card'], 40, (2.11, g - 0.004, 1.850), (90, 0, 0), closed=True)
    # third row: large things and a narrow shelf with small tins
    T.saw(m, (0.875, g, 1.545), (0, -4, 0)); T.disc(m, (1.40, g, 1.60)); T.chainring(m, (1.61, g, 1.60), None, 34); T.chainring(m, (1.80, g, 1.61), (0, 20, 0), 30, 'steel'); box('shelf', 1.94, 2.21, f - 0.075, f, 1.535, 1.547, m['oak'], 0.002, 'full')
    for i, c in enumerate(('red', 'cream', 'teal', 'yellow')): r = 0.026; lathe('can', [(0, 0), (r, 0), (r, 0.062), (r + 0.001, 0.064), (r + 0.001, 0.070), (0, 0.071)], m[c], 28, (1.975 + i * 0.064, f - 0.038, 1.547))
    T.spanner(m, 0.30, 0.030, (1.255, g, 1.72), (0, 0, 0), 'steel'); T.spanner(m, 0.27, 0.027, (1.315 - 0.12, g, 1.72), (0, 0, 0), 'steel')


def bench(m):
    x0, x1, y0, y1, z = 0.46, 3.05, BACK - 0.74, BACK - 0.03, 0.90; box('benchtop', x0, x1, y0, y1, z - 0.06, z, m['bench'], 0.006, 'full')
    for x in (x0 + 0.08, 1.75, x1 - 0.08):
        for y in (y0 + 0.07, y1 - 0.07): box('leg', x - 0.024, x + 0.024, y - 0.024, y + 0.024, 0, z - 0.06, m['iron'], 0.003, 'full')
        box('cross', x - 0.018, x + 0.018, y0 + 0.07, y1 - 0.07, z - 0.12, z - 0.06, m['iron'], 0.002)
    box('rail', x0 + 0.08, x1 - 0.08, y0 + 0.055, y0 + 0.085, z - 0.115, z - 0.06, m['iron'], 0.002, 'full'); box('board', x0 + 0.05, x1 - 0.05, y0 + 0.05, y1 - 0.03, 0.235, 0.262, m['bench'], 0.004, 'full')
    # drawers under the top, crates and boxes on the lower board
    box('drawers', 1.86, 2.36, y0 + 0.04, y1 - 0.05, z - 0.40, z - 0.062, m['oak'], 0.003, 'full')
    for i in range(3): a = z - 0.395 + i * 0.111; box('front', 1.872, 2.348, y0 + 0.026, y0 + 0.042, a, a + 0.104, m['oak'], 0.003); lathe('knob', [(0, 0), (0.007, 0), (0.006, 0.010), (0.013, 0.018), (0.011, 0.026), (0, 0.028)], m['brass'], 18, (2.11, y0 + 0.026, a + 0.052), (90, 0, 0))
    T.crate(m, 0.62, 1.02, y0 + 0.10, y1 - 0.10, 0.262, 0.52); T.crate(m, 1.10, 1.50, y0 + 0.08, y1 - 0.10, 0.262, 0.52); box('carton', 1.53, 1.80, y0 + 0.10, y1 - 0.12, 0.262, 0.46, m['card'], 0.002, 'full'); box('carton', 1.55, 1.78, y0 + 0.13, y1 - 0.15, 0.46, 0.60, m['card'], 0.002, 'full')
    for i in range(5): T.ring('tube', 0.10, 0.018, m['rubber'], (0.82 + 0.02 * math.sin(i * 2.1), y0 + 0.34, 0.33 + i * 0.045), (6 * math.sin(i), 5 * math.cos(i * 1.7), 0), 40, 10)
    for i in range(6): T.bottle(m, (1.17 + (i % 3) * 0.12, y0 + 0.20 + (i // 3) * 0.16, 0.275), ('teal', 'orange', 'white', 'yellow', 'red', 'teal')[i], 0.036, 0.25)
    # on the top: tea, kettle, parts, vise
    T.teatray(m, (0.80, y0 + 0.30, z + 0.003), (0, 0, 14)); T.kettle(m, (1.18, y1 - 0.21, z + 0.012), (0, 0, -18)); lathe('coaster', [(0, 0), (0.12, 0), (0.12, 0.012), (0, 0.012)], m['oak'], 40, (1.18, y1 - 0.21, z))
    T.rag(m, (1.62, y0 + 0.22, z), 0.42, 0.30, 'cloth', 4, (0, 0, 8)); T.cassette(m, (1.52, y0 + 0.20, z + 0.022), (0, 0, 0)); T.spring(m, (1.62, y0 + 0.13, z + 0.043), (0, 90, 24)); T.disc(m, (1.78, y0 + 0.24, z + 0.030), (84, 0, 0)); T.bottle(m, (1.42, y1 - 0.16, z), 'red', 0.027, 0.17); T.bottle(m, (1.49, y1 - 0.20, z), 'teal', 0.024, 0.14)
    lathe('jar', [(0, 0), (0.042, 0), (0.044, 0.004), (0.044, 0.10), (0.042, 0.10), (0.042, 0.006), (0, 0.006)], m['porcelain'], 32, (1.95, y1 - 0.17, z), keep='')
    for i in range(7): a = i * 0.9; T.rod('pencil', (1.95 + 0.012 * math.cos(a), y1 - 0.17 + 0.012 * math.sin(a), z + 0.01), (1.95 + 0.038 * math.cos(a), y1 - 0.17 + 0.038 * math.sin(a), z + 0.17 + 0.012 * (i % 3)), 0.0038, m[('yellow', 'red', 'pine', 'blue', 'pine', 'green', 'steel')[i]], 6)
    T.vise(m, (2.62, y0 + 0.115, z)); box('smallbox', 2.05, 2.25, y1 - 0.24, y1 - 0.08, z, z + 0.10, m['card'], 0.002); box('smallbox', 2.08, 2.22, y1 - 0.23, y1 - 0.10, z + 0.10, z + 0.165, m['cream'], 0.002)


def corner(m):
    """Left side: table with the truing stand in the light of the window, wheels on the wall, plants on the sill, tyres on the floor."""
    x0, x1, y0, y1, z = -1.86, -0.98, BACK - 0.66, BACK - 0.10, 0.80; box('tabletop', x0, x1, y0, y1, z - 0.045, z, m['oak'], 0.006, 'full')
    for x in (x0 + 0.06, x1 - 0.06):
        for y in (y0 + 0.06, y1 - 0.06): box('leg', x - 0.021, x + 0.021, y - 0.021, y + 0.021, 0, z - 0.045, m['oak'], 0.004, 'full')
    box('shelf', x0 + 0.05, x1 - 0.05, y0 + 0.05, y1 - 0.05, 0.22, 0.24, m['oak'], 0.003, 'full'); T.truing(m, (-1.42, BACK - 0.38, z), (0, 0, 32)); T.crate(m, -1.74, -1.40, y0 + 0.08, y1 - 0.08, 0.24, 0.44); box('carton', -1.34, -1.08, y0 + 0.09, y1 - 0.10, 0.24, 0.42, m['card'], 0.002, 'full')
    T.tinpot(m, (-1.66, BACK + 0.03, 1.10), ('yellow', 'green', 'red'), 0.056, 0.13, 0, 3); T.tinpot(m, (-0.60, BACK + 0.02, 1.10), ('cream', 'red', 'blue'), 0.060, 0.14, 2, 5); T.tinpot(m, (-0.43, BACK - 0.0, 1.10), ('teal', 'cream', 'yellow'), 0.045, 0.10, 0, 8)
    # between window and tools: a wheel with tyre on a hook, a second tyre behind it
    T.tyre(m, (0.215, BACK - 0.05, 1.955)); T.wheel(m, (0.175, BACK - 0.125, 1.925), (0, 7, 0), keep='full'); rod('hook', (0.175, BACK, 2.215), (0.175, BACK - 0.18, 2.225), 0.009, m['iron'], 12); rod('hookend', (0.175, BACK - 0.175, 2.222), (0.175, BACK - 0.185, 2.26), 0.009, m['iron'], 12)
    for x, z_ in ((-2.36, 2.02), (-2.92, 2.02)): T.wheel(m, (x, BACK - 0.10, z_), (0, x * 30, 0), keep='full'); rod('hook', (x, BACK, z_ + 0.28), (x, BACK - 0.15, z_ + 0.29), 0.009, m['iron'], 12)
    for i in range(4): T.tyre(m, (-0.50 + 0.012 * math.sin(i * 2.4), BACK - 0.44 + 0.012 * math.cos(i * 1.9), 0.033 + i * 0.062), (90, 0, i * 25), keep='full')
    T.pump(m, (2.72, BACK - 0.95, 0), (0, 0, 20)); T.stool(m, (2.05, BACK - 1.28, 0), (0, 0, 12))


def print_(path, W=420, H=560):
    """Print for the wall: ridges one behind the other, a sun, a trail; three inks on cream paper."""
    from scipy.ndimage import gaussian_filter1d
    from PIL import Image
    g = np.random.default_rng(12); y, x = np.mgrid[0:H, 0:W]; P = np.ones((H, W, 3)) * (0.80, 0.70, 0.52); P[(x - 285) ** 2 + (y - 150) ** 2 < 62 ** 2] = (0.70, 0.17, 0.06)
    for i, c in enumerate(((0.46, 0.50, 0.44), (0.24, 0.34, 0.31), (0.09, 0.19, 0.18), (0.035, 0.085, 0.085))): r = gaussian_filter1d(np.cumsum(g.normal(0, 7.5 - i, W + 80)), 5 + 2 * i)[40:-40]; r -= r.mean(); P[y > 235 + i * 72 - r * (0.75 + 0.12 * i)] = c
    t = np.linspace(0, 1, 900); X = 215 + 95 * np.sin(t * 9.5) * (0.25 + t); Y = 385 + 150 * t
    for a, b, k in zip(X, Y, t): P[(x - a) ** 2 + ((y - b) * 1.6) ** 2 < (1.6 + 6 * k) ** 2] = (0.80, 0.70, 0.52)
    e = 26; P[:e] = P[-e:] = (0.80, 0.70, 0.52); P[:, :e] = P[:, -e:] = (0.80, 0.70, 0.52); Image.fromarray((P ** (1 / 2.2) * 255).astype(np.uint8)).save(path); return path


def walls(m, tmp):
    x, z, w, h = 2.86, 1.92, 0.50, 0.67; y = BACK - 0.02; f = m['oak']
    for a, b, c, d in ((x - w / 2 - 0.02, x + w / 2 + 0.02, z - h / 2 - 0.02, z - h / 2), (x - w / 2 - 0.02, x + w / 2 + 0.02, z + h / 2, z + h / 2 + 0.02), (x - w / 2 - 0.02, x - w / 2, z - h / 2, z + h / 2), (x + w / 2, x + w / 2 + 0.02, z - h / 2, z + h / 2)): box('picture', a, b, y - 0.012, y + 0.02, c, d, f, 0.002)
    def fn(n): t = n.new('TexImage'); t.image = bpy.data.images.load(print_(os.path.join(tmp, 'print.png'))); n.put(t.inputs[0], n.new('UVMap').outputs[0]); return dict(color=t.outputs[0])
    add('print', [(x - w / 2, y, z - h / 2), (x + w / 2, y, z - h / 2), (x + w / 2, y, z + h / 2), (x - w / 2, y, z + h / 2)], [(0, 1, 2, 3)], material('print', rough=0.6, fn=fn), uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
    # conduit with switch and socket
    rod('pipe', (0.555, BACK - 0.012, 1.05), (0.555, BACK - 0.012, 2.53), 0.009, m['steel'], 12); rod('pipe', (0.555, BACK - 0.012, 2.53), (0.74, BACK - 0.012, 2.53), 0.009, m['steel'], 12); box('switch', 0.52, 0.59, BACK - 0.028, BACK, 1.20, 1.31, m['white'], 0.006); box('rocker', 0.535, 0.575, BACK - 0.034, BACK - 0.02, 1.225, 1.285, m['porcelain'], 0.004)
    # clock over the shelf on the left, shelf with boxes
    box('shelf', -3.30, -2.02, BACK - 0.24, BACK, 1.26, 1.29, m['oak'], 0.003, 'full')
    for q in (-3.15, -2.17): box('bracket', q - 0.012, q + 0.012, BACK - 0.20, BACK, 1.20, 1.26, m['iron'], 0.002)
    for i, (a, b, h_, c) in enumerate(((-3.24, -3.02, 0.17, 'card'), (-2.99, -2.80, 0.12, 'cream'), (-2.76, -2.52, 0.15, 'card'), (-2.44, -2.30, 0.20, 'teal'))): box('carton', a, b, BACK - 0.21, BACK - 0.04, 1.29, 1.29 + h_, m[c], 0.003)
    T.tinpot(m, (-2.13, BACK - 0.12, 1.29), ('cream', 'blue', 'red'), 0.055, 0.12, 1, 14)


def stand(m):
    r, h = STAND; o = lathe('standedge', [(r - 0.012, 0.012), (r - 0.012, h - 0.030), (r, h - 0.028), (r, h - 0.0015), (r - 0.0015, h)], m['ply'], 128, keep='edge', cap=False); lathe('standfoot', [(r - 0.045, 0.0), (r - 0.045, h - 0.028), (r - 0.012, h - 0.028)], m['iron'], 96, keep='', cap=False); lathe('standtop', [(0, h), (r - 0.0015, h)], m['top'], 128, keep='top', smooth=False, cap=False)


def build(tmp):
    s = bpy.context.scene; m = surfaces(T.M()); room(m); lamps(m); toolwall(m); bench(m); corner(m); walls(m, tmp); stand(m); T.kilim(T.kilim_picture(os.path.join(tmp, 'kilim.png')), -1.16, 2.18, 1.22, 1.80, 84); w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True; next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND').inputs[0].default_value = (0, 0, 0, 1); return m


# ---- pictures ----------------------------------------------------------------------------------------------------------------------
def shoot(view, size, samples, path, threads=2):
    """→ linear picture (h, w, 3), top row first."""
    s = bpy.context.scene; r = s.render; r.engine = 'CYCLES'; c = s.cycles; c.device = 'CPU'; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = 0.012; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.max_bounces = 9; c.diffuse_bounces = 5; c.glossy_bounces = 4; c.transmission_bounces = 9; c.transparent_max_bounces = 12; c.caustics_reflective = False; c.caustics_refractive = False; c.sample_clamp_indirect = 6.0; c.blur_glossy = 0.6; r.threads_mode = 'FIXED'; r.threads = threads; r.use_persistent_data = True; c.use_light_tree = True
    q = bpy.data.cameras.new('cam'); o = bpy.data.objects.new('cam', q); s.collection.objects.link(o); s.camera = o; q.clip_start = 0.02; soft = [k for k in bpy.data.objects if k.name.split('.')[0] in ('key', 'fill', 'shop', 'mullion')]
    if view == 'env':
        q.type = 'PANO'; q.panorama_type = 'EQUIRECTANGULAR'; o.location = (0, 0, 0.70); o.rotation_euler = (math.pi / 2, 0, 0); W, H = 1024, 512
    elif view == 'all': q.angle = math.radians(74); o.location = (2.6, -6.9, 2.2); o.rotation_euler = (Vector((-0.5, 2.0, 0.9)) - Vector(o.location)).to_track_quat('-Z', 'Y').to_euler(); W, H = 1200, 800
    else:
        o.location = EYE; o.rotation_euler = (math.pi / 2, 0, 0); W, H = (WIDTH, TALL[0]) if view == 'room' else (round(WIDTH / 3), TALL[1]); q.sensor_fit = 'HORIZONTAL'; q.sensor_width = 36; q.lens = 36 / (2 * WIDE); q.shift_y = ((UP - KNEE) if view == 'room' else (-KNEE - DOWN)) / (2 * 2 * WIDE); q.dof.use_dof = True; q.dof.focus_distance = 6.4; q.dof.aperture_fstop = q.lens / 16.0
    r.resolution_x, r.resolution_y = round(W * size), round(H * size); r.resolution_percentage = 100; r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '32'; r.filepath = path
    for k in soft: k.visible_camera = view == 'env'
    bpy.ops.render.render(write_still=True); i = bpy.data.images.load(path if path.endswith('.exr') else path + '.exr', check_existing=False); i.colorspace_settings.name = 'Non-Color'; w, h = i.size; a = np.empty(w * h * 4, np.float32); i.pixels.foreach_get(a); return a.reshape(h, w, 4)[::-1, :, :3].copy()


def tone(c, e=1.0):
    """The curve of the game (globals.js), so that room and bike belong together. → display colours 0..1"""
    c = np.maximum(c, 0) * e; m = c.max(-1, keepdims=True); k = 0.55 * m * m / (m * m + 9); c = c + (m - c) * k; c = c * (c * 2.43 + 0.16) / (c * (c * 2.36 + 0.66) + 0.13); return np.clip(c, 0, 1) ** (1 / 2.2)


# ---- file for the game ------------------------------------------------------------------------------------------------------------------
MOST = 36.0                                                               # brightest light of the picture all around; stored as its cube root


def grade(c):
    """Linear light → finished display colours of the room: the curve of the game, a little warmth in the light parts."""
    d = tone(c, 1.0); return np.clip(d, 0, 1)


def shapes():
    """Everything that stands at its own depth, as one list of triangles. What the camera never sees is left out."""
    V, F, n = [], [], 0; eye = np.array(EYE); dg = bpy.context.evaluated_depsgraph_get(); count = {}
    for o in list(bpy.data.objects):
        k = KEEP.get(o.name, '')
        if o.type not in ('MESH', 'CURVE') or k not in ('full', 'only', 'edge'): continue
        for m in list(o.modifiers): m.show_viewport = False
        if o.type == 'CURVE': o.data.bevel_resolution = 0
        dg.update(); e = o.evaluated_get(dg); me = e.to_mesh(); me.calc_loop_triangles(); v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); t = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get('vertices', t); t = t.reshape(-1, 3); M = np.array(o.matrix_world); v = v @ M[:3, :3].T + M[:3, 3]; e.to_mesh_clear()
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]; q = np.cross(b - a, c - a); q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12; mid = (a + b + c) / 3; w = eye - mid; w /= np.linalg.norm(w, axis=1, keepdims=True); face = (q * w).sum(1)
        if np.linalg.det(M[:3, :3]) < 0: face = -face
        name = o.name.split('.')[0]; closed = name not in ('wall', 'reveal', 'side', 'ceiling', 'kilim', 'spokes'); keep = (face > -0.12) if closed else np.ones(len(t), bool); D = np.maximum(v[:, 1] - EYE[1], 0.05); X = v[:, 0] / D; Z = (v[:, 2] - EYE[2]) / D; g = 0.05
        out = np.stack([X < -WIDE - g, X > WIDE + g, Z > UP + g, Z < -DOWN - g, v[:, 1] < EYE[1] + 0.3]); keep &= ~out[:, t].all(2).any(0); t = t[keep]
        if len(t): used, i = np.unique(t, return_inverse=True); V.append(v[used]); F.append(i.reshape(-1, 3) + n); n += len(used); count[name] = count.get(name, 0) + len(t)
    print('triangles', sum(count.values()), sorted(count.items(), key=lambda q: -q[1])[:16]); return np.concatenate(V), np.concatenate(F)


def light_of(env):
    """Light from the six sides (game axes) out of the picture all around; the lamp in front counts as a light of its own."""
    h, w = env.shape[:2]; y = (0.5 - (np.arange(h) + 0.5) / h) * math.pi; x = ((np.arange(w) + 0.5) / w - 0.5) * 2 * math.pi; Y, X = np.meshgrid(y, x, indexing='ij'); d = np.stack([np.cos(Y) * np.sin(X), np.sin(Y), -np.cos(Y) * np.cos(X)], -1); area = np.cos(Y); k = np.array(KEY); k = k / np.linalg.norm(k); e = np.where(((d @ k) > 0.90)[..., None], np.minimum(env, 1.0), env); o = []
    for a in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)): g = np.maximum(d @ np.array(a, float), 0) * area; c = (e * g[..., None]).sum((0, 1)) / g.sum(); c = 0.45 * c + 0.55 * c @ np.array([0.30, 0.59, 0.11]) * np.array([1.02, 1.0, 0.97]); o.append([round(float(q), 4) for q in c])      # half way to white light: white paint is white
    return o


# Soft lights that only the bike sees, as a photographer puts them up around it: middle, half sides, light, colour (game axes, from the middle of the bike)
BOXES = (((2.5, 0.75, -1.5), (0.26, 0.95), 6.0, (1.0, 0.95, 0.88)), ((-2.6, 0.7, -1.2), (0.22, 0.9), 4.5, (0.95, 0.98, 1.0)))


def studio(env):
    h, w = env.shape[:2]; y = (0.5 - (np.arange(h) + 0.5) / h) * math.pi; x = ((np.arange(w) + 0.5) / w - 0.5) * 2 * math.pi; Y, X = np.meshgrid(y, x, indexing='ij'); d = np.stack([np.cos(Y) * np.sin(X), np.sin(Y), -np.cos(Y) * np.cos(X)], -1); e = env.copy()
    # walls and floor one step darker than they are, the floor two: then lamps and windows stand out in paint and metal and every tube gets a dark lower side
    l = e.max(-1, keepdims=True); k = np.clip((l - 0.8) / 1.6, 0, 1); k = k * k * (3 - 2 * k); low = np.clip(0.5 - d[..., 1:2] * 4, 0, 1); e = e * (k + (1 - k) * (0.62 - 0.30 * low)); room = e.copy()
    for c, (a, b), L, col in BOXES:
        c = np.array(c, float); n = c / np.linalg.norm(c); u = np.cross((0, 1, 0), n); u /= np.linalg.norm(u); v = np.cross(n, u); q = d @ n; t = np.linalg.norm(c) / np.maximum(q, 1e-3); H = d * t[..., None] - c; s = np.maximum(np.abs(H @ u) / a, np.abs(H @ v) / b); k = np.clip((1.04 - s) / 0.08, 0, 1) * (q > 0.05); e = e * (1 - k[..., None]) + np.maximum(e, L * (1 - 0.25 * np.clip(s, 0, 1) ** 2)[..., None] * np.array(col)) * k[..., None]
    # and an arch of light around the camera: every tube, whichever way it runs, gets a clean bright line along its upper side; towards the camera it stays dark, so the flat sides keep a deep colour
    v = np.array([0, 0.11, 1.0]); v /= np.linalg.norm(v); up = np.array([0, 1.0, 0]) - v * v[1]; up /= np.linalg.norm(up); th = np.degrees(np.arccos(np.clip(d @ v, -1, 1))); ps = np.degrees(np.abs(np.arctan2(d[..., 0], d @ up))); st = lambda a, b, q: (lambda t: t * t * (3 - 2 * t))(np.clip((q - a) / (b - a), 0, 1))
    e *= (1 - 0.5 * (1 - st(38, 55, th)))[..., None]; k = st(53, 54.5, th) * (1 - st(62, 69, th)) * (1 - st(62, 100, ps)); L = 14 * (0.62 + 0.38 * st(20, 60, ps)); e = e * (1 - k[..., None]) + np.maximum(e, (L * k)[..., None] * np.array([1.0, 0.975, 0.94]))
    # and a faint wide glow above the camera, gone below it: plain sides run from light to dark instead of being one flat colour
    el = np.degrees(Y); k = st(-6, 26, el) * (1 - st(60, 80, el)) * (1 - st(34, 66, 180 - np.degrees(np.abs(X)))); e = np.maximum(e, (1.15 * k)[..., None] * np.array([1.0, 0.985, 0.96]))
    # half a degree softer, measured as the eye sees it: a nearly flat mirror shows a few points of this picture very large, and hard edges would look like stairs
    q = np.maximum(e, 0) ** (1 / 3); s = 0.5 / 360 * w; n = int(s * 3) + 1; g = np.exp(-0.5 * (np.arange(-n, n + 1) / s) ** 2); g /= g.sum(); q = sum(a * np.roll(q, i, 1) for a, i in zip(g, range(-n, n + 1))); q = np.pad(q, ((n, n), (0, 0), (0, 0)), 'edge'); q = sum(a * q[n + i:n + i + h] for a, i in zip(g, range(-n, n + 1))); return q ** 3, room


KEY = (-2.35, 2.12, 3.1)                                                  # towards the lamp in front (game axes)


def pack(dir_, out='assets/models/kit_atolye.glb', quality=93):
    from PIL import Image
    from glb import Glb
    load = lambda n: np.load(os.path.join(dir_, n + '.npy')).astype(np.float32); plain = load('env'); env, dim = studio(plain); width = WIDTH
    fit = lambda a, w, h: np.stack([np.asarray(Image.fromarray(a[..., i].astype(np.float32)).resize((w, h), Image.LANCZOS)) for i in range(3)], -1); part = lambda n, h: np.clip(fit(grade(load(n)), width, h), 0, 1); pic = np.concatenate([part('room', TALL[0]), part('low', TALL[1])])
    V, F = shapes(); g = Glb(); p = g.picture('room', pic, quality); e = g.picture('env', np.clip(np.clip(fit(np.maximum(env, 0) ** (1 / 3), 1024, 512), 0, None) / MOST ** (1 / 3), 0, 1), 92); r, h = STAND; n = 96
    z = TALL[0] * (UP + 0.02) / (UP + KNEE); wall = pic[int(z * 0.55):int(z), int(width * 0.3):int(width * 0.7)] ** 2.2; extra = dict(eye=[EYE[0], EYE[2], -EYE[1]], frame=[WIDE, UP, DOWN, KNEE, TALL[0] / sum(TALL)], stand=[r, h], most=MOST, amb=light_of(dim * 1.35), room=[round(float(q), 3) for q in np.median(wall.reshape(-1, 3), 0)], exposure=0.86, env=0.85, key=dict(dir=KEY, color=[1.0, 0.97, 0.94], power=1.9, share=0.36))
    g.mesh('Room', V, np.zeros((len(V), 2)), F, g.material('Room', p), extra); y0 = -4.9; g.mesh('Floor', [(-SIDE, y0, 0), (SIDE, y0, 0), (SIDE, BACK, 0), (-SIDE, BACK, 0)], np.zeros((4, 2)), [(0, 1, 2), (0, 2, 3)], g.material('Floor', e)); a = np.arange(n) * 2 * math.pi / n; g.mesh('Top', [(0, 0, h)] + [(r * math.cos(q), r * math.sin(q), h) for q in a], np.zeros((n + 1, 2)), [(0, i + 1, (i + 1) % n + 1) for i in range(n)], g.material('Top', p)); size = g.save(out); print(out, size, 'bytes;', len(F) + n + 2, 'triangles', len(V), 'points'); print(extra); Image.fromarray((pic * 255 + 0.5).astype(np.uint8)).save(os.path.join(dir_, 'room.png'))


if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('--view', default=''); A.add_argument('--size', type=float, default=0.35); A.add_argument('--samples', type=int, default=32); A.add_argument('--out', default='x.png'); A.add_argument('--bake', default=''); A.add_argument('--pack', default=''); A.add_argument('--exposure', type=float, default=1.0); A.add_argument('--threads', type=int, default=2); A.add_argument('--only', default='room,low,env'); a = A.parse_args()
    from PIL import Image
    bpy.ops.wm.read_factory_settings(use_empty=True); tmp = os.path.dirname(os.path.abspath(a.out)) if a.view else os.path.abspath(a.bake or a.pack); os.makedirs(tmp, exist_ok=True); build(tmp)
    if a.view:
        p = shoot(a.view, a.size, a.samples, os.path.splitext(os.path.abspath(a.out))[0] + '.exr', a.threads); np.save(os.path.splitext(a.out)[0] + '.npy', p.astype(np.float16)); Image.fromarray((tone(p, a.exposure) * 255 + 0.5).astype(np.uint8)).save(a.out); os.remove(os.path.splitext(os.path.abspath(a.out))[0] + '.exr'); print('mean', p.mean((0, 1)), 'median', np.median(p, (0, 1)))
    if a.bake:
        for v in a.only.split(','): f = os.path.join(tmp, v + '.exr'); np.save(os.path.join(tmp, v + '.npy'), shoot(v, a.size, a.samples, f, a.threads).astype(np.float16)); os.remove(f); print(v, 'done')
    if a.pack: pack(tmp)
