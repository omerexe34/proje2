"""Placeholder rider: simple capsules skinned to the contract skeleton. Used by tests until the real riders exist.
Run: $PY tools/blender/mannequin.py  →  tmp/mannequin.glb (git-ignored)"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from bkit import *

reset()
V3 = Vector
def side(s): return -1 if s == 'R' else 1         # rider's right is -Y in Blender
J = {'hips': (0, 0, .93), 'spine1': (.01, 0, 1.03), 'spine2': (.02, 0, 1.15), 'chest': (.03, 0, 1.28), 'neck': (.04, 0, 1.46), 'head': (.06, 0, 1.56)}
ends = {'head': (.07, 0, 1.80)}
import math
for s in 'RL':
    y = side(s)
    J['clav' + s] = (.035, .03 * y, 1.42)
    sh = V3((.03, .185 * y, 1.42)); d = V3((math.sin(math.radians(20)), math.sin(math.radians(45)) * y, -math.cos(math.radians(45)))).normalized()
    el = sh + d * .30
    d2 = (d + V3((.75, -.15 * y, .1))).normalized(); wr = el + d2 * .26
    J['upperArm' + s], J['foreArm' + s], J['hand' + s] = sh, el, wr; ends['hand' + s] = wr + d2 * .1
    hp = V3((0, .10 * y, .93)); an = V3((-.03, .13 * y, .10)); L = .43
    m = (hp + an) / 2; h = math.sqrt(max(0, L * L - (hp - an).length_squared / 4)); kn = m + V3((1, .05 * y, 0)).normalized() * h
    J['thigh' + s], J['shin' + s], J['foot' + s] = hp, kn, an; J['toe' + s] = V3((.11, .14 * y, .03)); ends['toe' + s] = V3((.17, .145 * y, .03))
PAR = {'spine1': 'hips', 'spine2': 'spine1', 'chest': 'spine2', 'neck': 'chest', 'head': 'neck'}
CH = {'hips': 'spine1', 'spine1': 'spine2', 'spine2': 'chest', 'chest': 'neck', 'neck': 'head'}
for s in 'RL':
    PAR.update({'clav' + s: 'chest', 'upperArm' + s: 'clav' + s, 'foreArm' + s: 'upperArm' + s, 'hand' + s: 'foreArm' + s,
                'thigh' + s: 'hips', 'shin' + s: 'thigh' + s, 'foot' + s: 'shin' + s, 'toe' + s: 'foot' + s})
    CH.update({'clav' + s: 'upperArm' + s, 'upperArm' + s: 'foreArm' + s, 'foreArm' + s: 'hand' + s, 'thigh' + s: 'shin' + s, 'shin' + s: 'foot' + s, 'foot' + s: 'toe' + s})
arm = bpy.data.objects.new('Rider', bpy.data.armatures.new('Rider')); bpy.context.collection.objects.link(arm)
select(arm); bpy.ops.object.mode_set(mode='EDIT')
for n, p in J.items():
    b = arm.data.edit_bones.new(n); b.head = p; b.tail = J[CH[n]] if n in CH else ends[n]
for n, p in PAR.items(): arm.data.edit_bones[n].parent = arm.data.edit_bones[p]
bpy.ops.object.mode_set(mode='OBJECT')
R = {'hips': .13, 'spine1': .125, 'spine2': .13, 'chest': .14, 'neck': .06, 'head': .13, 'clav': .06, 'upperArm': .05, 'foreArm': .042, 'hand': .04, 'thigh': .08, 'shin': .055, 'foot': .045, 'toe': .04}
parts = []
for n in J:
    a, b = V3(J[n]), V3(J[CH[n]] if n in CH else ends[n]); r = R[n.rstrip('RL') if n[-1] in 'RL' else n]
    t = np.linspace(-1, 1, 9); L = (b - a).length
    path = [a + (b - a) * ((x + 1) / 2) for x in t]; rad = [r * (1 - .35 * abs(x) ** 4) for x in t]
    slot = 'Helmet' if n == 'head' else 'Gloves' if n.startswith('hand') else 'Shoes' if n[:3] in ('foo', 'toe') else 'Pants' if n[:4] in ('hips', 'thig', 'shin') else 'Jersey'
    col = {'Helmet': '#e8e8e8', 'Gloves': '#222222', 'Shoes': '#333333', 'Pants': '#2b3a55', 'Jersey': '#c03a2a'}[slot]
    o = loft('p_' + n, path, rad, 14, mat('PAINT_' + slot, col, .8)); g = o.vertex_groups.new(name=n); g.add(list(range(len(o.data.vertices))), 1, 'REPLACE'); parts.append(o)
body = join('Body', parts); body.parent = arm; body.modifiers.new('arm', 'ARMATURE').object = arm
def bone_empty(name, bone, loc, x=(1, 0, 0), z=(0, -1, 0)):       # x, z: desired game X / Z axes given in Blender axes
    e = empty(name); e.parent = arm; e.parent_type = 'BONE'; e.parent_bone = bone
    X, Zg = V3(x).normalized(), V3(z); Zg = (Zg - X * Zg.dot(X)).normalized(); Yg = Zg.cross(X)      # game up
    M = Matrix((X, -Zg, Yg)).transposed().to_4x4(); M.translation = V3(loc)      # Blender axes of the empty: x = X, y = -Z_game, z = Y_game
    bpy.context.view_layer.update(); e.matrix_world = M
for s in 'RL':
    w = V3(J['hand' + s]); f = (V3(ends['hand' + s]) - w).normalized(); y = side(s)
    out = V3((0, -1, 0))
    bone_empty('grip' + s, 'hand' + s, w + f * .085, f, out)
    bone_empty('sole' + s, 'foot' + s, (.11, .14 * y, 0))
bone_empty('seat', 'hips', (-.03, 0, .83)); bone_empty('headCenter', 'head', (.075, 0, 1.68))
export_glb('tmp/mannequin.glb', [arm], skins=True)
