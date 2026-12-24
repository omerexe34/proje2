"""Rider generator A, part 1: who the rider is. Body build and wardrobe parameters, and the skeleton in the rest pose.

Everything downstream (body, garments, gloves, shoes, helmet, weights, empties) reads a `Rider` and the joint table made
from it, so a different person is a different set of numbers here, not different code.
Axes: Blender (X forward, Y = rider's left, Z up), metres. 'L' is modelled, 'R' is its mirror image in Y.
"""
import math
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Rider:
    name: str = 'kaan'
    seed: int = 7
    tex: int = 2048                 # texture size of top and trousers
    relief: float = 1.35            # how much the baked folds are exaggerated
    # --- build ---------------------------------------------------------------------------------------------------
    height: float = 1.82
    shoulder: float = 1.03          # shoulder joint distance, relative to the reference
    hip: float = 0.97               # hip joint distance
    chest: float = 1.0              # rib cage girth
    waist: float = 1.0
    muscle: float = 1.0             # 0 slim, 1 athlete, 1.6 massive
    fat: float = 0.0                # 0 lean … 1 belly
    bust: float = 0.0               # 0 flat, 1 = athletic woman
    glute: float = 1.0
    limb: float = 1.0               # overall limb thickness
    hand: float = 1.04
    foot: float = 1.0
    # --- wardrobe (used by the garment, glove, shoe and helmet modules) --------------------------------------------
    top: dict = field(default_factory=lambda: dict(kind='factory', sleeve=.94, race=1.32, ease=0.055, arm=(.006, .0085, .0085, .0085, .0075, .005, .0036), hem=(.045, .095, .138), drop=.048, collar=0.022, cuff=0.034, tris=15000, along=.035, folds_=dict(back=.6, small=1.0, tail=1.1), creases=dict(upper=.9, bend=1.0), fit=dict(gap=((-.22, .030), (-.12, .014), (0, .008), (.10, .008)), fold_=.005), sim=dict(mix=.5, mu=.06, press=4000, n2=1100)))
    bottom: dict = field(default_factory=lambda: dict(kind='race_pants', pleat=1.3, rows=(8, 42), leg=1.0, ease=0.045, kneepad=1.0, cuff=0.036))
    helmet: str = 'fullface'
    number: str = '07'
    goggles: str = ''               # item of assets/models/gear_head.glb (the cast; Kaan has his own)
    pads: bool = False              # knee guards as a mesh of their own
    skin: tuple = (196, 146, 116)   # sRGB
    hair: tuple = (58, 38, 28)
    face: str = ''                  # '' = hidden, 'beard', 'gaiter'
    braid: float = 0.0              # length of the braid, metres
    arms: str = ''                  # under short sleeves: 'skin' or 'base' (long-sleeved base layer)


V = lambda *a: np.array(a, float)
nrm = lambda v: v / (np.linalg.norm(v) + 1e-12)

CHILD = {'hips': 'spine1', 'spine1': 'spine2', 'spine2': 'chest', 'chest': 'neck', 'neck': 'head'}
PARENT = {'spine1': 'hips', 'spine2': 'spine1', 'chest': 'spine2', 'neck': 'chest', 'head': 'neck'}
for _s in 'RL':
    CHILD.update({'clav' + _s: 'upperArm' + _s, 'upperArm' + _s: 'foreArm' + _s, 'foreArm' + _s: 'hand' + _s,
                  'thigh' + _s: 'shin' + _s, 'shin' + _s: 'foot' + _s, 'foot' + _s: 'toe' + _s})
    PARENT.update({'clav' + _s: 'chest', 'upperArm' + _s: 'clav' + _s, 'foreArm' + _s: 'upperArm' + _s, 'hand' + _s: 'foreArm' + _s,
                   'thigh' + _s: 'hips', 'shin' + _s: 'thigh' + _s, 'foot' + _s: 'shin' + _s, 'toe' + _s: 'foot' + _s})
BONES = ['hips', 'spine1', 'spine2', 'chest', 'neck', 'head'] + [b + s for s in 'RL' for b in
         ('clav', 'upperArm', 'foreArm', 'hand', 'thigh', 'shin', 'foot', 'toe')]


def rot_axis(axis, a):
    x, y, z = nrm(np.asarray(axis, float)); c, s = math.cos(a), math.sin(a); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


# free choices inside the contract's rest pose: direction of the elbow bend and roll of the fist about the forearm
ARM = dict(out=45.0, fwd=20.0, bend=35.0, plane=0.0, roll=-40.0)


def joints(r, arm=None):
    """Joint positions (Blender axes) plus the hand frames. Returns (J, E, F): heads, tails of leaf bones, frames."""
    s = r.height / 1.80
    A = dict(ARM); A.update(arm or {})
    J, E, F = {}, {}, {}
    thigh = shin = 0.430 * s; ank = 0.101 * s
    hx, hy = 0.0, 0.098 * s * r.hip
    ay = 0.118 * s * (0.5 + 0.5 * r.hip); ax = -0.036 * s
    d = 2 * thigh * math.cos(math.radians(15.5))                                   # knee bent 31 degrees
    hz = ank + math.sqrt(d * d - (ax - hx) ** 2 - (ay - hy) ** 2)
    J['hips'] = V(0, 0, hz)
    for n, x, z in (('spine1', 0.000, .098), ('spine2', 0.003, .218), ('chest', -0.004, .350), ('neck', -0.010, .524), ('head', 0.022, .630)):
        J[n] = V(x * s, 0, hz + z * s)
    E['head'] = J['head'] + V(0.02, 0, .20) * s
    sy = 0.185 * s * r.shoulder
    for S in 'LR':
        m = 1 if S == 'L' else -1
        mir = lambda v: V(v[0], v[1] * m, v[2])
        sh = V(-0.006 * s, sy, hz + 0.488 * s)
        J['clav' + S] = mir(V(0.012 * s, 0.030 * s, hz + 0.492 * s))
        o, f = math.radians(A['out']), math.radians(A['fwd'])
        u = nrm(V(math.sin(f), math.sin(o), -math.cos(o)))                        # upper arm: 45 out, 20 forward
        fw = nrm(V(1, 0, 0) - u * u[0])                                           # bend towards the front …
        ax_ = np.cross(u, fw)                                                     # … about this axis, turned by `plane` around the upper arm
        ax_ = rot_axis(u, math.radians(A['plane'])) @ ax_
        fa = rot_axis(ax_, math.radians(A['bend'])) @ u
        el = sh + u * 0.300 * s; wr = el + fa * 0.260 * s
        J['upperArm' + S], J['foreArm' + S], J['hand' + S] = mir(sh), mir(el), mir(wr)
        # hand frame: X = along the forearm, Z = bar axis pointing to the rider's right, Y = back of the hand (up)
        right = V(0, -1, 0); z = nrm(right - fa * right.dot(fa)); z = rot_axis(fa, math.radians(A['roll'])) @ z
        y = np.cross(z, fa)
        E['hand' + S] = mir(wr + fa * 0.10 * s)
        fx = V(fa[0], fa[1] * m, fa[2]); y = V(y[0], y[1] * m, y[2]); z = np.cross(fx, y)
        F['hand' + S] = np.stack([fx, y, z], 1)                                   # columns: X, Y(up/dorsal), Z(right)
        J['thigh' + S] = mir(V(hx, hy, hz)); an = V(ax, ay, ank)
        hp = V(hx, hy, hz); mid = (hp + an) / 2; ch = an - hp
        pole = V(1, 0.10, 0); pole = nrm(pole - ch * pole.dot(ch) / ch.dot(ch))
        kn = mid + pole * math.sqrt(max(0, thigh ** 2 - ch.dot(ch) / 4))
        J['shin' + S], J['foot' + S] = mir(kn), mir(an)
        J['toe' + S] = mir(V(ax + 0.128 * s, ay + 0.004, 0.030 * s)); E['toe' + S] = mir(V(ax + 0.215 * s, ay + 0.004, 0.026 * s))           # ball of the foot over the pedal axle
    return J, E, F


def empties(r, J, F):
    """name -> (bone, position, X axis, Y-up axis) in Blender axes (docs/CONTRACT.md section 5)."""
    s = r.height / 1.80; out = {}
    for S in 'RL':
        f = F['hand' + S]
        out['grip' + S] = ('hand' + S, J['hand' + S] + f[:, 0] * 0.082 * s * r.hand - f[:, 1] * 0.021 * s * r.hand, f[:, 0], f[:, 1])
        b = J['toe' + S]
        out['sole' + S] = ('foot' + S, V(b[0], b[1], 0), V(1, 0, 0), V(0, 0, 1))
    out['seat'] = ('hips', J['hips'] + V(-0.035, 0, -0.118) * s, V(1, 0, 0), V(0, 0, 1))
    out['headCenter'] = ('head', J['head'] + V(0.022, 0, 0.118) * s, V(1, 0, 0), V(0, 0, 1))
    return out
