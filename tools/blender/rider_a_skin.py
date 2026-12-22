"""Rider generator A, part 9: forward kinematics, linear blend skinning and the weight painting (as functions of the skeleton)."""
import math
import numpy as np
from scipy import sparse
from rider_a_spec import BONES, PARENT, CHILD, nrm, rot_axis, V
from rider_a_sdf import step

BI = {b: i for i, b in enumerate(BONES)}

# The game's neutral attack stance as local rotation vectors (degrees, Blender axes, left side), measured from riderPoses.js.
# Cloth is simulated part of the way into this pose and then un-posed, so folds sit where riding makes them.
ATTACK = {'hips': (0, 42.4, 0), 'spine1': (0, 5.6, 0), 'spine2': (0, 6.4, 0), 'chest': (0, 4, 0), 'neck': (0, -21, 0), 'head': (0, -25.8, 0), 'clav': (.9, 0, -11.3),
          'upperArm': (39.6, -5, 5.5), 'foreArm': (0, -43, -43), 'hand': (7.5, 16.8, 39), 'thigh': (2.7, -68.5, 9.7), 'shin': (-4, 40.4, 1.2), 'foot': (.8, -20.4, -9.6), 'toe': (0, 0, 0)}

# The stances in which the cloth is simulated: joints near the middle of the range the game uses (hips 45-115 deg, knees and elbows around 50 deg).
# The top gets less hip bend: it has to hang freely over the lap, a deep hip crease would only catch it.
_K = dict(hips=.6, spine1=.6, spine2=.6, chest=.6, neck=.5, head=.5, clav=.75, upperArm=.75, foreArm=.75, hand=.5, thigh=.85, shin=.95, foot=.6, toe=0)
STANCE = {b: tuple(_K[b] * a for a in v) for b, v in ATTACK.items()}
STANCE_TOP = {**STANCE, 'thigh': tuple(.52 * a for a in ATTACK['thigh'])}

# A few extremes of the game's pose range, used to keep hidden layers hidden.
RANGE = [ATTACK,
         {**ATTACK, 'upperArm': (50, -20, 33), 'foreArm': (0, -61, -61), 'hand': (2, 13, 56), 'thigh': (5, -95, 28), 'shin': (-7, 60, 2), 'foot': (5, -28, -26)},                                  # crouch
         {'hips': (0, 28, 0), 'spine1': (0, 4, 0), 'spine2': (0, 4, 0), 'chest': (0, 3, 0), 'neck': (0, -12, 0), 'head': (0, -15, 0), 'clav': (-5, 0, -11), 'upperArm': (27, 1, -42), 'foreArm': (0, 17, 17), 'hand': (2, -10, 8), 'thigh': (0, -20, 10), 'shin': (0, 8, 0), 'foot': (-2, -12, -10)},
         {'hips': (0, 86, 0), 'spine1': (0, -2, 0), 'spine2': (0, -1, 0), 'chest': (0, -1, 0), 'neck': (0, -22, 0), 'head': (0, -27, 0), 'clav': (18, -1, -21), 'upperArm': (19, -47, 32), 'foreArm': (0, -40, -40), 'hand': (4, 30, 23), 'thigh': (5, 17, 11), 'shin': (0, -2, 0), 'foot': (-6, -23, -11)},      # superman
         {'hips': (0, 64, 0), 'spine1': (0, 4, 0), 'spine2': (0, 4, 0), 'chest': (0, 3, 0), 'neck': (0, -28, 0), 'head': (0, -34, 0), 'clav': (-5, -1, 5), 'upperArm': (9, 67, 4), 'foreArm': (0, 20, 20), 'hand': (0, 0, 0), 'thigh': (5, -108, 4), 'shin': (-5, 50, 2), 'foot': (0, -25, -2)},                    # tuck
         {'hips': (0, 88, 0), 'neck': (0, -10, 0), 'head': (0, -10, 0), 'upperArm': (30, 10, -30), 'foreArm': (0, 12, 12), 'thigh': (6, 4, 6), 'shin': (0, 10, 0), 'foot': (0, 20, 0)}]                    # flat on the ground


def fk(J, local, scale=1.0):
    """Skinning matrices (rest → posed) from local rotation vectors in degrees; symmetric for 'L'/'R'. hips stay in place."""
    M = {}
    for b in BONES:
        S = b[-1] if b[-1] in 'RL' and b[:-1] in local else ''; v = np.array(local.get(b[:-1] if S else b, (0, 0, 0)), float)
        if S == 'R': v = v * [-1, 1, -1]
        a = np.linalg.norm(v); R = rot_axis(v, math.radians(a * scale)) if a > 1e-6 else np.eye(3); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = J[b] - R @ J[b]
        M[b] = M[PARENT[b]] @ T if b in PARENT else T
    return M


def posed(J, F, M):
    ap = lambda m, p: m[:3, :3] @ p + m[:3, 3]
    return {b: ap(M[b], J[b]) for b in J}, {b: M[b][:3, :3] @ F[b] for b in F}


def blend(W, M): return np.einsum('nb,bij->nij', W, np.stack([M[b] for b in BONES]))
def lbs(X, W, M):
    A = blend(W, M); return np.einsum('nij,nj->ni', A[:, :3, :3], X) + A[:, :3, 3]
def unlbs(X, W, M):
    A = blend(W, M); return np.linalg.solve(A[:, :3, :3], (X - A[:, :3, 3])[..., None])[..., 0]
def lbs_dir(Nv, W, M):
    A = blend(W, M)[:, :3, :3]; o = np.einsum('nij,nj->ni', A, Nv); return o / (np.linalg.norm(o, axis=1, keepdims=True) + 1e-12)


def smooth_w(W, m, it=4, k=.5):
    A = m.adjacency(); A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    for _ in range(it): W = W * (1 - k) + (A @ W) * k
    return W


def spine_w(z, J, W, soft=.055):
    """hips → spine1 → spine2 → chest by height; writes columns of W (n, bones)."""
    c = [J['spine1'][2], J['spine2'][2], J['chest'][2]]; up = [step(q - soft, q + soft, z) for q in c]
    W[:, BI['hips']] = 1 - up[0]; W[:, BI['spine1']] = up[0] - up[1] * up[0]; W[:, BI['spine2']] = up[0] * up[1] - up[0] * up[1] * up[2]; W[:, BI['chest']] = up[0] * up[1] * up[2]
    return W


def leg_w(P, J, W, body, s):
    """Splits the hips' share into thighs, shins and feet. s: arc length along the leg."""
    for S, m in (('L', 1), ('R', -1)):
        hp, kn, an = J['thigh' + S], J['shin' + S], J['foot' + S]; t = nrm(kn - hp); n = nrm(t + V(0, .10 * m, -.55)); y = P[:, 1] * m
        q = (P - hp) @ n; fr = (P[:, 0] - hp[0]); lo = -.075 + .030 * step(0, .09, fr); hi = .085 + .045 * step(.02, -.10, fr)          # front crease is short, the seat is long
        w = step(lo, hi, q) * step(-.028, .045, y); L1 = np.linalg.norm(kn - hp); L2 = np.linalg.norm(an - kn)
        k = step(L1 - .070, L1 + .062, s); f = step(L1 + L2 - .045, L1 + L2 + .035, s) * .8
        h = W[:, BI['hips']].copy(); own = y > 0
        W[:, BI['thigh' + S]] = h * w * np.where(own, 1 - k, 1); W[:, BI['shin' + S]] = np.where(own, h * w * k * (1 - f), 0); W[:, BI['foot' + S]] = np.where(own, h * w * k * f, 0); W[:, BI['hips']] = h * (1 - w)
    return W


def arm_w(P, J, W, s, on_sleeve):
    """Moves chest/spine weight to clavicles, upper arms and forearms. s: arc length from the shoulder joint; on_sleeve: 0..1."""
    for S, m in (('L', 1), ('R', -1)):
        sh, el, wr = J['upperArm' + S], J['foreArm' + S], J['hand' + S]; u = nrm(el - sh); y = P[:, 1] * m; own = y > 0
        n = nrm(u * .85 + V(0, m, .12) * .9); q = (P - sh) @ n; w = step(-.058, .078, q) * np.where(own, 1, 0); lo = J['chest'][2]; w = np.where(on_sleeve > .5, np.maximum(w, step(.0, .08, s) * own), w * step(lo - .15, lo + .02, P[:, 2])); L1 = np.linalg.norm(el - sh); L2 = np.linalg.norm(wr - el)
        k = step(L1 - .060, L1 + .055, s) * np.where(own, on_sleeve, 0)
        cl = step(.035, .135, y) * step(J['chest'][2] + .055, J['chest'][2] + .150, P[:, 2]) * np.where(own, .85, 0)
        for b in ('hips', 'spine1', 'spine2', 'chest'): c = W[:, BI[b]]; W[:, BI['clav' + S]] += c * (1 - w) * cl; W[:, BI['upperArm' + S]] += c * w * (1 - k); W[:, BI['foreArm' + S]] += c * w * k; W[:, BI[b]] = c * (1 - w) * (1 - cl)
    return W
