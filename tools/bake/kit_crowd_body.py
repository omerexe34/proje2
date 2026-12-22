"""Spectators, part 1: a posable body. Skeleton with inverse kinematics, flesh as a signed distance field (the riders' tables), hands.

Body axes: X forward, Y to the person's left, Z up, metres, feet on z = 0. The finished person is turned into builder axes at the very end
(front = −y). Reuses the toolkit of the riders: tools/blender/rider_a_*.py (distance fields, hand, cloth solver, skinning weights)."""
import math, os, sys
from dataclasses import dataclass
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'blender'))
from rider_a_sdf import F32, Sweep, box, bump, capsule, components, ellipsoid, ev, grad, grid, mesh, mix, plane, smax, smin, sphere, step, vnormals  # noqa: E402,F401
from rider_a_spec import BONES, V, nrm, rot_axis  # noqa: E402,F401
from rider_a_skin import BI, lbs, lbs_dir  # noqa: E402,F401
from rider_a_hand import Hand  # noqa: E402
from scipy.spatial.transform import Rotation as Rot, Slerp  # noqa: E402

PARENT = {'spine1': 'hips', 'spine2': 'spine1', 'chest': 'spine2', 'neck': 'chest', 'head': 'neck'}
for _s in 'LR': PARENT.update({'clav' + _s: 'chest', 'upperArm' + _s: 'clav' + _s, 'foreArm' + _s: 'upperArm' + _s, 'hand' + _s: 'foreArm' + _s, 'thigh' + _s: 'hips', 'shin' + _s: 'thigh' + _s, 'foot' + _s: 'shin' + _s, 'toe' + _s: 'foot' + _s})
MY = np.diag([1.0, -1.0, 1.0])


@dataclass
class Build:
    """Who it is: 1 / 0 everywhere = the riders' reference man of 1.80 m."""
    height: float = 1.78
    shoulder: float = 1.0
    hip: float = 1.0
    chest: float = 1.0
    waist: float = 1.0
    muscle: float = 0.8
    fat: float = 0.1
    bust: float = 0.0
    glute: float = 1.0
    limb: float = 1.0
    hand: float = 1.0
    neck: float = 1.0
    stoop: float = 0.0                                                         # degrees: rounded upper back of old people


def frame(u, h): u = nrm(u); h = nrm(h - u * h.dot(u)); return np.stack([u, h, np.cross(u, h)], 1)


def two_bone(a, t, l1, l2, pole):
    """Elbow or knee between a and t. The target moves closer when it is out of reach. → joint, end"""
    d = t - a; L = np.linalg.norm(d); m = (l1 + l2) * .992
    if L > m: t = a + d * (m / L); d = t - a; L = m
    ch = d / L; x = (l1 * l1 - l2 * l2 + L * L) / (2 * L); y = math.sqrt(max(0, l1 * l1 - x * x)); p = nrm(pole - ch * pole.dot(ch)); return a + ch * x + p * y, t


class Figure:
    """Rest skeleton of a build and the bone rotations of one pose (degrees and metres; lengths are for a 1.80 m person and scale along).

    pose: hips=(forward, left, down, yaw, lean, tilt), spine=(lean, tilt, twist), head=(nod, turn, tilt),
          armL / armR = dict(to=(x, y, z) of the wrist measured from the shoulder joint, y outwards, in the chest's axes; pole=elbow direction, y outwards;
                             x=direction of the fingers, z=direction of the back of the hand (both y outwards); fingers=name or angles),
          footL / footR = (forward, outwards, yaw outwards[, heel lift])"""
    def __init__(s, r, pose):
        s.r, s.pose = r, pose; k = s.s = r.height / 1.80; J = s.J0 = {}; w = .925 * k; J['hips'] = V(0, 0, w)
        for n, x, z in (('spine1', 0, .098), ('spine2', .003, .218), ('chest', -.004, .350), ('neck', -.010, .524), ('head', .022, .630)): J[n] = V(x * k, 0, w + z * k)
        s.l = dict(ua=.292 * k, fa=.252 * k, th=.425 * k, sh=.420 * k); s.ank = .085 * k
        for S, m in (('L', 1), ('R', -1)):
            f = V(1, m, 1); sh = V(-.006 * k, .180 * k * r.shoulder, w + .488 * k); J['clav' + S] = V(.012 * k, .030 * k, w + .492 * k) * f; o = math.radians(pose['arm' + S].get('rest', pose.get('rest', 42))); u = nrm(V(.10, math.sin(o), -math.cos(o))); wr = sh + u * (s.l['ua'] + s.l['fa']) * .985 + V(.045, 0, 0) * k
            el, wr = two_bone(sh, wr, s.l['ua'], s.l['fa'], V(-1, -.1, -.2)); J['upperArm' + S], J['foreArm' + S], J['hand' + S] = sh * f, el * f, wr * f
            hp = V(0, .092 * k * r.hip, w); an = V(-.012 * k, .155 * k, s.ank); kn, an = two_bone(hp, an, s.l['th'], s.l['sh'], V(1, .1, 0)); J['thigh' + S], J['shin' + S], J['foot' + S], J['toe' + S] = hp * f, kn * f, an * f, (an + V(.13, .01, -.055) * k) * f
        s.G0 = s._limb_frames(s.J0, None); s.G = s._solve(pose); s.G1 = s.G

    def _limb_frames(s, J, pole):
        G = {}
        for S, m in (('L', 1), ('R', -1)):
            for a, b, c, p in (('upperArm', 'foreArm', 'hand', V(-1, -.1 * m, -.2)), ('thigh', 'shin', 'foot', V(1, .1 * m, 0))):
                q = p if pole is None else pole[a + S]; h = np.cross(nrm(J[c + S] - J[a + S]), q); G[a + S] = frame(J[b + S] - J[a + S], h); G[b + S] = frame(J[c + S] - J[b + S], h)
        return G

    def _solve(s, pose):
        """Global rotation (rest → pose) of every bone."""
        k = s.s; e = lambda lean, tilt, yaw: Rot.from_euler('ZYX', [yaw, lean, tilt], degrees=True).as_matrix(); h = pose.get('hips', (0,) * 6); R = {}; J = {}; J0 = s.J0; R['hips'] = e(h[4], h[5], h[3]); J['hips'] = J0['hips'] + V(h[0], h[1], -h[2]) * k
        a, b, c = pose.get('spine', (0, 0, 0)); st = s.r.stoop
        for n, q, z in (('spine1', .34, .1), ('spine2', .33, .3), ('chest', .33, .6)): R[n] = R[PARENT[n]] @ e(a * q + st * z, b * q, c * q)
        n_, t_, i_ = pose.get('head', (0, 0, 0)); R['neck'] = R['chest'] @ e(n_ * .4 - st * .35, i_ * .5, t_ * .4); R['head'] = R['neck'] @ e(n_ * .6 - st * .55, i_ * .5, t_ * .6)
        for n in ('spine1', 'spine2', 'chest', 'neck', 'head'): J[n] = J[PARENT[n]] + R[PARENT[n]] @ (J0[n] - J0[PARENT[n]])
        s.grip = {}
        for S, m in (('L', 1), ('R', -1)):
            f = V(1, m, 1); A = pose['arm' + S]; C = R['chest']; J['clav' + S] = J['chest'] + C @ (J0['clav' + S] - J0['chest']); to = C @ (V(*A['to']) * f) * k if not A.get('world') else V(*A['to']) * f * k; pole = C @ (V(*A['pole']) * f); lift = 0
            for _ in range(3):                                                  # the collar bone follows the raised arm
                R['clav' + S] = C @ rot_axis(V(1, 0, 0), math.radians(lift * m)); sh = J['clav' + S] + R['clav' + S] @ (J0['upperArm' + S] - J0['clav' + S]); root = J['clav' + S] + C @ (J0['upperArm' + S] - J0['clav' + S]); el, wr = two_bone(sh, root + to, s.l['ua'], s.l['fa'], pole); lift = float(np.clip((math.degrees(math.asin(np.clip((C.T @ nrm(el - sh))[2], -1, 1))) + 35) * .20, -3, 22))
            J['upperArm' + S], J['foreArm' + S], J['hand' + S] = sh, el, wr; hf = V(*A.get('x', (0, 0, -1))) * f; hb = V(*A.get('z', (0, 1, 0))) * f; hf, hb = C @ hf, C @ hb; x = nrm(hf); z = nrm(hb - x * hb.dot(x)); y = np.cross(z, x) * m; R['hand' + S] = None; s.grip[S] = (x, y, z); s._pole = getattr(s, '_pole', {}); s._pole['upperArm' + S] = pole
            F_ = pose['foot' + S]; ya = math.radians(F_[2]) * m; lift_ = F_[3] if len(F_) > 3 else 0; fw = V(math.cos(ya), math.sin(ya), 0); hp = J['hips'] + R['hips'] @ (J0['thigh' + S] - J0['hips']); heel = V(F_[0] * k, F_[1] * k * m, 0); an = heel + V(0, 0, s.ank + math.sin(math.radians(lift_)) * .14 * k); pk = nrm(fw + V(0, .06 * m, 0)); kn, an = two_bone(hp, an, s.l['th'], s.l['sh'], pk); J['thigh' + S], J['shin' + S], J['foot' + S] = hp, kn, an; R['foot' + S] = R['toe' + S] = rot_axis(V(0, 0, 1), ya) @ rot_axis(V(0, 1, 0), math.radians(lift_)); s._pole['thigh' + S] = pk
        s.J1 = J; G = s._limb_frames(J, s._pole)
        for n in G: R[n] = G[n] @ s.G0[n].T
        for S in 'LR': R['hand' + S] = R['foreArm' + S]
        return R

    def at(s, t=1.0):
        """Joints and skinning matrices (rest → pose) on the way from the rest pose (t = 0) to the pose (t = 1)."""
        R = {n: Slerp([0, 1], Rot.from_matrix(np.stack([np.eye(3), s.G[n]])))(t).as_matrix() for n in BONES}; J, M = {}, {}; J['hips'] = s.J0['hips'] * (1 - t) + s.J1['hips'] * t
        for n in BONES:
            if n != 'hips': J[n] = J[PARENT[n]] + R[PARENT[n]] @ (s.J0[n] - s.J0[PARENT[n]])
        for n in BONES: T = np.eye(4); T[:3, :3] = R[n]; T[:3, 3] = J[n] - R[n] @ s.J0[n]; M[n] = T
        return J, M

    def head_frame(s): return s.J1['head'], s.G['head']


class Flesh:
    """The body as a distance field for given joints and matrices. Both sides are modelled as a left side; the right one is evaluated mirrored."""
    def __init__(b, fig, J=None, M=None):
        r = b.r = fig.r; s = b.s = fig.s; b.fig = fig; J0 = b.J0 = fig.J0; rest = J is None
        if rest: J, M = J0, {n: np.eye(4) for n in BONES}
        b.J, b.M = J, M; mu, fat = r.muscle, r.fat; g = lambda base, m=0.0, f=0.0: base * s * (1 + m * (mu - 1) + f * fat); b.g = g; h = J0['hips']; W, C, Bu = r.waist, r.chest, r.bust; n = r.neck
        T = np.array([(-.095, -.012, g(.060), g(.075, 0, .1), g(.100) * r.hip, 2.2), (-.050, -.008, g(.092, 0, .1), g(.112, .1, .25) * r.glute, g(.160, .05, .10) * r.hip, 2.3), (.000, -.004, g(.104, 0, .35), g(.116, .1, .25) * r.glute, g(.171, .05, .10) * r.hip, 2.35),
             (.060, .000, g(.108, 0, .7), g(.100, .1, .25), g(.160, .05, .16) * (.5 + .5 * r.hip), 2.35), (.120, .004, g(.106, .05, .95) * W, g(.090, .1, .25), g(.146, .10, .28) * W, 2.4), (.190, .004, g(.106, .05, .95) * W, g(.088, .15, .25), g(.143, .15, .26) * W, 2.4), (.260, .002, g(.114, .08, .65) * C, g(.098, .15, .20), g(.151, .18, .18) * C, 2.4),
             (.330, -.002, g(.122, .12, .35) * C + .030 * Bu * s, g(.112, .15, .15), g(.163, .20, .12) * C, 2.45), (.390, -.004, g(.124, .18, .25) * C + .036 * Bu * s, g(.120, .15, .15), g(.170, .22, .10) * C, 2.5), (.440, -.008, g(.108, .18, .2) * C + .010 * Bu * s, g(.116, .18, .15), g(.166, .22, .08) * C, 2.4),
             (.480, -.012, g(.082, .1, .15), g(.098, .2, .15), g(.142, .2, .06), 2.2), (.510, -.014, g(.062, .05, .15) * n, g(.078, .2, .12) * n, g(.098, .2, .06), 2.0), (.545, -.008, g(.054, .1, .15) * n, g(.060, .2, .12) * n, g(.062, .15, .10) * n, 2.0), (.600, .008, g(.052, .1, .15) * n, g(.056, .2, .12) * n, g(.055, .15, .10) * n, 2.0), (.665, .022, g(.050, .1, .15) * n, g(.054, .2, .12) * n, g(.053, .15, .10) * n, 2.0)])
        b.table = T; b.rows = np.stack([T[:, 2], T[:, 3], T[:, 4], T[:, 4], T[:, 5]], 1); axis = np.stack([T[:, 1] * s, 0 * T[:, 0], h[2] + T[:, 0] * s], 1); b.axis, b.front = b._bend(axis); b.trunk = Sweep(b.axis, b.front, b.rows, 70); b.side = {S: _Side(b, S) for S in 'LR'}

    def _bend(b, axis):
        """Axis points of the rest pose carried along by the spine."""
        from rider_a_skin import blend, spine_w
        J0 = b.J0; W = spine_w(axis[:, 2], J0, np.zeros((len(axis), len(BONES)))); nk = step(J0['neck'][2] - .05, J0['neck'][2] + .05, axis[:, 2]); hd = step(J0['head'][2] - .05, J0['head'][2] + .05, axis[:, 2]); W[:, BI['neck']] = W[:, BI['chest']] * nk * (1 - hd); W[:, BI['head']] = W[:, BI['chest']] * nk * hd; W[:, BI['chest']] *= 1 - nk
        A = blend(W, b.M); return np.einsum('nij,nj->ni', A[:, :3, :3], axis) + A[:, :3, 3], A[:, :3, 0]

    def torso(b, P):
        s, r, mu = b.s, b.r, b.r.muscle; d = b.trunk(P)
        for S in 'LR': d = b.side[S].mass(P, d)
        if r.fat > .25: d = smin(d, ellipsoid(P, b.side['L'].at('spine1', .050, 0, .130), V(.10, .13, .13) * s * (.55 + .55 * r.fat), b.M['spine1'][:3, :3]), .07 * s)
        return d
    def arm(b, P, S): q = b.side[S]; return smin(q.arm(q.m(P)), q.shoulder(q.m(P)), .04 * b.s)
    def leg(b, P, S): q = b.side[S]; return q.leg(q.m(P))
    def upper(b, P): k = .035 * b.s; return smin(smin(b.torso(P), b.arm(P, 'L'), k), b.arm(P, 'R'), k)
    def foot(b, P, S):
        """Shoe-shaped obstacle for trouser legs."""
        s = b.s; a = b.J['foot' + S]; R = b.M['foot' + S][:3, :3]; at = lambda x, z: a + R @ V(x, 0, z) * s; return np.minimum(capsule(P, at(-.03, -.045), at(.13, -.058), .046 * s, .042 * s), capsule(P, at(-.012, -.03), at(-.008, .03), .046 * s, .046 * s))
    def lower(b, P): k = .03 * b.s; return np.minimum(np.minimum(smin(smin(b.trunk(P), b.leg(P, 'L'), k), b.leg(P, 'R'), k), np.minimum(b.foot(P, 'L'), b.foot(P, 'R'))), P[:, 2] + .004)
    def head(b, P): m = b.M['head']; c = b.J0['head'] + V(.022, 0, .118) * b.s; return ellipsoid(P, m[:3, :3] @ c + m[:3, 3], V(.100, .078, .118) * b.s, m[:3, :3])
    def full(b, P): k = .035 * b.s; return smin(smin(smin(b.upper(P), b.leg(P, 'L'), k), b.leg(P, 'R'), k), b.head(P), .02)


class _Side:
    """One half: arm, leg and the muscles of the trunk. Points are mirrored for the right side."""
    def __init__(q, b, S):
        q.b, q.S = b, S; s, r, g = b.s, b.r, b.g; q.f = V(1, 1 if S == 'L' else -1, 1); X = MY if S == 'R' else np.eye(3); J = q.J = {n[:-1]: b.J[n] * q.f for n in b.J if n[-1] == S and n[:-1] + 'L' in b.J}; q.M = {}
        for n in ('hips', 'spine1', 'spine2', 'chest'): m = np.eye(4); m[:3, :3] = X @ b.M[n][:3, :3] @ X; m[:3, 3] = X @ b.M[n][:3, 3]; q.M[n] = m
        sh, el, wr = J['upperArm'], J['foreArm'], J['hand']; l = r.limb; ch = nrm(wr - sh); o = el - (sh + wr) / 2; o = o - ch * o.dot(ch); G = b.fig.G0['upperArm' + S]; Mu = X @ b.M['upperArm' + S][:3, :3] @ X; hinge = Mu @ (X @ G[:, 1]) * (1 if S == 'L' else -1); fr = np.cross(nrm(el - sh), hinge); fr = -nrm(o) if np.linalg.norm(o) > .02 else nrm(fr); q.arm_front = fr
        a_ = lambda t, off=0.0: (sh + (el - sh) * t if t <= 1 else el + (wr - el) * (t - 1)) + fr * off * s; A = []
        for t, f, bk, o, i, off in ((-.10, .046, .050, .046, .046, 0), (.12, .055, .056, .053, .050, 0), (.35, .056, .055, .049, .049, .002), (.58, .054, .051, .046, .047, .004), (.80, .046, .045, .043, .043, .002), (1.0, .042, .043, .044, .043, .004), (1.18, .047, .042, .050, .046, .006), (1.38, .044, .039, .046, .042, .004), (1.65, .035, .032, .037, .036, .002), (1.88, .028, .025, .031, .031, 0), (2.0, .026, .024, .031, .030, 0), (2.10, .025, .024, .031, .030, 0)):
            m = .30 if t < 1.5 else .12; A.append((*a_(t, off), g(f, m, .16) * l, g(bk, m, .16) * l, g(o, m, .16) * l, g(i, m, .16) * l))
        A = q.arm_rows = np.array(A); q.arm = Sweep(A[:, :3], fr, A[:, 3:], 60); hp, kn, an = J['thigh'], J['shin'], J['foot']; ch = nrm(an - hp); o = kn - (hp + an) / 2; o = o - ch * o.dot(ch); Mt = X @ b.M['thigh' + S][:3, :3] @ X; fr = nrm(o) if np.linalg.norm(o) > .012 else nrm(Mt @ V(1, 0, 0)); q.leg_front = fr; k_ = lambda t: hp + (kn - hp) * t if t <= 1 else kn + (an - kn) * (t - 1); side = np.cross(nrm(kn - hp), fr); out = q.leg_out = side if side[1] > 0 else -side; A = []
        for t, f, bk, o, i, off, ou in ((.02, .088, .092, .084, .082, .004, -.004), (.16, .095, .094, .088, .084, .006, -.002), (.34, .096, .087, .085, .077, .008, 0), (.55, .088, .078, .077, .068, .008, .002), (.76, .071, .064, .064, .061, .004, .001), (.92, .061, .056, .058, .058, .002, 0), (1.0, .058, .052, .057, .057, .003, 0), (1.10, .053, .053, .054, .055, .001, 0), (1.26, .045, .064, .055, .058, -.004, .001), (1.42, .042, .062, .052, .054, -.004, .001), (1.62, .038, .049, .044, .044, -.002, 0), (1.82, .034, .037, .036, .035, 0, 0), (1.96, .035, .036, .035, .034, 0, 0), (2.08, .038, .038, .035, .035, .004, 0)):
            c = k_(t) + fr * off * s + out * ou * s; m = .24 if t < 1.7 else .08; A.append((*c, g(f, m, .22) * l, g(bk, m, .22) * l, g(o, m, .22) * l, g(i, m, .22) * l))
        A = np.array(A); q.swap = side[1] <= 0; q.leg_rows = A; q.leg = Sweep(A[:, :3], fr, A[:, [3, 4, 6, 5]] if q.swap else A[:, 3:], 70)

    def m(q, P): return P * q.f.astype(F32)
    def at(q, bone, x, y, v): p = V(x * q.b.s, y * q.b.s, q.b.J0['hips'][2] + v * q.b.s); return q.M[bone][:3, :3] @ p + q.M[bone][:3, 3]
    def mass(q, P, d):
        b, r = q.b, q.b.r; s, mu = b.s, r.muscle; P = q.m(P); z = lambda x, y, v: q.at('chest', x, y, v); Rc, Rh = q.M['chest'][:3, :3], q.M['hips'][:3, :3]; h = r.shoulder
        d = smin(d, ellipsoid(P, z(.070, .078 * h, .400), V(.052, .088, .070) * s * (.75 + .25 * mu), Rc), .045 * s); d = smin(d, ellipsoid(P, z(-.050, .112 * h, .355), V(.066, .068, .125) * s * (.8 + .2 * mu), Rc), .07 * s); d = smin(d, ellipsoid(P, z(-.082, .080 * h, .420), V(.042, .070, .085) * s, Rc), .06 * s)
        sh = q.J['upperArm']; d = smin(d, capsule(P, z(-.030, .030, .565), .5 * (z(-.028, .150 * h, .492) + sh), .036 * s * (.7 + .3 * mu), .034 * s), .05 * s); d = smin(d, capsule(P, z(.040, .030, .488), sh + Rc @ V(.012, -.02, .022) * s, .026 * s, .030 * s), .04 * s); d = smin(d, ellipsoid(P, q.at('hips', -.048, .074 * r.hip, -.030), V(.080, .084, .098) * s * r.glute, Rh), .05 * s)
        if r.bust: d = smin(d, sphere(P, z(.085, .072, .355), .058 * s * r.bust ** .4), .04 * s)
        return d
    def shoulder(q, P):
        s, mu = q.b.s, q.b.r.muscle; sh, el = q.J['upperArm'], q.J['foreArm']; a = nrm(el - sh); e = q.arm_front; e = nrm(e - a * e.dot(a)); R = np.stack([a, e, np.cross(a, e)], 1); return ellipsoid(P, sh + a * .036 * s + V(0, .004, .008) * s, V(.088, .058, .061) * s * (.86 + .14 * mu), R)


# ---------------------------------------------------------------------------------------------------- hands
FINGERS = {'open': [(4, 8, 6), (2, 7, 6), (4, 9, 6), (8, 12, 8)], 'relax': Hand.RELAX, 'fist': [(66, 86, 52), (71, 88, 54), (73, 88, 55), (76, 86, 52)], 'flat': [(2, 5, 4)] * 4, 'point': [(5, 8, 6), (74, 88, 54), (75, 88, 55), (78, 86, 52)], 'hold': [(52, 62, 40), (56, 66, 42), (58, 68, 44), (62, 68, 42)], 'phone': [(34, 40, 22), (36, 44, 24), (38, 46, 26), (44, 48, 28)]}


def hand_solid(fig, S, fingers='open'):
    """Distance field of a bare hand at its place in the pose. → function(P), centre of the palm"""
    J = fig.J1; k = fig.s * fig.r.hand * .98; x, y, z = fig.grip[S]; R = np.stack([x, y, z], 1).astype(F32); o = J['hand' + S]; H = Hand(1.0); ang = FINGERS[fingers] if isinstance(fingers, str) else fingers; sp = 1.7 if fingers == 'open' else .25 if fingers == 'flat' else 1.0; H.FING = [(a, b, c, d * sp) for a, b, c, d in Hand.FING]
    th = {'fist': H.THUMB_FIST, 'point': H.THUMB_FIST, 'hold': H.THUMB_FIST, 'flat': [V(.018, -.023, -.009), V(.050, -.043, -.013), V(.078, -.049, -.014), V(.103, -.047, -.013)]}.get(fingers, H.THUMB_OPEN); fa = J['foreArm' + S]
    if fingers == 'phone': th = [V(.018, -.023, -.009), V(.046, -.046, -.024), V(.072, -.052, -.042), V(.096, -.046, -.052)]
    def f(P):
        q = ((P - o.astype(F32)) @ R) / k; d = smax(H.solid(q, ang, th) + .0008, -q[:, 0] - .010, .012); return d * k
    f.R, f.o, f.k = R.astype(float), o, k; return f
