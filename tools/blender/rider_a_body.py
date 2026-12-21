"""Rider generator A, part 5: the body under the clothes as a signed distance field, driven by the skeleton.

It is never exported; it is what the cloth drapes over, so what matters is the gesture and the masses that read through
fabric: rib cage and shoulder blades, deltoids, glutes, thighs, calves, plus knee pads and a back protector.
Built for the left side; everything is mirrored through |y|.
"""
import numpy as np
from rider_a_sdf import *
from rider_a_spec import nrm, V


class Body:
    """r: Rider; J, F: joints and hand frames of the pose to build; M: skinning matrices (rest → pose) and J0: rest joints, both only when posed."""
    def __init__(self, r, J, F, M=None, J0=None):
        self.r, self.J, self.F = r, J, F; self.M = M; J0 = J0 or J; self.J0 = J0; s = self.s = r.height / 1.80; mu, fat = r.muscle, r.fat
        g = lambda base, m=0.0, f=0.0: base * s * (1 + m * (mu - 1) + f * fat)            # girth: base size, response to muscle, to fat
        h = J0['hips']; self.h = h
        # ---- torso: z above the hip joints, axis x, front, back, half width, squareness ----------------------------
        W, C, B = r.waist, r.chest, r.bust
        T = [(-.095, -.012, g(.060), g(.075, 0, .1), g(.100) * r.hip, 2.2),
             (-.050, -.008, g(.092, 0, .1), g(.112, .1, .25) * r.glute, g(.160, .05, .10) * r.hip, 2.3),
             (.000, -.004, g(.104, 0, .35), g(.116, .1, .25) * r.glute, g(.171, .05, .10) * r.hip, 2.35),
             (.060, .000, g(.108, 0, .7), g(.100, .1, .25), g(.160, .05, .16) * (.5 + .5 * r.hip), 2.35),
             (.120, .004, g(.106, .05, .95) * W, g(.090, .1, .25), g(.146, .10, .28) * W, 2.4),
             (.190, .004, g(.106, .05, .95) * W, g(.088, .15, .25), g(.143, .15, .26) * W, 2.4),
             (.260, .002, g(.114, .08, .65) * C, g(.098, .15, .20), g(.151, .18, .18) * C, 2.4),
             (.330, -.002, g(.122, .12, .35) * C + .030 * B * s, g(.112, .15, .15), g(.163, .20, .12) * C, 2.45),
             (.390, -.004, g(.124, .18, .25) * C + .036 * B * s, g(.120, .15, .15), g(.170, .22, .10) * C, 2.5),
             (.440, -.008, g(.108, .18, .2) * C + .010 * B * s, g(.116, .18, .15), g(.166, .22, .08) * C, 2.4),
             (.480, -.012, g(.082, .1, .15), g(.098, .2, .15), g(.142, .2, .06), 2.2),
             (.510, -.014, g(.062, .05, .15), g(.078, .2, .12), g(.098, .2, .06), 2.0),
             (.545, -.010, g(.056, .1, .15), g(.062, .2, .12), g(.064, .15, .10), 2.0),
             (.600, .008, g(.055, .1, .15), g(.058, .2, .12), g(.058, .15, .10), 2.0),
             (.690, .030, g(.054, .1, .15), g(.056, .2, .12), g(.056, .15, .10), 2.0)]
        T = np.array(T); self.torso_table = T
        axis = np.stack([T[:, 1] * s, 0 * T[:, 0], h[2] + T[:, 0] * s], 1); front = np.tile(V(1, 0, 0), (len(T), 1))
        if M is not None:                                                                       # bend the trunk with the spine
            from rider_a_skin import blend, spine_w, BI, BONES
            W = spine_w(axis[:, 2], J0, np.zeros((len(axis), len(BONES)))); nk = step(J0['neck'][2] - .05, J0['neck'][2] + .05, axis[:, 2]); W[:, BI['neck']] = W[:, BI['chest']] * nk; W[:, BI['chest']] *= 1 - nk
            A = blend(W, M); axis = np.einsum('nij,nj->ni', A[:, :3, :3], axis) + A[:, :3, 3]; front = np.einsum('nij,nj->ni', A[:, :3, :3], front)
        self.trunk = Sweep(axis, front, np.stack([T[:, 2], T[:, 3], T[:, 4], T[:, 4], T[:, 5]], 1), 70)
        # ---- arm: shoulder → elbow → wrist, "front" = biceps side ----------------------------------------------------
        sh, el, wr = J['upperArmL'], J['foreArmL'], J['handL']; ch = nrm(wr - sh); q = el - (sh + wr) / 2; fr = -nrm(q - ch * q.dot(ch)); self.arm_front = fr
        l = r.limb; A = []
        a_ = lambda t, off=0.0: (sh + (el - sh) * t if t <= 1 else el + (wr - el) * (t - 1)) + fr * off * s
        for t, f, b, o, i, off in ((-.10, .046, .050, .046, .046, 0), (.12, .055, .056, .053, .050, 0), (.35, .056, .055, .049, .049, .002), (.58, .054, .051, .046, .047, .004),
                                   (.80, .046, .045, .043, .043, .002), (1.0, .042, .043, .044, .043, .004), (1.18, .047, .042, .050, .046, .006), (1.38, .044, .039, .046, .042, .004),
                                   (1.65, .035, .032, .037, .036, .002), (1.88, .028, .025, .031, .031, 0), (2.0, .026, .024, .031, .030, 0), (2.18, .025, .024, .032, .031, 0)):
            m = .30 if t < 1.5 else .12; A.append((*a_(t, off), g(f, m, .16) * l, g(b, m, .16) * l, g(o, m, .16) * l, g(i, m, .16) * l))
        A = np.array(A); self.arm = Sweep(A[:, :3], fr, A[:, 3:], 60)
        # ---- leg: hip → knee → ankle, "front" = knee cap side -----------------------------------------------------------
        hp, kn, an = J['thighL'], J['shinL'], J['footL']; ch = nrm(an - hp); q = kn - (hp + an) / 2; fr = nrm(q - ch * q.dot(ch)); self.leg_front = fr
        k_ = lambda t: hp + (kn - hp) * t if t <= 1 else kn + (an - kn) * (t - 1); side = np.cross(nrm(kn - hp), fr); A = []            # side: T x U
        self.leg_out = side if side[1] > 0 else -side
        # (t, front, back, outer, inner, shift forward, shift outward)
        for t, f, b, o, i, off, ou in ((.02, .088, .092, .084, .082, .004, -.004), (.16, .095, .094, .088, .084, .006, -.002), (.34, .096, .087, .085, .077, .008, 0), (.55, .088, .078, .077, .068, .008, .002),
                                       (.76, .071, .064, .064, .061, .004, .001), (.92, .061, .056, .058, .058, .002, 0), (1.0, .058, .052, .057, .057, .003, 0), (1.10, .053, .053, .054, .055, .001, 0),
                                       (1.26, .045, .064, .055, .058, -.004, .001), (1.42, .042, .062, .052, .054, -.004, .001), (1.62, .038, .049, .044, .044, -.002, 0), (1.82, .034, .037, .036, .035, 0, 0),
                                       (1.96, .035, .036, .035, .034, 0, 0), (2.08, .038, .038, .035, .035, .004, 0)):
            c = k_(t) + fr * off * s + self.leg_out * ou * s; m = .24 if t < 1.7 else .08
            A.append((*c, g(f, m, .22) * l, g(b, m, .22) * l, g(o, m, .22) * l, g(i, m, .22) * l))
        A = np.array(A); self.leg = Sweep(A[:, :3], fr, A[:, 3:] if side[1] > 0 else A[:, [3, 4, 6, 5]], 70)

    # ---- pieces; P already folded to y >= 0 -------------------------------------------------------------------------
    def at(self, bone, x, y, v):
        """Point given in the rest pose (x, y from the axis, v above the hip joints; reference size), carried along by a bone."""
        p = V(x * self.s, y * self.s, self.h[2] + v * self.s); return p if self.M is None else self.M[bone][:3, :3] @ p + self.M[bone][:3, 3]
    def rot(self, bone): return None if self.M is None else self.M[bone][:3, :3]

    def torso(self, P):
        s, r, mu = self.s, self.r, self.r.muscle; d = self.trunk(P); z = lambda x, y, v: self.at('chest', x, y, v); Rc, Rh, S2 = self.rot('chest'), self.rot('hips'), 'spine2'
        k = .045 * s
        pec = ellipsoid(P, z(.070, .078 * r.shoulder, .400), V(.052, .088, .070) * s * (.75 + .25 * mu), Rc); d = smin(d, pec, k)
        lat = ellipsoid(P, z(-.050, .112 * r.shoulder, .355), V(.066, .068, .125) * s * (.8 + .2 * mu), Rc); d = smin(d, lat, .07 * s)
        blade = ellipsoid(P, z(-.082, .080 * r.shoulder, .420), V(.042, .070, .085) * s, Rc); d = smin(d, blade, .06 * s)
        trap = capsule(P, z(-.030, .030, .575), z(-.028, .150 * r.shoulder, .492), .040 * s * (.7 + .3 * mu), .036 * s); d = smin(d, trap, .05 * s)
        clav = capsule(P, z(.040, .030, .488), self.J['upperArmL'] + (np.eye(3) if Rc is None else Rc) @ V(.012, -.02, .022) * s, .026 * s, .030 * s); d = smin(d, clav, .04 * s)
        gl = ellipsoid(P, self.at('hips', -.060, .074 * r.hip, -.030), V(.084, .084, .098) * s * r.glute, Rh); d = smin(d, gl, .05 * s)
        if r.bust: d = smin(d, sphere(P, z(.085, .072, .355), .058 * s * r.bust ** .4), .04 * s)
        if r.fat: d = smin(d, ellipsoid(P, self.at('spine1', .050, 0, .130), V(.10, .13, .13) * s * (.55 + .55 * r.fat), self.rot('spine1')), .07 * s)
        return d

    def shoulder(self, P):
        s, mu = self.s, self.r.muscle; sh, el = self.J['upperArmL'], self.J['foreArmL']; a = nrm(el - sh)
        R = np.stack([a, nrm(np.cross(V(0, 0, 1), a)), np.cross(a, nrm(np.cross(V(0, 0, 1), a)))], 1)
        return ellipsoid(P, sh + a * .036 * s + V(0, .008, .010) * s, V(.088, .061, .058) * s * (.86 + .14 * mu), R)

    def arms(self, P): return smin(self.arm(P), self.shoulder(P), .04 * self.s)
    def legs(self, P): return self.leg(P)

    def upper(self, P):
        """Trunk plus arms: what a top drapes over."""
        P = fold(P); return smin(self.torso(P), self.arms(P), .035 * self.s)

    def full(self, P):
        P = fold(P); s = self.s; d = smin(self.torso(P), self.legs(P), .035 * s)
        c = plane(P, V(0, .004 * s, 0), V(0, -1, 0)) * 0                           # thighs stay apart through |y| folding
        return smin(d + c, self.arms(P), .035 * s)

    # ---- protection worn under race kit ---------------------------------------------------------------------------------
    def kneepad(self, P, amount=1.0):
        """Slip-on knee pad: a cup over the knee cap that runs down the upper shin."""
        s = self.s; kn, an, hp = self.J['shinL'], self.J['footL'], self.J['thighL']; f = self.leg_front; t, sh = nrm(kn - hp), nrm(an - kn)
        o = self.leg_out; R1 = np.stack([f, o, np.cross(f, o)], 1)
        cup = ellipsoid(P, kn + f * .026 * s, V(.056, .062, .078) * s, R1)
        low = ellipsoid(P, kn + sh * .085 * s + f * .022 * s, V(.040, .048, .090) * s, np.stack([f, o, np.cross(f, o)], 1))
        up = ellipsoid(P, kn - t * .070 * s + f * .036 * s, V(.040, .060, .070) * s, np.stack([nrm(f - t * f.dot(t)), o, t], 1))
        return smin(smin(cup, low, .03 * s), up, .035 * s) + (1 - amount) * .012

    def spinepad(self, P):
        """Back protector: a shallow shield along the spine."""
        s = self.s; pts = np.array([self.at(b, x, 0, v) for b, x, v in (('spine1', -.068, .110), ('spine2', -.070, .200), ('spine2', -.080, .280), ('chest', -.094, .360), ('chest', -.098, .440))])
        if self.M is None: f = V(-1, 0, 0)
        else: f = nrm(-self.M['spine2'][:3, 0])
        return Sweep(pts, f, np.array([[.030, .02, w, w, 3.0] for w in (.050, .064, .074, .080, .062)]) * [s, s, s, s, 1], 24)(P)


def fold(P):
    P = np.array(P, F32); P[:, 1] = np.abs(P[:, 1]); return P
