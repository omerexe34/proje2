"""Rider generator A, part 7: garment patterns: tops and trousers as quad scaffolds wrapped onto the loosened body."""
import math
import numpy as np
from rider_a_sdf import *
from rider_a_spec import nrm, V
from rider_a_body import fold
from rider_a_mesh import Quads, relax


def ray_hit(f, O, D, far=0.45, n=40):
    """Outermost zero crossing of f along rays (from outside in)."""
    O, D = np.atleast_2d(O), np.atleast_2d(D); t = np.full(len(O), far); lo = np.zeros(len(O)); done = np.zeros(len(O), bool)
    for k in range(n):
        s = far * (1 - (k + 1) / n); d = ev(f, O + D * s); h = ~done & (d < 0); lo[h] = s; t[h] = s + far / n; done |= h
    for _ in range(14):
        m = (lo + t) / 2; d = ev(f, O + D * m[:, None]); lo = np.where(d < 0, m, lo); t = np.where(d < 0, t, m)
    return O + D * (0.5 * (lo + t))[:, None]


class Top:
    """Jersey, T-shirt or shirt: torso tube with set-in sleeves and a collar band."""
    NH, SIDE, A = 30, 15, 3                                        # half circumference, side column, half width of the armhole

    def __init__(self, body, spec):
        self.b, self.o = body, spec; self.ease = spec['ease']; self._tube = self.tube(); self.build()

    # -- the loosened shell -------------------------------------------------------------------------------------------
    def tube(self):
        """The hanging part of the garment: cross-sections of the cut, before the cloth finds its own shape."""
        if self.o.get('race'): return self.tube_race(self.o['race'])
        b = self.b; s = b.s; r = b.r; e = self.ease / .055; T = b.torso_table; k = lambda z, c: float(np.interp(z, T[:, 0], T[:, c])) / s
        rows = []
        for z, f, bk, w in ((-.16, .042, .070, .045), (-.08, .042, .070, .045), (0, .037, .064, .040), (.06, .027, .053, .035), (.12, .019, .039, .031), (.19, .019, .033, .030), (.26, .017, .027, .025), (.33, .015, .023, .021), (.39, .014, .019, .018), (.44, .012, .017, .016), (.50, .01, .012, .012)):
            fl = 1 - (1 - self.o.get('flare', 1)) * min(max(-z, 0) / .10, 1); f, bk, w = f * fl, bk * fl, w * fl                                                                  # flare < 1: the hem hangs instead of standing out like a bell
            x = float(np.interp(z, T[:, 0], T[:, 1])); rows.append((x * s, 0, b.h[2] + z * s, (k(max(z, -.05), 2) + f * e) * s, (k(max(z, -.05), 3) + bk * e) * s, *[(k(max(z, -.05), 4) + w * e) * s] * 2, 2.3))
        rows = np.array(rows)
        if r.fat:                                                                               # a belly is wider than the table says: measure it, so that the shirt is cut to fit round it
            for i, q in enumerate(rows):
                if q[2] - b.h[2] > .36 * s: continue
                o = np.repeat([[q[0], 0, max(q[2], b.h[2] - .03 * s)]], 3, 0); d = np.linalg.norm(ray_hit(lambda P: b.torso(fold(P)), o, np.array([[1., 0, 0], [-1, 0, 0], [0, 1, 0]]), .45) - o, axis=1); u = np.array([(.034, .046, .034)]) * s * e; q[3:7] = np.maximum(q[3:7], (d + u)[0][[0, 1, 2, 2]] * [1, 1, 1.04, 1.04])
        return Sweep(rows[:, :3], V(1, 0, 0), rows[:, 3:], 50)

    def tube_race(self, k):
        """Race cut: measured on the body. Falls straight from the shoulder blades over the small of the back and lies on the seat, instead of standing off below the waist. k: how loose (1 = race, 1.4 = street)."""
        b = self.b; s = b.s; f = lambda P: smin(b.torso(fold(P)), b.legs(fold(P)), .035 * s); rows = []; hz = b.h[2]; T = b.torso_table; far = V(1., 0, 0), V(-1., 0, 0), V(0, 1., 0)
        def body(z): x = float(np.interp(max(z, -.04), T[:, 0], T[:, 1])) * s; o = np.repeat([[x, 0, hz + max(z, -.04) * s]], 3, 0); return x, np.linalg.norm(ray_hit(f, o, np.array(far)) - o, axis=1)
        for z, fr, bk, sd in ((-.20, .030, -.006, .010), (-.15, .030, .008, .015), (-.10, .028, .018, .019), (-.05, .026, .025, .021), (.0, .025, .028, .022), (.05, .024, .035, .026), (.10, .023, .042, .032), (.15, .021, .043, .035), (.20, .020, .036, .030), (.26, .018, .027, .020), (.33, .015, .021, .014), (.39, .014, .018, .011), (.44, .012, .016, .012), (.50, .010, .012, .012)):
            x, d = body(z); q = d + np.array([fr, bk, sd]) * s * k; rows.append((x, 0, hz + z * s, q[0], q[1], q[2], q[2], 2.35))
        return Sweep(np.array(rows)[:, :3], V(1, 0, 0), np.array(rows)[:, 3:], 50)

    def shell_torso(self, P):
        P = fold(P); s = self.b.s; w = step(.40, .48, (P[:, 2] - self.b.h[2]) / s).astype(F32); return self._tube(P) * (1 - w) + (self.b.torso(P) - .007 * s) * w

    def shell(self, P):
        b = self.b; s = b.s; P = fold(P); z = (P[:, 2] - b.h[2]) / s; e = self.ease / 0.055
        d, t, _, _ = b.arm.local(P); t = t / b.arm.len                                  # 0 shoulder … 1 wrist (the table runs a little past both)
        ea = np.interp(t, [0, .10, .30, .50, .72, .90, 1.0], np.array([.007, .012, .0145, .0135, .0115, .007, .0045]) * e if not self.o.get('race') else np.array(self.o.get('arm', [.006, .009, .0095, .0095, .0085, .0055, .0040])) * self.o['race']).astype(F32)
        a = smin(d, b.shoulder(P), .04 * s) - ea * s; w = step(.40, .48, z).astype(F32)
        return smin(self._tube(P) * (1 - w) + (b.torso(P) - .007 * s) * w, a, .055 * s)

    def build(self):
        b, o = self.b, self.o; s = b.s; hz = b.h[2]; NH, C, A = self.NH, self.SIDE, self.A; J = b.J; m = Quads(); f = self.shell; trunk = lambda P: self.shell_torso(P)
        nb, na, nt = o.get('rows', (25, 7, 6)); i0, i1, top = nb, nb + na, nb + na + nt; self.rows = (i0, i1, top)
        hem = [hz - v * s for v in (o['hem'] if isinstance(o['hem'], (tuple, list)) else (o['hem'] - .026, o['hem'] - .052, o['hem'] + .010))]; pit = hz + .345 * s
        T = {}; tag = lambda **k: k
        th = np.pi * np.arange(NH + 1) / NH; cs = np.stack([np.cos(th), np.sin(th)], 1)
        def ring(z, fn=trunk, x0=-.004): O = np.stack([np.full(NH + 1, x0 * s), 0 * th, z * np.ones(NH + 1)], 1); return ray_hit(fn, O, np.stack([cs[:, 0], cs[:, 1], 0 * th], 1))
        zh = np.interp(step(0, 1, th / np.pi), [0, .5, 1], hem); low = [ring(zh + (pit - zh) * i / i0) for i in range(i0 + 1)]
        # neck: an ellipse round the neck axis, dropped along that axis onto the shoulders; the collar band climbs back up from there
        ax_ = nrm(V(.30, 0, 1)); O_ = V(-.012 * s, 0, hz + .530 * s); ux = nrm(V(1, 0, 0) - ax_ * ax_[0]); w_ = o.get('neck_w', 1.0); nk_ = self.NC = 3 if o['collar'] else 0; skin = lambda P: b.torso(fold(P))
        oval = lambda f_, b_, y_: (np.where(cs[:, 0] > 0, f_, b_) * cs[:, 0])[:, None] * ux * s + (y_ * cs[:, 1])[:, None] * V(0, 1, 0) * s
        R0, R1 = oval((.074 + o.get('scoop', 0)) * w_, .080 * w_, .083 * w_), oval(.0665, .0680, .0680); neck = ray_hit(lambda P: skin(P) - .007 * s, O_ + R0 - ax_ * .14 * s, np.repeat(ax_[None], NH + 1, 0), .28 * s); h_ = (neck - O_) @ ax_; band = []
        for j in range(C + 1, NH + 1):                                                                # the rays graze the upper back: where they slip past the nape, look for the neck at the height of the neighbour
            if h_[j] < h_[j - 1] - .004 * s: h_[j] = h_[j - 1] - .0015 * s; q = O_ + ax_ * h_[j]; neck[j] = ray_hit(lambda P: skin(P) - .007 * s, q[None], nrm(ux * cs[j, 0] + V(0, 1, 0) * cs[j, 1])[None], .14 * s)[0]
        h_ = np.where(np.arange(NH + 1) > C, np.convolve(np.pad(h_, 2, mode='reflect'), [.1, .2, .4, .2, .1], 'valid'), h_)
        R0 = neck - O_ - h_[:, None] * ax_
        zy = np.interp(th / np.pi, [0, .3, .5, .7, 1], np.array([.440, .460, .485, .480, .475])) * s + hz; zy = np.where(th > np.pi / 2, np.minimum(zy, neck[:, 2] - .058 * s), zy); yoke = ring(zy, lambda P: trunk(P)); sh = np.abs(np.arange(NH + 1) - C) <= A          # yoke row: always well below the collar seam
        x = np.linspace(.050, -.075, 2 * A + 1); yoke[sh] = np.stack([x * s, np.full(2 * A + 1, .168 * s * b.r.shoulder), np.full(2 * A + 1, hz + .505 * s)], 1)
        for k in range(1, nk_ + 1):
            q = O_ + ax_ * (h_ + o['collar'] * s * k / 3)[:, None] + R0 + (R1 - R0) * (k / 3) ** .8; rd = q - O_ - ((q - O_) @ ax_)[:, None] * ax_; rd /= np.linalg.norm(rd, axis=1, keepdims=True)
            for _ in range(8): q = q + rd * np.maximum(.0055 * s - ev(skin, q), 0)[:, None]
            band.append(q)
        for i in range(top + 1):
            for j in range(NH + 1):
                if i0 < i < i1 and C - A < j < C + A: continue
                if i <= i0: p = low[i][j]
                elif i <= i1: p = low[i0][j] + (yoke[j] - low[i0][j]) * ((i - i0) / na)
                else: p = yoke[j] + (neck[j] - yoke[j]) * ((i - i1) / nt)
                T[i, j] = m.add(p, mid=j in (0, NH), i=i, j=j, kind=0)
        for k, R in enumerate(band):
            for j in range(NH + 1): T[top + 1 + k, j] = m.add(R[j], mid=j in (0, NH), i=top + 1 + k, j=j, kind=3)
        for i in range(top + nk_):
            for j in range(NH):
                if i0 <= i < i1 and C - A <= j < C + A: continue
                m.quad(T[i, j], T[i, j + 1], T[i + 1, j + 1], T[i + 1, j], 'collar_' if i >= top else 'front_' if j < C else 'back_')
        loop = [T[i1, j] for j in range(C + A, C - A, -1)] + [T[i, C - A] for i in range(i1, i0, -1)] + [T[i0, j] for j in range(C - A, C + A)] + [T[i, C + A] for i in range(i0, i1)]
        # sleeve rings: angles follow the armhole loop so that nothing twists
        el, wr, sh_ = J['foreArmL'], J['handL'], J['upperArmL']; P_ = len(loop); K = o.get('srows', 34); Lp = np.array([m.v[i] for i in loop]); ax = b.arm
        a0, a1 = .085 * s, ax.len * (0.5 * o['sleeve'] + .5) if o['sleeve'] > 1 else (sh_ - ax.C[0]).dot(ax.T[0]) + (np.linalg.norm(el - sh_) + np.linalg.norm(wr - el)) * o['sleeve'] - .012 * s
        ang0 = None; S = {}; prev = loop; c0, U0, W0 = self._axis(a0); d0 = Lp - Lp.mean(0); ang0 = np.unwrap(np.arctan2(d0 @ W0, d0 @ U0))
        even = ang0.mean() + np.sign(ang0[-1] - ang0[0]) * (np.arange(P_) - (P_ - 1) / 2) * 2 * np.pi / P_
        tk = (np.arange(K + 1) / K); self.cuff_s = a1
        for k in range(1, K + 1):
            sk = a0 + (a1 - a0) * tk[k]; w = float(step(0, .30, tk[k])); c, U, W = self._axis(sk); a = ang0 * (1 - w) + even * w; D = np.cos(a)[:, None] * U + np.sin(a)[:, None] * W
            R = ray_hit(lambda P: b.arms(fold(P)) - .008 * s, np.repeat(c[None], P_, 0), D, .16); R = Lp + (R - Lp) * min(1, k / 6) if k < 6 else R
            cur = [m.add(R[i], k=k, a=i, kind=1) for i in range(P_)]
            for i in range(P_): m.quad(prev[i], prev[(i + 1) % P_], cur[(i + 1) % P_], cur[i], 'sleeve_')
            prev = cur
        self.m = M = m.mirrored(); n = len(m.v)
        # ---- wrap onto the shell --------------------------------------------------------------------------------------
        hem = [T[0, j] for j in range(NH + 1)]; hemL = hem + [M.mir[v] for v in hem[-2:0:-1]]; ring_ = lambda i: (lambda q: q + [M.mir[v] for v in q[-2:0:-1]])([T[i, j] for j in range(NH + 1)]); nkL = ring_(top + nk_); self.neckseam = np.array(ring_(top)); self.collar = np.array(sum([ring_(i) for i in range(top, top + nk_ + 1)], []))
        ah = np.array(loop); self.armhole = ah; self.cuffloop = np.array(prev); self.hemloop, self.neckloop = np.array(hemL), np.array(nkL)
        q = V(0, .172 * s * b.r.shoulder, 0); nrmA = V(-.05, .985, .16); pl = [(ah, q + V(0, 0, hz + .43 * s), nrmA), (M.mir[ah], (q + V(0, 0, hz + .43 * s)) * [1, -1, 1], nrmA * [1, -1, 1])]
        c, U, W = self._axis(a1); ta = np.cross(U, W); pl += [(self.cuffloop, c, ta), (M.mir[self.cuffloop], c * [1, -1, 1], ta * [1, -1, 1])]
        fixed = np.concatenate([self.hemloop, self.collar])
        relax(M, f, 60, fixed, [(ah, True), (M.mir[ah], True), (self.cuffloop, True), (M.mir[self.cuffloop], True)], pl)
        relax(M, f, 80, fixed, [(ah, True), (M.mir[ah], True), (self.cuffloop, True), (M.mir[self.cuffloop], True)], pl, w=.8, project=1)
        self.T = T

    def _axis(self, s):
        a = self.b.arm; x = np.clip(s / (a.s[1] - a.s[0]), 0, len(a.C) - 1.001); i = int(x); f = x - i; L = lambda A: (A[i] * (1 - f) + A[i + 1] * f).astype(float)
        return L(a.C), nrm(L(a.U)), nrm(L(a.W))


class Trousers:
    """Pelvis tube that splits into two legs along a crotch strip."""
    NH, CR = 30, 6

    def __init__(self, body, spec): self.b, self.o = body, spec; self.ease = spec['ease']; self.build()

    def shell(self, P):
        b = self.b; s = b.s; P = fold(P); z = (P[:, 2] - b.h[2]) / s; e = self.ease / .045
        et = np.interp(z, [-.12, -.05, .05, .12], np.array([.013, .012, .009, .008]) * e).astype(F32)
        d, t, _, _ = b.leg.local(P); t = t / b.leg.len
        el = np.interp(t, [0, .15, .35, .48, .60, .75, .92, 1.0], np.array([.011, .013, .012, .010, .011, .012, .012, .010]) * e).astype(F32)
        if self.o['kind'] == 'race_pants': el = np.interp(t, [0, .15, .35, .48, .60, .75, .92, 1.0], np.array([.011, .0135, .0125, .010, .0105, .0105, .0090, .0085]) * e).astype(F32)               # tapered, close at the calf
        if self.o.get('kneepad'): d = smin(d, b.kneepad(P, self.o['kneepad']) + .004, .03 * s)
        return smin(b.torso(P) - et * s, d - el * s, .045 * s)

    def build(self):
        b, o = self.b, self.o; s = b.s; hz = b.h[2]; NH, CR = self.NH, self.CR; m = Quads(); T = {}
        np_, nl = o.get('rows', (8, 43)); top, crotch = hz + o.get('rise', .085) * s, hz - .088 * s
        th = np.pi * np.arange(NH + 1) / NH; f = self.shell
        for i in range(np_ + 1):
            z = top + (crotch - top) * i / np_; O = np.stack([0 * th - .004, 0 * th, 0 * th + z], 1); R = ray_hit(lambda P: b.torso(fold(P)) - .01, O, np.stack([np.cos(th), np.sin(th), 0 * th], 1))
            for j in range(NH + 1): T[i, j] = m.add(R[j], mid=j in (0, NH), i=i, j=j, kind=0)
        for i in range(np_):
            for j in range(NH): m.quad(T[i, j], T[i + 1, j], T[i + 1, j + 1], T[i, j + 1], 'front_' if j < NH // 2 else 'back_')
        F0, B0 = np.array(m.v[T[np_, 0]]), np.array(m.v[T[np_, NH]]); strip = []
        for k in range(1, CR): u = k / CR; p = B0 + (F0 - B0) * u; p[2] -= .030 * s * math.sin(math.pi * u); strip.append(m.add(p, mid=True, kind=2, c=k))
        loop = [T[np_, j] for j in range(NH + 1)] + strip; P_ = len(loop); self.crotchloop = np.array(loop); Lp = np.array([m.v[i] for i in loop]); lg = b.leg; prev = loop
        a0 = .11 * s
        kneeS = np.linalg.norm(b.J['shinL'] - b.J['thighL']); a1 = kneeS + np.linalg.norm(b.J['footL'] - b.J['shinL']) * (1.0 if o['leg'] >= 1 else 0) - o.get('gap', .042) * s                # gap: how far the cuff ends above the ankle joint
        if o['leg'] < 1: a1 = kneeS * o['leg'] / .5 if o['leg'] <= .5 else kneeS + np.linalg.norm(b.J['footL'] - b.J['shinL']) * (o['leg'] - .5) * 2
        self.cuff_s = a1; c0, U0, W0 = self._axis(a0); d0 = Lp - Lp.mean(0); ang = np.unwrap(np.arctan2(d0 @ W0, d0 @ U0)); even = ang.mean() + np.sign(ang[-1] - ang[0]) * (np.arange(P_) - (P_ - 1) / 2) * 2 * np.pi / P_
        u = np.linspace(0, 1, nl + 1); ks = kneeS / a1; dens = 1 + .55 * np.exp(-((u - ks) / .10) ** 2); cu = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2)]); cu /= cu[-1]; tk = np.interp(np.linspace(0, 1, nl + 1), cu, u)
        for k in range(1, nl + 1):
            sk = a0 + (a1 - a0) * tk[k]; w = float(step(0, .22, tk[k])); c, U, W = self._axis(sk); a = ang * (1 - w) + even * w; D = np.cos(a)[:, None] * U + np.sin(a)[:, None] * W
            R = ray_hit(lambda P: b.leg(fold(P)) - .012, np.repeat(c[None], P_, 0), D, .2)
            if k < 7: R = Lp + (R - Lp) * (k / 7)
            R[:, 1] = np.maximum(R[:, 1], .004); cur = [m.add(R[i], k=k, a=i, kind=1) for i in range(P_)]
            for i in range(P_): m.quad(prev[i], cur[i], cur[(i + 1) % P_], prev[(i + 1) % P_], 'leg_')
            prev = cur
        self.m = M = m.mirrored(); self.T = T; self.cuffloop = np.array(prev); w = [T[0, j] for j in range(NH + 1)]; self.waistloop = np.array(w + [M.mir[v] for v in w[-2:0:-1]])
        self.strip = np.array([T[np_, NH]] + strip + [T[np_, 0]])
        c, U, W = self._axis(a1); ta = np.cross(U, W)
        if o['leg'] >= 1: ta = ta * -np.sign(ta[2]); c = c + ta * .009 * s; ta = nrm(ta + V(.17, 0, 0))                                                                                    # long trousers: the cuff is cut 2 cm longer behind, over the collar of the shoe
        pl = [(self.cuffloop, c, ta), (M.mir[self.cuffloop], c * [1, -1, 1], ta * [1, -1, 1]), (self.waistloop, V(0, 0, top), V(-.12, 0, 1))]
        g = lambda P: f(P); loops = [(self.cuffloop, True), (M.mir[self.cuffloop], True), (self.waistloop, True)]
        relax(M, g, 60, None, loops, pl); relax(M, g, 80, None, loops, pl, w=.8, project=1)

    def _axis(self, s):
        a = self.b.leg; x = np.clip((s - 0) / (a.s[1] - a.s[0]), 0, len(a.C) - 1.001); i = int(x); f = x - i; L = lambda A: (A[i] * (1 - f) + A[i + 1] * f).astype(float)
        return L(a.C), nrm(L(a.U)), nrm(L(a.W))


# ---- skinning --------------------------------------------------------------------------------------------------------
def leg_s(b, P): return b.leg.local(fold(P))[1] + .02 * np.linalg.norm(b.J['shinL'] - b.J['thighL'])
def arm_s(b, P): return b.arm.local(fold(P))[1] - .10 * np.linalg.norm(b.J['foreArmL'] - b.J['upperArmL'])


def weights_trousers(tr, V0=None):
    from rider_a_skin import spine_w, leg_w, smooth_w, BONES, BI
    P = tr.m.V if V0 is None else V0; b = tr.b; W = spine_w(P[:, 2], b.J, np.zeros((len(P), len(BONES)))); up = 1 - W[:, BI['hips']]; W[:] = 0; W[:, BI['spine1']] = up * .6; W[:, BI['hips']] = 1 - up * .6
    return smooth_w(leg_w(P, b.J, W, b, leg_s(b, P)), tr.m, 6)


def weights_top(top, tr=None, Wt=None):
    from scipy.spatial import cKDTree
    from rider_a_skin import spine_w, leg_w, arm_w, smooth_w, BONES, BI
    b = top.b; m = top.m; P = m.V; kind = m.key('kind'); W = spine_w(P[:, 2], b.J, np.zeros((len(P), len(BONES)))); W = arm_w(P, b.J, W, arm_s(b, P), (kind == 1).astype(float))
    if tr is not None:                                                                         # the hem rides on the trousers, so thighs never poke through it
        # in the middle it is a bridge between both thighs: it takes the mean of what they do at |y| = 7 cm
        kd = cKDTree(tr.m.V); g = .070 * b.s; z = P[:, 2] - b.h[2]; k = step(.145, -.005, z)[:, None] * (kind == 0)[:, None]; sl = step(-g, g, P[:, 1])[:, None]; Wh = 0
        for side, share in ((1, sl), (-1, 1 - sl)): p = P.copy(); p[:, 1] = side * np.maximum(side * P[:, 1], g); d, i = kd.query(p, k=6); q = 1 / (d + .004) ** 2; Wh = Wh + share * np.einsum('nk,nkb->nb', q / q.sum(1, keepdims=True), Wt[i])
        W = W * (1 - k) + Wh * k
    W = smooth_w(W, m, top.o.get('glide', 5)); i = m.key('i'); q = np.where(kind == 3, .08 * np.nan_to_num(i - top.rows[2]), 0)[:, None]; W = W * (1 - q); W[:, BI['neck']] += q[:, 0]; return W
