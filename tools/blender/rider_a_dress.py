"""Rider generator A, part 9b: puts the clothes on. Trousers first, then the top over them, both simulated in a middle riding
stance (STANCE) and taken back to the rest pose; then hidden layers are tucked in so that nothing pokes through."""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import rider_a_native as NV
from rider_a_sdf import *
from rider_a_body import Body, fold
from rider_a_skin import *
from rider_a_garment import leg_s, arm_s
from rider_a_cloth import Drape
from rider_a_mesh import quad_normals

# a big belly and the lap would pinch the cloth between them, so a heavy rider's shirt hangs from an almost upright body
UPRIGHT = {**STANCE_TOP, 'hips': tuple(.25 * a for a in ATTACK['hips']), 'thigh': tuple(.12 * a for a in ATTACK['thigh']), 'shin': tuple(.4 * a for a in ATTACK['shin'])}
TAU = 2 * np.pi
SOLVE = dict(g=(0, 0, -2), dt=1 / 1500, damp=.03, stretch=2e-7, shear=2e-6, bend=5e-6)


def stance(r, J, F, pose=STANCE):
    M = fk(J, pose); Jp, Fp = posed(J, F, M); return M, Body(r, Jp, Fp, M, J)


def dist(J, a, b): return float(np.linalg.norm(J[a] - J[b]))


def trousers(b, bp, tr, W, M, log=print):
    s, J, m, o = b.s, b.J, tr.m, tr.o
    def coll(P):
        P = fold(P); d = smin(bp.torso(P), bp.legs(P), .035 * s); return smin(d, bp.kneepad(P, o['kneepad']), .02) if o.get('kneepad') else d
    V0 = m.V; X0 = lbs(V0, W, M); gr = grid(coll, X0.min(0) - .05, X0.max(0) + .05, .006); kind = m.key('kind'); sl = leg_s(b, V0); ax = np.where(kind == 1, sl, b.h[2] - V0[:, 2]); L1, L = dist(J, 'shinL', 'thighL'), tr.cuff_s
    e = o['ease'] / .045; xs = np.array([-.1, 0, .12, .25, L1 - .1, L1, L1 + .12, 10]); al = np.interp(ax, xs, 1 + e * np.array([0, .005, .02, .025, .035, .045, .05, .065])); ac = np.interp(ax, xs, 1 + e * np.array([0, 0, .015, 0, 0, 0, 0, 0]))
    if o.get('cuff'): ac = ac * (np.interp(ax - L, [-o['cuff'] * 2, -o['cuff'] * .8, 0], [1, .96, .92]) if o['leg'] >= 1 else 1)
    pin = np.where(kind == 0, 140.0 * step(.0, -.07, ax), 0); pin[tr.waistloop] = np.inf
    for c in (tr.cuffloop, m.mir[tr.cuffloop]): pin[c] = 300 if o['leg'] >= 1 else 0
    D = Drape(m, V0, ax, al, ac, pin, gr, thick=.002, levels=2, noise=.003, target=X0, seed=b.r.seed)
    D.stance = STANCE
    for n, l in ((600, 0), (600, 0), (600, 0), (500, 1), (500, 1)): D.run(n, l, **SOLVE); log('trousers', l, round(D.speed, 3))
    return D


def surface(X, Q, near=.03):
    """Signed distance to a sampled cloth surface (positive outside), good close to it."""
    Nn = quad_normals(X, Q); kd = cKDTree(X)
    def f(P):
        d, i = kd.query(P, k=4); w = 1 / (d + 1e-4) ** 2; w /= w.sum(1, keepdims=True); q = np.einsum('nk,nk->n', w, np.einsum('nkj,nkj->nk', P[:, None] - X[i], Nn[i])); return np.where(d[:, 0] < near, q, np.sign(q) * d[:, 0]).astype(F32)
    return f


def top(b, F, tp, W, Dp, Wt, bends=(STANCE_TOP,), steps=((600, 0), (600, 0), (600, 0), (400, 1), (400, 1), (400, 1)), log=print):
    """bends: the poses the body goes through while the top hangs on it."""
    s, J, m, o = b.s, b.J, tp.m, tp.o; V0 = m.V; kind = m.key('kind'); D = None; Wf = Dp.f.B @ Wt; rest = unlbs(Dp.x, Wf, fk(J, STANCE))
    sl = arm_s(b, V0); ax = np.where(kind == 1, sl, 1.6 - V0[:, 2]); L1, L = dist(J, 'foreArmL', 'upperArmL'), tp.cuff_s; e = o['ease'] / .055
    al = np.where(kind == 1, np.interp(sl, [0, .1, L1 - .08, L1, L1 + .10, 10], 1 + e * np.array([.01, .02, .03, .045, .06, .075])), 1 + (.03 if o.get('race') else .01) * e); ac = np.ones(len(V0))
    if o.get('slack'): al = np.where(kind == 1, np.interp(sl, [0, .1, L1 - .12, L1 - .04, L1 + .06, L1 + .14, L - .05, 10], 1 + np.array([.01, .03, .07, .13, .13, .09, .12, .06]) * o['slack']), al)          # a long race sleeve is cut for a bent arm: the spare length gathers in folds round the elbow and above the cuff
    if o.get('cuff'): ac = np.where(kind == 1, np.interp(sl - L, [-o['cuff'] * 1.6, -o['cuff'] * .8, 0], [1, .95, .91]), 1)
    pin = np.zeros(len(V0)); pin[tp.collar] = np.inf
    for c in (tp.cuffloop, m.mir[tp.cuffloop]): pin[c] = 300 if o['sleeve'] > .9 else 0
    for i, (n, l) in enumerate(steps):
        if i < len(bends):
            M, bp = stance(b.r, J, F, bends[i]); tx = lbs(rest, Wf, M); ft = surface(tx, Dp.f.Q); zt = tx[:, 2].max(); Rh, th = M['hips'][:3, :3], M['hips'][:3, 3]; ax_ = lambda t: bp.J['thighL'] + (bp.J['shinL'] - bp.J['thighL']) * t
            lap = [(ax_(t), ax_(t) * [1, 0, 1], .074 * s) for t in (.10, .20, .30)]                                    # the front hem lies on the lap instead of falling between the thighs
            def coll(P):
                P0 = P; P = fold(P); belt = .0115 * step(.170 * s, .080 * s, ((P0 - th) @ Rh)[:, 2] - b.h[2]).astype(F32)                # room for the trousers, without their folds
                d = smin(smin(bp.torso(P) - belt, bp.arms(P), .035 * s), bp.legs(P) - .009, .085 * s); d = smin(d, bp.spinepad(P), .02) if o.get('spinepad', 1) else d
                for a_, b_, r_ in lap: d = smin(d, capsule(P, a_, b_, r_), .05 * s)
                n = (P0[:, 2] < zt + .03) & (d < .06); q = np.full(len(P), 1.0, F32)
                # the trousers count only below the belt (a race cut hangs so close that the open upper edge, whose inside and outside are not clear, has to be lifted right out of the way): above it their folds would only catch the hem, and they are tucked in afterwards anyway
                if n.any(): zl = ((P0[n] - th) @ Rh)[:, 2] - b.h[2]; q[n] = ft(P0[n]) - .0030 + (.15 if o.get("race") else .06) * step(-.030 * s, .020 * s, zl)
                return smin(d, q, .008)
            X = lbs(V0, W, M); gr = grid(coll, X.min(0) - .06, X.max(0) + .06, .006)
            if D is None: D = Drape(m, V0, ax, al, ac, pin, gr, thick=.002, levels=2, noise=.003, target=X, seed=b.r.seed + 1, mix=o.get('ride', 0))
            else: D.bend(W, M_, M, X, gr)
            M_ = M; D.stance = bends[i]
        D.run(n, l, mu=.06 if o.get('race') else .18, **{**SOLVE, 'g': (0, 0, -4) if o.get('race') else SOLVE['g']}); log('top', l, round(D.speed, 3))
    return D


def arm_folds(b, P, amp=1.0, seed=5):
    """Height of the folds on a long sleeve (metres above the simulated cloth), for points P of the uncut pattern. Worn cloth creases in slanted crescents: they start at the elbow and die out along the
    arm, some more stand above the cuff and below the shoulder seam. Spare cloth hangs from the underside of both halves of the arm (in the riding pose). Left and right arm differ."""
    J, s = b.J, b.s; L1, L2 = dist(J, 'foreArmL', 'upperArmL'), dist(J, 'handL', 'foreArmL'); at = lambda X: (lambda q: np.arctan2(q[3], -q[2]))(b.arm.local(fold(X))); sa = arm_s(b, P); ph = at(P); te = sa - L1; h = np.zeros(len(P)); M = fk(J, ATTACK)          # ph = 0: over the point of the elbow
    down = [float(at((J[p] * (1 - t) + J[c] * t + M[p][:3, :3].T @ [0, 0, -.03])[None].astype(F32))[0]) for p, c, t in (('upperArmL', 'foreArmL', .6), ('foreArmL', 'handL', .3))]
    for side in (1, -1):
        g = np.random.default_rng(seed + side); o = P[:, 1] * side > 0; q = np.zeros(o.sum()); x, a = te[o], ph[o]; wrap = lambda v: (v + np.pi) % TAU - np.pi
        rows_ = [(d * s, k, .0092 * f, .0150) for d, k, f in ((-.150, 1, .55), (-.103, -1, .85), (-.060, 1, 1), (-.018, -1, .7), (.030, 1, .9), (.072, -1, 1.1), (.112, 1, .85), (.150, -1, .55))]
        rows_ += [(L2 - d * s, k, .0045 * f, .0085) for d, k, f in ((.062, 1, 1), (.086, -1, .9))] + [(-L1 + d * s, k, .0055, .0130) for d, k in ((.118, -1),)]
        for d, k, am, w in rows_:
            c = k * g.uniform(.45, .95); ext = g.uniform(1.3, 1.8); r = wrap(a - c); tl = k * g.uniform(.014, .026) * s; t = (x - d - g.normal() * .004 * s - tl * np.sin(r) - .008 * s * (1 - np.cos(r))) / (w * s); t = np.where(t > 0, t * 1.5, t * .85)          # steep on one side, long on the other
            q += am * s * (np.exp(-t * t) - .25 * np.exp(-((np.abs(t) - 1.8) / .7) ** 2)) * np.maximum(np.cos(np.clip(r / ext, -1, 1) * np.pi / 2), 0) ** 1.2
        for d, w, am, e in ((-.085, .060, .012, down[0]), (.062, .066, .0125, down[1])): q += am * s * np.exp(-((x - d * s) / (w * s)) ** 2) * np.maximum(np.cos(wrap(a - e)), 0) ** 1.5
        h[o] = q - .0075 * s * np.exp(-((x + .012 * s) / (.050 * s)) ** 2) * np.clip(np.abs(wrap(a)) / .9, 0, 1) + .0115 * s * np.exp(-(x / (.026 * s)) ** 2 - (wrap(a) / .60) ** 2)                                          # the point of the elbow pushes the cloth out
    return amp * h * step(.05 * s, .13 * s, sa) * step(L1 + L2 - .036 * s, L1 + L2 - .070 * s, sa) + .0045 * s * step(L1 + L2 - .110 * s, L1 + L2 - .060 * s, sa)          # the end is wide enough to lie over the cuff of the glove


def arm_tension(b, P, amp=1.0, seed=5):
    """Folds of a slim race sleeve (metres above the simulated cloth): few and long. They start tight in the crook of the elbow and run diagonally up to the shoulder and down to the wrist, getting wider and flatter;
    two short creases lie across the crook itself. No rings. Left and right arm differ."""
    J, s = b.J, b.s; L1, L2 = dist(J, 'foreArmL', 'upperArmL'), dist(J, 'handL', 'foreArmL'); sa = arm_s(b, P); q3 = b.arm.local(fold(P)); a = np.arctan2(q3[3], -q3[2]); te = sa - L1; h = np.zeros(len(P)); wrap = lambda v: (v + np.pi) % TAU - np.pi; R = .047 * s
    for side in (1, -1):
        g = np.random.default_rng(seed + side); o = P[:, 1] * side > 0; x, c = te[o] / s, wrap(a[o] - np.pi); q = np.zeros(o.sum())          # c = 0: the crook
        for x0, c0, x1, c1, am in ((-.012, -.30, -.185, -1.75, .0036), (-.018, .25, -.200, 1.55, .0040), (-.040, .75, -.150, 2.55, .0026), (.014, .30, .150, 1.70, .0036), (.010, -.25, .165, -1.35, .0032), (.036, -.80, .120, -2.30, .0024)):
            x0, x1, c0, c1 = x0 + g.normal() * .004, x1 + g.normal() * .012, c0 + g.normal() * .08, c1 + g.normal() * .16; d = np.array([(x1 - x0) * s, (c1 - c0) * R]); L = np.hypot(*d); d /= L; u, v = (x - x0) * s, wrap(c - c0) * R; t = (u * d[0] + v * d[1]) / L; y = u * d[1] - v * d[0] + .010 * s * np.sin(np.clip(t, 0, 1) * np.pi) * side * np.sign(x1 - x0)
            w = (.0052 + .0085 * np.clip(t, 0, 1)) * s; e = np.where(y > 0, y / w, y / (1.7 * w)); q += am * s * (np.exp(-e * e) - .30 * np.exp(-((np.abs(e) - 1.9) / .7) ** 2)) * step(-.10, .10, t) * step(1.05, .45, t)
        for d_, am in ((-.007, .0030), (.010, .0026)): q += am * s * np.exp(-((x - d_ - .010 * c * c * np.sign(d_)) / .0050) ** 2) * step(1.15, .35, np.abs(c))
        h[o] = q
    return amp * h * step(.03 * s, .09 * s, sa) * step(L1 + L2 - .034 * s, L1 + L2 - .060 * s, sa)


def arm_race(b, P, amp=1.0, seed=5):
    """A long race sleeve with a little room in it: the pulled lines of `arm_tension` in the crook, and round the back of the arm, which the camera behind the rider sees, the flatter crescents of `arm_folds`."""
    J, s = b.J, b.s; L = dist(J, 'foreArmL', 'upperArmL') + dist(J, 'handL', 'foreArmL'); return arm_tension(b, P, amp, seed) + arm_folds(b, P, .42 * amp, seed + 2) - .0045 * s * step(L - .110 * s, L - .060 * s, arm_s(b, P))


def pull(u, v, u0, v0, u1, v1, w0, w1, am, bow=0.0, open0=0.0, open1=0.0):
    """One pulled fold on a flat pattern (metres): a ridge from 0 to 1, steep on one side, with a shallow valley beside it; w0 -> w1: width, bow: how far it sags sideways, open: 1 = runs out over that end at full height."""
    dx, dy = u1 - u0, v1 - v0; L = np.hypot(dx, dy); t = ((u - u0) * dx + (v - v0) * dy) / L ** 2; y = ((u - u0) * dy - (v - v0) * dx) / L + bow * np.sin(np.clip(t, 0, 1) * np.pi); w = w0 + (w1 - w0) * np.clip(t, 0, 1); e = np.where(y > 0, y / w, y / (1.75 * w))
    a = np.maximum(step(-.06, .22, t), open0 * (t > -.6)); b = np.maximum(step(1.06, .60, t), open1 * (t < 1.6)); return am * (np.exp(-e * e) - .32 * np.exp(-((np.abs(e) - 1.9) / .75) ** 2)) * a * b


def body_tension(b, P, amp=1.0, seed=5):
    """Folds of a loose race jersey on a rider who leans over the bar (metres above the simulated cloth): long ones pulled from the armpits and shoulder blades down to the loins, short ones that stack at the waist and over the
    belly, and soft pleats that hang out over the hem. Coordinates: u = round the body from the spine (left +), v = height above the hips, both in units of the build."""
    s = b.s; x, y, z = P[:, 0] / s, P[:, 1] / s, (P[:, 2] - b.h[2]) / s; u = np.arctan2(y, -(x + .012)) * .15; h = np.zeros(len(P)); g = np.random.default_rng(seed); j = lambda k: g.normal() * k
    F = [(.205, .330, .050, .085, .009, .017, .0068, .012, 0, 0), (.222, .270, .098, -.020, .009, .018, .0078, .010, 0, 0), (.236, .205, .150, -.060, .010, .017, .0070, -.008, 0, .5), (.130, .360, .030, .190, .010, .016, .0040, .008, 0, 0),              # back: pulled lines
         (.300, .085, .150, .058, .008, .013, .0062, -.007, 0, 0), (.290, .038, .175, -.002, .008, .014, .0062, -.006, 0, 0), (.205, .125, .085, .118, .008, .012, .0040, .006, 0, 0),                                                                      # waist
         (.022, -.022, .030, -.115, .007, .012, .0050, .003, 0, 1), (.058, .000, .070, -.115, .009, .014, .0074, .004, 0, 1), (.098, -.030, .094, -.115, .007, .011, .0056, -.003, 0, 1), (.136, -.010, .124, -.115, .009, .014, .0082, .005, 0, 1), (.172, -.026, .166, -.110, .007, .011, .0056, .003, 0, 1), (.208, -.015, .212, -.100, .010, .015, .0078, -.005, 0, 1),                                                                 # pleats over the hem
         (.275, .300, .400, .130, .009, .016, .0064, -.012, 0, 0), (.262, .235, .372, .040, .009, .016, .0066, -.012, 0, 0), (.345, .335, .440, .235, .009, .015, .0042, -.007, 0, 0)]                                                                  # front: from the armpits to the belly
    for sd in (1, -1):
        for u0, v0, u1, v1, w0, w1, am, bow, o0, o1 in F: k = g.uniform(.72, 1.18); h += pull(u * sd, z, u0 + j(.007), v0 + j(.010), u1 + j(.014), v1 + j(.012), w0, w1, am * k, bow * g.uniform(.4, 1.4), o0, o1) * (u * sd > -.03) * (np.abs(u) < .465)
    uf = np.arctan2(y, x + .012) * .15; front = step(.235, .175, np.abs(uf))                          # belly: creases that run right across
    for v, a, c, am, w in ((.150, -.13, .16, .0046, .010), (.108, -.17, .10, .0062, .0105), (.070, -.09, .18, .0066, .011), (.030, -.18, .12, .0062, .011), (-.008, -.12, .17, .0044, .010)):
        t = (uf - a) / (c - a); q = (z - v - .020 * np.sin(uf * 9 + v * 40) - .10 * uf * np.sign(a + c)) / w; q = np.where(q > 0, q * 1.35, q * .8); h += am * (np.exp(-q * q) - .3 * np.exp(-((np.abs(q) - 1.9) / .75) ** 2)) * step(-.05, .30, t) * step(1.05, .70, t) * front
    h = np.where(h > 0, .0125 * np.tanh(h / .0125), .0040 * np.tanh(h / .0040)); return amp * s * h * step(.455, .400, z)


def sleeve_tension(b, P, amp=1.0, seed=5):
    """Folds of a short, wide race sleeve (metres above the simulated cloth): pulled from the armpit and from the shoulder seam round the arm, running out over the hem."""
    s, J = b.s, b.J; at = lambda X: (lambda q: np.arctan2(q[3], -q[2]))(b.arm.local(fold(X))); M = fk(J, ATTACK); dn = float(at((J['upperArmL'] * .5 + J['foreArmL'] * .5 + M['upperArmL'][:3, :3].T @ [0, 0, -.03])[None].astype(F32))[0]); v = arm_s(b, P) / s; c = (at(P) - dn + np.pi) % TAU - np.pi; h = np.zeros(len(P)); g = np.random.default_rng(seed)          # c = 0: the side that hangs down
    for sd in (1, -1):
        o = P[:, 1] * sd > 0
        for v0, c0, v1, c1, am, bow, op in ((.060, .35, .200, 1.75, .0062, .006, 0), (.066, -.40, .215, -1.65, .0062, -.006, 0), (.105, .15, .245, .95, .0056, .005, 1), (.100, -.10, .240, -.80, .0052, -.004, 1), (.050, 2.90, .165, 1.85, .0044, -.005, 0), (.060, -2.75, .180, -1.95, .0044, .005, 0), (.165, 2.60, .250, 2.15, .0040, .003, 1)):
            m = (c0 + c1) / 2 + g.normal() * .15; k = (c1 - c0) / 2; h += o * pull(v, ((c - m + np.pi) % TAU - np.pi) * .055, v0 + g.normal() * .008, -k * .055, v1 + g.normal() * .008, k * .055, .0085, .0150, am * g.uniform(.8, 1.2), bow, 0, op)
    h = np.where(h > 0, .0100 * np.tanh(h / .0100), .0030 * np.tanh(h / .0030)); return amp * s * h * step(.035, .075, v)


def leg_tension(b, P, amp=1.0, seed=11):
    """Folds of light race trousers (metres above the simulated cloth): drag lines from the hip and the seat towards the knee, spare cloth in slanted folds down the calf that stack above the cuff."""
    from rider_a_kit import limb
    s, J = b.s, b.J; L1, L2 = dist(J, 'shinL', 'thighL'), dist(J, 'footL', 'shinL'); sl, an, ra = limb(b.leg, P, (1, 0, 0), .02 * L1); k_ = (sl - L1) / s; end = (L2 - .042 * s) / s; wrap = lambda v: (v + np.pi) % TAU - np.pi; c = wrap(an + np.pi / 2); R = np.interp(k_, [-.35, -.1, .15, .4], [.080, .062, .056, .042]); h = np.zeros(len(P))          # c = 0: the back of the leg, + = outside
    F = [(-.335, -1.10, -.135, .30, .0050, .010), (-.290, 1.45, -.115, -.10, .0052, -.010), (-.215, 2.10, -.110, 1.00, .0046, .008), (-.345, 3.60, -.285, 1.70, .0056, .006), (-.300, 3.90, -.225, 2.45, .0050, .006), (-.250, 4.10, -.150, 3.30, .0036, .005),
         (.120, -.60, .235, .85, .0056, .008), (.135, 1.15, .270, -.55, .0056, -.009), (.200, 2.35, .310, .95, .0052, .007), (.215, -1.70, .315, -.25, .0052, -.007), (.285, 1.10, .345, -.75, .0052, .005), (.318, -1.50, .352, .55, .0044, -.004), (.305, 2.90, .350, 1.55, .0044, .004), (.140, 3.40, .260, 2.30, .0034, .006)]
    for sd in (1, -1):
        g = np.random.default_rng(seed + sd); o = P[:, 1] * sd > 0; q = np.zeros(o.sum()); kk, cc, r = k_[o], c[o], R[o]
        for k0, c0, k1, c1, am, bow in F:
            k0, k1, c0, c1 = k0 + g.normal() * .008, k1 + g.normal() * .010, c0 + g.normal() * .16, c1 + g.normal() * .20; m = (c0 + c1) / 2; q += pull(kk, wrap(cc - m) * r, k0, (c0 - m) * .058, k1, (c1 - m) * .058, .0080, .0145, am * g.uniform(.75, 1.2), bow)
        h[o] = q
    h = np.where(h > 0, .0100 * np.tanh(h / .0100), .0030 * np.tanh(h / .0030)); return amp * s * h * step(-.42, -.34, k_) * step(end - .030, end - .060, k_)


def nrm_rows(v): return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
def tri(Q): return np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def spread(Q, n, g=4):
    """Sparse matrix that puts g x g sample points on every quad."""
    t = (np.arange(g) + .5) / g; u, v = (a.ravel() for a in np.meshgrid(t, t)); w = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1); r = np.arange(len(Q) * g * g)
    return sparse.coo_matrix((np.tile(w, (len(Q), 1)).ravel(), (np.repeat(r, 4), np.repeat(Q, g * g, 0).ravel())), (len(r), n)).tocsr()


def hem_height(x, y, hem):
    """How far the points x lie inside the garment y, measured from its hem line along the axis of the opening (both in the rest pose)."""
    h = y[hem]; c = h.mean(0); n = np.linalg.svd(h - c)[2][2]; n = n if (y.mean(0) - c) @ n > 0 else -n; u = nrm_rows(np.cross(n, [[.3, 1, .2]]))[0]; v = np.cross(n, u); az = lambda p: np.arctan2((p - c) @ v, (p - c) @ u); a = az(h); o = np.argsort(a); return (x - c) @ n - np.interp(az(x), a[o], ((h - c) @ n)[o], period=2 * np.pi)


# one leg swung out (table top, can-can), as measured in the game: the thigh must not come through a long race tail
TRICKS = [{'hips': (8, 43, -6), 'spine1': (5, 2, -2), 'spine2': (5, 2, -2), 'chest': (5, 1, -2), 'thighR': (-5, -133, -43), 'shinR': (5, 47, -1), 'thighL': (-34, -60, -43), 'shinL': (2, -23, -1)},
          {'hips': (-4, 36, 1), 'spine1': (-2, 2, 0), 'spine2': (-2, 2, 0), 'chest': (-2, 1, 0), 'thighR': (13, -63, -8), 'shinR': (2, 20, -1), 'thighL': (-26, -109, -55), 'shinL': (-2, 22, 1)}]


def tuck(X, W, QX, Y, QY, WY, J, hem, gap=.0045, poses=RANGE, it=12, deep=.016, soft=(-.020, -.008), far=.030, most=.055, even=False, log=None):
    """Slips an inner layer X under the outer layer Y (both in the rest pose). Quads more than `far` inside the hem (a number, or a function of the position) are never seen: they are reported for removal.
    All other samples above the hem have to stay `gap` below the innermost cloth that covers them, in every pose of the range. Returns the new vertices and the removable quads."""
    X = X.copy(); hem = np.asarray(hem); S = spread(QX, len(X)); g = S.shape[0] // len(QX); Ty = tri(QY); X0 = X.copy(); NX = nrm_rows(quad_normals(X, QX)); left = []; E_ = np.concatenate([QX[:, [i, (i + 1) % 4]] for i in range(4)]); deg = np.maximum(np.bincount(E_.ravel(), minlength=len(X)), 1)[:, None]; hs = hem_height(S @ X, Y, hem); c = step(*soft, hs); gone = (hs > (far(S @ X) if callable(far) else far)).reshape(-1, g).all(1); c[np.repeat(gone, g)] = 0; St = S.T.tocsr()
    def at(M): x, y = lbs(X, W, M), lbs(Y, WY, M); return x, S @ x, nrm_rows(S @ quad_normals(x, QX)), y, NV.BVH(y, Ty)
    todo = [fk(J, q) for q in (STANCE_TOP, {}, *poses)]
    for k in range(it + 1):
        for M in todo:
            x, p, n, y, bvh = at(M); h, t, s = bvh.cast(p - n * deep, n, deep + gap); d = np.where((h >= 0) & (s < 0) & (t > .001), gap - (t - deep), 0) * c
            if k == it: left.append(int((d > gap + .0005).sum())); continue
            v = d > 1e-5; w = np.asarray(St[:, v].sum(1)).ravel(); dx = (St[:, v] @ (n[v] * d[v, None])) / np.maximum(w, 1e-9)[:, None]; m = w > .02; q = unlbs(x[m] - dx[m], W[m], M) - X0[m]; a = np.einsum('nk,nk->n', q, NX[m])[:, None]; q = NX[m] * np.minimum(a, 0) + .35 * (q - NX[m] * a) if even else q; X[m] = X0[m] + q * np.minimum(1, most / np.maximum(np.linalg.norm(q, axis=1), 1e-9))[:, None]          # even: only inwards; where the cloth is folded over itself a push the wrong way would leave a spike
        if even and k in (it // 2, it - 3):                                                                   # evens the dents out, so that the cloth below the hem is not crumpled
            for _ in range(2): d_ = X - X0; X = X0 + .5 * d_ + .5 * np.stack([np.bincount(E_[:, 0], d_[E_[:, 1], a_], len(X)) + np.bincount(E_[:, 1], d_[E_[:, 0], a_], len(X)) for a_ in range(3)], 1) / deg
    if log: log('tucked', int((c > 0).sum()), 'samples, moved up to', round(float(np.linalg.norm(X - X0, axis=1).max()) * 1000, 1), 'mm, still outside per pose', left)
    return X, gone
