"""Rider generator A, part 9d: the tail of a top on the hips. The simulation lays the cloth on the body, not on the trousers the player sees: at the seat the hem hung two to three centimetres away from them like a
little skirt, and beside the hip joint the cloth fell into a loop that stuck out as a thorn, or the edge of the trousers came through it. Here, in the riding pose:

  relax   loops of cloth at the flanks are drawn out, the folds beside them stay
  weights over the hips the cloth bends as the trousers below it do, so that it keeps its distance in every pose (before, a crouch pushed the thighs out through it)
  fall    the sides fall nearly straight from the ribs to the hips instead of following the waist
  tuck    a wide shirt lies no further than a few centimetres from the ribs, closest where the strap of a protector runs; its weights go from the arms to the ribs
  way     how far the trousers lie below (or above) the cloth, measured along its normals in the poses of a ride; it moves to just above them, in passes from wide to fine, and the hem runs even (the trousers are baked after the top: what still looks out they tuck in themselves)
  belt    a front that was tucked in falls softly and stays outside the waist of the trousers

folds() models soft folds on a back that is too smooth, creases() the few deep ones of a sleeve; both also say how dark their valleys are. sleeves() brings the cloth of a sleeve close to the arm.
"""
import os
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from rider_a_sdf import *
from rider_a_spec import *
from rider_a_skin import *
from rider_a_mesh import quad_normals

TAU = 2 * np.pi
unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-20)
tri = lambda Q: np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def family(pose):
    """The poses of a ride, as measured in the game: riding, the deep crouch with the knees out (landing), legs nearly stretched."""
    h, y = pose['hips'], pose['shin']; return [pose, {**pose, 'hips': (0, 50, 0), 'thigh': (6, -96, 27), 'shin': (-7, 70, 2)}, {**pose, 'hips': (0, 31, 0), 'thigh': (2, -36, 10), 'shin': (0, 14, 0)}]


def neighbours(Q, n):
    E = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]); A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)).tocsr(); A = A + A.T; k = np.repeat(np.arange(n), np.diff(A.indptr))
    def most(v, it):
        for _ in range(it): r = v.copy(); np.maximum.at(r, k, v[A.indices]); v = r
        return v
    return most


def finished(g, name):
    """A mesh of the finished file: points at rest, weights, triangles."""
    from rider_a_glb import load, arrays
    q = arrays(load(os.path.join(g.ROOT, 'assets', 'models', f'rider_{g.WHO}.glb')), name); v = q['V'].astype(float); w = np.zeros((len(v), len(BONES))); np.add.at(w, (np.arange(len(v))[:, None], q['J'].astype(int)), q['W'].astype(float)); return v, w / w.sum(1, keepdims=True), q['T'].astype(int)


def lay(g, X, W, f, tp, stance, sm, near=.0060, up=.055, dn=.095, hug=((5, 300, .050), (3, 90, .030), (2, 40, .018)), cover=.020, hold=(.085, -.020), fall=.004, tuck=.050, waist=(.90, .70), pit=(.60, .48, .95), low=True, ribs=(.29, .45), twin=True, lie=.007, log=print):
    """X, W: cloth at rest and its weights (fine net). Returns both anew."""
    import rider_a_native as NV
    J, E, F, b = g.base(); s = b.s; m = tp.m; M = fk(J, stance); P0 = f.C @ m.V; body = (f.C @ (np.nan_to_num(m.key('kind')) == 0).astype(float)) > .6; a = np.abs(np.arctan2(P0[:, 1], -(P0[:, 0] / s + .012) * s)); z = (P0[:, 2] - b.h[2]) / s; most = neighbours(f.Q, f.n)
    _, _, Wt, _ = g.get('cut'); Dp = g.get('trousers'); Wq = np.asarray(Dp.f.B @ Wt); px = unlbs(Dp.x, Wq, fk(J, Dp.stance)); Y = lbs(X, W, M)
    # ---- relax: where the cloth folds back on itself ----
    n1 = quad_normals(Y, f.Q); ns = unit(sm(n1, 160)); flat = ((sm(n1, 2) * ns).sum(1) < .52) & (z < .20) & (a > .5) & (a < 2.3) & body; w = np.clip(sm(most(flat.astype(float), 5), 25) * 1.6, 0, 1); log('hips: folded back', int(flat.sum()), 'points')
    for _ in range(50): Y = Y + (sm(Y, 8) - Y) * w[:, None]
    # ---- weights of the trousers below ----
    T = lbs(px, Wq, M); i = cKDTree(T).query(Y, k=8)[1]; Wn = sm(Wq[i].mean(1), 30); mid = step(.75, .25, a)[:, None]; Wn = Wn * (1 - mid) + sm(Wn, 200) * mid; share = step(*hold, z) * np.interp(a, [0, .5, 1.1, 1.9, 2.5], [.84, .90, .97, .92, .62]) * body; share = sm(share, 40)[:, None]; W = W * (1 - share) + Wn * share; W = sm(W, 14); W /= W.sum(1, keepdims=True)
    # ---- fall: sideways, in the riding pose ----
    side = np.sign(Y[:, 1]) * step(.02, .08, np.abs(Y[:, 1])); q = fall * s * np.interp(z, *(([.00, .05, .10, .15, .20], [0, 1, 1, .5, 0]) if low else ([.02, .10, .17, .25, .33], [0, .7, 1, .6, 0]))) * step(.55, 1.25, a) * step(2.7, 1.9, a) * body; Y[:, 1] += side * sm(q, 60)
    # ---- tuck: a wide shirt lies no further than this from the ribs, below the arms a little more. Under a protector it has to go in anyway, and between plate and armpit it would be drawn out like rubber; where the strap of a protector runs (pit) it has to lie so close that the strap can press it down ----
    if tuck:
        import rider_a_dress as DR; from rider_a_body import fold
        _, bp = DR.stance(g.R_, J, F, stance); u = body & (z > .06) & (z < .50); d = np.zeros(f.n); d[u] = bp.torso(fold(Y[u].astype(F32))); far = tuck * s * np.interp(z, [.06, .14, .20, .36, .42, .47], [*waist, *pit, 3.0]); q = np.clip(d - far, 0, .09) * step(.06, .12, z) * step(.49, .42, z); log('hips: cloth off the ribs, mm', np.round(np.percentile(d[u & (z > .14) & (z < .36) & (a > .7) & (a < 2)] * 1000, [5, 25, 50, 75, 95, 100])).astype(int))
        for _ in range(3):
            n = np.zeros((f.n, 3)); n[u] = np.stack([bp.torso(fold((Y[u] + h_).astype(F32))) - d[u] for h_ in np.eye(3) * .004], 1) / .004; n = unit(sm(n, 60)); Y = Y - n * (sm(q, 90) * .8)[:, None]; d[u] = bp.torso(fold(Y[u].astype(F32))); q = np.clip(d - far, 0, .09) * step(.06, .12, z) * step(.49, .42, z)
        log('hips: tucked, mm', np.round(np.percentile(d[u & (z > .14) & (z < .36) & (a > .7) & (a < 2)] * 1000, [5, 25, 50, 75, 95, 100])).astype(int))
    # ---- the cloth on the ribs follows the ribs, not the arms: it had up to seven tenths of its weight on the upper arms, so that at rest, where a protector presses it flat, it stood a hand's breadth away from the body and was drawn out like rubber ----
    if ribs:
        ar, tk = [BI[q + x] for q in ('upperArm', 'foreArm', 'hand') for x in 'LR'], [BI[q] for q in ('hips', 'spine1', 'spine2', 'chest')]; k = sm(step(ribs[1], ribs[0], z) * body, 120)[:, None]; W = W.copy(); off = W[:, ar] * k; W[:, ar] -= off; T_ = W[:, tk] + 1e-6 * np.array([0, 0, .3, .7]); W[:, tk] += off.sum(1, keepdims=True) * T_ / T_.sum(1, keepdims=True); log('hips: weight taken from the arms', round(float(off.sum(1).max()), 2))
    if twin:                                                                                          # a wide shirt falls into other folds on the left than on the right, and some lie over each other: the lower part takes from both sides what lies flat
        mir = cKDTree(P0).query(P0 * [1, -1, 1])[1]; n1 = quad_normals(Y, f.Q); bad = sm(most(((sm(n1, 2) * unit(sm(n1, 160))).sum(1) < .78).astype(float), 4), 60) + .01; X = unlbs(Y, W, M); sw = [BI[q[:-1] + {'L': 'R', 'R': 'L'}[q[-1]]] if q[-1] in 'LR' and q[:-1] + {'L': 'R', 'R': 'L'}[q[-1]] in BI else BI[q] for q in BONES]
        u = (bad / (bad + bad[mir]) * step(.24, .13, z) * body)[:, None]; X = X * (1 - u) + X[mir] * [1, -1, 1] * u; W = W * (1 - u) + W[mir][:, sw] * u; Y = lbs(X, W, M); n1 = quad_normals(Y, f.Q); log('hips: both sides alike, folded over', int((bad > .5).sum()), '→', int(((sm(n1, 2) * unit(sm(n1, 160))).sum(1)[body & (z < .13)] < .5).sum()))
    calm = np.clip(1.5 * sm(step(.95, 1.35, a) * step(2.85, 2.55, a) * step(-.17, -.13, z) * step(.24, .13, z) * body, 60), 0, 1)
    for _ in range(90): Y = Y + (sm(Y, 10) - Y) * (calm * .9)[:, None]          # crumpled cloth beside the crease of the hip would stay as a bump with corners
    X = unlbs(Y, W, M)
    # ---- way: the tail lies on the trousers all round. With half their weights and no more than 18 mm of way it stood off like a wide sack, with corners at the flanks, and in a stretched pose like an open tube ----
    lap = step(1.8, 2.4, a); seat = step(.13, .03, z) * (1 - .35 * lap) * body; k_ = seat > .001; TT = tri(Dp.f.Q); poses = [(n_, fk(J, p)) for n_, p in enumerate(family(stance))]; under = {n_: NV.BVH(lbs(px, Wq, Mp), TT) for n_, Mp in poses}; X0 = X; hang = step(-.045, -.095, z) * step(1.05, .70, a)          # below the fullest place of the seat a tail hangs, it does not go in under it
    for r, (ring, wide, pull) in enumerate(hug):
        N = unit(sm(quad_normals(X, f.Q), 120)); way = np.full(len(X), np.inf)
        for n_, Mp in poses:
            y = lbs(X[k_], W[k_], Mp); n = unit(lbs_dir(N[k_], W[k_], Mp)); h, t, _ = under[n_].cast(y + n * up, -n, up + dn); gap = np.where(h >= 0, t - up, np.inf); gap = np.where(gap < (-.022, -.010, -.022)[n_], np.inf, gap); way[k_] = np.minimum(way[k_], gap)          # deeper inside: that is the thigh pressed into the belly, no cloth could go round it
            if r in (0, len(hug) - 1): log('hips: pass', r, 'pose', n_, 'cloth above the trousers, mm', np.round(np.percentile(gap[np.isfinite(gap)], [1, 10, 50, 90, 99]) * 1000).astype(int))
        ok = np.isfinite(way); g_ = ok * 1.0; v = np.where(ok, np.clip(near * (1 + .8 * lap) - way, -pull * (1 - .8 * hang), cover * (1 - lap)), 0); mean = sm(v * g_, 80) / np.maximum(sm(g_, 80), 1e-3); v = np.where(ok, v, mean * (1 - .8 * hang)) * seat; go = sm(most(v, ring), wide); (np.savez(os.environ['DEBUG_LAY'] + str(r), a=np.arctan2(P0[:, 1], -(P0[:, 0] / s + .012) * s), z=z, way=way, go=go, v=v, body=body, Y=lbs(X, W, M)) if os.environ.get('DEBUG_LAY') else 0); go = np.minimum(go, .012 - ((X - X0) * N).sum(1)); X = X + N * go[:, None]          # + = outwards
    N = unit(sm(quad_normals(X, f.Q), 120)); Mp = fk(J, RANGE[3]); y = lbs(X[k_], W[k_], Mp); n = unit(lbs_dir(N[k_], W[k_], Mp)); h, t, _ = NV.BVH(lbs(px, Wq, Mp), TT).cast(y + n * .09, -n, .15); log('hips: stretched out behind the saddle, cloth above the trousers, mm', np.round(np.percentile((t - .09)[h >= 0], [1, 10, 50, 90, 99]) * 1000).astype(int)); log('hips: cloth moved, mm', np.round(np.percentile(((X - X0) * N).sum(1)[k_], [0, 5, 50, 95, 100]) * 1000, 1))
    # ---- front: the belly of a wide shirt hung over its own hem; tucked in, it would leave a sharp edge there. Soft, one fall from the chest to the hem ----
    if tuck and tuck < .04:
        Y = lbs(X, W, M); w = sm(step(1.55, 2.05, a) * step(.34, .24, z) * step(-.17, -.11, z) * body, 40)
        for _ in range(90): Y = Y + (sm(Y, 8) - Y) * (w * .9)[:, None]
        # its hem lies on the lap and goes along with the thighs, in the middle with both at once: stretched out (superman) it stood open like a bell
        i = cKDTree(T).query(Y, k=8)[1]; q = sm(step(.06, -.08, z) * step(1.65, 2.2, a) * body, 80)[:, None] * .62; Wn = sm(Wq[i].mean(1), 120); both = [[BI['thighL'], BI['thighR']], [BI['shinL'], BI['shinR']]]; k = step(.17, .06, np.abs(Y[:, 1]) / s)[:, None]
        for c in both: Wn[:, c] = Wn[:, c] * (1 - k) + Wn[:, c].mean(1, keepdims=True) * k
        q = q * (1 - .45 * k); W = W * (1 - q) + Wn * q; W = sm(W, 20); W /= W.sum(1, keepdims=True)
        X = unlbs(Y, W, M)
    # ---- belt: the waist of the trousers stays under the front of the shirt (standing in the workshop it looked out between the buttons) ----
    belly = sm(step(1.35, 1.95, a) * step(.32, .25, z) * body, 60); kb = belly > .004; ZT = px[:, 2][TT].min(1)
    for r in range(3 if tuck and tuck < .04 else 0):            # only where the front was tucked in; a race cut lies outside the belt anyway, and its hem would crumple in the lap
        N = unit(sm(quad_normals(X, f.Q), 120)); push = np.zeros(f.n)
        for n_, p in enumerate(family(stance)):
            Mp = fk(J, p); y = lbs(X[kb], W[kb], Mp); n = unit(lbs_dir(N[kb], W[kb], Mp)); bvh = NV.BVH(lbs(px, Wq, Mp), TT[ZT > b.h[2] + (.05, .05, -.09)[n_] * s]); h, t, _ = bvh.cast(y + n * .05, -n, .10); push[kb] = np.maximum(push[kb], np.where(h >= 0, np.clip(near + .003 - (t - .05), 0, .050), 0))
        log('hips: front above the belt, points inside it', int((push > near + .003).sum()), 'by mm', np.round(np.percentile(push[push > 0] * 1000, [50, 95, 100])).astype(int) if (push > 0).any() else ''); X = X + N * (sm(most(push, 5), 50) * 1.08 * belly)[:, None]
    if not (tuck and tuck < .04):                                                                     # race cut: its front hem lay in the lap like a crumpled rag, with a tongue between the thighs and points at the side panels
        Y = lbs(X, W, M); w = sm(step(1.75, 2.15, a) * step(.15, .06, z) * body, 40)
        for _ in range(70): Y = Y + (sm(Y, 8) - Y) * (w * .9)[:, None]
        X = unlbs(Y, W, M)
    # ---- once more: what turned over while it moved (the edge of the front beside the thigh) ----
    Y = lbs(X, W, M)
    for r in range(3):
        n1 = quad_normals(Y, f.Q); ns = unit(sm(n1, 160)); flat = ((sm(n1, 2) * ns).sum(1) < (.30, .30, .15)[r]) & (z < (.24, .50)[bool(tuck)]) & (a > .15) & (a < 2.9) & body; log('hips: turned over', int(flat.sum()), 'points', int((flat & (z > .24)).sum()), 'at the arms', 'at', np.round([z[flat].min(), z[flat].max(), a[flat].min(), a[flat].max()], 2) if flat.any() else '')
        if not flat.any(): break
        w = np.clip(sm(most(flat.astype(float), 4), 20) * 1.6, 0, 1)
        for _ in range(40): Y = Y + (sm(Y, 8) - Y) * w[:, None]
    # ---- no thorn: a tip that stands higher over the cloth around it than a soft fold does goes back ----
    on = step(-.16, -.12, z) * step(.26, .20, z) * step(.6, .9, a) * body
    for r in range(8):
        n = unit(sm(quad_normals(Y, f.Q), 30)); o = np.clip(((Y - sm(Y, 24)) * n).sum(1) - .0026, 0, .03) * on
        if r == 0: log('hips: tips, mm', np.round(np.percentile(o[on > .5] * 1000, [90, 99, 100]), 1))
        Y = Y - n * sm(o, 4)[:, None]
    log('hips: tips now, mm', np.round(np.percentile(o[on > .5] * 1000, [90, 99, 100]), 1))
    # ---- iron: what all the pushing left crumpled goes flat; the folds are modelled afterwards ----
    for r in range(2):
        n1 = quad_normals(Y, f.Q); rough = step(.93, .80, (n1 * unit(sm(n1, 60))).sum(1)) * step(.27, .19, z) * body; log('hips: crumpled', int((rough > .5).sum()), 'points'); w = np.clip(sm(most(rough, 6), 40) * 1.8, 0, 1)
        for _ in range(40): Y = Y + (sm(Y, 8) - Y) * w[:, None]
    w = sm(step(1.35, 1.80, a) * step(.15, .21, z) * step(.47, .41, z) * body, 20)[:, None]          # chest: many small folds that hung down from the collar looked like soot
    for _ in range(40): Y = Y + (sm(Y, 8) - Y) * w
    if lie is not None:
        c0 = m.V[tp.hemloop]; ah, zh = np.abs(np.arctan2(c0[:, 1], -(c0[:, 0] / s + .012) * s)), (c0[:, 2] - b.h[2]) / s; o = np.argsort(ah); low_ = step(.065, .010, z - np.interp(a, ah[o], np.convolve(np.pad(zh[o], 2, 'edge'), np.ones(5) / 5, 'valid')))
        r = np.maximum(step(.080, -.005, z), low_) * body; Ms = [(fk(J, p), w_, o) for p, w_, o in ((RANGE[3], 1.0, 1.6), (RANGE[0], 1.0, .8), (RANGE[1], .7, .7))]; W0 = W; W = settle(Y, W, f, M, Ms, px, Wq, Dp.f.Q, a, z, P0[:, 1] / s * np.sign(J['thighL'][1]), r, sm, lie, log)
        if getattr(Dp, 'seat', None) is not None: k = sm(step(1.95, 1.30, a), 40)[:, None]; W = W * (1 - k) + follow(Y, W0, M, Ms, px, Wq, Dp.f.Q, z, r, sm, log) * k          # behind and at the flanks like the trousers; in front the hem hangs from the belly
    X = unlbs(Y, W, M); return X, W


def settle(Y, W, f, M, Ms, px, Wq, QT, a, z, y0, r, sm, lie, log=print):
    """How much of the tail turns with the thigh and how much with the hips. With the weights of the trousers below it stood up like a cape behind the saddle and hung open like a bell in front as soon as the
    hips stretched. In the riding pose Y nothing changes; the share is chosen point by point so that the cloth lies `lie` over the trousers when the rider is stretched out as well, and then evened out;
    never more than a third: with more the flanks puffed up as soon as the thighs moved."""
    from rider_a_top import smoother
    r = sm(r, 20); k = np.where(r > .02)[0]; L = step(-.045, .045, y0); H, Th = np.zeros_like(W), np.zeros_like(W); H[:, BI['hips']] = 1; Th[:, BI['thighL']] = L; Th[:, BI['thighR']] = 1 - L; q = r[:, None]; even = smoother(QT, len(px)); S = np.linspace(0, .32, 9); A = np.linspace(0, np.pi, 15); n_ = np.clip(np.digitize(a[k], A) - 1, 0, 13); g = r[k] ** 2 * step(.05, .0, z[k]); C = 0; how = []
    for Mp, much, off in Ms:                        # stretched out behind the saddle, riding, landing: standing off counts `off` times as much as being inside (the trousers make room under the top)
        T = lbs(px, Wq, Mp); NT = unit(even(quad_normals(T, QT), 24)); tree = cKDTree(T)

        def over(w, i, T=T, NT=NT, tree=tree, Mp=Mp): y = lbs(unlbs(Y[i], w, M), w, Mp); j = tree.query(y)[1]; return ((y - T[j]) * NT[j]).sum(1)
        how.append(over); d = np.stack([over(W[k] * (1 - q[k]) + (H[k] * (1 - s_) + Th[k] * s_) * q[k], k) for s_ in S]) - lie; c_ = np.where(d > 0, off * d, -d).clip(0, .06); C = C + much * np.stack([np.bincount(n_, g * c, 14) / np.maximum(np.bincount(n_, g, 14), 1e-9) for c in c_])
    for _ in range(2): C = .25 * np.pad(C, ((0, 0), (1, 1)), 'edge')[:, :-2] + .5 * C + .25 * np.pad(C, ((0, 0), (1, 1)), 'edge')[:, 2:]          # one share for every direction round the hips, neighbours alike
    sb = S[C.argmin(0)]
    for _ in range(3): sb = np.convolve(np.pad(sb, 1, 'edge'), [.25, .5, .25], 'valid')
    s_ = sm(np.interp(a, (A[1:] + A[:-1]) / 2, sb), 60)[:, None]; pc = lambda d_: np.round(np.percentile(d_ * 1000, [5, 25, 50, 75, 95])).astype(int); h = k[z[k] < 0]; W1 = W * (1 - q) + (H * (1 - s_) + Th * s_) * q; W1 /= W1.sum(1, keepdims=True)
    for n, o in zip(('stretched out', 'riding', 'landing'), how): log('hips:', n, 'end of the tail above the trousers, mm', pc(o(W[h], h)), '→', pc(o(W1[h], h)))
    log('hips: share of the thigh from the spine to the front', np.round(sb[::2], 2)); return W1


# ---- modelled folds: where a race cut lies too smooth on a bent back ---------------------------------------------------------------
# way over the cut: (angle from the spine, height over the hip joints in units of s) in three to four points; height in mm, half width in mm. BACK: from the armpits to the spine and across the small of the back; TAIL: below a protector
BACK = [([(1.42, .352), (1.00, .326), (.55, .292), (.18, .250)], 6.0, 18), ([(1.50, .318), (1.12, .276), (.74, .226), (.42, .182)], 6.4, 21), ([(1.62, .276), (1.34, .222), (1.02, .160), (.80, .112)], 5.4, 22), ([(.24, .438), (.46, .402), (.86, .386), (1.20, .384)], 3.2, 17)]
SMALL = [([(1.58, .176), (1.20, .140), (.86, .122), (.52, .126)], 3.8, 19), ([(1.52, .098), (1.18, .070), (.88, .060), (.60, .070)], 3.4, 18)]
TAIL = [([(1.36, .160), (1.12, .096), (.92, .030), (.84, -.040)], 4.0, 20), ([(1.62, .060), (1.42, .010), (1.30, -.040), (1.24, -.080)], 3.4, 18)]


def follow(Y, W, M, Ms, px, Wq, QT, z, r, sm, log=print):
    """The tail turns exactly like the trousers it lies on. That is right since their seat is a round one with weights of its own (rider_a_seat): it keeps its place on them in every pose, nothing comes through
    and nothing gapes, and a raised thigh takes the hem in front along. (With a share of a third at most the thigh came through the hem at rest, and a patch of the seat through the tail.)"""
    from rider_a_top import smoother
    d, i = cKDTree(lbs(px, Wq, M)).query(Y, k=12); g = 1 / (d + .008) ** 2; g /= g.sum(1, keepdims=True); Wn = sm(np.einsum('nk,nkj->nj', g, Wq[i]), 60); q = sm(r, 24)[:, None]; W1 = W * (1 - q) + Wn * q; W1 /= W1.sum(1, keepdims=True); even = smoother(QT, len(px)); h = np.where((r > .5) & (z < .02))[0]; pc = lambda d_: np.round(np.percentile(d_ * 1000, [5, 25, 50, 75, 95])).astype(int)
    for n, (Mp, _, _) in zip(('stretched out', 'riding', 'landing'), Ms):
        T = lbs(px, Wq, Mp); NT = unit(even(quad_normals(T, QT), 24)); tree = cKDTree(T); over = lambda w: (lambda y: (lambda j: ((y - T[j]) * NT[j]).sum(1))(tree.query(y)[1]))(lbs(unlbs(Y[h], w[h], M), w[h], Mp)); log('hips:', n, 'end of the tail above the trousers, mm', pc(over(W)), '→', pc(over(W1)))
    return W1


def beside(u, C):
    """For points u of a flat pattern: signed distance to the line C and how far along it (0..1)."""
    S0, S1 = C[:-1], C[1:]; d_ = S1 - S0; L = np.maximum((d_ ** 2).sum(1), 1e-12); v = u[:, None] - S0; e = np.clip((v * d_).sum(2) / L, 0, 1); o = v - e[..., None] * d_; r = np.linalg.norm(o, axis=2); j = r.argmin(1); i = np.arange(len(u)); return r[i, j] * np.sign(d_[j, 0] * o[i, j, 1] - d_[j, 1] * o[i, j, 0]), (j + e[i, j]) / len(S0)


def bow(q, n=40, it=12):
    """A soft line through a few points."""
    t = np.linspace(0, 1, n); c = np.stack([np.interp(t, np.linspace(0, 1, len(q)), q[:, k]) for k in (0, 1)], 1)
    for _ in range(it): c[1:-1] = .5 * c[1:-1] + .25 * (c[2:] + c[:-2])
    return c


def folds(X, W, f, tp, b, M, sm, seed, back=1.0, small=1.0, tail=1.0, log=print):
    """Soft folds along BACK, SMALL and TAIL, in the riding pose: a rounded ridge with a shallow valley on both sides, no two alike. Returns X anew and the shade of the valleys (0..1)."""
    s = b.s; m = tp.m; P0 = f.C @ m.V; body = (f.C @ (np.nan_to_num(m.key('kind')) == 0).astype(float)) > .6; a = np.arctan2(P0[:, 1], -(P0[:, 0] / s + .012) * s); z = (P0[:, 2] - b.h[2]) / s; R = np.interp(z, [-.12, 0, .12, .25, .38, .45], [.165, .160, .130, .140, .150, .120]) * s; g = np.random.default_rng(seed); h, dark = np.zeros(f.n), np.zeros(f.n); from rider_a_kit2 import noise2
    wob = .0042 * noise2(a * R, z, .075) + .0014 * noise2(a * R + .3, z, .030); many = [(p, A * back, w, sd) for p, A, w in BACK for sd in (1, -1)] + [(p, A * small, w, sd) for p, A, w in SMALL for sd in (1, -1)] + [(p, A * tail, w, sd) for p, A, w in TAIL for sd in (1, -1)]
    for p, A, w, sd in many:
        if A <= 0: continue
        q = np.array(p, float); q[:, 0] = q[:, 0] * sd + g.normal(0, .06, len(q)); q[:, 1] += g.normal(0, .010) + g.normal(0, .006, len(q)); A = A * g.uniform(.55, 1.15) * 1e-3; w = w * g.uniform(.85, 1.2) * 1e-3 * s; c = bow(q)
        near = body & (np.abs(a - c[:, 0].mean()) < np.ptp(c[:, 0]) / 2 + .7) & (z > c[:, 1].min() - .07) & (z < c[:, 1].max() + .07); i = np.where(near)[0]; k_ = np.interp(c[:, 1], [-.12, 0, .12, .25, .38, .45], [.165, .160, .130, .140, .150, .120]) * s; r, way = beside(np.stack([a[i] * R[i], z[i] * s], 1), np.stack([c[:, 0] * k_, c[:, 1] * s], 1)); x = (r + wob[i]) / w; along = step(0, .24, way) * step(1, .62, way) * (1 + .12 * np.sin(9 * way + sd))
        h[i] += A * along * (np.exp(-np.where(x > 0, x / 1.25, x / .85) ** 2) - .34 * np.exp(-((np.abs(x) - 1.9) / .75) ** 2)); dark[i] = np.maximum(dark[i], min(A / .0055, 1) * along * np.exp(-((x + 1.45) / .85) ** 2))
    low = step(-.125, -.085, z) * (1 - .8 * step(.62, .46, np.abs(a)) * step(.150, .125, z)); h *= low; h = sm(h, 5); Y = lbs(X, W, M); N = unit(sm(quad_normals(Y, f.Q), 40)); log('folds modelled, mm', np.round(np.percentile(h[body] * 1000, [0, 5, 95, 100]), 1)); return unlbs(Y + N * h[:, None], W, M), sm(dark * low, 8)          # the number stays smooth


# ---- the few deep folds of a sleeve -----------------------------------------------------------------------------------------------
# way over the sleeve: (place along the upper arm, 0 = shoulder seam, 1 = hem or elbow; angle round the arm from the side the camera sees, + = upwards) in three to four points; depth in mm, half width in mm, darkness of the valley.
# UPPER: pulled from the armpit and the shoulder blade over the back of the arm; BEND: way from the elbow in units of s, gathered in the crook and running out round the outside
UPPER = [([(.03, -1.15), (.30, -.46), (.60, .22), (.90, .84)], 6.6, 14, 1.0), ([(.06, -1.38), (.38, -.98), (.72, -.60), (1.0, -.36)], 5.6, 12, .85), ([(.10, -1.80), (.45, -1.60), (.80, -1.42), (1.0, -1.36)], 5.2, 13, .75), ([(.00, .50), (.20, 1.02), (.44, 1.66)], 4.2, 13, .60)]
BEND = [([(-.012, 2.45), (-.040, 1.70), (-.078, .95), (-.120, .35)], 5.4, 10, .9), ([(.016, 2.50), (.040, 1.75), (.074, 1.00), (.118, .30)], 5.0, 10, .9), ([(-.010, -2.45), (-.034, -1.75), (-.064, -1.10), (-.098, -.62)], 4.6, 10, .8), ([(.020, -2.40), (.052, -1.70), (.092, -1.05), (.138, -.55)], 4.6, 11, .8), ([(.090, 1.50), (.130, .95), (.172, .42)], 3.4, 10, .6)]


def creases(g_, X, W, f, tp, M, sm, seed, upper=1.0, bend=0.0, log=print):
    """Two or three deep, soft folds from the shoulder to the elbow and, on a long sleeve, at the bend: a valley between two rounded ridges, in the riding pose, no two arms alike. Returns X anew and the shade of the valleys (0..1)."""
    J, E, F, b = g_.base(); s = b.s; kind = f.C @ (np.nan_to_num(tp.m.key('kind')) == 1).astype(float); P0 = f.C @ tp.m.V; Y = lbs(X, W, M); at = posed(J, F, M)[0]; look = np.array([-.86, 0, .51]); h, dark = np.zeros(f.n), np.zeros(f.n); from rider_a_kit2 import noise2
    for S, sd in (('L', 1), ('R', -1)):
        i = np.where((kind > .3) & (P0[:, 1] * sd > 0))[0]; g = np.random.default_rng(seed * 7 + sd); sh, el, wr = at['upperArm' + S], at['foreArm' + S], at['hand' + S]; u1, u2 = unit(el - sh), unit(wr - el); L1 = float(np.linalg.norm(el - sh)); y = Y[i]; t1, t2 = (y - sh) @ u1, (y - el) @ u2; low = step(-.030 * s, .030 * s, (y - el) @ unit(u1 + u2))          # above the elbow the upper arm counts, below it the forearm
        def turn(u, o, t):
            q = y - o - t[:, None] * u; e1 = unit(look - u * (look @ u)); e2 = np.cross(u, e1); e2 = e2 * np.sign(e2[2]); return np.arctan2(q @ e2, q @ e1), np.linalg.norm(q, axis=1)
        (a1, r1), (a2, r2) = turn(u1, sh, t1), turn(u2, el, t2); R = float(np.median(r1[(t1 > .3 * L1) & (t1 < .8 * L1)])); beg = float(np.percentile(t1, 1)); end = float(min(np.percentile(t1, 99.5), L1)); wob = .0034 * noise2(a1 * R, t1, .070) + .0012 * noise2(a1 * R + .4, t1, .026)
        for lines, amp, long in ((UPPER, upper, False), (BEND, bend, True)):
            for p, A, w, sh_ in lines:
                if amp <= 0: continue
                q = np.array(p, float); q[:, 1] += g.normal(0, .10) + g.normal(0, .05, len(q)); A = A * amp * g.uniform(.80, 1.15) * 1e-3; w = w * g.uniform(.88, 1.15) * 1e-3 * s
                if long: q[:, 0] = q[:, 0] * s + g.normal(0, .004); x_ = np.where(low > .5, t2, t1 - L1); an = np.where(low > .5, a2, a1)
                else: q[:, 0] = beg + .018 * s + (end - beg - .018 * s) * np.clip(q[:, 0] + g.normal(0, .02, len(q)), 0, 1.02); x_, an = t1, a1
                c = bow(q); d = (an - c[:, 1].mean() + np.pi) % TAU - np.pi + c[:, 1].mean(); r, way = beside(np.stack([x_, d * R], 1), np.stack([c[:, 0], c[:, 1] * R], 1)); x = (r + wob) / w; along = step(.0, .22, way) * (step(1, .58, way) if long or p[-1][0] < .95 else step(1.02, .80, way) * .45 + .55)
                h[i] += A * along * (.60 * np.exp(-((x - 1.20) / .85) ** 2) + .42 * np.exp(-((x + 1.35) / 1.05) ** 2) - .74 * np.exp(-(x / .74) ** 2)); dark[i] = np.maximum(dark[i], sh_ * along * np.exp(-(x / .80) ** 2))
    on = step(.35, .75, kind); h = sm(h * on, 2); N = unit(sm(quad_normals(Y, f.Q), 30)); log('creases of the sleeves, mm', np.round(np.percentile(h[kind > .5] * 1000, [0, 5, 95, 100]), 1)); return unlbs(Y + N * h[:, None], W, M), sm(dark * on, 2)


# ---- sleeves close to the arm ------------------------------------------------------------------------------------------------------
def sleeves(g, X, W, f, tp, stance, sm, gap=((-.22, .040), (-.12, .022), (0, .012), (.10, .010)), fold_=.007, cuff=.05, soft=8, log=print):
    """Below the bent elbow the spare cloth of a sleeve hangs like a bag, and a wide cuff stands open: seen from behind it hides the hand. Here, in the riding pose, the cloth comes in to `gap` from the arm (place from the
    elbow on, metres; measured where the cloth lies closest, so folds stay folds) and folds higher than fold_ get flatter. The last `cuff` metres stay: there the sleeve was fitted to the glove."""
    from rider_a_body import fold; import rider_a_dress as DR; from scipy.ndimage import gaussian_filter, minimum_filter
    J, E, F, b = g.base(); s = b.s; M = fk(J, stance); Y = lbs(X, W, M); _, bp = DR.stance(g.R_, J, F, stance); slv = (f.C @ (np.nan_to_num(tp.m.key('kind')) == 0).astype(float)) < .5; i = np.where(slv)[0]; R = X[i] * [1, 1, 1]; left = R[:, 1] > 0; R[:, 1] = np.abs(R[:, 1])
    _, al, q, w = b.arm.local(R.astype(F32)); ph = (np.arctan2(w, q) / (2 * np.pi)) % 1; el = float((J['upperArmL'] - b.arm.C[0]) @ b.arm.T[0]) + np.linalg.norm(J['foreArmL'] - J['upperArmL']); t = al - el; end = t.max(); goal = np.interp(t, *np.array(gap).T) * s; on = step(gap[0][0], gap[0][0] + .06, t) * (step(end - cuff * .4, end - cuff, t) if cuff else 1)
    lo = t.min(); dz = .010; K = int((end - lo) / dz) + 2; n = 20; iz = (t - lo) / dz; ip = ph * n; side = np.where(left, 0, 1); h = np.eye(3) * .004; reach = lambda P: bp.arms(fold(P.astype(F32)))
    for r in range(3):
        d = reach(Y[i]); D = np.full((2, n, K), 9.); np.minimum.at(D, (side, ip.astype(int) % n, iz.astype(int)), d); D = np.minimum(D, .2); Dm = minimum_filter(D, (1, 3, 3), mode=('nearest', 'wrap', 'nearest')); Dm = gaussian_filter(Dm, (0, 1.2, 1.5), mode=('nearest', 'wrap', 'nearest'))
        if r == 0: say = [(a_, np.round(np.percentile(d[np.abs(t - a_) < .012] * 1000, [5, 50, 95])).astype(int).tolist()) for a_ in (-.12, -.06, 0, .06, .12, .18) if a_ < end and a_ > lo]; log('sleeves: cloth off the arm at places from the elbow, mm', say)
        q_ = np.zeros(f.n); low = Dm[side, ip.astype(int) % n, iz.astype(int)]; q_[i] = np.clip(low - goal, 0, .06) * on; q_ = sm(q_, 25); hi = np.zeros(f.n); hi[i] = np.clip(d - np.maximum(low, goal) - fold_, 0, .05) * (.55 if soft < 12 else .85) * on; q_ = q_ + sm(hi, soft); G = np.zeros((f.n, 3)); G[i] = np.stack([reach(Y[i] + h_) - d for h_ in h], 1); G = unit(sm(unit(G), 25)); Y = Y - G * q_[:, None]
    d = reach(Y[i]); log('sleeves: now', [(a_, np.round(np.percentile(d[np.abs(t - a_) < .012] * 1000, [0, 5, 50, 95])).astype(int).tolist()) for a_ in (-.12, -.06, 0, .06, .12, .18) if a_ < end and a_ > lo]); return unlbs(Y, W, M)
