"""Rider generator A, part 9d: the tail of a top on the hips. The simulation lays the cloth on the body, not on the trousers the player sees: at the seat the hem hung two to three centimetres away from them like a
little skirt, and beside the hip joint the cloth fell into a loop that stuck out as a thorn, or the edge of the trousers came through it. Here, in the riding pose:

  relax   loops of cloth at the flanks are drawn out, the folds beside them stay
  weights over the hips the cloth bends as the trousers below it do, so that it keeps its distance in every pose (before, a crouch pushed the thighs out through it)
  fall    the sides fall nearly straight from the ribs to the hips instead of following the waist
  tuck    a wide shirt lies no further than a few centimetres from the ribs, closest where the strap of a protector runs; its weights go from the arms to the ribs
  way     how far the trousers lie below (or above) the cloth, measured along its normals in the poses of a ride; it moves to just above them, softly, and the hem runs even
  belt    a front that was tucked in falls softly and stays outside the waist of the trousers

folds() models soft folds on a back that is too smooth, sleeves() brings the cloth of a sleeve close to the arm.
"""
import os
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from rider_a_sdf import *
from rider_a_spec import *
from rider_a_skin import *
from rider_a_mesh import quad_normals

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


def lay(g, X, W, f, tp, stance, sm, near=.0060, up=.055, dn=.060, pull=.018, cover=.020, fall=.020, tuck=.050, pit=(.60, .48, .95), low=True, ribs=(.29, .45), log=print):
    """X, W: cloth at rest and its weights (fine net). Returns both anew."""
    import rider_a_native as NV
    J, E, F, b = g.base(); s = b.s; m = tp.m; M = fk(J, stance); P0 = f.C @ m.V; body = (f.C @ (np.nan_to_num(m.key('kind')) == 0).astype(float)) > .6; a = np.abs(np.arctan2(P0[:, 1], -(P0[:, 0] / s + .012) * s)); z = (P0[:, 2] - b.h[2]) / s; most = neighbours(f.Q, f.n)
    _, _, Wt, _ = g.get('cut'); Dp = g.get('trousers'); Wq = np.asarray(Dp.f.B @ Wt); px = unlbs(Dp.x, Wq, fk(J, Dp.stance)); pv, pw, pt = finished(g, 'Pants'); Y = lbs(X, W, M)
    # ---- relax: where the cloth folds back on itself ----
    n1 = quad_normals(Y, f.Q); ns = unit(sm(n1, 160)); flat = ((sm(n1, 2) * ns).sum(1) < .52) & (z < .20) & (a > .5) & (a < 2.3) & body; w = np.clip(sm(most(flat.astype(float), 5), 25) * 1.6, 0, 1); log('hips: folded back', int(flat.sum()), 'points')
    for _ in range(50): Y = Y + (sm(Y, 8) - Y) * w[:, None]
    # ---- weights of the trousers below ----
    T = lbs(px, Wq, M); i = cKDTree(T).query(Y, k=8)[1]; Wn = sm(Wq[i].mean(1), 80); share = step(.050, -.045, z) * step(2.45, 1.6, a) * np.interp(a, [0, .5, 1.1], [.50, .60, .85]) * body; share = sm(share, 60)[:, None]; W = W * (1 - share) + Wn * share; W = sm(W, 40); W /= W.sum(1, keepdims=True)
    # ---- fall: sideways, in the riding pose ----
    side = np.sign(Y[:, 1]) * step(.02, .08, np.abs(Y[:, 1])); q = fall * s * np.interp(z, *(([.00, .05, .10, .15, .20], [0, 1, 1, .5, 0]) if low else ([.02, .10, .17, .25, .33], [0, .7, 1, .6, 0]))) * step(.55, 1.25, a) * step(2.7, 1.9, a) * body; Y[:, 1] += side * sm(q, 60)
    # ---- tuck: a wide shirt lies no further than this from the ribs, below the arms a little more. Under a protector it has to go in anyway, and between plate and armpit it would be drawn out like rubber; where the strap of a protector runs (pit) it has to lie so close that the strap can press it down ----
    if tuck:
        import rider_a_dress as DR; from rider_a_body import fold
        _, bp = DR.stance(g.R_, J, F, stance); u = body & (z > .06) & (z < .50); d = np.zeros(f.n); d[u] = bp.torso(fold(Y[u].astype(F32))); far = tuck * s * np.interp(z, [.06, .14, .20, .36, .42, .47], [1.6, 1, *pit, 3.0]); q = np.clip(d - far, 0, .09) * step(.06, .12, z) * step(.49, .42, z); log('hips: cloth off the ribs, mm', np.round(np.percentile(d[u & (z > .14) & (z < .36) & (a > .7) & (a < 2)] * 1000, [5, 25, 50, 75, 95, 100])).astype(int))
        for _ in range(3):
            n = np.zeros((f.n, 3)); n[u] = np.stack([bp.torso(fold((Y[u] + h_).astype(F32))) - d[u] for h_ in np.eye(3) * .004], 1) / .004; n = unit(sm(n, 60)); Y = Y - n * (sm(q, 90) * .8)[:, None]; d[u] = bp.torso(fold(Y[u].astype(F32))); q = np.clip(d - far, 0, .09) * step(.06, .12, z) * step(.49, .42, z)
        log('hips: tucked, mm', np.round(np.percentile(d[u & (z > .14) & (z < .36) & (a > .7) & (a < 2)] * 1000, [5, 25, 50, 75, 95, 100])).astype(int))
    # ---- the cloth on the ribs follows the ribs, not the arms: it had up to seven tenths of its weight on the upper arms, so that at rest, where a protector presses it flat, it stood a hand's breadth away from the body and was drawn out like rubber ----
    if ribs:
        ar, tk = [BI[q + x] for q in ('upperArm', 'foreArm', 'hand') for x in 'LR'], [BI[q] for q in ('hips', 'spine1', 'spine2', 'chest')]; k = sm(step(ribs[1], ribs[0], z) * body, 120)[:, None]; W = W.copy(); off = W[:, ar] * k; W[:, ar] -= off; T_ = W[:, tk] + 1e-6 * np.array([0, 0, .3, .7]); W[:, tk] += off.sum(1, keepdims=True) * T_ / T_.sum(1, keepdims=True); log('hips: weight taken from the arms', round(float(off.sum(1).max()), 2))
    X = unlbs(Y, W, M)
    # ---- way ----
    N = unit(sm(quad_normals(X, f.Q), 120)); seat = step(.12, .03, z) * step(2.15, 1.6, a) * body; k_ = seat > .001; way = np.full(len(X), np.inf); TT = np.concatenate([tri(Dp.f.Q), pt + len(px)])
    for n_, p in enumerate(family(stance)):
        Mp = fk(J, p); y = lbs(X[k_], W[k_], Mp); n = unit(lbs_dir(N[k_], W[k_], Mp)); bvh = NV.BVH(np.vstack([lbs(px, Wq, Mp), lbs(pv, pw, Mp)]), TT); h, t, _ = bvh.cast(y + n * up, -n, up + dn); gap = np.where(h >= 0, t - up, np.inf); way[k_] = np.minimum(way[k_], gap); log('hips: pose', n_, 'cloth above the trousers, mm', np.round(np.percentile(gap[np.isfinite(gap)], [1, 10, 50, 90, 99]) * 1000).astype(int))
    ok = np.isfinite(way); g_ = ok * 1.0; v = np.where(ok, np.clip(near - way, -pull, cover), 0); mean = sm(v * g_, 80) / np.maximum(sm(g_, 80), 1e-3); v = np.where(ok, v, mean) * seat; go = sm(most(v, 5), 300)          # + = outwards
    # ---- corners of the trousers that still look out well inside the hem (a pleat at the crease of the hip) ----
    side = float(z[body & (np.abs(a - 1.55) < .12)].min()); top = pv[:, 2] > b.h[2] + (side + .030) * s; more = np.zeros(f.n)
    for p, most_ in ((family(stance)[0], .035), (family(stance)[2], .035), (family(stance)[1], .020)):
        Mp = fk(J, p); y = lbs(X + N * go[:, None], W, Mp); n = unit(lbs_dir(N, W, Mp)); x = lbs(pv[top], pw[top], Mp); on = np.where(body & (z < .16) & (a < 2.4))[0]; e, i = cKDTree(y[on]).query(x, k=5); i = on[i]; out = np.median(((x[:, None] - y[i]) * n[i]).sum(2), 1); q = (out > -.002) & (out < most_) & (e[:, 0] < .045); log('hips: corners outside', int(q.sum()), np.round(np.percentile(out[q], [50, 100]) * 1000, 1) if q.any() else '')
        for k in range(5): np.maximum.at(more, i[q, k], np.minimum(out[q] + .004, most_))
    more = np.maximum(more, .6 * more[cKDTree(P0).query(P0 * [1, -1, 1])[1]]); more = np.maximum(sm(most(more, 12), 170), sm(most(more, 6), 60)) * 1.1; more = sm(more, 20); go = go + more; log('hips: moved further for them, mm', round(float(more.max() * 1000), 1))
    X = X + N * go[:, None]; log('hips: cloth moved, mm', np.round(np.percentile(go[k_], [0, 5, 50, 95, 100]) * 1000, 1))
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
    belly = sm(step(1.35, 1.95, a) * step(.32, .25, z) * body, 60); kb = belly > .004; ZT = np.r_[px[:, 2], pv[:, 2]][TT].min(1)
    for r in range(3 if tuck and tuck < .04 else 0):            # only where the front was tucked in; a race cut lies outside the belt anyway, and its hem would crumple in the lap
        N = unit(sm(quad_normals(X, f.Q), 120)); push = np.zeros(f.n)
        for n_, p in enumerate(family(stance)):
            Mp = fk(J, p); y = lbs(X[kb], W[kb], Mp); n = unit(lbs_dir(N[kb], W[kb], Mp)); bvh = NV.BVH(np.vstack([lbs(px, Wq, Mp), lbs(pv, pw, Mp)]), TT[ZT > b.h[2] + (.05, .05, -.09)[n_] * s]); h, t, _ = bvh.cast(y + n * .05, -n, .10); push[kb] = np.maximum(push[kb], np.where(h >= 0, np.clip(near + .003 - (t - .05), 0, .050), 0))
        log('hips: front above the belt, points inside it', int((push > near + .003).sum()), 'by mm', np.round(np.percentile(push[push > 0] * 1000, [50, 95, 100])).astype(int) if (push > 0).any() else ''); X = X + N * (sm(most(push, 5), 50) * 1.08 * belly)[:, None]
    # ---- once more: what turned over while it moved (the edge of the front beside the thigh) ----
    Y = lbs(X, W, M)
    for r in range(3):
        n1 = quad_normals(Y, f.Q); ns = unit(sm(n1, 160)); flat = ((sm(n1, 2) * ns).sum(1) < (.30, .30, .15)[r]) & (z < (.24, .50)[bool(tuck)]) & (a > .5) & (a < 2.9) & body; log('hips: turned over', int(flat.sum()), 'points', int((flat & (z > .24)).sum()), 'at the arms', 'at', np.round([z[flat].min(), z[flat].max(), a[flat].min(), a[flat].max()], 2) if flat.any() else '')
        if not flat.any(): break
        w = np.clip(sm(most(flat.astype(float), 4), 20) * 1.6, 0, 1)
        for _ in range(40): Y = Y + (sm(Y, 8) - Y) * w[:, None]
    # ---- no thorn: a tip that stands higher over the cloth around it than a soft fold does goes back ----
    on = step(-.16, -.12, z) * step(.26, .20, z) * step(.6, .9, a) * body
    for r in range(8):
        n = unit(sm(quad_normals(Y, f.Q), 30)); o = np.clip(((Y - sm(Y, 24)) * n).sum(1) - .0026, 0, .03) * on
        if r == 0: log('hips: tips, mm', np.round(np.percentile(o[on > .5] * 1000, [90, 99, 100]), 1))
        Y = Y - n * sm(o, 4)[:, None]
    log('hips: tips now, mm', np.round(np.percentile(o[on > .5] * 1000, [90, 99, 100]), 1)); X = unlbs(Y, W, M); return X, W


# ---- modelled folds: where a race cut lies too smooth on a bent back ---------------------------------------------------------------
# way over the cut: (angle from the spine, height over the hip joints in units of s) in three to four points; height in mm, half width in mm. BACK: from the armpits to the spine and across the small of the back; TAIL: below a protector
BACK = [([(1.42, .352), (1.00, .326), (.55, .292), (.18, .250)], 6.0, 15), ([(1.50, .318), (1.12, .276), (.74, .226), (.42, .182)], 6.6, 17), ([(1.62, .276), (1.34, .222), (1.02, .160), (.80, .112)], 5.6, 18), ([(.24, .438), (.46, .402), (.86, .386), (1.20, .384)], 3.4, 13), ([(1.80, .238), (1.58, .160), (1.40, .080), (1.30, .012)], 5.0, 17)]
SMALL = [([(-.95, .176), (-.40, .150), (.18, .142), (.60, .160)], 3.4, 12), ([(-.30, .114), (.20, .098), (.66, .106), (1.10, .136)], 3.4, 12), ([(-1.15, .092), (-.74, .072), (-.30, .062), (.10, .066)], 3.0, 13), ([(.30, .046), (.70, .040), (1.08, .058), (1.38, .092)], 3.6, 13)]
TAIL = [([(1.36, .160), (1.12, .096), (.92, .030), (.84, -.030)], 4.2, 15), ([(1.02, .172), (.80, .110), (.66, .050), (.60, .000)], 3.0, 14)]


def folds(X, W, f, tp, b, M, sm, seed, back=1.0, small=1.0, tail=1.0, log=print):
    """Soft folds along BACK, SMALL and TAIL, in the riding pose: a rounded ridge with a shallow valley on both sides, no two alike. Returns X anew."""
    s = b.s; m = tp.m; P0 = f.C @ m.V; body = (f.C @ (np.nan_to_num(m.key('kind')) == 0).astype(float)) > .6; a = np.arctan2(P0[:, 1], -(P0[:, 0] / s + .012) * s); z = (P0[:, 2] - b.h[2]) / s; R = np.interp(z, [-.12, 0, .12, .25, .38, .45], [.165, .160, .130, .140, .150, .120]) * s; g = np.random.default_rng(seed); h = np.zeros(f.n); from rider_a_kit2 import noise2
    wob = .0042 * noise2(a * R, z, .075) + .0014 * noise2(a * R + .3, z, .030); many = [(p, A * back, w, sd) for p, A, w in BACK for sd in (1, -1)] + [(p, A * small, w, 1) for p, A, w in SMALL] + [(p, A * tail, w, sd) for p, A, w in TAIL for sd in (1, -1)]
    for p, A, w, sd in many:
        if A <= 0: continue
        q = np.array(p, float); q[:, 0] = q[:, 0] * sd + g.normal(0, .05, len(q)); q[:, 1] += g.normal(0, .006, len(q)); A = A * g.uniform(.72, 1.15) * 1e-3; w = w * g.uniform(.85, 1.2) * 1e-3 * s
        t = np.linspace(0, 1, 40); c = np.stack([np.interp(t, np.linspace(0, 1, len(q)), q[:, k]) for k in (0, 1)], 1)
        for _ in range(12): c[1:-1] = .5 * c[1:-1] + .25 * (c[2:] + c[:-2])
        near = body & (np.abs(a - c[:, 0].mean()) < np.ptp(c[:, 0]) / 2 + .7) & (z > c[:, 1].min() - .07) & (z < c[:, 1].max() + .07); i = np.where(near)[0]; u = np.stack([a[i] * R[i], z[i] * s], 1); k_ = np.interp(c[:, 1], [-.12, 0, .12, .25, .38, .45], [.165, .160, .130, .140, .150, .120]) * s; C = np.stack([c[:, 0] * k_, c[:, 1] * s], 1); S0, S1 = C[:-1], C[1:]; d_ = S1 - S0; L = (d_ ** 2).sum(1)
        v = u[:, None] - S0; e = np.clip((v * d_).sum(2) / L, 0, 1); o = v - e[..., None] * d_; r = np.linalg.norm(o, axis=2); j = r.argmin(1); r = r[np.arange(len(i)), j]; sg = np.sign(d_[j, 0] * o[np.arange(len(i)), j, 1] - d_[j, 1] * o[np.arange(len(i)), j, 0]); way = (j + e[np.arange(len(i)), j]) / len(S0); x = (r * sg + wob[i]) / w; along = step(0, .30, way) * step(1, .55, way) * (1 + .12 * np.sin(9 * way + sd))
        h[i] += A * along * (np.exp(-np.where(x > 0, x / 1.25, x / .85) ** 2) - .34 * np.exp(-((np.abs(x) - 1.9) / .75) ** 2))
    h *= step(-.125, -.085, z); h = sm(h, 3); Y = lbs(X, W, M); N = unit(sm(quad_normals(Y, f.Q), 40)); log('folds modelled, mm', np.round(np.percentile(h[body] * 1000, [0, 5, 95, 100]), 1)); return unlbs(Y + N * h[:, None], W, M)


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
