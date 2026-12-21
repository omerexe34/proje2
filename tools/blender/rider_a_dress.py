"""Rider generator A, part 9b: puts the clothes on. Trousers first, then the top over them, both simulated part of the way into
the riding stance (K) and taken back to the rest pose; then hidden layers are tucked in so that nothing pokes through."""
import numpy as np
from scipy.spatial import cKDTree
from rider_a_sdf import *
from rider_a_body import Body, fold
from rider_a_skin import *
from rider_a_garment import leg_s, arm_s
from rider_a_cloth import Drape
from rider_a_mesh import quad_normals

K = .50
SOLVE = dict(g=(0, 0, -2), dt=1 / 1500, damp=.03, stretch=2e-7, shear=2e-6, bend=5e-6)


def stance(r, J, F, k=K):
    M = fk(J, ATTACK, k); Jp, Fp = posed(J, F, M); return M, Body(r, Jp, Fp, M, J)


def dist(J, a, b): return float(np.linalg.norm(J[a] - J[b]))


def trousers(b, bp, tr, W, M, log=print):
    s, J, m, o = b.s, b.J, tr.m, tr.o
    def coll(P):
        P = fold(P); d = smin(bp.torso(P), bp.legs(P), .035 * s); return smin(d, bp.kneepad(P, o['kneepad']), .02) if o.get('kneepad') else d
    V0 = m.V; X0 = lbs(V0, W, M); gr = grid(coll, X0.min(0) - .05, X0.max(0) + .05, .006); kind = m.key('kind'); sl = leg_s(b, V0); ax = np.where(kind == 1, sl, b.h[2] - V0[:, 2]); L1, L = dist(J, 'shinL', 'thighL'), tr.cuff_s
    e = o['ease'] / .045; xs = np.array([-.1, 0, .12, .25, L1 - .1, L1, L1 + .12, 10]); al = np.interp(ax, xs, 1 + e * np.array([0, .005, .02, .02, .03, .035, .03, .045])); ac = np.interp(ax, xs, 1 + e * np.array([0, 0, .015, 0, 0, 0, 0, 0]))
    if o.get('cuff'): ac = ac * (np.interp(ax - L, [-o['cuff'] * 2, -o['cuff'] * .8, 0], [1, .96, .92]) if o['leg'] >= 1 else 1)
    pin = np.where(kind == 0, 140.0 * step(.02, -.05, ax), 0); pin[tr.waistloop] = np.inf
    for c in (tr.cuffloop, m.mir[tr.cuffloop]): pin[c] = 300 if o['leg'] >= 1 else 0
    D = Drape(m, V0, ax, al, ac, pin, gr, thick=.002, levels=2, noise=.003, target=X0, seed=b.r.seed)
    for n, l in ((600, 0), (600, 0), (600, 0), (500, 1), (500, 1)): D.run(n, l, **SOLVE); log('trousers', l, round(D.speed, 3))
    return D


def surface(X, Q, near=.03):
    """Signed distance to a sampled cloth surface (positive outside), good close to it."""
    Nn = quad_normals(X, Q); kd = cKDTree(X)
    def f(P):
        d, i = kd.query(P, k=4); w = 1 / (d + 1e-4) ** 2; w /= w.sum(1, keepdims=True); q = np.einsum('nk,nk->n', w, np.einsum('nkj,nkj->nk', P[:, None] - X[i], Nn[i])); return np.where(d[:, 0] < near, q, np.sign(q) * d[:, 0]).astype(F32)
    return f


def top(b, bp, tp, W, M, Dp, log=print):
    s, J, m, o = b.s, b.J, tp.m, tp.o; ft = surface(Dp.x, Dp.f.Q); zt = Dp.x[:, 2].max()
    def coll(P):
        P0 = P; P = fold(P); d = smin(smin(bp.torso(P), bp.arms(P), .035 * s), bp.legs(P), .035 * s); d = smin(d, bp.spinepad(P), .02) if o.get('spinepad', 1) else d
        n = (P0[:, 2] < zt + .03) & (d < .06); q = np.full(len(P), 1.0, F32)
        if n.any(): q[n] = ft(P0[n]) - .0030
        return smin(d, q, .008)
    V0 = m.V; X0 = lbs(V0, W, M); gr = grid(coll, X0.min(0) - .05, X0.max(0) + .05, .006); kind = m.key('kind'); sl = arm_s(b, V0); ax = np.where(kind == 1, sl, 1.6 - V0[:, 2]); L1, L = dist(J, 'foreArmL', 'upperArmL'), tp.cuff_s; e = o['ease'] / .055
    al = np.where(kind == 1, np.interp(sl, [0, .1, L1 - .08, L1, L1 + .10, 10], 1 + e * np.array([.01, .02, .02, .03, .04, .05])), 1 + .01 * e); ac = np.ones(len(V0))
    if o.get('cuff'): ac = np.where(kind == 1, np.interp(sl - L, [-o['cuff'] * 1.6, -o['cuff'] * .8, 0], [1, .95, .91]), 1)
    pin = np.zeros(len(V0)); pin[tp.collar] = np.inf
    for c in (tp.cuffloop, m.mir[tp.cuffloop]): pin[c] = 300 if o['sleeve'] >= 1 else 0
    D = Drape(m, V0, ax, al, ac, pin, gr, thick=.002, levels=2, noise=.003, target=X0, seed=b.r.seed + 1)
    for n, l in ((600, 0), (600, 0), (600, 0), (400, 1), (400, 1), (400, 1)): D.run(n, l, **SOLVE); log('top', l, round(D.speed, 3))
    return D


def nrm_rows(v): return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
def border(Q, n):
    E = np.sort(np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1); U, c = np.unique(E, axis=0, return_counts=True); b = np.zeros(n, bool); b[U[c == 1].ravel()] = True; return b


def tuck(X, W, Y, QY, WY, J, gap=.006, cover=.05, poses=RANGE, scales=(0, .5, 1.0), it=2):
    """Pushes the hidden vertices X (rest pose) of an inner layer under the outer layer Y in every pose of the range. Returns the new X."""
    X = X.copy(); bd = np.concatenate([border(QY, len(Y)), np.zeros(len(QY), bool)])
    for _ in range(it):
        for sc in scales:
            for p in poses if sc else poses[:1]:
                M = fk(J, p, sc); x, y = lbs(X, W, M), lbs(Y, WY, M); n = quad_normals(y, QY); n = np.vstack([n, nrm_rows(n[QY].mean(1))]); y = np.vstack([y, y[QY].mean(1)]); d, i = cKDTree(y).query(x, k=3)
                w = 1 / (d + 1e-3) ** 2; w /= w.sum(1, keepdims=True); q = np.einsum('nk,nkj,nkj->n', w, x[:, None] - y[i], n[i]); N = nrm_rows(np.einsum('nk,nkj->nj', w, n[i])); ok = (d[:, 0] < cover) & ~bd[i[:, 0]] & (q > -gap)
                x[ok] -= N[ok] * np.minimum(q[ok] + gap, .03)[:, None]; X[ok] = unlbs(x[ok], W[ok], M)
    return X
