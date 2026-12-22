"""Spectators, part 2: clothes. A garment is cut around the body in its rest pose (a shell of the distance field with real openings), then the
person moves into the pose and the cloth solver of the riders lets it fall: folds at shoulders, elbows, knees and hems come out by themselves."""
import math
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import kit_crowd_body as K
from kit_crowd_body import BI, BONES, F32, V, Flesh, Sweep, ev, grad, grid, lbs, mesh, nrm, plane, smax, smin, step, vnormals
import rider_a_native as N
from rider_a_skin import arm_w, spine_w


# ---------------------------------------------------------------------------------------------------- triangle meshes
def edges(T): return np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)


def compact(V_, T, *A): u, inv = np.unique(T, return_inverse=True); return (V_[u], inv.reshape(-1, 3), *[a[u] for a in A])


def rim(T):
    """Edges with one triangle, in the direction of that triangle."""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); _, i, c = np.unique(np.sort(E, 1), axis=0, return_index=True, return_counts=True); return E[i[c == 1]]


def clip(V_, T, phi, snap=.30):
    """Keeps the part with phi(P) < 0; points close to the cut move onto it, so that no slivers appear."""
    d = ev(phi, V_); L = np.median(np.linalg.norm(V_[T[:, 0]] - V_[T[:, 1]], axis=1)); k = np.abs(d) < snap * L
    if k.any(): g = grad(phi, V_[k], 1e-3); V_ = V_.copy(); V_[k] -= (d[k] / np.maximum((g * g).sum(1), .1))[:, None] * g; d[k] = 0
    s = np.sign(np.where(np.abs(d) < 1e-9, 0, d)); st = s[T]; keep = T[(st <= 0).all(1) & (st < 0).any(1)]; mixed = T[(st > 0).any(1) & (st < 0).any(1)]; new = {}; P = [V_]; n = len(V_); out = []

    def cutp(a, b):
        nonlocal n
        q = (a, b) if a < b else (b, a)
        if q not in new: t = d[q[0]] / (d[q[0]] - d[q[1]]); P.append((V_[q[0]] * (1 - t) + V_[q[1]] * t)[None]); new[q] = n; n += 1
        return new[q]
    for t in mixed:
        poly = []
        for i in range(3):
            a, b = int(t[i]), int(t[(i + 1) % 3])
            if s[a] <= 0: poly.append(a)
            if s[a] * s[b] < 0: poly.append(cutp(a, b))
        for i in range(1, len(poly) - 1): out.append((poly[0], poly[i], poly[i + 1]))
    return compact(np.concatenate(P), np.concatenate([keep, np.array(out, int).reshape(-1, 3)]))


def adjacency(T, n): E = edges(T); A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)).tocsr(); A = A + A.T; return sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def even(V_, T, f, it=12):
    """Spreads the points evenly over the surface f = 0; those of an edge slide along it."""
    n = len(V_); A = adjacency(T, n); R = rim(T); bd = np.unique(R); B = sparse.coo_matrix((np.ones(2 * len(R)), (np.r_[R[:, 0], R[:, 1]], np.r_[R[:, 1], R[:, 0]])), (n, n)).tocsr(); B = sparse.diags(1 / np.maximum(np.asarray(B.sum(1)).ravel(), 1)) @ B; inn = np.ones(n, bool); inn[bd] = False
    for i in range(it):
        L = A @ V_ - V_; Nn = vnormals(V_, T); L -= Nn * (L * Nn).sum(1)[:, None]; L[bd] = .6 * (B @ V_ - V_)[bd]; V_ = V_ + .5 * L
        if i % 3 == 2: d = ev(f, V_[inn]); g = grad(f, V_[inn], 2e-3); V_[inn] -= (np.clip(d / np.maximum((g * g).sum(1), .2), -.02, .02))[:, None] * g
    return V_


def subdivide(V_, T, *A):
    """One step of Loop subdivision; attributes A are interpolated linearly."""
    n = len(V_); E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); opp = np.concatenate([T[:, 2], T[:, 0], T[:, 1]]); U, inv, c = np.unique(np.sort(E, 1), axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(-1); m = len(U); O = np.zeros((m, 3)); np.add.at(O, inv, V_[opp]); mid = (V_[U[:, 0]] + V_[U[:, 1]]) / 2; ok = c == 2; M = mid.copy(); M[ok] = mid[ok] * .75 + O[ok] / 8
    W = adjacency(T, n); val = np.bincount(U.ravel(), minlength=n); bt = np.where(val == 3, 3 / 16, 3 / (8 * np.maximum(val, 1))) * val; P = V_ * (1 - bt)[:, None] + (W @ V_) * bt[:, None]; be = U[c == 1]; bs = np.zeros((n, 3)); np.add.at(bs, be[:, 0], V_[be[:, 1]]); np.add.at(bs, be[:, 1], V_[be[:, 0]]); bv = np.unique(be); P[bv] = V_[bv] * .75 + bs[bv] / 8
    a, b, d = (n + inv[:len(T)], n + inv[len(T):2 * len(T)], n + inv[2 * len(T):]); T2 = np.concatenate([np.stack([T[:, 0], a, d], 1), np.stack([T[:, 1], b, a], 1), np.stack([T[:, 2], d, b], 1), np.stack([a, b, d], 1)]); return (np.concatenate([P, M]), T2, *[np.concatenate([q, (q[U[:, 0]] + q[U[:, 1]]) / 2]) for q in A])


def hem(V_, T, *A, depth=.014, thick=.0045):
    """Turns the open edges inwards, so that cloth has thickness where one can see its end."""
    R = rim(T); Nn = vnormals(V_, T); n = len(V_); bd = np.unique(R); id_ = np.full(n, -1); id_[bd] = np.arange(len(bd)); t = np.zeros((n, 3)); np.add.at(t, R[:, 0], V_[R[:, 1]] - V_[R[:, 0]]); np.add.at(t, R[:, 1], V_[R[:, 1]] - V_[R[:, 0]]); t = t[bd]; t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12; into = np.cross(Nn[bd], t); a = V_[bd] - Nn[bd] * thick; b = a + into * depth - Nn[bd] * .001; P = np.concatenate([V_, a, b]); i, j = R[:, 0], R[:, 1]; i1, j1, i2, j2 = n + id_[i], n + id_[j], n + len(bd) + id_[i], n + len(bd) + id_[j]
    T2 = np.concatenate([T, np.stack([j, i, i1], 1), np.stack([j, i1, j1], 1), np.stack([j1, i1, i2], 1), np.stack([j1, i2, j2], 1)]); return (P, T2, *[np.concatenate([q, q[bd], q[bd]]) for q in A])


def layer(V_, T, reach=.05):
    """Distance to an open cloth, usable within `reach` in front of and behind it (for the clothes above it)."""
    tr = cKDTree(V_); Nn = vnormals(V_, T)
    def f(P): d, i = tr.query(P, distance_upper_bound=reach); ok = np.isfinite(d); o = np.full(len(P), reach, F32); j = i[ok]; q = P[ok] - V_[j]; s = (q * Nn[j]).sum(1); o[ok] = np.where(s > 0, np.where(s > .5 * d[ok], s, d[ok]), np.maximum(s, -.03)); return o
    return f


# ---------------------------------------------------------------------------------------------------- cutting patterns
class Pattern:
    """V, T in the rest pose; W skinning weights; s: arc length along the limb (0 on the trunk); on: 1 on sleeves and legs; axial: direction of the thread
    on limbs. field: distance field of the shell."""


def _shift(W, a, b, k): c = W[:, BI[a]] * k; W[:, BI[a]] -= c; W[:, BI[b]] += c


def top(fig, ease=.03, hem_=-.06, cuff=1.94, sleeve=((0, .075), (1, .062), (2, .045)), body=(), neck=(.535, .22), h=.013, open_=None, no_sleeves=False, scoop=0.0, lower=None):
    """Everything worn above the waist. ease: air over the body; hem_: height of the lower edge over the hip joints (reference size); cuff: end of the
    sleeve (0 shoulder, 1 elbow, 2 wrist); sleeve: (position, least radius); body: (height, front, back, side) least radii that keep the garment from
    hugging the waist; neck: (height of the neck hole, forward tilt); open_: function (height) → half width of the front opening."""
    fl = Flesh(fig); s = fig.s; J0 = fig.J0; hz = J0['hips'][2]; R = fl.rows.copy(); z = fl.table[:, 0]; up = step(.44, .52, z)
    e = ease * s * (1 - .72 * up); R[:, :4] += e[:, None]
    if body: B = np.array(body); [R.__setitem__((slice(None), c), np.where(z < .46, np.maximum(R[:, c], np.interp(z, B[:, 0], B[:, k]) * s), R[:, c])) for c, k in ((0, 1), (1, 2), (2, 3), (3, 3))]
    ax, rows = fl.axis, R
    if hem_ < -.09: ex = np.arange(-.12, hem_ - .05, -.05)[::-1]; B = np.array(body); w = np.stack([np.interp(ex, B[:, 0], B[:, k]) * s for k in (1, 2, 3, 3)], 1); k0 = z > -.07; ax = np.concatenate([np.stack([0 * ex - .006 * s, 0 * ex, hz + ex * s], 1), ax[k0]]); rows = np.concatenate([np.column_stack([w, np.full(len(ex), 2.4)]), rows[k0]])
    trunk = Sweep(ax, V(1, 0, 0), rows, 90); sl = {}
    for S in 'LR':
        q = fl.side[S]; A = q.arm_rows; t = np.array([-.10, .12, .35, .58, .80, 1.0, 1.18, 1.38, 1.65, 1.88, 2.0, 2.10]); w = np.interp(t, [a for a, _ in sleeve], [b for _, b in sleeve]) * s; r = np.maximum(A[:, 3:] + ease * .45 * s, w[:, None]); sl[S] = Sweep(A[:, :3], q.arm_front, r, 60)
    arms = lambda P, S: sl[S](fl.side[S].m(P)); shoulder = lambda P, S: fl.side[S].shoulder(fl.side[S].m(P)) - ease * .5 * s
    def f(P):
        d = smin(trunk(P), fl.torso(P) - ease * .55 * s * (1 - .6 * step(hz + .46 * s, hz + .53 * s, P[:, 2])), .02)
        for S in 'LR': d = smin(d, shoulder(P, S), .05 * s); d = d if no_sleeves else smin(d, arms(P, S), .05 * s)
        return d
    lo, hi = J0['hips'] + V(-.36, -.80, hem_ - .10) * s, J0['hips'] + V(.36, .80, .70) * s
    if no_sleeves: lo[1], hi[1] = -.34 * s, .34 * s
    V_, T = mesh(f, lo, hi, h); V_, T = K.components(V_, T); la = fig.l['ua']; lf = fig.l['fa']; end = la * min(cuff, 1) + lf * max(0, cuff - 1)
    V_, T = clip(V_, T, lambda P: hz + (hem_ + (scoop * .5 * (1 - np.cos(np.arctan2(P[:, 1], P[:, 0]) * 2)) if scoop else 0)) * s - P[:, 2])
    nc = V(-.004, 0, neck[0]) * s + V(0, 0, hz); na, nb_ = (neck[2:4] if len(neck) > 2 else (.080, .076)); g_ = max(1, fig.r.neck); na, nb_ = na * g_, nb_ * g_; V_, T = clip(V_, T, lambda P: np.minimum(plane(P, nc, V(neck[1], 0, 1)), np.where(P[:, 2] > hz + .40 * s, (1 + 5 * np.clip(P[:, 2] / s - nc[2] / s, 0, .06) - np.hypot((P[:, 0] + .008 * s - .30 * (P[:, 2] - hz - .50 * s)) / na / s, P[:, 1] / nb_ / s)) * nb_ * s, -1.0)))
    for S in 'LR':
        q = fl.side[S]
        if no_sleeves: sh = J0['upperArm' + S]; m = q.f[1]; V_, T = clip(V_, T, lambda P: np.where(P[:, 2] > sh[2] - .16 * s, plane(P, sh + V(0, -.012 * m, 0) * s, V(0, m, .10)), -1.0))
        else:
            a, w_ = fl.J0['foreArm' + S], fl.J0['hand' + S]; u = nrm(w_ - a) if cuff > 1 else nrm(a - J0['upperArm' + S]); c = a + u * (cuff - 1) * (lf if cuff > 1 else la); m = q.f[1]; V_, T = clip(V_, T, lambda P: np.where((P[:, 1] * m > (J0['upperArm' + S][1] * m + .02 * s)) & (sl[S](q.m(P)) < .05), plane(P, c, u), -1.0))
    if open_ is not None: V_, T = clip(V_, T, lambda P: np.where((P[:, 0] > 0) & (np.abs(P[:, 1]) < .25 * s), open_((P[:, 2] - hz) / s) * s - np.abs(P[:, 1]), -1.0))
    V_, T = K.components(V_, T); V_ = even(V_, T, f); p = Pattern(); p.V, p.T, p.field, p.fig = V_, T, f, fig; n = len(V_); p.kind = 'top'; sa, on = np.zeros(n), np.zeros(n)
    for S in 'LR':
        q = fl.side[S]; d, s_, *_ = q.arm.local(q.m(V_)); own = V_[:, 1] * q.f[1] > 0; tr_ = fl.trunk(V_); sa = np.where(own, s_ + q.arm.s[0] - .10 * la, sa); on = np.where(own, step(-.02, .03, tr_ - d) * step(-.02, .05, s_ - .06), on)
    p.s, p.on = sa, on if not no_sleeves else on * 0; W = spine_w(V_[:, 2], J0, np.zeros((n, len(BONES)))); p.W = arm_w(V_, J0, W, sa, p.on); nk = step(hz + .50 * s, hz + .57 * s, V_[:, 2]) * (1 - p.on); c_ = p.W[:, BI['chest']] * nk; p.W[:, BI['neck']] += c_; p.W[:, BI['chest']] -= c_
    rn = np.hypot(V_[:, 0] + .01 * s, V_[:, 1]) / s; near = step(.17, .08, rn) * step(hz + .40 * s, hz + .47 * s, V_[:, 2]); [_shift(p.W, b, 'chest', near) for b in ('clavL', 'clavR', 'upperArmL', 'upperArmR')]
    p.hz = hz; return p


def legs_field(fig, ease, leg, rise, J=None, M=None):
    """Distance field of trousers around the body in any pose."""
    fl = Flesh(fig, J, M); s = fig.s; R = fl.rows.copy(); z = fl.table[:, 0]; R[:, :4] += (ease * s * np.where(z > .03, .55, 1))[:, None]; k = z < .30; trunk = Sweep(fl.axis[k], fl.front[k], R[k], 40); L = {}
    for S in 'LR':
        q = fl.side[S]; A = q.leg_rows; t = np.array([.02, .16, .34, .55, .76, .92, 1.0, 1.10, 1.26, 1.42, 1.62, 1.82, 1.96, 2.08]); w = np.interp(t, [a for a, _ in leg], [b for _, b in leg]) * s; r = np.maximum(A[:, 3:] + ease * .5 * s, w[:, None]); L[S] = Sweep(A[:, :3], q.leg_front, r[:, [0, 1, 3, 2]] if q.swap else r, 60)
    def f(P):
        d = trunk(P)
        for S in 'LR': d = smin(d, L[S](fl.side[S].m(P)), .035 * s)
        return d
    return f, fl


def trousers(fig, ease=.018, leg=((0, .09), (.55, .085), (1, .078), (2, .085)), cuff=2.03, waist=.135, h=.013):
    """cuff: 2 = ankle joint; waist: height of the waistband over the hip joints."""
    s, J0 = fig.s, fig.J0; f, fl = legs_field(fig, ease, leg, waist); hz = J0['hips'][2]; lo, hi = V(-.28, -.42, -.02), V(.28, .42, hz + (waist + .06) * s); V_, T = mesh(f, lo, hi, h); V_, T = K.components(V_, T); V_, T = clip(V_, T, lambda P: plane(P, V(0, 0, hz + waist * s), V(.06, 0, 1))); cz = {}
    for S in 'LR': a, b, m = J0['shin' + S], J0['foot' + S], fl.side[S].f[1]; u = nrm(b - a); c = a + u * (cuff - 1) * fig.l['sh']; V_, T = clip(V_, T, lambda P: np.where((P[:, 1] * m > 0) & (P[:, 2] < hz - .2 * s), plane(P, c, u), -1.0))
    V_, T = K.components(V_, T); V_ = even(V_, T, f); p = Pattern(); p.V, p.T, p.field, p.fig = V_, T, f, fig; n = len(V_); p.kind = 'legs'; sa = np.zeros(n)
    for S in 'LR': q = fl.side[S]; _, s_, *_ = q.leg.local(q.m(V_)); own = V_[:, 1] * q.f[1] > 0; sa = np.where(own, s_, sa)
    p.s = sa; p.on = step(.0, .10, hz - .06 * s - V_[:, 2]); W = spine_w(V_[:, 2], J0, np.zeros((n, len(BONES))))
    for S, m in (('L', 1), ('R', -1)):
        w = step(-.02, .10, hz - V_[:, 2]) * step(-.03, .04, V_[:, 1] * m); k = step(-.06, .06, sa - fig.l['th']); h_ = W[:, BI['hips']].copy(); own = V_[:, 1] * m > 0; W[:, BI['thigh' + S]] = h_ * w * np.where(own, 1 - k, 1); W[:, BI['shin' + S]] = np.where(own, h_ * w * k, 0); W[:, BI['hips']] = h_ * (1 - w)
    p.W = W; p.hz = hz; return p


def skirt(fig, length=-.62, waist=.13, ease=.012, flare=((.13, .105), (0, .17), (-.3, .205), (-.66, .235)), depth=.74, h=.014):
    """A long wide skirt. flare: (height, half width)."""
    s, J0 = fig.s, fig.J0; fl = Flesh(fig); hz = J0['hips'][2]; z = np.array([.20, .13, .06, 0, -.08, -.2, -.35, -.5, -.66, -.8]); F = np.array(sorted(flare)); w = np.interp(z, F[:, 0], F[:, 1]) * s; tb = fl.table; o = lambda c: np.interp(z, tb[:, 0], tb[:, c]) + ease * s; ws = np.maximum(w, np.where(z > -.06, o(4), 0)); fr, bk = np.maximum(w * depth, np.where(z > -.06, o(2), 0)), np.maximum(w * depth, np.where(z > -.06, o(3), 0)); sw = Sweep(np.stack([-.004 * s + 0 * z, 0 * z, hz + z * s], 1)[::-1], V(1, 0, 0), np.stack([fr, bk, ws, ws, 0 * z + 2.2], 1)[::-1], 60)
    f = lambda P: sw(P); V_, T = mesh(f, V(-.34, -.42, hz + (length - .06) * s), V(.34, .42, hz + (waist + .05) * s), h); V_, T = K.components(V_, T); V_, T = clip(V_, T, lambda P: P[:, 2] - hz - waist * s); V_, T = clip(V_, T, lambda P: hz + length * s - P[:, 2]); V_, T = K.components(V_, T); V_ = even(V_, T, f); p = Pattern(); p.V, p.T, p.field, p.fig = V_, T, f, fig; n = len(V_); p.kind = 'skirt'; p.s = hz - V_[:, 2]; p.on = np.zeros(n); W = spine_w(V_[:, 2], J0, np.zeros((n, len(BONES)))); h_ = W[:, BI['hips']].copy(); w = step(.02, .45, hz - V_[:, 2]) * .8; y = V_[:, 1] / (.16 * s)
    l = .5 + .5 * np.clip(y, -1, 1); W[:, BI['thighL']] = h_ * w * l; W[:, BI['thighR']] = h_ * w * (1 - l); W[:, BI['hips']] = h_ * (1 - w); p.W = W; p.hz = hz; return p


# ---------------------------------------------------------------------------------------------------- draping
def links(T):
    """Edges, and pairs of points across every edge."""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); O = np.concatenate([T[:, 2], T[:, 0], T[:, 1]]); K_ = np.sort(E, 1); o = np.lexsort((K_[:, 1], K_[:, 0])); K_, O = K_[o], O[o]; same = np.all(K_[1:] == K_[:-1], 1); i = np.nonzero(same)[0]; return K_[np.r_[True, ~same]], np.stack([O[i], K_[i, 0], O[i + 1], K_[i, 1]], 1)


def _outside(f, X, d, it=4):
    """Moves points that lie inside the body to its surface."""
    X = X.copy(); i = np.arange(len(X))
    for _ in range(it):
        q = ev(f, X[i]) - d; i, q = i[q < 0], q[q < 0]
        if not len(i): break
        g = grad(f, X[i], 2e-3); X[i] -= g * (q / np.maximum((g * g).sum(1), .3))[:, None]
    return X


def pin_neck(k=1800, r=.135, low=.45):
    """Collars stay at the neck."""
    return lambda p: k * step(p.hz + low * p.fig.s, p.hz + (low + .05) * p.fig.s, p.V[:, 2]) * (np.hypot(p.V[:, 0] + .01, p.V[:, 1]) < r * p.fig.s)


def pin_cuff(k=450, w=.05):
    """Elastic cuffs hold the sleeves of raised arms."""
    def f(p): on = p.on > .5; e = p.s[on].max(); return k * step(e - w, e - w * .4, p.s) * on
    return f


def pin_waist(k=4000, z=(.07, .11)): return lambda p: k * step(p.hz + z[0] * p.fig.s, p.hz + z[1] * p.fig.s, p.V[:, 2])


def drape(p, extra=(), long=1.05, around=1.02, pins=None, steps=7, each=140, settle=700, bend=5e-6, soft=1.2e-5, thick=.004, mu=.35, seed=1, h=.012, gravity=9.81, noise=.003, damp=.012, extra_fn=None, pressure=0.0, log=False):
    """Moves the pattern with the person from the rest pose into the pose and lets it settle. extra: distance fields of clothes below (in the final pose).
    long / around: extra cloth along and around limbs (numbers or functions of the pattern). pins: per-point spring (1/s²) towards the body."""
    fig = p.fig; X0 = p.V; n = len(X0); E, Bn = links(p.T); fv = lambda a: np.broadcast_to(a(p) if callable(a) else a, n); lo_, ar_ = fv(long), fv(around); ax = p.s if p.kind != 'skirt' else -X0[:, 2]; z = X0[:, 2]
    def rest(a, b): d = X0[a] - X0[b]; L = np.linalg.norm(d, axis=1); on = .5 * (p.on[a] + p.on[b]); c = np.clip(np.abs(np.where(on > .5, ax[a] - ax[b], z[a] - z[b])) / (L + 1e-9), 0, 1) ** 2; return L * (.5 * (lo_[a] + lo_[b]) * c + .5 * (ar_[a] + ar_[b]) * (1 - c))
    A1 = (abs(adjacency(p.T, n)) > 0).astype(np.int32); A2 = A1 @ A1; far = sparse.triu((A2 @ A1).astype(bool).astype(int) - (A2 + A1 + sparse.identity(n)).astype(bool).astype(int) > 0).tocoo(); k = np.random.default_rng(5).random(len(far.row)) < .5; Fr = np.stack([far.row[k], far.col[k]], 1)   # pairs three edges apart keep the cloth from crumpling
    ij = np.concatenate([E, Bn[:, [0, 2]], Fr]); L = np.concatenate([rest(E[:, 0], E[:, 1]), rest(Bn[:, 0], Bn[:, 2]), rest(Fr[:, 0], Fr[:, 1])]); al = np.r_[np.full(len(E), 1e-7), np.full(len(Bn), 4e-6), np.full(len(Fr), 1e-3)]; alc = np.r_[np.full(len(E), soft), np.full(len(Bn), bend), np.full(len(Fr), bend * 6)]; o = np.random.default_rng(3).permutation(len(ij)); ij, L, al, alc = ij[o], L[o], al[o], alc[o]
    pk = np.zeros(n) if pins is None else pins(p); rng = np.random.default_rng(seed); A = adjacency(p.T, n); nz = rng.normal(size=(n, 3))
    for _ in range(5): nz = A @ nz
    x = X0 + nz / nz.std() * noise; Wo = p.W / np.maximum(p.W.sum(1, keepdims=True), 1e-9); M0 = {b: np.eye(4) for b in BONES}; e = np.median(np.linalg.norm(X0[E[:, 0]] - X0[E[:, 1]], axis=1)); v = np.zeros((n, 3), F32)
    from rider_a_skin import unlbs
    for i in range(steps + 1):
        t = 1 - (1 - i / steps) ** 1.3; J, M = fig.at(t); tgt = lbs(X0, Wo, M); x = tgt + (lbs(unlbs(x, Wo, M0), Wo, M) - tgt); M0 = M; last = i == steps; fl = Flesh(fig, J, M); full = (fl.full if p.kind != 'legs' else fl.lower); fs = [full] + ([extra_fn(J, M)] if extra_fn else []) + (list(extra) if last else []); f = fs[0] if len(fs) == 1 else (lambda P: np.minimum.reduce([q(P) for q in fs])); tgt, x = _outside(f, tgt, thick), _outside(f, x, thick); a, b = x.min(0) - .05, x.max(0) + .05; g = grid(f, a, b, h if last else h * 1.6); xx = N.F(x)
        N.cloth(xx, v, np.ones(n), ij, L, al, alc, g, np.full(n, thick), p.T, settle if last else each, dt=1 / 500, g=(0, 0, -gravity), damp=damp, mu=mu, self_t=e * .8, self_every=4, pin=tgt, pink=pk, selfr=X0, pressure=pressure); x = xx.astype(float)
        if last: N.cloth(xx, v, np.ones(n), ij, L, al, alc, g, np.full(n, thick), p.T, 200, dt=1 / 500, g=(0, 0, -gravity), damp=.08, mu=mu, self_t=e * .8, self_every=4, pin=tgt, pink=pk, selfr=X0, pressure=pressure); x = xx.astype(float)
        if not np.isfinite(x).all(): raise RuntimeError('cloth exploded')
    if log: print('  speed', round(float(np.sqrt((v ** 2).sum(1)).mean()), 3), 'points', n)
    p.X = x; p.collider = g; return x


def finish(p, x=None, levels=1, edge=True, thick=.0045, depth=.014, smooth=4):
    """Fine surface of the draped cloth. → V, T, dict of attributes: P (place in the pattern), s, on"""
    x = p.X if x is None else x; A = [p.V, p.s, p.on]; T = p.T
    for _ in range(levels): x, T, *A = subdivide(x, T, *A)
    A2 = adjacency(T, len(x)); R = rim(T); bd = np.unique(R); B = sparse.coo_matrix((np.ones(2 * len(R)), (np.r_[R[:, 0], R[:, 1]], np.r_[R[:, 1], R[:, 0]])), (len(x), len(x))).tocsr(); B = sparse.diags(1 / np.maximum(np.asarray(B.sum(1)).ravel()[bd], 1)) @ B[bd]
    for k in [.55, -.57] * smooth: y = x + k * (A2 @ x - x); y[bd] = x[bd] + .5 * (B @ x - x[bd]); x = y                 # removes only waves shorter than a real fold
    e = np.zeros(len(x)); e[bd] = 1; A.append(np.maximum(e, .7 * (A2 @ (A2 @ e) > 0)))                                  # the hem keeps its line when the mesh gets lighter
    if edge: x, T, *A = hem(x, T, *A, thick=thick, depth=depth)
    return x, T, dict(P=A[0], s=A[1], on=A[2], rim=A[3])
