"""Rider B, layered garments: makes the lower part of the jersey follow the trousers in every pose.

Two garments that were draped together only stay together if their skin weights agree. `follow` chooses, per vertex, the mix of weights that keeps
the draped gap in all engine poses, then `clear` lifts the few spots that would still dip into the garment below.
"""
import copy
import numpy as np
import rider_b_native as nv
from rider_b_body import top4, lbs, lbs_inverse, sstep, BI
from rider_b_cloth import Garment, WAIST
from rider_b_mesh import *


def region(over: Garment, sk):
    """Vertices of the torso part near and below the waist → indices, height above the hip joint of every vertex."""
    z = over.pat[:, 2] - sk.J['hips'][2]; arm = over.W[:, [BI[b + s] for b in ('upperArm', 'foreArm') for s in 'RL']].sum(1); return np.nonzero((z < WAIST + .05) & (arm < .02))[0], z


def gaps(over, under, poses, i, reach=.2):
    """Signed distance of the vertices `i` of `over` to `under`, one row per pose."""
    return np.array([nv.BVH(lbs(under.rest, under.W, M), under.F1).closest(lbs(over.rest[i], over.W[i], M), reach)[4] for M in poses])


def set_shape(g: Garment, sim, X3=None):
    """Rest shape and normals from the draped shape (and new high-poly positions)."""
    if X3 is not None: g.X3 = X3; g.P1 = X3[:len(g.pat)]; g.N1 = vertex_normals(g.P1, g.F1)
    g.rest, B = lbs_inverse(g.P1, g.W, sim); N = np.linalg.solve(B[:, :3, :3], g.N1[..., None])[..., 0]; g.N = N / np.linalg.norm(N, axis=1, keepdims=True); return g


def follow(over: Garment, under: Garment, sk, poses, sim, step=.2, poke=60, margin=.005):
    """New skin weights for the part of `over` that lies on `under`: own weights, pelvis, lower spine and the weights of the garment right below."""
    sel, z = region(over, sk); nb, n = over.W.shape[1], len(over.pat); A = lap_matrix(over.F1, n); own = np.zeros(n); own[sel] = 1; P1 = over.P1[sel]; one = lambda b: np.repeat(np.eye(nb)[BI[b]][None], len(sel), 0)
    # weights of the lower garment under every vertex, smoothed so that neighbours never follow different legs
    tr, ba = nv.BVH(under.P1, under.F1).closest(over.P1, .3)[:2]; low = (under.W[nv.tris_of(under.F1)[tr]] * ba[..., None]).sum(1)
    for _ in range(10): low = .4 * low + .6 * (A @ low)
    S = [over.W[sel], one('hips'), one('spine1'), low[sel]]; m = int(round(1 / step)); K = np.array([(m - a - b - c, a, b, c) for a in range(m + 1) for b in range(int(.6 * m) + 1) for c in range(m + 1) if a + b + c <= m]) / m
    mix = lambda k: sum(np.reshape(q, (-1, 1)) * s for q, s in zip(k, S)); C = [(w, lbs_inverse(P1, w, sim)[0]) for w in (mix(k) for k in K)]; g0 = np.clip(nv.BVH(under.P1, under.F1).closest(P1, .2)[4], .004, .060); cost = np.zeros((n, len(K)))
    for M in poses:
        t = nv.BVH(lbs(under.rest, under.W, M), under.F1)
        for k, (w, r) in enumerate(C): sd = t.closest(lbs(r, w, M), .2)[4]; cost[sel, k] += np.minimum((sd - g0) ** 2, .05 ** 2) + poke * np.maximum(margin - sd, 0) ** 2
    for _ in range(5): cost = .5 * cost + .5 * (A @ cost)
    base = np.eye(4)[0]; q = np.tile(base, (n, 1)); q[sel] = K[cost[sel].argmin(1)]; fade = (1 - sstep(WAIST - .02, WAIST + .05, z)) * own
    for _ in range(8): q = np.where(own[:, None] > 0, .4 * q + .6 * (A @ q), base)
    q = base + fade[:, None] * (q - base); out = copy.copy(over); out.W = over.W.copy(); out.W[sel] = top4(mix(q[sel].T)); return set_shape(out, sim)


def clear(over: Garment, under: Garment, sk, poses, sim, margin=.003, most=.010, passes=4):
    """Lifts `over` off the garment below, at most `most`, where it dips into it in any pose. The lift is smooth, so it leaves no dents."""
    sel, z = region(over, sk); n = len(over.pat); A = lap_matrix(over.F1, n); fade = np.zeros(n); fade[sel] = 1 - sstep(WAIST - .03, WAIST + .03, z[sel]); X0 = over.X3; out = copy.copy(over); total = np.zeros(n)
    D = np.zeros((n, 3)); D[sel] = nv.BVH(under.P1, under.F1).closest(over.P1[sel], .3)[3]                       # away from the lower garment, not along the own normal: that one points sideways in a pleat
    for _ in range(6): D = .5 * D + .5 * (A @ D)
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)
    for _ in range(passes):
        need = np.zeros(n); need[sel] = np.clip(margin - gaps(out, under, poses, sel).min(0), 0, most); lift = need.copy()
        for _ in range(4): lift = np.maximum(.8 * need, A @ lift)
        total = np.minimum(total + .7 * lift, most) * fade; total = .6 * total + .4 * (A @ total)
        set_shape(out, sim, X0 + refine(over.pat, over.F1, 2, attrs=[D * total[:, None]])[4][0])
    return out


def fit(over: Garment, under: Garment, sk, poses, sim):
    poses = list(poses); i, z = region(over, sk); i = i[z[i] < .02]; f = lambda g: ' / '.join(f'{x * 1000:.0f}' for x in np.percentile(gaps(g, under, poses, i), (0, 2, 5, 50, 95, 100))); a = follow(over, under, sk, poses, sim); b = clear(a, under, sk, poses, sim)
    print(f'  hem gap over {len(poses)} poses, mm (min / 2 % / 5 % / median / 95 % / max): {f(over)}  →  {f(a)}  →  {f(b)}', flush=True); return b
