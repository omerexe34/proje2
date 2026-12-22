"""Rider B, layered garments: makes the lower part of the jersey follow the trousers in every pose.

Two garments that were draped together only stay together if their skin weights agree: `follow` chooses, per vertex, the mix of weights that keeps
the draped gap in all engine poses. `iron` smooths the stitched hem first, `rise` lifts it where
the trousers would show in a riding pose, `hide` finally draws the covered part of the trousers in.
"""
import copy
import numpy as np
from scipy.spatial import cKDTree
import rider_b_native as nv
from rider_b_body import top4, lbs, lbs_inverse, sstep, BI
from rider_b_cloth import Garment, WAIST, NT
from rider_b_mesh import *


def region(over: Garment, sk):
    """Vertices of the torso part near and below the waist → indices, height above the hip joint of every vertex."""
    z = over.pat[:, 2] - sk.J['hips'][2]; arm = over.W[:, [BI[b + s] for b in ('upperArm', 'foreArm') for s in 'RL']].sum(1); return np.nonzero((z < WAIST + .05) & (arm < .02))[0], z


def gaps(over, under, poses, i, reach=.2):
    """Signed distance of the vertices `i` of `over` to `under`, one row per pose."""
    return np.array([nv.BVH(lbs(under.rest, under.W, M), under.F1).closest(lbs(over.rest[i], over.W[i], M), reach)[4] for M in poses])


def set_shape(g: Garment, sim):
    """Rest shape and normals from the draped shape with the garment's current weights."""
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


def hem_ring(top: Garment):
    """Game-mesh vertices along the hem of the jersey, in order, closed."""
    k = top.cage.k; return np.array([a for a, _ in top.edges([k['t', i % NT, 0] for i in range(NT + 1)])])


def iron(top: Garment, under: Garment, reach=.042, width=1.6, it=14):
    """Takes the small crumples out of the stitched hem (its big waves stay) and lays it back on the garment below."""
    r = hem_ring(top); X = top.X3.copy(); F = top.F3; n = len(top.pat); m = len(r); A1, A = lap_matrix(top.F1, n), lap_matrix(F, len(X)); i = np.arange(-6, 7); g = np.exp(-.5 * (i / width) ** 2); g /= g.sum()
    P = X[r]; Q = sum(w * np.roll(P, -int(j), 0) for w, j in zip(g, i)); D = np.zeros((n, 3)); D[r] = Q - P
    for _ in range(25): D = A1 @ D; D[r] = Q - P
    d = cKDTree(P).query(X[:n])[0]; w = 1 - sstep(.006, reach, d); X = X + refine(top.pat, top.F1, 2, attrs=[D * w[:, None]])[4][0]
    w3 = refine(top.pat, top.F1, 2, attrs=[w])[4][0]; ring3 = w3 > .97; w3 = np.where(ring3, .25, .5 * w3)[:, None]
    for _ in range(it): X = X * (1 - w3) + (A @ X) * w3
    q = nv.BVH(under.X3, under.F3); low = refine(top.pat, top.F1, 2, attrs=[(1 - sstep(.05, .09, d))])[4][0]
    for _ in range(4): _, _, _, nr, sd = q.closest(X, .03); e = np.clip(.0040 - sd, 0, .02) * (low > 0); e = np.maximum(e, .9 * (A @ e)); X = X + nr * e[:, None]
    out = copy.copy(top); out.X3 = X; out.P1 = X[:n]; out.N1 = vertex_normals(out.P1, out.F1); return out


def rise(over: Garment, under: Garment, poses, sim, most=.005, passes=3, see=.015):
    """Lifts the jersey near its hem where the garment below is really visible in front of it, seen from outside, in any pose."""
    n = len(over.pat); A = lap_matrix(over.F1, n); X0 = over.X3; out = copy.copy(over); F = over.F1; d = cKDTree(over.P1[hem_ring(over)]).query(over.P1)[0]; r = over.pat[:, :2] * 1.0; r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), .02); outer = (vertex_normals(over.pat, F)[:, :2] * r).sum(1) > 0
    near = outer * (1 - sstep(.045, .075, d)); N = over.N1.copy()
    for _ in range(3): N = .5 * N + .5 * (A @ N)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); F2 = refine(over.pat, F, 1, linear=True)[1]; lift = np.zeros(n); left = []
    for p in range(passes + 1):
        need = np.zeros(n)
        for M in poses:
            P = lbs(out.rest, out.W, M); S, _, _, _, (Q,) = refine(P, F, 1, linear=True, attrs=[vertex_normals(P, F)]); Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9); t, tr, _ = nv.BVH(lbs(under.rest, under.W, M), under.F1).rays(S + Q * see, -Q, see + .0015); h = np.where((tr >= 0) & (t > .003), see - t + .0015, 0)      # nearer than 3 mm to the eye point: a thigh pressed against the belly
            np.maximum.at(need, F2[:, 0], h[F2].max(1))
        need = need * near; left.append((int((need > .0016).sum()), round(float(need.max() * 1000), 1)))
        if p == passes: break
        up = need.copy()
        for _ in range(4): up = np.maximum(.9 * need, A @ up)
        lift = np.minimum(lift + .8 * up, most) * near; out.X3 = X0 + refine(over.pat, F, 2, attrs=[N * lift[:, None]])[4][0]; out.P1 = out.X3[:n]; out.N1 = vertex_normals(out.P1, F); set_shape(out, sim)
    print(f'  hem lifted by up to {lift.max() * 1000:.1f} mm; visible spots of the trousers above the hem (vertices, mm) per pass: {left}', flush=True); return out


def covered(under: Garment, over: Garment):
    """1 where the high-poly of the inner garment lies well under the outer one (from 4 cm behind the hem), falling to 0 at the hem."""
    X, F = under.X3, under.F3; N = vertex_normals(X, F); t = nv.BVH(over.X3, over.F3); c = ((t.rays(X + N * .0005, N, .05)[1] >= 0) | (t.closest(X, .05)[4] < .001)).astype(float)
    h = over.X3[hem_ring(over)]; h = np.concatenate([h * (1 - q) + np.roll(h, -1, 0) * q for q in (0, .25, .5, .75)]); s = c * sstep(.014, .050, cKDTree(h).query(X)[0]); A = lap_matrix(F, len(X))
    for _ in range(12): s = np.minimum(A @ s, c + .3 * s)
    return s


def outward(g: Garment, sk, sim):
    """Direction away from the axis of the pelvis for every high-poly vertex in the draped pose. Unlike the normals it is the same on both sides of a turned-in waistband."""
    r = refine(g.pat, g.F1, 2)[0] - sk.J['hips']; r[:, 2] = 0; r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), .05); return r @ sim['hips'][:3, :3].T


def tuck(under: Garment, over: Garment, sk, sim, deep=.013):
    """Draws the hidden part of the inner garment in. Before `finish`."""
    under.X3 = under.X3 - outward(under, sk, sim) * (deep * covered(under, over))[:, None]; return under


def hide(under: Garment, over: Garment, sk, poses, sim, margin=.003, most=.016, passes=4):
    """Draws single spots of the hidden part in further if they would show through the outer garment in any pose."""
    n = len(under.pat); A = lap_matrix(under.F1, n); s = covered(under, over)[:n]; D = outward(under, sk, sim); i = np.nonzero(s > .02)[0]; push = np.zeros(n); X0 = under.X3; out = copy.copy(under)
    for _ in range(passes):
        g = gaps(out, over, poses, i); g = np.where(g > .030, 0, g).max(0); need = np.zeros(n); need[i] = np.clip(g + margin, 0, most) * (1 - sstep(.016, .030, g)); lift = need.copy()       # 3 cm outside: the thigh is lifted past the hem, that is no fault
        for _ in range(4): lift = np.maximum(need, .97 * (A @ lift))
        push = np.minimum(push + .8 * lift, most) * np.minimum(1, 1.6 * s); out.X3 = X0 - D * refine(under.pat, under.F1, 2, attrs=[push])[4][0][:, None]; out.P1 = out.X3[:n]; out.N1 = vertex_normals(out.P1, out.F1); set_shape(out, sim)
    g = gaps(out, over, poses, i); g = np.where(g > .030, 0, g).max(0); print(f'  covered trousers: {len(i)} vertices, drawn in {push[i].mean() * 1000:.1f} mm on average (max {push.max() * 1000:.0f}); still showing in some pose: {(g > .0005).sum()}, up to {max(0, g.max()) * 1000:.0f} mm', flush=True); return out


RIDING = 'attack leanback extend leanfwd idle'.split()                     # poses in which the hem has to be spotless; in a deep tuck the thigh may pass it


def fit(over: Garment, under: Garment, sk, poses, sim):
    """Jersey and trousers, draped → the same two, which now stay together in all poses."""
    ride = [poses[k] for k in RIDING]; poses = list(poses.values()); i, z = region(over, sk); i = i[z[i] < .02]; f = lambda g: ' / '.join(f'{x * 1000:.0f}' for x in np.percentile(gaps(g, under, poses, i), (0, 2, 5, 50, 95, 100))); a = set_shape(iron(over, under), sim); b = rise(follow(a, under, sk, poses, sim), under, ride, sim)
    print(f'  hem gap over {len(poses)} poses, mm (min / 2 % / 5 % / median / 95 % / max): {f(over)}  →  {f(b)}', flush=True); return b, hide(under, b, sk, poses, sim)
