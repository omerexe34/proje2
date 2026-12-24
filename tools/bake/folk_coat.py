"""Folk, part 4: a coat of hair. Short tapered strokes that lie on the skin like shingles, each with its own tone, its root under the tips of those before it. The same strokes are
painted into the picture (colour and relief) and, where the hair is long, stand off as thin locks that break the outline."""
import numpy as np
import numba as nb
F32 = np.float32


class Coat:
    """C middle, F direction (unit), N normal, L length, W width, tone 0…1 of every stroke; look-up by cells of `h` metres."""
    def __init__(s, root, F, N, L, W, tone, h=.007):
        s.F, s.N, s.L, s.W, s.tone = (np.asarray(a, F32) for a in (F, N, L, W, tone)); s.root = np.asarray(root, F32); s.C = s.root + s.F * (s.L * .5)[:, None]; s.h = h; s.up = np.random.default_rng(5).random(len(L)).astype(F32)
        side = np.cross(s.N, s.F); s.lo = s.C.min(0) - s.L.max() - h; s.dim = np.ceil((s.C.max(0) + s.L.max() + h - s.lo) / h).astype(int) + 1; keys, ids = [], []; n = int(np.ceil(s.L.max() / (h * .55))) + 1; m = max(3, int(np.ceil(s.W.max() / (h * .55))) + 1)
        for a in np.linspace(-.5, .5, n):
            for b in np.linspace(-.5, .5, m):
                for c in (-.5, .5): P = s.C + s.F * (s.L * a)[:, None] + side * (s.W * b)[:, None] + s.N * (c * h * .8); g = ((P - s.lo) / h).astype(np.int64); keys.append((g[:, 0] * s.dim[1] + g[:, 1]) * s.dim[2] + g[:, 2]); ids.append(np.arange(len(P)))
            if len(keys) > 40: keys, ids = s._one(keys, ids)
        keys, ids = s._one(keys, ids); s.key, s.id = keys[0], ids[0].astype(np.int32); s.cell, i = np.unique(s.key, return_index=True); s.first = np.r_[i, len(s.key)].astype(np.int64)
    @staticmethod
    def _one(keys, ids): k, i = np.concatenate(keys), np.concatenate(ids); n = int(i.max()) + 1; q = np.unique(k * n + i); return [q // n], [q % n]
    def at(s, P, N):
        """→ way along the topmost stroke (0 root … 1 tip), how far from its middle (0 … 1 edge), its tone, its number (-1: none)"""
        P = np.asarray(P, F32); g = ((P - s.lo) / s.h).astype(np.int64); ok = ((g >= 0) & (g < s.dim)).all(1); k = (g[:, 0] * s.dim[1] + g[:, 1]) * s.dim[2] + g[:, 2]; j = np.searchsorted(s.cell, k); j[j >= len(s.cell)] = 0; ok &= s.cell[j] == k
        u, e, i = _find(P, np.asarray(N, F32), ok, j, s.first, s.id, s.C, s.F, s.N, s.L, s.W, s.up); t = np.where(i >= 0, s.tone[np.maximum(i, 0)], .5); return u, e, t.astype(F32), i


@nb.njit(parallel=True, fastmath=True, cache=True)
def _find(P, Q, ok, cell, first, ids, C, F, N, L, W, up):
    n = len(P); U = np.full(n, .5, np.float32); E = np.full(n, .5, np.float32); I = np.full(n, -1, np.int32)
    for p in nb.prange(n):
        if not ok[p]: continue
        best = -9.; x, y, z = P[p, 0], P[p, 1], P[p, 2]
        for k in range(first[cell[p]], first[cell[p] + 1]):
            i = ids[k]; dx, dy, dz = x - C[i, 0], y - C[i, 1], z - C[i, 2]; a = dx * F[i, 0] + dy * F[i, 1] + dz * F[i, 2]; u = a / L[i] + .5
            if u <= 0. or u >= 1.: continue
            c = dx * N[i, 0] + dy * N[i, 1] + dz * N[i, 2]
            if abs(c) > .012 or Q[p, 0] * N[i, 0] + Q[p, 1] * N[i, 1] + Q[p, 2] * N[i, 2] < .2: continue
            b = np.sqrt(max(dx * dx + dy * dy + dz * dz - a * a - c * c, 0.)); w = .5 * W[i] * min(1., .45 + 2.2 * u) * (1. - u ** 2.6) ** .75
            if b >= w: continue
            v = u + .42 * up[i]
            if v > best: best = v; U[p] = u; E[p] = b / w; I[p] = i
    return U, E, I


def scatter(V_, T, N, flow, length, width, cover, seed=1, bend=.16):
    """Strokes over a mesh. flow(P, N) → direction in the skin; length, width: per point (m); cover: how many lie over each other. → Coat"""
    r = np.random.default_rng(seed); A = V_[T]; a = np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1) / 2; L, W = length[T].mean(1), width[T].mean(1); d = a * cover / (.62 * L * W); n = r.poisson(d); t = np.repeat(np.arange(len(T)), n); b = r.random((len(t), 2)); q = b.sum(1) > 1; b[q] = 1 - b[q]; b = np.column_stack([1 - b.sum(1), b])
    P = np.einsum('ij,ijk->ik', b, V_[T[t]]); M = np.einsum('ij,ijk->ik', b, N[T[t]]); M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12; F = flow(P, M); an = r.normal(0, bend, len(P)); S = np.cross(M, F); F = F * np.cos(an)[:, None] + S * np.sin(an)[:, None]; k = r.uniform(.72, 1.28, len(P)); w = r.uniform(.75, 1.3, len(P)); return Coat(P, F, M, L[t] * k, W[t] * w, r.random(len(P)))


def locks(V_, T, N, W, flow, length, chance, count, seed=2, rise=.15, wide=.24, bow=.5):
    """Thin locks of three triangles that run out to a point, more of them where `chance` is high. They bend back to the skin. rise: how steep, wide: width by length, both per point. → (points on the skin, points in the air, normals, triangles, weights), five points each: root left right, middle left right, tip"""
    r = np.random.default_rng(seed); A = V_[T]; a = np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1) / 2; p = a * chance[T].mean(1) / np.maximum(length[T].mean(1), 1e-3) ** 1.2; from scipy.spatial import cKDTree; t = r.choice(len(T), count * 9, p=p / p.sum()); b = r.dirichlet((1, 1, 1), len(t)); P = np.einsum('ij,ijk->ik', b, V_[T[t]]); L = np.einsum('ij,ij->i', b, length[T[t]]) * r.uniform(.7, 1.3, len(t)); tr = cKDTree(P); keep = np.zeros(len(P), bool); near = tr.query_ball_point(P, L * .30)
    for i in range(len(P)):                                                          # no two at the same place
        if keep.sum() >= count: break
        if not any(keep[j] for j in near[i]): keep[i] = True
    P, L, b, t = P[keep], L[keep], b[keep], t[keep]; M = np.einsum('ij,ijk->ik', b, N[T[t]]); M /= np.linalg.norm(M, axis=1, keepdims=True); F = flow(P, M); an = r.normal(0, .20, len(P)); S = np.cross(M, F); F = F * np.cos(an)[:, None] + S * np.sin(an)[:, None]; S = np.cross(M, F); at = lambda a: np.einsum('ij,ij->i', b, np.broadcast_to(a, len(V_))[T[t]]); up = at(rise) * r.uniform(.5, 1.9, len(P)); w = L * at(wide) * r.uniform(.8, 1.25, len(P)) / 2; e = lambda a: a[:, None]
    flat = np.stack([P - S * e(w), P + S * e(w), P + F * e(L * .5) - S * e(w * .86), P + F * e(L * .5) + S * e(w * .86), P + F * e(L)], 1); h = np.stack([0 * L - .0025, 0 * L - .0025, L * .5 * up, L * .5 * up, L * up * (1 - bow * .5)], 1); air = flat + M[:, None] * h[..., None]; tri = (np.arange(len(P))[:, None, None] * 5 + np.array([(0, 2, 1), (1, 2, 3), (2, 4, 3)])[None]).reshape(-1, 3); Wp = np.einsum('ij,ijk->ik', b, W[T[t]]); return flat.reshape(-1, 3), air.reshape(-1, 3), np.repeat(M, 5, 0), np.repeat(F, 5, 0), tri, np.repeat(Wp, 5, 0)
