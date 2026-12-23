"""Fewer triangles without a new UV map: points are only merged into neighbours that stay (quadric error, Garland and Heckbert, own code), seams stay seams, so pictures, bone weights,
moods and poses of the fine mesh fit the small one at once: small = m.reduce(4000); smile = small.at(h.shapes(smile=1))."""
import heapq
import numpy as np
import numba as nb


@nb.njit(cache=True)
def _run(V, T, U, W, lockp, bd, seam, target):
    """V (k, n, 3): the same points in k poses. T triangles, U their UV points."""
    K, n, m = V.shape[0], V.shape[1], len(T); Q = np.zeros((K, n, 10)); inc = [nb.typed.List.empty_list(nb.int64) for _ in range(n)]; alive = np.ones(m, np.bool_); live = np.ones(n, np.bool_); ver = np.zeros(n, np.int64)
    for t in range(m):
        for k in range(3): inc[T[t, k]].append(t)
        for s in range(K):
            a, b, c = T[t]; u = V[s, b] - V[s, a]; w = V[s, c] - V[s, a]; N = np.array([u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]); L = np.sqrt((N * N).sum()) + 1e-20; N /= L; d = -(N * V[s, a]).sum(); q = np.array([N[0] * N[0], N[0] * N[1], N[0] * N[2], N[0] * d, N[1] * N[1], N[1] * N[2], N[1] * d, N[2] * N[2], N[2] * d, d * d]) * L / 2
            for k in range(3): Q[s, T[t, k]] += q
            for k in range(3):                                                     # open edges and seams hold their line
                a, b = T[t, k], T[t, (k + 1) % 3]
                if (bd[a] and bd[b]) or (seam[a] and seam[b]):
                    E = V[s, b] - V[s, a]; le = np.sqrt((E * E).sum()) + 1e-20; M = np.array([E[1] * N[2] - E[2] * N[1], E[2] * N[0] - E[0] * N[2], E[0] * N[1] - E[1] * N[0]]) / le; dd = -(M * V[s, a]).sum(); q = np.array([M[0] * M[0], M[0] * M[1], M[0] * M[2], M[0] * dd, M[1] * M[1], M[1] * M[2], M[1] * dd, M[2] * M[2], M[2] * dd, dd * dd]) * le * le * (.6 if bd[a] and bd[b] else .15); Q[s, a] += q; Q[s, b] += q
    def cost(a, b):                                                                # a goes into b
        e = 0.
        for s in range(K):
            q = Q[s, a]; x, y, z = V[s, b]; e += max(q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9], 0.) + 1e-6 * ((V[s, a] - V[s, b]) ** 2).sum() * (abs(q[0]) + abs(q[4]) + abs(q[7]))
        return e * W[a]
    heap = [(0., 0, 0, 0, 0)]; heap.pop()
    for t in range(m):
        for k in range(3):
            a, b = T[t, k], T[t, (k + 1) % 3]
            for x, y in ((a, b), (b, a)):
                if not lockp[x]: heap.append((cost(x, y), x, y, 0, 0))
    heapq.heapify(heap); left = m; mark = np.zeros(n, np.int64); stamp = 0
    while left > target and len(heap):
        c, a, b, va, vb = heapq.heappop(heap)
        if not live[a] or not live[b] or ver[a] != va or ver[b] != vb: continue
        stamp += 2; sh0 = -1; sh1 = -1; ns = 0
        for t in inc[a]:
            if alive[t]:
                hit = False
                for k in range(3):
                    mark[T[t, k]] = stamp
                    if T[t, k] == b: hit = True
                if hit:
                    if ns == 0: sh0 = t
                    else: sh1 = t
                    ns += 1
        if ns == 0 or ns > 2 or (bd[a] and ns != 1) or (bd[a] and not bd[b]): continue
        com = 0
        for t in inc[b]:
            if alive[t]:
                for k in range(3):
                    v = T[t, k]
                    if v != a and v != b and mark[v] == stamp: com += 1; mark[v] = stamp + 1
        if com != ns: continue
        # UV points: which one of a becomes which one of b
        ua0 = ub0 = ua1 = ub1 = -1
        for k in range(3):
            if T[sh0, k] == a: ua0 = U[sh0, k]
            if T[sh0, k] == b: ub0 = U[sh0, k]
            if ns == 2:
                if T[sh1, k] == a: ua1 = U[sh1, k]
                if T[sh1, k] == b: ub1 = U[sh1, k]
        if ns == 1: ua1, ub1 = ua0, ub0
        if ua0 == ua1 and ub0 != ub1: continue
        bad = False
        for t in inc[a]:
            if not alive[t] or t == sh0 or (ns == 2 and t == sh1): continue
            ka = 0
            for k in range(3):
                if T[t, k] == a: ka = k
            if U[t, ka] != ua0 and U[t, ka] != ua1: bad = True; break
            p, q = T[t, (ka + 1) % 3], T[t, (ka + 2) % 3]
            for s in range(K):
                P, R = V[s, p], V[s, q]; o, w = V[s, a], V[s, b]; u0, u1, u2 = P[0] - o[0], P[1] - o[1], P[2] - o[2]; w0, w1, w2 = R[0] - o[0], R[1] - o[1], R[2] - o[2]; x0, x1, x2 = u1 * w2 - u2 * w1, u2 * w0 - u0 * w2, u0 * w1 - u1 * w0; u0, u1, u2 = P[0] - w[0], P[1] - w[1], P[2] - w[2]; w0, w1, w2 = R[0] - w[0], R[1] - w[1], R[2] - w[2]; y0, y1, y2 = u1 * w2 - u2 * w1, u2 * w0 - u0 * w2, u0 * w1 - u1 * w0
                lx, ly = np.sqrt(x0 * x0 + x1 * x1 + x2 * x2), np.sqrt(y0 * y0 + y1 * y1 + y2 * y2); mx = max(u0 * u0 + u1 * u1 + u2 * u2, w0 * w0 + w1 * w1 + w2 * w2)
                if x0 * y0 + x1 * y1 + x2 * y2 < .35 * lx * ly or ly < .03 * mx: bad = True; break
            if bad: break
        if bad:
            if c < 1.: heapq.heappush(heap, (c * 2.5 + 1e-13, a, b, va, vb))
            continue
        for t in inc[a]:
            if not alive[t]: continue
            if t == sh0 or (ns == 2 and t == sh1): alive[t] = False; left -= 1; continue
            for k in range(3):
                if T[t, k] == a: T[t, k] = b; U[t, k] = ub0 if U[t, k] == ua0 else ub1
            inc[b].append(t)
        live[a] = False; Q[:, b] += Q[:, a]; ver[b] += 1; keepl = nb.typed.List.empty_list(nb.int64); stamp += 2
        for t in inc[b]:
            if alive[t]:
                keepl.append(t)
        inc[b] = keepl
        for t in keepl:
            for k in range(3):
                v = T[t, k]
                if v != b and mark[v] != stamp:
                    mark[v] = stamp
                    if not lockp[v]: heapq.heappush(heap, (cost(v, b), v, b, ver[v], ver[b]))
                    if not lockp[b]: heapq.heappush(heap, (cost(b, v), b, v, ver[b], ver[v]))
    return alive


def reduce(m, n, keep=None, also=(), lock=None):
    """m → about n triangles. keep: 0 … 1 per point of m (or a function of the canonical points in metres), how much more detail to hold there; also: other points of the source (poses, moods)
    that have to look right too; lock: points that must stay (yes/no per point)."""
    import human as H
    F, T, q = m.tri(); V = [m.v] + [m.at(p) for p in also]; V = np.array(V); nv = m.v.shape[0]; k = np.zeros(nv) if keep is None else np.asarray(keep(m.canon) if callable(keep) else keep, float); W = np.exp(4.6 * k) * (1 / np.exp(2.3)) * 1e6
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True); bd = np.zeros(nv, np.bool_); bd[u[c == 1].ravel()] = True
    w = np.unique(np.stack([F.ravel(), T.ravel()], 1), axis=0); seam = np.bincount(w[:, 0], minlength=nv) > 1; lk = np.zeros(nv, np.bool_) if lock is None else np.asarray(lock, np.bool_)
    F, T = np.array(F, np.int64), np.array(T, np.int64); alive = _run(np.ascontiguousarray(V.astype(np.float64)), F, T, W, lk, bd, seam.astype(np.bool_), int(n)); F, T = F[alive], T[alive]; a, i = np.unique(F, return_inverse=True); b, j = np.unique(T, return_inverse=True)
    r = H.Mesh(m.M[a], i.reshape(-1, 3), m.uv[b], j.reshape(-1, 3), m.v[a], m.part[q][alive]); r.src = a; return r
