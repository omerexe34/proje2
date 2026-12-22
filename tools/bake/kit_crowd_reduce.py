"""Spectators, tool: fewer triangles with the least visible loss (quadric error metric after Garland and Heckbert, own implementation), with a weight per
point (more detail in faces and hands) and care for open edges."""
import heapq
import numpy as np
import noise  # noqa: F401  (sets numba up)
import numba as nb


@nb.njit(cache=True)
def _solve(q, p0, p1, out):
    """Best place for the merged point. q: 10 coefficients of the summed quadric. → error"""
    a, b, c, d, e, f, g, h, i, j = q; det = a * (e * h - f * f) - b * (b * h - f * c) + c * (b * f - e * c); L = max(abs(a), abs(e), abs(h), 1e-20); ok = False
    if abs(det) > 1e-3 * L * L * L:
        x = -(d * (e * h - f * f) - b * (g * h - f * i) + c * (g * f - e * i)) / det; y = -(a * (g * h - f * i) - d * (b * h - f * c) + c * (b * i - g * c)) / det; z = -(a * (e * i - g * f) - b * (b * i - g * c) + d * (b * f - e * c)) / det; m0 = (p0[0] + p1[0]) / 2; m1 = (p0[1] + p1[1]) / 2; m2 = (p0[2] + p1[2]) / 2; l2 = (p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2 + (p0[2] - p1[2]) ** 2
        if (x - m0) ** 2 + (y - m1) ** 2 + (z - m2) ** 2 < .5 * l2: out[0] = x; out[1] = y; out[2] = z; ok = True
    def_err = 1e30
    if not ok:
        for t in (0.5, 0.0, 1.0):
            x = p0[0] * (1 - t) + p1[0] * t; y = p0[1] * (1 - t) + p1[1] * t; z = p0[2] * (1 - t) + p1[2] * t; er = a * x * x + 2 * b * x * y + 2 * c * x * z + 2 * d * x + e * y * y + 2 * f * y * z + 2 * g * y + h * z * z + 2 * i * z + j
            if er < def_err: def_err = er; out[0] = x; out[1] = y; out[2] = z
        return max(def_err, 0.0)
    x, y, z = out[0], out[1], out[2]; return max(a * x * x + 2 * b * x * y + 2 * c * x * z + 2 * d * x + e * y * y + 2 * f * y * z + 2 * g * y + h * z * z + 2 * i * z + j, 0.0)


@nb.njit(cache=True)
def _plane(Q, v, n0, n1, n2, d, w):
    q = Q[v]; q[0] += w * n0 * n0; q[1] += w * n0 * n1; q[2] += w * n0 * n2; q[3] += w * n0 * d; q[4] += w * n1 * n1; q[5] += w * n1 * n2; q[6] += w * n1 * d; q[7] += w * n2 * n2; q[8] += w * n2 * d; q[9] += w * d * d


@nb.njit(cache=True)
def _run(V, T, W, bd, target, shape):
    n, m = len(V), len(T); Q = np.zeros((n, 10)); head = np.full(n, -1, np.int64); tail = np.full(n, -1, np.int64); nxt = np.full(3 * m, -1, np.int64); alive = np.ones(m, np.bool_); ver = np.zeros(n, np.int64); live = np.ones(n, np.bool_)
    for t in range(m):
        a, b, c = T[t]; u = V[b] - V[a]; w = V[c] - V[a]; N = np.array([u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]); L = np.sqrt((N * N).sum()) + 1e-20; N /= L; d = -(N * V[a]).sum()
        for k in range(3):
            v = T[t, k]; _plane(Q, v, N[0], N[1], N[2], d, L / 2 * W[v]); co = 3 * t + k
            if head[v] < 0: head[v] = co
            else: nxt[tail[v]] = co
            tail[v] = co
            e = T[t, (k + 1) % 3]
            if bd[v] and bd[e]:                                                     # open edges hold their line
                E = V[e] - V[v]; le = np.sqrt((E * E).sum()) + 1e-20; M = np.array([E[1] * N[2] - E[2] * N[1], E[2] * N[0] - E[0] * N[2], E[0] * N[1] - E[1] * N[0]]) / le; dd = -(M * V[v]).sum()
                for q in (v, e): _plane(Q, q, M[0], M[1], M[2], dd, le * le * .5 * W[q])
    for v in range(n): x, y, z = V[v]; k = shape * W[v]; q = Q[v]; q[0] += k; q[4] += k; q[7] += k; q[3] -= k * x; q[6] -= k * y; q[8] -= k * z; q[9] += k * (x * x + y * y + z * z)
    heap = [(0.0, 0, 0, 0, 0)]; heap.pop(); out = np.zeros(3)
    for t in range(m):
        for k in range(3):
            a, b = T[t, k], T[t, (k + 1) % 3]
            if a < b or bd[a]: heap.append((_solve(Q[a] + Q[b], V[a], V[b], out), a, b, 0, 0))
    heapq.heapify(heap); left = m; mark = np.zeros(n, np.int64); stamp = 0; na = np.zeros(512, np.int64)
    while left > target and len(heap):
        cost, a, b, va, vb = heapq.heappop(heap)
        if not live[a] or not live[b] or ver[a] != va or ver[b] != vb: continue
        _solve(Q[a] + Q[b], V[a], V[b], out); stamp += 2; shared = 0; common = 0; bad = False
        c = head[a]
        while c >= 0:
            t = c // 3
            if alive[t]:
                for k in range(3): mark[T[t, k]] = stamp
                if T[t, 0] == b or T[t, 1] == b or T[t, 2] == b: shared += 1
            c = nxt[c]
        c = head[b]
        while c >= 0:
            t = c // 3
            if alive[t]:
                for k in range(3):
                    v = T[t, k]
                    if v != a and v != b and mark[v] == stamp: common += 1; mark[v] = stamp + 1
            c = nxt[c]
        if common != shared or shared == 0 or shared > 2: continue
        if bd[a] and bd[b] and shared == 2: continue
        for v0, o in ((a, b), (b, a)):
            c = head[v0]
            while c >= 0 and not bad:
                t = c // 3
                if alive[t] and not (T[t, 0] == o or T[t, 1] == o or T[t, 2] == o):
                    k = c % 3; p = V[T[t, (k + 1) % 3]]; q = V[T[t, (k + 2) % 3]]; o0 = V[v0]; u0, u1, u2 = p[0] - o0[0], p[1] - o0[1], p[2] - o0[2]; w0, w1, w2 = q[0] - o0[0], q[1] - o0[1], q[2] - o0[2]; x0, x1, x2 = u1 * w2 - u2 * w1, u2 * w0 - u0 * w2, u0 * w1 - u1 * w0; u0, u1, u2 = p[0] - out[0], p[1] - out[1], p[2] - out[2]; w0, w1, w2 = q[0] - out[0], q[1] - out[1], q[2] - out[2]; y0, y1, y2 = u1 * w2 - u2 * w1, u2 * w0 - u0 * w2, u0 * w1 - u1 * w0; lx = np.sqrt(x0 * x0 + x1 * x1 + x2 * x2); ly = np.sqrt(y0 * y0 + y1 * y1 + y2 * y2); d2 = max(u0 * u0 + u1 * u1 + u2 * u2, w0 * w0 + w1 * w1 + w2 * w2)
                    if x0 * y0 + x1 * y1 + x2 * y2 < .25 * lx * ly or ly < min(.06 * d2, .3 * lx): bad = True
                c = nxt[c]
        if bad:                                                                     # perhaps later, when the neighbours have changed
            if cost < 1.0: heapq.heappush(heap, (cost * 3 + 1e-9, a, b, va, vb))
            continue
        V[a] = out; Q[a] += Q[b]; live[b] = False; bd[a] = bd[a] or bd[b]; ver[a] += 1; c = head[b]
        while c >= 0: T[c // 3, c % 3] = a; c = nxt[c]
        nxt[tail[a]] = head[b]; tail[a] = tail[b]; c = head[a]; k0 = 0; stamp += 2; prev = -1
        while c >= 0:
            t = c // 3; dead = not alive[t]
            if not dead and (T[t, 0] == T[t, 1] or T[t, 1] == T[t, 2] or T[t, 2] == T[t, 0]): alive[t] = False; left -= 1; dead = True
            if not dead:
                for k in range(3):
                    v = T[t, k]
                    if v != a and mark[v] != stamp and k0 < 512: mark[v] = stamp; na[k0] = v; k0 += 1
                prev = c
            elif prev >= 0: nxt[prev] = nxt[c]
            c = nxt[c]
        if prev >= 0: tail[a] = prev; nxt[prev] = -1
        for i in range(k0): v = na[i]; heapq.heappush(heap, (_solve(Q[a] + Q[v], V[a], V[v], out), a, v, ver[a], ver[v]))
    return alive


def reduce(V, T, n, keep=None, shape=2e-7):
    """Collapses edges until n triangles are left. keep 0 … 1 per point: how much more detail to hold there."""
    if len(T) <= n: return V.copy(), T.copy()
    V, T = np.array(V, np.float64), np.array(T, np.int64); E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(E, axis=0, return_counts=True); bd = np.zeros(len(V), np.bool_); bd[u[c == 1].ravel()] = True; W = np.ones(len(V)) if keep is None else np.exp(np.asarray(keep, float) * 4.6) / 10
    lo, hi = V.min(0), V.max(0); alive = _run(V, T, W, bd, int(n), shape); T = T[alive]; V = np.clip(V, lo, hi); u, inv = np.unique(T, return_inverse=True); return V[u], inv.reshape(-1, 3)
