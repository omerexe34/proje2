"""Rock is formed with fine triangles and then thinned out: many where the outline bends, few where it is flat. Works like kit_crowd_reduce.py (quadric
error after Garland and Heckbert) and lets chosen points stay exactly where they are (edges of carved fronts, joints with other parts)."""
import heapq
import numpy as np
import noise  # noqa: F401  (sets numba up)
import numba as nb
from kit_crowd_reduce import _plane, _solve


@nb.njit(cache=True)
def _place(q, V, a, b, lock, out):
    """Place and error of the merged point; a point that must stay keeps its place."""
    if not lock[a] and not lock[b]: return _solve(q, V[a], V[b], out)
    p = V[a] if lock[a] else V[b]; out[0] = p[0]; out[1] = p[1]; out[2] = p[2]; x, y, z = p[0], p[1], p[2]; return max(q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9], 0.0)


@nb.njit(cache=True)
def _run(V, T, W, bd, lock, target, limit, shape):
    n, m = len(V), len(T); Q = np.zeros((n, 10)); head = np.full(n, -1, np.int64); tail = np.full(n, -1, np.int64); nxt = np.full(3 * m, -1, np.int64); alive = np.ones(m, np.bool_); ver = np.zeros(n, np.int64); live = np.ones(n, np.bool_)
    for t in range(m):
        a, b, c = T[t]; u = V[b] - V[a]; w = V[c] - V[a]; N = np.array([u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]); L = np.sqrt((N * N).sum()) + 1e-20; N /= L; d = -(N * V[a]).sum()
        for k in range(3):
            v = T[t, k]; _plane(Q, v, N[0], N[1], N[2], d, L / 2 * W[v]); co = 3 * t + k
            if head[v] < 0: head[v] = co
            else: nxt[tail[v]] = co
            tail[v] = co; e = T[t, (k + 1) % 3]
            if bd[v] and bd[e]:                                                     # open edges hold their line
                E = V[e] - V[v]; le = np.sqrt((E * E).sum()) + 1e-20; M = np.array([E[1] * N[2] - E[2] * N[1], E[2] * N[0] - E[0] * N[2], E[0] * N[1] - E[1] * N[0]]) / le; dd = -(M * V[v]).sum()
                for q in (v, e): _plane(Q, q, M[0], M[1], M[2], dd, le * le * .5 * W[q])
    for v in range(n): x, y, z = V[v]; k = shape * W[v]; q = Q[v]; q[0] += k; q[4] += k; q[7] += k; q[3] -= k * x; q[6] -= k * y; q[8] -= k * z; q[9] += k * (x * x + y * y + z * z)
    heap = [(0.0, 0, 0, 0, 0)]; heap.pop(); out = np.zeros(3)
    for t in range(m):
        for k in range(3):
            a, b = T[t, k], T[t, (k + 1) % 3]
            if (a < b or bd[a]) and not (lock[a] and lock[b]): heap.append((_place(Q[a] + Q[b], V, a, b, lock, out), a, b, 0, 0))
    heapq.heapify(heap); left = m; mark = np.zeros(n, np.int64); stamp = 0; na = np.zeros(1024, np.int64)
    while left > target and len(heap):
        cost, a, b, va, vb = heapq.heappop(heap)
        if cost > limit: break
        if not live[a] or not live[b] or ver[a] != va or ver[b] != vb: continue
        if lock[b]: a, b = b, a
        _place(Q[a] + Q[b], V, a, b, lock, out); stamp += 2; shared = 0; common = 0; bad = False; c = head[a]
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
                    if x0 * y0 + x1 * y1 + x2 * y2 < .35 * lx * ly or ly < min(.10 * d2, .3 * lx): bad = True
                c = nxt[c]
        if bad:                                                                     # perhaps later, when the neighbours have changed
            if cost < 1.0: heapq.heappush(heap, (cost * 3 + 1e-9, a, b, ver[a], ver[b]))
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
                    if v != a and mark[v] != stamp and k0 < 1024: mark[v] = stamp; na[k0] = v; k0 += 1
                prev = c
            elif prev >= 0: nxt[prev] = nxt[c]
            c = nxt[c]
        if prev >= 0: tail[a] = prev; nxt[prev] = -1
        for i in range(k0):
            v = na[i]
            if not (lock[a] and lock[v]): heapq.heappush(heap, (_place(Q[a] + Q[v], V, a, v, lock, out), a, v, ver[a], ver[v]))
    return alive


def weld(P, T, tol=1e-4):
    """One index for points in the same place."""
    _, first, inv = np.unique(np.round(np.asarray(P) / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True); T = inv.ravel()[T]; return np.asarray(P)[first], T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])], first


def fewer(V, T, n, lock=None, keep=None, limit=1e9, shape=2e-6):
    """Collapses edges until n triangles are left or the error grows over `limit`. lock: points that stay. keep: weight per point (1 = normal)."""
    V, T = np.array(V, np.float64), np.array(T, np.int64)
    if len(T) <= n: return V, T
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(E, axis=0, return_counts=True); bd = np.zeros(len(V), np.bool_); bd[u[c == 1].ravel()] = True; W = np.ones(len(V)) if keep is None else np.asarray(keep, float); lock = np.zeros(len(V), np.bool_) if lock is None else np.asarray(lock, np.bool_)
    alive = _run(V, T, W, bd, lock, int(n), float(limit), shape); T = T[alive]; u, inv = np.unique(T, return_inverse=True); return V[u], inv.reshape(-1, 3)
