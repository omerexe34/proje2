"""Fewer triangles for a model BEFORE it is baked: corners are taken out where nobody can tell. A corner is laid onto one of its neighbours (never anywhere else), so every point that stays keeps its
place, its normal and its place in the drawing of the material; seams, creases, open edges and borders between two materials or two boards only shorten along themselves. What a step costs (metres):
how far the corner then stands off the new surface, how far the drawing slips, and how much the shading turns there (a swage in sheet metal stays although it is only 2 mm deep).
    thin(mesh, 2400, vis)    vis: how well every triangle is seen (bake.visibility …), only triangles that are seen count and only they are treated with care"""
import heapq
import math
import numpy as np
import noise  # noqa: F401  (sets numba up)
import numba as nb
from surf import Q
INF = 1e9


@nb.njit(cache=True)
def _near(p, a, b, c, o):
    """Nearest point of a triangle (Ericson). o: its barycentric weights. → distance"""
    ab0, ab1, ab2 = b[0] - a[0], b[1] - a[1], b[2] - a[2]; ac0, ac1, ac2 = c[0] - a[0], c[1] - a[1], c[2] - a[2]; x, y, z = p[0] - a[0], p[1] - a[1], p[2] - a[2]; d1 = ab0 * x + ab1 * y + ab2 * z; d2 = ac0 * x + ac1 * y + ac2 * z
    x, y, z = p[0] - b[0], p[1] - b[1], p[2] - b[2]; d3 = ab0 * x + ab1 * y + ab2 * z; d4 = ac0 * x + ac1 * y + ac2 * z; x, y, z = p[0] - c[0], p[1] - c[1], p[2] - c[2]; d5 = ab0 * x + ab1 * y + ab2 * z; d6 = ac0 * x + ac1 * y + ac2 * z; vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    if d1 <= 0 and d2 <= 0: v = w = 0.0
    elif d3 >= 0 and d4 <= d3: v = 1.0; w = 0.0
    elif d6 >= 0 and d5 <= d6: v = 0.0; w = 1.0
    elif vc <= 0 and d1 >= 0 and d3 <= 0: v = d1 / (d1 - d3 + 1e-30); w = 0.0
    elif vb <= 0 and d2 >= 0 and d6 <= 0: w = d2 / (d2 - d6 + 1e-30); v = 0.0
    elif va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0: w = (d4 - d3) / (d4 - d3 + d5 - d6 + 1e-30); v = 1 - w
    else: s = 1.0 / (va + vb + vc + 1e-30); v = vb * s; w = vc * s
    o[0] = 1 - v - w; o[1] = v; o[2] = w; e = 0.0
    for i in range(3): e += (p[i] - a[i] * o[0] - b[i] * v - c[i] * w) ** 2
    return math.sqrt(e)


@nb.njit(cache=True)
def _same(f, k, g, l, UV, CN, key, su): return key[f] == key[g] and CN[f, k, 0] * CN[g, l, 0] + CN[f, k, 1] * CN[g, l, 1] + CN[f, k, 2] * CN[g, l, 2] > .9994 and (abs(UV[f, k, 0] - UV[g, l, 0]) + abs(UV[f, k, 1] - UV[g, l, 1])) * su[f] < 4e-4


@nb.njit(cache=True)
def _ring(u, F, live, head, nxt, fs, ks):
    n = 0; c = head[u]
    while c >= 0:
        f = c // 3
        if live[f]:
            if n >= 96: return -1
            fs[n] = f; ks[n] = c % 3; n += 1
        c = nxt[c]
    return n


@nb.njit(cache=True)
def _cost(u, v, P, F, UV, CN, key, su, live, head, nxt, fs, ks, n, take):
    """Cost of laying corner u onto its neighbour v (faces of u: fs, ks, n). take: which face with both of them gives the new corner of every face that stays."""
    g0 = g1 = -1; v0 = v1 = 0; o0 = o1 = -1
    for i in range(n):
        for k in range(3):
            if F[fs[i], k] == v:
                o = F[fs[i], 3 - k - ks[i]]
                if g0 < 0: g0, v0, o0 = i, k, o
                elif g1 < 0: g1, v1, o1 = i, k, o
                else: return INF
    if g0 < 0 or o0 == o1: return INF
    # open edges only shorten along themselves; places where more than two faces meet stay
    w = -1; no = 0; vo = False
    for i in range(n):
        for j in (1, 2):
            x = F[fs[i], (ks[i] + j) % 3]; c = 0
            for h in range(n):
                f = fs[h]
                if F[f, 0] == x or F[f, 1] == x or F[f, 2] == x: c += 1
            if c > 2: return INF
            if c == 1:
                no += 1
                if x == v: vo = True
                else: w = x
    if no and (no != 2 or not vo): return INF
    # nothing may fold together: the two corners have no other neighbour in common
    c = head[v]
    while c >= 0:
        f = c // 3
        if live[f]:
            for k in range(3):
                x = F[f, k]
                if x != v and x != u and x != o0 and x != o1:
                    for i in range(n):
                        h = fs[i]
                        if F[h, 0] == x or F[h, 1] == x or F[h, 2] == x: return INF
        c = nxt[c]
    p, q = P[u], P[v]; best = np.array([INF, INF]); dn = np.zeros(2); dt = np.zeros(2); o = np.zeros(3); ar = 0.0; has = [False, False]
    for i in range(n):
        if i == g0 or i == g1: continue
        f = fs[i]; k = ks[i]; a0 = _same(f, k, fs[g0], ks[g0], UV, CN, key, su); a1 = g1 >= 0 and _same(f, k, fs[g1], ks[g1], UV, CN, key, su)
        if not a0 and not a1: return INF
        if a0 and a1 and not _same(fs[g0], v0, fs[g1], v1, UV, CN, key, su): return INF
        t = 0 if a0 else 1; take[i] = t; has[t] = True; g, l = (fs[g0], v0) if t == 0 else (fs[g1], v1); ka, kb = (k + 1) % 3, (k + 2) % 3; A, B = P[F[f, ka]], P[F[f, kb]]
        x1, y1, z1 = A[0] - q[0], A[1] - q[1], A[2] - q[2]; x2, y2, z2 = B[0] - q[0], B[1] - q[1], B[2] - q[2]; n0, n1, n2 = y1 * z2 - z1 * y2, z1 * x2 - x1 * z2, x1 * y2 - y1 * x2; L = math.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        x3, y3, z3 = A[0] - p[0], A[1] - p[1], A[2] - p[2]; x4, y4, z4 = B[0] - p[0], B[1] - p[1], B[2] - p[2]; m0, m1, m2 = y3 * z4 - z3 * y4, z3 * x4 - x3 * z4, x3 * y4 - y3 * x4; M = math.sqrt(m0 * m0 + m1 * m1 + m2 * m2); ar += M
        if L < 1e-10 or n0 * m0 + n1 * m1 + n2 * m2 < .35 * L * M: return INF
        e = x1 * x1 + y1 * y1 + z1 * z1 + x2 * x2 + y2 * y2 + z2 * z2 + (A[0] - B[0]) ** 2 + (A[1] - B[1]) ** 2 + (A[2] - B[2]) ** 2; e2 = x3 * x3 + y3 * y3 + z3 * z3 + x4 * x4 + y4 * y4 + z4 * z4 + (A[0] - B[0]) ** 2 + (A[1] - B[1]) ** 2 + (A[2] - B[2]) ** 2
        if 3.46 * L / e < min(.03, 3.46 * M / e2): return INF                 # no needles
        if min(n0 * CN[g, l, 0] + n1 * CN[g, l, 1] + n2 * CN[g, l, 2], n0 * CN[f, ka, 0] + n1 * CN[f, ka, 1] + n2 * CN[f, ka, 2], n0 * CN[f, kb, 0] + n1 * CN[f, kb, 1] + n2 * CN[f, kb, 2]) < .25 * L: return INF
        d = _near(p, q, A, B, o)
        if d < best[t] - 1e-9:
            best[t] = d; s0 = CN[g, l, 0] * o[0] + CN[f, ka, 0] * o[1] + CN[f, kb, 0] * o[2]; s1 = CN[g, l, 1] * o[0] + CN[f, ka, 1] * o[1] + CN[f, kb, 1] * o[2]; s2 = CN[g, l, 2] * o[0] + CN[f, ka, 2] * o[1] + CN[f, kb, 2] * o[2]; s = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2) + 1e-12
            dn[t] = math.sqrt((s0 / s - CN[f, k, 0]) ** 2 + (s1 / s - CN[f, k, 1]) ** 2 + (s2 / s - CN[f, k, 2]) ** 2); dt[t] = su[f] * math.sqrt((UV[g, l, 0] * o[0] + UV[f, ka, 0] * o[1] + UV[f, kb, 0] * o[2] - UV[f, k, 0]) ** 2 + (UV[g, l, 1] * o[0] + UV[f, ka, 1] * o[1] + UV[f, kb, 1] * o[2] - UV[f, k, 1]) ** 2)
    if not has[0] and not has[1]: return INF
    if g1 >= 0 and not (has[0] and has[1]) and not _same(fs[g0], ks[g0], fs[g1], ks[g1], UV, CN, key, su): return INF     # one side would lose its last face here
    r = math.sqrt(ar / 2); c = 0.0
    for t in range(2):
        if has[t]: c = max(c, best[t], .30 * r * dn[t], .6 * dt[t])
    if w >= 0:
        x, y, z = P[w, 0] - q[0], P[w, 1] - q[1], P[w, 2] - q[2]; a, b, d = p[0] - q[0], p[1] - q[1], p[2] - q[2]; s = min(1.0, max(0.0, (a * x + b * y + d * z) / (x * x + y * y + z * z + 1e-30))); c = max(c, math.sqrt((a - s * x) ** 2 + (b - s * y) ** 2 + (d - s * z) ** 2))
    return c


@nb.njit(cache=True)
def _best(u, P, F, UV, CN, key, su, live, head, nxt, acc, care, fs, ks, take):
    n = _ring(u, F, live, head, nxt, fs, ks); b = INF; bv = -1
    if n <= 0: return b, bv
    for i in range(n):
        for j in (1, 2):
            v = F[fs[i], (ks[i] + j) % 3]; c = _cost(u, v, P, F, UV, CN, key, su, live, head, nxt, fs, ks, n, take)
            if c < INF:
                c = (c + acc[u]) * care[u] + 4e-4 * math.sqrt((P[u, 0] - P[v, 0]) ** 2 + (P[u, 1] - P[v, 1]) ** 2 + (P[u, 2] - P[v, 2]) ** 2)
                if c < b: b = c; bv = v
    return b, bv


@nb.njit(cache=True)
def _run(P, F, UV, CN, key, su, seen, care, target, tol):
    m, nv = len(F), len(P); live = np.ones(m, np.bool_); head = np.full(nv, -1, np.int64); tail = np.full(nv, -1, np.int64); nxt = np.full(3 * m, -1, np.int64); acc = np.zeros(nv); ver = np.zeros(nv, np.int64); gone = np.zeros(nv, np.bool_); fs = np.zeros(96, np.int64); ks = np.zeros(96, np.int64); take = np.zeros(96, np.int64); left = 0; worst = 0.0
    for f in range(m):
        left += seen[f]
        for k in range(3):
            v = F[f, k]; c = 3 * f + k
            if head[v] < 0: head[v] = c
            else: nxt[tail[v]] = c
            tail[v] = c
    H = [(INF, 0, 0)]
    for u in range(nv):
        c, v = _best(u, P, F, UV, CN, key, su, live, head, nxt, acc, care, fs, ks, take)
        if v >= 0: heapq.heappush(H, (c, u, 0))
    while len(H) and left > target:
        c, u, w = heapq.heappop(H)
        if c >= INF: break
        if gone[u] or ver[u] != w: continue
        d, v = _best(u, P, F, UV, CN, key, su, live, head, nxt, acc, care, fs, ks, take)
        if v < 0: continue
        if d > c + 1e-7: heapq.heappush(H, (d, u, w)); continue
        if d > tol: break
        n = _ring(u, F, live, head, nxt, fs, ks); e = _cost(u, v, P, F, UV, CN, key, su, live, head, nxt, fs, ks, n, take); g = [-1, -1]; l = [0, 0]; j = 0
        for i in range(n):
            for k in range(3):
                if F[fs[i], k] == v: g[j] = fs[i]; l[j] = k; j += 1
        for i in range(n):
            f = fs[i]
            if f == g[0] or f == g[1]: continue
            t = take[i]; k = ks[i]; F[f, k] = v
            for a in range(2): UV[f, k, a] = UV[g[t], l[t], a]
            for a in range(3): CN[f, k, a] = CN[g[t], l[t], a]
        for t in range(j): live[g[t]] = False; left -= seen[g[t]]
        nxt[tail[v]] = head[u]; tail[v] = tail[u]; gone[u] = True; acc[v] = max(acc[v], e + acc[u]); care[v] = max(care[v], care[u]); worst = max(worst, (e + acc[u]) * care[u]); n = _ring(v, F, live, head, nxt, fs, ks)
        if n < 0: break
        todo = {v}
        for i in range(n):
            for k in range(3): todo.add(F[fs[i], k])
        for x in todo:
            ver[x] += 1; a, b = _best(x, P, F, UV, CN, key, su, live, head, nxt, acc, care, fs, ks, take)
            if b >= 0: heapq.heappush(H, (a, x, ver[x]))
    return live, left, worst


class Spy(Q):
    """A few points of a material that tell whether it asks for their place in the drawing."""
    asked = False

    @property
    def uv(s): s.asked = True; return s._uv

    @uv.setter
    def uv(s, v): s._uv = v


def reads(mat, n=48):
    """Does the drawing of this material depend on uv? In doubt: yes."""
    r = np.random.default_rng(1); u = lambda *k: r.random(k).astype(np.float32); N = u(n, 3) - .5; N /= np.linalg.norm(N, axis=1, keepdims=True); q = Spy(u(n, 3) * 2, N, N, u(n, 2), u(n), u(n), u(n), u(n) * 9); q.asked = False
    try: mat.f(q)
    except Exception: return True
    return q.asked


def thin(m, target, vis=None, tol=.012, hidden=.15, say=True):
    """→ the mesh with about `target` triangles that are seen (more, when that would show by more than tol)."""
    F = m.w.astype(np.int64).copy(); ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); seen = np.ones(len(F), bool) if vis is None else vis > 0; n0 = int(seen.sum()); m.keep(ok); F = F[ok]; seen = seen[ok]; nv = int(F.max()) + 1; at = np.zeros(nv, np.int64); at[F.ravel()] = m.tri.ravel(); P = m.V[at].astype(np.float64)
    U = m.uv.astype(np.float64).copy(); a, b = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]; au = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2; s = np.zeros(len(m.mats))
    for i in range(len(s)): k = (m.mat == i) & (au > 1e-12); s[i] = math.sqrt(m.area[k].sum() / au[k].sum()) if k.any() else 0.0          # metres for one step in the drawing of this material
    s = np.where([x.f is not None and reads(x) for x in m.mats], s, 0.0); su = s[m.mat]; k = m.smooth > 0; r = np.abs(m.uv - np.round(m.uv)).max((1, 2)) + np.abs(m.uv).max((1, 2)) > 1.001; r = np.bincount(m.smooth[k], r[k]) == 0; su[k] = np.where(r[m.smooth[k]], 0.0, su[k])          # (bars whose drawing begins anew on every facet)
    g, i = np.unique(m.smooth[k], return_index=True); m.rnd = m.rnd.copy(); m.rnd[k] = m.rnd[k][i][np.searchsorted(g, m.smooth[k])]          # one smooth surface is one piece
    key = np.unique(np.column_stack([m.mat, np.round(m.rnd * 1e6)]).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1).astype(np.int64); care = np.full(nv, hidden); care[np.unique(F[seen])] = 1.0; firm = np.array([getattr(x, 'firm', 1.0) for x in m.mats])[m.mat]; [np.maximum.at(care, F[seen & (firm == v)].ravel(), v) for v in np.unique(firm) if v > 1]; C = m.cn.astype(np.float64).copy(); live, left, worst = _run(P, F, U, C, key, su, seen.astype(np.int64), care, target, tol)
    n1 = len(F); m.keep(live); m.w = F[live]; m.tri = at[m.w]; m.uv = U[live]; T = m.V[m.tri]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); L = np.linalg.norm(n, axis=1) + 1e-20; m.area = L / 2; m.fn = n / L[:, None]; m.cn = np.where(m.smooth[:, None, None] > 0, C[live], m.fn[:, None]); m.poly = np.arange(len(m.tri))
    if say: print(f'  {m.name}: {n0} of {n1} triangles seen → {left}, nothing moved by more than {worst * 1000:.1f} mm', flush=True)
    return m
