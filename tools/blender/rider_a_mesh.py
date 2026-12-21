"""Rider generator A, part 6: quad meshes. Scaffolds with garment topology, wrapping onto a distance field, Catmull-Clark
subdivision that remembers where every fine vertex sits inside its coarse quad (that makes baking exact), weights, UVs."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from rider_a_sdf import ev, grad, vnormals


class Quads:
    """Mesh under construction: vertices with tags, quads counter-clockwise seen from outside."""
    def __init__(self): self.v = []; self.q = []; self.tag = []; self.part = []
    def add(self, p, **t): self.v.append(np.asarray(p, float)); self.tag.append(t); return len(self.v) - 1
    def quad(self, a, b, c, d, part): self.q.append((a, b, c, d)); self.part.append(part)

    def mirrored(self, center=lambda t: t.get('mid', False)):
        """Left half → whole: mirrors in y and welds the vertices tagged mid. Returns arrays and the mirror permutation."""
        n = len(self.v); V = np.array(self.v); mid = np.array([bool(center(t)) for t in self.tag]); m = np.arange(n); m[~mid] = n + np.arange((~mid).sum())
        V[mid, 1] = 0; W = V[~mid] * [1, -1, 1]; Q = np.array(self.q); R = m[Q][:, ::-1]
        # keep corner 0 in place when reversing, so that both halves have mirrored parametrisations: (a, b, c, d) -> (b, a, d, c)
        R = m[Q][:, [1, 0, 3, 2]]
        side = np.concatenate([np.where(mid, 0, 1), -np.ones((~mid).sum(), int)]); mir = np.empty(n + (~mid).sum(), int); mir[:n] = m; mir[m[~mid]] = np.where(~mid)[0]; mir[np.where(mid)[0]] = np.where(mid)[0]
        tags = self.tag + [self.tag[i] for i in np.where(~mid)[0]]
        part = [p + 'L' if p[-1] == '_' else p for p in self.part] + [p + 'R' if p[-1] == '_' else p for p in self.part]
        return QMesh(np.vstack([V, W]), np.vstack([Q, R]), tags, np.array(part), mir, side)


class QMesh:
    def __init__(self, V, Q, tag=None, part=None, mir=None, side=None): self.V, self.Q, self.tag, self.part, self.mir, self.side = V, Q, tag, part, mir, side

    def key(self, k, default=np.nan): return np.array([t.get(k, default) for t in self.tag], float)

    def edges(self):
        E = np.concatenate([self.Q[:, [i, (i + 1) % 4]] for i in range(4)]); E.sort(1); return np.unique(E, axis=0)

    def adjacency(self, E=None):
        E = self.edges() if E is None else E; n = len(self.V); A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)); return (A + A.T).tocsr()

    def tris(self, V=None):
        """Triangulation that cuts each quad along the better diagonal. Returns (T, quad index, corner numbers)."""
        V = self.V if V is None else V; Q = self.Q; d1 = np.linalg.norm(V[Q[:, 0]] - V[Q[:, 2]], axis=1); d2 = np.linalg.norm(V[Q[:, 1]] - V[Q[:, 3]], axis=1)
        a = d1 <= d2; c = np.where(a[:, None, None], [[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]); T = np.take_along_axis(Q[:, None, :].repeat(2, 1), c, 2)
        return T.reshape(-1, 3), np.repeat(np.arange(len(Q)), 2), c.reshape(-1, 3)


def relax(m, f, iters=120, fixed=None, loops=(), planes=(), w=0.5, project=2, weight=None, h=2e-3):
    """Evens out the scaffold while keeping it on the surface f = 0.
    loops: vertex index loops that only slide along themselves; planes: (indices, point, normal) constraints."""
    n = len(m.V); E = m.edges(); A = m.adjacency(E); inl = np.zeros(n, bool); rows = []
    for L, closed in loops:
        L = np.asarray(L); inl[L] = True; k = len(L)
        for i, a in enumerate(L):
            if closed or 0 < i < k - 1: rows += [(a, L[(i - 1) % k]), (a, L[(i + 1) % k])]
            else: rows += [(a, a)]
    A = sparse.diags((~inl).astype(float)) @ A
    if rows: R = np.array(rows); A = A + sparse.coo_matrix((np.ones(len(R)), (R[:, 0], R[:, 1])), (n, n))
    A = sparse.csr_matrix(A); deg = np.asarray(A.sum(1)).ravel(); A = sparse.diags(1 / np.maximum(deg, 1e-9)) @ A
    fx = np.zeros(n, bool)
    if fixed is not None: fx[fixed] = True
    X = m.V.copy()
    for it in range(iters):
        D = A @ X - X; D[fx] = 0; X = X + w * D
        for _ in range(project):
            d = ev(f, X); g = grad(f, X, h); s = np.clip(d / np.maximum((g * g).sum(1), .1), -.02, .02); s[fx] = 0; X = X - g * s[:, None]
            for idx, p, nn in planes: nn = np.asarray(nn) / np.linalg.norm(nn); X[idx] -= ((X[idx] - p) @ nn)[:, None] * nn
        if m.mir is not None: X = 0.5 * (X + X[m.mir] * [1, -1, 1])
    m.V = X; return m


def catmull(Q, n):
    """One Catmull-Clark step as matrices. Returns (Q2, C, B, G): C smooth, B bilinear, G[q] = 3x3 grid of new indices [t][s]."""
    E = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]); Es = np.sort(E, 1); U, inv, cnt = np.unique(Es, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); m, k = len(Q), len(U)
    e = inv.reshape(4, m).T + n; fc = np.arange(m) + n + k
    a, b, c, d = Q.T; ab, bc, cd, da = e.T
    Q2 = np.concatenate([np.stack(x, 1) for x in ((a, ab, fc, da), (ab, b, bc, fc), (da, fc, cd, d), (fc, bc, c, cd))])
    G = np.stack([np.stack([a, ab, b], 1), np.stack([da, fc, bc], 1), np.stack([d, cd, c], 1)], 1)
    S = lambda r, c_, v, sh: sparse.csr_matrix((v, (r, c_)), sh)
    Fm = S(np.repeat(np.arange(m), 4), Q.ravel(), np.full(4 * m, .25), (m, n)); Mid = S(np.repeat(np.arange(k), 2), U.ravel(), np.full(2 * k, .5), (k, n))
    B = sparse.vstack([sparse.identity(n, format='csr'), Mid, Fm]).tocsr()
    bd = cnt == 1; ef = S(inv, np.tile(np.arange(m), 4), np.ones(4 * m), (k, m))                                   # edge -> faces
    Es_ = sparse.diags((~bd) * .5) @ Mid + sparse.diags((~bd) * .25) @ (ef @ Fm) + sparse.diags(bd * 1.0) @ Mid
    val = np.bincount(U.ravel(), minlength=n).astype(float); isb = np.zeros(n, bool); isb[U[bd].ravel()] = True
    VF = S(Q.ravel(), np.repeat(np.arange(m), 4), np.ones(4 * m), (n, m)); nf = np.bincount(Q.ravel(), minlength=n).astype(float); VE = S(U.ravel(), np.repeat(np.arange(k), 2), np.ones(2 * k), (n, k))
    iv = np.where(isb, 0, 1 / np.maximum(val, 1))
    Vi = sparse.diags(iv / np.maximum(nf, 1)) @ (VF @ Fm) + sparse.diags(2 * iv / np.maximum(val, 1)) @ (VE @ Mid) + sparse.diags(np.where(isb, 0, (val - 3) * iv))
    Ub = U[bd]; nb = np.bincount(Ub.ravel(), minlength=n); ok = isb & (nb == 2)                                    # boundary: (1, 6, 1) / 8
    NB = S(np.concatenate([Ub[:, 0], Ub[:, 1]]), np.concatenate([Ub[:, 1], Ub[:, 0]]), np.ones(2 * len(Ub)), (n, n))
    Vb = sparse.diags(ok * .125) @ NB + sparse.diags(ok * .75 + (isb & ~ok) * 1.0)
    return Q2, sparse.vstack([Vi + Vb, Es_, Fm]).tocsr(), B, G


class Fine:
    """levels of subdivision of a coarse quad mesh. grid[q][t][s]: fine vertex at (s, t) / k of coarse quad q."""
    def __init__(self, Q, n, levels=2):
        self.Q0 = Q; self.k = 1 << levels; C = B = sparse.identity(n, format='csr'); q = Q; g = Q[:, [0, 1, 3, 2]].reshape(-1, 2, 2); N = n; self.Qs = [Q]; self.steps = []
        for l in range(levels):
            q2, c, b, G = catmull(q, N); K = 1 << l; ng = np.empty((len(Q), 2 * K + 1, 2 * K + 1), int); q0, si, ti = self._pos(l, len(Q))
            ng[q0[:, None, None], (2 * ti)[:, None, None] + np.arange(3)[None, :, None], (2 * si)[:, None, None] + np.arange(3)[None, None, :]] = G
            C = c @ C; B = b @ B; self.steps.append((c, b)); q = q2; N = c.shape[0]; g = ng; self.Qs.append(q)
        self.C, self.B, self.Q, self.grid, self.n = C.tocsr(), B.tocsr(), q, g, N

    @staticmethod
    def _pos(l, m0):
        """coarse quad and position (s, t) of every quad of level l, in catmull()'s order"""
        q0, s, t = np.arange(m0), np.zeros(m0, int), np.zeros(m0, int)
        for _ in range(l): q0, s, t = np.tile(q0, 4), np.concatenate([2 * s, 2 * s + 1, 2 * s, 2 * s + 1]), np.concatenate([2 * t, 2 * t, 2 * t + 1, 2 * t + 1])
        return q0, s, t

    def sample(self, A, q, s, t):
        """Bilinear lookup of per-fine-vertex data A at coarse quad q, parameters s, t."""
        k = self.k; x = np.clip(s * k, 0, k - 1e-4); y = np.clip(t * k, 0, k - 1e-4); i, j = x.astype(int), y.astype(int); u, v = (x - i), (y - j); g = self.grid
        if A.ndim > 1: u, v = u[:, None], v[:, None]
        return (A[g[q, j, i]] * (1 - u) + A[g[q, j, i + 1]] * u) * (1 - v) + (A[g[q, j + 1, i]] * (1 - u) + A[g[q, j + 1, i + 1]] * u) * v


def quad_normals(V, Q):
    n = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]]); N = np.zeros_like(V)
    for i in range(4):
        for j in range(3): N[:, j] += np.bincount(Q[:, i], n[:, j], len(V))
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-20)


def harmonic(m, fixed, value, power=1, E=None, w=None):
    """Smooth interpolation of per-vertex values (n,k) given on `fixed` (bool mask) over the mesh graph."""
    A = m.adjacency(E); n = A.shape[0]; L = sparse.diags(np.asarray(A.sum(1)).ravel()) - A; K = L if power == 1 else L.T @ L
    u = np.where(~fixed)[0]; k = np.where(fixed)[0]; out = np.array(value, float); K = K.tocsr()
    if len(u): out[u] = splu(K[u][:, u].tocsc()).solve(-(K[u][:, k] @ out[k]))
    return out


def top4(W, eps=1e-3):
    """Keeps the four strongest influences. Returns (J, W) with W summing to one."""
    W = np.clip(W, 0, None); W = W / W.sum(1, keepdims=True); J = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, J, 1); w[w < eps] = 0; w /= w.sum(1, keepdims=True); J[w == 0] = 0; return J, w
