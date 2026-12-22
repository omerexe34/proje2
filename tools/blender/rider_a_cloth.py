"""Rider generator A, part 8: drapes a garment template over the body (XPBD cloth, coarse to fine) to get real folds."""
import numpy as np
from scipy import sparse
import rider_a_native as N
from rider_a_mesh import Fine, quad_normals


def links(Q):
    """structural edges, shear diagonals and bending pairs (across every interior edge) of a quad mesh"""
    E = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]); opp = np.concatenate([np.stack([Q[:, (i + 3) % 4], Q[:, (i + 2) % 4]], 1) for i in range(4)])
    sw = E[:, 0] > E[:, 1]; Es = np.where(sw[:, None], E[:, ::-1], E); Os = np.where(sw[:, None], opp[:, ::-1], opp)
    o = np.lexsort((Es[:, 1], Es[:, 0])); Es, Os = Es[o], Os[o]; same = np.all(Es[1:] == Es[:-1], 1); U = Es[np.concatenate([[True], ~same])]
    i = np.where(same)[0]; mid = Es[i]; bend = np.concatenate([np.stack([Os[i, 0], mid[:, 0], Os[i + 1, 0]], 1), np.stack([Os[i, 1], mid[:, 1], Os[i + 1, 1]], 1)])
    _, k = np.unique(np.sort(bend[:, [0, 2]], 1), axis=0, return_index=True)
    return U, np.concatenate([Q[:, [0, 2]], Q[:, [1, 3]]]), bend[np.sort(k)]


class Drape:
    """m: coarse template (rest pose); pattern: vertex positions that define the cut (rest lengths); axial: arc length along the limb per vertex;
    mix: share of the target (posed) in the rest lengths, 0 = cut for standing, 1 = cut for riding; slack_l / slack_c: extra length along / around per vertex; pin: per-vertex spring towards the template (1/s^2), inf = fixed."""
    def __init__(self, m, pattern, axial, slack_l, slack_c, pin, grid, thick=0.002, levels=2, seed=1, noise=0.0015, target=None, mix=0.0):
        self.f = Fine(m.Q, len(m.V), levels); self.m = m; self.grid = grid; self.thick = thick; self.levels = levels; rng = np.random.default_rng(seed)
        tgt = m.V if target is None else target; self.data = []; self.mix = mix; self.cut = []
        P, X, a, sl, sc, p = pattern, tgt, axial, slack_l, slack_c, np.where(np.isfinite(pin), pin, 1e9); th = np.broadcast_to(thick, len(m.V)).astype(float)
        for l in range(levels):
            c, b = self.f.steps[l]; P, X = c @ P, c @ X; a, sl, sc, p, th = (b @ v for v in (a, sl, sc, p, th)); self.data.append((P, X, a, sl, sc, p, th)); self.cut.append(X)
        nz = rng.normal(size=(len(self.data[0][0]), 3)); A = abs(self.f.steps[0][0] @ self.f.steps[0][0].T); A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for _ in range(6): nz = A @ nz
        self.x = self.data[0][1] + nz / nz.std() * noise; self.level = 0

    def setup(self, l, stretch, shear, bend, bend_curv):
        P, X, a, sl, sc, p, th = self.data[l]; Q = self.f.Qs[l + 1]; S, D, B = links(Q); R, q = self.cut[l], self.mix; dist = lambda i, j: (1 - q) * np.linalg.norm(P[i] - P[j], axis=1) + (q * np.linalg.norm(R[i] - R[j], axis=1) if q else 0)
        def rest(e):
            L = dist(e[:, 0], e[:, -1]); c2 = np.clip(np.abs(a[e[:, 0]] - a[e[:, -1]]) / (np.linalg.norm(P[e[:, 0]] - P[e[:, -1]], axis=1) + 1e-9), 0, 1) ** 2; k = lambda s: .5 * (s[e[:, 0]] + s[e[:, -1]]); return L, k(sl) * c2 + k(sc) * (1 - c2)
        L1, k1 = rest(S); L2, k2 = rest(D); Lb, kb = rest(B)
        flat = dist(B[:, 0], B[:, 1]) + dist(B[:, 1], B[:, 2]); Lb = Lb * bend_curv + flat * (1 - bend_curv)
        ij = np.concatenate([S, D, B[:, [0, 2]]]); L = np.concatenate([L1 * k1, L2 * k2, Lb * kb]); al = np.concatenate([np.full(len(S), stretch), np.full(len(D), shear), np.full(len(B), 1.0)])
        alc = np.concatenate([np.full(len(S), stretch), np.full(len(D), shear), np.full(len(B), bend)])
        # colour-free Gauss-Seidel: a fixed random order avoids directional bias
        o = np.random.default_rng(3).permutation(len(ij)); return ij[o], L[o], al[o], alc[o], Q, X, p, th

    def bend(self, W, M0, M1, X, grid):
        """Carries the cloth along when the body moves from pose M0 to M1 (skinning weights W, new target X, new collider)."""
        from rider_a_skin import lbs, unlbs
        w, x = W, X; new = []
        for l in range(self.levels):
            c, b = self.f.steps[l]; w, x = b @ w, c @ x; new.append(self.data[l][:1] + (x,) + self.data[l][2:])
            if l == self.level: self.x = lbs(unlbs(self.x, w, M0), w, M1)
        self.data, self.grid = new, grid

    def run(self, steps, level=None, dt=1 / 600, stretch=0.0, shear=2e-7, bend=1e-6, bend_curv=.3, mu=.35, damp=.004, g=(0, 0, -9.81), self_col=True, pressure=0.0):
        if level is not None and level > self.level: self.x = self.f.steps[level][0] @ self.x; self.level = level
        l = self.level; ij, L, al, alc, Q, X, p, th = self.setup(l, stretch, shear, bend, bend_curv); fix = p > 1e6; x = N.F(self.x); x[fix] = X[fix]; v = np.zeros_like(x); w = np.where(fix, 0., 1.)
        tri = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]); e = np.median(np.linalg.norm(X[Q[:, 0]] - X[Q[:, 1]], axis=1))
        N.cloth(x, v, w, ij, L, al, alc, self.grid, th, tri, steps, dt=dt, g=g, damp=damp, mu=mu, self_t=e * .85 if self_col else 0, self_every=4 if self_col else 0, pressure=pressure, pin=X, pink=np.where(fix, 0, p), selfr=self.data[l][0])
        self.x = x.astype(float); self.speed = float(np.sqrt((v ** 2).sum(1)).mean()); return self

    def coarse(self, x, **kw): return fit(self.f, self.m, x, **kw)


def fit(f, m, x, reg=0.02, smooth=6.0):
    """Best low-poly vertices: least squares fit of the bilinear coarse surface to the fine positions x. `smooth` damps what the coarse mesh is too coarse to
    follow (such folds would only show as stairs; the normal map carries them); a number, or one per vertex."""
    from scipy.sparse.linalg import splu
    n = len(m.V); B = f.B; Q = m.Q; E = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]); U, c = np.unique(np.sort(E, 1), axis=0, return_counts=True); bd = np.zeros(n, bool); bd[U[c == 1].ravel()] = True; keep = (bd[U[:, 0]] == bd[U[:, 1]]) & ((c == 1) | ~bd[U[:, 0]]); r, s_ = U.T
    i = np.concatenate([r[~bd[r]], s_[~bd[s_]], r[keep & bd[r]], s_[keep & bd[s_]]]); j = np.concatenate([s_[~bd[r]], r[~bd[s_]], s_[keep & bd[r]], r[keep & bd[s_]]]); A = sparse.coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr(); L = sparse.identity(n) - sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    return splu((B.T @ B + reg * sparse.identity(n) + L.T @ sparse.diags(np.broadcast_to(np.asarray(smooth, float), n)) @ L).tocsc()).solve(B.T @ x + reg * x[:n])
