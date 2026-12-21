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
    slack_l / slack_c: extra length along / around per vertex; pin: per-vertex spring towards the template (1/s^2), inf = fixed."""
    def __init__(self, m, pattern, axial, slack_l, slack_c, pin, grid, thick=0.002, levels=2, seed=1, noise=0.0015, target=None):
        self.f = Fine(m.Q, len(m.V), levels); self.m = m; self.grid = grid; self.thick = thick; self.levels = levels; rng = np.random.default_rng(seed)
        tgt = m.V if target is None else target; self.data = []
        P, X, a, sl, sc, p = pattern, tgt, axial, slack_l, slack_c, np.where(np.isfinite(pin), pin, 1e9); th = np.broadcast_to(thick, len(m.V)).astype(float)
        for l in range(levels):
            c, b = self.f.steps[l]; P, X = c @ P, c @ X; a, sl, sc, p, th = (b @ v for v in (a, sl, sc, p, th)); self.data.append((P, X, a, sl, sc, p, th))
        nz = rng.normal(size=(len(self.data[0][0]), 3)); A = abs(self.f.steps[0][0] @ self.f.steps[0][0].T); A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for _ in range(6): nz = A @ nz
        self.x = self.data[0][1] + nz / nz.std() * noise; self.level = 0

    def setup(self, l, stretch, shear, bend, bend_curv):
        P, X, a, sl, sc, p, th = self.data[l]; Q = self.f.Qs[l + 1]; S, D, B = links(Q)
        def rest(e):
            d = P[e[:, 0]] - P[e[:, -1]]; L = np.linalg.norm(d, axis=1); c2 = np.clip(np.abs(a[e[:, 0]] - a[e[:, -1]]) / (L + 1e-9), 0, 1) ** 2; k = lambda s: .5 * (s[e[:, 0]] + s[e[:, -1]]); return L, k(sl) * c2 + k(sc) * (1 - c2)
        L1, k1 = rest(S); L2, k2 = rest(D); Lb, kb = rest(B)
        flat = np.linalg.norm(P[B[:, 0]] - P[B[:, 1]], axis=1) + np.linalg.norm(P[B[:, 1]] - P[B[:, 2]], axis=1); Lb = Lb * bend_curv + flat * (1 - bend_curv)
        ij = np.concatenate([S, D, B[:, [0, 2]]]); L = np.concatenate([L1 * k1, L2 * k2, Lb * kb]); al = np.concatenate([np.full(len(S), stretch), np.full(len(D), shear), np.full(len(B), 1.0)])
        alc = np.concatenate([np.full(len(S), stretch), np.full(len(D), shear), np.full(len(B), bend)])
        # colour-free Gauss-Seidel: a fixed random order avoids directional bias
        o = np.random.default_rng(3).permutation(len(ij)); return ij[o], L[o], al[o], alc[o], Q, X, p, th

    def run(self, steps, level=None, dt=1 / 600, stretch=0.0, shear=2e-7, bend=1e-6, bend_curv=.3, mu=.35, damp=.004, g=(0, 0, -9.81), self_col=True, pressure=0.0):
        if level is not None and level > self.level: self.x = self.f.steps[level][0] @ self.x; self.level = level
        l = self.level; ij, L, al, alc, Q, X, p, th = self.setup(l, stretch, shear, bend, bend_curv); fix = p > 1e6; x = N.F(self.x); x[fix] = X[fix]; v = np.zeros_like(x); w = np.where(fix, 0., 1.)
        tri = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]); e = np.median(np.linalg.norm(X[Q[:, 0]] - X[Q[:, 1]], axis=1))
        N.cloth(x, v, w, ij, L, al, alc, self.grid, th, tri, steps, dt=dt, g=g, damp=damp, mu=mu, self_t=e * .85 if self_col else 0, self_every=4 if self_col else 0, pressure=pressure, pin=X, pink=np.where(fix, 0, p), selfr=self.data[l][0])
        self.x = x.astype(float); self.speed = float(np.sqrt((v ** 2).sum(1)).mean()); return self

    def coarse(self, reg=0.02):
        """Best low-poly vertices: least squares fit of the bilinear coarse surface to the fine one."""
        from scipy.sparse.linalg import splu
        n = len(self.m.V); B = sparse.identity(n, format='csr')
        for l in range(self.level + 1): B = self.f.steps[l][1] @ B
        x = self.x; X0 = x[:n]; A = (B.T @ B + reg * sparse.identity(n)).tocsc(); return splu(A).solve(B.T @ x + reg * X0)
