"""Rider generator A, part 17: clean game meshes for helmet shells.

The outside of a helmet is star-shaped, so it can be meshed on a flat map of directions. The map is stereographic and keeps angles, so a
Delaunay triangulation of the plane is a good one of the surface too. Openings and crease lines are traced on the distance field and become fixed
edges; one half is triangulated and mirrored. Vents are closed wells, so nobody can look through the shell and every edge is exact.
"""
import numpy as np
from rider_a_sdf import *
from rider_a_garment import ray_hit


def unit(a): return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-20)


def upper(q, closed):
    """Parts of a polyline with q[:, 1] > 0, cut exactly on the axis. Returns [(points, closed)]."""
    s = q[:, 1] > 0
    if s.all(): return [(q[:-1] if closed else q, closed)]
    if not s.any(): return []
    if closed: k = int(np.argmax(~s)); q = np.roll(q[:-1], -k, 0); q = np.vstack([q, q[:1]]); s = q[:, 1] > 0
    out, cur = [], []
    for i in range(len(q)):
        if i and s[i] != s[i - 1]:
            t = q[i - 1, 1] / (q[i - 1, 1] - q[i, 1]); x = np.array([q[i - 1, 0] + t * (q[i, 0] - q[i - 1, 0]), 0.0])
            if s[i]: cur = [x]
            else: out.append((np.array(cur + [x]), False)); cur = []
        if s[i]: cur.append(q[i])
    if len(cur) > 1: out.append((np.array(cur), False))
    return out


def dense(P, closed, h=.001, soft=3):
    """Even 1 mm steps along a 3D polyline, smoothed `soft` times; end points stay."""
    Q = np.vstack([P, P[:1]]) if closed else P; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]); n = max(int(L[-1] / h), 3); t = np.linspace(0, L[-1], n, endpoint=not closed); X = np.stack([np.interp(t, L, Q[:, k]) for k in range(3)], 1)
    for _ in range(soft):
        if closed: X = .5 * X + .25 * (np.roll(X, 1, 0) + np.roll(X, -1, 0))
        else: X[1:-1] = .5 * X[1:-1] + .25 * (X[2:] + X[:-2])
    return X


def sparse(X, closed, s, turn=.60):
    """Picks points from a dense polyline: one per s metres plus one per `turn` radians of bending."""
    Q = np.vstack([X, X[:1]]) if closed else X; d = np.diff(Q, axis=0); l = np.linalg.norm(d, axis=1); u = d / np.maximum(l, 1e-12)[:, None]; k = 4; a = np.zeros(len(l))
    v = np.stack([np.convolve(np.pad(u[:, i], k, mode='wrap' if closed else 'edge'), np.ones(2 * k + 1) / (2 * k + 1), 'valid') for i in range(3)], 1); v = unit(v); c = np.einsum('ij,ij->i', v, np.roll(v, -1, 0)); a = np.arccos(np.clip(c, -1, 1)); a[-1] = a[-1] if closed else 0
    m = np.concatenate([[0], np.cumsum(l / s + a / turn)]); n = max(int(round(m[-1])), 3 if closed else 1); t = np.linspace(0, m[-1], n + 1); t = t[:-1] if closed else t; return np.stack([np.interp(t, m, Q[:, i]) for i in range(3)], 1)


class Dome:
    """f: outer surface, symmetric about y = 0; c: a point it is star-shaped from. top: largest angle from the zenith that is looked at."""
    def __init__(self, f, c, far=.26, cell=.0125, top=2.7):
        self.f, self.c, self.far = f, np.asarray(c, float), far; self.a, self.b = np.arange(-top, top, cell), np.arange(-4.5 * cell, top, cell); A, B = np.meshgrid(self.a, self.b, indexing='ij'); self.G = self.at(self.dirs(np.stack([A.ravel(), B.ravel()], 1))); self.shape = A.shape

    # directions ↔ the map used for tracing (angle from the zenith) and ↔ the plane used for triangulating
    def dirs(self, q): t = np.linalg.norm(q, axis=1); k = np.where(t > 1e-9, np.sin(t) / np.maximum(t, 1e-9), 1); return np.stack([q[:, 0] * k, q[:, 1] * k, np.cos(t)], 1)
    def at(self, D): return ray_hit(self.f, np.repeat(self.c[None], len(D), 0), D, self.far)
    def plane(self, P): d = unit(P - self.c); return d[:, :2] / np.maximum(1 + d[:, 2:], 1e-6)
    def lift(self, p): r = (p * p).sum(1); D = np.stack([2 * p[:, 0], 2 * p[:, 1], 1 - r], 1) / (1 + r)[:, None]; X = self.at(D); X[np.abs(p[:, 1]) < 1e-7, 1] = 0; return X

    def trace(self, g, level=0.0, keep=None, soft=3):
        """Dense 3D lines on the left half where g(position) = level: [(points, closed)]."""
        from skimage.measure import find_contours
        F = np.asarray(g(self.G.astype(F32)), float).reshape(self.shape); out = []
        for c in find_contours(F, level):
            q = np.stack([np.interp(c[:, 0], np.arange(len(self.a)), self.a), np.interp(c[:, 1], np.arange(len(self.b)), self.b)], 1)
            for r, cl in upper(q, bool(np.allclose(c[0], c[-1]))):
                X = dense(self.at(self.dirs(r)), cl, soft=soft)
                if keep is None: out.append((X, cl)); continue
                k = keep(X.astype(F32)); i = int(np.argmin(k)) if cl else 0
                if k.all(): out.append((X, cl)); continue
                if cl: X, k = np.roll(X, -i, 0), np.roll(k, -i)
                e = np.flatnonzero(np.diff(np.concatenate([[0], k.astype(int), [0]]))); out += [(X[a:b], False) for a, b in zip(e[::2], e[1::2]) if b - a > 6]
        return out

    def build(self, openings, lines, rim, fill=.014):
        """openings: {name: (field, spacing)}; lines: [(field, levels, keep, spacing)]; rim: (field, spacing), positive above the lower edge.
        Returns vertices, triangles and per triangle the name of the opening it lies in ('' = shell)."""
        import bpy; from mathutils import Vector; from mathutils.geometry import delaunay_2d_cdt
        pts, E, solid = [], [], []
        def add(X, cl, s):
            Y = sparse(X, cl, s); p = self.plane(Y); on = np.abs(Y[:, 1]) < 1e-5; p[on, 1] = 0; k, n = len(pts), len(p); pts.extend(p); E.extend((k + i, k + (i + 1) % n) for i in range(n if cl else n - 1)); solid.append(X); return p
        own = [(add(X, cl, rim[1]), '') for X, cl in self.trace(rim[0], soft=80)]; own = [max(own, key=lambda o: np.ptp(o[0][:, 0]))]; mouths = [(add(X, cl, s), k) for k, (g, s) in openings.items() for X, cl in self.trace(g)]; hard = np.vstack(solid)
        from scipy.spatial import cKDTree; tr = cKDTree(hard)
        for g, levels, keep, s in lines:
            for lv in levels: [add(X, cl, s) for X, cl in self.trace(g, lv, lambda P: keep(P) & (tr.query(P)[0] > .0032))]
        inside = lambda p, ring: poly2(p[:, 0].astype(F32), p[:, 1].astype(F32), ring) < 0
        x0, x1 = own[0][0][:, 0].min(), own[0][0][:, 0].max(); q = np.array(pts); ax = [int(i) for i in np.flatnonzero(q[:, 1] == 0) if x0 - 1e-9 <= q[i, 0] <= x1 + 1e-9]; ax.sort(key=lambda i: q[i, 0])      # the symmetry line runs through the ends of all cut lines
        for a, b in zip(ax[:-1], ax[1:]):
            u, w = q[a, 0], q[b, 0]; Q = self.lift(np.stack([np.linspace(u, w, 9), np.zeros(9)], 1)); n = max(int(round(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() / fill)), 1); k = len(pts); pts.extend((t, 0.0) for t in np.linspace(u, w, n + 1)[1:-1]); c = [a] + list(range(k, k + n - 1)) + [b]; E.extend(zip(c[:-1], c[1:]))
        d = fill / .135; n = int(4 * np.pi / (.866 * d * d)); i = np.arange(n) + .5; z = 1 - 2 * i / n; phi = np.pi * (1 + 5 ** .5) * i; D = np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], 1); D = D[(D[:, 1] > .5 * d) & (z > -.9)]      # spiral points as filling
        X = self.at(D); p = self.plane(X); ok = inside(p, own[0][0]) & (cKDTree(np.vstack(solid)).query(X)[0] > .56 * fill)
        for r, _ in mouths: ok &= ~inside(p, r)
        pts.extend(p[ok]); r = delaunay_2d_cdt([Vector((float(a), float(b))) for a, b in pts], E, [], 0, 1e-6); p = np.array([tuple(v) for v in r[0]]); T = np.array(r[2]); a = p[T]; w = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])
        T[w < 0] = T[w < 0][:, ::-1]; T = T[np.abs(w) > 1e-9]; c = p[T].mean(1); m = inside(c, own[0][0]); T, c = T[m], c[m]; tag = np.full(len(T), '', dtype='U12')
        for q, name in mouths: tag[inside(c, q)] = name
        V = self.lift(p); T, tag = collapse(V, T, tag, p[:, 1] == 0); n = len(V); mid = np.abs(p[:, 1]) < 1e-7; M = np.where(mid, np.arange(n), np.arange(n) + n); V = np.vstack([V, V * [1, -1, 1]]); T = np.vstack([T, M[T][:, ::-1]]); tag = np.concatenate([tag, tag]); u, i = np.unique(T, return_inverse=True); return V[u], i.reshape(T.shape), tag


def collapse(V, T, tag, axis, tiny=.0030):
    """Removes edges shorter than `tiny`, never moving a vertex of an opening or off the symmetry line, and never flipping a triangle."""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); g = np.tile(tag, 3); key = np.sort(E, 1); o = np.lexsort(key.T[::-1]); k, g = key[o], g[o]; same = (k[1:] == k[:-1]).all(1); rank = axis.astype(int)
    diff = same & (g[1:] != g[:-1]); lone = np.ones(len(k), bool); lone[1:] &= ~same; lone[:-1] &= ~same; rank[np.unique(np.concatenate([k[1:][diff], k[lone & ~axis[k].all(1)]]))] += 2; nrm_ = lambda t: np.cross(V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]])
    for _ in range(200):
        E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); l = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1); done = False
        for i in np.argsort(l, kind='stable'):
            if l[i] >= tiny: break
            a, b = E[i]; a, b = (a, b) if rank[a] >= rank[b] else (b, a)
            if rank[b] >= 2 or (rank[b] == 1 and rank[a] not in (1, 3)): continue
            m = (T == b).any(1); t = T[m]; u = np.where(t == b, a, t); live = (u[:, 0] != u[:, 1]) & (u[:, 1] != u[:, 2]) & (u[:, 2] != u[:, 0]); n0, n1 = unit(nrm_(t[live])), unit(nrm_(u[live]))
            if len(n1) and np.einsum('ij,ij->i', n0, n1).min() < .3 and l[i] > .0004: continue
            T = T.copy(); T[m] = u; T, tag = np.delete(T, np.flatnonzero(m)[~live], 0), np.delete(tag, np.flatnonzero(m)[~live]); done = True; break
        if not done: break
    return T, tag


def border(T):
    """Edges with a triangle on one side only, in the direction of that triangle."""
    d = {(int(t[i]), int(t[(i + 1) % 3])) for t in T for i in range(3)}; return np.array(sorted((a, b) for a, b in d if (b, a) not in d))


def loops(E):
    """Chains border edges into closed loops of vertices."""
    nx = {}; [nx.setdefault(a, []).append(b) for a, b in E.tolist()]; out = []
    while nx:
        a = min(nx); L = [a]
        while True:
            b = nx[L[-1]].pop(0)
            if not nx[L[-1]]: del nx[L[-1]]
            if b == a or b not in nx: break
            L.append(b)
        out.append(np.array(L))
    return out


class Parts:
    """Collects ready-made surfaces with their own UV (metres, one island per call)."""
    def __init__(self): self.V, self.T, self.N, self.uv, self.n, self.off = [], [], [], [], 0, 0
    def add(self, V, T, N, uv): self.V.append(V); self.T.append(np.asarray(T) + self.n); self.N.append(N); self.uv.append(uv[np.asarray(T)] + [self.off, 0]); self.n += len(V); self.off += np.ptp(uv[:, 0]) + .01
    def out(self): return dict(V=np.vstack(self.V), T=np.vstack(self.T), N=np.vstack(self.N), uvc=np.concatenate(self.uv))


def wall(parts, V, L, n0, depth, inset=0.0, bevel=.35, down=None):
    """Strip from the closed loop L (counter-clockwise round the opening, seen from outside) into the shell. Returns the lower edge."""
    A = V[L]; t = unit(np.roll(A, -1, 0) - np.roll(A, 1, 0)); side = unit(np.cross(n0, t)); B = A + side * inset + (down if down is not None else -n0) * depth; k = len(L); I = np.append(np.arange(k), 0); X = np.vstack([A[I], B[I]]); j = np.arange(k); q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A[I], axis=0), axis=1))])
    T = np.vstack([np.stack([j, j + 1, j + 2 + k], 1), np.stack([j, j + 2 + k, j + 1 + k], 1)]); N = unit(np.vstack([(side + n0 * bevel)[I], side[I]])); parts.add(X, T, N, np.column_stack([np.concatenate([q, q]), np.repeat([0, np.linalg.norm(B - A, axis=1).mean()], k + 1)])); return B


def strip(parts, A, B):
    """Quads between two closed loops of equal length; visible from the side where A runs counter-clockwise round B."""
    k = len(A); I = np.append(np.arange(k), 0); j = np.arange(k); X = np.vstack([A[I], B[I]]); T = np.vstack([np.stack([j, j + 1, j + 2 + k], 1), np.stack([j, j + 2 + k, j + 1 + k], 1)])
    N = vnormals(X, T); m = unit(N[[0, k + 1]] + N[[k, 2 * k + 1]]); N[[0, k + 1]] = N[[k, 2 * k + 1]] = m; q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A[I], axis=0), axis=1))]); parts.add(X, T, N, np.column_stack([np.concatenate([q, q]), np.repeat([0, np.linalg.norm(B - A, axis=1).mean()], k + 1)]))


def well(parts, V, T, normal, depth, inset=.0008):
    """Closed recess under the triangles T of one opening: wall and floor."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    _, c = connected_components(coo_matrix((np.ones(3 * len(T)), (np.repeat(T[:, 0], 3), T.ravel())), (len(V), len(V))), False)
    for i in np.unique(c[T[:, 0]]):                                                                # left and right one, or the single one in the middle
        F = T[c[T[:, 0]] == i]; L = max(loops(border(F)), key=len); u = np.unique(F); X = V[u] - normal(V[u]) * depth; B = wall(parts, V, L, normal(V[L]), depth, inset); X[np.searchsorted(u, L)] = B; N = normal(V[u])
        n = unit(N.mean(0)[None])[0]; e = unit(np.cross([0, 0, 1.0] if abs(n[2]) < .8 else [1.0, 0, 0], n)[None])[0]; g = np.cross(n, e); parts.add(X, np.searchsorted(u, F), N, np.column_stack([X @ e, X @ g]))
