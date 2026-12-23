"""UV maps: one piece for head and neck with much room for eyes, mouth, nose and ears (`head`, made once by build.py), and simple packing of the pieces of a part (`pack`)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu


def loops(F):
    """Border loops of a quad mesh, each as a list of points in order."""
    e = np.concatenate([F[:, [i, (i + 1) % F.shape[1]]] for i in range(F.shape[1])]); k = np.sort(e, 1); _, i, c = np.unique(k, axis=0, return_inverse=True, return_counts=True); b = e[c[i.ravel()] == 1]; nx = {}
    for x, y in b.tolist(): nx.setdefault(x, []).append(y)
    out = []
    while nx:
        s = next(iter(nx)); l = [s]; c = s
        while True:
            q = nx[c]; n = q.pop()
            if not q: del nx[c]
            if n == s: break
            l.append(n); c = n
        out.append(l)
    return out


def head(P, F, room, turns=60, say=print):
    """P points (canonical, x left, y up, z forward), F quads of head and neck without the inside of mouth and eye sockets, room(p) → wished density per point (1 = normal).
    Cut along the middle of the back of the head up to the crown, spread over the unit square with positive weights (so no triangle ever turns over), then evened out. → UV points, quads of UV points."""
    vi, f = np.unique(F, return_inverse=True); f = f.reshape(-1, 4); p = P[vi]; n = len(p); mid = np.abs(p[:, 0]) < 1e-3; lp = loops(f); base = max(lp, key=lambda l: -p[l][:, 1].mean()); bs = [v for v in base if mid[v] and p[v, 2] < p[base][:, 2].mean()][0]
    nb = {}
    for q in f:
        for i in range(4): a, b = q[i], q[(i + 1) % 4]; nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
    path = [bs]                                                                 # nape → crown → a hand's breadth above the forehead
    while True:
        c = [v for v in nb[path[-1]] if mid[v] and v not in path]
        if not c: break
        v = max(c, key=lambda q: p[q, 1] if p[path[-1], 1] < 7.5 else p[q, 2]); path.append(v)
        if p[v, 2] > .62 and p[v, 1] > 7.6: break
    # double the points of the cut: quads on the left side (x > 0) get the second set
    new = {v: n + i for i, v in enumerate(path[:-1])}; q = f.copy(); left = p[f].mean(1)[:, 0] > 0
    for v, w in new.items(): q[left & (f == v).any(1)] = np.where(q[left & (f == v).any(1)] == v, w, q[left & (f == v).any(1)])
    pp = np.concatenate([p, p[path[:-1]]]); N = len(pp); lp = loops(q); out = max(lp, key=lambda l: path[-1] in l); holes = [l for l in lp if l is not out]; say('holes', [len(l) for l in holes], 'cut', len(path))
    i = out.index(path[-1]); out = out[i:] + out[:i]                               # begins at the top middle
    if pp[out[1:6]][:, 0].sum() > 0 or out[1] in new.values(): out = [out[0]] + out[:0:-1]
    # borders: top middle → left upper corner → left lower corner → right lower corner → back. The person's right side lies left in the picture (as one sees a face).
    L = np.linalg.norm(np.diff(pp[path], axis=0), axis=1); s = np.concatenate([[0], np.cumsum(L)]); side = {v: x for v, x in zip(path, s)}; turn = s[int(np.argmin(np.abs(pp[path][:, 1] - 8.25) + 10 * (pp[path][:, 2] > .1)))]
    uv = np.zeros((N, 2)); fixed = np.zeros(N, bool); inv = {w: v for v, w in new.items()}
    ring = [v for v in out if inv.get(v, v) not in side or v in (bs, new[bs])]; rl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pp[ring], axis=0), axis=1))]); rl /= rl[-1]
    if pp[ring[len(ring) // 4], 0] > 0: ring = ring[::-1]; rl = 1 - rl[::-1]
    g = pp[ring][:, 1] - 5.62 - .55 * np.clip(-(pp[ring][:, 2] - .3), -.6, .8); g = (g - g.min()) * .16                        # the ring is a stair in the mesh: a stair in the picture too, so that no triangle is flat
    for v, x, y in zip(ring, rl, g): uv[v] = (x, y)
    for v in out:
        a = inv.get(v, v); fixed[v] = True
        if a in side:
            t = side[a]; w = 1. if v in inv else 0.                                   # second set = person's left = right edge of the picture
            if v == path[-1]: uv[v] = (.5, 1); continue
            y0 = uv[v][1] if v in (bs, new[bs]) else 0; uv[v] = (w, max(t / turn, y0)) if t <= turn else (w + (.5 - w) * (t - turn) / (s[-1] - turn), 1)
    e = uv[fixed]; uv[fixed] = np.stack([e[:, 0] + .014 * (1 - 2 * e[:, 0]) * (2 * e[:, 1] - 1) ** 2, e[:, 1] - .014 * (e[:, 1] > .5) * (2 * e[:, 0] - 1) ** 2], 1)        # a little rounded: no three border points on one line
    T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]], q[:, [1, 2, 3]], q[:, [1, 3, 0]]]); hv = N; tri = [T]
    for l in holes: a = np.array(l); tri.append(np.stack([a, np.roll(a, -1), np.full(len(a), hv)], 1)); hv += 1
    pa = np.concatenate([pp] + [pp[l].mean(0)[None] for l in holes]); T2 = np.concatenate(tri); fx = np.concatenate([fixed, np.zeros(len(holes), bool)]); dens = room(pa)
    # mean value weights in space
    I, J, X = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        o, u, w = pa[T2[:, a]], pa[T2[:, b]], pa[T2[:, c]]; du, dw = np.linalg.norm(u - o, axis=1) + 1e-9, np.linalg.norm(w - o, axis=1) + 1e-9; ang = np.arccos(np.clip(((u - o) * (w - o)).sum(1) / du / dw, -1, 1)); t = np.tan(np.clip(ang, .02, 3.0) / 2); I += [T2[:, a], T2[:, a]]; J += [T2[:, b], T2[:, c]]; X += [t / du, t / dw]
    W = coo_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(J))), shape=(hv, hv)).tocsr(); W.data = np.maximum(W.data, 1e-3); fr = np.nonzero(~fx)[0]; UV = np.zeros((hv, 2)); UV[:N] = uv; Tq = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    A3 = np.linalg.norm(np.cross(pp[Tq[:, 1]] - pp[Tq[:, 0]], pp[Tq[:, 2]] - pp[Tq[:, 0]]), axis=1) / 2 * (dens[Tq].mean(1) ** 2); best = (1e30, None); r = np.repeat(np.arange(hv), np.diff(W.indptr))
    for k in range(turns):
        d = np.asarray(W.sum(1)).ravel(); M = coo_matrix((np.concatenate([W.data, -d]), (np.concatenate([r, np.arange(hv)]), np.concatenate([W.indices, np.arange(hv)]))), shape=(hv, hv)).tocsr(); UV[fr] = splu(M[fr][:, fr].tocsc()).solve(-(M[fr][:, np.nonzero(fx)[0]] @ UV[fx]))
        a, b = UV[Tq[:, 1]] - UV[Tq[:, 0]], UV[Tq[:, 2]] - UV[Tq[:, 0]]; A2 = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2; sg = np.sign(np.median(A2)); A2 = A2 * sg; st = np.sqrt(np.maximum(A3 / A3.sum(), 1e-12) / np.maximum(A2 / np.abs(A2).sum(), 1e-9)); E = float((st ** 2 * A3).sum() / A3.sum())
        if k % 10 == 0 or k == turns - 1: say('turn', k, 'stretch', round(E, 3), 'turned over', int((A2 <= 0).sum()))
        if E < best[0]: best = (E, UV.copy())
        sv = np.bincount(Tq.ravel(), np.repeat(st * A3, 3), hv) / np.maximum(np.bincount(Tq.ravel(), np.repeat(A3, 3), hv), 1e-12); sv[N:] = 1; sv = np.where(sv <= 0, 1, sv); sv[fx] = np.maximum(sv[fx], 1e-3); W.data = W.data / np.clip(sv[W.indices] / np.exp(np.log(sv).mean()), .25, 4) ** .6
    x = np.linspace(0, 1, 2001); r = 1 + 2.4 * (np.exp(-((x - .112) / .032) ** 2) + np.exp(-((x - .888) / .032) ** 2)); c = np.concatenate([[0], np.cumsum((r[1:] + r[:-1]) / 2)]); u = best[1][:N].copy(); u[:, 0] = np.interp(u[:, 0], x, c / c[-1])          # wider ears
    a, b = u[Tq[:, 1]] - u[Tq[:, 0]], u[Tq[:, 2]] - u[Tq[:, 0]]; say('turned over in the end', int(((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) * sg <= 0).sum())); return u, q


def grid(P, F, rows):
    """UV of a strip of quads (lashes): u from the nose outwards, v = 0 at the side nearer to the middle of the eyeball … 1 at the tips."""
    vi, f = np.unique(F, return_inverse=True); f = f.reshape(-1, 4); p = P[vi]; n = len(p); l = loops(f)[0]; c = np.bincount(f.ravel(), minlength=n); k = [i for i, v in enumerate(l) if c[v] == 1]; l = l[k[0]:] + l[:k[0]]; k = [i - k[0] for i in k] + [len(l)]; side = [l[k[i]:k[i + 1]] + [l[k[i + 1] % len(l)]] for i in range(4)]
    if len(side[0]) == rows + 1: side = side[1:] + side[:1]
    a, b = side[0], side[2][::-1]                                             # the two long sides, running the same way
    if p[b][:, 2].mean() < p[a][:, 2].mean(): a, b = b, a
    if abs(p[a[0], 0]) > abs(p[a[-1], 0]): a, b = a[::-1], b[::-1]
    uv = np.full((n, 2), np.nan)
    for q, v in ((a, 0.), (b, 1.)): uv[q] = np.stack([np.linspace(0, 1, len(q)), np.full(len(q), v)], 1)
    e = np.unique(np.sort(np.concatenate([f[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0); nb = [[] for _ in range(n)]
    for x, y in e.tolist(): nb[x].append(y); nb[y].append(x)
    for s in side:
        if len(s) == rows + 1:
            g = s if s[0] in a else s[::-1]; uv[g] = np.stack([np.full(len(g), uv[g[0], 0]), np.linspace(0, 1, len(g))], 1)
    free = np.isnan(uv[:, 0]); uv[free] = .5
    for _ in range(400): uv[free] = np.array([uv[nb[i]].mean(0) for i in np.nonzero(free)[0]])
    return uv, f


def islands(fuv, n): e = np.concatenate([fuv[:, [i, (i + 1) % fuv.shape[1]]] for i in range(fuv.shape[1])]); return connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(n, n)), False)[1]


def pack(m, v, gap=.012, turn=None):
    """New UV points of a mesh: its pieces side by side in the unit square with the same number of picture points per metre everywhere. v = points of a person."""
    lab = islands(m.fuv, len(m.uv)); uv = m.uv.copy(); box = []; v = np.asarray(v)
    for l in np.unique(lab):
        i = lab == l; f = lab[m.fuv[:, 0]] == l; q, t = v[m.f[f]], uv[m.fuv[f]]; A3 = np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1).sum() / 2; d, e = t[:, 2] - t[:, 0], t[:, 3] - t[:, 1]; A2 = np.abs(d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]).sum() / 2; uv[i] = (uv[i] - uv[i].min(0)) * np.sqrt(A3 / max(A2, 1e-12)); s = uv[i].max(0)
        if s[0] > s[1] * 1.05: uv[i] = np.stack([uv[i][:, 1], s[0] - uv[i][:, 0]], 1); s = s[::-1]                       # upright
        box.append((l, s))
    box.sort(key=lambda b: -b[1][1]); tot = np.sqrt(sum(b[1][0] * b[1][1] for b in box)); best = None
    for w in np.linspace(.8, 2.2, 57) * tot:                                       # shelves
        x = y = h = 0.; pos = []
        for l, s in box:
            if x + s[0] > w and x > 0: x = 0.; y += h; h = 0.
            pos.append((l, x, y)); x += s[0] + gap * tot; h = max(h, s[1] + gap * tot)
        X = max(px + s[0] for (l, px, py), (_, s) in zip(pos, box)); Y = max(py + s[1] for (l, px, py), (_, s) in zip(pos, box)); e = max(X, Y)
        if best is None or e < best[0]: best = (e, pos)
    out = np.zeros_like(uv)
    for l, x, y in best[1]: i = lab == l; out[i] = (uv[i] + (x, y)) / best[0] * (1 - 2 * gap) + gap
    return out
