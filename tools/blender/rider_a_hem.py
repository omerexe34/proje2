#!/usr/bin/env python
"""Rider generator A, part 29: the open end of a trouser leg. The cloth is drawn from outside only; of its inside there was just the turned hem, 12 mm deep. Seen from behind and below (Superman, Tailwhip, Tuck)
the front of the leg was not there, and the hem hung beside the shoe like a torn strap with the ground behind it. Here the opening gets a dark floor, one finger's breadth inside the hem; the sock goes through it.
It hangs on the bones of the hem, so it can not come away from the leg; from above and outside nobody sees it (its back is turned there). Works on finished files too, a second time it finds nothing to do:

    python tools/blender/rider_a_hem.py assets/models/rider_baran.glb …
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-20)


def ends(q):
    """The open edges at the two ankles (left, right): point numbers in order round the leg; nothing when they are closed."""
    _, w = np.unique(np.round(q['V'], 5), axis=0, return_inverse=True); w = w.ravel(); T = w[q['T']]; ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2]); T = T[ok]; E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); V = np.concatenate([q['T'][ok][:, [0, 1]], q['T'][ok][:, [1, 2]], q['T'][ok][:, [2, 0]]]); n = w.max() + 1; back = np.isin(E[:, 0] * n + E[:, 1], E[:, 1] * n + E[:, 0]); nx = {int(a): (int(b), int(v)) for (a, b), (v, _) in zip(E[~back], V[~back])}; out = []
    while nx:
        a = next(iter(nx)); L = []
        while a in nx: a, v = nx.pop(a); L.append(v)
        out.append(np.array(L))
    low = q['V'][:, 2].min() + .05; return [L for s in (1, -1) for L in out if len(L) > 8 and q['V'][L, 1].mean() * s > .02 and q['V'][L, 2].mean() < low]


def floor(q, down=.004, out=.0008, up=.010):
    """q: the trousers as `rider_a_glb.arrays` gives them. → q with a dark floor in both openings: a fan from its middle to a ring that sits in the turned hem, a little below its edge and a little inside its cloth.
    It has points of its own (the lighter version of the hem stays what it was) and no walls: a tube up the leg stood out of the folds above the hem, and its sides, seen edge-on close behind the cloth, showed through as a dotted line."""
    from rider_a_mesh import top4
    _, w = np.unique(np.round(q['V'], 5), axis=0, return_inverse=True); w = w.ravel(); T0 = q['T']; T = w[T0]; nb = int(q['J'].max()) + 1
    for L in ends(q):
        m = len(L); edge = set(w[L].tolist()); to = []
        for i in L: near = np.array([j for j in T0[(T == w[i]).any(1)].ravel() if w[j] not in edge]); D = q['V'][near] - q['V'][i]; to.append(unit(D[np.argmin((D ** 2).sum(1))]))          # down the turned hem
        O = q['V'][L] + down * np.array(to) - out * q['N'][L]; u = unit(np.mean(to, 0)); a = unit(np.cross(u, [0, 1., 0])); b = np.cross(u, a); nx = np.roll(O, -1, 0); turn = np.sign((np.cross(O - O.mean(0), nx - O.mean(0)) @ u).sum())
        # the middle: where every side of the ring is seen from inside, however the hem is folded
        g = np.linspace(-.02, .02, 21); C = O.mean(0) + (g[:, None, None] * a + g[None, :, None] * b).reshape(-1, 3); c = C[np.argmax([(turn * (np.cross(O - x, nx - x) @ u)).min() for x in C])] - u * up
        F = np.array([(i, (i + 1) % m, m) if turn > 0 else ((i + 1) % m, i, m) for i in range(m)]); Y = np.vstack([O, c]); f = np.cross(Y[F[:, 1]] - Y[F[:, 0]], Y[F[:, 2]] - Y[F[:, 0]]); N = np.zeros_like(Y); [np.add.at(N, F[:, i], f) for i in range(3)]
        # its picture: a small round spot of the turned hem (the main colour in shade, without a seam), so that the light on it has a direction
        S = np.flatnonzero(np.isin(q['T'], L).any(1)); uv = q['UV'][q['T'][S]]; d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; area = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); s0 = int(np.argmax(area)); r = np.sqrt(area[s0]) * .22; t = np.arctan2((O - c) @ b, (O - c) @ a); UV = uv[s0].mean(0) + r * np.vstack([np.stack([np.cos(t), np.sin(t)], 1), [0, 0]])
        full = np.zeros((m, nb)); np.add.at(full, (np.arange(m)[:, None], q['J'][L]), q['W'][L]); jn, wn = top4(full.mean(0)[None]); wear = q['COL'][L][:, 3]; dim = np.vstack([np.column_stack([np.full((m, 3), .42), wear]), [.22, .22, .22, wear.mean()]]); n0 = len(q['V'])
        q = dict(q, V=np.vstack([q['V'], Y]), N=np.vstack([q['N'], unit(N)]), T=np.vstack([q['T'], F + n0]), UV=np.vstack([q['UV'], UV]), COL=np.vstack([q['COL'], dim]), J=np.vstack([q['J'], q['J'][L], jn]), W=np.vstack([q['W'], q['W'][L], wn]))
    return q


def close(g):
    """On a loaded file. → triangles added"""
    from rider_a_glb import arrays, exchange
    q = arrays(g, 'Pants'); n = len(q['T'])
    if len(ends(q)) != 2: return 0          # (closed ones have the edges of the two floors besides)
    q = floor(q); exchange(g, 'Pants', [q], {}); return len(q['T']) - n


if __name__ == '__main__':
    from rider_a_glb import load, tidy
    for f in sys.argv[1:]: g = load(f); k = close(g); print(f, 'triangles added', k, k and tidy(g).save(f))
