#!/usr/bin/env python
"""Rider generator A, part 29: the open end of a trouser leg. The cloth is drawn from outside only; of its inside there was just the turned hem, 12 mm deep. Seen from behind and below (Superman, Tailwhip, Tuck)
the front of the leg was not there, and the hem hung beside the shoe like a torn strap with the ground behind it. Here the turned hem goes on as a dark funnel up the leg and is closed above the sock.
It hangs on the bones of the cloth beside it, so it can not come away from the leg; from outside nobody sees it (its back is turned there). Works on finished files too, a second time it finds nothing to do:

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


def funnel(q, knees, up=.085, n=12, gap=.004):
    """q: the trousers as `rider_a_glb.arrays` gives them; knees: their place on the left and on the right. → q with the two funnels"""
    from rider_a_mesh import top4
    nb = int(q['J'].max()) + 1
    for L, K in zip(ends(q), knees):
        P = q['V'][L]; C = P.mean(0); u = unit(K - C); a = unit(np.cross(u, [0, 1., 0])); b = np.cross(u, a); polar = lambda X: (np.arctan2((X - C) @ b, (X - C) @ a), np.linalg.norm((X - C) - ((X - C) @ u)[:, None] * u, axis=1), (X - C) @ u)
        t, r, h = polar(P); turn = np.sign(np.sum(np.angle(np.exp(1j * (np.roll(t, -1) - t))))); far, rv, hv = polar(q['V']); mine = np.flatnonzero((np.abs(hv - up) < .022) & (rv < .16) & (q['V'][:, 1] * C[1] > 0)); k = np.linspace(0, 2 * np.pi, n, endpoint=False) * turn + t[0]
        # how far the ring may stand out: nowhere between the edge and the ring does a fold of the cloth reach through the funnel
        way = np.flatnonzero((hv > .010) & (hv < up + .012) & (rv < .16) & (q['V'][:, 1] * C[1] > 0)); away = lambda x: np.abs(np.angle(np.exp(1j * (x[None] - k[:, None])))); r0 = np.array([np.interp(0, *(lambda d, i: (d[i], r[i]))(np.angle(np.exp(1j * (t - x))), np.argsort(np.angle(np.exp(1j * (t - x)))))) for x in k]); s = hv[way] / up; most = r0[:, None] + (rv[way][None] - r0[:, None]) / s[None] - gap; rad = np.where(away(far[way]) < .42, most, np.inf).min(1); rad = np.clip(rad, .45 * r0, 1.2 * r0); ring = C + u * up + rad[:, None] * (np.cos(k)[:, None] * a + np.sin(k)[:, None] * b); top = ring.mean(0)
        full = np.zeros((len(mine), nb)); np.add.at(full, (np.arange(len(mine))[:, None], q['J'][mine]), q['W'][mine]); g = 1 / (((ring[:, None] - q['V'][mine][None]) ** 2).sum(2) + 1e-5); g /= g.sum(1, keepdims=True); Wr = g @ full; Cr = g @ q['COL'][mine]
        # triangles: the edge, the ring, the lid
        m = len(L); at = np.argmin(np.abs(np.angle(np.exp(1j * (t[:, None] - k[None])))), 1); T = []
        for i in range(m):
            j = (i + 1) % m; x, y = int(at[i]), int(at[j]); T.append((i, j, m + x))
            while x != y: z = (x + 1) % n; T.append((j, m + z, m + x)); x = z
        T += [(m + i, m + (i + 1) % n, m + n) for i in range(n)]; T = np.array(T); Y = np.vstack([P, ring, top]); f = np.cross(Y[T[:, 1]] - Y[T[:, 0]], Y[T[:, 2]] - Y[T[:, 0]]); mid = Y[T].mean(1); c = C + u * up * .4; T = T if (f * unit(c - mid)).sum() > 0 else T[:, ::-1]          # it looks into the leg and out of its end
        f = np.cross(Y[T[:, 1]] - Y[T[:, 0]], Y[T[:, 2]] - Y[T[:, 0]]); N = np.zeros_like(Y); [np.add.at(N, T[:, i], f) for i in range(3)]
        # its picture: a small round spot of the turned hem (the main colour in shade, without a seam); every ring a circle in it, so that the light on it has a direction
        S = np.flatnonzero(np.isin(q['T'], L).any(1)); uv = q['UV'][q['T'][S]]; mid = uv.mean(1); d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; area = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); s0 = int(np.argmax(area)); o = mid[s0]; e = np.sqrt(area[s0]) * .22; ang = np.concatenate([t, k, [0]]); rr = np.concatenate([np.full(m, 1.), np.full(n, .55), [0]]) * e; UV = o + rr[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
        dim = np.vstack([q['COL'][L], np.column_stack([np.full((n, 3), .36), Cr[:, 3]]), [[.26, .26, .26, Cr[:, 3].mean()]]]); jn, wn = top4(np.vstack([Wr, Wr.mean(0)])); b0 = len(q['V'])
        q = dict(q, V=np.vstack([q['V'], Y]), N=np.vstack([q['N'], unit(N)]), T=np.vstack([q['T'], T + b0]), UV=np.vstack([q['UV'], UV]), COL=np.vstack([q['COL'], dim]), J=np.vstack([q['J'], q['J'][L], jn]), W=np.vstack([q['W'], q['W'][L], wn]))
    return q


def close(g):
    """On a loaded file. → triangles added"""
    from rider_a_glb import arrays, exchange, G
    j = g.j; q = arrays(g, 'Pants'); n = len(q['T'])
    if len(ends(q)) != 2: return 0
    s = j['skins'][0]; names = [j['nodes'][i]['name'] for i in s['joints']]; a = j['accessors'][s['inverseBindMatrices']]; v = j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); M = np.frombuffer(bytes(g.bin[o:o + a['count'] * 64]), '<f4').reshape(-1, 4, 4).transpose(0, 2, 1).astype(float); place = lambda n: np.linalg.inv(M[names.index(n)])[:3, 3] @ G
    q = funnel(q, [place('shinL'), place('shinR')]); exchange(g, 'Pants', [q], {}); return len(q['T']) - n


if __name__ == '__main__':
    from rider_a_glb import load, tidy
    for f in sys.argv[1:]: g = load(f); k = close(g); print(f, 'triangles added', k, k and tidy(g).save(f))
