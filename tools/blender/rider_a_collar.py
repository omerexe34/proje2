"""Rider generator A, part 9d: the turned-down collar of a shirt (Baran). Two leaves of one piece of cloth from the middle of the back to their points in front, as a small clean net of their own with a place of
their own in the picture of the shirt (a corner between the charts that was empty): check cloth cut straight, a row of stitches along the edge, no rib and no shadow of the leaf itself.
The band below stays part of the shirt; what the leaves cover of it is painted plain."""
import numpy as np
from PIL import Image
from rider_a_sdf import *
from rider_a_spec import *
from rider_a_skin import *
from rider_a_top import columns, unit

TAU = 2 * np.pi; EDGE = .0026                                                                       # thickness of the edge: two layers of flannel and the lining between them


def ways(X, L, C):
    """Finds places on the garment by the angle round the neck (0 = back, + and - to the two sides) and the way down from the top of the band."""
    n, R = len(L), len(C); d = np.concatenate([np.zeros((1, n)), np.cumsum(np.linalg.norm(np.diff(X[C], axis=0), axis=2), 0)]); o = X[L].mean(0); ang = np.arctan2(X[L][:, 1] - o[1], -(X[L][:, 0] - o[0])); od = np.argsort(ang); ap = ang[od]; run = np.concatenate([ap - TAU, ap, ap + TAU])
    def on(a, w, F):
        a, w = np.broadcast_arrays(np.asarray(a, float), np.asarray(w, float)); k = np.interp(a.ravel(), run, np.arange(3 * n)); i = np.floor(k).astype(int); f = k - i; out = 0
        for cc, ww in ((od[i % n], 1 - f), (od[(i + 1) % n], f)): r = np.array([np.interp(q, d[:, c], np.arange(R)) for q, c in zip(w.ravel(), cc)]); lo = np.minimum(r.astype(int), R - 2); g = (r - lo)[:, None]; out = out + ww[:, None] * (F[C[lo, cc]] * (1 - g) + F[C[lo + 1, cc]] * g)
        return out.reshape(a.shape + (-1,))
    return on, d, ang


def leaves(X, N, Q, loop, W, back, tip, M=15):
    """→ dict(V, N, T, S (cloth coordinates in metres: along from the middle of the back, down from the fold), W, shade, edge (outline in cloth coordinates), hide (per point of the garment: covered), dark (the shadow that the edge throws on the shirt))"""
    from scipy.spatial import cKDTree
    L, q, c = loop; C, _ = columns(Q, q, c, 60); on, d, ang = ways(X, L, C); kd = cKDTree(X); out = dict(V=[], N=[], T=[], S=[], W=[], shade=[]); k0 = 0; u = np.linspace(0, 1, M + 1) ** .92; edge = None
    ln = np.interp(u, [0, .30, .62, .86, 1], [back, back, back * 1.10, tip * .88, tip]); t_ = np.array([0, .16, .38, .64, .86, 1.0]); bulge = np.array([0, 1.5, 2.0, 1.5, .6, 0]) * 1e-3
    for side in (1, -1):
        at, ab = side * u * 2.90, side * u * 2.56; Te = on(at, 0, X); Nt = unit(on(at, 0, N) * [1, 1, 0]); up = unit(Te - on(at, .010, X)); E, Ne = on(ab, ln, X), unit(on(ab, ln, N)); lift = (.0044 + .0026 * step(.80, 1, u))[:, None]; F0 = Te + Nt * .0032 + up * .0022; B = E + Ne * lift
        rows = [Te - Nt * .0014 - up * .0040, Te - Nt * .0002 + up * .0026] + [F0 * (1 - t) + B * t + unit(Nt * (1 - t) + Ne * t) * h for t, h in zip(t_, bulge)]; P = np.stack(rows)                          # row, column
        w = np.stack([0 * u, 0 * u] + [t * ln for t in t_]); a = np.stack([at, at] + [at * (1 - t) + ab * t for t in t_]); Wl = on(a, w, W)
        for _ in range(3):                                                                                                                                            # nowhere closer to the shirt than the thickness of the leaf
            Z = P[3:].reshape(-1, 3); i = kd.query(Z)[1]; gap = ((Z - X[i]) * N[i]).sum(1); P[3:] = (Z + N[i] * np.clip(EDGE + .0008 - gap, 0, .01)[:, None]).reshape(P[3:].shape)
            Y = P.copy(); Y[3:, 1:-1] = P[3:, 1:-1] * .5 + (P[3:, 2:] + P[3:, :-2]) * .25; P[3:] = Y[3:] * .6 + P[3:] * .4
        along = lambda K: np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]); s0, s1 = along(P[2]), along(P[-1]); t = np.concatenate([[0, 0], t_])[:, None]; sx = s0 * (1 - t) + s1 * t; dn = np.linalg.norm(np.diff(P, axis=0), axis=2); sy = np.concatenate([np.zeros((1, M + 1)), np.cumsum(dn, 0)]) - dn[:1]; S = np.stack([sx, sy], 2); R = len(P)
        gu, gv = np.gradient(P, axis=1), np.gradient(P, axis=0); Np = unit(np.cross(gu, gv)); Np = Np * np.sign((Np[4] * Ne).sum()); Np[0] = -Nt; Np[1] = unit(up * 1.0 - Nt * .5); Np[2] = unit(up * .55 + Nt)
        shade = np.repeat(np.array([.22, .62, .97, 1, 1, 1, 1, 1])[:, None], M + 1, 1)
        def put(P_, N_, S_, W_, sh):                                                                                                                                  # one strip net: rows x columns
            nonlocal k0
            r, k = P_.shape[:2]; i = np.arange(r * k).reshape(r, k); T = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], 2).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], 2).reshape(-1, 3)]); V, Q_ = P_.reshape(-1, 3), N_.reshape(-1, 3); f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); T = np.where(((f * Q_[T].sum(1)).sum(1) < 0)[:, None], T[:, ::-1], T); T = T[np.linalg.norm(f, axis=1) > 1e-10]
            [out[n].append(v) for n, v in (('V', V), ('N', Q_), ('T', T + k0), ('S', S_.reshape(-1, 2)), ('W', W_.reshape(len(V), -1)), ('shade', sh.reshape(-1)))]; k0 += len(V)
        put(P, Np, S, Wl, shade)
        # the edge, 2.6 mm thick, along the lower rim and up the front; below it a hand's width of dark underside
        rim = np.concatenate([P[-1], P[-2:1:-1, -1]]); m = np.concatenate([Np[-1], Np[-2:1:-1, -1]]); sr = np.concatenate([S[-1], S[-2:1:-1, -1]]); wr = np.concatenate([Wl[-1], Wl[-2:1:-1, -1]]); mid = P[4:7].mean((0, 1)); tan = unit(np.gradient(rim, axis=0)); o = np.cross(tan, m); o = unit(o * np.sign((o * (rim - P[4].mean(0))).sum(1).mean())); low = rim - m * EDGE; inn = low - o * .010 - m * .0008
        so = unit(np.stack([-np.gradient(sr[:, 1]), np.gradient(sr[:, 0])], 1)); so = so * np.sign((so * (sr - S[4].mean(0))).sum(1).mean())
        put(np.stack([rim, low]), np.stack([o * .8 + m * .6, o * .9 - m * .3]), np.stack([sr, sr + so * .0022]), np.stack([wr, wr]), np.stack([np.full(len(rim), .74), np.full(len(rim), .32)])); put(np.stack([low, inn]), np.stack([o * .4 - m, -m]), np.stack([sr, sr - so * .006]), np.stack([wr, wr]), np.stack([np.full(len(rim), .28), np.full(len(rim), .14)]))
        if side == 1: edge = sr
    out = {k: np.concatenate(v) for k, v in out.items()}; out['N'] = unit(out['N']); lim = np.interp(np.abs(ang), np.concatenate([u * 2.56, [2.7]]), np.concatenate([ln, [0]])); hide, dark = np.zeros(len(X)), np.zeros(len(X)); [(hide.__setitem__(C[r], d[r] < lim - .008), dark.__setitem__(C[r], np.where(lim > .012, np.exp(-np.maximum(d[r] - lim + .001, 0) / .0052), 0))) for r in range(len(C))]; out.update(edge=edge, hide=hide, dark=dark, box=(out['S'].min(0) - .003, out['S'].max(0) + .003)); return out


def room(used, w, h, gap=7):
    """Largest free place in the picture for a piece of w by h metres. used: texels that belong to a chart. → row, column, turned, metres per texel"""
    from scipy.ndimage import binary_dilation
    k = 4; S = len(used) // k; busy = binary_dilation(used, iterations=gap).reshape(S, k, S, k).any((1, 3)); H = np.zeros(S, int); best = (0,)
    for r in range(S):
        H = np.where(busy[r], 0, H + 1); st = []
        for c in range(S + 1):
            v = H[c] if c < S else 0; s0 = c
            while st and st[-1][1] >= v:
                s0, y = st.pop(); x = c - s0
                if y * x > 40:
                    for turn, z in ((0, min(x / w, y / h)), (1, min(y / w, x / h))):
                        if z > best[0]: best = (z, (r - y + 1) * k, s0 * k, turn)
            st.append((s0, v))
    return best[1], best[2], bool(best[3]), 1 / (best[0] * k)


def paint(img, used, leaf, cloth, finest=.00042):
    """Draws the cloth of the leaf into the free place (pictures from Atlas.texture: first row on top) and gives the leaf its picture coordinates. cloth(u, v, texel) → mask colours (n, 3) and height."""
    lo, hi = leaf['box']; w, h = hi - lo; row, col, turn, px = room(used, w, h); px = max(px, finest); nx, ny = int(w / px), int(h / px); size = len(used); x, y = np.meshgrid(lo[0] + (np.arange(nx) + .5) * px, lo[1] + (np.arange(ny) + .5) * px); u, v = x.ravel(), y.ravel()
    e = leaf['edge']; a, b = e[:-1], e[1:]; ab = b - a; dist = np.full(len(u), 9.); run = np.zeros(len(u)); far = np.concatenate([[0], np.cumsum(np.linalg.norm(ab, axis=1))])
    for i in range(len(a)): p = np.stack([u, v], 1) - a[i]; t = np.clip((p @ ab[i]) / max(ab[i] @ ab[i], 1e-12), 0, 1); q = np.linalg.norm(p - t[:, None] * ab[i], axis=1); m = q < dist; dist[m] = q[m]; run[m] = (far[i] + t * np.linalg.norm(ab[i]))[m]
    c, hgt = cloth(u, v, px); t = np.abs((run / .0034) % 1 - .5) * 2; s = dist - .0058; hgt = hgt + .00028 * np.exp(-(s / .00065) ** 2) * step(.90, .55, t) - .00016 * np.exp(-(s / .0016) ** 2) + .0005 * step(.0062, .0040, dist) * step(0, .0012, dist); hgt = hgt.reshape(ny, nx); gy, gx = np.gradient(hgt, px); ao = (.97 - .10 * np.exp(-(s / .0009) ** 2) - .42 * step(.004, -.003, v)).reshape(ny, nx)
    put = lambda A, name, r_, c_, turn_: None; n = np.stack([-gx, -gy, np.ones_like(gx)], 2)
    if turn: n = n[..., [1, 0, 2]].transpose(1, 0, 2)
    n = unit(n) * .5 + .5; c = c.reshape(ny, nx, 3); c, ao = (c.transpose(1, 0, 2), ao.T) if turn else (c, ao); r, k = c.shape[:2]; rows = size - 1 - (row + np.arange(r))
    for name, A in (('mask', c), ('normal', n)): z = np.array(img[name]); z[rows[:, None], col + np.arange(k)] = (np.clip(A, 0, 1) * 255 + .5).astype(np.uint8); img[name] = Image.fromarray(z)
    z = np.array(img['orm'].resize((size, size), Image.NEAREST)); z[rows[:, None], col + np.arange(k), 0] = (np.clip(ao, 0, 1) * 255 + .5).astype(np.uint8); z[rows[:, None], col + np.arange(k), 1] = 237; img['orm'] = Image.fromarray(z).resize(img['orm'].size, Image.BOX)
    q = (leaf['S'] - lo) / px; q = q[:, ::-1] if turn else q; return np.stack([(col + q[:, 0]) / size, (row + q[:, 1]) / size], 1), (round(px * 1000, 2), (nx, ny), bool(turn))
