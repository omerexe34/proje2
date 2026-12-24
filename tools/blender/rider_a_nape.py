"""Rider generator A, part 28: the nape. The cloth of the back ran up to the neck like a cone and stood over the collar as soon as the rider bent forward: from behind, where the game looks, the collar was there on one
side only, with a scalloped edge. Here the back comes in flat to the seam of the collar, and the collar stands on that seam as a ring of even height, a little away from the neck (as a real one does with the head up).
Not for a shirt with a folded collar: with the head up the neck would come through it."""
import numpy as np
from rider_a_sdf import step

unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-20)


def nape(X, W, f, tp, s, loop, N, tall=.026, lean=.02, near=.090, rise=.0015, log=print):
    """X: finished cloth at rest, W: weights, loop: its border at the neck, N: normals. → X, W"""
    from rider_a_top import columns
    L, q, c = loop; C, _ = columns(f.Q, q, c, 60); rows = (len(tp.collar) // len(tp.neckseam) - 1) * 2 ** len(f.steps); X, W = X.copy(), W.copy(); P = X[C]; S = P[rows]; o = S.mean(0); a = np.arctan2(S[:, 1] - o[1], -(S[:, 0] - o[0])); ab = np.abs(a); P0 = (f.C @ tp.m.V)[C]
    # the back, down from the seam: nothing stands over the straight line from the seam to a hand below it
    d = np.concatenate([np.zeros((1, len(L))), np.cumsum(np.linalg.norm(np.diff(P0[rows:], axis=0), axis=2), 0)]) / (near * s); w = step(2.25, 1.55, ab); k = np.minimum((d < 1).sum(0), len(d) - 1); B = P[rows + k, np.arange(len(L))]; mean = lambda v, n: v if n == 0 else mean(.25 * np.roll(v, 1, 0) + .5 * v + .25 * np.roll(v, -1, 0), n - 1); B = mean(B, 12); S1 = S * (1 - w[:, None]) + mean(S, 60) * w[:, None]
    for r in range(rows, len(C)): X[C[r]] += (S1 - S) * step(.45, .02, d[r - rows])[:, None]          # the seam itself without the dent in the middle
    n = unit(mean(N[C[rows + 2:rows + 14]].mean(0), 10)); t = unit(B - S1); n = unit(n - t * (n * t).sum(1)[:, None]); most = 0
    for r in range(rows, len(C)):
        e = d[r - rows]; on = e < 1
        if not on.any(): break
        x = X[C[r]]; g = ((x - (S1 * (1 - e[:, None]) + B * e[:, None])) * n).sum(1) - rise * s * 4 * e * (1 - e); g = np.maximum(g, 0) * w * step(1.0, .78, e) * on; X[C[r]] = x - n * g[:, None]; most = max(most, g.max())
    # the band: every column stands on its place in the seam
    S = X[C[rows]]; T = X[C[0]]; v = T - S; h = np.linalg.norm(v, axis=1); w = step(2.3, .9, ab)[:, None]; out = np.stack([-np.cos(a), np.sin(a), 0 * a], 1); h1 = mean(h[:, None], 20) * (1 - w) + tall * s * w; dr = unit(unit(mean(v, 6)) * (1 - w) + unit(out * lean + [0, 0, 1.]) * w)
    for r in range(rows): u = 1 - r / rows; X[C[r]] = S + dr * h1 * u; W[C[r]] = W[C[r]] * (1 - w) + W[C[rows]] * w
    log('nape: back brought in by up to mm', round(float(most) * 1000, 1), 'collar at the back, mm: was', round(float(h[ab.argmin()]) * 1000, 1), 'is', round(float(h1[ab.argmin(), 0]) * 1000, 1)); return X, W


def sleeve_end(X, W, M, loop, Q, reach, deep=.034, far=.085, room=.0085, keep=2, log=print):
    """The end of a short sleeve: the folds of the sleeve ran on into its hem, which seen from below ended in torn points. The last centimetres are an even, soft ring (its slow waves only), no nearer to the arm than `room`;
    above it the folds begin little by little. reach: distance of points to the arm in the riding pose M. → X, W"""
    from rider_a_top import columns
    from rider_a_skin import lbs, unlbs
    _, q, c = loop; C, _ = columns(Q, q, c, 90); Y = lbs(X, W, M); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Y[C], axis=0), axis=2).mean(1))]); n = C.shape[1]; k = np.minimum(np.arange(n), n - np.arange(n)); h = np.eye(3) * .004; turn = lambda P: float(np.degrees(np.arccos(np.clip((unit(np.roll(P, -4, 0) - P) * unit(P - np.roll(P, 4, 0))).sum(1), -1, 1))).max())
    slow = lambda P, m: np.fft.ifft(np.fft.fft(P, axis=0) * np.exp(-(k / m) ** 4)[:, None], axis=0).real; was = turn(Y[C[0]]); W1 = W.copy(); R = {}
    for r, ring in enumerate(C):
        w = 1 - step(deep, far, d[r])
        if w <= 0: break
        P = slow(Y[ring], keep + .5 + 5 * step(deep * .8, far, d[r]))
        for _ in range(4): e = reach(P); g = unit(np.stack([reach(P + h_) - e for h_ in h], 1)); P = P + slow(g * np.clip(room - e, 0, .03)[:, None] * 1.1, 9)
        R[r] = (P, w); V = np.clip(slow(W[ring], keep + .5), 0, None); W1[ring] = W[ring] * (1 - w) + V / V.sum(1, keepdims=True) * w
    for r, (P, w) in R.items(): Y[C[r]] = Y[C[r]] * (1 - w) + P * w
    log('sleeve end: sharpest turn of the hem, degrees', round(was), '→', round(turn(Y[C[0]])), 'nearest to the arm, mm', round(float(reach(Y[C[0]]).min()) * 1000, 1)); return unlbs(Y, W1, M), W1


def front_rows(X, W, M, loop, f, tp, s, high=.21, log=print):
    """In the lap of the bent rider the last hand's breadth of the front was squeezed into half a centimetre, and the thighs had their share above the edge instead of at it: the finished net made a
    torn frill of that, and stretched out it stood open as a double fold. The rows of the cloth are spread evenly again along the way the front comes down the belly (the surface itself stays, places and weights slide along it); behind and at the flanks nothing changes. → X, W"""
    from rider_a_top import columns
    from rider_a_skin import lbs, unlbs, BI
    _, q, c = loop; C, _ = columns(f.Q, q, c, 120); Y = lbs(X, W, M); P0 = (f.C @ tp.m.V)[C]; a = np.abs(np.arctan2(P0[0, :, 1], -(P0[0, :, 0] + .012 * s))); w = step(1.15, 1.75, a); D = np.concatenate([np.zeros((1, C.shape[1])), np.cumsum(np.linalg.norm(np.diff(P0, axis=0), axis=2), 0)]); R = min(int(np.searchsorted(D.mean(1), high * s)), len(C) - 1); d = D[:R + 1] / D[R]
    mean = lambda v, n: v if n == 0 else mean(.25 * np.roll(v, 1, 1) + .5 * v + .25 * np.roll(v, -1, 1), n - 1); P, V = Y[C[:R + 1]], W[C[:R + 1]]; L = np.concatenate([np.zeros((1, C.shape[1])), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)]); low = int(np.searchsorted(D.mean(1), .03 * s)); was = np.percentile(np.diff(L, axis=0)[:low, w > .5] * 1000, [5, 50]); go = L * (1 - w) + L[R] * d * w; G = np.empty_like(P); H = np.empty_like(V)
    for j in range(C.shape[1]):
        k = np.clip(np.searchsorted(L[:, j], go[:, j], side='right') - 1, 0, R - 1); e = np.clip((go[:, j] - L[k, j]) / np.maximum(L[k + 1, j] - L[k, j], 1e-9), 0, 1)[:, None]; G[:, j] = P[k, j] * (1 - e) + P[k + 1, j] * e; H[:, j] = V[k, j] * (1 - e) + V[k + 1, j] * e
    th = [BI['thighL'], BI['thighR']]; up = np.maximum.accumulate(H[::-1][..., th], 0)[::-1]; rest = np.delete(np.arange(H.shape[2]), th); Hn = H.copy(); Hn[..., th] = up; Hn[..., rest] *= ((1 - up.sum(2)) / np.maximum(1 - H[..., th].sum(2), 1e-6))[..., None]; H = H * (1 - w[None, :, None]) + Hn * w[None, :, None]          # the nearer to the edge, the more of the thighs, never less again
    k = (step(1.0, .55, d) * w)[..., None]; G = G * (1 - k) + mean(G, 8) * k; H = H * (1 - k) + mean(H, 30) * k; W = W.copy(); Y[C[:R + 1]] = G; W[C[:R + 1]] = H / H.sum(2, keepdims=True); now = np.percentile(np.linalg.norm(np.diff(G, axis=0), axis=2)[:low, w > .5] * 1000, [5, 50]); log('front: rows', R, 'height of a row near the hem, mm (least twentieth, half): was', np.round(was, 2), 'is', np.round(now, 2)); return unlbs(Y, W, M), W
