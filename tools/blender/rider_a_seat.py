"""Rider generator A, part 27: the seat of the trousers. The simulated cloth was taken from the thighs' weights: with bent hips it ran flat from the waist to the crotch and the tail of the top stood behind it like an
empty shell. Here the seat is modelled in the riding stance itself: the cloth lies over the round bottom of the body with a little ease, bridges the cleft, turns under the sitting bones into the back of the thigh
and keeps a few soft folds there. The buttocks belong to the pelvis (as in a real body); the thigh takes over below them.
"""
import numpy as np
from rider_a_body import fold
from rider_a_mesh import quad_normals as _qn
from rider_a_sdf import F32, ellipsoid, ev, grad, smin, step
from rider_a_skin import ATTACK, BI, blend, fk, lbs, unlbs

# bend of the hips in the riding stance of the game (degrees, mean of both legs) and the ease of the cloth over the body (m / size)
BEND = dict(kaan=-69, defne=-54, baran=-73, deniz=-52)
EASE = dict(kaan=.010, defne=.009, baran=.016, deniz=.009)
STRONG = dict(kaan=1., defne=.7, baran=1.25, deniz=1.)
unit = lambda a: a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-20)


def vnormals_of(f, x): return _qn(x, f.Q)


def pose(name): return {**ATTACK, 'hips': (0, 42, 0), 'thigh': (2.6, BEND[name], 11.5), 'shin': (-4, 50, 1.3)}


def where(b, m, N):
    """How much every point of the cut belongs to the modelled hips: 1 from the waist to the turn into the thigh (deep behind, a hand higher at the side, just below the bend in front), 0 on the legs."""
    z = (m.V[:, 2] - b.h[2]) / b.s; lo = np.interp(N[:, 0], [-1, -.30, .45, 1], [-.285, -.285, -.165, -.150]); return step(0, .095, z - lo)


def weights(b, m, W, r, w):
    """w: share of the thigh in the seat (0 = pelvis, 1 = thigh), blended into the weights of the cut."""
    y = m.V[:, 1] / b.s; t = W[:, [BI['hips'], BI['thighL'], BI['thighR']]].sum(1); l = step(-.034, .034, y * np.sign(b.J['thighL'][1])); N = W.copy()
    N[:, BI['hips']] = t * (1 - w); N[:, BI['thighL']] = t * w * l; N[:, BI['thighR']] = t * w * (1 - l); r = r[:, None]; N = W * (1 - r) + N * r; return N / N.sum(1, keepdims=True)


# folds below the seat: (how far below the hip joint at the crotch, how much they rise towards the outside, begin and end of the fold across, half width, height), all in m / size
FOLDS = [(.150, .30, .030, .120, .0085, .0030), (.182, .20, .024, .150, .0105, .0042), (.214, .10, .030, .125, .0095, .0034), (.243, .02, .040, .110, .0085, .0022)]


def folds(P, h, s, side, strong=1.):
    """Height of the folds at points of the cut: the cloth that is too much when the leg is stretched gathers in a few soft arcs from the crotch to the outside of the thigh; left and right not quite alike."""
    q, t = (h - P[:, 2]) / s, np.abs(P[:, 1]) / s; sg = np.sign(P[:, 1]) * side; out = np.zeros(len(P))
    for i, (c, up, a, e, w, A) in enumerate(FOLDS):
        k = c + sg * (.004 if i % 2 else -.003) - up * (t - .03) * (1 + .15 * sg) + .0025 * np.sin(t * 95 + 2.1 * i + sg); x = (q - k) / w; o = np.exp(-x ** 2) - .42 * np.exp(-((x - 1.75) / 1.1) ** 2) - .20 * np.exp(-((x + 1.75) / 1.2) ** 2); out += A * (1 - .18 * sg * (-1) ** i) * o * step(a - .014, a + .022, t) * step(e + .030, e - .030, t)
    return out * strong * s


def shape(R, b, J, F, D, W, body, log=print, ease=None):
    """D: simulated trousers in their stance, W: weights on the net. → new weights; D.x and D.seat are set."""
    from rider_a import quad_normals, ring_mean
    from rider_a_body import Body
    from rider_a_dress import posed
    m, f, s = D.m, D.f, b.s; mean = ring_mean(m.Q, len(m.V)); r = where(b, m, unit(quad_normals(m.V, m.Q)))
    for _ in range(6): r = .5 * r + .5 * mean(r)
    MS, MA = fk(J, D.stance), fk(J, pose(R.name)); B = f.B; Xr = unlbs(D.x, B @ W, MS); V0 = D.coarse(Xr); e = (EASE[R.name] if ease is None else ease) * s; k = np.where(r > .004)[0]; q = r[k][:, None]
    # where the cloth of the seat lies in the riding stance, standing, crouched and stretched out: the cut goes along with pelvis and thigh and is then laid over the body in that pose, evenly spread; its upper edge keeps its place
    poses = [(pose(R.name), 3.0), ({**ATTACK, 'hips': (0, 17, 0), 'thigh': (3, -22, 12), 'shin': (0, 3, 0)}, .5), ({**ATTACK, 'hips': (0, 53, 0), 'thigh': (3, -96, 8), 'shin': (-4, 57, 1)}, .4), ({**ATTACK, 'hips': (0, 76, 0), 'thigh': (0, 16, 8), 'shin': (0, -7, 0)}, .25)]; X = []
    w = np.clip((.040 - (m.V[:, 2] - b.h[2]) / s) / .270, 0, 1); w = .5 * w + .5 * w * w * (3 - 2 * w); Wg = weights(b, m, W, r, w); ed = np.sort(np.concatenate([m.Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1); ed, n = np.unique(ed, axis=0, return_counts=True); inner = r.copy(); inner[np.unique(ed[n == 1])] = 0; inner *= step(.075, .035, (m.V[:, 2] - b.h[2]) / s)
    for p, _ in poses:
        M = fk(J, p); Jp, Fp = posed(J, F, M); bp = Body(R, Jp, Fp, M, J); x0 = lbs(V0, W, M); x = lbs(m.V, Wg, M)

        def skin(P): P = fold(P); y_ = P[:, 1] / s; return smin(bp.torso(P), bp.legs(P), .040 * s) - F32(e) + F32(.012 * s) * np.exp(-(y_ / .020) ** 2).astype(F32)
        for i in range(110):
            d = ev(skin, x[k].astype(F32)); g = unit(grad(skin, x[k].astype(F32), 1.5e-3).astype(float)); u = np.zeros_like(x); u[k] = -g * (np.clip(d, -.03, .03) * (.5 if i < 90 else .35))[:, None]
            for _ in range(3 if i < 60 else 0): u = .4 * u + .6 * mean(u)
            x = x + u * r[:, None]; v = np.zeros_like(x); v[k] = (mean(x) - x)[k]; v[k] -= g * (v[k] * g).sum(1)[:, None] * (.6 if i < 90 else .3); x = x + v * (inner * .6)[:, None]
        x = x0 * (1 - r[:, None]) + x * r[:, None]; X.append((M, x)); log('seat:', p['thigh'][1], 'farthest behind the hip joints, cm', round(float(Jp['hips'][0] - x0[k, 0].min()) * 100, 1), '→', round(float(Jp['hips'][0] - x[k, 0].min()) * 100, 1))
    lam = [w for _, w in poses]

    def rest(Wk, k):                                    # the rest position that comes closest to all four places
        A = [blend(Wk, M) for M, _ in X]; L = sum(l * np.einsum('nji,njk->nik', a[:, :3, :3], a[:, :3, :3]) for l, a in zip(lam, A)); h = sum(l * np.einsum('nji,nj->ni', a[:, :3, :3], x[k] - a[:, :3, 3]) for l, a, (_, x) in zip(lam, A, X)); P = np.linalg.solve(L, h[..., None])[..., 0]
        return P, sum(l * ((np.einsum('nij,nj->ni', a[:, :3, :3], P) + a[:, :3, 3] - x[k]) ** 2).sum(1) for l, a, (_, x) in zip(lam, A, X))
    S = np.linspace(0, 1, 21); E = np.zeros((len(S), len(r)))
    for i, w in enumerate(S): E[i, k] = rest(weights(b, m, W, r, np.full(len(r), w))[k], k)[1]
    w0 = W[:, BI['thighL']] + W[:, BI['thighR']]
    for _ in range(8): E = np.stack([.5 * a + .5 * mean(a) for a in E])
    w = np.where(r > .3, S[E.argmin(0)], w0)
    for _ in range(14): w = .5 * w + .5 * mean(w)
    W2 = weights(b, m, W, r, w); P, c = rest(W2[k], k); V1 = V0.copy(); V1[k] = P
    for _ in range(2): V1 = V1 + (mean(V1) - V1) * (r * .5)[:, None]
    o = [np.linalg.norm(lbs(V1, W2, M) - x, axis=1)[r > .5] * 1000 for M, x in X]; log('seat: off the wanted place by mm (riding, standing, crouched, stretched out), half of it and nine tenths', [np.round(np.percentile(a, [50, 90])).astype(int).tolist() for a in o]); z = (m.V[:, 2] - b.h[2]) / s
    log('seat: share of the thigh from 10 cm above to 25 cm below the hip joint', np.round([w[(r > .5) & (np.abs(z - a) < .02)].mean() if ((r > .5) & (np.abs(z - a) < .02)).any() else np.nan for a in np.arange(.10, -.26, -.05)], 2))
    D.seat = r; qf = np.clip(f.C @ r, 0, 1)[:, None]; xa = lbs(Xr, B @ W, MA) * (1 - qf) + lbs(f.C @ V1, B @ W2, MA) * qf; P0 = f.C @ m.V; n = unit(vnormals_of(f, xa)); xa = xa + n * (folds(P0, b.h[2], s, np.sign(J['thighL'][1]), STRONG[R.name]) * step(.25, -.15, (f.C @ unit(quad_normals(m.V, m.Q)))[:, 0]))[:, None]; D.x = lbs(unlbs(xa, B @ W2, MA), B @ W2, MS); return W2
