"""Spectators, part 3b: hair and beards. Locks grow from the skin of a real head (kit_crowd_human.py) along a flow (parting, whorl, tie of a ponytail, gravity), lie on head,
shoulders and clothes, and are joined to one closed surface; every point of it knows its lock, how far along it is and where across, so strands, roots and tips can be painted."""
import math
import numpy as np
import noise  # noqa: F401  (sets numba up)
import numba as nb
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage import measure
from kit_crowd_body import F32, V, step
from kit_crowd_human import L3, un
from look import lin
from noise import fbm


@nb.njit(cache=True)
def _splat(D, I, lo, h, A, B, N, ra, rb, wide, reach):
    """Distance to flat tubes on a grid (D) and which one is nearest (I). N: the thin direction, wide: width / thickness."""
    nx, ny, nz = D.shape
    for s in range(len(A)):
        a, b = A[s], B[s]; e0, e1, e2 = b[0] - a[0], b[1] - a[1], b[2] - a[2]; L2 = max(e0 * e0 + e1 * e1 + e2 * e2, 1e-14); m = max(ra[s], rb[s]) * wide + reach
        i0 = max(0, int((min(a[0], b[0]) - m - lo[0]) / h)); i1 = min(nx - 1, int((max(a[0], b[0]) + m - lo[0]) / h) + 1); j0 = max(0, int((min(a[1], b[1]) - m - lo[1]) / h)); j1 = min(ny - 1, int((max(a[1], b[1]) + m - lo[1]) / h) + 1); k0 = max(0, int((min(a[2], b[2]) - m - lo[2]) / h)); k1 = min(nz - 1, int((max(a[2], b[2]) + m - lo[2]) / h) + 1)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                for k in range(k0, k1 + 1):
                    x, y, z = lo[0] + i * h - a[0], lo[1] + j * h - a[1], lo[2] + k * h - a[2]; t = min(1.0, max(0.0, (x * e0 + y * e1 + z * e2) / L2)); x -= e0 * t; y -= e1 * t; z -= e2 * t; n = x * N[s, 0] + y * N[s, 1] + z * N[s, 2]; o = max(x * x + y * y + z * z - n * n, 0.0); d = math.sqrt(n * n + o / (wide * wide)) - (ra[s] + (rb[s] - ra[s]) * t)
                    if d < D[i, j, k]: D[i, j, k] = d; I[i, j, k] = s


class Skull:
    """Distance to the skin of a posed head (signed, good near the skin) and its smooth normals."""
    def __init__(s, V_, F):
        from kit_crowd_body import vnormals
        s.V, s.N, s.t = V_, vnormals(V_, F), cKDTree(V_)
    def __call__(s, P): d, i = s.t.query(P); return ((P - s.V[i]) * s.N[i]).sum(1), i
    def out(s, P, need):
        """Pushes points out until they are `need` away from the skin."""
        d, i = s(P); return P + s.N[i] * np.maximum(need - d, 0)[:, None]


def grow(P, N, L, steps, flow, sk, lift, r, rng, noise_=.25, gravity=0.0, wall=None, stiff=.55, curl=0.0, pitch=.02, lie=.8):
    """Locks from the roots P (normals N): L length per lock; flow(P, t) → wished direction; lift: height of the axis over the skin per lock; wall(P) → distance to clothes and body.
    → points (n, steps + 1, 3)"""
    n = len(P); X = P + N * (lift * .35)[:, None]; d = un(flow(X, 0.0) + N * .35 + rng.normal(0, noise_, (n, 3)) * .5); o = [X]; J = rng.normal(0, 1, (n, 3)); ph = rng.uniform(0, 6.28, n)
    for i in range(1, steps + 1):
        t = i / steps; w = flow(X, t) + J * noise_ * (.4 + .6 * t); w[:, 2] -= gravity * t ** .6 * 1.6; d = un(d * stiff + un(w) * (1 - stiff)); X = X + d * (L / steps)[:, None]
        need = lift * min(1, .45 + t); e, j = sk(X); on = np.clip(sk.N[j, 2] * 3 + .75, 0, 1) * (e < .10); X = X + sk.N[j] * np.where(e < need, need - e, (need - e) * lie * on)[:, None]          # lies on the head, and falls freely where the head curves away below it
        if wall is not None:
            q = wall(X); b = q < r * .8
            if b.any():
                e = 2e-3; G = np.stack([wall(X[b] + np.eye(3)[k] * e) - wall(X[b] - np.eye(3)[k] * e) for k in range(3)], 1); X[b] += un(G) * (r[b] * .8 - q[b])[:, None]
        o.append(X)
    X = np.stack(o, 1)
    if curl:                                                                         # curls: the lock winds round its way
        T = np.gradient(X, axis=1); T = un(T); a = np.cross(T, V(.3, .2, 1.0)); a = un(a); b = np.cross(T, a); s = np.cumsum(np.r_[0, np.full(steps, 1.0)])[None] * (L / steps)[:, None]; w = ph[:, None] + s / pitch * 6.283; X = X + (a * np.cos(w)[..., None] + b * np.sin(w)[..., None]) * curl * np.clip(s / .012, 0, 1)[..., None]
    return X


class Hair(tuple):
    """(V, T, Q) of the fine hair; .shell = (V, T, None): the same hair as one calm surface, from which the light mesh is made (the locks are a picture on it)."""


def surface(X, rad, sk, wide=2.0, h=.0026, base=None, bmask=None, blur=.45, box=None, nrm_=None):
    """Joins locks X (n, m, 3) with radii rad (n, m) and a thin base layer (thickness per point of the skin) to one surface → V, T, Q"""
    n, m = X.shape[:2]; A, B = X[:, :-1].reshape(-1, 3), X[:, 1:].reshape(-1, 3); ra, rb = rad[:, :-1].ravel(), rad[:, 1:].ravel(); M = (A + B) / 2; _, i = sk.t.query(M); e = un(B - A); N = sk.N[i] if nrm_ is None else nrm_(M, sk.N[i]); N = un(N - e * (N * e).sum(1)[:, None])
    pts = [A, B] + ([sk.V[bmask]] if base is not None else []); lo = np.min([p.min(0) for p in pts], 0) - .016; hi = np.max([p.max(0) for p in pts], 0) + .016; s = np.ceil((hi - lo) / h).astype(int) + 1; D = np.full(s, .03, F32); I = np.zeros(s, np.int32); _splat(D, I, lo.astype(float), h, A.astype(float), B.astype(float), N.astype(float), ra.astype(float), rb.astype(float), float(wide), .006)
    if base is not None:
        g = np.stack(np.meshgrid(*[np.arange(k) for k in s], indexing='ij'), -1).reshape(-1, 3); G = lo + g * h; q, j = sk.t.query(G, distance_upper_bound=.022); ok = np.isfinite(q); ok[ok] = bmask[j[ok]]; d = np.full(len(G), .03); d[ok] = ((G[ok] - sk.V[j[ok]]) * sk.N[j[ok]]).sum(1) - base[j[ok]]; D = np.minimum(D, d.reshape(s))
    if blur: D = nd.gaussian_filter(D, blur)
    vv, T, _, _ = measure.marching_cubes(np.pad(D, 1, constant_values=.03), 0.0, spacing=(h, h, h)); vv = vv + lo - h; T = T[:, ::-1] if _inward(vv, T) else T
    E = nd.gaussian_filter(D, 2.1) - .0006; sv, st, _, _ = measure.marching_cubes(np.pad(E, 1, constant_values=.03), 0.0, spacing=(h, h, h)); sv = sv + lo - h; st = st[:, ::-1] if _inward(sv, st) else st
    # which lock, how far along, where across
    k = np.clip(np.round((vv - lo) / h).astype(int), 0, s - 1); g = I[k[:, 0], k[:, 1], k[:, 2]]; e = B[g] - A[g]; t = np.clip(((vv - A[g]) * e).sum(1) / np.maximum((e * e).sum(1), 1e-14), 0, 1); o = vv - A[g] - e * t[:, None]; bi = np.cross(un(e), N[g]); w = (o * bi).sum(1); rr = ra[g] + (rb[g] - ra[g]) * t; lk = g // (m - 1); rn = np.random.default_rng(3).random(n)
    r = Hair((vv, T, dict(P=vv, id=rn[lk], t=(g % (m - 1) + t) / (m - 1), x=np.clip(w / np.maximum(rr * wide, 1e-4), -1.2, 1.2)))); r.shell = (sv, st, None); return r


def _inward(V_, T): a, b, c = V_[T[:, 0]], V_[T[:, 1]], V_[T[:, 2]]; return (np.cross(a, b) * c).sum() < 0 if False else ((np.cross(b - a, c - a) * (a - V_.mean(0))).sum() < 0)


def colour(hexc, grey=0.0, tips=.0, seed=1, wild=.20, sheen=.60):
    """Strands: every lock has its own tone, roots are dark, tips lighter."""
    c0 = lin(hexc); lum = float(c0.mean()); g0 = np.array((.50, .49, .47))
    def f(Q, X, N):
        P = np.asarray(Q['P'], F32); r, t, x = (np.asarray(Q[k], F32) for k in ('id', 't', 'x')); s = fbm(np.stack([x * 2.6 + r * 60, t * 1.3 + r * 7, 0 * x], 1).astype(F32), 1.0, 2, .6, seed); s2 = fbm(np.stack([x * 6.5 + r * 90, t * 2.2, 0 * x + 3], 1).astype(F32), 1.0, 1, .5, seed + 1); q = c0[None] * ((1 - wild) + 2 * wild * r)[:, None]
        if grey: q = L3(q, g0 * (.8 + .4 * r)[:, None], np.clip(grey * (.40 + .75 * r) * (.75 + .5 * s2), 0, 1))
        root = .52 + .20 * min(1, lum / .12); q = q * (1 - root + root * 1.12 * step(.0, .60, t) + .50 * (s - .5) + .34 * (s2 - .5))[:, None]; q = q + tips * step(.4, 1, t)[:, None] * c0 * .9; q = q * (1 - .30 * step(.70, 1.1, np.abs(x)))[:, None]; return np.clip(q, .003, .8), .0011 * (s - .5) + .0007 * (s2 - .5), np.full(len(P), sheen, F32)
    return f


# ---------------------------------------------------------------------------------------------------- hair styles
def _roots(w, n, rng, V_, N_, F, area=None):
    """n roots spread over the skin with weight w per point."""
    a = np.linalg.norm(np.cross(V_[F[:, 1]] - V_[F[:, 0]], V_[F[:, 2]] - V_[F[:, 0]]), axis=1) * np.clip(w[F].mean(1), 0, None); i = rng.choice(len(F), n, p=a / a.sum()); b = rng.random((n, 2)); s = np.sqrt(b[:, :1]); b = np.concatenate([1 - s, s * (1 - b[:, 1:]), s * b[:, 1:]], 1); f = F[i]; return np.einsum('ij,ijk->ik', b, V_[f]), un(np.einsum('ij,ijk->ik', b, N_[f])), f[np.arange(n), b.argmax(1)]


STYLES = ('crop', 'side', 'quiff', 'messy', 'curly', 'afro', 'buzz', 'long', 'bob', 'pony', 'bun', 'halfbald', 'bald')


def hair(R, style='crop', seed=1, wall=None, hat='', length=1.0, volume=1.0, part=.028):
    """R: Real with .skin (posed skin of the head). → V, T, Q or None"""
    if style in ('none', 'bald', ''): return None
    Vp, F, w, C = R.skin; k = R.g; sk = Skull(Vp, F); rng = np.random.default_rng(seed); o, M = R.fig.head_frame(); loc = lambda P: (P - o) @ M / k; vec = lambda a: np.asarray(a, float) @ M.T; L = loc(Vp); edge = w['hair_edge']; sc = step(0, 5, edge) * step(.5, .2, w['ears']) * (L[:, 2] > .012); az = np.degrees(np.arctan2(np.abs(L[:, 1]), L[:, 0] - .012)); z = L[:, 2]; down = V(0, 0, -1.0); hatz = .150 if hat in ('beanie', 'cap', 'flatcap') else 9
    sc = sc * np.where((L[:, 0] > .012) & (z < .100), 0 if style in ('crop', 'side', 'quiff', 'messy', 'halfbald') else 1, 1)
    if hat: sc = sc * (z < hatz + .02 + .15 * np.minimum(L[:, 0], 0) * -1)
    if style == 'halfbald': sc = sc * step(.150, .118, z + .10 * (L[:, 0])) * step(62, 80, az)
    top = step(.150, .200, z); G = lambda *a: vec(np.array(a, float))
    n = dict(crop=1650, side=1240, quiff=1240, messy=1900, curly=760, afro=1000, buzz=0, long=760, bob=760, pony=560, bun=560, halfbald=460)[style]; m = 8; lie = .8
    base = .0035 * np.ones(len(Vp)); bm = (sc > .35)
    if style == 'buzz': X = np.zeros((1, 3, 3)) + o - vec((0, 0, .02)); rad = np.full((1, 3), .0005); base = np.full(len(Vp), .0042); return surface(X, rad, sk, base=base * step(0, 9, edge), bmask=sc > .05, h=.0034)
    P, N, idx = _roots(sc, n, rng, Vp, sk.N, F); l = loc(P); zz, xx, yy = l[:, 2], l[:, 0], l[:, 1]; tp = step(.140, .185, zz); grav = 0.0; wide = 2.1; stiff = .5; curl = 0; nz = .22; wl = None; r = np.full(n, .0020) * k; sides = 1 - tp
    if style in ('crop', 'messy'):
        whorl = G(-.055, .012, .225) + o - o; W0 = o + vec(np.array((-.055, .012, .232)) * k); flow = lambda X, t: (lambda u: un(u) * (.55 + .45 * top_(loc(X)))[:, None] + un(vec((.75, .10, .02)))[None] * top_(loc(X))[:, None] + un(vec((-.45, 0, -1.0)))[None] * (1 - top_(loc(X)))[:, None])(X - W0); top_ = lambda q: step(.140, .195, q[:, 2]); LN = (.026 + .026 * tp) * length * k * rng.uniform(.75, 1.2, n); lift = (.0035 + .0085 * tp * rng.uniform(.4, 1.3, n)) * volume * k
        if style == 'messy': nz = .36; LN = LN * 1.35; lift = lift * 1.35; lie = .55
    elif style == 'side':
        def flow(X, t): q = loc(X); a = step(.135, .190, q[:, 2])[:, None]; s = np.where(q[:, 1] > part, 1.0, -1.0)[:, None]; return a * (vec((-.42, 0, .05))[None] + s * vec((0, 1.0, 0))[None] * np.where(s > 0, .8, .85)) + (1 - a) * vec((-.55, 0, -1.0))[None]
        LN = (.030 + .055 * tp) * length * k * rng.uniform(.8, 1.15, n); lift = (.0035 + (.010 + .006 * step(.02, .08, xx)) * tp * rng.uniform(.4, 1.2, n)) * volume * k; r = r * 1.10; wide = 2.4
    elif style == 'quiff':
        def flow(X, t): q = loc(X); a = step(.140, .185, q[:, 2])[:, None]; f = step(.02, .075, q[:, 0])[:, None]; return a * (vec((-.8, .12, .0))[None] + f * vec((.2, .0, 1.5))[None] * (1 - t)) + (1 - a) * vec((-.6, 0, -1.0))[None]
        LN = (.022 + .062 * tp) * length * k * rng.uniform(.8, 1.15, n); lift = (.003 + (.010 + .020 * step(.0, .07, xx)) * tp * rng.uniform(.4, 1.15, n)) * volume * k; r = r * 1.1; wide = 2.4; lie = .55
    elif style in ('curly', 'afro'):
        flow = lambda X, t: un(X - o - vec((.0, 0, .12)) * k) * 1.0 + vec((0, 0, -.55 if style == 'curly' else .1))[None]; af = style == 'afro'; LN = (.026 + .030 * tp + .03 * af) * length * k * rng.uniform(.7, 1.3, n); lift = (.004 + (.018 + .022 * af) * rng.uniform(.1, 1.1, n) * (.35 + .65 * np.maximum(tp, af))) * volume * k; curl = .0052 * k; m = 14; r = np.full(n, .0046) * k; wide = 1.35; nz = .5; stiff = .35; lie = .0
        if style == 'curly': LN = LN * (.55 + .45 * tp)
    elif style == 'halfbald': flow = lambda X, t: np.tile(vec((-.6, 0, -1.0)), (len(X), 1)); LN = .022 * k * rng.uniform(.8, 1.2, n); lift = np.full(n, .0035) * k; r = r * .85
    elif style in ('long', 'bob'):
        tip = .40 if style == 'long' else .235; tip = tip * length; wl = wall; stiff = .45; nz = .10; m = 20 if style == 'long' else 13
        def flow(X, t):
            q = loc(X); s = np.where(yy > part * .35, 1.0, -1.0); a = step(.105, .200, q[:, 2])[:, None]; f = step(.03, .08, q[:, 0])[:, None]; return a * (s[:, None] * vec((0, 1.0, 0))[None] + vec((-.42, 0, -.10))[None] - f * vec((.55, 0, 0))[None]) + (1 - a) * (np.array((0, 0, -1.0))[None] + vec((-.16 if style == 'long' else -.06, 0, 0))[None] + (s[:, None] * vec((0, -.10 if t > .75 and style == 'bob' else .03, 0))[None])) + step(.055, .03, np.abs(q[:, 1]))[:, None] * step(.13, .08, q[:, 2])[:, None] * (q[:, 0] > 0)[:, None] * s[:, None] * vec((-.2, 1.2, 0))[None]
        LN = (tip + .9 * np.maximum(zz - .02, 0) * .6) * k * rng.uniform(.86, 1.06, n); lift = (.004 + .013 * rng.random(n)) * volume * k; r = np.full(n, .0030) * k; wide = 2.6; lie = .85
    else:                                                                            # pony, bun: everything flows to the tie
        tie = o + vec(np.array((-.104, 0, .150 if style == 'pony' else .160)) * k)
        def flow(X, t): v = tie - X; return un(v)
        D0 = np.linalg.norm(P - tie, axis=1); LN = D0 * 1.18; lift = (.004 + .005 * rng.random(n)) * volume * k; r = np.full(n, .0030) * k; wide = 2.6; nz = .05; lie = 1.0; stiff = .35; m = 10
    X = grow(P, N, LN, m, flow, sk, lift, r, rng, nz, grav, wl, stiff, curl, .021 * k, lie); t = np.linspace(0, 1, m + 1); prof = np.interp(t, [0, .12, .35, .75, 1], [.55, .9, 1, .82, .22]); rad = r[:, None] * prof[None] * rng.uniform(.8, 1.2, (n, 1))
    if style in ('pony', 'bun'):
        rad = r[:, None] * np.interp(t, [0, .15, .8, 1], [.6, 1, .9, .8])[None]; q = 60; m2 = m; a = rng.uniform(0, 6.283, q); rr = np.sqrt(rng.random(q)); back = vec((-1, 0, 0)); sd = vec((0, 1, 0)); up = vec((0, 0, 1.0))
        if style == 'pony':
            LT = .26 * length * k; t2 = np.linspace(0, 1, m2 + 1); mid = tie[None] + back[None] * (.020 * k + .045 * k * np.sin(np.clip(t2 * 1.6, 0, 1) * 1.57))[:, None] + np.array((0, 0, 1.0))[None] * (.018 * k * np.sin(np.clip(t2 * 4, 0, 1) * 3.14) - LT * t2 ** 1.25)[:, None]; wd = np.interp(t2, [0, .08, .3, .7, 1], [.010, .016, .026, .022, .008]) * k; Y = mid[None] + (sd[None, None] * (np.cos(a) * rr)[:, None, None] + back[None, None] * (np.sin(a) * rr * .8)[:, None, None]) * wd[None, :, None]; Y += sd[None, None] * (.010 * k * np.sin(t2 * 3 + 1) * t2)[None, :, None]; r2 = .0062 * k * np.interp(t2, [0, .1, .6, 1], [.7, 1, .9, .2])[None] * np.ones((q, 1))
            if wall is not None: YY = Y.reshape(-1, 3); q_ = wall(YY); b = q_ < .006; e = 2e-3; (YY.__setitem__(b, YY[b] + un(np.stack([wall(YY[b] + np.eye(3)[i] * e) - wall(YY[b] - np.eye(3)[i] * e) for i in range(3)], 1)) * (.006 - q_[b])[:, None]) if b.any() else None); Y = YY.reshape(Y.shape)
        else: t2 = np.linspace(0, 1, m2 + 1); c = tie + back * .026 * k; ph = a[:, None] + t2[None] * 3.6; R_ = (.012 + .020 * rr)[:, None] * k; el = rng.uniform(-1, 1, q)[:, None] * .026 * k; Y = c[None, None] + (sd[None, None] * np.cos(ph)[..., None] + up[None, None] * np.sin(ph)[..., None]) * R_[..., None] + back[None, None] * (el * np.sqrt(np.clip(1 - (R_ / (.034 * k)) ** 2, .1, 1)))[..., None]; r2 = np.full((q, m2 + 1), .0068 * k)
        X = np.concatenate([X, Y]); rad = np.concatenate([rad, r2])
    return surface(X, rad, sk, wide=wide, base=base * k * step(0, 7, edge), bmask=bm)


def beard(R, seed=1, length=.0060, full=1.0, moust=True, chin=True):
    """Beard (and moustache) of short locks."""
    Vp, F, w, C = R.skin; k = R.g; sk = Skull(Vp, F); rng = np.random.default_rng(seed); o, M = R.fig.head_frame(); vec = lambda a: np.asarray(a, float) @ M.T; b = np.clip(w['beard'] * 1.4 - .2, 0, 1) * (1.0 if chin else 0) * np.where(w['moustache'] > .3, 0, 1); mo = np.clip(w['moustache'] * 1.4 - .2, 0, 1) * (1.0 if moust else 0); x = C[:, 0]; Xs, Rs = [], []
    if chin: P, N, _ = _roots(b, int(560 * full), rng, Vp, sk.N, F); Xs.append(grow(P, N, length * k * rng.uniform(.7, 1.25, len(P)), 5, lambda X, t: np.tile(vec((.12, 0, -1.0)), (len(X), 1)) , sk, np.full(len(P), .0026 * k), np.full(len(P), .003), rng, .16, stiff=.4)); Rs.append(np.full(len(P), .0024 * k))
    if moust: P, N, i = _roots(mo, 90, rng, Vp, sk.N, F); s = np.sign((P - o) @ M[:, 1]); Xs.append(grow(P, N, (.013 if chin else .019) * k * rng.uniform(.8, 1.15, len(P)), 5, lambda X, t: s[:, None] * vec((-.25, .85, 0))[None] + vec((0, 0, -.62))[None], sk, np.full(len(P), .0036 * k), np.full(len(P), .003), rng, .12, stiff=.4)); Rs.append(np.full(len(P), .0036 * k))
    X = np.concatenate(Xs); r = np.concatenate(Rs); rad = r[:, None] * np.interp(np.linspace(0, 1, 6), [0, .3, .7, 1], [.7, 1, .8, .2])[None]; m = np.maximum(b, mo); return surface(X, rad, sk, wide=1.9, h=.0027, base=.0034 * k * step(.25, .7, m), bmask=m > .28, blur=.9)
