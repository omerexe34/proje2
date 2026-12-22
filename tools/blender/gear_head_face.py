"""The four faces (nodes face_<rider>) and their ears (ears_<rider>). Millimetres, game axes, origin = centre of the helmet.

A head is one signed distance field F(p): skull, jaw, cheekbones, brow, lids, nose, lips, neck, hair at the nape. Rays leave an axis inside the
head in a fixed pattern: direction (u = angle round the head, v = row from the forehead down to the collar). The low mesh takes a few of these
rays, the textures take one ray per texel, so mesh, normal map and paint always fit each other. Only the right half exists, the left half is its
mirror image with the same uv.

Mask (material PAINT_Face, headgear.js knows the colours of the riders): 0 = skin, R = redder and darker skin (lips, nostrils, folds),
G = hair (brows, lashes, iris, stubble), B = white of the eye and the light in it.
"""
from gear_head_geo import *
from gear_head_tex import Paint, noise, normal_map
from scipy.interpolate import PchipInterpolator
from scipy import ndimage as ndi

# neck: x of the front, x of the back, half width at the heights NY (measured on the riders' bodies, tools/blender/rider_a_body.py)
NY = [-220, -200, -180, -160, -140, -120, -100, -80]
NECKS = dict(kaan=([1, 5, 12, 19, 26, 32, 37, 39], [-129, -119, -112, -104, -96, -88, -80, -73], [74, 63, 60, 59, 58, 58, 57, 57]), defne=([2, 1, 6, 13, 21, 27, 32, 36], [-126, -116, -107, -100, -92, -84, -76, -69], [84, 63, 56, 55, 54, 53, 53, 52]),
             baran=([8, 13, 21, 28, 35, 40, 44, 47], [-137, -127, -121, -113, -104, -96, -88, -82], [75, 69, 67, 66, 65, 65, 64, 64]), deniz=([4, -1, 3, 10, 17, 24, 30, 33], [-120, -112, -103, -96, -88, -80, -72, -65], [85, 62, 53, 51, 50, 50, 49, 49]))
# what makes them different: width of the head and jaw, chin, nose, lips, brows (thickness, height of the arch), lashes, stubble, hairline
WHO = dict(kaan=dict(jaw=1.0, chin=1.0, nose=1.0, lip=0.85, brow=(1.0, 2.0), lash=.45, stubble=.50, seed=1), defne=dict(jaw=.88, chin=.84, nose=.88, lip=1.12, brow=(.68, 4.0), lash=1.0, stubble=0, mouth=21.0, seed=2),
           baran=dict(jaw=1.07, chin=1.1, nose=1.16, lip=.95, brow=(1.4, 1.0), lash=.4, stubble=1.0, seed=3), deniz=dict(jaw=.90, chin=.88, nose=.92, lip=1.0, brow=(.95, 2.6), lash=.55, stubble=0, mouth=23.0, seed=4))

V = lambda *a: np.array(a, float)


def ell(p, c, r):
    """Ellipsoid, a good distance also away from the surface."""
    q = (p - V(*c)) / V(*r); k0 = np.linalg.norm(q, axis=1); k1 = np.linalg.norm(q / V(*r), axis=1); return k0 * (k0 - 1) / (k1 + 1e-9)


def ball(p, c, r): return np.linalg.norm(p - V(*c), axis=1) - r


EYE, RE = V(69.0, 4.0, 31.5), 14.2                          # eyeball: a little wider than a ball and turned outwards, so that the corners of the eye stay shallow
_ez, _ex = unit(np.array([-.34, 0, 1.0])), unit(np.array([1.0, 0, .34]))


def eyeball(p, g=0.0): q = p - EYE; return ell(np.stack([q @ _ex, q[:, 1], q @ _ez], 1), (0, 0, 0), (RE + g, RE + g, 17.5 + g))


TILT = 0.06                                                 # outer corner a little higher


def lids(who, p):
    """Opening between the lids seen from the front: > 0 inside. Almond with its highest point nearer to the nose."""
    w = WHO[who]; t = (p[:, 2] - EYE[2]) / 14.2; y = p[:, 1] - EYE[1] - TILT * (p[:, 2] - EYE[2]); s = np.clip(1 - t * t, 0, None); up = (5.3 + .7 * w['lash']) * s ** .62 * (1 - .10 * t); lo = 4.7 * s ** .80 * (1 + .12 * t); return np.where(np.abs(t) < 1, np.minimum(up - y, y + lo), -np.hypot(y, (np.abs(t) - 1) * 14.2))


def head(who, fine=False):
    """The whole head as a function of points (n, 3)."""
    w = WHO[who]; j, c, no, li = w['jaw'], w['chin'], w['nose'], w['lip']; mw = w.get('mouth', 25.0); fx, bx, sz = (PchipInterpolator(NY, v) for v in NECKS[who])

    def neck(p):
        y = np.clip(p[:, 1], -220, -60); y2 = np.clip(y, -220, -80); a, b, s = fx(y2), bx(y2), sz(y2); m = (a + b) / 2; r = (a - b) / 2; q = np.hypot((p[:, 0] - m) / r, p[:, 2] / s); d = (q - 1) * np.minimum(r, s) * .97
        d = smin(d, capsule(p, V(-26, -72, 50 * j), V(fx(-205) - 13, -205, 12), 9.5, 7.5) + 2.0, 12)                                              # the muscle from the ear to the collarbone
        return smin(d, ell(p, (fx(-140) - 7, -140, 0), (9.5, 11, 9)), 9) if who != 'defne' else d

    def F(P):
        p = np.asarray(P, float).copy(); p[:, 2] = np.abs(p[:, 2]); z = p[:, 2]
        d = ell(p, (-9, -2, 0), (95, 104, 74.5)); d = smin(d, ell(p, (24, -40, 0), (61, 62, 55 * (.5 + .5 * j))), 26)
        d = smin(d, capsule(p, V(0, -60, 51 * j), V(66, -93, 13 * j), 14, 14.5), 24); d = smin(d, ell(p, (73.5, -95 - 3 * (c - 1), 0), (17, 13.5 * c, 17 * c * j)), 15)               # jaw and chin
        d = smin(d, ell(p, (55, -20, 42), (23, 17, 18.5)), 27)                                                                                       # cheekbone
        d = smin(d, ell(p, (63, -46, 26), (22, 24, 20)), 26)
        d = smin(d, capsule(p, V(80, 23, 6), V(58, 25 + .5 * w['brow'][1], 45), 8.6 + 1.0 * (no > .95), 6.0), 18)                                          # brow
        d = smax(d, -ell(p, (100, 3, 33), (21, 13.0, 21)), 15)                                                                                      # socket
        d = smin(d, ell(p, (77, -64, 0), (19, 19, 27)), 15)                                                                                         # muzzle
        n = capsule(p, V(83, 17, 0), V(99.5 + 4 * (no - 1), -33, 0), 6.2 * no, 7.4 * no); n = smin(n, ell(p, (102 + 4 * (no - 1), -37, 0), (10.8 * no, 9.4 * no, 9.8 * no)), 6); n = smin(n, ell(p, (91, -41, 11.5 * no), (11 * no, 7.6 * no, 6.8 * no)), 6)
        n = smax(n, -capsule(p, V(98, -52, 5.2 * no), V(88, -44, 7.4 * no), 2.6 * no, 3.2 * no), 3.2); d = smin(d, n, 9.5)
        d = smax(d, -capsule(p, V(98, -47, 0), V(98.5, -56, 0), 1.5, 2.2), 4)                                                                        # groove below the nose
        a = np.clip(z / mw, 0, 1); bow = 1.6 * np.exp(-((z - 7) / 4.5) ** 2) - 1.0 * np.exp(-(z / 3.2) ** 2); mx = 95.2 - 13.5 * a ** 1.9; my = -64.0 + 3.6 * a ** 2 - .8 * np.sin(np.pi * a)
        h1, h2 = (5.0 + bow) * li ** .7 * np.sqrt(np.clip(1 - a ** 2.2, 0, 1)), 6.6 * li ** .7 * np.sqrt(np.clip(1 - a ** 2.6, 0, 1)); L1 = np.sqrt(((p[:, 0] - mx + 2.6) / 5.4) ** 2 + ((p[:, 1] - my - h1 * .42) / np.maximum(h1 * .72, .6)) ** 2 + 1e-9); L2 = np.sqrt(((p[:, 0] - mx + 3.4) / 5.6) ** 2 + ((p[:, 1] - my + h2 * .46) / np.maximum(h2 * .74, .6)) ** 2 + 1e-9); out = np.maximum(z - mw, 0)
        d = smin(d, (L1 - 1) * np.minimum(np.maximum(h1 * .72, .6), 4) + out, 3.0); d = smin(d, (L2 - 1) * np.minimum(np.maximum(h2 * .74, .6), 4) + out, 3.0)
        d = smax(d, -(np.hypot(np.hypot((p[:, 0] - 90) * .8, p[:, 1] + 80 - .012 * z * z), np.maximum(z - 15, 0)) - 3.0), 7)                             # hollow above the chin
        e = eyeball(p); o = lids(who, p); near = p[:, 0] > EYE[0] - 22                                                          # eyeball and lids
        lid = np.where(near, smax(e - 1.5, o + .4, 1.6), 99); d = smin(d, lid, 6.0); ho = np.where(near, np.minimum(o, 30), -30); d = np.where(near, smax(d, np.minimum(ho, 14 - e), 1.2), d); d = np.minimum(d, e)
        cr = capsule(p, EYE + V(16.9, 9.6, -8), EYE + V(11.2, 9.4, 13.0), .9, .7); d = smax(d, -cr, 2.2)                                                    # crease of the upper lid
        d = smin(d, neck(p), 13)
        hl = hair(p, d) if who != 'baran' or True else 9; d = np.minimum(d, hl)
        return d

    def hair(p, d):
        """Cropped hair: behind the ears, down the nape, sideburns; a shallow shell on the skin."""
        a = np.arctan2(np.abs(p[:, 2]), p[:, 0]) / RAD; y = p[:, 1]; edge = y + interp(a, [70, 78, 84, 92, 103, 112, 126, 150, 180], [-55, -20, 14, 24, 26, 58, 76, 86, 80]) + (0 if who != 'defne' else -4); side = np.minimum(edge, (a - 72) * 1.3); return d - 3.4 * sstep(-1, 7, side) + 3 * (side < -1)
    F.hair = hair; F.neck = neck; return F


# ================================================================================================================== rays
ROWS = [  # v, origin (x, y), elevation at the front and at the back (degrees)
    (0.000, 0, 12, 29, 24), (0.105, 0, 10, 8, 4), (0.245, 0, 6, -2.5, -8), (0.405, 0, 0, -19, -20), (0.455, 0, 0, -25.5, -25), (0.500, 0, 0, -30, -29), (0.545, 0, 0, -34, -33), (0.610, 0, 0, -41, -38), (0.665, 0, -2, -47, -42),
    (0.715, -2, -6, -54, -44), (0.765, -6, -26, -60, -40), (0.815, -14, -70, -50, -26), (0.860, -26, -118, -16, -12), (1.000, -52, -200, -4, -6)]
_r = np.array(ROWS); _rf = [PchipInterpolator(_r[:, 0], _r[:, i]) for i in range(1, 5)]
UW = [(0, 0), (30, .40), (60, .66), (90, .82), (180, 1.0)]                       # angle -> share of the width of the texture
u2a = PchipInterpolator([b for a, b in UW], [a for a, b in UW]); a2u = PchipInterpolator([a for a, b in UW], [b for a, b in UW])
W_, H_ = 832, 1024                                          # part of the 1024 atlas that belongs to the head


def rays(u, v):
    a = u2a(np.clip(u, 0, 1)) * RAD; ox, oy, ef, eb = (f(np.clip(v, 0, 1)) for f in _rf); k = (.5 + .5 * np.cos(a)) ** .8; e = (ef * k + eb * (1 - k)) * RAD
    return np.stack([ox, oy, 0 * ox], 1), np.stack([np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)], 1)


def cast(F, u, v, t0=None):
    O, D = rays(u, v)
    if t0 is None:
        lo, hi = np.zeros(len(u)), np.full(len(u), 170.0)     # last crossing from outside, by steps, then bisection
        t = np.full(len(u), 170.0); done = np.zeros(len(u), bool)
        for _ in range(60):
            d = F(O + D * t[:, None]); done |= d < .02; t = np.where(done, t, t - np.clip(d * .8, .05, 30))
            if done.all(): break
        return O + D * t[:, None], t
    t = t0.copy()
    for _ in range(4): t = t - np.clip(F(O + D * t[:, None]) * .8, -1.5, 1.5)
    return O + D * t[:, None], t


def grad(F, X, e=.25):
    k = np.array([(1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1)], float); return unit(sum(F(X + q * e)[:, None] * q for q in k))


COLS = [0, 3.2, 6.6, 10.5, 15, 20, 25, 30.5, 38, 49, 64, 84, 112, 146, 180]
ROWV = [0, .062, .118, .165, .205, .245, .285, .330, .372, .408, .440, .472, .508, .545, .585, .625, .672, .722, .785, .860, 1.0]


def mesh_head(who, F):
    u, v = a2u(np.array(COLS, float)), np.array(ROWV); n, m = len(v), len(u); UU, VV = np.meshgrid(u, v); X, _ = cast(F, UU.ravel(), VV.ravel()); mid = np.tile((np.arange(m) == 0) | (np.arange(m) == m - 1), n); X[mid, 2] = 0
    G = X.reshape(n, m, 3); A = np.zeros((n, m, 3)); T = []
    for i in range(n - 1):
        for j in range(m - 1):
            a, b, c, d = i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j; k1 = abs(quad_err(F, X[a], X[c])); k2 = abs(quad_err(F, X[b], X[d])); T += [(a, b, c), (a, c, d)] if k1 <= k2 else [(a, b, d), (b, c, d)]
    T = np.array(T); fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); T = T if np.sum(fn * (X[T].mean(1) - [0, -60, 0])) > 0 else T[:, ::-1]; fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); N = np.zeros_like(X); [np.add.at(N, T[:, k], fn) for k in range(3)]; N[mid, 2] = 0
    me = Mesh(); me.add(X, unit(N), T, 'FACE', np.stack([UU.ravel() * W_, VV.ravel() * H_], 1) / 1024); return me


def quad_err(F, a, b): return F(((a + b) / 2)[None])[0]


# ================================================================================================================== ears
EAR_C, EAR_BOX = V(-13, -13, 71), (848, 16, 164, 300)


def ear_frame():
    f = unit(V(.90, .02, -.36)); up = unit(V(-.20, 1, .10)); up = unit(up - f * (up @ f)); return f, up, np.cross(f, up) * np.sign(np.cross(f, up)[2])


def ear_h(a, b):
    """Relief of the ear (a to the front, b up, mm): rolled rim, inner fold, hollow, lobe. Returns height and signed distance to the edge (> 0 inside)."""
    cx = -2.0 + 2.5 * np.clip(-b / 30, 0, 1); w = np.where(b > 0, 17.0 - .004 * b * b, 17.0 + .22 * np.minimum(b, 0)); hh = np.where(b > 0, 28.0, 30.0); q = np.hypot((a - cx) / np.maximum(w, 4), b / hh); e = (1 - q) * 17
    rim = 3.4 * np.exp(-((e - 2.4) / 2.2) ** 2) * sstep(-24, -8, b + .35 * a) * sstep(17, 5, a - 5 * sstep(0, 25, b)); q2 = np.hypot((a - 1.0) / 10.5, (b - 2) / 19); fold = 2.6 * np.exp(-((q2 - 1.02) / .20) ** 2) * sstep(9, -3, a); hollow = -6.5 * sstep(1.05, .55, np.hypot((a - 3.5) / 9.0, (b + 1.5) / 12.0)); tr = 3.2 * np.exp(-(((a - 12.5) / 3.2) ** 2 + ((b + 3) / 5.0) ** 2)); lobe = 1.8 * np.exp(-(((a - 2) / 9) ** 2 + ((b + 23) / 7) ** 2))
    return rim + fold + hollow + tr + lobe - .5 * a * .2, e


def ears(who):
    f, up, n = ear_frame(); s = .94 if WHO[who]['jaw'] < .95 else 1.0; m = Mesh(); x0, y0, w, h = EAR_BOX; K = 4.6; uv = lambda q: np.stack([x0 + w / 2 + q[:, 0] * K - 6, y0 + h / 2 - q[:, 1] * K], 1) / 1024; nr, na = 5, 14; t = np.linspace(0, 2 * np.pi, na, endpoint=False); P, U = [], []
    for r in (1.0, .86, .62, .34):
        b = 29 * r * np.sin(t); cx = -2.0 + 2.5 * np.clip(-b / 30, 0, 1); wd = np.where(b > 0, 17.0 - .004 * b * b, 17.0 + .22 * np.minimum(b, 0)); P.append(np.stack([cx + wd * r * np.cos(t), b], 1))
    q = np.vstack(P + [V(0, 0)[None]]); z, e = ear_h(q[:, 0], q[:, 1]); z = z + 12 + .42 * np.maximum(-q[:, 0], -6); at = lambda q, z: EAR_C + s * (q[:, :1] * f + q[:, 1:] * up + z[:, None] * n)
    X = at(q, z); F = [tuple(x) for x in grid_faces(4, na, closed=True)] + [(3 * na + i, 3 * na + (i + 1) % na, 4 * na) for i in range(na)]; F = np.array(F); fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); F[(fn @ n) < 0] = F[(fn @ n) < 0][:, ::-1]; fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); N = np.zeros_like(X); [np.add.at(N, F[:, k], fn) for k in range(3)]; N = unit(N)
    B = at(q[:na] * [.62, .80] + [4, 0], 0 * z[:na] - 4); rad = unit((q[:na, :1] * f + q[:na, 1:] * up)); N[:na] = unit(rad + n * .7); m.add(X, N, F, 'FACE', uv(q)); bk = Mesh(); strips(bk, [(X[:na], unit(rad - .1 * n), uv(q[:na])), (at(q[:na] * [.92, .95], z[:na] - 4.5), unit(rad - .9 * n), uv(q[:na] * .9)), (B, unit(rad - .6 * n), uv(q[:na] * .8))], 'FACE', True); m.merge(bk); return m


def ear_paint(P, A):
    """Paints the ear into its box: relief for the normal map, redness, shade."""
    x0, y0, w, h = EAR_BOX; yy, xx = np.mgrid[y0 - 8:y0 + h + 8, x0 - 8:min(1024, x0 + w + 8)]; a, b = (xx + .5 - x0 - w / 2 + 6) / 4.6, -(yy + .5 - y0 - h / 2) / 4.6; z, e = ear_h(a, b); H = z.copy(); H = H - ndi.gaussian_filter(H, 26); A['n'][yy, xx] = normal_map(H.astype(np.float32), 1 / 4.6, .85, False); z0 = ndi.gaussian_filter(z, 12); cav = np.clip((z0 - z) / 5, 0, 1)
    A['R'][yy, xx] = np.clip(.30 + .55 * cav + .15 * noise(yy.shape, 9, 4) * .5, 0, 1); A['G'][yy, xx] = 0; A['B'][yy, xx] = 0; A['ao'][yy, xx] = 1 - .75 * cav; A['ro'][yy, xx] = .52


# ================================================================================================================== paint
def bake(who, F, size=1024):
    """Textures of the whole atlas: dict of arrays R, G, B, n (normal map), ao, ro."""
    w = WHO[who]; n = size; A = {k: np.zeros((n, n), np.float32) for k in 'RGB'}; A['n'] = np.ones((n, n, 3), np.float32) * [.5, .5, 1]; A['ao'] = np.ones((n, n), np.float32); A['ro'] = np.full((n, n), .55, np.float32); q = 4; me = mesh_head(who, F)
    gu, gv = (np.arange(0, W_ + q, q)) / W_, (np.arange(0, H_ + q, q)) / H_; UU, VV = np.meshgrid(gu, gv); _, t = cast(F, UU.ravel(), VV.ravel()); T0 = t.reshape(UU.shape); x, y = np.meshgrid(np.arange(W_) + .5, np.arange(H_) + .5); t0 = ndi.map_coordinates(T0, [y.ravel() / q, x.ravel() / q], order=1); u, v = x.ravel() / W_, y.ravel() / H_; X = np.zeros((W_ * H_, 3)); N = np.zeros_like(X); ao = np.zeros(len(X)); C = 60000
    for i in range(0, len(X), C):
        s = slice(i, i + C); X[s], _ = cast(F, u[s], v[s], t0[s]); N[s] = grad(F, X[s]); o = 0
        for k, d in enumerate((3.0, 8.0, 18.0)): o = o + np.clip(1 - F(X[s] + N[s] * d) / d, 0, 1) * (.40, .35, .25)[k]
        ao[s] = 1 - o
    X[:, 2] = np.maximum(X[:, 2], 0); im = lambda a: a.reshape(H_, W_, *a.shape[1:]); ao = np.clip(ao * 1.10, 0, 1) ** 1.5
    # ---- where things are
    z, yy, xx = X[:, 2], X[:, 1], X[:, 0]; e = eyeball(X); op = lids(who, X); eye = (e < .35) & (op > -1.2) & (xx > EYE[0]); an = np.arctan2(z, xx) / RAD; rng = np.random.default_rng(w['seed']); g = lambda c, r, f=1.0: np.exp(-(np.linalg.norm((X - V(*c)) * [1, 1, 1], axis=1) / r) ** 2) * f; soft = lambda a, s: ndi.gaussian_filter(im(a.astype(np.float32)), s).ravel()
    hz = F.hair(np.c_[X[:, :2], z], np.zeros(len(X))); hair = soft((hz < -1.2) & (e > 26), 3.5)
    # ---- skin: redder nose, cheeks, folds
    R = .16 * g((57, -24, 52), 24) * 1.4 + .34 * g((108, -38, 0), 13) + .22 * g((92, -44, 13), 8) + .42 * (1 - ao) ** 1.1 + .10 * g((74, -96, 0), 16) + .05 * noise((H_, W_), (13, 24), w['seed']).ravel() + .03 * noise((H_, W_), (1.8, 3.2), 9).ravel()
    mw = w.get('mouth', 25.0); a = np.clip(z / mw, 0, 1); bow = 1.6 * np.exp(-((z - 7) / 4.5) ** 2) - 1.0 * np.exp(-(z / 3.2) ** 2); my = -64.0 + 3.6 * a ** 2 - .8 * np.sin(np.pi * a); li = w['lip'] ** .7; h1, h2 = (5.0 + bow) * li * np.sqrt(np.clip(1 - a ** 2.2, 0, 1)) * 1.12, 6.6 * li * np.sqrt(np.clip(1 - a ** 2.6, 0, 1)) * 1.12; lip = np.minimum(my + h1 - yy, yy - my + h2) * (z < mw) * (xx > 70); lip = np.where((z < mw) & (xx > 70), lip, -9); lp = np.clip(lip / 1.4 + .5, 0, 1); R = np.maximum(R, lp * (.70 + .14 * (w['lip'] > 1.1) + .16 * (yy > my)))
    R = np.maximum(R, .90 * np.exp(-((yy - my) / .65) ** 2) * (z < mw) * (xx > 70)); no = w['nose']; R = np.maximum(R, 1.3 * np.exp(-(np.linalg.norm((X - V(94, -47.5, 6.0 * no)) / V(1.5, 1, 1), axis=1) / (3.4 * no)) ** 4)); G = np.zeros(len(X)); B = np.zeros(len(X)); ro = .52 + .10 * (1 - lp) - .20 * lp
    q = V(88, -44, 7.4 * no) - V(98, -52, 5.2 * no); t = np.clip((X - V(98, -52, 5.2 * no)) @ q / (q @ q), 0, .8); hole = np.linalg.norm(X - V(98, -52, 5.2 * no) - t[:, None] * q, axis=1)          # dark nostrils, the line between the lips
    G = np.maximum(.92 * np.clip((3.5 * no - hole) / 1.3 + .5, 0, 1), .85 * np.exp(-((yy - my) / .85) ** 2) * sstep(mw + 1.5, mw - 4, z) * (xx > 70)); G = np.maximum(G, .5 * np.exp(-np.hypot(z - mw, (yy - my) * 1.2) ** 2 / 4) * (xx > 70))
    R = np.maximum(R, .55 * np.exp(-((np.hypot((yy + 41) * .9, z - 11.5 * no) - 8.2 * no) / 1.8) ** 2) * (z > 11 * no) * (xx > 74))
    # ---- brows and stubble, strand by strand
    th, arch = w['brow']; zb = z; yb = 19.5 + arch * np.exp(-((zb - 36) / 14) ** 2) - .012 * np.maximum(zb - 38, 0) ** 2 + 1.0; tb = (4.0 * th) * sstep(9, 16, zb) * sstep(58, 36, zb) + .1; dy = (yy - yb) / tb; str_ = ndi.gaussian_filter(np.random.default_rng(5).normal(size=(H_, W_)), (4.2, .8)); str_ = ndi.rotate(np.pad(str_, 200, mode='wrap'), 38, reshape=False, order=1)[200:-200, 200:-200]; str_ = (str_ / str_.std()).ravel(); brow = np.clip(1.25 - np.abs(dy) ** 1.6 + .34 * str_ * (.4 + np.abs(dy)), 0, 1) * (zb > 8) * (zb < 60) * (xx > 30); G = np.maximum(G, np.clip(brow * 1.3, 0, .94)); ro = ro + .15 * brow
    if w['stubble']:
        jaw = sstep(-40, -56, yy - .42 * np.maximum(60 - xx, 0)) * sstep(-128, -112, yy) * sstep(-30, 0, xx) ; mus = sstep(-50, -52, yy) * sstep(30, 22, z) * sstep(-64, -61, yy); beard = np.maximum(jaw * np.clip(sstep(20, 30, np.hypot(z, (yy + 66) * 1.3)) + sstep(-74, -82, yy), 0, 1), mus * .9) * (1 - lp); dots = np.clip(.5 + .5 * noise((H_, W_), .9, 6).ravel(), 0, 1); G = np.maximum(G, beard * w['stubble'] * (.55 + .75 * dots) * (.9 if w['stubble'] < 1 else 1.0))
    # ---- eye: white, iris with a darker edge, pupil, light, lashes
    d = np.hypot(z - EYE[2] + 1.2, yy - EYE[1] + .1); shade = np.clip(op / 3.0, 0, 1); G = np.where(eye, 0, G); R = np.where(eye, .30 * (1 - shade) + .30 * g(EYE + V(11, -1, -12.5), 3.0) / 1, R); B = np.where(eye, .52 + .48 * shade, B); iris = np.clip((7.2 - d) * 2 + .5, 0, 1) * eye; ray_ = .5 + .5 * np.sin(np.arctan2(yy - EYE[1], z - EYE[2] + 1.2) * 34 + 2 * np.sin(d * 3)); pup = np.clip((2.9 - d) * 2 + .5, 0, 1); ring = np.clip((d - 5.6) * 1.2, 0, 1)
    G = np.where(iris > 0, iris * np.maximum(pup, np.maximum(ring * .95, .90 - .14 * ray_ - .18 * np.clip((EYE[1] - yy) / 5, 0, 1) + .5 * (1 - shade))), G); R = np.where(iris > 0, np.maximum(R, iris), R); B = np.where(eye, B * (1 - iris), B); li_ = np.clip((1.35 - np.hypot(z - EYE[2] - 1.4, yy - EYE[1] - 2.7)) * 2 + .5, 0, 1); B = np.maximum(B, li_ * eye); ro = np.where(eye, .10, ro); up_ = (yy > EYE[1] + TILT * (z - EYE[2])) & (np.abs(z - EYE[2]) < 15.5) & (xx > 55); lsh = np.clip(1 - np.abs(op + .1 + .3 * w['lash']) / (.75 + .9 * w['lash']), 0, 1) * up_ * (.72 + .28 * w['lash']); G = np.maximum(G, lsh); B = B * (1 - lsh)
    ll = np.clip(1 - np.abs(op + .5) / .7, 0, 1) * (~up_) * (np.abs(z - EYE[2]) < 14) * (xx > 55) * .45; R = np.maximum(R, ll * 1.4); G = np.maximum(G, np.clip(hair * 1.6 - .35 + .25 * np.clip(noise((H_, W_), (7, .8), 8).ravel(), -2, 2) * (hair < .98), 0, .97)); R = np.where(eye, R, R * (1 - G)); R = np.minimum(R, 1); ro = ro + .1 * hair
    # ---- normals in the frame of the low mesh: interpolate the mesh normal, build the tangent frame from the uv
    P_, NN, TT = me.P, me.N, me.F; nm, tu, tv = raster(me, X); bump = np.zeros((H_, W_)); bump += .015 * noise((H_, W_), (.8, 1.4), 2) * im(1 - lp); bump += im(brow) * .20 * str_.reshape(H_, W_) * .5 + im(hair) * .34 * noise((H_, W_), (16, 1.0), 8); bump += im(lp) * .05 * noise((H_, W_), (3.5, .8), 12); bump *= im(~eye); gx, gy = np.gradient(bump, axis=1), np.gradient(bump, axis=0); Xi = im(X); Xu, Xv = np.gradient(Xi, axis=1).reshape(-1, 3), np.gradient(Xi, axis=0).reshape(-1, 3); lu, lv = np.sum(Xu ** 2, 1) + 1e-4, np.sum(Xv ** 2, 1) + 1e-4; lu, lv = np.maximum(lu, .015), np.maximum(lv, .015); Nh = unit(N - Xu * (gx.ravel() / lu)[:, None] - Xv * (gy.ravel() / lv)[:, None])
    T1 = unit(tu - nm * np.sum(tu * nm, 1, keepdims=True)); B1 = unit(-tv - nm * np.sum(-tv * nm, 1, keepdims=True)); Q = np.linalg.inv(np.stack([T1, B1, nm], 2) + 1e-9 * np.eye(3)); tn = np.einsum('nij,nj->ni', Q, Nh); tn[:, 2] = np.maximum(tn[:, 2], .15); tn = unit(tn)
    s = (slice(0, H_), slice(0, W_)); A['n'][s] = im(tn * .5 + .5); aa = np.clip(ao, 0, 1)
    for k, a_ in (('R', R), ('G', G), ('B', B)): A[k][s] = np.clip(im(a_), 0, 1)
    A['ao'][s] = im(np.clip(.25 + .75 * aa, 0, 1)); A['ro'][s] = im(ro)
    for k in A: A[k][:H_, W_:W_ + 8] = A[k][:H_, W_ - 1:W_]                                    # no seam where the halves meet at the back
    ear_paint(None, A); return me, A


def raster(me, X):
    """Normal and uv derivatives of the low mesh at every texel of the head part of the atlas."""
    n = np.zeros((H_, W_, 3)); tu, tv = np.zeros((H_, W_, 3)), np.zeros((H_, W_, 3)); U = me.UV * 1024
    for f in me.F:
        q = U[f]; lo, hi = np.floor(q.min(0) - .6).astype(int), np.ceil(q.max(0) + .6).astype(int); lo = np.maximum(lo, 0); hi = np.minimum(hi, [W_, H_])
        if (hi <= lo).any(): continue
        x, y = np.meshgrid(np.arange(lo[0], hi[0]) + .5, np.arange(lo[1], hi[1]) + .5); M = np.linalg.inv(np.stack([q[1] - q[0], q[2] - q[0]], 1)); ab = np.stack([x - q[0, 0], y - q[0, 1]], -1) @ M.T; b0 = 1 - ab.sum(-1); k = (ab > -2e-2).all(-1) & (b0 > -2e-2); e1, e2 = me.P[f[1]] - me.P[f[0]], me.P[f[2]] - me.P[f[0]]; J = np.stack([e1, e2], 1) @ M; yy, xx = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]; yy, xx = yy[k], xx[k]
        n[yy, xx] = b0[k][:, None] * me.N[f[0]] + ab[k][:, :1] * me.N[f[1]] + ab[k][:, 1:] * me.N[f[2]]; tu[yy, xx] = J[:, 0]; tv[yy, xx] = J[:, 1]
    bad = np.abs(n).sum(-1) == 0
    if bad.any(): i = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True); n, tu, tv = (a[tuple(i)] for a in (n, tu, tv))
    return unit(n.reshape(-1, 3)), tu.reshape(-1, 3), tv.reshape(-1, 3)


class FacePaint:
    """Looks like Paint to gear_head.paint_mat."""
    def __init__(s, A): s.A, s.h, s.mm = A, np.ones((2, 2)), 1

    def mask(s): return np.round(np.stack([s.A[k] for k in 'RGB'], -1) * 42) / 42             # few steps: small lossless file

    def orm(s, ao=None):
        o = np.stack([s.A['ao'], s.A['ro'], 0 * s.A['ro']], -1); return o.reshape(512, 2, 512, 2, 3).mean((1, 3))

    def normal(s, mm): return s.A['n']


NECKW = lambda P: sstep(-92, -200, P[:, 1])                 # weight of the neck bone


def face(who, quick=False):
    F = head(who); me, A = bake(who, F); m = Mesh().merge(me).merge(me.mirrored()); e = ears(who); E = Mesh().merge(e).merge(e.mirrored()); return m, E, FacePaint(A)
