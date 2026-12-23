"""Hair of the four riders: short hair, stubble and roots painted on the skin (paint), locks of hair as strips (locks) and the picture on them (picture).
Everything is laid out on the average person in mm (x = his left, y up, z forwards) and then stuck to the rider's own head: a lock is a row of points on the skin plus an offset.

    L = locks('deniz')     dict(full=…, worn=…): full = without helmet, worn = always there (lashes, beard, what shows under a helmet)
"""
import numpy as np, numba as nb
import human as H, marks as K
nrm, step = K.nrm, K.step
F32 = np.float32
CROWN = np.array([4., 846., 14.]); NAPE = np.array([0., 676., -30.])


# ==================================================================================================== which way the hair lies
def flow(who, p, N):
    x, y, z = p.T; o = np.zeros_like(x); top = step(772, 806, y); back = step(35, -5, z)
    if who == 'kaan':                                        # short, pushed forwards over the head and up to his right at the front
        a = np.stack([o - .42 - .25 * step(70, 120, z), o + .1, o + .85], 1); b = np.stack([o, o - .85, o - .42 + .3 * back], 1)
    elif who == 'baran':                                     # combed back from the forehead, the sides back and down
        a = np.stack([.12 * np.sign(x) * step(4, 30, np.abs(x)), o, o - 1], 1); b = np.stack([o, o - .50 - .6 * back, o - 1 + .9 * back], 1)
    elif who == 'defne':                                     # from the parting outwards, then drawn back tightly to the nape
        q = x - 13; s = np.where(q >= 0, 1., -1.); near = np.exp(-np.abs(q) / 17) * step(20, 50, z) * top; g = nrm(NAPE - p); side = np.stack([s * 1.0, -.10 * (o + 1), o - .30], 1); w = near[:, None]; d = g * (1 - w) + side * w; d[:, 1] += .32 * step(60, 110, z) * (1 - near) - .15 * step(690, 740, y) * back; return nrm(d)
    else:                                                    # deniz: from the crown to all sides
        d = p - CROWN; d[:, 1] = -.55 * np.abs(d[:, 1]) - 12; return nrm(d)
    return nrm(a * top[:, None] + b * (1 - top[:, None]))


# ==================================================================================================== painted on the skin
def beard_mask(P, ears, ring, seed=7):
    """Short full beard: low line over the cheek, thin towards it, bare beside the tuft under the lip, joined to the moustache, down to the throat above the larynx."""
    from paint import fbm
    X, Y, Z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; n = (fbm(P, .10, 3, seed=seed + 60) - .5) * 9 + (fbm(P, .5, 2, seed=seed + 61) - .5) * 4
    top = np.interp(X, [0, 9, 15, 21, 27, 34, 43, 52, 60, 66, 71, 76], [677.5, 678, 677.5, 675, 669, 663.5, 664, 670, 680, 692, 706, 722]); low = np.interp(Z, [20, 45, 62, 80, 100, 130], [668, 652, 638, 625, 616, 609]); cheek = step(26, 44, X)
    b = step(1.5 - 9 * cheek, -5 - 1 * cheek, top * -1 + Y + n * (.35 + .8 * cheek)) if False else step(3, -4 - 7 * cheek, Y - top + n * (.3 + .7 * cheek)); b = b * step(-4, 9, Y - low + n) * step(40, 54, Z) * (1 - step(.06, .35, ears)) * step(3.2, 6.2, ring)
    b = b * (1 - .80 * np.exp(-(((X - 14) / 5.5) ** 2 + ((Y - 645) / 4.2) ** 2))) * (1 - .55 * np.exp(-((X / 2.4) ** 2 + ((Y - 676) / 5) ** 2))); return np.clip(b, 0, 1)


def fade(who, P):
    """How much hair there is on the skin: 1 = full, .3 = shaved short."""
    X, Y, Z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    if who == 'kaan': return np.clip(.30 + .75 * step(700, 785, Y + 10 * step(40, 0, Z)), 0, 1)
    if who == 'baran': return np.clip(.55 + .5 * step(690, 760, Y), 0, 1)
    return np.ones(len(P))


def paint(Q, who, r, c, hg, ro, m, rng):
    """Roots, short hair and beard on the skin. c linear colour, hg height mm, ro roughness, one value per picture point."""
    from rider_face import WHO, hairline
    w = WHO[who]; P = r.P; hc = Q.lin(w['hair']); e = hairline(who, P, m['hair_edge']); free = 1 - step(.25, .6, m['ears']); f = fade(who, P).astype(F32); B = (step(-5, 9, e) * free * step(596, 612, P[:, 1])).astype(F32); low = step(690, 668, P[:, 1]) * step(30, 0, P[:, 2]); B = B * (1 - low * (1 - step(-2, 26, e)) * .8)
    long_ = np.linalg.norm(r.du, axis=1) / np.maximum(np.linalg.norm(r.dv, axis=1), 1e-9); even = step(4., 2.4, np.maximum(long_, 1 / np.maximum(long_, 1e-9)))[r.t].astype(F32)      # at the pole of the picture single hairs would be drawn as long scratches
    s = B * (.18 + .52 * f) + B * f * .25 * (1 - even); c = c * (1 - s[:, None]) + (c * .22 + hc * .60) * s[:, None]; ro = ro * (1 - .7 * B) + .56 * .7 * B
    p, i = Q.scatter(r, even * (B * .97 + .03 * step(-9, -2, e) * free * step(700, 740, P[:, 1])) * (.55 + .45 * f), 125, rng); n = len(p); long = {'kaan': 4., 'baran': 8., 'defne': 11., 'deniz': 8.}[who]; j = np.stack([Q.fbm(p, .09, 2, seed=w['seed'] + 96 + k) - .5 for k in range(3)], 1) * (.35 if who == 'defne' else .8); tone = rng.uniform(.55, 1.55, n) * (.75 + .5 * Q.fbm(p, .12, 2, seed=w['seed'] + 99))
    a, v, hh = Q.strokes(r, p, lambda x, N: nrm(flow(who, x, N) + j), rng.uniform(.6, 1.2, n) * (1.2 + long * f[i] ** 1.5), rng.uniform(.14, .25, n), rng.uniform(.55, .9, n), tone, 5); c = Q._over(c, a, np.clip(hc * v[:, None], 0, .8)); hg = hg + hh * .55
    if who == 'baran':
        b = beard_mask(P, m['ears'], r.at(r.m.at(K.fields()['ring_mouth'])).astype(F32)).astype(F32) * (1 - m['lips']); s = b * .58; c = c * (1 - s[:, None]) + (c * .30 + hc * .55) * s[:, None]; ro = ro * (1 - .6 * b) + .6 * .6 * b
        for q, (dens, L, wd) in enumerate(((70, 5.5, .24), (55, 7., .22), (30, 7.5, .20))):
            p, _ = Q.scatter(r, step(.05, .75, b), dens, rng); n = len(p); j = np.stack([Q.fbm(p, .16, 2, seed=90 + q + k) - .5 for k in range(3)], 1) * 1.5; cl = Q.fbm(p, .2, 2, seed=80 + q)
            a, v, hh = Q.strokes(r, p, lambda x, N, j=j: nrm(Q._flow(x, N) + j), L * rng.uniform(.6, 1.25, n), wd * rng.uniform(.7, 1.2, n), .72, rng.uniform(.55, 1.6, n) * (.75 + .3 * q) * (.6 + .9 * cl), 6); c = Q._over(c, a, np.clip(hc * 1.15 * v[:, None], 0, .8)); hg = hg + hh * .9
    return c, hg, ro


# ==================================================================================================== locks as strips
def run(p, way, L, steps, rng, stiff=.55):
    """Ways over the skin: → feet (n, k, 3) and normals (n, k, 3) on the average person."""
    from paint import locate
    loc = locate('head'); q, N, _ = loc(p); A, B, last = [q], [N], None
    for _ in range(steps):
        d = way(q, N); d = nrm(d - (d * N).sum(1, keepdims=True) * N); d = d if last is None else nrm(d * (1 - stiff) + last * stiff); last = d; q, N, _ = loc(q + d * (L / steps)[:, None]); A.append(q); B.append(N)
    A, B = np.stack(A, 1), np.stack(B, 1)
    for _ in range(2): B[:, 1:-1] = nrm((B[:, :-2] + B[:, 1:-1] * 2 + B[:, 2:]).reshape(-1, 3)).reshape(B[:, 1:-1].shape); A[:, 1:-1] = (A[:, :-2] + A[:, 1:-1] * 2 + A[:, 2:]) / 4
    return A, B


def strips(A, B, lift, width, cell, rng, wave=None, roll=.35, bright=None, root=.5, keep=None):
    """Locks (feet A, normals B) → strips: lift (n, k) mm above the skin, width (n,) mm, cell (n,) column of the picture, wave = (mm sideways, mm up, turns, mm up at the root)."""
    n, k = A.shape[:2]; t = np.linspace(0, 1, k); P = A + B * lift[:, :, None]; T = np.gradient(P, axis=1); T = T / np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-6); a = (rng.normal(0, roll, n))[:, None, None]; up = B - (B * T).sum(2, keepdims=True) * T; up /= np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-6); W = np.cross(T, up)
    if wave is not None: amp, high, turns = wave; ph = rng.uniform(0, 2 * np.pi, n)[:, None] + t[None] * 2 * np.pi * turns[:, None]; g = (t ** .7)[None]; P = P + W * (np.sin(ph) * amp[:, None] * g)[:, :, None] + up * (np.cos(ph) * high[:, None] * g)[:, :, None]; T = np.gradient(P, axis=1); T = T / np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-6); up = B - (B * T).sum(2, keepdims=True) * T; up /= np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-6); W = np.cross(T, up)
    W2 = W * np.cos(a) + up * np.sin(a); hw = (width[:, None] / 2 * np.interp(t, [0, .15, .7, 1], [.8, 1, 1, .62])[None])[:, :, None]; V = np.stack([P - W2 * hw, P + W2 * hw], 2); foot = np.repeat(A[:, :, None], 2, 2); nn = nrm((up + .45 * np.stack([-W2, W2], 2).transpose(0, 2, 1, 3) * 1. if False else np.repeat(up[:, :, None], 2, 2) + .55 * np.stack([-W2, W2], 2)).reshape(-1, 3))
    u0, v0, u1, v1 = np.array(CELL, float)[cell].T; flip = rng.random(n) < .5; ua, ub = np.where(flip, u1, u0), np.where(flip, u0, u1); uv = np.stack([np.stack([np.repeat(ua[:, None], k, 1), v0[:, None] + (v1 - v0)[:, None] * t[None]], 2), np.stack([np.repeat(ub[:, None], k, 1), v0[:, None] + (v1 - v0)[:, None] * t[None]], 2)], 2)
    b = np.ones(n) if bright is None else bright; col = np.repeat((b[:, None] * (root + (1 - root) * step(0, .55, t))[None])[:, :, None], 2, 2); q = np.arange(n * k * 2).reshape(n, k, 2); a_, b_, c_, d_ = q[:, :-1, 0], q[:, :-1, 1], q[:, 1:, 0], q[:, 1:, 1]; F = np.stack([a_, b_, d_, a_, d_, c_], 3 if False else -1).reshape(-1, 3)
    return dict(foot=foot.reshape(-1, 3), off=(V - foot).reshape(-1, 3), n=nn, uv=uv.reshape(-1, 2), c=col.reshape(-1), F=F)


def join(*L):
    o, out = 0, {}; L = [q for q in L if q is not None]
    for q in L: q = dict(q); q['F'] = q['F'] + o; o += len(q['foot']); [out.setdefault(k, []).append(v) for k, v in q.items()]
    return {k: np.concatenate(v) for k, v in out.items()}


def spread(who, n, region, rng, far=1.):
    """n roots on the skin, evenly spread (the best of many tries), region(P) = 0 … 1."""
    from paint import raster, scatter
    r = raster('head', 512); w = np.clip(region(r.P), 0, 1).astype(F32); p, _ = scatter(r, w, n * 9 / max((w * r.mm[r.t] ** 2).sum() / 100, 1), rng); p = p[rng.permutation(len(p))][:n * 9]; keep = [0]; d = np.linalg.norm(p - p[0], axis=1); s = rng.uniform(.7, 1, len(p)) * far
    for _ in range(min(n, len(p)) - 1): i = int(np.argmax(d * s)); keep.append(i); d = np.minimum(d, np.linalg.norm(p - p[i], axis=1))
    return p[keep]


def inside(who, P, more=0.):
    from paint import raster
    from rider_face import hairline
    r = raster('head', 512); m = r.masks()[0] if not hasattr(r, '_m') else r._m; r._m = m; from scipy.spatial import cKDTree; e = hairline(who, r.P, m['hair_edge']); return e, m


def region(who, lo=0., hi=8.):
    from paint import raster
    e, m = inside(who, None); free = 1 - step(.2, .5, m['ears']); return lambda P: step(lo, hi, e) * free


LOCK, WISP, BEARD = [0, 1, 2, 3, 4], 5, 6                                                     # columns of the picture
CELL = [(i / 8 + .004, .004, (i + 1) / 8 - .004, .996) for i in range(6)] + [(.754, .504, .871, .996), (.879, .504, .996, .996)]
LASH_UP, LASH_LOW = (.752, .004, .998, .245), (.752, .255, .998, .496)


def locks(who):
    """→ dict(full, worn): strips of the rider in the coordinates of the average person."""
    rng = np.random.default_rng(31); way = lambda j=0.: (lambda x, N: flow(who, x, N)); full, worn = [], []; reg = region(who); U = rng.uniform
    def lay(p, L, lift, width, steps=6, jit=.35, wave=None, cells=LOCK, bright=(.72, 1.25), root=.5, roll=.35, w=None, stiff=.55):
        n = len(p); j = rng.normal(0, jit, (n, 3)); A, B = run(p, lambda x, N: nrm((w or (lambda a, b: flow(who, a, b)))(x, N) + j), L, steps, rng, stiff); return strips(A, B, lift, width, rng.choice(cells, n), rng, wave, roll, U(*bright, n), root)
    t = lambda k: np.linspace(0, 1, k + 1)[None]
    if who == 'kaan':
        top = lambda P: reg(P) * step(772, 792, P[:, 1]) ; side = lambda P: reg(P) * step(712, 735, P[:, 1]) * step(800, 780, P[:, 1])
        for layer, (n, hi) in enumerate(((210, .55), (230, 1.))):
            p = spread(who, n, top, rng); n = len(p); z = step(10, 118, p[:, 2]); L = (24 + 20 * z) * U(.8, 1.2, n); h = (7 + 19 * z ** 1.3) * hi * U(.75, 1.2, n); full.append(lay(p, L, 1 + h[:, None] * np.sin(t(5) * 1.75) ** .9, U(6.5, 10, n), 5, .42, (U(0, 1.4, n), U(0, 1.4, n), U(.3, .8, n)), bright=(.62, 1.05) if layer == 0 else (.8, 1.4), root=.42, roll=.45))
        p = spread(who, 70, lambda P: reg(P) * step(26, 10, inside(who, P)[0]) * step(780, 796, P[:, 1]) * step(70, 100, P[:, 2]), rng); n = len(p); full.append(lay(p, U(34, 46, n), 1 + (U(17, 29, n))[:, None] * np.sin(t(5) * 1.5) ** .8, U(6, 9, n), 5, .30, (U(0, 2, n), U(0, 1, n), U(.3, .7, n)), bright=(.8, 1.4), root=.55, roll=.5))
        p = spread(who, 190, side, rng); n = len(p); f = step(715, 785, p[:, 1]); full.append(lay(p, 7 + 13 * f, .5 + (1.5 + 5 * f)[:, None] * t(3) ** .8, U(5, 7.5, n), 3, .30, bright=(.7, 1.15), root=.6, roll=.25))
    elif who == 'baran':
        top = lambda P: reg(P) * step(770, 790, P[:, 1]); side = lambda P: reg(P) * step(690, 715, P[:, 1]) * step(800, 776, P[:, 1])
        for layer, (n, hi) in enumerate(((190, .55), (210, 1.))):
            p = spread(who, n, top, rng); n = len(p); z = step(0, 110, p[:, 2]); L = (40 + 26 * z) * U(.8, 1.2, n); h = (8 + 9 * z) * hi * U(.75, 1.2, n); full.append(lay(p, L, 1 + h[:, None] * np.sin(t(6) * 2.2) ** .75, U(8, 12, n), 6, .22, (U(.5, 2.4, n), U(.3, 1.4, n), U(.6, 1.2, n)), bright=(.62, 1.05) if layer == 0 else (.8, 1.35), root=.45, roll=.30))
        p = spread(who, 60, lambda P: reg(P) * step(26, 10, inside(who, P)[0]) * step(770, 790, P[:, 1]) * step(60, 95, P[:, 2]), rng); n = len(p); full.append(lay(p, U(46, 66, n), 1 + (U(10, 17, n))[:, None] * np.sin(t(6) * 2.1) ** .6, U(7, 10, n), 6, .18, (U(.4, 2, n), U(.2, 1, n), U(.5, 1, n)), bright=(.8, 1.35), root=.55, roll=.35))
        p = spread(who, 210, side, rng); n = len(p); f = step(700, 790, p[:, 1]); full.append(lay(p, 14 + 16 * f, .8 + (3 + 6 * f)[:, None] * np.sin(t(4) * 1.9) ** .7, U(6, 9, n), 4, .24, bright=(.7, 1.2), root=.55, roll=.22))
        p = spread(who, 70, lambda P: reg(P) * step(666, 676, P[:, 1]) * step(716, 700, P[:, 1]) * step(20, 0, P[:, 2]), rng); n = len(p); worn.append(lay(p, U(12, 20, n), .6 + U(1.5, 4, n)[:, None] * t(3), U(5, 8, n), 3, .25, bright=(.7, 1.1), root=.6))
    elif who == 'deniz':
        any_ = lambda P: reg(P) * step(700, 722, P[:, 1])
        for layer, (n, hi, b) in enumerate(((190, .50, (.55, .95)), (200, .85, (.75, 1.2)), (150, 1.15, (.85, 1.45)))):
            p = spread(who, n, any_, rng); n = len(p); y = step(705, 800, p[:, 1]); fr = step(80, 118, p[:, 2]); L = (30 + 30 * y - 6 * fr) * U(.75, 1.2, n); h = (9 + 13 * y) * hi * U(.75, 1.25, n); full.append(lay(p, L, 1 + h[:, None] * np.sin(t(9) * 1.95) ** .7, U(6.5, 10, n), 9, .50, (U(2.0, 4.6, n), U(1.6, 3.8, n), U(.9, 1.9, n)), bright=b, root=.42, roll=.55, stiff=.72))
        p = spread(who, 80, lambda P: reg(P) * step(664, 674, P[:, 1]) * step(716, 700, P[:, 1]) * step(28, 6, P[:, 2]), rng); n = len(p); worn.append(lay(p, U(20, 34, n), .6 + U(3, 9, n)[:, None] * t(6) ** .8, U(5, 8, n), 6, .45, (U(1.4, 3.2, n), U(1, 2.6, n), U(.8, 1.5, n)), bright=(.7, 1.3), root=.55))
        p = spread(who, 16, lambda P: reg(P) * step(715, 725, P[:, 1]) * step(752, 742, P[:, 1]) * step(66, 74, P[:, 2]), rng); n = len(p); worn.append(lay(p, U(14, 22, n), .6 + U(2, 5, n)[:, None] * t(5), U(4, 6, n), 5, .35, (U(1, 2.4, n), U(.8, 2, n), U(.7, 1.2, n)), bright=(.75, 1.2), root=.6, w=lambda x, N: np.tile([0., -1., .05], (len(x), 1))))
    else:
        for layer, (n, hi, b) in enumerate(((200, .45, (.62, 1.0)), (230, 1., (.8, 1.35)))):
            p = spread(who, n, lambda P: reg(P) * step(694, 712, P[:, 1]), rng); n = len(p); d = np.linalg.norm(p - NAPE, axis=1); L = np.minimum(d * 1.15, 120) * U(.75, 1.0, n); h = (3 + 7 * step(700, 800, p[:, 1])) * hi * U(.7, 1.2, n); full.append(lay(p, L, .8 + h[:, None] * np.sin(t(8) * 2.9 + .12) ** .6 if False else .8 + h[:, None] * np.clip(np.sin(np.minimum(t(8) * 2.4 + .15, 2.6)), .15, 1) ** .7, U(9, 14, n), 8, .12, (U(0, 1.5, n), U(0, .8, n), U(.3, .9, n)), bright=b, root=.62, roll=.18, stiff=.4))
        front = lambda P: reg(P) * step(20, 8, inside(who, P)[0]) * step(730, 750, P[:, 1]) * step(56, 70, P[:, 2]); p = spread(who, 90, front, rng); n = len(p); full.append(lay(p, U(70, 105, n), .7 + U(3, 7, n)[:, None] * np.sin(t(8) * 2.5 + .2) ** .7, U(7, 11, n), 8, .10, (U(0, 1.6, n), U(0, .8, n), U(.3, .9, n)), bright=(.8, 1.4), root=.7, roll=.2, stiff=.4))
        p = spread(who, 110, lambda P: reg(P) * step(664, 674, P[:, 1]) * step(712, 700, P[:, 1]) * step(48, 30, P[:, 2]), rng); n = len(p); d = np.linalg.norm(p - NAPE, axis=1); worn.append(lay(p, np.clip(d * .95, 8, 80), .8 + U(2, 5, n)[:, None] * np.sin(t(5) * 2.4 + .2), U(6, 10, n), 5, .10, bright=(.75, 1.25), root=.7, roll=.15, stiff=.3))
        q = np.array([[s * x, y, z] for s in (1, -1) for x, y, z in ((61, 748, 88), (64, 741, 80), (66, 735, 74))], float); n = len(q); worn.append(lay(q, U(44, 74, n), 1 + U(4, 9, n)[:, None] * np.sin(t(8) * 2.6), U(3.0, 4.6, n), 8, .10, (U(2, 4.5, n), U(1, 2.5, n), U(.6, 1.1, n)), cells=[WISP], bright=(.9, 1.4), root=.8, w=lambda x, N: np.stack([np.zeros(len(x)), -np.ones(len(x)), .30 * step(735, 700, x[:, 1])], 1)))      # fine locks before the ears
    if who == 'baran':
        from paint import raster, _flow
        r = raster('head', 512); _, m = inside(who, None); b = beard_mask(r.P, m['ears'], r.at(r.m.at(K.fields()['ring_mouth']))) * (1 - m['lips']); p = spread(who, 760, lambda P: step(.35, .9, b), rng); n = len(p); under = step(640, 618, p[:, 1]); lip = step(664, 668, p[:, 1]) * step(30, 22, np.abs(p[:, 0]))
        worn.append(lay(p, (8.5 + 4 * under - 2.5 * lip) * U(.75, 1.25, n), .3 + ((1.6 + 2.4 * under - .4 * lip) * U(.6, 1.4, n))[:, None] * t(2), U(4, 6.5, n) - lip, 2, .40, cells=[BEARD, BEARD + 1], bright=(.65, 1.55), root=.7, roll=.4, w=_flow))
    return dict(full=join(*full) if full else None, worn=join(*worn) if worn else None)


# ==================================================================================================== the picture on the strips
@nb.njit(cache=True)
def _line(cov, col, X, W, y0, y1, b, a):
    h, w = cov.shape
    for y in range(y0, y1):
        c, r = X[y], W[y]
        for x in range(max(int(c - r - 1), 0), min(int(c + r + 2), w)):
            k = min(max(r + .5 - abs(x + .5 - c), 0.), 1.) * a
            if k > .01: e = (x + .5 - c) / (r + .5); cov[y, x] = 1 - (1 - cov[y, x]) * (1 - k); col[y, x] = col[y, x] * (1 - k) + b * (1 - .35 * e * e) * k


def lock(w, h, n, rng, tip=.5, wide=2.2, short=.70, wave=.03, spreadx=.44, start=.03):
    cov, col = np.zeros((h, w)), np.full((h, w), .6); t = np.arange(h) / h; order = np.argsort(rng.random(n))
    for i in order:
        x0 = .5 + rng.uniform(-1, 1) * spreadx; xc = .5 + rng.normal(0, .10) + (x0 - .5) * (1 - tip); e = rng.uniform(short, .995); s = rng.uniform(0, start); u = np.clip((t - s) / (e - s), 0, 1); x = x0 + (xc - x0) * u ** 1.7 + wave * np.sin(u * rng.uniform(2, 5) + rng.uniform(0, 6)) * u + rng.normal(0, .004) * np.sin(u * 14); r = wide * rng.uniform(.6, 1.15) * (1 - .75 * u ** 2.2)
        _line(cov, col, x * w, r * w / 128, int(s * h), int(e * h), rng.uniform(.50, 1.50), .97)
    return cov, col


def picture(who, S=1024):
    """→ (S / 2, S, 4): six locks, two tufts of beard, lashes; colour of the rider's hair with lighter and darker strands."""
    from paint import lin, srgb, lash
    from rider_face import WHO
    q = 2; rng = np.random.default_rng(WHO[who]['seed'] + 50); W, Hh = S * q, S * q // 2; A, B = np.zeros((Hh, W)), np.full((Hh, W), .7); c = W // 8; m = c // 16
    for i, (n, tip, wide, short, wave, sp) in enumerate(((62, .35, 2.6, .80, .02, .45), (56, .60, 2.5, .74, .03, .44), (46, .75, 2.4, .68, .04, .42), (40, .85, 2.3, .62, .05, .40), (50, .50, 2.4, .60, .06, .43), (11, .70, 1.5, .60, .07, .30))): a, b = lock(c - 2 * m, Hh, n, rng, tip, wide, short, wave, sp); A[:, i * c + m:(i + 1) * c - m] = a; B[:, i * c + m:(i + 1) * c - m] = b
    for i in (6, 7): a, b = lock(c - 2 * m, Hh // 2, 26, rng, .35, 2.5, .50, .05, .42, .18); A[Hh // 2:, i * c + m:(i + 1) * c - m] = a; B[Hh // 2:, i * c + m:(i + 1) * c - m] = b
    A, B = (x.reshape(Hh // q, q, S, q).mean((1, 3)) for x in (A, B)); hc = lin(WHO[who]['hair']); im = np.zeros((Hh // q, S, 4), F32); k = B[..., None]; warm = np.array([1.10, 1.0, .88], F32); im[..., :3] = np.clip(hc * k * 1.25 * (1 + (warm - 1) * np.clip(k - .8, 0, 1)), 0, 1); im[..., 3] = np.clip(A * 1.15, 0, 1)
    f = S // 4
    for up, y0 in ((True, 0), (False, S // 8)): l = lash(f, up, '#120c09', seed=4, density=1.25 if who == 'defne' else 1., length=1.); l = l[:S // 8] if l.shape[0] >= S // 8 else np.pad(l, ((0, S // 8 - l.shape[0]), (0, 0), (0, 0))); im[y0:y0 + S // 8, S - f:, :3] = lin(l[..., :3]); im[y0:y0 + S // 8, S - f:, 3] = np.clip(l[..., 3] * (1.3 if up else .8), 0, 1)
    im[..., :3] = srgb(im[..., :3]); return im
