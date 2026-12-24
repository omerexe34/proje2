"""Hair of the four riders: short hair, stubble and roots painted on the skin (paint), locks of hair as strips (locks) and the picture on them (picture).
Everything is laid out on the average person in mm (x = his left, y up, z forwards) and then stuck to the rider's own head: a lock is a row of points on the skin plus an offset.

    L = locks('deniz')     dict(full=…, worn=…): full = without helmet, worn = always there (lashes, beard, what shows under a helmet)

How a haircut ends: `CUT` = line where the long hair of a man with a fade stops, `fade` = stubble below it (lighter in even steps for the eye), `rider_face.NAPE` = clean line at the nape.
A lock on the screen is only 15 to 25 pixels wide, its strands melt together. So a cell of the picture has fewer strands towards the root, both sides and the end: what is drawn is a soft tuft, never a ribbon.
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
        q = x - 13; s = np.where(q >= 0, 1., -1.); near = np.exp(-np.abs(q) / 17) * step(20, 50, z) * top; g = nrm(NAPE - p); side = np.stack([s * 1.0, -.10 * (o + 1), o - .30], 1); w = near[:, None]; d = g * (1 - w) + side * w; d[:, 1] += .32 * step(60, 110, z) * (1 - near) - .15 * step(690, 740, y) * back + 1.7 * step(749, 735, y) * step(12, 26, z) * step(56, 66, np.abs(x)); return nrm(d)      # (over the ears, not across them)
    else:                                                    # deniz: from the crown to all sides
        d = p - CROWN; d[:, 1] = -.55 * np.abs(d[:, 1]) - 12; return nrm(d)
    return nrm(a * top[:, None] + b * (1 - top[:, None]))


# ==================================================================================================== painted on the skin
def beard_mask(P, ears, ring, seed=7):
    """Short full beard: low line over the cheek, thin towards it, bare beside the tuft under the lip, joined to the moustache, down to the throat above the larynx."""
    from paint import fbm
    X, Y, Z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; n = (fbm(P, .10, 3, seed=seed + 60) - .5) * 9 + (fbm(P, .5, 2, seed=seed + 61) - .5) * 4
    top = np.interp(X, [0, 9, 15, 21, 27, 34, 43, 52, 60, 66, 71, 76], [677.5, 678, 677.5, 675, 669, 663.5, 664, 670, 680, 692, 706, 722]); low = np.interp(Z, [20, 45, 62, 80, 100, 130], [668, 652, 638, 625, 616, 609]); cheek = step(26, 44, X)
    b = step(3, -4 - 7 * cheek, Y - top + n * (.3 + .7 * cheek)); rear = np.interp(Y, [622, 636, 650, 664, 678, 692, 704], [57, 55, 55, 57, 61, 65, 67]); b = b * step(-4, 9, Y - low + n) * step(-6, 9, Z - rear + n * .8) * (1 - step(.06, .35, ears)) * step(1.8, 7.6, ring + n * .45)
    b = b * (1 - .30 * np.exp(-(((X - 14) / 5.5) ** 2 + ((Y - 645) / 4.2) ** 2))) * (1 - .55 * np.exp(-((X / 2.4) ** 2 + ((Y - 676) / 5) ** 2))); side = step(60, 66, X) * step(64, 68, Z) * step(86, 77, Z - (735 - Y) * .16 + n * .8) * step(752, 738, Y) * step(672, 690, Y) * (1 - step(.06, .35, ears))      # the sideburn leads into the beard
    return np.clip(np.maximum(b, side), 0, 1)


CUT = dict(kaan=([-45, -10, 12, 28, 42, 58, 72, 84, 100], [731, 733, 738, 746, 752, 751, 743, 738, 738]), baran=([-45, -10, 10, 22, 32, 44, 58, 70, 84, 100], [714, 714, 717, 727, 742, 748, 743, 727, 720, 720]))


def cut(who, P, rough=1.):
    """Millimetres above the line where the long hair ends and the fade begins (men with a fade; everybody else: far above)."""
    if who not in CUT: return np.full(len(P), 99.)
    from paint import fbm
    Q = np.stack([np.arctan2(P[:, 0], 20 - P[:, 2]) * 62, P[:, 1] * .12, P[:, 1] * 0], 1); return P[:, 1] - np.interp(P[:, 2], *CUT[who]) + step(40, 24, P[:, 2]) * ((fbm(Q, .045, 2, seed=75) - .5) * 11 * (.4 + .6 * rough) + (fbm(Q, .30, 2, seed=76) - .5) * 9 * rough)      # never one straight line round the back of the head


FADE = dict(kaan=(-3., -49.), baran=(-2., -42.))      # millimetres above the cut line where the fade begins and where it ends


def fade(who, P):
    """How much hair there is on the skin: 1 = full, running out to shaved skin over three centimetres below the long hair."""
    if who not in CUT: return np.ones(len(P))
    from paint import fbm
    c = cut(who, P); Q = np.stack([np.arctan2(P[:, 0], 20 - P[:, 2]) * 62, P[:, 1] * .15, P[:, 1] * 0], 1); t = np.clip((-9 - c) / dict(kaan=39., baran=35.)[who], 0, 1); t = np.clip(t + (t * (1 - t) * 4) * (.12 * (fbm(Q, .09, 2, seed=71) - .5) + .26 * (fbm(Q, .34, 2, seed=72) - .5)), 0, 1); front = (1 - t ** 1.15) * (1 - .55 * step(.0, .5, t)) + .55 * step(.0, .5, t) * (1 - t) ** 1.25
    top, low = FADE[who]; Q = np.stack([np.arctan2(P[:, 0], 20 - P[:, 2]) * 62, P[:, 1] * .15, P[:, 1] * 0], 1); c = cut(who, P, 0.) + 5 * (fbm(Q, .035, 2, seed=73) - .5)      # (at the back one picture point is ten times wider than high: only slow changes, everything finer becomes a smear; the short hairs there lie on the shell, mass())
    t = np.clip((top - c) / (top - low), 0, 1); t = np.clip(t + t * (1 - t) * 4 * .07 * (fbm(Q, .06, 2, seed=71) - .5), 0, 1); t = .5 * t + .5 * t * t * (3 - 2 * t)
    k = step(52, 36, P[:, 2]); return front * (1 - k) + k * np.clip((1.02 * (1 - (.244 + .756 * t) ** 2.2) - .04) / .95, 0, 1)      # even steps for the eye (measured in the game's picture), beginning under the ends of the locks: a stretch of full paint below them reads as a band


def _ear(r, m):
    from scipy.spatial import cKDTree
    return cKDTree(r.P[m['ears'] > .6]).query(r.P, workers=-1)[0].astype(F32)


def paint(Q, who, r, c, hg, ro, m, rng):
    """Roots, short hair and beard on the skin. c linear colour, hg height mm, ro roughness, one value per picture point. → the same and how much bare skin is left"""
    from rider_face import WHO, hairline
    w = WHO[who]; P = r.P; hc = Q.lin(w['hair']); e = hairline(who, P, m['hair_edge']); free = 1 - step(.25, .6, m['ears']); f = fade(who, P).astype(F32); near = _ear(r, m)
    if who == 'baran': top = step(722, 733, P[:, 1]) * step(34, 46, P[:, 2]) * step(78, 68, P[:, 2]); e = np.where(top > 0, np.maximum(e, np.minimum(near * 1.5 + 1, 46 * top - 40)), e); f = np.maximum(f, .92 * top * step(0, 3, near)).astype(F32)      # full down to the root of the ear, no pale ring between the side hair and the ear
    ahead = step(44, 62, P[:, 2]).astype(F32); c = c * (1 - (.24 * step(-13, 1, e) * ahead * free)[:, None] * np.array([.80, 1., 1.06], F32))
    men = who in CUT; back = step(40, 30, P[:, 2]) if men else 0; soft = step(-8, 3, e) * (1 - ahead) + step(-4, 7.5, e) ** 1.1 * ahead; B = ((soft * (1 - back) + step(-3, 9, e) * (.35 + .65 * step(0, 18, e)) * back) * (1 - step(.45, .8, m['ears'])) * step(596, 612, P[:, 1])).astype(F32); low = 0 if men else step(690, 668, P[:, 1]) * step(30, 0, P[:, 2]); B = B * (1 - low * (1 - step(-2, 26, e)) * .8)
    warm = (ahead * step(738, 752, P[:, 1])).astype(F32) if men else np.ones(len(P), F32)
    long_ = np.linalg.norm(r.du, axis=1) / np.maximum(np.linalg.norm(r.dv, axis=1), 1e-9); even = step(4., 2.4, np.maximum(long_, 1 / np.maximum(long_, 1e-9)))[r.t].astype(F32)      # at the pole of the picture single hairs would be drawn as long scratches
    s = B * (np.clip(.04 + .95 * f, 0, .985) + .010 * step(.93, 1, f) if men else np.clip(.96 + .10 * (1 - even), 0, .96)); sh = (np.ones(len(P)) if men else .58 + .42 * step(5, 16, near)).astype(F32); c = c * (1 - s[:, None]) ** (np.array([.90, 1.0, 1.10], F32) + warm[:, None] * np.array([-.10, .05, .15], F32)) + (c * (.014 if men else .03) + hc * .82) * (s * sh)[:, None]; grey = (.30 * step(0, .45, s) * (1 - warm))[:, None] if men else 0; c = c + ((c @ np.array([.3, .59, .11], F32))[:, None] * np.array([1.16, 1., .86], F32) - c) * grey; matt = np.where(P[:, 2] < 40, .84, .56 + .26 * ahead) if men else .56 + .26 * ahead; ro = ro * (1 - .7 * B) + matt * .7 * B
    p, i = Q.scatter(r, even * (B * (.97 + .55 * step(12, 2, np.minimum(e, near))) + (.03 * step(-9, -2, e) + .50 * step(-6, 3, e) * step(9, 3, e) * ahead) * free * step(700, 740, P[:, 1])) * (.25 + .75 * f if men else 1), 125, rng); n = len(p); long = {'kaan': 4., 'baran': 8., 'defne': 11., 'deniz': 8.}[who]; j = np.stack([Q.fbm(p, .09, 2, seed=w['seed'] + 96 + k) - .5 for k in range(3)], 1) * (.35 if who == 'defne' else .8); thin = step(7, -4, e[i]) * ahead[i]; j = j * (1 + 1.1 * thin)[:, None]; tone = rng.uniform(.55, 1.55, n) * (.75 + .5 * Q.fbm(p, .12, 2, seed=w['seed'] + 99)) * sh[i] * (1 + .5 * thin)
    a, v, hh = Q.strokes(r, p, lambda x, N: nrm(flow(who, x, N) + j), rng.uniform(.6, 1.2, n) * (1. + long * (step(.72, 1, f[i]) if men else f[i])), rng.uniform(.14, .25, n) * (1 - .32 * thin), rng.uniform(.55, .9, n) * (.45 + .55 * f[i]) * (1 - .30 * thin), tone, 5); c = Q._over(c, a, np.clip(hc * v[:, None] * (1 + step(8, -3, e) * ahead)[:, None] ** np.array([.55, .10, -.25], F32), 0, .8)); hg = hg + hh * .55; a0, s0 = a, s
    if who == 'defne':                                                                      # short new hair along forehead, temples and nape: fine curved hairs in front of the line, so that it has no edge
        p, i = Q.scatter(r, even * free * step(-7, 1, e) * step(10, 3, e) * np.maximum(step(40, 60, P[:, 2]), .45 * step(20, 0, P[:, 2])), 26, rng); n = len(p); j = np.stack([Q.fbm(p, .22, 2, seed=300 + k) - .5 for k in range(3)], 1) * 2.6; aside = rng.choice([-1., 1.], n)[:, None]
        a, v, hh = Q.strokes(r, p, lambda x, N: nrm(-.55 * flow(who, x, N) + .5 * aside * np.cross(N, flow(who, x, N)) + j), rng.uniform(4, 12, n), rng.uniform(.10, .18, n), rng.uniform(.30, .72, n) * np.where(p[:, 2] > 40, 1, .6), rng.uniform(1., 1.9, n), 7, .8); c = Q._over(c, a, np.clip(hc * v[:, None], 0, .8)); hg = hg + hh * .3
    if who == 'baran':
        rm = r.at(r.m.at(K.fields()['ring_mouth'])).astype(F32); over = step(659, 664, P[:, 1]); q = np.stack([P[:, 0], P[:, 1] * .15, P[:, 2] * .3], 1); b = beard_mask(P, m['ears'], rm).astype(F32); c = c * (1 - (.42 * step(2.0, 4.6, rm) * (1 - over) * m['lips'])[:, None] * np.array([.85, 1., 1.02], F32)); free_ = 1 - m['lips'] * (1 - over) - over * step(7.6, 4.2, rm + 2.0 * (Q.fbm(q, .55, 2, seed=77) - .5)); b = b * free_; s = step(0, .60, b) * .985; c = c * (1 - s[:, None]) + (c * .01 + hc * .44) * s[:, None]; ro = ro * (1 - .6 * b) + .6 * .6 * b
        for q, (dens, L, wd) in enumerate(((70, 5.5, .24), (55, 7., .22), (30, 7.5, .20))):
            p, _ = Q.scatter(r, step(.05, .75, b), dens, rng); n = len(p); j = np.stack([Q.fbm(p, .16, 2, seed=90 + q + k) - .5 for k in range(3)], 1) * 1.5; cl = Q.fbm(p, .2, 2, seed=80 + q)
            a, v, hh = Q.strokes(r, p, lambda x, N, j=j: nrm(Q._flow(x, N) + j), L * rng.uniform(.6, 1.25, n), wd * rng.uniform(.7, 1.2, n), .72, rng.uniform(.55, 1.6, n) * (.75 + .3 * q) * (.6 + .9 * cl), 6); c = Q._over(c, a, np.clip(hc * 1.15 * v[:, None], 0, .8)); hg = hg + hh * .9
        p, _ = Q.scatter(r, (step(663, 666, P[:, 1]) * step(674, 669, P[:, 1]) * step(27, 22, np.abs(P[:, 0])) * step(1.2, 3., np.abs(P[:, 0])) * (P[:, 2] > 120)).astype(F32), 74, rng); n = len(p); o = np.sign(p[:, :1]) * (.35 + .022 * np.abs(p[:, :1])); way = np.concatenate([o, np.full((n, 1), -1.), np.zeros((n, 1))], 1) + rng.normal(0, .16, (n, 3))      # single hairs of the moustache fall over the edge of the upper lip
        a, v, hh = Q.strokes(r, p, lambda x, N: way, rng.uniform(4, 9, n), rng.uniform(.14, .25, n), rng.uniform(.6, .95, n), rng.uniform(.6, 1.2, n), 5); c = Q._over(c, a, np.clip(hc * v[:, None], 0, .8)); hg = hg + hh * .5
    return c, hg, ro, ((1 - np.clip(s0, 0, 1)) * (1 - .8 * a0) * (1 - .92 * step(-9, 0, e) * ahead * free) * (1 - .92 * step(0, .22, b) if who == 'baran' else 1)).astype(F32)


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


def strips(A, B, lift, width, cell, rng, wave=None, roll=.35, bright=None, root=.5, tilt=.55):
    """Locks (feet A, normals B) → strips: lift (n, k) mm above the skin, width (n,) mm, cell (n,) column of the picture, wave = (mm sideways, mm up, turns, mm up at the root)."""
    n, k = A.shape[:2]; t = np.linspace(0, 1, k); P = A + B * lift[:, :, None]; T = np.gradient(P, axis=1); T = T / np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-6); a = (rng.normal(0, roll, n))[:, None, None]; up = B - (B * T).sum(2, keepdims=True) * T; up /= np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-6); W = np.cross(T, up)
    if wave is not None: amp, high, turns = wave; ph = rng.uniform(0, 2 * np.pi, n)[:, None] + t[None] * 2 * np.pi * turns[:, None]; g = (t ** .7)[None]; P = P + W * (np.sin(ph) * amp[:, None] * g)[:, :, None] + up * (np.cos(ph) * high[:, None] * g)[:, :, None]; T = np.gradient(P, axis=1); T = T / np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-6); up = B - (B * T).sum(2, keepdims=True) * T; up /= np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-6); W = np.cross(T, up)
    W2 = W * np.cos(a) + up * np.sin(a); hw = (width[:, None] / 2 * np.interp(t, [0, .15, .42, .72, 1], [.8, 1, .88, .50, .12])[None])[:, :, None]; V = np.stack([P - W2 * hw, P + W2 * hw], 2); foot = np.repeat(A[:, :, None], 2, 2); base = up if tilt > .4 else nrm(.35 * up + .65 * B); nn = nrm((np.repeat(base[:, :, None], 2, 2) + tilt * np.stack([-W2, W2], 2)).reshape(-1, 3))      # loose locks take the light like the hair they lie on
    u0, v0, u1, v1 = np.array(CELL, float)[cell].T; flip = rng.random(n) < .5; ua, ub = np.where(flip, u1, u0), np.where(flip, u0, u1); uv = np.stack([np.stack([np.repeat(ua[:, None], k, 1), v0[:, None] + (v1 - v0)[:, None] * t[None]], 2), np.stack([np.repeat(ub[:, None], k, 1), v0[:, None] + (v1 - v0)[:, None] * t[None]], 2)], 2)
    b = np.ones(n) if bright is None else bright; col = np.repeat((b[:, None] * (root + (1 - root) * step(0, .55, t))[None])[:, :, None], 2, 2); q = np.arange(n * k * 2).reshape(n, k, 2); a_, b_, c_, d_ = q[:, :-1, 0], q[:, :-1, 1], q[:, 1:, 0], q[:, 1:, 1]; F = np.stack([a_, b_, d_, a_, d_, c_], -1).reshape(-1, 3)
    return dict(foot=foot.reshape(-1, 3), off=(V - foot).reshape(-1, 3), n=nn, uv=uv.reshape(-1, 2), c=col.reshape(-1), F=F, t=np.repeat(T[:, :, None], 2, 2).reshape(-1, 3), h=((V - foot) * np.repeat(B[:, :, None], 2, 2)).sum(3).reshape(-1))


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
    r = raster('head', 512); m = r.masks()[0] if not hasattr(r, '_m') else r._m; r._m = m; k = r.__dict__.setdefault('_in', {})
    if who not in k: k[who] = hairline(who, r.P, m['hair_edge'])
    return k[who], m


def edge(who, P):
    """How far (mm) points lie inside the hair: from the hairline and from the ear, whichever is nearer."""
    from paint import raster
    from scipy.spatial import cKDTree
    r = raster('head', 512); e, m = inside(who, None)
    if not hasattr(r, '_near'): r._near = cKDTree(r.P), cKDTree(r.P[m['ears'] > .6])
    return np.minimum(e[r._near[0].query(P)[1]], r._near[1].query(P)[0] * 1.1 - (4 if who == 'defne' else 6))


def skin_n(P):
    """Direction of the skin under points of the average person."""
    from scipy.spatial import cKDTree
    f = H.part('head', 1); c = f.canon * 1000; N = H.normals(c, f.f); d, i = cKDTree(c).query(P, 4); w = 1 / np.maximum(d, .2) ** 2; return nrm((N[i] * w[..., None]).sum(1))


def grow(x, N):
    """Growth of the beard: down and slightly forwards on the cheek, down on the chin, forwards under the jaw, the moustache outwards and down."""
    X, Y = x[:, 0], x[:, 1]; s = np.sign(X); lip = step(660, 667, Y) * step(36, 26, np.abs(X)); under = step(-.25, -.75, N[:, 1]); cheek = step(26, 48, np.abs(X))
    d = np.stack([s * (1.15 * lip - .10 * cheek), -1. + .45 * lip + .35 * under, .30 * cheek * (1 - lip) + .75 * under], 1); d = nrm(d); return nrm(d - N * (d * N).sum(1, keepdims=True))


def region(who, lo=3., hi=11.):
    from paint import raster
    e, m = inside(who, None); free = 1 - step(.2, .5, m['ears']); return lambda P: step(lo, hi, e) * free


LOCK, WISP, BEARD = [1, 2, 3, 4], 5, 6                                                        # columns of the picture (0 = the dense one, for the braid)
CELL = [(i / 8 + .004, .004, (i + 1) / 8 - .004, .996) for i in range(6)] + [(.754, .504, .871, .996), (.879, .504, .996, .996)]
LASH_UP, LASH_LOW = (.752, .004, .998, .245), (.752, .255, .998, .496)


def locks(who, many=1):
    """→ dict(full, worn): strips of the rider in the coordinates of the average person. many > 1: that many times more locks, for the picture of the closed mass (mass)"""
    dense = many > 1; M = lambda n, loose=1.: int(n * many) if dense else int(n * loose); rise = 1. if dense else 1.02
    rng = np.random.default_rng(31); way = lambda j=0.: (lambda x, N: flow(who, x, N)); full, worn = [], []; reg = region(who); U = rng.uniform
    def lay(p, L, lift, width, steps=6, jit=.35, wave=None, cells=LOCK, bright=(.72, 1.25), root=.5, roll=.35, w=None, stiff=.55):
        n = len(p); j = rng.normal(0, jit, (n, 3)); up = step(88, 104, p[:, 2]) * (who in ('kaan', 'deniz'))
        if w is None and not dense: lift = .6 + (lift - .6) * np.maximum(up, .25 + .75 * step(4, 24, edge(who, p)))[:, None]      # hair that is combed back rises slowly out of the skin, no cap
        A, B = run(p, lambda x, N: nrm((w or (lambda a, b: flow(who, a, b)))(x, N) + j), L, steps, rng, stiff); return strips(A, B, lift * rise, width, cells if len(cells) == n else rng.choice(cells, n), rng, wave, roll, U(*bright, n) if dense or w is not None else 1 + (U(*bright, n) - np.mean(bright)) * .55, root if dense or w is not None else .92, tilt=.55 if dense else .22)
    t = lambda k: np.linspace(0, 1, k + 1)[None]
    if who == 'kaan':
        top = lambda P: reg(P) * step(764, 784, P[:, 1]); side = lambda P: reg(P) * step(-16, -9, cut(who, P)) * step(800, 780, P[:, 1])
        for layer, (n, hi) in enumerate(((250, .55), (240, 1.))):
            if not dense and layer == 0: continue
            p = spread(who, M(n, .98), top, rng); n = len(p); z = step(10, 118, p[:, 2]); L = (27 + 22 * z) * U(.8, 1.2, n); L = L if dense else np.minimum(L, edge(who, p) * 1.05 + U(10, 17, n)); h = (7 + 19 * z ** 1.3) * hi * U(.75, 1.2, n) * (.26 + .74 * step(768, 818, p[:, 1])); full.append(lay(p, L, 1 + h[:, None] * np.sin(t(5) * (1.75 if dense else 2.35)) ** .9, U(5, 8, n), 5, .26 if dense else .20, (U(0, 1.4, n), U(0, 1.4, n), U(.3, .8, n)), bright=(.62, 1.05) if layer == 0 else (.85, 1.2), root=.42, roll=.40 if dense else .18))
        p = spread(who, M(90, 1.), lambda P: reg(P) * step(30, 12, inside(who, P)[0]) * step(770, 786, P[:, 1]) * step(70, 100, P[:, 2]), rng); n = len(p); full.append(lay(p, U(26, 36, n) if dense else np.minimum(U(26, 36, n), edge(who, p) * 1.05 + U(12, 20, n)), 1 + (U(11, 16, n) * (1 if dense else .85))[:, None] * np.sin(t(5) * (1.7 if dense else 2.45)) ** .8, U(6, 9, n), 5, .16 if dense else .12, (U(0, 1, n), U(0, .6, n), U(.3, .7, n)), bright=(.8, 1.4) if dense else (.85, 1.15), root=.55, roll=.5 if dense else .18))
        side = side if dense else (lambda P: reg(P) * step(752, 772, P[:, 1]) * step(800, 780, P[:, 1])); p = spread(who, M(260, .14), side, rng); n = len(p); f = step(715, 785, p[:, 1]); full.append(lay(p, 9 + 15 * f, .5 + (1.2 + 5.3 * f)[:, None] * t(3) ** .8, U(5, 7.5, n), 3, .30, bright=(.7, 1.15), root=.6, roll=.25))
    elif who == 'baran':
        top = lambda P: reg(P) * step(770, 790, P[:, 1]); side = lambda P: reg(P) * step(-16, -9, cut(who, P)) * step(800, 776, P[:, 1])
        for layer, (n, hi) in enumerate(((190, .55), (210, 1.))):
            if not dense and layer == 0: continue
            p = spread(who, M(n, .86), top, rng); n = len(p); z = step(0, 110, p[:, 2]); L = (40 + 26 * z) * U(.8, 1.2, n); h = (8 + 9 * z) * hi * U(.75, 1.2, n) * (1 if dense else .84); full.append(lay(p, L, 1 + h[:, None] * np.sin(t(6) * 2.2) ** .75, U(8, 12, n), 6, .22, (U(.5, 2.4, n), U(.3, 1.4, n), U(.6, 1.2, n)), bright=(.62, 1.05) if layer == 0 else (.8, 1.35), root=.45, roll=.30))
        p = spread(who, M(60, 1.), lambda P: reg(P) * step(26, 10, inside(who, P)[0]) * step(770, 790, P[:, 1]) * step(60, 95, P[:, 2]), rng); n = len(p); full.append(lay(p, U(46, 66, n), 1 + (U(10, 17, n) * (1 if dense else .84))[:, None] * np.sin(t(6) * 2.1) ** .6, U(7, 10, n), 6, .18, (U(.4, 2, n), U(.2, 1, n), U(.5, 1, n)), bright=(.8, 1.35), root=.55, roll=.35))
        side = side if dense else (lambda P: reg(P) * step(742, 762, P[:, 1]) * step(800, 776, P[:, 1])); p = spread(who, M(230, .15), side, rng); n = len(p); f = step(700, 790, p[:, 1]); full.append(lay(p, 14 + 16 * f, .8 + (3 + 6 * f)[:, None] * np.sin(t(4) * 1.9) ** .7, U(6, 9, n), 4, .24, bright=(.7, 1.2), root=.55, roll=.22))
    elif who == 'deniz':
        any_ = lambda P: reg(P) * (step(672, 684, P[:, 1]) if dense else step(700, 722, P[:, 1])) * (1 if dense else 1 - step(764, 752, P[:, 1]) * step(4, 14, P[:, 2]))
        for layer, (n, hi, b) in enumerate(((190, .50, (.55, .95)), (200, .85, (.75, 1.2)), (143, 1.15, (.85, 1.45)))):
            if not dense and layer == 0: continue
            p = spread(who, M(n, .8), any_, rng); n = len(p); y = step(705, 800, p[:, 1]); fr = step(80, 118, p[:, 2]); L = (30 + 30 * y - 6 * fr) * (1 if dense else 1 - .20 * step(50, 104, p[:, 2])) * U(.75, 1.15, n); h = (9 + 12 * y) * hi * U(.75, 1.15, n) * (1 if dense else .88); full.append(lay(p, L, 1 + h[:, None] * np.sin(t(9) * (1.95 if dense else 2.5)) ** .7 * (1 if dense else step(6, 34, np.linalg.norm(p - CROWN, axis=1))[:, None] * .45 + .55), U(8.5, 13, n), 9, .42 if dense else .26, (U(1.2, 2.8, n), U(.7, 1.9, n) * (1 if dense else .5), U(.8, 1.6, n)), bright=b if dense else (.82, 1.2), root=.42, roll=.55 if dense else .22, stiff=.72))
        p = spread(who, 54, lambda P: reg(P) * step(670, 680, P[:, 1]) * step(716, 700, P[:, 1]) * step(20, 0, P[:, 2]), rng); n = len(p); worn.append(lay(p, U(13, 21, n), .6 + U(1.5, 4, n)[:, None] * t(6) ** .8, U(9, 13, n), 6, .24, (U(.4, 1.2, n), U(.3, .9, n), U(.6, 1.1, n)), bright=(.7, 1.3), root=.55))
    else:
        for layer, (n, hi, b) in enumerate(((200, .45, (.62, 1.0)), (230, 1., (.8, 1.35)))):
            if not dense and layer == 0: continue
            p = spread(who, M(n, .56), lambda P: reg(P) * (step(674, 684, P[:, 1]) if dense else step(694, 712, P[:, 1]) * (1 - step(6, 20, P[:, 2]) * step(738, 729, P[:, 1]))), rng); n = len(p); d = np.linalg.norm(p - NAPE, axis=1); L = np.minimum(d * 1.15, 120) * U(.75, 1.0, n); h = (3 + 7 * step(700, 800, p[:, 1]) + 6.5 * step(768, 822, p[:, 1])) * hi * U(.55, 1.25, n) * (1 if dense else .92); full.append(lay(p, L, .8 + h[:, None] * np.clip(np.sin(np.minimum(t(8) * 2.4 + .15, 2.6)), .15, 1) ** .7, U(9, 14, n), 8, .12, (U(0, 1.5, n), U(0, .8, n), U(.3, .9, n)), bright=b, root=.62, roll=.18, stiff=.4))
        front = lambda P: reg(P) * step(20, 8, inside(who, P)[0]) * step(730, 750, P[:, 1]) * step(56, 70, P[:, 2]); p = spread(who, M(90, .74), front, rng); n = len(p); full.append(lay(p, U(70, 105, n), .7 + U(6, 11.5, n)[:, None] * np.sin(t(8) * 2.5 + .2) ** .7, U(7, 11, n), 8, .10, (U(0, 1.6, n), U(0, .8, n), U(.3, .9, n)), bright=(.8, 1.4), root=.7, roll=.2, stiff=.4))
        p = spread(who, 110, lambda P: reg(P) * step(664, 674, P[:, 1]) * step(712, 700, P[:, 1]) * step(24, 8, P[:, 2]), rng); n = len(p); d = np.linalg.norm(p - NAPE, axis=1)
        if not dense:                                                                       # loose thin strands: temples, in front of and behind the ear, nape, over the crown
            loose = [(6, lambda P: step(738, 746, P[:, 1]) * step(772, 764, P[:, 1]) * step(66, 74, P[:, 2]) * step(98, 90, P[:, 2]), (22, 40), (3, 8), (-.15, -1., -.20, .22)), (4, lambda P: step(716, 722, P[:, 1]) * step(746, 740, P[:, 1]) * step(62, 67, P[:, 2]) * step(84, 78, P[:, 2]), (16, 28), (2, 5), (-.05, -1., .10, .16)),
                     (4, lambda P: step(684, 690, P[:, 1]) * step(714, 706, P[:, 1]) * step(-4, 4, P[:, 2]) * step(30, 22, P[:, 2]), (12, 20), (1.5, 4), (0, -1., .15, .3)), (6, lambda P: step(668, 673, P[:, 1]) * step(690, 682, P[:, 1]) * step(-4, -12, P[:, 2]), (9, 17), (1.5, 4), (0, -1., -.10, .5)), (14, lambda P: step(790, 806, P[:, 1]) * step(12, 20, inside(who, P)[0]), (30, 52), (7, 13), None)]
            for k, where, long, up, to in loose:
                q = spread(who, k, lambda P: step(1, 6, inside(who, P)[0]) * where(P), rng); k = len(q); S_ = np.sign(q[:, :1]) * (np.abs(q[:, :1]) > 8); way_ = None if to is None else (lambda x, N, to=to, S_=S_: nrm(np.concatenate([S_ * to[3], np.full((len(x), 1), to[1]), np.full((len(x), 1), to[2])], 1))); full.append(lay(q, U(*long, k), (.8 + U(*up, k)[:, None] * t(5) ** .8) if to else (1 + U(*up, k)[:, None] * np.sin(t(5) * 2.6 + .15)), U(6, 10, k), 5, .20, (U(1.5, 4, k), U(1, 3, k), U(.5, 1.1, k)), cells=[WISP], bright=(1.5, 2.2) if to else (1., 1.5), root=.8, roll=.4, w=way_, stiff=.75))
        worn.append(lay(p, np.clip(d * .95, 8, 80), .8 + U(2, 5, n)[:, None] * np.sin(t(5) * 2.4 + .2), U(6, 10, n), 5, .10, bright=(.75, 1.25), root=.7, roll=.15, stiff=.3))
    if who == 'baran' and not dense:
        from paint import raster
        from scipy.spatial import cKDTree
        r = raster('head', 512); _, m = inside(who, None); b = beard_mask(r.P, m['ears'], r.at(r.m.at(K.fields()['ring_mouth']))) * (1 - m['lips']); tree = cKDTree(r.P[b < .45]); lp = lambda P: step(661, 666, P[:, 1]) * step(33, 25, np.abs(P[:, 0])); p = spread(who, 540, lambda P: (lambda d, l: step(4.2 - 2.4 * l, 6 - 2.8 * l, d) * (1 + 3.4 * l) / np.clip(d / 9, .55, 1) ** 1.3)(tree.query(P)[0], lp(P)), rng); n = len(p); size = np.clip(tree.query(p)[0] / 9, .52, 1); under = step(640, 618, p[:, 1]); lip = step(661, 666, p[:, 1]) * step(33, 25, np.abs(p[:, 0]))
        g = lay(p, (12 - 3 * lip) * size * U(.85, 1.15, n), .25 + ((3.4 + 2.2 * under - 1.4 * lip) * size * U(.8, 1.2, n))[:, None] * t(3) ** 1.2, (U(13, 17, n) - 8 * lip) * size, 3, .10 + .06 * float(lip.mean() > 2), cells=np.where(size > .6, BEARD, BEARD + 1), bright=(.92, 1.08), root=.90, roll=.06, w=grow); g['n'] = nrm(skin_n(g['foot']) + .30 * g['n']); worn.append(g)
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


def lock(w, h, n, rng, tip=.5, wide=2.2, short=.70, wave=.03, spreadx=.44, start=.13, dome=0):
    """n strands from the top to the bottom of the cell; dome = fewer strands towards both sides, so that no straight edge of the strip can be seen."""
    cov, col = np.zeros((h, w)), np.full((h, w), .6); t = np.arange(h) / h; order = np.argsort(rng.random(n))
    for i in order:
        x0 = .5 + (2 * rng.beta(dome, dome) - 1 if dome else rng.uniform(-1, 1)) * spreadx; xc = .5 + rng.normal(0, .10) + (x0 - .5) * (1 - tip); e = rng.uniform(short, .995); s = rng.uniform(0, start); u = np.clip((t - s) / (e - s), 0, 1); x = x0 + (xc - x0) * u ** 1.7 + wave * np.sin(u * rng.uniform(2, 5) + rng.uniform(0, 6)) * u + rng.normal(0, .004) * np.sin(u * 14); r = wide * rng.uniform(.6, 1.15) * (1 - .75 * u ** 2.2)
        _line(cov, col, x * w, r * w / 128, int(s * h), int(e * h), rng.uniform(.50, 1.50), .97)
    return cov, col


def picture(who, S=1024):
    """→ (S / 2, S, 4): six locks, two tufts of beard, lashes; colour of the rider's hair with lighter and darker strands."""
    from paint import lin, srgb, lash
    from rider_face import WHO
    q = 2; rng = np.random.default_rng(WHO[who]['seed'] + 50); W, Hh = S * q, S * q // 2; A, B = np.zeros((Hh, W)), np.full((Hh, W), .7); c = W // 8; m = c // 16
    for i, (n, tip, wide, short, wave, sp) in enumerate(((92, .50, 1.75, .50, .02, .45), (52, .55, 1.40, .46, .03, .48), (48, .65, 1.35, .42, .04, .47), (44, .74, 1.30, .40, .05, .46), (50, .55, 1.35, .44, .06, .48), (12, .70, 1.2, .50, .07, .30))): a, b = lock(c - 2 * m, Hh, n, rng, tip, wide, short, wave, sp, *((.30, 2.2) if i else (.13, 0))); A[:, i * c + m:(i + 1) * c - m] = a; B[:, i * c + m:(i + 1) * c - m] = b
    for i, (n, wide) in ((6, (70, 1.35)), (7, (42, 1.2))): a, b = lock(c - 2 * m, Hh // 2, n, rng, .12, wide, .45, .03, .48, .45, 2.4); A[Hh // 2:, i * c + m:(i + 1) * c - m] = a; B[Hh // 2:, i * c + m:(i + 1) * c - m] = b
    A, B = (x.reshape(Hh // q, q, S, q).mean((1, 3)) for x in (A, B)); hc = lin(WHO[who]['hair']); im = np.zeros((Hh // q, S, 4), F32); k = B[..., None]; warm = np.array([1.10, 1.0, .88], F32); im[..., :3] = np.clip(hc * k * 1.08 * (1 + (warm - 1) * np.clip(k - .8, 0, 1)), 0, 1); im[..., 3] = np.clip(A * 1.15, 0, 1)
    f = S // 4
    x, own = np.linspace(0, 1, f), who == 'defne'                                              # lashes: short and thin towards both ends, because seen from the side the outer ones lie one over the other and look like a smudge; on men little more than a soft line
    for up, y0 in ((True, 0), (False, S // 8)):
        l = lash(f, up, '#120c09', seed=4, density=1.35 if own else 1.1, length=.70 if own else .46); l = l[:S // 8] if l.shape[0] >= S // 8 else np.pad(l, ((0, S // 8 - l.shape[0]), (0, 0), (0, 0)))
        im[y0:y0 + S // 8, S - f:, :3] = lin(l[..., :3]); im[y0:y0 + S // 8, S - f:, 3] = np.clip(l[..., 3] * (1.3 if up else .8) * (step(0, .12, x) * step(.96, .52, x))[None] * (1 if own else .85), 0, 1)
    im[..., :3] = srgb(im[..., :3]); return im


# ==================================================================================================== the closed mass below the single locks
AXIS, MID, WIDE = nrm(np.array([[0., .876, -.482]]))[0], np.array([0., 745., 35.]), 1.80


def flat(p):
    """Point → place on the picture of the mass (0 … 1): seen from the middle of the skull, the crown in the middle, equal areas, so that there is no pole."""
    d = nrm(np.asarray(p, float) - MID); r = np.sqrt(np.maximum(2 * (1 - d @ AXIS), 0)); q = np.stack([d[:, 0], d @ np.cross(AXIS, (1., 0, 0))], 1); q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-6) * r[:, None]; return .5 + q / (2 * WIDE)


@nb.njit(cache=True)
def _press(Q, H, U, C, F, A, z, out):
    """Prints strips on the picture; what lies higher over the skin covers what is below it."""
    S = z.shape[0]; ah, aw = A.shape[:2]
    for f in range(len(F)):
        a, b, c = F[f]; x0, y0, x1, y1, x2, y2 = Q[a, 0], Q[a, 1], Q[b, 0], Q[b, 1], Q[c, 0], Q[c, 1]; ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(ar) < 1e-3: continue
        lx, hx, ly, hy = min(x0, x1, x2), max(x0, x1, x2), min(y0, y1, y2), max(y0, y1, y2)
        if hx - lx > S / 4 or hy - ly > S / 4: continue
        for y in range(max(int(ly), 0), min(int(hy) + 2, S)):
            for x in range(max(int(lx), 0), min(int(hx) + 2, S)):
                px, py = x + .5, y + .5; w1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / ar; w2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / ar; w0 = 1 - w1 - w2
                if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4: continue
                h = w0 * H[a] + w1 * H[b] + w2 * H[c]
                if h <= z[y, x]: continue
                u = int(w0 * U[a, 0] + w1 * U[b, 0] + w2 * U[c, 0]); v = int(w0 * U[a, 1] + w1 * U[b, 1] + w2 * U[c, 1]); u = min(max(u, 0), aw - 1); v = min(max(v, 0), ah - 1)
                if A[v, u, 3] < .5: continue
                z[y, x] = h; k = w0 * C[a] + w1 * C[b] + w2 * C[c]
                for i in range(3): out[y, x, i] = A[v, u, i] * k
                out[y, x, 3] = 1


def mass(who, S=1024, many=6):
    """Hundreds of locks pressed on one closed shell over the skull: thick hair without gaps. → strips-like dict and its picture (S, S, 4)"""
    from paint import raster, lin, srgb
    from rider_face import WHO, hairline
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    hc = lin(WHO[who]['hair']); L = locks(who, many)['full']; at = picture(who, 1024); at = np.concatenate([lin(at[..., :3]), at[..., 3:]], 2).astype(F32); n = S * 2; mm = n / (2 * WIDE * 97)
    z, out = np.zeros((n, n), F32), np.zeros((n, n, 4), F32); _press((flat(L['foot'] + L['off']) * n).astype(float), L['h'].astype(float), (L['uv'] * (at.shape[1], at.shape[0])).astype(float), L['c'].astype(float), L['F'].astype(np.int64), at, z, out)
    r = raster('head', 512); e, m = inside(who, None); ok = m['ears'] < .3; k = 256; g = (np.arange(k) + .5) / k; gx, gy = np.meshgrid(g, g); _, i = cKDTree(flat(r.P[ok])).query(np.stack([gx.ravel(), gy.ravel()], 1)); E = np.kron(e[ok][i].reshape(k, k), np.ones((n // k, n // k))); E = nd.gaussian_filter(E, n / k * .8); from rider_face import ear_mm; big = lambda v: nd.gaussian_filter(np.kron(v.reshape(k, k), np.ones((n // k, n // k))), n / k * .8); D = big(ear_mm(r.P[ok][i]) - 4.6); C = big(cut(who, r.P[ok][i])); lumps = np.kron(nd.gaussian_filter(np.random.default_rng(5).normal(size=(n // 8, n // 8)), 2.2), np.ones((8, 8))); lumps = nd.gaussian_filter(lumps / lumps.std(), 4)
    ahead = big(step(44, 62, r.P[ok][i][:, 2])); H_ = nd.gaussian_filter(z, 2.2 * mm); deep = step(.2, 4.5, nd.gaussian_filter(z, 1.6 * mm) - z) * .75 + step(.5, 6., nd.gaussian_filter(z, 5 * mm) - z) * .35; col = np.where(out[..., 3:] > 0, out[..., :3], hc * .42) * (1 - .62 * np.clip(deep, 0, 1))[..., None]; full = step(.50, .86, nd.gaussian_filter(out[..., 3], 2.6 * mm)); al = np.maximum(out[..., 3] * step(-14, -2, E), step(3, 10, np.minimum(E - 3 * ahead, np.minimum(D * 2, C))) * full)      # closed only where locks lie: shaved sides keep the short hair painted on the skin
    lu = out[..., :3].mean(2); q = lu - nd.gaussian_filter(lu, .9 * mm); q = np.clip(.5 + .42 * q / np.maximum(np.sqrt(nd.gaussian_filter(q * q, 3 * mm)), 1e-5), 0, 1); e0 = -5 + 10 * q + (6 if who in ('baran', 'defne') else 3.5) * ahead; e1 = -1.6 + 3.2 * q; e2 = 3 * np.clip(lumps, -2, 2) - 12 + 25 * q; al = al * step(e0 - 1.2, e0 + 1.6, E) * step(e1 - .8, e1 + 1., D) * step(e2 - 1.5, e2 + 1.5, C); al = np.maximum(al, step(9, 15, np.minimum(E - 4 * ahead, np.minimum(D * 2, C))))      # the last millimetres get thinner strand by strand, no paper edge
    if who in CUT:                                                                          # the fade: single short hairs, always fewer and shorter towards the bottom, over the soft shadow painted on the skin
        g2 = (np.arange(n) + .5) / n - .5; vx, vy = np.meshgrid(g2, g2); l = np.maximum(np.hypot(vx, vy), 1e-6); vx, vy = vx / l, vy / l; seed = nd.gaussian_filter(np.random.default_rng(9).normal(size=(n, n)).astype(F32), .75); vx, vy = vx + .25 * np.kron(nd.gaussian_filter(np.random.default_rng(10).normal(size=(k, k)), 3) * 10, np.ones((n // k, n // k))), vy
        low = big(cut(who, r.P[ok][i], 0.)); y_, x_ = np.nonzero((low < 12) & (low > -40) & (E > -4)); L_ = np.clip(1.5 + .05 * (low[y_, x_] + 34), .8, 3.) * mm; a_ = np.zeros(len(y_), F32); a2 = np.zeros(len(y_), F32)
        for t_ in np.linspace(-.5, .5, 9): q_ = nd.map_coordinates(seed, [y_ + vy[y_, x_] * L_ * t_, x_ + vx[y_, x_] * L_ * t_], order=1, mode='nearest'); a_ += q_; a2 += 1
        a_ = a_ / a_.std(); rank = np.searchsorted(np.sort(a_[::50]), a_) / max(len(a_[::50]), 1); dens = .80 * np.clip((low[y_, x_] + 36) / 38, 0, 1) ** 1.35 * step(-4, 3, E[y_, x_]) * step(-1, 2, D[y_, x_] + 2); hair = step(1 - dens - .05, 1 - dens + .05, rank) * (dens > .015)
        short = np.zeros((n, n), F32); short[y_, x_] = hair; new = al < .5; col[new & (short > 0)] = (hc * (.55 + .75 * np.random.default_rng(11).random((n, n, 1)) ** 2))[new & (short > 0)]; al = np.maximum(al, short)
    col = nd.gaussian_filter(col, (.5, .5, 0)); sm = lambda a: a.reshape(S, 2, S, 2, -1).mean((1, 3)); A = sm(al); im = np.concatenate([srgb(np.clip(sm(col * np.maximum(al, .02)[..., None]) / np.maximum(sm(np.maximum(al, .02)), 1e-3), 0, 1)), A], 2)
    f = H.part('head', 1); c = f.canon * 1000; N = H.normals(c, f.f); F = np.concatenate([f.f[:, [0, 1, 2]], f.f[:, [0, 2, 3]]]); mk = K.masks(f); ev = hairline(who, c, mk['hair_edge']); cu = cut(who, c); ok = (ev > -7) & (mk['ears'] < .40) & (c[:, 1] > 655) & (cu > -36); F = F[ok[F].all(1)]; ids, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 3); c, N, ev = c[ids], N[ids], ev[ids]
    q = flat(c) * n; h = .45 + .84 * nd.map_coordinates(H_, [q[:, 1] - .5, q[:, 0] - .5], order=1) * step(0, 13 if who in ('kaan', 'deniz') else 24, edge(who, c)) * step(-8, 26, cut(who, c)); X = c + N * h[:, None]
    print('   mass', who, len(L['foot']) // 12, 'locks', len(c), 'points', len(F), 'triangles, height', h.mean().round(1), h.max().round(1)); return dict(foot=c, off=N * h[:, None], n=H.normals(X, F), uv=flat(X), c=np.ones(len(c)), F=F, t=nrm(flow(who, c, N) + np.random.default_rng(6).normal(0, .26, c.shape)), h=h), im      # (the way of the strands shakes a little: where it turns from the top to the sides the gloss ran along the head as one thin line)
