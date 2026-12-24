"""Rider generator A, part 12c: the four pairs of gloves, sewn over the real hand (rider_a_fist: anatomy, grip, index finger on the brake lever).

Cut like a real pair: a back and a palm of 1 to 2 mm of cloth, gussets along the sides of the fingers, double seams, a cuff with a real hem. All of it is a function of the flat hand
(`Cloth`: centimetres on the hand of Kaan, millimetres for seams), so prints and seams bend with the fingers. Colours: the mask of paint.js (main, second, accent, detail); blue in the ORM
picture = charcoal in every colour set (palm, rubber, elastic).

Shapes in the file: base = fist on the bar with the index finger on the lever; openR/L = open hand; pullR/L = lever pulled; liftR/L = index finger 25 degrees higher (the fist has turned further over the
bar than the lever, riderRig.js drives it)."""
import math
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import rider_a_bake as BK
import rider_a_art as ART
from rider_a_fist import Fist, V, nrm, step, turn, near, CM, RG, REST
from rider_a_native import BVH

LOOK = dict(kaan=dict(cuff=5.4, tris=5400, sleeve=True), defne=dict(cuff=4.5, tris=5200), baran=dict(cuff=6.2, tris=5600), deniz=dict(cuff=4.3, tris=5200))
SKEW = dict(kaan=17., defne=15., baran=18., deniz=15.)                       # the bar runs through the palm at a slant (degrees): as far as the forearm of each rider comes in from outside
tri = lambda F: np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])


def normals(X, F): n = np.cross(X[F[:, 2]] - X[F[:, 0]], X[F[:, 3 % F.shape[1]]] - X[F[:, 1]]) if F.shape[1] == 4 else np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); k = F.shape[1]; return nrm(np.stack([np.bincount(F.ravel(), np.repeat(n[:, c], k), len(X)) for c in range(3)], 1))


# ---- the hand in its shapes ---------------------------------------------------------------------------------------------------------
OPEN = dict(ang=((-6, 7, 5), (2, 13, 8), (9, 19, 12), (5, 14, 9)), side=(-7., -1., 5., 13.), g=(-.10, -.30, -.25, .08, .12))      # thrown open: fingers spread, each with a bend of its own, the thumb away from the palm


def hand(name):
    """Fist object with .shapes: name → points (hand space)."""
    f = Fist(name); f.dress(); f.close(skew=SKEW[name]); rest = f.lever(); f.ang[0] = rest; pull = f.lever(REST, .24, prior=(18, 60, 38)); lift = f.lever(REST - 25, prior=(-4, 42, 34)); f.shapes = dict(flat=f.X)
    for n, a in (('fist', rest), ('pull', pull), ('lift', lift)): f.shapes[n] = f.shape([a] + f.ang[1:], f.side, f.g)
    keep = f.cup; f.cup = tuple(.4 * c for c in keep); f.shapes['open'] = f.shape(OPEN['ang'], OPEN['side'], OPEN['g'], touch=False); f.cup = keep; return f


class Shell:
    """The glove as quads: hand, wrist and cuff cut straight, hem turned in, labels back / palm. Points of all shapes, everything the painter wants to know per point."""
    def __init__(s, name):
        L = LOOK[name]; f = s.f = hand(name); k = f.k * CM; s.k, s.name = k, name; F = f.f; X = f.X; n = len(X)
        # rings of the forearm, counted from the open end: the hem is one of them, made straight
        ring = np.full(n, -1); ring[f.rim] = 0; A = f.A
        for i in range(1, 60):
            q = np.asarray(A @ (ring >= 0).astype(float)).ravel() > 0; new = q & (ring < 0)
            if not new.any() or X[new, 0].mean() > .012: break
            ring[new] = i
        m = [X[ring == i, 0].mean() for i in range(ring.max() + 1)]; cut = int(np.argmin(np.abs(np.array(m) + L['cuff'] * k))); xc = -L['cuff'] * k; keep = ~((ring >= 0) & (ring < cut)); F = F[keep[F].all(1)]; hem = ring == cut
        S = {}
        for a, Y in f.shapes.items():
            Y = Y.copy(); w = 1 - step(0, 6, ring - cut); w = np.where(ring < 0, 0, w); Y[:, 0] += w * (xc - np.where(ring >= 0, X[:, 0], xc)) * (ring == cut) + w * (ring > cut) * (xc - m[cut]) * .8; S[a] = Y
        use = np.unique(F); at = np.full(n, -1); at[use] = np.arange(len(use)); F = at[F]; s.src = use; s.S = {a: Y[use] for a, Y in S.items()}; s.F = F; s.ring = np.where(ring[use] >= cut, ring[use] - cut, -1); s.n0 = len(use); s._sides(); s._hem()

    def _sides(s):
        """Which quads are back and which palm, and a smooth signed distance to the line between them (mm, + on the back)."""
        f = s.f; X, F = s.S['flat'], s.F; N = normals(X, F); src = f.src[s.src]; up = np.stack([f.nail * .85 + V(0, 0, .25), *f.up, V(0, 0, 1)], 0); w = np.column_stack([src, 1 - src.sum(1)]); w = np.maximum(w, 0); U = nrm(w @ np.array([nrm(u) for u in up])); g = (N * U).sum(1)
        n = len(X); E = np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]); from scipy import sparse; A = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); A.data[:] = 1; s.A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for _ in range(4): g = .4 * g + .6 * (s.A @ g)
        r = w @ np.array([8.6, 7.8, 8.2, 7.8, 6.8, 13.]) * f.k; s.side = r * np.arcsin(np.clip(g, -.999, .999)); lab = g[F].mean(1) > 0; key = np.sort(E, 1) @ [n, 1]; u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); inv = inv.reshape(4, -1).T; fc = [[] for _ in u]
        for i, row in enumerate(inv):
            for e in row: fc[e].append(i)
        nb = np.array([[next((q for q in fc[e] if q != i), i) for e in row] for i, row in enumerate(inv)])
        for _ in range(4): c = lab[nb].sum(1); lab = np.where(c >= 3, True, np.where(c <= 1, False, lab))
        from scipy.sparse.csgraph import connected_components                            # only the two large pieces stay
        for v in (True, False):
            i = np.arange(len(F))[:, None].repeat(4, 1); ok = lab[i] == lab[nb]; co, l = connected_components(sparse.coo_matrix((np.ones(ok.sum()), (i[ok], nb[ok])), (len(F), len(F))), False); sz = np.bincount(l[lab == v], minlength=co); small = (lab == v) & (sz[l] < sz.max()); lab = np.where(small, not v, lab)
        s.lab = lab; s.nb = nb

    def _hem(s):
        """Turned-in edge: the cloth goes round and far back inside, where a dark bottom closes it: the cuff has a thickness and nobody looks through the glove when it stands off the wrist."""
        F = s.F; e = np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]); key = np.sort(e, 1) @ [len(s.S['flat']) + 1, 1]; u, c = np.unique(key, return_counts=True); one = e[np.isin(key, u[c == 1])]; nx = dict(one.tolist()); r = [one[0, 0]]
        while nx[r[-1]] != r[0]: r.append(nx[r[-1]])
        r = np.array(r); s.rim = r; m = len(r); T = .0017; prof = ((-.0006, -.0002), (-.0009, -.0008), (-.0006, -T), (.0010, -T - .0002), (.0095, -T - .0006), (.026, -T - .0022)); n0 = len(s.S['flat']); new = []
        for a in s.S:
            Y = s.S[a]; N = normals(Y, F); C = Y[r].mean(0); ax = V(1, 0, 0); rad = N[r] - np.outer(N[r] @ ax, ax); rad = nrm(rad); s.S[a] = np.vstack([Y] + [Y[r] + ax * p + rad * q + (C - Y[r]) * V(0, 1, 1) * t for (p, q), t in zip(prof, (0, 0, 0, 0, .05, .20))])
        R = [r] + [n0 + i * m + np.arange(m) for i in range(len(prof))]; Q = []
        for a, b in zip(R[:-1], R[1:]): j = np.roll(np.arange(m), -1); Q.append(np.stack([a[j], a, b, b[j]], 1))
        c = len(s.S['flat']); last = R[-1]; assert m % 2 == 0; j = np.arange(0, m, 2); cap = np.stack([np.full(len(j), c), last[(j + 2) % m], last[j + 1], last[j]], 1)
        for a in s.S: s.S[a] = np.vstack([s.S[a], s.S[a][last].mean(0)])
        if normals(s.S['flat'], cap)[c, 0] > 0: cap = cap[:, ::-1]
        Q = np.concatenate(Q); s.F = np.vstack([F, Q, cap]); s.hemq = np.r_[np.zeros(len(F), bool), np.ones(len(Q) + len(cap), bool)]; s.capq = np.r_[np.zeros(len(F) + len(Q), bool), np.ones(len(cap), bool)]; ext = lambda a: np.concatenate([a] + [a[r]] * len(prof) + [a[r[:1]]]); s.src = ext(s.src); s.side = ext(s.side); s.ring = np.concatenate([s.ring] + [np.full(m, -10 - i) for i in range(len(prof))] + [[-20]]); near_ = {}
        for i, q in enumerate(F):
            for a, b in zip(q, np.roll(q, -1)): near_[(a, b)] = i
        lb = np.array([s.lab[near_[(a, b)]] for a, b in zip(r, np.roll(r, -1))]); s.lab = np.r_[s.lab, np.tile(lb, len(prof)), np.ones(len(cap), bool)]

    def seams(s):
        F = s.F; d = {}
        for i, q in enumerate(F):
            for a, b in zip(q, np.roll(q, -1)): d.setdefault((min(a, b), max(a, b)), []).append(i)
        return np.array([e for e, v in d.items() if len(v) == 2 and (s.lab[v[0]] != s.lab[v[1]] or s.hemq[v[0]] != s.hemq[v[1]] or s.capq[v[0]] != s.capq[v[1]])])

    def facts(s):
        """What the painter wants to know, per point."""
        f = s.f; X = s.S['flat']; k = s.k; src = f.src[s.src]; o = dict(x=X[:, 0] / k, y=X[:, 1] / k, z=X[:, 2] / k, side=s.side / f.k, src=src, hem=(s.ring <= -10).astype(float)); far = np.zeros((len(X), 5)); lat = np.zeros((len(X), 5))
        for a in range(5):
            C = np.array([f.J0[a + 1, i] for i in range(1, 5)]) if a else np.array([f.J0[1, i] for i in range(1, 5)]); q, t, i = near(X, C); l = f.lat[a - 1] if a else nrm(np.cross(f.nail, C[3] - C[1])); far[:, a] = i + t + np.where((i == 2) & (t >= 1), ((X - C[3]) @ nrm(C[3] - C[2])) / np.linalg.norm(C[3] - C[2]), 0) + np.where((i == 0) & (t <= 0), ((X - C[0]) @ nrm(C[1] - C[0])) / np.linalg.norm(C[1] - C[0]), 0); lat[:, a] = ((X - q) @ l) / f.k * 1000
        o['t'], o['lat'] = far, lat; o['web'] = np.array([f.J0[a + 1, 1] / k for a in range(5)]); o['kn'] = np.array([f.P[a][0] / k for a in range(4)]); return o


def fewer(S, F, T, uv, target, keep):
    """Fewer triangles that look right in all shapes; seams of the UV map stay."""
    import reduce as R
    n = len(S[0]); e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True); bd = np.zeros(n, bool); bd[u[c == 1].ravel()] = True; w = np.unique(np.stack([F.ravel(), T.ravel()], 1), axis=0); seam = np.bincount(w[:, 0], minlength=n) > 1
    F, T = np.array(F, np.int64), np.array(T, np.int64); al = R._run(np.ascontiguousarray(np.array(S, np.float64)), F, T, np.exp(4.6 * keep) / np.exp(2.3) * 1e6, np.zeros(n, bool), bd, seam, int(target)); return F[al], T[al]


# ---- cloth ---------------------------------------------------------------------------------------------------------------------------
fr = lambda x: x - np.floor(x)
g_ = lambda d, w: np.exp(-(d / w) ** 2)


class Cloth:
    """Everything on the cloth as functions of the flat hand. x, y: cm on the hand of Kaan (x to the finger tips, y to the little finger); a, b: mm along and across the cloth as it was cut."""
    def __init__(s, sh, at, vi):
        q = sh.facts(); s.sh, s.at = sh, at; tv = at.T; pick = lambda a: at.corner(a[tv]); s.k = sh.f.k; s.x, s.y, s.z, s.side = (pick(q[c]).astype(np.float32) for c in ('x', 'y', 'z', 'side')); s.hem = pick(q['hem']) > .02; s.src = pick(q['src']).astype(np.float32); s.t = pick(q['t']).astype(np.float32); s.lat = pick(q['lat']).astype(np.float32); s.kn, s.web = q['kn'], q['web']; n = len(s.x); s.n = n
        px = at.px * 1000; U, W = (at.col + .5) * px, (at.row + .5) * px; s.a, s.b = np.zeros(n, np.float32), np.zeros(n, np.float32); s.px = px; X = pick(sh.S['flat'][:, :2] * 1000)
        for i in np.unique(at.isl):                                             # the cloth of every piece runs along the hand
            o = np.nonzero(at.isl == i)[0]; e = o[::max(1, len(o) // 4000)]; M = np.column_stack([U[e], W[e], np.ones(len(e))]); c = np.linalg.lstsq(M, X[e, 0], rcond=None)[0][:2]; c = c / (np.linalg.norm(c) + 1e-9); s.a[o] = U[o] * c[0] + W[o] * c[1]; s.b[o] = -U[o] * c[1] + W[o] * c[0]
        s.fin = s.src.argmax(1); s.own = s.src.max(1); s.beyond = np.zeros(n, np.float32)
        s.far = np.take_along_axis(s.t, s.fin[:, None], 1)[:, 0]; s.la = np.take_along_axis(s.lat, s.fin[:, None], 1)[:, 0]; s.on = np.where(s.own > .5, 1., 0.) ; s.h = np.zeros(n, np.float32); s.rough = np.full(n, .84, np.float32); s.w = np.zeros((n, 5), np.float32); s.w[:, 0] = 1; s.aa = px * .9
    # paint: 0 main, 1 second, 2 accent, 3 detail, 4 charcoal
    def put(s, c, a): a = np.clip(np.asarray(a, np.float32), 0, 1); s.w *= (1 - a)[:, None]; s.w[:, c] += a; return s
    def soft(s, d): return np.clip(.5 - d / (s.aa * 1.6), 0, 1)                  # signed distance (mm, inside < 0) → coverage
    def mm(s, d): return d * 10 * s.k                                            # cm of the plan → mm on this hand
    def line(s, p, q):
        """Signed distance (mm) to the line p → q of the plan (left of it +), and the way along it (mm)."""
        p, q = np.array(p, float), np.array(q, float); d = (q - p) / np.linalg.norm(q - p); u, v = s.x - p[0], s.y - p[1]; return s.mm(-u * d[1] + v * d[0]), s.mm(u * d[0] + v * d[1])
    def curve(s, P):
        """The same for a smooth line through the points P."""
        from scipy.interpolate import CubicSpline
        P = np.array(P, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) ** .5)]; P = CubicSpline(l, P)(np.linspace(0, l[-1], 9 * (len(P) - 1) + 1)); best = np.full(s.n, 1e9, np.float32); out, way = np.zeros(s.n, np.float32), np.zeros(s.n, np.float32); L = 0
        for p, q in zip(P[:-1], P[1:]):
            d = q - p; l = np.linalg.norm(d); d /= l; u, v = s.x - p[0], s.y - p[1]; t = np.clip(u * d[0] + v * d[1], 0, l); e = np.hypot(u - t * d[0], v - t * d[1]); o = e < best; sg = np.where(-u * d[1] + v * d[0] >= 0, 1, -1); best = np.where(o, e, best); out = np.where(o, e * sg, out); way = np.where(o, L + t, way); L += l
        return s.mm(out), s.mm(way)
    # cloths (height in mm)
    def mesh(s, pitch=1.55): b, a = s.b / pitch, s.a / (pitch * .72); r = np.floor(a); u = fr(b + .5 * (r % 2)) - .5; v = a - r - .5; d = np.hypot(u * pitch, v * pitch * .72); return -.20 * np.clip((.46 - d) / .26, 0, 1) + .035 * np.cos(2 * np.pi * s.b / pitch * 2)
    def knit(s, w=.95, c=.80): u = np.abs(2 * fr(s.b / w) - 1); return .085 * (.5 + .5 * np.cos(2 * np.pi * (s.a / c + .55 * u))) * (1 - u ** 4) - .05 * u ** 6
    def rib(s, w=1.9): u = s.b / w; return .17 * np.abs(np.cos(np.pi * u)) ** .7 + .03 * np.cos(2 * np.pi * s.a / .8)
    def hide(s): n = ART.noise2(s.a, s.b, 2.3) * .5 + ART.noise2(s.b + 7, s.a, 1.3) * .5; return .035 * n
    def holes(s, pitch=3.1, r=.42): a, b = s.a / (pitch * .866), s.b / pitch; j = np.floor(a); u = (fr(b + .5 * (j % 2)) - .5) * pitch; v = (a - j - .5) * pitch * .866; return np.clip((r + .12 - np.hypot(u, v)) / .24, 0, 1)
    def seam(s, d, way, on=1., double=True, welt=.15, thread=None, gap=1.25):
        """Two edges sewn together along d = 0 (mm): furrow, both edges swell a little, one or two rows of stitches."""
        on = np.asarray(on, np.float32); s.h += on * (-.24 * g_(d, .30) + welt * g_(np.abs(d) - .85, .55)); f = np.abs(fr(way / 2.5) - .5) * 2.5; st = np.zeros(s.n, np.float32)
        for o in ((gap, -gap) if double else (gap,)): st = np.maximum(st, np.clip((.27 - np.abs(d - o)) / .14, 0, 1) * np.clip((.86 - f) / .2, 0, 1))
        s.h += on * st * .13; st = st * on
        if thread is not None: s.put(thread, st * .9)
        return st
    def step(s, d, high, w=.35): s.h += high * np.clip(.5 - d / (2 * w), 0, 1)    # a layer of cloth lies on top where d < 0
    def bolt(s, x, y, size, c, high=.25, turn_=0.):
        """The only mark, size = its height in mm."""
        u, v = s.mm(s.x - x), s.mm(s.y - y); ca, sa = math.cos(turn_), math.sin(turn_); d = ART.bolt().sdf((u * sa + v * ca) / size * 2, (u * ca - v * sa) / size * 2) * size / 2; d = np.where(s.side > 0, d, 9); s.put(c, s.soft(d)); s.step(d, high, .2); return d


def patterns(s):
    """What all four pairs share: palm of thin punched leather, gussets, seams along the sides, folds, prints on the tips."""
    # gus: the strip along the sides of the fingers; at their ends the colour of the back reaches round to the pad, or an open hand has claws
    k = s.k; back = s.side; f = s.fin; far = s.far; fing = s.on * step(-.10, .25, far); s.gus = fing * (3.1 - 1.7 * step(.8, 1.4, far) - 3.2 * step(1.9, 2.4, far)); d1 = back - s.gus + .0; d2 = -back - s.gus; s.d1, s.d2 = d1, d2; palm = d1 < 0; s.palm = palm; cuffx = s.x < -.55; way = np.where(s.on > 0, far * 24 * k, s.mm(s.x)); s.way = way
    gus = (np.abs(back) < s.gus); hp = s.holes(); lea = palm & ~gus & ~cuffx; bk = ~palm & ~cuffx
    s.h += np.where(lea, s.hide(), 0) + np.where(gus, s.knit(.8, .7), 0); end = np.where(f == 0, 2.42, 2.34) - .020 * (s.la / (4 * k)) ** 2; tipd = (far - end) * 24 * k; s.put(1, (palm & ~cuffx & (s.on > 0)) * 1.); s.put(4, (palm & ~cuffx) * np.where(s.on > 0, s.soft(tipd), 1.)); lea &= (s.on < 1) | (tipd < 0); s.rough = np.where(lea, .66, s.rough); s.h += np.where(palm & ~gus & (s.on > 0) & (tipd > 0), s.knit(.8, .7), 0); s.h -= .22 * g_(tipd, .35) * (palm & (s.on > 0))
    pin = lea * step(3.0, 4.6, -back) * (1 - step(1.7, 2.2, far) * s.on); s.h -= .30 * hp * pin; s.pin = hp * pin
    # folds: on the inside of every joint, a few very flat ones on its back
    for j, wd in ((1, 1.), (2, .8)): u = (far - j) * 24 * k; s.h -= s.on * step(-1, -6, back) * wd * (.30 * g_(u, .8) + .16 * g_(u - 2.6, .7) + .16 * g_(u + 2.6, .7))
    s.h -= (~cuffx) * step(-2, -7, back) * (1 - s.on) * (.22 * g_(s.mm(s.x - 9.3 - .10 * s.y), 1.2) + .20 * g_(s.mm(s.x - 7.9 + .16 * s.y), 1.3))
    s.h += .05 * np.sin(s.mm(s.x) * .95 + 1.2 * np.sin(s.y * 2.1)) * step(-1.2, .3, s.x) * step(2.6, .9, s.x)
    s.prints = np.zeros(s.n, np.float32); s.heel_ = palm & ~cuffx & ((s.on < 1) | (f == 0))
    return bk, lea, gus, cuffx


def heel(s, edge=1.3, quilt=None, pads=1.0, front=0., line=2, c=0, round_=0.):
    """The heel of the hand as the riding camera sees it above the grip: two pads in a colour of the cloth, not in black, with a coloured edge towards the rubber; between them the palm folds."""
    d, w = s.curve([(4.4, -8.6), (5.5, -7.2), (6.5, -6.0), (6.9, -4.7), (6.4, -3.2), (5.6, -1.9), (5.0, -.7), (4.8, .4), (5.0, 2.0), (4.8, 3.6), (4.2, 5.8)]); d = d + front; g, q = s.curve([(6.6, -1.0), (5.0, -.25), (3.4, .35), (1.6, .6), (-1., .65)]); on = s.heel_; r = np.maximum(-d, 1.7 - 3.0 * step(2.6, .4, s.x) - np.abs(g)); r = np.where(on, r, 9.); s.pad = np.clip(.5 - r, 0, 1); s.put(c, s.soft(r)); s.h = np.where(r < 0, s.h * .3, s.h) + pads * np.clip(.5 - (r + .9) / 2.6, 0, 1); s.rough = np.where(r < 0, .60, s.rough)
    if quilt is not None: s.h -= .34 * quilt(d, w, g, q) * (r < -1.6)
    e = np.where(on, np.abs(d) - edge, 9.); e = np.minimum(e, np.where(on & (s.x > -.4), np.abs(r + round_) - round_, 9.)) if round_ else e; s.put(line, s.soft(e)); s.h += .30 * np.clip(.5 - e / .6, 0, 1); s.seam(d + edge + 1.2, w, on * (np.abs(g) > 2.6), double=False, welt=.05, gap=0.); return d, w, g, q


def sew(s, bk, thread=None, single=False):
    on = np.where(s.x > -.6, 1., 0.) * (~s.hem)
    st = s.seam(s.d1, s.way, on, double=False, thread=thread, gap=1.3); s.seam(s.d2, s.way, on * (s.gus > 1.2) * (1 - s.pad), double=False, gap=1.3); return st


def cuff(s, c, at_, end, low=.0):
    """Elastic cuff from x = at_ back to the hem: fine rib, a flat welt round the edge."""
    on = s.x < at_; s.h = np.where(on, s.rib(), s.h); s.w[on] = 0; s.w[on, c] = 1; s.rough = np.where(on, .88, s.rough); s.seam(s.mm(s.x - at_), s.mm(s.y * 1.0), double=False, gap=-1.4); e = s.mm(s.x + end); s.h += .25 * np.clip((6.2 - e) / .7, 0, 1); s.h += -.14 * g_(e - 6.6, .4); return e


def knuckles(s, bk, ribs=3, long=(-6., 9.), high=.55, c=4, w=2.0, pitch=3.7, fingers=(0, 1, 2, 3)):
    """Low rubber ribs, moulded on to the cloth over the knuckles."""
    out = np.zeros(s.n, np.float32)
    for a in fingers:
        p, q = s.kn[a], s.web[a + 1]; d, w_ = s.line(p[:2], q[:2])
        for i in range(ribs):
            o = (i - (ribs - 1) / 2) * pitch * k_(s); sh = 1 - .30 * abs(i - (ribs - 1) / 2) / max(1, (ribs - 1) / 2); a0, a1 = long[0] * sh * k_(s), long[1] * sh * k_(s); m = np.clip(w_, a0, a1); r = np.hypot(d - o, w_ - m) - w / 2; r = np.where(bk, r, 9.); s.put(c, s.soft(r)); s.h = np.where(r < .5, s.h * np.clip(r / .4 + .5, 0, 1), s.h) + high * np.clip(.5 - r / .9, 0, 1); s.rough = np.where(r < 0, .46, s.rough); out = np.maximum(out, np.clip(.5 - r, 0, 1))
    return out


k_ = lambda s: s.k


def kaan(s, bk):
    """Race: slip-on, thin mesh, outer half in the second colour, a slanting band, ribs of rubber on the knuckles. What lies under the sleeve is black like the sleeve: should it ever come through when the wrist bends, nobody sees it."""
    s.h += np.where(bk, s.mesh(), 0); d, w = s.line((12.2, -5.2), (1.4, 3.6)); s.put(1, bk * s.soft(d + 0)); s.put(2, bk * s.soft(np.abs(d - 3.1) - 2.3)); s.put(3, bk * s.soft(np.abs(d - 7.4) - .55)); s.seam(d, w, bk, thread=None); s.h = np.where(bk & (np.abs(d - 3.1) < 2.3), s.knit() + .16, s.h)
    knuckles(s, bk); heel(s, 1.5, lambda d, w, g, q: g_(np.abs(fr((d + .55 * w) / 5.) - .5) * 5., .5)); d, w = s.curve([(1.0, 6.0), (1.6, 3.6), (2.3, 1.8), (2.7, -.2), (2.9, -2.4), (2.6, -4.4), (1.6, -6.4)]); o = s.heel_ * step(-.5, -.3, s.x); s.put(2, o * s.soft(np.abs(d) - 2.5)); s.put(3, o * s.soft(np.abs(d + 4.3) - .6)); s.h = np.where((o > .5) & (np.abs(d) < 2.5), s.knit() + .9, s.h)
    for a in (1, 2): e = np.where(s.fin == a, s.far, 9); s.put(2, bk * s.on * np.clip((1.2 - np.abs(np.abs(fr((e - .52) / .22) - .5) * 5.2 * s.k)) / .3, 0, 1) * (np.abs(e - .63) < .11) * (np.abs(s.la) < 4.2 * s.k) * 0)
    e = cuff(s, 0, -.55, 5.4); c_ = s.x < -.6; s.put(1, s.soft(e - 5.4) * c_); s.put(2, s.soft(np.abs(e - 11.5) - 3.2) * c_); s.put(3, s.soft(np.abs(e - 16.6) - .8) * c_); s.put(4, s.soft(s.mm(s.x + .95))); s.bolt(3.5, -1.5, 15, 3)


def defne(s, bk):
    """Ultra light: two tones that meet in a wave, punched rows, a fine piping. The dark panel ends below the knuckles: all fingers and the end of the thumb are light from root to tip, so that an open hand reads as five fingers."""
    P = [(9.6, -6.4), (8.6, -4.9), (7.5, -3.3), (6.2, -1.4), (4.6, .5), (2.7, 1.9), (.4, 2.6), (-1, 2.7)]; d, w = s.curve(P); d = np.where(s.on > 0, np.where(s.fin == 0, (1.02 - s.far) * 24 * s.k, -40.), d); s.h += np.where(bk, s.knit(), 0); two = bk & (d > 0); s.put(1, bk * s.soft(-d)); s.put(2, bk * s.soft(np.abs(d) - .85)); s.h = np.where(bk & (np.abs(d) < 1.0), .28 * np.sqrt(np.clip(1 - (d / 1.0) ** 2, 0, 1)), s.h)
    for i, o in enumerate((3.6, 6.4, 9.2)): s.put(1, bk * s.soft(np.abs(d + o) - (.62 - .14 * i)) * step(118 * s.k, 60 * s.k, w))
    hp = s.holes(3.0, .50); f_ = bk * (d > 3) * (1 - s.on) * step(0, 25, w); s.h -= .30 * hp * f_; s.put(4, hp * f_ * .8); s.put(2, bk * s.on * (s.fin == 1) * s.soft(np.abs((s.far - 1.62) * 24 * s.k) - 1.1)); heel(s, 1.0, lambda d, w, g, q: s.holes(4.2, .6), .8); knuckles(s, bk, 2, (-5, 7.5), .5, c=1, w=1.7, pitch=3.5); e = cuff(s, 0, -.55, 4.5); c_ = s.x < -.6; s.put(2, s.soft(np.abs(e - 3.4) - 1.0) * c_); s.put(1, s.soft(np.abs(e - 7.6) - .7) * c_); s.bolt(3.2, -1.3, 14, 2)


def baran(s, bk):
    """Trail: rubber ribs on knuckles and first bones, leather of the palm comes round the outer edge, strap with hook and loop."""
    s.h += np.where(bk, s.mesh(1.7), 0); d, w = s.curve([(11.0, -6.0), (9.6, -4.9), (8.3, -2.6), (7.9, 0), (7.6, 2.2), (6.9, 4.6), (6.4, 6)]); s.put(1, bk * s.soft(d)); s.seam(d, w, bk); s.put(2, bk * s.soft(np.abs(d + 4.2) - .9))
    e = s.side - 11.5 * s.k * step(8.7, 6.2, s.x); wrap = (s.y > 0) & (s.on < 1) & bk & (s.x < 8.7); s.put(4, wrap * s.soft(e)); s.h = np.where(wrap & (e < 0), s.hide(), s.h); s.seam(e, s.mm(s.x), wrap * step(8.6, 7.6, s.x)); knuckles(s, bk, 3, (-7, 10), .7, w=1.9, pitch=3.6)
    for a in range(1, 5):
        q = np.where((s.fin == a) & (s.on > 0), s.far, 9)
        for j in range(3): r = np.hypot((q - .42 - .115 * j) * 24 * s.k, np.maximum(np.abs(s.la) - (3.3 - .5 * j) * s.k, 0)) - .85; r = np.where(bk, r, 9.); s.put(4, s.soft(r)); s.h += .55 * np.clip(.5 - r / .8, 0, 1); s.rough = np.where(r < 0, .46, s.rough)
    heel(s, 1.5, lambda d, w, g, q: g_(np.abs(fr(d / 9. - .1) - .5) * 9., 1.1), 1.4, round_=.8)
    e = cuff(s, 0, -.35, 6.2); st = s.mm(s.x + 3.60); r = np.abs(st) - 11.5 * s.k; s.put(1, s.soft(r)); s.h = np.where(r < 0, s.knit(.7, .6) + .9, s.h); s.h += -.2 * g_(r + 1.6, .35) * (r < 0); s.put(3, s.soft(np.abs(r + .7) - .6)); t = np.maximum(r + 1.8, np.abs(s.mm(s.y) + 1.) - 13 * s.k); t = np.where(s.side < 0, t, 9.); s.put(2, s.soft(t)); s.h += .7 * np.clip(.5 - t / .9, 0, 1) - .2 * g_(t + 1.7, .3); s.bolt(-3.60, -.2, 15, 3, .3)


def deniz(s, bk):
    """Park: squares that break up towards the thumb, one small square on every light finger, elastic band."""
    s.h += np.where(bk, s.knit(1.05, .85), 0); u, v = (s.x - 1.2) * .94 + s.y * .34, -(s.x - 1.2) * .34 + s.y * .94; p = 1.35; i, j = np.floor(u / p), np.floor(v / p); on = (i + j) % 2 == 0; c = np.maximum(np.abs(fr(u / p) - .5), np.abs(fr(v / p) - .5)) * p; grow = np.clip((v + 3.6) / 4.6, .0, 1); r = s.mm(c - p / 2 * grow); hand_ = bk & (s.on < 1) & (s.x < 9.2)
    s.put(1, hand_ * on * s.soft(r)); d, w = s.curve([(9.2, -6), (9.2, 6)]); s.put(1, bk * (s.on > 0) * (s.fin > 0) * s.soft(np.maximum(np.abs((s.far - .56) * 24), np.abs(s.la / s.k) * 1.05) - 2.5)); s.put(2, bk * (s.on > 0) * (s.fin == 0) * step(1.02, 1.05, s.far)); s.seam(s.mm(s.x - 9.2 + .02 * s.y ** 2 + .0 * s.y), s.mm(s.y), bk * (s.on < 1)); heel(s, 1.2, lambda d, w, g, q: g_(np.minimum(np.abs(fr(d / 7.) - .5), np.abs(fr(w / 7.) - .5)) * 7., .5), .9); e = cuff(s, 0, -.5, 4.3); c_ = s.x < -.6; s.put(2, s.soft(e - 3.8) * c_); s.put(1, s.soft(np.abs(e - 8.6) - 1.5) * c_); s.bolt(4.6, -1.7, 15, 2)


DESIGN = dict(kaan=kaan, defne=defne, baran=baran, deniz=deniz)
EDGE = dict(kaan=4, defne=0, baran=0, deniz=2)                    # colour of the turned-in edge of the cuff (0 main, 1 second, 2 accent, 4 black: under the sleeve): seen from behind it lies on the skin, black would look like a hollow


def paint(s, name):
    bk, lea, gus, cuffx = patterns(s); s.bk = bk; DESIGN[name](s, bk); sew(s, bk)
    e = s.mm(s.x + LOOK[name]['cuff']); s.deep = s.hem & (e > 1.8); s.w[s.hem] = 0; s.w[s.hem & ~s.deep, EDGE[name]] = 1; s.w[s.deep, 4] = 1; s.h = np.where(s.hem, .4 * s.knit(), s.h); w = s.w; d = np.clip(w[:, 4], 0, 1); L = ART.Layers(s.n); L.w = w[:, :4]; L.w = np.where((d > .97)[:, None], 0, L.w / np.maximum(1 - d, .03)[:, None]); m = L.mask(); m[d > .97] = np.nan; return m, d


def calm(at, im, c, reach=14):
    """Beyond the reach of the mipmaps a picture is one plain colour: fewer bytes."""
    from scipy.ndimage import distance_transform_edt
    m = np.ones((at.size, at.size), bool); m[at.row, at.col] = False; d = distance_transform_edt(m)[::-1]; a = np.array(im); a[d > reach * at.size / 2048 + 2] = c; return Image.fromarray(a)


# ---- all together ----------------------------------------------------------------------------------------------------------------------
def make(name, size=2048, log=print, draft=False):
    """Everything about the left glove: shapes of the game mesh in hand space, UV map, pictures."""
    L = LOOK[name]; sh = Shell(name); [log('  ', *q) for q in sh.f.log]; S, F = sh.S, sh.F; log(name, 'shell', len(F), 'quads', 'bar at', (sh.f.zero * 100).round(2)); k = sh.f.k
    sm = sh.seams(); m = len(sh.rim); r0 = np.r_[sh.rim[:1], sh.n0 + np.arange((len(S['flat']) - 1 - sh.n0) // m) * m]; sm = np.vstack([sm, np.stack([r0[:-1], r0[1:]], 1)]); X = S['flat']; dens = np.where(sh.lab, 1., .80); dens = np.where(sh.hemq, .42, dens); dens = np.where(sh.capq, .12, dens); uvq = BK.unwrap(X, F, sm, size, margin=6, scale=dens)
    Th = tri(F); uvc = np.concatenate([uvq[:, [0, 1, 2]], uvq[:, [0, 2, 3]]]); key = np.column_stack([Th.reshape(-1), np.round(uvc.reshape(-1, 2) * 2 ** 22).astype(np.int64)]); _, fi, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); Ti = inv.reshape(-1, 3); pv = Th.reshape(-1)[fi]; puv = uvc.reshape(-1, 2)[fi]
    N = {a: normals(Y, F) for a, Y in S.items()}; q = sh.facts(); keep = np.full(len(X), .50); keep = np.where(q['src'].max(1) > .5, .56, keep); keep = np.where(q['x'] < -.5, .60, keep); keep = np.where(q['hem'] > 0, .30, keep); keep = np.where((q['side'] < -6) & (q['src'].max(1) < .5), .34, keep)
    F2, T2 = fewer([S[a] for a in ('fist', 'open', 'lift', 'flat')], Th, Ti, puv, L['tris'], keep); vt, T3 = np.unique(T2, return_inverse=True); T3 = T3.reshape(-1, 3); vi, uv = pv[vt], puv[vt]; log('low', len(T3), 'triangles', len(vi), 'points')
    at = BK.Atlas(size, S['flat'], Th, N['flat'], uvc); s = Cloth(sh, at, pv); log('texel', round(at.px * 1000, 3), 'mm,', round(len(at.t) / size ** 2 * 100), '% used'); mask, dark = paint(s, name)
    pos = lambda a: (at.corner(S[a][Th]), (lambda n: n / np.linalg.norm(n, axis=1, keepdims=True))(at.corner(N[a][Th]))); ao = {}
    for a, w in (('fist', .040), ('open', .040)): P, Nn = pos(a); ao[a] = BK.low_ao(at, BVH(S[a], Th), 512 if size > 1024 else 256, 24 if draft else 48, w, .0010, P, Nn); del P, Nn
    A = .72 * ao['fist'] + .28 * ao['open']; A = .30 + .70 * A; A *= 1 - .32 * np.clip(-s.h / .3, 0, 1); A = np.where(s.deep, A * .6, A); n = at.bump(at.N, s.h * 1e-3 * 1.0); nim = at.fill(at.image(n)); log('painted')
    lo = BK.Atlas(size, S['flat'][vi], T3, N['flat'][vi], uv[T3]); nn = nim[lo.row, lo.col].astype(float); nn /= np.linalg.norm(nn, axis=1, keepdims=True); img = dict(mask=calm(at, at.texture(mask), (0, 0, 0)), normal=calm(lo, lo.normal_texture(nn), (128, 128, 255)), orm=at.texture(np.column_stack([A, s.rough, dark]), 1024 if size > 1024 else size))
    fa = step(1.0 * k * CM, -2.6 * k * CM, S['flat'][vi, 0]); col = np.where(sh.ring[vi] <= -14, .22, np.where(sh.ring[vi] <= -12, .6, 1.)); return dict(name=name, V={a: Y[vi] for a, Y in S.items()}, N={a: Y[vi] for a, Y in N.items()}, T=T3, uv=uv, img=img, fa=fa, col=col, zero=sh.f.zero, fwd=sh.f.fwd, axis=sh.f.axis, cuff=L['cuff'] * k)


ORDER = ('open', 'pull', 'lift')


def build(G, size=None):
    import os
    size = size or int(os.environ.get('GLOVE_SIZE', 2048)); J, E, F, b = G.base(); m = make(G.WHO, size, G.log); from rider_a_spec import BONES; acc = {k: [] for k in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W')}; M = {a + S: [[], []] for a in ORDER for S in 'RL'}; off = 0; emp = {}
    for S in 'RL':
        R, o = G.hand_frame(J, F, S, 1.); flip = np.linalg.det(R) < 0; to = lambda X: X @ R.T + o; V0, N0 = to(m['V']['fist']), m['N']['fist'] @ R.T; T = m['T'][:, ::-1] if flip else m['T']; n = len(V0); acc['V'].append(V0); acc['N'].append(N0); acc['T'].append(T + off); acc['UV'].append(m['uv']); acc['COL'].append(np.column_stack([m['col']] * 3 + [0 * m['col']]))
        jn = np.zeros((n, 4), int); jn[:, 0], jn[:, 1] = BONES.index('hand' + S), BONES.index('foreArm' + S); w = np.zeros((n, 4)); w[:, 0], w[:, 1] = 1 - m['fa'], m['fa']; acc['J'].append(jn); acc['W'].append(w); off += n
        for a in ORDER:
            for S2 in 'RL': q = M[a + S2]; z = np.zeros((n, 3)); q[0].append((m['V'][a] - m['V']['fist']) @ R.T if S2 == S else z); q[1].append((m['N'][a] - m['N']['fist']) @ R.T if S2 == S else z)
        emp['grip' + S] = ('hand' + S, to(m['zero'][None])[0], R @ m['fwd'], R @ V(0, 0, 1))
    a = {k: np.concatenate(v) for k, v in acc.items()}; names = tuple(x + S for x in ORDER for S in 'RL'); G.put('part_gloves', dict(name='PAINT_Gloves', targets=names, empties=emp, prims=[dict(mat='PAINT_Gloves', M={t: tuple(np.concatenate(x) for x in M[t]) for t in names}, **a)], img=m['img'], left=m)); G.log('gloves done', len(a['T']), 'triangles')


def place(g, J, empties):
    """The middle of the grip belongs to the shape of the fist: gripR and gripL of the file move to where this hand holds the bar."""
    from rider_a_glb import G as GAME, quat
    for name, (bone, loc, x, y) in empties.items(): X, Y = GAME @ np.asarray(x, float), GAME @ np.asarray(y, float); n = next(n for n in g.j['nodes'] if n.get('name') == name); n['translation'] = [float(v) for v in GAME @ (np.asarray(loc, float) - np.asarray(J[bone], float))]; n['rotation'] = [float(v) for v in quat(np.stack([X, Y, np.cross(X, Y)], 1))]
    m = next(m for m in g.j['meshes'] if m['name'] == 'Gloves')                       # the index finger alone hardly turns its normals: 0.3 MB less
    for p in m['primitives']: [t.pop('NORMAL', None) for n, t in zip(m['extras']['targetNames'], p['targets']) if n[:4] in ('pull', 'lift')]


LATE = ('deniz',)          # bare skin under a light cuff: the cloth folds only behind the end of the arm (follow). Not Defne: her arm is as dark as the panel of her glove, and the late fold would leave the edge of the white cuff jagged


def seat(g, G, J, F, m, over=.0010, deep=.0008, under=.0016, more=.0010):
    """Only the glove moves: where an arm of the file (Arms) comes through the cuff, the cuff lies down on it, `over` metres of cloth above the skin at the edge, `deep` further in (when the wrist bends, glove and arm do not move quite alike). The edge stays a straight ring.
    Returns how far the arm stood out before and after (mm); arms that lie inside leave everything as it is."""
    from rider_a_glb import G as GAME; from scipy.ndimage import gaussian_filter1d, maximum_filter1d; j = g.j; xc = -m['cuff'] * CM; X0 = m['V']['fist'][:, 0]; Y0 = m['V']['fist'][:, 1:]; c0, c1 = Y0[X0 < xc + .006].mean(0), Y0[(X0 > -.018) & (X0 < -.010)].mean(0); NT, NX = 90, 24; xs = np.linspace(xc, xc + .046, NX)
    C = lambda x: c0 + (c1 - c0) * np.clip((x - xc) / (-.014 - xc), 0, 1)[:, None]; at = lambda i: (lambda a, v: (a, v.get('byteOffset', 0) + a.get('byteOffset', 0), v.get('byteStride') or 12))(j['accessors'][i], j['bufferViews'][j['accessors'][i]['bufferView']])
    def read(i): a, o, st = at(i); return np.ndarray((a['count'], 3), '<f4', bytes(g.bin[o:o + st * (a['count'] - 1) + 12]), 0, (st, 4)).astype(float)
    def write(i, P): a, o, st = at(i); assert st == 12; g.bin[o:o + 12 * a['count']] = P.astype('<f4').tobytes(); a.update({k: getattr(P.astype('<f4'), k)(0).tolist() for k in ('min', 'max') if k in a})
    def index(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; t = {5123: '<u2', 5125: '<u4'}[a['componentType']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); return np.frombuffer(bytes(g.bin[o:o + a['count'] * np.dtype(t).itemsize]), t).reshape(-1, 3).astype(int)
    prim = {q['name']: q['primitives'][0] for q in j['meshes']}
    if 'Arms' not in prim and not LOOK[m['name']].get('sleeve'): return None
    pg, pa = prim['Gloves'], prim.get('Arms', prim['Gloves']); bare = pa is not pg; ig, ia = pg['attributes']['POSITION'], pa['attributes']['POSITION']; W, WN, A = read(ig) @ GAME, read(pg['attributes']['NORMAL']) @ GAME, read(ia) @ GAME; Tg, Ta = index(pg['indices']), index(pa['indices']); uv = np.array([(a / 22, b / 22) for a in range(23) for b in range(23 - a)]); W1 = W.copy(); rep, ends = [], []
    def field(T, least=False):                                  # greatest (or smallest) radius for every direction round the wrist and every place along it
        T = T[(T[..., 0].min(1) < xs[-1] + .002) & (T[..., 0].max(1) > xs[0] - .002) & (np.hypot(T[..., 1], T[..., 2]).max(1) < .09)]; P = (T[:, 0][:, None] * (1 - uv.sum(1))[None, :, None] + T[:, 1][:, None] * uv[:, 0][None, :, None] + T[:, 2][:, None] * uv[:, 1][None, :, None]).reshape(-1, 3); d = P[:, 1:] - C(P[:, 0]); r = np.hypot(d[:, 0], d[:, 1]); k = (r < .06) & (r > .008) & (P[:, 0] > xs[0] - .001) & (P[:, 0] < xs[-1] + .001); t = np.round(np.arctan2(d[k, 1], d[k, 0]) / (2 * np.pi) * NT).astype(int) % NT; i = np.clip(np.round((P[k, 0] - xs[0]) / (xs[1] - xs[0])).astype(int), 0, NX - 1); M = np.full((NT, NX), 1. if least else -1.); (np.minimum if least else np.maximum).at(M, (t, i), r[k]); return M
    for S in 'RL':
        R, o = G.hand_frame(J, F, S, 1.); H, Ah = (W - o) @ R, (A - o) @ R; own = (np.abs(H) < .35).all(1); f = own[Tg].all(1); near = (np.abs(Ah) < .30).all(1)[Ta].all(1); near_ = np.unique(Ta[near]); cu, ar = field(H[Tg[f]]), field(Ah[Ta[near]])
        for i in range(NX):                                     # directions without a sample: from their neighbours
            for M in (cu, ar):
                ok = M[:, i] > 0
                if ok.any() and not ok.all(): M[:, i] = np.interp(np.arange(NT), np.r_[np.nonzero(ok)[0] - NT, np.nonzero(ok)[0], np.nonzero(ok)[0] + NT], np.tile(M[ok, i], 3))
        there = (ar > 0).all(0) & bare; end = Ah[near_][:, 0].max() if bare else 0.; late = m['name'] in LATE; dp = (deep + (more if late else 0) * step(end - .011, end - .003, xs))[None, :]; out = np.where(there[None, :], ar - cu, -1.); edge = there & (xs < xc + .020); before = out[:, edge].max() * 1e3 if edge.any() else -1.; sleeve = LOOK[m['name']].get('sleeve') and before < -.5
        if not edge.any() and not sleeve: rep.append((S, round(before, 2), None)); continue
        soft = lambda a: gaussian_filter1d(maximum_filter1d(a, 7, axis=0, mode='wrap'), 2.0, axis=0, mode='wrap'); wide = lambda a: gaussian_filter1d(maximum_filter1d(a, 5, axis=1, mode='nearest'), 1.0, axis=1, mode='nearest'); d = H[:, 1:] - C(H[:, 0]); r = np.hypot(d[:, 0], d[:, 1]); k = own & (H[:, 0] < xs[-1]) & (r > .008) & (r < .06); e_ = d[k] / r[k][:, None]
        t = (np.arctan2(d[k, 1], d[k, 0]) / (2 * np.pi) * NT) % NT; x = np.clip((H[k, 0] - xs[0]) / (xs[1] - xs[0]), 0, NX - 1.001); t0, x0 = np.floor(t).astype(int) % NT, np.floor(x).astype(int); ft, fx = t - np.floor(t), x - x0; t1 = (t0 + 1) % NT; H2 = H.copy(); fade = 1 - step(xs[-1] - .010, xs[-1], xs)[None, :]
        if sleeve:                                              # a sleeve lies over it: the cuff keeps `under` metres of air below it
            js = prim['Jersey']; Jh = (read(js['attributes']['POSITION']) @ GAME - o) @ R; ends.append((S, own, H[:, 0], shares(g, js, Jh, S))); sl = field(Jh[(lambda T: T[(np.abs(Jh) < .30).all(1)[T].all(1)])(index(js['indices']))], True); H2 = H.copy(); most = []
            for _ in range(16):
                now = field(H2[Tg[f]]); need = np.where((sl < 1) & (now > 0), now - sl + under, -1.); most.append(need.max() - under)
                if need.max() < 1e-4: break
                D = -1.25 * gaussian_filter1d(gaussian_filter1d(maximum_filter1d(maximum_filter1d(np.maximum(need, 0), 7, axis=0, mode='wrap'), 3, axis=1, mode='nearest'), 1.5, axis=0, mode='wrap'), .8, axis=1, mode='nearest'); H2[k, 1:] += e_ * ((D[t0, x0] * (1 - ft) + D[t1, x0] * ft) * (1 - fx) + (D[t0, x0 + 1] * (1 - ft) + D[t1, x0 + 1] * ft) * fx)[:, None]
            W1[own] = (H2 @ R.T + o)[own]; rep.append((S, 'under the sleeve, stood out', round(float(most[0]) * 1e3, 2), round(float(most[-1]) * 1e3, 2))); continue
        oval = lambda a: gaussian_filter1d(maximum_filter1d(a, 11, mode='wrap'), 5.0, mode='wrap'); a_ = ar[:, xs < xc + .005].max(1); rim = gaussian_filter1d(maximum_filter1d(a_, 3, mode='wrap'), 2.2, mode='wrap') + over - gaussian_filter1d(cu[:, xs < xc + .007].max(1), 2., mode='wrap'); D = np.maximum(rim, -.016)[:, None] * (1 - step(xc + .008, xc + .036, xs))[None, :]
        even = lambda a: gaussian_filter1d(gaussian_filter1d(a, 1.5, axis=0, mode='wrap'), 1.0, axis=1, mode='nearest'); D = even(np.maximum(D, np.where(there[None, :], ar + dp - cu, -1.)))     # narrow at the edge, further in never thinner than the arm
        for _ in range(8):                                      # first the edge as a whole, then whatever still comes through
            H2[k, 1:] += e_ * ((D[t0, x0] * (1 - ft) + D[t1, x0] * ft) * (1 - fx) + (D[t0, x0 + 1] * (1 - ft) + D[t1, x0 + 1] * ft) * fx)[:, None]; now = field(H2[Tg[f]]); need = np.where(there[None, :] & (now > 0), ar + dp - now, -1.)
            if need.max() < 2e-4: break
            D = even(maximum_filter1d(maximum_filter1d(np.maximum(need, 0), 5, axis=0, mode='wrap'), 3, axis=1, mode='nearest'))      # only where it still comes through, softly
        if late: ends.append((S, own, H[:, 0], end))
        W1[own] = (H2 @ R.T + o)[own]; rep.append((S, round(float(before), 2), round(float((need - dp)[:, edge].max() * 1e3), 2)))
    _, same = np.unique(np.round(W * 1e5).astype(np.int64), axis=0, return_inverse=True); same = same.ravel()
    def shade(P): n = np.cross(P[Tg[:, 1]] - P[Tg[:, 0]], P[Tg[:, 2]] - P[Tg[:, 0]]); N = np.zeros((same.max() + 1, 3)); [np.add.at(N, same[Tg[:, i]], n) for i in range(3)]; return nrm(N)[same]
    moved = np.linalg.norm(W1 - W, axis=1) > 1e-6
    if moved.any(): N1 = np.where(moved[:, None], nrm(WN + shade(W1) - shade(W)), WN); write(ig, W1 @ GAME.T); write(pg['attributes']['NORMAL'], N1 @ GAME.T)
    if ends: follow(g, pg, ends)
    return rep


def shares(g, prim, P, S):
    """How much of the hand bone a cloth takes, by its place along the arm (every 3 mm up to its end)."""
    j = g.j; q = prim['attributes']; names = [j['nodes'][i].get('name', '') for i in j['skins'][0]['joints']]
    def table(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); T = np.dtype({5121: 'u1', 5123: '<u2', 5126: '<f4'}[a['componentType']]); return np.ndarray((a['count'], 4), T, bytes(g.bin), o, (v.get('byteStride') or 4 * T.itemsize, T.itemsize)).astype(float) / ({'u1': 255., '<u2': 65535.}.get(T.str.replace('|', ''), 1.) if a.get('normalized') else 1.)
    s = (table(q['WEIGHTS_0']) * (table(q['JOINTS_0']) == names.index('hand' + S))).sum(1); m = (P[:, 0] > -.10) & (P[:, 0] < .03) & (np.hypot(P[:, 1], P[:, 2]) < .07); end = P[m, 0].max(); at = np.arange(end - .066, end + 1e-6, .003); v = np.array([np.median(s[m][np.abs(P[m, 0] - x) < .0025]) if (np.abs(P[m, 0] - x) < .0025).any() else np.nan for x in at]); ok = ~np.isnan(v); return at[ok], v[ok]


def follow(g, pg, ends, on=.0080, slope=160.):
    """On the bike the wrist is bent by 46 degrees (more in tricks): glove and arm must then go with the same bones where one lies on the other, or the skin looks through the cuff.
    A bare arm of the file goes with the forearm alone right up to its end, 12 mm before the joint: the cuff does the same until `on` metres behind that end (the length of a triangle) and catches up with the hand after it (`slope` per metre), so the fold of the cloth lies on the joint.
    Under a sleeve the cuff takes the shares of the sleeve. ends: side, points of that side, their place along the arm, end of the arm or (places, shares) of the sleeve."""
    j = g.j; names = [j['nodes'][i].get('name', '') for i in j['skins'][0]['joints']]; q = pg['attributes']
    def table(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); T = np.dtype({5121: 'u1', 5123: '<u2', 5126: '<f4'}[a['componentType']]); return T, np.ndarray((a['count'], 4), T, g.bin, o, (v.get('byteStride') or 4 * T.itemsize, T.itemsize))
    jn = table(q['JOINTS_0'])[1]; T, we = table(q['WEIGHTS_0']); one = {'u': 256. ** T.itemsize - 1}.get(T.kind, 1.)
    for S, own, x, end in ends:
        h, f = names.index('hand' + S), names.index('foreArm' + S); w = we.astype(float) / one; s = (w * (jn == h)).sum(1); only = np.abs((w * ((jn == h) | (jn == f))).sum(1) - 1) < .02
        if isinstance(end, tuple): b = step(end[0][-1] - .003, end[0][-1] + .004, x); want = np.interp(x, *end) * (1 - b) + s * b
        else: want = np.minimum(s, np.clip((x - end - on) * slope, 0, 1))
        k = np.nonzero(own & only & (np.abs(want - s) > 1e-3))[0]; v = np.round(want[k] * one) if one > 1 else want[k].astype(T); jn[k], we[k] = 0, 0; jn[k, 0], jn[k, 1], we[k, 0], we[k, 1] = h, f, v, one - v


def cuff_fit(G, J, F, b, k):
    """How far a bare wrist is taken in towards the thumb and towards the little finger so that it stays inside the cuff (used by the forearms in rider_a_cast.py)."""
    from rider_a_sdf import F32
    R, o = G.hand_frame(J, F, 'L', k); t = np.linspace(0, .06, 241); out = []
    for sg in (-1, 1): P = np.stack([0 * t - .050, sg * t, 0 * t], 1) @ R.T + o; ins = t[b.arms(P.astype(F32)) < 0]; out.append(float(np.clip(((ins.max() if len(ins) else 0) + .0026) / .0329, .78, 1)))
    return out
