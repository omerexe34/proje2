"""Rider generator A, part 17b: the arms, a part of their own (node `Arms`, material M_Arms). Baran's bare forearms, Deniz' bare arms from the middle of the upper arm on, Defne's tight base layer.

Shape: the arm of a real person of that age and build (tools/human, public domain), laid on our skeleton: elbow point, ulna, muscles below the elbow and the bones of the wrist sit where they belong. At the
sleeve it slips under the cloth, at the wrist into the cuff of the glove (measured on the glove of the finished file, so run this stage again after new gloves).
Picture: painted in the coordinates of the arm (across = angle round the bone, up = way along it, metres), so it has no seam: fine pores, creases on the elbow, veins, hairs that lie the way they grow, tan.
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import rider_a_native as NV
from rider_a_sdf import *
from rider_a_spec import *
from rider_a_skin import BI, BONES, arm_w
from rider_a_garment import arm_s

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get('HUMAN_DIR', os.path.join(HERE, '..', 'human')))
WHO = dict(kaan=dict(sex='m', age=24, muscle=.70, weight=.50, height=1.80), baran=dict(sex='m', age=33, muscle=.86, weight=.66, height=1.90), deniz=dict(sex='m', age=19, muscle=.56, weight=.36, height=1.70), defne=dict(sex='f', age=24, muscle=.62, weight=.42, height=1.70))
TONE = dict(kaan=(204, 161, 134), defne=(220, 174, 153), baran=(174, 133, 106), deniz=(170, 132, 106))          # the skin of the faces (tools/human): shades go to red, never to yellow
TRI = dict(baran=1500, deniz=2000, defne=2000); TAU = 2 * np.pi
unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-20)
srgb = lambda *c: np.array(c, float) / 255


def person(name, J, sub=2):
    """The left arm of that person on our bones, in our rest pose: points, quads, share of the forearm."""
    import human as H
    h = H.Human(**WHO[name]); m = h.mesh('arm_l', sub); P = H.zup(m.v); S, E, W = (H.zup(h.joint(k)) for k in ('l-shoulder', 'l-elbow', 'l-hand')); d = H.data(); f = m.weights()[:, [i for i, b in enumerate(d['bones']) if b.endswith('.L') and b.startswith(('lowerarm', 'wrist', 'metacarpal', 'finger'))]].sum(1); S1, E1, W1 = J['upperArmL'], J['foreArmL'], J['handL']
    def frame(a, b, c, up): x = unit(b - a if up else c - b); n = unit(np.cross(b - a, c - b)); return np.stack([x, np.cross(n, x), n], 1)
    out = []
    for up in (True, False): A, B = frame(S, E, W, up), frame(S1, E1, W1, up); k = np.linalg.norm(E1 - S1) / np.linalg.norm(E - S) if up else np.linalg.norm(W1 - E1) / np.linalg.norm(W - E); out.append(E1 + ((P - E) @ A) * [k, 1, 1] @ B.T)
    return out[0] * (1 - f[:, None]) + out[1] * f[:, None], m.f, f


def radius_map(b, X, T, lo, hi, n=48, dz=.004, far=.09, how=np.maximum):
    """Outermost (or innermost) surface of a mesh round the arm: function (angle, way) → radius; no surface there: 9 (or 0)."""
    s = np.arange(0, 1, .2); w = np.array([(1 - x - y, x, y) for x in s for y in s if x + y <= 1]); Q = np.einsum('kc,tcj->tkj', w, X[T]).reshape(-1, 3); Q = Q[Q[:, 1] > .10]; dd, a, q, v = b.arm.local(Q.astype(F32)); r = np.hypot(q, v); on = (a > lo) & (a < hi) & (r < far); a, r, ph = a[on], r[on], np.arctan2(v, q)[on]; K = int((hi - lo) / dz) + 1; none = 0. if how is np.maximum else 9.; M = np.full((n, K), none); how.at(M, (((ph / TAU) % 1 * n).astype(int) % n, ((a - lo) / dz).astype(int)), r); return M, (lambda ph_, a_: M[((np.asarray(ph_) / TAU) % 1 * n).astype(int) % n, np.clip(((np.asarray(a_) - lo) / dz).astype(int), 0, K - 1)])


def glove(g):
    """The left glove of the finished file (rest pose, our axes)."""
    from rider_a_glb import load, arrays
    q = arrays(load(os.path.join(g.ROOT, 'assets', 'models', f'rider_{g.WHO}.glb')), 'Gloves'); return q['V'], q['T']


def guard(g, b):
    """Way along the arm covered by the elbow guards of the finished file, None without."""
    from rider_a_glb import load, arrays
    f = load(os.path.join(g.ROOT, 'assets', 'models', f'rider_{g.WHO}.glb'))
    if not any(m['name'] == 'Pads' for m in f.j['meshes']): return None
    V = arrays(f, 'Pads')['V']; V = V[(V[:, 1] > .10) & (V[:, 2] > g.base()[0]['hips'][2] + .10)]; a = b.arm.local(V.astype(F32))[1]; return (round(float(np.percentile(a, 1)), 3), round(float(np.percentile(a, 99)), 3)) if len(V) > 50 else None


class Paint:
    """Texels of the arm: angle, way along the arm, place in space, distance across in metres."""
    def __init__(s, b, V, T, a0, a1, W, H):
        s.W, s.H, s.a0, s.a1 = W, H, a0, a1; ph = (np.arange(W) + .5) / W * TAU; a = a0 + (np.arange(H) + .5) / H * (a1 - a0); s.ph, s.a = np.meshgrid(ph, a); ax = b.arm; x = np.clip(s.a[:, 0] / (ax.s[1] - ax.s[0]), 0, len(ax.C) - 1.001); i = x.astype(int); f = (x - i)[:, None]; L = lambda A: A[i] * (1 - f) + A[i + 1] * f; C, U, Q = L(ax.C), unit(L(ax.U)), unit(L(ax.W)); D = np.cos(s.ph)[..., None] * U[:, None] + np.sin(s.ph)[..., None] * Q[:, None]; O = np.repeat(C[:, None], W, 1)
        bv = NV.BVH(V, T); h, t, _ = bv.cast(O.reshape(-1, 3), D.reshape(-1, 3), .12); t = np.where(h >= 0, t, np.nan).reshape(H, W); bad = np.isnan(t)
        if bad.any(): from scipy.ndimage import distance_transform_edt; k = distance_transform_edt(bad, return_distances=False, return_indices=True); t = t[k[0], k[1]]
        s.r = gaussian_filter(t, (H * .004 / (a1 - a0), W * .012), mode=('nearest', 'wrap')); s.P = (O + D * s.r[..., None]).reshape(-1, 3); s.rm = s.r.mean(1, keepdims=True)
    def noise(s, f, seed=0): from rider_a_cast import noise; return noise(s.P, f, seed).reshape(s.H, s.W)
    def normal(s, h):
        """Tangent space normals of a height field (metres)."""
        du = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * TAU / s.W * np.maximum(s.r, .012)); dv = np.gradient(h, (s.a1 - s.a0) / s.H, axis=0); n = unit(np.stack([-du, -dv, np.ones_like(h)], 2)); return n * .5 + .5
    def lines(s, L, w, ss=2):
        """Coverage of drawn lines; L: lists of (angle, way); w in metres."""
        im = Image.new('L', (s.W * ss, s.H * ss), 0); d = ImageDraw.Draw(im); kx, ky = s.W * ss / TAU, s.H * ss / (s.a1 - s.a0); wd = max(1, int(round(w * ky)))
        for q in L:
            p = np.array(q); x0 = p[:, 0] - np.floor(p[0, 0] / TAU) * TAU
            for off in (-TAU, 0, TAU): d.line([((x + off) * kx, (y - s.a0) * ky) for x, y in zip(x0, p[:, 1])], fill=255, width=wd, joint='curve')
        return np.asarray(im.resize((s.W, s.H), Image.BOX), np.float32) / 255


def curve(q, n=60):
    """Smooth line through points (Catmull-Rom)."""
    q = np.array(q, float); q = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]]); t = np.linspace(0, len(q) - 3 - 1e-6, n); i = t.astype(int); f = (t - i)[:, None]; a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]; return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)


def side(back): return -1 if (back - np.pi + np.pi) % TAU - np.pi > 0 else 1                                    # which way round the arm the thumb lies


def elbow(p, E, Wr, q, back, m):
    """Relief of a bent elbow (metres): its point (olecranon) as one soft form, shallow hollows beside it, the two bones at the sides, the edge of the ulna that runs down from the point and is lost in the
    forearm, and two faint creases over the top of the point, each with its own length, bend and depth. No waves: regular ones look like sand on a beach. → relief, creases 0..1, skin that lies taut on bone 0..1"""
    te = p.a - E; wrap = lambda x: (x + np.pi) % TAU - np.pi; u = q * wrap(p.ph - np.pi) * p.rm; spot = lambda u0, t0, su, st, e=2.: np.exp(-np.hypot((u - u0) / su, (te - t0) / st) ** e)      # u: metres from the middle of the back, towards the thumb
    tip = spot(-.002, -.012, .0120, .0165, 2.4); t = np.clip(te / (Wr - E), 0, 1); mid = q * (wrap(back - np.pi) * t - .42 * q * t ** .8) * p.rm; d = u - mid; run = step(-.010, .030, te) * step(.135, .040, te)
    edge = run * np.exp(-(d / .0085) ** 2); h = .0011 * tip + .00050 * edge - .00024 * run * np.exp(-((d - .0180) / .0110) ** 2) - .00065 * spot(.026, -.008, .0095, .0150) - .00050 * spot(-.025, -.010, .0085, .0140) + .0008 * spot(.056, -.014, .012, .014) + .0010 * spot(-.054, -.018, .011, .013)
    cr = np.zeros_like(h)
    for k, w, L in ((1., .0010, [(-.0150, -.0212), (-.0075, -.0246), (.0010, -.0252), (.0085, -.0240), (.0145, -.0203)]), (.6, .0011, [(-.0060, -.0312), (.0010, -.0323), (.0085, -.0316), (.0150, -.0288)])):
        L = curve(L, 200); f = np.interp(u, L[:, 0], L[:, 1]) + .00015 * m; cr = np.maximum(cr, k * np.exp(-((te - f) / w) ** 2) * step(L[0, 0] - .001, L[0, 0] + .007, u) * step(L[-1, 0] + .001, L[-1, 0] - .006, u) * (.70 + .30 * np.clip(m * 1.4, -1, 1)))
    return h - .00011 * cr, cr, np.maximum(tip, .6 * edge)


def bone(b, X, Ws, E, back):
    """The same elbow in the net (left arm, our axes): the point stands out and goes along with the forearm as the bone does, so the bent arm has a corner and not the bend of a hose. X, Ws (columns: upper
    arm, forearm) → both new."""
    _, a, qu, qw = b.arm.local(X.astype(F32)); te = a - E; r = np.hypot(qu, qw); q = side(back); u = q * ((np.arctan2(qw, qu) - np.pi + np.pi) % TAU - np.pi) * r; C = np.exp(-np.hypot((u + .002) / .0140, (te + .012) / .0180) ** 2.4); run = step(-.012, .012, te) * step(.110, .030, te) * np.exp(-((u + .003) / .010) ** 2)
    d = .0062 * C + .0016 * run - .0022 * np.exp(-((np.abs(u) - .029) / .010) ** 2 - ((te + .010) / .018) ** 2); A = b.arm; x = np.clip(a / (A.s[1] - A.s[0]), 0, len(A.C) - 1.001); i = x.astype(int); ft = (x - i)[:, None]; out = unit(X - A.C[i] * (1 - ft) - A.C[i + 1] * ft); k = Ws[:, 1] / Ws.sum(1); on = step(.042, .012, np.abs(u)) * step(-.048, -.010, te); k = k + (1 - k) * on * .85; return X + out * d[:, None], np.column_stack([1 - k, k]) * Ws.sum(1)[:, None]


def way(q, away):
    """Angle from the back of the forearm (elbow point above, back of the hand below), positive towards the thumb."""
    return q * ((away + np.pi) % TAU - np.pi)


def muscles(te, L, u, k=1.):
    """What makes a forearm of a tube. te: way from the elbow, L: length of the forearm, u: angle from its back towards the thumb. → d: metres outwards for the net (the long muscle from the outer side of the
    elbow to the thumb, the stretchers of the fingers on the back, the benders on the inside, all full below the elbow and lean from the middle on), cut: 0..1 the furrows between them, cord: 0..1 the tendons
    that stand out above the wrist."""
    t = te / L; w = lambda x: (x + np.pi) % TAU - np.pi; path = lambda *q: np.interp(t, [x for x, _ in q], [y for _, y in q]); bell = lambda up, top, end: step(up, top, t) * step(end, top + .10 * (end - top), t); hump = lambda c, s: np.exp(-(np.abs(w(u - c)) / s) ** 2.2)
    d = .0062 * bell(-.16, .13, .56) * hump(path((0, 1.45), (.3, 1.20), (.6, 1.0)), .50) + .0036 * bell(.00, .24, .66) * hump(path((0, .45), (.3, .28), (.7, .12)), .40) + .0040 * bell(.02, .26, .70) * hump(path((0, -1.25), (.3, -1.15), (.7, -.95)), .55) + .0034 * bell(-.04, .24, .64) * hump(np.pi, .80)
    lean = step(.50, .80, t) * step(1.06, .93, t); d = k * d - lean * (.0016 + .0026 * np.abs(np.cos(u)) ** 1.5)          # above the wrist the arm is flat: wide from thumb to little finger, thin from back to palm
    line = lambda c, s, a, b_: np.exp(-(w(u - c) / s) ** 2) * step(a, a + .10, t) * step(b_, b_ - .22, t)
    cut = np.maximum.reduce([line(path((0, 1.02), (.2, .80), (.45, .66), (.75, .74)), .155, .02, .80), .60 * line(path((0, .02), (.3, -.10), (.8, -.14)), .13, .10, .72), .95 * line(path((0, -.40), (.12, -.52), (.5, -.62), (.95, -.52)), .15, .05, .98), .45 * line(path((0, -1.9), (.4, -1.75), (.8, -1.5)), .17, .10, .75)])
    cord = np.maximum.reduce([line(.10, .10, .60, 1.25), .8 * line(-.22, .09, .64, 1.25), .8 * line(.44, .10, .62, 1.25), .9 * line(np.pi - .12, .11, .52, 1.25), .8 * line(np.pi + .28, .10, .56, 1.25)]); return d, cut, cord


def radial(b, X):
    """Way along the arm, angle round it, direction away from its middle."""
    _, a, qu, qw = b.arm.local(X.astype(F32)); A = b.arm; x = np.clip(a / (A.s[1] - A.s[0]), 0, len(A.C) - 1.001); i = x.astype(int); ft = (x - i)[:, None]; return a, np.arctan2(qw, qu), unit(X - A.C[i] * (1 - ft) - A.C[i + 1] * ft)


def flesh(b, X, Q, E, Wr, back, hem, cuff, pad=None):
    """The muscles in the net (left arm). Under the sleeve, in the glove and under a guard nothing moves."""
    a, ph, out = radial(b, X); te = a - E; tw = np.clip(te / (Wr - E), 0, 1); d, _, _ = muscles(te, Wr - E, way(side(back), ph - (back * tw + np.pi * (1 - tw)))); d = d * step(hem + .004, hem + .040, a) * step(cuff - .004, cuff - .030, a)
    if pad is not None: d = d * np.maximum(step(pad[0] + .004, pad[0] - .022, a), step(pad[1] - .004, pad[1] + .022, a))
    from rider_a_top import smoother; return X + out * smoother(Q, len(X))(d, 6)[:, None]


def finer(b, q, E, back, hem, cuff):
    """The bony elbow in the net of a finished file. Round the point every edge gets a middle point that lies on the curve of the skin; the same number of triangles goes where nobody can look: well inside the
    sleeve and inside the glove. q: arrays of both arms → new arrays, never more triangles than before."""
    n = len(q['V']) // 2; T = q['T'][(q['T'] < n).all(1)]; full = len(T); V, N, UV, COL = (q[k][:n] for k in ('V', 'N', 'UV', 'COL')); k_ = q['K'][:n]
    def way(X): _, a, qu, qw = b.arm.local(X.astype(F32)); r = np.hypot(qu, qw); return a - E, side(back) * ((np.arctan2(qw, qu) - np.pi + np.pi) % TAU - np.pi) * r
    te, u = way(V); near = np.hypot((u + .002) / .027, (te + .010) / .036) < 1; e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); e = np.unique(e[near[e].all(1)], axis=0); at = {tuple(x): n + i for i, x in enumerate(e.tolist())}; A, B = e.T; m = (V[A] + V[B]) / 2; on = lambda X, P, M: X - ((X - P) * M).sum(1, keepdims=True) * M; mid = lambda x: np.concatenate([x, (x[A] + x[B]) / 2])
    V, N, UV, COL, k_ = np.vstack([V, m * .25 + .375 * (on(m, V[A], N[A]) + on(m, V[B], N[B]))]), unit(mid(N)), mid(UV), mid(COL), mid(k_); new = []
    for t in T.tolist():
        c = [at.get(tuple(sorted((t[i], t[(i + 1) % 3])))) for i in range(3)]; w = sum(x is not None for x in c)
        if w == 0: new.append(t); continue
        while (w == 1 and c[0] is None) or (w == 2 and c[2] is not None): t, c = t[1:] + t[:1], c[1:] + c[:1]
        x, y, z = t; new += [[x, c[0], z], [c[0], y, z]] if w == 1 else [[c[0], y, c[1]], [x, c[0], c[1]], [x, c[1], z]] if w == 2 else [[x, c[0], c[2]], [c[0], y, c[1]], [c[2], c[1], z], [c[0], c[1], c[2]]]
    T = np.array(new); V0 = V; V, w2 = bone(b, V, np.column_stack([1 - k_, k_]), E, back); k_ = w2[:, 1]; te, u = way(V0); ed = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); ed = np.vstack([ed, ed[:, ::-1]]); mean = lambda x: np.stack([np.bincount(ed[:, 0], x[ed[:, 1], i], len(x)) for i in range(x.shape[1])], 1) / np.maximum(np.bincount(ed[:, 0], minlength=len(x)), 1)[:, None]
    soft = (.45 * step(1.5, .8, np.hypot((u + .002) / .027, (te + .010) / .036)))[:, None]
    for _ in range(3): V = V + soft * (mean(V) - V); k_ = (k_[:, None] + soft * (mean(k_[:, None]) - k_[:, None]))[:, 0]; V = V - .8 * soft * (mean(V) - V)          # there and most of the way back: corners go, the form stays
    cr = lambda X, t: np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]); _, one = np.unique(np.round(V0, 5), axis=0, return_inverse=True); one = one.ravel(); vn = lambda X: unit(np.stack([np.bincount(one[T].ravel(), np.repeat(cr(X, T)[:, i], 3), one.max() + 1) for i in range(3)], 1))[one]; f = step(2.6, 1.5, np.hypot((u + .002) / .027, (te + .010) / .036))[:, None]; N = unit(N * (1 - f) + vn(V) * f)
    for _ in range(3): N = unit(N + .8 * f * (mean(N) - N))                                                        # thin triangles at the edge of the finer part would let the light jump
    # out of sight: points go into their nearest neighbour, two triangles each
    cnt = np.bincount(one); star = [set() for _ in V]; [star[x].add(i) for i, t in enumerate(T.tolist()) for x in t]; live = np.ones(len(T), bool); T = T.copy(); he = {}
    for t in one[T].tolist(): [he.__setitem__(tuple(sorted((t[i], t[(i + 1) % 3]))), he.get(tuple(sorted((t[i], t[(i + 1) % 3]))), 0) + 1) for i in range(3)]
    rim = {x for x, c in he.items() if c == 1 for x in x}; free = ((te < hem - E - .014) | (te > cuff - E + .009)) & (cnt[one] == 1) & ~np.isin(one, list(rim)); hid = (te < hem - E - .010) | (te > cuff - E + .005); gone = set(); ring = lambda x: {y for i in star[x] for y in T[i].tolist()} - {x}
    while live.sum() > full:
        best = None
        for x in np.nonzero(free)[0].tolist():
            if x in gone: continue
            for y in ring(x):
                if not hid[y] or cnt[one[y]] > 1 or len(ring(x) & ring(y)) != 2: continue
                d = float(np.linalg.norm(V[x] - V[y])); mv = [i for i in star[x] if y not in T[i]]; t = T[mv]; t1 = np.where(t == x, y, t); a_, b_ = cr(V, t), cr(V, t1)
                if (best is None or d < best[0]) and ((a_ * b_).sum(1) > .5 * np.linalg.norm(a_, axis=1) * np.linalg.norm(b_, axis=1)).all() and (np.linalg.norm(b_, axis=1) > 1e-7).all(): best = (d, x, y)
        assert best, 'nothing left to take out of sight'; _, x, y = best; dead = {i for i in star[x] if y in T[i]}
        for i in dead: live[i] = False; [star[v].discard(i) for v in T[i].tolist()]
        for i in list(star[x]): T[i] = np.where(T[i] == x, y, T[i]); star[y].add(i)
        star[x] = set(); gone.add(x)
    T = T[live]; use = np.unique(T); no = np.full(len(V), -1); no[use] = np.arange(len(use)); T = no[T]; V, N, UV, COL, k_ = V[use], N[use], UV[use], COL[use], k_[use]; n = len(V); M2 = np.array([1, -1, 1]); return dict(V=np.vstack([V, V * M2]), N=np.vstack([N, N * M2]), UV=np.vstack([UV, UV]), COL=np.vstack([COL, COL]), T=np.vstack([T, T[:, ::-1] + n]), K=np.concatenate([k_, k_]))


def skin(g, p, E, Wr, back, sleeve, cuff):
    """Colour (sRGB), height (m), roughness of bare skin. E, Wr: way of elbow and wrist; back: angle of the back of the wrist; sleeve, cuff: where cloth and glove begin."""
    r = g.R_; hard = r.name == 'baran'; base = srgb(*TONE.get(r.name, r.skin)); rng = np.random.default_rng(r.seed); a, ph = p.a, p.ph; te = (a - E); wrap = lambda x: (x + np.pi) % TAU - np.pi; pt = np.abs(wrap(ph - np.pi)); tw = np.clip(te / (Wr - E), 0, 1); dors = back * tw + np.pi * (1 - tw) + 0; away = wrap(ph - dors)          # away: angle from the back of the arm (elbow point above, back of the hand below)
    out = .5 + .5 * np.cos(away); c = np.ones((p.H, p.W, 3)) * base; mul = lambda k, v: c.__imul__(1 + (np.asarray(v) - 1) * np.asarray(k)[..., None])
    mul(out, [.925, .895, .885]); mul(1 - out, [1.035, 1.05, 1.055])                                                  # sun on the outside, paler inside
    mul(step(sleeve + .030, sleeve - .012, a) * .9, [1.04, 1.06, 1.07])                                              # under the sleeve the sun never comes
    m1, m2, m3 = p.noise(26, 3), p.noise(85, 4), p.noise(320, 5); m0 = p.noise(48, 8); mul(np.clip(.5 + .7 * m1, 0, 1), [.995, .940, .935]); mul(np.clip(m0, 0, 1), [.965, .945, .945]); mul(np.clip(-m0, 0, 1), [1.02, 1.03, 1.03]); mul(np.clip(m2, 0, 1), [.985, .955, .95]); c *= (1 + .012 * m3)[..., None]
    eb = np.exp(-((te + .012) / .034) ** 2) * step(1.25, .20, pt); mul(eb, [.955, .865, .855])                          # elbow: redder, a little darker, paler where the skin lies taut on the bone
    q = side(back); h, crease, taut = elbow(p, E, Wr, q, back, m2); mul(.7 * taut, [1.035, 1.035, 1.03]); mul(.55 * crease, [.93, .86, .84])
    _, cut, cord = muscles(te, Wr - E, way(q, away)); vis = step(sleeve - .01, sleeve + .03, a) * step(cuff + .004, cuff - .016, a); cut, cord = cut * vis * (1 if hard else .75), cord * vis; h += -.00125 * cut + .00075 * cord; mul(.9 * cut, [.86, .80, .79]); mul(.6 * cord, [1.03, 1.035, 1.035]); pores = p.noise(2300, 6) * .5 + p.noise(3900, 7) * .5; h += .0000105 * pores * (1 + .5 * out + 1.2 * eb); lines = np.sin(TAU * (a + .25 * ph * p.rm) / .00125 + 2 * m2) * np.sin(TAU * (a - .25 * ph * p.rm) / .0014 + 2 * m1); h += .0000075 * lines; c *= (1 - .010 * np.clip(pores, 0, 1))[..., None]
    # veins: one on the thumb side up to the crook, one on the back of the forearm, one that joins them; wide, flat ridges with a trace of blue. The lines are sampled ten times finer than a texel is wide: with
    # coarse points the distance to the nearest one goes up and down along the vein and the ridge becomes a string of beads
    at = lambda t, o: (float(back * t + np.pi * (1 - t)) + o, E + t * (Wr - E)); V_ = [curve(l, 2400) for l in ([at(1.02, .55 * q), at(.84, .74 * q), at(.66, .70 * q), at(.48, .92 * q), at(.28, 1.25 * q), at(.10, 1.75 * q)], [at(1.02, -.35 * q), at(.86, -.14 * q), at(.70, -.22 * q), at(.55, -.10 * q), at(.38, -.38 * q), at(.22, -.70 * q)], [at(.74, -.20 * q), at(.66, -.02 * q), at(.57, .40 * q), at(.46, .95 * q)])]
    X = np.stack([ph * p.rm, a], 2).reshape(-1, 2); pts, wd = [], []
    for L, w in zip(V_, (1.0, .85, .6)):
        rm = np.interp(L[:, 1], p.a[:, 0], p.rm[:, 0])
        for off in (-TAU, 0, TAU): pts.append(np.column_stack([(L[:, 0] % TAU + off) * rm if np.ptp(L[:, 0] % TAU) < 3 else (L[:, 0] + off) * rm, L[:, 1]])); wd.append(w * step(0, .20, np.linspace(0, 1, len(L))) * step(1, .70, np.linspace(0, 1, len(L))))
    kd = cKDTree(np.concatenate(pts)); dv, iv = kd.query(X, distance_upper_bound=.012); wd = np.concatenate(wd + [np.zeros(1)]); dv = np.where(np.isfinite(dv), dv, 1).reshape(p.H, p.W); w = wd[np.minimum(iv, len(wd) - 1)].reshape(p.H, p.W); k = (1 if hard else .6); vein = gaussian_filter(w * np.exp(-(dv / .0030) ** 2), (p.H * .0012 / (p.a1 - p.a0), p.W * .0012 / (TAU * float(p.rm.mean()))), mode=('nearest', 'wrap')); h += k * .00040 * vein; mul(np.clip(.45 * k * vein, 0, 1), [.91, .965, .985])
    # tendons and bones of the wrist
    dw = (Wr - a); h += .00050 * np.exp(-((away - .05) / .10) ** 2) * step(.085, .035, dw) + .00040 * np.exp(-((away + .42 * q) / .09) ** 2) * step(.075, .030, dw)
    for y in (.012, .021): h -= .00035 * np.exp(-((dw - y - .003 * np.sin(3 * ph)) / .0009) ** 2) * step(-.2, -.7, np.cos(away))
    # hair: grows towards the hand and round to the side of the little finger
    n = 5200 if hard else 1500; H_ = []
    y0 = max(p.a0, E - .02); A_ = y0 + rng.random(n * 2) * (Wr + .01 - y0); O_ = rng.normal(0, .85, n * 2); keep = rng.random(n * 2) < np.exp(-(O_ / 1.25) ** 2) * step(E - .03, E + .05, A_) * 1.0; T_ = np.clip((A_ - E) / (Wr - E), 0, 1); B_ = back * T_ + np.pi * (1 - T_)
    for ai, oi, bi in zip(A_[keep], O_[keep], B_[keep]): ln = rng.uniform(.006, .013) * (1 if hard else .7); sw = (-.55 * q + rng.normal(0, .22) - .25 * oi); t = np.linspace(0, 1, 5); H_.append(np.column_stack([bi + oi + (sw * ln * (t + .35 * t * t)) / .038, ai + ln * t]))
    hr = np.clip(p.lines(H_, .00016), 0, 1); hc = srgb(*r.hair) * (.85 if hard else 1.1); ha = (hr * (.46 if hard else .20))[..., None]; c = c * (1 - ha) + hc * ha; h += .00003 * hr
    for _ in range(9 if hard else 6):                                                                            # a few moles and freckles
        o, y, s_ = rng.uniform(0, TAU), rng.uniform(p.a0, p.a1), rng.uniform(.0005, .0011); d = np.hypot(wrap(ph - o) * p.rm, a - y); mul(.42 * step(s_ * 1.6, s_ * .5, d), [.66, .52, .45])
    ro = .565 + .035 * np.clip(m2, -1, 1) - .03 * out + .10 * eb + .05 * hr
    return np.clip(c, 0, 1), h, ro, .34 * cut + .10 * eb * (1 - taut)


def layer(g, p, E, Wr, back, sleeve, cuff):
    """Defne's base layer: fine lengthwise rib, two warm bands below the elbow, a flat seam along the arm, a cuff in deeper rib."""
    a, ph = p.a, p.ph; te = a - E; s = g.base()[3].s; b0 = srgb(41, 46, 52); c = np.ones((p.H, p.W, 3)) * b0; m = p.noise(60, 4); c *= (1 + .05 * m + .03 * p.noise(500, 5))[..., None]; rib = np.cos(ph * 96); h = .00010 * rib; bd = lambda x, y: step(x - .0005, x + .0005, te / s) * step(y + .0005, y - .0005, te / s)
    k = np.maximum(bd(.066, .092), bd(.101, .1055)); c = c * (1 - k[..., None]) + srgb(222, 96, 80) * k[..., None]; c *= (1 + .045 * rib)[..., None]; cu = step(cuff - .036, cuff - .034, a); h += cu * (.0004 + .00016 * np.cos(ph * 64)) - .0004 * np.exp(-((a - cuff + .035) / .0008) ** 2)
    sm = ((ph - back - 1.9 + np.pi) % TAU - np.pi) * p.rm; h += -.00030 * np.exp(-(sm / .0007) ** 2) + .00026 * np.exp(-((np.abs(sm) - .0024) / .0009) ** 2) * (.55 + .45 * np.sign(np.sin(a * TAU / .0026)))
    crook = step(1.9, .5, np.abs((ph + np.pi) % TAU - np.pi))
    for y, w, o in ((-.030, .0052, .5), (-.016, .0045, -.4), (-.003, .0042, .2), (.011, .0044, -.3), (.027, .0052, .5), (.043, .006, -.5)): d = te - y - .010 * o * np.sin(ph) - .012 * np.sign(y + .003) * (1 - crook) ** 2; h += .00115 * crook * (np.exp(-(d / w) ** 2) - .5 * np.exp(-((np.abs(d) - 1.7 * w) / w) ** 2))
    return np.clip(c, 0, 1), h, np.full((p.H, p.W), .86) - .05 * k, 0 * h


def build(g, size=1024):
    """Stage `arms`."""
    from rider_a_top import simplify; from rider_a_mesh import quad_normals, top4; r = g.R_; log = g.log; J, _, F, b = g.base(); s = b.s; name = r.name; cloth = r.arms == 'base'; X, Q, f = person(name, J); L1, L2 = np.linalg.norm(J['foreArmL'] - J['upperArmL']), np.linalg.norm(J['handL'] - J['foreArmL']); j0 = float((J['upperArmL'] - b.arm.C[0]) @ b.arm.T[0]); E, Wr = j0 + L1, j0 + L1 + L2; hem = g.get('cut')[1].cuff_s
    G_, GT = glove(g); Rh, oh = g.hand_frame(J, F, 'L', s * r.hand / 1.04); _, a, q, w = b.arm.local(X.astype(F32)); r_ = np.hypot(q, w); ph = np.arctan2(w, q); zb = oh + Rh[:, 2] / np.linalg.norm(Rh[:, 2]) * .02; _, _, q1, w1 = b.arm.local(zb[None].astype(F32)); back = float(np.arctan2(w1, q1)[0]) % TAU
    M, rg = radius_map(b, G_, GT, Wr - .14, Wr + .02); prof = np.where(M > 0, M, 0).max(0); ed = np.where((M > .012).mean(0) > .5)[0]; cuff = Wr - .14 + ed[0] * .004; Mi = np.stack([np.max([np.roll(M, k, 0) for k in (-1, 0, 1)], 0)], 0)[0]; log('arm: elbow', round(E, 3), 'wrist', round(Wr, 3), 'glove from', round(cuff, 3), 'sleeve to', round(hem, 3), 'back of the wrist', round(np.degrees(back)), 'radius elbow / middle / wrist mm', [round(float(np.percentile(r_[np.abs(a - y) < .006], 90)) * 1000, 1) for y in (E + .03, (E + Wr) / 2, Wr - .02)])
    a0, a1 = hem - .055, cuff + .030; N = quad_normals(X, Q); X = X + N * (.0016 if cloth else 0)
    # into the glove: the wrist narrows over a hand's breadth to 3 mm below the outside of its cuff
    lim = lambda ph_, a_: np.minimum(np.min([rg(ph_ + d, np.maximum(a_, cuff + .002)) + 9 * (rg(ph_ + d, np.maximum(a_, cuff + .002)) == 0) for d in (-.13, 0, .13)], 0), rg(ph_, cuff + .006) + 9 * (rg(ph_, cuff + .006) == 0)) - .0032
    _, a, q, w = b.arm.local(X.astype(F32)); r_ = np.hypot(q, w); ph = np.arctan2(w, q); l = lim(ph, a) + np.maximum(cuff - a, 0) * .30; near = a > cuff - .060; t = np.where(near & (a < Wr + .03), np.minimum(r_, l), r_); k = t / np.maximum(r_, 1e-6)
    # under the sleeve: always a little inside the cloth
    fine = g.get('fine_top'); tri = lambda q_: np.concatenate([q_[:, [0, 1, 2]], q_[:, [0, 2, 3]]]); _, rs = radius_map(b, fine['X'], tri(fine['Q']), max(a0 - .03, .02), hem + .02, n=36, dz=.006, far=.12, how=np.minimum); u = a < hem + .045; k = np.where(u, np.minimum(k, np.maximum(rs(ph, np.minimum(a, hem - .007)) - .0060 * step(hem - .008, hem - .034, a) - .0024 + np.maximum(a - hem - .002, 0) * .34, .012) / np.maximum(r_, 1e-6)), k)
    A_ = b.arm; x = np.clip(a / (A_.s[1] - A_.s[0]), 0, len(A_.C) - 1.001); i = x.astype(int); ft = (x - i)[:, None]; C = A_.C[i] * (1 - ft) + A_.C[i + 1] * ft; X = C + (X - C) * np.clip(k, .3, 1)[:, None]; from rider_a_top import smoother; sm = smoother(Q, len(X)); X = np.where(((a > cuff - .07) | (a < hem + .05))[:, None], sm(X, 3), X)
    keep = ((a[Q] > a0) & (a[Q] < a1)).all(1); Q = Q[keep]; ids, Q = np.unique(Q, return_inverse=True); Q = Q.reshape(-1, 4); X, f, a = X[ids], f[ids], a[ids]; N = quad_normals(X, Q)
    if not cloth: pad = guard(g, b); log('arm: guard from, to', pad); X = flesh(b, X, Q, E, Wr, back, hem, cuff, pad); N = quad_normals(X, Q)
    if name == 'baran': X, w2 = bone(b, X, np.column_stack([1 - f, f]), E, back); f = w2[:, 1]; N = quad_normals(X, Q)
    if cloth: N0 = N; X = X + N * (.0010 * np.sin(a * 175 + 1.1) * np.exp(-((a - E) / .06) ** 2))[:, None]; N = quad_normals(X, Q)
    W0 = np.zeros((len(X), len(BONES))); W0[:, BI['chest']] = 1; W0 = arm_w(X, J, W0, a - .10 * L1, np.ones(len(X))); k0 = W0[:, BI['foreArmL']] / np.maximum(W0[:, BI['foreArmL']] + W0[:, BI['upperArmL']], 1e-6); mix = step(hem - .006, hem + .040, a); kf = k0 * (1 - mix) + f * mix; Ws = np.zeros((len(X), len(BONES))); Ws[:, BI['upperArmL']], Ws[:, BI['foreArmL']] = 1 - kf, kf
    # picture
    T = tri(Q); p = Paint(b, X, T, a0, a1, size, size); c, h, ro, deep = (layer if cloth else skin)(g, p, E, Wr, back, hem, cuff); ao = (1 - deep) * (1 - .50 * step(hem + .022, hem - .002, p.a)) * (1 - .34 * step(cuff - .014, cuff + .002, p.a)); nm = p.normal(h); log('arm painted', round((a1 - a0) / size * 1000, 2), 'x', round(float(p.rm.mean()) * TAU / size * 1000, 2), 'mm per texel')
    # fewer triangles, picture coordinates (an angle may run past the edge: the picture repeats sideways)
    Ts, note = simplify(X, np.column_stack([N * .0035, kf[:, None] * .02]), T, TRI[name], .0035); us = np.unique(Ts); new = np.full(len(X), -1); new[us] = np.arange(len(us)); Ts = new[Ts]; X, N, Ws, a = X[us], N[us], Ws[us], a[us]; _, al, q, w = b.arm.local(X.astype(F32)); U = np.arctan2(w, q) / TAU % 1; Uc = U[Ts]; Uc = Uc - np.round(Uc - Uc[:, :1]); Uc -= np.floor(Uc.mean(1, keepdims=True)); Vc = ((al - a0) / (a1 - a0))[Ts]; from rider_a_bake import split; vi, uv, Ti = split(X, Ts, np.stack([Uc, Vc], 2)); log('arm', note, len(vi), 'points')
    im = lambda x: Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)[::-1]); col = (1 - .55 * step(hem + .012, hem - .012, al)) * (1 - .4 * step(cuff - .008, cuff + .004, al)); col = np.column_stack([col] * 3 + [0 * col]); jn, wn = top4(Ws); V, Nn = X[vi], N[vi]; sw = {BI[k + 'L']: BI[k + 'R'] for k in ('upperArm', 'foreArm')}; jr = np.vectorize(lambda x: sw.get(x, x))(jn); n = len(vi)
    prim = dict(V=np.vstack([V, V * [1, -1, 1]]), N=np.vstack([Nn, Nn * [1, -1, 1]]), T=np.vstack([Ti, Ti[:, ::-1] + n]), UV=np.vstack([uv, uv]), COL=np.vstack([col[vi]] * 2), J=np.vstack([jn[vi], jr[vi]]), W=np.vstack([wn[vi]] * 2), mat='M_Arms'); g.put('part_arms', dict(name='M_Arms', node='Arms', extras=dict(elbow=1) if name == 'baran' else None, prims=[prim], img=dict(mask=im(c), normal=im(nm), orm=im(np.stack([ao, ro, 0 * ro], 2)).resize((size // 2, size // 2), Image.BOX)), nq=82)); log('arms done', len(prim['T']), 'triangles')


def repaint(g):
    """Stage `skin_again`: paints the bare arms of the finished file again. Net, picture coordinates and picture size stay, so sleeve, cuff and glove keep fitting."""
    from rider_a_glb import arrays, insert, load, tidy
    J, _, F, b = g.base(); src = os.path.join(g.ROOT, 'assets', 'models', f'rider_{g.WHO}.glb'); f = load(src); q = arrays(f, 'Arms'); r = g.R_; assert r.arms != 'base'; ids = [f.j['nodes'][k]['name'] for k in f.j['skins'][0]['joints']]; left = (q['W'] * np.isin(q['J'], [ids.index(x) for x in ('upperArmL', 'foreArmL')])).sum(1) > .5; T = q['T'][left[q['T']].all(1)]
    _, al, _, _ = b.arm.local(q['V'].astype(F32)); k, a0 = np.polyfit(q['UV'][left, 1], al[left], 1); a1 = a0 + k; off = np.abs(a0 + k * q['UV'][left, 1] - al[left]).max(); L1, L2 = np.linalg.norm(J['foreArmL'] - J['upperArmL']), np.linalg.norm(J['handL'] - J['foreArmL']); E = float((J['upperArmL'] - b.arm.C[0]) @ b.arm.T[0]) + L1; Wr = E + L2; hem, cuff = a0 + .055, a1 - .030; g.log('arms of the file: from', round(a0, 3), 'to', round(a1, 3), 'fit within mm', round(off * 1000, 2), 'elbow', round(E, 3), 'wrist', round(Wr, 3))
    Rh, oh = g.hand_frame(J, F, 'L', b.s * r.hand / 1.04); zb = oh + Rh[:, 2] / np.linalg.norm(Rh[:, 2]) * .02; _, _, q1, w1 = b.arm.local(zb[None].astype(F32)); back = float(np.arctan2(w1, q1)[0]) % TAU; name = next(m for m in f.j['meshes'] if m['name'] == 'Arms'); size = 1024
    form = None
    if g.WHO == 'baran' and not name.get('extras', {}).get('elbow'):                                               # the net too, once
        n = len(q['V']) // 2; assert np.abs(q['V'][n:] - q['V'][:n] * [1, -1, 1]).max() < 1e-6; q['K'] = (q['W'] * np.isin(q['J'], [ids.index('foreArmL'), ids.index('foreArmR')])).sum(1); form = finer(b, q, E, back, hem, cuff); n1 = len(form['V']) // 2; K = form.pop('K'); lead = K >= .5; bone_ = lambda x: np.array([ids.index(x + 'L')] * n1 + [ids.index(x + 'R')] * n1); fo, up = bone_('foreArm'), bone_('upperArm'); two = np.minimum(K, 1 - K) > 1e-5; Z = 0 * K
        form.update(J=np.column_stack([np.where(lead, fo, up), np.where(two, np.where(lead, up, fo), 0), 0 * fo, 0 * fo]).astype(int), W=np.column_stack([np.where(two, np.maximum(K, 1 - K), 1), np.where(two, np.minimum(K, 1 - K), 0), Z, Z])); g.log('elbow: points', n, '→', n1, 'triangles', len(q['T']), '→', len(form['T'])); q = dict(q, **form); T = q['T'][:len(q['T']) // 2]
    p = Paint(b, q['V'], T, a0, a1, size, size); c, h, ro, deep = skin(g, p, E, Wr, back, hem, cuff); ao = (1 - deep) * (1 - .50 * step(hem + .022, hem - .002, p.a)) * (1 - .34 * step(cuff - .014, cuff + .002, p.a)); im = lambda x: Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)[::-1]); M = f.j['materials'][name['primitives'][0]['material']]
    img = dict(mask=(im(c), dict(quality=88)), normal=(im(p.normal(h)), dict(quality=82)), orm=(im(np.stack([ao, ro, 0 * ro], 2)).resize((size // 2, size // 2), Image.BOX), dict(quality=80)))
    for t, slots in (('mask', [(M['pbrMetallicRoughness'], 'baseColorTexture')]), ('normal', [(M, 'normalTexture')]), ('orm', [(M, 'occlusionTexture'), (M['pbrMetallicRoughness'], 'metallicRoughnessTexture')])): n = f.image(img[t][0], name=M['name'] + '_' + t, **img[t][1]); [o[s].update(index=n) for o, s in slots]
    if form: from rider_a_glb import exchange; exchange(f, 'Arms', [form], {}); next(m for m in f.j['meshes'] if m['name'] == 'Arms')['extras'] = dict(elbow=1)
    os.makedirs(os.path.dirname(g.OUT), exist_ok=True); g.log(g.OUT, tidy(f).save(g.OUT))
