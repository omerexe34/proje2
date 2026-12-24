"""Spectators, part 4: from the fine surfaces of a person to a light game model and its share of the picture.

A person is a list of Parts (fine mesh in builder axes, coordinates for the colour functions, a budget of triangles). reduce() makes the light mesh of each
part (kit_crowd_reduce.py); bake_people() lays all light meshes out in one picture, looks up the fine surface under every texel, computes sun, sky and
bounce light there (trace.py, the same light as all kits) and writes colour × light."""
import math, os, sys, time
import numpy as np
import bake as BK
from atlas import Texels, eyes, spread, unwrap, visibility
from bake import Mesh, _mend, _relief, step01, tone
from kit_crowd_reduce import reduce
from surf import Mat
from trace import EPS, Scene, despeckle, fork, light, reflect, smooth_map


class Part:
    """name, V, T: fine mesh in builder axes · Q: per-point coordinates for colour(Q, V, N) → colour, relief in metres, roughness · tris: budget · keep: weight per
    point, how much detail to keep there · move: per-point (wind, hop, wave) · avg: colour that neighbours see · dens: detail of the picture ·
    shell: (V, T, keep) = closed surface from which the light mesh is made when it is not the fine one (a face: eyes and mouth are pictures on it) · jac: axes of the world → axes of Q"""
    def __init__(s, name, V, T, Q, colour, tris, keep=None, move=None, avg=None, dens=1.0, flat=False, soft=0.0, shell=None, jac=None): s.shell, s.jac = shell, jac; s.name, s.V, s.T, s.Q, s.colour, s.tris, s.keep, s.move, s.avg, s.dens, s.flat, s.soft = name, np.asarray(V, float), np.asarray(T), Q, colour, tris, keep, move, avg, dens, flat, soft


def vn(V, T): from rider_a_sdf import vnormals; return vnormals(V, T)


def _shell(p):
    if p.shell is None: return p
    q = object.__new__(Part); q.__dict__.update(p.__dict__); q.V, q.T, q.keep = p.shell; return q


def cull(parts, near=.052, tuck=.010):
    """Takes away what nobody can see (shirts under jackets, legs under trousers): p.cv, p.ct, p.ck = the visible part of each fine mesh with a seam that is
    tucked in below the clothes above it, so that light meshes do not poke through each other."""
    from scipy.spatial import cKDTree
    V = np.concatenate([p.V for p in parts]); o = np.cumsum([0] + [len(p.V) for p in parts]); T = np.concatenate([p.T + b for p, b in zip(parts, o)]); sc = Scene(V, T, np.zeros((len(T), 3))); fine = parts; parts = [_shell(p) for p in fine]; V = np.concatenate([p.V for p in parts]); o = np.cumsum([0] + [len(p.V) for p in parts]); N = np.concatenate([vn(p.V, p.T) for p in parts]).astype(np.float32); see = np.zeros(len(V), np.int32); P = (V + N * .0015).astype(np.float32); r = np.random.default_rng(1)
    for el in (-6, 10, 28, 50):
        for az in range(0, 360, 24): a, e = math.radians(az + r.uniform(-8, 8)), math.radians(el); d = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)], np.float32); i = np.nonzero((N @ d > .08) & (see < 2))[0]; h = sc.sc.run(P[i], np.tile(d, (len(i), 1)), output=1)['primID'] < 0; see[i[h]] += 1
    for real, p, a, b in zip(fine, parts, o[:-1], o[1:]):
        s = see[a:b] > 1; n = N[a:b]; p.seen = p.V[s]; W = np.full(b - a, .5) if p.keep is None else np.broadcast_to(np.asarray(p.keep, float), b - a).copy()
        if not s.any(): p.cv, p.ct, p.ck = p.V[:0], p.T[:0], W[:0]; continue
        D, _ = cKDTree(p.V[s]).query(p.V, distance_upper_bound=near * 1.5); D = np.minimum(D, near * 1.5); k = (D < getattr(real, 'near', near))[p.T].all(1); t = p.T[k]; u, j = np.unique(t, return_inverse=True); cut = np.zeros(b - a, bool); E = np.unique(p.T[~k]); cut[E] = True; p.cv = (p.V - n * (tuck * step01(D, .004, .024))[:, None])[u]; p.ct = j.reshape(-1, 3); W[cut] = .30; p.ck = np.where(D > .004, np.minimum(W, .30), W)[u]
    for real, p in zip(fine, parts): real.seen, real.cv, real.ct, real.ck = p.seen, p.cv, p.ct, p.ck


def lighten(parts, budget=None):
    """Light meshes of all parts of a person, without what nobody can see. → list of (V, T, part number)"""
    out = []; cull(parts) if not hasattr(parts[0], 'cv') else None; part = [len(p.ct) / max(len(p.T), 1) for p in parts]; g = [(p.tris * min(1, .15 + q) if p.name not in ('inside', 'banner_back') else 0) if q else 0 for p, q in zip(parts, part)]; k = 1.0 if budget is None else budget / sum(g)
    for i, p in enumerate(parts):
        if p.name in ('inside', 'banner_back') and len(p.ct) and out:                                 # the inside of a garment is its own light mesh turned over, where it shows
            from scipy.spatial import cKDTree
            v, t, _ = next(o for o in reversed(out) if o[2] == i - 1); q = (v[t][:, [0, 1, 2]] + v[t][:, [1, 2, 0]]) / 2; q = np.concatenate([q, v[t].mean(1)[:, None]], 1); D, _ = cKDTree(p.seen).query(q.reshape(-1, 3), distance_upper_bound=.016); z = np.isfinite(D.reshape(-1, 4)).sum(1) >= 2
            if z.any(): w = v - vn(v, t) * .0012; u, j = np.unique(t[z], return_inverse=True); out.append((w[u], j.reshape(-1, 3)[:, ::-1], i))
        elif len(p.ct): v, t = reduce(p.cv, p.ct, max(4, int(g[i] * k)), p.ck); out.append((v, t, i))
    return out


def person_mesh(name, parts, budget=None, extras=None, passes=4, store=None):
    """Joins the light parts to one Mesh for the baker (drops triangles that are hidden inside other parts and spends them again)."""
    want = budget or 1500; give = want; import pickle; done = pickle.load(open(store, 'rb')) if store and os.path.exists(store) else None          # store: file in which another program has left the light mesh
    if done: L, vis = done; m = _join(name, L)
    for _ in range(0 if done else passes):
        L = lighten(parts, give); m = _join(name, L); cams = _cams(m); vis = visibility(m, cams, step=.02); sv = np.zeros(len(m.V), bool); sv[m.tri[vis > 0]] = True; vis = np.where((vis <= 0) & sv[m.tri].all(1), .02, vis); n = int((vis > 0).sum())
        if n >= want * .97 and n <= want: break
        give = give * want / max(n, 1) * (.995 if n > want else 1.0)
    if store and not done: os.makedirs(os.path.dirname(store), exist_ok=True); pickle.dump((L, vis), open(store, 'wb'))
    m.keep(vis > 0); m.vis = vis[vis > 0]; m.extras = dict(extras or {}); mv = np.zeros((len(m.V), 3), np.float32); o = 0
    from scipy.spatial import cKDTree
    for v, t, i in L:
        if parts[i].move is not None: _, j = cKDTree(parts[i].V).query(v); mv[o:o + len(v)] = parts[i].move[j]
        o += len(v)
    m.anim = mv if mv.any() else None; m.parts = parts; return m


def _join(name, L):
    V, T, P, o = [], [], [], 0
    for v, t, i in L: V.append(v); T.append(t + o); o += len(v); P.append(np.full(len(t), i))
    P = np.concatenate(P); m = Mesh.from_arrays(name, np.concatenate(V), np.concatenate(T), [Mat('person', None)], rnd=P.astype(float), smooth_angle=1); m.angle = 180; m.smooth = m.rnd.astype(int) + 1; m.pn = None; m.weld(); m.lights = []; return m


def _cams(m, n=40):
    """All directions from which a spectator can be seen: from in front, from both sides, a little from behind, from low and high."""
    lo, hi = m.V.min(0), m.V.max(0); c = (lo + hi) / 2; o = []
    for el in (-4, 12, 30, 55):
        for az in range(0, 360, 20): a, e = math.radians(az), math.radians(el); o.append(c + 9 * np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]))
    return np.array(o, np.float32)


def _weight_dirs(m, both=True):
    """How well the player sees each triangle: spectators look at the trail (−y), the camera comes along it from the left end; those who stand the other way round show it their other side."""
    n = m.fn; a = n @ np.array((-.78, -.56, .28)); a = np.maximum(a, n @ np.array((.78, -.56, .28))) if both else a; a = np.maximum(a, .8 * (n @ np.array((0, -.95, .3)))); return (.36 + .64 * step01(a, -.35, .50)) * np.where(n[:, 2] < -.55, .6, 1.0)


class Fine:
    """All fine surfaces of all people side by side, for looking up points and for light."""
    def __init__(s, ms, off, ground, look):
        V, T, A, S, own, base = [], [], [], [], [], 0; s.parts = []; s.N = []
        for k, m in enumerate(ms):
            for i, p in enumerate(m.parts):
                N = vn(p.V, p.T); V.append(p.V + off[k]); T.append(p.T + base); s.N.append(N); base += len(p.V); own.append(np.full(len(p.T), len(s.parts))); s.parts.append((k, i, p, base - len(p.V)))
                if p.avg is not None: A.append(np.tile(np.asarray(p.avg, np.float32), (len(p.T), 1)))
                else: c = p.colour(p.Q[p.T].mean(1) if not isinstance(p.Q, dict) else {q: a[p.T].mean(1) for q, a in p.Q.items()}, p.V[p.T].mean(1), N[p.T].mean(1))[0]; A.append(c.astype(np.float32))
                S.append(np.full(len(p.T), p.soft, np.float32))
        s.V, s.T, s.own, s.N = np.concatenate(V), np.concatenate(T), np.concatenate(own), np.concatenate(s.N).astype(np.float32); n = len(s.T); g, gt = ground; s.scene = Scene(np.concatenate([s.V, g]), np.concatenate([s.T, gt + len(s.V)]), np.concatenate(A + [np.tile(look.street.astype(np.float32), (len(gt), 1))]), np.concatenate(S + [np.zeros(len(gt), np.float32)])); s.look_up = Scene(s.V, s.T, np.zeros((n, 3)))

    def find(s, P, N, G, own_part, reach=.045):
        """Point of the fine surface that a texel of the light mesh stands for. → triangle, corner weights"""
        n = len(P); best = np.full(n, 1e9, np.float32); tri = np.full(n, -1); uv = np.zeros((n, 2), np.float32); T0 = s.scene.T
        def shot(o, d, start):
            nonlocal best, tri, uv
            o = o.astype(np.float32); d = d.astype(np.float32); left = np.arange(n); far = np.zeros(n, np.float32)
            for _ in range(5):                                                     # goes through other parts until it meets the own one
                q = s.look_up.sc.run(o[left] + d[left] * far[left][:, None], d[left], output=1); h = q['primID'] >= 0; left = left[h]; t = q['tfar'][h] + far[left]; pr = q['primID'][h]; k = t < 2 * start + reach; good = k & (s.own[pr] == own_part[left]); e = np.abs(t - start) + .025 * ((s.look_up.N[pr] * G[left]).sum(1) < .15); w = good & (e < best[left]); j = left[w]; best[j] = e[w]; tri[j] = pr[w]; uv[j, 0] = q['u'][h][w]; uv[j, 1] = q['v'][h][w]; go = k & ~good; far[left[go]] = t[go] + 1e-4; left = left[go]
                if not len(left): break
        shot(P + N * reach, -N, reach); shot(P - N * reach, N, reach)
        bad = tri < 0
        if bad.any():                                                             # nothing along the normal: nearest corner of the own part
            from scipy.spatial import cKDTree
            c = s.V[s.T].mean(1)
            for o in np.unique(own_part[bad]): i = np.nonzero(bad & (own_part == o))[0]; t = np.nonzero(s.own == o)[0]; _, j = cKDTree(c[t]).query(P[i]); tri[i] = t[j]; uv[i] = 1 / 3
        return tri, np.column_stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]]).astype(np.float32)


def look_into_mouths(F, P, own_part, px, tri, b):
    """The mouth is a picture on the closed face: here each texel looks at it straight from the front, and the first thing that is met counts (lip, teeth, tongue, darkness), by majority of nine
    looks. Along the slanted normals of the closing piece neighbours met a tooth and a gap by turns: jagged white and black specks, as if half of the teeth were missing."""
    for o, (k, i, p, b0) in enumerate(F.parts):
        m = getattr(p, 'mouth', None)
        if m is None: continue
        C, f, L = m; sd = np.cross((0, 0, 1), f); sd /= np.linalg.norm(sd); up = np.cross(f, sd); rw = np.abs((L - C) @ sd).max() + .003; rh = np.abs((L - C) @ up).max() + .004; z = np.nonzero(own_part == o)[0]; d = P[z] - (C + (F.V[b0] - p.V[0])); z = z[(((d @ sd) / rw) ** 2 + ((d @ up) / rh) ** 2 < 1) & (np.abs(d @ f) < .03)]; n = len(z)
        if not n: continue
        TR, TT, UV = np.full((9, n), -1), np.full((9, n), 9.0), np.zeros((9, n, 2)); D = np.tile(-f, (n, 1)).astype(np.float32)
        for q in range(9):
            O = (P[z] + f * .022 + (sd * (q % 3 - 1) + up * (q // 3 - 1)) * (np.minimum(px[z], .012) * .36)[:, None]).astype(np.float32); far = np.zeros(n, np.float32); left = np.arange(n)
            for _ in range(6):                                                     # past a moustache, hair or fingers in front
                r = F.look_up.sc.run(O[left] + D[left] * far[left][:, None], D[left], output=1); h = r['primID'] >= 0; left = left[h]; t = r['tfar'][h] + far[left]; pr = r['primID'][h].astype(int); near = t < .075; w = near & (F.own[pr] == o); j = left[w]; TR[q, j] = pr[w]; TT[q, j] = t[w]; UV[q, j, 0] = r['u'][h][w]; UV[q, j, 1] = r['v'][h][w]; go = near & ~w; far[left[go]] = t[go] + 1e-4; left = left[go]
                if not len(left): break
        kind = np.where(TR >= 0, np.rint(np.asarray(p.Q['kind'])[np.maximum(F.T[np.maximum(TR, 0)][..., 0] - b0, 0) % len(p.V)]).astype(int), -1); win = np.stack([(kind == v).sum(0) for v in range(5)]).argmax(0); c = np.where((TR >= 0) & (kind == win), TT, 99.0); q = c.argmin(0); j = np.nonzero(c.min(0) < 9)[0]; u, v = UV[q[j], j, 0], UV[q[j], j, 1]; tri[z[j]] = TR[q[j], j]; b[z[j]] = np.column_stack([1 - u - v, u, v])


def bake_people(ms, look, W=2048, H=1024, n_sun=9, n_sky=28, turned=False, layout=None, margin=2, gap=9.0, verbose=True, both=True):
    """Bakes people that stand alone (they do not shade each other; groups are one mesh). turned: everybody stands the other way round (facing into the picture).
    layout: keep the texture coordinates of an earlier bake. → list of baked meshes, picture"""
    t0 = time.time(); off = np.array([(i * gap, 0, 0) for i in range(len(ms))], float); TU = np.diag([-1.0, -1.0, 1.0]) if turned else np.eye(3)
    if layout is None:
        j = Mesh.join([BK._shift(m, o) for m, o in zip(ms, off)], 'people'); w = _weight_dirs(j, both) * np.concatenate([np.array([p.dens for p in m.parts])[m.rnd.astype(int)] for m in ms]) * (.55 + .45 * np.clip(np.concatenate([m.vis for m in ms]) * 4, 0, 1)); unwrap(j, W, H, None, margin=margin, weight=w, angle=66, max_density=900, crumbs=(14, 75)); layout = j
    j = layout; q = Texels(j); own = np.empty(len(j.tri), int); base = 0; pn = 0
    for k, m in enumerate(ms): i = np.nonzero(j.part == k)[0]; own[i] = pn + j.rnd[i].astype(int); pn += len(m.parts)
    s_ = 40.0; ground = np.array([(-s_, -s_, -.006), (len(ms) * gap + s_, -s_, -.006), (len(ms) * gap + s_, s_, -.006), (-s_, s_, -.006)]), np.array([(0, 1, 2), (0, 2, 3)]); F = Fine(ms, off, ground, look); t1 = time.time(); tri, b = F.find(q.P, q.N, q.NG, own[q.t]); look_into_mouths(F, q.P, own[q.t], q.px, tri, b); X = np.einsum('ij,ijk->ik', b, F.V[F.T[tri]]).astype(np.float32); Nf = np.einsum('ij,ijk->ik', b, F.N[F.T[tri]]); Nf /= np.linalg.norm(Nf, axis=1, keepdims=True) + 1e-12; NG = F.look_up.N[tri]; fl = (NG * q.NG).sum(1) < -.2; NG = np.where(fl[:, None], -NG, NG); Nf = np.where(fl[:, None], -Nf, Nf); Nf = np.where(((Nf * NG).sum(1) < .05)[:, None], NG, Nf).astype(np.float32)
    # colour and relief
    c, h, ro = np.zeros((len(X), 3), np.float32), np.zeros(len(X), np.float32), np.zeros(len(X), np.float32); po = F.own[tri]; em = np.zeros(len(X), np.float32)
    for k, i, p, b0 in F.parts:
        z = np.nonzero(po == len_index(F, k, i))[0]
        if not len(z): continue
        tt = F.T[tri[z]] - b0; at = (lambda a: np.einsum('ij,ij...->i...', b[z], a[tt])); Q = at(p.Q) if not isinstance(p.Q, dict) else {n: at(a) for n, a in p.Q.items()}; R_ = []; rg = np.random.default_rng(5)
        for e in ((-.5, -.5), (.5, -.5), (-.5, .5), (.5, .5)):                       # four samples per texel, for clean eyes, stripes and letters
            w = np.minimum(q.px[z], .012).astype(np.float32)[:, None] * .5; T_ = np.cross(Nf[z], (.3, .5, .81)); T_ /= np.linalg.norm(T_, axis=1, keepdims=True) + 1e-9; J = (T_ * e[0] + np.cross(Nf[z], T_) * e[1]) * w
            if isinstance(Q, dict): q_ = dict(Q, P=Q['P'] + J[:, :3] @ (np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]) if p.jac is None else p.jac), **({'s': Q['s'] + e[1] * w[:, 0] * (Q['on'] > .5)} if 'on' in Q else {}))
            else: q_ = Q + (J if Q.shape[1] == 3 else np.column_stack([e[0] * w[:, 0] / 1.7, e[1] * w[:, 0] / .6] + [0 * w[:, 0]] * (Q.shape[1] - 2)) if Q.shape[1] == 2 else 0)
            R_.append(p.colour(q_, X[z] - off[k], Nf[z]))
        c[z], h[z], ro[z] = (sum(np.asarray(r[i], np.float32) for r in R_) / 4 for i in range(3))
        if len(R_[0]) > 3: em[z] = sum(np.asarray(r[3], np.float32) for r in R_) / 4
    c = np.clip(np.where(c > .55, .55 + (c - .55) * .55, c), .004, .9); n = q.bump(h, 1.0); n = Nf + (n - q.N); n = (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32); t2 = time.time()
    # light, in the direction in which they stand
    if turned: sc = F.scene; Vt = np.concatenate([F.V * [-1, -1, 1], ground[0] * [-1, 1, 1]]); sc = Scene(Vt, np.concatenate([F.T, (ground[1] + len(F.V))[:, ::-1]]), F.scene.alb, F.scene.soft); X_, N_, G_, n_ = X @ TU, Nf @ TU, NG @ TU, n @ TU
    else: sc, X_, N_, G_, n_ = F.scene, X, Nf, NG, n
    if look.lamps is not None: lk = look.lamps; pos = lk[0]; look.lamps = None                      # street lamps: one row per person, see below
    else: lk = None
    sc.relief = False; X_, N_, G_, n_ = (np.ascontiguousarray(a, np.float32) for a in (X_, N_, G_, n_)); sun, amb, ao, back = light(sc, look, X_ + G_ * .0008, N_, G_, n_sun, n_sky, q.px, .30)
    if lk is not None: look.lamps = lk; amb = amb + _lamps(sc, look, X_, N_, G_, (off[j.part[q.t]] @ TU).astype(np.float32))
    Wh = W * H; ok = np.zeros(Wh, bool); ok[q.ix[back < .5]] = True; ok = ok.reshape(H, W); img = q.image(np.column_stack([amb, ao[:, None]])); isl = q.image(q.isl.astype(np.float32), -1); img = smooth_map(img, q.image(X), q.image(Nf), ok, isl, .05, .5, np.array([1, 2])); img = _mend(img, ok, q.image(np.ones(len(q.P))) > 0); f = img.reshape(Wh, -1)[q.ix]; amb, ao = f[:, :3], f[:, 3]
    from scipy import ndimage as nd                                                 # deep creases may not turn into black spots
    m_ = q.image(np.ones(len(q.P), np.float32)); lo = np.stack([nd.uniform_filter(q.image(amb[:, i]), 21) for i in range(3)], -1) / np.maximum(nd.uniform_filter(m_, 21), 1e-3)[..., None]; amb = np.maximum(amb, .62 * lo.reshape(Wh, 3)[q.ix])
    if (em < 0).any():
        for k in range(len(ms)): z = (j.part[q.t] == k) & np.isin(po, [n for n, (a, _, p, _) in enumerate(F.parts) if a == k and p.name == 'head']); e = z & (em < -.4); amb[e] = np.maximum(amb[e], amb[z].mean(0) * .72) if e.any() else amb[e]
        em = np.maximum(em, 0)
    L = look.dir.astype(np.float32); cs = np.clip((n_ * L).sum(1), 0, None) * step01((N_ * L).sum(1), -.02, .10); tilt = np.clip(1 + .5 * (n_[:, 2] - N_[:, 2]), .5, 1.4); rgb = c * (look.sun / math.pi * (cs * sun)[:, None] + amb * tilt[:, None])
    wrap = np.clip((n_ * L).sum(1) + .25, 0, 1) - np.clip((n_ * L).sum(1), 0, 1); skin = np.array([p.name in ('head', 'hand', 'leg') for _, _, p, _ in F.parts])[po]; rgb += (skin * wrap)[:, None] * c * np.array((1.0, .45, .32), np.float32) * look.sun / math.pi * .16 * sun[:, None]            # light that wanders under the skin
    eye = np.array([(-6.0, -4.0, 3.0)], np.float32) if not turned else np.array([(-6.0, 4.0, 3.0)], np.float32); ref = (off[j.part[q.t]] @ TU).astype(np.float32); kk = np.nonzero(ro < .7)[0]
    if len(kk): v = eye[0] + ref[kk] - X_[kk]; v /= np.linalg.norm(v, axis=1, keepdims=True); fr = np.where((v * N_[kk]).sum(1) < .05, 0, .04 + .5 * (1 - np.clip((v * n_[kk]).sum(1), 0, 1)) ** 5 * (1 - ro[kk])); g = reflect(sc, look, X_[kk] + G_[kk] * .001, n_[kk], G_[kk], eye, ro[kk], 6, off=ref[kk]); rgb[kk] += g * fr[:, None] * (1 - .5 * ro[kk])[:, None]
    rgb += (c * em[:, None]); pic = spread(q.image(np.column_stack([tone(rgb, look.exposure), np.ones(len(rgb))])), q.image(np.ones(len(q.P))) > 0); out = []
    for k, m in enumerate(ms):
        z = j.part == k; d = object.__new__(Mesh); d.__dict__.update(j.__dict__); d.keep(z); d.at = j.at[z]; d.uvt = d.at / np.array([W, H]); d.V = j.V - off[k]; d.name = m.name; d.extras = dict(m.extras); d.box = m.V[m.tri].reshape(-1, 3).min(0), m.V[m.tri].reshape(-1, 3).max(0); d.rgba = pic; d.cut = False; d.atlas = 'crowd'; d.anim = j.anim if m.anim is not None else None; d.turned = turned
        if turned: d.V = d.V @ TU; d.box = np.minimum(d.box[0] @ TU, d.box[1] @ TU), np.maximum(d.box[0] @ TU, d.box[1] @ TU)
        out.append(d)
    if verbose: print(f'baked {len(ms)} people, {len(j.tri)} tris, {j.dens:.0f} px/m; layout {t1 - t0:.0f} s, look-up and colour {t2 - t1:.0f} s, light {time.time() - t2:.0f} s', flush=True)
    return out, layout


def len_index(F, k, i):
    if not hasattr(F, 'ix'): F.ix = {(a, b): n for n, (a, b, _, _) in enumerate(F.parts)}
    return F.ix[(k, i)]


def _lamps(sc, look, X, N, G, off):
    """Street lamps at night, for every person at the same place in front of them and to the sides."""
    pos, col = look.lamps
    def f(c, i):
        r = np.random.default_rng(50 + i); o = X[c] + G[c] * EPS; m = len(o); L = np.zeros((m, 3), np.float32)
        for q in pos:
            for _ in range(2):
                v = q + off[c] - o + r.normal(0, .08, (m, 3)).astype(np.float32); D = np.linalg.norm(v, axis=1); v /= D[:, None]; w = np.clip((v * N[c]).sum(1), 0, 1) * ((v * G[c]).sum(1) > 0) / (math.pi * (D * D + .4)); z = np.nonzero(w > 1e-4)[0]
                if len(z): t = sc.sc.run(o[z].astype(np.float32), v[z].astype(np.float32), output=1); L[z] += col * (w[z] * ((t['primID'] < 0) | (t['tfar'] > D[z] - .3)))[:, None] / 2
        return (L,)
    return fork(f, len(X), 60000)[0]
