"""Folk (the people and the dog who run after the rider), part 1: from fine surfaces to an animated game model.

A figure is a list of Parts like a spectator's (kit_crowd_bake.py), but every part also carries bone weights, and nothing of the light of a map goes into the
picture: the game lights these figures like the riders. finish() makes the light mesh, lays it out, looks up the fine surface under every texel and writes one
picture for colour × soft corner darkening and one for the normals (folds, knitting, wrinkles), roughness per point, bones without rest rotation (their
axes are the game's axes) and packs the points with meshopt."""
import ctypes, glob, io, json, math, os, struct, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_crowd_body as K
from kit_crowd_body import F32, V, nrm, vnormals, step
from kit_crowd_bake import Fine, Part, cull, lighten
from trace import Scene, cosine
from look import Look
import rider_a_bake as RB

G = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)                      # body axes (X forward, Y left, Z up) → game axes (X forward, Y up, Z right)


def near_w(tree, W, P, k=4):
    """Weights at points P from the weights of known points."""
    d, i = tree.query(P, k=k); w = 1 / (d + 1e-4) ** 2; w /= w.sum(1, keepdims=True); return np.einsum('nk,nkb->nb', w, W[i])


class Rig:
    """Bones: name → (parent, place in the bind pose). W: weights are arrays with one column per bone."""
    def __init__(s): s.names, s.parent, s.at = [], {}, {}
    def bone(s, n, parent, at): s.names.append(n); s.parent[n] = parent; s.at[n] = np.asarray(at, float)
    @property
    def ix(s): return {n: i for i, n in enumerate(s.names)}
    def zero(s, n): return np.zeros((n, len(s.names)))
    def one(s, n, bone): W = s.zero(n); W[:, s.ix[bone]] = 1; return W
    def shift(s, W, a, b, k): i = s.ix; c = W[:, i[a]] * k; W[:, i[a]] -= c; W[:, i[b]] += c


# ---------------------------------------------------------------------------------------------------- texture layout
def charts(V_, T, own, limit=66.0, least=14, group=None):
    """Pieces of the surface that can be laid flat → chart number per triangle; small ones join their neighbour. group: number per triangle, no chart crosses a border."""
    P = V_[T]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); A = np.linalg.norm(n, axis=1) / 2 + 1e-14; n = n / (2 * A[:, None]); E = {}
    for t, f in enumerate(T.tolist()):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])): E.setdefault((a, b) if a < b else (b, a), []).append(t)
    nb = [[] for _ in T]
    for (a, b), l in E.items():
        if len(l) == 2 and (group is None or group[l[0]] == group[l[1]]): L = float(np.linalg.norm(V_[a] - V_[b])); nb[l[0]].append((l[1], L)); nb[l[1]].append((l[0], L))
    import heapq
    lab = np.full(len(T), -1); ca = math.cos(math.radians(limit)); k = 0
    for s in np.lexsort((-A, own)):
        if lab[s] >= 0: continue
        m = n[s] * A[s]; lab[s] = k; h = [(1 - n[q] @ n[s], q) for q, _ in nb[s]]; heapq.heapify(h)
        while h:
            _, t = heapq.heappop(h); u = m / np.linalg.norm(m)
            if lab[t] >= 0 or n[t] @ u < ca: continue
            lab[t] = k; m = m + n[t] * A[t]
            for q, _ in nb[t]:
                if lab[q] < 0: heapq.heappush(h, (1 - n[q] @ u, q))
        k += 1
    for _ in range(6):                                                              # crumbs join the neighbour with the longest common edge
        c = np.bincount(lab, minlength=k); moved = False
        for t in np.nonzero(c[lab] < least)[0]:
            w = {}
            for q, L in nb[t]:
                if lab[q] != lab[t] and c[lab[q]] >= c[lab[t]]: w[lab[q]] = w.get(lab[q], 0) + L
            if w: lab[t] = max(w, key=w.get); moved = True
        if not moved: break
    S = [e for e, l in E.items() if len(l) != 2 or lab[l[0]] != lab[l[1]]]; return lab, S


def layout(V_, T, lab, S, size, scale, say=print):
    """Lays the charts flat. Those that could not be solved (rings, tubes) would lie over the others: they are cut again by the way their triangles look."""
    P = V_[T]; c = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); A = np.linalg.norm(c, axis=1) + 1e-14
    for _ in range(3):
        u = RB.unwrap(V_, T, S, size, pack=False); a = (u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 2, 0] - u[:, 0, 0]) * (u[:, 1, 1] - u[:, 0, 1]); n = lab.max() + 1; q = np.bincount(lab, np.abs(a), n) / np.maximum(np.bincount(lab, A, n), 1e-14); f = np.bincount(lab, np.maximum(-a, 0), n) / (np.bincount(lab, np.abs(a), n) + 1e-20); m = np.median(q[q > 0]); bad = (np.bincount(lab, minlength=n) > 1) & (~np.isfinite(q) | (q < .2 * m) | (q > 5 * m) | (np.minimum(f, 1 - f) > .04))
        if not bad.any(): break
        k = np.abs(c / A[:, None]).argmax(1); k = k * 2 + (np.take_along_axis(c, k[:, None], 1)[:, 0] > 0); _, lab = np.unique(np.where(bad[lab], lab * 6 + k, lab * 6), return_inverse=True); E = {}; say(f'{int(bad.sum())} charts cut again')
        for t, g in enumerate(T.tolist()):
            for x, y in ((g[0], g[1]), (g[1], g[2]), (g[2], g[0])): E.setdefault((x, y) if x < y else (y, x), []).append(t)
        S = [e for e, l in E.items() if len(l) != 2 or lab[l[0]] != lab[l[1]]]
    return RB.unwrap(V_, T, S, size, margin=3, scale=scale), lab


# ---------------------------------------------------------------------------------------------------- baking
def corner(sc, P, N, reach=.30, n=56, seed=2):
    """Share of the sky a point sees; things further away than `reach` do not count, those from above count more."""
    r = np.random.default_rng(seed); o = P + N * 8e-4; s = np.zeros(len(P), F32); w = np.zeros(len(P), F32); a, b = r.random(len(P)), r.random(len(P))
    for k in range(n):
        d = cosine(N, (k + a) / n, (b + k * .61803399) % 1); h, t = sc.hit(o, d); g = .55 + .45 * d[:, 2]; w += g; s += g * np.where(h < 0, 1, np.clip(t / reach, 0, 1) ** 1.2)
    return s / w


def quality(im, limit, lo=40, hi=92, **k):
    """Best WebP below a number of bytes."""
    best = None
    while lo <= hi:
        q = (lo + hi) // 2; b = io.BytesIO(); im.save(b, 'WEBP', quality=q, method=6, **k)
        if b.tell() <= limit: best = (q, b.getvalue()); lo = q + 1
        else: hi = q - 1
    return best or (lo, b.getvalue())


def finish(name, parts, rig, out, tris=8000, size=1024, limit=(190000, 170000), extras=None, ao=.85, say=print, weight=None, normal_size=None, group=None, flat=66.0, cards=None, calm=None):
    """parts: Parts with .W (weights of the fine points). weight: function (part, P, N) → detail of the picture. cards: locks of hair (folk_coat.locks): each shows the piece of the picture it grows on."""
    t0 = time.time(); L = light(parts, tris); Vl, Tl, own, o = [], [], [], 0
    for v, t, i in L: Vl.append(v); Tl.append(t + o); own.append(np.full(len(t), i)); o += len(v)
    Vl, Tl, own = np.concatenate(Vl), np.concatenate(Tl), np.concatenate(own); e = Vl[Tl]; ok = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1) > 1e-9; Tl, own = Tl[ok], own[ok]; Nl = vnormals(Vl, Tl); q_ = ~(np.linalg.norm(np.nan_to_num(Nl), axis=1) > .5); Nl[q_] = (0, 0, 1); say(f'{name}: {len(Tl)} triangles, {time.time() - t0:.0f} s')
    lab, S = charts(Vl, Tl, own, limit=flat, group=group and group(own, Vl[Tl].mean(1))); fn = np.cross(*(Vl[Tl][:, k] - Vl[Tl][:, 0] for k in (1, 2))); fn /= np.linalg.norm(fn, axis=1, keepdims=True); d = np.array([p.dens for p in parts])[own]
    if weight: d = d * weight(own, Vl[Tl].mean(1), fn)
    uvc, lab = layout(Vl, Tl, lab, S, size, d, say); say(f'{name}: {lab.max() + 1} charts, {time.time() - t0:.0f} s')
    at = RB.Atlas(size, Vl, Tl, Nl, uvc); bad = ~np.isfinite(at.N).all(1); at.N[bad] = fn[at.t][bad]; at.U, at.W = np.nan_to_num(at.U), np.nan_to_num(at.W); look = Look('balat'); look.lamps = None; m = type('M', (), dict(parts=parts))(); s_ = 6.0; ground = np.array([(-s_, -s_, -9), (s_, -s_, -9), (s_, s_, -9.0)]), np.array([(0, 1, 2)]); F = Fine([m], np.zeros((1, 3)), ground, look); fl = fn[at.t]
    say(f'{name}: layout done, {time.time() - t0:.0f} s'); tri, b = F.find(at.P.astype(F32), at.N.astype(F32), fl.astype(F32), own[at.t], reach=.03); X = np.einsum('ij,ijk->ik', b, F.V[F.T[tri]]).astype(F32); Nf = np.einsum('ij,ijk->ik', b, F.N[F.T[tri]]); Nf /= np.linalg.norm(Nf, axis=1, keepdims=True) + 1e-12; Nf = np.where(((Nf * at.N).sum(1) < .1)[:, None], at.N, Nf).astype(F32)
    if calm: Nf = gentle(at, Nf, calm, [i for i, p in enumerate(parts) if p.name in ('body', 'head')], own)
    c, h, ro = np.zeros((len(X), 3), F32), np.zeros(len(X), F32), np.full(len(X), .8, F32); po = F.own[tri]; px = np.full(len(X), at.px, F32)
    for n, (k, i, p, b0) in enumerate(F.parts):
        z = np.nonzero(po == n)[0]
        if not len(z): continue
        tt = F.T[tri[z]] - b0; f = (lambda a: np.einsum('ij,ij...->i...', b[z], np.asarray(a)[tt])); Q = f(p.Q) if not isinstance(p.Q, dict) else {q: f(a) for q, a in p.Q.items()}; R_ = []
        for e in ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)):               # four samples per texel, for clean eyes, stripes and flowers
            w = px[z][:, None]; T_ = np.cross(Nf[z], (.3, .5, .81)); T_ /= np.linalg.norm(T_, axis=1, keepdims=True) + 1e-9; J = (T_ * e[0] + np.cross(Nf[z], T_) * e[1]) * w; q_ = dict(Q, P=Q['P'] + J) if isinstance(Q, dict) else Q + J if Q.shape[1] == 3 else Q; R_.append(p.colour(q_, X[z], Nf[z]))
        c[z], h[z], ro[z] = (sum(np.asarray(r[i], F32) for r in R_) / 4 for i in range(3))
    say(f'{name}: colours done, {time.time() - t0:.0f} s'); n = at.bump(Nf.astype(float), h.astype(float)); a = corner(F.scene, X + F.look_up.N[tri] * 6e-4, Nf); im, w = at.image(a), at.image(np.ones(len(a))); from scipy.ndimage import gaussian_filter as gf; a = (gf(im, .8) / np.maximum(gf(w, .8), 1e-3))[at.row, at.col]; a = np.clip(1 - ao * (1 - np.clip(a * 1.04, 0, 1)), np.array([getattr(p, 'floor', .16) for _, _, p, _ in F.parts])[po], 1)
    red = np.array([p.name in ('head', 'hand', 'leg') for _, _, p, _ in F.parts])[po]; tint = a[:, None] ** np.where(red[:, None], np.array([(.62, 1.05, 1.15)]), np.array([(.95, 1.0, 1.03)])); rgb = np.clip(c * tint, .002, .92); srgb = np.where(rgb < .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055)
    base = at.texture(srgb); nor = at.texture((at.tangent(n) * .5 + .5) * [1, 1, 0] + [0, 0, 1.0])
    if normal_size and normal_size != size: from PIL import Image; nor = nor.resize((normal_size, normal_size), Image.BOX)
    q1, b1 = quality(base, limit[0]); q2, b2 = quality(nor, limit[1]); say(f'{name}: picture {1 / at.px:.0f} texels/m, {len(at.t) / size / size * 100:.0f} % used, colour {len(b1) // 1024} KB (q {q1}), normals {len(b2) // 1024} KB (q {q2}), {time.time() - t0:.0f} s')
    vi, uv, T2 = RB.split(Vl, Tl, uvc); from scipy.spatial import cKDTree; W = np.zeros((len(Vl), len(rig.names))); rough = np.zeros(len(Vl)); deep = np.zeros(len(Vl))
    r_ = np.bincount(Tl[at.t].ravel(), np.repeat(ro, 3) * at.b.ravel(), len(Vl)) / np.maximum(np.bincount(Tl[at.t].ravel(), at.b.ravel(), len(Vl)), 1e-6); rough[:] = np.where(r_ > 0, r_, .8)
    o = 0
    for v, t, i in L: p = parts[i]; K_ = cKDTree(p.V); W[o:o + len(v)] = near_w(K_, p.W, v); deep[o:o + len(v)] = 0 if getattr(p, 'deep', None) is None else p.deep[K_.query(v)[1]]; o += len(v)
    import folk_skin as SK; W = SK.follow(Vl, Tl, SK.soften(Vl, Tl, W, rig.names), rig.names, np.clip(deep / .06, 0, 1))      # armpits, crotch, cloth under cloth
    P_, N_, W_, R_, D_ = Vl[vi], Nl[vi], W[vi], rough[vi], deep[vi]
    if cards is not None: a_, n_, u_, t_, w_ = stick(cards, Vl, Tl, uvc, lab, own, at, size); T2 = np.concatenate([T2, t_ + len(P_)]); P_, N_, uv, W_, R_, D_ = np.concatenate([P_, a_]), np.concatenate([N_, n_]), np.concatenate([uv, u_]), np.concatenate([W_, w_]), np.r_[R_, np.full(len(a_), .86)], np.r_[D_, np.zeros(len(a_))]; say(f'{name}: {len(t_)} triangles of hair, {len(T2)} together')
    r = write(out, rig, P_, N_, uv, W_, R_, T2, (b1, b2), extras or {}, deep=D_); say(f'{name}: {len(vi)} points, {r // 1024} KB, {time.time() - t0:.0f} s'); return base, nor



def gentle(at, Nf, most, which, own, blur=5.0):
    """In folds the look-up jumps from one wall to the other between two triangles, and the light draws the edge of that triangle: a torn flap above the eye, a cut at the root of the tail.
    What the fine surface adds to the light one is therefore smoothed over a finger's breadth and kept below `most` (the hair itself comes from the relief and stays sharp)."""
    from scipy.ndimage import gaussian_filter as gf; z = np.isin(own[at.t], which); D = np.where(z[:, None], Nf - at.N, 0); w = np.maximum(gf(np.asarray(at.image(z.astype(float)), float), blur), 1e-3); D = np.stack([(gf(np.asarray(at.image(D[:, k]), float), blur) / w)[at.row, at.col] for k in range(3)], 1); D -= (D * at.N).sum(1, keepdims=True) * at.N; r = np.linalg.norm(D, axis=1, keepdims=True); D *= most * np.tanh(r / most) / np.maximum(r, 1e-6)
    Q = at.N + D; Q /= np.linalg.norm(Q, axis=1, keepdims=True); return np.where(z[:, None], Q, Nf).astype(F32)


def stick(cards, Vl, Tl, uvc, lab, own, at, size):
    """Where the locks lie in the picture: on the piece of skin below them, all five points on the same piece (a lock that reaches over a cut is drawn smaller in the picture, or left out)."""
    from scipy.spatial import cKDTree; fl, air, n, f, tri, w = cards; b = np.nonzero(own == 0)[0]; A = Vl[Tl[b]]; fn = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]); a2 = np.linalg.norm(fn, axis=1); fn = fn / (a2[:, None] + 1e-20); _, near = cKDTree(A.mean(1)).query(fl, k=14)
    def bary(p, t): q = A[t]; m = fn[t]; k = a2[t] + 1e-20; f_ = lambda i, j: np.einsum('...i,...i', np.cross(q[..., j, :] - q[..., i, :], p - q[..., i, :]), m) / k; return np.stack([f_(1, 2), f_(2, 0), f_(0, 1)], -1)
    B = bary(fl[:, None], near); c = np.clip(B, 0, None); c /= c.sum(-1, keepdims=True); d = np.linalg.norm(np.einsum('pki,pkij->pkj', c, A[near]) - fl[:, None], axis=-1) + .05 * ((fn[near] * n[:, None]).sum(-1) < .3); j = d.argmin(1); r = np.arange(len(fl)); t = near[r, j]; U = uvc[b]; uv = np.einsum('pi,pij->pj', c[r, j], U[t]); L = lab[b][t].reshape(-1, 5); one = (L == L[:, :1]).all(1)
    img = np.full((size, size), -1); img[at.row, at.col] = lab[at.t]; row = lambda u: (np.clip(((1 - u[..., 1]) * size).astype(int), 0, size - 1), np.clip((u[..., 0] * size).astype(int), 0, size - 1)); flip = (img[row(uv[::5])] == L[:, 0]).mean() < .5; look = lambda u: img[row(np.stack([u[..., 0], 1 - u[..., 1]], -1) if flip else u)]
    q = uv.reshape(-1, 5, 2).copy(); P5 = fl.reshape(-1, 5, 3); mid = P5.mean(1); ok = one.copy()
    for k in (.7, .45, .25):                                                          # over a cut: continue the piece of the root instead, smaller
        z = np.nonzero(~ok)[0]
        if not len(z): break
        p = P5[z, :1] * .5 + P5[z, 1:2] * .5; g = np.einsum('pqi,pij->pqj', bary(p + (P5[z] - p) * k, np.repeat(t.reshape(-1, 5)[z, :1], 5, 1)), U[t.reshape(-1, 5)[z, 0]]); good = (look(g) == L[z, :1]).all(1); q[z[good]] = g[good]; ok[z[good]] = True
    keep = np.repeat(ok, 5); new = np.cumsum(keep) - 1; T = tri[keep[tri].all(1)]; return air[keep], n[keep], q.reshape(-1, 2)[keep], new[T], w[keep]


def light(parts, tris):
    """Light meshes that use their budget as given: the share of what is visible. → (V, T, part)"""
    cull(parts, near=.10)
    for p in parts:
        if getattr(p, 'whole', False): p.cv, p.ct, p.ck = p.V, p.T, np.full(len(p.V), .5)
    for p in parts:                                                                 # crumbs that show through a gap somewhere are not worth a triangle
        if len(p.ct): t = pieces(p.cv, p.ct, .0016 if p.name in ('inside', 'hand', 'leg', 'collar') else .0006); u, j = np.unique(t, return_inverse=True); p.cv, p.ct, p.ck = p.cv[u], j.reshape(-1, 3), p.ck[u]
    out = []
    for v, t, i in lighten(parts, tris): t = pieces(v, t, .0006); u, j = np.unique(t, return_inverse=True); out.append((v[u], j.reshape(-1, 3), i))
    return [o for o in out if len(o[1])]


def pieces(V_, T, least):
    """Triangles of the connected pieces that are larger than `least` square metres."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    _, w = np.unique(np.round(V_ * 2e5).astype(np.int64), axis=0, return_inverse=True); w = w.ravel()[T]; e = np.concatenate([w[:, [0, 1]], w[:, [1, 2]]]); n = len(V_); _, c = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False); c = c[w[:, 0]]; P = V_[T]; a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2; return T[np.bincount(c, a, n)[c] > least]


# ---------------------------------------------------------------------------------------------------- file
class _Opt:
    """meshopt encoder: the library that comes with Blender."""
    def __init__(s):
        import bpy; s.l = l = ctypes.CDLL(os.path.join(bpy.__file__.split('site-packages')[0], 'site-packages', 'bpy', 'lib', 'libmeshoptimizer.so')); z = ctypes.c_size_t
        for n in ('meshopt_encodeVertexBufferBound', 'meshopt_encodeIndexBufferBound', 'meshopt_encodeVertexBuffer', 'meshopt_encodeIndexBuffer', 'meshopt_optimizeVertexFetchRemap'): getattr(l, n).restype = z
        l.meshopt_encodeVertexVersion(0); l.meshopt_encodeIndexVersion(1)
    def order(s, T, n):
        i = np.ascontiguousarray(T.reshape(-1), np.uint32); o = np.empty_like(i); p = lambda a: a.ctypes.data_as(ctypes.c_void_p); z = ctypes.c_size_t; s.l.meshopt_optimizeVertexCache(p(o), p(i), z(len(i)), z(n)); r = np.empty(n, np.uint32); s.l.meshopt_optimizeVertexFetchRemap(p(r), p(o), z(len(o)), z(n)); return r[o].reshape(-1, 3), r
    def points(s, a):
        a = np.ascontiguousarray(a); n, k = len(a), a.nbytes // len(a); z = ctypes.c_size_t; c = s.l.meshopt_encodeVertexBufferBound(z(n), z(k)); b = ctypes.create_string_buffer(c); m = s.l.meshopt_encodeVertexBuffer(b, z(c), a.ctypes.data_as(ctypes.c_void_p), z(n), z(k)); return b.raw[:m], n, k
    def index(s, T, nv):
        i = np.ascontiguousarray(T.reshape(-1), np.uint32); z = ctypes.c_size_t; c = s.l.meshopt_encodeIndexBufferBound(z(len(i)), z(nv)); b = ctypes.create_string_buffer(c); m = s.l.meshopt_encodeIndexBuffer(b, z(c), i.ctypes.data_as(ctypes.c_void_p), z(len(i))); return b.raw[:m], len(i)


def write(path, rig, P, N, uv, W, rough, T, pics, extras, material='M_Folk', deep=None, morphs=(), soft=None, open_=None):
    """P, N in body axes. Points are 16 bits around the middle of the figure: the offset lies in the bind matrices, where a skinned mesh takes it from.
    morphs: [(name, moves of the points, changes of the normals)], the faces the game mixes in."""
    O = _Opt(); T, r = O.order(T, len(P)); inv = np.empty(len(P), int); inv[r] = np.arange(len(P)); deep = np.zeros(len(P)) if deep is None else deep; P, N, uv, W, rough, deep = (np.asarray(a)[inv] for a in (P, N, uv, W, rough, deep)); P, N = P @ G.T, N @ G.T
    c = np.round((P.min(0) + P.max(0)) / 2, 3); s = float(np.ceil(np.abs(P - c).max() * 100) / 100); q = np.zeros((len(P), 4), np.int16); q[:, :3] = np.round((P - c) / s * 32767); n = np.zeros((len(P), 4), np.int8); n[:, :3] = np.round(N * 127); uv = np.round(np.clip(np.column_stack([uv[:, 0], 1 - uv[:, 1]]), 0, 1) * 65535).astype(np.uint16)
    j = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, j, 1); w[w < .012] = 0; w /= w.sum(1, keepdims=True); w8 = np.floor(w * 255 + .5).astype(int); w8[:, 0] += 255 - w8.sum(1); j = np.where(w8 > 0, j, 0); ro = np.zeros((len(P), 4), np.uint8); ro[:, 0] = np.round(np.clip(rough, 0, 1) * 255); ro[:, 1] = np.round(np.clip(deep / .06, 0, 1) * 255)      # second number: how deep it lies under other cloth, 1 = 6 cm
    ro[:, 2] = 0 if soft is None else np.round(np.clip(np.asarray(soft)[inv], 0, 1) * 255); ro[:, 3] = 255 if open_ is None else np.round(np.clip(np.asarray(open_)[inv], 0, 1) * 255)      # third: skin (1) or not (0), fourth: 1 = in the open, less = inside of the mouth
    mo = [(q_, np.asarray(a)[inv] @ G.T, np.asarray(b)[inv] @ G.T) for q_, a, b in morphs]
    B, views, acc = bytearray(), [], []; fall = 0
    def view(b, count, stride, mode, target):
        nonlocal fall
        while len(B) % 4: B.append(0)
        v = dict(buffer=1, byteOffset=fall, byteLength=count * stride, target=target, extensions=dict(EXT_meshopt_compression=dict(buffer=0, byteOffset=len(B), byteLength=len(b), byteStride=stride, count=count, mode=mode))); fall += (count * stride + 3) // 4 * 4
        if mode == 'ATTRIBUTES': v['byteStride'] = stride
        B.extend(b); views.append(v); return len(views) - 1
    def attr(a, ct, kind, norm=True, mm=False):
        b, cnt, k = O.points(a); d = dict(bufferView=view(b, cnt, k, 'ATTRIBUTES', 34962), componentType=ct, count=cnt, type=kind)
        if norm: d['normalized'] = True
        if mm: d['min'] = [int(x) for x in a[:, :3].min(0)]; d['max'] = [int(x) for x in a[:, :3].max(0)]
        acc.append(d); return len(acc) - 1
    at = dict(POSITION=attr(q, 5122, 'VEC3', mm=True), NORMAL=attr(n, 5120, 'VEC3'), TEXCOORD_0=attr(uv, 5123, 'VEC2'), JOINTS_0=attr(j.astype(np.uint8), 5121, 'VEC4', False), WEIGHTS_0=attr(w8.astype(np.uint8), 5121, 'VEC4'), _ROUGH=attr(ro, 5121, 'VEC4')); wide = lambda a, k, t: np.column_stack([np.round(a * k), np.zeros(len(a))]).astype(t); tg = [dict(POSITION=attr(wide(a / s, 32767, np.int16), 5122, 'VEC3', mm=True), NORMAL=attr(wide(np.clip(b, -1, 1), 127, np.int8), 5120, 'VEC3')) for _, a, b in mo]; b, ni = O.index(T, len(P)); acc.append(dict(bufferView=view(b, ni, 2, 'TRIANGLES', 34963), componentType=5123, count=ni, type='SCALAR')); idx = len(acc) - 1
    def raw(b):
        while len(B) % 4: B.append(0)
        views.append(dict(buffer=0, byteOffset=len(B), byteLength=len(b))); B.extend(b); return len(views) - 1
    names = rig.names; A = {n: np.round(G @ rig.at[n], 5) for n in names}; ib = np.tile(np.eye(4), (len(names), 1, 1))
    for i, n in enumerate(names): ib[i, :3, :3] *= s; ib[i, :3, 3] = c - A[n]
    acc.append(dict(bufferView=raw(ib.transpose(0, 2, 1).reshape(-1, 16).astype('<f4').tobytes()), componentType=5126, count=len(names), type='MAT4')); ibm = len(acc) - 1; img = [raw(p) for p in pics]
    nodes = [dict(name=n, translation=[float(x) for x in np.round(A[n] - (A[rig.parent[n]] if rig.parent[n] else 0), 5)]) for n in names]
    for i, n in enumerate(names):
        if rig.parent[n]: nodes[names.index(rig.parent[n])].setdefault('children', []).append(i)
    nodes.append(dict(name='Folk', mesh=0, skin=0)); nodes.append(dict(name='Root', children=[i for i, n in enumerate(names) if not rig.parent[n]] + [len(names)], extras=extras))
    js = dict(asset=dict(version='2.0', generator='dik-inis folk'), scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=[dict(name='Folk', primitives=[dict(attributes=at, indices=idx, material=0, **(dict(targets=tg) if tg else {}))], **(dict(weights=[0] * len(mo), extras=dict(targetNames=[q_ for q_, _, _ in mo])) if mo else {}))], skins=[dict(joints=list(range(len(names))), inverseBindMatrices=ibm)], accessors=acc, bufferViews=views,
              materials=[dict(name=material, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0.0, roughnessFactor=1.0), normalTexture=dict(index=1))], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], textures=[dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=i))) for i in (0, 1)], images=[dict(name=n, mimeType='image/webp', bufferView=v) for n, v in zip(('colour', 'normal'), img)],
              buffers=[dict(byteLength=0), dict(byteLength=fall, extensions=dict(EXT_meshopt_compression=dict(fallback=True)))], extensionsUsed=['EXT_meshopt_compression', 'EXT_texture_webp', 'KHR_mesh_quantization'], extensionsRequired=['EXT_meshopt_compression', 'EXT_texture_webp', 'KHR_mesh_quantization'])
    while len(B) % 4: B.append(0)
    js['buffers'][0]['byteLength'] = len(B); t = json.dumps(js, separators=(',', ':')).encode(); t += b' ' * (-len(t) % 4)
    with open(path + '.tmp', 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(t) + len(B)) + struct.pack('<I4s', len(t), b'JSON') + t + struct.pack('<I4s', len(B), b'BIN\0') + bytes(B))
    os.replace(path + '.tmp', path); return os.path.getsize(path)


# ---------------------------------------------------------------------------------------------------- pictures while modelling
def show(parts, path, views=((3.2, 1.6, 1.5),), at=(0, 0, .85), fov=34, size=(420, 720), colour=True):
    from kit_crowd_view import clay
    P = []
    for p in parts:
        N = vnormals(p.V, p.T); c = np.asarray(p.colour(p.Q, p.V, N)[0], float) if colour else (.62, .60, .56); P.append((p.V, p.T, c))
    clay(P, path, views, at, fov, size)
