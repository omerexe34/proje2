"""Light on surface points, computed with Embree in several processes: soft sun shadows, sky, bounces, corner darkening, reflections."""
import math, os, multiprocessing as mp
import numpy as np
import noise  # noqa: F401  (sets numba up for forking)
import numba as nb
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh

PROCS = int(os.environ.get('BAKE_PROCS', 3))
EPS = 2e-3


class Scene:
    """Triangles with one average colour per triangle. cut: optional function (tri, u, v) → bool array, True where a hit is a hole."""
    emi = None; lights = None; relief = False; sunray = None                   # optional: light of glowing faces (n, 3), lamps of the model, directional light map, own way of the sun's rays (Gaps in level.py)
    def __init__(s, V, tri, alb, soft=None):
        s.T = np.asarray(V, np.float32)[tri]; s.alb = np.asarray(alb, np.float32); s.soft = np.zeros(len(tri), np.float32) if soft is None else np.asarray(soft, np.float32); s.sc = rtcore_scene.EmbreeScene(); s.mesh = TriangleMesh(s.sc, s.T); n = np.cross(s.T[:, 1] - s.T[:, 0], s.T[:, 2] - s.T[:, 0]); s.N = (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)).astype(np.float32); s.any_soft = bool(s.soft.any())

    def hit(s, o, d):
        """→ triangle (-1 = none), distance."""
        r = s.sc.run(o.astype(np.float32), d.astype(np.float32), output=1); return r['primID'], r['tfar']

    def shade(s, o, d):
        """Share of light that passes: 1 = free, 0 = blocked. Leaves and cloth (soft > 0) let some of it through."""
        o = o.astype(np.float32); d = d.astype(np.float32)
        if not s.any_soft: return (s.sc.run(o, d, query='OCCLUDED') != 0).astype(np.float32) if _occ_free(s) else (s.sc.run(o, d, query='INTERSECT') < 0).astype(np.float32)
        out = np.ones(len(o), np.float32); idx = np.arange(len(o))
        for _ in range(4):
            t = s.sc.run(o, d, output=1); p = t['primID']; h = p >= 0; out[idx[h]] *= s.soft[p[h]]; go = h.copy(); go[h] = s.soft[p[h]] > 0
            if not go.any(): break
            o = o[go] + d[go] * (t['tfar'][go][:, None] + 0.004); d = d[go]; idx = idx[go]
        return out


_free = None
def _occ_free(s):
    """Does this embree build return a non-zero value for free rays with OCCLUDED? Tested once."""
    global _free
    if _free is None:
        q = rtcore_scene.EmbreeScene(); m = TriangleMesh(q, np.array([[[-1, -1, 0], [1, -1, 0], [0, 1, 0]]], np.float32)); a = q.run(np.array([[0, 0, 1], [5, 5, 1]], np.float32), np.array([[0, 0, -1], [0, 0, -1]], np.float32), query='OCCLUDED'); _free = bool(a[0] == 0 and a[1] != 0); _free_inv = bool(a[0] != 0 and a[1] == 0); del m
        if not _free and not _free_inv: raise RuntimeError('embree: unexpected occlusion result')
    return _free


def basis(N):
    a = np.where(np.abs(N[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]], np.float32), np.array([[1.0, 0, 0]], np.float32)); t = np.cross(a, N); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-20; return t, np.cross(N, t)


def cosine(N, u, v):
    r = np.sqrt(u); p = 2 * math.pi * v; t, b = basis(N); return (t * (r * np.cos(p))[:, None] + b * (r * np.sin(p))[:, None] + N * np.sqrt(np.maximum(0, 1 - u))[:, None]).astype(np.float32)


def sun_dirs(look, n, u, v):
    L = look.dir; a = np.array((0, 0, 1.0)) if abs(L[2]) < 0.9 else np.array((1.0, 0, 0)); t = np.cross(a, L); t /= np.linalg.norm(t); b = np.cross(L, t); r = np.sqrt(u) * math.tan(look.size); p = 2 * math.pi * v; d = L + t * (r * np.cos(p))[:, None] + b * (r * np.sin(p))[:, None]; return (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)


def _light(sc, look, P, N, NG, n_sun, n_sky, seed, sizes, near):
    """One chunk of points → sun visibility (n,), sky + bounce irradiance / π (n, 3), corner darkening (n,), share of rays that hit back sides (n,)."""
    m = len(P); r = np.random.default_rng(seed); o = P + NG * EPS; ns = sc.N; sun = np.zeros(m, np.float32); a, b = r.random(m), r.random(m); T, B = basis(NG); s2 = sizes[:, None]
    for k in range(n_sun):
        u = (k + r.random(m)) / n_sun; v = (b + k * 0.61803399) % 1; ju, jv = ((k * 0.7548777 + a) % 1 - 0.5), ((k * 0.5698403 + b) % 1 - 0.5); d = sun_dirs(look, m, u, v); front = (d * NG).sum(1) > 0
        if front.any(): f = np.nonzero(front)[0]; sun[f] += (sc.sunray or sc.shade)(o[f] + (T[f] * (ju[f, None] * s2[f]) + B[f] * (jv[f, None] * s2[f])), d[f])
    sun /= max(1, n_sun); G = np.zeros((m, 3, 3), np.float32) if sc.relief else None; L = np.zeros((m, 3), np.float32); ao = np.zeros(m, np.float32); back = np.zeros(m, np.float32); E = look.sun / math.pi; a, b = r.random(m), r.random(m)
    for k in range(n_sky):
        u = (k + a) / n_sky; v = (b + k * 0.61803399) % 1; d = cosine(N, u % 1, v); c = (d * NG).sum(1) <= 0.002
        if c.any(): d[c] = cosine(NG[c], u[c] % 1, v[c])
        p, t = sc.hit(o, d); miss = p < 0
        if miss.any():
            e_ = look.env(d[miss]); L[miss] += e_
            if G is not None: _toward(G, miss, e_, d[miss], N[miss])
        h = np.nonzero(~miss)[0]
        if not len(h): continue
        ph, th = p[h], t[h]; ao[h] += np.clip(1 - th / near, 0, 1); q = ns[ph]; bs = (q * d[h]).sum(1) > 0; thin = sc.soft[ph] > 0; back[h[bs & ~thin]] += 1; q = np.where(bs[:, None], -q, q); X = o[h] + d[h] * (th[:, None] - 1e-3) + q * EPS; alb = sc.alb[ph]; cs = np.clip(q @ look.dir.astype(np.float32), 0, 1); rad = np.zeros((len(h), 3), np.float32); w = np.nonzero(cs > 0)[0]
        if len(w): rad[w] += alb[w] * E * (cs[w] * sc.shade(X[w], np.broadcast_to(look.dir.astype(np.float32), (len(w), 3))))[:, None]
        d2 = cosine(q, r.random(len(h)), r.random(len(h))); p2, t2 = sc.hit(X, d2); m2 = p2 < 0; inc = np.zeros((len(h), 3), np.float32)       # second bounce
        if m2.any(): inc[m2] = look.env(d2[m2])
        g = np.nonzero(~m2)[0]
        if len(g):
            q2 = ns[p2[g]]; q2 = np.where(((q2 * d2[g]).sum(1) > 0)[:, None], -q2, q2); c2 = np.clip(q2 @ look.dir.astype(np.float32), 0, 1); X2 = X[g] + d2[g] * (t2[g][:, None] - 1e-3) + q2 * EPS; v2 = np.zeros(len(g), np.float32); w = np.nonzero(c2 > 0)[0]
            if len(w): v2[w] = sc.shade(X2[w], np.broadcast_to(look.dir.astype(np.float32), (len(w), 3)))
            amb = (look.hor * 0.35 + look.mid * 0.35) * look.power; inc[g] = sc.alb[p2[g]] * (E * (c2 * v2)[:, None] + amb * (0.30 + 0.25 * q2[:, 2:3]))
        rad += alb * inc
        if sc.emi is not None: rad += sc.emi[ph] * (~bs)[:, None]                # glowing faces: lit windows, signs
        if sc.lights is not None: rad += alb * np.minimum(_own_lamps(sc, X, q, q, r, one=True), 0.6)     # the model's own lamps, bounced once (limited: no bright specks)
        rad = np.minimum(rad, 6.0); L[h] += rad
        if G is not None: _toward(G, h, rad, d[h], N[h])
    k = max(1, n_sky); L /= k
    if G is not None: G /= k
    if look.lamps:                                                             # street lamps: direct light with shadows
        pos, col = look.lamps; cols = getattr(look, 'cols', None)              # cols: a colour for each lamp
        for j_, q in enumerate(pos):
            if cols is not None: col = cols[j_]
            size, rays = getattr(look, 'wide', None) or (0.05, 1)               # wide: how large the lamps are, and how many rays go to each. With one ray to a point the edge of a shadow comes out torn like paper
            for _ in range(rays):
                v = q - o + r.normal(0, size, (m, 3)).astype(np.float32); D = np.linalg.norm(v, axis=1); v /= D[:, None]; c = np.clip((v * N).sum(1), 0, 1) * ((v * NG).sum(1) > 0) / (math.pi * (D * D + 0.4)); f = np.nonzero(c > 1e-4)[0]
                hit = sc.sc.run((o[f]).astype(np.float32), v[f].astype(np.float32), output=1) if len(f) else None
                if hit is None: continue
                free = (hit['primID'] < 0) | (hit['tfar'] > D[f] - 0.25); add = col * (c[f] * free / rays)[:, None]; L[f] += add
                if G is not None: _toward(G, f, add, v[f], N[f])
    if sc.lights is not None: L += _own_lamps(sc, o, N, NG, r, G=G)
    return (sun, L, ao / k, back / k) if G is None else (sun, L, ao / k, back / k, G.reshape(m, 9))


def _toward(G, i, rad, d, N):
    """Directional light map: keeps for each colour the vector g with light(n) = g · n for normals n near N."""
    w = d / np.maximum((d * N).sum(1), 0.12)[:, None]; G[i] += rad[:, :, None] * w[:, None, :]


def _own_lamps(sc, o, N, NG, r, n=2, one=False, G=None):
    """Direct light of the lamps that belong to the model (B.light), with soft shadows → irradiance / π (m, 3).
    one: a single lamp per point, picked at random (for bounces)."""
    p0, p1, col, size = sc.lights; m = len(o); L = np.zeros((m, 3), np.float32); pw = col.max(1); e = p1 - p0; long = np.sqrt((e ** 2).sum(1)); tube = long > 1e-3; e = e / np.maximum(long, 1e-3)[:, None]; pick = lambda a, j, f: a[j[f]] if np.ndim(j) else a[j]

    def add(j, share, k=0, K=1):
        sz, ln = size[j], long[j]; h2 = lambda q: q[:, None] if np.ndim(q) == 1 else q; w0 = o - p0[j]; t0 = (w0 * e[j]).sum(1); H = np.sqrt(np.maximum((w0 ** 2).sum(1) - t0 * t0, 1e-4)); a, b = np.arctan(-t0 / H), np.arctan((ln - t0) / H)
        t = np.clip(t0 + H * np.tan(a + (b - a) * (k + r.random(m)) / K), 0, ln); lin_ = tube[j]; pdf = np.where(lin_, H / (np.maximum(b - a, 1e-5) * (H * H + (t - t0) ** 2)) * np.maximum(ln, 1e-3), 1.0)                # equal angles along a tube: no noise close to it
        p = p0[j] + e[j] * np.where(lin_, t, 0)[:, None] + r.normal(0, 0.5, (m, 3)) * h2(sz); v = p - o; D = np.linalg.norm(v, axis=1) + 1e-6; v /= D[:, None]
        c = np.clip((v * N).sum(1), 0, 1) * ((v * NG).sum(1) > 0) / (math.pi * (D * D + sz * sz + 0.0025) * pdf); w = np.minimum(1, c * pw[j] * share / 0.002); f = np.nonzero(r.random(m) < w)[0]                      # weak light: fewer rays, each with more weight
        if not len(f): return
        z = sc.sc.run(o[f].astype(np.float32), v[f].astype(np.float32), output=1); free = (z['primID'] < 0) | (z['tfar'] > D[f] - 0.04 - 2.5 * pick(size, j, f)); q = ((c[f] * free * (share[f] if np.ndim(share) else share) / w[f])[:, None] * pick(col, j, f)).astype(np.float32); L[f] += q
        if G is not None: _toward(G, f, q, v[f].astype(np.float32), N[f])
    if one: cdf = np.cumsum(pw) / pw.sum(); j = np.minimum(np.searchsorted(cdf, r.random(m)), len(pw) - 1); add(j, (pw.sum() / pw[j]).astype(np.float32))
    else:
        for j in range(len(pw)):
            K = n * (2 if tube[j] else 1); near = np.linalg.norm(o - p0[j], axis=1) < 25 * size[j] if not tube[j] else None
            if near is None or not near.any():
                for k in range(K): add(j, 1 / K, k, K)
            else:                                                              # close to a lamp its own shade throws a shadow: more rays there, or it comes out as dark specks
                for k in range(16): add(j, np.where(near, 1 / 16, 1 / K if k < K else 0).astype(np.float32), k, 16)
    return L


def lamp_arrays(lights):
    """List from B.light → arrays for Scene.lights."""
    from look import lin
    return tuple(np.array(x, np.float32) for x in ([l[0] for l in lights], [l[1] for l in lights], [lin(l[2]) * l[3] for l in lights], [l[4] for l in lights]))


_job = None
def _run(i):
    f, chunks, args = _job; return f(*[a[chunks[i]] if isinstance(a, np.ndarray) and a.ndim and len(a) == chunks[-1].stop else a for a in args], i) if False else f(chunks[i], i)


def fork(f, n, chunk):
    """Runs f(slice, number) over n points in forked processes and joins the results."""
    global _job; ch = [slice(i, min(n, i + chunk)) for i in range(0, n, chunk)]; _job = (f, ch, None)
    if len(ch) == 1 or PROCS == 1: r = [f(c, i) for i, c in enumerate(ch)]
    else:
        with mp.get_context('fork').Pool(min(PROCS, len(ch))) as p: r = p.map(_run, range(len(ch)), 1)
    return [np.concatenate([x[k] for x in r]) for k in range(len(r[0]))] if len(r) > 1 else list(r[0])


def light(sc, look, P, N, NG, n_sun=10, n_sky=24, sizes=None, near=0.45, seed=7):
    _occ_free(sc); sizes = np.full(len(P), 0.02, np.float32) if sizes is None else sizes.astype(np.float32); P, N, NG = (a.astype(np.float32) for a in (P, N, NG)); order = np.argsort(_morton(P), kind='stable')      # neighbours in space together: much faster rays
    P, N, NG, sizes = P[order], N[order], NG[order], sizes[order]; r = fork(lambda c, i: _light(sc, look, P[c], N[c], NG[c], n_sun, n_sky, seed + i, sizes[c], near), len(P), 40000); back = np.empty(len(P), np.int64); back[order] = np.arange(len(P)); return [x[back] for x in r]


def _morton(P):
    q = ((P - P.min(0)) / (np.ptp(P, 0).max() + 1e-6) * 1023).astype(np.int64); r = np.zeros(len(P), np.int64)
    for b in range(10): r |= ((q[:, 0] >> b) & 1) << (3 * b) | ((q[:, 1] >> b) & 1) << (3 * b + 1) | ((q[:, 2] >> b) & 1) << (3 * b + 2)
    return r


def reflect(sc, look, P, N, NG, eye, rough, n=8, seed=3, off=None):
    """Mirror light seen from the point `eye` + off (a list of eyes is averaged): blurred by roughness (n,). → radiance (n, 3)."""
    eyes = np.atleast_2d(np.asarray(eye, np.float32)); P, N, NG = (a.astype(np.float32) for a in (P, N, NG)); E = look.sun / math.pi; off = np.broadcast_to(np.zeros(3, np.float32) if off is None else np.asarray(off, np.float32), P.shape)

    def f(c, i):
        r = np.random.default_rng(seed + i); w0 = off[c]; p, nn, g, rr = P[c], N[c], NG[c], rough[c]; m = len(p); out = np.zeros((m, 3), np.float32)
        for k in range(n):
            v = p - eyes[k % len(eyes)] - w0; v /= np.linalg.norm(v, axis=1, keepdims=True); u = (k + r.random(m)) / n; a2 = np.maximum(rr, 0.02) ** 4; ct = np.sqrt((1 - u) / (1 + (a2 - 1) * u)); st = np.sqrt(np.maximum(0, 1 - ct * ct)); ph = 2 * math.pi * r.random(m); t, b = basis(nn); h = t * (st * np.cos(ph))[:, None] + b * (st * np.sin(ph))[:, None] + nn * ct[:, None]; d = v - 2 * (v * h).sum(1)[:, None] * h; d -= np.minimum((d * g).sum(1) - 0.01, 0)[:, None] * g; d = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
            q, tt = sc.hit(p + g * EPS, d); miss = q < 0; c_ = np.zeros((m, 3), np.float32); c_[miss] = look.env(d[miss]); w = np.nonzero(~miss)[0]
            if len(w): nq = sc.N[q[w]]; nq = np.where(((nq * d[w]).sum(1) > 0)[:, None], -nq, nq); cs = np.clip(nq @ look.dir.astype(np.float32), 0, 1); vis = sc.shade(p[w] + g[w] * EPS + d[w] * (tt[w][:, None] - 1e-3) + nq * EPS, np.broadcast_to(look.dir.astype(np.float32), (len(w), 3))); c_[w] = sc.alb[q[w]] * (E * (cs * vis)[:, None] + look.hor * look.power * 0.45) + (0 if sc.emi is None else sc.emi[q[w]])
            out += np.minimum(c_, 8)
        return (out / n,)
    return fork(f, len(P), 40000)[0]


@nb.njit(parallel=True, cache=True)
def smooth_map(img, P, N, ok, isl, sig_p, sig_l, steps):
    """Edge-preserving blur of a light map in the atlas: only inside one island, along equal normals and nearby points."""
    H, W, C = img.shape; a = img.copy(); b = img.copy(); K = (0.0625, 0.25, 0.375, 0.25, 0.0625)
    for s in steps:
        for y in nb.prange(H):
            for x in range(W):
                if not ok[y, x]: continue
                l0 = a[y, x, 0] + a[y, x, 1] + a[y, x, 2]; tw = 0.0; acc = np.zeros(C, np.float32)
                for j in range(5):
                    yy = y + (j - 2) * s
                    if yy < 0 or yy >= H: continue
                    for i in range(5):
                        xx = x + (i - 2) * s
                        if xx < 0 or xx >= W or not ok[yy, xx] or isl[yy, xx] != isl[y, x]: continue
                        d = N[y, x, 0] * N[yy, xx, 0] + N[y, x, 1] * N[yy, xx, 1] + N[y, x, 2] * N[yy, xx, 2]
                        if d < 0.8: continue
                        e = (P[y, x, 0] - P[yy, xx, 0]) ** 2 + (P[y, x, 1] - P[yy, xx, 1]) ** 2 + (P[y, x, 2] - P[yy, xx, 2]) ** 2; l1 = a[yy, xx, 0] + a[yy, xx, 1] + a[yy, xx, 2]; dl = (l1 - l0) / (0.5 * (l0 + l1) + 0.02); w = K[i] * K[j] * np.exp(-e / (sig_p * sig_p) - dl * dl / (sig_l * sig_l)) * (d * d) ** 8
                        for c in range(C): acc[c] += w * a[yy, xx, c]
                        tw += w
                for c in range(C): b[y, x, c] = acc[c] / tw
        a, b = b, a; sig_l = sig_l * 0.6
    return a


@nb.njit(parallel=True, cache=True)
def despeckle(img, ok, isl, k=1.15):
    """Single bright specks (a ray that met a lamp by chance) go down to the third brightest of their 24 neighbours. Used for models
    with lamps of their own. img: 3 light, corner, edge, then the directional light map."""
    H, W, C = img.shape; o = img.copy()
    for y in nb.prange(H):
        for x in range(W):
            if not ok[y, x]: continue
            l0 = img[y, x, 0] + img[y, x, 1] + img[y, x, 2]; m0 = -1.0; m1 = -1.0; m2 = -1.0
            for j in range(-2, 3):
                yy = y + j
                if yy < 0 or yy >= H: continue
                for i in range(-2, 3):
                    xx = x + i
                    if xx < 0 or xx >= W or (i == 0 and j == 0) or not ok[yy, xx] or isl[yy, xx] != isl[y, x]: continue
                    l = img[yy, xx, 0] + img[yy, xx, 1] + img[yy, xx, 2]
                    if l > m0: m2 = m1; m1 = m0; m0 = l
                    elif l > m1: m2 = m1; m1 = l
                    elif l > m2: m2 = l
            if m2 > 0 and l0 > m2 * k:
                f = m2 * k / l0
                for c in range(C):
                    if c < 3 or c > 4: o[y, x, c] = img[y, x, c] * f
    return o
