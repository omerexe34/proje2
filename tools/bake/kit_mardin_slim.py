"""Fine models, light nets. A model may be built as finely as one likes (single stones, broken edges, leaves) and is lit and painted like that; the net the game gets is a second, lighter one: every piece
loses the points whose absence the camera cannot see (about PX pixels of the screen, from the closest place it is really looked at, kit_mardin_need.py). Each point of the picture is then looked up on
the fine model, so broken edges, joints and mouldings stay in the picture although they are gone from the net. Fewer triangles, fewer scraps in the picture, sharper stone.

Three marks a material can carry (mat.only):
    fine    only in the fine model: the many leaves of a plant. In the net a simple body stands for them,
    net     that body: each of its points shows what one meets on the way into the plant (mat.out metres above the body, mat.deep below it),
    decal   lies flat on something else (engraved lines): painted on what is below. Flat parts that stand out less than the camera can tell become decals by themselves (flat()).
hook(weight) puts all this into bake.bake(); it works only while S.on.
"""
import os, subprocess, tempfile
import numpy as np
import atlas as AT, bake as BK
from kit_mardin_need import F, need, points

HERE = os.path.dirname(os.path.abspath(__file__)); PX = 6.0; MORE = {'clay_jars': 1.9, 'lamp_string': 1.5, 'hanging_lamps': 1.3, 'donkey': 1.3}; STEPS = np.array([.003, .0045, .0065, .009, .013, .018, .025, .035, .05])


class S: on = False; m = None; keep = None; sc = None; comp = None; px = PX; lock = 0; part = .10; flat = True; dec = None; kd = None; floor = None      # what the running bake has given so far


def pieces(m):
    """Number of the connected piece per triangle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    w = np.unique(m.w, return_inverse=True)[1].reshape(-1, 3); n = int(w.max()) + 1; a = np.concatenate([w[:, 0], w[:, 1]]); b = np.concatenate([w[:, 1], w[:, 2]]); return connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), (n, n)), False)[1][w[:, 0]]


def simplify(P, jobs):
    """P points, jobs [(corners (n, 3), error, flags)] → [corners (k, 3)]"""
    with tempfile.TemporaryDirectory() as d:
        i, o = os.path.join(d, 'in.bin'), os.path.join(d, 'out.bin')
        with open(i, 'wb') as f:
            f.write(np.array([len(P), len(jobs)], np.uint32).tobytes() + np.asarray(P, np.float32).tobytes())
            for t, e, k in jobs: f.write(np.uint32(t.size).tobytes() + np.float32(e).tobytes() + np.uint32(k).tobytes() + np.asarray(t, np.uint32).tobytes())
        subprocess.run(['node', os.path.join(HERE, 'kit_mardin_slim.mjs'), i, o], check=True); r = np.fromfile(o, np.uint32)
    out, at = [], 0
    for _ in jobs: n = int(r[at]); out.append(r[at + 1:at + 1 + n].astype(np.int64).reshape(-1, 3)); at += 1 + n
    return out


def look_up(m, comp, sc, P, G, c, h, dec=None):
    """The point of the fine model m that belongs to points P of the light net (normals G, piece c), at most h away along the normal → triangle (-1 = none), position. dec: triangles that lie painted on others"""
    src = np.full(len(P), -1); Q = np.array(P, np.float32); G = np.asarray(G, np.float32); n = len(m.tri); act = np.arange(len(P)); gone = np.zeros(len(P), np.float32); h = np.broadcast_to(np.asarray(h, np.float32), (len(P),)).copy(); o = Q + G * h[:, None]; best = np.full(len(P), 1e9, np.float32)
    for _ in range(14):
        p, t = sc.hit(o[act], -G[act]); t = np.where(p >= 0, t, 1e9).astype(np.float32); far = gone[act] + t; ok = (p >= 0) & (p < n) & (far <= h[act] + np.minimum(h[act], .035)); act, p, t, far = act[ok], p[ok], t[ok], far[ok]
        if not len(act): break
        cs = (m.fn[p] * G[act]).sum(1); good = (comp[p] == c[act]) & (cs > 0.12) if dec is None else ((comp[p] == c[act]) & (cs > 0.12)) | (dec[p] & (cs > 0.25)); d = np.abs(far - h[act]); g = act[good]; src[g] = p[good]; Q[g] = P[g] + G[g] * (h[g] - far[good])[:, None]; r = ~good; act, t, far = act[r], t[r], far[r]; gone[act] = far + 2e-4; o[act] = o[act] - G[act] * (t + 2e-4)[:, None]
    return src, Q


def kinds(m):
    """Per triangle: 1 only in the fine model, 2 only in the net, 3 painted on what lies below."""
    return np.array([{'fine': 1, 'net': 2, 'decal': 3}.get(getattr(x, 'only', None), 0) for x in m.mats])[m.mat]


def without(m):
    """The mesh for light and shade: the bodies that stand for plants are taken far away."""
    k = kinds(m) == 2
    if not k.any(): return m
    q = object.__new__(type(m)); q.__dict__.update(m.__dict__); q.V = np.array(m.V, float); q.V[np.unique(m.tri[k])] = (0, 0, -5e3); return q


def flat(m, sc, comp, E, kd, most=.055):
    """Pieces that lie on something larger and stand out less than E (per piece): frames, bands, corner stones of walls that nobody comes close to → bool per piece"""
    nc = len(E); A = m.area * (kd == 0); ax = np.stack([np.bincount(comp, A * np.clip(m.fn @ np.array(v, float), 0, None) ** 2, nc) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1))], 1); D = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)], float)[ax.argmax(1)]; size = np.bincount(comp, A, nc)
    cand = (E > .008) & (size > 0) & (size < 6.0); out = np.zeros(nc, bool); t_ = np.nonzero(cand[comp] & (kd == 0) & ((m.fn * D[comp]).sum(1) > .5))[0]
    if not len(t_): return out
    P, own = points(m.V[m.tri[t_]], m.area[t_], .12); own = t_[own]; c = comp[own]; w = m.area[own] / np.bincount(own, minlength=len(m.tri))[own]; G = D[c].astype(np.float32); P = P.astype(np.float32) + G * 2e-3; lim = np.minimum(E[c], most)

    def deep(skip):
        o, L, act, hit = P.copy(), np.zeros(len(P)), np.arange(len(P)), np.zeros(len(P), bool)
        for _ in range(10):
            p, t = sc.hit(o[act], -G[act]); t = np.where(p >= 0, t, 1e9); ok = (p >= 0) & (p < len(m.tri)) & (L[act] + t <= lim[act] + 2e-3); act, p, t = act[ok], p[ok], t[ok]
            if not len(act): break
            L[act] += t; good = (comp[p] != c[act]) & ((m.fn[p] * G[act]).sum(1) > .5) & ~skip[comp[p]] & (kd[p] == 0); hit[act[good]] = True; r = act[~good]; L[r] += 2e-4; o[r] = P[r] - G[r] * L[r][:, None].astype(np.float32); act = r
            if not len(act): break
        return np.bincount(c, w * hit, nc) / np.maximum(np.bincount(c, w, nc), 1e-12) > .82
    out = deep(np.zeros(nc, bool)) & cand
    for _ in range(4): new = deep(out) & out; same = (new == out).all(); out = new; (same)
    return out


def uncover(m, seen, sc, comp, kd, dec, reach=.065):
    """Faces nobody saw because a part that is only painted from now on lay in front of them come back → indices"""
    hid = np.nonzero(~seen & (kd == 0) & ~dec[comp])[0]
    if not len(hid): return hid
    P, own = points(m.V[m.tri[hid]], m.area[hid], .10); own = hid[own]; G = m.fn[own].astype(np.float32); p, t = sc.hit(P.astype(np.float32) + G * 1e-3, G); ok = (p >= 0) & (p < len(m.tri)) & (t < reach); ok[ok] = dec[comp[p[ok]]] | (kd[p[ok]] == 3); return np.unique(own[ok])


def nearest(m, comp, P, c):
    """The nearest point of the same piece → triangle, position"""
    from scipy.spatial import cKDTree
    t = np.nonzero(np.isin(comp, np.unique(c)))[0]; p, own = points(m.V[m.tri[t]], m.area[t], .04, 24); own = t[own]; j = cKDTree(np.column_stack([p, comp[own] * 1000.0])).query(np.column_stack([P, c * 1000.0]))[1]; return own[j], p[j]


def refill(d, m, keep):
    for q in ('tri', 'uv', 'poly', 'mat', 'rnd', 'smooth', 'area', 'fn', 'w', 'cn', 'part', 'off'):
        if hasattr(m, q): setattr(d, q, getattr(m, q)[keep])


def slim(d, m, keep, sc):
    """Changes the mesh d (the seen part of m: its triangles keep) into its light net."""
    comp = S.comp = pieces(m); kd = S.kd = kinds(m); n0 = len(d.tri); k = kd[keep] % 2 == 0; keep = keep[k]; d.keep(k); c = comp[keep]; N = np.maximum(need(d) * 100, 1.0); e = S.px / N; nc = int(comp.max()) + 1; nm = getattr(d, 'names', None) or [m.name]; e = e * np.array([MORE.get(x, 1.0) for x in nm])[d.part if len(nm) > 1 else np.zeros(len(d.tri), int)]
    # one distance for each connected piece: what its nearest tenth allows
    o = np.lexsort((e, c)); cs = np.cumsum(d.area[o]); tot = np.bincount(c, d.area, nc); start = np.concatenate([[0], np.cumsum(tot)])[c[o]]; hit = (cs - start) >= 0.10 * tot[c[o]]; E = np.full(nc, STEPS[0]); idx = np.nonzero(hit)[0]; first = np.unique(c[o][idx], return_index=True); E[first[0]] = e[o][idx][first[1]]
    E = np.minimum(E, S.part * np.sqrt(np.maximum(np.bincount(comp, m.area, nc), 1e-9)))          # small things keep their shape
    E[np.unique(comp[kd == 2])] = STEPS[0]; S.dec = np.zeros(len(m.tri), bool)
    if S.flat:
        seen = np.zeros(nc, bool); seen[c] = True; f = flat(m, sc, comp, np.where(seen, E, 0.0), kd); vis = np.zeros(len(m.tri), bool); vis[keep] = True; back = uncover(m, vis, sc, comp, kd, f); S.dec = f[comp]; n1 = int(S.dec[keep].sum()); keep = np.concatenate([keep[~S.dec[keep]], back]); refill(d, m, keep); c = comp[keep]; print(f'  {m.name}: {int(f.sum())} flat pieces ({n1} triangles) are only painted, {len(back)} triangles behind them come back', flush=True)
    S.dec |= kd == 3
    if S.floor is not None: lim = S.floor(d); low = np.full(nc, 9.0); np.minimum.at(low, c, lim); E = np.minimum(E, low)
    L = np.clip(np.searchsorted(STEPS, E, 'right') - 1, 0, len(STEPS) - 1); u, inv = np.unique(d.w, return_inverse=True); W = inv.reshape(-1, 3); rep = np.zeros(len(u), np.int64); rep[W.reshape(-1)] = d.tri.reshape(-1); lv = L[c]; use = [k for k in range(len(STEPS)) if (lv == k).any()]
    r = simplify(d.V[rep], [(W[lv == k], STEPS[k], S.lock) for k in use]); T = np.concatenate(r); err = np.concatenate([np.full(len(x), STEPS[k]) for x, k in zip(r, use)]); pc = np.full(len(u), -1); pc[W.reshape(-1)] = np.repeat(c, 3); ct = pc[T[:, 0]]
    V = d.V[rep]; a, b, g = (V[T[:, k]] for k in range(3)); fn = np.cross(b - a, g - a); A = np.linalg.norm(fn, axis=1); ok = A > 1e-9; T, err, ct, A = T[ok], err[ok], ct[ok], A[ok] / 2; fn = fn[ok] / (2 * A[:, None])
    src, _ = look_up(m, comp, sc, V[T].mean(1), fn, ct, 1.6 * err + .006); lost = np.nonzero(src < 0)[0]
    if len(lost): src[lost] = nearest(m, comp, V[T[lost]].mean(1), ct[lost])[0]
    d.tri = rep[T]; d.area = A; d.fn = fn; [setattr(d, k, getattr(m, k)[src]) for k in ('poly', 'mat', 'rnd', 'smooth', 'uv')]; [setattr(d, k, getattr(m, k)[src]) for k in ('part', 'off') if getattr(m, k, None) is not None]; d.weld(); d.piece = ct; d.err = err; d.src = src
    print(f'  {m.name}: net {n0} → {len(T)} triangles (' + ', '.join(f'{STEPS[k] * 1000:.0f} mm {int((lv == k).sum())}→{len(x)}' for x, k in zip(r, use)) + ')', flush=True); return src


def look_in(m, sc, P, G, out, deep, kd):
    """What one meets on the way into a plant: the first leaf from `out` above to `deep` below the points P of its body → triangle, position, turned (its back is seen)"""
    n = len(m.tri); src = np.full(len(P), -1); Q = np.array(P, np.float32); G = np.asarray(G, np.float32); act = np.arange(len(P)); L = np.zeros(len(P), np.float32); o = Q + G * out[:, None].astype(np.float32); o0 = o.copy(); turn = np.zeros(len(P), bool)
    for _ in range(20):
        p, t = sc.hit(o[act], -G[act]); t = np.where(p >= 0, t, 1e9).astype(np.float32); ok = (p >= 0) & (p < n) & (L[act] + t <= (out + deep)[act]); act, p, t = act[ok], p[ok], t[ok]
        if not len(act): break
        L[act] += t; good = kd[p] == 1; g = act[good]; src[g] = p[good]; Q[g] = o0[g] - G[g] * L[g][:, None]; turn[g] = (m.fn[p[good]] * G[g]).sum(1) < 0; act = act[~good]; L[act] += 3e-4; o[act] = o0[act] - G[act] * L[act][:, None]
        if not len(act): break
    l = np.nonzero(src < 0)[0]
    if len(l):
        from scipy.spatial import cKDTree
        f = np.nonzero(kd == 1)[0]; pp, own = points(m.V[m.tri[f]], m.area[f], .03); own = f[own]; j = cKDTree(pp).query(P[l])[1]; src[l] = own[j]; Q[l] = pp[j]; turn[l] = (m.fn[src[l]] * G[l]).sum(1) < 0
    return src, Q, turn


class Fine(AT.Texels):
    """Texels of the light net, each one moved to the place of the fine model it stands for."""
    def __init__(s, d, reach=1.05):
        super().__init__(d, reach)
        if not S.on: return
        m, comp = S.m, S.comp; c = d.piece[s.t]; q = np.clip(s.b, 2e-3, 1); s.P = np.einsum('ij,ijk->ik', q / q.sum(1, keepdims=True), d.V[d.tri[s.t]]).astype(np.float32); h = 1.6 * d.err[s.t] + .006; dec = S.dec if S.dec.any() else None; h1 = h if dec is None else np.maximum(h, .062); body = np.array([getattr(x, 'only', None) == 'net' for x in d.mats])[d.mat][s.t]; w = np.nonzero(~body)[0]; src = np.full(len(s.P), -1); Q = s.P.copy(); src[w], Q[w] = look_up(m, comp, S.sc, s.P[w], s.NG[w], c[w], h1[w], dec); l = np.nonzero((src < 0) & ~body)[0]
        if len(l): src[l], Q[l] = look_up(m, comp, S.sc, s.P[l], s.NG[l], c[l], 3 * h[l])
        turn = np.zeros(len(src), bool); w = np.nonzero(body)[0]
        if len(w): out, deep = (np.array([getattr(x, k, 0.0) for x in d.mats], np.float32)[d.mat][s.t[w]] for k in ('out', 'deep')); src[w], Q[w], turn[w] = look_in(m, S.sc, s.P[w], s.NG[w], out, deep, S.kd)
        l = np.nonzero(src < 0)[0]; s.lost = len(l) / max(len(src), 1)
        if len(l): src[l], Q[l] = nearest(m, comp, s.P[l], c[l])
        T = m.V[m.tri[src]]; e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; a11, a12, a22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1); D = np.maximum(a11 * a22 - a12 * a12, 1e-18)
        def solve(v): b1, b2 = (v * e1).sum(1), (v * e2).sum(1); return (a22 * b1 - a12 * b2) / D, (a11 * b2 - a12 * b1) / D
        x, y = solve(Q - T[:, 0]); x = np.clip(x, 0, 1); y = np.clip(y, 0, 1 - x); b = np.column_stack([1 - x - y, x, y]); s.P = np.einsum('ij,ijk->ik', b, T).astype(np.float32); s.N = np.einsum('ij,ijk->ik', b, m.cn[src]).astype(np.float32); s.N /= np.linalg.norm(s.N, axis=1, keepdims=True) + 1e-20; s.NG = m.fn[src].astype(np.float32); s.N[turn] *= -1; s.NG[turn] *= -1; s.rnd = m.rnd[src].astype(np.float32); s.mat = m.mat[src]
        U = m.uv[src]; s.uv = np.einsum('ij,ijk->ik', b, U).astype(np.float32); g1, g2 = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
        for a, p in (('dux', s.dPx), ('duy', s.dPy)): x, y = solve(p); setattr(s, a, np.clip(x[:, None] * g1 + y[:, None] * g2, -2, 2).astype(np.float32))
        print(f'  {m.name}: {len(src)} points of the picture looked up on {len(m.tri)} triangles, {100 * s.lost:.2f} % without a partner', flush=True)


def hook(weight):
    """Puts itself into bake.bake(); works only while S.on."""
    seen, lay, scene = BK.really_seen, BK.unwrap, BK.scene_of

    def really_seen(m, vis, sc, parts, min_vis):
        v = seen(m, vis, sc, parts, min_vis)
        if S.on: k = kinds(m); v = np.where((k == 2) & (m.fn[:, 2] > -.75), np.maximum(v, .6), v); S.m, S.keep, S.sc = m, np.nonzero(v > min_vis)[0], sc
        return v

    def unwrap(d, W, H, vis=None, weight=None, low=.5, **k):
        if not S.on: return lay(d, W, H, vis, weight=weight, low=low, **k)
        w0 = hook.weight(d); c = pieces(S.m)[S.keep]; nc = int(c.max()) + 1; f = np.bincount(c, (weight if weight is not None else w0) / np.maximum(w0, 1e-6) * d.area, nc) / np.maximum(np.bincount(c, d.area, nc), 1e-12); slim(d, S.m, S.keep, S.sc); w = hook.weight(d) * f[np.minimum(d.piece, nc - 1)]; return lay(d, W, H, None, weight=w, low=low, **k)
    hook.weight = weight; BK.really_seen, BK.unwrap, BK.Texels, BK.scene_of = really_seen, unwrap, Fine, lambda m, extra=(): scene(without(m), [without(q) for q in extra]) if S.on else scene(m, extra)
