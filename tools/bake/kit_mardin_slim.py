"""Fine models, light nets. A model may be built as finely as one likes (single stones, broken edges, leaves) and is lit and painted like that; the net the game gets is a second, lighter one: every piece
loses the points whose absence the camera cannot see (about PX pixels of the screen, from the closest place it is really looked at, kit_mardin_need.py). Each point of the picture is then looked up on
the fine model, so broken edges, joints and mouldings stay in the picture although they are gone from the net. Fewer triangles, fewer scraps in the picture, sharper stone.

Three marks a material can carry (mat.only):
    fine    only in the fine model: the many leaves of a plant. In the net a simple body stands for them,
    net     that body: each of its points shows what one meets on the way into the plant (mat.out metres above the body, mat.deep below it),
    decal   lies flat on something else (engraved lines): painted on what is below. Flat parts that stand out less than the camera can tell become decals by themselves (flat()).
mat.exact: the net of this piece stays as it was built (cloth: a coarser net would cut through its folds and show the other side of them).
hook(weight) puts all this into bake.bake(); it works only while S.on.
"""
import os, subprocess, tempfile
import numpy as np
import atlas as AT, bake as BK
from kit_mardin_need import F, eyes_of, need, points

HERE = os.path.dirname(os.path.abspath(__file__)); PX = 8.0; CLOSE = 575.0; MORE = {'copper_stand': .65, 'tea_table': .5, 'carpet_rail': .8, 'terrace_8': 1.05, 'terrace_12': 1.05, 'arch_bridge_10': 1.12, 'stone_ramp': 1.12, 'garden_wall': .7, 'stair_wall': .6, 'stone_fountain': .6, 'clay_jars': 1.35, 'jar_tall': 1.3, 'jar_jug': 1.2, 'jar_wide': 1.2, 'jar_lying': 1.3, 'jar_pair': 1.2, 'lamp_string': 1.1, 'washing_cross': 1.1, 'low_domes': 1.7, 'low_terrace': 1.7, 'low_court': 1.7, 'low_loft': 1.8, 'low_harvest': 1.6, 'hanging_lamps': 1.0, 'donkey': .36}; STEPS = np.array([.003, .0045, .0065, .009, .013, .018, .025, .035, .05])


class S: on = False; m = None; keep = None; sc = None; comp = None; px = PX; lock = 0; part = .13; flat = True; dec = None; kd = None; floor = None      # what the running bake has given so far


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


def mates(m, comp, kd, near=.018):
    """Thin things have two sides (cloth, an awning, the inner side of a wall): → per triangle the one that lies turned round right behind it (-1: none), per piece the larger piece it follows (-1: none).
    Only the leading side is made lighter, the other one follows it corner by corner: they never cross."""
    from scipy.spatial import cKDTree
    C = m.V[m.tri].mean(1); n = len(C); nc = int(comp.max()) + 1; dist, J = cKDTree(C).query(C, k=min(8, n), distance_upper_bound=near); mate = np.full(n, -1); best = np.full(n, 1e9); lead = np.full(nc, -1)
    for a in range(J.shape[1]): i = np.nonzero(J[:, a] < n)[0]; j = J[i, a]; g = (comp[i] != comp[j]) & (kd[i] == kd[j]) & ((m.fn[i] * m.fn[j]).sum(1) < -.9) & (np.abs(m.area[i] - m.area[j]) < .3 * m.area[i]) & (dist[i, a] < best[i]); mate[i[g]] = j[g]; best[i[g]] = dist[i[g], a]
    i = np.nonzero(mate >= 0)[0]
    if not len(i): return mate, lead
    key, inv = np.unique(comp[i].astype(np.int64) * nc + comp[mate[i]], return_inverse=True); w = np.bincount(inv, m.area[i]); tot = np.bincount(comp, m.area, nc); cnt = np.bincount(comp, minlength=nc)
    for q in np.argsort(w):
        B, A = divmod(int(key[q]), nc)
        if w[q] > .9 * tot[B] and (cnt[A], -A) > (cnt[B], -B): lead[B] = A
    bad = (lead >= 0) & (lead[np.maximum(lead, 0)] >= 0); lead[bad] = -1; return mate, lead


def thin(m, sc, comp, ids, most=.12):
    """How thick is every piece? (a seventh of its surface is thinner than that; nothing on the other side: 1 m)"""
    nc = int(comp.max()) + 1; P, own = points(m.V[m.tri[ids]], m.area[ids], .15, 5); own = ids[own]; G = m.fn[own].astype(np.float32); P = P.astype(np.float32) + G * 1e-3; act = np.arange(len(P)); L = np.zeros(len(P), np.float32); th = np.full(len(P), 1.0); o = P.copy()
    for _ in range(8):
        p, t = sc.hit(o[act], -G[act]); t = np.where(p >= 0, t, 1e9).astype(np.float32); ok = (p >= 0) & (p < len(m.tri)) & (L[act] + t < most); act, p, t = act[ok], p[ok], t[ok]
        if not len(act): break
        L[act] += t; good = (comp[p] == comp[own[act]]) & ((m.fn[p] * G[act]).sum(1) < -.3); th[act[good]] = L[act[good]]; act = act[~good]; L[act] += 2e-4; o[act] = P[act] - G[act] * L[act][:, None]
        if not len(act): break
    w = m.area[own] / np.bincount(own, minlength=len(m.tri))[own]; c = comp[own]; o = np.lexsort((th, c)); cs = np.cumsum(w[o]); tot = np.bincount(c, w, nc); start = np.concatenate([[0], np.cumsum(tot)])[c[o]]; i = np.nonzero(cs - start >= .15 * tot[c[o]])[0]; u, f = np.unique(c[o][i], return_index=True); out = np.ones(nc); out[u] = th[o][i][f]; return out


def covered(T, fn, A, ct):
    """Faces that lie in the plane of larger ones and all inside them (doubled floors, a slab on a slab): nobody sees which of the two is drawn → bool"""
    big = np.nonzero(A > .008)[0]; out = np.zeros(len(T), bool); size = np.bincount(ct, A)[ct]; W = np.array([(.92, .04, .04), (.04, .92, .04), (.04, .04, .92), (1 / 3, 1 / 3, 1 / 3)]); d = (fn[big] * T[big, 0]).sum(1); rank = np.empty(len(T)); rank[np.lexsort((np.arange(len(T)), ct, size, np.round(np.log(np.maximum(A, 1e-9)) * 25)))] = np.arange(len(T)); B = T[big]; e = [(B[:, (k + 1) % 3] - B[:, k]) for k in range(3)]; inw = [np.cross(fn[big], x) / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12) for x in e]
    for a in range(0, len(big), 600):
        i = big[a:a + 600]; P = np.einsum('kj,njl->nkl', W, T[i]); ok = np.zeros((len(i), 4), bool); same = (fn[i] @ fn[big].T > .9995) & (np.abs((T[i, 0] @ fn[big].T) - d) < 1e-3) & (rank[big][None] > rank[i][:, None]); x, y = np.nonzero(same)
        if not len(x): continue
        for k in range(4): g = np.min([((P[x, k] - B[y, q]) * inw[q][y]).sum(1) for q in range(3)], 0) > -1e-3; ok[x[g], k] = True
        out[i[ok.all(1)]] = True
    return out


def follow(m, comp, mate, lead, seen, T, src, ct, V, ids):
    """The second sides for the net T (corners V, piece ct, looked up on src): → triangles of m they stand for, number of the net's triangle, corners (n, 3, 3), piece"""
    from scipy.spatial import cKDTree
    f = np.nonzero((lead[comp] >= 0) & (mate >= 0))[0]; f = f[lead[comp[f]] == comp[mate[f]]]; alive = np.zeros(len(lead), bool); alive[comp[f[seen[f]]]] = True; f = f[alive[comp[f]]]
    if not len(f) or not len(T): return None
    of = {}; [of.setdefault(int(a), []).append(int(j)) for a, j in zip(mate[f], f)]; move = {}; PA, PB = m.V[m.tri[mate[f]]], m.V[m.tri[f]]; near = np.linalg.norm(PA[:, :, None] - PB[:, None], axis=-1).argmin(2)
    for r, (a, j) in enumerate(zip(mate[f], f)):
        for k in range(3): move.setdefault((int(m.w[a, k]), int(comp[j])), PB[r, near[r, k]] - PA[r, k])
    g = f[seen[f]]; tree = cKDTree(np.column_stack([m.V[m.tri[g]].mean(1), comp[g] * 1000.0])); size = np.sqrt(m.area); out = []
    lone = {}; [lone.setdefault(int(comp[j]), (int(j), int(mate[j]))) for j in f]; heads = {}; [heads.setdefault(int(lead[B]), []).append(B) for B in lone]
    for t in np.nonzero(np.isin(ct, list(heads)))[0]:
        js = {int(comp[j]): j for j in of.get(int(src[t]), ())}; p = V[T[t]]; mid = p.mean(0); rad = np.linalg.norm(p - mid, axis=1).max()
        for B in heads[int(ct[t])]:
            d_, i = tree.query([*mid, B * 1000.0]); j = js.get(B, lone[B][0])
            if d_ > rad + size[g[i]] + .02: continue
            nt = np.cross(p[1] - p[0], p[2] - p[0]); nt /= np.linalg.norm(nt) + 1e-20; C = [move.get((int(ids[T[t, k]]), B)) for k in (2, 1, 0)]; C = [-nt * .003 if q is None else q - nt * max(0.0, .0025 + q @ nt) for q in C]; out.append((j, t, np.array([p[k] + q for k, q in zip((2, 1, 0), C)]), B))          # (never less than 2.5 mm behind the first side)
    return out


def nearest(m, comp, P, c):
    """The nearest point of the same piece → triangle, position"""
    from scipy.spatial import cKDTree
    t = np.nonzero(np.isin(comp, np.unique(c)))[0]; p, own = points(m.V[m.tri[t]], m.area[t], .04, 24); own = t[own]; j = cKDTree(np.column_stack([p, comp[own] * 1000.0])).query(np.column_stack([P, c * 1000.0]))[1]; return own[j], p[j]


def refill(d, m, keep):
    for q in ('tri', 'uv', 'poly', 'mat', 'rnd', 'smooth', 'area', 'fn', 'w', 'cn', 'part', 'off'):
        if hasattr(m, q): setattr(d, q, getattr(m, q)[keep])


def slim(d, m, keep, sc):
    """Changes the mesh d (the seen part of m: its triangles keep) into its light net."""
    comp = S.comp = pieces(m); kd = S.kd = kinds(m); n0 = len(d.tri); k = kd[keep] % 2 == 0; keep = keep[k]; d.keep(k); c = comp[keep]; N = np.clip(need(d) * 100, 1.0, CLOSE); e = (S.px if m.extras.get('kind') in ('roof', 'bridge', 'ramp') else S.px * 1.3) / N; nc = int(comp.max()) + 1; nm = getattr(d, 'names', None) or [m.name]; e = e * np.array([MORE.get(x, 1.0) for x in nm])[d.part if len(nm) > 1 else np.zeros(len(d.tri), int)]
    ex = np.zeros(nc, bool); ex[comp[np.array([getattr(x, 'exact', False) for x in m.mats])[m.mat]]] = True
    mate, lead = mates(m, comp, kd); lead[ex] = -1; lead[(lead >= 0) & ex[np.maximum(lead, 0)]] = -1; seen0 = np.zeros(len(m.tri), bool); seen0[keep] = True; has = np.zeros(nc, bool); has[c] = True; lead[(lead >= 0) & ~has[np.maximum(lead, 0)] & ~has] = -1; fo = lead >= 0; j = np.nonzero(seen0 & fo[comp])[0]; j = j[mate[j] >= 0]; more = np.setdiff1d(mate[j], keep)          # the second sides wait
    if fo.any():
        k = ~fo[c]; keep = np.concatenate([keep[k], more]); e = np.concatenate([e[k], np.full(len(more), .05)]); refill(d, m, keep); c = comp[keep]
    # one distance for each connected piece: what its nearest tenth allows
    o = np.lexsort((e, c)); cs = np.cumsum(d.area[o]); tot = np.bincount(c, d.area, nc); start = np.concatenate([[0], np.cumsum(tot)])[c[o]]; hit = (cs - start) >= 0.10 * tot[c[o]]; E = np.full(nc, STEPS[0]); idx = np.nonzero(hit)[0]; first = np.unique(c[o][idx], return_index=True); E[first[0]] = e[o][idx][first[1]]
    kn = np.ones(nc); np.minimum.at(kn, comp, np.array([getattr(x, 'keen', 1.0) for x in m.mats])[m.mat])
    if len(nm) > 1 and any(x.startswith('low_') for x in nm): k = np.zeros(nc, bool); k[comp] = np.array([x.startswith('low_') for x in nm])[m.part]; kn[k] = np.where(kn[k] < .45, .62, 1.0)          # (the quarter below: nobody comes nearer than six metres)
    E = E * kn          # (round things right beside the rider: a net closer to the fine model)
    E = np.minimum(E, np.maximum((.8 if len(nm) == 1 else .42) * thin(m, sc, comp, keep), .003)); E = np.minimum(E, S.part * np.sqrt(np.maximum(np.bincount(comp, m.area, nc), 1e-9)))          # small things keep their shape
    S.dec = np.zeros(len(m.tri), bool)
    if S.flat:
        seen = np.zeros(nc, bool); seen[c] = True; f = flat(m, sc, comp, np.where(seen & (kn == 1) & ~ex, E, 0.0), kd); vis = np.zeros(len(m.tri), bool); vis[keep] = True; back = uncover(m, vis, sc, comp, kd, f); S.dec = f[comp]; n1 = int(S.dec[keep].sum()); keep = np.concatenate([keep[~S.dec[keep]], back]); refill(d, m, keep); c = comp[keep]; print(f'  {m.name}: {int(f.sum())} flat pieces ({n1} triangles) are only painted, {len(back)} triangles behind them come back', flush=True)
    S.dec |= kd == 3
    if S.floor is not None: lim = S.floor(d); low = np.full(nc, 9.0); np.minimum.at(low, c, lim); E = np.minimum(E, low)
    L = np.clip(np.searchsorted(STEPS, E, 'right') - 1, 0, len(STEPS) - 1); u, inv = np.unique(d.w, return_inverse=True); W = inv.reshape(-1, 3); rep = np.zeros(len(u), np.int64); rep[W.reshape(-1)] = d.tri.reshape(-1); L[ex] = -1; lv = L[c]; use = [k for k in range(-1, len(STEPS)) if (lv == k).any()]; ERR = [*STEPS, .004]          # (-1: exact)
    # (the models of a set lie hundreds of metres apart: the simplifier counts with short numbers, so each one is brought back to the middle and done by itself, else those far out stay heavy)
    part = d.part if len(nm) > 1 else np.zeros(len(d.tri), int); V0 = d.V[rep].copy()
    if getattr(d, 'off', None) is not None: V0[W.reshape(-1)] -= np.repeat(np.asarray(d.off, float), 3, 0)
    jobs = [(p, k) for p in np.unique(part) for k in use if ((lv == k) & (part == p)).any()]; todo = [q for q in jobs if q[1] >= 0]; r = simplify(V0, [(W[(lv == k) & (part == p)], STEPS[k], S.lock) for p, k in todo]) if todo else []; r += [W[(lv == k) & (part == p)] for p, k in jobs if k < 0]; use = [k for _, k in todo] + [-1] * (len(jobs) - len(todo)); T = np.concatenate(r); err = np.concatenate([np.full(len(x), ERR[k]) for x, k in zip(r, use)]); pc = np.full(len(u), -1); pc[W.reshape(-1)] = np.repeat(c, 3); ct = pc[T[:, 0]]
    V = d.V[rep]; a, b, g = (V[T[:, k]] for k in range(3)); fn = np.cross(b - a, g - a); A = np.linalg.norm(fn, axis=1); ok = A > 1e-9; T, err, ct, A = T[ok], err[ok], ct[ok], A[ok] / 2; fn = fn[ok] / (2 * A[:, None])
    src, _ = look_up(m, comp, sc, V[T].mean(1), fn, ct, 1.6 * err + .006); lost = np.nonzero(src < 0)[0]
    if len(lost): src[lost] = nearest(m, comp, V[T[lost]].mean(1), ct[lost])[0]
    second = follow(m, comp, mate, lead, seen0, T, src, ct, V, u); T = rep[T]
    if second:
        j, t, q, B = (np.array(x) for x in zip(*second)); n = len(d.V); d.V = np.concatenate([d.V, q.reshape(-1, 3)]); an = T[t][:, ::-1].reshape(-1)
        if d.anim is not None: d.anim = np.concatenate([d.anim, d.anim[an]])
        T = np.concatenate([T, n + np.arange(len(t) * 3).reshape(-1, 3)]); A = np.concatenate([A, A[t]]); fn = np.concatenate([fn, -fn[t]]); err = np.concatenate([err, err[t]]); src = np.concatenate([src, j]); ct = np.concatenate([ct, B]); print(f'  {m.name}: {len(t)} triangles are second sides', flush=True)
    k = ~covered(d.V[T], fn, A, ct); T, err, ct, A, fn, src = T[k], err[k], ct[k], A[k], fn[k], src[k]; print(f'  {m.name}: {int((~k).sum())} triangles lay inside of others', flush=True)
    d.tri = T; d.area = A; d.fn = fn; [setattr(d, k, getattr(m, k)[src]) for k in ('poly', 'mat', 'rnd', 'smooth', 'uv')]; [setattr(d, k, getattr(m, k)[src]) for k in ('part', 'off') if getattr(m, k, None) is not None]; d.weld(); d.piece = ct; d.err = err; d.src = src
    print(f'  {m.name}: net {n0} → {len(T)} triangles (' + ', '.join(f'{ERR[k] * 1000 if k >= 0 else 0:.0f} mm {int((lv == k).sum())}→{sum(len(x) for x, q in zip(r, use) if q == k)}' for k in sorted(set(use))) + ')', flush=True); return src


def in_front(m):
    """Triangles with any real camera on their front side."""
    nm = getattr(m, 'names', None) or [m.name]; part = m.part if len(nm) > 1 else np.zeros(len(m.tri), int); C = m.V[m.tri].mean(1); out = np.zeros(len(m.tri), bool)
    for i, n in enumerate(nm):
        j = np.nonzero(part == i)[0]; E = eyes_of(n) + (np.asarray(m.off[j[0]], np.float32) if len(j) and getattr(m, 'off', None) is not None else 0.0)
        for e in E if len(j) else (): v = e - C[j]; out[j] |= ((v * m.fn[j]).sum(1) > .02) & ((v * v).sum(1) < 900)
    return out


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
        if S.on and (kinds(m) == 2).any():                                   # what shows beside the body of a plant once its leaves are gone (the mouth of a jar, a stalk)
            k = kinds(m); q = object.__new__(type(m)); q.__dict__.update(m.__dict__); q.V = np.array(m.V, float); q.V[np.unique(m.tri[k == 1])] = (0, 0, -5e3); v = np.where(k == 0, np.maximum(v, seen(m, v, scene(q, ()), parts, min_vis)), v)
        if S.on: k = kinds(m); v = np.where((k == 2) & ((m.fn[:, 2] > -.75) | in_front(m)), np.maximum(v, .6), v); S.m, S.keep, S.sc = m, np.nonzero(v > min_vis)[0], sc
        return v

    def unwrap(d, W, H, vis=None, weight=None, low=.5, **k):
        if not S.on: return lay(d, W, H, vis, weight=weight, low=low, **k)
        w0 = hook.weight(d); c = pieces(S.m)[S.keep]; nc = int(c.max()) + 1; f = np.bincount(c, (weight if weight is not None else w0) / np.maximum(w0, 1e-6) * d.area, nc) / np.maximum(np.bincount(c, d.area, nc), 1e-12); slim(d, S.m, S.keep, S.sc); w = hook.weight(d) * f[np.minimum(d.piece, nc - 1)]; return lay(d, W, H, None, weight=w, low=low, **k)
    hook.weight = weight; BK.really_seen, BK.unwrap, BK.Texels, BK.scene_of = really_seen, unwrap, Fine, lambda m, extra=(): scene(without(m), [without(q) for q in extra]) if S.on else scene(m, extra)
