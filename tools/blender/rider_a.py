#!/usr/bin/env python
"""Rider generator: Kaan, Defne, Baran and Deniz. Writes assets/models/rider_<name>.glb.

    PY=python3      # 3.13 with tools/bake/requirements.txt
    $PY tools/blender/rider_a.py kaan                    # everything, about 5 minutes on two threads
    $PY tools/blender/rider_a.py defne body export       # only some stages, the rest comes from the cache
    PARTS=gloves $PY tools/blender/rider_a.py kaan gloves swap      # new gloves in the finished file, nothing else changes
    PARTS=top,trousers $PY tools/blender/rider_a.py kaan cut trousers top bake_top bake_trousers swap      # the same for the clothes

Stages of Kaan: cut trousers top bake_top bake_trousers gloves shoes neck export.
Stages of the others (rider_a_cast.py: who they are, hair, base layers, pads; rider_a_race.py: race jerseys, race trousers and shoes; rider_a_kit2.py: Baran's shirt and trousers):
cut trousers top bake_top bake_trousers gloves shoes headgear body [pads] export. The files hold no helmet, goggles or face: the game takes them from
assets/models/gear_head.glb (src/render/headgear.js). `headgear` only fetches the helmet that shades beard, braid and collar while they are baked.
After `export` or `swap` always run tools/blender/rider_a_round.py <name> (one second, needs no cache): it makes the neck opening round and marks the collar for the game.
Cache: $RIDER_A_CACHE, else <tmp>/rider_a_cache. Everything is seeded; the same code gives the same file.

How it works: skeleton and build (rider_a_spec) → body as a signed distance field (rider_a_body) → garment patterns as quad
scaffolds wrapped round it (rider_a_garment) → cloth simulation in a middle riding stance (rider_a_cloth, rider_a_dress)
→ back to the rest pose with the inverse skinning (rider_a_skin) → least-squares low-poly, UVs and analytic baking (rider_a_bake)
with printed and sewn detail (rider_a_kit, rider_a_art). Shoes and hands are distance fields too (rider_a_shoe, rider_a_hand);
rider_a_glove lays the moulded guards over the hand. rider_a_glb writes the file. Another character = another `Rider` in rider_a_spec.
"""
import os, sys, time, pickle, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
from rider_a_spec import *
from rider_a_sdf import *
from rider_a_body import Body, fold
from rider_a_skin import *
from rider_a_mesh import Fine, quad_normals, top4
import rider_a_bake as BK
from rider_a_cast import CAST

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); WHO = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in CAST else 'kaan'; OUT = os.path.join(os.environ.get('RIDER_A_OUT') or os.path.join(ROOT, 'assets', 'models'), f'rider_{WHO}.glb')
CACHE = os.path.join(os.environ.get('RIDER_A_CACHE', os.path.join(tempfile.gettempdir(), 'rider_a_cache'))); T0 = time.time(); R_ = CAST[WHO]
import rider_a_pants as PN; R_.bottom.update(PN.SPEC[WHO])          # trousers: rings and their spacing
def log(*a): print(f'{time.time() - T0:6.1f}s', *a, flush=True)
def put(k, v): os.makedirs(CACHE, exist_ok=True); pickle.dump(v, open(os.path.join(CACHE, f'{R_.name}_{k}.pkl'), 'wb'), 4); return v
def get(k): return pickle.load(open(os.path.join(CACHE, f'{R_.name}_{k}.pkl'), 'rb'))
def base(): J, E, F = joints(R_); return J, E, F, Body(R_, J, F)


# ---- clothes ----------------------------------------------------------------------------------------------------------------
def cut():
    from rider_a_garment import Top, Trousers, weights_trousers
    J, E, F, b = base(); tr = Trousers(b, R_.bottom); log('trousers', len(tr.m.Q), 'quads'); tp = Top(b, R_.top); log('top', len(tp.m.Q), 'quads'); Wt = weights_trousers(tr)
    import rider_a_top as TP
    put('cut', (tr, tp, Wt, TP.weights(tp)))


def W_first(tr):
    from rider_a_garment import weights_trousers
    return weights_trousers(tr)


def trousers():
    import rider_a_dress as DR
    J, E, F, b = base(); tr, tp, Wt, Wj = get('cut'); Wt = W_first(tr); M, bp = DR.stance(R_, J, F); D = DR.trousers(b, bp, tr, Wt, M, log)
    if not R_.bottom.get('cuff'): log('free hem: sharpest turn before, after (degrees), largest move (mm)', PN.even_hem(D))
    import rider_a_seat as SE; D.x0 = D.x.copy()
    Wt = SE.shape(R_, b, J, F, D, W_first(tr), bp, log); put('cut', (tr, tp, Wt, Wj)); put('trousers', D)


def top():
    import rider_a_top as TP
    J, E, F, b = base(); tr, tp, Wt, Wj = get('cut'); T = get('trousers')
    if R_.top.get('hold'): T.x, Wt = T.x0, W_first(tr)          # a wide shirt falls over the trousers as they were before their seat was modelled: over the seat its front ran down the chest; the tail is laid on the seat afterwards
    put('top', TP.drape(R_, b, F, tp, Wj, T, Wt, log))


def recut():
    """A new cut of the top alone; the trousers in the cache stay as they are."""
    from rider_a_garment import Top
    import rider_a_top as TP
    J, E, F, b = base(); tr, tp, Wt, Wj = get('cut'); tp = Top(b, R_.top); log('top', len(tp.m.Q), 'quads'); put('cut', (tr, tp, Wt, TP.weights(tp)))


def fine_rest(which):
    """High-poly garment, back in the rest pose: Drape, positions, normals."""
    import rider_a_dress as DR
    J = joints(R_)[0]; tr, tp, Wt, Wj = get('cut'); D = get(which); W = Wt if which == 'trousers' else Wj; X = unlbs(D.x, D.f.B @ W, fk(J, D.stance))
    if R_.top.get('race'):                          # race clothes: the simulation gives the fall, the folds are modelled on it (a slim cut has no spare cloth to make its own)
        on = step(0, 1, smooth_f(D.f, (D.f.C @ (np.nan_to_num(D.m.key('kind')) != (1 if which == 'top' else 9)).astype(float)), 6)); E_ = D.f.Q; k = R_.top.get('pleat', 1.0) if which == 'top' else R_.bottom.get('pleat', 1.0); X = X + quad_normals(np.stack([smooth_f(D.f, X[:, a], 14) for a in range(3)], 1), E_) * (on * k * loose_folds(which, D))[:, None]
    if which == 'trousers': X = calm_under(D, W, X)
    if which == 'top' and folding(): on = (D.f.C @ (np.nan_to_num(D.m.key('kind')) == 1).astype(float))[:, None]; Y = np.stack([smooth_f(D.f, X[:, k], 60) for k in range(3)], 1); X = X + (Y - X) * on; X = X + quad_normals(X, D.f.Q) * on * folds(D)[:, None]
    return D, W, X, quad_normals(X, D.f.Q)


def ring_mean(Q, n):
    """Mean over the neighbours on a net of quads."""
    E = np.concatenate([Q[:, [k, (k + 1) % 4]] for k in range(4)]); g = np.maximum(np.bincount(E.ravel(), minlength=n), 1); return lambda v: (np.bincount(E[:, 0], v[E[:, 1]], n) + np.bincount(E[:, 1], v[E[:, 0]], n)) / g if v.ndim == 1 else np.stack([(np.bincount(E[:, 0], v[E[:, 1], a], n) + np.bincount(E[:, 1], v[E[:, 0], a], n)) / g for a in range(v.shape[1])], 1)


def calm_under(D, W, X):
    """Trousers under the top and in the lap: between belly and thighs the simulated cloth lies in hard folds over each other, like crumpled paper. In the riding stance it becomes one soft sheet there."""
    import rider_a_dress as DR
    J, E, F, b = base(); tp = get('cut')[1]; m = D.m; M = fk(J, D.stance); V0 = D.coarse(X); hs = DR.hem_height(V0, get('part_top')['low'][0][:len(tp.m.V)], tp.hemloop); P = m.V; z = (P[:, 2] - b.h[2]) / b.s; mean = ring_mean(m.Q, len(P)); wt = step(-.030, .004, hs) * step(.17, .11, hs); free = 1 - getattr(D, 'seat', 0 * z); wt = wt * free; wl = free * step(-.030, .015, P[:, 0] / b.s) * step(.10, .04, z) * np.maximum(step(-.250, -.170, z) * step(.17, .13, np.abs(P[:, 1]) / b.s), step(-.130, -.085, z)); x = x0 = lbs(V0, W, M)
    for w, n_ in ((wt, 160), (np.maximum(wl, wt), 26)):
        for _ in range(2): w = .5 * w + .5 * mean(w)
        for _ in range(n_): x = x + (mean(x) - x) * (.5 * w)[:, None]
    q = np.clip(D.f.C @ np.maximum(wt, wl), 0, 1)[:, None]; log('trousers under the top and in the lap: smoothed by up to mm', round(float(np.linalg.norm(x - x0, axis=1).max()) * 1000, 1)); return X * (1 - q) + (D.f.C @ unlbs(x, W, M)) * q


def loose_folds(which, D):
    import rider_a_dress as DR
    if which == 'trousers': return smooth_f(D.f, PN.leg_folds(base()[3], D.f.C @ D.m.V, seed=R_.seed), 3)
    return smooth_f(D.f, (DR.body_tension if which == 'top' else DR.leg_tension)(base()[3], D.f.C @ D.m.V, seed=R_.seed), 5)


def folds(D):
    import rider_a_dress as DR
    return smooth_f(D.f, (DR.arm_folds if not R_.top.get('race') else DR.arm_race if R_.top['sleeve'] > .9 else DR.sleeve_tension)(base()[3], D.f.C @ D.m.V, folding()), 4)


def folding(): return R_.top.get('folds', R_.top.get('slack'))          # strength of the modelled folds on the sleeves, None = none


def unit(a): return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-20)
def tri(Q): return np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def lips(V, N, Q, loops, t=.0022, depth=(.012,) * 9):
    """Folded edges: a rim and a strip inside the garment along each border loop. Returns extra vertices, their source vertex, quads and the row of each vertex."""
    nb = {}; [nb.setdefault(a, set()).update((b, d)) for q in Q for a, b, d in ((q[0], q[1], q[3]), (q[1], q[2], q[0]), (q[2], q[3], q[1]), (q[3], q[0], q[2]))]; dirs = {(q[i], q[(i + 1) % 4]) for q in Q for i in range(4)}; X, src, F, row = [], [], [], []
    for L, dp in zip(loops, depth):
        L = list(map(int, L)); s = set(L); n = len(L); k0 = len(V) + len(X); L = L if (L[0], L[1]) in dirs else L[::-1]
        for r in (1, 2):
            for v in L:
                back = np.mean([V[w] - V[v] for w in nb[v] if w not in s] or [np.zeros(3)], 0); back = back / (np.linalg.norm(back) + 1e-9); X.append(V[v] - N[v] * t * (1 if r == 1 else 1.5 if dp < .02 else 3.5) + back * (-.0004 if r == 1 else dp)); src.append(v); row.append(r)
        for i in range(n): j = (i + 1) % n; F += [(L[j], L[i], k0 + i, k0 + j), (k0 + j, k0 + i, k0 + n + i, k0 + n + j)]
    return np.array(X), np.array(src), np.array(F), np.array(row)


def corners(m, part, keys):
    """Row / column numbers of the template at the four corners of every quad, unwrapped across the closing column."""
    K = [m.key(k) for k in keys]; Q = m.Q; out = np.zeros((len(Q), 4, 2)); leg = np.char.startswith(m.part.astype(str), part); i, j, k, a, kind = (m.key(q) for q in ('i', 'j', 'k', 'a', 'kind')); r = np.where(leg[:, None], np.nan_to_num(k[Q]), i[Q]); c = np.where(leg[:, None], a[Q], j[Q]); return leg, r, c


def cloth_part(which, loops, seams, size, design, mat, cover=None):
    """Low-poly, UVs, textures and skin of one simulated garment."""
    from rider_a_kit import Ctx
    J, E, F, b = base(); D, W, X, Nf = fine_rest(which); m = D.m; f = D.f; n = len(m.V); crisp = R_.top.get('crisp') if which == 'top' else None; slv = np.nan_to_num(m.key('kind')) == 1; V = D.coarse(X, smooth=np.where(slv, crisp, 6.0)) if crisp else D.coarse(X); log(which, 'fit', round(float(np.abs(f.B @ V - X).mean()) * 1000, 2), 'mm mean')
    gone = np.zeros(len(m.Q), bool)
    if cover: V, gone = cover(V, W, b, J); np.nan_to_num(V, copy=False); log(which, 'hidden quads dropped', int(gone.sum()))
    N0 = quad_normals(V, m.Q); dp = (.012, .012, *[R_.top.get('inside', .012)] * 2) if which == 'top' else (.012,) * 9; LX, src, LQ, row = lips(V, N0, m.Q, loops, depth=dp); Va = np.vstack([V, LX]); Wa = np.vstack([W, W[src]]); T, qi, ci = m.tris(V); TL = tri(LQ); Na = vnormals(Va, np.vstack([T, TL])); g_ = ~gone[qi]; T, qi, ci = T[g_], qi[g_], ci[g_]; Ta = np.vstack([T, TL])
    # UVs are laid out on the smooth cut, not on the wrinkled result
    V0 = np.vstack([m.V, lips(m.V, quad_normals(m.V, m.Q), m.Q, loops, depth=dp)[0]]); cutq = []; k = n
    for L in loops: c = len(L); cutq += [(L[i], L[(i + 1) % c]) for i in range(c)] + [(k, k + c)]; q = LQ[(LQ == k).any(1)]; cutq += [(k, v) for v in np.unique(q) if v in set(map(int, L)) and any((k in e and v in e) for e in [set((x[i], x[(i + 1) % 4])) for x in q for i in range(4)])][:1]; k += 2 * c
    Fq = np.vstack([m.Q[~gone], LQ]); sc = np.ones(len(Fq)); ng = len(Fq) - len(LQ); sc[ng:] = .45; uvq = BK.unwrap(V0, Fq, np.array(list(seams) + cutq), size, margin=6, scale=sc); log(which, 'unwrapped', len(np.unique(BK.islands(Fq, uvq))), 'charts')
    new = np.cumsum(~gone) - 1; uvc = np.concatenate([uvq[new[qi][:, None], ci], np.concatenate([uvq[ng:][:, [0, 1, 2]], uvq[ng:][:, [0, 2, 3]]])]); at = BK.Atlas(size, Va, Ta, Na, uvc); log(which, 'atlas', len(at.t), 'texels', round(at.px * 1000, 2), 'mm')
    ql = at.t < len(T); q = np.zeros(len(at.t), int); q[ql] = qi[at.t[ql]]; cs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float); st = np.zeros((len(at.t), 2)); st[ql] = np.einsum('nk,nkj->nj', at.b[ql], cs[ci[at.t[ql]]])
    P0 = f.sample(f.C @ m.V, q, st[:, 0], st[:, 1]); leg, r, c = rows(m); ww = np.stack([(1 - st[:, 0]) * (1 - st[:, 1]), st[:, 0] * (1 - st[:, 1]), st[:, 0] * st[:, 1], (1 - st[:, 0]) * st[:, 1]], 1)
    part = m.part[q].astype(object); part[~ql] = 'lip'; ctx = Ctx(b, at, P0, part.astype(str), (ww * r[q]).sum(1), (ww * c[q]).sum(1), R_.name, R_.number); L, h, rough = design(ctx); log(which, 'design')
    lp = ~ql; Ns = Nf.copy()
    if which == 'top': sm = lambda n_: unit(np.stack([smooth_f(f, Ns[:, k], n_) for k in range(3)], 1)); fs = f.C @ slv.astype(float); Ns = unit(sm(14) * (1 - fs[:, None]) + sm(3) * fs[:, None]) if crisp and not R_.top.get('race') else sm(4 if R_.top.get('race') else 14)          # sharp creases of the simulation would glint like scratches
    nh = at.N.copy(); nh[ql] = BK.unit(f.sample(Ns, q[ql], st[ql, 0], st[ql, 1])); h = np.where(lp, 0, h); dn = R_.relief * (nh - at.N)
    if which == 'top': tl = np.linalg.norm(dn, axis=1, keepdims=True) + 1e-9; mx = .62 if R_.top.get('race') else .36 + (.34 * (leg[q] if crisp else 0))[:, None] if crisp else .36; dn = dn * mx * np.tanh(tl / mx) / tl
    nh = at.bump(BK.unit(at.N + dn), h)
    # occlusion from the simulated surfaces, per fine vertex
    O = [fine_rest(k)[2:3] + (get(k).f.Q,) for k in (('trousers', 'top') if which == 'trousers' else ('top',))]; vs, ts, off = [], [], 0          # the trousers' folds may reach through the top, so they do not shade it
    for x_, q_ in O: vs.append(x_); ts.append(tri(q_) + off); off += len(x_)
    import rider_a_native as NV
    if which == 'trousers': ft = get('fine_top'); M = fk(J, D.stance); x0 = lbs(X, f.B @ W, M); bvh = NV.BVH(np.vstack([x0, lbs(ft['X'], ft['W'], M)]), np.vstack([tri(f.Q), tri(ft['Q']) + len(x0)])); aof = bvh.ao(x0, quad_normals(x0, f.Q), 40, .09, .0015)          # riding, under the finished top: at rest the tail left a stain on both hips
    else: bvh = NV.BVH(np.vstack(vs), np.vstack(ts)); aof = bvh.ao(X, Nf, 40, .09, .0015)
    aof = smooth_f(f, aof, 2 if which == 'top' else 14)
    if R_.top.get('race'): hf = loose_folds(which, D) * (R_.top if which == 'top' else R_.bottom).get('pleat', 1.0); aof = aof * (1 - .36 * (1 - fs if which == 'top' else 1) * np.clip((smooth_f(f, hf, 40) - hf) / .0040, 0, 1))
    if crisp: hf = folds(D); aof = aof * (1 - .55 * fs * np.clip((smooth_f(f, hf, 40) - hf) / .0040, 0, 1))                              # dirt and shade in the valleys of the sleeve
    log(which, 'occlusion', round(float(aof.mean()), 2)); ao = np.where(ql, f.sample(aof, q, st[:, 0], st[:, 1]), .55); groove = np.clip(1 + (h - np.maximum(h, 0)) / .0009, .55, 1)
    fr = lp & (at.corner(np.concatenate([np.zeros(n), row])[Ta]) > 1.05); ao = np.where(fr, .35, ao); mk = L.mask(); mk[lp] = design(None) if False else mk[lp]
    if lp.any(): mk[lp] = [0, 0, 0] if which == 'top' and R_.top.get('inside') else [1, 0, 0]          # inside of the cloth: dark, or the main colour in its own shade
    img = dict(mask=at.texture(mk), normal=at.normal_texture(nh), orm=at.texture(np.stack([ao * groove, rough, 0 * ao], 1), size // 2))
    cv = np.concatenate([aof[:n], np.where(row == 1, .75, .35) * 1.0]); loose = looseness(b, V, which); col = np.stack([(.36 + .64 * np.clip(cv, 0, 1) ** 1.7) if which == 'top' else .55 + .45 * np.clip(cv, 0, 1) ** 1.5] * 3 + [np.concatenate([loose, loose[src]])], 1)
    vi, uv, Ti = BK.split(Va, Ta, uvc); Jn, Wn = top4(Wa); put('part_' + which, dict(name=mat, prims=[dict(V=Va[vi], N=Na[vi], T=Ti, UV=uv, COL=col[vi], J=Jn[vi], W=Wn[vi], mat=mat)], uvq=uvq, gone=gone, Va=Va, Na=Na, cola=col, img=img, low=(Va, Wa, np.vstack([m.Q, LQ])))); log(which, 'done', len(Ti), 'triangles', len(vi), 'vertices')


def rows(m):
    """Template row / column at the corners of every quad (limb rings unwrapped across the closing column)."""
    Q = m.Q; i, j, k, a = (m.key(q) for q in 'ijka'); limb = np.char.startswith(m.part.astype(str), 'sleeve') | np.char.startswith(m.part.astype(str), 'leg'); r = np.where(limb[:, None], np.nan_to_num(k[Q]), np.nan_to_num(i[Q])); c = np.where(limb[:, None], a[Q], np.nan_to_num(j[Q])); na = np.nanmax(a) + 1
    first = np.isnan(c); 
    if first.any():                                                                             # the ring on the seam of the torso carries no column number: take it from the opposite corner
        for x, y in ((0, 3), (1, 2), (2, 1), (3, 0), (0, 1), (1, 0), (2, 3), (3, 2)): g = np.isnan(c[:, x]) & ~np.isnan(c[:, y]); c[g, x] = c[g, y] if (x + y) == 3 or True else 0
    span = limb & (np.nanmax(c, 1) - np.nanmin(c, 1) > na / 2); c[span] = np.where(c[span] < na / 2, c[span] + na, c[span]); return limb, r, np.nan_to_num(c)


def smooth_f(f, a, it=1):
    E = np.concatenate([f.Q[:, [i, (i + 1) % 4]] for i in range(4)]); n = len(a)
    for _ in range(it): a = .5 * a + .5 * (np.bincount(E[:, 0], a[E[:, 1]], n) + np.bincount(E[:, 1], a[E[:, 0]], n)) / np.maximum(np.bincount(E.ravel(), minlength=n), 1)
    return a


def looseness(b, V, which):
    d = ev(b.full, V); return np.clip((d - .006) / .022, 0, 1) * .9


def bake_top():
    import rider_a_top as TP
    TP.bake(sys.modules[__name__], draft='--draft' in sys.argv)


def bake_top_1():
    import rider_a_kit as K
    tr, tp, Wt, Wj = get('cut'); m = tp.m; C, A = tp.SIDE, tp.A; i0, i1, tt = tp.rows; T = tp.T; mir = m.mir; S = []
    side = [T[i, C] for i in range(0, i0 + 1)] ; S += list(zip(side[:-1], side[1:])); sh = [T[i, C] for i in range(i1, tt + 1)]; S += list(zip(sh[:-1], sh[1:])); ah = tp.armhole; S += [(ah[i], ah[(i + 1) % len(ah)]) for i in range(len(ah))]
    kk, a = m.key('k'), m.key('a'); js = under(tp); col = {(int(k_), int(a_)): v for v, (k_, a_, sd) in enumerate(zip(np.nan_to_num(kk, nan=-1), np.nan_to_num(a, nan=-1), m.side)) if k_ > 0 and sd >= 0}; line = [ah[js]] + [col[k_, js] for k_ in range(1, int(np.nanmax(kk)) + 1)]; S += list(zip(line[:-1], line[1:])); S += [(mir[p], mir[q]) for p, q in S]
    nk = list(tp.neckseam); S += [(nk[i], nk[(i + 1) % len(nk)]) for i in range(len(nk))]; cb = [T[i, tp.NH] for i in range(tt, tt + tp.NC + 1)]; S += list(zip(cb[:-1], cb[1:]))
    def design(c): c.b_cuff = R_.top['cuff'] * c.s; c.jseam = js; c.itop = tt; c.hemstep = float(np.linalg.norm(m.V[T[1, 0]] - m.V[T[0, 0]]) + np.linalg.norm(m.V[T[1, tp.NH]] - m.V[T[0, tp.NH]])) / 2 / c.s; return design_of(R_.top['kind'])(c)
    loops = [tp.hemloop, tp.neckloop, tp.cuffloop, mir[tp.cuffloop]]; cloth_part('top', loops, S, R_.tex, design, 'PAINT_Jersey'); layers('part_top', tp, R_.top)
    if R_.top.get('race'): lining(tp)


def lining(tp):
    """Closes the jersey from inside: a dark cone from the inner edge of the hem up into the pelvis. Whoever looks into the shirt (superman from behind, tail in the air) sees dark cloth and never the street behind it."""
    p = get('part_top'); q = p['prims'][0]; n = len(tp.m.V); c = len(tp.hemloop); i = np.arange(n + c, n + 2 * c); X = p['Va'][i]; W = p['low'][1][i]; J = joints(R_)[0]; tip = J['hips'] + V(-.01, 0, .035); X = np.vstack([X, tip]); w = np.zeros((1, W.shape[1])); w[0, BONES.index('hips')] = 1; W = np.vstack([W, w]); a = np.arange(c); T = np.stack([a, (a + 1) % c, np.full(c, c)], 1)
    N = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); T = T if N[:, 2].mean() < 0 else T[:, ::-1]; N = vnormals(X, T); from_ = int(np.argmin(np.linalg.norm(q['V'] - X[0], axis=1))); jn, wn = top4(W); m = len(X); b0 = len(q['V']); col = np.tile(q['COL'][from_] * [.6, .6, .6, 0], (m, 1))
    q.update(V=np.vstack([q['V'], X]), N=np.vstack([q['N'], N]), T=np.vstack([q['T'], T + b0]), UV=np.vstack([q['UV'], np.tile(q['UV'][from_], (m, 1))]), COL=np.vstack([q['COL'], col]), J=np.vstack([q['J'], jn]), W=np.vstack([q['W'], wn])); put('part_top', p); log('top lining', c)


def design_of(kind):
    import rider_a_race as RC, rider_a_kit2 as K2
    return getattr(RC, kind, None) or getattr(K2, kind)


def layers(part, g, o):
    """Rolled cuffs and a turned-down collar: rows of the garment itself, laid over it once more a little further out. They share its texture, weights and draw call."""
    p = get(part); p['lossy'] = o.get('lossy', False); m = g.m; n = len(m.V); q = p['prims'][0]; live = np.where(~p['gone'])[0]; Q = m.Q[live]; i, k, j, kind = (m.key(a) for a in ('i', 'k', 'j', 'kind')); todo = []
    if o.get('roll'): K = int(np.nanmax(k)); r = o['roll']; todo.append((np.nan_to_num(k, nan=-1) - (K - len(r) + 1), np.array(r), np.zeros(len(r)), None))
    if o.get('flap'): t = g.rows[2]; r = o['flap']; todo.append((np.where((kind == 0) | (kind == 3), np.nan_to_num(i, nan=-1), -1) - (t - len(r) + 2), np.array(r), np.array(o['flap_up']), np.nan_to_num(j) < 2))
    for row, off, up, skip in todo:
        row = row.astype(int); on = (row[Q] >= 0).all(1) & (row[Q] < len(off)).all(1)
        if skip is not None: on &= ~skip[Q].any(1)
        S = Q[on]; u, F = np.unique(S, return_inverse=True); F = F.reshape(S.shape); r = row[u]; X = p['Va'][u] + p['Na'][u] * (off[r] * R_.height / 1.8)[:, None]; X[:, 2] += up[r]; T = tri(F); uv = p['uvq'][:len(live)][on]; uvc = np.concatenate([uv[:, [0, 1, 2]], uv[:, [0, 2, 3]]]); N = vnormals(X, T); vi, UV, Ti = BK.split(X, T, uvc); c = p['cola'][u].copy(); c[:, :3] *= np.where((r == 0) & (off[0] < .003), .55, 1)[:, None]
        w = p['low'][1][u]; jn, wn = top4(w); b0 = len(q['V']); q.update(V=np.vstack([q['V'], X[vi]]), N=np.vstack([q['N'], N[vi]]), T=np.vstack([q['T'], Ti + b0]), UV=np.vstack([q['UV'], UV]), COL=np.vstack([q['COL'], c[vi]]), J=np.vstack([q['J'], jn[vi]]), W=np.vstack([q['W'], wn[vi]])); log(part, 'extra layer', len(Ti))
    put(part, p)


def under(tp):
    """Column of the sleeve seam: the one facing the body."""
    a = tp.m.key('a'); k = tp.m.key('k'); s = tp.m.side; v = np.where((k == min(14, int(np.nanmax(k)) - 3)) & (s >= 0))[0]; X = tp.m.V[v]; c = X.mean(0); d = (X - c) @ V(0, -.75, -.66); return int(a[v[np.argmax(d)]])


def bake_trousers(look=None):
    import rider_a_kit as K, rider_a_dress as DR
    tr, tp, Wt, Wj = get('cut'); m = tr.m; T = tr.T; mir = m.mir; NH = tr.NH; S = []; np_ = max(i for i, j in T)
    side = [T[i, NH // 2] for i in range(np_ + 1)]; S += list(zip(side[:-1], side[1:])); S += [(T[i, 0], T[i + 1, 0]) for i in range(np_)] + [(T[i, NH], T[i + 1, NH]) for i in range(np_)]
    kk, a = m.key('k'), m.key('a'); col = {(int(k_), int(a_)): v for v, (k_, a_, sd) in enumerate(zip(np.nan_to_num(kk, nan=-1), np.nan_to_num(a, nan=-1), m.side)) if k_ > 0 and sd >= 0}; K_ = int(np.nanmax(kk)); lo = NH // 2; cl = tr.crotchloop; inn = NH + 3
    for c0 in (lo, inn): line = [cl[c0]] + [col[k_, c0] for k_ in range(1, K_ + 1)]; S += list(zip(line[:-1], line[1:]))
    st = tr.strip; S += [(st[i], st[i + 1]) for i in range(len(st) - 1)]; S += [(mir[p], mir[q]) for p, q in S]
    def design(c): c.b_cuff = R_.bottom['cuff'] * c.s; return PN.DESIGN[WHO](c)
    def cover(X, W, b, J):
        lo_ = get('part_top')['low']; Y, WY, QY = lo_; nq = len(tp.m.Q)
        # under the top nobody sees the trousers: there they lie close to its inside in the riding stance and bend like it, so they stay inside in every pose
        from scipy.spatial import cKDTree; from rider_a_top import smoother
        ft = get('fine_top'); M = fk(J, get('trousers').stance); y = lbs(ft['X'], ft['W'], M); ny = unit(smoother(ft['Q'], len(y))(quad_normals(y, ft['Q']), 24)); x = lbs(X, W, M); hs = DR.hem_height(X, Y[:len(tp.m.V)], tp.hemloop); tree = cKDTree(y); on = np.where(hs > -.012)[0]; need = step(-.010, .014, hs); mean = ring_mean(tr.m.Q, len(X)); deep = .013 * step(.004, .036, hs)[on]          # deeper inside they lie further below the top: a protector or a belt presses the top in there, and the trousers would come through
        for r_ in range(3):                             # where the top stands away from the seat the trousers fill it: stretched out behind the saddle it lies on them and does not gape
            nx = quad_normals(x, tr.m.Q); nx = unit(mean(mean(mean(mean(nx))))); d, i = tree.query(x[on], k=1); o = np.zeros(len(X)); o[on] = np.clip(-np.einsum('nk,nk->n', x[on] - y[i], ny[i]) - .0065, 0, .030) * (d < .05) * step(-.006, .010, hs[on]) * step(.09, .05, hs[on])
            for _ in range(9): o = .5 * o + .5 * mean(o)
            x = x + nx * o[:, None]
        log('trousers under the top: filled by mm', np.round(np.percentile(o[on] * 1000, [50, 90, 100]), 1))
        for r_ in range(4):
            d, i = tree.query(x[on], k=16); s_ = np.einsum('nkj,nkj->nk', x[on][:, None] - y[i], ny[i]); s_ = np.where(d < d[:, :1] + .012, s_, -1).max(1); n_ = np.zeros((len(X), 3)); n_[on] = unit(ny[i[:, :6]].mean(1)); v = np.zeros(len(X)); v[on] = np.clip(s_ + .0065 + deep, 0, .06) * (d[:, 0] < .07) * need[on]; v = np.maximum(v, mean(np.maximum(v, mean(v)))); x -= n_ * v[:, None]
            log('trousers under the top: stood out by up to mm', round(float(v.max()) * 1000, 1), 'points', int((v > .001).sum()))
        d, i = tree.query(x, k=8); g = 1 / (d + .004) ** 2; g /= g.sum(1, keepdims=True); q = step(-.004, .034, hs)[:, None]; W += q * (np.einsum('nk,nkj->nj', g, ft['W'][i]) - W); W /= W.sum(1, keepdims=True); X[:] = unlbs(x, W, M)
        out = DR.tuck(X, W, tr.m.Q, Y[:len(tp.m.V)], QY[:nq], WY[:len(tp.m.V)], J, tp.hemloop, poses=[*DR.RANGE, *DR.TRICKS], deep=.030, even=True, most=.020, far=lambda P: (lambda k, f_: k + (.090 - k) * f_)(R_.top.get('under', .052) if R_.top.get('race') else .032 if not R_.fat else .058, step(-.010, .060, P[:, 0])), log=log)
        P, gone = out; w = step(-.030, -.012, hs)[:, None]; d_ = P - X; mv = ring_mean(tr.m.Q, len(P))          # the pushes of the single poses leave dents like crumpled paper: the way they moved is evened out, then the sheet goes in once more where it stands out in the riding stance
        for _ in range(8): d_ = d_ + (mv(d_) - d_) * w * .7
        x = lbs(X + d_, W, M)
        for r_ in range(3):
            d, i = tree.query(x[on], k=16); s_ = np.einsum('nkj,nkj->nk', x[on][:, None] - y[i], ny[i]); s_ = np.where(d < d[:, :1] + .012, s_, -1).max(1); n_ = np.zeros((len(X), 3)); n_[on] = unit(ny[i[:, :6]].mean(1)); v = np.zeros(len(X)); v[on] = np.clip(s_ + .0050 + deep, 0, .06) * (d[:, 0] < .07) * need[on]; v = np.maximum(v, mv(np.maximum(v, mv(v)))); x = x - n_ * v[:, None]
        log('trousers under the top, last: stood out by up to mm', round(float(v.max()) * 1000, 1)); out = unlbs(x, W, M), gone
        if True:                                        # the cut edge inside the jersey can be seen from behind in a superman: no zigzag, an even line
            P, gone = out; e = np.sort(np.concatenate([tr.m.Q[~gone][:, [i, (i + 1) % 4]] for i in range(4)]), 1); e, c_ = np.unique(e, axis=0, return_counts=True); e = e[(c_ == 1) & (P[e[:, 0], 2] > J['hips'][2] - .30)]; dg = np.bincount(e.ravel(), minlength=len(P))
            ev = lambda A: np.where((dg > 0)[:, None], .5 * A + .5 * np.stack([np.bincount(e[:, 0], A[e[:, 1], a], len(A)) + np.bincount(e[:, 1], A[e[:, 0], a], len(A)) for a in range(A.shape[1])], 1) / np.maximum(dg, 1)[:, None], A)
            for _ in range(24): P = ev(P); W[:] = ev(W)          # the weights too: otherwise the edge is even at rest and tears into spikes with stretched legs
            x = lbs(P, W, M); e = np.sort(np.concatenate([tr.m.Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1); l0 = np.linalg.norm(tr.m.V[e[:, 0]] - tr.m.V[e[:, 1]], axis=1)
            for r_ in range(60):                       # no thorn: a point that was pushed far away from its neighbours comes back to them
                far_ = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) > np.maximum(2.2 * l0, .024); bad = np.zeros(len(x)); bad[e[far_ & (hs[e].min(1) > -.03)].ravel()] = 1
                if r_ == 0: log('trousers: thorns', int(bad.sum()))
                if not bad.any(): break
                x = x + (mv(x) - x) * bad[:, None]
            out = unlbs(x, W, M), gone
        if R_.bottom.get('knee'):                       # guards from the garage sit tight over the knee: no fold may stand out further than this below them
            from rider_a_cast import pad_zone
            P, gone = out; z = pad_zone(b, J, P); L_ = P * [1, 0, 1] + np.abs(P) * [0, 1, 0]; d = b.leg(L_.astype(F32)); g = grad(b.leg, L_.astype(F32), 8e-4); g = unit(g) * np.where(P[:, 1:2] < 0, [[1, -1, 1]], [[1, 1, 1]]); log('cloth off the knee, mm', np.round(np.percentile(d[z > 0], [10, 50, 75, 90, 100]) * 1000, 1)); P -= g * (np.maximum(d - R_.bottom['knee'], 0) * step(-.060, .020, z))[:, None]; out = P, gone
        if R_.pads:                                     # knee guards over the trousers: the cloth is pressed in towards their two edges and left out below them
            from rider_a_cast import pad_zone
            P, gone = out; z = pad_zone(b, J, P); L_ = P * [1, 0, 1] + np.abs(P) * [0, 1, 0]; d = b.leg(L_.astype(F32)); g = grad(b.leg, L_.astype(F32), 8e-4); g = unit(g) * np.where(P[:, 1:2] < 0, [[1, -1, 1]], [[1, 1, 1]]); P -= g * (np.maximum(d - .0036, 0) * step(-.030, -.004, z))[:, None]; out = P, gone | (z[tr.m.Q] > .010).all(1)
        return out
    if look: return cover
    cloth_part('trousers', [tr.cuffloop, mir[tr.cuffloop]], S, R_.tex, design, 'PAINT_Pants', cover); layers('part_trousers', tr, R_.bottom)


# ---- gloves ------------------------------------------------------------------------------------------------------------------
def hand_frame(J, F, S, k):
    """Hand space → rider space: columns x (along the forearm), y (to the little finger), z (back of the hand)."""
    f = F['hand' + S]; return np.stack([f[:, 0], -f[:, 2] if S == 'L' else f[:, 2], f[:, 1]], 1) * k, J['hand' + S]


def gloves():
    import rider_a_glove as GL; GL.build(sys.modules[__name__])


# ---- hard gear --------------------------------------------------------------------------------------------------------------
def rigid(q, w):
    """Skins a primitive: w = {bone: weight per vertex or 1}."""
    n = len(q['V']); J_ = np.zeros((n, 4), int); W_ = np.zeros((n, 4))
    for k, (b, v) in enumerate(w.items()): J_[:, k] = BI[b]; W_[:, k] = v
    q['J'], q['W'] = J_, W_; return q


def head_place(J, F): c = empties(R_, J, F)['headCenter'][1]; return lambda q: {**q, 'V': q['V'] + c}


def shoe_place(J, S, k):
    """Shoe space (left) → rider space."""
    o = J['foot' + S] - V(.074, 0, .101) * k; o[2] = 0; m = 1 if S == 'L' else -1; return lambda X: X * [k, k * m, k] + o


def shoes(size=int(os.environ.get('SHOE_SIZE', 2048))):
    """Shoes with their soles and the socks, one mesh and one draw call (rider_a_sneaker.py)."""
    import rider_a_sneaker as SN; put('part_shoes', SN.build(sys.modules[__name__], WHO, size, log))


def shoes_old(size=1024):
    from rider_a_shoe import Shoe, BALL; from rider_a_gear import Gear, Piece; import rider_a_kit as K
    J, E, F, b = base(); S = Shoe(); k = b.s * R_.foot; plug = mesh(lambda P: np.minimum(S.sock(P), 9), V(0, -.06, .06), V(.14, .06, .22), .004); low = lambda P: S.low(P) + .0004
    up, tongue, sole = S.meshes(); up_f = lambda P: smax(S.outer(P), -(S.topline(P[:, 0]) - P[:, 2]), .0035); G = Gear([Piece('upper', up_f, S.BOX, .0030, **up, reach=.0060, cull=False), Piece('tongue', **tongue, cull=False), Piece('laces', **S.lacing(), cull=False)], size, [plug, mesh(S.sole, *S.BOX, .003)], log=log, name='shoes', aod=.03); L, h, rough = design_of('ride_shoes')(S, G); q, _ = G.prim('PAINT_Shoes')
    B = Gear([Piece('sole', S.sole, S.BOX, .0030, **sole, reach=.0050, cull=False)], 512, [mesh(low, *S.BOX, .003)], log=log, name='sole', aod=.02); r, _ = B.prim('M_Rubber'); r['COL'][:, :3] *= V(.040, .041, .045); r['opt'] = dict(rough=1.0, metal=0.0); im = B.images(None, None, .82); parts = []
    for q_, mat in ((q, 'PAINT_Shoes'), (r, 'M_Rubber')):
        a = {k_: [] for k_ in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W')}; off = 0
        for s_ in 'RL':
            f = shoe_place(J, s_, k); m = -1 if s_ == 'R' else 1; tw = step(BALL - .004, BALL + .040, q_['V'][:, 0]); o = rigid(dict(q_, V=f(q_['V']), N=q_['N'] * [1, m, 1], T=(q_['T'] if m > 0 else q_['T'][:, ::-1]) + off), {'foot' + s_: 1 - tw, 'toe' + s_: tw}); off += len(o['V']); [a[k_].append(o[k_]) for k_ in a]
        parts.append({**{k_: np.concatenate(v) for k_, v in a.items()}, 'mat': mat, 'opt': q_.get('opt')})
    parts[1]['img'] = {k_: v for k_, v in im.items() if v is not None}; put('part_shoes', dict(name='PAINT_Shoes', node='Shoes', prims=[parts[0]], img=G.images(L, h, rough))); put('part_soles', dict(name='M_Rubber', node='Soles', prims=[parts[1]], img=parts[1]['img'])); log('shoes done', sum(len(p['T']) for p in parts), 'triangles')


def tube(rows, n): I = np.arange(rows * n).reshape(rows, n); N_ = np.roll(I, -1, 1); return np.concatenate([np.stack([I[:-1], N_[:-1], N_[1:]], -1).reshape(-1, 3), np.stack([I[:-1], N_[1:], I[1:]], -1).reshape(-1, 3)])


def neck():
    """Base layer that shows between the gear: the collar of an undershirt inside the jersey (neck and head come from the headgear kit), and the socks."""
    J, E, F, b = base(); X, T, W = gaiter_mesh(J, F, b); ink = V(.017, .018, .021); Vs, Ts, Ws, Ns, Cs = [X], [T], [W], [vnormals(X, T)], [np.tile(ink, (len(X), 1))]; off = len(X); Y, T2, Nn, a, row = sock_mesh(J, F, b); cl = np.tile(V(.62, .62, .60), (len(Y), 1)); cl[(row == 4) | (row == 6)] = ink
    for s_ in 'RL': m = -1 if s_ == 'R' else 1; w = np.zeros((len(Y), len(BONES))); w[:, BI['foot' + s_]] = 1 - a; w[:, BI['shin' + s_]] = a; Vs.append(Y * [1, m, 1]); Ns.append(Nn * [1, m, 1]); Ts.append((T2 if m > 0 else T2[:, ::-1]) + off); Ws.append(w); Cs.append(cl); off += len(Y)
    X, N, T, W, C = np.vstack(Vs), np.vstack(Ns), np.vstack(Ts), np.vstack(Ws), np.vstack(Cs); jn, wn = top4(W); put('part_neck', dict(name='M_Black', node='Body', prims=[dict(V=X, N=N, T=T, UV=None, COL=np.column_stack([C, 0 * C[:, 0]]), J=jn, W=wn, mat='M_Black', opt=dict(rough=.92, metal=0.0))])); log('neck done', len(T), 'triangles')


def gaiter_mesh(J, F, b, A=24, folds=0.0, up=.016, grow=0.0):
    """Undershirt or scarf: a skirt inside the jersey's collar and a soft edge that stands `up` metres above it. Vertices, triangles, weights."""
    from rider_a_garment import ray_hit
    s = b.s; h = J['hips'][2]; rng = np.random.default_rng(R_.seed); th = np.arange(A) / A * 2 * np.pi; ph = rng.uniform(0, 6.28, 4); cs = np.stack([np.cos(th), np.sin(th), 0 * th], 1)
    # skirt: the jersey's own rows round the collar, 5 mm further in and with the same skin, so there is no daylight inside the collar and nothing can come through
    tp = get('cut')[1]; Y, WY, QY = get('part_top')['low']; n = len(tp.m.V); Y, WY, QY = Y[:n], WY[:n], QY[:len(tp.m.Q)]; Ny = quad_normals(Y, QY); half = lambda i: [tp.T[i, j] for j in range(tp.NH + 1)]; loop = lambda i: np.array(half(i) + [tp.m.mir[v] for v in half(i)[-2:0:-1]]); V_, W_ = [], []; t = np.arange(A) * 2 * tp.NH / A; f0 = t.astype(int); f = (t - f0)[:, None]
    for i, d in ((1, .0040),): r = loop(tp.rows[2] + i); mix = lambda q: q[r][f0] * (1 - f) + q[r][(f0 + 1) % len(r)] * f; V_.append(mix(Y - Ny * d)); W_.append(mix(WY))
    ns = len(V_)
    r = loop(tp.rows[2] + 1); q = Y[r] - [np.interp(.53, [.51, .545], [-.014, -.010]) * s, 0, 0]; o = np.argsort(np.arctan2(q[:, 1], q[:, 0])); z0 = np.interp((th + np.pi) % (2 * np.pi) - np.pi, np.arctan2(q[:, 1], q[:, 0])[o], q[o, 2], period=2 * np.pi)      # the rings start at the slanted collar and level out towards the head
    def ring(z):                                          # points on the neck at the heights z
        v = (z - h) / s; ax = np.column_stack([np.interp(v, [.44, .51, .545, .60, .69], [-.008, -.014, -.010, .008, .030]) * s, 0 * v, z]); X = ray_hit(b.trunk, ax, cs, .16); return ax, np.linalg.norm(X - ax, axis=1)
    z1 = z0 + up * (1 + .12 * np.sin(th + ph[0]) * (folds > 0)); prof = [(0, .0050), (.35, .0062), (.68, .0060), (.90, .0052), (1.0, .0036), (.97, .0016), (.70, .0002)] if not folds else [(0, .0052), (.12, .0095), (.28, .0120), (.44, .0085), (.58, .0118), (.74, .0088), (.88, .0110), (1.0, .0078), (1.0, .0042), (.86, .0010), (.60, -.0005)]
    for t, o_ in prof:
        z = z0 + (z1 - z0) * t; ax, r = ring(z); w_ = folds * (.0026 * np.sin(2 * th + ph[1] + 5 * t) + .0016 * np.sin(5 * th + ph[2] - 9 * t)) * step(0, .3, t) * (o_ > .003); V_.append(ax + cs * (r + o_ * (1.0 if o_ > .003 else 1.0) + w_ + grow)[:, None])
    # floor: dark cloth across the collar, facing up, so that nobody looks past the neck into an empty shirt
    top_ = V_[ns - 1]; mid_ = top_.mean(0); fl = [mid_ + (top_ - mid_) * k - [0, 0, dz] for k, dz in ((.02, .042), (.55, .036), (1.0, 0.0))]; Wf = np.tile(W_[ns - 1].mean(0), (A, 1)); nf = len(V_) * A; T = tube(len(V_), A); T = np.vstack([T, tube(3, A)[:, ::-1] + nf]); V_ += fl
    X = np.concatenate(V_); W = np.zeros((len(X), len(BONES))); z = X[:, 2] + .25 * (X[:, 0] - J['neck'][0]); u1 = step(J['neck'][2] - .045 * s, J['neck'][2] + .035 * s, z); u2 = step(J['head'][2] - .045 * s, J['head'][2] + .030 * s, z); W[:, BI['chest']] = 1 - u1; W[:, BI['neck']] = u1 * (1 - u2); W[:, BI['head']] = u1 * u2; W[:ns * A] = np.concatenate(W_); W[nf:] = np.vstack([Wf, (Wf + W_[ns - 1]) / 2, W_[ns - 1]])
    return X, T, W


def sock_mesh(J, F, b, A2=14, zs=(.088, .100, .112, .124, .136, .148, .160, .176), grow=.0008):
    """Left sock: shoe-shaped below, leg-shaped above, always inside the trousers. Vertices, triangles, normals, shin weight, row of every vertex."""
    from rider_a_shoe import Shoe; from rider_a_garment import ray_hit
    S = Shoe(); k = b.s * R_.foot; t2 = np.arange(A2) / A2 * 2 * np.pi; d = np.stack([np.cos(t2), np.sin(t2), 0 * t2], 1); a_ = nrm(J['shinL'] - J['footL']); f = shoe_place(J, 'L', k); lg = lambda P: b.legs(P.astype(F32)); zs = np.array(zs); R2 = []
    for z_ in zs:
        c1 = f(V(np.interp(z_, [.07, .11, .15, .20], [.052, .066, .076, .086]), 0, z_)[None])[0]; c2 = J['footL'] + a_ * (z_ - .101) / a_[2]; q = step(.112, .142, z_); c = c1 * (1 - q) + c2 * q; o = c[None].repeat(A2, 0); fi = lambda P: S.sock(((P - f(np.zeros((1, 3)))[0]) / k).astype(F32)) * k
        r1 = np.linalg.norm(ray_hit(fi, o, d, .09) - c, axis=1) * (1 - (.20 * step(.098, .116, z_) if R_.limb < .86 else 0)); r2 = np.linalg.norm(ray_hit(lg, o, d, .09) - c, axis=1) + grow - (.0045 * step(.134, .160, z_) if len(zs) < 9 else 0); R2.append(c + d * (r1 * (1 - q) + r2 * q)[:, None])
    Y = np.concatenate(R2); T2 = tube(len(zs), A2); return Y, T2, vnormals(Y, T2), step(.106, .140, Y[:, 2] / k), np.repeat(np.arange(len(zs)), A2)


# ---- export -----------------------------------------------------------------------------------------------------------------
def collar(p, q, J, F):
    """Vertices of the collar and of the undershirt or scarf. Their first bone is the head with weight 0: bodygear.js presses the clothes flat under the gear,
    but leaves everything alone whose first bone is the head, so shoulder straps do not dent the collar."""
    from scipy.spatial import cKDTree
    if p is None or q['mat'] not in ('PAINT_Jersey', 'M_Body', 'M_Black') or p['name'] in ('part_soles', 'soles'): return None
    if p.get('marked'): return None          # done while baking (rider_a_top.py)
    if q['mat'] == 'PAINT_Jersey':
        tp = get('cut')[1]; t = tp.rows[2]; X = p['low'][0][:len(tp.m.V)]; k = np.zeros(len(X), bool); r = [tp.T[i, j] for i in range(t + 1, t + tp.NC + 1) for j in range(tp.NH + 1)]; k[r] = True; k[[tp.m.mir[v] for v in r]] = True; return k[cKDTree(X).query(q['V'])[1]]
    X = gaiter_mesh(J, F, base()[3], folds=1.0 if R_.face == 'gaiter' else 0.0, up=(.016 if WHO == 'kaan' else .046 if R_.face == 'gaiter' else .014))[0]; k = cKDTree(X).query(q['V'])[0] < .0004; return k if k.any() else None


def front(q, stay):
    """Head as first bone with weight 0 for the marked vertices."""
    J_, W_ = np.array(q['J']), np.array(q['W'], float); w3 = W_[stay, :3]; J_[stay] = np.column_stack([np.full(stay.sum(), BONES.index('head')), J_[stay, :3]]); W_[stay] = np.column_stack([np.zeros(stay.sum()), w3 / w3.sum(1, keepdims=True)]); return dict(J=J_, W=W_)


def export(path=OUT):
    from rider_a_glb import GLB; from rider_a_cast import extra_bones
    J, E, F = joints(R_); g = GLB(); XB, XP, XJ = extra_bones(R_, J); g.skeleton('Rider', BONES + XB, {**PARENT, **XP}, {**J, **XJ}); parts = [get(k) for k in (('part_top', 'part_trousers', 'part_gloves', 'part_shoes', 'part_neck') if WHO == 'kaan' else ('part_top', 'part_trousers', 'part_gloves', 'part_shoes', 'part_pads', 'part_body')) if os.path.exists(os.path.join(CACHE, f'{R_.name}_{k}.pkl'))]; mats = {}
    for p in parts:
        pr = []
        for q in p['prims']:
            q = dict(q); stay = collar(p, q, J, F); im = q.get('img') or p.get('img') or {}
            if stay is not None: q.update(front(q, stay))
            if q['mat'] not in mats: o = q.get('opt') or p.get('opt') or {}; mats[q['mat']] = g.material(q['mat'], mask=(im['mask'], dict(lossless=True) if q['mat'].startswith('PAINT') and not p.get('lossy') else dict(quality=88)) if im.get('mask') is not None else None, normal=(im['normal'], dict(quality=p.get('nq', 84 if WHO == 'kaan' else 74))) if im.get('normal') is not None else None, orm=(im['orm'], dict(quality=80)) if im.get('orm') is not None else None, **{**dict(rough=1.0, metal=1.0 if 'orm' in im else 0.0), **o})
            q['mat'] = mats[q['mat']]; pr.append(q)
        tg = p.get('targets', ()); g.mesh(p.get('node', p['name'].replace('PAINT_', '')), pr, targets=tg)
    for n, (bone, loc, x, y) in empties(R_, J, F).items(): g.empty(n, bone, loc, x, y)
    if [p for p in parts if p.get('empties')]: import rider_a_glove as GL; [GL.place(g, J, p['empties']) for p in parts if p.get('empties')]
    g.j['scenes'][0]['extras'] = dict(rider=WHO); os.makedirs(os.path.dirname(path), exist_ok=True)
    import rider_a_sneaker as SN; from rider_a_glb import tidy; SN.clean(g); SN.tuck(g); SN.pack(g)          # soles and socks belong to the shoes
    s = tidy(g).save(path); log(path, s)


def swap(names=os.environ.get('PARTS', 'gloves').split(','), path=OUT):
    """Exchanges only some parts (env PARTS, comma separated: top, trousers, shoes, soles, neck, body, pads, gloves) in the finished file; all others stay as they are, byte for byte."""
    from rider_a_glb import bare, load, insert, tidy
    J, E, F = joints(R_); g = load(os.path.join(ROOT, 'assets', 'models', f'rider_{WHO}.glb')); nq = 84 if WHO == 'kaan' else 74
    for k in names:
        p = get('part_' + k); q = dict(p['prims'][0]); stay = collar(p, q, J, F); im = p.get('img') or q.get('img') or {}
        if stay is not None: q.update(front(q, stay))
        how = dict(mask=dict(lossless=True) if q['mat'].startswith('PAINT') and not p.get('lossy') else dict(quality=88), normal=dict(quality=p.get('nq', 70 if k == 'trousers' else nq)), orm=dict(quality=80))
        insert(g, {**p, 'prims': [q]}, {t: (im[t], o) for t, o in how.items() if im.get(t) is not None}, p.get('targets', ()))
        if k == 'arms': log('taken out of Body:', bare(g), 'triangles'); p.get('extras') and next(m for m in g.j['meshes'] if m['name'] == 'Arms').update(extras=p['extras'])      # says that the bony elbow is in the net already (skin_again)
    if 'gloves' in names: import rider_a_glove as GL; GL.place(g, J, get('part_gloves')['empties'])      # the middle of the grip belongs to the shape of the fist
    if 'gloves' in names: log('arm outside the cuff before and after, mm', GL.seat(g, sys.modules[__name__], J, F, get('part_gloves')['left']))      # moves only the glove
    if 'trousers' in names: import rider_a_hem as HM; log('leg openings closed with', HM.close(g), 'triangles')
    if 'shoes' in names: import rider_a_sneaker as SN; SN.clean(g)
    if {'shoes', 'trousers'} & set(names) and any(m['name'] == 'Shoes' for m in g.j['meshes']): import rider_a_sneaker as SN; log('socks were outside the trousers by mm', SN.tuck(g)); SN.pack(g)
    os.makedirs(os.path.dirname(path), exist_ok=True); log(path, tidy(g).save(path))


def headgear():
    import rider_a_cast as C; C.headgear(sys.modules[__name__])


def body():
    import rider_a_cast as C; C.body(sys.modules[__name__])


def pads():
    import rider_a_cast as C; C.pads(sys.modules[__name__])


def arms():
    import rider_a_arm as A; A.build(sys.modules[__name__])


def skin_again():
    import rider_a_arm as A; A.repaint(sys.modules[__name__])


STAGES = ['cut', 'trousers', 'top', 'bake_top', 'bake_trousers', 'gloves', 'shoes', *(('neck',) if WHO == 'kaan' else ('headgear', 'body', *(['pads'] if R_.pads else []))), 'export']
if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    for s in [a for a in sys.argv[1:] if a not in CAST and a[0] != '-'] or STAGES: log('==', s); globals()[s]()
