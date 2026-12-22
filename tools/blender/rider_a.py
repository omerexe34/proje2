#!/usr/bin/env python
"""Rider generator: Kaan, Defne, Baran and Deniz. Writes assets/models/rider_<name>.glb.

    PY=/tmp/claude-0/s/937855865124/scratchpad/venv/bin/python
    $PY tools/blender/rider_a.py kaan                    # everything, about 5 minutes on two threads
    $PY tools/blender/rider_a.py defne body export       # only some stages, the rest comes from the cache

Stages of Kaan: cut trousers top bake_top bake_trousers gloves shoes helmet goggles neck export.
Stages of the others (rider_a_cast.py: who they are, face, hair, base layers, pads; rider_a_kit2.py: their clothes' prints):
cut trousers top bake_top bake_trousers gloves shoes headgear body [pads] export. `headgear` copies helmet and goggles from assets/models/gear_head.glb.
Cache: $RIDER_A_CACHE, else <tmp>/rider_a_cache. Everything is seeded; the same code gives the same file.

How it works: skeleton and build (rider_a_spec) → body as a signed distance field (rider_a_body) → garment patterns as quad
scaffolds wrapped round it (rider_a_garment) → cloth simulation in a middle riding stance (rider_a_cloth, rider_a_dress)
→ back to the rest pose with the inverse skinning (rider_a_skin) → least-squares low-poly, UVs and analytic baking (rider_a_bake)
with printed and sewn detail (rider_a_kit, rider_a_art). Helmet, goggles, shoes and hands are distance fields too
(rider_a_helmet, rider_a_shoe, rider_a_hand). rider_a_glb writes the file. Another character = another `Rider` in rider_a_spec.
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
def log(*a): print(f'{time.time() - T0:6.1f}s', *a, flush=True)
def put(k, v): os.makedirs(CACHE, exist_ok=True); pickle.dump(v, open(os.path.join(CACHE, f'{R_.name}_{k}.pkl'), 'wb'), 4); return v
def get(k): return pickle.load(open(os.path.join(CACHE, f'{R_.name}_{k}.pkl'), 'rb'))
def base(): J, E, F = joints(R_); return J, E, F, Body(R_, J, F)


# ---- clothes ----------------------------------------------------------------------------------------------------------------
def cut():
    from rider_a_garment import Top, Trousers, weights_top, weights_trousers
    J, E, F, b = base(); tr = Trousers(b, R_.bottom); log('trousers', len(tr.m.Q), 'quads'); tp = Top(b, R_.top); log('top', len(tp.m.Q), 'quads'); Wt = weights_trousers(tr); put('cut', (tr, tp, Wt, weights_top(tp, tr, Wt)))


def trousers():
    import rider_a_dress as DR
    J, E, F, b = base(); tr, tp, Wt, Wj = get('cut'); M, bp = DR.stance(R_, J, F); put('trousers', DR.trousers(b, bp, tr, Wt, M, log))


def top():
    import rider_a_dress as DR
    J, E, F, b = base(); tr, tp, Wt, Wj = get('cut'); put('top', DR.top(b, F, tp, Wj, get('trousers'), Wt, bends=(DR.UPRIGHT if R_.fat else STANCE_TOP,), log=log))


def fine_rest(which):
    """High-poly garment, back in the rest pose: Drape, positions, normals."""
    import rider_a_dress as DR
    J = joints(R_)[0]; tr, tp, Wt, Wj = get('cut'); D = get(which); W = Wt if which == 'trousers' else Wj; X = unlbs(D.x, D.f.B @ W, fk(J, D.stance)); return D, W, X, quad_normals(X, D.f.Q)


def unit(a): return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-20)
def tri(Q): return np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def lips(V, N, Q, loops, t=.0022, depth=.012):
    """Folded edges: a rim and a strip inside the garment along each border loop. Returns extra vertices, their source vertex, quads and the row of each vertex."""
    nb = {}; [nb.setdefault(a, set()).update((b, d)) for q in Q for a, b, d in ((q[0], q[1], q[3]), (q[1], q[2], q[0]), (q[2], q[3], q[1]), (q[3], q[0], q[2]))]; dirs = {(q[i], q[(i + 1) % 4]) for q in Q for i in range(4)}; X, src, F, row = [], [], [], []
    for L in loops:
        L = list(map(int, L)); s = set(L); n = len(L); k0 = len(V) + len(X); L = L if (L[0], L[1]) in dirs else L[::-1]
        for r in (1, 2):
            for v in L:
                back = np.mean([V[w] - V[v] for w in nb[v] if w not in s] or [np.zeros(3)], 0); back = back / (np.linalg.norm(back) + 1e-9); X.append(V[v] - N[v] * t * (1 if r == 1 else 1.5) + back * (-.0004 if r == 1 else depth)); src.append(v); row.append(r)
        for i in range(n): j = (i + 1) % n; F += [(L[j], L[i], k0 + i, k0 + j), (k0 + j, k0 + i, k0 + n + i, k0 + n + j)]
    return np.array(X), np.array(src), np.array(F), np.array(row)


def corners(m, part, keys):
    """Row / column numbers of the template at the four corners of every quad, unwrapped across the closing column."""
    K = [m.key(k) for k in keys]; Q = m.Q; out = np.zeros((len(Q), 4, 2)); leg = np.char.startswith(m.part.astype(str), part); i, j, k, a, kind = (m.key(q) for q in ('i', 'j', 'k', 'a', 'kind')); r = np.where(leg[:, None], np.nan_to_num(k[Q]), i[Q]); c = np.where(leg[:, None], a[Q], j[Q]); return leg, r, c


def cloth_part(which, loops, seams, size, design, mat, cover=None):
    """Low-poly, UVs, textures and skin of one simulated garment."""
    from rider_a_kit import Ctx
    J, E, F, b = base(); D, W, X, Nf = fine_rest(which); m = D.m; f = D.f; n = len(m.V); V = D.coarse(X); log(which, 'fit', round(float(np.abs(f.B @ V - X).mean()) * 1000, 2), 'mm mean')
    gone = np.zeros(len(m.Q), bool)
    if cover: V, gone = cover(V, W, b, J); np.nan_to_num(V, copy=False); log(which, 'hidden quads dropped', int(gone.sum()))
    N0 = quad_normals(V, m.Q); LX, src, LQ, row = lips(V, N0, m.Q, loops); Va = np.vstack([V, LX]); Wa = np.vstack([W, W[src]]); T, qi, ci = m.tris(V); TL = tri(LQ); Na = vnormals(Va, np.vstack([T, TL])); g_ = ~gone[qi]; T, qi, ci = T[g_], qi[g_], ci[g_]; Ta = np.vstack([T, TL])
    # UVs are laid out on the smooth cut, not on the wrinkled result
    V0 = np.vstack([m.V, lips(m.V, quad_normals(m.V, m.Q), m.Q, loops)[0]]); cutq = []; k = n
    for L in loops: c = len(L); cutq += [(L[i], L[(i + 1) % c]) for i in range(c)] + [(k, k + c)]; q = LQ[(LQ == k).any(1)]; cutq += [(k, v) for v in np.unique(q) if v in set(map(int, L)) and any((k in e and v in e) for e in [set((x[i], x[(i + 1) % 4])) for x in q for i in range(4)])][:1]; k += 2 * c
    Fq = np.vstack([m.Q[~gone], LQ]); sc = np.ones(len(Fq)); ng = len(Fq) - len(LQ); sc[ng:] = .45; uvq = BK.unwrap(V0, Fq, np.array(list(seams) + cutq), size, margin=6, scale=sc); log(which, 'unwrapped', len(np.unique(BK.islands(Fq, uvq))), 'charts')
    new = np.cumsum(~gone) - 1; uvc = np.concatenate([uvq[new[qi][:, None], ci], np.concatenate([uvq[ng:][:, [0, 1, 2]], uvq[ng:][:, [0, 2, 3]]])]); at = BK.Atlas(size, Va, Ta, Na, uvc); log(which, 'atlas', len(at.t), 'texels', round(at.px * 1000, 2), 'mm')
    ql = at.t < len(T); q = np.zeros(len(at.t), int); q[ql] = qi[at.t[ql]]; cs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float); st = np.zeros((len(at.t), 2)); st[ql] = np.einsum('nk,nkj->nj', at.b[ql], cs[ci[at.t[ql]]])
    P0 = f.sample(f.C @ m.V, q, st[:, 0], st[:, 1]); leg, r, c = rows(m); ww = np.stack([(1 - st[:, 0]) * (1 - st[:, 1]), st[:, 0] * (1 - st[:, 1]), st[:, 0] * st[:, 1], (1 - st[:, 0]) * st[:, 1]], 1)
    part = m.part[q].astype(object); part[~ql] = 'lip'; ctx = Ctx(b, at, P0, part.astype(str), (ww * r[q]).sum(1), (ww * c[q]).sum(1), R_.name, R_.number); L, h, rough = design(ctx); log(which, 'design')
    lp = ~ql; Ns = Nf.copy()
    if which == 'top': Ns = unit(np.stack([smooth_f(f, Ns[:, k], 14) for k in range(3)], 1))          # sharp creases of the simulation would glint like scratches
    nh = at.N.copy(); nh[ql] = BK.unit(f.sample(Ns, q[ql], st[ql, 0], st[ql, 1])); h = np.where(lp, 0, h); dn = R_.relief * (nh - at.N)
    if which == 'top': tl = np.linalg.norm(dn, axis=1, keepdims=True) + 1e-9; dn = dn * .36 * np.tanh(tl / .36) / tl
    nh = at.bump(BK.unit(at.N + dn), h)
    # occlusion from the simulated surfaces, per fine vertex
    O = [fine_rest(k)[2:3] + (get(k).f.Q,) for k in (('trousers', 'top') if which == 'trousers' else ('top',))]; vs, ts, off = [], [], 0          # the trousers' folds may reach through the top, so they do not shade it
    for x_, q_ in O: vs.append(x_); ts.append(tri(q_) + off); off += len(x_)
    import rider_a_native as NV
    bvh = NV.BVH(np.vstack(vs), np.vstack(ts)); aof = bvh.ao(X, Nf, 40, .09, .0015); aof = smooth_f(f, aof, 2 if which == 'top' else 14); log(which, 'occlusion', round(float(aof.mean()), 2)); ao = np.where(ql, f.sample(aof, q, st[:, 0], st[:, 1]), .55); groove = np.clip(1 + (h - np.maximum(h, 0)) / .0009, .55, 1)
    fr = lp & (at.corner(np.concatenate([np.zeros(n), row])[Ta]) > 1.05); ao = np.where(fr, .35, ao); mk = L.mask(); mk[lp] = design(None) if False else mk[lp]
    if lp.any(): mk[lp] = [1, 0, 0]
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
    import rider_a_kit as K
    tr, tp, Wt, Wj = get('cut'); m = tp.m; C, A = tp.SIDE, tp.A; i0, i1, tt = tp.rows; T = tp.T; mir = m.mir; S = []
    side = [T[i, C] for i in range(0, i0 + 1)] ; S += list(zip(side[:-1], side[1:])); sh = [T[i, C] for i in range(i1, tt + 1)]; S += list(zip(sh[:-1], sh[1:])); ah = tp.armhole; S += [(ah[i], ah[(i + 1) % len(ah)]) for i in range(len(ah))]
    kk, a = m.key('k'), m.key('a'); js = under(tp); col = {(int(k_), int(a_)): v for v, (k_, a_, sd) in enumerate(zip(np.nan_to_num(kk, nan=-1), np.nan_to_num(a, nan=-1), m.side)) if k_ > 0 and sd >= 0}; line = [ah[js]] + [col[k_, js] for k_ in range(1, int(np.nanmax(kk)) + 1)]; S += list(zip(line[:-1], line[1:])); S += [(mir[p], mir[q]) for p, q in S]
    nk = list(tp.neckseam); S += [(nk[i], nk[(i + 1) % len(nk)]) for i in range(len(nk))]; cb = [T[i, tp.NH] for i in range(tt, tt + tp.NC + 1)]; S += list(zip(cb[:-1], cb[1:]))
    def design(c): c.b_cuff = R_.top['cuff'] * c.s; c.jseam = js; c.itop = tt; import rider_a_kit2 as K2; return getattr(K2, R_.top['kind'], None)(c) if hasattr(K2, R_.top['kind']) else K.race_jersey(c)
    loops = [tp.hemloop, tp.neckloop, tp.cuffloop, mir[tp.cuffloop]]; cloth_part('top', loops, S, R_.tex, design, 'PAINT_Jersey'); layers('part_top', tp, R_.top)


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


def bake_trousers():
    import rider_a_kit as K, rider_a_dress as DR
    tr, tp, Wt, Wj = get('cut'); m = tr.m; T = tr.T; mir = m.mir; NH = tr.NH; S = []; np_ = max(i for i, j in T)
    side = [T[i, NH // 2] for i in range(np_ + 1)]; S += list(zip(side[:-1], side[1:])); S += [(T[i, 0], T[i + 1, 0]) for i in range(np_)] + [(T[i, NH], T[i + 1, NH]) for i in range(np_)]
    kk, a = m.key('k'), m.key('a'); col = {(int(k_), int(a_)): v for v, (k_, a_, sd) in enumerate(zip(np.nan_to_num(kk, nan=-1), np.nan_to_num(a, nan=-1), m.side)) if k_ > 0 and sd >= 0}; K_ = int(np.nanmax(kk)); lo = NH // 2; cl = tr.crotchloop; inn = NH + 3
    for c0 in (lo, inn): line = [cl[c0]] + [col[k_, c0] for k_ in range(1, K_ + 1)]; S += list(zip(line[:-1], line[1:]))
    st = tr.strip; S += [(st[i], st[i + 1]) for i in range(len(st) - 1)]; S += [(mir[p], mir[q]) for p, q in S]
    def design(c): c.b_cuff = R_.bottom['cuff'] * c.s; import rider_a_kit2 as K2; return getattr(K2, R_.bottom['kind'])(c) if hasattr(K2, R_.bottom['kind']) else K.race_pants(c)
    def cover(X, W, b, J):
        lo_ = get('part_top')['low']; Y, WY, QY = lo_; nq = len(tp.m.Q); return DR.tuck(X, W, tr.m.Q, Y[:len(tp.m.V)], QY[:nq], WY[:len(tp.m.V)], J, tp.hemloop, far=lambda P: (.032 if not R_.fat else .016) - (.020 if not R_.fat else .006) * step(.015, .080, P[:, 0]), log=log)
    cloth_part('trousers', [tr.cuffloop, mir[tr.cuffloop]], S, R_.tex, design, 'PAINT_Pants', cover); layers('part_trousers', tr, R_.bottom)


# ---- gloves ------------------------------------------------------------------------------------------------------------------
def hand_frame(J, F, S, k):
    """Hand space → rider space: columns x (along the forearm), y (to the little finger), z (back of the hand)."""
    f = F['hand' + S]; return np.stack([f[:, 0], -f[:, 2] if S == 'L' else f[:, 2], f[:, 1]], 1) * k, J['hand' + S]


def gloves(size=1024):
    from rider_a_hand import Hand; from rider_a_cloth import fit; import rider_a_kit as K, rider_a_native as NV
    J, E, F, b = base(); k = b.s * R_.hand / 1.04; H = Hand(); m = H.template(); n = len(m.V); log('gloves', len(m.Q), 'quads, flipped', H.badq); Q = m.Q; f = Fine(Q, n, 2); poses = dict(fist=(H.FIST, H.THUMB_FIST, True), open=(H.RELAX, H.THUMB_OPEN, False)); low, hi = {}, {}
    dig = m.key('dig').astype(int); df = np.rint(f.B @ np.eye(6)[dig]).argmax(1)
    for nm, (a, t, g) in poses.items():
        X = f.C @ H.pose(a, t, g); fn = lambda P: H.solid(P, a, t, grip=g)
        for _ in range(2): d = ev(fn, X); gr = grad(fn, X, 4e-4); X = X - gr * np.clip(d / np.maximum((gr * gr).sum(1), .3), -.0012, .0012)[:, None]
        X = X + .0; hi[nm] = (X, quad_normals(X, f.Q)); low[nm] = fit(f, m, X, .05, .4)
    log('gloves posed'); T, qi, ci = m.tris(low['fist']); N1, N2 = (vnormals(low[k_], T) for k_ in ('fist', 'open')); uvq = BK.unwrap(m.V, Q, np.array(H.seams()), size, margin=5); log('gloves', len(np.unique(BK.islands(Q, uvq))), 'charts'); uvc = uvq[qi[:, None], ci]; at = BK.Atlas(size, low['fist'], T, N1, uvc)
    q = qi[at.t]; cs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float); st = np.einsum('nk,nkj->nj', at.b, cs[ci[at.t]]); P0 = f.sample(f.C @ m.V, q, st[:, 0], st[:, 1]); part = m.part[q]; D = np.full(len(q), 5); D[part == 'th'] = 4
    for i in range(4): D[part == 'f%d' % i] = i
    sv = np.nan_to_num(m.key('s')); sf = np.zeros(len(q))
    for i in range(4): p_, d_, _ = H.chain(i, H.OPEN[i]); L_ = H.FING[i][1]; o = D == i; X_ = P0[o]; c = [(X_ - p_[j]) @ d_[j] for j in range(3)]; sf[o] = np.where((X_ - p_[1]) @ nrm(d_[0] + d_[1]) < 0, c[0], np.where((X_ - p_[2]) @ nrm(d_[1] + d_[2]) < 0, L_[0] + c[1], L_[0] + L_[1] + c[2]))
    isl = at.isl; Nz = f.sample(quad_normals(f.C @ m.V, f.Q), q, st[:, 0], st[:, 1])[:, 2]; bk = np.array([Nz[isl == i].mean() > 0 for i in range(isl.max() + 1)])[isl]
    L, h, rough = K.race_gloves(H, at, P0, part, P0, D, sf, bk.astype(float)); Xf, Nf = hi['fist']; nh = at.bump(BK.unit(f.sample(Nf, q, st[:, 0], st[:, 1])), h); bvh = NV.BVH(Xf, tri(f.Q)); ao = smooth_f(f, bvh.ao(Xf, Nf, 48, .035, .0012), 2); aot = f.sample(ao, q, st[:, 0], st[:, 1]); log('gloves baked', round(float(ao.mean()), 2))
    img = dict(mask=at.texture(L.mask()), normal=at.normal_texture(nh), orm=at.texture(np.stack([aot * np.clip(1 + np.minimum(h, 0) / .0012, .5, 1), rough, 0 * aot], 1), size // 2)); vi, uv, Ti = BK.split(low['fist'], T, uvc); acc = {k_: [] for k_ in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W', 'oR', 'oRn', 'oL', 'oLn')}; off = 0
    for S in 'RL':
        R, o = hand_frame(J, F, S, k); Rn = R / k; toW = lambda X: X @ R.T + o; V1, V2 = toW(low['fist'])[vi], toW(low['open'])[vi]; n1, n2 = N1[vi] @ Rn.T, N2[vi] @ Rn.T; x = m.V[vi, 0]; fa = step(-.004, -.034, x); J_ = np.zeros((len(vi), 4), int); W_ = np.zeros((len(vi), 4)); J_[:, 0], J_[:, 1] = BI['hand' + S], BI['foreArm' + S]; W_[:, 0], W_[:, 1] = 1 - fa, fa
        c = .42 + .58 * np.clip(ao[:n][vi], 0, 1) ** 1.1; acc['V'].append(V1); acc['N'].append(n1); acc['T'].append((Ti if np.linalg.det(Rn) > 0 else Ti[:, ::-1]) + off); acc['UV'].append(uv); acc['COL'].append(np.stack([c, c, c, 0 * c], 1)); acc['J'].append(J_); acc['W'].append(W_); z0 = np.zeros_like(V1)
        for t in 'RL': acc['o' + t].append(V2 - V1 if t == S else z0); acc['o' + t + 'n'].append(n2 - n1 if t == S else z0)
        off += len(vi)
    a = {k_: np.concatenate(v) for k_, v in acc.items()}; put('part_gloves', dict(name='PAINT_Gloves', targets=('openR', 'openL'), prims=[dict(mat='PAINT_Gloves', M=dict(openR=(a['oR'], a['oRn']), openL=(a['oL'], a['oLn'])), **{k_: a[k_] for k_ in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W')})], img=img)); log('gloves done', len(a['T']), 'triangles')


# ---- hard gear --------------------------------------------------------------------------------------------------------------
def rigid(q, w):
    """Skins a primitive: w = {bone: weight per vertex or 1}."""
    n = len(q['V']); J_ = np.zeros((n, 4), int); W_ = np.zeros((n, 4))
    for k, (b, v) in enumerate(w.items()): J_[:, k] = BI[b]; W_[:, k] = v
    q['J'], q['W'] = J_, W_; return q


def head_place(J, F): c = empties(R_, J, F)['headCenter'][1]; return lambda q: {**q, 'V': q['V'] + c}


def helmet(size=1024):
    from rider_a_helmet import FullFace; from rider_a_gear import Gear, Piece; import rider_a_kit as K
    J, E, F, b = base(); H = FullFace(); skull = mesh(lambda P: np.minimum(ellipsoid(P, (-.010, 0, -.010), (.096, .074, .112)), capsule(P, (-.012, 0, -.06), (-.05, 0, -.22), .052)), V(-.13, -.10, -.24), V(.12, .10, .13), .008)
    pk = H.peak_mesh(); Np = vnormals(*pk); f = pk[0][pk[1]]; up = unit(np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]))[:, 2] > .3; skin, wells, trim, inner = H.shell_mesh(); G = Gear([Piece('shell', H.skin, H.BOX, .0030, **skin, N=vnormals(skin['V'], skin['T']), reach=.0036, dirs=[(0, 0, 1), (0, 1, 0), (0, -1, 0), (1, 0, -.25), (-1, 0, .1)], small=.012, cull=False), Piece('wells', **wells, tone=.22, dens=.32, cull=False), Piece('trim', **trim, tone=.55, dens=.32, cull=False), Piece('liner', **inner, tone=.10, dens=.25, cull=False), Piece('peak', H.peak, H.PBOX, .0022, V=pk[0], T=pk[1][up], N=Np, reach=.0012, dirs=[(0, 0, 1)], small=.06, cull=False), Piece('under', V=pk[0], T=pk[1][~up], N=Np, dens=.40, dirs=[(0, 0, -1)], small=.06, cull=False), Piece('screw', H.screws, H.SBOX, .0012, 150, keep=2, reach=.0008, dens=.7, tone=.5, dirs=[(0, 1, 0), (0, -1, 0)], small=.1)], size, [skull], log=log, name='helmet', aod=.045)
    L, h, rough, metal = K.race_fullface(H, G, R_.number); q, _ = G.prim('PAINT_Helmet'); q = rigid(head_place(J, F)(q), {'head': 1}); put('part_helmet', dict(name='PAINT_Helmet', node='Helmet', prims=[q], img=G.images(L, h, rough, metal), nq=92)); log('helmet done', len(q['T']), 'triangles')


def goggles(size=1024):
    from rider_a_helmet import FullFace, Goggles, strap, lens; from rider_a_gear import Gear, Piece; import rider_a_kit as K
    J, E, F, b = base(); H = FullFace(); g = Goggles(); S, ang = strap(H, g, n=40, rows=5); r_, n_ = S.shape[:2]; out = np.stack([np.cos(ang), np.sin(ang), 0 * ang], 1); W_ = np.concatenate([[S[0] - out * .0020 + [0, 0, .0012]], S, [S[-1] - out * .0020 - [0, 0, .0012]]]); r_ += 2
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(S[r_ // 2 - 1], axis=0), axis=1))]); vv = np.concatenate([[-1.02], np.linspace(-1, 1, r_ - 2), [1.02]]); C = np.stack(np.broadcast_arrays(d[None], vv[:, None]), -1).reshape(-1, 2); I = np.arange(r_ * n_).reshape(r_, n_); Vs = W_.reshape(-1, 3)
    T = np.concatenate([np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:]], -1).reshape(-1, 3), np.stack([I[:-1, :-1], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 3)]); seam_ = [(I[i, n_ // 2], I[i + 1, n_ // 2]) for i in range(r_ - 1)]
    fr, bu, fo = g.meshes(); G = Gear([Piece('frame', **fr, dens=1.35, cull=False), Piece('buckle', **bu, cull=False), Piece('strap', V=Vs, T=T, N=vnormals(Vs, T), coord=C, seams=seam_), Piece('foam', **fo, tone=.12, dens=.4, cull=False)], size, [mesh(H.shell, *H.BOX, .0045), mesh(H.liner, *H.BOX, .006), lens(g)[:2]], log=log, name='goggles', aod=.03)
    L, h, rough = K.race_goggles(g, G, d[-1]); q, _ = G.prim('PAINT_Goggles'); at = head_place(J, F); q = rigid(at(q), {'head': 1}); X, T, N, az = lens(g, 40, (0, .45, .80, .95, 1.0)); t = step(-.034, .052, az[:, 1])[:, None]
    lo, mi, hi = V(1.0, .42, .10), V(.55, .12, .42), V(.05, .22, .70); c = np.where(t < .5, lo + (mi - lo) * t * 2, mi + (hi - mi) * (t * 2 - 1)); e = np.array([0, .45, .80, .95, 1.0]); c = c * .62; lq = rigid(at(dict(V=X, N=N, T=T, UV=None, COL=np.column_stack([c, 0 * t]), mat='M_Lens', opt=dict(rough=.07, metal=.95))), {'head': 1})
    put('part_goggles', dict(name='PAINT_Goggles', node='Goggles', prims=[q], img=G.images(L, h, rough))); put('part_lens', dict(name='M_Lens', node='Lens', prims=[lq])); log('goggles done', len(q['T']) + len(T), 'triangles')


def shoe_place(J, S, k):
    """Shoe space (left) → rider space."""
    o = J['foot' + S] - V(.074, 0, .101) * k; o[2] = 0; m = 1 if S == 'L' else -1; return lambda X: X * [k, k * m, k] + o


def shoes(size=1024):
    from rider_a_shoe import Shoe, BALL; from rider_a_gear import Gear, Piece; import rider_a_kit as K
    J, E, F, b = base(); S = Shoe(); k = b.s * R_.foot; plug = mesh(lambda P: np.minimum(S.sock(P), 9), V(0, -.06, .06), V(.14, .06, .22), .004); body = lambda P: np.minimum(S.upper(P), S.laces(P)); low = lambda P: np.minimum(S.low(P) + .0004, S.laces(P))
    up, tongue, sole = S.meshes(); up_f = lambda P: np.minimum(smax(S.outer(P), -(S.topline(P[:, 0]) - P[:, 2]), .0035), S.laces(P)); G = Gear([Piece('upper', up_f, S.BOX, .0030, **up, reach=.0060, cull=False), Piece('tongue', **tongue, cull=False)], size, [plug, mesh(S.sole, *S.BOX, .003)], log=log, name='shoes', aod=.03); L, h, rough = K.race_shoes(S, G); q, _ = G.prim('PAINT_Shoes')
    B = Gear([Piece('sole', S.sole, S.BOX, .0030, **sole, reach=.0050, cull=False)], 512, [mesh(low, *S.BOX, .003)], log=log, name='sole', aod=.02); r, _ = B.prim('M_Rubber'); gum = V(.47, .235, .085); r['COL'][:, :3] *= gum; r['opt'] = dict(rough=1.0, metal=0.0); im = B.images(None, None, .82); parts = []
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
        r1 = np.linalg.norm(ray_hit(fi, o, d, .09) - c, axis=1); r2 = np.linalg.norm(ray_hit(lg, o, d, .09) - c, axis=1) + grow; R2.append(c + d * (r1 * (1 - q) + r2 * q)[:, None])
    Y = np.concatenate(R2); T2 = tube(len(zs), A2); return Y, T2, vnormals(Y, T2), step(.106, .140, Y[:, 2] / k), np.repeat(np.arange(len(zs)), A2)


# ---- export -----------------------------------------------------------------------------------------------------------------
def collar(p, q, J, F):
    """Vertices of the collar and of the undershirt or scarf. Their first bone is the head with weight 0: bodygear.js presses the clothes flat under the gear,
    but leaves everything alone whose first bone is the head, so shoulder straps do not dent the collar."""
    from scipy.spatial import cKDTree
    if p is None or q['mat'] not in ('PAINT_Jersey', 'M_Body', 'M_Black') or p['name'] in ('part_soles', 'soles'): return None
    if q['mat'] == 'PAINT_Jersey':
        tp = get('cut')[1]; t = tp.rows[2]; X = p['low'][0][:len(tp.m.V)]; k = np.zeros(len(X), bool); r = [tp.T[i, j] for i in range(t + 1, t + tp.NC + 1) for j in range(tp.NH + 1)]; k[r] = True; k[[tp.m.mir[v] for v in r]] = True; return k[cKDTree(X).query(q['V'])[1]]
    X = gaiter_mesh(J, F, base()[3], folds=1.0 if R_.face == 'gaiter' else 0.0, up=(.016 if WHO == 'kaan' else .046 if R_.face == 'gaiter' else .014))[0]; k = cKDTree(X).query(q['V'])[0] < .0004; return k if k.any() else None


def export(path=OUT):
    from rider_a_glb import GLB; from rider_a_cast import extra_bones
    J, E, F = joints(R_); g = GLB(); XB, XP, XJ = extra_bones(R_, J); g.skeleton('Rider', BONES + XB, {**PARENT, **XP}, {**J, **XJ}); parts = [get(k) for k in (('part_top', 'part_trousers', 'part_gloves', 'part_shoes', 'part_soles', 'part_helmet', 'part_goggles', 'part_lens', 'part_neck') if WHO == 'kaan' else ('part_top', 'part_trousers', 'part_gloves', 'part_shoes', 'part_pads', 'part_helmet', 'part_goggles', 'part_lens', 'part_body')) if os.path.exists(os.path.join(CACHE, f'{R_.name}_{k}.pkl'))]; mats = {}
    for p in parts:
        pr = []
        for q in p['prims']:
            q = dict(q); stay = collar(p, q, J, F); im = q.get('img') or p.get('img') or {}
            if stay is not None: q['J'], q['W'] = np.array(q['J']), np.array(q['W'], float); w3 = q['W'][stay, :3]; q['J'][stay] = np.column_stack([np.full(stay.sum(), BONES.index('head')), q['J'][stay, :3]]); q['W'][stay] = np.column_stack([np.zeros(stay.sum()), w3 / w3.sum(1, keepdims=True)])
            if q['mat'] not in mats: o = q.get('opt') or p.get('opt') or {}; mats[q['mat']] = g.material(q['mat'], mask=(im['mask'], dict(lossless=True) if q['mat'].startswith('PAINT') and not p.get('lossy') else dict(quality=88)) if im.get('mask') is not None else None, normal=(im['normal'], dict(quality=p.get('nq', 84 if WHO == 'kaan' else 74))) if im.get('normal') is not None else None, orm=(im['orm'], dict(quality=80)) if im.get('orm') is not None else None, **{**dict(rough=1.0, metal=1.0 if 'orm' in im else 0.0), **o})
            q['mat'] = mats[q['mat']]; pr.append(q)
        tg = p.get('targets', ()); g.mesh(p.get('node', p['name'].replace('PAINT_', '')), pr, targets=tg)
    for n, (bone, loc, x, y) in empties(R_, J, F).items(): g.empty(n, bone, loc, x, y)
    g.j['scenes'][0]['extras'] = dict(rider=WHO); os.makedirs(os.path.dirname(path), exist_ok=True); s = g.save(path); log(path, s)


def headgear():
    import rider_a_cast as C; C.headgear(sys.modules[__name__])


def body():
    import rider_a_cast as C; C.body(sys.modules[__name__])


def pads():
    import rider_a_cast as C; C.pads(sys.modules[__name__])


STAGES = ['cut', 'trousers', 'top', 'bake_top', 'bake_trousers', 'gloves', 'shoes', *(('helmet', 'goggles', 'neck') if WHO == 'kaan' else ('headgear', 'body', *(['pads'] if R_.pads else []))), 'export']
if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    for s in [a for a in sys.argv[1:] if a not in CAST] or STAGES: log('==', s); globals()[s]()
