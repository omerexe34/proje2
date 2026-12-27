"""Folk, part 4: one picture for a whole person. The skin pictures (head, arm, eyes, mouth, hair; tools/human/paint.py) lie in the atlas point by point, the clothes are
cut into charts and laid around them; everything gets the soft dark of its corners from the finished figure.

    finish(name, parts, skins, tiles, rig, out, …)     parts: clothes (kit_crowd_bake.Part with .W), skins: folk_anatomy.Skin, tiles: {name: Tile}"""
import math, os, time
import numpy as np
import numba as nb
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
import folk_kit as FK
from folk_kit import RB, cosine, step
from kit_crowd_bake import Fine, Part, cull, lighten
from look import Look
F32 = np.float32


class Tile:
    """A square picture for a UV map of its own. color (S, S, 3) linear light, height in metres or None, rough, normal: fine normals in the axes of the figure (S, S, 3) or None ·
    flat: tangent space normals, for pictures that many meshes share (hair) · dark: how much of the soft corner darkening it takes · red: shadows on skin are warm ·
    soft: how far the fine normals go back to those of the light mesh · skin: 1 = the game lights it as skin · open_: less than 1 inside the mouth · deep: metres that it is drawn behind its place"""
    def __init__(s, color, height=None, rough=None, normal=None, flat=None, dark=1.0, red=False, solid=False, soft=0.0, skin=0.0, open_=1.0, deep=0.0): s.soft, s.skin, s.open_, s.deep = soft, skin, open_, deep; s.S = color.shape[0]; s.color, s.height, s.rough, s.normal, s.flat, s.dark, s.red, s.solid = np.asarray(color, F32), height, rough, normal, flat, dark, red, solid


@nb.njit(cache=True)
def _cells(uv, W, H, M):
    """Cells of a grid that the triangles touch (sampled at a third of a cell)."""
    for t in range(len(uv)):
        ax, ay, bx, by, cx, cy = uv[t, 0, 0], uv[t, 0, 1], uv[t, 1, 0], uv[t, 1, 1], uv[t, 2, 0], uv[t, 2, 1]; L = max(abs(ax - bx) + abs(ay - by), abs(bx - cx) + abs(by - cy), abs(cx - ax) + abs(cy - ay)); n = int(L * 3) + 1
        for i in range(n + 1):
            for j in range(n + 1 - i):
                u, v = i / n, j / n; x, y = int(ax + (bx - ax) * u + (cx - ax) * v), int(ay + (by - ay) * u + (cy - ay) * v)
                if 0 <= x < W and 0 <= y < H: M[y, x] = True


@nb.njit(cache=True)
def _place(O, ys, xs, h, w):
    """Lowest free place for a shape (its cells in random order) in the grid O → y, x or -1."""
    H, W = O.shape
    for y in range(H - h + 1):
        for x in range(W - w + 1):
            ok = True
            for k in range(len(ys)):
                if O[y + ys[k], x + xs[k]]: ok = False; break
            if ok: return y, x
    return -1, -1


def _grow(M): Q = np.zeros((M.shape[0] + 2, M.shape[1] + 2), bool); Q[1:-1, 1:-1] = M; R = Q.copy(); R[1:] |= Q[:-1]; R[:-1] |= Q[1:]; Q = R.copy(); R[:, 1:] |= Q[:, :-1]; R[:, :-1] |= Q[:, 1:]; return R


def lay(uvc, isl, tiles, covers, size, cell=4, say=print):
    """Places of the tiles and of the charts in one picture. uvc: charts at their true relative size (any place) · isl: chart per triangle · covers: {name: used points of the tile (S, S), row 0 = top}
    → uvc of the charts (v up), {name: (row from the top, column)}"""
    G = size // cell; O0 = np.zeros((G, G), bool); at = {}; rng = np.random.default_rng(1)
    def shape(M): ys, xs = np.nonzero(M); p = rng.permutation(len(ys)); return ys[p], xs[p]
    for n in sorted(covers, key=lambda q: -covers[q].shape[0]):
        C = covers[n]; S = C.shape[0]; m = int(math.ceil(S / cell)); P = np.zeros((m * cell, m * cell), bool); P[:S, :S] = C; M = _grow(P.reshape(m, cell, m, cell).any((1, 3))); ys, xs = shape(M); y, x = _place(O0, ys, xs, *M.shape); assert y >= 0, 'the skin pictures do not fit'; O0[y + ys, x + xs] = True; at[n] = ((y + 1) * cell, (x + 1) * cell)
    k = isl.max() + 1; charts = []; e = uvc[:, 1] - uvc[:, 0]; f = uvc[:, 2] - uvc[:, 0]; area = np.bincount(isl, np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) / 2, k)
    for i in np.argsort(-area):
        t = np.nonzero(isl == i)[0]
        if not len(t): continue
        p = uvc[t].reshape(-1, 2) * [1, -1]; best = None
        for a in np.radians(np.arange(0, 90, 6)):
            R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); q = p @ R.T; w = np.ptp(q, 0); b = w[0] * w[1]
            if best is None or b < best[0]: best = (b, q - q.min(0))
        q = best[1]; q = q if np.ptp(q[:, 0]) >= np.ptp(q[:, 1]) else np.stack([-q[:, 1], q[:, 0]], 1) - [[(-q[:, 1]).min(), 0]]; charts.append((t, q.reshape(-1, 3, 2)))
    free = (~O0).sum(); sc = math.sqrt(free * .93 / area.sum()); out = np.zeros_like(uvc)
    for turn in range(60):
        O = O0.copy(); ok = True; put = []
        for t, q in charts:
            best = None
            for r in range(4):
                p = q * sc; mx = p.reshape(-1, 2).max(0); p = p if r == 0 else np.stack([mx[1] - p[..., 1], p[..., 0]], 2) if r == 1 else mx - p if r == 2 else np.stack([p[..., 1], mx[0] - p[..., 0]], 2); w, h = int(p[..., 0].max()) + 1, int(p[..., 1].max()) + 1
                if w + 2 > G or h + 2 > G: continue
                M = np.zeros((h, w), bool); _cells(p, w, h, M); M = _grow(M); ys, xs = shape(M); y, x = _place(O, ys, xs, *M.shape)
                if y >= 0 and (best is None or y + M.shape[0] < best[0]): best = (y + M.shape[0], y, x, ys, xs, p)
                if len(t) < 8 and best: break
            if best is None: ok = False; break
            _, y, x, ys, xs, p = best; O[y + ys, x + xs] = True; put.append((t, p + [x + 1, y + 1]))
        if ok: break
        sc *= .965
    for t, p in put: out[t] = p / G                                              # cells, rows counted from the top
    out[..., 1] = 1 - out[..., 1]; say(f'atlas: {len(charts)} charts, {turn + 1} tries, {O.mean() * 100:.0f} % of the cells taken'); return out, at


def open_(F, names):
    """The scene for the corner darkening without some parts: both arms share one picture, and the watch of the left one would darken the right wrist as well."""
    w = [j for j, q in enumerate(F.parts) if q[2].name in names]
    if not w: return F.scene
    from trace import Scene; Q = F.scene.T[np.r_[~np.isin(F.own, w), np.ones(len(F.scene.T) - len(F.T), bool)]]; return Scene(Q.reshape(-1, 3), np.arange(3 * len(Q)).reshape(-1, 3), np.zeros((len(Q), 3)))


def shade(sc, P, N, row, col, isl, size, reach=.30, n=40):
    """Soft corner darkening, looked up for every fourth texel and brought back smoothly."""
    k = np.nonzero((row % 2 == 0) & (col % 2 == 0))[0]; a = FK.corner(sc, P[k], N[k], reach, n); h = size // 2; im, w = np.zeros((h, h), F32), np.zeros((h, h), F32); im[row[k] // 2, col[k] // 2] = a; w[row[k] // 2, col[k] // 2] = 1; im, w = gaussian_filter(im, 1.1), gaussian_filter(w, 1.1); b = im / np.maximum(w, 1e-3)
    if (w <= 1e-3).any(): i = distance_transform_edt(w <= 1e-3, return_distances=False, return_indices=True); b = b[i[0], i[1]]
    from scipy.ndimage import map_coordinates; return np.clip(map_coordinates(b, [row / 2., col / 2.], order=1, mode='nearest'), 0, 1)


def finish(name, parts, skins, tiles, rig, out, tris=11000, size=2048, limit=(900000, 900000), extras=None, ao=.85, say=print, weight=None, lo=60, calm=False):
    t0 = time.time(); tell = lambda *a: say(f'{name}:', *a, f'{time.time() - t0:.0f} s'); solid = []
    for k in skins: q = Part('skin', k.V, k.T, k.V, None, 0, avg=(.45, .30, .22)); solid.append(q)
    cull(parts + solid, near=.10)
    for p in parts:
        if getattr(p, 'whole', False): p.cv, p.ct, p.ck = p.V, p.T, np.full(len(p.V), .5)
        if len(p.ct): t = FK.pieces(p.cv, p.ct, .0012 if p.name in ('inside', 'leg', 'collar') else .0004); u, j = np.unique(t, return_inverse=True); p.cv, p.ct, p.ck = p.cv[u], j.reshape(-1, 3), p.ck[u]
    L = []
    for v, t, i in lighten(parts, tris):
        t = FK.pieces(v, t, .0004); u, j = np.unique(t, return_inverse=True)
        if len(t): L.append((v[u], j.reshape(-1, 3), i))
    Vl, Tl, own, o = [], [], [], 0
    for v, t, i in L: Vl.append(v); Tl.append(t + o); own.append(np.full(len(t), i)); o += len(v)
    Vl, Tl, own = np.concatenate(Vl), np.concatenate(Tl), np.concatenate(own); e = Vl[Tl]; ok = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1) > 1e-9; Tl, own = Tl[ok], own[ok]; Nl = FK.vnormals(Vl, Tl); q_ = ~(np.linalg.norm(np.nan_to_num(Nl), axis=1) > .5); Nl[q_] = (0, 0, 1); tell(len(Tl), 'triangles of cloth,', {p.name + str(i): int((own == i).sum()) for i, p in enumerate(parts)}, sum(len(k.T) for k in skins), 'of skin and hair')
    fn = np.cross(*(Vl[Tl][:, k] - Vl[Tl][:, 0] for k in (1, 2))); fn /= np.linalg.norm(fn, axis=1, keepdims=True); d = np.array([p.dens for p in parts])[own]; d = d * weight(own, Vl[Tl].mean(1), fn) if weight else d; group = np.array([getattr(p, 'sheet', 0) for p in parts])[own]; cn = Vl[Tl].mean(1)
    for i, p in enumerate(parts):                                                    # pieces of a garment are laid out like its cutting pattern: panels
        if getattr(p, 'panel', None) is not None: m = own == i; group[m] = p.panel(cn[m]) + 10 * i
        else: group[own == i] = 10 * i
    lab, S = FK.charts(Vl, Tl, own, limit=74.0, group=group); u, lab = unroll(Vl, Tl, lab, S, d, say=tell, own=own)
    # ---- the skin: which points of the tiles are used
    first = {}; [first.setdefault(k.tile, k) for k in skins]; covers = {}
    for n, k in first.items():
        S_ = tiles[n].S
        if tiles[n].solid: covers[n] = np.ones((S_, S_), bool); continue
        C = np.zeros((S_, S_), bool)
        for q in skins:
            if q.tile == n: idm, _ = RB.N.raster(q.uvc, S_, S_); C |= (idm >= 0)[::-1]
        covers[n] = distance_transform_edt(~C) < 4.5
    uvc, at = lay(u, RB.islands(Tl, u), tiles, covers, size, say=tell); tell('laid out')
    def tuv(k): S_ = tiles[k.tile].S; r0, c0 = at[k.tile]; q = np.array(k.uvc); return np.stack([(c0 + q[..., 0] * S_) / size, 1 - (r0 + (1 - q[..., 1]) * S_) / size], 2)
    # ---- one atlas for clothes and for the first mesh of every tile that is baked
    baked = [k for n, k in first.items() if tiles[n].flat is None]; twin = [k for k in skins if not any(k is b for b in baked)]; nC, tC = len(Vl), len(Tl); VV, TT, NN, UU, OO, o = [Vl], [Tl], [Nl], [uvc], [own], nC
    for i, k in enumerate(baked): VV.append(k.V); TT.append(k.T + o); NN.append(k.N); UU.append(tuv(k)); OO.append(np.full(len(k.T), len(parts) + i)); o += len(k.V)
    VA, TA, NA, UA, OA = (np.concatenate(a) for a in (VV, TT, NN, UU, OO)); A = RB.Atlas(size, VA, TA, NA, UA); FN = np.cross(*(VA[TA][:, k] - VA[TA][:, 0] for k in (1, 2))); FN /= np.linalg.norm(FN, axis=1, keepdims=True) + 1e-20; bad = ~np.isfinite(A.N).all(1); A.N[bad] = FN[A.t][bad]; A.U, A.W = np.nan_to_num(A.U), np.nan_to_num(A.W); n = len(A.t); ow = OA[A.t]; tell(n, 'texels')
    look = Look('balat'); look.lamps = None; s_ = 6.0; ground = np.array([(-s_, -s_, -9), (s_, -s_, -9), (s_, s_, -9.0)]), np.array([(0, 1, 2)]); F = Fine([type('M', (), dict(parts=parts + solid))()], np.zeros((1, 3)), ground, look); tell('fine surfaces')
    c, h, ro, X, Nf, dark = np.zeros((n, 3), F32), np.zeros(n, F32), np.full(n, .8, F32), A.P.astype(F32), A.N.astype(F32), np.ones(n, F32); warm = np.zeros(n, bool); floor = np.full(n, .10, F32); z = np.nonzero(ow < len(parts))[0]
    tri, b = F.find(A.P[z].astype(F32), A.N[z].astype(F32), FN[A.t[z]].astype(F32), ow[z], reach=.03); X[z] = np.einsum('ij,ijk->ik', b, F.V[F.T[tri]]); Q_ = np.einsum('ij,ijk->ik', b, F.N[F.T[tri]]); Q_ /= np.linalg.norm(Q_, axis=1, keepdims=True) + 1e-12; Nf[z] = np.where(((Q_ * A.N[z]).sum(1) < .1)[:, None], A.N[z], Q_); po = F.own[tri]; px = A.px; gx = np.zeros((n, 3), F32); gx[z] = F.look_up.N[tri]; tell('fine points found')
    for j, (_, i, p, b0) in enumerate(F.parts):
        w = np.nonzero(po == j)[0]
        if not len(w) or i >= len(parts): continue
        tt = F.T[tri[w]] - b0; f = (lambda a: np.einsum('ij,ij...->i...', b[w], np.asarray(a)[tt])); Q = f(p.Q) if not isinstance(p.Q, dict) else {q: f(a) for q, a in p.Q.items()}; y = z[w]; R_ = []
        if getattr(p, 'calm', None): k_ = np.asarray(p.calm(Q), F32)[:, None]; e = Nf[y] * (1 - k_) + A.N[y] * k_; Nf[y] = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)          # a band that is to lie flat: the rolls of the fine cloth are not drawn on it, only its ribs
        N_ = Nf[y]; T_ = np.cross(N_, (.3, .5, .81)); T_ /= np.linalg.norm(T_, axis=1, keepdims=True) + 1e-9
        for e in ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)): J = (T_ * e[0] + np.cross(N_, T_) * e[1]) * px; q_ = dict(Q, P=Q['P'] + J) if isinstance(Q, dict) else Q + J if Q.shape[1] == 3 else Q; R_.append(p.colour(q_, X[y], N_))
        c[y], h[y], ro[y] = (sum(np.asarray(r[k], F32) for r in R_) / 4 for k in range(3)); floor[y] = getattr(p, 'floor', .16)
    tell('clothes painted')
    for i, k in enumerate(baked):
        y = np.nonzero(ow == len(parts) + i)[0]; t = tiles[k.tile]; r0, c0 = at[k.tile]; r, q = np.clip(size - 1 - A.row[y] - r0, 0, t.S - 1), np.clip(A.col[y] - c0, 0, t.S - 1); c[y] = t.color[r, q]; gx[y] = A.N[y]; dark[y] = t.dark; warm[y] = t.red
        if t.height is not None: h[y] = t.height[r, q]
        ro[y] = t.rough[r, q] if t.rough is not None else (k.rough[TA[A.t[y]] - TA[OA == len(parts) + i].min()] * A.b[y]).sum(1)
        if t.normal is not None: m = t.normal[r, q]; m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9); m = m * (1 - t.soft) + A.N[y] * t.soft; m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9); Nf[y] = np.where(((m * A.N[y]).sum(1) < .2)[:, None], A.N[y], m)
    nn = A.bump(Nf.astype(float), h.astype(float)); a = shade(open_(F, ('watch',)), X + gx * 6e-4, Nf, A.row, A.col, A.isl, size); tell('corners'); a = np.clip(1 - ao * dark * (1 - np.clip(a * 1.05, 0, 1)), floor, 1); tint = a[:, None] ** np.where(warm[:, None], np.array([(.60, 1.03, 1.14)]), np.array([(.95, 1.0, 1.03)])); rgb = np.clip(c * tint, .002, .92); srgb = np.where(rgb < .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055)
    ims = []; tn = A.tangent(nn)
    if calm: tn = jaw(A, tn, ow == len(parts) + next(i for i, k in enumerate(baked) if k.tile == 'head'), X, np.median(np.concatenate([k.V for k in skins if k.tile in ('teeth', 'mouth', 'tongue')]), 0))
    for v, s in ((srgb, 0), (tn * [.5, .5, 0] + [.5, .5, 1.0], 1)):
        im = np.zeros((size, size, 3), F32); m = np.zeros((size, size), bool); im[size - 1 - A.row, A.col] = v; m[size - 1 - A.row, A.col] = True
        for q in {k.tile for k in twin}:
            t = tiles[q]
            if t.flat is None: continue
            r0, c0 = at[q]; w = t.color if s == 0 else t.flat; w = np.where(w < .0031308, w * 12.92, 1.055 * np.maximum(w, 1e-6) ** (1 / 2.4) - .055) if s == 0 else w * [1, 1, 0] + [0, 0, 1.]; im[r0:r0 + t.S, c0:c0 + t.S] = w; m[r0:r0 + t.S, c0:c0 + t.S] = True
        i = distance_transform_edt(~m, return_distances=False, return_indices=True); im = np.nan_to_num(im[i[0], i[1]]); ims.append(Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)))
    q1, b1 = FK.quality(ims[0], limit[0], lo=lo, hi=90); q2, b2 = FK.quality(ims[1], limit[1], lo=lo, hi=88); cl = ow < len(parts); tell(f'clothes {1 / math.sqrt(float(np.mean(np.linalg.norm(np.cross(A.gu[cl], A.gv[cl]), axis=1)))) * size ** 0 / size * 1e3 if cl.any() else 0:.2f} mm per texel, {n / size / size * 100:.0f} % used, colour {len(b1) // 1024} KB (q {q1}), normals {len(b2) // 1024} KB (q {q2})')
    # ---- weights, roughness per point, faces
    r_ = np.bincount(TA[A.t].ravel(), np.repeat(ro, 3) * A.b.ravel(), len(VA)) / np.maximum(np.bincount(TA[A.t].ravel(), A.b.ravel(), len(VA)), 1e-6); rough = np.where(r_ > 0, r_, .8); W = np.zeros((nC, len(rig.names))); deep = np.zeros(nC); o = 0
    for v, t, i in L: p = parts[i]; K_ = cKDTree(p.V); W[o:o + len(v)] = FK.near_w(K_, p.W, v); deep[o:o + len(v)] = 0 if getattr(p, 'deep', None) is None else p.deep[K_.query(v)[1]]; o += len(v)
    import folk_skin as SK; W = SK.follow(Vl, Tl, SK.soften(Vl, Tl, W, rig.names), rig.names, np.clip(deep / .06, 0, 1)); names = sorted({q for k in skins for q in k.morph}, key=lambda q: ('shout', 'laugh', 'frown', 'lift', 'blink', 'gripL', 'gripR').index(q)); every = baked + twin; Ws, deeps, Vs, Ns, Ts, Us, Rs, o = [W], [deep], [Vl], [Nl], [Tl], [uvc], [rough[:nC]], nC; ob = nC; Ss, Os = [np.zeros(nC)], [np.ones(nC)]
    for k in every:
        Ss.append(np.full(len(k.V), tiles[k.tile].skin)); Os.append(np.full(len(k.V), tiles[k.tile].open_)); Ws.append(k.W); deeps.append(np.full(len(k.V), float(tiles[k.tile].deep))); Vs.append(k.V); Ns.append(k.N); Ts.append(k.T + o); Us.append(tuv(k)); isb = any(k is b for b in baked); t = tiles[k.tile]
        if isb: Rs.append(rough[ob:ob + len(k.V)] if t.rough is not None else k.rough); ob += len(k.V)
        elif t.rough is not None and k.tile in first and len(first[k.tile].V) and t.flat is None: f = next(i for i, b in enumerate(baked) if b is first[k.tile]); s0 = nC + sum(len(b.V) for b in baked[:f]); fu, tu = np.zeros((len(first[k.tile].V), 2)), np.zeros((len(k.V), 2)); fu[first[k.tile].T] = first[k.tile].uvc; tu[k.T] = k.uvc; Rs.append(rough[s0:s0 + len(fu)][cKDTree(fu).query(tu)[1]])
        else: Rs.append(k.rough)
        o += len(k.V)
    W, deep, V_, N_, T_, U_, R_ = (np.concatenate(a) for a in (Ws, deeps, Vs, Ns, Ts, Us, Rs)); mo = {q: (np.zeros_like(V_), np.zeros_like(V_)) for q in names}; o = nC
    for k in every:
        for q, (dP, dN) in k.morph.items(): mo[q][0][o:o + len(k.V)] = dP; mo[q][1][o:o + len(k.V)] = dN
        o += len(k.V)
    vi, uv, T2 = RB.split(V_, T_, U_); mo = [(q, a[vi], b[vi]) for q, (a, b) in mo.items()]; ex = dict(extras or {}); r = FK.write(out, rig, V_[vi], N_[vi], uv, W[vi], R_[vi], T2, (b1, b2), ex, deep=deep[vi], morphs=mo, soft=np.concatenate(Ss)[vi], open_=np.concatenate(Os)[vi]); tell(f'{len(T2)} triangles, {len(vi)} points, {r // 1024} KB'); return ims


def jaw(A, t, on, X, c, s=8.0):
    """The relief of chin and jaw without its broad waves: in the light of the sky they drew brown spots on a smooth cheek. Pores, lips and wrinkles stay. t: relief per texel, on: the head, c: middle of the mouth."""
    y, z = X[:, 2] - c[2], np.abs(X[:, 1] - c[1]); st = lambda a, b, x: (lambda q: q * q * (3 - 2 * q))(np.clip((x - a) / (b - a), 0, 1)); k = on & (y > -.10) & (y < .03) & (X[:, 0] > -.02); m = A.image(k.astype(F32)); w = np.where(k, np.maximum(st(-.012, -.022, y), st(.034, .046, z) * st(.022, .004, y)), 0)
    w = np.minimum(gaussian_filter(A.image(w), 3), m) * .97; low = np.stack([gaussian_filter(A.image(np.where(k, t[:, i], 0)), s) for i in (0, 1)], 2) / (gaussian_filter(m, s)[..., None] + 1e-6); t = t.copy(); t[:, :2] -= (low * w[..., None])[A.row, A.col]; f = w[A.row, A.col] > .01; t[f, 2] = np.sqrt(np.clip(1 - (t[f, :2] ** 2).sum(1), .05, 1)); return t


def by_part(V_, T, S, own):
    """Every part is laid flat by itself: a piece that cannot be solved spoils the sizes of its own part only (all of them were cut into small bits before)."""
    u = np.zeros((len(T), 3, 2)); s = np.sort(np.asarray(S), 1); s = s[:, 0] * len(V_) + s[:, 1]
    for g in np.unique(own): m = np.nonzero(own == g)[0]; w, j = np.unique(T[m], return_inverse=True); j = j.reshape(-1, 3); e = np.unique(np.sort(np.concatenate([j[:, [0, 1]], j[:, [1, 2]], j[:, [2, 0]]]), 1), axis=0); e = e[np.isin(w[e[:, 0]] * len(V_) + w[e[:, 1]], s)]; u[m] = RB.unwrap(V_[w], j, e, 2048, pack=False)
    return u


def unroll(V_, T, lab, S, scale, say=print, own=None):
    """Lays the charts flat at their true size (metres x scale); those that could not be solved (rings, tubes) are cut again by the way their triangles look."""
    P = V_[T]; c = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); A = np.linalg.norm(c, axis=1) + 1e-14
    for _ in range(4):
        own = np.zeros(len(T), int) if own is None else own; u = by_part(V_, T, S, own); a = (u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 2, 0] - u[:, 0, 0]) * (u[:, 1, 1] - u[:, 0, 1]); n = lab.max() + 1; q = np.bincount(lab, np.abs(a), n) / np.maximum(np.bincount(lab, A, n), 1e-14); f = np.bincount(lab, np.maximum(-a, 0), n) / (np.bincount(lab, np.abs(a), n) + 1e-20); of = np.zeros(n, int); of[lab] = own; ok = np.isfinite(q) & (q > 0); m = np.array([np.median(q[ok & (of == g)]) if (ok & (of == g)).any() else 1. for g in range(of.max() + 1)])[of]; bad = (np.bincount(lab, minlength=n) > 1) & (~np.isfinite(q) | (q < .2 * m) | (q > 5 * m) | (np.minimum(f, 1 - f) > .04))
        if not bad.any(): break
        k = np.abs(c / A[:, None]).argmax(1); k = k * 2 + (np.take_along_axis(c, k[:, None], 1)[:, 0] > 0); _, lab = np.unique(np.where(bad[lab], lab * 6 + k, lab * 6), return_inverse=True); E = {}; say(int(bad.sum()), 'charts cut again')
        for t, g in enumerate(T.tolist()):
            for x, y in ((g[0], g[1]), (g[1], g[2]), (g[2], g[0])): E.setdefault((x, y) if x < y else (y, x), []).append(t)
        S = [e for e, l in E.items() if len(l) != 2 or lab[l[0]] != lab[l[1]]]
    isl = RB.islands(T, u); k = np.sqrt(np.bincount(isl, A) / np.maximum(np.bincount(isl, np.abs(a)), 1e-14)); sc = np.bincount(isl, scale * A) / np.bincount(isl, A); U = u * (k * sc)[isl][:, None, None]
    for i in range(isl.max() + 1):                                                   # a piece that came out much longer than it is (it would make everything else small) is laid flat as it is seen from the front
        t = np.nonzero(isl == i)[0]; long, true = np.ptp(U[t].reshape(-1, 2), 0).max() / sc[i], np.linalg.norm(np.ptp(P[t].reshape(-1, 3), 0))
        if not long < 3.6 * true: w = c[t].sum(0); w = w / (np.linalg.norm(w) + 1e-20); x = np.cross(w, (.3, .5, .81)); x /= np.linalg.norm(x); U[t] = np.stack([P[t] @ x, P[t] @ np.cross(w, x)], -1) * sc[i]; say(f'piece {i} laid flat: {len(t)} triangles, {long * 1e3:.0f} mm instead of {true * 1e3:.0f}')
    return U, lab
