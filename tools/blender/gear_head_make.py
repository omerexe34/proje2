"""From the fields of a helmet (gear_head_forms.py) to the finished item: dense mesh with exact normals, light mesh that keeps them, atlas and maps of the painted parts,
black parts on the shared trim sheet, meshes in the depth of the vents, screws, webbing; and the goggle strap that lies in the channel of the shell."""
import time
from gear_head_base import *
from gear_head_sdf import Rays, bump, cast, drop_bits, raster, spread, unwrap
from gear_head_build import Kit, Helmet, badge, join, knob, latch, plug, tile, twill
from gear_head_shells import grow
import gear_head_field as fl
from gear_head_field import many
import gear_head_forms as forms

STEP = dict(shell=.95, bar=1.0, peak=1.0, foam=1.5, duct=1.0, tray=1.1, trim=1.1); STRIP = dict(duct='grain', tray='grain', trim='rubber')


class Atlas:
    """Light mesh, unwrapped; every texel knows its triangle, place, normal and the frame in which its normal map is read."""
    def __init__(s, P, N, F, part, size):
        s.size = size; s.P, s.N, s.uv, s.F, s.k = unwrap(P, F, N[F], size); T, B = raster(s.uv, s.F, size); s.on = T >= 0; j, i = np.nonzero(s.on); s.ji = j, i; t, b = T[j, i], B[j, i].astype(float); f = s.F[t]; s.part = part[t]
        s.X = np.einsum('ni,nij->nj', b, s.P[f]); M = s.M = unit(np.einsum('ni,nij->nj', b, s.N[f])); e1, e2 = s.P[f[:, 1]] - s.P[f[:, 0]], s.P[f[:, 2]] - s.P[f[:, 0]]; d1, d2 = s.uv[f[:, 1]] - s.uv[f[:, 0]], s.uv[f[:, 2]] - s.uv[f[:, 0]]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; det = np.where(np.abs(det) < 1e-12, 1e-12, det)[:, None]
        Tx, Bx = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det, (e2 * d1[:, :1] - e1 * d2[:, :1]) / det; s.Tn, s.Bn = unit(Tx - M * np.sum(Tx * M, 1, keepdims=True)), unit(Bx - M * np.sum(Bx * M, 1, keepdims=True))

    def image(s, v): a = np.zeros((s.size, s.size) + np.shape(v)[1:], np.float32); a[s.ji] = v; return spread(a, s.on)
    def normal(s, N): A = np.stack([s.Tn, -s.Bn, s.M], -1); q = np.linalg.solve(A + np.eye(3) * 1e-9, N[..., None])[..., 0]; q[:, 2] = np.maximum(q[:, 2], .1); return s.image(unit(q) * .5 + .5)


class Made:
    """One helmet. Result: .mesh, .mats()"""
    def __init__(s, name, quick=False, size=1024):
        t0 = time.time(); say = lambda *a: print('  %5.1f' % (time.time() - t0), *a, flush=True); s.H = H = forms.load(name); body = many(H.body); hi = {}; PN = [n for n in ('shell', 'bar', 'peak') if n in H.PARTS]
        for n in H.PARTS: hi[n] = drop_bits(*fl.dense(many(getattr(H, n)), STEP[n] * (1.5 if quick else 1.0))); say(n, len(hi[n][2]))
        kit = Kit(many(H.smooth)); black = Mesh(); s.black(kit, black, body); occ = [(P, F) for P, _, F in hi.values()]; see = Rays(occ + ([(black.P, black.F)] if len(black.F) else [])); jobs = []; say('rays')
        for n, (P, N, F) in hi.items():                       # what nobody can see goes first
            inner = np.zeros(len(P), bool) if n not in PN else np.abs(P[:, 2]) > 1e9; v = Helmet.sky(see, P, N, 28) > .004
            for _ in range(4): f = v[F].any(1); v[F[f].ravel()] = True
            k = v[F].any(1); u, inv = np.unique(F[k], return_inverse=True); p, q, f = P[u], N[u], inv.reshape(-1, 3); w = np.ones(len(p))
            if n == 'peak': w = 1 + .8 * (p[:, 0] > H.SPAN - 34) + .4 * (H_edge(H)(p) > -9)
            if n in ('shell', 'bar'): d = many(H.over if n == 'bar' else H.body)(p); w = np.where(d < -2.5, .45, 1.0) * (1 + .7 * (many(near_port(H))(p) < 15) * (d > -2.5))
            jobs.append(dict(P=p, N=q, F=f, W=w, tris=int(H.TRIS[n] * (.5 if quick else 1)), nw=.7 if n in PN else .35, err=9.0)); say(n, 'seen %d%%' % (100 * k.mean()))
        lo = dict(zip(hi, fl.light(jobs))); P, N, F, part = [], [], [], []; o = 0
        for n in PN:
            p, q, f = lo[n]; sk = many(dict(shell=H.body, bar=H.over, peak=H.skin)[n]); c = p[f].mean(1); inn = (sk(c) < -(2.0 if n == 'peak' else 3.4)) & (np.sum(unit(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])) * sk.slope(c, .5), 1) < -.25)
            if inn.any(): lo[n + '_in'] = p, q, f[inn]; f = f[~inn]; u, v = np.unique(f, return_inverse=True); p, q, f = p[u], q[u], v.reshape(-1, 3)
            P.append(p); N.append(q); F.append(f + o); part += [n] * len(f); o += len(p)
        P, N, F, part = np.vstack(P), np.vstack(N), np.vstack(F), np.array(part); A = s.atlas = Atlas(P, N, F, part, size); say('atlas %.2f px/mm, %d%% filled' % (A.k, 100 * A.on.mean())); X, M = A.X.copy(), A.M.copy()
        for n in PN:
            i = np.nonzero(A.part == n)[0]; x, m = fl.drop(many(getattr(H, n)), X[i], 4, reach=1.5); ok = (np.sum(m * M[i], 1) > .35) & (np.linalg.norm(x - X[i], axis=1) < 3); X[i] = np.where(ok[:, None], x, X[i]); M[i] = np.where(ok[:, None], m, M[i]); j = i[~ok]
            if len(j): sk = many(dict(shell=H.body, bar=H.over, peak=H.skin)[n]); near_ = np.abs(sk(X[j])) < 3.4; x, m = fl.drop(sk, X[j], 5, reach=4.0); ok = near_ & (np.sum(m * M[j], 1) > .4) & (np.linalg.norm(x - X[j], axis=1) < 4.5); X[j] = np.where(ok[:, None], x, X[j]); M[j] = np.where(ok[:, None], m, M[j])          # a light triangle that cuts through a thin plate: back to the outer side, otherwise it sees nothing but the plate and gets black
        col, rough, weave = forms.paint(H, X, M, A.part, A.k, body); Mn = M
        if H.WEAVE: tone, relief, gloss = twill(X, M); Mn = bump(lambda p: relief(p) * weave, X, M); rough = np.where(weave > .5, gloss, rough); col = np.c_[col, 1 - .6 * tone * weave]
        ao = np.ones(len(X))
        if not quick:
            from scipy import ndimage as nd
            sub = (A.ji[0] + A.ji[1]) % 2 == 0; ao[sub] = Rays(occ + ([(black.P, black.F)] if len(black.F) else [])).ao(X[sub], M[sub], 64, 70.0, .7); img, on = np.zeros((size, size)), np.zeros((size, size)); j, i = A.ji; img[j[sub], i[sub]] = ao[sub]; on[j[sub], i[sub]] = 1; ao = (nd.gaussian_filter(img, 1.0) / np.maximum(nd.gaussian_filter(on, 1.0), 1e-3))[j, i]; say('occlusion')
        ao = (.08 + .92 * np.clip(ao, 0, 1) ** 1.4) * (1 - .34 * sstep(.05, -.75, M[:, 1])); s.maps = dict(mask=A.image(col), orm=np.stack([A.image(ao), A.image(rough), 0 * A.image(ao)], -1), normal=A.normal(Mn)); m = Mesh(); m.add(A.P, A.N, A.F, 'PAINT', A.uv)
        # ---- black parts
        B = Mesh(); hole = many(near(H))
        for n in list(lo):
            if n in PN: continue
            p, q, f = lo[n]; c = p[f].mean(1); st = np.full(len(f), STRIP.get(n, 'grain' if n.endswith('_in') else 'rubber'), object)
            if n == 'foam': d, h = body(c), hole(c); st = np.where(h < 5, 'dark', 'pad')
            for g in np.unique(st.astype(str)): k = st == g; X_, _, U, F_ = tile(p, None, f[k], g); B.add(X_, q[f[k]].reshape(-1, 3), F_, 'BLACK', U)
        B = join(B); B.merge(black); B.merge(kit.mi.clean().orient()); cent = Mesh().merge(kit.mc.clean().orient()).merge(kit.mc2.clean().orient())
        if not quick:
            R = Rays(occ)
            for q in (B, cent):
                if len(q.F): q.C = q.C * (.08 + .92 * R.ao(q.P, q.N, 80, 70.0, .8) ** 1.1)[:, None]
        d = body(B.P); B.C = B.C * (1 - .45 * sstep(-10, -20, d) * (hole(B.P) < 4))[:, None]; full = Mesh().merge(m).merge(m.mirrored()).merge(B).merge(B.mirrored()).merge(cent); s.mesh = full.clean(); say('tris', s.mesh.tris, 'paint', 2 * len(m.F), 'black', 2 * len(B.F) + len(cent.F))

    def black(s, kit, m, body):
        """Meshes, screws, webbing."""
        H = s.H
        for r in H.raw['HOLES']:
            if r[2] == 1: m.merge(netting(body, grow(r[1], 2.5), r[0], r[4] + 9.0 if r[3] > 0 else 14.0))
        if 'peak' in H.PARTS: x, n = H.PIV[:3], H.PIV[3:]; knob(kit.mi, x + n * 1.5, n, 9.0, 2.0, segs=18)
        if H.BADGE: badge(kit.mc, body, *H.BADGE)
        on = lambda xy: (lambda q: (q[0], unit(grad3(body, q))[0]))(cast(body, 'side', [xy]))
        if H.SNAP: plug(kit.mi, *on(H.SNAP), segs=14)
        if 'bar' in H.PARTS: ov = many(H.over); f = lambda xy: (lambda q: (q[0], unit(grad3(ov, q))[0]))(cast(ov, 'side', [xy])); knob(kit.mi, *f(H.HINGE), 7.5, 1.8, 20.0, segs=16); latch(kit.mi, *f(H.LATCH))
        if H.KIND == 2: kit.y_straps((40, 56), (-64, -4), (-2, -60)); kit.retention(y=-48, dial=-91)
        else: kit.chin_strap([(6, -88, 86), (16, -104, 78), (31, -119, 60), (43, -129, 31), (46, -131.5, 0)], 21, **(dict(ring_at=.42) if H.name in ('yaris', 'karbon', 'retro') else dict(buckle=.45)))

    def mats(s):
        from gear_head_glb import Tex
        q = s.maps; qo, qn = s.H.raw.get('QUALITY', (88, 90)); return {'PAINT': dict(name='PAINT_Helmet', map=Tex(q['mask'], name='helmet_mask'), orm=Tex(q['orm'], lossless=False, quality=qo, name='helmet_orm'), normal=Tex(q['normal'], lossless=False, quality=qn, name='helmet_normal'), rough=1.0, metal=1.0, ao=True)}


def netting(F, poly, view, depth, st=11.0, shade=.5):
    """Hexagonal mesh behind an opening, `depth` mm below the surface F: a grid of squares over the outline (its border lies hidden behind the walls), laid on the trim sheet in bands."""
    Q = round_poly([(max(0.0, a), b) for a, b in poly] if view in ('rear', 'front') else [(a, max(0.0, b)) for a, b in poly] if view == 'top' else poly, 0, step=1.0); h = 7.22 * 3.9; lo, hi = Q.min(0), Q.max(0); nu, nv = int(np.ceil((hi[0] - lo[0]) / st)), max(1, int(np.ceil((hi[1] - lo[1]) / h))) * max(1, int(round(h / st))); sv = h / max(1, int(round(h / st)))
    U, V = np.meshgrid(lo[0] + np.arange(nu + 1) * st, lo[1] + np.arange(nv + 1) * sv); W = np.stack([U.ravel(), V.ravel()], 1); T = grid_faces(nv + 1, nu + 1); c = W[T].mean(1); near = inside(Q, c) | (poly_dist(Q, c) < st * .5); T = T[near]; G = lambda p: F(p) + depth; W = np.maximum(W, [0, -1e9]) if view in ('rear', 'front') else np.maximum(W, [-1e9, 0]) if view == 'top' else W
    if view != 'round': P = cast(G, view, W)
    else:
        a = W[:, 0] / 135.0; D = np.c_[-np.cos(a), 0 * a, np.sin(a)]; O = np.c_[np.full(len(W), -12.0), W[:, 1], 0 * a]; l, r = np.zeros(len(W)), np.full(len(W), 200.0)
        for _ in range(30): m = (l + r) / 2; q = G(O + D * m[:, None]) < 0; l = np.where(q, m, l); r = np.where(q, r, m)
        P = O + D * l[:, None]
    N = unit(F.slope(P, .5)); m = Mesh(); band = np.floor((W[T].mean(1)[:, 1] - lo[1]) / h); v = W[T][:, :, 1] - (lo[1] + band * h)[:, None]
    m.add(P[T].reshape(-1, 3), N[T].reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3), 'BLACK', np.stack([W[T][:, :, 0] / 100, (30.6 + h - v) / SHEET_H], -1).reshape(-1, 2)); m.C = m.C * shade; return join(m.orient())


def grad3(f, P): return f.slope(P, .3)


def shade(m, others=(), rays=64, dist=40.0):
    """Visibility of the corners of a finished item, against itself and others."""
    return Rays([(q.P, q.F) for q in (m, *others)], mirror=False).ao(m.P, m.N, rays, dist, .6)


def H_edge(H):
    ns = dict(H.__dict__); exec('@jit\ndef rim(x, y, z): return max(poly(x, z, PLAN), poly(x, y, SIDE))\n', ns); return many(ns['rim'])


def near_port(H):
    ns = dict(H.__dict__); exec('@jit\ndef eye(x, y, z): return port(x, y)\n', ns); return ns['eye']


def near(H):
    """Distance to the nearest opening of the helmet as a field."""
    ns = dict(H.__dict__); exec('@jit\ndef near(x, y, z): return min(holes(x, y, z, 0)[0], holes(x, y, z, 1)[0])\n', ns); return ns['near']


# ------------------------------------------------------------------------------------------------------------------ goggle strap
def band(H, w=45.0, at=66.0):
    """Elastic band from the outrigger round the shell, lying in its channel: one layer behind, two layers in front of the slider at the arc `at` (mm from the back centre), where the stitched end of the upper layer shows."""
    from gear_head_soft import A_, ROW, SCALE_S
    F = many(H.wrap); T = H.LINE; yf = lambda a: np.interp(a, T[0] + np.arange(len(T) - 2), T[2:]); top, bot = ROW['R']; m = Mesh(); lip = 0.0 if H.DEEP > 0 else .2

    def on(a, v, o):                                           # point of the band: arc, across, height above the shell
        a, v, o = np.broadcast_arrays(np.asarray(a, float), np.asarray(v, float), np.asarray(o, float)); sh = a.shape; a, v, o = a.ravel(), v.ravel(), o.ravel(); t = a / 135.0; D = np.c_[-np.cos(t), 0 * t, np.sin(t)]; O = np.c_[np.full(len(t), -12.0), yf(a) + v, 0 * t]; lo, hi = np.full(len(t), 30.0), np.full(len(t), 260.0)
        for _ in range(26): c = (lo + hi) / 2; q = F(O + D * c[:, None]) < 0; lo = np.where(q, c, lo); hi = np.where(q, hi, c)
        P = O + D * lo[:, None]; N = F.slope(P, 3.0); N[a < 1e-6, 2] = 0; N = unit(N); P = P + N * o[:, None]; P[a < 1e-6, 2] = 0; return P.reshape(*sh, 3), N.reshape(*sh, 3)
    v = np.array([-.5 * w, -.5 * w + .35, -.5 * w + 1.5, -.22 * w, 0, .22 * w, .5 * w - 1.5, .5 * w - .35, .5 * w]); h = np.array([.0, 1.5, 2.1, 2.2, 2.2, 2.2, 2.1, 1.5, .0]); tilt = np.array([-1.35, -.9, -.12, 0, 0, 0, .12, .9, 1.35]); nv = len(v)

    def cloth(A, lift, free=None, under=0):
        """Rows of the band over the arcs A; free: rows behind the last arc that hang in the air (positions of the middle, direction across = up)."""
        P, N = on(A[:, None], v[None], lift + h[None]); U = np.array([0, 1.0, 0]); L = A.copy()
        if free is not None:
            for c, n in free: q = c + U * v[:, None] + n * (lift + h)[:, None]; P = np.concatenate([P, q[None]]); N = np.concatenate([N, np.broadcast_to(n, (1, nv, 3))]); L = np.append(L, L[-1] + np.linalg.norm(P[-1, 4] - P[-2, 4]))
        W = unit(np.gradient(P, axis=1)); W[0 if A[0] < 1e-6 else slice(0, 0), :, 2] = 0; n_ = unit(N * np.cos(tilt)[None, :, None] + W * np.sin(tilt)[None, :, None]); uv = np.stack([np.broadcast_to((8 + L * SCALE_S)[:, None], P.shape[:2]), np.broadcast_to((top + bot) / 2 - v * SCALE_S, P.shape[:2])], -1) / A_
        g = Mesh(); g.add(P.reshape(-1, 3), n_.reshape(-1, 3), grid_faces(len(P), nv), 'GOG', uv.reshape(-1, 2), None, 'st')
        if free is not None: k = len(P) - len(free) - under; b = P[k:] - N[k:] * (h + .1)[None, :, None]; g.add(b.reshape(-1, 3), -N[k:].reshape(-1, 3), grid_faces(len(b), nv), 'GOG', uv[k:].reshape(-1, 2), None, 'st')
        return g, P, N, uv
    pe, _ = on(np.array([270.0]), 0.0, lip); px, pz = pe[0, 0], pe[0, 2]; z = lambda x, zz, nx, nz: (np.array([x, yf(296), zz]), unit(np.array([nx, 0, nz]))); end = [z(px + 7.5, pz - 1.6, .30, .95), z(px + 13, pz - 6.5, .66, .75), z(61.0, 102.4, .62, .78), z(63.2, 98.6, 1.0, .1), z(58.6, 92.8, .62, -.78)]          # over the edge of the eye opening and round the bar of the outrigger
    a0 = np.r_[np.linspace(0, at - 8, 8), at - 2.5, at, at + 2.5, at + 8]; a1 = np.r_[at - 26, at - 17, at - 8, at - 2.5, at, at + 2.5, at + 8, np.linspace(at + 20, 270, 14)]; g, *_ = cloth(a0, lip); m.merge(g.orient())
    g, P, N, uv = cloth(a1, lip + 2.1, end, 3); m.merge(g.orient())
    # the lower layer in front of the slider shows only its two edges
    for s0, i0, i1 in ((-1, 0, 1), (1, -1, -2)):
        p0, n0 = on(a1[2:], np.full(len(a1) - 2, v[i0]), lip); p1, _ = on(a1[2:], np.full(len(a1) - 2, v[i1]), lip + 1.9); e = np.broadcast_to([0, float(s0), 0], p0.shape); g = Mesh(); u = np.stack([8 + a1[2:] * SCALE_S, np.full(len(a1) - 2, (top + bot) / 2 - v[i1] * SCALE_S)], 1) / A_; strips(g, [(p0, e, u, u[0]), (p1, e, u, u[0])], 'GOG', False, 'st'); m.merge(g.orient())
    # cut end of the upper layer
    q = P[0]; b = q - N[0] * (h + .1)[:, None]; g = Mesh(); e = np.broadcast_to(unit(P[0, 4] - P[1, 4]), q.shape); strips(g, [(b, e, uv[0], uv[0][0]), (q, e, uv[0], uv[0][0])], 'GOG', False, 'st'); m.merge(g.orient())
    # slider: frame with round edges, bent like the shell
    r = lambda hu, hv, c: round_poly([(-hu, -hv, c), (hu, -hv, c), (hu, hv, c), (-hu, hv, c)], c, step=.8); sample = lambda q, n=44: (lambda Q, L: np.stack([np.interp(np.linspace(0, L[-1], n + 1)[:-1], L, Q[:, i]) for i in (0, 1)], 1))(np.vstack([q, q[:1]]), np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1))])
    hv = w / 2; rows = []; ring_ = lambda hu, hv_, c, o, tl: rows.append((sample(r(hu, hv_, c)), o, tl)); ring_(10.5, hv + 3.6, 3.6, .3, 1.5); ring_(10.5, hv + 3.6, 3.6, 5.2, 1.2); ring_(9.6, hv + 2.7, 2.9, 6.1, .35); ring_(7.0, hv + 1.6, 1.2, 6.1, -.35); ring_(6.1, hv + .7, .7, 5.2, -1.2); ring_(6.1, hv + .7, .7, 2.4, -1.4); loops = []
    for q, o, tl in rows:
        P_, N_ = on(at + q[:, 0], q[:, 1], lip + o); c = np.roll(P_, -1, 0) - np.roll(P_, 1, 0); out = unit(np.cross(c, N_)); out *= np.sign(np.sum(out * (P_ - P_.mean(0)), 1))[:, None]; nn = unit(N_ * math.cos(tl) + out * math.sin(tl)); u = bk('grain', np.arange(len(q)) * 3.2, np.full(len(q), 3 + o * 1.5)); loops.append((P_, nn, u, u[0]))
    g = Mesh(); strips(g, loops, 'BLACK', True); m.merge(g.orient())
    if H.KIND != 2: from gear_head_goggles import side_foam; m.merge(side_foam())
    l = m.mirrored(); st = np.array([x == 'st' for x in l.T]); vi = np.unique(l.F[st]); l.UV[vi, 1] += (ROW['L'][0] - ROW['R'][0]) / A_; return Mesh().merge(m).merge(l).clean()
