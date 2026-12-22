"""From the fields of a helmet (gear_head_shells.py) to the finished item: light mesh, atlas of the painted parts, black parts on the shared trim sheet, straps."""
import time
from gear_head_base import *
from gear_head_sdf import *
from gear_head_tex import BOLT


def mark(q, c, size, ang=0.0):
    """Signed distance to the stepped bolt; q: drawing plane in mm, size = half height."""
    a = ang * RAD; d = (q - np.asarray(c, float)) @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); return psd(d / size, BOLT) * size


class Flat:                                               # surface stand-in for straps: no relief below them
    def height(s, q): return np.zeros(len(q))


class Kit(Helm):
    """The parts of the old construction set that the new helmets still use: smooth body for the goggle strap, webbing, buckles, screws."""
    def __init__(self, F): self.F, self.B, self.R, self.m, self.mi, self.mc, self.mc2 = F, Dome(F, (0, -10, 0), step=1.0), Flat(), Mesh(), Mesh(), Mesh(), Mesh()


def tile(P, N, F, strip, scale=1.0):
    """Trim-sheet uv by box projection, triangle by triangle. pad: quilt repeats every 20 mm, mesh every 7.22 mm; the others are plain."""
    X = P[F]; fn = np.abs(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])); ax = fn.argmax(1); a = np.where(ax == 0, 2, 0); b = np.where(ax == 1, 2, 1); r = np.arange(len(F))[:, None]; c = np.arange(3)[None]; U = np.stack([X[r, c, a[:, None]], -X[r, c, b[:, None]]], -1) * scale
    t0, t1 = SHEET[strip]; per = dict(pad=20.0, mesh=4.17 * 3 ** .5).get(strip); lo = U[:, :, 1].min(1)
    if per: v = U[:, :, 1] - (np.floor(lo / per) * per)[:, None]; k = np.minimum(1, (t1 - t0 - .8) / np.maximum(v.max(1), 1))[:, None]; v = v * k
    else: v = (U[:, :, 1] - lo[:, None]) * .05 + (t1 - t0) * .4
    return X.reshape(-1, 3), N, np.stack([U[:, :, 0] / 100, (t0 + .4 + v) / SHEET_H], -1).reshape(-1, 2), np.arange(len(F) * 3).reshape(-1, 3)


def join(m):
    """Welds equal corners again."""
    k = np.concatenate([np.round(m.P * 1e3), np.round(m.N * 200), np.round(m.UV * 1e5), np.round(m.C * 200)], 1).astype(np.int64); _, f, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); m.P, m.N, m.UV, m.C = m.P[f], m.N[f], m.UV[f], m.C[f]; m.F = inv.ravel()[m.F]; return m.clean()


def grille(F, poly, view, depth, h=7.22 * 3.9):
    """Hexagonal mesh behind an opening: the outline in a view ('side' (x, y), 'round' (arc, height) as in unroll), laid `depth` mm below the surface F, cut in bands that fit the trim sheet."""
    if view in ('rear', 'front'): poly = [(max(0.0, a), b) for a, b in poly]
    if view == 'top': poly = [(a, max(0.0, b)) for a, b in poly]
    Q = round_poly(poly, 0, step=.8); Q = Q[np.r_[True, np.linalg.norm(np.diff(Q, axis=0), axis=1) > .5]]; keep = [Q[0]]
    for i in range(1, len(Q)):                              # few points on straight parts
        a, b, c = keep[-1], Q[i], Q[(i + 1) % len(Q)]; t = abs(np.cross(np.r_[b - a, 0], np.r_[c - b, 0])[2]) / (np.linalg.norm(b - a) * np.linalg.norm(c - b) + 1e-9)
        if t > .18 or np.linalg.norm(b - a) > 24: keep.append(b)
    Q = np.array(keep); lo, hi = Q.min(0), Q.max(0); V = list(map(tuple, Q)); E = [(i, (i + 1) % len(Q)) for i in range(len(Q))]
    for ax, st in ((1, h), (0, 26.0)):
        for v in np.arange(lo[ax] + st, hi[ax], st): n = len(V); V += [(lo[0] - 5, v), (hi[0] + 5, v)] if ax else [(v, lo[1] - 5), (v, hi[1] + 5)]; E.append((n, n + 1))
    s = np.ptp(np.array(V), axis=0).max(); W, _, T, *_ = delaunay_2d_cdt([Vector((x / s, y / s)) for x, y in V], E, [], 0, 1e-7, True); W = np.array([tuple(w) for w in W]) * s; T = np.array(T); T = T[inside(Q, W[T].mean(1))]; G = lambda p: F(p) + depth
    if view != 'round': P = cast(G, view, np.c_[np.maximum(W[:, 0], 0) if view in ('rear', 'front') else W[:, 0], np.maximum(W[:, 1], 0) if view == 'top' else W[:, 1]])
    else:
        a = W[:, 0] / 135.0; D = np.c_[-np.cos(a), 0 * a, np.sin(a)]; O = np.c_[np.full(len(W), -12.0), W[:, 1], 0 * a]; lo_, hi_ = np.zeros(len(W)), np.full(len(W), 200.0)
        for _ in range(30): m = (lo_ + hi_) / 2; q = G(O + D * m[:, None]) < 0; lo_ = np.where(q, m, lo_); hi_ = np.where(q, hi_, m)
        P = O + D * lo_[:, None]
    N = unit(grad(G, P)); fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); b = np.sum(fn * N[T].sum(1), 1) < 0; T[b] = T[b][:, ::-1]; band = np.floor((W[T].mean(1)[:, 1] - lo[1]) / h); m = Mesh()
    v = W[T][:, :, 1] - (lo[1] + band * h)[:, None]; m.add(P[T].reshape(-1, 3), N[T].reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3), 'BLACK', np.stack([W[T][:, :, 0] / 100, (30.6 + h - v) / SHEET_H], -1).reshape(-1, 2)); return join(m)


def knob(m, p, n, r=9.0, h=2.0, slot=30.0, segs=14):
    """Coin screw: turned head with a ring groove and a dark slot."""
    lathe(m, p, n, [(r, -1.5, 0), (r, h - .7, 10), (r - .8, h, 70), (r * .74, h, 90), None, (r * .74, h, 60), (r * .68, h - .7, 90), (r * .62, h, 60), None, (r * .62, h, 90), (0.01, h + .4, 90)], segs, uv=lambda P, a, d: bk('metal', a * r, np.full(len(a), 1 + d % 5)))
    e1, e2, n = frame_of(n); c, s_ = math.cos(slot * RAD), math.sin(slot * RAD); u, v = e1 * c + e2 * s_, e2 * c - e1 * s_; q = np.array([p + n * (h + .45) + u * a * r * .6 + v * b * 1.1 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); m.add(q, np.broadcast_to(n, (4, 3)), [(0, 1, 2), (0, 2, 3)], 'BLACK', bk('dark', np.array([0, 5, 5, 0.]), np.array([1, 1, 4, 4.]))); m.orient()


def plug(m, p, n, r=5.0, segs=10):
    """Black press stud, let into the shell."""
    lathe(m, p, n, [(r + .9, -.6, 10), (r + .3, .8, 60), (r - .6, .8, 90), None, (r - .6, .8, 40), (r - 1.4, .35, 90), (.01, .45, 90)], segs, uv=lambda P, a, d: bk('rubber', a * r, np.full(len(a), 2 + d)))


def press(m, p, n): lathe(m, p, n, [(7.0, -.8, 10), (6.4, 1.2, 55), (4.6, 1.5, 90), None, (4.6, 1.5, 30), (3.6, 2.8, 55), (.01, 3.3, 90)], 14, uv=lambda P, a, d: bk('metal', a * 7, np.full(len(a), 1 + d % 5)))


def badge(m, F, y, size):
    """Our bolt as a small raised piece in the middle of the back."""
    p = cast(F, 'rear', [(0.0, y)]); n = unit(grad(F, p) * [1, 1, 0])[0]; u = np.array([0, 0, 1.0]); v = unit(np.cross(n, u)); Q = p[0] + BOLT[:, :1] * size * u + BOLT[:, 1:] * size * v; top = Q + n * 1.8; T = np.array([(0, 1, 2), (0, 2, 5), (0, 5, 6), (2, 3, 5), (3, 4, 5)])
    if np.dot(np.cross(top[1] - top[0], top[2] - top[0]), n) < 0: T = T[:, ::-1]
    m.add(top, np.broadcast_to(n, (7, 3)), T, 'BLACK', bk('metal', BOLT[:, 0] * size + 20, BOLT[:, 1] * 2 + 4))
    for a in range(7):
        b = (a + 1) % 7; o = unit(np.cross(n, Q[b] - Q[a])); o = o if not inside(BOLT, (BOLT[a:a + 1] + BOLT[b:b + 1]) / 2 + np.array([[o @ u, o @ v]]) * .02)[0] else -o
        w = np.array([Q[a] - n * 1.5, Q[b] - n * 1.5, top[b], top[a]]); T = np.array([(0, 1, 2), (0, 2, 3)]); T = T if np.dot(np.cross(w[1] - w[0], w[2] - w[0]), o) > 0 else T[:, ::-1]; m.add(w, np.broadcast_to(o, (4, 3)), T, 'BLACK', bk('metal', np.array([0, 5, 5, 0.]), np.array([1, 1, 3, 3.])))


def latch(m, p, n):
    """Lever that locks the chin bar."""
    e1 = unit(np.cross([0, 1.0, 0], n)); e2 = np.cross(n, e1); c, s = math.cos(-.42), math.sin(-.42); u, v = e1 * c + e2 * s, e2 * c - e1 * s
    prism(m, p + n * .9, u, v, round_poly([(-14, -8), (9, -8), (15, 0), (9, 8), (-14, 8)], 3), 3.0, .8, bottom=False); prism(m, p + n * 2.6 + u * 1.5, u, v, round_poly([(-9, -4.5), (5, -4.5), (10, 0), (5, 4.5), (-9, 4.5)], 2), 3.0, .8, bottom=False)


def twill(X, N, tow=3.6):
    """2x2 carbon weave in the plane that faces the point best: (tone of the tows, height function in mm, gloss)."""
    def g(p, ax):
        a, b = np.where(ax == 0, p[:, 2], p[:, 0]), np.where(ax == 1, p[:, 2], p[:, 1]); c = .7071; u, v = (a * c + b * c) / tow, (b * c - a * c) / tow; i, j = np.floor(u), np.floor(v); warp = ((i + j) % 4) < 2; t = np.where(warp, u - i - .5, v - j - .5); f = np.where(warp, ((v + i) % 4) / 2, (((u + j) % 4) - 2) / 2); return warp, t, np.clip(f, 0, 1)
    ax = np.abs(N).argmax(1); warp, t, f = g(X, ax); tone = np.where(warp, .55 + .45 * np.sin(np.pi * f), .16 * np.sin(np.pi * f)) * (1 - np.abs(2 * t) ** 4 * .8)

    def relief(p): w, t, f = g(p, ax); return .10 * (1 - np.abs(2 * t) ** 2.2) * (.7 + .3 * np.sin(np.pi * f))
    return tone, relief, np.where(warp, .16, .30)


class Helmet:
    """s: description (gear_head_shells). Result: .mesh, .mats, .B and .R (for the goggle strap)."""
    def __init__(self, s, quick=False, size=1024):
        t0 = time.time(); say = lambda *a: print('  %5.1f' % (time.time() - t0), *a, flush=True); fields = s.parts(); hq = 1.6 if quick else 1.0; hi, lo = {}, {}; self.s = s; self.kit = kit = Kit(s.smooth); self.B, self.R = kit.B, kit.R
        for n, f in fields.items():
            P, N, F = drop_bits(*dense(f, hq if n in s.PAINT else max(hq, 1.4))); hi[n] = P, N, F; say(n, len(F))
        head = lambda p: head_proxy(p); hp = dense(head, 5.0, (-150, -230, 0), (130, 130, 110)); black = Mesh(); s.black(kit, black)          # meshes, straps, buckles
        occ = [(hi[n][0], hi[n][2]) for n in hi]; say('rays')
        # ---- unseen faces go first (nothing but walls around them), then the rest is reduced
        see = Rays(occ + [(hp[0], hp[2])] + ([(black.P, black.F)] if len(black.F) else []))
        for n, (P, N, F) in hi.items():
            v = self.sky(see, P, N) > .003
            for _ in range(5): f = v[F].any(1); v[F[f].ravel()] = True
            k = v[F].any(1); u, inv = np.unique(F[k], return_inverse=True); p, q, f = P[u], N[u], inv.reshape(-1, 3); w = s.weight(p, q, n) if hasattr(s, 'weight') else None; lo[n] = light(p, f, s.TRIS[n], w); say(n, 'seen %d%%' % (100 * k.mean()), '->', len(lo[n][1]))
        # ---- faces deep inside the painted parts are plain black
        for n in list(lo):
            if n in s.PAINT:
                P, F = lo[n]; k = s.inner(P[F].mean(1), n)
                if k.any(): lo[n + '_in'] = P, F[k]; lo[n] = P, F[~k]
        # ---- paint
        O = Mesh(); PN = [n for n in s.PAINT if n in lo]; P, F, part = [], [], []; o = 0
        for i, n in enumerate(PN): P.append(lo[n][0]); F.append(lo[n][1] + o); part.append(np.full(len(lo[n][1]), i)); o += len(lo[n][0])
        P, F, part = np.concatenate(P), np.concatenate(F), np.concatenate(part); CN, gid = corner_normals(P, F, 38.0); X = P[F].reshape(-1, 3); ex = np.empty_like(X); cp = np.repeat(part, 3)
        for i, n in enumerate(PN): ex[cp == i] = unit(grad(fields[n], X[cp == i]))
        g = CN.reshape(-1, 3); ok = np.sum(ex * g, 1) > math.cos(16 * RAD); z0 = X[:, 2] < 1e-6; ex[z0, 2] = 0; g = np.where(ok[:, None], unit(ex), g); CN = g.reshape(-1, 3, 3)
        bk_ = self.bake = Bake(P, F, CN, [hi[n] for n in PN], size, part=part); say('atlas %.2f px/mm, %d%% filled, %.1f%% missed' % (bk_.k, 100 * bk_.on.mean(), 100 * bk_.missed))
        X, N = bk_.X, bk_.Nh.copy()
        for i, n in enumerate(PN):                           # exact place and direction on the field, not on its grid
            k = np.nonzero(bk_.part == i)[0]; f = fields[n]; x = X[k]; gr = grad(f, x); d = f(x); x = x - gr * (np.clip(d, -.5, .5) / np.maximum(np.sum(gr * gr, 1), .2))[:, None]; q = unit(grad(f, x, .2)); good = np.sum(q * N[k], 1) > .3; X[k] = np.where(good[:, None], x, X[k]); N[k] = np.where(good[:, None], q, N[k])
        N[X[:, 2] < .05, 2] = 0; N = unit(N); say('exact')
        names = np.array(PN)[bk_.part]; col, rough, relief = s.paint(X, N, names, bk_.k); M = bump(relief, X, N) if relief else N; ao = np.ones(len(X))
        if not quick:
            sub = ((bk_.ji[0] + bk_.ji[1]) % 2 == 0) if size > 512 else np.ones(len(X), bool); ao[sub] = Rays(occ + ([(black.P, black.F)] if len(black.F) else [])).ao(X[sub], N[sub], 72, 70.0, .7); img = np.zeros((size, size)); on = np.zeros((size, size)); j, i = bk_.ji; img[j[sub], i[sub]] = ao[sub]; on[j[sub], i[sub]] = 1
            from scipy import ndimage as nd
            ao = (nd.gaussian_filter(img, 1.0) / np.maximum(nd.gaussian_filter(on, 1.0), 1e-3))[j, i]; say('occlusion')
        ao = (.10 + .90 * np.clip(ao, 0, 1) ** 1.45) * (1 - .42 * sstep(.05, -.75, N[:, 1]));          # faces that look down stay darker
        self.maps = dict(mask=bk_.image(col), orm=np.stack([bk_.image(ao), bk_.image(rough), 0 * bk_.image(ao)], -1), normal=bk_.normal(M)); m = Mesh(); m.add(bk_.P, bk_.N, bk_.F, 'PAINT', bk_.uv)
        # ---- black parts
        B = Mesh()
        for n in lo:
            if n in PN: continue
            P, F = lo[n]; cn, _ = corner_normals(P, F, 45.0); st = s.strip(P[F].mean(1), n)
            for q in np.unique(st): k = st == q; B.add(*(lambda a: (a[0], cn[k].reshape(-1, 3), a[3], 'BLACK', a[2]))(tile(P, None, F[k], q)))
        B = join(B); B.merge(black); B.merge(kit.mi.clean().orient()); cent = Mesh().merge(kit.mc.clean().orient()).merge(kit.mc2.clean().orient())
        if not quick:
            R = Rays(occ)
            for q in (B, cent):
                if len(q.F): q.C = q.C * (.10 + .90 * R.ao(q.P, q.N, 96, 70.0, .8) ** 1.1)[:, None]
        B.C = B.C * s.shade(B.P)[:, None]; full = Mesh().merge(m).merge(m.mirrored()).merge(B).merge(B.mirrored()).merge(cent); self.mesh = full.clean(); say('tris', self.mesh.tris, 'paint', 2 * len(m.F), 'black', 2 * len(B.F) + len(cent.F))

    @staticmethod
    def sky(R, X, N, rays=40):
        """Share of directions in which one can see out of the helmet."""
        k = np.arange(rays) + .5; ph = k * math.pi * (3 - math.sqrt(5)); r = np.sqrt(k / rays) * .995; base = np.stack([r * np.cos(ph), r * np.sin(ph), np.sqrt(1 - r * r)], 1); a = np.where(np.abs(N[:, :1]) < .8, [[1., 0, 0]], [[0, 1., 0]]); t = unit(np.cross(N, a)); b = np.cross(N, t); out = np.zeros(len(X)); O = X + N * 1.2
        for q in base: out += R.hit(O, t * q[0] + b * q[1] + N * q[2])[0] < 0
        return out / rays

    def mats(self):
        from gear_head_glb import Tex
        q = self.maps; return {'PAINT': dict(name='PAINT_Helmet', map=Tex(q['mask'], name='helmet_mask'), orm=Tex(q['orm'], lossless=False, quality=88, name='helmet_orm'), normal=Tex(q['normal'], lossless=False, quality=86, name='helmet_normal'), rough=1.0, metal=1.0, ao=True)}


def head_proxy(p):
    """The rider's head, a little smaller: hides the lining behind it."""
    q = np.c_[p[:, :2], np.abs(p[:, 2])]; return smin(sell(q, (-8, -12, 0), (98, 108, 72), 2.1), sell(q, (-28, -140, 0), (52, 90, 52), 2.0), 20)
