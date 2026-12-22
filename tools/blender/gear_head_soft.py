"""Goggles, shield glasses, goggle straps and the neck gaiter. Millimetres, game axes.
All goggles and straps share one mask atlas (material key GOG) and one lens texture (key LENS); the gaiter has its own atlas (key GAI)."""
from gear_head_base import *
from gear_head_tex import hexdist, noise, goat_polys

A_ = 1024.0
SW = {c: ((985 + 0.0) / A_, (30 + 50 * c) / A_) for c in range(4)}                                    # solid colour swatches
SCALE_S = 3.0                                                                                          # strap: px per mm
ROW = dict(R=(596, 728), L=(736, 868))                                                                 # strap strips (top, bottom px)


def to_face(P, D, off=0.4, far=90):
    """Marches from P along D until the level F_face = off."""
    a, b = np.zeros(len(P)), np.full(len(P), float(far))
    for _ in range(34): m = (a + b) / 2; o = F_face(P + D * m[:, None]) > off; a = np.where(o, m, a); b = np.where(o, b, m)
    return P + D * a[:, None]


def sw(c, n): return np.broadcast_to(np.array(SW[c]), (n, 2)).copy()


def flow(pts, n=400):
    """Smooth outline that starts and ends square on the symmetry plane: cubic spline through [(arc, y)]."""
    from scipy.interpolate import CubicSpline
    P = np.asarray(pts, float); t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) ** 0.85)]); q = CubicSpline(t, P, bc_type=((2, [0, 0]), (2, [0, 0])))(np.linspace(0, t[-1], n)); d = np.gradient(q, axis=0)
    f = CubicSpline(t, P, bc_type=((1, [np.linalg.norm(d[0]) * (n - 1) / t[-1], 0]), (1, [-np.linalg.norm(d[-1]) * (n - 1) / t[-1], 0]))); q = f(np.linspace(0, t[-1], n)); q[[0, -1], 0] = 0; return q


class Ruled(Surf):
    """Upright sheet over a smooth plan curve [(x, z)]; q = (arc length, y). bow: the sheet curves inwards by y^2 / bow. out: rough outside."""
    def __init__(self, plan, bow=1e9, out=(0.5, 1.0)):
        from scipy.interpolate import CubicSpline
        p = np.asarray(plan, float); t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); f = CubicSpline(t, p); u = np.linspace(0, t[-1], 400); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(f(u), axis=0), axis=1))]); self.len = s[-1]; self.f = CubicSpline(s, f(u)); self.bow, self.o = bow, np.asarray(out, float)

    def P(self, q, off=0.0):
        q = np.atleast_2d(np.asarray(q, float)); p, d = self.f(q[:, 0]), self.f(q[:, 0], 1); n = np.stack([d[:, 1], -d[:, 0]], 1); n = n * np.sign(np.sum(n * self.o, 1))[:, None] / np.linalg.norm(n, axis=1, keepdims=True); p = p - n * (q[:, 1:] ** 2 / self.bow); X = np.stack([p[:, 0], q[:, 1], p[:, 1]], 1)
        return X + self.N(q) * np.asarray(off, float).reshape(-1, 1) if np.ndim(off) or off else X

    def N(self, q):
        q = np.atleast_2d(np.asarray(q, float)); J = self.jac(q); n = np.cross(J[:, :, 0], J[:, :, 1]); return unit(n * np.sign(n[:, 0] * self.o[0] + n[:, 2] * self.o[1])[:, None])


class Goggle:
    def __init__(self, name, F, x0=26.0):
        self.m, self.name = Mesh(), name; self.S = Wrap(F, x0, 100.0, lo=(-20, -80), hi=(150, 80)); self.ch, self.ln = CHART[name], LENS_Y[name]

    def uv(self, q): q = np.atleast_2d(q); return np.stack([self.ch[0] + q[:, 0] * 2.6, self.ch[1] - q[:, 1] * 2.6], 1) / A_

    def luv(self, q): q = np.atleast_2d(q); return np.stack([256 - q[:, 0] * 2.3, self.ln + 110 - q[:, 1] * 2.3], 1) / [512, 1024]

    def outline(self, into=(40, 0), hmax=13, turn=17):
        self.ol = Outline(self.S, LINE[self.name], False, hole=False, into=into, hmax=hmax, turn=turn); return self.ol

    def lens(self, depth=0.0, bevel=1.1, size=42, lip=1.5):
        """Lens front with a small ground edge."""
        ol, L = self.ol, Offset(self.S, -depth) if depth else self.S; q0 = ol.qoff(bevel); poly = half_poly(self.S, q0, h=size)[0]; q, X, N, F, _ = tri_mesh(L, poly, size=size, bend=70); self.m.add(X, N, F, 'LENS', self.luv(q), None, 'lens')
        U = self.luv(q0); a, b = (L.P(q0), L.N(q0), U, U[0]), ring(ol, 0, -depth - lip, 74, self.luv(ol.q)); strips(self.m, [a, b], 'LENS', False, 'lens')

    def wall(self, prof, mat='GOG', col=None, strip=None, v0=1.0, c=1.0):
        """Part of the frame: profile [(s, n, angle)] along the outline."""
        v, loops, t = v0, [], Mesh()
        for i, (s, n, a) in enumerate(prof):
            if i: v += math.hypot(s - prof[i - 1][0], n - prof[i - 1][1])
            u = (self.uv(self.ol.qoff(s)) if col is None else sw(col, len(self.ol))) if mat == 'GOG' else loopuv(self.ol, strip or 'rubber', v) if mat == 'BLACK' else self.ol.uv(v, 1 / 40, 1 / 40); loops.append(ring(self.ol, s, n, a, u))
        strips(t, loops, mat, False); t.C *= c; self.m.merge(t)

    def foam(self, s0, n0, bulge=2.0, steps=(0.0, 0.5, 1.0), inner=9.0, rim=False, lip=0.0):
        """Foam from the back of the frame to the face in layers, dark inside with the back of the lens.
        lip: distance from s0 out to the edge of the frame, where the foam starts (no gap that lets light through into the shadow map)."""
        ol = self.ol; A = ol.at(s0, n0); D = -ol.N; A[ol.mid, 2] = 0; E = to_face(A, D); E[ol.mid, 2] = 0; L = np.linalg.norm(E - A, axis=1); loops = []; out = -ol.S; z = ol.mid
        for t in steps:
            P = A + (E - A) * t + out * (bulge * math.sin(math.pi * min(t * 0.9 + .05, 1)) if t else lip); P[z, 2] = 0; N = out + ol.N * (0.4 if t < .3 else -0.3 if t > .7 else 0); N[z, 2] = 0; U, e = ol.uv(L.mean() * t, 1 / 40, 1 / 40); loops.append((P, unit(N), U, e))
        for i in range(len(loops) - 1): t = Mesh(); strips(t, loops[i:i + 2], 'FOAM', False); t.C *= 0.72 if i % 2 else 1.1; self.m.merge(t)
        a = ol.at(inner * .55, n0 * .35); a[z, 2] = 0; n_ = np.array(ol.S); n_[z, 2] = 0; n_ = unit(n_); I = to_face(ol.at(inner * .8, n0), D, 0.0); I[z, 2] = 0
        t = Mesh(); strips(t, [(loops[-1][0], unit(-ol.N + ol.S * .5), loops[-1][2]), (I, unit(n_ - ol.N * .6), loops[-1][2] + [0, .2]), (a, n_, loops[0][2] + [0, .5])] if rim else [(loops[-1][0], unit(n_ - ol.N * .5), loops[-1][2]), (a, n_, loops[0][2] + [0, .5])], 'FOAM', False); t.C *= 0.5; self.m.merge(t)
        poly = half_poly(self.S, ol.qoff(inner * .5), h=60)[0]; q, X, N, F, _ = tri_mesh(Offset(self.S, n0 * .3), poly, size=70, bend=70); self.m.add(X, -N, F[:, ::-1], 'BLACK', bk('dark', q[:, 0], 3 + 0 * q[:, 1])); self.depth = L

    def arm(self, plan, outline, slot, chart, t=3.2, bow=260.0, bolt_at=None, holes=()):
        """Outrigger: bent plate with a slot for the strap, on its own chart of the atlas."""
        R = Ruled(plan, bow); uv = lambda q: np.stack([chart[0] + np.atleast_2d(q)[:, 0] * 2.6, chart[1] - np.atleast_2d(q)[:, 1] * 2.6], 1) / A_; hs = [round_poly(slot, 1.6)] + [round_poly(h, 2) for h in holes]; plate(self.m, R, round_poly(outline), t, ('GOG', uv), ('GOG', uv), bevel=0.9, size=34, hmax=17, turn=40, holes=hs, round_edge=True, bend=60, bot_size=60)
        if bolt_at: q = np.array([bolt_at[:2]], float); r = bolt_at[2]; lathe(self.m, R.P(q)[0], R.N(q)[0], [(r, -.4, 0), (r, .9, 30), (r - 1.0, 1.5, 88), None, (r - 1.0, 1.5, 90), (0.01, 1.5, 90)], 9)
        return R

    def done(self, ao=True):
        me = self.m.clean().orient(); l = me.mirrored({'lens': (0.0, 1.0), 'arm': getattr(self, 'flip', (0, 0))}); i = np.unique(l.F[np.array(l.T) == 'arm']); l.UV[i, 1] += 40 / A_; me = Mesh().merge(me).merge(l).clean(); self.tris = me.tris
        if ao: a = vertex_ao(me, (face_mesh(),), 64, 40.0); k = np.zeros(len(me.P), bool); k[np.unique(me.F[np.array(me.M) == 'LENS'])] = True; me.C = me.C * np.where(k, 1, 0.2 + 0.8 * a)[:, None]
        return me


_face = []


def face_mesh():
    if not _face:
        S = Dome(F_face, (0, -20, 0), step=1.0); m = Mesh(); g = np.linspace(0, 2 * math.pi, 41)[:-1]; r = np.linspace(4, 90, 14); q = np.array([(a * math.cos(t), a * math.sin(t)) for a in r for t in g]); F = grid_faces(14, 40, closed=True); m.add(S.P(q), S.N(q), F, 'X'); _face.append(Mesh().merge(m).merge(m.mirrored()).orient())
    return _face[0]


CHART = dict(goggles_yaris=(6, 140), goggles_retro=(330, 140), goggles_hafif=(654, 140), glasses_kalkan=(6, 420)); LENS_Y = dict(goggles_yaris=0, goggles_retro=250, goggles_hafif=500, glasses_kalkan=750)
ARMS = dict(goggles_yaris=(8, 950), goggles_retro=(138, 950), goggles_hafif=(268, 950)); TEMPLE = (560, 905)
LINE = dict(                                               # lens outlines (arc mm, y): from the top centre round the side to the nose
    goggles_yaris=flow([(0, 42), (30, 42.3), (62, 39.5), (87, 30), (99.5, 13), (100, -8), (91, -28), (74, -41), (54, -45), (36, -40.5), (22, -30), (10, -20.5), (0, -17.5)]),
    goggles_retro=flow([(0, 33), (30, 33), (56, 30.5), (74, 22), (81.5, 8), (80.5, -8), (72, -22), (57, -31), (41, -32), (27, -25), (14, -13), (0, -7)]),
    goggles_hafif=flow([(0, 34.5), (32, 36.5), (62, 35), (86, 26), (97, 10), (95.5, -9), (84, -27), (66, -38.5), (48, -38.5), (32, -29), (17, -15.5), (0, -9.5)]),
    glasses_kalkan=flow([(0, 24.5), (32, 26), (62, 25.5), (88, 21.5), (98, 13), (95, -1), (80, -16), (60, -25.5), (42, -26), (27, -18.5), (14, -6), (0, -1.5)]))


def g_yaris():
    """Wide race goggle: cylindrical lens that covers the frame, outriggers."""
    g = Goggle('goggles_yaris', lambda p: np.hypot(p[..., 0] - 26 + 0.05 * p[..., 1], p[..., 2]) - 100); g.outline(hmax=14, turn=16); g.lens()
    g.wall([(1.0, -1.2, 10), (-1.6, -2.4, 48), (-1.8, -6.8, 92)]); g.wall([(-1.8, -6.8, 100), (-0.8, -12.4, 100)], 'BLACK', strip='mesh', v0=12); g.wall([(-0.8, -12.4, 25), (-2.7, -16.4, 90)]); g.foam(-1.7, -16.4, 1.8, lip=1.0)
    g.arm([(76.5, 76.8), (72.5, 83), (69, 90), (64, 97), (57.5, 103)], [(0, -11, 4), (8, -10, 10), (17, -23.4, 6), (31.5, -23.4, 4), (31.5, 23.4, 4), (17, 23.4, 6), (8, 10, 10), (0, 11, 4)], [(21.4, -20.6), (26.2, -20.6), (26.2, 20.6), (21.4, 20.6)], ARMS['goggles_yaris'], bolt_at=(8.6, 0, 3.6)); return g


def g_retro():
    """Old-school goggle: chunky ribbed frame, flatter recessed lens, thick foam in three layers."""
    g = Goggle('goggles_retro', lambda p: se2(p[..., 0] - 20, p[..., 2], 104, 91, 2.6)); g.outline(hmax=14.5, turn=17.5); g.lens(depth=3.4, size=50, lip=1.0)
    g.wall([(0.2, -4.4, -80), (-0.8, 0.6, -45), (-6.2, 1.9, 12), (-11.0, -3.0, 70), (-11.2, -9.6, 95)]); g.wall([(-11.2, -9.6, 105), (-9.9, -13.8, 105)], 'BLACK', strip='mesh', v0=12); g.wall([(-9.9, -13.8, 25), (-11.7, -17.4, 90)]); g.foam(-10.6, -17.4, 3.2, steps=(0.0, .36, .68, 1.0), lip=1.1)
    g.arm([(83, 69), (77.5, 77), (71.5, 87), (64.5, 96.5), (57.5, 102.8)], [(0, -13, 4), (14, -14, 14), (26, -23.4, 5), (40.5, -23.4, 4), (40.5, 23.4, 4), (26, 23.4, 5), (14, 14, 14), (0, 13, 4)], [(29.6, -20.6), (36.0, -20.6), (36.0, 20.6), (29.6, 20.6)], ARMS['goggles_retro'], t=2.6); return g


def g_hafif():
    """Slim goggle: toric lens, thin rim, light skeleton outriggers."""
    g = Goggle('goggles_hafif', lambda p: np.hypot(p[..., 0] - 28 + p[..., 1] ** 2 / 300, p[..., 2]) - 95); g.outline(hmax=15, turn=18.5); g.lens(depth=0.5, size=44)
    g.wall([(0.4, -1.6, -70), (-0.8, 0.5, 0), (-2.7, -2.0, 80), (-2.7, -7.6, 95)]); g.wall([(-2.7, -7.6, 108), (-1.6, -10.6, 108)], 'BLACK', strip='mesh', v0=14); g.wall([(-1.6, -10.6, 25), (-3.0, -12.8, 90)]); g.foam(-2.0, -12.8, 1.6, lip=1.0)
    g.arm([(78.2, 73.5), (73, 81), (69, 89), (64, 96.8), (57.5, 102.8)], [(0, -8, 3), (10, -9, 10), (20, -23, 5), (34, -23, 4), (34, 23, 4), (20, 23, 5), (10, 9, 10), (0, 8, 3)], [(24.6, -20.6), (29.0, -20.6), (29.0, 20.6), (24.6, 20.6)], ARMS['goggles_hafif'], t=2.4, holes=[[(11.5, -1.5), (20, -12), (20, 12), (11.5, 1.5)]]); return g


def snap_mid(m, start, tol=1.6):
    """Closes a tube at the symmetry plane: its first ring (vertices from index start on, close to z = 0) is moved onto the plane."""
    k = start + np.nonzero(np.abs(m.P[start:, 2]) < tol)[0]; m.P[k, 2] = 0; m.N[k, 2] = 0; m.N[k] = unit(m.N[k])


def g_kalkan():
    """Shield glasses for open helmets: one wrapped lens, brow bar, temples with rubber tips, nose piece."""
    from scipy.interpolate import CubicSpline
    g = Goggle('glasses_kalkan', lambda p: np.hypot(p[..., 0] - 28 + p[..., 1] ** 2 / 330, p[..., 2]) - 90.5); S = g.S; m = g.m; o = LINE['glasses_kalkan']
    ol = Outline(S, o, False, hole=False, into=(40, 0), hmax=11, turn=15); g.ol = ol; q0 = ol.qoff(0.7); poly = half_poly(S, q0, h=40)[0]; q, X, N, F, _ = tri_mesh(S, poly, size=34, bend=70); m.add(X, N, F, 'LENS', g.luv(q), None, 'lens'); B = Offset(S, -2.0); q, X, N, F, _ = tri_mesh(B, poly, size=60, bend=70); m.add(X, -N, F[:, ::-1], 'LENS', g.luv(q), None, 'lens')
    U = g.luv(q0); strips(m, [(S.P(q0), S.N(q0), U), ring(ol, 0, -1.0, 90, U), (B.P(q0), -S.N(q0), U)], 'LENS', False, 'lens')
    # brow bar: runs along the upper edge and turns into the hinge
    k = int(np.argmax(o[:, 0] > 96.5)); top = o[:k]; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(S.P(top), axis=0), axis=1))]); s = np.linspace(0, L[-1], 12); q = np.stack([np.interp(s, L, top[:, i]) for i in (0, 1)], 1); P = S.P(q) + S.N(q) * -0.8; f = s / L[-1]; P[:, 1] -= 1.2; P[0, 2] = 0
    c = np.vstack([P, [(74.5, 14.6, 78.0)]]); r = np.interp(np.arange(len(c)), [0, 7, 11, 12], [4.4, 3.8, 4.9, 4.0]); v0 = len(m.P); wire(m, c, r, 7, mat='GOG', uv=lambda l, a: np.stack([(TEMPLE[0] + 0 * a) + l * 2.6, TEMPLE[1] + 70 + 6 * np.cos(a)], 1) / A_, rn=np.interp(np.arange(len(c)), [0, 10, 11, 12], [2.7, 2.7, 2.0, 0.8]), up=(0, 1, 0), cap_ends=False); snap_mid(m, v0)
    # temples
    C = [(79.6, 14.9, 75.9), (66, 14.0, 83.8), (44, 12.8, 87.4), (22, 12, 88), (0, 10.5, 88), (-20, 7.5, 87), (-34, 0.5, 85.0), (-43, -10, 82), (-48, -21, 78.4)]; T, _ = hug(F_head, C, 6.2); T[0], T[1] = C[0], C[1]; T[2] = (T[2] + C[2]) / 2; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(T, axis=0), axis=1))]); fT = CubicSpline(L, T); t = np.linspace(0, L[-1], 13); Q = fT(t); _, N = hug(F_head, Q, 6.2); N[0] = unit(np.array([.45, 0, .9])); N[1] = unit(N[1] + N[0]); w = np.interp(t / L[-1], [0, .12, .35, .6, 1], [13.0, 11.6, 9.0, 7.0, 8.4]); i = int(np.sum(t < L[-1] * .56))
    side = lambda A, N: unit(np.cross(np.gradient(A, axis=0), N)); W = side(Q, N); W *= np.sign(W[:, 1:2])
    for a, b, mat, th, gw in ((0, i + 1, 'GOG', 3.6, 0), (i, 13, 'BLACK', 4.6, 1.2)):
        x, n_, w_, W_ = Q[a:b], N[a:b], w[a:b] + gw, W[a:b]; prof = [(-.5, 0, -90), (-.36, .5, -35), (.36, .5, 35), (.5, 0, 90), (.36, -.5, 145), (-.36, -.5, 215)]; loops = []; l = t[a:b]
        for y, z, ang in prof + prof[:1]:
            nn = unit(W_ * math.sin(ang * RAD) + n_ * math.cos(ang * RAD)); uv = np.stack([TEMPLE[0] + 300 - l * 2.6, np.full(len(l), TEMPLE[1] - y * 34)], 1) / A_ if mat == 'GOG' else bk('rubber', l, np.full(len(l), 5 + y * 8)); loops.append((x + W_ * (y * w_)[:, None] + n_ * (z * th), nn, uv))
        h = Mesh(); strips(h, loops, mat, False, 'arm' if mat == 'GOG' else '')
        for e, sg in ((0, -1), (-1, 1)): pts = np.array([lp[0][e] for lp in loops[:-1]]); h.add(pts, np.broadcast_to(unit(np.gradient(x, axis=0)[e]) * sg, pts.shape), [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)], mat, np.array([lp[2][e] for lp in loops[:-1]]))
        m.merge(h.orient())
    g.flip = (TEMPLE[0] / A_, (TEMPLE[0] + 384) / A_)
    # nose piece: rubber saddle behind the bridge with two pads
    e = o[::-1]; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]); a = np.array([0, 7, 14, 20]); q = np.stack([np.interp(a, L, e[:, i]) for i in (0, 1)], 1); P = S.P(q) - S.N(q) * 3.2; P[:, 1] += [1.6, 1.6, 1.2, .6]; P[0, 2] = 0
    c = to_face(P[3:] + [[0, -4.5, -1.5]], np.array([[-1., 0, 0]]), 2.4)[0]; v0 = len(m.P); wire(m, np.vstack([P, c]), [2.0, 2.0, 2.0, 1.8, 1.4], 5, strip='rubber', rn=[1.3, 1.3, 1.3, 1.2, 1.2], up=(0, 1, 0), cap_ends=False); snap_mid(m, v0)
    nz = unit(np.array([-.62, .05, -.78])); ay = unit(np.array([.28, 1, -.22])); ay = unit(ay - nz * (ay @ nz)); prism(m, c, np.cross(ay, nz), ay, capsule2d(17, 7.5)[:, ::-1] * [1, -1], 3.0, 1.0, strip='rubber', turn=50); return g


GOG = dict(goggles_yaris=g_yaris, goggles_retro=g_retro, goggles_hafif=g_hafif, glasses_kalkan=g_kalkan)

# ================================================================================================================== straps
STRAP_Y = dict(helmet_yaris=[(150, 0), (408, 0)], helmet_retro=[(150, 0), (408, 2)], helmet_hafif=[(150, 0), (280, 3), (408, 4)], helmet_keci=[(150, 0), (408, 0)],
               helmet_enduro=[(150, 3), (175, 9), (200, 15), (250, 21), (310, 17), (408, 6)], helmet_pist=[(150, 3), (175, 10), (200, 16), (250, 19), (320, 12), (408, 5)])


def strap(h, name, w=40.0, t=1.4):
    """Elastic band from the outrigger around the shell (right half, mirrored into the second strip of the atlas)."""
    B, R = h.B, h.R; path = np.array(STRAP_Y[name], float); full = name not in ('helmet_enduro', 'helmet_pist'); vs = np.array([-.5, 0, .5]) * w; c_ = len(vs); yf = lambda s: interp(s, path[:, 0], path[:, 1]) if len(path) > 2 else np.interp(s, path[:, 0], path[:, 1]); rows = []

    def on(s, off):
        q = B.cyl([(s, yf(s) + v) for v in vs]); hh = np.maximum(0, -R.height(q)); X = B.P(q) + B.N(q) * (off + hh)[:, None]
        if s > 408: X[:, 2] = 0
        return X
    # lift: on open shells the band rides over the edge trim
    ss = np.concatenate([[165 if full else 172], np.linspace(189, 408.407, 14)]); lift = lambda s: 0 if full else 0.9 * sstep(262, 236, s); shell = [on(s, 1.0 + t + lift(s)) for s in ss]; a0 = np.array([(60.5, v, 92.8) for v in vs]); a1 = np.array([(65.4, v, 97.6) for v in vs]); a2 = np.array([(62.4, v, 101.6) for v in vs])
    edge = on(152.0, 8.4) if full else on(158, 3.9); mid = (a2 + edge) / 2 + np.array([0.7, 0, 0.7]) * 2.2; G = np.array([a0, a1, a2, mid, edge] + shell); n = len(G); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G.mean(1), axis=0), axis=1))]); X = L[-1] - L; free_n = 6 if full else 6 + int((ss[1:] <= 262).sum())                        # distance from the back centre
    du, dv = np.gradient(G, axis=0), np.gradient(G, axis=1); N = np.cross(du, dv); N[-1, :, 2] = 0; N = N / np.linalg.norm(N, axis=2, keepdims=True); N *= np.sign(np.sum(N[-1, 1] * [-1, 0, 0])); top, bot = ROW['R']; m = Mesh()
    U = np.stack([np.broadcast_to((8 + X * SCALE_S)[:, None], (n, c_)), np.broadcast_to((top + bot) / 2 - vs * SCALE_S, (n, c_))], -1) / A_; m.add(G.reshape(-1, 3), N.reshape(-1, 3), grid_faces(n, c_), 'GOG', U.reshape(-1, 2), None, 'st')
    for c, sg in ((0, -1), (c_ - 1, 1)): e = unit(np.cross(du[:, c], N[:, c])); e *= np.sign(e[:, 1:2]) * sg; e[-1, 2] = 0; strips(m, [(G[:, c], unit(e), U[:, c], U[0, c]), (G[:, c] - N[:, c] * np.where(np.arange(n) < free_n, t, t + 1.5)[:, None], unit(e), U[:, c], U[0, c])], 'GOG', False, 'st')          # the edge dips into the shell
    k = free_n; b = G[:k] - N[:k] * t; m.add(b.reshape(-1, 3), -N[:k].reshape(-1, 3), grid_faces(k, c_), 'GOG', U[:k].reshape(-1, 2), None, 'st')
    # slider
    s = 218; C = on(s, 1.0 + t + lift(s)); c = C[1]; ey = unit(C[-1] - C[0]); q = on(s + 4, 1.0 + t + lift(s)); ex = unit(C[1] - q[1]); ex = unit(ex - ey * (ex @ ey)); nn = np.cross(ex, ey); nn *= np.sign(nn @ B.N(B.cyl([(s, yf(s))]))[0]); a, b_ = 7.0, w / 2 + 2.6; lo = np.array([(-a, -b_), (a, -b_), (a, b_), (-a, b_)]); hi = lo * [0.72, 0.93]
    lo3, hi3 = c + lo[:, :1] * ex + lo[:, 1:] * ey - nn * 1.6, c + hi[:, :1] * ex + hi[:, 1:] * ey + nn * 1.8; g = Mesh(); g.add(hi3, np.broadcast_to(nn, (4, 3)), [(0, 1, 2), (0, 2, 3)], 'BLACK', bk('grain', hi[:, 1] + 30, 10 + hi[:, 0]))
    for i in range(4): j = (i + 1) % 4; o = unit((lo3[i] + lo3[j]) / 2 - c + nn * 1.2); g.add(np.array([lo3[i], lo3[j], hi3[j], hi3[i]]), np.broadcast_to(unit(o + nn * .5), (4, 3)), [(0, 1, 2), (0, 2, 3)], 'BLACK', bk('grain', np.array([0, 20, 20, 0.]), np.array([4, 4, 7, 7.])))
    g.orient(); m.merge(g); m.orient(); l = m.mirrored(); st = np.array([x == 'st' for x in l.T]); vi = np.unique(l.F[st]); l.UV[vi, 1] += (ROW['L'][0] - ROW['R'][0]) / A_; return Mesh().merge(m).merge(l).clean()


# ================================================================================================================== shared goggle atlas
def paint_goggles():
    """0 = frames and strap base, 1 = outriggers and strap edge, 2 = accents, 3 = print."""
    P = Paint(1024, 4, rough=0.36); y = P.poly
    for c, ch in ((1, 'R'), (2, 'G'), (3, 'B')): y(ch, [(965, 10 + 50 * c), (1005, 10 + 50 * c), (1005, 50 + 50 * c), (965, 50 + 50 * c)])
    ch = lambda nm: (lambda p: np.stack([CHART[nm][0] + p[:, 0] * 2.6, CHART[nm][1] - p[:, 1] * 2.6], 1)); f = ch('goggles_yaris'); y('G', f(np.array([(-5, 60), (22, 60), (30, 30), (-5, 30)]))); f = ch('goggles_retro'); y('R', f(np.array([(-5, 6), (62, -4), (120, -12), (120, -70), (-5, -70)])))
    y('G', f(np.array([(-5, 9.5), (62, -0.5), (120, -8.5), (120, -12), (62, -4), (-5, 6)]))); f = ch('goggles_hafif'); y('G', f(np.array([(40, 60), (120, 60), (120, 6), (92, 6)])))
    from PIL import Image
    for nm, X in ARMS.items():                             # outriggers: secondary colour with an accent line and pressed ribs
        f = lambda p, X=X: np.stack([X[0] + np.asarray(p, float)[:, 0] * 2.6, X[1] - np.asarray(p, float)[:, 1] * 2.6], 1); y('R', f([(-3, -27), (46, -27), (46, 27), (-3, 27)]))
    f = lambda p: np.stack([ARMS['goggles_yaris'][0] + np.asarray(p, float)[:, 0] * 2.6, ARMS['goggles_yaris'][1] - np.asarray(p, float)[:, 1] * 2.6], 1); y('G', f([(11.5, -9), (20, -20.8), (20, 20.8), (11.5, 9)])); y('G', f([(27.6, -27), (46, -27), (46, 27), (27.6, 27)]), 0)
    f = lambda p: np.stack([ARMS['goggles_hafif'][0] + np.asarray(p, float)[:, 0] * 2.6, ARMS['goggles_hafif'][1] - np.asarray(p, float)[:, 1] * 2.6], 1); y('G', f([(-3, -27), (9, -27), (9, 27), (-3, 27)]))
    T = TEMPLE                                             # temples: one row per side so that the print reads forwards on both
    for dy, x0, x1 in ((0, 268, 330), (40, 54, 116)): P.text('B', 'KEÇİ', (0, 0), 11.5, tf=lambda p, dy=dy: np.stack([T[0] + 192 + p[:, 0], T[1] + dy - p[:, 1]], 1), stretch=1.4); y('G', [(T[0] + x0, T[1] + dy - 19), (T[0] + x1, T[1] + dy - 19), (T[0] + x1, T[1] + dy + 19), (T[0] + x0, T[1] + dy + 19)])
    y('R', [(T[0] - 20, T[1] + 62), (T[0] + 330, T[1] + 62), (T[0] + 330, T[1] + 90), (T[0] - 20, T[1] + 90)]); y('G', [(T[0] - 20, T[1] + 62), (T[0] + 42, T[1] + 62), (T[0] + 42, T[1] + 90), (T[0] - 20, T[1] + 90)])
    rng = np.arange(-330, 331, 1.0)
    for side, sg in (('R', 1), ('L', -1)):                 # the design is drawn in unrolled coordinates X (seen from outside, 0 = back centre, + = right side of the head)
        a, b = ROW[side]; cy = (a + b) / 2; tf = lambda p, sg=sg, cy=cy: np.stack([8 + sg * p[:, 0] * SCALE_S, cy - p[:, 1] * SCALE_S], 1); ok = lambda x: x * sg > -16
        box = lambda x0, x1, y0, y1: np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float); x0, x1 = (-16, 340) if sg > 0 else (-340, 16); P.poly('rough', box(x0, x1, -22, 22), 200, tf)
        P.poly('R', box(x0, x1, 13.5, 22), 255, tf); P.poly('R', box(x0, x1, -22, -13.5), 255, tf); P.poly('G', box(x0, x1, 12, 13.5), 255, tf); P.poly('G', box(x0, x1, -13.5, -12), 255, tf)
        for X in (118, -118): (P.text('B', 'KEÇİ', (X, 0), 17, tf=tf, stretch=1.18), P.text('rough', 'KEÇİ', (X, 0), 17, tf=tf, stretch=1.18, val=70)) if ok(X) else None
        P.mark('B', (0, 0), 10.5, 0, tf); P.mark('rough', (0, 0), 10.5, 0, tf, under=200)
        for X in np.arange(24, 80, 5.4):                   # silicone grip print: chevrons that point forwards
            for s2 in (1, -1):
                q = np.array([(0, 9), (2.6, 9), (6.2, 0), (2.6, -9), (0, -9), (3.6, 0)]) * [s2, 1] + [X * s2, 0]
                if ok(X * s2): P.poly('G', q, 255, tf); P.poly('rough', q, 80, tf)
        for X in np.arange(172, 330, 5.4):
            for s2 in (1, -1):
                k = 9 * np.clip((330 - X) / 120, .25, 1); q = np.array([(0, k), (2.6, k), (2.6 + 3.6 * k / 9, 0), (2.6, -k), (0, -k), (3.6 * k / 9, 0)]) * [s2, 1] + [X * s2, 0]
                if ok(X * s2): P.poly('G', q, 255, tf); P.poly('rough', q, 80, tf)
    # normal map: ribs on the retro frame, pressed grooves on the outriggers, weave on the straps
    yy, xx = np.mgrid[0:1024, 0:1024].astype(np.float32); C = CHART['goggles_retro']; q = np.stack([(xx[20:264, 324:560] - C[0]).ravel() / 2.6, (C[1] - yy[20:264, 324:560]).ravel() / 2.6], 1); L = LINE['goggles_retro']; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]); i = cKDTree(L).query(q)[1]; w = np.clip(np.minimum(s[i] - 118, 176 - s[i]) / 1.5, 0, 1) + np.clip(np.minimum(s[i] - 8, 52 - s[i]) / 1.5, 0, 1)
    P.h[20:264, 324:560] = (0.42 * w * np.sin(s[i] * 2 * math.pi / 6.4)).reshape(244, 236)
    for r in ROW.values(): k = slice(*r); P.h[k] = 0.10 * np.sin(xx[k] * 2 * math.pi / 4.0) * np.sin(yy[k] * 2 * math.pi / 4.0) + 0.5 * (P.down('G')[k] * (np.abs(yy[k] - sum(r) / 2) < 30))
    X = ARMS['goggles_retro']; k = (slice(X[1] - 70, X[1] + 70), slice(X[0], X[0] + 60)); P.h[k] = 0.5 * np.clip(np.sin((yy[k] - X[1]) * 2 * math.pi / 13) * 2, -1, 1) * np.clip((55 - (xx[k] - X[0])) / 4, 0, 1) * np.clip((xx[k] - X[0] - 18) / 4, 0, 1); P.mm = 1 / 2.6
    return P


def lens_sheet():
    """Mirror coatings, one per lens (metal colours, sRGB) with a small print in the lower corner."""
    W, H = 512, 1024; im = np.zeros((H, W, 3)); yy, xx = np.mgrid[0:H, 0:W]; hexc = lambda s: np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], float)
    for (nm, y0), cols in zip(LENS_Y.items(), (('ff9a2e', 'f0483e', 'b0389a', '5a3fc0'), ('ffd98a', 'e8a83c', 'b8702a', '7a4a24'), ('9af0e0', '3fc4dc', '2f86d8', '3a52b0'), ('d8f06a', '58d07a', '1f9a94', '1f5f9a'))):
        k = (yy >= y0) & (yy < y0 + 250); t = np.clip((yy - y0) / 215 + 0.10 * np.cos((xx - 256) / 256 * math.pi * 1.2) - 0.06, 0, 1) * 3; i = np.clip(t.astype(int), 0, 2); f = (t - i)[..., None]; c = np.array([hexc(s) for s in cols]); v = c[i] * (1 - f) + c[np.minimum(i + 1, 3)] * f; im[k] = v[k]
    P = Paint(1024, 4); D = np.ones((H, W))
    for nm, y0 in LENS_Y.items():
        X, Y = {'goggles_yaris': (-76, -28.5), 'goggles_retro': (-60, -21), 'goggles_hafif': (-72, -25.5), 'glasses_kalkan': (-76, 13)}[nm]; P.text('B', 'KEÇİ', (X, Y), 5.0, 0 if nm != 'glasses_kalkan' else 3, lambda p, y0=y0: np.stack([256 + p[:, 0] * 2.3, y0 + 110 - p[:, 1] * 2.3], 1)); b = dict(goggles_yaris=3.0, goggles_hafif=1.2).get(nm, 0)
        if b: s = slice(y0, y0 + 250); yy_, xx_ = np.mgrid[y0:y0 + 250, 0:W]; q = np.stack([np.abs(xx_.ravel() - 256) / 2.3, (y0 + 110 - yy_.ravel()) / 2.3], 1); d = poly_dist(LINE[nm], q, False); d = np.where(inside(np.vstack([LINE[nm], [(-9, -17), (-9, 42)]]), q), d, 0); D[s] = np.clip((d - b) * 2.3 + .5, 0, 1).reshape(250, W)
    k = P.down('B')[:, :512, None]; im = im * D[..., None] + 26 * (1 - D[..., None]); return np.clip(im * (1 - 0.85 * k) + 245 * 0.85 * k, 0, 255) / 255


# ================================================================================================================== gaiter
NECK = lambda P: sstep(-100, -205, P[:, 1])               # weight of the neck bone (custom vertex attribute _NECK): 0 = head ... 1 = neck


def gaiter(quick=False):
    """Fabric head: thin balaclava with a stretch tube pulled over nose and mouth, bunched folds around the neck. Returns mesh and paint."""
    n = 28; ang = np.linspace(-math.pi, math.pi, n + 1); ang = ang - 0.42 * np.sin(ang); ca, sa = np.cos(ang), np.sin(ang); cx = neck_x; rows, hem = gait_rows(ang)

    def solve(y, D):
        """Distance from the neck axis to the head surface along D."""
        O = np.stack([cx(y), y, 0 * y], -1); lo, hi = np.zeros(len(y)), np.full(len(y), 170.0)
        for _ in range(38): m = (lo + hi) / 2; i = F_gait(O + D * m[:, None]) < 0; lo = np.where(i, m, lo); hi = np.where(i, hi, m)
        return O, lo
    flat = np.stack([ca, 0 * ca, sa], -1); X = []
    for y, off in rows: O, t = solve(y, flat); X.append(O + flat * (t + 1.6 + 5.0 * sstep(-150, -225, y) + off)[:, None])
    X = np.array(X); nt = len(X); C = []
    for i, e in enumerate((0.0, 0.12, 0.42, 0.74)): el = e * math.pi / 2; D = np.stack([ca * math.cos(el), np.full(n + 1, math.sin(el)), sa * math.cos(el)], -1); y = hem + (16 - hem) * sstep(0, .3, e) - (1.5 if i == 0 else 0); O, t = solve(y, D); C.append(O + D * (t + 0.2)[:, None])
    C = np.array(C); m = Mesh()

    def skin(X, V, tag):
        X = X.copy(); X[:, -1] = X[:, 0]; F = np.array(grid_faces(len(X), n + 1)); p = X.reshape(-1, 3); fn = np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]]); r0 = p[F].mean(1) - np.repeat(X.mean(1), n * 2, 0)[:len(F)]
        if np.sum(fn * r0) < 0: F = F[:, ::-1]; fn = -fn
        N = np.zeros_like(p); [np.add.at(N, F[:, k], fn) for k in range(3)]; N = N.reshape(X.shape); N[:, 0] = N[:, -1] = N[:, 0] + N[:, -1]; N = unit(N.reshape(-1, 3)).reshape(X.shape)          # normals from the faces: the winding stays consistent in every fold
        U = np.stack([np.broadcast_to((ang + math.pi) / (2 * math.pi), X.shape[:2]), np.broadcast_to(np.asarray(V)[:, None], X.shape[:2])], -1)
        m.add(p, N.reshape(-1, 3), F, 'GAI', U.reshape(-1, 2), None, tag); return X, N, U
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=2).mean(1))]); v = L / L[-1]; X, N, U = skin(X, 0.985 - 0.70 * v, 'tube'); LC = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=2).mean(1))]); C, NC, UC = skin(C, 0.275 - 0.24 * LC / (LC[-1] * 1.12), 'cap')
    O, t = solve(np.array([16.0]), np.array([[0, 1.0, 0]])); m.add(np.vstack([C[-1][:-1], O + [[0, t[0], 0]]]), np.vstack([NC[-1][:-1], [[0, 1, 0]]]), [(i, (i + 1) % n, n) for i in range(n)], 'GAI', np.vstack([UC[-1][:-1], [[.5, .01]]]), None, 'cap'); f = m.F[-n:]; fn = np.cross(m.P[f[:, 1]] - m.P[f[:, 0]], m.P[f[:, 2]] - m.P[f[:, 0]]); m.F[-n:] = f if fn[:, 1].sum() > 0 else f[:, ::-1]
    # rolled lower hem, dark inner wall and floor: nothing to see through when the neck is seen from below
    I = np.stack([X[0], X[2] + [0, 6, 0]]); c_ = I.mean(1, keepdims=True); I = I + (c_ - I) * [1, 0, 1] * np.array([0.05, 0.11])[:, None, None]; dn = np.broadcast_to([0, -1.0, 0], X[0].shape); r = Mesh(); r.add(np.vstack([X[0], I[0]]), np.vstack([dn, dn]), grid_faces(2, n + 1), 'GAI', np.vstack([U[0], U[0]]), None, 'in')
    r.add(I.reshape(-1, 3), unit(((c_ - I) * [1, 0, 1]).reshape(-1, 3)), grid_faces(2, n + 1), 'GAI', np.vstack([U[0], U[0]]), np.repeat([[.55], [.10]], n + 1, 0) * np.ones((1, 3)), 'in'); r.add(np.vstack([I[1][:-1], I[1].mean(0) + [0, 8, 0]]), np.broadcast_to([0, -1.0, 0], (n + 1, 3)), [(i, (i + 1) % n, n) for i in range(n)], 'GAI', np.vstack([U[0][:-1], [[.5, .98]]]), np.full((n + 1, 3), .08), 'in'); m.merge(r.orient())
    # ---- paint: 0 = tube, 1 = balaclava and mountain ridge, 2 = contour lines, 3 = goats and hem line
    G = Paint(1024, 4, rough=0.86); px = lambda a, v: np.stack([(np.asarray(a) / math.pi * .5 + .5) * 1024, (0.985 - 0.70 * np.asarray(v)) * 1024], 1); G.poly('R', [(0, 0), (1024, 0), (1024, 285), (0, 285)]); aa = np.linspace(-math.pi, math.pi, 721); vy = lambda y: float(np.interp(y, [np.mean(r_[0]) for r_ in rows], v)); mv = 0.70 * 1024 / L[-1]
    mm_ = lambda d: vy(-117) + d / L[-1]; ridge = 23 * np.abs(np.sin(aa * 1.5 + .4)) * (0.7 + .3 * np.cos(aa * 3)) + 5.5 * np.abs(np.sin(aa * 7)) + 2.2 * np.abs(np.sin(aa * 19)); G.poly('R', np.vstack([px(aa, mm_(ridge)), [(1030, 1030), (-6, 1030)]]))
    for i in range(4): G.stroke('G', px(aa, mm_(4.2 + 4.8 * i + ridge * (1 - 0.10 * i))), 4.6 - 0.8 * i)
    G.stroke('B', px(aa, np.full(721, 1 - 8.6 / L[-1])), 4.6); mu = 1024 / 560
    for a in (0.80, -0.80): c = px([a], [vy(-52)])[0]; G.mark('B', (0, 0), 14.5, 0, lambda p, c=c: np.stack([c[0] + p[:, 0] * mu, c[1] - p[:, 1] * mv], 1))
    y, x = np.mgrid[0:1024, 0:1024]; G.mm = L[-1] / (0.70 * 1024); lowk = np.clip((y - px([0], [vy(-112)])[0, 1]) / 60, 0, 1); seam = (0.985 - .70 * (1 - 5.6 / L[-1])) * 1024
    G.h[:] = 0.05 * np.sin(x * math.pi * 2 / 4) * np.sin(y * math.pi * 2 / 4) + noise((1024, 1024), (6, 26), 3) * 0.55 * lowk + noise((1024, 1024), (22, 12), 8) * 0.20; G.h -= (0.8 * np.exp(-((y - seam) / 1.5) ** 2)).astype(np.float32); G.h += (0.25 * (np.abs(y - seam) < 5) * np.sin(x * math.pi * 2 / 9)).astype(np.float32)
    if not quick: f = 0.62 - 0.34 * sstep(-95, -125, m.P[:, 1:2]); T_ = np.array(m.T); vi = np.ones(len(m.P), bool); vi[np.unique(m.F[T_ == 'in'])] = False; a_ = vertex_ao(m, (), 64, 45.0, mask=vi); m.C = m.C * np.where(vi[:, None], f + (1 - f) * a_[:, None], 1)
    return m, G
