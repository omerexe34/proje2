"""Goggles, shield glasses and goggle straps. Millimetres, game axes.
All goggles and straps share one mask atlas (material key GOG) and one lens texture (key LENS)."""
from gear_head_base import *
from gear_head_tex import hexdist, noise
from PIL import ImageChops

A_ = 1024.0
SW = {c: ((985 + 0.0) / A_, (30 + 50 * c) / A_) for c in range(4)}                                    # solid colour swatches
SCALE_S = 3.0                                                                                          # strap: px per mm
ROW = dict(R=(590, 728), L=(734, 872))                                                                 # strap strips (top, bottom px)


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

    def lens(self, inset=7.4, depth=2.4, size=42):
        """Lens: sits inside the frame, its edge runs under the lip."""
        ol, L = self.ol, Offset(self.S, -depth); q0 = ol.qoff(inset); poly = half_poly(self.S, q0, h=size)[0]; q, X, N, F, _ = tri_mesh(L, poly, size=size, bend=70); self.m.add(X, N, F, 'LENS', self.luv(q), None, 'lens')

    def wall(self, prof, mat='GOG', col=None, strip=None, v0=1.0, c=1.0):
        """Part of the frame: profile [(s, n, angle)] along the outline."""
        v, loops, t = v0, [], Mesh()
        for i, (s, n, a) in enumerate(prof):
            if i: v += math.hypot(s - prof[i - 1][0], n - prof[i - 1][1])
            if s > 0: s = s * wide(self.name, self.ol.q)
            u = (self.uv(self.ol.qoff(s)) if col is None else sw(col, len(self.ol))) if mat == 'GOG' else loopuv(self.ol, strip or 'rubber', v); loops.append(ring(self.ol, s, n, a, u))
        strips(t, loops, mat, False); t.C *= c; self.m.merge(t)

    def foam(self, s0, n0, flare=5.0, puff=1.6):
        """Three layers of foam from the back of the frame to the face, each with a round edge. They run 7 mm into the old face form: the heads of face_<rider>.glb have flatter cheeks."""
        ol = self.ol; A = ol.at(s0, n0); D = -ol.N; A[ol.mid, 2] = 0; E = to_face(A, D, off=-7.0); E[ol.mid, 2] = 0; d = E - A; out = -ol.S; z = ol.mid; L = np.linalg.norm(d, axis=1); d = d * (np.clip(L, 4.0, 60) / np.maximum(L, 1e-3))[:, None]
        for (t0, t1), (v0, v1) in zip(((0, .34), (.34, .70), (.70, 1.0)), ((.5, 7.6), (8.8, 16.2), (17.2, 24.4))):
            loops = []
            for t, v, a in ((t0, v0, 35), (t1, v1, 130)):
                P = A + d * t + out * (flare * t + puff * (.35 if t == 0 else 1.0)); P[z, 2] = 0; N = out * math.sin(a * RAD) + ol.N * math.cos(a * RAD); N[z, 2] = 0; loops.append((P, unit(N), *loopuv(ol, 'foam', v)))
            strips(self.m, loops, 'BLACK', False)
        self.depth = L

    def post(self, s, y, r=2.7, h=2.6):
        """Post that holds the tear-off films."""
        q = np.array([[s, y]], float); S = Offset(self.S, -2.4); lathe(self.m, S.P(q)[0], S.N(q)[0], [(r + .7, -.3, 20), (r - .3, h * .5, 5), (r, h - .5, 40), (.01, h, 90)], 7, 'GOG', lambda P, a, d: sw(1, len(P)))

    def hinge(self, p, r=5.0, h=20.0):
        """Barrel hinge between frame and outrigger, with a cap at each end."""
        p = np.asarray(p, float); lathe(self.m, p - [0, h / 2, 0], (0, 1, 0), [(.01, 0, -90), (r - .9, 0, -80), (r, 1.0, 0), (r, h - 1.0, 0), (r - .9, h, 80), (.01, h, 90)], 8, 'GOG', lambda P, a, d: sw(1, len(P)), up=(1, 0, 0))

    def arm(self, plan, outline, slot, chart, t=3.2, bow=260.0, holes=()):
        """Outrigger: bent plate with a slot for the strap, on its own chart of the atlas."""
        R = Ruled(plan, bow); uv = lambda q: np.stack([chart[0] + np.atleast_2d(q)[:, 0] * 2.6, chart[1] - np.atleast_2d(q)[:, 1] * 2.6], 1) / A_; hs = [round_poly(slot, 1.6)] + [round_poly(h, 2) for h in holes]; plate(self.m, R, round_poly(outline), t, ('GOG', uv), ('GOG', uv), bevel=1.3, size=34, hmax=18, turn=42, holes=hs, round_edge=True, bend=60, bot_size=60)
        return R

    def done(self, ao=True):
        me = self.m.clean().orient(); l = me.mirrored({'lens': (0.0, 1.0), 'arm': getattr(self, 'flip', (0, 0))}); i = np.unique(l.F[np.array(l.T) == 'arm']); l.UV[i, 1] += 40 / A_; me = Mesh().merge(me).merge(l).clean(); self.tris = me.tris
        if ao: a = vertex_ao(me, (face_mesh(),), 48, 40.0); k = np.zeros(len(me.P), bool); k[np.unique(me.F[np.array(me.M) == 'LENS'])] = True; me.C = me.C * np.where(k, 1, 0.2 + 0.8 * a)[:, None]
        return me


_face = []


def face_mesh():
    if not _face:
        S = Dome(F_face, (0, -20, 0), step=1.0); m = Mesh(); g = np.linspace(0, 2 * math.pi, 41)[:-1]; r = np.linspace(4, 90, 14); q = np.array([(a * math.cos(t), a * math.sin(t)) for a in r for t in g]); F = grid_faces(14, 40, closed=True); m.add(S.P(q), S.N(q), F, 'X'); _face.append(Mesh().merge(m).merge(m.mirrored()).orient())
    return _face[0]


CHART = dict(goggles_yaris=(6, 140), goggles_retro=(330, 140), goggles_hafif=(654, 140), glasses_kalkan=(6, 420)); LENS_Y = dict(goggles_yaris=0, goggles_retro=250, goggles_hafif=500, glasses_kalkan=750)
ARMS = dict(goggles_yaris=(8, 950), goggles_retro=(138, 950), goggles_hafif=(268, 950)); TEMPLE = (560, 905)
LINE = dict(                                               # outer edge of the frame, for glasses of the lens (arc mm, y): from the top centre round the side to the nose
    goggles_yaris=flow([(0, 45.5), (30, 46), (64, 43), (91, 33), (104, 14), (104.5, -9), (95, -31), (77, -45.5), (56, -49.5), (37, -45), (22, -33), (10, -22), (0, -18.5)]),
    goggles_retro=flow([(0, 40.5), (30, 40.5), (60, 38), (82, 28.5), (92, 11), (91, -11), (81, -28), (63, -39), (43, -40), (27, -31), (13.5, -19.5), (0, -14.5)]),
    goggles_hafif=flow([(0, 40.5), (32, 42.5), (66, 41), (92, 31), (103, 12), (101.5, -10.5), (90, -31), (70, -43.5), (49, -43.5), (32, -33.5), (16, -20.5), (0, -15.5)]),
    glasses_kalkan=flow([(0, 24.5), (32, 26), (62, 25.5), (88, 21.5), (98, 13), (95, -1), (80, -16), (60, -25.5), (42, -26), (27, -18.5), (14, -6), (0, -1.5)]))
WIDE = dict(goggles_yaris=([0, 45, 88, 104], [1.0, 1.0, 1.55, 1.75]), goggles_retro=([0, 50, 80, 92], [1.0, 1.0, 1.25, 1.35]), goggles_hafif=([0, 50, 90, 103], [1.0, 1.0, 1.5, 1.7]), glasses_kalkan=([0, 9], [1, 1]))


def wide(nm, q):
    """The frame is broader at the temples and slim above the nose."""
    return np.interp(q[:, 0], *WIDE[nm]) * np.where((q[:, 1] < -14) & (q[:, 0] < 40), .86, 1.0)


INSET = dict(goggles_yaris=6.6, goggles_retro=9.0, goggles_hafif=4.6, glasses_kalkan=0)


def g_yaris():
    """Wide race goggle: cylindrical lens in a deep bevelled frame, triple foam, hinged outriggers, tear-off posts."""
    g = Goggle('goggles_yaris', lambda p: np.hypot(p[..., 0] - 23 + 0.05 * p[..., 1], p[..., 2]) - 100); g.outline(hmax=9.5, turn=10); g.lens(6.2, size=26)
    g.wall([(6.8, -3.0, -92), (6.4, 0.2, -50), (4.9, 0.9, -5), (4.4, 1.9, -20), (1.6, 1.5, 22), (-0.9, -1.6, 58), (-1.4, -7.4, 90)]); g.wall([(-1.4, -7.4, 100), (0.6, -7.7, 100), (0.6, -11.0, 95)], 'BLACK', strip='mesh', v0=10); g.wall([(0.6, -11.0, 5), (-1.8, -11.4, 40), (-2.3, -15.2, 95)], col=1); g.foam(0.2, -15.2)
    g.arm([(74.0, 79.0), (70, 86.5), (66.5, 92), (62, 98), (56.5, 103.5)], [(-3, -13, 4), (8, -12, 10), (17, -26.4, 6), (31.5, -26.4, 4), (31.5, 26.4, 4), (17, 26.4, 6), (8, 12, 10), (-3, 13, 4)], [(21.0, -23.0), (26.4, -23.0), (26.4, 23.0), (21.0, 23.0)], ARMS['goggles_yaris'], t=4.2); g.hinge((71.5, 0, 83.4), 4.6, 22); g.post(88, 2); return g


def g_retro():
    """Old-school goggle: chunky ribbed frame, flatter recessed lens, thick foam."""
    g = Goggle('goggles_retro', lambda p: se2(p[..., 0] - 18, p[..., 2], 104, 92, 2.6)); g.outline(hmax=9.5, turn=10); g.lens(8.6, 4.4, size=28)
    g.wall([(9.0, -4.8, -92), (8.2, 0.6, -50), (5.0, 2.4, 0), (0.6, -0.6, 46), (-0.6, -6.0, 92)]); g.wall([(-0.6, -6.0, 100), (1.2, -6.4, 100), (1.2, -10.8, 95)], 'BLACK', strip='mesh', v0=10); g.wall([(1.2, -10.8, 5), (-1.0, -11.2, 40), (-1.2, -15.6, 95)], col=1); g.foam(0.6, -15.6, 6.0, 2.4)
    g.arm([(76.5, 72), (73.5, 80), (69, 88.5), (63.5, 97), (57, 103.2)], [(-2, -15, 4), (12, -15, 14), (24, -26.4, 5), (38.0, -26.4, 4), (38.0, 26.4, 4), (24, 26.4, 5), (12, 15, 14), (-2, 15, 4)], [(27.4, -23.0), (33.4, -23.0), (33.4, 23.0), (27.4, 23.0)], ARMS['goggles_retro'], t=3.6); return g


def g_hafif():
    """Slim goggle: toric lens, thin bevelled rim, light skeleton outriggers."""
    g = Goggle('goggles_hafif', lambda p: np.hypot(p[..., 0] - 26 + p[..., 1] ** 2 / 300, p[..., 2]) - 96.5); g.outline(hmax=9.5, turn=10); g.lens(4.2, 1.8, size=26)
    g.wall([(4.6, -2.2, -92), (4.0, 0.5, -45), (2.4, 0.9, 10), (0.0, -1.0, 55), (-0.6, -4.6, 92)]); g.wall([(-0.6, -4.6, 100), (0.8, -4.9, 100), (0.8, -8.4, 95)], 'BLACK', strip='mesh', v0=12); g.wall([(0.8, -8.4, 5), (-1.2, -8.8, 40), (-1.5, -12.6, 95)], col=1); g.foam(0.2, -12.6, 5.0)
    g.arm([(76.0, 76.5), (72, 84), (68, 91), (63, 98), (57, 103.2)], [(-2, -10, 3), (10, -10, 10), (20, -26, 5), (34, -26, 4), (34, 26, 4), (20, 26, 5), (10, 10, 10), (-2, 10, 3)], [(24.2, -23.0), (29.4, -23.0), (29.4, 23.0), (24.2, 23.0)], ARMS['goggles_hafif'], t=3.0, holes=[[(11.5, -1.5), (20, -14), (20, 14), (11.5, 1.5)]]); g.hinge((73.6, 0, 80.2), 3.9, 17); return g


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
STRAP_W = dict(helmet_yaris=36.0, helmet_karbon=36.0, helmet_hafif=36.0, helmet_enduro=36.0, helmet_retro=40.0)
STRAP_Y = dict(helmet_yaris=[(150, -4), (190, -3), (300, 10), (365, 22), (408, 24)], helmet_retro=[(150, -4), (290, 6), (408, 14)], helmet_hafif=[(150, -4), (190, -3), (300, 9), (365, 20), (408, 22)], helmet_karbon=[(150, -4), (190, -3), (300, 13), (365, 28), (408, 31)],
               helmet_enduro=[(150, -2), (190, 0), (300, 16), (365, 31), (408, 33)], helmet_pist=[(150, 3), (175, 10), (200, 16), (250, 19), (320, 12), (408, 5)])


def strap(h, name, w=45.0, t=1.8):
    """Elastic band from the outrigger around the shell (right half, mirrored into the second strip of the atlas)."""
    B, R = h.B, h.R; path = np.array(STRAP_Y[name], float); full = name != 'helmet_pist'; vs = np.array([-.5, 0, .5]) * w; c_ = len(vs); yf = lambda s: interp(s, path[:, 0], path[:, 1]) if len(path) > 2 else np.interp(s, path[:, 0], path[:, 1]); rows = []

    def on(s, off):
        q = B.cyl([(s, yf(s) + v) for v in vs]); hh = np.maximum(0, -R.height(q)); X = B.P(q) + B.N(q) * (off + hh)[:, None]
        if s > 408: X[:, 2] = 0
        return X
    # lift: on open shells the band rides over the edge trim
    ss = np.concatenate([[165 if full else 172], np.linspace(189, 408.407, 14)]); lift = lambda s: 0 if full else 0.9 * sstep(262, 236, s); shell = [on(s, 1.0 + t + lift(s)) for s in ss]; a0 = np.array([(58.0, v, 93.6) for v in vs]); a1 = np.array([(63.6, v, 99.0) for v in vs]); a2 = np.array([(61.6, v, 104.0) for v in vs])
    edge = on(152.0, 8.6) if full else on(158, 4.2); mid = (a2 + edge) / 2 + np.array([0.7, 0, 0.7]) * 2.2; G = np.array([a0, a1, a2, mid, edge] + shell); n = len(G); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G.mean(1), axis=0), axis=1))]); X = L[-1] - L; free_n = 6 if full else 6 + int((ss[1:] <= 262).sum())                        # distance from the back centre
    du, dv = np.gradient(G, axis=0), np.gradient(G, axis=1); N = np.cross(du, dv); N[-1, :, 2] = 0; N = N / np.linalg.norm(N, axis=2, keepdims=True); N *= np.sign(np.sum(N[-1, 1] * [-1, 0, 0])); top, bot = ROW['R']; m = Mesh()
    U = np.stack([np.broadcast_to((8 + X * SCALE_S)[:, None], (n, c_)), np.broadcast_to((top + bot) / 2 - vs * SCALE_S, (n, c_))], -1) / A_; m.add(G.reshape(-1, 3), N.reshape(-1, 3), grid_faces(n, c_), 'GOG', U.reshape(-1, 2), None, 'st')
    for c, sg in ((0, -1), (c_ - 1, 1)): e = unit(np.cross(du[:, c], N[:, c])); e *= np.sign(e[:, 1:2]) * sg; e[-1, 2] = 0; strips(m, [(G[:, c], unit(e), U[:, c], U[0, c]), (G[:, c] - N[:, c] * np.where(np.arange(n) < free_n, t, t + 1.5)[:, None], unit(e), U[:, c], U[0, c])], 'GOG', False, 'st')          # the edge dips into the shell
    k = free_n; b = G[:k] - N[:k] * t; m.add(b.reshape(-1, 3), -N[:k].reshape(-1, 3), grid_faces(k, c_), 'GOG', U[:k].reshape(-1, 2), None, 'st')
    # slider: three-bar buckle that shortens the band
    s = 222; fr = lambda x, v, o: (lambda q: B.P(q) + B.N(q) * (o + np.maximum(0, -R.height(q)) + lift(s))[:, None])(B.cyl([(s + x, yf(s) + v)])); g = Mesh(); b_ = w / 2
    for x0, x1, v0, v1, h_ in ((-10, -5, -b_ - 2.6, b_ + 2.6, 3.2), (5, 10, -b_ - 2.6, b_ + 2.6, 3.2), (-5, 5, -b_ - 2.6, -b_ - .1, 2.8), (-5, 5, b_ + .1, b_ + 2.6, 2.8)):
        lo3 = np.vstack([fr(x, v, t + .4) for x, v in ((x0, v0), (x1, v0), (x1, v1), (x0, v1))]); hi3 = np.vstack([fr(x, v, t + h_) for x, v in ((x0 + .7, v0 + .7), (x1 - .7, v0 + .7), (x1 - .7, v1 - .7), (x0 + .7, v1 - .7))]); c = lo3.mean(0); nn = unit(hi3.mean(0) - c); g.add(hi3, np.broadcast_to(nn, (4, 3)), [(0, 1, 2), (0, 2, 3)], 'BLACK', bk('grain', np.array([0, 3, 3, 0.]), np.array([4, 4, 14, 14.])))
        for i in range(4): j = (i + 1) % 4; o = unit((lo3[i] + lo3[j]) / 2 - c); g.add(np.array([lo3[i], lo3[j], hi3[j], hi3[i]]), np.broadcast_to(unit(o + nn * .7), (4, 3)), [(0, 1, 2), (0, 2, 3)], 'BLACK', bk('grain', np.array([0, 20, 20, 0.]), np.array([4, 4, 7, 7.])))
    g.orient(); m.merge(g); m.orient(); l = m.mirrored(); st = np.array([x == 'st' for x in l.T]); vi = np.unique(l.F[st]); l.UV[vi, 1] += (ROW['L'][0] - ROW['R'][0]) / A_; return Mesh().merge(m).merge(l).clean()


# ================================================================================================================== shared goggle atlas
def strip_only(P, side):
    """White inside the strip of one side."""
    n = P.size * P.ss; im = Image.new('L', (n, n), 0); ImageDraw.Draw(im).rectangle([0, ROW[side][0] * P.ss, n, ROW[side][1] * P.ss - 1], fill=255); return im


def paint_goggles():
    """0 = frames and strap base, 1 = outriggers and strap edge, 2 = accents, 3 = print."""
    from PIL import Image
    P = Paint(1024, 4, rough=0.36); y = P.poly
    for c, ch in ((1, 'R'), (2, 'G'), (3, 'B')): y(ch, [(965, 10 + 50 * c), (1005, 10 + 50 * c), (1005, 50 + 50 * c), (965, 50 + 50 * c)])
    for nm in CHART:                                       # frames: d = distance from the outer edge in units of the frame's width there, a = arc length along the edge from the top centre
        x0, y0 = max(CHART[nm][0] - 6, 0), CHART[nm][1] - 128; yy, xx = np.mgrid[0:500, 0:640] / 2.0 + .25; X = xx + x0; Y = yy + y0; q = np.stack([(X - CHART[nm][0]).ravel() / 2.6, (CHART[nm][1] - Y).ravel() / 2.6], 1); L = LINE[nm]; al = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]); e, k = cKDTree(L).query(q); sg = np.where(inside(np.vstack([L, [(-9, L[-1, 1]), (-9, L[0, 1])]]), q), 1, -1); d = e * sg / wide(nm, L[k]); a = al[k]; dg = q[:, 0] + .35 * q[:, 1]; Z = np.zeros(len(q)); ln = lambda v, lo, hi: np.clip(np.minimum(v - lo, hi - v) * 5 + .5, 0, 1)
        if nm == 'goggles_yaris': R_ = np.maximum(ln(d, 4.75, 40), ln(d, -9, 4.75) * np.clip((q[:, 0] - 88) * 5, 0, 1)); G_ = np.maximum(ln(d, .9, 1.9) * ln(a, -1, 78) * ln(q[:, 1], 0, 90), ln(d, -9, 4.75) * np.maximum(ln(dg, 84.5, 87.5), np.maximum(ln(dg, 90, 92), 0)) * ln(q[:, 1], 0, 90))
        elif nm == 'goggles_retro': R_ = np.maximum(ln(d, 7.6, 40), ln(q[:, 1] + .16 * q[:, 0], -90, 6)); G_ = ln(q[:, 1] + .16 * q[:, 0], 6, 9.5) * ln(d, -9, 7.6)
        elif nm == 'goggles_hafif': R_ = ln(d, 3.4, 40); G_ = ln(d, -9, 3.4) * ln(dg, 88, 300)
        else: R_ = G_ = Z
        for c, A in (('R', R_), ('G', G_)):
            B = Image.fromarray((A.reshape(500, 640) * 255).astype(np.uint8)).resize((1280 * 2 // 2 * 1, 1000), 1); box = (int(x0 * 4), int(y0 * 4)); cur = P.ch[c].crop((*box, box[0] + 1280, box[1] + 1000)); P.ch[c].paste(Image.fromarray(np.maximum(np.asarray(cur), np.asarray(B))), box)
    for nm, X in ARMS.items():                             # outriggers: secondary colour with an accent line and pressed ribs
        f = lambda p, X=X: np.stack([X[0] + np.asarray(p, float)[:, 0] * 2.6, X[1] - np.asarray(p, float)[:, 1] * 2.6], 1); y('R', f([(-3, -27), (46, -27), (46, 27), (-3, 27)]))
    f = lambda p: np.stack([ARMS['goggles_yaris'][0] + np.asarray(p, float)[:, 0] * 2.6, ARMS['goggles_yaris'][1] - np.asarray(p, float)[:, 1] * 2.6], 1); y('G', f([(11.5, -9), (20, -20.8), (20, 20.8), (11.5, 9)])); y('G', f([(27.6, -27), (46, -27), (46, 27), (27.6, 27)]), 0)
    f = lambda p: np.stack([ARMS['goggles_hafif'][0] + np.asarray(p, float)[:, 0] * 2.6, ARMS['goggles_hafif'][1] - np.asarray(p, float)[:, 1] * 2.6], 1); y('G', f([(-3, -27), (9, -27), (9, 27), (-3, 27)]))
    T = TEMPLE                                             # temples: one row per side so that the print reads forwards on both
    for dy, sg in ((0, 1), (40, -1)):
        for u, w_ in ((20, 46), (78, 16), (104, 9), (122, 5)): y('G', [(T[0] + 192 + sg * (x + k_), T[1] + dy + v) for x, k_, v in ((u, 0, 19), (u + w_, 0, 19), (u + w_, 9, -19), (u, 9, -19))])
    y('R', [(T[0] - 20, T[1] + 62), (T[0] + 330, T[1] + 62), (T[0] + 330, T[1] + 90), (T[0] - 20, T[1] + 90)]); y('G', [(T[0] - 20, T[1] + 62), (T[0] + 42, T[1] + 62), (T[0] + 42, T[1] + 90), (T[0] - 20, T[1] + 90)])
    rng = np.arange(-330, 331, 1.0)
    for side, sg in (('R', 1), ('L', -1)):                 # the design is drawn in unrolled coordinates X (seen from outside, 0 = back centre, + = right side of the head)
        a, b = ROW[side]; cy = (a + b) / 2; tf = lambda p, sg=sg, cy=cy: np.stack([8 + sg * p[:, 0] * SCALE_S, cy - p[:, 1] * SCALE_S], 1); ok = lambda x: x * sg > -16
        box = lambda x0, x1, y0, y1: np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float); x0, x1 = (-16, 340) if sg > 0 else (-340, 16); P.poly('rough', box(x0, x1, -23, 23), 226, tf)
        sl = lambda a_, b_, s2, v=16.0, k_=.62: np.array([(a_ - k_ * v, -v), (b_ - k_ * v, -v), (b_ + k_ * v, v), (a_ + k_ * v, v)]) * [s2, 1]
        for s2 in (1, -1):                                 # a plate with the mark in the middle, from there on the second colour, so that the band stands out from a shell in the first one; blades beside the plate, the slider at 66, then a row of bars that get thinner towards the front
            if ok(24 * s2): P.poly('R', sl(17, 400, s2, 23), 255, tf); P.poly('R', sl(21, 24, s2), 0, tf); P.poly('G', sl(27.5, 32, s2), 255, tf)
            if ok(60 * s2):
                for a_, w_ in ((92, 11), (107, 7), (118, 4), (126, 2)): P.poly('G', sl(a_, a_ + w_, s2), 255, tf)
                for x_ in range(166, 260, 16): P.mark('G', (x_ * s2, 0), 5.2, 0, tf)
        P.poly('R', box(x0, x1, 17.4, 23), 255, tf); P.poly('R', box(x0, x1, -23, -17.4), 255, tf)          # bound edges
        P.mark('B', (0, 0), 12.0, 0, tf)
        for ch in 'GB': P.ch['rough'] = Image.composite(Image.new('L', P.ch['rough'].size, 222), P.ch['rough'], ImageChops.multiply(P.ch[ch], strip_only(P, side)))          # rubber print: dull, a lamp that mirrors in it looks like a scratch
    # normal map: ribs on the retro frame, pressed grooves on the outriggers, weave on the straps
    yy, xx = np.mgrid[0:1024, 0:1024].astype(np.float32); C = CHART['goggles_retro']; q = np.stack([(xx[20:264, 324:560] - C[0]).ravel() / 2.6, (C[1] - yy[20:264, 324:560]).ravel() / 2.6], 1); L = LINE['goggles_retro']; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]); i = cKDTree(L).query(q)[1]; w = np.clip(np.minimum(s[i] - 118, 176 - s[i]) / 1.5, 0, 1) + np.clip(np.minimum(s[i] - 8, 52 - s[i]) / 1.5, 0, 1)
    P.h[20:264, 324:560] = (0.42 * w * np.sin(s[i] * 2 * math.pi / 6.4)).reshape(244, 236)
    P.occ = np.ones((1024, 1024), np.float32)
    for r in ROW.values():                                 # elastic weave: cords of 2 mm along the band, laid like bricks; print lies on it as a skin of rubber; hem with a row of stitches
        k = slice(*r); v = (yy[k] - r[0]) / 6.0; row = np.floor(v); u = xx[k] / 9.0 + .5 * (row % 2); t, q = 2 * (v - row) - 1, 2 * (u - np.floor(u)) - 1; ink = np.clip(P.down('G')[k] + P.down('B')[k], 0, 1); d = np.abs(yy[k] + .5 - sum(r) / 2) / SCALE_S; hem = np.clip((d - 17.2) * 2, 0, 1)
        w = (1 - t ** 2) * (1 - .6 * q ** 4); st = np.clip(1.4 - np.abs(d - 18.4) / .45, 0, 1) * (np.abs(((xx[k] / 9.0) % 1) - .5) < .34); P.h[k] = .24 * w * (1 - .75 * ink) + .30 * ink + .34 * hem + .22 * st * hem; P.occ[k] = 1 - (.40 * np.abs(t) ** 3 + .22 * np.abs(q) ** 6) * (1 - .8 * ink) - .30 * np.clip(1 - np.abs(d - 17.2) / .5, 0, 1) - .2 * hem * (1 - st) * (np.abs(d - 18.4) < .7)
    X = ARMS['goggles_retro']; k = (slice(X[1] - 70, X[1] + 70), slice(X[0], X[0] + 60)); P.h[k] = 0.5 * np.clip(np.sin((yy[k] - X[1]) * 2 * math.pi / 13) * 2, -1, 1) * np.clip((55 - (xx[k] - X[0])) / 4, 0, 1) * np.clip((xx[k] - X[0] - 18) / 4, 0, 1); P.mm = 1 / 2.6
    return P


def lens_sheet(k=2):
    """Mirror coatings, one per lens (metal colours, sRGB): colour runs from top to bottom, at the edge the coating thins out and the dark inside shows, small print in the corner."""
    W, H = 512 * k, 1024 * k; im = np.zeros((H, W, 3)); yy, xx = np.mgrid[0:H, 0:W]; hexc = lambda s: np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], float); P = Paint(1024 * k, 2); D, E = np.ones((H, W)), np.zeros((H, W))
    for (nm, y0), cols in zip(LENS_Y.items(), (('ffa22e', 'f2503a', 'b8389a', '5440c4'), ('ffe09a', 'ecae3e', 'b8702a', '70421f'), ('a4f4e4', '3fc4dc', '2f86d8', '3a4cb4'), ('dcf46a', '58d07a', '1f9a94', '1c5a98'))):
        s = slice(y0 * k, (y0 + 250) * k); Y, X = yy[s] / k - y0, xx[s] / k - 256; t = np.clip((Y - 18) / 185 + 0.09 * np.cos(X / 256 * math.pi * 1.2) - 0.05, 0, 1) * 3; i = np.clip(t.astype(int), 0, 2); f = (t - i)[..., None]; c = np.array([hexc(x) for x in cols]); im[s] = c[i] * (1 - f) + c[np.minimum(i + 1, 3)] * f
        q = np.stack([np.abs(X).ravel() / 2.3, (110 - Y).ravel() / 2.3], 1); L = LINE[nm]; yt, yb = L[0, 1], L[-1, 1]; d = poly_dist(L, q, False); d = np.where(inside(np.vstack([L, [(-9, yb), (-9, yt)]]), q), d, 0) - INSET[nm]; d = d.reshape(Y.shape); D[s] = .16 + .84 * sstep(.6, 7.5, d) if INSET[nm] else .75 + .25 * sstep(0, 3, d); E[s] = np.exp(-((d - 2.4) / .55) ** 2) * .22 * (INSET[nm] > 0)
        x, y = {'goggles_yaris': (-74, -26), 'goggles_retro': (-57, -17.5), 'goggles_hafif': (-72, -24), 'glasses_kalkan': (-78, 13)}[nm]; P.mark('B', (x, y), 3.6, 0, lambda p, y0=y0: np.stack([256 + p[:, 0] * 2.3, y0 + 110 - p[:, 1] * 2.3], 1) * k)
    b = np.asarray(P.ch['B'].resize((1024 * k, 1024 * k), 1), float)[:, :W, None] / 255; im = im * D[..., None] + 14 * (1 - D[..., None]) + 255 * E[..., None]; return np.clip(im * (1 - 0.85 * b) + 245 * 0.85 * b, 0, 255) / 255



