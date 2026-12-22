"""Rider generator A, part 10: helmets and goggles as distance fields, in helmet space (origin = headCenter, X forward, Y left, Z up).

Fits the skull of the contract: ellipsoid 0.200 x 0.155 x 0.235 m, centre 1 cm below and behind the origin.
"""
import math
import numpy as np
from rider_a_sdf import *
from rider_a_spec import V, nrm
import rider_a_native as N


def gell(P, c, rxf, rxb, ry, rzu, rzd, n=2.0): return N.egg(P, c, (rxf, rxb, ry, rzu, rzd), n)
def P2(*p, n=2): return chaikin(np.array(p, float), n)


class FullFace:
    """World-Cup style downhill helmet: egg-shaped cranium, projecting chin bar, long peak."""
    THICK = .0060
    # ---- outlines in side view (x, z) ----
    PORT = P2((.034, .044), (.058, .057), (.118, .071), (.30, .094), (.30, -.046), (.152, -.041), (.092, -.036), (.054, -.032), (.034, -.014), (.027, .020))
    WING = P2((.060, .074), (.040, .097), (-.020, .113), (-.090, .101), (-.180, .056), (-.180, .036), (-.118, .041), (-.050, .049), (.020, .052), (.045, .060))
    JAW = P2((.200, -.076), (.140, -.084), (.090, -.083), (.040, -.074), (-.004, -.052), (-.048, -.022), (-.074, -.016), (-.083, -.032), (-.050, -.074), (-.010, -.104), (.040, -.150), (.200, -.150))
    CHEEK = P2((.103, -.0560), (.080, -.0510), (.058, -.0510), (.043, -.0565), (.056, -.0640), (.082, -.0685), (.103, -.0695), (.111, -.0625))
    GILLS = [P2(*[(-.0145 - .0195 * i + a, -.0720 + .0135 * i + b) for a, b in ((.0085, .0125), (.0035, .0150), (-.0075, .0020), (-.0115, -.0125), (-.0075, -.0145), (.0020, -.0030))]) for i in range(3)]
    SIDEVENT = P2((-.060, .066), (-.078, .077), (-.112, .070), (-.137, .056), (-.128, .051), (-.090, .055))
    # ---- outlines from above (x, |y|), from behind and from the front (|y|, z) ----
    CROWN = [P2((.052, .026), (.044, .037), (.006, .047), (-.012, .046), (-.006, .038), (.030, .025)), P2((-.004, .054), (-.018, .068), (-.058, .078), (-.074, .074), (-.062, .064), (-.024, .053)),
             P2((-.024, .026), (-.036, .037), (-.082, .042), (-.098, .037), (-.086, .028), (-.044, .023))]
    REAR = [P2((.020, -.024), (.052, -.018), (.072, -.022), (.066, -.034), (.046, -.040), (.018, -.040)), P2((.020, -.052), (.046, -.052), (.060, -.046), (.054, -.062), (.038, -.070), (.018, -.070))]
    MOUTH = P2((0, -.0600), (.026, -.0610), (.036, -.0680), (.031, -.0880), (.018, -.0960), (0, -.0965), (-.018, -.0960), (-.031, -.0880), (-.036, -.0680), (-.026, -.0610))
    SLIT = P2((.0475, -.0640), (.0600, -.0585), (.0665, -.0625), (.0640, -.0740), (.0530, -.0870), (.0445, -.0850))

    def __init__(self):
        pts = np.array([(-.030, .092, -.066), (.030, .096, -.069), (.078, .087, -.072), (.115, .063, -.076), (.138, .031, -.079), (.1455, 0, -.080), (.138, -.031, -.079), (.115, -.063, -.076), (.078, -.087, -.072), (.030, -.096, -.069), (-.030, -.092, -.066)])
        out = np.array([(0, 1, 0), (.10, 1, 0), (.42, 1, 0), (.85, 1, 0), (1, .45, 0), (1, 0, 0), (1, -.45, 0), (.85, -1, 0), (.42, -1, 0), (.10, -1, 0), (0, -1, 0)], float); out /= np.linalg.norm(out, axis=1, keepdims=True)
        h = np.array([.048, .048, .045, .042, .040, .039]); h = np.concatenate([h, h[-2::-1]]); t = np.array([.019, .019, .019, .019, .0205, .0235]); t = np.concatenate([t, t[-2::-1]])
        self.bar = Sweep(pts, out, np.stack([t, .016 + 0 * t, h, h, np.full(len(t), 2.8)], 1), 80)

    # ---- base volume ------------------------------------------------------------------------------------------------
    def volume(self, P):
        """Outer form without detail: cranium flowing into the chin bar."""
        cr = gell(P, (-.012, 0, .010), .132, .142, .1240, .137, .152, 2.25)
        jaw = gell(P, (.000, 0, -.070), .120, .098, .1090, .060, .064, 2.4)
        d = smin(smin(cr, self.bar(P), .045), jaw, .045)
        # chin: prow in front, undercut below
        x, y, z = P.T; d = smax(d, (x - .1685 + .55 * np.abs(y) ** 1.35 * 4.6 * .2 + .62 * np.maximum(-.083 - z, 0)) * .85, .010); return d

    def relief(self, P):
        """Height of the raised character lines (metres, outwards)."""
        x, y, z = P.T; ay = np.abs(y); side = step(.046, .074, ay)
        h = .0042 * step(.0024, -.0024, poly2(x, z, self.WING)) * side
        h = h + .0036 * step(.0022, -.0022, poly2(x, z, self.JAW)) * step(.018, .045, ay + .5 * np.maximum(x - .10, 0))
        ridge = .0170 - .045 * np.clip(x, 0, .2) + .03 * np.clip(-x - .04, 0, .1); h = h + .0046 * step(.0028, -.0028, ay - ridge) * step(.045, .06, z) * step(.125, .085, x)
        tail = step(-.05, -.125, x) * step(.105, .054, z) * step(.0445, .0510, z) * step(.098, .064, ay); h = h + .0120 * tail                       # rear spoiler: slow rise, sharp break
        rim = poly2(x, z, self.PORT); h = h + .0028 * step(.0115, .0085, rim)                                                                         # moulded lip around the eye port
        # scoops: the skin dips towards every vent
        sc = np.full(len(P), 1., F32)
        for o in self.CROWN: sc = np.minimum(sc, np.maximum(poly2(x, ay, o), .050 - z))
        for o in self.REAR: sc = np.minimum(sc, np.maximum(poly2(ay, z, o), x + .05))
        sc = np.minimum(sc, np.maximum(poly2(x, z, self.CHEEK), .045 - ay)); return h - .0030 * step(.0085, .0020, sc)

    def holes(self, P):
        """Union of all vents (negative inside), as prisms through the shell."""
        x, y, z = P.T; ay = np.abs(y); d = np.full(len(P), 1.0, F32)
        for o in self.CROWN: d = np.minimum(d, np.maximum(poly2(x, ay, o), .050 - z))
        for o in self.REAR: d = np.minimum(d, np.maximum(poly2(ay, z, o), x + .055))
        for o in self.GILLS + [self.CHEEK]: d = np.minimum(d, np.maximum(poly2(x, z, o), .050 - ay))
        d = np.minimum(d, np.maximum(poly2(x, z, self.SIDEVENT), .045 - ay)); d = np.minimum(d, np.maximum(poly2(y, z, self.MOUTH), .10 - x)); return np.minimum(d, np.maximum(poly2(ay, z, self.SLIT), .085 - x))

    def openings(self):
        """What is cut out of the outer skin: {name: (field, edge length)}."""
        side = lambda o, ymin: (lambda P: np.maximum(poly2(P[:, 0], P[:, 2], o), ymin - np.abs(P[:, 1]))); out = dict(port=(lambda P: poly2(P[:, 0], P[:, 2], self.PORT), .0125))
        out.update({f'crown{i}': (lambda P, o=o: np.maximum(poly2(P[:, 0], np.abs(P[:, 1]), o), .050 - P[:, 2]), .013) for i, o in enumerate(self.CROWN)}); out.update({f'rear{i}': (lambda P, o=o: np.maximum(poly2(np.abs(P[:, 1]), P[:, 2], o), P[:, 0] + .055), .013) for i, o in enumerate(self.REAR)})
        out.update({f'gill{i}': (side(o, .050), .013) for i, o in enumerate(self.GILLS)}); out.update(cheek=(side(self.CHEEK, .050), .013), sidevent=(side(self.SIDEVENT, .045), .013), mouth=(lambda P: np.maximum(poly2(P[:, 1], P[:, 2], self.MOUTH), .10 - P[:, 0]), .013), slit=(lambda P: np.maximum(poly2(np.abs(P[:, 1]), P[:, 2], self.SLIT), .085 - P[:, 0]), .013)); return out

    def creases(self):
        """Character lines the mesh follows: (field, levels, where, edge length)."""
        ridge = lambda P: np.abs(P[:, 1]) - (.0170 - .045 * np.clip(P[:, 0], 0, .2) + .03 * np.clip(-P[:, 0] - .04, 0, .1))
        return [(lambda P: poly2(P[:, 0], P[:, 2], self.PORT), (.0085, .0115), lambda P: P[:, 0] > 0, .014), (lambda P: poly2(P[:, 0], P[:, 2], self.WING), (-.0024, .0024), lambda P: (np.abs(P[:, 1]) > .056) & (poly2(P[:, 0], P[:, 2], self.PORT) > .0150), .014),
                (lambda P: poly2(P[:, 0], P[:, 2], self.JAW), (-.0022, .0022), lambda P: (np.abs(P[:, 1]) > .045) & (P[:, 2] > -.105), .014), (ridge, (-.0028, .0028), lambda P: (P[:, 2] > .055) & (P[:, 0] < .105), .016),
                (lambda P: P[:, 2], (.0445, .0510), lambda P: (P[:, 0] < -.075) & (np.abs(P[:, 1]) < .092) & (poly2(P[:, 0], P[:, 2], self.WING) > .005), .014)]

    def rimz(self, P):
        """Signed height above the lower edge."""
        x, z = P[:, 0], P[:, 2]; return z - np.interp(x, [-.16, -.12, -.08, -.03, .03, .08, .13, .18], [-.078, -.090, -.104, -.119, -.126, -.127, -.140, -.140]).astype(F32)

    def outer(self, P): return self.volume(P) - self.relief(P)

    def shell(self, P):
        v = self.volume(P); d = v - self.relief(P); d = smax(d, -(v + self.THICK), .0015)
        d = smax(d, -poly2(P[:, 0], P[:, 2], self.PORT), .0040); d = smax(d, -self.holes(P), .0026); return smax(d, -self.rimz(P), .0040)

    def skin(self, P):
        """The outer face alone, with rounded edges at every opening: what the normal map of the shell is taken from."""
        d = self.volume(P) - self.relief(P); d = smax(d, -poly2(P[:, 0], P[:, 2], self.PORT), .0040); d = smax(d, -self.holes(P), .0026); return smax(d, -self.rimz(P), .0040)

    def shell_mesh(self):
        """Game meshes of the shell: outer skin, vent wells, edge trim, and the inside (ready-made pieces with UV)."""
        from rider_a_shell import Dome, Parts, well, wall, strip, loops, border, unit; from rider_a_garment import ray_hit
        D = Dome(self.outer, (0, 0, -.010)); V, T, tag = D.build(self.openings(), self.creases(), (self.rimz, .013)); n0 = lambda P: unit(grad(self.volume, P.astype(F32), 2e-3)); W, E = Parts(), Parts(); S = T[tag == '']
        for k in np.unique(tag):
            if k not in ('', 'port'): well(W, V, T[tag == k], n0, .0130 if k == 'mouth' else .0090)
        c = np.array([0, 0, -.010]); port = T[tag == 'port']; L = max(loops(border(port)), key=len); B = wall(E, V, L, n0(V[L]), .0130); u = np.unique(port); I = Parts()
        aim = lambda X: X - [0, 0, 1] * (.036 * step(-.022, -.040, X[:, 2]))[:, None]; hit = lambda X: ray_hit(self.face, np.repeat(c[None], len(X), 0), unit(aim(X) - c), .20); X = hit(V[u]); C = X[np.searchsorted(u, L)]; strip(I, B, C)      # cheek pads down to the hood
        F = np.searchsorted(u, port); N = vnormals(X, F); I.add(X, F, N, np.column_stack([X[:, 1], X[:, 2]]))
        for L in loops(border(T)):                                                                 # lower edge, then a neck roll that closes the gap to the neck
            L = L[::-1]; B = wall(E, V, L, n0(V[L]), .0110); a = np.arctan2(B[:, 1], B[:, 0] + .024); C = np.column_stack([-.024 + .046 * np.cos(a), .046 * np.sin(a), B[:, 2] + .022]); M = .55 * B + .45 * C; M[:, 2] = B[:, 2] - .001; strip(I, B, M); strip(I, M, C)
        u, i = np.unique(S, return_inverse=True); return dict(V=V[u], T=i.reshape(S.shape)), W.out(), E.out(), I.out()

    # ---- peak ------------------------------------------------------------------------------------------------------------
    PW = np.array([(.046, .116), (.060, .1175), (.080, .112), (.120, .101), (.160, .088), (.190, .0755), (.202, .066), (.2085, .050), (.2115, .028), (.2125, 0)])
    PEAK = chaikin(np.concatenate([PW, PW[-2::-1] * [1, -1], np.array([(.056, -.104), (.071, -.080), (.083, -.050), (.089, -.020), (.089, .020), (.083, .050), (.071, .080), (.056, .104)])]), 1)
    SLOTS = [P2((.128, .034), (.186, .0285), (.193, .036), (.184, .046), (.140, .058), (.126, .056)), P2((.110, .066), (.158, .058), (.170, .060), (.160, .072), (.122, .083), (.108, .082))]

    def peak_height(self, x, ay):
        zc = .1325 + .200 * (x - .09) - .75 * np.maximum(x - .14, 0) ** 2; ze = .0560 + .395 * (x - .052) + .4 * np.maximum(x - .15, 0) ** 2      # crown line and lower edge in side view
        w = np.interp(x, self.PW[:7, 0], self.PW[:7, 1]).astype(F32); q = np.clip(ay / w, 0, 1.15); p = 2.1 + .9 * step(.08, .19, x); h = zc - (zc - ze) * q ** p
        r = .0135 - .035 * (x - .10); return h + .0048 * step(.0030, -.0010, ay - r) - .0022 * step(.0, .004, ay - r - .0035) * step(.028, .012, ay - r) * step(.09, .12, x)

    def peak(self, P):
        x, y, z = P.T; ay = np.abs(y); e = .001; h = self.peak_height(x, ay); gx = (self.peak_height(x + e, ay) - h) / e; gy = (self.peak_height(x, ay + e) - h) / e
        o = poly2(x, y, self.PEAK)
        for q in self.SLOTS: o = np.maximum(o, -poly2(x, ay, q))
        return extrude(o * .8, np.abs(z - h) / np.sqrt(1 + gx * gx + gy * gy), .0016, .0012)

    def peak_mesh(self):
        """The same peak as a clean game mesh: edges follow the outline, the slots and the ridge."""
        from rider_a_gear import plate
        def sides(x, y):
            e, ay = .001, np.abs(y); h = self.peak_height(x, ay); gx = (self.peak_height(x + e, ay) - h) / e; gy = (self.peak_height(x, ay + e) - h) / e; t = .0016 * np.sqrt(1 + gx * gx + gy * gy); return h + t, h - t
        r = lambda x: .0135 - .035 * (x - .10); xs = np.linspace(.0965, .2065, 9); lines = [np.stack([xs, sg * (r(xs) + o)], 1) for sg in (1, -1) for o in (-.0016, .0034)]; sl = [resample(q, 16) for q in self.SLOTS]
        return plate(resample(self.PEAK, 60), sl + [q[::-1] * [1, -1] for q in sl], lines, sides, .021)

    def screws(self, P):
        """Peak bolts at the temples."""
        Q = P.copy(); Q[:, 1] = np.abs(Q[:, 1]); n = nrm(V(.06, 1, .42)); q = Q - V(.0605, .1155, .0640).astype(F32); t = q @ n.astype(F32); r = np.sqrt(np.maximum((q * q).sum(1) - t * t, 0)); a = np.arctan2(q[:, 0], q[:, 2])
        d = extrude(r - .0098 - .0005 * np.cos(a * 12), t, .0050, .0016); return np.maximum(d, -extrude(r - .0038 - .0006 * np.cos(a * 6), t - .0055, .0022, .0003))

    # ---- black inside -----------------------------------------------------------------------------------------------------
    def face(self, P):
        """Hood over the rider's face, seen beside and below the goggles."""
        return smin(gell(P, (-.012, 0, -.012), .098, .11, .0850, .125, .125, 2.2), ellipsoid(P, (.070, 0, -.034), (.026, .017, .030)), .022)

    def liner(self, P):
        """Rough solid of everything inside the shell; only casts occlusion."""
        return smax(self.volume(P) + .0140, -np.maximum(poly2(P[:, 0], P[:, 2], self.PORT) + .0050, -self.face(P)), .004)

    BOX = (V(-.180, -.145, -.150), V(.190, .145, .170)); PBOX = (V(.035, -.125, .030), V(.225, .125, .170)); SBOX = (V(.035, -.140, .040), V(.085, .140, .090))


class Goggles:
    """Frame and foam wrapped around a lens that is curved in both directions."""
    XC, R, RV, ZC = .000, .1190, .30, .008
    LENS = P2((0, -.0150), (.015, -.0190), (.028, -.0300), (.050, -.0355), (.074, -.030), (.0855, -.008), (.0855, .020), (.076, .043), (.050, .0515), (0, .0535), (-.050, .0515), (-.076, .043), (-.0855, .020), (-.0855, -.008), (-.074, -.030), (-.050, -.0355), (-.028, -.0300), (-.015, -.0190))
    NOSE = P2((-.030, -.024), (.030, -.024), (.036, -.036), (.022, -.047), (-.022, -.047), (-.036, -.036))

    def wrap(self, P):
        x, y, z = P.T; q = x - self.XC; r = np.sqrt(q * q + y * y); return np.arctan2(y, q) * self.R, z, r - (self.R - (z - self.ZC) ** 2 / (2 * self.RV))
    def unwrap(self, a, z, n=0.0):
        r = self.R - (z - self.ZC) ** 2 / (2 * self.RV) + n; t = a / self.R; return np.stack([self.XC + r * np.cos(t), r * np.sin(t), z + 0 * a], -1)

    # profile of the frame: (outwards from the lens edge, away from the face); the last three rows are foam
    PROFILE = np.array([(-.0016, -.0014), (-.0004, .0020), (.0022, .0032), (.0070, .0026), (.0098, .0002), (.0112, -.0060), (.0108, -.0150)]); FOAM = np.array([(.0104, -.0146), (.0092, -.0230), (.0050, -.0310)])

    def ring(self, prof, n=64):
        """The outline swept with a profile: grid (rows, n, 3), and the outline's own coordinates."""
        o = resample(self.LENS, n * 6); t = np.roll(o, -3, 0) - np.roll(o, 3, 0); m = np.stack([-t[:, 1], t[:, 0]], 1); m /= np.linalg.norm(m, axis=1, keepdims=True); m *= np.sign(np.sum(m * (o - o.mean(0)))); d = o - np.roll(o, 1, 0)
        w = 1 / .0085 + 1.3 * np.linalg.norm(np.roll(m, -4, 0) - np.roll(m, 4, 0), axis=1) / 8 / np.linalg.norm(d, axis=1); q = np.concatenate([[0], np.cumsum(np.linalg.norm(d, axis=1) * w)]); k = np.clip(np.searchsorted(q, np.linspace(0, q[-1], n, endpoint=False), 'right') - 1, 0, len(o) - 1); o, m = o[k], m[k]
        side = step(.055, .088, np.abs(o[:, 0])) * step(-.034, -.012, o[:, 1]) * step(.050, .034, o[:, 1]); low = step(.028, .012, np.abs(o[:, 0])) * step(-.010, -.018, o[:, 1]); G = []
        for a, z in prof: a_ = a * (1 + .25 * side - .25 * low); G.append(self.unwrap(o[:, 0] + m[:, 0] * a_, o[:, 1] + m[:, 1] * a_, z + .0012 * side * (z > 0)))
        return np.array(G), o

    def meshes(self, n=64):
        """Ready-made pieces: frame, strap buckles, foam."""
        from rider_a_shell import Parts, unit
        def sweep(prof, keep=lambda i: True):
            G, o = self.ring(prof, n); r, _ = G.shape[:2]; X = np.concatenate([G, G[:, :1]], 1).reshape(-1, 3); I = np.arange(len(X)).reshape(r, n + 1); T = np.concatenate([np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:]], -1).reshape(-1, 3), np.stack([I[:-1, :-1], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 3)])
            P = X[T]; f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); c = P.mean(1); s = np.sum(f * (c - G[-1].mean(0)[None] * [1, 0, 1])); T = T if s > 0 else T[:, ::-1]; N = vnormals(X, T); N[I[:, 0]] = N[I[:, -1]] = unit(N[I[:, 0]] + N[I[:, -1]])
            u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[I[2]], axis=0), axis=1))]); v = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]); p = Parts(); p.add(X, T, N, np.stack(np.broadcast_arrays(u[None], v[:, None]), -1).reshape(-1, 2)); return p.out()
        def buckle():
            p = Parts(); a0, z0 = .0985, .008; hw, hh = .0080, .0200; ang = np.linspace(0, 2 * np.pi, 24, endpoint=False); q = np.stack([np.sign(np.cos(ang)) * np.abs(np.cos(ang)) ** .5 * hw, np.sign(np.sin(ang)) * np.abs(np.sin(ang)) ** .5 * hh], 1)
            for sg in (1, -1):
                L = [self.unwrap(sg * (a0 + q[:, 0] * k), z0 + q[:, 1] * k, h) for k, h in ((1.0, -.0110), (1.0, -.0030), (.80, -.0012))]; X = np.concatenate([np.concatenate([l, l[:1]]) for l in L] + [self.unwrap(np.array([sg * a0]), np.array([z0]), -.0010)]); I = np.arange(75).reshape(3, 25)
                T = np.concatenate([np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:]], -1).reshape(-1, 3), np.stack([I[:-1, :-1], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 3), np.stack([I[2, :-1], I[2, 1:], np.full(24, 75)], 1)]); T = T if sg > 0 else T[:, ::-1]; f = X[T]; s = np.sum(np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]) * (f.mean(1) - X.mean(0))); T = T if s > 0 else T[:, ::-1]
                N = vnormals(X, T); N[I[:, 0]] = N[I[:, -1]] = unit(N[I[:, 0]] + N[I[:, -1]]); b, z, h = self.wrap(X.astype(F32)); g = 1 + .9 * (-.0010 - h) / .0200 * 1.6; p.add(X, T, N, np.stack([(b - sg * a0) * g, (z - z0) * g], 1))
            return p.out()
        return sweep(self.PROFILE), buckle(), sweep(self.FOAM)

    BOX = (V(.020, -.125, -.060), V(.135, .125, .072))


def strap(helm, gog, z0=.008, z1=.0185, w=.0205, n=60, rows=7):
    """Goggle strap: leaves the outriggers, crosses the edge of the port and hugs the shell around the back.
    Returns grid (rows, n + 1, 3) from bottom to top, and the angle of each column."""
    from rider_a_garment import ray_hit
    y0 = .0985 / gog.R; a = np.linspace(y0, 2 * math.pi - y0, n + 1); f = (a - y0) / (2 * math.pi - 2 * y0); zc = z0 + (z1 - z0) * step(0, .30, f) * step(1, .70, f); G = []
    v = lambda P: helm.volume(P) - .0022 - np.minimum(helm.relief(P), .0040)
    for k in np.linspace(-1, 1, rows):
        z = zc + k * w * (.80 + .20 * step(0, .08, f) * step(1, .92, f)); D = np.stack([np.cos(a), np.sin(a), 0 * a], 1); O = np.stack([0 * a, 0 * a, z], 1); r1 = np.linalg.norm((ray_hit(v, O, D, .2) - O), axis=1)
        r0 = gog.R - (z - gog.ZC) ** 2 / (2 * gog.RV) - .0030; e = np.minimum(a, 2 * math.pi - a); t = step(y0, y0 + .30, e); r = r0 * (1 - t) + np.maximum(r1, 0) * t; G.append(O + D * r[:, None])
    return np.array(G), a


def lens(gog, seg=48, rings=(0, .30, .58, .80, .93, 1.0), off=-.0012):
    """Mirror lens: concentric rings of the outline on the curved surface, with exact normals. Returns V, T, N, (a, z)."""
    o = resample(gog.LENS, seg); c = np.array([0, .010]); a = np.concatenate([[c]] + [c + (o - c) * k for k in rings[1:]]); X = gog.unwrap(a[:, 0], a[:, 1], off); F = [(0, 1 + (j + 1) % seg, 1 + j) for j in range(seg)]
    for i in range(len(rings) - 2):
        for j in range(seg): p, q = 1 + i * seg + j, 1 + i * seg + (j + 1) % seg; F += [(p, q, q + seg), (p, q + seg, p + seg)]
    Nn = np.stack([np.cos(a[:, 0] / gog.R), np.sin(a[:, 0] / gog.R), (a[:, 1] - gog.ZC) / gog.RV], 1); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True); F = np.array(F)
    f = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); fl = np.einsum('ij,ij->i', f, Nn[F[:, 0]]) < 0; F[fl] = F[fl][:, ::-1]; return X, F, Nn, a


def resample(o, n):
    o = np.asarray(o, float); c = np.vstack([o, o[:1]]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]); t = np.linspace(0, L[-1], n, endpoint=False); return np.stack([np.interp(t, L, c[:, k]) for k in (0, 1)], 1)
