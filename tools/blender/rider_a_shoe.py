"""Rider generator A, part 11: flat-pedal downhill shoe (left foot), as distance fields in shoe space.

Shoe space: x = 0 at the back of the heel, forward positive, y outwards (left shoe: +y = little-toe side), z = 0 on the ground.
"""
import math
import numpy as np
from rider_a_sdf import *
from rider_a_spec import V, nrm

LEN = 0.300                                                      # outsole length of the reference shoe (EU 43.5)
BALL = 0.202                                                     # ball of the foot (toe bone, sole empty), from the heel


def resample_c(o, n, turn=.42):
    """n points on a closed outline, denser where it bends."""
    k = 400; o = np.asarray(o, float); c = np.vstack([o, o[:1]]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]); t = np.linspace(0, L[-1], k, endpoint=False); p = np.stack([np.interp(t, L, c[:, i]) for i in (0, 1)], 1)
    e = np.roll(p, -1, 0) - p; a = np.unwrap(np.arctan2(e[:, 1], e[:, 0])); b = np.abs(np.diff(np.append(a, a[0] + np.sign(a[-1] - a[0]) * 2 * np.pi))); b = np.convolve(np.pad(b, 12, mode='wrap'), np.ones(25) / 25, 'valid'); m = np.concatenate([[0], np.cumsum(1 / k * n * (1 - turn) + b / b.sum() * n * turn)]); q = np.vstack([p, p[:1]]); return np.stack([np.interp(np.arange(n) * m[-1] / n, m, q[:, i]) for i in (0, 1)], 1)


class Shoe:
    SOLE = P = chaikin(np.array([(.000, .000), (.006, .024), (.030, .037), (.075, .037), (.115, .040), (.155, .048), (.200, .0545), (.238, .0520), (.270, .0400), (.292, .0200), (.300, -.004), (.294, -.026), (.274, -.0420), (.240, -.0505),
                                 (.200, -.0505), (.165, -.0440), (.125, -.0350), (.085, -.0325), (.040, -.0345), (.008, -.0240)]), 2)
    ANKLE = V(.074, 0, .101)

    def __init__(self):
        st = np.array([(.0265, 0, .050, .055, .024, .0265, .0255, 2.25), (.033, 0, .048, .059, .022, .0315, .0295, 2.25), (.042, 0, .046, .060, .022, .0335, .0315, 2.3), (.070, .001, .046, .062, .022, .0345, .0320, 2.3), (.100, .002, .044, .068, .022, .0350, .0325, 2.25),
                       (.130, .003, .042, .066, .022, .0380, .0340, 2.2), (.160, .003, .040, .055, .020, .0430, .0390, 2.2), (.190, .002, .038, .0445, .018, .0470, .0445, 2.25), (.220, .001, .037, .0370, .018, .0480, .0465, 2.35), (.238, -.001, .038, .0350, .017, .0465, .0448, 2.4)])
        self.toe = (V(.232, -.0015, .0385), V(.0600, .0468, .0365))
        self.vamp = Sweep(st[:, :3], V(0, 0, 1), st[:, [3, 4, 6, 5, 7]], 60)                                # up, down, side axis = T x U = -y, so (inner, outer)
        sh = np.array([(.0455, .000, .026, .0425, .044, .0285, .0275, 2.2), (.050, .000, .058, .046, .044, .031, .030, 2.2), (.056, .000, .085, .044, .044, .0325, .0315, 2.15), (.061, .000, .105, .0425, .0425, .0330, .0320, 2.1), (.066, 0, .128, .043, .041, .0335, .0325, 2.1), (.071, 0, .160, .043, .041, .034, .033, 2.1)])
        self.shaft = Sweep(sh[:, :3], V(1, 0, 0), sh[:, [3, 4, 5, 6, 7]], 40)

    # ---- lines on the side view -----------------------------------------------------------------------------------------
    def bottom(self, x): return np.interp(x, [-.01, 0, .012, .025, .190, .225, .260, .285, .302], [.012, .0070, .0018, 0, 0, .0010, .0060, .0125, .0190]).astype(F32)
    def foxing(self, x): return np.interp(x, [0, .03, .08, .14, .20, .24, .27, .29, .302], [.0365, .0330, .0300, .0275, .0262, .0285, .0350, .0410, .0440]).astype(F32)
    def topline(self, x): return np.interp(x, [-.01, .000, .012, .030, .055, .080, .098, .108, .125, .150], [.124, .1230, .1195, .1090, .1020, .1040, .1130, .1290, .1380, .1410]).astype(F32)

    def last(self, P): return smin(smin(self.vamp(P), ellipsoid(P, *self.toe), .012), self.shaft(P), .030)

    def upper(self, P): return smin(smax(self.outer(P), -(self.topline(P[:, 0]) - P[:, 2]), .0035), self.tongue(P), .004)

    def outer(self, P):
        """Outside of the upper with collar padding, toe cap, heel counter, eyestays and side support."""
        x, y, z = P.T; d = self.last(P); top = self.topline(x) - z; ay = np.abs(y)
        col = bump(top, .009, .0075) * step(.108, .092, x) * .0032; h = col                                                          # padded collar
        toe = x - (.232 + 5.5 * y * y); h = h + .0010 * step(-.0009, .0009, toe) * step(.085, .070, z)                                 # toe cap
        bp = self.bumper(P); h = h + .0016 * step(.0007, -.0007, bp) + .0011 * step(-.0016, -.0026, bp) * step(-.35, .35, np.sin(np.arctan2(y, x - .205) * 2 * math.pi / .105))   # rubber bumper with ribs
        an = self.ankle(x, z); h = h + step(.008, .014, ay) * (.0015 * step(.0008, -.0008, an) - .0010 * step(-.0032, -.0040, an) * step(-.0062, -.0054, an))                                 # moulded ankle guard
        heel = (.050 - x) + .35 * (z - .05); h = h + .0013 * step(-.0009, .0009, heel) * step(.092, .086, z)                             # heel counter
        lace = self.lace_zone(P); h = h + .0016 * step(-.0009, .0009, lace - .0165) * step(.0290, .0272, lace) * step(.222, .214, x) * step(.060, .066, z)   # eyestay
        tong = np.minimum(.0165 - lace, .5); h = h - .0016 * step(-.001, .002, tong) * step(.222, .212, x) * step(.055, .062, z)
        r = self.eyelets(P); h = h + .0011 * step(.0044, .0034, r) - .0034 * step(.0024, .0014, r)                                      # metal rings and their holes
        pan = poly2(x, z, chaikin(np.array([(.090, .034), (.128, .062), (.160, .078), (.176, .074), (.150, .056), (.140, .034)]), 2)); h = h + .0012 * step(.0008, -.0008, pan) * step(.012, .02, ay)      # side support
        return d - h

    A, B, HL = V(.128, .002, .112), V(.101, .002, .146), .026                                                                     # tongue: its line on the instep and half its length; the cuff of the trousers covers the end
    def tongue(self, P):
        """Padded tongue standing up behind the laces."""
        a, b = self.A, self.B; t = nrm(b - a); R = np.stack([t, V(0, 1, 0), np.cross(t, V(0, 1, 0))], 1); q = (P - ((a + b) / 2).astype(F32)) @ R.astype(F32); bend = 9.0 * q[:, 1] ** 2
        return extrude(box(np.stack([q[:, 0], q[:, 1], 0 * q[:, 0]], 1), (0, 0, 0), (self.HL, .0285, 1), .012), q[:, 2] - bend if R[0, 2] < 0 else q[:, 2] + bend, .0052, .0045)

    def lace_zone(self, P):
        """Distance across the instep from the centre line of the laces."""
        return np.abs(P[:, 1] - .002)

    def row(self, k):
        t = k / 5; return (.207 - .085 * t, .0755 + .046 * t ** 1.05)

    def bumper(self, P):
        """Rubber round the toe: distance (negative inside)."""
        x, y, z = P.T; return np.maximum(z - (.0585 - 5.0 * y * y), (.236 + 3.0 * y * y) - x) * .8

    def ankle(self, x, z): return poly2(x, z, chaikin(np.array([(.034, .066), (.076, .060), (.094, .076), (.090, .094), (.062, .092), (.040, .096)]), 2))

    ROWS = 6
    def eyelets(self, P):
        """Distance to the nearest eyelet, two columns of six."""
        x, y, z = P.T; d = np.full(len(P), 1., F32); lace = self.lace_zone(P)
        for k in range(self.ROWS): c = self.row(k); d = np.minimum(d, np.sqrt((x - c[0]) ** 2 + (z - c[1]) ** 2 + (lace - .0225) ** 2))
        return d

    def lacing(self):
        """Laces as geometry: a bar at the toe, five crossings, a bow with two loops and two ends. Domed ribbons that hug the shoe, so they need no underside."""
        from rider_a_shell import Parts, unit; from rider_a_garment import ray_hit
        n = nrm(V(.046, 0, .085)); P = Parts(); f = lambda Q: np.minimum(self.skin(Q), self.tongue(Q))
        def at(u, v):
            """Point and normal on the shoe: u metres up the instep from the first row, v to the little toe."""
            u, v = np.asarray(u, float), np.asarray(v, float); k = np.interp(u, self.U, np.arange(6.)); c = np.stack([np.interp(k, np.arange(6.), [self.row(i)[j] for i in range(6)]) for j in (0, 1)], 1); O = np.column_stack([c[:, 0], .002 + 0 * v, c[:, 1]]) - n * .030; T_ = np.column_stack([c[:, 0], .002 + v, c[:, 1]]); lean = np.clip(np.abs(v) - .012, 0, None)[:, None] * n * .55; D = unit(T_ - lean - O)
            X = ray_hit(f, O, D, .10); g = grad(f, X.astype(F32), 8e-4); return X, unit(g)
        def ribbon(u, v, w, lift, hgt=.0021):
            X, N = at(u, v); X = X + N * np.asarray(lift, float)[:, None]; d = np.gradient(X, axis=0); S = unit(np.cross(N, d)); m = len(X); w = np.broadcast_to(w, m)[:, None]; h = np.broadcast_to(hgt, m)[:, None]; R = np.stack([X - S * w / 2 - N * .0006, X + N * h, X + S * w / 2 - N * .0006], 1); I = np.arange(m * 3).reshape(m, 3); q = lambda a, b, c, e: np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, e], -1)]); T_ = np.concatenate([q(I[:-1, j], I[1:, j], I[1:, j + 1], I[:-1, j + 1]) for j in (0, 1)])
            V_ = R.reshape(-1, 3); a = V_[T_]; T_ = T_ if np.sum(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) * N[T_[:, 0] // 3]) > 0 else T_[:, ::-1]; Nn = np.stack([unit(N * .55 - S * .85), N, unit(N * .55 + S * .85)], 1).reshape(-1, 3)
            L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]); P.add(V_, T_, Nn, np.stack([np.repeat(L, 3), np.tile([-1.15, 0, 1.15], m) * np.repeat(w[:, 0], 3) / 2], 1))
        self.U = np.concatenate([[0], np.cumsum([np.hypot(self.row(i + 1)[0] - self.row(i)[0], self.row(i + 1)[1] - self.row(i)[1]) for i in range(5)])]); s = np.linspace(-1, 1, 6); e = .0222; dive = lambda s_, top: top - .0016 * step(.80, 1.0, np.abs(s_))
        ribbon(self.U[0] + 0 * s, s * e, .0066, dive(s, 0 * s))
        for k in range(5):
            for g in (1, -1): over = .0017 * step(.62, .10, np.abs(s)) * (g == (1 if k % 2 else -1)); ribbon(self.U[k] + (self.U[k + 1] - self.U[k]) * (s + 1) / 2, g * s * e, .0066, dive(s, over))
        u5 = self.U[5]; a = np.linspace(0, 1, 11)
        for g in (1, -1):
            th = a * 2 * math.pi; r = .0325 * np.sin(th / 2); wd = np.sin(th) * .0088; ribbon(u5 - .0010 - r * .42 + wd * .9, g * (.0025 + r * .90 + wd * .38), .0050, .0022 + .0018 * np.sin(a * math.pi))                                  # loops lie to both sides
            b_ = np.linspace(0, 1, 5); ribbon(u5 - .002 - .034 * b_, g * (.003 + .0135 * b_ ** .8), .0050, .0020 + .0012 * np.sin(b_ * math.pi))                                                                   # the two ends point to the toe
        ribbon(u5 + np.linspace(.0062, -.0062, 4), np.zeros(4), .0098, [.0012, .0030, .0030, .0012], .0026)                                                                                              # knot
        return P.out()

    def low(self, P):
        """The upper without its fine relief: what the game mesh is made from."""
        x, z = P[:, 0], P[:, 2]; top = self.topline(x) - z; return smin(smax(self.last(P) - .0012 - bump(top, .009, .0075) * step(.108, .092, x) * .0032, -top, .0035), self.tongue(P), .004)

    def sole(self, P, detail=True):
        x, y, z = P.T; o = poly2(x, y, self.SOLE); b, t = self.bottom(x), self.foxing(x); m = (b + t) / 2; hh = (t - b) / 2; u = (z - m) / hh
        o = o - .0022 * (1 - np.clip(u, -1, 1) ** 2) + .0010 * step(-.25, -.45, u) * step(-.75, -.55, u)                                   # bulging side wall with a recessed line
        o = o + .0009 * step(-.15, .15, np.sin((x + 1.15 * np.abs(y)) * 2 * math.pi / .0062)) * step(.05, .18, u) * step(.80, .66, u) if detail else o             # ribbed band above the line
        d = extrude(o, z - m, hh, .0028); lug = np.minimum(self.tread(x, y), -(poly2(x, y, self.SOLE) + .0075)); d = np.maximum(d, -np.maximum(z - (b + .0034), -lug)) if detail else d                       # tread
        return d

    def tread(self, x, y):
        """Dotted sole: negative inside a lug."""
        g = .0118; j = np.round(y / (g * .866)); xx = x - g * .5 * (j % 2); dx = xx - np.round(xx / g) * g; dy = y - j * g * .866; return np.sqrt(dx * dx + dy * dy) - .0043

    def sock(self, P):
        z = P[:, 2]; s = Sweep([(.052, 0, .070), (.066, 0, .110), (.076, 0, .150), (.086, 0, .200)], V(1, 0, 0), [(.036, .036, .0275, .0275), (.0335, .0370, .0290, .0285), (.0340, .0370, .0315, .0310), (.0360, .0390, .0350, .0340)], 30)(P)
        return s - .0006 * np.sin(z * 2 * math.pi / .0042) * step(.128, .133, z)

    # ---- game meshes ------------------------------------------------------------------------------------------------------
    def skin(self, P):
        """Smooth outside of the upper, running on past the collar."""
        return self.last(P) - .0012 - bump(self.topline(P[:, 0]) - P[:, 2], .009, .0075) * step(.108, .092, P[:, 0]) * .0032

    def meshes(self, n=42, rows=10):
        """Upper (edge loops from the sole line up to the collar and over it), tongue, sole wall and tread, all sharing the same columns."""
        from rider_a_shell import Parts, unit; from rider_a_garment import ray_hit
        d = resample_c(self.SOLE, n); o = np.column_stack([d, np.zeros(len(d))]); i0 = int(np.argmin(np.hypot(o[:, 0], o[:, 1]))); o = np.roll(o, -i0, 0)              # columns: start at the heel, denser in the bends
        ang = lambda p: np.sum((np.roll(p, -1, 0) - p)[:, 0] * (np.roll(p, -1, 0) + p)[:, 1]); o = o if ang(o) < 0 else np.roll(o[::-1], 1, 0)                         # counter-clockwise seen from above
        z = self.foxing(o[:, 0]).astype(float); q = np.column_stack([np.clip(o[:, 0], .045, .235), .0 * z + .001, z]); r = np.column_stack([o[:, :2] - q[:, :2], 0 * z]); r = unit(r); U = ray_hit(self.skin, q, r, .10); lo = U.copy(); lo[:, 2] -= .006
        l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.vstack([o, o[:1]]), axis=0), axis=1))]); toe = np.argmax(o[:, 0]); u = np.where(np.arange(n) <= toe, l[:-1] / l[toe], (l[-1] - l[:-1]) / (l[-1] - l[toe])); a = np.pi * np.interp(1 - u, [0, .30, .62, .80, 1], [0, .17, .42, .68, 1]); a = np.where(np.arange(n) <= toe, -a, a)
        lo_, hi = np.zeros(n), np.full(n, .085); C = np.cos(a), np.sin(a); at = lambda t: np.column_stack([.060 + t * C[0], .001 + t * C[1], self.topline(.060 + t * C[0])])
        for _ in range(24): m = (lo_ + hi) / 2; ins = ev(self.skin, at(m)) < 0; lo_, hi = np.where(ins, m, lo_), np.where(ins, hi, m)
        E = at(lo_); c = np.array([.112, .001, .046]); ds, de = unit(U - c), unit(E - c); t = np.linspace(0, 1, 49); w = np.arccos(np.clip((ds * de).sum(1), -1, 1))
        H = np.stack([ray_hit(self.skin, np.repeat(c[None], n, 0), unit((ds * np.sin((1 - k) * w)[:, None] + de * np.sin(k * w)[:, None]) / np.sin(w)[:, None]), .24) for k in t]); H[0], H[-1] = U, E; G = np.zeros((rows + 1, n, 3))
        for j in range(n):
            s = np.diff(H[:, j], axis=0); L = np.linalg.norm(s, axis=1); v = unit(s); v = unit(v + np.roll(v, 1, 0) + np.roll(v, -1, 0)) if 0 else v; b = np.concatenate([[0], np.arccos(np.clip((v[1:] * v[:-1]).sum(1), -1, 1))]); m = np.concatenate([[0], np.cumsum(L / .030 + np.convolve(b, np.ones(5) / 5, 'same') / .55)]); G[:, j] = np.stack([np.interp(np.linspace(0, m[-1], rows + 1), m, H[:, j, i]) for i in range(3)], 1)
        for _ in range(3): G[1:-1] = .5 * G[1:-1] + .25 * (np.roll(G[1:-1], 1, 1) + np.roll(G[1:-1], -1, 1))                                                      # even out neighbouring columns, then back onto the surface
        for _ in range(3): X = G[1:-1].reshape(-1, 3); g = grad(self.skin, X.astype(F32), 5e-4); G[1:-1] = (X - g * (ev(self.skin, X) / np.maximum((g * g).sum(1), .2))[:, None]).reshape(G[1:-1].shape)
        co = np.array([.060, .001, 0]); inn = unit((co - E) * [1, 1, 0]); G = np.concatenate([lo[None], G, (E + inn * .0045 + [0, 0, .0004])[None], (E + inn * .0060 - [0, 0, .020])[None]]); k = len(G); V_ = G.reshape(-1, 3); I = np.arange(k * n).reshape(k, n); N_ = np.roll(I, -1, 1)
        quad = lambda A, B, C_, D: np.concatenate([np.stack([A, B, C_], -1).reshape(-1, 3), np.stack([A, C_, D], -1).reshape(-1, 3)]); T = quad(I[:-1], N_[:-1], N_[1:], I[1:]); upper = dict(V=V_, T=T, N=vnormals(V_, T), seams=[(int(I[i, 0]), int(I[i + 1, 0])) for i in range(k - 1)])
        # tongue: a padded, slightly arched pad
        a_, b_, hl = self.A, self.B, self.HL; t_ = nrm(b_ - a_); y_ = V(0, 1, 0); n_ = np.cross(y_, t_); n_ = n_ if n_[0] > 0 else -n_; mid = (a_ + b_) / 2; q = resample_c(chaikin(np.array([(-hl, -.022), (-hl, .022), (hl - .007, .0285), (hl, .018), (hl, -.018), (hl - .007, -.0285)]), 2), 20)
        ring = lambda k_, h: mid + np.outer(q[:, 0] * k_, t_) + np.outer(q[:, 1] * k_, y_) + np.outer(h - 9.0 * (q[:, 1] * k_) ** 2, n_); m = 20; P = Parts()
        for hh, s in ((((1, -.0004), (.99, .0034), (.80, .0052)), 1), (((1, -.0004), (.97, -.0040), (.80, -.0052)), -1)):
            X = np.concatenate([np.concatenate([ring(k_, h), ring(k_, h)[:1]]) for k_, h in hh] + [(mid + n_ * hh[-1][1])[None]]); I = np.arange(3 * (m + 1)).reshape(3, m + 1); T = np.concatenate([quad(I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]), np.stack([I[2, :-1], I[2, 1:], np.full(m, 3 * (m + 1))], 1)]); f = X[T]; T = T if np.sum(np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]) @ n_) * s > 0 else T[:, ::-1]
            N = vnormals(X, T); N[I[:, 0]] = N[I[:, -1]] = unit(N[I[:, 0]] + N[I[:, -1]]); g = np.concatenate([np.repeat([1.12, 1.0, .80], m + 1), [0]])[:, None] * np.concatenate([np.tile(np.vstack([q, q[:1]]), (3, 1)), [[0, 0]]]); P.add(X, T, N, g)
        # sole: a wall whose upper edge hugs the upper, and the tread
        b, t1 = self.bottom(o[:, 0]).astype(float), z; e2 = unit(np.column_stack([np.roll(o[:, 1], -1) - np.roll(o[:, 1], 1), np.roll(o[:, 0], 1) - np.roll(o[:, 0], -1), 0 * z])); lev = lambda off, f: np.column_stack([(o + e2 * off)[:, :2], b + (t1 - b) * f]); gap = (o - U) * [1, 1, 0]; w = np.linalg.norm(gap, axis=1)
        top = U + gap * (np.minimum(w, .0036) / np.maximum(w, 1e-9))[:, None]; inn_ = U - r * .003; R = np.stack([inn_ - [0, 0, .0012], top + [0, 0, .0004], .45 * top + .55 * lev(.0022, 1.0) - [0, 0, 1] * (.20 * (t1 - b))[:, None], lev(.0024, .52), lev(.0012, .12), lev(-.0022, .0)]); R[2, :, 2] = b + (t1 - b) * .82
        R = np.concatenate([R, R[:, :1]], 1); k = len(R); X = R.reshape(-1, 3); I = np.arange(k * (n + 1)).reshape(k, n + 1); T = quad(I[1:, :-1], I[1:, 1:], I[:-1, 1:], I[:-1, :-1]); B = R[-1, :-1] * [1, 1, 1]; h = n // 2; cap = [(i, i + 1, n - i - 1) for i in range(h)] + [(i + 1, n - i - 2, n - i - 1) for i in range(h - 1)]; cap = np.array([t_ for t_ in cap if len(set(v % n for v in t_)) == 3]) % n; f = B[cap]; f = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])[:, 2]; cap[f > 0] = cap[f > 0][:, ::-1]; cap = cap[np.abs(f) > 1e-9]
        N = vnormals(X, T); N[I[:, 0]] = N[I[:, -1]] = unit(N[I[:, 0]] + N[I[:, -1]]); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R[3], axis=0), axis=1))]); v = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R.mean(1) * 0 + R[:, 0], axis=0), axis=1))]); Q = Parts(); Q.add(X, T, N, np.stack(np.broadcast_arrays(-s[None], v[:, None]), -1).reshape(-1, 2)); Nb = np.tile([0, 0, -1.0], (n, 1)); Q.add(B, cap, unit(Nb + .6 * N[I[-1, :-1]]), B[:, :2] * [1, -1]); return upper, P.out(), Q.out()

    BOX = (V(-.012, -.066, -.004), V(.315, .070, .150))
