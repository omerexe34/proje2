"""rider_b: full-face downhill helmet with peak, goggles, strap, trims and padding.

The shell is a star-shaped surface around the head centre: a smooth radius field through hand-placed profile points (side view,
front view, plan sections) plus hard-surface features (crest, stepped panels, vents, spoiler) that are written as signed distance
functions in the side and top view. The same functions drive the geometry, the normal map (evaluated per texel, no ray casts) and the
paint mask, so panel lines, vents and graphics always line up.
"""
import math
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy.interpolate import RBFInterpolator, PchipInterpolator, CubicSpline
from rider_b_mesh import *
from rider_b_body import sstep

V3 = lambda *a: np.array(a, float)


# ---- 2D signed distance helpers (negative inside) ------------------------------------------------------------------

def sd_poly(x, y, pts, r=0.0):
    """Signed distance to a polygon, corners rounded with radius r (the outline itself keeps its size)."""
    P = np.asarray(pts, float)
    if r:                                                                                    # shrink, then grow by r
        c = P.mean(0); n = len(P); Q = []
        for i in range(n):
            a, b, d = P[i - 1], P[i], P[(i + 1) % n]; e1 = (b - a) / np.linalg.norm(b - a); e2 = (d - b) / np.linalg.norm(d - b)
            n1, n2 = np.array([-e1[1], e1[0]]), np.array([-e2[1], e2[0]])
            if n1 @ (c - b) < 0: n1 = -n1
            if n2 @ (c - b) < 0: n2 = -n2
            m = n1 + n2; m = m / max(m @ m / 2, 0.35); Q.append(b + m * r)
        P = np.array(Q)
    d = np.full(np.shape(x), 1e9); s = np.ones(np.shape(x))
    for i in range(len(P)):
        a, b = P[i], P[i - 1]; ex, ey = b - a; wx, wy = x - a[0], y - a[1]; t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0, 1)
        d = np.minimum(d, (wx - ex * t) ** 2 + (wy - ey * t) ** 2)
        c1, c2, c3 = y >= a[1], y < b[1], ex * wy > ey * wx; f = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3); s = np.where(f, -s, s)
    return s * np.sqrt(d) - r


def sd_curve(x, y, pts):
    """Signed distance-like height above an open curve y = f(x) given by points (positive above)."""
    P = np.asarray(sorted(pts), float); f = PchipInterpolator(P[:, 0], P[:, 1], extrapolate=True); xc = np.clip(x, P[0, 0], P[-1, 0]); sl = f(xc, 1)
    return (y - f(xc)) / np.sqrt(1 + sl * sl)


# ---- the shell -----------------------------------------------------------------------------------------------------

SIDE = [(.142, .050), (.139, .085), (.121, .120), (.086, .146), (.036, .160), (-.020, .160), (-.070, .145), (-.112, .114), (-.140, .068), (-.151, .015), (-.147, -.035), (-.133, -.082), (-.112, -.112),
        (.153, .015), (.163, -.025), (.178, -.058), (.194, -.085), (.192, -.112), (.168, -.139), (.120, -.152), (.060, -.155), (.0, -.150), (-.060, -.136)]
SECT = {.132: [(.088, .040), (.050, .064), (0, .0765), (-.048, .066), (-.082, .036)],
        .100: [(.111, .056), (.066, .092), (0, .1090), (-.058, .096), (-.103, .055)],
        .050: [(.127, .062), (.082, .106), (.010, .1275), (-.060, .117), (-.118, .070)],
        .000: [(.139, .058), (.093, .106), (.010, .1300), (-.060, .121), (-.123, .073)],
        -.050: [(.153, .058), (.103, .107), (.015, .1290), (-.055, .120), (-.116, .074)],
        -.100: [(.172, .052), (.121, .098), (.030, .1210), (-.045, .112), (-.100, .072)],
        -.140: [(.143, .050), (.097, .086), (.030, .1050), (-.035, .096), (-.078, .058)]}


CREST = [-.15, -.10, 0, .08, .14], [.014, .020, .026, .031, .034]
HALO = [(-.155, .060), (-.120, .068), (-.055, .088), (.010, .092), (.060, .076), (.105, .058), (.150, .050)]
CHEEK = [(-.140, -.030), (-.070, -.052), (0, -.066), (.050, -.062), (.100, -.074), (.145, -.090), (.200, -.100)]


class Shell:
    """scale: 1 = Kaan's size (0.26 m wide)."""
    NA, NE, PAD = 720, 360, 8

    def __init__(self, centre, scale=1.0):
        self.C, self.s = np.asarray(centre, float), scale; P = [(x, 0, z) for x, z in SIDE]
        for z, r in SECT.items(): P += [(x, y * sg, z) for x, y in r for sg in (1, -1)]
        P = np.array(P); r = np.linalg.norm(P, axis=1); rbf = RBFInterpolator(P / r[:, None], r, kernel='thin_plate_spline', smoothing=2e-6)
        na, ne, k = self.NA, self.NE, self.PAD; az = np.arange(na) * 2 * math.pi / na; el = -math.pi / 2 + (np.arange(ne) + .5) * math.pi / ne       # radius table on a sphere grid, continued over the poles
        A, E = np.meshgrid(az, el); D = np.stack([np.cos(A) * np.cos(E), np.sin(A) * np.cos(E), np.sin(E)], -1).reshape(-1, 3); R = rbf(D).reshape(ne, na); hs = na // 2
        R = np.vstack([np.roll(R[:k][::-1], hs, 1), R, np.roll(R[-k:][::-1], hs, 1)]); R = np.hstack([R[:, -k:], R, R[:, :k]]); self.tab = ndimage.spline_filter(R, 3, mode='nearest')

    def base(self, D):
        """Radius of the smooth form in unit directions D (unscaled metres)."""
        az = np.arctan2(D[:, 1], D[:, 0]) % (2 * math.pi); el = np.arcsin(np.clip(D[:, 2], -1, 1)); k = self.PAD
        return ndimage.map_coordinates(self.tab, [(el + math.pi / 2) * self.NE / math.pi - .5 + k, az * self.NA / (2 * math.pi) + k], order=3, prefilter=False, mode='nearest')

    def point(self, D, feat=True):
        r = self.base(D); p = D * r[:, None]
        if feat: r = r + self.features(p)[0]
        return D * r[:, None]                                                               # relative to the centre, unscaled

    def world(self, p): return self.C + p * self.s

    # signed distances of every design element, in metres; p: points of the smooth form relative to the centre
    def shapes(self, p):
        x, y, z = p.T; ay = np.abs(y); az = np.arctan2(ay, x); q = az * 0.150; S = {}
        S['crest'] = ay - np.interp(x, CREST[0], CREST[1])                                                                           # raised centre band
        S['halo'] = np.where(z > -0.02, -sd_curve(x, z, HALO), 0.05)                                                                                                    # upper panel, above a rising line
        S['cheek'] = sd_curve(x, z, CHEEK)                                                                                                                              # lower panel, below a falling line
        S['scoop'] = sd_poly(x, z, [(-.020, -.050), (-.066, -.030), (-.112, -.028), (-.098, -.056), (-.048, -.072)], .006) + np.where(ay < .03, .05, 0)                   # exhaust behind the ear
        S['crown'] = sd_poly(x, ay, [(.070, .043), (.020, .046), (-.026, .044), (-.030, .058), (.022, .068), (.064, .060)], .005) + np.where(z < .03, .05, 0)            # teardrop vents beside the crest
        S['crown2'] = sd_poly(x, ay, [(-.052, .036), (-.096, .029), (-.104, .042), (-.060, .056)], .005) + np.where(z < .03, .05, 0)
        S['brow'] = sd_poly(q, z, [(.018, .070), (.072, .071), (.080, .083), (.020, .085)], .005) + np.where(x < 0, .05, 0)                                               # intakes under the peak
        S['rear'] = sd_poly(np.pi * .150 - q, z, [(.012, .046), (.060, .056), (.066, .040), (.012, .029)], .004) + np.where(x > 0, .05, 0)
        S['mouth'] = sd_poly(q, z, [(-.030, -.076), (.030, -.076), (.040, -.092), (.026, -.113), (-.026, -.113), (-.040, -.092)], .006) + np.where(x < 0, .05, 0)
        S['chin1'] = sd_poly(q, z, [(.054, -.074), (.092, -.069), (.086, -.082), (.055, -.091)], .004) + np.where(x < 0, .05, 0)
        S['chin2'] = sd_poly(q, z, [(.052, -.100), (.080, -.092), (.070, -.108), (.050, -.115)], .004) + np.where(x < 0, .05, 0)
        return S

    def features(self, p):
        """Radial displacement and vent mask (1 = black, recessed)."""
        S = self.shapes(p); step = lambda d, w: 1 - sstep(-w, w, d); r = np.zeros(len(p)); x, y, z = p.T
        back = sstep(-.075, -.125, x); r += 0.0042 * step(S['crest'], .0030) * (1 - .55 * back) * sstep(.058, .082, z)
        r += (0.0030 + 0.0085 * back * np.exp(np.minimum(S['halo'], 0) / .016)) * step(S['halo'], .0022)                                        # the upper panel ends in a spoiler lip at the back
        r += 0.0028 * step(S['cheek'], .0022)
        vent = np.zeros(len(p))
        for n, d in (('scoop', .0065), ('crown', .0055), ('crown2', .005), ('brow', .0055), ('rear', .0055), ('mouth', .0085), ('chin1', .0055), ('chin2', .005)):
            m = step(S[n] + .0015, .0028); r += .0012 * np.exp(-(S[n] / .0035) ** 2) - d * m; vent = np.maximum(vent, m)                 # raised lip around each opening
        return r, vent


def port_curves():
    """Eye port edges in the smooth form's coordinates: elevation over azimuth (radians), front centre → temple."""
    top = [(.142, 0, .052), (.128, .058, .054), (.094, .100, .048), (.064, .118, .036), (.050, .125, .020)]
    bot = [(.178, 0, -.058), (.158, .055, -.058), (.112, .101, -.051), (.072, .119, -.040), (.052, .125, -.022)]
    f = []
    for c in (top, bot):
        c = np.array(c); az = np.arctan2(c[:, 1], c[:, 0]); el = np.arctan2(c[:, 2], np.hypot(c[:, 0], c[:, 1])); f.append(PchipInterpolator(np.r_[-az[:0:-1], az], np.r_[el[:0:-1], el]))
    return f[0], f[1], float(np.arctan2(.125, .049))


def rim_curve():
    """Lower rim: elevation over |azimuth|."""
    c = np.array([(.150, 0, -.140), (.128, .058, -.143), (.082, .092, -.147), (.030, .106, -.147), (-.020, .102, -.137), (-.066, .084, -.119), (-.098, .050, -.104), (-.110, 0, -.099)])
    az = np.arctan2(c[:, 1], c[:, 0]); el = np.arctan2(c[:, 2], np.hypot(c[:, 0], c[:, 1])); return PchipInterpolator(az, el)


# ---- game mesh parts -------------------------------------------------------------------------------------------------

from rider_b_bake import Part, text_stamp, goat_stamp


def dir_of(az, el): return np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], -1)


def smooth_loop(P, n):
    """Closed curve through P resampled to n points of equal spacing."""
    P = np.asarray(P, float); Q = np.vstack([P, P[:1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; f = CubicSpline(s, Q, bc_type='periodic'); d = f(np.linspace(0, s[-1], 2000))
    s2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))]; t = np.linspace(0, s2[-1], n, endpoint=False); return np.stack([np.interp(t, s2, d[:, k]) for k in range(d.shape[1])], 1)


def tube_loop(P, N, ra, rb, k=8):
    """Closed tube along loop P with outward directions N: half axes ra (along N) and rb (across). → V, F"""
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = N - T * (N * T).sum(1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True); B = np.cross(T, N)
    a = np.linspace(0, 2 * math.pi, k, endpoint=False); V = (P[:, None] + N[:, None] * (ra * np.cos(a))[None, :, None] + B[:, None] * (rb * np.sin(a))[None, :, None]).reshape(-1, 3); n = len(P)
    F = [(i * k + j, i * k + (j + 1) % k, ((i + 1) % n) * k + (j + 1) % k, ((i + 1) % n) * k + j) for i in range(n) for j in range(k)]
    F = np.array(F); V_ = V.reshape(n, k, 3); d = (V_ - P[:, None]).reshape(-1, 3); fn = face_normals(V, F)
    return V, F if (fn * d[F[:, 0]]).sum() > 0 else F[:, ::-1]


@dataclass
class HelmetDesign:
    number: str = '07'
    word: str = 'KEÇİ'


class Helmet:
    """Builds all parts around the head centre (Blender axes, rest pose)."""
    SKULL = (-.010, 0, -.010), (.100, .0775, .1175)                                            # centre and half axes of the head inside

    def __init__(self, centre, scale=1.0, design=HelmetDesign(), tris=4400):
        self.S = Shell(centre, scale); self.design = design; self.top, self.bot, self.azp = port_curves(); self.rim = rim_curve(); self.tris = tris
        self.word, self.num, self.goat = text_stamp(design.word), text_stamp(design.number), goat_stamp()

    # upper / lower guide lines: port edges, continued around the back
    def lines(self, az):
        a = np.abs(az); e1, e2 = float(self.top(self.azp)), float(self.bot(self.azp)); w = sstep(self.azp, 2.4, a); i = a <= self.azp
        return np.where(i, self.top(np.clip(a, 0, self.azp)), e1 + (0.20 - e1) * w), np.where(i, self.bot(np.clip(a, 0, self.azp)), e2 + (-0.26 - e2) * w)

    def port_loop(self, n):
        """Rounded outline of the eye port as azimuth / elevation pairs."""
        a = np.linspace(-self.azp, self.azp, 25); up = np.stack([a, self.top(a)], 1); lo = np.stack([a[::-1], self.bot(a[::-1])], 1); L = np.vstack([up, lo])
        for _ in range(3): L = np.vstack([L, L[:1]]); L = (np.stack([0.75 * L[:-1] + 0.25 * L[1:], 0.25 * L[:-1] + 0.75 * L[1:]], 1)).reshape(-1, 2)     # corner cutting
        return smooth_loop(L, n)

    def shell(self):
        S = self.S; k1, k2 = 56, 96; A = np.r_[np.linspace(0, self.azp, k1, endpoint=False), np.linspace(self.azp, math.pi, k2 + 1)]
        t = np.linspace(0, 1, 100); rows = []
        tp, bt = self.lines(A); rm = self.rim(A)
        E = np.concatenate([(math.pi / 2) * (1 - t[:, None]) + tp * t[:, None], bt * 0 + tp + (bt - tp) * np.linspace(0, 1, 34)[1:, None], bt + (rm - bt) * np.linspace(0, 1, 60)[1:, None]])
        AA = np.broadcast_to(A, E.shape); nr, nc = E.shape; F = np.array(grid(nc - 1, nr - 1)); r = F[:, 0] // nc; c = F[:, 0] % nc; hole = (r >= 99) & (r < 99 + 33) & (c < k1); F = F[~hole]
        # round the corner of the port: pull its border onto the smoothed outline
        AE = np.stack([AA.ravel(), E.ravel()], 1); L = self.port_loop(800); L = L[L[:, 0] >= -1e-6]
        rr, cc = np.divmod(np.arange(nr * nc), nc); b = ((rr == 99) | (rr == 99 + 33)) & (cc <= k1) | ((cc == k1) & (rr >= 99) & (rr <= 99 + 33)); bi = np.nonzero(b)[0]
        from scipy.spatial import cKDTree
        mv = L[cKDTree(L).query(AE[bi])[1]] - AE[bi]; mv[cc[bi] == 0, 0] = 0
        k = cKDTree(AE[bi]); d, j = k.query(AE, k=1); w = np.exp(-(d / 0.05) ** 2); AE = AE + mv[j] * w[:, None]; AE[bi] = AE[bi]; AE[cc == 0, 0] = 0; AE[cc == nc - 1, 0] = math.pi
        P = S.point(dir_of(AE[:, 0], AE[:, 1])); P[:nc] = P[:nc].mean(0); P[np.abs(P[:, 1]) < 1e-7, 1] = 0
        T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); V, T = weld(P, T, 1e-6); V, T = decimate(V, T, self.tris // 2)
        V[np.abs(V[:, 1]) < 3e-4, 1] = 0; mid = V[:, 1] == 0; d = V / np.linalg.norm(V, axis=1, keepdims=True); V = S.point(d); V[mid, 1] = 0
        if (face_normals(V, T) * V[T].mean(1)).sum() < 0: T = T[:, ::-1]
        uv, _ = unwrap(V, T, [], 'ANGLE_BASED'); k = island_scale(V, T, uv, slice(None)); uv = uv / k
        n = len(V); m = np.arange(n) + n; left = np.nonzero(~mid)[0]; m[mid] = np.nonzero(mid)[0]                                # weld the halves on the centre line
        V2 = np.vstack([V, V * [1, -1, 1]]); T2 = np.vstack([T, m[T][:, ::-1]]); U2 = np.concatenate([uv, (uv * [-1, 1])[:, ::-1]]); isl = np.r_[np.zeros(len(T), int), np.ones(len(T), int)]
        V2, T2 = compact(V2, T2)[:2]
        return Part('shell', 'PAINT_Helmet', S.world(V2), T2, U2, isl, shade=self.shade_shell)

    # ---- design: colour 0 = main, r = secondary (carbon black), g = accent, b = detail
    def shade_shell(self, tx):
        S = self.S; p = (tx.P - S.C) / S.s; D = p / np.linalg.norm(p, axis=1, keepdims=True); b = S.base(D); q = D * b[:, None]; r0, vent = S.features(q); P0 = D * (b + r0)[:, None]
        a = np.where(np.abs(D[:, 2:]) < 0.9, 1.0, 0.0); ax = np.concatenate([1 - a, 0 * a, a], 1); t = np.cross(ax, D); t /= np.linalg.norm(t, axis=1, keepdims=True); s = np.cross(D, t); e = 0.0035
        def at(o): d = D + o * e; d /= np.linalg.norm(d, axis=1, keepdims=True); return S.point(d)
        n = np.cross(at(t) - at(-t), at(s) - at(-s)); n /= np.linalg.norm(n, axis=1, keepdims=True); n *= np.sign((n * D).sum(1, keepdims=True))
        sh = S.shapes(q); x, y, z = q.T; ay = np.abs(y); aa = tx.aa; az = np.arctan2(ay, x)
        # graphics in the side view: carbon base, main colour swoosh, thin accent lines
        line = lambda pts: sd_curve(x, z, pts); h = lambda d: aa(d)
        up = line(HALO)
        lo = line(CHEEK)
        sw_t = line([(-.160, .034), (-.100, .046), (-.040, .052), (.020, .040), (.060, .020)]); sw_b = line([(-.160, .006), (-.090, .004), (-.030, -.012), (.030, -.040), (.090, -.064), (.150, -.078), (.200, -.086)])
        red = np.zeros(len(x)); grn = np.zeros(len(x)); blu = np.zeros(len(x))
        # upper half: main colour with a carbon crest; lower half carbon
        low = h(sw_b); red = np.maximum(red, low)                                                                             # carbon below the swoosh
        cr = h(sh['crest'] - .001) * (z > .0); red = np.maximum(red * (1 - cr) + cr, 0)
        # accent (white) blades
        bl = np.maximum(np.maximum(sw_b - .010, -(sw_b - .002)), -(x + .148) * 4); g1 = h(bl) * (1 - cr)
        slash = lambda x0, w, s=0.9: np.maximum(np.abs((x - x0) - (z - .05) * s) / math.hypot(1, s) - w, -(z - .062 - 0 * x)); g2 = np.maximum(h(slash(-.030, .0055)), h(slash(-.052, .0028))) * h(.0125 - sh['crest'])
        g3 = h(np.maximum(np.abs(sh['crest'] - .0045) - .0016, -(z - .062)))
        nd = np.interp(x, [-.150, -.100, -.020, .050], [.0105, .0085, .0045, 0]); g4 = h(np.maximum(np.abs(up + .0135) - nd / 2, x - .050));
        grn = np.clip(np.maximum(np.maximum(np.maximum(g1, g2 * h(-up)), g3), g4), 0, 1)
        # word on both cheeks, number at the back, badge on the forehead side
        u = np.where(y > 0, -1.0, 1.0) * (x - .042); w1 = h(self.word(u / .026, (z + .1065 - .10 * (x - .042) * 0) / .026) * .026); wm = w1 * (np.abs(D[:, 1]) > .45); wm = np.where(z < -.04, wm, 0)
        grn = np.maximum(grn, wm)
        nb = h(self.num(-y / .040, (z + .080) / .040) * .040) * (x < -.05); blu = np.maximum(blu, nb)
        gt = h(self.goat(u * 0 + np.where(y > 0, -1.0, 1.0) * (x + .062) / .046, (z + .006) / .046) * .046) * (np.abs(D[:, 1]) > .4); gt = gt * 0
        # vents and their lips stay black
        blk = np.clip(vent * 1.2, 0, 1); lip = np.zeros(len(x))
        for k in ('scoop', 'crown', 'crown2', 'brow', 'rear', 'mouth', 'chin1', 'chin2'): lip = np.maximum(lip, h(sh[k] - .0014))
        grn, blu = grn * (1 - lip), blu * (1 - lip); red = np.maximum(red, lip)
        red = red * (1 - grn) * (1 - blu); grn = grn * (1 - blu)
        # carbon twill in the secondary colour, grille in the vents
        tow = .0036; i, j = np.floor(tx.uv[:, 0] / tow), np.floor(tx.uv[:, 1] / tow); fu, fv = tx.uv[:, 0] / tow - i - .5, tx.uv[:, 1] / tow - j - .5; over = ((i + j) % 4) < 2; carb = red * (1 - lip)
        hh = np.where(over, np.cos(fu * math.pi), np.cos(fv * math.pi)) * .00010 * carb; rough = 0.27 + carb * np.where(over, .05, .17)
        g = .0046; gx, gy = tx.uv[:, 0] / g, tx.uv[:, 1] / g; m = np.minimum(np.abs((gx + gy) % 1 - .5), np.abs((gx - gy) % 1 - .5)); hh += blk * np.clip(1 - m * 4, 0, 1) * .0012; rough = np.where(blk > .3, .85, rough)
        # panel gap lines of the steps
        for d in (sh['halo'], sh['cheek']): hh -= .0005 * np.exp(-((d + .001) / .0008) ** 2) * (1 - lip)
        return dict(n=n, h=hh, mask=np.stack([red, grn, blu], 1), rough=rough, ao=None)

    # ---- peak ----
    PK = np.array([[(.062, 0, .172), (.059, .050, .160), (.048, .097, .126), (.024, .137, .058)], [(.103, 0, .1725), (.101, .050, .1625), (.090, .096, .133), (.070, .137, .074)],
                   [(.144, 0, .1675), (.142, .047, .1595), (.132, .088, .136), (.116, .127, .090)], [(.184, 0, .157), (.181, .042, .1505), (.171, .079, .132), (.156, .111, .102)], [(.219, 0, .143), (.215, .036, .139), (.203, .066, .127), (.186, .090, .109)]])

    def peak_pos(self, side):
        """u across (0 right … 1 left), v from the root to the tip; side +1 top, -1 underside."""
        C = self.PK; M = np.concatenate([C[:, :0:-1] * [1, -1, 1], C], 1); f1 = CubicSpline(np.linspace(0, 1, 7), M, axis=1); vk = np.linspace(0, 1, 5)
        U = np.linspace(0, 1, 121); G = CubicSpline(vk, f1(U), axis=0)(np.linspace(0, 1, 121)); from scipy.interpolate import RegularGridInterpolator
        f = RegularGridInterpolator((np.linspace(0, 1, 121), U), G, method='linear'); n = np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0)); n /= np.linalg.norm(n, axis=2, keepdims=True); n *= np.sign(n[60, 60, 2]); fn = RegularGridInterpolator((np.linspace(0, 1, 121), U), n, method='linear')
        self.pk_f, self.pk_n = f, fn
        def pos(u, v):
            u, v = np.clip(u, 0, 1), np.clip(v, 0, 1); q = np.stack([v, u], 1); P, N = f(q), fn(q); s = np.abs(u * 2 - 1); h = self.peak_relief(s, v)[0] if side > 0 else -.0032 - .0008 * np.cos(np.clip(s, 0, 1) * math.pi / 2) + .4 * self.peak_relief(s, v)[0]
            e = np.minimum(np.minimum(1 - s, .6) * .137, np.minimum(v, 1 - v) * .16); rnd = .0016 * (1 - np.sqrt(np.clip(1 - (1 - np.clip(e / .0016, 0, 1)) ** 2, 0, 1)))              # rounded rim
            return P + N * (h - side * rnd)[:, None]
        return pos

    def peak_relief(self, s, v):
        """Height of the peak's sculpted top over s = |across| and v: centre ridge, side steps, two slots."""
        st = lambda d, w: 1 - sstep(-w, w, d); w = .20 - .07 * v; r = .0052 * st(s - w, .035) * sstep(.0, .10, v) * (1 - .35 * sstep(.86, 1, v)); r = r + .0026 * st(.70 - .10 * v - s, .02)
        slot = np.maximum(np.maximum(np.abs(s - .44 + .05 * (v - .5)) - .085, np.abs(v - .52) - .20), (np.abs(s - .44) / .085 + np.abs(v - .52) / .20 - 1.55) * .05); return r - .0045 * st(slot, .012), slot

    def peak(self):
        up, dn = self.peak_pos(1), self.peak_pos(-1); u = np.array([0, .07, .15, .23, .31, .385, .42, .5, .58, .615, .69, .77, .85, .93, 1]); v = np.array([0, .10, .28, .48, .70, .88, 1]); out = []
        for nme, pos, us, sgn in (('peak_top', up, u, 1), ('peak_under', dn, u[::2], -1)):
            V, F, PR, UV = patch(pos, us, v); n0 = face_normals(V, F).sum(0)[2]; fl = n0 * sgn < 0
            if fl: F, PR, UV = F[:, ::-1], PR[:, ::-1], UV[:, ::-1]
            out.append((nme, V, F, PR, UV, pos, sgn))
        # rim strip between both skins
        V1, V2 = out[0][1], out[1][1]; nu, nu2, nv_ = len(u), len(u[::2]), len(v); parts = []
        for nme, V, F, PR, UV, pos, sgn in out:
            sg = np.sign((patch_normal(pos, np.array([.4]), np.array([.5]))[0] @ self.pk_n(np.array([[.5, .4]]))[0]) * sgn)
            def shade(tx, PR=PR, pos=pos, sg=sg, sgn=sgn):
                q = tx.corner_interp(PR); s = np.abs(q[:, 0] * 2 - 1); n = patch_normal(pos, q[:, 0], q[:, 1], 2e-3, sg); _, slot = self.peak_relief(s, q[:, 1]); aa = lambda d, k=.137: tx.aa(d * k)
                if sgn < 0: return dict(n=n, mask=np.stack([np.ones(len(s)), 0 * s, 0 * s], 1), rough=.55)
                v = q[:, 1]; red = aa(s - (.20 - .07 * v)); grn = aa(np.abs(s - (.20 - .07 * v) - .035) - .014); side = aa((.70 - .10 * v) - s); red = np.maximum(red, side); grn = np.maximum(grn * (1 - side), aa(np.abs(s - (.70 - .10 * v) + .02) - .008) * 0)
                sl = aa(slot); red = np.maximum(red, sl); grn *= 1 - sl; uu = (q[:, 0] - .5) * 2 * .137; wd = aa(self.goat(-uu / .036 * np.sign(1), (.80 - v) * .16 / .036 + .0) * .036, 1.0) * 0
                gt = tx.aa(self.goat(uu / .030 * -1, 1 - (v - .60) * .160 / .030) * .030); blu = gt; red *= 1 - blu; grn = grn * (1 - blu); red = red * (1 - grn); return dict(n=n, mask=np.stack([red, grn, blu], 1), rough=np.where(sl > .3, .8, .28))
            parts.append(Part(nme, 'PAINT_Helmet', self.S.world(V), F, UV, None, shade=shade, density=1.0 if sgn > 0 else 0.45))
        ring = lambda n_, k: np.r_[np.arange(n_), np.arange(1, k) * n_ + n_ - 1, (k - 1) * n_ + np.arange(n_ - 2, -1, -1), np.arange(k - 2, 0, -1) * n_]
        A, B = V1[ring(nu, nv_)], V2[ring(nu2, nv_)]; ia = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([A, A[:1]]), axis=0), axis=1))]; ib = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([B, B[:1]]), axis=0), axis=1))]; ia /= ia[-1]; ib /= ib[-1]
        F, i, j = [], 0, 0; na, nb = len(A), len(B)
        while i < na or j < nb:
            if j >= nb or (i < na and ia[i + 1] <= ib[j + 1] + 1e-9): F.append((i, (i + 1) % na, na + j % nb)); i += 1
            else: F.append((i % na, na + (j + 1) % nb, na + j)); j += 1
        V = np.vstack([A, B]); F = np.array(F); c = V.mean(0); F = F if (face_normals(V, F) * (V[F].mean(1) - c)).sum() > 0 else F[:, ::-1]
        U = np.zeros((len(F), 3, 2))                                                         # one flat colour: a small patch of texture is enough
        U[:, 1, 0] = U[:, 2, 1] = .004; parts.append(Part('peak_rim', 'PAINT_Helmet', self.S.world(V), F, U, None, shade=lambda tx: dict(mask=np.tile([1., 0, 0], (len(tx.idx), 1)), rough=.5)))
        return parts

    # ---- trims, padding, head ----
    def edge_frames(self, kind, n):
        """Loop along the eye port or the lower rim: points on the finished shell and its normals."""
        S = self.S
        if kind == 'port': L = self.port_loop(n)
        else: a = np.linspace(-math.pi, math.pi, 400, endpoint=False); L = np.stack([a, self.rim(np.abs(a))], 1); P = S.point(dir_of(L[:, 0], L[:, 1])); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1))]; L = np.stack([np.interp(np.arange(n) / n * s_[-1], s_, np.r_[a, math.pi]), np.zeros(n)], 1); L[:, 1] = self.rim(np.abs(L[:, 0]))
        d = dir_of(L[:, 0], L[:, 1]); P = S.point(d); e = .02; h = lambda o: (lambda q: S.point(q / np.linalg.norm(q, axis=1, keepdims=True), False))(d + o)
        t = np.cross([0, 0, 1.], d); t /= np.linalg.norm(t, axis=1, keepdims=True); b = np.cross(d, t); N = np.cross(h(t * e) - h(-t * e), h(b * e) - h(-b * e)); N /= np.linalg.norm(N, axis=1, keepdims=True); N *= np.sign((N * d).sum(1, keepdims=True))
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0); T /= np.linalg.norm(T, axis=1, keepdims=True); I = np.cross(N, T); c = dir_of(np.array([0.]), np.array([0.05 if kind == 'port' else -1.5]))[0] * .13
        I *= np.sign((I * (c - P)).sum(1, keepdims=True)); return P, N, I                    # I points into the opening

    def ribbon(self, P, N, I, prof):
        """Sweeps a profile [(inwards, outwards), …] along a closed loop. → V, F (k = len(prof) per section)."""
        k, n = len(prof), len(P); V = np.concatenate([[p + i * a + m * b for a, b in prof] for p, i, m in zip(P, I, N)]); return V, np.array([(i * k + j, i * k + j + 1, ((i + 1) % n) * k + j + 1, ((i + 1) % n) * k + j) for i in range(n) for j in range(k - 1)])

    def trims(self):
        out = []; W = self.S.world
        P, N, I = self.edge_frames('port', 64); V, F = self.ribbon(P, N, I, [(-.0052, -.0015), (-.0046, .0022), (-.0008, .0034), (.0032, .0018), (.0036, -.0060)]); F = self.face_out(V, F, P, N, 64); out.append(Part('trim_port', 'M_Rubber', W(V), F))
        P2, N2, I2 = self.edge_frames('rim', 56); V, F = self.ribbon(P2, N2, I2, [(-.0060, -.0015), (-.0052, .0024), (0, .0034), (.0040, .0012), (.0040, -.0060)]); F = self.face_out(V, F, P2, N2, 56); out.append(Part('trim_rim', 'M_Rubber', W(V), F))
        # padding closes the gap between shell and head / neck
        hc, ha = np.array(self.SKULL[0]), np.array(self.SKULL[1]); Q, Nq, Iq = P[::2], N[::2], I[::2]; k = len(Q)
        d = Q - hc; d = d + Iq * .012; d[:, 0] -= .030; on = hc + d / np.linalg.norm(d / ha, axis=1, keepdims=True) * .985
        R = [Q + Iq * .0034 - Nq * .003, Q + Iq * .0060 - Nq * .012, (Q + Iq * .0100 - Nq * .026) * .8 + on * .2, on]; V = np.stack(R, 1).reshape(-1, 3); F = np.array([(i * 4 + j, i * 4 + j + 1, ((i + 1) % k) * 4 + j + 1, ((i + 1) % k) * 4 + j) for i in range(k) for j in range(3)]); out.append(Part('pad_port', 'M_Rubber', W(V), self.face_in(V, F, Q, 4)))
        Q, Nq, Iq = P2[::2], N2[::2], I2[::2]; k = len(Q); ax = np.array([-.034, 0, 0]); e = (Q - ax) * [1, 1, 0]; e /= np.linalg.norm(e, axis=1, keepdims=True); on = ax + e * .056 + np.array([0, 0, 1.]) * (Q[:, 2:] + .034)
        R = [Q + Iq * .0038 - Nq * .003, Q + Iq * .0070 - Nq * .012, (Q + Iq * .0060 - Nq * .024) * .85 + on * .15, on]; V = np.stack(R, 1).reshape(-1, 3); F = np.array([(i * 4 + j, i * 4 + j + 1, ((i + 1) % k) * 4 + j + 1, ((i + 1) % k) * 4 + j) for i in range(k) for j in range(3)]); fn = face_normals(V, F); out.append(Part('pad_rim', 'M_Rubber', W(V), F if fn[:, 2].sum() < 0 else F[:, ::-1]))
        return out

    @staticmethod
    def face_out(V, F, P, N, n):
        k = len(V) // n; c = np.repeat(P - N * .004, k, 0); fn = face_normals(V, F); return F if (fn * (V[F].mean(1) - c[F[:, 0]])).sum() > 0 else F[:, ::-1]

    @staticmethod
    def face_in(V, F, P, k):
        """Lining faces look into the opening."""
        c = V.reshape(-1, k, 3)[:, 1:3].mean((0, 1)); fn = face_normals(V, F); m = V[F].mean(1); return F if (fn * (c - m)).sum() > 0 else F[:, ::-1]

    def screws(self):
        out = []; f, n = None, None; pos = self.peak_pos(1)
        for i, (u, v, r) in enumerate(((.5, .085, .0065), (.022, .16, .0085), (.978, .16, .0085))):
            q = np.array([[v, u]]); P, N = self.pk_f(q)[0], self.pk_n(q)[0]; hgt = self.peak_relief(np.array([abs(u * 2 - 1)]), np.array([v]))[0][0]; P = P + N * hgt; t = np.cross(N, [1., 0, 0]); t /= np.linalg.norm(t); b = np.cross(N, t); k = 10; a = np.arange(k) * 2 * math.pi / k
            ring = lambda rr, hh: P + N * hh + rr * (np.cos(a)[:, None] * t + np.sin(a)[:, None] * b); V = np.vstack([ring(r, -.001), ring(r, .0018), ring(r * .82, .0028), ring(r * .45, .0028), ring(r * .40, .0008)])
            F = np.array([(j * k + m, j * k + (m + 1) % k, (j + 1) * k + (m + 1) % k, (j + 1) * k + m) for j in range(4) for m in range(k)]); F = F if (face_normals(V, F)[k:2 * k] @ N).sum() > 0 else F[:, ::-1]
            T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]], [(4 * k, 4 * k + m, 4 * k + m + 1) for m in range(1, k - 1)]]); out.append(Part(f'screw{i}', 'M_Rubber', self.S.world(V), T))
        return out


# ---- goggles ---------------------------------------------------------------------------------------------------------

class Goggles:
    """Race goggles sitting in the port: toric mirrored lens, stepped frame with nose arch, foam, outriggers and a strap round the shell."""
    LENS = (1.0, .85, .16, .06), (.42, .16, .16, .10), (.10, .30, .85, .55)                      # mirror coating, bottom → top (linear r, g, b)

    def __init__(self, helmet, word='DİK İNİŞ'):
        self.h, self.S = helmet, helmet.S; self.word, self.goat = text_stamp(word), goat_stamp()

    def outline(self, n, grow=0.0):
        """Outline in the lens's own (y, z) plane: wide rounded shape with a nose arch."""
        c = [(0, .0405), (.040, .0420), (.070, .0365), (.0865, .0180), (.0880, -.0050), (.0780, -.0270), (.0530, -.0405), (.0270, -.0390), (.0125, -.0265), (0, -.0225)]
        c = np.array(c + [(-a, b) for a, b in c[-2:0:-1]]); L = smooth_loop(c, n * 4)
        t = np.roll(L, -1, 0) - np.roll(L, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); m = np.stack([t[:, 1], -t[:, 0]], 1); m *= np.sign((m * L).sum(1).mean()); L = L + m * grow; return L[::4]

    def surf(self, yz, off=0.0):
        """Toric surface: (y, z) → 3D point pushed out by off."""
        y, z = yz[:, 0], yz[:, 1]; th = y / .098; R = .098 + off; bow = -z ** 2 / (2 * .16)
        P = np.stack([.0315 + (R + bow) * np.cos(th), (R + bow) * np.sin(th), z - .0015], 1); n = np.stack([np.cos(th), np.sin(th), z / .16], 1); return P, n / np.linalg.norm(n, axis=1, keepdims=True)

    def parts(self):
        W = self.S.world; out = []; n = 44; L = self.outline(n)
        # lens: concentric rings, slightly domed
        rings = [1.0, .80, .52, .22]; an = np.arctan2(L[:, 1] / .040, L[:, 0] / .087); el = np.stack([np.cos(an) * .087, np.sin(an) * .040], 1)
        yz = np.vstack([r * (L * (1 - min(1, 2.2 * (1 - r))) + el * min(1, 2.2 * (1 - r))) + np.array([0, .003]) * (1 - r) for r in rings] + [np.array([[0, .003]])]); V, LN = self.surf(yz, .0005); c = len(V) - 1
        F = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)]; T = [t for q in F for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))] + [(3 * n + i, 3 * n + (i + 1) % n, c) for i in range(n)]; T = np.array(T); T = T if face_normals(V, T)[:, 0].sum() > 0 else T[:, ::-1]
        z = np.clip((V[:, 2] + .040) / .082, 0, 1); C = np.stack([np.interp(z, [0, .30, .62, 1], c) for c in self.LENS], 1); out.append(Part('lens', 'M_Lens', W(V), T, N=LN, col=np.concatenate([C, np.zeros((len(V), 1))], 1)))
        # frame: profile swept round the outline (distance outwards, height)
        prof = [(-.0008, .0002), (.0002, .0036), (.0026, .0050), (.0066, .0040), (.0092, .0006), (.0098, -.0060), (.0080, -.0120)]; k = len(prof); G = self.outline(n, .004); fr = []
        for a, h in prof: fr.append(self.surf(self.outline(n, a), h)[0])
        FR = np.stack(fr, 1).reshape(-1, 3); F = np.array([(i * k + j, i * k + j + 1, ((i + 1) % n) * k + j + 1, ((i + 1) % n) * k + j) for i in range(n) for j in range(k - 1)]); fn = face_normals(FR, F); F = F if fn[2::k - 1][:, 0].sum() > 0 else F[:, ::-1]; flip = fn[2::k - 1][:, 0].sum() <= 0
        ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([G, G[:1]]), axis=0), axis=1))]; pl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(prof), axis=0), axis=1))]
        UV = np.array([[(ln[i], pl[j]), (ln[i], pl[j + 1]), (ln[i + 1], pl[j + 1]), (ln[i + 1], pl[j])] for i in range(n) for j in range(k - 1)]); UV = UV[:, ::-1] if flip else UV
        def shade(tx):
            u, v = tx.uv.T; red = tx.aa(v - .0048); red = np.maximum(red, tx.aa(.0165 - v)); p = (tx.P - self.S.C) / self.S.s; g = tx.aa(np.abs(np.abs(p[:, 1]) - .058) - .0035) * (1 - red) * (p[:, 2] < 0); return dict(mask=np.stack([red, g, 0 * g], 1), rough=np.where(red > .5, .55, .34))
        out.append(Part('frame', 'PAINT_Goggles', W(FR), F, UV, None, shade=shade))
        # foam: from the frame's back edge towards the face
        A, B, C_ = (self.surf(self.outline(n, a), h)[0] for a, h in ((.0076, -.011), (.0088, -.017), (.0050, -.030))); V = np.stack([A, B, C_], 1)[::2].reshape(-1, 3); m = n // 2; F = np.array([(i * 3 + j, i * 3 + j + 1, ((i + 1) % m) * 3 + j + 1, ((i + 1) % m) * 3 + j) for i in range(m) for j in range(2)]); ctr = V.mean(0); F = F if (face_normals(V, F) * (V[F].mean(1) - ctr)).sum() > 0 else F[:, ::-1]
        out.append(Part('foam', 'M_Rubber', W(V), F))
        out += self.strap(); return out

    def strap_line(self, s):
        """Centre line on the shell over s = 0 (rider's right port edge) … 1 (left): azimuth and height."""
        az = -1.10 - s * (2 * math.pi - 2.20); a = np.abs((az + math.pi) % (2 * math.pi) - math.pi); return az, np.interp(a, [1.10, 1.7, 2.5, math.pi], [.004, .001, -.004, -.006])

    def strap(self):
        S = self.S; W = S.world; hw = .0215; ns = 40; rows = [-1, -.93, 0, .93, 1]; t = np.linspace(0, 1, ns + 1)
        def pos(u, v, lift=None):
            """u along the strap, v across 0 … 1."""
            az, zc = self.strap_line(u); q = v * 2 - 1; z = zc + q * hw; r = np.full(len(z), .13); lift_ = np.where(np.abs(q) > .97, .0004, .0030) if lift is None else lift
            for _ in range(6): el = np.arctan2(z, r); r = S.base(dir_of(az, el)) * np.cos(el)
            d = dir_of(az, np.arctan2(z, r)); return d * (S.base(d) + lift_)[:, None]
        V, F, PR, UV = patch(lambda u, v: pos(u, np.where(v < .1, (v * 10 * .07) / 2, np.where(v > .9, 1 - (1 - v) * 10 * .07 / 2, .035 + (v - .1) / .8 * .93)), np.where((v < .01) | (v > .99), .0002, .0031)), t, np.array([0, .1, .5, .9, 1]))
        fn = face_normals(V, F); fl = (fn * V[F].mean(1)).sum() < 0; F, PR, UV = (F[:, ::-1], PR[:, ::-1], UV[:, ::-1]) if fl else (F, PR, UV); L = UV[..., 0].max(); H = 2 * hw
        def shade(tx):
            u, v = tx.uv.T; v = v - H / 2 - .0014; q = np.abs(v) / hw; aa = tx.aa; x = u - L / 2                        # x = 0: middle of the back
            edge = aa(-(np.abs(v) - hw + .0045)); line = aa(np.abs(np.abs(v) - hw + .0068) - .0011); red = edge; grn = line
            for c, sg in ((-L / 2 + .078, 1), (L / 2 - .078, 1)): w = aa(self.word((c - x) / .0165, (v + .0082) / .0165) * .0165); grn = np.maximum(grn, w)
            ch = np.abs(((np.abs(x) + np.abs(v) * .9) % .017) - .0085) - .0032; band = (np.abs(x) < .110) * (np.abs(x) > .034); red = np.maximum(red, aa(ch) * band * aa(np.abs(v) - .0125)); g = aa(self.goat(-x / .030, (v + .0145) / .030) * .030); red = np.maximum(red, aa(np.abs(x) - .027) * aa(np.abs(v) - .0148) * 0); grn = np.maximum(grn, g)
            red = red * (1 - grn); weave = np.cos(u / .0011 * 2 * math.pi) * .00006 + np.cos(v / .0016 * 2 * math.pi) * .00008; return dict(h=weave, mask=np.stack([red, grn, 0 * red], 1), rough=.82)
        out = [Part('strap', 'PAINT_Goggles', W(V), F, UV, np.minimum(np.floor(PR[..., 0].mean(1) * 3).astype(int), 2), shade=shade)]
        # outriggers: moulded links from the frame's side to the strap
        for sg in (1, -1):
            a = self.surf(np.array([[sg * .0885, .0]]), 0)[0][0]; e = pos(np.array([.040 if sg < 0 else .960]), np.array([.5]), np.array([.0052]))[0]; m = (a + e) / 2 + np.array([.010, sg * .006, 0]); C = CubicSpline([0, .5, 1], np.array([a, m, e]))(np.linspace(0, 1, 6)); hh = np.array([.0215, .0180, .0165, .0175, .0205, .0225]); w = np.array([.004, .0045, .004, .0036, .0034, .0024]); V = []
            for i in range(6):
                T = C[min(i + 1, 5)] - C[max(i - 1, 0)]; T /= np.linalg.norm(T); U = np.array([0, 0, 1.]); N = np.cross(T, U); N /= np.linalg.norm(N); N *= np.sign(N @ (C[i] * [1, 1, 0])); V += [C[i] + U * hh[i] * b + N * w[i] * c for b, c in ((-1, -.6), (-1, .5), (-.82, 1), (.82, 1), (1, .5), (1, -.6))]
            V = np.array(V); F = np.array([(i * 6 + j, i * 6 + j + 1, i * 6 + j + 7, i * 6 + j + 6) for i in range(5) for j in range(5)]); fn = face_normals(V, F); F = F if (fn * (V[F].mean(1) * [1, 1, 0])).sum() > 0 else F[:, ::-1]
            U = np.zeros((len(F), 4, 2)); U[:, 1, 0] = U[:, 2, 0] = U[:, 2, 1] = U[:, 3, 1] = .005; out.append(Part(f'outrigger{sg}', 'PAINT_Goggles', W(V), F, U, None, shade=lambda tx: dict(mask=np.tile([1., 0, 0], (len(tx.idx), 1)), rough=.45)))
        return out


def balaclava(sk, helmet, collar=None):
    """Head and neck under the helmet, black fabric. → Part skinned over chest, neck and head."""
    from rider_b_rig import BONES
    s = helmet.S.s; c = helmet.S.C + np.array(helmet.SKULL[0]) * s; ax = np.array(helmet.SKULL[1]) * s; k = 14; a = np.arange(k) * 2 * math.pi / k; rows = []; t = []
    nk, hd = sk.J['neck'], sk.J['head']; lo = nk + V3(-.012, 0, -.045)
    for q, (rx, ry) in zip((0, .30, .62, .86), ((.074, .080), (.062, .066), (.058, .060), (.060, .058))):
        p = lo + (c + V3(-.030, 0, -.085) * s - lo) * q; rows.append(p + np.stack([np.cos(a) * rx, np.sin(a) * ry, -np.cos(a) * .012 * (1 - q)], 1)); t.append(q)
    for el in (-.95, -.62, -.28, .05, .40, .75, 1.10, 1.40): rows.append(c + np.stack([np.cos(a) * math.cos(el), np.sin(a) * math.cos(el), np.full(k, math.sin(el))], 1) * ax); t.append(1.6)
    V = np.vstack(rows + [c + V3(0, 0, ax[2])]); n = len(rows); F = grid(k, n - 1, closed_u=True); T = np.array([f for q in F for f in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))] + [((n - 1) * k + i, (n - 1) * k + (i + 1) % k, n * k) for i in range(k)])
    T = T if (face_normals(V, T) * (V[T].mean(1) - c)).sum() > 0 else T[:, ::-1]
    W = np.zeros((len(V), len(BONES))); q = np.append(np.repeat(t, k), 1.6); ch = 1 - sstep(0, .5, q); h = sstep(.55, 1.05, q); W[:, BONES.index('chest')] = ch; W[:, BONES.index('head')] = h; W[:, BONES.index('neck')] = 1 - ch - h
    return Part('balaclava', 'M_Black', V, T, W=W)
