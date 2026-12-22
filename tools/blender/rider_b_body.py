"""rider_b: the athlete under the clothes. Limbs and torso are lofts of anatomical cross-section rings, muscles are ellipsoids; all
parts are joined with smooth unions and meshed once. The body is never visible: it is the collider and the measuring stick of the
garments, so its proportions decide the silhouette.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree
from rider_b_rig import Skeleton, Build, SIDES, unit, V


def smin(a, b, k):
    """Polynomial smooth minimum: joins two signed fields with a fillet of size k."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def curve(pts, n=24):
    """Smooth path through joints (Catmull-Rom), returned with its arc parameter scaled so that joint i sits at t = i."""
    P = np.asarray(pts, float); m = len(P); out, T = [], []
    for i in range(m - 1):
        p1, p2 = P[i], P[i + 1]; p0 = P[i - 1] if i else 2 * p1 - p2; p3 = P[i + 2] if i + 2 < m else 2 * p2 - p1
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)); T.append(i + t)
    out.append(P[-1]); T.append(m - 1)
    return np.array(out), np.array(T, float)


class Ring:
    """Loft primitive: path + table of radii over (t, angle). Angle 0 = front, 90 = out (away from the body's middle)."""

    def __init__(self, path, tpath, front, out, stations, table, na=96, nt=160):
        self.P, self.t = path, tpath
        T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        fr = np.broadcast_to(np.asarray(front, float), path.shape).copy()
        fr -= T * (fr * T).sum(1, keepdims=True); fr /= np.linalg.norm(fr, axis=1, keepdims=True)
        ou = np.cross(T, fr); sg = np.sign((ou * np.asarray(out, float)).sum(1).mean()); ou *= sg
        self.T, self.F, self.O = T, fr, ou
        tab = np.asarray(table, float); k = tab.shape[1]
        ang = np.linspace(0, 2 * math.pi, k + 1)
        self.ts = np.linspace(stations[0], stations[-1], nt); self.na = na
        A = np.linspace(0, 2 * math.pi, na, endpoint=False)
        g = CubicSpline(ang, np.concatenate([tab, tab[:, :1]], 1), axis=1, bc_type='periodic')(A)
        self.R = PchipInterpolator(stations, g, axis=0)(self.ts)

    def local(self, X):
        """Closest path parameter, polar coordinates and distance beyond the ends."""
        P = self.P; n = len(P)
        if not hasattr(self, '_kd'): self._kd = cKDTree(P)
        near = self._kd.query(X)[1]
        best = np.full(len(X), 1e9); idx = np.zeros(len(X), int); fr = np.zeros(len(X)); q = np.zeros((len(X), 3))
        for o in (-1, 0):                                             # the two segments around the closest path vertex
            i = np.clip(near + o, 0, n - 2); A, S = P[i], P[i + 1] - P[i]
            u = np.clip(((X - A) * S).sum(1) / (S * S).sum(1), 0, 1); C = A + u[:, None] * S; d = ((X - C) ** 2).sum(1)
            m = d < best; best[m] = d[m]; idx[m] = i[m]; fr[m] = u[m]; q[m] = C[m]
        t = self.t[idx] + fr * (self.t[idx + 1] - self.t[idx]); f = fr[:, None]
        F = self.F[idx] + f * (self.F[idx + 1] - self.F[idx]); O = self.O[idx] + f * (self.O[idx + 1] - self.O[idx]); T = self.T[idx] + f * (self.T[idx + 1] - self.T[idx])
        d = X - q
        return t, (d * F).sum(1), (d * O).sum(1), (d * T).sum(1)

    def radius(self, t, a):
        u = np.clip((t - self.ts[0]) / (self.ts[-1] - self.ts[0]), 0, 1) * (len(self.ts) - 1); i = np.minimum(u.astype(int), len(self.ts) - 2); f = u - i
        v = (a / (2 * math.pi) % 1.0) * self.na; j = v.astype(int) % self.na; g = v - np.floor(v); j1 = (j + 1) % self.na
        R = self.R
        return (R[i, j] * (1 - g) + R[i, j1] * g) * (1 - f) + (R[i + 1, j] * (1 - g) + R[i + 1, j1] * g) * f

    def __call__(self, X):
        t, x, y, z = self.local(X); rho = np.sqrt(x * x + y * y); r = self.radius(t, np.arctan2(y, x))
        return np.sqrt(rho * rho + z * z) - r

    def surface(self, t, a, off=0.0):
        """Point on the loft at path parameter t and angle a (arrays), pushed out by off."""
        t = np.asarray(t, float); i = np.clip(np.searchsorted(self.t, t, side='right') - 1, 0, len(self.t) - 2); f = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        lerp = lambda A: A[i] + f[..., None] * (A[i + 1] - A[i])
        r = self.radius(t.ravel(), np.broadcast_to(a, t.shape).ravel()).reshape(t.shape) + off
        return lerp(self.P) + r[..., None] * (np.cos(a)[..., None] * lerp(self.F) + np.sin(a)[..., None] * lerp(self.O))


def ellipsoid(c, r, axes=None):
    c, r = np.asarray(c, float), np.asarray(r, float); A = np.eye(3) if axes is None else np.stack([unit(a) for a in axes], 1)
    def f(X):
        q = (X - c) @ A; k0 = np.linalg.norm(q / r, axis=1); k1 = np.linalg.norm(q / (r * r), axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)
    return f


def capsule(a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L = d @ d
    def f(X):
        u = np.clip((X - a) @ d / L, 0, 1); return np.linalg.norm(X - a - u[:, None] * d, axis=1) - (ra + (rb - ra) * u)
    return f


def torso_rows(b: Build):
    """(height relative to the hip joints, half width, front depth, back depth, exponent) of the trunk."""
    k = b.torso / 0.525; f = b.fat; c, w, h = b.chest_k, b.waist_k, b.hip_k
    return [(-0.120, 0.090 * h, 0.075, 0.070, 2.2), (-0.060, 0.146 * h, 0.098 + 0.02 * f, 0.108, 2.3), (0.000, 0.163 * h, 0.106 + 0.04 * f, 0.112, 2.3), (0.060, 0.160 * h, 0.108 + 0.07 * f, 0.104, 2.3),
            (0.125 * k, 0.152 * h + 0.03 * f, 0.104 + 0.10 * f, 0.094 + 0.02 * f, 2.35), (0.190 * k, 0.148 * w + 0.035 * f, 0.102 + 0.105 * f, 0.092 + 0.02 * f, 2.35), (0.255 * k, 0.153 * w + 0.03 * f, 0.109 + 0.08 * f, 0.102 + 0.02 * f, 2.35),
            (0.320 * k, 0.164 * c + 0.02 * f, 0.118 + 0.04 * f, 0.116 + 0.015 * f, 2.35), (0.380 * k, 0.172 * c + 0.015 * f, 0.123 * c + 0.03 * f, 0.126 * c, 2.4), (0.435 * k, 0.168 * c + 0.01 * f, 0.113 * c + 0.02 * f, 0.129 * c, 2.4),
            (0.480 * k, 0.142 * c, 0.088 * c, 0.117 * c, 2.3), (0.515 * k, 0.108, 0.064, 0.094, 2.2), (0.550 * k, 0.070, 0.056, 0.070, 2.0)]


ANG8 = np.radians([0, 45, 90, 135, 180, 225, 270, 315])


class Body:
    def __init__(self, sk: Skeleton, pads=True):
        self.sk, b, J = sk, sk.build, sk.J; self.b = b
        H = J['hips'][2]; k = b.torso / 0.525; mu, fat = b.muscle, b.fat
        # --- trunk
        rows = torso_rows(b); z = np.linspace(rows[0][0], rows[-1][0], 60)
        a = np.linspace(0, 2 * math.pi, 48, endpoint=False); tab = []
        for (_, w, f, bk, p) in rows:
            d = np.where(np.cos(a) > 0, f, bk); r = (np.abs(np.cos(a)) ** p / d ** p + np.abs(np.sin(a)) ** p / w ** p) ** (-1 / p); tab.append(r)
        zs = [r[0] for r in rows]
        # the spine leans: S-curve offsets of the section centres
        xc = CubicSpline([-0.12, 0.0, 0.10 * k, 0.20 * k, 0.33 * k, 0.45 * k, 0.55 * k], [0.0, -0.002, 0.006, 0.008, 0.000, -0.008, 0.000])(z)
        path = np.stack([J['hips'][0] + 0.004 + xc, 0 * z, H + z], 1)
        self.trunk = Ring(path, z, (1, 0, 0), (0, 1, 0), zs, np.array(tab), na=96)
        parts = [(self.trunk, 0.0)]
        N = J['neck']; hd = J['head']
        parts.append((capsule(N + V(-0.004, 0, -0.02), hd + V(-0.002, 0, 0.03), 0.063 + 0.012 * fat, 0.058 + 0.012 * fat), 0.035))
        for s, y in SIDES:
            A = lambda p, q=(1, 1, 1): np.array([p[0], p[1] * y, p[2]], float)
            sh = J['upperArm' + s]
            parts += [(ellipsoid(A((0.066, 0.076 * b.chest_k, N[2] - 0.140 * k)), np.array([0.052, 0.080, 0.058]) * (0.7 + 0.3 * mu), [A((1, 0.25, -0.1)), A((-0.25, 1, 0.12)), (0.1, 0, 1)]), 0.045),      # pectorals
                      (ellipsoid(A((-0.052, 0.122 * b.chest_k, N[2] - 0.190 * k)), np.array([0.066, 0.052, 0.130]) * (0.75 + 0.25 * mu)), 0.07),                                                               # latissimus
                      (ellipsoid(A((-0.088, 0.082, N[2] - 0.105 * k)), (0.040, 0.078, 0.090)), 0.07),                                                                                                       # shoulder blade
                      (capsule(N + A((-0.012, 0.030, 0.045)), sh + A((-0.012, -0.030, 0.040)), 0.036 * (0.6 + 0.4 * mu), 0.028), 0.040),                                                                       # trapezius
                      (ellipsoid(A((-0.054, 0.075 * b.hip_k, H - 0.042)), np.array([0.071, 0.075, 0.089]) * b.hip_k * (1 + 0.1 * fat)), 0.055)]                                                              # gluteus
            if b.bust: parts.append((ellipsoid(A((0.085, 0.070, N[2] - 0.170 * k)), np.array([0.062, 0.062, 0.060]) * (0.6 + 0.4 * b.bust)), 0.03))
            # --- arm: angle 0 = biceps / forearm pit side (front), 90 = outside
            el, wr = J['foreArm' + s], J['hand' + s]; d = unit(el - sh); pole = unit(el - (sh + wr) / 2)     # elbow points along `pole`
            pa, ta = curve([sh, el, wr], 24)
            q = lambda *r: np.array(r) * (0.82 + 0.18 * mu + 0.08 * fat)
            arm = [q(.050, .052, .056, .056, .052, .048, .046, .048), q(.054, .058, .062, .060, .054, .048, .046, .050), q(.053, .056, .057, .054, .053, .047, .045, .049), q(.052, .050, .048, .050, .052, .047, .044, .049),
                   q(.045, .043, .042, .045, .048, .044, .041, .043), q(.040, .041, .043, .044, .044, .043, .042, .041), q(.043, .046, .047, .042, .038, .040, .044, .044), q(.041, .044, .044, .039, .036, .038, .042, .042),
                   q(.033, .034, .034, .032, .031, .032, .034, .033), q(.026, .028, .030, .028, .025, .027, .029, .027), q(.024, .027, .030, .027, .023, .026, .029, .026)]
            armr = Ring(pa, ta, -pole, A((0, 1, 0.6)), [0, .18, .36, .55, .8, 1.0, 1.22, 1.40, 1.66, 1.90, 2.0], arm)
            parts.append((armr, 0.040)); setattr(self, 'arm' + s, armr)
            parts.append((ellipsoid(sh + A((0.002, 0.012, -0.002)), np.array([0.058, 0.055, 0.066]) * (0.80 + 0.20 * mu), [d, np.cross(d, (1, 0, 0)), (1, 0, 0)]), 0.035))             # deltoid
            # --- leg: angle 0 = front (shin, quads), 90 = outside
            hp, kn, an = J['thigh' + s], J['shin' + s], J['foot' + s]; pl, tl = curve([hp, kn, an], 28)
            q = lambda *r: np.array(r) * (0.86 + 0.14 * mu + 0.10 * fat)
            leg = [q(.088, .090, .086, .090, .092, .080, .070, .080), q(.093, .096, .094, .094, .094, .084, .078, .086), q(.093, .094, .090, .088, .088, .080, .076, .085), q(.089, .087, .082, .080, .081, .076, .073, .082),
                   q(.077, .074, .070, .069, .070, .068, .068, .075), q(.064, .062, .058, .059, .060, .059, .060, .066), q(.061, .058, .054, .056, .057, .056, .055, .059), q(.055, .054, .053, .059, .064, .060, .055, .054),
                   q(.053, .053, .055, .063, .068, .064, .056, .052), q(.049, .049, .051, .057, .062, .058, .051, .048), q(.041, .041, .042, .044, .047, .045, .042, .041), q(.035, .034, .034, .037, .041, .038, .035, .035), q(.035, .034, .035, .038, .042, .038, .035, .035)]
            legr = Ring(pl, tl, (1, 0, 0), A((0, 1, 0)), [0, .16, .34, .52, .74, .92, 1.02, 1.18, 1.34, 1.52, 1.72, 1.90, 2.0], leg)
            parts.append((legr, 0.045)); setattr(self, 'leg' + s, legr)
            if pads:
                sh_d = unit(an - kn); th_d = unit(kn - hp); fw = unit(V(1, 0, 0) - sh_d * sh_d[0]); fw2 = unit(V(1, 0, 0) - th_d * th_d[0]); side = np.cross(sh_d, fw)
                parts.append((ellipsoid(kn + fw * 0.030 + sh_d * 0.010, (0.048, 0.057, 0.070), [fw, side, sh_d]), 0.007))                                                                       # knee cap of the pad
                parts.append((ellipsoid(kn + fw * 0.016 + sh_d * 0.105, (0.045, 0.049, 0.096), [fw, side, sh_d]), 0.012))                                                                       # shin part of the pad
        if pads:                                                                                    # back protector: a slightly curved board along the spine
            t0, t1 = 0.045 * k, 0.455 * k; bd = PchipInterpolator(zs, [r[3] for r in rows])
            def board(X):
                t, x, y, _ = self.trunk.local(X); u = np.clip((t - t0) / (t1 - t0), 0, 1); w = 0.066 + 0.026 * u; out = -(bd(np.clip(t, zs[0], zs[-1])) + 0.0125 - 0.9 * y * y)
                seg = 0.0035 * np.exp(-(((u * 5.0) % 1.0 - 0.5) / 0.07) ** 2)                      # joints between the plates
                return np.maximum(np.maximum(np.maximum(out + seg - x, x + 0.03), np.abs(y) - w), np.maximum(t0 - t, t - t1))
            parts.append((board, 0.006))
        self.parts = parts

    def field(self, X):
        """Signed field of the whole body (negative inside)."""
        X = np.asarray(X, float); out = None
        for f, k in self.parts:
            v = f(X); out = v if out is None else smin(out, v, k)
        return out

    def mesh(self, h=0.0065):
        """Marching cubes over the smooth union. → vertices, triangles (outward)."""
        from skimage import measure
        J = np.array(list(self.sk.J.values()) + list(self.sk.E.values())); lo, hi = J.min(0) - 0.16, J.max(0) + 0.12
        lo[2] = 0.06
        ax = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]; n = [len(a) for a in ax]
        G = np.full(n, 0.2)
        # evaluate block by block, skipping blocks far away from the surface
        B = 16
        for i in range(0, n[0], B):
            for j in range(0, n[1], B):
                for l in range(0, n[2], B):
                    sx, sy, sz = ax[0][i:i + B], ax[1][j:j + B], ax[2][l:l + B]
                    c = np.array([[sx.mean(), sy.mean(), sz.mean()]]); rad = 0.5 * math.sqrt(3) * B * h
                    v = self.field(c)[0]
                    if abs(v) > rad * 1.6 + 0.03: G[i:i + B, j:j + B, l:l + B] = v; continue
                    X = np.stack(np.meshgrid(sx, sy, sz, indexing='ij'), -1).reshape(-1, 3)
                    G[i:i + B, j:j + B, l:l + B] = self.field(X).reshape(len(sx), len(sy), len(sz))
        v, f, _, _ = measure.marching_cubes(G, 0.0, spacing=(h, h, h))
        v = v + lo
        e = v[f]; vol = (np.cross(e[:, 0], e[:, 1]) * e[:, 2]).sum() / 6
        return v, (f if vol > 0 else f[:, ::-1]).copy()


# ---- skin weights ------------------------------------------------------------------------------------------------

def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


from rider_b_rig import BONES, PARENT, mat_to_quat
BI = {n: i for i, n in enumerate(BONES)}


def body_weights(sk: Skeleton, P, arm_mask=None, leg_soft=1.0, hem=None):
    """Smooth analytic skin weights for points on or near the body in the rest pose. → (n, bones), rows sum to 1.
    arm_mask: per side 'R'/'L' an array in 0..1 telling which points may follow the arm at all (garments know their sleeves; for
    the bare body it is derived from the distance to the arm axis)."""
    J, b = sk.J, sk.build; P = np.asarray(P, float); n = len(P); W = np.zeros((n, len(BONES)))
    x, y, z = P.T; H = J['thighR'][2]; k = b.torso / 0.525
    zt = z + 0.25 * (x - 0.0) * sstep(J['chest'][2], J['neck'][2], z)          # the neck base plane slopes down to the front
    S1 = sstep(J['spine1'][2] - 0.065, J['spine1'][2] + 0.060, z); S2 = sstep(J['spine2'][2] - 0.065, J['spine2'][2] + 0.065, z); S3 = sstep(J['chest'][2] - 0.075, J['chest'][2] + 0.075, z)
    N1 = sstep(J['neck'][2] - 0.030, J['neck'][2] + 0.050, zt); N2 = sstep(J['head'][2] - 0.030, J['head'][2] + 0.035, z - 0.3 * (x - J['head'][0]))
    trunk = {'hips': 1 - S1, 'spine1': S1 - S1 * S2, 'spine2': S1 * S2 - S1 * S2 * S3, 'chest': S1 * S2 * S3 * (1 - N1), 'neck': S1 * S2 * S3 * N1 * (1 - N2), 'head': S1 * S2 * S3 * N1 * N2}
    left = np.ones(n)                                                              # what remains for the trunk
    for s, sg in SIDES:
        ys = y * sg; q = P * [1, sg, 1]; m = lambda p: np.asarray(p) * [1, sg, 1]
        sh, el, wr = m(J['upperArm' + s]), m(J['foreArm' + s]), m(J['hand' + s]); du, df = unit(el - sh), unit(wr - el)
        # distance to the arm axis (two segments)
        def seg(a, c):
            d = c - a; u = np.clip(((q - a) @ d) / (d @ d), 0, 1); return np.linalg.norm(q - a - u[:, None] * d, axis=1)
        da = np.minimum(seg(sh, el), seg(el, wr))
        nrm = unit(du * 0.55 + np.array([0, 0.85, 0])); r = q - sh; u = r @ nrm; top = sstep(-0.05, 0.05, r @ unit(np.array([0, 0.45, 0.9])))
        c, h = 0.004 + 0.014 * top, 0.045 + 0.030 * top
        A = sstep(c - h, c + h, u)
        gate = (1 - sstep(0.080, 0.125, da)) if arm_mask is None else arm_mask[s]
        A = A * gate
        ub = (q - el) @ unit(du + df); F = sstep(-0.060, 0.060, ub); G = sstep(-0.018, 0.022, (q - wr) @ df)
        W[:, BI['upperArm' + s]] = A * (1 - F); W[:, BI['foreArm' + s]] = A * F * (1 - G); W[:, BI['hand' + s]] = A * F * G
        clav = sstep(0.035, 0.125, ys) * sstep(J['neck'][2] - 0.170, J['neck'][2] - 0.060, z) * 0.85
        W[:, BI['clav' + s]] = (1 - A) * clav; left -= A + (1 - A) * clav
        # legs
        hp, kn, an = m(J['thigh' + s]), m(J['shin' + s]), m(J['foot' + s]); dt, ds = unit(kn - hp), unit(an - kn)
        rx, ry, rz = (q - hp).T; ang = np.arctan2(ry + 0.02, rx)                    # 0 front, +90 outside, 180 back
        fr = np.clip(np.cos(ang), 0, 1) ** 1.0; bk = np.clip(-np.cos(ang), 0, 1) ** 1.0; sd = 1 - fr - bk
        ctr = fr * (-0.030 + np.clip(ry, -0.10, 0.07) * 0.75) + bk * -0.040 + sd * -0.012
        hw = (fr * 0.062 + bk * 0.115 + sd * 0.085) * leg_soft
        T = 1 - sstep(ctr - hw, ctr + hw, rz)
        side = sstep(-0.035, 0.035, ys); core = np.exp(-(ys / 0.045) ** 2) * sstep(-0.24, -0.13, rz)            # the crotch stays with the pelvis
        T = T * side * (1 - 0.55 * core)
        K = sstep(-0.072, 0.072, (q - kn) @ unit(dt + ds)); fo = sstep(-0.010, 0.040, -(q - an)[:, 2] + 0.0)
        W[:, BI['thigh' + s]] = T * (1 - K); W[:, BI['shin' + s]] = T * K * (1 - fo); W[:, BI['foot' + s]] = T * K * fo
        left -= T
    left = np.clip(left, 0, 1)
    for nme, w in trunk.items(): W[:, BI[nme]] = w * left
    W = np.maximum(W, 0)
    return W / np.maximum(W.sum(1, keepdims=True), 1e-9)


def smooth_weights(W, F, it=4, lam=0.5, fixed=None):
    """Laplacian smoothing of the weights over a mesh."""
    from scipy.sparse import coo_matrix, diags
    F = np.asarray(F); e = np.concatenate([F[:, [i, (i + 1) % F.shape[1]]] for i in range(F.shape[1])]); n = len(W)
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); A.data[:] = 1
    D = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)); M = D @ A
    for _ in range(it):
        N = (1 - lam) * W + lam * (M @ W)
        W = N if fixed is None else np.where(fixed[:, None], W, N)
    return W


def top4(W):
    """Keeps the four strongest influences per vertex."""
    W = W.copy(); idx = np.argsort(-W, axis=1)[:, 4:]; np.put_along_axis(W, idx, 0, 1); W[W < 0.004] = 0
    return W / W.sum(1, keepdims=True)


def lbs(P, W, M):
    """Linear blend skinning with rest→posed matrices M = {bone: 4×4}."""
    A = np.stack([M[n] for n in BONES]); B = np.einsum('vb,bij->vij', W, A)
    return np.einsum('vij,vj->vi', B[:, :3, :3], P) + B[:, :3, 3]


def lbs_inverse(P, W, M):
    A = np.stack([M[n] for n in BONES]); B = np.einsum('vb,bij->vij', W, A)
    return np.linalg.solve(B[:, :3, :3], (P - B[:, :3, 3])[..., None])[..., 0], B


def dqs(P, W, M):
    """Dual-quaternion skinning (keeps volume at strongly bent joints): used for the collider."""
    Q = np.stack([mat_to_quat(M[n][:3, :3]) for n in BONES]); T = np.stack([M[n][:3, 3] for n in BONES])
    ref = Q[0]; Q = Q * np.sign((Q @ ref) + 1e-12)[:, None]
    # make signs consistent along the hierarchy
    for n in BONES:
        p = PARENT.get(n)
        if p and Q[BI[n]] @ Q[BI[p]] < 0: Q[BI[n]] *= -1
    w0, x0, y0, z0 = Q.T; tx, ty, tz = T.T
    D = 0.5 * np.stack([-tx * x0 - ty * y0 - tz * z0, tx * w0 + ty * z0 - tz * y0, -tx * z0 + ty * w0 + tz * x0, tx * y0 - ty * x0 + tz * w0], 1)
    q, d = W @ Q, W @ D; L = np.linalg.norm(q, axis=1, keepdims=True); q, d = q / L, d / L
    w, v = q[:, :1], q[:, 1:]; dw, dv = d[:, :1], d[:, 1:]
    t = 2 * (w * dv - dw * v + np.cross(v, dv))
    return P + 2 * np.cross(v, np.cross(v, P) + w * P) + t
