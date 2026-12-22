"""Rider generator A, part 12: gloves. One quad mesh with separate fingers, fitted to a hand SDF both open and as a fist.

Hand space (left hand): origin = wrist joint, x along the forearm towards the fingers, y towards the little finger, z = back of the hand.
"""
import math
import numpy as np
from rider_a_sdf import *
from rider_a_spec import V, nrm, rot_axis
from rider_a_mesh import Quads, QMesh, relax

GRIP = V(.0853, 0, -.0218)                                       # centre of the fist's hole (docs: grip empty), for hand size 1.04 / 1.82 m
RG = .0160                                                       # grip radius


class Hand:
    #        base joint (x, y, z)     phalanges                     radii: base, joint 1, joint 2, tip          spread
    FING = [((.0920, -.0290, .0035), (.0455, .0265, .0235), (.0118, .0106, .0099, .0082), -5.0),
            ((.0965, -.0085, .0055), (.0490, .0305, .0250), (.0120, .0108, .0101, .0084), -0.5),
            ((.0915, .0125, .0040), (.0460, .0285, .0245), (.0117, .0104, .0097, .0081), 4.0),
            ((.0820, .0320, .0000), (.0370, .0220, .0215), (.0108, .0094, .0088, .0074), 10.0)]
    THUMB_OPEN = [V(.0180, -.0230, -.0090), V(.0520, -.0480, -.0150), V(.0800, -.0620, -.0150), V(.1050, -.0690, -.0120)]
    THUMB_R = (.0165, .0132, .0118, .0094)
    YB, XW = (-.0405, -.0190, .0020, .0225, .0425), (.107, .1115, .1130, .1080, .0960)        # borders between the fingers at the knuckles, and how far forward the webs lie there

    def __init__(self, size=1.0):
        self.k = size                                                                          # everything below is in units of a size-1 hand
        G = GRIP; self.THUMB_FIST = [V(.0180, -.0230, -.0090), G + V(-.0310, -.0400, -.0070), G + V(-.0065, -.0515, -.0275), G + V(.0205, -.0490, -.0205)]

    OPEN = [(8, 12, 8), (6, 10, 8), (8, 12, 8), (12, 14, 10)]
    RELAX = [(20, 24, 14), (18, 24, 14), (22, 26, 16), (28, 28, 18)]
    FIST = [(30, 47, 36), (69, 84, 54), (71, 85, 55), (74, 82, 52)]

    def chain(self, f, ang):
        """Joint positions and directions of finger f for flexion angles (degrees)."""
        b, L, _, sp = self.FING[f]; c = math.radians(sp * max(0., 1 - ang[0] / 60)); p = [V(*b)]; D = []; a = 0.; lat = V(-math.sin(c), math.cos(c), 0)
        for l, q in zip(L, ang): a += math.radians(q); d = V(math.cos(c), math.sin(c), 0) * math.cos(a) + V(0, 0, -1) * math.sin(a); D.append(d); p.append(p[-1] + d * l)
        return p, D, lat

    def finger(self, P, f, ang, grow=0.):
        p, D, lat = self.chain(f, ang); R = self.FING[f][2]; d = np.full(len(P), 1., F32)
        for i in range(3): d = smin(d, capsule(P, p[i], p[i + 1] - (D[i] * R[3] * .9 if i == 2 else 0), R[i], R[i + 1]), .006 if i else 0)
        # knuckle pads on the back, fuller finger pads on the inside
        for i in (1, 2): b = nrm(nrm(np.cross(D[i - 1], lat)) + nrm(np.cross(D[i], lat))); d = smin(d, sphere(P, p[i] + b * R[i] * .22, R[i] * .92), .004)
        for i in range(3): b = -np.cross(D[i], lat); m = p[i] + (p[i + 1] - p[i]) * (.55 if i < 2 else .45); d = smin(d, capsule(P, m - D[i] * .006 + b * R[i] * .25, m + D[i] * .006 + b * R[i] * .25, R[i + 1] * .88), .005)
        return d - grow

    def thumb(self, P, J): 
        R = self.THUMB_R; d = capsule(P, J[0], J[1], R[0], R[1]); d = smin(d, capsule(P, J[1], J[2], R[1], R[2]), .006); u = nrm(J[3] - J[2]); return smin(d, capsule(P, J[2], J[3] - u * R[3] * .9, R[2], R[3]), .005)

    def palm(self, P):
        d = np.full(len(P), 1., F32)
        for f, (b, L, R, sp) in enumerate(self.FING): b = V(*b); d = smin(d, capsule(P, V(.004, b[1] * .56, -.001), b - V(.003, 0, .001), .0150, .0128), .014)
        d = smin(d, ellipsoid(P, V(.040, -.024, -.0110), V(.038, .0195, .0165)), .012); d = smin(d, ellipsoid(P, V(.036, .0255, -.0090), V(.040, .0150, .0150)), .012)
        w = Sweep([(-.075, 0, .000), (-.045, 0, .000), (-.018, 0, 0), (.004, 0, 0), (.020, 0, 0)], V(0, 0, 1), [(.0245, .0245, .0330, .0330, 2.1), (.0232, .0232, .0312, .0312, 2.1), (.0212, .0212, .0292, .0292, 2.1), (.0190, .0205, .0290, .0290, 2.1), (.0165, .0185, .0290, .0290, 2.1)], 30)(P)
        return smin(d, w, .014)

    def solid(self, P, ang, thumb, only=None, grip=False):
        """Whole glove, or the palm with just one digit (only = 0..3, 4 = thumb, 5 = palm alone)."""
        d = self.palm(P)
        for f in range(4):
            if only is None or only == f: d = smin(d, self.finger(P, f, ang[f]), .0075)
        if only is None or only == 4: d = smin(d, self.thumb(P, thumb), .0110)
        if grip: q = P - GRIP.astype(F32); d = smax(d, -(np.sqrt(q[:, 0] ** 2 + q[:, 2] ** 2) - RG), .0015)
        return d

    # ---- template ----------------------------------------------------------------------------------------------------------
    ROWS = (-.064, -.050, -.036, -.022, -.008, .006, .020, .034, .048, .062, .077, .091)
    TH = 5                                                       # first row of the thumb hole
    TIP = ((.0088, .86), (.0040, .6))                            # rings of a finger tip: distance from its end, relative radius
    def tip(self, d): return next((r for q, r in self.TIP[::-1] if d < q + 1e-6), 1)

    def stops(self, s0, seg, tot):
        """Where the rings of a finger lie, from the web to the tip."""
        return np.concatenate([np.linspace(s0, seg[0], 4)[1:-1], [seg[0] - .0055, seg[0], seg[0] + .0055], [seg[0] + seg[1] * .55], [seg[0] + seg[1] - .0045, seg[0] + seg[1], seg[0] + seg[1] + .0045], [tot - q for q, _ in self.TIP]])

    def template(self):
        m = Quads(); X = self.ROWS; R = len(X); ring = []; angs = np.radians(-45 + 30 * np.arange(12)); web = []
        # width of the palm: finger boundaries at the knuckles, narrowing to the wrist
        yb, xw = np.array(self.YB), np.array(self.XW)
        cols = np.concatenate([np.linspace(yb[f], yb[f + 1], 4)[:-1] for f in range(4)] + [[yb[4]]]); xweb = np.interp(cols, yb, xw)
        def section(x, last=False):
            t = np.clip((x + .01) / .085, 0, 1); w = .030 + (0) * t; s = (1 - t) * np.array([1.]) ; yy = cols * t + np.linspace(-.029, .029, 13) * (1 - t); th = .0205 * (1 - t) + .0125 * t; xx = np.full(13, x) if not last else xweb; hz = .0015 * t
            top = [V(xx[j], yy[j], hz + th * (1 - .25 * abs(j - 6) / 6)) for j in range(13)]; bot = [V(xx[j], yy[j], hz - th * (1 - .25 * abs(j - 6) / 6)) for j in range(12, -1, -1)]; e = .003 * t + .003
            return top + [V(xx[12], yy[12] + e, hz + .004), V(xx[12], yy[12] + e, hz - .004)] + bot + [V(xx[0], yy[0] - e, hz - .004), V(xx[0], yy[0] - e, hz + .004)]
        for i in range(R): ring.append([m.add(p, kind=0, i=i, j=j, dig=5) for j, p in enumerate(section(X[i]))])
        last = [m.add(p, kind=0, i=R, j=j, dig=5, web=1) for j, p in enumerate(section(.105, True))]; ring.append(last)
        for i in range(R):
            for j in range(30):
                if j >= 27 and self.TH <= i < self.TH + 3: continue
                m.quad(ring[i][j], ring[i + 1][j], ring[i + 1][(j + 1) % 30], ring[i][(j + 1) % 30], 'back' if j < 12 else 'palm')
        mids = {0: (last[28], last[29]), 4: (last[13], last[14])}                                     # (lower, upper) on the thumb side; (upper, lower) beyond the little finger
        for f in range(1, 4):
            c = 3 * f; t, b = m.v[last[c]], m.v[last[27 - c]]; up = m.add(t * .67 + b * .33 + V(.002, 0, 0), kind=0, i=R, j=c, dig=5, web=1); lo = m.add(t * .33 + b * .67 + V(.002, 0, 0), kind=0, i=R, j=c, dig=5, web=1); mids[f] = (up, lo)
        self.webs = mids; NR = (7, 8, 8, 7)
        for f in range(4):
            c = 3 * f; root = [last[c + q] for q in range(4)] + list(mids[f + 1]) + [last[27 - c - 3 + q] for q in range(4)] + (list(mids[f][::-1]) if f else list(mids[0]))
            p, D, lat = self.chain(f, self.OPEN[f]); Rr = self.FING[f][2]; seg = np.linalg.norm(np.diff(p, axis=0), axis=1); s0 = xw[f] - self.FING[f][0][0]; tot = seg.sum(); s0 = .5 * (xw[f] + xw[f + 1]) - self.FING[f][0][0]
            stops = self.stops(s0, seg, tot); prev = root
            for k, s in enumerate(stops):
                i = min(int(np.searchsorted(np.cumsum(seg), s, side='right')), 2); q = s - (np.cumsum(seg)[i - 1] if i else 0); c_ = p[i] + D[i] * q; up = np.cross(D[i], lat); r = np.interp(s, [0, seg[0], seg[0] + seg[1], tot], Rr) * self.tip(tot - s)
                cur = [m.add(c_ + (np.cos(a) * up + np.sin(a) * lat) * r, kind=1, dig=f, s=s, a=j) for j, a in enumerate(angs)]
                for j in range(12): m.quad(prev[j], cur[j], cur[(j + 1) % 12], prev[(j + 1) % 12], 'f%d' % f)
                prev = cur
            tip = p[3]; up = np.cross(D[2], lat); inner = [[m.add(tip + (up * u + lat * v) * .0028 - D[2] * .0006, kind=1, dig=f, s=tot, a=-1) for v in (-1, 1)] for u in (1, -1)]
            g = [[prev[0], prev[1], prev[2], prev[3]], [prev[11], inner[0][0], inner[0][1], prev[4]], [prev[10], inner[1][0], inner[1][1], prev[5]], [prev[9], prev[8], prev[7], prev[6]]]
            for r in range(3):
                for q in range(3): m.quad(g[r][q], g[r + 1][q], g[r + 1][q + 1], g[r][q + 1], 'f%d' % f)
        # thumb: the hole's boundary, walked so that the tube's normals point outwards
        a, b = self.TH, self.TH + 3; hole = [ring[i][0] for i in range(a, b)] + [ring[b][0], ring[b][29], ring[b][28]] + [ring[i][27] for i in range(b, a, -1)] + [ring[a][27], ring[a][28], ring[a][29]]
        J = self.THUMB_OPEN; T = np.array(J); seg = np.linalg.norm(np.diff(T, axis=0), axis=1); tot = seg.sum(); Lp = np.array([m.v[i] for i in hole]); prev = hole
        stops = [.030, .040, seg[0] - .001, seg[0] + .006, seg[0] + seg[1] * .55, seg[0] + seg[1] - .005, seg[0] + seg[1], seg[0] + seg[1] + .005, *(tot - q * 1.07 for q, _ in self.TIP)]; u0 = None
        for k, s in enumerate(stops):
            i = min(int(np.searchsorted(np.cumsum(seg), s, side='right')), 2); q = s - (np.cumsum(seg)[i - 1] if i else 0); d = nrm(T[i + 1] - T[i]); c_ = T[i] + d * q; r = np.interp(s, [0, seg[0], seg[0] + seg[1], tot], self.THUMB_R) * self.tip((tot - s) / 1.07)
            u = nrm(V(0, 0, 1) - d * d[2]); w = np.cross(d, u)
            if u0 is None: dl = Lp - Lp.mean(0); an = np.unwrap(np.arctan2(dl @ w, dl @ u)); even = an.mean() + np.sign(an[-1] - an[0]) * (np.arange(12) - 5.5) * math.pi / 6; u0 = 1
            cur = [m.add(c_ + (np.cos(x) * u + np.sin(x) * w) * r, kind=1, dig=4, s=s, a=j) for j, x in enumerate(even)]
            for j in range(12): m.quad(prev[j], cur[j], cur[(j + 1) % 12], prev[(j + 1) % 12], 'th')
            prev = cur
        d = nrm(T[3] - T[2]); cc = np.array([m.v[i] for i in prev]); inn = [T[3] - d * .0006 + (cc[q] - cc.mean(0)) * .42 for q in (0, 3, 9, 6)]; I = [m.add(p, kind=1, dig=4, s=tot, a=-1) for p in inn]
        g = [[prev[0], prev[1], prev[2], prev[3]], [prev[11], I[0], I[1], prev[4]], [prev[10], I[2], I[3], prev[5]], [prev[9], prev[8], prev[7], prev[6]]]
        for r in range(3):
            for q in range(3): m.quad(g[r][q], g[r + 1][q], g[r + 1][q + 1], g[r][q + 1], 'th')
        self.m = M = QMesh(np.array(m.v), np.array(m.q), m.tag, np.array(m.part)); self.cuffloop = np.array(ring[0]); self.ring = ring
        # orientation check on the tubes
        N0 = np.cross(M.V[M.Q[:, 2]] - M.V[M.Q[:, 0]], M.V[M.Q[:, 3]] - M.V[M.Q[:, 1]]); C = M.V[M.Q].mean(1); g_ = grad(lambda P: self.solid(P, self.OPEN, J), C, 1e-3); self.badq = int((np.einsum('ij,ij->i', N0, g_) < 0).sum())
        f = lambda P: self.solid(P, self.OPEN, J); relax(M, f, 50, None, [(self.cuffloop, True)], [(self.cuffloop, V(X[0], 0, 0), V(1, 0, 0))], w=.6, project=2, h=6e-4)
        return M

    # ---- finger rig ------------------------------------------------------------------------------------------------------------
    def rig(self, ang, thumb):
        """Rotation and origin of each segment: palm, 4 x 3 phalanges, 3 thumb bones, relative to the OPEN pose."""
        out = [(np.eye(3), V(0, 0, 0), V(0, 0, 0))]
        for f in range(4):
            p0, D0, l0 = self.chain(f, self.OPEN[f]); p1, D1, l1 = self.chain(f, ang[f])
            for i in range(3): A = np.stack([D0[i], l0, np.cross(D0[i], l0)], 1); B = np.stack([D1[i], l1, np.cross(D1[i], l1)], 1); out.append((B @ A.T, p0[i], p1[i]))
        T0, T1 = self.THUMB_OPEN, thumb; R = np.eye(3)
        for i in range(3):
            a, b = R @ nrm(T0[i + 1] - T0[i]), nrm(T1[i + 1] - T1[i]); x = np.cross(a, b); s = np.linalg.norm(x); R = (rot_axis(x, math.atan2(s, a @ b)) if s > 1e-6 else np.eye(3)) @ R; out.append((R, T0[i], T1[i]))
        return out

    def weights(self):
        m = self.m; W = np.zeros((len(m.V), 16)); dig = m.key('dig').astype(int); X = m.V
        for f in range(4):
            p, D, _ = self.chain(f, self.OPEN[f]); s = (X - p[0]) @ D[0]; own = dig == f; w1 = step(-.007, .010, s) * np.where(own | (dig == 5), 1, 0)
            near = np.exp(-((X[:, 1] - (p[0][1] + (X[:, 0] - p[0][0]) * D[0][1])) / .0085) ** 4); a = np.where(own, w1, w1 * near)
            j2 = (X - p[1]) @ nrm(D[0] + D[1]); j3 = (X - p[2]) @ nrm(D[1] + D[2]); b2 = step(-.0055, .0055, j2) * own; b3 = step(-.0045, .0045, j3) * own; k = 1 + 3 * f; W[:, k] = a * (1 - b2); W[:, k + 1] = a * b2 * (1 - b3); W[:, k + 2] = a * b2 * b3
        T = self.THUMB_OPEN; own = dig == 4; d = [nrm(T[i + 1] - T[i]) for i in range(3)]; q = np.linalg.norm(X - (T[0] + T[1]) / 2, axis=1); a = np.where(own, 1, np.where((dig == 5) & (X[:, 1] < 0) & (X[:, 2] < .012), np.exp(-(np.maximum(q - .012, 0) / .014) ** 2) * .8, 0))
        b2 = step(-.007, .007, (X - T[1]) @ nrm(d[0] + d[1])) * own; b3 = step(-.0055, .0055, (X - T[2]) @ nrm(d[1] + d[2])) * own; W[:, 13] = a * (1 - b2); W[:, 14] = a * b2 * (1 - b3); W[:, 15] = a * b2 * b3
        t = W[:, 1:].sum(1); W[t > 1] /= t[t > 1][:, None]; W[:, 0] = np.maximum(0, 1 - W[:, 1:].sum(1)); return W

    def pose(self, ang, thumb, grip=False, wrap=6):
        """Moves the template with the finger rig, then wraps it back onto the hand of that pose, digit by digit."""
        W = self.weights(); X0 = self.m.V; rig = self.rig(ang, thumb); X = np.zeros_like(X0)
        for b, (R, p0, p1) in enumerate(rig): X += W[:, b:b + 1] * ((X0 - p0) @ R.T + p1)
        dig = self.m.key('dig').astype(int); A = self.m.adjacency(); from scipy import sparse; A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; fix = np.zeros(len(X), bool); fix[self.cuffloop] = True
        for it in range(wrap + 1):
            if it: L = A @ X - X; Nn = vnormals(X, self.m.tris(X)[0]); L -= Nn * np.einsum('ij,ij->i', L, Nn)[:, None]; L[fix] = 0; X = X + .35 * L
            for _ in range(2):
                for g in range(6):
                    i = np.where(dig == g)[0]; f = lambda P: self.solid(P, ang, thumb, only=g if g < 5 else None, grip=grip); d = ev(f, X[i]); gr = grad(f, X[i], 5e-4); X[i] -= gr * np.clip(d / np.maximum((gr * gr).sum(1), .2), -.004, .004)[:, None]
        return X

    def seams(self):
        """Edges along which the glove is sewn (and its UVs are cut): back / palm panels, thumb in two halves. Also returns the loose index loops used."""
        r = self.ring; R = len(self.ROWS); a, b = self.TH, self.TH + 3; m = self.m; E = []; last = r[R]; dig, col, st = m.key('dig'), m.key('a'), m.key('s'); chain = lambda L: E.extend(zip(L[:-1], L[1:]))
        chain([r[i][13] for i in range(R + 1)]); chain([r[i][29] for i in range(0, a + 1)]); chain([r[i][29] for i in range(b, R + 1)])
        for f in range(4):
            for c, root in ((4, self.webs[f + 1][0]), (11, self.webs[f][1] if f == 0 else self.webs[f][0])):
                v = np.where((dig == f) & (col == c))[0]; chain([root] + list(v[np.argsort(st[v])]))
            v = [np.where((dig == f) & (col == c))[0] for c in (4, 11)]; t = [q[np.argmax(st[q])] for q in v]; tip = np.where((dig == f) & (col == -1))[0]                  # across the finger tip: j4 → inner → inner → j11
            chain([t[0], tip[1], tip[0], t[1]])
        hole = [r[i][0] for i in range(a, b)] + [r[b][0], r[b][29], r[b][28]] + [r[i][27] for i in range(b, a, -1)] + [r[a][27], r[a][28], r[a][29]]; E.extend(zip(hole, hole[1:] + hole[:1])); t = []
        for c in (4, 11): v = np.where((dig == 4) & (col == c))[0]; v = list(v[np.argsort(st[v])]); chain([hole[c]] + v); t.append(v[-1])
        tip = np.where((dig == 4) & (col == -1))[0]; chain([t[0], tip[1], tip[0], t[1]])
        return E
