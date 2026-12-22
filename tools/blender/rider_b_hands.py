"""rider_b: race gloves. The hand is sculpted as a smooth signed distance field (phalanges, metacarpals, thumb, pads) closed round a
32 mm grip with the index finger on the brake lever; the game mesh is a decimated iso-surface, the texture gets the field's exact normals.
Coordinates: hand frame (x towards the knuckles, y out of the back of the hand, z towards the little finger), origin at the wrist joint."""
import math
import numpy as np
from skimage.measure import marching_cubes
from scipy.sparse import coo_matrix
from rider_b_mesh import *
from rider_b_body import sstep
from rider_b_bake import Part, goat_stamp, text_stamp
from rider_b_rig import BONES, GRIP_AT

R_BAR = 0.0163


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k / 4


def cone(P, a, b, ra, rb, ba=None):
    """Round cone; also returns the position along it (0…1, clamped)."""
    ab = b - a; L2 = ab @ ab; t = np.clip(((P - a) @ ab) / L2, 0, 1); q = P - a - t[:, None] * ab
    return np.sqrt((q * q).sum(1)) - (ra + (rb - ra) * t), t


def ell(P, c, r, R=None):
    q = P - np.asarray(c); q = q @ R if R is not None else q; k0 = np.linalg.norm(q / r, axis=1); k1 = np.linalg.norm(q / np.square(r), axis=1); return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def polar(r, deg): return np.array([GRIP_AT[0] + r * math.cos(math.radians(deg)), GRIP_AT[1] + r * math.sin(math.radians(deg))])


class Hand:
    """Right hand of the game's standard rider; `scale` for other sizes."""

    def __init__(self, bare=False):
        P3 = lambda p, z: np.array([p[0], p[1], z]); J = {}
        # joints: knuckle, middle joint, end joint, tip (z positive = outboard, little finger)
        J['index'] = [np.array([.0885, .0125, -.0310]), np.array([.1335, .0125, -.0325]), np.array([.1540, -.0085, -.0330]), np.array([.1515, -.0290, -.0330])]
        J['middle'] = [P3(polar(.0355, 76), -.0098), P3(polar(.0350, -7), -.0102), P3(polar(.0332, -64), -.0098), P3(polar(.0325, -112), -.0090)]
        J['ring'] = [P3(polar(.0350, 84), .0112), P3(polar(.0345, 1), .0114), P3(polar(.0330, -58), .0110), P3(polar(.0322, -106), .0104)]
        J['little'] = [P3(polar(.0338, 96), .0310), P3(polar(.0330, 20), .0318), P3(polar(.0318, -34), .0310), P3(polar(.0312, -82), .0300)]
        J['thumb'] = [np.array([.0200, -.0120, -.0270]), np.array([.0530, -.0330, -.0420]), np.array([.0850, -.0470, -.0405]), np.array([.1090, -.0400, -.0330])]
        self.J = J; self.names = ['index', 'middle', 'ring', 'little', 'thumb']
        self.R = {'index': (.0116, .0108, .0098, .0086), 'middle': (.0118, .0110, .0100, .0088), 'ring': (.0114, .0106, .0097, .0085), 'little': (.0104, .0094, .0087, .0077), 'thumb': (.0160, .0136, .0122, .0104)}
        self.carp = {'index': (.004, .000, -.0125), 'middle': (.002, .002, -.0040), 'ring': (.002, .001, .0060), 'little': (.004, -.002, .0140)}
        self.goat = goat_stamp()

    # ---- field ----
    def finger(self, P, n):
        """Distance to a finger, running parameter 0…3 along its joints."""
        J, r = self.J[n], self.R[n]; d, t = None, None
        for i in range(3):
            c, s = cone(P, J[i], J[i + 1], r[i], r[i + 1]); d, t = (c, s) if i == 0 else (smin(d, c, .005), np.where(c < d, s + i, t))
        return d, t

    def dorsal(self, n, i):
        """Outward (nail side) direction of a phalanx."""
        J = self.J[n]; d = J[i + 1] - J[i]; d = d / np.linalg.norm(d); c = np.array([GRIP_AT[0], GRIP_AT[1], 0]) if n != 'index' else np.array([.112, -.030, 0]); m = (J[i] + J[i + 1]) / 2; o = (m - c) * [1, 1, 0]; o -= d * (o @ d); return o / np.linalg.norm(o)

    def field(self, P, detail=True, info=False):
        fd, ft = {}, {}
        for n in self.names: fd[n], ft[n] = self.finger(P, n)
        # palm: metacarpals, thumb root, heel pads
        pal = None
        for n in self.names[:4]:
            c, _ = cone(P, np.array(self.carp[n]), self.J[n][0] - np.array([.004, .0010, 0]), .0170, self.R[n][0] * 1.10); pal = c if pal is None else smin(pal, c, .010)
        pal = smin(pal, ell(P, (.034, -.0130, -.0230), (.0300, .0150, .0150)), .012); pal = smin(pal, ell(P, (.034, -.0110, .0190), (.0300, .0135, .0150)), .012)
        # wrist and cuff
        q = P * [1, 1 / .78, 1]; rr = np.sqrt(q[:, 1] ** 2 + q[:, 2] ** 2); cuffr = np.interp(P[:, 0], [-.060, -.030, .000, .020], [.0350, .0338, .0315, .0320]); wr = np.maximum((rr - cuffr) * .85, P[:, 0] - .016); body = smin(pal, wr, .014)
        th = fd['thumb']; body = smin(body, th, np.interp(ft['thumb'], [0, .8, 1.3], [.018, .010, .003]))
        # fingers melt into the knuckles, stay separate further out
        out = body; part = np.zeros(len(P), int); best = body.copy(); part[th <= body + .0012] = 5
        for k, n in enumerate(self.names[:4]):
            m = fd[n] < best; part[m] = k + 1; best = np.minimum(best, fd[n]); out = smin(out, fd[n], np.interp(ft[n], [0, .35, .8], [.0100, .0055, .0014]))
        part[(part == 0) & (P[:, 0] < -.002)] = 6
        # the bar's hole
        bar = R_BAR - np.hypot(P[:, 0] - GRIP_AT[0], P[:, 1] - GRIP_AT[1]); out = -smin(-out, -bar, .0022)
        if not (detail or info): return out
        lay = self.layout(P, out, part, ft); h = lay['h'] if detail else 0
        return (out - h, part, ft, lay) if info else out - h

    # ---- sewn and moulded details: height over the plain surface ----
    def layout(self, P, d, part, ft):
        x, y, z = P.T; h = np.zeros(len(P)); st = lambda s, w: 1 - sstep(-w, w, s); L = {}
        back = np.ones(len(P)) * 9.0; L['pad'] = np.zeros(len(P)); L['rib'] = np.zeros(len(P)); L['seam'] = np.full(len(P), 9.0); side = np.full(len(P), 9.0)
        kx = np.interp(z, [-.040, -.031, -.010, .011, .031, .040], [.080, .0850, .0865, .0830, .0750, .069])                  # knuckle line
        # back panel (between cuff and knuckles)
        up = (part == 0) | (part == 5) | (part == 6); mid = np.interp(x, [-.02, .02, .08], [.0235, .0285, .0400]); bp = np.maximum(np.maximum(np.abs(z) - mid, .008 - x), x - (kx - .0145)); bp = np.where(y > -.002, bp, 9.0); L['back'] = np.where(up, bp, 9.0)
        for k, n in enumerate(self.names):
            on = part == k + 1; t = ft[n]; i = np.clip(t.astype(int), 0, 2)
            if not on.any(): continue
            J = np.array(self.J[n]); DV = np.array([self.dorsal(n, j) for j in range(3)]); a = J[i]; ab = J[i + 1] - a; ax = ab / np.linalg.norm(ab, axis=1, keepdims=True); q = P - a; q = q - ax * (q * ax).sum(1, keepdims=True); w = np.clip(t % 1, 0, 1); w = np.where(t >= 3, 1.0, w)
            jt = sstep(.65, 1.0, w)[:, None] * (i < 2)[:, None] * .5; jb = (1 - sstep(0, .35, w))[:, None] * (i > 0)[:, None] * .5; dv = DV[i] * (1 - jt - jb) + DV[np.minimum(i + 1, 2)] * jt + DV[np.maximum(i - 1, 0)] * jb; dv -= ax * (dv * ax).sum(1, keepdims=True); dv /= np.linalg.norm(dv, axis=1, keepdims=True)
            sv = np.cross(ax, dv); rad = np.interp(t, [0, 1, 2, 3], self.R[n]); lat = (q * sv).sum(1); ang = np.arctan2(np.abs(lat), (q * dv).sum(1)); s_ = ang * rad; side = np.where(on, s_, side)
            seg = np.linalg.norm(np.diff(J, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]; u = cum[i] + w * seg[i]
            # moulded finger guards: first phalanx long, second short, with grooves across
            if n != 'thumb':
                c1 = np.maximum(np.abs(s_) - .0066, np.abs(u - .55 * cum[1]) - .28 * cum[1]); c2 = np.maximum(np.abs(s_) - .0058, np.abs(u - (cum[1] + .52 * seg[1])) - .27 * seg[1]); g = np.minimum(c1, c2)
            else: g = np.maximum(np.abs(s_) - .0062, np.abs(u - (cum[1] + .50 * seg[1])) - .30 * seg[1])
            pad = st(g, .0011) * on; h += .0016 * pad; L['pad'] = np.maximum(L['pad'], pad); gr = np.exp(-(((u / .0062) % 1 - .5) * .0062 / .0007) ** 2) * pad; h -= .0008 * gr
            # seams along the finger sides, stitched
            sm = np.abs(s_ - rad * 1.32); L['seam'] = np.where(on & (t > .25), sm, L['seam'])
            # creases on the inside of the joints, wrinkles outside
            for j in (1, 2):
                q2 = (u - cum[j]); inn = np.clip((ang - 1.7) / .5, 0, 1); h -= on * inn * .0010 * np.exp(-(q2 / .0016) ** 2)
                ou = np.clip((1.3 - ang) / .5, 0, 1) * np.exp(-(q2 / .0062) ** 2); h += on * ou * .0005 * np.cos(q2 / .0030 * 2 * math.pi)
        L['side'] = side
        # knuckle guard: one moulded bar with a scoop between the knuckles
        kb = np.maximum(np.abs(x - kx + .0012) - .0088, np.abs(z + .0005) - .0405) + np.where(y > .000, 0, .02); kb = np.where((part == 5) | (part == 6), 9.0, kb); kp = st(kb, .0013); h += .0021 * kp; L['kn'] = kb
        for zz in (-.0205, .0005, .0210): h -= .0016 * kp * np.exp(-((z - zz) / .0016) ** 2)
        h -= .0009 * kp * (np.exp(-((x - kx - .0020) / .0009) ** 2) + np.exp(-((x - kx + .0040) / .0009) ** 2))
        # panel seam round the back, cuff hem and closure tab
        h -= .0007 * np.exp(-(L['back'] / .0009) ** 2); L['hem'] = x + .0135; h += .0008 * st(L['hem'], .0008) * (part != 5); h -= .0006 * np.exp(-((x + .0020) / .0009) ** 2) * (part != 5) * (y > -.6)
        tab = np.maximum(np.abs(x + .0060) - .0085, np.abs(np.arctan2(z + .004, y)) * .028 - .0190); L['tab'] = np.where(part != 5, tab, 9.0); h += .0012 * st(L['tab'], .0008)
        # palm padding ribs
        pp = np.maximum(np.maximum(np.abs(x - .036) - .017, np.abs(np.abs(z) - .017) - .010), y + .010); L['heel'] = np.where(up, pp, 9.0); h += .0010 * st(L['heel'], .0010)
        L['h'] = h; return L

    def normals(self, P, e=.00035, detail=True):
        k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], float); n = sum(o * self.field(P + o * e, detail)[:, None] for o in k); return n / np.linalg.norm(n, axis=1, keepdims=True)

    # ---- game mesh ----
    def mesh(self, tris=2150, h=.0012):
        lo, hi = np.array([-.052, -.075, -.062]), np.array([.172, .040, .056]); n = np.ceil((hi - lo) / h).astype(int); ax = [lo[i] + np.arange(n[i]) * h for i in range(3)]; G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
        D = self.field(G, False); m = np.abs(D) < .005; D[m] = self.field(G[m]); V, F, _, _ = marching_cubes(D.reshape(n), 0); V = V * h + lo
        lab = islands(F, []); F = F[lab == np.bincount(lab).argmax()]; V, F = compact(V, F)
        keep = V[F][:, :, 0].min(1) > -.0438; V, F = compact(V, F[keep]); V, F = decimate(V, F, tris); F = F if (face_normals(V, F) * self.normals(V, detail=False)[F[:, 0]]).sum() > 0 else F[:, ::-1]
        # back onto the surface
        for _ in range(3): V = V - self.normals(V) * np.clip(self.field(V), -.001, .001)[:, None]
        return V, F

    def label(self, V, F):
        """Panels for the UV cut: finger or palm, upper or lower side."""
        c = V[F].mean(1); _, part, ft, L = self.field(c, info=True); n = face_normals(V, F); n /= np.linalg.norm(n, axis=1, keepdims=True); low = np.zeros(len(F), int)
        for k, nm in enumerate(self.names): rad = np.interp(ft[nm], [0, 1, 2, 3], self.R[nm]); low = np.where(part == k + 1, L['side'] > rad * 1.60, low)
        pl = (part == 0) | (part == 6); low = np.where(pl, n[:, 1] < -.10, low); lab = part * 2 + low; lab[part == 6] = low[part == 6]                # the cuff belongs to the hand's back / palm
        E, FE, cnt = edges_of(F); nb = [[] for _ in F]; own = [[] for _ in E]
        for f, es in enumerate(FE):
            for e in es: own[e].append(f)
        for o in own:
            if len(o) == 2: nb[o[0]].append(o[1]); nb[o[1]].append(o[0])
        for _ in range(6):
            new = lab.copy()
            for f in range(len(F)):
                q = [lab[g] for g in nb[f]]
                if len(q) >= 2 and q.count(lab[f]) == 0 or (len(q) == 3 and len(set(q)) == 1): new[f] = max(set(q), key=q.count)
                elif len(q) == 3 and q.count(lab[f]) == 1:
                    o = [v for v in q if v != lab[f]]
                    if o[0] == o[1]: new[f] = o[0]
            lab = new
        for _ in range(4):                                                                   # crumbs go to the neighbour they share most edges with
            isl = islands(F, [tuple(E[i]) for i, o in enumerate(own) if len(o) == 2 and lab[o[0]] != lab[o[1]]]); cnt_ = np.bincount(isl); small = [i for i in range(len(cnt_)) if cnt_[i] < 14]
            if not small: break
            for i in small:
                fs = np.nonzero(isl == i)[0]; q = [lab[g] for f in fs for g in nb[f] if isl[g] != i]
                if q: lab[fs] = max(set(q), key=q.count)
        return lab, isl, [tuple(E[i]) for i, o in enumerate(own) if len(o) == 2 and lab[o[0]] != lab[o[1]]]

    # ---- open hand (morph target) ----
    OPEN = {'index': (-4, -10, -15), 'middle': (-7, -15, -22), 'ring': (-10, -19, -26), 'little': (-13, -24, -31), 'thumb': (-20, -10, -6)}

    def open(self, V):
        _, part, ft, _ = self.field(V, info=True); T = [np.eye(4)]; W = [np.zeros(len(V)) for _ in range(16)]
        for k, n in enumerate(self.names):
            J = self.J[n]; o = np.array(J[0]); spread = math.radians(dict(index=-5, middle=-1.5, ring=2.5, little=8, thumb=-38)[n])
            for i in range(3):
                d = J[i + 1] - J[i]; L = np.linalg.norm(d); d = d / L; pt = math.radians(self.OPEN[n][i]); nd = np.array([math.cos(pt) * math.cos(spread), math.sin(pt), math.cos(pt) * math.sin(spread)])
                if n == 'thumb' and i == 0: nd = np.array([.80, -.22, -.56]); nd /= np.linalg.norm(nd)
                a1 = self.dorsal(n, i); z1 = np.cross(d, a1); up = np.array([0, 1., 0]) if n != 'thumb' else np.array([.35, .45, -.82]); a2 = up - nd * (up @ nd); a2 /= np.linalg.norm(a2); z2 = np.cross(nd, a2); R = np.stack([nd, a2, z2], 1) @ np.stack([d, a1, z1], 1).T; M = np.eye(4); M[:3, :3] = R; M[:3, 3] = o - R @ J[i]; T.append(M); o = o + nd * L
            on = part == k + 1; t = ft[n]; b = [sstep(-.02, .42, t) if n != 'thumb' else sstep(.15, .85, t), sstep(.80, 1.20, t), sstep(1.78, 2.22, t)]
            w1, w2, w3 = b[0] - b[1], b[1] - b[2], b[2]
            for i, w in enumerate((w1, w2, w3)): W[1 + 3 * k + i] = np.where(on, np.maximum(w, 0), 0)
        W = np.array(W).T; W[:, 0] = np.maximum(1 - W.sum(1), 0); return W, np.array(T)

    def open_mesh(self, V, F):
        W, T = self.open(V); W = np.maximum(W, 0); M = lap_matrix(F, len(V))
        for _ in range(3): W = .5 * W + .5 * (M @ W)
        W /= W.sum(1, keepdims=True); H = np.concatenate([V, np.ones((len(V), 1))], 1); return np.einsum('vb,bij,vj->vi', W, T[:, :3], H)

    # ---- look ----
    def shade(self, tx):
        P = tx.R_local; F_, part, ft, L = self.field(P, info=True); n = self.normals(P); aa = tx.aa; x, y, z = P.T; h = lambda d: aa(d)
        blk = np.ones(len(P)); grn = np.zeros(len(P)); blu = np.zeros(len(P))
        red_back = h(L['back'] + .0012); blk = 1 - red_back                                      # main colour on the back panel
        fin = (part >= 1) & (part <= 5); top = h(L['side'] - np.where(part == 5, .0125, .0118)) * fin; t = np.zeros(len(P))
        for k, nm in enumerate(self.names): t = np.where(part == k + 1, ft[nm], t)
        f1 = top * np.where(t < 1.02, 1, 0) * (part != 5); blk = blk * (1 - f1); blk = np.maximum(blk, np.clip(L['pad'] * 1.4 - .2, 0, 1))
        kn = h(L['kn']); blk = np.maximum(blk, kn)
        ln = h(np.abs(L['kn'] - .0021) - .0007) * (np.abs(z + .0005) < .0385) * (x < .085) * (y > 0); grn = np.maximum(grn, ln)
        g = h(self.goat(-(z + .002) / .032, 1 - (.0615 - x) / .032 + 0.0) * .032) * (y > 0) * (part == 0); g = h(self.goat((z + .001) / .034 * -1, (x - .0235) / .034) * .034) * (y > 0) * (L['back'] < 0); grn = np.maximum(grn, g)
        tab = h(L['tab'] + .0016); stripe = h(np.abs(L['hem'] + .0055) - .0022) * (part != 5); grn = np.maximum(grn * (1 - h(L['tab'])), stripe * (1 - h(L['tab']))); blu = np.maximum(blu, h(np.maximum(L['tab'] + .0024, np.abs(x + .0060) - .0030)) * 0)
        blk = np.maximum(blk * (1 - 0), h(L['tab']))
        blk = blk * (1 - grn)
        u, v = tx.uv.T; knit = red_back; per = .0034; gx, gy = (u / per) % 1 - .5, (v / per + .5 * (np.floor(u / per) % 2)) % 1 - .5; hole = np.exp(-(gx ** 2 + gy ** 2) / .035); hh = -hole * .00022 * knit; w2 = .0013; hh += (np.cos(u / w2 * 2 * math.pi) * np.cos(v / w2 * 2 * math.pi)) * .00004 * (1 - knit)
        sm = np.exp(-(L['seam'] / .0006) ** 2); hh -= sm * .0004; 
        rough = .78 - .30 * np.clip(L['pad'] + kn, 0, 1) + .08 * knit * hole
        return dict(n=(n @ tx.frame.T), h=hh, mask=np.stack([blk, grn, blu], 1), rough=rough)


def gloves(sk, hand=None, tris=2150, cache=None):
    """Both gloves as parts with their open-hand morphs. The left one mirrors the right one and shares its texture space."""
    H = hand or Hand()
    def model():
        V, F = H.mesh(tris); lab, isl, seams = H.label(V, F); uv, isl = unwrap(V, F, seams); dens = np.ones(isl.max() + 1)
        for i in range(isl.max() + 1):
            s = isl == i; uv[s] /= island_scale(V, F, uv, s); l = np.bincount(lab[s]).argmax(); dens[i] = 1.0 if l % 2 == 0 else .55
        return V, F, uv, isl, dens
    V, F, uv, isl, dens = cache(model) if cache else model()
    N = H.normals(V, .0012); O = H.open_mesh(V, F); out = []; k = sk.b.hand_k
    for s, y in (('R', -1), ('L', 1)):
        A = sk.hand_axes[s] * [1, 1, 1 if s == 'R' else -1]; o = sk.J['hand' + s]; X = o + V @ A.T * k; Y = o + O @ A.T * k; W = np.zeros((len(V), len(BONES))); fw = 1 - sstep(-.034, .014, V[:, 0]); W[:, BONES.index('foreArm' + s)] = fw; W[:, BONES.index('hand' + s)] = 1 - fw
        f = F if np.linalg.det(A) > 0 else F[:, ::-1]; u = uv if np.linalg.det(A) > 0 else uv[:, ::-1]
        def shade(tx, A=A, o=o): tx.R_local = (tx.R - o) @ A / k; tx.frame = A; return H.shade(tx)
        out.append(Part('glove' + s, 'PAINT_Gloves', X, f, u.copy(), isl, W=W, N=N @ A.T, shade=shade, density=dens, morphs={'open' + s: Y}))
    return out
