"""rider_b: flat-pedal downhill shoes. The upper is a sculpted distance field (foot form, toe bumper, eyestays, padded collar), the
sole an explicit sweep of its profile round the outline with a lugged tread, plus real laces and a sock.
Coordinates: shoe frame (x forward, y outboard, z up), origin on the ground below the ankle joint; the ball of the foot is at x = 0.140."""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from skimage.measure import marching_cubes
from rider_b_mesh import *
from rider_b_body import sstep
from rider_b_bake import Part, goat_stamp, text_stamp
from rider_b_helmet import sd_poly, sd_curve, smooth_loop
from rider_b_hands import smin
from rider_b_rig import BONES

OUT = [(-.0680, .000), (-.0610, .0235), (-.0370, .0355), (.000, .0375), (.040, .0385), (.085, .0450), (.130, .0535), (.165, .0530), (.195, .0440), (.2180, .0270), (.2305, .0040), (.2310, -.0170), (.2210, -.0350), (.200, -.0455), (.165, -.0505), (.130, -.0490), (.085, -.0405), (.040, -.0340), (.000, -.0340), (-.0370, -.0335), (-.0610, -.0225)]
TOP = [(-.066, .096), (-.030, .112), (.020, .126), (.050, .114), (.080, .0985), (.115, .0840), (.150, .0730), (.185, .0665), (.210, .0590), (.226, .0480), (.234, .0360)]
Z_SOLE = .0275


class Shoe:
    def __init__(self, word='KEÇİ'):
        L = smooth_loop(np.array(OUT), 400); self.loop = L; i0, i1 = L[:, 0].argmin(), L[:, 0].argmax(); a, b = sorted((i0, i1)); H1, H2 = L[a:b + 1], np.vstack([L[b:], L[:a + 1]]); hi, lo = (H1, H2) if H1[:, 1].mean() > H2[:, 1].mean() else (H2, H1)
        f = lambda H: (lambda q: (q[:, 0], q[:, 1]))(H[np.argsort(H[:, 0])]); self.hi, self.lo = f(hi), f(lo); self.top = PchipInterpolator(*np.array(TOP).T); self.word, self.goat = text_stamp(word), goat_stamp()

    def width(self, x):
        return np.interp(x, *self.hi), np.interp(x, *self.lo)

    def lift(self, x):
        """Toe spring of the sole and a little heel bevel."""
        return .0085 * np.clip((x - .165) / .066, 0, 1) ** 2 + .0030 * np.clip((-.040 - x) / .028, 0, 1) ** 2

    def form(self, P):
        """Smooth upper without details (approximate distance)."""
        x, y, z = P.T; xc = np.clip(x, -.0470, .2130); o, i = self.width(xc); c, w = (o + i) / 2, (o - i) / 2 - .0042; h = self.top(xc) - .55 * np.maximum(x - .2130, 0); zb = -.004; H = h - zb
        ridge = np.interp(x, [.0, .08, .15, .23], [0, -.0045, -.0040, -.004]); s = (y - c - ridge * np.clip((z - .03) / .05, 0, 1)) / w; q = np.clip((z - zb) / H, 1e-5, None); p = np.interp(x, [-.03, .05, .12, .19], [2.6, 2.15, 2.25, 2.5])
        lean = .0035 * np.clip((z - .03) / .06, 0, 1.3) * (z < .2); ex = np.where(x < -.0470, (-.0470 - x) / (.0168 + lean), np.where(x > .2130, (x - .2130) / .0142, 0.0)); f = (np.abs(s) ** p + q ** (p * .98) + np.clip(ex, 0, 9) ** 2.2) ** (1 / p); d = (f - 1) * np.minimum(w, H * .8)
        # ankle shaft leaning back a little
        ax, ay = x - (.0005 - .10 * (z - .10)), y - .0005; r = np.hypot(ax / .0520, ay / .0385); sh = (r - 1) * .044; sh = np.maximum(sh, z - self.collar(x)); sh = np.maximum(sh, .035 - z); return smin(d, sh, .024)

    @staticmethod
    def collar(x): return np.interp(x, [-.060, -.040, -.010, .030, .060], [.1240, .1190, .1130, .1200, .1300])

    def field(self, P, detail=True):
        d = self.form(P); x, y, z = P.T; r = np.hypot((x - (.0005 - .10 * (z - .10))) / .0440, (y - .0005) / .0310); hole = np.maximum((1 - r) * .036, self.collar(x) - .012 - z); d = -smin(-d, hole, .005)            # opening for the sock
        return d - self.layout(P)['h'] if detail else d

    def layout(self, P):
        x, y, z = P.T; st = lambda s, w: 1 - sstep(-w, w, s); h = np.zeros(len(P)); L = {}; lf = self.lift(x); ay = np.abs(y - np.interp(x, [.0, .08, .15, .23], [.0005, -.0010, .0005, -.004]))
        top = self.top(np.clip(x, -.066, .234))
        L['rand'] = z - lf - np.interp(x, [-.07, -.03, .05, .13, .18, .235], [.0400, .0350, .0325, .0345, .0400, .0480]); h += .0016 * st(L['rand'], .0009)                          # rubber rand above the midsole
        L['toe'] = np.maximum(-(x - .1740 - 6.2 * (y + .003) ** 2 * -1 - 0), z - .0635 + .10 * (x - .20)); L['toe'] = np.maximum(.1760 - x - 7.0 * (y + .003) ** 2, z - .0640); h += .0016 * st(L['toe'], .0010)       # toe bumper
        up = z > top - .030
        L['eye'] = np.where((x > .030) & (x < .150), np.maximum(np.maximum(.0135 + .030 * (x - .05) * 0 - ay, ay - np.interp(x, [.03, .09, .145], [.0320, .0300, .0255])), np.maximum(.036 - x, x - .1420)), 9.0); h += .0015 * st(L['eye'], .0009) * up
        L['tongue'] = np.where((x > .020) & (x < .150), ay - .0135, 9.0); h -= .0022 * st(L['tongue'], .0010) * (x < .146) * (x > .034) * up
        L['heel'] = np.maximum(sd_curve(x, z, [(-.075, .098), (-.045, .092), (-.020, .066), (.012, .040), (.03, .028)]), x - .012); h += .0014 * st(L['heel'], .0009)                                                    # heel counter
        L['pad'] = self.collar(x) - z; pd = np.clip(L['pad'] / .024, 0, 1); h += .0040 * np.sin(pd * math.pi) ** .8 * (x < .040) * sstep(.045, .025, x)                                                              # padded collar
        h -= .0010 * np.exp(-((L['pad'] - .0245) / .0012) ** 2) * (x < .034)
        rg = np.interp(x, [-.030, -.012, .004, .022, .037, .052, .066, .080, .100, .124], [.034, .058, .050, .076, .060, .070, .054, .060, .044, .034]); L['ridge'] = np.maximum((z - rg) * .72, np.maximum(-.028 - x, x - .122)); h += .0009 * st(L['ridge'], .0006)     # mountain ridge along the side
        L['snow'] = np.maximum(np.abs(z - rg - .0052) * .72 - .0013, np.maximum(-.010 - x, x - .112))
        for k in range(5): L[f'hole{k}'] = np.hypot(x - (.052 + .0195 * k), ay - (.0215 - .0006 * k)) - .0021; h -= .0012 * st(L[f'hole{k}'], .0006) * up
        # flex creases over the toes, stitches along the panels
        fx = (x - .150 - .10 * np.abs(y)) / .011; h -= .0011 * np.exp(-((fx % 1 - .5) / .13) ** 2) * (np.abs(fx - .9) < 1.4) * st(z * -1 + .050, .004) * (L['eye'] > .002) * (L['toe'] > .001)
        L['stitch'] = np.minimum.reduce([np.abs(L[k] + .0024) for k in ('toe', 'eye', 'heel')]); L['h'] = h; L['up'] = up; return L

    def normals(self, P, e=.0004, detail=True):
        k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], float); n = sum(o * self.field(P + o * e, detail)[:, None] for o in k); return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def upper(self, tris):
        g = .0015; lo, hi = np.array([-.082, -.062, .010]), np.array([.246, .066, .142]); n = np.ceil((hi - lo) / g).astype(int); ax = [lo[i] + np.arange(n[i]) * g for i in range(3)]; G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); D = self.field(G).reshape(n); V, F, _, _ = marching_cubes(D, 0); V = V * g + lo
        lab = islands(F, []); F = F[lab == np.bincount(lab).argmax()]; V, F = compact(V, F); keep = (V[F][:, :, 2].max(1) > Z_SOLE - .007 + self.lift(V[F][:, :, 0].mean(1))) & ~((V[F][:, :, 2].max(1) < .092) & (np.hypot(V[F][:, :, 0].mean(1) / .040, V[F][:, :, 1].mean(1) / .028) < 1.0) & (V[F][:, :, 2].min(1) > .060)); V, F = compact(V, F[keep]); lab = islands(F, []); F = F[lab == np.bincount(lab).argmax()]; V, F = compact(V, F)
        V, F = decimate(V, F, tris); F = F if (face_normals(V, F) * self.normals(V, detail=False)[F[:, 0]]).sum() > 0 else F[:, ::-1]; b = border_verts(F); fr = np.ones(len(V), bool); fr[b] = False
        for _ in range(3): V[fr] -= (self.normals(V[fr]) * np.clip(self.field(V[fr]), -.001, .001)[:, None])
        return V, F

    # ---- sole ----
    PROF = [(-.0075, .0300), (.0008, .0296), (.0022, .0272), (.0016, .0180), (.0026, .0120), (.0030, .0030), (.0012, .0004), (-.0030, .0)]

    def sole(self, n=44):
        L = smooth_loop(np.array(OUT), n * 6); t = np.roll(L, -1, 0) - np.roll(L, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); m = np.stack([t[:, 1], -t[:, 0]], 1); m *= np.sign((m * (L - L.mean(0))).sum()); k = np.linalg.norm(np.roll(t, -1, 0) - np.roll(t, 1, 0), axis=1); dens = np.cumsum(1 + 9 * k / k.max()); dens = (dens - dens[0]) / (dens[-1] + 1); idx = np.searchsorted(dens, np.arange(n) / n); L, m = L[idx], m[idx]
        R = []
        for a, z in self.PROF: q = L + m * a; R.append(np.column_stack([q, z + self.lift(q[:, 0]) * (1 if z < .02 else 1.0)]))
        k = len(R); V = np.stack(R, 1).reshape(-1, 3); F = np.array([(i * k + j, i * k + j + 1, ((i + 1) % n) * k + j + 1, ((i + 1) % n) * k + j) for i in range(n) for j in range(k - 1)]); fn = face_normals(V, F); c = V.mean(0); F = F if (fn * (V[F].mean(1) - c) * [1, 1, 0]).sum() > 0 else F[:, ::-1]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([L, L[:1]]), axis=0), axis=1))]; pv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(self.PROF), axis=0), axis=1))]; UV = np.zeros((len(F), 4, 2)); flip = F[0][0] != 0
        for f, (i, j) in enumerate((i, j) for i in range(n) for j in range(k - 1)):
            u = np.array([(s[i], pv[j]), (s[i], pv[j + 1]), (s[i + 1], pv[j + 1]), (s[i + 1], pv[j])]); UV[f] = u[::-1] if flip else u
        # bottom: triangle fan between a centre line and the border
        B = np.arange(n) * k + k - 1; bx = V[B]; cx = np.linspace(-.040, .200, 7); o, i_ = self.width(cx); C = np.column_stack([cx, (o + i_) / 2, self.lift(cx)]); base = len(V); V = np.vstack([V, C]); T = []
        nr = [int(np.abs(cx - p[0]).argmin()) for p in bx]
        for i in range(n):
            a, b = i, (i + 1) % n; p, q = nr[a], nr[b]; T.append((B[a], B[b], base + p)); st = 1 if q > p else -1
            for r in range(p, q, st): T.append((B[b], base + r + st, base + r))
        T = np.array(T); g = face_normals(V, T); T[g[:, 2] > 0] = T[g[:, 2] > 0][:, ::-1]; return V, F, UV, T

    def lug(self, x, y):
        """Tread: hexagon lugs in the middle, chevrons at toe and heel. → height below the ground skin (0 … -0.0035)"""
        s = .0135; a = x / s; b = y / (s * .866); r = np.floor(b); u = (a + .5 * (r % 2)) % 1 - .5; v = b - r - .5; hexa = np.maximum(np.abs(u) * 1.0, np.abs(u) * .5 + np.abs(v) * .866 * 1.0) - .40; ch = np.abs(((x + np.abs(y) * .55) / .0125) % 1 - .5) - .30
        w = np.clip((np.abs(x - .125) - .062) / .004, 0, 1); d = np.where(w > .5, ch * .0125, hexa * s); return -.0030 * sstep(-.0006, .0010, d), d

    def laces(self):
        V, F = [], []
        for k in range(5):
            x0 = .052 + .0195 * k; ey = .0215 - .0006 * k; ys = np.linspace(-ey, ey, 7) + np.interp(x0, [.0, .08, .15, .23], [.0005, -.0010, .0005, -.004]); xs = x0 + .0016 * np.sin(np.linspace(0, math.pi, 7)) - (.0025 if k % 2 else -.0025) * np.linspace(-1, 1, 7); z = []
            for a, b in zip(xs, ys):
                lo, hi = .03, .16
                for _ in range(24):
                    m = (lo + hi) / 2; lo, hi = (m, hi) if self.field(np.array([[a, b, m]]))[0] < 0 else (lo, m)
                z.append(lo)
            z = np.array(z); line = np.interp(ys, [ys[0], ys[-1]], [z[0], z[-1]]) + .0052 * np.sin(np.linspace(0, math.pi, 7)); z = np.maximum(z, line); C = np.column_stack([xs, ys, z + .0014]); C[0, 2] -= .0022; C[-1, 2] -= .0022; base = len(V)
            for i in range(7):
                T = C[min(i + 1, 6)] - C[max(i - 1, 0)]; T /= np.linalg.norm(T); A = np.cross(np.array([0, 0, 1.]), T); A /= np.linalg.norm(A); N = np.cross(T, A)
                for ca, cb in ((-.0034, -.0006), (-.0020, .0013), (.0020, .0013), (.0034, -.0006)): V.append(C[i] + A * ca + N * cb)
            F += [(base + i * 4 + j, base + i * 4 + (j + 1), base + i * 4 + 5 + j, base + i * 4 + 4 + j) for i in range(6) for j in range(3)]
        V, F = np.array(V), np.array(F); fn = face_normals(V, F); up = fn[:, 2] < 0; F[up] = F[up][:, ::-1]; U = np.zeros((len(F), 4, 2)); U[:] = np.array([(0, 0), (.004, 0), (.004, .012), (0, .012)]); return V, F, U

    def sock(self, top=.190):
        k = 12; a = np.arange(k) * 2 * math.pi / k; rows = [(.0010, .100, .0430, .0300), (-.0020, .121, .0395, .0288), (-.0060, .150, .0400, .0330), (-.0085, top, .0440, .0390)]; V = np.vstack([np.column_stack([x + rx * np.cos(a), .0005 + ry * np.sin(a), np.full(k, z)]) for x, z, rx, ry in rows]); F = np.array(grid(k, 3, closed_u=True)); return V, F if (face_normals(V, F) * (V[F].mean(1) - [0, 0, .14]) * [1, 1, 0]).sum() > 0 else F[:, ::-1]

    # ---- look ----
    def shade_upper(self, tx):
        P = tx.R_local; L = self.layout(P); n = self.normals(P); h = lambda d: tx.aa(d); x, y, z = P.T; one = np.ones(len(P)); up = L['up'] & (z > .055)
        # black shoe; main colour on toe bumper and heel counter, light blades, dark eyestays
        blk = one.copy(); toe, heel, rand, eye = h(L['toe']), h(L['heel']), h(L['rand']), h(L['eye']) * up; col = np.maximum(heel, toe * 0); collar = h(L['pad'] - .0245) * (x < .034); col = np.maximum(col, h(np.abs(L['pad'] - .003) - .0022) * 0); col = col * (1 - rand) * (1 - collar); grn = h(L['ridge']) * (1 - rand) * (1 - eye) * (1 - heel); grn = np.maximum(grn, h(L['snow']) * (1 - rand) * (1 - eye) * (1 - heel) * 0); blk = (1 - col) * (1 - grn); t = h(L['tongue']) * up; tk = t * (x > .03); w = h(self.word((x * 0 + (y + .001) * -1) / .010 * 0 + 9, 0 * x)) * 0
        for k in range(5): e = h(np.abs(L[f'hole{k}'] - .0008) - .0009) * up; col = np.maximum(col, 0); grn = np.maximum(grn, e * .0)
        u, v = tx.uv.T; mesh = (1 - np.clip(toe + heel + rand + eye + grn + collar, 0, 1)); g = .0030; cu, cv = (u / g) % 1 - .5, (v / g + .5 * (np.floor(u / g) % 2)) % 1 - .5; hh = -np.exp(-(cu ** 2 + cv ** 2) / .05) * .00030 * mesh
        ss = np.exp(-(L['stitch'] / .00045) ** 2) * (.5 + .5 * np.cos((u + v) / .0030 * 2 * math.pi)) * (z > .038); hh += .00035 * ss; nap = np.sin(u * 9000 + np.sin(v * 7000)) * np.sin(v * 8300) * .00003; hh += nap * (eye + toe + heel)
        rough = .80 - .22 * toe - .12 * rand + .06 * mesh; grn = np.maximum(grn, ss * .0); return dict(n=n @ tx.frame.T, h=hh, mask=np.stack([blk, grn, 0 * grn], 1), rough=rough)

    def shade_wall(self, tx):
        """Midsole and outsole edge: v runs down the profile."""
        u, v = tx.uv.T; P = tx.R_local; x = P[:, 0]; z = P[:, 2] - self.lift(x); wh = tx.aa(np.maximum(z - .0262, .0126 - z)); ln = tx.aa(np.abs(z - .0195) - .0008) * 0; gr = np.where(z < .0118, np.exp(-((((u / .0068) % 1) - .5) / .16) ** 2), 0); hh = -.0009 * gr - .0006 * np.exp(-((z - .0122) / .0009) ** 2) - .0005 * np.exp(-((z - .0195) / .0008) ** 2)
        blk = 1 - wh; blk = np.maximum(blk, ln); grn = wh * (1 - ln); return dict(h=hh, mask=np.stack([1 - grn, grn, 0 * grn], 1), rough=np.where(grn > .5, .62, .82))

    def shade_tread(self, tx):
        P = tx.R_local; h, d = self.lug(P[:, 0], P[:, 1]); o, i = self.width(P[:, 0]); e = np.minimum(o - P[:, 1], P[:, 1] - i); h = np.where(e < .005, 0, h); return dict(h=h, mask=np.tile([1., 0, 0], (len(h), 1)), rough=.86, ao=np.where((d > .0004) & (e > .005), .45, 1.0))


def shoes(sk, shoe=None, tris=1000):
    S = shoe or Shoe(); V, F = S.upper(tris); n = face_normals(V, F); n /= np.linalg.norm(n, axis=1, keepdims=True); c = V[F].mean(1); out = []; k = sk.b.foot_len / .300
    # cut the upper at heel and toe centre line on the bottom … and round the opening
    inner = (np.hypot((c[:, 0] - .0005) / .047, c[:, 1] / .034) < 1.02) & (c[:, 2] > .085) & (n[:, 2] < .75) & ((n * (c * [1, 1, 0] - [.0005, .0005, 0])).sum(1) < 0); E, FE, cnt = edges_of(F); own = [[] for _ in E]
    for f, es in enumerate(FE):
        for e in es: own[e].append(f)
    back = lambda e: (V[E[e]][:, 0] < -.02).all() and (np.sign(V[E[e]][:, 1].mean()) * 0 == 0)
    lab = inner.astype(int) * 2 + np.where((c[:, 0] < -.010) & ~inner, (c[:, 1] > 0).astype(int) * 4 + 4, 0) * 0; side = np.where(c[:, 0] < .02, np.where(c[:, 1] > .0005, 1, 0), -1)
    seams = [tuple(E[i]) for i, o in enumerate(own) if len(o) == 2 and (lab[o[0]] != lab[o[1]] or (side[o[0]] >= 0 and side[o[1]] >= 0 and side[o[0]] != side[o[1]] and V[E[i]][:, 0].mean() < -.02))]
    uv, isl = unwrap(V, F, seams); dens = np.ones(isl.max() + 1)
    for i in range(isl.max() + 1): s = isl == i; uv[s] /= island_scale(V, F, uv, s); dens[i] = 1.0 if s.sum() > 200 else .3
    N = S.normals(V, .0012); SV, SF, SU, ST = S.sole(); wall_n = vertex_normals(SV, np.concatenate([SF[:, [0, 1, 2]], SF[:, [0, 2, 3]]])); LV, LF, LU = S.laces(); KV, KF = S.sock(); si = np.minimum((np.arange(len(SF)) // (len(S.PROF) - 1)) * 3 // 44, 2); TU = SV[ST][..., :2] * [1, -1]
    for s, y in (('R', -1), ('L', 1)):
        A = np.array([[1, 0, 0], [0, y, 0], [0, 0, 1.]]).T; o = sk.J['foot' + s] * [1, 1, 0]; X = lambda P: o + P @ A.T * k; fl = lambda Q: Q if y > 0 else Q[:, ::-1]; bi = BONES.index
        def wt(P):
            W = np.zeros((len(P), len(BONES))); t = sstep(.105, .165, P[:, 0] - .10 * np.maximum(P[:, 2] - .03, 0)); W[:, bi('toe' + s)] = t; W[:, bi('foot' + s)] = 1 - t; return W
        def wrap(f): return lambda tx: (setattr(tx, 'R_local', (tx.R - o) @ A / k), setattr(tx, 'frame', A), f(tx))[2]
        sw = np.zeros((len(KV), len(BONES))); q = sstep(.105, .175, KV[:, 2]); sw[:, bi('shin' + s)] = q; sw[:, bi('foot' + s)] = 1 - q
        out += [Part('upper' + s, 'PAINT_Shoes', X(V), fl(F), fl(uv), isl, W=wt(V), N=N @ A.T, shade=wrap(S.shade_upper), density=dens),
                Part('wall' + s, 'PAINT_Shoes', X(SV), fl(SF), fl(SU), si, W=wt(SV), N=wall_n @ A.T * (1 if (wall_n[:, :2] * (SV[:, :2] - SV[:, :2].mean(0))).sum() > 0 else -1), shade=wrap(S.shade_wall), density=.8),
                Part('tread' + s, 'PAINT_Shoes', *(lambda Q: (X(Q[0]), fl(Q[1])))(compact(SV, ST)), fl(TU), None, W=wt(compact(SV, ST)[0]), shade=wrap(S.shade_tread), density=.7),
                Part('laces' + s, 'PAINT_Shoes', X(LV), fl(LF), fl(LU), None, W=wt(LV), shade=lambda tx: dict(mask=np.tile([0, 1., 0], (len(tx.idx), 1)), rough=.9, h=np.cos(tx.uv[:, 1] / .0012 * 2 * math.pi) * .00012), density=.6), Part('sock' + s, 'M_Black', X(KV), fl(KF), W=sw)]
    return out
