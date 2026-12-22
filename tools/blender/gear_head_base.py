"""Shared scaffolding of the helmets: head shape, paint atlas, shell assembly, interior, trims, straps."""
from gear_head_parts import *
from gear_head_tex import Paint
from PIL import Image, ImageDraw

# The head everybody wears the gear on (contract: skull 200 x 155 x 235 mm, centre 10 mm below and behind the origin, neck radius 60 mm).
SKULL_C, SKULL_R = np.array([-10.0, -10, 0]), np.array([100.0, 117.5, 77.5])


def F_head(p, _f=[]):
    """The head of the riders (skin and cropped hair): what straps, foam and glasses rest on."""
    if not _f: from gear_head_face import head; _f.append(head('kaan'))
    return _f[0](np.atleast_2d(np.asarray(p, float)))


F_face = F_head


def F_strap(p):
    """What chin straps lie on: the skin with a little air."""
    return F_head(p) - 0.8


def se2(x, z, rx, rz, n):
    """Distance-like 2D superellipse."""
    a, b = np.abs(x) / rx, np.abs(z) / rz; s = a ** n + b ** n + 1e-12; g = s ** (1 / n); f = s ** (1 / n - 1)
    return (g - 1) / (np.hypot(f * a ** (n - 1) / rx, f * b ** (n - 1) / rz) + 1e-9)


class Helm:
    """One helmet under construction: only the right half is modelled, `finish` mirrors it."""
    K, CX, CY = 4.9, 446.0, 446.0                          # atlas: px per degree of the side fisheye, its centre

    def __init__(self, name, F, c=(0, -10, 0), step=0.45, rough=0.3):
        self.name, self.F, self.m, self.mi, self.ml, self.B = name, F, Mesh(), Mesh(), Mesh(), Dome(F, c, step=step); self.R = Relief(self.B); self.charts = []      # m: outside, mi: trims and inside
        self.mc, self.mc2, self.thru = Mesh(), Mesh(), []                    # mc: parts on the centre line (not mirrored); ml: thin parts lying on the shell (no contact shadow); thru: holes right through the lining
        self.holes, self.cross, self.lines, self.patches, self.flip, self.windows = [], [], [], [], {}, []
        self.paint = Paint(1024, 4, rough=rough); self.rough = rough; self.patch_box = {}; self.rimmed = False

    # ---- atlas
    def tq(self, q):
        q = np.atleast_2d(np.asarray(q, float)); return np.stack([self.CX + self.K * q[:, 0], self.CY - self.K * q[:, 1]], 1)

    def uv(self, q):
        return self.tq(q) / 1024

    def rect(self, x, y, s, q0=(0, 0), swap=False):
        """uv function of a flat chart: domain point q0 at pixel (x, y), s px per unit (swap exchanges the axes)."""
        def f(q):
            q = np.atleast_2d(np.asarray(q, float)) - np.asarray(q0, float); q = q[:, ::-1] if swap else q
            return np.stack([x + q[:, 0] * s, y + q[:, 1] * s], 1)
        f.uv = lambda q: f(q) / 1024
        return f

    # ---- painting helpers (outlines come as domain points)
    def fill(self, chan, q, rough=None, val=255, metal=None):
        q = np.asarray(q, float); q = np.where(np.hypot(q[:, 0], q[:, 1])[:, None] > 88.6, q * 1.08, q)          # paint runs over the symmetry line
        self.paint.poly(chan, self.tq(q), val)
        if rough is not None: self.paint.poly('rough', self.tq(q), int(rough * 255))
        if metal is not None: self.paint.poly('metal', self.tq(q), int(metal * 255))

    def grow(self, q, mm=0.9):
        """Closed outline moved mm outwards on the shell (keeps paint edges off the walls of panels)."""
        return Outline(self.B, q, True, hole=False, hmax=5, turn=10).qoff(-mm)

    def line(self, chan, q, mm, val=255):
        self.paint.stroke(chan, self.tq(q), mm * self.K / 2.36, val)

    def mark(self, chan, q0, size, ang=0.0, under=0, rough=None, squash=1.0):
        f = self.B.local(q0, ang); self.paint.mark(chan, (0, 0), size, 0, lambda p: self.tq(f(p)), squash, under)
        if rough is not None: self.paint.mark('rough', (0, 0), size, 0, lambda p: self.tq(f(p)), squash, int(0.5 * 255))

    # ---- features
    def vent(self, outline, closed=True, **k):
        k.setdefault('hmax', 18.0); k.setdefault('turn', 62.0); k.setdefault('ledge', .8); k.setdefault('wall', 'eps')
        q0, ol = vent(self.m, self.R, outline, self.uv, closed=closed, **k); (self.holes if closed else self.cross).append(q0)
        return ol

    def window(self, outline, bevel=1.3, lip=2.6, draft=1.0, hmax=22, turn=48, nmin=8):
        """Opening right through the wall (chin bar): painted lip outside, its tunnel ends on the lining (built together with the lining)."""
        ol = Outline(self.R, outline, True, hmax=hmax, turn=turn, nmin=nmin); q0 = ol.qoff(bevel); self.holes.append(q0); self.windows.append((ol, lip, draft))
        strips(self.m, [(self.R.P(q0), self.R.N(q0), self.uv(q0), self.uv(q0[:1])[0]), ring(ol, 0, -lip, 88, self.uv(ol.qoff(-0.8)))], 'PAINT', True)
        return ol

    def foam_uv(self, x, y, w, h, s=2.0):
        """uv function for painted vent walls: a foam island in the atlas (px box), s px per mm, folded back and forth along the outline."""
        def f(ol, v):
            u = np.abs((ol.L * s + w) % (2 * w) - w); U = np.stack([x + 2 + u * (w - 4) / w, np.full(len(u), y + min(h - 2, 2 + v * s))], 1) / 1024
            return U[:len(ol)], U[-1] if ol.closed else U[0]
        return f

    def patch(self, tag, outline, frame, rect, mid=False):
        """Area with its own readable island (lettering). outline: dense polygon in q (open line if it crosses the centre); frame: (origin, u, v) in 3D;
        rect: (px x, px y of the island centre, px per mm)."""
        o, u, v = (np.asarray(t, float) for t in frame); u = unit(u); v = unit(v - u * (u @ v)); self.patches.append((tag, np.asarray(outline, float), o, u, v, rect, mid))
        self.flip[tag] = (2 * rect[0] / 1024, 0.0)

    def patch_tf(self, tag):
        """Drawing transform (mm in the patch plane -> atlas px)."""
        r = next(p for p in self.patches if p[0] == tag)[5]; return lambda p: np.stack([r[0] + p[:, 0] * r[2], r[1] - p[:, 1] * r[2]], 1)

    def island(self, tag, chan=None, rough=None):
        """Clears the atlas area of a lettering island (and fills it with one colour)."""
        tag, out, o, u, v, r, mid = next(p for p in self.patches if p[0] == tag); X = self.R.P(out); d = X - o; p = np.stack([r[0] + d @ u * r[2], r[1] - d @ v * r[2]], 1); a, b = p.min(0) - 5, p.max(0) + 5
        if mid: a[0] = min(a[0], 2 * r[0] - b[0]); b[0] = max(b[0], 2 * r[0] - a[0])
        box = [a, (b[0], a[1]), b, (a[0], b[1])]; print('  island', tag, np.round(a), np.round(b)); self.patch_box[tag] = [int(t) for t in (*a, *b)]
        for c in 'RGB': self.paint.poly(c, box, 255 if c == chan else 0)
        self.paint.poly('metal', box, 0)
        self.paint.poly('rough', box, int((self.rough if rough is None else rough) * 255))

    def seam(self, w=2, rim=True, charts=True):
        """Mirrors the paint w px across the symmetry lines of the atlas (rim: edge of the shell disc, before anything else is painted into its ring;
        charts: centre lines of the peak charts, at the very end): filtering cannot draw a hairline there."""
        P, s = self.paint, self.paint.ss; n = P.size * s; x, y = ((np.arange(n, dtype=np.float32) + .5) / s - c for c in (self.CX, self.CY)); r = np.hypot(x[None], y[:, None]); j, i = np.nonzero((r > 90 * self.K) & (r < 93.5 * self.K)); f = 180 * self.K / r[j, i] - 1
        keep = np.ones(len(j), bool)
        for x0, y0, x1, y1 in self.patch_box.values(): keep &= ~((i / s > x0) & (i / s < x1) & (j / s > y0) & (j / s < y1))
        j, i, f = j[keep], i[keep], f[keep]
        js, is_ = (np.clip(((t[k] * f + c) * s).astype(int), 0, n - 1) for t, k, c in ((y, j, self.CY), (x, i, self.CX))); rows = []
        for _, px, lo, hi, _ in self.charts if charts else ():
            if abs(lo[1]) < 1e-6: a, b, c = px(np.array([lo, (hi[0], 0.), (lo[0], 1.)], float)); rows.append((int(abs(c[1] - a[1]) < 1e-6), *(np.round(np.array([a, b]) * s).astype(int))))
        for k in P.ch:
            a = np.array(P.ch[k])
            if rim: a[j, i] = a[js, is_]
            for turn, p, q in rows:
                v = a.T if turn else a; (u0, v0), (u1, _) = (p[::-1], q[::-1]) if turn else (p, q); v[v0 - w * s:v0, max(0, u0 - 2 * s):u1 + 2 * s] = v[v0:v0 + w * s, max(0, u0 - 2 * s):u1 + 2 * s][::-1]
            P.ch[k] = Image.fromarray(a)

    def clear(self, lim=95.0):
        """Wipes all paint outside the shell's disc in the atlas (call after the shell graphics, before peaks and other charts)."""
        self.seam(charts=False); self.rimmed = True; n = self.paint.size * self.paint.ss; yy, xx = np.mgrid[0:n, 0:n]; k = np.hypot(xx / self.paint.ss - self.CX, yy / self.paint.ss - self.CY) > lim * self.K
        for c, v in (('R', 0), ('G', 0), ('B', 0), ('rough', int(self.rough * 255)), ('metal', 0)): a = np.array(self.paint.ch[c]); a[k] = v; self.paint.ch[c] = Image.fromarray(a)

    def close_shell(self, bottom, port=None, size=22.0, bend=None, extra=(), bead_s=2.0):
        """Trims the shell with the bottom edge and the port (Outline objects), all vents, rails and patches, and adds it to the mesh."""
        cr = ([port.q] if port is not None else []) + self.cross; rl, ts = mid_ends(self.R, self.R.rails() + [np.asarray(l) for l in self.lines] + list(extra)); pl = []
        for tag, out, *_, mid in self.patches:             # borders of the lettering islands are mesh edges too
            ol = Outline(self.R, out, not mid, hmax=size, turn=60, nmin=4, into=None); q = np.vstack([ol.q, ol.q[:1]]) if not mid else ol.q.copy()
            if mid: q[[0, -1]] = self.R.snap(q[[0, -1]]); (q,), t2 = mid_ends(self.R, [q]); ts += t2
            pl.append(q)
        poly, idx = half_poly(self.R, bottom.q, cr, h=size * 0.8, turn=14, extra=ts)
        self.poly = poly; edges = [(poly, False)] + [(h, True) for h in self.holes]
        ln = clip_lines(rl, edges, self.R) + pl
        q, X, N, F, _ = tri_mesh(self.R, poly, self.holes, ln, size=size, bend=bend); c = q[F].mean(1); left = np.ones(len(F), bool)
        for (tag, out, o, u, v, r, mid), lq in zip(self.patches, pl):
            pg = lq if not mid else np.vstack([lq, lq[-1] * 1.4, lq[0] * 1.4]); k = inside(pg, c); left &= ~k
            d = X - o; U = np.stack([(r[0] + d @ u * r[2]) / 1024, (r[1] - d @ v * r[2]) / 1024], 1); self.m.add(X, N, F[k], 'PAINT', U, None, tag)
        self.m.add(X, N, F[left], 'PAINT', self.uv(q), None, 'sh'); self.shell_tris = len(F)
        return poly

    # ---- interior
    def lining(self, F_in, bottom, port=None, dy=6.0, port_dy=(5.0, 4.0), port_da=5.0, bulge=5.0, size=36.0, start=((-2.0, -5.0), (-2.2, -5.0)), dens=1, bottom_out=0.0, step=0.6):
        """Fabric lining: rolled band from the trims to the cavity, and the cavity itself."""
        cavity, wall = F_in, self.F; F_in = lambda p: smax(cavity(p), wall(p) + 8.0, 10.0)          # never thinner than 8 mm
        S = Dome(F_in, self.B.c, step=step); self.S = S

        def inner(ol, fy, fa):
            X = ol.X; al = np.arctan2(X[:, 2], X[:, 0]); al = np.clip(al + fa(X) * RAD, 0, math.pi); al[ol.mid & (X[:, 0] > 0)] = 0; al[ol.mid & (X[:, 0] < 0)] = math.pi
            y = X[:, 1] + fy(X); D = np.stack([np.cos(al), 0 * al, np.sin(al)], 1); O = np.stack([0 * al, y, 0 * al], 1); a, b = np.zeros(len(X)), np.full(len(X), 300.0)
            for _ in range(34): m = (a + b) / 2; i = F_in(O + D * m[:, None]) < 0; a = np.where(i, m, a); b = np.where(i, b, m)
            Y = O + D * a[:, None]; Y[ol.mid, 2] = 0; q = S.q(Y); q[ol.mid] = S.snap(q[ol.mid]) if ol.mid.any() else q[ol.mid]
            return Y, q
        k = 1 / 50; loops = {}
        for nm, ol in (('b', bottom), ('p', port)):
            if ol is None: continue
            st = start[nm == 'p']; A0, An = ol.at(*st), ol.dir(100); A0[ol.mid, 2] = 0; An[ol.mid, 2] = 0; fine = ol; ol = Outline(ol.surf, ol.q, False, hmax=size * 0.7, turn=34); j = len(ol) // 2          # coarser copy
            near = np.argmin(np.linalg.norm(fine.X - ol.X[j], axis=1)); ol.S = ol.S if ol.S[j] @ fine.S[near] > 0 else -ol.S
            if nm == 'b': Y, q = inner(ol, lambda X: np.full(len(X), dy), lambda X: np.zeros(len(X))); out = np.array([0, -1.0, 0])
            else: Y, q = inner(ol, lambda X: np.where(X[:, 1] > -5, port_dy[0], -port_dy[1]) * sstep(4, 34, np.abs(X[:, 1] + 5)), lambda X: port_da * sstep(20, 110, X[:, 2])); out = -ol.S
            A = ol.at(*st); A[ol.mid, 2] = 0; lp = []
            for t, bu in ((0, 0), (0.22, .78), (0.6, 1.0), (1.0, 0.0)): lp.append(A + (Y - A) * t + (out * bulge * bu)); lp[-1][ol.mid, 2] = 0
            lp[-1] = S.P(q); uvf = lambda L, a: np.stack([L * k, a * k], 1); rg = loft(None, lp, 'PAD', uvf, np.stack([np.broadcast_to(out, A.shape)] * 4))
            strips(self.mi, rg[1:], 'PAD', False); stitch(self.mi, (A0, An, uvf(fine.L[:len(fine)], 0 * A0[:, 0])), rg[1], 'PAD'); loops[nm] = q
        for ol, lip, draft in self.windows:                # tunnels through the wall
            q = ol.qoff(-draft); q = S.q(S.P(q)); strips(self.mi, [ring(ol, 0, -lip, 78, loopuv(ol, 'grain', 1)), (S.P(q), unit(ol.dir(90) - S.N(q) * 0.5), *loopuv(ol, 'grain', 12))], 'BLACK', True); self.thru.append(q)
        poly, _ = half_poly(S, loops['b'], [loops['p']] if 'p' in loops else [], h=size * 0.8, turn=26)
        In = Offset(S, 0, flip=True); q, X, N, F, _ = tri_mesh(In, poly, self.thru, size=size, bend=30, relax=8); self.mi.add(X, N, F, 'PAD', q * 2.1 * k); self.In = In
        return In

    def inside_full(self, bottom, port, chin=((72, -84, 0), (92, 58, 84)), size=46, strap=True, top=121):
        """Complete inside of a full-face helmet: edge trims, lining with chin cavity, cheek pads and the closed chin strap."""
        bead(self.mi, port, RUBBER); bead(self.mi, bottom, RUBBER_LOW)

        def F_in(p):
            head = smin(sell(p, (-8, -2, 0), (110, top, 91), 2.15), capsule(p, (-12, -50, 0), (-30, -260, 0), 84), 30)
            return smin(head, sell(p, *chin, 2.2), 26)
        In = self.lining(F_in, bottom, port, size=size)
        pad(self.mi, In, self.S.side(spline([(20, -34), (42, -56), (34, -82), (2, -93), (-34, -86), (-46, -56), (-16, -28)], True)), 10, 14, hmax=22, turn=30, size=30)
        if strap: self.chin_strap([(6, -88, 86), (16, -104, 78), (31, -119, 60), (43, -129, 31), (46, -131.5, 0)], 21, ring_at=0.42)
        return In

    def inside_open(self, bottom, size=44, r=(110, 116.5, 90), rim=None, pads=True):
        """Inside of a half shell: edge trim, lining, brow, side and crown pads."""
        bead(self.mi, bottom, rim or RUBBER_LOW); F_in = lambda p: smin(sell(p, (-8, -2, 0), r, 2.12), capsule(p, (-12, -40, 0), (-20, -260, 0), 86), 24)
        In = self.lining(F_in, bottom, None, size=size, dy=4.0, bulge=4.0); S = self.S
        if pads:
            k = dict(hmax=26, turn=36, size=36)
            pad(self.mi, In, S.cyl(round_poly([(0, 82), (66, 80, 14), (98, 68, 10), (96, 54, 8), (0, 61)], closed=False)), 5.5, 8, closed=False, into=S.cyl([(30, 71)])[0], **k)
            pad(self.mi, In, S.side(spline([(28, 44), (24, 74), (-52, 70), (-60, 30), (-20, 26)], True)), 5.5, 9, **k)
            pad(self.mi, In, S.top(round_poly([(46, 0), (42, 13, 8), (-70, 13, 8), (-74, 0)], closed=False)), 5.5, 7, closed=False, into=S.top([(0, 4)])[0], **k)
        return In

    def y_straps(self, front, rear, div, w=15.0, buckle=0.62, low=None):
        """Chin straps of an open helmet: Y with divider below the ear, buckle under the jaw on the right side."""
        z = lambda x, y: math.sqrt(max(0.0, 1 - ((x + 10) / 100) ** 2 - ((y + 10) / 117.5) ** 2)) * 77.5 + 5; M = self.mi; g = lambda *pts: [(x, y, z(x, y)) for x, y in pts]
        lerp = lambda a, b, t, bow=0: (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t + bow)
        for a, o in ((front, 1.2), (rear, 13.0)): hug_strap(M, F_strap, g(a, lerp(a, div, .35), lerp(a, div, .7), div), (o, 1.2), w, 1.4, 6)          # the rear leg passes over the temple tip of glasses
        P, N = hug_strap(M, F_strap, g(div) + (low or [(div[0] + 8, -86, 66), (div[0] + 17, -110, 52), (div[0] + 29, -127, 27), (div[0] + 36, -133, 0)]), 1.2, w, 1.4, 9, mid_end=True)
        d, n = hug(F_strap, g(div), 3.2); T = unit(np.array([[-.12, 1, 0.0]])); T = unit(T - n * np.sum(T * n)); prism(M, d[0] + n[0] * 0.6, np.cross(T[0], n[0]), T[0], round_poly([(-10, 11), (10, 11), (12, -2), (7, -11), (-7, -11), (-12, -2)], 3), 3.2, 0.8)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); f = lambda A, s: np.array([np.interp(s * L[-1], L, A[:, i]) for i in range(3)]); c, n = f(P, buckle), unit(f(N, buckle)); T = unit(f(P, buckle + .04) - f(P, buckle - .04)); W = np.cross(n, T)
        prism(self.mc2, c + n * 2.2, W, T, round_poly([(-11, -17), (11, -17), (11, -5), (13, 0), (11, 5), (9, 17), (-9, 17), (-11, 5), (-13, 0), (-11, -5)], 2.2), 6.5, 1.2)
        return P, N

    def retention(self, y=-40, dial=-58, x=-34):
        """Cradle of the fit system: band around the back of the head and the dial below the shell."""
        z = lambda x, y: math.sqrt(max(0.0, 1 - ((x + 10) / 100) ** 2 - ((y + 10) / 117.5) ** 2)) * 77.5 + 5
        hug_strap(self.mi, F_head, [(x - 36, 2, z(x - 36, 2)), (x - 50, -22, z(x - 50, -22)), (-98, y - 8, 34), (-104, dial + 6, 0)], 4.0, 15, 2.2, 8, mid_end=True, strip='grain')
        p, n = hug(F_head, [(-104, dial, 0)], 5.0); prism(self.mc2, p[0] + n[0] * 1.0, (0, 0, 1), np.cross(n[0], (0, 0, 1)), round_poly([(-22, -13), (22, -13), (26, 6), (16, 20), (-16, 20), (-26, 6)], 7), 3.0, 0.8); knurled(self.mc2, p[0] + n[0] * 2.4, n[0], 13.0, 7.5, 12)

    def chin_strap(self, pts, w, ring_at=None, t=1.8, n=6, buckle=None):
        """Webbing under the chin (right half, mirrored later), double D-ring on the right side."""
        P = np.asarray(pts, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); f = np.linspace(0, 1, n) * L[-1]
        from scipy.interpolate import CubicSpline
        c = CubicSpline(L, P, bc_type=('not-a-knot', (1, [0, 0, -1.0]))); Q = c(f); T = unit(c(f, 1)); k = F_strap(Q) < 2.4; Q[k] = hug(F_strap, Q[k], 2.4)[0] if k.any() else Q[k]; X = np.array([1.0, 0, 0]); W = unit(X - T * (T @ X)[:, None]); N = np.cross(W, T); N *= np.sign(np.sum(N * [0, -1, 0.6], 1))[:, None]; Q[-1, 2] = 0
        ribbon(self.mi, Q, N, w, t, side=W)
        if buckle:
            q, d = c(buckle * L[-1]), unit(c(buckle * L[-1], 1)); w1 = unit(X - d * (d @ X)); nn = np.cross(w1, d); nn, d = (nn, d) if nn @ [0, -1, 0.6] > 0 else (-nn, -d)
            prism(self.mc2, q + nn * 2.6, w1, d, round_poly([(-w * .62, -15), (w * .62, -15), (w * .62, -4), (w * .72, 2), (w * .5, 15), (-w * .5, 15), (-w * .72, 2), (-w * .62, -4)], 3), 6.0, 1.2)
        if ring_at is not None:
            for k, (g, tilt) in enumerate(((0.0, 0.35), (0.055, 0.6))):
                s = (ring_at + g) * L[-1]; q, d = c(s), unit(c(s, 1)); w1 = unit(X - d * (d @ X)); nn = np.cross(w1, d); nn *= np.sign(nn @ [0, -1, 0.6]); dring(self.mc2, q + nn * (2.2 + k), w1, unit(d * math.cos(tilt) + nn * math.sin(tilt)), w + 7, 15, 1.7, 4)

    # ---- fine detail that needs no triangles
    def groove(self, q, mm=1.0, depth=0.55, px=None, closed=False):
        """Panel gap along a line on the shell (or on another chart px): pressed into the normal map, dark at the bottom."""
        P = self.paint; f = px or self.tq; g = getattr(self, 'gap', None)
        if g is None: g = self.gap = Image.new('L', (P.size * 4, P.size * 4), 0)
        q = f(np.asarray(q, float)); q = np.vstack([q, q[:2]]) if closed else q; k = self.K / 2.36 if px is None else np.linalg.norm(np.diff(px(np.array([[0., 0], [1, 0]])), axis=0))
        im = Image.new('L', g.size, 0); ImageDraw.Draw(im).line([tuple(t) for t in q * 4], fill=int(255 * depth), width=max(3, int(round(mm * k * 4))), joint='curve'); self.gap = Image.fromarray(np.maximum(np.asarray(g), np.asarray(im)))

    def edge_groove(self, ol, off=10.0, mm=1.1, depth=0.55, cut=None):
        """Panel gap that follows an edge of the shell at a distance."""
        q = ol.qoff(off); q = q if cut is None else q[cut(self.B.P(q))]; self.groove(q, mm, depth, closed=ol.closed)

    def press(self):
        g = getattr(self, 'gap', None)
        if g is None: return
        a = np.asarray(g.resize((self.paint.size,) * 2, Image.BOX), np.float32) / 255; P = self.paint; P.h = P.h - a; P.mm = getattr(P, 'mm', None) or 2.36 / self.K; P.occ = getattr(P, 'occ', 1.0) * (1 - .75 * np.clip(a * 1.6, 0, 1))

    def topo(self, chan, inside_q=None, step=.16, w=.10, scale=60, seed=5, rough=None, cut=''):
        """Contour lines like on a hiking map, in one colour, inside a polygon of the shell. cut: channels where they stop."""
        from gear_head_tex import noise
        P = self.paint; n = P.size * 2; z = noise((n, n), scale * 2, seed) + .35 * noise((n, n), scale * .8, seed + 1); gy, gx = np.gradient(z); g = np.hypot(gx, gy) + 1e-4; t = np.abs((z / step) % 1 - .5) * step / g; A = np.clip((1 / (2 * w * 10) * 2.2 - t) + .5, 0, 1)
        m = Image.new('L', (n, n), 255 if inside_q is None else 0)
        if inside_q is not None: ImageDraw.Draw(m).polygon([tuple(t) for t in self.tq(inside_q) * 2], fill=255)
        yy, xx = np.mgrid[0:n, 0:n] / 2.0; A = A * (np.asarray(m) / 255.) * (np.hypot(xx - self.CX, yy - self.CY) < 91.5 * self.K)
        for c in cut: A = A * (1 - np.asarray(P.ch[c].resize((n, n), Image.BOX), np.float32) / 255)
        P.field(chan, A)

    def halftone(self, chan, q0, q1, r0=1.0, r1=.12, pitch=3.4, box=None, cut=''):
        """Dots that shrink from the line through q0 towards q1 (domain points), inside the polygon box."""
        P = self.paint; a, b = self.tq([q0])[0], self.tq([q1])[0]; k = self.K / 2.36; d = b - a; L = np.hypot(*d); d = d / L; e = np.array([-d[1], d[0]]); p = pitch * k; pg = self.tq(box); lo, hi = pg.min(0), pg.max(0); C = (lo + hi) / 2; R = np.hypot(*(hi - lo)) / 2; m = int(R / p) + 2; dr = ImageDraw.Draw(P.ch[chan]); S = P.ss
        i, j = np.meshgrid(np.arange(-m, m + 1), np.arange(-2 * m, 2 * m + 1), indexing='ij'); X = C + d * ((i + .5 * (j % 2)) * p)[..., None] + e * (j * p * .5)[..., None]; X = X.reshape(-1, 2); X = X[inside(pg, X)]; t = (X - a) @ d / L; rr = (r0 + (r1 - r0) * np.clip(t, 0, 1)) * p * .52; k_ = (t > -.02) & (t < 1.0); block = {c: np.asarray(P.ch[c]) for c in cut}
        for (x, y), rad in zip(X[k_] * S, rr[k_] * S):
            if any(block[c][int(np.clip(y, 0, P.size * S - 1)), int(np.clip(x, 0, P.size * S - 1))] > 127 for c in cut): continue
            dr.ellipse([x - rad, y - rad, x + rad, y + rad], fill=255)

    def label(self, tag, c=(0, 0), h=16.0, ink='G', paper=None):
        """Warning label on a lettering island: triangle with exclamation mark, headline and lines of small print."""
        P = self.paint; tf = self.patch_tf(tag); w = h * 1.9; x0, y0 = c[0] - w / 2, c[1] - h / 2; B_ = lambda a, b, u, v: np.array([(x0 + a * w, y0 + b * h), (x0 + u * w, y0 + b * h), (x0 + u * w, y0 + v * h), (x0 + a * w, y0 + v * h)])
        P.poly(ink, B_(0, 0, 1, 1), 255, tf); P.poly(ink, B_(.02, .035, .98, .965), 0, tf); P.poly(ink, B_(.02, .70, .98, .965), 255, tf); P.text(ink, 'DİKKAT', (x0 + .60 * w, y0 + .815 * h), h * .14, tf=tf, val=0)
        tr = lambda s, dy=0: np.array([(x0 + .17 * w - s, y0 + .74 * h + dy), (x0 + .17 * w + s, y0 + .74 * h + dy), (x0 + .17 * w, y0 + .74 * h + s * 1.7 + dy)]); P.poly(ink, tr(h * .115), 0, tf)
        for i, u in enumerate((.93, .86, .90, .72, .88)): P.poly(ink, B_(.07, .57 - i * .115, u, .62 - i * .115), 255, tf)

    def logo(self, tag, s, c, h, ink='G', kind='', stretch=1.0):
        """Invented small makers' marks: name with a peak, a box or a bar."""
        from gear_head_tex import text_polys
        P = self.paint; tf = self.patch_tf(tag); w = text_polys(s, .18, .13)[1] * h * stretch; c = np.asarray(c, float)
        if kind == 'box': P.poly(ink, c + np.array([(-w / 2 - .45 * h, -.85 * h), (w / 2 + .75 * h, -.85 * h), (w / 2 + .95 * h, .85 * h), (-w / 2 - .25 * h, .85 * h)]), 255, tf); P.text(ink, s, c, h, tf=tf, val=0, stretch=stretch); return
        P.text(ink, s, c, h, tf=tf, stretch=stretch); x = c[0] - w / 2 - h * .95
        if kind == 'peak': P.poly(ink, np.array([(x - .9 * h, -.5 * h), (x - .15 * h, .62 * h), (x + .18 * h, .1 * h), (x + .34 * h, .3 * h), (x + .75 * h, -.5 * h)]) + [0, c[1]], 255, tf)
        if kind == 'bar': P.poly(ink, np.array([(-w / 2 - .1 * h, -.95 * h), (w / 2 + .1 * h, -.95 * h), (w / 2 + .14 * h, -.75 * h), (-w / 2 - .06 * h, -.75 * h)]) + c, 255, tf)

    # ---- graphics: everything is drawn with points (s, y) of the unrolled shell (B.cyl) or any other view f
    def zone(self, chan, q, rough=None):
        """Fills a domain polygon with colour 0 ('-') or 1..3 ('R', 'G', 'B') and covers whatever was painted there before."""
        for c in 'RGB': self.fill(c, q, None, 255 if c == chan else 0)
        if rough is not None: self.fill('rough', q, None, int(rough * 255))

    def blade(self, chan, pts, rough=None, f=None):
        """Sharp panel with straight edges in the view f (default: unrolled shell)."""
        self.zone(chan, (f or self.B.cyl)(round_poly(pts, 0)), rough)

    def flat(self, chan, px, rough=None):
        """The same on a flat chart (peaks): px = atlas points."""
        for c in 'RGB': self.paint.poly(c, px, 255 if c == chan else 0)
        if rough is not None: self.paint.poly('rough', px, int(rough * 255))

    def speed(self, chan, a, b, n=6, gap=4.0, w=2.2, taper=.25, stagger=.16, f=None, rough=None):
        """Fading speed lines from the edge a = (p0, p1) along the direction b: they get thinner and shorter towards p1."""
        p0, p1, d = (np.asarray(t, float) for t in (*a, b)); L = np.linalg.norm(p1 - p0); m = max(2, int(L / gap)) if n is None else n; e = (p1 - p0) / L; g = L / m
        for i in range(m):
            t = i / max(1, m - 1); q = p0 + e * g * (i + .5); h = w * (1 - (1 - taper) * t) / 2; l = d * (1 - stagger * (i % 3) - .35 * t); self.blade(chan, [q - e * h, q + l - e * h * .12, q + l + e * h * .12, q + e * h], rough, f)

    def weave(self, tow=6):
        """Bare carbon wherever the paint shows colour 1."""
        P = self.paint; P.mm = 2.36 / self.K; M = P.mask()[..., :3]; P.carbon(M[..., 0] * (1 - M[..., 1]) * (1 - M[..., 2]), tow)

    # ---- finish
    def ao_chart(self, surf, px, lo, hi, step, occ, rays=56, dist=80.0, box=None, inv=None, lift=0.8):
        """Ambient occlusion of a chart, sampled on the surface itself: px maps domain -> atlas pixels (axis-aligned), stored in self.ao."""
        gx, gy = np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step); G = np.stack(np.meshgrid(gx, gy, indexing='ij'), -1).reshape(-1, 2); keep = inv(G) if inv else np.ones(len(G), bool)
        val = np.full(len(G), np.nan); val[keep] = point_ao(surf.P(G[keep]), surf.N(G[keep]), occ, rays, dist, lift); V = val.reshape(len(gx), len(gy)); from scipy import ndimage as nd
        idx = nd.distance_transform_edt(np.isnan(V), return_distances=False, return_indices=True); V = V[tuple(idx)]; V = nd.gaussian_filter(V, 0.6)
        n = self.ao.shape[0]; yy, xx = np.mgrid[0:n, 0:n]; p0, p1 = px(np.array([[0., 0]]))[0], px(np.array([[1., 0], [0, 1.]])) ; A = np.stack([p1[0] - p0, p1[1] - p0], 1); q = (np.stack([xx.ravel() + .5, yy.ravel() + .5], 1) - p0) @ np.linalg.inv(A).T
        i = (q - [gx[0], gy[0]]) / step; m = np.all((i > -1.5) & (i < [len(gx) + .5, len(gy) + .5]), axis=1)
        if box is not None: m &= np.all((q >= box[0]) & (q <= box[1]), axis=1)
        out = self.ao.ravel(); out[m] = nd.map_coordinates(V, i[m].T, order=1, mode='nearest'); self.ao = out.reshape(n, n); return gx, gy, V

    def finish(self, ao=True, rays=64, dist=70.0, floor=0.12, gamma=1.0):
        """Mirrors the half, bakes ambient occlusion (texture for the painted outside, vertex colours for everything else)."""
        self.press(); self.seam(rim=not self.rimmed); full = lambda h: Mesh().merge(h).merge(h.mirrored(self.flip)).clean()
        o, i = self.m.clean().orient(), self.mi.clean().orient(); O, I = full(o).merge(self.mc.clean().orient()), full(i).merge(self.mc2.clean().orient()); self.ao = np.ones((1024, 1024), np.float32); Li = full(self.ml.clean().orient()) if len(self.ml.F) else None
        if ao:
            from scipy import ndimage as nd
            dom = Domain(self.poly, []); thetas = lambda G: dom(G) & (np.hypot(G[:, 0], G[:, 1]) <= 90.0)
            gx, gy, V = self.ao_chart(self.R, self.tq, (-91, -66), (91, 91), 1.5, [O], inv=thetas, dist=dist)
            for surf, px, lo, hi, step in self.charts: self.ao_chart(surf, px, lo, hi, step, [O], dist=dist, box=(lo, hi), lift=2.4)
            for tag, out, ori, u, v, r, mid in self.patches:       # lettering islands take over the occlusion of their place
                w = int(60 * r[2]); yy, xx = np.mgrid[max(0, int(r[1]) - w):min(1024, int(r[1]) + w), max(0, int(r[0]) - w):min(1024, int(r[0]) + w)]; k = self.patch_box.get(tag)
                if k: s = (xx >= k[0]) & (xx < k[2]) & (yy >= k[1]) & (yy < k[3]); xx, yy = xx[s], yy[s]
                X = ori + ((xx.ravel() + .5 - r[0]) / r[2])[:, None] * u - ((yy.ravel() + .5 - r[1]) / r[2])[:, None] * v; q = self.B.q(X); self.ao[yy.ravel(), xx.ravel()] = nd.map_coordinates(V, ((q - [gx[0], gy[0]]) / 1.5).T, order=1, mode='nearest')
            for M, occ in ((O, ()), (I, (O,)), (Li, (O,))):
                if M is None: continue
                T = np.array(M.T); sh = np.isin(T, ['sh'] + [p[0] for p in self.patches]); vs = np.zeros(len(M.P), bool); vs[np.unique(M.F[~sh])] = True; vs2 = np.zeros(len(M.P), bool); vs2[np.unique(M.F[sh])] = True
                a = vertex_ao(M, occ, rays, dist, mask=vs & ~vs2); M.C = M.C * (floor + (1 - floor) * a[:, None] ** gamma)
        self.mesh = O.merge(I)
        if Li is not None: self.mesh.merge(Li)
        return self.mesh


RUBBER = [(4.6, 0.1, -35), (2.6, 2.0, 12), (-2.2, 0.6, 84), (-2.2, -5.0, 92)]                          # U-shaped edge trim
RUBBER_LOW = [(4.2, 0.1, -35), (2.2, 1.6, 14), (-2.0, 0.2, 84), (-2.0, -5.0, 92)]
