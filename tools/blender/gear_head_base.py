"""Shared scaffolding of the helmets: head shape, paint atlas, shell assembly, interior, trims, straps."""
from gear_head_parts import *
from gear_head_tex import Paint

# The head everybody wears the gear on (contract: skull 200 x 155 x 235 mm, centre 10 mm below and behind the origin, neck radius 60 mm).
SKULL_C, SKULL_R = np.array([-10.0, -10, 0]), np.array([100.0, 117.5, 77.5])


def F_skull(p):
    return sell(p, SKULL_C, SKULL_R, 2.0)


def F_neck(p, r=60.0):
    return capsule(p, (-20, -60, 0), (-52, -240, 0), r)


def se2(x, z, rx, rz, n):
    """Distance-like 2D superellipse."""
    a, b = np.abs(x) / rx, np.abs(z) / rz; s = a ** n + b ** n + 1e-12; g = s ** (1 / n); f = s ** (1 / n - 1)
    return (g - 1) / (np.hypot(f * a ** (n - 1) / rx, f * b ** (n - 1) / rz) + 1e-9)


class Helm:
    """One helmet under construction: only the right half is modelled, `finish` mirrors it."""
    K, CX, CY = 4.9, 446.0, 446.0                          # atlas: px per degree of the side fisheye, its centre

    def __init__(self, name, F, c=(0, -10, 0), step=0.45, rough=0.3):
        self.name, self.m, self.mi, self.B = name, Mesh(), Mesh(), Dome(F, c, step=step); self.R = Relief(self.B); self.charts = []      # m: outside, mi: trims and inside
        self.mc, self.thru = Mesh(), []                    # mc: parts on the centre line (not mirrored); thru: holes that go right through the lining
        self.holes, self.cross, self.lines, self.patches, self.flip = [], [], [], [], {}
        self.paint = Paint(1024, 4, rough=rough)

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
        self.paint.poly(chan, self.tq(q), val)
        if rough is not None: self.paint.poly('rough', self.tq(q), int(rough * 255))
        if metal is not None: self.paint.poly('metal', self.tq(q), int(metal * 255))

    def line(self, chan, q, mm, val=255):
        self.paint.stroke(chan, self.tq(q), mm * self.K / 2.36, val)

    def mark(self, chan, q0, size, ang=0.0, under=0, rough=None, squash=1.0):
        f = self.B.local(q0, ang); self.paint.mark(chan, (0, 0), size, 0, lambda p: self.tq(f(p)), squash, under)
        if rough is not None: self.paint.mark('rough', (0, 0), size, 0, lambda p: self.tq(f(p)), squash, int(0.5 * 255))

    # ---- features
    def vent(self, outline, closed=True, **k):
        k.setdefault('hmax', 18.0); k.setdefault('turn', 62.0); k.setdefault('ledge', 0)
        q0, ol = vent(self.m, self.R, outline, self.uv, closed=closed, **k); (self.holes if closed else self.cross).append(q0)
        return ol

    def patch(self, tag, outline, frame, rect, mid=False):
        """Area with its own readable island (lettering). outline: dense polygon in q (open line if it crosses the centre); frame: (origin, u, v) in 3D;
        rect: (px x, px y of the island centre, px per mm)."""
        o, u, v = (np.asarray(t, float) for t in frame); u = unit(u); v = unit(v - u * (u @ v)); self.patches.append((tag, np.asarray(outline, float), o, u, v, rect, mid))
        self.flip[tag] = (2 * rect[0] / 1024, 0.0)

    def patch_tf(self, tag):
        """Drawing transform (mm in the patch plane -> atlas px)."""
        r = next(p for p in self.patches if p[0] == tag)[5]; return lambda p: np.stack([r[0] + p[:, 0] * r[2], r[1] - p[:, 1] * r[2]], 1)

    def close_shell(self, bottom, port=None, size=22.0, bend=None, extra=(), bead_s=2.0):
        """Trims the shell with the bottom edge and the port (Outline objects), all vents, rails and patches, and adds it to the mesh."""
        cr = ([port.q] if port is not None else []) + self.cross; poly, idx = half_poly(self.R, bottom.q, cr, h=size * 0.8, turn=14)
        self.poly = poly; edges = [(poly, False)] + [(h, True) for h in self.holes]
        ln = clip_lines(self.R.rails() + [np.asarray(l) for l in self.lines] + list(extra), edges, self.R); polys = []
        for tag, out, *_, mid in self.patches:
            ol = Outline(self.R, out, not mid, hmax=size, turn=60, nmin=4, into=None); q = np.vstack([ol.q, ol.q[:1]]) if not mid else ol.q; ln.append(q); polys.append(out)
        q, X, N, F, _ = tri_mesh(self.R, poly, self.holes, ln, size=size, bend=bend); c = q[F].mean(1); left = np.ones(len(F), bool)
        for (tag, out, o, u, v, r, mid) in self.patches:
            pg = out if not mid else np.vstack([out, out[-1] * 1.4, out[0] * 1.4]); k = inside(pg, c); left &= ~k
            d = X - o; U = np.stack([(r[0] + d @ u * r[2]) / 1024, (r[1] - d @ v * r[2]) / 1024], 1); self.m.add(X, N, F[k], 'PAINT', U, None, tag)
        self.m.add(X, N, F[left], 'PAINT', self.uv(q), None, 'sh'); self.shell_tris = len(F)
        return poly

    # ---- interior
    def lining(self, F_in, bottom, port=None, dy=6.0, port_dy=(5.0, 4.0), port_da=5.0, bulge=5.0, size=36.0, start=((-2.0, -5.0), (-2.2, -5.0)), dens=1, bottom_out=0.0, step=0.6):
        """Fabric lining: rolled band from the trims to the cavity, and the cavity itself."""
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
            lp[-1] = S.P(q); uvf = lambda L, a: np.stack([L * k, a * k], 1); ring = loft(None, lp, 'PAD', uvf, np.stack([np.broadcast_to(out, A.shape)] * 4))
            strips(self.mi, ring[1:], 'PAD', False); stitch(self.mi, (A0, An, uvf(fine.L[:len(fine)], 0 * A0[:, 0])), ring[1], 'PAD'); loops[nm] = q
        poly, _ = half_poly(S, loops['b'], [loops['p']] if 'p' in loops else [], h=size * 0.8, turn=26)
        In = Offset(S, 0, flip=True); q, X, N, F, _ = tri_mesh(In, poly, self.thru, size=size, bend=30, relax=8); self.mi.add(X, N, F, 'PAD', q * 2.1 * k); self.In = In
        return In

    # ---- finish
    def ao_chart(self, surf, px, lo, hi, step, occ, rays=56, dist=80.0, box=None, inv=None):
        """Ambient occlusion of a chart, sampled on the surface itself: px maps domain -> atlas pixels (axis-aligned), stored in self.ao."""
        gx, gy = np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step); G = np.stack(np.meshgrid(gx, gy, indexing='ij'), -1).reshape(-1, 2); keep = inv(G) if inv else np.ones(len(G), bool)
        val = np.full(len(G), np.nan); val[keep] = point_ao(surf.P(G[keep]), surf.N(G[keep]), occ, rays, dist); V = val.reshape(len(gx), len(gy)); from scipy import ndimage as nd
        idx = nd.distance_transform_edt(np.isnan(V), return_distances=False, return_indices=True); V = V[tuple(idx)]; V = nd.gaussian_filter(V, 0.6)
        n = self.ao.shape[0]; yy, xx = np.mgrid[0:n, 0:n]; p0, p1 = px(np.array([[0., 0]]))[0], px(np.array([[1., 0], [0, 1.]])) ; A = np.stack([p1[0] - p0, p1[1] - p0], 1); q = (np.stack([xx.ravel() + .5, yy.ravel() + .5], 1) - p0) @ np.linalg.inv(A).T
        i = (q - [gx[0], gy[0]]) / step; m = np.all((i > -1.5) & (i < [len(gx) + .5, len(gy) + .5]), axis=1)
        if box is not None: m &= np.all((q >= box[0]) & (q <= box[1]), axis=1)
        out = self.ao.ravel(); out[m] = nd.map_coordinates(V, i[m].T, order=1, mode='nearest'); self.ao = out.reshape(n, n); return gx, gy, V

    def finish(self, ao=True, rays=64, dist=70.0, floor=0.12, gamma=1.0):
        """Mirrors the half, bakes ambient occlusion (texture for the painted outside, vertex colours for everything else)."""
        full = lambda h: Mesh().merge(h).merge(h.mirrored(self.flip)).clean()
        o, i = self.m.clean().orient(), self.mi.clean().orient(); O, I = full(o).merge(self.mc.clean().orient()), full(i); self.ao = np.ones((1024, 1024), np.float32)
        if ao:
            dom = Domain(self.poly, []); thetas = lambda G: dom(G) & (np.hypot(G[:, 0], G[:, 1]) <= 90.0)
            gx, gy, V = self.ao_chart(self.R, self.tq, (-91, -66), (91, 91), 1.5, [O], inv=thetas, dist=dist)
            for surf, px, lo, hi, step in self.charts: self.ao_chart(surf, px, lo, hi, step, [O], dist=dist, box=(lo, hi))
            from scipy import ndimage as nd
            for tag, out, ori, u, v, r, mid in self.patches:       # lettering islands take over the occlusion of their place
                w = int(60 * r[2]); yy, xx = np.mgrid[max(0, int(r[1]) - w):min(1024, int(r[1]) + w), max(0, int(r[0]) - w):min(1024, int(r[0]) + w)]; k = getattr(self, 'patch_box', {}).get(tag)
                if k: s = (xx >= k[0]) & (xx < k[2]) & (yy >= k[1]) & (yy < k[3]); xx, yy = xx[s], yy[s]
                X = ori + ((xx.ravel() + .5 - r[0]) / r[2])[:, None] * u - ((yy.ravel() + .5 - r[1]) / r[2])[:, None] * v; q = self.B.q(X); self.ao[yy.ravel(), xx.ravel()] = nd.map_coordinates(V, ((q - [gx[0], gy[0]]) / 1.5).T, order=1, mode='nearest')
            for M, occ in ((O, ()), (I, (O,))):
                T = np.array(M.T); sh = np.isin(T, ['sh'] + [p[0] for p in self.patches]); vs = np.zeros(len(M.P), bool); vs[np.unique(M.F[~sh])] = True; vs2 = np.zeros(len(M.P), bool); vs2[np.unique(M.F[sh])] = True
                a = vertex_ao(M, occ, rays, dist, mask=vs & ~vs2); M.C = M.C * (floor + (1 - floor) * a[:, None] ** gamma)
        self.mesh = O.merge(I)
        return self.mesh


RUBBER = [(4.6, 0.1, -35), (2.6, 2.0, 12), (-2.2, 0.6, 84), (-2.2, -5.0, 92)]                          # U-shaped edge trim
RUBBER_LOW = [(4.2, 0.1, -35), (2.2, 1.6, 14), (-2.0, 0.2, 84), (-2.0, -5.0, 92)]
