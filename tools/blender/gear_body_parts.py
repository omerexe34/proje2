"""Building blocks of the body gear that paint and model at the same time: padded panels, hard plates, straps, tubes, bottles."""
from gear_body_base import *
from gear_body_tex import Atlas


def sym(half, r=4.0):
    """Closed outline from its right half (top centre ... bottom centre), corners rounded: points (u, v) or (u, v, radius)."""
    h = [tuple(p) if len(p) > 2 else (*p, r) for p in half]; left = [(-a, b, c) for a, b, c in h[::-1] if abs(a) > 1e-6]; return ccw(round_poly(h + left, r))


def side_(p, s, r=4.0):
    """Outline with corner radii, on the right (s = 1) or mirrored to the left (-1)."""
    return ccw(flip(round_poly(p, r), s))


def vent(a, b, w0, w1=None, s=1, c=.3):
    """Sharp-edged slot between two points: 4 corners, the outer lower one cut off."""
    a, b = np.asarray(a, float), np.asarray(b, float); w1 = w0 if w1 is None else w1; d = b - a; l = np.linalg.norm(d); d = d / l; n = np.array([-d[1], d[0]]); k = w1 * c
    return ccw(flip([a - n * w0 / 2 + d * w0 * c, b - n * w1 / 2 - d * k, b - n * (w1 / 2 - k), b + n * w1 / 2, a + n * w0 / 2, a - n * (w0 / 2 - w0 * c)], s))


def flip(q, s):
    q = np.asarray(q, float) * [s, 1]; return q


def grown(q, mm): return inset(thin(ccw(q), 7, 14), -mm)


class Item:
    """Collects the parts of one item and paints its charts."""
    def __init__(self, A, sh='torso'):
        self.A, self.sh, self.parts = A, sh, []

    def part(self, *a, **k): p = Part(*a, **k); self.parts.append(p); return p

    # ---- soft panel: spacer fabric or foam with bound, stitched rim
    def panel(self, chart, side, out, h=5.0, base=-6.0, rim=1, fabric='airmesh', code='k', size=58.0, bind=9.0, prof=None, hmax=40, turn=40, sh=None, k=1.0, extra=(), **kw):
        A = self.A; im = A.fill(chart, grown(out, 5), code, 0.85); A.clear(im); getattr(A, fabric)(im) if fabric else None; q = thin(ccw(out), 5, 12)
        if bind: b = A.line(chart, q, bind, rim, 0.0, 0.8, True); self.clear(b); A.knit(b, 1.3, 0.10); A.stitch(chart, inset(q, bind / 2 - 1.2), 'k' if rim != 'k' else 1)
        o, pts = thin(ccw(out), hmax, turn), None
        if (sh or self.sh) == 'torso' and side != 'ang':           # shoulder straps: short edges and a row of points in the middle, so that they bend round
            n = np.roll(o, -1, 0); o = np.vstack([a + (b - a) * np.linspace(0, 1, (int(np.linalg.norm(b - a) / 22) if min(a[1], b[1]) > 478 and abs(a[0] - b[0]) < 95 else 0) + 2)[:-1, None] for a, b in zip(o, n)])
            pts = [(s * (x + d), y) for s in (1, -1) for x, y in ((130, 479), (148, 486), (166, 493), (184, 500), (201, 507)) for d in (-14, 5)] + [(s * x, y) for x, y in extra for s in ((1, -1) if x else (1,))]
        p = self.part(sh or self.sh, side, **kw); plate(p, o, h, base, size=size, uv=A.uv(chart), prof=prof or [(4.5, 0.0), (0.0, 3.6)], pts=pts, raw=True); p.K *= k; return p

    def clear(self, im): self.A.clear(im)

    # ---- hard plate: painted plastic with groove, screws, vents
    def plate(self, chart, side, out, h, code=0, base=0.0, holes=(), slots=(), rough=0.36, groove=5.0, bevel=2.2, size=46.0, lines=(), rigid=0.6, wear=26, seed=1, sh=None, hmax=36, turn=38, tex='grain', prof=None, uv=None, shade=True, fields=(), pts=None, **kw):
        """fields: moulded steps [(outline, mm, chamfer)] in the mesh; finer relief is painted with A.field afterwards."""
        A = self.A; g = grown(out, 1.4)
        if shade: A.shade(chart, [out])
        im = A.fill(chart, g, code, rough); self.clear(im)
        if tex: getattr(A, tex)(im)
        if groove: A.line(chart, inset(thin(ccw(out), 5, 12), groove), 1.1, None, -0.55, None, True)
        if wear: A.wear(chart, g, seed, wear)
        for q in slots: self.slot(chart, q)
        for q in holes: self.floor(chart, q)
        p = self.part(sh or self.sh, side, rigid=rigid, **kw); plate(p, out, h, base, bevel, holes, lines, size, hmax, turn, uv or A.uv(chart), prof, pts=pts, fields=fields); return p

    def slot(self, chart, q, code='k', deep=2.6):
        """Painted recess (vent that is too small for real walls)."""
        A = self.A; im = A.fill(chart, q, code, 0.85); self.clear(im); A.lift(im, -deep, 0.9); o, a = A.loc(im, 1); A.occ[o] *= 1 - 0.45 * a; return im

    def floor(self, chart, q):
        """What is seen through a real vent: shaded spacer fabric."""
        A = self.A; im = A.fill(chart, inset(ccw(q) if len(q) < 8 else thin(ccw(q), 4, 15), 0.9), 'k', 0.9); self.clear(im); A.airmesh(im, 4.0, 0.8, 0.45); o, a = A.loc(im, 1); A.occ[o] *= 1 - 0.40 * a

    # ---- straps
    def web(self, side, path, w, h, n=8, t=1.8, buckle_at=None, bang=0.0, sh=None, rigid=0.0, ends=True, weights=None, bw=None, small=False):
        weights = weights or (lambda q: shell('torso', WEAR[0]).weights(q, side, True)) if (sh or self.sh) == 'torso' else weights
        p = self.part(sh or self.sh, side, 'BLACK', rigid=rigid, weights=weights); ribbon(p, path, w, h, t, n, ends=ends)
        if buckle_at is not None: b = self.part(sh or self.sh, side, 'BLACK', rigid=1.0, weights=weights); (clip if small else buckle)(b, buckle_at[:2], bang, bw or w, w * 1.55, buckle_at[2])
        return p

    def elastic(self, sh, v, a0, a1, w, h, n=12, t=1.6, weights=None, row=0, k=1.36, dv=0.0):
        """Printed elastic strap around a limb, angles in degrees (through 180 = behind). Its print comes from the chart 'st'."""
        a = np.linspace(a0, a1, 40); path = np.c_[a, v + dv * np.sin((a - a0) / (a1 - a0) * math.pi)]; A = self.A; f = A.uv('st'); L = abs(a1 - a0); p = self.part(sh, 'ang', 'PAINT', weights=weights)
        c = path; s = np.linspace(0, 1, n + 1); C = np.stack([np.interp(s, np.linspace(0, 1, 40), c[:, i]) for i in (0, 1)], 1); g = 0; m = n + 1; hh = np.interp(s, np.linspace(0, 1, len(np.atleast_1d(h))), np.atleast_1d(h)); U = lambda x: f(np.stack([(s - .5) * min(L * k, 236) + 120, np.full(m, 2 + 30 * row + 26 * x)], 1))
        up, lo = C + [0, w / 2], C - [0, w / 2]
        for (Q1, H1, u1, Q2, H2, u2, k1, k2) in ((lo, hh + t, 0.03, up, hh + t, .97, 1, 1), (up, hh + t, .97, up - [0, .4], hh - 1.5, 1, 1, .6), (lo + [0, .4], hh - 1.5, 0, lo, hh + t, .03, .6, 1)):
            F = []; sg = 1 if a1 > a0 else -1
            for i in range(n): F += [(i, i + 1, m + i), (i + 1, m + i + 1, m + i)][:: 1]
            F = np.array(F); F = F if sg > 0 else F[:, ::-1]; p.add(np.vstack([Q1, Q2]), np.r_[H1, H2], np.vstack([U(u1), U(u2)]), F, g, np.r_[np.full(m, k1), np.full(m, k2)]); g += 1
        return p

    # ---- sleeve around a limb
    def tube(self, sh, chart, rows, n=20, k=1.36, weights=None):
        """rows: [(v, h, brightness)] from top to bottom; angles -180 .. 180."""
        p = self.part(sh, 'ang', weights=weights); a = np.linspace(-180, 180, n + 1); f = self.A.uv(chart); Q, H, K, F = [], [], [], []
        for v, h, b in rows: Q.append(np.c_[a, np.full(n + 1, v) if not callable(v) else v(a)]); H.append(np.full(n + 1, float(h))); K.append(np.full(n + 1, float(b)))
        for i in range(len(rows) - 1):
            for j in range(n): q = (i * (n + 1) + j, i * (n + 1) + j + 1, (i + 1) * (n + 1) + j + 1, (i + 1) * (n + 1) + j); F += [(q[0], q[3], q[1]), (q[1], q[3], q[2])] if (i + j) % 2 else [(q[0], q[3], q[2]), (q[0], q[2], q[1])]
        Q = np.vstack(Q); o = p.add(np.c_[Q[:, 0], Q[:, 1]], np.concatenate(H), f(np.c_[Q[:, 0] * k, Q[:, 1]]), F, 0, np.concatenate(K)); w = Q[:, 0] > 179.9; p.Q[o:][w, 0] = 180.0; p.wrap = True; return p

    # ---- turned part lying on the body
    def cyl(self, side, c, ang, h0, prof, segs=10, uv=None, sh=None, rigid=1.0, mat='PAINT', phase=0.0, caps=(True, True), **kw):
        """prof: [(position along the axis, radius)] ; None starts a new smooth group. uv(t, phi) in chart units."""
        p = self.part(sh or self.sh, side, mat, rigid=rigid, **kw); a = ang * RAD; d = np.array([math.cos(a), math.sin(a)]); e = np.array([-d[1], d[0]]); ph = np.linspace(0, 2 * math.pi, segs + 1) + phase; g, grp = 0, [[]]
        for x in prof:
            if x is None: grp.append([]); continue
            grp[-1].append(x)
        for G in grp:
            Q, H, U = [], [], []
            for t, r in G: Q.append(np.asarray(c) + d * t + e * (np.cos(ph) * r)[:, None]); H.append(h0 + np.sin(ph) * r); U.append(uv(np.full(segs + 1, t), np.degrees(ph - phase)))
            F = [f for i in range(len(G) - 1) for j in range(segs) for f in ((i * (segs + 1) + j, (i + 1) * (segs + 1) + j, i * (segs + 1) + j + 1), (i * (segs + 1) + j + 1, (i + 1) * (segs + 1) + j, (i + 1) * (segs + 1) + j + 1))]
            if len(G) > 1: p.add(np.vstack(Q), np.concatenate(H), np.vstack(U), F, g); g += 1
            else: s = 1 if G is grp[-1] else -1; p.add(Q[0][:-1], H[0][:-1], uv(np.full(segs, G[0][0]) + np.sin(ph[:-1]) * G[0][1] * .5, np.degrees(np.cos(ph[:-1])) * .3 + 180), [(0, j, j + 1) if s < 0 else (0, j + 1, j) for j in range(1, segs - 1)], g); g += 1
        return p


def slot_poly(c, l, w0, w1=None, ang=0.0, r=2.5):
    """Tapered rounded slot, long axis turned by ang."""
    w1 = w0 if w1 is None else w1; return local(c, ang)(round_poly([(-l / 2, -w0 / 2), (l / 2, -w1 / 2), (l / 2, w1 / 2), (-l / 2, w0 / 2)], min(r, w0 * .45, w1 * .45)))
