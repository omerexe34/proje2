"""The helmets as fields (gear_head_sdf.py). Millimetres, game axes, right half. Every helmet returns its parts: shell and peak (paint), liner, meshes, trims (black)."""
from gear_head_sdf import *


def head_room(p, chin=None):
    """Space for the rider's head and neck; the shells keep clear of it."""
    q = np.c_[p[:, :2], np.abs(p[:, 2])]; ab = np.array([-18., -210, 0]); t = np.clip(((q - [-12, -50, 0]) @ ab) / (ab @ ab), 0, 1); neck = np.linalg.norm(q - [-12, -50, 0] - t[:, None] * ab, axis=1) - 84
    return smin(sell(q, (-8, -2, 0), (110, 118, 91), 2.15), neck, 30)


def unroll(p, x0=-12.0, R=135.0):
    """Around the back: (arc from the back centre in mm at radius R, height)."""
    return np.stack([np.arctan2(np.abs(p[:, 2]), -(p[:, 0] - x0)) * R, p[:, 1]], 1)


def grow(poly, d):
    """Convex outline moved outwards by d."""
    q = np.array([c[:2] for c in poly], float); q = q if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) > 0 else q[::-1]; e = np.roll(q, -1, 0) - q; n = np.stack([e[:, 1], -e[:, 0]], 1) / np.linalg.norm(e, axis=1, keepdims=True); m = n + np.roll(n, 1, 0); return [tuple(x) for x in q + m / np.maximum(np.sum(m * n, 1, keepdims=True), .5) * d]


def lines(x, *pts): return np.interp(x, [a for a, _ in pts], [b for _, b in pts])


# ================================================================================================================== yaris
class Yaris:
    """Downhill race helmet: calm one-piece shell with a deep back, ridge around the back, raised crown that ends in a tail, C-shaped chin bar with windows, long peak on two arms."""
    PORT = [(48, 22, 13), (122, 53, 30), (330, 80), (330, 10), (152, -45, 3), (116, -55, 14), (48, -30, 15)]
    WIN1 = [(1, -39.5, 3), (13, -38, 4), (80, -67.5, 3), (75, -73, 3), (51, -81, 5), (18, -70.5, 6)]; WIN2 = [(88, -96.5, 2.5), (112, -84, 3), (121, -101, 4), (113, -112.5, 3)]
    STRUT = [(52, -92), (83, -64), (103, -75), (74, -101)]; AIR = [(62, 82, 4), (86, 78, 4), (99, 68, 4), (74, 65, 4)], [(30, 99, 4), (60, 98, 4), (52, 83, 4), (38, 83, 4)]
    MOUTH = [(8, -66, 3), (30, -66, 4), (50, -76, 4), (42, -88, 4), (8, -95, 3)]
    SLOT_UP = [(24, 49, 5), (121, 84, 4), (141, 82, 3), (76, 45, 5)]; SLOT_LOW = [(38, 12, 4), (86, 1, 8), (126, -35, 3), (102, -34, 8), (56, -18, 6)]
    RIDGE = [(-20, 31), (0, 31), (54, 28), (80, 13), (130, -45), (112, -48, 6), (96, -43, 10), (64, -28, 10), (44, -24, 8), (0, -34), (-20, -34)]
    BOTTOM = ((-150, -72), (-115, -73), (-78, -74), (-55, -80), (7, -94), (81, -118), (152, -145), (200, -150))

    PAINT = ('shell', 'peak'); TRIS = dict(shell=2000, peak=620, liner=620)

    def strip(s, X, part): return np.where(head_room(X) < 2.5, 'pad', 'rubber')

    def weight(s, X, N, part):
        if part == 'liner': return np.full(len(X), .5)
        return np.clip(.55 + .45 * (np.sum(N * unit(X - [-10, 0, 0]), 1) > .2) - .3 * (X[:, 1] < -140), 0, 1)

    def black(s, kit, m):
        from gear_head_build import grille
        F = s.body; m.merge(grille(F, grow(s.WIN1, 3), 'side', 8.0))
        for o, d in ((s.SLOT_UP, 8.0), (s.SLOT_LOW, 8.0)): m.merge(grille(F, grow(o, 3), 'round', d))
        kit.chin_strap([(6, -88, 86), (16, -104, 78), (31, -119, 60), (43, -129, 31), (46, -131.5, 0)], 21, ring_at=0.42)

    def paint(s, X, N, part, k):
        """-> colour mask (n, 3), roughness, relief function"""
        from gear_head_build import mark
        n = len(X); cov = lambda sd: np.clip(.5 - sd * k, 0, 1); S2 = X[:, :2]; U = unroll(X); O = np.where(part == 'shell', s.body(X), 0); R, G, B = np.zeros(n), np.zeros(n), np.zeros(n); sh = part == 'shell'
        R = np.maximum(R, sh * cov(O + 5.0)); R = np.maximum(R, sh * cov(mark(S2, (-46, -34), 15.5)) * (N[:, 2] > .3))          # inner walls, side mark
        x0, n0 = s.pivot(); r = np.linalg.norm(np.cross(X * [1, 1, 1] - x0, n0), axis=1); pk = part == 'peak'; R = np.maximum(R, pk * cov(r - 10.0)); R = np.maximum(R, pk * cov(s.peak_top(X) + 1.5))
        keel = np.maximum(np.maximum(np.abs(U[:, 0]) - lines(U[:, 1], (-60, 9), (30, 19)) + .8, U[:, 1] - 29), -42 - U[:, 1]); G = sh * (X[:, 0] < -90) * cov(keel) * cov(-O - 9) * cov(O + 3.2 - 3.2)
        return np.stack([R, G, B], 1), np.where(R > .5, .46, .27), None

    def dome(s, p):
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); q = np.stack([x, y, z], 1); d = sell(q, (-12, 12, 0), (141, 127, 124), 2.3); return smax(d, .842 * (-x + z * z / 300) + .54 * y - 142, 12)

    ridge = staticmethod(lambda x: -94 + .473 * (159 - x)); low = staticmethod(lambda x: -82.5 - .353 * (x - 7))

    def chin(s, p):
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); f = sstep(108, 150, x); w = smax(smax(ring_sd(x - 20, z, 147, 112, 1.75), x - 162.5 + .0012 * z * z, 1.2), x * .62 + z * .785 - 126.5, 1.2) - .5 * f * np.clip(y - s.ridge(x), 0, 27); a = .62 * (1 - f); c = smax(smax(w, w + a * (y - s.ridge(x)), 1.6), w + .5 * (s.low(x) - y), 1.6); return smax(smax(c, -(x + 38) * .8, 60), y - lines(x, (-40, 30), (40, 0), (110, -36), (150, -43), (186, -66)), 5)

    def smooth(s, p): return smin(s.dome(p), s.chin(p), 26)          # what straps lie on

    def body(s, p):
        """Outer surface with all creases and recesses, before openings."""
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); U = unroll(p); S2 = p[:, :2]; dome = s.dome(p); near = O = dome
        lip = smax(ring_sd(x + 8, z, 144, 119, 2.05), (y - 49 - .213 * (x - 33)) * .85, 3); O = smin(O, smax(lip, 20 - x, 20), 9)                # brow band
        O = smin(O, s.chin(p), 26); d = psd(S2, s.PORT)
        O = O + np.maximum(0, .34 * (27 - d)) * sstep(-34, -12, y) * sstep(56, 34, y) * (z > 40)                                                # flared pillar beside the eye opening
        O = O - 5.5 * sstep(150, 95, U[:, 0]) * np.clip(1 - np.abs(y + 52 + .12 * U[:, 0]) / np.where(y + 52 + .12 * U[:, 0] > 0, 12, 60), 0, 1) * (x < -10)          # rolled neck edge, its crease runs forward and dies out
        keel = 3.4 * sstep(1.2, -1.2, np.abs(U[:, 0]) - lines(y, (-60, 9), (30, 19))); depth = 11 - keel - 7.5 * np.clip((lines(U[:, 0], (0, 31), (54, 29), (80, 15), (129, -45)) - y) / 55, 0, 1); O = carve(O, psd(U, s.RIDGE), depth, .25, 1.1, 3)                    # ridge around the back with the undercut below
        up = 6.5 * sstep(44, -60, x); slab = smax(smax(dome - up, (z - lines(x, (-108, 37), (-60, 50), (0, 62), (40, 66))) * .8, 2.2), -(x + 105) * .95 - (y - 118) * .3, 2.5); slab = smax(slab, -(dome + 8.5), 2); O = smin(O, slab, 1.8)       # crown with the tail
        O = carve(O, psd(U, s.SLOT_UP) - 6, 3.2, .8, 1.2); O = carve(O, psd(U, s.SLOT_LOW) - 4, 2.6, .8, 1.2)
        rec = [(-19, -21, 2), (4, -82, 4), (143, -128, 6), (124, s.ridge(124) - 5, 4)]; ramp = np.clip((s.ridge(x) - 5 - y) / 46, 0, 1); O = carve(O, np.where(z > 25, psd(S2, rec), 40), (7.0 - 4.5 * ramp) * (1 - .72 * sstep(1, -1, psd(S2, s.STRUT))), .3, 1.3, 3)
        return O

    def parts(s):
        P = {}

        def split(p):
            x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); U = unroll(p); S2 = p[:, :2]; O = s.body(p); port = psd(S2, s.PORT); port = np.where(x > 20, port, 60.0); W1, W2 = (np.where(z > 20, psd(S2, w), 60.0) for w in (s.WIN1, s.WIN2)); fr = np.stack([z, y], 1); mouth = np.where(x > 90, psd(fr, s.MOUTH), 60.0)
            return x, y, z, U, S2, O, port, W1, W2, mouth, lines(x, *s.BOTTOM) - y, np.where(x < -20, psd(U, s.SLOT_UP), 60.0), np.where(x < -20, psd(U, s.SLOT_LOW), 60.0), np.where(x < 0, psd(fr, [(-20, 88), (24, 88, 5), (31, 107, 3), (-20, 107)]), 60.0), np.where(z > 20, np.minimum(*(psd(S2, a) for a in s.AIR)), 60.0)

        def thick(x, y, port): return 4.6 + 9 * sstep(16, 4, port) + 5.5 * sstep(10, 50, x) * sstep(-20, -50, y)

        def shell(p):
            x, y, z, U, S2, O, port, W1, W2, mouth, bot, su, sl, ex, air = split(p); S = smax(O, -(O + thick(x, y, port)), 1.0); S = cut(S, O, port, 0, 4.0); S = smax(S, bot, 2.4)
            for h in (su, sl, W1, W2, mouth, ex, air): S = cut(S, O, h, .22, 1.5)
            return cut(S, O, np.hypot(x - 13, y + 15) - 5.0, 0, 1)

        def liner(p):
            x, y, z, U, S2, O, port, W1, W2, mouth, bot, su, sl, ex, air = split(p); t = thick(x, y, port); cav = smin(head_room(p), smax(O + t + 7.5, y + 24, 16), 14); L = smax(O + t + .3, -cav, 3); L = smax(L, -(port + 2.0), 3); L = smax(L, bot + 2.5, 5)
            for h, dp in ((su, 15), (sl, 15), (ex, 16), (air, 16)): L = smax(L, -smax(h - 1.5, -O - dp, 4), 2)
            for h in (W2, mouth): L = smax(L, -(h - 1.5), 2)
            return smax(L, -(W1 - 1.5), 2)

        def peak(p): return s.peak(p)
        return dict(shell=shell, liner=liner, peak=peak)

    # ---- peak
    PLAN = [(-40, 124), (20, 120), (60, 104), (100, 82), (154, 57), (190, 40), (205, 22, 8), (207, 0), (207, -30), (-40, -30)]
    SIDE = [(33, 160), (33, 126, 4), (-9, 74, 9), (2, 58, 9), (21, 50.5, 12), (36, 54, 12), (66, 75, 20), (99, 90, 30), (153, 106, 20), (212, 129), (212, 160)]
    BRIDGE = [(31, 81, 3), (43, 93, 3), (80, 92, 2), (63, 83.5, 4), (48, 74.5, 3)]

    def peak_top(s, p):
        """Upper side of the peak: 0 on the skin, negative inside."""
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); top = lines(x, (30, 138.5), (60, 136.5), (110, 133.5), (160, 132.5), (210, 135)); mid = lines(x, (40, 26), (120, 23), (208, 15)); roof = (y - top + 3.2 * sstep(-1.6, 1.6, z - mid) + .66 * np.maximum(0, z - mid - 3) + .0016 * np.maximum(0, z - mid - 3) ** 2) / 1.18
        K = smax(roof, psd(np.stack([x, z], 1), s.PLAN), 2.2); return smin(K, s.dome(p) - 6.0, 9)

    def peak(s, p):
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); K = s.peak_top(p); c = psd(p[:, :2], s.SIDE); S = smax(smax(K, -(K + 3.0), .8), c, 1.4); S = smax(S, -np.where(z > 34, psd(p[:, :2], s.BRIDGE) + .1 * K, 60.0), 1.6)
        x0, n0 = s.pivot(); v = p * [1, 1, 0] + np.c_[x * 0, x * 0, z] - x0; a = v @ n0; r = np.linalg.norm(v - a[:, None] * n0, axis=1); e = unit(np.cross(n0, [0, 1., 0])); c = v @ (e * .5 + np.cross(e, n0) * .866)
        S = smin(S, smax(r - 13.5, np.abs(a) - 1.4, 1.2), 2.5); S = smax(S, -smax(r - 10.4, -a - .2, .4), .5)                                              # seat of the screw
        return np.minimum(S, smax(smax(smax(r - 9.6, np.abs(a) - 2.2, 1.4), -smax(np.abs(c) - 1.1, .4 - a, .3), .5), -smax(np.abs(r - 6.6) - .35, 1.6 - a, .2), .3))

    def pivot(s, _c={}):
        """Point and direction of the screw on the arm."""
        if not _c:
            f = lambda p: smin(s.dome(p) - 6.0, s.dome(p) - 6.0, .1); X = cast(f, 'side', [(19.5, 65.5)]); _c['a'] = X[0], unit(grad(f, X))[0]
        return _c['a']
