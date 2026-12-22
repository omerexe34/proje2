"""The helmets as fields (gear_head_sdf.py). Millimetres, game axes, right half. Every helmet returns its parts: shell and peak (paint), liner, meshes, trims (black).

`Shell` holds what all share: how a body with creases becomes a hollow shell with openings, a liner behind it and meshes in the vents. A helmet gives its
surfaces (dome, chin, body), its openings (HOLES) and its peak. To shape one, look at it with tmp pictures of `studio` first; only then bake."""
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


class Shell:
    PAINT = ('shell', 'peak'); TRIS = dict(shell=2600, peak=540, liner=600); PORT = None; HOLES = (); SNAP = (13, -15); PIVOT = (19.5, 65.5); MARK = (-46, -34, 15.5); STRAP = True; BADGE = (-23, 8.0)
    # HOLES: (view, outline, kind). View: side (x, y), round (arc, height), rear or front (z, y), top (x, z). Kind: a number = mesh that deep, 'duct' = blind channel, 'open' = right through.

    @staticmethod
    def look(p, view):
        """Drawing plane of a view and where it counts."""
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); return dict(side=lambda: (np.stack([x, y], 1), z > 20), round=lambda: (unroll(p), x < -8), rear=lambda: (np.stack([z, y], 1), x < -20), front=lambda: (np.stack([z, y], 1), x > 60), top=lambda: (np.stack([x, z], 1), y > 45))[view]()

    def sd(s, p, view, poly): q, ok = s.look(p, view); return np.where(ok, psd(q, poly), 60.0)
    def port(s, p): return np.full(len(p), 60.0) if s.PORT is None else np.where(p[:, 0] > 20, psd(p[:, :2], s.PORT), 60.0)
    def bottom(s, p): return lines(p[:, 0], *s.BOTTOM) - p[:, 1]
    def thick(s, p): return 4.6 + 9 * sstep(16, 4, s.port(p)) + 5.5 * sstep(10, 50, p[:, 0]) * sstep(-20, -50, p[:, 1])
    def smooth(s, p): return smin(s.dome(p), s.chin(p), 26)          # what straps lie on
    def around(s, O, p, hole, w=5.0, depth=3.2, m=.8, k=1.1): return carve(O, s.sd(p, hole[0], hole[1]) - w, depth, m, k)          # bevelled frame of an opening

    def shell(s, p):
        O = s.body(p); S = smax(O, -(O + s.thick(p)), 1.0); S = cut(S, O, s.port(p), 0, 3.0); S = smax(S, s.bottom(p), 2.4)
        for v, q, _ in s.HOLES: S = cut(S, O, s.sd(p, v, q), .18, 1.3)
        return S

    def liner(s, p):
        O = s.body(p); cav = head_room(p); cav = smin(cav, smax(O + s.thick(p) + 7.5, p[:, 1] + 24, 16), 14) if s.PORT else cav; L = smax(O + s.thick(p) + .3, -cav, 3); L = smax(L, -(s.port(p) + 2.0), 3); L = smax(L, s.bottom(p) + 2.5, 5)
        for v, q, kind in s.HOLES: h = s.sd(p, v, q) - 1.5; L = smax(L, -smax(h, -O - 16, 4), 2) if kind == 'duct' else smax(L, -h, 2)          # a mesh is opaque: nothing needed behind it
        return L

    def parts(s): return dict(shell=s.shell, liner=s.liner, **(dict(peak=s.peak) if 'peak' in s.PAINT else {}))
    def strip(s, X, part): h = np.min([s.sd(X, v, q) for v, q, _ in s.HOLES], 0); return np.where((h < 4) & (s.body(X) < -8), 'dark', np.where((head_room(X) < 2.5) & (h > 5), 'pad', 'rubber'))          # dark behind every opening
    def inner(s, X, part): return np.abs(s.body(X) + s.thick(X)) < .5 if part == 'shell' else np.zeros(len(X), bool)

    def shade(s, X):
        """Vertex tint of the black parts: what lies deep in an opening stays dark even in full sun."""
        h = np.min([s.sd(X, v, q) for v, q, _ in s.HOLES], 0); O = s.body(X); return 1 - sstep(6, 2, h) * (.55 * sstep(-5, -7, O) + .33 * sstep(-8, -12, O))

    def weight(s, X, N, part):
        if part == 'liner': return np.full(len(X), .5)
        return np.clip(.55 + .45 * (np.sum(N * unit(X - [-10, 0, 0]), 1) > .2) - .3 * (X[:, 1] < -140), 0, 1)

    def on(s, F, xy): q = cast(F, 'side', [xy]); return q[0], unit(grad(F, q))[0]

    def black(s, kit, m):
        """Meshes, screws, webbing."""
        from gear_head_build import badge, grille, knob, plug
        for v, q, kind in s.HOLES:
            if not isinstance(kind, str): g = grille(s.body, grow(q, 3), v, kind); g.C = g.C * .55; m.merge(g)          # dark even with the sun on it
        if 'peak' in s.PAINT: x, n = s.pivot(); knob(kit.mi, x + n * 1.5, n)
        if s.BADGE: badge(kit.mc, s.body, *s.BADGE)
        if s.SNAP: plug(kit.mi, *s.on(s.body, s.SNAP))
        s.webbing(kit)

    def webbing(s, kit): kit.chin_strap([(6, -88, 86), (16, -104, 78), (31, -119, 60), (43, -129, 31), (46, -131.5, 0)], 21, ring_at=0.42)

    # ---- peak: PLAN from above, SIDE and BRIDGE from the side
    BRIDGE = NICHE = FLANK = SLOTS = None; TOP = ((30, 138.5), (60, 136.5), (110, 133.5), (160, 132.5), (210, 135)); MID = ((40, 26), (120, 23), (208, 15)); FOLD = 3.2; SLOPE = .66

    def peak_top(s, p):
        """Upper side of the peak: 0 on the skin, negative inside."""
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); w = np.maximum(0, z - lines(x, *s.MID) - 3); roof = (y - lines(x, *s.TOP) + s.FOLD * sstep(-1.6, 1.6, z - lines(x, *s.MID)) * sstep(s.TOP[-1][0] - 2, s.TOP[-1][0] - 50, x) + (s.SLOPE if np.isscalar(s.SLOPE) else lines(x, *s.SLOPE)) * w + .0016 * w * w + (s.FLANK[0] * np.maximum(0, z - lines(x, *s.FLANK[1:])) if s.FLANK else 0)) / (math.hypot(1, s.SLOPE) if np.isscalar(s.SLOPE) else np.hypot(1, lines(x, *s.SLOPE)))
        K = smin(smax(roof, psd(np.stack([x, z], 1), s.PLAN), 2.2), s.dome(p) - 6.0, 9); return carve(K, np.where(z > 34, psd(p[:, :2], s.NICHE), 60), 3.4, .9, .6, 1.2) if s.NICHE else K

    def peak(s, p):
        K = s.peak_top(p); z = np.abs(p[:, 2]); S = smax(smax(K, -(K + 3.0 - .3 * sstep(s.TOP[-1][0] - 60, s.TOP[-1][0], p[:, 0])), .8), psd(p[:, :2], s.SIDE), 1.4)
        if s.SLOTS: S = smax(S, -psd(np.stack([p[:, 0], z], 1), s.SLOTS), 1.2)
        if s.BRIDGE: S = smax(S, -np.where(z > 34, psd(p[:, :2], s.BRIDGE) + .1 * K, 60.0), 1.6)
        x0, n0 = s.pivot(); v = np.c_[p[:, :2], z] - x0; a = v @ n0; r = np.linalg.norm(v - a[:, None] * n0, axis=1); return smin(S, smax(r - 13, np.abs(a) - 1.5, 1.4), 3)          # seat of the screw

    def pivot(s):
        """Point and direction of the screw on the arm."""
        if not hasattr(s, '_piv'): s._piv = s.on(lambda p: s.dome(p) - 6.0, s.PIVOT)
        return s._piv

    # ---- paint: one calm colour; 1 = walls inside, the underside of the peak, panels; 2 and 3 = free for a helmet
    def panels(s, X, U): return None                       # signed distance of what else gets colour 1
    def accent(s, X): return None                          # and colour 2
    WEAVE = False; GLOSS = .27

    def paint(s, X, N, part, k):
        """-> colour mask (n, 3 or 4), roughness, relief function"""
        from gear_head_build import mark, twill
        n = len(X); cov = lambda sd: np.clip(.5 - sd * k, 0, 1); O = s.body(X); sh = part != 'peak'; G, B = np.zeros(n), np.zeros(n); R = sh * cov(O + 5.0)
        if s.MARK: B = sh * cov(mark(X[:, :2], s.MARK[:2], s.MARK[2])) * (N[:, 2] > .3)          # the mark in the colour for prints
        if 'peak' in s.PAINT: R = np.maximum(R, ~sh * cov(s.peak_top(X) + 1.5))
        q = s.panels(X, unroll(X)); w = np.zeros(n)
        if q is not None: a = sh * cov(q) * (np.abs(O) < 9); R = np.maximum(R, a); w = np.maximum(w, a * (O > -5))
        if 'peak' in s.PAINT and hasattr(s, 'peak_panel'): a = ~sh * cov(s.peak_panel(X)) * (N[:, 1] > .2); R = np.maximum(R, a); w = np.maximum(w, a)
        q = s.accent(X); G = G if q is None else sh * cov(q) * (np.abs(O) < 4); R = R * (1 - G); rough = np.where(R > .5, .44, s.GLOSS)
        if not s.WEAVE: return np.stack([R, G, B], 1), rough, None
        tone, relief, gloss = twill(X, N); return np.stack([R, G, B, 1 - .6 * tone * w], 1), np.where(w > .5, gloss, rough), lambda p: relief(p) * (w > .5)


# ================================================================================================================== yaris
class Yaris(Shell):
    """Downhill race helmet: calm one-piece shell with a deep back, ridge around the back, raised crown that ends in a tail, C-shaped chin bar with windows, long peak on two arms."""
    PORT = [(48, 22, 13), (122, 53, 30), (330, 80), (330, 10), (152, -45, 3), (116, -55, 14), (48, -30, 15)]
    STRUT = [(46, -92), (84, -72), (105, -79), (68, -101)]
    UP, LOW = ('round', [(22, 47, 4), (118, 88, 3), (143, 85, 2), (82, 43, 5)], 8.0), ('round', [(36, 14, 3), (52, 13, 3), (126, -36, 2), (104, -36, 6), (56, -20, 6)], 8.0)
    HOLES = (UP, LOW, ('side', [(0, -38, 3), (12, -36, 4), (80, -66, 3), (75, -72, 3), (46, -81, 5), (17, -70, 6)], 8.0), ('side', [(82, -91, 2.5), (108, -78, 3), (121, -82, 3), (128, -101, 4), (120, -107, 3)], 'open'),
             ('front', [(8, -66, 3), (30, -66, 4), (50, -76, 4), (42, -88, 4), (8, -95, 3)], 'open'), ('rear', [(-20, 87), (28, 87, 5), (37, 109, 3), (-20, 109)], 12.0),
             ('side', [(57, 80, 4), (88, 81, 4), (103, 67, 4), (70, 62, 4)], 'duct'), ('side', [(26, 101, 4), (66, 100, 4), (54, 78, 4), (32, 78, 4)], 'duct'))
    RIDGE = [(-20, 31), (0, 31), (54, 28), (80, 13), (134, -50), (118, -62, 4), (95, -58, 10), (60, -47, 30), (0, -36), (-20, -36)]; EDGE = ((0, 31), (54, 28), (80, 13), (134, -50))
    BOTTOM = ((-150, -84), (-115, -84), (-80, -82), (-55, -85), (7, -95), (81, -118), (152, -145), (200, -150)); R0 = (141, 127, 124); SLANT = 142; LIFT = 6.0
    PLAN = [(-40, 124), (20, 120), (60, 108), (100, 95), (154, 79), (192, 64), (209, 44, 20), (215, 0), (213, -30), (-40, -30)]; SLOPE = ((70, .66), (170, .36)); SLOTS = [(112, 34, 5), (120, 48, 5), (164, 44, 5), (160, 32, 5)]
    SIDE = [(33, 160), (33, 126, 4), (-9, 74, 9), (2, 58, 9), (21, 50.5, 12), (36, 54, 12), (66, 73, 20), (99, 85, 30), (153, 97, 20), (190, 106, 14), (218, 115), (222, 160)]
    BRIDGE = [(29, 80, 2), (37, 94, 2), (75, 94, 2), (78, 90.5, 2), (49, 73.5, 3)]; NICHE = [(9, 74, 2), (22, 97, 2), (82, 97, 2), (84, 91.5, 2), (44, 68, 2)]; FLANK = (.42, (20, 76), (100, 74), (160, 68), (206, 56)); TERRACE = [(-92, 70), (-58, 80), (-42, 91), (-20, 97), (10, 98), (50, 98)]

    def dome(s, p):
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); return smax(sell(np.stack([x, y, z], 1), (-12, 12, 0), s.R0, 2.3), .842 * (-x + z * z / 300) + .54 * y - s.SLANT, 12)

    def smooth(s, p):
        """The goggle strap is stretched over the ridge at the back and the crease at the side."""
        a, y = unroll(p).T; return Shell.smooth(s, p) - s.crease(p) - s.LIFT * sstep(135, 50, a) * sstep(62, 26, np.abs(y - lines(a, *s.EDGE))) * (p[:, 0] < -10)

    def crease(s, p):
        """Runs out of the jaw bar and dies out behind the ear."""
        x = p[:, 0]; t = p[:, 1] - s.ridge(x); return 2.6 * sstep(-50, -14, x) * sstep(80, 40, x) * np.clip(1 - np.abs(t) / np.where(t > 0, 26, 9), 0, 1) * (np.abs(p[:, 2]) > 40)

    def ridge(s, x): return -94 + .473 * (159 - x)         # upper and lower crease of the chin bar
    def low(s, x): return -79 - .353 * (x - 7)

    def chin(s, p):
        """Bar with four faces: one that looks up, a band under the crease, the recess (cheek) and a bevel along the lower edge; flat nose."""
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); f = sstep(108, 150, x); t = y - s.ridge(x); on = sstep(-60, 10, x); w = smax(smax(ring_sd(x - 20, z, 147, 112, 1.75), x - 162.5 + .0012 * z * z, .8), x * .62 + z * .785 - 126.5, .8) - .5 * f * np.clip(t, 0, 27)
        c = smax(smax(w, w + .62 * (1 - f) * t, .7), w - .20 * on * t * sstep(158, 134, x), .7); c = smax(c, w + (.5 + .45 * on) * (s.low(x) - y - 16 * sstep(132, 158, x)), .8); return smax(smax(c, -(x + 38) * .8, 60), y - lines(x, (-40, 30), (40, 0), (110, -36), (150, -43), (186, -66)), 4)

    def base(s, p):
        """Dome, brow band, chin bar and the flared pillar beside the eye opening."""
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); lip = smax(smax(ring_sd(x + 8, z, 143, 119, 2.05), x * .86 + z * .51 - 124, .8), (y - 49.5 - .213 * (x - 33)) * .85, 1.2); O = smin(s.dome(p), smax(lip, 20 - x, 20), 6)
        O = smin(O, s.chin(p), 22); O = O - s.crease(p)
        return s.brow(O, p)

    def brow(s, O, p):
        """Bevel around the eye opening: a broad face that looks down below the brow, narrow beside the eye and gone at the bar."""
        q = np.where(p[:, 0] > 30, psd(p[:, :2], s.PORT), 60); y = p[:, 1]; O = carve(O, q - 14.5, 9.5 * sstep(4, 40, y) * (1 - .62 * sstep(84, 124, p[:, 0])) + .01, 1.05, .8, 2); return O + np.maximum(0, .30 * (27 - q)) * sstep(-34, -12, y) * sstep(50, 24, y) * (np.abs(p[:, 2]) > 40)

    def back(s, O, p):
        """Ridge around the back that flares out over an undercut panel, a keel in the middle, lower lip and a bevel down to the neck edge."""
        U = unroll(p); x, y = p[:, 0], p[:, 1]; a = U[:, 0]; e = lines(a, *s.EDGE); up = y - e; O = O - 5.5 * sstep(118, 40, a) * np.clip(1 - np.abs(up + 1) / 13, 0, 1) * (x < -10)
        t = y + 36 + .20 * a; O = O - 5.0 * sstep(130, 70, a) * np.clip(1 - np.abs(t) / np.where(t > 0, 12, 40), 0, 1) * (x < -10); O = smax(O, .775 * np.hypot(x + 12, p[:, 2] * 1.13) - .63 * y - 122.5 - 110 * sstep(70, 260, a), 1.0)          # lip, bevel
        keel = 6.5 * sstep(2.6, -2.6, a - lines(y, (-60, 7), (30, 21)))
        return carve(O, psd(U, s.RIDGE), 14 - keel - 9 * np.clip(-up / 62, 0, 1), .22, .8, 2.5)

    def crown(s, O, p):
        """Two soft terraces up to the crown, which runs into a tail that stands off the shell; below it the lip of the exhaust."""
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); d = s.dome(p); q = p[:, :2]; ok = y > 50; g = np.full(len(p), -60.0); g[ok] = along(q[ok], s.TERRACE)[0]; O = O - 2.6 * sstep(-3, 5, g) * sstep(60, 20, x) * sstep(-96, -70, x)
        fin = z - lines(x, (-130, 34), (-95, 46)); O = O - 5 * np.clip(1 - (84 - y) / 24, 0, 1) * sstep(87.5, 83.5, y) * sstep(2, -2, fin) * (x < -60)
        slab = smax(smax(d - 9.0 * sstep(52, -70, x) - 1.0, (z - lines(x, (-108, 36), (-60, 50), (0, 62), (40, 66))) * .8, 1.4), .39 * (y - 114.5) - .92 * (x + 101.5), 1.2); slab = smax(slab, 113.5 - .32 * (x + 101) - y, 1.2); return smin(O, slab, 1.2)

    def cheek(s, O, p):
        x, y = p[:, 0], p[:, 1]; r = s.ridge(x) - 12; rec = [(-12, -31, 2), (8, -79, 3), (137, -124, 4), (127, s.ridge(127) - 12, 3)]; k = psd(p[:, :2], s.STRUT); e = np.clip(((x - 75) * .47 + (y + 86) * -.88) / 24 + .5, 0, 1)
        return carve(O, np.where(np.abs(p[:, 2]) > 25, psd(p[:, :2], rec), 40), (11.5 - 8.5 * np.clip((r - y) / 40, 0, 1)) * (1 - (.95 - .45 * e) * sstep(1, -1, k)), .22, .8, 2)

    def body(s, p):
        """Outer surface with all creases and recesses, before openings."""
        O = s.cheek(s.crown(s.back(s.base(p), p), p), p); return s.around(s.around(O, p, s.UP, 8, 4.2, .9, .8), p, s.LOW, 5, 3.0, .8, .8)

    def panels(s, X, U): return np.where(X[:, 0] < -40, psd(U, s.RIDGE) + 1.2, 40)


# ================================================================================================================== karbon
class Karbon(Yaris):
    """The expensive one of the same family: carbon insets in crown, back and cheeks, free tail over a tall exhaust, twin shoulder ducts, three louvres in the chin bar."""
    R0 = (143, 127, 124); TRIS = dict(shell=2850, peak=560, liner=560); WEAVE = True; MARK = None
    UP, UP2 = ('round', [(34, 58, 3), (112, 96, 3), (128, 93, 2.5), (60, 56, 3)], 8.0), ('round', [(72, 49, 3), (134, 79, 3), (146, 72, 2.5), (98, 44, 3)], 8.0); LOW = ('round', [(17, 14, 4), (52, 17, 5), (92, -14, 4), (74, -27, 5), (17, -30, 4)], 8.0)
    HOLES = (UP, UP2, LOW, *(('side', [(a, s0, 3), (a + 17, s0 - 8, 3), (a + 30, s0 - 42, 3), (a + 12, s0 - 36, 3)], 8.0) for a, s0 in ((0, -36), (27, -48.5), (54, -61))), ('side', [(82, -74, 3), (112, -87, 4), (124, -110, 4), (102, -109, 3)], 'open'),
             ('front', [(6, -66, 3), (32, -66, 4), (52, -77, 4), (40, -98, 5), (6, -106, 3)], 'open'), ('rear', [(-20, 86), (29, 86, 5), (39, 112, 3), (-20, 112)], 12.0),
             ('side', [(55, 82, 4), (92, 83, 4), (108, 67, 4), (66, 60, 4)], 'duct'), ('side', [(24, 102, 4), (68, 101, 4), (54, 76, 4), (30, 76, 4)], 'duct'), ('top', [(8, -20), (-10, 14, 2), (-26, 14, 2), (-8, -20)], 7.0), ('top', [(-34, -20), (-52, 14, 2), (-68, 14, 2), (-50, -20)], 7.0))
    RIDGE = [(-20, 24), (0, 24), (46, 36), (84, 20), (136, -42), (118, -46, 6), (98, -30, 8), (70, -40, 8), (0, -48), (-20, -48)]; EDGE = ((0, 24), (46, 36), (84, 20), (136, -42)); BADGE = (-24, 8.0)
    PLAN = [(-40, 124), (20, 120), (60, 108), (100, 96), (156, 80), (194, 67), (218, 50, 10), (213, 27, 10), (206, 0), (206, -30), (-40, -30)]
    TOP = ((30, 140), (60, 139), (110, 138), (160, 139), (216, 143)); MID = ((40, 20), (120, 18), (208, 14)); FOLD = -3.4; SLOPE = ((70, .70), (170, .38)); SLOTS = [(118, 36, 4), (128, 54, 4), (150, 51, 4), (142, 34, 4)]
    SIDE = [(33, 160), (33, 126, 4), (-12, 78, 5), (2, 57, 6), (21, 50, 12), (36, 53, 12), (66, 74, 14), (100, 88, 30), (156, 101, 20), (226, 122), (228, 160)]
    CH = [(36, -30), (30, 24, 3), (-40, 21, 20), (-92, 27, 3), (-92, -30)]

    def crown(s, O, p):
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); d = s.dome(p); up = 5 + 4.5 * sstep(-40, -110, x); slab = smax(smax(d - up * sstep(48, 0, x), (z - lines(x, (-120, 44), (-60, 47), (0, 44), (44, 38))) * .8, 1.6), -(x + 114) * .95 - (y - 116) * .35, 1.6); O = smin(O, smax(slab, -(d + 5), 2), 1.4)
        return carve(O, np.where(y > 60, psd(np.stack([x, z], 1), s.CH), 40), 5.5, .3, 1.0, 2)          # sunken strip along the crown

    def cheek(s, O, p):
        x, y = p[:, 0], p[:, 1]; r = s.ridge(x) - 4; rec = [(-24, -17, 2), (-4, -76, 3), (8, -84, 3), (146, -131, 6), (132, s.ridge(132) - 4, 3)]; return carve(O, np.where(np.abs(p[:, 2]) > 25, psd(p[:, :2], rec), 40), 8.5 - 4 * np.clip((r - y) / 46, 0, 1), .3, 1.0, 3)

    def body(s, p): return s.around(Yaris.body(s, p), p, s.UP2, 5)

    def panels(s, X, U):
        x, y = X[:, 0], X[:, 1]; ck = np.where(np.abs(X[:, 2]) > 25, psd(X[:, :2], [(-24, -17, 2), (-4, -76, 3), (8, -84, 3), (146, -131, 6), (132, s.ridge(132) - 4, 3)]) + 1.6, 40); return np.minimum(np.minimum(np.where(x < -30, psd(U, s.RIDGE) + 1.4, 40), np.where(y > 60, psd(np.stack([x, np.abs(X[:, 2])], 1), s.CH) + 1.2, 40)), ck)

    def peak_panel(s, X): return np.maximum(np.abs(X[:, 2]) - lines(X[:, 0], *s.MID) + .2, 36 - X[:, 0])


# ================================================================================================================== hafif
class Hafif(Yaris):
    """Light full face: rows of large raked vents between ribs, slender chin bar with long windows, short peak."""
    R0 = (138, 124, 121); SLANT = 138; TRIS = dict(shell=3300, peak=360, liner=620); MARK = None; SNAP = None; BADGE = (-26, 8.0)
    V = [('top', [(84, 9, 5), (12, 10, 5), (0, 28, 6), (72, 25, 5)], 8.0), ('top', [(-8, 10, 5), (-94, 9, 5), (-101, 25, 5), (-22, 30, 6)], 8.0),
         ('side', [(72, 88, 4), (8, 109, 5), (-14, 87, 5), (52, 70, 4)], 8.0), ('side', [(-12, 109, 5), (-70, 98, 5), (-92, 69, 5), (-38, 85, 5)], 8.0), ('side', [(-2, 73, 5), (-62, 70, 5), (-84, 41, 5), (-26, 47, 5)], 8.0)]
    LOW = ('round', [(12, -4, 4), (62, 0, 5), (96, -24, 4), (80, -38, 6), (12, -30, 4)], 8.0); UP = ('round', [(12, 66, 4), (52, 73, 4), (62, 50, 4), (12, 42, 4)], 8.0)
    HOLES = (*V, UP, LOW, ('side', [(-4, -38, 4), (14, -36, 5), (62, -58, 3), (44, -80, 4), (18, -70, 6)], 'open'), ('side', [(74, -64, 3), (116, -84, 4), (124, -101, 4), (108, -106, 4), (56, -86, 3)], 'open'), ('front', [(6, -66, 3), (32, -66, 4), (52, -77, 4), (42, -90, 4), (6, -98, 3)], 'open'))
    RIDGE = [(-20, 8), (0, 8), (66, 11), (92, -8), (124, -46), (106, -50, 6), (84, -48, 10), (0, -44), (-20, -44)]; EDGE = ((0, 8), (66, 11), (92, -8), (124, -46)); BOTTOM = ((-150, -76), (-80, -75), (-52, -76), (7, -88), (81, -113), (152, -139), (200, -145))
    PLAN = [(-40, 120), (20, 116), (60, 102), (100, 89), (138, 76), (162, 56, 18), (169, 0), (169, -30), (-40, -30)]; SLOPE = ((60, .66), (150, .40)); SLOTS = None; FLANK = (.42, (20, 74), (100, 70), (170, 60)); TOP = ((30, 134), (60, 131), (110, 125), (170, 120)); MID = ((40, 24), (165, 12)); PIVOT = (24, 62); BRIDGE = NICHE = None
    SIDE = [(58, 160), (52, 110, 6), (22, 78, 8), (10, 62, 9), (24, 48, 11), (38, 54, 12), (66, 70, 20), (99, 79, 30), (140, 88), (184, 97), (184, 160)]

    def low(s, x): return -76 - .358 * (x - 7)

    def crown(s, O, p):
        x, z = p[:, 0], np.abs(p[:, 2]); rib = np.maximum(np.clip(1 - np.abs(z) / 7, 0, 1), np.clip(1 - np.abs(z - lines(x, (-110, 32), (-40, 36), (40, 34), (100, 28))) / 7, 0, 1)); return O - 2.6 * rib * sstep(60, 90, p[:, 1])          # ribs between the rows

    def cheek(s, O, p):
        x, y = p[:, 0], p[:, 1]; rec = [(-19, -21, 2), (4, -76, 4), (143, -122, 6), (124, s.ridge(124) - 5, 4)]; return carve(O, np.where(np.abs(p[:, 2]) > 25, psd(p[:, :2], rec), 40), 4.5, .4, 1.1, 3)

    def body(s, p):
        O = s.cheek(s.crown(s.back(s.base(p), p), p), p)
        for h in s.V: O = s.around(O, p, h, 4, 2.4)
        return s.around(O, p, s.UP, 4.5, 2.6)

    def webbing(s, kit): kit.chin_strap([(6, -88, 86), (16, -104, 78), (31, -119, 60), (43, -129, 31), (46, -131.5, 0)], 20, buckle=.45)


# ================================================================================================================== enduro
class Enduro(Yaris):
    """Trail helmet with a bolt-on chin bar: the bar is a part of its own in the second colour, overlaps the shell with a step and a gap and ends in a hinge and a latch."""
    PAINT = ('shell', 'bar', 'peak'); R0 = (139, 124, 121); SLANT = 139; TRIS = dict(shell=1950, bar=950, peak=420, liner=560); MARK = (-74, 6, 11.0); SNAP = None; BADGE = (-60, 8.0); STRUT = [(0, 0), (1, 0), (0, 1)]
    V = [('top', [(82, 10, 5), (26, 12, 5), (16, 31, 6), (70, 27, 6)], 8.0), ('top', [(6, 12, 5), (-52, 12, 5), (-62, 32, 6), (-6, 32, 6)], 8.0), ('side', [(58, 82, 4), (10, 99, 5), (-10, 80, 5), (42, 68, 4)], 8.0), ('side', [(-14, 99, 5), (-62, 95, 5), (-86, 68, 5), (-34, 77, 5)], 8.0)]
    UP = ('round', [(13, 64, 4), (70, 90, 5), (94, 86, 4), (80, 64, 6), (13, 42, 4)], 8.0); LOW = ('round', [(10, 6, 4), (70, 9, 6), (104, -16, 5), (84, -26, 6), (10, -20, 4)], 8.0); HOLES = (*V, UP, LOW)
    BAR = [('side', [(16, -44, 5), (40, -52, 5), (78, -70, 4), (60, -92, 5), (30, -84, 6)], 'open'), ('side', [(90, -76, 4), (115, -87, 4), (124, -104, 4), (110, -112, 4), (74, -98, 4)], 'open'), ('front', [(7, -66, 3), (32, -66, 4), (52, -77, 4), (42, -92, 4), (7, -100, 3)], 'open')]
    RIDGE = [(-20, 22), (0, 22), (74, 24), (108, -2), (124, -34), (100, -40, 8), (0, -34), (-20, -34)]; EDGE = ((0, 22), (74, 24), (108, -2), (124, -34))
    BOTTOM = ((-150, -80), (-110, -80), (-70, -74), (-44, -58), (-20, -50), (30, -52), (70, -58), (200, -58)); OUT = [(-62, -20, 10), (-40, -4, 12), (0, -10, 20), (46, -31, 10), (116, -56, 14), (152, -46, 3), (230, -70), (230, -160), (81, -118), (7, -95, 30), (-50, -60, 24)]
    PLAN = [(-40, 122), (20, 118), (60, 104), (100, 92), (146, 79), (176, 60, 16), (184, 0), (184, -30), (-40, -30)]; SLOPE = ((60, .66), (160, .40)); SLOTS = [(108, 40, 4), (112, 56, 4), (134, 52, 4), (130, 38, 4)]; FLANK = (.42, (20, 76), (100, 72), (180, 60)); TOP = ((30, 135), (60, 133), (110, 129), (190, 126)); MID = ((40, 30), (185, 20)); BRIDGE = NICHE = None; PIVOT = (26, 60)
    SIDE = [(62, 160), (56, 112, 6), (24, 78, 8), (12, 60, 9), (26, 46, 11), (40, 52, 12), (68, 70, 20), (102, 81, 30), (150, 92), (200, 102), (200, 160)]

    def base(s, p): x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); lip = smax(smax(ring_sd(x + 8, z, 143, 117, 2.05), x * .86 + z * .51 - 123, 1.2), (y - 49.5 - .213 * (x - 33)) * .85, 1.6); return s.brow(smin(s.dome(p), smax(lip, 20 - x, 20), 6), p)

    def crown(s, O, p):
        x, z = p[:, 0], np.abs(p[:, 2]); ch = psd(np.stack([x, z], 1), [(96, 6, 4), (-112, 7, 4), (-104, 38, 8), (-40, 38, 20), (30, 36, 20), (88, 27, 5)]); return carve(O, np.where(p[:, 1] > 55, ch, 40), 4.5, .4, 1.2, 3)          # long channels

    def body(s, p):
        O = s.crown(s.back(s.base(p), p), p)
        for h in (*s.V[2:], s.UP): O = s.around(O, p, h, 4.5, 2.8)
        return O

    def crease(s, p): return 3.4 * sstep(3, -1, psd(p[:, :2], s.OUT))          # the strap runs over the edge of the bar
    def over(s, p): return s.cheek(smin(s.dome(p), s.chin(p), 26), p) - 3.0          # outer surface of the bar

    def bar(s, p):
        O = s.over(p); t = 4.4 + 6.5 * sstep(20, 60, p[:, 0]); S = smax(smax(O, -(O + t), 1.0), psd(p[:, :2], s.OUT), 1.6); S = cut(S, O, s.port(p), 0, 3.0)
        for v, q, _ in s.BAR: S = cut(S, O, s.sd(p, v, q), .12, 1.4)
        return S

    def liner(s, p):
        L = Shell.liner(s, p); O = s.over(p) + 11.3; chin = smax(smax(O, -(O + 7), 2), smax(psd(p[:, :2], s.OUT) + 5, 40 - p[:, 0], 3), 2); chin = smax(chin, -(s.port(p) + 1.5), 2)
        for v, q, _ in s.BAR: chin = smax(chin, -(s.sd(p, v, q) - 1.5), 2)
        return np.minimum(L, chin)

    def parts(s): return dict(shell=s.shell, bar=s.bar, liner=s.liner, peak=s.peak)
    def inner(s, X, part): return Shell.inner(s, X, part) if part == 'shell' else np.abs(s.over(X) + 4.4 + 6.5 * sstep(20, 60, X[:, 0])) < .5 if part == 'bar' else np.zeros(len(X), bool)

    def black(s, kit, m):
        from gear_head_build import knob, latch
        Shell.black(s, kit, m); q, n = s.on(s.over, (-42, -27)); knob(kit.mi, q, n, 7.5, 1.8, 20.0); q, n = s.on(s.over, (-25, -54)); latch(kit.mi, q, n)

    def panels(s, X, U): return np.minimum(Yaris.panels(s, X, U), np.where(X[:, 0] < 0, X[:, 1] + 33 + 5 * sstep(-90, -40, X[:, 0]), 40))          # skirt in the colour of the bar

    def paint(s, X, N, part, k):
        c, r, h = Shell.paint(s, X, N, part, k); b = part == 'bar'; c[b] = [1, 0, 0]; r[b] = .36; return c, r, h

    def webbing(s, kit): kit.chin_strap([(6, -88, 86), (16, -104, 78), (31, -119, 60), (43, -129, 31), (46, -131.5, 0)], 20, buckle=.45)


# ================================================================================================================== retro
class Retro(Shell):
    """Round nineties full face: one egg-shaped shell, blunt chin with louvres, big flat snap-on peak with two ribs, a clean two-tone split along the beading."""
    PORT = [(47, 40, 16), (112, 47, 30), (330, 47), (330, -50), (112, -50, 30), (47, -40, 18)]; TRIS = dict(shell=2100, peak=520, liner=560); MARK = (-52, 66, 12.0); SNAP = None; PIVOT = (54, 89); BADGE = None; STRAP = True; GLOSS = .22
    HOLES = (*(('front', [(7, y, 2.4), (w, y, 2.4), (w - 2, y - 7.5, 2.4), (7, y - 7.5, 2.4)], 'open') for y, w in ((-72, 44), (-85, 42), (-98, 36))), *(('side', [(a, -70 - .12 * (a - 80), 2.2), (a + 8, -71 - .12 * (a - 80), 2.2), (a - 2, -100, 2.2), (a - 10, -99, 2.2)], 8.0) for a in (84, 100, 116)),
             *(('rear', [(14, y, 3), (w, y - 3, 3), (w + 1, y - 10, 3), (14, y - 8, 3)], 8.0) for y, w in ((86, 46), (73, 54), (60, 60))), ('rear', [(14, -58, 3), (52, -56, 3), (47, -66, 3), (14, -68, 3)], 8.0))
    BOTTOM = ((-150, -82), (-60, -88), (20, -102), (100, -126), (200, -130)); PLAN = [(-40, 112), (30, 106), (64, 90, 10), (100, 82, 20), (150, 84, 40), (196, 78, 16), (216, 40, 40), (220, 0), (220, -30), (-40, -30)]; TOP = ((30, 131), (70, 122), (110, 117), (220, 121)); MID = ((40, 34), (220, 34)); FOLD = 0.0; SLOPE = .10
    SIDE = [(42, 160), (34, 114, 8), (36, 86, 10), (52, 74, 11), (70, 80, 11), (88, 99, 14), (150, 101.5, 40), (224, 106), (230, 160)]

    def dome(s, p): x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); q = np.stack([x, y, z], 1); return smin(sell(q, (-10, 8, 0), (146, 126, 126), 2.12), sell(q, (-44, -44, 0), (106, 80, 108), 2.5), 40)
    def chin(s, p): x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); w = ring_sd(x - 16, z, 156, 113, 2.25); return smax(smax(w + .0035 * (y + 88) ** 2, y + 30, 30), -x - 40, 60)

    def body(s, p):
        x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); O = smin(s.dome(p), s.chin(p), 44); g = psd(p[:, :2], s.PORT); O = O - 3.4 * sstep(13, 10.5, g) * (x > 20)          # raised gasket around the eye opening
        O = carve(O, np.where(x > 90, psd(np.stack([z, y], 1), [(-20, -64), (49, -64, 6), (40, -112, 8), (-20, -112)]), 40), 4.0, .5, 1.6, 3); O = carve(O, np.where(z > 25, psd(p[:, :2], [(82, -63, 5), (128, -68, 5), (110, -107, 5), (66, -105, 5)]), 40), 3.0, .5, 1.6, 3)
        O = carve(O, np.where(x < -30, psd(np.stack([z, y], 1), [(9, 92, 3), (52, 90, 5), (64, 46, 6), (9, 46, 3)]), 40), 3.4, .5, 1.2, 2.5)          # sunk panels of the louvres at the back
        return O - 2.2 * np.clip(1 - np.abs(y - s.line(x)) / 2.6, 0, 1) ** .5 * (g > 14)          # beading

    def line(s, x): return -44 - .10 * (x + 20) + .0004 * (x + 60) ** 2 * (x < -60)
    def panels(s, X, U): return X[:, 1] - s.line(X[:, 0])
    def accent(s, X): return np.where(s.port(X) > 14, np.abs(X[:, 1] - s.line(X[:, 0])) - 2.6, 40)          # the beading

    def peak_top(s, p):
        x, z = p[:, 0], np.abs(p[:, 2]); K = Shell.peak_top(s, p); return K - 2.2 * np.clip(1 - np.abs(z - lines(x, (60, 40), (220, 52))) / 5, 0, 1) * sstep(66, 92, x) * sstep(214, 190, x)          # ribs

    def black(s, kit, m):
        from gear_head_build import press
        Shell.black(s, kit, m); F = s.peak_top; q = cast(F, 'top', [(72, 0)]); n = unit(grad(F, q))[0]; press(kit.mc, q[0], n)

    def webbing(s, kit): kit.chin_strap([(6, -88, 86), (16, -104, 78), (31, -119, 60), (43, -129, 31), (46, -131.5, 0)], 21, ring_at=0.42)


# ================================================================================================================== pist
class Pist(Shell):
    """Half shell for the park: smooth deep bowl, one crease around it, few raked slots, open ears."""
    PAINT = ('shell',); TRIS = dict(shell=1750, liner=620); SNAP = None; MARK = (-62, 20, 13.0); STRAP = False; BADGE = (-30, 10.0); GLOSS = .34
    UP = ('round', [(16, 62, 5), (92, 82, 5), (116, 77, 4), (58, 50, 6), (16, 48, 5)], 8.0); LOW = ('round', [(18, 4, 5), (66, 6, 6), (92, -10, 5), (66, -16, 6), (18, -12, 5)], 8.0)
    HOLES = (('side', [(64, 74, 4), (14, 93, 6), (-2, 80, 5), (48, 63, 4)], 8.0), ('top', [(66, 10, 5), (18, 11, 5), (8, 27, 6), (58, 24, 5)], 8.0), ('top', [(-6, 11, 5), (-58, 11, 5), (-66, 27, 6), (-16, 28, 6)], 8.0), UP, LOW)
    EDGE = ((0, 47), (70, 45), (120, 37), (165, 18), (200, 0), (235, -10), (270, -30), (310, -58), (350, -70), (408, -72))

    def dome(s, p): x, y, z = p[:, 0], p[:, 1], np.abs(p[:, 2]); q = np.stack([x, y, z], 1); return smin(sell(q, (-12, 10, 0), (140, 121, 119), 2.18), sell(q, (-50, -20, 0), (100, 80, 105), 2.4), 50)
    def fold(s, U): return lines(U[:, 0], (0, 26), (70, 24), (120, 40), (180, 58), (260, 64), (420, 66))
    def smooth(s, p): U = unroll(p); return s.dome(p) - 3.4 * np.clip(1 - (p[:, 1] - s.fold(U)) / 34, 0, 1) * sstep(300, 200, U[:, 0])          # the strap bridges the fold
    def bottom(s, p): a = np.arctan2(np.abs(p[:, 2]), p[:, 0]) * 130; return (lines(a, *s.EDGE) - p[:, 1]) * .8

    def body(s, p):
        U = unroll(p); y = p[:, 1]; O = s.dome(p); e = -s.bottom(p); O = O - 2.6 * sstep(15.5, 12.5, e)                     # rolled rim
        f = s.fold(U); O = O - 3.4 * np.clip(1 - (y - f) / 34, 0, 1) * np.clip((y - f) / 1.4, 0, 1) * sstep(300, 200, U[:, 0])          # crease around the bowl, dies out at the brow
        for h in s.HOLES: O = s.around(O, p, h, 4.5, 2.6)
        return O

    def panels(s, X, U): return -s.bottom(X) - 12.0

    def webbing(s, kit): kit.y_straps((40, 56), (-64, -4), (-2, -60)); kit.retention(y=-40, dial=-70)


ALL = dict(helmet_yaris=Yaris, helmet_karbon=Karbon, helmet_hafif=Hafif, helmet_enduro=Enduro, helmet_retro=Retro, helmet_pist=Pist)
