"""What wind, rain, hooves and wheels have done to the lane of Kapadokya. level.py paints it into the light strip of the trail: it never repeats and costs nothing
while riding. paint() → (factor on the colour (n, 3), factor on the sunlight (n)): the sun stands 23 degrees high, so a hollow of three centimetres already has a dark
and a bright side, and the lane gets its height from that.

Along the lane: the layers of the ash crop out one after the other (rose, ochre, white …), two ruts that wander, tracks of tyres, a tractor and people, rills that the
rain has cut across it, black streaks where everybody brakes, dust where everybody lands. Axes of the builder: x ahead, y to the left, z up."""
import math
import numpy as np

F = np.float32
BANDS = np.array([(1.05, 1.05, 1.05), (1.07, .99, .90), (1.03, .92, .84), (1.05, 1.00, .92), (1.08, 1.07, 1.05), (1.04, .96, .84), (.97, .95, .95), (1.06, .95, .88), (1.07, 1.05, 1.01), (1.00, .89, .80)], F)
#         sort of ground: ruts, rock, own colour, how much of it
ZONES = {'kalkis': (.8, .1, (1.00, .97, .90), .7), 'bacalar': (1, .3, (1.03, 1.00, .95), .5), 'magara': (.4, .2, (1.02, 1.00, .97), .4), 'tunel': (.7, .8, (1.02, .97, .92), .5), 'guvercin': (.9, .5, (1.05, .97, .91), .6),
         'sirt': (.35, 1, (1.06, 1.05, 1.03), .7), 'testi': (.8, .1, (1.02, .88, .77), .85), 'bag': (1, 0, (.93, .87, .78), .8), 'gecit': (.3, 1, (1.05, .92, .85), .8), 'balon': (.8, .2, (1.02, 1.00, .95), .5), 'vadi': (.9, .4, (1.04, 1.00, .94), .5)}


def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


_G = np.random.default_rng(17).standard_normal((512, 512)).astype(F)
def noise(u, v, k, octaves=3):
    """Soft noise without lines of its grid, deviation about 1."""
    o = np.zeros(len(u), F); amp = 1.0
    for j in range(octaves):
        U, V = u * 2 ** j + k * 13.1, v * 2 ** j + k * 31.7; i, t = np.floor(U), np.floor(V); f, g = (U - i).astype(F), (V - t).astype(F); f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g); i, t = i.astype(np.int64), t.astype(np.int64); a, b, c, e = i & 511, (i + 1) & 511, t & 511, (t + 1) & 511; o += amp * ((_G[c, a] * (1 - f) + _G[c, b] * f) * (1 - g) + (_G[e, a] * (1 - f) + _G[e, b] * f) * g); amp *= .5
    return o / F(.86)


def paint(P, N, tile, d, look):
    """P: places (n, 3), N: normals, tile: name of the picture under every place (array of str codes) → colour (n, 3), sun (n)"""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; n = len(x); floor = N[:, 2] > .5; r = np.random.default_rng(8); nz = noise; col = np.ones((n, 3), F); h = np.zeros(n, F); X = np.arange(d['x0'] - 5, d['finish'] + 110, 1.0)
    def along(pick, soft=7):                                                    # value of the zone along the trail, softened over some metres
        v = np.zeros(len(X), F)
        for q in d['zones']: v[(X >= q[1])] = pick(ZONES.get(q[0], (.8, .2, (1, 1, 1), 0)))
        from scipy.ndimage import gaussian_filter1d; return np.interp(x, X, gaussian_filter1d(v, soft, mode='nearest')).astype(F)
    # ---- the rock itself: layers by height, wavy; every layer has its own colour, and the ground its zone's
    warp = nz(x * .035, y * .10, 21) * F(2.2) + nz(x * .22, y * .30, 22) * F(.35); q = (z + warp) / F(3.1); k = np.floor(q); f = smooth(.62, 1.0, q - k); own = BANDS[(k.astype(int) * 7) % 10] * (1 - f)[:, None] + BANDS[((k.astype(int) + 1) * 7) % 10] * f[:, None]; rock = along(lambda v: v[1]); stone = np.isin(tile, ('slab', 'planks')); plain = np.where(stone, F(.35), F(1)); col *= 1 + (own - 1) * ((.55 + .75 * rock) * plain)[:, None]
    for i in range(3): col[:, i] *= 1 + (along(lambda v: (v[2][i] - 1) * v[3])) * plain * (1 + F(.45) * nz(x * .09, y * .16, 23))
    big = nz(x * .16, y * .34, 24); mid = nz(x * .62, y * .95, 25); fine = nz(x * 2.1, y * 2.6, 26); col *= (1 + (F(.050) * big + F(.040) * mid + F(.022) * fine) * plain)[:, None]; damp = smooth(.75, 1.5, nz(x * .10, y * .26, 27) + F(.30) * mid + smooth(3.2, 4.6, y) * F(.45)); col *= 1 - (damp * plain * F(.85))[:, None] * np.array([.16, .17, .14], F)
    # ---- where rock or paving ends, dust and earth of the border lie over it, and stone shows through the earth: no line between two pictures
    kind = np.zeros(len(X), np.int8)
    for v, name in ((1, 'rockfloor'), (2, 'slab')): b = np.nonzero(tile == name)[0]; kind[np.unique(np.clip((x[b] - X[0]).astype(int), 0, len(X) - 1))] = v
    here = kind[np.clip((x - X[0]).astype(int), 0, len(X) - 1)]; inside = np.minimum(y + F(1.2), F(3.6) - y) + F(.13) * nz(x * 1.1, y * 1.1, 61) + F(.05) * nz(x * 4.3, y * 4.3, 62)
    for v, name, ratio in ((1, 'rockfloor', (.874, .825, .740)), (2, 'slab', (.888, .832, .748))):
        a = np.array(ratio, F); on = (tile == name) & floor; k = smooth(.62, -.05, inside) * on; col *= 1 + (a - 1) * (k * F(.95))[:, None]; on = (tile == 'trailedge') & (here == v) & floor; k = smooth(-.55, .05, inside) * on; col *= 1 + (1 / a - 1) * (k * F(.40))[:, None]
    # ---- the last two hands before the hillside: less trodden, as dark as the slope beyond
    rag = F(.12) * nz(x * 1.3, y * 1.3, 63) + F(.05) * nz(x * 5, y * 5, 64); out = np.maximum(smooth(-1.50, -2.10, y + rag), smooth(4.00, 4.60, y + rag)) * ((tile == 'trailedge') & floor); col *= 1 - out[:, None] * np.array([.14, .155, .16], F)
    # ---- height: everything that is not level gets a dark and a bright side
    soil = np.where(stone, F(.10), np.where(np.isin(tile, ('step',)), F(.25), F(1))) * floor; wave = lambda a, b: noise(a * .70, b * .95, 31) * F(.0120) + noise(a * 1.9, b * 2.4, 32) * F(.0052) + noise(a * .22, b * .30, 33) * F(.020) + noise(a * 5.2, b * 6.0, 34) * F(.0012)
    ruts = along(lambda v: v[0]); wander = [(lambda a, c=c, p=p: c + .11 * np.sin(a / 17.3 + p) + .07 * np.sin(a / 7.1 + 2 * p)) for c, p in ((.12, .4), (1.60, .9))]; fade = np.clip(F(.72) + F(.6) * nz(x * .045, x * 0, 35), 0, 1) * ruts
    def shape(a, b):                                                            # the ground as heights (m), at x = a, y = b
        o = wave(a, b)
        for w in wander: e = (b - w(a)) / F(.21); o = o + fade * (F(.013) * np.exp(-((np.abs(e) - 1.55) / .42) ** 2) - F(.034) * np.exp(-np.abs(e) ** 3))
        for x0, x1, c, s, wd, dp in rills:
            i = np.nonzero((a > x0 - .6) & (a < x1 + .6))[0]
            if len(i): t = np.clip((a[i] - x0) / (x1 - x0), 0, 1); e = (b[i] - (4.7 - 6.9 * t ** c - .30 * np.sin(t * 9 + s) - .14 * np.sin(t * 23 + 2 * s))); k = np.abs(e) < .7; i, t, e = i[k], t[k], e[k]; e = (e + F(.075) * noise(a[i] * 1.6, b[i] * 1.6, 51) + F(.025) * noise(a[i] * 6, b[i] * 6, 52, 2)) / (wd * (1 + F(.35) * noise(a[i] * .8, b[i] * .2, 53, 2))); o[i] += (dp * .30 * np.exp(-((np.abs(e) - 1.9) / .8) ** 2) - dp * np.exp(-e * e)) * np.clip(F(.62) + F(.55) * noise(a[i] * .45, b[i] * .1, 54, 2), 0, 1.2) * np.sin(np.pi * np.clip(t * .94 + .03, 0, 1))
        return o
    rills, at = [], d['x0'] + 14
    while at < d['finish'] + 60: L = r.uniform(7, 19); rills.append((at, at + L, r.uniform(.75, 1.35), r.uniform(0, 6), r.uniform(.045, .10), r.uniform(.014, .034))); at += L * r.uniform(.6, 1) + r.uniform(4, 24)
    e = F(.05); h0 = shape(x, y); hx, hy = (shape(x + e, y) - h0) / e, (shape(x, y + e) - h0) / e; Lx, Ly, Lz = (float(v) for v in look.dir); sun = 1 - (hx * Lx + hy * Ly) / Lz * soil; sun = np.where(floor, np.clip(sun, .38, 1.55), 1).astype(F); low = np.clip(-(h0 - F(.004)) / F(.03), 0, 1) * soil; col *= 1 - low[:, None] * F(.10) * np.array([.8, 1, 1.2], F)
    for w in wander: g = np.exp(-np.abs((y - w(x)) / F(.21)) ** 3) * fade * soil; col *= 1 + g[:, None] * np.array([.085, .080, .080], F)          # polished by wheels, paler than the ground around it
    c = np.exp(-((y - F(.86)) / F(.36)) ** 2) * fade * soil; col *= 1 - c[:, None] * np.array([.045, .055, .085], F) * (1 + F(.8) * mid)[:, None]          # loose gravel and dry blades between the ruts
    # ---- single traces; m: how strongly (n of the window)
    def trace(x0, x1, yc, half, m):
        i = np.nonzero((x > x0) & (x < x1) & (y > -2.1) & (y < 4.6) & (soil > .2))[0]; a = x[i]; e = y[i] - yc(a); k = np.abs(e) < half; i, a, e = i[k], a[k], e[k]
        if len(i): v = m(a, e); col[i] *= 1 + v[:, None] * np.array([.94, 1.0, 1.05], F)
    end = d['finish'] + 60; at = d['x0']
    while at < end:                                                            # tyres of bikes: long thin curves that cross each other
        L = r.uniform(18, 75); y0, A1, A2, p1, p2, w = r.uniform(-1.3, 3.3), r.uniform(.1, .8), r.uniform(.05, .25), r.uniform(0, 6), r.uniform(0, 6), r.uniform(9, 19); s = r.uniform(.10, .22); cc = lambda a: y0 + A1 * np.sin(a / w + p1) + A2 * np.sin(a / w * 2.7 + p2); tap = lambda a, x0=at, x1=at + L: smooth(x0, x0 + 4, a) * smooth(x1, x1 - 4, a)
        trace(at, at + L, cc, .11, lambda a, e: -s * np.exp(-(e / .030) ** 2) * tap(a) * (.65 + .35 * np.sin(a * 2.3 + p1) * np.sin(a * .7)) + .05 * np.exp(-((np.abs(e) - .062) / .022) ** 2) * tap(a)); at += r.uniform(2.5, 9)
    for zn in d['zones']:                                                      # the tractor of the vineyard and the carts of the potters
        if zn[0] in ('bag', 'testi'):
            x0, x1 = zn[1] - 14, zn[2] + 10; mid2 = lambda a: 1.15 + .35 * np.sin(a / 21)
            for o in (-.74, .74): trace(x0, x1, lambda a: mid2(a) + o, .19, lambda a, e: smooth(.18, .13, np.abs(e)) * smooth(x0, x0 + 8, a) * smooth(x1, x1 - 8, a) * (-.10 - .13 * smooth(.1, .8, np.sin((a + np.abs(e) * 1.1) * 2 * math.pi / .30))) * np.clip(.75 + .5 * np.sin(a / 5.3), 0, 1))
    at = d['x0'] + 4
    while at < end:                                                            # people on foot, a horse now and then
        L = r.uniform(12, 45); horse = r.random() < .3; y0, p1 = r.uniform(-.9, 3.6), r.uniform(0, 6); st, sd, lx, ly = (1.05, .13, .085, .065) if horse else (.72, .085, .125, .045); m = -r.uniform(.12, .20)
        def dabs(a, e, st=st, sd=sd, lx=lx, ly=ly, m=m):
            k = np.round(a / st); u = a - k * st; s = np.where(k.astype(int) % 2 == 0, sd, -sd); return m * np.exp(-((u / lx) ** 2 + ((e - s) / ly) ** 2) ** 2)
        trace(at, at + L, lambda a: y0 + .3 * np.sin(a / 8 + p1), .26, dabs); at += L * r.uniform(.4, 1.3)
    for kind, x0, lip, x1 in d['feats']:                                       # black streaks before the take-off, dust and dabs after the landing
        for _ in range(9 if kind != 'drop' else 5):
            L, y0, w, s, sl = r.uniform(3, 9), r.uniform(-1.0, 3.0), r.uniform(.022, .045), r.uniform(.12, .30), r.normal(0, .05); b = lip - r.uniform(1.0, 5.5); trace(b - L, b, lambda a: y0 + sl * (a - b), .13, lambda a, e: -s * np.exp(-(e / w) ** 2) * smooth(b - L, b - L * .4, a) * smooth(b, b - .4, a))
        i = np.nonzero((x > x1 - 1) & (x < x1 + 11) & (soil > .2))[0]; a = x[i] - x1; f = np.exp(-((a - 3) / 3.4) ** 2) * (1 + .5 * noise(x[i] * .4, y[i] * 3.2, 41)); col[i] *= 1 + np.clip(f, 0, 1.3)[:, None] * np.array([.060, .062, .066], F)
    return np.clip(col, .5, 1.4).astype(F), sun


if __name__ == '__main__':                                                     # a look at it without any map:  python tools/bake/kapadokya_ground.py out.png [x0] [metres]
    import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from look import Look; from PIL import Image
    x0 = float((sys.argv + ['', '', '40'])[2] or 40); L = float((sys.argv + ['', '', '', '60'])[3]) if len(sys.argv) > 3 else 60.; px = .04; X, Y = np.meshgrid(np.arange(x0, x0 + L, px), np.arange(4.62, -2.12, -px)); P = np.column_stack([X.ravel(), Y.ravel(), -X.ravel() * .17]).astype(F); Z = [('kalkis', 0, 49), ('bacalar', 49, 127), ('magara', 127, 215), ('tunel', 215, 291), ('guvercin', 291, 370), ('sirt', 370, 493), ('testi', 493, 554), ('bag', 554, 636), ('gecit', 636, 745), ('balon', 745, 815), ('vadi', 815, 914)]
    c, s = paint(P, np.tile(np.array([[0, 0, 1]], F), (len(P), 1)), np.full(len(P), 'trail'), dict(x0=-30, finish=914, zones=Z, feats=[('table', 88, 93, 101), ('gap', 425, 432, 440)]), Look('kapadokya')); im = np.clip(np.array([.75, .62, .48]) * c * (.32 + .68 * s)[:, None], 0, 1).reshape(*X.shape, 3); Image.fromarray((im * 255).astype(np.uint8)).save(sys.argv[1]); print(np.percentile(c, (1, 50, 99)), np.percentile(s, (1, 5, 50, 95, 99)))
