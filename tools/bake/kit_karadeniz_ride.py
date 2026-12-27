"""Rideable things of the Black Sea kit (karadeniz): rope bridge, hump-backed stone bridge, tin barn roof, mossy tile roof at the right, timber dock of the
tea cable, its posts and baskets. z = 0 is the riding surface where the piece begins (x = 0)."""
import math
import numpy as np
import kit_karadeniz_mats as M
import kit_street_parts as P
import surf as S
from kit_karadeniz_houses import K, blades, bohca, canvas, corn, ferns, firewood, gate, heap, milkcan, peppers, leafy, rail_, sack, sepet, sheet, side, slit, tile_ends, tin_pot, caps_line, washing, win, write, quoins, frame
from kit_street_parts import C, Mat, mix, rand, step
from kit_street_race import CREAM, INK, over, tyres
from kit_uludag_houses import beam, rbox
from kit_uludag_rocks import TAU, rockform
from kit_uludag_wood import painted, tubes
from noise import cells, fbm
from shape import B

ROPE = [[0, 0], [2, -.28], [4, -.5], [6, -.66], [8, -.72], [10, -.66], [12, -.5], [14, -.28], [16, 0]]
ARCH = [[0, 0], [3, .35], [6, .5], [9, .35], [12, 0]]


def on(T, x): a = np.asarray(T, float); return float(np.interp(x, a[:, 0], a[:, 1]))


# ==================================================================================================== rope bridge
def cordline(b, pts, r, mat, n=5):
    """Rope as single pieces of about a metre (each gets its own place in the picture, so that the strands stay sharp)."""
    for i, (p, q) in enumerate(zip(pts[:-1], pts[1:])): p, q = np.asarray(p, float), np.asarray(q, float); d = (q - p) / np.linalg.norm(q - p) * .004; b.tube([p - d, q + d], r * (1.02 if i % 2 else 1.), mat, n)


def rope_bridge_16():
    """Hanging bridge over the gorge: old wet planks on steel ropes, thick hand ropes with laced cord at both sides, posts of tree trunks on piers of stone. It sags by 0.72 m."""
    b = B('rope_bridge_16', 961); k = K(961, wood='#5f4532', old='#7d6249', stone=M.rubble('rb_stone', .42, moss=.72, seed=61)); L = 16.0; r = b.r; z = lambda x: on(ROPE, x) if 0 <= x <= L else 0.
    fn = lambda q: [(tyres(q, -.5, L) * (q.NG[:, 2] > .6), '#1f1a16', .30)]; pl = [over(M.deckwood(f'rb_plank{i}', c, 90 + i, a, mo), f'rb_p{i}', fn) for i, (c, a, mo) in enumerate((('#75624e', .50, .50), ('#5c4836', .22, .80), ('#94795a', .10, .10), ('#6d655a', .85, .60)))]
    x = -.02; i = 0; ends = []
    while x < L - .02:                                                            # planks: broad and narrow, a little askew, one end longer than the other, one split, one new
        w = float(r.uniform(.150, .225)); e = x + w; e = L + .02 if L - e < .10 else e; y0, y1 = -1.30 - r.uniform(-.03, .11), 1.30 + r.uniform(-.03, .11); s = float(r.uniform(-.011, .011)) if .3 < x < L - .5 else 0.; m = pl[int(np.searchsorted((.46, .72, .80), r.random()))]; rn = float(r.random()); o = rn * 31; h = float(r.uniform(-.004, .006)); zz = lambda x_: z(min(max(x_, 0), L)) + h; g = .009; P4 = [(x + g - s, y0), (e - g - s, y0), (e - g + s, y1), (x + g + s, y1)]; ls = y1 - y0
        b.face([(px, py, zz(px)) for px, py in P4], m, ((o, 0), (o, w), (o + ls, w), (o + ls, 0)), rn); b.face([(P4[3][0], y1, zz(x)), (P4[3][0], y1, zz(x) - .045), (P4[0][0], y0, zz(x) - .045), (P4[0][0], y0, zz(x))], m, ((o + ls, .3), (o + ls, .345), (o, .345), (o, .3)), rn)
        ends.append((x + w / 2, y0, y1)); x = e; i += 1
    X = np.linspace(-.02, L + .02, 13); un = M.planks('rb_under', '#4a3627', .19, 'v', .5, 98); [b.quad((a, -1.29, z(a) - .034), (e, -1.29, z(e) - .034), (e, 1.29, z(e) - .034), (a, 1.29, z(a) - .034), k.hole) or b.quad((a, 1.30, z(a) - .047), (e, 1.30, z(e) - .047), (e, -1.30, z(e) - .047), (a, -1.30, z(a) - .047), un) for a, e in zip(X[:-1], X[1:])]
    st = P.shine('rb_steel', '#6f716e', .45, 2.0, .7, rust=.5); cord = M.twist('rb_cord', '#978562', .034, .5); hr = M.twist('rb_hand', '#9d8a64', .064)
    for y in (-1.12, 1.12): b.tube([(q, y, z(q) - .070) for q in np.linspace(-.3, L + .3, 15)], .022, st, 4)
    H_ = lambda q: 1.22 - .30 * math.sin(math.pi * min(1, max(0, q / L))) ** .8                  # hand rope above the planks
    for s in (-1, 1):
        y, yd, ym = s * 1.42, s * 1.345, s * 1.40; Q = np.linspace(-.10, L + .10, 18); cordline(b, [(q, y + s * .02 * math.sin(q * 1.7), z(q) + H_(q)) for q in Q], .028, hr, 5); cordline(b, [(q, yd, z(q) + .012) for q in np.linspace(-.1, L + .1, 13)], .014, cord, 4); cordline(b, [(q, ym, z(q) + H_(q) * .50) for q in np.linspace(-.1, L + .1, 13)], .012, cord, 3)
        n = 34; foot, hand = (lambda q: (q, yd, z(q) + .01)), (lambda q: (q, y, z(q) + H_(q)))
        for j in range(n): a, e = L * j / n, L * (j + 1) / n; b.tube([foot(a), hand(e)] if j % 2 else [hand(a), foot(e)], .0105, cord, 3)      # one long cord laced up and down
        for q in np.linspace(0, L, n // 2 + 1)[1:-1]: p = np.array(hand(q)); b.tube([p + (-.035, 0, 0), p + (.035, 0, 0)], .036, cord, 5)      # its turns round the hand rope
    for q in np.linspace(0, L, 9)[1:-1]: tubes(b, (q, -1.52, z(q) - .115), (q, 1.52, z(q) - .115), .048, .040, k.t.pole, k.t.end, 6)
    ls = M.lash(); po = M.chest('rb_post', '#5d4634', .75, 65, moss=.30, run=1.)
    for sx, x0 in ((-1, -.20), (1, L + .20)):                                    # posts, stays, piers
        for s in (-1, 1):
            tubes(b, (x0 - sx * .02, s * 1.50, -2.0), (x0 + sx * .06, s * 1.45, 1.70), .150, .118, po, k.t.end, 9, 3, .03); c = lambda zz: (x0 + sx * (.06 * (zz + 2) / 3.7 - .02), s * (1.50 - .05 * (zz + 2) / 3.7))
            for za, zb, q in ((1.12, 1.34, .142), (-.02, .13, .156)): (xa, ya), (xb, yb) = c(za), c(zb); b.tube([(xa, ya, za), (xa, ya, za + .02), (xb, yb, zb - .02), (xb, yb, zb)], [q - .02, q, q - .003, q - .025], ls, 7)
            b.tube([(x0, s * 1.47, .90), (x0 + sx * 1.75, s * 1.80, .02)], .017, st, 4); tubes(b, (x0 + sx * 1.70, s * 1.80, -.3), (x0 + sx * 1.86, s * 1.83, .30), .085, .070, po, k.t.end, 7)
        rbox(b, *sorted((x0 + sx * .17, x0 - sx * .19)), -1.40, 1.40, -.30, -.008, M.chest('rb_sill', '#48382b', .55, 66, moss=.55), .02, '', 'y', end=k.t.end); tubes(b, (x0 + sx * .40, -1.74, -.175), (x0 + sx * .40, 1.74, -.175), .165, .150, M.chest('rb_log', '#4e3b2c', .6, 67, moss=.75, run=1.), k.t.end, 9, 3, .02)
        st_ = k.stone; xa, xb = sorted((x0 - sx * .34, x0 + sx * 1.1)); b.quad((xa, -1.80, -6), (xb, -1.80, -6), (xb, -1.80, -.30), (xa, -1.80, -.30), st_); b.quad((xb, 1.80, -6), (xa, 1.80, -6), (xa, 1.80, -.30), (xb, 1.80, -.30), st_); xq = xb if sx < 0 else xa; q = [(xq, -1.80, -6), (xq, 1.80, -6), (xq, 1.80, -.30), (xq, -1.80, -.30)]; b.face(q if sx < 0 else q[::-1], st_, None); b.face(((xa, -1.80, -.30), (xb, -1.80, -.30), (xb, 1.80, -.30), (xa, 1.80, -.30)), st_)
        if sx > 0:                                                                 # (a landing of the same planks where the wheels come down: the top of the pier lies much deeper)
            for i in range(4): xi = x0 + .505 + i * .158; b.quad((xi, -1.30, -.118 - .0095 * i), (xi + .150, -1.30, -.127 - .0095 * i), (xi + .150, 1.30, -.127 - .0095 * i), (xi, 1.30, -.118 - .0095 * i), pl[i % len(pl)], .2 + .2 * i)
        for y in (-1.72, 1.72): blades(b, k.t.grass, [(x0 + sx * .4, y - .1, -.10), (x0 + sx * .9, y + .1, -.10)], 16, .34, int(4 + y))
        ferns(b, k, [(x0 + sx * .75, 1.70, -.1), (x0 + sx * .62, -1.74, -.12)] + ([(xq - .02, 1.1, -1.2), (xq - .02, -.6, -2.3), (xq - .02, .4, -3.6)] if sx > 0 else []), 9 + sx, .52, 7, 4)
    im = canvas(420, 280, None); write(im, 'EN ÇOK', (210, 72), 92, CREAM, 'BarlowCondensed-700', max_width=370); write(im, '4 KİŞİ', (210, 186), 132, CREAM, 'BarlowCondensed-700', max_width=370); m = M.wet(painted('kd_rbsign', im, '#6b2d20', .2, .30, 3), .7, .5)
    with b.at(x=-.30, y=1.44, z=0, rot=-90): b.quad((-.36, -.135, .98), (.36, -.135, .98), (.36, -.135, 1.46), (-.36, -.135, 1.46), m); rbox(b, -.375, .375, -.132, -.10, .965, 1.475, k.old, .005, 'f')
    b.extras = dict(kind='bridge', top=[[float(a), float(c)] for a, c in ROPE], surf='wood', half=1.3, body=6.0, wall=16.0); return b


# ==================================================================================================== stone bridge
def flags(name, seed=0, size=.34, palette=('#6f706a', '#83817a', '#97917f', '#5f625e', '#8a8272')):
    """Paving of the old bridge: large worn stones, polished in the middle by a few centuries of feet, moss and grass in the joints, puddles."""
    pal = np.array([C(x) for x in palette])

    def f(q):
        s = seed * 41 + 3; wob = np.column_stack([q.fbm(3.2, 3, .6, s) - .5, q.fbm(3.2, 3, .6, s + 1) - .5]) * .14; p = (np.column_stack([q.x, q.y * 1.25]) + wob).astype(np.float32); _, e1, r1, c1 = cells(p, size, .74, s + 2); _, e2, r2, _ = cells(p + 3.3, size * .5, .8, s + 3); sm = r1 > .72; e = np.where(sm, np.minimum(e1, e2), e1); r = np.where(sm, (r1 * 5.1 + r2) % 1, r1); ra, rb, rc = (rand((r * 65535).astype(int), seed=s + i) for i in (4, 5, 6)); n = q.fbm(7, 5, .64, s + 7); fi = q.fbm(46, 3, .6, s + 8); big = q.fbm(.7, 4, .6, s + 9); m = step(e, .006, .022); mid = step(np.abs(q.y - .08 * np.sin(q.x * .9)), .95, .30); dome = np.sqrt(np.clip(e / (size * .30), 0, 1)); c = pal[(rc * len(pal) * .999).astype(int)]; c = M.sc(c, (.60 + .72 * n) * (.86 + .28 * fi) * (.82 + .36 * ra)); c = mix(c, M.sc(np.broadcast_to(C('#a49c8a'), (q.n, 3)), .62 + .6 * n), mid * .45 * m)
        jc = mix(M.sc(np.broadcast_to(C('#4a4234'), (q.n, 3)), .5 + .6 * n), M.sc(mix(M.G_(M.MOSS), M.G_(M.MOSS2), step(fi, .3, .7)), .5 + .8 * n), step(big + .2 * (1 - mid), .40, .62)); c = mix(jc, c, m); t = q.fbm(2.1, 6, .66, s + 10) + .22 * step(np.abs(q.y), .75, 1.30) - .20 * mid + .10 * (1 - m); ms = step(t, .76, .84); c = mix(c, M.sc(mix(M.G_(M.MOSS), M.G_(M.MOSS2), step(q.fbm(6, 4, .6, s + 11), .3, .72)), .45 + .9 * fi), ms); h = (.026 * dome + .010 * n + (p[:, 0] - c1[:, 0]) * (ra - .5) * .10 + (p[:, 1] - c1[:, 1]) * (rb - .5) * .10) * (.3 + .7 * m) + .010 * ms * (.4 + fi); lev = -.012 + .036 * step(q.fbm(1.1, 4, .6, s + 12), .44, .66); pud = step(lev - h, -.0015, .0035) * (1 - ms); c, ro, _ = M.rained(q, c, .8, 1., .6, s); c = mix(c, M.sc(c, .50), pud); ro = np.where(ms > .5, np.maximum(ro, .66), np.maximum(ro, .54)); ro = ro + (.14 - ro) * pud; h = np.where(pud > 0, np.maximum(h, lev), h); return dict(c=c, h=h, paint=0., rough=ro)
    return Mat(name, f, avg=pal.mean(0) * .7, rough=.6, spec=.26)


def block(b, w, d0, d1, h0, h1, mat, r, dome=.022, rim=.045):
    """Hewn kerb stone: a box with uneven corners whose top is worn round (nine faces, no slivers at the corners)."""
    j = lambda q=.014: float(r.uniform(-q, q)); lo = [(-w, d0), (w, d0), (w, d1), (-w, d1)]; A = [(x, y, h0) for x, y in lo]; T_ = [(x + j(), y + j(), h1 - rim * .55 + j(.012)) for x, y in lo]; I = [(x * (1 - rim / w), y + (rim if y == d0 else -rim), h1 + dome * .3 + j(.008)) for x, y in lo]; rn = float(r.random())
    for a in range(4): c = (a + 1) % 4; b.face((A[a], A[c], T_[c], T_[a]), mat, None, rn, False, 0); b.face((T_[a], T_[c], I[c], I[a]), mat, None, rn, False, 0)
    b.face(I, mat, None, rn, False, 0)


def frayed(b, paving, mat, X, Y, z, seed, reach=1.05, size=.34):
    """Where an old paving ends: the stones on its last line are whole, behind them come single ones of the same pattern, fewer and fewer, sunk into the earth. (Cut off with a ruler it looked like a carpet.)
    paving: number of the pattern (flags), z(x): height of the ground there"""
    from scipy.spatial import ConvexHull
    g = .008; gx, gy = np.meshgrid(np.arange(X - .45, X + reach + .4, g), np.arange(-Y + g / 2, Y, g), indexing='ij'); x, y = gx.ravel(), gy.ravel(); P3 = np.column_stack([x, y, [z(v) for v in x]]).astype(np.float32); s = paving * 41 + 3
    p = (np.column_stack([x, y * 1.25]) + np.column_stack([fbm(P3, 3.2, 3, .6, s) - .5, fbm(P3, 3.2, 3, .6, s + 1) - .5]) * .14).astype(np.float32); _, e1, r1, c1 = cells(p, size, .74, s + 2); _, e2, _, c2 = cells(p + 3.3, size * .5, .8, s + 3); small = r1 > .72; e = np.where(small, np.minimum(e1, e2), e1)
    ids = np.unique(np.round(np.column_stack([c1[:, :2], c2[:, :2] * small[:, None]]), 3), axis=0, return_inverse=True)[1].ravel(); r = np.random.default_rng(seed); n = 0
    for i in range(ids.max() + 1):
        m = (ids == i) & (e > .004)
        if m.sum() < 90 or x[m].max() < X + .01: continue
        d = x[m].mean() - X; far = max(0., d - .06) / reach
        if x[m].min() > X and r.random() > max(0., 1 - far) ** 1.25: continue
        q = np.column_stack([x[m], y[m]]); q = q[ConvexHull(q).vertices]
        while len(q) > 7: a, c = np.roll(q, 1, 0), np.roll(q, -1, 0); q = np.delete(q, np.abs((q[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (q[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).argmin(), 0)
        o = q.mean(0); k = r.normal(0, .010, 2) * (d > .1); b.face([(float(u), float(v), z(float(u)) + .013 - .004 * far + float((u - o[0]) * k[0] + (v - o[1]) * k[1])) for u, v in q], mat, None, float(r.random()), False, 0); n += 1
    return n


def arch_bridge_12():
    """Old hump-backed bridge of one high stone arch, as they stand over the streams of these valleys: slender crown, ring of long thin stones, moss and ferns out of every joint, only a low kerb."""
    b = B('arch_bridge_12', 962); k = K(962); st = M.rubble('ab_stone', .33, ('#5d605b', '#74746b', '#8a8473', '#4f5350', '#979080', '#67645a'), moss=.62, seed=3, flat=1.75); rg = M.dressed('ab_ring', 3., 3., ('#7d7a6e', '#8f8979', '#6d6b62', '#9a937f'), joint=.004, moss=.30, seed=5); kb = M.rock('ab_kerb', .60, 9, ('#5c5e58', '#74736a', '#8b8472'), 1.6, .12, .5); L = 12.0; Y = 1.50; YI = 1.30; z = lambda x: on(ARCH, x); r = b.r; x0, x1, zb = -.9, L + .9, -7.0; zz = lambda x: z(min(max(x, 0), L))
    cx, a_, zs, rise = 6.0, 4.62, -5.35, 4.95; n = 26; A = [(cx - a_ * math.cos(t), zs + rise * math.sin(t) ** .94) for t in np.linspace(0, math.pi, n + 1)]; pv = over(flags('ab_top', 7), 'ab_deck', lambda q: [(tyres(q, -.5, L) * (q.NG[:, 2] > .6), '#2a261f', .22)]); X = [x0, *np.linspace(0, L, 13), x1]; ground = lambda x: float(np.interp(x, (L, L + .26, L + .56, L + .86, L + 1.26, L + 1.56, L + 1.96, L + 2.36), (0, -.005, -.012, -.023, -.045, -.068, -.108, -.145)))      # (the trail behind it falls a little)
    zd = lambda x: ground(x) + .010 if x > L else zz(x)
    for xa, xb in zip(X[:-1], X[1:]): b.quad((xa, -Y, zd(xa)), (xb, -Y, zd(xb)), (xb, Y, zd(xb)), (xa, Y, zd(xa)), pv, .5)
    frayed(b, 7, pv, x1, 1.40, ground, 5)
    for s in (-1, 1):                                                            # spandrels
        y = s * Y; F = lambda pts: b.face(pts if s < 0 else pts[::-1], st)
        for (p, q), (p2, q2) in zip(A[:-1], A[1:]): F(((p, y, q), (p2, y, q2), (p2, y, zz(p2)), (p, y, zz(p))))
        for xa, xb in ((x0, A[0][0]), (A[-1][0], x1)): U = [xa] + [v for v in X if xa < v < xb] + [xb]; [F(((u, y, zb), (v, y, zb), (v, y, zz(v)), (u, y, zz(u)))) for u, v in zip(U[:-1], U[1:])]
        N = 31; T_ = np.linspace(0, math.pi, N + 1); O = lambda t, d: np.array((cx - (a_ + d) * math.cos(t), zs + (rise * math.sin(t) ** .94 if math.sin(t) > 0 else 0) + d * math.sin(t)))
        for i in range(N):                                                       # ring of long thin stones, each a little different
            t0, t1 = T_[i] + .006, T_[i + 1] - .006; D = .50 + .07 * r.uniform(-1, 1) + (.06 if i == N // 2 else 0); o = .035 + .018 * r.random(); P4 = [O(t0, -.02), O(t1, -.02), O(t1, D), O(t0, D)]; f = [(p[0], y + s * o, p[1]) for p in P4]; g = [(p[0], y, p[1]) for p in P4]; rn = float(r.random()); b.face(f if s < 0 else f[::-1], rg, None, rn)
            for u in (0, 2) + ((3,) if i < N // 2 else (1,)): v = (u + 1) % 4; q = (g[u], g[v], f[v], f[u]); b.face(q if s < 0 else q[::-1], rg, None, rn)
        x = x0
        while x < x1 - .15:                                                      # kerb stones: low, uneven, long and short, some lean, one is missing
            w = float(r.uniform(.19, .44)); h = float(r.uniform(.07, .16)); xc = x + w; zc = zz(xc); sl = (zz(xc + .2) - zz(xc - .2)) / .4; x += 2 * w + float(r.uniform(.012, .04))
            if r.random() < .06: continue
            with b.at(x=xc, y=s * 1.45, z=zc, ry=-math.degrees(math.atan(sl)) + float(r.uniform(-1.6, 1.6)), rot=(0 if s < 0 else 180) + float(r.uniform(-2.5, 2.5)), rx=float(r.uniform(-3, 3))): block(b, w, -.14 - .03 * r.random(), .13 + .03 * r.random(), -.16, h, kb, r)
        for i, (x, q) in enumerate(((-.5, .8), (.6, .9), (1.9, .65), (10.2, .7), (11.4, .9), (12.5, .8))): rockform(b, x, s * (Y + .35), zb + .35, q, q * .8, q * .75, k.t.rock, 962 + i + (s > 0) * 7, 1, 9, .12, low=-9)
    for (p, q), (p2, q2) in zip(A[:-1], A[1:]): b.quad((p, -Y, q), (p, Y, q), (p2, Y, q2), (p2, -Y, q2), st)
    b.quad((A[0][0], -Y, zb), (A[0][0], Y, zb), (A[0][0], Y, zs), (A[0][0], -Y, zs), st); b.quad((A[-1][0], Y, zb), (A[-1][0], -Y, zb), (A[-1][0], -Y, zs), (A[-1][0], Y, zs), st); b.quad((x0, Y, zb), (x0, -Y, zb), (x0, -Y, 0), (x0, Y, 0), st); b.quad((x1, -Y, zb), (x1, Y, zb), (x1, Y, -.08), (x1, -Y, -.08), st)
    q = np.random.default_rng(12)                                                # what grows on it: along the kerbs, out of the walls, hanging over the ring
    for s in (-1, 1):
        for i in range(12): x = L * (i + q.uniform(.1, .9)) / 12; blades(b, k.t.grass, [(x - .18, s * 1.29, zz(x) + .02), (x + .18, s * 1.31, zz(x) + .02)], 5, .19, 20 + i, (0, -s * .1, 0))
        for i in range(8):
            x = q.uniform(-.4, L + .4); za = zz(x); lo = next((v for u, v in A if u >= x), zs) if A[0][0] < x < A[-1][0] else zb + 1.2; zf = q.uniform(max(lo + .6, -6), za - .25) if za - lo > 1. else za - .15; ferns(b, k, [(x, s * (Y + .02), zf)], int(i * 3 + 40 + s), .44, 6)
        for i in range(7): x = q.uniform(0, L); leafy(b, k.t.spray, (x, s * (Y + .10), zz(x) - q.uniform(.05, .22)), (q.normal(0, .3), s * 1., .45), q.uniform(.20, .34), int(i * 7 + 90 + s), 8, False, 1.3)
    b.extras = dict(kind='bridge', top=[[float(a), float(c)] for a, c in ARCH], surf='stone', half=1.3, body=7.0, wall=12.0); return b


# ==================================================================================================== roofs
def tin_roof_10():
    """Barn whose tin roof is ridden: a level crown 2.7 m wide, the sheets fall away steeper at both sides, held by stones and an old tyre; grey boards below, a gate with hay at the left end."""
    b = B('tin_roof_10', 963); k = K(963, wood='#6f5038', old='#8b7054', board='#6a4c36'); L, z0 = 10.0, -5.0; tm = M.tin('tr_tin', '#80837c', .62, 21, sheet=(.84, 1.62), moss=.16, paint=('#5a7466', '#7d5345'), share=.14); y0, y1 = -2.05, 2.25; ea, eb = -2.72, 2.92; za, zc = -.70, -.78; fn = lambda q: [(tyres(q, -.5, L) * (q.NG[:, 2] > .9), '#2a2420', .30)]; tp = over(tm, 'tr_top', fn); X = np.linspace(-.18, L + .18, 9)
    for a, e in zip(X[:-1], X[1:]):                                              # crown exactly level, slopes at both sides
        b.face(((a, -1.36, 0), (e, -1.36, 0), (e, 1.36, 0), (a, 1.36, 0)), tp, ((a, 0), (e, 0), (e, 2.72), (a, 2.72)), .5); L1 = math.hypot(ea + 1.36, za); L2 = math.hypot(eb - 1.36, zc); b.face(((a, ea, za), (e, ea, za), (e, -1.33, .012), (a, -1.33, .012)), tm, ((a + .4, .3), (e + .4, .3), (e + .4, .3 + L1), (a + .4, .3 + L1)), .5); b.face(((e, eb, zc), (a, eb, zc), (a, 1.33, .012), (e, 1.33, .012)), tm, ((e + 3.1, .5), (a + 3.1, .5), (a + 3.1, .5 + L2), (e + 3.1, .5 + L2)), .5)
    un = k.soffit; b.quad((-.18, ea, za - .03), (-.18, -1.36, -.03), (L + .18, -1.36, -.03), (L + .18, ea, za - .03), un); b.quad((L + .18, eb, zc - .03), (L + .18, 1.36, -.03), (-.18, 1.36, -.03), (-.18, eb, zc - .03), un); b.quad((-.18, 1.36, -.03), (L + .18, 1.36, -.03), (L + .18, -1.36, -.03), (-.18, -1.36, -.03), un)
    n = 66                                                                        # wavy lower edges of the sheets
    for y, z, s in ((ea, za, -1), (eb, zc, 1)):
        for i in range(n): a, e = -.18 + (L + .36) * i / n, -.18 + (L + .36) * (i + 1) / n; h = lambda j: .016 * (j % 2); q = ((a, y + s * .012, z - .035 + h(i)), (e, y + s * .012, z - .035 + h(i + 1)), (e, y, z + .012), (a, y, z + .012)); b.face(q if s < 0 else q[::-1], tm, ((a, .01), (e, .01), (e, .05), (a, .05)), .5)
    for x in np.linspace(.0, L, 13): beam(b, (x, ea + .06, za - .10), (x, -1.34, -.10), .075, .11, k.wood); beam(b, (x, eb - .06, zc - .10), (x, 1.34, -.10), .075, .11, k.wood)
    pr = [(eb, zc), (1.36, 0), (-1.36, 0), (ea, za)]                                 # barge boards at both ends
    for x, s in ((-.20, -1), (L + .20, 1)): [beam(b, (x, p[0], p[1] - .06), (x, q[0], q[1] - .06), .035, .15, k.old) for p, q in zip(pr[:-1], pr[1:])]
    bd = M.planks('tr_wall', '#6d4f38', .19, 'v', .7, 95, strips=.045, moss=.12); zf = -3.95; gz = -1.05
    b.quad((0, y0, z0), (L, y0, z0), (L, y0, zf), (0, y0, zf), k.stone); [b.wall(a, e, zf, za + .10, y0, [win(b, k, a + .95, -2.35, .72, .72, y=y0, rows=2, trim='wood')], bd, .10) for a, e in ((0, L / 2), (L / 2, L))]; b.quad((L, y1, z0), (0, y1, z0), (0, y1, zc + .1), (L, y1, zc + .1), k.boards); b.face(((L, y0, z0), (L, y1, z0), (L, y1, zc * (y1 - 1.36) / (eb - 1.36) - .05), (L, 1.34, -.05), (L, -1.34, -.05), (L, y0, za * (y0 + 1.36) / (ea + 1.36) - .05)), k.boards)      # the far end follows the roof from below: as a plain rectangle its two corners stood through the sheets

    rbox(b, -.06, L, y0 - .07, y0 + .02, zf - .02, zf + .14, k.wood, .012, 'b'); [rbox(b, x - .075, x + .075, y0 - .06, y0 + .02, zf, za, k.wood, .010, 'btu', 'z') for x in (.05, 3.3, 6.7, L - .05)]; firewood(b, k, 3.6, 6.4, z0, -3.35, y=y0, seed=41); corn(b, k, 7.3, y0 - .22, za - .16, .75, seed=3); corn(b, k, 7.65, y0 - .22, za - .16, .6, seed=4)
    D = y1 - y0
    with side(b, y1):                                                             # left end: gate, hay loft, things on the wall
        W_ = lambda y: y1 - y; hx0, hx1 = 1.42, 2.90; g0, g1 = 1.05, 3.10; gt = -1.95; hs = [(hx0, hx1, -1.42, -.30), gate(b, k, g0, z0 + .05, g1 - g0, gt - z0 - .05 - .22, depth=.12, frame='wood', m=M.chest('tr_gate', '#7a5a40', .5, 96, paint='#6f3a2e', wear=.72))]
        top = [(0, zc - .02), (W_(1.36), -.05), (W_(-1.36), -.05), (D, za - .02)]; b.wall(0, D, z0, zf, 0, [hs[1][:3] + (zf,)], k.stone, .12); b.wall(0, D, zf, -1.42, 0, [(g0, g1, zf, hs[1][3])], bd, .12); [b.quad((a, 0, -1.42), (e, 0, -1.42), (e, 0, -.84), (a, 0, -.84), bd) for a, e in ((0, hx0), (hx1, D))]; b.face(((0, 0, -.84), (hx0, 0, -.84), (hx0, 0, -.05), (W_(1.36), 0, -.05), (0, 0, zc - .02)), bd); b.face(((hx1, 0, -.84), (D, 0, -.84), (D, 0, za - .02), (W_(-1.36), 0, -.05), (hx1, 0, -.05)), bd); b.quad((hx0, 0, -.30), (hx1, 0, -.30), (hx1, 0, -.05), (hx0, 0, -.05), bd)
        cave(b, hx0, hx1, -1.42, -.30, .62, k.hole); [rbox(b, a, e, -.055, .02, c, g, k.wood, .008, 'b') for a, e, c, g in ((hx0 - .10, hx0, -1.50, -.22), (hx1, hx1 + .10, -1.50, -.22), (hx0 - .14, hx1 + .14, -.30, -.18), (hx0 - .14, hx1 + .14, -1.54, -1.42))]
        hayheap(b, hx0 + .02, hx1 - .02, -1.42, .86, .75, straw(), S.leaf('tr_hay', '#9a8348', '#cbb477', soft=.35, dead=0.), 8)
        leaf = [rbox(b, a, e, -.10, -.06, -1.44, -.28, k.old, .006, 'b', 'z') for a, e in ((hx0 - .80, hx0 - .56), (hx0 - .55, hx0 - .33), (hx0 - .32, hx0 - .12))]; [rbox(b, hx0 - .80, hx0 - .12, -.125, -.10, zz, zz + .09, k.wood, .005, 'b') for zz in (-1.25, -.55)]; beam(b, (hx0 - .74, -.115, -1.20), (hx0 - .18, -.115, -.52), .025, .08, k.wood, up=(0, 1, 0))
        rbox(b, (hx0 + hx1) / 2 - .06, (hx0 + hx1) / 2 + .06, -.75, .1, -.20, -.08, k.wood, .012, 'b', 'y'); b.tube([((hx0 + hx1) / 2, -.62, -.2), ((hx0 + hx1) / 2, -.62, -.62)], .012, k.t.rope, 4); b.tube([((hx0 + hx1) / 2 + .07 * math.sin(a), -.62, -.70 + .08 * math.cos(a)) for a in np.linspace(-2.6, 2.2, 8)], .013, k.iron, 4)
        for x, l in ((3.45, 1.7), (3.68, 1.55), (3.92, 1.65)): b.tube([(x, -.22, z0 + .02), (x + .05, -.05, z0 + l)], .017, k.old, 5)
        b.box(3.36, 3.56, -.27, -.23, z0, z0 + .24, k.iron); [b.tube([(3.73 + q, -.07, z0 + 1.52), (3.73 + q * 1.8, -.10, z0 + 1.80)], .008, k.iron, 4) for q in (-.07, -.02, .03, .08)]; sepet(b, k, .55, -.36, z0, 1.); milkcan(b, k, .28, -.75, z0); corn(b, k, .55, -.14, -1.28, .8, seed=9); peppers(b, k, .80, -.13, -1.30, .7, 5); beam(b, (.15, -.14, -1.24), (.95, -.14, -1.24), .04, .04, k.old)
        b.tube([(3.55 + .13 * math.sin(a), -.05, -1.62 + .15 * math.cos(a)) for a in np.linspace(-2.5, 2.5, 9) + math.pi], .018, k.iron, 5)
    ty = P.plain('tr_tyre', '#26272a', .75, .2, vary=.2, dirt=.6)                    # what holds the sheets down
    for i, (x, y, q) in enumerate(((1.1, 1.95, .20), (3.6, 2.15, .17), (6.2, 1.9, .22), (8.8, 2.1, .18), (2.4, -1.95, .17), (5.2, -2.05, .19), (7.9, -1.9, .16))): zz = -abs(y - math.copysign(1.36, y)) * (abs(za) / 1.36) if y < 0 else -(y - 1.36) * abs(zc) / (eb - 1.36); rockform(b, x, y, zz + q * .28, q, q * .85, q * .6, k.t.rock, 970 + i, 1, 6, .1, low=-9)
    x, y = 4.75, 2.05; zz = -(y - 1.36) * abs(zc) / (eb - 1.36)
    with b.at(x=x, y=y, z=zz + .07, rx=-27): b.tube([(.27 * math.cos(a), .27 * math.sin(a), 0) for a in np.arange(12) * TAU / 12], .078, ty, 6, closed=True)
    blades(b, k.t.grass, [(0, y0 - .08, z0), (L, y0 - .08, z0)], 44, .34, 9); ferns(b, k, [(.5, y0 - .1, z0), (2.4, y0 - .1, z0), (8.6, y0 - .1, z0), (-.1, 1.9, z0), (-.1, -1.7, z0)], 10); b.extras = dict(kind='roof', top=[[0., 0.], [L, 0.]], surf='metal', street=round(y0 - .3, 2), half=1.3, body=5.0); return b


def side_roof_12():
    """Mossy tile roof of a house of the lower quarter, at the right of the trail a little below its edge. Origin: left start of the riding line, middle of the roof; y = +1.6 is the side towards the trail; house 7 m down."""
    b = B('side_roof_12', 964); k = K(964, tile='#94503a', old='#80654a'); k.lamps = (2, 5); L, Y1, DOWN = 12.0, 1.6, -7.0; up = 7.0; cl = M.clay('sr_clay', '#8f523e', .205, .30, 13, .56); fn = lambda q: [(tyres(q, -.5, L) * (q.NG[:, 2] > .9) * step(q.fbm(6, 4, .6, 3), .3, .55), '#2a211b', .28)]; rt = M.dull(over(cl, 'sr_ctop', fn)); 
    X = np.linspace(-.22, L + .22, 8)
    for a, e in zip(X[:-1], X[1:]):                                              # nearly level tiles; water runs to the trail side, where the eave bends down
        b.quad((a, -1.36, 0), (e, -1.36, 0), (e, 1.34, 0), (a, 1.34, 0), rt, .5); b.quad((e, 2.02, -.30), (a, 2.02, -.30), (a, 1.33, .006), (e, 1.33, .006), cl, .5)
    k.cap = M.tilecap('sr_cap', '#8f523e', 3, .62); tile_ends(b, k, (L + .22, 2.02, -.30), (-.22, 2.02, -.30), (0, 1, -.42)); b.quad((-.22, 2.0, -.36), (L + .22, 2.0, -.36), (L + .22, -1.6, -.10), (-.22, -1.6, -.10), k.soffit)
    caps_line(b, k, (-.24, -1.46, .0), (L + .24, -1.46, .0), k.cap, .11, .42)                # ridge at the far side
    for x, s in ((-.22, -1), (L + .22, 1)): caps_line(b, k, (x, 1.98, -.32), (x, 1.36, -.045), k.cap, .075, .34); q = ((x, 1.36, -.12), (x, -1.4, -.12), (x, -1.4, .004), (x, 1.36, .004)); b.face(q if s < 0 else q[::-1], k.old)
    for x in np.linspace(.0, L, 17): beam(b, (x, 1.95, -.36), (x, 1.3, -.10), .08, .11, k.wood)
    fill = M.dolma('sr_dolma', .235, seed=6); bd = M.planks('sr_board', '#66492f', .19, 'v', .55, 97, strips=.045); g = -4.35
    with b.at(y=Y1, rot=-90):                                                      # start: the end wall you ride towards; x from the trail side (0) to the far side (3.2)
        hs = [win(b, k, x, -2.72, .76, 1.18, trim='wood') for x in (.42, 1.98)]; frame(b, k, 0, 3.2, g, -.12, [.08, 1.58, 3.12], hs, fill, [(0, 3.2, -2.82), (0, 3.2, -1.42)], [(.14, g + .22, 1.5, -2.86), (3.05, g + .22, 1.66, -2.86)]); b.wall(0, 3.2, DOWN, g, 0, [slit(b, k, 1.25, -5.75, .6, .6)], k.stone, .3); corn(b, k, .2, -.22, -.30, .7, seed=2); corn(b, k, 1.58, -.22, -.30, .8, seed=3); peppers(b, k, 2.95, -.2, -.3, .8, 4)
    with b.at(x=L, y=Y1, rot=180):                                                  # long side at the trail, x from the end (0) to the start (L)
        hs = [win(b, k, x, -2.72, .76, 1.18, trim='wood') for x in (.70, 2.30, 5.35, 6.95, 9.85)]; frame(b, k, 0, L / 2, g, -.42, [.08, 1.88, 3.7, 5.0, L / 2 - .02], hs[:3], fill, [(0, L / 2, -2.82), (0, L / 2, -1.42)], [(3.78, -2.86, 4.92, g + .22)]); frame(b, k, L / 2, L, g, -.42, [L / 2 + .06, 8.2, 9.3, 11.1, L - .08], [hs[3], hs[4]], fill, [(L / 2, L, -2.82), (L / 2, L, -1.42)], [(8.28, g + .22, 9.22, -2.86)]); b.wall(0, L, DOWN, g, 0, [slit(b, k, x, -5.75, .6, .6) for x in (1.5, 8.6)], k.stone, .3)
        [corn(b, k, x, -.20, -.52, .75, seed=int(x)) for x in (1.88, 4.4, 8.75)]; peppers(b, k, 4.75, -.2, -.52, .7, 6); firewood(b, k, 3.4, 7.6, DOWN, -5.6, seed=44); rockform(b, .4, -.3, DOWN, .5, .4, .4, k.t.rock, 5, 1, 9, .1, low=-9)
    b.quad((0, -Y1, DOWN), (L, -Y1, DOWN), (L, -Y1, -.08), (0, -Y1, -.08), k.boards); b.quad((L, -Y1, DOWN), (L, Y1, DOWN), (L, Y1, -.1), (L, -Y1, -.1), k.boards)
    b.box(6.6, 7.2, -2.25, -1.66, -3., .95, k.stone, 'u'); rbox(b, 6.52, 7.28, -2.33, -1.60, .95, 1.05, k.quoin, .02); [b.box(6.66 + a, 6.76 + a, -2.2 + c, -2.1 + c, 1.05, 1.22, k.stone, 'du') for a in (0, .38) for c in (0, .38)]; rbox(b, 6.5, 7.3, -2.35, -1.58, 1.22, 1.29, k.quoin, .02); r = np.random.default_rng(3); [rockform(b, x, -1.40 + .02, .06, .11, .09, .07, k.t.rock, 980 + i, 1, 5, .1, low=-9) for i, x in enumerate((2.2, 5.1, 9.4))]
    [ferns(b, k, [(x, -1.52, .05)], int(x * 3), .26, 6) for x in (1.8, 4.3, 8.7, 10.6)]; blades(b, k.t.grass, [(0, -1.42, .03), (L, -1.42, .03)], 60, .16, 6, (0, -.2, 0)); b.v = [(x, y, min(z, .115)) if -1.32 < y < 1.36 else (x, y, z) for x, y, z in b.v]; b.extras = dict(kind='roof', top=[[0., 0.], [L, 0.]], surf='tile', half=1.3, body=7.0); return b


def cave(b, x0, x1, z0, z1, d, mat):
    """Dark inside of an opening: back, sides, floor and lintel seen from the front."""
    for q in (((x0, d, z0), (x1, d, z0), (x1, d, z1), (x0, d, z1)), ((x0, 0, z0), (x0, d, z0), (x0, d, z1), (x0, 0, z1)), ((x1, d, z0), (x1, 0, z0), (x1, 0, z1), (x1, d, z1)), ((x0, 0, z0), (x1, 0, z0), (x1, d, z0), (x0, d, z0)), ((x0, d, z1), (x1, d, z1), (x1, 0, z1), (x0, 0, z1))): b.face(q, mat)


def straw(name='tr_hayb', seed=1):
    """Hay (uv in metres): matted stalks that lie across each other in strands, dark between them."""
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; t = np.zeros(q.n, np.float32); w = q.fbm(2.3, 3, .6, seed) - .5
        for i, a in enumerate((.25, -.5, 1.1, -1.2, .7)): ca, sa = math.cos(a), math.sin(a); p, r = u * ca + v * sa, -u * sa + v * ca; g = M.fb(p * 3.5 + i * 7, r * 95 + w * 16, None, 3, .62, seed + i); t = np.maximum(t, g * (.80 + .4 * M.fb(p * 2.1, r * 5, None, 2, .5, seed + 9 + i)))
        n = q.fbm(4, 4, .6, seed + 2); k = np.clip((t - .46) * 3.4, 0, 1); c = mix(C('#4a3a1e'), C('#b99f62'), k); c = mix(c, C('#dccb95'), np.clip((t - .72) * 5, 0, 1) * .8); return dict(c=M.sc(c, (.52 + .8 * n) * (1 - .5 * step(q.ao, .1, .9))), h=.05 * k + .02 * n, paint=0., rough=.85)
    return Mat(name, f, avg='#8d7746', rough=.85, spec=.12)


def hayheap(b, x0, x1, z0, h, d, mat, blade, seed=0, n=70):
    """Hay that swells out of an opening in the wall plane y = 0 and hangs over its sill."""
    r = np.random.default_rng(seed); J = r.normal(0, 1, (8, 13)); f = lambda u, v: (x0 + (x1 - x0) * u, -.20 * math.sin(math.pi * min(1, v * 1.5)) * (.55 + .45 * math.sin(math.pi * u)) + d * max(0., v - .45) ** 1.3 + .045 * J[int(v * 6 + .01), int(u * 11 + .01)] * (0 < u < 1), z0 - .10 * (v < .01) * (1 + J[7, int(u * 11 + .01)] * .8) + h * (1 - (1 - v) ** 1.6) * (.62 + .38 * math.sin(math.pi * min(1., .12 + u)) + .10 * J[6, int(u * 11 + .01)] * v)); b.sheet(f, 11, 6, mat, False, (x1 - x0, h * 1.6))
    for i in range(n):
        u, v = r.random(), r.random() ** 1.4; p = np.array(f(u, v)) + (0, -.01, 0); a = r.normal(-.6, .9); q = np.array([math.cos(a) * r.choice((-1, 1)), -abs(r.normal(.15, .25)), math.sin(a)]); q /= np.linalg.norm(q); l = r.uniform(.14, .34); s = np.cross(q, (0, -1., 0)); s /= np.linalg.norm(s) + 1e-9; s *= .007; t = p + q * l; F = [p - s, p + s, t]; nn = np.cross(F[1] - F[0], F[2] - F[0]); b.face(F if nn[1] < 0 else F[::-1], blade)


# ==================================================================================================== tea cable
def loading_dock_9():
    """Timber dock of the tea cable at the left of the trail (side line 'Çay İskelesi'): 9 m of heavy planks 1.7 m wide on posts, 5 m high; the side towards the trail is -y."""
    b = B('loading_dock_9', 965); k = K(965, wood='#74543a', old='#8c7055'); L, w = 9.0, .84; r = b.r; lo = -5.0
    pl = [over(M.deckwood(f'ld_plank{i}', c, 101 + i, a, mo, .5, .9, (-.74, .74)), f'ld_p{i}', lambda q: [(tyres(q, -.5, L) * (q.NG[:, 2] > .6), '#241f1b', .30)]) for i, (c, a, mo) in enumerate((('#75624e', .50, .45), ('#5f4b3a', .25, .70), ('#94795a', .10, .10)))]; x = 0.
    while x < L - .02:
        e = min(L, x + float(r.uniform(.17, .21))); e = L if L - e < .08 else e; y0, y1 = -w - r.uniform(0, .05), w + r.uniform(0, .06); m = pl[int(np.searchsorted((.6, .88), r.random()))]; rbox(b, x + .005, e - .005, y0, y1, -.055, 0., m, .006, 'u' if x > .3 else '', 'y', end=k.t.end); x = e
    for y in (-w + .10, w - .10): rbox(b, -.02, L + .02, y - .075, y + .075, -.24, -.055, k.wood, .014, '', 'x', end=k.t.end)
    X = (.16, 2.32, 4.5, 6.68, L - .16)
    for i, x in enumerate(X):
        for y in (-w + .10, w - .10): tubes(b, (x + r.uniform(-.03, .03), y, lo - .2), (x, y, -.24), .130, .108, k.t.pole, k.t.end, 8, 2, .02); rockform(b, x, y * 1.05, lo + .05, .30, .26, .22, k.t.rock, 990 + i * 2 + (y > 0), 1, 6, .1, low=-9)
        rbox(b, x - .06, x + .06, -w - .16, w + .16, -.40, -.24, k.wood, .012, '', 'y', end=k.t.end); rbox(b, x + .10, x + .16, -w - .10, w + .10, -2.72, -2.58, k.old, .008, '', 'y')
    for i, (a, e) in enumerate(zip(X[:-1], X[1:])):                                 # braces towards the trail
        y = -w + .10 - .13; p, q = (a, -.45), (e, -2.60); p, q = (p, q) if i % 2 == 0 else ((e, -.45), (a, -2.60)); beam(b, (p[0], y, p[1]), (q[0], y, q[1]), .045, .13, k.old); beam(b, (a, y + .02, -2.65), (e, y + .02, -2.65), .05, .13, k.old); beam(b, (q[0], y, -2.75), (p[0], y, -4.7), .045, .13, k.old)
    [rbox(b, .1, L - .1, w - .02, w + .02, z, z + .16, k.old, .008) for z in np.arange(-4.6, -.5, .42)]
    with side(b, w): [rbox(b, .16, 2 * w - .16, -.13 + .16, .0 + .16, z, z + .15, k.old, .008, 'b') for z in (-1.5, -3.2, -4.4)]
    for i, (x, y, z, m) in enumerate(((1.2, -.15, lo, None), (1.75, .1, lo, None), (1.45, -.05, lo + .62, None), (5.35, -.1, lo, None), (5.9, .12, lo, None))): sack(b, k, x, y, z, .34, .28, .36, m, 20 + i, True, i * 37)
    heap(b, k, 7.7, -.05, lo, .75, .55, .55, 5, 14, 5); [sepet(b, k, x, -.35, lo, 1., f, rot) for x, f, rot in ((3.1, True, 10), (3.7, False, -15))]
    for x in (.02, .52): beam(b, (x + 4.25, -w - .62, lo), (x + 4.25, -w - .04, -.02), .05, .08, k.wood)            # ladder up to the dock
    [b.tube([(4.27, -w - .62 + .58 * t, lo + (abs(lo) - .02) * t), (4.77, -w - .62 + .58 * t, lo + (abs(lo) - .02) * t)], .022, k.t.pole, 4) for t in np.arange(.06, .99, .068)]
    tubes(b, (L - .35, w + .16, -2.6), (L - .35, w + .16, 2.15), .085, .075, k.t.pole, k.t.end, 8); b.tube([(L - .35, w + .16, 1.7), (L - .35, w - .02, 1.76), (L - .35, w - .10, 1.70)], .014, k.iron, 5); b.lathe([(.055, 0), (.075, .02), (.065, .15), (.03, .19), (0, .2)], P.plain('ld_lamp', '#f0d9a0', .3, .5, .4, emit=.25), 8, L - .35, w - .10, 1.48)
    feet = [(x, -w - .1, lo) for x in (.6, 2.8, 6.0, 8.4)]; blades(b, k.t.grass, [(0, -w - .1, lo), (L, -w - .1, lo)], 48, .36, 9); ferns(b, k, feet, 11, .45); b.extras = dict(kind='wall', top=[[0., 0.], [L, 0.]], surf='wood', half=.75, body=5.0); return b


def cable_post():
    """Portal of round timber for the goods cable: two ropes run along x at y = ±0.7, z = 6.2 over iron wheels; small tin hat, stays, ladder."""
    b = B('cable_post', 966); k = K(966, wood='#6f5038', old='#86694e'); st = P.shine('cp_steel', '#7d807c', .36, 2.6, .6, rust=.4); H_ = 6.72; rs = P.shine('cp_red', '#5b4038', .55, 1.4, .5, rust=.75)
    for s in (-1, 1): tubes(b, (0, s * 1.55, -1.2), (0, s * 1.12, H_), .160, .120, k.t.pole, k.t.end, 9, 3, .03); [rockform(b, .30 * math.cos(a), s * 1.5 + .30 * math.sin(a), .05, .22, .19, .16, k.t.rock, 700 + i + (s > 0) * 7, 1, 6, .12, low=-.3) for i, a in enumerate(np.arange(5) * TAU / 5)]
    tubes(b, (0, -1.75, H_ - .10), (0, 1.75, H_ - .10), .135, .125, k.t.pole, k.t.end, 10, 2, .01); tubes(b, (.02, -1.45, 3.35), (.02, 1.45, 3.35), .085, .08, k.t.pole, k.t.end, 8); beam(b, (-.13, -1.42, 3.45), (-.13, 1.10, 6.45), .05, .13, k.old); beam(b, (.13, 1.42, 3.45), (.13, -1.10, 6.45), .05, .13, k.old); [b.tube([(.165 * math.cos(a), s * 1.13 + .165 * math.sin(a), z) for a in np.arange(10) * TAU / 10], .016, k.iron, 4, closed=True) for s in (-1, 1) for z in (H_ - .22, 3.42)]
    for s in (-1, 1):
        y = s * .70; rbox(b, -.36, .36, y - .055, y - .025, 6.12, 6.31, rs, .008); rbox(b, -.36, .36, y + .025, y + .055, 6.12, 6.31, rs, .008); [b.tube([(x, y, 6.3), (x, y, H_ - .16)], .018, k.iron, 5) for x in (-.16, .16)]
        for x in (-.28, .28):
            with b.at(x=x, y=y, z=6.13, rx=90): b.lathe([(0, -.024), (.095, -.024), (.075, 0), (.095, .024), (0, .024)], st, 12)
    P4 = lambda s: [(-.75, s * 2.0, H_ + .06), (.75, s * 2.0, H_ + .06), (.75, 0, H_ + .62), (-.75, 0, H_ + .62)]; tn = M.tin('cp_tin', '#8b8f8a', .6, 31, moss=.2)
    for s in (-1, 1): q = P4(s); uv = ((0, 0), (1.5, 0), (1.5, 2.1), (0, 2.1)); b.face(q if s < 0 else [q[1], q[0], q[3], q[2]], tn, uv); b.face([(p[0], p[1], p[2] - .03) for p in (q[::-1] if s < 0 else [q[0], q[1], q[2], q[3]])], k.soffit); [beam(b, (x, s * 1.9, H_ + .03), (x, 0, H_ + .56), .05, .08, k.wood) for x in (-.68, .68)]
    [beam(b, (x, -1.2, H_ + .03), (x, 1.2, H_ + .03), .08, .09, k.wood) for x in (-.62, .62)]; [tubes(b, (0, 0, H_), (0, 0, H_ + .55), .06, .055, k.t.pole, None, 6) for _ in (0,)]
    for s in (-1, 1): b.tube([(0, s * 1.14, H_ - .35), (2.6, s * 2.0, .05)], .011, st, 4); b.tube([(0, s * 1.14, H_ - .35), (-2.6, s * 2.0, .05)], .011, st, 4); [b.box(sx * 2.6 - .05, sx * 2.6 + .05, s * 2.0 - .05, s * 2.0 + .05, -.3, .16, k.old) for sx in (-1, 1)]
    for i in range(15): z = .55 + i * .38; y = -1.55 + .43 * (z + 1.2) / 7.9; b.tube([(-.24, y - .10, z), (.24, y - .10, z)], .020, k.t.pole, 5)
    for x in (-.22, .22): b.tube([(x, -1.62, .1), (x, -1.30, 6.1)], .024, k.t.pole, 5)
    im = canvas(260, 260, None); write(im, '3', (130, 130), 230, CREAM, 'BarlowCondensed-700'); m = painted('kd_cpno', im, '#7a2f22', .2, .35, 4)
    with b.at(x=-.17, y=1.42, rot=-90): b.quad((-.22, -.02, 2.15), (.22, -.02, 2.15), (.22, -.02, 2.59), (-.22, -.02, 2.59), m)
    blades(b, k.t.grass, [(-.4, -1.75, 0), (.4, -1.75, 0)], 26, .32, 5); blades(b, k.t.grass, [(-.35, 1.2, 0), (-.35, 1.9, 0)], 22, .32, 6, (-.5, 0, 0)); ferns(b, k, [(-.35, -1.75, 0), (.4, 1.3, 0)], 7, .4); b.extras = dict(kind='prop', cable=[[-.70, 6.215], [.70, 6.215]]); return b


def cable_basket():
    """Basket of the goods cable with sacks and fresh tea; the origin is on the cable, it travels along x, its bottom hangs at z = -1.75."""
    b = B('cable_basket', 967); k = K(967, wood='#7a5a40', old='#8f7358'); ir = P.shine('cb_iron', '#585a58', .64, 1.2, .5, rust=.55); rs = P.shine('cb_red', '#5b4038', .55, 1.4, .5, rust=.75); z0, z1 = -1.75, -1.32; X, Y = .72, .50
    for x in (-.20, .20):
        with b.at(x=x, y=0, z=.075, rx=90): b.lathe([(0, -.028), (.085, -.028), (.065, 0), (.085, .028), (0, .028)], ir, 12)
    rbox(b, -.25, .25, -.062, -.040, -.05, .085, rs, .008); rbox(b, -.25, .25, .040, .062, -.05, .085, rs, .008); b.tube([(0, 0, -.02), (0, 0, -.42)], .022, ir, 6); b.tube([(.05 * math.sin(a), 0, -.47 + .06 * math.cos(a)) for a in np.linspace(0, TAU, 9)[:-1]], .015, ir, 5, closed=True)
    for sx in (-1, 1):
        for sy in (-1, 1): b.tube([(0, 0, -.50), (sx * X * .96, sy * Y * .96, z1 + .04)], .011, ir, 4)
    wk = P.wicker('cb_wick', '#a27a48', .034); n = 7
    for i in range(3): zz = z0 + .06 + i * .135; [rbox(b, -X, X, y - .012, y + .012, zz, zz + .105, k.old, .005) for y in (-Y, Y)]; [rbox(b, x - .012, x + .012, -Y, Y, zz, zz + .105, k.old, .005, '', 'y') for x in (-X, X)]
    [rbox(b, x - .035, x + .035, y - .035, y + .035, z0, z1 + .05, k.wood, .008, '', 'z') for x in (-X, X) for y in (-Y, Y)]; rbox(b, -X, X, -Y, Y, z0, z0 + .05, k.old, .008); b.tube([(-X, -Y, z1 + .04), (X, -Y, z1 + .04), (X, Y, z1 + .04), (-X, Y, z1 + .04)], .017, ir, 5, closed=True)
    sack(b, k, -.36, .10, z0 + .05, .29, .27, .34, None, 3, True, 20); sack(b, k, .36, .16, z0 + .05, .28, .25, .33, None, 4, True, -40); bohca(b, .14, -.17, z0 + .10, .34, M.check('cb_cl', '#a8342a', '#e2d5b8', .13), 6); heap(b, k, -.32, -.22, z0 + .30, .30, .22, .26, 7, 11, 4)
    r = np.random.default_rng(4)
    for i in range(26): a = r.uniform(0, TAU); p = np.array([r.uniform(-.6, .2), -.46 + r.uniform(0, .2), z1 + r.uniform(-.06, .06)]); d = np.array([math.cos(a) * .6, -abs(math.sin(a)) * .7, r.uniform(-.2, .8)]); d /= np.linalg.norm(d); s = np.cross(d, (.3, .2, 1.)); s /= np.linalg.norm(s); l = r.uniform(.06, .11); q = (p, p + d * l * .5 + s * l * .25, p + d * l, p + d * l * .5 - s * l * .25); b.face(q, k.leaf, ((.5, 0), (1, .5), (.5, 1), (0, .5))); b.face(q[::-1], k.leaf, ((0, .5), (.5, 1), (1, .5), (.5, 0)))
    b.extras = dict(kind='prop', hang=[0., 0., 0.], bottom=z0); return b


PROPS = {f.__name__: f for f in (rope_bridge_16, arch_bridge_12, tin_roof_10, side_roof_12, loading_dock_9, cable_post, cable_basket)}


# ==================================================================================================== how much of the picture each part gets
def _by(d, table):
    """Factor per triangle by the name of its material: ((part of the name, factor), …)."""
    return np.array([next((f for s, f in table if s in m.name), 1.) for m in d.mats])[d.mat]


def _w(top=1.35, low=.55, zl=-3.0, zmin=-6.0, half=1.45, far=1.0, by=()):
    """Riding surface first, the foot of the thing last."""
    def f(d): c = d.V[d.tri].mean(1); w = np.interp(c[:, 2], (zmin, zl, -.4, .1), (low, .80, 1., 1.05)); return np.where((d.fn[:, 2] > .7) & (np.abs(c[:, 1]) < half) & (c[:, 2] > -.9), top, w) * _by(d, by)
    return f


def _side(d):
    c = d.V[d.tri].mean(1); n = d.fn; w = np.interp(c[:, 2], (-6.5, -4.4, -2.4, -.3), (.42, .62, .88, 1.)); w = np.where((n[:, 2] > .7) & (np.abs(c[:, 1]) < 1.5) & (c[:, 2] > -.1), 1.30, w); w = np.where((c[:, 1] < -1.59) & (n[:, 1] < -.5), .10, w); return np.where((n[:, 0] > .8) & (np.abs(c[:, 1]) < 1.75), .3, w)


def _side_eyes(box): L = 12.0; return np.array([(x, y, z) for x in (-42, -24, -13, -7, -3, 1, 5, 9) for y, z in ((0, 3.4), (2.2, 3.0), (3.6, 4.0), (5.5, 4.5))] + [(x, 3.0, z) for x in (-9, -3, 3, 8) for z in (1.2, 2.0)] + [(-16, 2.5, 1.0), (-9, 0, .8), (L + 6, 2.5, 2.0), (L + 10, 3.5, .5), (L + 4, 0, 3.0)], np.float32)


WEIGHT = {'cable_post': lambda d: np.where(d.V[d.tri].mean(1)[:, 0] > 20, 1.75, 1.) * _by(d, (('ks', .6), ('cp_tin', .9))), 'rope_bridge_16': _w(1.35, .5, by=(('kh961', .10), ('rb_under', .30), ('rb_stone', .50), ('rbsign', 2.4), ('kd_lash', 1.5), ('rb_post', 1.45), ('rb_hand', 1.2))), 'arch_bridge_12': _w(1.35, .6, by=(('ab_stone', .72), ('ab_kerb', 1.1))), 'tin_roof_10': _w(1.70, .6, half=3., by=(('tr_wall', .85),)), 'side_roof_12': _side, 'loading_dock_9': _w(1.35, .6)}
LOW = {n: 1.0 for n in WEIGHT}
def _tin_eyes(box):
    """Ridden from the left over a ramp: the end wall with gate and hay loft is seen from close by, from the middle of the trail and beside it."""
    from atlas import eyes
    return np.concatenate([eyes(box), np.array([(x, y, z) for x in (-30, -16, -9, -5, -2.5) for y in (-3.2, -1.2, 0, 1.2, 3.2) for z in (-2.6, -.6, 1.6, 3.6)], np.float32)])


CAMS = {'side_roof_12': _side_eyes, 'tin_roof_10': _tin_eyes}
KW = {'tin_roof_10': dict(eye=np.array([(-10., 0., 8.)], np.float32)), 'rope_bridge_16': dict(gloss=12), 'arch_bridge_12': dict(gloss=12), 'loading_dock_9': dict(gloss=12)}      # the sky in the tin as the rider sees it from close behind: a sheen, not a white mirror
VIEWS = {'rope_bridge_16': [((-9, .4, 3.4), (6, 0, -.3), 50), ((8, -15, 3.0), (8, 0, -1), 60), ((-3, -2.2, 1.9), (3, .3, -.1), 60)], 'arch_bridge_12': [((-8, .6, 3.4), (6, 0, -.2), 50), ((2, -16, 1.0), (6, 0, -2.8), 48), ((-1.5, -1.0, 1.9), (3, .2, .2), 60)], 'tin_roof_10': [((-13, -3.5, 3.4), (4, 0, -1.8), 44), ((-3, -13, 1.5), (4.5, 0, -2.4), 46), ((-2.5, -.6, 2.0), (3, .2, 0), 60)], 'side_roof_12': [((-9, 3.0, 4.0), (5, 0, -1.0), 50), ((-7, 11, 1.5), (4, 1, -3.0), 52), ((-3, .6, 2.0), (3, -.2, 0), 60)],
         'loading_dock_9': [((-9, -5.5, 3.2), (4, 0, -1.8), 48), ((1, -12, .5), (4.5, 0, -2.3), 48), ((-2.5, -.4, 1.9), (3, .1, 0), 60)], 'cable_post': [((-9, -4, 3.5), (0, 0, 3.4), 48), ((-3, -2.5, 6.6), (0, 0, 6.3), 50)], 'cable_basket': [((-3.6, -1.6, .4), (0, 0, -.9), 46), ((-1.4, -3, -.2), (0, 0, -.9), 46)]}
