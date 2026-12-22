"""The trophy helmet: a full-face shaped like an angry mountain goat (the goggles are its eyes). Millimetres, game axes."""
from gear_head_base import *
from gear_head_tex import noise
from gear_head_helmets2 import H, region
from scipy.interpolate import CubicSpline


def sweep(mesh, f, ss, sides, mat, uv, tip=None, tag='horn'):
    """Closed tube around f(s, a) -> point; normals by differences. uv(s, a01) -> atlas uv."""
    a = np.linspace(0, 2 * math.pi, sides, endpoint=False); loops = []
    for s in ss:
        P = f(np.full(sides, s), a); e = 0.012; U = f(np.full(sides, min(s + e, 1.0)), a) - f(np.full(sides, max(s - e, 0.0)), a); V = f(np.full(sides, s), a + 0.12) - f(np.full(sides, s), a - 0.12)
        N = unit(np.cross(V, U)); N = N * np.sign(np.sum(N * (P - P.mean(0)), 1))[:, None]; loops.append((P, N, uv(np.full(sides, s), a / (2 * math.pi)), uv(np.array([s]), np.array([1.0]))[0]))
    strips(mesh, loops, mat, True, tag)
    if tip is not None:
        P, N, U, u1 = loops[-1]; d = unit(tip - P.mean(0)); t = Mesh(); n = len(P); t.add(np.vstack([P, tip[None]]), np.vstack([N, d[None]]), [(i, (i + 1) % n, n) for i in range(n)], mat, np.vstack([U, U.mean(0)[None]]), None, tag); t.orient(); mesh.merge(t)


def frames(pts, up=(0, 0, 1.0)):
    """Spline through pts (parameter 0..1 by arc length) with a twist-free frame."""
    P = np.asarray(pts, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); c = CubicSpline(L / L[-1], P); g = np.linspace(0, 1, 200); T = unit(c(g, 1)); u = np.asarray(up, float); n = [unit(u - T[0] * (u @ T[0]))]
    for i in range(1, len(g)): n.append(unit(n[-1] - T[i] * (n[-1] @ T[i])))
    n = np.array(n); return c, lambda s: (lambda N, D: (N, np.cross(D, N)))(unit(np.stack([np.interp(s, g, n[:, k]) for k in range(3)], 1)), unit(c(s, 1))), L[-1]


def lock(mesh, pts, w, t, uv, flat=(0, 0, 1.0), rings=(0, .3, .62, .85), sides=6, mat='PAINT', root=1.0):
    """Carved strand of hair: flattened, pointed."""
    c, fr, L = frames(pts, flat); k = lambda s: root + (1 - root) * sstep(0, .3, s); f = lambda s, a: c(s) + fr(s)[0] * (k(s) * np.cos(a) * w / 2 * np.sqrt(np.clip(1 - s ** 1.7, 0, 1)) * (0.75 + 0.5 * s * (1 - s) * 2))[:, None] + fr(s)[1] * (k(s) * np.sin(a) * t / 2 * np.sqrt(np.clip(1 - s ** 2, 0, 1)))[:, None]
    sweep(mesh, f, rings, sides, mat, uv, tip=c(1.0), tag='lock')


def fur_field(h, mask, flow, seed=7, n=2900, length=(20, 30), width=(6.5, 9.5)):
    """Carved fur for the height map: overlapping pointed locks along flow(qx, qy) (atlas plane, x forward, y up). Returns height (mm) and shade."""
    rng = np.random.default_rng(seed); K = h.K / 2.36; m_ = 80; H_, S = np.zeros((1024 + 2 * m_, 1024 + 2 * m_), np.float32), np.ones((1024 + 2 * m_, 1024 + 2 * m_), np.float32); ys, xs = np.nonzero(mask > 0.5); pick = rng.choice(len(xs), n, replace=False)
    px, py = xs[pick].astype(float), ys[pick].astype(float); q = np.stack([(px - h.CX) / h.K, (h.CY - py) / h.K], 1); d = unit(flow(q)); d = np.stack([d[:, 0], -d[:, 1]], 1); d = unit(d + rng.normal(size=d.shape) * 0.10)
    order = np.argsort(-(px * d[:, 0].mean() + py * d[:, 1].mean()))              # downstream first, the next row overlaps it
    for i in order:
        l, w = rng.uniform(*length) * K, rng.uniform(*width) * K; R = int(l) + 3; x0, y0 = int(px[i]) - R, int(py[i]) - R; x1, y1 = x0 + 2 * R, y0 + 2 * R
        yy, xx = np.mgrid[y0:y1, x0:x1]; x0, x1, y0, y1 = x0 + m_, x1 + m_, y0 + m_, y1 + m_; dx, dy = xx - px[i], yy - py[i]; bend = rng.uniform(-.25, .25); t = (dx * d[i, 0] + dy * d[i, 1]) / l + 0.35; c = (-dx * d[i, 1] + dy * d[i, 0]) / w + bend * (t - 0.4) ** 2
        half = 0.5 * np.sqrt(np.clip(np.minimum(t * 4, 1), 0, 1)) * np.clip((1 - t) * 1.45, 0, 1) ** 0.62; inn = (t > 0) & (t < 1) & (np.abs(c) < half)
        if not inn.any(): continue
        r = np.abs(c) / np.maximum(half, 1e-3); z = (0.25 + 1.15 * t) * np.sqrt(np.clip(1 - 0.75 * r ** 2, 0, 1)) + 0.13 * np.cos(c * 24 + rng.uniform(0, 6)); H_[y0:y1, x0:x1][inn] = z[inn]; S[y0:y1, x0:x1][inn] = (0.62 + 0.38 * np.clip(t * 1.5, 0, 1) - 0.18 * r ** 3)[inn]
    return H_[m_:-m_, m_:-m_], S[m_:-m_, m_:-m_]


def keci(quick=False):
    def F(p):
        x, y, z = p[..., 0], p[..., 1], np.abs(p[..., 2])
        dome = sell(p, (-12, 10, 0), (143, 127, 129), (2.1, 2.1, 2.1)); nape = sell(p, (-40, -38, 0), (108, 82, 111), 2.4)
        jaw = smax(se2(x - 14, z, 160, 110, 1.72), np.abs(y + 86 - 0.05 * (x - 60)) - 45, 26); snout = sell(p, (146, -80, 0), (50, 41, 49), 2.2)
        return smin(smin(smin(dome, nape, 52), jaw, 42), snout, 30)
    h = Helm('helmet_keci', F, rough=0.62); B, R, m, V = h.B, h.R, h.m, h.vent; P, C = h.paint, B.cyl
    # ---- grin, cheek hollows
    grin = C(round_poly([(-24, -99), (0, -100, 90), (36, -97, 60), (70, -86, 40), (92, -73, 5), (95, -85, 9), (72, -105, 40), (38, -117.5, 60), (0, -120.5, 90), (-24, -119.5)], 0)); R.add(grin, 4.6, 2.6, hmax=15, turn=24)
    port = B.cyl(round_poly([(0, 56), (70, 54, 90), (146, 43, 24), (153, -6, 44), (141, -40, 24), (76, -47, 60), (30, -41, 40), (0, -39)], closed=False))
    bottom = B.cut(lambda x, z: interp(x, [-150, -100, -60, -20, 20, 70, 120, 190], [-92, -95, -103, -115, -124, -126, -126, -125]))
    op = Outline(R, port, False, into=(-20, 20), hmax=16, turn=17); ob = Outline(R, bottom, False, into=(0, 20), hmax=20, turn=24)
    # ---- nostrils, ear holes, exhaust slits like gills
    V(B.front(spline([(9, -73), (13, -61), (23, -56), (31, -61), (29, -71), (20, -73), (15, -80)], True)), depth=8, draft=1.6, hmax=12, turn=44, floor='dark')
    for i in range(3): V(B.side(round_poly([(-62 - 19 * i, 66 - 3 * i, 3), (-72 - 19 * i, 64 - 4 * i, 3), (-80 - 18 * i, 38 - i, 3), (-70 - 18 * i, 39 - i, 3)])), depth=12, draft=1.6, turn=66, hmax=30)
    V(B.rear(round_poly([(12, -46, 4), (46, -42, 6), (54, -54, 6), (42, -66, 6), (12, -64, 4)])), depth=12)
    # ---- champion ribbon on the back
    c = np.array([-160.0, 58, 0]); q = B.rear([(0, 57)]); X0 = B.P(q)[0]; h.patch('txt', B.rear(round_poly([(0, 70), (58, 67), (58, 45), (0, 47)], 0, closed=False)), (X0, (0, 0, 1), (0, 1, 0)), (606, 922, 3.4), mid=True)
    h.close_shell(ob, op, size=33); print('  shell', h.shell_tris, 'half', len(m.F))
    h.inside_full(ob, op, size=50, chin=((78, -84, 0), (92, 56, 84))); print('  inside', len(h.mi.F))
    # ---- horns
    hb = (330, 768, 540, 92); huv = lambda s, a: np.stack([hb[0] + 4 + s * (hb[2] - 8), hb[1] + 3 + (1 - np.abs(1 - 2 * a)) * (hb[3] - 6)], 1) / 1024
    c, fr, L = frames([(20, 66, 70), (16, 104, 92), (-10, 146, 113), (-60, 175, 132), (-120, 172, 148), (-170, 138, 158), (-196, 88, 162), (-194, 44, 158)], (1.0, 0, 0)); nr = 10; ph = lambda s: nr * (s / 0.86) ** 0.86
    rad = lambda s: np.interp(s, [0, .1, .3, .55, .78, .93, 1], [26, 25.5, 23, 18.5, 12, 5.5, 1.2])

    def horn_(s, a):
        f = ph(s) % 1.0; saw = np.where(f < 0.3, f / 0.3, 1 - (f - 0.3) / 0.7) ** 1.0 * (s < 0.86); front = 0.5 + 0.5 * np.cos(a); r = rad(s) * (1 + saw * (0.05 + 0.17 * front ** 1.4) * np.clip((0.95 - s) * 4, 0, 1)); n, b = fr(s)
        return c(s) + n * (np.cos(a) * r * 1.14)[:, None] + b * (np.sin(a) * r * 0.86)[:, None]
    s1 = 0.06; Td = unit(c(s1) - c(0.0))

    def horn(s, a):                                        # the root ring is sheared so that it follows the shell 5 mm below the surface: no gap outside, nothing inside
        P0 = horn_(np.zeros(len(a)), a); lo_, hi_ = np.full(len(a), -30.0), np.full(len(a), 40.0)
        for _ in range(30): md = (lo_ + hi_) / 2; o = h.F(P0 + Td * md[:, None]) > -5.0; hi_ = np.where(o, md, hi_); lo_ = np.where(o, lo_, md)
        return horn_(s, a) + Td * (lo_ * np.clip(1 - s / s1, 0, 1))[:, None]
    ss = sorted([0.0] + [((k + e) / nr) ** (1 / 0.86) * 0.86 for k in range(nr) for e in (0.02, 0.3, 0.62)][1:] + [0.88, 0.935, 0.975]); sweep(m, horn, ss, 8, 'PAINT', huv, tip=c(1.0)); print('  horn', len(m.F))
    # ---- ears: cupped leaves below the horns
    for side in (1, -1):
        g = Mesh(); u, v = np.linspace(0, 1, 6), np.linspace(-1, 1, 5); A, Bv = np.meshgrid(u, v, indexing='ij'); half = 17 * np.sin(np.pi * np.clip(A * 0.86 + 0.14, 0, 1)) ** 0.75 + 0.6 * (1 - A); half[-1] = 0.4
        th_ = 1.6 * np.sqrt(np.clip(1 - Bv ** 2, 0, 1)) * np.clip((1 - A) * 6, 0, 1); cup = 8 * Bv ** 2 * np.sin(np.pi * np.clip(A * 0.9 + 0.1, 0, 1)); X = np.stack([-20 - 14 * A + cup + Bv * half * 0.30 + side * th_, 56 - 2 * A - 24 * A ** 2 + Bv * half * 0.95, 112 + 64 * A], -1)
        du, dv = np.gradient(X, axis=0), np.gradient(X, axis=1); N = unit(np.cross(du, dv).reshape(-1, 3)); N *= (1 if (N.mean(0) @ [1, -.1, .1]) * side > 0 else -1); eu = np.stack([(884 if side > 0 else 954) + 34 + Bv.ravel() * half.ravel() * 1.7, 772 + A.ravel() * 118], 1) / 1024
        g.add(X.reshape(-1, 3), N, grid_faces(6, 5), 'PAINT', eu, None, 'ear'); g.orient(); m.merge(g)
    # ---- brow: jagged, low in the middle, high outside
    line = lambda x, z: interp(z, [0, 14, 60, 86, 118], [59, 62, 90, 88, 54]) - 0.36 * (x - 112)
    T = Tunnel(lambda p: (p[..., 1] - line(p[..., 0], np.abs(p[..., 2]))) * 0.82, -30, 2.4, lo=(40, -20), hi=(200, 200), step=0.8); h.T = T
    tq = lambda pts: [(*T.top([(x, z)])[0], r) for x, z, r in pts]
    out = round_poly(tq([(142, 0, 0), (157, 12, 3), (150, 21, 3), (165, 31, 3), (152, 41, 3), (161, 53, 3), (143, 61, 3), (148, 75, 3), (124, 82, 4), (120, 97, 5), (88, 103, 8), (74, 98, 8), (92, 62, 30), (106, 0, 0)]), closed=False); lo, hi = out.min(0) - 2, out.max(0) + 2; lo[1] = 0; bw = h.rect(12, 762, 1.55, (lo[0], 0)); h.charts.append((T, bw, tuple(lo), tuple(hi), 3.0))
    plate(m, T, out, 9.0, ('PAINT', bw.uv), ('PAINT', bw.uv), closed=False, into=(118, 40), bevel=1.6, size=24, hmax=18, turn=36, bot_size=60); print('  brow', len(m.F), bw(lo[None])[0], bw(hi[None])[0])
    # ---- fringe and goatee
    luv = lambda s, a: np.stack([884 + 6 + a * 120, 900 + 4 + s * 110], 1) / 1024
    def on(x, z, off): q_ = B.top([(x, abs(z))]) if abs(z) > 1e-6 else B.snap(B.top([(x, 1e-6)])); p_ = B.P(q_)[0] + B.N(q_)[0] * off; p_[2] = z; return p_
    for z, x0_, x1_, w in ((15, 44, 122, 27), (31, 40, 114, 26), (47, 30, 101, 24)): lock(m, [on(x0_ - 5, z * .8, -7), on(x0_ + (x1_ - x0_) * .17, z * .86, 3.5), on(x0_ + (x1_ - x0_) * .6, z * .97, 7), on(x1_, z * 1.1, 11)], w, 11, luv, flat=(0, .2, 1), rings=(0, .2, .55, .83), root=0.6)
    lock(h.mc, [on(24, 0, -7), on(46, 0, 5), on(88, 0, 10), on(125, 0, 14)], 30, 13, luv, sides=6, rings=(0, .2, .55, .83), root=0.6)
    lock(h.mc, [(169, -113, 0), (167, -138, 0), (168, -168, 0), (156, -200, 0)], 28, 20, luv, sides=8, rings=(0, .25, .5, .75, .9), root=0.55)
    lock(m, [(166, -112, 11), (163, -134, 15), (161, -160, 17), (149, -183, 13)], 21, 15, luv, root=0.55)
    # ---- paint: 1 = horns, brow and nose, 2 = teeth, blaze and inner ears, 3 = gold
    rp = lambda pts, r=0: C(round_poly(pts, r, closed=False)); rng = np.random.default_rng(12)

    def jag(pts, amp, step, r=0):                          # border of pointed hair tufts along a line (arc mm, y)
        L = np.asarray(pts, float); t = np.arange(L[0, 0], L[-1, 0], step); out_ = [L[0]]
        for k, x in enumerate(t[1:]): y = np.interp(x, L[:, 0], L[:, 1]); out_.append((x + rng.uniform(-.2, .2) * step, y + (amp if k % 2 else 0) * rng.uniform(.35, 1.25)))
        return np.array(out_ + [L[-1]])
    low = [(-100, -30), (-90, -80), (-30, -105), (50, -105), (105, -70)]
    h.fill('R', np.vstack([C(jag([(0, -30), (60, -36), (100, -66), (150, -92), (230, -88), (300, -72), (412, -70)], 15, 6.3)), low]), 0.55)
    h.fill('R', h.grow(grin, 0.6), 0.5)
    th = []; top = lambda s: np.interp(s, [0, 36, 70, 92], [-102.6, -99.5, -88.8, -76.5]); bot = lambda s: np.interp(s, [0, 38, 72, 95], [-117.8, -114.8, -102.4, -84.5])
    for k in range(6):                                     # teeth: big in front, smaller towards the corners, one of gold
        a, b, d = 0.8 + k * 13.6, 13.2 + k * 13.6, [10, 9, 8, 7, 5.5, 4][k]; q = C(round_poly([(a, top(a)), (b, top(b)), (b - 1.0, top(b) - d, 2.5), (a + 0.6, top(a) - d, 2.5)], 0)); th.append(q); h.fill('B' if k == 1 else 'G', q, 0.16)
        if k < 5: a2, b2 = a + 7, b + 6; q = C(round_poly([(a2, bot(a2)), (b2, bot(b2)), (b2 - 1.4, bot(b2) + 4.2, 1.8), (a2 + 1.4, bot(a2) + 4.2, 1.8)], 0)); th.append(q); h.fill('G', q, 0.18)
    h.clear(93); P.poly('R', [(8, 758), (322, 758), (322, 1022), (8, 1022)])
    x0, y0, w, hh = hb; P.poly('R', [(x0 - 3, y0 - 3), (x0 + w + 3, y0 - 3), (x0 + w + 3, y0 + hh + 3), (x0 - 3, y0 + hh + 3)]); P.poly('rough', [(x0 - 3, y0 - 3), (x0 + w + 3, y0 - 3), (x0 + w + 3, y0 + hh + 3), (x0 - 3, y0 + hh + 3)], 105)
    for a, b in ((.80, 1.02),): xa, xb = x0 + 4 + a * (w - 8), x0 + 6 + b * (w - 8); box = [(xa, y0 - 3), (xb, y0 - 3), (xb, y0 + hh + 3), (xa, y0 + hh + 3)]; P.poly('B', box); P.poly('rough', box, 60); P.poly('metal', box, 235)
    P.poly('G', [(885, 772), (953, 772), (953, 894), (885, 894)]); h.island('txt', 'B', 0.4); tf = h.patch_tf('txt'); P.text('G', 'ŞAMPİYON', (0, 0.6), 12.4, tf=tf, stretch=1.02, over='B'); P.poly('rough', tf(np.array([(-60, -13), (60, -13), (60, 13), (-60, 13)])), 90)
    # ---- carved fur
    full = np.maximum(region(h, [h.poly]), (lambda yy, xx: (np.abs(np.hypot((xx - h.CX) / h.K, (yy - h.CY) / h.K) - 90) < 3.5) & (h.CY - yy > -62 * h.K))(*np.mgrid[0:1024, 0:1024]).astype(np.float32)); smooth = region(h, [h.grow(grin, 3)]); flow = lambda q: (lambda w: np.stack([-1 + 0.97 * w, (-0.30 - 0.5 * sstep(-5, -60, q[:, 1]) + 0.15 * sstep(30, 80, q[:, 1])) * (1 - w) - w], 1))(sstep(-30, -78, q[:, 0])[:, None][:, 0])
    z, sh = fur_field(h, full, flow); k = (1 - np.clip(smooth * 1.2, 0, 1)); P.mm = 2.36 / h.K; P.h += z * k
    from scipy.ndimage import gaussian_filter
    P.h += 1.8 * gaussian_filter(np.clip(region(h, th), 0, 1), 1.1)
    xx = (np.arange(w) - 4) / (w - 8); ring = 0.35 * np.sin(ph(np.clip(xx, 0, .86)) * 2 * math.pi * 4) * (xx < .86); P.h[y0:y0 + hh, x0:x0 + w] += (ring[None] + 0.22 * noise((hh, w), (3.0, 1.0), 5)).astype(np.float32)
    P.h[900:1020, 884:1016] += (0.34 * noise((120, 132), (16, 2.2), 9)).astype(np.float32); P.h[772:892, 954:1022] += (0.5 * noise((120, 68), (12, 1.5), 8)).astype(np.float32); P.h[760:1020, 10:322] += (0.45 * noise((260, 312), (2.0, 11), 6)).astype(np.float32)
    h.finish(not quick); h.ao *= (1 - k * (1 - sh)).astype(np.float32); return h


ALL3 = dict(helmet_keci=keci)
