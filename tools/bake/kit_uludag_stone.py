"""Rocks of the mountain kit (uludag): gneiss that breaks in layers. Straight joints and beds instead of a net of cracks, ledges with moss that hangs over them, round lichens, split-off slabs."""
import math
import numpy as np
from kit_street_parts import C, Mat, mix, sc, step
from noise import cells, fbm
from shape import B
import surf as S

TAU = 2 * math.pi
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)


def _lines(u, sp, seed, jit=.36):
    """Distance to the nearest of parallel lines at uneven distances of about sp; number of that line."""
    k = np.floor(u / sp).astype(np.int64); d = np.full(len(u), 9.0, np.float32); n = np.zeros(len(u), np.int64)
    for o in (-1, 0, 1):
        j = k + o; h = np.abs(np.sin((j * 127.1 + seed * 31.7)) * 43758.5453) % 1; e = np.abs(u - (j + .5 + (h - .5) * 2 * jit) * sp); m = e < d; d = np.where(m, e, d); n = np.where(m, j, n)
    return d.astype(np.float32), n


def gneiss(name='gneiss', seed=0, moss=.5, tone=('#5f6463', '#82857f', '#a3a196'), bed=(.10, .06, 1.), beds=.24, joint=.62, soil=.6, path=None, mossy=('#33491c', '#6c7f36', '#93a04a'), where=None, lichen=1.0, cracks=1.0, foot='#6e553a', pad=.055):
    """bed: normal of its layers; beds, joint: distance of the open beds and of the joints (metres); path: function (q) → 0..1 where tyres keep the stone clean; where: function (q) → more (+) or less (−) moss; pad: size of its cushions."""
    A, B2, D = (C(x) * np.array([1.17, 1.02, .79]) for x in tone); n0 = unit(bed); a1 = unit(np.cross(n0, (.35, 1., .1))); a2 = unit(np.cross(n0, a1) + a1 * .28)

    def f(q):
        s = seed * 17 + 3; w = np.stack([q.fbm(1.1, 3, .55, s + k) for k in (1, 2, 3)], 1) - .5; fw = np.stack([q.fbm(9, 3, .6, s + k) for k in (4, 5)], 1) - .5; X = q.P + w * .16; t = X @ n0 + fw[:, 0] * .010; u1 = X @ a1; u2 = X @ a2; L = np.column_stack([t, u1, u2]).astype(np.float32); side = 1 - step(np.abs(q.NG @ n0), .72, .92)          # side: faces that cut through the layers
        band = q.fbm((34, 1.6, 1.6), 3, .6, s + 6, P=L); wide = q.fbm((7, .8, .8), 3, .55, s + 7, P=L); big = q.fbm(.9, 4, .6, s + 8); mid = q.fbm(4.2, 5, .62, s + 9); fine = q.fbm(21, 4, .64, s + 10); gr = q.fbm(85, 2, .6, s + 11); _, _, sp, _ = cells(q.P, .016, .95, s + 12)
        c = mix(mix(A, B2, step(wide * .55 + mid * .45, .30, .68)), D, step(big * .6 + band * .4, .52, .78) * .8); c = sc(c, 1 + (.62 * (band - .5)) * (.35 + .65 * side)); c = sc(c, (.72 + .50 * mid) * (.74 + .52 * fine) * (.84 + .32 * gr) * np.where(sp > .93, 1.32, np.where(sp < .10, .70, 1.0))); c = mix(c, C('#a88560'), step(q.fbm((1.6, 1.6, 1.6), 5, .62, s + 13), .57, .74) * .34)
        # open beds and joints: straight, they start and end, their edges are chipped
        db, nb = _lines(t + (mid - .5) * .035, beds, s); dj, nj = _lines(u1 + (mid - .5) * .05, joint, s + 5); dk, nk = _lines(u2 + (mid - .5) * .05, joint * 1.35, s + 9); on = lambda n, lo, k: step(q.fbm(1.15, 3, .55, s + 14 + k, P=(q.P + (n[:, None] * np.array([[3.7, 5.1, 7.3]]))).astype(np.float32)), lo, lo + .10); mb, mj, mk = on(nb, .44, 0) * (.25 + .75 * side), on(nj, .50, 1), on(nk, .53, 2); wd = .0035 + .010 * step(mid, .42, .66); lb, lj, lk = step(db, wd * 1.5, wd * .5) * mb, step(dj, wd * 1.2, wd * .35) * mj, step(dk, wd, wd * .3) * mk; cr = np.clip(np.maximum(np.maximum(lb, lj), lk) * cracks, 0, 1); chip = np.maximum(np.maximum(step(db, .040, .010) * mb, step(dj, .032, .008) * mj), step(dk, .028, .008) * mk) * cracks * (1 - cr) * step(fine, .38, .62)
        c = mix(c, np.minimum(c * 1.42 + .012, .8), chip * .55); c = mix(c, c * .13, cr); st = step(q.fbm((7.5, 7.5, .75), 4, .6, s + 17), .54, .76) * (1 - np.clip(np.abs(q.NG[:, 2]) * 1.4, 0, 1)); c = sc(c, 1 - .42 * st)
        # lichens: round spots with a paler rim, grey green, black and a few ochre ones
        for size, lo, k in ((.19, .62, 18), (.085, .70, 19)):
            d, _, r, _ = cells((q.P + fw[:, :1] * .045).astype(np.float32), size, .85, s + k); R = size * (.16 + .30 * ((r * 7.13) % 1)); on_ = step(d, R, R * .80) * (r > lo) * lichen * step(big + .3 * mid, .50, .66); rim = step(d, R * .55, R * .9); z = (r * 13.7) % 1; lc = np.where((z < .55)[:, None], C('#aeb89c'), np.where((z < .80)[:, None], C('#3d403a'), np.where((z < .92)[:, None], C('#b48736'), C('#d3d4c8')))); c = mix(c, sc(lc, (.66 + .40 * fine) * (.82 + .30 * rim)), on_ * .74)
        pt = np.zeros(q.n, np.float32) if path is None else path(q); up = np.clip(q.N[:, 2], -.2, 1); _, e3, r3, _ = cells((q.P + w * .03).astype(np.float32), pad, .9, s + 23); cu = step(e3, 0, .33 * pad); ms = q.fbm(2.1, 5, .62, s + 24) + .12 * (mid - .5) + .05 * (cu * .6 + r3 * .8 - .7) + .42 * up + .10 * q.ao + .13 * np.maximum(cr, chip * .5) + (0 if where is None else where(q)); T = 1.0 - .30 * moss; ms = step(ms, T - .03, T + .035) * (moss > 0) * (1 - pt); dry = q.fbm(1.7, 3, .6, s + 26); mc = mix(mix(C(mossy[0]), C(mossy[1]), step(q.fbm(8, 4, .62, s + 25), .28, .70)), C(mossy[2]), step(r3 * .6 + dry * .5, .55, .85) * .8); c = mix(c, sc(mc, (.42 + .80 * fine) * (.50 + .62 * cu) * (.80 + .36 * r3)), ms)
        if path is not None: c = mix(c, sc(np.broadcast_to(C('#a29b8a'), (q.n, 3)), (.55 + .55 * fine) * (.86 + .3 * band)), pt * .42)
        if soil: lo_ = step(q.z + (mid - .5) * .45, .34, -.02) * soil * (1 - .4 * ms); c = mix(c, sc(np.broadcast_to(C(foot), (q.n, 3)), .5 + .9 * fine), lo_ * .8)
        c = mix(c, np.minimum(c * 1.45 + .012, .8), q.edge * .50 * (1 - ms)); c = sc(c, 1 - .60 * step(q.ao, .1, .9)); h = .035 * mid + .016 * fine + .010 * band * side + .012 * wide * side - .034 * cr - .008 * chip + .022 * ms * (.35 + .65 * cu) * (.6 + .5 * fine) + .003 * gr + .005 * (sp > .93); return dict(c=c, h=(h * (1 - .45 * pt)).astype(np.float32), paint=0., rough=.9)
    m = Mat(name, f, avg=(A + B2) * .45, rough=.9, spec=.2); m.n0 = n0; return m


def cut(b, N, h, mat, at=(0, 0, 0), bevel=.03, r=None, low=-9., smooth=False):
    """Body bounded by the planes N·p ≤ h (metres, seen from `at`), all its edges knocked off by a narrow uneven face."""
    from scipy.spatial import HalfspaceIntersection, ConvexHull
    r = r or b.r; N = np.array([unit(n) for n in N]); h = np.asarray(h, float); hull = lambda N, h: HalfspaceIntersection(np.column_stack([N, -h]), np.zeros(3)).intersections; V = hull(N, h); on = np.abs(V @ N.T - h) < 1e-6; n2, h2 = [], []
    if bevel:
        for a in range(len(N)):
            for c in range(a):
                k = on[:, a] & on[:, c]
                if k.sum() < 2 or N[a] @ N[c] > .90: continue
                W = V[k]; q = unit(N[a] + N[c]); x = r.normal(0, .10, 3); q = unit(q + x); n2.append(q); h2.append((W @ q).max() - bevel * r.uniform(.35, 1.7) if np.ptp(W @ q) < .05 else (W @ q).mean() - bevel * r.uniform(.2, .9))
        N, h = np.concatenate([N, n2]), np.concatenate([h, h2]); V = hull(N, np.maximum(h, .01))
    V = V + np.asarray(at, float); H = ConvexHull(V); g = {}; rn = float(r.random())
    for t, e in zip(H.simplices, H.equations): g.setdefault(tuple(np.round(e[:3], 3)), set()).update(t.tolist())
    for nn, ids in g.items():
        nn = np.array(nn); ids = np.array(sorted(ids)); c = V[ids].mean(0); u = V[ids[0]] - c; u = u - nn * (u @ nn); u /= np.linalg.norm(u) + 1e-9; v = np.cross(nn, u); o = np.argsort(np.arctan2((V[ids] - c) @ v, (V[ids] - c) @ u)); F = V[ids[o]]
        if F[:, 2].max() < low: continue
        b.face([tuple(p) for p in F], mat, None, rn, False, smooth)
    return V


def layered(b, x, y, z, rx, ry, H, mat, seed, n=3, rot=0.0, step_=.16, taper=.90, sides=7, bevel=.03, tilt=None, rough=.42, skip=None):
    """Block of n layers of rock, from z (in the earth) up to z + H. All layers share the faces of the block; on some sides an upper layer has broken off and leaves a ledge, sometimes it juts out a little."""
    r = np.random.default_rng(seed); n0 = getattr(mat, 'n0', np.array([0, 0, 1.])) if tilt is None else unit(tilt); a0 = math.radians(rot); cs = np.cumsum(np.concatenate([[0], r.uniform(.55, 1.5, n)])); cs = cs / cs[-1] * H; th = [TAU * (i + r.uniform(-.30, .30)) / sides for i in range(sides)]; R0 = np.array([r.uniform(.80, 1.10) for _ in th]); lean = [r.uniform(-.05, .24) for _ in th]; back = np.zeros(sides); top = None; turn = lambda d: np.array([d[0] * math.cos(a0) - d[1] * math.sin(a0), d[0] * math.sin(a0) + d[1] * math.cos(a0), d[2]])
    for i in range(n):
        lo, hi = cs[i] - (.05 if i else .0), cs[i + 1]; mid = (lo + hi) / 2; k = 1 - (1 - taper) * (mid / H) ** 1.3
        if i: back += np.where(r.random(sides) < rough, r.uniform(.4, 1.6, sides) * step_, r.uniform(-.018, .012, sides))
        if i == n - 1: back[int(r.integers(sides))] += .30
        N, h = [n0 + r.normal(0, .02, 3), -n0], [(hi - mid), (mid - lo)]
        for j, a in enumerate(th): d = np.array([math.cos(a), math.sin(a), lean[j]]); e = max(.22, R0[j] - back[j]) * k; w = math.hypot(math.cos(a) * rx, math.sin(a) * ry); N.append(turn(d)); h.append((e * w - lean[j] * (mid - H * .35)) / np.linalg.norm(d))
        top = cut(b, N, h, mat, (x, y, z + mid), bevel * r.uniform(.8, 1.3), r)
    return top


def shard(b, x, y, z, q, mat, seed, flat=.38, rot=0.0, lean=None):
    """Slab that came off: thin, angular, lies at the foot."""
    r = np.random.default_rng(seed + 900); n = r.integers(5, 7); up = unit(np.array([0, 0, 1.]) + (r.normal(0, .16, 3) if lean is None else np.asarray(lean, float))); a = math.radians(rot); N, h = [up, -up], [q * flat * .5, q * flat * .5]
    for i in range(n): t = a + TAU * (i + r.uniform(-.25, .25)) / n; N.append((math.cos(t), math.sin(t), r.uniform(-.25, .2))); h.append(q * r.uniform(.62, 1.05))
    return cut(b, N, h, mat, (x, y, z + q * flat * .3), 0, r)


def scatter_(b, m, rx, ry, seed, n=5, q=(.05, .13)):
    r = np.random.default_rng(seed)
    for i in range(n): a = r.uniform(0, TAU); s = r.uniform(*q); k = .95 + r.uniform(.0, .16); shard(b, math.cos(a) * rx * k, math.sin(a) * ry * k, 0, s, m, seed + i, .55, r.uniform(0, 360))


def fit(b, x0, x1, y0, y1):
    """Pushed together to the ground the stone took up before: places beside the lane, its shade on the ground and the light of the level depend on it."""
    V = np.array(b.v); lo, hi = V.min(0), V.max(0); V[:, 0] = x0 + (V[:, 0] - lo[0]) * (x1 - x0) / (hi[0] - lo[0]); V[:, 1] = y0 + (V[:, 1] - lo[1]) * (y1 - y0) / (hi[1] - lo[1]); b.v = [tuple(v) for v in V]; b.extras = dict(kind='rock'); return b


# ==================================================================================================== models
def rock_a():
    """Low block with a ledge, a piece of its top lies beside it."""
    b = B('rock_a', 11); m = gneiss('gneiss_a', 1, .50, bed=(.16, -.10, 1.), beds=.17, joint=.42); m.dens = 1.1; layered(b, 0, 0, -.44, .84, .68, 1.0, m, 117, 3, 20, .15, .92, 7, .030); shard(b, -.74, -.42, .02, .25, m, 5, .62, 30); shard(b, .70, -.46, -.03, .19, m, 6, .6, 70); scatter_(b, m, .86, .74, 21, 4); return fit(b, -0.81, 0.94, -0.72, 0.72)


def rock_b():
    """Tall one: the layers stand steep, a smaller block leans on its foot."""
    b = B('rock_b', 24); m = gneiss('gneiss_b', 2, .62, bed=(.42, .16, 1.), beds=.21, joint=.55); m.dens = 1.1; layered(b, .06, 0, -.59, .90, .62, 1.80, m, 246, 4, -15, .13, .84, 7, .034, (.34, .12, 1.)); layered(b, -.66, -.34, -.30, .40, .34, .66, m, 78, 2, 40, .12, .9, 6, .025, (.34, .2, 1.)); shard(b, .82, -.46, -.02, .22, m, 8, .55, 10); scatter_(b, m, 1.0, .68, 25, 5); return fit(b, -1.07, 0.82, -0.94, 0.83)


def rock_c():
    """Flat outcrop: broad plates like stairs, almost grown over."""
    b = B('rock_c', 33); m = gneiss('gneiss_c', 3, .80, bed=(-.14, .12, 1.), beds=.13, joint=.48); m.dens = 1.1; layered(b, 0, 0, -.32, .76, .96, .98, m, 338, 3, 8, .24, .92, 8, .028, None, .62); layered(b, .34, -.80, -.22, .36, .32, .38, m, 62, 2, 60, .14, .9, 6, .022); scatter_(b, m, .80, 1.0, 31, 5); return fit(b, -0.85, 0.81, -1.07, 1.06)


def boulder_a():
    """Big boulder split by the frost: two halves with a dark cleft, blocks that fell off."""
    b = B('boulder_a', 45); m = gneiss('gneiss_d', 4, .55, bed=(.13, .10, 1.), beds=.36, joint=.80); m.dens = 0.85; layered(b, .42, .10, -.49, 1.30, 1.36, 2.42, m, 452, 4, 10, .11, .90, 8, .055, None, .34); layered(b, -1.12, -.10, -.49, .62, 1.16, 1.78, m, 461, 3, -6, .12, .92, 7, .05, None, .34); layered(b, -.86, -1.42, -.25, .52, .42, .70, m, 65, 2, 25, .12, .92, 6, .035); layered(b, 1.24, -1.24, -.25, .46, .40, .62, m, 64, 2, 25, .1, .92, 6, .03); shard(b, .30, -1.52, .0, .27, m, 43, .6, 60); scatter_(b, m, 1.68, 1.5, 46, 7, (.07, .18)); return fit(b, -1.96, 1.4, -1.79, 1.5)


def boulder_b():
    """Broad back of rock with steps, its layers fall to one side."""
    b = B('boulder_b', 58); m = gneiss('gneiss_e', 5, .74, bed=(-.22, .10, 1.), beds=.28, joint=.75); m.dens = 0.85; layered(b, .10, .06, -.478, 1.96, 1.46, 2.22, m, 586, 4, 6, .14, .86, 9, .05, None, .50); layered(b, -1.55, -.80, -.35, .62, .52, .86, m, 66, 2, 30, .12, .92, 6, .035); shard(b, 1.55, -1.12, .02, .36, m, 51, .6, 0); shard(b, -.35, -1.56, .0, .30, m, 52, .6, 44); scatter_(b, m, 2.05, 1.58, 59, 7, (.07, .18)); return fit(b, -1.94, 2.07, -1.49, 1.79)


def bark(name='bark_old', lying=False, moss=.5):
    """Bark of an old fir on dead wood: thick plates with deep furrows along the trunk, broken across; bare grey wood where it has fallen off; moss from above."""
    A, D, W = C('#8b7865'), C('#4b3b2e'), C('#a99a86')

    def f(q):
        w = q.fbm(5, 3, .6, 1) - .5; P = q.P; al, ac = (P[:, 0], np.arctan2(P[:, 1], P[:, 2] - .26) * .30) if lying else (P[:, 2], np.arctan2(P[:, 1], P[:, 0]) * .32); X = np.column_stack([ac + w * .03, al * .30 + w * .02]).astype(np.float32); d, e, r, _ = cells(X, .052, .9, 7); X2 = np.column_stack([ac * 1.0 + w * .02, al * .55]).astype(np.float32); _, e2, r2, _ = cells(X2, .020, .9, 8); n = q.fbm(30, 4, .62, 4); big = q.fbm(1.5, 4, .6, 5); k = step(e, .001, .012); c = mix(D * .42, mix(A * .74, A * 1.20, r), k); c = sc(c, (.70 + .58 * n) * (.88 + .22 * r2) * (1 - .30 * step(e2, .004, 0))); li = step(q.fbm(8, 5, .65, 9) + big * .25, .70, .80); c = mix(c, C('#a9b39a'), li * .5)
        off = step(q.fbm((2.2, 2.2, 1.3), 4, .6, 11) + .10 * (r - .5), .615, .635); g = q.fbm((3, 60, 60) if lying else (60, 60, 3), 3, .6, 12); wc = sc(mix(W * .62, W, g), .8 + .4 * n); c = mix(c, wc, off); up = np.clip(q.N[:, 2], -.6, 1); low = step(q.z, .55, .0); ms = step(q.fbm(2.8, 5, .62, 6) + (.50 * up if lying else .30 * up + .34 * low), .92 - .22 * moss, .99 - .22 * moss); _, e3, r3, _ = cells(P.astype(np.float32), .042, .9, 23); c = mix(c, sc(mix(C('#3a511f'), C('#83953f'), np.clip(r3 * .6 + n * .6 - .1, 0, 1)), (.45 + .75 * n) * (.55 + .6 * step(e3, 0, .014))), ms); lo = step(q.z + w * .2, .14, -.02); c = mix(c, sc(np.broadcast_to(C('#5d4732'), (q.n, 3)), .5 + .9 * n), lo * .6)
        return dict(c=sc(c, 1 - .55 * step(q.ao, .15, .95)), h=(.018 * k * (.5 + .7 * r) * (1 - off) + .004 * n + .003 * g * off + .014 * ms * (.4 + .6 * step(e3, 0, .014))).astype(np.float32), paint=0., rough=.9)
    return Mat(name, f, avg=(A + D) / 2, rough=.9, spec=.1)


def root(b, p, e, r0, m, dip=.16):
    """Root that runs along the ground and dives into it."""
    p, e = np.asarray(p, float), np.asarray(e, float); q = [p + (0, 0, .10), p + (e - p) * .38 + (0, 0, .045), p + (e - p) * .72 + (0, 0, -.01), e - (0, 0, dip)]; b.tube(q, [r0, r0 * .74, r0 * .48, r0 * .22], m, 6)


def stump():
    """Stump of a felled fir, 0.55 m high: across the saw cut stands the strip of fibres that tore when the tree fell; roots, moss, honey fungus."""
    from kit_uludag_rocks import rings
    b = B('stump', 92); r = b.r; bk = bark('bark_stump', False, .62); en = rings('endgrain2', '#cfa66e', '#93693f'); bk.dens = en.dens = 1.4; n = 18; h = .50; ph = 1.3; rows = []; wild = r.uniform(.6, 1.4, n)
    for z, R, f in ((-.25, .50, .10), (-.02, .44, .085), (.12, .372, .045), (.30, .325, .018), (h - .03, .305, .008), (h, .292, .004)): rows.append([((R + f * math.cos(6 * TAU * i / n + ph) * wild[i]) * math.cos(TAU * i / n), (R + f * math.cos(6 * TAU * i / n + ph) * wild[i]) * math.sin(TAU * i / n), z) for i in range(n)])
    sid = b._sid()
    for j in range(5):
        for i in range(n): c = (i + 1) % n; b.quad(rows[j][i], rows[j][c], rows[j + 1][c], rows[j + 1][i], bk, .4, sid)
    T = np.array(rows[5]); b.face([tuple(p) for p in T], en, [(p[0], p[1]) for p in T]); b.face(rows[0][::-1], bk, None, .4); wo = torn()                      # the saw cut
    for i in range(12):                                                          # torn fibres, in one row across, high in the middle
        y = -.235 + .47 * (i + .5) / 12; x = -.075 + r.uniform(-.012, .012); H = h + (.035 + .125 * math.sin(math.pi * (i + .5) / 12)) * r.uniform(.45, 1.15); d = .0215; t = r.uniform(.010, .018); P = [(x - t, y - d, h - .01), (x + t, y - d, h - .01), (x + t, y + d, h - .01), (x - t, y + d, h - .01)]; tip = (x + r.uniform(-.012, .012), y + r.uniform(-.008, .008), H); m2 = [(P[k][0] * .3 + tip[0] * .7, P[k][1] * .3 + tip[1] * .7, h + (H - h) * .62) for k in range(4)]; rn = float(r.random())
        for k in range(4): c = (k + 1) % 4; b.face((P[k], P[c], m2[c], m2[k]), wo, None, rn); b.face((m2[k], m2[c], tip), wo, None, rn)
    for i in range(7): a = math.radians(ph * -9 + 51.4 * i + r.uniform(-14, 14)); L = r.uniform(.24, .42); root(b, (.33 * math.cos(a), .33 * math.sin(a), .0), ((.40 + L) * math.cos(a + r.uniform(-.25, .25)), (.40 + L) * math.sin(a + r.uniform(-.25, .25)), 0), r.uniform(.060, .088), bk)
    cap, ste = honey(), S.flat('stumpstem', '#d9c7a0', .7, .1)
    for x, y, q, hh in ((-.405, -.115, .040, .085), (-.445, -.060, .030, .062), (-.395, -.030, .024, .105), (-.440, .010, .034, .072), (.10, -.415, .030, .065)): b.lathe([(.009, 0), (.007, hh)], ste, 4, x, y, .045); b.lathe([(q * .4, -.010), (q, -.003), (q * .72, .017), (0, .026)], cap, 7, x, y, .045 + hh)
    ms = gneiss('stumpstone', 9, 1.2, beds=.2, lichen=.4); [layered(b, x, y, -.08, q, q * .8, q * 1.05, ms, 921 + i, 1, 50 * i, .1, .9, 6, .02) for i, (x, y, q) in enumerate(((.60, -.40, .15), (-.30, .60, .17)))]; b.extras = dict(kind='prop'); return b


def torn(name='torn_fir', lying=False):
    A, D = C('#dcb67c'), C('#a8743f')
    def f(q): g = q.fbm((4, 90, 90) if lying else (90, 90, 4), 3, .6, 1); n = q.fbm(12, 3, .6, 2); return dict(c=sc(mix(D, A, np.clip(g * 1.4 - .2, 0, 1)), (.72 + .5 * n) * (.82 + .3 * q.rnd) * (.45 + .55 * step(q.ao, .1, .8))), h=.003 * g, paint=0., rough=.85)
    return Mat(name, f, avg=(A + D) / 2, rough=.85, spec=.1)


def honey():
    A, D = C('#c98f45'), C('#7d4a22')
    def f(q): n = q.fbm(60, 3, .6, 1); return dict(c=sc(mix(A, D, step(q.N[:, 2], .72, .98) * .75), .75 + .5 * n), h=.001 * n, paint=0., rough=.6)
    return Mat('honeycap', f, avg=(A + D) / 2, rough=.6, spec=.3)


def log_a():
    """Old fallen fir beside the trail, 3.4 m: broken off at one end, sawn at the other, bark that comes off, a sagging moss blanket, stubs, shelves of fungus, a stone it lies on."""
    from kit_uludag_rocks import rings
    b = B('log_a', 91); r = np.random.default_rng(4); bk = bark('bark_log', True, .72); bk.dens = 1.2; en = rings('endgrain', '#b3946c', '#77573a'); wo = torn('torn_old', True); wo.dens = 1.5; n, m = 14, 7; ph = r.uniform(0, 6.28, 4); rows = []
    for i in range(m + 1):
        t = i / m; x = -1.62 + 3.20 * t; R = .325 - .070 * t; cy, cz = .035 * math.sin(3 * t + ph[0]), .27 + .025 * math.sin(4 * t + ph[2]) - .02 * t; rows.append([np.array([x + (.05 * math.sin(k * 2.1) if 0 < i < m else 0), cy + R * (1 + .05 * math.sin(3 * TAU * k / n + ph[1] + t * 2) + .02 * math.sin(k * 5.3 + i * 3)) * math.sin(TAU * k / n), cz + R * (1 + .04 * math.sin(2 * TAU * k / n + ph[3]) + .02 * math.sin(k * 4.1 + i * 2)) * math.cos(TAU * k / n)]) for k in range(n)])
    sid = b._sid()
    for i in range(m):
        for k in range(n): c = (k + 1) % n; b.face((rows[i][k], rows[i][c], rows[i + 1][c], rows[i + 1][k]), bk, None, .4, True, sid)
    P = rows[0]; c0 = np.mean(P, 0); b.face(P, en, [(p[1] - c0[1], p[2] - c0[2]) for p in P], .5); P = rows[m]; c = np.mean(P, 0)      # sawn end; broken end: the wood tore along its fibres, long tongues above, short below, thin splinters between them, all of it one rough surface under the ragged edge of the bark
    cen = lambda k_, f: c + (P[k_ % n] - c) * f; long = lambda k_, f: .16 + .13 * math.cos(TAU * k_ / n - .5) * f + (.10 if (k_ * 5 + int(f * 10)) % 3 == 0 else -.05 if k_ % 2 else .02) + r.uniform(-.035, .045); F_ = (1.0, .74, .46, .20); T_ = [[cen(k, f) + (0 if j == 0 else long(k, f), 0, 0) for k in range(n)] for j, f in enumerate(F_)]; sid2 = b._sid()
    lip = [P[k] + (r.uniform(.02, .13) if k % 3 else r.uniform(.12, .24), 0, 0) + (P[k] - c) * .02 for k in range(n)]
    for k in range(n):
        k1 = (k + 1) % n; b.face((P[k], P[k1], lip[k1], lip[k]), bk, None, .4, True, sid); b.face((lip[k1], P[k1] * .9 + c * .1, P[k] * .9 + c * .1, lip[k]), wo, None, .3, False, sid2)
        for j in range(len(F_) - 1): u0, u1, v1, v0 = (T_[j][k] if j else P[k] * .9 + c * .1), (T_[j][k1] if j else P[k1] * .9 + c * .1), T_[j + 1][k1], T_[j + 1][k]; b.face((u0, u1, v1), wo, None, .5, False, sid2); b.face((u0, v1, v0), wo, None, .5, False, sid2)
        b.face((T_[-1][k], T_[-1][k1], c + (.10, 0, 0)), wo, None, .5, False, sid2)
    for i in range(15):                                                                                                                     # splinters: long needles with three sides, a little bent
        a_, f = r.uniform(0, TAU), r.uniform(.25, .90); o = c + np.array([.03, 0, 0]) + ((P[int(a_ / TAU * n) % n] - c) * f); L, w = r.uniform(.12, .34) * (1.1 if math.cos(a_ - .5) > 0 else .65), r.uniform(.010, .020); d = np.array([1., r.uniform(-.10, .10), r.uniform(-.06, .12)]); B_ = [o + np.array([0, math.cos(q) * w * 1.5, math.sin(q) * w * .8]) for q in (a_, a_ + 2.1, a_ + 4.2)]; M_ = [o + d * L * .6 + (p - o) * .62 for p in B_]; t = o + d * L + (0, r.uniform(-.02, .02), .02)
        for q in range(3): q1 = (q + 1) % 3; b.face((B_[q], B_[q1], M_[q1], M_[q]), wo, None, float(r.random())); b.face((M_[q], M_[q1], t), wo, None, float(r.random()))
    b.tube([(.42, -.05, .44), (.54, -.10, .70), (.50, -.13, .93)], [.055, .040, .022], bk, 6, True); b.tube([(-.72, .1, .45), (-.86, .28, .64)], [.045, .030], bk, 6, True)
    from kit_uludag_trees import fungus
    fm = fungus()
    for x, a, w in ((-1.20, .35, .085), (-1.06, .62, .070), (-1.26, .80, .055), (-.10, .30, .075), (.04, .55, .060), (.92, .45, .065)):
        d = np.array([0, -math.cos(a), math.sin(a)]); o = np.array([x, .0, .27]) + d * .285; s_ = np.array([1., 0, 0]); E = [o + s_ * w * math.sin(t) + np.array([0, -1., .12]) * w * .95 * math.cos(t) for t in np.linspace(-1.5, 1.5, 6)]; u0, u1 = o + (0, 0, w * .40), o - (0, 0, w * .18)
        for k in range(5): b.face((E[k], E[k + 1], u0), fm, smooth=True); b.face((E[k + 1], E[k], u1), fm)
    ms = gneiss('logstone', 9, 1.0, beds=.2, lichen=.4); layered(b, -.78, -.30, -.14, .24, .18, .26, ms, 95, 2, 15, .1, .9, 6, .02); layered(b, .74, .28, -.14, .20, .17, .22, ms, 96, 1, 60, .1, .9, 6, .02); b.extras = dict(kind='prop'); return b


ROCKS = dict(log_a=log_a, stump=stump, rock_a=rock_a, rock_b=rock_b, rock_c=rock_c, boulder_a=boulder_a, boulder_b=boulder_b)
