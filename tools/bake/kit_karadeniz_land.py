"""Land pieces of the Black Sea kit (karadeniz): the rock of the waterfall (its moving water is made by the game) and the far hill with tea and houses."""
import math
import numpy as np
import kit_karadeniz_mats as M
import kit_street_parts as P
import surf as S
from kit_karadeniz_houses import K, blades, ferns, leafy
from kit_street_parts import C, Mat, mix, rand, step
from kit_uludag_houses import beam, rbox
from kit_uludag_rocks import TAU, rockform
from kit_uludag_wood import tubes
from noise import cells, fbm
from shape import B


def nz(x, z, s=1., seed=0, oct=3): return float(fbm(np.array([[x, z, 0.]], np.float32), s, oct, .55, seed)[0]) - .5


# ==================================================================================================== waterfall
def gorge(name='wf_rock', seed=5, moss=.6, c=('#343937', '#4f534e', '#6c675a'), water=None):
    """Rock of a gorge: beds and joints of dark lava, brown stains, black runs of water, thick moss that hangs down in fibres. water(q): metres to the fall (wet and polished near it)."""
    A, B2, D = (C(x) for x in c)

    def f(q):
        s = seed * 29 + 7; w = np.stack([q.fbm(.9, 4, .6, s), q.fbm(.9, 4, .6, s + 1)], 1) - .5; p = np.column_stack([q.x * .9 + q.y * .5 + w[:, 0] * .9, (q.z + w[:, 1] * .7 + .10 * q.x) * 1.55]).astype(np.float32); _, e, r, _ = cells(p, .95, .8, s + 2); _, e2, r2, _ = cells(p + 5.1, .36, .85, s + 3); n = q.fbm(2.6, 6, .64, s + 4); fi = q.fbm(30, 3, .62, s + 5); big = q.fbm(.42, 4, .6, s + 6); up = np.clip(q.NG[:, 2], -.3, 1)
        col = mix(mix(A, B2, step(n, .25, .75)), np.broadcast_to(D, (q.n, 3)), step(big + .25 * (r - .5), .50, .70) * .75); col = M.sc(col, (.70 + .55 * r) * (.84 + .30 * r2) * (.76 + .48 * fi)); ck = 1 - step(e, .004, .034); fc = (1 - step(e2, .002, .014)) * step(n, .40, .60); col = M.sc(col, (1 - .72 * ck) * (1 - .38 * fc)); h = n * .11 + fi * .012 - .055 * ck - .012 * fc + .035 * r
        st = step(q.fbm((1.6, 1.6, .35), 5, .62, s + 7), .58, .74); col = mix(col, col * C('#cf9f6c') * 1.5, st * .40); ru = step(q.fbm((3.2, 3.2, .22), 5, .62, s + 8), .50, .66); col = M.sc(col, 1 - .45 * ru * (1 - up)); d = water(q) if water else np.full(q.n, 9., np.float32); near = step(d, 1.5, .05)
        tx = q.fbm((30, 30, 7), 4, .64, s + 9); t = .60 * q.fbm(.75, 6, .62, s + 10) + .40 * q.fbm((2.2, 2.2, .5), 5, .62, s + 11) + .30 * np.maximum(up, 0) + .08 * ck + .05 * near - .30 * step(d, .10, -.1); ms = step(t, .86 - .52 * moss, .93 - .52 * moss); v = tx * .55 + .20 * fi + .30 * np.maximum(up, 0) + .35 * (q.fbm(1.8, 4, .6, s + 12) - .5); mc = mix(M.G_('#1f2f12'), M.G_('#4f6728'), step(v, .22, .62)); mc = mix(mc, np.broadcast_to(M.G_('#7f8f42'), (q.n, 3)), step(v, .56, .80) * .8); mc = M.sc(mc, .55 + .85 * tx); col = mix(col, mc, ms); h = h + ms * (.035 + .055 * tx)
        col = M.sc(col, (1 - .40 * near * (1 - ms)) * (1 - .55 * step(q.ao, .1, .9))); col, ro, _ = M.rained(q, col, .60, 1., .9, s, 1.); return dict(c=col, h=h, paint=0., rough=np.where(ms > .5, .72, .66 - .20 * ru * (1 - up) - .22 * near))
    return Mat(name, f, avg=(A + B2) * .4 + C(M.MOSS) * .15, rough=.5, spec=.42)


def bed(name='wf_bed', seed=3):
    """Rock under the falling water: black, polished, with white threads and veils that run down it and froth on every ledge."""
    def f(q): n = q.fbm(2.2, 5, .62, seed); fi = q.fbm(22, 3, .6, seed + 1); c = M.sc(mix(np.broadcast_to(C('#171d1b'), (q.n, 3)), C('#3f4a45'), step(n, .3, .75)), .6 + .8 * fi); th = q.fbm((9, 3, .45), 5, .64, seed + 2); ve = q.fbm((3.4, 2, .30), 4, .6, seed + 3); up = np.clip(q.NG[:, 2], 0, 1); foam = np.clip(step(th, .50, .66) * step(ve, .36, .60) * .85 + step(ve, .56, .74) * .55 + up * .85 * step(fi, .30, .60), 0, 1); gr = step(q.fbm(1.4, 5, .62, seed + 5), .58, .70) * (1 - foam); c = mix(c, M.sc(np.broadcast_to(C('#34501d'), (q.n, 3)), .5 + .9 * fi), gr * .8); c = mix(c, M.sc(np.broadcast_to(C('#dcebea'), (q.n, 3)), .72 + .4 * fi), foam); return dict(c=c, h=.05 * n + .012 * fi + .03 * foam * th, paint=0., rough=np.where(foam > .4, .64, .30))
    return Mat(name, f, avg='#6d7a76', rough=.3, spec=.4)


def pool(name='wf_pool', x=0., y=.3, seed=5):
    """Water below the fall: froth where it lands, rings, then clear green over dark stones."""
    def f(q): d = np.hypot((q.x - x) / 1.5, (q.y - y) / .9); n = q.fbm(5, 5, .64, seed); fi = q.fbm(24, 3, .6, seed + 1); foam = np.clip(step(d + (n - .5) * 1.3, 1.10, .45) + .55 * step(np.abs(np.sin(d * 5 + n * 5)), .20, .0) * step(d, 2.4, 1.0) * step(fi, .4, .6), 0, 1); _, e, r, _ = cells(np.column_stack([q.x, q.y * 1.3]).astype(np.float32), .42, .9, seed + 2); st = M.sc(mix(C('#1c2f28'), C('#4d6a55'), r), .6 + .7 * step(e, .0, .08)); c = mix(M.sc(np.broadcast_to(C('#1f4a3f'), (q.n, 3)), .55 + .7 * n), st, .45); return dict(c=mix(c, M.sc(np.broadcast_to(C('#e4f0ee'), (q.n, 3)), .70 + .4 * fi), foam), h=.014 * n + .02 * foam * fi, paint=0., rough=.06 + .6 * foam)
    return Mat(name, f, avg='#4b7a6c', rough=.06, spec=.6, coat=1.)


def bush(b, m, x, y, z, r, seed=0, n=15, core=None, sq=(1, .8, .75)):
    """Low bush: sprays of leaves around a dark core."""
    q = np.random.default_rng(seed); core and b.blob(x, y, z, r * .70 * sq[0], r * .70 * sq[1], r * .70 * sq[2], core, seed, .3, 7, 5)
    for i in range(n): a = 2.4 * i + q.uniform(-.4, .4); h = 1 - 1.15 * (i + .5) / n; d = np.array([math.cos(a) * math.sqrt(max(0, 1 - h * h)), math.sin(a) * math.sqrt(max(0, 1 - h * h)), h]); d[1] = d[1] if d[1] < .3 else -d[1]; leafy(b, m, np.array([x, y, z]) + d * np.array(sq) * r * q.uniform(.78, 1.0), d + q.normal(0, .25, 3), r * q.uniform(.42, .62), seed * 31 + i, 8, False)


def waterfall():
    """Mossy gorge wall 12.4 m wide and 14 m high; the fall comes down a black groove between two shoulders of rock, over ledges with ferns, into a pool among boulders. Front near y = 0; the moving water hangs in the plane `fall`."""
    b = B('waterfall', 971); k = K(971); r = np.random.default_rng(97); xb = lambda z: -.10 + .28 * np.sin(np.asarray(z) * .45 + .6); hw = lambda z: 1.42 - .012 * np.asarray(z); water = lambda q: np.where(q.z > -.3, np.abs(q.x - xb(q.z)) - hw(q.z), 9.); rk = gorge('wf_rock', 5, .62, water=water); bd = bed(); N = 80; c = np.column_stack([r.uniform(-6.6, 6.6, N), r.uniform(-.55, .50, N), r.uniform(-3, 14.6, N)]); sx, sz = r.uniform(-.46, .46, N), r.uniform(-.12, .42, N)
    LED = ((2.6, .55), (5.5, .50), (8.7, .62), (11.6, .45)); sm = lambda v: max(0., min(1., v)) ** 2 * (3 - 2 * max(0., min(1., v)))

    def Y(x, z):
        jx, jz = .10 * math.sin(x * 7 + z * 4), .08 * math.sin(x * 5 - z * 9); d = np.hypot(x + jx - c[:, 0], (z + jz - c[:, 2]) * 1.25); i = np.argsort(d)[:2]; w = 1 / (1 + math.exp(min(30, (d[i[0]] - d[i[1]]) * 24))); f = lambda j: c[j, 1] + sx[j] * (x - c[j, 0]) + sz[j] * (z - c[j, 2]); y = f(i[0]) * w + f(i[1]) * (1 - w) + .105 * z + .22 * nz(x, z, 1.6, 3) * 2
        for zl, a in LED: u = z - zl - .8 * nz(x, zl, .45, 8); y -= a * (.45 + 1.4 * (nz(x * .6 + zl, zl, 1., 7) + .42)) * math.exp(-(u / (.62 if u > 0 else .26)) ** 2)      # ledges: flat above, cut away below
        e = abs(x - float(xb(z))); y -= (.45 if x < 0 else .95) * (.75 + .5 * math.sin(z * .7 + (0 if x < 0 else 2))) * sm((e - 1.15) / .5) * sm((4.0 - e) / 2.2)      # shoulders of rock beside the groove
        yb = .80 + .10 * z + .10 * nz(x, z, 2.4, 9) * 2 - sum(.26 * math.exp(-((z - zl - .3) / .22) ** 2) for zl, _ in LED); y = yb + (y - yb) * sm((e - float(hw(z)) + .28) / .42); return y + 1.1 * max(0, abs(x) - 4.4) ** 1.5 + (.9 * max(0, z - 12.6) ** 1.3 if e > hw(z) else .35 * max(0, z - 13.2))
    nx, nh = 36, 35; COL = lambda i, z: (lambda c, h: -6.2 + (c - h - .14 + 6.2) * i / 14 if i < 15 else c - h + .28 + (2 * h - .56) * (i - 15) / 6 if i < 22 else c + h + .14 + (6.2 - c - h - .14) * (i - 22) / 14)(float(xb(z)), float(hw(z))); Z = np.linspace(-3.0, 14.0, nh + 1); G = [[None] * (nx + 1) for _ in Z]
    for j, z in enumerate(Z):
        for i in range(nx + 1): x = COL(i, z); e = (0 < i < nx) * (0 < j) * (0 if 13 < i < 23 else 1); dx, dz = .06 * math.sin(x * 9 + z * 5) * e, .07 * math.sin(x * 5 - z * 11) * e; top = 13.5 + .9 * nz(x, 0, .5, 4) * 2; zz = min(z + dz, top) if z > 12.5 and abs(x - float(xb(z))) > hw(z) else z + dz; G[j][i] = (x + dx, Y(x + dx, zz), zz)
    sid = b._sid()
    for j in range(nh):
        for i in range(nx):
            q = (G[j][i], G[j][i + 1], G[j + 1][i + 1], G[j + 1][i])
            for t in (((0, 1, 2), (0, 2, 3)) if (i + j) % 2 else ((0, 1, 3), (1, 2, 3))): p = [q[a] for a in t]; cx, cz = sum(v[0] for v in p) / 3, sum(v[2] for v in p) / 3; b.face(p, bd if 14 < i < 21 and cz > -.3 else rk, None, .4, False, sid)
    for i, s in ((0, -1), (nx, 1)):                                               # the flanks turn back into the hill
        for j in range(nh):
            A, E = G[j][i], G[j + 1][i]; o = lambda p, t: (p[0] + s * (.55 * t - .10 * t * t) + .12 * math.sin(p[2] * 2.1 + t * 3), p[1] + 1.5 * t, p[2] + .06 * t)
            for t in range(3): q = (o(A, t + 1), o(A, t), o(E, t), o(E, t + 1)) if t else (o(A, 1), A, E, o(E, 1)); b.face(q if s < 0 else q[::-1], rk, None, .4, False, sid)
    e = G[-1]; tp = M.rock('wf_top', .98, 8, ('#3d4a2a', '#4b5832', '#5d5a42'), .6, .6); s2 = b._sid(); lip = [(x, y - .10, z + .07 + .05 * math.sin(i * 1.9)) for i, (x, y, z) in enumerate(e)]; bk = [(x, y + 1.6, z + .55) for x, y, z in e]; far = [(x, 6.5, z + 1.3) for x, y, z in e]
    for A, B2 in ((e, lip), (lip, bk), (bk, far)):
        for i in range(nx): b.face((A[i], A[i + 1], B2[i + 1], B2[i]), bd if abs((A[i][0] + A[i + 1][0]) / 2 - float(xb(14))) < hw(14) and A is not bk else tp, None, .5, False, s2)
    gr, sp = k.t.grass, M.spray('wf_spray', '#23481a', '#6c9638', .12, 5); at = lambda x, z: (x, Y(x, z), z); clear = lambda x, z, d=.1: x + math.copysign(1.7, x - float(xb(z))) if abs(x - float(xb(z))) < float(hw(z)) + d else x
    for a, e_ in ((-6.0, -1.7), (1.5, 6.0)): L = [lip[i] for i in range(nx + 1) if a < lip[i][0] < e_]; blades(b, gr, L, 110, .44, 3); blades(b, gr, [(x, y - .04, z) for x, y, z in L], 70, .40, 4, (0, -.75, -.5))
    q = np.random.default_rng(5); n = 0
    for zl, a in LED + ((.7, .3), (4.0, .2), (7.1, .2), (10.2, .2)):                # ferns, cushions and hanging green on the ledges
        for i in range(4):
            x = clear(q.uniform(-5.7, 5.7), zl); z = zl + .28 + .8 * nz(x, zl, .45, 8); p = at(x, z); ferns(b, k, [(p[0], p[1] - .05, p[2] + .02)], n, q.uniform(.50, .85), 6, 3); n += 1; x = clear(x + q.uniform(-.9, .9), zl); z = zl + .10 + .8 * nz(x, zl, .45, 8); p = at(x, z); leafy(b, sp, (p[0], p[1] - .10, p[2]), (q.normal(0, .3), -1, .45), q.uniform(.26, .46), 300 + n, 8, False, 1.3)
    for x, z, s in ((-5.5, 13.8, .95), (-4.3, 14.0, .70), (-3.1, 14.0, .85), (-2.0, 13.9, .55), (2.2, 13.9, .70), (3.4, 14.1, .95), (4.7, 14.0, .75), (5.8, 13.8, .95), (-5.0, 9.3, .60), (4.6, 6.2, .62), (-4.4, 3.3, .55)): p = at(x, min(z, 13.6)); bush(b, sp, x, p[1] + (.35 if z > 13 else -.05), z + s * .15, s, int(x * 9 + z * 5) + 99, 12 if s > .65 else 9, k.hole)
    for i in range(22):                                                          # what hangs down from the ledges
        zl = LED[i % 4][0]; x = clear(q.uniform(-5.4, 5.4), zl, .15); p = at(x, zl + .1); leafy(b, sp, (p[0], p[1] - .08, p[2] - .35), (q.normal(0, .2), -1, .10), q.uniform(.20, .32), 700 + i, 8, False, 2.1)
    zw = .20; el = lambda a, o=0.: ((3.0 + o) * math.cos(a) * (1 + .10 * math.sin(3 * a)) - .05, -.05 + (1.75 + o) * math.sin(a) * (1 + .08 * math.sin(2 * a + 1))); b.face([(*el(a), zw) for a in np.arange(22) * TAU / 22], pool())
    for i, a in enumerate(np.linspace(math.pi * .93, TAU + math.pi * .07, 15)): s = (.62, .40, .50, .34, .56)[i % 5] * (1.25 if i in (0, 1, 13, 14) else 1); x, y = el(a, s * .35); rockform(b, x, y, .02 + s * .10, s, s * .85, s * .68, rk, 970 + i, 1, 9, .10, low=-.5)      # boulders all round the pool
    for i, (x, y, z, s) in enumerate(((-4.6, -.5, .1, 1.05), (4.8, -.3, .1, 1.1), (-3.2, .2, .4, .62), (2.9, .1, .4, .66), (-5.9, .5, .2, .9), (6.0, .6, .2, .9), (-1.7, -.8, .02, .30), (1.3, -.7, .0, .28), (-.2, -1.15, .0, .24), (-3.9, -1.9, -.1, .42), (3.7, -2.0, -.1, .45))): rockform(b, x, y, z, s, s * .85, s * .66, rk, 990 + i, 1, 11, .12, low=-.6)
    tubes(b, (-2.7, -1.75, .55), (1.5, -.35, .95), .17, .13, k.t.bark, k.t.end, 9, 4, .10); leafy(b, sp, (-1.6, -1.55, .74), (0, -.4, 1), .24, 5, 8, False)      # a log the flood has left
    ferns(b, k, [(-3.9, -1.3, .2), (3.9, -1.4, .2), (-5.2, -1.0, .2), (5.3, -.9, .2), (2.7, -2.1, 0), (-3.0, -2.2, 0)], 50, .6, 6, 3); blades(b, gr, [(-5.8, -1.1, 0), (-3.4, -2.2, 0)], 44, .36, 5); blades(b, gr, [(3.2, -2.2, 0), (5.8, -1.1, 0)], 44, .36, 6)
    z1, z0 = 13.75, .25; F = lambda z: round(.36 + .10 * z, 3); b.extras = dict(kind='rock', wall=12.4, fall=[[-1.28, F(z1), z1], [1.22, F(z1), z1], [1.40, F(z0), z0], [-1.42, F(z0), z0]], pool=[-.05, -.05, zw, 3.0, 1.75]); return b


# ==================================================================================================== far hill
def hill_far():
    """Height of the far slope and what grows where."""
    HX = lambda x, y: 40 * (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(y, float) + 4) / 74, 0, 1)) * (.86 + .22 * np.sin(np.asarray(x) * .052 + .6)) + 3.4 * np.sin(np.asarray(x) * .11 + np.asarray(y) * .05) + 1.6 * np.sin(np.asarray(x) * .23 - np.asarray(y) * .12) - 5.5 * np.exp(-((np.asarray(x) - 71 - np.asarray(y) * .10) / 7.5) ** 2); return HX


def tea_slope(name='hv_tea', seed=2):
    """Tea on the slope: rows along the contours (in some plots down the slope) with dark paths between them, plots of meadow and maize, footpaths; every plot has its own green."""
    def f(q):
        s = seed; p = (np.column_stack([q.x, q.y * 1.35]) + (np.stack([q.fbm(.05, 3, .6, s + 1), q.fbm(.05, 3, .6, s + 2)], 1) - .5) * 12).astype(np.float32); _, e, r, _ = cells(p, 21., .85, s + 3); k = (r * 65535).astype(int); r2, r3 = rand(k, seed=s + 4), rand(k, seed=s + 11); n = q.fbm(.35, 5, .62, s + 5); fi = q.fbm(1.7, 4, .6, s + 6); wob = (q.fbm(.10, 2, .5, s + 7) - .5) * 1.1; a = (r3 - .5) * 1.3; row = np.where(r3 > .74, (q.x * np.cos(a) + q.y * np.sin(a)) * .56, q.z * .74 + (q.x * .05) * (r3 - .4)) + wob + r * 3; t = np.abs((row % 1.) - .5) * 2; hedge = step(t, .97, .50)
        tea = mix(M.G_('#22391a', .96), M.G_('#4c6a2c', .96), np.clip(.10 + .80 * r2 + (fi - .5) * .6 + (n - .5) * .5, 0, 1)); c = M.sc(tea, (.40 + .62 * hedge) * (.74 + .5 * fi)); mead = r2 > .84; c = np.where(mead[:, None], M.sc(np.broadcast_to(M.G_('#566c34'), (q.n, 3)), .55 + .7 * n), c); mz = (r2 > .62) & (r2 < .67); c = np.where(mz[:, None], M.sc(np.broadcast_to(M.G_('#6b7a3c'), (q.n, 3)), .5 + .8 * fi), c)
        pt = step(e, .50, .22); c = mix(c, M.sc(np.broadcast_to(C('#5d5442'), (q.n, 3)), .7 + .5 * fi), pt * .55); hd = step(np.abs(e - 1.0), .55, .2) * step(q.fbm(.22, 3, .6, s + 12), .50, .60); c = mix(c, M.sc(np.broadcast_to(M.G_('#1b2f16'), (q.n, 3)), .5 + .9 * fi), hd); wd = step(q.fbm(.032, 4, .6, s + 8) + .10 * step(q.z, 28, 42) + .22 * step(np.abs(q.x - 60), 50, 60), .56, .60); c = mix(c, M.sc(np.broadcast_to(M.G_('#172a14'), (q.n, 3)), .45 + .9 * fi), wd); return dict(c=c, h=.38 * hedge * (1 - mead) * (1 - pt) + .25 * fi, paint=0., rough=.8)
    return Mat(name, f, avg='#2f4520', rough=.8, spec=.12)


def canopy(name='hv_wood', a='#182b14', b_='#3a5426', seed=1):
    """Crowns of trees far away: lumps of light and shade."""
    A, B2 = M.G_(a), M.G_(b_)

    def f(q): _, e, r, _ = cells(q.P, 1.05, .9, seed); n = q.fbm(1.1, 4, .6, seed + 1); fi = q.fbm(3.6, 3, .6, seed + 2); c = mix(A, B2, np.clip(.55 * q.rnd + .45 * r + (n - .5) * .8 + .25 * np.clip(q.NG[:, 2], -1, 1) - .06, 0, 1)); c = M.sc(c, (.34 + .66 * step(e, .02, .34)) * (.62 + .72 * fi)); return dict(c=M.sc(c, 1 - .5 * step(q.ao, .1, .9)), h=.6 * step(e, 0, .4) + .3 * fi, paint=0., rough=.8)
    return Mat(name, f, avg=(A + B2) * .4, rough=.8, spec=.1, soft=.12)


def hill_village_far():
    """Green slope for the distance (150–400 m): tea in rows along the contours, woods in the gullies, round the edges and on the crest, a stream, six houses with their paths. 120 m wide, 66 m deep, 42 m high; left front corner at the origin."""
    b = B('hill_village_far', 981); H = hill_far(); te = tea_slope(); nx, ny = 32, 17; sid = b._sid(); X = np.linspace(0, 120, nx + 1); Y = np.linspace(-6, 66, ny + 1); G = [[(float(x), float(y) + 1.2 * math.sin(x * .3), float(H(x, y)) - (9 if j == 0 else 0)) for x in X] for j, y in enumerate(Y)]; r = np.random.default_rng(6)
    for j in range(ny):
        for i in range(nx): b.face((G[j][i], G[j][i + 1], G[j + 1][i + 1], G[j + 1][i]), te, None, .5, False, sid)
    w1, w2, w3 = canopy(), canopy('hv_wood2', '#2b471e', '#66803c', 2), canopy('hv_fir', '#12240f', '#263f22', 3); hs = [(17, 13, 8.5, 12), (41, 27, 9.0, -10), (54, 10, 8, 18), (88, 20, 9.5, -14), (101, 38, 8.0, 8), (27, 40, 7.5, -4)]; ok = lambda x, y: all(math.hypot(x - a, (y - c) * (1.0 if y > c else .7)) > 7.0 for a, c, *_ in hs)
    def tree(x, y, s, kd):
        z = float(H(x, y))
        if kd < .34: b.lathe([(s * .44, s * .10), (s * .30, s * .95), (0, s * 2.5)], w3, 5, x, y, z)
        else: b.blob(x, y, z + s * .62, s, s * .95, s * r.uniform(.80, 1.05), w1 if kd < .78 else w2, int(r.integers(999)), .50, 6, 4)
    for i in range(620):                                                         # woods: in the gully, on the crest, in belts, all round the edges
        x, y = r.uniform(.5, 119.5), r.uniform(0, 65); g = abs(x - 71 - y * .10); d = float(fbm(np.array([[x, y, 0]], np.float32), .035, 3, .6, 8)[0]); e = min(x, 120 - x)
        if ok(x, y) and (g < 6 and r.random() < .50 or y > 56 and r.random() < .55 or e < 7 and r.random() < .60 or d > .60 and r.random() < .45): tree(x, y, r.uniform(1.8, 3.6) * (1.15 if y > 56 else 1), r.random())
    for i in range(34): x, y = r.uniform(6, 114), r.uniform(2, 58); ok(x, y) and tree(x, y, r.uniform(1.3, 2.3), r.random())
    st = M.rubble('hv_stone', 1.1, joint=.05, seed=4, moss=.3); wh = S.flat('hv_white', '#d9d2c0', .8, .1, dirt=.3); wd = M.planks('hv_wood_', '#5a4230', .5, 'v', .6, 5, gap=.05, length=5.); gl = S.flat('hv_glass', '#1d262b', .4, .2, dirt=0.); rf = [M.wet(P.plain(f'hv_roof{i}', c, .8, .2, vary=.5, scale=.9), .6, .5, .25) for i, c in enumerate(('#5e3a2e', '#6f726d', '#583629', '#4f3227', '#6a6d6b', '#64463a'))]
    for i, (x, y, w, rot) in enumerate(hs):                                      # the front stands on the slope, the back is dug into it
        d = w * .74; z = float(H(x, y - d * .5))
        with b.at(x=x, y=y, z=z, rot=rot):
            b.box(-w / 2, w / 2, -d / 2, d / 2, -3, 2.5, st, 'ub'); m = wh if i in (1, 3) else wd; b.box(-w / 2 - .15, w / 2 + .15, -d / 2 - .15, d / 2 + .15, 2.5, 5.2, m, 'ub'); o = 1.3; a = [(-w / 2 - o, -d / 2 - o), (w / 2 + o, -d / 2 - o), (w / 2 + o, d / 2 + o), (-w / 2 - o, d / 2 + o)]; e0, e1 = (-w * .20, 0), (w * .20, 0); E = [(*p, 5.1) for p in a]; R0, R1 = (*e0, 7.7), (*e1, 7.7); b.face((E[0], E[1], R1, R0), rf[i]); b.face((E[3], E[0], R0), rf[i]); b.face((E[1], E[2], R1), rf[i]); b.face((E[2], E[3], R0, R1), rf[i]); b.quad(E[3], E[2], E[1], E[0], wd)
            fr = wh if m is wd else gl
            for u in np.linspace(-w * .36, w * .36, 4): b.quad((u - .50, -d / 2 - .18, 3.2), (u + .50, -d / 2 - .18, 3.2), (u + .50, -d / 2 - .18, 4.6), (u - .50, -d / 2 - .18, 4.6), fr); b.quad((u - .30, -d / 2 - .21, 3.4), (u + .30, -d / 2 - .21, 3.4), (u + .30, -d / 2 - .21, 4.4), (u - .30, -d / 2 - .21, 4.4), gl)
            b.quad((-.7, -d / 2 - .04, 0), (.7, -d / 2 - .04, 0), (.7, -d / 2 - .04, 2.0), (-.7, -d / 2 - .04, 2.0), gl)
            with b.at(rot=-90): [b.quad((u - .50, -w / 2 - .18, 3.2), (u + .50, -w / 2 - .18, 3.2), (u + .50, -w / 2 - .18, 4.6), (u - .50, -w / 2 - .18, 4.6), fr) for u in (-d * .28, d * .02, d * .30)]
            b.box(-.35, .35, -.3, .3, 7.0, 8.6, st, 'u')
    b.extras = dict(kind='far', wall=120.0); return b


def _far_eyes(box): return np.array([(x, y, z) for x in (-260, -150, -70, 10, 60) for y in (-260, -170, -90) for z in (0, 25, 60)], np.float32)
def _fall_w(d): c = d.V[d.tri].mean(1); return np.where(c[:, 2] < -.2, .35, np.interp(c[:, 2], (0, 8, 14), (1.05, .95, .85)))


PROPS = {f.__name__: f for f in (waterfall, hill_village_far)}
WEIGHT = {'waterfall': _fall_w}
LOW = {'waterfall': 1.0, 'hill_village_far': 1.0}
CAMS = {'hill_village_far': _far_eyes}
KW = {'waterfall': dict(eye=np.array([(0., -18., 4.)], np.float32)), 'hill_village_far': dict(eye=np.array([(-150., -150., 20.)], np.float32), near=3.0, rounded=False)}
VIEWS = {'waterfall': [((-15, -11, 3.6), (0, 0, 6.2), 56), ((0, -17, 3), (0, 0, 6.3), 54), ((-4, -5.5, 2.2), (0, .5, 2.6), 60)], 'hill_village_far': [((-60, -150, 18), (58, 20, 16), 44), ((40, -120, 40), (60, 20, 16), 46)]}
