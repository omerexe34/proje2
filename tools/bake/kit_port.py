"""The harbour of the level 'liman' in the middle distance: a container terminal built from tiles, ship-to-shore cranes, ships and sheds, and the
gantry crane that stands across the road. Light of the level 'liman'.

    python tools/bake/kit_port.py --parts DIR             all sets → assets/models/kit_port.glb (about 6 minutes)
    … far | gantry (only this set, the other one from DIR), --draft (half size, few rays), --only (no GLB), --view DIR (pictures of the models)
Set 'far': seen from 60 m to 1500 m, never closer; src/render/skyline.js (Distant) puts all copies into one mesh. Tiles are 80 × 60 m, left front
corner at the origin, ground at z = 0; the first row (apron) has the quay edge at y = 0. Containers of a block are one body: the material paints them.
Set 'gantry': feet on both sides of the road, placed like every other model."""
import argparse, math, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from bake import ROOT, Look, bake, bake_many, save_kit, show
from shape import B
from surf import C, Mat, mix, sample, sc
from noise import rand, step
import surf as S
import kit_liman as K
from kit_liman import Art, beam, once

TX, TY = 80.0, 60.0                                                     # size of a tile
CX, CY, CZ = 12.8, 2.66, 2.6                                            # pitch of the containers in a block
PAINT = ['#a8402c', '#27557f', '#d8d3c5', '#39735a', '#c8802e', '#203a55', '#8a2f2a', '#7593a1', '#bd9b38', '#54707f', '#b9583a', '#e4e0d4', '#2f6f9e', '#5e3733']
WHITE = K.WHITE


# ==================================================================================================== materials
def boxes(x0, y0, seed):
    """Containers of a block whose first one starts at (x0, y0): colour, doors, frames, line signs and rust per container."""
    pal = np.stack([C(c) for c in PAINT])

    def f(q):
        P = q.P - q.NG * .05; a, b, c = (P[:, 0] - x0) / CX, (P[:, 1] - y0) / CY, P[:, 2] / CZ; i, j, k = (np.floor(v).astype(int) for v in (a, b, c)); u, v, w = a - i, b - j, c - k; r1, r2, r3 = rand(i * 64 + j, k, seed), rand(i * 64 + j, k + 31, seed), rand(i, j * 64 + k, seed + 9)
        big, fi = q.fbm(.5, 4, .6, seed), q.fbm(2.6, 4, .62, seed + 1); col = pal[(r1 * len(pal) * .999).astype(int)] * (.80 + .32 * r2[:, None]); col = sc(col, .84 + .30 * fi)
        top, end = q.NG[:, 2] > .5, np.abs(q.NG[:, 0]) > .5; side = ~top & ~end; gx = np.minimum(u, 1 - u) * CX - .28; gy = np.minimum(v, 1 - v) * CY - .10; gz = np.minimum(w, 1 - w) * CZ - .05      # distance to the edge of the container
        # long side: frame, corrugation, sign of the line on some
        rib = .5 + .5 * np.cos(u * CX * 2 * math.pi / .56); fr = step(np.minimum(gz, gx), .16, .10); s_ = np.where(side, 1 - .16 * rib * (1 - fr), 1.0); col = sc(col, s_)
        sx, sz = u * CX, w * CZ; band = side & (r3 > .80); m = step(np.abs(sz - 1.45), .52, .44) * step(np.abs(sx - 6.4), 5.6, 5.5); col = mix(col, C('#e9e5da') * .92, m * band * .85); sign = side & (r3 < .34); d = np.hypot((sx - 2.3) / 1.0, sz - 1.35); m = step(d, .66, .58) * step(d, .36, .44) + step(np.abs(sz - 1.35), .34, .28) * step(np.abs(sx - 6.6), 2.9 * (.6 + .6 * r2) + .06, 2.9 * (.6 + .6 * r2)) * (rand(np.floor(sx / .62), i * 64 + j, k, seed=seed) > .16) * step(np.abs((sx / .62) % 1 - .5), .42, .34); col = mix(col, C('#efece2') * .92, np.clip(m, 0, 1) * sign * .8)
        # doors: two leaves, four locking bars, a dark gasket, plates
        ey = v * CY; bars = sum(step(np.abs(ey - p), .075, .03) for p in (.50, 1.02, 1.64, 2.16)); leaf = step(np.abs(ey - 1.33), .015, .05); pl = step(np.abs(ey - 1.86), .22, .18) * step(np.abs(sz - 1.75), .30, .26); e = np.where(end, 1.0, 0.0); col = mix(col, sc(col, .45 + .55 * leaf), e); col = mix(col, C('#a4a9aa'), np.clip(bars, 0, 1) * e * .55); col = mix(col, C('#e2ddd0'), pl * e * .55)
        # roof: cross ribs, dust, sun-bleached
        t = np.where(top, 1.0, 0.0); rr = .5 + .5 * np.cos(u * CX * 2 * math.pi / .84); col = mix(col, sc(mix(col, C('#a9a394'), .20 + .35 * big), .90 + .14 * rr), t)
        rust = step(fi + .30 * (r2 - .5) + .14 * step(np.minimum(np.minimum(gx, gz), np.where(top, gy, 9)), .30, .0), .72, .80); col = mix(col, C('#6b3a20') * (.7 + .7 * fi[:, None]), rust * .75); drip = q.fbm((1.4, 1.4, .16), 4, .6, seed + 5); col = sc(col, 1 - .30 * step(drip, .52, .78) * (1 - t))
        gap = np.where(top, np.minimum(gx, gy), np.where(end, np.minimum(gy, gz), np.minimum(gx, gz))); open_ = step(gap, .06, -.03); col = sc(col, 1 - open_ * np.where(top | side, .86, .6)); return dict(c=col, h=np.zeros(q.n, np.float32), paint=0.0, rough=.75)
    return Mat(f'pt_box{seed}_{x0:.0f}_{y0:.0f}', f, avg='#7b706a', rough=.75, spec=.2)


def ground(name, art, seed, base='#8f8c85', joints=6.0, lanes=()):
    """Terminal ground: cast slabs, patches, tyre marks along the lanes [(y or x, width, 'x' or 'y')], oil, painted lines (art: picture of the whole tile)."""
    im = art.lin()

    def f(q):
        big, mid, fi = q.fbm(.045, 4, .6, seed), q.fbm(.35, 5, .62, seed + 1), q.fbm(3.0, 3, .6, seed + 2); c = sc(C(base), .74 + .40 * mid + .20 * (big - .5) + .10 * (fi - .5)); i, j = np.floor(q.x / joints), np.floor(q.y / joints); r = rand(i.astype(int), j.astype(int), seed=seed); c = sc(c, .90 + .20 * r); new = r > .93; c = mix(c, C('#5e5d5b') * (.8 + .4 * mid[:, None]), new * .8)
        d = np.minimum(np.abs((q.x / joints + .5) % 1 - .5), np.abs((q.y / joints + .5) % 1 - .5)) * joints; c = sc(c, 1 - .42 * step(d, .10, .03)); c = sc(c, 1 - .30 * step(np.abs(q.fbm(.22, 4, .6, seed + 5) - .5), .010, .003))
        for p, w, ax in lanes:
            t = (q.y if ax == 'x' else q.x) - p + (q.fbm((.05, .05, 1), 2, .5, seed + 7) - .5) * 2.4; along = (q.x if ax == 'x' else q.y); m = sum(np.exp(-((np.abs(t - o) - 1.0) / .34) ** 2) for o in (-w * .22, w * .22)); c = sc(c, 1 - .30 * np.clip(m, 0, 1) * (.5 + .9 * q.fbm((.04, .6, 1) if ax == 'x' else (.6, .04, 1), 3, .6, seed + 8))); del along
        oil = step(q.fbm(.30, 4, .6, seed + 11), .66, .76); c = mix(c, C('#33312e'), oil * .55); wet = step(q.fbm((.10, .16, 1), 3, .55, seed + 12), .64, .70); c = mix(c, C('#6d8493') * .62, wet * .42)
        t = sample(im, q.x / art.w, q.y / art.h, False, 1.0); worn = step(q.fbm(1.3, 4, .62, seed + 13), .30, .52); c = mix(c, t[:, :3], t[:, 3] * (.30 + .62 * worn)); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=.9)
    return Mat(name, f, avg=C(base) * .8, rough=.9, spec=.2)


def steel(name, color=WHITE, tint=1.0, seed=0): return K.paint(name, color, .34, seed, tint, side='u', age=.7, low=0, grain=.12, plates=6.0)
def M(): return once('pt_mats', lambda: dict(dk=S.flat('pt_dark', '#33373a', .8), wh=S.flat('pt_white', '#e4e0d5', .6), rail=S.flat('pt_rail', '#4a4036', .8), con=S.concrete('pt_con', '#a5a197', stain=1.0, seed=3, holes=False), ye=S.flat('pt_yellow', '#dba520', .6), rd=S.flat('pt_red', '#b8402f', .6), gl=S.flat('pt_glass', '#22303a', .3, spec=.8), bl=S.flat('pt_blue', '#2d6390', .6), rub=S.flat('pt_rub', '#262523', .9), roof=S.metal('pt_roof', '#9fa8ab', .5, 6, ribs=1.1, rib_depth=.05, along='v'), deck=S.metal('pt_deck', '#6e463b', .6, 7, gloss=.8), hr=S.metal('pt_hr', '#9a4236', .6, 8, gloss=.8), hy=S.metal('pt_hy', '#a9853a', .6, 9, gloss=.8), hb=S.metal('pt_hb', '#4a6f8c', .6, 10, gloss=.8), wall=clad('pt_wall', '#c9c3b2'), wall2=clad('pt_wall2', '#7e9aa5')))


def clad(name, color):
    """Side of a shed: sheet metal, a row of gates with numbers' boards, windows under the eaves. u along the wall, z up."""
    c0 = C(color)
    def f(q):
        n = q.fbm(.5, 4, .6, 3); st = q.fbm((1.6, 1.6, .14), 4, .6, 4); c = sc(c0, (.80 + .30 * n) * (1 - .22 * step(st, .5, .75)) * (1 - .10 * (.5 + .5 * np.cos(q.u * 2 * math.pi / .9)))); a = q.u / 8.0; i = np.floor(a); u = (a - i) * 8; r = rand(i.astype(int), seed=5); gate = step(np.abs(u - 4), 2.3, 2.2) * step(q.z, 4.7, 4.6); g = np.where((r > .72)[:, None], C('#23272a'), np.where((r > .36)[:, None], C('#3f6f8c'), C('#a9552f'))); c = mix(c, sc(g, .8 + .3 * (((q.z / .7) % 1) > .12)), gate); w = step(np.abs(q.z - 6.3), .55, .5) * step(np.abs((q.u / 2.0) % 1 - .5), .44, .41); c = mix(c, C('#2b3b45') * (.7 + .9 * rand(np.floor(q.u / 2.0).astype(int), seed=8)[:, None]), w); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=.7)
    return Mat(name, f, avg=c0 * .8, rough=.7)


# ==================================================================================================== parts
def block(b, x0, y0, H, m):
    """Stack of containers: H[i][j] = how many lie on top of each other. Only outer faces, neighbours of the same height share one."""
    H = np.asarray(H, int); nx, ny = H.shape; X, Y = lambda i: x0 + i * CX, lambda j: y0 + j * CY; used = np.zeros_like(H, bool)
    for i in range(nx):
        for j in range(ny):
            if used[i, j] or not H[i, j]: continue
            j1 = j
            while j1 + 1 < ny and H[i, j1 + 1] == H[i, j] and not used[i, j1 + 1]: j1 += 1
            i1 = i
            while i1 + 1 < nx and (H[i1 + 1, j:j1 + 1] == H[i, j]).all() and not used[i1 + 1, j:j1 + 1].any(): i1 += 1
            used[i:i1 + 1, j:j1 + 1] = True; z = H[i, j] * CZ; b.quad((X(i), Y(j), z), (X(i1 + 1), Y(j), z), (X(i1 + 1), Y(j1 + 1), z), (X(i), Y(j1 + 1), z), m)
    def runs(n, f):
        k = 0
        while k < n:
            lo, hi = f(k); e = k + 1
            while e < n and f(e) == (lo, hi): e += 1
            if hi > lo: yield k, e, lo * CZ, hi * CZ
            k = e
    for i in range(nx):
        for a, e, lo, hi in runs(ny, lambda j: (H[i - 1, j] if i else 0, H[i, j])): b.quad((X(i), Y(e), lo), (X(i), Y(a), lo), (X(i), Y(a), hi), (X(i), Y(e), hi), m)
    for j in range(ny):
        for a, e, lo, hi in runs(nx, lambda i: (H[i, j - 1] if j else 0, H[i, j])): b.quad((X(a), Y(j), lo), (X(e), Y(j), lo), (X(e), Y(j), hi), (X(a), Y(j), hi), m)


def pile_of(r, nx, ny, top, empty=.10, rough=1.0):
    """Heights of a block: terraces, a few holes."""
    base = r.integers(max(2, top - 2), top + 1, (nx, 1)) + np.zeros((nx, ny), int); base -= (r.random((nx, ny)) < .30 * rough); base -= 2 * (r.random((nx, ny)) < .10 * rough); base[r.random((nx, ny)) < empty] = 0; base[:, 0] = np.maximum(1, base[:, 0] - r.integers(0, 2, nx)); return np.clip(base, 0, top)


def rtg(b, x, y, w, h, col, base=5.0):
    """Gantry crane on tyres over a block: spans w metres in y."""
    for dx in (0, base):
        for yy in (y, y + w): b.box(x + dx - .35, x + dx + .35, yy - .35, yy + .35, 1.2, h, col, 'u')
        b.box(x + dx - .45, x + dx + .45, y - .8, y + w + .8, h, h + 1.3, col)
    for yy in (y, y + w): b.box(x - 1.4, x + base + 1.4, yy - .5, yy + .5, .9, 1.7, col, 'u'); b.box(x, x + base, yy - .25, yy + .25, h * .55, h * .55 + .5, col); [b.box(x + d - .6, x + d + .6, yy - .35, yy + .35, 0, 1.1, M()['rub'], 'u') for d in (-.6, base + .6)]
    b.box(x + .4, x + base - .4, y + w * .55, y + w * .55 + 4, h + 1.3, h + 2.7, M()['wh'], 'u'); b.box(x + 1, x + base - 1, y + w * .55 - 2.2, y + w * .55, h - 2.0, h, M()['gl'])


def lorry(b, x, y, box=None, cab=None, rot=0):
    """Terminal tractor with a trailer; box: material of its container."""
    with b.at(x, y, 0, rot=rot):
        b.box(0, 2.3, -1.2, 1.2, .5, 3.0, cab or M()['wh'], 'u'); b.box(2.3, 2.7, -1.0, 1.0, .5, 1.6, M()['dk'], 'u'); b.box(-13, .2, -1.2, 1.2, 1.0, 1.4, M()['dk'], ''); [b.box(c - .55, c + .55, -1.25, 1.25, 0, 1.0, M()['rub'], 'u') for c in (1.2, -9.6, -11.2)]
        if box: b.box(-12.8, -.4, -1.22, 1.22, 1.4, 4.0, box, 'u')


def mast(b, x, y, h=28.0): b.tube([(x, y, 0), (x, y, h)], [.34, .20], M()['wh'], 4); b.box(x - 1.3, x + 1.3, y - 1.3, y + 1.3, h, h + .5, M()['dk']); b.box(x - .8, x + .8, y - .8, y + .8, 0, .9, M()['ye'], 'u')
def flatbox(n, c): return once('fb' + n, lambda: S.metal('pt_c' + n, c, .5, 12, gloss=.8, ribs=.56, rib_depth=.0, along='v'))


def marks_yard(rows, park=(), hatch=()):
    """Painted lines of a tile: yellow lanes [(y0, y1)], white parking rows (x0, x1, y0, y1, n), yellow hatched fields (x0, x1, y0, y1)."""
    a = Art(TX, TY, 14, ss=2); Y, Wt = '#e0b030', '#e9e6dc'
    for y0, y1 in rows:
        a.line([(0, y0), (TX, y0)], .30, Y); a.line([(0, y1), (TX, y1)], .30, Y); m = (y0 + y1) / 2
        for x in np.arange(1, TX, 8): a.line([(x, m), (x + 3.6, m)], .22, Wt)
        for x in (18, 58): a.poly([(x, m - 1.9), (x + 3.2, m - 1.9), (x + 3.2, m - 2.5), (x + 5.4, m - 1.6), (x + 3.2, m - .7), (x + 3.2, m - 1.3), (x, m - 1.3)], Wt)
    for x0, x1, y0, y1, n in park:
        for i in range(n + 1): x = x0 + (x1 - x0) * i / n; a.line([(x, y0), (x, y1)], .22, Wt)
        a.line([(x0, y1), (x1, y1)], .22, Wt)
    for x0, x1, y0, y1 in hatch:
        for t in np.arange(x0 - (y1 - y0), x1, 1.9):
            p, q = max(t, x0), min(t + (y1 - y0), x1)
            if q > p: a.line([(p, y0 + p - t), (q, y0 + q - t)], .30, Y)
        a.line([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], .30, Y)
    return a


def plate(b, m, y0=0.0): b.quad((0, y0, 0), (TX, y0, 0), (TX, TY, 0), (0, TY, 0), m)


# ==================================================================================================== far models
def yard_a():
    """Two blocks side by side, a crane over the first one, lorries on the lane between them."""
    b = B('yard_a', 11); r = np.random.default_rng(11); a = marks_yard([(1.0, 8.6), (30.4, 38.0)], hatch=[(76.6, 80, 9, 30)]); plate(b, ground('pt_ga', a, 21, lanes=[(4.8, 8, 'x'), (34.2, 8, 'x')])); m1, m2 = boxes(1.0, 9.6, 1), boxes(1.0, 38.8, 2)
    H = pile_of(r, 6, 7, 5); H[3, 2:] = np.minimum(H[3, 2:], 2); block(b, 1.0, 9.6, H, m1); H = pile_of(r, 6, 7, 5, .06); block(b, 1.0, 38.8, H, m2); rtg(b, 41.0, 7.0, 23.2, 17.5, steel('pt_rtg', '#d8a12a', 0, 31)); lorry(b, 34, 32.4, flatbox('r', '#9c3f2c'), M()['ye']); lorry(b, 66, 5.8, None, M()['wh']); mast(b, 78.6, 34.2); return b


def yard_b():
    """Empties, stacked high, and a row of white cooled boxes with their racks."""
    b = B('yard_b', 12); r = np.random.default_rng(12); a = marks_yard([(22.6, 30.2)], hatch=[(0, 8, 31, 37)]); plate(b, ground('pt_gb', a, 22, '#87857f', lanes=[(26.4, 8, 'x')])); H = pile_of(r, 6, 8, 6, .04, 1.4); block(b, 1.6, .8, H, boxes(1.6, .8, 3)); H = pile_of(r, 6, 8, 4, .16); H[:2, :3] = 0; block(b, 1.6, 38.0, H, boxes(1.6, 38.0, 4))
    for x in (40.0, 53.0): b.box(x - .5, x + .5, 31.6, 37.0, 0, 7.5, M()['dk'], 'u')
    lorry(b, 22, 24.6, flatbox('b', '#2b5a80'), M()['rd']); lorry(b, 24, 35.0, flatbox('w', '#dcd8cc'), M()['wh'], 180); rtg(b, 14.0, 36.0, 25.0, 18.0, steel('pt_rtg2', '#2f6f9e', 0, 32)); return b


def yard_c():
    """A long shed with ribbed roof, gates, parked trailers and some boxes."""
    b = B('yard_c', 13); r = np.random.default_rng(13); m = M(); a = marks_yard([(2.0, 9.6)], park=[(4, 76, 11, 24, 18)], hatch=[(62, 78, 27, 56)]); plate(b, ground('pt_gc', a, 23, '#817f7a', lanes=[(5.8, 8, 'x')]))
    x0, x1, y0, y1, h = 3.0, 59.0, 30.0, 56.0, 8.2; ym = (y0 + y1) / 2; b.quad((x0, y0, 0), (x1, y0, 0), (x1, y0, h), (x0, y0, h), m['wall']); b.face([(x0, y1, 0), (x0, y0, 0), (x0, y0, h), (x0, ym, h + 4.2), (x0, y1, h)], m['wall']); b.quad((x0 - .6, y0 - .7, h - .1), (x1, y0 - .7, h - .1), (x1, ym, h + 4.3), (x0 - .6, ym, h + 4.3), m['roof']); b.quad((x0 - .6, ym, h + 4.3), (x1, ym, h + 4.3), (x1, y1 + .7, h - .1), (x0 - .6, y1 + .7, h - .1), m['roof'])
    for x in (12, 26, 40, 54): b.box(x - 1.2, x + 1.2, ym - .9, ym + .9, h + 3.9, h + 5.4, m['wh'], 'u')
    b.box(x0 - .05, x1, y0 - 2.6, y0, 5.0, 5.3, m['bl'], ''); cols = [flatbox(*q) for q in (('r', '#9c3f2c'), ('b', '#2b5a80'), ('w', '#dcd8cc'), ('o', '#b4742c'), ('g', '#3a6652'))]
    for i, x in enumerate(np.arange(6, 76, 4.0)):
        if r.random() < .72: b.box(x - 1.22, x + 1.22, 11.4, 23.6, .9 if r.random() < .5 else 1.4, 4.0, cols[i * 3 % 5], ''); b.box(x - .9, x + .9, 12.0, 23.0, 0, 1.0, m['rub'], 'u')
    H = pile_of(r, 1, 9, 4, .1); block(b, 63.6, 28.5, H, boxes(63.6, 28.5, 5)); lorry(b, 40, 7.8, flatbox('o', '#b4742c'), m['wh'], 180); mast(b, 79, 26); return b


def apron():
    """Strip along the water: quay wall with fenders, crane rails, lanes, hatch covers, lorries under the cranes."""
    b = B('apron', 14); r = np.random.default_rng(14); m = M(); a = marks_yard([(10.0, 17.0), (17.6, 24.6), (38.0, 45.0)], hatch=[(20, 36, 26, 31), (58, 74, 26, 31)]); plate(b, ground('pt_gd', a, 24, '#96938b', 5.0, lanes=[(13.5, 7, 'x'), (21, 7, 'x'), (41.5, 7, 'x')])); b.quad((0, 0, -4.5), (TX, 0, -4.5), (TX, 0, 0), (0, 0, 0), m['con'])
    for x in np.arange(4, TX, 8.0): b.box(x - .55, x + .55, -.7, 0, -3.4, -.5, m['rub'], 'b'); b.box(x + 3.6, x + 4.5, .6, 1.4, 0, .9, m['dk'], 'u')
    b.box(0, TX, .15, .55, 0, .35, m['ye'], 'ublr'); [b.box(0, TX, y - .22, y + .22, 0, .14, m['rail'], 'ublr') for y in (3.0, 33.0)]
    for x in (4, 44): [b.box(x, x + 12.4, 27.0, 38.0 - 1.2, k * .62, k * .62 + .5, m[c], 'u') for k, c in enumerate(('hr', 'hb', 'hr'))]
    lorry(b, 30, 12.0, flatbox('b', '#2b5a80'), m['ye']); lorry(b, 70, 19.6, flatbox('w', '#dcd8cc'), m['ye']); lorry(b, 52, 41.4, flatbox('g', '#3a6652'), m['wh']); H = pile_of(r, 6, 5, 4, .1); block(b, 1.0, 46.0, H, boxes(1.0, 46.0, 6)); return b


def sts():
    """Ship-to-shore crane, 68 m high: portal over the rails (y = 3 and 33), boom over the water, machine house, stays, a box on the ropes."""
    b = B('sts', 15); mn = steel('pt_sts', WHITE, 1.0, 41); m = M(); X, ya, yb, zg = 9.0, 3.0, 33.0, 43.0; g = lambda p, q, w, h=None, mt=mn: beam(b, p, q, w, h or w, mt, caps=False)
    for y in (ya, yb):
        b.box(-X - 3.4, X + 3.4, y - .75, y + .75, 2.2, 4.0, mn, 'u'); [b.box(x - 3.0, x + 3.0, y - .5, y + .5, .3, 2.0, m['dk'], 'u') for x in (-X, X)]
        for x in (-X, X): g((x, y, 4), (x, y, zg), 1.7)
        g((-X, y, 17.5), (X, y, 17.5), 1.2, 1.8); g((-X, y, zg - 1), (X, y, zg - 1), 1.4, 2.0)
    for x in (-X, X): g((x, ya, 17.5), (x, yb, 17.5), 1.3, 1.9); g((x, ya, zg - 1), (x, yb, zg - 1), 1.5, 2.2); g((x, ya, 18.5), (x, yb, zg - 2), .95)
    for x in (-3.4, 3.4): b.box(x - .75, x + .75, -46, 50, zg, zg + 2.3, mn)
    for y in (-45.5, -30, -14, 16, 49): b.box(-3.4, 3.4, y - .4, y + .4, zg + .4, zg + 1.6, mn, 'u')
    ap = 67.0
    for s_ in (-1, 1): g((s_ * 8.4, ya, zg), (s_ * 2.0, ya + 2, ap), 1.1); g((s_ * 8.4, yb, zg), (s_ * 2.0, ya + 2, ap), .8); [g((s_ * 2.4, ya + 2, ap - .5), (s_ * 3.4, y, zg + 2.2), .42) for y in (-43, -22, 46)]
    b.box(-2.8, 2.8, ya + .9, ya + 3.1, ap - 1, ap + .8, mn); g((-5.2, ya + 1, 55), (5.2, ya + 1, 55), .7); b.box(-5, 5, 31, 44, zg + 2.3, zg + 8.0, m['wh'], 'u'); b.box(-5.05, -5, 33, 42, zg + 4.6, zg + 5.4, m['dk'], '')
    b.box(-2.6, 2.6, -24, -18, zg - 1.2, zg + 2.8, m['dk']); b.box(1.0, 3.2, -17.6, -15, zg - 3.6, zg - .8, m['gl']); zc = 24.0; [b.tube([(x, y, zc + 3.4), (x * .9, y, zg - 1)], .09, m['dk'], 3) for x in (-2.2, 2.2) for y in (-22, -20)]; b.box(-6.1, 6.1, -22.2, -19.8, zc + 2.6, zc + 3.4, m['ye']); b.box(-6.1, 6.1, -22.2, -19.8, zc, zc + 2.59, flatbox('r', '#9c3f2c'))
    for k in range(4): z0, z1 = 4 + k * 9.6, 13.6 + k * 9.6; g((-X - 1.3, yb - (1 if k % 2 else 9), z0), (-X - 1.3, yb - (9 if k % 2 else 1), z1), .5, 1.0, m['ye'])
    return b


def _hull(b, L, W, H, mats, bow=1.35, boot=1.7):
    """Ship's hull from section to section; waterline at z = 0, stern at x = 0, bow at x = L. → half width of the deck at x"""
    S_ = [(0, .74, .70), (.03, .86, .78), (.12, 1, .94), (.72, 1, 1), (.84, .84, .74), (.93, .50, .36), (.985, .14, .05), (1.0, .02, .0)]; hull, red = mats; ht = lambda t: H * (1 + (bow - 1) * max(0, (t - .80) / .20) ** 1.5); W2 = W / 2; P = lambda t, k, z, s_: ((t * L + (z / H) * max(0, t - .9) * L * .35 - (L * .015 if t == 0 else 0) * (z / H)), s_ * W2 * k, z)
    for (t0, d0, w0), (t1, d1, w1) in zip(S_[:-1], S_[1:]):
        for s_ in (-1, 1):
            q = [P(t0, w0, -1, s_), P(t1, w1, -1, s_), P(t1, w1 + (d1 - w1) * .35, boot, s_), P(t0, w0 + (d0 - w0) * .35, boot, s_)]; r = [q[3], q[2], P(t1, d1, ht(t1), s_), P(t0, d0, ht(t0), s_)]
            for f, m in ((q, red), (r, hull)): b.quad(*(f if s_ < 0 else (f[1], f[0], f[3], f[2])), m, .5)
        b.quad(P(t0, d0, ht(t0), -1), P(t1, d1, ht(t1), -1), P(t1, d1, ht(t1), 1), P(t0, d0, ht(t0), 1), M()['deck'], .5)
    b.quad(P(0, .70, -1, 1), P(0, .70, -1, -1), P(0, .74, H, -1), P(0, .74, H, 1), hull, .5); return lambda x: W2 * float(np.interp(x / L, [q[0] for q in S_], [q[1] for q in S_]))


def untinted(m):
    """Keep the own colour whatever the copy is tinted with."""
    if getattr(m, 'own', False): return
    f0 = m.f; m.own = True; m.f = lambda q: {**f0(q), 'paint': 0.0}


def windows(name, color, dz=2.9, pit=1.9):
    c0 = C(color)
    def f(q): n = q.fbm(.4, 3, .6, 4); c = sc(c0, .84 + .26 * n); z = q.z / dz; u = q.u / pit; w = step(np.abs(z % 1 - .55), .20, .15) * step(np.abs(u % 1 - .5), .30, .24); w = w * (np.abs(q.NG[:, 2]) < .5); c = mix(c, C('#1f2b34') * (.8 + 1.2 * rand(np.floor(u).astype(int), np.floor(z).astype(int), seed=3)[:, None]), w); st = q.fbm((1.2, 1.2, .12), 3, .6, 9); return dict(c=sc(c, 1 - .16 * step(st, .52, .74)), h=np.zeros(q.n, np.float32), paint=0.0, rough=.6)
    return Mat(name, f, avg=c0 * .85, rough=.6)


def ship():
    """Container ship of 205 m, loaded; hull freely colourable."""
    b = B('ship', 16); r = np.random.default_rng(16); m = M(); L, W, H = 205.0, 30.0, 13.0; hull = K.paint('pt_hull', WHITE, .5, 61, 1.0, side='u', age=.9, low=0, grain=.10, plates=5.0); _hull(b, L, W, H, (hull, S.flat('pt_boot', '#8c3527', .8, dirt=.4)))
    bridge(b, 36.0, H, 8.5, n=7, beam_=W, full=False, funnel='#c8702e')
    for i, (x0, n, top) in enumerate(((1.0, 1, 4), (39.0, 3, 6), (80.0, 3, 6), (121.0, 3, 5), (161.5, 1, 4))):
        with b.at(x0, -13.3 if x0 < 160 else -9.6, H + .9): ny = 10 if x0 < 160 else 7; block(b, 0, 0, np.maximum(1, np.clip(pile_of(r, n, ny, top, .0, 1.2), 1, top)), shifted(boxes(0, 0, 70 + i), (x0, -13.3 if x0 < 160 else -9.6, H + .9)))
        b.box(x0 - .4, x0 - .05, -13.4 if x0 < 160 else -9.8, 13.4 if x0 < 160 else 9.2, H, H + 8, m['dk'], 'u') if i else None
    b.tube([(L - 10, 0, H * 1.2), (L - 10, 0, H + 17)], .4, m['wh'], 4); return b


def shifted(m, d):
    """The same material for a part that stands elsewhere: it sees its own coordinates."""
    f0, d = m.f, np.array(d, np.float32)
    def f(q): p = q.P; q.P = p - d; r = f0(q); q.P = p; return r
    m.f = f; m.name += f'_{d[0]:.0f}'; return m


def deckhouse(name, color, z0, dz=2.8, low=2, pit=2.1):
    """Side of a ship's deckhouse: the `low` lowest decks have small round windows, the others only a door here and there; seams of the plates, rust that runs down. z0: foot, dz: height of a deck."""
    c0 = C(color)
    def f(q):
        n = q.fbm(.4, 3, .6, 4); c = sc(c0, .86 + .22 * n); side = np.abs(q.NG[:, 2]) < .5; z = (q.z - z0) / dz; k = np.floor(z); w = (z - k) * dz; u = q.u / pit; j = np.floor(u); s_ = (u - j - .5) * pit; r = rand(j.astype(int), k.astype(int), seed=8); c = sc(c, 1 - .10 * step(np.abs((q.u / 3.4) % 1 - .5) * 3.4, .10, .03) * side)
        d = np.hypot(s_, w - 1.65); m = side & (k >= 0) & (k < low) & (r < .84); c = mix(c, C('#a7a69f'), step(d, .46, .38) * m * .8); c = mix(c, C('#17212a'), step(d, .34, .26) * m); m = side & (k >= low) & (r < .22); e = step(np.abs(s_), .50, .44) * step(np.abs(w - 1.12), 1.06, 1.0); c = mix(c, C('#7f8b90'), e * m * .75)
        st = q.fbm((1.2, 1.2, .12), 3, .6, 9); c = sc(c, 1 - .15 * step(st, .52, .74)); return dict(c=mix(c, C('#96603c'), step(q.fbm((1.5, 1.5, .10), 4, .6, 12), .64, .80) * .42 * side), h=np.zeros(q.n, np.float32), paint=0.0, rough=.6)
    return Mat(name, f, avg=c0 * .9, rough=.6)


def shipglass():
    """The row of windows of a ship's bridge: dark glass that mirrors a little sky, white posts every 1.3 m."""
    def f(q): t = np.clip(q.fbm((.5, .5, .5), 2, .5, 3), 0, 1); c = mix(np.repeat(C('#16222b')[None], q.n, 0), C('#5b7788'), .15 + .45 * t); return dict(c=mix(c, C('#e9e6dc') * .92, step(np.abs((q.u / 1.3) % 1 - .5) * 1.3, .55, .59)), h=np.zeros(q.n, np.float32), paint=0.0, rough=.3)
    return Mat('pt_shipglass', f, avg=C('#2c3b46'), rough=.3, spec=.8)


def funnelpaint(name, color, z0, z1):
    """Funnel: own colour, a broad light band with a thin line, black top; z0, z1: foot and top."""
    c0 = C(color)
    def f(q): t = (q.z - z0) / (z1 - z0); c = sc(c0, .84 + .28 * q.fbm(.6, 3, .6, 5)); c = mix(c, C('#ece7da'), step(np.abs(t - .60), .125, .115)); c = mix(c, C('#c8502f'), step(np.abs(t - .60), .040, .032)); return dict(c=mix(c, C('#1c1d1f'), step(t, .845, .855)), h=np.zeros(q.n, np.float32), paint=0.0, rough=.6)
    return Mat(name, f, avg=c0, rough=.6)


def strip(b, p, q, w, m, up=(0, 0, 1), two=False):
    """Flat bar between two points, w wide along `up`, seen from its right side (along p → q); two: from both."""
    p, q, u = (np.array(v, float) for v in (p, q, up)); u *= w / 2; b.quad(p - u, q - u, q + u, p + u, m)
    if two: b.quad(q - u, p - u, p + u, q + u, m)


def fence(b, pts, m, h=1.05, gap=2.6, two=False, posts=True):
    """Ship's rail along a polyline: hand rail, knee rail, posts; seen from the right side of its direction."""
    for p, q in zip(pts[:-1], pts[1:]):
        p, q = np.array(p, float), np.array(q, float); n = max(1, round(float(np.linalg.norm(q - p)) / gap)); t = (q - p) / np.linalg.norm(q - p); [strip(b, p + (0, 0, h * k), q + (0, 0, h * k), w, m, two=two) for k, w in ((1, .13), (.52, .09))]
        if posts: [strip(b, (c := p + (q - p) * i / n) + (0, 0, 0), c + (0, 0, h), .11, m, up=t * -1, two=two) for i in range(n + 1)]


def walk(b, x0, x1, y, yi, xi, z, d, m):
    """Plate that sticks out round a deck: x0…x1, half width y; inside (half width yi, front wall xi) stands the next deck."""
    e = .1; b.quad((x0, -y, z - d), (x1, -y, z - d), (x1, -y, z), (x0, -y, z), m); b.quad((x1, -y, z - d), (x1, y, z - d), (x1, y, z), (x1, -y, z), m); b.quad((x1, y, z - d), (x0, y, z - d), (x0, y, z), (x1, y, z), m)
    for (a0, c0, a1, c1) in ((x0, -y, x1, -yi + e), (x0, yi - e, x1, y), (xi - e, -yi + e, x1, yi - e)): b.quad((a0, c0, z), (a1, c0, z), (a1, c1, z), (a0, c1, z), m); b.quad((a0, c1, z - d), (a1, c1, z - d), (a1, c0, z - d), (a0, c0, z - d), m)


def lifeboat(b, x, y, z, s_, arms=2):
    """Closed lifeboat in its davits; s_: side of the ship (-1 right, 1 left)."""
    m = M(); o = once('pt_boat', lambda: S.flat('pt_boat', '#dd6526', .5)); b.tube([(x + d, y, z + h) for d, h in ((-3.7, .35), (-2.7, .06), (0, 0), (2.7, .06), (3.7, .35))], [.30, 1.02, 1.22, 1.02, .30], o, 6); b.box(x - 2.9, x - 1.5, y - .55, y + .55, z + 1.0, z + 1.75, o, 'u'); strip(b, *(((x - 3.2, y - 1.17, z), (x + 3.2, y - 1.17, z)) if s_ < 0 else ((x + 3.2, y + 1.17, z), (x - 3.2, y + 1.17, z))), .16, m['wh'])
    for d in (-2.5, 2.5)[:arms]: P = [(x + d, y - s_ * 2.6, z - 2.2), (x + d, y - s_ * 1.7, z + 1.7), (x + d, y + s_ * .5, z + 2.3)]; [beam(b, p, q, .34, .42, m['wh'], up=(1, 0, 0), caps=False) for p, q in zip(P[:-1], P[1:])]; b.tube([(x + d, y, z + 2.2), (x + d, y, z + 1.0)], .05, m['dk'], 3)


def bridge(b, x, H, wide, n=5, dz=2.8, beam_=24.0, low=2, full=True, color='#ebe8df', funnel='#2d6390'):
    """Deckhouse of a ship: decks that grow narrower, on top the wheelhouse with one leaning row of windows and wings out to both sides of the ship, mast with radar, rails, outside stairs, boats, funnel behind.
    x: front wall, H: height of the main deck, wide: half width of the upper decks, n: decks below the bridge; full: every detail (near ships). Bow towards +x."""
    m = M(); w = deckhouse(f'pt_dh{H:.0f}', color, H, dz, low); gl = once('pt_shipglass', shipglass); wh, st = m['wh'], S.flat('pt_stair', '#8c9396', .7); L = [(12.8 if k < 1 else 11.6 if k < 2 else 10.0, wide + (3.2 if k < 1 else 2.0 if k < 2 else 0)) for k in range(n)]
    for k, (d, y) in enumerate(L):      # the decks, each with a walk around it
        z = H + k * dz; f = x + (.9 if k < 2 else 0); b.box(f - d, f, -y, y, z, z + dz, w, 'u' if k > 1 else 'u'); e = 1.15 if k + 1 >= 2 else .5; Y = L[k + 1][1] + 1.25 if k + 1 < n else wide + .3; Y = max(Y, y); F = x + (1.1 if k > 1 else 1.0)
        if k + 1 < n:
            walk(b, x - 11.2, F, Y, L[k + 1][1], x + (.9 if k + 1 < 2 else 0), z + dz + .02, .18, wh); fence(b, [(x - 11.2, -Y, z + dz), (F, -Y, z + dz), (F, Y, z + dz)] if full else [(F, -Y, z + dz), (F, Y, z + dz)], wh, gap=2.6 if full else 5, posts=full or k > 1)
            if full: a = (x - 9.6, x - 6.4); a = a if k % 2 else a[::-1]; yy = -Y + .55; p, q = (a[0], yy, z + dz), (a[1], yy, z + 2 * dz); beam(b, p, q, .8, .22, st, caps=False); [strip(b, *sorted(((p[0], yy - .42, p[2] + h), (q[0], yy - .42, q[2] + h))), .11, wh) for h in (1.0,)]; [strip(b, (p[0] + (q[0] - p[0]) * t, yy - .42, p[2] + dz * t), (p[0] + (q[0] - p[0]) * t, yy - .42, p[2] + dz * t + 1.0), .10, wh, up=(-1, 0, 0)) for t in (.25, .75)]
        del e
    z = H + n * dz; W2 = beam_ / 2 + 1.0; h = 3.1; a0, a1, g0, g1 = x - 8.0, x + .3, z + 1.15, z + 2.45; y = wide - .3      # wheelhouse
    b.box(x - 4.6, x + 1.3, -W2, W2, z - .22, z + .04, wh, ''); [b.quad(*q, wh) for q in (((x + 1.3, -W2, z), (x + 1.3, W2, z), (x + 1.3, W2, z + 1.12), (x + 1.3, -W2, z + 1.12)), ((x - 4.6, -W2, z), (x + 1.3, -W2, z), (x + 1.3, -W2, z + 1.12), (x - 4.6, -W2, z + 1.12)), ((x + 1.24, W2, z), (x + 1.24, y, z), (x + 1.24, y, z + 1.12), (x + 1.24, W2, z + 1.12)), ((x + 1.24, -y, z), (x + 1.24, -W2, z), (x + 1.24, -W2, z + 1.12), (x + 1.24, -y, z + 1.12)), ((x - 4.6, -y, z), (x - 4.6, -W2, z), (x - 4.6, -W2, z + 1.12), (x - 4.6, -y, z + 1.12)), ((x + 1.3, W2 - .06, z), (x - 4.6, W2 - .06, z), (x - 4.6, W2 - .06, z + 1.12), (x + 1.3, W2 - .06, z + 1.12)))]
    [beam(b, (x + d, s_ * (wide + .02), z - 2.6), (x + d, s_ * (W2 - 1.0), z - .2), .28, .34, wh, caps=False) for s_ in (-1, 1) for d in ((-3.6, .6) if full else (.6,))]; b.box(x + .55, x + 1.36, -W2 - .05, -W2 + .5, z + 1.12, z + 1.75, S.flat('pt_green', '#2f8a58', .5), 'u')
    b.box(a0, a1, -y, y, z, g0, wh, 'ut'); lean = .62; q = [(a1, -y), (a1, y)]; b.quad((a1, -y, g0), (a1, y, g0), (a1 + lean, y + .25, g1), (a1 + lean, -y - .25, g1), gl); b.quad((a0, -y, g0), (a1, -y, g0), (a1 + lean, -y - .25, g1), (a0, -y - .25, g1), gl); b.quad((a1, y, g0), (a0, y, g0), (a0, y + .25, g1), (a1 + lean, y + .25, g1), gl); b.quad((a0, y, g0), (a0, -y, g0), (a0, -y - .25, g1), (a0, y + .25, g1), wh); del q
    b.box(a0 - .3, a1 + lean + .45, -y - .7, y + .7, g1, z + h, wh, ''); zr = z + h; fence(b, [(a0, -y - .5, zr), (a1 + .6, -y - .5, zr), (a1 + .6, y + .5, zr)], wh, gap=2.6 if full else 5)
    X = x - 5.2; b.lathe([(.62, 0), (.30, 7.2)], wh, 5, X, 0, zr); b.box(X - .5, X + 1.9, -.8, .8, zr + 2.7, zr + 2.95, wh, ''); b.box(X + .9, X + 1.2, -1.75, 1.75, zr + 3.35, zr + 3.75, wh, ''); b.box(X + .95, X + 1.15, -.15, .15, zr + 2.95, zr + 3.35, m['dk'], 'tu'); b.box(X - .12, X + .12, -3.0, 3.0, zr + 5.0, zr + 5.22, wh, ''); b.box(X - .95, X - .65, -1.3, 1.3, zr + 6.0, zr + 6.32, wh, ''); b.box(X - .9, X, -.2, .2, zr + 5.7, zr + 6.0, wh, '')
    if full:
        [b.lathe([(.35, 0), (.35, .7), (.95, 1.1), (1.0, 1.7), (.62, 2.35), (0, 2.6)], wh, 7, X + .6, s_ * 4.3, zr) for s_ in (-1, 1)]; [b.tube([(X - 1.6, s_ * 3.0, zr), (X - 1.6, s_ * 3.0, zr + 5.4)], .07, wh, 3) for s_ in (-1, 1)]; [b.tube([(X, s_ * 2.9, zr + 5.1), (X + 3.0, s_ * 2.9, zr + .2)], .045, m['dk'], 3) for s_ in (-1, 1)]
        lifeboat(b, x - 3.6, -wide - 3.05, H + 2 * dz + 2.3, -1); lifeboat(b, x - 3.6, wide + 3.05, H + 2 * dz + 2.3, 1, 1)
    x0, x1, zt = x - 19.6, x - 13.2, z + 1.6; b.box(x - 21.0, x - 12.0, -4.4, 4.4, H, H + 2.6 * dz, w, 'u'); fp = funnelpaint(f'pt_fun{H:.0f}', funnel, H + 2.6 * dz, zt); b.prism([(x0, H + 2.6 * dz), (x1, H + 2.6 * dz), (x1 - .7, zt), (x0 + .5, zt - .8)], -2.5, 2.5, fp); [b.tube([(x0 + 1.6 + i * 1.5, dy, zt - 1.0), (x0 + 1.3 + i * 1.5, dy, zt + 1.2 + .3 * (i % 2))], .36, m['dk'], 5) for i, dy in ((0, -.8), (1, .7), (2, -.6))]; return z


def deck_crane(b, x, H, slew, lift, drop=9.0, L=23.0, col=None):
    """Deck crane on a round pillar: house with driver's cabin, lattice jib, ropes, hook. slew: degrees, 0 = towards the bow; lift: degrees above the horizon; drop: metres of rope."""
    m = M(); ye = col or once('pt_dcrane', lambda: steel('pt_dcrane', '#dda22b', 0, 44)); b.box(x - 2.0, x + 2.0, -4.4, 4.4, H, H + 2.9, m['wh'], 'u'); b.lathe([(1.55, 2.9), (1.35, 9.6), (1.85, 10.0), (1.85, 10.5)], m['wh'], 8, x, 0, H)
    with b.at(x, 0, H + 10.5, rot=slew):
        b.box(-2.3, 1.2, -1.45, 1.45, 0, 4.6, ye, 'u'); b.box(-2.7, -2.3, -1.1, 1.1, .5, 3.4, m['dk'], 'r'); b.box(.6, 2.6, -3.0, -1.45, .9, 3.0, m['gl'], 'b'); b.box(.4, 2.9, -3.2, -1.4, 3.0, 3.22, m['wh'], ''); b.box(.5, 2.7, -3.1, -1.4, .45, .9, m['wh'], '')
        for s_ in (-1, 1): beam(b, (-2.0, s_ * 1.2, 4.6), (-1.1, s_ * .9, 8.2), .30, .34, ye, caps=False); beam(b, (.9, s_ * 1.2, 4.6), (-1.1, s_ * .9, 8.2), .24, .28, ye, caps=False)
        b.box(-1.5, -.7, -1.15, 1.15, 7.9, 8.5, ye, ''); e = math.radians(lift); ux, uz = np.array((math.cos(e), 0, math.sin(e))), np.array((-math.sin(e), 0, math.cos(e))); P0 = np.array((1.3, 0, 1.3)); at = lambda s_, y, h: P0 + ux * (s_ * L) + uz * h + (0, y, 0); K_ = [(0, 1.25, .0, .35), (.20, 1.15, -.55, .85), (.76, .72, -.50, .70), (1, .42, -.10, .35)]; wy, lo, hi = (lambda t, i=i: float(np.interp(t, [k[0] for k in K_], [k[i] for k in K_])) for i in (1, 2, 3))
        for s_ in (-1, 1):
            for i in (2, 3): [b.tube([at(p[0], s_ * p[1], p[i]), at(q[0], s_ * q[1], q[i])], .15, ye, 3) for p, q in zip(K_[:-1], K_[1:])]
            T_ = np.linspace(.04, .98, 12); [strip(b, at(t, s_ * wy(t), (lo if i % 2 else hi)(t)), at(v, s_ * wy(v), (hi if i % 2 else lo)(v)), .17, ye, up=uz, two=True) for i, (t, v) in enumerate(zip(T_[:-1], T_[1:]))]
        T_ = np.linspace(.04, .98, 9); [strip(b, at(t, (-1 if i % 2 else 1) * wy(t), hi(t)), at(v, (1 if i % 2 else -1) * wy(v), hi(v)), .16, ye, up=ux, two=True) for i, (t, v) in enumerate(zip(T_[:-1], T_[1:]))]
        tip = at(1, 0, .1); b.box(tip[0] - .5, tip[0] + .5, -.55, .55, tip[2] - .5, tip[2] + .5, ye, ''); [b.tube([(-1.1, s_ * .5, 8.4), tip + (0, s_ * .4, .4)], .055, m['dk'], 3) for s_ in (-1, 1)]
        [b.tube([tip + (0, s_ * .28, -.4), tip + (0, s_ * .28, -drop)], .05, m['dk'], 3) for s_ in (-1, 1)]; k = tip - (0, 0, drop); b.box(k[0] - .42, k[0] + .42, -.55, .55, k[2] - 1.3, k[2], ye, ''); b.box(k[0] - .46, k[0] + .46, -.59, .59, k[2] - .85, k[2] - .45, m['dk'], 'tu'); b.tube([k + (0, 0, -1.3), k + (0, 0, -1.9), k + (.45, 0, -2.3), k + (.55, 0, -1.8)], .13, m['dk'], 4)


def bulker():
    """Freighter of 150 m with deck cranes; it lies behind the finish and shows its bow quarter, so the bridge is made for looking at."""
    b = B('bulker', 17); m = M(); L, W, H = 150.0, 24.0, 9.5; hull = K.paint('pt_hull2', WHITE, .7, 62, 1.0, side='u', age=1.0, low=0, grain=.10, plates=5.0); half = _hull(b, L, W, H, (hull, S.flat('pt_boot', '#8c3527', .8, dirt=.4))); bridge(b, 26.0, H, 6.6)
    def cover(q): n = q.fbm(.5, 3, .6, 6); d = np.abs((q.x - 32) / 2.5 % 1 - .5) * 2.5; c = sc(C('#7f8f84'), .80 + .30 * n); c = sc(c, 1 - .35 * step(d, .16, .06)); return dict(c=mix(c, C('#7a4a30'), step(q.fbm(.8, 4, .6, 7), .60, .74) * .55), h=np.zeros(q.n, np.float32), paint=0.0, rough=.8)
    hc = Mat('pt_hatch', cover, avg=C('#7f8f84') * .8, rough=.8); co = S.flat('pt_coam', '#7a3a2a', .8, dirt=.3)
    for i in range(5): x = 32 + i * 20.0; w = min(8.0, half(x + 15) - 1.6); b.box(x, x + 15, -w, w, H, H + 1.5, co, 'ut'); b.box(x - .25, x + 15.25, -w - .35, w + .35, H + 1.5, H + 2.35, hc, '')
    deck_crane(b, 49.5, H, 36, 46, 13); deck_crane(b, 89.5, H, 22, 31, 7); deck_crane(b, 129.0, H, 30, 52, 9)
    for s_ in (-1, 1): P = [(x, s_ * (half(x) - .15), H) for x in (30, 60, 90, 108)]; fence(b, P if s_ < 0 else P[::-1], m['wh'], gap=6.0)
    fence(b, [(4.5, -half(4.5) + .1, H), (.3, -half(.3) + .2, H), (.3, half(.3) - .2, H)][::-1], m['wh'], gap=4.0, two=True); beam(b, (30, -W / 2 - .7, H + .1), (12.5, -W / 2 - .9, 1.4), .9, .25, m['wh'], caps=False); strip(b, (12.5, -W / 2 - 1.36, 2.4), (30, -W / 2 - 1.16, H + 1.1), .12, m['wh'])      # rails, gangway
    zb = H * 1.24; b.tube([(141.5, 0, zb - .6), (141.5, 0, zb + 10)], [.42, .22], m['wh'], 5); b.box(141.3, 141.7, -1.9, 1.9, zb + 7, zb + 7.25, m['wh'], ''); b.box(135.5, 138.0, -3.2, 3.2, H, zb + .9, m['dk'], 'u'); b.box(146.2, 146.9, -1.7, -1.1, H * .92, H * .92 + 1.8, m['dk'], ''); return b


def launch():
    """Pilot boat, 14 m."""
    b = B('launch', 18); m = M(); _hull(b, 14.0, 4.4, 1.7, (K.paint('pt_hull3', WHITE, .2, 63, 1.0, side='u', low=0, grain=.3), m['rub']), 1.5, .35); b.box(4.0, 8.6, -1.5, 1.5, 1.7, 3.9, windows('pt_lw', '#efece2', 4.0, 1.1), 'u'); b.box(3.7, 9.0, -1.7, 1.7, 3.9, 4.05, m['wh']); b.box(5.2, 6.6, -1.0, 1.0, 4.05, 5.6, flatbox('o', '#b4742c'), 'u'); b.tube([(5.0, 0, 4), (5.0, 0, 8.2)], .10, m['wh'], 4); return b


# ==================================================================================================== the crane over the road
def spreader(b, yc, zs, top, dk, hz):
    """Lifting frame on the roof of the box (z = zs): two beams that slide in a middle frame, an end beam over each end of the box with a lock house on every corner casting and a guide arm that hangs over the edge, on top the
    head block with four sheaves and eight ropes up to the trolley (z = top)."""
    art = Art(2.0, .44, 260); art.rect(0, 0, 2.0, .44, '#e2a317'); [art.poly([(x, 0), (x + .11, 0), (x + .33, .44), (x + .22, .44)], '#1d2023') for x in (-.30, -.08, .14)]; [art.poly([(2.0 - x, 0), (1.89 - x, 0), (1.67 - x, .44), (1.78 - x, .44)], '#1d2023') for x in (-.30, -.08, .14)]; art.rect(.60, .06, 1.40, .38, '#f3efe2', .02); art.text('40 t', 1.0, .225, .27, '#1d2023', 'BarlowCondensed-700')
    ye = K.paint('gt_sprd', '#e2a317', .22, 91, 0, side='u', age=.35, low=0, grain=.7); fr = K.paint('gt_sprf', '#e2a317', .10, 92, 0, [(art.lin(), 'l', -yc - 1.0, -yc + 1.0, zs + .02, zs + .46)], side='l', age=.10, scr=.2, low=0, wear=.1); lk = K.paint('gt_lock', '#4a5157', .25, 93, 0, side='u', age=.5, low=0); rd = S.flat('gt_lkr', '#e2522a', .5, spec=.6)
    for t in (-.36, .36): b.box(-2.74, 2.74, yc + t - .13, yc + t + .13, zs + .10, zs + .40, ye, '')
    b.bevbox(-1.25, 1.25, yc - .62, yc + .62, zs + .05, zs + .54, ye, .03)
    for s in (-1, 1):
        x0, x1 = sorted((s * 2.74, s * 3.04)); b.bevbox(x0, x1, yc - .98, yc + .98, zs + .012, zs + .46, fr if s < 0 else ye, .02)
        for t in (-1, 1):
            y = yc + t * 1.07; a, c = sorted((s * 2.68, s * 3.06)); b.bevbox(a, c, y - .165, y + .165, zs - .004, zs + .40, lk, .02); b.lathe([(.075, 0), (.075, .10), (0, .10)], rd, 8, s * 2.87, y, zs + .40)      # lock house, its red pin
            a, c = sorted((s * 3.06, s * 3.10)); b.box(a, c, y - .10, y + .10, zs - .30, zs + .28, ye, ''); xa, xb = s * 3.10, s * 3.20; A = [(xa, y - .10, zs - .30), (xa, y + .10, zs - .30), (xb, y + .10, zs - .46), (xb, y - .10, zs - .46)]; [b.quad(*(q if (s > 0) == u else q[::-1]), ye, .5) for q, u in ((A, True), ([(px - s * .03, py, pz) for px, py, pz in A][::-1], True))]      # guide arm with its lip
            for d in (-.045, .045): b.tube([(s * 3.105, y + d, zs + .20), (s * 3.125, y + d, zs + .20)], .018, lk, 6, caps=True)
    b.bevbox(-1.02, 1.02, yc - .52, yc + .52, zs + .54, zs + .92, hz, .03)
    for x in (-.62, .62):
        for y in (yc - .34, yc + .34):
            b.box(x - .10, x + .10, y - .085, y + .085, zs + .90, zs + 1.20, lk, 'u')
            with b.at(x, y, zs + 1.12, rx=90): b.lathe([(0, -.055), (.29, -.055), (.25, -.02), (.25, .02), (.29, .055), (0, .055)], dk, 12)
            for e in (-1, 1): b.tube([(x + e * .27, y, zs + 1.12), (x * 1.8 + e * .20, yc + (y - yc) * 1.7, top)], .024, K.M.black, 4)


def skyglass(name):
    """Pane seen from below: the room behind is dark, in the upper part lies the sky with the soft edge of a cloud, a slanted streak across."""
    def f(q): u, v = q.uv[:, 0], q.uv[:, 1]; t = step(v + .10 * np.sin(u * 4.1 + q.rnd * 6), .38, .86); c = mix(np.repeat(C('#0e1418')[None], q.n, 0), C('#9fbccb'), .10 + .62 * t); w = np.abs((u * .7 + v * .5 + q.rnd * .6) % 1 - .5); return dict(c=mix(c, C('#c9dae2'), .26 * step(w, .13, .10) * (.3 + .7 * t)), h=np.zeros(q.n, np.float32), paint=0.0, rough=.06)
    return Mat(name, f, avg='#3d4d57', rough=.06, spec=.5, coat=1.0)


def pane(b, x, y0, y1, z0, z1, fr, gl, t=.065):
    """Window in a wall that looks to -x: frame, hood against the rain and a middle bar stand out of the wall, the glass (dark inside, sky above) lies between them."""
    ym = (y0 + y1) / 2; [b.box(x - .055, x, a, c, z0 - t, z1 + t, fr, 'r') for a, c in ((y0 - t, y0), (y1, y1 + t))]; [b.box(x - .055, x, y0, y1, a, c, fr, 'rb') for a, c in ((z0 - t, z0), (z1, z1 + t))]; b.box(x - .045, x, ym - .022, ym + .022, z0, z1, fr, 'rtu'); b.box(x - .15, x, y0 - t - .04, y1 + t + .04, z1 + t, z1 + t + .03, fr, 'r')
    for a, c in ((y0, ym - .022), (ym + .022, y1)): b.quad((x - .012, c, z0), (x - .012, a, z0), (x - .012, a, z1), (x - .012, c, z1), gl)


def gantry():
    """Fixed gantry crane across the road: feet on the upper yard (y = 8.9) and, 4.4 m lower, on the right one (y = -4.7); a box hangs above the riders."""
    b = B('gantry', 19); mn = K.paint('gt_main', WHITE, .20, 81, 1.0, side='u', age=.7, low=0, grain=.4, plates=1.9); dk = K.paint('gt_dark', '#3b4247', .7, 82, 0, side='u', age=.8); wh = K.paint('gt_white', '#e6e2d6', .22, 83, 0, side='u', age=.8, low=0, grain=.6); ye = K.M.yellow; gl = K.cabglass(); hz = K.hazard('gt_hz', seed=2, w=.22); con = S.concrete('gt_con', '#a9a498', stain=.9, seed=84); X, yl, yr, zt = 3.5, 8.9, -4.7, 13.6
    for y, z0 in ((yl, 0.0), (yr, -4.4)):
        for sx in (-1, 1):
            x = sx * X; b.bevbox(x - .75, x + .75, y - .75, y + .75, z0 - 2.0, z0 + .85, con, .06, 'b'); b.box(x - .62, x + .62, y - .62, y + .62, z0 + .85, z0 + .95, dk, 'u'); K.taper(b, (x, y, z0 + .95), (sx * 2.55, y, zt), (.50, .50), (.74, .74), mn, up=(0, 1, 0)); b.box(x - .47, x + .47, y - .47, y + .47, z0 + .95, z0 + 1.75, hz, 'u')
            K.bolts(b, [(x + dx, y - .52, z0 + .95) for dx in (-.42, .42)], K.M.steel, .05, .10, 'z')
        k = lambda z: X - (X - 2.55) * (z - z0 - .95) / (zt - z0 - .95); zm = z0 + (4.6 if z0 == 0 else 7.6); beam(b, (-k(zm), y, zm), (k(zm), y, zm), .42, .55, mn, caps=False); beam(b, (-k(zm) + .1, y, zm + .2), (0, y, zt - .3), .26, .30, mn, caps=False); beam(b, (k(zm) - .1, y, zm + .2), (0, y, zt - .3), .26, .30, mn, caps=False); b.box(-3.3, 3.3, y - .45, y + .45, zt, zt + .9, mn)
    y0, y1, zg = -6.6, 11.4, zt + .9; art = Art(18.0, 1.5, 90); art.rect(3.1, .17, 14.9, 1.33, '#1d2226', .05); [art.poly([(x + d, .17), (x + d + .42, .17), (x + d + .92, 1.33), (x + d + .5, 1.33)], '#f0b428') for x in (3.2, 13.0) for d in (0, .78)]; art.text('DİKKAT  ASILI YÜK', 9.0, .75, 1.06, '#fbf7ea', 'BarlowCondensed-800i', spacing=.05, max_width=7.6); gd = K.paint('gt_gird', WHITE, .16, 85, 1.0, [(art.lin(), 'l', -y1, -y0, zg, zg + 1.5)], side='l', age=.08, scr=.2, low=0, grain=.4, plates=1.5, wear=.05)      # a painted board of its own: the letters stay readable on a blue, an orange and a yellow crane
    for sx in (-1, 1): b.box(sx * 2.3 - .34, sx * 2.3 + .34, y0, y1, zg, zg + 1.5, gd if sx < 0 else mn, ''); b.box(sx * 2.3 - .09, sx * 2.3 + .09, y0, y1, zg + 1.5, zg + 1.64, K.M.steel, 'u')
    for y in (y0 + .25, y1 - .25): b.box(-1.96, 1.96, y - .25, y + .25, zg + .25, zg + 1.3, mn); b.box(-2.72, 2.72, y - .27 if y < 0 else y + .25, y - .25 if y < 0 else y + .27, zg, zg + 1.5, hz, '')
    with b.at(-2.66, 0, 0, rot=-90): b.box(-y1, -y0, -.75, 0, zg + 1.42, zg + 1.48, dk); K.rail(b, -y1 + .05, -y0 - .05, -.72, zg + 1.48, ye, 1.0, 1.5, r=.030, toe=False, mid=1)
    # ladder with cage on the left front leg
    la, lb = np.array((-X - .02, yl - .72, 1.2)), np.array((-2.7, yl - .72, zg + 1.6)); s_ = np.array((.24, 0, 0)); [b.tube([la + s_ * g, lb + s_ * g], .030, ye, 4) for g in (-1, 1)]; [b.tube([la + (lb - la) * (i + .5) / 26 - s_, la + (lb - la) * (i + .5) / 26 + s_], .018, ye, 3) for i in range(26)]
    for i in range(3, 12): c = la + (lb - la) * i / 11.6; b.tube([c + s_ * 1.2, c + (.34, -.42, 0), c + (0, -.70, 0), c + (-.34, -.42, 0), c - s_ * 1.2], .018, ye, 3)
    # trolley, driver's cabin, ropes, spreader and the box
    yc, zr = 1.0, zg + 1.64; fr, wg = S.flat('gt_frame', '#a9b0b0', .5, dirt=.35), skyglass('gt_pane'); b.box(-2.7, 2.7, yc - 1.9, yc + 1.9, zr + .34, zr + .62, mn); [b.lathe([(.0, 0), (.30, 0), (.30, .14), (0, .14)], dk, 10) for _ in ()]
    for x in (-2.3, 2.3): [b.box(x - .16, x + .16, yc + d - .34, yc + d + .34, zr, zr + .40, dk, 'u') for d in (-1.4, 1.4)]
    hs = K.clad(K.paint('gt_house', '#e6e2d6', .4, 86, 0, side='u', low=0, age=.9, grain=.4), 'gt_house2', .24, .03, 'y'); b.box(-1.9, 1.5, yc - 1.5, yc + 1.3, zr + .62, zr + 2.5, hs, 'u'); b.box(-2.1, 1.7, yc - 1.7, yc + 1.5, zr + 2.5, zr + 2.62, dk); [pane(b, -1.9, yc + a, yc + a + .92, zr + 1.24, zr + 2.04, fr, wg) for a in (-1.16, .04)]; b.box(.2, .9, yc - .5, yc + .5, zr + 2.62, zr + 3.1, wh, 'u')
    x0, x1, a0, a1, z0, z1 = -1.5, .9, 4.6, 6.4, zg - 2.55, zg - .15; b.box(x0, x1, a0, a1, z0, z0 + .7, wh, ''); b.box(x0 - .1, x1 + .1, a0 - .1, a1 + .1, z1, z1 + .14, mn); b.quad((x0, a1, z0 + .7), (x0, a0, z0 + .7), (x0, a0, z1), (x0, a1, z1), gl); b.quad((x0, a0, z0 + .7), (x1, a0, z0 + .7), (x1, a0, z1), (x0, a0, z1), gl); [b.box(x0 - .03, x0 + .05, a - .05, a + .05, z0 + .7, z1, mn, 'btu') for a in (a0 + .05, (a0 + a1) / 2, a1 - .05)]; b.box(-.2, .2, a1, a1 + .3, z0 + .4, zg, mn, 'bt')
    zb = 9.7; L = K.C20; zs = zb + 2.59; spreader(b, yc, zs, zr + .36, dk, hz)
    k = once('gt_box', lambda: K.Box('gtb', L, 87, 'MARTI', 'marti', 'MRTU 552718 4', '22G1', 1, .10, color='#d9662c')); [untinted(m) for m in (k.side, k.door, k.end, k.p, k.roof, k.cast, k.back, k.under)]
    with b.at(0, yc, zb): K.container(b, k, L); b.quad((-L / 2 + .14, K.HW - .11, .012), (-L / 2 + .14, .11 - K.HW, .012), (-L / 2 + .14, .11 - K.HW, .17), (-L / 2 + .14, K.HW - .11, .17), dk, .5)      # (behind the sill one looked through the box)
    un, cr = K.paint('gt_under', '#3a4145', .16, 94, 0, side='u', age=.5, low=0), K.paint('gt_cross', '#8f8f88', .20, 95, 0, side='u', age=.6, low=0); e = L / 2 - .178; b.quad((-e, yc + 1.2, zb + .002), (e, yc + 1.2, zb + .002), (e, yc - 1.2, zb + .002), (-e, yc - 1.2, zb + .002), un)
    for a, c, za, zc in ((.004 - L / 2, -e, .010, .002), (e, L / 2 - .004, .002, .012)): b.quad((a, yc + 1.058, zb + za), (c, yc + 1.058, zb + zc), (c, yc - 1.058, zb + zc), (a, yc - 1.058, zb + za), un)      # (up to the very edge of the sills: through the slit there one saw the sea)
    [b.box(x - .06, x + .06, yc - 1.11, yc + 1.11, zb - .02, zb + .10, cr, 't') for x in np.arange(-2.7, 2.8, .45)]; [b.box(-e, e, yc + s * 1.16 - .05, yc + s * 1.16 + .05, zb - .04, zb + .10, k.side, 't') for s in (-1, 1)]      # (between the corner blocks: their ends lay in the same plane)
    for y in (-3.4, 3.2, 8.0): b.box(-2.75, -2.45, y - .30, y + .30, zg - .34, zg - .04, dk, ''); b.quad((-2.76, y + .24, zg - .32), (-2.76, y - .24, zg - .32), (-2.76, y - .24, zg - .08), (-2.76, y + .24, zg - .08), K.M.lamp)
    b.lathe([(.12, 0), (.12, .22), (0, .27)], S.flat('l_redlamp', '#d8291f', .3, spec=.9, emit=.4), 8, -2.3, y0 + .3, zg + 1.64)
    with K.own(b, 90):                                                        # the feet from the road side of the right row and from behind the left one; right side and back of the cabin
        b.quad((x1, a0, z0 + .7), (x1, a1, z0 + .7), (x1, a1, z1), (x1, a0, z1), gl); b.quad((x1, a1, z0 + .7), (x0, a1, z0 + .7), (x0, a1, z1), (x1, a1, z1), wh); [b.box(x1 - .05, x1 + .03, a - .05, a + .05, z0 + .7, z1, mn, 'btu') for a in (a0 + .05, (a0 + a1) / 2, a1 - .05)]
        for y, z0 in ((yl, 0.0), (yr, -4.4)):
            for sx in (-1, 1): x = sx * X; b.quad((x + .75, y + .75, z0 - 2.0), (x - .75, y + .75, z0 - 2.0), (x - .75, y + .75, z0 + .79), (x + .75, y + .75, z0 + .79), con, .5); b.quad((x + .75, y + .75, z0 + .79), (x - .75, y + .75, z0 + .79), (x - .69, y + .75, z0 + .85), (x + .69, y + .75, z0 + .85), con, .5)
    b.extras.update(kind='far'); return b


FAR = [yard_a, yard_b, yard_c, apron, sts, ship, bulker, launch]
def far_cams():
    """The far set is seen from above and from the left, 60 m to 1 km away."""
    return np.array([(-d * math.cos(a) + 40, 30 - d * math.sin(a), z) for d in (70, 160, 380) for a in (.0, .3, .6, .95, 1.3) for z in (6, 26, 80)] + [(-240, 130, 60), (-240, 130, 12)], np.float32)


def far_weight(d):
    """Ground less, roofs and sides of the stacks as they are; ships and cranes a little more."""
    z = d.V[d.tri][:, :, 2]; up = d.fn[:, 2] > .9; flat = up & (np.abs(z.mean(1)) < .05); w = np.where(flat, .72, 1.0) * np.array([1, 1, 1, 1, 1.05, 1.0, 1.0, 1.6])[d.part]; ship = (d.part == 5) | (d.part == 6)
    w[ship & (np.abs(d.fn[:, 2]) > .9)] = .55; return np.where((d.part == 6) & (z.max(1) > 9.7) & (np.abs(d.fn[:, 2]) <= .9), 2.2, w)      # decks lie flat before the eye; the bridge of the freighter behind the finish and its cranes twice as fine


# The freighter also lies behind the finish with its bow to the right: places of the rider seen from there (liman.js, port(); the second row: the mirror in the water)
FREIGHTER = np.array([(344, -496, 60), (258, -361, 28), (220, -302, 12), (160, -210, 10), (103, -120, 5), (74, -75, 6)], np.float32); FREIGHTER = np.concatenate([FREIGHTER, FREIGHTER[2:] * (1, 1, -1)])
def also_seen():
    """Faces of the freighter that only these places see stay as well (all other models keep the faces that far_cams sees)."""
    import bake as K_; old = K_.really_seen
    def seen(m, vis, sc, parts, min_vis):
        vis = old(m, vis, sc, parts, min_vis); ids = np.nonzero(m.part == m.names.index('bulker'))[0] if 'bulker' in (getattr(m, 'names', None) or ()) else []
        if len(ids): k = K_.seen_from(m, ids, FREIGHTER + np.asarray(parts[ids[0]], np.float32), sc, reach=400.0)[0]; print('  freighter:', int((k & (vis[ids] <= min_vis)).sum()), 'triangles are only seen from behind the finish'); vis[ids] = np.maximum(vis[ids], np.where(k, min_vis + 1e-3, 0))
        return vis
    K_.really_seen = seen


def gantry_weight(d):
    """The end of the box with its doors and the lifting frame, which every rider looks at, and the board three times and twice as fine as the legs."""
    c = d.V[d.tri].mean(1); n = d.fn[:, 0]; w = np.full(len(c), .80); k = (np.abs(c[:, 0]) < 3.25) & (np.abs(c[:, 1] - 1) < 1.35) & (c[:, 2] > 9.3) & (c[:, 2] < 13.4); w[k] = 1.35; w[k & (n < -.5) & (c[:, 0] < -2.6)] = 2.5; w[(n < -.9) & (c[:, 2] > 14.5) & (c[:, 2] < 16.1)] = 1.55; w[(n < -.5) & (np.abs(c[:, 1] - 1) < 1.6) & (c[:, 0] < -1.8) & (c[:, 0] > -2.2) & (c[:, 2] > 17.2) & (c[:, 2] < 18.5)] = 1.7; return w


def road_cams(): return np.array([(x, y, z) for x in (-60, -36, -20, -10, -4, 0) for y in (-1.6, 1.0, 3.5) for z in (2.6, 4.5, 8.5)], np.float32)


def main():
    a = argparse.ArgumentParser(); a.add_argument('sets', nargs='*'); a.add_argument('--draft', action='store_true'); a.add_argument('--parts', default=os.path.join(ROOT, 'tmp', 'port')); a.add_argument('--only', action='store_true'); a.add_argument('--view'); a.add_argument('--quality', type=int, default=80); a.add_argument('--out', default=os.path.join(ROOT, 'assets/models/kit_port.glb')); q = a.parse_args(); look = Look('liman'); os.makedirs(q.parts, exist_ok=True); done = []
    for name in ('far', 'gantry'):
        f = os.path.join(q.parts, name + ('_draft' if q.draft else '') + '.pickle')
        if q.sets and name not in q.sets:
            if os.path.exists(f): done += pickle.load(open(f, 'rb'))
            continue
        t = time.time(); k = 2 if q.draft else 1; rays = dict(n_sun=4 if q.draft else 8, n_sky=8 if q.draft else 24)
        if name == 'far': also_seen(); ms = [g().mesh() for g in FAR]; print('modelled', {m.name: len(m.tri) for m in ms}, flush=True); r = bake_many(ms, look, 2048 // k, 2048 // k, gap=900.0, cams=far_cams(), weight=far_weight, low=1.0, near=2.5, eye=np.array([(-200, -90, 50), (-120, -60, 20)], np.float32), gloss=3, **rays)
        else: m = gantry().mesh(); print('modelled', len(m.tri), flush=True); r = [bake(m, look, 1536 // k, 1024 // k, cams=road_cams(), weight=gantry_weight, rounded=True, low=1.0, eye=np.array([(-24, -2, 3.8), (-14, 0, 3.8)], np.float32), **rays)]
        r = K.slim(r); pickle.dump(r, open(f, 'wb'), 4); done += r; print(name, {m.name: len(m.tri) for m in r}, round(time.time() - t), 's', flush=True)
        if q.view:
            os.makedirs(q.view, exist_ok=True); from PIL import Image; Image.fromarray((np.clip(r[0].rgba[..., :3], 0, 1) * 255).astype(np.uint8)).save(os.path.join(q.view, name + '_picture.png'))
            if name == 'far':
                for i, m in enumerate(r): lo, hi = m.box; c = (np.array(lo) + hi) / 2; s = float(np.max(np.array(hi) - lo)); show([m], os.path.join(q.view, m.name + '.png'), eye=tuple(c + np.array((-1.0, -.62, .45)) * s), at=tuple(c), fov=42, size=(900, 620), aa=2)
            else: show(r, os.path.join(q.view, 'gantry.png'), eye=(-26, 0, 3.6), at=(0, 1.0, 6.5), fov=50, size=(560, 1000)); show(r, os.path.join(q.view, 'gantry2.png'), eye=(-12, -.5, 3.6), at=(0, 1.2, 10), fov=60, size=(560, 1000))
    if not q.only:
        for m in done: m.extras = {k: v for k, v in m.extras.items() if k not in ('w', 'h', 'd', 'x0', 'px')}
        save_kit(q.out, done, q.quality)


if __name__ == '__main__': main()
