"""Parts of old Istanbul town houses (Balat, Galata): sash windows, bays (cumba), doors, shop fronts, cornices, tiled roofs, and
all the things people hang on them. Local axes as in shape.py: x along the front, street side y < 0, z up."""
import math
import numpy as np
from shape import B, arch_pts, scallop
import surf as S


class Kit:
    """The materials of one house. boards: width of timber cladding (0 = plastered). Walls are the paint that the game may re-colour."""
    def __init__(k, seed, wall='#f0ebe1', trim='#f7f3ea', age=0.45, wood='#7a4a30', under='brick', boards=0.0, lit=0.0, stone=('#b5ab98', '#9c9384', '#c8bda8', '#8a8377'), tiles='#b5613f'):
        n = f'h{seed}_'; k.seed = seed; k.wall = S.plaster(n + 'wall', wall, age, under, seed) if not boards else S.paintwood(n + 'wall', wall, 'u', boards, age * 0.8, seed, lap=True)
        k.plain = S.plaster(n + 'plain', wall, age, under, seed + 3); k.trim = S.paintwood(n + 'trim', trim, 'u', 0, 0.20 + age * 0.3, seed, tint=0.0); k.stone = S.stone(n + 'stone', 'ashlar', stone, size=0.52, course=0.27, seed=seed, moss=0.15, dirt=0.5); k.rubble = S.stone(n + 'rubble', 'rubble', stone, size=0.30, seed=seed, moss=0.4, dirt=0.6); k.step = S.stone(n + 'step', 'smooth', ('#a79c88', '#c0b59f'), seed=seed, moss=0.2, dirt=0.5)
        k.door = S.paintwood(n + 'door', wood, 'v', 0, 0.22, seed + 1, tint=0.0); k.sash = S.paintwood(n + 'sash', trim, 'v', 0, 0.35, seed + 2, tint=0.0); k.glass = S.glass(n + 'glass', lit=lit, seed=seed); k.iron = S.metal('iron', '#2d2f31', 0.22, 0, gloss=0.5); k.zinc = S.metal('zinc', '#9aa0a3', 0.2, 1, gloss=0.45, bare=True)
        k.tiles = S.rooftiles(n + 'tiles', tiles, seed=seed); k.ridge = S.flat('ridge', '#b0583a', 0.85); k.soffit = S.wood(n + 'soffit', '#8d6c4c', 'u', 0.12, seed=seed); k.white = S.flat('white', '#e9e7e2', 0.5); k.grey = S.flat('grey', '#8b8e90', 0.5); k.dark = S.flat('dark', '#26272a', 0.65); k.terra = S.flat('terra', '#b4623f', 0.85, vary=0.12); k.brass = S.flat('brass', '#c79a45', 0.35, spec=0.9)
        k.leafs = [S.leaf('leaf_a', '#4f7a34', '#86aa48', 1), S.leaf('leaf_b', '#3f6b3a', '#7a9f54', 2)]; k.flowers = [S.flat('fl_red', '#d3322d', 0.6, dirt=0), S.flat('fl_pink', '#e8638c', 0.6, dirt=0), S.flat('fl_yel', '#f0b92e', 0.6, dirt=0), S.flat('fl_whi', '#f7f4ee', 0.6, dirt=0)]


# ---------------------------------------------------------------------------------------------------- windows and doors
def pane(b, x0, x1, z0, z1, y, k, sash=0.045, rows=2, cols=1, rnd=None):
    """Timber sash with glazing bars; the glass lies at y + 0.03."""
    s = sash; t = 0.05; b.box(x0, x0 + s, y, y + t, z0, z1, k.sash, 'b'); b.box(x1 - s, x1, y, y + t, z0, z1, k.sash, 'b'); b.box(x0 + s, x1 - s, y, y + t, z1 - s, z1, k.sash, 'blr'); b.box(x0 + s, x1 - s, y, y + t, z0, z0 + s * 1.3, k.sash, 'blr'); b.quad((x0 + s, y + 0.03, z0 + s), (x1 - s, y + 0.03, z0 + s), (x1 - s, y + 0.03, z1 - s), (x0 + s, y + 0.03, z1 - s), k.glass, rnd)
    for i in range(1, rows): z = z0 + (z1 - z0) * (i / rows if rows != 2 else 0.60); b.box(x0 + s, x1 - s, y + 0.004, y + t, z - 0.02, z + 0.02, k.sash, 'blr')
    for i in range(1, cols): x = x0 + (x1 - x0) * i / cols; b.box(x - 0.016, x + 0.016, y + 0.008, y + t, z0 + s, z1 - s, k.sash, 'btu')


def sash_window(b, x, z, w, h, y, k, depth=0.16, arch=0.0, frame=0.11, hood='flat', sill=True, shutters=None, open_=0.0, grille=False, flowers=False, cols=2, rows=2):
    """Everything around and in an opening whose lower left corner is (x, z). Returns the hole for B.wall()."""
    x1, z1 = x + w, z + h; e = y + depth * 0.62; pane(b, x, x1, z, z1 - arch, e, k, rows=rows, cols=cols)
    if arch: p = arch_pts(x, x1, z1 - arch, arch); b.face([(q[0], e + 0.03, q[1]) for q in p], k.glass, [((q[0] - x) / w, 0.8 + 0.2 * (q[1] - z1 + arch) / arch) for q in p], flip=True)
    f = frame; o = 0.035
    if f:
        b.bevbox(x - f, x, y - o, y + 0.02, z, z1 - arch, k.trim, 0.012, 'bu'); b.bevbox(x1, x1 + f, y - o, y + 0.02, z, z1 - arch, k.trim, 0.012, 'bu')
        if arch:
            a = arch_pts(x, x1, z1 - arch, arch); c = arch_pts(x - f, x1 + f, z1 - arch, arch + f)
            for i in range(len(a) - 1): A0, A1, C0, C1 = a[i], a[i + 1], c[i], c[i + 1]; b.quad((A0[0], y - o, A0[1]), (A1[0], y - o, A1[1]), (C1[0], y - o, C1[1]), (C0[0], y - o, C0[1]), k.trim); b.quad((C0[0], y - o, C0[1]), (C1[0], y - o, C1[1]), (C1[0], y + .02, C1[1]), (C0[0], y + .02, C0[1]), k.trim)
            m = (x + x1) / 2; b.prism([(m - 0.07, z1 - 0.02), (m + 0.07, z1 - 0.02), (m + 0.10, z1 + f + 0.06), (m - 0.10, z1 + f + 0.06)], y - 0.075, y, k.trim)
        else: b.box(x - f, x1 + f, y - o, y + 0.02, z1, z1 + f, k.trim, 'b')
    if hood == 'cornice': b.cornice(x - f, x1 + f, y, z1 + f, [(0.03, 0), (0.05, 0.03), (0.05, 0.05), (0.13, 0.09), (0.14, 0.13), (0, 0.16)], k.trim)
    elif hood == 'pediment': b.cornice(x - f, x1 + f, y, z1 + f, [(0.03, 0), (0.05, 0.03), (0.12, 0.07), (0.13, 0.10), (0, 0.11)], k.trim); m = (x + x1) / 2; b.prism([(x - f - 0.12, z1 + f + 0.10), (x1 + f + 0.12, z1 + f + 0.10), (m, z1 + f + 0.36)], y - 0.10, y, k.trim)
    if sill: b.bevbox(x - f - 0.04, x1 + f + 0.04, y - 0.10, y + 0.03, z - 0.075, z, k.trim, 0.012, 'b')
    if shutters:
        for sd in (-1, 1):
            a = 8 + 12 * b.r.random() + 60 * open_; hx = x - 0.01 if sd < 0 else x1 + 0.01
            with b.at(x=hx, y=y - 0.045, rot=(180 + a) if sd < 0 else -a): shutter(b, 0, w / 2, z, z1 - arch, shutters, inward=sd < 0)
    if grille:
        n = max(3, int(w / 0.13))
        for i in range(n + 1): gx = x + 0.03 + (w - 0.06) * i / n; b.tube([(gx, y - 0.05, z + 0.03), (gx, y - 0.05, z1 - 0.04)], 0.008, k.iron, 4)
        for gz in (z + 0.10, (z + z1) / 2, z1 - 0.12): b.box(x + 0.01, x1 - 0.01, y - 0.06, y - 0.045, gz, gz + 0.03, k.iron)
    if flowers: flower_box(b, x + 0.04, x1 - 0.04, y - 0.12, z + 0.0, k)
    return (x, x1, z, z1, arch)


def shutter(b, x0, x1, z0, z1, m, inward=False):
    b.box(x0, x1, -0.018, 0.018, z0, z1, m); n = max(4, int((z1 - z0) / 0.085)); f = -0.018 if not inward else 0.018; o = -1 if not inward else 1
    for part in ((z0 + 0.06, (z0 + z1) / 2 - 0.03), ((z0 + z1) / 2 + 0.03, z1 - 0.06)):
        c = int(n / 2)
        for i in range(c): a = part[0] + (part[1] - part[0]) * i / c; d = (part[1] - part[0]) / c; q = [(x0 + 0.05, f + o * 0.002, a), (x1 - 0.05, f + o * 0.002, a), (x1 - 0.05, f + o * 0.022, a + d * 0.35), (x0 + 0.05, f + o * 0.022, a + d * 0.35)]; t = [(x0 + 0.05, f + o * 0.022, a + d * 0.35), (x1 - 0.05, f + o * 0.022, a + d * 0.35), (x1 - 0.05, f + o * 0.002, a + d), (x0 + 0.05, f + o * 0.002, a + d)]; b.quad(*(t if o < 0 else t[::-1]), m); b.quad(*(q if o < 0 else q[::-1]), m)


def door(b, x, z, w, h, y, k, arch=0.0, leaves=2, steps=2, lamp=True, depth=0.22, col=None):
    x1, z1 = x + w, z + h; e = y + depth * 0.7; m = col or k.door; f = 0.13; fan = 0.42 if h > 2.3 else 0.0; zt = z1 - max(arch, 0) - (fan if not arch else 0)
    b.box(x - f, x, y - 0.05, y + 0.02, z, z1 - arch, k.trim, 'b'); b.box(x1, x1 + f, y - 0.05, y + 0.02, z, z1 - arch, k.trim, 'b')
    if arch:
        a = arch_pts(x, x1, z1 - arch, arch); c = arch_pts(x - f, x1 + f, z1 - arch, arch + f)
        for i in range(len(a) - 1): b.quad((a[i][0], y - .05, a[i][1]), (a[i + 1][0], y - .05, a[i + 1][1]), (c[i + 1][0], y - .05, c[i + 1][1]), (c[i][0], y - .05, c[i][1]), k.trim); b.quad((c[i][0], y - .05, c[i][1]), (c[i + 1][0], y - .05, c[i + 1][1]), (c[i + 1][0], y + .02, c[i + 1][1]), (c[i][0], y + .02, c[i][1]), k.trim)
        b.face([(q[0], e + 0.02, q[1]) for q in a], k.glass, [((q[0] - x) / w, 0.5) for q in a], flip=True); mx = (x + x1) / 2
        for t in (0.25, 0.5, 0.75): q = a[int(round(t * (len(a) - 1)))]; b.tube([(mx, e, z1 - arch + 0.02), (q[0], e, q[1])], 0.012, k.sash, 4)
    else: b.box(x - f, x1 + f, y - 0.05, y + 0.02, z1, z1 + f, k.trim, 'b'); b.cornice(x - f, x1 + f, y, z1 + f, [(0.05, 0), (0.07, 0.03), (0.16, 0.08), (0.17, 0.12), (0, 0.16)], k.trim)
    if fan and not arch: b.quad((x, e + 0.03, zt + 0.06), (x1, e + 0.03, zt + 0.06), (x1, e + 0.03, z1), (x, e + 0.03, z1), k.glass); [b.box(x + w * i / 4 - 0.014, x + w * i / 4 + 0.014, e, e + 0.04, zt + 0.06, z1, k.sash, 'b') for i in range(1, 4)]
    b.box(x, x1, e - 0.02, e + 0.05, zt, zt + 0.06, k.sash, 'b')
    for i in range(leaves):
        a, c = x + w * i / leaves, x + w * (i + 1) / leaves; b.box(a + 0.006, c - 0.006, e, e + 0.05, z, zt, m, 'b'); lw = c - a
        for p0, p1 in ((0.10, 0.42), (0.47, 0.60), (0.65, 0.95)): za, zc = z + (zt - z) * p0, z + (zt - z) * p1; panel(b, a + lw * 0.17, c - lw * 0.17, za, zc, e, m)
        hx = c - 0.09 if i == 0 and leaves > 1 else a + 0.09; b.lathe([(0, 0), (0.028, 0.0), (0.034, 0.02), (0.022, 0.045), (0, 0.05)], k.brass, 8, hx, e - 0.045, z + 1.05)
    for i in range(steps): d = 0.30 * (steps - i); b.bevbox(x - f - 0.08, x1 + f + 0.08, y - d, y + 0.03, z - 0.16 * (steps - i), z - 0.16 * (steps - i - 1), k.step, 0.015, "b")
    if lamp: wall_lamp(b, x1 + f + 0.28, y, z + min(h, 2.4) - 0.15, k)
    return (x, x1, z, z1, arch)


def panel(b, x0, x1, z0, z1, y, m, t=0.028, d=0.012):
    """Raised frame around a sunk field."""
    a = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]; c = [(x0 + t, z0 + t), (x1 - t, z0 + t), (x1 - t, z1 - t), (x0 + t, z1 - t)]
    for i in range(4): j = (i + 1) % 4; b.quad((a[i][0], y - 0.001, a[i][1]), (a[j][0], y - 0.001, a[j][1]), (c[j][0], y - d, c[j][1]), (c[i][0], y - d, c[i][1]), m)
    b.quad(*[(p[0], y - d, p[1]) for p in c], m)


# ---------------------------------------------------------------------------------------------------- roofs, gutters, chimneys
def eave_tiles(b, x0, x1, y, z, k, pitch=0.205, slope=20, length=0.22):
    """Round ends of the tile rows along the eave: makes the silhouette of the roof."""
    n = max(1, int(round((x1 - x0) / pitch))); p = (x1 - x0) / n; s = math.tan(math.radians(slope))
    for i in range(n):
        c = x0 + (i + 0.5) * p; r = p * 0.46; pts = [(c - r * math.cos(math.pi * t / 5), z + r * math.sin(math.pi * t / 5) * 0.85) for t in range(6)]
        b.face([(q[0], y, q[1]) for q in pts], k.dark, flip=True)
        for t in range(5): b.quad((pts[t][0], y - 0.015, pts[t][1]), (pts[t + 1][0], y - 0.015, pts[t + 1][1]), (pts[t + 1][0], y + length, pts[t + 1][1] + length * s), (pts[t][0], y + length, pts[t][1] + length * s), k.ridge)


def gable_roof(b, x0, x1, y0, y1, z, k, slope=20, over=0.38, side=0.18, soffit=True, chimney=None):
    """Ridge parallel to the street."""
    s = math.tan(math.radians(slope)); ym = (y0 + y1) / 2; a, c = y0 - over, y1 + over; h = (ym - a) * s; xa, xb = x0 - side, x1 + side; ze = z - over * s * 0.0
    b.quad((xa, a, ze), (xb, a, ze), (xb, ym, ze + h), (xa, ym, ze + h), k.tiles); b.quad((xb, c, ze), (xa, c, ze), (xa, ym, ze + h), (xb, ym, ze + h), k.tiles); eave_tiles(b, xa, xb, a - 0.03, ze - 0.02, k, slope=slope)
    b.quad((xa, a, ze - 0.12), (xb, a, ze - 0.12), (xb, a, ze), (xa, a, ze), k.trim)
    if soffit: b.quad((xa, y0 + 0.05, ze - 0.12), (xb, y0 + 0.05, ze - 0.12), (xb, a, ze - 0.12), (xa, a, ze - 0.12), k.soffit)
    for x, w, f in ((xb, x1, False), (xa, x0, True)):                          # barge boards, their undersides, and the plastered gable behind
        for (ya, za), (yb, zb) in (((a, ze), (ym, ze + h)), ((ym, ze + h), (c, ze))): b.face([(x, ya, za - 0.17), (x, yb, zb - 0.17), (x, yb, zb), (x, ya, za)], k.trim, flip=f); b.face([(w, ya, za - 0.17), (w, yb, zb - 0.17), (x, yb, zb - 0.17), (x, ya, za - 0.17)], k.soffit, flip=f)
    for x, f in ((x1, False), (x0, True)): b.face([(x, y0, z - 0.3), (x, y1, z - 0.3), (x, y1, z), (x, ym, z + h - 0.06), (x, y0, z)], k.plain, flip=f)
    b.tube([(xa - 0.01, ym, ze + h), (xb + 0.01, ym, ze + h)], 0.085, k.ridge, 8, caps=True)
    if chimney: chim(b, chimney[0], ym + chimney[1], ze + h - 0.4, k)
    return ze + h


def hip_roof(b, x0, x1, y0, y1, z, k, slope=19, over=0.42, chimney=None):
    s = math.tan(math.radians(slope)); xa, xb, a, c = x0 - over, x1 + over, y0 - over, y1 + over; r = min(xb - xa, c - a) / 2; h = r * s; ym = (a + c) / 2; m0, m1 = xa + r, xb - r
    if m1 < m0: m0 = m1 = (xa + xb) / 2
    b.quad((xa, a, z), (xb, a, z), (m1, ym, z + h), (m0, ym, z + h), k.tiles); b.quad((xb, c, z), (xa, c, z), (m0, ym, z + h), (m1, ym, z + h), k.tiles); b.face([(xb, a, z), (xb, c, z), (m1, ym, z + h)], k.tiles); b.face([(xa, c, z), (xa, a, z), (m0, ym, z + h)], k.tiles); eave_tiles(b, xa, xb, a - 0.03, z - 0.02, k, slope=slope)
    with b.at(x=xb, y=a, rot=90): eave_tiles(b, 0, c - a, -0.03, z - 0.02, k, slope=slope)
    b.quad((xa, a, z - 0.12), (xb, a, z - 0.12), (xb, a, z), (xa, a, z), k.trim); b.quad((xb, a, z - 0.12), (xb, c, z - 0.12), (xb, c, z), (xb, a, z), k.trim); b.quad((xa, c, z - 0.12), (xb, c, z - 0.12), (xb, a, z - 0.12), (xa, a, z - 0.12), k.soffit)
    for p, q in (((xa, a, z + .02), (m0, ym, z + h)), ((xb, a, z + .02), (m1, ym, z + h)), ((m0, ym, z + h), (m1, ym, z + h))): b.tube([p, q], 0.075, k.ridge, 6)
    if chimney: chim(b, chimney[0], ym + chimney[1], z + h * 0.45, k)
    return z + h


def chim(b, x, y, z, k, w=0.5, h=1.25):
    b.box(x - w / 2, x + w / 2, y - 0.22, y + 0.22, z, z + h, k.plain, 'u'); b.cornice(x - w / 2, x + w / 2, y - 0.22, z + h - 0.12, [(0, 0), (0.05, 0.03), (0.05, 0.10), (0, 0.12)], k.trim)
    for i in (-0.12, 0.12): b.lathe([(0.075, 0), (0.07, 0.28), (0.09, 0.30), (0.09, 0.34)], k.terra, 8, x + i, y, z + h)


def gutter(b, x0, x1, y, z, k, down=None, zb=0.0):
    b.tube([(x0, y, z), (x1, y, z)], 0.055, k.zinc, 6, caps=True)
    if down is not None: b.tube([(down, y, z), (down, y + 0.12, z - 0.22), (down, y + 0.34, z - 0.42), (down, y + 0.34, zb + 0.35), (down, y + 0.22, zb + 0.15)], 0.042, k.zinc, 6)


# ---------------------------------------------------------------------------------------------------- bays and balconies
BAYTOP = None                  # another roof for bays: f(b, eave, wall, k), both lines from left to right (kit_galata: seamed zinc for the night)
def _baytop(b, lo, hi, k): b.quad(lo[0], lo[1], hi[1], hi[0], k.zinc)


def cumba(b, x0, x1, z0, z1, k, out=0.7, floors=1, wins=3, y=0.0, wall=None, hood='cornice', roof=True, arch=0.0, brackets=True, flowers=False, side=True, shut=None, left=False):
    """Closed bay window that hangs over the street, the signature of Istanbul's old houses."""
    m = wall or k.wall; f = y - out; H = (z1 - z0) / floors; w = (x1 - x0); ww = min(0.86, (w - 0.35) / wins - 0.22); gap = (w - wins * ww) / (wins + 1); holes = []; sh = []
    for i in range(floors):
        zb = z0 + i * H + 0.72; h = min(1.72, H - 1.12)
        for j in range(wins): xw = x0 + gap + j * (ww + gap); holes.append(sash_window(b, xw, zb, ww, h, f, k, 0.12, arch, 0.08, hood, sill=True, flowers=flowers and b.r.random() < 0.6, shutters=shut))
        if side: sh.append((0.18, out - 0.14, zb, zb + h, 0))
        if i: b.cornice(x0, x1, f, z0 + i * H, [(0.0, 0), (0.05, 0.03), (0.06, 0.09), (0, 0.13)], k.trim)
    b.wall(x0, x1, z0, z1, f, holes, m, 0.12, k.trim)
    with b.at(x=x1, y=f, rot=90):
        for h in sh: sash_window(b, h[0], h[2], h[1] - h[0], h[3] - h[2], 0, k, 0.10, 0, 0.05, 'none', cols=1)
        b.wall(0, out + 0.02, z0, z1, 0, sh, m, 0.10, k.trim)
    with b.at(x=x0, y=y, rot=-90):                                              # left: the side the rider comes towards gets narrow windows, too, a moulding between the storeys and a post at its corner
        hl = [sash_window(b, 0.15, h[2], out - 0.33, h[3] - h[2], 0, k, 0.10, 0, 0.055, 'cornice', cols=1) for h in sh] if left else []; b.wall(-0.02, out, z0, z1, 0, hl, m, 0.10, k.trim)
        if left: b.box(out - 0.11, out, -0.022, 0, z0 + 0.12, z1, k.trim, 'btu'); [b.cornice(0, out, 0, z0 + i * H, [(0.0, 0), (0.05, 0.03), (0.06, 0.09), (0, 0.13)], k.trim) for i in range(1, floors)]; b.cornice(0, out, 0, z0 - 0.02, [(0.0, -0.10), (0.05, -0.06), (0.05, 0.02), (0.0, 0.10)], k.trim)
    b.cornice(x0, x1, f, z0 - 0.02, [(0.0, -0.10), (0.05, -0.06), (0.05, 0.02), (0.0, 0.10)], k.trim); b.quad((x0, y, z0 - 0.02), (x1, y, z0 - 0.02), (x1, f, z0 - 0.02), (x0, f, z0 - 0.02), k.soffit)
    for x, d in ((x0, 1), (x1, -1)): b.box(min(x, x + d * 0.13), max(x, x + d * 0.13), f - 0.025, f + 0.01, z0 + 0.12, z1, k.trim, 'btu')
    if brackets:
        n = 2 if w < 2.6 else 3
        for i in range(n): bx = x0 + 0.16 + (w - 0.32) * i / (n - 1); bracket(b, bx, y, z0 - 0.06, out * 0.86, k)
    if roof: b.cornice(x0, x1, f, z1, [(0, 0), (0.06, 0.04), (0.06, 0.08), (0.17, 0.14), (0.19, 0.20), (0.19, 0.24)], k.trim); (BAYTOP or _baytop)(b, [(x0 - 0.19, f - 0.19, z1 + 0.24), (x1 + 0.19, f - 0.19, z1 + 0.24)], [(x0 - 0.10, y, z1 + 0.42), (x1 + 0.10, y, z1 + 0.42)], k)
    return z1


def bracket(b, x, y, z, out, k, w=0.11, h=0.72):
    """Curved timber strut under a bay."""
    n = 7; o = [(y - out * math.sin(math.pi / 2 * t / n), z - h * (1 - t / n) ** 1.7) for t in range(n + 1)]; i = [(y - out * 0.72 * math.sin(math.pi / 2 * t / n), z - 0.10 - (h - 0.05) * (1 - t / n) ** 1.5 * 0.85) for t in range(n + 1)]
    for t in range(n):
        for sx, fl in ((x - w / 2, False), (x + w / 2, True)): b.face([(sx, *o[t]), (sx, *o[t + 1]), (sx, *i[t + 1]), (sx, *i[t])], k.trim, flip=fl)          # (its sides looked inwards)
        b.quad((x - w / 2, *o[t]), (x + w / 2, *o[t]), (x + w / 2, *o[t + 1]), (x - w / 2, *o[t + 1]), k.trim)


def balcony(b, x0, x1, z, y, k, out=0.8, rail=0.95, style='iron', things=True):
    f = y - out; b.bevbox(x0 - 0.04, x1 + 0.04, f - 0.04, y, z - 0.14, z, k.stone, 0.02, 'b'); n = max(4, int((x1 - x0) / 0.11))
    for bx in (x0 + 0.12, x1 - 0.12): bracket(b, bx, y, z - 0.14, out * 0.8, k, 0.10, 0.42)
    for p, q in (((x0, f), (x1, f)), ((x1, f), (x1, y)), ((x0, y), (x0, f))):
        L = math.hypot(q[0] - p[0], q[1] - p[1]); m = max(2, int(L / 0.115))
        for i in range(m + 1): t = i / m; px, py = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t; b.tube([(px, py, z), (px, py, z + 0.42), (px, py - (0.05 if style == 'belly' else 0), z + 0.6), (px, py, z + rail)] if style == 'belly' else [(px, py, z), (px, py, z + rail)], 0.009, k.iron, 4)
        for zz, r in ((z + rail, 0.02), (z + 0.08, 0.012), (z + rail - 0.13, 0.010)): b.tube([(*p, zz), (*q, zz)], r, k.iron, 5)
    if things: pot_plant(b, x0 + 0.25, f + 0.2, z, k, 0.8); pot_plant(b, x1 - 0.25, f + 0.22, z, k, 1.0)


# ---------------------------------------------------------------------------------------------------- shops
def shop(b, x0, x1, z0, h, y, k, sign=None, awning=None, stripes=9, door_side=1, depth=0.5, goods=None):
    """Timber shop front with sign board and awning. Returns the hole for the wall."""
    x1h, z1 = x1, z0 + h; e = y + 0.10; w = x1 - x0; dw = 0.95; dx = x1 - dw - 0.1 if door_side > 0 else x0 + 0.1; wx0, wx1 = (x0 + 0.1, dx - 0.12) if door_side > 0 else (dx + dw + 0.12, x1 - 0.1); zs = z0 + 0.55; zt = z1 - 0.55
    for px in (x0, x1 - 0.12): b.bevbox(px, px + 0.12, y - 0.06, y + 0.12, z0, z1 - 0.4, k.door, 0.012, 'b')
    b.box(wx0, wx1, e, e + 0.06, z0 + 0.06, zs, k.door, 'b'); n = max(2, int((wx1 - wx0) / 0.7))
    for i in range(n): a = wx0 + (wx1 - wx0) * i / n; c = wx0 + (wx1 - wx0) * (i + 1) / n; panel(b, a + 0.06, c - 0.06, z0 + 0.14, zs - 0.08, e, k.door); pane(b, a, c, zs, zt, e, k, 0.05, 1, 1); pane(b, a, c, zt + 0.02, z1 - 0.42, e, k, 0.04, 1, 2)
    b.box(dx - 0.1, dx, e - 0.02, e + 0.1, z0, z1 - 0.42, k.door, 'b'); pane(b, dx, dx + dw, z0 + 0.65, z0 + 2.1, e + 0.10, k, 0.09, 1, 1); b.box(dx, dx + dw, e + 0.10, e + 0.15, z0 + 0.02, z0 + 0.65, k.door, 'b'); panel(b, dx + 0.1, dx + dw - 0.1, z0 + 0.12, z0 + 0.56, e + 0.10, k.door); pane(b, dx, dx + dw, z0 + 2.12, z1 - 0.42, e, k, 0.04, 1, 1)
    b.box(x0, x1, y - 0.10, y + 0.05, z1 - 0.42, z1, k.door, 'b'); b.cornice(x0, x1, y - 0.10, z1, [(0, 0), (0.04, 0.03), (0.10, 0.07), (0.11, 0.11), (0, 0.13)], k.door)
    if sign: b.quad((x0 + 0.12, y - 0.115, z1 - 0.37), (x1 - 0.12, y - 0.115, z1 - 0.37), (x1 - 0.12, y - 0.115, z1 - 0.05), (x0 + 0.12, y - 0.115, z1 - 0.05), sign)
    if awning: awn(b, x0 - 0.05, x1 + 0.05, y - 0.11, z1 - 0.45, awning, k, stripes=stripes)
    return (x0, x1h, z0, z1, 0)


def awn(b, x0, x1, y, z, m, k, out=1.15, drop=0.5, valance=0.2, stripes=9):
    n = 8; w = x1 - x0; sag = lambda t: drop * t + 0.06 * math.sin(math.pi * t)
    for i in range(n): t0, t1 = i / n, (i + 1) / n; b.face([(x0, y - out * t1, z - sag(t1)), (x1, y - out * t1, z - sag(t1)), (x1, y - out * t0, z - sag(t0)), (x0, y - out * t0, z - sag(t0))], m, [(0, t1), (1, t1), (1, t0), (0, t0)])
    zz = z - sag(1); p = scallop(x0, x1, zz - valance, stripes, 0.06); f = y - out
    for i in range(len(p) - 1): b.face([(p[i][0], f - 0.004, p[i][1]), (p[i + 1][0], f - 0.004, p[i + 1][1]), (p[i + 1][0], f - 0.004, zz), (p[i][0], f - 0.004, zz)], m, [((p[i][0] - x0) / w, 0), ((p[i + 1][0] - x0) / w, 0), ((p[i + 1][0] - x0) / w, 1), ((p[i][0] - x0) / w, 1)])
    for x, fl in ((x0, True), (x1, False)): b.face([(x, f, zz - valance * .7), (x, y, z - 0.25), (x, y, z), (x, f, zz)], m, [(0.02, 0)] * 4, flip=fl)
    for x in (x0 + 0.08, x1 - 0.08): b.tube([(x, y, z - 0.55), (x, f + 0.05, zz - 0.02)], 0.014, k.iron, 5)


# ---------------------------------------------------------------------------------------------------- what people put up
def wall_lamp(b, x, y, z, k):
    b.tube([(x, y, z), (x, y - 0.16, z + 0.10), (x, y - 0.30, z + 0.08), (x, y - 0.32, z)], 0.014, k.iron, 5); b.lathe([(0.02, -0.30), (0.055, -0.27), (0.095, -0.05), (0.12, -0.03), (0.03, 0.04), (0, 0.06)], k.white, 6, x, y - 0.32, z); b.lathe([(0.125, -0.03), (0.13, 0.0), (0.03, 0.06), (0, 0.10)], k.iron, 6, x, y - 0.32, z)


def pot_plant(b, x, y, z, k, s=1.0, flower=None):
    b.lathe([(0.0, 0.0), (0.085 * s, 0.0), (0.12 * s, 0.19 * s), (0.135 * s, 0.19 * s), (0.135 * s, 0.23 * s), (0.11 * s, 0.23 * s), (0.10 * s, 0.20 * s), (0, 0.20 * s)], k.terra, 9, x, y, z); foliage(b, x, y, z + 0.34 * s, 0.24 * s, k, int(26 * s) + 6, flower)


def foliage(b, x, y, z, r, k, n=30, flower=None, squash=0.85, size=1.0):
    """A loose ball of leaf cards (closed quads, so they also cast proper shade in the bake)."""
    m = k.leafs[int(b.r.integers(len(k.leafs)))]
    for i in range(int(n * 1.5)):
        d = b.r.normal(size=3); d /= np.linalg.norm(d) + 1e-9; q = r * (0.45 + 0.55 * b.r.random()); c = np.array([x + d[0] * q, y + d[1] * q, z + d[2] * q * squash]); u = np.cross(d, b.r.normal(size=3)); u /= np.linalg.norm(u) + 1e-9; w = np.cross(d, u) * 0.6 + d * 0.5; L = (0.055 + 0.05 * b.r.random()) * (r / 0.24) ** 0.5 * size; nn = np.cross(u, w); fl = nn @ np.array([0.1, -1.0, 0.35]) < 0       # always turned to the camera
        b.face([c - w * L, c + u * L * 0.5, c + w * L, c - u * L * 0.5], m, [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)], flip=fl)
    for i in range(int(n * 0.35) if flower is not None else 0):
        d = b.r.normal(size=3); d[1] = -abs(d[1]); d /= np.linalg.norm(d); c = np.array([x, y, z]) + d * r * np.array([1, 1, squash]) * 1.02; s = 0.03 * size; b.face([c + np.array(o) * s for o in ((-1, -.2, -1), (1, -.2, -1), (1, .2, 1), (-1, .2, 1))], k.flowers[flower])


def flower_box(b, x0, x1, y, z, k, kind=None):
    kind = int(b.r.integers(len(k.flowers))) if kind is None else kind; b.bevbox(x0, x1, y - 0.09, y + 0.09, z, z + 0.16, k.terra, 0.012); n = max(2, int((x1 - x0) / 0.2))
    for i in range(n): foliage(b, x0 + (x1 - x0) * (i + 0.5) / n, y - 0.02, z + 0.24, 0.14, k, 14, kind)


def ac_unit(b, x, y, z, k):
    b.bevbox(x, x + 0.82, y - 0.36, y - 0.06, z, z + 0.56, k.white, 0.015)
    with b.at(x=x + 0.30, y=y - 0.365, z=z + 0.28, rx=90): b.lathe([(0.235, -0.004), (0.235, 0.012), (0.205, 0.012), (0.205, 0.0), (0, 0.0)], k.dark, 16); [b.lathe([(r - 0.006, 0.014), (r, 0.018), (r + 0.006, 0.014)], k.white, 16) for r in (0.05, 0.10, 0.15, 0.20)]
    for q in (0.12, 0.70): b.box(x + q, x + q + 0.04, y - 0.34, y, z - 0.05, z, k.iron)
    b.tube([(x + 0.82, y - 0.12, z + 0.1), (x + 0.95, y - 0.10, z + 0.05), (x + 0.95, y - 0.03, z - 1.2)], 0.018, k.white, 5)


def dish(b, x, y, z, k, r=0.36, az=-35):
    b.tube([(x, y, z), (x, y, z + 0.4)], 0.02, k.zinc, 5)
    with b.at(x=x, y=y - 0.05, z=z + 0.45, rot=az, rx=62): b.lathe([(0, 0.0), (r * 0.4, r * 0.05), (r * 0.75, r * 0.17), (r, r * 0.30)], k.white, 14); b.lathe([(r, r * 0.30), (r * 0.75, r * 0.15), (0, -0.02)], k.grey, 14); b.tube([(0, -r * 0.9, r * 0.26), (0, -0.05, r * 0.95)], 0.012, k.grey, 4); b.lathe([(0, 0), (0.035, 0), (0.04, 0.08), (0, 0.09)], k.grey, 6, 0, -0.04, r * 0.9)


def laundry(b, p, q, k, seed=0, cloths=None, sag=0.18):
    """Washing line from p to q with shirts, sheets and trousers."""
    r = np.random.default_rng(seed); p, q = np.array(p, float), np.array(q, float); L = np.linalg.norm(q - p); pt = lambda t: p + (q - p) * t - np.array([0, 0, sag * 4 * t * (1 - t)]); b.tube([pt(i / 10) for i in range(11)], 0.006, k.white, 3); t = 0.06; cl = cloths or [S.cloth('la_white', '#f4f2ec', pattern='plain'), S.cloth('la_blue', '#5b86b8', pattern='plain'), S.cloth('la_red', '#c8453c', '#f0e6d4', 'dots', 7), S.cloth('la_yel', '#e7b84a', pattern='plain'), S.cloth('la_strip', '#e8e4da', '#6f94b8', 'stripe', 7), S.cloth('la_green', '#7da07a', '#e9e4d2', 'check', 6)]
    while t < 0.92:
        kind = r.integers(3); m = cl[int(r.integers(len(cl)))]; w = (0.62, 0.95, 0.42)[kind]; h = (0.62, 0.75 + 0.3 * r.random(), 0.85)[kind]; dt = w / L
        if t + dt > 0.96: break
        a, c = pt(t), pt(t + dt); b.sheet(lambda u, v: a + (c - a) * u + np.array([0, 0.05 * math.sin(u * 9 + (1 - v) * 4 + seed + t * 20) * (1 - v), -h * (1 - v)]), 6, 4, m, two_sided=True)
        if kind == 0:
            for sd, s0 in ((a, -1), (c, 1)): b.face([sd + np.array([0, 0, -0.02]), sd + np.array([s0 * 0.24, 0.01, -0.20]), sd + np.array([s0 * 0.17, 0.01, -0.33]), sd + np.array([0, 0, -0.22])], m, [(0.1, 0.9)] * 4, flip=s0 < 0)
        t += dt + 0.05 + 0.08 * r.random()


def cables(b, x0, x1, y, z, k, n=3, seed=0):
    r = np.random.default_rng(seed)
    for i in range(n): zz = z + 0.05 * i; b.tube([(x0 + (x1 - x0) * t, y - 0.03, zz - 0.05 * math.sin(math.pi * ((t * (3 + i)) % 1)) + 0.01 * r.random()) for t in np.linspace(0, 1, 14)], 0.009, k.dark, 3)
