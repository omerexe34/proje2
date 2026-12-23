"""Building blocks of the far worlds (far.py): what stands there. Everything is real geometry, thousands of copies of a few dozen small models.

    M                 a small model: triangles with a kind (what the painter makes of them), the slot of their colour and metres on their faces (for windows, tiles, joints)
    old_house, block, slab_tower, yali, hall, stone_house   makers of houses: a new one for every random generator
    put               many copies of a model at once, each with its own place, turn, size and colours
    streets, rows     lanes that follow the slope, and the houses along them: so a hill looks like a grown quarter and not like a carpet
    trees             crowns with smooth normals: round ones, umbrella pines, cypresses, poplars
    tower, mosque, campanile, bridges, ships …               landmarks of our own design, calm silhouettes
Builder axes: x ahead (azimuth 90), y left, z up, metres. A house has its front at y = 0 facing -y of its own axes, its depth lies behind (+y)."""
import math

import numba as nb
import numpy as np

from look import lin
from noise import fbm, rand, step

WALL, ROOF, LAND, LEAF, STONE, METAL, FLAT, GLOW, PLAIN, GLASS, WATER = range(11)
W, R, T, O = 0, 1, 2, 3                                                          # slots of colour: wall and roof of the copy, trim (the wall, much lighter), own colour


def hexes(*a): return np.stack([lin(c) for c in a])


class M:
    """A small model. Colours: a slot, or slot O with a colour of its own."""
    def __init__(s): s.v, s.k, s.s, s.c, s.q, s.a = [], [], [], [], [], []
    def tri(s, t, kind, slot, col='#808080', q=None, ax=0):
        t = np.asarray(t, np.float32).reshape(-1, 3, 3); n = len(t); s.v.append(t); s.k.append(np.full(n, kind, np.int8)); s.s.append(np.full(n, slot, np.int8)); s.c.append(np.broadcast_to(lin(col) if isinstance(col, str) else np.asarray(col, np.float32), (n, 3))); s.q.append(np.zeros((n, 3, 3), np.float32) if q is None else np.asarray(q, np.float32)); s.a.append(np.full(n, ax, np.int8)); return s
    def quad(s, a, b, c, d, kind, slot, col='#808080', q=None, ax=0):
        """q: metres at the corners (u, v, height of the whole wall)."""
        return s.tri([[a, b, c], [a, c, d]], kind, slot, col, None if q is None else [[q[0], q[1], q[2]], [q[0], q[2], q[3]]], ax)
    def wall(s, x0, y0, x1, y1, z0, z1, kind=WALL, slot=W, col='#808080', H=None, u0=0.):
        """Upright, from (x0, y0) to (x1, y1); seen from outside the first point is on the left."""
        L = math.dist((x0, y0), (x1, y1)); H = z1 if H is None else H; return s.quad((x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1), kind, slot, col, [(u0, z0, H), (u0 + L, z0, H), (u0 + L, z1, H), (u0, z1, H)], 0 if abs(x1 - x0) > abs(y1 - y0) else 1)
    def box(s, x0, x1, y0, y1, z0, z1, kind=PLAIN, slot=T, col='#808080', top=True, H=None, sides=None):
        k = sides or (kind,) * 4; s.wall(x0, y0, x1, y0, z0, z1, k[0], slot, col, H); s.wall(x1, y0, x1, y1, z0, z1, k[1], slot, col, H); s.wall(x1, y1, x0, y1, z0, z1, k[2], slot, col, H); s.wall(x0, y1, x0, y0, z0, z1, k[3], slot, col, H)
        if top: s.quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), FLAT if kind in (WALL, PLAIN, GLASS) else kind, slot, col)
        return s
    def slope(s, a, b, c, d, slot=R, col='#808080', kind=ROOF):
        """A piece of roof: a, b along the eave, c, d along the top (c above b). Metres along the eave and up the slope."""
        a, b, c, d = (np.array(p, float) for p in (a, b, c, d)); e = b - a; L = np.linalg.norm(e); e /= max(L, 1e-6); q = [(float((p - a) @ e), float(np.linalg.norm((p - a) - ((p - a) @ e) * e)), 0) for p in (a, b, c, d)]; ax = 0 if abs(e[0]) > abs(e[1]) else 1
        T_ = [[a, b, c]] + ([[a, c, d]] if np.linalg.norm(c - d) > 1e-3 else []); Q = [[q[0], q[1], q[2]]] + ([[q[0], q[2], q[3]]] if len(T_) > 1 else []); return s.tri(T_, kind, slot, col, Q, ax)
    def hip(s, x0, x1, y0, y1, z, pitch=.45, e=.55, slot=R, col='#808080', ridge=None):
        """Roof with slopes on all sides (ridge: 'x' gables left and right, 'y' gables front and back)."""
        X0, X1, Y0, Y1 = x0 - e, x1 + e, y0 - e, y1 + e; lx, ly = X1 - X0, Y1 - Y0; cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2; m = min(lx, ly) / 2; lo = z - .10
        if ridge == 'x' or (ridge is None and lx >= ly):
            i = 0 if ridge == 'x' else ly / 2; h = ly / 2 * pitch; A, B = (X0 + i, cy, lo + h), (X1 - i, cy, lo + h); s.slope((X0, Y0, lo), (X1, Y0, lo), B, A, slot, col); s.slope((X1, Y1, lo), (X0, Y1, lo), A, B, slot, col)
            if ridge == 'x': [s.tri([[(x, y0, z - .2), (x, y1, z - .2), (x, cy, z + (ly / 2 - e) * pitch)][::d]], PLAIN, W, ax=1) for x, d in ((x1, 1), (x0, -1))]
            else: s.slope((X1, Y0, lo), (X1, Y1, lo), B, B, slot, col); s.slope((X0, Y1, lo), (X0, Y0, lo), A, A, slot, col)
        else:
            i = 0 if ridge == 'y' else lx / 2; h = lx / 2 * pitch; A, B = (cx, Y0 + i, lo + h), (cx, Y1 - i, lo + h); s.slope((X1, Y0, lo), (X1, Y1, lo), B, A, slot, col); s.slope((X0, Y1, lo), (X0, Y0, lo), A, B, slot, col)
            if ridge == 'y': [s.tri([[(x0, y, z - .2), (x1, y, z - .2), (cx, y, z + (lx / 2 - e) * pitch)][::d]], PLAIN, W) for y, d in ((y0, 1), (y1, -1))]
            else: s.slope((X0, Y0, lo), (X1, Y0, lo), A, A, slot, col); s.slope((X1, Y1, lo), (X0, Y1, lo), B, B, slot, col)
        for p, q in (((X0, Y0), (X1, Y0)), ((X1, Y0), (X1, Y1)), ((X1, Y1), (X0, Y1)), ((X0, Y1), (X0, Y0))): s.wall(*p, *q, lo - .16, lo, PLAIN, T)          # the edge of the eave
        return s
    def chimney(s, x, y, z, h=1.5, w=.62, col=None): s.box(x - w / 2, x + w / 2, y - w / 2, y + w / 2, z - 1.6, z + h, PLAIN, *((T,) if col is None else (O, col))); return s.box(x - w * .65, x + w * .65, y - w * .65, y + w * .65, z + h, z + h + .18, PLAIN, O, '#6d5a4e')
    def lathe(s, x, y, z, prof, kind=STONE, slot=O, col='#808080', n=16):
        a = np.arange(n + 1) / n * 2 * math.pi; ca, sa = np.cos(a), np.sin(a); i = np.arange(n)
        for (r0, h0), (r1, h1) in zip(prof[:-1], prof[1:]):
            A = np.column_stack([x + r0 * ca, y + r0 * sa, np.full(n + 1, z + h0)]); B = np.column_stack([x + r1 * ca, y + r1 * sa, np.full(n + 1, z + h1)]); w = 2 * math.pi * max(r0, r1) / n; qa = lambda j, h: np.column_stack([j * w, j * 0 + h, j * 0 + z]); s.tri(np.stack([A[i], A[i + 1], B[i + 1]], 1), kind, slot, col, np.stack([qa(i, h0), qa(i + 1, h0), qa(i + 1, h1)], 1)); s.tri(np.stack([A[i], B[i + 1], B[i]], 1), kind, slot, col, np.stack([qa(i, h0), qa(i + 1, h1), qa(i, h1)], 1))
        return s
    def beam(s, a, b, w, col='#e2702c', kind=METAL, slot=O):
        a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); d /= L; u = np.cross(d, (0, 0, 1.)); u = np.array((1., 0, 0)) if np.linalg.norm(u) < .1 else u / np.linalg.norm(u); v = np.cross(u, d); C = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; A = [a + (u * p + v * q) * w / 2 for p, q in C]; B = [b + (u * p + v * q) * w / 2 for p, q in C]
        for i in range(4): s.quad(A[(i + 1) % 4], A[i], B[i], B[(i + 1) % 4], kind, slot, col)
        return s
    def add(s, m, x=0., y=0., z=0., a=0., k=1.):
        """Another model as a part of this one."""
        v, kd, sl, c, q, ax = m.done(); ca, sa = math.cos(a), math.sin(a); v = v * k; s.v.append(np.stack([x + v[..., 0] * ca - v[..., 1] * sa, y + v[..., 0] * sa + v[..., 1] * ca, z + v[..., 2]], -1).astype(np.float32)); [l.append(e) for l, e in ((s.k, kd), (s.s, sl), (s.c, c), (s.q, q * k), (s.a, ax))]; return s
    def done(s):
        if isinstance(s.v, list): s.v, s.k, s.s, s.c, s.q, s.a = (np.concatenate(e) for e in (s.v, s.k, s.s, s.c, s.q, s.a))
        return s.v, s.k, s.s, s.c, s.q, s.a


# ---------------------------------------------------------------------------------------------------- houses (each call makes another one)
def _roofscape(m, r, x0, x1, y0, y1, z, rich=1.):
    """What people put on a flat roof: walls around it, the head of the stairs, water tanks, a pergola with leaves, washing, an awning."""
    for a in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)): m.wall(*a, z - .1, z + .95, PLAIN, T); m.wall(a[2], a[3], a[0], a[1], z, z + .95, PLAIN, T)
    w, d = x1 - x0, y1 - y0; u = r.uniform(.05, .55); m.box(x0 + w * u, x0 + w * u + min(3.4, w * .42), y1 - d * .55, y1 - d * .12, z, z + 2.5, PLAIN, T)
    if r.random() < .5 * rich: px, py = x0 + w * r.uniform(.15, .8), y0 + d * r.uniform(.2, .5); m.lathe(px, py, z + .5, [(.62, 0), (.62, 1.5), (0, 1.6)], METAL, O, ['#c9ced1', '#e8e4da', '#7fa3b8'][r.integers(3)], 8)
    if r.random() < .34 * rich: q = x0 + w * r.uniform(.05, .5); m.quad((q, y0 + .5, z + 2.3), (q + w * .42, y0 + .5, z + 2.3), (q + w * .42, y0 + d * .45, z + 2.5), (q, y0 + d * .45, z + 2.5), LEAF if r.random() < .4 else PLAIN, O, ['#d8573c', '#efe8d6', '#3f7f6a', '#dfa93c', '#4d7a3c'][r.integers(5)])
    if r.random() < .40 * rich:
        q = y0 + d * r.uniform(.12, .3)
        for i in range(int(r.integers(3, 7))): a = x0 + .5 + i * .95; m.quad((a, q, z + .7), (a + .75, q, z + .7), (a + .75, q, z + 1.75), (a, q, z + 1.75), PLAIN, O, ['#f4f1ea', '#e0584a', '#5f8fbf', '#f0c34c', '#f4f1ea', '#7db58c'][r.integers(6)]) if a + .8 < x1 else None


def old_house(r, w=None, floors=None):
    """A house of the old quarter: two to four floors, often with a bay on brackets, hipped or gabled roof, now and then a roof terrace."""
    m = M(); w = w or r.uniform(6.2, 10.5); d = r.uniform(8.5, 11.5); n = floors or int(r.integers(2, 5)); h = n * 3.0 + r.uniform(.3, .9); x = w / 2; m.box(-x, x, 0, d, -7, h, WALL, W, top=False, sides=(WALL, PLAIN if r.random() < .55 else WALL, WALL, PLAIN if r.random() < .55 else WALL)); m.box(-x - .12, x + .12, -.16, d + .16, h - .34, h, PLAIN, T, top=False)
    if r.random() < .62 and n > 1:                                               # the bay, over the door
        b = w * r.uniform(.38, .62); c = r.uniform(-.5, .5) * (w - b) * .8; o = r.uniform(.8, 1.3); z0 = 3.0; z1 = h - r.choice((0., 0., 3.0)) if n > 2 else h; m.box(c - b / 2, c + b / 2, -o, .1, z0, z1, WALL, W, top=True, H=h); m.box(c - b / 2 - .1, c + b / 2 + .1, -o - .1, .1, z0 - .28, z0, PLAIN, T); m.box(c - b / 2 - .1, c + b / 2 + .1, -o - .1, .1, z1 - .25, z1, PLAIN, T) if z1 < h else None
    elif n > 2:
        for f in range(1, n):
            if r.random() < .6: b = w * r.uniform(.3, .55); c = r.uniform(-.4, .4) * (w - b); m.box(c - b / 2, c + b / 2, -1.0, 0, f * 3.0 + .15, f * 3.0 + .32, PLAIN, T); m.box(c - b / 2, c + b / 2, -1.0, -.94, f * 3.0 + .3, f * 3.0 + 1.2, PLAIN, O, '#4c4a4a', top=False)
    k = r.random()
    if k < .20: _roofscape(m, r, -x, x, 0, d, h)
    else:
        ridge = None if k < .55 else 'x' if k < .80 else 'y'; p = r.uniform(.42, .62); m.hip(-x, x, 0, d, h, p, r.uniform(.35, .7), ridge=ridge); top = min(w, d) / 2 * p; m.chimney(r.uniform(-.3, .3) * w, d * r.uniform(.35, .65), h + top * .75)
        if r.random() < .4: m.chimney(-x * .7, d * .5, h + top * .35, 1.3, .5)
        if r.random() < .26: b = 2.2; c = r.uniform(-.2, .2) * w; q = d * .18; zz = h + q * p; m.box(c - b / 2, c + b / 2, q - .4, q + 2.6, zz - .5, zz + 1.35, WALL, W, H=zz + 1.5, top=False); m.hip(c - b / 2, c + b / 2, q - .4, q + 3.4, zz + 1.35, .5, .2, ridge='y')
    if r.random() < .3: c = r.uniform(-.2, .2) * w; m.quad((c - 1.6, -1.3, 2.5), (c + 1.6, -1.3, 2.5), (c + 1.6, 0, 3.1), (c - 1.6, 0, 3.1), PLAIN, O, ['#c8402e', '#2f6f5c', '#e3b23f', '#efe9da', '#3e6c92'][r.integers(5)])
    m.size = (w, d, h); return m


def block(r, floors=None, w=None):
    """A block of flats of the last fifty years: balconies one above the other, a flat roof full of things or a low pitched one."""
    m = M(); w = w or r.uniform(10, 17); d = r.uniform(10, 14); n = floors or int(r.integers(4, 8)); h = n * 3.0 + .8; x = w / 2; m.box(-x, x, 0, d, -8, h, WALL, W, top=False); b = w * r.uniform(.24, .34); c = r.choice((-1, 0, 1)) * (w - b) * .32; pale = r.random() < .5
    for f in range(1, n):
        z = f * 3.0 + .2; m.box(c - b / 2, c + b / 2, -1.25, .05, z, z + .2, PLAIN, T); m.box(c - b / 2, c + b / 2, -1.25, -1.15, z + .2, z + 1.1, PLAIN, T if pale else O, '#7d8a90', top=False)
        if r.random() < .2: m.quad((c - b / 2, -1.7, z + 1.9), (c + b / 2, -1.7, z + 1.9), (c + b / 2, 0, z + 2.6), (c - b / 2, 0, z + 2.6), PLAIN, O, ['#c8402e', '#3f7f6a', '#e6b23f', '#d9d2c2'][r.integers(4)])
    if r.random() < .5: m.box(-x - .1, x + .1, -.15, d + .15, h - .3, h + .1, PLAIN, T, top=False)
    if r.random() < .58: _roofscape(m, r, -x, x, 0, d, h, 1.3)
    else: m.hip(-x, x, 0, d, h, .30, .8); m.chimney(w * .22, d * .5, h + 1.4, 1.2, .9); m.chimney(-w * .26, d * .45, h + 1.2, 1.2, .8)
    m.size = (w, d, h); return m


def slab_tower(r, floors=None, glass=False):
    """A tall house of the new town far behind: a slab or a slim tower with a set-back head."""
    m = M(); w, d = r.uniform(18, 34), r.uniform(16, 24); n = floors or int(r.integers(14, 34)); h = n * 3.2; x = w / 2; K = GLASS if glass else WALL; m.box(-x, x, 0, d, -12, h, K, W, H=h); m.box(-x * .55, x * .5, d * .2, d * .8, h, h + r.uniform(3, 9), K, W, H=h + 9);
    if r.random() < .4: m.beam((0, d / 2, h), (0, d / 2, h + r.uniform(14, 30)), .7, '#c9ccd0')
    m.size = (w, d, h); return m


def yali(r):
    """A wooden mansion with its feet in the water: wide, three floors, bays, a deep roof."""
    m = M(); w, d = r.uniform(15, 24), r.uniform(11, 14); h = r.choice((7.2, 10.2)); x = w / 2; m.box(-x, x, 0, d, -4, h, WALL, W, top=False); m.box(-x - .5, x + .5, -2.4, 0, -4, .5, STONE, O, '#a59c8b')
    for c, b in ((0, w * .30), (-w * .36, w * .16), (w * .36, w * .16)): o = 1.5 if c == 0 else .9; m.box(c - b / 2, c + b / 2, -o, .1, 3.2, h, WALL, W, top=True, H=h); m.box(c - b / 2 - .15, c + b / 2 + .15, -o - .15, .1, 2.9, 3.2, PLAIN, T)
    m.box(-x - .2, x + .2, -.2, d + .2, h - .4, h, PLAIN, T, top=False); m.hip(-x, x, 0, d, h, .42, 1.1); m.hip(-w * .15, w * .15, -1.5, d * .5, h, .5, .5, ridge='y'); m.chimney(w * .2, d * .5, h + 2.2); m.chimney(-w * .24, d * .5, h + 1.8); m.size = (w, d, h); return m


def hall(r, bays=None):
    """A workshop or storehouse at the water: long, with a row of gables or saw teeth."""
    m = M(); n = bays or int(r.integers(2, 5)); b = r.uniform(9, 13); d = r.uniform(26, 46); h = r.uniform(6, 9); w = n * b; saw = r.random() < .4; m.box(-w / 2, w / 2, 0, d, -4, h, WALL, W, top=True, H=h)
    for i in range(n):
        x0 = -w / 2 + i * b
        if saw: m.slope((x0, 0, h), (x0, d, h), (x0 + b * .8, d, h + 3.4), (x0 + b * .8, 0, h + 3.4)); m.quad((x0 + b, 0, h), (x0 + b, d, h), (x0 + b * .8, d, h + 3.4), (x0 + b * .8, 0, h + 3.4), GLASS, O, '#9fb4bd', [(0, 0, 4), (d, 0, 4), (d, 3.4, 4), (0, 3.4, 4)], 1); m.tri([[(x0, 0, h), (x0 + b, 0, h), (x0 + b * .8, 0, h + 3.4)]], PLAIN, W)
        else: m.hip(x0, x0 + b, 0, d, h, .5, .15, ridge='y')
    m.size = (w, d, h); return m


def stone_house(r, tall=None):
    """A house of the stone towns in the south east: cubes with flat roofs on several levels, arched windows, outer stairs, low walls around the roofs."""
    m = M(); w, d = r.uniform(8, 14), r.uniform(8, 12); n = tall or int(r.integers(1, 4)); h = n * 3.7 + r.uniform(.2, .8); x = w / 2; m.box(-x, x, 0, d, -9, h, WALL, W, top=True); m.box(-x - .18, x + .18, -.18, d + .18, h - .32, h - .02, PLAIN, T, top=False)
    for a in ((-x, 0, x, 0), (x, 0, x, d), (x, d, -x, d), (-x, d, -x, 0)): m.wall(*a, h - .1, h + .75, PLAIN, W); m.wall(a[2], a[3], a[0], a[1], h, h + .75, PLAIN, W)
    if r.random() < .75: b = w * r.uniform(.4, .62); s = r.choice((-1, 1)); q = r.uniform(3.3, 4.2); y0 = d * r.uniform(.3, .5); cx = s * (x - b / 2); m.box(cx - b / 2, cx + b / 2, y0, d, h, h + q, WALL, W, H=h + q); m.box(cx - b / 2 - .14, cx + b / 2 + .14, y0 - .14, d + .1, h + q - .28, h + q, PLAIN, T, top=False)
    if r.random() < .55: b = w * r.uniform(.45, .75); s = r.choice((-1, 1)); cx = s * (x - b / 2); q = r.uniform(3.2, 5.0); m.box(cx - b / 2, cx + b / 2, -q, 0, -9, h - 3.7 + .2, WALL, W, H=h - 3.7 + .2); m.wall(cx - b / 2, -q, cx + b / 2, -q, h - 3.6, h - 2.7, PLAIN, W); m.wall(cx + b / 2, -q, cx - b / 2, -q, h - 3.6, h - 2.7, PLAIN, W)
    if r.random() < .16: R_ = min(w, d) * .27; m.lathe(-x * .3, d * .55, h, [(R_ * 1.06, 0), (R_ * 1.06, .7)] + [(R_ * math.cos(t), .7 + R_ * .92 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 7)], PLAIN, W, n=14)
    if r.random() < .3: m.lathe(x * .5, d * .8, h + .4, [(.6, 0), (.6, 1.4), (0, 1.5)], METAL, O, '#d5d8d6', 8)
    m.size = (w, d, h); return m


def library(make, n, seed, **k): r = np.random.default_rng(seed); return [make(r, **k) for _ in range(n)]


def put(g, m, x, y, z, a, wall='#e8dfcf', roof='#b9593a', sx=1., sy=1., sz=1., rnd=0.):
    """Copies of a model. x, y, z, a (turn), sizes and colours: one value or one for each copy."""
    v, k, sl, c, q, ax = m.done(); x = np.atleast_1d(np.asarray(x, np.float32)); n = len(x); t = len(v)
    if not n: return
    f = lambda e: np.broadcast_to(np.asarray(e, np.float32), (n,)); y, z, a, sx, sy, sz, rnd = (f(e) for e in (y, z, a, sx, sy, sz, rnd)); wall, roof = (np.broadcast_to(lin(e) if isinstance(e, str) else np.asarray(e, np.float32), (n, 3)) for e in (wall, roof)); ca, sa = np.cos(a), np.sin(a); s = lambda e: e[:, None, None]
    X = v[None, ..., 0] * s(sx); Y = v[None, ..., 1] * s(sy); P = np.stack([s(x) + X * s(ca) - Y * s(sa), s(y) + X * s(sa) + Y * s(ca), s(z) + v[None, ..., 2] * s(sz)], -1).reshape(-1, 3, 3).astype(np.float32)
    C = np.where((sl == W)[None, :, None], wall[:, None], np.where((sl == R)[None, :, None], roof[:, None], np.where((sl == T)[None, :, None], wall[:, None] * .35 + .50, c[None]))).reshape(-1, 3).astype(np.float32)
    Q = np.broadcast_to(q[None], (n, t, 3, 3)).copy(); Q[..., 0] *= np.where((ax == 0)[None, :, None], s(sx), s(sy)); Q[..., 1:] *= sz[:, None, None, None]; g.v.append(P); g.c.append(C); g.k.append(np.tile(k, n)); g.r.append(np.repeat(rnd, t).astype(np.float32)); g.q.append(Q.reshape(-1, 3, 3).astype(np.float32))


# ---------------------------------------------------------------------------------------------------- lanes along the slope
@nb.njit(cache=True)
def _bil(G, x, y):
    n, m = G.shape; x = min(max(x, 0.), m - 1.001); y = min(max(y, 0.), n - 1.001); i, j = int(x), int(y); a, b = x - i, y - j; return (G[j, i] * (1 - a) + G[j, i + 1] * a) * (1 - b) + (G[j + 1, i] * (1 - a) + G[j + 1, i + 1] * a) * b


@nb.njit(cache=True)
def _lanes(U, V, K, cell, seeds, sep, st, longest, least):
    """Evenly spaced lines along the field (U, V) where K > .5. All in cells of the grid."""
    n, m = U.shape; gs = sep; gw, gh = int(m / gs) + 2, int(n / gs) + 2; cnt = np.zeros((gh, gw), np.int32); cap = 24; box = np.zeros((gh, gw, cap, 2), np.float64); P = np.zeros((400000, 2)); S = np.zeros((20000, 2), np.int64); np_, ns = 0, 0; tmp = np.zeros((2 * longest + 2, 2))
    def near(x, y, d, own, skip):
        gx, gy = int(x / gs), int(y / gs)
        for j in range(max(0, gy - 1), min(gh, gy + 2)):
            for i in range(max(0, gx - 1), min(gw, gx + 2)):
                for q in range(cnt[j, i]):
                    if (box[j, i, q, 0] - x) ** 2 + (box[j, i, q, 1] - y) ** 2 < d * d: return True
        return False
    for s in range(len(seeds)):
        x0 = seeds[s, 0]; y0 = seeds[s, 1]
        if x0 < 1 or y0 < 1 or x0 > m - 2 or y0 > n - 2 or _bil(K, x0, y0) < .5 or near(x0, y0, sep, 0, 0): continue
        lo = hi = longest
        tmp[longest, 0] = x0; tmp[longest, 1] = y0
        for d in (-1, 1):
            x, y = x0, y0; pu, pv = _bil(U, x, y) * d, _bil(V, x, y) * d; l = math.sqrt(pu * pu + pv * pv) + 1e-9; pu /= l; pv /= l; k = 0
            while k < longest - 1:
                u, v = _bil(U, x, y), _bil(V, x, y); l = math.sqrt(u * u + v * v) + 1e-9; u /= l; v /= l
                if u * pu + v * pv < 0: u, v = -u, -v
                if u * pu + v * pv < .80: break
                pu, pv = u, v; x += u * st; y += v * st
                if x < 1 or y < 1 or x > m - 2 or y > n - 2 or _bil(K, x, y) < .5 or near(x, y, sep * .74, 0, 0): break
                k += 1; tmp[longest + d * k, 0] = x; tmp[longest + d * k, 1] = y
                if k > 12 and (x - x0) ** 2 + (y - y0) ** 2 < (sep * .7) ** 2: break
            if d < 0: lo = longest - k
            else: hi = longest + k
        if hi - lo < least or np_ + hi - lo + 1 > len(P) or ns >= len(S): continue
        S[ns, 0] = np_; S[ns, 1] = np_ + hi - lo + 1; ns += 1
        for q in range(lo, hi + 1):
            x = tmp[q, 0]; y = tmp[q, 1]; P[np_, 0] = x; P[np_, 1] = y; np_ += 1; gx, gy = int(x / gs), int(y / gs)
            if cnt[gy, gx] < cap: c = cnt[gy, gx]; box[gy, gx, c, 0] = x; box[gy, gx, c, 1] = y; cnt[gy, gx] = c + 1
    return P[:np_].copy(), S[:ns].copy()


def streets(h, area, sep=34., where=None, seed=1, turn=0., cell=5., smooth=5., longest=420., flat=(1., 0.)):
    """Lanes that follow the slope of h(x, y) in area (x0, x1, y0, y1), `sep` metres apart: a list of lines (n, 2). flat: where the ground is level, this way is `down`."""
    from scipy import ndimage as nd
    x0, x1, y0, y1 = area; X, Y = np.meshgrid(np.arange(x0, x1, cell), np.arange(y0, y1, cell)); H = nd.gaussian_filter(h(X.ravel(), Y.ravel()).reshape(X.shape), smooth); gy, gx = np.gradient(H, cell); gx = gx + .012 * -flat[0]; gy = gy + .012 * -flat[1]; w = (fbm(np.column_stack([X.ravel(), Y.ravel()]).astype(np.float32), 1 / 420, 2, seed=seed + 50).reshape(X.shape) - .5) * 1.1 + turn; U, V = -gy, gx; U, V = U * np.cos(w) - V * np.sin(w), U * np.sin(w) + V * np.cos(w); K = np.ones(X.shape) if where is None else where(X.ravel(), Y.ravel()).reshape(X.shape).astype(float); r = np.random.default_rng(seed); n = int((x1 - x0) * (y1 - y0) / sep ** 2 * 6); seeds = np.column_stack([r.uniform(0, X.shape[1], n), r.uniform(0, X.shape[0], n)])
    P, S = _lanes(U.astype(np.float64), V.astype(np.float64), K.astype(np.float64), cell, seeds, sep / cell, .8, int(longest / cell / .8), 5); P = P * cell + (x0, y0); return [P[a:b] for a, b in S]


def _along(L, s):
    """Points and directions at the lengths s of a line."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(L, axis=0).T))]; x, y = np.interp(s, d, L[:, 0]), np.interp(s, d, L[:, 1]); e = 1.5; tx, ty = np.interp(s + e, d, L[:, 0]) - np.interp(s - e, d, L[:, 0]), np.interp(s + e, d, L[:, 1]) - np.interp(s - e, d, L[:, 1]); l = np.hypot(tx, ty) + 1e-9; return x, y, tx / l, ty / l


def rows(g, h, lanes, lib, walls, roofs, seed=1, half=3.2, gap=.10, garden=.12, deep=(1., 1.), where=None, tall=None, both=True, sizes=(.88, 1.16), sink=.3, spare=None):
    """Houses side by side on both sides of the lanes, their fronts looking down the slope. lib: a list of models, or a function (x, y, r) → list.
    → free places for trees: (n, 2). spare: function (x, y) → True where nothing may stand (squares, landmarks)."""
    r = np.random.default_rng(seed); B = {}; free = []; walls, roofs = hexes(*walls), hexes(*roofs)
    for L in lanes:
        D = np.hypot(*np.diff(L, axis=0).T).sum(); mid = L[len(L) // 2]; e = 4.; hx = float(h(np.array([mid[0] + e]), np.array([mid[1]]))[0] - h(np.array([mid[0] - e]), np.array([mid[1]]))[0]); hy = float(h(np.array([mid[0]]), np.array([mid[1] + e]))[0] - h(np.array([mid[0]]), np.array([mid[1] - e]))[0])
        for side in ((0, 1) if both else (0,)):
            s = r.uniform(0, 4); tone_ = r.random(3); last = -1
            while s < D - 4:
                q = _along(L, np.array([s])); lst = lib(float(q[0][0]), float(q[1][0]), r) if callable(lib) else lib
                if not lst: s += 9; continue
                i = int(r.integers(len(lst))); i = (i + 1) % len(lst) if i == last else i; last = i; m = lst[i]; k = r.uniform(*sizes); w = m.size[0] * k
                if r.random() < garden: free.append((q[0][0], q[1][0], q[2][0], q[3][0], side)); s += r.uniform(5, 11); continue
                x, y, tx, ty = (float(v[0]) for v in _along(L, np.array([s + w / 2]))); nx, ny = -ty, tx; up = 1 if nx * hx + ny * hy > 0 else -1; nx, ny = nx * up, ny * up; dd = m.size[1]; o = half if side == 0 else -half - dd; fx, fy = x + nx * o, y + ny * o; s += w + gap * r.uniform(0, 3)
                if where is not None and not where(np.array([fx]), np.array([fy]))[0]: continue
                if spare is not None and spare(fx + nx * dd / 2, fy + ny * dd / 2): continue
                c = np.array([(u, v) for u in (-w / 2, w / 2) for v in (0, dd)]); cx, cy = fx + tx * c[:, 0] + nx * c[:, 1], fy + ty * c[:, 0] + ny * c[:, 1]; zz = h(cx, cy); z = float(zz.min() * .45 + zz.mean() * .55) - sink
                if zz.min() < 1.2: continue
                a = math.atan2(ny, nx) - math.pi / 2; B.setdefault(id(m), (m, []))[1].append((fx, fy, z, a, k, 1. if tall is None else tall(fx, fy, r), *(walls[int(r.integers(len(walls)))] * r.uniform(.84, 1.07)), *(roofs[int(r.integers(len(roofs)))] * r.uniform(.74, 1.16)), r.random()))
    n = 0
    for m, l in B.values(): A = np.array(l, np.float32); n += len(A); put(g, m, A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 6:9], A[:, 9:12], sx=A[:, 4], sz=A[:, 5], rnd=A[:, 12])
    print(f'  {len(lanes)} lanes, {n} houses', flush=True); F = np.array(free).reshape(-1, 5)
    if not len(F): return np.zeros((0, 2))
    nx, ny = -F[:, 3], F[:, 2]; o = r.uniform(-9, 9, len(F)); return np.column_stack([F[:, 0] + nx * o, F[:, 1] + ny * o])


# ---------------------------------------------------------------------------------------------------- trees
def _ico(sub):
    t = (1 + 5 ** .5) / 2; V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float); V /= np.linalg.norm(V[0]); F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]; V = list(map(tuple, V))
    for _ in range(sub):
        mid, G = {}, []
        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid: p = np.array(V[a]) + np.array(V[b]); V.append(tuple(p / np.linalg.norm(p))); mid[k] = len(V) - 1
            return mid[k]
        for a, b, c in F: x, y, z = m(a, b), m(b, c), m(c, a); G += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        F = G
    return np.array(V), np.array(F)


ICO = {k: _ico(k) for k in (0, 1, 2)}


def _blob(c, rad, sub, seed, amp=.22, f=1.5):
    """A lumpy ball: points (n, 3, 3) and smooth normals."""
    V, F = ICO[sub]; d = 1 + (fbm((V * f + seed * 3.7).astype(np.float32), 1., 3, seed=seed) - .5) * 2 * amp; P = V * d[:, None] * np.asarray(rad); N = V / np.asarray(rad); N /= np.linalg.norm(N, axis=1, keepdims=True); return (P + c)[F], N[F]


def crown(kind, seed, fine=1):
    """One tree of about unit width (radius 1): triangles, normals, share of trunk. kinds: round, plane (wide, several clouds of leaves), pine (umbrella), cypress, poplar, bush, fir."""
    r = np.random.default_rng(seed); A = []; s = 1 if fine else 0; trunk = None
    if kind == 'round':
        A.append(_blob((0, 0, 1.15), (.82, .82, .80), s + 1 if fine else 1, seed));
        if fine:
            for i in range(6): t = i / 6 * 6.28 + r.uniform(-.4, .4); q = r.uniform(.36, .52); z = r.uniform(.75, 1.5); A.append(_blob((math.cos(t) * .58, math.sin(t) * .58, z), (q, q, q * .9), s, seed + i + 1))
        trunk = (.10, .6)
    elif kind == 'plane':
        for i in range(9 if fine else 4): t = i * 2.4 + r.uniform(-.3, .3); d = .62 * (i / (9 if fine else 4)) ** .5; q = r.uniform(.42, .60); A.append(_blob((math.cos(t) * d, math.sin(t) * d, 1.15 + r.uniform(-.25, .45) * (1 - d)), (q, q, q * .78), s, seed + i))
        trunk = (.11, .8)
    elif kind == 'pine':
        for i in range(6 if fine else 3): t = i * 2.4; d = .55 * (i / 6) ** .5; q = r.uniform(.44, .62); A.append(_blob((math.cos(t) * d, math.sin(t) * d, 1.75 + r.uniform(-.06, .12)), (q, q, q * .36), s, seed + i, .28))
        trunk = (.07, 1.75)
    elif kind == 'cypress': A.append(_blob((0, 0, 1.75), (.36, .36, 1.75), 1 + (fine > 0), seed, .16, 2.2)); trunk = (.06, .2)
    elif kind == 'poplar': A.append(_blob((0, 0, 1.9), (.42, .42, 1.65), 1 + (fine > 0), seed, .24, 2.6)); trunk = (.06, .5)
    elif kind == 'bush': A.append(_blob((0, 0, .42), (1., 1., .56), 1, seed, .3))
    T_ = np.concatenate([a for a, _ in A]).astype(np.float32); N_ = np.concatenate([b for _, b in A]).astype(np.float32); return T_, N_, trunk


_crowns = {}
def trees(g, P, size, col, kind='round', seed=1, fine=0, light=.35, trunk='#6b5745'):
    """Trees at the points P (n, 3): the foot. size: radius of the crown. The normals of the crowns go along in the metres of the faces (LEAF)."""
    if not len(P): return
    P = np.asarray(P, np.float32); r = np.random.default_rng(seed); n = len(P); size = np.broadcast_to(np.asarray(size, np.float32), (n,)); L = _crowns.setdefault((kind, fine), [crown(kind, 11 + 7 * i, fine) for i in range(6)]); pick = r.integers(len(L), size=n); C = lin(col)
    for i, (T_, N_, tk) in enumerate(L):
        j = np.nonzero(pick == i)[0]
        if not len(j): continue
        a = r.uniform(0, 6.28, len(j)); ca, sa = np.cos(a)[:, None, None], np.sin(a)[:, None, None]; w = size[j][:, None, None]; zz = (w * r.uniform(.86, 1.18, len(j))[:, None, None]); X = T_[None, ..., 0] * w; Y = T_[None, ..., 1] * w; V = np.stack([P[j, 0][:, None, None] + X * ca - Y * sa, P[j, 1][:, None, None] + X * sa + Y * ca, P[j, 2][:, None, None] + T_[None, ..., 2] * zz], -1).reshape(-1, 3, 3).astype(np.float32)
        Nx, Ny = N_[None, ..., 0], N_[None, ..., 1]; Q = np.stack([Nx * ca - Ny * sa, Nx * sa + Ny * ca, np.broadcast_to(N_[None, ..., 2], (len(j), *N_.shape[:2]))], -1).reshape(-1, 3, 3).astype(np.float32); t = len(T_); c = C[None] * (1 + (r.random((len(j), 1)) - .5) * 2 * light) * (1 + (r.random((len(j), 3)) - .5) * .20); g.v.append(V); g.q.append(Q); g.c.append(np.repeat(np.clip(c, .004, .8), t, 0).astype(np.float32)); g.k.append(np.full(len(V), LEAF, np.int8)); g.r.append(np.repeat(r.random(len(j)), t).astype(np.float32))
        if tk and fine: m = M(); m.lathe(0, 0, -.6, [(tk[0], 0), (tk[0] * .7, tk[1] + .8)], FLAT, O, trunk, 5); put(g, m, P[j, 0], P[j, 1], P[j, 2], 0., sx=size[j], sy=size[j], sz=size[j])


def on(h, xy, off=0.): return np.column_stack([xy, h(xy[:, 0], xy[:, 1]) + off]).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- landmarks, all of our own design
def dome(m, x, y, z, rad, high=.92, col='#8b96a0', n=28, ribs=0, rings=9):
    """A dome of lead, its sheets just visible."""
    t = np.linspace(0, math.pi / 2, rings); P = [(rad * math.cos(q), rad * high * math.sin(q)) for q in t]; m.lathe(x, y, z, P[:-1] + [(.01, P[-1][1])], METAL, O, col, n); return m


def finial(m, x, y, z, k=1.): return m.lathe(x, y, z, [(.34 * k, 0), (.5 * k, .5 * k), (.12 * k, 1.1 * k), (.30 * k, 1.7 * k), (.08 * k, 2.3 * k), (.06 * k, 4.2 * k), (0, 4.4 * k)], METAL, O, '#c9a24a', 8)


def minaret(m, x, y, z, h=62., k=1., stone='#d3ccbd', balconies=2):
    """A slim round tower with balconies and a pointed cap of lead."""
    P = [(2.5 * k, 0), (2.5 * k, h * .16), (1.72 * k, h * .20)]; zs = np.linspace(.58, .76, balconies) if balconies > 1 else [.68]; rr = 1.62 * k
    for i, q in enumerate(zs): P += [(rr, h * q - 1.4 * k), (rr + .95 * k, h * q), (rr + .95 * k, h * q + 1.15 * k), (rr - .12 * k, h * q + 1.2 * k)]; rr -= .12 * k
    P += [(rr, h * .84), (rr + .22 * k, h * .845), (rr + .22 * k, h * .85)]; m.lathe(x, y, z, P, STONE, O, stone, 14); m.lathe(x, y, z, [(rr + .25 * k, h * .85), (.16 * k, h * .985), (0, h)], METAL, O, '#6f7c86', 14); return finial(m, x, y, z + h * .98, .5 * k)


def mosque(k=1., stone='#d3ccbd', lead='#8b96a0', towers=4, court=True, seed=1):
    """A great domed building as a calm silhouette: the main dome on its drum, half domes that lead up to it, small domes at the corners, a court with a row of little domes."""
    m = M(); b = 23.; m.box(-b, b, -b, b, -14, 17, WALL, O, stone, H=17); m.box(-b - .5, b + .5, -b - .5, b + .5, 16.2, 17.2, PLAIN, O, '#dcd5c6'); m.box(-15.5, 15.5, -15.5, 15.5, 17, 24.5, WALL, O, stone, H=24.5)
    for i in range(4):
        t = i * math.pi / 2; c, s = math.cos(t), math.sin(t); dome(m, c * 14.2, s * 14.2, 20.4, 11.6, .80, lead, 24); m.lathe(c * 14.2, s * 14.2, 16.8, [(11.9, 0), (11.9, 3.6)], WALL, O, stone, 24)
        t += math.pi / 4; c, s = math.cos(t), math.sin(t); m.lathe(c * 26, s * 26, 14, [(5.2, 0), (5.2, 4.6), (5.5, 4.8)], WALL, O, stone, 16); dome(m, c * 26, s * 26, 18.8, 5.2, .92, lead, 16); m.lathe(c * 21.0, s * 21.0, 17, [(2.6, 0), (2.6, 11.5), (2.9, 12)], STONE, O, stone, 8); dome(m, c * 21, s * 21, 29, 2.7, 1.1, lead, 10)
    m.lathe(0, 0, 24.3, [(15.2, 0), (15.2, 5.2), (15.8, 5.5), (15.8, 6.0), (14.6, 6.2)], WALL, O, stone, 40); dome(m, 0, 0, 30.4, 14.5, .90, lead, 40, rings=13); finial(m, 0, 0, 43.2, 1.5)
    if court:
        m.box(-b, b, b, b + 40, -14, 9, WALL, O, stone, H=9); [dome(m, x, b + y, 9, 3.6, .9, lead, 12) for x in np.linspace(-b + 4, b - 4, 6) for y in (4, 36)]; [dome(m, x, b + y, 9, 3.6, .9, lead, 12) for y in (12, 20, 28) for x in (-b + 4, b - 4)]
    P = [(-b - 1.5, -b - 1.5), (b + 1.5, -b - 1.5), (-b - 1.5, b + 1.5), (b + 1.5, b + 1.5)][:4 if towers >= 4 else towers]
    for i, (x, y) in enumerate(P): minaret(m, x, y, -10, 80. if i < 2 or towers < 4 else 72., 1.12, stone, 3 if i < 2 else 2)
    m.size = (2 * b * k, 2 * b * k, 45 * k); return m


def small_mosque(stone='#d8cfbd', lead='#8f9aa3'):
    m = M(); m.box(-8, 8, -8, 8, -8, 9, WALL, O, stone, H=9); m.lathe(0, 0, 9, [(7.6, 0), (7.6, 2.4), (7.9, 2.6)], WALL, O, stone, 20); dome(m, 0, 0, 11.6, 7.4, .86, lead, 24); finial(m, 0, 0, 17.8, .7); m.box(-8, 8, -14, -8, -8, 6, WALL, O, stone, H=6); [dome(m, x, -11, 6, 2.5, .8, lead, 10) for x in (-5.2, 0, 5.2)]; minaret(m, 9.6, -7, -6, 38., .78, stone, 1); m.size = (16, 22, 18); return m


def tower(stone='#cbb691', cap='#66777f'):
    """A round watch tower of our own: a broad foot, a belt of blind arches, an open gallery, a crown of battlements and a steep hat."""
    m = M(); m.lathe(0, 0, -10, [(10.2, 0), (9.6, 14), (9.0, 15), (8.7, 46), (9.3, 47.2), (9.3, 48.4), (8.6, 48.8), (8.5, 55), (10.0, 57.4), (10.0, 58.8), (9.4, 59), (9.4, 60)], STONE, O, stone, 40)
    for i in range(16): t = i / 16 * 2 * math.pi; m.beam((math.cos(t) * 8.6, math.sin(t) * 8.6, 49), (math.cos(t) * 8.6, math.sin(t) * 8.6, 53.4), .95, '#dccba8', STONE)
    m.lathe(0, 0, 49, [(7.0, 0), (7.0, 5.5), (9.4, 6.2), (9.4, 7.4)], WALL, O, '#bfa983', 24)
    for i in range(20): t = i / 20 * 2 * math.pi; c, s = math.cos(t), math.sin(t); m.beam((c * 9.6, s * 9.6, 49.4 + .0), (c * 9.6, s * 9.6, 51.6), 1.3, stone, STONE)
    m.lathe(0, 0, 55, [(7.6, 0), (7.6, 4.4), (8.8, 4.8)], WALL, O, stone, 24); m.lathe(0, 0, 59.6, [(9.0, 0), (8.4, 1.0), (4.6, 11.5), (1.1, 21), (.9, 21.4)], METAL, O, cap, 32); m.lathe(0, 0, 81, [(1.2, 0), (1.2, 1.8), (1.6, 2.0), (0, 5.2)], METAL, O, cap, 10); return finial(m, 0, 0, 85.6, .8)


def school(brick='#a4452f'):
    """A great school of red brick on the slope: two wings with corner towers, a middle with a round lantern."""
    m = M(); stone = '#dcc6a4'; m.box(-26, 26, 0, 17, -12, 19, WALL, O, brick, H=19); m.box(-26.4, 26.4, -.4, 17.4, 18.4, 19.4, PLAIN, O, stone)
    for z in (6.2, 12.4): m.box(-26.2, 26.2, -.2, 17.2, z, z + .5, PLAIN, O, stone, top=False)
    for x in (-26, 26): m.box(x - 5, x + 5, -2, 9, -12, 25, WALL, O, brick, H=25); m.box(x - 5.4, x + 5.4, -2.4, 9.4, 24.2, 25.4, PLAIN, O, stone); m.hip(x - 5, x + 5, -2, 9, 25.4, 1.0, .5, slot=O, col='#6b767c'); [m.box(x + a, x + a + 1.2, b, b + 1.2, 25, 28, PLAIN, O, stone) for a in (-5.3, 4.1) for b in (-2.3, 8.1)]
    m.box(-8, 8, -3, 14, -12, 28, WALL, O, brick, H=28); m.box(-8.5, 8.5, -3.5, 14.5, 27.2, 28.6, PLAIN, O, stone); m.lathe(0, 5.5, 28, [(6.8, 0), (6.8, 6.6), (7.3, 6.9), (7.3, 7.5)], WALL, O, brick, 24); m.lathe(0, 5.5, 32.4, [(6.95, 0), (6.95, .4)], PLAIN, O, stone, 24); dome(m, 0, 5.5, 35.4, 7.0, .95, '#7f8b92', 32, rings=11); m.lathe(0, 5.5, 41.6, [(1.2, 0), (1.2, 2.4), (1.6, 2.6), (.2, 4.6), (0, 6)], METAL, O, '#7f8b92', 10)
    m.hip(-21, -8, 0, 17, 19.4, .5, .5, slot=O, col='#a9583c', ridge='x'); m.hip(8, 21, 0, 17, 19.4, .5, .5, slot=O, col='#a9583c', ridge='x'); m.size = (62, 17, 40); return m


def lighthouse(stone='#efe9dc'): m = M(); m.lathe(0, 0, -4, [(4.2, 0), (3.6, 4), (2.6, 22), (3.5, 22.8), (3.5, 24), (1.7, 24.1)], STONE, O, stone, 20); m.lathe(0, 0, 20, [(1.7, 0), (1.7, 3)], GLOW, O, '#ffd79a', 12); m.lathe(0, 0, 23, [(2.2, 0), (0, 2.2)], METAL, O, '#b8412c', 12); return m


def maiden(stone='#e9dfca'):
    """A small house with a tower on a rock in the water."""
    m = M(); m.lathe(0, 0, -3, [(27, 0), (24, 3.6), (22, 4.4), (0, 4.5)], STONE, O, '#8f8674', 22); m.box(-13, 9, -7, 7, 1, 9.5, WALL, O, stone, H=9.5); m.hip(-13, 9, -7, 7, 9.5, .5, .8, slot=O, col='#a5553b'); m.box(3, 13, -5, 5, 1, 21, WALL, O, stone, H=21); m.box(2.2, 13.8, -5.8, 5.8, 20.6, 21.6, PLAIN, O, '#f4eee0'); [m.box(2.2 + i * 2.3, 3.4 + i * 2.3, y, y + .4, 21.6, 22.7, PLAIN, O, '#f4eee0') for i in range(6) for y in (-5.8, 5.4)]
    m.lathe(8, 0, 21, [(4.0, 0), (4.0, 5.2), (4.6, 5.5)], WALL, O, stone, 16); m.lathe(8, 0, 26.4, [(4.7, 0), (3.6, 2.6), (1.2, 5.0), (.7, 7.4), (.25, 13), (0, 15)], METAL, O, '#6e7f86', 18); return m


def arches(L, z=9., w=13., n=13, col='#c4b596', rail='#d6c9ac'):
    """A low stone bridge with round arches along +x, from 0 to L."""
    m = M(); b = L / n
    for i in range(n):
        u0 = i * b; pier = b * .13; r_ = (b - 2 * pier) / 2; c = u0 + b / 2; t = np.linspace(math.pi, 0, 13); A = [(c + r_ * math.cos(q), (z - 2.2) * math.sin(q) ** .8) for q in t]
        for v, s in ((-w / 2, 1), (w / 2, -1)):
            f = lambda *P: m.quad(*(P if s > 0 else P[::-1]), STONE, O, col, [(p[0], p[2], 0) for p in (P if s > 0 else P[::-1])]); f((u0, v, -3), (u0 + pier, v, -3), (u0 + pier, v, z), (u0, v, z)); f((u0 + b - pier, v, -3), (u0 + b, v, -3), (u0 + b, v, z), (u0 + b - pier, v, z))
            for (p, q), (p2, q2) in zip(A[:-1], A[1:]): f((p, v, q), (p2, v, q2), (p2, v, z), (p, v, z))
        for (p, q), (p2, q2) in zip(A[:-1], A[1:]): m.quad((p, w / 2, q), (p2, w / 2, q2), (p2, -w / 2, q2), (p, -w / 2, q), STONE, O, col)
        m.box(u0 - pier, u0 + pier, -w / 2 - 1.4, w / 2 + 1.4, -3, z * .45, STONE, O, col)
    m.quad((0, -w / 2, z), (L, -w / 2, z), (L, w / 2, z), (0, w / 2, z), FLAT, O, '#8f8d88'); [m.box(0, L, v - .3, v + .3, z, z + 1.15, STONE, O, rail) for v in (-w / 2, w / 2)]
    for u in np.arange(b / 2, L, b): [m.beam((u, v, z), (u, v, z + 6.4), .28, '#4c5358') for v in (-w / 2, w / 2)]
    return m


def cables(L, z=17., tall=78., w=12., col='#ece9e2', masts=(.34, .66), n=9):
    """A slim bridge that hangs from two masts by straight ropes, along +x."""
    m = M(); m.box(0, L, -w / 2, w / 2, z - 1.6, z, METAL, O, col); [m.box(0, L, v - .1, v + .1, z, z + 1.2, METAL, O, '#cfd3d4') for v in (-w / 2, w / 2)]
    for f in masts:
        u = L * f; m.lathe(u, 0, -4, [(3.4, 0), (2.7, 8), (1.9, tall * .7), (.7, tall + 4)], METAL, O, col, 14)
        for s in (-1, 1):
            for k in range(n): m.beam((u, 0, tall - 3. - 3.1 * k), (u + s * L * (.028 + (.145 / n) * (k + 1)), 0, z), .42, '#f4f2ec')
    for f in np.arange(.05, .97, .10):
        if min(abs(f - q) for q in masts) > .05: m.lathe(L * f, 0, -4, [(1.7, 0), (1.5, z + 2.6)], METAL, O, '#c4c2bb', 10)
    return m


def hanging(L, z=60., tall=165., w=33., col='#c3c4c8', a=.20, b=.80):
    """The great bridge over the strait: two portals of steel, one curve of cable from shore to shore, along +x."""
    m = M(); sag = lambda f: tall - (tall - z - 5) * (1 - ((f - .5) / (.5 - a)) ** 2) if a <= f <= b else tall - (tall - z) * (abs(f - (a if f < a else b)) / a); m.box(0, L, -w / 2, w / 2, z - 3.2, z, METAL, O, col); m.box(0, L, -w / 2 - 2, w / 2 + 2, z - 1.2, z - .5, METAL, O, '#aeb0b5')
    for f in (a, b):
        u = L * f
        for v in (-w / 2, w / 2): m.box(u - 3.4, u + 3.4, v - 2.6, v + 2.6, -4, z, METAL, O, col); m.box(u - 2.8, u + 2.8, v - 2.2, v + 2.2, z, tall + 2, METAL, O, col)
        for h, t in ((z - 9, 6.), (z + (tall - z) * .5, 5.), (tall - 5, 6.)): m.box(u - 2.2, u + 2.2, -w / 2, w / 2, h, h + t, METAL, O, col)
        m.box(u - 13, u + 13, -w / 2 - 10, w / 2 + 10, -4, 3.5, STONE, O, '#a9a59b')
    F = np.linspace(0, 1, 97)
    for v in (-w / 2, w / 2):
        for p, q in zip(F[:-1], F[1:]): m.beam((L * p, v, sag(p)), (L * q, v, sag(q)), 1.25, col)
        for f in F[1:-1]:
            if sag(f) - z > 1.5: m.beam((L * f, v, z), (L * f, v, sag(f)), .34, col)
    for f in np.r_[np.arange(.02, a - .02, .035), np.arange(b + .03, .99, .035)]: [m.box(L * f - 1.3, L * f + 1.3, v - 1.6, v + 1.6, -8, z - 3, METAL, O, '#b4b3b0') for v in (-w * .28, w * .28)]
    m.sag = sag; return m


def low_bridge(L, w=34., col='#8d9296', shops='#c9b48e'):
    """A broad bridge that lies low on the water: shops and little restaurants under the road, four short towers in its middle where it opens for ships. Along +x."""
    m = M(); a, b = L * .43, L * .57; m.box(0, a, -w / 2, w / 2, 6.6, 8.2, FLAT, O, col); m.box(b, L, -w / 2, w / 2, 6.6, 8.2, FLAT, O, col); m.box(a, b, -w / 2 + 2, w / 2 - 2, 8.4, 9.8, METAL, O, '#7c8790')
    for x0, x1 in ((0, a), (b, L)): m.box(x0, x1, -w / 2 + 1.5, w / 2 - 1.5, 1.2, 6.4, WALL, O, shops, H=6.4, top=False); m.box(x0, x1, -w / 2 - 1.5, w / 2 + 1.5, .6, 1.2, FLAT, O, '#7d7a74'); [m.box(x - 1.2, x + 1.2, -w / 2, w / 2, -4, .8, STONE, O, '#6f6c66') for x in np.arange(x0 + 8, x1, 22)]
    for x in (a, b):
        for v in (-w / 2, w / 2): m.box(x - 4, x + 4, v - 4, v + 4, -4, 17, WALL, O, '#c7ccd0', H=17); m.hip(x - 4, x + 4, v - 4, v + 4, 17, .7, .8, slot=O, col='#5f6f78')
    [m.box(0, L, v - .15, v + .15, 8.2, 9.3, METAL, O, '#5c6a72') for v in (-w / 2, w / 2)]
    for u in np.arange(12, L, 24): [m.beam((u, v, 8.2), (u, v, 17.4), .3, '#4a5258') for v in (-w / 2 + 1, w / 2 - 1)]
    return m


def tv_tower(): m = M(); m.lathe(0, 0, -10, [(13, 0), (7.5, 26), (5.4, 60), (4.6, 180), (5.0, 184), (14, 192), (15.5, 198), (15.5, 206), (12, 212), (12, 219), (8, 224), (4.2, 228), (3.4, 262), (1.6, 264), (1.4, 306), (.5, 340), (0, 341)], GLASS, O, '#d9dcdf', 26); return m


# ---------------------------------------------------------------------------------------------------- on the water
def ferry(L=46.):
    """A passenger ferry of our own design along +x: white decks, a dark green belt, round windows of the bridge, one yellow funnel."""
    m = M(); b = 4.8; S = [(-L * .5, .72), (-L * .42, .96), (0, 1), (L * .34, .95), (L * .44, .66), (L * .5, .12)]
    for (u0, w0), (u1, w1) in zip(S[:-1], S[1:]):
        for q in (-1, 1):
            f = lambda z0, z1, k0, k1, c: m.quad(*[(u0, q * b * w0 * k0, z0), (u1, q * b * w1 * k0, z0), (u1, q * b * w1 * k1, z1), (u0, q * b * w0 * k1, z1)][::1 if q < 0 else -1], METAL, O, c); f(-1, 1.0, .86, .95, '#7a2f24'); f(1.0, 2.5, .95, 1., '#f3f1ea'); f(2.5, 3.0, 1., 1., '#1f6a53')
        m.quad((u0, -b * w0, 3.), (u1, -b * w1, 3.), (u1, b * w1, 3.), (u0, b * w0, 3.), FLAT, O, '#9b7f5e')
    m.quad((-L * .5, b * .72, -1), (-L * .5, -b * .72, -1), (-L * .5, -b * .72, 3), (-L * .5, b * .72, 3), METAL, O, '#f3f1ea'); m.box(-L * .40, L * .36, -b * .86, b * .86, 3, 5.7, WALL, O, '#f6f4ee', H=5.9); m.box(-L * .42, L * .38, -b * .95, b * .95, 5.7, 5.95, PLAIN, O, '#efece2'); m.box(-L * .30, L * .27, -b * .74, b * .74, 5.95, 8.4, WALL, O, '#f6f4ee', H=8.6); m.box(-L * .32, L * .31, -b * .84, b * .84, 8.4, 8.62, PLAIN, O, '#efece2'); m.box(L * .14, L * .26, -b * .5, b * .5, 8.6, 11, WALL, O, '#f6f4ee', H=11.2); m.box(L * .13, L * .275, -b * .58, b * .58, 11, 11.2, PLAIN, O, '#1f6a53')
    m.lathe(-L * .05, 0, 8.6, [(1.55, 0), (1.45, 3.4)], METAL, O, '#e6b23c', 14); m.lathe(-L * .05, 0, 12, [(1.5, 0), (1.42, 1.1), (0, 1.1)], METAL, O, '#26292b', 14); m.beam((L * .10, 0, 8.6), (L * .10, 0, 16.5), .22, '#e9e5da'); m.beam((-L * .46, 0, 3), (-L * .47, 0, 7.4), .16, '#e9e5da'); return m


def cargo(L=170., hull='#27435a', load=True, seed=1):
    """A freighter along +x, with containers or with cranes on an empty deck."""
    m = M(); r = np.random.default_rng(seed); COL = ['#c4452f', '#2f6ea3', '#e0a32e', '#3f8a5f', '#d9d6cc', '#7b3f36', '#3b4f63', '#d2743a', '#6fa3b8']; B = L * .15; H = L * .072; S = [(-L / 2, .80, 1.), (-L * .45, .98, 1.), (L * .28, 1, 1.), (L * .40, .72, 1.12), (L * .47, .34, 1.30), (L * .505, .03, 1.42)]
    for (u0, w0, t0), (u1, w1, t1) in zip(S[:-1], S[1:]):
        for q in (-1, 1):
            f = lambda z0, z1, k0, k1, c: m.quad(*[(u0, q * B / 2 * w0 * k0, H * t0 * z0), (u1 - (L * .012 if u1 > L * .45 else 0) * (1 - z0), q * B / 2 * w1 * k0, H * t1 * z0), (u1, q * B / 2 * w1 * k1, H * t1 * z1), (u0, q * B / 2 * w0 * k1, H * t0 * z1)][::1 if q < 0 else -1], METAL, O, c); f(-.1, .24, .84, .90, '#9c3a2a'); f(.24, 1, .90, 1, hull)
        m.quad((u0, -B / 2 * w0, H * t0), (u1, -B / 2 * w1, H * t1), (u1, B / 2 * w1, H * t1), (u0, B / 2 * w0, H * t0), FLAT, O, '#8a5a48')
    m.quad((-L / 2, B * .4, -1), (-L / 2, -B * .4, -1), (-L / 2, -B * .4, H), (-L / 2, B * .4, H), METAL, O, hull); m.box(-L * .45, -L * .37, -B * .44, B * .44, H, H + L * .115, WALL, O, '#f2f0e8', H=H + L * .118); m.box(-L * .455, -L * .365, -B * .52, B * .52, H + L * .115, H + L * .122, PLAIN, O, '#e6e2d6'); m.box(-L * .485, -L * .455, -B * .13, B * .13, H, H + L * .135, METAL, O, '#d9582e'); m.beam((-L * .40, 0, H + L * .12), (-L * .40, 0, H + L * .165), .5, '#e9e5da')
    if load:
        for u in np.arange(-L * .34, L * .32, 13.2):
            top = int(r.integers(2, 6))
            for v in np.arange(-B * .44, B * .40, 2.56): n = max(1, top - int(r.random() < .3)); [m.box(u, u + 12.4, v, v + 2.46, H + k_ * 2.62, H + k_ * 2.62 + 2.58, METAL, O, COL[r.integers(len(COL))], top=k_ == n - 1) for k_ in range(n)]
    else:
        for u in (-L * .22, L * .02, L * .24): m.box(u - 6, u + 6, -B * .3, B * .3, H, H + 1.6, METAL, O, '#a3b0a4'); m.beam((u + 8, 0, H), (u + 8, 0, H + 17), 1.3, '#dcb23f'); m.beam((u + 8, 0, H + 14), (u - 9, 0, H + 19), .9, '#dcb23f')
    return m


def boat(kind=0, seed=1):
    """A small boat along +x: 0 fishing boat with a wheelhouse, 1 motor boat, 2 sailing boat with its sails up, 3 rowing boat."""
    r = np.random.default_rng(seed); m = M(); L = (11., 9., 10., 5.)[kind]; b = L * .15; hull = [['#f4f2ec', '#2d6f86', '#c8432c', '#3d7d5a'][r.integers(4)], '#f6f5f1', '#f6f5f1', '#e9c14c'][kind]; S = [(-L / 2, .8), (-L * .2, 1), (L * .2, .92), (L * .4, .5), (L * .5, .04)]
    for (u0, w0), (u1, w1) in zip(S[:-1], S[1:]):
        for q in (-1, 1): m.quad(*[(u0, q * b * w0 * .7, -.3), (u1, q * b * w1 * .7, -.3), (u1, q * b * w1, 1.1 + .5 * (u1 > L * .3)), (u0, q * b * w0, 1.1 + .5 * (u0 > L * .3))][::1 if q < 0 else -1], METAL, O, hull)
        m.quad((u0, -b * w0, 1.), (u1, -b * w1, 1.), (u1, b * w1, 1.), (u0, b * w0, 1.), FLAT, O, '#b08a5e')
    m.quad((-L / 2, b * .7, -.3), (-L / 2, -b * .7, -.3), (-L / 2, -b * .8, 1.1), (-L / 2, b * .8, 1.1), METAL, O, hull)
    if kind == 0: m.box(-L * .12, L * .14, -b * .6, b * .6, 1, 3.2, WALL, O, '#f3efe4', H=3.4); m.box(-L * .15, L * .18, -b * .7, b * .7, 3.2, 3.4, PLAIN, O, hull); m.beam((-L * .2, 0, 1), (-L * .2, 0, 6), .14, '#d8cdb6')
    if kind == 1: m.box(-L * .1, L * .2, -b * .7, b * .7, 1, 2.3, GLASS, O, '#31414a')
    if kind == 2: m.beam((L * .06, 0, 1), (L * .06, 0, 14), .16, '#e4e2da'); m.tri([[(L * .03, 0, 1.9), (-L * .42, .5, 2.0), (L * .05, 0, 13.6)], [(L * .10, 0, 12.4), (L * .10, .4, 1.8), (L * .5, 0, 1.6)]], PLAIN, O, '#fbf9f2')
    return m


def quay_wall(g, line, z=2.4, col='#a59c8b', deep=5., road=9., road_col='#a7a29a'):
    """The edge of the water: a wall of stone along a line of points (land on the left of its direction) and a road behind it."""
    L = np.asarray(line, float); d = np.diff(L, axis=0); l = np.hypot(*d.T); n = np.column_stack([-d[:, 1], d[:, 0]]) / l[:, None]; m = M(); nn = np.vstack([n[:1], (n[1:] + n[:-1]) / 2, n[-1:]]); s = np.r_[0, np.cumsum(l)]; I = L + nn * road
    for i in range(len(d)): a, b, c, e = L[i], L[i + 1], I[i + 1], I[i]; m.quad((*b, -deep), (*a, -deep), (*a, z), (*b, z), STONE, O, col, [(s[i + 1], 0, 0), (s[i], 0, 0), (s[i], z + deep, 0), (s[i + 1], z + deep, 0)]); m.quad((*a, z), (*e, z), (*c, z), (*b, z), FLAT, O, road_col)
    put(g, m, 0, 0, 0, 0.)
