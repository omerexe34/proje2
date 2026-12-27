"""Kit 'mardin', small things and far scenery: olive and pomegranate tree, jars, carpets on a rail, copper stand, tea table, donkey, fountain,
lamps, vine pergola; a madrasa and the town on its hill for the distance. Materials and ornaments: kit_mardin_parts.py.
Props stand on z = 0, centre at the origin, front to −y."""
import math
import numpy as np
import backs as BB
from kit_mardin_parts import *  # noqa: F401,F403
from kit_mardin_parts import HONEY, OLD, PALE, courses, patina, rand  # noqa: F401
import kit_mardin_parts as KP
from kit_mardin_parts import (BL, BLOCK, BMASS, BOUG, C, GRAPE, H, HONEY, K, MB, METAL, Mat, OLD, PALE, S, VLEAF, VMASS, _unit, arch_pts, ashlar, block_sides, bunch, cells, clay_pot, copper_goods, crown, cushion,
                              ewer, fbm, frame_rect, fruit, hang_lamp, hang_rug, hewn, jar, k_twig, kettle, kilim, lace, leafmass, mix, mosaic, nseg, paint, pigeon, pointed_arch, rand, sat, sc, step, string, tray, vine_leaf, wall_fountain)

GRASS = [S.leaf('gras_a', '#7f8b45', '#b9b26a', 31, dead=0.15), S.leaf('gras_b', '#5f7a3a', '#9fae5c', 32, dead=0.10)]


# ==================================================================================================== growing things
def bark(name, a='#a3937c', b='#665544', seed=0, scale=1.0):
    """Old bark: grey ridges running up the stem, dark furrows, pale lichen."""
    A, D = C(a), C(b); L = C('#b9b494')

    def f(q):
        s = seed * 17 + 3; w = (q.fbm(3.0, 2, 0.5, s) - 0.5) * 0.10; p = np.column_stack([q.x + w, q.y + w, q.z * 0.10]).astype(np.float32); n = fbm(p, 27 * scale, 4, 0.6, s + 1); fine = fbm(p, 70 * scale, 2, 0.5, s + 2); r = step(n, 0.30, 0.62); c = sc(mix(D, A, r), 0.80 + 0.40 * fine); li = step(q.fbm(5, 4, 0.62, s + 3), 0.60, 0.70) * step(q.fbm(40, 2, 0.5, s + 4), 0.40, 0.55); c = mix(c, L, li * 0.55); c = sc(c, 1 - 0.35 * q.ao); return dict(c=c, h=n * 0.016 + fine * 0.002, rough=0.92)
    return Mat(name, f, avg=A * 0.75, rough=0.92, spec=0.15)


def loft(b, sec, mat, n=12, v0=0.0, v1=1.0, cap0=True, cap1=True, up=(0, 0, 1)):
    """Skin over oval sections sec = [(x, y, z, half width, half height), …] along a bending path. uv: u once around (0.25 underside, 0.75 top),
    v from v0 to v1 along the path."""
    P = np.array([s[:3] for s in sec], float); m = len(P); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); V = v0 + (v1 - v0) * L / L[-1]; sid = b._sid(); R = []; A = 2 * np.pi * np.arange(n) / n
    for i in range(m): d = _unit(P[min(i + 1, m - 1)] - P[max(i - 1, 0)]); e1 = _unit(np.cross(d, up)); e2 = np.cross(d, e1); R.append([P[i] + e1 * sec[i][3] * math.cos(a) + e2 * sec[i][4] * math.sin(a) for a in A])
    for i in range(m - 1):
        for a in range(n): c = (a + 1) % n; b.face((R[i][a], R[i][c], R[i + 1][c], R[i + 1][a]), mat, ((a / n, V[i]), ((a + 1) / n, V[i]), ((a + 1) / n, V[i + 1]), (a / n, V[i + 1])), 0.5, False, sid)
    for on, i in ((cap0, 0), (cap1, m - 1)):
        for a in range(n) if on else (): c = (a + 1) % n; q = (R[i][c], R[i][a], P[i]) if i == 0 else (R[i][a], R[i][c], P[i]); b.face(q, mat, ((a / n, V[i]),) * 3, 0.5, False, sid)


def finer(sec, k=4):
    """The same way of sections with k - 1 more between each two, all on one smooth curve."""
    from scipy.interpolate import PchipInterpolator
    Q = np.array(sec, float); t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q[:, :3], axis=0), axis=1) + 1e-4)]); T = np.concatenate([np.linspace(a, c, k, endpoint=False) for a, c in zip(t[:-1], t[1:])] + [t[-1:]]); return [tuple(r) for r in PchipInterpolator(t, Q)(T)]


def skin(b, sec, mat, n, v0, v1, k=4, net=12, nk=1, cap0=True, cap1=True, up=(0, 0, 1)):
    """Part of an animal: modelled finely for its picture; the net of the game takes the same round form with fewer corners, whole, so that no crease or splinter comes into it."""
    if not KP.HULL.on: return loft(b, finer(sec, k), mat, n, v0, v1, cap0, cap1, up)
    if 'hide' not in KP.BL: q = KP.BL['hide'] = S.flat('hide', '#95877a', 0.9, 0.1, dirt=0); q.only = 'net'; q.out = q.deep = 0.03; q.dens = 1.25; q.exact = True
    loft(b, finer(sec, k), KP.lush(mat), n, v0, v1, cap0, cap1, up); loft(b, finer(sec, nk) if nk > 1 else sec, KP.BL['hide'], net, 0, 1, cap0, cap1, up)


def gnarled(b, path, rad, mat, n=11, nv=9, lobes=0.20, twist=1.6, seed=0):
    """Old stem: its outline has a few strands that wind around the axis."""
    r = np.random.default_rng(seed); ph = r.uniform(0, 6.28, 3); P = np.array(path, float); T = np.linspace(0, 1, len(P)); at = lambda t: np.array([np.interp(t, T, P[:, i]) for i in range(3)])

    def f(u, v): a = 2 * math.pi * u; g = float(np.interp(v, T, rad)) * (1 + lobes * math.sin(3 * a + twist * 6.28 * v + ph[0]) + lobes * 0.5 * math.sin(5 * a - twist * 4 * v + ph[1]) + 0.08 * math.sin(9 * v + ph[2])); return tuple(at(v) + np.array([math.cos(a) * g, math.sin(a) * g, 0]))
    b.sheet(f, n, nv, mat)


def rug(b, f, nu, nv, m):
    """Sheet f(u, v) with a rug picture whose long side runs along u."""
    sid = b._sid(); P = [[f(i / nu, j / nv) for i in range(nu + 1)] for j in range(nv + 1)]
    for j in range(nv):
        for i in range(nu): b.face((P[j][i], P[j][i + 1], P[j + 1][i + 1], P[j + 1][i]), m, [((j + d) / nv, 1 - (i + a) / nu) for a, d in ((0, 0), (1, 0), (1, 1), (0, 1))], 0.5, False, sid)


def tuft(b, x, y, z, k, s=1.0, n=9, seed=0):
    """Dry grass in a joint."""
    r = np.random.default_rng(seed)
    with b.moving(wind=0.15):
        for i in range(n): a = r.normal(0, 0.55); L = s * r.uniform(0.10, 0.24); c = np.array([x + r.normal(0, 0.03 * s), y + r.normal(0, 0.02), z]); t = np.array([math.sin(a), -0.25, math.cos(a)]); w = 0.010 * s; b.face((c - (w, 0, 0), c + (w, 0, 0), c + t * L), GRASS[i % 2], ((0, 0), (1, 0), (0.5, 1)))


def stone_ring(b, r0, r1, h, n, m, top, seed=0, soil='#6b5238', cap=0.10):
    """Round bed of dressed blocks: two staggered courses, a rounded cap course, filled with earth."""
    r = np.random.default_rng(seed); q = 0.022; at = lambda R, t, z: (R * math.cos(t), R * math.sin(t), z)
    for k, (za, zb) in enumerate(((-0.35, (h - cap) * 0.45), ((h - cap) * 0.45, h - cap))):
        for i in range(n):
            a0, a1 = (2 * math.pi * (i + 0.5 * k + d) / n for d in (0, 1)); t = np.linspace(a0, a1, 4); sid = b._sid(); rn = r.random(); d = 0.012 * r.random()
            for j in range(3): b.face((at(r1 + d, t[j], za), at(r1 + d, t[j + 1], za), at(r1 + d, t[j + 1], zb), at(r1 + d, t[j], zb)), m, ((j / 3, 0), ((j + 1) / 3, 0), ((j + 1) / 3, 1), (j / 3, 1)), rn, False, sid)
    b.lathe([(r1 - 0.004, -0.35), (r1 - 0.004, h - cap + 0.01)], BL.setdefault('ringjoint', S.flat('ringjoint', '#7c6a4e', 0.95, 0.2)), 22); R = r1 + 0.05; prof = ((r1 - 0.01, h - cap), (R, h - cap), (R, h - q), (R - q, h), (r0 + q, h), (r0, h - q), (r0, h - cap - 0.02)); N = n - 2
    for i in range(N):
        t = np.linspace(2 * math.pi * i / N, 2 * math.pi * (i + 1) / N, 4); rn = r.random()
        for (ra, za), (rb, zb) in zip(prof[:-1], prof[1:]): sd = b._sid(); [b.face((at(ra, t[j], za), at(ra, t[j + 1], za), at(rb, t[j + 1], zb), at(rb, t[j], zb)), top, ((j / 3, 0), ((j + 1) / 3, 0), ((j + 1) / 3, 1), (j / 3, 1)), rn, False, sd) for j in range(3)]
    b.lathe([(r0 + 0.01, h - 0.12), (r0 * 0.6, h - 0.08), (0, h - 0.06)], BL.setdefault('soil', S.flat('soil', soil, 0.95, 0.30, dirt=0)), 14)


# (olive tree, pomegranate tree and vine pergola: kit_mardin_green.py)
# ==================================================================================================== fountain
def stone_fountain():
    """Street fountain that stands free: a carved pointed niche with spout and basin between little columns, crowned with a stone crest."""
    b = MB('stone_fountain', 65); k = K(65, 'honey', age=0.5); w, d, h = 1.05, 0.40, 2.55; hole = wall_fountain(b, -0.62, 0.14, 1.24, 2.06, -d, k); b.awall(-w, w, 0.0, h, -d, [hole], k.wall, 0.34, k.smooth); block_sides(b, -w, w, -d, d, 0.0, h, k, side=k.wall); b.slab(-w - 0.10, w + 0.10, -d - 0.10, d, -0.35, 0.14, k.big, 0.03, 'b')
    for x in (-w + 0.13, w - 0.13): b.lathe([(0.085, 0.14), (0.092, 0.18), (0.066, 0.23), (0.058, 0.27), (0.054, 1.82), (0.070, 1.84), (0.058, 1.87), (0.092, 1.97), (0.095, 2.02)], k.smooth, 9, x, -d - 0.045); b.slab(x - 0.11, x + 0.11, -d - 0.15, -d, 2.02, 2.09, k.trim, 0.012, 'b')
    b.band(-w + 0.06, w - 0.06, 2.25, 2.45, -d - 0.004, k.carve('vine', 0.20)); zc = crown(b, -w, w, -d, h, k, 'palm', 0.18, 0.16, right=False); b.quad((-w - 0.02, -d - 0.02, zc), (w + 0.02, -d - 0.02, zc), (w + 0.02, d, zc), (-w - 0.02, d, zc), k.trim)
    with b.at(x=-w, y=d, rot=-90): crown(b, 0, 2 * d, 0, h, k, 'palm', 0.18, 0.16, left=False)
    with BB.own(b, 41), b.at(x=w, y=-d, rot=90): crown(b, 0, 2 * d, 0, h, k, 'palm', 0.18, 0.16, right=False)
    P = [(-0.66, 0), (0.66, 0), (0.60, 0.10), (0.44, 0.13), (0.36, 0.26), (0.20, 0.31), (0.12, 0.44), (0, 0.54), (-0.12, 0.44), (-0.20, 0.31), (-0.36, 0.26), (-0.44, 0.13), (-0.60, 0.10)]; b.prism([(x, zc + z) for x, z in P], -d - 0.02, -d + 0.14, k.smooth); b.disc(0, zc + 0.20, 0.135, -d - 0.02, k.carve('rosette', 0.27, 0.022, 2.4), 14, 0.006)
    for x in (-w + 0.02, w - 0.02): b.slab(x - 0.09, x + 0.09, -d - 0.06, -d + 0.12, zc, zc + 0.16, k.trim, 0.015, ''); b.lathe([(0.055, 0), (0.095, 0.07), (0.085, 0.14), (0.03, 0.22), (0, 0.27)], k.smooth, 8, x, -d + 0.03, zc + 0.16)
    ewer(b, 0.80, -d - 0.02, 0.14, k, 0.95, k.copper, 200); pigeon(b, -0.52, -d - 0.40, 0.60, 30, 0.95, True); pigeon(b, 0.28, -d - 0.41, 0.60, 160, 0.9, False); tuft(b, -0.92, -d - 0.12, 0.0, k, 1.1, 9, 5); tuft(b, 1.05, -d - 0.10, 0.0, k, 0.9, 7, 6); b.extras = dict(kind='fountain', light=True); return b


# ==================================================================================================== goods
def clay_jars():
    """What a potter has put down at the kerb: a tall storage jar with a wooden lid, a pale one with a broken lip, a wide pot, a water jug in a wreath of straw, and one that lies on its side in its packing straw."""
    b = MB('clay_jars', 66); k = K(66, 'old'); pale, dark, red = '#d0a67a', '#a2603f', '#b97a52'; wd = S.wood('lid', '#8a6440', 'u', 0.09, 0.5, 3)
    jar(b, -0.46, 0.18, 0, k, 1.18, None, True, red, 0, 40, True, 'kup', [], 3, wd); jar(b, 0.42, 0.30, 0, k, 0.90, None, True, pale, 0, -35, True, 'kup', [(200, 17, 0.036), (262, 9, 0.02)], 4); jar(b, 1.02, 0.02, 0, k, 0.58, None, True, dark, 0, 20, True, 'genis', [(230, 14, 0.026)], 5)
    straw(b, 0.10, -0.34, 0, 0.24, 0.21, 0.055, 1, 16, 0.10); jar(b, 0.10, -0.34, 0.012, k, 0.60, None, True, pale, 0, 215, True, 'testi', [(190, 20, 0.02)], 6)
    with b.at(x=-1.10, y=-0.10, z=0.226, rot=24, ry=-96): jar(b, 0, 0, -0.34, k, 0.72, None, True, dark, 0, 35, True, 'kup', [(20, 26, 0.055), (95, 12, 0.028)], 7)
    straw(b, -1.52, -0.30, 0, 0.21, 0.24, 0.07, 2, 22); tuft(b, 0.72, 0.16, 0, k, 1.0, 8, 7); tuft(b, -0.82, 0.14, 0, k, 0.9, 8, 8); b.extras = dict(kind='prop'); return b


def _one(name, seed):
    """One place of the row of jars on the road: at most 0.95 m long, for they stand 1.1 m apart (smash: … props, in the units of the model)."""
    b = MB(name, seed); b.extras = dict(kind='prop'); return b, K(66, 'old')


def jar_tall(): b, k = _one('jar_tall', 81); jar(b, 0, 0, 0, k, 1.12, None, True, '#b97a52', 0, 55, True, 'kup', [(215, 18, 0.04)], 11); straw(b, -0.02, -0.02, 0, 0.36, 0.33, 0.06, 3, 14, 0.17); return b
def jar_jug(): b, k = _one('jar_jug', 82); straw(b, 0, 0, 0, 0.33, 0.29, 0.07, 4, 18, 0.13); jar(b, 0, 0, 0.014, k, 0.82, None, True, '#d0a67a', 0, 200, True, 'testi', [(150, 22, 0.024)], 12); return b
def jar_wide(): b, k = _one('jar_wide', 83); jar(b, 0, 0, 0, k, 0.74, None, True, '#a2603f', 0, 65, True, 'genis', [(195, 15, 0.034), (300, 9, 0.02)], 13); return b


def jar_lying():
    b, k = _one('jar_lying', 84)
    with b.at(x=0.06, y=0.02, z=0.256, rot=18, ry=-96): jar(b, 0, 0, -0.40, k, 0.86, None, True, '#c08a5e', 0, 40, True, 'kup', [(15, 28, 0.065), (100, 12, 0.03)], 14)
    straw(b, -0.36, -0.13, 0, 0.23, 0.29, 0.075, 5, 22); return b


def jar_pair(): b, k = _one('jar_pair', 85); jar(b, 0.17, 0.10, 0, k, 0.66, None, True, '#b97a52', 0, 120, True, 'kup', [(240, 14, 0.026)], 15); jar(b, -0.20, -0.12, 0, k, 0.50, None, True, '#a2603f', 0, 240, True, 'testi', None, 16); straw(b, -0.02, -0.02, 0, 0.40, 0.30, 0.045, 6, 14); return b


def carpet_rail():
    """Rugs of our own patterns over a wooden rail, more of them rolled and folded beside it."""
    b = MB('carpet_rail', 67); k = K(67); z = 1.42; pm = S.wood('rail_v', '#8a6743', 'v', 0, 0.5, 4); pu = S.wood('rail_u', '#94704a', 'u', 0, 0.5, 5)
    for x in (-1.55, 0.02, 1.55): b.tube([(x, 0, 0), (x, 0, z - 0.03)], [0.045, 0.036], pm, 7); [b.tube([(x, s * 0.30, 0), (x, 0, 0.62)], 0.026, pm, 5) for s in (-1, 1)]
    b.tube([(-1.78, 0, z), (1.78, 0, z)], 0.038, pu, 7, True)
    for i, (x, w, dr, s) in enumerate(((-1.42, 0.66, 1.05, 0), (-0.70, 0.62, 0.92, 1), (0.10, 0.68, 1.10, 2), (0.86, 0.62, 0.98, 3))): hang_rug(b, x, x + w, 0, z + 0.035, k, s, dr, 0.45, 0.045, 7, 0.10)
    for i, (x, y, h, lean) in enumerate(((1.88, -0.12, 1.12, 5), (2.04, 0.02, 0.98, 9), (1.98, -0.28, 0.86, 3))):
        with b.at(x=x, y=y, ry=-lean): loft(b, [(0, 0, 0, 0.066, 0.066), (0, 0, 0.02, 0.071, 0.071), (0, 0, h * 0.5, 0.069, 0.069), (0, 0, h, 0.071, 0.071), (0, 0, h + 0.010, 0.050, 0.050)], kilim(4 + i), 10, up=(1, 0, 0), cap0=False); [b.lathe([(0.071, h * t), (0.075, h * t + 0.012), (0.071, h * t + 0.024)], k.rope, 10) for t in (0.25, 0.75)]
    zz = 0.06; b.slab(-2.48, -1.82, -0.30, 0.24, 0, 0.06, pu, 0.01, '')
    for i in range(5): d = 0.075 + 0.02 * (i % 2); a = 0.02 * ((i * 7) % 3); b.slab(-2.44 + a, -1.86 - a * 0.7, -0.27 + a * 0.6, 0.21, zz, zz + d, S.cloth(f'kl_fold{i}', *(('#8f2d22', '#e6c88c'), ('#233f5f', '#d9b36a'), ('#b5532d', '#f0e2c0'), ('#5a2230', '#d69a45'), ('#2f5a4c', '#ecd9ac'))[i], 'stripe', 9, along='v'), 0.026, 'u' if i == 4 else ''); zz += d - 0.002
    b.quad((-2.42, -0.24, zz - 0.004), (-1.87, -0.24, zz - 0.004), (-1.87, 0.20, zz - 0.004), (-2.42, 0.20, zz - 0.004), kilim(7)); b.extras = dict(kind='prop'); return b


def copper_stand():
    """Coppersmith's table with a rack for the large trays."""
    b = MB('copper_stand', 68); k = K(68); copper_goods(b, 0, -0.05, 0, k, 5, 1.9); pm = k.pole
    for x in (-1.02, 1.02): b.tube([(x, 0.34, 0), (x, 0.30, 1.98)], [0.036, 0.030], pm, 6)
    b.tube([(-1.22, 0.30, 1.94), (1.22, 0.30, 1.94)], 0.028, k.beam, 6, True); b.tube([(-1.02, 0.31, 1.18), (1.02, 0.31, 1.18)], 0.018, k.beam, 5)
    for x, r, m in ((-0.66, 0.31, k.copper), (0.02, 0.36, k.brass), (0.70, 0.29, k.copper)): tray(b, x, 0.25, 1.94 - r - 0.10, r, k, m, 18, 83); b.tube([(x - 0.05, 0.27, 1.94 - 0.14), (x, 0.29, 1.95), (x + 0.05, 0.27, 1.94 - 0.14)], 0.006, k.rope, 3)
    for x, s in ((-1.13, 0.9), (1.13, 0.85)): ewer(b, x, 0.28, 1.44, k, s, k.tin if x < 0 else k.copper, 200); b.tube([(x, 0.30, 1.94), (x, 0.28, 1.44 + 0.42 * s)], 0.005, k.rope, 3)
    kettle(b, -1.18, -0.36, 0, k, 0.24, k.copper, 14); kettle(b, 1.22, -0.30, 0, k, 0.20, k.tin, 12); ewer(b, 0.86, -0.62, 0, k, 1.25, k.copper, 20, 10); tray(b, -0.72, -0.44, 0.27, 0.26, k, k.brass, 16, 70, 12); b.extras = dict(kind='prop'); return b


def tavla():
    """Open backgammon board seen from above."""
    if 'tavla' not in BL:
        from PIL import Image, ImageDraw
        w, h = 256, 192; im = Image.new('RGB', (w, h), '#7a4a2a'); d = ImageDraw.Draw(im)
        for s in range(2):
            x0 = 8 + s * (w // 2); W = w // 2 - 16; d.rectangle([x0, 8, x0 + W, h - 8], fill='#c99a62')
            for i in range(6): a = x0 + W * i / 6; e = W / 6; c = ('#5b2f1c', '#e7cfa0')[i % 2]; g = ('#5b2f1c', '#e7cfa0')[(i + 1) % 2]; d.polygon([(a + 1, 8), (a + e - 1, 8), (a + e / 2, 84)], fill=c); d.polygon([(a + 1, h - 8), (a + e - 1, h - 8), (a + e / 2, h - 84)], fill=g)
            for i, j, n, c in ((0, 0, 4, '#f3ead6'), (5, 1, 3, '#2a1c16'), (3, 1, 3, '#f3ead6'), (2, 0, 2, '#2a1c16')):
                for q in range(n): r = W / 13; cx = x0 + W * (i + .5) / 6; cy = 8 + r + q * 2 * r if j == 0 else h - 8 - r - q * 2 * r; d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c, outline='#4a2c1a')
        a = np.asarray(im, np.float32) / 255; BL['tavla'] = S.printed('tavla', np.dstack([lin(a), np.ones(a.shape[:2], np.float32)]), 0.08, 0.5, lod=1.5)
    return BL['tavla']


def stool(b, x, y, k, w=0.34, h=0.34, rot=0, seat=True, seed=0):
    """Low wooden stool: four legs, rungs, a seat of woven straw (seat=False: a plank)."""
    wv = BL.setdefault('ks_v', S.wood('ks_v', '#7d4f2e', 'v', 0, 0.35, 6)); wu = BL.setdefault('ks_u', S.wood('ks_u', '#85552f', 'u', 0, 0.35, 7)); a = w / 2; st = BL.setdefault('straw', S.cloth('straw', '#c9a767', '#a98247', 'check', 11))
    with b.at(x=x, y=y, rot=rot):
        for sx in (-1, 1):
            for sy in (-1, 1): b.tube([(sx * a * 1.04, sy * a * 1.04, 0), (sx * a * 0.94, sy * a * 0.94, h)], [0.017, 0.020], wv, 6)
        for z, q in ((h * 0.36, 1.0), (h - 0.03, 0.95)): [b.tube([(-a * q, s * a * q, z), (a * q, s * a * q, z)], 0.012, wu, 4) for s in (-1, 1)]; [b.tube([(s * a * q, -a * q, z + 0.02), (s * a * q, a * q, z + 0.02)], 0.012, wu, 4) for s in (-1, 1)]
        if seat: cushion(b, 0, 0, h - 0.025, w * 0.98, w * 0.98, 0.05, st, 0, 4)
        else: b.slab(-a - 0.02, a + 0.02, -a - 0.02, a + 0.02, h - 0.005, h + 0.025, wu, 0.008, '')


def tea_table():
    """Low table with a copper tray, tea in tulip glasses, stools around it and an open backgammon board."""
    b = MB('tea_table', 69); k = K(69); wv = BL.setdefault('ks_v', S.wood('ks_v', '#7d4f2e', 'v', 0, 0.35, 6)); zt = 0.44
    for i in range(6): a = i * math.pi / 3 + 0.2; [b.tube([(0.25 * math.cos(a + s * 0.45), 0.25 * math.sin(a + s * 0.45), 0), (0.25 * math.cos(a - s * 0.45), 0.25 * math.sin(a - s * 0.45), zt - 0.01)], 0.013, wv, 5) for s in (-1, 1)]
    tray(b, 0, 0, zt, 0.40, k, k.copper, 22, 0); b.face([(0.37 * math.cos(-t * math.pi / 7), 0.37 * math.sin(-t * math.pi / 7), zt - 0.003) for t in range(14)], k.copper, rnd=0.5); tea = S.flat('tea', '#a33a12', 0.12, 0.05, dirt=0, spec=1.4, emit=0.10); gl = S.flat('teaglass', '#d9d4c8', 0.10, 0.03, dirt=0, spec=1.6); pl = S.flat('saucer', '#f2ede2', 0.3, 0.02, dirt=0, spec=0.8); rd = S.flat('saucer_r', '#b8322a', 0.3, 0.02, dirt=0, spec=0.8)
    def glass(x, y, z): b.lathe([(0.028, 0.0), (0.056, 0.012)], pl, 10, x, y, z); b.lathe([(0.056, 0.012), (0.062, 0.015), (0.050, 0.012), (0, 0.008)], rd, 10, x, y, z); b.lathe([(0.019, 0.010), (0.029, 0.034), (0.030, 0.046), (0.023, 0.074), (0.025, 0.090)], tea, 8, x, y, z); b.lathe([(0.025, 0.090), (0.030, 0.112), (0.027, 0.112), (0.022, 0.092), (0, 0.092)], gl, 8, x, y, z)
    for x, y in ((-0.24, -0.10), (0.06, -0.26), (0.26, 0.04), (-0.05, 0.25)): glass(x, y, zt + 0.012)
    b.lathe([(0.055, 0), (0.095, 0.03), (0.105, 0.075), (0.080, 0.115), (0.050, 0.130), (0.052, 0.14), (0.02, 0.155), (0.016, 0.175), (0, 0.185)], k.brass, 12, 0.02, 0.02, zt + 0.01); b.tube([(-0.075, 0.02, zt + 0.06), (-0.13, 0.02, zt + 0.09), (-0.16, 0.02, zt + 0.15)], [0.016, 0.011, 0.008], k.brass, 6); b.tube([(0.10, 0.02, zt + 0.115), (0.165, 0.02, zt + 0.11), (0.165, 0.02, zt + 0.05), (0.11, 0.02, zt + 0.045)], 0.008, k.brass, 5)
    b.lathe([(0.030, 0), (0.048, 0.02), (0.050, 0.05), (0.044, 0.05), (0.03, 0.045), (0, 0.055)], pl, 9, 0.17, -0.17, zt + 0.012); r = np.random.default_rng(1); [b.box(0.17 + x - 0.010, 0.17 + x + 0.010, -0.17 + y - 0.010, -0.17 + y + 0.010, zt + 0.055 + 0.01 * (i % 2), zt + 0.075 + 0.01 * (i % 2), pl, 'b') for i, (x, y) in enumerate(r.uniform(-0.025, 0.025, (5, 2)))]
    stool(b, -0.82, 0.02, k, 0.34, 0.33, 14); stool(b, 0.80, 0.22, k, 0.34, 0.34, -20); stool(b, 0.10, 0.80, k, 0.34, 0.34, 5); stool(b, 0.62, -0.58, k, 0.36, 0.30, -8, False)
    with b.at(x=0.62, y=-0.58, z=0.327, rot=-8): b.slab(-0.27, 0.27, -0.19, 0.19, 0, 0.035, BL['ks_u'], 0.006, 'u'); b.quad((-0.264, -0.184, 0.0355), (0.264, -0.184, 0.0355), (0.264, 0.184, 0.0355), (-0.264, 0.184, 0.0355), tavla())
    b.extras = dict(kind='prop', light=True); return b


def fur(name, eyes=(), a='#95877a', dark='#4a3d35', pale='#dccfbd'):
    """Coat of a donkey. uv.v says which part it is (0–1 body from the tail, 1–2 neck, 2–3 head, 3–4 legs from the top): pale belly, muzzle and
    rings round the eyes, a dark line along the back with a cross on the shoulders."""
    A, D, P = C(a), C(dark), C(pale)

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; n = q.fbm(3.5, 3, 0.6, 1); w = (q.fbm(14, 3, 0.6, 2) - 0.5); hair = q.fbm((70, 70, 26), 3, 0.6, 3); top = np.abs((u - 0.75 + 0.5) % 1 - 0.5); low = np.abs(u - 0.25); body, neck, head, leg = v < 1, (v >= 1) & (v < 2), (v >= 2) & (v < 3), v >= 3; c = sc(A, 0.80 + 0.40 * n)
        k = np.where(body, step(low + w * 0.10, 0.21, 0.10), 0) + np.where(neck, step(low + w * 0.1, 0.13, 0.04) * 0.6, 0) + np.where(head, step(v - 2 + w * 0.10, 0.60, 0.74), 0) + np.where(leg, step(np.abs(u - 0.5) + w * 0.1, 0.30, 0.42) * 0.45 + step(v - 3 + w * 0.2, 0.25, 0.0) * 0.0, 0)
        for e in eyes: k = np.maximum(k, step(np.linalg.norm(q.P - np.asarray(e, np.float32), axis=1) + w * 0.03, 0.062, 0.036))
        c = mix(c, P, k * 0.88); d = np.where(body | neck, step(top + w * 0.012, 0.030, 0.017), 0); d = np.maximum(d, np.where(body, step(np.abs(v - 0.80) + w * 0.03, 0.026, 0.013) * step(top, 0.27, 0.20), 0)); d = np.maximum(d, np.where(leg, step(v - 3, 0.62, 0.95) * 0.45 + step(np.sin((v - 3) * 62 + w * 9), 0.55, 0.9) * step(np.abs(v - 3.5), 0.22, 0.12) * 0.40, 0)); d = np.maximum(d, np.where(head, step(v - 2, 0.955, 0.985) * 0.55, 0)); c = mix(c, D, d * 0.85); c = sc(c, (0.80 + 0.42 * hair) * (1 - 0.30 * q.ao)); return dict(c=c, h=hair * 0.004 + n * 0.002, rough=0.9)
    return Mat(name, f, avg=A * 0.8, rough=0.9, spec=0.15, soft=0.05)


def donkey():
    """Friendly grey donkey with woven saddle bags, blue beads on the halter; it looks at whoever comes down the street."""
    b = MB('donkey', 72); k = K(72)
    for i in (0, 1): kilim(i).dens = 1.7
    at = lambda S0, x: [float(np.interp(-x, [-s[0] for s in S0], [s[i] for s in S0])) for i in range(5)]
    body = [(0.680, 0, 0.99, 0.035, 0.050), (0.655, 0, 0.965, 0.105, 0.125), (0.585, 0, 0.925, 0.175, 0.205), (0.44, 0, 0.895, 0.215, 0.245), (0.22, 0, 0.855, 0.232, 0.262), (-0.02, 0, 0.840, 0.240, 0.275), (-0.24, 0, 0.865, 0.225, 0.268), (-0.42, 0, 0.895, 0.185, 0.235), (-0.53, 0, 0.925, 0.130, 0.170), (-0.59, 0, 0.945, 0.060, 0.085)]
    A, B_ = np.array([-0.790, -0.055, 1.445]), np.array([-1.005, -0.335, 1.085]); d = _unit(B_ - A); e1 = _unit(np.cross(d, (0, 0, 1))); upv = np.cross(e1, d); hs = [(0.0, 0.048, 0.055), (0.09, 0.082, 0.096), (0.26, 0.094, 0.128), (0.46, 0.079, 0.108), (0.66, 0.061, 0.080), (0.82, 0.062, 0.071), (0.93, 0.060, 0.064), (1.0, 0.040, 0.042)]; H_ = [(*(A + (B_ - A) * t - upv * (h - 0.06) * 0.62), w, h) for t, w, h in hs]
    def hp(t, u, g=1.0): T_ = [s[0] for s in hs]; c = [np.interp(t, T_, [s[i] for s in H_]) for i in range(5)]; a = 2 * math.pi * u; return np.array(c[:3]) + e1 * c[3] * g * math.cos(a) - upv * c[4] * g * math.sin(a)      # point on the head: t along it, u round it (0.25 underside, 0.5 street side, 0.75 forehead)
    ey = [hp(0.30, u, 1.0) for u in (0.585, 0.915)]; coat = fur('donkeyfur', ey); dk = S.flat('donkeydark', '#3a2f29', 0.9, 0.15, dirt=0); horn = S.flat('hoof', '#4a4038', 0.6, 0.25); inn = S.flat('earin', '#d8bfa8', 0.9, 0.12, dirt=0)
    with b.at(rot=0):
        skin(b, body, coat, 32, 0.0, 0.999, net=14); skin(b, ([(-0.24, 0, 0.925, 0.150, 0.225), (-0.32, 0, 0.985, 0.132, 0.212), (-0.44, -0.005, 1.085, 0.108, 0.180), (-0.58, -0.020, 1.215, 0.090, 0.150), (-0.70, -0.038, 1.330, 0.080, 0.122), (-0.79, -0.050, 1.415, 0.070, 0.098)]), coat, 28, 1.0, 1.999, net=12, cap0=False); skin(b, H_, coat, 30, 2.0, 2.999, net=12)
        for x, y, P in ((-0.40, -0.115, [(-0.38, 0.93, 0.085, 0.170), (-0.395, 0.74, 0.074, 0.110), (-0.41, 0.58, 0.054, 0.066), (-0.405, 0.42, 0.041, 0.047), (-0.41, 0.36, 0.036, 0.041), (-0.41, 0.24, 0.029, 0.033), (-0.41, 0.13, 0.034, 0.039), (-0.43, 0.065, 0.034, 0.038)]), (-0.40, 0.115, [(-0.38, 0.93, 0.085, 0.170), (-0.435, 0.68, 0.066, 0.092), (-0.48, 0.43, 0.041, 0.047), (-0.485, 0.36, 0.036, 0.041), (-0.485, 0.22, 0.029, 0.033), (-0.485, 0.13, 0.034, 0.039), (-0.505, 0.065, 0.034, 0.038)]),
                        (0.48, -0.115, [(0.42, 0.92, 0.085, 0.180), (0.45, 0.74, 0.080, 0.140), (0.475, 0.60, 0.058, 0.090), (0.525, 0.48, 0.042, 0.058), (0.545, 0.41, 0.037, 0.048), (0.525, 0.28, 0.030, 0.035), (0.505, 0.14, 0.035, 0.040), (0.480, 0.065, 0.034, 0.039)]), (0.48, 0.115, [(0.42, 0.92, 0.085, 0.180), (0.40, 0.74, 0.080, 0.140), (0.41, 0.60, 0.058, 0.090), (0.455, 0.48, 0.042, 0.058), (0.470, 0.41, 0.037, 0.048), (0.440, 0.28, 0.030, 0.035), (0.415, 0.14, 0.035, 0.040), (0.390, 0.065, 0.034, 0.039)])):
            skin(b, [(X, y, z, w, h) for X, z, w, h in P], coat, 20, 3.0, 3.999, 3, 8, 1, False, False, (1, 0, 0)); X = P[-1][0]; loft(b, [(X, y, 0.070, 0.038, 0.043), (X - 0.012, y, 0.035, 0.045, 0.052), (X - 0.022, y, 0.0, 0.050, 0.060)], horn, 16, up=(1, 0, 0), cap1=False)
        # ears, mane, tail
        for sg, lean, tip in ((-1, 0.42, 0.05), (1, 0.30, -0.02)):             # e1 points away from the street
            o = A + e1 * 0.052 * sg + upv * 0.035 - d * 0.01; ax = _unit(np.array([0, 0, 1.0]) + e1 * sg * lean - d * (0.18 + tip)); fw = _unit(d * (1, 1, 0) + e1 * sg * 0.25); sd = _unit(np.cross(fw, ax)); fw = np.cross(ax, sd); L = 0.285
            def ear(u, v, sg_=1): x = 2 * u - 1; w = 0.058 * math.sin(math.pi * (0.16 + 0.84 * v ** 0.85)) ** 0.85; return tuple(o + ax * L * v - sd * x * w * sg_ + fw * (0.050 * abs(x) ** 1.6 * (1 - v) ** 0.5 - 0.02 * v * v))
            b.sheet(lambda u, v: tuple(np.array(ear(u, v, 1)) + fw * 0.012), 5, 6, inn); b.sheet(lambda u, v: ear(u, v, -1), 5, 6, BL.setdefault('earfur', S.flat('earfur', '#8b7d70', 0.9, 0.2, dirt=0)))
            for q in (-1, 1): E_ = [np.array(ear(0.5 + 0.5 * q, t)) + fw * 0.006 for t in np.linspace(0.0, 1, 7)]; b.tube(E_[:5], [0.010, 0.011, 0.011, 0.010, 0.010], BL['earfur'], 5); b.tube(E_[4:], [0.010, 0.010, 0.006], dk, 5)
        mn = [(-0.20, 0, 1.140), (-0.32, 0, 1.195), (-0.46, -0.008, 1.285), (-0.58, -0.022, 1.380), (-0.70, -0.040, 1.470), (-0.775, -0.050, 1.520)]; r = np.random.default_rng(3); T_ = np.linspace(0, 1, len(mn)); mp = lambda t: np.array([np.interp(t, T_, [m[i] for m in mn]) for i in range(3)])
        with b.moving(wind=0.05):
            N = 22; hh = [(0.034 + 0.046 * math.sin(math.pi * min(1, i / N * 1.12 + 0.10)) + 0.013 * r.random()) * min(1, 0.25 + 4 * i / N) for i in range(N + 1)]; pt = [mp(i / N) for i in range(N + 1)]; nn = [_unit(np.cross(mp(min(1, i / N + 0.08)) - mp(max(0, i / N - 0.08)), (0, -1, 0))) for i in range(N + 1)]; nn = [q if q[2] > 0 else -q for q in nn]; mane = KP.keen(S.flat('mane', '#40342c', 0.9, 0.35, dirt=0), 0.12)      # a brush of short upright hair
            for i in range(N):
                p, q = pt[i], pt[i + 1]; a, c = p + nn[i] * hh[i], q + nn[i + 1] * hh[i + 1]
                for s in (-1, 1): b.face((p + (0, s * 0.022, -0.03), q + (0, s * 0.022, -0.03), c + (0, s * 0.006, 0), a + (0, s * 0.006, 0)), mane, None, 0.5, flip=s < 0)
                b.face((a + (0, -0.006, 0), c + (0, -0.006, 0), c + (0, 0.006, 0), a + (0, 0.006, 0)), mane)
            for i in range(5): p = A + upv * 0.10 + e1 * 0.018 * (i - 2); w = e1 * 0.013; tp = p + d * (0.09 + 0.03 * r.random()) + upv * 0.012 - np.array([0, 0, 0.02]); b.face((p + w, p - w, tp), dk, flip=np.cross(-2 * w, tp - p) @ (-d + np.array([0, -1, 0])) < 0)
        with b.moving(wind=lambda p: 0.25 * np.clip((1.0 - p[2]) / 0.5, 0, 1)): b.tube([(0.66, 0, 1.03), (0.725, -0.01, 0.97), (0.745, -0.02, 0.82), (0.740, -0.035, 0.66)], [0.026, 0.022, 0.016, 0.014], coat if False else BL['earfur'], 6); b.blob(0.738, -0.040, 0.565, 0.034, 0.034, 0.115, dk, 4, 0.35, 7, 5)
        # face
        eye = S.flat('donkeyeye', '#160f0b', 0.06, 0.02, dirt=0, spec=2.2); wh = S.flat('glint', '#ffffff', 0.2, 0, dirt=0, emit=1.0)
        for c, sg in zip(ey, (-1, 1)): o = _unit(e1 * sg + upv * 0.25); b.blob(*(c + o * 0.001), 0.021, 0.021, 0.021, eye, 1, 0.0, 9, 6); g = c + o * 0.0235 + upv * 0.008 - d * 0.004 + np.array([0, -0.002, 0]); b.blob(*g, 0.0052, 0.0052, 0.0052, wh, 1, 0.0, 5, 4); b.tube([c + o * 0.012 - d * 0.026 + upv * 0.004, c + o * 0.021 - d * 0.012 + upv * 0.018, c + o * 0.021 + d * 0.010 + upv * 0.018, c + o * 0.012 + d * 0.026 + upv * 0.004], [0.004, 0.0065, 0.0065, 0.004], dk, 4)
        for u in (0.60, 0.90): c = hp(0.945, u, 0.97); b.blob(*c, 0.012, 0.010, 0.016, dk, 2, 0.1, 6, 5)
        b.tube([hp(t, u, 1.012) for t, u in ((0.72, 0.440), (0.80, 0.415), (0.90, 0.400), (0.985, 0.385))], [0.003, 0.004, 0.004, 0.003], dk, 3)
        # halter with blue beads
        lt = S.flat('strap', '#9c3b2c', 0.8, 0.15); bd = S.flat('bead', '#1f5fc0', 0.12, 0.05, dirt=0, spec=1.6); bw = S.flat('beadw', '#f3f0ea', 0.2, 0.02, dirt=0, spec=1.0); ring = lambda t, us, g=1.05: [hp(t, u, g) for u in us]; b.tube(ring(0.60, np.linspace(0, 1, 13)[:-1]), 0.008, lt, 4, closed=True); b.tube([hp(0.60, 0.50, 1.05), hp(0.42, 0.50, 1.04), hp(0.22, 0.52, 1.04), hp(0.08, 0.60, 1.06)], 0.008, lt, 4); b.tube(ring(0.14, np.linspace(0.44, 1.06, 9), 1.06), 0.008, lt, 4)
        for i, u in enumerate(np.linspace(0.56, 0.94, 7)): b.blob(*hp(0.155, u, 1.10), 0.0135, 0.0135, 0.0135, bd, 1, 0.0, 6, 5)
        c = hp(0.17, 0.75, 1.10); q = hp(0.36, 0.75, 1.06); b.tube([c, q], [0.004, 0.004], lt, 3); b.blob(*(q + upv * 0.012), 0.024, 0.024, 0.024, bd, 1, 0.0, 8, 5); b.blob(*(q + upv * 0.030 + (0, -0.010, 0)), 0.011, 0.011, 0.011, bw, 1, 0.0, 6, 4)
        b.tube([hp(0.60, 0.25, 1.08), hp(0.60, 0.25, 1.08) + (0.06, 0.0, -0.14), (-0.66, -0.15, 0.80), (-0.50, -0.215, 0.80), (-0.36, -0.245, 0.98), (-0.26, -0.20, 1.10)], 0.009, k.rope, 4)
        # woven collar with tassels and a bell
        q0, q1 = np.array([-0.415, -0.004, 1.062]), np.array([-0.475, -0.010, 1.118]); loft(b, [(*q0, 0.118, 0.194), (*q0, 0.126, 0.202), (*q1, 0.118, 0.189), (*q1, 0.110, 0.180)], kilim(6), 16, cap0=False, cap1=False); d_ = _unit(q1 - q0); s_ = _unit(np.cross(d_, (0, 0, 1))); u_ = np.cross(s_, d_)
        for i, a in enumerate(np.linspace(-0.95, 0.95, 7)):
            p = q0 + d_ * 0.03 + s_ * 0.126 * math.sin(a) - u_ * 0.200 * math.cos(a); c_ = S.flat(*(('ts_r', '#b8322a'), ('ts_b', '#23588c'), ('ts_y', '#e0a93a'))[i % 3], 0.9, 0.15, dirt=0)
            if i == 3: b.lathe([(0.0, -0.075), (0.030, -0.070), (0.026, -0.040), (0.018, -0.012), (0, -0.004)], k.brass, 9, *(p + d_ * 0.02))
            else:
                with b.moving(wind=0.15): b.lathe([(0.018, -0.105), (0.016, -0.050), (0.009, -0.026), (0.012, -0.014), (0, 0.004)], c_, 6, *(p + d_ * 0.015))
        # blanket and saddle bags
        def over(x, a, g=0.016): c = at(body, x); t = 2 * math.pi * a; return np.array([x, (c[3] + g) * math.cos(t), c[2] - (c[4] + g) * math.sin(t)])
        b.sheet(lambda u, v: tuple(over(0.36 - 0.58 * (1 - u) + 0.0, 0.415 + 0.67 * v, 0.014 + 0.006 * math.sin(u * 11) * abs(2 * v - 1))), 7, 12, kilim(2)) if False else None
        def blanket(u, v): return tuple(over(-0.24 + 0.62 * u, 0.42 + 0.66 * v, 0.016 + 0.007 * math.sin(u * 12 + 1) * abs(2 * v - 1) ** 2))
        b.sheet(blanket, 7, 14, kilim(1)); r = np.random.default_rng(9)
        for i in range(13): p = np.array(blanket((i + 0.5) / 13, 0.0)); b.quad(p + (-0.010, 0, -0.045), p + (0.010, 0, -0.045), p + (0.012, 0, 0.005), p + (-0.012, 0, 0.005), k.rope)
        x0, x1, z0, z1 = -0.17, 0.31, 0.54, 0.97; m = kilim(0)
        def bag(u, v): e = max(0.0, math.sin(math.pi * u)) ** 0.45 * max(0.0, math.sin(math.pi * (0.03 + 0.86 * v))) ** 0.55; x = x0 + (x1 - x0) * (u + 0.03 * math.sin(6.28 * u) * (1 - v)); return (x, -0.262 - 0.115 * e, z0 + (z1 - z0) * v - 0.03 * math.sin(math.pi * u) * (1 - v))
        b.sheet(bag, 9, 8, m); b.sheet(lambda u, v: (x0 - 0.012 + (x1 - x0 + 0.024) * u, -0.250 - 0.075 * math.sin(math.pi * min(1, 0.16 + 0.75 * (1 - v))) * max(0.0, math.sin(math.pi * u)) ** 0.3 - 0.022, 0.80 + 0.21 * v), 7, 4, kilim(3))
        for i, x in enumerate(np.linspace(x0 + 0.03, x1 - 0.03, 6)):
            p = np.array(bag((x - x0) / (x1 - x0), 0.02)); c_ = S.flat(*(('ts_r', '#b8322a'), ('ts_b', '#23588c'), ('ts_y', '#e0a93a'))[i % 3], 0.9, 0.15, dirt=0)
            with b.moving(wind=0.18): b.tube([p, p + (0, -0.004, -0.030)], [0.006, 0.010], c_, 5); b.lathe([(0.017, -0.105), (0.015, -0.055), (0.009, -0.032), (0.012, -0.022), (0, -0.012)], c_, 6, *p)
        # rolled rug and a bunch of greens on top
        with b.at(x=0.36, y=0.02, z=1.205, ry=-90): loft(b, [(0, 0, 0, 0.055, 0.055), (0, 0, 0.012, 0.078, 0.078), (0, 0, 0.34, 0.076, 0.076), (0, 0, 0.62, 0.078, 0.078), (0, 0, 0.632, 0.052, 0.052)], kilim(4), 11, up=(1, 0, 0)); [b.lathe([(0.079, t), (0.083, t + 0.012), (0.079, t + 0.024)], k.rope, 11) for t in (0.14, 0.46)]
    b.extras = dict(kind='animal'); return b


LAMPS = ('#f0951e', '#159a94', '#e0481e', '#2f5fd6', '#f2ad2c', '#4aa33c', '#c03f8e')


def hanging_lamps():
    """Rack of a lamp seller: glass lanterns in many colours on an iron frame."""
    b = MB('hanging_lamps', 70); k = K(70); X = 1.12; zt = 2.18; ir = k.iron
    for x in (-X, X): b.tube([(x, 0, 0), (x, 0, zt)], 0.022, ir, 6); [b.tube([(x, s * 0.34, 0.012), (x, s * 0.16, 0.10), (x, 0, 0.42)], 0.015, ir, 5) for s in (-1, 1)]; b.lathe([(0.022, 0), (0.045, 0.03), (0.045, 0.06), (0.015, 0.11), (0, 0.16)], k.brass, 8, x, 0, zt)
    b.tube([(-X, 0, zt - 0.05), (X, 0, zt - 0.05)], 0.018, ir, 6); b.tube([(X * math.cos(t), 0, zt - 0.05 + 0.36 * math.sin(t)) for t in np.linspace(math.pi, 0, 13)], 0.014, ir, 5)
    for s in (-1, 1): b.tube([(s * (0.46 + 0.20 * (1 - t) * math.cos(t * 9)), 0, zt + 0.10 + 0.13 * (1 - t) * math.sin(t * 9)) for t in np.linspace(0, 0.95, 14)], 0.009, ir, 4)
    for i, (x, dr, s) in enumerate(((-0.88, 0.16, 1.25), (-0.54, 0.52, 1.05), (-0.20, 0.22, 1.45), (0.16, 0.72, 1.15), (0.50, 0.26, 1.10), (0.86, 0.46, 1.40))): hang_lamp(b, x, 0, zt - 0.06, k, mosaic(LAMPS[i]), s, dr, 1.0, 10, (k.copper, k.brass)[i % 2])
    hang_lamp(b, 0.0, 0.0, zt + 0.30, k, mosaic(LAMPS[6]), 0.9, 0.12, 0.6, 8, k.brass); b.extras = dict(kind='prop', light=True); return b


def lamp_string():
    """Seven lanterns on a rope between two poles of its own, 6 m apart, with feet of stone: the lamp seller shows them along the pavement. z = 0: the paving."""
    b = MB('lamp_string', 71); k = K(71); L = 6.0; zt = 3.02; pt = lambda t: (-L / 2 + L * t, 0.0, zt - 0.44 * 4 * t * (1 - t)); pm = S.wood('ls_pole', '#8a6743', 'v', 0, 0.55, 4); b.tube([pt(i / 18) for i in range(19)], 0.011, k.rope, 4)
    for s in (-1, 1):
        x = s * L / 2; b.slab(x - 0.20, x + 0.20, -0.20, 0.20, -0.30, 0.17, k.trim, 0.03, ''); b.slab(x - 0.13, x + 0.13, -0.13, 0.13, 0.17, 0.30, k.smooth, 0.025, ''); b.tube([(x, 0, 0.28), (x + 0.02 * s, 0, 1.6), (x + 0.05 * s, 0, zt + 0.10)], [0.052, 0.046, 0.038], pm, 8, True)
        b.lathe([(0.050, 0), (0.062, 0.02), (0.062, 0.06), (0.030, 0.10), (0, 0.13)], k.brass, 8, x + 0.05 * s, 0, zt + 0.08); [b.lathe([(0.058, 0), (0.058, 0.05)], k.iron, 8, x, 0, q) for q in (0.34, 1.05)]; b.tube([(x + 0.04 * s, 0, zt - 0.02), (x - 0.10 * s, 0, zt + 0.03), pt(0 if s < 0 else 1)], 0.012, k.iron, 5)
        for q in (0, 1, 2): b.lathe([(0.047, 0), (0.054, 0.010), (0.047, 0.020)], k.rope, 8, x + 0.04 * s, 0, zt - 0.13 + q * 0.02)
    with b.moving(wind=lambda p: 0.10 * np.clip((zt - 0.45 - p[2]) / 0.5, 0, 1)):
        for i in range(7): x, y, z = pt((i + 0.5) / 7); hang_lamp(b, x, y, z, k, mosaic(LAMPS[(i * 3) % 7]), 1.15 + 0.25 * (i % 2), 0.08 + 0.10 * (i % 3), 0.9, 9, (k.copper, k.brass)[i % 2])
    b.extras = dict(kind='prop', wall=L, light=True); return b


def linen(name, a, b, w, h, pattern='stripe', n=6, edge=None, soft=0.35):
    """Washed cloth of w x h metres: its pattern runs over the whole piece, all round a sewn hem with its seam, below two woven lines (edge)."""
    m = S.cloth(name, a, b, pattern, n, soft=soft); g = m.f; A, E = S.C(a), S.C(edge or b)

    def f(q):
        o = dict(g(q)); u, v = q.uv[:, 0] * w, q.uv[:, 1] * h; side = np.minimum(u, w - u); c = o['c']
        if edge:
            for lo, hi in ((0.115, 0.150), (0.170, 0.182)): c = S.mix(c, E, S.step(np.abs(v - (lo + hi) / 2), (hi - lo) / 2 + 0.003, (hi - lo) / 2 - 0.003) * 0.9)
        hem = np.maximum(S.step(v, 0.048, 0.044), S.step(side, 0.020, 0.017)); c = S.mix(c, S.mix(c, A, 0.35) * 0.93, hem); seam = np.maximum(S.step(np.abs(v - 0.048), 0.006, 0.002), S.step(np.abs(side - 0.020), 0.005, 0.002) * 0.7); o['c'] = S.sc(c, 1 - 0.30 * seam); o['h'] = o['h'] + 0.0012 * hem; return o
    m.f = f; return m


def _hung(b, line, s, w, h, m, seed, deep=0.055, wind=0.5, waves=2.0, nv=3):
    """A cloth on a washing line: pegged at its upper corners and in the middle, between the pegs it sinks, soft folds run down from them and open towards the hem (KP.drape). line(t): the rope at t metres."""
    r = np.random.default_rng(seed + 300); ph, q = r.uniform(0, 6), r.uniform(0.9, 1.1); pegs = max(2, int(round(w / 0.55)) + 1); nu = max(5, int(round(w * 8)))
    def f(u, v):
        d = 1 - v; p = line(s + w * u); sink = 0.030 * abs(math.sin(math.pi * u * (pegs - 1))) * (1 - 0.6 * d); o = deep * (0.18 + 0.95 * d ** 0.8) * (math.sin(u * w * 6.28 * waves * q + ph + 0.5 * d) + 0.22 * math.sin(u * w * 6.28 * waves * 1.7 + ph * 1.7 + 1.5 * d)) + 0.16 * d * d
        return (p[0] + o, p[1] + 0.02 * math.sin(ph + 5 * u) * d, p[2] - sink - h * d + 0.025 * math.sin(u * 6 + ph) * d)
    with b.moving(wind=lambda p: wind * float(np.clip((line(s)[2] - p[2]) / 1.2, 0, 1))): KP.drape(b, f, nu, nv, m)
    for i in range(pegs):
        p = line(s + 0.03 + (w - 0.06) * i / (pegs - 1)); b.box(p[0] - 0.016, p[0] + 0.016, p[1] - 0.011, p[1] + 0.011, p[2] - 0.055, p[2] + 0.030, BL.setdefault('peg', S.wood('peg', '#c79f63', 'v', 0, 0.4, 3)), 'b')


def washing_cross():
    """The washing of the quarter, from a wall to a pole at the edge of the street: striped sheets, pillow cases, towels, a woven cloth, all in folds. Origin: riding line, paving."""
    b = MB('washing_cross', 74); k = K(74); ya, yb, z1, z0 = 5.95, -1.95, 5.95, 5.35; L = ya - yb; line = lambda t: np.array([0.0, ya - t, z1 + (z0 - z1) * t / L - 0.34 * 4 * (t / L) * (1 - t / L)]); pm = S.wood('ls_pole', '#8a6743', 'v', 0, 0.55, 4)
    b.tube([line(L * i / 16) for i in range(17)], 0.008, k.rope, 4); b.tube([(0, yb, 0.25), (0, yb, 2.8), (0, yb - 0.02, z0 + 0.12)], [0.058, 0.050, 0.042], pm, 8, True); b.slab(-0.21, 0.21, yb - 0.21, yb + 0.21, -0.30, 0.16, k.trim, 0.03, ''); b.slab(-0.14, 0.14, yb - 0.14, yb + 0.14, 0.16, 0.30, k.smooth, 0.025, '')
    b.lathe([(0.052, 0), (0.064, 0.02), (0.064, 0.05), (0, 0.09)], k.iron, 8, 0, yb - 0.02, z0 + 0.10); b.box(-0.05, 0.05, ya - 0.05, ya + 0.05, z1 - 0.07, z1 + 0.07, k.iron, 'b')
    s = 0.55
    for i, (w, h, q) in enumerate(((1.45, 1.22, ('#eee9dd', '#6f94b8', 'stripe', 7)), (0.55, 0.72, ('#f3efe6', '#e4dece', 'stripe', 14, '#5d83a8')), (0.62, 1.02, ('#c9603f', '#f0dcb8', 'stripe', 6)), (1.30, 1.15, ('#f3efe6', '#e2dbcb', 'stripe', 13, '#b9554a')), (0.52, 0.70, ('#f1eadb', '#b9554a', 'check', 7)), (0.60, 0.98, ('#e8d6b4', '#a8793f', 'stripe', 9)))): _hung(b, line, s, w, h, linen(f'wa_{i}', q[0], q[1], w, h, *q[2:]), i, 0.052, 0.5, 2.0 if w > 1 else 2.3); s += w + (0.10, 0.07, 0.13)[i % 3]
    b.extras = dict(kind='cross', ends=[yb, ya], clear=3.9); return b


# ==================================================================================================== far scenery
def far_wall(name, seed=0, pal=HONEY, lit=0.22, floor=3.1, bay=2.3):
    """House fronts for the distance: courses of stone, rows of arched windows with pale frames, a few lamps lit. uv in metres (0, 0 = lower left)."""
    P = np.array([lin(x) for x in pal]); avg = P.mean(0)

    def f(q):
        s = seed * 31 + 3; u, v = q.uv[:, 0], q.uv[:, 1]; r = q.rnd; d, r1, _, _ = courses(u + 9 * r, v, 1.1, 0.52, 0.035, 0.6, None, s); n = q.fbm(0.9, 5, 0.62, s + 1); fine = q.fbm(5, 3, 0.6, s + 2); tone_ = P[(r * len(P) * 0.9999).astype(int)]; c = sc(tone_, (0.84 + 0.22 * r1) * (0.76 + 0.44 * n) * (0.94 + 0.12 * fine)); c = sc(c, 1 - 0.22 * step(d, 0.03, 0.0)); has = u >= 0
        fl = np.floor(v / floor); cl = np.floor(u / bay); k = rand((fl * 131 + cl * 17 + (r * 997).astype(int) * 7).astype(int), seed=s + 5); k2 = rand((fl * 37 + cl * 91 + (r * 991).astype(int) * 3).astype(int), seed=s + 6); x = np.abs((u / bay) % 1 - 0.5) * bay; y = (v / floor) % 1 * floor; w = 0.36 + 0.14 * k2; zt = 2.05; arch = np.where(y < zt, x, np.hypot(x, (y - zt) * 1.05)); win = (y > 0.85) & (k > 0.16) & has
        fr = win & (arch < w + 0.17) & (y < zt + w + 0.4); op = win & (arch < w) & (y > 0.95); c = mix(c, sc(np.broadcast_to(C('#efe5d0'), (q.n, 3)), 0.85 + 0.2 * n), fr * 0.75); on = k2 > 1 - lit; dark = mix(C('#3a3029'), C('#5c4a3c'), k); c = np.where(op[:, None], dark, c); c = np.where((win & (y > 0.70) & (y < 0.86) & (x < w + 0.24))[:, None], C('#e6d9bd'), c); band = has & (v % floor > floor - 0.20); c = mix(c, C('#e6d8b8') * 0.95, band * 0.6)
        c, dd = patina(q, c, 0.5, s, -50.0); em = np.where((op & on)[:, None], C('#ffb45e') * 0.85, 0.0).astype(np.float32); return dict(c=c, h=np.where(op, -0.05, 0.0) + n * 0.02, paint=0.5 * (~op), rough=0.92, emit=em)
    return Mat(name, f, avg=avg * 0.85, rough=0.92, spec=0.15)


def far_house(b, x, y, z, w, d, h, m, k, r, deep=6.0, roof='flat'):
    """One stacked house: front and left side with windows, roof parapet, sometimes a room, dome, tank or washing on the roof."""
    t = r.random(); b.face([(x, y, z), (x + w, y, z), (x + w, y, z + h), (x, y, z + h)], m, [(0.2, 0), (0.2 + w, 0), (0.2 + w, h), (0.2, h)], t); b.face([(x, y + d, z), (x, y, z), (x, y, z + h), (x, y + d, z + h)], m, [(0.3, 0), (0.3 + d, 0), (0.3 + d, h), (0.3, h)], t); b.quad((x + w, y, z), (x + w, y + d, z), (x + w, y + d, z + h), (x + w, y, z + h), k.wall, t)
    b.quad((x, y + d, z - deep), (x + w, y + d, z - deep), (x + w, y, z - deep), (x, y, z - deep), k.wall, t); b.quad((x + w, y, z - deep), (x + w, y + d, z - deep), (x + w, y + d, z), (x + w, y, z), k.wall, t); b.quad((x, y, z - deep), (x + w, y, z - deep), (x + w, y, z), (x, y, z), k.wall, t); b.quad((x, y + d, z - deep), (x, y, z - deep), (x, y, z), (x, y + d, z), k.wall, t); b.quad((x, y, z + h), (x + w, y, z + h), (x + w, y + d, z + h), (x, y + d, z + h), k.roof, t)
    b.box(x - 0.14, x + w + 0.14, y - 0.18, y + 0.24, z + h - 0.22, z + h + 0.52, k.trim, 'b'); b.box(x - 0.14, x + 0.22, y + 0.24, y + d, z + h - 0.22, z + h + 0.52, k.trim, 'bf')


def far_arches(b, x0, x1, y, z, h, n, k, dark):
    """Open gallery: dark back, arches in front of it."""
    w = (x1 - x0) / n; b.quad((x0, y - 0.03, z), (x1, y - 0.03, z), (x1, y - 0.03, z + h), (x0, y - 0.03, z + h), dark); b.awall(x0, x1, z, z + h + 0.3, y - 0.45, [(x0 + w * i + 0.22, x0 + w * (i + 1) - 0.22, z, z + h, (w - 0.44) / 2, arch_pts, 0.42) for i in range(n)], k.wall, 0.42, k.smooth, n=6); b.quad((x0 - 0.05, y - 0.45, z + h + 0.3), (x1 + 0.05, y - 0.45, z + h + 0.3), (x1 + 0.05, y, z + h + 0.3), (x0 - 0.05, y, z + h + 0.3), k.trim); b.quad((x0, y, z), (x0, y - 0.45, z), (x0, y - 0.45, z + h + 0.3), (x0, y, z + h + 0.3), k.wall)


def cypress(b, x, y, z, h, seed=0):
    m = BL.setdefault('cypress', leafmass('cypress', ('#33502d', '#41622f', '#2b4527', '#4c6c36'), 0.30, 5)); b.lathe([(h * 0.05, 0), (h * 0.105, h * 0.14), (h * 0.115, h * 0.34), (h * 0.085, h * 0.62), (h * 0.045, h * 0.86), (0.0, h)], m, 7, x, y, z)


def bush(b, x, y, z, r, seed=0): b.blob(x, y, z, r, r * 0.85, r * 0.72, BL.setdefault('farbush', leafmass('farbush', ('#5d6f3a', '#76874a', '#48592f', '#8b9858'), 0.40, 6)), seed, 0.30, 8, 5)


def grove(name, seed=0):
    """Slope of the hill: pale rock and dry grass, dry-stone terrace walls along the contour, olive trees and bushes as dark round dots."""
    A, B_, G1, G2 = C('#c9b186'), C('#a48d62'), C('#6f7a45'), C('#4f5f35'); W_ = C('#e2d0a6')

    def f(q):
        s = seed; n = q.fbm(0.35, 5, 0.62, s); fine = q.fbm(4, 3, 0.6, s + 1); z = q.z + 1.1 * (q.fbm(0.16, 3, 0.6, s + 2) - 0.5); t = (z / 1.75) % 1; wall = step(t, 0.70, 0.76) * step(n, 0.30, 0.42); c = mix(np.broadcast_to(B_, (q.n, 3)), np.broadcast_to(A, (q.n, 3)), step(n, 0.35, 0.65)); c = mix(c, G1 * 0.95, step(q.fbm(0.8, 4, 0.6, s + 3), 0.50, 0.66) * 0.55); c = mix(c, W_ * 0.92, wall * 0.75); c = sc(c, (0.78 + 0.45 * fine) * (1 - 0.35 * step(t, 0.12, 0.0) * step(n, 0.30, 0.42)))
        f1, e, r, _ = cells((q.P * (1, 0.6, 1)).astype(np.float32), 1.45, 0.75, s + 4); R = 0.30 + 0.28 * r; d = f1 + 0.22 * (q.fbm(2.4, 3, 0.6, s + 5) - 0.5); on = (r > 0.32); tr = step(d, R + 0.05, R - 0.04) * on; sh = step(d, R + 0.42, R) * on; c = sc(c, 1 - 0.35 * sh); g = mix(np.broadcast_to(G2, (q.n, 3)), np.broadcast_to(G1, (q.n, 3)), r); g = sc(g, 0.55 + 0.75 * q.fbm(3.2, 3, 0.6, s + 6) + 0.25 * step(d, R, 0.0)); c = mix(c, g, tr); return dict(c=c, h=0.12 * tr + 0.10 * wall + 0.02 * fine, paint=0.25 * (1 - tr), rough=0.95)
    return Mat(name, f, avg=(A + B_) * 0.42, rough=0.95, spec=0.1)


def hill_town_far():
    """The town on its slope for the distance: 28 houses in six terraces on a rocky hill, 40 m wide, 25 m high. Left front corner at the origin,
    street of the lowest row at z = 0; it goes 6 m further down. Domes, galleries, cypresses and lit windows."""
    b = MB('hill_town_far', 81); k = K(81, 'honey', age=0.5); mats = [far_wall('farw_a', 1), far_wall('farw_b', 2, PALE, 0.25, 3.2, 2.1), far_wall('farw_c', 3, OLD, 0.16, 3.0, 2.6)]; r = np.random.default_rng(16); dark = S.flat('fardark', '#4a3a2c', 0.95, 0.2); rows = [(0.0, 0.0, 0.0, 40.0), (3.9, 4.6, 0.8, 39.0), (8.0, 9.0, 3.0, 37.4), (11.9, 13.2, 6.0, 34.5), (15.4, 17.2, 9.5, 30.8), (18.6, 21.0, 13.6, 27.0)]
    for j, (z, y, a, e) in enumerate(rows):
        n = max(2, int(round((e - a) / (6.6 - 0.35 * j)))); w = 1 + (r.random(n) - 0.5) * 0.55; X = a + np.concatenate([[0], np.cumsum(w)]) / w.sum() * (e - a)
        for i in range(n):
            x, W_ = X[i], X[i + 1] - X[i]; gap = 0.0 if r.random() < 0.6 else 0.5; dy = r.uniform(-0.9, 0.9); dz = r.uniform(-0.35, 0.45); h = (6.4 if r.random() < 0.55 else 3.5) + r.uniform(0, 0.4); m = mats[int(r.integers(3))]; W_ -= gap; far_house(b, x, y + dy, z + dz, W_, 5.2, h, m, k, r); zt = z + dz + h; q = r.random()
            if q < 0.34: u = x + W_ * r.uniform(0.35, 0.6); ww = min(W_ * 0.42, 3.0); far_house(b, u, y + dy + 1.7, zt, ww, 3.2, 2.7, m, k, r, 0.0)
            elif q < 0.55: dome(b, x + W_ * 0.5, y + dy + 2.4, zt, min(1.7, W_ * 0.3), k, None, 12)
            elif q < 0.68: b.box(x + W_ * 0.6, x + W_ * 0.6 + 1.1, y + dy + 1.6, y + dy + 2.6, zt + 0.4, zt + 1.4, k.white, 'b')
            if h > 5 and r.random() < 0.36 and W_ > 4.4: far_arches(b, x + 0.5, x + W_ - 0.5, y + dy, z + dz + 3.2, 2.2, 3, k, dark)
            if r.random() < 0.30: cypress(b, x + W_ + gap / 2, y + dy - 0.55, z + dz - 0.6, r.uniform(3.4, 5.4))
            elif r.random() < 0.35: bush(b, x + W_ * r.random(), y + dy - 0.5, z + dz + 0.1, r.uniform(0.7, 1.2), int(r.integers(99)))
    # the rock between and behind the houses
    rk = grove('far_rock', 82); rk.dens = 0.9; prof = [(-1.6, -7.0), (0.9, -1.6), (4.0, 4.4), (8.6, 8.6), (13.0, 12.4), (17.0, 15.8), (21.5, 19.4), (25.5, 22.6)]; nx = 14; J = r.uniform(-1, 1, (nx + 1, len(prof)))
    def hill(u, v): i = int(round(u * nx)); j = int(round(v * (len(prof) - 1))); y, z = prof[j]; c = (2 * u - 1); half = 20.3 - max(0, z) * 0.36; return (20.0 + c * half + (0.4 + 1.3 * abs(c) ** 6) * J[i, j], y + 0.5 * J[i, j] + 5.5 * abs(c) ** 3, z - (2.0 + max(0, z) * 0.95) * abs(c) ** 5 + 0.45 * J[i, j])
    b.sheet(hill, nx, len(prof) - 1, rk); [bush(b, *hill(i / nx, j / 7), r.uniform(0.8, 1.5), i * 9 + j) for i, j in ((0, 2), (1, 4), (13, 3), (14, 1), (12, 5), (3, 6), (11, 6), (6, 7), (9, 7), (2, 5), (13, 4), (0, 1), (0, 3), (0, 4), (0, 5), (1, 5), (0, 6), (1, 7), (14, 3), (14, 5))]; [cypress(b, *hill(i / nx, j / 7), 4.6) for i, j in ((1, 3), (5, 7), (10, 7), (13, 2), (8, 7))]
    for x, y, z, q in ((2.0, -1.4, -5.6, 1.5), (7.5, -1.2, -5.2, 1.1), (12.5, -1.6, -5.8, 1.7), (18.0, -1.2, -5.4, 1.2), (24.5, -1.5, -5.7, 1.6), (31.0, -1.3, -5.3, 1.3), (36.5, -1.4, -5.6, 1.5)): bush(b, x, y, z, q, int(x))
    b.extras = dict(kind='far', wall=40.0); return b


def madrasa_far():
    """Old school of stars on the ridge, only for the distance: carved gate, gallery, ribbed stone dome on a drum, a smaller dome. 30 m wide, 17 m high."""
    b = MB('madrasa_far', 83); k = K(83, 'pale', age=0.5); m = far_wall('farw_m', 4, PALE, 0.12, 4.4, 3.4); r = np.random.default_rng(4); dark = S.flat('fardark', '#4a3a2c', 0.95, 0.2); deep = 7.0
    far_house(b, 0.0, 1.2, 0, 10.6, 9.0, 6.6, m, k, r, deep); far_house(b, 17.4, 1.2, 0, 12.6, 9.0, 6.6, m, k, r, deep); far_arches(b, 0.7, 9.9, 1.2, 0.6, 3.9, 4, k, dark); far_arches(b, 18.3, 29.3, 1.2, 0.6, 3.9, 5, k, dark)
    # gate block with a deep pointed niche in carved frames
    x0, x1, h = 10.4, 17.6, 10.6; p = pointed_arch(12.0, 16.0, 5.0, 3.0, 12); b.awall(x0, x1, -deep, h, 0, [(12.0, 16.0, 0.0, 8.0, 3.0, pointed_arch, 1.7)], k.wall, 1.7, k.smooth); b.face([(12.0, 1.7, 0), (16.0, 1.7, 0)] + [(q[0], 1.7, q[1]) for q in p[::-1]], k.wall); b.quad((x0, 9, -deep), (x0, 0, -deep), (x0, 0, h), (x0, 9, h), k.wall); b.quad((x1, 0, -deep), (x1, 9, -deep), (x1, 9, h), (x1, 0, h), k.wall); b.quad((x0, 0, h), (x1, 0, h), (x1, 9, h), (x0, 9, h), k.roof)
    door = pointed_arch(13.1, 14.9, 2.3, 1.1, 8); b.face([(13.1, 1.66, 0), (14.9, 1.66, 0)] + [(q[0], 1.66, q[1]) for q in door[::-1]], k.doorc); b.vouss(door, 0.35, 1.66, 0.08, k.trim, 11); b.vouss(p, 0.50, 0, 0.10, k.trim, 17)
    for o, w_, pat in ((0.75, 0.55, 'star'), (1.38, 0.32, 'rope')): b.sweep([(12.0 - o, 0.0), (12.0 - o, 8.9 + o * 0.5), (16.0 + o, 8.9 + o * 0.5), (16.0 + o, 0.0)], [(0, 0), (0, 0.12), (w_, 0.12), (w_, 0)], 0, k.trim, mats=[None, k.carve(pat, w_, 0.03, 0.7), None])
    b.cornice(x0, x1, 0, h - 0.5, [(0, 0), (0.25, 0.1), (0.4, 0.4), (0.4, 0.7), (0, 0.75)], k.trim)
    for i in range(9): a = x0 + 0.1 + i * 0.8; b.prism([(a, h + 0.2), (a + 0.6, h + 0.2), (a + 0.6, h + 0.6), (a + 0.3, h + 1.0), (a, h + 0.6)], 0.0, 0.35, k.trim)
    # ribbed dome on a drum with windows; smaller dome left
    def ribbed_dome(x, y, z, R, hd, hh, n):
        N = n * 4; prof = [(1.0, 0.0), (1.03, 0.14), (1.0, 0.32), (0.90, 0.52), (0.72, 0.71), (0.48, 0.86), (0.24, 0.95), (0.03, 1.0)]; b.box(x - R * 1.15, x + R * 1.15, y - R * 1.15, y + R * 1.15, z - 0.2, z + 0.7, k.wall, 'bu'); b.lathe([(R * 1.04, 0.7), (R * 1.04, hd - 0.35), (R * 1.13, hd - 0.2), (R * 1.13, hd), (R, hd)], k.wall, 24, x, y, z)
        def f(u, v): j = int(round(v * 7)); a = 2 * math.pi * u; q = abs((u * n) % 1 - 0.5) * 2; rr = R * prof[j][0] * (1 - 0.085 * q ** 2.5 * (1 if j < 7 else 0)); return (x + rr * math.cos(a), y + rr * math.sin(a), z + hd + hh * prof[j][1])
        b.sheet(f, N, 7, hewn('far_dome', 85, 0.35, PALE, joints=False, vary=0.08)); b.lathe([(0.16, 0), (0.09, 0.2), (0.17, 0.42), (0.05, 0.66), (0.0, 1.3)], k.brass, 7, x, y, z + hd + hh)
        for i in range(10): a = 2 * math.pi * (i + 0.5) / 10; q = b.at(x=x, y=y, z=z, rot=math.degrees(a)); q.__enter__(); w_ = R * 0.10; b.face([(-w_, -R * 1.045, 1.15), (w_, -R * 1.045, 1.15)] + [(s, -R * 1.045, zz) for s, zz in arch_pts(-w_, w_, hd - 0.95, w_, 6)[::-1]], dark); q.__exit__(None, None, None)
    ribbed_dome(23.6, 5.6, 6.6, 3.7, 2.7, 4.5, 16); ribbed_dome(5.3, 6.0, 6.6, 2.1, 1.7, 2.4, 12); [cypress(b, x, y, -0.4, h_) for x, y, h_ in ((-0.9, 0.6, 7.2), (30.8, 1.0, 8.4), (32.0, 2.4, 6.0), (10.0, -0.9, 5.2))]; [bush(b, x, -0.6, 0.0, s, int(x)) for x, s in ((3.0, 0.9), (19.4, 1.1), (27.5, 0.9))]
    b.extras = dict(kind='far', wall=30.0); return b


PROPS = dict(donkey=donkey, stone_fountain=stone_fountain, clay_jars=clay_jars, jar_tall=jar_tall, jar_jug=jar_jug, jar_wide=jar_wide, jar_lying=jar_lying, jar_pair=jar_pair, carpet_rail=carpet_rail, copper_stand=copper_stand, tea_table=tea_table, hanging_lamps=hanging_lamps, lamp_string=lamp_string, washing_cross=washing_cross)
