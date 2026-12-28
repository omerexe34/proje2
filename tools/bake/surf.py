"""Surface materials as plain functions of a point: plaster, masonry, wood, metal, tiles, glass, cloth, leaves, paving, printed pictures.

A material gets a sample set q (q.P position in metres, q.N normal, q.uv, q.rnd one random number per face, q.ao darkness of corners 0..1,
q.edge worn outer edges 0..1, q.up metres to a ledge above, q.u / q.v metres along and up the face) and returns a dict:
  c (n, 3) linear colour · h height in metres (relief) · paint 0..1 how far the game may re-colour it · rough · emit (n, 3) · a coverage
"""
import math, os
import numpy as np
from look import lin, ROOT
from noise import fbm, cells, rand, step, courses

TEX = os.path.join(ROOT, 'assets', 'textures')


class Mat:
    def __init__(s, name, f, avg='#8a8378', rough=0.8, metal=0.0, spec=0.3, coat=0.0, soft=0.0, cut=False, bump=1.0):
        s.name = name; s.f = f; s.avg = lin(avg) if isinstance(avg, str) else np.asarray(avg, np.float32); s.rough = rough; s.metal = metal; s.spec = spec; s.coat = coat; s.soft = soft; s.cut = cut; s.bump = bump


class Q:
    """A set of surface points handed to a material."""
    def __init__(s, P, N, NG, uv, rnd, ao, edge, up):
        s.P, s.N, s.NG, s.uv, s.rnd, s.ao, s.edge, s.up = P, N, NG, uv, rnd, ao, edge, up; s.n = len(P); s.x, s.y, s.z = P[:, 0], P[:, 1], P[:, 2]; flat = np.abs(NG[:, 2]) > 0.995; t = np.column_stack([-NG[:, 1], NG[:, 0], np.zeros(s.n, np.float32)]); L = np.linalg.norm(t, axis=1, keepdims=True); t = np.where(flat[:, None], np.array([[1, 0, 0]], np.float32), t / np.maximum(L, 1e-6)); b = np.cross(NG, t); s.u = (P * t).sum(1); s.v = (P * b).sum(1)
    def fbm(s, scale=1.0, oct=4, gain=0.55, seed=0, loc=(0, 0, 0), ridged=False, P=None): return fbm(s.P if P is None else P, scale, oct, gain, seed, loc, ridged)
    def plane(s, k=1.0, l=1.0): return np.column_stack([s.u * k, s.v * l]).astype(np.float32)


def mix(a, b, t):
    t = np.clip(np.asarray(t, np.float32), 0, 1); a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if t.ndim == 1 and (a.ndim == 2 or b.ndim == 2 or b.shape == (3,) or (a.shape == (3,) and (b.ndim or len(t) != 3))): t = t[:, None]      # (3 points, number) is a field, not a colour
    return a + (b - a) * t


def sc(c, k):
    """Colour times a factor per point."""
    return np.asarray(c, np.float32) * np.asarray(k, np.float32)[:, None]


def C(c): return lin(c)
def sat(c, s=1.0, v=1.0):
    c = np.asarray(c, np.float32); g = (c * np.array((0.2126, 0.7152, 0.0722), np.float32)).sum(-1, keepdims=True); return np.maximum(0, g + (c - g) * s) * v


_img = {}
def picture(path, linear=True):
    """Image file (or array) as linear float RGBA."""
    if isinstance(path, np.ndarray): return path
    if path not in _img:
        from PIL import Image
        a = np.asarray(Image.open(path).convert('RGBA'), np.float32) / 255; _img[path] = np.dstack([lin(a[..., :3]), a[..., 3]]) if linear else a
    return _img[path]


def sample(im, u, v, wrap=True, lod=1.0):
    """Bilinear lookup; v runs upwards. lod: picture pixels per sample (averages a smaller copy)."""
    lod = float(lod)
    while lod > 1.6 and min(im.shape[:2]) > 8: im = (im[0::2, 0::2][:im.shape[0] // 2, :im.shape[1] // 2] + im[1::2, 0::2][:im.shape[0] // 2, :im.shape[1] // 2] + im[0::2, 1::2][:im.shape[0] // 2, :im.shape[1] // 2] + im[1::2, 1::2][:im.shape[0] // 2, :im.shape[1] // 2]) / 4; lod /= 2
    h, w = im.shape[:2]; x = np.asarray(u) * w - 0.5; y = (1 - np.asarray(v)) * h - 0.5; i, j = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = (x - i)[:, None], (y - j)[:, None]; g = (lambda a, n: a % n) if wrap else (lambda a, n: np.clip(a, 0, n - 1)); i0, i1, j0, j1 = g(i, w), g(i + 1, w), g(j, h), g(j + 1, h)
    return ((im[j0, i0] * (1 - fx) + im[j0, i1] * fx) * (1 - fy) + (im[j1, i0] * (1 - fx) + im[j1, i1] * fx) * fy).astype(np.float32)


def tiled(name, q, tile, part='c', u=None, v=None, px=0.02):
    im = picture(os.path.join(TEX, f'{name}_{part}.webp'), part == 'c'); return sample(im, (q.u if u is None else u) / tile, (q.v if v is None else v) / tile, True, im.shape[1] / tile * px)


# ---------------------------------------------------------------------------------------------------- weather, shared by most materials
def weather(q, c, age=0.5, ground=1.0, seed=0, dirt='#7a6a57', streak='#8f8271', low='#7d6d58'):
    """Rain streaks, dirt in corners and under ledges, splash zone near the street. → colour, dirt mask."""
    big = q.fbm(0.45, 3, 0.6, seed + 11); st = q.fbm((4.2, 4.2, 0.26), 4, 0.62, seed + 21); wall = 1 - np.abs(q.NG[:, 2]); under = np.exp(-np.minimum(q.up, 9) / 0.55) * wall
    k = step(st, 0.50, 0.80) * (0.38 * age + 0.75 * age * under) * wall; c = c * mix(1.0, C(streak), k); d = step(q.ao, 0.16, 0.85) * (0.35 + 0.5 * age); c = c * mix(1.0, C(dirt), d); g = step(q.z + big * 0.9 - 0.45, ground, -0.05) * step(q.z, -4.5, -3.5) * (0.25 + 0.5 * age) * wall; c = mix(c, c * C(low) * 1.15, g); return c, np.clip(d + g * 0.7 + k * 0.4, 0, 1)


# ---------------------------------------------------------------------------------------------------- walls
def _brick(q, w=0.24, h=0.075, joint=0.012, a='#a65a3e', b='#7f3f2b', mortar='#b5a48e', seed=0):
    d, r, (fx, fy), row = courses(q.u, q.v, w, h, joint, 0.0, 0.5, seed); n = q.fbm(9, 3, 0.6, seed + 3); m = step(d, -0.001, 0.003); c = mix(C(a), C(b), r * 0.8 + (n - 0.5)); c = sc(c, 0.75 + 0.5 * n); c = mix(sc(C(mortar), 0.8 + 0.4 * n), c, m); return c, m * 0.010 + n * 0.003, m


def _rubble(q, size=0.30, joint=0.022, palette=('#a99c86', '#8f8471', '#bfb199', '#7f776b'), mortar='#8d8069', seed=0, flat=1.5):
    p = np.column_stack([q.u / flat, q.v]).astype(np.float32); wob = np.column_stack([q.fbm(3.1, 3, 0.6, seed + 1) - 0.5, q.fbm(3.1, 3, 0.6, seed + 2) - 0.5]) * 0.10; f, e, r, _ = cells(p + wob.astype(np.float32), size, 0.72, seed); n = q.fbm(7, 4, 0.62, seed + 5); pal = np.array([lin(x) for x in palette]); c = pal[(r * len(pal) * 0.999).astype(int)]; c = sc(c, 0.72 + 0.56 * n); m = step(e, joint * 0.35, joint); c = mix(sc(C(mortar), 0.65 + 0.5 * n), c, m); round_ = np.sqrt(np.clip(e / (size * 0.5), 0, 1)); return c, (0.030 * round_ + 0.008 * n) * (0.3 + 0.7 * m), m


CALM = False          # night kits: see plaster


def plaster(name, color='#efeae0', age=0.45, under='brick', seed=0, ground=1.1, tint=True, relief=1.0, peel=1.0, foot=None):
    """Painted render: soft stains, rain streaks, dirt in corners and near the street, hairline cracks, fallen patches."""
    base = C(color); calm = CALM

    def f(q):
        s = seed * 13
        if calm:          # One coat of paint. Under lamps the small holes with bricks behind read as splashes of blood, and dirt without the colour of the house as grey and violet smears: here every stain,
            # streak and dark corner is a deeper, greyer tone of the wall itself. (Plaster that has come off in a clear patch with whole bricks in it is a part of its own: old_walls.py.)
            big = q.fbm(0.45, 4, 0.6, s); mid = q.fbm(2.3, 4, 0.6, s + 1); fine = q.fbm(24, 3, 0.6, s + 2); c = sc(mix(sat(base, 0.90, 0.90), sat(base, 1.04, 1.03), step(big, 0.25, 0.75)), 0.92 + 0.16 * mid)
            c, dirt = weather(q, c, age * 0.85, ground, s, '#a39a8e', '#aba294', '#958c80'); stain = step(q.fbm(0.62, 4, 0.55, s + 7) + q.ao * 0.05, 0.56, 0.74); c = mix(c, sat(c, 0.62, 0.80), stain * (0.30 + 0.5 * age))
            w = np.stack([q.fbm(1.7, 4, 0.6, s + k) for k in (3, 4, 5)], 1) - 0.5; _, ed, _, _ = cells(q.P + w * 0.9, 1.15, 0.9, s + 6); c = sc(c, 1 - step(ed, 0.007, 0.0015) * step(big, 0.50, 0.60) * 0.45 * age); c = sc(c, 1 - 0.40 * step(q.z + big, foot[1] + 0.5, foot[0] + 0.5)) if foot else c; return dict(c=c, h=(fine * 0.0010 + mid * 0.006) * relief, paint=(1 - 0.12 * dirt) if tint else 0.0, rough=0.86)
        big = q.fbm(0.45, 4, 0.6, s); mid = q.fbm(2.3, 4, 0.6, s + 1); fine = q.fbm(24, 3, 0.6, s + 2); c = mix(sat(base, 0.92, 0.90), sat(base, 1.04, 1.03), step(big, 0.3, 0.7)); c = sc(c, 0.90 + 0.20 * mid); c, dirt = weather(q, c, age, ground, s)
        w = np.stack([q.fbm(1.7, 4, 0.6, s + k) for k in (3, 4, 5)], 1) - 0.5; _, ed, _, _ = cells(q.P + w * 0.9, 1.15, 0.9, s + 6); crack = step(ed, 0.007, 0.0015) * step(big, 0.50, 0.60); c = mix(c, C('#4a4038'), crack * (0.7 * age + 0.1))
        pn = q.fbm(0.62, 7, 0.62, s + 7) + step(q.z, 2.4, 0.0) * 0.08 + q.ao * 0.07 + q.edge * 0.05; t0 = 0.84 - 0.20 * age * peel; hole = step(pn, t0, t0 + 0.010); rim = step(pn, t0 - 0.035, t0)
        c = mix(c, sat(base, 0.5, 0.86), rim * 0.5); h = fine * 0.0010 + mid * 0.006
        if hole.any(): uc, uh, _ = _brick(q, seed=s) if under == 'brick' else _rubble(q, seed=s); uc, _d = weather(q, uc, age * 0.7, ground, s); c = mix(c, uc, hole); h = np.where(hole > 0.5, uh - 0.004, h + 0.014 * step(pn, t0 - 0.004, t0 - 0.03) + 0.006)
        return dict(c=c, h=h * relief, paint=((1 - hole) * (1 - 0.6 * dirt)) if tint else 0.0, rough=0.86)
    return Mat(name, f, avg=np.asarray(base) * 0.9, rough=0.86, spec=0.25)


def stone(name, kind='rubble', palette=('#a99c86', '#8f8471', '#bfb199', '#7f776b'), mortar='#8d8069', size=0.3, course=0.28, joint=0.012, dirt=0.5, moss=0.0, seed=0, chip=1.0, tint=0.0):
    """kind 'rubble' (irregular), 'ashlar' (cut blocks in rows, `size` long and `course` high) or 'smooth' (carved trim, no joints)."""
    pal = np.array([lin(x) for x in palette])

    def f(q):
        s = seed * 17 + 5; n = q.fbm(6, 4, 0.62, s + 5); fine = q.fbm(38, 3, 0.6, s + 6); big = q.fbm(0.5, 4, 0.6, s + 7)
        if kind == 'rubble': c, h, _ = _rubble(q, size, joint * 1.8, palette, mortar, s)
        elif kind == 'ashlar':
            wob = (q.fbm(2.2, 3, 0.6, s) - 0.5) * 0.03; d, r, _, row = courses(q.u + wob, q.v + wob * 0.5, size, course, joint, 0.55, None, s); m = step(d, -0.003, 0.004 + 0.006 * chip * n); c = pal[(r * len(pal) * 0.999).astype(int)]; r2 = rand((r * 9999).astype(int), seed=s); c = sc(c, (0.86 + 0.28 * r2) * (0.78 + 0.44 * n)); c = mix(sc(C(mortar), 0.45 + 0.4 * n), c, m); h = m * (0.012 + 0.006 * r) + step(d, 0.0, 0.035) * 0.008 + n * 0.007 * chip + fine * 0.0018
        else: c = mix(pal[0], pal[-1], step(big, 0.3, 0.7)); c = sc(c, 0.80 + 0.40 * n); h = n * 0.003 * chip + fine * 0.0012
        c = sc(c, 0.82 + 0.36 * step(big, 0.25, 0.75)); c, dd = weather(q, c, dirt, 0.7, s, '#6b5d4c', '#85796a', '#75695a'); c = mix(c, sat(c, 0.85, 1.32), q.edge * 0.55)
        if moss: k = step(q.fbm(2.6, 6, 0.66, s + 9) + step(q.z, 1.2, 0) * 0.10 + q.ao * 0.12 + np.clip(q.NG[:, 2], 0, 1) * 0.06, 0.60, 0.67) * moss; c = mix(c, sc(C('#5d6b32'), 0.6 + 0.8 * n), k); h = h + k * 0.006
        return dict(c=c, h=h, paint=tint, rough=0.9)
    return Mat(name, f, avg=pal.mean(0) * 0.9, rough=0.9, spec=0.28)


def brick(name, a='#a65a3e', b='#7f3f2b', mortar='#b5a48e', w=0.24, h=0.075, dirt=0.5, seed=0, tint=0.0):
    def f(q): c, hh, _ = _brick(q, w, h, 0.012, a, b, mortar, seed); c, _d = weather(q, c, dirt, 0.8, seed); return dict(c=c, h=hh, paint=tint, rough=0.9)
    return Mat(name, f, avg=C(a) * 0.85, rough=0.9)


def concrete(name, color='#aaa59b', boards=0.0, panel=0.0, stain=0.5, seed=0, tint=0.0, holes=True):
    """Fair-faced concrete: cloudy, with air holes, water marks; boards: board width of the formwork, panel: size of formwork panels."""
    base = C(color)

    def f(q):
        s = seed * 7 + 3; big = q.fbm(0.55, 4, 0.6, s); mid = q.fbm(3, 5, 0.62, s + 1); fine = q.fbm(45, 3, 0.6, s + 2); c = sc(mix(base * 0.86, base * 1.10, step(big, 0.3, 0.7)), 0.84 + 0.32 * mid); h = fine * 0.0008 + mid * 0.002; c = sc(c, 0.94 + 0.12 * fine)
        if boards: k = np.floor(q.u / boards); fr = q.u / boards - k; r = rand(k, seed=s); c = sc(c, 0.92 + 0.16 * r); e = step(np.minimum(fr, 1 - fr) * boards, 0.0, 0.004); c = sc(c, 0.75 + 0.25 * e); h += e * 0.003 + r * 0.002
        if panel:
            a, b = q.u / panel, q.v / panel; e = np.minimum(np.minimum(a - np.floor(a), np.ceil(a) - a), np.minimum(b - np.floor(b), np.ceil(b) - b)) * panel; k = step(e, 0.002, 0.010); c = sc(c, (0.55 + 0.45 * k) * (0.93 + 0.14 * rand(np.floor(a), np.floor(b), seed=s))); h += k * 0.006
            dx, dy = (a * 2 + .5) % 1 - .5, (b * 2 + .5) % 1 - .5; hole = np.hypot(dx, dy) * panel / 2; c = sc(c, 1 - 0.55 * step(hole, 0.022, 0.016)); h -= 0.008 * step(hole, 0.022, 0.014)
        if holes: f1, _, r, _ = cells(q.plane(), 0.09, 0.95, s + 4); k = step(f1, 0.007 * r, 0.003 * r) * (r > 0.45); c = sc(c, 1 - 0.55 * k); h -= 0.004 * k
        c, dd = weather(q, c, stain, 0.6, s, '#75695b', '#7f786c', '#7a7063'); c = mix(c, base * 1.35, q.edge * 0.5); return dict(c=c, h=h, paint=tint * (1 - 0.5 * dd), rough=0.88)
    return Mat(name, f, avg=base * 0.9, rough=0.88)


# ---------------------------------------------------------------------------------------------------- wood and metal
def _grain(q, along, seed):
    """Wood grain: long fibres along `along` ('u', 'v' or a direction)."""
    a, b = (q.u, q.v) if along == 'u' else (q.v, q.u); w = np.stack([np.abs(q.NG[:, 0]), np.abs(q.NG[:, 1]), np.abs(q.NG[:, 2])], 1); off = q.rnd * 37 + (w[:, 0] > 0.7) * 5; p = np.column_stack([a * 1.1, b * 16 + (fbm(np.column_stack([a * 1.3, b * 2.5, off]), 1, 2, 0.5, seed) - 0.5) * 3.2, off]).astype(np.float32); return fbm(p, 1.0, 4, 0.65, seed + 1), fbm(np.column_stack([a * 5, b * 190, off]).astype(np.float32), 1.0, 2, 0.5, seed + 2)


def wood(name, color='#9a7450', along='u', board=0.0, age=0.4, seed=0, gap=0.006, tint=0.0, vary=0.22):
    """Bare or oiled timber. board: width of the boards when the face is boarded."""
    base = C(color)

    def f(q):
        s = seed * 11 + 1; g, fi = _grain(q, along, s); r = q.rnd; h = g * 0.0016 + fi * 0.0007; e = 1.0
        if board: b = (q.v if along == 'u' else q.u) / board; k = np.floor(b); r = rand(k, (q.rnd * 97).astype(int), seed=s); e = step(np.minimum(b - k, k + 1 - b) * board, gap * 0.3, gap); h = h + e * 0.006
        c = sc(mix(base * 0.62, base * 1.18, step(g, 0.25, 0.75)), (1 - vary / 2 + vary * r) * (0.86 + 0.28 * fi)); grey = step(q.fbm(1.6, 4, 0.6, s + 4), 0.35, 0.8) * age; c = mix(c, sat(c, 0.35, 1.05), grey); c = sc(c, 0.45 + 0.55 * e) if board else c; c, dd = weather(q, c, age * 0.8, 0.5, s); c = mix(c, base * 1.35, q.edge * 0.45); return dict(c=c, h=h, paint=tint * (1 - dd * 0.5), rough=0.75)
    return Mat(name, f, avg=base * 0.85, rough=0.75)


def night_walls(KB):
    """→ (render, siding): the walls of the houses of kit_balat for a street under lamps. Render is the calm plaster above; painted boards have few worn places, in a deeper tone of the wall."""
    if getattr(KB.siding, 'night', False): return KB.render, KB.siding
    side = KB.siding

    def render(name, color='#efeae0', age=0.45, seed=0, tint=1.0, under='brick', ground=1.0, peel=1.0, coat=None, z0=0.0): return plaster(name, color, age, under, seed, ground, tint=tint > 0)

    def siding(name, color='#efeae0', board=0.17, age=0.45, seed=0, tint=1.0, natural=False, bare=None, light='#a08d78'):
        if natural: return side(name, color, board, age, seed, tint, True, bare or '#8b7a68', light)
        h = color.lstrip('#'); worn = '#' + ''.join('%02x' % round(int(h[i:i + 2], 16) * k) for i, k in ((0, 0.72), (2, 0.70), (4, 0.68))); return side(name, color, board, age * 0.30, seed, tint, False, worn, light)
    siding.night = True; return render, siding


def paintwood(name, color='#f1ede4', along='u', board=0.0, age=0.35, seed=0, bare='#8d6f50', tint=1.0, gloss=0.55, lap=False):
    """Painted timber: brush marks, chipped edges with bare wood below, faded top. lap: overlapping weather boards."""
    base = C(color); under = C(bare); calm = CALM and board > 0          # boards and louvres at night: worn places in the tone of the paint (see plaster); bare wood under lamps looked like dark violet smears on walls and like rust on green shutters

    def f(q):
        s = seed * 19 + 2; g, fi = _grain(q, along, s); big = q.fbm(0.8, 3, 0.6, s + 5); n = 0.55 * q.fbm(21, 4, 0.62, s + 6) + 0.45 * q.fbm(4.5, 3, 0.6, s + 7); c = sc(base, (0.90 + 0.14 * big + 0.08 * (fi - 0.5)) * (0.95 + 0.10 * q.rnd)); h = fi * 0.0005 + g * 0.0006
        if board:
            b = (q.v if along == 'u' else q.u) / board; k = np.floor(b); fr = b - k; r = rand(k, seed=s); c = sc(c, 0.95 + 0.10 * r)
            if lap: h = h + (1 - fr) * 0.014; c = sc(c, 0.62 + 0.38 * step(fr, 1.0, 0.86)); chip_ = step(fr, 0.10, 0.0) * 0.12
            else: e = step(np.minimum(fr, 1 - fr) * board, 0.001, 0.006); h = h + e * 0.005; c = sc(c, 0.55 + 0.45 * e); chip_ = (1 - e) * 0.05
        else: chip_ = 0.0
        t = n + q.edge * (0.10 + 0.24 * age) + chip_ + q.ao * 0.03 + (g - 0.5) * 0.18; t0 = 0.83 - 0.20 * age; chip = step(t, t0, t0 + 0.02); w = sc(mix(under * 0.7, under * 1.25, g), 0.8 + 0.4 * fi); c, dd = weather(q, c, age * 0.8, 0.5, s, *(('#a39a8e', '#aba294', '#958c80') if calm else ())); w = mix(w, sat(c, 0.6, 0.70), 0.8) if calm else w; c = mix(c, w, chip); h = h - chip * 0.0015; return dict(c=c, h=h, paint=tint * (1 - chip * (0.2 if calm else 1)) * (1 - (0.12 if calm else 0.5) * dd), rough=mix(np.full(q.n, gloss, np.float32), 0.85, chip))
    return Mat(name, f, avg=base * 0.9, rough=gloss, spec=0.4)


def metal(name, color='#3b3f42', rust=0.35, seed=0, tint=0.0, gloss=0.45, bare=False, ribs=0.0, rib_depth=0.03, along='v'):
    """Painted iron with rust at edges and low places (bare: galvanised steel). ribs: spacing of corrugation."""
    base = C(color)

    def f(q):
        s = seed * 23 + 4; n = q.fbm(5, 5, 0.65, s); big = q.fbm(0.9, 3, 0.6, s + 1); fi = q.fbm(60, 2, 0.5, s + 2); c = sc(base, 0.88 + 0.16 * big + 0.12 * (fi - 0.5)); h = fi * 0.0002; st = q.fbm((9, 9, 0.5), 4, 0.6, s + 3)
        if bare: sp, _, r, _ = cells(q.P, 0.02, 0.9, s + 4); c = sc(c, 0.88 + 0.24 * r)
        if ribs: a = (q.u if along == 'v' else q.v) / ribs; h = h + rib_depth * (0.5 + 0.5 * np.cos(a * 2 * math.pi))
        t = n + q.edge * 0.12 + q.ao * 0.10 + step(st, 0.6, 0.85) * 0.16 * (1 - np.abs(q.NG[:, 2])); t0 = 0.93 - 0.32 * rust; k = step(t, t0, t0 + 0.05); halo = step(t, t0 - 0.10, t0); rc = mix(C('#5a2c16'), C('#a5592a'), step(fi * 0.5 + n * 0.5, 0.35, 0.65)); c = mix(c, c * C('#c98f62'), halo * 0.6); c = mix(c, rc, k); h = h + k * (0.0008 + fi * 0.0008); c, dd = weather(q, c, 0.35, 0.4, s); return dict(c=c, h=h, paint=tint * (1 - k) * (1 - 0.5 * dd), rough=mix(np.full(q.n, gloss, np.float32), 0.95, k), metal=0.0)
    return Mat(name, f, avg=base * 0.9, rough=gloss, spec=0.5, coat=0.0)


# ---------------------------------------------------------------------------------------------------- roofs
def rooftiles(name, color='#b5613f', w=0.20, h=0.32, seed=0, age=0.5, vary=0.35):
    """Mediterranean clay tiles: rounded rows running down the slope, each course lying on the next one."""
    base = C(color)

    def f(q):
        s = seed * 29; row = np.floor(q.v / h); jit = (rand(np.floor(q.u / w), row, seed=s) - 0.5); fv = q.v / h + jit * 0.10; row = np.floor(fv); fv = fv - row; a = q.u / w; col = np.floor(a); fu = a - col; r = rand(col, row, seed=s + 1); up_ = np.sqrt(np.clip(1 - ((fu - 0.5) / 0.36) ** 2, 0, 1)); pan = np.clip(np.abs(fu - 0.5) * 2 - 0.62, 0, 1); hh = up_ * 0.055 + pan * 0.010 + (1 - fv) * 0.022
        n = q.fbm(5, 4, 0.6, s + 2); fi = q.fbm(40, 2, 0.5, s + 3); hue = mix(base * 0.62, base * 1.22, r); pale = rand(col, row, seed=s + 4) > 0.88; hue = np.where(pale[:, None], mix(hue, C('#d9b08c'), 0.55), hue); c = sc(mix(base, hue, vary * 2), 0.74 + 0.5 * n); lip = step(fv, 0.07, 0.0); c = sc(c, (0.42 + 0.58 * step(up_ + pan * 1.2, 0.0, 0.55)) * (1 - 0.0 * lip)); shade_ = step(fv, 0.93, 1.0); c = sc(c, 1 - 0.55 * shade_)
        lich = step(q.fbm(3.2, 6, 0.68, s + 6), 0.64, 0.72) * age; c = mix(c, sc(C('#8d8b63'), 0.6 + 0.7 * fi), lich * 0.75); c = sc(c, 1 - 0.35 * age * step(q.ao, 0.1, 0.8)); return dict(c=c, h=hh + fi * 0.001, paint=0.0, rough=0.88)
    return Mat(name, f, avg=base * 0.8, rough=0.88)


# ---------------------------------------------------------------------------------------------------- windows
def glass(name, kind='mixed', lit=0.0, seed=0, tone_='#26313a', warm='#ffc27a'):
    """A window pane with the room behind it: curtains, blinds, a dim interior. uv 0..1 per window, rnd one number per window.
    lit: share of windows with the light on (night)."""
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; r = q.rnd; r2 = rand((r * 99991).astype(int), seed=seed + 1); r3 = rand((r * 99991).astype(int), seed=seed + 2); on = r3 < lit; room = mix(C(tone_) * 0.55, C(tone_) * 1.25, step(v, 0.95, 0.1)); room = sc(room, 0.8 + 0.5 * q.fbm(1.4, 3, 0.6, seed)); pic = (np.abs(u - 0.62) < 0.13) & (np.abs(v - 0.58) < 0.10) & (r2 > 0.5); room = np.where(pic[:, None], room * 1.7, room)
        fold = 0.5 + 0.5 * np.sin(u * 46 + np.sin(v * 3 + r * 9) * 0.9 + r * 20) * (0.65 + 0.35 * np.sin(u * 17 + r * 5)); cur = mix(C('#cfcabd'), C('#f4f0e6'), fold); cols = np.array([lin(x) for x in ('#f2ede2', '#ece5d2', '#dfe6ea', '#e9d8c8', '#d8b9a0')]); cur = cur * (cols[(r2 * 4.99).astype(int)] / cols[0]); wave = 0.03 * np.sin(v * 9 + r * 12)
        part = 0.20 + 0.16 * r2 + wave - 0.10 * v; side = np.minimum(u, 1 - u) < part; half = v < 0.52 + 0.05 * np.sin(u * 40) * 0.3; full = np.ones(q.n, bool); k = (r * 5).astype(int); has = np.select([k == 0, k == 1, k == 2, k == 3], [side, full, half, side & (v < 2)], (v > 0.72 - 0.35 * r2)); blind = k == 4
        cur = np.where(blind[:, None], sc(C('#d9d2c2'), 0.62 + 0.45 * ((v * 26) % 1)), cur); sheer = np.where(k == 1, 0.72, 0.92); c = mix(room, cur * 0.62, has * sheer); e = np.zeros((q.n, 3), np.float32)
        if lit: glow = sc(C(warm), (0.55 + 0.55 * step(np.hypot(u - 0.5, v - 0.85), 0.9, 0.1)) * (0.7 + 0.6 * r2)); e = np.where(on[:, None], glow * mix(np.full(3, 0.75, np.float32), cur, has * sheer), 0)
        return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=0.06, emit=e)
    return Mat(name, f, avg='#3a4249', rough=0.06, spec=0.5, coat=1.0)


# ---------------------------------------------------------------------------------------------------- cloth, leaves, pictures, ground
def cloth(name, a='#c8452f', b='#f1ead9', pattern='stripe', n=6, seed=0, fold=0.0, tint=0.0, soft=0.25, along='u'):
    """Awnings, laundry, flags. pattern: plain, stripe, check, band, dots, floral. uv 0..1 over the sheet."""
    A, B2 = C(a), C(b)

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; w = u if along == 'u' else v; o = v if along == 'u' else u
        if pattern == 'stripe': k = ((w * n) % 1 < 0.5)
        elif pattern == 'check': k = ((w * n) % 1 < 0.5).astype(float) * 0.5 + ((o * n) % 1 < 0.5) * 0.5
        elif pattern == 'band': k = (np.abs(v - 0.2) < 0.05) | (np.abs(v - 0.8) < 0.05)
        elif pattern == 'dots': k = np.hypot((w * n) % 1 - .5, (o * n + np.floor(w * n) % 2 * .5) % 1 - .5) < 0.28
        elif pattern == 'floral': f1, _, r, _ = cells(np.column_stack([u, v]), 1 / n, 0.8, seed); k = (f1 * n < 0.30) & (r > 0.3)
        else: k = np.zeros(q.n)
        n1 = q.fbm(3, 4, 0.6, seed); fi = q.fbm(120, 2, 0.5, seed + 1); c = sc(mix(A, B2, np.asarray(k, np.float32)), (0.88 + 0.2 * n1) * (0.94 + 0.12 * fi)); h = fi * 0.0004
        if fold: h = h + fold * np.sin(u * 20 + n1 * 5) * 0.5
        c = mix(c, c * C('#a39683'), step(q.ao, 0.3, 0.9) * 0.4); return dict(c=c, h=h, paint=tint, rough=0.9)
    return Mat(name, f, avg=(A * 0.6 + B2 * 0.4), rough=0.9, spec=0.1, soft=soft)


def leaf(name, a='#5f7d35', b='#8ea548', seed=0, flowers=None, share=0.0, soft=0.35, dead=0.06):
    """Leaves and blossoms; colour changes from leaf to leaf (rnd) and is brighter near the tips (uv v)."""
    A, B2 = C(a), C(b); F = None if not flowers else np.array([lin(x) for x in ([flowers] if isinstance(flowers, str) else flowers)])

    def f(q):
        r = q.rnd; r2 = rand((r * 99991).astype(int), seed=seed + 1); c = mix(A * 0.62, B2, np.clip(r * 0.8 + q.uv[:, 1] * 0.35 - 0.1, 0, 1)); c = np.where((r2 < dead)[:, None], C('#8a7340'), c); c = sc(c, 0.85 + 0.3 * q.fbm(14, 2, 0.5, seed)); mid = step(np.abs(q.uv[:, 0] - 0.5), 0.05, 0.0); c = sc(c, 1 + 0.25 * mid)
        if F is not None: k = r2 > 1 - share; fc = F[(r * len(F) * 0.999).astype(int)]; c = np.where(k[:, None], sc(fc, 0.75 + 0.4 * q.uv[:, 1]), c)
        return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=0.6)
    m = Mat(name, f, avg=(A + B2) * 0.45, rough=0.6, spec=0.25, soft=soft); m.card = True; return m                             # (card: single leaves, which need a back: backs.leafy)


def flat(name, color='#808080', rough=0.7, vary=0.06, metal_=0.0, emit=0.0, tint=0.0, spec=0.35, dirt=0.25, coat=0.0):
    """Plain painted or plastic parts."""
    base = C(color)

    def f(q): c = sc(base, 1 - vary + 2 * vary * q.fbm(3, 3, 0.6, 1)); c = sc(c, 0.96 + 0.08 * q.rnd); c, dd = weather(q, c, dirt, 0.3, 2) if dirt else (c, 0); c = mix(c, c * 1.3, q.edge * 0.4); return dict(c=c, h=np.zeros(q.n, np.float32), paint=tint, rough=rough, emit=np.broadcast_to(base * emit, (q.n, 3)) if emit else None)
    return Mat(name, f, avg=base * 0.95, rough=rough, metal=metal_, spec=spec, coat=coat)


def printed(name, img, age=0.3, rough=0.5, emit=0.0, tint=0.0, lod=1.0, cut=False, seed=0):
    """A picture on a face (signs, posters, murals, graffiti). uv 0..1. img: path or linear RGBA array."""
    im = picture(img) if isinstance(img, str) else img

    def f(q):
        t = sample(im, q.uv[:, 0], q.uv[:, 1], False, lod); c = t[:, :3]; n = q.fbm(6, 5, 0.65, seed + 3); c = sc(c, 1 - age * 0.35 * n)
        if age: wear = step(n + q.edge * 0.15, 0.95 - 0.28 * age, 1.0 - 0.28 * age); c = mix(c, C('#b9b1a2'), wear * 0.7); c, _ = weather(q, c, age, 0.3, seed)
        return dict(c=c, h=np.zeros(q.n, np.float32), paint=tint, rough=rough, emit=t[:, :3] * emit if emit else None, a=t[:, 3])
    return Mat(name, f, avg=im[..., :3].reshape(-1, 3).mean(0), rough=rough, cut=cut)


def cobble(name, size=0.11, palette=('#8b8781', '#77736d', '#9c968c', '#6b6a68'), joint='#5e574b', seed=0, kind='setts', course=0.12, wear=0.5):
    """Paving seen from above: 'setts' (rows of cut stones), 'fan' (irregular round stones), 'slab' (large flags)."""
    pal = np.array([lin(x) for x in palette])

    def f(q):
        s = seed * 31; n = q.fbm(14, 4, 0.6, s); big = q.fbm(0.6, 3, 0.6, s + 1); fi = q.fbm(70, 2, 0.5, s + 2)
        if kind == 'fan': wob = np.stack([q.fbm(5, 2, 0.5, s + 3), q.fbm(5, 2, 0.5, s + 4)], 1) - .5; _, e, r, _ = cells(q.plane() + wob * 0.05, size, 0.62, s)
        else: wob = (q.fbm(3, 3, 0.6, s + 3) - 0.5) * 0.05; e, r, _, _ = courses(q.u + wob, q.v + wob, size, course, 0.012, 0.35, None, s)
        m = step(e, 0.0, 0.012); dome = np.sqrt(np.clip(e / (size * 0.42), 0, 1)); c = pal[(r * len(pal) * 0.999).astype(int)]; c = sc(c, (0.72 + 0.5 * n) * (0.86 + 0.28 * step(big, 0.3, 0.7)) * (0.94 + 0.12 * fi)); c = sc(c, 0.78 + 0.34 * dome); c = mix(sc(C(joint), 0.55 + 0.7 * n), c, m); h = dome * (0.016 if kind != 'slab' else 0.006) * m + fi * 0.001 + n * 0.003; moss = step(q.fbm(1.8, 5, 0.65, s + 7), 0.60, 0.70) * (1 - m); c = mix(c, C('#5c6636'), moss * 0.7); return dict(c=c, h=h, paint=0.0, rough=0.8)
    return Mat(name, f, avg=pal.mean(0) * 0.85, rough=0.8)


def asphalt(name, color='#4c4b4a', seed=0, cracks=0.5):
    base = C(color)

    def f(q):
        s = seed * 37; f1, _, r, _ = cells(q.plane(), 0.022, 0.95, s); big = q.fbm(0.4, 4, 0.6, s + 1); n = q.fbm(9, 4, 0.6, s + 2); c = sc(base, (0.74 + 0.6 * r) * (0.85 + 0.3 * big) * (0.9 + 0.2 * n)); h = (0.011 - f1) * 0.25; w = np.stack([q.fbm(1.2, 5, 0.62, s + k) for k in (3, 4)], 1) - 0.5; _, e, _, _ = cells(q.plane() + w * 1.1, 1.9, 0.9, s + 5); k = step(e, 0.012, 0.003) * step(big, 0.47, 0.6) * cracks; c = sc(c, 1 - 0.75 * k); h -= k * 0.012; return dict(c=c, h=h, paint=0.0, rough=0.9)
    return Mat(name, f, avg=base * 0.9, rough=0.9)
