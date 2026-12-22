"""Roofs, houses and landmarks of Galata / Beyoğlu at night. Baked with the light of the level 'istanbul'.

    python tools/bake/kit_galata.py [names or groups …] [--draft] [--sheet folder] [--out file.glb]
Groups: roofs, houses, props, far. Without names everything is built and written to assets/models/kit_galata.glb.
Finished models are kept as pickles (--cache folder), so that `--pack` can write the GLB from separate runs.

Roof houses are RIDEABLE: origin at roof level, the bike rides along x at y = 0 on extras['top'], the front wall stands at y = FRONT and
goes 13 m down. Nothing rises above the riding line between y = -1.3 and +0.9; all dressing stands behind y = 1.
Houses in the background stand like those of kit_balat (left front corner at the origin, street at z = 0).
"""
import argparse, copy, math, os, pickle, sys, time
from contextlib import contextmanager
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from bake import ROOT, Look, bake, bake_many, eyes, lin, save_kit, show
from shape import B, Mesh, arch_pts, ears
from noise import cells, courses, rand, step
from surf import C, mix, sat, sc, weather
import houses as H, surf as S, lettering as LT, kit_balat as KB

FRONT, BACK, DOWN = -1.42, 5.0, -13.0                                  # front wall, back edge of the roofs, street
WARM = '#ffcf94'                                                       # light bulbs


# ---------------------------------------------------------------------------------------------------- light
class RoofLook(Look):
    """The same night seen from a roof 13 m above the street: no houses opposite, the street lamps shine up from below."""
    def __init__(s, name='istanbul', street=DOWN, front=FRONT, x=0.0):
        super().__init__(name)
        if s.lamps: s.lamps = (s.lamps[0] + np.array((x, front, street), np.float32), s.lamps[1])

    def env(s, d, lit=True):
        up = s.sky(np.column_stack([d[:, :2], np.maximum(d[:, 2], 0.02)])); lamp = s.lamps[1] * 0.035 if s.lamps else 0; amb = (s.mid * 0.5 + s.hor * 0.3 + s.zen * 0.2) * s.power; street = s.street * (lamp * 0.62 + amb * 0.75); far = s.hor * s.power * 0.45 + street * 0.05
        el = d[:, 2] / np.maximum(np.linalg.norm(d[:, :2], axis=1), 1e-3); k = np.clip((-el - 0.35) / 2.6, 0, 1)[:, None]; low = far * (1 - k) + street * k; g = np.clip(-d[:, 2] * 12 + 0.5, 0, 1)[:, None]; return (up * (1 - g) + low * g).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- windows with a room behind them
def _cat_mask():
    """Silhouette of a sitting cat (for window sills)."""
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.new('L', (128, 128), 0); d = ImageDraw.Draw(im); d.ellipse((38, 52, 96, 128), fill=255); d.ellipse((30, 22, 74, 64), fill=255); d.polygon([(33, 38), (34, 8), (50, 27)], fill=255); d.polygon([(54, 26), (70, 8), (72, 40)], fill=255); d.polygon([(38, 60), (70, 56), (74, 100), (40, 128)], fill=255); d.arc((74, 84, 122, 126), 20, 190, fill=255, width=9); a = np.asarray(im.filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255; return np.dstack([a, a, a, a])


_CAT = _cat_mask()


def night_glass(name, lit=0.5, seed=0, eye=(1.5, -14, 4.5), w=1.0, h=1.9, sill=0.8, power=1.0, shop=False):
    """Windows at night. Behind every lit pane lies a room in true perspective: walls, floor, lamp, pictures, books, door, sofa; in front
    of it curtains, blinds, plants, sometimes a cat. uv 0..1 over one window, rnd = one number per window (same number, same room)."""
    WALL = np.array([lin(x) for x in ('#ead3a2', '#dba65c', '#b7bd92', '#d79c86', '#9fb4c2', '#efe4cf', '#c78a58', '#e3c48c')]); LAMP = np.array([lin(x) for x in ('#ffd298', '#ffc680', '#ffdfb2', '#ffeacc', '#ffbf78')]); CUR = np.array([lin(x) for x in ('#fff2dc', '#fae6c4', '#f6d8ac', '#edbf98', '#d7dfe2', '#e2a896')]); E = np.asarray(eye, np.float32); key = lambda r: (np.asarray(r) * 99991).astype(int)
    def on_(r): return rand(key(r), seed=seed + 2) < lit
    def lamp_(r): i = key(r); c = LAMP[(rand(i, seed=seed + 21) * 4.99).astype(int)]; tv = rand(i, seed=seed + 22) > 0.93; return np.where(tv[:, None], lin('#8fb4ff') * 0.7, c)

    def f(q):
        n = q.n; u, v = q.uv[:, 0], q.uv[:, 1]; ix = key(q.rnd); R = lambda k: rand(ix, seed=seed + k); on = on_(q.rnd); e = E - q.P; en = np.maximum((e * q.NG).sum(1), 0.25 * np.linalg.norm(e, axis=1)); t = np.column_stack([-q.NG[:, 1], q.NG[:, 0], np.zeros(n)]); kx = np.clip(-(e * t).sum(1) / en, -2, 2); ky = np.clip(-e[:, 2] / en, -2, 2)
        X0, Y0 = (u - 0.5) * w, sill + v * h; XL, XR, HC, DP = -(0.9 + 1.4 * R(3)), 0.9 + 1.4 * R(4), 3.05, 2.6 + 1.9 * R(5); far = 1e3; sx = np.where(kx > 1e-3, (XR - X0) / np.where(kx > 1e-3, kx, 1), np.where(kx < -1e-3, (XL - X0) / np.where(kx < -1e-3, kx, -1), far)); sy = np.where(ky > 1e-3, (HC - Y0) / np.where(ky > 1e-3, ky, 1), np.where(ky < -1e-3, -Y0 / np.where(ky < -1e-3, ky, -1), far)); s = np.minimum(np.minimum(sx, sy), DP); X, Y = X0 + kx * s, Y0 + ky * s; back = s >= DP - 1e-4; side = (sx < DP) & (sx <= sy); floor = (sy < sx) & (sy < DP) & (ky < 0); ceil = (sy < sx) & (sy < DP) & (ky > 0)
        wall = WALL[(R(6) * len(WALL) * 0.999).astype(int)]; c = sc(wall, np.where(Y < 0.95, 0.78, 1.0)); c = np.where(floor[:, None], sc(C('#8f5d36'), 0.65 + 0.5 * rand(np.floor(X / 0.13).astype(int), seed=seed)), c); c = np.where(ceil[:, None], C('#efe4d0'), c)
        for j, (cx, cy) in enumerate(((-0.55, 1.75), (0.25, 1.62), (0.95, 1.85))):               # pictures
            a, b = cx + 0.5 * (R(30 + j) - 0.5), 0.14 + 0.14 * R(33 + j); inn = back & (np.abs(X - a) < b) & (np.abs(Y - cy) < 0.20) & (R(36 + j) > 0.45); rim = inn & ((np.abs(X - a) > b - 0.03) | (np.abs(Y - cy) > 0.17)); art_ = mix(C('#6f8fa8'), C('#d8b070'), step(Y - cy + 0.5 * (X - a), -0.12, 0.12)); c = np.where(inn[:, None], art_, c); c = np.where(rim[:, None], C('#4a2d1a'), c)
        sh = R(7); bx = -1.3 + 1.6 * R(8); shelf = (back | side) & (sh < 0.36) & (np.where(back, X - bx, s - 0.8) > 0) & (np.where(back, X - bx, s - 0.8) < 1.25) & (Y < 2.25); bk = np.where(back, X, s); row = np.floor(Y / 0.33); hue = rand(np.floor(bk / 0.045).astype(int), row.astype(int), seed=seed + 9); books = np.array([lin(x) for x in ('#8a3b2a', '#c79a55', '#35566b', '#d9cdb2', '#5c6b3f', '#7a4a6a')])[(hue * 5.99).astype(int)]; plank = (Y / 0.33 - row < 0.10) | (Y / 0.33 - row > 0.72 + 0.25 * hue); c = np.where(shelf[:, None], np.where(plank[:, None], C('#5b3820'), books), c)
        dx = -0.9 + 1.2 * R(10); door = back & (sh > 0.70) & (X > dx) & (X < dx + 0.86) & (Y < 2.08); pan = door & (np.abs((X - dx - 0.43)) < 0.30) & (np.abs(np.abs(Y - 1.1) - 0.45) < 0.33); c = np.where(door[:, None], sc(C('#7d4c2b'), np.where(pan, 0.8, 1.1)), c); sf = -1.2 + 1.2 * R(11); sofa = back & (R(12) > 0.4) & (X > sf) & (X < sf + 1.75) & (Y < 0.86 - 0.12 * (np.abs(X - sf - 0.875) < 0.72)); c = np.where(sofa[:, None], np.array([lin(x) for x in ('#7c3b32', '#4f6a72', '#a8863f', '#6d7048')])[(R(13) * 3.99).astype(int)], c)
        L = lamp_(q.rnd); lx, ly, ls = (R(14) - 0.5) * 1.5, 2.25 - 0.45 * R(15), 1.2 + 0.9 * R(16); d2 = (X - lx) ** 2 + (Y - ly) ** 2 + (s - ls) ** 2; light = 0.75 / (d2 + 0.55) + 0.20; em = c * L * (light * 0.30)[:, None]; Xl, Yl = X0 + kx * ls - lx, Y0 + ky * ls - ly; hit = (ls < s); r2 = Xl ** 2 + (Yl * 1.35) ** 2; em += L * (0.35 * np.exp(-r2 / 0.045) * hit)[:, None]; em = np.where((hit & (r2 < 0.021))[:, None], L * 2.2, em); em = np.where((hit & (np.abs(Xl) < 0.011) & (Yl > 0.1))[:, None], C('#20160e') * 0.3, em)
        # curtains: light shines through them, folds are darker
        kind = R(17); part = 0.15 + 0.13 * R(18) + 0.02 * np.sin(v * 9 + q.rnd * 12) - 0.08 * v * (R(19) - 0.3); fold = (0.5 + 0.5 * np.sin(u * 46 + np.sin(v * 3 + q.rnd * 9) + q.rnd * 20)) * (0.65 + 0.35 * np.sin(u * 17 + q.rnd * 5)); cc = CUR[(R(20) * len(CUR) * 0.999).astype(int)]; near = np.exp(-((X0 - lx) ** 2 + (Y0 - ly) ** 2) / 1.6); cl = cc * L * ((0.085 + 0.17 * fold) * (0.55 + 0.95 * near))[:, None]; sheer = cc * L * ((0.10 + 0.07 * fold) * (0.6 + 0.9 * near))[:, None]; edge = np.minimum(u, 1 - u); drapes = edge < part; alb = np.zeros((n, 3), np.float32); has = np.zeros(n, np.float32)
        def put(m, col, k):
            nonlocal em, alb, has
            m = np.asarray(m, np.float32) * k; em = em * (1 - m)[:, None] + col * m[:, None]; alb = mix(alb, cc * 0.75, m); has = np.maximum(has, m)
        if not shop:
            put((kind < 0.24) | ((kind > 0.62) & (kind < 0.72)), sheer, 0.62); put((kind < 0.52) & drapes, cl, 0.96); put((kind > 0.52) & (kind < 0.62), cl, 0.97); bl = 0.75 - 0.6 * R(23); sl = (v * h / 0.045) % 1; put((kind > 0.72) & (kind < 0.86) & (v > bl), cc * L * ((0.10 + 0.13 * sl) * (0.6 + 0.8 * near))[:, None], 0.94); put((kind > 0.86) & (v < 0.50 + 0.012 * np.sin(u * 60)), sheer * 1.15, 0.80)
            gl = R(24); leafy = (v < 0.05 + 0.20 * q.fbm(7, 3, 0.6, seed + 50, P=np.column_stack([X0 * 2, Y0, q.rnd * 50]))) & (gl < 0.24); em = np.where(leafy[:, None], C('#2c3a18') * 0.22, em); m = S.sample(_CAT, np.clip((u - 0.22 - 0.4 * R(25)) * w / 0.40, 0, 1), np.clip(v * h / 0.44, 0, 1), False)[:, 0] * (gl > 0.90) * ((u - 0.22 - 0.4 * R(25)) * w / 0.40 < 1); em = em * (1 - m)[:, None] + C('#140d08') * 0.25 * m[:, None]
        dark = sc(C('#1c2733'), 0.55 + 0.35 * step(v, 0.95, 0.1)); hall = back & (R(26) > 0.80) & (X > dx) & (X < dx + 0.7) & (Y < 2.0); dim = np.where(hall[:, None], lin('#ffb060') * 0.055, c * 0.004)
        return dict(c=np.where(on[:, None], 0.02, mix(dark, alb * 0.85, has)), h=np.zeros(n, np.float32), paint=0.0, rough=0.06, emit=np.where(on[:, None], em * power, dim * (1 - has[:, None])))
    m = S.Mat(name, f, avg='#3a4249', rough=0.06, spec=0.5, coat=1.0); m.on = lambda r: bool(on_(np.array([r]))[0]); m.glow = lambda r: np.where(on_(r)[:, None], lamp_(r) * 0.17 * power, 0).astype(np.float32); return m


class NightKit(H.Kit):
    """Materials of kit_balat's houses with the night windows."""
    eye = (1.5, -16, 7.0)
    def __init__(k, seed, *a, **q): super().__init__(seed, *a, **q); k.glass = night_glass(f'g{seed}_glass', q.get('lit', 0.0), seed, NightKit.eye)


@contextmanager
def night_houses():
    """Inside this block the functions of kit_balat build with the night windows."""
    old = H.Kit; H.Kit = NightKit
    try: yield
    finally: H.Kit = old


def light_up(b, share):
    """Chooses which windows are lit: share(x, y, z) → 0..1 for the zone around a window. Neighbours alternate instead of clustering."""
    g = [i for i, m in enumerate(b.mi) if hasattr(b.mats[m], 'on')]; rooms = {}
    for i in g: rooms.setdefault((b.mi[i], b.rn[i]), []).append(i)
    acc = 0.5 * b.r.random()
    for (mi, r), f in sorted(rooms.items(), key=lambda q: tuple(np.round(np.mean([b.v[j] for i in q[1] for j in b.f[i]], 0)[[2, 0]], 1))):
        acc += share(*np.mean([b.v[j] for i in f for j in b.f[i]], 0)) * (0.7 + 0.6 * b.r.random()); on = acc >= 1; acc -= on
        for _ in range(400):
            if b.mats[mi].on(r) == on: break
            r = float(b.r.random())
        for i in f: b.rn[i] = r
    return b


def glows(b, x, y, z, r, color=WARM):
    """Notes a visible light source: the game may draw a halo there. extras['glow'] = [[x, y, z, radius, colour], …]"""
    p = (b.M @ np.array([x, y, z, 1.0]))[:3]; b.extras.setdefault('glow', []).append([*(round(float(v), 2) for v in p), r, color])


def _shutter(b, x0, x1, z0, z1, m, inward=False):
    """Shutter with two sunk fields; the louvres are in the material (they are thinner than a pixel at game distance)."""
    f, o = (0.018, 1) if inward else (-0.018, -1); b.box(x0, x1, -0.018, 0.018, z0, z1, m); lv = getattr(m, 'louvre', None)
    if lv is None: lv = m.louvre = S.paintwood(m.name + '_lv', '#%02x%02x%02x' % tuple(int(255 * min(1, float(c) / 0.9) ** (1 / 2.2)) for c in m.avg), 'u', 0.062, 0.3, 4, tint=0.0, lap=True)
    zm = (z0 + z1) / 2
    for a, c in ((z0 + 0.07, zm - 0.035), (zm + 0.035, z1 - 0.07)): q = [(x0 + 0.05, f + o * 0.004, a), (x1 - 0.05, f + o * 0.004, a), (x1 - 0.05, f + o * 0.004, c), (x0 + 0.05, f + o * 0.004, c)]; b.quad(*(q if o < 0 else q[::-1]), lv)


H.shutter = _shutter                                                   # only in this program


def same_rooms(b, reach=0.6):
    """The arched top of a window belongs to the pane below it: same room, same light."""
    g = [i for i, m in enumerate(b.mi) if b.mats[m].name.endswith('glass')]; c = {i: np.mean([b.v[j] for j in b.f[i]], 0) for i in g}; ex = {i: np.ptp([b.v[j] for j in b.f[i]], 0) for i in g}
    for i in g:
        if ex[i][2] < 0.75:
            q = [(c[i][2] - c[j][2], j) for j in g if j != i and ex[j][2] > ex[i][2] * 1.4 and np.linalg.norm((c[i] - c[j])[:2]) < 0.12 and 0 < c[i][2] - c[j][2] < reach + ex[j][2] / 2]
            if q: b.rn[i] = b.rn[min(q)[1]]
    return b


# ---------------------------------------------------------------------------------------------------- materials of the roofs
def _hex(x, y, a):
    """Hexagonal paving, a = width across the flats → distance to the joint (m), cell numbers, position in the cell."""
    h = a * math.sqrt(3) / 2; j0 = np.round(y / h); best = None
    for dj in (-1, 0, 1):
        j = j0 + dj; o = np.where(j % 2 == 0, 0.0, 0.5); i = np.round(x / a - o); cx, cy = (i + o) * a, j * h; d = (x - cx) ** 2 + (y - cy) ** 2
        if best is None: best = [d, i, j, cx, cy]
        else: m = d < best[0]; best = [np.where(m, n, b) for n, b in zip((d, i, j, cx, cy), best)]
    _, i, j, cx, cy = best; px, py = np.abs(x - cx), np.abs(y - cy); e = a / 2 - np.maximum(px, px * 0.5 + py * math.sqrt(3) / 2); return e.astype(np.float32), i.astype(np.int64), j.astype(np.int64), (x - cx) / a, (y - cy) / a


def pavers(name, size=0.32, pal=('#b17a62', '#ba8670', '#a87059', '#c0917c', '#a0674f', '#b58069'), joint='#8f8577', seed=0, kind='square', moss=0.5, laid=1.0, lime=0.35, rough=0.7):
    """Terracotta paving of a roof terrace: every tile lies a little differently, so low light catches it. kind: square, brick, hex."""
    P = np.array([lin(x) for x in pal])

    def f(q):
        s = seed * 41 + 7; n = q.fbm(9, 4, 0.62, s + 1); big = q.fbm(0.42, 4, 0.6, s + 2); fi = q.fbm(55, 2, 0.5, s + 3); w = (q.fbm(1.7, 2, 0.5, s) - 0.5) * 0.022
        if kind == 'hex': d, i, j, fx, fy = _hex(q.x + w, q.y + w, size); d = d - 0.005; r = rand(i, j, seed=s)
        else: d, r, (fx, fy), row = courses(q.x + w, q.y + w, size, size if kind == 'square' else size / 2, 0.011, 0, 0.0 if kind == 'square' else 0.5, s); fx, fy = fx - 0.5, fy - 0.5
        k = (r * 99991).astype(int); r2, r3, r4 = rand(k, seed=s + 1), rand(k, seed=s + 2), rand(k, seed=s + 3); m = step(d, -0.001, 0.004); c = P[(r * len(P) * 0.999).astype(int)]; c = sc(c, (0.84 + 0.24 * r2) * (0.76 + 0.48 * n)); c = np.where((r3 > 0.95)[:, None], mix(c, C('#c9b196'), 0.45), c); c = sc(c, 0.78 + 0.44 * step(big, 0.25, 0.75)); st = step(q.fbm(1.1, 5, 0.65, s + 5), 0.56, 0.68); c = sc(c, 1 - 0.38 * st); lm = step(q.fbm(1.9, 5, 0.66, s + 6), 0.60, 0.72) * lime; c = mix(c, C('#cfc4b4'), lm * 0.6)
        crack = step(np.abs(fx * (r2 - 0.3) + fy * (r3 - 0.5) - 0.1), 0.012, 0.004) * (r4 > 0.90); jc = sc(C(joint), 0.55 + 0.6 * n); green = step(q.fbm(2.3, 5, 0.65, s + 8) + q.ao * 0.15, 0.52, 0.64) * moss; jc = mix(jc, C('#4c5a2c'), green); c = mix(jc, c, m); c = sc(c, 1 - 0.6 * crack); c = sc(c, 1 - 0.45 * step(q.ao, 0.15, 0.9))
        h = m * (0.006 + laid * 0.014 * (fx * (r2 - 0.5) + fy * (r4 - 0.5)) + 0.0025 * r) + step(d, 0.0, 0.014) * 0.003 + n * 0.0015 - 0.004 * crack; return dict(c=c, h=h, paint=0.0, rough=rough)
    return S.Mat(name, f, avg=P.mean(0) * 0.85, rough=rough, spec=0.35)


def clay(name, uv, w=0.21, l=0.34, pal=('#b4694a', '#a45a3f', '#c4805f', '#96523c', '#cf9a7a', '#a86a50'), seed=0, age=0.6, real=False):
    """Clay roof tiles laid in rows. uv: function (q) → metres across the rows, metres up the slope. real: the rows are modelled as
    geometry (tile_field), the material only adds the overlaps, colours, lichen and soot."""
    P = np.array([lin(x) for x in pal])

    def f(q):
        s = seed * 29 + 3; u, v = uv(q); a = u / w; col = np.floor(a); fu = a - col; jit = rand(col.astype(int), seed=s + 9) * 0.35 + 0.10 * (rand(col.astype(int), np.floor(v / l).astype(int), seed=s) - 0.5); fv = v / l + jit; row = np.floor(fv); fv = fv - row; i, j = col.astype(int), row.astype(int); r, r2, r3 = rand(i, j, seed=s + 1), rand(i, j, seed=s + 2), rand(i, j, seed=s + 3)
        up_ = np.sqrt(np.clip(1 - ((fu - 0.5) / 0.38) ** 2, 0, 1)); pan = np.clip(np.abs(fu - 0.5) * 2 - 0.66, 0, 1); n = q.fbm(6, 4, 0.62, s + 4); fi = q.fbm(42, 2, 0.5, s + 5); c = P[(r * len(P) * 0.999).astype(int)]; c = sc(c, (0.72 + 0.42 * r2) * (0.72 + 0.55 * n)); c = np.where((r3 > 0.93)[:, None], mix(c, C('#c8b39c'), 0.5), c); under = step(fv, 0.90, 1.0); c = sc(c, 1 - 0.62 * under); c = sc(c, 0.40 + 0.60 * step(up_ + pan * 1.1, 0.0, 0.5))
        li = step(q.fbm(2.7, 6, 0.68, s + 6) + 0.05 * (1 - up_), 0.60, 0.70) * age; c = mix(c, sc(C('#8f9070'), 0.55 + 0.7 * fi), li * 0.7); soot = step(q.fbm(0.7, 4, 0.6, s + 7), 0.50, 0.75) * age; c = sc(c, 1 - 0.35 * soot); c = sc(c, 1 - 0.40 * step(q.ao, 0.12, 0.8)); h = (0.0 if real else up_ * 0.055 + pan * 0.012) + (1 - fv) * 0.020 + (r - 0.5) * 0.006 + fi * 0.0012; return dict(c=c, h=h, paint=0.0, rough=0.86)
    return S.Mat(name, f, avg=P.mean(0) * 0.8, rough=0.86, spec=0.28)


def sheetmetal(name, color='#8d979c', seed=0, seam=0.0, rust=0.25, patina=0.5, uv=None, gloss=0.42, tint=0.0):
    """Zinc or lead on a roof: cloudy patina, water marks, dents, folded seams every `seam` metres (across `u`), some rust at the edges."""
    base = C(color)

    def f(q):
        s = seed * 43 + 5; u, v = uv(q) if uv else (q.u, q.v); big = q.fbm(0.7, 4, 0.6, s); n = q.fbm(4.5, 5, 0.64, s + 1); fi = q.fbm(60, 2, 0.5, s + 2); run = q.fbm((7, 7, 0.6), 4, 0.6, s + 3); c = sc(base, (0.78 + 0.34 * step(big, 0.25, 0.75)) * (0.86 + 0.26 * n)); c = mix(c, sat(base, 0.5, 1.35), step(n, 0.58, 0.72) * patina * 0.6); c = mix(c, C('#4d5357'), step(run, 0.58, 0.8) * patina * 0.45); h = (q.fbm(1.6, 3, 0.55, s + 4) - 0.5) * 0.030 + fi * 0.0003
        if seam: a = u / seam; k = np.floor(a); d = np.minimum(a - k, k + 1 - a) * seam; b = step(d, 0.020, 0.010); h = h + b * 0.022; c = sc(c, (1 - 0.35 * step(d, 0.045, 0.020) * (1 - b)) * (0.92 + 0.16 * rand(k.astype(int), seed=s))); c = mix(c, sat(base, 0.6, 1.5), b * 0.5)
        t = q.fbm(3.3, 6, 0.66, s + 6) + q.edge * 0.12 + q.ao * 0.10; k = step(t, 0.86 - 0.3 * rust, 0.93 - 0.3 * rust); rc = mix(C('#5a2f1a'), C('#a4623a'), step(fi * 0.5 + n * 0.5, 0.35, 0.65)); c = mix(c, rc, k * 0.85); c = mix(c, base * 1.5, q.edge * 0.4); c = sc(c, 1 - 0.4 * step(q.ao, 0.15, 0.9)); return dict(c=c, h=h, paint=tint * (1 - k), rough=mix(np.full(q.n, gloss, np.float32), 0.9, k))
    return S.Mat(name, f, avg=base * 0.85, rough=gloss, spec=0.55)


def leafmass(name, a, b, size=0.06, flowers=None, share=0.0, seed=0):
    """Dense foliage as the surface of a lumpy body: every cell is a leaf (or a blossom), dark gaps between them."""
    A, B2 = C(a), C(b); F = None if not flowers else np.array([lin(x) for x in flowers])

    def f(q):
        w = np.stack([q.fbm(9, 2, 0.5, seed + 5), q.fbm(9, 2, 0.5, seed + 6), q.fbm(9, 2, 0.5, seed + 7)], 1) - 0.5; f1, e, r, _ = cells((q.P + w * 0.05) * np.array([1, 1, 1.25], np.float32), size, 0.95, seed); r2, r3 = rand((r * 99991).astype(int), seed=seed + 1), rand((r * 99991).astype(int), seed=seed + 2); k = np.clip(1 - f1 / (size * 0.62), 0, 1); c = mix(A * 0.60, B2, np.clip(r * 0.85 + 0.30 * k - 0.08, 0, 1))
        if F is not None: z = step(q.fbm(2.6, 3, 0.6, seed + 3) + 0.05 * q.N[:, 2], 0.62 - 0.4 * share, 0.70 - 0.4 * share); fl = r2 < 0.15 + 0.80 * z; c = np.where(fl[:, None], sc(F[(r3 * len(F) * 0.999).astype(int)], 0.72 + 0.45 * k), c)
        gap = step(e, 0.0, size * 0.16); c = sc(c, (0.22 + 0.78 * gap) * (0.72 + 0.50 * q.fbm(3.2, 3, 0.6, seed + 4))); return dict(c=c, h=k * size * 0.42, paint=0.0, rough=0.7)
    return S.Mat(name, f, avg=(A + B2) * 0.32 if F is None else (A + B2) * 0.2 + F.mean(0) * 0.3, rough=0.7, spec=0.2, bump=0.9)


def kilim(seed=0, w=96, h=48):
    """Woven rug pattern (diamonds, steps, bands) as a picture for cushions and rugs."""
    r = np.random.default_rng(seed); P = np.array([lin(x) for x in (('#8f2f2a', '#24384f', '#d9a14a', '#efe3c8', '#4f6b52'), ('#a23b2c', '#e9d9b6', '#2f4a5e', '#c98a3a', '#5d2430'), ('#2e4f63', '#e7d6b0', '#b5452f', '#d8a043', '#1f2f3f'))[seed % 3]]); y, x = np.mgrid[0:h, 0:w]; k = np.zeros((h, w), int); per = 24; a = np.abs((x % per) - per / 2); b = np.abs((y % per) - per / 2); d = (a // 2) * 2 + (b // 2) * 2; k = np.where(d < 5, 2, np.where(d < 9, 3, np.where(d < 12, 1, 0))); bd = (y < 5) | (y >= h - 5); k = np.where(bd, np.where((x // 3) % 2 == 0, 3, 4), k); k = np.where((y == 5) | (y == h - 6), 1, k); im = P[k] * (0.88 + 0.24 * r.random((h, w, 1))); return np.dstack([im, np.ones((h, w))]).astype(np.float32)


class RK(NightKit):
    """Materials shared by the roofs (plus those of the house below)."""
    eye = (2.5, -14, 3.0)
    def __init__(k, seed, wall='#efe9dd', trim='#f3ede0', **q):
        NightKit.eye = RK.eye; super().__init__(seed, wall, trim, **{'lit': 0.5, **q}); n = f'r{seed}_'; k.n = n; k.pave = pavers(n + 'pave', seed=seed); k.cope = S.stone(n + 'cope', 'smooth', ('#b9ae9a', '#cdc2ac'), seed=seed + 1, moss=0.35, dirt=0.5); k.kerb = S.stone(n + 'kerb', 'smooth', ('#c4baa6', '#d8cdb8'), seed=seed + 2, moss=0.15, dirt=0.4); k.para = S.plaster(n + 'para', '#e9e2d4', 0.55, 'brick', seed + 5, tint=False); k.zinc2 = sheetmetal(n + 'zinc', seed=seed); k.wood = S.wood(n + 'wood', '#8a6440', 'v', 0, 0.5, seed); k.woodh = S.wood(n + 'woodh', '#8a6440', 'u', 0, 0.5, seed + 1); k.bulb = S.flat('bulb', '#ffdca4', emit=2.6, dirt=0); k.glow = S.flat('lampglow', '#ffc987', emit=1.35, dirt=0); k.glow.glow = lin('#ffd197') * 1.2; k.soil = S.flat('soil', '#3d2f24', 0.95); k.cable = S.flat('cable', '#1c1c1f', 0.6, dirt=0)
        k.vine = S.leaf('vine', '#4f6d2e', '#8fa044', 5); k.olive = S.leaf('olive', '#6d7d5a', '#a3ad86', 6); k.lemon = S.leaf('lemon', '#3d6a2c', '#6f9a3c', 7); k.ivy = S.leaf('ivy', '#2f5230', '#5c7f3c', 8); k.boug = S.leaf('boug', '#4c6b35', '#7f9a48', 9, flowers=['#c94487', '#d9689f', '#b03a76'], share=0.62)
        for m, a in ((k.vine, ('#466129', '#849544', 0.085)), (k.olive, ('#66755a', '#9ba684', 0.050)), (k.lemon, ('#365f28', '#64903a', 0.065)), (k.ivy, ('#2c4c2d', '#567838', 0.065)), (k.boug, ('#456230', '#728f44', 0.055, ('#bf4a86', '#cf6d9f', '#a53f74'), 0.42)), (k.leafs[0], ('#456b2e', '#789a40', 0.06)), (k.leafs[1], ('#385f34', '#6d914c', 0.06))): m.mass = leafmass(m.name + '_m', a[0], a[1], a[2], *a[3:], seed=len(m.name))


# ---------------------------------------------------------------------------------------------------- parts of the roofs
def slabs(b, x0, x1, y0, y1, z0, z1, m, length=0.95, bev=0.014, gap=0.006, wob=0.004, skip='u'):
    """Row of coping stones along x."""
    n = max(1, round((x1 - x0) / length)); r = b.r
    for i in range(n): a, c = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n; d = wob * (r.random() - 0.5) * 2; b.bevbox(a + (gap if i else 0), c - (gap if i < n - 1 else 0), y0 + d, y1, z0, z1 - wob + d, m, bev, skip)


def slabs_y(b, x0, x1, y0, y1, z0, z1, m, length=0.95, bev=0.014):
    """The same along y (tops of side parapets)."""
    n = max(1, round((y1 - y0) / length))
    for i in range(n): a, c = y0 + (y1 - y0) * i / n, y0 + (y1 - y0) * (i + 1) / n; b.bevbox(x0, x1, a + 0.004, c - 0.004, z0, z1, m, bev, 'ub')


def parapet(b, x0, x1, k, h=0.95, y=BACK, t=0.24, sides=(True, True), y0=1.12, m=None, cope=None):
    """Low walls behind the riding line: along the back edge and, from y0 on, along both sides."""
    m, cope = m or k.para, cope or k.cope; b.box(x0, x1, y - t, y, -0.05, h, m, 'bu'); slabs(b, x0 - 0.05, x1 + 0.05, y - t - 0.05, y + 0.03, h, h + 0.07, cope)
    for x, on in ((x0, sides[0]), (x1 - t, sides[1])):
        if on: b.box(x, x + t, y0, y - t, -0.05, h - 0.06, m, 'bu'); slabs_y(b, x - 0.04, x + t + 0.04, y0 - 0.04, y - t - 0.05, h - 0.06, h + 0.01, cope)


def edge_strip(b, x0, x1, y0, y1, z, m, out=0.07, h=0.10):
    """Metal flashing around the open sides of a flat roof, flush with the riding surface."""
    for x, d in ((x0, -1), (x1, 1)):
        a, c = (x - out, x) if d < 0 else (x, x + out); b.box(a, c, y0, y1, z - h, z, m, 'b')


def dentils(b, x0, x1, y, z, m, w=0.11, gap=0.10, h=0.12, d=0.09):
    n = int((x1 - x0 + gap) / (w + gap)); s = x0 + (x1 - x0 - n * w - (n - 1) * gap) / 2
    for i in range(n): a = s + i * (w + gap); b.box(a, a + w, y - d, y, z, z + h, m, 'bt')


def console(b, x, y, z, m, w=0.16, h=0.42, d=0.30):
    """Curved stone bracket under a cornice or balcony, seen from the front and the sides (top at z)."""
    p = [(0, -h), (0.05, -h - 0.02), (0.10, -h * 0.86), (0.09, -h * 0.60), (0.15, -h * 0.42), (d * 0.86, -h * 0.30), (d, -h * 0.14), (d, 0), (0, 0)]; pts = [(y - o, z + v) for o, v in p]
    for sx, fl in ((x - w / 2, True), (x + w / 2, False)): b.face([(sx, *q) for q in pts][::-1], m, flip=fl)
    for i in range(1, 7): b.quad((x - w / 2, *pts[i]), (x + w / 2, *pts[i]), (x + w / 2, *pts[i + 1]), (x - w / 2, *pts[i + 1]), m)


def bulbs(b, p, q, n, k, sag=0.25, power=0.42, color=WARM, r=0.030, cable=True, every=1, sockets=False):
    """String of light bulbs from p to q. Every bulb shines (one lamp per `every` bulbs)."""
    p, q = np.array(p, float), np.array(q, float); at = lambda t: p + (q - p) * t - np.array([0, 0, sag * 4 * t * (1 - t)])
    if cable: b.tube([at(i / 9) for i in range(10)], 0.008, k.cable, 3)
    for i in range(n):
        c = at((i + 0.5) / n); b.lathe([(0, -0.115), (r, -0.085), (r * 0.8, -0.045), (0, -0.028)], k.bulb, 5, *c)
        if sockets: b.lathe([(0.012, -0.05), (0.012, 0.005)], k.cable, 4, *c)
        glows(b, c[0], c[1], c[2] - 0.08, 0.12, color)
        if i % every == every // 2: b.light(c[0], c[1], c[2] - 0.08, color, power * every, r)


def lantern(b, x, y, z, k, s=1.0, power=1.1, hang=0.0):
    """Iron lantern with six panes; hang: length of its chain."""
    if hang: b.tube([(x, y, z + 0.36 * s), (x, y, z + 0.36 * s + hang)], 0.006, k.iron, 3)
    b.lathe([(0.055 * s, 0.05 * s), (0.092 * s, 0.22 * s)], k.glow, 6, x, y, z); b.lathe([(0, 0), (0.07 * s, 0), (0.075 * s, 0.05 * s), (0.05 * s, 0.05 * s)], k.iron, 6, x, y, z); b.lathe([(0.10 * s, 0.215 * s), (0.105 * s, 0.24 * s), (0.04 * s, 0.31 * s), (0.018 * s, 0.33 * s), (0, 0.37 * s)], k.iron, 6, x, y, z)
    for i in range(6): a = math.radians(60 * i); b.tube([(x + 0.060 * s * math.cos(a), y + 0.060 * s * math.sin(a), z + 0.05 * s), (x + 0.097 * s * math.cos(a), y + 0.097 * s * math.sin(a), z + 0.22 * s)], 0.006 * s, k.iron, 3)
    b.light(x, y, z + 0.14 * s, '#ffc583', power, 0.07 * s); glows(b, x, y, z + 0.14 * s, round(0.35 * s, 2), '#ffc583')


def chair(b, x, y, z, rot, m, seat=None, s=1.0):
    """Wooden coffee house chair, looking along +x."""
    with b.at(x=x, y=y, z=z, rot=rot, scale=s):
        for px, py, h in ((-0.19, -0.18, 0.84), (-0.19, 0.18, 0.84), (0.19, -0.17, 0.44), (0.19, 0.17, 0.44)): b.box(px - 0.018, px + 0.018, py - 0.018, py + 0.018, 0, h, m, 'tu' if h < 0.5 else 'u')
        b.bevbox(-0.225, 0.225, -0.215, 0.215, 0.43, 0.468, seat or m, 0.008)
        for a, c in ((0.55, 0.61), (0.68, 0.80)): b.box(-0.208, -0.182, -0.165, 0.165, a, c, m)
        for py in (-0.175, 0.165): b.box(-0.18, 0.18, py, py + 0.014, 0.20, 0.225, m, 'lr')


def table(b, x, y, z, k, r=0.38, h=0.74, top=None, cloth=None, square=False):
    top = top or k.wood; b.tube([(x, y, z + 0.03), (x, y, z + h - 0.03)], 0.026, k.iron, 6)
    for i in range(3): a = math.radians(90 + 120 * i); b.tube([(x, y, z + 0.10), (x + 0.16 * math.cos(a), y + 0.16 * math.sin(a), z + 0.05), (x + 0.27 * math.cos(a), y + 0.27 * math.sin(a), z + 0.012)], 0.014, k.iron, 4)
    if square: b.bevbox(x - r, x + r, y - r, y + r, z + h - 0.03, z + h, top, 0.01)
    else: b.lathe([(0, h - 0.035), (r - 0.012, h - 0.035), (r, h - 0.022), (r, h - 0.010), (r - 0.010, h), (0, h)], top, 14, x, y, z)
    if cloth:
        n = 16; sid = b._sid()
        for i in range(n):                                                     # square cloth over the table with hanging corners
            a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n; e = lambda a: r * 1.04; dr = lambda a: 0.20 + 0.10 * abs(math.sin(2 * a)) ; p = lambda a, rr, zz: (x + rr * math.cos(a), y + rr * math.sin(a), z + zz); w = lambda q: ((q[0] - x) / (2.6 * r) + 0.5, (q[1] - y) / (2.6 * r) + 0.5)
            q = [p(a0, 0.0, h + 0.004), p(a0, e(a0), h + 0.004), p(a1, e(a1), h + 0.004)]; b.face(q, cloth, [w(t) for t in q], 0.4); t0, t1 = p(a0, e(a0) * 1.04, h - dr(a0)), p(a1, e(a1) * 1.04, h - dr(a1)); b.face([t0, t1, q[2], q[1]], cloth, [(a0 * 0.45, 0), (a1 * 0.45, 0), (a1 * 0.45, 0.25), (a0 * 0.45, 0.25)], 0.4, smooth=sid)


def crown(b, x, y, z, rx, ry, rz, m, n=60, size=0.12, seed=None, up=0.3, fruit=None, nf=0, front=0.6, core=0.80, wind=0.25):
    """Foliage: a lumpy body made of leaves (m.mass) and loose leaves around it that break the outline."""
    r = b.r
    with b.moving(wind=wind):
        if core and hasattr(m, 'mass'): b.blob(x, y, z, rx * core, ry * core, rz * core, m.mass, int(r.integers(9999)), 0.55, 9, 6)
        for i in range(n):
            d = r.normal(size=3); d /= np.linalg.norm(d) + 1e-9
            if d[1] > front: d[1] *= -1
            q = 0.80 + 0.30 * r.random(); c = np.array([x + d[0] * rx * q, y + d[1] * ry * q, z + d[2] * rz * q]); nn = d + r.normal(size=3) * 0.55 + np.array([0, -0.35, up]); nn /= np.linalg.norm(nn); u = np.cross(nn, r.normal(size=3)); u /= np.linalg.norm(u) + 1e-9; w = np.cross(nn, u); L = size * (0.5 + 0.45 * r.random()); b.face([c - w * L, c + u * L * 0.5 + nn * L * 0.12, c + w * L, c - u * L * 0.5 + nn * L * 0.12], m, [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)])
        for i in range(nf): a = r.uniform(-2.6, -0.5); e = r.uniform(-0.9, 0.7); c = (x + rx * 0.92 * math.cos(a) * math.cos(e), y + ry * 0.92 * math.sin(a) * math.cos(e), z + rz * 0.92 * math.sin(e)); b.lathe([(0, -0.045), (0.034, -0.018), (0.034, 0.016), (0, 0.045)], fruit, 5, *c)


def jar(b, x, y, z, m, s=1.0, kind=0, n=10):
    """Clay pots: 0 flower pot, 1 round jar, 2 tall amphora."""
    p = (((0, 0), (0.17, 0), (0.235, 0.36), (0.262, 0.36), (0.262, 0.43), (0.225, 0.43), (0.215, 0.39), (0, 0.39)), ((0, 0), (0.16, 0), (0.27, 0.18), (0.29, 0.32), (0.22, 0.48), (0.18, 0.53), (0.22, 0.57), (0.17, 0.57), (0, 0.54)), ((0, 0), (0.12, 0), (0.24, 0.30), (0.26, 0.52), (0.16, 0.78), (0.11, 0.86), (0.15, 0.92), (0.11, 0.92), (0, 0.88)))[kind]; b.lathe([(r * s, h * s) for r, h in p], m, n, x, y, z)


def tree_pot(b, x, y, z, k, s=1.0, kind='olive', pot=None):
    """Small tree in a big clay pot: olive (grey, loose), lemon (dark, with fruits), cypress (slim cone), bougainvillea."""
    jar(b, x, y, z, pot or k.terra, s * 0.95, 0); t = z + 0.38 * s; r = b.r
    if kind == 'cypress':
        for i in range(5): q = i / 4; crown(b, x, y, t + (0.22 + 0.34 * i) * s, (0.24 - 0.17 * q) * s, (0.24 - 0.17 * q) * s, 0.26 * s, k.ivy, int(26 - 12 * q), 0.085 * s)
        return
    b.tube([(x, y, t), (x + 0.03 * s, y, t + 0.35 * s), (x - 0.02 * s, y, t + 0.75 * s)], [0.032 * s, 0.026 * s, 0.018 * s], k.wood, 5); m = {'olive': k.olive, 'lemon': k.lemon, 'boug': k.boug}[kind]; n, L = {'olive': (34, 0.095), 'lemon': (30, 0.11), 'boug': (36, 0.09)}[kind]
    for dx, dz, q in ((-0.22, 0.86, 0.95), (0.20, 0.92, 1.0), (0.0, 1.22, 0.85)): b.tube([(x, y, t + 0.55 * s), (x + dx * 0.8 * s, y, t + dz * 0.95 * s)], 0.012 * s, k.wood, 3); crown(b, x + dx * s, y + 0.04 * r.random(), t + dz * s, 0.30 * q * s, 0.28 * q * s, 0.25 * q * s, m, n, L * s, fruit=k.flowers[2] if kind == 'lemon' else None, nf=4 if kind == 'lemon' else 0)


TINS = ('#c33a2c', '#2f6e52', '#d9a441', '#2f5d8a', '#e8e2d2')


def tin(b, x, y, z, k, s=1.0, col=None, plant='flower'):
    """An empty olive oil tin used as a flower pot."""
    i = int(b.r.integers(len(TINS))) if col is None else col; m = S.metal(f'tin{i}', TINS[i], 0.45, i, gloss=0.5); w = 0.125 * s; b.bevbox(x - w, x + w, y - w, y + w, z, z + 0.33 * s, m, 0.012); b.box(x - w - 0.002, x + w + 0.002, y - w - 0.002, y - w, z + 0.10 * s, z + 0.23 * s, k.white if i < 4 else S.flat('tinred', '#b23a2c', 0.5), 'btu'); H.foliage(b, x, y, z + 0.47 * s, 0.21 * s, k, int(20 * s), int(b.r.integers(4)) if plant == 'flower' else None)


def _loose(b, c, L, m, r, tilt=(0, -0.75, 0.65), sp=0.5, fat=0.8):
    """One leaf that looks roughly towards `tilt`."""
    nn = np.array(tilt, float) + r.normal(size=3) * sp; nn /= np.linalg.norm(nn); u = np.cross(nn, r.normal(size=3)); u /= np.linalg.norm(u) + 1e-9; w = np.cross(nn, u); b.face([c - w * L, c + u * L * fat, c + w * L, c - u * L * fat], m, [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)])


def vine_roof(b, x0, x1, y0, y1, z, k, n=150, hang=11, m=None):
    """Vine on a pergola: flat masses of leaves, loose leaves on top, strands hanging down in front."""
    r = b.r; m = m or k.vine; nb = max(3, round((x1 - x0) / 0.62))
    with b.moving(wind=0.2):
        for i in range(nb):
            for j, (y, q) in enumerate(((y0 + 0.10, 0.9), (y0 + 0.75, 1.0), ((y0 + y1) / 2 + 0.4, 1.15))): b.blob(x0 + (x1 - x0) * (i + 0.5 + 0.25 * r.normal()) / nb, y + 0.1 * r.normal(), z + 0.03 + 0.05 * r.random(), 0.42 * q, 0.40 * q, 0.13 + 0.05 * r.random(), m.mass, int(r.integers(9999)), 0.6, 8, 4)
        for i in range(n): _loose(b, np.array([r.uniform(x0, x1), y0 - 0.12 + (y1 - y0) * r.random() ** 2, z + 0.02 + 0.17 * r.random()]), 0.07 + 0.045 * r.random(), m, r)
    for i in range(hang):
        x = x0 + (x1 - x0) * (i + 0.2 + 0.6 * r.random()) / hang; L0 = 0.15 + 0.45 * r.random() ** 2; q = int(3 + L0 * 13)
        with b.moving(wind=lambda p: 0.2 + 0.5 * max(0.0, z - p[2])):
            for j in range(q): t = (j + 0.5) / q; _loose(b, np.array([x + 0.05 * r.normal(), y0 - 0.06 + 0.04 * r.normal(), z + 0.05 - L0 * t]), 0.08 * (1.1 - 0.4 * t), m, r, (0, -1, 0.35), 0.45)


def pergola(b, x0, x1, y0, y1, z, k, h=2.35, bays=2, rafters=7, vine=True):
    for i in range(bays + 1):
        x = x0 + (x1 - x0) * i / bays
        for y in (y0, y1): b.bevbox(x - 0.05, x + 0.05, y - 0.05, y + 0.05, z, z + h, k.wood, 0.01, 'tu'); b.box(x - 0.08, x + 0.08, y - 0.08, y + 0.08, z, z + 0.09, k.iron, 'u')
        if i < bays: pass
    for y in (y0, y1): b.bevbox(x0 - 0.22, x1 + 0.22, y - 0.045, y + 0.045, z + h, z + h + 0.13, k.woodh, 0.01)
    for i in range(rafters): x = x0 + (x1 - x0) * i / (rafters - 1); b.box(x - 0.03, x + 0.03, y0 - 0.32, y1 + 0.2, z + h + 0.13, z + h + 0.22, k.wood)
    if vine: vine_roof(b, x0 - 0.2, x1 + 0.2, y0 - 0.3, y1, z + h + 0.2, k)


def bench(b, x0, x1, y, z, k, seeds=(1, 2, 0), d=0.6):
    """Masonry bench along a wall (back at y) with kilim cushions."""
    b.bevbox(x0, x1, y - d, y, z, z + 0.36, k.para, 0.02, 'b'); n = max(1, round((x1 - x0) / 0.85)); mats = [S.printed(f'kilim{s}', kilim(s), 0.25, 0.9) for s in seeds]
    for i in range(n):
        a, c = x0 + (x1 - x0) * i / n + 0.02, x0 + (x1 - x0) * (i + 1) / n - 0.02; m = mats[i % len(mats)]; t = z + 0.36; f = y - d + 0.02
        b.face([(a, f, t), (c, f, t), (c, f - 0.01, t + 0.10), (a, f - 0.01, t + 0.10)], m, [(0, 0), (1, 0), (1, .25), (0, .25)]); b.face([(a, f - 0.01, t + 0.10), (c, f - 0.01, t + 0.10), (c, y - 0.10, t + 0.12), (a, y - 0.10, t + 0.12)], m, [(0, .25), (1, .25), (1, 1), (0, 1)]); b.face([(a + 0.04, y - 0.20, t + 0.11), (c - 0.04, y - 0.20, t + 0.11), (c - 0.05, y - 0.03, t + 0.50), (a + 0.05, y - 0.03, t + 0.50)], mats[(i + 1) % len(mats)], [(0, 0), (1, 0), (1, 1), (0, 1)])


def floor_wall(b, x0, x1, z0, z1, holes, mat, reveal, i=0, depth=0.18, y=FRONT):
    """One storey of the front wall. Storeys lie 1.5 mm behind each other: separate pieces in the picture, so lower ones may be coarser."""
    b.wall(x0, x1, z0, z1, y + 0.0015 * i, holes, mat, depth, reveal)


def side_walls(b, w, k, holes=(), top=-0.10, m=None, y0=FRONT, cut=(-4.3, -8.6)):
    """Left wall (seen often) with windows, right wall plain. holes in local axes: x from the back (0) to the street."""
    m = m or k.plain; d = BACK - y0; zs = [top, *cut, DOWN]
    for i in range(3):
        with b.at(x=0.0015 * i, y=BACK, rot=-90): b.wall(0, d, zs[i + 1], zs[i], 0, [h for h in holes if zs[i + 1] < h[2] < zs[i]], m, 0.16, k.trim)
        with b.at(x=w - 0.0015 * i, y=y0, rot=90): b.wall(0, d, zs[i + 1], zs[i], 0, [], m, 0.16, k.trim)


def left_wall(b): return b.at(y=BACK, rot=-90)


CORNICE = [(0.0, 0.0), (0.05, 0.03), (0.07, 0.10), (0.05, 0.13), (0.10, 0.20), (0.18, 0.27), (0.20, 0.33), (0.20, 0.40), (0.0, 0.41)]


def street_lamp(b, x, y, z, k, power=4.5, out=0.75):
    """Wall lamp of the old town on a long iron arm."""
    b.tube([(x, y, z), (x, y - out * 0.5, z + 0.16), (x, y - out, z + 0.12)], 0.018, k.iron, 5); b.tube([(x, y, z - 0.35), (x, y - out * 0.35, z - 0.02), (x, y - out * 0.6, z + 0.14)], 0.012, k.iron, 4); lantern(b, x, y - out, z - 0.36, k, 1.35, power)


# ---------------------------------------------------------------------------------------------------- stone fronts of the 19th century
def _strokes(w, h, draw, soft=0.5, k=3):
    """Carved relief from a drawing: round shoulders (distance from the outline). draw(d, X, W): X(x, y) → pixel, W(size) → pixels."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as nd
    im = Image.new('L', (w * k, h * k), 0); d = ImageDraw.Draw(im); draw(d, lambda x, y: (x * h * k, (1 - y) * h * k), lambda a: a * h * k); a = np.asarray(im) > 127; e = nd.distance_transform_edt(a) / (h * k); r = np.sqrt(np.clip(e / (0.075 * soft * 2), 0, 1)); r = nd.gaussian_filter(r, k * 0.6); return r.reshape(h, k, w, k).mean((1, 3)).astype(np.float32)


def _dot(d, X, W, x, y, r): a, b = X(x, y); q = W(r); d.ellipse((a - q, b - q, a + q, b + q), fill=255)
def _leaf(d, X, W, x, y, a, L, w=0.32):
    """Pointed leaf from (x, y) in direction a (degrees)."""
    c, s_ = math.cos(math.radians(a)), math.sin(math.radians(a)); p = [(x + L * t * c - o * L * w * math.sin(math.pi * t) * s_, y + L * t * s_ + o * L * w * math.sin(math.pi * t) * c) for o in (1, -1) for t in ((0, .2, .4, .6, .8, 1) if o > 0 else (1, .8, .6, .4, .2))]; d.polygon([X(*q) for q in p], fill=255)
def _curl(d, X, W, x, y, r, a0, turns, w, sg=1):
    """Spiral ending in a ball."""
    n = int(40 * turns); p = [(x + r * (1 - .78 * t) * math.cos(math.radians(a0) + sg * 2 * math.pi * turns * t), y + r * (1 - .78 * t) * math.sin(math.radians(a0) + sg * 2 * math.pi * turns * t)) for t in np.linspace(0, 1, n)]
    for i, q in enumerate(p): _dot(d, X, W, *q, w * (1 - 0.45 * i / n))
    _dot(d, X, W, *p[-1], w * 1.5)


def orn_swag(n=2):
    """Garland of fruit between ribbons, n times. Height 1, width 2.2 n."""
    def dr(d, X, W):
        for i in range(n):
            o = 2.2 * i
            for t in np.linspace(0, 1, 19): x = o + 0.16 + 1.88 * t; y = 0.80 - 0.52 * 4 * t * (1 - t) * 0.95; r = 0.055 + 0.075 * math.sin(math.pi * t); _dot(d, X, W, x, y, r); _dot(d, X, W, x + 0.02, y + r * 0.9, r * 0.45); _dot(d, X, W, x - 0.03, y - r * 0.95, r * 0.45)
            for x in (o + 0.12, o + 2.08): _dot(d, X, W, x, 0.84, 0.10); _leaf(d, X, W, x, 0.78, -80, 0.55, 0.13); _leaf(d, X, W, x, 0.78, -104, 0.46, 0.13); _leaf(d, X, W, x, 0.86, 30, 0.26); _leaf(d, X, W, x, 0.86, 150, 0.26)
    return _strokes(int(56 * 2.2 * n), 56, dr)


def orn_scroll(n=3):
    """Running acanthus scroll (frieze). Height 1, width 2 n."""
    def dr(d, X, W):
        for i in range(n):
            o = 2 * i + 1; up = 1 if i % 2 == 0 else -1; _curl(d, X, W, o, 0.5, 0.36, -170 * up, 1.35, 0.052, up)
            for t in (0.03, 0.13, 0.24, 0.36, 0.50, 0.66): rr = 0.36 * (1 - 0.78 * t); a = -170 * up + up * 486 * t; _leaf(d, X, W, o + rr * math.cos(math.radians(a)), 0.5 + rr * math.sin(math.radians(a)), a + 48 * up, 0.30 * (1 - 0.35 * t), 0.36)
            for t in np.linspace(0, 1, 26): _dot(d, X, W, o - 1 + 0.72 * t, 0.5 - 0.30 * up * math.sin(math.pi * t) , 0.045)
            for a in range(0, 360, 60): _leaf(d, X, W, o, 0.5, a, 0.15, 0.45)
    return _strokes(int(56 * 2 * n), 56, dr)


def orn_cartouche():
    """Oval shield with scrolls, shell and laurel. 2 wide, 1 high."""
    def dr(d, X, W):
        for sg in (-1, 1): _curl(d, X, W, 1 + sg * 0.42, 0.66, 0.17, 90, 1.1, 0.035, -sg); _curl(d, X, W, 1 + sg * 0.40, 0.24, 0.14, -90, 1.1, 0.032, sg); [_leaf(d, X, W, 1 + sg * (0.55 + 0.07 * j), 0.30 + 0.055 * j - 0.012 * j * j, (90 - sg * 62) + sg * 8 * j, 0.24, 0.30) for j in range(6)]; [_leaf(d, X, W, 1 + sg * (0.55 + 0.07 * j), 0.30 + 0.055 * j - 0.012 * j * j, (90 - sg * 118) + sg * 8 * j, 0.20, 0.30) for j in range(6)]
        for a in range(20, 170, 20): _leaf(d, X, W, 1, 0.74, a, 0.25, 0.16)
        a, b = X(1, 0.46), W(0.23); c = W(0.30); d.ellipse((a[0] - b, a[1] - c, a[0] + b, a[1] + c), fill=255); b2, c2 = W(0.185), W(0.255); d.ellipse((a[0] - b2, a[1] - c2, a[0] + b2, a[1] + c2), fill=0); b2, c2 = W(0.16), W(0.225); d.ellipse((a[0] - b2, a[1] - c2, a[0] + b2, a[1] + c2), fill=255)
    return _strokes(112, 56, dr)


def orn_rosettes(n=4):
    """Flowers in square coffers. 1 high, n wide."""
    def dr(d, X, W):
        for i in range(n):
            for a in range(0, 360, 45): _leaf(d, X, W, i + 0.5, 0.5, a, 0.33, 0.36)
            _dot(d, X, W, i + 0.5, 0.5, 0.10); m = 0.07; p, q = X(i + m, 1 - m), X(i + 1 - m, m); t = int(W(0.045))
            d.rectangle((*p, *q), outline=255, width=t)
    return _strokes(56 * n, 56, dr)


def orn_baluster(n=6):
    """Row of turned balusters in front of a dark gap. 1 high, 0.42 n wide."""
    def dr(d, X, W):
        prof = [(0, .10), (.06, .10), (.07, .055), (.12, .05), (.22, .115), (.34, .13), (.46, .10), (.60, .06), (.74, .05), (.82, .055), (.84, .085), (.90, .085), (.91, .11), (1, .11)]
        for i in range(n): x = 0.42 * (i + 0.5); d.polygon([X(x - r, y) for y, r in prof] + [X(x + r, y) for y, r in prof[::-1]], fill=255)
    return _strokes(int(56 * 0.42 * n), 56, dr, 1.0)


def carved(name, im, color='#e2d8c4', depth=0.035, seed=0, gap=None, tint=0.0):
    """Stone with a carved relief from a height picture; dirt lies in the hollows. gap: colour of deep hollows (between balusters)."""
    pic = np.dstack([im, im, im, np.ones_like(im)]); base = C(color)

    def f(q):
        t = S.sample(pic, q.uv[:, 0], q.uv[:, 1], False, 2.0)[:, 0]; n = q.fbm(7, 4, 0.62, seed + 3); c = sc(base, (0.86 + 0.28 * n) * (0.74 + 0.34 * step(t, 0.0, 0.7))); c, dd = weather(q, c, 0.45, 0.4, seed, '#6f665c', '#8b8274')
        if gap: c = mix(C(gap), c, step(t, 0.05, 0.35))
        return dict(c=c, h=t * depth + n * 0.0015, paint=tint * (1 - 0.5 * dd), rough=0.88)
    return S.Mat(name, f, avg=base * 0.8, rough=0.88, spec=0.25)


class SK(RK):
    """Limestone apartment house of the 1890s: walls may be tinted, carved parts stay as they are."""
    def __init__(k, seed, wall='#ece4d4', carve='#e6dcc9', door='#4a3527', **q):
        super().__init__(seed, wall, '#e9e0ce', **{'wood': door, 'age': 0.4, **q}); n = k.n; pal = tuple('#%02x%02x%02x' % tuple(int(v * f) for v in (int(wall[i:i + 2], 16) for i in (1, 3, 5))) for f in (0.94, 0.98, 1.0, 0.96)); k.wall = S.stone(n + 'wall', 'ashlar', pal, '#b0a691', 0.86, 0.36, 0.006, 0.42, 0.0, seed, 0.35, 1.0); k.rust = S.stone(n + 'rust', 'ashlar', pal, '#8d8371', 0.95, 0.42, 0.030, 0.5, 0.0, seed + 1, 0.8, 0.9); k.plain = S.plaster(n + 'side', '#d9d0c0', 0.55, 'brick', seed + 3, tint=True); k.trim = S.stone(n + 'trim', 'smooth', (carve, '#efe7d6'), seed=seed, dirt=0.42, chip=0.6)
        k.swag, k.scroll, k.cart, k.ros, k.bal = (carved(n + a, im(), carve, d, seed, g) for a, im, d, g in (('swag', lambda: orn_swag(1), 0.06, None), ('scroll', orn_scroll, 0.045, None), ('cart', orn_cartouche, 0.06, None), ('ros', lambda: orn_rosettes(2), 0.04, None), ('bal', orn_baluster, 0.10, '#2a2621'))); k.sash = S.paintwood(n + 'sash2', '#ded3bf', 'v', 0, 0.35, seed + 2, tint=0.0)


def ornament(b, x0, x1, z0, z1, y, m, d=0.0): b.face([(x0, y - d, z0), (x1, y - d, z0), (x1, y - d, z1), (x0, y - d, z1)], m, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.5)


def french(b, x, z, w, h, y, k, arch=0.0, hood='cornice', depth=0.24, transom=0.46, kick=0.30, frame=0.15, cols=1, key=True, consoles=True, sill=False):
    """French window: two glazed leaves, light above, moulded stone surround, keystone, hood on brackets. Returns the hole for the wall."""
    x1, z1 = x + w, z + h; e = y + depth * 0.62; rn = float(b.r.random()); g = e + 0.035; zs = z1 - arch; ss = k.sash; p = arch_pts(x, x1, zs, arch) if arch else [(x, z1), (x1, z1)]
    b.face([(x, g, z), (x1, g, z)] + [(q[0], g, q[1]) for q in p[::-1]], k.glass, [(0, 0), (1, 0)] + [((q[0] - x) / w, (q[1] - z) / h) for q in p[::-1]], rn)
    zt = z1 - max(arch, 0) - (transom if not arch else 0.02); bar = lambda a, c, u, v, d=0.0, sk='b': b.box(a, c, e + d, g + 0.01, u, v, ss, sk)
    bar(x, x + 0.055, z, zs, 0, 'bltu'); bar(x1 - 0.055, x1, z, zs, 0, 'brtu'); m = (x + x1) / 2; bar(m - 0.045, m + 0.045, z, zt, -0.012, 'btu'); bar(x + 0.05, x1 - 0.05, zt, zt + 0.07, -0.02, 'blru')
    if not arch: bar(x + 0.05, x1 - 0.05, z1 - 0.05, z1, 0, 'bt'); bar(m - 0.018, m + 0.018, zt + 0.07, z1, 0.006, 'blrtu')
    else: [b.tube([(m, e + 0.02, zt + 0.05), (q[0], e + 0.02, q[1])], 0.014, ss, 4) for q in (p[len(p) // 4], p[len(p) // 2], p[len(p) * 3 // 4])]
    for a, c in ((x + 0.055, m - 0.045), (m + 0.045, x1 - 0.055)):
        if kick: bar(a, c, z, z + kick, 0.0, 'blr'); H.panel(b, a + 0.05, c - 0.05, z + 0.05, z + kick - 0.04, e, ss, 0.02, 0.010)
        n = 3 if h - kick > 1.6 else 2
        for i in range(1, n): zz = z + kick + (zt - z - kick) * i / n; bar(a, c, zz - 0.014, zz + 0.014, 0.012, 'blrtu')
        for i in range(1, cols): xx = a + (c - a) * i / cols; bar(xx - 0.012, xx + 0.012, z + kick, zt, 0.012, 'blrtu')
    f = frame; o = 0.05; T = k.trim
    if f:
        for a, sd in ((x - f, 0), (x1, 1)): b.bevbox(a, a + f, y - o, y + 0.02, z, zs, T, 0.014, 'bu'); q = a + (f - 0.055 if sd == 0 else 0.0); b.box(q, q + 0.055, y - o - 0.018, y - o + 0.01, z, zs, T, 'btu')
        if arch:
            a, c = p, arch_pts(x - f, x1 + f, zs, arch + f)
            for i in range(len(a) - 1): A0, A1, C0, C1 = a[i], a[i + 1], c[i], c[i + 1]; b.quad((A0[0], y - o, A0[1]), (A1[0], y - o, A1[1]), (C1[0], y - o, C1[1]), (C0[0], y - o, C0[1]), T); b.quad((C0[0], y - o, C0[1]), (C1[0], y - o, C1[1]), (C1[0], y + .02, C1[1]), (C0[0], y + .02, C0[1]), T); b.quad((A0[0], y + .02, A0[1]), (A1[0], y + .02, A1[1]), (A1[0], y - o, A1[1]), (A0[0], y - o, A0[1]), T)
        else: b.box(x - f - 0.03, x1 + f + 0.03, y - o, y + 0.02, z1, z1 + f, T, 'b')
        if key: kz = z1 - 0.03; b.prism([(m - 0.075, kz), (m + 0.075, kz), (m + 0.115, z1 + f + 0.05), (m - 0.115, z1 + f + 0.05)], y - o - 0.055, y, T, caps='near')
    t = z1 + f; a, c = x - f - 0.05, x1 + f + 0.05
    if hood in ('cornice', 'pediment', 'arc'):
        b.cornice(a, c, y, t + 0.04, [(0.05, 0), (0.07, 0.03), (0.08, 0.07), (0.17, 0.11), (0.18, 0.15), (0.0, 0.17)], T)
        if consoles: [console(b, q, y, t + 0.05, T, 0.11, 0.30, 0.15) for q in (a + 0.06, c - 0.06)]
        if hood == 'pediment': top = t + 0.19; b.prism([(a - 0.14, top), (c + 0.14, top), (c + 0.14, top + 0.05), (m, top + 0.40), (a - 0.14, top + 0.05)], y - 0.15, y, T, caps='near'); ornament(b, m - 0.30, m + 0.30, top + 0.04, top + 0.27, y - 0.155, k.ros if w < 0.9 else k.cart)
        if hood == 'arc': top = t + 0.19; b.prism([(a - 0.12, top)] + [(c + 0.12, top)] + arch_pts(a - 0.12, c + 0.12, top + 0.03, 0.30, 8)[::-1], y - 0.15, y, T, caps='near'); ornament(b, m - 0.34, m + 0.34, top + 0.03, top + 0.29, y - 0.155, k.cart)
    if sill: b.bevbox(x - f - 0.05, x1 + f + 0.05, y - 0.12, y + 0.03, z - 0.09, z, T, 0.014, 'b')
    return (x, x1, z, z1, arch)


def iron_rail(b, p, q, z, k, h=0.95, step_=0.14, rich=True, r=0.0095):
    """Wrought iron railing from p to q (points x, y): bars, rings and rails. Bars and rings are flat strips that face outwards (right
    side of the way p → q), far cheaper than round bars and the same in the picture."""
    L = math.hypot(q[0] - p[0], q[1] - p[1]); n = max(2, round(L / step_)); dx, dy = (q[0] - p[0]) / L, (q[1] - p[1]) / L; P = lambda s_, zz: (p[0] + dx * s_, p[1] + dy * s_, zz)
    for i in range(n + 1): s_ = L * i / n; b.quad(P(s_ - r, z + 0.05), P(s_ + r, z + 0.05), P(s_ + r, z + h), P(s_ - r, z + h), k.iron)
    b.tube([P(0, z + h), P(L, z + h)], 0.022, k.iron, 5)
    for zz, rr in ((z + 0.06, 0.012),) + (((z + h - 0.17, 0.009), (z + 0.23, 0.009)) if rich else ()): b.quad(P(0, zz - rr), P(L, zz - rr), P(L, zz + rr), P(0, zz + rr), k.iron)
    if rich:
        c = L / n * 0.42; m = 6; sid = [(math.cos(2 * math.pi * j / m), math.sin(2 * math.pi * j / m)) for j in range(m + 1)]
        for i in range(n):
            s_ = L * (i + 0.5) / n
            for (c0, s0), (c1, s1) in zip(sid, sid[1:]): b.quad(P(s_ + c * c0 * 0.76, z + h - 0.092 + c * s0 * 0.76), P(s_ + c * c0, z + h - 0.092 + c * s0), P(s_ + c * c1, z + h - 0.092 + c * s1), P(s_ + c * c1 * 0.76, z + h - 0.092 + c * s1 * 0.76), k.iron)


def balcony(b, x0, x1, z, y, k, out=0.62, rail='iron', brackets=2, h=0.92, rich=True):
    """Stone slab with a moulded edge on brackets. rail: 'iron' or 'stone' (balusters)."""
    f = y - out; T = k.trim; b.bevbox(x0, x1, f, y, z - 0.13, z, T, 0.02, 'b'); b.box(x0 + 0.05, x1 - 0.05, f + 0.05, y, z - 0.21, z - 0.13, T, 'bt')
    for i in range(brackets): console(b, x0 + 0.22 + (x1 - x0 - 0.44) * i / max(1, brackets - 1), y, z - 0.20, T, 0.17, 0.46, out * 0.80)
    if rail == 'iron':
        iron_rail(b, (x0 + 0.04, f + 0.04), (x1 - 0.04, f + 0.04), z, k, h, 0.145, rich); [iron_rail(b, p, q, z, k, h, 0.17, False) for p, q in (((x0 + 0.04, y), (x0 + 0.04, f + 0.04)), ((x1 - 0.04, f + 0.04), (x1 - 0.04, y)))]
    else:
        n = max(1, round((x1 - x0) / 0.95)); t = 0.13
        for i in range(n): a, c = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n; ornament(b, a + 0.05, c - 0.05, z + 0.12, z + h - 0.13, f + 0.03, k.bal)
        for i in range(n + 1): a = x0 + (x1 - x0) * i / n; b.box(max(x0, a - 0.075), min(x1, a + 0.075), f, f + t, z, z + h - 0.1, T, 'btu')
        b.box(x0, x1, f, f + t, z, z + 0.12, T, 'bu'); b.bevbox(x0 - 0.03, x1 + 0.03, f - 0.035, f + t + 0.03, z + h - 0.13, z + h, T, 0.02, '')
        for x, d in ((x0, 1), (x1, -1)): b.box(min(x, x + d * t), max(x, x + d * t), f + t, y, z, z + h - 0.12, T, 'btu'); b.box(min(x, x + d * t) - 0.02, max(x, x + d * t) + 0.02, f + t, y, z + h - 0.13, z + h, T, 'bf')


def pilaster(b, x0, x1, z0, z1, y, k, d=0.07, flutes=4):
    """Flat fluted pillar with base and a leafy capital."""
    T = k.trim; w = x1 - x0; b.box(x0 - 0.03, x1 + 0.03, y - d - 0.03, y, z0, z0 + 0.26, T, 'b'); b.box(x0, x1, y - d, y, z0 + 0.26, z1 - 0.42, T, 'btu')
    for i in range(flutes): a = x0 + w * (i + 0.5) / flutes; b.quad((a - w / flutes * 0.28, y - d - 0.001, z0 + 0.40), (a + w / flutes * 0.28, y - d - 0.001, z0 + 0.40), (a + w / flutes * 0.28, y - d - 0.001, z1 - 0.52), (a - w / flutes * 0.28, y - d - 0.001, z1 - 0.52), k.flute if hasattr(k, 'flute') else _flute(k))
    b.cornice(x0, x1, y - d, z1 - 0.44, [(0, 0), (0.03, 0.02), (0.03, 0.05), (0, 0.06)], T); b.prism([(x0 + 0.01, z1 - 0.38), (x1 - 0.01, z1 - 0.38), (x1 + 0.05, z1 - 0.09), (x0 - 0.05, z1 - 0.09)], y - d - 0.03, y, T, caps='none'); ornament(b, x0 - 0.03, x1 + 0.03, z1 - 0.38, z1 - 0.09, y - d - 0.031, k.cart); b.box(x0 - 0.07, x1 + 0.07, y - d - 0.07, y, z1 - 0.09, z1, T, 'b')


def _flute(k): m = k.trim; k.flute = S.Mat(k.n + 'flute', lambda q: {**(r := m.f(q)), 'c': r['c'] * 0.62}, avg=m.avg * 0.6, rough=0.9); return k.flute


# ---------------------------------------------------------------------------------------------------- 1. rideable roofs
def flat_roof(b, w, k, floor, back=BACK - 0.2, kerb=True, cornice=True):
    """Walking surface, stone kerb (0.07 m) at the front edge, cornice with teeth below it, flush metal edges left and right."""
    b.quad((0, -1.30, 0), (w, -1.30, 0), (w, back, 0), (0, back, 0), floor, 0.5); edge_strip(b, 0, w, -1.30, 1.10, 0, k.zinc2)
    if kerb: slabs(b, -0.08, w + 0.08, FRONT - 0.24, -1.30, -0.045, 0.06, k.kerb, 1.15, 0.02)
    b.quad((0, FRONT + 0.004, -0.50), (w, FRONT + 0.004, -0.50), (w, FRONT + 0.004, 0.0), (0, FRONT + 0.004, 0.0), k.trim)
    if cornice: b.cornice(0, w, FRONT, -0.50, CORNICE, k.trim); dentils(b, 0.05, w - 0.05, FRONT - 0.05, -0.37, k.trim)


def done(b, top, surf, lit=(0.72, 0.45)):
    """Riding line and the share of lit windows (top storey, below)."""
    b.extras.update(kind='roof', top=top, surf=surf); same_rooms(b); return light_up(b, lambda x, y, z: 1.0 if y > 0 and z > 0 else lit[0] if z > -3.8 else lit[1])


def roof_terrace_7():
    """Town house with a two-storey bay; on its roof a pergola with vines, a tea table, pots and the lit stair house."""
    b = B('roof_terrace_7', 71); k = RK(71, '#f1ebdf', '#f7f2e6', age=0.45, wood='#2f5a52'); w = 7.0; zs = (-0.50, -3.45, -6.50, -9.55, DOWN); hs = [[], [], [], []]; F = FRONT
    flat_roof(b, w, k, k.pave); H.cumba(b, 2.15, 4.85, zs[2] - 0.25, zs[0] - 0.42, k, 0.62, 2, 3, y=F, flowers=True)
    for i in range(3):
        for x in (0.66, 5.39): hs[i].append(H.sash_window(b, x, zs[i + 1] + 0.84, 0.95, 1.62, F, k, hood=('cornice', 'pediment', 'cornice')[i], shutters=k.door, open_=0.5 if i == 1 and x < 1 else 0.0, flowers=i == 0))
        b.cornice(0, w, F, zs[i + 1] - 0.10, [(0, 0), (0.05, 0.03), (0.06, 0.10), (0.02, 0.14), (0, 0.16)], k.trim)
    hs[3] += [H.door(b, 5.2, DOWN + 0.15, 1.15, 2.6, F, k, arch=0.42, lamp=False), H.sash_window(b, 0.75, DOWN + 1.0, 0.95, 1.6, F, k, hood='none', grille=True), H.sash_window(b, 2.45, DOWN + 1.0, 0.95, 1.6, F, k, hood='none', grille=True)]
    for i in range(4): floor_wall(b, 0, w, zs[i + 1], zs[i], hs[i], k.wall, k.trim, i)
    for x in (0.0, w - 0.30): b.box(x, x + 0.30, F - 0.035, F, zs[3], zs[0], k.stone, 'btu')
    b.box(-0.02, w + 0.02, F - 0.05, F, DOWN, DOWN + 0.62, k.stone, 'b'); street_lamp(b, 4.55, F, -9.0, k)
    with left_wall(b): sh = [H.sash_window(b, 4.7, -2.6, 0.8, 1.5, 0, k, hood='none', frame=0.08), H.sash_window(b, 1.6, -2.6, 0.8, 1.5, 0, k, hood='none', frame=0.08), H.sash_window(b, 4.7, -7.6, 0.8, 1.5, 0, k, hood='none', frame=0.08)]; H.ac_unit(b, 3.1, 0, -2.9, k); b.tube([(5.9, -0.07, -0.45), (5.9, -0.07, DOWN)], 0.05, k.zinc, 6); H.cables(b, 0, 6.4, 0, -3.7, k, 2, 3)
    side_walls(b, w, k, sh)
    # on the roof
    parapet(b, 0, w, k); pergola(b, 0.75, 3.95, 2.05, 4.25, 0, k, 2.30, 2, 7); bulbs(b, (0.55, 1.98, 2.36), (2.35, 1.98, 2.36), 6, k, 0.16); bulbs(b, (2.35, 1.98, 2.36), (4.15, 1.98, 2.36), 6, k, 0.16); lantern(b, 2.35, 3.0, 1.62, k, 1.25, 1.5, 0.35)
    table(b, 2.30, 2.75, 0, k, 0.42, top=k.trim); chair(b, 1.45, 2.65, 0, 8, k.door, k.woodh); chair(b, 3.15, 2.85, 0, 188, k.door, k.woodh); bench(b, 1.0, 3.7, 4.74, 0, k)
    b.lathe([(0, 0), (0.05, 0), (0.085, 0.05), (0.075, 0.12), (0.045, 0.15), (0.03, 0.20), (0, 0.22)], S.flat('teapot', '#b9bec2', 0.3, spec=0.9), 8, 2.22, 2.80, 0.74)
    for dx, dy in ((0.18, -0.14), (-0.16, -0.20)): b.lathe([(0.0, 0), (0.05, 0.004), (0.022, 0.012), (0.018, 0.05), (0.028, 0.09), (0, 0.085)], S.flat('tea', '#b4501e', 0.2), 6, 2.30 + dx, 2.75 + dy, 0.745)
    x0, x1, y0, h = 4.75, 6.72, 3.05, 2.25                                     # stair house with an open door
    gl = night_glass('r71_stair', 1.0, 4, k.eye, sill=0.0, h=2.0, w=0.9, power=1.0, shop=True); b.wall(x0, x1, 0, h, y0, [(5.05, 5.93, 0.02, 2.0, 0)], k.para, 0.16, k.trim); b.quad((5.05, y0 + 0.16, 0.02), (5.93, y0 + 0.16, 0.02), (5.93, y0 + 0.16, 2.0), (5.05, y0 + 0.16, 2.0), gl, 0.31); b.light(5.5, y0 - 0.12, 1.45, '#ffc886', 0.8, 0.3)
    with b.at(x=5.93, y=y0 + 0.02, rot=-38): b.box(0, 0.86, -0.02, 0.025, 0.03, 1.98, k.door); H.panel(b, 0.12, 0.74, 0.18, 0.90, -0.02, k.door); H.panel(b, 0.12, 0.74, 1.02, 1.82, -0.02, k.door)
    with b.at(x=x0, y=BACK - 0.1, rot=-90): b.wall(0, BACK - 0.1 - y0, 0, h, 0, [], k.para)
    b.box(5.0, 5.05, y0 - 0.03, y0 + 0.02, 0, 2.05, k.trim, 'b'); b.box(5.93, 5.98, y0 - 0.03, y0 + 0.02, 0, 2.05, k.trim, 'b'); b.box(5.0, 5.98, y0 - 0.03, y0 + 0.02, 2.0, 2.06, k.trim, 'b')
    rise = 0.52; tl = clay('r71_roof', lambda q: (q.x, q.y * 1.03), seed=71); b.quad((x0 - 0.18, y0 - 0.32, h - 0.02), (x1 + 0.18, y0 - 0.32, h - 0.02), (x1 + 0.18, BACK, h + rise), (x0 - 0.18, BACK, h + rise), tl); H.eave_tiles(b, x0 - 0.18, x1 + 0.18, y0 - 0.34, h - 0.03, k, slope=14); b.box(x0 - 0.18, x1 + 0.18, y0 - 0.30, y0, h - 0.12, h - 0.03, k.woodh, 'b'); b.face([(x0 - 0.18, BACK, h + rise), (x0 - 0.18, BACK, h - 0.12), (x0 - 0.18, y0 - 0.32, h - 0.12), (x0 - 0.18, y0 - 0.32, h - 0.02)], k.trim)
    H.dish(b, 6.35, 3.9, h + 0.28, k, 0.40); b.tube([(5.1, 4.6, h + 0.3), (5.1, 4.6, h + 1.75)], 0.018, k.zinc, 5)
    for i, z in enumerate((1.05, 1.25, 1.45, 1.65)): b.tube([(5.1 - 0.42 + i * 0.06, 4.6, h + z), (5.1 + 0.42 - i * 0.06, 4.6, h + z)], 0.009, k.zinc, 3)
    tree_pot(b, 4.42, 1.62, 0, k, 0.95, 'lemon'); tree_pot(b, 6.42, 1.75, 0, k, 1.0, 'olive'); tin(b, 6.05, 1.38, 0, k); tin(b, 6.30, 1.30, 0, k, 0.9, 2); tin(b, 4.72, 2.35, 0, k, 1.0, 0); jar(b, 0.52, 1.55, 0, k.terra, 0.95, 1); H.foliage(b, 0.52, 1.55, 0.72, 0.26, k, 30, 1); tin(b, 0.45, 2.0, 0, k, 0.9, 3)
    bulbs(b, (4.15, 1.98, 2.36), (4.95, 2.72, 2.20), 3, k, 0.10); return done(b, [[0, 0], [w, 0]], 'tile')


def cat(b, x, y, z, m, rot=0, s=1.0, pose='sit', ear=None):
    """A street cat, looking along +x. pose: sit or lie."""
    with b.at(x=x, y=y, z=z, rot=rot, scale=s):
        if pose == 'sit':
            b.blob(-0.03, 0, 0.115, 0.125, 0.095, 0.120, m, 3, 0.05, 8, 5); b.blob(0.035, 0, 0.215, 0.070, 0.066, 0.125, m, 4, 0.05, 7, 5); hx, hz = 0.075, 0.365
            for sy in (-1, 1): b.tube([(0.075, 0.032 * sy, 0.18), (0.092, 0.034 * sy, 0.06), (0.105, 0.034 * sy, 0.0)], [0.026, 0.020, 0.022], m, 5)
            b.tube([(-0.12, 0.03, 0.05), (-0.17, 0.10, 0.02), (-0.10, 0.17, 0.018), (0.02, 0.17, 0.02)], [0.024, 0.022, 0.020, 0.012], m, 5, caps=True)
        else:
            b.blob(-0.02, 0, 0.075, 0.20, 0.10, 0.080, m, 3, 0.05, 9, 5); hx, hz = 0.20, 0.135; b.tube([(-0.20, 0, 0.05), (-0.27, -0.06, 0.03), (-0.20, -0.14, 0.02), (-0.06, -0.16, 0.02)], [0.024, 0.022, 0.018, 0.012], m, 5, caps=True)
            for sy in (-1, 1): b.tube([(0.10, 0.045 * sy, 0.03), (0.24, 0.045 * sy, 0.02)], 0.020, m, 5, caps=True)
        b.blob(hx, 0, hz, 0.072, 0.062, 0.058, m, 5, 0.03, 8, 6); b.blob(hx + 0.052, 0, hz - 0.018, 0.028, 0.030, 0.022, m, 6, 0.02, 6, 4)
        for sy in (-1, 1): e = np.array([(hx + 0.012, 0.018 * sy, hz + 0.042), (hx - 0.008, 0.058 * sy, hz + 0.028), (hx - 0.004, 0.046 * sy, hz + 0.105)]); c = e.mean(0) - np.array([0.03, 0, 0.0]); [b.face(t, ear or m, flip=np.dot(np.cross(t[1] - t[0], t[2] - t[0]), t.mean(0) - c) < 0) for t in (e, np.array([e[0], e[2], c]), np.array([e[1], e[2], c]))]


def big_chimney(b, x, y, z, w, d, h, k, pots=3, m=None, cap='pots'):
    """Masonry chimney stack with a moulded head."""
    m = m or k.para; b.box(x - w / 2, x + w / 2, y - d / 2, y + d / 2, z, z + h, m, 'bu'); b.box(x - w / 2 - 0.03, x + w / 2 + 0.03, y - d / 2 - 0.03, y + d / 2, z, z + 0.14, m, 'bu'); b.cornice(x - w / 2, x + w / 2, y - d / 2, z + h - 0.24, [(0, 0), (0.05, 0.03), (0.05, 0.08), (0.09, 0.12), (0.09, 0.22), (0, 0.24)], k.cope); b.quad((x - w / 2, y - d / 2, z + h), (x + w / 2, y - d / 2, z + h), (x + w / 2, y + d / 2, z + h), (x - w / 2, y + d / 2, z + h), k.cope)
    if cap == 'pots':
        for i in range(pots): px = x + (i - (pots - 1) / 2) * w / max(pots, 1) * 0.95; q = 0.9 + 0.35 * ((i * 7) % 3) / 2; b.lathe([(0.10, 0), (0.085, 0.10), (0.080, 0.34 * q), (0.105, 0.37 * q), (0.105, 0.42 * q), (0.07, 0.42 * q), (0.06, 0.30 * q)], k.terra, 9, px, y, z + h)
    else:
        for px in (x - w / 2 + 0.06, x + w / 2 - 0.06): b.box(px - 0.06, px + 0.06, y - d / 2 + 0.02, y + d / 2 - 0.02, z + h, z + h + 0.24, m, 'bu')
        b.prism([(x - w / 2 - 0.10, z + h + 0.24), (x + w / 2 + 0.10, z + h + 0.24), (x, z + h + 0.48)], y - d / 2 - 0.08, y + d / 2 + 0.05, k.ridge, caps='near'); b.quad((x - w / 2 + 0.12, y + 0.05, z + h), (x + w / 2 - 0.12, y + 0.05, z + h), (x + w / 2 - 0.12, y + 0.05, z + h + 0.24), (x - w / 2 + 0.12, y + 0.05, z + h + 0.24), k.dark)


def shelf_picture(seed=3, w=256, h=112):
    """Back wall of a small bar: three lit shelves with bottles and glasses."""
    r = np.random.default_rng(seed); im = np.zeros((h, w, 3)); yy, xx = np.mgrid[0:h, 0:w]; im[:] = lin('#7a4a24') * 0.5; P = [lin(x) for x in ('#7fae6a', '#c98a34', '#e8dcc0', '#8a2f24', '#4f86a0', '#d8b060', '#5c7a3a', '#b8542c')]
    for i in range(3):
        y1 = int(h * (i + 1) / 3) - 5; y0 = int(h * i / 3) + 3; im[y0:y1] = lin('#ffdf9f') * (0.45 + 0.55 * np.linspace(1, 0.25, y1 - y0)[:, None, None]); x = 4
        while x < w - 9:
            bw = int(r.integers(5, 9)); bh = int((y1 - y0) * r.uniform(0.5, 0.88)); c = P[r.integers(len(P))]; g = r.random() < 0.25; q = np.linspace(-1, 1, bw)[None, :, None]; sh = (0.55 + 0.75 * np.clip(1 - (q + 0.2) ** 2, 0, 1)); im[y1 - int(bh * .72):y1, x:x + bw] = c * sh * 0.9
            if not g: a = x + bw // 2 - 1; im[y1 - bh:y1 - int(bh * .72), a:a + 2] = c * 0.8
            x += bw + int(r.integers(1, 5))
        im[y1:y1 + 5] = lin('#5b3318') * np.linspace(1.4, 0.5, 5)[:, None, None]
    return np.dstack([im, np.ones((h, w))]).astype(np.float32)


def sign(name, text, w, h, bg, fg, font='BarlowCondensed-700', sub_=None, border=None, spacing=0, emit=0.0, age=0.25, size=0.62):
    """Painted sign as a material. w, h in pixels."""
    im = LT.canvas(w, h, bg); y = h * (0.5 if not sub_ else 0.40)
    if border: from_ = LT.ImageDraw.Draw(im); m = max(2, h // 22); from_.rectangle((m, m, w - 1 - m, h - 1 - m), outline=border, width=max(1, h // 40))
    LT.write(im, text, (w / 2, y), int(h * size), fg, font, spacing=spacing, max_width=w * 0.90)
    if sub_: LT.write(im, sub_, (w / 2, h * 0.79), int(h * 0.20), fg, 'BarlowCondensed-600', spacing=1, max_width=w * 0.88)
    m = S.printed(name, LT.art(im), age, 0.5, emit); m.detail = 1.7; return m


def pole(b, x, y, z, h, k, r=0.028): b.tube([(x, y, z), (x, y, z + h)], r, k.iron, 6); b.lathe([(0.09, 0), (0.09, 0.02), (0.04, 0.05), (0.03, 0.10)], k.iron, 8, x, y, z); b.lathe([(0, 0), (0.045, 0.02), (0.045, 0.05), (0, 0.085)], k.iron, 6, x, y, z + h - 0.02)


def table_set(b, x, y, k, cloth, rots=(15, 175), dist=0.72, seat=None, candle=True, m=None):
    """Restaurant table with a cloth, chairs, plates and a wind light."""
    table(b, x, y, 0, k, 0.42, cloth=cloth)
    for a in rots: q = math.radians(a); chair(b, x + dist * math.cos(q), y + dist * math.sin(q), 0, a + 180, m or k.door, seat or k.woodh)
    for a in rots: q = math.radians(a); b.lathe([(0, 0.0), (0.07, 0.0), (0.105, 0.014), (0.06, 0.010), (0, 0.010)], k.white, 8, x + 0.25 * math.cos(q), y + 0.25 * math.sin(q), 0.748)
    if candle: b.lathe([(0.032, 0.0), (0.045, 0.05), (0.036, 0.15)], k.glow, 6, x, y, 0.75); b.light(x, y, 0.93, '#ffbe78', 0.55, 0.05); glows(b, x, y, 0.84, 0.16, '#ffbe78')


def trellis(b, x0, x1, y, z, h, k, m, flowers=150):
    """Wooden lattice with climbing flowers."""
    n = max(2, round((x1 - x0) / 1.4))
    for i in range(n + 1): x = x0 + (x1 - x0) * i / n; b.box(x - 0.035, x + 0.035, y - 0.03, y + 0.03, z, z + h, k.wood, 'bu')
    for zz in (z + 0.12, z + h * 0.5, z + h - 0.06): b.box(x0, x1, y - 0.045, y - 0.015, zz, zz + 0.05, k.woodh, 'blr')
    for i in range(int((x1 - x0) / 0.32)): x = x0 + 0.16 + i * 0.32; b.box(x - 0.014, x + 0.014, y - 0.03, y - 0.012, z + 0.1, z + h, k.wood, 'btulr')
    r = b.r; nb = max(3, round((x1 - x0) / 0.42))
    with b.moving(wind=0.15):
        for i in range(nb):                                                    # masses along the top, some long ones hang down
            x = x0 + (x1 - x0) * (i + 0.5 + 0.2 * r.normal()) / nb; q = 0.5 + 0.5 * math.sin(x * 1.9 + 0.7) * math.sin(x * 0.7 + 0.4); hh = 0.20 + (0.18 + 0.50 * q) * h * 0.5; b.blob(x, y - 0.06, z + h + 0.10 - hh, 0.30, 0.17, hh, m.mass, int(r.integers(9999)), 0.5, 9, 7)
        for i in range(flowers): x = r.uniform(x0 - 0.1, x1 + 0.1); q = 0.5 + 0.5 * math.sin(x * 1.9 + 0.7) * math.sin(x * 0.7 + 0.4); _loose(b, np.array([x, y - 0.17 - 0.10 * r.random(), max(z + 0.1, z + h + 0.14 - (0.35 + (0.25 + 0.75 * q) * h * 0.95) * r.random() ** 0.8)]), 0.055 + 0.03 * r.random(), m, r, (0, -1, 0.3), 0.6, 0.62)


def hedge_box(b, x0, x1, y, z, k, h=0.42, m=None, box=None, d=0.17):
    """Long planter with a clipped plant row."""
    b.bevbox(x0, x1, y - d, y + d, z, z + 0.38, box or k.woodh, 0.015, 'b'); n = max(3, round((x1 - x0) / 0.30))
    for i in range(n): crown(b, x0 + (x1 - x0) * (i + 0.5) / n, y, z + 0.38 + h * 0.42, 0.21, 0.18, h * 0.55, m or k.leafs[i % 2], 10, 0.085)


def main_cornice(b, x0, x1, y, z, k, h=0.62, out=0.42, step_=0.86, frieze=None):
    """Heavy top moulding on stone brackets, with a carved frieze between them. z: top."""
    T = k.trim; b.cornice(x0, x1, y, z - 0.30, [(0.0, -0.02), (0.06, 0.0), (0.08, 0.05), (out * 0.78, 0.08), (out * 0.80, 0.14), (out, 0.20), (out, 0.28), (0, 0.30)], T); b.cornice(x0, x1, y, z - h - 0.06, [(0, 0), (0.05, 0.02), (0.05, 0.06), (0, 0.08)], T); n = max(2, round((x1 - x0) / step_))
    for i in range(n + 1): x = x0 + 0.10 + (x1 - x0 - 0.20) * i / n; console(b, x, y, z - 0.24, T, 0.15, h - 0.24, out * 0.66)
    if frieze:
        for i in range(n): a = x0 + 0.10 + (x1 - x0 - 0.20) * i / n + 0.12; c = x0 + 0.10 + (x1 - x0 - 0.20) * (i + 1) / n - 0.12; ornament(b, a, c, z - h + 0.03, z - 0.33, y - 0.004, frieze)


def roof_terrace_11():
    """Limestone apartment house; on top a small restaurant: lamps zigzag over the tables, bar hut, bougainvillea, one cat."""
    b = B('roof_terrace_11', 112); k = SK(112, '#eee5d3'); w = 11.0; F = FRONT; zs = (-0.70, -3.92, -7.00, -9.75, DOWN); hs = [[], [], [], []]; ax = (1.45, 3.48, 5.50, 7.52, 9.55); hexa = pavers('r112_hex', 0.30, ('#b98a70', '#c2967d', '#ad7c63', '#c9a48e', '#a5735a'), '#a89c8a', 112, 'hex', 0.35)
    b.quad((0, -1.30, 0), (w, -1.30, 0), (w, BACK - 0.2, 0), (0, BACK - 0.2, 0), hexa, 0.5); edge_strip(b, 0, w, -1.30, 1.10, 0, k.zinc2); slabs(b, -0.40, w + 0.40, FRONT - 0.42, -1.30, -0.035, 0.06, k.kerb, 1.1, 0.02); main_cornice(b, 0, w, F, -0.035, k, 0.66, 0.34, 1.08, k.cart); b.quad((0, F + 0.004, -0.72), (w, F + 0.004, -0.72), (w, F + 0.004, 0), (0, F + 0.004, 0), k.trim)
    for i, x in enumerate(ax): hs[0].append(french(b, x - 0.50, zs[1] + 0.12, 1.0, 2.18, F, k, arch=0.0, hood='arc' if i == 2 else 'cornice', consoles=i == 2))
    balcony(b, ax[1] - 0.85, ax[3] + 0.85, zs[1] + 0.12, F, k, 0.62, 'iron', 4); [balcony(b, x - 0.78, x + 0.78, zs[1] + 0.12, F, k, 0.46, 'iron', 2) for x in (ax[0], ax[4])]
    for x in ((ax[0] + ax[1]) / 2, (ax[1] + ax[2]) / 2, (ax[2] + ax[3]) / 2, (ax[3] + ax[4]) / 2): ornament(b, x - 0.42, x + 0.42, zs[1] + 1.62, zs[1] + 2.02, F - 0.004, k.swag)
    for i, x in enumerate(ax): hs[1].append(french(b, x - 0.50, zs[2] + 0.60, 1.0, 1.85, F, k, hood='pediment' if i % 2 == 0 else 'cornice', kick=0, consoles=i % 2 == 0, sill=True))
    for x in ax: hs[2].append(french(b, x - 0.48, zs[3] + 0.55, 0.96, 1.62, F, k, arch=0.18, hood='none', kick=0, sill=True, transom=0.1))
    for i in range(1, 4): b.cornice(0, w, F, zs[i] - 0.12, [(0, 0), (0.05, 0.03), (0.07, 0.10), (0.03, 0.15), (0, 0.17)], k.trim)
    arches = [(0.7, 3.3), (4.2, 6.8), (7.7, 10.3)]
    for i, (a, c) in enumerate(arches): hs[3].append((a, c, DOWN + 0.05, DOWN + 2.75, 0.55)); gl = night_glass('r112_shop', 1.0, 9, k.eye, w=c - a, h=2.7, sill=0.1, shop=True, power=1.7); b.face([(q[0], F + 0.30, q[1]) for q in [(a, DOWN + 0.05), (c, DOWN + 0.05)] + arch_pts(a, c, DOWN + 2.2, 0.55)[::-1]], gl, [((q[0] - a) / (c - a), (q[1] - DOWN) / 2.7) for q in [(a, DOWN + 0.05), (c, DOWN + 0.05)] + arch_pts(a, c, DOWN + 2.2, 0.55)[::-1]], 0.21 + 0.3 * i); b.box(a, c, F + 0.22, F + 0.30, DOWN, DOWN + 0.5, k.door, 'b'); [b.box(a + (c - a) * j / 3 - 0.03, a + (c - a) * j / 3 + 0.03, F + 0.22, F + 0.30, DOWN + 0.5, DOWN + 2.5, k.door, 'btu') for j in (1, 2)]
    for i in range(4): floor_wall(b, 0, w, zs[i + 1], zs[i], hs[i], k.rust if i == 3 else k.wall, k.trim, i, 0.24)
    for x in (0.0, w - 0.46): pilaster(b, x, x + 0.46, zs[1] + 0.05, zs[0] - 0.05, F, k); b.box(x, x + 0.46, F - 0.05, F, zs[3], zs[1] - 0.12, k.rust, 'btu')
    street_lamp(b, 3.75, F, -9.4, k, 4.5)
    with left_wall(b): sh = [H.sash_window(b, 4.6, -3.1, 0.85, 1.6, 0, k, hood='none', frame=0.08), H.sash_window(b, 1.8, -3.1, 0.85, 1.6, 0, k, hood='none', frame=0.08), H.sash_window(b, 1.8, -7.9, 0.85, 1.6, 0, k, hood='none', frame=0.08)]; H.ac_unit(b, 3.0, 0, -3.4, k); b.tube([(6.0, -0.07, -0.7), (6.0, -0.07, DOWN)], 0.05, k.zinc, 6)
    side_walls(b, w, k, sh, top=-0.10)
    # on the roof
    parapet(b, 0, w, k, 0.80); red = S.cloth('check_red', '#b8392f', '#f3ead8', 'check', 9); paint = S.paintwood('r112_blue', '#3f6d7d', 'v', 0, 0.35, 3, tint=0.0); straw = S.wood('straw', '#c9a565', 'u', 0.02, 0.2, 5)
    F0, B0 = [(0.45, 1.16), (5.45, 1.16), (10.55, 1.16)], [(2.95, 4.62), (7.75, 4.62)]
    for x, y in F0: pole(b, x, y, 0, 2.75, k)
    for x, y in B0: pole(b, x, y, 0, 2.95, k)
    z4 = [(F0[0], 2.72), (B0[0], 2.92), (F0[1], 2.72), (B0[1], 2.92), (F0[2], 2.72)]
    for (p, a), (q, c) in zip(z4, z4[1:]): bulbs(b, (*p, a), (*q, c), 7, k, 0.34, 0.50)
    table_set(b, 2.35, 2.35, k, red, (20, 190), seat=straw, m=paint); table_set(b, 4.70, 3.25, k, red, (-25, 165, 80), seat=straw, m=paint); table_set(b, 6.75, 2.20, k, red, (8, 172), seat=straw, m=paint)
    trellis(b, 1.75, 7.55, BACK - 0.34, 0, 1.95, k, k.boug, 170); big_chimney(b, 0.95, 4.30, 0, 1.05, 0.75, 2.05, k, 3)
    x0, x1, y0, h = 8.05, 10.65, 3.45, 2.35; wd = S.paintwood('r112_hut', '#355a62', 'v', 0.13, 0.4, 6, tint=0.0)                              # bar hut
    b.wall(x0, x1, 0, h, y0, [(x0 + 0.18, x1 - 0.18, 1.02, 2.02, 0)], wd, 0.10, k.trim); bar = S.printed('r112_bar', shelf_picture(), 0.0, 0.5, emit=0.85); bar.glow = lin('#ffcf8a') * 0.30; ornament(b, x0 + 0.18, x1 - 0.18, 1.02, 2.02, y0 + 0.75, bar); b.bevbox(x0 + 0.08, x1 - 0.08, y0 - 0.22, y0 + 0.12, 0.96, 1.03, k.woodh, 0.012); b.quad((x0 + 0.18, y0 + 0.10, 1.025), (x1 - 0.18, y0 + 0.10, 1.025), (x1 - 0.18, y0 + 0.75, 1.025), (x0 + 0.18, y0 + 0.75, 1.025), k.woodh)
    for x, fl in ((x0 + 0.18, False), (x1 - 0.18, True)): b.face([(x, y0 + 0.1, 1.02), (x, y0 + 0.75, 1.02), (x, y0 + 0.75, 2.02), (x, y0 + 0.1, 2.02)][::-1], wd, flip=fl)
    with b.at(x=x0, y=BACK - 0.1, rot=-90): b.wall(0, BACK - 0.1 - y0, 0, h, 0, [], wd)
    H.awn(b, x0 - 0.05, x1 + 0.05, y0 - 0.01, 2.16, S.cloth('aw_red', '#b5402f', '#f2e8d4', 'stripe', 9), k, out=0.95, drop=0.36, valance=0.16); b.box(x0 - 0.10, x1 + 0.10, y0 - 0.12, BACK - 0.05, h, h + 0.07, k.zinc2, 'bu'); sg = sign('r112_sign', 'KEDİLİ TERAS', 512, 84, '#23383d', '#f3dfae', spacing=6, border='#c99d4f', emit=0.35); b.box(x0 + 0.15, x1 - 0.15, y0 - 0.10, y0 - 0.02, h + 0.08, h + 0.50, k.iron, 'b'); ornament(b, x0 + 0.17, x1 - 0.17, h + 0.10, h + 0.48, y0 - 0.102, sg)
    for x in (x0 + 0.7, x1 - 0.7): b.light(x, y0 + 0.35, 1.92, '#ffcb86', 0.8, 0.05); b.tube([(x, y0 - 0.10, h + 0.50), (x, y0 - 0.36, h + 0.66), (x, y0 - 0.44, h + 0.56)], 0.012, k.iron, 4); b.lathe([(0.075, -0.06), (0.03, 0.03), (0, 0.04)], k.iron, 7, x, y0 - 0.44, h + 0.56); b.light(x, y0 - 0.42, h + 0.46, '#ffd296', 0.55, 0.05); glows(b, x, y0 - 0.44, h + 0.48, 0.18)
    im = LT.canvas(150, 220, '#23282a'); LT.write(im, 'MENÜ', (75, 30), 40, '#f3ead6', spacing=2)
    for i, t in enumerate(('MEZELER', 'LEVREK', 'KÖFTE', 'ÇAY', 'KAHVE')): LT.write(im, t, (75, 76 + 30 * i), 25, ('#e9dcc0', '#e2b36a', '#e9dcc0', '#9fc3b0', '#e9dcc0')[i], 'BarlowCondensed-600')
    menu = S.printed('r112_menu', LT.art(im), 0.2, 0.8); menu.detail = 1.8
    with b.at(x=8.35, y=1.95, rot=12):
        with b.at(rx=-12): b.box(-0.30, 0.30, -0.02, 0.02, 0.04, 0.98, k.woodh, 'b'); ornament(b, -0.265, 0.265, 0.10, 0.93, -0.021, menu)
        with b.at(y=0.36, rx=12): b.box(-0.30, 0.30, -0.02, 0.02, 0.04, 0.98, k.woodh, 'f')
    tree_pot(b, 0.85, 1.75, 0, k, 1.12, 'olive'); tree_pot(b, 10.35, 1.85, 0, k, 1.05, 'lemon'); tin(b, 9.95, 1.40, 0, k, 1.0, 2); tin(b, 1.40, 1.45, 0, k, 0.95, 3); jar(b, 7.55, 4.30, 0, k.terra, 1.0, 1); cat(b, 8.95, 1.45, 0, S.flat('cat_orange', '#c98445', 0.9, vary=0.25, dirt=0), 200, 1.15); return done(b, [[0, 0], [w, 0]], 'tile')


def _cloth2(b, f, nu, nv, m, uvs=(1, 1), t=0.004):
    """Hanging cloth: f(u, v) → point; front and back lie 8 mm apart, so they never flicker."""
    b.sheet(lambda u, v: np.asarray(f(u, v), float) - (0, t, 0), nu, nv, m, uvs=uvs); b.sheet(lambda u, v: np.asarray(f(1 - u, v), float) + (0, t, 0), nu, nv, m, uvs=uvs)


def washing(b, p, q, k, items, seed=0, sag=0.05, fill=0.93):
    """Washing line from p to q. items: 'shirt', 'trousers', 'sheet', 'towel', 'socks', 'dress' in order from left to right; every
    piece has folds, pegs and its own cloth."""
    r = np.random.default_rng(seed); p, q = np.array(p, float), np.array(q, float); L = np.linalg.norm(q - p); d = (q - p) / L; pt = lambda s_: p + d * s_ - np.array([0, 0, sag * 4 * (s_ / L) * (1 - s_ / L)]); b.tube([pt(L * i / 10) for i in range(11)], 0.006, k.white, 3)
    C1 = [S.cloth('wa_white', '#efece2', '#d9d6cc', 'plain'), S.cloth('wa_blue', '#5d86b4', '#4f77a4', 'plain'), S.cloth('wa_red', '#b9473c', '#efe4d0', 'stripe', 9), S.cloth('wa_yel', '#dbb052', '#cda143', 'plain'), S.cloth('wa_strip', '#e6e1d4', '#7795b0', 'stripe', 11), S.cloth('wa_green', '#7f9f7c', '#e6e0cd', 'check', 8), S.cloth('wa_rose', '#cf8f8a', '#c17f7b', 'plain')]
    W_ = {'shirt': 0.56, 'trousers': 0.42, 'sheet': 1.15, 'towel': 0.55, 'socks': 0.42, 'dress': 0.50}; tot = sum(W_[i] for i in items); gap = max(0.03, (L * fill - tot) / max(1, len(items))); s0 = (L - tot - gap * (len(items) - 1)) / 2; last = -1

    def peg(s_): c = pt(s_); b.box(c[0] - 0.008, c[0] + 0.008, c[1] - 0.014, c[1] + 0.014, c[2] - 0.045, c[2] + 0.022, k.woodh, 'bu')
    for it in items:
        w = W_[it]; j = int(r.integers(len(C1))); j = (j + 1) % len(C1) if j == last else j; last = j; m = C1[j]; ph = r.random() * 6; ripple = lambda x, v, a=0.035: a * (1 - v) ** 0.7 * math.sin(x * 13 + ph) + 0.02 * math.sin(v * 5 + ph)
        P_ = lambda x, h_, v: pt(s0 + x) + np.array([0, ripple(x, v), -h_]); zz = lambda H_: (lambda u, v, x0=0.0, x1=w: P_(x0 + (x1 - x0) * u, H_ * (1 - v), v))
        if it in ('sheet', 'towel'): H_ = (0.95 if it == 'sheet' else 0.80) + 0.12 * r.random(); _cloth2(b, zz(H_), 8 if it == 'sheet' else 5, 4, m); [peg(s0 + w * i) for i in ((0.06, 0.5, 0.94) if it == 'sheet' else (0.12, 0.88))]
        elif it == 'shirt':
            H_ = 0.66; _cloth2(b, lambda u, v: P_(0.10 + 0.36 * (u * (1.0 - 0.04 * v) + 0.02 * v), H_ * (1 - v), v), 5, 4, m); [peg(s0 + x) for x in (0.13, 0.43)]
            for sd in (-1, 1):
                a, e = (0.105, -0.03) if sd < 0 else (0.455, 0.59); n0, n1 = P_(a, 0.0, 1), P_(a, 0.20, 0.8); t0, t1 = P_(e, 0.40, 0.4), P_(e - 0.13 * sd, 0.46, 0.3); o = np.array([0, 0.006, 0]); b.face([x - o for x in ([t0, t1, n1, n0] if sd < 0 else [n1, t1, t0, n0])], m, [(0, 0), (0.3, 0), (0.3, 1), (0, 1)]); b.face([x + o for x in ([n0, n1, t1, t0] if sd < 0 else [n0, t0, t1, n1])], m, [(0, 1), (0.3, 1), (0.3, 0), (0, 0)])
        elif it == 'trousers':
            _cloth2(b, lambda u, v: P_(0.03 + 0.36 * u, 0.24 * (1 - v), v), 4, 2, m); [peg(s0 + x) for x in (0.07, 0.35)]
            for x0, x1, e0, e1 in ((0.03, 0.205, 0.00, 0.15), (0.215, 0.39, 0.27, 0.42)): _cloth2(b, lambda u, v: P_((e0 + (x0 - e0) * v) + ((e1 - e0) + ((x1 - x0) - (e1 - e0)) * v) * u, 0.24 + 0.62 * (1 - v), 0.7 * v), 2, 3, m)
        elif it == 'dress': _cloth2(b, lambda u, v: P_(0.25 + (u - 0.5) * (0.24 + 0.30 * (1 - v) ** 1.3), 0.95 * (1 - v), v), 6, 5, m); [peg(s0 + x) for x in (0.16, 0.34)]
        else:
            for i in range(3): x = 0.06 + 0.14 * i; _cloth2(b, lambda u, v: P_(x + 0.08 * u + 0.05 * max(0, 0.35 - v), 0.25 * (1 - v), v), 1, 3, m); peg(s0 + x + 0.04)
        s0 += w + gap


def tile_field(b, x0, z0, x1, z1, y0, y1, m, pitch=0.21, depth=0.055, caps=None):
    """Rows of round clay tiles that run down a slope along x; the crest of one row lies exactly at y = 0 on the line (x0, z0) … (x1, z1)."""
    sid = b._sid(); prof = [(-0.5, -1.0), (-0.36, -0.66), (-0.22, -0.20), (0.0, 0.0), (0.22, -0.20), (0.36, -0.66), (0.5, -1.0)]; i0, i1 = math.ceil(y0 / pitch - 0.5), math.floor(y1 / pitch + 0.5)
    for i in range(i0, i1 + 1):
        p = [(i * pitch + o * pitch, d * depth) for o, d in prof]
        for (a, da), (c, dc) in zip(p, p[1:]): b.quad((x0, a, z0 + da), (x1, a, z1 + da), (x1, c, z1 + dc), (x0, c, z0 + dc), m, 0.5, sid)
        if caps:
            e, z = (x0, z0) if caps < 0 else (x1, z1); b.face([(e, q[0], z + q[1]) for q in (p if caps > 0 else p[::-1])], b.capmat)


def stepped(b, pts, y0, y1, m, d0=0.0, d1=0.0):
    """Band below a polyline of (x, z): from pts − d0 down to pts − d1, as a board standing in front of a gable (y0 front, y1 wall)."""
    up, lo = [(x, z - d0) for x, z in pts], [(x, z - d1) for x, z in pts]
    for i in range(len(pts) - 1): y0 = y0 + 0.001 * i; b.quad((lo[i][0], y0, lo[i][1]), (lo[i + 1][0], y0, lo[i + 1][1]), (up[i + 1][0], y0, up[i + 1][1]), (up[i][0], y0, up[i][1]), m); b.quad((lo[i + 1][0], y0, lo[i + 1][1]), (lo[i][0], y0, lo[i][1]), (lo[i][0], y1, lo[i][1]), (lo[i + 1][0], y1, lo[i + 1][1]), m); b.quad((up[i][0], y0, up[i][1]), (up[i + 1][0], y0, up[i + 1][1]), (up[i + 1][0], y1, up[i + 1][1]), (up[i][0], y1, up[i][1]), m)


def round_hole(b, cx, cz, R, xa, xb, za, zb, y, wall, trim, depth=0.2, ring=0.13, n=16):
    """Wall field xa … xb, za … zb with a round opening, its reveal and a moulded stone ring. Returns pt(radius, i): points of the circle."""
    pt = lambda r, i: (cx + r * math.cos(2 * math.pi * i / n), cz + r * math.sin(2 * math.pi * i / n)); sid = b._sid(); C4 = {n // 8: (xb, zb), 3 * n // 8: (xa, zb), 5 * n // 8: (xa, za), 7 * n // 8: (xb, za)}

    def rim(i):                                                                # where the ray through point i meets the rectangle
        i %= n
        if i in C4: return C4[i]
        dx, dz = math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n); q = i * 8 / n; return (xb, cz + dz / dx * (xb - cx)) if q < 1 or q > 7 else (xa, cz + dz / dx * (xa - cx)) if 3 < q < 5 else (cx + dx / dz * (zb - cz), zb) if q < 4 else (cx + dx / dz * (za - cz), za)
    for i in range(n):
        a, c, A, D = pt(R, i), pt(R, i + 1), rim(i), rim(i + 1); b.quad((a[0], y, a[1]), (A[0], y, A[1]), (D[0], y, D[1]), (c[0], y, c[1]), wall); b.quad((c[0], y, c[1]), (c[0], y + depth, c[1]), (a[0], y + depth, a[1]), (a[0], y, a[1]), trim, smooth=sid)
        o0, o1, i0, i1 = pt(R + ring, i), pt(R + ring, i + 1), pt(R - 0.02, i), pt(R - 0.02, i + 1); f = y - 0.05; b.quad((i0[0], f, i0[1]), (o0[0], f, o0[1]), (o1[0], f, o1[1]), (i1[0], f, i1[1]), trim); b.quad((o0[0], f, o0[1]), (o0[0], y, o0[1]), (o1[0], y, o1[1]), (o1[0], f, o1[1]), trim); b.quad((i1[0], f, i1[1]), (i1[0], y + 0.01, i1[1]), (i0[0], y + 0.01, i0[1]), (i0[0], f, i0[1]), trim)
    return pt


def dormer(b, x, y, zb, w, h, k, tiles, glass, wall=None, rise=0.42, rn=None, back=BACK):
    """Small roof house with a lit window facing the camera; zb(x) = roof height, y = its front."""
    m = wall or k.para; a, c = x - w / 2, x + w / 2; z = max(zb(a), zb(c)); lo = lambda q: zb(q) - 0.08; wa, wc, w0, w1 = a + 0.20, c - 0.20, z + 0.22, z + h - 0.10; rn = b.r.random() if rn is None else rn
    b.face([(a, y, lo(a)), (c, y, lo(c)), (c, y, z + 0.22), (a, y, z + 0.22)], m); b.wall(a, c, z + 0.22, z + h, y, [(wa, wc, w0, w1, 0)], m, 0.12, k.trim); b.face([(a, y, z + h), (c, y, z + h), (x, y, z + h + rise)], m)
    H.pane(b, wa, wc, w0, w1, y + 0.07, _with(k, glass), rows=2, cols=2, rnd=rn); b.bevbox(wa - 0.07, wc + 0.07, y - 0.09, y + 0.02, w0 - 0.06, w0, k.trim, 0.01, 'b'); b.box(wa - 0.07, wa, y - 0.03, y, w0, w1 + 0.07, k.trim, 'bu'); b.box(wc, wc + 0.07, y - 0.03, y, w0, w1 + 0.07, k.trim, 'bu'); b.box(wa, wc, y - 0.03, y, w1, w1 + 0.07, k.trim, 'blr')
    for q, fl in ((a, True), (c, False)): b.face([(q, y, lo(q)), (q, back, lo(q)), (q, back, z + h), (q, y, z + h)], m, flip=fl)
    o, f = 0.16, 0.24; s = rise / (w / 2); ze = z + h - o * s
    b.quad((a - o, y - f, ze), (x, y - f, z + h + rise), (x, back, z + h + rise), (a - o, back, ze), tiles); b.quad((x, y - f, z + h + rise), (c + o, y - f, ze), (c + o, back, ze), (x, back, z + h + rise), tiles); stepped(b, [(a - o, ze), (x, z + h + rise), (c + o, ze)], y - f, y, k.trim, 0.0, 0.10); b.tube([(x, y - f - 0.01, z + h + rise - 0.02), (x, back, z + h + rise - 0.02)], 0.065, k.ridge, 6)
    b.light(x, y - 0.25, w0 + 0.45, '#ffc986', 0.35, 0.25)


class _with:
    """A kit with another window glass."""
    def __init__(s, k, glass): s.__dict__.update(k.__dict__); s.glass = glass


def antenna(b, x, y, z, k, h=1.8, n=5, w=0.46, rot=20):
    """TV aerial: mast with a comb of rods."""
    b.tube([(x, y, z), (x, y, z + h)], 0.018, k.zinc, 4)
    with b.at(x=x, y=y, z=z + h - 0.12, rot=rot):
        b.box(-0.02, 1.0, -0.012, 0.012, -0.012, 0.012, k.zinc)
        for i in range(n): px = 0.05 + 0.90 * i / (n - 1); q = w * (1 - 0.09 * i); b.box(px - 0.007, px + 0.007, -q, q, 0.0, 0.014, k.zinc)
        for dz in (-0.12, 0.12): b.box(0.03, 0.05, -w * 0.8, w * 0.8, dz, dz + 0.014, k.zinc)
    b.box(x - 0.30, x + 0.30, y - 0.008, y + 0.008, z + h * 0.62, z + h * 0.62 + 0.014, k.zinc); b.box(x - 0.007, x + 0.007, y - 0.25, y + 0.25, z + h * 0.68, z + h * 0.68 + 0.014, k.zinc)


GABLE = math.tan(math.radians(23.03))                                  # 4 m run, 1.70 m rise


def roof_gable_8():
    """Brick store house of the harbour merchants, gable to the front: up the tiles, over the ridge, down again."""
    b = B('roof_gable_8', 83); k = RK(83, '#efe6d6', '#efe7d8', wood='#5b4030', under='rubble'); w, F = 8.0, FRONT; zl = lambda x: min(x, w - x) * 1.70 / 4; sl = math.hypot(4, 1.70) / 4; b.capmat = k.dark
    tl = clay('r83_tiles', lambda q: (q.y + 0.105, np.minimum(q.x, 8 - q.x) * sl), 0.21, 0.36, seed=83, real=True); br = S.brick('r83_brick', '#a8654c', '#82483a', '#b9ab98', seed=83, dirt=0.45); far = S.brick('r83_brick_far', '#a2624b', '#8b5141', '#a48a78', 0.32, 0.105, seed=83, dirt=0.45); rt = clay('r83_dorm', lambda q: (q.y, np.abs(q.x) * 1.2), 0.20, 0.30, seed=84)
    tile_field(b, 0, 0, 4, 1.70, -1.20, BACK, tl, caps=-1); tile_field(b, 4.0015, 1.70, 8, 0, -1.20, BACK, tl, caps=1); rc = clay('r83_ridge', lambda q: (np.full(q.n, 0.1), q.y), 0.2, 0.36, seed=85, real=True); vc = clay('r83_verge', lambda q: (np.full(q.n, 0.1), np.minimum(q.x, 8 - q.x) * sl), 0.2, 0.36, seed=86, real=True)
    b.tube([(4, -1.52, 1.60), (4, BACK, 1.60)], 0.10, rc, 8, caps=True); b.tube([(0.0, -1.42, -0.045), (4, -1.42, 1.655)], 0.085, vc, 7, caps=True); b.tube([(4.002, -1.42, 1.655), (8, -1.42, -0.045)], 0.085, vc, 7, caps=True)
    stepped(b, [(-0.02, 0), (4, 1.70), (8.02, 0)], F - 0.14, F, k.trim, 0.07, 0.24); stepped(b, [(0.10, 0), (4, 1.66), (7.90, 0)], F - 0.07, F, k.trim, 0.20, 0.38)
    # gable wall with a round window; storeys below
    x0, x1 = 0.32, w - 0.32; za = zl(x0) - 0.10; ga, gc, g0, g1 = 3.42, 4.58, -0.02, 1.06; top = lambda x: zl(x) - 0.10
    b.face([(x0, F, -0.95), (ga, F, -0.95), (ga, F, top(ga)), (x0, F, top(x0))], br); b.face([(gc, F, -0.95), (x1, F, -0.95), (x1, F, top(x1)), (gc, F, top(gc))], br); b.face([(ga, F, -0.95), (gc, F, -0.95), (gc, F, g0), (ga, F, g0)], br)
    cx, cz, R = 4.0, 0.52, 0.50; pt = round_hole(b, cx, cz, R, ga, gc, g0, g1, F, br, k.trim)
    b.face([(ga, F, g1), (gc, F, g1), (gc, F, top(gc)), (4, F, top(4)), (ga, F, top(ga))], br); b.face([(pt(R, i)[0], F + 0.14, pt(R, i)[1]) for i in range(16)], night_glass('r83_oculus', 1.0, 3, k.eye, sill=0.6, h=1.0, w=1.0), [(0.5 + 0.5 * math.cos(2 * math.pi * i / 16), 0.5 + 0.5 * math.sin(2 * math.pi * i / 16)) for i in range(16)], 0.415); b.box(cx - 0.022, cx + 0.022, F + 0.09, F + 0.14, cz - R, cz + R, k.sash, 'btu'); b.box(cx - R, cx + R, F + 0.09, F + 0.14, cz - 0.022, cz + 0.022, k.sash, 'blr')
    zs = (-0.95, -4.05, -7.05, -9.90, DOWN); hs = [[], [], [], []]; T = k.trim
    for i in range(3):
        for x in (1.35, 6.65): hs[i].append(french(b, x - 0.60, zs[i + 1] + 0.72, 1.20, 1.85, F, k, arch=0.30, hood='none', kick=0, cols=2, sill=True, key=True, transom=0.1))
        zb = zs[i + 1] + 0.10; hs[i].append((3.22, 4.78, zb, zb + 2.45, 0.34))                                       # loading doors
        for sd, a in ((0, 3.22), (1, 4.0)):
            op = i == 0
            with b.at(x=3.22 if sd == 0 else 4.78, y=F + 0.05 if op else F + 0.16, rot=(-112 if sd == 0 else 112) if op else 0):
                q0, q1 = (0, 0.78) if sd == 0 else (-0.78, 0); b.box(q0, q1, -0.03, 0.03, zb, zb + 2.12 if op else zb + 2.45, k.door, 'u'); [H.panel(b, q0 + 0.09, q1 - 0.09, zb + u0, zb + u1, -0.03, k.door) for u0, u1 in ((0.12, 0.72), (0.84, 1.98))]
                if op: b.box(q0 + 0.02, q1 - 0.02, 0.03, 0.034, zb + 0.9, zb + 1.0, k.iron, 'f'); b.box(q0 + 0.02, q1 - 0.02, 0.03, 0.034, zb + 0.25, zb + 0.35, k.iron, 'f')
        if i == 0: gl = night_glass('r83_store', 1.0, 6, k.eye, w=1.56, h=2.45, sill=0.0, shop=True, power=1.25); p = [(3.22, zb), (4.78, zb)] + arch_pts(3.22, 4.78, zb + 2.11, 0.34)[::-1]; b.face([(q[0], F + 0.18, q[1]) for q in p], gl, [((q[0] - 3.22) / 1.56, (q[1] - zb) / 2.45) for q in p], 0.62); b.light(4.0, F - 0.15, zb + 1.5, '#ffc986', 0.9, 0.3)
        a, c = arch_pts(3.22, 4.78, zb + 2.11, 0.34), arch_pts(3.02, 4.98, zb + 2.11, 0.50)
        for j in range(len(a) - 1): b.quad((a[j][0], F - 0.03, a[j][1]), (a[j + 1][0], F - 0.03, a[j + 1][1]), (c[j + 1][0], F - 0.03, c[j + 1][1]), (c[j][0], F - 0.03, c[j][1]), T); b.quad((c[j][0], F - 0.03, c[j][1]), (c[j + 1][0], F - 0.03, c[j + 1][1]), (c[j + 1][0], F, c[j + 1][1]), (c[j][0], F, c[j][1]), T)
        b.bevbox(2.95, 5.05, F - 0.42, F, zb - 0.12, zb, T, 0.02, 'b'); [console(b, x, F, zb - 0.11, T, 0.16, 0.34, 0.32) for x in (3.15, 4.85)]
        if i < 2: b.cornice(x0, x1, F, zs[i + 1] - 0.28, [(0, 0), (0.04, 0.02), (0.04, 0.10), (0.07, 0.13), (0.07, 0.18), (0, 0.20)], T)
    iron_rail(b, (3.0, F - 0.38), (5.0, F - 0.38), zs[1] + 0.10, k, 0.95, 0.16, False)
    hs[3] += [french(b, 0.75, DOWN + 0.7, 1.2, 1.9, F, k, arch=0.3, hood='none', kick=0, sill=True, transom=0.1), french(b, 6.05, DOWN + 0.7, 1.2, 1.9, F, k, arch=0.3, hood='none', kick=0, sill=True, transom=0.1), H.door(b, 3.35, DOWN + 0.16, 1.3, 2.5, F, k, arch=0.4, lamp=False)]
    for i in range(4): floor_wall(b, x0, x1, zs[i + 1], zs[i] if i else -0.9501, hs[i], br if i == 0 else far, T, i, 0.22)
    for x in (x0, x1 - 0.42):                                                    # corner stones
        for j in range(20): zz = -0.42 - 0.34 * j; wd = 0.42 if j % 2 else 0.28; a = x if x < 1 else x + 0.42 - wd; b.box(a, a + wd, F - 0.03, F, zz - 0.31, zz, T, 'b' if j < 9 else 'btu')
    paint = LT.canvas(900, 84, (0, 0, 0, 0)); LT.write(paint, 'PAMUK  ·  YÜN  ·  İPEK', (450, 42), 76, '#efe6d2', spacing=6); pa = LT.art(paint); im = pa.copy()
    def ghost(q, base=br.f): r = base(q); t = S.sample(pa, q.uv[:, 0], q.uv[:, 1], False, 1.6)[:, 3]; wear = 1 - 0.55 * step(q.fbm(4, 5, 0.66, 5), 0.50, 0.66); r['c'] = mix(r['c'], C('#d9cfba'), t * wear * 0.85); return r
    gm = S.Mat('r83_ghost', ghost, avg=br.avg, rough=0.9); gm.detail = 1.4; ornament(b, 1.0, 7.0, zs[0] + 0.02, zs[0] + 0.56, F - 0.003, gm)
    b.box(3.93, 4.07, F - 1.05, F + 0.02, 1.13, 1.27, k.wood, 'b'); b.tube([(4, F - 0.02, 0.98 + 0.0), (4, F - 0.70, 1.13)], 0.03, k.iron, 4)                    # hoist
    with b.at(x=4, y=F - 0.92, z=1.0, rot=90, rx=90): b.lathe([(0.03, -0.03), (0.10, -0.03), (0.085, 0.0), (0.10, 0.03), (0.03, 0.03)], k.iron, 10)
    b.tube([(4.0, F - 0.92 - 0.09, 1.0), (4.0, F - 1.01, -0.6), (4.02, F - 1.0, -2.0)], 0.011, k.soffit, 3); b.tube([(4.02, F - 1.0, -2.0), (4.06, F - 1.0, -2.08), (4.02, F - 1.0, -2.16), (3.97, F - 1.0, -2.10)], 0.014, k.iron, 4)
    street_lamp(b, 5.7, F, -9.2, k)
    with left_wall(b): sh = [H.sash_window(b, 4.5, -3.4, 0.9, 1.5, 0, k, hood='none', frame=0.09, arch=0.16), H.sash_window(b, 1.9, -3.4, 0.9, 1.5, 0, k, hood='none', frame=0.09, arch=0.16), H.sash_window(b, 4.5, -7.4, 0.9, 1.5, 0, k, hood='none', frame=0.09, arch=0.16)]
    with b.at(x=x0): side_walls(b, w - 2 * x0, k, sh, top=-0.06, m=far)
    b.quad((0, BACK, -0.12), (x0, BACK, -0.12), (x0, F, -0.12), (0, F, -0.12), k.soffit); b.tube([(-0.03, F - 0.08, -0.10), (-0.03, BACK, -0.10)], 0.065, k.zinc, 6); b.tube([(-0.03, F + 0.10, -0.12), (0.14, F + 0.10, -0.42), (x0 - 0.06, F + 0.10, -0.62), (x0 - 0.06, F + 0.10, DOWN)], 0.045, k.zinc, 6)
    # behind the riding line
    dg = night_glass('r83_attic', 1.0, 8, k.eye, sill=0.9, h=1.0, w=0.9); dormer(b, 1.95, 1.75, zl, 1.30, 1.00, k, rt, dg, rn=0.33); dormer(b, 6.15, 2.30, zl, 1.30, 1.00, k, rt, dg, rn=0.127)
    big_chimney(b, 4.55, 3.55, zl(4.55) - 0.25, 0.95, 0.60, 1.55, k, 3, m=br); big_chimney(b, 0.75, 4.35, zl(0.4), 0.62, 0.55, 1.35, k, 2, cap='hood'); antenna(b, 5.55, 4.1, zl(5.55) - 0.1, k, 2.3); H.dish(b, 3.55, 4.25, 1.45, k, 0.42)
    cat(b, 3.92, 1.75, 1.69, S.flat('cat_grey', '#5d5f66', 0.9, vary=0.2, dirt=0), 195, 1.1); return done(b, [[0, 0], [4, 1.70], [8, 0]], 'tile')


def roof_step_9():
    """Two houses under one ride: a small terrace with a washing line, a sloped zinc roof up to the neighbour, there a painter's glass studio."""
    b = B('roof_step_9', 94); k = SK(94, '#ebe4d6', '#e9e0cf', '#3f5a58'); F = FRONT; w, xa, xb, up = 9.0, 3.4, 6.0, 1.2; zl = lambda x: float(np.interp(x, (0, xa, xb, w), (0, 0, up, up))); k2 = RK(95, '#efe4cf', '#f5efe2', wood='#7b3f33')
    seam = sheetmetal('r94_seam', '#94a0a6', 94, uv=lambda q: (q.y + 0.31, q.x), seam=0.62, rust=0.12, patina=0.7); wood = S.wood('r94_deck', '#8f7358', 'u', 0.145, 0.6, 9)
    b.quad((0, -1.30, 0), (xa, -1.30, 0), (xa, BACK - 0.2, 0), (0, BACK - 0.2, 0), k2.pave, 0.5); b.quad((xa, -1.30, 0), (xb, -1.30, up), (xb, BACK, up), (xa, BACK, 0), seam, 0.5); b.quad((xb, -1.30, up), (w, -1.30, up), (w, BACK - 0.2, up), (xb, BACK - 0.2, up), wood, 0.5)
    for j in range(5): y = 1.55 + 0.62 * j; b.face([(xa + 0.02, y - 0.012, 0.01), (xa + 0.02, y - 0.012, 0.045), (xb, y - 0.012, up + 0.036), (xb, y - 0.012, up)][::-1], k.zinc2); b.quad((xa + 0.02, y - 0.012, 0.045), (xb, y - 0.012, up + 0.036), (xb, y + 0.012, up + 0.036), (xa + 0.02, y + 0.012, 0.045), k.zinc2)          # standing seams behind the line
    b.box(-0.07, 0, -1.30, 1.10, -0.10, 0, k.zinc2, 'b'); b.box(w, w + 0.07, -1.30, 1.10, up - 0.10, up, k.zinc2, 'b')
    slabs(b, -0.08, xa - 0.02, F - 0.22, -1.30, -0.045, 0.06, k.kerb, 1.1, 0.02); slabs(b, xb + 0.02, w + 0.30, F - 0.34, -1.30, up - 0.045, up + 0.06, k.kerb, 1.0, 0.02)
    b.face([(xa, F - 0.10, -0.06), (xb, F - 0.10, up - 0.06), (xb, F - 0.10, up + 0.035), (xa, F - 0.10, 0.035)], k.zinc2); b.quad((xa, F - 0.10, 0.035), (xb, F - 0.10, up + 0.035), (xb, -1.30, up + 0.035), (xa, -1.30, 0.035), k.zinc2); b.quad((xb, F - 0.10, up - 0.06), (xa, F - 0.10, -0.06), (xa, F, -0.06), (xb, F, up - 0.06), k.zinc2)
    # left house: narrow, plastered, bay with three windows
    L = xa + 0.10; zs = (-0.50, -3.45, -6.50, -9.55, DOWN); hs = [[], [], [], []]; b.quad((0, F + 0.004, -0.50), (L, F + 0.004, -0.50), (L, F + 0.004, 0), (0, F + 0.004, 0), k2.trim); b.cornice(0, L, F, -0.50, CORNICE, k2.trim, right=False); dentils(b, 0.05, L - 0.02, F - 0.05, -0.37, k2.trim)
    H.cumba(b, 0.50, 3.0, zs[1] + 0.02, zs[0] - 0.30, k2, 0.58, 1, 3, y=F, flowers=True)
    for i in (1, 2): hs[i] += [H.sash_window(b, x, zs[i + 1] + 0.80, 0.88, 1.62, F, k2, hood=('pediment', 'cornice')[i - 1], shutters=k2.door) for x in (0.55, 2.08)]
    hs[3] += [H.door(b, 0.55, DOWN + 0.15, 1.05, 2.55, F, k2, arch=0.40, lamp=False), H.sash_window(b, 2.15, DOWN + 1.0, 0.85, 1.55, F, k2, hood='none', grille=True)]
    for i in range(4): floor_wall(b, 0, L, zs[i + 1], zs[i], hs[i], k2.wall, k2.trim, i); (b.cornice(0, L, F, zs[i + 1] - 0.10, [(0, 0), (0.05, 0.03), (0.06, 0.10), (0, 0.15)], k2.trim, right=False) if i < 3 else None)
    # right house: limestone, 0.12 m further out, one storey higher; attic lights under the zinc slope
    G_ = F - 0.12; x0 = L; T = k.trim; zr = (up - 0.66, -2.45, -5.55, -8.70, DOWN); hr = [[], [], [], []]; ax = (4.55, 6.25, 7.95); main_cornice(b, xb, w, G_, up - 0.035, k, 0.60, 0.24, 1.0, k.cart); ztop = lambda x: zl(x) - 0.05
    b.face([(x0, G_, zr[0]), (w, G_, zr[0]), (w, G_, up - 0.03), (xb, G_, up - 0.03), (xa + (zr[0] + 0.05) / up * (xb - xa), G_, zr[0])], k.wall)
    b.face([(x0, G_, zr[0] - 0.62), (4.72, G_, zr[0] - 0.62), (4.72, G_, zr[0]), (xa + (zr[0] + 0.05) / up * (xb - xa), G_, zr[0]), (x0, G_, ztop(x0))], k.wall); b.quad((4.72, G_, zr[0] - 0.62), (w, G_, zr[0] - 0.62), (w, G_, zr[0]), (4.72, G_, zr[0]), k.wall)
    for i, x in enumerate(ax): hr[0].append(french(b, x - 0.50, zr[1] + 0.14, 1.0, 1.95, G_, k, arch=0.22 if i != 1 else 0.0, hood='none' if i != 1 else 'cornice', transom=0.1 if i != 1 else 0.42, consoles=False)); balcony(b, x - 0.76, x + 0.76, zr[1] + 0.14, G_, k, 0.46, 'iron', 2)
    for i, x in enumerate(ax): hr[1].append(french(b, x - 0.50, zr[2] + 0.60, 1.0, 1.85, G_, k, hood='cornice', kick=0, consoles=False, sill=True))
    for i, x in enumerate(ax): hr[2].append(french(b, x - 0.48, zr[3] + 0.60, 0.96, 1.75, G_, k, arch=0.2, hood='none', kick=0, sill=True, transom=0.1))
    hr[3] += [(4.0, 6.0, DOWN + 0.05, DOWN + 3.0, 0.5), (6.7, 8.5, DOWN + 0.05, DOWN + 3.0, 0.5)]
    for j, (a, c) in enumerate(((4.0, 6.0), (6.7, 8.5))): p = [(a, DOWN + 0.05), (c, DOWN + 0.05)] + arch_pts(a, c, DOWN + 2.5, 0.5)[::-1]; b.face([(q[0], G_ + 0.3, q[1]) for q in p], night_glass('r94_shop', 1.0, 5, k.eye, w=2.0, h=3.0, sill=0.1, shop=True, power=1.7), [((q[0] - a) / (c - a), (q[1] - DOWN) / 3.0) for q in p], 0.35 + 0.3 * j); b.box(a, c, G_ + 0.22, G_ + 0.3, DOWN, DOWN + 0.55, k.door, 'b'); b.box((a + c) / 2 - 0.03, (a + c) / 2 + 0.03, G_ + 0.22, G_ + 0.3, DOWN + 0.5, DOWN + 2.9, k.door, 'btu')
    for i in range(4): floor_wall(b, x0, w, zr[i + 1], zr[0] - 0.6201 if i == 0 else zr[i], hr[i], k.rust if i == 3 else k.wall, T, i, 0.24, G_)
    for i in range(1, 4): b.cornice(x0, w, G_, zr[i] - 0.12, [(0, 0), (0.05, 0.03), (0.07, 0.10), (0.03, 0.15), (0, 0.17)], T)
    b.face([(x0, F, DOWN), (x0, F, ztop(x0)), (x0, G_, ztop(x0)), (x0, G_, DOWN)], k.wall); b.box(w - 0.44, w, G_ - 0.05, G_, zr[1], zr[0] - 0.02, k.rust, 'btu'); street_lamp(b, 6.35, G_, -9.3, k); b.tube([(L - 0.10, F - 0.06, -0.55), (L - 0.10, F - 0.06, DOWN)], 0.045, k.zinc, 6)
    with left_wall(b): sh = [H.sash_window(b, 4.5, -2.7, 0.8, 1.5, 0, k2, hood='none', frame=0.08), H.sash_window(b, 1.7, -2.7, 0.8, 1.5, 0, k2, hood='none', frame=0.08), H.sash_window(b, 4.5, -7.8, 0.8, 1.5, 0, k2, hood='none', frame=0.08)]; H.ac_unit(b, 3.0, 0, -3.0, k2)
    side_walls(b, w, k2, sh)
    # behind the line, left: parapet, washing line, water butt, herbs
    b.box(0, xa, BACK - 0.24, BACK, -0.05, 0.95, k.para, 'bu'); slabs(b, -0.05, xa, BACK - 0.29, BACK + 0.03, 0.95, 1.02, k.cope); b.box(0, 0.24, 1.12, BACK - 0.24, -0.05, 0.89, k.para, 'bu'); slabs_y(b, -0.04, 0.28, 1.08, BACK - 0.29, 0.89, 0.96, k.cope)
    for x in (0.42, 3.22): pole(b, x, 2.30, 0, 2.05, k, 0.026); b.box(x - 0.02, x + 0.02, 2.0, 2.6, 1.98, 2.02, k.iron)
    with b.moving(wind=lambda p: 0.75 * min(1.0, max(0.0, 1.92 - p[2]))): washing(b, (0.42, 2.06, 2.0), (3.22, 2.06, 2.0), k, ('shirt', 'towel', 'trousers', 'socks', 'shirt'), 4); washing(b, (0.42, 2.54, 2.0), (3.22, 2.54, 2.0), k, ('sheet', 'dress', 'towel'), 7)
    jar(b, 0.72, 3.9, 0, k.terra, 1.05, 2); jar(b, 1.25, 4.25, 0, k.terra, 0.95, 1); tin(b, 0.55, 1.45, 0, k, 1.0, 0); tin(b, 0.86, 1.36, 0, k, 0.9, 2); tin(b, 1.12, 1.48, 0, k, 0.95, 3); lantern(b, 2.6, 4.66, 1.05, k, 1.2, 1.5); tree_pot(b, 2.55, 3.95, 0, k, 0.95, 'lemon')
    # behind the line, right: the glass studio (a real room behind iron bars)
    a, c, y0, y1, h, z = 6.15, 8.85, 2.15, BACK - 0.05, 2.15, up; wl = S.plaster('r94_in', '#eadfc6', 0.25, 'brick', 4, tint=False, peel=0.0); fl = S.wood('r94_fl', '#9a6f45', 'u', 0.14, 0.2, 4); ir = S.metal('r94_iron', '#39464a', 0.2, 2, gloss=0.5)
    b.quad((a, y0, z + 0.012), (c, y0, z + 0.012), (c, y1, z + 0.012), (a, y1, z + 0.012), fl, 0.5); b.quad((a, y1, z), (c, y1, z), (c, y1, z + h + 0.75), (a, y1, z + h + 0.75), wl); b.face([(a + 0.02, y0, z), (a + 0.02, y1, z), (a + 0.02, y1, z + h + 0.75), (a + 0.02, y0, z + h)], wl); b.face([(c - 0.02, y0, z), (c - 0.02, y1, z), (c - 0.02, y1, z + h + 0.75), (c - 0.02, y0, z + h)][::-1], wl); b.face([(c, y0, z), (c, y1, z), (c, y1, z + h + 0.75), (c, y0, z + h)], k.para)
    with b.at(x=a, y=y1, rot=-90): b.face([(0, 0, z - 0.02), (y1 - y0, 0, z - 0.02), (y1 - y0, 0, z + h), (0, 0, z + h + 0.75)], k.para)
    b.box(a - 0.03, c + 0.03, y0 - 0.06, y0 + 0.03, z, z + 0.42, k.para, 'bu'); b.bevbox(a - 0.06, c + 0.06, y0 - 0.10, y0 + 0.04, z + 0.42, z + 0.47, k.cope, 0.012, 'b'); n = 6
    for i in range(n + 1): x = a + (c - a) * i / n; r = 0.030 if i in (0, 3, n) else 0.015; b.box(x - r, x + r, y0 - 0.03, y0 + 0.02, z + 0.46, z + h, ir, 'btu'); b.face([(x - r, y0 - 0.02, z + h + 0.03), (x + r, y0 - 0.02, z + h + 0.03), (x + r, y1, z + h + 0.78), (x - r, y1, z + h + 0.78)], ir); b.face([(x - r, y0 - 0.02, z + h - 0.02), (x - r, y1, z + h + 0.73), (x - r, y1, z + h + 0.78), (x - r, y0 - 0.02, z + h + 0.03)][::-1], ir)
    for zz, r in ((z + h - 0.02, 0.045), (z + 1.35, 0.016)): b.box(a - 0.03, c + 0.03, y0 - 0.045, y0 + 0.02, zz - r, zz + r, ir, 'b')
    for q in (0.0, 0.5, 1.0): yy, zz = y0 + (y1 - y0) * q, z + h + 0.75 * q; b.box(a - 0.03, c + 0.03, yy - 0.02, yy + 0.02, zz, zz + 0.05, ir, 'bu')
    pic = _painting(); easel = S.printed('r94_painting', pic, 0.0, 0.7); easel.detail = 1.4
    with b.at(x=7.05, y=3.35, z=z + 0.02, rot=-14):
        for x in (-0.34, 0.34): b.tube([(x, 0.05, 0), (x * 0.25, 0.12, 1.75)], 0.018, k.wood, 4)
        b.tube([(0, 0.75, 0), (0, 0.13, 1.6)], 0.016, k.wood, 4); b.box(-0.42, 0.42, -0.03, 0.04, 0.66, 0.70, k.woodh)
        with b.at(z=0.70, rx=-7): b.box(-0.46, 0.46, 0.0, 0.03, 0, 0.72, k.white, 'b'); ornament(b, -0.45, 0.45, 0.01, 0.71, -0.002, easel)
    frames = S.printed('r94_frames', _painting(5), 0.0, 0.6)
    for x, zz, ww, hh in ((6.55, 1.35, 0.52, 0.42), (8.35, 1.25, 0.46, 0.60), (7.62, 1.75, 0.60, 0.44)): b.box(x - ww / 2 - 0.03, x + ww / 2 + 0.03, y1 - 0.04, y1, z + zz - hh / 2 - 0.03, z + zz + hh / 2 + 0.03, k.woodh, 'b'); ornament(b, x - ww / 2, x + ww / 2, z + zz - hh / 2, z + zz + hh / 2, y1 - 0.042, frames)
    table(b, 8.22, 3.15, z + 0.012, k, 0.32, 0.72); [b.lathe([(0.03, 0), (0.035, 0.09), (0.03, 0.10)], m, 6, 8.22 + dx, 3.15 + dy, z + 0.732) for dx, dy, m in ((-0.12, -0.10, k.terra), (0.08, -0.14, k.white), (0.14, 0.06, k.brass))]; chair(b, 7.72, 2.85, z + 0.012, 150, k.woodh); crown(b, 6.42, 4.25, z + 0.92, 0.30, 0.26, 0.42, k.lemon, 22, 0.11); jar(b, 6.42, 4.25, z + 0.01, k.terra, 1.0, 0)
    for x in (6.95, 8.15): b.tube([(x, 3.2, z + h + 0.30), (x, 3.2, z + 1.98)], 0.006, k.cable, 3); b.lathe([(0.19, -0.02), (0.05, 0.11), (0, 0.13)], ir, 10, x, 3.2, z + 1.86); b.lathe([(0.0, -0.055), (0.045, -0.02), (0.0, 0.03)], k.bulb, 6, x, 3.2, z + 1.86); b.light(x, 3.2, z + 1.80, '#ffcf92', 2.1, 0.06); glows(b, x, 3.2, z + 1.83, 0.22)
    b.light(7.5, 3.6, z + 2.3, '#ffd9a8', 0.8, 0.3); hedge_box(b, 6.25, 8.75, 1.62, z, k, 0.30, box=k.woodh, d=0.13); big_chimney(b, 5.35, 4.2, 0.55, 0.62, 0.62, 2.45, k, 2); antenna(b, 8.6, 4.8, z + h + 0.7, k, 1.5, rot=160)
    b.extras['surfs'] = [['tile', 0, xa], ['metal', xa, xb], ['wood', xb, w]]; return done(b, [[0, 0], [xa, 0], [xb, up], [w, up]], 'metal')


def _painting(seed=1, w=120, h=96):
    """A small invented picture: the strait at sunset with boats (seed 1) or colour studies."""
    from PIL import Image, ImageDraw, ImageFilter
    r = np.random.default_rng(seed); im = Image.new('RGB', (w, h)); d = ImageDraw.Draw(im)
    if seed == 1:
        for y in range(h): t = y / h; d.line((0, y, w, y), fill=tuple(int(a + (e - a) * t) for a, e in (((240, 200), (176, 100), (96, 110)) if t < 0.5 else ((74, 20), (122, 50), (144, 74)))))
        d.ellipse((70, 26, 88, 44), fill=(255, 226, 160)); d.polygon([(0, 48), (18, 38), (40, 42), (62, 35), (90, 43), (120, 38), (120, 50), (0, 50)], fill=(92, 70, 92))
        for i in range(16): y = 50 + i * 2.6; q = 9 - i * 0.2; d.line((79 - q + r.integers(-3, 4), y, 79 + q, y), fill=(250, 200, 130))
        for x, y, s_ in ((30, 66, 1.0), (52, 58, 0.6)): d.polygon([(x - 12 * s_, y), (x + 12 * s_, y), (x + 8 * s_, y + 5 * s_), (x - 8 * s_, y + 5 * s_)], fill=(40, 30, 34)); d.polygon([(x, y - 2), (x, y - 20 * s_), (x + 10 * s_, y - 3)], fill=(240, 230, 210))
    else:
        P = [(196, 92, 60), (232, 190, 110), (70, 110, 126), (226, 214, 190), (110, 128, 84), (140, 64, 70)]; d.rectangle((0, 0, w, h), fill=P[3])
        for i in range(9): x, y = r.integers(0, w), r.integers(0, h); q = r.integers(12, 34); d.ellipse((x - q, y - q * 0.7, x + q, y + q * 0.7), fill=P[int(r.integers(6))])
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(0.7)), np.float32) / 255; a = np.clip(a * (0.9 + 0.2 * r.random((h, w, 1))), 0, 1); return np.dstack([lin(a), np.ones((h, w))]).astype(np.float32)


ROOFS = {'roof_terrace_7': (roof_terrace_7, 1024, 2048), 'roof_terrace_11': (roof_terrace_11, 1024, 2048), 'roof_gable_8': (roof_gable_8, 1024, 2048), 'roof_step_9': (roof_step_9, 1024, 2048)}
HOUSES, SHARED, FAR = {}, {}, {}


def roof_weight(d):
    """Detail: full for the roof and the top storey, less towards the street, little on right walls (the camera hardly sees them)."""
    c = d.V[d.tri].mean(1); k = np.interp(-c[:, 2], [0, 3.6, 3.8, 6.8, 7.0, 9.8, 10.0, 13], [1.0, 1.0, 0.74, 0.66, 0.50, 0.45, 0.32, 0.26]); k = np.where((d.fn[:, 0] > 0.8) & (np.bincount(d.poly, d.area)[d.poly] > 0.8), k * 0.5, k); return k * np.array([getattr(m, 'detail', 1.0) for m in d.mats])[d.mat]


def bake_roof(name, look=None, draft=False):
    f, W, HH = ROOFS[name]; m = f().mesh(); look = look or RoofLook(); cx = float(m.V[:, 0].max()) / 2; k = 2 if draft else 1
    return bake(m, look, W // k, HH // k, n_sun=6 if draft else 12, n_sky=8 if draft else 24, cams=eyes(m, low=-1.5, high=12), eye=np.array([(cx - 4, -13.5, 3), (cx + 2, -13.5, 3)]), weight=roof_weight, low=1.0, relief=True, gloss=4 if draft else 10)
