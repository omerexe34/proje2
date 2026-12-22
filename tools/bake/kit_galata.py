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
        up = s.sky(np.column_stack([d[:, :2], np.maximum(d[:, 2], 0.02)])); lamp = s.lamps[1] * 0.035 if s.lamps else 0; amb = (s.mid * 0.5 + s.hor * 0.3 + s.zen * 0.2) * s.power; street = s.street * (lamp * 0.62 + amb * 0.75); far = s.hor * s.power * 0.55 + street * 0.25
        el = d[:, 2] / np.maximum(np.linalg.norm(d[:, :2], axis=1), 1e-3); k = np.clip((-el - 0.05) / 0.9, 0, 1)[:, None]; low = far * (1 - k) + street * k; g = np.clip(-d[:, 2] * 12 + 0.5, 0, 1)[:, None]; return (up * (1 - g) + low * g).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- windows with a room behind them
def _cat_mask():
    """Silhouette of a sitting cat (for window sills)."""
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.new('L', (128, 128), 0); d = ImageDraw.Draw(im); d.ellipse((38, 52, 96, 128), fill=255); d.ellipse((30, 22, 74, 64), fill=255); d.polygon([(33, 38), (34, 8), (50, 27)], fill=255); d.polygon([(54, 26), (70, 8), (72, 40)], fill=255); d.polygon([(38, 60), (70, 56), (74, 100), (40, 128)], fill=255); d.arc((74, 84, 122, 126), 20, 190, fill=255, width=9); a = np.asarray(im.filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255; return np.dstack([a, a, a, a])


_CAT = _cat_mask()


def night_glass(name, lit=0.5, seed=0, eye=(1.5, -14, 4.5), w=1.0, h=1.9, sill=0.8, power=1.0, shop=False):
    """Windows at night. Behind every lit pane lies a room in true perspective: walls, floor, lamp, pictures, books, door, sofa; in front
    of it curtains, blinds, plants, sometimes a cat. uv 0..1 over one window, rnd = one number per window (same number, same room)."""
    WALL = np.array([lin(x) for x in ('#ead3a2', '#dba65c', '#b7bd92', '#d79c86', '#9fb4c2', '#efe4cf', '#c78a58', '#e3c48c')]); LAMP = np.array([lin(x) for x in ('#ffcb86', '#ffbd6e', '#ffd9a4', '#ffe6c4', '#ffb566')]); CUR = np.array([lin(x) for x in ('#fff0d6', '#f8dfb4', '#f4cd96', '#e8a878', '#d7dfe2', '#d98f7c')]); E = np.asarray(eye, np.float32); key = lambda r: (np.asarray(r) * 99991).astype(int)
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
    m = S.Mat(name, f, avg='#3a4249', rough=0.06, spec=0.5, coat=1.0); m.glow = lambda r: np.where(on_(r)[:, None], lamp_(r) * 0.17 * power, 0).astype(np.float32); return m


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


def pavers(name, size=0.32, pal=('#b0694a', '#c0795a', '#a25a40', '#c98b6b', '#94533f', '#b87257'), joint='#8f8577', seed=0, kind='square', moss=0.5, laid=1.0, lime=0.35, rough=0.7):
    """Terracotta paving of a roof terrace: every tile lies a little differently, so low light catches it. kind: square, brick, hex."""
    P = np.array([lin(x) for x in pal])

    def f(q):
        s = seed * 41 + 7; n = q.fbm(9, 4, 0.62, s + 1); big = q.fbm(0.42, 4, 0.6, s + 2); fi = q.fbm(55, 2, 0.5, s + 3); w = (q.fbm(1.7, 2, 0.5, s) - 0.5) * 0.022
        if kind == 'hex': d, i, j, fx, fy = _hex(q.x + w, q.y + w, size); d = d - 0.005; r = rand(i, j, seed=s)
        else: d, r, (fx, fy), row = courses(q.x + w, q.y + w, size, size if kind == 'square' else size / 2, 0.011, 0, 0.0 if kind == 'square' else 0.5, s); fx, fy = fx - 0.5, fy - 0.5
        k = (r * 99991).astype(int); r2, r3, r4 = rand(k, seed=s + 1), rand(k, seed=s + 2), rand(k, seed=s + 3); m = step(d, -0.001, 0.004); c = P[(r * len(P) * 0.999).astype(int)]; c = sc(c, (0.74 + 0.36 * r2) * (0.74 + 0.52 * n)); c = np.where((r3 > 0.94)[:, None], mix(c, C('#c9b196'), 0.55), c); c = sc(c, 0.80 + 0.42 * step(big, 0.25, 0.75)); st = step(q.fbm(1.1, 5, 0.65, s + 5), 0.56, 0.68); c = sc(c, 1 - 0.38 * st); lm = step(q.fbm(1.9, 5, 0.66, s + 6), 0.60, 0.72) * lime; c = mix(c, C('#cfc4b4'), lm * 0.6)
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


def kilim(seed=0, w=96, h=48):
    """Woven rug pattern (diamonds, steps, bands) as a picture for cushions and rugs."""
    r = np.random.default_rng(seed); P = np.array([lin(x) for x in (('#8f2f2a', '#24384f', '#d9a14a', '#efe3c8', '#4f6b52'), ('#a23b2c', '#e9d9b6', '#2f4a5e', '#c98a3a', '#5d2430'), ('#2e4f63', '#e7d6b0', '#b5452f', '#d8a043', '#1f2f3f'))[seed % 3]]); y, x = np.mgrid[0:h, 0:w]; k = np.zeros((h, w), int); per = 24; a = np.abs((x % per) - per / 2); b = np.abs((y % per) - per / 2); d = (a // 2) * 2 + (b // 2) * 2; k = np.where(d < 5, 2, np.where(d < 9, 3, np.where(d < 12, 1, 0))); bd = (y < 5) | (y >= h - 5); k = np.where(bd, np.where((x // 3) % 2 == 0, 3, 4), k); k = np.where((y == 5) | (y == h - 6), 1, k); im = P[k] * (0.88 + 0.24 * r.random((h, w, 1))); return np.dstack([im, np.ones((h, w))]).astype(np.float32)


class RK(NightKit):
    """Materials shared by the roofs (plus those of the house below)."""
    eye = (2.5, -14, 3.0)
    def __init__(k, seed, wall='#efe9dd', trim='#f3ede0', **q):
        NightKit.eye = RK.eye; super().__init__(seed, wall, trim, **{'lit': 0.5, **q}); n = f'r{seed}_'; k.n = n; k.pave = pavers(n + 'pave', seed=seed); k.cope = S.stone(n + 'cope', 'smooth', ('#b9ae9a', '#cdc2ac'), seed=seed + 1, moss=0.35, dirt=0.5); k.kerb = S.stone(n + 'kerb', 'smooth', ('#c4baa6', '#d8cdb8'), seed=seed + 2, moss=0.15, dirt=0.4); k.para = S.plaster(n + 'para', '#e9e2d4', 0.55, 'brick', seed + 5, tint=False); k.zinc2 = sheetmetal(n + 'zinc', seed=seed); k.wood = S.wood(n + 'wood', '#8a6440', 'v', 0, 0.5, seed); k.woodh = S.wood(n + 'woodh', '#8a6440', 'u', 0, 0.5, seed + 1); k.bulb = S.flat('bulb', '#ffe0b0', emit=5.0, dirt=0); k.glow = S.flat('lampglow', '#ffd197', emit=2.2, dirt=0); k.glow.glow = lin('#ffd197') * 1.2; k.soil = S.flat('soil', '#3d2f24', 0.95); k.cable = S.flat('cable', '#1c1c1f', 0.6, dirt=0)
        k.vine = S.leaf('vine', '#4f6d2e', '#8fa044', 5); k.olive = S.leaf('olive', '#6d7d5a', '#a3ad86', 6); k.lemon = S.leaf('lemon', '#3d6a2c', '#6f9a3c', 7); k.ivy = S.leaf('ivy', '#2f5230', '#5c7f3c', 8); k.boug = S.leaf('boug', '#4c6b35', '#7f9a48', 9, flowers=['#d23a86', '#e05a9c', '#b92f78'], share=0.62)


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


def bulbs(b, p, q, n, k, sag=0.25, power=0.42, color=WARM, r=0.030, cable=True, every=1):
    """String of light bulbs from p to q. Every bulb shines (one lamp per `every` bulbs)."""
    p, q = np.array(p, float), np.array(q, float); at = lambda t: p + (q - p) * t - np.array([0, 0, sag * 4 * t * (1 - t)])
    if cable: b.tube([at(i / 9) for i in range(10)], 0.008, k.cable, 3)
    for i in range(n):
        c = at((i + 0.5) / n); b.lathe([(0, -0.115), (r, -0.085), (r * 0.8, -0.045), (0, -0.028)], k.bulb, 5, *c); b.lathe([(0.012, -0.05), (0.012, 0.005)], k.cable, 4, *c)
        if i % every == every // 2: b.light(c[0], c[1], c[2] - 0.08, color, power * every, r)


def lantern(b, x, y, z, k, s=1.0, power=1.1, hang=0.0):
    """Iron lantern with six panes; hang: length of its chain."""
    if hang: b.tube([(x, y, z + 0.36 * s), (x, y, z + 0.36 * s + hang)], 0.006, k.iron, 3)
    b.lathe([(0.055 * s, 0.05 * s), (0.092 * s, 0.22 * s)], k.glow, 6, x, y, z); b.lathe([(0, 0), (0.07 * s, 0), (0.075 * s, 0.05 * s), (0.05 * s, 0.05 * s)], k.iron, 6, x, y, z); b.lathe([(0.10 * s, 0.215 * s), (0.105 * s, 0.24 * s), (0.04 * s, 0.31 * s), (0.018 * s, 0.33 * s), (0, 0.37 * s)], k.iron, 6, x, y, z)
    for i in range(6): a = math.radians(60 * i); b.tube([(x + 0.060 * s * math.cos(a), y + 0.060 * s * math.sin(a), z + 0.05 * s), (x + 0.097 * s * math.cos(a), y + 0.097 * s * math.sin(a), z + 0.22 * s)], 0.006 * s, k.iron, 3)
    b.light(x, y, z + 0.14 * s, '#ffc583', power, 0.07 * s)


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


def crown(b, x, y, z, rx, ry, rz, m, n=60, size=0.12, seed=None, up=0.3, fruit=None, nf=0, front=0.6):
    """Leaves on an ellipsoid, denser towards the camera; the inside stays dark and full."""
    r = b.r
    for i in range(n):
        d = r.normal(size=3); d /= np.linalg.norm(d) + 1e-9
        if d[1] > front: d[1] *= -1
        q = 0.62 + 0.42 * r.random(); c = np.array([x + d[0] * rx * q, y + d[1] * ry * q, z + d[2] * rz * q]); nn = d + r.normal(size=3) * 0.45 + np.array([0, -0.35, up]); nn /= np.linalg.norm(nn); u = np.cross(nn, r.normal(size=3)); u /= np.linalg.norm(u) + 1e-9; w = np.cross(nn, u); L = size * (0.7 + 0.6 * r.random()); b.face([c - w * L, c + u * L * 0.55 + nn * L * 0.12, c + w * L, c - u * L * 0.55 + nn * L * 0.12], m, [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)])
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
    b.tube([(x, y, t), (x + 0.03 * s, y, t + 0.35 * s), (x - 0.02 * s, y, t + 0.75 * s)], [0.032 * s, 0.026 * s, 0.018 * s], k.wood, 5); m = {'olive': k.olive, 'lemon': k.lemon, 'boug': k.boug}[kind]; n, L = {'olive': (46, 0.10), 'lemon': (42, 0.115), 'boug': (50, 0.10)}[kind]
    for dx, dz, q in ((-0.22, 0.86, 0.95), (0.20, 0.92, 1.0), (0.0, 1.22, 0.85)): b.tube([(x, y, t + 0.55 * s), (x + dx * 0.8 * s, y, t + dz * 0.95 * s)], 0.012 * s, k.wood, 3); crown(b, x + dx * s, y + 0.04 * r.random(), t + dz * s, 0.30 * q * s, 0.28 * q * s, 0.25 * q * s, m, n, L * s, fruit=k.flowers[2] if kind == 'lemon' else None, nf=4 if kind == 'lemon' else 0)


TINS = ('#c33a2c', '#2f6e52', '#d9a441', '#2f5d8a', '#e8e2d2')


def tin(b, x, y, z, k, s=1.0, col=None, plant='flower'):
    """An empty olive oil tin used as a flower pot."""
    i = int(b.r.integers(len(TINS))) if col is None else col; m = S.metal(f'tin{i}', TINS[i], 0.45, i, gloss=0.5); w = 0.125 * s; b.bevbox(x - w, x + w, y - w, y + w, z, z + 0.33 * s, m, 0.012); b.box(x - w - 0.002, x + w + 0.002, y - w - 0.002, y - w, z + 0.10 * s, z + 0.23 * s, k.white if i < 4 else S.flat('tinred', '#b23a2c', 0.5), 'btu'); H.foliage(b, x, y, z + 0.47 * s, 0.21 * s, k, int(20 * s), int(b.r.integers(4)) if plant == 'flower' else None)


def vine_roof(b, x0, x1, y0, y1, z, k, n=230, hang=13, seed=0):
    """Vine leaves lying on a pergola, some strands hanging down in front."""
    r = b.r
    for i in range(n):
        x, y = r.uniform(x0, x1), y0 + (y1 - y0) * r.random() ** 1.5; c = np.array([x, y, z - 0.02 + 0.20 * r.random() ** 1.4]); nn = np.array([r.normal() * 0.6, -0.75 + r.normal() * 0.4, 0.65]); nn /= np.linalg.norm(nn); u = np.cross(nn, r.normal(size=3)); u /= np.linalg.norm(u); w = np.cross(nn, u); L = 0.075 + 0.045 * r.random(); b.face([c - w * L, c + u * L * 0.85, c + w * L, c - u * L * 0.85], k.vine, [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)])
    for i in range(hang):
        x = x0 + (x1 - x0) * (i + 0.2 + 0.6 * r.random()) / hang; L0 = 0.15 + 0.45 * r.random() ** 2; m = int(3 + L0 * 12)
        for j in range(m): t = (j + 0.5) / m; c = np.array([x + 0.07 * r.normal(), y0 - 0.05 + 0.05 * r.normal(), z + 0.05 - L0 * t]); L = 0.085 * (1.1 - 0.4 * t); a = r.uniform(0, 6.28); u, w = np.array([math.cos(a), 0.2, math.sin(a)]), np.array([-math.sin(a), 0.25, math.cos(a)]); b.face([c - w * L, c + u * L * 0.8, c + w * L, c - u * L * 0.8], k.vine, [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)], flip=True)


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


CORNICE = [(0.0, 0.0), (0.05, 0.03), (0.07, 0.10), (0.05, 0.13), (0.10, 0.20), (0.18, 0.27), (0.20, 0.33), (0.20, 0.38)]


def street_lamp(b, x, y, z, k, power=9, out=0.75):
    """Wall lamp of the old town on a long iron arm."""
    b.tube([(x, y, z), (x, y - out * 0.5, z + 0.16), (x, y - out, z + 0.12)], 0.018, k.iron, 5); b.tube([(x, y, z - 0.35), (x, y - out * 0.35, z - 0.02), (x, y - out * 0.6, z + 0.14)], 0.012, k.iron, 4); lantern(b, x, y - out, z - 0.36, k, 1.35, power)


# ---------------------------------------------------------------------------------------------------- 1. rideable roofs
def flat_roof(b, w, k, floor, back=BACK - 0.2, kerb=True, cornice=True):
    """Walking surface, stone kerb (0.07 m) at the front edge, cornice with teeth below it, flush metal edges left and right."""
    b.quad((0, -1.30, 0), (w, -1.30, 0), (w, back, 0), (0, back, 0), floor, 0.5); edge_strip(b, 0, w, -1.30, 1.10, 0, k.zinc2)
    if kerb: slabs(b, -0.08, w + 0.08, FRONT - 0.24, -1.30, -0.045, 0.06, k.kerb, 1.15, 0.02)
    if cornice: b.cornice(0, w, FRONT, -0.50, CORNICE, k.trim); dentils(b, 0.05, w - 0.05, FRONT - 0.05, -0.37, k.trim)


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
    bulbs(b, (4.15, 1.98, 2.36), (4.95, 2.72, 2.20), 3, k, 0.10); b.extras = dict(kind='roof', top=[[0, 0], [w, 0]], surf='tile', z1=0.0); return b


ROOFS = {'roof_terrace_7': (roof_terrace_7, 1024, 2048)}
HOUSES, SHARED, FAR = {}, {}, {}


def roof_weight(d):
    """Detail: full for the roof and the top storey, less towards the street, little on right walls (the camera hardly sees them)."""
    c = d.V[d.tri].mean(1); k = np.interp(-c[:, 2], [0, 3.6, 3.8, 6.8, 7.0, 9.8, 10.0, 13], [1.0, 1.0, 0.74, 0.66, 0.50, 0.45, 0.32, 0.26]); return np.where((d.fn[:, 0] > 0.8) & (np.bincount(d.poly, d.area)[d.poly] > 0.8), k * 0.5, k)


def bake_roof(name, look=None, draft=False):
    f, W, HH = ROOFS[name]; m = f().mesh(); look = look or RoofLook(); cx = float(m.V[:, 0].max()) / 2; k = 2 if draft else 1
    return bake(m, look, W // k, HH // k, n_sun=6 if draft else 12, n_sky=8 if draft else 24, cams=eyes(m, low=-1.5, high=12), eye=np.array([(cx - 4, -13.5, 3), (cx + 2, -13.5, 3)]), weight=roof_weight, low=1.0, relief=True, gloss=4 if draft else 10)
