"""Roofs, houses and landmarks of Galata / Beyoğlu at night. Baked with the light of the level 'istanbul'.

    python tools/bake/kit_galata.py [names …] [--draft] [--cache folder] [--out file.glb] [--pack]
Names: a roof (roof_…), a house, a set of props (props_a, props_b) or a distant model. Without names everything is baked (about one hour on a
busy machine). Finished models are kept as pickles in the cache folder; the GLB is always written from all that is there. --pack only writes it.

Roof houses are RIDEABLE: origin at roof level, the bike rides along x at y = 0 on extras['top'], the front wall stands at y = FRONT and
goes 13 m down. Nothing rises above the riding surface between y = -1.3 and extras['free'][1] (1.6 m or more, measured in the mesh).
Houses in the background stand like those of kit_balat (left front corner at the origin, street at z = 0).
"""
import contextlib
import argparse, copy, math, os, pickle, sys, time
from contextlib import contextmanager
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bake as BK
from bake import ROOT, Look, bake, bake_many, eyes, lin, save_kit, scene_of, show
from shape import B, Mesh, arch_pts, ears, pointed_arch
from noise import cells, courses, rand, step
from surf import C, mix, sat, sc, weather
import kit_pots as KP
import house_plants as HP
import houses as H, surf as S, lettering as LT, kit_balat as KB, backs as BB
import old_walls as OW, tileroof as TR

FRONT, BACK, DOWN = -1.42, 5.0, -13.0                                  # front wall, back edge of the roofs, street
SHIFT = 0.55; REAR = BACK + SHIFT                                      # the dressing of a roof is built with its back at BACK and then moved
                                                                       # back by SHIFT: the rider gets a lane from y = -1.3 to about +1.6
WARM = '#ffcf94'                                                       # light bulbs


# ---------------------------------------------------------------------------------------------------- triangles
def lean(b, x=0.0, y=0.0, z=0.0):
    """True where a model is only seen from afar: b.lean(z) says so for a height. There edges have no bevel and round parts fewer sides."""
    f = getattr(b, 'lean', None); return f is not None and f((b.M @ np.array([x, y, z, 1.0]))[2])


def _bevbox(b, x0, x1, y0, y1, z0, z1, mat, c, skip=''): return b.box(x0, x1, y0, y1, z0, z1, mat, skip) if lean(b, x0, y0, z1) else _old[0](b, x0, x1, y0, y1, z0, z1, mat, c, skip)
def _lathe(b, prof, mat, n=12, x=0, y=0, z=0, a0=0, a1=360): n = min(n, 6) if max(p[0] for p in prof) < 0.055 else n; return _old[1](b, prof, mat, max(5, round(n * 0.62)) if n > 5 and a1 - a0 == 360 and lean(b, x, y, z) else n, x, y, z, a0, a1)
def _tube(b, pts, r, mat, n=6, caps=False, closed=False): return _old[2](b, pts, r, mat, max(3, n - 2) if lean(b, *pts[0]) else n, caps, closed)


_old = B.bevbox, B.lathe, B.tube; B.bevbox, B.lathe, B.tube = _bevbox, _lathe, _tube          # only in this program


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
    m = S.Mat(name, f, avg='#3a4249', rough=0.06, spec=0.5, coat=1.0); m.on = lambda r: bool(on_(np.array([r]))[0]); m.glow = lambda r: np.where(on_(r)[:, None], lamp_(r) * 0.36 * power, 0).astype(np.float32); return m


class NightKit(H.Kit):
    """Materials of kit_balat's houses with the night windows."""
    eye = (1.5, -16, 7.0)
    def __init__(k, seed, *a, **q): super().__init__(seed, *a, **q); k.glass = night_glass(f'g{seed}_glass', q.get('lit', 0.0), seed, NightKit.eye); wd = a[4] if len(a) > 4 else q.get('wood', '#7a4a30'); k.door = S.paintwood(k.trim.name + 'd2', a[3] if len(a) > 3 else wd, 'v', 0, 0.02, seed + 1, tint=0.0)


def shutterpaint(name, color, seed=0):
    """Oil paint on shutters and doors: whole (flecks of bare wood shone like rust in the light of the lamps), faded in long streaks, darker in every joint. Twice as many points as the wall: their slats are 8 cm."""
    A = C(color)

    def f(q):
        s = seed * 17 + 3; big = q.fbm(0.9, 3, 0.6, s); st = q.fbm((9.0, 9.0, 0.7), 3, 0.6, s + 4); c = sc(A, (0.86 + 0.26 * big + 0.12 * (st - 0.5)) * (0.96 + 0.08 * q.rnd)); c = mix(c, mix(A, C('#d8d2c4'), 0.5), 0.10 * step(st, 0.55, 0.8)); c = sc(c, 1 - 0.45 * step(q.ao, 0.25, 0.8)); c, _ = weather(q, c, 0.18, 0.3, s); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=0.5)
    m = S.Mat(name, f, avg=A * 0.92, rough=0.5, spec=0.35); m.detail = 2.2; return m


@contextmanager
def night_houses():
    """Inside this block the houses of kit_balat are built with rooms behind their windows and with paint that has not come off in flakes everywhere."""
    old = KB.Kit, KB.cap, H.gutter, TR.ROUND, KB.render, KB.siding
    class Night(old[0]):
        def __init__(k, seed, *a, **q):
            super().__init__(seed, *a, **q); n = f'n{seed}_'; k.glass = KB.wide(night_glass(n + 'glass', q.get('lit', 0.0), seed, NightKit.eye), 1.5); wd = a[3] if len(a) > 3 else q.get('wood', '#7a4a30'); k.door = shutterpaint(n + 'door', wd, seed + 1); k.zinc, k.lead = roofmetal('zinc'), roofmetal('lead')
    KB.Kit, KB.cap, H.gutter, TR.ROUND = Night, zinc_cap, trough, True; KB.render, KB.siding = S.night_walls(KB)
    try: yield
    finally: KB.Kit, KB.cap, H.gutter, TR.ROUND, KB.render, KB.siding = old


# Zinc and lead under a night sky: the pale metal of the day kits took its blue and stood there as bright cards
METAL = dict(zinc='#625d55', tin2='#6a645b', lead='#4d4f50', seams='#5e5a53')
def roofmetal(name): return sheetmetal(name, METAL[name], 3, 0.42 if name == 'seams' else 0.0, 0.20, 0.35, (lambda q: (q.uv[:, 0], q.uv[:, 1])) if name == 'seams' else None, 0.5)


def dusk(b):
    """Every bright zinc and lime of a finished model gives way to a dark one."""
    for i, m in enumerate(b.mats):
        if m.name in ('zinc', 'tin2', 'lead'): b.mats[i] = roofmetal(m.name)
        elif m.name == 'lime': b.mats[i] = TR.lime('lime', '#857a6a')                  # (the pale bed of the ridge tiles was a light blue ribbon under the night sky)
    return b


def seamed(b, lo, hi, edge=0.036, gut=True):
    """Little metal roof between the points lo (its eave, left to right) and hi (at the wall): sheets with standing seams every 42 cm, a rolled edge all round and a half round gutter under the eave."""
    lo, hi = [np.asarray(p, float) for p in lo], [np.asarray(p, float) for p in hi]; m, z = roofmetal('seams'), roofmetal('zinc'); w = 0.0
    for a, c, d, e in zip(lo, lo[1:], hi[1:], hi):
        U = c - a; L = float(np.linalg.norm(U)); U = U / L; N = np.cross(U, e - a); N = N / np.linalg.norm(N); V = np.cross(N, U); P = [a, c, d, e]; b.face([tuple(p) for p in P], m, [(w + float((p - a) @ U) + 0.21, float((p - a) @ V)) for p in P], 0.5); w += L
        n = max(1, round(L / 0.42))                                               # the folds themselves, two fingers high
        for i in range(1, n):
            t = i / n; p, q = a + (c - a) * t, e + (d - e) * t
            if np.linalg.norm(q - p) < 0.12: continue
            u, h = U * 0.010, N * 0.024; b.face([tuple(p - u), tuple(p + u), tuple(p + u * 0.6 + h), tuple(p - u * 0.6 + h)], z, rnd=0.5); b.face([tuple(p - u * 0.6 + h), tuple(p + u * 0.6 + h), tuple(q + u * 0.6 + h), tuple(q - u * 0.6 + h)], z, rnd=0.6); b.face([tuple(q - u), tuple(p - u), tuple(p - u * 0.6 + h), tuple(q - u * 0.6 + h)], z, rnd=0.4); b.face([tuple(p + u), tuple(q + u), tuple(q + u * 0.6 + h), tuple(p + u * 0.6 + h)], z, rnd=0.4)
    if gut: b.tube([tuple(p - np.array((0, 0, 0.030))) for p in lo], edge, z, 5, caps=True)


def zinc_cap(b, path, z, k, rise=0.24, m=None, over=0.20):
    """KB.cap for the night: cornice of a bay, on it a roof of seamed zinc."""
    KB.mould(b, path, z, [(0, 0), (.05, .03), (.06, .09), (over - .03, .15), (over, .19), (over, .25)], k.trim, caps=False); y0 = path[0][1]; cx = (path[0][0] + path[-1][0]) / 2; seamed(b, [(*p, z + .255) for p in KB.off(path, over)], [(cx + (p[0] - cx) * .92, y0, z + .25 + rise) for p in path])


PIPES = {'house_a': (5.42, None), 'house_b': (4.56, 3.45)}                               # where the rain goes down: x, foot (None: the house has a pipe there)
def trough(b, x0, x1, y, z, k, down=None, zb=0.0):
    """H.gutter for the night: open half round gutter on hooks, closed at both ends, with an outlet and a pipe down the wall."""
    t = TR.Stuff(1); t.zinc = roofmetal('zinc'); t.dark = S.flat('gutter_in', '#23211f', 0.9); TR.gutter(b, (x0, y + 0.075, z + 0.02), (x1, y + 0.075, z + 0.02), t, (0, -1, 0), litter=True, seed=3); px, foot = PIPES.get(b.name, (x1 - 0.35, None)); m = t.zinc
    b.lathe([(0.040, -0.17), (0.040, -0.12), (0.070, -0.055)], m, 6, px, y - 0.015, z); b.tube([(px, y - 0.015, z - 0.15), (px, y * 0.72, z - 0.30), (px, -0.10, z - 0.42), (px, -0.09, z - 0.62)], 0.040, m, 6)
    if foot is not None: KB.pipe(b, px, 0, z - 0.45, foot, k, 0.042)


def right_wall(b, ends, m):
    """The painted advert belongs to the left wall: seen from the road above, a house of the lower quarter showed it on its right wall in mirror writing."""
    for i, f in enumerate(b.f):
        if b.mats[b.mi[i]].name.endswith(ends):
            p = np.array([b.v[j] for j in f[:3]]); n = np.cross(p[1] - p[0], p[2] - p[0])
            if n[0] > 0.9 * np.linalg.norm(n): b.mi[i] = b.mat(m)
    return b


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
        if kind == 'hex': d, i, j, fx, fy = _hex(q.u + w, q.v + w, size); d = d - 0.005; r = rand(i, j, seed=s)
        else: d, r, (fx, fy), row = courses(q.u + w, q.v + w, size, size if kind == 'square' else size / 2, 0.011, 0, 0.0 if kind == 'square' else 0.5, s); fx, fy = fx - 0.5, fy - 0.5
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


def shine(name, color, e, glow=0.0, rough=0.3):
    """Glowing glass: shows its own light only, lamps close to it do not wash it out. glow: radiance it sends to its neighbours."""
    c = lin(color); m = S.Mat(name, lambda q: dict(c=np.repeat(c[None] * 0.05, q.n, 0), h=np.zeros(q.n, np.float32), paint=0.0, rough=rough, emit=np.repeat(c[None] * e, q.n, 0)), avg=c * 0.3, rough=rough, spec=0.6); m.glow = c * glow if glow else None; return m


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
        NightKit.eye = type(k).eye; super().__init__(seed, wall, trim, **{'lit': 0.5, **q}); n = f'r{seed}_'; k.n = n; k.pave = pavers(n + 'pave', seed=seed); k.cope = S.stone(n + 'cope', 'smooth', ('#b9ae9a', '#cdc2ac'), seed=seed + 1, moss=0.35, dirt=0.5); k.kerb = S.stone(n + 'kerb', 'smooth', ('#c4baa6', '#d8cdb8'), seed=seed + 2, moss=0.15, dirt=0.4); k.para = S.plaster(n + 'para', '#e9e2d4', 0.55, 'brick', seed + 5, tint=False); k.zinc2 = sheetmetal(n + 'zinc', '#66615a', seed); k.wood = S.wood(n + 'wood', '#8a6440', 'v', 0, 0.5, seed); k.woodh = S.wood(n + 'woodh', '#8a6440', 'u', 0, 0.5, seed + 1); k.bulb = shine('bulb', '#ffd596', 2.4); k.glow = shine('lampglow', '#ffbe70', 1.35, 1.0); k.kerb.detail, k.cope.detail, k.para.detail = 1.5, 1.35, 1.3; k.soil = S.flat('soil', '#3d2f24', 0.95); k.cable = S.flat('cable', '#1c1c1f', 0.6, dirt=0); k.dish_ = S.flat('dish', '#d8d5cc', 0.42, 0.08, spec=0.5, dirt=0.4)
        k.flowers[3] = S.flat('fl_lila', '#a98ad0', 0.6, dirt=0); k.vine = S.leaf('vine', '#4f6d2e', '#8fa044', 5); k.olive = S.leaf('olive', '#8a9d62', '#c3cf97', 6); k.lemon = S.leaf('lemon', '#3d6a2c', '#6f9a3c', 7); k.ivy = S.leaf('ivy', '#3f7038', '#86a94c', 8); k.boug = S.leaf('boug', '#4c6b35', '#7f9a48', 9, flowers=['#c94487', '#d9689f', '#b03a76'], share=0.62)
        for m, a in ((k.vine, ('#466129', '#849544', 0.085)), (k.olive, ('#7f9159', '#b4c08a', 0.042)), (k.lemon, ('#365f28', '#64903a', 0.065)), (k.ivy, ('#3a6532', '#789a46', 0.060)), (k.boug, ('#456230', '#728f44', 0.055, ('#bf4a86', '#cf6d9f', '#a53f74'), 0.42)), (k.leafs[0], ('#456b2e', '#789a40', 0.06)), (k.leafs[1], ('#385f34', '#6d914c', 0.06))): m.mass = leafmass(m.name + '_m', a[0], a[1], a[2], *a[3:], seed=len(m.name))


# ---------------------------------------------------------------------------------------------------- parts of the roofs
def slabs(b, x0, x1, y0, y1, z0, z1, m, length=0.95, bev=0.014, gap=0.006, wob=0.004, skip='u'):
    """Row of coping stones along x."""
    n = max(1, round((x1 - x0) / length)); r = b.r; q = np.random.default_rng(int(abs(x0 + y0 * 3 + z0 * 7 + x1) * 1000)); W = q.uniform(0.86, 1.16, n); W = np.concatenate([[0], np.cumsum(W / W.sum())]) * (x1 - x0) + x0
    for i in range(n):                                                             # no two stones are of the same length, now and then one has cracked in two
        d = wob * (r.random() - 0.5) * 2; a, c = W[i] + (gap if i else 0), W[i + 1] - (gap if i < n - 1 else 0); t = a + (c - a) * q.uniform(0.35, 0.65); e = 0.0045 * q.uniform(-1, 1)
        for u, v, g in ([(a, c, 0)] if q.random() > 0.26 or c - a < 0.6 else [(a, t - 0.004, 0), (t + 0.004, c, e)]): b.bevbox(u, v, y0 + d + g, y1, z0, z1 - wob + d - abs(g), m, bev, skip)


def slabs_y(b, x0, x1, y0, y1, z0, z1, m, length=0.95, bev=0.014):
    """The same along y (tops of side parapets)."""
    n = max(1, round((y1 - y0) / length))
    for i in range(n): a, c = y0 + (y1 - y0) * i / n, y0 + (y1 - y0) * (i + 1) / n; b.bevbox(x0, x1, a + 0.004, c - 0.004, z0, z1, m, bev, 'ub')


LEAN = [(0.052, 0.0), (0.052, 0.035), (0.031, 0.060), (0.063, 0.172), (0.030, 0.380), (0.047, 0.410), (0.050, 0.470)]          # baluster with the turns one can tell apart from the lane


def lean_balusters(b, x0, x1, y0, y1, z, m, h=0.80, gap=0.205):
    """old_walls.balusters with half the triangles."""
    c = (y0 + y1) / 2; L = h - 0.20; n = max(2, round((x1 - x0) / gap)); b.box(x0, x1, y0, y1, z - 0.10, z + 0.11, m, 'lru'); [b.lathe([(r, q * L / 0.47) for r, q in LEAN], m, 6, x0 + (x1 - x0) * (i + 0.5) / n, c, z + 0.11) for i in range(n)]
    b.quad((x0, y1, z + 0.11 + L), (x1, y1, z + 0.11 + L), (x1, y0, z + 0.11 + L), (x0, y0, z + 0.11 + L), m); b.bevbox(x0, x1, y0 - 0.03, y1 + 0.03, z + h - 0.09, z + h, m, 0.016, 'lru')


class new_boxes:
    """While a house is built its window boxes hold real geraniums (houses.flower_box serves many kits that are not baked anew)."""
    def __enter__(s): s.old = H.flower_box; H.flower_box = lambda b, x0, x1, y, z, k, kind=None: (b.bevbox(x0, x1, y - 0.09, y + 0.09, z, z + 0.16, k.terra, 0.012), KP.boxful(b, x0, x1, y - 0.01, z + 0.15, (-.5, -.85, .25), (('red', 'pink'), ('salmon', 'white'))[int(b.r.integers(2))]))
    def __exit__(s, *a): H.flower_box = s.old


def ac_box(b, x, y, z, k):
    """houses.ac_unit with a third of its triangles."""
    b.bevbox(x, x + 0.82, y - 0.36, y - 0.06, z, z + 0.56, k.white, 0.015); at = lambda r, a, d=0.0: (x + 0.30 + r * math.cos(a), y - 0.365 - d, z + 0.28 + r * math.sin(a)); n = 12; b.face([at(0.235, 2 * math.pi * i / n) for i in range(n)], k.dark)
    for r in (0.09, 0.18): [b.quad(at(r + 0.011, 2 * math.pi * i / 10, 0.006), at(r + 0.011, 2 * math.pi * (i + 1) / 10, 0.006), at(r - 0.011, 2 * math.pi * (i + 1) / 10, 0.006), at(r - 0.011, 2 * math.pi * i / 10, 0.006), k.white) for i in range(10)]
    for q in (0.12, 0.70): b.box(x + q, x + q + 0.04, y - 0.34, y, z - 0.05, z, k.iron)
    b.tube([(x + 0.82, y - 0.12, z + 0.1), (x + 0.95, y - 0.10, z + 0.05), (x + 0.95, y - 0.03, z - 1.2)], 0.018, k.white, 4)


def parapet(b, x0, x1, k, h=0.95, y=BACK, t=0.24, sides=(True, True), y0=1.12, m=None, cope=None, seed=1, style='plaster', lean=False):
    """Low walls behind the riding line: along the back edge and, from y0 on, along both sides, each side ends in a pier. Plaster has come off in places. style 'stone': turned balusters on the left."""
    m, cope = m or k.para, cope or k.cope; hs = h - 0.06; W = x1 - x0; r = np.random.default_rng(seed * 31 + 5); br = dict(bricks=OW.clinker(k.n + 'clinker', seed=seed), mortar=S.flat(k.n + 'mortar', '#a5988a', 0.95, 0.3, dirt=0.7), rim=S.flat(k.n + 'rim', '#d9cfbe', 0.95, 0.2, dirt=0.3))
    hole = lambda L, n, H_: []                                                  # (closed: the simpler versions lost the bricks behind the holes, one looked right through the wall; the plaster shows its bricks by itself)
    OW.broken(b, x0, x1, -0.10, h, m, hole(W, max(1, round(W / 3.5)), h), y - t, seed=seed, **br); b.box(x0, x1, y - t, y, -0.10, h, m, 'fbu'); OW.coping(b, x0 - 0.05, x1 + 0.05, y - t - 0.05, y + 0.03, h, cope, seed=seed, length=1.0 if lean else 0.62)
    for i, (x, on) in enumerate(((x0, sides[0]), (x1 - t, sides[1]))):
        if not on: continue
        far = y if i == 0 else y - t; L = far - y0 - 0.16                             # the wall one rides towards: from the back (0) to its pier (L)
        if style == 'stone' and i == 0:
            with b.at(x=x, y=far, rot=-90):
                c = L - t; n = 2; P = [t + (c + 0.05) * j / n for j in range(n + 1)]; [(lean_balusters if lean else OW.balusters)(b, p + 0.13, q - 0.13, 0.02, t - 0.02, 0, cope, hs) for p, q in zip(P, P[1:])]; [OW.pier(b, p, t / 2, 0, 0.28, h + 0.02, cope, cope, None) for p in P[1:-1]]
            b.box(x, x + t, y - t, y, -0.10, h, m, 'fbtu'); OW.pier(b, x + t / 2, y0 + 0.16, 0, 0.34, h + 0.10, cope, cope, cope); continue
        with b.at(x=x, y=far, rot=-90): OW.broken(b, 0, L, -0.10, hs, m, hole(L, 2 if L > 3 else 1, hs), seed=seed + 7 + i, **br); OW.coping(b, t + 0.05 if i == 0 else 0.05, L, -0.045, t + 0.045, hs, cope, seed=seed + 3 + i, length=0.9 if lean else 0.62)
        b.box(x, x + t, y0 + 0.16, y - t, -0.10, hs, m, 'lfbu')
        if i == 0: b.quad((x, y, hs), (x, y - t, hs), (x, y - t, h), (x, y, h), m)
        OW.pier(b, x + t / 2, y0 + 0.16, 0, 0.32, h + 0.08, m, cope, None)


def bed(b, x0, x1, out, y0, z, m, y1=-1.30, front=FRONT, ends=(True, True)):
    """What one sees from below at both ends of a row of kerb stones: their undersides beside the house, and the bed between them and its side walls."""
    with BB.own(b, 21):
        for x, s_, on in ((x0, -1, ends[0]), (x1, 1, ends[1])):
            if on: a, c = sorted((x, x + s_ * out)); b.quad((a, y1, z), (c, y1, z), (c, y0, z), (a, y0, z), m); b.face([(x, front, z - 0.08), (x, y1 + 0.02, z - 0.08), (x, y1 + 0.02, z + 0.05), (x, front, z + 0.05)], m, flip=s_ < 0)


def edge_strip(b, x0, x1, y0, y1, z, m, out=0.07, h=0.10):
    """Metal flashing around the open sides of a flat roof, flush with the riding surface."""
    y1 = REAR                                                                   # also under the parapets, where it is a stone band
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


def bulbs(b, p, q, n, k, sag=0.25, power=0.42, color=WARM, r=0.030, cable=True, every=1, sockets=False, lean=False):
    """String of light bulbs from p to q. Every bulb shines (one lamp per `every` bulbs)."""
    p, q = np.array(p, float), np.array(q, float); at = lambda t: p + (q - p) * t - np.array([0, 0, sag * 4 * t * (1 - t)]); g = r / 0.030
    if cable: b.tube([at(i / 9) for i in range(10)], 0.008, k.cable, 3)
    for i in range(n):
        c = at((i + 0.5) / n); globe(b, c, bulbglass('bulbglass'), 5 if lean else 7, g); b.lathe([(0.0135 * g, -0.052), (0.0135 * g, 0.008)], k.cable, 4 if lean else 5, *c); glows(b, c[0], c[1], c[2] - 0.08, 0.12, color)
        if i % every == every // 2: b.light(c[0], c[1], c[2] - 0.085, color, power * every, r)


def globe(b, c, m, n=7, g=1.0):
    """Round glass bulb below its socket at c. rnd: how far up on the glass (0 the lowest point … 1 the neck): the wire inside shines in the middle, the neck is dark amber (bulbglass)."""
    R = [(0.0, -0.124), (0.026, -0.112), (0.034, -0.086), (0.0125, -0.046)]; A = [2 * math.pi * i / n for i in range(n)]; sid = b._sid(); P = lambda j, i: (c[0] + g * R[j][0] * math.cos(A[i % n]), c[1] + g * R[j][0] * math.sin(A[i % n]), c[2] + g * R[j][1])
    for i in range(n):
        b.face((P(0, i), P(1, i + 1), P(1, i)), m, ((0.5, 0), (1, 1), (0, 1)), 0.1, smooth=sid)
        for j in (1, 2): b.face((P(j, i), P(j, i + 1), P(j + 1, i + 1), P(j + 1, i)), m, ((0, 0), (1, 0), (1, 1), (0, 1)), 0.1 + 0.3 * j, smooth=sid)


def bulbglass(name, core='#ffd9a0', rim='#ff9a3c', e=1.75):
    """Glass of a light bulb: bright in the middle where the wire is, warm towards the ends."""
    a, z = lin(core), lin(rim)

    def f(q):
        j = np.round((q.rnd - 0.1) / 0.3); v = q.uv[:, 1]; t = np.where(j < 0.5, 0.36 * v, np.where(j < 1.5, 0.36 + 0.30 * v, 0.66 + 0.34 * v)); k = np.exp(-((t - 0.46) / 0.24) ** 2); em = mix(z, a, k) * (0.16 + 0.84 * np.exp(-((t - 0.44) / 0.34) ** 2))[:, None] * e; return dict(c=np.repeat(a[None] * 0.05, q.n, 0), h=np.zeros(q.n, np.float32), paint=0.0, rough=0.2, emit=em)
    m = S.Mat(name, f, avg=a * 0.3, rough=0.2, spec=0.6); m.detail = 1.6; return m


def lantern(b, x, y, z, k, s=1.0, power=1.1, hang=0.0, soft=0.07):
    """Iron lantern with six panes; hang: length of its chain."""
    if hang: b.tube([(x, y, z + 0.36 * s), (x, y, z + 0.36 * s + hang)], 0.006, k.iron, 3)
    b.lathe([(0.055 * s, 0.05 * s), (0.092 * s, 0.22 * s)], k.glow, 6, x, y, z); b.lathe([(0, 0), (0.07 * s, 0), (0.075 * s, 0.05 * s), (0.05 * s, 0.05 * s)], k.iron, 6, x, y, z); b.lathe([(0.10 * s, 0.215 * s), (0.105 * s, 0.24 * s), (0.04 * s, 0.31 * s), (0.018 * s, 0.33 * s), (0, 0.37 * s)], k.iron, 6, x, y, z)
    for i in range(6): a = math.radians(60 * i); b.tube([(x + 0.060 * s * math.cos(a), y + 0.060 * s * math.sin(a), z + 0.05 * s), (x + 0.097 * s * math.cos(a), y + 0.097 * s * math.sin(a), z + 0.22 * s)], 0.006 * s, k.iron, 3)
    b.light(x, y, z + 0.14 * s, '#ffc583', power, soft * s); glows(b, x, y, z + 0.14 * s, round(0.35 * s, 2), '#ffc583')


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


LOOK = (-.62, -.60, .50)                                                         # plants on a roof: the rider comes from the left and passes in front of them, the camera behind and above


def tree_pot(b, x, y, z, k, s=1.0, kind='olive', pot=None):
    """Small tree in a big clay pot: olive (grey, loose), lemon (dark, with fruits), cypress (slim cone), bougainvillea (all but the cypress: leaf clusters of kit_pots)."""
    if kind != 'cypress': return KP.potted(b, x, y, z, {'boug': 'bougain'}.get(kind, kind), 'clay2', 1.62 * s, LOOK, **(dict(n=14) if kind == 'boug' else dict(n=13, fine=.80) if kind == 'olive' else dict(n=15, fine=.76)))
    jar(b, x, y, z, pot or k.terra, s * 0.95, 0); t = z + 0.38 * s; r = b.r
    if kind == 'cypress':
        for i in range(5): q = i / 4; crown(b, x, y, t + (0.22 + 0.34 * i) * s, (0.24 - 0.17 * q) * s, (0.24 - 0.17 * q) * s, 0.26 * s, k.ivy, int(26 - 12 * q), 0.085 * s)


TINS = ('#c33a2c', '#2f6e52', '#d9a441', '#2f5d8a', '#e8e2d2')


def tin(b, x, y, z, k, s=1.0, col=None, plant='flower'):
    """An empty olive oil tin used as a flower pot."""
    i = int(b.r.integers(len(TINS))) if col is None else col; m = S.metal(f'tin{i}', TINS[i], 0.45, i, gloss=0.5); w = 0.125 * s; b.bevbox(x - w, x + w, y - w, y + w, z, z + 0.33 * s, m, 0.012); b.box(x - w - 0.002, x + w + 0.002, y - w - 0.002, y + w + 0.002, z + 0.10 * s, z + 0.22 * s, S.flat('tinband', '#dcc188', 0.5) if i < 4 else S.flat('tinred', '#b23a2c', 0.5), 'btu'); H.foliage(b, x, y, z + 0.47 * s, 0.21 * s, k, int(20 * s), int(b.r.integers(4)) if plant == 'flower' else None)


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


def side_walls(b, w, k, holes=(), top=-0.10, m=None, y0=FRONT, cut=(-4.3, -8.6), left_top=None):
    """Left wall (seen often) with windows, right wall plain. holes in local axes: x from the back (0) to the street."""
    m = m or k.plain; d = REAR - y0; zs = [top, *cut, DOWN]
    for i in range(3):
        if left_top is None or zs[i + 1] < left_top:
            with b.at(x=0.0015 * i, y=REAR, rot=-90): b.wall(0, d, zs[i + 1], zs[i] if left_top is None else min(zs[i], left_top), 0, [h for h in holes if zs[i + 1] < h[2] < zs[i]], m, 0.16, k.trim)
        with b.at(x=w - 0.0015 * i, y=y0, rot=90): b.wall(0, d, zs[i + 1], zs[i], 0, [], m, 0.16, k.trim)


def _wash(im, top, low):
    d = LT.ImageDraw.Draw(im); w, h = im.size
    for i in range(h): d.line((0, i, w, i), fill=tuple(int(a + (c - a) * i / h) for a, c in zip(top, low)))
    return d


def rider_art(w=620, h=400):
    """Mural: a rider flies over the roofs in front of a full moon."""
    im = LT.canvas(w, h, '#1c4a63'); d = _wash(im, (24, 58, 92), (214, 120, 84)); r = np.random.default_rng(3); cx, cy = 330, 176
    for q, c in ((172, '#3b6f86'), (150, '#7fa3a0'), (130, '#f6e2b0')): d.ellipse((cx - q, cy - q, cx + q, cy + q), fill=c)
    [d.ellipse((x - 3, y - 3, x + 3, y + 3), fill='#f6ecd0') for x, y in zip(r.uniform(10, w - 10, 12), r.uniform(8, 170, 12)) if math.hypot(x - cx, y - cy) > 185]; x = 0
    while x < w:
        a, c = int(r.integers(44, 84)), int(r.integers(44, 104)); d.rectangle((x, h - c, x + a, h), fill='#14283d'); d.polygon([(x - 5, h - c), (x + a + 5, h - c), (x + a / 2, h - c - 26)], fill='#8c3f34'); [d.rectangle((x + 9 + 17 * i, h - c + 12 + 24 * j, x + 17 + 17 * i, h - c + 25 + 24 * j), fill='#ffcf7a') for i in range((a - 8) // 17) for j in range(max(0, (c - 8) // 24)) if r.random() < 0.6]; x += a + 2
    K = '#10202f'; A, C_ = (258, 226), (392, 176)
    for q in (A, C_): d.ellipse((q[0] - 45, q[1] - 45, q[0] + 45, q[1] + 45), outline=K, width=10); [d.line((q[0], q[1], q[0] + 40 * math.cos(t), q[1] + 40 * math.sin(t)), fill=K, width=2) for t in np.linspace(0, 6.28, 13)]; d.ellipse((q[0] - 6, q[1] - 6, q[0] + 6, q[1] + 6), fill=K)
    B_, S_, H_ = (306, 214), (292, 166), (362, 126); O = '#e0552c'
    for p, q, t in ((A, B_, 9), (A, S_, 7), (B_, S_, 9), (B_, H_, 11), (S_, H_, 9), (H_, C_, 11), (H_, (356, 112), 8), (S_, (288, 150), 7), ((344, 108), (372, 110), 7), ((276, 150), (304, 147), 8)): d.line((*p, *q), fill=O if t in (11,) else K, width=t)
    d.line([(270, 126), (322, 158), (300, 206), (316, 212)], fill=K, width=17, joint='curve'); d.polygon([(258, 122), (292, 138), (344, 92), (326, 62), (304, 66)], fill='#c8402c'); d.line([(330, 76), (352, 98), (364, 110)], fill='#c8402c', width=13, joint='curve'); d.ellipse((322, 26, 368, 70), fill=K); d.polygon([(340, 44), (386, 40), (384, 50), (350, 60)], fill=K); d.rectangle((345, 44, 366, 53), fill='#f2c23a')
    LT.write(im, 'ÇATIDAN İN!', (w / 2, h - 44), 84, '#fff0cc', 'BarlowCondensed-800i', stroke=4, stroke_color='#8f2f22', spacing=5, max_width=480); return im


def cat_art(w=420, h=560):
    """Mural: a giant cat with a ball of light, sitting between tulips."""
    im = LT.canvas(w, h, '#e0a63c'); d = _wash(im, (36, 92, 104), (232, 178, 92)); K, L = '#1d2430', '#f3ead6'
    d.ellipse((60, 40, 372, 352), fill='#f1c04e'); d.ellipse((86, 66, 346, 326), fill='#f6d780')
    for i, x in enumerate(range(18, w, 56)): z = 452 + 22 * (i % 2); d.line((x, h, x, z + 20), fill='#2f6a4a', width=7); d.polygon([(x, h - 6), (x + 22, z + 46), (x + 6, h)], fill='#3b7f57'); d.pieslice((x - 19, z - 26, x + 19, z + 26), 0, 180, fill='#c8402c'); d.polygon([(x - 19, z + 1), (x - 15, z - 24), (x - 6, z - 6), (x, z - 28), (x + 6, z - 6), (x + 15, z - 24), (x + 19, z + 1)], fill='#d9553a')
    d.ellipse((112, 260, 318, 520), fill=K); d.polygon([(150, 300), (170, 210), (262, 210), (282, 300)], fill=K); d.ellipse((128, 128, 304, 278), fill=K); d.polygon([(134, 190), (128, 84), (200, 142)], fill=K); d.polygon([(298, 190), (304, 84), (232, 142)], fill=K); d.polygon([(144, 160), (142, 108), (180, 140)], fill='#c9706a'); d.polygon([(288, 160), (290, 108), (252, 140)], fill='#c9706a')
    for x in (174, 258): d.ellipse((x - 21, 184, x + 21, 226), fill='#f4d44e'); d.ellipse((x - 6, 186, x + 6, 224), fill=K)
    d.polygon([(206, 232), (226, 232), (216, 244)], fill='#d9786c'); [d.line((216 + 14 * q, 244 + 3 * i, 216 + 92 * q, 232 + 16 * i), fill=L, width=3) for q in (-1, 1) for i in range(3)]; d.arc((196, 236, 216, 258), 0, 150, fill=L, width=3); d.arc((216, 236, 236, 258), 30, 180, fill=L, width=3); d.ellipse((168, 300, 264, 420), fill=L); d.arc((270, 330, 400, 520), 250, 110, fill=K, width=24); [d.ellipse((x - 26, 494, x + 26, 528), fill=K) for x in (172, 262)]; d.rectangle((160, 284, 272, 296), fill='#c8402c'); d.ellipse((206, 288, 228, 310), fill='#f1c04e'); return im


def painted_wall(b, x0, x1, z0, z1, name, im, k, lamps=2, y=0.0, age=0.6, power=2.6):
    """Mural painted on a wall (in the axes of the wall), with small lamps on arms above it."""
    m = S.printed(name, LT.art(im), age, 0.9); m.detail = 1.8; ornament(b, x0, x1, z0, z1, y - 0.004, m); arm_lamps(b, x0, x1, z1 + 0.10, y, k, lamps, power)


def arm_lamps(b, x0, x1, z, y, k, n=2, power=2.6):
    for i in range(n): x = x0 + (x1 - x0) * (i + 0.5) / n; b.tube([(x, y, z), (x, y - 0.42, z + 0.16), (x, y - 0.60, z + 0.06)], 0.024, k.iron, 5); b.lathe([(0.11, -0.09), (0.045, 0.03), (0, 0.05)], k.iron, 8, x, y - 0.60, z + 0.05); b.lathe([(0, 0.040), (0.040, 0.022), (0.107, -0.089)], S.flat('shade_in', '#ffe3b8', 0.5, dirt=0, emit=0.55), 8, x, y - 0.60, z + 0.05); b.lathe([(0, -0.10), (0.05, -0.06), (0, -0.02)], k.bulb, 6, x, y - 0.60, z + 0.04); [b.light(x + d, y - 0.68, z - 0.20, '#ffd9a4', power / 2, 0.17) for d in (-0.16, 0.16)]; glows(b, x, y - 0.60, z - 0.04, 0.24)


def wall_lantern(b, x, z, k, y=0.0, power=1.8): lantern(b, x, y - 0.46, z, k, 1.15, power, 0.10, 0.21); b.tube([(x, y, z + 0.30), (x, y - 0.25, z + 0.58), (x, y - 0.48, z + 0.52)], 0.016, k.iron, 4); b.tube([(x, y - 0.02, z + 0.12), (x, y - 0.14, z + 0.26), (x, y - 0.26, z + 0.56)], 0.010, k.iron, 4); b.box(x - 0.05, x + 0.05, y - 0.02, y, z + 0.16, z + 0.44, k.iron, 'b')


def left_wall(b): return b.at(y=REAR, rot=-90)


def on_roof(b):
    """From here to the end of the model everything stands on the roof, behind the lane of the rider."""
    b.M = b.M @ np.array([[1, 0, 0, 0], [0, 1, 0, SHIFT], [0, 0, 1, 0], [0, 0, 0, 1.0]])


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
    fine = not lean(b, x, y, z); x1, z1 = x + w, z + h; e = y + depth * 0.62; rn = float(b.r.random()); g = e + 0.035; zs = z1 - arch; ss = k.sash; p = arch_pts(x, x1, zs, arch, *(() if fine else (6,))) if arch else [(x, z1), (x1, z1)]
    b.face([(x, g, z), (x1, g, z)] + [(q[0], g, q[1]) for q in p[::-1]], k.glass, [(0, 0), (1, 0)] + [((q[0] - x) / w, (q[1] - z) / h) for q in p[::-1]], rn)
    zt = z1 - max(arch, 0) - (transom if not arch else 0.02); bar = lambda a, c, u, v, d=0.0, sk='b': b.box(a, c, e + d, g + 0.01, u, v, ss, sk)
    bar(x, x + 0.055, z, zs, 0, 'bltu'); bar(x1 - 0.055, x1, z, zs, 0, 'brtu'); m = (x + x1) / 2; bar(m - 0.045, m + 0.045, z, zt, -0.012, 'btu'); bar(x + 0.05, x1 - 0.05, zt, zt + 0.07, -0.02, 'blru')
    if not arch: bar(x + 0.05, x1 - 0.05, z1 - 0.05, z1, 0, 'bt'); bar(m - 0.018, m + 0.018, zt + 0.07, z1, 0.006, 'blrtu')
    else: [b.tube([(m, e + 0.02, zt + 0.05), (q[0], e + 0.02, q[1])], 0.014, ss, 4) for q in (p[len(p) // 4], p[len(p) // 2], p[len(p) * 3 // 4])]
    for a, c in ((x + 0.055, m - 0.045), (m + 0.045, x1 - 0.055)):
        if kick: bar(a, c, z, z + kick, 0.0, 'blr'); H.panel(b, a + 0.05, c - 0.05, z + 0.05, z + kick - 0.04, e, ss, 0.02, 0.010) if fine else None
        n = 3 if h - kick > 1.6 else 2
        for i in range(1, n): zz = z + kick + (zt - z - kick) * i / n; bar(a, c, zz - 0.014, zz + 0.014, 0.012, 'blrtu')
        for i in range(1, cols): xx = a + (c - a) * i / cols; bar(xx - 0.012, xx + 0.012, z + kick, zt, 0.012, 'blrtu')
    f = frame; o = 0.05; T = k.trim
    if f:
        for a, sd in ((x - f, 0), (x1, 1)): b.bevbox(a, a + f, y - o, y + 0.02, z, zs, T, 0.014, 'bu'); q = a + (f - 0.0535 if sd == 0 else -0.0015); b.box(q, q + 0.055, y - o - 0.018, y - o + 0.020, z, zs, T, 'btu') if fine else None
        if arch:
            a, c = p, arch_pts(x - f, x1 + f, zs, arch + f, *(() if fine else (6,)))
            for i in range(len(a) - 1): A0, A1, C0, C1 = a[i], a[i + 1], c[i], c[i + 1]; b.quad((A0[0], y - o, A0[1]), (A1[0], y - o, A1[1]), (C1[0], y - o, C1[1]), (C0[0], y - o, C0[1]), T); b.quad((C0[0], y - o, C0[1]), (C1[0], y - o, C1[1]), (C1[0], y + .02, C1[1]), (C0[0], y + .02, C0[1]), T); b.quad((A0[0], y + .02, A0[1]), (A1[0], y + .02, A1[1]), (A1[0], y - o, A1[1]), (A0[0], y - o, A0[1]), T)
        else: b.box(x - f - 0.03, x1 + f + 0.03, y - o, y + 0.02, z1, z1 + f, T, 'b')
        if key: kz = z1 - 0.03; b.prism([(m - 0.075, kz), (m + 0.075, kz), (m + 0.115, z1 + f + 0.05), (m - 0.115, z1 + f + 0.05)], y - o - 0.055, y, T, caps='near')
    t = z1 + f; a, c = x - f - 0.05, x1 + f + 0.05
    if hood in ('cornice', 'pediment', 'arc'):
        b.cornice(a, c, y, t + 0.04, [(0.05, 0), (0.07, 0.03), (0.08, 0.07), (0.17, 0.11), (0.18, 0.15), (0.0, 0.17)] if fine else [(0.05, 0), (0.08, 0.07), (0.18, 0.12), (0.0, 0.17)], T)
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
        c = L / n * 0.42; m = 4 if lean(b, p[0], p[1], z) else 6; sid = [(math.cos(2 * math.pi * j / m), math.sin(2 * math.pi * j / m)) for j in range(m + 1)]
        for i in range(n):
            s_ = L * (i + 0.5) / n
            for (c0, s0), (c1, s1) in zip(sid, sid[1:]): b.quad(P(s_ + c * c0 * 0.76, z + h - 0.092 + c * s0 * 0.76), P(s_ + c * c0, z + h - 0.092 + c * s0), P(s_ + c * c1, z + h - 0.092 + c * s1), P(s_ + c * c1 * 0.76, z + h - 0.092 + c * s1 * 0.76), k.iron)


def balcony(b, x0, x1, z, y, k, out=0.62, rail='iron', brackets=2, h=0.92, rich=True, bh=0.46):
    """Stone slab with a moulded edge on brackets (bh: how high these are). rail: 'iron' or 'stone' (balusters)."""
    f = y - out; T = k.trim; b.bevbox(x0, x1, f, y, z - 0.13, z, T, 0.02, 'b'); b.box(x0 + 0.05, x1 - 0.05, f + 0.05, y, z - 0.21, z - 0.13, T, 'bt')
    for i in range(brackets): console(b, x0 + 0.22 + (x1 - x0 - 0.44) * i / max(1, brackets - 1), y, z - 0.20, T, 0.17, bh, out * 0.80)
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
def flat_roof(b, w, k, floor, back=REAR - 0.2, kerb=True, cornice=True):
    """Walking surface, stone kerb (0.07 m) at the front edge, cornice with teeth below it, flush metal edges left and right."""
    b.quad((0, -1.30, 0), (w, -1.30, 0), (w, back, 0), (0, back, 0), floor, 0.5); edge_strip(b, 0, w, -1.30, 1.65, 0, k.zinc2)
    if kerb: slabs(b, -0.08, w + 0.08, FRONT - 0.24, -1.30, -0.045, 0.06, k.kerb, 1.15, 0.02)
    b.quad((0, FRONT + 0.004, -0.50), (w, FRONT + 0.004, -0.50), (w, FRONT + 0.004, 0.0), (0, FRONT + 0.004, 0.0), k.trim)
    if cornice: b.cornice(0, w, FRONT, -0.50, CORNICE, k.trim); dentils(b, 0.05, w - 0.05, FRONT - 0.05, -0.37, k.trim); BB.returns(b, 0, w, FRONT, -0.50, CORNICE, k.trim)
    if kerb: bed(b, 0, w, 0.08, FRONT - 0.24, -0.045, k.kerb)
    if kerb: kerb_lights(b, np.arange(0.55, w, 1.95), k)


def done(b, top, surf, lit=(0.72, 0.45)):
    """Riding line and the share of lit windows (top storey, below)."""
    dusk(b); b.extras.update(kind='roof', top=top, surf=surf); BB.under(b, DOWN, REAR, FRONT); same_rooms(b); return light_up(b, lambda x, y, z: 1.0 if y > 0 and z > 0 else lit[0] if z > -3.8 else lit[1])


@KP.swaying(0.5)
def vine(b, x0, x1, y0, y1, z, look, rows=3, grapes=8, hang=11):
    """Vine on a pergola: bare stems along the beams, small clusters of leaves at every angle over and under them, shoots with single leaves and bunches of round berries along the edges one sees."""
    r = b.r; look = KP.unit(look); m, st = KP.leaf('vine'), KP.leaf('vine_strand'); W, D = x1 - x0, y1 - y0; bark, berry = S.wood('vine_bark', '#5d4a38', 'u', 0, 0.8, 9), KB.heap('vine_berry', '#4d3158', '#7a4f74', 0.030, 14); n = round(W * D * 4.4); up = KP.UP
    for i in range(3): y = y0 + D * (i + 0.30) / 3; b.tube([(x0 + W * j / 5, y + r.normal(0, 0.07), z + 0.05 + r.uniform(-0.02, 0.04)) for j in range(6)], [0.030 - 0.004 * j for j in range(6)], bark, 5)
    for i in range(n): x = x0 + W * ((i * 0.618034 + 0.3) % 1); y = y0 + D * (i + 0.5) / n; KP.card(b, (x, y, z + 0.05 + 0.16 * r.random()), (*(look[:2] + r.normal(0, 0.9, 2)), r.normal(0, 0.3)), up * 0.75 + look * 0.65 + r.normal(0, 0.30, 3), m, r.uniform(0.66, 0.98), up * 0.8 + look * 0.5)
    c = round(W / 0.27)
    for i in range(c): x = x0 + W * (i + 0.5) / c; KP.card(b, (x + r.normal(0, 0.05), y0 + r.uniform(-0.12, 0.10), z + r.uniform(-0.14, 0.08)), (r.normal(0, 0.8), -0.15, -1), look + np.array((0, look[1], 0.25)) + r.normal(0, 0.35, 3), m, r.uniform(0.48, 0.74), look + up * 0.6)
    for i in range(7): KP.card(b, (x0 + r.uniform(-0.12, 0.05), y0 + D * (i + 0.5) / 7, z + r.uniform(-0.12, 0.08)), (-0.1, r.normal(0, 0.7), -1), np.array((-1, -0.35, 0.35)) + r.normal(0, 0.3, 3), m, r.uniform(0.50, 0.78), (-0.8, -0.3, 0.5))
    for i in range(6): KP.card(b, (x0 + W * (i + 0.5) / 6, y0 + D * r.uniform(0.15, 0.80), z - 0.08), r.normal(0, 1, 3), np.array((-0.45, -0.35, -1)) + r.normal(0, 0.2, 3), m, 0.95, (-0.3, -0.4, -0.7))
    for i in range(hang): x = x0 + W * (i + 0.5 + r.normal(0, 0.15)) / hang; l = r.uniform(0.25, 0.60); KP.shoot(b, [(x, y0 + 0.06, z + 0.06), (x + 0.02, y0 - 0.05, z + 0.03), (x + 0.03, y0 - 0.06, z - l * 0.5), (x + r.normal(0, 0.03), y0 - 0.05, z - l)], (-0.35, -0.9, 0.3), st, 0.92)
    for i in range(grapes): x = x0 + W * (i + 0.25 + 0.5 * r.random()) / grapes; y = y0 + r.uniform(-0.05, 0.45); b.blob(x, y, z - 0.20, 0.060, 0.060, 0.115, berry, i, 0.22, 7, 5)


KP.arbour = vine                                                                     # (also over the terraces that house_plants.py plants)


def roof_terrace_7():
    """Town house with a two-storey bay; on its roof a pergola with vines, a tea table, pots and the lit stair house."""
    b = B('roof_terrace_7', 71); b.lean = lambda z: z < -3.7; k = RK(71, '#f1ebdf', '#f7f2e6', age=0.45, wood='#2f5a52'); w = 7.0; zs = (-0.50, -3.45, -6.50, -9.55, DOWN); hs = [[], [], [], []]; F = FRONT
    flat_roof(b, w, k, OW.underfloor('r71_floor', '#ab745c', 71)); boxes = new_boxes(); boxes.__enter__(); BB.cumba(b, 2.15, 4.85, zs[2] - 0.25, zs[0] - 0.42, k, 0.62, 2, 3, y=F, flowers=True)
    for i in range(3):
        for x in (0.66, 5.39): hs[i].append(H.sash_window(b, x, zs[i + 1] + 0.84, 0.95, 1.62, F, k, hood=('cornice', 'pediment', 'cornice')[i], shutters=k.door, open_=0.5 if i == 1 and x < 1 else 0.0, flowers=i == 0))
        b.cornice(0, w, F, zs[i + 1] - 0.10, [(0, 0), (0.05, 0.03), (0.06, 0.10), (0.02, 0.14), (0, 0.16)], k.trim)
    hs[3] += [H.door(b, 5.2, DOWN + 0.15, 1.15, 2.6, F, k, arch=0.42, lamp=False), H.sash_window(b, 0.75, DOWN + 1.0, 0.95, 1.6, F, k, hood='none', grille=True), H.sash_window(b, 2.45, DOWN + 1.0, 0.95, 1.6, F, k, hood='none', grille=True)]
    for i in range(4): floor_wall(b, 0, w, zs[i + 1], zs[i], hs[i], k.wall, k.trim, i)
    for x in (0.0, w - 0.30): b.box(x, x + 0.30, F - 0.035, F, zs[3], zs[0], k.stone, 'btu')
    b.box(-0.02, w + 0.02, F - 0.05, F, DOWN, DOWN + 0.62, k.stone, 'b'); street_lamp(b, 4.55, F, -9.0, k)
    with left_wall(b): sh = [H.sash_window(b, 4.55, -2.6, 0.85, 1.55, 0, k, hood='cornice', frame=0.10, flowers=True), H.sash_window(b, 1.75, -2.6, 0.85, 1.55, 0, k, hood='cornice', frame=0.10, flowers=True), H.sash_window(b, 4.7, -7.6, 0.8, 1.5, 0, k, hood='none', frame=0.08)]; ac_box(b, 3.1, 0, -3.0, k); b.tube([(5.9, -0.07, -0.45), (5.9, -0.07, DOWN)], 0.05, k.zinc, 6); H.cables(b, 0, 6.4, 0, -3.7, k, 2, 3); wall_lantern(b, 3.55, -1.35, k); KP.climber(b, [(0.75, -0.15), (0.95, -1.4), (0.60, -2.9), (0.9, -4.6), (0.6, -6.6)], 0, KP.leaf('ivy'), 0.62, 1.35, 0.42); KP.climber(b, [(6.45, -4.6), (6.5, -6.2), (6.3, -8.4), (6.5, -12.9)], 0, KP.leaf('ivy'), 0.50, 1.45, 0.60)
    boxes.__exit__(); side_walls(b, w, k, sh)
    on_roof(b)
    # on the roof
    parapet(b, 0, w, k, seed=71, lean=True); pergola(b, 0.75, 3.95, 2.05, 4.25, 0, k, 2.30, 2, 7, vine=False); vine(b, 0.55, 4.15, 1.75, 4.25, 2.50, LOOK); bulbs(b, (0.55, 1.98, 2.36), (2.35, 1.98, 2.36), 6, k, 0.16, lean=True); bulbs(b, (2.35, 1.98, 2.36), (4.15, 1.98, 2.36), 6, k, 0.16, lean=True); lantern(b, 2.35, 3.0, 1.62, k, 1.25, 1.5, 0.35)
    table(b, 2.30, 2.75, 0, k, 0.42, top=k.trim); chair(b, 1.45, 2.65, 0, 8, k.door, k.woodh); chair(b, 3.15, 2.85, 0, 188, k.door, k.woodh); bench(b, 1.0, 3.7, 4.74, 0, k)
    b.lathe([(0, 0), (0.05, 0), (0.085, 0.05), (0.075, 0.12), (0.045, 0.15), (0.03, 0.20), (0, 0.22)], S.flat('teapot', '#b9bec2', 0.3, spec=0.9), 8, 2.22, 2.80, 0.74)
    for dx, dy in ((0.18, -0.14), (-0.16, -0.20)): b.lathe([(0.0, 0), (0.05, 0.004), (0.022, 0.012), (0.018, 0.05), (0.028, 0.09), (0, 0.085)], S.flat('tea', '#b4501e', 0.2), 6, 2.30 + dx, 2.75 + dy, 0.745)
    x0, x1, y0, h = 4.75, 6.72, 3.05, 2.25                                     # stair house with an open door
    gl = night_glass('r71_stair', 1.0, 4, k.eye, sill=0.0, h=2.0, w=0.9, power=1.0, shop=True); b.wall(x0, x1, 0, h, y0, [(5.05, 5.93, 0.02, 2.0, 0)], k.para, 0.16, k.trim); b.quad((5.05, y0 + 0.16, 0.02), (5.93, y0 + 0.16, 0.02), (5.93, y0 + 0.16, 2.0), (5.05, y0 + 0.16, 2.0), gl, 0.31); b.light(5.5, y0 - 0.12, 1.45, '#ffc886', 0.8, 0.3)
    with b.at(x=5.93, y=y0 + 0.02, rot=-38): b.box(0, 0.86, -0.02, 0.025, 0.03, 1.98, k.door); H.panel(b, 0.12, 0.74, 0.18, 0.90, -0.02, k.door); H.panel(b, 0.12, 0.74, 1.02, 1.82, -0.02, k.door)
    with b.at(x=x0, y=BACK - 0.1, rot=-90): b.wall(0, BACK - 0.1 - y0, 0, h, 0, [], k.para)
    with BB.own(b, 22):
        with b.at(x=x1, y=y0, rot=90): b.wall(0, BACK - 0.1 - y0, 0, h, 0, [], k.para)
        b.quad((x1, BACK - 0.1, 0), (x0, BACK - 0.1, 0), (x0, BACK - 0.1, h), (x1, BACK - 0.1, h), k.para); b.face([(x1 + 0.18, BACK, h + 0.52), (x1 + 0.18, BACK, h - 0.12), (x1 + 0.18, y0 - 0.32, h - 0.12), (x1 + 0.18, y0 - 0.32, h - 0.02)][::-1], k.trim); b.quad((x0 - 0.18, BACK, h - 0.12), (x1 + 0.18, BACK, h - 0.12), (x1 + 0.18, y0 - 0.32, h - 0.12), (x0 - 0.18, y0 - 0.32, h - 0.12), k.soffit)
    b.box(5.0, 5.05, y0 - 0.03, y0 + 0.02, 0, 2.05, k.trim, 'b'); b.box(5.93, 5.98, y0 - 0.03, y0 + 0.02, 0, 2.05, k.trim, 'b'); b.box(5.0, 5.98, y0 - 0.03, y0 + 0.02, 2.0, 2.06, k.trim, 'b')
    rise = 0.52; tl = clay('r71_roof', lambda q: (q.x, q.y * 1.03), seed=71); b.quad((x0 - 0.18, y0 - 0.32, h - 0.02), (x1 + 0.18, y0 - 0.32, h - 0.02), (x1 + 0.18, BACK, h + rise), (x0 - 0.18, BACK, h + rise), tl); H.eave_tiles(b, x0 - 0.18, x1 + 0.18, y0 - 0.34, h - 0.03, k, slope=14); b.box(x0 - 0.18, x1 + 0.18, y0 - 0.30, y0, h - 0.12, h - 0.03, k.woodh, 'b'); b.face([(x0 - 0.18, BACK, h + rise), (x0 - 0.18, BACK, h - 0.12), (x0 - 0.18, y0 - 0.32, h - 0.12), (x0 - 0.18, y0 - 0.32, h - 0.02)], k.trim)
    sat_dish(b, 6.35, 3.9, h + 0.28, k, 0.42, -28); b.tube([(5.1, 4.6, h + 0.3), (5.1, 4.6, h + 1.75)], 0.018, k.zinc, 5)
    for i, z in enumerate((1.05, 1.25, 1.45, 1.65)): b.tube([(5.1 - 0.42 + i * 0.06, 4.6, h + z), (5.1 + 0.42 - i * 0.06, 4.6, h + z)], 0.009, k.zinc, 3)
    tree_pot(b, 4.42, 1.62, 0, k, 0.95, 'lemon'); tree_pot(b, 6.42, 1.75, 0, k, 1.0, 'olive'); KP.potted(b, 6.00, 1.50, 0, 'geranium', 'tin:red', 1.0, LOOK); KP.potted(b, 6.30, 1.44, 0, 'basil', 'tin:gold', 0.86, LOOK); KP.potted(b, 4.80, 2.35, 0, 'hydrangea', 'bucket:white', 1.12, LOOK); KP.potted(b, 0.58, 1.72, 0, 'oleander', 'glazed:turquoise', 1.40, LOOK); KP.potted(b, 0.48, 2.22, 0, 'geranium', 'tin:green', 0.95, LOOK, col='pink')
    bulbs(b, (4.15, 1.98, 2.36), (4.95, 2.72, 2.20), 3, k, 0.10); return done(b, [[0, 0], [w, 0]], 'tile')


def cat(b, x, y, z, m, rot=0, s=1.0, pose='sit', ear=None):
    """A street cat, looking along +x. pose: sit or lie."""
    eye = S.flat('cat_eye', '#1d1712', 0.4, dirt=0); L = 0.034
    with b.at(x=x, y=y, z=z, rot=rot, scale=s):
        if pose == 'sit':
            b.tube([(-0.115, 0, 0.030), (-0.095, 0, 0.085), (-0.050, 0, 0.165), (0.000, 0, 0.235), (0.038, 0, 0.290), (0.066, 0, 0.330)], [0.050, 0.098, 0.102, 0.084, 0.066, 0.052], m, 9, caps=True); hx, hz = 0.092, 0.368
            for q in (-1, 1): b.blob(-0.030, 0.062 * q, 0.062, 0.092, 0.046, 0.068, m, 3, 0.03, 7, 4); b.tube([(0.030, 0.034 * q, 0.200), (0.066, 0.036 * q, 0.100), (0.072, 0.036 * q, 0.015)], [0.040, 0.026, 0.021], m, 6); b.blob(0.088, 0.036 * q, 0.014, 0.034, 0.021, 0.016, m, 4, 0, 6, 3)
            b.tube([(-0.130, 0.02, 0.028), (-0.170, 0.075, 0.024), (-0.130, 0.140, 0.022), (-0.030, 0.155, 0.020), (0.050, 0.130, 0.020)], [0.024, 0.023, 0.021, 0.019, 0.011], m, 6, caps=True)
        else:
            b.tube([(-0.205, 0, 0.045), (-0.185, 0, 0.070), (-0.110, 0, 0.088), (0.000, 0, 0.088), (0.090, 0, 0.092), (0.150, 0, 0.115), (0.190, 0, 0.140)], [0.040, 0.076, 0.094, 0.090, 0.080, 0.062, 0.048], m, 9, caps=True); hx, hz = 0.212, 0.172
            for q in (-1, 1): b.blob(-0.115, 0.066 * q, 0.056, 0.082, 0.040, 0.056, m, 3, 0.03, 7, 4); b.tube([(0.080, 0.050 * q, 0.030), (0.200, 0.046 * q, 0.022), (0.245, 0.042 * q, 0.018)], [0.026, 0.022, 0.017], m, 5, caps=True)
            b.tube([(-0.215, 0.0, 0.040), (-0.265, -0.060, 0.026), (-0.205, -0.135, 0.022), (-0.080, -0.150, 0.020), (0.000, -0.130, 0.020)], [0.024, 0.023, 0.021, 0.018, 0.010], m, 6, caps=True)
        b.blob(hx, 0, hz, 0.058, 0.060, 0.053, m, 5, 0.0, 9, 6); b.blob(hx + 0.044, 0, hz - 0.018, 0.026, 0.030, 0.021, m, 6, 0.0, 7, 4)
        for q in (-1, 1):
            E = np.array([(hx + 0.006, 0.014 * q, hz + 0.044), (hx - 0.004, 0.058 * q, hz + 0.022), (hx - 0.012, 0.050 * q, hz + 0.098)]); c = E.mean(0) + np.array([-0.030, 0, -0.006])
            for t in (E, np.array([E[0], E[2], c]), np.array([E[1], E[2], c])): b.face(t, ear or m, flip=np.dot(np.cross(t[1] - t[0], t[2] - t[0]), t.mean(0) - (E.mean(0) + c) / 2) < 0)
            b.face([(hx + 0.0555, 0.030 * q, hz + 0.014), (hx + 0.0560, 0.014 * q, hz + 0.008), (hx + 0.0545, 0.024 * q, hz + 0.020)], eye, flip=q > 0)


def big_chimney(b, x, y, z, w, d, h, k, pots=3, m=None, cap='pots'):
    """Masonry chimney stack with a moulded head."""
    m = m or k.para; b.box(x - w / 2, x + w / 2, y - d / 2, y + d / 2, z, z + h, m, 'bu'); b.box(x - w / 2 - 0.03, x + w / 2 + 0.03, y - d / 2 - 0.03, y + d / 2, z, z + 0.14, m, 'bu'); [b.bevbox(x - w / 2 - o, x + w / 2 + o, y - d / 2 - o, y + d / 2 + 0.02, z + h - q0, z + h - q1, k.cope, 0.012, '') for o, q0, q1 in ((0.045, 0.25, 0.16), (0.095, 0.15, 0.015))]; b.quad((x - w / 2, y - d / 2, z + h), (x + w / 2, y - d / 2, z + h), (x + w / 2, y + d / 2, z + h), (x - w / 2, y + d / 2, z + h), k.cope)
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


def pole(b, x, y, z, h, k, r=0.028, lean=False): b.tube([(x, y, z), (x, y, z + h)], r, k.iron, 5 if lean else 6); b.lathe([(0.09, 0), (0.085, 0.02), (0.03, 0.08)] if lean else [(0.09, 0), (0.09, 0.02), (0.04, 0.05), (0.03, 0.10)], k.iron, 7 if lean else 8, x, y, z); b.lathe([(0, 0), (0.050, 0.035), (0, 0.085)] if lean else [(0, 0), (0.045, 0.02), (0.045, 0.05), (0, 0.085)], k.iron, 5 if lean else 6, x, y, z + h - 0.02)


def table_set(b, x, y, k, cloth, rots=(15, 175), dist=0.72, seat=None, candle=True, m=None):
    """Restaurant table with a cloth, chairs, plates and a wind light."""
    table(b, x, y, 0, k, 0.42, cloth=cloth)
    for a in rots: q = math.radians(a); chair(b, x + dist * math.cos(q), y + dist * math.sin(q), 0, a + 180, m or k.door, seat or k.woodh)
    for a in rots: q = math.radians(a); b.lathe([(0.07, 0.0), (0.105, 0.014), (0.06, 0.010), (0, 0.010)], k.white, 8, x + 0.25 * math.cos(q), y + 0.25 * math.sin(q), 0.748)
    if candle: b.lathe([(0.032, 0.0), (0.045, 0.05), (0.036, 0.15)], k.glow, 6, x, y, 0.75); b.light(x, y, 0.93, '#ffbe78', 0.55, 0.05); glows(b, x, y, 0.84, 0.16, '#ffbe78')


def trellis(b, x0, x1, y, z, h, k, m, flowers=150, clusters=None):
    """Wooden lattice with climbing flowers."""
    n = max(2, round((x1 - x0) / 1.4))
    for i in range(n + 1): x = x0 + (x1 - x0) * i / n; b.box(x - 0.035, x + 0.035, y - 0.03, y + 0.03, z, z + h, k.wood, 'bu')
    for zz in (z + 0.12, z + h * 0.5, z + h - 0.06): b.box(x0, x1, y - 0.045, y - 0.015, zz, zz + 0.05, k.woodh, 'blr')
    for i in range(int((x1 - x0) / 0.32)): x = x0 + 0.16 + i * 0.32; b.box(x - 0.014, x + 0.014, y - 0.03, y - 0.012, z + 0.1, z + h, k.wood, 'btulr')
    if clusters: KP.hedge(b, x0, x1, y, z, h, KP.leaf(clusters), LOOK); return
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
    T = k.trim; b.cornice(x0, x1, y, z - 0.30, [(0.0, -0.02), (0.06, 0.0), (0.08, 0.05), (out * 0.78, 0.08), (out * 0.80, 0.14), (out, 0.20), (out, 0.28), (0, 0.30)], T); BB.returns(b, x0, x1, y, z - 0.30, [(0.0, -0.02), (0.06, 0.0), (0.08, 0.05), (out * 0.78, 0.08), (out * 0.80, 0.14), (out, 0.20), (out, 0.28), (0, 0.30)], T); b.cornice(x0, x1, y, z - h - 0.06, [(0, 0), (0.05, 0.02), (0.05, 0.06), (0, 0.08)], T); n = max(2, round((x1 - x0) / step_))
    for i in range(n + 1): x = x0 + 0.10 + (x1 - x0 - 0.20) * i / n; console(b, x, y, z - 0.24, T, 0.15, h - 0.24, out * 0.66)
    if frieze:
        for i in range(n): a = x0 + 0.10 + (x1 - x0 - 0.20) * i / n + 0.12; c = x0 + 0.10 + (x1 - x0 - 0.20) * (i + 1) / n - 0.12; ornament(b, a, c, z - h + 0.03, z - 0.33, y - 0.004, frieze)


def roof_terrace_11():
    """Limestone apartment house; on top a small restaurant: lamps zigzag over the tables, bar hut, bougainvillea, one cat."""
    b = B('roof_terrace_11', 112); b.lean = lambda z: z < -3.7; k = SK(112, '#eee5d3'); w = 11.0; F = FRONT; zs = (-0.70, -3.92, -7.00, -9.75, DOWN); hs = [[], [], [], []]; ax = (1.45, 3.48, 5.50, 7.52, 9.55); hexa = OW.underfloor('r112_floor', '#ad7a63', 112)
    b.quad((0, -1.30, 0), (w, -1.30, 0), (w, REAR - 0.2, 0), (0, REAR - 0.2, 0), hexa, 0.5); edge_strip(b, 0, w, -1.30, 1.65, 0, k.zinc2); slabs(b, -0.40, w + 0.40, FRONT - 0.42, -1.30, -0.035, 0.06, k.kerb, 1.1, 0.02); bed(b, 0, w, 0.40, FRONT - 0.42, -0.035, k.kerb); main_cornice(b, 0, w, F, -0.035, k, 0.66, 0.34, 1.08, k.cart); b.quad((0, F + 0.004, -0.72), (w, F + 0.004, -0.72), (w, F + 0.004, 0), (0, F + 0.004, 0), k.trim)
    for i, x in enumerate(ax): hs[0].append(french(b, x - 0.50, zs[1] + 0.12, 1.0, 2.18, F, k, arch=0.0, hood='arc' if i == 2 else 'cornice', consoles=i == 2))
    balcony(b, ax[1] - 0.85, ax[3] + 0.85, zs[1] + 0.12, F, k, 0.62, 'iron', 4); [balcony(b, x - 0.78, x + 0.78, zs[1] + 0.12, F, k, 0.46, 'iron', 2) for x in (ax[0], ax[4])]
    for x in ((ax[0] + ax[1]) / 2, (ax[1] + ax[2]) / 2, (ax[2] + ax[3]) / 2, (ax[3] + ax[4]) / 2): ornament(b, x - 0.42, x + 0.42, zs[1] + 1.62, zs[1] + 2.02, F - 0.004, k.swag)
    for i, x in enumerate(ax): hs[1].append(french(b, x - 0.50, zs[2] + 0.60, 1.0, 1.85, F, k, hood='pediment' if i % 2 == 0 else 'cornice', kick=0, consoles=False, sill=True))
    for x in ax: hs[2].append(french(b, x - 0.48, zs[3] + 0.55, 0.96, 1.62, F, k, arch=0.18, hood='none', kick=0, sill=True, transom=0.1))
    for i in range(1, 4): b.cornice(0, w, F, zs[i] - 0.12, [(0, 0), (0.05, 0.03), (0.07, 0.10), (0.03, 0.15), (0, 0.17)], k.trim)
    arches = [(0.7, 3.3), (4.2, 6.8), (7.7, 10.3)]
    for i, (a, c) in enumerate(arches): hs[3].append((a, c, DOWN + 0.05, DOWN + 2.75, 0.55)); gl = night_glass('r112_shop', 1.0, 9, k.eye, w=c - a, h=2.7, sill=0.1, shop=True, power=1.7); b.face([(q[0], F + 0.30, q[1]) for q in [(a, DOWN + 0.05), (c, DOWN + 0.05)] + arch_pts(a, c, DOWN + 2.2, 0.55)[::-1]], gl, [((q[0] - a) / (c - a), (q[1] - DOWN) / 2.7) for q in [(a, DOWN + 0.05), (c, DOWN + 0.05)] + arch_pts(a, c, DOWN + 2.2, 0.55)[::-1]], 0.21 + 0.3 * i); b.box(a, c, F + 0.22, F + 0.30, DOWN, DOWN + 0.5, k.door, 'b'); [b.box(a + (c - a) * j / 3 - 0.03, a + (c - a) * j / 3 + 0.03, F + 0.22, F + 0.30, DOWN + 0.5, DOWN + 2.5, k.door, 'btu') for j in (1, 2)]
    for i in range(4): floor_wall(b, 0, w, zs[i + 1], zs[i], hs[i], k.rust if i == 3 else k.wall, k.trim, i, 0.24)
    for x in (0.0, w - 0.46): pilaster(b, x, x + 0.46, zs[1] + 0.05, zs[0] - 0.05, F, k); b.box(x, x + 0.46, F - 0.05, F, zs[3], zs[1] - 0.12, k.rust, 'btu')
    street_lamp(b, 3.75, F, -9.4, k, 4.5)
    with left_wall(b): sh = [H.sash_window(b, 4.5, -6.9, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 1.8, -6.9, 0.85, 1.6, 0, k, hood='cornice', frame=0.10)]; ac_box(b, 3.0, 0, -7.2, k); painted_wall(b, 0.75, 5.75, -4.25, -1.02, 'r112_mural', rider_art(), k, 3, age=0.35); b.tube([(6.0, -0.07, -0.7), (6.0, -0.07, DOWN)], 0.05, k.zinc, 6)
    side_walls(b, w, k, sh, top=-0.10, cut=(-4.9, -8.6))
    on_roof(b)
    # on the roof
    parapet(b, 0, w, k, 0.80, seed=112, style='stone', lean=True); red = S.cloth('check_red', '#b8392f', '#f3ead8', 'check', 9); paint = S.paintwood('r112_blue', '#3f6d7d', 'v', 0, 0.35, 3, tint=0.0); straw = S.wood('straw', '#c9a565', 'u', 0.02, 0.2, 5)
    F0, B0 = [(0.45, 1.16), (5.45, 1.16), (10.55, 1.16)], [(2.95, 4.62), (7.75, 4.62)]
    for x, y in F0: pole(b, x, y, 0, 2.75, k, lean=True)
    for x, y in B0: pole(b, x, y, 0, 2.95, k, lean=True)
    z4 = [(F0[0], 2.72), (B0[0], 2.92), (F0[1], 2.72), (B0[1], 2.92), (F0[2], 2.72)]
    for (p, a), (q, c) in zip(z4, z4[1:]): bulbs(b, (*p, a), (*q, c), 7, k, 0.34, 0.50, lean=True)
    kerb_lights(b, np.arange(0.6, w, 1.96), k, y=-1.24 - SHIFT); table_set(b, 2.35, 2.35, k, red, (20, 190), seat=straw, m=paint); table_set(b, 4.70, 3.25, k, red, (-25, 165, 80), seat=straw, m=paint); table_set(b, 6.75, 2.20, k, red, (8, 172), seat=straw, m=paint)
    trellis(b, 1.75, 7.55, BACK - 0.34, 0, 1.95, k, k.boug, clusters='bougain'); big_chimney(b, 0.95, 4.30, 0, 1.05, 0.75, 2.05, k, 3)
    x0, x1, y0, h = 8.05, 10.65, 3.45, 2.35; wd = S.paintwood('r112_hut', '#355a62', 'v', 0.13, 0.4, 6, tint=0.0)                              # bar hut
    b.wall(x0, x1, 0, h, y0, [(x0 + 0.18, x1 - 0.18, 1.02, 2.02, 0)], wd, 0.10, k.trim); bar = S.printed('r112_bar', shelf_picture(), 0.0, 0.5, emit=0.85); bar.glow = lin('#ffcf8a') * 0.30; ornament(b, x0 + 0.18, x1 - 0.18, 1.02, 2.02, y0 + 0.75, bar); b.bevbox(x0 + 0.08, x1 - 0.08, y0 - 0.22, y0 + 0.12, 0.96, 1.03, k.woodh, 0.012); b.quad((x0 + 0.18, y0 + 0.10, 1.025), (x1 - 0.18, y0 + 0.10, 1.025), (x1 - 0.18, y0 + 0.75, 1.025), (x0 + 0.18, y0 + 0.75, 1.025), k.woodh)
    for x, fl in ((x0 + 0.18, False), (x1 - 0.18, True)): b.face([(x, y0 + 0.1, 1.02), (x, y0 + 0.75, 1.02), (x, y0 + 0.75, 2.02), (x, y0 + 0.1, 2.02)], wd, flip=fl)
    with b.at(x=x0, y=BACK - 0.1, rot=-90): b.wall(0, BACK - 0.1 - y0, 0, h, 0, [], wd)
    with BB.own(b, 23):
        with b.at(x=x1, y=y0, rot=90): b.wall(0, BACK - 0.1 - y0, 0, h, 0, [], wd)
        b.quad((x1, BACK - 0.1, 0), (x0, BACK - 0.1, 0), (x0, BACK - 0.1, h), (x1, BACK - 0.1, h), wd); b.quad((x0 + 0.18, y0 + 0.75, 2.02), (x1 - 0.18, y0 + 0.75, 2.02), (x1 - 0.18, y0 + 0.10, 2.02), (x0 + 0.18, y0 + 0.10, 2.02), k.woodh); b.quad((x0 - 0.10, BACK - 0.05, h), (x1 + 0.10, BACK - 0.05, h), (x1 + 0.10, y0 - 0.12, h), (x0 - 0.10, y0 - 0.12, h), k.zinc2)
        with b.at(x=8.35, y=1.95, rot=12):
            with b.at(rx=-12): b.quad((0.30, 0.02, 0.04), (-0.30, 0.02, 0.04), (-0.30, 0.02, 0.98), (0.30, 0.02, 0.98), k.woodh)
            with b.at(y=0.36, rx=12): b.quad((-0.30, -0.02, 0.04), (0.30, -0.02, 0.04), (0.30, -0.02, 0.98), (-0.30, -0.02, 0.98), k.woodh)
    BB.awn(b, x0 - 0.05, x1 + 0.05, y0 - 0.01, 2.16, S.cloth('aw_red', '#b5402f', '#f2e8d4', 'stripe', 9), k, out=0.95, drop=0.36, valance=0.16); b.box(x0 - 0.10, x1 + 0.10, y0 - 0.12, BACK - 0.05, h, h + 0.07, k.zinc2, 'bu'); sg = sign('r112_sign', 'KEDİLİ TERAS', 512, 84, '#23383d', '#f3dfae', spacing=6, border='#c99d4f', emit=0.35); b.box(x0 + 0.15, x1 - 0.15, y0 - 0.10, y0 - 0.02, h + 0.08, h + 0.50, k.iron, 'b'); ornament(b, x0 + 0.17, x1 - 0.17, h + 0.10, h + 0.48, y0 - 0.102, sg)
    for x in (x0 + 0.7, x1 - 0.7): b.light(x, y0 + 0.35, 1.92, '#ffcb86', 0.8, 0.05); b.tube([(x, y0 - 0.10, h + 0.50), (x, y0 - 0.36, h + 0.66), (x, y0 - 0.44, h + 0.56)], 0.012, k.iron, 4); b.lathe([(0.075, -0.06), (0.03, 0.03), (0, 0.04)], k.iron, 7, x, y0 - 0.44, h + 0.56); b.light(x, y0 - 0.42, h + 0.46, '#ffd296', 0.55, 0.05); glows(b, x, y0 - 0.44, h + 0.48, 0.18)
    im = LT.canvas(150, 220, '#23282a'); LT.write(im, 'MENÜ', (75, 30), 40, '#f3ead6', spacing=2)
    for i, t in enumerate(('MEZELER', 'LEVREK', 'KÖFTE', 'ÇAY', 'KAHVE')): LT.write(im, t, (75, 76 + 30 * i), 25, ('#e9dcc0', '#e2b36a', '#e9dcc0', '#9fc3b0', '#e9dcc0')[i], 'BarlowCondensed-600')
    menu = S.printed('r112_menu', LT.art(im), 0.2, 0.8); menu.detail = 1.8
    with b.at(x=8.35, y=1.95, rot=12):
        with b.at(rx=-12): b.box(-0.30, 0.30, -0.02, 0.02, 0.04, 0.98, k.woodh, 'b'); ornament(b, -0.265, 0.265, 0.10, 0.93, -0.021, menu)
        with b.at(y=0.36, rx=12): b.box(-0.30, 0.30, -0.02, 0.02, 0.04, 0.98, k.woodh, 'f')
    tree_pot(b, 0.85, 1.75, 0, k, 1.12, 'olive'); tree_pot(b, 10.35, 1.85, 0, k, 1.05, 'lemon'); KP.potted(b, 9.86, 1.46, 0, 'geranium', 'tin:gold', 1.0, LOOK); KP.potted(b, 1.46, 1.50, 0, 'hydrangea', 'bucket:blue', 1.05, LOOK, col='hyd_pink'); jar(b, 7.55, 4.30, 0, k.terra, 1.0, 1); cat(b, 8.95, 1.45, 0, S.flat('cat_orange', '#c98445', 0.9, vary=0.25, dirt=0), 200, 1.15); return done(b, [[0, 0], [w, 0]], 'tile')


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
    b.quad((a - o, y - f, ze), (x, y - f, z + h + rise), (x, back, z + h + rise), (a - o, back, ze), tiles); b.quad((x, y - f, z + h + rise), (c + o, y - f, ze), (c + o, back, ze), (x, back, z + h + rise), tiles); stepped(b, [(a - o, ze), (x, z + h + rise), (c + o, ze)], y - f, y, k.trim, 0.006, 0.10); b.tube([(x, y - f - 0.01, z + h + rise - 0.02), (x, back, z + h + rise - 0.02)], 0.065, k.ridge, 6)
    b.light(x, y - 0.25, w0 + 0.45, '#ffc986', 0.35, 0.25)


class _with:
    """A kit with another window glass."""
    def __init__(s, k, glass): s.__dict__.update(k.__dict__); s.glass = glass


def sat_dish(b, x, y, z, k, r=0.42, az=-35, tilt=24, m=None):
    """Satellite dish with a real bowl, a rim, the arm with the receiver and a bent wall tube. (x, y, z): foot; az: 0 = towards the camera."""
    m = m or k.dish_; d = 0.17 * r / 0.42; Z = z + r * 1.05
    b.tube([(x, y + 0.10, z), (x, y + 0.10, Z - 0.02)], 0.022, k.zinc, 5); b.lathe([(0.07, 0), (0.07, 0.015), (0.03, 0.03)], k.zinc, 6, x, y + 0.10, z)
    with b.at(x=x, y=y + 0.10, z=Z, rot=az):
        with b.at(y=-0.05, rx=-tilt):
            with b.at(rx=90): b.lathe([(r, d), (r * 0.80, d * 0.60), (r * 0.52, d * 0.24), (r * 0.24, d * 0.05), (0, 0)], m, 16); b.lathe([(0, -0.014), (r * 0.24, d * 0.05 - 0.014), (r * 0.52, d * 0.24 - 0.014), (r * 0.80, d * 0.60 - 0.014), (r * 1.012, d - 0.012), (r * 1.012, d + 0.004), (r, d)], m, 16)
            f = r * 0.98; b.tube([(0, -0.01, -r * 0.93), (0, -f * 0.62, -r * 0.62), (0, -f, -r * 0.10)], 0.012, k.zinc, 4); b.box(-0.035, 0.035, -f - 0.05, -f + 0.05, -r * 0.10 - 0.03, -r * 0.10 + 0.05, k.white); b.lathe([(0.032, 0), (0.036, 0.05), (0, 0.055)], k.white, 7, 0, -f + 0.03, -r * 0.08)
        b.box(-0.05, 0.05, -0.05, 0.03, -0.09, 0.07, k.zinc)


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
    b = B('roof_gable_8', 83); b.lean = lambda z: z < -3.7; k = RK(83, '#efe6d6', '#efe7d8', wood='#5b4030', under='rubble'); w, F = 8.0, FRONT; zl = lambda x: min(x, w - x) * 1.70 / 4; sl = math.hypot(4, 1.70) / 4; b.capmat = k.dark
    tl = clay('r83_tiles', lambda q: (q.y + 0.105, np.minimum(q.x, 8 - q.x) * sl), 0.21, 0.36, seed=83, real=True); br = S.brick('r83_brick', '#a8654c', '#82483a', '#b9ab98', seed=83, dirt=0.45); far = S.brick('r83_brick_far', '#a2624b', '#8b5141', '#a48a78', 0.32, 0.105, seed=83, dirt=0.45); rt = clay('r83_dorm', lambda q: (q.y, np.abs(q.x) * 1.2), 0.20, 0.30, seed=84)
    tile_field(b, 0, 0, 4, 1.70, -1.20, REAR, tl, caps=-1); tile_field(b, 4.0015, 1.70, 8, 0, -1.20, REAR, tl, caps=1); rc = clay('r83_ridge', lambda q: (np.full(q.n, 0.1), q.y), 0.2, 0.36, seed=85, real=True); vc = clay('r83_verge', lambda q: (np.full(q.n, 0.1), np.minimum(q.x, 8 - q.x) * sl), 0.2, 0.36, seed=86, real=True)
    b.tube([(4, -1.52, 1.60), (4, REAR, 1.60)], 0.10, rc, 8, caps=True); b.tube([(0.0, -1.42, -0.045), (4, -1.42, 1.655)], 0.085, vc, 7, caps=True); b.tube([(4.002, -1.42, 1.655), (8, -1.42, -0.045)], 0.085, vc, 7, caps=True)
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
    with b.at(x=x0):
        with left_wall(b): sh = [H.sash_window(b, 4.5, -3.4, 0.9, 1.5, 0, k, hood='none', frame=0.09, arch=0.16), H.sash_window(b, 1.9, -3.4, 0.9, 1.5, 0, k, hood='none', frame=0.09, arch=0.16), H.sash_window(b, 4.5, -7.4, 0.9, 1.5, 0, k, hood='none', frame=0.09, arch=0.16)]
    im2 = LT.canvas(700, 120, (0, 0, 0, 0)); LT.write(im2, 'HALAT · YELKEN · ÇUVAL', (350, 60), 100, '#efe6d2', spacing=4, max_width=680); pb = LT.art(im2)
    def ghost2(q, base=far.f): r = base(q); t = S.sample(pb, q.uv[:, 0], q.uv[:, 1], False, 1.6)[:, 3]; r['c'] = mix(r['c'], C('#d9cfba'), t * (1 - 0.6 * step(q.fbm(4, 5, 0.66, 6), 0.46, 0.64)) * 0.9); return r
    g2 = S.Mat('r83_ghost2', ghost2, avg=far.avg, rough=0.9); g2.detail = 1.4
    with b.at(x=x0):
        with left_wall(b): ornament(b, 0.55, 6.15, -1.50, -0.54, -0.004, g2); arm_lamps(b, 0.9, 5.9, -0.40, 0, k, 2, 2.8); [b.prism([(x - 0.15, -4.95), (x + 0.15, -4.95), (x, -4.65)], -0.05, 0, k.iron, caps='near') for x in (1.2, 3.4, 5.6)]; H.ac_unit(b, 3.05, 0, -3.3, k)
    with b.at(x=x0): side_walls(b, w - 2 * x0, k, sh, top=-0.06, m=far)
    b.quad((0, REAR, -0.12), (x0, REAR, -0.12), (x0, F, -0.12), (0, F, -0.12), k.soffit); b.tube([(-0.03, F - 0.08, -0.10), (-0.03, REAR, -0.10)], 0.065, k.zinc, 6); b.tube([(-0.03, F + 0.10, -0.12), (0.14, F + 0.10, -0.42), (x0 - 0.06, F + 0.10, -0.62), (x0 - 0.06, F + 0.10, DOWN)], 0.045, k.zinc, 6)
    with BB.own(b, 24):
        for xe, d, za, zc in ((w + 0.02, 0.139, -0.24, -0.07), (w - 0.10, 0.069, -0.38, -0.20)): b.quad((xe, F - d, za), (xe, F, za), (xe, F, zc), (xe, F - d, zc), k.trim); b.quad((w - xe, F, za), (w - xe, F - d, za), (w - xe, F - d, zc), (w - xe, F, zc), k.trim)
        for u, v in ((x1 - 0.14, w + 0.02), (-0.02, x0 + 0.14)): b.quad((v, F - 0.001, -0.40), (u, F - 0.001, -0.40), (u, F - 0.001, 0.06), (v, F - 0.001, 0.06), k.trim)
        b.quad((w - 0.002, F - 0.10, -0.03), (w - 0.002, REAR, -0.03), (w - 0.002, REAR, 0.05), (w - 0.002, F - 0.10, 0.05), k.soffit); b.quad((x1, REAR, -0.12), (w, REAR, -0.12), (w, F, -0.12), (x1, F, -0.12), k.soffit); b.quad((w, F - 0.10, -0.12), (w, REAR, -0.12), (w, REAR, 0.0), (w, F - 0.10, 0.0), k.soffit); b.quad((0, REAR, -0.12), (0, F - 0.10, -0.12), (0, F - 0.10, 0.0), (0, REAR, 0.0), k.soffit); b.tube([(w + 0.03, F - 0.08, -0.10), (w + 0.03, REAR, -0.10)], 0.065, k.zinc, 6); b.tube([(w + 0.03, F + 0.10, -0.12), (w - 0.14, F + 0.10, -0.42), (x1 + 0.06, F + 0.10, -0.62), (x1 + 0.06, F + 0.10, DOWN)], 0.045, k.zinc, 6)
    on_roof(b)
    # behind the riding line
    dg = night_glass('r83_attic', 1.0, 8, k.eye, sill=0.9, h=1.0, w=0.9); dormer(b, 1.95, 1.75, zl, 1.30, 1.00, k, rt, dg, rn=0.33); dormer(b, 6.15, 2.30, zl, 1.30, 1.00, k, rt, dg, rn=0.127)
    big_chimney(b, 4.55, 3.55, zl(4.55) - 0.25, 0.95, 0.60, 1.55, k, 3, m=br); big_chimney(b, 0.75, 4.35, zl(0.4), 0.62, 0.55, 1.35, k, 2, cap='hood'); antenna(b, 5.55, 4.1, zl(5.55) - 0.1, k, 2.3); sat_dish(b, 3.55, 4.25, 1.45, k, 0.44, -40)
    cat(b, 3.92, 1.75, 1.69, S.flat('cat_grey', '#5d5f66', 0.9, vary=0.2, dirt=0), 195, 1.1); return done(b, [[0, 0], [4, 1.70], [8, 0]], 'tile')


def roof_step_9():
    """Two houses under one ride: a small terrace with a washing line, a sloped zinc roof up to the neighbour, there a painter's glass studio."""
    b = B('roof_step_9', 94); b.lean = lambda z: z < -3.7; k = SK(94, '#ebe4d6', '#e9e0cf', '#3f5a58'); F = FRONT; w, xa, xb, up = 9.0, 3.4, 6.0, 1.2; zl = lambda x: float(np.interp(x, (0, xa, xb, w), (0, 0, up, up))); k2 = RK(95, '#efe4cf', '#f5efe2', wood='#7b3f33')
    seam = sheetmetal('r94_seam', '#94a0a6', 94, uv=lambda q: (q.y + 0.31, q.x), seam=0.62, rust=0.12, patina=0.7); wood = S.wood('r94_deck', '#8f7358', 'u', 0.145, 0.6, 9)
    b.quad((0, -1.30, 0), (xa, -1.30, 0), (xa, REAR - 0.2, 0), (0, REAR - 0.2, 0), OW.underfloor('r94_floor', '#ab745c', 94), 0.5); b.quad((xa, -1.30, 0), (xb, -1.30, up), (xb, REAR, up), (xa, REAR, 0), seam, 0.5); b.quad((xb, -1.30, up), (w, -1.30, up), (w, REAR - 0.2, up), (xb, REAR - 0.2, up), wood, 0.5)
    for y in (-0.93, -0.31, 0.31, 0.93, 1.55): b.quad((xa + 0.02, y - 0.030, 0.0015), (xb, y - 0.030, up + 0.0015), (xb, y - 0.011, up + 0.0085), (xa + 0.02, y - 0.011, 0.0085), k.zinc2); b.quad((xa + 0.02, y - 0.011, 0.0085), (xb, y - 0.011, up + 0.0085), (xb, y + 0.012, up + 0.0085), (xa + 0.02, y + 0.012, 0.0085), k.zinc2)          # folded seams in the lane, pressed flat
    for j in range(5): y = 2.17 + 0.62 * j; b.face([(xa + 0.02, y - 0.012, 0.01), (xa + 0.02, y - 0.012, 0.045), (xb, y - 0.012, up + 0.036), (xb, y - 0.012, up)][::-1], k.zinc2); b.quad((xa + 0.02, y - 0.012, 0.045), (xb, y - 0.012, up + 0.036), (xb, y + 0.012, up + 0.036), (xa + 0.02, y + 0.012, 0.045), k.zinc2)          # standing seams behind the line
    b.box(-0.07, 0, -1.30, REAR, -0.10, 0, k.zinc2, 'b'); b.box(w, w + 0.07, -1.30, 1.65, up - 0.10, up, k.zinc2, 'b')
    slabs(b, -0.08, xa - 0.02, F - 0.22, -1.30, -0.045, 0.06, k.kerb, 1.1, 0.02); slabs(b, xb + 0.02, w + 0.30, F - 0.34, -1.30, up - 0.045, up + 0.06, k.kerb, 1.0, 0.02)
    b.face([(xa, F - 0.10, -0.06), (xb, F - 0.10, up - 0.06), (xb, F - 0.10, up + 0.035), (xa, F - 0.10, 0.035)], k.zinc2); b.quad((xa, F - 0.10, 0.035), (xb, F - 0.10, up + 0.035), (xb, -1.30, up + 0.035), (xa, -1.30, 0.035), k.zinc2); b.quad((xb, F - 0.10, up - 0.06), (xa, F - 0.10, -0.06), (xa, F, -0.06), (xb, F, up - 0.06), k.zinc2)
    # left house: narrow, plastered, bay with three windows
    L = xa + 0.10; zs = (-0.50, -3.45, -6.50, -9.55, DOWN); hs = [[], [], [], []]; b.quad((0, F + 0.004, -0.50), (L, F + 0.004, -0.50), (L, F + 0.004, 0), (0, F + 0.004, 0), k2.trim); b.cornice(0, L, F, -0.50, CORNICE, k2.trim, right=False); dentils(b, 0.05, L - 0.02, F - 0.05, -0.37, k2.trim)
    BB.cumba(b, 0.50, 3.0, zs[1] + 0.02, zs[0] - 0.30, k2, 0.58, 1, 3, y=F, flowers=True)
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
    with left_wall(b): sh = [french(b, 3.9, -3.25, 1.0, 2.15, 0, k, hood='cornice', consoles=False), H.sash_window(b, 1.3, -2.7, 0.85, 1.55, 0, k2, hood='cornice', frame=0.10, shutters=k2.door), H.sash_window(b, 4.0, -7.8, 0.85, 1.5, 0, k2, hood='cornice', frame=0.10)]; balcony(b, 3.35, 5.45, -3.27, 0, k, 0.72, 'iron', 2); H.pot_plant(b, 3.60, -0.42, -3.25, k, 0.9, 1); H.pot_plant(b, 5.22, -0.45, -3.25, k, 0.8, 3); wall_lantern(b, 5.55, -1.75, k, power=2.0); H.ac_unit(b, 1.0, 0, -4.35, k2); H.cables(b, 0, 6.9, 0, -4.7, k2, 2, 5); b.tube([(6.35, -0.07, -0.2), (6.35, -0.07, DOWN)], 0.05, k.zinc, 6)
    side_walls(b, w, k2, sh)
    with BB.own(b, 25):
        with b.at(x=w, y=G_, rot=90): b.wall(0, REAR - G_, -0.10, up - 0.03, 0, [], k2.plain)
        for za, zc in ((DOWN, -8.6), (-8.6, -4.3), (-4.3, -0.10)): b.quad((w, G_, za), (w, F, za), (w, F, zc), (w, G_, zc), k.wall)
        bed(b, 0, xa, 0.08, F - 0.22, -0.045, k.kerb, ends=(True, False)); bed(b, xb, w, 0.30, F - 0.34, up - 0.045, k.kerb, front=G_, ends=(False, True)); BB.returns(b, 0, L, F, -0.50, CORNICE, k2.trim, right=False)
    on_roof(b)
    # behind the line, left: parapet, washing line, water butt, herbs
    b.box(0, xa, BACK - 0.24, BACK, -0.10, 0.95, k.para, 'bu'); slabs(b, -0.05, xa, BACK - 0.29, BACK + 0.03, 0.95, 1.02, k.cope); b.box(0, 0.24, 1.12, BACK - 0.24, -0.10, 0.89, k.para, 'bu'); slabs_y(b, -0.04, 0.28, 1.08, BACK - 0.29, 0.89, 0.96, k.cope)
    for x in (0.42, 3.22): pole(b, x, 2.30, 0, 2.05, k, 0.026); b.box(x - 0.02, x + 0.02, 2.0, 2.6, 1.98, 2.02, k.iron)
    with b.moving(wind=lambda p: 0.75 * min(1.0, max(0.0, 1.92 - p[2]))): washing(b, (0.42, 2.06, 2.0), (3.22, 2.06, 2.0), k, ('shirt', 'towel', 'trousers', 'socks', 'shirt'), 4); washing(b, (0.42, 2.54, 2.0), (3.22, 2.54, 2.0), k, ('sheet', 'dress', 'towel'), 7)
    jar(b, 0.72, 3.9, 0, k.terra, 1.05, 2); jar(b, 1.25, 4.25, 0, k.terra, 0.95, 1); tin(b, 0.55, 1.45, 0, k, 1.0, 0); tin(b, 0.86, 1.36, 0, k, 0.9, 2); tin(b, 1.12, 1.48, 0, k, 0.95, 3); lantern(b, 2.6, 4.66, 1.05, k, 1.2, 1.5); tree_pot(b, 2.55, 3.95, 0, k, 0.95, 'lemon')
    # behind the line, right: the glass studio (a real room behind iron bars)
    a, c, y0, y1, h, z = 6.15, 8.85, 2.15, BACK - 0.05, 2.15, up; wl = S.plaster('r94_in', '#eadfc6', 0.25, 'brick', 4, tint=False, peel=0.0); fl = S.wood('r94_fl', '#9a6f45', 'u', 0.14, 0.2, 4); ir = S.metal('r94_iron', '#39464a', 0.2, 2, gloss=0.5)
    b.quad((a, y0, z + 0.012), (c, y0, z + 0.012), (c, y1, z + 0.012), (a, y1, z + 0.012), fl, 0.5); b.quad((a, y1, z), (c, y1, z), (c, y1, z + h + 0.75), (a, y1, z + h + 0.75), wl); b.face([(a + 0.21, y0, z), (a + 0.21, y1, z), (a + 0.21, y1, z + h + 0.75), (a + 0.21, y0, z + h)], wl); b.face([(c - 0.02, y0, z), (c - 0.02, y1, z), (c - 0.02, y1, z + h + 0.75), (c - 0.02, y0, z + h)][::-1], wl); b.face([(c, y0, z), (c, y1, z), (c, y1, z + h + 0.75), (c, y0, z + h)], k.para)
    with b.at(x=a, y=y1, rot=-90):
        L_ = y1 - y0; hw = [H.sash_window(b, 1.55, z + 0.78, 0.82, 1.12, 0, k2, hood='cornice', frame=0.09, flowers=True)]; b.wall(0, L_, z - 0.02, z + h - 0.02, 0, hw, k.para, 0.16, k2.trim); b.face([(0, 0, z + h - 0.02), (L_, 0, z + h - 0.02), (L_, 0, z + h), (0, 0, z + h + 0.75)], k.para); ivy_wall(b, [(0.35, z + 2.2), (0.55, z + 1.5), (0.40, z + 0.8), (0.75, z + 0.05)], 0, k, n=11, width=0.55); lantern(b, 2.62, -0.24, z + 1.25, k, 0.9, 0.9, 0.04); b.tube([(2.62, 0, z + 1.62), (2.62, -0.24, z + 1.64)], 0.012, k.iron, 4); b.box(0, L_, -0.03, 0, z - 0.02, z + 0.22, k.cope, 'b')
    b.box(a - 0.03, c + 0.03, y0 - 0.06, y0 + 0.03, z, z + 0.42, k.para, 'bu'); b.bevbox(a - 0.06, c + 0.06, y0 - 0.10, y0 + 0.04, z + 0.42, z + 0.47, k.cope, 0.012, 'b'); n = 6
    for i in range(n + 1): x = a + (c - a) * i / n; r = 0.030 if i in (0, 3, n) else 0.015; b.box(x - r, x + r, y0 - 0.03, y0 + 0.02, z + 0.46, z + h, ir, 'btu'); b.face([(x - r, y0 - 0.02, z + h + 0.03), (x + r, y0 - 0.02, z + h + 0.03), (x + r, y1, z + h + 0.78), (x - r, y1, z + h + 0.78)], ir); b.face([(x - r, y0 - 0.02, z + h - 0.02), (x - r, y1, z + h + 0.73), (x - r, y1, z + h + 0.78), (x - r, y0 - 0.02, z + h + 0.03)][::-1], ir)
    with BB.own(b, 26):
        b.quad((a, y0, z + h - 0.01), (a + 0.21, y0, z + h - 0.01), (a + 0.21, y1, z + h + 0.74), (a, y1, z + h + 0.74), k.cope); b.quad((a, y0 + 0.01, z), (a + 0.21, y0 + 0.01, z), (a + 0.21, y0 + 0.01, z + h), (a, y0 + 0.01, z + h), k.para)
        for i in range(n + 1): x = a + (c - a) * i / n; r = 0.030 if i in (0, 3, n) else 0.015; b.face([(x + r, y0 - 0.02, z + h - 0.02), (x + r, y1, z + h + 0.73), (x + r, y1, z + h + 0.78), (x + r, y0 - 0.02, z + h + 0.03)], ir); b.quad((x - r, y1, z + h + 0.73), (x + r, y1, z + h + 0.73), (x + r, y0 - 0.02, z + h - 0.02), (x - r, y0 - 0.02, z + h - 0.02), ir)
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
    kerb_lights(b, (0.5, 1.75, 3.0), k, y=-1.24 - SHIFT); kerb_lights(b, (6.6, 8.3), k, z=up, y=-1.24 - SHIFT)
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


def almas(name, seed=0, stones=('#b8ab93', '#cbbda3', '#a89a83', '#d2c6ae'), a='#a4614a', b='#83463a', mortar='#b7a993', tint=0.0, dirt=0.55, period=0.47):
    """Old Ottoman masonry: a row of cut stone with upright bricks in between, then three rows of flat bricks, and so on."""
    pal = np.array([lin(x) for x in stones]); hs, hb = 0.27, (period - 0.27) / 3

    def f(q):
        s = seed * 19 + 3; n = q.fbm(6, 4, 0.62, s); fine = q.fbm(36, 3, 0.6, s + 1); v = q.v + (q.fbm(1.7, 3, 0.6, s + 2) - 0.5) * 0.030; u = q.u + (q.fbm(1.9, 3, 0.6, s + 5) - 0.5) * 0.030; k = np.floor(v / period); t = v - k * period; st = t < hs
        L = 0.44; g = u / L + rand(k, seed=s); j = np.floor(g); fr = (g - j) * L; up = fr < 0.060; r = rand(j, k, seed=s + 3); d1 = np.minimum(np.where(up, np.minimum(fr, 0.060 - fr), np.minimum(fr - 0.060, L - fr)), np.minimum(t, hs - t))
        tb = np.maximum(t - hs, 0); row = np.floor(tb / hb); g2 = u / 0.25 + row * 0.5 + rand(k, seed=s + 7); j2 = np.floor(g2); fr2 = (g2 - j2) * 0.25; r2 = rand(j2, row + 5 * k, seed=s + 9); d2 = np.minimum(np.minimum(fr2, 0.25 - fr2), np.minimum(tb - row * hb, (row + 1) * hb - tb))
        d = np.where(st, d1, d2); m = step(d, 0.001, 0.007); bc = mix(C(a), C(b), np.where(st, r, r2) * 0.9 + (n - 0.5)); sc_ = pal[(r * len(pal) * 0.999).astype(int)]; c = np.where((st & ~up)[:, None], sc_, bc); c = sc(c, 0.74 + 0.52 * n); c = mix(sc(C(mortar), 0.62 + 0.5 * n), c, m); h = m * np.where(st & ~up, 0.012 + 0.006 * r, 0.008) + n * 0.006 + fine * 0.001
        c, dd = weather(q, c, dirt, 0.5, s, '#6b5d4c', '#857868', '#6f6456'); c = mix(c, sat(c, 0.85, 1.3), q.edge * 0.4); return dict(c=c, h=h, paint=tint, rough=0.9)
    return S.Mat(name, f, avg=(pal.mean(0) + C(a)) * 0.45, rough=0.9, spec=0.25)


def pointed_wall(b, x0, x1, z0, z1, y, xa, xb, za, zs, rise, mat, reveal, depth=0.24, n=12, band=None, bw=0.20):
    """Wall field with one tall pointed opening from za up to the springing line zs and `rise` above it. band: material of the arch stones."""
    P = pointed_arch(xa, xb, zs, rise, n); m = len(P) // 2; xm = (xa + xb) / 2; q = lambda a, c, e, f: b.quad((a, y, e), (c, y, e), (c, y, f), (a, y, f), mat)
    if x0 < xa: q(x0, xa, z0, zs)
    if xb < x1: q(xb, x1, z0, zs)
    if za > z0: q(xa, xb, z0, za); b.quad((xa, y, za), (xb, y, za), (xb, y + depth, za), (xa, y + depth, za), reveal)
    b.face([(x0, y, zs)] + [(p[0], y, p[1]) for p in P[:m + 1]] + [(xm, y, z1), (x0, y, z1)], mat); b.face([(xm, y, z1)] + [(p[0], y, p[1]) for p in P[m:]] + [(x1, y, zs), (x1, y, z1)], mat)
    b.quad((xa, y, za), (xa, y + depth, za), (xa, y + depth, zs), (xa, y, zs), reveal); b.quad((xb, y + depth, za), (xb, y, za), (xb, y, zs), (xb, y + depth, zs), reveal); sid = b._sid()
    for (a, c), (e, f) in zip(P, P[1:]): b.quad((a, y + depth, c), (e, y + depth, f), (e, y, f), (a, y, c), reveal, smooth=sid)
    if band:
        Q_ = pointed_arch(xa - bw, xb + bw, zs, rise + bw * 1.15, n); o = 0.03; r = b.r
        for i, ((a, c), (e, f), (a1, c1), (e1, f1)) in enumerate(zip(P, P[1:], Q_, Q_[1:])): b.face([(a, y - o, c), (e, y - o, f), (e1, y - o, f1), (a1, y - o, c1)], band[i % 2], rnd=r.random()); b.quad((a1, y - o, c1), (e1, y - o, f1), (e1, y, f1), (a1, y, c1), band[i % 2])
    return P


def revzen(name, seed=0, w=72, h=108):
    """Window of round glass discs in white plaster, lit from inside: a symmetrical pattern of amber, ruby, green and blue."""
    k = 4; W0, H0 = w * k, h * k; yy, xx = np.mgrid[0:H0, 0:W0].astype(np.float32); im = np.zeros((H0, W0, 3), np.float32); im[:] = lin('#b9ac94') * 0.05; g = 12 * k; P = [lin(x) for x in ('#ffb657', '#ffc676', '#e2562c', '#3f9f86', '#3f74b4', '#ffd79a')]; mid = W0 / 2

    def disc(cx, cy, r, c, e=0.80):
        nonlocal im
        d = np.hypot(xx - cx, yy - cy) / r; t = np.clip((1 - d) * r / k / 0.8, 0, 1)[..., None]; im = im * (1 - t) + c * e * (0.50 + 0.62 * np.exp(-(d * 1.5) ** 2)[..., None] - 0.18 * (np.abs(d - 0.62) < 0.10)[..., None]) * t
    for j in range(-1, int(H0 / (g * 0.87)) + 2):
        for i in range(-5, 6): cx = mid + (i + 0.5 * (j % 2)) * g; n = abs(i + 0.5 * (j % 2)); q = (int(n * 2) + 2 * (j % 6) + seed) % 9; disc(cx, j * g * 0.87 + g * 0.55, g * 0.40, P[2 if q == 4 else 3 if q == 7 else 4 if q == 1 else (int(n * 2) + j) % 2])
    for cy in (H0 * 0.34, H0 * 0.74):                                          # rosettes
        d = np.hypot(xx - mid, yy - cy); t = np.clip((g * 1.45 - d) / k, 0, 1)[..., None]; im = im * (1 - t) + lin('#b9ac94') * 0.05 * t; disc(mid, cy, g * 0.46, P[5], 0.95)
        for i in range(8): a = math.pi * i / 4; disc(mid + g * 0.98 * math.cos(a), cy + g * 0.98 * math.sin(a), g * 0.33, P[(2, 0, 4, 0)[(i + seed) % 4]])
    a = im.reshape(h, k, w, k, 3).mean((1, 3)); return S.printed(name, np.dstack([a, np.ones((h, w))]).astype(np.float32), 0.0, 0.4, emit=1.0)


def cini(name, seed=0, w=160, h=80):
    """Lunette of painted tiles: cobalt, turquoise and tomato red flowers on white."""
    from PIL import Image, ImageDraw
    k = 3; im = Image.new('RGB', (w * k, h * k), (228, 232, 226)); d = ImageDraw.Draw(im); co, tu, re_ = (32, 66, 134), (54, 146, 150), (186, 66, 44); X = lambda x, y: ((0.5 + x) * w * k, (1 - y) * h * k)

    def leaf(x, y, a, L, f, wd=0.30): c, s_ = math.cos(math.radians(a)), math.sin(math.radians(a)); q = [(x + (L * t * c - o * L * wd * math.sin(math.pi * t) * s_) / 2, y + L * t * s_ + o * L * wd * math.sin(math.pi * t) * c) for o in (1, -1) for t in ((0, .25, .5, .75, 1) if o > 0 else (1, .75, .5, .25, 0))]; d.polygon([X(*p) for p in q], fill=f)
    def flower(x, y, r, f, m, n=8): [leaf(x, y, 360 * i / n + 11, r, f, 0.34) for i in range(n)]; a, b_ = X(x, y); q = r * 0.34 * h * k; d.ellipse((a - q, b_ - q, a + q, b_ + q), fill=m)
    for sg in (-1, 1):
        pts = [(sg * (0.05 + 0.40 * t), 0.16 + 0.30 * math.sin(3.6 * t) + 0.10 * t) for t in np.linspace(0, 1, 40)]; d.line([X(*q) for q in pts], fill=co, width=2 * k)
        for i in range(4, 40, 4): x, y = pts[i]; leaf(x, y, 90 + sg * 30 - 5 * i, 0.24, tu if i % 8 else co); leaf(x, y, -70 - sg * 20 + 3 * i, 0.20, co if i % 8 else tu)
        flower(sg * 0.21, 0.52, 0.20, co, re_); flower(sg * 0.36, 0.30, 0.16, tu, re_); flower(sg * 0.10, 0.22, 0.13, re_, (240, 240, 232)); flower(sg * 0.10, 0.86, 0.09, tu, re_, 6)
    flower(0, 0.55, 0.30, co, (236, 238, 230), 12); flower(0, 0.55, 0.17, re_, tu, 6)
    for i in range(1, 5): x = w * k * i / 5; d.line((x, 0, x, h * k), fill=(150, 160, 158), width=1)
    d.line((0, h * k / 2, w * k, h * k / 2), fill=(150, 160, 158), width=1); d.rectangle((0, h * k - 5 * k, w * k, h * k), fill=co); a = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255; m = S.printed(name, np.dstack([lin(a), np.ones((h, w))]).astype(np.float32), 0.25, 0.28); m.detail = 1.5; return m


def dome(b, x, y, z, r, k, n=20, rise=0.72, eyes_=((1, 74), (6, 50), (10, 24)), drum=0.34, sides=8, lantern_=False, power=0.16, seed=0, s=1.0):
    """Lead dome of a bath house with thick round glasses that glow from inside. eyes_: (number, elevation in degrees) per ring."""
    H_ = r * rise; ld = sheetmetal(f'{k.n}lead{seed}', '#7f8890', seed, uv=lambda q: (np.arctan2(q.y - y, q.x - x) * r, q.z), seam=2 * math.pi * r / max(8, round(2 * math.pi * r / 0.52)), rust=0.0, patina=0.8, gloss=0.50); R0 = r * 1.07
    b.lathe([(R0, 0), (R0, drum), (R0 + 0.07, drum + 0.03), (R0 + 0.07, drum + 0.09), (r, drum + 0.15)], k.drum, sides, x, y, z, 360 / sides / 2, 360 + 360 / sides / 2)
    pr = [(r * math.cos(t), z * 0 + drum + 0.12 + H_ * math.sin(t)) for t in np.radians(np.linspace(0, 90, 8 if r > 1.2 else 6))]
    if lantern_: pr = [p for p in pr if p[0] > 0.44] + [(0.44, drum + 0.12 + H_ * math.sin(math.acos(0.44 / r)))]
    b.lathe(pr, ld, n, x, y, z); gl = [shine(f'eye{i}', c, e, 0.9) for i, (c, e) in enumerate((('#ffb354', 1.05), ('#ffc678', 1.10), ('#b9d07a', 0.80)))]
    gc = shine('eyecore', '#ffd899', 1.9, 1.2)
    j = 0
    for cnt, el in eyes_:
        for i in range(cnt):
            a = 360 * (i + (0.5 if el < 40 else 0)) / cnt - 90; e = math.radians(el); ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a)); p = (x + r * math.cos(e) * ca, y + r * math.cos(e) * sa, z + drum + 0.12 + H_ * math.sin(e)); nn = np.array([math.cos(e) * ca / r, math.cos(e) * sa / r, math.sin(e) / H_]); nn /= np.linalg.norm(nn); j += 1
            if sa > 0.55 and el < 60: continue                                  # behind the dome, never seen
            tilt = math.degrees(math.acos(nn[2]))
            with b.at(x=p[0], y=p[1], z=p[2], rot=a, ry=tilt, scale=s): b.lathe([(0.105, -0.02), (0.125, 0.030), (0.092, 0.042)], ld, 8); g_ = gl[(j * 7 + seed) % 3 if (j * 5 + seed) % 4 == 0 else 0]; b.lathe([(0.092, 0.034), (0.074, 0.076), (0.042, 0.098)], g_, 8); b.lathe([(0.042, 0.098), (0, 0.106)], gc, 8)
            q = np.array(p) + nn * 0.17 * s; b.light(*q, '#ffc67c', power * s, 0.05)
            if el > 30 or sa < 0: glows(b, *(np.array(p) + nn * 0.09 * s), round(0.17 * s, 2), '#ffcb80')
    top = z + drum + 0.12 + H_
    if lantern_:                                                               # little glazed turret on top
        zt = z + drum + 0.10 + H_ * math.sin(math.acos(0.44 / r)); b.lathe([(0.46, -0.02), (0.46, 0.12), (0.40, 0.14)], k.drum, 8, x, y, zt, 22.5, 382.5); b.lathe([(0.36, 0.13), (0.36, 0.56)], k.glow, 8, x, y, zt, 22.5, 382.5)
        for i in range(8): a = math.radians(22.5 + 45 * i); b.tube([(x + 0.385 * math.cos(a), y + 0.385 * math.sin(a), zt + 0.12), (x + 0.385 * math.cos(a), y + 0.385 * math.sin(a), zt + 0.57)], 0.035, k.drum, 4)
        b.lathe([(0.47, 0.55), (0.48, 0.60), (0.40, 0.68), (0.27, 0.84), (0.10, 0.94), (0.05, 0.96), (0.045, 1.02), (0.075, 1.07), (0.045, 1.13), (0, 1.20)], ld, 12, x, y, zt); b.light(x, y - 0.60, zt + 0.36, '#ffc67c', 1.1, 0.25); glows(b, x, y - 0.30, zt + 0.36, 0.55, '#ffcb80')
    return top


def ivy_wall(b, path, y, k, m=None, n=18, width=0.42, loose=3):
    """Ivy that climbs a wall along the points path (x, z), which start at the top."""
    m = m or k.ivy; q = copy.copy(m); q.card = False; q.name = m.name + '_w'; OW.ivy(b, path, y, q, m.mass, k.woodh, width, seed=n + len(path), turn=1 if b.M[1, 0] < -0.5 else -1)          # (leaves on a wall need no back)


def kerb_lights(b, xs, k, z=0.0, y=-1.24, power=0.38):
    """Small brass lights on the front kerb (3 cm high): a chain of warm pools shows the rider where the roof ends."""
    for x in xs: b.lathe([(0.075, 0), (0.070, 0.022), (0.042, 0.034)], k.brass, 8, x, y - 0.14, z + 0.05); b.lathe([(0.044, 0.030), (0.0, 0.036)], k.bulb, 6, x, y - 0.14, z + 0.05); b.light(x, y + 0.24, z + 0.40, WARM, power, 0.10); glows(b, x, y - 0.14, z + 0.10, 0.16)


def roof_dome_bath():
    """Old bath house: brick and stone in stripes, pointed blind arches; on the flat roof lead domes whose glass eyes glow, towels drying."""
    b = B('roof_dome_bath', 66); b.lean = lambda z: z < -3.7; k = RK(66, '#e9dfcb', '#d9cdb6', under='rubble', wood='#4f3a2a'); w, F = 10.0, FRONT; k.trim = S.stone('r66_trim', 'smooth', ('#c9bda6', '#dacfb9'), seed=66, dirt=0.5, chip=0.8); k.drum = S.stone('r66_drum', 'ashlar', ('#b3a790', '#c6baa3', '#a59983'), '#8f8470', 0.42, 0.24, 0.010, 0.55, 0.25, 66); al = almas('r66_alm', 66); far = almas('r66_alm2', 66, period=0.62); fl = OW.underfloor('r66_floor', '#9c9486', 66); vou = (S.stone('r66_v1', 'smooth', ('#cfc3ab', '#ded3bd'), seed=5, dirt=0.4), S.brick('r66_v2', '#a4614a', '#8a4d3c', seed=6, w=0.24, h=0.066))
    b.quad((0, -1.30, 0), (w, -1.30, 0), (w, REAR - 0.2, 0), (0, REAR - 0.2, 0), fl, 0.5); edge_strip(b, 0, w, -1.30, 1.65, 0, k.zinc2); slabs(b, -0.10, w + 0.10, F - 0.30, -1.30, -0.045, 0.055, k.kerb, 1.05, 0.02)
    for j, (z, o) in enumerate(((-0.145, 0.20), (-0.285, 0.10))):              # saw-tooth cornice of bricks set at an angle
        n = 52; d = w / n; b.box(-0.02, w + 0.02, F - o - 0.02, F, z + 0.075, z + 0.105 if j else z + 0.12, k.trim, 'b')
        for i in range(n): x = i * d + (d / 2 if j else 0); b.quad((x, F - o + 0.085, z), (x + d / 2, F - o, z), (x + d / 2, F - o, z + 0.08), (x, F - o + 0.085, z + 0.08), vou[1], 0.5); b.quad((x + d / 2, F - o, z), (x + d, F - o + 0.085, z), (x + d, F - o + 0.085, z + 0.08), (x + d / 2, F - o, z + 0.08), vou[1], 0.5)
        b.quad((0, F - o + 0.086, z), (w, F - o + 0.086, z), (w, F - o + 0.086, z + 0.08), (0, F - o + 0.086, z + 0.08), k.trim)
    b.box(-0.01, w + 0.01, F - 0.05, F, -0.345, -0.285, k.trim, 'bt'); X = [(0, 3.40), (3.40, 6.60), (6.60, w)]; Dn = 0.26
    for i, (a, c) in enumerate(X):                                             # three tall blind arches with windows
        m = (a + c) / 2; ha = 1.22; pointed_wall(b, a, c, -6.35, -0.34, F + 0.0012 * i, m - ha, m + ha, -6.05, -2.55, 1.62, al, k.trim, Dn, 12, vou, 0.21); y = F + Dn; hs = []
        z0, zt, hw = -2.98, -1.95, 0.52; P = pointed_arch(m - hw, m + hw, zt, 0.62, 8); b.face([(m - hw, y - 0.03, z0), (m + hw, y - 0.03, z0)] + [(p[0], y - 0.03, p[1]) for p in P[::-1]], revzen(f'r66_rev{i}', i + 1), [(0, 0), (1, 0)] + [((p[0] - m + hw) / (2 * hw), (p[1] - z0) / 1.65) for p in P[::-1]]); Q_ = pointed_arch(m - hw - 0.13, m + hw + 0.13, zt, 0.80, 8); o = y - 0.07
        for (p, q, p1, q1) in zip(P, P[1:], Q_, Q_[1:]): b.quad((p[0], o, p[1]), (q[0], o, q[1]), (q1[0], o, q1[1]), (p1[0], o, p1[1]), k.trim); b.quad((p1[0], o, p1[1]), (q1[0], o, q1[1]), (q1[0], y, q1[1]), (p1[0], y, p1[1]), k.trim); b.quad((q[0], o, q[1]), (p[0], o, p[1]), (p[0], y, p[1]), (q[0], y, q[1]), k.trim)
        for x in (m - hw - 0.13, m + hw): b.box(x, x + 0.13, o, y, z0, zt, k.trim, 'btu')
        b.bevbox(m - hw - 0.20, m + hw + 0.20, y - 0.13, y, z0 - 0.10, z0, k.trim, 0.012, 'b'); hs.append(H.sash_window(b, m - 0.56, -5.72, 1.12, 1.62, y, k, hood='none', grille=True, frame=0.15, depth=0.16)); T_ = pointed_arch(m - 0.62, m + 0.62, -3.98, 0.50, 8); b.face([(p[0], y - 0.012, p[1]) for p in T_[::-1]], cini('r66_cini'), [((p[0] - m + 0.62) / 1.24, (p[1] + 3.98) / 0.52) for p in T_[::-1]]); b.box(m - 0.75, m + 0.75, y - 0.05, y, -4.06, -3.97, k.trim, 'b')
        b.wall(m - ha, m + ha, -6.05, -0.90, y, hs, al, 0.16, k.trim)
    for x in (0.0, w - 0.34):
        for j in range(14): zz = -0.40 - 0.42 * j; q = 0.50 if j % 2 else 0.34; a = x if x < 1 else w - q; b.box(a, a + q, F - 0.025, F, zz - 0.40, zz, k.trim, 'btu' if j % 3 else 'b')
    b.cornice(0, w, F, -6.42, [(0, 0), (0.06, 0.03), (0.06, 0.12), (0.10, 0.16), (0.10, 0.22), (0, 0.24)], k.trim); hs = []
    for i, x in enumerate((1.7, 5.0, 8.3)): hs.append(H.sash_window(b, x - 0.40, -8.55, 0.80, 1.15, F, k, hood='none', grille=True, frame=0.12))
    b.wall(0, w, -9.75, -6.35, F + 0.002, hs, far, 0.18, k.trim); b.cornice(0, w, F, -9.86, [(0, 0), (0.05, 0.03), (0.06, 0.12), (0, 0.16)], k.trim)
    for i, (a, c) in enumerate(X):
        m = (a + c) / 2; ha = 1.12; P = pointed_wall(b, a, c, DOWN, -9.75, F + 0.004 + 0.0012 * i, m - ha, m + ha, DOWN + 0.02, -11.55, 1.10, far, k.trim, 0.40, 10, vou, 0.19); y = F + 0.34; gl = night_glass('r66_shop', 1.0, 12, k.eye, w=2.2, h=2.6, sill=0.05, shop=True, power=1.7)
        if i == 1: H.door(b, m - 0.62, DOWN + 0.16, 1.24, 2.05, y - 0.05, k, lamp=False, steps=1); b.quad((m - ha, y + 0.04, DOWN), (m + ha, y + 0.04, DOWN), (m + ha, y + 0.04, -10.2), (m - ha, y + 0.04, -10.2), far)
        else: b.face([(m - ha, y, DOWN), (m + ha, y, DOWN)] + [(p[0], y, p[1]) for p in P[::-1]], gl, [(0, 0), (1, 0)] + [((p[0] - m + ha) / (2 * ha), (p[1] - DOWN) / 2.6) for p in P[::-1]], 0.21 + 0.33 * i); b.box(m - ha, m + ha, y - 0.07, y, DOWN, DOWN + 0.6, k.door, 'b'); b.box(m - ha, m + ha, y - 0.06, y, -11.60, -11.52, k.door, 'b'); [b.box(m + q - 0.03, m + q + 0.03, y - 0.06, y, DOWN + 0.6, -11.55, k.door, 'btu') for q in (-0.38, 0.38)]
    street_lamp(b, 3.40, F, -9.5, k); side_walls(b, w, k, [], m=far, top=-0.02, left_top=-6.35); ivy_wall(b, [(9.30, -0.62), (9.55, -1.8), (9.35, -3.2), (9.62, -4.6), (9.45, -6.4), (9.70, -8.4), (9.60, -10.2), (9.75, -12.9)], F, k, n=21)
    with left_wall(b):                                                         # two arches like those of the front, a lantern between them
        W_ = REAR - F
        for i, (a, c) in enumerate(((0, W_ / 2), (W_ / 2, W_))):
            m = (a + c) / 2; ha = 1.18; pointed_wall(b, a, c, -6.35, -0.02, 0.0012 * i, m - ha, m + ha, -6.05, -2.50, 1.55, al, k.trim, Dn, 10, vou, 0.21); y = Dn; hw = 0.46; z0, zt = -2.95, -2.05; P = pointed_arch(m - hw, m + hw, zt, 0.55, 8); b.face([(m - hw, y - 0.03, z0), (m + hw, y - 0.03, z0)] + [(p[0], y - 0.03, p[1]) for p in P[::-1]], revzen(f'r66_revl{i}', i + 5), [(0, 0), (1, 0)] + [((p[0] - m + hw) / (2 * hw), (p[1] - z0) / 1.45) for p in P[::-1]])
            for p, q in zip(P, P[1:]): b.box(min(p[0], q[0]), max(p[0], q[0]), y - 0.07, y, max(p[1], q[1]) + 0.0, max(p[1], q[1]) + 0.12, k.trim)
            for x in (m - hw - 0.12, m + hw): b.box(x, x + 0.12, y - 0.07, y, z0, zt + 0.05, k.trim, 'btu')
            b.bevbox(m - hw - 0.20, m + hw + 0.20, y - 0.13, y, z0 - 0.10, z0, k.trim, 0.012, 'b'); hs = [H.sash_window(b, m - 0.45, -5.60, 0.90, 1.50, y, k, hood='none', grille=True, frame=0.13, depth=0.16)]; b.wall(m - ha, m + ha, -6.05, -0.80, y, hs, al, 0.16, k.trim)
        b.cornice(0, W_, 0, -6.42, [(0, 0), (0.06, 0.03), (0.06, 0.12), (0.10, 0.16), (0.10, 0.22), (0, 0.24)], k.trim); b.box(-0.02, W_ + 0.02, -0.10, 0, -0.30, -0.12, k.trim, 'bt'); wall_lantern(b, W_ / 2, -2.30, k, power=2.4); b.tube([(6.72, -0.07, -0.2), (6.72, -0.07, DOWN)], 0.055, k.zinc, 6)
    on_roof(b)
    # on the roof
    b.box(0, w, BACK - 0.24, BACK, -0.05, 0.42, al, 'bu'); slabs(b, -0.05, w + 0.05, BACK - 0.30, BACK + 0.03, 0.42, 0.49, k.cope); [(b.box(x, x + 0.24, 1.15, BACK - 0.24, -0.05, 0.36, al, 'bu'), slabs_y(b, x - 0.04, x + 0.28, 1.11, BACK - 0.30, 0.36, 0.43, k.cope)) for x in (0.0, w - 0.24)]
    dome(b, 4.95, 3.02, 0, 1.72, k, 24, 0.70, ((8, 47), (13, 20)), 0.42, 8, True, 0.20, 0); dome(b, 1.62, 2.55, 0, 0.98, k, 18, 0.72, ((1, 88), (6, 54), (9, 22)), 0.30, 8, False, 0.14, 1, 0.82); dome(b, 0.78, 4.20, 0, 0.50, k, 12, 0.75, ((1, 88), (5, 34)), 0.22, 8, False, 0.13, 2, 0.72); dome(b, 2.95, 4.15, 0, 0.55, k, 12, 0.75, ((1, 88), (5, 34)), 0.22, 8, False, 0.13, 3, 0.74); dome(b, 7.55, 4.10, 0, 0.60, k, 12, 0.75, ((1, 88), (6, 36)), 0.24, 8, False, 0.13, 4, 0.76)
    big_chimney(b, 9.15, 4.05, 0, 0.92, 0.80, 2.55, k, 0, m=almas('r66_chim', 67), cap='hood'); P1, P2 = (7.15, 2.05), (9.55, 2.05)
    for x, y in (P1, P2): pole(b, x, y, 0, 2.05, k, 0.026); b.box(x - 0.02, x + 0.02, y - 0.35, y + 0.35, 1.98, 2.02, k.iron)
    pes = [S.cloth('pes_red', '#b8443a', '#efe4d2', 'stripe', 12), S.cloth('pes_blue', '#3f6f92', '#ece6d8', 'stripe', 10), S.cloth('pes_check', '#c9544a', '#f1e9da', 'check', 9), S.cloth('pes_teal', '#4d8a80', '#efe8da', 'stripe', 9)]
    with b.moving(wind=lambda p: 0.7 * min(1.0, max(0.0, 1.92 - p[2]))):
        for (y, off) in ((1.75, 0), (2.35, 1)):
            b.tube([(P1[0] + (P2[0] - P1[0]) * t / 8, y, 2.0 - 0.05 * 4 * (t / 8) * (1 - t / 8)) for t in range(9)], 0.006, k.white, 3)
            for i in range(3 if off == 0 else 2): x = P1[0] + 0.12 + 0.40 * off + i * 0.78; h = 0.92 + 0.10 * ((i * 5 + off) % 3); _cloth2(b, lambda u, v: (x + 0.66 * u, y + 0.045 * math.sin(u * 7 + i * 2) * (1 - v) + 0.02 * math.sin(v * 6), 1.965 - h * (1 - v)), 6, 5, pes[(i + 2 * off) % 4]); b.box(x, x + 0.66, y - 0.012, y + 0.012, 1.955, 1.975, pes[(i + 2 * off) % 4], 'bu')
    KP.potted(b, 6.86, 1.46, 0, 'geranium', 'clay1', 1.25, LOOK, n=12); KP.potted(b, 7.24, 1.32, 0, 'basil', 'clay2', 0.95, LOOK, n=12); KP.potted(b, 0.47, 1.44, 0, 'oleander', 'clay2', 1.35, LOOK, n=12); cat(b, 3.05, 1.55, 0, S.flat('cat_white', '#cfc8bc', 0.9, vary=0.25, dirt=0.1), 190, 1.1, 'lie'); lantern(b, 9.55, 1.72, 1.52, k, 1.1, 1.2, 0.10); kerb_lights(b, np.arange(0.6, w, 2.2), k, y=-1.24 - SHIFT, power=0.38); return done(b, [[0, 0], [w, 0]], 'concrete')


_ttf = {}
def outline(ch, h, font='Barlow-600', steps=4):
    """Contours of one letter as (x, z) points in metres (h = height of the capitals) and its advance width."""
    from fontTools.ttLib import TTFont
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    from fontTools.pens.basePen import decomposeQuadraticSegment
    path = next(f for f in LT._files(font) if LT._has(f, ch))
    if path not in _ttf: _ttf[path] = TTFont(path)
    t = _ttf[path]; gs = t.getGlyphSet(); g = t.getBestCmap()[ord(ch)]; pen = DecomposingRecordingPen(gs); gs[g].draw(pen); k = h / (getattr(t['OS/2'], 'sCapHeight', 0) or 700); out = []; cur = []
    for op, a in pen.value:
        if op == 'moveTo': cur = [a[0]]
        elif op == 'lineTo': cur.append(a[0])
        elif op == 'qCurveTo':
            for c, e in decomposeQuadraticSegment(a): p0 = cur[-1]; cur += [((1 - u) ** 2 * p0[0] + 2 * u * (1 - u) * c[0] + u * u * e[0], (1 - u) ** 2 * p0[1] + 2 * u * (1 - u) * c[1] + u * u * e[1]) for u in (np.arange(steps) + 1) / steps]
        elif op == 'curveTo': p0 = cur[-1]; c, d, e = a; cur += [tuple((1 - u) ** 3 * p0[i] + 3 * u * (1 - u) ** 2 * c[i] + 3 * u * u * (1 - u) * d[i] + u ** 3 * e[i] for i in (0, 1)) for u in (np.arange(steps) + 1) / steps]
        elif op in ('closePath', 'endPath') and cur:
            q = [cur[0]]
            for v in cur[1:]:
                if math.hypot(v[0] - q[-1][0], v[1] - q[-1][1]) > 1e-3: q.append(v)
            if len(q) > 1 and math.hypot(q[0][0] - q[-1][0], q[0][1] - q[-1][1]) < 1e-3: q.pop()
            out.append(np.array(q, float) * k); cur = []
    return out, gs[g].width * k


def _area(p): x, y = p[:, 0], p[:, 1]; return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
def _inside(p, q):
    c = False
    for (x0, y0), (x1, y1) in zip(q, np.roll(q, -1, 0)):
        if (y0 > p[1]) != (y1 > p[1]) and p[0] < (x1 - x0) * (p[1] - y0) / (y1 - y0) + x0: c = not c
    return c


def solid_parts(cs):
    """Contours → polygons without holes (each hole is joined to its outline by a hair-thin slit), counter-clockwise."""
    big = max(cs, key=lambda p: abs(_area(p))); sg = np.sign(_area(big)); outs = [p if _area(p) > 0 else p[::-1] for p in cs if np.sign(_area(p)) == sg]; holes = [p if _area(p) < 0 else p[::-1] for p in cs if np.sign(_area(p)) != sg]; cr = lambda a, c, d: (c[0] - a[0]) * (d[1] - a[1]) - (c[1] - a[1]) * (d[0] - a[0]); res = []
    for o in outs:
        for h in [h for h in holes if _inside(h[0], o)]:
            best = None
            for i in range(len(o)):
                for j in range(len(h)):
                    L = math.hypot(*(o[i] - h[j]))
                    if best is not None and L >= best[0]: continue
                    if any(cr(o[i], h[j], u) * cr(o[i], h[j], v) < -1e-12 and cr(u, v, o[i]) * cr(u, v, h[j]) < -1e-12 for q in (o, h) for u, v in zip(q, np.roll(q, -1, 0))): continue
                    best = (L, i, j)
            _, i, j = best; d = h[j] - o[i]; e = np.array([d[1], -d[0]]) / (np.hypot(*d) + 1e-9) * 3e-4; o = np.vstack([o[:i + 1], h[j:], h[:j], (h[j] + e)[None], (o[i] + e)[None], o[i + 1:]])
        res.append(o)
    return res, outs + holes


def neon_picture(cs, W_, H_, tube, core, face, px=96, off=0.055, sig=0.013, gain=1.0):
    """Face of a channel letter: enamelled sheet with a glass tube running along the outline. cs: contours inside a W_ × H_ metre field."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as nd
    k = 2; w, h = int(W_ * px) * k, int(H_ * px) * k; big = max(cs, key=lambda p: abs(_area(p))); sg = np.sign(_area(big)); im = Image.new('L', (w, h), 0); d = ImageDraw.Draw(im)
    for p in sorted(cs, key=lambda p: -abs(_area(p))): d.polygon([(x * px * k, h - z * px * k) for x, z in p], fill=255 if np.sign(_area(p)) == sg else 0)
    D = nd.distance_transform_edt(np.asarray(im) > 127) / (px * k); a = np.exp(-((D - off) / sig) ** 2); ha = np.exp(-np.abs(D - off) / 0.045); pic = lin(face)[None, None] * 0.30 + lin(tube) * (0.95 * gain * ha)[..., None] + lin(core) * (1.9 * gain * a)[..., None]; pic = pic.reshape(h // k, k, w // k, k, 3).mean((1, 3)); return np.dstack([pic, np.ones(pic.shape[:2])]).astype(np.float32)


def letters(b, text, x, z, h, y, k, side, tube='#ff2f1e', core='#ffb9a2', face='#a01c12', font='Barlow-600', gap=0.12, depth=0.16, name='neon', fit=None, halo=0.8, off=0.055, gain=1.0, sig=0.013):
    """Free-standing neon letters (front in the plane y, lower left corner at x, z). fit: total width, sets the gaps. Returns the width."""
    G_ = [outline(c, h, font) for c in text if c != ' ']; wd = [max(q[:, 0].max() for q in c) - min(q[:, 0].min() for q in c) for c, _ in G_]
    if fit: gap = (fit - sum(wd)) / max(1, len(wd) - 1)
    pos, cs = 0.0, []
    for (c, _), w in zip(G_, wd): lo = min(q[:, 0].min() for q in c); cs.append([q + np.array([pos - lo, 0]) for q in c]); pos += w + gap
    W_ = pos - gap; m0 = 0.02; zl = min(q[:, 1].min() for c in cs for q in c) - m0; zh = max(q[:, 1].max() for c in cs for q in c) + m0; H_ = zh - zl; A = [[q - np.array([-m0, zl]) for q in c] for c in cs]; pic = neon_picture([q for c in A for q in c], W_ + 2 * m0, H_, tube, core, face, off=off, gain=gain, sig=sig)
    mat = shine(name, tube, 1.0, 0.55); mat.f = (lambda q: dict(c=(t := S.sample(pic, q.uv[:, 0], q.uv[:, 1], False, 1.0)[:, :3]) * 0.10, h=np.zeros(q.n, np.float32), paint=0.0, rough=0.35, emit=t)); mat.detail = 1.9
    for c in cs:
        parts, con = solid_parts(c)
        for q in parts:
            P3 = np.column_stack([q[:, 0], np.zeros(len(q)), q[:, 1]])
            for t in ears(P3): b.face([(x + q[i, 0], y, z + q[i, 1]) for i in t], mat, [((q[i, 0] + m0) / (W_ + 2 * m0), (q[i, 1] - zl) / H_) for i in t], 0.5)
        for q in con:
            for (a0, c0), (a1, c1) in zip(q, np.roll(q, -1, 0)): b.quad((x + a1, y, z + c1), (x + a0, y, z + c0), (x + a0, y + depth, z + c0), (x + a1, y + depth, z + c1), side)
        if halo: xs = np.concatenate([q[:, 0] for q in c]); glows(b, x + (xs.min() + xs.max()) / 2, y - 0.05, z + h / 2, round(halo * h, 2), tube)
    return W_


def roofdeck(name, color='#8d8b86', seed=0, px=2.5, py=2.1, wet=0.5):
    """Flat concrete roof: cast panels with tarred joints, repairs, water marks and puddles that mirror the lights."""
    base = C(color)

    def f(q):
        s = seed * 11 + 2; big = q.fbm(0.5, 4, 0.6, s); mid = q.fbm(2.6, 5, 0.62, s + 1); fine = q.fbm(42, 3, 0.6, s + 2); c = sc(mix(base * 0.82, base * 1.12, step(big, 0.3, 0.7)), (0.80 + 0.40 * mid) * (0.94 + 0.12 * fine)); a, e = q.x / px, (q.y + 1.3) / py; c = sc(c, 0.90 + 0.20 * rand(np.floor(a), np.floor(e), seed=s)); d = np.minimum(np.abs(a - np.round(a)) * px, np.abs(e - np.round(e)) * py) + (mid - 0.5) * 0.02; tar = step(d, 0.034, 0.020); h = mid * 0.004 + fine * 0.0008
        r1 = rand(np.floor(q.x / 1.7), np.floor(q.y / 1.3), seed=s + 4); fx, fy = (q.x / 1.7) % 1, (q.y / 1.3) % 1; pt = (r1 > 0.86) * step(np.minimum(np.minimum(fx, 1 - fx), np.minimum(fy, 1 - fy)) + (mid - 0.5) * 0.05, 0.14, 0.16); c = mix(c, sc(C('#4a4a4c'), 0.8 + 0.5 * fine), np.maximum(tar * 0.9, pt * 0.85)); h += tar * 0.004 + pt * 0.003
        c, _ = weather(q, c, 0.5, 0.0, s, '#5f594f'); w = q.fbm(0.62, 4, 0.55, s + 7) + 0.03 * tar; pud = step(w, 0.66 - 0.10 * wet, 0.70 - 0.10 * wet); damp = step(w, 0.46 - 0.10 * wet, 0.70 - 0.10 * wet); c = sc(c, (1 - 0.26 * damp) * (1 - 0.16 * pud)); return dict(c=c, h=h * (1 - pud), paint=0.0, rough=mix(mix(np.full(q.n, 0.88, np.float32), 0.50, damp), 0.16, pud))
    return S.Mat(name, f, avg=base * 0.8, rough=0.8, spec=0.55)


def _screen():
    """Pierced concrete blocks (1960s): quarter circles and a cross bar. 1 high, 2 wide."""
    def dr(d, X, W):
        for i in range(8):
            for j in range(4):
                x, y = i * 0.25, j * 0.25; p, q = X(x, y + 0.25), X(x + 0.25, y); t = int(W(0.028)); d.rectangle((*p, *q), outline=255, width=t); c = X(x + (0.25 if (i + j) % 2 else 0), y + (0.25 if j % 2 else 0)); R = W(0.19); r = W(0.14); d.arc((c[0] - R, c[1] - R, c[0] + R, c[1] + R), 0, 360, fill=255, width=int(R - r))
                d.rectangle((X(x, y)[0], 0, X(x, y)[0] + 1, 1), fill=0)
    return _strokes(144, 72, dr, 0.4)


def mural(name, seed=0, w=300, h=200):
    """Faded soda advert painted on a fire wall."""
    from PIL import ImageDraw
    im = LT.canvas(w, h, '#3f8f93'); d = ImageDraw.Draw(im); cx = w * 0.78
    for i in range(18): a = math.radians(20 * i); d.polygon([(cx, h * 0.5), (cx + 400 * math.cos(a), h * 0.5 + 400 * math.sin(a)), (cx + 400 * math.cos(a + 0.17), h * 0.5 + 400 * math.sin(a + 0.17))], fill='#4b9ea0')
    d.ellipse((cx - 62, h * 0.5 - 62, cx + 62, h * 0.5 + 62), fill='#f1dfb4'); bt = lambda dx, f: d.polygon([(cx - 9 + dx, 34), (cx + 9 + dx, 34), (cx + 10 + dx, 70), (cx + 25 + dx, 98), (cx + 25 + dx, 172), (cx - 25 + dx, 172), (cx - 25 + dx, 98), (cx - 10 + dx, 70)], fill=f); bt(4, '#8a4a2c'); bt(0, '#d9692f'); d.rectangle((cx - 25, 112, cx + 25, 148), fill='#f6ecd2'); d.rectangle((cx - 11, 26, cx + 11, 36), fill='#c33d2e'); d.line((cx - 16, 100, cx - 16, 108), fill='#ffd9a0', width=4); LT.write(im, 'GAZOZ', (cx, 130), 22, '#b5402c')
    LT.write(im, 'BUZ GİBİ', (w * 0.31, h * 0.30), 52, '#f6ecd2', 'BarlowCondensed-700i'); LT.write(im, 'GAZOZ', (w * 0.31, h * 0.60), 92, '#f3d27a', 'BarlowCondensed-800i', stroke=2, stroke_color='#a8412c', max_width=w * 0.56); LT.write(im, 'HER YUDUMDA SERİNLİK', (w * 0.31, h * 0.86), 21, '#f6ecd2', 'BarlowCondensed-600'); m = S.printed(name, LT.art(im), 0.40, 0.9, seed=seed); return m


def roof_neon_10():
    """Block of flats of the 1960s with a cinema below; on the wet concrete roof the steel frame of its neon sign."""
    b = B('roof_neon_10', 105); b.lean = lambda z: z < -3.7; k = RK(105, '#eeebe2', '#e6e2d8', wood='#5a6a6e', under='rubble', lit=0.6); w, F = 10.0, FRONT; steel = S.metal('r105_steel', '#5b656a', 0.45, 105, gloss=0.5); red = S.metal('r105_red', '#7a241c', 0.25, 106, gloss=0.45); cy = S.metal('r105_cyan', '#1f5f68', 0.2, 107, gloss=0.45); con = S.concrete('r105_con', '#a9a59b', 0, 0, 0.55, 105, tint=0.0); k.wall = S.plaster('r105_wall', '#eeebe2', 0.5, 'rubble', 105, tint=True, peel=0.3); deck = OW.underfloor('r105_floor', '#85857f', 105, wet=0.5); k.glass = night_glass('r105_glass', 0.6, 105, k.eye, w=2.24, h=2.6, sill=0.0)
    b.quad((0, -1.30, 0), (w, -1.30, 0), (w, REAR - 0.2, 0), (0, REAR - 0.2, 0), deck, 0.5); edge_strip(b, 0, w, -1.30, 1.65, 0, k.zinc2); b.bevbox(-0.04, w + 0.04, F - 0.12, -1.30, -0.10, 0.055, k.zinc2, 0.02, 'u'); b.box(-0.03, w + 0.03, F - 0.09, F + 0.05, -0.58, -0.10, k.wall, 'bt')
    # front: a grid of loggias with coloured sides
    cols = [S.plaster(f'r105_c{i}', c, 0.35, 'rubble', 7 + i, tint=False, peel=0.3) for i, c in enumerate(('#d8a43a', '#35688f', '#b8492f', '#5c8d72', '#e2dccb'))]; mos = [pavers(f'r105_m{i}', 0.05, pal, '#c9c4b6', 20 + i, 'square', 0.1, 0.4, 0.1, 0.4) for i, pal in enumerate((('#5fa3a8', '#7ab6b6', '#4b8d96', '#a5cdc8', '#3f7f8c'), ('#d9c79c', '#e6d9b6', '#c9b27c', '#efe6cc', '#d2bd8a')))]; scr = carved('r105_scr', _screen(), '#ded9cc', 0.12, 105, '#25231f'); X = [0, 2.5, 5.0, 7.5, 10.0]; zs = (-0.58, -3.55, -6.55, -9.55); D_ = 0.95
    for j in range(3):
        for i in range(4):
            x, z0, z1 = X[i], zs[j + 1], zs[j]; xa, xb, za, zb = x + 0.13, x + 2.37, z0 + 0.24, z1 - (0.10 if j else 0.02); y = F + D_; b.wall(x, x + 2.5, z0, z1, F + 0.0015 * j, [(xa, xb, za, zb, 0)], k.wall, D_, cols[(i * 2 + j * 3) % 5]); rn = float(b.r.random())
            b.quad((xa, y, za), (xb, y, za), (xb, y, zb), (xa, y, zb), k.glass, rn); ym = y - 0.06; m = xa + (0.82 if (i + j) % 2 else 1.42)
            for q0, q1, r0, r1, sk in ((xa, xa + 0.05, za, zb, 'bltu'), (xb - 0.05, xb, za, zb, 'brtu'), (m - 0.03, m + 0.03, za, zb, 'btu'), ((m + xb) / 2 - 0.02, (m + xb) / 2 + 0.02, za + 0.85, zb, 'btu'), (xa, xb, zb - 0.06, zb, 'btlr'), (xa, xb, zb - 0.50, zb - 0.45, 'blr')): b.box(q0, q1, ym, y, r0, r1, k.sash, sk)
            b.box(m + 0.03, xb - 0.05, ym + 0.01, y, za, za + 0.85, cols[4], 'blr'); kind = (i + 2 * j) % 3; f = F + 0.02
            if kind == 0: b.box(xa, xb, f, f + 0.10, za, za + 0.86, mos[(i + j) % 2], 'blru'); b.box(xa, xb, f - 0.03, f + 0.13, za + 0.86, za + 0.93, k.trim, 'blr')
            elif kind == 1: [ornament(b, xa + (xb - xa) * q / 2 + 0.01, xa + (xb - xa) * (q + 1) / 2 - 0.01, za, za + 0.86, f, scr) for q in (0, 1)]; b.box(xa, xb, f - 0.03, f + 0.13, za + 0.86, za + 0.93, k.trim, 'blr')
            else: iron_rail(b, (xa, f), (xb, f), za, k, 0.95, 0.135, False)
            if j < 2:
                q = b.r.random()
                if (i + j) % 3 == 0: H.foliage(b, xa + 0.32, f + 0.35, za + 1.02, 0.26, k, 20, int(q * 2.9)); H.foliage(b, xa + 0.62, f + 0.30, za + 0.95, 0.20, k, 14)
                elif (i + j) % 3 == 1: washing(b, (xa + 0.1, f + 0.35, zb - 0.25), (xb - 0.1, f + 0.35, zb - 0.25), k, ('towel', 'shirt', 'socks'), int(q * 99), 0.03)
                else: chair(b, xb - 0.45, f + 0.50, za, 150, k.door); H.pot_plant(b, xa + 0.30, f + 0.35, za, k, 1.5)
    # cinema at street level
    b.wall(0, w, DOWN, zs[3], F + 0.006, [(0.5, 9.5, DOWN, -9.95, 0)], k.wall, 0.8, con); y = F + 0.8; gl = night_glass('r105_foyer', 1.0, 5, k.eye, w=3.0, h=3.0, sill=0.0, shop=True, power=1.8); [b.quad((a, y, DOWN), (a + 3, y, DOWN), (a + 3, y, -9.95), (a, y, -9.95), gl, 0.2 + 0.31 * i) for i, a in enumerate((0.5, 3.5, 6.5))]; [b.box(a - 0.04, a + 0.04, y - 0.07, y, DOWN, -9.95, steel, 'btu') for a in np.linspace(0.54, 9.46, 10)]
    cb = sign('r105_marq', 'BU GECE:  AY IŞIĞI', 512, 70, '#fbf0d2', '#33241c', 'BarlowCondensed-700', emit=0.42, age=0.0, size=0.74); b.box(0.7, 9.3, F - 1.25, F, -10.55, -10.03, k.wall, 'bf'); ornament(b, 0.7, 9.3, -10.55, -10.03, F - 1.25, cb); b.light(1.0, F - 0.7, -10.9, '#ffc27a', 9.0, 0.15, to=(9.0, F - 0.7, -10.9))
    side_walls(b, w, k, [], cut=(-5.2, -9.0))
    with left_wall(b): ornament(b, 0.55, 5.85, -4.65, -1.10, -0.004, mural('r105_mural', 3)); arm_lamps(b, 0.55, 5.85, -1.02, 0, k, 3, 2.6); b.tube([(6.15, -0.06, -0.4), (6.15, -0.06, DOWN)], 0.05, k.zinc, 6); H.ac_unit(b, 1.0, 0, -6.2, k); H.sash_window(b, 3.2, -6.9, 0.7, 0.9, -0.02, k, hood='none', frame=0.06)
    kerb_lights(b, np.arange(0.7, w, 2.15), k, y=-1.30, power=0.38)
    on_roof(b)
    # the sign
    yl = 2.62; z0 = 0.98; h = 1.30; xs = 1.55; fit = 6.45; letters(b, 'SİNEMA', xs, z0, h, yl, k, red, fit=fit, name='r105_neon', halo=0.75, off=0.058); letters(b, 'ÇATI', xs + 0.02, 2.80, 0.46, yl + 0.02, k, cy, '#22b4e6', '#bff4ff', '#0f4a58', 'BarlowCondensed-700', name='r105_neon2', fit=1.45, halo=0.7, off=0.060, depth=0.10, gain=0.62, sig=0.012)
    for x in (1.25, 3.05, 4.85, 6.65, 8.30): b.box(x - 0.04, x + 0.04, yl + 0.20, yl + 0.28, 0.0, 3.08, steel, 'bu'); b.tube([(x, yl + 0.26, 2.35), (x, yl + 1.42, 0.05)], 0.030, steel, 5); b.tube([(x, yl + 0.26, 1.15), (x, yl + 0.85, 1.19)], 0.018, steel, 4); b.bevbox(x - 0.17, x + 0.17, yl + 0.06, yl + 0.42, 0, 0.16, con, 0.02, 'b'); b.bevbox(x - 0.15, x + 0.15, yl + 1.28, yl + 1.58, 0, 0.12, con, 0.02, 'b')
    for z in (0.62, 0.90, 2.40, 2.72, 3.05): b.box(1.10, 8.45, yl + 0.16, yl + 0.21, z - 0.025, z + 0.025, steel, 'b')
    for x0, x1 in ((1.25, 3.05), (6.65, 8.30)): b.tube([(x0, yl + 0.24, 0.62), (x1, yl + 0.24, 2.40)], 0.014, steel, 4); b.tube([(x0, yl + 0.24, 2.40), (x1, yl + 0.24, 0.62)], 0.014, steel, 4)
    b.light(xs + 0.1, yl - 0.32, 1.60, '#ff3a26', 7.5, 0.22, to=(xs + fit - 0.1, yl - 0.32, 1.60)); b.light(xs, yl - 0.25, 3.0, '#45d3ff', 0.9, 0.10, to=(xs + 1.7, yl - 0.25, 3.0))
    # arrow with running lights: over the word and down, "this way"
    ar = S.metal('r105_arrow', '#d6962a', 0.25, 108, gloss=0.4); cxa, R_, zt = 8.30, 0.72, 3.02; path = [(4.35, zt)] + [(4.35 + (cxa - 4.35) * i / 4, zt) for i in range(1, 5)] + [(cxa + R_ * math.sin(t), zt - R_ + R_ * math.cos(t)) for t in np.radians((18, 36, 54, 72, 90))] + [(cxa + R_, 1.70)]; hw = 0.115; nr = []
    for i, p in enumerate(path): a = path[max(0, i - 1)]; c = path[min(len(path) - 1, i + 1)]; d = np.array([c[0] - a[0], c[1] - a[1]]); d /= np.hypot(*d); nr.append(np.array([-d[1], d[0]]))
    up = [np.array(p) + n * hw for p, n in zip(path, nr)]; lo = [np.array(p) - n * hw for p, n in zip(path, nr)]; ya, yb = yl - 0.02, yl + 0.10
    for i in range(len(path) - 1): u0, u1, l0, l1 = up[i], up[i + 1], lo[i], lo[i + 1]; b.quad((l0[0], ya, l0[1]), (l1[0], ya, l1[1]), (u1[0], ya, u1[1]), (u0[0], ya, u0[1]), ar); b.quad((u0[0], ya, u0[1]), (u1[0], ya, u1[1]), (u1[0], yb, u1[1]), (u0[0], yb, u0[1]), ar); b.quad((l1[0], ya, l1[1]), (l0[0], ya, l0[1]), (l0[0], yb, l0[1]), (l1[0], yb, l1[1]), ar)
    xc = cxa + R_; b.quad((4.35, yb, zt - hw), (4.35, ya, zt - hw), (4.35, ya, zt + hw), (4.35, yb, zt + hw), ar); b.prism([(xc, 1.02), (xc + 0.42, 1.72), (xc - 0.42, 1.72)], ya, yb, ar, caps='near'); n = 27; S_ = np.concatenate([[0], np.cumsum([math.dist(p, q) for p, q in zip(path, path[1:])])]); pts = [(float(np.interp(t, S_, [p[0] for p in path])), float(np.interp(t, S_, [p[1] for p in path]))) for t in np.linspace(0.12, S_[-1] - 0.02, n)] + [(xc, 1.18), (xc - 0.15, 1.40), (xc + 0.15, 1.40), (xc - 0.28, 1.61), (xc + 0.28, 1.61), (xc, 1.55)]
    for i, (x, z) in enumerate(pts):
        with b.at(x=x, y=ya, z=z, rx=90): b.lathe([(0.040, 0.0), (0.036, 0.045), (0, 0.075)], k.bulb, 5)
        if i % 4 == 1: glows(b, x, ya - 0.06, z, 0.20, '#ffd596')
    b.light(4.6, yl - 0.18, zt - 0.02, '#ffcd8a', 2.0, 0.08, to=(cxa, yl - 0.18, zt - 0.02)); b.light(xc, yl - 0.22, 2.3, '#ffcd8a', 0.8, 0.08, to=(xc, yl - 0.18, 1.2)); b.box(xc - 0.03, xc + 0.03, yl + 0.12, yl + 0.18, 0, 2.3, steel, 'bu')
    for x in (2.2, 5.6): b.bevbox(x, x + 0.42, yl + 0.22, yl + 0.42, 0.30, 0.56, k.grey, 0.015, ''); b.tube([(x + 0.2, yl + 0.32, 0.3), (x + 0.25, yl + 0.32, 0.03), (x + 1.3, yl + 0.36, 0.03)], 0.014, k.cable, 4)
    # behind it: lift house, air conditioning, vents, railing
    x0, x1, y0, hh = 7.05, 9.70, 3.75, 2.45; b.wall(x0, x1, 0, hh, y0, [(7.35, 8.15, 0.02, 1.98, 0), (8.60, 9.35, 1.25, 1.85, 0)], con, 0.14, con); b.box(7.35, 8.15, y0 + 0.08, y0 + 0.13, 0.02, 1.98, k.door, 'b'); [b.box(7.45, 8.05, y0 + 0.055, y0 + 0.08, 0.35 + 0.09 * i, 0.39 + 0.09 * i, k.door, 'b') for i in range(6)]; b.quad((8.60, y0 + 0.10, 1.25), (9.35, y0 + 0.10, 1.25), (9.35, y0 + 0.10, 1.85), (8.60, y0 + 0.10, 1.85), night_glass('r105_lift', 1.0, 3, k.eye, sill=1.2, h=0.6, w=0.75, shop=True), 0.3); b.box(x0 - 0.08, x1 + 0.08, y0 - 0.12, BACK, hh, hh + 0.12, con, 'b')
    with b.at(x=x0, y=BACK - 0.05, rot=-90): b.wall(0, BACK - 0.05 - y0, 0, hh, 0, [], con)
    with BB.own(b, 27), b.at(x=x1, y=y0, rot=90): b.wall(0, BACK - 0.05 - y0, 0, hh, 0, [], con)
    b.lathe([(0.05, 0), (0.09, 0.03), (0.07, 0.12), (0, 0.14)], k.glow, 8, 7.75, y0 - 0.08, 2.10); b.light(7.75, y0 - 0.25, 2.05, '#ffd9a0', 0.8, 0.08); glows(b, 7.75, y0 - 0.12, 2.16, 0.28)
    for x, y in ((0.55, 3.75), (1.65, 3.95)): b.bevbox(x, x + 0.92, y, y + 0.72, 0.10, 0.98, k.white, 0.02, 'b'); b.lathe([(0.34, 0.98), (0.34, 1.03), (0.29, 1.03), (0.29, 0.99), (0, 0.99)], k.dark, 14, x + 0.46, y + 0.36, 0); [b.box(x + 0.06, x + 0.86, y - 0.012, y, 0.20 + 0.11 * i, 0.25 + 0.11 * i, k.grey, 'b') for i in range(6)]; b.box(x + 0.06, x + 0.86, y + 0.05, y + 0.12, 0, 0.10, steel)
    for x, y, r in ((3.35, 4.35, 0.20), (3.95, 4.05, 0.15), (6.35, 4.45, 0.22)): b.lathe([(r * 0.62, 0), (r * 0.62, 0.45), (r, 0.47), (r * 1.05, 0.55), (r * 0.6, 0.68), (0, 0.72)], k.zinc, 10, x, y, 0)
    b.box(0, w, BACK - 0.22, BACK, -0.05, 0.30, con, 'bu'); [b.box(x, x + 0.16, 1.15, BACK - 0.22, -0.05, 0.30, con, 'bu') for x in (0.0, w - 0.16)]
    for (p, q) in (((0.08, 1.25), (0.08, BACK - 0.10)), ((0.08, BACK - 0.10), (w - 0.08, BACK - 0.10)), ((w - 0.08, BACK - 0.10), (w - 0.08, 1.25))):
        n = max(1, round(math.dist(p, q) / 1.6)); [b.tube([(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n, 0.28), (p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n, 1.05)], 0.018, steel, 4) for i in range(n + 1)]; [b.tube([(*p, z), (*q, z)], 0.016, steel, 4) for z in (0.68, 1.05)]
    antenna(b, 7.5, 4.4, hh + 0.1, k, 1.9, rot=30); tin(b, 0.60, 1.42, 0, k, 1.0, 1); tin(b, 0.95, 1.35, 0, k, 0.9, 4); return done(b, [[0, 0], [w, 0]], 'concrete', (0.85, 0.55))


def tinsheet(name, seed=0, lx=2.05, ly=0.96, dx=0.0):
    """Patchwork of old corrugated sheets (the waves are geometry): bare, rusty and painted ones, laps, nails with rust runs. Runs along x."""
    pal = np.array([lin(x) for x in ('#a3a49f', '#94958f', '#b2b2ab', '#a8a79f', '#8b8379', '#9c9d97', '#6f8f88', '#97695a', '#bab8b0', '#8f908b')])

    def f(q):
        s = seed * 31 + 9; j = np.floor((q.y + 0.31) / ly); off = rand(j, seed=s) * 0.9; a = (q.x + dx) / lx + off; i = np.floor(a); r, r2, r3 = rand(i, j, seed=s + 1), rand(i, j, seed=s + 2), rand(i, j, seed=s + 3); fx = (a - i) * lx; fy = q.y + 0.31 - j * ly; n = q.fbm(5, 5, 0.65, s + 4); big = q.fbm(0.9, 4, 0.6, s + 5); fi = q.fbm(60, 2, 0.5, s + 6); run = q.fbm((0.5, 8, 8), 4, 0.62, s + 7); c = pal[(r * len(pal) * 0.999).astype(int)]; painted = np.isin((r * len(pal) * 0.999).astype(int), (6, 7)); c = sc(c, (0.80 + 0.30 * r2) * (0.80 + 0.36 * n) * (0.94 + 0.12 * fi)); c = mix(c, sat(c, 0.6, 1.25), step(big, 0.52, 0.74) * 0.5)
        e = np.minimum(lx - fx, np.minimum(fy, ly - fy) * 1.4); t = 0.55 * n + 0.45 * run + 0.22 * step(e, 0.16, 0.0) + 0.16 * r3 * r3 + q.ao * 0.06; t0 = 0.70 - 0.05 * painted; k = step(t, t0, t0 + 0.07); halo = step(t, t0 - 0.10, t0 + 0.02); rc = mix(C('#4f2714'), C('#a2572a'), step(0.5 * fi + 0.5 * n, 0.34, 0.66)); c = mix(c, c * C('#c08a5e'), halo * 0.6); c = mix(c, rc, k * 0.92)
        lap = step(fx, 0.030, 0.0) + 0.6 * step(np.minimum(fy, ly - fy), 0.012, 0.0); c = sc(c, 1 - 0.55 * np.clip(lap, 0, 1)); nx, ny = (q.x + 0.35) % 0.70 - 0.35, (q.y + 0.24) % 0.48 - 0.24; d = np.hypot(nx, ny); nail = step(d, 0.020, 0.012); streak = step(np.abs(ny), 0.018, 0.004) * step(nx, 0.0, 0.02) * step(nx, 0.30, 0.02) * step(n, 0.35, 0.55); c = mix(c, rc, streak * 0.55); c = mix(c, C('#2c2a29'), nail * 0.8); c, _ = weather(q, c, 0.4, 0.0, s); return dict(c=c, h=fi * 0.0004 + nail * 0.004 - lap * 0.002, paint=0.0, rough=mix(np.full(q.n, 0.46, np.float32), 0.92, np.maximum(k, halo * 0.4)))
    return S.Mat(name, f, avg=pal.mean(0) * 0.85, rough=0.5, spec=0.55)


def corrugated(b, x0, z0, x1, z1, y0, y1, m, pitch=0.18, depth=0.045, seg=4):
    """Corrugated sheet with waves along x; a crest runs exactly along y = 0 from (x0, z0) to (x1, z1)."""
    n0, n1 = math.floor(y0 / pitch * seg), math.ceil(y1 / pitch * seg); sid = b._sid(); g = [(i * pitch / seg, -depth * (0.5 - 0.5 * math.cos(2 * math.pi * i / seg))) for i in range(n0, n1 + 1)]
    for (a, da), (c, dc) in zip(g, g[1:]): b.quad((x0, a, z0 + da), (x1, a, z1 + da), (x1, c, z1 + dc), (x0, c, z0 + dc), m, 0.5, sid)
    return g


def pigeon(b, x, y, z, rot=0, kind=0, s=1.0):
    """Pigeon standing at (x, y, z), looking along +x."""
    a, c = (('#8a94a1', '#4d5866'), ('#d6d0c5', '#aaa398'), ('#7d6153', '#51403a'))[kind % 3]; m, d = S.flat(f'pig{kind % 3}', a, 0.85, 0.22, dirt=0), S.flat(f'pigd{kind % 3}', c, 0.8, 0.1, dirt=0)
    with b.at(x=x, y=y, z=z, rot=rot, scale=s):
        with b.at(z=0.120, ry=-16): b.blob(0, 0, 0, 0.125, 0.064, 0.066, m, 3 + kind, 0.02, 8, 5); b.face([(-0.10, 0.030, 0.020), (-0.215, 0.036, 0.006), (-0.215, -0.036, 0.006), (-0.10, -0.030, 0.020)], d); [b.face([(0.055, 0.060 * q, 0.030), (-0.03, 0.066 * q, 0.036), (-0.165, 0.028 * q, 0.012), (-0.05, 0.068 * q, -0.022)], d, flip=q > 0) for q in (-1, 1)]
        b.tube([(0.080, 0, 0.140), (0.108, 0, 0.205)], [0.046, 0.030], d, 6); b.blob(0.115, 0, 0.222, 0.034, 0.029, 0.031, d, 5, 0.02, 6, 4); b.face([(0.143, 0.009, 0.224), (0.143, -0.009, 0.224), (0.176, 0, 0.212)], S.flat('beak', '#c9b9a4', 0.6), flip=False); [b.tube([(0.01, 0.022 * q, 0.07), (0.015, 0.022 * q, 0.0)], 0.006, S.flat('pfoot', '#b0584c', 0.7), 3) for q in (-1, 1)]


def pigeon_loft(b, x, y, z, k, w=1.75, d=1.05, h=1.42, birds=True, power=0.9):
    """Pigeon house of boards: slatted front, two rows of nest holes, landing board, tin roof. (x, y): front left corner."""
    bl, wt = S.paintwood('loft_blue', '#3f7d92', 'v', 0.11, 0.6, 31, tint=0.0), S.paintwood('loft_white', '#e6dfd0', 'v', 0.0, 0.55, 32, tint=0.0); x1, y1, zb = x + w, y + d, z + 0.34; tn = tinsheet('loft_tin', 33, 1.3, 0.9)
    for px in (x + 0.03, x1 - 0.09):
        for py in (y + 0.03, y1 - 0.09): b.box(px, px + 0.06, py, py + 0.06, z - 0.12, zb, k.wood, 'tu')
    b.box(x, x1, y, y1, zb, zb + 0.05, k.woodh, 'b'); xs = x + w * 0.52; b.quad((x, y1 - 0.02, zb), (x1, y1 - 0.02, zb), (x1, y1 - 0.02, z + h + 0.1), (x, y1 - 0.02, z + h + 0.1), k.woodh)
    with b.at(x=x, y=y1, rot=-90): b.quad((0, 0, zb), (d, 0, zb), (d, 0, z + h - 0.02), (0, 0, z + h + 0.16), bl)
    with b.at(x=x1, y=y, rot=90): b.quad((0, 0, zb), (d, 0, zb), (d, 0, z + h + 0.16), (0, 0, z + h - 0.02), bl)
    b.quad((xs, y + 0.02, zb), (xs, y1, zb), (xs, y1, z + h + 0.1), (xs, y + 0.02, z + h), k.woodh)
    with BB.own(b, 29): b.quad((xs - 0.01, y1, zb), (xs - 0.01, y + 0.02, zb), (xs - 0.01, y + 0.02, z + h), (xs - 0.01, y1, z + h + 0.1), k.woodh); b.quad((x + 0.02, y + 0.02, zb), (x + 0.02, y1, zb), (x + 0.02, y1, z + h + 0.1), (x + 0.02, y + 0.02, z + h), k.woodh); b.quad((x, y1, z + h + 0.12), (x1, y1, z + h + 0.12), (x1, y, z + h - 0.01), (x, y, z + h - 0.01), k.woodh)
    for i in range(int((xs - x) / 0.085)): a = x + 0.05 + i * 0.085; b.quad((a, y, zb + 0.05), (a + 0.022, y, zb + 0.05), (a + 0.022, y, z + h - 0.05), (a, y, z + h - 0.05), wt)              # slats, perches, lamp behind
    for zz, yy in ((zb + 0.36, y + 0.35), (zb + 0.68, y + 0.62)): b.tube([(x + 0.02, yy, zz), (xs, yy, zz)], 0.016, k.woodh, 4)
    b.box(x, xs + 0.02, y - 0.015, y + 0.03, z + h - 0.10, z + h - 0.02, bl, 'b'); b.box(x, xs + 0.02, y - 0.015, y + 0.03, zb + 0.02, zb + 0.12, bl, 'b'); b.box(x, x + 0.06, y - 0.015, y + 0.03, zb, z + h - 0.02, bl, 'b'); ho = []
    for r in range(2):
        for i in range(2): a = xs + 0.10 + i * (x1 - xs - 0.12) / 2; ho.append((a, a + 0.24, zb + 0.12 + 0.47 * r, zb + 0.44 + 0.47 * r, 0.12))
    b.wall(xs, x1, zb + 0.05, z + h - 0.02, y, ho, wt, 0.08, bl); b.quad((xs, y + 0.08, zb), (x1, y + 0.08, zb), (x1, y + 0.08, z + h), (xs, y + 0.08, z + h), k.dark)
    for r in range(2): b.bevbox(xs, x1 + 0.04, y - 0.18, y, zb + 0.05 + 0.47 * r, zb + 0.09 + 0.47 * r, bl, 0.008, 'b')
    n = 11; q = [(y - 0.16 + (d + 0.26) * i / (2 * n), 0.018 * (i % 2)) for i in range(2 * n + 1)]; rz = lambda yy: z + h + 0.02 + 0.17 * (yy - y) / d
    for (a, da), (c, dc) in zip(q, q[1:]): b.quad((x - 0.10, a, rz(a) - da), (x1 + 0.10, a, rz(a) - da), (x1 + 0.10, c, rz(c) - dc), (x - 0.10, c, rz(c) - dc), tn, 0.5)
    b.box(x - 0.10, x1 + 0.10, y - 0.17, y - 0.14, rz(y) - 0.08, rz(y) - 0.02, k.woodh, 'bt'); b.light((x + xs) / 2, y + 0.45, z + h - 0.25, '#ffc27a', power, 0.05); b.lathe([(0, -0.05), (0.035, -0.02), (0, 0.03)], k.bulb, 6, (x + xs) / 2, y + 0.45, z + h - 0.20)
    if birds: pigeon(b, x + 0.35, y + 0.35, zb + 0.375, 20, 1); pigeon(b, x + 0.68, y + 0.62, zb + 0.695, 200, 0); pigeon(b, xs + 0.24, y - 0.09, zb + 0.09, -70, 0); pigeon(b, x1 - 0.22, y - 0.09, zb + 0.56, -100, 2); pigeon(b, x + 0.55, y + 0.30, rz(y + 0.30), 160, 0); pigeon(b, x + 0.95, y + 0.12, rz(y + 0.12), 15, 1)


def tyre(b, x, y, z, m, s=1.0, tilt=0.0):
    with b.at(x=x, y=y, z=z, ry=tilt, scale=s): b.lathe([(0.19, 0.045), (0.27, 0.0), (0.325, 0.03), (0.335, 0.08), (0.325, 0.135), (0.27, 0.165), (0.19, 0.125), (0.19, 0.045)], m, 16)


def stove_pipe(b, x, y, z, k, h=1.5, r=0.075):
    """Tin chimney with an elbow, a cap and a wire stay."""
    ru = S.metal('pipe', '#6d7376', 0.75, 41, gloss=0.55, bare=True); b.tube([(x, y, z - 0.1), (x, y, z + h * 0.45), (x + 0.10, y, z + h * 0.52), (x + 0.10, y, z + h)], r, ru, 10); b.lathe([(r * 2.3, 0), (r * 2.35, 0.02), (r * 0.9, 0.14), (0, 0.17)], ru, 10, x + 0.10, y, z + h + 0.09)
    for i in range(3): a = 2.1 * i; b.box(x + 0.10 + r * math.cos(a) - 0.006, x + 0.10 + r * math.cos(a) + 0.006, y + r * math.sin(a) - 0.006, y + r * math.sin(a) + 0.006, z + h - 0.02, z + h + 0.11, ru)
    for zz in (0.36, 0.80): b.lathe([(r + 0.010, 0), (r + 0.016, 0.015), (r + 0.010, 0.03)], ru, 10, x + (0.10 if zz > 0.5 else 0), y, z + h * zz)


def roof_tin_6():
    """Weathered timber house under a patched tin roof that falls gently to the right; pigeons, an attic window and too many antennas."""
    b = B('roof_tin_6', 61); b.lean = lambda z: z < -3.7; k = RK(61, '#eae5d8', '#e9e1cf', wood='#4d3d33', under='rubble'); w, F = 6.0, FRONT; sl = -0.075; zl = lambda x: sl * x; k.trim = S.paintwood('r61_trim', '#e9e0cc', 'v', 0, 0.42, 61, tint=0.0); k.wall = S.paintwood('r61_wall', '#ebe6da', 'u', 0.155, 0.40, 62, tint=1.0, lap=True); k.plain = S.paintwood('r61_side', '#cdc5b5', 'u', 0.19, 0.70, 63, tint=0.7, lap=True); gray = S.wood('r61_gray', '#7f7668', 'u', 0, 0.9, 64); base = S.stone('r61_base', 'rubble', ('#a89d8b', '#8e8474', '#bcb19d', '#7e7668'), size=0.36, seed=61, dirt=0.6); tn = OW.tin('r61_tin', 61, detail=2.3); OW.sheets(b, -0.14, w + 0.14, zl, -1.60, REAR - 0.02, tn, OW.tin('r61_tin2', 61, detail=0.80), seed=5, round_=8); OW.edge_fill(b, -0.118, zl, -1.60, REAR - 0.02, k.dark, seg=8); OW.screws(b, [-0.08 + 0.95 * i for i in range(7)] + [w + 0.06], zl, -8, 12, S.metal('r61_screw', '#8d9294', 0.35, 62, gloss=0.6, bare=True)); Q_ = lambda x, y, d: (x, y, zl(x) - d)
    b.quad(Q_(-0.14, -1.655, 0.20), Q_(w + 0.14, -1.655, 0.20), Q_(w + 0.14, -1.655, -0.010), Q_(-0.14, -1.655, -0.010), gray); b.quad(Q_(-0.14, -1.655, -0.010), Q_(w + 0.14, -1.655, -0.010), Q_(w + 0.14, -1.60, -0.010), Q_(-0.14, -1.60, -0.010), gray); b.quad(Q_(-0.12, F + 0.1, 0.20), Q_(w + 0.12, F + 0.1, 0.20), Q_(w + 0.12, -1.655, 0.20), Q_(-0.12, -1.655, 0.20), k.soffit)
    for x, fl, q in ((-0.12, True, 0.05), (w + 0.12, False, 0.0)): b.face([Q_(x, -1.655, 0.20), Q_(x, REAR, 0.20), Q_(x, REAR, q), Q_(x, -1.655, q)], gray, flip=fl)
    with BB.own(b, 29): b.face([Q_(w + 0.117, -1.655, 0.06), Q_(w + 0.117, REAR, 0.06), Q_(w + 0.117, REAR, 0.0), Q_(w + 0.117, -1.655, 0.0)], gray, flip=True)          # the back of the board at the far end: one looks at it over the valleys of the sheet while jumping off
    n = 21; d = (w + 0.2) / n                                                  # carved board under the eaves
    for i in range(n): a = -0.10 + i * d; b.face([Q_(a, -1.662, 0.24), (a + d * 0.18, -1.662, zl(a) - 0.33), (a + d * 0.5, -1.662, zl(a + d / 2) - 0.39), (a + d * 0.82, -1.662, zl(a + d) - 0.33), Q_(a + d, -1.662, 0.24), Q_(a + d, -1.662, 0.17), Q_(a, -1.662, 0.17)], k.trim, rnd=0.5)
    with BB.own(b, 28): [b.quad(Q_(u, REAR, 0.20), Q_(v, REAR, 0.20), Q_(v, F + 0.1, 0.20), Q_(u, F + 0.1, 0.20), k.soffit) for u, v in ((-0.12, 0.10), (w - 0.10, w + 0.12))]
    # timber front: a two-storey bay on struts, sash windows, stone base
    zs = (-0.86, -3.70, -6.55, -9.35, DOWN); hs = [[], [], [], []]; x0, x1 = 0.10, w - 0.10; b.face([(x0, F, -0.86), (x1, F, -0.86), Q_(x1, F, 0.18), Q_(x0, F, 0.18)], k.wall, rnd=0.5)
    BB.cumba(b, 1.55, 4.45, zs[2] - 0.05, -0.74, k, 0.72, 2, 3, y=F, hood='flat', roof=False, flowers=True)
    b.box(1.45, 4.55, F - 0.82, F, -0.80, -0.70, k.trim, 'b'); b.quad((1.42, F - 0.86, -0.705), (4.58, F - 0.86, -0.705), (4.58, F, -0.60), (1.42, F, -0.60), k.zinc)
    for i in range(3):
        for x in (0.42, 4.93): hs[i].append(H.sash_window(b, x, zs[i + 1] + 0.80, 0.68, 1.55, F, k, hood='flat', shutters=k.door if i != 1 else None, open_=0.4 if x > 2 and i == 0 else 0))
    hs[2].append(H.sash_window(b, 2.55, zs[3] + 0.75, 0.90, 1.55, F, k, hood='flat', shutters=k.door)); hs[3] += [H.door(b, 1.0, DOWN + 0.3, 1.15, 2.35, F, k, lamp=False), H.sash_window(b, 3.4, DOWN + 1.2, 0.8, 1.1, F, k, hood='none', grille=True), H.sash_window(b, 4.75, DOWN + 1.2, 0.8, 1.1, F, k, hood='none', grille=True)]
    for i in range(4): floor_wall(b, x0, x1, zs[i + 1], zs[i], hs[i], base if i == 3 else k.wall, k.trim, i, 0.14)
    for i in range(1, 4): b.box(x0, x1, F - 0.035, F, zs[i] - 0.10, zs[i] + 0.10, k.trim, 'bt'); b.box(x0, x1, F - 0.06, F, zs[i] + 0.10, zs[i] + 0.13, k.trim, 'b')
    for x in (x0, x1 - 0.16): b.box(x, x + 0.16, F - 0.030, F, zs[3], -0.40, k.trim, 'btu')
    street_lamp(b, 2.75, F, -9.55, k, 4.2)
    with b.at(x=x0):
        with left_wall(b): sh = [H.sash_window(b, 4.4, -3.0, 0.75, 1.4, 0, k, hood='flat', frame=0.09), H.sash_window(b, 1.7, -3.0, 0.75, 1.4, 0, k, hood='flat', frame=0.09, shutters=k.door), H.sash_window(b, 4.4, -7.5, 0.75, 1.4, 0, k, hood='flat', frame=0.09)]; b.quad((0, 0, -0.55), (REAR - F, 0, -0.55), (REAR - F, 0, -0.10), (0, 0, -0.10), k.plain); b.tube([(5.95, -0.07, -0.3), (5.95, -0.07, DOWN)], 0.045, k.zinc, 6); wall_lantern(b, 3.60, -1.50, k, power=2.0); H.ac_unit(b, 3.05, 0, -3.6, k); H.cables(b, 0, 6.2, 0, -4.2, k, 2, 4)
        side_walls(b, w - 0.2, k, sh, top=-0.55)
    on_roof(b)
    at_ = lambda x: zl(x) + 0.02; P_ = ((0.22, 1.42), (2.95, 1.55), (5.72, 1.42))                 # work lights: bulbs on three poles along the lane
    for x, y in P_: b.tube([(x, y, at_(x) - 0.03), (x, y, at_(x) + 2.12)], 0.022, k.zinc, 5); b.lathe([(0.085, 0), (0.085, 0.025), (0.03, 0.05)], k.zinc, 6, x, y, at_(x) + 0.01)
    for (xa, ya), (xc, yc) in zip(P_, P_[1:]): bulbs(b, (xa, ya, at_(xa) + 2.08), (xc, yc, at_(xc) + 2.08), 6, k, 0.20, 0.62)
    # on the sheets
    at_ = lambda x: zl(x); pigeon_loft(b, 3.55, 2.55, at_(4.4), k); at_ic = night_glass('r61_attic', 1.0, 11, k.eye, sill=0.9, h=0.95, w=0.9); dormer(b, 1.28, 2.35, zl, 1.36, 0.98, k, tinsheet('r61_dorm', 65, 1.6, 1.2), at_ic, wall=S.paintwood('r61_dw', '#d9d0bd', 'u', 0.15, 0.48, 66, tint=0.0, lap=True), rise=0.36, rn=0.271)
    stove_pipe(b, 2.55, 3.30, at_(2.55), k, 1.75); rb = S.flat('rubber', '#26262a', 0.85, 0.2, dirt=0.6); tyre(b, 2.62, 1.75, at_(2.62) + 0.01, rb, 1.0, 4); tyre(b, 5.45, 1.50, at_(5.45) + 0.01, rb, 0.92, 4); tyre(b, 2.68, 1.79, at_(2.68) + 0.17, rb, 0.85, 7); br = S.brick('r61_loose', '#a8644c', '#8a4d3b', seed=9, w=0.4, h=0.2)
    for x, y, r in ((0.35, 1.55, 12), (0.52, 1.62, -20), (3.15, 2.25, 40), (5.75, 2.9, 5), (3.42, 1.42, -8)):
        with b.at(x=x, y=y, z=at_(x), rot=r): b.bevbox(-0.11, 0.11, -0.055, 0.055, 0, 0.072, br, 0.008)
    with b.at(x=2.05, y=4.55, z=at_(2.05), ry=6, rx=-3): antenna(b, 0, 0, 0, k, 2.6, 6, 0.50, 25)
    antenna(b, 5.75, 4.4, at_(5.7), k, 1.9, 4, 0.40, 160)
    with b.moving(wind=lambda p: 0.7 * min(1.0, max(0.0, 1.45 - p[2]))): washing(b, (2.02, 3.0, 1.22), (3.50, 3.0, 1.26), k, ('towel', 'shirt'), 12, 0.05)
    cat(b, 3.28, 1.50, at_(3.28), S.flat('cat_grey', '#a39c92', 0.9, vary=0.25, dirt=0), 12, 1.1); tin(b, 0.42, 2.05, at_(0.42), k, 0.95, 0); bb = S.flat('barrel', '#2d6a9c', 0.45, 0.15, spec=0.6); b.box(5.42, 5.98, 3.55, 4.11, at_(5.7) - 0.1, at_(5.7) + 0.12, gray, 'u'); b.lathe([(0.27, 0), (0.29, 0.05), (0.29, 0.27), (0.305, 0.29), (0.29, 0.31), (0.29, 0.55), (0.305, 0.57), (0.29, 0.59), (0.28, 0.84), (0.25, 0.86), (0.25, 0.84), (0, 0.84)], bb, 14, 5.70, 3.83, at_(5.7) + 0.12); return done(b, [[0, 0], [w, round(zl(w), 3)]], 'metal', (0.65, 0.45))


# ---------------------------------------------------------------------------------------------------- 2. houses in the background
class GK(SK):
    """The stone kit for houses that stand on the street (origin: left front corner at street level)."""
    eye = (1.5, -16, 7.0)


BANDS = [(0, 0), (0.05, 0.03), (0.07, 0.10), (0.03, 0.15), (0, 0.17)]


def stone_bay(b, x0, x1, zs, y, k, out=0.72, wins=2, hoods=('pediment', 'cornice', 'none'), ww=0.92, archs=(0.0, 0.0, 0.16), bh=0.86):
    """Closed stone bay over several storeys (zs: floor levels) on carved brackets, with narrow windows in its sides."""
    f = y - out; n = len(zs) - 1; gap = (x1 - x0 - wins * ww) / (wins + 1); T = k.trim
    for i in range(n):
        a, c = zs[i], zs[i + 1]; zb, h = a + 0.95, c - a - 1.60; X = [x0 + gap + j * (ww + gap) for j in range(wins)]; yi = f + 0.0015 * i
        ho = [french(b, x, zb, ww, h, f, k, arch=archs[i % len(archs)], hood=hoods[i % len(hoods)], kick=0, sill=True, consoles=False, frame=0.11, transom=0.42) for x in X]; b.wall(x0, x1, a, c, yi, ho, k.wall, 0.22, T)
        for x in X: ornament(b, x + 0.02, x + ww - 0.02, a + 0.34, a + 0.76, f - 0.004, k.scroll)
        for x, yy, r in ((x1, f, 90), (x0, y, -90)):
            with b.at(x=x, y=yy, rot=r): s = (0.17, out - 0.17, zb, zb + h, 0); H.pane(b, *s[:4], 0.10, k, 0.04, 3, 1); b.wall(0, out, a, c, 0, [s], k.wall, 0.14, T); b.bevbox(0.10, out - 0.10, -0.07, 0.02, zb - 0.07, zb, T, 0.01, 'b'); b.box(0.09, out - 0.09, -0.04, 0.0, zb + h, zb + h + 0.10, T, 'b')
        if i: b.cornice(x0, x1, f, a - 0.10, BANDS, T)
    for x in (x0, x1 - 0.17): b.box(x, x + 0.17, f - 0.032, f, zs[0] + 0.10, zs[-1] - 0.1, T, 'btu')
    b.cornice(x0, x1, f, zs[0] - 0.10, [(-0.10, -0.14), (0.0, -0.10), (0.06, -0.05), (0.06, 0.03), (0.02, 0.10), (0, 0.14)], T); b.quad((x0, y, zs[0] - 0.10), (x1, y, zs[0] - 0.10), (x1, f, zs[0] - 0.10), (x0, f, zs[0] - 0.10), k.soffit)
    m = 3 if x1 - x0 > 2.4 else 2
    for i in range(m): console(b, x0 + 0.20 + (x1 - x0 - 0.40) * i / (m - 1), y, zs[0] - 0.10, T, 0.26, bh, out * 0.93)
    b.cornice(x0, x1, f, zs[-1] - 0.24, [(0, 0), (0.05, 0.03), (0.08, 0.09), (0.16, 0.14), (0.18, 0.20), (0.18, 0.24)], T); return f


def shop_niche(b, x0, x1, z0, h, y, k, back, name=None, arch=0.0, depth=1.05, stall=0.52, door=1, power=1.2, wood=None, goods=None, bars=3, color='#ffc98a'):
    """Shop window of 1900: panelled base, glazing bars, glazed door, and behind it a real lit room one step deep with goods in it.
    back: material of the rear wall. goods(b, x0, x1, z, y): puts things on the window floor. Returns the hole for the wall."""
    wd = wood or k.door; z1 = z0 + h; zs = z1 - arch; e = y + 0.16; dw = 0.92; dx = (x1 - dw if door > 0 else x0) if door else None; w0, w1 = (x0, dx) if door > 0 else (dx + dw, x1) if door else (x0, x1); zt = zs - 0.52; Yb = y + depth
    ornament(b, x0, x1, z0 + 0.02, z1, Yb, back)                                               # room
    for x, fl in ((x0, True), (x1, False)): b.face([(x, e + 0.05, z0), (x, Yb, z0), (x, Yb, zs), (x, e + 0.05, zs)][::-1], k.inner, flip=fl)
    if arch:
        with BB.own(b, 30): [b.face([(x, e, zs), (x, Yb, zs), (x, Yb, z1 - 0.02), (x, e, z1 - 0.02)][::-1], k.inner, flip=fl) for x, fl in ((x0, True), (x1, False))]
    b.quad((x0, Yb, z1 - 0.02), (x1, Yb, z1 - 0.02), (x1, e, z1 - 0.02), (x0, e, z1 - 0.02), k.inner); b.quad((w0, e + 0.05, z0 + stall), (w1, e + 0.05, z0 + stall), (w1, Yb, z0 + stall), (w0, Yb, z0 + stall), k.woodh); b.quad((x0, e, z0 + 0.03), (x1, e, z0 + 0.03), (x1, Yb, z0 + 0.03), (x0, Yb, z0 + 0.03), k.woodh)
    b.box(w0, w1, e, e + 0.06, z0 + 0.02, z0 + stall, wd, 'b'); n = max(1, round((w1 - w0) / 0.75)); [H.panel(b, w0 + (w1 - w0) * i / n + 0.07, w0 + (w1 - w0) * (i + 1) / n - 0.07, z0 + 0.10, z0 + stall - 0.08, e, wd) for i in range(n)]
    for i in range(bars + 1): x = w0 + (w1 - w0 - 0.06) * i / bars; b.box(x, x + 0.06, e, e + 0.06, z0 + stall, zs, wd, 'btu')
    b.box(x0, x1, e - 0.02, e + 0.07, zt, zt + 0.09, wd, 'blr'); b.box(x0, x1, e, e + 0.06, zs - 0.06, zs, wd, 'blr'); q = max(4, round((x1 - x0) / 0.36)); [b.box(x0 + (x1 - x0) * i / q - 0.012, x0 + (x1 - x0) * i / q + 0.012, e + 0.02, e + 0.05, zt + 0.09, zs, wd, 'btu') for i in range(1, q)]
    if arch: p = arch_pts(x0, x1, zs, arch); b.tube([(q_[0], e + 0.03, q_[1] - 0.025) for q_ in p], 0.035, wd, 5); xm = (x0 + x1) / 2; [b.tube([(xm, e + 0.03, zs), (p[j][0], e + 0.03, p[j][1])], 0.018, wd, 4) for j in (len(p) // 5, 2 * len(p) // 5, 3 * len(p) // 5, 4 * len(p) // 5)]
    if door:
        a, c = dx + 0.03, dx + dw - 0.03; b.box(a, c, e + 0.06, e + 0.11, z0 + 0.03, z0 + 0.78, wd, 'b'); H.panel(b, a + 0.12, c - 0.12, z0 + 0.14, z0 + 0.68, e + 0.06, wd); [b.box(u, u + 0.10, e + 0.06, e + 0.11, z0 + 0.78, zt, wd, 'btu') for u in (a, c - 0.10)]; b.box(a, c, e + 0.06, e + 0.11, zt - 0.10, zt, wd, 'blr'); b.tube([(a + 0.05, e + 0.02, z0 + 0.95), (a + 0.05, e + 0.02, z0 + 1.30)], 0.013, k.brass, 5); b.bevbox(dx - 0.05, dx + dw + 0.05, y - 0.26, y + 0.12, z0 - 0.14, z0 + 0.01, k.step, 0.015, 'b')
    if goods: goods(b, w0 + 0.08, w1 - 0.08, z0 + stall, (e + Yb) / 2 + 0.02)
    m = max(1, round((x1 - x0) / 1.5))
    for i in range(m): x = x0 + (x1 - x0) * (i + 0.5) / m; b.light(x, e + 0.28, zs - 0.16, color, power, 0.10)
    if name:
        zb = z1 + 0.10; b.box(x0 - 0.10, x1 + 0.10, y - 0.08, y, zb, zb + 0.52, wd, 'b'); b.cornice(x0 - 0.10, x1 + 0.10, y - 0.08, zb + 0.52, [(0, 0), (0.04, 0.03), (0.09, 0.06), (0.10, 0.10), (0, 0.12)], wd); ornament(b, x0 - 0.02, x1 + 0.02, zb + 0.06, zb + 0.46, y - 0.082, name); m = 2 if x1 - x0 < 3 else 3
        for i in range(m): x = x0 + (x1 - x0) * (i + 0.5) / m; b.tube([(x, y - 0.10, zb + 0.62), (x, y - 0.40, zb + 0.78), (x, y - 0.50, zb + 0.68)], 0.012, k.iron, 4); b.lathe([(0.085, -0.07), (0.035, 0.03), (0, 0.04)], k.iron, 7, x, y - 0.50, zb + 0.68); b.light(x, y - 0.47, zb + 0.56, '#ffd296', 0.55, 0.06); glows(b, x, y - 0.50, zb + 0.60, 0.18)
    return (x0, x1, z0, z1, arch)


def lamp_goods(b, x0, x1, z, y, n=11, top=2.2, seed=3):
    """Lamps for sale: coloured mosaic globes and brass lanterns that hang at different heights, all lit."""
    r = np.random.default_rng(seed); br = S.metal('avize_brass', '#a07a35', 0.1, 3, bare=True, gloss=0.3); C_ = ('#ff8a3c', '#ffd27a', '#3fb6c8', '#e8483a', '#ffe2ae', '#5aa64e', '#4f7fe0', '#ffb347')
    for i in range(n):
        x = x0 + (x1 - x0) * (i + 0.5) / n; h = 0.42 + 1.36 * ((i * 5 + 2) % 7) / 6; q = 0.085 + 0.055 * r.random(); yy = y + (0.24 if i % 2 else -0.12); zz = z + h; c = C_[(i * 3) % 8]; m = mosaic_glass(f'avize{(i * 3) % 8}', c, (i * 3) % 8)
        b.lathe([(0, -q), (q * 0.62, -q * 0.78), (q, 0), (q * 0.72, q * 0.70), (q * 0.35, q * 0.95)], m, 8, x, yy, zz); b.lathe([(q * 0.40, q * 0.90), (q * 0.42, q * 1.08), (q * 0.12, q * 1.45), (0, q * 1.5)], br, 6, x, yy, zz); b.lathe([(0, -q * 1.3), (q * 0.16, -q * 1.12), (q * 0.25, -q * 0.95)], br, 5, x, yy, zz); b.tube([(x, yy, zz + q * 1.4), (x, yy, z + top)], 0.006, br, 3)
        if i % 2 == 0: b.light(x, yy, zz, c, 0.30, 0.1)
    for i in range(3): x = x0 + (x1 - x0) * (0.18 + 0.32 * i); b.lathe([(0.075, 0), (0.08, 0.015), (0.02, 0.05), (0.016, 0.17), (0.03, 0.20)], br, 8, x, y - 0.08, z); b.lathe([(0.10, 0.20), (0.075, 0.27), (0.045, 0.33)], mosaic_glass(f'avize{i + 1}', C_[i + 1], i + 1), 8, x, y - 0.08, z)


def mosaic_glass(name, color, seed=0):
    """Glowing globe covered with little coloured glass pieces, set in plaster: dark joints, bright beads."""
    c = lin(color); alt = lin(('#fff1cf', '#ffcf6a', '#e2f2ff', '#ffb070')[seed % 4])

    def f(q):
        u, v = q.uv[:, 0] * 14, q.uv[:, 1] * 6; i, j = np.floor(u + 0.5 * (np.floor(v) % 2)), np.floor(v); fu, fv = u + 0.5 * (j % 2) - i, v - j; e = np.minimum(np.minimum(fu, 1 - fu), np.minimum(fv, 1 - fv)); k = step(e, 0.07, 0.17); pick = rand(i, j, seed=seed + 5) > 0.62; col = np.where(pick[:, None], alt, c); br_ = 0.55 + 0.6 * rand(i, j, seed=seed + 6)
        return dict(c=np.tile(np.asarray(c * 0.10, np.float32), (q.n, 1)), h=k * 0.002, paint=0.0, rough=0.25, emit=sc(col, (0.08 + 0.92 * k) * br_ * 0.95))
    m = S.Mat(name, f, avg=c * 0.3, rough=0.25, spec=0.6); m.glow = c * 0.6; return m


def saz_picture(w=300, h=170, seed=2):
    """Back wall of an instrument maker: long-necked lutes, violins and drums on hooks."""
    from PIL import Image, ImageDraw, ImageFilter
    r = np.random.default_rng(seed); k = 4; W, HH = w * k, h * k; im = Image.new('RGB', (W, HH), '#7a5230'); d = ImageDraw.Draw(im)
    for i in range(24): d.rectangle((W * i / 24, 0, W * (i + 1) / 24, HH), fill=tuple(int(v * r.uniform(0.85, 1.12)) for v in (126, 86, 52)))
    x = 0.035
    while x < 0.97:
        t = r.integers(3); s = HH * 0.92 * r.uniform(0.82, 1.0); cx = W * x; y1 = HH * 0.97 - (HH * 0.92 - s) * r.random(); y0 = y1 - s; body = ['#c98a45', '#b5662e', '#dba862', '#8f4a24'][r.integers(4)]
        if t < 2:
            bw, bh = s * (0.115 if t == 0 else 0.10), s * 0.36
            if t == 0: d.polygon([(cx - 3.2 * k * .5, y0 + s * 0.06), (cx + 3.2 * k * .5, y0 + s * 0.06), (cx + bw * 0.30, y1 - bh * 0.92), (cx - bw * 0.30, y1 - bh * 0.92)], fill='#4a2c18'); d.ellipse((cx - bw, y1 - bh * 0.86, cx + bw, y1), fill=body); d.polygon([(cx - bw * 0.93, y1 - bh * 0.52), (cx + bw * 0.93, y1 - bh * 0.52), (cx + 4, y1 - bh * 1.12), (cx - 4, y1 - bh * 1.12)], fill=body); d.ellipse((cx - bw * .2, y1 - bh * .55, cx + bw * .2, y1 - bh * .55 + bw * .4), fill='#2c1a10')
            else: q = s * 0.56; y0 = y1 - q; d.rectangle((cx - k * 1.4, y0, cx + k * 1.4, y1 - q * 0.5), fill='#2c1c12'); d.ellipse((cx - q * .15, y1 - q * .60, cx + q * .15, y1 - q * .28), fill=body); d.ellipse((cx - q * .19, y1 - q * .36, cx + q * .19, y1), fill=body); d.rectangle((cx - q * .11, y1 - q * .42, cx + q * .11, y1 - q * .24), fill=body); d.line((cx, y1 - q * .52, cx, y1 - q * .1), fill='#2c1c12', width=k)
            for o in (-1, 0, 1): d.line((cx + o * k * 0.6, y0 + s * 0.05, cx + o * k * 0.6, y1 - bh * 0.15), fill='#e9ddc0', width=max(1, k // 3))
            x += bw * 2.5 / W + 0.012
        else:                                                                    # frame drum: dark hoop with brass bells, a skin that is darker towards its rim, a painted rosette, the cord it hangs on
            q = s * 0.15; y = HH * r.uniform(0.26, 0.72); o = lambda f, c, ox=0.0, oy=0.0: d.ellipse((cx + ox - q * f, y + oy - q * f, cx + ox + q * f, y + oy + q * f), fill=c); d.line((cx, y - q * 1.5, cx, y - q), fill='#d9c8a0', width=k); o(1.0, '#4f2413'); o(0.94, '#8a4526')
            for i in range(7): o(0.80 - 0.09 * i, tuple(int(a + (c - a) * i / 6) for a, c in zip((146, 104, 62), (214, 180, 128))), -q * 0.02 * i, -q * 0.03 * i)
            for i in range(8): a = i * math.pi / 4; d.ellipse((cx + q * .30 * math.cos(a) - q * .11, y + q * .30 * math.sin(a) - q * .11, cx + q * .30 * math.cos(a) + q * .11, y + q * .30 * math.sin(a) + q * .11), fill='#8f2f22')
            o(0.16, '#2f5a55')
            for i in range(6): a = (i + 0.35) * math.pi / 3; o(0.12, '#e8c46a', q * .90 * math.cos(a), q * .90 * math.sin(a)); o(0.05, '#6a4a1c', q * .90 * math.cos(a), q * .90 * math.sin(a))
            x += q * 2.4 / W + 0.012
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(k * 0.4)).resize((w, h), Image.LANCZOS), np.float32) / 255; a = np.where(a < 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4); return np.dstack([a, np.ones((h, w))]).astype(np.float32)


def cake_goods(b, x0, x1, z, y, seed=4):
    """Pastry shop: cake stands of different height, layered cakes, trays of baklava."""
    r = np.random.default_rng(seed); n = max(3, round((x1 - x0) / 0.42)); wh = S.flat('porcelain', '#f3efe6', 0.25, dirt=0, spec=0.6)
    for i in range(n):
        x = x0 + (x1 - x0) * (i + 0.5) / n; hh = (0.10, 0.34, 0.20)[i % 3]; yy = y + (0.16 if i % 2 else -0.14); b.lathe([(0.075, 0), (0.02, 0.02), (0.018, hh - 0.02), (0.175, hh), (0.18, hh + 0.015), (0, hh + 0.015)], wh, 9, x, yy, z)
        c = ('#6b3a22', '#f0dcc0', '#c9466a', '#e6b85e', '#8a2f3f')[(i * 2 + 1) % 5]; t = ('#f7ead6', '#7a3f24', '#fbeef0', '#a5562c', '#f7e6d8')[(i * 2 + 1) % 5]; b.lathe([(0.135, 0), (0.137, 0.045), (0.135, 0.09)], S.flat(f'cake{(i * 2 + 1) % 5}', c, 0.6, dirt=0), 10, x, yy, z + hh + 0.015); b.lathe([(0.135, 0.09), (0.125, 0.105), (0, 0.108)], S.flat(f'icing{(i * 2 + 1) % 5}', t, 0.5, dirt=0), 10, x, yy, z + hh + 0.015); [b.blob(x + 0.085 * math.cos(a), yy + 0.085 * math.sin(a), z + hh + 0.135, 0.020, 0.020, 0.018, S.flat('kiraz', '#a3182a', 0.25, dirt=0, spec=0.8), 1, 0, 5, 3) for a in np.arange(5) * 1.2566]


def slate(name, seed=0): return pavers(name, 0.24, ('#59626e', '#656e79', '#4d5661', '#70777f', '#5c6069'), '#33383f', seed, 'brick', 0.25, 1.0, 0.18, 0.55)


def party_wall(b, x0, x1, pts, k, m=None, cope=True):
    """Fire wall at the side of a roof: pts = outline over the wall top as (y, z), from the street to the back."""
    m = m or k.plain; lo = pts[0][1] - 0.4; p = [(pts[0][0], lo)] + pts + [(pts[-1][0], lo)]
    for x, fl in ((x0, True), (x1, False)): b.face([(x, *q) for q in p][::-1], m, flip=fl)
    b.quad((x0, pts[0][0], lo), (x1, pts[0][0], lo), (x1, *pts[0]), (x0, *pts[0]), m)
    for (ya, za), (yb, zb) in zip(pts, pts[1:]): b.quad((x0 - 0.03, ya, za), (x1 + 0.03, ya, za), (x1 + 0.03, yb, zb), (x0 - 0.03, yb, zb), k.cope if cope else m); [b.face([(x, ya, za - 0.07), (x, yb, zb - 0.07), (x, yb, zb), (x, ya, za)], k.cope, flip=f_) for x, f_ in ((x1 + 0.03, False), (x0 - 0.03, True))]


def house_body(b, w, zs, k, hs, mats, deep=KB.DEEP, base=KB.BASE, sh=(), depth=0.24, side=None):
    """Front storey by storey (zs: levels from the street up, hs: holes, mats: walls), side walls in three pieces."""
    for i in range(len(zs) - 1): b.wall(0, w, zs[i] if i else base, zs[i + 1], 0.0015 * i, hs[i], mats[min(i, len(mats) - 1)], depth, k.trim)
    cut = [base, zs[1], zs[len(zs) // 2 + 1], zs[-1]]
    for i in range(3):
        with b.at(x=0.0015 * i, y=deep, rot=-90):
            q = [h for h in [*sh, *getattr(b, 'more', ())] if cut[i] <= h[2] < cut[i + 1]]; go = [g for g in getattr(b, 'gone', ()) if cut[i] <= g[1] < cut[i + 1]]; m = side or k.plain
            if go and not side:                                                    # plaster that has come off in places, bricks behind it
                e = 0.13; fr = [(h[0] - e, h[1] + e, h[2] - e, h[3] + e) for h in q]; go = [g for g in go if all(g[0] + g[2] * 1.08 < f[0] or g[0] - g[2] * 1.08 > f[1] or g[1] + g[3] * 1.08 < f[2] or g[1] - g[3] * 1.08 > f[3] for f in fr) and g[1] + g[3] * 1.08 < cut[i + 1]]; OW.broken(b, 0, deep, cut[i], cut[i + 1], m, go, bricks=OW.clinker(k.n + 'clinker', seed=len(zs)), mortar=S.flat(k.n + 'mortar', '#a5988a', 0.95, 0.3, dirt=0.7), rim=S.flat(k.n + 'rim', '#d9cfbe', 0.95, 0.2, dirt=0.3), seed=len(sh) + 3 * i, free=fr)
                for h, f in zip(q, fr): b.wall(*f, 0, [h], m, 0.16, k.trim)
            else: b.wall(0, deep, cut[i], cut[i + 1], 0, q, m, 0.16, k.trim)
        with b.at(x=w - 0.0015 * i, y=0, rot=90): b.wall(0, deep, cut[i], cut[i + 1], 0, [], side or k.plain, 0.16, k.trim)


def left_side(b, deep=KB.DEEP): return b.at(y=deep, rot=-90)


def boza_art(w=460, h=332):
    """Painted advert of a winter drink seller: a cup, a kettle of steam, big letters."""
    im = LT.canvas(w, h, '#7d2f2a'); d = _wash(im, (120, 42, 38), (92, 30, 34)); d.rectangle((9, 9, w - 10, h - 10), outline='#e8c67a', width=5); d.ellipse((26, 66, 226, 266), fill='#e8c67a'); d.ellipse((38, 78, 214, 254), fill='#f3e3bb'); d.polygon([(78, 136), (176, 136), (160, 226), (94, 226)], fill='#2f5a66'); d.ellipse((78, 124, 176, 148), fill='#e9b65a'); d.arc((160, 150, 204, 196), 270, 100, fill='#2f5a66', width=9); d.ellipse((66, 222, 188, 240), fill='#2f5a66')
    for i in range(3): d.arc((92 + 24 * i, 84, 112 + 24 * i, 104), 90, 270, fill='#7d2f2a', width=4); d.arc((92 + 24 * i, 102, 112 + 24 * i, 122), 270, 90, fill='#7d2f2a', width=4)
    LT.write(im, 'SAHLEP', (336, 92), 76, '#f3e3bb', 'BarlowCondensed-800i', max_width=196); LT.write(im, 'BOZA', (336, 170), 104, '#f1c04e', 'BarlowCondensed-800i', max_width=196); LT.write(im, 'KIŞ GECELERİNİN', (336, 238), 27, '#f3e3bb', 'BarlowCondensed-600', max_width=190); LT.write(im, 'DOSTU', (336, 272), 36, '#f3e3bb', 'BarlowCondensed-700'); return im


def kitap_art(w=600, h=288):
    """Old painted advert of the bookshop: a gull carries a book, big letters."""
    im = LT.canvas(w, h, '#24505a'); d = _wash(im, (34, 78, 88), (24, 58, 70)); d.rectangle((9, 9, w - 10, h - 10), outline='#e9c878', width=5); d.ellipse((34, 50, 222, 238), fill='#e9b65a'); W = '#f5ecd6'; K = '#173640'
    d.polygon([(128, 128), (60, 66), (96, 72), (150, 118)], fill=W); d.polygon([(136, 122), (206, 58), (204, 88), (160, 134)], fill=W); d.ellipse((96, 112, 178, 150), fill=W); d.ellipse((160, 104, 190, 132), fill=W); d.polygon([(186, 112), (208, 119), (187, 124)], fill='#d9682f'); d.ellipse((174, 111, 180, 117), fill=K); d.polygon([(100, 126), (72, 142), (104, 140)], fill=W)
    d.polygon([(94, 176), (138, 164), (138, 206), (94, 216)], fill='#c8402c'); d.polygon([(138, 164), (182, 176), (182, 216), (138, 206)], fill='#a83325'); d.line((138, 150, 138, 166), fill=K, width=3)
    LT.write(im, 'MARTI', (412, 92), 100, W, 'BarlowCondensed-800i', max_width=320); LT.write(im, 'SAHAF', (412, 176), 82, '#e9b65a', 'BarlowCondensed-800i', max_width=320); LT.write(im, 'ESKİ KİTAP  PLAK  HARİTA', (412, 240), 30, W, 'BarlowCondensed-600', max_width=330); return im


def plak_art(w=640, h=410):
    """Mural of the music shop: a record like a moon, a saz in front of it, notes that fly over the roofs."""
    im = LT.canvas(w, h, '#3b2a4a'); d = _wash(im, (46, 38, 86), (206, 96, 74)); r = np.random.default_rng(8); K = '#1b1a2a'; Y = '#f1c04e'; W = '#f6ead0'; x = 0
    while x < w: a, c = int(r.integers(40, 80)), int(r.integers(26, 74)); d.rectangle((x, h - c, x + a, h), fill='#241f3a'); [d.rectangle((x + 9 + 17 * i, h - c + 12 + 22 * j, x + 16 + 17 * i, h - c + 23 + 22 * j), fill='#ffcf7a') for i in range((a - 8) // 17) for j in range(max(0, (c - 6) // 22)) if r.random() < 0.55]; x += a + 2
    cx, cy = 205, 196; d.ellipse((cx - 176, cy - 176, cx + 176, cy + 176), fill='#e07a4e'); d.ellipse((cx - 160, cy - 160, cx + 160, cy + 160), fill=K); [d.ellipse((cx - q, cy - q, cx + q, cy + q), outline='#3d3a55', width=2) for q in range(74, 156, 11)]; [d.pieslice((cx - 154, cy - 154, cx + 154, cy + 154), a, a + 16, fill='#34314c') for a in (205, 25)]; d.ellipse((cx - 62, cy - 62, cx + 62, cy + 62), fill=Y); d.ellipse((cx - 44, cy - 44, cx + 44, cy + 44), outline='#c8402c', width=5); d.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=K)
    d.line((300, 262, 480, 52), fill='#7a3f22', width=17); d.line((300, 262, 480, 52), fill='#d9a05a', width=8); d.polygon([(470, 40), (492, 58), (510, 30), (492, 16)], fill='#7a3f22'); d.ellipse((196, 226, 330, 352), fill='#7a3f22'); d.polygon([(290, 236), (322, 262), (346, 222), (330, 212)], fill='#7a3f22'); d.ellipse((208, 238, 318, 340), fill='#e0a45e'); d.ellipse((246, 272, 280, 304), fill=K); [d.line((232 + i * 9, 318 + i * 6, 474 + i * 7, 48 + i * 6), fill=W, width=2) for i in range(3)]
    for x, y, q in ((420, 176, 1.0), (520, 128, 1.25), (590, 206, 0.9)): d.ellipse((x - 17 * q, y - 12 * q, x + 13 * q, y + 11 * q), fill=Y); d.line((x + 11 * q, y, x + 11 * q, y - 62 * q), fill=Y, width=int(6 * q)); d.polygon([(x + 9 * q, y - 64 * q), (x + 42 * q, y - 44 * q), (x + 38 * q, y - 24 * q), (x + 9 * q, y - 44 * q)], fill=Y)
    LT.write(im, 'SAZ · PLAK', (492, 266), 74, W, 'BarlowCondensed-800i', stroke=4, stroke_color='#8f2f22', max_width=270); LT.write(im, 'GECE GÜNDÜZ MÜZİK', (492, 326), 34, Y, 'BarlowCondensed-700', max_width=262); return im


def left_life(b, k, zs, lamp=5.4, grille=True, deep=KB.DEEP, art=None, gone=None, box=(4.45, 1.12), eaves=0.0):
    """What a left side wall needs so that it never is an empty surface (axes of `left_side`): courses of a stone base, corner stones, bands, a barred window, a lantern, meters with their
    pipes. gone: places (x, z, half width, half height) where the plaster has come off; box: place of the gas meter; eaves: so far below the top the roof comes down in front of the wall."""
    sd = int(sum(map(ord, b.name))); b.box(0, deep + 0.02, -0.05, 0, KB.BASE, 0.0, k.rust, 'b'); OW.course_stones(b, 0, deep + 0.045, 0.0, 0.84, k.rust, out=0.062, seed=sd); OW.coping(b, 0, deep + 0.055, -0.095, 0, 0.845, k.trim, 0.095, 0.95, seed=sd, skip='bu'); OW.quoins(b, deep, 0.95, zs[-1] - 0.7, k.rust, over=0.045)
    for z in zs[1:-1]: [b.box(a, c, -0.06, 0, z - 0.12, z + 0.05, k.trim, 'b') for a, c in (((0, art[0]), (art[1], deep + 0.05)) if art and art[2] < z < art[3] else ((0, deep + 0.05),))]          # art: (x0, x1, z0, z1) of a mural that no band may cross
    for z, o in ((zs[-1] - eaves - 0.30, 0.10), (zs[-1] - eaves - 0.12, 0.17)): b.box(0, deep + 0.05, -o, 0, z, z + 0.17, k.trim, 'b')
    b.more = [H.sash_window(b, 1.55, 1.52, 0.92, 1.40, 0, k, hood='flat', frame=0.12, grille=True, depth=0.24)] if grille else []; r = np.random.default_rng(sd); q = r.uniform(-1, 1, 6); b.gone = gone if gone is not None else [(3.50 + 0.25 * q[0], 1.82 + 0.12 * q[1], 0.58 + 0.14 * q[2], 0.46 + 0.10 * q[1]), (deep - 1.12 + 0.12 * q[3], 3.15 + 0.25 * q[4], 0.32 + 0.06 * q[3], 0.46 + 0.12 * q[5])]
    if box: x, z = box; OW.gas_box(b, x, z, zs[1] - 0.30, k.white, S.flat('gaspipe', '#c9a13a', 0.5, vary=0.15), k.dark); OW.meter(b, x - 0.55, z + 0.20, k.iron, k.grey, k.dark, up=1.1)
    if lamp: wall_lantern(b, lamp, 2.75, k, power=1.25)


def chimney_breast(b, x0, x1, z0, z1, k, m, d=0.34, pots=3):
    """Chimney that stands out from a side wall and rises above the roof (axes of `left_side`; the wall is at y = 0)."""
    c = (x0 + x1) / 2; w = x1 - x0
    for i, q in enumerate((0.34, 0.62, 0.86)): b.box(c - w * q / 2, c + w * q / 2, -d * q, 0, z0 - 0.54 + 0.18 * i, z0 - 0.36 + 0.18 * i, k.trim, '')
    b.box(x0, x1, -d, 0, z0, z1 - 0.10, m, 'b'); b.box(x0, x1, 0, 0.34, z1 - 2.2, z1 - 0.10, m, 'btu'); b.quad((x1, 0.34, z1 - 2.2), (x0, 0.34, z1 - 2.2), (x0, 0.34, z1 - 0.10), (x1, 0.34, z1 - 0.10), m, 0.5); b.bevbox(x0 - 0.07, x1 + 0.07, -d - 0.07, 0.41, z1 - 0.10, z1 + 0.06, k.trim, 0.02); b.box(x0 - 0.04, x1 + 0.04, -d - 0.04, 0.38, z1 - 0.55, z1 - 0.45, k.trim, '')
    for i in range(pots): b.lathe([(0.12, 0), (0.095, 0.10), (0.085, 0.42), (0.11, 0.46), (0.11, 0.52), (0.07, 0.52)], k.terra, 8, x0 + w * (i + 0.5) / pots, 0.02, z1 + 0.06)


def side_balcony(b, x, z, k, w=1.0, h=2.25, out=0.72, awn=None):
    """Glazed door with a small iron balcony in a side wall; plants and a lamp. Returns the hole."""
    ho = french(b, x, z, w, h, 0, k, hood='cornice', consoles=False); balcony(b, x - 0.50, x + w + 0.50, z, 0, k, out, 'iron', 2); H.pot_plant(b, x - 0.25, -out + 0.28, z + 0.02, k, 0.85, 1); H.pot_plant(b, x + w + 0.24, -out + 0.26, z + 0.02, k, 0.75, 0)
    if awn: BB.awn(b, x - 0.30, x + w + 0.30, -0.02, z + h + 0.42, awn, k, out=0.62, drop=0.30, valance=0.12)
    return ho


def house_end(b, door, floors, share=(0.80, 0.74), kind='house', split=4.0):
    dusk(b); b.extras.update(kind=kind, door=door, floors=floors); BB.under(b, KB.BASE, y0=0); same_rooms(b); return light_up(b, lambda x, y, z: 1.35 if -0.52 < y < -0.22 and z > split else share[0] if z > split else share[1])


@contextmanager
def real_stones():
    """Inside this block the houses of kit_balat get single stones for their base, blocks at the corners and a rain pipe with sockets, and the pictures painted on their walls get more pixels."""
    old = KB.base, KB.quoins, KB.waste
    def base(b, k, z=0.36, m=None): m = m or k.stone; b.box(0, KB.DEEP + 0.05, -0.05, 0, KB.BASE, 0.0, m, 'b'); OW.course_stones(b, 0, KB.DEEP + 0.05, 0.0, z, m, rows=max(1, round(z / 0.36)), seed=int(z * 100)); OW.coping(b, 0, KB.DEEP + 0.06, -0.085, 0, z + 0.004, m, 0.08, 0.95, seed=3, skip='bu')
    def quoins(b, m, z0, z1, w=0.36, h=0.34, o=0.028, x=KB.DEEP, sd=-1): OW.quoins(b, x, z0, z1, m, sd, w * 1.35, w * 0.85, h, max(o, 0.036), over=max(o, 0.036) if x == KB.DEEP and sd < 0 else 0.0)
    KB.base, KB.quoins = base, quoins
    try: yield
    finally: KB.base, KB.quoins, KB.waste = old


def house_a_night():
    NightKit.eye = GK.eye
    with night_houses(), real_stones(): b = KB.house_a(lit=0.5)
    right_wall(b, 'a_side', S.plaster('n11_right', '#efe8dc', 0.62, 'brick', 21))
    for m in b.mats: m.detail = 1.7 if m.name.endswith('a_side') else getattr(m, 'detail', 1.0)
    b.name = 'house_a_night'; b.light(5.36, -0.46, 2.35, '#ffc68a', 1.2, 0.08); glows(b, 5.36, -0.36, 2.3, 0.2); return house_end(b, 4.5, 3, (0.72, 0.7))


FRUIT = dict(f_or=('#ee8f24', '#d96a12', 0.043), f_le=('#f2d545', '#dcae26', 0.036), f_ap=('#cc3329', '#8f1c1c', 0.041), f_gr=('#a9c74c', '#7ea036', 0.041), f_to=('#dd4128', '#b82a1a', 0.038), f_on=('#d09455', '#a4622f', 0.037), f_po=('#c9a870', '#a5834c', 0.040), f_pm=('#bd2c3c', '#d86a4a', 0.046), f_fi=('#5f3d62', '#3f2744', 0.034))


def fruitskin(name, a, c):
    """Smooth skin of a single fruit: every one in a shade of its own, darker below, a spot of bloom where the stalk was."""
    A, C2 = C(a), C(c)
    def f(q): t = np.clip(q.rnd * 0.8 + 0.2 * q.fbm(22, 2, 0.5, 3), 0, 1); up = np.clip(q.N[:, 2], -1, 1); return dict(c=sc(mix(A, C2, t), (0.72 + 0.34 * step(up, -0.4, 0.7)) * (1 - 0.35 * step(up, 0.975, 0.995))), h=np.zeros(q.n, np.float32), paint=0.0, rough=0.36)
    return S.Mat(name, f, avg=(A + C2) * 0.45, rough=0.36, spec=0.55)


def heaped(crate, b, x, y, z, k, m, w=0.52, d=0.36, h=0.20, tilt=0.0, rot=0, dome=0.09, balls=2, size=0.045, wood=None):
    """A crate of kit_balat.py with real fruit on top of the painted heap: rows of balls that lie in the gaps of the row before, most in front, where the rider looks into the crate."""
    crate(b, x, y, z, k, m, w, d, h, tilt, rot, dome, 0, size, wood)
    if m.name not in FRUIT or not (y < -0.2 and b.M[0, 0] > 0.9): return
    a, c, q = FRUIT[m.name]; sk = fruitskin(m.name + '_ball', a, c); r = b.r; rows = 2 if y < -0.5 else 1; n = 5 if q > 0.036 else 6
    with b.at(x=x, y=y, z=z, rot=rot):
        with b.at(rx=tilt):
            for j in range(rows):
                for i in range(n - j % 2):
                    u, v = (i + 0.5 + 0.5 * (j % 2) + r.uniform(-0.12, 0.12)) / n * 0.90 + 0.05, 0.13 + 0.26 * j + r.uniform(-0.03, 0.03); s = q * r.uniform(0.92, 1.08); zz = h * 0.82 + dome * (math.sin(math.pi * u) ** 0.6) * (math.sin(math.pi * v) ** 0.6); e = s * (0.94 if m.name != 'f_le' else 0.80); b.lathe([(s * 0.96, -e * 0.25), (s * 0.94, e * 0.34), (s * 0.60, e * 0.80), (0, e)], sk, 7, w * u, d * v, zz + s * 0.40)          # (the upper half: nobody sees the other one)


def house_b_night():
    NightKit.eye = GK.eye
    old = KB.hanging, KB.crate; KB.hanging = lambda *a, **q: None                  # the board MANAV would hang in the street 14 times: signs are models of their own
    KB.crate = lambda b, x, y, z, k, m, *a: heaped(old[1], b, x, y, z, k, m, *a)
    try:
        with night_houses(), real_stones(): b = KB.house_b(lit=0.5)
    finally: KB.hanging, KB.crate = old
    for m in b.mats: m.detail = 1.7 if m.name.endswith('m_side') else 2.3 if m.name.startswith('f_') or m.name in ('melon', 'crate') else 1.8 if m.name.startswith('price') else getattr(m, 'detail', 1.0)          # (an orange was four points wide)
    k = KB.Kit(12, '#f0ece2', '#f8f2e6', 0.50, '#2f5d50', boards=0.17, lit=0.5); tins = [S.flat('m1', '#c8a02e', 0.35, spec=0.6), S.flat('m2', '#b8402f', 0.4), S.flat('m3', '#e6dfd0', 0.4), S.flat('m4', '#5f8a4c', 0.4), S.flat('m6', '#d98a35', 0.4)]; F = KB.fruit()
    with b.at(x=3.49, y=2.45, rot=-90):                                          # the right wall of the shop: shelves with jars and loaves, a slate with the prices, a string of garlic
        for z in (1.18, 1.62, 2.06): KB.shelf(b, 0.10, 1.55, 0, z, 0.26, k.wood); KB.bottles(b, 0.14, 1.50, -0.16, z, tins, (0.16, 0.32), 0.15)
        b.box(0.10, 1.55, -0.40, 0, 0.13, 0.80, k.wood, 'bu'); [KB.crate(b, 0.12 + 0.48 * i, -0.40, 0.80, k, F[n], 0.45, 0.37, 0.15, 10, 0, 0.10, 0, 0.042) for i, n in enumerate(('onion', 'pom', 'lemon'))]
        im = LT.canvas(220, 300, '#2b3431'); [LT.write(im, t, (110, 34 + 46 * i), 34, '#efe9d8' if i else '#f0c65a', 'BarlowCondensed-600', max_width=196) for i, t in enumerate(('BUGÜN', 'ELMA  25', 'NAR  40', 'İNCİR  60', 'LİMON  30', 'DOMATES  20'))]; b.box(1.64, 2.14, -0.035, 0, 1.30, 2.00, k.wood, 'b'); ornament(b, 1.67, 2.11, 1.33, 1.97, -0.037, S.printed('m_slate', LT.art(im), 0.35, 0.9))
        [b.blob(1.60 + 0.03 * (-1) ** j, -0.07, 2.72 - 0.10 * j, 0.055, 0.050, 0.055, F['onion'] if j % 2 else k.white, j, 0.4, 5, 3) for j in range(6)]
    b.name = 'house_b_night'; [b.light(x, -0.55, 2.55, '#ffc68a', 1.1, 0.10) for x in (1.3, 3.3)]; return house_end(b, 0.4, 4, (0.74, 1.0), split=3.2)


def galata_a():
    """Limestone apartment house with a three-storey bay; lamp shop with coloured mosaic lamps in the window."""
    b = B('galata_a', 201); b.lean = lambda z: z > 4.7 or z < 0; k = GK(201, '#ece3d0', '#eee4cf', '#51302a'); k.wall = S.plaster('g201_wall', '#f0e6da', 0.40, 'brick', 201, tint=True, peel=0.35); k.plain = S.plaster('g201_side', '#e6dacb', 0.60, 'brick', 204, tint=True); w = 7.4; zs = (0, 4.45, 7.95, 11.35, 14.60, 17.45); hs = [[] for _ in range(5)]; k.inner = S.paintwood('g201_in', '#8a5a34', 'v', 0.12, 0.2, 5, tint=0.0); T = k.trim
    hs[0].append(shop_niche(b, 0.55, 4.55, 0.16, 3.15, 0, k, k.inner, sign('g201_sign', 'LALE AVİZE', 700, 82, '#2a1c17', '#f1cf8c', 'Barlow-600', spacing=14, border='#a07a3c', emit=0.10), 0.62, 1.15, 0.50, 1, 0.8, goods=lambda b, a, c, z, y: lamp_goods(b, a, c, z, y, 13, 2.55)))
    hs[0].append(H.door(b, 5.38, 0.30, 1.22, 3.25, 0, k, arch=0.50, lamp=False)); lantern(b, 6.02, -0.52, 3.62, k, 1.3, 2.0, 0.55); b.tube([(6.02, 0, 4.58), (6.02, -0.52, 4.55)], 0.016, k.iron, 4)
    stone_bay(b, 2.15, 5.25, (4.74, 7.95, 11.35, 14.37), 0, k, 0.76, 2, ('arc', 'cornice', 'none'), bh=0.50); xs = (0.62, 5.86)
    for x in xs:
        hs[1].append(french(b, x, zs[1] + 0.27, 0.92, 2.45, 0, k, hood='pediment', consoles=True)); balcony(b, x - 0.38, x + 1.30, zs[1] + 0.27, 0, k, 0.56, 'iron', 2)
        hs[2].append(french(b, x, zs[2] + 0.74, 0.92, 1.88, 0, k, hood='cornice', kick=0, sill=True)); hs[3].append(french(b, x, zs[3] + 0.14, 0.92, 2.30, 0, k, arch=0.16, hood='none')); balcony(b, x - 0.38, x + 1.30, zs[3] + 0.14, 0, k, 0.50, 'iron', 2)
        hs[4].append(french(b, x, zs[4] + 0.62, 0.86, 1.52, 0, k, arch=0.14, hood='none', kick=0, sill=True, transom=0.1)); ornament(b, x - 0.10, x + 1.02, zs[2] + 0.22, zs[2] + 0.58, -0.004, k.swag)
    for x in (2.55, 3.95): hs[4].append(french(b, x, zs[4] + 0.02, 0.90, 2.15, 0, k, arch=0.16, hood='none'))
    balcony(b, 2.15, 5.25, zs[4] - 0.02, 0, k, 0.76, 'stone', 0); [H.pot_plant(b, x, -0.52, zs[4], k, 0.85, i) for i, x in enumerate((2.45, 4.95))]
    for i in (1, 2, 3, 4): b.cornice(0, w, 0, zs[i] - 0.12, BANDS, T)
    sh = []
    with left_side(b): sh = [H.sash_window(b, 5.2, zs[1] + 1.0, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 5.2, zs[2] + 0.9, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 5.2, zs[3] + 0.9, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 2.6, zs[4] + 0.7, 0.8, 1.4, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 5.2, zs[4] + 0.7, 0.8, 1.4, 0, k, hood='cornice', frame=0.10), side_balcony(b, 2.2, zs[3] + 0.16, k, awn=S.cloth('aw_side', '#3f7a72', '#efe5cf', 'stripe', 9))]; H.ac_unit(b, 4.05, 0, zs[3] + 0.7, k); H.cables(b, 0, 7.0, 0, zs[3] - 0.45, k, 3, 7); OW.downpipe(b, 6.7, zs[5] - 0.8 - 0.45, k.zinc, k.iron); painted_wall(b, 0.45, 4.55, zs[1] + 0.10, zs[1] + 5.56, 'g201_cat', cat_art(), k, 2, power=3.2, age=0.4); left_life(b, k, zs, lamp=5.4, grille=True, art=(0.42, 4.58, zs[1] + 0.1, zs[1] + 5.56))
    house_body(b, w, zs, k, hs, (k.rust, k.wall), sh=sh)
    for x, to in ((0.0, 1), (w, -1)): OW.quoins(b, x, zs[1] + 0.05, zs[5] - 0.70, k.rust, to, 0.50, 0.33, first=1)
    main_cornice(b, 0, w, 0, zs[5] + 0.06, k, 0.66, 0.42, 0.92, k.cart); z = zs[5] + 0.06; b.box(0, w, 0.0, 0.26, z, z + 0.22, T, 'bu'); n = 7                    # attic balustrade, urns, chimneys
    for i in range(n): a = 0.24 + (w - 0.48) * i / n; ornament(b, a + 0.06, a + (w - 0.48) / n - 0.06, z + 0.22, z + 0.80, 0.03, k.bal); b.box(a - 0.065, a + 0.065, 0.0, 0.20, z + 0.22, z + 0.80, T, 'btu')
    b.bevbox(-0.03, w + 0.03, -0.04, 0.30, z + 0.80, z + 0.92, T, 0.02, 'b')
    for i, x in enumerate((0.22, 0.24 + (w - 0.48) * 2 / n, 0.24 + (w - 0.48) * 5 / n, w - 0.22)): b.box(x - 0.16, x + 0.16, -0.02, 0.26, z + 0.20, z + 0.96, T, 'bu'); b.lathe([(0.10, 0), (0.05, 0.05), (0.17, 0.24), (0.18, 0.32), (0.13, 0.34), (0, 0.34)], T, 8, x, 0.12, z + 0.94); b.lathe([(0.06, 0.34), (0.10, 0.42), (0.03, 0.54), (0, 0.60)], T, 6, x, 0.12, z + 0.94)
    b.quad((0, 0.26, z + 0.1), (w, 0.26, z + 0.1), (w, KB.DEEP, z + 0.1), (0, KB.DEEP, z + 0.1), k.zinc2); big_chimney(b, 1.25, 4.4, z + 0.1, 1.3, 0.7, 2.0, k, 4); big_chimney(b, 6.3, 5.2, z + 0.1, 1.0, 0.7, 1.7, k, 3); antenna(b, 3.6, 3.6, z + 0.1, k, 2.6, 6, 0.5, 30); sat_dish(b, 5.0, 2.2, z + 1.0, k, 0.44, -30); b.tube([(5.0, 2.2, z + 0.1), (5.0, 2.2, z + 1.3)], 0.03, k.zinc, 5); return house_end(b, 6.0, 5)


def passage(b, x0, x1, z0, h, y, k, depth=6.4, arch=1.1, end='#ffdca0'):
    """Vaulted arcade through a house: shop windows left and right, lanterns under the vault, a round-arched glass door at the end. Returns the hole."""
    zs = z0 + h - arch; w = x1 - x0; fl = pavers('pas_floor', 0.42, ('#cfc4ad', '#4a4744', '#d6ccb7', '#55504b'), '#8d8474', 7, 'square', 0.0, 1.0, 0.1, 0.3); wl = S.plaster('pas_wall', '#e4d3b0', 0.25, 'brick', 31, tint=False); wd = S.paintwood('pas_wood', '#3e5a4c', 'v', 0, 0.3, 32, tint=0.0); gl = night_glass('pas_glass', 1.0, 33, (-6, -9, 2.5), w=1.6, h=2.0, sill=0.5, shop=True, power=1.5); Yb = y + depth; p = arch_pts(x0, x1, zs, arch); sid = b._sid()
    b.quad((x0, y, z0), (x1, y, z0), (x1, Yb, z0), (x0, Yb, z0), fl)
    for a, c in zip(p, p[1:]): b.quad((a[0], y, a[1]), (a[0], Yb, a[1]), (c[0], Yb, c[1]), (c[0], y, c[1]), wl, smooth=sid)
    ribs = [y + 0.10, y + depth * 0.36, y + depth * 0.68]
    for yy in ribs[1:]:
        q = arch_pts(x0 + 0.14, x1 - 0.14, zs, arch - 0.14)
        for (a, c), (d, e) in zip(zip(p, p[1:]), zip(q, q[1:])): b.quad((d[0], yy, d[1]), (e[0], yy, e[1]), (c[0], yy, c[1]), (a[0], yy, a[1]), k.trim)
        for a, c in ((x0, x0 + 0.14), (x1 - 0.14, x1)): b.box(a, c, yy, yy + 0.22, z0, zs, k.trim, 'btu')
    for sd in (0, 1):                                                                # left wall (faces right), right wall (faces left)
        with b.at(x=x1 if sd else x0, y=Yb if sd else y, rot=-90 if sd else 90):
            at_ = (lambda q, ln: depth - q - ln) if sd else (lambda q, ln: q); ho = []
            for q in (0.45, 2.65, 4.70): a = at_(q, 1.6); ho.append((a, a + 1.6, z0 + 0.55, z0 + 2.45, 0)); b.quad((a, 0.10, z0 + 0.55), (a + 1.6, 0.10, z0 + 0.55), (a + 1.6, 0.10, z0 + 2.45), (a, 0.10, z0 + 2.45), gl, 0.13 + q * 0.19 + 0.4 * sd); [b.box(u, u + 0.06, 0.04, 0.10, z0 + 0.55, z0 + 2.45, wd, 'btu') for u in (a, a + 0.77, a + 1.54)]; b.box(a - 0.06, a + 1.66, -0.05, 0.02, z0 + 2.45, z0 + 2.75, wd, 'b'); b.box(a - 0.06, a + 1.66, -0.04, 0.0, z0, z0 + 0.55, wd, 'bu')
            b.wall(0, depth, z0, zs, 0, ho, wl, 0.10, wd)
    b.wall(x0, x1, z0, zs, Yb, [(x0 + 0.5, x1 - 0.5, z0, zs - 0.35, 0)], wl, 0.12, k.trim); g = [(q[0], q[1]) for q in p]; b.face([(q[0], Yb, q[1]) for q in g], S.glass('pas_end', 'mixed', 1.0, 3, warm=end), [((q[0] - x0) / w, 0.6) for q in g], flip=True); b.quad((x0 + 0.5, Yb + 0.10, z0), (x1 - 0.5, Yb + 0.10, z0), (x1 - 0.5, Yb + 0.10, zs - 0.35), (x0 + 0.5, Yb + 0.10, zs - 0.35), gl, 0.77)
    for i, yy in enumerate((y + 0.95, y + 3.1, y + 5.2)): lantern(b, (x0 + x1) / 2, yy, z0 + h - 1.15, k, 1.25, 2.2, 0.72)
    for sd, q, t, c in ((0, 2.35, 'KİTAP', '#2f5d50'), (1, 2.35, 'SAAT', '#7a3328')):
        x = x1 if sd else x0; s_ = -1 if sd else 1; m = sign('pas_' + t, t, 160, 60, c, '#f3e3bd', emit=0.35, size=0.66); xa, xb = sorted((x + s_ * 0.06, x + s_ * 0.66)); b.box(xa, xb, y + q, y + q + 0.04, z0 + 2.15, z0 + 2.40, k.iron, 'b'); ornament(b, xa + 0.015, xb - 0.015, z0 + 2.165, z0 + 2.385, y + q - 0.002, m)
    return (x0, x1, z0, z0 + h, arch)


def galata_b():
    """Wide stone house with an arcade through its middle, pilasters over two storeys and a slate mansard roof with lit dormers."""
    b = B('galata_b', 202); b.lean = lambda z: z > 4.7 or z < 0; k = GK(202, '#e3e0d6', '#ebe4d4', '#2f4a44'); sd = S.brick('g202_side', '#96604c', '#7c4b3d', '#ab9c86', seed=212, dirt=0.65, tint=0.0); w = 9.6; zs = (0, 4.75, 8.35, 11.75, 14.75); hs = [[] for _ in range(4)]; ax = (1.20, 3.00, 4.80, 6.60, 8.40); T = k.trim; k.inner = S.plaster('g202_in', '#e2cfa8', 0.2, 'brick', 6, tint=False)
    hs[0].append(passage(b, 3.55, 6.05, 0.06, 4.05, 0, k)); bk = S.printed('g202_books', book_picture(), 0.0, 0.5, emit=0.55); bk.glow = lin('#ffcf8a') * 0.16
    hs[0].append(shop_niche(b, 0.55, 2.85, 0.16, 3.05, 0, k, bk, sign('g202_sign', 'MARTI SAHAF', 460, 92, '#20352f', '#f0dcae', 'Barlow-600', spacing=8, border='#b08a4a', emit=0.10), 0.0, 0.95, 0.50, 1, 1.0, goods=book_goods, bars=2))
    sh_ = S.metal('g202_kepenk', '#8d9693', 0.35, 9, ribs=0.085, rib_depth=0.012, along='u', gloss=0.5); hs[0].append((6.75, 9.05, 0.12, 3.20, 0)); b.quad((6.75, 0.16, 0.12), (9.05, 0.16, 0.12), (9.05, 0.16, 2.78), (6.75, 0.16, 2.78), graffiti('g202_graf', sh_)); b.box(6.75, 9.05, 0.06, 0.24, 2.78, 3.20, k.zinc, 'blr'); b.box(6.65, 9.15, -0.07, 0, 3.30, 3.82, k.door, 'b'); ornament(b, 6.72, 9.08, 3.36, 3.76, -0.072, sign('g202_sign2', 'TELLİ SAZ EVİ', 460, 78, '#6a2a22', '#f2ddb0', 'Barlow-600', spacing=4, border='#c99d4f', emit=0.02, age=0.5))
    for x in (3.20, 6.40): b.box(x - 0.24, x + 0.24, -0.10, 0, KB.BASE, 3.05, T, 'b'); b.cornice(x - 0.24, x + 0.24, -0.10, 3.05, [(0, 0), (0.05, 0.03), (0.05, 0.10), (0, 0.13)], T)
    nm = sign('g202_pas', 'YELKOVAN PASAJI', 720, 70, '#1f2a33', '#f7d995', 'Barlow-600', spacing=16, emit=0.55); b.box(3.30, 6.30, -0.13, 0, 4.12, 4.52, k.iron, 'b'); ornament(b, 3.34, 6.26, 4.16, 4.48, -0.132, nm); b.light(4.8, -0.75, 4.1, '#ffd092', 0.9, 0.4); [lantern(b, x, -0.52, 3.15, k, 1.15, 1.7, 0.30) for x in (3.20, 6.40)]; [b.tube([(x, 0, 3.86), (x, -0.52, 3.84)], 0.014, k.iron, 4) for x in (3.20, 6.40)]
    for i, x in enumerate(ax): hs[1].append(french(b, x - 0.50, zs[1] + 0.16, 1.0, 2.52, 0, k, hood='arc' if i == 2 else 'pediment' if i % 2 == 0 else 'cornice', consoles=True))
    balcony(b, ax[1] - 0.80, ax[3] + 0.80, zs[1] + 0.16, 0, k, 0.78, 'stone', 4); [balcony(b, x - 0.76, x + 0.76, zs[1] + 0.16, 0, k, 0.50, 'iron', 2) for x in (ax[0], ax[4])]
    for i, x in enumerate(ax): hs[2].append(french(b, x - 0.48, zs[2] + 0.80, 0.96, 1.95, 0, k, hood='cornice', kick=0, sill=True, consoles=i in (1, 3))); ornament(b, x - 0.46, x + 0.46, zs[2] + 0.28, zs[2] + 0.62, -0.004, k.scroll)
    for x in ax: hs[3].append(french(b, x - 0.46, zs[3] + 0.55, 0.92, 1.70, 0, k, arch=0.46, hood='none', kick=0, sill=True, transom=0.1))
    for x in (0.10, 2.10, 7.50, 9.14): pilaster(b, x - (0.0 if x < 9 else 0.0), x + 0.36, zs[2] - 0.02, zs[3] + 2.55, 0, k, 0.08, 3)
    for i in (1, 2, 3): b.cornice(0, w, 0, zs[i] - 0.12, BANDS, T)
    with left_side(b): sh = [H.sash_window(b, 5.2, zs[1] + 1.0, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 2.4, zs[2] + 0.8, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 5.2, zs[3] + 0.6, 0.85, 1.5, 0, k, hood='cornice', frame=0.10), side_balcony(b, 5.05, zs[2] + 0.12, k), H.sash_window(b, 2.0, zs[3] + 0.6, 0.85, 1.5, 0, k, hood='cornice', frame=0.10)]; chimney_breast(b, 3.55, 4.55, zs[2] + 0.55, zs[4] + 2.9, k, sd); H.ac_unit(b, 3.30, 0, zs[1] + 1.2, k); H.cables(b, 0, 6.9, 0, zs[2] - 0.40, k, 3, 8); painted_wall(b, 1.55, 6.35, 1.25, 3.55, 'g202_ad', kitap_art(), k, 3, power=2.6, age=0.75); ivy_wall(b, [(0.9, zs[4] - 0.4), (1.1, 10.5), (0.8, 7.5), (1.1, 4.0), (0.9, 0.2)], 0, k, n=16, width=0.6, loose=2); OW.downpipe(b, 6.62, zs[4] - 0.45, k.zinc, k.iron); left_life(b, k, zs, lamp=None, grille=False, box=None, gone=[])
    house_body(b, w, zs, k, hs, (k.rust, k.wall), sh=sh, side=sd); z = zs[4] + 0.10; main_cornice(b, 0, w, 0, z, k, 0.68, 0.44, 0.80, k.cart); b.quad((0, 0, z), (w, 0, z), (w, 0.40, z), (0, 0.40, z), k.zinc2)
    sl, hh, run = slate('g202_slate', 9), 2.55, 0.80; y0 = 0.34; b.quad((0.24, y0, z), (w - 0.24, y0, z), (w - 0.24, y0 + run, z + hh), (0.24, y0 + run, z + hh), sl); b.box(0.24, w - 0.24, y0 + run - 0.10, y0 + run + 0.12, z + hh - 0.05, z + hh + 0.13, k.zinc, 'b'); b.quad((0.24, y0 + run, z + hh + 0.06), (w - 0.24, y0 + run, z + hh + 0.06), (w - 0.24, KB.DEEP, z + hh + 0.5), (0.24, KB.DEEP, z + hh + 0.5), k.zinc2)
    for x in (0.0, w - 0.28): party_wall(b, x, x + 0.28, [(0.10, z + 0.35), (0.55, z + 0.85), (y0 + run - 0.05, z + hh + 0.30), (KB.DEEP, z + hh + 0.75)], k, sd)
    dg = night_glass('g202_dorm', 1.0, 12, GK.eye, sill=0.8, h=1.2, w=0.9)
    for i, x in enumerate((ax[0] + 0.55, ax[2], ax[4] - 0.55)): dormer(b, x, y0 + 0.02, lambda q: z + 0.02, 1.34, 1.72, k, k.zinc2, dg, wall=T, rise=0.36, rn=(0.32, 0.61, 0.17)[i], back=y0 + run + 0.4)
    big_chimney(b, 0.45, 3.0, z + hh + 0.3, 0.62, 1.7, 1.7, k, 2); big_chimney(b, 9.15, 2.7, z + hh + 0.3, 0.62, 1.9, 1.5, k, 2); antenna(b, 6.9, 2.4, z + hh, k, 2.7, 6, 0.5, 20); return house_end(b, 4.8, 5)


def book_picture(seed=5, w=300, h=200):
    """Bookshelves from floor to ceiling."""
    r = np.random.default_rng(seed); im = np.zeros((h, w, 3)); im[:] = lin('#4d2e19'); P = [lin(x) for x in ('#8a3b2a', '#c79a55', '#35566b', '#d9cdb2', '#5c6b3f', '#7a4a6a', '#2f3e4c', '#b86a3a', '#e6dcc4')]; n = 6
    for i in range(n):
        y1 = int(h * (i + 1) / n) - 3; y0 = int(h * i / n) + 2; im[y0:y1] = lin('#3a2414') * np.linspace(0.5, 1.1, y1 - y0)[:, None, None]; x = 3
        while x < w - 7:
            bw = int(r.integers(3, 7)); bh = int((y1 - y0) * r.uniform(0.62, 0.92)); c = P[r.integers(len(P))] * r.uniform(0.7, 1.15); im[y1 - bh:y1, x:x + bw] = c; im[y1 - bh:y1, x] = c * 0.5
            if r.random() < 0.6: q = y1 - int(bh * r.uniform(0.6, 0.85)); im[q:q + 2, x + 1:x + bw - 1] = lin('#e8d7a8')
            x += bw + (int(r.integers(6, 16)) if r.random() < 0.05 else 0)
        im[y1:y1 + 4] = lin('#7a4d2a') * np.linspace(1.2, 0.4, len(im[y1:y1 + 4]))[:, None, None]
        if i % 2 == 0: a = int(w * 0.48); im[y0 - 2:y1 + 3, a:a + 5] = lin('#6b4224')
    return np.dstack([im, np.ones((h, w))]).astype(np.float32)


def book_goods(b, x0, x1, z, y, seed=6):
    r = np.random.default_rng(seed); n = max(2, round((x1 - x0) / 0.34))
    for i in range(n):
        x = x0 + (x1 - x0) * (i + 0.5) / n; h = 0.0
        for j in range(int(r.integers(2, 6))):
            t = 0.03 + 0.03 * r.random(); m = S.flat(f'kitap{(i + j * 3) % 5}', ('#7d352a', '#c2954e', '#33546b', '#d8ccb0', '#56663c')[(i + j * 3) % 5], 0.7, dirt=0)
            with b.at(x=x, y=y - 0.08 + 0.1 * (i % 2), z=z + h, rot=float(r.uniform(-25, 25))): b.box(-0.12, 0.12, -0.085, 0.085, 0, t, m, 'b')
            h += t
    with b.at(x=x0 + 0.24, y=y + 0.22, z=z, rx=-14): b.box(-0.15, 0.15, -0.015, 0.015, 0, 0.42, S.flat('kitap_ac', '#e9dfc8', 0.8, dirt=0), 'b')


def graffiti(name, base, seed=3):
    """Paint marks on a rolling shutter: an invented wave tag and a cat."""
    from PIL import Image, ImageDraw, ImageFilter
    W_, H_ = 460, 520; im = Image.new('RGBA', (W_, H_), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c1, c2, c3 = (64, 176, 190, 235), (240, 226, 190, 240), (30, 34, 44, 250)
    for q, (c, wd) in enumerate(((c3, 46), (c1, 32), (c2, 9))): d.line([(40 + t * 3.8, 300 + 70 * math.sin(t * 0.095) - t * 0.45) for t in range(0, 101)], fill=c, width=wd, joint='curve'); d.line([(60 + t * 3.5, 390 + 38 * math.sin(t * 0.13 + 1) - t * 0.3) for t in range(0, 101)], fill=c, width=max(5, wd // 2), joint='curve')
    d.ellipse((300, 96, 392, 190), fill=c3); d.polygon([(306, 130), (304, 70), (346, 104)], fill=c3); d.polygon([(388, 130), (392, 70), (350, 104)], fill=c3); d.ellipse((322, 128, 340, 146), fill=(255, 214, 90, 255)); d.ellipse((354, 128, 372, 146), fill=(255, 214, 90, 255)); a = np.asarray(im.filter(ImageFilter.GaussianBlur(1.0)), np.float32) / 255; a = np.dstack([np.where(a[..., :3] < 0.04045, a[..., :3] / 12.92, ((a[..., :3] + 0.055) / 1.055) ** 2.4), a[..., 3]]).astype(np.float32)

    def f(q): r = base.f(q); t = S.sample(a, q.uv[:, 0], q.uv[:, 1], False, 1.0); k = np.clip(t[:, 3] * (0.75 + 0.35 * q.fbm(6, 4, 0.6, seed)), 0, 1) * 0.9; r['c'] = mix(np.asarray(r['c'], np.float32), t[:, :3] * 0.85, k); return r
    return S.Mat(name, f, avg=base.avg, rough=0.6, spec=0.4)


def whip_rail(b, x0, x1, y, z, k, out=0.6, h=0.95, n=5):
    """Art nouveau balcony: slab with rounded corners and an iron railing whose bars bend like stems."""
    T = k.trim; f = y - out; c = 0.28; pl = [(x0, y), (x0, f + c), (x0 + c * 0.3, f + c * 0.3), (x0 + c, f), (x1 - c, f), (x1 - c * 0.3, f + c * 0.3), (x1, f + c), (x1, y)]; sid = b._sid()
    b.face([(*p, z) for p in pl], T, flip=False); b.face([(*p, z - 0.13) for p in pl], k.soffit, flip=True)
    for p, q in zip(pl, pl[1:]): b.quad((*p, z - 0.13), (*q, z - 0.13), (*q, z), (*p, z), T, smooth=sid)
    in_ = [(x0 + 0.05, y), (x0 + 0.05, f + c), (x0 + c * 0.3 + 0.03, f + c * 0.3 + 0.03), (x0 + c, f + 0.05), (x1 - c, f + 0.05), (x1 - c * 0.3 - 0.03, f + c * 0.3 + 0.03), (x1 - 0.05, f + c), (x1 - 0.05, y)]; b.tube([(*p, z + h) for p in in_], 0.022, k.iron, 5); b.tube([(*p, z + 0.09) for p in in_], 0.012, k.iron, 4); L = x1 - x0 - 2 * c; yy = f + 0.05; r = 0.011
    def strip(pts):
        for (xa, za), (xb, zb) in zip(pts, pts[1:]): d = math.hypot(xb - xa, zb - za) or 1; nx, nz = -(zb - za) / d * r, (xb - xa) / d * r; b.quad((xa - nx, yy, za - nz), (xb - nx, yy, zb - nz), (xb + nx, yy, zb + nz), (xa + nx, yy, za + nz), k.iron)
    for i in range(n):
        a = x0 + c + L * i / n; w = L / n
        for sg, xa in ((1, a), (-1, a + w)):
            strip([(xa + sg * w * u, z + 0.09 + (h - 0.09) * v) for u, v in ((0.05, 0), (0.05, 0.30), (0.16, 0.55), (0.42, 0.72), (0.50, 0.88), (0.40, 1.0))]); strip([(xa + sg * w * (0.30 + 0.14 * math.cos(t)), z + 0.36 + w * 0.14 * math.sin(t)) for t in np.linspace(-2.6, 2.4, 7)])
        strip([(a, z + 0.09), (a, z + h)])
    strip([(x0 + c + L, z + 0.09), (x0 + c + L, z + h)])
    for x, sg in ((x0 + 0.05, 1), (x1 - 0.05, -1)): [b.tube([(x, y - q, z + 0.09), (x, y - q, z + h)], 0.009, k.iron, 3) for q in (0.12, 0.26)]
    for x in (x0 + 0.30, x1 - 0.30): console(b, x, y, z - 0.12, T, 0.18, 0.44, out * 0.8)


def galata_c():
    """Art nouveau house: painted plaster, a round corner bay with a little scaled dome, bent iron railings, pastry shop."""
    b = B('galata_c', 203); b.lean = lambda z: z > 4.7 or z < 0; k = GK(203, '#f1ebde', '#ece2cd', '#5b3a25'); k.wall = S.plaster('g203_wall', '#ece8dc', 0.42, 'brick', 203, tint=True, peel=0.4); k.plain = S.plaster('g203_side', '#e0dacb', 0.60, 'brick', 206, tint=True); w = 6.8; zs = (0, 4.35, 7.75, 11.05, 14.20, 16.75); hs = [[] for _ in range(5)]; T = k.trim; k.inner = S.paintwood('g203_in', '#e8d6b4', 'v', 0.12, 0.2, 5, tint=0.0); xc, R0 = 1.75, 1.22                                      # bay: half a twelve-sided tower
    bar = S.printed('g203_shelf', shelf_picture(8), 0.0, 0.5, emit=0.75); bar.glow = lin('#ffd9a0') * 0.25; hs[0].append(shop_niche(b, 0.50, 4.30, 0.16, 3.15, 0, k, bar, sign('g203_sign', 'KANDİL PASTANESİ', 720, 84, '#f3e6cf', '#7a2f3a', 'Barlow-600', spacing=6, border='#b9804e', emit=0.22), 0.55, 1.05, 0.55, -1, 1.1, wood=S.paintwood('g203_shop', '#7a3f4c', 'v', 0, 0.3, 8, tint=0.0), goods=cake_goods)); BB.awn(b, 0.35, 4.45, -0.10, 3.18, S.cloth('aw_pasta', '#b5566a', '#f6ecd8', 'stripe', 11), k, out=1.05, drop=0.42, valance=0.18)
    hs[0].append(H.door(b, 5.12, 0.30, 1.16, 3.05, 0, k, arch=0.58, lamp=False)); ornament(b, 4.92, 6.48, 3.55, 4.02, -0.004, k.cart); lantern(b, 5.70, -0.50, 3.45, k, 1.25, 1.9, 0.42); b.tube([(5.70, 0, 4.24), (5.70, -0.50, 4.24)], 0.014, k.iron, 4)
    n = 12; P = lambda i, r=R0: (xc - r * math.cos(math.pi * i / 6), -r * math.sin(math.pi * i / 6)); zb = (4.70, 7.75, 11.05, 14.05); sid = b._sid()                                             # six faces, three of them with windows
    for f_ in range(3):
        a, c = zb[f_], zb[f_ + 1]
        for i in range(6):
            p, q = P(i), P(i + 1); L = math.hypot(q[0] - p[0], q[1] - p[1])
            with b.at(x=p[0], y=p[1], rot=math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))):
                ho = []
                if i in (1, 2, 3, 4): ho = [(0.085, L - 0.085, a + 0.92, c - 0.58, 0)]; H.pane(b, 0.085, L - 0.085, a + 0.92, c - 0.58, 0.09, k, 0.04, 2, 1, rnd=0.137 + 0.21 * f_ + 0.0 * i); ornament(b, 0.05, L - 0.05, a + 0.28, a + 0.76, -0.006, k.swag if f_ % 2 else k.scroll)
                b.wall(0, L, a, c, 0, ho, k.wall, 0.12, T); b.box(0.0, L, -0.05, 0.02, a + 0.80, a + 0.90, T, 'blr'); b.box(0, L, -0.035, 0.02, c - 0.56, c - 0.42, T, 'blr')
        ring = lambda r0, z0, r1, z1, m=T: [b.quad((*P(i, r0), z0), (*P(i + 1, r0), z0), (*P(i + 1, r1), z1), (*P(i, r1), z1), m, smooth=sid) for i in range(6)]
        ring(R0, a - 0.02, R0 + 0.07, a + 0.03); ring(R0 + 0.07, a + 0.03, R0 + 0.07, a + 0.11); ring(R0 + 0.07, a + 0.11, R0, a + 0.15)
    corb = [(0.18, -1.05), (0.34, -0.86), (0.42, -0.62), (0.70, -0.40), (0.98, -0.24), (1.16, -0.10), (1.22, 0.0)]
    for (r0, z0), (r1, z1) in zip(corb, corb[1:]): ring(r0, zb[0] + z0 * 0.62, r1, zb[0] + z1 * 0.62)
    zt = zb[3]; [ring(R0 + r0, zt + z0, R0 + r1, zt + z1) for (r0, z0), (r1, z1) in zip(((0, -0.10), (0.05, -0.06), (0.08, 0.04), (0.20, 0.12), (0.22, 0.24), (0.02, 0.30)), ((0.05, -0.06), (0.08, 0.04), (0.20, 0.12), (0.22, 0.24), (0.02, 0.30), (0.02, 0.31)))]
    # turret with a lit ring of windows and a dome of scales
    zz, r1 = zt + 0.30, 1.02; yo = -0.12
    for i in range(12):
        p, q = [(xc - r1 * math.cos(math.pi * j / 6), yo - r1 * math.sin(math.pi * j / 6)) for j in (i, i + 1)]; L = math.hypot(q[0] - p[0], q[1] - p[1])
        with b.at(x=p[0], y=p[1], rot=math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))):
            win = i in (1, 2, 3, 4); ho = [(0.09, L - 0.09, zz + 0.50, zz + 1.72, 0)] if win else []
            if win: H.pane(b, 0.09, L - 0.09, zz + 0.50, zz + 1.72, 0.06, k, 0.035, 2, 1, rnd=0.771)
            b.wall(0, L, zz, zz + 2.05, 0, ho, k.wall, 0.08, T); b.box(0, L, -0.04, 0.02, zz + 1.76, zz + 1.86, T, 'blr'); b.box(0, L, -0.04, 0.02, zz + 0.38, zz + 0.47, T, 'blr')
    sc_ = scales('g203_scale', 6); zd = zz + 2.05; b.lathe([(r1 + 0.02, 0), (r1 + 0.20, 0.08), (r1 + 0.22, 0.16), (r1 + 0.08, 0.20)], T, 16, xc, yo, zd - 0.02); b.lathe([(r1 + 0.10, 0.18), (r1 + 0.12, 0.42), (r1 * 0.98, 0.80), (r1 * 0.72, 1.18), (r1 * 0.42, 1.48), (0.20, 1.70), (0.12, 1.95)], sc_, 16, xc, yo, zd); b.lathe([(0.13, 1.92), (0.17, 2.0), (0.10, 2.06), (0.05, 2.14), (0.10, 2.25), (0.10, 2.32), (0.03, 2.42), (0.022, 2.95), (0, 3.05)], k.brass, 8, xc, yo, zd)
    # right side: wide windows with curved balconies
    x = 4.95; W2 = 1.34
    for i, (h, ar, kick) in enumerate(((2.55, 0.62, 0.3), (2.40, 0.0, 0.3), (2.35, 0.62, 0.3))): hs[i + 1].append(french(b, x - W2 / 2, zs[i + 1] + 0.16, W2, h, 0, k, arch=ar, hood='none' if ar else 'cornice', cols=2, consoles=False, kick=kick)); whip_rail(b, x - 1.12, x + 1.12, 0, zs[i + 1] + 0.16, k, 0.66 - 0.06 * i, 0.94, 5)
    for i in (1, 3): ornament(b, x - 0.50, x + 0.50, zs[i] + 2.86, zs[i] + 3.12, -0.055, k.swag)
    for xx in (3.75, 4.65, 5.55): hs[4].append(french(b, xx - 0.32, zs[4] + 0.52, 0.64, 1.45, 0, k, arch=0.32, hood='none', kick=0, sill=True, frame=0.10, transom=0.1, key=False))
    for xx in (0.60,): hs[4].append(french(b, xx - 0.28, zs[4] + 0.52, 0.56, 1.40, 0, k, arch=0.28, hood='none', kick=0, sill=True, frame=0.10, transom=0.1, key=False))
    for i in (1, 2, 3, 4): b.cornice(0, w, 0, zs[i] - 0.12, BANDS, T)
    b.quad((3.05, -0.012, zs[4] - 0.62), (w - 0.35, -0.012, zs[4] - 0.62), (w - 0.35, -0.012, zs[4] - 0.18), (3.05, -0.012, zs[4] - 0.18), tile_band('g203_tiles'))
    with left_side(b): sh = [H.sash_window(b, 5.0, zs[1] + 1.0, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 2.9, zs[2] + 0.8, 0.85, 1.6, 0, k, hood='cornice', frame=0.10, shutters=k.door), H.sash_window(b, 5.0, zs[3] + 0.8, 0.85, 1.5, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 5.0, zs[2] + 0.8, 0.85, 1.6, 0, k, hood='cornice', frame=0.10, shutters=k.door), H.sash_window(b, 3.1, zs[4] + 0.6, 0.8, 1.3, 0, k, hood='cornice', frame=0.10), side_balcony(b, 2.75, zs[1] + 0.14, k)]; left_life(b, k, zs, lamp=5.2, grille=False); H.cables(b, 0, 6.8, 0, zs[3] - 0.45, k, 2, 9); ivy_wall(b, [(0.7, 13.2), (1.0, 10.5), (0.6, 8.0), (0.9, 4.6), (0.6, 0.2)], 0, k, n=15, width=0.6, loose=2); H.ac_unit(b, 3.6, 0, zs[3] + 0.5, k); painted_wall(b, 0.75, 4.35, 1.35, 3.95, 'g203_ad', boza_art(), k, 2, power=2.6)
    house_body(b, w, zs, k, hs, (k.rust, k.wall), sh=sh); z = zs[5]
    for xx in (3.10, w - 0.30): b.box(xx, xx + 0.30, -0.05, 0, zs[1] + 0.05, z - 0.10, T, 'btu')
    top = [(0.0, z + 0.35), (2.9, z + 0.35), (3.2, z + 0.62), (3.7, z + 0.82), (4.25, z + 1.12), (4.95, z + 1.26), (5.65, z + 1.12), (6.2, z + 0.82), (6.5, z + 0.62), (w, z + 0.62)]                # wavy gable
    b.face([(0, 0, z), (w, 0, z)] + [(p, 0, q) for p, q in top[::-1]], k.wall); b.cornice(0, w, 0, z - 0.08, [(0, 0), (0.05, 0.03), (0.08, 0.09), (0.20, 0.15), (0.22, 0.22), (0.22, 0.28), (0, 0.32)], T)
    for (xa, za), (xb, zb_) in zip(top, top[1:]): b.quad((xa, -0.07, za - 0.02), (xb, -0.07, zb_ - 0.02), (xb, -0.07, zb_ + 0.10), (xa, -0.07, za + 0.10), T); b.quad((xa, -0.07, za + 0.10), (xb, -0.07, zb_ + 0.10), (xb, 0.24, zb_ + 0.10), (xa, 0.24, za + 0.10), T); b.quad((xb, 0.24, zb_ - 0.6), (xa, 0.24, za - 0.6), (xa, 0.24, za + 0.10), (xb, 0.24, zb_ + 0.10), k.plain); b.quad((xa, 0.0, za - 0.02), (xb, 0.0, zb_ - 0.02), (xb, -0.07, zb_ - 0.02), (xa, -0.07, za - 0.02), T)
    with BB.own(b, 32): b.quad((0, 0.24, z - 0.1), (0, 0, z - 0.1), (0, 0, top[0][1]), (0, 0.24, top[0][1]), k.plain); b.quad((w, 0, z - 0.1), (w, 0.24, z - 0.1), (w, 0.24, top[-1][1]), (w, 0, top[-1][1]), k.plain)
    ornament(b, x - 0.62, x + 0.62, z + 0.36, z + 0.92, -0.006, k.cart); b.quad((0, 0.24, z + 0.1), (w, 0.24, z + 0.1), (w, KB.DEEP, z + 0.1), (0, KB.DEEP, z + 0.1), k.zinc2); big_chimney(b, 3.9, 5.4, z + 0.1, 1.25, 0.7, 2.3, k, 4); antenna(b, 5.9, 3.2, z + 0.1, k, 2.9, 5, 0.46, 15); sat_dish(b, 4.75, 2.4, z + 1.35, k, 0.42, -45); b.tube([(4.75, 2.4, z), (4.75, 2.4, z + 1.55)], 0.03, k.zinc, 5); return house_end(b, 5.7, 5)


def scales(name, seed=0, a='#4f7f7a', b_='#7fa39a'):
    """Copper dome covered with round scales, green with age."""
    A, B_ = C(a), C(b_)

    def f(q):
        u, v = q.uv[:, 0] * 26, q.uv[:, 1] * 13; j = np.floor(v); i = np.floor(u + 0.5 * (j % 2)); fu, fv = u + 0.5 * (j % 2) - i - 0.5, v - j; d = np.hypot(fu * 1.15, 1 - fv); e = step(d, 0.62, 0.52) * 0 + step(np.abs(d - 0.60), 0.0, 0.10); r = rand(i, j, seed=seed); n = q.fbm(4, 4, 0.6, seed); c = mix(A, B_, np.clip(0.35 * r + 0.75 * n, 0, 1)); c = sc(c, (0.55 + 0.45 * e) * (0.80 + 0.35 * (1 - fv))); c = mix(c, C('#5a4030'), step(n + 0.2 * r, 0.40, 0.25) * 0.6); return dict(c=c, h=e * 0.006 + (1 - fv) * 0.008, paint=0.0, rough=0.55)
    return S.Mat(name, f, avg=A, rough=0.55, spec=0.45)


def tile_band(name, seed=1):
    """Glazed frieze: white and blue tulips on turquoise."""
    from PIL import Image, ImageDraw, ImageFilter
    k = 3; W_, H_ = 640 * k, 88 * k; im = Image.new('RGB', (W_, H_), '#2f7f8c'); d = ImageDraw.Draw(im); n = 9; d.rectangle((0, 0, W_, 7 * k), fill='#e8dfc6'); d.rectangle((0, H_ - 7 * k, W_, H_), fill='#e8dfc6')
    for i in range(n):
        x = W_ * (i + 0.5) / n; y = H_ * 0.80
        for s, c in ((1.0, '#f1ead6'), (0.62, '#b9423a' if i % 2 else '#1f3f7a')): d.polygon([(x, y - 48 * k * s), (x + 15 * k * s, y - 30 * k * s), (x + 11 * k * s, y - 8 * k * s), (x, y), (x - 11 * k * s, y - 8 * k * s), (x - 15 * k * s, y - 30 * k * s)], fill=c)
        for sg in (-1, 1): d.arc((x + sg * 24 * k - 17 * k, y - 34 * k, x + sg * 24 * k + 17 * k, y + 6 * k), 180 if sg < 0 else 270, 270 if sg < 0 else 360, fill='#f1ead6', width=3 * k); d.ellipse((x + sg * 34 * k - 4 * k, y - 20 * k, x + sg * 34 * k + 4 * k, y - 12 * k), fill='#e0b45a')
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(k * 0.4)).resize((640, 88), Image.LANCZOS), np.float32) / 255; a = np.where(a < 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4); m = S.printed(name, np.dstack([a, np.ones(a.shape[:2])]).astype(np.float32), 0.3, 0.2); m.coat = 0.6; m.detail = 1.3; return m


def terrace_d(b, w, z, k, br):
    """The roof of the workshop house as one sees it from the lane, 10 to 60 m away and from above: two laid tables, a bench with kilims, a rug, pots, a lit skylight between low walls.
    Nothing but the chimney is higher than the parapet: from 26 m on the house is a box with five pictures (kits.js boxes), and what stands up there on the cards of the walls (vine, bulbs, washing) was a torn cut-out."""
    t = z + 0.02; y1 = KB.DEEP
    for x0, x1 in ((0.0, 0.22), (w - 0.22, w)): b.box(x0, x1, 0.24, y1, t, z + 0.46, br, 'bu'); slabs_y(b, x0 - 0.02, x1 + 0.02, 0.29, y1, z + 0.46, z + 0.53, k.cope, 1.3)
    b.box(0.22, w - 0.22, y1 - 0.22, y1, t, z + 0.46, br, 'bulr'); slabs(b, 0.22, w - 0.22, y1 - 0.24, y1 + 0.02, z + 0.46, z + 0.53, k.cope, 1.3)
    rug = S.printed('p_rug', kilim(3, 160, 96), 0.3, 0.95); b.face([(1.0, 1.75, t + 0.008), (4.5, 1.75, t + 0.008), (4.5, 3.95, t + 0.008), (1.0, 3.95, t + 0.008)], rug, [(0, 0), (1, 0), (1, 1), (0, 1)])
    red, blue = S.cloth('r204_red', '#b8402e', '#f1e6d0', 'check', 12), S.cloth('r204_blue', '#2f6f8c', '#f1e6d0', 'check', 12)
    with b.at(z=t): table_set(b, 1.72, 2.55, k, red, (20, 200)); table_set(b, 3.78, 3.10, k, blue, (-15, 160))
    bench(b, 2.15, w - 0.26, y1 - 0.26, t, k)
    with b.at(x=3.75, y=5.15, z=t, scale=0.56): p_skylight(b, k)
    for x, y, p, q, s in ((0.55, 1.25, 'geranium', 'tin:red', 1.05), (0.52, 1.80, 'hydrangea', 'bucket:white', 1.05), (0.55, 3.75, 'basil', 'tin:gold', 1.0), (4.86, 1.55, 'geranium', 'clay', 1.0), (4.88, 2.15, 'basil', 'glazed:turquoise', 0.95), (0.60, 4.55, 'geranium', 'tin:green', 1.0)): KP.potted(b, x, y, t, p, q, s, LOOK, **(dict(col='pink') if q == 'tin:green' else {}))
    lantern(b, 1.2, 5.02, z + 1.30, k, 1.0, 0.9)


def galata_d():
    """Narrow brick workshop house: wide lit studio windows under flat arches, instrument maker below, a small roof garden."""
    b = B('galata_d', 204); b.lean = lambda z: z > 4.7 or z < 0; k = GK(204, '#ded3bf', '#e4d9c4', '#28434a'); br = S.brick('g204_brick', '#b56a52', '#97523e', '#c6b8a2', seed=204, dirt=0.55, tint=0.7); w = 5.4; zs = (0, 4.15, 7.45, 10.65, 13.75); hs = [[] for _ in range(4)]; T = k.trim; k.inner = S.paintwood('g204_in', '#a06a3a', 'v', 0.12, 0.2, 5, tint=0.0); k.plain = S.plaster('g204_side', '#a9b9c4', 0.70, 'brick', 9, tint=True)
    sz = S.printed('g204_saz', saz_picture(), 0.0, 0.5, emit=0.34); sz.glow = lin('#ffcf8a') * 0.10; hs[0].append(shop_niche(b, 0.45, 3.65, 0.16, 2.80, 0, k, sz, sign('g204_sign', 'NEFES MÜZİK', 620, 88, '#23383d', '#f0d59a', 'Barlow-600', spacing=10, border='#a9854a', emit=0.12), 0.0, 1.0, 0.45, 1, 1.25, goods=drum_goods)); hs[0].append(H.door(b, 4.12, 0.30, 0.94, 2.70, 0, k, arch=0.0, lamp=True)); b.light(5.30, -0.42, 2.45, '#ffc68a', 1.2, 0.08)
    for i in range(1, 4):
        z = zs[i] + (0.12 if i == 1 else 0.72); h = 2.45 if i == 1 else 1.80; X = ((0.50, 1.95), (2.95, 1.95)) if i != 1 else ((0.50, 1.95), (2.95, 1.95))
        for x, ww in X: hs[i].append(studio_window(b, x, z, ww, h, 0, k, 0.22))
    balcony(b, 0.28, 5.12, zs[1] + 0.12, 0, k, 0.60, 'iron', 4, bh=0.33)          # (its consoles end above the board: 0.46 high they stood in it as four bright blocks)
    for i in (1, 2, 3): b.cornice(0, w, 0, zs[i] - 0.14, [(0, 0), (0.05, 0.03), (0.06, 0.12), (0.06, 0.18), (0.10, 0.20), (0.10, 0.25), (0, 0.28)], T)
    with left_side(b): sh = [H.sash_window(b, 4.9, zs[1] + 0.8, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 2.2, zs[2] + 0.8, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 4.9, zs[3] + 0.7, 0.85, 1.5, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 4.9, zs[2] + 0.8, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 1.3, zs[1] + 0.9, 0.80, 1.4, 0, k, hood='cornice', frame=0.10)]; chimney_breast(b, 3.35, 4.25, zs[1] + 1.35, zs[4] + 2.1, k, br); ivy_wall(b, [(0.7, zs[4] - 0.5), (0.9, 10.5), (0.6, 7.6), (0.9, 4.6)], 0, k, n=15, width=0.6, loose=2); H.cables(b, 0, 6.8, 0, zs[2] - 0.5, k, 3, 10); OW.downpipe(b, 6.6, zs[4] - 0.2 - 0.45, k.zinc, k.iron); left_life(b, k, zs, lamp=None, grille=False, box=None, gone=[(6.02, 3.25, 0.30, 0.46), (6.10, 1.62, 0.24, 0.30)]); H.ac_unit(b, 2.25, 0, zs[3] + 0.5, k); painted_wall(b, 0.6, 5.6, 0.95, 4.15, 'g204_mural', plak_art(), k, 3, power=2.2, age=0.35)
    house_body(b, w, zs, k, hs, (k.rust, br), sh=sh); z = zs[4]
    for x in (0.0, 2.55, w - 0.30): b.box(x, x + 0.30, -0.06, 0, zs[1] + 0.14, z - 0.10, br, 'btu')
    for i in range(int(w / 0.30)): x = 0.03 + i * 0.30; b.box(x, x + 0.17, -0.10, 0, z - 0.34, z - 0.10, br, 'btu')
    b.cornice(0, w, 0, z - 0.10, [(0.0, 0), (0.12, 0.02), (0.14, 0.10), (0.24, 0.16), (0.26, 0.24), (0, 0.27)], T); b.box(0, w, 0, 0.24, z + 0.1, z + 0.72, br, 'bu'); slabs(b, -0.05, w + 0.05, -0.05, 0.29, z + 0.72, z + 0.80, k.cope); b.quad((0, 0.24, z + 0.02), (w, 0.24, z + 0.02), (w, KB.DEEP, z + 0.02), (0, KB.DEEP, z + 0.02), k.pave)
    terrace_d(b, w, z, k, br); big_chimney(b, 1.2, 5.6, z, 1.1, 0.7, 2.1, k, 3, br); return house_end(b, 4.6, 4)


def studio_window(b, x, z, w, h, y, k, arch=0.22):
    """Wide workshop window under a flat arch: three parts, iron bars, stone sill and stone key blocks. Returns the hole."""
    e = y + 0.14; x1, z1 = x + w, z + h; rn = float(b.r.random()); T = k.trim; zs = z1 - arch; p = arch_pts(x, x1, zs, arch); g = e + 0.03; b.face([(x, g, z), (x1, g, z)] + [(q[0], g, q[1]) for q in p[::-1]], k.glass, [(0, 0), (1, 0)] + [((q[0] - x) / w, (q[1] - z) / h) for q in p[::-1]], rn); m = k.sash
    for i in range(4): a = x + (w - 0.055) * i / 3; b.box(a, a + 0.055, e, g + 0.01, z, zs + (0.0 if i in (0, 3) else arch * 0.86), m, 'btu')
    for zz in (z, z + (zs - z) * 0.72, zs - 0.05): b.box(x, x1, e - 0.004, g + 0.01, zz, zz + 0.05, m, 'blr')
    for i in range(3): a = x + w * (i + 0.5) / 3; b.box(a - 0.010, a + 0.010, e + 0.01, g + 0.01, z + 0.05, zs, m, 'btu')
    b.box(x + 0.04, x1 - 0.04, e + 0.008, g + 0.01, z + (zs - z) * 0.36, z + (zs - z) * 0.36 + 0.022, m, 'blrt'); q = arch_pts(x - 0.14, x1 + 0.14, zs, arch + 0.20); o = 0.045
    for i in range(len(p) - 1): A0, A1, C0, C1 = p[i], p[i + 1], q[i], q[i + 1]; b.quad((A0[0], y - o, A0[1]), (A1[0], y - o, A1[1]), (C1[0], y - o, C1[1]), (C0[0], y - o, C0[1]), T); b.quad((C0[0], y - o, C0[1]), (C1[0], y - o, C1[1]), (C1[0], y, C1[1]), (C0[0], y, C0[1]), T); b.quad((A0[0], y, A0[1]), (A1[0], y, A1[1]), (A1[0], y - o, A1[1]), (A0[0], y - o, A0[1]), T)
    c = (x + x1) / 2; b.prism([(c - 0.09, z1 - 0.03), (c + 0.09, z1 - 0.03), (c + 0.13, z1 + 0.27), (c - 0.13, z1 + 0.27)], y - 0.09, y, T, caps='near'); b.bevbox(x - 0.12, x1 + 0.12, y - 0.11, y + 0.03, z - 0.10, z, T, 0.014, 'b'); return (x, x1, z, z1, arch)


def drum_goods(b, x0, x1, z, y):
    """Hand drums, a violin case and a gramophone in the window of the instrument maker."""
    sk, wd, br = S.flat('deri', '#eadfc6', 0.7, dirt=0), S.wood('darb', '#8a4a26', 'v', 0, 0.2, 3), S.metal('gram_brass', '#b98f45', 0.1, 3, bare=True, gloss=0.25)
    for i, t in enumerate((0.10, 0.27, 0.86)): x = x0 + (x1 - x0) * t; s = 0.9 + 0.25 * (i % 2); b.lathe([(0.11 * s, 0), (0.075 * s, 0.12 * s), (0.07 * s, 0.20 * s), (0.14 * s, 0.34 * s), (0.145 * s, 0.40 * s)], wd if i % 2 else br, 10, x, y + 0.05 * (i % 2), z); b.lathe([(0.145 * s, 0.40 * s), (0, 0.405 * s)], sk, 10, x, y + 0.05 * (i % 2), z)
    x = x0 + (x1 - x0) * 0.58; b.bevbox(x - 0.17, x + 0.17, y - 0.16, y + 0.16, z, z + 0.16, wd, 0.015, 'b'); b.lathe([(0.13, 0.165), (0.13, 0.175), (0, 0.176)], S.flat('plak', '#1a1a1c', 0.3, dirt=0, spec=0.8), 14, x, y, z); b.tube([(x + 0.12, y + 0.10, z + 0.16), (x + 0.15, y + 0.12, z + 0.36), (x + 0.06, y + 0.06, z + 0.44)], [0.018, 0.022, 0.030], br, 6)
    with b.at(x=x + 0.06, y=y + 0.06, z=z + 0.44, ry=-38, rx=38): b.lathe([(0.03, 0), (0.06, 0.12), (0.12, 0.22), (0.22, 0.275), (0.235, 0.285), (0.20, 0.280), (0.11, 0.222), (0.05, 0.115), (0.0, 0.06)], br, 12)


def tiled(name, a='#1f6f72', b_='#2f8c88', joint='#d9d2bf', size=(0.30, 0.10), seed=0, tint=0.0):
    """Glazed wall tiles laid in bond: every tile has its own shade, the glaze mirrors the lamps."""
    A, B2 = C(a), C(b_)
    def f(q): d, r, (fx, fy), _ = courses(q.u, q.v, size[0], size[1], 0.006, 0, 0.5, seed); m = step(d, 0, 0.004); n = q.fbm(5, 4, 0.6, seed + 1); c = mix(A, B2, r); c = sc(c, 0.80 + 0.40 * n); jc = sc(C(joint), 0.45 + 0.4 * n); c = mix(jc, c, m); c = sc(c, 1 - 0.5 * step(q.ao, 0.15, 0.9)); return dict(c=c, h=m * (0.003 + 0.0015 * (fx * (r - 0.5))), paint=tint * m, rough=mix(np.full(q.n, 0.8, np.float32), 0.16, m))
    return S.Mat(name, f, avg=(A + B2) * 0.45, rough=0.2, spec=0.6, coat=0.5)


def flower_goods(b, x0, x1, z, y, seed=3):
    """Buckets full of cut flowers on two steps."""
    r = np.random.default_rng(seed); zn = S.metal('kova', '#8d979a', 0.15, 3, bare=True, gloss=0.35); F = [S.leaf(f'cicek{i}', c, c2, 40 + i) for i, (c, c2) in enumerate((('#e23f5a', '#ff8a9a'), ('#f0b429', '#ffe07a'), ('#f2ece0', '#ffffff'), ('#c24fc0', '#e79ae0'), ('#e8662a', '#ffa35e')))]; g = S.leaf('sap', '#3f6e34', '#7da35a', 45); n = max(3, round((x1 - x0) / 0.30))
    for i in range(n):
        x = x0 + (x1 - x0) * (i + 0.5) / n; bk = i % 2; zz = z + 0.26 * bk; yy = y + (0.20 if bk else -0.14); b.lathe([(0.075, 0), (0.105, 0.24), (0.108, 0.25), (0.09, 0.24)], zn, 6, x, yy, zz)
        crown(b, x, yy, zz + 0.36, 0.13, 0.13, 0.10, g, 5, 0.09, seed=int(r.integers(999)), wind=0); crown(b, x, yy - 0.02, zz + 0.47, 0.16, 0.15, 0.11, F[int(r.integers(5))], 14, 0.075, seed=int(r.integers(999)), wind=0, core=0.7)


def galata_e():
    """Low corner shop of two storeys: flowers behind tiled piers, three tall windows, and on the roof a tea garden under vines and light bulbs."""
    b = B('galata_e', 205); b.lean = lambda z: z < 0; k = GK(205, '#efe9dc', '#efe7d6', '#27504a'); k.wall = S.plaster('g205_wall', '#f1ebdf', 0.40, 'brick', 205, tint=True, peel=0.4); k.plain = S.plaster('g205_side', '#e9e1d2', 0.60, 'brick', 206, tint=True); k.inner = S.paintwood('g205_in', '#b98a52', 'v', 0.12, 0.2, 5, tint=0.0); ti = tiled('g205_tile', seed=5); T = k.trim; w = 7.0; zs = (0, 4.05, 7.75); hs = [[], []]
    bk = S.plaster('g205_back', '#d7c79c', 0.2, 'brick', 8, tint=False); hs[0].append(shop_niche(b, 0.50, 4.95, 0.16, 2.95, 0, k, bk, sign('g205_sign', 'GÜL BAHÇESİ', 760, 84, '#1c3d38', '#f4dfae', 'Barlow-600', spacing=16, border='#b08a4a', emit=0.12), 0.0, 1.10, 0.42, 1, 1.35, goods=flower_goods, bars=3)); hs[0].append(H.door(b, 5.62, 0.30, 0.96, 2.60, 0, k, arch=0.36, lamp=False)); wall_lantern(b, 5.32, 2.35, k, power=1.8)
    BB.awn(b, 0.35, 5.10, -0.09, 3.16, S.cloth('aw_g205', '#c2506a', '#f7efe2', 'stripe', 13), k, 0.95, 0.42, 0.18, 13)
    for i, x in enumerate((0.62, 1.12, 1.62, 2.12, 2.62, 3.12)):                    # buckets and pots in front of the window
        if i % 2: H.foliage(b, x, -0.34, 0.52, 0.22, k, 22, i % 3); jar(b, x, -0.34, 0, k.terra, 0.85, 1)
        else: b.bevbox(x - 0.22, x + 0.22, -0.52, -0.12, 0, 0.36, k.woodh, 0.012, 'b'); H.foliage(b, x, -0.32, 0.50, 0.25, k, 26, (i // 2) % 3)
    for i, x in enumerate((0.72, 3.03, 5.34)): hs[1].append(french(b, x, zs[1] + 0.20, 1.02, 2.55, 0, k, arch=0.30, hood='none', consoles=False, transom=0.40)); ornament(b, x + 0.05, x + 0.97, zs[1] + 2.93, zs[1] + 3.22, -0.004, k.swag)
    balcony(b, 0.30, w - 0.30, zs[1] + 0.20, 0, k, 0.62, 'iron', 5); [H.pot_plant(b, x, -0.36, zs[1] + 0.22, k, 0.95, i % 3) for i, x in enumerate((0.55, 2.35, 4.75, 6.45))]; [H.foliage(b, x, -0.60, zs[1] + 1.02, 0.24, k, 14, i % 3) for i, x in enumerate((1.3, 1.75, 3.6, 5.6, 6.0))]
    b.cornice(0, w, 0, zs[1] - 0.12, BANDS, T)
    with left_side(b): sh = [H.sash_window(b, 5.1, zs[1] + 0.9, 0.85, 1.6, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 2.0, zs[1] + 0.9, 0.85, 1.6, 0, k, hood='cornice', frame=0.10, shutters=k.door)]; left_life(b, k, zs, lamp=5.3, grille=True); ivy_wall(b, [(3.6, 7.4), (3.9, 5.8), (3.5, 3.6), (3.8, 1.2)], 0, k, n=14, width=0.4, loose=1); H.cables(b, 0, 6.8, 0, zs[1] - 0.4, k, 2, 5)
    house_body(b, w, zs, k, hs, (ti, k.wall), sh=sh); z = zs[2]
    for x, to in ((0.0, 1), (w, -1)): OW.quoins(b, x, zs[1] + 0.05, z - 0.55, k.rust, to, 0.50, 0.33, first=1)
    main_cornice(b, 0, w, 0, z + 0.04, k, 0.50, 0.34, 0.70, None); z += 0.04
    # roof garden: balusters to the street, vines, tables, plants, a small house at the back
    b.box(0, w, -0.02, 0.24, z, z + 0.12, T, 'bu'); n = 6; g = (w - 0.4) / n
    for i in range(n): a = 0.2 + g * i; ornament(b, a + 0.12, a + g - 0.12, z + 0.12, z + 0.78, 0.05, k.bal)
    for i in range(n + 1): a = 0.2 + g * i; b.box(a - 0.12, a + 0.12, -0.01, 0.22, z + 0.12, z + 0.80, T, 'btu')
    b.bevbox(-0.03, w + 0.03, -0.05, 0.27, z + 0.78, z + 0.90, T, 0.02, 'b'); fl = 0.42; b.quad((0, 0.24, z + fl), (w, 0.24, z + fl), (w, KB.DEEP, z + fl), (0, KB.DEEP, z + fl), k.pave); [b.box(x, x + 0.22, 0.24, 3.9, z - 0.06, z + 0.80, k.plain, 'fbu') for x in (0.0, w - 0.22)]; [b.bevbox(x - 0.03, x + 0.25, 0.2, 3.9, z + 0.78, z + 0.88, T, 0.02, 'b') for x in (0.0, w - 0.22)]
    zf = z + fl; yh = 3.9; hh = 2.75; k3 = _with(k, k.glass); b.wall(0.0, w, zf, zf + hh, yh, [french(b, x, zf + 0.02, 0.95, 2.15, yh, k3, hood='none', consoles=False, kick=0.2) for x in (0.9, 2.5, 4.9)], k.wall, 0.2, T); b.cornice(0, w, yh, zf + hh - 0.05, [(0, 0), (0.06, 0.03), (0.16, 0.10), (0.18, 0.18), (0, 0.22)], T); b.quad((0, yh, zf + hh + 0.15), (w, yh, zf + hh + 0.15), (w, KB.DEEP, zf + hh + 0.15), (0, KB.DEEP, zf + hh + 0.15), k.zinc2)
    for x, fl_ in ((0.0, True), (w, False)): b.face([(x, yh, z - 0.06), (x, KB.DEEP, z - 0.06), (x, KB.DEEP, zf + hh + 0.1), (x, yh, zf + hh + 0.1)], k.plain, flip=fl_)
    pergola(b, 0.55, 4.55, 0.75, 3.35, zf, k, 2.35, 3, 8, vine=False); vine_roof(b, 0.35, 4.75, 0.45, 3.35, zf + 2.55, k, 60, 8); [bulbs(b, (0.5, y, zf + 2.28), (4.6, y, zf + 2.28), 9, k, 0.16, 0.5, every=2) for y in (0.62, 2.2)]; bulbs(b, (4.6, 0.62, zf + 2.3), (6.75, 0.55, zf + 2.55), 6, k, 0.22, 0.5, every=2); pole(b, 6.78, 0.55, zf, 2.55, k)
    with b.at(z=zf): table_set(b, 1.55, 1.35, k, S.cloth('g205_cl', '#c8433a', '#f3ead8', 'check', 8), (20, 170)); table_set(b, 3.45, 1.45, k, S.cloth('g205_cl2', '#3f7a86', '#f3ead8', 'check', 8), (0, 200)); tree_pot(b, 5.25, 0.85, 0, k, 1.35, 'boug'); tree_pot(b, 6.35, 0.95, 0, k, 1.45, 'olive'); tree_pot(b, 5.9, 3.2, 0, k, 1.3, 'cypress')
    [H.foliage(b, x, 0.12, z + 0.98, 0.21, k, 12, i % 3) for i, x in enumerate((0.5, 0.95, 2.4, 3.9, 4.35, 5.6))]; big_chimney(b, 5.9, 5.4, zf + hh + 0.15, 1.0, 0.7, 1.4, k, 3)
    return house_end(b, 6.1, 2, (0.95, 0.9), split=3.9)


def galata_f():
    """Narrow timber house of three storeys over a shut workshop: weather boards, a deep bay on two floors, green shutters, ivy up to the gable."""
    b = B('galata_f', 206); b.lean = lambda z: z > 6 or z < 0; k = GK(206, '#efe8da', '#e9e2d2', '#2c4636'); wood = lambda n, c, t=1.0: S.paintwood(n, c, 'u', 0.17, 0.55, 206, tint=t, lap=True); k.wall = wood('g206_wall', '#efe8da'); k.plain = S.brick('g206_side', '#a8644e', '#87493a', '#b5a78f', seed=206, dirt=0.65, tint=0.35); k.shut = S.paintwood('g206_shut', '#35604a', 'v', 0, 0.08, 7, tint=0.0); k.para = k.wall; w = 5.0; zs = (0, 3.55, 6.65, 9.75); hs = [[] for _ in range(3)]; T = k.trim; z = zs[3]
    # ground floor: roller shutter that somebody painted, house door with a lamp, a bench of pots
    b.quad((0.42, 0.16, 0.10), (2.92, 0.16, 0.10), (2.92, 0.16, 2.62), (0.42, 0.16, 2.62), roller_art('g206_roll')); hs[0].append((0.42, 2.92, 0.10, 2.62, 0)); b.box(0.36, 2.98, -0.10, 0.10, 2.62, 2.86, k.shut, 'b'); hs[0].append(H.door(b, 3.62, 0.30, 0.92, 2.55, 0, k, arch=0.30, lamp=False)); wall_lantern(b, 3.28, 2.55, k, power=2.4)
    for i, x in enumerate((0.55, 1.05, 2.70)): jar(b, x, -0.30, 0, k.terra, 0.9 + 0.15 * (i % 2), 1); H.foliage(b, x, -0.30, 0.58, 0.24, k, 24, i)
    # the bay
    BB.cumba(b, 0.62, 3.55, zs[1] + 0.25, zs[3] - 0.10, k, 0.78, 2, 3, 0.0, k.wall, 'cornice', True, 0.0, True, True, True, k.shut, left=True)
    for i in (1, 2): z0 = zs[i] + 0.80; hs[i].append(H.sash_window(b, 3.98, z0, 0.66, 1.55, 0, k, frame=0.09, hood='cornice', flowers=True) if i == 1 else KB.closed_shutters(b, 3.98, z0, 0.66, 1.55, 0, k, k.shut))
    for i in (1, 2): b.cornice(0, w, 0, zs[i] - 0.10, [(0, 0), (0.05, 0.03), (0.06, 0.12), (0.10, 0.16), (0, 0.20)], T)
    for x in (0.0, w - 0.18): b.box(x, x + 0.18, -0.035, 0, zs[1] + 0.1, z, T, 'btu')
    with left_side(b): sh = [H.sash_window(b, 4.9, zs[1] + 0.8, 0.80, 1.5, 0, k, hood='cornice', frame=0.10, shutters=k.shut), H.sash_window(b, 4.9, zs[2] + 0.8, 0.80, 1.5, 0, k, hood='cornice', frame=0.10), H.sash_window(b, 1.6, zs[2] + 0.8, 0.80, 1.5, 0, k, hood='cornice', frame=0.10, shutters=k.shut)]; left_life(b, k, zs, lamp=5.4, grille=True, eaves=0.33); ivy_wall(b, [(3.0, 8.9), (3.4, 7.7), (3.0, 6.3), (3.5, 4.4), (3.1, 2.5), (3.4, 0.2)], 0, k, n=30, width=0.78, loose=2); H.cables(b, 0, 6.8, 0, zs[2] - 0.35, k, 2, 8)
    house_body(b, w, zs, k, hs, (k.rust, k.wall), sh=sh)
    # gable to the street with a lit attic window, steep tiled roof with deep carved eaves
    rise = 2.35; m = w / 2; b.wall(0, w, z, z + 0.02, 0, [], k.wall, 0.1, T, top=[(0, z + 0.02), (m, z + rise), (w, z + 0.02)]); e = 0.42; hw = 0.42; b.box(m - hw, m + hw, -0.03, 0.0, z + 0.55, z + 1.60, T, 'b'); H.pane(b, m - hw + 0.08, m + hw - 0.08, z + 0.62, z + 1.52, -0.04, k, rows=2, cols=2, rnd=0.31); b.bevbox(m - hw - 0.08, m + hw + 0.08, -0.12, 0, z + 0.47, z + 0.55, T, 0.012, 'b'); s_ = rise / m
    tl = clay('g206_clay', lambda q: (q.y, np.abs(q.x - m) * math.hypot(1, s_)), 0.21, 0.34, seed=6, age=0.8); tr = TR.Stuff(206, 'old', 0.6, 0.0, 0.35)
    for sg in (-1, 1): xe = m + sg * (m + 0.30); ze = z + rise - s_ * (m + 0.30); Q = [(xe, -e, ze), (m, -e, z + rise + 0.10), (m, KB.DEEP, z + rise + 0.10), (xe, KB.DEEP, ze)]; TR.slope(b, (xe, KB.DEEP, ze), (xe, -e, ze), (m, -e, z + rise + 0.05), (m, KB.DEEP, z + rise + 0.05), tr, seed=6, sag=0.03) if sg < 0 else b.face(Q, tl, flip=True); U_ = [(xe, -e, ze - 0.08), (m, -e, z + rise + 0.02), (m, 0, z + rise + 0.02), (xe, 0, ze - 0.08)]; b.face(U_, k.shut, flip=sg < 0); b.face([(xe, -e - 0.02, ze - 0.14), (m, -e - 0.02, z + rise - 0.06), (m, -e - 0.02, z + rise + 0.14), (xe, -e - 0.02, ze + 0.06)], T, flip=sg > 0)
    with BB.own(b, 31):
        for sg, xi in ((-1, 0), (1, w)): xe = m + sg * (m + 0.30); ze = z + rise - s_ * (m + 0.30); b.face([(xe, 0, ze - 0.08), (xi, 0, ze + s_ * 0.30 - 0.08), (xi, KB.DEEP, ze + s_ * 0.30 - 0.08), (xe, KB.DEEP, ze - 0.08)], k.shut, flip=sg < 0); b.face([(xe, -e, ze - 0.14), (xe, KB.DEEP, ze - 0.14), (xe, KB.DEEP, ze + 0.01), (xe, -e, ze + 0.01)], T, flip=sg < 0)
    TR.ridge(b, (m, -e - 0.03, z + rise + 0.08), (m, KB.DEEP, z + rise + 0.08), tr, fall=0.8, seed=6)
    ivy_wall(b, [(0.30, 6.9), (0.26, 5.4), (0.24, 3.6), (0.30, 2.0), (0.22, 0.4)], -0.02, k, n=20, width=0.36, loose=3)
    big_chimney(b, 1.15, 4.6, z + 0.9, 0.9, 0.66, 2.2, k, 2, k.plain); antenna(b, 3.7, 4.2, z + 1.0, k, 2.4, 5, 0.46, 20); BB.dish(b, 4.45, 1.0, z + 0.55, k, 0.36, -20)
    return house_end(b, 4.1, 3, (0.42, 0.5), split=3.4)


def roller_art(name, w=500, h=504):
    """Shut roller blind with a painted moon over roofs and a cat."""
    im = LT.canvas(w, h, '#3a4a6a'); d = _wash(im, (34, 44, 92), (176, 92, 96)); r = np.random.default_rng(4); [d.ellipse((x, y, x + 3, y + 3), fill='#f4e8c4') for x, y in r.integers(8, 300, (40, 2)) + np.array([[60, -8]])]; d.ellipse((290, 50, 440, 200), fill='#f6e3a6'); d.ellipse((262, 38, 400, 176), fill='#34407a'); x = 0
    while x < w: a, c = int(r.integers(46, 92)), int(r.integers(70, 170)); d.rectangle((x, h - c, x + a, h), fill='#1d2140'); d.polygon([(x - 4, h - c), (x + a / 2, h - c - 30), (x + a + 4, h - c)], fill='#7a3440'); [d.rectangle((x + 12 + 24 * i, h - c + 16 + 34 * j, x + 23 + 24 * i, h - c + 34 + 34 * j), fill='#ffcf7a') for i in range((a - 12) // 24) for j in range(c // 40) if r.random() < 0.6]; x += a + 3
    K = '#12142a'; cx, cy = 150, 318; d.ellipse((cx - 34, cy - 60, cx + 34, cy + 34), fill=K); d.ellipse((cx - 28, cy - 100, cx + 28, cy - 48), fill=K); d.polygon([(cx - 27, cy - 78), (cx - 24, cy - 118), (cx - 4, cy - 96)], fill=K); d.polygon([(cx + 27, cy - 78), (cx + 24, cy - 118), (cx + 4, cy - 96)], fill=K); d.arc((cx + 6, cy - 30, cx + 100, cy + 50), 20, 180, fill=K, width=11); [d.ellipse((cx + q - 5, cy - 82, cx + q + 5, cy - 72), fill='#f1c04e') for q in (-11, 11)]
    m = S.printed(name, LT.art(im), 0.55, 0.6); old = m.f
    def f(q): r_ = old(q); s_ = 0.5 + 0.5 * np.cos(q.v * 2 * math.pi / 0.085); r_['h'] = 0.010 * s_; r_['c'] = sc(r_['c'], 0.62 + 0.38 * s_); return r_
    m.f = f; m.detail = 1.4; return m


def poster_art(i, w=150, h=220):
    im = LT.canvas(w, h, ('#c9502f', '#25506a', '#d9a23a')[i % 3]); d = _wash(im, *(((212, 96, 52), (120, 30, 40)), ((40, 96, 120), (24, 34, 74)), ((232, 184, 90), (190, 84, 48)))[i % 3]); K, W = '#17182a', '#f7ecd2'
    if i % 3 == 0: d.ellipse((35, 40, 115, 120), fill='#f4d27a'); d.polygon([(0, 160), (50, 108), (90, 150), (120, 122), (150, 156), (150, 180), (0, 180)], fill=K)
    elif i % 3 == 1: d.ellipse((50, 26, 100, 76), fill=W); d.ellipse((62, 22, 108, 68), fill='#2a6078'); d.polygon([(20, 150), (75, 128), (130, 150), (112, 170), (38, 170)], fill=K); d.line((75, 128, 75, 80), fill=K, width=4); d.polygon([(79, 84), (112, 124), (79, 124)], fill=W)
    else: d.ellipse((48, 40, 102, 100), fill=K); d.polygon([(30, 180), (50, 96), (100, 96), (122, 180)], fill=K); d.rectangle((40, 36, 110, 48), fill='#a83228'); d.rectangle((54, 14, 96, 40), fill='#a83228')
    LT.write(im, ('SON DURAK', 'MAVİ GECE', 'ŞAPKALI')[i % 3], (w / 2, 198), 30, W, 'BarlowCondensed-800i', max_width=w * 0.88); return im


def galata_g():
    """Picture house of the 1930s: rounded towers, tall lit windows, a canopy with running bulbs, posters, and the name in open neon letters."""
    b = B('galata_g', 207); b.lean = lambda z: z > 5.2 or z < 0; k = GK(207, '#ece2cd', '#f0e7d6', '#5a2222'); k.wall = S.plaster('g207_wall', '#f0e8da', 0.35, 'brick', 207, tint=True, peel=0.25, foot=(4.7, 8.6)); k.plain = S.plaster('g207_side', '#e6dccb', 0.60, 'brick', 208, tint=True); k.sash = S.metal('g207_sash', '#8a6a34', 0.1, 6, bare=True, gloss=0.35); ti = tiled('g207_tile', '#5a1a22', '#7a2a30', '#2a1a18', (0.20, 0.20), 7); T = k.trim; w = 9.0; zs = (0, 4.55, 9.60, 11.60); hs = [[], [], []]; red = S.metal('g207_red', '#7a241c', 0.2, 106, gloss=0.45); br = k.sash; k.inner = S.paintwood('g207_in', '#8a3a2c', 'v', 0.12, 0.1, 5, tint=0.0)
    # foyer: open niche with three double doors, ticket window, posters on both sides
    x0, x1, zt = 2.05, 6.95, 3.35; hs[0].append((x0, x1, 0.10, zt, 0)); gl = night_glass('g207_foyer', 1.0, 9, GK.eye, w=1.5, h=2.6, sill=0.0, shop=True, power=1.9); D = 1.15; b.quad((x0, 0, 0.106), (x1, 0, 0.106), (x1, D, 0.106), (x0, D, 0.106), pavers('g207_floor', 0.40, ('#d8ccb2', '#3a2c2c', '#cfc2a6', '#463434'), '#8d8474', 7, 'square', 0.0, 1.0, 0.1, 0.25)); b.quad((x0, D, zt), (x1, D, zt), (x1, 0, zt), (x0, 0, zt), T)
    for x, f_ in ((x0, True), (x1, False)): b.face([(x, D, 0.1), (x, 0, 0.1), (x, 0, zt), (x, D, zt)], ti, flip=f_)
    for i in range(3):
        a = x0 + 0.06 + i * 1.62; c = a + 1.54; b.quad((a, D, 0.10), (c, D, 0.10), (c, D, 2.75), (a, D, 2.75), gl, 0.18 + 0.29 * i); [b.box(q - 0.04, q + 0.04, D - 0.07, D, 0.10, 2.75, br, 'btu') for q in (a, (a + c) / 2, c)]; [b.box(a, c, D - 0.06, D, zz, zz + r_, br, 'blr') for zz, r_ in ((0.10, 0.22), (2.20, 0.06), (2.69, 0.08))]; [b.tube([(q, D - 0.13, 0.85), (q, D - 0.13, 1.55)], 0.022, k.brass, 5) for q in ((a + c) / 2 - 0.12, (a + c) / 2 + 0.12)]
    b.box(x0, x1, D - 0.04, D + 0.02, 2.75, zt, red, 'b'); n = 12
    for i in range(n): b.lathe([(0, -0.06), (0.035, -0.035), (0.03, 0)], k.bulb, 6, x0 + (x1 - x0) * (i + 0.5) / n, 0.45, zt)
    b.light(x0 + 0.4, 0.45, zt - 0.16, '#ffcb86', 3.4, 0.06, to=(x1 - 0.4, 0.45, zt - 0.16))
    for i, (a, c) in enumerate(((0.42, 1.62), (7.38, 8.58))):
        b.box(a - 0.09, c + 0.09, -0.10, 0, 0.72, 2.90, br, 'b'); m = S.printed(f'g207_post{i}', LT.art(poster_art(i)), 0.05, 0.35, emit=0.42); m.detail = 1.7; m.glow = lin('#ffcf9a') * 0.10; ornament(b, a, c, 0.81, 2.57 + 0.24, -0.104, m); arm_lamps(b, a, c, 2.98, -0.05, k, 1, 1.6)
    # canopy
    f = -0.78; za, zc = 3.62, 4.22; b.box(0.25, w - 0.25, f, 0, za, zc, red, 'bf'); cb = sign('g207_marq', 'BU GECE: SON DURAK · MAVİ GECE', 1240, 76, '#fdf0cf', '#3a2018', 'BarlowCondensed-700', emit=0.55, age=0.0, size=0.70); cb.glow = lin('#ffe6b4') * 0.3; ornament(b, 0.35, w - 0.35, za + 0.06, zc - 0.06, f - 0.004, cb); [b.face([(u, f, za), (v, f, za), (v, f, zc), (u, f, zc)], red, rnd=0.5) for u, v in ((0.25, 0.37), (w - 0.37, w - 0.25))]; [b.box(0.25, w - 0.25, f - 0.03, f, z_, z_ + 0.06, br, 'b') for z_ in (za, zc - 0.06)]
    with b.at(x=0.25, y=0, rot=-90): m = sign('g207_marq2', 'SİNEMA', 104, 80, '#fdf0cf', '#a3271c', 'BarlowCondensed-800i', emit=0.55, age=0.0, size=0.58); ornament(b, 0.04, 0.74, za + 0.06, zc - 0.06, -0.006, m); [b.box(0, 0.78, -0.03, 0, z_, z_ + 0.06, br, 'b') for z_ in (za, zc - 0.06)]
    for i in range(20):
        with b.at(x=0.45 + (w - 0.9) * i / 19, y=f - 0.03, z=zc + 0.045): b.lathe([(0.030, 0), (0.028, 0.03), (0, 0.055)], k.bulb, 5)
        if i % 3 == 1: glows(b, 0.45 + (w - 0.9) * i / 19, f - 0.06, zc + 0.06, 0.17, '#ffd596')
    for i in range(9): b.lathe([(0, -0.05), (0.04, -0.03), (0.035, 0)], k.bulb, 6, 0.75 + (w - 1.5) * i / 8, f / 2, za)
    b.light(0.7, f / 2, za - 0.12, '#ffcb86', 4.2, 0.06, to=(w - 0.7, f / 2, za - 0.12)); glows(b, 2.4, f - 0.05, za - 0.05, 0.35); glows(b, 6.6, f - 0.05, za - 0.05, 0.35)
    # upper front: three tall windows between fins, half round towers left and right
    X = [2.35 + 1.55 * i for i in range(3)]; z0 = 6.55; hh = 2.55; h2 = 0
    for i, x in enumerate(X): hs[1].append(french(b, x, z0, 1.18, hh, 0, k, arch=0.0, hood='none', consoles=False, kick=0, sill=True, transom=0.55, frame=0.05))
    for x in [2.35 - 0.24 + 1.55 * i for i in range(4)]: b.box(x - 0.07, x + 0.07, -0.26, 0, zs[1] + 0.35, zs[2] + 0.95 + 0.35 * (1.7 < x < 6.9), T, 'bu')
    for cx in (1.02, w - 1.02):                                                   # a bowl above the canopy, two storeys of curved windows with lit rooms behind bronze bars, rings, a stepped crown
        P = lambda a, z_, r_: (cx + r_ * math.cos(math.radians(a)), 0.10 + r_ * math.sin(math.radians(a)), z_); turn_ = lambda prof, m_, n_=12 if cx < 4 else 8: b.lathe(prof, m_, n_, cx, 0.10, 0, 180, 360)
        turn_([(0.12, 4.23), (0.46, 4.27), (0.68, 4.40), (0.80, 4.66), (0.80, 5.32)], k.wall); turn_([(0.80, 7.18), (0.80, 7.56)], k.wall); turn_([(0.80, 9.38), (0.80, 10.35)], k.wall)
        [turn_([(0.80, z_), (0.87, z_ + 0.03), (0.87, z_ + 0.11), (0.80, z_ + 0.14)], T) for z_ in (4.72, 5.00, 9.72, 10.10)]; [turn_([(0.76, z_), (0.91, z_ + 0.02), (0.91, z_ + 0.09), (0.76, z_ + 0.13)], T) for z_ in (5.26, 7.50)]; [turn_([(0.74, z_), (0.85, z_), (0.85, z_ + 0.10), (0.80, z_ + 0.13)], T) for z_ in (7.10, 9.32)]
        for s_, (za_, zb_) in enumerate(((5.36, 7.12), (7.60, 9.34))):
            for j in range(6): a0, a1, u = 180 + 30 * j, 210 + 30 * j, (j % 3) / 3; b.face([P(a0, za_, 0.765), P(a1, za_, 0.765), P(a1, zb_, 0.765), P(a0, zb_, 0.765)], k.glass, [(u, 0), (u + 1 / 3, 0), (u + 1 / 3, 1), (u, 1)], 0.13 + 0.21 * s_ + 0.37 * (j // 3) + 0.05 * (cx > 4))
            for j in range(7):
                a_ = 180 + 30 * j; hw = 0.075 if j == 3 else 0.026
                with b.at(x=cx + 0.79 * math.cos(math.radians(a_)), y=0.10 + 0.79 * math.sin(math.radians(a_)), rot=a_ + 90): b.box(-hw, hw, -0.035 - 0.03 * (j == 3), 0.04, za_ - 0.02, zb_ + 0.02, T if j == 3 else k.sash, 'btu')
            [turn_([(0.76, z_), (0.80, z_), (0.80, z_ + 0.045), (0.76, z_ + 0.045)], k.sash, 6) for z_ in (za_ + 0.52, zb_ - 0.44)]
        b.lathe([(0.80, 10.35), (0.92, 10.42), (0.92, 10.54), (0.66, 10.58), (0.66, 10.95), (0.74, 11.0), (0.74, 11.08), (0.40, 11.35), (0.10, 11.55), (0.05, 12.4), (0, 12.45)], T, 14, cx, 0.10, 0)
    [letters(b, t, x, 4.98, 0.92, -0.42, k, red, '#ff3a24', '#ffd6c2', '#a01c12', fit=f_, name='g207_neon' + t[:1], halo=0.28, off=0.045, depth=0.12) for t, x, f_ in (('AY', 2.14, 1.22), ('IŞIĞI', 3.98, 2.76))]; b.light(2.5, -0.75, 5.4, '#ff4a30', 4.6, 0.2, to=(6.6, -0.75, 5.4)); [b.box(2.2, 6.8, -0.30, -0.26, z_, z_ + 0.05, k.iron, 'b') for z_ in (5.12, 5.62)]
    # crescent moon in blue neon over the middle
    zm = zs[2] + 1.35; R_ = 0.92; cs = [np.array([(R_ * math.cos(a), R_ * math.sin(a)) for a in np.radians(np.linspace(48, 312, 22))] + [(0.34 + 0.72 * math.cos(a), 0.72 * math.sin(a)) for a in np.radians(np.linspace(298, 62, 18))]) + np.array([1.0, 1.0])]; pic = neon_picture(cs, 2.0, 2.0, '#38b6ff', '#e2f6ff', '#1c4a6a', off=0.07, sig=0.016, gain=0.85); mm = shine('g207_moon', '#38b6ff', 1.0, 0.4); mm.f = lambda q: dict(c=(t := S.sample(pic, q.uv[:, 0], q.uv[:, 1], False, 1.0)[:, :3]) * 0.1, h=np.zeros(q.n, np.float32), paint=0.0, rough=0.35, emit=t); mm.detail = 1.4; q3 = np.column_stack([cs[0][:, 0], np.zeros(len(cs[0])), cs[0][:, 1]]); xm = 4.5 - 1.0
    for t in ears(q3): b.face([(xm + q3[i][0], -0.34, zm - 1.0 + q3[i][2]) for i in t], mm, [(q3[i][0] / 2, q3[i][2] / 2) for i in t], 0.5)
    for (a, c), (e_, g_) in zip(cs[0], np.roll(cs[0], -1, 0)): b.quad((xm + e_, -0.34, zm - 1 + g_), (xm + a, -0.34, zm - 1 + c), (xm + a, -0.20, zm - 1 + c), (xm + e_, -0.20, zm - 1 + g_), red)
    [b.box(xm + q - 0.03, xm + q + 0.03, -0.20, 0.02, zm + r_ - 0.03, zm + r_ + 0.03, k.iron, 'b') for q, r_ in ((0.12, -0.0), (0.7, 0.75), (0.7, -0.75))]; b.light(4.2, -0.75, zm, '#4fbcff', 1.6, 0.3); glows(b, 3.95, -0.40, zm, 0.6, '#38a6ff'); glows(b, 3.3, -0.55, 5.4, 0.35, '#ff3a24'); glows(b, 5.7, -0.55, 5.4, 0.35, '#ff3a24')
    with left_side(b): sh = [H.sash_window(b, 5.0, 7.2, 0.85, 1.6, 0, k, hood='cornice', frame=0.10)]; m = S.printed('g207_side_ad', LT.art(cinema_art()), 0.5, 0.9); m.detail = 1.4; ornament(b, 0.7, 4.3, 5.1, 10.3, -0.004, m); arm_lamps(b, 0.7, 4.3, 10.42, 0, k, 3, 3.0); left_life(b, k, zs, lamp=5.4, grille=True, art=(0.66, 4.34, 5.0, 10.4)); OW.downpipe(b, 6.6, 11 - 0.45, k.zinc, k.iron)
    house_body(b, w, zs, k, hs, (ti, k.wall), sh=sh)
    b.cornice(1.85, w - 1.85, 0, zs[1] + 0.02, BANDS, T)
    z = zs[3]; b.cornice(0, w, 0, z - 0.22, [(0, 0), (0.06, 0.03), (0.10, 0.10), (0.10, 0.18), (0, 0.22)], T); b.face([(1.9, 0, z), (7.1, 0, z), (7.1, 0, z + 0.5), (6.1, 0, z + 0.5), (6.1, 0, z + 0.95), (2.9, 0, z + 0.95), (2.9, 0, z + 0.5), (1.9, 0, z + 0.5)], k.wall); b.quad((0, 0, z), (w, 0, z), (w, KB.DEEP, z), (0, KB.DEEP, z), k.zinc2)
    for a, c, zz in ((1.9, 2.9, z + 0.5), (2.9, 6.1, z + 0.95), (6.1, 7.1, z + 0.5)): b.bevbox(a - 0.04, c + 0.04, -0.07, 0.28, zz, zz + 0.10, T, 0.02, 'b')
    for x, a, c in ((1.9, z, z + 0.5), (2.9, z + 0.5, z + 0.95)): b.quad((x, 0.24, a), (x, 0, a), (x, 0, c), (x, 0.24, c), k.wall)
    big_chimney(b, 7.7, 5.0, z, 1.0, 0.7, 1.8, k, 3); antenna(b, 2.3, 4.2, z, k, 2.8, 6, 0.5, 25)
    return house_end(b, 4.5, 3, (0.95, 0.9), split=4.6)


def cinema_art(w=360, h=520):
    """Faded wall painting: a beam of light, a moon, the word for cinema."""
    im = LT.canvas(w, h, '#1f2a4e'); d = _wash(im, (30, 42, 92), (120, 56, 78)); d.polygon([(48, 470), (w, 40), (w, 300)], fill='#d9a868'); d.polygon([(48, 470), (w, 90), (w, 240)], fill='#f0cf8c'); d.ellipse((60, 46, 210, 196), fill='#f6e6b4'); d.ellipse((98, 34, 232, 168), fill='#26346a'); d.rounded_rectangle((22, 420, 118, 500), 8, fill='#151a30'); d.ellipse((26, 372, 74, 420), fill='#151a30'); d.ellipse((74, 360, 134, 420), fill='#151a30'); [d.ellipse((cx - r_, cy - r_, cx + r_, cy + r_), fill='#7a86b0') for cx, cy, r_ in ((50, 396, 9), (104, 390, 12))]; r = np.random.default_rng(2); [d.ellipse((x, y, x + 4, y + 4), fill='#f6e6b4') for x, y in np.column_stack([r.integers(10, 350, 26), r.integers(10, 230, 26)])]
    LT.write(im, 'YAZLIK', (212, 372), 60, '#fff3d4', 'BarlowCondensed-700', max_width=220, stroke=3, stroke_color='#4a2238'); LT.write(im, 'SİNEMA', (222, 440), 92, '#ffffff', 'BarlowCondensed-800i', max_width=250, stroke=4, stroke_color='#7a2230'); d.rectangle((6, 6, w - 7, h - 7), outline='#e9c878', width=5); return im


ROOFS = {'roof_terrace_7': (roof_terrace_7, 1024, 2048), 'roof_terrace_11': (roof_terrace_11, 1024, 2048), 'roof_gable_8': (roof_gable_8, 1024, 2048), 'roof_step_9': (roof_step_9, 1024, 2048), 'roof_dome_bath': (roof_dome_bath, 1024, 2048), 'roof_neon_10': (roof_neon_10, 1024, 2048), 'roof_tin_6': (roof_tin_6, 1024, 2048)}
HOUSES = {'house_a_night': (house_a_night, 1024, 2048), 'house_b_night': (house_b_night, 1024, 2048), 'galata_a': (galata_a, 1024, 2048), 'galata_b': (galata_b, 1024, 2048), 'galata_c': (galata_c, 1024, 2048), 'galata_d': (galata_d, 1024, 2048), 'galata_e': (galata_e, 1024, 1536), 'galata_f': (galata_f, 1024, 1536), 'galata_g': (galata_g, 1024, 1536)}
# where a sign may hang on a house: along the front, height of its lower edge, room above that
HOOKS = {'galata_a': [[0.22, 8.55, 2.8]], 'galata_b': [[9.26, 8.65, 3.6], [9.26, 5.1, 3.1]], 'galata_c': [[6.55, 8.3, 3.1]], 'galata_d': [[2.70, 7.75, 3.6]], 'galata_e': [[6.70, 5.35, 2.0]], 'galata_f': [[4.78, 5.9, 3.55]], 'house_a_night': [[5.42, 5.3, 3.55]], 'house_b_night': [[4.52, 6.2, 3.6]]}


# ---------------------------------------------------------------------------------------------------- 3. things that stand on roofs
class PK(RK):
    """One set of materials for all roof props: they share two pictures."""
    def __init__(k):
        super().__init__(300, '#e9e2d4', '#f0e9da', wood='#3f5f58', lit=1.0); k.br = S.brick('p_brick', '#a4614a', '#82483a', '#b9ab98', seed=31, dirt=0.5); k.steel = S.metal('p_steel', '#626c70', 0.5, 32, gloss=0.5); k.galv = sheetmetal('p_galv', '#a4adb0', 33, rust=0.30, patina=0.6); k.con = S.concrete('p_con', '#a9a59b', 0, 0, 0.55, 34, tint=0.0); k.ply = S.wood('p_ply', '#b08a5c', 'v', 0.24, 0.35, 35); k.beam = S.wood('p_beam', '#8a6844', 'u', 0, 0.5, 36); k.blue = S.paintwood('p_blue', '#3f7488', 'v', 0.12, 0.45, 37, tint=0.0); k.rub = S.flat('rubber', '#26262a', 0.85, 0.2, dirt=0.6)


_pk = []
def pk():
    if not _pk: _pk.append(PK())
    return _pk[0]


def prop(name, seed, f, **ex):
    def g():
        b = B(name, seed); f(b, pk()); b.extras.update({'kind': 'prop', **ex}); same_rooms(b); return light_up(b, lambda x, y, z: 1.0)
    return g


def soot(b, x, y, z, w, d, k): b.quad((x - w / 2 + 0.05, y - d / 2 + 0.05, z), (x + w / 2 - 0.05, y - d / 2 + 0.05, z), (x + w / 2 - 0.05, y + d / 2 - 0.05, z), (x - w / 2 + 0.05, y + d / 2 - 0.05, z), k.dark)


def p_chimney_a(b, k): big_chimney(b, 0, 0, 0, 1.25, 0.72, 1.95, k, 4); sat_dish(b, -0.42, -0.52, 0.55, k, 0.34, -40); b.tube([(0.50, -0.38, 0), (0.50, -0.38, 1.55), (0.50, -0.30, 1.65)], 0.018, k.cable, 4)
def p_chimney_b(b, k): big_chimney(b, 0, 0, 0, 0.92, 0.80, 2.30, k, 0, m=k.br, cap='hood'); [b.box(-0.30, 0.10, -0.415, -0.40, 0.35 + 0.30 * i, 0.38 + 0.30 * i, k.iron) for i in range(6)]
def p_chimney_c(b, k):
    big_chimney(b, 0, 0, 0, 0.62, 0.58, 1.15, k, 0, m=k.br); stove_pipe(b, -0.08, 0, 1.2, k, 1.35, 0.085); b.lathe([(0.10, 0), (0.085, 0.10), (0.080, 0.30), (0.105, 0.34), (0.105, 0.39), (0.07, 0.39), (0.06, 0.28)], k.terra, 9, 0.20, 0.10, 1.15); [b.tube([(0.02, 0, 2.05), (a, c, 0.95)], 0.005, k.cable, 3) for a, c in ((-0.32, -0.30), (0.32, -0.30))]


def p_chimney_cat(b, k):
    """Low stack with a flat top: the cat owns it."""
    big_chimney(b, 0, 0, 0, 1.30, 0.66, 1.22, k, 0); b.bevbox(-0.72, 0.72, -0.40, 0.40, 1.22, 1.29, k.cope, 0.015); cat(b, -0.22, -0.10, 1.29, S.flat('cat_tux', '#4a4a50', 0.9, vary=0.25, dirt=0), 205, 1.25); b.lathe([(0, 0), (0.07, 0), (0.105, 0.035), (0.095, 0.035), (0.06, 0.012), (0, 0.012)], k.white, 9, 0.38, -0.16, 1.29); tin(b, 0.55, -0.62, 0, k, 1.0, 0); tin(b, 0.27, -0.58, 0, k, 0.85, 2)


def p_antennas(b, k):
    antenna(b, -0.55, 0.10, 0.12, k, 2.7, 6, 0.50, 25); antenna(b, 0.60, 0.0, 0.12, k, 1.9, 4, 0.42, 150); sat_dish(b, 0.05, -0.15, 0.12, k, 0.40, -30)
    for x, y in ((-0.55, 0.10), (0.60, 0.0), (0.05, -0.05)): b.bevbox(x - 0.17, x + 0.17, y - 0.17, y + 0.17, 0, 0.13, k.con, 0.02, 'b')
    for x, y in ((-1.05, -0.35), (-0.25, 0.55), (-1.0, 0.5)): b.tube([(-0.55, 0.10, 1.75), (x, y, 0.0)], 0.005, k.cable, 3)


def p_dishes(b, k):
    """Three satellite dishes on one rail: every flat has its own."""
    b.tube([(-1.05, 0.10, 0.62), (1.05, 0.10, 0.62)], 0.025, k.zinc, 6)
    for x in (-0.9, 0.0, 0.9): b.tube([(x, 0.10, 0.10), (x, 0.10, 0.64)], 0.022, k.zinc, 5); b.bevbox(x - 0.14, x + 0.14, -0.04, 0.24, 0, 0.12, k.con, 0.02, 'b')
    for x, r, a, z in ((-0.72, 0.46, -34, 0.55), (0.10, 0.36, -30, 0.62), (0.82, 0.42, -38, 0.50)): sat_dish(b, x, -0.02, z, k, r, a)


def p_water_tank(b, k):
    """Round water tank on a steel stand, with ladder, pipes and a dented lid."""
    R, z0 = 0.72, 0.95; tk = sheetmetal('p_tank', '#8fa3ad', 41, rust=0.40, patina=0.5, uv=lambda q: (np.arctan2(q.y, q.x) * R, q.z))
    for x in (-0.55, 0.55):
        for y in (-0.50, 0.50): b.box(x - 0.035, x + 0.035, y - 0.035, y + 0.035, 0, z0, k.steel, 'bu'); b.box(x - 0.10, x + 0.10, y - 0.10, y + 0.10, 0, 0.03, k.steel, 'b')
    for y in (-0.50, 0.50): b.box(-0.68, 0.68, y - 0.04, y + 0.04, z0 - 0.08, z0, k.steel); b.tube([(-0.55, y, 0.10), (0.55, y, z0 - 0.10)], 0.014, k.steel, 4); b.tube([(0.55, y, 0.10), (-0.55, y, z0 - 0.10)], 0.014, k.steel, 4)
    for x in (-0.55, 0.55): b.box(x - 0.04, x + 0.04, -0.50, 0.50, z0 - 0.08, z0, k.steel); b.tube([(x, -0.5, 0.10), (x, 0.5, z0 - 0.10)], 0.014, k.steel, 4)
    for i in range(6): y = -0.60 + 0.24 * i; b.box(-0.66, 0.66, y - 0.09, y + 0.09, z0, z0 + 0.04, k.beam)
    z = z0 + 0.04; b.lathe([(0, 0), (R, 0), (R, 0.38), (R + 0.02, 0.40), (R + 0.02, 0.43), (R, 0.45), (R, 0.85), (R + 0.02, 0.87), (R + 0.02, 0.90), (R, 0.92), (R, 1.28), (R + 0.03, 1.30), (R + 0.03, 1.34), (0.30, 1.52), (0.22, 1.53)], tk, 18, 0, 0, z); b.lathe([(0.24, 1.52), (0.24, 1.60), (0.10, 1.64), (0, 1.64)], tk, 10, 0, 0, z)
    for x in (-0.16, 0.16): b.tube([(x - 0.30, -R - 0.10, 0.0), (x - 0.30, -R - 0.06, z + 1.42)], 0.016, k.steel, 4)
    for i in range(9): zz = 0.25 + 0.25 * i; b.tube([(-0.46, -R - 0.095 + 0.004 * i, zz), (-0.14, -R - 0.095 + 0.004 * i, zz)], 0.011, k.steel, 4)
    b.tube([(0.35, -0.55, z + 0.12), (0.35, -0.78, z + 0.12), (0.35, -0.80, 0.06), (1.05, -0.80, 0.06)], 0.026, k.zinc, 6); b.tube([(0.62, 0.35, z + 1.20), (0.85, 0.35, z + 1.20), (0.88, 0.35, 0.05)], 0.024, k.blue, 6); b.lathe([(0.0, 0), (0.05, 0.0), (0.05, 0.02), (0, 0.02)], S.flat('p_red', '#b3372a', 0.5), 7, 0.35, -0.80, 0.62)


def p_solar(b, k):
    """Solar water heater as on every roof of the south: two tilted panels, the round tank above them, pipes."""
    pn = S.Mat('p_panel', lambda q: (lambda u, v, n: dict(c=mix(sc(np.repeat(C('#0f1c33')[None], q.n, 0), 0.8 + 0.5 * n), C('#6d7c8c'), step(np.abs(u * 7 - np.round(u * 7)), 0.10, 0.05) * 0.35), h=np.zeros(q.n, np.float32), paint=0.0, rough=0.10))(q.uv[:, 0], q.uv[:, 1], q.fbm(3, 4, 0.6, 5)), avg='#16243c', rough=0.10, spec=0.7, coat=1.0); fr = S.metal('p_alu', '#aeb4b6', 0.05, 42, gloss=0.35, bare=True); t = 38; tk = sheetmetal('p_boiler', '#c3c7c4', 43, rust=0.18, patina=0.4)
    for x in (-0.98, 0.04):
        with b.at(x=x, y=-0.75, z=0.18, rx=t): b.quad((0.04, 0.04, 0.085), (0.90, 0.04, 0.085), (0.90, 1.66, 0.085), (0.04, 1.66, 0.085), pn); [b.box(*q, fr, 'b') for q in ((0, 0.04, 0, 1.70, 0, 0.10), (0.90, 0.94, 0, 1.70, 0, 0.10), (0.04, 0.90, 0, 0.04, 0, 0.10), (0.04, 0.90, 1.66, 1.70, 0, 0.10))]; b.quad((0, 1.7, 0), (0.94, 1.7, 0), (0.94, 0, 0), (0, 0, 0), fr)
    b.tube([(-1.02, 0.78, 1.52), (-0.98, 0.78, 1.52), (1.02, 0.78, 1.52), (1.06, 0.78, 1.52)], [0.20, 0.29, 0.29, 0.20], tk, 14, caps=True); [b.tube([(x, 0.78, 1.52), (x + 0.03, 0.78, 1.52)], 0.297, k.zinc, 14) for x in (-0.6, 0.55)]
    for x in (-0.80, 0.80): b.tube([(x, 1.10, 0), (x, 0.92, 1.30)], 0.020, k.steel, 4); b.tube([(x, -0.72, 0), (x, 0.60, 1.28)], 0.020, k.steel, 4); b.tube([(x, -0.72, 0.03), (x, 1.12, 0.03)], 0.020, k.steel, 4); b.tube([(x, 0.10, 0.03), (x, 0.55, 1.10)], 0.016, k.steel, 4)
    b.tube([(1.02, 0.62, 1.45), (1.14, 0.50, 1.40), (1.14, -0.70, 0.30), (0.98, -0.72, 0.26)], 0.022, k.cable, 5); b.tube([(-1.02, 0.70, 1.36), (-1.14, 0.55, 1.30), (-1.14, 0.55, 0.05), (-1.5, 0.55, 0.05)], 0.022, k.cable, 5)


def p_skylight(b, k):
    """Glass hat over a stairwell: iron bars, a lit room below. The brightest thing on a dark roof."""
    x0, x1, y0, y1, h, rs = -1.15, 1.15, -0.80, 0.80, 0.42, 0.62; b.box(x0, x1, y0, y1, 0, h, k.para, 'bu'); b.box(x0 - 0.05, x1 + 0.05, y0 - 0.05, y1 + 0.05, h, h + 0.05, k.zinc2, 'b'); z, zr = h + 0.05, h + 0.05 + rs; ir = k.iron
    gl = S.Mat('p_skyglass', lambda q: (lambda u, v, n: dict(c=np.full((q.n, 3), 0.03, np.float32), h=np.zeros(q.n, np.float32), paint=0.0, rough=0.08, emit=sc(np.repeat(lin('#ffcf8c')[None], q.n, 0), (0.42 + 0.75 * np.exp(-((u - 0.5) ** 2 * 5 + (v - 0.35) ** 2 * 3))) * (0.72 + 0.5 * n) * (1 - 0.5 * step(q.fbm(2.2, 5, 0.65, 8), 0.55, 0.75)))))(q.uv[:, 0], q.uv[:, 1], q.fbm(1.4, 4, 0.6, 7)), avg='#4a3a24', rough=0.08, spec=0.6, coat=1.0); gl.glow = lin('#ffc67c') * 0.40
    b.quad((x0, y0, z), (x1, y0, z), (x1 - 0.35, 0, zr), (x0 + 0.35, 0, zr), gl); b.face([(x0, y1, z), (x0, y0, z), (x0 + 0.35, 0, zr)], gl, [(0, 0), (1, 0), (0.5, 1)]); b.face([(x1, y0, z), (x1, y1, z), (x1 - 0.35, 0, zr)], gl, [(0, 0), (1, 0), (0.5, 1)]); b.quad((x1, y1, z), (x0, y1, z), (x0 + 0.35, 0, zr), (x1 - 0.35, 0, zr), gl)
    for i in range(6): t = i / 5; b.tube([(x0 + (x1 - x0) * t, y0 - 0.005, z + 0.01), (x0 + 0.35 + (x1 - x0 - 0.7) * t, 0, zr + 0.01)], 0.018 if i in (0, 5) else 0.012, ir, 4)
    for t in (-0.45, 0.0, 0.45): b.tube([(x0 - 0.005, y1 * t / 0.8 * 0.9, z), (x0 + 0.35, 0, zr + 0.01)], 0.012, ir, 4)
    b.tube([(x0, y1, z + 0.01), (x0 + 0.35, 0, zr + 0.01)], 0.018, ir, 4); b.tube([(x0 + 0.30, 0, zr + 0.015), (x1 - 0.30, 0, zr + 0.015)], 0.030, ir, 5); m = 0.5; b.box(x0 + 0.17, x1 - 0.17, y0 * m - 0.012, y0 * m + 0.012, z + rs * m - 0.012, z + rs * m + 0.018, ir)
    b.lathe([(0.05, 0), (0.05, 0.10), (0.12, 0.13), (0.10, 0.20), (0, 0.24)], ir, 8, 0, 0, zr + 0.02); b.light(-0.4, y0 - 0.30, z + 0.45, '#ffcc88', 1.0, 0.35); b.light(0.6, y0 - 0.30, z + 0.45, '#ffcc88', 1.0, 0.35); b.light(x0 - 0.30, 0, z + 0.4, '#ffcc88', 0.8, 0.35); glows(b, 0, -0.2, z + 0.35, 0.9)


def p_stair_house(b, k):
    """Little house at the top of the stairs: door ajar, lamp, tin canopy, meter box, a lit window to the left side."""
    x0, x1, y0, y1, h = -1.25, 1.25, -1.0, 1.1, 2.35; gl = night_glass('p_stairs', 1.0, 4, (2.5, -14, 3.0), sill=0.0, h=2.0, w=0.9, shop=True); b.wall(x0, x1, 0, h, y0, [(-0.95, -0.03, 0.04, 2.0, 0)], k.para, 0.16, k.trim); b.quad((-0.95, y0 + 0.16, 0.04), (-0.03, y0 + 0.16, 0.04), (-0.03, y0 + 0.16, 2.0), (-0.95, y0 + 0.16, 2.0), gl, 0.31); b.box(-1.05, 0.07, y0 - 0.22, y0, 0, 0.045, k.cope, 'b')
    with b.at(x=-0.03, y=y0 + 0.02, rot=-52): b.box(0, 0.88, -0.02, 0.025, 0.05, 1.98, k.door); H.panel(b, 0.12, 0.76, 0.18, 0.90, -0.02, k.door); H.panel(b, 0.12, 0.76, 1.02, 1.82, -0.02, k.door)
    for a, c, d, e in ((-1.02, -0.95, 0, 2.07), (-0.03, 0.04, 0, 2.07), (-1.02, 0.04, 2.0, 2.07)): b.box(a, c, y0 - 0.03, y0 + 0.02, d, e, k.trim, 'b')
    with b.at(x=x0, y=y1, rot=-90): hs = [H.sash_window(b, 0.72, 0.95, 0.70, 0.95, 0, k, hood='none', frame=0.07)]; b.wall(0, y1 - y0, 0, h, 0, hs, k.para, 0.14, k.trim)
    with b.at(x=x1, y=y0, rot=90): b.wall(0, y1 - y0, 0, h, 0, [], k.para)
    b.box(x0 - 0.10, x1 + 0.10, y0 - 0.12, y1, h, h + 0.10, k.cope, 'b'); b.quad((x0 - 0.10, y0 - 0.12, h + 0.101), (x1 + 0.10, y0 - 0.12, h + 0.101), (x1 + 0.10, y1, h + 0.101), (x0 - 0.10, y1, h + 0.101), k.zinc2)
    b.face([(-1.15, y0 - 0.62, 2.10), (0.17, y0 - 0.62, 2.10), (0.17, y0, 2.30), (-1.15, y0, 2.30)], k.galv); b.face([(-1.15, y0, 2.27), (0.17, y0, 2.27), (0.17, y0 - 0.62, 2.07), (-1.15, y0 - 0.62, 2.07)], k.soffit); b.box(-1.15, 0.17, y0 - 0.625, y0 - 0.61, 2.05, 2.11, k.galv); [b.tube([(x, y0, 1.80), (x, y0 - 0.55, 2.10)], 0.012, k.iron, 4) for x in (-1.10, 0.12)]
    b.bevbox(0.42, 0.86, y0 - 0.14, y0, 1.10, 1.62, S.metal('p_box', '#8b9296', 0.3, 44), 0.012); b.tube([(0.64, y0 - 0.07, 1.62), (0.64, y0 - 0.05, h)], 0.016, k.cable, 4); b.tube([(0.98, y0 - 0.06, 0), (0.98, y0 - 0.06, h)], 0.045, k.zinc, 6); lantern(b, 0.28, y0 - 0.20, 1.72, k, 0.95, 1.3); b.tube([(0.28, y0, 2.12), (0.28, y0 - 0.20, 2.10)], 0.012, k.iron, 4); b.light(-0.5, y0 - 0.2, 1.3, '#ffc886', 0.8, 0.3)
    H.pot_plant(b, 0.95, y0 - 0.40, 0, k, 1.25, 1); antenna(b, 0.75, 0.6, h + 0.10, k, 1.7, 5, 0.42, 20); [b.tube([(-1.10, y0 + 0.3 + i * 0.3, h + 0.10), (-1.10, y0 + 0.3 + i * 0.3, h + 0.24)], 0.02, k.iron, 4) for i in range(2)]


def p_coolers(b, k):
    """Two big air conditioning units on rails, a duct and a mushroom vent."""
    wt = S.metal('p_ac', '#cfd0ca', 0.28, 45, gloss=0.5)
    for x in (-1.45, -0.30):
        b.bevbox(x, x + 0.98, -0.40, 0.38, 0.14, 1.08, wt, 0.02, 'b'); b.lathe([(0.36, 1.08), (0.36, 1.14), (0.31, 1.14), (0.31, 1.09), (0, 1.09)], k.dark, 16, x + 0.49, 0, 0); [b.box(x + 0.49 - 0.33, x + 0.49 + 0.33, d - 0.008, d + 0.008, 1.12, 1.135, k.grey) for d in (-0.18, 0, 0.18)]; [b.box(x + 0.07, x + 0.91, -0.412, -0.40, 0.24 + 0.115 * i, 0.29 + 0.115 * i, k.grey, 'b') for i in range(6)]; [b.box(x - 0.012, x, -0.30, 0.28, 0.24 + 0.115 * i, 0.29 + 0.115 * i, k.grey, 'r') for i in range(6)]; [b.box(x + 0.04, x + 0.94, y - 0.04, y + 0.04, 0, 0.14, k.steel, 'b') for y in (-0.28, 0.26)]
    b.box(0.95, 1.50, -0.22, 0.30, 0.18, 0.62, k.galv); b.box(0.68, 0.95, -0.16, 0.24, 0.24, 0.56, k.galv); b.box(0.93, 0.97, -0.26, 0.34, 0.14, 0.66, k.galv); b.box(1.02, 1.10, -0.18, 0.26, 0, 0.18, k.steel); b.lathe([(0.17, 0.60), (0.17, 0.92), (0.30, 0.95), (0.31, 1.03), (0.18, 1.16), (0, 1.20)], k.zinc, 12, 1.24, 0.04, 0); b.tube([(-0.47, -0.44, 0.50), (-0.40, -0.52, 0.40), (-0.40, -0.52, 0.04), (0.9, -0.52, 0.04)], 0.022, k.cable, 5)


def p_laundry(b, k):
    """Washing between two poles, 3.2 m."""
    for x in (-1.6, 1.6): pole(b, x, 0, 0, 2.05, k, 0.026); b.box(x - 0.02, x + 0.02, -0.32, 0.32, 1.96, 2.00, k.iron); b.bevbox(x - 0.20, x + 0.20, -0.20, 0.20, 0, 0.10, k.con, 0.02, 'b')
    with b.moving(wind=lambda p: 0.75 * min(1.0, max(0.0, 1.92 - p[2]))): washing(b, (-1.6, -0.26, 1.99), (1.6, -0.26, 1.99), k, ('sheet', 'shirt', 'towel', 'socks', 'dress'), 14); washing(b, (-1.6, 0.26, 1.99), (1.6, 0.26, 1.99), k, ('trousers', 'shirt', 'sheet', 'towel'), 17)
    b.lathe([(0, 0.02), (0.20, 0.02), (0.27, 0.24), (0.29, 0.24), (0.29, 0.27), (0.25, 0.27), (0.19, 0.06), (0, 0.06)], S.wood('p_wicker', '#b58a54', 'u', 0.035, 0.3, 5), 12, 0.55, -0.62, 0)


def ad_picture():
    """Invented advert: a gull carries a sesame ring over the night city."""
    im = LT.canvas(560, 300, '#173a5e'); d = LT.ImageDraw.Draw(im)
    for i in range(300): d.line((0, i, 560, i), fill=tuple(int(a + (c - a) * i / 300) for a, c in zip((18, 44, 84), (226, 132, 84))))
    d.ellipse((392, 34, 470, 112), fill='#fbe6b4'); r = np.random.default_rng(4); x = 0
    while x < 560:
        w_ = int(r.integers(22, 46)); h_ = int(r.integers(28, 82)); d.rectangle((x, 300 - h_, x + w_, 300), fill='#132a45'); [d.rectangle((x + 5 + 10 * a, 306 - h_ + 14 * c, x + 9 + 10 * a, 312 - h_ + 14 * c), fill='#ffcf7a') for a in range((w_ - 6) // 10) for c in range(h_ // 14) if r.random() < 0.45]; x += w_ + 1
    d.polygon([(196, 150), (120, 92), (24, 84), (104, 116), (170, 176)], fill='#f4f1ea'); d.polygon([(236, 150), (300, 78), (396, 52), (324, 110), (262, 172)], fill='#f4f1ea'); d.polygon([(24, 84), (70, 84), (84, 98)], fill='#3c4650'); d.polygon([(396, 52), (352, 62), (344, 80)], fill='#3c4650'); d.ellipse((160, 138, 292, 192), fill='#ffffff'); d.polygon([(168, 158), (122, 178), (128, 196), (186, 184)], fill='#e6e2d8'); d.ellipse((268, 126, 312, 166), fill='#ffffff'); d.polygon([(306, 138), (338, 150), (304, 156)], fill='#f0a52c'); d.ellipse((294, 138, 301, 145), fill='#1c1c1c'); d.ellipse((312, 146, 372, 206), outline='#b56a26', width=15); d.arc((314, 148, 370, 204), 180, 330, fill='#e09a48', width=5)
    LT.write(im, 'SİMİT DÜNYASI', (268, 236), 62, '#fff3d6', 'BarlowCondensed-800i', stroke=3, stroke_color='#8f2f22', max_width=470); LT.write(im, 'GECE GÜNDÜZ SICAK', (268, 280), 22, '#ffe3a8', 'BarlowCondensed-600', spacing=3); return im


def p_billboard(b, k):
    """Advert wall on a steel frame, 4.4 m wide, with three lamps on arms."""
    w, h, z = 4.4, 2.36, 1.0; m = S.printed('p_ad', LT.art(ad_picture()), 0.15, 0.55, emit=0.06); m.detail = 1.25
    b.box(-w / 2, w / 2, -0.04, 0.06, z, z + h, k.galv, 'f'); ornament(b, -w / 2, w / 2, z, z + h, -0.041, m)
    for a, c, e, f in ((-w / 2 - 0.05, w / 2 + 0.05, z - 0.06, z), (-w / 2 - 0.05, w / 2 + 0.05, z + h, z + h + 0.06), (-w / 2 - 0.05, -w / 2, z, z + h), (w / 2, w / 2 + 0.05, z, z + h)): b.box(a, c, -0.07, 0.08, e, f, k.steel)
    b.box(-w / 2 - 0.05, w / 2 + 0.05, -0.52, -0.08, z - 0.10, z - 0.07, k.steel); [b.tube([(-w / 2 + (w * i / 8), -0.50, z - 0.07), (-w / 2 + (w * i / 8), -0.50, z + 0.10)], 0.008, k.steel, 3) for i in range(9)]
    for x in (-1.75, 0.0, 1.75): b.box(x - 0.05, x + 0.05, 0.08, 0.18, 0.0, z + h, k.steel, 'bu'); b.tube([(x, 0.13, z + h - 0.4), (x, 1.25, 0.05)], 0.032, k.steel, 5); b.tube([(x, 0.13, z + 0.4), (x, 0.80, 0.70)], 0.020, k.steel, 4); b.bevbox(x - 0.18, x + 0.18, -0.05, 0.32, 0, 0.16, k.con, 0.02, 'b'); b.bevbox(x - 0.16, x + 0.16, 1.08, 1.42, 0, 0.13, k.con, 0.02, 'b')
    for x in (-1.45, 0.0, 1.45): b.tube([(x, -0.05, z + h + 0.04), (x, -0.45, z + h + 0.24), (x, -0.62, z + h + 0.12)], 0.014, k.iron, 4); b.lathe([(0.10, -0.08), (0.04, 0.03), (0, 0.05)], k.iron, 8, x, -0.62, z + h + 0.12); b.lathe([(0, -0.10), (0.05, -0.06), (0, -0.02)], k.bulb, 6, x, -0.62, z + h + 0.10); b.light(x, -0.66, z + h - 0.02, '#ffe0b0', 2.6, 0.06); glows(b, x, -0.62, z + h, 0.22)


def p_cafe(b, k):
    """Terrace corner: rug, two tables, parasol of cloth, lanterns, an olive tree."""
    rug = S.printed('p_rug', kilim(3, 160, 96), 0.3, 0.95); b.box(-1.75, 1.75, -0.95, 0.95, 0.0, 0.012, rug, 'bu'); b.face([(-1.75, -0.95, 0.013), (1.75, -0.95, 0.013), (1.75, 0.95, 0.013), (-1.75, 0.95, 0.013)], rug, [(0, 0), (1, 0), (1, 1), (0, 1)]); red = S.cloth('p_check', '#b8392f', '#f3ead8', 'check', 9); straw = S.wood('straw', '#c9a565', 'u', 0.02, 0.2, 5); ch = S.paintwood('p_chair', '#3f6d7d', 'v', 0, 0.35, 3, tint=0.0)
    with b.at(z=0.012): table_set(b, -0.95, 0.10, k, red, (20, 200), seat=straw, m=ch); table_set(b, 0.95, -0.05, k, red, (-15, 172), seat=straw, m=ch)
    b.lathe([(0, 0), (0.24, 0), (0.24, 0.10), (0.05, 0.13), (0.05, 0.30)], k.con, 12, 0.0, 0.62, 0); b.tube([(0.0, 0.62, 0.1), (0.0, 0.62, 2.62)], 0.026, k.wood, 6); cm = S.cloth('p_parasol', '#efe3c6', '#c5583f', 'stripe', 2, soft=0.45); n = 8; R = 1.45; P = lambda i, r, z: (r * math.cos(2 * math.pi * (i + 0.5) / n), 0.62 + r * math.sin(2 * math.pi * (i + 0.5) / n), z)
    with b.moving(wind=0.05):
        for i in range(n):
            a, c = P(i, R, 2.05), P(i + 1, R, 2.05); t = (0, 0.62, 2.58); mk = S.cloth('p_par_a', '#efe3c6', '#efe3c6', 'stripe', 2, soft=0.45) if i % 2 else S.cloth('p_par_b', '#c5583f', '#c5583f', 'stripe', 2, soft=0.45); b.face([a, c, t], mk, [(0, 0), (1, 0), (0.5, 1)]); b.face([(c[0], c[1], 2.03), (a[0], a[1], 2.03), (0, 0.62, 2.555)], mk, [(0, 0), (1, 0), (0.5, 1)]); a2, c2 = P(i, R + 0.01, 1.87), P(i + 1, R + 0.01, 1.87); a3, c3, a4, c4 = P(i, R - 0.02, 1.87), P(i + 1, R - 0.02, 1.87), P(i, R - 0.02, 2.04), P(i + 1, R - 0.02, 2.04); b.face([a2, c2, c, a], mk, [(0, 0), (1, 0), (1, .2), (0, .2)]); b.face([c3, a3, a4, c4], mk, [(0, 0), (1, 0), (1, .2), (0, .2)]); b.tube([(0, 0.62, 2.40), P(i, R * 0.97, 2.03)], 0.009, k.wood, 3)
    lantern(b, 0.0, 0.30, 1.70, k, 0.95, 1.6, 0.30); tree_pot(b, 1.75, 0.72, 0, k, 0.95, 'olive'); tin(b, -1.70, 0.80, 0, k, 1.0, 1); tin(b, -1.42, 0.86, 0, k, 0.9, 0)


def p_plants(b, k): tree_pot(b, -0.55, 0.15, 0, k, 1.05, 'lemon'); tree_pot(b, 0.75, 0.18, 0, k, 0.95, 'boug'); jar(b, 0.12, 0.05, 0, k.terra, 0.95, 1); H.foliage(b, 0.12, 0.05, 0.72, 0.25, k, 26, 1); tin(b, -0.15, -0.32, 0, k, 1.0, 0); tin(b, 0.42, -0.28, 0, k, 0.9, 2); tin(b, -0.95, -0.22, 0, k, 0.95, 3)
def p_loft(b, k): pigeon_loft(b, -0.87, -0.52, 0.12, k, power=1.2)


def p_planks(b, k):
    """Bridge of planks over the gap between two roofs (2.8 m wide, 4.6 m long) with a rope and bulbs along its back edge. RIDEABLE."""
    t, y0, y1, xe, xm = 0.11, -1.36, 1.44, 2.30, 1.95; n = 12; r = b.r; bm = k.beam; dk = [S.wood(f'p_deck{i}', c, 'u', 0, 0.6, 50 + i) for i, c in enumerate(('#a98256', '#8f6d48', '#b79468'))]
    for i in range(n):                                                          # planks run along the ride; their ends lie a little differently
        a = y0 + (y1 - y0) * i / n + 0.006; c = y0 + (y1 - y0) * (i + 1) / n - 0.006; m = dk[int(r.integers(3))]; b.box(-xm, xm, a, c, t - 0.05, t, m, 'lr')
        for x in (-1.75, -0.6, 0.6, 1.75): b.box(x - 0.012, x + 0.012, (a + c) / 2 - 0.012, (a + c) / 2 + 0.012, t, t + 0.004, k.iron, 'b')
    pl = S.metal('p_tread', '#5b5a56', 0.55, 49, ribs=0.09, rib_depth=0.006, gloss=0.5); pl.detail = 1.3; b.quad((-xe, y0, 0.0), (-xm, y0, t), (-xm, y1, t), (-xe, y1, 0.0), pl, 0.3); b.quad((xm, y0, t), (xe, y0, 0.0), (xe, y1, 0.0), (xm, y1, t), pl, 0.6); [b.face([(s_ * xe, y, 0), (s_ * xm, y, 0), (s_ * xm, y, t)], pl, flip=(s_ > 0) == (y < 0)) for s_ in (-1, 1) for y in (y0, y1)]
    for s_ in (-1, 1): b.face([(s_ * (xm - 0.05), y1, t - 0.052), (s_ * xe, y1, -0.003), (s_ * xe, y0, -0.003), (s_ * (xm - 0.05), y0, t - 0.052)], pl, rnd=0.5, flip=s_ < 0)
    for x in (-1.75, -0.6, 0.6, 1.75): b.box(x - 0.05, x + 0.05, y0 - 0.02, y1 + 0.02, t - 0.13, t - 0.05, bm)
    for y in (y0 + 0.15, 0.04, y1 - 0.15): b.box(-1.9, 1.9, y - 0.045, y + 0.045, -0.16, t - 0.13, k.steel); b.box(-1.9, 1.9, y - 0.07, y + 0.07, -0.18, -0.155, k.steel)
    [b.tube([(x, y0 + 0.15, -0.14), (x + 1.2, y1 - 0.15, -0.14)], 0.014, k.steel, 4) for x in (-1.8, 0.6)]
    for x in (-1.85, 0.0, 1.85): b.box(x - 0.035, x + 0.035, y1 + 0.02, y1 + 0.09, -0.12, 1.12, k.wood); b.box(x - 0.045, x + 0.045, y1 + 0.01, y1 + 0.10, 1.12, 1.15, k.iron)
    for zz, s_ in ((0.98, 0.06), (0.55, 0.05)): [b.tube([(xa + 1.85 * j / 5, y1 + 0.055, zz - s_ * 4 * (j / 5) * (1 - j / 5)) for j in range(6)], 0.014, S.cloth('p_rope', '#c9b083', '#b09566', 'stripe', 3), 5) for xa in (-1.85, 0.0)]
    bulbs(b, (-1.85, y1 + 0.02, 1.10), (0.0, y1 + 0.02, 1.10), 5, k, 0.12, 0.40); bulbs(b, (0.0, y1 + 0.02, 1.10), (1.85, y1 + 0.02, 1.10), 5, k, 0.12, 0.40); b.extras['free'] = [-1.3, 1.4]


_KX = [(round(-1.7 + 3.4 * i / 12, 4), round(1.10 * (0.25 * i / 12 + 0.75 * (i / 12) ** 2), 4)) for i in range(13)]                  # the ridden outline: the wheels follow it, do not change it
KY, KB_, KN = (-1.22, 1.30), 0.075, 11                                                 # sides, thickness of the side beams, number of boards
KW = (KY[1] - KY[0] - 2 * KB_) / KN; KC = (-1.47, -0.55, 0.50, 1.55)                   # width of a board; where it is screwed down


def kick_board(i, color, seed):
    """One of the woods of the kicker's boards. The grain runs along the ride wherever the board bends; screws at every beam, trodden and muddy in the middle, worn yellow arrows."""
    m = S.wood(f'p_kick{i}', color, 'u', 0, 0.50, seed, vary=0.40); f0 = m.f; ar = LT.canvas(260, 130, (0, 0, 0, 0)); d = LT.ImageDraw.Draw(ar)
    for j in range(3): x = 30 + 74 * j; d.polygon([(x, 12), (x + 34, 12), (x + 84, 65), (x + 34, 118), (x, 118), (x + 48, 65)], fill='#f2c23a')
    pa = LT.art(ar)

    def f(q):
        u, v = q.u, q.v; q.u, q.v = q.x, q.y; r = f0(q); q.u, q.v = u, v; c = r['c']; n = q.fbm(5, 5, 0.66, 5); g = q.fbm((1.1, 15, 15), 3, 0.62, 8); y = (q.y - KY[0] - KB_) % KW; up = q.NG[:, 2] > 0.5
        mud = np.exp(-(q.y / 0.40) ** 2) * step(0.62 * g + 0.38 * n, 0.40, 0.62) * up; c = mix(c, C('#4b3b2d'), mud * 0.50); t = S.sample(pa, (q.x + 1.25) / 2.3, (q.y + 0.62) / 1.24, False, 1.5)[:, 3] * (np.abs(q.y) < 0.62) * (q.x > -1.25) * (q.x < 1.05) * up; c = mix(c, C('#dfa42c'), t * (1 - 0.85 * step(0.5 * n + 0.5 * g, 0.44, 0.60)) * (1 - 0.35 * mud))
        dx = np.min([np.abs(q.x - x) for x in KC], 0); dy = np.minimum(np.abs(y - 0.045), np.abs(y - KW + 0.045)); s = np.hypot(dx, dy); c = mix(c, C('#5b3a26'), step(s, 0.030, 0.010) * 0.45 * up); c = mix(c, C('#1f1c1a'), step(s, 0.0105, 0.0065) * up); e = np.minimum(y, KW - y); c = sc(c, 1 - 0.35 * step(e, 0.016, 0.004) * up); r['c'] = c; return r
    m.f = f; m.detail = 1.15; return m


def p_kicker(b, k):
    """Kicker of eleven thick boards, bent along the way up, between two side beams on three cross beams; posts and braces carry its high end. 3.4 m long, 1.10 m high, 2.5 m wide. RIDEABLE."""
    (y0, y1), th, r = KY, 0.05, b.r; n = 6; X = [-1.7 + 3.4 * i / n for i in range(n + 1)]; top = lambda x: float(np.interp(x, [p[0] for p in _KX], [p[1] for p in _KX])); z_ = lambda x: 0.022 + (0.0688 - 0.022) * (x + 1.7) / (X[1] + 1.7) if x < X[1] else top(x); slope = (top(X[-1]) - top(X[-2])) / (X[-1] - X[-2])
    dk = [kick_board(i, c, 70 + i) for i, c in enumerate(('#ab8558', '#8d6b47', '#b99a6e', '#9a7a55'))]; end = S.wood('p_kend', '#c3a57c', 'v', 0, 0.35, 77); tm = S.wood('p_kbeam', '#6a4d35', 'u', 0, 0.55, 78); dk_ = S.flat('p_kgap', '#17120e', 0.95, dirt=0)
    red, wh = S.paintwood('p_edge', '#bf3826', 'u', 0, 0.60, 47, tint=0.0), S.paintwood('p_edgew', '#e4dccd', 'u', 0, 0.60, 48, tint=0.0)

    def stripes(q):                                                            # the side beams: painted red and white, worn at the edges
        u, v = q.u, q.v; q.u = q.x; q.v = np.where(np.abs(q.NG[:, 2]) > 0.5, q.y, q.z); a, c = red.f(q), wh.f(q); q.u, q.v = u, v; w = (np.floor((q.x + 1.7) / 0.3401) % 2 > 0.5)[:, None]; a['c'] = np.where(w, c['c'], a['c']); return a
    ed = S.Mat('p_kedge', stripes, avg='#c98d7c', rough=0.6, spec=0.35)
    # boards: one strip each over all six bends, a slit to the next one, ends that lie a little differently
    for i in range(KN):
        a = y0 + KB_ + KW * i + 0.0045; c = a + KW - 0.009; m = dk[(i * 5 + int(r.integers(2))) % 4]; q = float(r.random()); sid = b._sid(); f0, f1 = 0.030 * float(r.random()), 0.015 + 0.055 * float(r.random()); P = [(X[0] - f0, 0.022)] + [(x, z_(x)) for x in X[1:-1]] + [(X[-1] + f1, top(X[-1]) + f1 * slope)]
        for (xa, za), (xb, zb) in zip(P, P[1:]): b.face([(xa, a, za), (xb, a, zb), (xb, c, zb), (xa, c, za)], m, [(xa, a), (xb, a), (xb, c), (xa, c)], q, smooth=sid)
        xa, xe, ze = P[0][0], *P[-1]; b.face([(xa - 0.024, a, 0.002), (xa, a, 0.022), (xa, c, 0.022), (xa - 0.024, c, 0.002)], end, rnd=q); b.face([(xe, a, ze - th), (xe, c, ze - th), (xe, c, ze), (xe, a, ze)], end, rnd=q)
    for xa, xb in zip(X, X[1:]):                                               # what one sees through the slits, and the underside
        za, zb = max(0.003, z_(xa) - 0.036), z_(xb) - 0.036; ya, yb = y0 + 0.06, y1 - 0.06; b.face([(xa, ya, za), (xb, ya, zb), (xb, yb, zb), (xa, yb, za)], dk_, rnd=0.5)
        if xa > -1.2: b.face([(xa, yb, z_(xa) - th), (xb, yb, z_(xb) - th), (xb, ya, z_(xb) - th), (xa, ya, z_(xa) - th)], k.soffit, rnd=0.5)
    st = lambda x, d: (x, z_(x) + d)                                            # flat steel across the front ends
    (xa, za), (xb, zb) = st(-1.51, 0.007), st(-1.43, 0.007); b.quad((xa, y0 + KB_, za), (xb, y0 + KB_, zb), (xb, y1 - KB_, zb), (xa, y1 - KB_, za), k.steel); b.quad((xa, y1 - KB_, za - 0.007), (xa, y0 + KB_, za - 0.007), (xa, y0 + KB_, za), (xa, y1 - KB_, za), k.steel)
    # side beams: they stand 5 cm above the boards
    for ya, yc, near in ((y0, y0 + KB_, True), (y1 - KB_, y1, False)):
        sid = b._sid(); xs = [X[0] - 0.03] + X[1:-1] + [X[-1] + 0.03]; Z = [(x, z_(max(x, X[0]))) for x in xs]; lo = lambda z: max(0.0, z - 0.13)
        for (xa, za), (xb, zb) in zip(Z, Z[1:]):
            b.face([(xa, ya, za + 0.052), (xb, ya, zb + 0.052), (xb, yc, zb + 0.052), (xa, yc, za + 0.052)], ed, rnd=0.4, smooth=sid); b.face([(xa, ya, lo(za) if near else za - 0.03), (xb, ya, lo(zb) if near else zb - 0.03), (xb, ya, zb + 0.052), (xa, ya, za + 0.052)], ed, rnd=0.5); b.face([(xb, yc, lo(zb) if not near else zb - 0.03), (xa, yc, lo(za) if not near else za - 0.03), (xa, yc, za + 0.052), (xb, yc, zb + 0.052)], ed, rnd=0.6)
        (xa, za), (xb, zb) = Z[0], Z[-1]; b.face([(xa, yc, 0), (xa, ya, 0), (xa, ya, za + 0.052), (xa, yc, za + 0.052)], end, rnd=0.5); b.face([(xb, ya, lo(zb)), (xb, yc, lo(zb)), (xb, yc, zb + 0.052), (xb, ya, zb + 0.052)], end, rnd=0.7)
        if not near: b.face([(Z[2][0], yc, lo(Z[2][1])), (xb, yc, lo(zb)), (xb, ya, lo(zb)), (Z[2][0], ya, lo(Z[2][1]))], ed, rnd=0.5)
    # what carries it
    for x in KC[1:]:
        z = z_(x) - th; b.box(x - 0.045, x + 0.045, y0 - 0.04, y1 + 0.13, max(0, z - 0.10), z, tm, 't' if z > 0.2 else 'tu')
        if z < 0.3: continue
        b.box(x - 0.05, x + 0.05, y0 - 0.04, y1 + 0.24, 0, 0.085, tm, 'u')
        for y in (y0 + 0.10, 0.04, y1 - 0.10): b.box(x - 0.04, x + 0.04, y - 0.04, y + 0.04, 0.085, z - 0.10, tm, 'tu')
        for ya, yc in ((y0 + 0.14, 0.0), (0.08, y1 - 0.14)): b.tube([(x + 0.055, ya, 0.11), (x + 0.055, yc, z - 0.13)], 0.022, tm, 4)
    for y in (y0 + 0.10, y1 - 0.10): b.tube([(0.56, y, 0.12), (1.50, y, top(1.50) - th - 0.14)], 0.026, tm, 4)


def roof_kicker(b, k):
    p_kicker(b, k); b.extras['free'] = [-1.3, 1.3]
    for x in (-1.62, 0.04, 1.62): b.box(x - 0.035, x + 0.035, 1.42, 1.49, 0, 1.95, k.wood, 'b'); b.box(x - 0.045, x + 0.045, 1.41, 1.50, 1.95, 1.98, k.iron); b.box(x - 0.09, x + 0.09, 1.37, 1.54, 0, 0.018, k.steel, 'bu')
    for a, c in ((-1.62, 0.04), (0.04, 1.62)): bulbs(b, (a, 1.45, 1.92), (c, 1.45, 1.92), 5, k, 0.16, 0.62)
    for x in (0.4, 1.45): b.light(x, 1.25, 1.75, WARM, 1.0, 0.2)


def lamp_pier(b, k):
    """Pier for a street lamp outside the edge of the street: a slab a hand above the edge stones, a moulding and a buttress down the wall. Origin: middle of the lamp's foot at the height of the street;
    the lamp stands 2.45 m from the middle of the way, the face of the wall is at 2.10 (y = 0.35 here)."""
    cp = S.stone('pier_cap', 'smooth', ('#a2988a', '#b7ac9b'), seed=31, moss=0.25, dirt=0.55); st = S.stone('pier', 'ashlar', ('#8f8577', '#a0958a', '#7d7468', '#a99e8f'), '#5a544b', 0.44, 0.27, 0.014, 0.6, 0.0, 33, 0.8); st.detail = 0.55
    b.bevbox(-0.38, 0.38, -0.36, 0.37, -0.09, 0.035, cp, 0.016, 'ub'); b.box(-0.38, 0.38, -0.36, 0.37, -0.09, -0.085, cp, 'tbflr'); b.box(-0.325, 0.325, -0.305, 0.37, -0.17, -0.09, cp, 'tb'); b.box(-0.27, 0.27, -0.25, 0.37, -2.45, -0.17, st, 'tbu')
    b.quad((-0.27, 0.37, -2.95), (0.27, 0.37, -2.95), (0.27, -0.25, -2.45), (-0.27, -0.25, -2.45), st); [b.face([(x, -0.25, -2.45), (x, 0.37, -2.95), (x, 0.37, -2.45)], st, flip=x < 0) for x in (-0.27, 0.27)]
    for s_ in (-1, 1): b.light(0.0, 0.42 * s_, 3.35, WARM, 5.0, 0.10)
    coarse(b, 0.7)


def tree_bed(b, k):
    """Bed of a tree in a yard: a ring of hewn stones, soil with moss and leaves, a small lantern on a stake that shines up into the tree. Origin: foot of the trunk."""
    n = 14; P = np.array([lin(x) for x in ('#8f8577', '#a0958a', '#7d7468', '#a99e8f', '#93806c')])

    def ring(q):
        a = (np.arctan2(q.y, q.x) / (2 * math.pi) + 0.5) * 11; i = np.floor(a); e = np.minimum(a - i, i + 1 - a) * 0.27; r = rand(i, seed=5); m = q.fbm(9, 4, 0.62, 3); c = sc(P[(r * 4.99).astype(int)], 0.70 + 0.55 * m); c = mix(c, C('#4d5a2c'), step(q.fbm(3.5, 4, 0.6, 4), 0.54, 0.68) * 0.5); j = step(e, 0.016, 0.006); return dict(c=mix(c, C('#2b2620'), j * 0.85), h=m * 0.006 - j * 0.012, paint=0.0, rough=0.9)
    def soil(q):
        m, g = q.fbm(14, 4, 0.65, 6), q.fbm(3.2, 4, 0.6, 7); f1, _, l, _ = cells(q.P, 0.055, 0.95, 8); c = sc(np.repeat(C('#4a3828')[None], q.n, 0), 0.6 + 0.8 * m); c = mix(c, C('#55652f'), step(g, 0.50, 0.62) * 0.75); c = mix(c, sc(P[(l * 37 % 1 * 4.99).astype(int)] * C('#d9a05a') * 1.6, 0.7 + 0.5 * m), step(f1, 0.024, 0.017) * (l > 0.62) * 0.85); return dict(c=c, h=m * 0.012, paint=0.0, rough=0.95)
    b.lathe([(0.56, 0.0), (0.545, 0.17), (0.50, 0.20), (0.43, 0.195), (0.41, 0.10)], S.Mat('bed_rim', ring, avg='#8d8376', rough=0.9, spec=0.2), n); b.lathe([(0.42, 0.115), (0.22, 0.165), (0.0, 0.185)], S.Mat('bed_soil', soil, avg='#4a3a2a', rough=0.95, spec=0.1), n)
    b.tube([(-0.26, -0.24, 0.10), (-0.26, -0.24, 0.62)], 0.014, k.iron, 4); lantern(b, -0.26, -0.24, 0.60, k, 0.72, 3.2); coarse(b)


def yard_set(b, k):
    """Corner of a yard of the lower quarter: a low stone wall with a lantern and pots on it, three worn steps beside it, big jars in front. Seen from the road, from high above."""
    b.r = np.random.default_rng(322); st = S.stone('yard_stone', 'ashlar', ('#8f8577', '#a0958a', '#7d7468', '#a99e8f'), '#5a544b', 0.40, 0.20, 0.014, 0.6, 0.0, 35, 0.9); cp = S.stone('yard_cap', 'smooth', ('#a2988a', '#b7ac9b'), seed=36, moss=0.45, dirt=0.6)
    b.box(-1.35, 0.50, 0.06, 0.36, 0, 0.56, st, 'bt')
    for i in range(4): x = -1.39 + 0.4825 * i; b.bevbox(x + 0.004, x + 0.4785, 0.02, 0.40, 0.56, 0.625 + 0.006 * (i % 2), cp, 0.012, 'b')
    for i in range(3): b.bevbox(0.52, 1.35, -0.52 + 0.30 * i, 0.40, 0.19 * i, 0.19 * (i + 1), cp, 0.014, 'bu' if i == 2 else 'b')
    for i, (x, y, z, s_, r_) in enumerate(((-1.08, 0.20, 0.62, 0.62, 0.20), (-0.34, 0.21, 0.62, 0.55, 0.17), (-1.02, -0.30, 0.0, 1.05, 0.27), (-0.30, -0.26, 0.0, 0.80, 0.22))): jar(b, x, y, z, k.terra, s_, 1, 7); H.foliage(b, x, y, z + 0.60 * s_, r_, k, 18, size=1.25)
    b.tube([(0.28, 0.21, 0.62), (0.28, 0.21, 1.02)], 0.016, k.iron, 4); lantern(b, 0.28, 0.21, 1.00, k, 0.85, 1.9); coarse(b)


def coarse(b, d=0.5):
    """Fewer points of the common picture for what is never seen from nearer than eight metres: the kicker beside it takes them."""
    for m in b.mats: m.detail = d * getattr(m, 'detail', 1.0)


SHARED = {
    'props_a': ({'roof_kicker': prop('roof_kicker', 316, roof_kicker, kind='ramp', surf='wood', top=[list(p) for p in _KX]), 'plank_bridge': prop('plank_bridge', 317, p_planks, kind='ramp', surf='wood', top=[[-2.3, 0.0], [-1.95, 0.11], [1.95, 0.11], [2.3, 0.0]]), 'lamp_pier': prop('lamp_pier', 319, lamp_pier), 'tree_bed': prop('tree_bed', 320, tree_bed), 'yard_set': prop('yard_set', 322, yard_set)}, 1024, 2048)}
# Things for roofs that no trail places at present (the roofs bring their own chimneys, tanks and washing lines): baked only when they are asked for by name, and not part of the file
SPARE = {
    'props_b': ({'stair_house': prop('stair_house', 311, p_stair_house), 'water_tank': prop('water_tank', 312, p_water_tank), 'solar_heater': prop('solar_heater', 313, p_solar), 'skylight': prop('skylight', 314, p_skylight), 'billboard': prop('billboard', 315, p_billboard), 'coolers': prop('coolers', 318, p_coolers)}, 2048, 1024),
    'props_c': ({'chimney_a': prop('chimney_a', 321, p_chimney_a), 'chimney_b': prop('chimney_b', 322, p_chimney_b), 'chimney_c': prop('chimney_c', 323, p_chimney_c), 'chimney_cat': prop('chimney_cat', 324, p_chimney_cat), 'antennas': prop('antennas', 325, p_antennas), 'dishes': prop('dishes', 326, p_dishes), 'laundry': prop('laundry', 327, p_laundry), 'pigeon_loft': prop('pigeon_loft', 329, p_loft), 'terrace_cafe': prop('terrace_cafe', 330, p_cafe), 'roof_plants': prop('roof_plants', 331, p_plants)}, 2048, 1024)}


def prop_weight(d):
    big = np.bincount(d.poly, d.area)[d.poly]; k = np.where((d.fn[:, 0] > 0.8) & (big > 0.3), 0.5, 1.0); return k * np.array([getattr(m, 'detail', 1.0) for m in d.mats])[d.mat]


def bake_shared(name, draft=False):
    """A set of props in one picture. A roof surface below each keeps the street lamps away and gives the light that bounces off a roof."""
    fs, W, HH = {**SHARED, **SPARE}[name]; ms = [f().mesh() for f in fs.values()]; k = 2 if draft else 1; g = B('ground', 1); bl = S.flat('roof_below', '#8a7266', 0.9); [g.quad((40 * i - 20, -7, z), (40 * i + 20, -7, z), (40 * i + 20, 6, z), (40 * i - 20, 6, z), bl) for i, m in enumerate(ms) for z in (-3.2 if m.name == 'lamp_pier' else -0.004,)]; [print(f'  {m.name}: {len(m.tri)} tris', flush=True) for m in ms]
    see = BK.seen_from; BK.seen_from = lambda m, ids, cams, sc, **q: see(m, ids, cams, scene_of(m), **q)      # the roof gives light from below but hides no underside: the plank bridge spans a lane
    try: return bake_many(ms, RoofLook(), W // k, HH // k, extra=[g.mesh()], n_sun=6 if draft else 12, n_sky=8 if draft else 24, eye=np.array([(-6, -11, 3.2), (1, -12, 3.2)]), weight=prop_weight, low=1.0, relief=True, gloss=4 if draft else 10)
    finally: BK.seen_from = see


# ---------------------------------------------------------------------------------------------------- 2b. signs that hang over the street
# Small models of their own, so that no word belongs to a house. Origin: on the wall, lower edge of the sign; it stands out towards the
# street and is read by the rider who comes down the lane. Names that begin with neon_ also colour the wet stones (level.py).
class Panel:
    """Picture of a sign, w × h metres: painted sheet (im) and the light of glass tubes on it (E)."""
    K = 3; PX = 176
    def __init__(s, w, h, bg): s.w, s.h = w, h; s.W, s.H = int(w * s.PX), int(h * s.PX); s.im = LT.canvas(s.W * s.K, s.H * s.K, bg); s.d = LT.ImageDraw.Draw(s.im); s.E = np.zeros((s.H, s.W, 3), np.float32)
    def p(s, x, z): q = s.PX * s.K; return x * q, (s.h - z) * q                                  # metres from the lower left corner → pixels
    def text(s, t, x, z, size, color, im=None, font='BarlowCondensed-700', stack=0.0, wide=None):
        """Capital letters `size` metres high around (x, z); stack: distance of letters that stand below each other."""
        im = im or s.im; q = s.PX * s.K; f = size / 0.70 * q
        if stack: [LT.write(im, c, s.p(x, z + ((len(t) - 1) / 2 - i) * stack), int(f), color, font, max_width=(wide or 9) * q) for i, c in enumerate(t)]
        else: LT.write(im, t, s.p(x, z), int(f), color, font, max_width=(wide or 9) * q)
    def glow(s, S_, tube, core, gain=1.0, sig=0.011):
        e = np.exp(-(S_ / sig) ** 2)[..., None] * lin(core) * 2.3 + (np.exp(-S_ / 0.030) * 0.90 + np.exp(-S_ / 0.13) * 0.055)[..., None] * lin(tube); k = s.K; e = e[:s.H * k, :s.W * k].reshape(s.H, k, s.W, k, 3).mean((1, 3)); s.E = np.maximum(s.E, (e * gain).astype(np.float32))
    def neon(s, t, x, z, size, tube, core, off=0.030, face=None, **q):
        """Letters with a glass tube along their inner edge."""
        from scipy import ndimage as nd
        if face: s.text(t, x, z, size, face, **q)
        m = LT.canvas(*s.im.size, '#000000'); s.text(t, x, z, size, '#ffffff', m, **q); a = np.asarray(m.convert('L')) > 127; u = s.PX * s.K; D = nd.distance_transform_edt(a) / u - nd.distance_transform_edt(~a) / u; s.glow(np.abs(D - off), tube, core)
    def line(s, pts, tube, core, gain=1.0, closed=False, sig=0.011):
        """Glass tube along points in metres."""
        from scipy import ndimage as nd
        m = LT.Image.new('L', s.im.size, 0); q = [s.p(*p) for p in pts]; LT.ImageDraw.Draw(m).line(q + q[:1] * closed, fill=255, width=3, joint='curve'); s.glow(nd.distance_transform_edt(np.asarray(m) < 128) / (s.PX * s.K), tube, core, gain, sig)
    def dots(s, pts, r=0.022, color='#ffd48a', power=2.2):
        """Small light bulbs."""
        for x, z in pts: a, c = s.p(x, z); q = r * 1.7 * s.PX * s.K; s.d.ellipse((a - q, c - q, a + q, c + q), fill='#2a1d14')
        y, x = np.mgrid[0:s.H, 0:s.W].astype(np.float32); x = (x + 0.5) / s.PX; y = s.h - (y + 0.5) / s.PX
        for a, c in pts: D = np.hypot(x - a, y - c); s.E = np.maximum(s.E, (np.clip((r - D) / 0.006, 0, 1) * power + np.exp(-np.maximum(D - r, 0) / 0.03) * 0.35)[..., None] * lin(color))
    def mat(s, name, age=0.12, back=0.0):
        """back: light that shines through the whole painted sheet (light box)."""
        a = LT.art(s.im.resize((s.W, s.H), LT.Image.LANCZOS)); e = np.dstack([s.E + a[..., :3] * back, np.ones((s.H, s.W), np.float32)]).astype(np.float32); m = S.printed(name, a, age, 0.4); old = m.f
        def f(q): r = old(q); r['emit'] = S.sample(e, q.uv[:, 0], q.uv[:, 1], False, 1.0)[:, :3]; return r
        m.f = f; m.detail = 1.5; m.glow = e[..., :3].reshape(-1, 3).mean(0) * 0.6; return m


def circle_(w, n=26): return [(w / 2 + w / 2 * math.cos(a), w / 2 + w / 2 * math.sin(a)) for a in np.arange(n) / n * 2 * math.pi]
def round_(w, h, r, n=5): return [(cx + r * math.cos(a), cz + r * math.sin(a)) for cx, cz, a0 in ((w - r, h - r, 0), (r, h - r, 90), (r, r, 180), (w - r, r, 270)) for a in np.radians(a0 + 90 * np.arange(n + 1) / n)]
def inset(p, d):
    q = np.array(p); a = np.roll(q, 1, 0); c = np.roll(q, -1, 0); t = c - a; t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; return [tuple(v) for v in q + np.column_stack([-t[:, 1], t[:, 0]]) * d]


def case_(b, p, w, h, m, edge, out, t=0.07):
    """Flat box with the outline p (counter-clockwise, metres); the picture looks up the lane, the back is plain sheet."""
    with b.at(y=-out, rot=-90):
        P = np.array([(x, -t, z) for x, z in p]); [b.face([P[i] for i in q], m, [(p[i][0] / w, p[i][1] / h) for i in q], 0.5) for q in ears(P)]; [b.face([(p[i][0], t, p[i][1]) for i in q][::-1], edge) for q in ears(P)]; sid = b._sid()
        for (a, c), (e, f) in zip(p, p[1:] + p[:1]): b.quad((e, -t - 0.012, f), (a, -t - 0.012, c), (a, t, c), (e, t, f), edge, smooth=sid if len(p) > 12 else 0)
        q = inset(p, 0.022)
        for (a, c), (e, f), (a1, c1), (e1, f1) in zip(p, p[1:] + p[:1], q, q[1:] + q[:1]): b.quad((a, -t - 0.012, c), (e, -t - 0.012, f), (e1, -t - 0.012, f1), (a1, -t - 0.012, c1), edge)


def arms(b, k, zs, out): [(b.tube([(0, -out - 0.02, z), (0, 0, z)], 0.020, k.iron, 4), b.box(-0.05, 0.05, -0.02, 0, z - 0.10, z + 0.10, k.iron, 'b')) for z in zs]


def scroll_arm(b, k, z, w, out, drop=0.16, hooks=(0.2, 0.8)):
    """Wrought iron arm with a curl, from which a board hangs on two hooks."""
    y1 = -out - w - 0.08; b.tube([(0, 0, z), (0, y1, z), (0, y1 - 0.07, z + 0.05), (0, y1 - 0.02, z + 0.11), (0, y1 + 0.04, z + 0.07)], 0.018, k.iron, 4); b.box(-0.05, 0.05, -0.025, 0, z - 0.42, z + 0.22, k.iron, 'b')
    c = [(0, -0.02, z - 0.36), (0, -0.16, z - 0.34), (0, -0.34, z - 0.20), (0, -0.52, z - 0.04)]; b.tube(c, 0.013, k.iron, 4); b.tube([(0, -0.10 + 0.075 * math.cos(a) * (1 - a / 14), z - 0.12 + 0.075 * math.sin(a) * (1 - a / 14)) for a in np.linspace(0, 8.5, 12)], 0.009, k.iron, 3)
    for q in hooks: b.tube([(0, -out - w * q, z), (0, -out - w * q, z - drop)], 0.007, k.iron, 3)


def small_lamp(b, k, y, z, power=1.5):
    """Hooded lamp on an arm that lights a painted board from above."""
    b.tube([(0, 0, z), (-0.10, y * 0.5, z + 0.16), (-0.34, y, z + 0.10)], 0.012, k.iron, 4)
    with b.at(x=-0.36, y=y, z=z + 0.06, ry=-28):
        with BB.both(b): b.lathe([(0.10, -0.10), (0.045, 0.02), (0, 0.04)], k.iron, 8)
        b.lathe([(0, -0.10), (0.05, -0.07), (0, -0.03)], k.bulb, 6)
    b.light(-0.46, y, z - 0.06, '#ffd9a4', power, 0.08); glows(b, -0.40, y, z - 0.02, 0.20)


def neon_light(b, y, z0, z1, color, power=0.8, r=0.5):
    b.light(-0.28, y, z0, color, power, 0.2, to=(-0.28, y, z1)); n = max(1, round((z1 - z0) / 1.4)); [glows(b, -0.12, y, z0 + (z1 - z0) * (i + 0.5) / n, r, color) for i in range(n)]


def sg_otel(b, k, ed):
    w, h = 0.62, 2.80; p = round_(w, h, 0.31, 7); c = Panel(w, h, '#0f2f6c'); c.neon('OTEL', w / 2, h / 2, 0.40, '#58b4ff', '#eaf6ff', stack=0.55, face='#24549c'); c.line(inset(p, 0.055), '#58b4ff', '#d4ecff', 0.75, True); case_(b, p, w, h, c.mat(b.name), ed, 0.34); arms(b, k, (0.45, h - 0.45), 0.34); neon_light(b, -0.65, 0.4, h - 0.4, '#3f9bff')


def sg_tiyatro(b, k, ed):
    """Tall red board with a point at the top and running bulbs around the edge."""
    w, h = 0.70, 3.50; p = [(0.35, 0), (w, 0.36), (w, h - 0.36), (0.35, h), (0, h - 0.36), (0, 0.36)]; c = Panel(w, h, '#6b1117'); c.d.polygon([c.p(*q) for q in inset(p, 0.10)], outline='#e9bf6c', width=5); c.neon('TİYATRO', w / 2, h / 2, 0.30, '#ff9a34', '#fff0c8', stack=0.40, face='#e8c27c'); q = inset(p, 0.05) ; q = q + q[:1]; L = [math.dist(a, e) for a, e in zip(q, q[1:])]; S_ = np.concatenate([[0], np.cumsum(L)]); n = 46
    c.dots([(float(np.interp(t, S_, [v[0] for v in q])), float(np.interp(t, S_, [v[1] for v in q]))) for t in np.arange(n) / n * S_[-1]], 0.017); case_(b, p, w, h, c.mat(b.name), ed, 0.32); arms(b, k, (0.75, h - 0.75), 0.32); neon_light(b, -0.67, 0.5, h - 0.5, '#ff7a3a', 0.9)


def sg_dans(b, k, ed):
    w, h = 0.60, 2.35; p = round_(w, h, 0.10, 3); c = Panel(w, h, '#1a1030'); c.neon('DANS', w / 2, h * 0.565, 0.36, '#ff3a9a', '#ffe0f0', stack=0.46, face='#4a1a48'); c.line(inset(p, 0.05), '#ff3a9a', '#ffc4e0', 0.7, True); star = [(0.30 + r * math.sin(a), 0.235 + r * math.cos(a)) for i in range(10) for r, a in [((0.105, 0.045)[i % 2], i * math.pi / 5)]]; c.line(star, '#38d6ff', '#e0fbff', 0.9, True); case_(b, p, w, h, c.mat(b.name), ed, 0.36); arms(b, k, (0.35, h - 0.35), 0.36); neon_light(b, -0.66, 0.3, h - 0.3, '#ff3a9a')


def sg_muzik(b, k, ed):
    w, h = 0.66, 3.05; p = round_(w, h, 0.14, 4); c = Panel(w, h, '#161a3c'); c.neon('MÜZİK', w / 2, 1.18, 0.33, '#8f7bff', '#efeaff', stack=0.45, face='#2f2f6a'); z = 2.58
    for x in (0.21, 0.44): c.line([(x + 0.055 * math.cos(a), z - 0.06 + 0.040 * math.sin(a)) for a in np.linspace(0, 6.283, 14)], '#2fe0d0', '#e4fffb', 0.95)
    c.line([(0.262, z - 0.05), (0.262, z + 0.26), (0.492, z + 0.31), (0.492, z - 0.05)], '#2fe0d0', '#e4fffb', 0.95); c.line([(0.262, z + 0.19), (0.492, z + 0.24)], '#2fe0d0', '#e4fffb', 0.95); case_(b, p, w, h, c.mat(b.name), ed, 0.34); arms(b, k, (0.4, h - 0.4), 0.34); neon_light(b, -0.67, 0.4, h - 0.4, '#7f6bff')


def sg_lokum(b, k, ed):
    w, h = 1.62, 0.82; p = round_(w, h, 0.26, 5); c = Panel(w, h, '#4a1230'); c.neon('LOKUM', w / 2, 0.47, 0.36, '#ff6aa6', '#fff0e8', face='#8a2f58'); c.line(inset(p, 0.05), '#ffb04a', '#fff0cc', 0.75, True); c.line([(0.32 + i * 0.049, 0.185 + 0.030 * math.sin(i * 0.9)) for i in range(21)], '#ffb04a', '#fff0cc', 0.8); case_(b, p, w, h, c.mat(b.name), ed, 0.28); arms(b, k, (0.25, h - 0.2), 0.28)
    for x in (0.35, 1.25): b.tube([(0, -0.28 - x, h), (0, 0, h + 0.62 * x + 0.12)], 0.008, k.iron, 3)
    neon_light(b, -1.1, 0.35, 0.45, '#ff6aa6', 1.0, 0.6)


def sg_kahve(b, k, ed):
    w = 1.34; p = circle_(w); c = Panel(w, w, '#3a2012'); x, z = w / 2, 0.80; A, C_ = '#ffab3e', '#fff2d2'; c.line(circle_(w - 0.11, 60) and [(0.055 + a, 0.055 + e) for a, e in circle_(w - 0.11, 60)], A, C_, 0.8, True); c.d.pieslice((*c.p(x - 0.22, z + 0.27), *c.p(x + 0.22, z - 0.21)), 0, 180, fill='#7a3f1e')
    c.line([(x - 0.23, z + 0.05), (x + 0.23, z + 0.05), (x + 0.20, z - 0.10), (x + 0.11, z - 0.20), (x - 0.11, z - 0.20), (x - 0.20, z - 0.10)], A, C_, 1.0, True); c.line([(x + 0.22, z + 0.02), (x + 0.32, z + 0.01), (x + 0.33, z - 0.08), (x + 0.20, z - 0.12)], A, C_); c.line([(x - 0.28, z - 0.255), (x + 0.28, z - 0.255)], A, C_); [c.line([(x + q + 0.022 * math.sin(t * 6), z + 0.11 + 0.18 * t) for t in np.linspace(0, 1, 9)], '#ffdca0', '#ffffff', 0.7) for q in (-0.10, 0.0, 0.10)]
    c.neon('KAHVE', x, 0.36, 0.185, '#ffcf8a', '#fff6e0', off=0.020, font='Barlow-600', face='#6a3a1e'); case_(b, p, w, w, c.mat(b.name), ed, 0.36); arms(b, k, (w / 2 - 0.12, w / 2 + 0.12), 0.40); neon_light(b, -1.03, 0.55, 0.75, '#ffa63e', 1.0, 0.6)


def sg_saat(b, k, ed):
    """The clock of the watchmaker: opal glass that is lit from inside."""
    w = 1.18; p = circle_(w); c = Panel(w, w, '#f6ead0'); x = w / 2; K = '#2a231c'; q = c.PX * c.K; c.d.ellipse((*c.p(0.03, w - 0.03), *c.p(w - 0.03, 0.03)), outline='#7a5a2c', width=int(0.045 * q))
    for i in range(60): a = i * math.pi / 30; r0 = 0.40 if i % 5 == 0 else 0.455; c.d.line((*c.p(x + r0 * math.sin(a), x + r0 * math.cos(a)), *c.p(x + 0.49 * math.sin(a), x + 0.49 * math.cos(a))), fill=K, width=int((0.036 if i % 15 == 0 else 0.024 if i % 5 == 0 else 0.008) * q))
    c.text('SAATÇİ', x, x - 0.20, 0.115, '#8a2f22', font='Barlow-600')
    for a, l, t in ((math.radians(306), 0.25, 0.050), (math.radians(54), 0.38, 0.032)): c.d.line((*c.p(x - 0.07 * math.sin(a), x - 0.07 * math.cos(a)), *c.p(x + l * math.sin(a), x + l * math.cos(a))), fill=K, width=int(t * q))
    c.d.ellipse((*c.p(x - 0.045, x + 0.045), *c.p(x + 0.045, x - 0.045)), fill=K); case_(b, p, w, w, c.mat(b.name, 0.05, 1.15), S.metal('saat_edge', '#8a6a34', 0.2, 5, bare=True), 0.44, 0.11); scroll_arm(b, k, w + 0.18, w, 0.44, 0.2, (0.5,)); neon_light(b, -1.03, 0.5, 0.7, '#ffe2ae', 0.8, 0.5)


def sg_cicek(b, k, ed):
    """A flower: eight petals as outline."""
    w = 1.40; n = 48; p = [(w / 2 + r * math.cos(a), w / 2 + r * math.sin(a)) for a in np.arange(n) / n * 2 * math.pi for r in [w / 2 * (0.84 + 0.16 * abs(math.cos(a * 4)) ** 0.7)]]; c = Panel(w, w, '#17402c'); c.line(inset(p, 0.055), '#ff5a8a', '#ffe4ea', 0.85, True); c.neon('ÇİÇEK', w / 2, w / 2, 0.27, '#5aff8a', '#efffe8', off=0.024, face='#2f7a4c', wide=1.02)
    for sg in (-1, 1): c.line([(w / 2 + 0.30 * t * sg, w / 2 - 0.30 - 0.05 * math.sin(3 * t)) for t in np.linspace(0, 1, 9)], '#5aff8a', '#efffe8', 0.8); c.line([(w / 2 + 0.30 * t * sg, w / 2 + 0.30 + 0.05 * math.sin(3 * t)) for t in np.linspace(0, 1, 9)], '#5aff8a', '#efffe8', 0.8)
    case_(b, p, w, w, c.mat(b.name), ed, 0.30); arms(b, k, (w / 2 - 0.15, w / 2 + 0.15), 0.42); neon_light(b, -1.0, 0.6, 0.8, '#ff6f9a', 1.0, 0.6)


def sg_plak(b, k, ed):
    w = 1.36; p = circle_(w); x = w / 2; c = Panel(w, w, '#14141c'); [c.d.ellipse((*c.p(x - r, x + r), *c.p(x + r, x - r)), outline='#2c2c3a', width=3) for r in np.arange(0.48, 0.60, 0.035)]; c.d.ellipse((*c.p(x - 0.45, x + 0.45), *c.p(x + 0.45, x - 0.45)), fill='#3c120c'); cc = lambda r, a0=0, a1=360: [(x + r * math.cos(math.radians(a)), x + r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, 50)]
    c.line(cc(0.62), '#23d8e0', '#e0ffff', 0.85); c.line(cc(0.51, 50, 90), '#23d8e0', '#e0ffff', 0.6); c.line(cc(0.51, 230, 270), '#23d8e0', '#e0ffff', 0.6); c.neon('PLAK', x, x, 0.36, '#ff6a3a', '#fff0da', off=0.026, face='#8a3018', wide=0.86); case_(b, p, w, w, c.mat(b.name), ed, 0.34); arms(b, k, (x - 0.12, x + 0.12), 0.38); b.light(-0.28, -1.02, 0.55, '#23cfe0', 1.0, 0.2, to=(-0.28, -1.02, 0.8)); [glows(b, -0.12, -1.02 - 0.42 * u, x + 0.42 * v, 0.40, '#23cfe0') for u, v in ((0, 1), (-0.87, -0.5), (0.87, -0.5))]      # halo on the rim, not on the word


def sg_terzi(b, k, ed):
    """Painted board without light of its own: scissors, name, a small lamp."""
    w, h = 0.98, 1.26; p = [(0.49, 0.0), (0.80, 0.14), (0.98, 0.42), (0.98, h - 0.12), (0.86, h), (0.12, h), (0, h - 0.12), (0, 0.42), (0.18, 0.14)]; c = Panel(w, h, '#1f4a40'); G = '#e9c878'; q = c.PX * c.K; c.d.line([c.p(*v) for v in inset(p, 0.05) + inset(p, 0.05)[:1]], fill=G, width=int(0.014 * q)); c.text('TERZİ', w / 2, 0.93, 0.21, '#f6ead0', wide=0.78)
    for s_ in (-1, 1): m = lambda u, v: c.p(0.49 + s_ * u, v); c.d.polygon([m(-0.018, 0.47), m(0.020, 0.47), m(0.085, 0.79), m(0.055, 0.76)], fill='#dfe3e0'); a, e = m(0.095, 0.29); r = 0.085 * q; c.d.ellipse((a - r, e - r, a + r, e + r), outline=G, width=int(0.030 * q)); c.d.line((*m(0.0, 0.47), *m(0.06, 0.36)), fill=G, width=int(0.032 * q))
    c.d.ellipse((*c.p(0.472, 0.488), *c.p(0.508, 0.452)), fill='#8a6a34'); case_(b, p, w, h, c.mat(b.name, 0.35), k.woodh, 0.26, 0.03); scroll_arm(b, k, h + 0.20, w, 0.26, 0.2, (0.16, 0.84)); small_lamp(b, k, -0.75, h + 0.30)


def sg_berber(b, k, ed):
    """Barber: cream board with stripes, a turning pole of glass next to it."""
    w, h = 0.52, 1.95; p = round_(w, h, 0.06, 2); c = Panel(w, h, '#f1e6cf'); q = c.PX * c.K
    for z0, z1 in ((0.0, 0.17), (h - 0.17, h)):
        for i in range(-3, 9): c.d.polygon([c.p(0.10 * i, z0), c.p(0.10 * i + 0.05, z0), c.p(0.10 * i + 0.05 + 0.17, z1), c.p(0.10 * i + 0.17, z1)], fill=('#b8332c', '#2f4f8a')[i % 2])
    c.text('BERBER', w / 2, h / 2, 0.205, '#23304a', stack=0.262); case_(b, p, w, h, c.mat(b.name, 0.35), k.woodh, 0.60, 0.03); arms(b, k, (0.25, h - 0.25), 0.60)
    A, B2, W_ = C('#c03028'), C('#2c4f98'), C('#f4efe4')
    def f(q_): t = (np.arctan2(q_.N[:, 1], q_.N[:, 0]) / (2 * math.pi) + q_.z / 0.42) % 1.0; c_ = np.where((t < 0.25)[:, None], A, np.where(((t > 0.5) & (t < 0.75))[:, None], B2, W_)).astype(np.float32); return dict(c=c_ * 0.5, h=np.zeros(q_.n, np.float32), paint=0.0, rough=0.2, emit=c_ * 0.75)
    m = S.Mat('berber_pole', f, avg='#d8a8a0', rough=0.2, spec=0.6); m.detail = 1.6; m.glow = lin('#e8b8b0') * 0.4; br = S.metal('berber_brass', '#a9843c', 0.1, 3, bare=True, gloss=0.3); y = -0.34; b.lathe([(0.10, 0.42), (0.10, 1.46)], m, 12, 0, y); b.lathe([(0, 0.24), (0.06, 0.28), (0.125, 0.34), (0.125, 0.43), (0.10, 0.44)], br, 10, 0, y); b.lathe([(0.10, 1.45), (0.125, 1.46), (0.125, 1.55), (0.07, 1.62), (0.05, 1.68), (0, 1.72)], br, 10, 0, y); arms(b, k, (0.38, 1.51), 0.30); b.light(-0.30, y, 0.95, '#ffe6d2', 0.6, 0.1); glows(b, -0.12, y, 0.95, 0.32, '#ffd9c8'); small_lamp(b, k, -0.86, h + 0.05, 1.2)


def sg_firin(b, k, ed):
    """Bakery: a golden sesame ring as big as a wheel, with the word on a board below it."""
    R_, r = 0.43, 0.125; y0 = -0.92; z0 = 0.98; n = 20; m = 8; sid = b._sid()
    def f(q): n_ = q.fbm(9, 4, 0.6, 5); s_ = step(q.fbm(42, 2, 0.5, 8), 0.60, 0.66); c = mix(C('#8a4416'), C('#d8893a'), step(n_, 0.3, 0.7)); c = mix(c, C('#f3dcae'), s_ * 0.9); return dict(c=c, h=s_ * 0.004, paint=0.0, rough=0.5)
    M = S.Mat('simit', f, avg='#b8702c', rough=0.5, spec=0.5); P = lambda i, j: (r * math.sin(j * 2 * math.pi / m), y0 + (R_ + r * math.cos(j * 2 * math.pi / m)) * math.cos(i * 2 * math.pi / n), z0 + (R_ + r * math.cos(j * 2 * math.pi / m)) * math.sin(i * 2 * math.pi / n)); [b.quad(P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1), M, smooth=sid) for i in range(n) for j in range(m)]
    w, h = 1.10, 0.36; p = round_(w, h, 0.05, 2); c = Panel(w, h, '#7a2a1c'); c.d.rounded_rectangle((*c.p(0.035, h - 0.035), *c.p(w - 0.035, 0.035)), 18, outline='#ecc87c', width=6); c.text('FIRIN', w / 2, h / 2, 0.20, '#fff0cc', font='Barlow-600'); case_(b, p, w, h, c.mat(b.name, 0.3), k.woodh, 0.37, 0.03); scroll_arm(b, k, 1.72, 1.10, 0.37, 0.19, (0.5,)); [b.tube([(0, -0.37 - x, h - 0.02), (0, -0.37 - x, 0.62)], 0.007, k.iron, 3) for x in (0.28, 0.82)]; small_lamp(b, k, -0.92, 1.95, 2.0); b.light(-0.6, -0.92, 0.62, '#ffd9a4', 0.8, 0.1)


def sg_kitap(b, k, ed):
    """Bookseller: an open book cut out of wood."""
    w, h = 1.30, 0.92; p = [(0.65, 0.06), (0.95, 0.0), (1.30, 0.05), (1.30, 0.80), (0.98, 0.92), (0.65, 0.82), (0.32, 0.92), (0, 0.80), (0, 0.05), (0.35, 0.0)]; c = Panel(w, h, '#7a2f2a'); q = c.PX * c.K; I = lambda s_: [c.p(0.65 + s_ * u, v) for u, v in ((0, 0.11), (0.30, 0.06), (0.59, 0.105), (0.59, 0.76), (0.33, 0.86), (0, 0.77))]; [c.d.polygon(I(s_), fill=f_) for s_, f_ in ((-1, '#f2e6cb'), (1, '#e9dab8'))]; c.d.line((*c.p(0.65, 0.10), *c.p(0.65, 0.79)), fill='#9a8564', width=int(0.02 * q))
    [c.d.line((*c.p(0.65 + s_ * 0.09, z), *c.p(0.65 + s_ * 0.52, z + 0.012)), fill='#a5937a', width=int(0.012 * q)) for s_ in (-1, 1) for z in (0.17, 0.225, 0.28, 0.67, 0.72)]; c.text('KİTAP', w / 2, 0.475, 0.235, '#8a2a22', wide=1.06); case_(b, p, w, h, c.mat(b.name, 0.3), k.woodh, 0.26, 0.03); scroll_arm(b, k, h + 0.24, w, 0.26, 0.3, (0.2, 0.8)); small_lamp(b, k, -0.95, h + 0.40, 1.8)


def sg_bulbs(b, k, ed):
    """String of bulbs along the lane, 6 m, between two iron arms on the walls. Origin: on the wall in the middle, at the height of the arms."""
    out = 1.72
    for x in (-3.0, 3.0):
        b.tube([(x, 0, 0), (x, -out, 0.0), (x, -out - 0.07, 0.05), (x, -out - 0.02, 0.10), (x, -out + 0.04, 0.06)], 0.020, k.iron, 4); b.box(x - 0.05, x + 0.05, -0.025, 0, -0.62, 0.14, k.iron, 'b'); b.tube([(x, -0.02, -0.56), (x, -0.24, -0.52), (x, -0.60, -0.28), (x, -0.98, -0.02)], 0.015, k.iron, 4); b.tube([(x, -out + 0.02, 0), (x, -out + 0.02, -0.06)], 0.010, k.iron, 3)
    bulbs(b, (-3.0, -out + 0.02, -0.05), (3.0, -out + 0.02, -0.05), 13, k, 0.40, 0.45, r=0.036, sockets=True)


def hung(name, seed, f):
    def g():
        b = B(name, seed); k = pk(); f(b, k, S.metal('case_edge', '#34383d', 0.35, 4)); b.extras.update(kind='hanging', hang=True); return b
    return g


SIGNS = {n: hung(n, 501 + i, f) for i, (n, f) in enumerate({'neon_otel': sg_otel, 'neon_tiyatro': sg_tiyatro, 'neon_dans': sg_dans, 'neon_muzik': sg_muzik, 'neon_lokum': sg_lokum, 'neon_kahve': sg_kahve, 'neon_saat': sg_saat, 'neon_cicek': sg_cicek, 'neon_plak': sg_plak, 'sign_terzi': sg_terzi, 'sign_berber': sg_berber, 'sign_firin': sg_firin, 'sign_kitap': sg_kitap, 'bulbs_wall': sg_bulbs}.items())}


def bake_signs(name, draft=False):
    """All signs in one picture, lit by their own lamps and the street below."""
    ms = [f().mesh() for f in SIGNS.values()]; k = 2 if draft else 1; [print(f'  {m.name}: {len(m.tri)} tris', flush=True) for m in ms]
    return bake_many(ms, RoofLook(), 1024 // k, 1024 // k, n_sun=6 if draft else 12, n_sky=8 if draft else 24, cams=np.array([(-14, 2.5, -5), (-8, 3, -4), (-20, 3, -6), (-5, 1.5, -4)], np.float32), eye=np.array([(-9, 2, -4), (-12, 2, -4)]), weight=lambda d: np.array([getattr(m, 'detail', 0.6) for m in d.mats])[d.mat], low=1.0, relief=True, gloss=4 if draft else 10)


# ---------------------------------------------------------------------------------------------------- 4. far away
def far_window(b, w, h, z, m, frame, r=0.0, t=0.22, sill=True):
    """Round-arched window for distant walls, in the plane y = 0 of the current frame, centred at x = 0; w: width, h: height with arch."""
    a = w / 2; P = arch_pts(-a, a, z + h - a, a, 4); b.face([(-a, -0.03, z), (a, -0.03, z)] + [(p[0], -0.03, p[1]) for p in P[::-1]], m, [(0, 0), (1, 0)] + [((p[0] + a) / w, (p[1] - z) / h) for p in P[::-1]], r)
    if frame is None: return
    Q_ = arch_pts(-a - t, a + t, z + h - a, a + t, 4)
    for p, q, c, d in zip(P, P[1:], Q_, Q_[1:]): b.quad((p[0], -0.10, p[1]), (q[0], -0.10, q[1]), (d[0], -0.10, d[1]), (c[0], -0.10, c[1]), frame)
    for x in (-a - t, a): b.quad((x, -0.10, z), (x + t, -0.10, z), (x + t, -0.10, z + h - a), (x, -0.10, z + h - a), frame)
    if sill: b.box(-a - t - 0.1, a + t + 0.1, -0.28, 0, z - 0.25, z, frame, 'blru')


def far_glass(name, lit=0.6, seed=0, power=1.0):
    """Lit or dark window seen from far away: warm glow with bars."""
    cols = np.array([lin(x) for x in ('#ffc679', '#ffd9a0', '#ffb45c', '#ffe6bd')])

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; i = (q.rnd * 9973).astype(int); on = rand(i, seed=seed) < lit; c = cols[(rand(i, seed=seed + 1) * 3.99).astype(int)]; bar = np.minimum(np.abs(u - 0.5) * 2.2, np.abs((v * 3) % 1 - 0.5) * 0.9 + 0.05) < 0.10; g = (0.42 + 0.55 * np.exp(-((u - 0.5) ** 2 + (v - 0.6) ** 2) * 5)) * np.where(bar, 0.35, 1.0); return dict(c=np.repeat(C('#1b2536')[None], q.n, 0), h=np.zeros(q.n, np.float32), paint=0.0, rough=0.2, emit=np.where(on[:, None], sc(c, g * power), 0.006))
    m = S.Mat(name, f, avg='#222c3a', rough=0.2, spec=0.5); m.detail = 1.5; return m


def ring_at(b, x, y, r, a):
    """Frame on a round wall: angle a in degrees, 0 = towards the camera, 90 = right."""
    q = math.radians(a); return b.at(x=x + r * math.sin(q), y=y - r * math.cos(q), rot=a)


def tower_galata():
    """The round stone tower above the quarter, 62 m, floodlit from the square below. Distant model: centre at the origin."""
    b = B('tower_galata', 401); b.lean = lambda z: False; st = S.stone('tw_stone', 'ashlar', ('#b8a583', '#a59170', '#c9b691', '#968262', '#b09c79'), '#94846a', 1.10, 0.52, 0.035, 0.55, 0.10, 401); tr = S.stone('tw_trim', 'smooth', ('#dccfb4', '#e6dac1'), seed=402, dirt=0.4); lead = sheetmetal('tw_lead', '#76858f', 403, uv=lambda q: (np.arctan2(q.y, q.x) * 7.0, q.z), seam=1.35, rust=0.0, patina=0.8, gloss=0.55); gl, gd = far_glass('tw_glass', 0.55, 4, 0.9), far_glass('tw_gallery', 1.0, 5, 1.25); gl.glow = None; k = SK(401); n = 24
    b.lathe([(9.3, -8), (9.0, 0), (8.75, 3.2), (8.95, 3.3), (8.95, 3.9), (8.55, 4.1), (8.30, 17.0), (8.50, 17.1), (8.50, 17.7), (8.25, 17.8), (8.10, 32.8)], st, n); b.lathe([(8.10, 32.8), (8.45, 33.0), (8.45, 33.7), (8.10, 33.9)], tr, n); b.lathe([(8.10, 33.9), (8.10, 40.2)], st, n)
    b.lathe([(8.10, 40.2), (8.35, 40.4), (8.55, 41.1), (9.35, 41.7), (9.45, 42.3), (7.0, 42.32)], tr, n)
    for i in range(20):                                                         # corbels under the gallery
        with ring_at(b, 0, 0, 8.12, i * 18 - 171): b.face([(-0.24, -1.05, 41.62), (0.24, -1.05, 41.62), (0.24, 0, 40.0), (-0.24, 0, 40.0)][::-1], tr, flip=False); b.face([(-0.24, 0, 40.0), (-0.24, -1.05, 41.62), (-0.24, 0, 41.62)], tr); b.face([(0.24, 0, 40.0), (0.24, 0, 41.62), (0.24, -1.05, 41.62)], tr)
    b.lathe([(7.35, 42.3), (7.35, 48.3)], st, n); b.lathe([(7.35, 48.3), (7.75, 48.6), (8.15, 49.2), (8.15, 49.7), (7.6, 49.72)], tr, n)
    for i in range(14):                                                         # big arches of the gallery storey
        with ring_at(b, 0, 0, 7.36, 360 * (i + 0.5) / 14): far_window(b, 1.75, 4.3, 42.6, gd, tr, 0.07 + 0.061 * i, 0.26, False)
    for i in range(24):                                                         # railing: posts and two rails
        with ring_at(b, 0, 0, 9.25, 15 * i): w_ = 9.25 * math.radians(15) / 2; b.box(-0.05, 0.05, -0.05, 0.05, 42.3, 43.45, k.iron, 'btu'); [b.box(-w_, w_, -0.035, 0.035, zz, zz + 0.09, k.iron, 'lrb') for zz in (43.38,)]
    for z, m_, w, h, o in ((8.0, 4, 1.1, 2.6, 45), (13.0, 4, 1.0, 2.2, 0), (20.5, 6, 1.15, 2.6, 30), (25.5, 6, 1.0, 2.2, 0), (29.3, 6, 0.8, 1.6, 30), (35.2, 12, 1.45, 3.6, 15)):
        for i in range(m_):
            r_ = float(np.interp(z + h / 2, [4, 17, 33, 40], [8.55, 8.30, 8.10, 8.10]))
            with ring_at(b, 0, 0, r_ + 0.03, o + 360 * i / m_): far_window(b, w, h, z, gl, tr, float(b.r.random()), 0.24)
    b.lathe([(8.05, 49.7), (7.0, 51.9), (4.6, 56.2), (2.1, 60.2), (0.55, 62.6), (0.0, 62.9)], lead, n); b.lathe([(0.45, 62.4), (0.55, 62.8), (0.18, 63.2), (0.42, 63.9), (0.14, 64.4), (0.26, 64.8), (0.05, 65.2), (0, 67.0)], S.metal('tw_gold', '#c79a45', 0.0, 3, gloss=0.3, bare=True), 8)
    for i in range(8):                                                          # small roof lights in the cone
        with ring_at(b, 0, 0, 6.6, i * 45 + 22.5): b.box(-0.55, 0.55, -0.55, 0.9, 51.6, 52.9, lead, 'bu'); b.quad((-0.40, -0.56, 51.8), (0.40, -0.56, 51.8), (0.40, -0.56, 52.7), (-0.40, -0.56, 52.7), gl, 0.05 + 0.11 * i); b.prism([(-0.70, 52.9), (0.70, 52.9), (0, 53.6)], -0.70, 1.6, lead, caps='near')
    b.wall(-1.6, 1.6, -4, 4.6, -9.55, [(-0.9, 0.9, 0.2, 3.3, 0.9)], tr, 0.4, tr); b.quad((-0.9, -9.15, 0.2), (0.9, -9.15, 0.2), (0.9, -9.15, 3.3), (-0.9, -9.15, 3.3), k.door); b.box(-1.9, 1.9, -9.75, -8.6, 4.6, 5.0, tr, 'b')
    for a, p in ((-125, 520), (-75, 640), (-25, 640), (25, 640), (75, 440)): q = math.radians(a); b.light(27 * math.sin(q), -27 * math.cos(q), 4.0, '#ffd49a', p, 0.8); b.light(19 * math.sin(q + 0.4), -19 * math.cos(q + 0.4), 26.0, '#ffcf98', p * 0.42, 0.8)
    for i in range(10): q = math.radians(36 * i + 18); b.light(9.0 * math.sin(q), -9.0 * math.cos(q), 42.7, '#ffc987', 9.0, 0.3)
    for i in range(8): q = math.radians(45 * i); b.light(10.4 * math.sin(q), -10.4 * math.cos(q), 48.4, '#ffd9ae', 14, 0.5)
    b.extras.update(kind='far'); glows(b, 0, -9, 45, 9.0, '#ffcf94'); return b


def minaret(b, x, y, h, st, tr, lead, gold, r=1.35, n=12):
    b.box(x - 2.0, x + 2.0, y - 2.0, y + 2.0, -6, 9.0, st, 'bu'); b.lathe([(2.35, 9.0), (r, 12.0), (r, h * 0.56)], st, n, x, y); z = h * 0.56
    for zz, rr in ((z, r), (h * 0.76, r * 0.90)): b.lathe([(rr, zz - 1.7), (rr + 0.25, zz - 1.3), (rr + 0.45, zz - 0.8), (rr + 0.95, zz - 0.3), (rr + 1.0, zz), (rr + 1.0, zz + 1.1), (rr + 0.88, zz + 1.1), (rr + 0.88, zz + 0.1), (rr * 0.92, zz + 0.1)], tr, n, x, y)
    b.lathe([(r * 0.92, z), (r * 0.90, h * 0.76)], st, n, x, y); b.lathe([(r * 0.84, h * 0.76), (r * 0.82, h * 0.86), (r * 1.02, h * 0.87)], st, n, x, y); b.lathe([(r * 1.02, h * 0.868), (r * 0.72, h * 0.91), (0.10, h * 0.995), (0.08, h)], lead, n, x, y); b.lathe([(0.10, h - 0.1), (0.22, h + 0.3), (0.06, h + 0.7), (0.15, h + 1.0), (0, h + 1.9)], gold, 6, x, y)
    for zz in (z, h * 0.76): b.light(x - 1.2, y - 3.4, zz - 2.6, '#ffe2b8', 9, 0.3); b.light(x - 2.4, y - 1.6, zz + 1.6, '#ffe2b8', 4, 0.3)


def mosque_far():
    """Generic silhouette with one great dome, half domes and two minarets, softly lit. Only for the far distance."""
    b = B('mosque_far', 402); b.lean = lambda z: False; st = S.stone('mq_stone', 'ashlar', ('#b9b0a0', '#a89f8e', '#c6bdac'), '#9b9382', 1.3, 0.6, 0.04, 0.5, 0.0, 404); tr = S.stone('mq_trim', 'smooth', ('#d9d1c0', '#e4dccb'), seed=405, dirt=0.35); lead = sheetmetal('mq_lead', '#7d8d99', 406, rust=0.0, patina=0.7, gloss=0.55); gold = S.metal('mq_gold', '#c79a45', 0.0, 3, gloss=0.3, bare=True); gl = far_glass('mq_glass', 0.85, 7, 1.0)

    def shell(x, y, z, r, rise, n=22, a0=0, a1=360): b.lathe([(r * math.cos(t), rise * math.sin(t)) for t in np.radians(np.linspace(0, 90, 8))], lead, n, x, y, z, a0, a1)
    b.box(-15, 15, -14, 14, -8, 13.0, st, 'bu'); b.box(-15.3, 15.3, -14.3, 14, 13.0, 13.7, tr, 'b'); b.quad((-15.3, -14.3, 13.71), (15.3, -14.3, 13.71), (15.3, 14, 13.71), (-15.3, 14, 13.71), lead); b.box(-10.6, 10.6, -10.6, 10.6, 13.7, 18.4, st, 'bu'); b.box(-10.9, 10.9, -10.9, 10.9, 18.4, 19.0, tr, 'b'); b.quad((-10.9, -10.9, 19.01), (10.9, -10.9, 19.01), (10.9, 10.9, 19.01), (-10.9, 10.9, 19.01), lead)
    b.lathe([(9.6, 19.0), (9.6, 22.4), (10.0, 22.6), (10.0, 23.1), (9.4, 23.2)], tr, 24); shell(0, 0, 23.1, 9.5, 8.2, 24); b.lathe([(0.35, 31.1), (0.6, 31.7), (0.2, 32.3), (0.45, 33.0), (0.1, 33.6), (0, 35.0)], gold, 8)
    for i in range(20):
        with ring_at(b, 0, 0, 9.66, 18 * i + 9): far_window(b, 1.05, 2.4, 19.6, gl, None, 0.03 + 0.047 * i)
        with ring_at(b, 0, 0, 9.55, 18 * i): b.box(-0.38, 0.38, -0.75, 0, 19.0, 22.3, tr, 'bu')
    for a in (0, 90, 180, 270):                                                 # half domes on the four sides
        with b.at(rot=a): b.lathe([(7.4, 13.7), (7.4, 15.9), (7.7, 16.1), (7.7, 16.5)], tr, 14, 0, -10.6, 0, 180, 360); b.lathe([(7.5 * math.cos(t), 16.4 + 5.0 * math.sin(t)) for t in np.radians(np.linspace(0, 90, 6))], lead, 14, 0, -10.6, 0, 180, 360)
        for i in range(5):
            with b.at(rot=a):
                with b.at(y=-10.6):
                    with ring_at(b, 0, 0, 7.45, -60 + 30 * i): far_window(b, 0.9, 1.5, 14.1, gl, None, 0.13 + 0.17 * i)
    for x in (-12.4, 12.4):
        for y in (-11.6, 11.6): b.lathe([(2.5, 13.7), (2.5, 15.2), (2.7, 15.3), (2.7, 15.6)], tr, 10, x, y); shell(x, y, 15.6, 2.55, 2.0, 12)
        b.lathe([(1.9, 18.4), (1.9, 21.5), (2.1, 21.7)], tr, 8, x * 0.80, -9.9); shell(x * 0.80, -9.9, 21.7, 2.0, 1.9, 10)
    for i in range(7):                                                          # windows and arcade of the front and the left side
        x = -12.6 + 4.2 * i
        for a, y in ((0, -14), (-90, -15)):
            with b.at(rot=a):
                with b.at(x=x * (1 if a == 0 else 0.94), y=y): far_window(b, 1.5, 3.4, 7.8, gl, tr, float(b.r.random()), 0.25); (far_window(b, 2.9, 5.6, -0.4, gl, tr, float(b.r.random()), 0.35, False) if a == 0 else far_window(b, 1.5, 3.0, 2.2, gl, tr, float(b.r.random()), 0.25))
    for x in (-19.5, 19.5): minaret(b, x, 11.0, 50.0, st, tr, lead, gold)
    for x, y, p in ((-22, -36, 330), (0, -38, 330), (22, -36, 330), (-40, -8, 330), (-38, 14, 240)): b.light(x, y, 0.0, '#ffd9a8', p, 1.0)
    for x, y in ((-13, -13), (0, -20), (13, -13), (-19, -2)): b.light(x, y, 15.5, '#ffe3bd', 60, 0.8)
    for a in range(-150, 151, 60): q = math.radians(a); b.light(13.5 * math.sin(q), -13.5 * math.cos(q), 21.0, '#ffe3bd', 40, 0.8)
    b.extras.update(kind='far'); return b


CITY = ('#d8c7a4', '#c9a98a', '#b98f78', '#d9d2c2', '#a9b3ad', '#cbb27e', '#b7a694', '#c48f6b', '#8f9fae', '#d2bfa8')


def cityface(name, seed=0, sx=2.05, sz=3.0, lit=0.42):
    """Whole fronts of distant houses in one material: plaster in the colour of the house (rnd), storeys, window frames, lit and dark rooms, shutters, stains. uv in metres."""
    P = np.array([lin(x) for x in CITY]); L_ = np.array([lin(x) for x in ('#ffc271', '#ffd79c', '#ffb050', '#ffe9c6', '#ffc98a', '#a9c8ff')])

    def f(q):
        h = (q.rnd * 99991).astype(int); wall = P[(rand(h, seed=seed + 1) * len(P) * 0.999).astype(int)]; wx, wz = sx * (0.85 + 0.35 * rand(h, seed=seed + 2)), sz * (0.94 + 0.12 * rand(h, seed=seed + 3)); u, v = q.uv[:, 0], q.uv[:, 1]; i, j = np.floor(u / wx), np.floor(v / wz); a, c = (u / wx - i - 0.5) * wx, (v / wz - j) * wz; r, r2, r3 = rand(i.astype(int), j.astype(int), h, seed=seed + 4), rand(i.astype(int), j.astype(int), h, seed=seed + 5), rand(i.astype(int), j.astype(int), h, seed=seed + 6)
        hw = 0.42 + 0.14 * rand(h, seed=seed + 7); z0, z1 = 0.85, 2.35; n = q.fbm(0.5, 5, 0.62, seed + 8); st = q.fbm((1.6, 1.6, 0.14), 4, 0.6, seed + 9); col = sc(wall, (0.66 + 0.52 * n) * (1 - 0.35 * step(st, 0.52, 0.75))); band = step(np.abs(c - 0.06), 0.13, 0.08); fr = (np.abs(a) < hw + 0.14) & (c > z0 - 0.16) & (c < z1 + 0.16); win = (np.abs(a) < hw) & (c > z0) & (c < z1) & (r2 > 0.06); col = np.where((band > 0.5)[:, None], mix(col, C('#e6dcc6'), 0.45), col); col = np.where((fr & ~win)[:, None], mix(wall, C('#efe6d3'), 0.65), col); sh = (rand(h, seed=seed + 10) > 0.62) & (np.abs(a) > hw + 0.02) & (np.abs(a) < hw + 0.44) & (c > z0) & (c < z1); col = np.where(sh[:, None], C('#33564c') * 0.8, col)
        on = win & (r < lit); w = L_[(r3 * r3 * 5.99).astype(int)]; hh = (c - z0) / (z1 - z0); cur = np.abs(a) > hw * (0.45 + 0.5 * r2); g = np.where(cur, 0.55, 1.0) * (0.45 + 0.6 * np.exp(-((a / hw) ** 2 + ((hh - 0.7) * 1.6) ** 2))) * np.where(np.abs(a) < 0.035, 0.3, 1.0) * np.where(np.abs(hh - 0.62) < 0.02, 0.3, 1.0) * (0.55 + 0.7 * rand((r * 9999).astype(int), seed=seed)); col = np.where(win[:, None], C('#16202f'), col); return dict(c=col, h=np.where(win, -0.05, 0.0).astype(np.float32), paint=0.0, rough=np.where(win, 0.2, 0.9).astype(np.float32), emit=np.where(on[:, None], sc(w, g * 0.95), 0.0))
    m = S.Mat(name, f, avg=P.mean(0) * 0.7, rough=0.9, spec=0.3); m.glow = lin('#ffc27a') * 0.035; return m


def city_far(name, seed, W_=46.0, rows=5, rise=4.4):
    """A slope of old houses, stacked up behind each other, for the background: lit windows, roofs, chimneys, tanks, lamps in the lanes."""
    def build():
        b = B(name, seed); r = b.r; cf = cityface(f'city{seed}', seed); tl = [clay(f'ct{i}', lambda q: (q.u, q.v), 0.32, 0.55, p, seed=i, age=0.8) for i, p in enumerate((('#a85f44', '#97523a', '#b9755a'), ('#8d5a48', '#7f4e3e', '#a56d58')))]; fl = S.concrete('ct_flat', '#77766f', 0, 0, 0.6, 9, tint=0.0); wh = S.plaster('ct_trim', '#cfc4ae', 0.4, 'rubble', 8, tint=False, peel=0.0); ch = S.brick('ct_ch', '#8f5641', '#6f4234', seed=4); gl = shine('ct_lamp', '#ffc67e', 1.8, 0.0)
        for j in range(rows):
            y, z = 7.0 * j, rise * j; x = -W_ / 2 + float(r.uniform(-1.5, 1.0))
            while x < W_ / 2 - 2.0:
                w = float(r.uniform(4.6, 8.4)); n = int(r.integers(2, 5)) + (1 if r.random() < 0.18 else 0); sz = 3.0; h = n * sz + 0.5; y0 = y + float(r.uniform(-1.0, 1.0)); d = 7.0; u = float(r.random()); m = 4.0 * sz; lo = z - 9.0; x1 = x + w
                uv = lambda a, zz: (a, zz - z + 30 * sz)
                b.face([(x, y0, lo), (x1, y0, lo), (x1, y0, z + h), (x, y0, z + h)], cf, [uv(0, lo), uv(w, lo), uv(w, z + h), uv(0, z + h)], u)
                b.face([(x, y0 + d, lo), (x, y0, lo), (x, y0, z + h), (x, y0 + d, z + h)], cf, [uv(20.3, lo), uv(20.3 + d, lo), uv(20.3 + d, z + h), uv(20.3, z + h)], u); b.face([(x1, y0, lo), (x1, y0 + d, lo), (x1, y0 + d, z + h), (x1, y0, z + h)], cf, [uv(40.3, lo), uv(40.3 + d, lo), uv(40.3 + d, z + h), uv(40.3, z + h)], u)
                if r.random() < 0.40 and w > 5.2:                                # bay over the lane
                    a, c = x + w * 0.27, x + w * 0.73; o = 0.9; z0 = z + sz - 0.1; zt = z + h - (0.4 if r.random() < 0.6 else sz); b.face([(a, y0 - o, z0), (c, y0 - o, z0), (c, y0 - o, zt), (a, y0 - o, zt)], cf, [uv(60.2, z0), uv(60.2 + c - a, z0), uv(60.2 + c - a, zt), uv(60.2, zt)], u); b.quad((a, y0, z0), (a, y0 - o, z0), (a, y0 - o, zt), (a, y0, zt), wh); b.quad((c, y0 - o, z0), (c, y0, z0), (c, y0, zt), (c, y0 - o, zt), wh); b.quad((a, y0 - o, zt), (c, y0 - o, zt), (c, y0, zt + 0.35), (a, y0, zt + 0.35), tl[0]); b.quad((a, y0, z0), (c, y0, z0), (c, y0 - o, z0), (a, y0 - o, z0), wh)
                t = r.random(); zt = z + h
                if t < 0.42:                                                     # hipped or gabled tile roof with an eave
                    e, rr = 0.45, float(r.uniform(1.3, 2.1)); m_ = tl[int(r.integers(2))]; xa, xb, ya, yb = x - e, x1 + e, y0 - e, y0 + d + e; ix = 0.0 if r.random() < 0.4 else (w + 2 * e) * 0.30; ym = (ya + yb) / 2
                    b.box(xa, xb, ya, yb, zt - 0.12, zt, wh, 'u'); b.quad((xa, ya, zt), (xb, ya, zt), (xb - ix, ym, zt + rr), (xa + ix, ym, zt + rr), m_); b.face([(xa, yb, zt), (xa, ya, zt), (xa + ix, ym, zt + rr)], m_ if ix else wh, [(0, 0), (8, 0), (4, 3)]); b.face([(xb, ya, zt), (xb, yb, zt), (xb - ix, ym, zt + rr)], m_ if ix else wh, [(0, 0), (8, 0), (4, 3)])
                else:
                    b.box(x - 0.10, x1 + 0.10, y0 - 0.16, y0 + 0.10, zt - 0.30, zt + (0.75 if t < 0.8 else 0.12), wh, 'b'); b.box(x - 0.10, x + 0.12, y0, y0 + d, zt - 0.3, zt + (0.7 if t < 0.8 else 0.1), wh, 'b'); b.quad((x, y0, zt), (x1, y0, zt), (x1, y0 + d, zt), (x, y0 + d, zt), fl)
                    if r.random() < 0.45: a = x + w * 0.55; b.box(a, a + 2.3, y0 + 2.6, y0 + 5.2, zt, zt + 2.3, wh, 'bu'); b.quad((a, y0 + 2.6, zt + 2.3), (a + 2.3, y0 + 2.6, zt + 2.3), (a + 2.3, y0 + 5.2, zt + 2.3), (a, y0 + 5.2, zt + 2.3), fl); b.quad((a + 0.5, y0 + 2.58, zt + 0.1), (a + 1.3, y0 + 2.58, zt + 0.1), (a + 1.3, y0 + 2.58, zt + 1.9), (a + 0.5, y0 + 2.58, zt + 1.9), gl) if r.random() < 0.5 else None
                    if r.random() < 0.35: b.lathe([(0.65, 0.5), (0.65, 1.9), (0, 2.1)], fl, 8, x + w * 0.25, y0 + 3.0, zt); b.box(x + w * 0.25 - 0.4, x + w * 0.25 + 0.4, y0 + 2.6, y0 + 3.4, zt, zt + 0.5, fl, 'bu')
                for _ in range(int(r.integers(1, 3))): a, c = x + w * r.uniform(0.15, 0.8), y0 + d * r.uniform(0.45, 0.8); b.box(a, a + 0.75, c, c + 0.6, zt - 0.1, zt + float(r.uniform(1.6, 2.9)), ch, 'b')
                if r.random() < 0.55: a = x + w * r.uniform(0.3, 0.8); b.box(a, a + 0.05, y0 + 3.0, y0 + 3.05, zt, zt + 3.2, fl, 'bu'); [b.box(a - 0.5, a + 0.55, y0 + 3.0, y0 + 3.05, zt + v, zt + v + 0.05, fl) for v in (2.5, 2.8, 3.1)]
                if r.random() < 0.6: a, c, zl = x1 - 0.2, y0 - 1.4, z + 1.2 + rise * 0.0; b.lathe([(0, -0.18), (0.16, 0), (0, 0.18)], gl, 5, a, c, zl + 2.2); b.light(a, c - 0.1, zl + 2.1, '#ffbe78', 11, 0.15); glows(b, a, c, zl + 2.2, 0.8, '#ffc583')
                x = x1 + (0.0 if r.random() < 0.72 else float(r.uniform(0.8, 1.9)))
        lf = leafmass('ct_tree', '#26402f', '#4f6f42', 0.55, seed=5)
        for i in range(20): j = int(r.integers(1, rows)); q = float(r.uniform(1.5, 2.6)); tall = r.random() < 0.45; b.blob(float(r.uniform(-W_ / 2, W_ / 2)), 7.0 * j - 2.4, rise * j + (4.2 if tall else 1.8), q * (0.55 if tall else 1.0), q * 0.6, q * (2.6 if tall else 1.05), lf, int(r.integers(999)), 0.45, 8, 6)
        b.extras.update(kind='far'); return b
    return build


FAR = {'tower_galata': (tower_galata, 1024, 2048), 'mosque_far': (mosque_far, 1024, 1024), 'city_far_a': (city_far('city_far_a', 411), 2048, 1024), 'city_far_b': (city_far('city_far_b', 427, 38.0, 6, 3.7), 2048, 1024)}


def bake_far(name, draft=False):
    """Distant models are seen from the front and from the left, 60 to 400 m away."""
    f, W, HH = FAR[name]; b = f(); m = b.mesh(); k = 2 if draft else 1; look = Look('istanbul'); look.lamps = None; look.wall = look.hor * look.power * 0.6; zc = float(m.V[:, 2].max()); cams = np.array([(x, y, z) for x, y in ((-260, -60), (-170, -90), (-90, -130), (0, -150), (80, -130)) for z in (4.0, zc * 0.5, zc * 1.05)], np.float32)
    return bake(m, look, W // k, HH // k, n_sun=6 if draft else 12, n_sky=8 if draft else 24, cams=cams, eye=np.array([(-110, -120, 20), (-10, -140, 20)]), low=1.0, near=1.5, relief=True, gloss=4 if draft else 10)


# ---------------------------------------------------------------------------------------------------- baking
def roof_weight(d):
    """Detail: full for the roof and the top storey, less towards the street, little on right walls (the camera hardly sees them)."""
    c = d.V[d.tri].mean(1); k = np.interp(-c[:, 2], [0, 3.6, 3.8, 6.8, 7.0, 9.8, 10.0, 13], [1.0, 1.0, 0.72, 0.62, 0.46, 0.40, 0.28, 0.22]); k = np.where((d.fn[:, 2] > 0.75) & (np.bincount(d.poly, d.area)[d.poly] > 0.3) & (c[:, 2] > -1), k * 1.30, k); k = np.where((d.fn[:, 0] > 0.8) & (np.bincount(d.poly, d.area)[d.poly] > 0.8), k * 0.5, k); return k * np.array([getattr(m, 'detail', 1.0) for m in d.mats])[d.mat]


def lane(m, y1=4.0):
    """Free lane of a roof: from the front kerb (-1.3) to the first thing that stands higher than 0.15 m over the riding surface."""
    top = m.extras['top']; sc = scene_of(m); xs = np.arange(top[0][0] + 0.3, top[-1][0] - 0.3, 0.05); zs = np.interp(xs, [p[0] for p in top], [p[1] for p in top])
    for y in np.arange(0.0, y1, 0.05):
        p, t = sc.hit(np.column_stack([xs, np.full(len(xs), y), zs + 0.15]).astype(np.float32), np.broadcast_to(np.array((0, 0, 1), np.float32), (len(xs), 3)))
        if ((p >= 0) & (t < 1.9)).any(): return [-1.3, round(float(y) - 0.05, 2)]
    return [-1.3, y1]


def rider_eyes(m):
    """The upright camera follows the rider over the roof itself: it sees the inner sides of kerbs and things from above, which no eye in the street sees."""
    x1 = float(m.V[:, 0].max()); return np.array([(x, y, z) for x in (-14, -8, -3.5, 1.0, x1 * 0.55) for y in (-0.8, 2.2) for z in (2.2, 3.8, 6.0)], np.float32)


BK.GHOST['galata_g'] = lambda c: (c[:, 0] > 2.05) & (c[:, 0] < 6.95) & (c[:, 1] < -0.24) & (c[:, 1] > -0.60) & (c[:, 2] > 4.86) & (c[:, 2] < 6.30)          # the neon name of the cinema and its two rails
WIDE = (0.55, 12)                                                           # street lamps for houses: a metre wide, twelve rays (soft edges beside bays and quoins)
HP.KIND['ivy'] = HP.SMALL                                                   # ivy with small leaves: the rider passes these walls at arm's length
H.BAYTOP = lambda b, lo, hi, k: seamed(b, lo, hi)                              # bays under the night sky: dark seamed zinc


def bake_roof(name, look=None, draft=False):
    f, W, HH = ROOFS[name]; look = look or RoofLook(); KP.light(look); KP.air(0.25); m = BB.leafy((HP.planted(f, sys.modules[__name__], KB, H) if name in HP.NEW else f)()).mesh(); m.extras['free'] = lane(m); own = KP.leafy(m); m = KP.closed(m) if own else m; cx = float(m.V[:, 0].max()) / 2; k = 2 if draft else 1
    with KP.no_backs() if own else contextlib.nullcontext(): return bake(m, look, W // k, HH // k, n_sun=6 if draft else 12, n_sky=8 if draft else 24, cams=np.concatenate([eyes(m, low=-1.5, high=12), rider_eyes(m)]), eye=np.array([(cx - 4, -13.5, 3), (cx + 2, -13.5, 3)]), weight=roof_weight, low=1.0, relief=True, gloss=4 if draft else 10)


def house_weight(d):
    """Detail: windows, carving and signs before side walls; the left wall is seen more often than the right one."""
    big = np.bincount(d.poly, d.area)[d.poly] > 0.8; k = np.ones(len(d.tri)); k = np.where((d.fn[:, 0] > 0.8) & big, 0.45, k); k = np.where((d.fn[:, 0] < -0.8) & big, 0.95, k); k = np.where((d.fn[:, 2] > 0.6) & big, 0.45, k); z = d.V[d.tri][:, :, 2].mean(1); k = np.where(z < -0.1, k * 0.35, k); return k * np.array([getattr(m, 'detail', 1.0) for m in d.mats])[d.mat]


def bake_house(name, look=None, draft=False):
    # CALM: plaster under lamps, with stains in the tone of the wall and no small holes with red bricks (set here and not above: day kits import this file)
    f, W, HH = HOUSES[name]; look = look or Look('istanbul'); look.wide = (WIDE[0], 4) if draft else WIDE; S.CALM = True; KP.light(look); KP.air(0.25); m = BB.leafy((HP.planted(f, sys.modules[__name__], KB, H) if name in HP.NEW else f)()).mesh(); m.extras['hooks'] = HOOKS.get(name, []); cx = float(m.V[:, 0].max()) / 2; k = 2 if draft else 1
    return HP.baked(bake, m, look, W // k, HH // k, n_sun=6 if draft else 12, n_sky=8 if draft else 24, cams=eyes(m, low=1.2, high=20), eye=np.array([(cx - 4, -15, 6), (cx + 2, -15, 9)]), weight=house_weight, low=1.0, relief=True, gloss=4 if draft else 10)


# ---------------------------------------------------------------------------------------------------- command line
CACHE = os.path.join(os.environ.get('TMPDIR', '/tmp'), 'kit_galata')
OUT = os.path.join(ROOT, 'assets', 'models', 'kit_galata.glb')


class Baked: pass


def store(d, folder):
    """Keeps what a file or a picture needs of a baked model (materials are left out)."""
    o = Baked(); [setattr(o, k, getattr(d, k)) for k in ('V', 'tri', 'at', 'rgba', 'cut', 'uvt', 'name', 'extras', 'dens', 'anim', 'box', 'atlas') if hasattr(d, k)]; pickle.dump({**o.__dict__}, open(os.path.join(folder, d.name + '.pkl'), 'wb')); return o


def stored(name, folder):
    p = os.path.join(folder, name + '.pkl')
    if not os.path.exists(p): return None
    o = Baked(); o.__dict__.update(pickle.load(open(p, 'rb'))); return o


def every():
    return [*ROOFS, *HOUSES, *[n for s in SHARED.values() for n in s[0]], *SIGNS, *FAR, 'side_roof_12', 'side_roof_9']


def main():
    a = argparse.ArgumentParser(); a.add_argument('names', nargs='*'); a.add_argument('--draft', action='store_true'); a.add_argument('--cache', default=CACHE); a.add_argument('--out', default=OUT); a.add_argument('--quality', type=int, default=80); a.add_argument('--pack', action='store_true', help='only write the file from what is baked already'); q = a.parse_args(); os.makedirs(q.cache, exist_ok=True)
    KP.light(RoofLook())
    for n in ([] if q.pack else q.names or [*ROOFS, *HOUSES, *SHARED, 'signs', *FAR, 'side_roofs']):
        t = time.time(); r = bake_roof(n, None, q.draft) if n in ROOFS else bake_house(n, None, q.draft) if n in HOUSES else bake_shared(n, q.draft) if n in SHARED or n in SPARE else bake_signs(n, q.draft) if n == 'signs' else __import__('kit_side_roofs').bake_pair('galata', RoofLook(), q.draft) if n == 'side_roofs' else bake_far(n, q.draft)
        [store(d, q.cache) for d in (r if isinstance(r, list) else [r])]; print(n, 'done', round(time.time() - t, 1), 's', flush=True)
    ms = [m for m in (stored(n, q.cache) for n in every()) if m is not None]; save_kit(q.out, ms, q.quality); print('pixels %.1f million' % (sum({getattr(m, 'atlas', m.name): m.rgba.shape[0] * m.rgba.shape[1] for m in ms}.values()) / 1e6), flush=True)


if __name__ == '__main__': main()
