"""Houses, shops and walls of Balat and Fener (Istanbul): narrow, colourful, crooked, with bays over the street. Light of the level 'balat'.

    python tools/bake/kit_balat.py [names …] [--draft] [--sheet folder] [--cache folder] [--pack] [--out file.glb]
Without names everything is baked. Every house stands with its left front corner at the origin, front towards the camera; walls go 4 m below
street level, steps and platforms 2.5 m, so that they can stand on a slope. Models in one entry of SETS share a picture. --cache keeps each
finished bake as a file, --pack writes the GLB from the cached bakes (so that the kit can be baked bit by bit).

First the materials of the kit, then its parts (mouldings, bays, doors, roofs, plants, shop goods), then the buildings and the walls.
"""
import argparse, copy, math, os, pickle, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake import ROOT, Look, bake, bake_many, lin, save_kit, show  # noqa: E402
from shape import B as Solid, arch_pts  # noqa: E402
from noise import cells, courses, fbm, rand, step  # noqa: E402
from surf import C, Mat, Q, mix, sample, sat, sc  # noqa: E402
from lettering import art, canvas, write  # noqa: E402
import houses as H  # noqa: E402
import surf as S  # noqa: E402
import tileroof as TR  # noqa: E402
import backs as BB  # noqa: E402
import house_plants as HP  # noqa: E402
from backs import both, own  # noqa: E402

DEEP = 7.0                                                             # depth of the houses
BASE = -4.0


# ==================================================================================================== materials
def xy(*a): return np.column_stack(a).astype(np.float32)
def wide(m, w):
    """Gives a material more (w > 1) or less room in the picture."""
    m.w = w; return m


def as_(m, name, **kw):
    """Copy of a material under another name, with changed properties."""
    n = copy.copy(m); n.name = name
    for a, v in kw.items(): setattr(n, a, v)
    return n


def render(name, color='#efeae0', age=0.45, seed=0, tint=1.0, under='brick', ground=1.0, peel=1.0, coat='#b8ac99', z0=0.0):
    """Lime render that was painted many times: bleached clouds, retouched patches, drips below ledges, flaking paint, and where the damp
    has won the grey undercoat and the bricks."""
    A, G = C(color), C(coat)

    def f(q):
        s = seed * 13 + 1; big = q.fbm(0.40, 4, 0.6, s); mid = q.fbm(2.2, 4, 0.6, s + 1); fine = q.fbm(26, 3, 0.6, s + 2); wall = 1 - np.abs(q.NG[:, 2]); c = mix(sat(A, 0.92, 0.89), sat(A, 1.03, 1.03), step(big, 0.28, 0.72)); c = sc(c, 0.93 + 0.14 * mid)
        _, e, r, _ = cells(xy(q.u * 0.8 + (mid - .5) * .5, q.v + (mid - .5) * .4), 1.5, 0.95, s + 8); c = sc(c, 1 + step(e, 0.0, 0.03) * (r > 0.70) * ((r * 13 % 1) - 0.62) * 0.17)                      # retouched patches
        c, dirt = S.weather(q, c, age, ground, s); st = q.fbm((15, 15, 0.30), 3, 0.6, s + 31); drip = step(st, 0.54, 0.76) * np.exp(-np.minimum(q.up, 9) / 0.8) * wall; c = mix(c, c * C('#86775f'), drip * (0.18 + 0.55 * age))
        w = np.stack([q.fbm(1.7, 4, 0.6, s + k) for k in (3, 4, 5)], 1) - 0.5; _, ed, _, _ = cells(q.P + w * 0.9, 1.25, 0.9, s + 6); crack = step(ed, 0.007, 0.0015) * step(big, 0.50, 0.60); c = mix(c, C('#4f453b'), crack * (0.65 * age + 0.05))
        damp = step(q.z - z0 + (mid - .5) * 0.8, 1.5, 0.0) * 0.085; pn = q.fbm(0.62, 7, 0.62, s + 7) + damp + q.ao * 0.05 + q.edge * 0.05 + 0.02 * np.exp(-np.minimum(q.up, 9) / 0.4); t0 = 0.815 - 0.20 * age * peel; bare = step(pn, t0, t0 + 0.008); hole = step(pn, t0 + 0.050, t0 + 0.058); lip = step(pn, t0 - 0.02, t0) * (1 - bare)
        g = sc(G, (0.72 + 0.5 * mid) * (0.86 + 0.28 * fine)); g, _d = S.weather(q, g, age * 0.8, ground, s); c = mix(sc(c, 1 + 0.05 * lip), g, bare); h = fine * 0.0009 + mid * 0.006 - bare * 0.003
        if hole.any(): uc, uh, _ = S._brick(q, seed=s, a='#a06a54', b='#805343') if under == 'brick' else S._rubble(q, seed=s); uc, _d = S.weather(q, uc, age * 0.7, ground, s); c = mix(c, sc(uc, 1 - 0.35 * step(pn, t0 + 0.075, t0 + 0.055)), hole); h = np.where(hole > 0.5, uh - 0.018, h)
        return dict(c=c, h=h, paint=tint * (1 - bare) * (1 - 0.55 * dirt), rough=0.88)
    return Mat(name, f, avg=A * 0.88, rough=0.88, spec=0.22)


def paint(name, color='#f3eee2', along='u', age=0.35, seed=0, bare='#86745f', tint=0.0, gloss=0.5, board=0.0):
    """Painted timber after many winters: bleached, dirty in the corners, long flakes along the grain near edges and feet, grey wood below."""
    A, W = C(color), C(bare)

    def f(q):
        s = seed * 19 + 2; a, w = (q.u, q.v) if along == 'u' else (q.v, q.u); off = q.rnd * 41; gr = fbm(xy(a * 1.5, w * 24, off), 1, 4, 0.6, s); big = q.fbm(0.7, 3, 0.6, s + 5); mid = q.fbm(3.0, 4, 0.6, s + 6); c = sc(A, (0.92 + 0.13 * big + 0.05 * (gr - 0.5)) * (0.955 + 0.07 * q.rnd)); h = gr * 0.0006
        if board: x = w / board; j = np.floor(x); fr = x - j; e = step(np.minimum(fr, 1 - fr) * board, 0.001, 0.007); c = sc(c, (0.95 + 0.10 * rand(j, (q.rnd * 97).astype(int), seed=s)) * (0.5 + 0.5 * e)); h = h + e * 0.005
        t = 0.60 * gr + 0.40 * mid + q.edge * (0.05 + 0.20 * age); t0 = 0.86 - 0.21 * age; k = step(t, t0, t0 + 0.02); halo = step(t, t0 - 0.06, t0); c, dd = S.weather(q, c, age * 0.9, 0.4, s); c = mix(c, c * 0.88, halo); c = mix(c, sc(mix(W * 0.62, W * 1.2, gr), 0.85 + 0.3 * mid), k); return dict(c=c, h=h - k * 0.0012, paint=tint * (1 - k) * (1 - 0.5 * dd), rough=mix(np.full(q.n, gloss, np.float32), 0.85, k))
    return Mat(name, f, avg=A * 0.88, rough=gloss, spec=0.4)


def siding(name, color='#efeae0', board=0.17, age=0.45, seed=0, tint=1.0, natural=False, bare='#8b7a68', light='#a08d78'):
    """Overlapping weather boards with butt joints. natural: never painted, dark brown under the eaves, silver grey where rain and sun reach."""
    A, W, L_ = C(color), C(bare), C(light)

    def f(q):
        s = seed * 23 + 3; v = q.v / board; k = np.floor(v); fr = v - k; ln = 2.4 + 1.8 * rand(k, seed=s); x = q.u / ln + rand(k, seed=s + 1) * 7; j = np.floor(x); d = np.minimum(x - j, j + 1 - x) * ln; r = rand(k, j, seed=s + 2); r2 = rand(k, j, seed=s + 3); gr = fbm(xy(q.u * 1.3, q.v * 30, r * 50), 1, 4, 0.62, s + 4); fi = fbm(xy(q.u * 7, q.v * 170, r * 50), 1, 2, 0.5, s + 5); big = q.fbm(0.6, 4, 0.6, s + 6); mid = q.fbm(2.8, 4, 0.6, s + 7); lap = step(fr, 1.0, 0.80); seam = step(d, 0.001, 0.007)
        if natural:
            old = step(big * 0.8 + (mid - .5) * .35 + np.clip(q.up, 0, 2.5) * 0.09 + (r2 - .5) * 0.22, 0.25, 0.95); c = mix(sc(mix(A * 0.55, A * 1.25, gr), 0.75 + 0.5 * r), sc(mix(L_ * 0.60, L_ * 1.12, gr), 0.80 + 0.4 * r), old * (0.55 + 0.4 * r2)); c = np.where((r2 > 0.965)[:, None], sc(C('#b08d62'), 0.7 + 0.5 * gr), c); c = sc(c, 0.86 + 0.28 * fi); chip = np.zeros(q.n, np.float32)
        else:
            c = sc(A, (0.90 + 0.15 * big) * (0.93 + 0.11 * r) * (0.97 + 0.06 * fi)); t = 0.55 * gr + 0.45 * mid + step(fr, 0.10, 0.0) * 0.05 + step(d, 0.05, 0.0) * 0.08 + q.edge * 0.12 + step(q.z, 1.2, 0.0) * 0.04; t0 = 0.835 - 0.21 * age; chip = step(t, t0, t0 + 0.02); c = mix(c, c * 0.9, step(t, t0 - 0.05, t0)); c = mix(c, sc(mix(W * 0.6, W * 1.2, gr), 0.8 + 0.4 * r), chip)
        c = sc(c, (0.42 + 0.58 * lap) * (0.35 + 0.65 * seam)); c, dd = S.weather(q, c, age, 0.8, s); h = (1 - fr) * 0.016 + (r - .5) * 0.004 - (1 - seam) * 0.004 + fi * 0.0006 + gr * 0.0008; return dict(c=c, h=h, paint=tint * (1 - chip) * (1 - 0.5 * dd), rough=0.72)
    return Mat(name, f, avg=(A * 0.75 + L_ * 0.15) if natural else A * 0.85, rough=0.72, spec=0.25)


def banded(name, seed=0, stone_=('#b9ad97', '#a89b85', '#c9bea8', '#998d79'), a='#a06a52', b_='#7f5142', mortar='#c6b7a1', hs=0.25, hb=0.075, nb=3, dirt=0.5):
    """Old Ottoman bond: one course of cut stone, three courses of thin bricks, thick lime joints."""
    pal = np.array([lin(x) for x in stone_]); per = hs + nb * hb

    def f(q):
        s = seed * 31 + 9; n = q.fbm(7, 4, 0.62, s); fi = q.fbm(40, 3, 0.6, s + 1); big = q.fbm(0.45, 4, 0.6, s + 2); wob = (q.fbm(1.6, 3, 0.6, s + 3) - 0.5) * 0.045; v = q.v + wob; k = np.floor(v / per); fv = v - k * per; isst = fv < hs
        d1, r1, _, _ = courses(q.u + wob, k * hs + np.minimum(fv, hs * .999), 0.46, hs, 0.016, 0.5, None, s); d2, r2, _, _ = courses(q.u + wob, k * nb * hb + np.clip(fv - hs, 0, nb * hb * .999), 0.27, hb, 0.022, 0.25, 0.5, s + 4); d = np.where(isst, d1, d2); m = step(d + (n - .5) * 0.006, -0.002, 0.004)
        cs = sc(pal[(r1 * len(pal) * .999).astype(int)], (0.78 + 0.44 * n) * (0.88 + 0.24 * rand((r1 * 9999).astype(int), seed=s))); cb = sc(mix(C(a), C(b_), np.clip(r2 * 1.1 - 0.05 + (n - .5) * 0.8, 0, 1)), 0.72 + 0.5 * n); cb = np.where((r2 > 0.93)[:, None], cb * 0.6, cb); c = np.where(isst[:, None], cs, cb); c = mix(sc(C(mortar), (0.62 + 0.55 * n) * (0.9 + 0.2 * fi)), c, m); c = sc(c, 0.84 + 0.30 * step(big, 0.25, 0.75)); c, dd = S.weather(q, c, dirt, 0.7, s, '#6d5f4e', '#83776a', '#75695a')
        pl = step(q.fbm(0.8, 6, 0.62, s + 6), 0.71, 0.72); c = mix(c, sc(C('#cdbfa8'), 0.7 + 0.5 * n), pl * 0.85); h = m * np.where(isst, 0.018, 0.012) + n * 0.006 + fi * 0.0015; return dict(c=c, h=np.where(pl > .5, 0.02 + n * 0.004, h), paint=0.0, rough=0.9)
    return Mat(name, f, avg=(pal.mean(0) + C(a)) * 0.42, rough=0.9, spec=0.22)


def oldbrick(name, a='#a26c55', b_='#7e5345', mortar='#bdaf9b', w=0.25, h=0.075, seed=0, lime=0.35, soot=0.4):
    """Brickwork that lost its render: lime left in the joints and as clouds, soot, single bricks eaten away."""
    def f(q):
        s = seed * 41 + 7; n = q.fbm(8, 4, 0.62, s); fi = q.fbm(42, 3, 0.6, s + 1); big = q.fbm(0.45, 4, 0.6, s + 2); wob = (q.fbm(1.8, 3, 0.6, s + 3) - .5) * 0.03; d, r, _, row = courses(q.u + wob, q.v + wob, w, h, 0.016, 0.15, 0.5, s); m = step(d + (n - .5) * 0.005, -0.002, 0.004); r2 = rand((r * 99991).astype(int), seed=s); c = sc(mix(C(a), C(b_), np.clip(r + (n - .5), 0, 1)), 0.74 + 0.5 * n); c = np.where((r2 > 0.9)[:, None], c * 0.55, np.where((r2 < 0.08)[:, None], sc(C('#b58d72'), 0.8 + 0.4 * n), c)); c = mix(sc(C(mortar), 0.62 + 0.6 * n), c, m); gone = (r2 > 0.60) & (r2 < 0.60 + 0.05 * step(big, 0.4, 0.6)); c = np.where((gone & (m > .5))[:, None], c * 0.5, c)
        li = step(q.fbm(1.3, 6, 0.64, s + 4), 0.68 - 0.18 * lime, 0.80 - 0.16 * lime); c = mix(c, sc(C('#c9bda8'), 0.75 + 0.45 * n), li * (0.45 + 0.4 * (1 - m)) * (0.5 + 0.5 * fi)); c = sc(c, 1 - soot * 0.35 * step(big, 0.5, 0.8)); c, dd = S.weather(q, c, 0.5, 0.8, s); return dict(c=c, h=m * 0.012 * np.where(gone, -1.2, 1) + n * 0.005 + fi * 0.0015, paint=0.0, rough=0.92)
    return Mat(name, f, avg=C(a) * 0.8, rough=0.92, spec=0.2)


def clay(name, a='#a06c56', b_='#7a5143', vary=0.45):
    """Single bricks and tiles built as geometry: every face its own tone."""
    A, B2 = C(a), C(b_)

    def f(q): n = q.fbm(12, 3, 0.6, 5); c = sc(mix(A, B2, q.rnd), (1 - vary / 2 + vary * rand((q.rnd * 9973).astype(int))) * (0.78 + 0.44 * n)); c, _ = S.weather(q, c, 0.4, 0.5, 3); return dict(c=mix(c, c * 1.35, q.edge * 0.5), h=n * 0.003, paint=0.0, rough=0.9)
    return Mat(name, f, avg=(A + B2) * 0.45, rough=0.9, spec=0.2)


def plate(name, color='#66463a', rust=0.6, seed=0, gloss=0.6):
    """Heavy iron (shutters, doors): old paint, rust from the edges and in runs."""
    A = C(color)

    def f(q): s = seed * 43 + 1; n = q.fbm(4, 5, 0.65, s); fi = q.fbm(50, 2, 0.5, s + 1); st = q.fbm((8, 8, 0.4), 4, 0.6, s + 2); lo = q.fbm(1.1, 3, 0.6, s + 3); t = n * 0.35 + st * 0.35 + lo * 0.30 + q.edge * 0.12 + q.ao * 0.08; t0 = 0.76 - 0.36 * rust; k = step(t, t0, t0 + 0.16); rc = mix(C('#4a2c1f'), C('#8a5a3c'), step(fi * .4 + n * .6, 0.25, 0.75)); c = mix(sc(A, 0.80 + 0.4 * n), rc, k * 0.8); c, dd = S.weather(q, c, 0.4, 0.4, s); return dict(c=c, h=k * 0.001 + fi * 0.0008, paint=0.0, rough=mix(np.full(q.n, gloss, np.float32), 0.95, k))
    return Mat(name, f, avg=A * 0.85, rough=gloss, spec=0.45)


def on(base, name, im, frame, age=0.35, cover=0.94, lod=2.0, seed=0, relief=0.55):
    """A picture painted on another material. frame(P) → u, v (0 … 1, v upwards). The relief and joints of the wall stay visible."""
    def f(q):
        r = dict(base.f(q)); u, v = frame(q.P); t = sample(im, np.clip(u, 0, 1), np.clip(v, 0, 1), False, lod); inside = (u > 0) & (u < 1) & (v > 0) & (v < 1); n = q.fbm(5, 5, 0.65, seed + 3); fi = q.fbm(30, 3, 0.6, seed + 4); w = step(n * 0.75 + fi * 0.25 + q.edge * 0.1, 0.88 - 0.32 * age, 0.98 - 0.32 * age); a = t[:, 3] * inside * cover * (1 - w); L = (r['c'] * np.array((.21, .72, .07), np.float32)).sum(1); rel = np.clip(L / (float((base.avg * np.array((.21, .72, .07), np.float32)).sum()) + 1e-3), 0.35, 1.5); c = sc(t[:, :3], (1 - relief + relief * rel) * (0.88 + 0.24 * n)); r['c'] = mix(r['c'], c, a); r['paint'] = np.asarray(r.get('paint', 0.0), np.float32) * (1 - a); return r
    return as_(base, name, f=f)


def rollup(name, color='#8f9a9c', im=None, frame=None, seed=0, rust=0.35, slat=0.085, age=0.3):
    """Roller shutter: rounded steel slats, dents, rust at the bottom, graffiti on top."""
    A = C(color)

    def f(q):
        s = seed * 47 + 5; v = q.v / slat; fr = v - np.floor(v); n = q.fbm(4, 5, 0.65, s); fi = q.fbm(60, 2, 0.5, s + 1); big = q.fbm(1.1, 3, 0.6, s + 2); r = np.sin(math.pi * fr) ** 0.6; c = sc(A, 0.85 + 0.25 * big + 0.08 * (fi - .5)); c, dd = S.weather(q, c, 0.5, 0.5, s); al = 0.0
        if im is not None: u, w = frame(q.P); t = sample(im, np.clip(u, 0, 1), np.clip(w, 0, 1), False, 2.0); al = t[:, 3] * ((u > 0) & (u < 1) & (w > 0) & (w < 1)) * (1 - step(n + (fi - .5) * .4, 0.88 - 0.3 * age, 0.98 - 0.3 * age)); c = mix(c, sc(t[:, :3], 0.9 + 0.2 * n), al)
        t = n + q.edge * 0.1 + step(q.z, 0.5, 0.0) * 0.16 + step(fr, 0.12, 0.0) * 0.05; t0 = 0.92 - 0.32 * rust; k = step(t, t0, t0 + 0.06); c = mix(c, mix(C('#5a2c16'), C('#a5592a'), fi) * 0.9, k * 0.9); c = sc(c, 0.55 + 0.45 * step(r, 0.0, 0.7)); return dict(c=c, h=r * 0.012 + big * 0.012, paint=0.0, rough=mix(np.full(q.n, 0.5, np.float32), 0.9, k))
    return Mat(name, f, avg=A * 0.85, rough=0.5, spec=0.45)


def heap(name, a='#e08a2c', b_='#c9601c', size=0.085, seed=0, leaf=None, gap=0.30):
    """Fruit and vegetables lying close together."""
    A, B2 = C(a), C(b_)

    def f(q):
        f1, e, r, _ = cells(q.P, size, 0.45, seed); d = f1 / (size * 0.62); dome = np.sqrt(np.clip(1 - d * d, 0, 1)); n = q.fbm(20, 3, 0.6, seed); c = sc(mix(A, B2, np.clip(r + (n - .5) * .6, 0, 1)), (gap + (1 - gap) * dome) * (0.9 + 0.25 * step(dome, 0.8, 1.0)))
        if leaf: c = np.where((r > 0.86)[:, None], sc(C(leaf), 0.4 + 0.7 * dome), c)
        return dict(c=c, h=dome * size * 0.35, paint=0.0, rough=0.5)
    return wide(Mat(name, f, avg=(A + B2) * 0.4, rough=0.5, spec=0.35), 1.5)


def hedge(name, a='#466f30', b_='#83a548', seed=0, size=0.10, flowers=None, share=0.0, dead=0.03):
    """Dense foliage as a surface: overlapping leaves with dark gaps (put loose leaves on top for the outline)."""
    A, B2 = C(a), C(b_); F = None if not flowers else np.array([lin(x) for x in ([flowers] if isinstance(flowers, str) else flowers)])

    def f(q):
        w = np.stack([q.fbm(9, 2, 0.5, seed + 1), q.fbm(9, 2, 0.5, seed + 2), q.fbm(9, 2, 0.5, seed + 3)], 1) - .5; f1, e, r, _ = cells(q.P * np.array([1, 1, 0.8], np.float32) + w * size * 0.5, size, 0.95, seed); r2 = rand((r * 65535).astype(int), seed=seed + 4); k = np.clip(1 - f1 / (size * 0.75), 0, 1); big = q.fbm(1.3, 3, 0.6, seed + 5); c = mix(A * 0.55, B2, np.clip(r * 0.75 + (big - .5) * 0.9 + k * 0.25 - 0.05, 0, 1)); c = np.where((r2 < dead)[:, None], C('#8a7340'), c)
        if F is not None: fl = r2 > 1 - share * (0.5 + step(big, 0.4, 0.6)); c = np.where(fl[:, None], F[(r * len(F) * .999).astype(int)], c)
        c = sc(c, 0.30 + 0.85 * step(e, 0.0, size * 0.16) * (0.55 + 0.45 * k)); return dict(c=c, h=k * size * 0.45, paint=0.0, rough=0.62)
    return Mat(name, f, avg=(A + B2) * 0.35, rough=0.62, spec=0.25, soft=0.0)


def fur(name, a='#c98240', b_='#8f5222', white='#f0e7da', bib=0.0):
    """Cat fur: tabby stripes; bib: how far up the white goes."""
    A, B2 = C(a), C(b_)

    def f(q): n = q.fbm(9, 3, 0.6, 2); st = np.sin((q.x + q.y * 0.4 + q.z * 0.5 + (n - .5) * 0.16) * 120) * 0.5 + 0.5; c = mix(A, B2, step(st, 0.35, 0.95) * 0.55); c = sc(c, 0.85 + 0.3 * n); return dict(c=c, h=n * 0.002, paint=0.0, rough=0.9)
    return wide(Mat(name, f, avg=A * 0.8, rough=0.9, spec=0.1), 1.3)


def tile_floor(name, a='#e3dccb', b_='#4f6a74', size=0.2, seed=0):
    """Cement tiles in a chequerboard."""
    A, B2 = C(a), C(b_)

    def f(q): x, y = q.u / size, q.v / size; k = (np.floor(x) + np.floor(y)) % 2; e = step(np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)) * size, 0.001, 0.005); n = q.fbm(4, 4, 0.6, seed); c = sc(mix(A, B2, k), (0.8 + 0.35 * n) * (0.6 + 0.4 * e)); return dict(c=c, h=e * 0.002, paint=0.0, rough=0.5)
    return Mat(name, f, avg=(A + B2) * 0.45, rough=0.5, spec=0.35)


def glazing(name, seed=0, lit=0.0):
    """Old window glass: the dark room, curtains in folds, and in the upper part the sky and the gables of the other side of the street, painted in (a mirrored sky made every pane one pale grey).
    uv 0..1 per window, rnd one number per window. lit: share of windows with the light on."""
    CU = np.array([C(x) for x in ('#f3eee2', '#ebe3cf', '#e3e9ec', '#ecd9c6', '#d9b59c', '#f3eee2')])

    def f(q):
        u, v = np.clip(q.uv[:, 0], 0, 1), np.clip(q.uv[:, 1], 0, 1); r = q.rnd; i = (r * 99991).astype(int); r2, r3, r4 = (rand(i, seed=seed + j) for j in (1, 2, 3)); w = (q.fbm(2.2, 3, .6, seed + 4) - .5); uu, vv = u + w * .10, v + w * .12
        c = mix(C('#0c1013'), C('#39372f'), step(vv, .62, .02)); c = sc(c, .75 + .6 * r3); x = np.abs(((uu * (1.3 + r2) + r * 5) % 1) - .5); line = .43 + .16 * r4 + .30 * np.where(r3 > .4, .5 - x, np.where(x > .25, .32, .10)); up = step(vv, line - .010, line + .010); sky = mix(C('#9dbbd0'), C('#eef2f2'), step(vv, .40, 1.)); town = sc(np.broadcast_to(C('#8d7762'), (q.n, 3)), .45 + .6 * r2); win = ((uu * 9 + r * 7) % 1 < .42) & ((vv * 7) % 1 < .5); town = np.where(win[:, None], town * .5, town); c = c * (1 - .30 * up)[:, None] + mix(town * .15, sky * (.30 + .16 * r4)[:, None], up)
        k = (r2 * 6).astype(int); fold = .5 + .5 * np.sin(u * 52 + np.sin(v * 3 + r * 9) * 1.1 + r * 20) * (.6 + .4 * np.sin(u * 19 + r * 5)); wave = .02 * np.sin(v * 9 + r * 12); open_ = .13 + .19 * r3; tied = open_ * (1.15 - 1.0 * np.exp(-((v - .42) / .16) ** 2)) + .03; side = np.minimum(u, 1 - u)
        cu = sc(CU[(r4 * 5.99).astype(int)], .42 + .62 * fold); has = np.select([k == 0, k == 1, k == 2, k == 3, k == 4], [side < open_ + wave - .06 * v, side < tied, (v < .50 + .022 * np.abs(np.sin(u * 30))) & (v > .02), v > .80 - .45 * r3, side < open_ * .8], False); lace = np.where((k == 2) & (((u * 34) % 1 - .5) ** 2 + ((v * 30) % 1 - .5) ** 2 < .07), .7, 1.); rod = (np.abs(v - .515) < .008) & (k == 2); blind = k == 3; cu = np.where(blind[:, None], sc(C('#d8cfb9'), .60 + .5 * ((v * 24) % 1)), cu) * lace[:, None]
        thick = np.select([k == 2, k == 1], [.80, .96], .90); c = mix(c, cu * .74, has * thick); c = np.where(rod[:, None], C('#8a7a5c'), c); pl = (k == 5) & (np.hypot((u - .3 - .4 * r3) / .20, (v - .20) / .24) + (q.fbm(14, 3, .6, seed + 6) - .5) * 1.1 < 1); c = np.where(pl[:, None], mix(C('#3f5f2c'), C('#86a04c'), q.fbm(22, 2, .5, seed + 7)) * .7, c); c = sc(c, (1 - .5 * step(v, .86, 1.)) * (1 - .25 * step(side, .05, .0))); e = np.zeros((q.n, 3), np.float32)
        if lit: on = r3 < lit; g = sc(C('#ffc27a'), (.55 + .55 * step(np.hypot(u - .5, v - .85), .9, .1)) * (.7 + .6 * r2)); e = np.where(on[:, None], g * mix(np.full(3, .75, np.float32), cu, has * .92), 0)
        return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=.16, emit=e)
    return Mat(name, f, avg='#3a4249', rough=.16, spec=.35)


def thinned(P, tol):
    """The points of a line that are needed to stay within tol of it."""
    P = np.asarray(P, float); keep = {0, len(P) - 1}; todo = [(0, len(P) - 1)]
    while todo:
        a, c = todo.pop()
        if c - a < 2: continue
        d = P[c] - P[a]; L = d @ d; q = P[a + 1:c] - P[a]; t = np.clip(q @ d / L, 0, 1) if L > 1e-12 else np.zeros(len(q)); e = np.linalg.norm(q - t[:, None] * d, axis=1); i = int(e.argmax())
        if e[i] > tol: keep.add(a + 1 + i); todo += [(a, a + 1 + i), (a + 1 + i, c)]
    return sorted(keep)


class B(Solid):
    """Mesh builder of this kit: chamfers thinner than a texel are left out (the baker brightens and wears edges anyway)."""
    fine = 0.0175
    eco = 1                                                             # 1: round things have as many sides as one can tell apart from the street, 2: from 16 m on (the lower quarter). 0: as they are written down

    def sides(s, r, n): return n if not s.eco else min(n, 3 if r < .013 else 4 if r < .032 else 5 if r < .060 else 6 if r < .11 else 8 if r < .24 else 10) if s.eco == 1 else min(n, 3 if r < .030 else 4 if r < .060 else 5 if r < .13 else 6 if r < .30 else 8)

    def tube(s, pts, r, mat, n=6, caps=False, closed=False):
        R = [float(x) for x in r] if hasattr(r, '__len__') else [float(r)] * len(pts); m = max(R)
        if s.eco and not closed and len(pts) > 2: k = thinned([(*map(float, p), 2 * q) for p, q in zip(pts, R)], max(.004, m * .28) * s.eco); pts = [pts[i] for i in k]; R = [R[i] for i in k]
        return Solid.tube(s, pts, R, mat, s.sides(m, n), caps, closed)

    def lathe(s, prof, mat, n=12, x=0, y=0, z=0, a0=0, a1=360):
        R = max(p[0] for p in prof)
        if s.eco and len(prof) > 2: prof = [prof[i] for i in thinned(prof, max(.004, R * .075) * s.eco)]
        return Solid.lathe(s, prof, mat, s.sides(R, n) if a1 - a0 >= 360 else max(2, min(n, s.sides(R, 2 * n) // 2)), x, y, z, a0, a1)

    def blob(s, x, y, z, rx, ry, rz, mat, seed=0, rough=0.25, n=10, m=7):
        R = max(rx, ry, rz); q = 0 if not s.eco else (5, 3) if R < .03 else ((6, 4) if R < .12 else (7, 5) if R < .30 else (8, 5)) if s.eco == 1 else (5, 4) if R < .30 else (7, 5)
        return Solid.blob(s, x, y, z, rx, ry, rz, mat, seed, rough, *((min(n, q[0]), min(m, q[1])) if q else (n, m)))

    def bevbox(s, x0, x1, y0, y1, z0, z1, mat, c, skip=''):
        if c > s.fine: Solid.bevbox(s, x0, x1, y0, y1, z0, z1, mat, c, skip)
        else: s.box(x0, x1, y0, y1, z0, z1, mat, skip)


class Kit(H.Kit):
    """The materials of one house. boards: width of weather boards (0 = rendered), natural: unpainted timber."""
    def __init__(k, seed, wall='#f0ebe1', trim='#f5f0e5', age=0.45, wood='#7a4a30', under='brick', boards=0.0, lit=0.0, stone=('#b5ab98', '#9c9384', '#c8bda8', '#8a8377'), tiles='#b5613f', natural=False, bare='#86745f', peel=1.0, tint=1.0, z0=0.0, sash=None):
        super().__init__(seed, wall, trim, age, wood, under, 0.0, lit, stone, tiles); n = f'b{seed}_'; k.lit = lit; k.age = age
        k.wall = siding(n + 'wall', wall, boards, age, seed, tint * (.30 if natural else 1), natural, **(dict(light='#b39c7c') if natural else {})) if boards else render(n + 'wall', wall, age, seed, tint, under, peel=peel, z0=z0); k.plain = render(n + 'plain', wall if not natural else '#b7ab98', min(1, age * 1.15), seed + 3, tint, under, peel=peel, z0=z0)
        k.trim = paint(n + 'trim', trim, 'u', 0.10 + age * 0.6, seed, bare); k.post = paint(n + 'post', trim, 'v', 0.10 + age * 0.6, seed + 1, bare); k.sash = paint(n + 'sash', sash or trim, 'v', 0.12 + age * 0.4, seed + 2, bare); k.door = paint(n + 'door', wood, 'v', 0.12 + age * 0.45, seed + 1, '#7f6c56'); k.wood = S.wood(n + 'wood', '#8a6848', 'u', 0, 0.5, seed); k.marble = S.stone(n + 'marble', 'smooth', ('#bdb5a5', '#d9d1c1'), seed=seed + 5, dirt=0.55, chip=0.6); k.zinc = S.metal('zinc', '#8d979b', 0.25, 1, gloss=0.5, bare=True); k.lead = S.metal('lead', '#7c868b', 0.12, 3, gloss=0.6, bare=True); k.brick = clay('brickw'); k.brick2 = oldbrick('infill', seed=4); k.glass = glazing(n + 'glass', seed, lit); wide(k.glass, 1.5); k.seed = seed; k.rust = plate('rusty', '#50514b', 0.62, 1); k.gas = S.flat('gas', '#d9a92c', 0.5)
        k.bulb = S.flat('bulb', '#ffe2ae', 0.5, dirt=0, emit=1.6 + 3 * lit); k.soffit = S.wood(n + 'soffit', '#8d6c4c', 'u', 0.12, seed=seed); k.leafs = [S.leaf('leaf_a', '#4f7a34', '#86aa48', 1), S.leaf('leaf_b', '#3f6b3a', '#7a9f54', 2)]; wide(k.soffit, 0.6); wide(k.dark, 0.5)
        k.bark = S.wood('bark', '#6d5b48', 'v', 0, 0.8, 9); k.hedge = hedge('hedge', '#3f6a2e', '#7ea043', 3); k.gullgrey = S.flat('gullg', '#9aa3aa', 0.7, dirt=0); k.beak = S.flat('beak', '#e0a53a', 0.6, dirt=0); k.cratew = S.wood('cratew', '#c49a63', 'u', 0, 0.3, 8, vary=0.5); k.rollo = as_(paint(n + 'rollo', '#e6dfcf', 'u', 0.1, seed, board=0.055), n + 'rollo'); k.screed = S.concrete(n + 'screed', '#a59e92', stain=0.7, seed=seed); k.nz1 = S.flat('nz1', '#1f3f9a', 0.25, dirt=0, spec=0.8); k.nz2 = S.flat('nz2', '#6fb6df', 0.3, dirt=0); k.tea = S.flat('tea', '#9c3a1c', 0.2, dirt=0, spec=0.8); k.cream = S.flat('cream', '#e9dfc6', 0.6, dirt=0.1); k.strap = S.flat('strap', '#4b3022', 0.6); k.copper = S.flat('copper', '#b5683f', 0.35, spec=0.9, vary=0.15); k.chrome = S.flat('chrome', '#9da2a6', 0.25, spec=2.5, dirt=0.05); k.spring = S.flat('spring', '#e3b23a', 0.5); k.mirror = looking_glass()


# ==================================================================================================== mouldings and bays along a plan
CORNICE = [(0, 0), (.05, .03), (.06, .10), (.12, .15), (.16, .20), (.17, .26), (0, .31)]
STRING = [(0, 0), (.045, .03), (.055, .08), (0, .12)]
MAIN = [(0, 0), (.05, .04), (.06, .13), (.14, .19), (.26, .23), (.30, .29), (.31, .37), (0, .44)]


def _v(a, b): d = np.asarray(b, float)[:2] - np.asarray(a, float)[:2]; return d / (np.linalg.norm(d) + 1e-12)


def off(path, o):
    """Plan polyline (left to right) moved outwards, towards the street, with mitred corners."""
    P = [np.asarray(p, float)[:2] for p in path]; n = [np.array((d[1], -d[0])) for d in (_v(a, c) for a, c in zip(P, P[1:]))]; return [P[0] + n[0] * o] + [P[i] + (n[i - 1] + n[i]) / (1 + n[i - 1] @ n[i]) * o for i in range(1, len(P) - 1)] + [P[-1] + n[-1] * o]


def loft(b, rings, m, smooth=False, close=False):
    """Faces between polylines (left to right), from the lowest to the highest."""
    sid = b._sid() if smooth else 0
    for A, D in zip(rings, rings[1:]):
        for j in range(len(A) if close else len(A) - 1): i = (j + 1) % len(A); b.quad(A[j], A[i], D[i], D[j], m, smooth=sid)


def mould(b, path, z, prof, m, smooth=False, caps=True):
    """Moulding along a plan polyline. prof: (outwards, up) from bottom to top."""
    R = [[(*p, z + h) for p in off(path, o)] for o, h in prof]; loft(b, R, m, smooth)
    if caps:
        for e, fl in ((0, False), (-1, True)): b.face([r[e] for r in R], m, flip=fl)


def facet(b, p, q): d = _v(p, q); return b.at(x=p[0], y=p[1], rot=math.degrees(math.atan2(d[1], d[0])))
def dist(p, q): return math.hypot(q[0] - p[0], q[1] - p[1])


# ---- lighter versions of parts from houses.py: what would be thinner than a texel is not modelled
def pane(b, x0, x1, z0, z1, y, k, sash=0.045, rows=2, cols=1, rnd=None):
    """Timber sash with glazing bars in front of the glass (which lies at y + 0.03)."""
    s = sash; b.quad((x0, y + .03, z0), (x1, y + .03, z0), (x1, y + .03, z1), (x0, y + .03, z1), k.glass, rnd); bar = lambda a, c, d, e, q=0.0: b.quad((a, y + q, d), (c, y + q, d), (c, y + q, e), (a, y + q, e), k.sash)
    bar(x0, x0 + s, z0, z1); bar(x1 - s, x1, z0, z1); bar(x0 + s, x1 - s, z1 - s, z1); bar(x0 + s, x1 - s, z0, z0 + s * 1.3)
    for i in range(1, rows): z = z0 + (z1 - z0) * (i / rows if rows != 2 else 0.60); bar(x0 + s, x1 - s, z - .02, z + .02, .004)
    for i in range(1, cols): x = x0 + (x1 - x0) * i / cols; bar(x - .016, x + .016, z0 + s * 1.3, z1 - s, .008)


def flower_box(b, x0, x1, y, z, k, kind=None):
    kind = int(b.r.integers(len(k.flowers))) if kind is None else kind; b.box(x0, x1, y - .09, y + .09, z, z + .16, k.terra, 'b'); n = max(2, int((x1 - x0) / .24))
    for i in range(n): H.foliage(b, x0 + (x1 - x0) * (i + .5) / n, y - .02, z + .24, .15, k, 10, kind, size=1.2)


def ac_unit(b, x, y, z, k):
    b.box(x, x + .82, y - .36, y - .06, z, z + .56, k.white)
    with b.at(x=x + .30, y=y - .365, z=z + .28, rx=90): b.lathe([(.235, -.004), (.235, .012), (.205, .012), (.205, .0), (0, .0)], k.dark, 14); [b.lathe([(r - .010, .014), (r, .018), (r + .010, .014)], k.white, 12) for r in (.07, .15)]
    for q in (.12, .70): b.box(x + q, x + q + .04, y - .34, y, z - .05, z, k.iron, 'b')


def sash_window(b, x, z, w, h, y, k, depth=0.16, arch=0.0, frame=0.11, hood='flat', sill=True, shutters=None, open_=0.0, grille=False, flowers=False, cols=2, rows=2):
    """Everything around and in an opening whose lower left corner is (x, z). Returns the hole for B.wall()."""
    x1, z1 = x + w, z + h; e = y + depth * .62; f = frame; o = .035; t = k.trim; pane(b, x, x1, z, z1 - arch, e, k, rows=rows, cols=cols)
    if arch: p = arch_pts(x, x1, z1 - arch, arch); b.face([(q[0], e + .03, q[1]) for q in p], k.glass, [((q[0] - x) / w, .8 + .2 * (q[1] - z1 + arch) / arch) for q in p], flip=True)
    if f:
        [b.box(u, v, y - o, y, z, z1 - arch, t, 'btu') for u, v in ((x - f, x), (x1, x1 + f))]
        if arch: a, c = arch_pts(x, x1, z1 - arch, arch), arch_pts(x - f, x1 + f, z1 - arch, arch + f); loft(b, [[(q[0], y - o, q[1]) for q in a], [(q[0], y - o, q[1]) for q in c], [(q[0], y + .02, q[1]) for q in c]], t); m = (x + x1) / 2; b.prism([(m - .07, z1 - .02), (m + .07, z1 - .02), (m + .10, z1 + f + .06), (m - .10, z1 + f + .06)], y - .075, y, t, caps='near')
        else: b.box(x - f, x1 + f, y - o, y, z1, z1 + f, t, 'b')
    if hood == 'cornice': b.cornice(x - f, x1 + f, y, z1 + f, [(.03, 0), (.05, .04), (.13, .09), (.14, .13), (0, .16)], t)
    elif hood == 'pediment': b.cornice(x - f, x1 + f, y, z1 + f, [(.03, 0), (.12, .07), (.13, .10), (0, .11)], t); m = (x + x1) / 2; b.prism([(x - f - .12, z1 + f + .10), (x1 + f + .12, z1 + f + .10), (m, z1 + f + .36)], y - .10, y, t, caps='near')
    if sill: b.box(x - f - .04, x1 + f + .04, y - .10, y, z - .075, z, t, 'b')
    if shutters:
        for sd in (-1, 1):
            a = 8 + 12 * b.r.random() + 60 * open_; hx = x - .01 if sd < 0 else x1 + .01
            with b.at(x=hx, y=y - .045, rot=(180 + a) if sd < 0 else -a): H.shutter(b, 0, w / 2, z, z1 - arch, shutters, inward=sd < 0)
    if grille:
        n = max(3, int(w / .13))
        for i in range(n + 1): gx = x + .03 + (w - .06) * i / n; b.tube([(gx, y - .05, z + .03), (gx, y - .05, z1 - .04)], .009, k.iron, 3)
        for gz in (z + .10, (z + z1) / 2, z1 - .12): b.box(x + .01, x1 - .01, y - .06, y - .045, gz, gz + .03, k.iron, 'b')
    if flowers: flower_box(b, x + .04, x1 - .04, y - .12, z, k)
    return (x, x1, z, z1, arch)


def post(b, path, j, z0, z1, m, w=0.10, o=0.028):
    """Corner board at a bend of the plan."""
    v = np.asarray(path[j], float)[:2]; d1, d2 = _v(path[j - 1], v), _v(v, path[j + 1]); n1, n2 = np.array((d1[1], -d1[0])), np.array((d2[1], -d2[0])); t = (n1 + n2) / (1 + n1 @ n2); r = [v - d1 * w, v - d1 * w + n1 * o, v + t * o, v + d2 * w + n2 * o, v + d2 * w]; loft(b, [[(*p, z0) for p in r], [(*p, z1) for p in r]], m)


def console(b, x, y, z, out, h, m, w=0.16):
    """Scrolled bracket; its top lies at z, its back on the wall plane y."""
    c = [(1, 0), (1, .13), (.95, .20), (.83, .25), (.68, .31), (.56, .42), (.48, .56), (.42, .70), (.32, .83), (.17, .94), (0, 1)]; b.prism([(y - out * a, z - h * d) for a, d in c] + [(y, z)], x - w / 2, x + w / 2, m, 'x')


def corbel(b, x, y, z, out, m, w=0.26, steps=3, h=0.27):
    """Stone corbel of `steps` stones, each reaching further out, with rounded noses."""
    for i in range(steps):
        o = out * (steps - i) / steps; zt = z - h * i; r = h * 0.55; p = [(y - o, zt), (y - o, zt - h + r)] + [(y - o + r * (1 - math.cos(a)), zt - h + r - r * math.sin(a)) for a in (math.pi / 6, math.pi / 3, math.pi / 2)] + [(y, zt - h), (y, zt)]; b.prism(p, x - w / 2, x + w / 2, m, 'x')


def strut(b, x, y, z, out, h, m, w=0.13, t=0.12):
    """Curved timber prop under an overhanging floor ('eli böğründe') with its wall post and the beam it carries."""
    n = 6; u = np.linspace(0, math.pi / 2, n + 1); o, d = (out - .04) * (1 - np.cos(u)), -h + (h - .08) * np.sin(u); to, td = np.gradient(o), np.gradient(d); L = np.hypot(to, td); no, nd = td / L * t / 2, -to / L * t / 2; low = [(y - a, c) for a, c in zip(o + no, z + d + nd)]; up = [(y - a, c) for a, c in zip(o - no, z + d - nd)]
    for i in range(n):
        for sx, fl in ((x - w / 2, False), (x + w / 2, True)): b.face([(sx, *low[i]), (sx, *low[i + 1]), (sx, *up[i + 1]), (sx, *up[i])], m, flip=fl)
        b.quad((x - w / 2, *low[i]), (x + w / 2, *low[i]), (x + w / 2, *low[i + 1]), (x - w / 2, *low[i + 1]), m)
    b.box(x - w / 2 - .02, x + w / 2 + .02, y - .07, y, z - h - .14, z - .10, m, 'b'); b.box(x - w / 2, x + w / 2, y - out - .05, y, z - .11, z, m, 'bt')


def foot(b, path, z0, k, kind='mould', m=None, n=2, h=0.72):
    """Underside of a bay. kind: 'mould', 'corbel' (tapering to the wall), 'console' or 'strut' (n of them)."""
    m = m or k.trim; mould(b, path, z0, [(0, -.10), (.05, -.07), (.06, .02), (.03, .06), (0, .09)], m, caps=False); y0 = path[0][1]; xa, xb = path[0][0], path[-1][0]; cx = (xa + xb) / 2; out = y0 - min(p[1] for p in path)
    if kind == 'corbel': S_ = ((1, 0), (.97, .10), (.82, .25), (.58, .44), (.34, .63), (.15, .82), (.05, 1)); loft(b, [[(cx + (p[0] - cx) * (.28 + .72 * s), y0 + (p[1] - y0) * s, z0 - .10 - h * d) for p in path] for s, d in S_[::-1]], m, True); b.blob(cx, y0 - 0.03, z0 - .12 - h, .10, .08, .09, m, 1, 0, 7, 5); return
    b.face([(p[0], p[1], z0 - .10) for p in path], k.soffit, flip=True); w = min(p[0] for p in path if p[1] < y0 - out + .01), max(p[0] for p in path if p[1] < y0 - out + .01)
    for i in range(n if kind != 'mould' else 0): x = w[0] + .12 + (w[1] - w[0] - .24) * (i / (n - 1) if n > 1 else .5); (console if kind == 'console' else strut)(b, x, y0, z0 - .10, out * .88, h, m)


def cap(b, path, z, k, rise=0.24, m=None, over=0.20):
    """Cornice and little sheet-metal roof on top of a bay."""
    mould(b, path, z, [(0, 0), (.05, .03), (.06, .09), (over - .03, .15), (over, .19), (over, .25)], k.trim, caps=False); y0 = path[0][1]; cx = (path[0][0] + path[-1][0]) / 2; a = [(*p, z + .25) for p in off(path, over)]; t = [(cx + (p[0] - cx) * .92, y0, z + .25 + rise) for p in path]; loft(b, [a, t], m or k.zinc)


def rect(x0, x1, out, y=0.0): return [(x0, y), (x0, y - out), (x1, y - out), (x1, y)]
def poly(x0, x1, out, cut, y=0.0): return [(x0, y), (x0 + cut, y - out), (x1 - cut, y - out), (x1, y)]


def bay(b, path, z0, z1, k, n, floors=1, ww=0.86, wh=1.62, sill=0.80, arch=0.0, hood='none', under='mould', nf=2, top=True, m=None, trim=None, shut=None, flowers=0.0, panels=True, fh=0.72, mid=STRING, cols=2, open_=0.0):
    """Closed bay (cumba) over any plan (left to right); n: number of windows on each side of the plan."""
    m = m or k.wall; trim = trim or k.trim; FH = (z1 - z0) / floors
    for i, (p, q) in enumerate(zip(path, path[1:])):
        L = dist(p, q); c = n[i]
        with facet(b, p, q):
            holes = []
            for fl in range(floors):
                zb = z0 + fl * FH + sill; h = min(wh, FH - sill - .30)
                if not c: continue
                w = min(ww, (L - .16) / c - .15); gap = (L - c * w) / (c + 1)
                for j in range(c):
                    x = gap + j * (w + gap); holes.append(sash_window(b, x, zb, w, h, 0, k, .11, arch, min(.075, gap * .46), hood, sill=True, shutters=shut if L > 1.5 else None, open_=open_, flowers=b.r.random() < flowers, cols=cols if w > .62 else 1))
                    if panels: H.panel(b, x - .03, x + w + .03, z0 + fl * FH + .15, zb - .14, 0, m, .028, .016)
            b.wall(0, L, z0, z1, 0, holes, m, .11, k.sash)
    for j in range(1, len(path) - 1): post(b, path, j, z0 + .08, z1, k.post if trim is k.trim else trim)
    for fl in range(1, floors): mould(b, path, z0 + fl * FH - .02, mid, trim, caps=False)
    foot(b, path, z0, k, under, trim, nf, fh)
    if top: cap(b, path, z1, k)
    return z1


# ==================================================================================================== windows, doors, steps, railings
def closed_shutters(b, x, z, w, h, y, k, m, frame=0.09, sill=True, gap=0.0):
    """Window with both louvred shutters shut (or one of them a little open: gap in degrees)."""
    f = frame; b.box(x - f, x, y - .035, y, z, z + h, k.trim, 'bu'); b.box(x + w, x + w + f, y - .035, y, z, z + h, k.trim, 'bu'); b.box(x - f, x + w + f, y - .035, y, z + h, z + h + f, k.trim, 'b')
    if sill: b.bevbox(x - f - .04, x + w + f + .04, y - .10, y, z - .075, z, k.trim, .012, 'b')
    b.quad((x, y + .12, z), (x + w, y + .12, z), (x + w, y + .12, z + h), (x, y + .12, z + h), k.dark)
    with b.at(x=x, y=y + .03, rot=-gap): H.shutter(b, 0, w / 2 - .003, z + .01, z + h - .01, m)
    with b.at(x=x + w, y=y + .03): H.shutter(b, -w / 2 + .003, 0, z + .01, z + h - .01, m)
    return (x, x + w, z, z + h, 0)


def pvc(b, x, z, w, h, y, k, blind=0.0, frame=0.07, m=None, split=0.36):
    """Modern plastic window with a fanlight; blind: share covered by a roller blind."""
    m = m or k.white; e = y + .07; s = .055; b.box(x, x + w, e, e + .05, z, z + h, m, 'fb'); r = float(b.r.random())
    for a, c, d, t in ((x, x + w, z, z + s), (x, x + w, z + h - s, z + h), (x, x + s, z + s, z + h - s), (x + w - s, x + w, z + s, z + h - s), (x + w * split - s / 2, x + w * split + s / 2, z + s, z + h - s))[:5 if split < .95 else 4]: b.box(a, c, e - .03, e + .02, d, t, m, 'b')          # (split .98: a single leaf; its post would lie in the frame)
    b.quad((x + s, e, z + s), (x + w - s, e, z + s), (x + w - s, e, z + h - s), (x + s, e, z + h - s), k.glass, r)
    if blind: b.box(x, x + w, e - .10, e - .03, z + h - .16, z + h, m, 'b'); b.quad((x + .02, e - .045, z + h * (1 - blind)), (x + w - .02, e - .045, z + h * (1 - blind)), (x + w - .02, e - .045, z + h - .16), (x + .02, e - .045, z + h - .16), k.rollo)
    if frame: b.box(x - .10, x + w + .10, y - .09, y, z - .06, z, k.marble, 'b')
    return (x, x + w, z, z + h, 0)


def iron_shutters(b, x, z, w, h, y, m, al=95, ar=165):
    """Two leaves of sheet iron with straps; angles 0 = shut … 180 = folded back against the wall."""
    for hx, r in ((x, -al), (x + w, 180 + ar)):
        with b.at(x=hx, y=y - .025, rot=r):
            b.box(0, w / 2 - .004, -.010, .010, z, z + h, m)
            for zz in (z + h * .16, z + h * .5, z + h * .84): b.box(0, w / 2 - .02, -.020, .020, zz - .022, zz + .022, m, 'l')


def lattice(b, x0, x1, z0, z1, y, m, p=0.13, r=0.011):
    """Diagonal wooden lattice (kafes) in a frame, in front of a window."""
    w, h = x1 - x0, z1 - z0; b.box(x0, x1, y - .02, y + .02, z0, z0 + .035, m, 'b'); b.box(x0, x1, y - .02, y + .02, z1 - .035, z1, m, 'b')
    for x in (x0, x1 - .035): b.box(x, x + .035, y - .02, y + .02, z0, z1, m, 'b')
    n = int((w + h) / p)
    for i in range(1, n + 1):
        c = i * (w + h) / (n + 1); a, d = (c, 0) if c < w else (w, c - w), (0, c) if c < h else (c - h, h); b.tube([(x0 + a[0], y, z0 + a[1]), (x0 + d[0], y, z0 + d[1])], r, m, 3); b.tube([(x1 - a[0], y + .012, z0 + a[1]), (x1 - d[0], y + .012, z0 + d[1])], r, m, 3)


def steps(b, x0, x1, z, n, m, rise=0.165, run=0.29, d=1.0, deep=-2.5, first=None, side=0, mb=None):
    """Steps up to a door sill at height z, solid down to `deep`. side 0: straight towards the street between x0 and x1; 1 / -1: along the
    wall, going down to the right / left from the landing x0 … x1, d deep. first: length of the landing (side 0). → end of the steps"""
    mb = mb or m; t = .045; first = run if first is None else first; L = (x1 - x0) if side else first; ends = [L + run * i for i in range(n)]
    if not side:
        p = [(0, deep), (0, z - t)]; e = 0
        for i, f in enumerate(ends): zz = z - rise * i; p += [(-f, zz - t + .004), (-f, zz - rise - t + .004 if i < n - 1 else deep)]; b.bevbox(x0 - .025, x1 + .025, -f - .025, -e, zz - t, zz, m, .012, 'b'); e = f
        for i in range(2, len(p)): (ya, za), (yb, zb) = p[i - 1], p[i]; b.quad((x0, yb, zb), (x1, yb, zb), (x1, ya, za), (x0, ya, za), mb)
        b.face([(x0, *q) for q in p], mb, flip=True); b.face([(x1, *q) for q in p], mb); return -ends[-1]
    xa = x0 if side > 0 else x1; q = [(xa, z - t)]; e = 0
    for i, f in enumerate(ends): zz = z - rise * i; u, v = xa + side * e, xa + side * f; q += [(v, zz - t + .004), (v, zz - rise - t + .004 if i < n - 1 else deep)]; b.bevbox(min(u, v - .025), max(u, v + .025), -d - .025, 0, zz - t, zz, m, .012, 'b'); e = f
    q.append((xa, deep)); b.prism(q if side < 0 else q[::-1], -d, 0, mb, 'y', 'near'); return xa + side * ends[-1]


def rail(b, pts, k, h=0.92, gap=0.165, m=None, belly=False, posts=True, bars=True, r=0.018):
    """Iron railing along a line of foot points (x, y, z)."""
    m = m or k.iron; P = [np.asarray(p, float) for p in pts]; up = np.array((0, 0, 1.0))
    for a, c in zip(P, P[1:]):
        L = np.linalg.norm(c - a); d = (c - a) / L; o = np.array((d[1], -d[0], 0)) * .10
        if bars:
            for i in range(1, max(2, int(L / gap))): q = a + (c - a) * i / max(2, int(L / gap)); b.tube([q + up * .06, q + up * h] if not belly else [q + up * .06, q + up * .22 + o, q + up * .45 + o, q + up * h], .0085, m, 3)
        b.tube([a + up * .08, c + up * .08], .012, m, 4); b.tube([a + up * h, c + up * h], r, m, 5)
    if posts:
        for q in P: b.tube([q, q + up * (h + .04)], .017, m, 4)


def iron_door(b, x, z, w, h, y, k, arch=0.0, m=None, frame=0.24, steps_=0, lamp=True):
    """Glazed iron door between marble pilasters, as in the merchants' houses of Fener. arch: rise of the fanlight."""
    m = m or k.iron; x1 = x + w; zs = z + h - arch; e = y + .16; f = frame; g = k.marble
    for a in (x - f, x1): b.bevbox(a, a + f, y - .07, y, z, zs - .16, g, .015, 'bu'); b.bevbox(a - .03, a + f + .03, y - .11, y, z, z + .24, g, .015, 'b'); b.cornice(a, a + f, y - .07, zs - .20, [(0, 0), (.03, .03), (.03, .07), (.07, .12), (.07, .20), (0, .20)], g)
    if arch:
        a, c = arch_pts(x, x1, zs, arch, 10), arch_pts(x - f, x1 + f, zs, arch + f, 10); R = lambda p, d: [(q[0], y - d, q[1]) for q in p]; loft(b, [R(a, .07), R([((p[0] * .6 + q[0] * .4), p[1] * .6 + q[1] * .4) for p, q in zip(a, c)], .10), R(c, .07), R(c, 0)], g); m_ = (x + x1) / 2; console(b, m_, y - .05, z + h + f + .06, .12, .36, g, .17); b.face([(q[0], e + .02, q[1]) for q in a], k.glass, [((q[0] - x) / w, .5) for q in a], flip=True)
        for t in range(1, 6): q = a[t * 2 - 1 if t < 3 else t * 2 - 1]; b.tube([(m_, e, zs + .03), (q[0], e, q[1])], .012, m, 3)
        b.tube([(m_ + .22 * math.cos(u), e - .005, zs + .03 + .22 * math.sin(u)) for u in np.linspace(0, math.pi, 7)], .012, m, 3)
    else: b.bevbox(x - f - .02, x1 + f + .02, y - .09, y + .02, zs, zs + .22, g, .015, 'b'); b.cornice(x - f, x1 + f, y - .02, zs + .22, [(.04, 0), (.08, .03), (.18, .09), (.20, .15), (0, .19)], g)
    b.box(x, x1, e - .03, e + .04, zs - .05, zs + .02, m, 'b')
    for i in (0, 1):
        a, c = x + w * i / 2 + .004, x + w * (i + 1) / 2 - .004; zz = z + .72; b.box(a, c, e, e + .04, z, zz, m, 'b'); H.panel(b, a + .06, c - .06, z + .10, zz - .10, e, m, .03, .016); b.quad((a, e + .025, zz), (c, e + .025, zz), (c, e + .025, zs - .05), (a, e + .025, zs - .05), k.glass)
        for p, q, u, v in ((a, a + .05, zz, zs - .05), (c - .05, c, zz, zs - .05), (a + .05, c - .05, zs - .12, zs - .05)): b.box(p, q, e - .01, e + .03, u, v, m, 'b')
        n = 4
        for j in range(1, n): bx = a + .05 + (c - a - .10) * j / n; b.tube([(bx, e - .012, zz), (bx, e - .012, zs - .12)], .008, m, 3)
        cx, cz = (a + c) / 2, (zz + zs) / 2; b.tube([(cx + .11 * math.cos(u), e - .02, cz + .15 * math.sin(u)) for u in np.linspace(0, 2 * math.pi, 9)[:-1]], .009, m, 3, closed=True)
    b.lathe([(0, 0), (.03, 0), (.034, .02), (.02, .05), (0, .055)], k.brass, 7, x + w / 2 - .06, e - .05, z + 1.02)
    if lamp: H.wall_lamp(b, x1 + f + .22, y, z + 2.15, k)
    return (x, x1, z, z + h, arch)


def plinth(b, w, h, m, k, o=0.05, top=True, x0=0.0, gaps=(), fine=1.5):
    """Foot of the wall down into the ground: the upper part fine, the buried part coarse. gaps: (x0, x1, z) lower places in front of doors."""
    x = x0 - .02; seg = []
    for a, c, z in sorted(gaps): seg += [(x, a, h), (a, c, z)]; x = c
    seg.append((x, w + .02, h))
    for i, (a, c, z) in enumerate(seg):
        if c - a < 1e-3: continue
        ends = ('l' if i and seg[i - 1][2] >= z else '') + ('r' if i < len(seg) - 1 and seg[i + 1][2] >= z else ''); b.box(a, c, -o, 0, -fine, z, m, 'bu' + ends if not top or z < h else 'btu' + ends)
        if top and z == h: b.cornice(a, c, 0, z, [(o, 0), (o + .025, .02), (o + .025, .055), (0, .09)], k.trim)
    b.box(x0 - .02, w + .02, -o, 0, BASE, -fine, m, 'btu')


# ==================================================================================================== bodies and roofs
def body(b, w, h, k, holes, z0=BASE, side_holes=(), wall=None, deep=DEEP, side=None, top=None):
    """Front and both side walls. The camera sees left side walls far more often than right ones: windows and details go there
    (side_holes in the axes of `left()`: x from the back of the house, 0, to the street, `deep`)."""
    m = wall or k.wall; side = side or k.plain; b.wall(0, w, z0, h, 0, holes, m, 0.18, k.trim, top=top)
    with b.at(x=w, rot=90): b.wall(0, deep, z0, h, 0, [], side, 0.16, k.trim)
    with left(b, deep): b.wall(0, deep, z0, h, 0, list(side_holes), side, 0.16, k.trim)


def left(b, deep=DEEP): return b.at(y=deep, rot=-90)


def tiles_of(k):
    """The roof of this house: tiles of its own age and colour, which take a little of the tint of the copy, so that no two roofs of a row are the same orange."""
    if not hasattr(k, 'roof'): k.roof = TR.Stuff(k.seed, ('old', 'brown', 'red', 'ochre')[(k.seed * 7 // 3) % 4], min(.95, .45 + k.age * .6), .30, .35 + .4 * (k.seed % 3) / 2)
    return k.roof


def roof_x(b, x0, x1, y0, y1, z, k, slope=20, over=.38, side=.18, soffit=True, chimney=None, stack='pots'): return TR.roof_x(b, x0, x1, y0, y1, z, k, tiles_of(k), slope, over, side, soffit, chimney, stack)
def roof_hip(b, x0, x1, y0, y1, z, k, slope=19, over=.42, chimney=None, stack='pots'): return TR.roof_hip(b, x0, x1, y0, y1, z, k, tiles_of(k), slope, over, chimney, stack)


def verge(b, x, y0, y1, ym, z0, zm, k, m=None): b.tube([(x, y0, z0), (x, ym, zm), (x, y1, z0)], .055, m or k.ridge, 5)


def front_gable(b, w, z, k, slope=34, over=0.42, side=0.30, y0=0.0, y1=DEEP, wall=None, board=None, hole=None, teeth=0, chimney=None):
    """Roof with the ridge running into the picture: the gable looks at the street. → height of the ridge"""
    t = math.tan(math.radians(slope)); h = (w / 2 + side) * t; c = w / 2; a = y0 - over; xa, xb = -side, w + side; zr = z + h; g = board or k.trim
    r_ = tiles_of(k); TR.slope(b, (xa, y1, z), (xa, a, z), (c, a, zr), (c, y1, zr), r_, seed=k.seed); TR.plain(b, (xb, a, z), (xb, y1, z), (c, y1, zr), (c, a, zr), r_)
    with b.at(x=xa, y=y1, rot=-90): b.quad((0, 0, z - .13), (y1 - a, 0, z - .13), (y1 - a, 0, z), (0, 0, z), g)
    with own(b, 3): b.quad((xb, a, z - .13), (xb, y1, z - .13), (xb, y1, z), (xb, a, z), g); [b.quad((u, a, z - .127), (v, a, z - .127), (v, y0, z - .127), (u, y0, z - .127), k.soffit) for u, v in ((xa, 0), (w, xb))]
    b.quad((xa, y1, z - .13), (0, y1, z - .13), (0, a, z - .13), (xa, a, z - .13), k.soffit); b.quad((w, y1, z - .13), (xb, y1, z - .13), (xb, a, z - .13), (w, a, z - .13), k.soffit)
    for s in (-1, 1):                                                          # barge boards with thickness, tiles along the verge, underside
        e, n = c + s * (w / 2 + side), 10; P = [(e + (c - e) * i / n, z + h * i / n) for i in range(n + 1)]; lo = [(p[0], p[1] - .20 - (.05 * abs(math.sin(math.pi * i / n * teeth)) if teeth else 0)) for i, p in enumerate(P)]; q = lo + P[::-1]; b.face([(p[0], a - .01, p[1]) for p in q], g, flip=s > 0); b.quad(*[(p[0], yy, p[1]) for p, yy in (((lo[0], y0), (lo[-1], y0), (lo[-1], a), (lo[0], a)) if s < 0 else ((lo[-1], y0), (lo[0], y0), (lo[0], a), (lo[-1], a)))], k.soffit)
        TR.ridge(b, (e + s * .03, a + .065, z - .01), (c, a + .065, zr), r_, .080, .30, .4, 0, k.seed + 5 + s, up=.045)
    TR.ridge(b, (c, a - .03, zr), (c, y1, zr), r_, fall=t, seed=k.seed); top = [(0, z + side * t - .05), (c, zr - .05), (w, z + side * t - .05)]
    b.face([(0, y0, z), (w, y0, z), (w, y0, top[2][1])] + ([(c, y0, top[1][1])]) + [(0, y0, top[0][1])], wall or k.wall) if hole is None else _gable_hole(b, w, z, top, hole, wall or k.wall, k, y0)
    if chimney: zc = z + h * (1 - abs(chimney[0] - c) / (w / 2 + side)); TR.chimney(b, chimney[0], chimney[1], zc - .4, zr + .50, k.plain, r_, .54, .46, 2, ('pots', 'tent', 'cowl')[k.seed % 3], name=f'st{k.seed}')
    return zr


def _gable_hole(b, w, z, top, hole, m, k, y):
    """Gable wall with a round window. hole: (x, z, radius)"""
    cx, cz, r = hole; n = 12; ring = [(cx + r * math.cos(2 * math.pi * (i - 3) / n), cz + r * math.sin(2 * math.pi * (i - 3) / n)) for i in range(n)]; out = [(0, z), (w, z), (w, top[2][1]), (w / 2, top[1][1]), (0, top[0][1])]; right = [p for i, p in enumerate(ring) if i <= 6]; lft = [ring[i % 12] for i in range(6, 13)]; c0, c1 = ring[0], ring[6]
    b.face([(p[0], y, p[1]) for p in [(cx, z), out[1], out[2], out[3]] + [c1] + right[1:-1][::-1] + [c0]], m); b.face([(p[0], y, p[1]) for p in [out[0], (cx, z), c0] + lft[1:-1][::-1] + [c1, out[3], out[4]]], m); R = lambda q, d: [(cx + q * math.cos(2 * math.pi * i / 16), y + d, cz + q * math.sin(2 * math.pi * i / 16)) for i in range(16)]; f = .09
    for A, D in ((R(r + f, 0), R(r + f, -.05)), (R(r + f, -.05), R(r - .01, -.05)), (R(r - .01, -.05), R(r - .01, .08))): loft(b, [A, D], k.trim, False, True)
    b.face([p for p in R(r, .08)], k.glass, [(.5 + .5 * math.cos(2 * math.pi * i / 16), .5 + .5 * math.sin(2 * math.pi * i / 16)) for i in range(16)]); b.box(cx - .018, cx + .018, y + .05, y + .08, cz - r, cz + r, k.sash, 'btu'); b.box(cx - r, cx + r, y + .05, y + .08, cz - .018, cz + .018, k.sash, 'blr')


def dormer(b, x, w, h, y, z, slope, k, win=True, side=None, whole=False):
    """Small gabled dormer on a roof that rises into the picture: front at y, where the roof surface is at z."""
    t = math.tan(math.radians(slope)); side = side or k.plain; gh = w * .32; d = h / t; s = .13; dg = (h + gh + s * .64) / t; zr = z + h + gh + s * .64
    with b.at(x=x, y=y, z=z):
        hl = [sash_window(b, .16, .20, w - .32, h - .34, 0, k, .08, 0, .07, 'none')] if win else []; b.wall(0, w, -.1, h, 0, hl, k.wall, .08, k.sash, top=[(0, h), (w / 2, h + gh), (w, h)]); b.face([(0, 0, -.1), (0, 0, h), (0, d, h)], side); b.face([(w, 0, -.1), (w, 0, h), (w, d, h)], side, flip=True); c = w / 2; hh = h + gh + s * .64; e = h - .02
        for sx, xe in ((-1, -s), (1, w + s)): q = [(xe, -.2, e), (c, -.2, hh), (c, dg, hh), (xe, d, e)]; r_ = tiles_of(k); TR.plain(b, *((q[3], q[0], q[1], q[2]) if sx < 0 else (q[0], q[3], q[2], q[1])), r_); b.face([(p[0], -.21, p[1]) for p in ((xe, e - .11), (c, hh - .12), (c, hh), (xe, e))], k.trim, flip=sx > 0); f_, r_ = (d, -.2) if sx < 0 else (-.2, d); b.quad((xe, f_, e - .11), (xe, r_, e - .11), (xe, r_, e), (xe, f_, e), k.trim); b.quad(*(((xe, d, e - .11), (0, d, e - .11), (0, -.2, e - .11), (xe, -.2, e - .11)) if sx < 0 else ((w, d, e - .11), (xe, d, e - .11), (xe, -.2, e - .11), (w, -.2, e - .11))), k.soffit); b.tube([(xe, -.21, e + .01), (c, -.21, hh + .02)], .045, k.ridge, 5, caps=True)
        with own(b, 4): [b.face([(xe, -.2, e - .11), (c, -.2, hh - .12), (c, 0, hh - .12), (xe, 0, e - .11)], k.soffit, flip=xe < c) for xe in (-s, w + s)]
        if whole:                                                               # a hipped corner: the roof below falls away to the side, so walls, back gable and both slopes go on
            lo = -1.4
            with own(b, 12):
                b.face([(w, 0, lo), (w, dg, lo), (w, dg, h), (w, d, h), (w, 0, -.1)], side); b.face([(0, dg, lo), (0, 0, lo), (0, 0, -.1), (0, d, h), (0, dg, h)], side); b.face([(w, dg, lo), (0, dg, lo), (0, dg, h), (c, dg, hh - .04), (w, dg, h)], side)
                for xe, xi, u, v in ((-s, 0, dg, d), (w + s, w, d, dg)): f = xe < 0; TR.plain(b, (xe, u, e), (xe, v, e), (c, dg, hh), (c, dg, hh), tiles_of(k)); b.quad((xe, u, e - .11), (xe, v, e - .11), (xe, v, e), (xe, u, e), k.trim); b.face([(xe, d, e - .11), (xi, d, e - .11), (xi, dg, e - .11), (xe, dg, e - .11)], k.soffit, flip=f)
        TR.ridge(b, (c, -.23, hh), (c, dg, hh), tiles_of(k), .085, .30, .5, 0, 4)


def terrace(b, w, z, k, h=0.75, t=0.18, y0=0.0, y1=DEEP, floor=None, m=None, coping=None, back=True):
    """Flat roof with a parapet: floor at z, top of the parapet at z + h (the outer faces belong to the walls)."""
    m = m or k.plain; g = coping or k.marble; b.quad((0, y0, z), (w, y0, z), (w, y1, z), (0, y1, z), floor or k.screed); zt = z + h
    b.quad((w - t, y0 + t, z), (t, y0 + t, z), (t, y0 + t, zt), (w - t, y0 + t, zt), m)
    b.quad((w - t, y1 - t, z), (w - t, y0 + t, z), (w - t, y0 + t, zt), (w - t, y1 - t, zt), m); b.quad((t, y0 + t, z), (t, y1 - t, z), (t, y1 - t, zt), (t, y0 + t, zt), m)
    if back: b.quad((t, y1 - t, z), (w - t, y1 - t, z), (w - t, y1 - t, zt), (t, y1 - t, zt), m)
    b.bevbox(-.04, w + .04, y0 - .05, y0 + t + .04, zt, zt + .07, g, .015, ''); b.bevbox(-.04, t + .04, y0 + t + .04, y1, zt, zt + .07, g, .015, 'f'); b.bevbox(w - t - .04, w + .04, y0 + t + .04, y1, zt, zt + .07, g, .015, 'f')
    if back: b.bevbox(t + .04, w - t - .04, y1 - t - .04, y1 + .04, zt, zt + .07, g, .015, 'b')


def pipe(b, x, y, z1, z0, k, r=0.045, m=None):
    """Rain pipe on the wall with clamps and a shoe."""
    m = m or k.zinc; b.tube([(x, y - .02, z1), (x, y - .09, z1 - .12), (x, y - .09, z0 + .18), (x, y - .22, z0)], r, m, 6); b.face([(x + r * math.cos(t), y - .22 + r * .81 * math.sin(t), z0 - r * .59 * math.sin(t)) for t in np.arange(6) * -math.pi / 3], k.dark, rnd=.5)
    for zz in np.arange(z0 + .7, z1 - .3, 1.9): b.box(x - r - .012, x + r + .012, y - .09 - r - .010, y, zz, zz + .035, m, 'b')


def stone_frame(b, x, z, w, h, y, m, t=0.15, o=0.035, sill=0.09):
    """Flat stone jambs, lintel and sill around an opening."""
    for a in (x - t, x + w): b.box(a, a + t, y - o, y, z, z + h, m, 'bu')
    b.box(x - t - .04, x + w + t + .04, y - o, y, z + h, z + h + t, m, 'b'); b.bevbox(x - t - .05, x + w + t + .05, y - sill, y, z - .11, z, m, .015, 'b')


def brick_arch(b, x0, x1, z, rise, y, m, t=0.25, n=11, o=0.03, spread_=0.6, mortar=None):
    """Relieving arch of bricks on edge, one by one, on a bed of mortar."""
    a = arch_pts(x0, x1, z, rise, n); c = arch_pts(x0 - t * spread_, x1 + t * spread_, z + t * .12, rise + t * .88, n); L = lambda p, q, u: (p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u); mo = mortar or MORTAR
    loft(b, [[(p[0], y - .012, p[1]) for p in a], [(p[0], y - .012, p[1]) for p in c], [(p[0], y, p[1]) for p in c]], mo)
    for i in range(n):
        q = [L(a[i], a[i + 1], .10), L(a[i], a[i + 1], .90), L(c[i], c[i + 1], .90), L(c[i], c[i + 1], .10)]; q[0], q[3] = L(q[0], q[3], .04), L(q[0], q[3], .96); q[1], q[2] = L(q[1], q[2], .04), L(q[1], q[2], .96); b.quad(*[(p[0], y - o, p[1]) for p in q], m); b.quad((q[3][0], y - o, q[3][1]), (q[2][0], y - o, q[2][1]), (q[2][0], y, q[2][1]), (q[3][0], y, q[3][1]), m)


MORTAR = S.stone('lime', 'smooth', ('#a99b86', '#c8bba5'), seed=77, dirt=0.4)


def dogtooth(b, p, q, z, m, rows=2, pitch=0.20, h=0.07, out=0.09, slab=0.045):
    """Rows of bricks laid cornerwise under the eaves (kirpi saçak), each row further out. → height, reach"""
    with facet(b, p, q):
        L = dist(p, q); n = max(2, round(L / pitch)); d = L / n; b.box(0, L, -.03, 0, z - slab, z, m, 'bt')
        for r in range(rows):
            o = out * r + .01; zz = z + r * (h + slab)
            for i in range(n):
                xa, xm, xe = i * d, (i + .5) * d, (i + 1) * d; b.quad((xa, -o, zz), (xm, -o - out, zz), (xm, -o - out, zz + h), (xa, -o, zz + h), m); b.quad((xm, -o - out, zz), (xe, -o, zz), (xe, -o, zz + h), (xm, -o - out, zz + h), m)
                b.face([(xa, -o, zz), (xe, -o, zz), (xm, -o - out, zz)], m, flip=True)
            b.box(0, L, -o - out - .015, 0, zz + h, zz + h + slab, m, 'b')
    return z + rows * (h + slab), out * rows + .025


def patch(b, x, z, w, h, y, m, rot=0.0):
    """Sheet of metal nailed over a hole."""
    with b.at(x=x, y=y, z=z, ry=rot): b.box(0, w, -.014, 0, 0, h, m, 'b')


# ==================================================================================================== plants and animals
def leaves(b, pts, m, size=0.10, y=0.10, down=0.75, spread_=0.5, flower=None, share=0.0):
    """Loose leaves (kites of two triangles, turned to the camera) at the points (x, y, z)."""
    r = b.r; fr = np.array((-0.15, -1.0, 0.28))
    for p in pts:
        n = fr + r.normal(size=3) * spread_; n /= np.linalg.norm(n); t = np.array((r.normal() * 0.7, r.normal() * 0.3, -down + r.normal() * 0.35)); t -= n * (t @ n); t /= np.linalg.norm(t) + 1e-9; s = np.cross(n, t); L = size * (0.7 + 0.6 * r.random()); W = L * (0.34 + 0.10 * r.random()); p = np.asarray(p, float); mm = flower if flower is not None and r.random() < share else m; b.face([p, p + t * L * .45 + s * W, p + t * L, p + t * L * .45 - s * W][::-1], mm, [(.5, 1), (0, .5), (.5, 0), (1, .5)])


def tuft(b, p, n, size, m, lobes=3):
    """Spray of leaves in one piece: a star with pointed lobes, a little hollow, turned to n. Breaks up the outline of dense foliage."""
    r = b.r; n = np.asarray(n, float); n /= np.linalg.norm(n) + 1e-9; u = np.cross((0, 0, 1.0), n); u /= np.linalg.norm(u) + 1e-9; v = np.cross(n, u); a0 = r.random() * 6.28; p = np.asarray(p, float); R = []
    for i in range(lobes * 2): a = a0 + math.pi * (i + (r.random() - .5) * .5) / lobes; q = size * ((.75 + .5 * r.random()) if i % 2 == 0 else (.34 + .16 * r.random())); R.append(p + (u * math.cos(a) + v * math.sin(a)) * q - n * q * .22)
    for a, c in zip(R, R[1:] + R[:1]): b.face((p, a, c), m)


def creeper(b, path, k, m, back, r=0.45, n=60, size=0.11, y=0.0, stem=None, thick=0.10, flower=None, share=0.0, wind=0.35):
    """Climbing plant on a wall. path: (x, z[, radius factor]) from the root to the tip; m: leaf material, back: dense surface under the
    leaves: one arched sheet whose rim is cut into leaves, wider and narrower as the plant goes, with loose sprays beside it."""
    P = np.array([(p[0], p[1], p[2] if len(p) > 2 else 1.0) for p in path], float); seg = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]; at = lambda t: np.array([np.interp(t * cum[-1], cum, P[:, i]) for i in range(3)]); L = cum[-1]; R = b.r
    if stem: b.tube([(x, y - .05 - .02 * math.sin(i * 2.1), z) for i, (x, z, _) in enumerate(P)], [stem * (1 - .7 * i / len(P)) for i in range(len(P))], k.bark, 5)
    N = max(4, int(L / max(.13, r * (.78 if b.eco else .42)))); ph = R.random(4) * 6.28; rows = []
    for i in range(N + 1):
        t = i / N; q = at(t); d = at(min(1, t + .03))[:2] - at(max(0, t - .03))[:2]; d /= np.linalg.norm(d) + 1e-9; e = np.array((d[1], -d[0])); end = min(1, .30 + 3.2 * min(t, 1 - t) * L / max(.5, r * 2)); s_ = t * L; row = []
        for sg in (-1, 1):
            w = r * q[2] * end * (.86 + .24 * math.sin(s_ * 3.1 + ph[0] + sg) + .16 * math.sin(s_ * 6.7 + ph[1] * sg)); j_ = 1.22 if (i + (sg > 0)) % 2 else .78; tip = w * j_ * (.88 + .24 * R.random()); sag = .5 * w * (j_ - .7) * R.random(); row.append((np.array((q[0], y - .012, q[1])) + np.array((e[0], 0, e[1])) * tip * sg - np.array((0, 0, sag)), np.array((q[0], y - thick * (.75 + .5 * R.random()), q[1])) + np.array((e[0], 0, e[1])) * w * .52 * sg))
        rows.append((row[0][0], row[0][1], np.array((q[0], y - thick * (1.05 + .6 * R.random()), q[1])), row[1][1], row[1][0]))
    sid = b._sid()
    for a, c in zip(rows, rows[1:]):
        for i in range(4):
            q = (a[i], a[i + 1], c[i + 1], c[i]); nn = np.cross(q[1] - q[0], q[3] - q[0]) + np.cross(q[3] - q[2], q[1] - q[2]); b.face(q if nn[1] < 0 else q[::-1], back, smooth=sid)
    pts = []
    for i in range(int(n * L * .85)):
        q = at(R.random()); a = R.random() * 2 * math.pi; d = math.sqrt(.25 + 1.15 * R.random()); rr = r * q[2]; pts.append((q[0] + math.cos(a) * rr * d, y - .03 - thick * (1.35 - .85 * min(1, d * d)) * (.8 + .5 * R.random()), q[1] + math.sin(a) * rr * d))
    with b.moving(wind=wind):
        leaves(b, pts, m, size, flower=flower, share=share)
        for i in range(int(L / max(.35, r * 1.2))): q = at(R.random()); a = R.random() * 6.28; rr = r * q[2]; tuft(b, (q[0] + math.cos(a) * rr * .95, y - .05 - .04 * R.random(), q[1] + math.sin(a) * rr * .95), (R.normal() * .2 - .15, -1, .25), min(.26, .55 * rr + .06) * (.55 if flower is not None else 1), back)


def bush(b, x, y, z, rx, ry, rz, k, m, back, n=70, size=0.12, seed=1, flower=None, share=0.0, wind=0.4, lump=5, seg=(8, 5)):
    """Round shrub or tree crown: a few dense lumps, sprays of leaves that break up their outline, loose leaves around them."""
    if b.eco: n = int(n * .6); size *= 1.22; lump = min(lump, 4)
    r = b.r; C_ = [(x, y, z, 0.74)] + [(x + rx * .64 * math.cos(a) * (0.75 + .45 * r.random()), y + ry * .5 * math.sin(a), z + rz * (r.random() * 1.15 - .42), .36 + .24 * r.random()) for a in np.linspace(0, 2 * math.pi, lump + 1)[:-1] + r.random()]; pts = []
    for i, c in enumerate(C_): b.blob(c[0], c[1], c[2], rx * c[3], ry * c[3], rz * c[3], back, seed * 10 + i, .45, *seg)
    def spot(q0, q1): c = C_[int(r.integers(len(C_)))]; d = r.normal(size=3); d[1] = -abs(d[1]) * .8; d /= np.linalg.norm(d); q = q0 + (q1 - q0) * r.random(); return np.array((c[0] + d[0] * rx * c[3] * q, c[1] + d[1] * ry * c[3] * q, c[2] + d[2] * rz * c[3] * q)), d
    for _ in range(int(n * .72)): pts.append(spot(*((.84, 1.06) if b.eco else (.95, 1.25)))[0])
    with b.moving(wind=wind):
        leaves(b, pts, m, size, spread_=.8, flower=flower, share=share)
        for _ in range(max(5, n // 6)): p, d = spot(.93, 1.08); tuft(b, p, d * .55 + np.array((-.45, -.75, .25)), min(size * 2.0, .42 * max(rx, rz)) * (.8 + .5 * r.random()), back)


def fern(b, x, y, z, k, m, n=9, L=0.42, seed=0):
    """Drooping fronds out of a joint in the wall."""
    r = b.r
    for i in range(n):
        a = math.pi * (0.08 + 0.84 * (i + r.random() * .6) / n); l = L * (.7 + .5 * r.random()); dx, up = math.cos(a), .25 + .5 * r.random(); P = [np.array((x + dx * l * t, y - l * .55 * t * (1.2 - .5 * abs(dx)), z + l * (up * t - 1.15 * t * t))) for t in (0, .35, .7, 1)]; w = (.02, .05, .045, .004)
        s = np.array((0.35 * (1 if dx < 0 else -1), -.1, .9)); s /= np.linalg.norm(s)
        for j in range(3): q = [P[j] - s * w[j], P[j + 1] - s * w[j + 1], P[j + 1] + s * w[j + 1], P[j] + s * w[j]]; b.face(q, m, [(0, j / 3), (0, (j + 1) / 3), (1, (j + 1) / 3), (1, j / 3)], flip=dx < 0)


def grass(b, x0, x1, y, z, m, n=20, h=0.22):
    """Weeds along a foot or an edge."""
    for i in range(n): x = x0 + (x1 - x0) * b.r.random(); q = h * (.5 + .8 * b.r.random()); d = b.r.normal() * .10; w = .016 + .014 * b.r.random(); b.face([(x - w, y - .02, z), (x + w, y - .02, z), (x + d, y - .05 - .08 * b.r.random(), z + q)], m, [(0, 0), (1, 0), (.5, 1)])


SOIL = S.flat('pot_soil', '#4a3a2c', .95, vary=.2)


def pot(b, x, y, z, k, m=None, s=1.0, kind='clay', leaf=None, flower=None, h=0.3, share=0.35):
    """Plant pot, or an old oil tin, with a plant."""
    if kind == 'tin': w = .11 * s; b.box(x - w, x + w, y - w, y + w, z, z + .30 * s, m, 'bu'); t = z + .30 * s
    else: b.lathe([(.085 * s, 0), (.12 * s, .19 * s), (.138 * s, .19 * s), (.138 * s, .235 * s), (.10 * s, .235 * s)], m or k.terra, 9, x, y, z); t = z + .23 * s; b.face([(x + .101 * s * math.cos(a), y + .101 * s * math.sin(a), z + .226 * s) for a in np.arange(9) * 2 * math.pi / 9], SOIL, rnd=.5)
    q = leaf or k.leafs[int(b.r.integers(2))]; r = b.r; n = int((16 * s + 8) * (.62 if b.eco else 1)); pts = []; b.blob(x, y, t + h * s * .42, .15 * s, .15 * s, h * s * .45, k.hedge, int(r.integers(99)), .5, 7, 5)
    for _ in range(n): d = r.normal(size=3); d[1] = -abs(d[1]) * .7; d /= np.linalg.norm(d); pts.append((x + d[0] * .15 * s, y + d[1] * .15 * s, t + h * s * .45 + d[2] * h * s * .48))
    with b.moving(wind=.25), both(b, only=k.flowers): leaves(b, pts, q, (.13 if b.eco else .11) * s, spread_=.9, flower=None if flower is None else k.flowers[flower], share=share)


EYE_CAT = S.flat('cat_eye', '#1d2a18', 0.15, dirt=0, spec=0.8)
NOSE_CAT = S.flat('cat_nose', '#c98078', 0.5, dirt=0)


def cat(b, x, y, z, m, rot=0, pose='sit', s=1.0, tail=1):
    """A street cat. rot 0: seen from its right side, looking to the right."""
    with b.at(x=x, y=y, z=z, rot=rot, scale=s):
        if pose == 'sit': body_ = [(-.10, 0, .02), (-.095, 0, .09), (-.05, 0, .19), (.02, 0, .28), (.05, 0, .33)]; rad = [.05, .105, .095, .07, .045]; hd = (.085, 0, .39); legs = [((.03, .035, .20), (.075, .035, .0)), ((.03, -.035, .20), (.075, -.035, .0))]; t = [(-.15, 0, .04), (-.22, -.05, .03), (-.20, -.13, .03), (-.10, -.15, .03), (-.02, -.13, .03)]
        elif pose == 'loaf': body_ = [(-.20, 0, .07), (-.16, 0, .095), (-.06, 0, .115), (.06, 0, .11), (.13, 0, .125), (.16, 0, .16)]; rad = [.045, .092, .108, .095, .072, .045]; hd = (.185, 0, .205); legs = []; t = [(-.20, 0, .05), (-.24, -.08, .03), (-.16, -.13, .03), (-.02, -.13, .03)]
        else: body_ = [(-.22, 0, .22), (-.16, 0, .24), (0, 0, .235), (.14, 0, .25), (.20, 0, .28)]; rad = [.03, .075, .075, .07, .045]; hd = (.27, 0, .33); legs = [((-.15, .03, .2), (-.17, .03, 0)), ((-.13, -.03, .2), (-.10, -.03, 0)), ((.13, .03, .2), (.16, .03, 0)), ((.12, -.03, .2), (.08, -.03, 0))]; t = [(-.22, 0, .25), (-.30, 0, .33), (-.33, 0, .46), (-.29, 0, .56)]
        b.tube(body_, rad, m, 9, caps=True); b.blob(*hd, .066, .064, .058, m, 1, .0, 8, 6); [b.blob(hd[0] + .050, sy * .026, hd[2] + .012, .013, .012, .014, EYE_CAT, 1, 0, 5, 3) for sy in (-1, 1)]; b.blob(hd[0] + .079, 0, hd[2] - .008, .007, .009, .006, NOSE_CAT, 1, 0, 5, 3); b.blob(hd[0] + .052, hd[1], hd[2] - .018, .028, .030, .022, m, 1, 0, 6, 4)
        for sy in (-1, 1):                                                      # ears: little pyramids
            with b.at(x=hd[0] - .004, y=sy * .036, z=hd[2] + .036, rx=-12 * sy, rot=45): b.lathe([(.030, 0), (.002, .062)], m, 4)
        for a, c in legs: b.tube([a, c], [.030, .021], m, 5, caps=True)
        b.tube(t, [.022, .020, .019, .017, .012][:len(t)], m, 5, caps=True)


def gull(b, x, y, z, k, rot=0, s=1.0):
    """Herring gull standing, looking to the right (rot 0)."""
    w, g, o = k.white, k.gullgrey, k.beak
    with b.at(x=x, y=y, z=z, rot=rot, scale=s):
        b.tube([(-.24, 0, .17), (-.16, 0, .19), (0, 0, .21), (.11, 0, .25), (.16, 0, .31), (.175, 0, .35)], [.02, .055, .085, .075, .045, .036], w, 8, caps=True); b.blob(.19, 0, .375, .048, .038, .038, w, 1, 0, 7, 5); b.tube([(.225, 0, .37), (.29, 0, .355)], [.013, .005], o, 5, caps=True)
        for sy in (-1, 1): b.face([(.08, sy * .083, .27), (.02, sy * .098, .17), (-.20, sy * .06, .16), (-.34, sy * .025, .185), (-.12, sy * .062, .27)], g, flip=sy > 0); b.tube([(.0, sy * .03, .14), (.01, sy * .03, 0)], .009, o, 4)


# ==================================================================================================== shop goods, signs, lamps
def room(b, x0, x1, z0, z1, y0, y1, floor, wall, ceil=None, side=None):
    """Inside of a shop that is open to the street."""
    side = side or wall; b.quad((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), floor); b.quad((x0, y1, z1), (x1, y1, z1), (x1, y0, z1), (x0, y0, z1), ceil or wall); b.quad((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1), wall); b.quad((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1), side); b.quad((x1, y1, z0), (x1, y0, z0), (x1, y0, z1), (x1, y1, z1), side)


def shelf(b, x0, x1, y, z, d, m, t=0.03): b.box(x0, x1, y - d, y, z - t, z, m, 'b')


def bottles(b, x0, x1, y, z, mats, h=(.16, .30), gap=0.13, n=4):
    """A row of bottles, jars and tins on a shelf."""
    x = x0 + gap * .5; r = b.r
    while x < x1 - gap * .3:
        m = mats[int(r.integers(len(mats)))]; hh = h[0] + (h[1] - h[0]) * r.random(); w = gap * (.30 + .14 * r.random()); kind = r.integers(3)
        if kind == 0: b.lathe([(w, 0), (w, hh * .6), (w * .35, hh * .78), (w * .35, hh)], m, n, x, y, z, 180, 360)
        elif kind == 1: b.lathe([(w * 1.05, 0), (w * 1.05, hh * .72), (0, hh * .74)], m, n, x, y, z, 180, 360)
        else: b.box(x - w, x + w, y - w, y + w, z, z + hh * .8, m, 'bu')
        x += gap * (.85 + .35 * r.random())


def crate(b, x, y, z, k, m, w=0.52, d=0.36, h=0.20, tilt=0.0, rot=0, dome=0.09, balls=2, size=0.045, wood=None):
    """Wooden fruit crate, heaped. Its front lower left corner stands at (x, y, z); tilt: degrees towards the street."""
    wd = wood or CRATE; r = b.r
    with b.at(x=x, y=y, z=z, rot=rot):
        with b.at(rx=tilt):
            b.box(0, w, -.012, 0, 0, h, wd, 'bu'); b.quad((-.001, d, 0), (-.001, 0, 0), (-.001, 0, h), (-.001, d, h), wd); [b.box(px, px + .035, -.024, -.012, 0, h + .01, wd, 'bu') for px in (.0, w - .035)]
            g = lambda u, v: np.array((w * u, d * v, h * .82 + dome * (math.sin(math.pi * u) ** .6) * (math.sin(math.pi * v) ** .6) + .012 * math.sin(u * 23 + v * 9))); b.sheet(g, 4, 3, m)
            for _ in range(balls): p = g(.14 + .72 * r.random(), .05 + .5 * r.random()); b.blob(p[0], p[1], p[2] + size * .35, size, size, size * .92, m, 1, 0, 5, 3)


def _slats(q):
    """Rough boards with dark gaps (sides of the fruit crates)."""
    v = (q.v / .062) % 1; e = step(np.minimum(v, 1 - v) * .062, .004, .009); r = rand(np.floor(q.v / .062), (q.rnd * 99).astype(int)); n = fbm(xy(q.u * 6, q.v * 90, q.rnd * 30), 1, 3, .6, 5); return dict(c=sc(mix(C('#8a6a44'), C('#d0ab78'), np.clip(r * .7 + n * .5 - .1, 0, 1)), .12 + .88 * e), h=e * .01, paint=0.0, rough=.85)


CRATE = wide(Mat('crate', _slats, avg='#a5835a', rough=.85, spec=.2), 1.2)


def lampshade(b, x, y, z, k, drop=0.7, kind=0, m=None, r=0.16, power=0.45):
    """Hanging lamp: cord, shade and glowing bulb; z = lower edge of the shade."""
    m = m or k.iron; b.tube([(x, y, z + r * 1.1), (x, y, z + drop)], .008, k.dark, 3)
    if kind == 0: b.lathe([(r, 0), (r * .92, r * .25), (r * .45, r * .75), (r * .18, r * .95), (r * .12, r * 1.2)], m, 9, x, y, z); b.lathe([(r * .1, r * .9), (r * .85, r * .06)], k.white, 9, x, y, z)
    elif kind == 1: b.lathe([(r * .25, -r * .5), (r * .8, -r * .15), (r, r * .35), (r * .8, r * .85), (r * .3, r * 1.15)], m, 8, x, y, z)
    else: b.lathe([(r * .55, -.02), (r * .62, r * .5), (r * .5, r * 1.1), (r * .1, r * 1.3)], m, 8, x, y, z)
    b.blob(x, y, z + (.02 if kind == 0 else -r * .5), .045, .045, .05, k.bulb, 1, 0, 6, 4); b.light(x, y, z - .10 - (r * .6 if kind == 1 else 0), '#ffc98a', power * (1 + 2 * k.lit), .06)


def blade(b, x, y, z, w, h, art_, k, t=0.05, arm=True, shape='rect'):
    """Sign that sticks out from the wall, readable from the left (its picture shows on the left side). (x, z): upper wall corner."""
    if arm: b.tube([(x, y, z + .06), (x, y - w - .16, z + .06)], .014, k.iron, 5); b.tube([(x, y - .02, z - .22), (x, y - .30, z + .05)], .010, k.iron, 4); [b.tube([(x, yy, z + .06), (x, yy, z)], .006, k.iron, 3) for yy in (y - .16, y - w - .04)]
    ya, yb = y - .10, y - .10 - w
    if shape == 'rect': b.box(x - t / 2, x + t / 2, yb, ya, z - h, z, k.dark, 'l'); b.quad((x - t / 2, ya, z - h), (x - t / 2, yb, z - h), (x - t / 2, yb, z), (x - t / 2, ya, z), art_)
    else:
        c = (ya + yb) / 2; q = [(c + w / 2 * math.cos(a), z - h / 2 + h / 2 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 21)[:-1]]; b.prism(q, x - t / 2, x + t / 2, k.dark, 'x', 'near'); b.face([(x - t / 2, *p) for p in q[::-1]], art_, [((ya - p[0]) / w, (p[1] - z + h) / h) for p in q[::-1]])


def board(b, x0, x1, z0, z1, y, art_, m=None, t=0.04, frame=0.0):
    """Sign board on the wall."""
    if m is not None: b.box(x0 - frame, x1 + frame, y - t, y, z0 - frame, z1 + frame, m, 'b')
    b.quad((x0, y - t - .004, z0), (x1, y - t - .004, z0), (x1, y - t - .004, z1), (x0, y - t - .004, z1), art_)


def sign(name, lines, w, h, bg='#1f4f46', fg='#f3ead6', px=150, border=None, font='BarlowCondensed-700', deco=None, age=0.35, emit=0.0):
    """Painted sign. lines: (text, height share, y share[, colour[, font]]), y share from the top."""
    W, Hh = int(w * px), int(h * px); im = canvas(W, Hh, bg)
    if border:
        from PIL import ImageDraw
        d = ImageDraw.Draw(im); t = max(2, int(px * .02)); g = int(px * .035); d.rounded_rectangle((g, g, W - g - 1, Hh - g - 1), radius=int(px * .06), outline=border, width=t)
    if deco: deco(im)
    for l in lines: write(im, l[0], (W / 2, Hh * l[2]), int(Hh * l[1]), l[3] if len(l) > 3 and l[3] else fg, l[4] if len(l) > 4 else font, max_width=W * .86)
    return wide(S.printed(name, art(im), age, 0.45, emit), 1.7)


def meter(b, x, z, k, y=0.0): b.bevbox(x, x + .34, y - .16, y, z, z + .44, k.white, .012, 'b'); b.box(x + .05, x + .29, y - .166, y - .16, z + .20, z + .38, k.dark, 'b'); b.tube([(x + .17, y - .07, z), (x + .17, y - .07, z - .5)], .018, k.gas, 5)


def plate_no(b, x, z, no, k, y=0.0, w=0.24, h=0.16): im = canvas(120, 80, '#20498c'); write(im, str(no), (60, 40), 62, '#ffffff'); b.box(x, x + w, y - .012, y, z, z + h, k.white, 'b'); b.quad((x + .01, y - .014, z + .01), (x + w - .01, y - .014, z + .01), (x + w - .01, y - .014, z + h - .01), (x + .01, y - .014, z + h - .01), wide(S.printed(f'no{no}', art(im), .1, .3), 1.8))


def nazar(b, x, z, k, y=0.0, r=0.07):
    """Blue glass bead against the evil eye."""
    b.tube([(x, y - .02, z + r + .10), (x, y - .02, z)], .005, k.dark, 3)
    for i, (q, m) in enumerate(((1, k.nz1), (.62, k.white), (.42, k.nz2), (.2, k.dark))): b.face([(x + r * q * math.cos(a), y - .03 - .004 * i, z + r * q * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 13)[:-1]], m)


# ==================================================================================================== pictures: murals, graffiti, kilims
def spline(P, n=14, closed=True):
    """Smooth curve through points (Catmull-Rom)."""
    P = np.asarray(P, float); m = len(P); out = []; g = (lambda i: P[i % m]) if closed else (lambda i: P[min(max(i, 0), m - 1)])
    for i in range(m if closed else m - 1):
        a, b_, c, d = g(i - 1), g(i), g(i + 1), g(i + 2)
        for t in np.arange(n) / n: out.append(.5 * ((2 * b_) + (c - a) * t + (2 * a - 5 * b_ + 4 * c - d) * t * t + (3 * b_ - a - 3 * c + d) * t ** 3))
    return out + ([] if closed else [P[-1]])


class Pen:
    """Drawing board: coordinates 0 … w, 0 … h (y downwards), three times supersampled."""
    def __init__(s, w, h, px, bg=None):
        from PIL import ImageDraw
        s.k = px * 2; s.w, s.h = w, h; s.im = canvas(int(w * s.k), int(h * s.k), bg); s.d = ImageDraw.Draw(s.im)
    def p(s, P): return [(float(x) * s.k, float(y) * s.k) for x, y in P]
    def fill(s, P, c, line=None, lw=.03, curve=True):
        q = s.p(spline(P) if curve else P); s.d.polygon(q, fill=c)
        if line: s.d.line(q + q[:2], fill=line, width=max(1, int(lw * s.k)), joint='curve')
        return s
    def line(s, P, c, lw=.03, curve=True):
        q = s.p(spline(P, closed=False) if curve else P); r = lw * s.k / 2; s.d.line(q, fill=c, width=max(1, int(lw * s.k)), joint='curve')
        for x, y in (q[0], q[-1]): s.d.ellipse((x - r, y - r, x + r, y + r), fill=c)
        return s
    def oval(s, x, y, rx, ry, c, line=None, lw=.03): s.d.ellipse((*s.p([(x - rx, y - ry)])[0], *s.p([(x + rx, y + ry)])[0]), fill=c, outline=line, width=max(1, int(lw * s.k)) if line else 0); return s
    def out(s): from PIL import Image; return s.im.resize((s.im.width // 2, s.im.height // 2), Image.LANCZOS)


def ragged(im, seed=1, edge=0.06, drips=0):
    """Uneven, rolled-on edges of a wall painting."""
    a = np.asarray(im.convert('RGBA')).copy(); h, w = a.shape[:2]; yy, xx = np.mgrid[0:h, 0:w]; u, v = (xx + .5) / w, (yy + .5) / h; n = fbm(np.column_stack([u.ravel() * 9, v.ravel() * 9 * h / w]).astype(np.float32), 1, 5, .62, seed).reshape(h, w); d = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v) * h / w); a[..., 3] = (a[..., 3] * step(d + (n - .5) * edge * 1.6, edge * .35, edge * .5)).astype(np.uint8)
    from PIL import Image
    return Image.fromarray(a)


def mural_cat(px=110):
    """A tabby as tall as the house looks down the street; a gull with a simit sits on its head. Drawn narrow: the wall is seen from the side."""
    W, H_ = 4.4, 9.0; s = Pen(W, H_, px, '#e8dcc0'); O, D, L, K_ = '#d98a3d', '#a95a24', '#f3e6cf', '#2c2a30'
    s.fill([(0, 0), (W, 0), (W, 5.6), (0, 5.6)], '#7fb3b8', curve=False); s.oval(2.45, 2.75, 1.75, 1.75, '#f0c05a'); s.oval(2.45, 2.75, 1.45, 1.45, '#f4d07c')
    for i, (y, c) in enumerate(((5.2, '#3f7f8c'), (5.75, '#2f6877'), (6.35, '#25566a'), (7.05, '#1d465c'))):       # waves
        P = [(-.3, y)]
        for j in range(8): x = -.3 + j * .72 + (i % 2) * .36; P += [(x + .18, y - .16), (x + .40, y - .02), (x + .30, y + .10)]
        s.fill(spline(P + [(W + .5, y)], closed=False) + [(W + .5, H_), (-.4, H_)], c, curve=False); s.line([(p[0], p[1] + .13) for p in spline(P, closed=False)], '#e9efe6' if i == 0 else '#8fc0c2', .035, False)
    # tail, body, legs
    s.line([(3.35, 8.1), (4.05, 7.7), (4.05, 6.7), (3.65, 6.1), (3.75, 5.5)], K_, .50); s.line([(3.35, 8.1), (4.05, 7.7), (4.05, 6.7), (3.65, 6.1), (3.75, 5.5)], O, .40)
    for a, c in (((3.88, 6.95), (4.22, 6.75)), ((3.62, 6.35), (3.95, 6.20)), ((3.52, 5.85), (3.88, 5.78))): s.line([a, c], D, .13)
    body_ = [(1.55, 3.9), (1.10, 4.9), (.72, 6.1), (.50, 7.3), (.62, 8.35), (1.2, 8.72), (2.2, 8.75), (3.2, 8.72), (3.72, 8.3), (3.78, 7.2), (3.45, 6.0), (3.05, 4.9), (2.75, 3.9)]; s.fill(body_, O, K_, .09)
    s.fill([(1.72, 4.25), (1.55, 5.2), (1.62, 6.3), (1.95, 7.1), (2.35, 7.1), (2.65, 6.3), (2.70, 5.2), (2.50, 4.25)], L)
    for y, dx in ((5.0, .52), (5.6, .60), (6.25, .62), (6.95, .55), (7.65, .45)):
        t = (y - 4) / 5; xl, xr = 1.22 - t * .85, 2.98 + t * .85; s.fill([(xl - .05, y), (xl + dx * .5, y + .02), (xl + dx, y + .20), (xl + dx * .5, y + .22), (xl - .08, y + .24)], D); s.fill([(xr + .05, y), (xr - dx * .5, y + .02), (xr - dx, y + .20), (xr - dx * .5, y + .22), (xr + .08, y + .24)], D)
    for x, sg in ((1.62, -1), (2.62, 1)): s.fill([(x - .30, 6.5), (x - .33, 7.6), (x - .40, 8.5), (x - .30, 8.82), (x + .05, 8.88), (x + .34, 8.80), (x + .30, 8.4), (x + .27, 7.5), (x + .24, 6.5)], O, K_, .075); s.fill([(x - .37, 8.45), (x - .30, 8.80), (x + .05, 8.85), (x + .32, 8.76), (x + .29, 8.42), (x, 8.34)], L); [s.line([(x + d, 8.62), (x + d, 8.82)], K_, .035) for d in (-.12, .10)]
    # head
    for sg in (-1, 1): X = lambda x: 2.15 + sg * x; s.fill([(X(.42), 2.35), (X(.98), 1.30), (X(1.12), 1.32), (X(1.22), 2.75)], O, K_, .09, False); s.fill([(X(.62), 2.25), (X(.98), 1.62), (X(1.08), 2.5)], '#e7a48c', None, 0, False)
    s.fill([(2.15, 1.98), (1.45, 2.08), (.98, 2.55), (.82, 3.20), (1.05, 3.82), (1.62, 4.22), (2.15, 4.32), (2.68, 4.22), (3.25, 3.82), (3.48, 3.20), (3.32, 2.55), (2.85, 2.08)], O, K_, .09)
    s.fill([(2.15, 3.05), (1.78, 3.35), (1.30, 3.62), (1.42, 3.95), (1.80, 4.14), (2.15, 4.20), (2.50, 4.14), (2.88, 3.95), (3.00, 3.62), (2.52, 3.35)], L)
    for x in (-.30, 0, .30): s.fill([(2.15 + x - .075, 2.06), (2.15 + x + .075, 2.06), (2.15 + x * .8 + .03, 2.62), (2.15 + x * .8 - .03, 2.62)], D)
    for sg in (-1, 1):
        X = lambda x: 2.15 + sg * x
        for y in (3.05, 3.38): s.fill([(X(1.30), y), (X(.98), y + .05), (X(.80), y + .14), (X(1.0), y + .16), (X(1.28), y + .13)], D)
        s.oval(X(.56), 3.02, .33, .30, K_); s.oval(X(.56), 3.03, .27, .245, '#cfd76a'); s.oval(X(.50), 3.03, .085, .225, K_); s.oval(X(.44), 2.92, .05, .055, '#ffffff'); [s.line([(X(.42), 3.68 + d * .12), (X(1.05), 3.60 + d * .22), (X(1.62), 3.55 + d * .30)], '#fbf6ea', .028) for d in (0, 1, 2)]
    s.fill([(2.00, 3.42), (2.30, 3.42), (2.15, 3.60)], '#c9604f'); s.line([(2.15, 3.60), (2.15, 3.74), (1.98, 3.86), (1.80, 3.80)], K_, .045); s.line([(2.15, 3.74), (2.32, 3.86), (2.50, 3.80)], K_, .045)
    s.line([(1.42, 4.20), (1.80, 4.42), (2.15, 4.48), (2.50, 4.42), (2.88, 4.20)], '#b5332c', .13)                                                                        # collar with the glass bead
    for r, c in ((.24, '#1f3f9a'), (.155, '#ffffff'), (.105, '#6fb6df'), (.05, K_)): s.oval(2.15, 4.66, r, r, c)
    # gull with a simit
    s.fill([(1.62, 1.98), (1.35, 1.62), (1.55, 1.30), (2.05, 1.18), (2.45, .92), (2.62, .62), (2.92, .55), (3.05, .78), (2.98, 1.10), (2.85, 1.50), (2.45, 1.80), (2.05, 1.92)], '#fbf8f0', K_, .06); s.fill([(1.10, 1.58), (1.55, 1.32), (2.15, 1.30), (2.42, 1.42), (2.05, 1.66), (1.55, 1.72)], '#8f9aa5', K_, .05); s.fill([(1.10, 1.58), (1.38, 1.44), (1.52, 1.62), (1.32, 1.70)], K_); s.fill([(3.00, .70), (3.48, .80), (3.42, .92), (2.98, .92)], '#e9a02f', K_, .04); s.oval(2.80, .74, .045, .05, K_); [s.line([(x, 1.84), (x + .02, 2.12)], '#e9a02f', .06, False) for x in (2.02, 2.28)]
    for r, c, w in ((.26, K_, .20), (.26, '#c98338', .13)):
        s.line([(3.40 + r * math.cos(a), 1.16 + r * 1.1 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)], c, w, False)
    for a in np.linspace(0, 6.1, 9): s.oval(3.40 + .26 * math.cos(a), 1.16 + .285 * math.sin(a), .018, .018, '#f4e3b8')
    return ragged(s.out(), 5, .05)


def graffiti(text, w, h, fills=('#f08a3c', '#e2487a'), line='#20202a', glow='#f4efe2', px=130, tag=None, seed=1, slant=1):
    """Sprayed lettering with outline, block shadow, highlights and drips."""
    from PIL import Image, ImageDraw, ImageFilter
    W, H_ = int(w * px), int(h * px); r = np.random.default_rng(seed); font = 'BarlowCondensed-800i' if slant else 'BarlowCondensed-700'; from lettering import width
    size = int(min(H_ * .86, H_ * .86 * W * .86 / max(1, width(text, int(H_ * .86), font)))); m = canvas(W, H_); write(m, text, (W / 2, H_ * .50), size, '#ffffff', font, 'mm'); M = np.asarray(m)[..., 3].astype(np.float32) / 255; from scipy import ndimage as nd
    yy, xx = np.mgrid[0:H_, 0:W].astype(np.float32); wob = [(fbm(np.column_stack([xx.ravel() / W * 5, yy.ravel() / W * 5]).astype(np.float32), 1, 3, .5, seed + i).reshape(H_, W) - .5) * px * .22 for i in (1, 2)]; M = nd.map_coordinates(M, [yy + wob[0], xx + wob[1]], order=1); fat = lambda q: nd.distance_transform_edt(M < .5) < q; o1, o2 = fat(px * .045), fat(px * .10); sh = np.zeros_like(o1)
    for i in range(int(px * .13)): sh |= np.roll(np.roll(o1, i, 0), -i, 1)
    a, b_ = np.array(_rgb(fills[0])), np.array(_rgb(fills[1])); t = np.clip((yy / H_ - .18) / .64 + wob[0] / px * .8, 0, 1)[..., None]; C_ = np.zeros((H_, W, 4), np.float32); put = lambda k, c: C_.__setitem__(k, (*c, 1.0) if len(np.shape(c)) == 1 else c)
    put(fat(px * .17) | (nd.distance_transform_edt(~sh) < px * .06), _rgb(glow)); put(sh | o2, _rgb(line)); inner = M > .5; G = np.dstack([a + (b_ - a) * t, np.ones((H_, W, 1))]).astype(np.float32); C_[inner] = G[inner]; hi = inner & ~np.roll(np.roll(inner, int(px * .05), 0), int(px * .035), 1); C_[hi] = (*_rgb('#fff3d6'), 1); im = Image.fromarray((C_ * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for _ in range(9): x = int(W * r.uniform(.12, .88)); ys = np.nonzero(C_[:, x, 3] > 0)[0]; (d.line((x, ys[-1] - 2, x, min(H_ - 1, ys[-1] + int(px * r.uniform(.06, .30)))), fill=line, width=max(2, int(px * .016))) if len(ys) else None)
    for _ in range(5): x, y, q = W * r.uniform(.06, .94), H_ * r.uniform(.08, .9), px * r.uniform(.03, .07); d.ellipse((x - q, y - q, x + q, y + q), fill=fills[int(r.integers(2))], outline=line, width=2)
    if tag: write(im, tag, (W * .86, H_ * .93), int(px * .20), line, font)
    return im


def _rgb(c): c = c.lstrip('#'); return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


def rider(px=150, c='#22242b', w=2.4, h=1.7, trail='#c8452f'):
    """Stencil: somebody flies down a flight of stairs on a mountain bike."""
    s = Pen(w, h, px); wh = ((.62, 1.02), (1.52, .80)); R_ = .27
    for x, y in wh: s.oval(x, y, R_, R_, None, c, .055); s.oval(x, y, .045, .045, c); [s.line([(x, y), (x + R_ * math.cos(a), y + R_ * math.sin(a))], c, .010, False) for a in np.linspace(0, 6.28, 9)]
    bb = (1.00, .93); hd_ = (1.36, .52); st = (.86, .58); s.line([wh[0], bb], c, .045, False); s.line([wh[0], (.90, .66)], c, .035, False); s.line([bb, (.88, .62)], c, .045, False); s.line([bb, (1.33, .60)], c, .06, False); s.line([(.88, .64), (1.30, .55)], c, .045, False); s.line([hd_, wh[1]], c, .05, False); s.line([(1.27, .46), (1.42, .43)], c, .045, False); s.line([(.76, .57), (.96, .55)], c, .055, False)
    s.line([(.72, .40), (.98, .58), (1.02, .80), (.96, .95)], c, .13); s.line([(.90, .97), (1.10, .93)], c, .06, False); s.fill([(.58, .34), (.70, .22), (1.00, .10), (1.14, .14), (1.10, .28), (.86, .42), (.70, .50)], c); s.line([(1.08, .19), (1.17, .33), (1.34, .43)], c, .09); s.oval(1.24, .10, .105, .095, c); s.fill([(1.26, .02), (1.42, .06), (1.40, .11), (1.28, .11)], c, curve=False)
    for i, (x, y, l) in enumerate(((.10, .62, .30), (.02, .80, .26), (.12, .98, .18))): s.line([(x, y), (x + l, y - .05)], trail, .035, False)
    x, y = .55, 1.38; P = [(x, y)]
    for i in range(6): P += [(x + .28, y), (x + .28, y + .06 * (1.0))]; x += .28; y += .055
    s.line([(p[0], p[1] + (p[0] - .55) * .10) for p in P], trail, .05, False); return s.out()


def kilim(seed=1, cols=('#8f2f2a', '#22384f', '#e0c48a', '#3f6a5a', '#efe4cd'), w=90, h=150):
    """Woven rug: borders and rows of hooked lozenges, one pixel per knot."""
    r = np.random.default_rng(seed); C_ = [np.array(_rgb(c)) * 255 for c in cols]; a = np.zeros((h, w, 4), np.uint8); a[..., 3] = 255; yy, xx = np.mgrid[0:h, 0:w]; X = np.abs(xx - w / 2 + .5); a[..., :3] = C_[0]; n = 3; ph = h / n
    for i in range(n): Y = np.abs(yy - (i + .5) * ph); d = np.floor(X * 1.0 + Y * 1.25); R_ = ph * .60; [a[..., :3].__setitem__((d < R_ - k * 6) & (np.abs(yy - (i + .5) * ph) < ph / 2), C_[(k * 2 + i + 1) % 5]) for k in range(5)]
    e = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)); a[e < 12, :3] = C_[1]; tri = ((xx + yy) // 4 % 2 == 0) & (e < 9) & (e > 3); a[tri, :3] = C_[2]; a[(e >= 12) & (e < 14), :3] = C_[4]; a[e < 2, :3] = C_[4]; n_ = r.normal(0, 7, (h, w, 1)); a[..., :3] = np.clip(a[..., :3] + n_, 0, 255); from PIL import Image
    return Image.fromarray(a).resize((w * 4, h * 4), Image.NEAREST)


_GLASS = []
def looking_glass():
    """Mirror: the sky and the pastel fronts across the street, out of focus, with two streaks of light."""
    if not _GLASS:
        from PIL import ImageFilter
        s = Pen(3, 4, 70, '#b9d0dc'); s.fill([(0, 0), (3, 0), (3, .7), (0, .5)], '#9fc0d6', curve=False); x = 0
        for w, h, c in ((.85, 2.75, '#b39a86'), (.70, 2.2, '#9fae9f'), (.80, 2.95, '#c4b097'), (.75, 2.4, '#94a2ae')):
            s.fill([(x, 4 - h), (x + w, 4 - h), (x + w, 4), (x, 4)], c, curve=False); [s.fill([(x + u, 4 - h + v), (x + u + .17, 4 - h + v), (x + u + .17, 4 - h + v + .32), (x + u, 4 - h + v + .32)], '#5f6a70', curve=False) for u in (.16, .50) for v in (.30, 1.0, 1.7)]; x += w
        im = s.out().filter(ImageFilter.GaussianBlur(5)); from PIL import Image, ImageDraw
        o = Image.new('RGBA', im.size); d = ImageDraw.Draw(o); W, H_ = im.size; [d.polygon([(W * a, 0), (W * c, 0), (W * (c - .55), H_), (W * (a - .55), H_)], fill=(255, 255, 255, 62)) for a, c in ((.45, .66), (.74, .80), (1.15, 1.42))]; _GLASS.append(S.printed('mirror', art(Image.alpha_composite(im.convert('RGBA'), o)), .05, .12))
    return _GLASS[0]


def pegboard(px=170):
    """Tool wall of a bicycle workshop: spanners, pliers, chainrings, a pump, a chain."""
    s = Pen(2.4, 1.2, px, '#40606e'); st, dk, rd, yl = '#c9ced0', '#23282b', '#c0392f', '#e3ac35'
    for i in range(24):
        for j in range(12): s.oval(.05 + i * .1, .05 + j * .1, .008, .008, '#2f4955')
    for i in range(7): x, l = .16 + i * .105, .30 + i * .035; s.line([(x, .16), (x, .16 + l)], st, .030, False); s.oval(x, .15, .034, .034, st); s.oval(x, .15, .014, .014, '#40606e'); s.oval(x, .16 + l, .038, .038, st); s.fill([(x - .016, .17 + l), (x + .016, .17 + l), (x + .016, .23 + l), (x - .016, .23 + l)], '#40606e', curve=False)
    for x, r, n in ((1.12, .15, 24), (1.42, .11, 18), (1.66, .085, 14)): s.fill([(x + (r + (.014 if i % 2 else 0)) * math.cos(math.pi * i / n), .28 + (r + (.014 if i % 2 else 0)) * math.sin(math.pi * i / n)) for i in range(2 * n)], st, curve=False); s.oval(x, .28, r * .72, r * .72, '#40606e'); [s.line([(x, .28), (x + r * .8 * math.cos(a), .28 + r * .8 * math.sin(a))], st, .022, False) for a in np.linspace(0, 5.03, 5)]; s.oval(x, .28, .03, .03, dk)
    for i, c in enumerate((rd, yl, rd, dk, yl)): x = 1.02 + i * .10; s.line([(x, .56), (x, .72)], c, .042, False); s.line([(x, .72), (x, .96)], st, .016, False)
    for x, c in ((1.62, rd), (1.84, yl)): s.line([(x - .05, .98), (x + .015, .68), (x + .045, .56)], c, .034); s.line([(x + .06, .98), (x - .005, .68), (x - .04, .56)], c, .034); s.oval(x, .68, .028, .028, st)
    s.line([(1.98, .14), (1.94, .42), (2.00, .70), (2.06, .42), (2.02, .14)], dk, .034); s.line([(1.98, .14), (1.94, .42), (2.00, .70), (2.06, .42), (2.02, .14)], '#8d9498', .010); s.line([(2.24, .12), (2.24, .82)], rd, .070, False); s.line([(2.14, .10), (2.34, .10)], dk, .045, False); s.line([(2.24, .82), (2.24, 1.02)], st, .025, False); s.line([(.14, 1.02), (.78, 1.02)], yl, .050, False); s.line([(.14, 1.09), (.78, 1.09)], dk, .012, False); return s.out()


def tyre(b, x, y, z, m, r=0.33, t=0.045, n=12):
    """Tyre lying flat."""
    b.lathe([(r - t * .5, 0), (r, t * .7), (r, t * 1.5), (r - t * .5, t * 2.2), (r - t * 1.6, t * 1.6)], m, n, x, y, z)


# ==================================================================================================== furniture and curiosities
def chair(b, x, y, z, m, rot=0, s=1.0, tilt=0.0):
    """Plain wooden coffee-house chair; rot 0: its back to the wall, looking at the street."""
    with b.at(x=x, y=y, z=z, rot=rot, rx=tilt, scale=s):
        for px, py, hh in ((-.18, -.18, .44), (.15, -.18, .44), (-.18, .16, .86), (.15, .16, .86)): b.box(px, px + .035, py, py + .035, 0, hh, m, 'ut')
        b.bevbox(-.20, .20, -.21, .20, .43, .465, m, .01, ''); [b.box(-.15, .15, .165, .185, zz, zz + .06, m, 'lru') for zz in (.60, .78)]; b.box(-.17, .17, -.175, -.155, .20, .23, m, 'lrub'); b.box(-.175, -.155, -.15, .16, .24, .27, m, 'fb')


def table(b, x, y, z, m, leg, r=0.34, h=0.74, cups=2, k=None):
    b.lathe([(0, 0), (.20, 0), (.20, .025), (.03, .05), (.03, h - .03), (0, h - .03)][1:-1], leg, 6, x, y, z); b.lathe([(r, 0), (r, .03), (0, .03)], m, 12, x, y, z + h - .03); None if b.eco else b.lathe([(r, 0), (0, 0)], m, 12, x, y, z + h - .03)
    for i in range(cups): a = 2.2 + i * 2.4; px, py = x + r * .55 * math.cos(a), y + r * .55 * math.sin(a); b.lathe([(.055, .005), (.03, 0)], k.white, 6, px, py, z + h + .004); b.lathe([(.024, 0), (.031, .085), (0, .08)] if b.eco else [(.020, 0), (.032, .025), (.024, .05), (.032, .085), (0, .08)], k.tea, 5, px, py, z + h + .01)


def frame_pic(b, x, z, w, h, y, m, pic, t=0.05, tilt=0.0):
    """Framed picture or mirror on a wall. (x, z): lower left corner."""
    with b.at(x=x, y=y, z=z, ry=tilt):
        o = [(0, 0), (w, 0), (w, h), (0, h)]; i = [(t, t), (w - t, t), (w - t, h - t), (t, h - t)]
        for j in range(4): a, c = j, (j + 1) % 4; b.quad((o[a][0], -.03, o[a][1]), (o[c][0], -.03, o[c][1]), (i[c][0], -.045, i[c][1]), (i[a][0], -.045, i[a][1]), m)
        b.box(0, w, -.03, 0, 0, h, m, 'fb'); b.quad(*[(p[0], -.034, p[1]) for p in i], pic, .5)


def landscape(seed, w=60, h=44):
    """A little oil painting: hills, water, a sail."""
    r = np.random.default_rng(seed); s = Pen(6, 4.4, 24, ('#d9c79a', '#a9c2c9', '#e0b48a')[seed % 3]); s.oval(r.uniform(1, 5), 1.0, .4, .4, '#f3e2b0'); s.fill([(0, 2.2), (1.5, 1.5 + r.random() * .4), (3.2, 2.0), (4.6, 1.3 + r.random() * .5), (6, 1.9), (6.2, 3), (-.2, 3)], ('#6d7f63', '#56706f', '#7d6a55')[seed % 3]); s.fill([(0, 2.6), (6, 2.5), (6, 4.4), (0, 4.4)], ('#4f7f8c', '#7b8f5a', '#a8804c')[seed % 3], curve=False); x = r.uniform(1.5, 4.5); s.fill([(x, 1.9), (x + .7, 2.9), (x, 2.95)], '#f4eee0', curve=False); s.fill([(x - .5, 3.0), (x + .8, 3.0), (x + .5, 3.25), (x - .3, 3.25)], '#5b3a2a', curve=False); return s.out()


def gramophone(b, x, y, z, k, rot=0):
    with b.at(x=x, y=y, z=z, rot=rot):
        b.bevbox(-.20, .20, -.18, .18, 0, .20, k.wood, .015, 'bu'); b.lathe([(.16, 0), (.16, .015), (0, .015)], k.dark, 14, 0, 0, .20); b.tube([(.10, .10, .21), (.14, .14, .34), (.06, .10, .44), (-.02, .0, .46)], [.012, .014, .018, .028], k.brass, 6)
        with b.at(x=-.02, y=0, z=.46, rx=62, ry=-18): b.lathe([(.03, 0), (.05, .10), (.09, .20), (.17, .29), (.27, .34)], k.brass, 12); b.lathe([(.27, .34), (.165, .285), (.08, .19), (.03, .05)], k.brass, 12)


def radio(b, x, y, z, k, w=0.44, h=0.28): b.bevbox(x, x + w, y - .20, y, z, z + h, k.wood, .03, 'bu'); b.box(x + .04, x + w * .62, y - .205, y - .2, z + .05, z + h - .05, k.cream, 'b'); b.box(x + w * .68, x + w - .04, y - .205, y - .2, z + h * .5, z + h - .05, k.cream, 'b'); [b.box(q, q + .035, y - .22, y - .2, z + .05, z + .085, k.brass, 'b') for q in (x + w * .70, x + w * .84)]


def suitcase(b, x, y, z, k, m, w=0.62, d=0.36, h=0.19): b.bevbox(x, x + w, y - d, y, z, z + h, m, .025, 'u'); [b.box(q, q + .045, y - d - .006, y, z, z + h + .006, k.strap, 'bu') for q in (x + w * .2, x + w * .74)]; b.box(x + w * .42, x + w * .58, y - d - .03, y - d, z + h * .45, z + h * .6, k.strap, 'b')


def jug(b, x, y, z, m, s=1.0): b.lathe([(.07 * s, 0), (.115 * s, .06 * s), (.125 * s, .14 * s), (.06 * s, .26 * s), (.05 * s, .31 * s), (.075 * s, .36 * s), (.05 * s, .35 * s)], m, 10, x, y, z); b.tube([(x + .055 * s, y, z + .33 * s), (x + .15 * s, y, z + .30 * s), (x + .12 * s, y, z + .16 * s)], .011 * s, m, 4)


def standard_lamp(b, x, y, z, k, shade, h=1.5, r=0.22): b.lathe([(.14, 0), (.14, .03), (.02, .06), (.018, h - .1)], k.brass, 8, x, y, z); b.lathe([(r, h - .20), (r * .55, h + .12)], shade, 12, x, y, z); b.lathe([(r * .55, h + .12), (r * .98, h - .19)][::-1], shade, 12, x, y, z); b.light(x, y, z + h - .1, '#ffc98a', .25 * (1 + 2 * k.lit), .06)


def clock(b, x, z, y, k, r=0.16):
    with b.at(x=x, y=y, z=z, rx=90): b.lathe([(r * 1.18, 0), (r * 1.18, .04), (r, .055), (r, .035), (0, .035)], k.brass, 16); b.lathe([(r * .98, .037), (0, .037)], k.cream, 16)
    b.box(x - .008, x + .008, y - .045, y - .04, z, z + r * .75, k.dark, 'b')
    with b.at(x=x, y=y - .044, z=z, ry=62): b.box(-.007, .007, -.004, 0, 0, r * .55, k.dark, 'b')


def raceme(b, x, y, z, L, m):
    """Hanging flower cluster of a wisteria."""
    with b.moving(wind=lambda p: min(1.0, .25 + (z - p[2]) * 1.6)): b.tube([(x, y, z), (x + .01, y, z - L * .34), (x, y, z - L)], [.045, .090, .012], m, 4)


def pole(b, x, y, z, k, h=0.95, r=0.075):
    """Barber's pole."""
    def f(q): a = np.arctan2(q.y - y, q.x - x); t = ((a / (2 * math.pi) + (q.z - z) * 2.6) % 1) * 4; c = np.where((t < 1)[:, None], C('#c23a34'), np.where(((t >= 2) & (t < 3))[:, None], C('#2c5a9c'), C('#f2eee6'))); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=0.25)
    m = wide(Mat('pole', f, avg='#c9b0aa', rough=.25, spec=.6, coat=.6), 1.6); b.box(x - .04, x + .04, y, 0.0, z + .02, z + .10, k.iron, 'b'); b.box(x - .04, x + .04, y, 0.0, z + h - .10, z + h - .02, k.iron, 'b'); b.lathe([(r, .06), (r, h - .06)], m, 14, x, y, z); b.lathe([(0, -.10), (.05, -.08), (r * 1.25, 0), (r * 1.25, .06), (r, .07)], k.zinc, 12, x, y, z); b.lathe([(r, h - .07), (r * 1.25, h - .06), (r * 1.25, h), (.05, h + .07), (0, h + .12)], k.zinc, 12, x, y, z)


def umbrella(b, x, y, z, k, m, r=1.25, h=2.35):
    """Big parasol."""
    b.tube([(x, y, z), (x, y, z + h + .1)], .025, k.wood, 6); n = 8; c = (x, y, z + h + .12); R = [(x + r * math.cos(math.pi * 2 * (i + .5) / n), y + r * math.sin(math.pi * 2 * (i + .5) / n), z + h - .42) for i in range(n)]
    with both(b):
        for i in range(n):
            p, q = R[i], R[(i + 1) % n]; b.face([p, q, c], m, [((i % 2) * .5 + .05, 0), ((i % 2) * .5 + .45, 0), ((i % 2) * .5 + .25, 1)]); b.face([p, q, c], m, [((i % 2) * .5 + .05, 0), ((i % 2) * .5 + .45, 0), ((i % 2) * .5 + .25, 1)], flip=True); lo = [(v[0], v[1], v[2] - .16) for v in (p, q)]; b.face([lo[0], lo[1], q, p], m, [((i % 2) * .5 + .05, 0)] * 4)


def bulbs(b, p, q, k, n=7, sag=0.25, light=False):
    """String of light bulbs."""
    P = [np.array(p, float) + (np.array(q, float) - np.array(p, float)) * t - np.array((0, 0, sag * 4 * t * (1 - t))) for t in np.linspace(0, 1, n * 2 + 1)]; b.tube(P, .007, k.dark, 3)
    for v in P[1::2]: b.blob(v[0], v[1], v[2] - .07, .035, .035, .045, k.bulb, 1, 0, 5, 3)


def a_board(b, x, y, z, art_, k, w=0.48, h=0.84, rot=-12):
    """Folding pavement sign."""
    d = h * math.sin(math.radians(10))

    def inner(y):
        with own(b, 6): b.face([(-w / 2, y, 0), (w / 2, y, 0), (w / 2, y, h), (-w / 2, y, h)], k.wood, flip=y > 0)
    with b.at(x=x, y=y, z=z, rot=rot):
        with b.at(y=d, rx=10): b.box(-w / 2, w / 2, -.012, .012, 0, h, k.wood, 'uf'); inner(-.012)
        with b.at(y=-d, rx=-10): b.box(-w / 2, w / 2, -.012, .012, 0, h, k.wood, 'ub'); inner(.012); b.quad((-w / 2 + .035, -.016, .10), (w / 2 - .035, -.016, .10), (w / 2 - .035, -.016, h - .035), (-w / 2 + .035, -.016, h - .035), art_)


def chalk(name, title, lines, w=0.5, h=0.85, px=220):
    """Chalk board."""
    W, H_ = int(w * px), int(h * px); im = canvas(W, H_, '#2b312e'); write(im, title, (W / 2, H_ * .14), int(H_ * .15), '#f3ead6', max_width=W * .86)
    for i, t in enumerate(lines): write(im, t, (W / 2, H_ * (.34 + i * .58 / max(1, len(lines)))), int(H_ * .095), ('#f3ead6', '#e9c46a', '#a9d0c0', '#e8a79a')[i % 4], 'BarlowCondensed-600', max_width=W * .86)
    return wide(S.printed(name, art(im), .25, .8), 1.8)


def platform(b, w, out, z, m, top, x0=0.0, nose=0.03, fine=1.5, t=0.05):
    """Solid terrace in front of a house, down to 2.6 m below the street: top slab with a nose, fine masonry above, coarse below."""
    b.box(x0, w, -out, 0, -fine, z - t + .005, m, 'btu'); b.box(x0, w, -out, 0, -2.6, -fine, m, 'btu'); b.bevbox(x0 - nose, w + nose, -out - nose, 0, z - t, z, top, .014, 'b')


def wheel(b, x, y, z, r, k, tyre=None, rim=None, spokes=7, t=0.022, n=13, hub=True):
    """Bicycle wheel in the plane of the picture."""
    C_ = lambda q: [(x + q * math.cos(2 * math.pi * i / n), y, z + q * math.sin(2 * math.pi * i / n)) for i in range(n)]
    if tyre is not False: b.tube(C_(r), t, tyre or k.dark, 4, closed=True)
    b.tube(C_(r * .905), t * .55, rim or k.chrome, 3, closed=True)
    for i in range(spokes): a = 2 * math.pi * i / spokes + .2; b.tube([(x + .03 * math.cos(a + 1.2), y, z + .03 * math.sin(a + 1.2)), (x + r * .89 * math.cos(a), y, z + r * .89 * math.sin(a))], .0035, k.chrome, 3)
    if hub: b.tube([(x, y - .05, z), (x, y + .05, z)], .026, k.chrome, 6, caps=True)


def frame_mtb(b, x, y, z, k, m, s=1.0, fork=True, saddle=True):
    """Downhill frame seen from its right side; (x, z): axle of the rear wheel. → axle of the front wheel"""
    q = lambda u, v, d=0.0: (x + u * s, y + d, z + v * s); bb, hd, hb, st = (.43, .02), (1.03, .55), (1.07, .44), (.36, .40); b.tube([q(*bb), q(.80, .30), q(*hb)], .034 * s, m, 6); b.tube([q(.33, .28), q(.70, .43), q(*hd)], .026 * s, m, 6); b.tube([q(*bb), q(.35, .24), q(*st)], .024 * s, m, 6); b.tube([q(*hd), q(*hb)], .036 * s, m, 6)
    for d in (-.05, .05): b.tube([q(0, 0, d), q(.22, .06, d), q(.41, .10, d * .6)], .016 * s, m, 5); b.tube([q(0, 0, d), q(.20, .22, d), q(.35, .30, d * .5)], .013 * s, m, 5)
    b.tube([q(.35, .30), q(.55, .24)], .024 * s, k.spring, 6)
    if saddle: b.tube([q(*st), q(.33, .52)], .014 * s, k.chrome, 5); b.box(x + .20 * s, x + .47 * s, y - .05 * s, y + .05 * s, z + .52 * s, z + .56 * s, k.dark)
    if fork: [b.tube([q(1.05, .58, d), q(1.22, .0, d)], .020 * s, k.dark, 5) for d in (-.06, .06)]; b.tube([q(.98, .66), q(1.02, .62), q(1.02, .56)], .016 * s, k.dark, 5); b.tube([q(.96, .68, -.38), q(1.0, .66, 0), q(.96, .68, .38)], .013 * s, k.dark, 5)
    return x + 1.22 * s, z


def bike(b, x, y, z, k, m, rot=0, s=1.0, lean=0.0, r=0.35):
    """Whole downhill bike; its rear axle stands above (x, y, z)."""
    with b.at(x=x, y=y, z=z, rot=rot, rx=lean, scale=s):
        fx, fz = frame_mtb(b, 0, 0, r, k, m); wheel(b, 0, 0, r, r, k, spokes=8); wheel(b, fx, 0, r, r, k, spokes=8); b.tube([(.43 + .10 * math.cos(a), -.07, r + .02 + .10 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 11)[:-1]], .008, k.chrome, 3, closed=True); b.tube([(.43, -.09, r + .02), (.52, -.10, r - .12)], .012, k.dark, 4); b.box(.47, .57, -.19, -.10, r - .14, r - .115, k.dark)


def barber_chair(b, x, y, z, k, m, rot=0):
    """Old barber's chair; rot 0: it looks to the right."""
    with b.at(x=x, y=y, z=z, rot=rot):
        b.lathe([(.27, 0), (.27, .025), (.10, .06), (.05, .09), (.05, .40), (.12, .44)], k.chrome, 14); b.bevbox(-.27, .27, -.26, .26, .44, .50, k.chrome, .01, ''); b.bevbox(-.25, .28, -.25, .25, .50, .60, m, .03, 'u')
        with b.at(x=-.23, z=.56, ry=-10): b.bevbox(-.07, .05, -.24, .24, 0, .60, m, .03, 'u'); b.box(-.035, .0, -.03, .03, .60, .70, k.chrome); b.bevbox(-.08, .04, -.13, .13, .70, .86, m, .03, '')
        for sy in (-1, 1): b.tube([(-.20, sy * .29, .52), (-.20, sy * .29, .76), (.22, sy * .29, .76), (.26, sy * .29, .52)], .016, k.chrome, 5); b.bevbox(-.20, .20, sy * .29 - .035, sy * .29 + .035, .77, .81, m, .01, '')
        b.tube([(.26, .16, .50), (.44, .16, .20)], .014, k.chrome, 5); b.tube([(.26, -.16, .50), (.44, -.16, .20)], .014, k.chrome, 5)
        with b.at(x=.44, z=.19, ry=-25): b.box(-.05, .20, -.19, .19, -.012, .012, k.chrome)


def towels(b, x, y, z, k, cols, w=0.85, h=1.0, rot=0, seed=1):
    """Folding rack with towels drying in the sun, in front of every barber's shop."""
    with b.at(x=x, y=y, z=z, rot=rot):
        for sx in (0, w): b.tube([(sx, -.26, 0), (sx, .20, h)], .010, k.chrome, 4); b.tube([(sx, .26, 0), (sx, -.20, h)], .010, k.chrome, 4)
        n = 0
        for yy, zz in ((-.20, h), (0, h * .80), (.20, h)):
            b.tube([(-.03, yy, zz), (w + .03, yy, zz)], .008, k.chrome, 4); u = .03
            while u < w - .22:
                tw = .24 + .10 * b.r.random(); m = cols[n % len(cols)]; n += 1; tl = .42 + .16 * b.r.random(); a = min(u + tw, w - .01)
                with b.moving(wind=.18): b.sheet(lambda p, q, u=u, a=a, tl=tl: (u + (a - u) * p, yy - .016 - .02 * math.sin(p * 7 + u * 9) * (1 - q), zz + .01 - tl * (1 - q)), 3, 2, m); b.quad((a, yy + .016, zz - tl * .7), (u, yy + .016, zz - tl * .7), (u, yy + .012, zz + .01), (a, yy + .012, zz + .01), m)
                u = a + .03


def poster(name, seed=0, w=90, h=130):
    """Little pictures for a shop wall: haircuts, a football team's colours, a calendar."""
    s = Pen(.9, 1.3, 130, ('#e9dcc0', '#d8e2df', '#efd9c8', '#e6e6d8')[seed % 4]); c = ('#7a4630', '#2f5a6a', '#a8433a', '#4a5a3a')[seed % 4]; s.oval(.45, .50, .20, .26, '#c99a78'); s.fill([(.22, .46), (.24, .22), (.45, .12), (.68, .22), (.69, .46), (.60, .34), (.32, .36)], c); s.fill([(.12, 1.05), (.20, .88), (.36, .80), (.54, .80), (.70, .88), (.78, 1.05)], ('#2f5a6a', '#a8433a', '#e0b04a', '#2a2a2e')[seed % 4]); s.line([(.10, 1.17), (.80, 1.17)], c, .05, False); return wide(S.printed(name, art(s.out()), .3, .6), 1.5)


# ==================================================================================================== side walls
# The upright phone sees the LEFT side wall of a house first. Everything here is written in the axes of `left()`: x from the back of the
# house (0) to the street (DEEP), y < 0 towards the neighbour, never further out than half a metre.
PVC = S.flat('pvc_grey', '#b3b1a8', .5, dirt=.55, vary=.10)


def mended(base, name, spots, seed=0):
    """A wall with a history. spots: (x, z, half width, half height, kind); 'brick': the plaster has fallen off, 'cement': grey repair,
    'fresh': repainted square, 'soot': smoke above a stove pipe, 'wet': dark stain running down."""
    G = C('#b9ad9b')

    def f(q):
        r = dict(base.f(q)); X = DEEP - q.y; c = r['c']; h = np.asarray(r['h'], np.float32) + 0; pt = np.asarray(r.get('paint', 0.0), np.float32) + np.zeros(q.n, np.float32); s = seed * 7 + 50; n = q.fbm(1.5, 6, .62, s) - .5; fine = q.fbm(22, 3, .6, s + 1); mid = q.fbm(4, 4, .6, s + 2)
        for x, z, a, b_, kind in spots:
            dx, dz = (X - x) / a, (q.z - z) / b_
            if np.abs(dx).min() > 1.8 or np.abs(dz).min() > 1.8: continue
            if kind == 'brick':
                e = 1 - (np.abs(dx) ** 2.6 + np.abs(dz) ** 2.6) ** (1 / 2.6) + n * 1.5; hole = step(e, .10, .115); lip = step(e, -.02 - .10 * mid, 0) * (1 - hole)
                g, _d = S.weather(q, sc(G, .74 + .5 * mid), .4, .6, s); uc, uh, _ = S._brick(q, seed=s, a='#a86e54', b='#80543f', mortar='#b9ab94'); uc = sc(uc, (.80 + .4 * mid) * (1 - .45 * step(e, .22, .10))); uc = mix(uc, C('#cfc6b4'), step(fine * .5 + mid * .5, .60, .72) * .45)
                c = mix(mix(c, g, lip), uc, hole); h = np.where(hole > .5, uh - .020, h - lip * .004); pt = pt * (1 - np.maximum(hole, lip))
            elif kind in ('cement', 'fresh'):
                w = (mid - .5) * .10; e = 1 - np.maximum(np.abs(dx) + w / a, np.abs(dz) + w / b_); k = step(e, 0, .012)
                if kind == 'cement': g, _d = S.weather(q, sc(C('#a8a298'), .80 + .28 * mid + .12 * fine), .35, .5, s); c = mix(c, g, k); pt = pt * (1 - k)
                else: c = sc(c, 1 + k * .10); c = mix(c, C('#f3eee2'), k * .18)
                h = h + k * .004 * step(e, 0, .05)
            else:
                d = np.clip(dz if kind == 'soot' else -dz, -.3, 2); k = np.exp(-(dx / (.35 + .5 * np.clip(d, 0, 1))) ** 2 * 1.6) * step(d, -.12, .10) * step(d, 1.7, .4) * (.55 + .9 * mid); c = mix(c, c * np.array((.36, .33, .30), np.float32), np.clip(k, 0, 1) * (.72 if kind == 'soot' else .55)); pt = pt * (1 - .4 * np.clip(k, 0, 1))
        r['c'], r['h'], r['paint'] = c, h, pt; return r
    return as_(base, name, f=f)


def advert(base, name, im, x0, x1, z0, z1, age=.42, cover=.92, seed=3, edge=.05):
    """An advertisement painted on the side wall between x0 … x1 (axes of `left`), z0 … z1."""
    return on(base, name, art(ragged(im, seed, edge)), lambda P: ((DEEP - P[:, 1] - x0) / (x1 - x0), (P[:, 2] - z0) / (z1 - z0)), age, cover, seed=seed, relief=.6)


def quoins(b, m, z0, z1, w=.36, h=.34, o=.028, x=DEEP, sd=-1):
    n = max(2, round((z1 - z0) / h)); h = (z1 - z0) / n
    for i in range(n): d = w if i % 2 else w * .64; b.box(min(x, x + sd * d), max(x, x + sd * d), -o, 0, z0 + i * h + .012, z0 + (i + 1) * h - .012, m, 'b')


def band(b, z, m, prof=STRING, x0=0.0, x1=DEEP): b.cornice(x0, x1, 0, z, prof, m)


def waste(b, x, z1, z0, arms=(), r=.058):
    """Grey waste pipe with collars; arms: (z, dx) branches coming out of the wall beside it."""
    b.tube([(x, -.09, z0), (x, -.09, z1)], r, PVC, 6); b.lathe([(r * 1.6, 0), (0, .10)], PVC, 6, x, -.09, z1)
    for z in np.arange(z0 + 1.6, z1 - .4, 2.9): b.tube([(x, -.09, z), (x, -.09, z + .13)], r * 1.28, PVC, 6); b.box(x - .10, x + .10, -.06, 0, z - .10, z - .06, PVC, 'b')
    for z, dx in arms: b.tube([(x + dx, .02, z + abs(dx) * .35 + .06), (x + dx, -.09, z + abs(dx) * .35 + .04), (x, -.09, z)], r * .8, PVC, 5)


def stove(b, x, z, k, up=.95, m=None):
    """Tin pipe of a coal stove: out of the wall, up, a hat on top."""
    m = m or k.zinc
    with b.at(x=x, z=z, rx=90): b.lathe([(.14, .0), (.14, .012), (.075, .02)], m, 10)
    b.tube([(x, .0, z), (x, -.24, z + .02), (x, -.30, z + .09), (x, -.30, z + up)], .068, m, 7); b.lathe([(.045, up), (.05, up + .07), (.135, up + .06), (.0, up + .17)], m, 8, x, -.30, z); b.box(x - .02, x + .02, -.30, 0, z + up * .72, z + up * .72 + .025, m, 'b')


def bath_window(b, x, z, k, w=.46, h=.58):
    """Small high window of a bathroom: grille, sill."""
    return sash_window(b, x, z, w, h, 0, k, .15, hood='none', frame=.07, cols=1, rows=1, grille=True)


def blind(b, x, z, w, h, k, m=None, st=None, rise=.16):
    """A window that was bricked up long ago: shallow niche with bricks, stone frame, brick arch."""
    st = st or k.marble; stone_frame(b, x, z, w, h, 0, st, .12); b.quad((x, .10, z), (x + w, .10, z), (x + w, .10, z + h), (x, .10, z + h), m or k.brick2); brick_arch(b, x - .12, x + w + .12, z + h + .14, rise, 0, k.brick, .22, 9); return (x, x + w, z, z + h, 0)


def gasline(b, x, z0, z1, k, taps=()):
    """Yellow gas pipe with meters; taps: heights where it turns into the house."""
    b.tube([(x, -.05, z0), (x, -.05, z1)], .021, k.gas, 5)
    for z in np.arange(z0 + .5, z1, 1.5): b.box(x - .035, x + .035, -.03, 0, z, z + .03, k.zinc, 'b')
    for z, dx in taps: b.tube([(x, -.05, z), (x + dx, -.05, z), (x + dx, .02, z)], .018, k.gas, 5)
    meter(b, x - .46, .92, k); b.tube([(x, -.05, 1.46), (x - .29, -.05, 1.46), (x - .29, -.05, 1.34)], .018, k.gas, 5)


def wires(b, x0, x1, z, k, drop=(), n=4):
    """Power line along the side: sags between porcelain knobs; what hangs down from it goes to a meter or a lamp."""
    K_ = np.linspace(x0, x1, n); r = b.r
    for x in K_: b.box(x - .03, x + .03, -.12, -.06, z - .03, z + .06, k.white, 'b'); b.box(x - .012, x + .012, -.09, 0, z - .045, z - .02, k.iron, 'b')
    for j in (0, 1):
        P = [(x0, -.10, z + .03 - .05 * j)]
        for a, c in zip(K_, K_[1:]): sg = .06 + .12 * r.random(); P += [(a + (c - a) * t, -.10 - .02 * j, z + .03 - .05 * j - sg * 4 * t * (1 - t)) for t in (.3, .7)] + [(c, -.10, z + .03 - .05 * j)]
        b.tube(P, .010, k.dark, 3)
    for x, z0 in drop: b.tube([(x, -.09, z), (x + .03, -.03, z - .25), (x, -.03, z0)], .010, k.dark, 3)


def side_balcony(b, x0, x1, z, k, m, out=.50, wash=None):
    """Narrow balcony on a side wall: slab with a moulded edge on stone brackets, iron railing with a belly, flower pots, washing."""
    b.bevbox(x0, x1, -out, 0, z - .11, z, m, .02, 'b'); b.box(x0 + .05, x1 - .05, -out + .05, 0, z - .17, z - .11, m, 'bt'); [console(b, x, 0, z - .16, out * .82, .40, m, .15) for x in (x0 + .22, x1 - .22)]
    rail(b, [(x0 + .04, 0, z), (x0 + .04, -out + .05, z), (x1 - .04, -out + .05, z), (x1 - .04, 0, z)], k, .88, .15, belly=True); pot(b, x0 + .22, -out + .22, z, k, s=.95, flower=1, h=.32); pot(b, x1 - .22, -out + .22, z, k, s=1.05, flower=3, h=.38); flower_box(b, x0 + .45, x0 + 1.05, -out - .06, z + .62, k, 0)
    if wash is not None:
        with b.moving(wind=.25): BB.laundry(b, (x0 + 1.05, -out - .02, z + .93), (x1 - .02, -out - .02, z + .93), k, wash, sag=.0)


def awning(b, x, z, w, k, a, c, out=.46, drop=.42):
    """Small striped canvas awning over a window, with a scalloped edge and iron arms."""
    n = max(4, int(w / .16)); n += n % 2; P = [x + w * i / n for i in range(n + 1)]
    with b.moving(wind=lambda q: .15 if q[2] < z - drop else 0):
        for i, (u, v) in enumerate(zip(P, P[1:])):
            m = a if i % 2 else c; e = z - drop; b.quad((u, -out, e), (v, -out, e), (v, 0, z), (u, 0, z), m); b.quad((u, 0, z - .015), (v, 0, z - .015), (v, -out, e - .015), (u, -out, e - .015), m)
            with both(b): b.face([(u, -out - .004, e), (u, -out - .004, e - .09), ((u + v) / 2, -out - .004, e - .14), (v, -out - .004, e - .09), (v, -out - .004, e)], m)
        with both(b): b.face([(x, 0, z), (x, 0, z - drop - .05), (x, -out, z - drop - .09), (x, -out, z - drop)], a); b.face([(x + w, 0, z), (x + w, -out, z - drop), (x + w, -out, z - drop - .09), (x + w, 0, z - drop - .05)], a)
    for u in (x + .02, x + w - .02): b.tube([(u, 0, z - drop - .30), (u, -out + .02, z - drop - .02)], .011, k.iron, 4)
    b.tube([(x - .02, -out + .01, z - drop), (x + w + .02, -out + .01, z - drop)], .013, k.iron, 4)


def leaf_back(b, u, z0, z1, k, m, sash=.05, rows=2, cols=1, t=.062):
    """The other side of an open leaf with glass (whose front, a pane, lies at y = 0) and its narrow edges."""
    with own(b, 5):
        with b.at(x=u, y=t, rot=180): pane(b, 0, u, z0, z1, 0, _alu(k, m), sash, rows, cols, .5)
        b.box(0, u, 0, t, z0, z1, m, 'fbu')


def hang(b, x0, x1, z, k, seed=0, out=.42, wind=True):
    """Washing line between two brackets that stand out from the wall."""
    for x in (x0, x1): b.tube([(x, 0, z), (x, -out - .05, z)], .014, k.iron, 4); b.tube([(x, 0, z - .35), (x, -out * .8, z)], .010, k.iron, 4)
    with b.moving(wind=lambda q: max(0, min(1, (z - .05 - q[2]) * .9))): BB.laundry(b, (x0, -out, z), (x1, -out, z), k, seed, sag=.05)


def louvre(b, x, z, w, h, k, m):
    """Ventilation louvre of a roof space."""
    b.box(x - .07, x + w + .07, -.035, 0, z - .07, z, m, 'b'); b.box(x - .07, x + w + .07, -.035, 0, z + h, z + h + .07, m, 'b'); [b.box(u, u + .07, -.035, 0, z, z + h, m, 'b') for u in (x - .07, x + w)]; b.quad((x, -.004, z), (x + w, -.004, z), (x + w, -.004, z + h), (x, -.004, z + h), k.dark); n = int(h / .10)
    for i in range(n): u = z + h * i / n; b.quad((x, -.03, u), (x + w, -.03, u), (x + w, -.006, u + h / n * .85), (x, -.006, u + h / n * .85), m)


IVY = S.leaf('ivy_l', '#3f6a34', '#7d9f4c', 5), hedge('ivy_b', '#33582a', '#6a8f3a', 8, .10)
def ivy(b, path, k, r=.45, n=24, size=.13, stem=.04): creeper(b, path, k, *IVY, r * 1.08, int(n * .75), size * 1.2, stem=stem)


def flowering(name, a, b_, c, leaf='#4a6f30'):
    """Leaves, flowers and dense surface of a climbing plant in bloom."""
    return S.leaf(name + '_l', a, b_, 4), hedge(name + '_b', leaf, '#83a045', 5, .10, (a, b_, c), .60, dead=0)


def ad_gazoz(px=80):
    """Lemonade advertisement of the fifties (invented)."""
    s = Pen(3.6, 4.6, px, '#2c6f74'); cx, cy = 1.8, 2.35
    for i in range(18): a0, a1 = 2 * math.pi * i / 18, 2 * math.pi * (i + .5) / 18; s.fill([(cx, cy), (cx + 4 * math.cos(a0), cy + 4 * math.sin(a0)), (cx + 4 * math.cos(a1), cy + 4 * math.sin(a1))], '#3b858a', curve=False)
    s.oval(cx, cy, 1.18, 1.18, '#f0c65a'); s.oval(cx, cy, 1.18, 1.18, None, '#f7ecd0', .05)
    b_ = [(1.62, .98), (1.98, .98), (1.98, 1.55), (2.24, 2.05), (2.26, 3.42), (2.16, 3.56), (1.44, 3.56), (1.34, 3.42), (1.36, 2.05), (1.62, 1.55)]; s.fill(b_, '#4f9a5c', '#17393c', .05, False); s.fill([(1.45, 2.1), (1.60, 1.95), (1.60, 3.4), (1.45, 3.4)], '#8fcf8a', curve=False); s.fill([(1.56, .82), (2.04, .82), (2.04, 1.02), (1.56, 1.02)], '#c8452f', '#17393c', .04, False); s.fill([(1.34, 2.40), (2.26, 2.40), (2.26, 3.02), (1.34, 3.02)], '#f7ecd0', '#17393c', .03, False)
    for x, y, r in ((2.65, 1.62, .13), (2.86, 1.95, .08), (.95, 1.72, .10), (.80, 2.9, .13), (2.84, 2.86, .11), (1.06, 3.12, .07), (2.70, 3.25, .06)): s.oval(x, y, r, r, None, '#f7ecd0', .035)
    im = s.out(); w = lambda t, x, y, z_, c, f='BarlowCondensed-700', mw=None: write(im, t, (x * px, y * px), int(z_ * px), c, f, max_width=mw and mw * px); w('BOĞAZ', 1.8, .46, .92, '#f7ecd0', mw=3.2); w('GAZOZU', 1.8, 4.02, .82, '#f0c65a', mw=3.2); w('limonlu', 1.8, 2.71, .36, '#c8452f', 'BarlowCondensed-700i', .85); w('buz gibi!', 1.8, 4.42, .27, '#f7ecd0', 'BarlowCondensed-700i'); return im


def ad_fruit(w=4.0, h=2.5, px=85):
    """The green grocer painted his own wall."""
    s = Pen(w, h, px, '#efe3c2'); s.d.rectangle((*s.p([(.07, .07)])[0], *s.p([(w - .07, h - .07)])[0]), outline='#2f6b45', width=int(.05 * s.k)); s.fill([(.35, 1.45), (1.85, 1.45), (1.68, 1.95), (1.1, 2.22), (.52, 1.95)], '#2f6b45', '#1f4030', .03, False); s.fill([(.46, 1.45), (1.74, 1.45), (1.58, 1.86), (1.1, 2.08), (.62, 1.86)], '#f3ead0', curve=False); s.fill([(.52, 1.45), (1.68, 1.45), (1.53, 1.82), (1.1, 2.02), (.67, 1.82)], '#d2412f', curve=False)
    for x, y in ((.80, 1.60), (1.05, 1.62), (1.32, 1.60), (.93, 1.78), (1.20, 1.80)): s.oval(x, y, .025, .042, '#2a1a18')
    s.oval(2.38, 1.78, .36, .36, '#b3263a', '#5a1420', .03); s.fill([(2.28, 1.46), (2.24, 1.28), (2.38, 1.36), (2.52, 1.28), (2.48, 1.46)], '#b3263a', '#5a1420', .025, False); s.oval(2.26, 1.68, .08, .05, '#e88a8a')
    for i, (x, y) in enumerate(((3.0, 1.55), (3.22, 1.52), (3.42, 1.56), (3.10, 1.74), (3.32, 1.74), (3.21, 1.93), (3.02, 1.90), (3.40, 1.92), (3.21, 2.11))): s.oval(x, y, .125, .125, ('#5a3a78', '#6d4a8c')[i % 2], '#2c1a40', .02); s.oval(x - .04, y - .04, .025, .025, '#c8b2da')
    s.line([(3.2, 1.45), (3.24, 1.28), (3.36, 1.22)], '#6a5030', .04); s.fill([(3.02, 1.32), (3.12, 1.16), (3.24, 1.30), (3.12, 1.42)], '#5f8f3f'); im = s.out(); write(im, 'TAZE MEYVE', (w / 2 * px, .62 * px), int(.74 * px), '#2f6b45', max_width=(w - .5) * px); write(im, 'her sabah halden', (w / 2 * px, 1.08 * px), int(.27 * px), '#b8402f', 'BarlowCondensed-700i'); return im


def ad_words(lines, w, h, px=80, bg=None, border=None):
    """Lettering painted straight on the wall. lines: (text, height of the middle 0 … 1 from above, size in m, colour[, font])"""
    im = canvas(int(w * px), int(h * px), bg)
    if border: from PIL import ImageDraw; d = ImageDraw.Draw(im); q = int(.07 * px); d.rectangle((q, q, im.width - q, im.height - q), outline=border, width=max(2, int(.045 * px)))
    for t, y, s_, c, *f in lines: write(im, t, (im.width / 2, im.height * y), int(s_ * px), c, f[0] if f else 'BarlowCondensed-700', max_width=im.width * .90)
    return im


def ad_tailor(px=85):
    s = Pen(2.6, 2.7, px); ink = '#3a3f4c'; s.oval(.78, 2.18, .17, .17, None, ink, .07); s.oval(1.34, 2.36, .17, .17, None, ink, .07); s.line([(.90, 2.05), (2.05, 1.50)], ink, .10, False); s.line([(1.22, 2.24), (1.72, 1.28)], ink, .10, False); s.line([(.25, 1.42), (.9, 1.30), (1.3, 1.45), (1.5, 1.95), (2.0, 2.15), (2.4, 1.9)], '#a8432f', .025); im = s.out(); write(im, 'TERZİ', (1.3 * px, .55 * px), int(1.02 * px), ink, max_width=2.4 * px); write(im, 'ölçü · tamir · ütü', (1.3 * px, 1.10 * px), int(.27 * px), '#a8432f', 'BarlowCondensed-600'); return im


def ad_barber(px=85):
    s = Pen(2.8, 2.5, px, '#efe4cc'); s.d.rectangle((*s.p([(.06, .06)])[0], *s.p([(2.74, 2.44)])[0]), outline='#1f5f66', width=int(.05 * s.k))
    for x0 in (.22, 2.36):
        for i in range(9): z = .30 + i * .22; s.fill([(x0, z + .12), (x0 + .22, z), (x0 + .22, z + .11), (x0, z + .23)], ('#b8402f', '#2c5f8a')[i % 2], curve=False)
        s.fill([(x0 - .03, .18), (x0 + .25, .18), (x0 + .25, .28), (x0 - .03, .28)], '#c9a24a', curve=False); s.fill([(x0 - .03, 2.32), (x0 + .25, 2.32), (x0 + .25, 2.42), (x0 - .03, 2.42)], '#c9a24a', curve=False)
    ink = '#2a2d36'; s.fill([(1.4, 1.52), (1.62, 1.40), (1.86, 1.50), (2.08, 1.40), (2.18, 1.30), (2.06, 1.62), (1.78, 1.74), (1.52, 1.68), (1.4, 1.62), (1.28, 1.68), (1.02, 1.74), (.74, 1.62), (.62, 1.30), (.72, 1.40), (.94, 1.50), (1.18, 1.40)], ink); im = s.out(); write(im, 'BERBER', (1.4 * px, .62 * px), int(.70 * px), '#1f5f66', max_width=1.75 * px); write(im, 'saç · sakal', (1.4 * px, 1.08 * px), int(.32 * px), '#b8402f', 'BarlowCondensed-700i'); write(im, 'sıhhatler olsun', (1.4 * px, 2.12 * px), int(.27 * px), ink, 'BarlowCondensed-600', max_width=1.8 * px); return im


def base(b, k, z=.36, m=None): b.box(0, DEEP + .05, -.05, 0, BASE, -1.0, m or k.stone, 'bdu'); b.box(0, DEEP + .05, -.05, 0, -1.0, z, m or k.stone, 'bd'); b.box(0, DEEP + .07, -.07, 0, z, z + .07, m or k.stone, 'b')


def mural_garage(px=95):
    """Colourful wall painting: rows of old houses on a slope, a big sun, a rider in the air above the stairs."""
    w, h = 5.0, 3.1; s = Pen(w, h, px, '#2f8f97'); s.oval(3.35, 1.25, .98, .98, '#f2b33d'); s.oval(3.35, 1.25, .78, .78, '#f8d27a')
    for i, (x, y, l) in enumerate(((.25, .42, 1.0), (1.55, .30, .8), (4.1, .38, .75), (.7, .78, .6))): s.fill([(x, y), (x + l * .3, y - .13), (x + l * .7, y - .10), (x + l, y), (x + l * .5, y + .05)], '#f4ead2')
    cols = ('#d9583b', '#efe3c4', '#e6a23a', '#3f5f8f', '#c9718a', '#6fa06a', '#efe3c4', '#b8472f'); r = np.random.default_rng(5); x = -.1
    for i in range(9):
        ww = .50 + .16 * r.random(); z0 = 1.35 + .11 * i + .22 * r.random(); c = cols[i % 8]; s.fill([(x, z0), (x + ww, z0), (x + ww, h + .1), (x, h + .1)], c, '#22303c', .022, False); s.fill([(x - .05, z0), (x + ww + .05, z0), (x + ww / 2, z0 - .24)], '#a8432f', '#22303c', .022, False)
        for j in range(2):
            for q in range(2): s.fill([(x + .08 + q * ww * .48, z0 + .13 + j * .38), (x + .08 + q * ww * .48 + .13, z0 + .13 + j * .38), (x + .08 + q * ww * .48 + .13, z0 + .35 + j * .38), (x + .08 + q * ww * .48, z0 + .35 + j * .38)], '#22303c' if (i + j + q) % 3 else '#f8d27a', curve=False)
        x += ww
    P = [(0, 2.35)]
    for i in range(14): P += [(i * .36 + .36, 2.35 + i * .045), (i * .36 + .36, 2.35 + (i + 1) * .045)]
    s.fill(P + [(w, h + .1), (0, h + .1)], '#efe3c4', '#22303c', .03, False)
    for i in range(14): s.line([(i * .36 + .36, 2.36 + i * .045), (i * .36 + .20, h)], '#c9b48c', .02, False)
    im = s.out(); q = rider(130, '#1d2430', trail='#f8e6b8'); q = q.resize((int(2.75 * px), int(2.75 * px * q.height / q.width))); q = q.rotate(-6, expand=True); im.paste(q, (int(1.35 * px), int(.30 * px)), q); write(im, 'YOKUŞ AŞAĞI', (1.60 * px, 2.85 * px), int(.44 * px), '#c8402c', 'BarlowCondensed-800i', max_width=2.4 * px); return im


def hanging(b, x, y, z, kind, k, w=.72, h=.72, reach=0.0):
    """Sign at right angles to the wall: the riders read it from the street. (x, z): upper corner on the wall."""
    w, h = w * 1.12, h * 1.12
    if reach: b.tube([(x, y, z + .06), (x, y - reach, z + .06)], .014, k.iron, 5); b.tube([(x, y - .02, z - .30), (x, y - reach, z + .05)], .010, k.iron, 4); y -= reach
    px = 170; W, Hh = int(w * px), int(h * px); s = Pen(w, h, px); cx, cy = w / 2, h / 2; q = lambda t, u, v, z_, c, f='BarlowCondensed-700', m=.80: write(im, t, (W * u, Hh * v), int(Hh * z_), c, f, max_width=W * m)
    rect_ = lambda bg, line: s.fill([(0, 0), (w, 0), (w, h), (0, h)], bg, None, 0, False).line([(.045, .045), (w - .045, .045), (w - .045, h - .045), (.045, h - .045), (.045, .045)], line, .018, False)
    if kind == 'manav':
        rect_('#2f6b45', '#f2e6c4'); s.oval(cx, h * .42, w * .27, w * .27, '#c2332a', '#6a1a18', .015); s.fill([(cx, h * .42 - w * .22), (cx + .10, h * .10), (cx + .20, h * .13), (cx + .10, h * .22)], '#8fbf4a'); s.oval(cx - w * .10, h * .34, .04, .06, '#e88a7a'); im = s.out(); q('MANAV', .5, .83, .23, '#fdf6e0')
    elif kind == 'kahve':
        s.oval(cx, cy, cx, cy, '#2f6a7e'); s.oval(cx, cy, cx * .90, cy * .90, None, '#f3e6c4', .02); s.fill([(w * .28, h * .40), (w * .66, h * .40), (w * .62, h * .64), (w * .52, h * .70), (w * .42, h * .70), (w * .32, h * .64)], '#f7f0dc'); s.oval(w * .69, h * .50, .065, .06, None, '#f7f0dc', .025); s.line([(w * .24, h * .74), (w * .70, h * .74)], '#f7f0dc', .025, False); [s.line([(w * u, h * .34), (w * (u + .03), h * .28), (w * u, h * .22), (w * (u + .03), h * .17)], '#e9c46a', .02) for u in (.38, .47, .56)]; im = s.out(); q('KEDİLİ', .5, .85, .13, '#f3e6c4', m=.5)
    elif kind == 'berber':
        rect_('#f3e9d2', '#1f5f66'); [s.fill([(.09, .12 + i * .17 + .10), (.19, .12 + i * .17), (.19, .12 + i * .17 + .085), (.09, .12 + i * .17 + .185)], ('#b8402f', '#2c5f8a')[i % 2], curve=False) for i in range(int((h - .30) / .17))]; im = s.out(); [write(im, c, (W * .62, Hh * (.12 + i * .152)), int(Hh * .15), '#1f5f66', 'BarlowCondensed-700') for i, c in enumerate('BERBER')]
    elif kind == 'otel':
        rect_('#7e2f2c', '#f0dcae'); im = s.out(); [write(im, c, (W * .5, Hh * (.15 + i * .235)), int(Hh * .23), '#f8ebcb', 'BarlowCondensed-700') for i, c in enumerate('OTEL')]
    elif kind == 'antika':
        s.oval(cx, cy, cx, cy, '#5a2f28'); s.oval(cx, cy, cx * .90, cy * .90, None, '#c9a862', .02); s.oval(cx, h * .42, w * .22, w * .22, '#f0e2c0', '#c9a862', .025); s.line([(cx, h * .42), (cx, h * .29)], '#3a2018', .02, False); s.line([(cx, h * .42), (cx + .07, h * .46)], '#3a2018', .02, False); im = s.out(); q('ANTİKA', .5, .77, .17, '#f0d9a0', m=.62)
    elif kind == 'tamir':
        s.oval(cx, cy, cx, cy, '#e0b23a'); s.oval(cx, cy, cx * .90, cy * .90, None, '#22262c', .022); s.oval(cx, h * .42, w * .25, w * .25, None, '#22262c', .045); [s.line([(cx, h * .42), (cx + w * .24 * math.cos(a), h * .42 + w * .24 * math.sin(a))], '#22262c', .012, False) for a in np.arange(12) * math.pi / 6]; s.oval(cx, h * .42, .035, .035, '#22262c'); im = s.out(); q('TAMİR', .5, .80, .18, '#22262c', m=.55)
    else:
        s.oval(cx, cy, cx, cy, '#5c2630'); s.oval(cx, cy, cx * .90, cy * .90, None, '#d9b257', .02); s.fill([(w * .33, h * .50), (w * .67, h * .50), (w * .61, h * .74), (w * .39, h * .74)], '#e8c87a', curve=False); s.fill([(w * .27, h * .50), (w * .33, h * .36), (w * .44, h * .27), (w * .54, h * .25), (w * .67, h * .36), (w * .73, h * .50)], '#e7a0ae'); s.oval(cx, h * .22, .05, .05, '#c2332a'); im = s.out(); q('PASTANE', .5, .84, .11, '#f0dca8', m=.5)
    blade(b, x, y, z, w, h, wide(S.printed('hs_' + kind, art(im), .2, .45), 2.0), k, shape='rect' if kind in ('manav', 'berber', 'otel') else 'oval')


# ==================================================================================================== the houses
def house_a(lit=0.0):
    """Three storeys, two-storey bay in the middle on carved brackets, arched door on the right, ridge along the street."""
    b = B('house_a', 11); k = Kit(11, '#f3eee4', '#f8f3e8', 0.44, '#6d3b2a', lit=lit); w = 5.6; g = 3.55; f = 2.92; h = g + 2 * f; holes = []; Z = .34
    plinth(b, w, .62, k.stone, k, gaps=[(3.72, 5.30, Z - .02)]); holes.append(H.door(b, 3.95, Z, 1.12, 2.66, 0, k, arch=.42, steps=0, lamp=False)); steps(b, 3.72, 5.30, Z, 2, k.step, first=.40, mb=k.stone)
    holes.append(sash_window(b, .55, 1.12, .92, 1.62, 0, k, arch=.16, hood='none', grille=True)); holes.append(sash_window(b, 2.05, 1.12, .92, 1.62, 0, k, arch=.16, hood='none', grille=True, flowers=False)); cat(b, 1.20, -.06, 1.12, fur('fur_w', '#e9e4da', '#b9a892'), -70, 'sit', .95); pot(b, 2.25, -.03, 1.12, k, s=.75, flower=0)
    p = rect(.50, 3.98, .78); zt = h - .52; bay(b, p, g + .08, zt, k, (1, 3, 1), 2, .82, 1.62, .74, under='console', nf=3, hood='cornice', flowers=.55, fh=.66, top=True)
    for i in range(2): z = g + i * f + .82; holes.append(sash_window(b, 4.52, z, .66, 1.58, 0, k, frame=.09, hood='cornice', flowers=i == 0) if i == 0 else closed_shutters(b, 4.52, z, .66, 1.58, 0, k, k.door))
    b.cornice(0, w, 0, g - .22, [(0, 0), (.05, .03), (.06, .10), (.10, .14), (.10, .18), (0, .22)], k.trim); b.cornice(0, w, 0, h - .22, [(0, 0), (.04, .02), (.05, .12), (.12, .17), (.13, .24), (0, .26)], k.trim)
    for x in (0, w - .20): b.box(x, x + .20, -.035, 0, g + .02, h - .2, k.post, 'b')
    pl = mended(advert(k.plain, 'a_ad', ad_gazoz(), 1.35, 4.65, .75, 4.95), 'a_side', [(5.6, 8.9, .95, .55, 'brick'), (.7, 5.6, .8, .7, 'brick'), (5.9, .5, .75, .8, 'brick'), (4.05, 5.75, .7, .45, 'cement'), (3.05, 9.7, .30, 1.1, 'soot'), (4.95, 3.6, .3, 1.6, 'wet')], 1); k.plain = pl
    with left(b):
        sh = [sash_window(b, 5.30, g + .85, .82, 1.55, 0, k, frame=.10, hood='cornice', shutters=k.door), sash_window(b, 5.30, g + f + .80, .82, 1.55, 0, k, frame=.10, hood='flat', flowers=True), closed_shutters(b, 2.0, g + f + .80, .82, 1.55, 0, k, k.door, .10), bath_window(b, 3.75, g + f + 1.25, k), blind(b, 5.35, 1.0, .74, 1.35, k, st=k.stone)]
        base(b, k, .55); band(b, g - .22, k.trim, [(0, 0), (.05, .03), (.06, .10), (.10, .14), (.10, .18), (0, .22)]); band(b, g + f - .05, k.trim); quoins(b, k.post, g + .06, h - .02); stove(b, 3.05, g + f + 2.35, k, 1.05); waste(b, 4.62, h - .5, -1.2, ((g + f + .9, -.5), (g + .3, .5))); gasline(b, 6.55, -1.2, g - .3, k); louvre(b, 3.18, h + .42, .64, .46, k, k.trim); wires(b, .3, 6.7, g + f - .32, k, ((1.2, g + .6), (4.9, g + .4)))
        ivy(b, [(.45, -1.2, .8), (.5, .4, 1.1), (.4, 2.0, 1.2), (.55, 3.6, 1.1), (.6, 5.0, 1.2), (1.2, 5.75, 1.0), (2.1, 5.85, .8), (2.9, 5.7, .5)], k, .50, 24)
    body(b, w, h, k, holes, side_holes=sh); zr = roof_x(b, 0, w, 0, DEEP, h + .10, k, chimney=(1.2, .3), stack='brick'); H.gutter(b, -.15, w + .15, -.43, h + .04, k); pipe(b, 5.42, 0, h - .1, .1, k, .042); H.cables(b, 0, w, 0, g + .02, k, 3, 1); BB.dish(b, 4.7, 1.2, h + .62, k, .36, -20)
    with b.at(x=2.6, y=1.35, z=h + .10 + (1.35 + .38) * math.tan(math.radians(20)) - .02, rx=20): b.bevbox(0, .78, 0, 1.0, -.05, .10, k.lead, .02, 'u'); b.quad((.07, .07, .105), (.71, .07, .105), (.71, .93, .105), (.07, .93, .105), k.glass, .2)
    b.tube([(4.0, 3.5, zr - .1), (4.0, 3.5, zr + 1.7)], .02, k.zinc, 5); [b.tube([(4.0 - l, 3.5, zr + 1.6 - i * .2), (4.0 + l, 3.5, zr + 1.6 - i * .2)], .009, k.zinc, 3) for i, l in enumerate((.30, .38, .46, .54))]
    plate_no(b, 3.45, 2.35, 3, k); H.wall_lamp(b, 5.34, 0, 2.55, k); pot(b, 5.12, -.26, Z, k, s=1.05, flower=1); pot(b, 3.92, -.60, Z - .165, k, s=.95, flower=2); nazar(b, 4.51, 3.35, k, -.09); b.extras = dict(kind='house', wall=w, door=4.51, floors=3); return b


def fruit():
    """Goods of the green grocer."""
    return dict(orange=heap('f_or', '#ea8a1f', '#d96f14', .085, 1), lemon=heap('f_le', '#efcf3a', '#e0b82a', .075, 2), apple=heap('f_ap', '#c2332a', '#a02420', .080, 3, '#b9a23a'), green=heap('f_gr', '#9dbb45', '#7ea036', .080, 4), tomato=heap('f_to', '#d23a24', '#c02c1c', .078, 5), egg=heap('f_eg', '#3a2340', '#2a1a30', .11, 6), pepper=heap('f_pe', '#6f9a35', '#4f7f2a', .09, 7), onion=heap('f_on', '#c98a4c', '#a96a34', .075, 8), potato=heap('f_po', '#c4a068', '#a5834c', .09, 9), pom=heap('f_pm', '#b3263a', '#d8604a', .095, 10), salad=hedge('f_sa', '#5f8f35', '#a9cc62', 11, .09, dead=0), straw=heap('f_st', '#d22a30', '#b81c26', .045, 12, '#6f9a35'), fig=heap('f_fi', '#5a3a5c', '#7a5a5a', .065, 13), carrot=heap('f_ca', '#e87a24', '#d0601a', .06, 14, '#6f9a35'))


def house_b(lit=0.0):
    """Narrow four-storey house in painted boards; green grocer with an open front, crates of fruit on steps under a striped awning;
    shutters, a bay, and a balcony on top of the bay."""
    b = B('house_b', 12); k = Kit(12, '#f0ece2', '#f8f2e6', .50, '#2f5d50', boards=.17, lit=lit); w = 4.7; g = 3.62; f = 2.85; h = g + 3 * f; Z = .12; holes = []; platform(b, w, 1.42, Z, k.stone, k.step); x0, x1 = .30, 3.42; F = fruit(); dk = k.door
    # shop: open front, shelves with tins, things hanging from the ceiling
    room(b, .22, 3.50, Z + .004, 2.92, .16, 2.5, tile_floor('m_floor', '#cfc6b2', '#a89a84', .3), render('m_wall', '#dfe5cf', .4, 7, 0, peel=.5), S.flat('m_ceil', '#cfc9b6', .8)); holes.append((x0, x1, Z, 2.80, 0)); tins = [S.flat('m1', '#c8a02e', .35, spec=.6), S.flat('m2', '#b8402f', .4), S.flat('m3', '#e6dfd0', .4), S.flat('m4', '#5f8a4c', .4), S.flat('m5', '#8a4a34', .3, spec=.7), S.flat('m6', '#d98a35', .4)]
    for z in (1.18, 1.62, 2.06): shelf(b, .35, 3.40, 2.5, z, .32, k.wood); bottles(b, .42, 3.35, 2.30, z, tins, (.18, .34), .25)
    b.box(1.7, 3.3, 1.55, 2.05, Z, .92, k.wood, 'bu'); b.bevbox(1.64, 3.36, 1.50, 2.10, .92, .97, k.wood, .01, 'b'); b.box(2.2, 2.55, 1.62, 1.9, .97, 1.10, k.white, 'u'); b.lathe([(.16, .0), (.18, .03), (.10, .01)], k.chrome, 10, 2.37, 1.76, 1.12); b.quad((2.24, 1.615, .985), (2.51, 1.615, .985), (2.51, 1.615, 1.08), (2.24, 1.615, 1.08), k.dark)
    for x, y, z in ((.95, .45, 2.12), (2.55, .55, 2.12)): lampshade(b, x, y, z, k, .8, 0, S.flat('m_en', '#2f6f5a', .3, spec=.6), .20, .8)
    for i, (x, m) in enumerate(((.55, 'pepper'), (.78, 'tomato'), (3.18, 'onion'), (2.98, 'onion'))):     # strings of peppers, garlic and onions
        for j in range(3): b.blob(x + .012 * (-1) ** j, .22, 2.60 - j * .17, .058, .058, .105, F[m], i * 7 + j, .5, 5, 3)
        b.tube([(x, .22, 2.9), (x, .22, 2.1)], .008, k.strap, 3)
    for x in (x0 - .115, x1 - .005): b.bevbox(x, x + .12, -.06, .10, Z, 2.86, dk, .012, 'bu')          # (5 mm in front of the reveal of the wall, see antiques)
    b.box(x0 - .12, x1 + .12, -.10, .06, 2.794, 3.30, dk, 'b'); b.cornice(x0 - .12, x1 + .12, -.10, 3.30, [(0, 0), (.04, .03), (.10, .07), (.11, .11), (0, .13)], dk); board(b, x0, x1, 2.98, 3.27, -.10, sign('m_sign', [('MANAV', 1.0, .50, '#fdf6e0')], x1 - x0, .29, '#2f6b45', border=None, age=.35, deco=lambda c: [write(c, t, (c.width * u, c.height * .52), int(c.height * .55), '#e9c46a', 'BarlowCondensed-600') for t, u in (('MEYVE', .17), ('SEBZE', .83))])); BB.awn(b, .16, 3.56, -.11, 2.94, S.cloth('aw_green', '#2f7d55', '#f6f1e4', 'stripe', 9), k, 1.30, .46, .20, 10); holes.append(H.door(b, 3.78, Z, .68, 2.30, 0, k, leaves=1, steps=0, lamp=False, col=paint('m_door', '#8a4632', 'v', .45, 5)))
    # crates on steps, front row lowest
    rows = (('orange', 'lemon', 'apple', 'pepper', 'tomato'), ('straw', 'green', 'carrot', 'egg', 'pom'), ('salad', 'fig', 'onion', 'potato', 'salad')); wd = .585
    for j, (y, z) in enumerate(((-1.06, .30), (-.68, .60), (-.32, .90))):
        b.box(.34, .34 + 5 * wd, y + .02, y + .42, Z, z, k.wood, 'bu')
        for i, n in enumerate(rows[j]): crate(b, .36 + i * wd, y, z, k, F[n], .55, .37, .15, 14, 0, .10 if n != 'salad' else .14, (3, 1, 0)[j] if n not in ('salad', 'straw') else 0, .042)
    for i, (x, y, z, t) in enumerate(((.56, -1.10, .62, '25'), (1.72, -1.10, .62, '40'), (2.90, -1.10, .62, '15'), (1.14, -.72, .93, '60'), (2.32, -.72, .93, '30'))): im = canvas(120, 90, '#f7f0dc'); write(im, t, (60, 45), 74, '#b8281f'); b.tube([(x + .09, y + .10, z - .16), (x + .09, y + .06, z + .02)], .006, k.wood, 3); b.quad((x, y + .05, z), (x + .18, y + .05, z), (x + .18, y + .07, z + .13), (x, y + .07, z + .13), wide(S.printed('price' + t, art(im), .1, .8), 1.8)); b.quad((x + .18, y + .055, z), (x, y + .055, z), (x, y + .075, z + .13), (x + .18, y + .075, z + .13), k.white)
    melon = Mat('melon', lambda q: dict(c=mix(C('#24502a'), C('#8fb25a'), step(np.sin(np.arctan2(q.N[:, 1], q.N[:, 0]) * 7 + (q.fbm(7, 3) - .5) * 5), .1, .9) * .8), h=np.zeros(q.n, np.float32), paint=0.0, rough=.45), avg='#3a6636', rough=.45, spec=.4)
    for i, (x, y, z) in enumerate(((3.52, -1.22, .15), (3.80, -1.14, .15), (3.64, -.94, .15), (3.67, -1.10, .37))): b.blob(x, y, Z + z, .155, .155, .145, melon, 1, 0, 8, 5)
    b.blob(4.42, -.50, Z + .20, .19, .17, .24, S.cloth('sack', '#b79a6c', pattern='plain'), 3, .5, 9, 6); b.lathe([(.13, .40), (.15, .43), (.10, .46), (0, .44)], F['potato'], 9, 4.42, -.50, Z); pot(b, 4.46, -1.18, Z, k, S.flat('m1', '#c8a02e', .35, spec=.6), 1.1, 'tin', flower=0)
    # upper floors
    for x in (.80, 2.95): holes.append(sash_window(b, x, g + .52, .92, 1.82, 0, k, hood='pediment', shutters=k.door, flowers=x > 1))
    p = rect(.62, 4.08, .66); zb, zt = g + f + .02, g + 2 * f + .06; bay(b, p, zb, zt, k, (1, 3, 1), 1, .80, 1.60, .74, under='console', nf=2, top=False, fh=.5); mould(b, p, zt, [(0, 0), (.05, .03), (.06, .09), (.14, .14), (.16, .20), (.16, .26), (0, .27)], k.trim, caps=False); b.face([(q[0], q[1], zt + .265) for q in off(p, .1)], k.lead); rail(b, [(*q, zt + .27) for q in off(p, .06)], k, .90, .165, belly=True)
    z3 = zt + .29
    for x in (.92, 2.88):
        holes.append((x, x + .92, z3, z3 + 2.05, 0)); [pane(b, x + .46 * i, x + .46 * (i + 1), z3, z3 + 2.05, .10, k, .06, 3, 1) for i in (0, 1)]; [b.box(u, u + .10, -.035, .02, z3, z3 + 2.05, k.trim, 'b') for u in (x - .10, x + .92)]; b.box(x - .12, x + 1.04, -.04, .02, z3 + 2.05, z3 + 2.17, k.trim, 'b'); b.cornice(x - .12, x + 1.04, -.02, z3 + 2.17, [(.02, 0), (.05, .03), (.12, .07), (.13, .11), (0, .13)], k.trim)
    pot(b, .84, -.48, zt + .28, k, s=1.0, flower=1); pot(b, 3.86, -.46, zt + .28, k, s=1.15, flower=0); chair(b, 2.36, -.32, zt + .27, S.flat('c_blue', '#3f7f9c', .55), 12, .9)
    b.cornice(0, w, 0, g - .12, [(0, 0), (.05, .03), (.06, .10), (.12, .14), (.12, .18), (0, .22)], k.trim)
    for x in (0.0, w - .16): b.box(x, x + .16, -.03, 0, g + .10, h, k.post, 'b')
    pl = mended(advert(k.plain, 'm_ad', ad_fruit(), 2.55, 6.45, .62, 3.06, .36), 'm_side', [(1.1, 2.2, .75, .95, 'brick'), (5.6, -.4, 1.1, .7, 'brick'), (2.0, .3, .55, .6, 'cement')], 2)
    with left(b):
        sh = [sash_window(b, 4.95, g + f + .7, .85, 1.55, 0, k, frame=.10, hood='cornice', flowers=True), sash_window(b, 1.7, g + f + .7, .85, 1.55, 0, k, frame=.10, hood='flat', shutters=k.door), sash_window(b, 4.95, g + 2 * f + .7, .85, 1.45, 0, k, frame=.10, hood='flat', shutters=k.door), sash_window(b, 1.7, g + 2 * f + .7, .85, 1.45, 0, k, frame=.10, hood='flat'), closed_shutters(b, 4.95, g + .62, .85, 1.55, 0, k, k.door, .10), bath_window(b, 2.0, g + 1.1, k, .5, .6)]
        b.wall(0, DEEP, g, h, 0, sh, k.wall, .14, k.sash); b.wall(0, DEEP, BASE, g, 0, [], pl); band(b, g - .12, k.trim, [(0, 0), (.05, .03), (.06, .10), (.12, .14), (.12, .18), (0, .22)]); band(b, g + 2 * f - .06, k.trim); b.box(DEEP - .16, DEEP, -.035, 0, g + .10, h, k.post, 'b'); b.box(0, .14, -.035, 0, g + .10, h, k.post, 'b')
        patch(b, 3.15, g + .5, .95, .8, -.02, k.rust, -2); patch(b, 6.05, g + f + .25, .6, .5, -.02, as_(k.zinc, 'tin2'), 1.5); ac_unit(b, 3.15, 0, g + 2 * f + .3, k); stove(b, 3.7, g + f + 1.55, k, 1.0); waste(b, 2.75, h - .4, -1.2, ((g + .9, -.4), (g + f + .5, .4))); gasline(b, 6.62, -1.2, g - .3, k); wires(b, .3, 6.6, g + .30, k, ((3.4, 1.2),)); hang(b, 4.55, 6.45, g + 2 * f + .42, k, 4, .42)
        fl, fb = flowering('bouga', '#c02f78', '#ec6aa8', '#d43f86'); b.tube([(.42, -.05, -1.2), (.36, -.08, .6), (.5, -.05, 2.2)], .04, k.bark, 5); creeper(b, [(.42, .7, .5), (.45, 2.0, 1.0), (.60, 3.3, 1.35), (.55, 4.6, 1.3), (.62, 5.9, 1.1), (.5, 7.2, .8), (.6, 8.1, .4)], k, k.leafs[0], fb, .46, 20, .155, thick=.20, flower=fl, share=.65)
    with b.at(x=w, rot=90): b.wall(0, DEEP, BASE, h, 0, [], k.plain)
    hanging(b, 2.33, 0, g + 1.95, 'manav', k, .70, .86)
    b.wall(0, w, BASE, h, 0, holes, k.wall, .18, k.trim); roof_hip(b, 0, w, 0, DEEP, h + .08, k, 23, chimney=(3.4, .5), stack='brick'); H.gutter(b, -.35, w + .35, -.47, h + .02, k); pipe(b, .08, 0, h - .1, g + .3, k, .04); H.cables(b, 0, w, 0, g + .16, k, 2, 2); b.extras = dict(kind='house', wall=w, door=.4, floors=4, shop=[x0, x1]); return b


def house_ruin(lit=0.0):
    """Front of a house that burnt down long ago: thick walls, no roof, plants in the windows; inside one still sees the paint of the rooms."""
    b = B('house_ruin', 13); k = Kit(13, '#efe8da', '#d9cfbb', 1.0, '#6f5b48', lit=0, peel=1.25, under='rubble', bare='#6f6152'); w = 6.2; t = .52; D = 6.2; g = 3.7; f = 2.9; Z = .10; rb = S.stone('r_rub', 'rubble', ('#a99c86', '#8f8471', '#bfb199', '#a0705a'), size=.26, seed=5, moss=.55, dirt=.6); st = S.stone('r_st', 'smooth', ('#b4a992', '#ccc2ae'), seed=4, dirt=.7, moss=.3); m = render('r_wall', '#efe8da', 1.0, 13, 1.0, 'rubble', peel=1.22)
    # front in three parts: ground floor, high left part, low right part
    hl = [(.70, 1.55, 1.15, 2.75, .20), (2.35, 3.55, Z, 2.72, .45), (4.55, 5.40, 1.15, 2.75, .20)]; b.wall(0, w, BASE, g, 0, hl, m, t, rb)
    up = [(.62, 1.52, g + .72, g + 2.42, .20), (2.50, 3.40, g + .72, g + 2.42, .20)]; za = g + 2.9; b.wall(0, 4.05, g, za, 0, up, m, t, rb)
    def crest(P, zl):                                                         # broken top with thickness; P from left to right
        b.face([(P[0][0], 0, zl), (P[-1][0], 0, zl)] + [(p[0], 0, p[1]) for p in P[::-1]], m)
        for a, c in zip(P, P[1:]): b.quad((a[0], 0, a[1]), (c[0], 0, c[1]), (c[0], t, c[1] + .06), (a[0], t, a[1] - .05), rb)
    crest([(0, za + .95), (.35, za + 1.02), (.62, za + .80), (1.02, za + .86), (1.30, za + .52), (1.85, za + .60), (2.10, za + .34), (2.75, za + .40), (3.10, za + .16), (3.60, za + .20), (4.05, za - .0)], za)
    R_ = [(4.05, za), (4.05, g + 1.75), (4.32, g + 1.48), (4.62, g + 1.55), (4.62, g + .72), (5.48, g + .72), (5.48, g + 1.12), (5.80, g + 1.05), (6.0, g + .78), (6.2, g + .84)]; b.quad((4.05, 0, g + 1.75), (4.05, t, g + 1.70), (4.05, t, za), (4.05, 0, za), rb); b.face([(4.05, 0, g), (6.2, 0, g)] + [(p[0], 0, p[1]) for p in R_[1:][::-1]], m)
    for a, c in zip(R_[1:], R_[2:]): b.quad((a[0], 0, a[1]), (c[0], 0, c[1]), (c[0], t, c[1]), (a[0], t, a[1]), rb)
    # stone frames, an old cornice between the floors
    for q in (hl[0], hl[2], *up): x, x_, z0, z1, a = q; [b.box(u, u + .14, -.035, .02, z0, z1 - a, st, 'bu') for u in (x - .14, x_)]; b.bevbox(x - .20, x_ + .20, -.09, .04, z0 - .10, z0, st, .015, 'b'); A_, C_ = arch_pts(x, x_, z1 - a, a, 8), arch_pts(x - .14, x_ + .14, z1 - a, a + .14, 8); loft(b, [[(p[0], -.035, p[1]) for p in A_], [(p[0], -.035, p[1]) for p in C_], [(p[0], .0, p[1]) for p in C_]], st)
    A_, C_ = arch_pts(2.35, 3.55, 2.27, .45, 10), arch_pts(2.13, 3.77, 2.27, .67, 10); loft(b, [[(p[0], -.06, p[1]) for p in A_], [(p[0], -.06, p[1]) for p in C_], [(p[0], .0, p[1]) for p in C_]], st); [b.bevbox(u, u + .22, -.06, .02, Z, 2.27, st, .015, 'bu') for u in (2.13, 3.55)]; console(b, 2.95, -.05, 2.98, .10, .34, st, .17); steps(b, 2.05, 3.85, Z, 1, st, first=.50, mb=k.stone)
    mould(b, [(0, .02), (0, 0), (2.02, 0)], g - .12, CORNICE[:-1] + [(0, .30)], st); mould(b, [(2.02, 0), (3.5, 0)], g - .12, [(0, 0), (.05, .03), (.06, .10), (0, .13)], st); mould(b, [(4.4, 0), (w, 0), (w, .02)], g - .12, CORNICE[:-1] + [(0, .30)], st); b.box(-.03, w + .03, -.06, 0, -1.5, .10, k.stone, 'b'); b.box(-.03, 2.13, -.06, 0, .10, .55, k.stone, 'b'); b.box(3.77, w + .03, -.06, 0, .10, .55, k.stone, 'b'); b.box(-.03, w + .03, -.06, 0, BASE, -1.5, k.stone, 'b')
    # door behind sheet metal, one window walled up, the other one open
    cs = S.metal('r_corr', '#8d9698', .75, 4, gloss=.55, bare=True, ribs=.09, rib_depth=.03); b.quad((2.35, .20, Z), (3.55, .20, Z), (3.55, .20, 2.72), (2.35, .20, 2.72), k.dark); [b.box(u, v, .10, .14, Z, zt, cs, 'b') for u, v, zt in ((2.36, 2.98, 2.42), (2.92, 3.54, 2.28))]; [b.box(2.36, 3.54, .06, .10, zz, zz + .11, k.wood, 'b') for zz in (.75, 1.85)]; b.quad((4.55, .16, 1.15), (5.40, .16, 1.15), (5.40, .16, 2.75), (4.55, .16, 2.75), oldbrick('r_fill', '#a86f56', '#80543f', '#b3a792', .20, .10, 5, lime=.5)); [b.tube([(x, .06, 1.17), (x, .06, 2.66)], .011, k.rust, 4) for x in np.arange(.80, 1.52, .15)]; [b.box(.70, 1.55, .045, .075, z, z + .03, k.rust, 'b') for z in (1.45, 2.25)]
    im = canvas(330, 210, '#f4efe2'); write(im, 'DİKKAT', (165, 48), 66, '#c0281f'); write(im, 'TEHLİKELİ YAPI', (165, 116), 46, '#22262a'); write(im, 'girmeyiniz', (165, 168), 40, '#22262a', 'BarlowCondensed-600'); board(b, 2.56, 3.34, 1.18, 1.68, .06, wide(S.printed('r_warn', art(im), .5, .6), 1.8), k.wood, .02, .02); plate_no(b, 3.84, 2.05, 17, k)
    # what is left of the bay: two rusty girders and a strut
    [b.box(x, x + .10, -.62 + .2 * i, .1, g - .02, g + .12, k.rust, 'b') for i, x in enumerate((4.35, 5.55))]; strut(b, 5.60, 0, g - .06, .50, .7, paint('r_oak', '#8b7a66', 'v', .9, 3, '#6d5c4a'))
    # inside: floor, back wall, party wall on the right with the colours of the rooms
    def rooms(q):
        a = rb.f(q); n = q.fbm(1.1, 6, .62, 21); z = q.z - .3; fl = np.clip(np.floor(z / 2.95), 0, 2).astype(int); pal = np.stack([C('#8fb3b0'), C('#d9a08c'), C('#d8c27a')]); c = sc(pal[fl], .75 + .4 * q.fbm(3, 4, .6, 22)); da = step((z % 2.95), .95, .93) * (fl == 0); c = mix(c, C('#efe6d2') * .8, step(np.abs((z % 2.95) - 1.0), .05, .04) * .8); c = mix(c, sc(C('#6f8f86'), .8 + .3 * n), da); beam = ((z % 2.95) > 2.62) & (((q.y * 2.2) % 1) < .32); keep = step(n, .58, .56) * step(q.fbm(.5, 4, .6, 24), .70, .66); cc = mix(a['c'], c, keep); cc = np.where(beam[:, None], C('#1d1813'), cc); band = (z % 2.95) > 2.62; cc = np.where((band & ~beam)[:, None], a['c'] * .8, cc); return dict(c=cc, h=np.where(keep > .5, .012, a['h'] - .01), paint=0.0, rough=.9)
    rm = Mat('r_rooms', rooms, avg='#a59c88', rough=.9, spec=.2); b.quad((0, t, .02), (w, t, .02), (w, D, .30), (0, D, .30), S.stone('r_floor', 'rubble', ('#8a7f6c', '#a99c86', '#7a4f3e', '#6f6656'), size=.20, seed=9, moss=.7, dirt=.9))
    P = [(D, 0), (D, 4.6), (5.3, 5.0), (4.7, 6.2), (3.8, 6.5), (3.1, 7.3), (2.2, 7.1), (1.5, 6.3), (.9, 5.2), (t, 5.0), (t, 0)]; b.face([(w - .35, y, z) for y, z in P[::-1]], rm); [b.quad((w - .35, a[0], a[1]), (w - .35, c[0], c[1]), (w, c[0], c[1]), (w, a[0], a[1]), rb) for a, c in zip(P[1:9][::-1], P[2:10][::-1])]
    Q_ = [(0, 4.3), (.8, 4.9), (1.7, 4.4), (2.5, 5.6), (3.3, 5.3), (3.9, 3.8), (4.9, 4.1), (w, 4.7)]; b.wall(0, w, 0, 3.4, D, [(1.0, 1.9, 1.0, 2.7, .2), (3.6, 4.5, 1.0, 2.7, .2)], rm, .35, rb); b.face([(0, D, 3.4), (w, D, 3.4)] + [(p[0], D, p[1]) for p in Q_[::-1]], rm); [b.quad((a[0], D, a[1]), (c[0], D, c[1]), (c[0], D + .4, c[1]), (a[0], D + .4, a[1]), rb) for a, c in zip(Q_, Q_[1:])]
    with b.at(x=w, rot=90): b.wall(0, D, BASE, 0, 0, [], rb); b.face([(y, 0, z) for y, z in P], rb)
    ob_ = S.wood('r_stub', '#5d4735', 'v', 0, .9, 7)
    with left(b, D): ivy(b, [(.7, -1.2, .8), (.9, .4, 1.3), (.7, 2.0, 1.5), (1.1, 3.4, 1.2), (.9, 4.4, .6)], k, .5, 22); b.box(0, D + .03, -.05, 0, BASE, -1.0, k.stone, 'bu'); b.box(0, D + .03, -.05, 0, -1.0, .35, k.stone, 'b'); b.box(0, D + .05, -.07, 0, .35, .42, st, 'b'); band(b, g - .02, st, x1=D); quoins(b, st, .42, g - .06, .50, .34, .035, x=D); quoins(b, st, g + .14, za + .7, .50, .34, .035, x=D); [b.bevbox(x, x + .20, -.24 - .10 * (i % 3), .02, g - .42, g - .20, ob_, .02, 'b') for i, x in enumerate((.55, 1.35, 2.15, 2.95, 3.75, 4.55, 5.35))]; [tie(b, x, z, k.rust, .30, a) for x, z, a in ((3.45, g + .75, 12), (5.35, g + 2.6, -10))]; stone_frame(b, 2.2, 1.2, .8, 1.5, 0, st, .14); stone_frame(b, 4.35, g + .75, .8, 1.45, 0, st, .14); b.quad((4.35, .12, g + .75), (5.15, .12, g + .75), (5.15, .12, g + 2.20), (4.35, .12, g + 2.20), k.brick2); b.box(4.21, 4.35, 0, .30, g + .60, g + 2.34, rb, 'f'); b.box(5.15, 5.29, 0, .30, g + .60, g + 2.34, rb, 'f'); b.box(4.21, 5.29, 0, .30, g + 2.20, g + 2.34, rb, 'f'); b.box(4.21, 5.29, 0, .30, g + .60, g + .75, rb, 'f'); brick_arch(b, 4.2, 5.3, g + 2.38, .16, 0, k.brick, .22, 9); fern(b, 4.75, 0, g + .75, k, S.leaf('fern', '#4f7a3a', '#8fae52', 3), 7, .34); fern(b, 2.6, 0, 1.2, k, S.leaf('fern', '#4f7a3a', '#8fae52', 3), 7, .32); grass(b, .2, 6.0, -.05, .42, S.leaf('grass', '#7d8f45', '#b9b56a', 7), 16, .28); wide(k.plain, 1.2)
    with left(b, D): W_ = [(0, 4.3), (.9, 4.9), (1.6, 4.4), (2.3, 5.4), (3.2, 5.9), (3.9, 7.0), (4.6, 6.8), (5.2, 7.4), (D, za + .95)]; ps = mended(advert(k.plain, 'r_ad', ad_words([('YAZLIK', .24, .62, '#f3e6c6'), ('SİNEMA', .62, .86, '#f3e6c6')], 2.35, 1.75, 80, '#3f6f7c', '#f3e6c6'), 4.18, 6.42, .72, 2.72, .55, .84, 9, .05), 'r_side', [(2.4, .6, 1.0, .9, 'brick'), (3.8, 4.7, .9, .6, 'brick'), (6.4, 6.6, .6, .8, 'brick'), (5.4, .3, .9, .5, 'cement'), (3.4, 3.3, .35, 1.0, 'soot')], 10); b.wall(0, D, BASE, 4.0, 0, [(2.2, 3.0, 1.2, 2.7, .0)], ps, .35, rb); b.quad((4.35, 0, 4.0), (5.15, 0, 4.0), (5.15, 0, g + .75), (4.35, 0, g + .75), ps); b.face([(0, 0, 4.0), (4.35, 0, 4.0), (4.35, 0, g + 2.20), (5.15, 0, g + 2.20), (5.15, 0, 4.0), (D, 0, 4.0)] + [(p[0], 0, p[1]) for p in W_[::-1]], ps); [b.quad((a[0], 0, a[1]), (c[0], 0, c[1]), (c[0], .4, c[1]), (a[0], .4, a[1]), rb) for a, c in zip(W_, W_[1:])]
    ob = S.wood('r_beam', '#4d3a2b', 'u', 0, .9, 6); [b.tube([p, q], .10, ob, 6, caps=True) for p, q in (((.6, 1.4, .3), (4.4, 2.9, 4.0)), ((1.6, 3.4, .3), (5.6, 2.2, 3.2)), ((3.0, 1.5, .4), (5.7, 4.6, 1.6)))]; [b.blob(x, y, .25, r_, r_ * .8, r_ * .45, k.rubble, i, .6, 8, 5) for i, (x, y, r_) in enumerate(((1.2, 1.6, .8), (3.2, 2.6, 1.1), (4.8, 1.5, .8)))]
    # nature moves in
    iv, ib = S.leaf('ivy_l', '#3f6a34', '#7d9f4c', 5), hedge('ivy_b', '#33582a', '#6a8f3a', 8, .10); creeper(b, [(5.75, .2, .7), (5.95, 1.4, .9), (5.7, 2.8, 1.1), (5.9, 4.1, .9)], k, iv, ib, .42, 26, .13, stem=.05); creeper(b, [(3.95, g + .3, .5), (4.1, g + 1.0, 1.0), (3.95, g + 2.0, .8), (3.7, za, .6)], k, iv, ib, .36, 24, .12); lf, fb = S.leaf('fig_l', '#4f7d36', '#93b050', 6), hedge('fig_b', '#3a632a', '#7fa13e', 9, .16)
    b.tube([(2.3, 2.6, .2), (2.5, 2.5, 2.6), (2.2, 2.4, 4.6), (2.6, 2.3, 6.4)], [.16, .13, .10, .06], k.bark, 7); bush(b, 2.6, 2.4, 7.6, 1.7, 1.2, 1.15, k, lf, fb, 230, .25, 5, lump=6, seg=(11, 7)); bush(b, 2.95, .55, g + 1.25, .62, .4, .55, k, lf, fb, 60, .20, 7, lump=3); bush(b, 1.05, .40, 1.35, .42, .28, .36, k, iv, ib, 40, .13, 8, lump=3); bush(b, 5.05, .30, g + .95, .50, .34, .36, k, iv, ib, 44, .13, 9, flower=k.flowers[1], share=.3, lump=3)
    gm = S.leaf('grass', '#7d8f45', '#b9b56a', 7); [grass(b, a, c, y, z, gm, n, .30) for a, c, y, z, n in ((.05, .55, .25, za + .95, 9), (1.1, 1.9, .25, za + .55, 9), (2.7, 3.5, .25, za + .2, 9), (5.5, 6.15, .25, g + .95, 9), (3.8, 6.1, -.05, .02, 16), (.1, 2.0, -.05, .02, 14), (.7, 1.5, .12, g + .72, 7))]; [fern(b, x, 0, z, k, S.leaf('fern', '#4f7a3a', '#8fae52', 3), 6, .30) for x, z in ((1.95, g - .15), (4.2, 2.9))]; gull(b, .30, .28, za + 1.02, k, 15); b.extras = dict(kind='house', wall=w, door=2.95, floors=2, ruin=True); return b


# ==================================================================================================== the houses
def house_c(lit=0.0):
    """The narrowest of the row: gable towards the street, one polygonal bay with a balcony on top, door up five steps."""
    b = B('house_c', 21); k = Kit(21, '#f1ece1', '#f6f1e6', 0.5, '#2f5a66', lit=lit); w = 3.6; g = 4.0; f1 = 2.9; f2 = 2.7; h = g + f1 + f2; holes = []
    plinth(b, w, .98, k.rubble, k, gaps=[(.37, 1.61, .84)]); holes.append(H.door(b, .50, .86, .98, 2.42, 0, k, leaves=2, steps=0, lamp=False)); holes.append(sash_window(b, 2.18, 1.42, .84, 1.42, 0, k, arch=.13, hood='none', grille=True))
    steps(b, .26, 1.76, .86, 6, k.step, side=1, d=.98, mb=k.stone); rail(b, [(.32, -.94, .86), (1.74, -.94, .86), (3.15, -.94, .86 - .165 * 5)], k)
    zb = g + .06; zt = g + f1 - .16; p = poly(.36, 3.24, .82, .62); bay(b, p, zb, zt, k, (1, 2, 1), ww=.60, wh=1.62, sill=.72, under='corbel', top=False, fh=.44); mould(b, p, zt, [(0, 0), (.05, .03), (.06, .09), (.14, .14), (.16, .20), (.16, .26), (0, .27)], k.trim, caps=False)
    b.face([(q[0], q[1], zt + .265) for q in off(p, .1)], k.lead); rail(b, [(*q, zt + .27) for q in off(p, .06)], k, .86, .12)
    z2 = zt + .30; holes.append((1.30, 2.30, z2, z2 + 2.14, 0)); pane(b, 1.30, 1.79, z2, z2 + 2.14, .10, k, .07, 3, 1); pane(b, 1.81, 2.30, z2, z2 + 2.14, .10, k, .07, 3, 1); b.box(1.79, 1.81, .09, .15, z2, z2 + 2.14, k.sash, 'b'); b.box(1.21, 2.39, -.035, .02, z2 + 2.14, z2 + 2.24, k.trim, 'b'); [b.box(x, x + .09, -.035, .02, z2, z2 + 2.14, k.trim, 'b') for x in (1.21, 2.30)]
    for x in (.36, 2.66): holes.append(sash_window(b, x, z2 + .62, .58, 1.52, 0, k, frame=.08, hood='none', cols=1, flowers=x < 1))
    b.cornice(0, w, 0, g - .20, STRING, k.trim); b.cornice(0, w, 0, h - .16, [(0, 0), (.04, .03), (.05, .09), (.09, .13), (0, .16)], k.trim)
    k.plain = mended(advert(k.plain, 'c_ad', ad_tailor(), 3.75, 6.25, .95, 3.55, .40, .88, 4, .001), 'c_side', [(5.9, 7.7, .9, .55, 'brick'), (3.6, -.3, .9, .85, 'brick'), (3.4, 6.2, .5, .75, 'brick'), (4.4, 4.7, .65, .5, 'fresh'), (5.6, .3, .7, .5, 'cement')], 3)
    with left(b):
        sh = [sash_window(b, 5.0, g + .85, .78, 1.45, 0, k, frame=.09, hood='cornice', shutters=k.door, flowers=True), sash_window(b, 5.0, g + f1 + .65, .78, 1.40, 0, k, frame=.09, hood='flat', shutters=k.door), blind(b, 3.45, g + .95, .66, 1.25, k), bath_window(b, 3.5, g + f1 + 1.05, k, .5, .6)]
        b.box(1.15, 2.45, -.32, 0, BASE, h - .5, k.plain, 'bu'); loft(b, [[(1.15, 0, h - .5), (1.15, -.32, h - .5), (2.45, -.32, h - .5), (2.45, 0, h - .5)], [(1.42, 0, h - .1), (1.42, -.32, h - .1), (2.18, -.32, h - .1), (2.18, 0, h - .1)]], k.trim); b.box(1.42, 2.18, -.32, .20, h - .1, h + 1.35, k.brick2, 'd'); b.cornice(1.42, 2.18, -.32, h + 1.12, [(0, 0), (.05, .04), (.05, .10), (0, .13)], k.marble); [b.lathe([(.10, 0), (.09, .30), (.12, .32), (.12, .38)], k.terra, 8, x, -.06, h + 1.35) for x in (1.62, 1.98)]; band(b, g - .20, k.trim, STRING, 2.45); band(b, g - .20, k.trim, STRING, 0, 1.15); quoins(b, k.post, .98, h - .05)
        base(b, k, .30); pipe(b, 2.62, 0, h - .1, -1.4, k); waste(b, 2.98, h - .6, -1.2, ((g + f1 + .9, .5), (g + .4, .45))); gasline(b, 6.45, -1.2, 3.1, k); wires(b, 2.7, 6.8, g + .22, k, ((4.6, 3.6),)); hang(b, 4.75, 6.25, g + f1 + .40, k, 9, .40); ivy(b, [(.55, -1.2, .8), (.5, .4, 1.0), (.62, 1.8, 1.1), (.5, 2.9, .6)], k, .46, 26)
    body(b, w, h, k, holes, side_holes=sh); front_gable(b, w, h, k, 35, teeth=5, hole=(w / 2, h + .62, .25), chimney=(2.9, 3.0)); H.cables(b, 0, w, 0, g - .02, k, 3, 5)
    pot(b, .55, -.72, .86, k, s=.9, flower=1); pot(b, .92, -.40, zt + .27, k, s=.8); plate_no(b, .10, 2.55, 14, k); H.wall_lamp(b, 1.86, 0, 2.75, k); nazar(b, 1.99, 2.35, k)
    b.extras = dict(kind='house', wall=w, door=1.0, floors=3); return b


def house_d(lit=0.0):
    """Big timber house, never painted: two floors on props over the street, middle part further out with a gable, wide eaves."""
    b = B('house_d', 22); k = Kit(22, '#7a5a42', '#d6c7aa', 0.62, '#4f7a6a', boards=0.19, natural=True, bare='#6f5b48', sash='#e6dccb', lit=lit); gr = render('d_ground', '#efe8da', 0.62, 5, 1.0, 'rubble'); w = 8.4; g = 3.35; f = 2.86; h = g + 2 * f; o = .70; oc = 1.22; holes = []
    plinth(b, w, .62, k.stone, k, top=False, gaps=[(3.2, 5.2, .10)]); holes.append(H.door(b, 3.35, .12, 1.7, 2.72, 0, k, arch=.55, steps=0, lamp=False)); steps(b, 3.15, 5.25, .12, 1, k.step, first=.42, mb=k.stone)
    for i, x in enumerate((.62, 1.92, 5.95, 7.15)): holes.append(sash_window(b, x, 1.12, .74, 1.42, 0, k, hood='none', grille=True, cols=2) if i != 1 else closed_shutters(b, x, 1.12, .74, 1.42, 0, k, k.door))
    grs = mended(gr, 'd_side', [(5.4, .2, 1.1, .8, 'brick'), (1.0, 1.7, .8, 1.0, 'brick'), (3.4, .1, .7, .55, 'cement'), (3.55, 2.9, .3, .8, 'wet')], 4)
    with left(b): gsh = [sash_window(b, 5.45, 1.15, .62, 1.05, 0, k, .16, hood='none', frame=.10, cols=1, grille=True), blind(b, 1.9, .95, .72, 1.05, k, st=k.stone)]
    body(b, w, g, k, holes, wall=gr, side=grs, side_holes=gsh); p = [(0, 0), (0, -o), (2.72, -o), (2.72, -oc), (5.68, -oc), (5.68, -o), (w, -o), (w, 0)]; sh = k.door
    bay(b, p, g, h, k, (0, 2, 0, 3, 0, 2, 0), floors=2, ww=.80, wh=1.72, sill=.66, under='mould', top=False, hood='none', panels=False, mid=[(0, 0), (.05, .03), (.06, .16), (.10, .20), (0, .24)])
    for i, x in enumerate((.10, 1.36, 2.66, 5.74, 7.04, 8.30)): strut(b, x, 0, g - .08, o * .98, .95, k.trim)
    for x in (2.9, 5.5): strut(b, x, 0, g - .08, oc * .98, 1.05, k.trim, .15)
    with left(b):
        sd = []
        for i, (x, z) in enumerate(((5.0, g + .7), (2.4, g + .7), (5.0, g + f + .7), (2.4, g + f + .7))): sd.append(sash_window(b, x, z, .82, 1.6, 0, k, hood='flat', frame=.10, flowers=i == 2, shutters=k.door if i == 3 else None) if i not in (0, 1) else closed_shutters(b, x, z, .82, 1.6, 0, k, k.door, .10)) if i else None
        b.wall(0, DEEP, g, h, 0, sd, k.wall, .12, k.sash); b.box(0, DEEP, -.05, 0, g - .10, g + .10, k.trim, 'b'); b.box(0, DEEP, -.035, 0, g + f - .05, g + f + .11, k.trim, 'b'); patch(b, 3.62, g + .55, .75, .7, -.02, k.rust, 1.5); patch(b, .55, g + 1.3, .8, .55, -.02, as_(k.zinc, 'tin2'), -2)
        sq = rect(4.35, 6.25, .50); bay(b, sq, g + .18, g + f - .18, k, (0, 2, 0), ww=.72, wh=1.40, sill=.62, under='strut', nf=2, top=True, hood='none', panels=False); [b.box(x, x + .15, -.035, 0, g + .1, h, k.trim, 'b') for x in (0, DEEP - .15)]
        stove(b, 3.55, g + f + 1.35, k, 1.15); ac_unit(b, .55, 0, g + f + .35, k); hang(b, 2.0, 3.6, g + .52, k, 12, .42); wires(b, .3, 6.9, g - .30, k, ((3.3, 1.4),)); waste(b, 1.65, g - .15, -1.2); gasline(b, 6.5, -1.2, g - .5, k)
        [b.box(x, x + .05, -.13, -.07, 1.02 + j * .34, 1.08 + j * .34, k.wood, '') for x, j in ()]; [b.box(2.35, 5.15, -.13, -.08, z, z + .07, k.wood) for z in (2.12, 2.50)]; [b.box(x, x + .045, -.12, -.09, 2.15, 2.54, k.wood, 'ud') for x in np.linspace(2.55, 4.95, 9)]; [b.tube([(x, 0, 2.62), (x, -.17, 2.60), (x, -.17, 2.08), (x, 0, 2.05)], .012, k.iron, 4) for x in (2.75, 4.7)]
    with b.at(x=w, rot=90): b.wall(0, DEEP, g, h, 0, [], k.wall)
    patch(b, 6.2, g + .06, 1.05, .52, -o - .02, k.rust, -1.0); patch(b, .42, g + f + .12, .7, .46, -o - .02, as_(k.zinc, 'tin2'), 1.2)
    for x in (.12, 1.36, 2.6, 5.8, 7.04, 8.28): console(b, x, -o, h - .02, .62, .50, k.trim, .10)
    roof_hip(b, 0, w, -o, DEEP, h, k, 21, .78, chimney=(2.1, .6))
    with b.at(x=2.72): zr = front_gable(b, 2.96, h + .02, k, 30, over=.30, side=.26, y0=-oc, y1=2.6, wall=k.wall, teeth=4, hole=(1.48, h + .40, .20))
    s_ = math.tan(math.radians(21)); dormer(b, 6.0, 1.45, .80, -o + 1.15, h + (.78 + 1.15) * s_ - .02, 21, k, side=k.wall, whole=True); H.gutter(b, -.7, w + .7, -o - .83, h - .05, k); pipe(b, 8.18, -o, h - .2, g - .1, k, .04); H.cables(b, 0, w, 0, g - .55, k, 3, 7)
    with b.moving(wind=lambda q: max(0, min(1, (g + f + .30 - q[2]) * .8))): BB.laundry(b, (5.75, -o - .35, g + f + .34), (8.3, -o - .35, g + f + .40), k, 11)
    plate_no(b, 5.32, 2.2, 7, k); pot(b, 5.06, -.20, .12, k, s=1.1, flower=0); b.extras = dict(kind='house', wall=w, door=4.2, floors=3); return b


def house_e(lit=0.0):
    """Stone and brick in bands, like the oldest merchants' houses of Fener: upper floors on stone corbels, iron shutters, brick cornice."""
    b = B('house_e', 23); k = Kit(23, '#efe8da', '#d9d0bf', 0.6, '#57443a', lit=lit, sash='#d8cdb8'); m = banded('e_wall', 3); st = S.stone('e_stone', 'smooth', ('#b9ad98', '#d2c8b4'), seed=4, dirt=0.6); w = 6.4; g = 4.2; f = 2.82; h = g + 2 * f; o = .46; holes = []; k.plain = m; k.trim = paint('e_wood', '#a79a86', 'u', .6, 4, '#75624d')
    plinth(b, w, .55, k.stone, k, top=False, gaps=[(4.18, 5.92, .32)]); holes.append(iron_door(b, 4.45, .34, 1.20, 2.75, 0, k, arch=.60, m=k.rust)); steps(b, 4.10, 6.0, .34, 2, k.step, first=.5, mb=k.stone)
    for x in (.75, 2.45): stone_frame(b, x, 1.55, .78, 1.05, 0, st); holes.append(sash_window(b, x, 1.55, .78, 1.05, 0, k, .22, hood='none', frame=0, sill=False, grille=True)); brick_arch(b, x - .10, x + .88, 2.88, .22, 0, k.brick)
    b.wall(0, w, BASE, g, 0, holes, m, .24, st); b.quad((0, 0, g), (w, 0, g), (w, -o, g), (0, -o, g), st); p = rect(0, w, o); top = []
    for i in range(5): corbel(b, .22 + (w - .44) * i / 4, 0, g + .02, o * .96, st, .30, 3, .24)
    mould(b, p, g, [(0, -.04), (.05, .0), (.05, .12), (0, .16)], st, caps=False); ang = ((100, 160), (165, 168), (0, 0), (150, 95), (168, 120), (0, 12), (160, 165), (110, 150)); n = 0
    for fl in range(2):
        for x in (.62, 2.08, 3.56, 5.02):
            z = g + fl * f + .82; ww, hh = .74, 1.42; stone_frame(b, x, z, ww, hh, -o, st, .13); a = ang[n]; n += 1; brick_arch(b, x - .12, x + ww + .12, z + hh + .18, .15, -o, k.brick, .22, 9)
            if a == (0, 0): b.quad((x, -o + .15, z), (x + ww, -o + .15, z), (x + ww, -o + .15, z + hh), (x, -o + .15, z + hh), k.dark); top.append((x, x + ww, z, z + hh, 0)); iron_shutters(b, x, z, ww, hh, -o + .06, k.rust, 0, 0)
            else: top.append(sash_window(b, x, z, ww, hh, -o, k, .20, hood='none', frame=0, sill=False)); iron_shutters(b, x, z, ww, hh, -o - .03, k.rust, *a)
        if fl: mould(b, p, g + f - .02, [(0, 0), (.04, .02), (.04, .10), (0, .13)], st, caps=False)
    b.wall(0, w, g, h, -o, top, m, .20, st)
    for x, r in ((0, -90), (w, 90)):
        with b.at(x=x, y=0 if r < 0 else -o, rot=r): b.wall(0, o, g, h + .36, 0, [], m)
    with left(b):
        sd = []
        for x, z in ((4.9, g + .85), (4.9, g + f + .85), (1.2, g + f + .85), (1.2, g + .85)): stone_frame(b, x, z, .7, 1.3, 0, st, .13); sd.append(sash_window(b, x, z, .7, 1.3, 0, k, .20, hood='none', frame=0, sill=False)); iron_shutters(b, x, z, .7, 1.3, -.03, k.rust, 150, 165)
        A = arch_pts(4.55, 6.15, 1.35, .75); b.face([(4.55, .16, -.6), (6.15, .16, -.6)] + [(q[0], .16, q[1]) for q in (A if A[0][0] > A[-1][0] else A[::-1])], k.brick2); sd.append((4.55, 6.15, -.6, 2.10, .75)); ring(b, 4.55, 6.15, 1.35, .75, 0, st, .26, .05, 11); [b.box(x, x + .26, -.05, 0, -.6, 1.35, st, 'b') for x in (4.29, 6.15)]; b.box(4.85, 5.85, .10, .16, .25, 1.30, st, 'b'); pane(b, 4.98, 5.72, .38, 1.18, .045, k, .05, 2, 2)
        b.box(0, DEEP, -.06, 0, g - .06, g + .12, st, 'b'); b.box(0, DEEP, -.05, 0, g + f - .02, g + f + .12, st, 'b'); quoins(b, st, .55, g - .1, .46, .30, .03); tie(b, 3.3, g + f + .4, k.iron, .34, 20) ; tie(b, 6.35, g + .5, k.iron, .30, 45); stove(b, 2.35, g + f + 1.2, k, 1.1); pipe(b, 4.12, 0, h + .1, -1.2, k); wires(b, .2, 6.8, g - .30, k, ((6.5, 2.0),)); ivy(b, [(1.0, -1.2, .9), (1.1, .4, 1.4), (1.0, 1.9, 1.7), (1.3, 3.4, 1.5), (.6, 4.7, 1.0), (.42, 6.2, .9), (.6, 7.3, 1.0), (.38, 8.6, .7), (.5, 9.5, .35)], k, .55, 22); ivy(b, [(1.6, 1.3, .9), (2.5, 2.3, 1.1), (3.0, 3.4, .9), (2.75, 4.5, .55)], k, .46, 24, stem=.02); ivy(b, [(2.2, 1.0, .5), (3.2, 1.2, .8), (3.75, 1.75, .5)], k, .36, 26, stem=.02)
        b.wall(0, DEEP, BASE, h + .36, 0, sd, m, .2, st); b.box(2.7, 3.9, -.36, 0, g - .5, h + .2, m, 'bu'); b.prism([(2.7, g - .5), (3.05, g - 1.1), (3.55, g - 1.1), (3.9, g - .5)], -.20, 0, m)
    with b.at(x=w, rot=90): b.wall(0, DEEP, BASE, h + .36, 0, [], m)
    zt, reach = dogtooth(b, (-.02, -o), (w + .02, -o), h + .02, k.brick, 3); roof_x(b, 0, w, -o - reach + .06, DEEP, zt + .12, k, 22, .10, .10, soffit=False)
    with b.at(x=.0): b.box(-.36, .24, 3.1, 4.3, h, h + 3.1, m, 'u'); b.cornice(-.36, .24, 3.1, h + 2.95, [(0, 0), (.07, .04), (.07, .12), (0, .15)], st); [b.lathe([(.10, 0), (.09, .32), (.12, .34), (.12, .40)], k.terra, 8, -.06, yy, h + 3.1) for yy in (3.4, 3.8)]
    im = canvas(200, 120); write(im, '1892', (100, 60), 74, '#6b6152'); b.bevbox(3.47, 4.01, -.05, 0, 2.62, 2.95, k.marble, .02, 'b'); b.quad((3.49, -.054, 2.64), (3.99, -.054, 2.64), (3.99, -.054, 2.93), (3.49, -.054, 2.93), wide(on(k.marble, 'e_date', art(im), lambda P: ((P[:, 0] - 3.49) / .5, (P[:, 2] - 2.64) / .29), .2), 1.6))
    gull(b, 4.7, 2.95, zt + 1.62, k, 160); pipe(b, 6.22, -o, h - .05, g - .2, k, .045); meter(b, 3.72, .95, k); H.cables(b, 0, w, 0, g - .75, k, 3, 9); b.extras = dict(kind='house', wall=w, door=5.05, floors=3); return b


def house_f(lit=0.0):
    """Sixties house that nobody has painted since: balconies, roller blinds, dishes, a roof full of things. On its LEFT wall of bare hollow
    bricks a painted cat, four storeys high (place it where the left side is free)."""
    b = B('house_f', 24); k = Kit(24, '#f0ebe0', '#e4ddd0', 0.80, '#6b6f70', lit=lit, peel=1.15); w = 5.2; g = 3.15; f = 2.82; h = g + 3 * f; holes = []; con = S.concrete('f_conc', '#a8a196', stain=.8, seed=4); tileb = oldbrick('f_brick', '#b57a5c', '#98614a', '#aaa294', .20, .195, 6, lime=.12, soot=.3); frame_ = [g - .15 + f * i for i in range(4)]

    def raw(q):                                                                 # hollow bricks between the concrete frame of the house
        a, c = tileb.f(q), con.f(q); y = q.y; m = np.zeros(q.n, bool)
        for u, v in ((-1, .32), (3.32, 3.66), (6.72, 8)): m |= (y > u) & (y < v)
        for zz in frame_: m |= np.abs(q.z - zz) < .17
        m |= (q.z < .5); return dict(c=np.where(m[:, None], a['c'] * 0 + c['c'], a['c']), h=np.where(m, c['h'] + .012, a['h']), paint=0.0, rough=0.9)
    rawm = Mat('f_raw', raw, avg='#8f7a68', rough=.9, spec=.2); mural = wide(on(rawm, 'f_mural', art(mural_cat()), lambda P: ((6.55 - P[:, 1]) / 6.2, (P[:, 2] - .75) / 10.0), .22, .96, 3.0, 5), 1.7)
    plinth(b, w, .42, con, k, top=False, gaps=[(3.52, 4.68, .14)]); wp = S.flat('f_alu', '#b9bdbd', .4)
    # street level: metal door, barred window, shutter of the coal cellar
    holes.append((3.55, 4.65, .16, 2.55, 0)); b.quad((3.55, .14, .16), (4.65, .14, .16), (4.65, .14, 2.55), (3.55, .14, 2.55), k.glass, .2); [b.box(p, q, .08, .15, u, v, k.door, 'b') for p, q, u, v in ((3.55, 3.63, .16, 2.55), (4.57, 4.65, .16, 2.55), (3.63, 4.57, .16, .85), (3.63, 4.57, 2.05, 2.13), (3.63, 4.57, 2.47, 2.55), (4.06, 4.14, .85, 2.05))]; [b.tube([(x, .07, .9), (x, .07, 2.03)], .009, k.iron, 3) for x in np.arange(3.72, 4.55, .115)]
    steps(b, 3.35, 4.85, .16, 1, con, first=.42); b.box(3.3, 4.9, -.75, .05, 2.72, 2.82, con, 'b'); holes.append(pvc(b, .55, 1.05, 1.75, 1.35, 0, k, .45)); [b.tube([(x, -.05, 1.08), (x, -.05, 2.38)], .009, k.iron, 3) for x in np.arange(.60, 2.30, .13)]; [b.box(.54, 2.31, -.06, -.045, z, z + .025, k.iron, 'b') for z in (1.12, 1.72, 2.32)]
    for x in (2.62, 2.98): meter(b, x, 1.25, k)
    # floors: balcony on the left, wide window on the right
    for i in range(3):
        z = g + i * f; b.box(.30, 3.02, -1.02, 0, z - .14, z + .02, con, 'b'); b.quad((.30, 0, z - .14), (3.02, 0, z - .14), (3.02, -1.02, z - .14), (.30, -1.02, z - .14), con)
        holes.append(pvc(b, .62, z + .02, .86, 2.18, 0, k, (.55, 0, .3)[i], 0, split=.98)); holes.append(pvc(b, 1.60, z + .92, 1.15, 1.28, 0, k, (.0, .5, .75)[i])); holes.append(pvc(b, 3.58, z + .88, 1.22, 1.32, 0, k, (.35, .0, .62)[i]))
        if i == 1:                                                             # this one has been glazed in
            b.box(.30, 3.02, -1.00, -.95, z + .02, z + .85, k.wall, 'b'); b.box(.30, .35, -.95, 0, z + .02, z + .85, k.wall, 'fb')
            for j in range(4): pane(b, .30 + j * .68, .98 + j * .68, z + .85, z + 2.42, -1.00, _alu(k, wp), .035, 1, 1)
            with b.at(x=.30, y=0, rot=-90): pane(b, .02, 1.0, z + .85, z + 2.42, 0, _alu(k, wp), .035, 1, 1)
            with b.at(x=3.02, y=-1.0, rot=90): pane(b, 0, .98, z + .85, z + 2.42, 0, _alu(k, wp), .035, 1, 1); b.wall(0, 1, z + .02, z + .85, 0, [], k.wall)
            b.box(.24, 3.08, -1.06, 0, z + 2.42, z + 2.50, k.zinc, 'b')
        else:
            pth = [(.34, 0, z + .02), (.34, -.97, z + .02), (2.98, -.97, z + .02), (2.98, 0, z + .02)]; rail(b, pth, k, .95, .125)
            if i == 0: b.box(.95, 2.45, -1.0, -.985, z + .14, z + .92, S.cloth('f_mat', '#5f7f94', '#e6e0d2', 'stripe', 9, fold=.02), 'b'); pot(b, .62, -.72, z + .02, k, s=1.0, flower=0); pot(b, 2.7, -.7, z + .02, k, s=1.1, flower=2)
            else:
                with b.moving(wind=lambda q: max(0, min(1, (2 * f + g + 1.9 - q[2]) * .9))): BB.laundry(b, (.40, -1.06, z + 1.92), (2.95, -1.06, z + 1.96), k, 8)
                [b.tube([(x, 0, z + 2.0), (x, -1.12, z + 1.94)], .012, k.iron, 4) for x in (.38, 2.96)]; pot(b, .62, -.75, z + .02, k, s=.9)
    ac_unit(b, 3.72, 0, g + .18, k); ac_unit(b, 3.85, 0, g + 2 * f + .16, k); BB.dish(b, 3.30, -.16, g + f + 1.7, k, .30); b.tube([(3.30, -.16, g + f + 1.75), (3.30, 0, g + f + 1.75)], .018, k.zinc, 4)
    with left(b): b.wall(0, DEEP, BASE, h + .8, 0, [], mural, .16)
    with b.at(x=w, rot=90): b.wall(0, DEEP, BASE, h + .8, 0, [], rawm)
    b.wall(0, w, BASE, h + .8, 0, holes, k.wall, .16, k.sash); b.cornice(0, w, 0, h - .1, [(0, 0), (.10, .0), (.10, .14), (0, .16)], con); terrace(b, w, h, k, .80, m=k.plain, coping=con)
    # the roof
    b.box(2.9, 4.9, 3.4, 6.6, h, h + 2.25, k.plain, 'bu'); b.box(2.75, 5.05, 3.2, 6.8, h + 2.25, h + 2.40, con, ''); b.box(3.2, 4.0, 3.37, 3.4, h, h + 1.95, k.door, 'b'); tank = S.flat('f_tank', '#3f7fae', .45); [b.tube([(x, y, h), (x, y, h + 1.0)], .025, k.iron, 4) for x in (.85, 1.95) for y in (2.7, 3.7)]; b.box(.75, 2.05, 2.6, 3.8, h + 1.0, h + 1.05, k.iron)
    b.lathe([(.50, 0), (.53, .08), (.53, .30), (.50, .34), (.53, .38), (.53, .62), (.50, .66), (.53, .70), (.53, .95), (.44, 1.06), (.18, 1.10), (.18, 1.16), (0, 1.17)], tank, 14, 1.4, 3.2, h + 1.05); BB.dish(b, 3.0, .5, h + .55, k, .42, -40); BB.dish(b, 3.75, .5, h + .45, k, .34, -20)
    b.tube([(4.6, 3.9, h + 2.4), (4.6, 3.9, h + 4.6)], .022, k.zinc, 5); [b.tube([(4.6 - l, 3.9, h + 4.5 - i * .22), (4.6 + l, 3.9, h + 4.5 - i * .22)], .010, k.zinc, 3) for i, l in enumerate((.32, .38, .44, .50, .56))]
    with b.moving(wind=lambda q: max(0, min(1, h + 1.95 - q[2]))): BB.laundry(b, (.25, .75, h + 1.95), (2.7, 1.4, h + 1.95), k, 15)
    b.tube([(.25, .75, h), (.25, .75, h + 2.0)], .02, k.iron, 4); b.tube([(2.7, 1.4, h), (2.7, 1.4, h + 2.0)], .02, k.iron, 4); pot(b, 4.75, .32, h + .87, k, s=1.0, flower=0)
    H.cables(b, 0, w, 0, g - .30, k, 4, 4); b.tube([(3.15, -.05, .7), (3.15, -.05, g + 2 * f + .4), (3.5, -.05, g + 2 * f + .4)], .022, k.gas, 5); pipe(b, 5.08, 0, h - .1, .2, k, .045)
    b.extras = dict(kind='house', wall=w, door=4.1, floors=4, mural='left'); return b


def _alu(k, m):
    q = copy.copy(k); q.sash = m; return q


def house_g(lit=0.0):
    """Narrow town house in the taste of 1900: rusticated ground floor, two-storey bay between pilasters, balustrade, curved gable with urns."""
    b = B('house_g', 25); k = Kit(25, '#f2ede3', '#f3eee4', 0.34, '#3b4a45', lit=lit, stone=('#c4baa7', '#b1a793', '#d2c9b6', '#a79d8a')); w = 4.6; g = 3.75; f1 = 3.05; f2 = 2.85; f3 = 2.55; h = g + f1 + f2 + f3; holes = []; st = k.marble; r1 = S.stone('g_rust', 'ashlar', ('#cfc6b4', '#c2b8a4', '#d8cfbd'), '#8d8372', .62, .345, .022, .5, seed=6)
    plinth(b, w, .50, k.stone, k, top=False, o=.09, gaps=[(.33, 2.09, .34)]); holes.append(iron_door(b, .62, .36, 1.18, 2.62, 0, k, arch=.59)); steps(b, .30, 2.12, .36, 2, k.marble, first=.42, mb=k.stone)
    holes.append(sash_window(b, 2.95, 1.12, .98, 1.86, 0, k, .16, .49, hood='none', frame=.12, cols=2, rows=2, grille=True)); b.wall(0, w, BASE, g, 0, holes, r1, .2, st); mould(b, [(0, .3), (0, 0), (w, 0), (w, .3)], g - .22, [(0, 0), (.04, .02), (.05, .08), (.12, .13), (.13, .20), (.13, .24), (0, .29)], st, caps=False)
    # two storeys with a bay between tall pilasters
    p = poly(.92, 3.68, .72, .52); zt = g + f1 + f2 - .22; bay(b, p, g + .10, zt, k, (1, 2, 1), floors=2, ww=.66, wh=1.72, sill=.78, arch=.10, under='console', nf=2, fh=.58, top=False, panels=True, mid=[(0, 0), (.05, .02), (.05, .07), (.10, .11), (.10, .17), (0, .20)]); mould(b, p, zt, CORNICE, k.trim, caps=False); b.face([(q[0], q[1], zt + .30) for q in off(p, .05)], k.lead)
    for x in (.12, 4.10):
        b.box(x, x + .38, -.07, 0, g + .42, h - .50, k.post, 'b'); b.box(x - .04, x + .42, -.11, 0, g + .10, g + .42, k.post, 'b'); b.cornice(x, x + .38, -.07, h - .72, [(0, 0), (.03, .02), (.03, .06), (.05, .10), (.09, .20), (.09, .26)], k.trim); [b.box(x + .07 + i * .10, x + .11 + i * .10, -.085, -.07, g + .6, h - .85, k.post, 'b') for i in range(3)]
    # top floor: three arched windows behind a balustrade on the bay
    z3 = g + f1 + f2 + .10; tops = [sash_window(b, x, z3 + (.42 if i != 1 else .02), .70, 1.50 if i != 1 else 1.90, 0, k, .14, .35, hood='none', frame=.08, cols=1, sill=i != 1) for i, x in enumerate((.72, 1.95, 3.18))]; b.wall(0, w, g, h, 0, tops, k.wall, .16, k.sash); q = [(*c, zt + .31) for c in off(p, .02)]
    for a, c in zip(q, q[1:]):
        L = dist(a, c); n = max(2, int(L / .19))
        for i in range(n): t = (i + .5) / n; b.lathe([(.035, 0), (.055, .10), (.028, .26), (.028, .40), (.045, .50)], st, 6, a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t, zt + .39)
    loft(b, [[(*c, zt + .30) for c in off(p, .10)], [(*c, zt + .39) for c in off(p, .10)], [(*c, zt + .39) for c in off(p, -.08)]], st); loft(b, [[(*c, zt + .89) for c in off(p, .11)], [(*c, zt + .99) for c in off(p, .11)], [(*c, zt + .99) for c in off(p, -.10)]], st); b.r.random()
    with own(b, 7): loft(b, [[(*c, zt + .99) for c in off(p, -.10)], [(*c, zt + .89) for c in off(p, -.10)], [(*c, zt + .89) for c in off(p, .11)]], st)
    # cornice with modillions, attic with a curved gable
    pc = [(0, 1.0), (0, 0), (w, 0), (w, 1.0)]; mould(b, pc, h - .46, [(0, 0), (.04, .02), (.05, .12), (.09, .16), (.09, .22), (.30, .24), (.32, .32), (.36, .40), (0, .46)], k.trim, caps=False); [b.box(x - .05, x + .05, -.28, -.08, h - .34, h - .23, k.trim, 'b') for x in np.linspace(.2, w - .2, 13)]
    c = w / 2; n = 10; gy = .04; arc = [(c + 1.28 * math.cos(math.pi * i / n), h + .58 + .72 * math.sin(math.pi * i / n)) for i in range(n + 1)]; out = [(0, h), (w, h), (w, h + .42), (c + 1.62, h + .42), (c + 1.52, h + .58)] + arc + [(c - 1.52, h + .58), (c - 1.62, h + .42), (0, h + .42)]; b.prism(out, gy, gy + .28, k.wall, 'y', 'near')
    with own(b, 13): b.face([(x, gy + .28, z) for x, z in out[::-1]], k.plain)
    prof = [(0, 0), (.03, .02), (.03, .05), (.10, .09), (.10, .14)]; edge = [(w, h + .42), (c + 1.62, h + .42), (c + 1.52, h + .58)] + arc + [(c - 1.52, h + .58), (c - 1.62, h + .42), (0, h + .42)]
    for a, d in zip(edge, edge[1:]):                                            # cap that follows the curve
        u = np.array((d[0] - a[0], d[1] - a[1])); u /= np.linalg.norm(u); nn = np.array((u[1], -u[0])); nn = nn if nn[1] >= -1e-6 else -nn; A, D_ = np.array(a), np.array(d); o1, o2 = A + nn * .09, D_ + nn * .09; b.quad((d[0], gy - .07, d[1]), (a[0], gy - .07, a[1]), (o1[0], gy - .07, o1[1]), (o2[0], gy - .07, o2[1]), k.trim); b.quad((o2[0], gy - .07, o2[1]), (o1[0], gy - .07, o1[1]), (o1[0], gy + .32, o1[1]), (o2[0], gy + .32, o2[1]), k.trim); b.quad((d[0], gy, d[1]), (a[0], gy, a[1]), (a[0], gy - .07, a[1]), (d[0], gy - .07, d[1]), k.trim)
    with b.at(x=c, y=gy - .02, z=h + .66, rx=90): b.lathe([(0, .05), (.20, .045), (.24, .02), (.27, .05), (.33, .05), (.36, .0)][::-1], k.trim, 18)
    for x in (.24, w - .24): b.box(x - .17, x + .17, .0, .34, h + .42, h + .62, k.trim, 'b'); b.lathe([(.10, 0), (.05, .06), (.06, .10), (.16, .20), (.19, .32), (.15, .40), (.06, .46), (.07, .52), (.02, .60), (0, .62)], st, 10, x, .17, h + .62)
    k.plain = mended(advert(advert(k.plain, 'g_ad1', ad_words([(c, .13 + i * .187, 1.18, '#f3e6c6') for i, c in enumerate('ÇINAR')], 1.35, 5.2, 80, '#7e2f2c', '#f3e6c6'), 3.42, 4.68, g + .22, 9.0, .40, .90, 6, .04), 'g_ad2', ad_words([(c, .165 + i * .225, .74, '#7e2f2c') for i, c in enumerate('OTEL')], 1.35, 2.8, 80, '#eadfc4', '#7e2f2c'), 3.42, 4.68, .72, g - .36, .40, .90, 7, .04), 'g_side', [(6.0, .3, .8, .8, 'brick'), (2.2, 3.0, .9, .7, 'brick'), (.8, 8.3, .8, .7, 'brick'), (2.0, .6, .7, .6, 'cement'), (1.0, 5.2, .5, .6, 'fresh')], 5)
    with left(b):
        W = lambda x, z, hh=1.6, **kw: sash_window(b, x, z, .80, hh, 0, k, frame=.10, **{**dict(hood='cornice'), **kw}); sh = [W(5.15, g + .8), sash_window(b, 5.02, g + f1 + .12, 1.0, 2.32, 0, k, frame=.10, hood='cornice', sill=False, rows=3), W(1.75, g + f1 + .8), W(1.75, g + f1 + f2 + .6, 1.3, hood='flat'), closed_shutters(b, 1.75, g + .8, .80, 1.6, 0, k, k.door, .10), W(5.15, g + f1 + f2 + .6, 1.3, hood='flat'), bath_window(b, 5.3, 1.45, k, .55, .75), blind(b, 1.8, 1.0, .7, 1.3, k)]
        b.wall(0, DEEP, BASE, h, 0, sh, k.plain, .16, k.sash); band(b, g - .22, st, [(0, 0), (.04, .02), (.05, .08), (.12, .13), (.13, .24), (0, .29)]); band(b, g + f1 + f2 - .1, k.trim); base(b, k, .43); quoins(b, st, .5, g - .3, .52, .345, .03); quoins(b, k.post, g + .1, h - .5); pipe(b, 6.30, 0, h - .2, -1.4, k); waste(b, 3.05, h - .5, -1.2, ((g + .3, -.45), (g + f1 + .3, -.45))); ac_unit(b, .55, 0, g + f1 + .35, k); stove(b, 1.2, g + f1 + f2 + 1.0, k, 1.0)
        hang(b, 1.35, 2.95, g + f1 + .45, k, 21, .42); wires(b, .2, 6.9, g + .25, k, ((6.7, 2.6),)); side_balcony(b, 4.62, 6.2, g + f1 + .06, k, st, wash=31)
    with b.at(x=w, rot=90): b.wall(0, DEEP, BASE, h, 0, [], k.plain)
    s_ = math.tan(math.radians(24)); r_ = tiles_of(k); TR.slope(b, (0, .3, h + .05), (w, .3, h + .05), (w, 3.6, h + .05 + 3.3 * s_), (0, 3.6, h + .05 + 3.3 * s_), r_, seed=5); b.face([(0, .3, h), (0, 3.6, h + 3.3 * s_), (0, DEEP, h)], k.plain); TR.chimney(b, .62, 3.4, h + .9, h + 2.35, k.plain, r_, .60, .46, 2, 'pots', name='st_g')
    with own(b, 8):                                                             # the back slope, the right gable and the edge of the tiles on both sides
        zr = h + 3.3 * s_; TR.plain(b, (w, DEEP, h + .05), (0, DEEP, h + .05), (0, 3.6, zr + .05), (w, 3.6, zr + .05), r_); b.face([(w, .3, h), (w, DEEP, h), (w, 3.6, zr)], k.plain); TR.ridge(b, (-.02, 3.6, zr + .05), (w + .02, 3.6, zr + .05), r_, seed=6)
        for x in (0, w): [b.face([(x, ya, za), (x, yb, zb), (x, yb, zb + .05), (x, ya, za + .05)], k.trim, flip=x == 0) for ya, za, yb, zb in ((.3, h, 3.6, zr), (3.6, zr, DEEP, h))]
    hanging(b, .31, -.10, g + 2.75, 'otel', k, .60, 1.75)
    H.cables(b, 0, w, 0, g + .10, k, 2, 8); nazar(b, 1.21, 3.27, k, -.10); plate_no(b, 2.52, 1.70, 21, k); gull(b, c + .05, gy + .14, h + 1.40, k, 15); pot(b, 2.0, -.24, .36, k, s=1.0, flower=3); b.extras = dict(kind='house', wall=w, door=1.21, floors=4); return b


# ==================================================================================================== shops
def _cat_cup(im, x, y, r, c, d):
    """Little emblem: a coffee cup with cat's ears and a curl of steam."""
    from PIL import ImageDraw
    q = ImageDraw.Draw(im); q.polygon([(x - r, y - r * .1), (x + r, y - r * .1), (x + r * .62, y + r * .9), (x - r * .62, y + r * .9)], fill=c); q.polygon([(x - r, y - r * .1), (x - r * .85, y - r * .75), (x - r * .35, y - r * .1)], fill=c); q.polygon([(x + r, y - r * .1), (x + r * .85, y - r * .75), (x + r * .35, y - r * .1)], fill=c); q.arc((x + r * .60, y + r * .05, x + r * 1.45, y + r * .70), -100, 100, fill=c, width=max(2, int(r * .16)))
    for s_ in (-1, 1): q.ellipse((x + s_ * r * .32 - r * .09, y + r * .22, x + s_ * r * .32 + r * .09, y + r * .42), fill=d)
    q.line([(x - r * .1, y - r * .5), (x + r * .12, y - r * .8), (x - r * .08, y - r * 1.1), (x + r * .1, y - r * 1.4)], fill=c, width=max(2, int(r * .12)), joint='curve')


def cafe(lit=0.0):
    """Coffee house with an open front: lamps, shelves, counter, tables on a terrace of boards; a wisteria climbs from the corner up to the
    pergola on the roof."""
    b = B('cafe', 31); k = Kit(31, '#f1ebdf', '#f4eee1', 0.42, '#2f6a7e', lit=lit); w = 7.4; g = 3.62; f = 3.0; h = g + f; holes = []; Z = .14; deck = S.wood('c_deck', '#a98a66', 'u', .14, .6, 3); cols = [S.flat('c_blue', '#3f7f9c', .55), S.flat('c_yel', '#dca93f', .55), S.flat('c_red', '#b9493c', .55), S.flat('c_grn', '#5f8a62', .55)]
    plinth(b, w, .10, k.stone, k, top=False); b.box(.02, w - .02, -1.62, 0, -1.5, Z - .04, k.stone, 'btu'); b.box(.02, w - .02, -1.62, 0, -2.6, -1.5, k.stone, 'btu'); b.box(.0, w, -1.66, 0, Z - .04, Z, deck, 'bu')
    # inside
    oc, bl = render('c_wall', '#dcc08c', .25, 9, 0, peel=.3), paint('c_wain', '#2f6a7e', 'v', .3, 6, board=.16); room(b, .28, 6.12, Z, 3.22, .18, 3.5, tile_floor('c_floor', '#ddd3bf', '#5a7a80', .26), oc, S.flat('c_ceil', '#cbbf9f'))
    b.box(.28, 6.12, 3.44, 3.5, Z, 1.18, bl, 'blru'); b.box(.28, 6.12, 3.40, 3.5, 1.18, 1.24, k.wood, 'blr')
    with b.at(x=6.12, y=3.5, rot=-90): b.box(0, 3.3, -.05, 0, Z, 1.18, bl, 'bru'); frame_pic(b, .45, 1.55, .8, .62, 0, k.brass, wide(S.printed('c_p1', art(landscape(1))), 1.0)); frame_pic(b, 1.55, 1.75, .5, .66, 0, k.wood, wide(S.printed('c_p2', art(landscape(2))), 1.0)); frame_pic(b, 2.25, 1.5, .6, .48, 0, k.brass, wide(S.printed('c_p3', art(landscape(3))), 1.0))
    top = S.stone('c_top', 'smooth', ('#d8d2c6', '#eee9df'), seed=3, dirt=.1); b.box(3.25, 5.95, 1.72, 2.3, Z, 1.10, bl, 'bu'); [H.panel(b, 3.33 + i * .66, 3.90 + i * .66, Z + .14, .98, 1.72, bl) for i in range(4)]; b.bevbox(3.17, 6.02, 1.62, 2.36, 1.10, 1.16, top, .012, 'b')
    with b.at(x=3.25, y=2.3, rot=-90): H.panel(b, .06, .52, Z + .14, .98, 0, bl)
    ch = S.flat('c_chrome', '#a9adb0', .25, spec=.9); b.bevbox(4.95, 5.65, 1.85, 2.25, 1.16, 1.56, ch, .03, 'bu'); b.box(5.0, 5.6, 1.70, 1.86, 1.42, 1.54, ch, 'b'); b.box(5.0, 5.6, 1.68, 1.86, 1.16, 1.21, k.dark, 'b'); [b.lathe([(.035, 0), (.045, .06), (0, .06)], k.white, 5, x, 1.95, 1.56) for x in (5.05, 5.17, 5.47)]; [b.tube([(x, 1.80, 1.42), (x, 1.74, 1.36)], .018, k.dark, 5) for x in (5.15, 5.45)]
    for x, c in ((3.62, cols[2]), (4.12, k.wood)): b.lathe([(.03, 0), (.03, .10), (.19, .11), (.19, .125), (0, .125)], k.white, 8, x, 1.95, 1.16); b.lathe([(.14, 0), (.15, .09), (.12, .11), (0, .115)], c, 8, x, 1.95, 1.285)
    jars = [S.flat('j1', '#c9a15a', .3, spec=.7), S.flat('j2', '#5f7f5a', .3, spec=.7), S.flat('j3', '#e9e2d2', .4), S.flat('j4', '#3f6f8a', .3, spec=.7), k.copper, S.flat('j5', '#7a4630', .5), S.flat('j6', '#d8b84f', .5)]
    for i, z in enumerate((1.56, 1.98, 2.40)): shelf(b, 2.55, 5.95, 3.5, z, .26, k.wood); bottles(b, 2.62, 5.9, 3.36, z, jars, (.17, .33), .23)
    [b.box(x, x + .04, 3.24, 3.5, 1.24, 2.75, k.wood, 'b') for x in (2.53, 4.22, 5.93)]; shelf(b, 2.5, 6.0, 3.5, 2.79, .28, k.wood); board(b, .62, 1.52, 1.45, 2.62, 3.5, chalk('c_menu', 'BUGÜN', ['menemen', 'su böreği', 'elmalı kek', 'çay · sahlep'], .9, 1.17), k.wood, .04, .04); clock(b, 2.02, 2.35, 3.5, k, .2)
    table(b, 1.55, 1.75, Z, k.wood, k.iron, .38, k=k); chair(b, .88, 1.75, Z, cols[1], 90); chair(b, 2.2, 1.85, Z, cols[0], -80)
    for i, (x, y, kd) in enumerate(((1.0, .75, 1), (3.0, 1.0, 0), (5.0, 1.55, 0))): lampshade(b, x, y, 2.22 - .10 * (i % 2), k, 3.22 - 2.22 + .10 * (i % 2), kd, (k.copper, cols[0], k.copper)[i], .21, .9)
    b.light(4.2, 2.9, 2.95, '#ffcf96', .5 * (1 + 2 * lit), .1, to=(5.8, 2.9, 2.95))
    # front: posts, folded doors, sign, house door
    holes.append((.46, 5.95, Z, 2.94, 0)); holes.append(H.door(b, 6.42, Z, .72, 2.42, 0, k, leaves=1, steps=0, lamp=False))
    for x in (.46, 2.24, 4.05, 5.83): b.bevbox(x, x + .12, -.05, .12, Z, 2.94, k.door, .012, 'btu')
    b.box(.46, 5.95, .02, .10, 2.52, 2.60, k.door, 'blr'); [pane(b, .60 + i * .545, 1.125 + i * .545, 2.60, 2.92, .03, _alu(k, k.door), .035, 1, 1) for i in range(10) if i not in (3, 6)]
    for hx, r_ in ((.60, -98), (.66, -72), (5.82, -88), (5.76, -112)):
        with b.at(x=hx, y=.06, rot=r_): pane(b, 0, .50, Z + .75, 2.50, 0, _alu(k, k.door), .055, 2, 1); leaf_back(b, .50, Z + .75, 2.50, k, k.door, .055, 2, 1); b.box(0, .50, 0, .05, Z + .02, Z + .75, k.door, 'u'); H.panel(b, .07, .43, Z + .10, Z + .67, 0, k.door)
    im = lambda c: _cat_cup(c, 78, 40, 24, '#f0d9a0', '#1f4550'); b.box(.34, 6.07, -.12, 0, 2.94, 3.44, k.door, 'b'); b.cornice(.34, 6.07, -.12, 3.44, [(0, 0), (.04, .03), (.10, .07), (.11, .11), (0, .13)], k.door); b.quad((.44, -.125, 2.99), (5.97, -.125, 2.99), (5.97, -.125, 3.40), (.44, -.125, 3.40), sign('c_sign', [('KEDİLİ KAHVE', .86, .50, '#f0d9a0', 'BarlowCondensed-700')], 5.53, .41, '#1f4550', border='#c9a862', deco=lambda c: [_cat_cup(c, x, 36, 20, '#f0d9a0', '#1f4550') for x in (150, 680)]))
    [b.tube([(x, -.12, 3.50), (x, -.42, 3.62), (x, -.52, 3.52)], .013, k.iron, 4) or b.lathe([(.09, 0), (.05, .09), (.02, .12)], k.iron, 8, x, -.52, 3.42) for x in (1.2, 3.2, 5.2)]
    # terrace of boards
    for (tx, ty), cs in (((1.25, -.92), ((.62, -.95, 95, 0), (1.90, -.88, -85, 2))), ((3.55, -.95), ((2.92, -.98, 85, 3), (3.60, -.35, 4, 1), (4.20, -1.0, -95, 0)))):
        table(b, tx, ty, Z, cols[(int(tx) + 1) % 4] if tx > 2 else k.cream, k.iron, .33, k=k); [chair(b, x, y, Z, cols[c], r_) for x, y, r_, c in cs]
    a_board(b, 5.35, -.95, Z, chalk('c_board', 'ÇAY 15', ['kahve 60', 'kek 45', 'kedi: bedava'], .41, .705), k); tins = [S.flat('t1', '#c8a02e', .4), S.flat('t2', '#b8402f', .4), S.flat('t3', '#e6dfd0', .4)]; [pot(b, x, y, Z, k, tins[i % 3], 1.15, 'tin', flower=(0, 2, 1, 3)[i]) for i, (x, y) in enumerate(((5.98, -.32), (7.16, -.30), (.24, -1.38), (7.08, -1.35)))]; pot(b, 6.22, -1.36, Z, k, s=1.25, flower=1); cat(b, 4.62, -1.38, Z, fur('fur_o'), -140, 'sit', 1.1)
    # upper floor
    for i, x in enumerate((.82, 3.16, 5.50)):
        z = g + .16; holes.append(sash_window(b, x, z, 1.08, 2.26, 0, k, .14, hood='cornice', sill=False, rows=3, shutters=k.door, open_=.0 if i != 2 else .4)); rail(b, [(x - .10, 0, z), (x - .10, -.26, z), (x + 1.18, -.26, z), (x + 1.18, 0, z)], k, .92, .17); b.box(x - .13, x + 1.21, -.29, 0, z - .07, z, k.marble, 'b')
        if i != 1:
            with b.at(z=.62): flower_box(b, x + .02, x + 1.06, -.40, z, k, (1, 0, 0)[i])
    cs = mended(on(k.plain, 'c_ghost', art(_ghost()), lambda P: ((DEEP - 2.35 - P[:, 1]) / 3.65 + 1 - 1, (P[:, 2] - .72) / 2.70), .45, .85, 2.5, 3), 'c_side', [(4.0, 5.2, .75, .6, 'brick'), (1.4, .2, .9, .8, 'brick'), (5.3, .0, .8, .6, 'brick'), (.8, 5.3, .6, .7, 'cement')], 8)
    with left(b):
        W = lambda x: sash_window(b, x, g + .72, .84, 1.60, 0, k, frame=.10, hood='cornice', shutters=k.door, flowers=x > 3); csh = [W(4.95), W(2.1), bath_window(b, 3.75, g + 1.5, k, .5, .6), blind(b, 1.25, 1.0, .72, 1.35, k)]
        base(b, k, .10); band(b, g - .06, k.trim); band(b, h - .16, k.trim, CORNICE); quoins(b, k.post, g + .1, h - .2, x=0, sd=1); waste(b, 3.35, h - .4, g + .15, ((g + .9, .5),)); b.tube([(3.35, -.09, g + .18), (3.35, -.07, g + .10), (3.35, .03, g + .06)], .058, PVC, 6); grass(b, .2, 6.9, -.05, .45, S.leaf('grass', '#7d8f45', '#b9b56a', 7), 14, .22); stove(b, 1.15, g + 1.7, k, 1.1); wires(b, .2, 6.2, g + .30, k, ((3.6, 2.6),)); gasline(b, 6.35, -1.2, g - .3, k); hang(b, 1.75, 3.2, g + .45, k, 41, .42); H.wall_lamp(b, 5.9, 0, 2.9, k)
        creeper(b, [(6.9, 3.2, .8), (6.4, 4.1, .8), (5.6, 4.0, .7), (4.6, 4.12, .5)], k, *IVY[:1], IVY[1], .30, 10, .17, stem=.025)
    body(b, w, h + .32, k, holes, side=cs, side_holes=csh); b.cornice(0, w, 0, h - .16, CORNICE, k.trim); b.cornice(0, w, 0, g - .06, [(0, 0), (.05, .03), (.06, .10), (0, .13)], k.trim)
    # roof terrace: railing, pergola, parasol, strings of bulbs
    terrace(b, w, h, k, .32, m=k.plain); zt = h + .39; rail(b, [(.09, 5.5, zt), (.09, .09, zt), (w - .09, .09, zt)], k, .72, .30); P = [(.45, .55), (2.75, .55), (4.95, .55), (.45, 3.1), (2.75, 3.1), (4.95, 3.1)]; [b.box(x - .05, x + .05, y - .05, y + .05, h, h + 2.35, k.wood) for x, y in P]
    for y in (.55, 3.1): b.box(.15, 5.25, y - .04, y + .04, h + 2.35, h + 2.47, k.wood)
    for i in range(9): b.box(.38 + i * .56, .45 + i * .56, .15, 3.5, h + 2.47, h + 2.56, k.wood)
    umbrella(b, 6.35, 1.7, h, k, S.cloth('c_par', '#c9674a', '#f3ead6', 'stripe', 2, soft=.35), 1.05, 2.2); table(b, 1.6, 1.4, h, k.cream, k.iron, .36, cups=0); bulbs(b, (.45, .5, h + 2.32), (4.95, .5, h + 2.32), k, 6, .22); bulbs(b, (4.95, .5, h + 2.32), (7.3, .1, h + 1.6), k, 3, .15); b.tube([(7.3, .1, h + .3), (7.3, .1, h + 1.7)], .018, k.iron, 4)
    # the wisteria
    lf = S.leaf('wis_l', '#587f35', '#9db64f', 4); bk_ = hedge('wis_b', '#4a7030', '#8aa646', 6, .11); fl = hedge('wis_f', '#7a5fb0', '#c3a9e2', 7, .035, dead=0); [setattr(m_, 'soft', .3) for m_ in (fl,)]
    creeper(b, [(.10, Z, .25), (.16, 1.4, .3), (.12, 2.7, .7), (.42, 3.55, 1.0), (1.5, 3.72, .85), (2.6, 3.66, .8), (3.9, 3.70, .7), (5.0, 3.72, .45), (5.7, 3.66, .3)], k, lf, bk_, .34, 11, .19, -.02, .06, .13); creeper(b, [(.30, 3.5, 1.0), (.22, 4.6, .9), (.28, 5.6, 1.0), (.42, 6.6, 1.2), (.60, h + 1.0, .9), (.55, h + 2.3, 1.2)], k, lf, bk_, .36, 13, .17, -.02, .045, .14)
    for x, y, z, rx in ((1.2, 1.0, h + 2.62, 1.05), (3.0, 1.2, h + 2.62, 1.2), (4.5, .9, h + 2.60, .75)): bush(b, x, y, z, rx, 1.1, .24, k, lf, bk_, 26, .19, int(x * 10), lump=3)
    r = b.r
    for x, z0, z1, n in ((.45, 3.30, 3.6, 6), (1.35, 3.62, 3.72, 4), (5.35, 3.60, 3.66, 3), (.30, 4.3, 6.2, 5)): [raceme(b, x + r.normal() * .30, -.20 - .10 * r.random(), z0 + (z1 - z0) * r.random(), .30 + .22 * r.random(), fl) for _ in range(n)]
    [raceme(b, .3 + 5.0 * r.random(), .15 + 1.0 * r.random(), h + 2.46, .30 + .26 * r.random(), fl) for _ in range(10)]
    hanging(b, 7.30, 0, g + 2.05, 'kahve', k, .82, .82, .32)
    H.wall_lamp(b, 6.18, 0, 2.25, k); plate_no(b, 7.17, 2.75, 5, k, w=.2, h=.14); pipe(b, 7.32, 0, h - .1, .1, k, .04); H.cables(b, 0, w, 0, g + .02, k, 2, 3); b.extras = dict(kind='house', wall=w, door=.6, floors=2, shop=[.46, 5.95]); return b


def _ghost(px=90):
    """Hand-painted advertisement of long ago."""
    s = Pen(4.6, 3.4, px); s.oval(2.3, 1.7, 2.1, 1.55, '#a8432f'); s.oval(2.3, 1.7, 1.95, 1.41, None, '#f0e2c0', .05); im = s.out(); write(im, 'TAZE', (2.3 * px, .82 * px), int(.62 * px), '#f0e2c0', max_width=2.2 * px); write(im, 'KAHVE', (2.3 * px, 1.72 * px), int(1.15 * px), '#f6ecd0', 'BarlowCondensed-700'); write(im, 'her gün kavrulur', (2.3 * px, 2.55 * px), int(.40 * px), '#f0e2c0', 'BarlowCondensed-600'); return im


def antiques(lit=0.0):
    """Little crooked timber house, the upper floor leans over the street on three props; half of the junk dealer's goods hang and stand
    outside."""
    b = B('antiques', 32); k = Kit(32, '#f0eadc', '#efe6d2', .80, '#3f5a48', boards=.18, lit=lit, sash='#efe6d2', bare='#7d6a55'); w = 4.4; g = 3.25; f = 2.62; o = .66; Z = .12; holes = []; gr = render('a_ground', '#e7dcc4', .75, 8, 0.0, 'rubble'); platform(b, w, 1.25, Z, k.stone, k.step)
    # the shop
    x0, x1 = .30, 3.18; bk_ = render('a_back', '#5f7a6c', .5, 9, 0, peel=.6); room(b, .22, 3.24, Z, 2.62, .16, 2.75, S.wood('a_floor', '#7d5a3e', 'v', .16, .6, 5), bk_, S.wood('a_ceil', '#6d543c', 'v', .14, .5, 6)); holes.append((x0, x1, Z, 2.56, 0)); goods = [k.brass, k.copper, S.flat('a1', '#4f7f8c', .3, spec=.8), S.flat('a2', '#b5563e', .35, spec=.6), S.flat('a3', '#e4dcc8', .3, spec=.6), S.flat('a4', '#5a3a28', .5), S.flat('a5', '#c9a24a', .4), S.flat('a6', '#5f8a5c', .3, spec=.7)]
    for z in (1.0, 1.42, 1.84, 2.22): shelf(b, .30, 1.85, 2.75, z, .30, k.wood); bottles(b, .36, 1.8, 2.58, z, goods, (.14, .32), .17)
    [b.box(q, q + .04, 2.43, 2.75, Z, 2.4, k.wood, 'b') for q in (.27, 1.85)]; shades = [S.cloth('a_s1', '#c9503f', pattern='plain'), S.cloth('a_s2', '#e3b85a', pattern='plain'), S.cloth('a_s3', '#6f9a8a', pattern='plain')]
    frame_pic(b, 2.02, 1.45, .52, .70, 2.75, k.brass, k.mirror, .06); frame_pic(b, 2.66, 1.78, .46, .36, 2.75, k.wood, wide(S.printed('a_p1', art(landscape(4))), 1.6)); clock(b, 2.86, 1.42, 2.75, k, .14)
    with b.at(x=3.24, y=2.75, rot=-90): frame_pic(b, .35, 1.35, .72, .54, 0, k.brass, wide(S.printed('a_p2', art(landscape(5))), 1.6)); frame_pic(b, 1.22, 1.62, .46, .60, 0, k.wood, wide(S.printed('a_p3', art(landscape(7))), 1.6)); frame_pic(b, 1.22, 1.08, .5, .40, 0, k.brass, wide(S.printed('a_p4', art(landscape(9))), 1.6))
    b.bevbox(1.95, 3.05, 2.05, 2.62, Z, .98, k.wood, .02, 'bu'); [H.panel(b, 2.0 + .52 * i, 2.48 + .52 * i, Z + .08 + .27 * j, Z + .30 + .27 * j, 2.05, k.wood) for i in range(2) for j in range(3)]; gramophone(b, 2.35, 2.32, .98, k, -25); jug(b, 2.85, 2.3, .98, k.copper, .8); standard_lamp(b, 1.62, 1.75, Z, k, shades[1], 1.62, .24); chair(b, .85, 1.5, Z, k.wood, -30); suitcase(b, .45, 2.35, Z, k, S.flat('a_c1', '#8a4a34', .6), .8, .45, .25)
    for i, (x, y, z, kd) in enumerate(((.78, .55, 2.0, 1), (1.62, .75, 2.12, 2), (2.45, .50, 1.98, 0))): lampshade(b, x, y, z, k, 2.62 - z, kd, (k.copper, shades[0], shades[2])[i], .17, .45)
    for x in (x0 - .115, x1 - .005): b.bevbox(x, x + .12, -.06, .10, Z, 2.62, k.door, .012, 'bu')          # (5 mm in front of the reveal of the wall: in one plane with it they flicker)
    b.box(x0 - .12, x1 + .12, -.08, .06, 2.554, 2.74, k.door, 'b')
    for hx, r_, u in ((x0 + .02, -112, .52), (x1 - .02, -70, .52)):
        with b.at(x=hx, y=-.03, rot=r_): b.box(0, u, 0, .04, Z + .02, .95, k.door, 'u'); H.panel(b, .07, u - .07, Z + .1, .87, 0, k.door); pane(b, 0, u, .95, 2.50, 0, _alu(k, k.door), .05, 3, 2); leaf_back(b, u, .95, 2.50, k, k.door, .05, 3, 2)
    holes.append(H.door(b, 3.50, Z, .70, 2.22, 0, k, leaves=1, steps=0, lamp=False, col=paint('a_door', '#7a3b30', 'v', .6, 5, '#7f6c56')))
    # outside: goods on the terrace
    kl = [wide(S.printed('a_k1', art(kilim(1)), .25, .9), 1.7), wide(S.printed('a_k2', art(kilim(3, ('#24485a', '#8f2f2a', '#e0c48a', '#c9773a', '#efe4cd'))), .25, .9), 1.7)]; b.bevbox(.34, 1.18, -.78, -.34, Z, .62, k.wood, .02, 'u'); b.quad((.42, -.79, .20), (1.10, -.79, .20), (1.10, -.79, .625), (.42, -.79, .625), kl[0]); b.quad((.42, -.79, .628), (1.10, -.79, .628), (1.10, -.36, .628), (.42, -.36, .628), kl[0]); radio(b, .50, -.42, .63, k, .5, .30); jug(b, .98, -.95, Z, k.copper, 1.1); jug(b, 1.34, -.62, Z, k.brass, .85)
    chair(b, 1.72, -.80, Z, k.wood, 14); suitcase(b, 1.50, -.62, .59, k, S.flat('a_c2', '#3f5f6a', .6), .44, .32, .15); suitcase(b, 2.22, -.52, Z, k, S.flat('a_c3', '#9a7444', .6), .74, .42, .23); suitcase(b, 2.28, -.54, Z + .23, k, S.flat('a_c1', '#8a4a34', .6), .62, .36, .18)
    with b.at(x=3.02, y=-.30, z=Z, rot=-14): frame_pic(b, 0, 0, .42, 1.05, 0, k.brass, k.mirror, .06)
    cat(b, 2.56, -.74, Z + .41, fur('fur_g', '#7d776f', '#4a4540'), -38, 'loaf', 1.1); pot(b, .18, -1.05, Z, k, s=1.0, flower=2); pot(b, 4.22, -.98, Z, k, S.flat('t2', '#b8402f', .4), 1.1, 'tin', flower=3)
    # wall and things on it
    b.wall(0, w, BASE, g, 0, holes, gr, .16, k.trim); plate_no(b, 3.75, 2.70, 9, k, w=.2, h=.14)
    # the upper floor leans a little to the right
    with b.at(x=w / 2, z=g, ry=1.1), b.at(x=-w / 2, z=-g):
        p = rect(0, w, o); bay(b, p, g, g + f, k, (0, 3, 0), ww=.76, wh=1.36, sill=.86, under='strut', nf=3, top=False, panels=False, hood='none', fh=.80, shut=None, cols=2)
        for x, a_, c_ in ((.44, 152, 0), (3.20, 0, 165)):                       # odd shutters that are left
            if a_:
                with b.at(x=x - .09, y=-o - .05, rot=180 + 14): H.shutter(b, 0, .36, g + .86, g + 2.22, k.door, inward=True)
            if c_:
                with b.at(x=x + .85, y=-o - .05, rot=-10): H.shutter(b, 0, .36, g + .86, g + 2.22, k.door)
        with b.moving(wind=.12): b.sheet(lambda u, v: (1.80 + .80 * u, -o - .125 - .03 * math.sin(u * 6) * (1 - v), g + .88 - 1.02 * (1 - v)), 4, 3, kl[1])
        b.quad((1.80, -o - .125, g + .88), (2.60, -o - .125, g + .88), (2.60, -o + .02, g + .90), (1.80, -o + .02, g + .90), kl[1])
        board(b, .16, 1.68, g + .14, g + .54, -o, sign('a_sign', [('ESKİCİ', .80, .50, '#f0d9a0')], 1.52, .40, '#5a2f28', border='#c9a862', age=.5), k.wood, .05, .03); board(b, 2.72, 4.24, g + .14, g + .54, -o, sign('a_sign2', [('ANTİKA', .80, .50, '#f0d9a0')], 1.52, .40, '#5a2f28', border='#c9a862', age=.5), k.wood, .05, .03)
        with b.at(x=0, y=DEEP, rot=-90): sh = [sash_window(b, 4.9, g + .80, .78, 1.38, 0, k, hood='flat', frame=.10, shutters=k.door), closed_shutters(b, 1.9, g + .80, .78, 1.38, 0, k, k.door, .10, gap=8)]; b.wall(0, DEEP, g, g + f, 0, sh, k.wall, .12, k.sash); stove(b, 3.75, g + 1.25, k, 1.0); b.box(DEEP + o - .14, DEEP + o, -.035, 0, g, g + f, k.trim, 'b'); [b.box(x, x + .13, -.03, 0, g, g + f, k.trim, 'b') for x in (0, DEEP - .13)]; wires(b, .3, 7.2, g + f - .42, k); b.box(0, DEEP + o, -.04, 0, g - .10, g + .06, k.trim, 'b'); patch(b, 3.3, g + .3, .8, .9, -.02, k.rust, 2)
        with b.at(x=w, rot=90): b.wall(0, DEEP, g + .05, g + f, 0, [], k.wall)
        h = g + f; zr = front_gable(b, w, h, k, 39, over=.42, side=.34, y0=-o, y1=DEEP, wall=k.wall, teeth=6, chimney=(1.1, 2.6)); closed_shutters(b, w / 2 - .34, h + .30, .68, .78, -o - .05, k, k.door, .07); gull(b, w / 2, 1.2, zr + .10, k, 200)
        for x in (.10, w - .10): console(b, x, -o, h + .02, .36, .42, k.trim, .10)
    grs = mended(advert(gr, 'a_ad', ad_words([('ESKİ EŞYA', .30, .80, '#8f2f2a'), ('alınır · satılır', .72, .42, '#2f4a56', 'BarlowCondensed-700i')], 3.3, 1.5), 3.35, 6.55, 1.95, 3.0, .38, .9, 5, .001), 'a_side', [(1.2, 1.4, .9, 1.0, 'brick'), (5.6, -.5, 1.2, .6, 'brick'), (3.2, .1, .6, .6, 'cement')], 6)
    with left(b): b.wall(0, DEEP, BASE, g, 0, [], grs); base(b, k, .12); chair(b, 6.35, -.26, .95, k.wood, 0, 1, 0); frame_pic(b, 5.10, .78, .62, .98, 0, k.brass, k.mirror, .06); wheel(b, 4.45, -.06, 1.35, .33, k); frame_pic(b, 3.45, 1.02, .56, .44, 0, k.wood, wide(S.printed('a_p2', art(landscape(5))), 1.6)); clock(b, 3.72, .72, 0, k, .15); standard = None; gasline(b, 2.75, -1.2, g - .4, k); ivy(b, [(1.3, -1.2, .6), (1.5, .3, 1.1), (1.2, 1.7, 1.3), (1.6, 3.1, 1.1), (1.1, 4.4, .9), (1.4, 5.5, .5)], k, .52, 22); ivy(b, [(.9, 1.0, .8), (.4, 2.4, 1.1), (.45, 3.8, .7)], k, .44, 22, stem=.02)
    with b.at(x=w, rot=90): b.wall(0, DEEP, BASE, g, 0, [], gr)
    hanging(b, 4.34, -.66, g + 2.05, 'antika', k, .78, .78)
    H.cables(b, 0, w, 0, g - .34, k, 2, 6); b.extras = dict(kind='house', wall=w, door=.4, floors=2, shop=[x0, x1]); return b


def barber(lit=0.0):
    """Barber downstairs (chair, mirrors, towels in the sun), a shuttered bay over the full width, arched windows, a glazed lantern on the
    roof."""
    b = B('barber', 33); k = Kit(33, '#f3eee2', '#f7f2e8', .36, '#2a8a8c', lit=lit); w = 3.9; g = 3.5; f1 = 2.9; f2 = 2.7; h = g + f1 + f2; Z = .14; holes = []; platform(b, w, 1.05, Z, k.stone, k.step); x0, x1 = .30, 2.66
    red = S.flat('b_red', '#b03a32', .35, spec=.7); wall_ = S.flat('b_wall', '#efe6d0', .6, vary=.05); wain = tile_floor('b_wain', '#e8f0ec', '#dfeae6', .10); room(b, .22, 2.74, Z, 2.80, .16, 2.4, tile_floor('b_floor', '#ece6d8', '#2f3438', .24), wall_, S.flat('b_ceil', '#e9e4d6', .8)); b.box(.22, 2.74, 2.36, 2.4, Z, 1.24, wain, 'blru'); b.box(.22, 2.74, 2.33, 2.4, 1.24, 1.29, k.door, 'blr')
    with b.at(x=2.74, y=2.4, rot=-90): b.box(0, 2.2, -.04, 0, Z, 1.24, wain, 'blru'); b.box(0, 2.2, -.06, 0, 1.24, 1.29, k.door, 'bl'); frame_pic(b, .95, 1.42, .75, .95, 0, k.brass, k.mirror, .05); b.box(.75, 1.9, -.30, 0, .92, .98, k.marble, 'b')
    frame_pic(b, .62, 1.36, 1.05, .90, 2.4, k.chrome, k.mirror, .05); [b.blob(x, 2.31, z, .032, .032, .032, k.bulb, 1, 0, 6, 4) for x in (.56, 1.73) for z in (1.42, 1.66, 1.90, 2.14)]; [b.light(x, 2.2, 1.8, '#ffdfb0', .16 * (1 + 2 * lit), .05, to=(x, 2.2, 2.2)) for x in (.5, 1.8)]; b.box(.45, 1.90, 2.08, 2.4, .90, .96, k.marble, 'b'); bottles(b, .50, 1.85, 2.24, .96, [S.flat('b1', '#3f8a9c', .2, spec=.8), S.flat('b2', '#d9b24a', .25, spec=.8), S.flat('b3', '#e8e6de', .3), S.flat('b4', '#8a3a34', .3, spec=.7), k.chrome], (.12, .24), .11); b.box(.95, 1.40, 1.98, 2.36, .74, .90, k.white, 'bu')
    for i, (x, z) in enumerate(((1.98, 1.95), (2.32, 1.95), (1.98, 1.42), (2.32, 1.42))): frame_pic(b, x, z, .28, .42, 2.4, k.dark, poster(f'b_p{i}', i), .015)
    barber_chair(b, 1.22, 1.22, Z, k, red, 12); b.light(.6, 1.2, 2.72, '#fff0d8', .75 * (1 + 2 * lit), .05, to=(2.3, 1.2, 2.72)); b.box(.55, 2.35, 1.17, 1.23, 2.74, 2.80, k.bulb, 't'); chair(b, .55, .85, Z, k.door, 60)
    # shop front
    holes.append((x0, x1, Z, 2.74, 0))
    for x in (x0 - .115, x1 - .005): b.bevbox(x, x + .12, -.07, .10, Z, 2.78, k.door, .012, 'bu'); H.panel(b, x + .02, x + .10, Z + .1, .95, -.07, k.door, .015); H.panel(b, x + .02, x + .10, 1.05, 2.6, -.07, k.door, .015)
    b.box(x0, 1.62, -.02, .06, Z, .74, k.door, 'b'); [H.panel(b, a, a + .58, Z + .09, .66, -.02, k.door) for a in (.34, .98)]; b.bevbox(x0, 1.66, -.06, .10, .74, .79, k.door, .01, 'b'); b.box(1.60, 1.68, -.02, .06, Z, 2.74, k.door, 'b'); b.box(x0, x1, -.01, .06, 2.24, 2.31, k.door, 'blr'); [b.box(x, x + .035, 0, .05, 2.31, 2.74, k.door, 'btu') for x in (.62, .95, 1.28, 2.0, 2.33)]
    with b.at(x=2.64, y=.02, rot=-104): pane(b, -.0, .90, .78, 2.22, 0, _alu(k, k.door), .08, 1, 1); leaf_back(b, .90, .78, 2.22, k, k.door, .08, 1, 1); b.box(0, .90, 0, .05, Z + .01, .78, k.door, 'u'); H.panel(b, .10, .80, Z + .10, .68, 0, k.door)
    b.box(x0 - .16, x1 + .16, -.14, 0, 2.78, 3.30, k.door, 'b'); b.cornice(x0 - .16, x1 + .16, -.14, 3.30, [(0, 0), (.04, .03), (.09, .07), (.10, .11), (0, .13)], k.door)

    def scissors(im):
        from PIL import ImageDraw
        d = ImageDraw.Draw(im); H_ = im.height
        for x, s_ in ((im.width * .115, 1), (im.width * .885, -1)): d.line((x - 16 * s_, H_ * .24, x + 16 * s_, H_ * .60), fill='#c23a34', width=6); d.line((x - 16 * s_, H_ * .60, x + 16 * s_, H_ * .24), fill='#c23a34', width=6); [d.ellipse((x + q - 7, H_ * .70 - 7, x + q + 7, H_ * .70 + 7), outline='#c23a34', width=5) for q in (-17, 17)]
    b.quad((x0 - .10, -.144, 2.82), (x1 + .10, -.144, 2.82), (x1 + .10, -.144, 3.26), (x0 - .10, -.144, 3.26), sign('b_sign', [('BERBER', .84, .50, '#1f5f66')], 2.56, .44, '#f3e9d2', border='#c9a24a', deco=scissors))
    holes.append(H.door(b, 2.98, Z, .70, 2.36, 0, k, leaves=1, steps=0, lamp=False, col=paint('b_house', '#6b3f2f', 'v', .3, 7))); pole(b, .09, -.13, 1.45, k, .92, .062); tw = [S.cloth('t_w', '#f3f0e8', '#d8653f', 'stripe', 2), S.cloth('t_b', '#3f9aa5', pattern='plain'), S.cloth('t_o', '#e08a3f', pattern='plain'), S.cloth('t_y', '#ecd9a0', pattern='plain'), S.cloth('t_n', '#f4f2ec', pattern='plain')]
    towels(b, .36, -.62, Z, k, tw, .92, 1.02, 0); chair(b, 1.78, -.62, Z, S.flat('c_yel', '#dca93f', .55), -12); pot(b, 3.72, -.85, Z, k, S.flat('t1', '#c8a02e', .4), 1.1, 'tin', flower=1); pot(b, 2.52, -.90, Z, k, s=1.05, flower=0)
    # bay over the full width
    p = rect(0, w, .70); bay(b, p, g + .04, g + f1 - .12, k, (1, 2, 1), ww=.84, wh=1.60, sill=.74, under='console', nf=2, fh=.55, shut=k.door, hood='none', flowers=0, top=True)
    flower_box(b, .62, 1.52, -.88, g + .72, k, 1)
    z2 = g + f1 + .46
    for i in range(3): x = .42 + i * 1.12; holes.append(sash_window(b, x, z2, .72, 1.72, 0, k, .14, .36, frame=.09, hood='none', cols=2, rows=2, sill=True))
    b.box(-.0, .16, -.03, 0, z2 - .1, h - .3, k.post, 'b'); b.box(w - .16, w, -.03, 0, z2 - .1, h - .3, k.post, 'b'); b.cornice(0, w, 0, h - .32, MAIN, k.trim); [b.box(x - .035, x + .035, -.13, 0, h - .26, h - .14, k.trim, 'b') for x in np.linspace(.12, w - .12, 16)]
    # parapet, balls, lantern
    ih = h + .62; terrace(b, w, h, k, .62, m=k.plain); [H.panel(b, .18 + i * 1.2, 1.32 + i * 1.2, h + .20, h + .54, 0, k.wall, .03, .018) for i in range(3)]; [b.lathe([(.09, 0), (.05, .05), (.06, .09), (.13, .20), (.13, .27), (.07, .37), (0, .40)], k.marble, 10, x, .08, ih + .07) for x in (.10, w - .10)]
    lx, ly, lw = 1.15, 1.3, 1.7; b.box(lx, lx + lw, ly, ly + lw, h, h + .75, k.wall, 'bu')
    for r_, (x, y) in ((0, (lx, ly)), (-90, (lx, ly + lw)), (90, (lx + lw, ly))):
        with b.at(x=x, y=y, rot=r_): [pane(b, .04 + i * .41, .43 + i * .41, h + .75, h + 1.75, .0, k, .04, 2, 1) for i in range(4)]
    b.box(lx - .02, lx + lw + .02, ly - .02, ly + lw, h + 1.75, h + 1.90, k.trim, 'b'); c, zt = (lx + lw / 2, ly + lw / 2), h + 2.55; e = [(lx - .22, ly - .22), (lx + lw + .22, ly - .22), (lx + lw + .22, ly + lw + .2), (lx - .22, ly + lw + .2)]; [b.face([(*e[i], h + 1.90), (*e[(i + 1) % 4], h + 1.90), (*c, zt)], k.zinc) for i in range(4)]; b.face([(*q, h + 1.90) for q in e[::-1]], k.soffit); b.lathe([(.05, 0), (.03, .08), (.07, .16), (.05, .24), (.012, .30), (.008, .70), (0, .72)], k.brass, 8, *c, zt - .04); gull(b, .78, .08, ih + .07, k, 175)
    k.plain = mended(advert(k.plain, 'b_ad', ad_barber(), 3.55, 6.35, .75, 3.25, .36), 'b_side', [(5.9, 7.2, .8, .6, 'brick'), (1.3, 1.0, .9, .8, 'brick'), (1.0, 6.6, .7, .6, 'cement'), (3.0, 8.5, .4, .9, 'wet')], 7)
    with left(b):
        W = lambda x, z, hh=1.45, **kw: sash_window(b, x, z, .78, hh, 0, k, frame=.10, **{**dict(hood='flat'), **kw}); sh = [W(5.0, g + f1 + .7, hood='cornice', flowers=True), W(1.7, g + .8, shutters=k.door), W(1.7, g + f1 + .7), W(5.0, g + .8, shutters=k.door), bath_window(b, 3.45, g + f1 + 1.1, k, .5, .6)]
        base(b, k, .07); band(b, g - .05, k.trim); band(b, g + f1 - .05, k.trim); band(b, h - .32, k.trim, MAIN); quoins(b, k.post, g + .1, h - .36); pipe(b, 6.42, 0, h - .1, -1.4, k); ac_unit(b, 3.25, 0, g + 1.0, k); waste(b, 2.95, h - .5, -1.2, ((g + .4, -.4), (g + f1 + .5, .5))); stove(b, 4.3, g + 1.65, k, 1.0); gasline(b, 6.68, -1.2, g - .4, k); wires(b, .2, 6.8, g + .28, k, ((3.3, 2.0),)); hang(b, 1.35, 2.75, g + f1 + .38, k, 33, .42)
        aw = S.flat('aw_t', '#2f8a84', .7, vary=.08, dirt=.25), S.flat('aw_w', '#efe6d2', .7, vary=.06, dirt=.3); [awning(b, x - .22, z, 1.22, k, *aw) for x, z in ((1.7, g + f1 + 2.42), (5.0, g + 2.52), (1.7, g + 2.52))]
    hanging(b, 3.84, -.70, g + 2.05, 'berber', k, .52, 1.30)
    body(b, w, h + .62, k, holes, side_holes=sh); plate_no(b, 3.23, 2.86, 11, k, w=.2, h=.14); nazar(b, 3.33, 2.10, k, .12); H.cables(b, 0, w, 0, g - .22, k, 2, 12); b.extras = dict(kind='house', wall=w, door=.4, floors=3, shop=[x0, x1]); return b


def garage(lit=0.0):
    """Bicycle workshop in a low shed: one roller shutter is down and painted, the other is up (bench, tools, a bike on the stand). What finds
    no room inside lies on the corrugated roof; a yellow bike on the edge is the shop sign. On the LEFT wall a stencilled rider."""
    b = B('garage', 35); k = Kit(35, '#efe9dd', '#d9d2c4', .74, '#4a6a78', lit=lit, peel=1.15); w = 7.6; h = 3.72; D = 6.4; s_ = .115; Z = .05; holes = []; con = S.concrete('w_conc', '#a59f95', stain=.8, seed=6); platform(b, w, .95, Z, con, con)
    steel = S.metal('w_steel', '#7f8a8e', .3, 4, gloss=.45, bare=True); gr = graffiti('DİK İNİŞ', 2.95, 1.75, ('#f08a3c', '#e2487a'), tag='34', px=170); r1 = wide(rollup('w_roll', '#8f9a9c', art(gr), lambda P: ((P[:, 0] - .58) / 2.95, (P[:, 2] - .55) / 1.75), 3), 1.5)
    # left opening: shutter down
    xa, xb = .48, 3.62; holes.append((xa, xb, Z, 2.80, 0)); b.quad((xa, .13, Z), (xb, .13, Z), (xb, .13, 2.80), (xa, .13, 2.80), r1); b.box(xa, xb, .09, .13, Z, Z + .09, steel, 'b')
    for x in (xa, xb - .07): b.box(x, x + .07, .02, .13, Z, 2.80, steel, 'bu')
    b.bevbox(xa - .06, xb + .06, -.16, .0, 2.78, 3.06, steel, .02, 'b'); b.box(1.95, 2.10, .05, .09, Z + .10, Z + .16, k.dark, 'b')
    # right opening: shutter up, the workshop behind it
    xc, xd = 4.10, 7.10; holes.append((xc, xd, Z, 2.80, 0)); b.quad((xc, .10, 2.46), (xd, .10, 2.46), (xd, .10, 2.80), (xc, .10, 2.80), rollup('w_roll2', '#8f9a9c', seed=5)); b.box(xc, xd, .06, .13, 2.40, 2.47, steel, 'b'); b.bevbox(xc - .06, xd + .06, -.16, .0, 2.78, 3.06, steel, .02, 'b')
    for x in (xc, xd - .07): b.box(x, x + .07, .02, .13, Z, 2.80, steel, 'bu')
    inn = render('w_in', '#d9cfb4', .55, 6, 0, peel=.6); room(b, xc - .10, xd + .08, Z, 3.05, .18, 3.3, con, inn, S.wood('w_ceil', '#7a6450', 'v', .16, .6, 4)); red, blu, yel, grn = (S.flat(n, c, .35, coat=.4) for n, c in (('w_red', '#c23a2c'), ('w_blu', '#2f6f9c'), ('w_yel', '#e9b32c'), ('w_grn', '#4f8a5a')))
    b.quad((4.45, 3.27, 1.35), (6.65, 3.27, 1.35), (6.65, 3.27, 2.45), (4.45, 3.27, 2.45), wide(S.printed('w_peg', art(pegboard()), .15, .6), 1.6)); b.bevbox(4.35, 6.85, 2.62, 3.28, .90, .97, k.wood, .012, 'b'); [b.box(x, x + .08, 2.70, 2.78, Z, .90, k.wood, 'btu') for x in (4.42, 6.70)]; b.box(4.40, 6.80, 2.75, 3.25, .36, .40, k.wood, 'b'); b.bevbox(4.55, 4.98, 2.75, 3.05, .97, 1.19, red, .02, 'bu'); b.box(5.35, 5.62, 2.60, 2.82, .97, 1.12, steel, 'b'); b.box(5.40, 5.57, 2.50, 2.62, 1.02, 1.12, steel); bottles(b, 5.75, 6.7, 3.05, .97, [red, yel, k.dark, blu, k.white], (.12, .26), .13); [tyre(b, 6.35, 3.0, .41 + i * .09, k.dark, .26, .040, 12) for i in range(3)]; b.bevbox(4.6, 5.2, 2.85, 3.2, .41, .72, S.flat('w_box', '#a5825a', .8), .01, 'bu')
    with b.at(x=xd + .08, y=3.3, rot=-90): shelf(b, .3, 1.8, 0, 1.5, .28, k.wood); bottles(b, .35, 1.75, -.13, 1.5, [red, yel, k.dark, blu, k.white, grn], (.14, .28), .16); frame_pic(b, .7, 1.95, .5, .7, 0, k.dark, wide(S.printed('w_post', art(_race()), .3, .6), 1.6), .015)
    for x, y, z, r in ((4.55, .75, 2.02, .33), (6.62, .70, 2.05, .33), (6.55, 1.5, 1.98, .33)): wheel(b, x, y, z, r, k, spokes=8); b.tube([(x, y, z + r), (x, y, 3.05)], .006, k.dark, 3)
    bike(b, 4.98, 1.25, .52, k, red, 0, 1.0, 0); b.lathe([(.26, 0), (.26, .03), (.03, .06)], steel, 10, 5.36, 1.62, Z); b.tube([(5.36, 1.62, Z), (5.36, 1.62, 1.42), (5.36, 1.30, 1.42)], .022, steel, 6); b.box(5.31, 5.41, 1.18, 1.34, 1.36, 1.48, blu); [lampshade(b, x, 1.9, 2.42, k, .63, 0, grn, .18, .7) for x in (5.0, 6.2)]
    # signs
    bd = sign('w_sign', [('BİSİKLET TAMİRİ', .74, .52, '#fdf3dc')], 2.94, .44, '#1f5f7a', border='#e9b32c', age=.4); board(b, 4.13, 7.07, 3.14, 3.58, -.02, bd, k.dark, .07, .03)
    # things in front of it
    bike(b, .55, -.30, Z, k, blu, 0, .98, -9); [tyre(b, 3.86, -.42, Z + i * .10, k.dark, .32, .046) for i in range(4)]; wheel(b, 7.33, -.13, .39, .33, k, spokes=8); b.bevbox(2.70, 3.10, -.78, -.42, Z, .40, blu, .02, ''); cat(b, 3.86, -.42, Z + .39, fur('fur_o'), -60, 'loaf', 1.15); pot(b, 7.34, -.62, Z, k, S.flat('t1', '#c8a02e', .4), 1.15, 'tin', flower=0); b.lathe([(.12, 0), (.15, .27), (.155, .28)], red, 10, 2.42, -.62, Z)
    # walls
    b.wall(0, w, BASE, h, 0, holes, k.wall, .18, con); sd = wide(mended(advert(k.plain, 'w_mural', mural_garage(), 1.50, 6.35, .10, 3.12, .22, .96, 7, .035), 'w_side', [(3.4, 3.45, 1.2, .22, 'brick'), (5.5, -.5, .8, .5, 'brick')], 9), 1.35)
    with left(b, D): wires(b, .3, 5.9, 3.24, k); ivy(b, [(.35, -1.2, .6), (.45, .2, 1.0), (.3, 1.4, 1.2), (.5, 2.6, .9), (.4, 3.6, .7)], k, .42, 22)
    with left(b, D): sh = []; b.wall(0, D, BASE, h, 0, sh, sd, .16, con, top=[(0, h + D * s_), (D, h)]); b.box(D - .28, D + .02, -.05, 0, BASE, h - .02, con, 'bu')
    with b.at(x=w, rot=90): b.wall(0, D, BASE, h, 0, [], k.plain, top=[(0, h), (D, h + D * s_)])
    # roof of trapezoidal sheets, each from another building site
    tin = [S.metal('w_t1', '#9aa3a5', .35, 1, gloss=.5, bare=True), S.metal('w_t2', '#8b8580', .85, 2, gloss=.6, bare=True), S.metal('w_t3', '#7f9aa3', .5, 3, gloss=.55), S.flat('w_grp', '#cdbf86', .4, vary=.1, dirt=.5)]; x = -.24; pw = .25; r = b.r
    for i, (n, m) in enumerate(((7, 0), (5, 1), (4, 3), (7, 2), (5, 0), (4, 1))):
        ya, yb = -.34 - .07 * r.random(), D + .2; dz = .018 * (i % 2); P = []
        for j in range(n): P += [(x + j * pw, 0), (x + j * pw + .10, 0), (x + j * pw + .13, .042), (x + j * pw + .22, .042)]
        P.append((x + n * pw + .02, 0)); zz = lambda y: h + .07 + dz + y * s_
        for (u, a), (v, c) in zip(P, P[1:]): b.quad((u, ya, zz(ya) + a), (v, ya, zz(ya) + c), (v, yb, zz(yb) + c), (u, yb, zz(yb) + a), tin[m]); b.quad((u, ya, zz(ya) + a - .012), (v, ya, zz(ya) + c - .012), (v, ya, zz(ya) + c), (u, ya, zz(ya) + a), tin[m])
        x += n * pw
    b.box(-.16, w + .16, -.26, -.14, h - .10, h + .035, k.wood, 'b'); b.quad((-.2, 0, h + .02), (w + .2, 0, h + .02), (w + .2, -.36, h - .02), (-.2, -.36, h - .02), k.soffit); R_ = lambda y: h + .11 + y * s_
    # what lies on the roof
    bike(b, 1.02, .22, R_(.22) - .01, k, yel, 0, 1.0, 0)
    for x, y, n in ((3.4, .9, 1), (4.25, 2.2, 2), (.7, 2.6, 1)): [tyre(b, x + .03 * i, y, R_(y) + .10 * i, k.dark, .33, .046) for i in range(n)]
    tank = S.flat('w_tank', '#dfe3e2', .45); [b.box(x, x + .10, 3.2, 4.6, R_(3.2) - .1, R_(4.0) + .14, con) for x in (5.3, 6.3)]; b.lathe([(.55, 0), (.58, .08), (.58, .34), (.55, .38), (.58, .42), (.58, .74), (.55, .78), (.58, .82), (.58, 1.06), (.46, 1.18), (.20, 1.22), (.20, 1.29), (0, 1.30)], tank, 14, 5.85, 3.9, R_(4.0) + .14); b.tube([(6.4, 3.7, R_(4) + .4), (6.7, 3.4, R_(3.4)), (6.7, .5, R_(.5)), (6.7, -.4, h - .1)], .018, k.white, 5)
    b.tube([(2.4, 3.6, R_(3.4)), (2.4, 3.6, R_(3.6) + 1.15)], .075, steel, 8); b.lathe([(.17, 0), (.05, .12), (0, .13)], steel, 10, 2.4, 3.6, R_(3.6) + 1.22); BB.dish(b, 7.05, .6, R_(.6) - .1, k, .34, -30); cat(b, 2.86, 1.05, R_(1.05) + .04, fur('fur_b', '#3a3633', '#262321'), -30, 'loaf', 1.1); [b.blob(x, y, R_(y) + .05, .15, .12, .09, k.stone, i, .5, 7, 4) for i, (x, y) in enumerate(((1.6, 1.7), (5.1, .7), (6.0, 1.2)))]
    b.tube([(6.3, D + .8, 0), (6.5, D + .7, 3.0), (6.1, D + .5, 4.9)], [.16, .13, .08], k.bark, 7); lf, bk_ = S.leaf('fig_l', '#4f7d36', '#93b050', 6), hedge('fig_b', '#3a632a', '#7fa13e', 9, .16); bush(b, 6.2, D + .5, 5.75, 1.9, 1.25, 1.25, k, lf, bk_, 260, .26, 3, lump=6, seg=(11, 7)); bush(b, 4.3, D + .8, 5.2, 1.2, 1.0, .85, k, lf, bk_, 110, .25, 5, lump=4, seg=(10, 6))
    hanging(b, .14, 0, h - .22, 'tamir', k, .80, .80)
    H.cables(b, 0, w, 0, h - .14, k, 2, 6); H.wall_lamp(b, 3.86, 0, 2.95, k); b.extras = dict(kind='house', wall=w, door=.6, floors=1, shop=[xc, xd], mural='left'); return b


def _race():
    """Poster in the workshop: a rider in front of mountains (own drawing)."""
    from PIL import Image
    s = Pen(1.0, 1.4, 150, '#efc56a'); s.oval(.66, .42, .20, .20, '#f6e6b8'); s.fill([(0, .95), (.25, .55), (.45, .80), (.70, .48), (1.0, .85), (1.0, 1.4), (0, 1.4)], '#3f6f7a', curve=False); s.fill([(0, 1.12), (1.0, .98), (1.0, 1.4), (0, 1.4)], '#274b56', curve=False); im = s.out(); r = rider(60, '#1d2226'); r = r.resize((int(im.width * .9), int(im.width * .9 * r.height / r.width))); im.paste(r, (int(im.width * .05), int(im.height * .40)), r); write(im, 'YOKUŞ AŞAĞI', (im.width / 2, im.height * .92), int(im.height * .11), '#fdf3dc', max_width=im.width * .9); return im


# ---------------------------------------------------------------------------------------------------- the pastry shop on the corner
def _tray(kind, px=110):
    """Baking trays from above: baklava, cookies, cream slices."""
    s = Pen(1.2, .8, px, '#b9bdbf'); r = np.random.default_rng(kind)
    if kind == 0:
        s.fill([(.05, .05), (1.15, .05), (1.15, .75), (.05, .75)], '#c98a35', curve=False)
        for i in range(-8, 14): s.line([(i * .11, 0), (i * .11 + .8, .8)], '#7d4a18', .014, False); s.line([(i * .11 + .8, 0), (i * .11, .8)], '#7d4a18', .014, False)
        for i in range(11):
            for j in range(8): s.oval(i * .11 + (.055 if j % 2 else 0) + .045, j * .11 + .02, .022, .018, '#8aa544')
    elif kind == 1:
        for i in range(8):
            for j in range(5): x, y, c = .11 + i * .14, .12 + j * .14, ('#c98d4c', '#7a4a2c', '#e0b878')[int(r.integers(3))]; s.oval(x, y, .058, .055, c); s.oval(x, y, .022, .02, ('#a8322c', '#f0dcb0', '#5a3018')[int(r.integers(3))])
    else:
        for i in range(7):
            for j in range(3): x, y, c = .06 + i * .157, .07 + j * .235, ('#f3e6d0', '#e79aa8', '#6b3a22', '#f0d070')[(i + j) % 4]; s.fill([(x, y), (x + .13, y), (x + .13, y + .19), (x, y + .19)], c, curve=False); s.oval(x + .065, y + .095, .028, .028, ('#b02a34', '#fff6e8', '#f3e6d0', '#7a9a3a')[(i + j) % 4])
    return s.out()


def cake(b, x, y, z, r, h, m, icing, k, top=None, stand=0.10):
    """Cake on a glass foot."""
    if stand: b.lathe([(r * .45, 0), (.02, stand * .6), (r * 1.2, stand)], k.white, 6, x, y, z)
    b.lathe([(r, stand), (r, stand + h * .8)], m, 8, x, y, z); b.lathe([(r * 1.04, stand + h * .72), (r * .95, stand + h * 1.06), (0, stand + h * 1.06)], icing, 8, x, y, z)
    if top is not None: b.blob(x, y, z + stand + h * 1.12, r * .24, r * .24, r * .24, top, 1, 0, 4, 2)


def corner(lit=0.0):
    """House on a street corner (left front): pastry shop with its door in the cut corner, above it a round tower of bays under a zinc dome;
    balcony, three rows of different windows, attic with dormers. Both streets are fully worked out."""
    b = B('corner', 36); k = Kit(36, '#f2ede2', '#f5f0e6', .36, '#5c2630', lit=lit, stone=('#c4baa7', '#b1a793', '#d2c9b6', '#a79d8a')); w = 9.0; D = DEEP; c = 1.72; g = 4.05; F = (3.10, 2.95, 2.70); h = g + sum(F); Z = .16; m = k.door; st = k.marble; gold = S.flat('p_gold', '#d9b257', .35, spec=.9); aw = S.cloth('p_awn', '#c25a6e', '#f7eddd', 'stripe', 7)
    gs = S.stone('p_rust', 'ashlar', ('#cfc6b4', '#c2b8a4', '#d8cfbd'), '#8d8372', .62, .345, .022, .5, seed=8); Cx, R_ = 1.0, 1.5; e_ = math.sqrt(R_ * R_ - Cx * Cx); a0, a1 = math.atan2(e_, -Cx), math.atan2(-Cx, e_) + 2 * math.pi; arc = [(Cx + R_ * math.cos(a), Cx + R_ * math.sin(a)) for a in np.linspace(a0, a1, 6)]; lo = [(0, D), (0, c), (c, 0), (w, 0), (w, D)]; up = [(0, D)] + arc + [(w, 0), (w, D)]; X2 = Cx + e_

    def window_front(x0, x1, z0, z1, n):
        """Shop window without glass: panels below, mullions, small lights above."""
        b.box(x0 - .12, x1 + .12, -.10, .04, .10, z0, m, 'b'); [H.panel(b, x0 + (x1 - x0) * i / n + .05, x0 + (x1 - x0) * (i + 1) / n - .05, .22, z0 - .10, -.10, m) for i in range(n)]; b.bevbox(x0 - .15, x1 + .15, -.15, .06, z0, z0 + .06, m, .012, 'b')
        for x in (x0 - .12, x1): b.bevbox(x, x + .12, -.10, .06, z0 + .06, z1, m, .012, 'bu')
        for i in range(1, n): b.box(x0 + (x1 - x0) * i / n - .025, x0 + (x1 - x0) * i / n + .025, -.03, .05, z0 + .06, z1, m, 'bu')
        b.box(x0, x1, -.03, .05, z1 - .52, z1 - .46, m, 'blr'); q = 2 * n; [pane(b, x0 + (x1 - x0) * i / q + .01, x0 + (x1 - x0) * (i + 1) / q - .01, z1 - .46, z1, .0, _alu(k, m), .03, 1, 1) for i in range(q)]; return (x0, x1, z0, z1, 0)

    def fascia(x0, x1, text, name, y=0.0):
        b.box(x0, x1, y - .16, y, 3.12, 3.62, m, 'b'); b.cornice(x0, x1, y - .16, 3.62, [(0, 0), (.04, .03), (.09, .07), (.10, .11), (0, .13)], m); b.quad((x0 + .06, y - .164, 3.16), (x1 - .06, y - .164, 3.16), (x1 - .06, y - .164, 3.58), (x0 + .06, y - .164, 3.58), sign(name, text, x1 - x0 - .12, .42, '#5c2630', '#e9c877', border='#d9b257', age=.25))
    # ---- ground floor
    with facet(b, lo[0], lo[1]):
        L = D - c; hl = [window_front(1.55, 4.75, .72, 3.02, 3)]; fascia(1.35, 4.95, [('KURABİYE · BÖREK', .66, .50)], 'p_s1'); BB.awn(b, 1.40, 4.90, -.17, 3.10, aw, k, .80, .36, .20, 9); b.wall(0, L, BASE, g, 0, hl, gs, .2, st); b.box(-.02, L + .02, -.07, 0, BASE, .10, k.stone, 'b'); b.box(-.02, 1.40, -.07, 0, .10, .55, k.stone, 'b')
    with facet(b, lo[1], lo[2]):
        L = c * math.sqrt(2); b.wall(0, L, BASE, g, 0, [(.42, L - .42, Z, 3.02, 0)], gs, .25, st); fascia(.10, L - .10, [('PASTANE', .84, .50)], 'p_s2'); steps(b, .22, L - .22, Z, 1, st, first=.62, mb=k.stone); b.box(0, L, -.07, 0, BASE, .0, k.stone, 'b')
        for x in (.30, L - .42): b.bevbox(x, x + .12, -.10, .08, Z, 3.06, m, .012, 'bu')
        b.box(.42, L - .42, -.02, .05, 2.50, 2.56, m, 'blr'); [pane(b, .42 + (L - .84) * i / 4 + .005, .42 + (L - .84) * (i + 1) / 4 - .005, 2.56, 3.02, 0, _alu(k, m), .03, 1, 1) for i in range(4)]
        for hx, r_, s_ in ((.44, 78, 1), (L - .44, 102, 1)):
            with b.at(x=hx, y=.06, rot=r_): pane(b, 0, .72, Z + .62, 2.48, 0, _alu(k, m), .09, 1, 1); b.box(0, .72, 0, .05, Z + .02, Z + .62, m, 'u'); b.tube([(.60, -.05, 1.0), (.60, -.05, 1.6)], .014, gold, 5)
        pot(b, .36, -.36, Z, k, S.flat('t3', '#e6dfd0', .4), 1.25, 'tin'); pot(b, L - .36, -.36, Z, k, S.flat('t3', '#e6dfd0', .4), 1.25, 'tin'); H.wall_lamp(b, .14, 0, 2.62, k); H.wall_lamp(b, L - .14, 0, 2.62, k)
    with facet(b, lo[2], lo[3]):
        L = w - c; hl = [window_front(.50, 2.60, .72, 3.02, 2), window_front(2.96, 5.06, .72, 3.02, 2)]; fascia(.30, 5.26, [('BAKLAVA · KURABİYE · DONDURMA', .66, .50)], 'p_s3'); BB.awn(b, .36, 2.74, -.17, 3.10, aw, k, .80, .36, .20, 7); BB.awn(b, 2.82, 5.20, -.17, 3.10, aw, k, .80, .36, .20, 7); hl.append(iron_door(b, 5.80, Z, 1.0, 3.05, 0, k, arch=.50, m=plate('p_door', '#2d4a42', .25, 3), frame=.20, lamp=False)); steps(b, 5.50, 7.08, Z, 1, st, first=.42, mb=k.stone); b.wall(0, L, BASE, g, 0, hl, gs, .2, st)
        for x0, x1 in ((-.02, .36), (5.2, 5.5), (7.08, L + .02)): b.box(x0, x1, -.07, 0, -1.5, .55, k.stone, 'b')
        b.box(.36, 5.2, -.07, 0, -1.5, .10, k.stone, 'b'); b.box(-.02, L + .02, -.07, 0, BASE, -1.5, k.stone, 'b'); plate_no(b, 5.30, 2.55, 34, k)
    with b.at(x=w, rot=90): b.wall(0, D, BASE, h, 0, [], k.plain)
    # ---- inside the shop
    fl, wl, ce = tile_floor('p_floor', '#efe7d8', '#b98a8e', .3), S.flat('p_wall', '#f0dfcf', .7, vary=.05), S.flat('p_ceil', '#efe6d6', .8); q = [(c + .1, .2), (6.95, .2), (6.95, 3.6), (2.6, 3.6), (2.6, 5.8), (.2, 5.8), (.2, c + .1)]; b.face([(*p, Z) for p in q], fl); b.face([(*p, 3.1) for p in q[::-1]], ce); b.quad((2.6, 3.6, Z), (6.95, 3.6, Z), (6.95, 3.6, 3.1), (2.6, 3.6, 3.1), wl); b.quad((.2, 5.8, Z), (2.6, 5.8, Z), (2.6, 5.8, 3.1), (.2, 5.8, 3.1), wl); b.quad((2.6, 5.8, Z), (2.6, 3.6, Z), (2.6, 3.6, 3.1), (2.6, 5.8, 3.1), wl); frame_pic(b, .7, 1.5, .8, .6, 5.8, gold, wide(S.printed('p_pic', art(landscape(3))), 1.3)); b.quad((6.95, 3.6, Z), (6.95, .2, Z), (6.95, .2, 3.1), (6.95, 3.6, 3.1), wl)
    for z in (1.15, 1.60, 2.05): shelf(b, 2.7, 6.6, 3.6, z, .30, gold, .025); bottles(b, 2.8, 6.5, 3.42, z, [S.flat('p1', '#e7a0ae', .4), S.flat('p2', '#f1e6d2', .4), S.flat('p3', '#a7c9bd', .4), S.flat('p4', '#c9974a', .3, spec=.7), S.flat('p5', '#6b3a2a', .5), S.flat('p6', '#e9c877', .4)], (.18, .32), .30)
    sp, ch, pk, vn, ck = S.flat('ck_v', '#e8cf9e', .7), S.flat('ck_c', '#5a2f1c', .45, spec=.6), S.flat('ck_p', '#e88fa2', .5), S.flat('ck_w', '#fbf4e8', .5), S.flat('ck_r', '#b3202c', .25, spec=.8); trays = [wide(S.printed(f'p_tray{i}', art(_tray(i)), .05, .4), 1.6) for i in range(3)]; b.box(2.2, 6.3, 2.0, 2.6, Z, .95, m, 'bu'); [H.panel(b, 2.28 + i * .81, 3.02 + i * .81, Z + .12, .85, 2.0, m) for i in range(5)]; b.bevbox(2.14, 6.36, 1.94, 2.66, .95, 1.0, st, .01, 'b'); [cake(b, 2.9 + i * 1.0, 2.3, 1.0, .16 + .02 * (i % 3), .13, (sp, ch, pk, vn, sp, ch)[i], (vn, pk, vn, ch, pk, vn)[i], k, ck, .06 + .10 * (i % 2)) for i in range(4)]

    def display(x0, x1, seed):                                                   # goods in a shop window: tilted trays in front, cakes behind
        b.box(x0, x1, .06, .74, .60, .76, m, 'bu'); n = int((x1 - x0) / .62); d = (x1 - x0) / n
        for i in range(n):
            with b.at(x=x0 + d * i + .03, y=.10, z=.78, rx=20): b.quad((0, 0, 0), (d - .06, 0, 0), (d - .06, .36, 0), (0, .36, 0), trays[(i + seed) % 3]); b.box(0, d - .06, -.012, 0, -.02, .03, k.chrome, 'b')
        b.box(x0 + .05, x1 - .05, .48, .74, .76, 1.05, vn, 'bu'); n = int((x1 - x0) / .66); d = (x1 - x0) / n; [cake(b, x0 + d * (i + .5), .60, 1.05, .15 + .025 * ((i * 7 + seed) % 3), .12 + .03 * ((i + seed) % 2), (pk, sp, ch, vn)[(i + seed) % 4], (vn, pk, vn, ch)[(i + seed) % 4], k, ck if (i + seed) % 3 else None, .05 + .16 * ((i + seed) % 2)) for i in range(n)]
    with facet(b, lo[2], lo[3]): display(.52, 2.58, 0); display(2.98, 5.04, 2); [lampshade(b, x, .95, 2.42, k, .68, 1, gold, .15, .55) for x in (1.55, 4.0)]
    with facet(b, lo[0], lo[1]): display(1.57, 4.73, 1); [lampshade(b, x, .95, 2.42, k, .68, 1, gold, .15, .55) for x in (3.15,)]
    lampshade(b, 1.65, 1.65, 2.35, k, .75, 1, gold, .24, 1.0); b.light(2.4, 3.1, 2.95, '#ffe0b8', .7 * (1 + 2 * lit), .08, to=(6.4, 3.1, 2.95)); b.light(1.2, 4.6, 2.8, '#ffe0b8', .5 * (1 + 2 * lit), .08)
    with b.at(x=2.6, y=5.8, rot=-90): shelf(b, .2, 2.0, 0, 1.45, .28, gold, .025); bottles(b, .3, 1.9, -.16, 1.45, [S.flat('p1', '#e7a0ae', .4), S.flat('p3', '#a7c9bd', .4), S.flat('p6', '#e9c877', .4)], (.18, .32), .3)
    # ---- the tower of bays: underside, three storeys, dome
    A = [(0, 0), (.05, .03), (.07, .12), (.13, .18), (.14, .25), (0, .30)]; mould(b, lo[:2] + lo[2:], g - .30, A, st, caps=False); Q = (c / 2, c / 2); rg = lambda s, z: [(Q[0] + (p[0] - Q[0]) * s, Q[1] + (p[1] - Q[1]) * s, z) for p in arc]; loft(b, [rg(.30, g - .52), rg(.52, g - .40), rg(.74, g - .24), rg(.92, g - .08), rg(1.0, g + .06)], k.trim, True)
    z0 = g; n3 = [(1.0, 2.6, 4.2, 5.8), (.85, 2.4, 3.95)]
    for fl_, H_ in enumerate(F):
        z1 = z0 + H_; sill = (.12, .72, .74)[fl_]; wh = (2.30, 1.72, 1.52)[fl_]; ar = (0, 0, .24)[fl_]; hood = ('cornice', 'pediment', 'none')[fl_]
        for p, q in zip(arc, arc[1:]):
            with facet(b, p, q): L = dist(p, q); ww = .50; x = (L - ww) / 2; zs = z0 + .80; hh = (1.62, 1.55, 1.38)[fl_]; hl = [sash_window(b, x, zs, ww, hh, 0, k, .11, .18 if fl_ == 2 else 0, .07, 'none', cols=1)]; H.panel(b, x - .05, x + ww + .05, z0 + .24, zs - .16, 0, k.wall, .025, .016); b.wall(0, L, z0, z1, 0, hl, k.wall, .11, k.sash)
        for j in range(1, 5): post(b, arc, j, z0 + .10, z1 - .06, k.post, .055, .03)
        for (p, q), xs in zip(((arc[-1], (w, 0)), ((0, D), arc[0])), n3):
            with facet(b, p, q):
                L = dist(p, q); hl = []
                for i, x in enumerate(xs):
                    ww = (.96, .92, .80)[fl_]; front = L > 6; bal = fl_ == 0 and front and i in (1, 2); s_ = sill if fl_ or bal else .80; hh = wh if fl_ or bal else 1.62; hl.append(sash_window(b, x - ww / 2, z0 + s_, ww, hh, 0, k, .15, ar, .10, hood, sill=not bal, rows=3 if bal else 2, cols=2, flowers=(fl_ == 1 and i in (0, 3)) or (fl_ == 2 and i == 1)))
                    if not bal: H.panel(b, x - ww / 2 - .02, x + ww / 2 + .02, z0 + .24, z0 + s_ - .16, 0, k.wall, .03, .018)
                b.wall(0, L, z0, z1, 0, hl, k.wall, .16, k.sash)
                for x in ((L - .36,) if front else (0,)): b.box(x, x + .36, -.05, 0, z0 + .10, z1 - .05, k.post, 'b')
                if fl_ == 0 and front:                                          # balcony in front of the two middle doors
                    b.bevbox(1.92, 4.88, -.82, 0, z0 - .06, z0 + .10, st, .02, 'b'); [console(b, x, 0, z0 - .06, .72, .30, st, .18) for x in (2.10, 3.40, 4.70)]; rail(b, [(1.97, 0, z0 + .10), (1.97, -.77, z0 + .10), (4.83, -.77, z0 + .10), (4.83, 0, z0 + .10)], k, .95, .12, belly=True); [pot(b, x, -.55, z0 + .10, k, s=1.1, flower=f_) for x, f_ in ((2.2, 0), (2.62, None), (4.6, 1))]
        z0 = z1
        if fl_ < 2: mould(b, up, z1 - .06, [(0, 0), (.05, .03), (.06, .11), (.10, .15), (0, .18)], k.trim, caps=False)
    MC = [(0, 0), (.05, .03), (.06, .16), (.12, .20), (.12, .26), (.36, .29), (.38, .37), (.43, .46), (0, .50)]; mould(b, up, h - .10, MC, k.trim, caps=False)
    for (p, q), n in ((((X2, 0), (w, 0)), 18), (((0, D), arc[0]), 13)):
        with facet(b, p, q): L = dist(p, q); [b.box(x - .06, x + .06, -.33, -.10, h + .09, h + .19, k.trim, 'b') for x in np.linspace(.22, L - .16, n)]
    # attic: lead mansard with dormers behind a low balustrade, the dome on the tower
    mz = h + .40; inn = [(p[0], p[1]) for p in off([(0, D), (0, 0), (w, 0), (w, D)], -.10)]; top = [(p[0], p[1]) for p in off([(0, D), (0, 0), (w, 0), (w, D)], -.75)]; ld = S.metal('p_lead', '#77858c', .12, 5, gloss=.6, bare=True, ribs=.55, rib_depth=.03); loft(b, [[(*p, mz) for p in inn], [(*p, mz + 1.62) for p in top]], ld); b.face([(*p, mz + 1.62) for p in (top[1], top[2], (top[2][0], D), (top[1][0], D))], k.lead); mould(b, [(0, D), (0, 0), (w, 0), (w, D)], mz + 1.60, [(-.75, 0), (-.68, .02), (-.68, .10), (-.75, .12)], k.lead, caps=False)
    for x in (3.5, 5.15, 6.8):
        with b.at(x=x, y=.16, z=mz): b.box(-.44, .44, 0, .85, 0, 1.30, k.trim, 'bf'); hl = [sash_window(b, -.30, .22, .60, 1.12, 0, k, .10, .30, .07, 'none')]; b.wall(-.44, .44, 0, 1.30, 0, hl, k.trim, .10, k.sash); a_ = arch_pts(-.52, .52, 1.26, .34, 8); loft(b, [[(p_[0], -.10, p_[1]) for p_ in a_], [(p_[0], .95, p_[1]) for p_ in a_]], k.lead, True); b.face([(p_[0], -.10, p_[1]) for p_ in [(-.52, 1.18)] + [(.52, 1.18)] + a_[::-1]], k.trim)
    with facet(b, (0, D), (0, 0)):
        for x in (1.6, 3.6):
            with b.at(x=x, y=.16, z=mz): b.box(-.44, .44, 0, .85, 0, 1.30, k.trim, 'bf'); hl = [sash_window(b, -.30, .22, .60, 1.12, 0, k, .10, .30, .07, 'none')]; b.wall(-.44, .44, 0, 1.30, 0, hl, k.trim, .10, k.sash); a_ = arch_pts(-.52, .52, 1.26, .34, 8); loft(b, [[(p_[0], -.10, p_[1]) for p_ in a_], [(p_[0], .95, p_[1]) for p_ in a_]], k.lead, True); b.face([(p_[0], -.10, p_[1]) for p_ in [(-.52, 1.18)] + [(.52, 1.18)] + a_[::-1]], k.trim)
    b.lathe([(R_ + .02, 0), (R_ + .02, .55), (R_ + .10, .60), (R_ + .12, .70), (R_ - .02, .74)], k.wall, 16, Cx, Cx, mz - .02); b.lathe([(R_ + .04, 0), (R_ + .02, .25), (R_ - .10, .62), (R_ * .80, 1.05), (R_ * .56, 1.42), (R_ * .30, 1.66), (.24, 1.78), (.20, 1.90), (.26, 2.0), (.22, 2.12), (.08, 2.30), (.05, 2.62), (.11, 2.72), (.05, 2.84), (.012, 2.95), (.008, 3.45), (0, 3.46)], ld, 16, Cx, Cx, mz + .70)
    for a in np.linspace(a0 + .3, a1 - .3, 5):
        with b.at(x=Cx + (R_ + .02) * math.cos(a), y=Cx + (R_ + .02) * math.sin(a), z=mz + .30, rot=math.degrees(a) + 90, rx=90): b.lathe([(.19, 0), (.19, .04), (.14, .05), (.13, .01), (0, .01)], k.trim, 10)
    hanging(b, 8.72, 0, g + 2.4, 'pasta', k, .85, .85)
    [BB.chim(b, x, y, mz + 1.5, k, .6, 1.25) for x, y in ((7.9, 3.2), (4.2, 4.6))]; pipe(b, w - .12, 0, h - .1, .1, k, .045); H.cables(b, 5.4, w, 0, g - .50, k, 2, 5); gull(b, 6.0, .75, mz + 1.72, k, 170); b.extras = dict(kind='house', wall=w, door=c / 2, floors=4, shop=[c + .5, c + 5.06], corner='left'); return b


# ==================================================================================================== walls
def raised(m, dz, name=None):
    """Material for things below the street: dirt and damp are counted from dz metres further down."""
    d = np.array((0, 0, dz), np.float32); return as_(m, name or m.name + '_low', f=lambda q: m.f(Q(q.P + d, q.N, q.NG, q.uv, q.rnd, q.ao, q.edge, q.up)))


def stained(m, spots, name, moss='#4c5a34'):
    """Dark, partly green stains that run down a wall below pipes and cracks. spots: (x, z, width, length)."""
    M_ = C(moss)

    def f(q):
        r = dict(m.f(q)); n = q.fbm((5, 5, .8), 4, .6, 31); fi = q.fbm(14, 3, .6, 32); a = np.zeros(q.n, np.float32)
        for x, z, w, l in spots: d = np.clip((z - q.z) / l, 0, 1.4); a = np.maximum(a, step(np.abs(q.x - x) / (w * (.35 + .75 * np.sqrt(d + .02))) + (n - .5) * 1.3, 1.0, .35) * (q.z < z) * step(d, 1.25, .35))
        c = r['c']; c = mix(c, c * np.array((.42, .40, .36), np.float32), a * .75); c = mix(c, sc(M_, .5 + fi), a * step(n + fi * .5, .72, .95) * .7); r['c'] = c; r['paint'] = np.asarray(r.get('paint', 0.0), np.float32) * (1 - a * .5); return r
    return as_(m, name, f=f)


def ring(b, x0, x1, z, rise, y, m, t=.22, o=.04, n=10, foot_=None, depth=None):
    """Flat stone ring around an arch; foot_: z of the ground for the jambs."""
    A_, C_ = arch_pts(x0, x1, z, rise, n), arch_pts(x0 - t, x1 + t, z, rise + t, n); loft(b, [[(p[0], y - o, p[1]) for p in A_], [(p[0], y - o, p[1]) for p in C_], [(p[0], y + .01, p[1]) for p in C_]], m); loft(b, [[(p[0], y + .02, p[1]) for p in A_], [(p[0], y - o, p[1]) for p in A_]], m)
    if foot_ is not None: [b.box(u, u + t, y - o, y + .02, foot_, z, m, 'bu') for u in (x0 - t, x1)]


def tile_cap(b, x0, x1, z, t, k, over=.16, slope=24, left_=True, right_=True, y0=0.0):
    """Little tiled roof on top of a garden wall."""
    s_ = math.tan(math.radians(slope)); ym = y0 + t / 2; h = (t / 2 + over) * s_; xa, xb = x0 - .06, x1 + .06; b.quad((xa, y0 - over, z), (xb, y0 - over, z), (xb, ym, z + h), (xa, ym, z + h), k.tiles); b.quad((xb, y0 + t + over, z), (xa, y0 + t + over, z), (xa, ym, z + h), (xb, ym, z + h), k.tiles); H.eave_tiles(b, xa, xb, y0 - over - .02, z - .015, k, slope=slope, length=.18); b.box(x0, x1, y0 - over + .07, y0 + t + over - .07, z - .075, z - .005, k.brick, 't'); b.tube([(xa, ym, z + h + .01), (xb, ym, z + h + .01)], .07, k.ridge, 7, caps=True)
    if left_: b.face([(xa + .03, y0 + t + over, z), (xa + .03, y0 - over, z), (xa + .03, ym, z + h)], k.plain)
    if right_: b.face([(xb - .03, y0 - over, z), (xb - .03, y0 + t + over, z), (xb - .03, ym, z + h)], k.plain)
    return z + h


def tulip(px=260):
    """Carved panel for the fountain: a vase with tulips and carnations in an arch (own drawing)."""
    s = Pen(.62, .92, px, '#d3cab8'); g, d = '#a89d88', '#8d826e'; s.line([(.31, .84), (.31, .20)], d, .014); s.line([(.31, .70), (.16, .52), (.13, .34)], d, .012); s.line([(.31, .70), (.46, .52), (.49, .34)], d, .012)
    for x, y, k in ((.31, .15, 1.0), (.13, .28, .8), (.49, .28, .8)): s.fill([(x, y - .10 * k), (x + .055 * k, y), (x + .045 * k, y + .075 * k), (x, y + .095 * k), (x - .045 * k, y + .075 * k), (x - .055 * k, y)], g, d, .008); s.line([(x, y - .08 * k), (x, y + .08 * k)], d, .007, False)
    for sg in (-1, 1): s.fill([(.31, .60), (.31 + sg * .10, .50), (.31 + sg * .16, .56), (.31 + sg * .10, .66)], g, d, .007); s.fill([(.31, .78), (.31 + sg * .13, .72), (.31 + sg * .20, .78), (.31 + sg * .12, .84)], g, d, .007); s.oval(.31 + sg * .20, .12, .035, .035, g, d, .008)
    s.fill([(.23, .80), (.39, .80), (.42, .87), (.36, .92), (.26, .92), (.20, .87)], g, d, .009); return s.out()


def birdhouse(b, x, y, z, m, dark, s=1.0):
    """Little stone palace for sparrows, as Ottoman masons put them on walls: two storeys of arched holes, eaves, brackets."""
    with b.at(x=x, y=y, z=z, scale=s):
        b.box(-.30, .30, -.17, 0, 0, .34, m, 'b'); b.box(-.35, .35, -.22, 0, .34, .38, m, 'b'); b.box(-.35, .35, -.21, 0, -.04, 0, m, 'b'); b.quad((-.38, -.25, .38), (.38, -.25, .38), (.30, 0, .52), (-.30, 0, .52), m); [b.face(q, m) for q in ([(-.38, 0, .38), (-.38, -.25, .38), (-.30, 0, .52)], [(.38, -.25, .38), (.38, 0, .38), (.30, 0, .52)])]; b.lathe([(.07, 0), (.075, .05), (.045, .10), (0, .125)], m, 8, 0, -.12, .44); [b.prism([(0, -.04), (0, -.20), (-.03, -.20), (-.16, -.07), (-.16, -.04)], u - .03, u + .03, m, 'x') for u in (-.22, .22)]
        for zz, n, w in ((.03, 4, .07), (.19, 3, .10)):
            for i in range(n): u = (i - (n - 1) / 2) * (.13 if n == 4 else .18); p = arch_pts(u - w / 2, u + w / 2, zz + .07, .035, 4); b.face([(u - w / 2, -.173, zz), (u + w / 2, -.173, zz)] + [(q[0], -.173, q[1]) for q in p[::-1]], dark)


def garden_wall_a(lit=0.0):
    """Rubble wall with a tiled coping, a small marble fountain, an arched garden gate under its own little roof; behind it a pomegranate."""
    b = B('garden_wall_a', 41); k = Kit(41, '#efe8da', '#d9d0bd', .55, '#3f6a63', lit=lit); w = 5.6; t = .46; zt = 2.32; base = -2.6; st = S.stone('gw_st', 'smooth', ('#b9ae98', '#d3cab6'), seed=4, dirt=.6, moss=.15); rub = as_(k.rubble, 'gw_rub'); x0, x1 = 3.42, 4.62; zg = 3.02
    b.wall(0, w, base, zt, 0, [(x0, x1, .13, 2.28, .42), (1.18, 2.02, .72, 1.86, .36)], rub, .26, st); b.wall(3.02, 5.02, zt, zg, -.03, [], rub); b.box(3.02, 5.02, -.03, t + .03, zt, zg, rub, 'fbu')
    with left(b, t): b.wall(0, t, base, zt, 0, [], rub)
    with b.at(x=w, rot=90): b.wall(0, t, base, zt, 0, [], rub)
    tile_cap(b, 0, 3.00, zt, t, k); tile_cap(b, 5.04, w, zt, t, k); tile_cap(b, 3.02, 5.02, zg, t + .06, k, .22, 28, y0=-.03)
    # gate: stone ring, planks with iron studs
    ring(b, x0, x1, 1.86, .42, 0, st, .20, .05, foot_=.13); console(b, 4.02, -.04, 2.52, .10, .30, st, .15); pl = paint('gw_gate', '#3f6a63', 'v', .55, 3, '#7a6955', board=.15); e = .16; [b.box(u, v, e, e + .05, .13, 1.86, pl, 'b') for u, v in ((x0, 4.015), (4.025, x1))]; b.face([(p[0], e, p[1]) for p in arch_pts(x0, x1, 1.86, .42)][::-1], pl); [b.box(u, v, e - .015, e, z, z + .09, k.rust, 'b') for u, v in ((x0, 4.0), (4.04, x1)) for z in (.42, 1.50)]
    for u in (3.52, 3.70, 3.88, 4.16, 4.34, 4.52):
        for z in (.465, 1.545): b.blob(u, e - .018, z, .018, .014, .018, k.iron, 1, 0, 5, 3)
    for u in (3.95, 4.09): b.tube([(u + .045 * math.cos(a), e - .035, 1.02 + .055 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]], .008, k.iron, 4, closed=True)
    b.box(3.26, 4.78, -.50, .28, base, .13, k.stone, 'bu'); b.bevbox(3.22, 4.82, -.54, .26, .09, .135, st, .015, 'b'); H.wall_lamp(b, 3.08, -.03, 2.24, k); plate_no(b, 4.92 - .06, 1.80, 12, k, w=.2, h=.14)
    # fountain: marble slab with an arched niche, brass tap, trough
    b.wall(.92, 2.28, .13, 2.06, -.09, [(1.18, 2.02, .72, 1.86, .36)], st, .10, st); [b.quad(*q, st) for q in (((.92, 0, .13), (.92, -.09, .13), (.92, -.09, 2.06), (.92, 0, 2.06)), ((2.28, -.09, .13), (2.28, 0, .13), (2.28, 0, 2.06), (2.28, -.09, 2.06)))]; b.cornice(.92, 2.28, -.09, 2.02, [(0, 0), (.03, .02), (.04, .07), (.08, .10), (.08, .15), (0, .17)], st); cv = wide(on(st, 'gw_tulip', art(tulip()), lambda P: ((P[:, 0] - 1.29) / .62, (P[:, 2] - .80) / .92), .1, .9, 1.5), 1.6); b.quad((1.18, .22, .72), (2.02, .22, .72), (2.02, .22, 1.86), (1.18, .22, 1.86), cv); b.tube([(1.60, .22, 1.02), (1.60, .08, 1.02), (1.60, .05, .96)], .020, k.brass, 6); b.tube([(1.55, .12, 1.07), (1.65, .12, 1.07)], .010, k.brass, 5)
    wat = S.flat('gw_water', '#3d5a5c', .06, spec=1.5, dirt=0); b.bevbox(1.02, 2.18, -.52, -.42, .13, .60, st, .02, 'b'); b.bevbox(1.02, 1.12, -.42, -.09, .13, .60, st, .02, 'bf'); b.bevbox(2.08, 2.18, -.42, -.09, .13, .60, st, .02, 'bf'); b.quad((1.12, -.42, .52), (2.08, -.42, .52), (2.08, .0, .52), (1.12, .0, .52), wat); b.quad((1.12, -.09, .50), (2.08, -.09, .50), (2.08, -.09, .72), (1.12, -.09, .72), st); b.tube([(1.60, .05, .95), (1.60, .03, .52)], .006, k.glass, 4); b.box(.90, 2.30, -.64, 0, base, .05, k.stone, 'bu'); b.bevbox(.86, 2.34, -.68, 0, .04, .13, st, .015, 'b')
    # plants and cats
    iv, ib = S.leaf('ivy_l', '#3f6a34', '#7d9f4c', 5), hedge('ivy_b', '#33582a', '#6a8f3a', 8, .10); creeper(b, [(.32, .05, .45), (.36, .9, .8), (.30, 1.8, 1.0), (.55, 2.35, .8)], k, iv, ib, .34, 34, .12, stem=.045); lf, fb = S.leaf('pom_l', '#4f7d30', '#8fae48', 6), hedge('pom_b', '#3d6a28', '#86a840', 9, .10); b.tube([(5.0, 1.3, 0), (5.1, 1.25, 1.7), (4.7, 1.2, 2.9)], [.09, .075, .05], k.bark, 6); bush(b, 4.35, 1.25, 3.85, 1.35, .85, .75, k, lf, fb, 170, .13, 3, lump=6, seg=(10, 6)); pg = S.flat('pom', '#c23a35', .4); [b.blob(4.35 + 1.15 * math.cos(a) * r_, .50 + .1 * r_, 3.75 + .62 * math.sin(a) * r_, .055, .055, .058, pg, 1, .05, 6, 4) for a, r_ in ((.3, .8), (1.2, .6), (2.2, .9), (3.2, .7), (3.9, .95), (4.8, .5), (5.5, .85))]
    cat(b, 2.55, .23, zt + .16, fur('fur_o'), -62, 'sit', 1.15); pot(b, 3.36, -.38, .135, k, s=1.0, flower=0); gm = S.leaf('grass', '#7d8f45', '#b9b56a', 7); grass(b, .1, .85, .02, 0, gm, 12, .22); grass(b, 2.4, 3.15, .02, 0, gm, 12, .20); grass(b, 4.9, 5.55, .02, 0, gm, 9, .22); [fern(b, x, 0, z, k, S.leaf('fern', '#4f7a3a', '#8fae52', 3), 6, .26) for x, z in ((2.62, 1.62), (5.30, 1.05))]
    b.extras = dict(kind='wall', wall=w, door=.3, gate=4.02); return b


def garden_wall_b(lit=0.0):
    """Plastered garden wall that the game may paint, with stone posts and a wrought-iron gate one can look through; bougainvillea falls
    over it; the ledge belongs to the cats."""
    b = B('garden_wall_b', 42); k = Kit(42, '#f0eadd', '#e6ddcb', .85, '#3b4a52', lit=lit, under='rubble', peel=1.1); w = 4.8; t = .40; zt = 2.20; base = -2.6; st = S.stone('gb_st', 'smooth', ('#b4a992', '#cfc5b1'), seed=6, dirt=.6, moss=.2); x0, x1 = 2.62, 3.86; pw = .40
    im = Pen(1.5, .62, 170); im.line([(.10, .44), (.75, .40), (1.32, .42)], '#23628a', .055); im.line([(1.12, .28), (1.36, .42), (1.13, .56)], '#23628a', .055, False); im = im.out(); write(im, 'DENİZE', (.66 * 170, .20 * 170), 52, '#23628a'); wl = on(k.wall, 'gb_wall', art(im), lambda P: ((P[:, 0] - .55) / 1.5, (P[:, 2] - .78) / .62), .3, .9, 1.5, 4)
    b.wall(0, x0 - pw, base, zt, 0, [], wl); b.wall(x1 + pw, w, base, zt, 0, [], wl); b.box(x0 - .12, x1 + .12, -.42, .02, base, .10, k.stone, 'bu'); b.bevbox(x0 - .16, x1 + .16, -.46, .16, .08, .13, st, .015, 'b')
    with left(b, t): b.wall(0, t, base, zt, 0, [], k.wall)
    with b.at(x=w, rot=90): b.wall(0, t, base, zt, 0, [], k.wall)
    b.box(-.03, .36, -.045, t + .045, base, zt + .16, st, 'u'); b.bevbox(-.08, .41, -.10, t + .10, zt + .16, zt + .25, st, .02, ''); b.box(-.04, .37, -.055, t + .055, .10, .34, st, '')      # end post
    for a, c in ((-.03, x0 - pw), (x1 + pw, w + .03)): b.bevbox(a, c, -.07, t + .07, zt, zt + .09, st, .02, ''); b.box(a, c, -.035, 0, base, .34, k.stone, 'b')
    for x in (x0 - pw, x1):                                                    # gate posts with balls
        b.bevbox(x, x + pw, -.06, t + .06, base, 2.52, st, .02, 'bu'); b.cornice(x, x + pw, -.06, 2.52, [(0, 0), (.03, .02), (.07, .07), (.07, .13), (0, .15)], st); b.box(x, x + pw, -.06, t + .06, 2.60, 2.67, st, 'bu'); b.lathe([(.11, 0), (.06, .04), (.07, .08), (.155, .17), (.165, .25), (.12, .34), (0, .40)], st, 12, x + pw / 2, t / 2, 2.67); b.box(x + .06, x + pw - .06, -.075, -.06, .5, 2.2, st, 'b')
    # wrought-iron gate, one leaf ajar
    L = (x1 - x0) / 2
    for hx, r_ in ((x0 + .02, 14), (x1 - .02, 180)):
        with b.at(x=hx, y=.16, rot=r_):
            f = -1 if r_ > 90 else 1; top = lambda u: 1.98 + .22 * math.sin(math.pi / 2 * u / L); b.tube([(0, 0, .18), (L - .02, 0, .18), (L - .02, 0, top(L)), (L * .5, 0, top(L * .5)), (0, 0, top(0)), (0, 0, .18)], .017, k.iron, 5); b.tube([(0, 0, .95), (L - .02, 0, .95)], .012, k.iron, 4); b.tube([(0, 0, .30), (L - .02, 0, .30)], .010, k.iron, 4)
            for i in range(1, 5): u = L * i / 5; b.tube([(u, 0, .18), (u, 0, top(u) + (.10 if i % 2 else .06))], .009, k.iron, 4); b.blob(u, 0, top(u) + .12, .016, .016, .034, k.iron, 1, 0, 5, 3)
            for zc, q in ((1.45, .13), (.62, .12)):
                for sg in (-1, 1): b.tube([(L / 2 + sg * (.015 + q * .5 * (1 - math.cos(a)) * (1 - a / 9)), -.012 * f, zc - q + q * a / 2.6 + .02 * math.sin(a)) for a in np.linspace(0, 5.6, 9)], .008, k.iron, 4)
    # the garden behind it: steps between hedges
    for i in range(4): b.bevbox(x0 - .1, x1 + .1, .42 + i * .34, .42 + (i + 1) * .34 + .02, -.2 if i == 0 else .13 * i, .13 * (i + 1), k.step, .012, 'bu')
    lf, fb = S.leaf('gb_l', '#4f7d30', '#8fae48', 6), hedge('gb_b', '#3d6a28', '#86a840', 9, .10); [bush(b, x, y, z, rx, .55, rz, k, lf, fb, n, .12, i, lump=3) for i, (x, y, z, rx, rz, n) in enumerate(((2.35, 1.35, 1.0, .55, .95, 34), (4.10, 1.35, 1.0, .55, .95, 34), (3.2, 2.35, 1.35, 1.35, 1.25, 90)))]; pot(b, 2.84, 1.02, .39, k, s=1.0, flower=0); pot(b, 3.66, 1.36, .52, k, s=1.0, flower=2)
    # bougainvillea over the wall on the left, ivy at the right end
    bl, bb = S.leaf('bou_l', '#c02f78', '#ec6aa8', 4), hedge('bou_b', '#4a6f30', '#83a045', 5, .085, ('#d43f86', '#e86aa4', '#b52c6c'), .72, dead=0); b.tube([(.30, -.04, 0), (.26, -.05, 1.2), (.45, .02, 2.25)], .035, k.bark, 5); creeper(b, [(.10, 2.62, .9), (.70, 2.72, 1.25), (1.25, 2.62, 1.0), (1.62, 2.44, .45)], k, k.leafs[0], bb, .36, 70, .10, .06, thick=.30, flower=bl, share=.70); creeper(b, [(.30, 2.4, 1.0), (.22, 1.75, .75), (.30, 1.25, .40)], k, k.leafs[0], bb, .34, 60, .10, -.02, thick=.16, flower=bl, share=.70); creeper(b, [(1.12, 2.4, .8), (1.18, 1.95, .45)], k, k.leafs[0], bb, .30, 70, .10, -.02, thick=.14, flower=bl, share=.70); creeper(b, [(4.62, .1, .5), (4.66, 1.1, .8), (4.60, 2.1, .9), (4.45, 2.35, .7)], k, S.leaf('ivy_l', '#3f6a34', '#7d9f4c', 5), hedge('ivy_b', '#33582a', '#6a8f3a', 8, .10), .30, 34, .12, stem=.035)
    cat(b, 1.92, .10, zt + .09, fur('fur_b', '#3a3633', '#262321'), -40, 'loaf', 1.15); cat(b, 3.72, -.26, .13, fur('fur_o'), -120, 'sit', 1.15); mb = S.flat('mailbox', '#c8a02e', .4); b.bevbox(2.27, 2.55, -.17, -.06, 1.12, 1.46, mb, .015, 'b'); b.box(2.31, 2.51, -.175, -.17, 1.36, 1.38, k.dark, 'b'); plate_no(b, 3.94, 1.72, 8, k, -.075, .24, .16); H.wall_lamp(b, 2.42, -.06, 2.18, k); grass(b, .1, 2.2, .02, 0, S.leaf('grass', '#7d8f45', '#b9b56a', 7), 18, .2)
    b.extras = dict(kind='wall', wall=w, door=.3, gate=3.24); return b


def stair_wall(lit=0.0):
    """Side wall for a flight of stairs that goes down to the right: 6 m long, 2.4 m lower at the right end (slope 0.4, i.e. steps of
    16 on 40 cm). The top landing of the stairs is z = 0 at x = 0; it stands behind the stairs."""
    b = B('stair_wall', 43); k = Kit(43, '#efe9dc', '#e6ddcb', .80, '#3b4a52', lit=lit, peel=1.1); R_ = 6.0; s_ = .4; t = .36; up = .82; st = S.stone('sw_st', 'smooth', ('#b4a992', '#cfc5b1'), seed=8, dirt=.6, moss=.2); zl = lambda x: -s_ * x; pil = .42; base = -4.2; wl = raised(k.wall, 2.0)
    def slab(x0, x1, z0, z1, y0, y1, m, sides=''):                               # sloping piece between two parallel lines above the stairs
        q = lambda x, z, y: (x, y, zl(x) + z); b.quad(q(x0, z0, y0), q(x1, z0, y0), q(x1, z1, y0), q(x0, z1, y0), m)
        if 't' in sides: b.quad(q(x0, z1, y0), q(x1, z1, y0), q(x1, z1, y1), q(x0, z1, y1), m)
        if 'u' in sides: b.quad(q(x0, z0, y1), q(x1, z0, y1), q(x1, z0, y0), q(x0, z0, y0), m)
    a, c = pil, R_ - pil; b.face([(a, 0, base), (c, 0, base), (c, 0, zl(c) + up), (a, 0, zl(a) + up)], wl); slab(a, c, up, up + .09, -.05, t + .05, st, 'tu'); slab(a, c, up - .20, up - .14, -.025, 0, st, 'tu')
    n = 5; pw = (c - a) / n                                                    # sunk panels with a tile each
    im = Pen(1.0, 1.0, 120, '#e9e2d0'); [im.fill([(.5 + .44 * math.cos(q), .5 + .44 * math.sin(q)), (.5 + .20 * math.cos(q + .39), .5 + .20 * math.sin(q + .39)), (.5, .5), (.5 + .20 * math.cos(q - .39), .5 + .20 * math.sin(q - .39))], '#2f6f8a' if i % 2 else '#1f4f7a', '#e9e2d0', .012) for i, q in enumerate(np.linspace(0, 2 * math.pi, 9)[:-1])]; im.oval(.5, .5, .09, .09, '#c2503a'); [im.fill([(u, v), (u + d1 * .22, v), (u, v + d2 * .22)], '#3f8a86', curve=False) for u, v, d1, d2 in ((0, 0, 1, 1), (1, 0, -1, 1), (0, 1, 1, -1), (1, 1, -1, -1))]; til = wide(S.printed('sw_tile', art(im.out()), .25, .25), 1.6)
    for i in range(n):
        x = a + pw * (i + .5); z = zl(x) + .28; b.box(x - .19, x + .19, -.02, 0, z - .19, z + .19, st, 'b'); b.quad((x - .16, -.023, z - .16), (x + .16, -.023, z - .16), (x + .16, -.023, z + .16), (x - .16, -.023, z + .16), til)
    for x, zz in ((0, zl(0)), (R_ - pil, zl(R_))):                             # end posts, the lower one carries a lamp
        h = up + .36; b.bevbox(x, x + pil, -.06, t + .06, base, zz + h, st, .02, 'bu'); b.cornice(x, x + pil, -.06, zz + h, [(0, 0), (.03, .02), (.07, .07), (.07, .13), (0, .15)], st); b.box(x, x + pil, -.06, t + .06, zz + h + .08, zz + h + .15, st, 'bu'); H.panel(b, x + .06, x + pil - .06, zz + .1, zz + h - .1, -.06, st, .02, .014)
    b.lathe([(.12, 0), (.06, .04), (.075, .08), (.16, .18), (.17, .26), (.12, .35), (0, .41)], st, 12, pil / 2, t / 2, up + .36 + .15); zz = zl(R_) + up + .51; x = R_ - pil / 2; b.lathe([(.09, 0), (.05, .06), (.035, .12), (.03, .95), (.055, 1.0), (.03, 1.04)], k.iron, 8, x, t / 2, zz); b.lathe([(.05, 1.04), (.11, 1.10), (.15, 1.42), (.03, 1.50)], S.flat('lampg', '#efe4c4', .2, spec=.8, emit=.35 + 4 * lit), 6, x, t / 2, zz); b.lathe([(.17, 1.41), (.18, 1.44), (.06, 1.56), (.02, 1.62), (0, 1.66)], k.iron, 6, x, t / 2, zz); b.light(x, t / 2, zz + 1.25, '#ffcf96', .2 + 3 * lit, .08)
    y = t / 2; P = [(a + .02, y, zl(a) + up + .60), (c - .02, y, zl(c) + up + .60)]; b.tube([(0 + pil / 2, y, zl(a) + up + .60), *P, (R_ - pil / 2, y, zl(c) + up + .60)], .024, k.iron, 6); [b.tube([(x, y, zl(x) + up + .08), (x, y, zl(x) + up + .60)], .014, k.iron, 4) for x in np.linspace(a + .35, c - .35, 6)]
    for x in np.linspace(a + .35, c - .35, 6)[:-1]: x += (c - a - .7) / 10; b.tube([(x + .13 * math.cos(u), y, zl(x) + up + .34 + .13 * math.sin(u)) for u in np.linspace(0, 2 * math.pi, 11)[:-1]], .009, k.iron, 4, closed=True)
    iv, ib = S.leaf('ivy_l', '#3f6a34', '#7d9f4c', 5), hedge('ivy_b', '#33582a', '#6a8f3a', 8, .10); creeper(b, [(4.9, zl(4.9) + .1, .5), (4.7, zl(4.7) + .55, .9), (4.35, zl(4.35) + .85, .8), (3.9, zl(3.9) + .95, .5)], k, iv, ib, .26, 40, .11, stem=.03); cat(b, 1.55, t / 2, zl(1.55) + up + .10, fur('fur_w', '#e9e4da', '#b9a892'), -55, 'sit', 1.1); b.extras = dict(kind='wall', run=R_, drop=R_ * s_, slope=s_); return b


def _pier(b, x0, x1, z1, m, st, o=.16, foot_=.30):
    """Pilaster at the left end: hides the joint with the neighbour."""
    b.box(x0, x1, -o, 0, z1 + .55, -.22, m, 'btu'); b.quad((x0, -o - foot_, z1), (x1, -o - foot_, z1), (x1, -o, z1 + .75), (x0, -o, z1 + .75), m); [b.face([(x, -o - foot_ if i else 0, z1), (x, 0 if i else -o - foot_, z1), (x, 0 if i else -o, z1 + .75), (x, -o if i else 0, z1 + .75)], m) for x, i in ((x0, 0), (x1, 1))]


def coping(b, w, m, h=.22, o=.05):
    """Row of big stones along the upper edge; their top is the edge of the street (z = 0)."""
    x = 0.0; r = b.r
    while x < w - .01:
        n = min(w - x, .75 + .45 * r.random()); n = w - x if w - x - n < .5 else n; b.bevbox(x + .004, x + n - .004, -o - .02 * r.random(), .30, -h, 0, m, .022, 'b'); x += n


def drain(b, x, z, k, r=.085, l=.24):
    """Clay pipe that sticks out of the wall, with a dark mouth."""
    with b.at(x=x, y=0, z=z, rx=98): b.lathe([(r, 0), (r, l - .05), (r * 1.22, l - .05), (r * 1.22, l), (r * .82, l), (r * .80, l - .16)], k.terra, 10); b.lathe([(r * .82, l - .14), (0, l - .14)], k.dark, 10)


def tie(b, x, z, m, s=.30, rot=0):
    """Iron tie plate (a cross with a big nut) that holds an old wall together."""
    with b.at(x=x, y=-.012, z=z, ry=45 + rot):
        for a in (0, 90):
            with b.at(ry=a): b.prism([(-.030, -s), (.030, -s), (.052, -s * .3), (.052, s * .3), (.030, s), (-.030, s), (-.052, s * .3), (-.052, -s * .3)], -.030 - a * .0001, .0, m, 'y', caps='near')
        with b.at(rx=90): b.lathe([(.075, .02), (.072, .05), (.045, .062), (.040, .095), (0, .10)], m, 8)


def _low_kit(seed, H_):
    """Materials of the retaining walls."""
    k = Kit(seed, '#efe8da', '#d9d0bd', .6, '#3f5a48'); st = raised(S.stone(f'rw{seed}_st', 'smooth', ('#a89d88', '#c4baa5'), seed=seed, dirt=.7, moss=.25), H_); return k, st, S.leaf('fern', '#4f7a3a', '#8fae52', 3), S.leaf('ivy_l', '#3f6a34', '#7d9f4c', 5), hedge('ivy_b', '#33582a', '#6a8f3a', 8, .10), S.leaf('cap_l', '#6f8f4a', '#a9bf72', 8)


def retaining_a(lit=0.0):
    """Retaining wall 3 m high: rubble, barred cellar opening under a brick arch, clay pipe, ferns."""
    b = B('retaining_a', 44); H_ = 3.0; k, st, fr, iv, ib, cl = _low_kit(44, H_); w = 6.0; m = stained(raised(S.stone('ra_rub', 'rubble', ('#a99c86', '#8f8471', '#bfb199', '#8a7a68'), size=.34, seed=11, moss=.45, dirt=.6), H_ - .2), [(2.05, -1.0, .16, 1.9), (5.55, -.25, .22, 1.3)], 'ra_wall'); xa, xb = 3.35, 4.65
    b.wall(0, w, -H_, -.22, 0, [(xa, xb, -2.35, -1.05, .45)], m, .34, m); b.quad((xa, .34, -2.35), (xb, .34, -2.35), (xb, .34, -1.05), (xa, .34, -1.05), k.dark); brick_arch(b, xa, xb, -1.50, .45, 0, k.brick, .24, 13, .035, .5); [b.tube([(x, .10, -2.35), (x, .10, -1.10)], .014, k.rust, 4) for x in np.linspace(xa + .1, xb - .1, 8)]; [b.box(xa, xb, .085, .115, z, z + .035, k.rust, 'b') for z in (-2.05, -1.55)]; b.bevbox(xa - .1, xb + .1, -.08, .1, -2.45, -2.35, st, .015, 'b')
    coping(b, w, st); _pier(b, 0, .55, -H_, m, st); drain(b, 2.05, -.98, k); [fern(b, x, 0, z, k, fr, 8, L) for x, z, L in ((2.45, -.98, .34), (1.55, -1.35, .30), (4.85, -1.05, .32), (3.10, -2.10, .30), (5.35, -1.9, .26))]; creeper(b, [(5.15, -.10, .9), (5.25, -.55, .8), (5.15, -1.0, .5)], k, iv, ib, .34, 60, .11, thick=.12); creeper(b, [(.95, -.12, .7), (1.05, -.5, .5)], k, iv, ib, .28, 60, .11, thick=.10); grass(b, .6, 3.2, .0, -H_, S.leaf('grass', '#7d8f45', '#b9b56a', 7), 16, .24); b.extras = dict(kind='wall', wall=w); return b


def retaining_b(lit=0.0):
    """Retaining wall 4.5 m high: cut stone in courses, a buttress, a walled-up door and an iron door under blind arches."""
    b = B('retaining_b', 45); H_ = 4.5; k, st, fr, iv, ib, cl = _low_kit(45, H_); w = 6.0; m = stained(raised(S.stone('rb_ash', 'ashlar', ('#b0a48e', '#988c77', '#c3b8a2', '#a0937e'), size=.62, course=.31, seed=12, moss=.25, dirt=.6), H_ - .2), [(1.55, -.3, .30, 1.8), (5.4, -1.2, .2, 2.4)], 'rb_wall')
    A_ = (.95, 2.35, -4.5, -1.75, .62); C_ = (4.15, 5.45, -4.5, -1.95, .58); b.wall(0, w, -H_, -.22, 0, [A_, C_], m, .30, m); ring(b, A_[0], A_[1], A_[3] - A_[4], A_[4], 0, st, .24, .035); ring(b, C_[0], C_[1], C_[3] - C_[4], C_[4], 0, st, .24, .035)
    fl = raised(oldbrick('rb_fill', '#a86f56', '#80543f', '#b3a792', .23, .075, 5, lime=.6), H_); b.quad((A_[0], .20, A_[2]), (A_[1], .20, A_[2]), (A_[1], .20, A_[3]), (A_[0], .20, A_[3]), fl); b.box(A_[0], A_[1], .10, .20, -2.62, -2.46, S.wood('rb_lint', '#5b4634', 'u', 0, .9, 3), 'b'); b.quad((1.32, .19, -4.5), (2.02, .19, -4.5), (2.02, .19, -2.62), (1.32, .19, -2.62), raised(oldbrick('rb_fill2', '#b98a72', '#9a6b56', '#c2b7a4', .20, .10, 9, lime=.3), H_))
    d = plate('rb_door', '#4f6a62', .62, 5); b.quad((C_[0], .29, C_[2]), (C_[1], .29, C_[2]), (C_[1], .29, C_[3]), (C_[0], .29, C_[3]), k.dark); [b.box(u, v, .16, .20, -4.45, -2.55, d, 'b') for u, v in ((4.15, 4.795), (4.805, 5.45))]; [H.panel(b, u + .06, u + .585, z0, z1, .16, d) for u in (4.15, 4.805) for z0, z1 in ((-4.35, -3.55), (-3.45, -2.65))]; [b.tube([(x, .16, -2.52), (x, .16, -1.95 - .02 - .58 * (1 - math.sqrt(max(0, 1 - ((x - 4.8) / .65) ** 2))))], .012, k.rust, 4) for x in np.linspace(4.30, 5.30, 6)]; b.box(C_[0], C_[1], .13, .20, -2.56, -2.50, d, 'b'); b.tube([(4.88, .13, -3.42), (4.88, .11, -3.52), (4.88, .13, -3.62)], .012, k.brass, 4)
    b.prism([(-.62, -H_), (0, -H_), (0, -.62), (-.06, -.62), (-.20, -.80)], 2.85, 3.65, m, 'x'); b.bevbox(2.80, 3.70, -.26, 0, -.74, -.60, st, .02, 'b'); mould(b, [(0, .02), (0, 0), (w, 0), (w, .02)], -1.02, [(0, 0), (.05, .02), (.06, .08), (0, .13)], st, caps=False); coping(b, w, st); _pier(b, 0, .55, -H_, m, st)
    [tie(b, x, z, k.rust, .26, r_) for x, z, r_ in ((2.60, -.72, 12), (3.95, -.72, -8))]; b.bevbox(2.42, 2.74, -.14, 0, -3.35, -2.85, k.grey, .015, 'b'); b.tube([(2.58, -.05, -2.85), (2.58, -.05, -1.1), (2.58, -.05, -.25)], .018, k.dark, 5); H.cables(b, 0, w, 0, -1.22, k, 2, 3)
    for x, z, n in ((3.62, -1.55, 1), (.78, -1.3, 2)): bush(b, x, -.10, z, .34, .24, .26, k, cl, ib, 46, .09, n, flower=k.flowers[3], share=.12, lump=3)
    creeper(b, [(5.70, -.12, .8), (5.72, -.7, 1.0), (5.66, -1.5, .7), (5.74, -2.2, .4)], k, iv, ib, .30, 50, .11, thick=.12); [fern(b, x, 0, z, k, fr, 7, L) for x, z, L in ((2.40, -2.05, .30), (4.02, -2.9, .28))]; drain(b, 1.62, -.62, k, .07, .20); b.extras = dict(kind='wall', wall=w); return b


def retaining_c(lit=0.0):
    """Retaining wall 6 m high: rubble with brick courses, a wide relieving arch with a barred window, birdhouse, ivy, tie plates."""
    b = B('retaining_c', 46); H_ = 6.0; k, st, fr, iv, ib, cl = _low_kit(46, H_); w = 6.0; rub = raised(S.stone('rc_rub', 'rubble', ('#a99c86', '#8f8471', '#bfb199', '#7f7260'), size=.32, seed=13, moss=.35, dirt=.6), H_ - .2); br = raised(oldbrick('rc_br', '#a5694f', '#7e4f3f', '#bdaf9b', .24, .075, 4, lime=.35), H_); bands = (-1.45, -3.02, -4.62)

    def wall_(q):                                                              # courses of brick run through the rubble
        a, c = rub.f(q), br.f(q); m = np.zeros(q.n, bool); wob = (q.fbm(1.2, 3, .6, 5) - .5) * .05
        for z in bands: m |= np.abs(q.z + wob - z) < .15
        return dict(c=np.where(m[:, None], c['c'], a['c']), h=np.where(m, c['h'] + .004, a['h']), paint=0.0, rough=.92)
    m = stained(Mat('rc_mix', wall_, avg='#8f7f6b', rough=.92, spec=.2), [(1.25, -.4, .22, 3.2), (5.25, -2.4, .2, 2.0)], 'rc_wall'); A_ = (1.75, 4.45, -6.0, -2.15, 1.18); b.wall(0, w, -H_, -.22, 0, [A_], m, .42, br); brick_arch(b, A_[0], A_[1], A_[3] - A_[4], A_[4], 0, k.brick, .30, 21, .035, .5)
    b.wall(A_[0], A_[1], -H_, A_[3], .42, [(2.62, 3.58, -4.35, -3.05, .22)], raised(render('rc_ren', '#cdbfa6', .95, 5, 0, 'rubble', peel=1.3), H_), .22, st); b.quad((2.62, .60, -4.35), (3.58, .60, -4.35), (3.58, .60, -3.05), (2.62, .60, -3.05), k.glass, .3)
    with b.at(y=.42): stone_frame(b, 2.62, -4.35, .96, 1.08, 0, st, .14); [b.tube([(x, -.05, -4.33), (x, -.05, -3.10)], .013, k.rust, 4) for x in np.linspace(2.70, 3.50, 7)]; [b.box(2.60, 3.60, -.065, -.035, z, z + .03, k.rust, 'b') for z in (-4.05, -3.55)]
    coping(b, w, st); _pier(b, 0, .55, -H_, m, st, .18, .42); birdhouse(b, 1.18, 0, -2.45, S.stone('rc_bird', 'smooth', ('#c9bfaa', '#ddd4c2'), seed=3, dirt=.3), k.dark, 1.25); [tie(b, x, z, k.rust, .30, r_) for x, z, r_ in ((2.05, -.85, 10), (4.35, -.85, -14))]; pipe(b, 5.15, 0, -.30, -5.7, k, .055); drain(b, 3.12, -1.05, k, .08, .22)
    creeper(b, [(5.65, -.12, .9), (5.6, -.9, 1.2), (5.7, -1.9, 1.0), (5.6, -2.9, .8), (5.72, -3.8, .4)], k, iv, ib, .36, 46, .12, thick=.14); creeper(b, [(3.75, -.12, .6), (3.85, -.6, .5)], k, iv, ib, .30, 60, .11, thick=.10); [fern(b, x, 0, z, k, fr, 8, L) for x, z, L in ((3.45, -1.05, .30), (1.45, -3.3, .32), (4.78, -4.1, .32), (.85, -4.9, .30), (2.2, -1.75, .26))]; bush(b, 1.0, -.12, -1.55, .36, .24, .26, k, cl, ib, 50, .09, 4, flower=k.flowers[3], share=.12, lump=3); [grass(b, u, v, y_, -H_, S.leaf('grass', '#7d8f45', '#b9b56a', 7), n_, .26) for u, v, y_, n_ in ((.6, 1.7, 0, 7), (1.8, 4.4, .40, 12), (4.5, 5.9, 0, 9))]; b.extras = dict(kind='wall', wall=w); return b


# ==================================================================================================== baking
def weight(d):
    """More room in the picture for signs, goods, paintings and everything near the street, less for upper floors, the depth of the
    shops, crowns of trees, undersides, and walls that look to the right (rarely seen)."""
    T = d.V[d.tri]; c = T.mean(1); area = np.bincount(d.poly, d.area)[d.poly]; w = np.array([getattr(m, 'w', 1.0) for m in d.mats])[d.mat] * np.interp(c[:, 2], (3.6, 4.6, 7.0, 11.0), (1.25, 1.0, 0.9, 0.7)); x1 = d.V[:, 0].max()
    w = np.where((c[:, 2] < -0.9) & (np.abs(d.fn[:, 2]) < .5) & (d.V[:, 2].max() > 2), w * 0.45, w)
    w = np.where((d.fn[:, 0] < -0.8) & (c[:, 2] > -.8) & (c[:, 2] < 6.5), w * 1.18, w); w = np.where((d.fn[:, 0] > 0.8) & (area > 1.5), w * 0.55, w)        # the left side is what the upright phone shows, the right side hardly ever appears
    inside = (c[:, 1] > 0.6) & (c[:, 2] > -1) & (c[:, 2] < 3.6) & (c[:, 0] > 0.12) & (c[:, 0] < x1 - 0.5) & (area > 0.4); w = np.where(inside, w * 0.62, w); w = np.where((d.fn[:, 0] > 0.8) & (area > 1.5), w * 0.6, w); w = np.where((d.fn[:, 2] < -0.7) & (area > 0.3), w * 0.6, w); return w


def side_roof(name): return lambda lit=0.0: __import__('kit_side_roofs').make('balat')[name]()      # roofs of the lower quarter beside the street


def footed(f):
    """The house and its underside."""
    def g(lit=0.0):
        b = f(lit)
        if b.extras.get('kind') == 'house': BB.foot(b, 0, b.extras['wall'], 0, DEEP, BASE)
        return b
    return g


LOW = ('low_a', 'low_d', 'low_e', 'low_g')                                       # small houses of the lower quarter, seen from above: kit_balat_low.py
def low(name): return lambda lit=0.0: getattr(__import__('kit_balat_low'), name)()
EDGE = ('edge_rail', 'edge_box', 'edge_wall', 'edge_green')                    # what stands on the edge of the street above it: kit_balat_edge.py
def edge(name): return lambda lit=0.0: getattr(__import__('kit_balat_edge'), name)()


PROPS = {f.__name__: footed(f) for f in (house_a, house_b, house_c, house_d, house_e, house_f, house_g, cafe, antiques, barber, corner, garage, house_ruin, garden_wall_a, garden_wall_b, stair_wall, retaining_a, retaining_b, retaining_c)} | {n: side_roof(n) for n in ('side_roof_12', 'side_roof_9')} | {n: low(n) for n in LOW} | {n: edge(n) for n in EDGE}
SIZES = {'house_f': (1024, 1536), 'garage': (1024, 1536), 'house_ruin': (1024, 1536), **{n: (1024, 2048) for n in ('house_a', 'house_b', 'house_c', 'house_d', 'house_e', 'house_g', 'antiques', 'barber')}, 'cafe': (1024, 2048), 'corner': (2048, 2048), 'retaining_walls': (1024, 2048)}                                    # all others: 1024 x 1024
SETS = {'garden_walls': ('garden_wall_a', 'garden_wall_b', 'stair_wall'), 'retaining_walls': ('retaining_a', 'retaining_b', 'retaining_c'), 'side_roofs': ('side_roof_12', 'side_roof_9'), 'low_houses': LOW, 'edges': EDGE}     # models that share one picture


def main(props, look, out):
    a = argparse.ArgumentParser(); a.add_argument('names', nargs='*'); a.add_argument('--size', type=int); a.add_argument('--draft', action='store_true'); a.add_argument('--sheet'); a.add_argument('--tint', default='#ffffff'); a.add_argument('--cache'); a.add_argument('--pack', action='store_true'); a.add_argument('--out', default=os.path.join(ROOT, out)); q = a.parse_args(); look = Look(look); sets = {k: [n for n in v if n in props] for k, v in SETS.items()}; own = {n: k for k, v in sets.items() for n in v}; jobs = []; done = {}
    for n in q.names or props:
        j = own.get(n, n)
        if j not in jobs: jobs.append(j)
    order = [n for j in dict.fromkeys(own.get(n, n) for n in props) for n in sets.get(j, [j])]
    if q.pack:
        for n in order:
            f = os.path.join(q.cache, n + '.pkl')
            if os.path.exists(f): done[n] = pickle.load(open(f, 'rb'))
            else: print('missing:', n)
    else:
        for j in jobs:
            t = time.time(); names = sets.get(j, [j]); ms = [HP.built(props[n], n, sys.modules[__name__]) for n in names]; W, H_ = SIZES.get(j, (1024, 1024)) if not q.size else (q.size, q.size); W, H_ = (W // 2, H_ // 2) if q.draft else (W, H_); kw = dict(n_sun=6 if q.draft else 12, n_sky=8 if q.draft else 28, weight=weight, min_vis=0.013, rounded=True, low=1.0 if j.startswith('retaining') else 0.5); print(j, 'modelled', sum(len(m.tri) for m in ms), 'tris', round(time.time() - t, 1), 's', flush=True)
            for n, m in zip(names, __import__('kit_side_roofs').bake_pair('balat', look, q.draft) if j == 'side_roofs' else __import__('kit_balat_low').bake_set(look, q.draft) if j == 'low_houses' else __import__('kit_balat_edge').bake_set(look, q.draft) if j == 'edges' else HP.baked(bake_many, ms, look, W, H_, **kw) if len(ms) > 1 else [HP.baked(bake, ms[0], look, W, H_, **kw)]):
                done[n] = m
                m.mats = []; m.lights = []                                  # (the materials are functions and are not needed any more)
                if q.cache: os.makedirs(q.cache, exist_ok=True); pickle.dump(m, open(os.path.join(q.cache, n + '.pkl'), 'wb'))
                if q.sheet: show([m], os.path.join(q.sheet, n + '.png'), places=[(0, 0, 0, 0, False, lin(q.tint) ** (1 / 2.2))])
    if done and (q.pack or not q.cache): save_kit(q.out, list(done.values()), 82)


if __name__ == '__main__': main(PROPS, 'balat', 'assets/models/kit_balat.glb')
