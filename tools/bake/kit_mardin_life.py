"""Life of the Mardin kit: plants with folded leaves and blossom heads, oil tins, clay pots, jars, doves, rugs, vines, and everything that stands on the flat
roofs (they fill the right half of the picture all the way down: the lower quarter lies below the lane).

Used through kit_mardin_parts.py (which hands all names on). The two files use each other: `KP.…` is looked up only when something is built.
The rider passes the things on the terraces at 1 to 3 m: round outlines, real leaves, nothing flat that should have a thickness.
"""
import copy, math
import numpy as np
import kit_mardin_parts as KP
from noise import cells, courses, fbm, rand, step  # noqa: F401
from surf import C, Mat, mix, sc
from look import lin
import surf as S
import houses as H
import backs as BB

CAM = np.array([-0.80, -0.25, 0.52])                                   # from here one looks at small things: behind the rider, a little above
GOLD = 2.399963


def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-9)
def bump(d, w): return np.clip(1 - np.abs(d) / w, 0, 1)


# ==================================================================================================== leaves and blossoms
ROUND = ((0, 0.12), (0.62, 0.0), (1.0, 0.45), (0.62, 0.92), (0, 0.96))                       # right half of the outline (across, along), from the stalk to the tip
PALM = ((0, 0.10), (0.60, -0.06), (1.0, 0.30), (0.58, 0.46), (0.66, 0.78), (0, 1.0))          # five lobes: vine
LANCE = ((0, 0), (1.0, 0.42), (0, 1.0))
ROUND_ = ((0, 0.10), (0.92, 0.18), (0.86, 0.80), (0, 0.96)); PALM_ = ((0, 0.08), (1.0, 0.22), (0.62, 0.80), (0, 1.0))      # half as many triangles, for what stands on the houses


def leaf_at(b, c, t, n, L, W, m, shape=LANCE, fold=0.30, droop=0.18, rnd=None):
    """One leaf: middle at c, tip towards t, face towards n; its halves are folded along the rib, the tip hangs a little."""
    t = unit(t); n = unit(np.asarray(n, float) - t * (np.asarray(n, float) @ t)); u = np.cross(t, n); rnd = b.r.random() if rnd is None else rnd; c = np.asarray(c, float) - t * L * 0.5
    P = [c + u * x * W + t * y * L + n * (fold * x * W - droop * L * y * y) for x, y in shape]; Q = [c - u * x * W + t * y * L + n * (fold * x * W - droop * L * y * y) for x, y in shape]
    b.face(P, m, [(0.5 + 0.5 * x, y) for x, y in shape], rnd); b.face(Q[::-1], m, [(0.5 - 0.5 * x, y) for x, y in shape[::-1]], rnd)


def foil(name, a, b, kind='lance', seed=0, dead=0.05, zone=0.0, soft=0.35):
    """Leaf green: every leaf its own tone, ribs, a dark ring on geraniums, a few dry ones."""
    A, B_ = C(a), C(b)

    def f(q):
        u, v = q.uv[:, 0] * 2 - 1, q.uv[:, 1]; au = np.abs(u); r2 = rand((q.rnd * 99991).astype(int), seed=seed + 1); c = mix(A, B_, np.clip(0.10 + 0.75 * q.rnd + 0.30 * (v - 0.5), 0, 1)); c = sc(c, 0.84 + 0.32 * q.fbm(24, 3, 0.6, seed))
        if kind == 'round': p = np.hypot(u * 0.9, (v - 0.26) * 1.15); ve = np.abs(np.sin(np.arctan2(au, v - 0.08) * 2.6)); c = sc(c, 1 - zone * bump(p - 0.44, 0.16)); c = sc(c, 1 + 0.34 * step(ve, 0.17, 0.03) * step(p, 0.03, 0.12) * step(p, 0.75, 0.55)); c = sc(c, 1 + 0.22 * step(p, 0.60, 0.80))
        elif kind == 'palm': t = np.arctan2(au, v - 0.10); ve = np.minimum(np.minimum(t, np.abs(t - 0.62)), np.abs(t - 1.35)); c = sc(c, 1 + 0.50 * step(ve, 0.085, 0.02)); c = sc(c, 1 - 0.22 * step(np.abs(np.sin(9 * v + 5 * au)), 0.3, 0.0))
        else: c = sc(c, 1 + 0.32 * step(au, 0.12, 0.03))
        c = np.where((r2 < dead)[:, None], sc(C('#a5823e'), 0.7 + 0.5 * q.rnd), c); return dict(c=c, h=np.zeros(q.n, np.float32), rough=0.55)
    m = Mat(name, f, avg=(A + B_) * 0.45, rough=0.55, spec=0.28, soft=soft); m.card = True; return m


def petal(name, a, b, eye='#f2dd8c', seed=0):
    """Blossom of five petals on a five-cornered face (uv = its square)."""
    A, B_, E = C(a), C(b), C(eye)

    def f(q): x, y = q.uv[:, 0] * 2 - 1, q.uv[:, 1] * 2 - 1; r = np.hypot(x, y); t = np.arctan2(y, x); gap = np.abs(np.cos(2.5 * t)); c = mix(A, B_, np.clip(0.25 + 0.7 * q.rnd + 0.25 * (r - 0.5), 0, 1)); c = sc(c, 1 - 0.45 * step(gap, 0.32, 0.05) * step(r, 0.25, 0.45)); c = mix(c, E, step(r, 0.26, 0.15) * 0.8); return dict(c=c, h=np.zeros(q.n, np.float32), rough=0.6)
    m = Mat('fl_' + name, f, avg=(A + B_) * 0.42, rough=0.6, spec=0.2, soft=0.30); m.card = True; return m


GERA = foil('gera', '#3f6d2c', '#86aa4a', 'round', 11, 0.05, 0.36); BASIL = foil('basil', '#3c7030', '#79ab48', 'lance', 12, 0.02); PEPL = foil('pepl', '#38682c', '#6f9c3e', 'lance', 13, 0.04); OLIV = foil('myrt', '#54693a', '#93a062', 'lance', 14, 0.04)
BLOOM = [petal('gred', '#c2201f', '#ec4a33', '#8f1512'), petal('gpink', '#dc4a82', '#f59ab8', '#fbe3ea'), petal('gsal', '#ea7a4c', '#f8b48c', '#fff0d8'), petal('gwhi', '#f1e6df', '#fffaf2', '#eccf6a')]
VLEAF = [foil('vinea', '#4b7226', '#9ab347', 'palm', 15, 0.03), foil('vineb', '#6b8a2c', '#bfb14e', 'palm', 16, 0.10)]; HEART = KP.leafmass('heart', ('#31501f', '#3f6428', '#29451c', '#4b7030'), 0.045, 9, 0.70); HEART.cap = 0.9


class HULL: on = False                                                  # kit_mardin.main() switches it on: the net of the game gets simple bodies, all single leaves stay in its picture (kit_mardin_slim.py)
def lush(m, kind='fine'):
    """The same material for faces that are only in the fine model (kind 'decal': painted on what lies below)."""
    if not HULL.on: return m
    q = m.__dict__.get('_' + kind)
    if q is None: q = copy.copy(m); q.name = m.name + ('~' if kind == 'fine' else '~~'); q.only = kind; m.__dict__['_' + kind] = q
    return q


def leafy(b):
    """Backs for leaves. With bodies in the net only those need one that have no body behind them."""
    return BB.leafy(b) if not HULL.on else (BB._backs(b, 0, .002, (), {m.name for m in b.mats if m.name.startswith(('caper', 'fl_c'))}), b)[1]


def body(out, deep, dens=1.3):
    """Material of the body that stands for a plant in the net."""
    n = f'net{out * 1000:.0f}_{deep * 1000:.0f}'
    if n not in KP.BL: q = KP.BL[n] = S.flat(n, '#4b6a30', 0.7, 0.2, dirt=0); q.only = 'net'; q.out, q.deep = out, deep; q.dens = dens
    return KP.BL[n]


life_body = body


def drape(b, f, nu, nv, m, fine=4, t=.0035, out=.040, dens=1.6):
    """Cloth f(u, v): modelled finely, in one layer, for its picture and its light; in the net of the game two plain layers of nu x nv faces that show exactly this cloth and are never made any coarser."""
    if not HULL.on:
        with BB.both(b, t): b.sheet(f, nu, nv, m)
        return
    n = f'cloth{out * 1000:.0f}_{dens}'
    if n not in KP.BL: q = KP.BL[n] = S.flat(n, '#c8b8a0', 0.9, 0.1, dirt=0); q.only = 'net'; q.out = q.deep = out; q.dens = dens; q.exact = True
    b.sheet(f, nu * fine, nv * fine, lush(m))
    with BB.both(b, t): b.sheet(f, nu, nv, KP.BL[n])


def umbel(b, c, d, R, m, n=11, corners=5):
    """Round head of small blossoms (geranium) that looks towards d."""
    if HULL.on: b.lathe([(0, -0.45 * R), (0.80 * R, -0.12 * R), (1.02 * R, 0.30 * R), (0.70 * R, 0.80 * R), (0, 1.02 * R)], keen(body(round(0.4 * R, 3), round(1.6 * R, 3), 2.2), 0.6), 7 if corners > 4 else 6, *c); m = lush(m); n = n + 8; corners = 5
    c = np.asarray(c, float); d = unit(d); a = unit(np.cross(d, (0.3, 0.9, 0.2))); e = np.cross(d, a); q = b.r.random() * 6
    with b.at(x=float(c[0]), y=float(c[1]), z=float(c[2])): b.lathe([(0, -0.6 * R), (0.62 * R, -0.05 * R), (0, 0.55 * R)], m, 5)
    for i in range(n):
        h = 1 - 1.25 * (i + 0.5) / n; s = math.sqrt(max(0, 1 - h * h)); t = q + i * GOLD; g = unit(d * h + (a * math.cos(t) + e * math.sin(t)) * s); o = c + g * R * (0.88 + 0.2 * b.r.random()); u = unit(np.cross(g, (0.2, 0.3, 1.0))); w = np.cross(g, u); z = R * (0.46 + 0.10 * b.r.random()); t0 = b.r.random() * 6; A = [t0 + k * 2 * math.pi / corners for k in range(corners)]
        b.face([o + (u * math.cos(k) + w * math.sin(k)) * z for k in A], m, [(0.5 + 0.5 * math.cos(k - t0), 0.5 + 0.5 * math.sin(k - t0)) for k in A])


class CUT:
    """Pot plants are models of their own with leaves and petals cut out of a picture (kit_mardin_green.py: flower_red …), the same few for the whole map. on: a builder models only the pot and notes in b.green
    where a plant belongs and which one; the game puts it there (PLANTS in src/render/biomes/mardin.js, written by kit_mardin_plants.py)."""
    on = True


def thrown_away(b, f):
    """Models f() and takes it away again: the numbers that were drawn for it are used up, so the rest of a house stays what it was."""
    v, n, m = len(b.v), len(b.f), len(b.mats); f(); del b.v[v:], b.anim[v:]
    for l in (b.f, b.mi, b.uv, b.rn, b.sm): del l[n:]
    for q in b.mats[m:]: del b.idx[q.name]
    del b.mats[m:]


def plant(b, x, y, z, r, k, n=22, kind='geranium', color=0, size=1.0, squash=0.85, fine=False):
    """The plant of a pot, see CUT. What used to be modelled here is modelled and thrown away again: so the numbers drawn afterwards, and with them the rest of a house, stay what they were."""
    if not CUT.on: return modelled(b, x, y, z, r, k, n, kind, color, size, squash, fine)
    M = b.M; p = M[:3, :3] @ (x, y, z) + M[:3, 3]; r_ = r * float(np.linalg.norm(M[:3, 0]))
    if hasattr(b, 'card'): import kit_mardin_green as GR; return GR.pot_green(b, p, r_, kind, color, 5)
    if getattr(b, 'green', None) is None: b.green = []
    b.green.append((tuple(p), r_, kind, color)); thrown_away(b, lambda: modelled(b, x, y, z, r, k, n, kind, color, size, squash, fine))


def modelled(b, x, y, z, r, k, n=22, kind='geranium', color=0, size=1.0, squash=0.85, fine=False):
    """Leaves and blossoms of a pot plant around (x, y, z); r: radius of the crown. kinds: geranium, basil, pepper, myrtle."""
    R = b.r; c0 = np.array([x, y, z], float); sq = np.array([1, 1, squash]); b.blob(x, y, z - 0.10 * r, r * 0.62, r * 0.62, r * 0.55 * squash, lush(HEART), int(R.integers(999)), 0.35, 6, 4 if fine else 3); real = 1; n0 = n
    if HULL.on: n = int(n * 1.5); real = max(2, n // (11 if fine else 7)); b.blob(x, y, z - 0.02 * r, r * 0.92, r * 0.92, r * 0.88 * squash, body(round(0.45 * r, 3), round(0.8 * r, 3)), int(R.integers(999)), 0.30, 7 if fine else 6, 4 if fine else 3)
    else: n = n if fine else int(n * 0.72) + 1; size = size if fine else size * 1.12
    far = lambda i: 1.0 if i % real or not HULL.on else 1.16; mt = lambda m_, i: m_ if i % real == 0 else lush(m_)
    if kind == 'geranium':
        L = 0.074 * (r / 0.20) ** 0.35 * size
        for i in range(n):
            el = -0.35 + 1.55 * ((i * 0.618) % 1); az = i * GOLD + R.normal(0, 0.25); d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]); c = c0 + d * r * ((0.70 + 0.32 * R.random()) if i % real or not HULL.on else 1.0 + 0.16 * R.random()) * sq; out = unit(d * (1, 1, 0.2) + R.normal(0, 0.25, 3)); s = L * (0.75 + 0.5 * R.random()); leaf_at(b, c, out + np.array([0, 0, -0.30]), d * 0.7 + np.array([0, 0, 0.75]) + CAM * 0.35 + R.normal(0, 0.18, 3), s * far(i), s * 0.54 * far(i), mt(GERA, i), ROUND if fine or HULL.on and i % real else ROUND_, 0.22, 0.10)
        m = BLOOM[color % len(BLOOM)]; heads = max(2, int(round(n0 / (5 if fine else 7))) if HULL.on else int(round(n / (7 if fine else 6))))
        for i in range(heads):
            az = 2.6 + i * GOLD + R.normal(0, 0.2); q = r * (0.25 + 0.55 * R.random()); c = c0 + np.array([math.cos(az) * q, math.sin(az) * q, r * squash * (0.95 + 0.45 * R.random())]); b.tube([c0 + (c - c0) * 0.35, c - np.array([0, 0, 0.012])], 0.004, PEPL_STEM(k), 3); umbel(b, c, unit(CAM * 0.5 + np.array([0, 0, 0.8]) + R.normal(0, 0.2, 3)), (0.050 if HULL.on else 0.043) * size * (0.85 + 0.3 * R.random()), m, 10 if fine else 7, 5 if fine else 4)
    else:
        m, L, W, dens = {'basil': (BASIL, 0.046, 0.015, 2.2), 'pepper': (PEPL, 0.085, 0.020, 1.3), 'myrtle': (OLIV, 0.060, 0.012, 1.9)}[kind]; s0 = (r / 0.20) ** 0.4 * size
        for i in range(int(n * dens)):
            el = -0.45 + 2.0 * ((i * 0.618) % 1); el = min(el, 3.14 - el); az = i * GOLD + R.normal(0, 0.3); d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]); c = c0 + d * r * (0.62 + 0.42 * R.random()) * sq * far(i); s = s0 * (0.75 + 0.5 * R.random()) * (1.3 if HULL.on and i % real == 0 else 1); leaf_at(b, c, d + R.normal(0, 0.45, 3), np.array([0, 0, 0.8]) + CAM * 0.5 + R.normal(0, 0.3, 3), L * s, W * s, mt(m, i), LANCE, 0.35, 0.25)
        if kind == 'pepper':
            for i in range(5): az = 3.4 + i * 1.15; d = np.array([math.cos(az), math.sin(az), -0.10 + 0.3 * R.random()]); c = c0 + d * r * 0.92; red = PEPPER[int(R.random() < 0.25)]; b.lathe([(0, -0.085 * size), (0.011 * size, -0.045 * size), (0.014 * size, -0.008 * size), (0, 0)], red, 5, *c)


def PEPL_STEM(k): return KP.BL.setdefault('stalk', S.flat('stalk', '#7c8c46', 0.7, dirt=0))


PEPPER = [S.flat('pep_red', '#c1231b', 0.30, 0.20, dirt=0, spec=0.6), S.flat('pep_grn', '#7d9a35', 0.35, 0.20, dirt=0, spec=0.5)]


def foliage(b, x, y, z, r, k, n=30, flower=None, squash=0.85, size=1.0):
    """What houses.py plants (pots, boxes, planters), with real leaves."""
    kind = 'geranium' if flower is not None else ('basil', 'pepper', 'myrtle')[int(b.r.integers(3))]; plant(b, x, y, z, r, k, max(9, int(n * 0.95)), kind, flower or 0, size, squash)


# ==================================================================================================== tins, pots, jars
SOIL = S.flat('soil_top', '#4a3526', 0.95, 0.3)
TINS = ('#b8372a', '#2f7560', '#d9a733', '#3a749f', '#cfc6b2', '#8a3f2c')


def tin_mat(color, seed):
    """Printed oil tin: bands, an oval with an olive branch (own drawing), dents and rust along seams and foot."""
    key = 'tin' + color.lstrip('#') + str(seed % 3)
    if key in KP.BL: return KP.BL[key]
    A, cream, line, leaf_, rust = C(color), C('#eadcb6'), C('#3b2c1e'), C('#53713a'), C('#7a4527'); d3 = seed % 3

    def f(q):
        x, y = q.uv[:, 0] - 0.5, q.uv[:, 1] - 0.5; n = q.fbm(9, 4, 0.62, 3 + seed); c = np.broadcast_to(A, (q.n, 3)).copy(); on = np.abs(x) < 0.499; ed = np.abs(np.abs(y) - 0.40); c = np.where(((np.abs(y) > 0.40) & on)[:, None], cream * 0.95 if d3 else A * 0.62, c); c = np.where((ed < 0.012)[:, None], line, c)
        e = (x / 0.36) ** 2 + (y / 0.29) ** 2; c = np.where((e < 1)[:, None], cream, c); c = np.where(((e > 0.80) & (e < 0.90))[:, None], A * 0.7 if d3 else line, c); st = np.abs(y - 0.30 * x + 0.02) < 0.010; c = np.where((st & (np.abs(x) < 0.24))[:, None], line, c)
        for i in range(6): cx = -0.21 + 0.083 * i; sg = 1 if i % 2 else -1; X, Y = x - cx, y - 0.30 * cx + 0.02 - sg * 0.055; a = 1.05 * sg; u, v = X * math.cos(a) + Y * math.sin(a), -X * math.sin(a) + Y * math.cos(a); c = np.where(((u / 0.062) ** 2 + (v / 0.022) ** 2 < 1)[:, None], leaf_, c)
        for cx, cy in ((-0.06, -0.10), (0.07, -0.075), (0.16, 0.115)): c = np.where(((x - cx) ** 2 + (y - cy) ** 2 < 0.0011)[:, None], C('#3f4a22'), c)
        c = sc(c, 0.86 + 0.26 * n); ru = np.clip(step(n + 0.5 * step(q.uv[:, 1], 0.16, 0.0) + 0.25 * q.edge, 0.72, 0.86), 0, 1); c = mix(c, sc(rust, 0.6 + 0.8 * q.fbm(30, 3, 0.6, 7)), ru * 0.85); h = 0.0022 * sum(np.exp(-((q.uv[:, 1] - a) / 0.022) ** 2) for a in (0.07, 0.93)) + 0.004 * n; return dict(c=c, h=h, rough=0.42 + 0.4 * ru)
    m = Mat(key, f, avg=A * 0.8, rough=0.45, spec=0.45); KP.BL[key] = m; return m


def tin_pot(b, x, y, z, k, seed=0, s=1.0, flower=0, color=None, n=20, fine=False):
    """Olive-oil tin used as a flower pot: rounded corners, rolled rim, earth 3 cm below it."""
    m = tin_mat(TINS[seed % 5] if color is None else color, seed); w = 0.115 * s; h = 0.30 * s; c = w * 0.26; O = ((-w + c, -w), (w - c, -w), (w, -w + c), (w, w - c), (w - c, w), (-w + c, w), (-w, w - c), (-w, -w + c)); sid = b._sid(); tilt = (seed * 37 % 11 - 5) * 0.9
    with b.at(x=x, y=y, z=z, rot=tilt):
        for i in range(8):
            p, q = O[i], O[(i + 1) % 8]; uv = ((0, 0), (1, 0), (1, 1), (0, 1)) if i % 2 == 0 else ((0, 0), (0, 0), (0, 1), (0, 1)); b.face(((*p, 0), (*q, 0), (*q, h - 0.012), (*p, h - 0.012)), m, uv, 0.5, False, sid)
            P, Q = [(v[0] * 1.035, v[1] * 1.035) for v in (p, q)]; i0, i1 = [(v[0] * 0.95, v[1] * 0.95) for v in (p, q)]; b.quad((*P, h - 0.014), (*Q, h - 0.014), (*Q, h), (*P, h), k.tin, 0.4, sid + 1); b.quad((*P, h), (*Q, h), (*i1, h), (*i0, h), k.tin, 0.4); b.quad((*i1, h - 0.03), (*i0, h - 0.03), (*i0, h), (*i1, h), k.tin, 0.4)
        b.face([(v[0] * 0.95, v[1] * 0.95, h - 0.03) for v in O], SOIL, rnd=0.5)
    kind = 'geranium' if flower not in (3,) else ('basil', 'pepper')[seed % 2]; plant(b, x, y, z + h + 0.12 * s, 0.20 * s, k, max(12, int(n * 1.35)), kind, flower or 0, 0.92, fine=fine)


CLAYS = ('#b97a52', '#c2885c', '#a8674a', '#bd8f68')


def clay_pot(b, x, y, z, k, s=1.0, flower=None, n=24, fine=False):
    """Flower pot from the wheel with a thick rim."""
    q = int(abs(x * 13 + y * 7) * 10) % 4; m = KP.clay(CLAYS[q]); N = 14 if fine else 10; b.lathe([(0.088 * s, 0.0), (0.127 * s, 0.195 * s), (0.150 * s, 0.200 * s), (0.158 * s, 0.215 * s), (0.156 * s, 0.252 * s), (0.146 * s, 0.258 * s), (0.132 * s, 0.224 * s)] if fine else [(0.088 * s, 0.0), (0.127 * s, 0.195 * s), (0.157 * s, 0.205 * s), (0.153 * s, 0.257 * s), (0.132 * s, 0.224 * s)], m, N, x, y, z); b.face([(x + 0.133 * s * math.cos(t), y + 0.133 * s * math.sin(t), z + 0.224 * s) for t in np.arange(N) * 2 * math.pi / N], SOIL, rnd=0.5)
    kind = 'geranium' if flower is not None else ('myrtle', 'basil', 'pepper')[q % 3]; plant(b, x, y, z + 0.385 * s, 0.225 * s, k, max(14, int(n * 1.1 * s)), kind, flower or 0, 1.05, fine=fine)


def wheel(b, prof, m, n=26, seed=0, wob=0.010, chips=(), raw=None):
    """Thrown by hand: a skin over rings (radius, height) from the foot to the lip, a little out of round. chips: (angle in degrees, half width in degrees, depth) broken out of the highest ring; raw: clay of the breaks."""
    r_ = np.random.default_rng(seed + 11); ph = r_.uniform(0, 6.28, 4); zt = max(h for _, h in prof); sid = b._sid()

    def at(i, j):
        r, h = prof[i]; a = 2 * math.pi * (j % n) / n; f = 1 + wob * (math.sin(2 * a + ph[0] + 1.5 * h) + 0.6 * math.sin(3 * a + ph[1] - 2 * h)); hit = 0.0
        for d, w, t in chips:
            k = max(0.0, 1 - abs((a - math.radians(d) + math.pi) % (2 * math.pi) - math.pi) * 57.3 / w); low = float(np.clip((h - (zt - 1.9 * t)) / (1.9 * t), 0, 1)); h -= t * min(1.0, k * 1.7) * low * (0.85 + 0.25 * math.sin(a * 23 + ph[2])); hit = max(hit, k * low)
        return (r * f * math.cos(a), r * f * math.sin(a), h), hit
    P = [[at(i, j) for j in range(n)] for i in range(len(prof))]
    for i in range(len(prof) - 1):
        for j in range(n):
            e = (j + 1) % n; q = [P[i][j], P[i][e], P[i + 1][e], P[i + 1][j]]; br = raw is not None and min(x[1] for x in q[2:]) > 0.22 and max(x[1] for x in q) > 0.34; mt = raw if br else m
            if prof[i][0] < 1e-6 and prof[i + 1][0] < 1e-6: continue
            if prof[i][0] < 1e-6: b.face((q[0][0], q[2][0], q[3][0]), mt, smooth=sid)
            elif prof[i + 1][0] < 1e-6: b.face((q[0][0], q[1][0], q[2][0]), mt, smooth=sid)
            else: b.quad(q[0][0], q[1][0], q[2][0], q[3][0], mt, smooth=0 if br else sid)


def strap(b, P, w, t, m, side, n=6):
    """Handle of a jar: a band of clay bent through the points P, w wide (half), t thick (half), broader where it sits on the body."""
    Q = np.array(P, float); T = np.linspace(0, len(P) - 1, 11); i = np.clip(T.astype(int), 0, len(P) - 2); x = (T - i)[:, None]; m_ = np.gradient(Q, axis=0); C_ = (2 * x ** 3 - 3 * x ** 2 + 1) * Q[i] + (x ** 3 - 2 * x ** 2 + x) * m_[i] + (3 * x ** 2 - 2 * x ** 3) * Q[i + 1] + (x ** 3 - x ** 2) * m_[i + 1]
    D = np.gradient(C_, axis=0); D /= np.linalg.norm(D, axis=1, keepdims=True); s = unit(side); sid = b._sid(); rows = []
    for k in range(11): u = k / 10; o = np.cross(D[k], s); g = 1 + 0.75 * max(0, 1 - u / 0.16) + 0.45 * max(0, 1 - (1 - u) / 0.14); rows.append([C_[k] + s * w * g * math.cos(a) + o * t * math.sin(a) for a in (np.arange(n) + 0.5) * 2 * math.pi / n])
    for k in range(10):
        for j in range(n): e = (j + 1) % n; b.face((rows[k][j], rows[k][e], rows[k + 1][e], rows[k + 1][j]), m, None, 0.5, False, sid)


def _straw():
    """Loose straw: stalks in all directions, one over the other."""
    if 'straw' in KP.BL: return KP.BL['straw']
    A, B_, D = C('#e6c67c'), C('#b98f45'), C('#7a5a2c')

    def f(q):
        c = np.broadcast_to(D, (q.n, 3)).copy(); h = np.zeros(q.n, np.float32); x, y = q.P[:, 0] + 0.35 * q.P[:, 2], q.P[:, 1] + 0.55 * q.P[:, 2]
        for l in range(9):
            t = l * 0.71 + 0.3 * math.sin(l * 5.1); s, w = x * math.cos(t) + y * math.sin(t), -x * math.sin(t) + y * math.cos(t); k = np.floor(w / 0.0085); r = rand(k.astype(int) + 5000 * l, seed=3); g = np.floor(s / 0.16 + r * 7); r2 = rand((k * 37 + g * 1009).astype(int) + 70000 * l, seed=5); on = r2 > 0.52; e = np.abs((w / 0.0085) % 1 - 0.5) * 2; col = sc(mix(np.broadcast_to(A, (q.n, 3)), B_, r2 * 1.6 - 0.8), (1.06 - 0.45 * e ** 3) * (0.70 + 0.35 * (l / 8))); c = np.where(on[:, None], col, c); h = np.where(on, 0.0022 * (1 - e * e) + 0.0006 * l, h)
        return dict(c=c.astype(np.float32), h=h.astype(np.float32), rough=0.75)
    m = Mat('straw', f, avg=(A + B_) * 0.42, rough=0.75, spec=0.18, soft=0.15); m.keen = 0.5; m.dens = 1.5; KP.BL['straw'] = m; return m


def straw(b, x, y, z=0.0, rx=0.25, ry=0.20, h=0.06, seed=0, n=26, ring=0.0):
    """A handful of straw on the ground: a flat, ragged heap and single stalks that stick out. ring > 0: a wreath in which a jar stands (its inner radius)."""
    r = np.random.default_rng(seed + 5); m = _straw(); na = 18; ph = r.uniform(0, 6.28, 5); sid = b._sid(); edge = lambda a: 1 + 0.16 * math.sin(3 * a + ph[0]) + 0.12 * math.sin(5 * a + ph[1]) + 0.08 * math.sin(9 * a + ph[2]); prof = ((1.0, 0.002), (0.86, 0.45), (0.62, 0.92), (0.34, 1.0), (0.0, 0.9)) if not ring else ((1.0, 0.002), (0.88, 0.62), (0.70, 1.0), (0.50, 0.9), (0.0, 0.35))
    def p(i, j):
        a = 2 * math.pi * (j % na) / na; q, v = prof[i]; e = edge(a) if i < 3 else 1.0; R = np.array([rx, ry]) * q * e if not ring else ring * 0.92 + (np.array([rx, ry]) * e - ring * 0.92) * q; return (x + R[0] * math.cos(a), y + R[1] * math.sin(a), z + h * v * (1 + 0.22 * math.sin(4 * a + 3 * i + ph[3])))
    for i in range(4):
        for j in range(na):
            if not ring and i == 3: b.face((p(3, j), p(3, j + 1), p(4, 0)), m, smooth=sid)
            else: b.quad(p(i, j), p(i, j + 1), p(i + 1, j + 1), p(i + 1, j), m, smooth=sid)
    for i in range(n):
        a = r.uniform(0, 6.28); q = r.uniform(0.55, 1.02) * edge(a); o = np.array([x + rx * q * math.cos(a), y + ry * q * math.sin(a), z + h * (1.05 - q) * 0.9 + 0.012]); g = a + r.normal(0, 0.8); L = r.uniform(0.07, 0.17); d = np.array([math.cos(g), math.sin(g), r.uniform(-0.05, 0.45)]); w = np.array([-d[1], d[0], 0]) * 0.0042; e = o + d * L; e[2] = max(e[2], z + 0.004); b.face((o - w, e - w * 0.6, e + w * 0.6, o + w), m, None, r.random())


def jar(b, x, y, z, k, h=1.0, n=None, handles=True, col='#b97a52', rx=0, rot=0, fine=False, kind='kup', chips=None, seed=None, wood=None):
    """Jars from the wheel. kup: big storage jar with a scratched wave between two ridges, thick lip and two ears; testi: water jug with a narrow neck and one handle; genis: low and wide. fine: right beside the rider (its net stays
    closer to the round shape); the others stand at the houses."""
    m = KP.clay(col); seed = int(abs(x * 13 + y * 7 + h * 31) * 10) if seed is None else seed
    if not fine:
        def plain():
            r = h * 0.33; N = n or 11
            with b.at(x=x, y=y, z=z, rx=rx, rot=rot):
                b.lathe([(0, 0), (r * 0.44, 0), (r * 0.64, h * 0.13), (r * 0.95, h * 0.37), (r * 1.0, h * 0.53), (r * 0.985, h * 0.585)], m, N); b.lathe([(r * 0.985, h * 0.585), (r * 0.935, h * 0.68)], KP.clay(col, True), N); b.lathe([(r * 0.935, h * 0.68), (r * 0.64, h * 0.83), (r * 0.455, h * 0.895), (r * 0.57, h * 0.97), (r * 0.50, h), (r * 0.37, h * 0.94), (0, h * 0.88)], m, N)
                for sd in (-1, 1) if handles else (): b.tube([(sd * r * 0.90, 0, h * 0.665), (sd * r * 1.13, 0, h * 0.74), (sd * r * 1.02, 0, h * 0.86), (sd * r * 0.50, 0, h * 0.905)], h * 0.029, m, 4)
        if not HULL.on: return plain()                                       # (sets without a light net of their own)
        thrown_away(b, plain); kind = 'testi' if h < 0.52 and seed % 2 else 'genis' if h < 0.62 and seed % 3 == 0 else kind
    own, b.r = b.r, np.random.default_rng(seed); ke = keen if fine else lambda q, f: q
    m = ke(m, 0.55); wv = ke(KP.clay(col, True), 0.55); dark = ke(KP.BL.setdefault('jarin', S.flat('jarin', '#4a2c1c', 0.95, dirt=0)), 0.9); raw = ke(KP.BL.setdefault('jarraw', S.flat('jarraw', '#dba27c', 0.95, 0.35, dirt=0)), 0.55); r_ = np.random.default_rng(seed); chips = [(float(r_.uniform(150, 290)), float(r_.uniform(9, 17)), h * float(r_.uniform(0.022, 0.038)))] if chips is None else chips; N = 26
    with b.at(x=x, y=y, z=z, rx=rx, rot=rot):
        W = lambda pr, mt, ch=(): wheel(b, pr, mt, N, seed, 0.009, ch, raw)
        if kind == 'kup':
            r = h * 0.33; W([(0, 0), (r * .42, 0), (r * .45, h * .022), (r * .62, h * .12), (r * .76, h * .20), (r * .88, h * .30), (r * .965, h * .41), (r, h * .52), (r * .985, h * .585)], m); W([(r * .985, h * .585), (r * .935, h * .68)], wv); W([(r * .935, h * .68), (r * .85, h * .75), (r * .68, h * .82), (r * .50, h * .875), (r * .46, h * .91), (r * .49, h * .935), (r * .57, h * .952), (r * .60, h * .972), (r * .575, h * .992), (r * .52, h), (r * .46, h * .985), (r * .425, h * .945)], m, chips); W([(r * .425, h * .945), (r * .405, h * .90), (r * .46, h * .845), (r * .60, h * .76), (0, h * .70)], dark)
            for t in (0.583, 0.682): q = r * (0.988 if t < 0.6 else 0.932); b.lathe([(q, h * t - h * 0.012), (q + r * 0.05, h * t - h * 0.004), (q + r * 0.05, h * t + h * 0.006), (q - r * 0.006, h * t + h * 0.014)], lush(m, 'decal'), N)
            for sd in (-1, 1) if handles else (): strap(b, [(sd * r * .955, 0, h * .640), (sd * r * 1.16, 0, h * .690), (sd * r * 1.23, 0, h * .775), (sd * r * 1.02, 0, h * .865), (sd * r * .50, 0, h * .900)], h * .040, h * .016, m, (0, sd, 0))
        elif kind == 'testi':
            r = h * 0.30; W([(0, 0), (r * .50, 0), (r * .54, h * .022), (r * .78, h * .10), (r * .95, h * .20), (r, h * .30), (r * .97, h * .39)], m); W([(r * .97, h * .39), (r * .87, h * .49)], wv); W([(r * .87, h * .49), (r * .68, h * .585), (r * .46, h * .665), (r * .31, h * .735), (r * .265, h * .80), (r * .285, h * .87), (r * .36, h * .925), (r * .445, h * .955), (r * .46, h * .978), (r * .43, h * .998), (r * .38, h), (r * .31, h * .965), (r * .24, h * .89)], m, chips); W([(r * .24, h * .89), (r * .20, h * .80), (0, h * .74)], dark)
            for t in (0.76, 0.79): b.lathe([(r * .275, h * t), (r * .315, h * t + h * .008), (r * .275, h * t + h * .016)], lush(m, 'decal'), N)
            strap(b, [(r * .82, 0, h * .50), (r * 1.10, 0, h * .60), (r * 1.10, 0, h * .76), (r * .78, 0, h * .875), (r * .31, 0, h * .880)], h * .034, h * .015, m, (0, 1, 0))
        else:
            r = h * 0.47; W([(0, 0), (r * .52, 0), (r * .55, h * .03), (r * .74, h * .14), (r * .90, h * .28), (r * .985, h * .42), (r, h * .54)], m); W([(r, h * .54), (r * .955, h * .67)], wv); W([(r * .955, h * .67), (r * .86, h * .775), (r * .735, h * .85), (r * .715, h * .885), (r * .78, h * .915), (r * .83, h * .945), (r * .82, h * .980), (r * .76, h), (r * .70, h * .985), (r * .665, h * .93)], m, chips); W([(r * .665, h * .93), (r * .655, h * .87), (r * .78, h * .76), (0, h * .62)], dark)
            for sd in (-1, 1) if handles else (): strap(b, [(sd * r * .97, 0, h * .60), (sd * r * 1.17, 0, h * .66), (sd * r * 1.19, 0, h * .76), (sd * r * .84, 0, h * .815)], h * .055, h * .022, m, (0, sd, 0))
        if wood is not None: rr = r * (0.66 if kind == 'kup' else 0.88); b.lathe([(0, h + 0.001), (rr, h + 0.001), (rr * 1.02, h + 0.012), (rr * 1.01, h + 0.036), (0, h + 0.037)], keen(wood, 0.4), 20); b.bevbox(-0.032, 0.032, -rr * 0.62, rr * 0.62, h + 0.036, h + 0.072, wood, 0.010)
    b.r = own


# ==================================================================================================== doves
def keen(m, f=0.35):
    """The same material for round things right beside the rider: their net may lie only that share of the usual distance beside the fine model (kit_mardin_slim.py)."""
    q = m.__dict__.get('_keen')
    if q is None: q = copy.copy(m); q.name = m.name + '^'; q.keen = f; q.__dict__.pop('_fine', None); q.__dict__.pop('_decal', None); m._keen = q
    return q


# plumage: ground, dark (bars, tail band, flight feathers), wing, head, two shining colours of the neck
_PLUME = (('#f4efe6', '#cfc5b8', '#faf6ee', '#f6f1e8', '#dfe3d4', '#e6d6da'), ('#8794a8', '#2b323e', '#b3bdc9', '#54627a', '#2f8a68', '#8c4a96'), ('#c9a48c', '#7a3a24', '#dcc3ae', '#8f5238', '#5f8a62', '#a0506a'), ('#efe9df', '#5b4a40', '#f5f0e6', '#6b5a52', '#4f8a72', '#8c5a86'))


def _dove(kind, part):
    """Feathers. uv of the body: along it (0 tip of the tail … 1 brow) and round it (0 left side, .25 back); of a wing: shoulder 0 … tip 1, lower edge 0 … upper edge 1."""
    key = f'dove{kind}{part}'
    if key in KP.BL: return KP.BL[key]
    A, D, Wg, H_, G_, V_ = [C(v) for v in _PLUME[kind]]; full = lambda c, n: np.broadcast_to(c, (n, 3)).copy()

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; n = q.fbm(70, 3, 0.6, 5 + kind); a = 2 * math.pi * v; back = np.sin(a); h = np.zeros(q.n, np.float32); rough = np.full(q.n, 0.62, np.float32)
        if part == 'b':
            row = u * 34 + 0.35 * np.sin(a * 9); s_ = np.abs(((a * 3.2 + 0.5 * (np.floor(row) % 2)) % 1) - 0.5) * 2; edge = step((row % 1) + 0.35 * s_ ** 2, 0.98, 0.80); c = full(A, q.n); c = sc(c, 0.90 + 0.20 * n + 0.07 * edge); h = 0.0010 * edge
            c = mix(c, C('#eef0ee'), step(back, 0.25, 0.6) * step(u, 0.13, 0.17) * step(u, 0.36, 0.30) * (0.65 if kind == 1 else 0.0))            # pale rump
            tail = step(u, 0.155, 0.125); ray = np.abs(((np.cos(a) * 5.5) % 1) - 0.5) * 2; c = mix(c, sc(Wg if kind != 1 else A, 0.92 + 0.1 * n), tail); c = mix(c, D, tail * step(u, 0.055, 0.045) * step(u, 0.004, 0.010) * (0.92 if kind else 0.10)); c = sc(c, 1 - tail * 0.34 * step(ray, 0.80, 0.97)); h = h - tail * 0.0015 * step(ray, 0.80, 0.97)
            nk = step(u, 0.585, 0.665) * step(u, 0.865, 0.800); glow = 0.5 + 0.5 * np.sin(a * 2 + u * 34 + 3.0 * n); shine = mix(full(G_, q.n), V_, glow); c = mix(c, sc(shine, 0.95 + 0.55 * edge * (glow > 0.3)), nk * (0.92 if kind else 0.55)); rough = np.where(nk > 0.5, 0.38, rough)
            c = mix(c, sc(H_, 0.88 + 0.24 * n), step(u, 0.835, 0.885) * (0.95 if kind else 0.5))
        elif part == 'w':
            c = full(Wg, q.n); ff = step(u, 0.42, 0.55); row = u * 15 - 2.2 * (v - 0.5) ** 2 * 4; s_ = np.abs(((v * 4.6 + 0.5 * (np.floor(row) % 2)) % 1) - 0.5) * 2; edge = step((row % 1) + 0.45 * s_ ** 2, 0.98, 0.74); ln = np.abs(((v * 6.5 + 1.2 * u) % 1) - 0.5) * 2; c = sc(c, 0.86 + 0.20 * n + (1 - ff) * 0.16 * edge); c = sc(c, 1 - ff * 0.30 * step(ln, 0.76, 0.96)); h = 0.0016 * edge * (1 - ff) - 0.0016 * ff * step(ln, 0.76, 0.96)
            w = u - 0.10 * (v - 0.5) + 0.018 * np.sin(v * 30); bar = np.maximum(step(np.abs(w - 0.495), 0.040, 0.030), step(np.abs(w - 0.665), 0.046, 0.036) * step(v, 0.05, 0.12)); c = mix(c, D, bar * (0.92, 0.95, 0.90, 0.80)[kind] * (1.0 if kind else 0.22)); c = mix(c, sc(D, 0.85 + 0.5 * step(ln, 0.55, 0.80)), step(u, 0.755, 0.83) * (0.95 if kind else 0.30))
        else:
            c = mix(C('#e9e2da'), C('#4a4644') if kind in (1, 3) else C('#c99a80'), step(u, 0.26, 0.36)); rough = np.full(q.n, 0.45, np.float32); c = np.broadcast_to(c, (q.n, 3)).copy() if c.ndim == 1 else c
        return dict(c=c.astype(np.float32), h=h, rough=rough)
    m = Mat(key, f, avg=A * 0.85, rough=0.55, spec=0.30); m.dens = 1.7; m.keen = 0.30; KP.BL[key] = m; return m


# (x, z, half height, half width) of the standing bird from the tip of the tail to the upper breast; behind it the way of neck and head for every pose
_TRUNK = ((-0.214, 0.066, 0.0030, 0.0330), (-0.168, 0.079, 0.0055, 0.0310), (-0.128, 0.092, 0.0125, 0.0290), (-0.095, 0.101, 0.0255, 0.0370), (-0.055, 0.108, 0.0400, 0.0490), (-0.012, 0.113, 0.0500, 0.0570), (0.030, 0.124, 0.0540, 0.0580), (0.060, 0.146, 0.0475, 0.0500))
_NECK = {'stand': ((0.0765, 0.174, 0.0360, 0.0370), (0.0810, 0.203, 0.0262, 0.0262), (0.0850, 0.227, 0.0208, 0.0204), (0.0935, 0.2470, 0.0224, 0.0208), (0.1070, 0.2525, 0.0170, 0.0160), (0.1165, 0.2485, 0.0085, 0.0076), (0.1385, 0.2385)),
         'peck': ((0.1130, 0.089, 0.0325, 0.0340), (0.1310, 0.070, 0.0250, 0.0250), (0.1435, 0.052, 0.0202, 0.0198), (0.1530, 0.034, 0.0218, 0.0204), (0.1590, 0.021, 0.0165, 0.0156), (0.1615, 0.0125, 0.0085, 0.0076), (0.1640, -0.004))}
_WING = ((0.066, 0.152, 0.010, 0.0440), (0.048, 0.148, 0.026, 0.0565), (0.014, 0.138, 0.0345, 0.0625), (-0.028, 0.126, 0.0325, 0.0590), (-0.072, 0.114, 0.0235, 0.0480), (-0.118, 0.103, 0.0140, 0.0320), (-0.166, 0.091, 0.0045, 0.0170))


def _way(R, n):
    """n places on a smooth way through the rows R."""
    R = np.array(R, float); t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R[:, :2], axis=0), axis=1))]); T = np.linspace(0, t[-1], n); m = np.gradient(R, t, axis=0); i = np.clip(np.searchsorted(t, T, 'right') - 1, 0, len(t) - 2); h = t[i + 1] - t[i]; x = ((T - t[i]) / h)[:, None]; h = h[:, None]
    return (2 * x ** 3 - 3 * x ** 2 + 1) * R[i] + (x ** 3 - 2 * x ** 2 + x) * h * m[i] + (3 * x ** 2 - 2 * x ** 3) * R[i + 1] + (x ** 3 - x ** 2) * h * m[i + 1], T / t[-1]


def pigeon(b, x, y, z, rot=0, s=1.0, white=True, fine=False, pose=None):
    """Rock dove, 34 cm from beak to tail: full breast, folded wings with bars, tail, shining neck, orange eyes, red legs with toes. Looks along +x before turning. white: True, False or the number of its plumage
    (0 white, 1 blue-grey with two bars, 2 rust, 3 white and brown); pose: stand, look (over its shoulder), peck, rest."""
    q = int(abs(x * 31 + y * 17) * 10); kind = (0 if white else 1) if isinstance(white, (bool, np.bool_)) else int(white); pose = pose or ('stand', 'look', 'peck', 'rest', 'stand')[q % 5]; body, wing, horn = (_dove(kind, p) for p in 'bwh'); eye = KP.BL.setdefault('dove_e', S.flat('dove_e', '#120d0a', 0.2, dirt=0, spec=1.2)); iris = KP.BL.setdefault('dove_i', S.flat('dove_i', '#e07a2a', 0.4, dirt=0)); red = KP.BL.get('dove_l')
    if red is None: red = KP.BL['dove_l'] = S.flat('dove_l', '#c04a3c', 0.6, dirt=0); red.keen = 0.2; red.dens = 1.4
    lean = math.radians({'peck': -33, 'look': 5, 'rest': -9}.get(pose, 0)); low = 0.046 if pose == 'rest' else 0.0; fat = 1.07 if pose == 'rest' else 1.0; hip = np.array([-0.004, 0.084]); cs, sn = math.cos(lean), math.sin(lean)
    def tip(X, Z): dx, dz = X - hip[0], Z - hip[1]; return hip[0] + dx * cs - dz * sn, hip[1] + dx * sn + dz * cs - low
    T = [(*tip(X, Z), h * fat, w * fat) for X, Z, h, w in _TRUNK]; N = _NECK['peck' if pose == 'peck' else 'stand']; end = N[-1]
    if pose == 'rest': N = [(X - 0.004, Z - low - 0.004 - 0.55 * max(0.0, Z - 0.174), h * 1.12, w * 1.12) for X, Z, h, w in N[:-1]] + [(end[0] - 0.004, end[1] - low - 0.040)]; end = N[-1]
    nr, na = (25, 16) if fine or HULL.on else (13, 8); R, U = _way([*T, *N[:-1]], nr); P = np.column_stack([R[:, 0], np.zeros(nr), R[:, 1]]); D = np.gradient(P, axis=0); D /= np.linalg.norm(D, axis=1, keepdims=True); up = np.cross(D, (0, 1, 0)); A = np.arange(na) * 2 * math.pi / na; turn = {'look': 152.0, 'rest': 24.0, 'peck': 0.0}.get(pose, ((q * 7) % 50) - 25.0) * (1 if q % 2 else -1); n0 = len(T); u0 = float(np.interp(R[:, 0].max() if pose == 'peck' else 0, [0, 1], [0, 0]))
    un = np.linspace(0, 1, n0 + len(N) - 1); along = np.cumsum(np.concatenate([[0], np.linalg.norm(np.diff(np.array([*T, *N[:-1]])[:, :2], axis=0), axis=1)])); along /= along[-1]; ub = float(along[n0 - 1]); uh = float(along[n0 + 1]); px, pz = T[-1][0] + 0.012, 0.0; del u0, un, pz

    def twist(p, u):
        t = math.radians(turn) * float(np.clip((u - ub) / (uh - ub + 0.06), 0, 1)) ** 1.0; c_, s_ = math.cos(t), math.sin(t); dx, dy = p[0] - px, p[1]; return np.array([px + dx * c_ - dy * s_, dx * s_ + dy * c_, p[2]])
    ring = lambda i: [twist(P[i] + np.array([0, 1, 0]) * R[i, 3] * math.cos(a) + up[i] * R[i, 2] * math.sin(a) * (1.0 if math.sin(a) > 0 else 1.04), U[i]) for a in A]
    with b.at(x=x, y=y, z=z, rot=rot, scale=s):
        Q = [ring(i) for i in range(nr)]; sid = b._sid(); bl = lambda i, j: (U[i], j / na)
        for i in range(nr - 1):
            for j in range(na): e = (j + 1) % na; b.face((Q[i][j], Q[i][e], Q[i + 1][e], Q[i + 1][j]), body, (bl(i, j), bl(i, j + 1), bl(i + 1, j + 1), bl(i + 1, j)), 0.5, False, sid)
        b.face(Q[0][::-1], body, [(0.0, j / na) for j in range(na)][::-1], 0.5); T_ = twist(np.array([end[0], 0.0, end[1]]), 1.0); sb = b._sid(); m0 = sum(Q[-1]) / na
        for j in range(na): b.face((Q[-1][j], Q[-1][(j + 1) % na], T_), horn, ((0, 0.1), (0, 0.9), (1, 0.5)), 0.5, False, sb)
        # eyes, painted on the head
        he = N[-4]; 
        for sd in (-1, 1):
            c0 = np.array([he[0] + 0.0055, 0.0, he[1] + 0.0035]); o = twist(c0 + np.array([0, sd * he[3] * 1.0, 0]), 0.97); d = unit(twist(c0 + np.array([0.004, sd * (he[3] + 0.02), 0.004]), 0.97) - o); a_ = unit(np.cross(d, (0, 0, 1))); e_ = np.cross(a_, d)
            for r_, m_, l_ in ((0.0058, iris, 0.0006), (0.0037, eye, 0.0010)): b.face([o + d * l_ + (a_ * math.cos(t) + e_ * math.sin(t)) * r_ for t in np.arange(8) * math.pi / 4][::1 if np.cross(a_, e_) @ d > 0 else -1], lush(m_, 'decal'), None, 0.5)
        # wings: shells that lie on the flanks, their tips cross over the rump
        W_, tw = _way([(X, Z, h, w) for X, Z, h, w in _WING], 13 if nr > 13 else 7); K_ = (-1.0, -0.62, -0.1, 0.45, 1.0)
        for sd in (-1, 1):
            G = []
            for (X, Z, h, w), t in zip(W_, tw):
                X2, Z2 = tip(X, Z); G.append([(X2 - sn * k_ * h, sd * w * fat * (1.03 - (0.14 * k_ * k_ if k_ < 0 else 0.50 * k_ ** 2)) - (0.004 if sd > 0 and t > 0.8 else 0), Z2 + cs * k_ * h * (1.0 if k_ < 0 else 0.80)) for k_ in K_])
            sw = b._sid()
            for i in range(len(G) - 1):
                for j in range(4): f_ = (G[i][j], G[i + 1][j], G[i + 1][j + 1], G[i][j + 1]); uv = ((tw[i], j / 4), (tw[i + 1], j / 4), (tw[i + 1], (j + 1) / 4), (tw[i], (j + 1) / 4)); b.face(f_ if sd > 0 else f_[::-1], wing, uv if sd > 0 else uv[::-1], 0.5, False, sw)
            for i in range(len(G) - 1):                                        # lower rim, so that the wing has a thickness
                p, r_ = np.array(G[i][0]), np.array(G[i + 1][0]); inn = np.array([0, -sd * 0.010, 0.004]); f_ = (p + inn, r_ + inn, r_, p); b.face(f_ if sd > 0 else f_[::-1], wing, ((tw[i], 0), (tw[i + 1], 0), (tw[i + 1], 0), (tw[i], 0)), 0.5)
        # legs: feathered thighs, red shanks, three toes in front, one behind
        if pose != 'rest':
            for sd in (-1, 1):
                hx, hz = tip(-0.010, 0.074); fx = -0.004 + (0.012 if sd > 0 else -0.010); y_ = sd * 0.024; b.lathe([(0.0055, 0.034), (0.0135, 0.056), (0.0190, hz + 0.012)][::1], body, 7, hx * 0.5 + fx * 0.5, y_, 0.0); b.tube([(hx * 0.4 + fx * 0.6, y_, 0.046), (fx - 0.006, y_, 0.022), (fx, y_, 0.004)], [0.0040, 0.0034, 0.0042], red, 5)
                for g, L in ((-26, 0.030), (0, 0.034), (28, 0.029), (178, 0.015)):
                    d = np.array([math.cos(math.radians(g)), math.sin(math.radians(g)), 0.0]); w = np.array([-d[1], d[0], 0.0]) * 0.0038; o = np.array([fx, y_, 0.0]); e = o + d * L + (0, 0, 0.0008); t_ = o + d * L * 0.45 + (0, 0, 0.0062); st = b._sid(); b.face((o - w, e, t_), red, None, 0.5, False, st); b.face((e, o + w, t_), red, None, 0.5, False, st); b.face((o + w, o - w, t_), red, None, 0.5, False, st)


# ==================================================================================================== rugs
def hang_rug(b, x0, x1, y, z, k, seed=0, drop=1.3, over=0.35, thick=0.14, n=None, sway=0.0, fringe=True):
    """Rug laid over a rail or wall at height z (its middle at y): long side to the street, short side behind, soft folds, a thickness along its edges, tassels."""
    m = KP.kilim(seed); m.dens = 1.35; w = x1 - x0; r = np.random.default_rng(seed); ph, p2 = r.uniform(0, 6, 2); n = n or max(6, int(round(w / 0.11))); tot = drop + over + 0.20; S_ = sorted({0.0, over * 0.5, over, over + 0.05, over + 0.10, over + 0.15, over + 0.20, over + 0.20 + drop * 0.12, over + 0.20 + drop * 0.33, over + 0.20 + drop * 0.55, over + 0.20 + drop * 0.78, tot}); N = len(S_) - 1

    def f(u, s0, gap=0.0):
        s_ = s0 - over; q = np.clip(s_ / drop, 0, 1); bulge = (0.020 * math.sin(u * 9.5 + ph) + 0.012 * math.sin(u * 21 + p2)) * (0.15 + 0.85 * q); xx = x0 + w * u + 0.012 * math.sin(s_ * 3 + ph) + 0.010 * (u - 0.5) * math.sin(s_ * 7)
        if s_ < 0: return (xx, y + thick + 0.022 - gap, z + s_)
        if s_ < 0.20: t = s_ / 0.20 * math.pi; return (xx, y + math.cos(t) * (thick + 0.018 - gap), z + 0.008 + math.sin(t) * 0.010 - gap * math.sin(t) * 0.8)
        return (xx, y - thick - 0.030 + bulge + gap, z - (s_ - 0.20))
    with b.moving(wind=(lambda p: sway * np.clip((z - p[2]) / drop, 0, 1)) if sway else 0.0):
        sid = b._sid(); P = [[f(i / n, s0) for i in range(n + 1)] for s0 in S_]
        for j in range(N):
            for i in range(n): va, vb = 1 - S_[j] / tot, 1 - S_[j + 1] / tot; b.face((P[j + 1][i], P[j + 1][i + 1], P[j][i + 1], P[j][i]), m, ((i / n, vb), ((i + 1) / n, vb), ((i + 1) / n, va), (i / n, va)), 0.5, False, sid)
        hem = KP.BL.setdefault('hem', S.flat('hem', '#8a5a3c', 0.95, 0.2, dirt=0.1))
        for u, fl in ((0.0, False), (1.0, True)):                              # the edge one looks at along the street: 12 mm of wool
            for j in range(N): a, c = f(u, S_[j]), f(u, S_[j + 1]); a2, c2 = f(u, S_[j], 0.013), f(u, S_[j + 1], 0.013); b.face((c2, c, a, a2), hem, rnd=0.5, flip=fl)
        if thick < 0.10:                                                        # on a thin rail one sees the back of the cloth
            with BB.own(b, 43):
                for j in range(N):
                    for i in range(n): u0, u1, va, vb = i / n, (i + 1) / n, 1 - S_[j] / tot, 1 - S_[j + 1] / tot; b.face((f(u1, S_[j + 1], 0.013), f(u0, S_[j + 1], 0.013), f(u0, S_[j], 0.013), f(u1, S_[j], 0.013)), m, ((u1, vb), (u0, vb), (u0, va), (u1, va)), 0.5, False, sid + 7)
        if fringe:
            for i in range(int(w / 0.042)): u = (0.02 + 0.042 * i) / w; q = f(min(u, 1), tot); dx = 0.006 * math.sin(i * 2.4); b.face(((q[0] - 0.005 + dx, q[1] - 0.006, q[2] - 0.075), (q[0] + 0.011 + dx, q[1] - 0.006, q[2] - 0.075), (q[0] + 0.013, q[1], q[2] + 0.004), (q[0] - 0.003, q[1], q[2] + 0.004)), k.rope)


# ==================================================================================================== vines
def vine_leaf(b, c, d, size, m, fine=False):
    """Leaf that hangs at c, tip towards d, face more or less to the camera; fine: with its five lobes (close to the lane)."""
    r = b.r; n = np.array([-0.45 + 0.8 * (r.random() - 0.5), -0.50 + 0.3 * (r.random() - 0.5), 0.60 + 0.7 * (r.random() - 0.5)]); leaf_at(b, c, d, n, size, size * 0.52, m, PALM if fine else LANCE, 0.28, 0.16)


def canopy(b, x0, x1, y0, y1, z, k, n=150, seed=0, size=0.15, grapes=8, sag=0.05, hang=0.30, fine=False):
    """Roof of vine leaves on a pergola: a dark body of twigs and shade, on it leaves in layers, shoots that hang over the edge, bunches of grapes below."""
    r = np.random.default_rng(seed); old, b.r = b.r, r
    try:
        nu, nv = max(4, int((x1 - x0) / 0.45)), max(3, int((y1 - y0) / 0.45)); J = r.uniform(-1, 1, (nv + 1, nu + 1, 3)); w, d = x1 - x0, y1 - y0

        def lay(u, v): i, j = int(round(u * nu)), int(round(v * nv)); e = min(u, 1 - u, v, 1 - v) * 2; q = J[j, i]; return (x0 + w * u + q[0] * 0.10, y0 + d * v + q[1] * 0.10, z + 0.06 + 0.05 * q[2] - (0.07 if e < 0.01 else 0) - sag * (1 - e))
        with BB.both(b, 0.004): b.sheet(lay, nu, nv, lush(HEART))
        if HULL.on:                                                        # a lumpy body for the net: ragged at the edge, some fields left open, clumps that hang down where the camera comes from
            mu, mv = max(4, int(round(w / 0.62))), max(4, int(round(d / 0.62))); Q = r.uniform(-1, 1, (mv + 1, mu + 1, 4)); net = body(0.12, 0.30, 1.0); sid = b._sid(); rim_ = lambda i, j: i in (0, mu) or j in (0, mv)
            P = {(i, j, t): (x0 - 0.02 + (w + 0.04) * i / mu + Q[j, i, 0] * 0.15, y0 - 0.02 + (d + 0.04) * j / mv + Q[j, i, 1] * 0.15, z + (0.17 + 0.09 * Q[j, i, 2] - (0.10 + 0.07 * Q[j, i, 3] if rim_(i, j) else 0) if t else 0.0 + 0.035 * Q[j, i, 2] - (0.05 + 0.05 * Q[j, i, 3] if rim_(i, j) else 0)) - sag) for i in range(mu + 1) for j in range(mv + 1) for t in (0, 1)}; X = lambda i, j, t: P[i, j, t]
            edge = [(i, j) for i in range(mu) for j in range(mv) if i in (0, mu - 1) or j in (0, mv - 1)]; gone = {edge[q] for q in r.choice(len(edge), max(2, len(edge) // 5), False)}; have = lambda i, j: 0 <= i < mu and 0 <= j < mv and (i, j) not in gone
            for i in range(mu):
                for j in range(mv):
                    if not have(i, j): continue
                    b.quad(X(i, j, 1), X(i + 1, j, 1), X(i + 1, j + 1, 1), X(i, j + 1, 1), net, smooth=sid); b.quad(X(i, j + 1, 0), X(i + 1, j + 1, 0), X(i + 1, j, 0), X(i, j, 0), net, smooth=sid)
                    for di, dj, p_, q_ in ((0, -1, (i, j), (i + 1, j)), (0, 1, (i + 1, j + 1), (i, j + 1)), (-1, 0, (i, j + 1), (i, j)), (1, 0, (i + 1, j), (i + 1, j + 1))):
                        if not have(i + di, j + dj): b.quad(X(*p_, 0), X(*q_, 0), X(*q_, 1), X(*p_, 1), net, smooth=sid)
            clump = body(0.10, 0.22, 1.2)
            for sd, t in ((0, 0.06), (0, 0.30), (0, 0.58), (0, 0.86), (1, 0.14), (1, 0.38), (1, 0.63), (1, 0.90), (2, 0.25), (2, 0.75)):
                R, h = r.uniform(0.15, 0.25), r.uniform(0.20, 0.42); c = np.array(((x0 - 0.02, y0 + d * t, 0), (x0 + w * t, y0 - 0.02, 0), (x1 + 0.02, y0 + d * t, 0))[sd], float) + (r.normal(0, 0.05), r.normal(0, 0.05), z + 0.02 - 0.3 * h); a0 = r.uniform(0, 6.28); sid = b._sid(); K = 6
                ring = [[c + np.array([math.cos(a0 + 2 * math.pi * k_ / K) * R * f * r.uniform(0.78, 1.22), math.sin(a0 + 2 * math.pi * k_ / K) * R * f * r.uniform(0.78, 1.22), e_ * h + r.normal(0, 0.02)]) for k_ in range(K)] for f, e_ in ((1.0, 0.22), (0.66, -0.42))]; top, low = c + (0, 0, 0.5 * h), c + (r.normal(0, 0.03), r.normal(0, 0.03), -h)
                for k_ in range(K): q_ = (k_ + 1) % K; b.face((low, ring[1][q_], ring[1][k_]), clump, ((0, 0), (1, 0), (1, 1)), None, False, sid); b.quad(ring[1][k_], ring[1][q_], ring[0][q_], ring[0][k_], clump, smooth=sid); b.face((ring[0][k_], ring[0][q_], top), clump, ((0, 0), (1, 0), (1, 1)), None, False, sid)
                for i in range(20): v = unit(r.normal(0, 1, 3) - (0, 0, 0.25)); leaf_at(b, c + v * (R * 0.92, R * 0.92, h * 0.80), v * (0.5, 0.5, 0.2) + (0, 0, -0.75) + r.normal(0, 0.2, 3), v + CAM * 0.3 + r.normal(0, 0.2, 3), size * (0.75 + 0.45 * r.random()), size * 0.5, VLEAF[int(r.random() < 0.3)] if i % 7 == 0 else lush(VLEAF[int(r.random() < 0.3)]), PALM_ if i % 7 == 0 else PALM, 0.26, 0.16)
        with b.moving(wind=0.25):
            for i in range(n):
                e = i / n; u, v = (0.5 + 0.55 * (r.random() * 2 - 1)), (0.5 + 0.55 * (r.random() * 2 - 1)); x, y = x0 + w * u, y0 + d * v; out = np.array([2 * u - 1, 2 * v - 1, 0.0]); m = VLEAF[int(r.random() < 0.30)]; s = size * (0.72 + 0.55 * r.random()); c = (x, y, z + 0.09 + 0.10 * r.random() - sag * (abs(out[0]) + abs(out[1])) * 0.5); leaf_at(b, c, out * 0.6 + r.normal(0, 0.6, 3) * (1, 1, 0.25) + np.array([0, 0, -0.22]), np.array([-0.38, -0.12, 0.85]) + r.normal(0, 0.30, 3), s, s * 0.53, m if i % 12 == 0 else lush(m), PALM if fine or HULL.on and i % 12 else PALM_, 0.26, 0.20)
            for i in range(int(n * hang)):                                          # over the edges
                t = r.random(); sd = r.choice(4, p=(0.38, 0.34, 0.14, 0.14)); x, y, o = ((x0 - 0.03, y0 + d * t, (-1, 0, 0)), (x0 + w * t, y0 - 0.03, (0, -1, 0)), (x1 + 0.03, y0 + d * t, (1, 0, 0)), (x0 + w * t, y1 + 0.03, (0, 1, 0)))[sd]; o = np.array(o, float); q = r.random() ** 1.6 * 0.42; s = size * (0.65 + 0.5 * r.random()); leaf_at(b, (x + r.normal(0, 0.03), y + r.normal(0, 0.03), z + 0.04 - q), np.array([0, 0, -1.0]) + o * 0.45 + r.normal(0, 0.30, 3), o * 0.9 + CAM * 0.5 + r.normal(0, 0.25, 3), s, s * 0.53, VLEAF[int(r.random() < 0.35)], PALM if fine else PALM_, 0.26, 0.12)
            for i in range(grapes): KP.bunch(b, np.array([x0 + w * (0.08 + 0.84 * r.random()), y0 + d * (0.06 + 0.7 * r.random()), z - 0.12 - 0.08 * r.random()]), 1.0 + 0.4 * r.random(), KP.GRAPE[int(r.random() < 0.35)], r)
    finally: b.r = old


def grapes(b, c, s, m, r):
    """Bunch of grapes: single berries in the picture, a pointed body in the net."""
    h = 0.25 * s; b.lathe([(0, -0.86 * h), (0.030 * s, -0.66 * h), (0.066 * s, -0.10 * h), (0.050 * s, 0.10 * h), (0, 0.17 * h)], body(0.03, 0.09, 1.2), 6, *c)
    for i in range(46):
        t = i / 46; R = (0.058 * (1 - t) ** 0.7 + 0.006) * s; a = i * GOLD; q = 0.0125 * s; p = c + np.array([math.cos(a) * R, math.sin(a) * R, 0.10 * h - t * 0.92 * h]) + r.normal(0, 0.003, 3); b.lathe([(0, -q), (q * 0.87, -q * 0.5), (q * 0.87, q * 0.5), (0, q)], lush(m), 6, *p)


# ==================================================================================================== stone heads, coping
def knob(b, x, y, z, m, s=1.0, n=10):
    """Turned stone head of a post: ring, neck, onion."""
    if n >= 9:                                                             # beside the rider: really round
        P = _way([(0.080, 0.0, 0, 0), (0.092, 0.012, 0, 0), (0.090, 0.026, 0, 0), (0.066, 0.040, 0, 0), (0.054, 0.052, 0, 0), (0.072, 0.074, 0, 0), (0.094, 0.104, 0, 0), (0.102, 0.136, 0, 0), (0.092, 0.170, 0, 0), (0.066, 0.200, 0, 0), (0.036, 0.222, 0, 0), (0.018, 0.246, 0, 0), (0.0, 0.272, 0, 0)], 22)[0]; b.lathe([(max(0.0, r) * s, h * s) for r, h in P[:-1, :2]] + [(0, 0.272 * s)], keen(m, 0.55), 20, x, y, z)
    else: b.lathe([(r * s, h * s) for r, h in ((0.060, 0.02), (0.102, 0.125), (0.074, 0.192), (0, 0.262))], m, n, x, y, z)


def coping(b, x0, x1, y0, y1, z0, z1, k, stone=1.05, c=0.022, seed=3):
    """Cover stones of a parapet, one by one: each a hair higher or lower, with worn edges."""
    n = max(1, int(round((x1 - x0) / stone))); r = np.random.default_rng(seed); E = [x0 + (x1 - x0) * (i + (0 if i in (0, n) else r.uniform(-0.14, 0.14))) / n for i in range(n + 1)]
    for i in range(n): d = r.uniform(-0.004, 0.005); q = r.uniform(-0.006, 0.006); b.slab(E[i] + (0.003 if i else 0), E[i + 1] - (0.003 if i < n - 1 else 0), y0 + q, y1 + q, z0, z1 + d, k.trim, c, '')


# ==================================================================================================== flat roofs
ROOFS = {'lime': ('#ddd0b4', '#c6b48e'), 'earth': ('#c4a678', '#a98a5e'), 'cement': ('#bdb5a6', '#a0978a'), 'slabs': ('#d6c6a2', '#bfa980'), 'red': ('#bb8562', '#a4704f')}


def roofing(name, seed, kind, box, patches=(), wet=(), path=(), slab=0.80, tint=0.45):
    """Roof one looks down on: lime, stamped earth, cement or slabs; cracks (some mended), patches, traces of water to the spouts, a trodden path, dust and moss along the walls.
    box: x0, x1, y0, y1; patches: (x0, x1, y0, y1, tone −1 … 1); wet, path: (xa, ya, xb, yb, half width)."""
    A, B_ = (C(v) for v in ROOFS[kind]); x0, x1, y0, y1 = box; P = np.array([lin(v) for v in ('#d9c7a0', '#c7b18a', '#e2d3b0', '#bca57e', '#cdb890', '#d3c3a4')])

    def seg(q, a, c, d, e): p = np.stack([q.P[:, 0] - a, q.P[:, 1] - c], 1); v = np.array([d - a, e - c]); t = np.clip(p @ v / (v @ v), 0, 1); return np.hypot(*(p - t[:, None] * v).T), t

    def f(q):
        s = seed * 61 + 5; x, y = q.P[:, 0], q.P[:, 1]; big = q.fbm(0.55, 4, 0.6, s); mid = q.fbm(1.9, 4, 0.62, s + 1); n = q.fbm(7, 4, 0.62, s + 2); fine = q.fbm(40, 3, 0.6, s + 3); de = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y)); w = np.stack([q.fbm(1.6, 3, 0.6, s + j) for j in (4, 5, 6)], 1) - 0.5
        c = mix(np.broadcast_to(A, (q.n, 3)), B_, step(big * 0.6 + mid * 0.4, 0.38, 0.64)); c = sc(c, (0.82 + 0.34 * n) * (0.94 + 0.12 * fine)); h = n * 0.006 + fine * 0.001
        if kind == 'slabs':
            d, r, _, _ = courses(x + w[:, 0] * 0.06, y + w[:, 1] * 0.06, slab * 1.35, slab, 0.022, 0.55, None, s); d = d + (n - 0.55) * 0.02; m = step(d, -0.002, 0.012); r2 = rand((r * 9999).astype(int), seed=s); c = sc(P[(r * len(P) * 0.999).astype(int)], (0.78 + 0.40 * r2) * (0.82 + 0.34 * n) * (0.95 + 0.1 * fine)); c = mix(c, sc(C('#85704e'), 0.6 + 0.6 * n), (1 - m) * 0.9); h = m * 0.010 + (r2 - 0.5) * 0.008 + n * 0.004
        else:
            _, e, r, _ = cells(q.P + w * 0.9, 1.55, 0.9, s + 7); on = step(mid, 0.36, 0.48); old = (r > 0.62); c = mix(c, C('#e4dac4') * (0.95 + 0.1 * n)[:, None], step(e, 0.085, 0.055) * on * old * 0.75); k = step(e, 0.022, 0.008) * on; c = sc(c, 1 - 0.55 * k * (1 - 0.75 * old)); h = h - 0.004 * k; arc = 0.5 + 0.5 * np.sin(np.hypot(x - np.floor(x / 1.7) * 1.7 - 0.85, y - np.floor(y / 1.7) * 1.7 + 0.5) * 38 + 5 * mid); c = sc(c, 0.96 + 0.07 * arc)
        for i, (a, c_, d, e, t) in enumerate(patches): v = np.minimum(np.minimum(x - a, c_ - x), np.minimum(y - d, e - y)) + (mid - 0.5) * 0.22 + (n - 0.5) * 0.06; g = step(v, 0.0, 0.03); tone_ = sc(np.broadcast_to(C('#d5ccb9') if t > 0 else C('#9d9384'), (q.n, 3)), (0.86 + 0.28 * n) * (0.96 + 0.08 * fine)); c = mix(c, tone_, g * min(1, abs(t)) * 0.9); rim = bump(v - 0.01, 0.035); c = sc(c, 1 - 0.28 * rim); h = h + 0.006 * g
        for L in path: d, _ = seg(q, *L[:4]); c = mix(c, S.sat(c, 0.75, 1.14), step(d + (mid - 0.5) * 0.35, L[4], L[4] * 0.35) * 0.75)
        for L in wet: d, t = seg(q, *L[:4]); g = step(d + (mid - 0.5) * 0.30, L[4] * (1.25 - 0.5 * t), L[4] * 0.25); c = c * mix(1.0, C('#8b7d63'), g * (0.35 + 0.45 * t)); c = mix(c, sc(C('#7d7f58'), 0.6 + 0.6 * n), g * step(n, 0.52, 0.70) * 0.4 * t)
        g = step(de + (mid - 0.5) * 0.7, 0.60, 0.04); c = c * mix(1.0, C('#97825f'), g * 0.62); mo = step(de + (n - 0.5) * 0.35, 0.20, 0.02) * step(mid, 0.48, 0.62); c = mix(c, sc(C('#7e8152'), 0.55 + 0.7 * n), mo * 0.6); d = step(q.ao, 0.12, 0.85) * 0.55; c = c * mix(1.0, C('#a08a68'), d); return dict(c=c, h=h, paint=tint, rough=0.92)
    return Mat(name, f, avg=(A + B_) * 0.44, rough=0.92, spec=0.2)


def roller(b, x, y, z, k, rot=0, L=0.80, r=0.17):
    """Loğ: the stone that rolls an earthen roof tight after rain, with its wooden fork."""
    with b.at(x=x, y=y, z=z, rot=rot):
        N = 12; sid = b._sid(); A = [(r * math.cos(t), r * math.sin(t)) for t in np.arange(N) * 2 * math.pi / N]
        for i in range(N): (p, q), (u, v) = A[i], A[(i + 1) % N]; b.face(((-L / 2, u, r + v), (-L / 2, p, r + q), (L / 2, p, r + q), (L / 2, u, r + v)), k.smooth, rnd=0.4, smooth=sid)
        b.face([(-L / 2, p, r + q) for p, q in A][::-1], k.smooth, rnd=0.6); b.face([(L / 2, p, r + q) for p, q in A], k.smooth, rnd=0.6)
        for s in (-1, 1): b.tube([(s * (L / 2 - 0.02), 0, r), (s * (L / 2 + 0.07), 0, r), (s * (L / 2 + 0.05), -0.45, r + 0.10), (s * 0.05, -1.02, 0.05)], 0.022, k.pole, 5)


HEAPS = {'pepper': ('#a81c14', '#d1351f', '#8c1712', '#c22a1a'), 'apricot': ('#e08a2c', '#efa544', '#cf7420', '#e7983a'), 'bulgur': ('#d9ab55', '#e6c074', '#cc9a45', '#dfb566'), 'mint': ('#5f7a35', '#7f9648', '#4f6a2d', '#6c8840'), 'grape': ('#4a2438', '#6a3247', '#3d1d2f', '#7d4a3e'), 'eggplant': ('#3a2036', '#523049', '#2f1a2c', '#6b4a3a')}


def heap(kind):
    key = 'heap_' + kind
    if key in KP.BL: return KP.BL[key]
    P = np.array([lin(v) for v in HEAPS[kind]]); sz = {'bulgur': 0.03, 'mint': 0.05, 'grape': 0.035}.get(kind, 0.075)

    def f(q): d, e, r, _ = cells(q.P * np.array([[1, 1.6, 1]], np.float32) if kind == 'pepper' else q.P, sz, 0.95, 21); r2 = rand((r * 99991).astype(int), seed=4); c = sc(P[(r * len(P) * 0.9999).astype(int)], (0.72 + 0.55 * r2) * (1.18 - 0.75 * np.clip(d / (sz * 0.75), 0, 1))); c = sc(c, 1 - 0.55 * step(e, sz * 0.10, 0.0)); return dict(c=c, h=(1 - np.clip(d / sz, 0, 1)) * 0.02, rough=0.6)
    m = Mat(key, f, avg=P.mean(0) * 0.8, rough=0.6, spec=0.25); KP.BL[key] = m; return m


def drying(b, x, y, z, w, d, kind, k, rot=0, seed=0, cloth_=None, pieces=8):
    """What the summer dries on the roof: a cloth with peppers, apricots, bulgur, mint or grapes, single pieces along the edge."""
    r = np.random.default_rng(seed + 50); m = cloth_ or KP.BL.setdefault('drycloth', S.cloth('drycloth', '#e9e2d2', '#d8cfba', 'check', 9, soft=0.0)); J = r.uniform(-1, 1, (5, 6, 3)); H_ = r.uniform(0.3, 1.0, (6, 7))
    with b.at(x=x, y=y, z=z, rot=rot):
        b.sheet(lambda u, v: (w * (u - 0.5) + 0.03 * J[int(round(v * 4)), int(round(u * 5)), 0], d * (v - 0.5) + 0.03 * J[int(round(v * 4)), int(round(u * 5)), 1], 0.030 + (0.018 * abs(J[int(round(v * 4)), int(round(u * 5)), 2]) if 0 < u < 1 and 0 < v < 1 else -0.026 if (round(u * 5) + round(v * 4)) % 2 else 0.0)), 5, 4, m)
        a, c = w * 0.80, d * 0.78
        def hill(u, v): i, j = int(round(u * 6)), int(round(v * 5)); e = min(u, 1 - u, v, 1 - v); q = H_[j, i]; return (a * (u - 0.5) * (1 + 0.05 * (q - 0.6)), c * (v - 0.5) * (1 + 0.06 * (q - 0.6)), 0.052 + (0.0 if e < 0.01 else 0.018 + 0.038 * q))
        b.sheet(hill, 6, 5, heap(kind)); hm = heap(kind)
        for i in range(pieces): t = r.random() * 6.283; px, py = 0.5 * a * math.cos(t) * r.uniform(0.86, 1.13), 0.5 * c * math.sin(t) * r.uniform(0.86, 1.13); q = 0.045 if kind in ('pepper', 'eggplant') else 0.022; b.blob(px, py, 0.062, q * 1.4, q * 0.8, q * 0.7, hm, i, 0.2, 4, 3)


def strings(b, p, q, z, k, kind='pepper', n=7, L=0.75):
    """Dried peppers or aubergines threaded on strings that hang from a pole between p and q."""
    p, q = np.asarray(p, float), np.asarray(q, float); b.tube([(*p, z), (*q, z)], 0.022, k.pole, 5); m = heap(kind)
    for e in (p, q): b.tube([(*e, z - 1.75), (*e, z + 0.05)], 0.028, k.pole, 5)
    for i in range(n): c = p + (q - p) * (i + 0.6) / (n + 0.2); l = L * (0.75 + 0.35 * ((i * 5) % 4) / 3); b.lathe([(0, -l), (0.055, -l * 0.90), (0.042, -l * 0.60), (0.060, -l * 0.30), (0, 0.02)], m, 5, c[0], c[1], z)


def solar(b, x, y, z, k, rot=0, w=1.75):
    """Solar water heater of every roof in the country: a tilted glass panel with its frame, the white tank above it, pipes."""
    pan = KP.BL.setdefault('solarp', Mat('solarp', lambda q: (lambda u, v, n: dict(c=sc(mix(np.broadcast_to(C('#1d2b3f'), (q.n, 3)), C('#3d5674'), step(np.abs(u * 11 % 1 - 0.5), 0.40, 0.46)), 0.75 + 0.5 * n + 0.45 * v), h=np.zeros(q.n, np.float32), rough=0.16))(q.uv[:, 0], q.uv[:, 1], q.fbm(1.2, 3, 0.6, 5)), avg=C('#24344a'), rough=0.16, spec=0.9)); alu = k.zinc; wh = KP.BL.setdefault('boiler', S.flat('boiler', '#e6e3da', 0.40, 0.08, dirt=0.35))
    with b.at(x=x, y=y, z=z, rot=rot):
        t0, t1, h0, h1 = -0.95, 0.65, 0.22, 1.18
        for i in range(2): a, c = -w / 2 + i * w / 2 + 0.02, -w / 2 + (i + 1) * w / 2 - 0.02; b.face(((a + 0.03, t0 + 0.03, h0 + 0.028), (c - 0.03, t0 + 0.03, h0 + 0.028), (c - 0.03, t1 - 0.03, h1 + 0.004), (a + 0.03, t1 - 0.03, h1 + 0.004)), pan, ((0, 0), (1, 0), (1, 1), (0, 1))); [b.prism([(t0, h0 - 0.05), (t1, h1 - 0.05), (t1, h1 + 0.02), (t0, h0 + 0.02)][::-1] if False else [(t0, h0 - 0.05), (t1, h1 - 0.05), (t1, h1 + 0.02), (t0, h0 + 0.02)], e, e + 0.03, alu, 'x') for e in (a, c - 0.03)]
        b.face(((-w / 2, t0, h0 - 0.05), (w / 2, t0, h0 - 0.05), (w / 2, t0, h0 + 0.02), (-w / 2, t0, h0 + 0.02)), alu); b.face(((w / 2, t1, h1 - 0.05), (-w / 2, t1, h1 - 0.05), (-w / 2, t1, h1 + 0.02), (w / 2, t1, h1 + 0.02)), alu); b.face(((-w / 2, t1, h1 - 0.05), (w / 2, t1, h1 - 0.05), (w / 2, t0, h0 - 0.05), (-w / 2, t0, h0 - 0.05)), alu)
        with b.at(x=-w / 2 - 0.02, y=t1 + 0.10, z=h1 + 0.30, ry=90): b.lathe([(0, 0), (0.17, 0.0), (0.235, 0.05), (0.235, w - 0.01), (0.17, w + 0.04), (0, w + 0.04)], wh, 12)
        for sx in (-1, 1): b.tube([(sx * (w / 2 - 0.15), t1 + 0.10, 0), (sx * (w / 2 - 0.15), t1 + 0.10, h1 + 0.12)], 0.020, alu, 4); b.tube([(sx * (w / 2 - 0.15), t0 + 0.05, 0), (sx * (w / 2 - 0.15), t0 + 0.05, h0)], 0.018, alu, 4); b.tube([(sx * (w / 2 - 0.15), t0 + 0.05, 0.02), (sx * (w / 2 - 0.15), t1 + 0.10, 0.62)], 0.015, alu, 3)
        b.tube([(w / 2 + 0.05, t1 + 0.10, h1 + 0.30), (w / 2 + 0.16, t1 + 0.10, h1 + 0.20), (w / 2 + 0.16, t1 + 0.12, 0.04), (w / 2 + 0.16, t1 + 1.2, 0.04)], 0.020, k.zinc, 5)


def aerial(b, x, y, z, k, h=2.1, rot=20):
    """Television aerial on a leaning pole."""
    b.tube([(x, y, z), (x + 0.05, y, z + h)], 0.018, k.zinc, 4)
    with b.at(x=x + 0.05, y=y, z=z + h - 0.12, rot=rot):
        b.tube([(-0.55, 0, 0), (0.62, 0, 0.02)], 0.011, k.zinc, 3)
        for i, L in enumerate((0.36, 0.30, 0.27, 0.24, 0.21)): b.tube([(-0.5 + 0.26 * i, -L, 0.005), (-0.5 + 0.26 * i, L, 0.005)], 0.007, k.zinc, 3)


def stairhead(b, x0, x1, y0, y1, z, h, k, side='l', dome_=False, color='#3f86a5', roof=None):
    """Little house where the stairs reach the roof: thick walls, a plank door on one side ('l' looks back up the lane, 'r' down it, 'f' to the lane), a sloping lid of slabs."""
    door = KP.paint(color, None, 0.45); D, w = y1 - y0, x1 - x0
    for s, at, n in (('l', dict(x=x0, y=y1, rot=-90), D), ('r', dict(x=x1, y=y0, rot=90), D), ('f', dict(x=x0, y=y0, rot=0), w), ('b', dict(x=x1, y=y1, rot=180), w)):
        with b.at(z=z, **at):
            if s == side:
                a = n * 0.5 - 0.40; b.awall(0, n, 0, h, 0, [(a, a + 0.80, 0.0, 1.78, 0.0, None, 0.12)], k.side, 0.12, k.smooth); b.face(((a, 0.10, 0), (a + 0.80, 0.10, 0), (a + 0.80, 0.10, 1.78), (a, 0.10, 1.78)), door, ((0, 0), (1, 0), (1, 1), (0, 1))); b.slab(a - 0.14, a + 0.94, -0.045, 0.02, 1.78, 1.98, k.trim, 0.015)
                for zz in (0.35, 1.35): b.box(a + 0.03, a + 0.77, 0.075, 0.10, zz, zz + 0.09, door, 'b')
                b.slab(a - 0.10, a + 0.90, -0.24, 0.0, 0, 0.09, k.step, 0.015)
            else: b.awall(0, n, 0, h, 0, [], k.side)
    o = 0.09; b.slab(x0 - o, x1 + o, y0 - o, y1 + o, z + h, z + h + 0.11, k.trim, 0.02, '')
    if dome_: KP.dome(b, (x0 + x1) / 2, (y0 + y1) / 2, z + h + 0.11, min(w, D) * 0.46, k)
    else: b.quad((x0 + 0.02, y0 + 0.02, z + h + 0.114), (x1 - 0.02, y0 + 0.02, z + h + 0.114), (x1 - 0.02, y1 - 0.02, z + h + 0.114), (x0 + 0.02, y1 - 0.02, z + h + 0.114), roof or k.roof)


def sheets(b, p, q, z, k, seed=0, wind=0.30):
    """Line of bed sheets and pillow cases between two poles: big light cloths with folds."""
    p, q = np.asarray(p, float), np.asarray(q, float); r = np.random.default_rng(seed + 70); L = float(np.hypot(*(q - p))); d = (q - p) / L; nrm = np.array([d[1], -d[0]])
    for e in (p, q): b.tube([(*e, z - 1.85), (*e, z + 0.06)], 0.027, k.pole, 5)
    sagz = lambda t: z - 0.10 * 4 * t * (1 - t); b.tube([(*(p + (q - p) * t), sagz(t)) for t in np.linspace(0, 1, 5)], 0.006, k.white, 3); s = 0.12; M = [KP.BL.setdefault('sheet0', S.cloth('sheet0', '#f1ede4', '#e2dccd', 'plain' if False else 'stripe', 26, soft=0.35)), KP.BL.setdefault('sheet1', S.cloth('sheet1', '#e9e4d8', '#b9c8d6', 'stripe', 9, soft=0.35)), KP.BL.setdefault('sheet2', S.cloth('sheet2', '#f0e4d6', '#c9685a', 'floral', 7, soft=0.35)), KP.fabric(4)]; i = seed
    with b.moving(wind=lambda v: wind * float(np.clip((z - v[2]) / 1.3, 0, 1))):
        while s < L - 0.45:
            w = min(L - 0.10 - s, (1.35, 0.55, 1.05, 0.62)[i % 4]); h = (1.25, 0.70, 1.10, 0.80)[i % 4]; m = M[i % 4]; ph = r.uniform(0, 6); nu = max(4, int(w / 0.17))
            def f(u, v, s=s, w=w, h=h, ph=ph): t = s + w * u; c = p + d * t; o = (0.035 + 0.05 * (1 - v)) * math.sin(u * w * 13 + ph) + 0.10 * (1 - v) ** 1.5; return (c[0] + nrm[0] * o, c[1] + nrm[1] * o, sagz(t / L) - h * (1 - v) + 0.02 * math.sin(u * 5 + ph) * (1 - v))
            with BB.both(b, 0.004): b.sheet(f, nu, 4, m)
            s += w + 0.09; i += 1


def quilt(b, x0, x1, y, z0, z1, k, seed=0):
    """Bedding hung out over a parapet: thick, soft, rounded at the edge."""
    m = KP.fabric(seed); w = x1 - x0; r = np.random.default_rng(seed); ph = r.uniform(0, 6)
    def f(u, v): a = math.pi * np.clip((v - 0.12) / 0.30, 0, 1); q = 0.03 * math.sin(u * 8 + ph); return (x0 + w * u, y - 0.20 * math.cos(a) + (q if v < 0.12 else 0), (z0 + (z1 - z0) * v / 0.12 if v < 0.12 else z1 + 0.10 * math.sin(a) + 0.02 * math.sin(u * 9 + ph)) if v < 0.42 else z1 - (z1 - z0) * 0.7 * (v - 0.42) / 0.58)
    b.sheet(f, max(5, int(w / 0.2)), 12, m)


def crate(b, x, y, z, k, w=0.55, d=0.36, h=0.30, rot=0, fill=None):
    """Slatted fruit crate."""
    with b.at(x=x, y=y, z=z, rot=rot):
        for i in range(3): q = h * (i + 0.12) / 3; b.box(-w / 2, w / 2, -d / 2, d / 2, q, q + h * 0.25, k.beam, 'u' if i < 2 else 'tu')
        b.quad((-w / 2 + 0.01, -d / 2 + 0.01, h * 0.955), (w / 2 - 0.01, -d / 2 + 0.01, h * 0.955), (w / 2 - 0.01, d / 2 - 0.01, h * 0.955), (-w / 2 + 0.01, d / 2 - 0.01, h * 0.955), fill or KP.BL.setdefault('crin', S.flat('crin', '#4b3422', 0.95, dirt=0)))


# ==================================================================================================== domes
def dome_stone(k, x, y, z, r, h, seed=0):
    """Rings of cut stone that get narrower towards the top, dark in the joints, streaks below, lichen above."""
    P = np.array([lin(c) for c in KP.PALE]); row = 0.23

    def f(q):
        dx, dy = q.P[:, 0] - x, q.P[:, 1] - y; a = np.arctan2(dy, dx) / (2 * math.pi) + 0.5; t = np.arctan2((q.P[:, 2] - z) * r / h, np.hypot(dx, dy)); s = t * r / row; i = np.floor(s); cnt = np.maximum(5, np.round(2 * math.pi * r * np.cos(np.clip((i + 0.5) * row / r, 0, 1.45)) / 0.44)); u = a * cnt + 0.5 * (i % 2) + 0.31 * i; j = np.floor(u); w = 2 * math.pi * r * np.cos(np.clip(t, 0, 1.45)) / cnt
        d = np.minimum(np.minimum(s - i, 1 - s + i) * row, np.minimum(u - j, 1 - u + j) * w); id_ = (i * 131 + (j % cnt) * 17 + seed * 7).astype(int); r1, r2 = rand(id_, seed=3), rand(id_, seed=4); n = q.fbm(6, 4, 0.62, 31 + seed); fine = q.fbm(42, 3, 0.6, 32); m = step(d + (n - 0.5) * 0.012, 0.001, 0.013); c = sc(P[(r1 * len(P) * 0.999).astype(int)], (0.80 + 0.34 * r2) * (0.84 + 0.30 * n) * (0.95 + 0.10 * fine))
        c = mix(c, sc(C('#8d7650'), 0.6 + 0.5 * n), (1 - m) * 0.9); st = q.fbm(1.0, 3, 0.6, 33, stretch=(6, 6, 0.8)) if False else q.fbm(2.2, 4, 0.62, 33); c = c * mix(1.0, C('#a08c6a'), step(st + 0.35 * (1 - np.clip(t, 0, 1)), 0.62, 0.95) * 0.7); c = mix(c, sc(C('#8b8a68'), 0.6 + 0.6 * n), step(st, 0.60, 0.76) * step(t, 0.7, 1.2) * 0.5); return dict(c=c, h=m * 0.012 + (r2 - 0.5) * 0.010 + n * 0.004, paint=0.7, rough=0.88)
    return Mat(f'dst{k.seed}_{int(x * 10)}_{int(y * 10)}_{int(z * 10)}', f, avg=P.mean(0) * 0.9, rough=0.88, spec=0.22)


def dome(b, x, y, z, r, k, h=None, n=16, m=None, tip=True, drum=0.18, slices=0, lights_=0):
    """Dome of cut stone on a drum with a moulding; slices: folded like the domes of the old schools; lights_: small arched windows in a higher drum."""
    h = h or r * 0.62; b.lathe([(r * 1.07, 0), (r * 1.07, drum * 0.62), (r * 1.12, drum * 0.74), (r * 1.13, drum * 0.98), (r * 0.98, drum + 0.03)], k.trim if not lights_ else k.smooth, max(n, 16), x, y, z); z0 = z + drum + 0.02; m = m or dome_stone(k, x, y, z0, r, h, k.seed)
    if lights_:
        for i in range(lights_):
            a = 360 / lights_ * i + 11
            with b.at(x=x, y=y, z=z, rot=a): w = r * 0.16; R = r * 1.072; hh = drum * 0.52; p = KP.arch_pts(-w, w, hh * 0.72, w, 6); b.face([(-w, -R, 0.10), (w, -R, 0.10)] + [(q[0], -R, q[1] + 0.02) for q in p[::-1]], k.black); b.box(-w - 0.05, w + 0.05, -R - 0.05, -R + 0.02, 0.03, 0.10, k.trim, 'b')
    T = np.linspace(0.0, math.pi / 2, 7)
    if slices:
        N = slices * 2; A = np.arange(N) * 2 * math.pi / N + 0.13
        for g in range(slices):
            sid = b._sid(); rr = lambda j, t: (r * 0.985 if j % 2 == 0 else r * 1.055) * math.cos(t); pt = lambda j, t: (x + rr(j, t) * math.cos(A[j % N]), y + rr(j, t) * math.sin(A[j % N]), z0 + h * math.sin(t) * (1.0 if j % 2 else 0.985))
            for j in (2 * g, 2 * g + 1):
                for i in range(5): b.quad(pt(j, T[i]), pt(j + 1, T[i]), pt(j + 1, T[i + 1]), pt(j, T[i + 1]), m, 0.5, sid)
                b.face((pt(j, T[5]), pt(j + 1, T[5]), (x, y, z0 + h)), m, rnd=0.5, smooth=sid)
    else: b.lathe([(r * 0.985 * math.cos(t), h * math.sin(t)) if t < 1.57 else (0, h) for t in T], m, n, x, y, z0)
    if tip: q = min(1.0, r / 1.2); b.lathe([(0.11 * q, -0.02), (0.06 * q, 0.05), (0.095 * q, 0.10), (0.10 * q, 0.15), (0.05 * q, 0.21), (0.022 * q, 0.25), (0.045 * q, 0.31), (0.012 * q, 0.37), (0.0, 0.52 * q)], k.smooth, 9, x, y, z0 + h)


# ==================================================================================================== what makes a bare roof a place where people live
def rim(b, w, D, z, k, sides='rb', h=0.30, t=0.24, x0=0.0, y0=0.0, seed=1):
    """Low wall along the edges of a flat roof (r right, b back, l left): rough stones, single cover stones of uneven height, a gap for the water."""
    r = np.random.default_rng(seed + 300)
    for s in sides:
        m = {'r': dict(x=w, y=y0, rot=90), 'b': dict(x=w, y=D, rot=180), 'l': dict(x=x0, y=D, rot=-90)}[s]; L = D - y0 if s in 'rl' else w - x0; n = max(2, int(round(L / 0.85)))
        with b.at(z=z, **m):
            b.box(0, L, 0.0, t, 0, h - 0.07, k.side, 'u')
            for i in range(n): a, c = L * i / n, L * (i + 1) / n; d = r.uniform(-0.010, 0.012); q = r.uniform(-0.012, 0.012); b.slab(a + 0.004, c - 0.004, -0.045 + q, t + 0.045 + q, h - 0.07, h + d, k.trim, 0.022, '')


def loft(b, x, y, z, k, rot=0, w=1.9, d=1.1, h=1.55, color='#5f93a0', seed=0):
    """Dovecote of planks on short legs, as breeders have on their roofs: doors with round holes, landing boards, a lid of sheet iron with stones on it, wire front."""
    m = KP.paint(color, None, 0.6); r = np.random.default_rng(seed + 9); dk = KP.BL.setdefault('loftin', S.flat('loftin', '#33261b', 0.95, dirt=0))
    with b.at(x=x, y=y, z=z, rot=rot):
        for sx in (-1, 1):
            for sy in (-1, 1): b.box(sx * (w / 2 - 0.08) - 0.04, sx * (w / 2 - 0.08) + 0.04, sy * (d / 2 - 0.08) - 0.04, sy * (d / 2 - 0.08) + 0.04, 0, 0.32, k.beam, 'tu')
        b.box(-w / 2, w / 2, -d / 2, d / 2, 0.30, h, m, ''); q = 0.09; b.box(-w / 2 - q, w / 2 + q, -d / 2 - 0.20, d / 2 + q, h, h + 0.035, k.zinc)
        for fx in (-w / 2 + 0.10, 0.06):                                            # two doors with frames, three holes each
            fw = w / 2 - 0.16
            for zz in (0.36, h - 0.14): b.box(fx, fx + fw, -d / 2 - 0.03, -d / 2, zz, zz + 0.06, k.white, 'b')
            for xx in (fx, fx + fw - 0.06): b.box(xx, xx + 0.06, -d / 2 - 0.03, -d / 2, 0.36, h - 0.08, k.white, 'b')
            for j, (cx, cz) in enumerate(((fx + fw * 0.30, 0.66), (fx + fw * 0.70, 0.66), (fx + fw * 0.50, 1.08))): b.face([(cx + 0.085 * math.cos(t), -d / 2 - 0.006, cz + 0.085 * math.sin(t)) for t in np.arange(10) * 0.6283], dk); b.box(cx - 0.13, cx + 0.13, -d / 2 - 0.15, -d / 2, cz - 0.125, cz - 0.10, k.beam, '')
        for sx, sg in ((w / 2, 1), (-w / 2, -1)):
            for i in range(3): b.box(min(sx, sx + sg * 0.025), max(sx, sx + sg * 0.025), -d / 2 + 0.02, d / 2 - 0.02, 0.45 + 0.42 * i, 0.52 + 0.42 * i, k.beam, 'l' if sg > 0 else 'r')
        for i in range(3): b.blob(-w / 2 + 0.3 + i * w / 3, r.uniform(-0.2, 0.2), h + 0.085, 0.13, 0.10, 0.06, k.smooth, i, 0.25, 6, 4)
        for px, pz, a, c in ((-0.55, h + 0.035, 200, True), (0.35, h + 0.035, 30, True), (0.72, h + 0.035, 160, False)): pigeon(b, px, -d / 2 - 0.05, pz, a, 1.0, c)


def grille_window(b, x, z, w, h, k, **kw): return KP.arched(b, x, z, w, h, 0, k, KP.arch_pts, **kw)


def right_wall(b, w, D, holes_, k, zs=(), spouts=(), pipe=None, cable=True, roof_z=None):
    """Frame for the wall that looks down the lane (x = w; x runs from the street to the back). holes_: function that builds the windows and returns their holes."""
    import kit_mardin_left as W
    with b.at(x=w, y=0, rot=90):
        R = list(holes_())
        for z in zs: KP.string(b, 0, D, 0, z, k, None, left=False, right=False)
        for x in spouts: W.spout(b, x, roof_z - 0.40, k)
        if pipe is not None: W.downpipe(b, pipe, -1.0, roof_z - 0.25, k)
        if cable: b.tube([(0.02, -0.03, roof_z - 0.95), (D * 0.35, -0.035, roof_z - 1.10), (D * 0.7, -0.035, roof_z - 1.02), (D - 0.1, -0.03, roof_z - 1.15)], 0.012, k.iron, 3)
    return R
