"""What closes a model where the rider sees it from behind, from below or in the mirror (shared by the kits of Balat, Mardin and Galata).

The game draws no back sides: a thing without thickness (cloth, plate, awning, open leaf of a door) needs a second layer, and a roof needs its
boards on the sides that do not look at the street as well. All this draws from a random generator of its own, so that everything that is built
after it stays exactly where it was.
"""
from contextlib import contextmanager
import numpy as np
import houses as H
import surf as S


@contextmanager
def own(b, seed=1):
    """New parts take their random numbers from here: nothing built after them moves or changes its shade."""
    old = b.r; b.r = np.random.default_rng(90000 + seed)
    try: yield b
    finally: b.r = old


@contextmanager
def both(b, t=.002, skip=(), only=None):
    """Everything built inside gets a back: the same faces turned round, t metres behind. A back that lies exactly in the place of its front already is
    only moved there. skip: materials that need none (the line of the washing, iron rods); only: just these get one (petals among leaves)."""
    n = len(b.f); yield b
    _backs(b, n, t, {m.name for m in skip}, None if only is None else {m.name for m in only})


def leafy(b, t=.002):
    """All leaves and petals of a finished model get a back (surf.leaf and what is called fl_…), wherever they stand on it: along the street and from behind half of the cards would be missing otherwise,
    and flower pots would lose their blossoms. What no real camera sees is dropped again by the baker."""
    _backs(b, 0, t, (), {m.name for m in b.mats if getattr(m, 'card', False) or m.name.startswith('fl_')}); return b


def _backs(b, n, t, no, yes):
    key = lambda p: (round(p[0] * 5000), round(p[1] * 5000), round(p[2] * 5000)); seen, first, second, N = set(), [], [], {}
    for i in range(n, len(b.f)):
        if b.mats[b.mi[i]].name in no or (yes is not None and b.mats[b.mi[i]].name not in yes): continue
        q = frozenset(key(b.v[j]) for j in b.f[i])
        if q in seen: second.append(i); continue
        seen.add(q); first.append(i); P = [np.asarray(b.v[j], float) for j in b.f[i]]; c = sum(np.cross(P[k] - P[0], P[(k + 1) % len(P)] - P[0]) for k in range(1, len(P) - 1))
        for j in b.f[i]: a = key(b.v[j]); N[a] = N.get(a, 0) + c

    def back(p): d = N.get(key(p)); L = float(np.linalg.norm(d)) if d is not None else 0; return tuple(float(v) for v in np.asarray(p, float) - (d / L * t if L > 1e-12 else 0))
    twin = {frozenset(key(b.v[j]) for j in b.f[i]) for i in second}; new = []
    for i in first:
        f = b.f[i]
        if frozenset(key(b.v[j]) for j in f) in twin: continue
        new.append((i, [back(b.v[j]) for j in f], [b.anim[j] for j in f]))
    for i in second:
        for j, p in [(j, back(b.v[j])) for j in b.f[i]]: b.v[j] = p
    for i, P, an in new:                                                        # (the same diagonal as the front, so that the two never cut through each other)
        k = len(b.v); m = len(P); o = [0, *range(m - 1, 0, -1)]; b.v += P; b.anim += an; b.f.append([k + a for a in o]); b.mi.append(b.mi[i]); b.uv.append([b.uv[i][a] for a in o]); b.rn.append(b.rn[i]); b.sm.append(b.sm[i] + 1 if b.sm[i] else 0)


# ---------------------------------------------------------------------------------------------------- the parts of houses.py, closed on all sides
def laundry(b, p, q, k, *a, **kw):
    """Washing line: sleeves with a back; the two sides of every cloth lie a little apart."""
    with both(b, skip=(k.white,)): H.laundry(b, p, q, k, *a, **kw)


def awn(b, x0, x1, y, z, m, k, *a, **kw):
    """Awning of a shop with its underside."""
    with both(b, skip=(k.iron,)): H.awn(b, x0, x1, y, z, m, k, *a, **kw)


def dish(b, x, y, z, k, r=0.36, az=-35):
    """Satellite dish: the hollow side lies above the bowl, up to the same rim."""
    b.tube([(x, y, z), (x, y, z + 0.4)], 0.02, k.zinc, 5)
    with b.at(x=x, y=y - 0.05, z=z + 0.45, rot=az, rx=62): b.lathe([(0, 0.0), (r * 0.4, r * 0.05), (r * 0.75, r * 0.17), (r, r * 0.30)], k.white, 14); b.lathe([(r, r * 0.30), (r * 0.72, r * 0.18), (0, 0.012)], k.grey, 14); b.tube([(0, -r * 0.9, r * 0.26), (0, -0.05, r * 0.95)], 0.012, k.grey, 4); b.lathe([(0, 0), (0.035, 0), (0.04, 0.08), (0, 0.09)], k.grey, 6, 0, -0.04, r * 0.9)


def hip_roof(b, x0, x1, y0, y1, z, k, slope=19, over=0.42, chimney=None):
    """Hipped roof with its edge boards on the left and at the back, too. → height of the ridge"""
    h = H.hip_roof(b, x0, x1, y0, y1, z, k, slope, over); xa, xb, a, c = x0 - over, x1 + over, y0 - over, y1 + over
    if chimney: chim(b, chimney[0], (a + c) / 2 + chimney[1], z + (h - z) * 0.45, k)
    with own(b, 2): b.quad((xa, c, z - .12), (xa, a, z - .12), (xa, a, z), (xa, c, z), k.trim); b.quad((xb, c, z - .12), (xa, c, z - .12), (xa, c, z), (xb, c, z), k.trim)
    return h


def gable_roof(b, x0, x1, y0, y1, z, k, slope=20, over=0.38, side=0.18, soffit=True, chimney=None):
    """Roof with the ridge along the street; the pots of its chimney are not open."""
    h = H.gable_roof(b, x0, x1, y0, y1, z, k, slope, over, side, soffit)
    if chimney: chim(b, chimney[0], (y0 + y1) / 2 + chimney[1], h - 0.4, k)
    return h


def chim(b, x, y, z, k, w=0.5, h=1.25):
    """Chimney; one looks into its pots from above: soot."""
    H.chim(b, x, y, z, k, w, h)
    for i in (-0.12, 0.12): b.face([(x + i + .089 * np.cos(a), y + .089 * np.sin(a), z + h + .325) for a in np.arange(8) * np.pi / 4], k.dark, rnd=.5)


def foot(b, x0, x1, y0, y1, z):
    """Underside of a house: from the street far below one would look into it from under its walls."""
    b.quad((x0, y1, z), (x1, y1, z), (x1, y0, z), (x0, y0, z), S.flat('foot', '#6b6157', .95), .5)


def under(b, z, y1=1e9, y0=-1e9):
    """`foot` under everything of the model that stands on height z."""
    V = np.array(b.v); V = V[(abs(V[:, 2] - z) < .02) & (V[:, 1] > y0 - .02)]
    if len(V): M, b.M = b.M, np.eye(4); foot(b, V[:, 0].min(), V[:, 0].max(), V[:, 1].min(), min(y1, V[:, 1].max()), z); b.M = M


def standing(f, z, y0):
    """The model of `f` with the underside of its walls."""
    def g(*a, **k): b = f(*a, **k); under(b, z, y0=y0); return b
    return g


def cumba(b, x0, x1, z0, z1, k, out=0.7, floors=1, wins=3, y=0.0, wall=None, hood='cornice', roof=True, *a, **kw):
    """Closed bay with the undersides of its roof along both sides."""
    r = H.cumba(b, x0, x1, z0, z1, k, out, floors, wins, y, wall, hood, roof, *a, **kw); f = y - out
    if roof:
        with own(b, 14): [b.face([(x, y, z1 + .413), (x + s * .10, y, z1 + .413), (x + s * .19, f - .19, z1 + .233), (x, f - .19, z1 + .233)], k.soffit, flip=s < 0) for x, s in ((x0, -1), (x1, 1))]; [b.face([(x, f, z1 - .01), (x, y, z1 - .01), (x, y, z1 + .413), (x, f, z1 + .27)], m_, flip=s < 0) for x, s, m_ in ((x0, -1, wall or k.wall), (x1, 1, wall or k.wall))]
    return r


def returns(b, x0, x1, y, z, prof, m, left=True, right=True):
    """The backs of the two mitred ends of a cornice (B.cornice), which the rider sees from the roof above it."""
    q = list(prof)
    if q[0][0]: q = [(0, q[0][1])] + q
    if q[-1][0]: q = q + [(0, q[-1][1])]
    with own(b, 15):
        if left: b.face([(x0 - o, y + .02, z + h) for o, h in q], m)
        if right: b.face([(x1 + o, y + .02, z + h) for o, h in q[::-1]], m)
