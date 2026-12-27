"""The plants that belong to the houses of kit_balat.py, made out of kit_pots.py: pots on the steps and balconies, window boxes, climbers on the walls, the wisteria of the café.
The old plant is still built and then taken away again: so every later chance number of the house, and with it every wall, step, door and washing line, stays exactly as it was. The new one has
chance numbers of its own, which hang on the place where it stands. Bakes some of them for trying them out before anything is pushed:
  python tools/bake/house_plants.py house_a house_c out=tmp/made/part_balat_house_a.glb        (the same as kit_balat.py house_a house_c --out …)"""
import contextlib, copy, functools, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_pots as KP  # noqa: E402
unit, UP = KP.unit, KP.UP


# ---------------------------------------------------------------------------------------------------- in place of the old one
def _gone(b, f, *a, **kw):
    v, n, c = len(b.v), len(b.f), len(getattr(b, 'leafcards', ())); f(b, *a, **kw); del b.v[v:], b.anim[v:], b.f[n:], b.mi[n:], b.uv[n:], b.rn[n:], b.sm[n:]
    if hasattr(b, 'leafcards'): del b.leafcards[c:]


FINE = KP.leaf; HEADS = ('red', 'pink', 'salmon', 'white', 'hyd_blue', 'hyd_pink')


def few(n, k, low=False):
    """The same clusters cut out with k corners only: 8 for what grows on walls and in windows, metres above the rider; 9 for the pots at the door, which get more room in the picture instead; low: the foot of a climber, too."""
    def f():
        m = copy.copy(FINE(n)); m.cut_ = [KP.strip(p, max(3, k // 2)) if n.endswith('strand') else KP.outline(p, k - 2 if n in HEADS else k) for p in m.pics]
        m.w = m.detail = 1.15 if n == 'ivy_fine' else .72
        if k == 9: m.name += '_n'; m.w = m.detail = 1.7
        if low: m.name += '_l'; m.w = m.detail = 1.4
        return m
    return KP.once(f'{n}_{k}{low}', f)


@contextlib.contextmanager
def _own(b, p, k=0, corners=0):
    """Chance numbers of its own for what stands at p; corners: how finely its leaves are cut out (0: as in kit_pots.py)."""
    w = b.M @ np.array((*p, 1.)); old = b.r; b.r = np.random.default_rng([7, k] + [int(abs(round(float(v) * 50))) for v in w[:3]]); KP.leaf = (lambda n: few(n, corners)) if corners else FINE
    try: yield b.r
    finally: b.r = old; KP.leaf = FINE


def rider(b, p):
    """Direction to the rider, who comes along the street from the left (small x) in front of the house (y < 0); what hangs high is seen from below."""
    z = (b.M @ np.array((*p, 1.)))[2]; return unit(np.linalg.inv(b.M[:3, :3]) @ np.array((-.50, -.80, np.interp(z, (0, 3, 9), (.42, .12, -.22)))))


# ---------------------------------------------------------------------------------------------------- pots and boxes
POTS = {0: [('geranium', dict(col='red')), ('geranium', dict(col='salmon'))], 1: [('hydrangea', dict(col='hyd_pink')), ('geranium', dict(col='pink'))], 2: [('hydrangea', {}), ('geranium', dict(col='white'))], 3: [('geranium', dict(col='salmon'))], None: [('basil', {}), ('ivy', dict(tails=4, L=.20, top=4))]}
BOX = {0: ('red', 'salmon'), 1: ('pink', 'white'), 2: ('salmon', 'white'), 3: ('red', 'pink')}


def pot(old):
    def f(b, x, y, z, k, m=None, s=1.0, kind='clay', leaf=None, flower=None, h=.3, share=.35):
        _gone(b, old, x, y, z, k, m, s, kind, leaf, flower, h, share)
        near = (b.M @ np.array((x, y, z, 1.)))[2] < 2.2
        with _own(b, (x, y, z), 0, 9 if near else 8) as r:
            i = int(r.integers(2)); P = POTS[flower]; plant, kw = P[i % len(P)]; look = rider(b, (x, y, z))
            if kind == 'tin': plant, kw, q = ('geranium', dict(col='red'), 'tin:green') if x > 2 else ('basil', {}, 'tin:gold')
            else: q = 'clay' + str(i)
            if plant in ('geranium', 'hydrangea'): kw = kw | (dict(n=8, h=5) if near else dict(n=6, h=4))
            t, ri = KP.pot(b, x, y, z, q, s * .95, float(r.uniform(-14, 14)), 9 if near else 7)
            with KP.sway(b, t, .70 * s):
                if plant == 'ivy': KP.trailing(b, x, y, t, s, look, ri, **kw)
                else: KP.KINDS[plant](b, x, y, t, s, look, **kw)
    return f


def flower_box(old):
    def f(b, x0, x1, y, z, k, kind=None):
        _gone(b, old, x0, x1, y, z, k, kind)
        with _own(b, (x0, y, z), 1, 8) as r:
            i = int(r.integers(4)) if kind is None else kind; look = rider(b, (x0, y, z)); b.box(x0, x1, y - .09, y + .09, z, z + .16, k.terra, 'b'); KP.boxful(b, x0 + .02, x1 - .02, y, z + .15, look, BOX[i % 4], size=.88, deep_=.115, side=2 if x1 - x0 < 1.2 else 3)
    return f


# ---------------------------------------------------------------------------------------------------- on the wall
KIND = dict(ivy=('ivy', None, 'green', 1.65), wis=('lemon_leaf', None, 'light', 1.45), bouga=('bougain', 'bougain_leaf', 'magenta', 1.50), bou=('bougain', 'bougain_leaf', 'magenta', 1.35), gb=('lemon_leaf', None, 'green', 1.35), pom=('lemon_leaf', None, 'green', 1.45))


SMALL = ('ivy_fine', None, 'green', 1.55)                                        # ivy of small leaves (kit_galata.py sets it: there the walls are seen up close)


def _kind(*mats):
    for m in mats:
        n = getattr(m, 'name', '').rsplit('_', 1)[0]
        if n in KIND: return KIND[n]
    return KIND['ivy']


def wall(b, path, y, r_, kind, tails=.55):
    """A climber on a wall that looks to -y, along (x, z, width) from its root to its tip: a dark sheet, over it clusters like shingles, their tips hanging and lifted off the wall, shoots below what runs level."""
    m, m2, dk, size = kind; foot = few(m, 8, True) if m == 'ivy' else None; m = KP.leaf(m); r = b.r; P = np.array([(p[0], p[1], p[2] if len(p) > 2 else 1.) for p in path], float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]; L = s[-1]
    at = lambda t: np.array([np.interp(t, s, P[:, i]) for i in range(3)]); way = lambda t: unit(at(min(L, t + .06))[:2] - at(max(0, t - .06))[:2]); end = lambda t: min(1., .34 + 3.0 * min(t, L - t) / max(.5, r_ * 2)); cw = m.size[0] * size
    n = max(3, round(L / .60)); rows = []
    for i in range(n + 1): t = L * i / n; q = at(t); d = way(t); w = r_ * q[2] * end(t) * .60 * r.uniform(.8, 1.15); rows.append([(q[0] + d[1] * w * g, y - .012, q[1] - d[0] * w * g) for g in (-1, 1)])
    for a, c in zip(rows, rows[1:]): b.face((a[0], a[1], c[1], c[0]), KP.core(dk), rnd=.5)
    k = max(3, round(L / (cw * .56)))
    for i in range(k):
        t = L * (i + .5) / k; q = at(t); d = way(t); e = np.array((d[1], -d[0])); w = 2 * r_ * q[2] * end(t); c = max(1, round(w / (cw * .62)))
        for j in range(c):
            u = ((j + .5) / c - .5 + r.normal(0, .07)) * w if c > 1 else w * (.20 if i % 2 else -.20) * r.uniform(.6, 1.3); p = q[:2] + e * u + d * r.normal(0, .05); rim = abs(u) / (w / 2 + 1e-6); g = e * np.sign(u) * rim * .75 + np.array((r.normal(0, .30), -1.0)); mm = KP.leaf(m2) if m2 and r.random() < .28 else foot if foot and (b.M @ np.array((p[0], y, p[1], 1.)))[2] < 2.8 else m
            KP.card(b, (p[0], y - .050 - .030 * (j % 2) - .022 * r.random(), p[1]), (g[0], 0, g[1]), (r.normal(0, .14) + e[0] * np.sign(u) * rim * .22, -1, .17 + r.normal(0, .07)), mm, size * r.uniform(.86, 1.14), (e[0] * u / w * 1.1, -.80, .45 + e[1] * u / w * .8))
    for i in range(int(L * tails)):
        t = L * r.uniform(.12, .95); q = at(t); d = way(t)
        if abs(d[0]) < .55: continue
        x, z = q[0] + r.normal(0, .1), q[1] - r_ * q[2] * .5; l = r.uniform(.30, .60); KP.shoot(b, [(x, y - .05, z + .1), (x + .01, y - .09, z), (x + r.normal(0, .03), y - .08, z - l * .5), (x + r.normal(0, .05), y - .06, z - l)], (0, -1, .25), KP.leaf('strand'), 1.05)


def creeper(old):
    def f(b, path, k, m, back, r=.45, n=60, size=.11, y=0., stem=None, thick=.10, flower=None, share=0., wind=.35):
        _gone(b, old, path, k, m, back, r, n, size, y, stem, thick, flower, share, wind); P = [(p[0], p[1], p[2] if len(p) > 2 else 1.) for p in path]
        with _own(b, (P[0][0], y, P[0][1]), len(P), 8), KP.sway(b, k=1.2):
            if stem: b.tube([(x, y - .05 - .02 * math.sin(i * 2.1), z) for i, (x, z, _) in enumerate(P)], [stem * (1 - .7 * i / len(P)) for i in range(len(P))], k.bark, 4)
            wall(b, P, y, r, _kind(flower, m, back))
    return f


def bush(old):
    def f(b, x, y, z, rx, ry, rz, k, m, back, n=70, size=.12, seed=1, *a, **kw):
        _gone(b, old, x, y, z, rx, ry, rz, k, m, back, n, size, seed, *a, **kw); l, _, dk, sz = _kind(kw.get('flower'), m, back)
        with _own(b, (x, y, z), 3, 8), KP.sway(b, k=1.2):
            L = KP.leaf(l); cw = L.size[0] * sz; c = int(np.clip(round(2.7 * (rx * ry + rx * rz + ry * rz) / (cw * cw * .62)), 7, 64)); KP.bush(b, (x, y, z), (rx, ry, rz), L, c, sz, rider(b, (x, y, z)), dark=KP.core(dk), heart=.66, low=-.85, up=.35, rear=2)
    return f


# ---------------------------------------------------------------------------------------------------- the pomegranate behind the garden wall
def p_pom(seed):
    """End of a pomegranate branch: short twigs all round, small narrow shining leaves in pairs along them, some of the youngest still reddish."""
    s = KP.Spray(.44, .44, 330, seed); r = s.r; G = ('#2f5c22', '#80a842'); K = 13; n = 6
    for ly, br, l in ((0, .46, 1.04), (1, .76, .94), (2, 1.06, .78)):
        for k in range(K):
            t = math.radians(360 * (k + .5 * (ly % 2)) / K + r.normal(0, 7)); L = (.198 if (k + ly) % 2 else .150) * r.uniform(.86, 1.06) * l; pts = [np.array((0., .218)) + .012 * r.normal(size=2)]
            for i in range(n): t += math.radians(r.normal(0, 5)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, .0024, .0010, '#8a6f52')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1])); young = i == n and r.random() < .13
                for sg in ((-1, 1) if i < n else (-.5, 0, .5)): s.leaf(*pts[i], g + sg * r.uniform(30, 58), r.uniform(.046, .060), 'laurel', *(('#a4683a', '#cf9c5a') if young else G), br * r.uniform(.86, 1.14), .92, .16, .01, vein=.35)
    return s.done()


KP.LEAF['pom'] = lambda: KP.sprays('kp_pom', p_pom, 3, 16, (.44, .44), rough=.50, spec=.20)
LOBES = (((-.42, 0, -.02), (.92, .70, .58)), ((.62, .05, .10), (.72, .62, .52)), ((.02, -.02, .56), (.70, .56, .42)))


def pomegranate(b, x, y, z, k):
    """A pomegranate of three round boughs with its middle at (x, y, z); all fruits hang between the leaves of the side one sees."""
    with _own(b, (x, y, z), 13) as r:
        f = (x + .35, y - .02, z - 1.45); b.tube([(x + .50, y, 0), (x + .56, y, z - 2.3), f], [.090, .072, .060], k.bark, 7); L = KP.leaf('pom'); cw = L.size[0] * 1.15; look = rider(b, (x, y, z)); hide = KP.S.flat('pom_skin', '#bf3a30', .38, vary=.35)
        for i, (o, q) in enumerate(LOBES):
            c = np.array((x, y, z)) + o; m = (np.asarray(f) + c) / 2 + (r.normal(0, .05), 0, .06); b.tube([f, tuple(m), tuple(c + (0, 0, .1))], [.046, .034, .018], k.bark, 6); n = round(2.7 * (q[0] * q[1] + q[0] * q[2] + q[1] * q[2]) / (cw * cw * .62))
            with KP.sway(b, k=1.2): KP.bush(b, c, q, L, n, 1.15, look, dark=KP.core('green'), heart=.70, low=-.90, up=.25, rear=2, seg=(8, 4))
            for j in range((3, 2, 2)[i]):                                       # (a little inside the leaves: none floats beside the crown)
                d = unit(look * .75 + np.array((((j + .5) / (3, 2, 2)[i] - .5) * 1.5, 0, (-.42, .22, -.10)[(i + j) % 3])) + r.normal(0, .08, 3)); p = c + d * np.asarray(q) * .93; s = r.uniform(.052, .062); b.blob(*p, s, s, s * .94, hide, int(r.integers(99)), .05, 8, 6); b.tube([tuple(p - (0, 0, s * .80)), tuple(p - (0, 0, s * 1.42))], [s * .26, s * .46], hide, 5)


# ---------------------------------------------------------------------------------------------------- the same for kit_galata.py and houses.py
def foliage(old):
    """A ball of leaves over a jar, a crate or a rail."""
    def f(b, x, y, z, r, k, n=30, flower=None, squash=.85, size=1.):
        _gone(b, old, x, y, z, r, k, n, flower, squash, size); near = (b.M @ np.array((x, y, z, 1.)))[2] < 2.2
        with _own(b, (x, y, z), 5, 9 if near else 8) as g, KP.sway(b): _ball(b, x, y, z - r * .12, r * .86, flower, g, 1.3 if near else 1.)
    return f


def _ball(b, x, y, z, r, flower, g, more=1.):
    look = rider(b, (x, y, z)); c = (x, y, z); q = np.array((r, r, r * .80)); i = int(g.integers(2)); n = int(np.clip(round((r / .19) ** 1.5 * 6 * more), 5, 11))
    if flower is None: m = 'lemon_leaf' if i else 'basil'; KP.bush(b, c, q, KP.leaf(m), n, r * (3.6 if i else 5.0), look, dark=KP.core('green'), rear=1); return
    blue = flower % 4 == 3 or (flower % 4 == 1 and i); KP.bush(b, c, q, KP.leaf('hydrangea' if blue else 'geranium'), n, r * (4.6 if blue else 5.2), look, dark=KP.core(), rear=1)
    KP.heads(b, (x, y, z + r * .16), q * 1.04, KP.leaf({0: 'red', 1: 'hyd_pink' if i else 'pink', 2: 'salmon' if i else 'white', 3: 'hyd_blue'}[flower % 4]), int(np.clip(round(n * .72), 4, 7)), r * (7.2 if blue else 5.6), look, .12)


def pot_plant(old):
    def f(b, x, y, z, k, s=1., flower=None):
        _gone(b, old, x, y, z, k, s, flower); near = (b.M @ np.array((x, y, z, 1.)))[2] < 2.2
        with _own(b, (x, y, z), 6, 9 if near else 8) as g:
            t, ri = KP.pot(b, x, y, z, 'clay' + str(int(g.integers(2))), s * .94, float(g.uniform(-14, 14)), 9 if near else 7)
            with KP.sway(b, t, .6 * s): _ball(b, x, y, t + .115 * s, .190 * s, flower, g, 1.2 if near else 1.)
    return f


TINS = ('tin:red', 'tin:green', 'tin:gold', 'bucket:blue', 'bucket:white')


def tin(old):
    def f(b, x, y, z, k, s=1., col=None, plant='flower'):
        v0 = b.r.bit_generator.state; i = int(b.r.integers(5)) if col is None else col; b.r.bit_generator.state = v0; _gone(b, old, x, y, z, k, s, col, plant)
        with _own(b, (x, y, z), 7, 9) as g:
            t, ri = KP.pot(b, x, y, z, TINS[i % 5], s * .98, float(g.uniform(-14, 14)), 9)
            with KP.sway(b, t, .6 * s):
                if plant != 'flower': KP.basil(b, x, y, t, s, rider(b, (x, y, z)))
                else: _ball(b, x, y, t + .125 * s, .185 * s, (i * 3 + int(g.integers(2))) % 4, g, 1.2)
    return f


def tree_pot(old):
    def f(b, x, y, z, k, s=1., kind='olive', pot=None):
        _gone(b, old, x, y, z, k, s, kind, pot); kind = {'boug': 'bougain', 'cypress': 'lemon'}.get(kind, kind)
        with _own(b, (x, y, z), 8): KP.potted(b, x, y, z, kind, 'clay2', 1.55 * s, rider(b, (x, y, z)), **(dict(n=14) if kind == 'bougain' else dict(n=13, fine=.80) if kind == 'olive' else dict(n=15, fine=.76)))
    return f


BUNCHES = ('rose_red', 'rose_pink', 'rose_tea', 'tulip', 'tulip_pink', 'daisy')


def crown(old):
    """Bushes and planters; the small ones are the flowers in the buckets of the shop (a green one and a coloured one for every bunch)."""
    def f(b, x, y, z, rx, ry, rz, m, *a, **kw):
        if rx < .12: return old(b, x, y, z, rx, ry, rz, m, *a, **kw)
        _gone(b, old, x, y, z, rx, ry, rz, m, *a, **kw)
        if rx < .20:
            if rx > .15:
                with _own(b, (x, y, z), 12) as g: n = BUNCHES[int(g.integers(len(BUNCHES)))]; KP.bunch_(n).detail = 1.5; KP.bunch(b, x, y + .02, z - .205, n, 1.0, KP.unit((-.25, -.80, .45)))
            return
        with _own(b, (x, y, z), 9, 9) as g, KP.sway(b):
            if not m.name.startswith('lemon'): _ball(b, x, y, z - .02, rx * .95, (0, None, 1, 2, None, 0)[int(abs(x) * 2.3 + abs(y)) % 6], g, 1.1); return
            KP.bush(b, (x, y, z), (rx, ry, rz), KP.leaf('lemon'), int(np.clip(round(12 * rx * rz / .12), 8, 16)), 1.05, rider(b, (x, y, z)), dark=KP.core(), low=-.7, rear=1)
    return f


def vine_roof(old):
    def f(b, x0, x1, y0, y1, z, k, n=150, hang=11, m=None):
        _gone(b, old, x0, x1, y0, y1, z, k, n, hang, m)
        with _own(b, (x0, y0, z), 10, 8) as r:
            KP.arbour(b, x0, x1, y0, y1, z, (-.12, -.55, .80), 3, 6, min(hang, 8)); v = KP.leaf('vine'); W, D = x1 - x0, y1 - y0; c = max(3, round(W / .62))          # seen from the roofs on both sides
            for j in range(3):                                                                                                                                       # and from the street below
                for i in range(c): KP.card(b, (x0 + W * (i + .5 + .3 * (j % 2) + r.normal(0, .12)) / c, y0 + D * (j + .4 + r.normal(0, .12)) / 3, z + .02 - .06 * r.random()), (*r.normal(0, 1, 2), 0), (-.45 + r.normal(0, .12), -.50 + r.normal(0, .12), -.74), v, 1.40 * r.uniform(.88, 1.1), (-.30, -.45, -.55))
            for i in range(c + 1): KP.card(b, (x0 + W * (i + .5 * r.random()) / c, y0 - .04, z - .07), (r.normal(0, .5), -.1, -1), (-.35, -.85, -.22), v, .98 * r.uniform(.85, 1.15), (-.25, -.80, .15))
    return f


def ivy_wall(old):
    def f(b, path, y, k, m=None, n=18, width=.42, loose=3):
        _gone(b, old, path, y, k, m, n, width, loose)
        with _own(b, (path[0][0], y, path[0][1]), 11, 8), KP.sway(b, k=1.2): wall(b, [(p[0], p[1], .8 + .4 * (i % 2)) for i, p in enumerate(path)][::-1], y, width * .72, KIND['ivy'])
    return f


# ---------------------------------------------------------------------------------------------------- the houses
NEW = ('house_a', 'house_b', 'house_c', 'house_d', 'house_e', 'house_f', 'house_g', 'cafe', 'antiques', 'barber', 'garden_wall_a', 'stair_wall', 'garage', 'house_a_night', 'house_b_night', 'galata_a', 'galata_b', 'galata_c', 'galata_d', 'galata_e', 'galata_f', 'roof_step_9')


def planted(f, *kits):
    """The model built by f with the new plants. kits: the modules whose functions build the old ones."""
    ALL = dict(pot=pot, flower_box=flower_box, creeper=creeper, bush=bush, foliage=foliage, pot_plant=pot_plant, tin=tin, tree_pot=tree_pot, crown=crown, vine_roof=vine_roof, ivy_wall=ivy_wall)

    @functools.wraps(f)
    def g(*a, **kw):
        old = [(K, n, getattr(K, n)) for K in kits for n in ALL if hasattr(K, n) and getattr(K, n).__module__ == K.__name__]; air = KP.AIR[0]
        for K, n, o in old: setattr(K, n, ALL[n](o))
        KP.air(.25)
        try: return f(*a, **kw)
        finally: KP.air(air); [setattr(K, n, o) for K, n, o in old]
    return g


def built(f, n, *kits): return (planted(f, *kits) if n in NEW else f)().mesh()


def baked(bake, m, look, W, H, **kw):
    """Backs for walls and rails, none for the leaves (see kit_pots.closed). m: one mesh, or several that share a picture (bake: bake_many)."""
    KP.light(look); many = isinstance(m, list)
    if not any(map(KP.leafy, m if many else [m])): return bake(m, look, W, H, **kw)
    with KP.no_backs(): return bake([KP.closed(q) for q in m] if many else KP.closed(m), look, W, H, **kw)


def balat(names, k=1):
    import kit_balat as KB
    from bake import Look
    look = Look('balat'); KP.light(look)
    for n in names:
        W, H = KB.SIZES.get(n, (1024, 1024)); kw = dict(n_sun=12 if k == 1 else 6, n_sky=28 if k == 1 else 8, weight=KB.weight, min_vis=0.013, rounded=True, low=.5)
        if n == 'garden_walls': yield from baked(KB.bake_many, [built(KB.PROPS[q], q, KB) for q in ('garden_wall_a', 'stair_wall')], look, W // k, H // k, **kw)      # two of one picture
        else: m = built(KB.PROPS[n], n, KB); print(n, len(m.tri), 'triangles', flush=True); yield baked(KB.bake, m, look, W // k, H // k, **kw)


def galata(names, k=1):
    import houses, kit_balat as KB, kit_galata as KG
    now = hasattr(KG, 'HP')                                                  # (the generator of today puts the new plants in itself, those of an earlier day do not)
    if not now: KG.bake = functools.partial(baked, KG.bake)
    for n in names:
        roof = n in KG.ROOFS; T = KG.ROOFS if roof else KG.HOUSES; look = KG.RoofLook() if roof else KG.Look('istanbul'); KP.light(look)
        if not now: T[n] = (planted(T[n][0], KG, KB, houses), *T[n][1:])
        yield (KG.bake_roof if roof else KG.bake_house)(n, look, k > 1)


if __name__ == '__main__':
    names = [a for a in sys.argv[1:] if '=' not in a]; O = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); done = []
    if 'gen' in O: sys.path.insert(0, O['gen'])                              # the generators of an earlier day, out of which today's houses were baked
    from bake import save_kit
    for d in dict(balat=balat, galata=galata)[O.get('kit', 'balat')](names, int(O.get('draft', 1))): d.mats = []; d.lights = []; done.append(d)
    save_kit(O['out'], done, 82)
