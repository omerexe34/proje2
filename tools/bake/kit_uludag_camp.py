"""Small things of the camp in the mountain kit (uludag): split firewood, the wood stack under its roof of slabs, the fireplace with embers, flames and a kettle."""
import math
import numpy as np
import surf as S
import kit_street_green as Q
from kit_street_parts import C, Mat, mix, sc, step
from kit_uludag_trees import SIZE, Tree, rgb
from noise import cells
from shape import B

TAU = 2 * math.pi
SIZE.update(flame=(.30, .42))


# ==================================================================================================== materials
def splitwood(name='split', a='#cda472', d='#93693f', grey=.5):
    """Freshly split side of a log: long torn fibres, greyed where the weather got at it."""
    A, D = C(a), C(d)
    def f(q): n = q.fbm(3.0, 4, .6, 3); g = q.fbm((70, 9, 70), 3, .6, 1); s = q.fbm((16, 3, 16), 3, .6, 2); c = mix(D, A, np.clip(g * .8 + s * .7 - .25, 0, 1)); c = mix(c, C('#a59a88') * .85, step(n + .4 * (q.rnd - .5), .48, .72) * grey); return dict(c=sc(c, (.80 + .38 * q.rnd) * (1 - .55 * step(q.ao, .1, .9))), h=.004 * g + .003 * s, paint=0., rough=.88)
    return Mat(name, f, avg=(A + D) / 2, rough=.88, spec=.1)


def sooty(m, r0=.40, r1=.56):
    """Black with soot towards the middle of the fireplace."""
    f = m.f; g = Mat(m.name + '_soot', lambda q: (lambda o: {**o, 'c': sc(o['c'], 1 - .86 * step(np.hypot(q.P[:, 0], q.P[:, 1]) + .10 * (q.fbm(7, 3, .6, 9) - .5), r1, r0))})(f(q)), avg=m.avg * .5, rough=.9, spec=.1); g.n0 = getattr(m, 'n0', np.array([0, 0, 1.])); return g


def burnt(name='burnt'):
    """Log that burns from its inner end: wood and bark outside, then black scales, grey ash on their edges, embers in the cracks."""
    A, D = C('#8a7358'), C('#4d3d2f')
    def f(q):
        r = np.hypot(q.P[:, 0], q.P[:, 1]); n = q.fbm(9, 4, .6, 1); t = step(r + .16 * (n - .5), .40, .28); _, e, k, _ = cells(q.P.astype(np.float32), .034, .9, 4); w = q.fbm((26, 26, 26), 3, .6, 2); c = mix(D, A, w); b = sc(np.broadcast_to(C('#26211e'), (q.n, 3)), .5 + .9 * k); ash = step(q.fbm(15, 3, .6, 6) + .35 * np.clip(q.N[:, 2], 0, 1), .62, .78) * t; b = mix(b, C('#a39d94'), ash * .75); c = mix(c, b, t); hot = t * step(r, .30, .10) * step(e, .0050, .0008) * step(n, .36, .5); g = np.stack([hot * 3.2, hot * .85, hot * .12], 1); return dict(c=c, h=.006 * k * t + .003 * w, paint=0., rough=.92, emit=g.astype(np.float32))
    return Mat(name, f, avg=C('#3a322b'), rough=.92, spec=.05)


def embers():
    """Bed of ash: pale flakes, charcoal, and in the middle the glow between them."""
    def f(q): r = np.hypot(q.P[:, 0], q.P[:, 1]); _, e, k, _ = cells(q.P.astype(np.float32), .040, .95, 1); n = q.fbm(8, 4, .6, 2); c = mix(C('#2c2826'), C('#aaa49b'), step(n + .3 * (k - .5) + .5 * r, .42, .70)); c = sc(c, .6 + .6 * k); hot = step(r + .22 * (n - .5), .31, .12) * step(e, .009, .001) * (.4 + .6 * k) + step(r, .22, .05) * (k > .72) * .5; g = np.stack([hot * 3.0, hot * .72, hot * .08], 1); return dict(c=c, h=.012 * k, paint=0., rough=.95, emit=g.astype(np.float32))
    return Mat('embers', f, avg=C('#5a544e'), rough=.95, spec=.05)


def scorch():
    """Trodden, scorched ground around the stones, darker towards the fire."""
    def f(q): r = np.hypot(q.P[:, 0], q.P[:, 1]); n = q.fbm(6, 5, .62, 3); f_ = q.fbm(40, 3, .6, 4); g = q.fbm(2.6, 4, .6, 5); c = mix(C('#352b25'), C('#7a6448'), step(r + .34 * (n - .5), .58, .98)); c = mix(c, sc(np.broadcast_to(C('#6d8040'), (q.n, 3)), .5 + .8 * f_), step(r + .5 * (g - .5) + .2 * (f_ - .5), 1.08, 1.22) * .85); return dict(c=sc(c, .6 + .7 * f_), h=.012 * n + .004 * f_, paint=0., rough=.95)
    return Mat('scorch', f, avg=C('#5c4a39'), rough=.95, spec=.05)


def flat_mound(b, m, seed, n=20):
    """Low mound with an uneven rim that dips into the meadow, whatever its slope is."""
    r = np.random.default_rng(seed); ph = r.uniform(0, 6.28, 3); R = [1.20 + .07 * math.sin(3 * a + ph[0]) + .05 * math.sin(5 * a + ph[1]) + .03 * math.sin(8 * a + ph[2]) for a in np.arange(n) * TAU / n]; ring = lambda k, z: [(q * k * math.cos(a), q * k * math.sin(a), z) for q, a in zip(R, np.arange(n) * TAU / n)]; sid = b._sid(); A, B_, D = ring(.62, .030), ring(.86, .012), ring(1., -.13)
    b.face(A, m, None, .5, False, sid)
    for P_, Q_ in ((A, B_), (B_, D)): [b.face((P_[i], Q_[i], Q_[(i + 1) % n], P_[(i + 1) % n]), m, None, .5, False, sid) for i in range(n)]


def fire():
    """Tongues of fire, solid (a cut-out would make the whole picture of the set one with holes): nearly white at their root, orange, red at the tips."""
    R = [(0., '#fff0b8'), (.22, '#ffd05a'), (.48, '#ff9a22'), (.76, '#f2600f'), (1., '#c8300a')]
    def f(q):
        k = np.clip((q.P[:, 2] - .06) / .40 + .34 * (q.fbm((13, 13, 5), 3, .6, 7) - .5), 0, 1)[:, None]; c = np.zeros((q.n, 3), np.float32)
        for (a, ca), (e, ce) in zip(R, R[1:]): c = np.where((k >= a) & (k <= e), C(ca) * (e - k) / (e - a) + C(ce) * (k - a) / (e - a), c)
        return dict(c=c * .1, h=np.zeros(q.n, np.float32), paint=0., rough=.9, emit=c * 1.5)
    m = Mat('flames', f, avg=C('#ff9a22') * .2, rough=.9, spec=0.); m.glow = np.array([1.6, .62, .14], np.float32); return m


# ==================================================================================================== firewood
def firewood(b, k, x0, x1, z0, z1, y=0., d=.42, seed=0):
    """Stack of split logs against a wall: quarters, halves and a few thin round ones; every end shows its rings around the pith where it really was."""
    r = np.random.default_rng(seed); sp = getattr(k, 'split', None) or splitwood(); k.split = sp; b.quad((x0, y - d + .10, z0), (x1, y - d + .10, z0), (x1, y - d + .10, z1 - .05), (x0, y - d + .10, z1 - .05), k.dark); z = z0 + .075; j = 0
    while z < z1 - .02:
        x = x0 + (.10 if j % 2 else .02) + .07
        while x < x1 - .05:
            u = r.random(); e = r.uniform(-.055, .035)
            if u < .62: R = r.uniform(.150, .178); h = r.uniform(.70, .84); pts = [(0, 0, 0)] + [(R * math.cos(a), R * math.sin(a), 1) for a in np.linspace(-h, h, 4)]; mid = R * .60          # quarter
            elif u < .86: R = r.uniform(.098, .116); pts = [(R * math.cos(a), R * math.sin(a), 1) for a in np.linspace(-1.57, 1.57, 5)]; mid = R * .42                                        # half
            else: R = r.uniform(.064, .080); pts = [(R * math.cos(a), R * math.sin(a), 1) for a in np.arange(7) * TAU / 7]; mid = 0.
            a = r.uniform(0, TAU) if u > .62 else (r.integers(4) * 1.5708 + .785 + r.normal(0, .18)); co, si = math.cos(a), math.sin(a); X = [(x + (p[0] - mid) * co - p[1] * si, y - d + e, z + (p[0] - mid) * si + p[1] * co) for p in pts]; n = len(X); rn = float(r.random()); b.face(X, k.t.end, [(p[0] * 1.15 + .004, p[1] * 1.15) for p in pts], rn); Y = [(p[0], p[1] + .15, p[2]) for p in X]
            for i in range(n):
                c = (i + 1) % n; nx, nz = X[c][2] - X[i][2], X[i][0] - X[c][0]
                if nz > -.25 * math.hypot(nx, nz) or z + .146 >= z1 - .02 or not x0 + .28 < x < x1 - .24: b.face((X[i], X[c], Y[c], Y[i])[::-1], k.t.bark if pts[i][2] and pts[c][2] and (u >= .86 or c) else sp, None, rn)
            x += r.uniform(.150, .172)
        z += .146; j += 1


def woodpile():
    """Stack of firewood between posts, 2.4 m: at both ends logs laid across, a roof of rough slabs held down by stones, an axe that leans on it."""
    from kit_street_parts import beam, rbox
    from kit_uludag_houses import H
    from kit_uludag_stone import gneiss, layered
    from kit_uludag_wood import tubes
    b = B('woodpile', 221); r = np.random.default_rng(221); k = H(221); k.split = splitwood(); firewood(b, k, -1.02, 1.02, .04, 1.10, y=.21, seed=1)
    with b.at(rot=180): firewood(b, k, -1.02, 1.02, .04, 1.10, y=.21, seed=2)
    b.quad((-1.02, -.09, 1.05), (1.02, -.09, 1.05), (1.02, .09, 1.05), (-1.02, .09, 1.05), k.dark, .5); b.quad((-1.05, .21, .02), (1.05, .21, .02), (1.05, -.21, .02), (-1.05, -.21, .02), k.dark, .5); b.quad((-1.05, -.21, .024), (1.05, -.21, .024), (1.05, .21, .024), (-1.05, .21, .024), k.dark, .5)
    for s in (-1, 1): b.quad((-1.02 * s, .068 * s, .88), (1.02 * s, .068 * s, .88), (1.02 * s, .068 * s, 1.03), (-1.02 * s, .068 * s, 1.03), k.dark, .5)
    for s in (-1, 1):
        for i in range(7): z = .095 + i * .148; q = r.uniform(.066, .078); tubes(b, (s * 1.085 + r.uniform(-.012, .012), -.27 + r.uniform(-.03, .03), z), (s * 1.085 + r.uniform(-.012, .012), .27 + r.uniform(-.03, .03), z + r.uniform(-.008, .008)), q, q * .92, k.t.bark, k.t.end, 7)
        [b.quad((s * x, -.2 * v, .03), (s * x, .2 * v, .03), (s * x, .2 * v, 1.04), (s * x, -.2 * v, 1.04), k.dark, .5) for x, v in ((1.022, s), (1.018, -s))]; [tubes(b, (s * 1.215, y + r.uniform(-.01, .01), -.25), (s * 1.21, y, 1.42 if y < 0 else 1.60), .052, .044, k.t.pole, k.t.end, 7) for y in (-.27, .27)]
    for s in (-1, 1): beam(b, (s * 1.2, -.50, 1.42), (s * 1.2, .52, 1.73), .07, .08, k.trim)
    for i in range(6): y = -.52 + i * .172; z = 1.462 + (y + .52) * .30 + .016 * (i % 2); a, e = -1.40 + r.uniform(-.0, .10), 1.40 - r.uniform(-.0, .10); w = r.uniform(.185, .215); t = r.uniform(.026, .036); rbox(b, a, e, y, y + w, z, z + t, k.board, .008)
    m = gneiss('pilestone', 7, .7, beds=.2, soil=0.); [layered(b, x, y, 1.50 + (y + .52) * .30, q, q * .8, q * .95, m, 60 + i, 1, 40 * i, .1, .95, 6, .012) for i, (x, y, q) in enumerate(((-.92, -.28, .115), (.18, .16, .13), (.98, -.10, .10)))]
    p, q = np.array((.62, -.44, .05)), np.array((.78, -.275, .80)); b.tube([p, (p + q) / 2 + (.012, -.012, 0), q], [.017, .015, .019], k.trim, 6, True); d = (q - p) / np.linalg.norm(q - p); s_ = np.cross(d, (0, 1., 0)); s_ /= np.linalg.norm(s_); n_ = np.cross(s_, d); c = p + d * .05      # the axe: its head stands on the ground
    P = lambda u, v, w: tuple(c + s_ * u + d * v + n_ * w); st = k.t.iron
    for w in (-1, 1): F = [P(-.055, -.032, .016 * w), P(.045, -.030, .013 * w), P(.125, -.060, 0), P(.125, .070, 0), P(.045, .030, .013 * w), P(-.055, .032, .016 * w)]; b.face(F[::w], st)
    b.face([P(-.055, -.032, -.016), P(-.055, -.032, .016), P(-.055, .032, .016), P(-.055, .032, -.016)], st); b.face([P(-.055, .032, -.016), P(-.055, .032, .016), P(.045, .030, .013), P(.045, .030, -.013)], st); b.face([P(-.055, -.032, .016), P(-.055, -.032, -.016), P(.045, -.030, -.013), P(.045, -.030, .013)], st)
    b.extras = dict(kind='prop'); return b


# ==================================================================================================== fireplace
def campfire():
    """Ring of sooty stones, logs that burn from their inner ends, flames that move with the wind, a kettle on a tripod, two trunks to sit on."""
    from kit_uludag_rocks import rings, trunk_x
    from kit_uludag_stone import bark, gneiss, layered
    from kit_uludag_wood import T, tubes
    b = Tree('campfire', 227); r = np.random.default_rng(227); t = T(); st = sooty(gneiss('firestone', 6, .25, beds=.2, soil=.4)); bu = burnt(); bk = bark('bark_seat', True, .35); en = rings('seat_end', '#c39a66', '#8a6340')
    flat_mound(b, scorch(), 5); b.face([(.45 * math.cos(a), .45 * math.sin(a), .045) for a in np.arange(12) * TAU / 12], embers())
    for i in range(10): a = TAU * (i + r.uniform(-.12, .12)) / 10; q = r.uniform(.115, .150); R = .53 + r.uniform(-.02, .03); layered(b, R * math.cos(a), R * math.sin(a), -.05, q, q * .84, r.uniform(.17, .23), st, 2270 + i, 1, math.degrees(a) + 90, .1, .92, 6, .016)
    for i, (a, L, z) in enumerate(((.35, .60, .10), (1.62, .50, .12), (2.75, .62, .10), (4.05, .54, .13), (5.25, .58, .11))): a += r.normal(0, .08); d = np.array([math.cos(a), math.sin(a), 0]); tubes(b, d * L + (0, 0, z), d * .035 + (0, 0, z + .10 + .03 * (i % 2)), .046, .034, bu, bu, 7, 3, .02)
    for i in range(5): a = r.uniform(0, TAU); q = r.uniform(.05, .20); d = np.array([math.cos(a + 1.4), math.sin(a + 1.4), .15]); c = np.array([q * math.cos(a), q * math.sin(a), .075]); tubes(b, c - d * .07, c + d * .07, .020, .017, bu, bu, 5)
    fm = fire()
    for i in range(8):
        a = i * 2.4 + r.normal(0, .3); q = .03 + .021 * i; h = (.44 - .026 * i) * r.uniform(.84, 1.1); w = .050 * (h / .40) ** .7; ph = r.uniform(0, 6.28); u = np.array([math.cos(a + 1.3), math.sin(a + 1.3), 0]); path = [np.array([q * math.cos(a), q * math.sin(a), .06]) + (0, 0, h * t) + u * .040 * math.sin(4.4 * t + ph) * t - np.array([math.cos(a), math.sin(a), 0]) * .30 * q * t for t in (0, .20, .45, .72, 1.)]
        with b.moving(wind=lambda p: 1.0 * max(0., p[2] - .10)): b.tube(path, [w * .75, w, w * .74, w * .40, .002], fm, 5)
    b.light(0, 0, .35, '#ff9a4a', .5)
    for a in (.4, 2.5, 4.6): tubes(b, (.74 * math.cos(a), .74 * math.sin(a), -.05), (-.05 * math.cos(a), -.05 * math.sin(a), 1.32), .024, .019, t.pole, t.end, 6)
    b.tube([(.05, 0, 1.20), (-.04, .04, 1.17), (-.03, -.05, 1.21), (.05, 0, 1.19)], .012, t.rope, 4); b.tube([(0, 0, 1.22), (0, 0, .83)], .006, t.iron, 4)                                  # rope around the poles, chain with hook
    pot = kettle(); b.lathe([(.0, .475), (.095, .48), (.125, .52), (.128, .57), (.105, .63), (.060, .665), (.062, .675), (.030, .690), (.012, .70), (.014, .716), (0, .722)], pot, 12); b.tube([(.105, 0, .545), (.165, 0, .60), (.195, 0, .665)], [.024, .015, .011], pot, 6); b.tube([(-.092, .0, .642), (-.075, .0, .765), (0, 0, .835), (.075, .0, .765), (.092, .0, .642)], .007, t.iron, 5)
    with b.at(y=1.05, rot=6): trunk_x(b, -.72, .72, 0, .17, .19, .172, bk, en, 5, 12, 4)
    with b.at(x=1.15, y=-.1, rot=84): trunk_x(b, -.56, .56, 0, .16, .18, .165, bk, en, 6, 12, 4)
    b.extras = dict(kind='prop'); return b


def kettle():
    """Enamelled kettle, black with soot up to its belly, rim and lid chipped."""
    A = C('#3c6478')
    def f(q): n = q.fbm(16, 4, .6, 2); s = step(q.P[:, 2] + .10 * (n - .5), .625, .555); c = mix(np.broadcast_to(A, (q.n, 3)), C('#1d1a18'), s * .94); ch = q.edge * step(n, .5, .62); c = mix(c, C('#2b2422'), ch * .8); return dict(c=sc(c, .8 + .4 * n), h=.001 * n, paint=0., rough=np.where(s > .5, .85, .35).astype(np.float32))
    return Mat('kettle', f, avg=A * .5, rough=.5, spec=.5)
