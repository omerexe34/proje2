"""The cats of the houses and walls: the well-made cat of the cat house (kit_street_things.py) with a third of its triangles, because it sits in models of which a dozen are seen at once.
Local axes: it looks to −x and stands on z = 0; k = 1: 44 cm high when it sits, 45 cm long when it lies. A cat has chance numbers of its own: what is built after it stays as it was.

    python tools/bake/cats.py out.png          both poses from four sides, before anything is baked
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surf as S  # noqa: E402
from noise import step  # noqa: E402
from surf import C, Mat, mix, sc  # noqa: E402

TAU = 2 * math.pi


def fur(name, a='#c98240', stripe='#8f5222', st=1.):
    """Tabby fur: dark bands round the body, the colour a little uneven, fine hair."""
    A, D = C(a), C(stripe)

    def f(q): n = q.fbm(16, 3, .6, 2); h = q.fbm((60, 60, 160), 3, .6, 4); w = np.sin(q.x * 58 + q.y * 20 + q.z * 40 + n * 5); c = mix(A, D, step(w, .25, .75) * .8 * st); c = sc(c, .74 + .52 * h); return dict(c=sc(c, 1 - .35 * step(q.ao, .15, .9)), h=h * .002, paint=0., rough=.9)
    m = Mat(name, f, avg=A * .85, rough=.9, spec=.15); m.w = m.detail = 1.5; return m


WHITE = fur('cat_white', '#f3ebdd', '#e2d3bd', .5)
DARK, PINK, EYE = S.flat('cat_dark', '#241c18', .5, dirt=0), S.flat('cat_pink', '#d98f86', .6, dirt=0), S.flat('cat_iris', '#b7c24a', .15, dirt=0, spec=.8)


def ring(x, z, w, h, n): return [(x, w * math.cos(TAU * i / n), z + h * math.sin(TAU * i / n)) for i in range(n)]


def skin(b, rows, m, front=False, back=False):
    """Skin over rings that follow each other to the right (+x) or upwards."""
    sid = b._sid(); n = len(rows[0])
    for p, q in zip(rows, rows[1:]):
        for i in range(n): k = (i + 1) % n; b.face((p[i], p[k], q[k], q[i]), m, None, .5, False, sid)
    if front: b.face(rows[0][::-1], m, None, .5)
    if back: b.face(rows[-1], m, None, .5)


def head(b, x, z, m):
    with b.at(x=x, z=z):
        skin(b, [ring(*r, 10) for r in ((-.056, -.008, .022, .020), (-.050, -.005, .037, .032), (-.034, 0, .052, .045), (-.004, .004, .062, .053), (.030, .001, .050, .044), (.052, -.004, .026, .026))], m, True, True)
        b.blob(-.056, 0, -.023, .017, .026, .0165, WHITE, 1, 0, 8, 4); b.face([(-.0745, .0062, -.0105), (-.0745, -.0062, -.0105), (-.0735, 0, -.0195)][::-1], PINK, None, .5)
        for s in (-1, 1):
            e = [(-.016, s * .057, .026), (.004, s * .012, .051), (.020, s * .052, .024)]; t = (-.004, s * .051, .096); c = np.mean([e[0], e[1], t], 0)
            for p, q in ((e[0], e[1]), (e[1], e[2]), (e[2], e[0])): b.face([p, q, t][::s], m, None, .5)
            b.face([tuple(np.asarray(p) * .70 + c * .30 + (-.0028, 0, .0006)) for p in (e[0], e[1], t)][::s], PINK, None, .5)
            o = np.array((-.0535, s * .0235, .0085)); n = np.array((-.90, s * .36, .22)); n /= np.linalg.norm(n); u = np.cross((0, 0, 1.), n); u /= np.linalg.norm(u); v = np.cross(n, u)
            for r_, w, d, a in ((.0128, 1., .0012, EYE), (.0100, .34, .0024, DARK)): b.face([tuple(o + n * d + u * r_ * w * math.cos(TAU * i / 6) + v * r_ * math.sin(TAU * i / 6)) for i in range(6)], a, None, .5)


def cat(b, x, y, z, rot, m, pose='sit', k=1., side=1):
    """rot 0: it looks to −x. pose: 'sit', or 'loaf' (lying, the paws folded in front of it). side −1: the tail lies on its other side."""
    old = b.r; b.r = np.random.default_rng([11] + [int(abs(round(float(v) * 50))) for v in (x, y, z)])
    with b.at(x=x, y=y, z=z, rot=rot, scale=k):
        if pose == 'sit':
            up = lambda cx, w, d, h, n=10: [(cx + w * math.cos(TAU * i / n), d * math.sin(TAU * i / n), h) for i in range(n)]
            skin(b, [up(*r) for r in ((.060, .108, .096, 0), (.055, .134, .117, .055), (.034, .115, .103, .132), (.004, .086, .082, .200), (-.022, .064, .066, .252), (-.043, .043, .045, .322))], m); hx, hz = -.060, .352
            skin(b, [ring(*r, 8) for r in ((-.108, .205, .013, .032), (-.094, .206, .040, .066), (-.050, .212, .047, .080))], WHITE, True)          # white chest
            for s in (-1, 1):
                b.tube([(-.050, s * .036, .22), (-.078, s * .038, .12), (-.084, s * .037, .048)], [.034, .025, .019], m, 6); b.tube([(-.083, s * .037, .054), (-.088, s * .037, .021), (-.118, s * .037, .017), (-.131, s * .037, .011)], [.0195, .0215, .0185, .009], WHITE, 6, caps=True)
                b.blob(.055, s * .080, .066, .087, .046, .072, m, 3, .05, 8, 5); b.tube([(.02, s * .108, .022), (-.050, s * .104, .019), (-.066, s * .103, .012)], [.0225, .0195, .009], WHITE, 6, caps=True)
            t = [(.165, 0, .032), (.198, -.080, .025), (.135, -.158, .023), (.03, -.174, .023), (-.06, -.163, .024), (-.10, -.146, .022)]; r = [.024, .024, .023, .022, .020, .011]
        else:
            skin(b, [ring(*r, 10) for r in ((-.155, .068, .035, .035), (-.130, .075, .064, .060), (-.07, .080, .081, .077), (.03, .083, .095, .082), (.12, .080, .095, .080), (.180, .064, .070, .061), (.21, .050, .036, .036))], m, True, True); hx, hz = -.160, .160; t = [(.18, .02, .03), (.196, -.075, .023), (.12, -.132, .021), (.02, -.142, .020), (-.06, -.130, .020)]; r = [.022, .022, .021, .019, .010]
            for s in (-1, 1): b.tube([(-.10, s * .050, .035), (-.165, s * .036, .022)], [.030, .021], m, 6); b.tube([(-.160, s * .036, .022), (-.196, s * .030, .019), (-.210, s * .029, .012)], [.0215, .0185, .009], WHITE, 6, caps=True)
        b.tube([(p[0], p[1] * side, p[2]) for p in t], r, m, 6, caps=True); head(b, hx, hz, m)
    b.r = old


if __name__ == '__main__':
    from shape import B
    from bake import Look, bake, show
    b = B('cats', 1); cat(b, 0, 0, 0, 0, fur('o'), 'sit', 1.15); n = len(b.mesh().tri); cat(b, .75, 0, 0, 0, fur('o'), 'loaf', 1.15); cat(b, 0, .8, 0, 180, fur('g', '#8d8a84', '#3f3d3b'), 'sit', 1.15); cat(b, .75, .8, 0, 90, fur('b', '#3a3633', '#262321'), 'sit', 1.15); cat(b, 1.4, .1, 0, -90, fur('w', '#e9e4da', '#b9a892'), 'loaf', 1.15); b.box(-.5, 2, -.5, 1.4, -.06, 0, S.concrete('c', '#a8a196'))
    m = b.mesh(); print('sit', n, 'triangles; all', len(m.tri)); d = bake(m, Look('balat'), 1024, 1024, n_sun=6, n_sky=12); show([d], sys.argv[1], eye=(-1.6, -2.4, 1.5), at=(.62, .25, .18), fov=30, size=(1100, 700), bg='#9fb6c8', aa=2)
