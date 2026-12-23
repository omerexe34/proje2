"""What stands on the edge of the street in Balat and Fener, above the lower quarter: pipe railings with rugs and flower boxes, a low parapet of old stones, plants that climb over the edge.
Pieces of 3 to 4.4 m that are set in runs (city.js, brink). x along the street, the lane lies at y > 0, the valley at y < 0; nothing reaches further into the lane than y = .11. One picture for all.

    python tools/bake/kit_balat.py edge_rail --draft --sheet folder --out file.glb          (always all of them)
"""
import math
import numpy as np
import houses as H
import kit_balat as KB
import surf as S
import tileroof as TR
from backs import both
from lettering import art
from surf import C, Mat, mix, sc
from noise import step

NAMES, SIZE = ('edge_rail', 'edge_box', 'edge_wall', 'edge_green'), (1024, 1536)


def start(name, seed): b = KB.B(name, seed); k = KB.Kit(seed, '#e9dfcf', '#efe8da', .7); b.extras = {}; return b, k
def finish(b, w): b.anim = [(0., 0., 0.)] * len(b.anim); b.extras = dict(kind='edge', wall=w); return b


def oldpaint(name, color, seed):
    """Oil paint on iron, laid on many times, chipped down to red lead and rust."""
    A = C(color)

    def f(q): n = q.fbm(7, 4, .62, seed); m = q.fbm(28, 3, .6, seed + 1); k = step(n * .6 + m * .4 + q.edge * .12, .60, .66); r = step(n * .5 + m * .5, .66, .72); c = sc(np.broadcast_to(A, (q.n, 3)), .78 + .5 * n); c = mix(c, sc(np.broadcast_to(C('#8c4a34'), (q.n, 3)), .7 + .6 * m), k); c = mix(c, C('#4a2c1e'), r * .8); return dict(c=c, h=(1 - k) * .0015, paint=0., rough=mix(np.full(q.n, .45, np.float32), .9, k))
    return Mat(name, f, avg=A * .8, rough=.5, spec=.5)


def cushion(b, pts, k, lf, bk, flower=None, share=.0, n=120, size=.10, seed=0):
    """Plants that hang over the edge: a row of lumps (x, y, z, rx, ry, rz) with sprays and single leaves around them, thickest on the side of the lane and on top."""
    r = np.random.default_rng(seed); P = np.array(pts, float); [b.blob(*p[:3], *(p[3:] * .86), bk, seed * 10 + i, .5, 8, 6) for i, p in enumerate(P)]; out = []
    for i in range(n):
        c = P[int(r.integers(len(P)))]; d = r.normal(size=3) + np.array((-.35, .35, .45)); d /= np.linalg.norm(d); p = c[:3] + d * c[3:] * r.uniform(.86, 1.16); m = flower if flower is not None and r.random() < share else lf; a = d * .8 + r.normal(size=3) * .45; a /= np.linalg.norm(a); t = np.cross(a, r.normal(size=3)); t /= np.linalg.norm(t); s = np.cross(a, t); L = size * r.uniform(.8, 1.35); q = [p, p + t * L * .5 + s * L * .42, p + t * L, p + t * L * .5 - s * L * .42]; b.face(q[::-1], m, [(.5, 1), (0, .5), (.5, 0), (1, .5)])
    for i in range(max(6, n // 6)): c = P[int(r.integers(len(P)))]; d = r.normal(size=3) + np.array((-.4, .4, .5)); d /= np.linalg.norm(d); KB.tuft(b, c[:3] + d * c[3:] * .95, d, size * 1.75 * r.uniform(.8, 1.3), bk)


def pot(b, x, y, z, k, *a, **kw):
    """The pots of the kit look towards -y; here the lane is on the other side."""
    with b.at(x=x, y=y, z=z, rot=180): KB.pot(b, 0, 0, 0, k, *a, **kw)


def grass(b, x, y, k_, m, h):
    with b.at(x=x, y=y, rot=180): KB.grass(b, -.12, .12, 0, 0, m, k_, h)


def posts(b, xs, m, z=.94):
    """Cast iron posts with a ball, let into the kerb with lead."""
    for x in xs: b.lathe([(.075, 0), (.070, .05), (.045, .08), (.038, .16), (.038, .42), (.050, .45), (.050, .51), (.036, .54), (.034, z - .12), (.048, z - .09), (.048, z - .03), (.030, z), (.046, z + .04), (.044, z + .08), (0, z + .11)], m, 10, x, 0, 0)


def rails(b, w, m, bend=.0, zs=(.48, .86)):
    for i, z in enumerate(zs): b.tube([(-.02, 0, z), (w * .30, 0, z - bend * .2), (w * .52, -bend * (1 - .5 * i), z - bend * .55), (w * .74, 0, z - bend * .2), (w + .02, 0, z)] if bend else [(-.02, 0, z), (w + .02, 0, z)], .024, m, 7, caps=True)


def edge_rail():
    """Railing of two pipes, one of them bent by a car long ago; a rug is hung out to air on it."""
    w = 4.0; b, k = start('edge_rail', 501); m = oldpaint('edge_green', '#2f5a4c', 3); posts(b, (.35, 2.3), m); rails(b, w, m, .10); r = b.r
    kl = S.printed('edge_kilim', art(KB.kilim(7)), .22, .9); x0, x1 = 1.02, 1.86; n = 5; rows = [(-.10, .22), (-.075, .50), (-.045, .80), (-.022, .888), (.0, .902), (.026, .888), (.044, .72), (.055, .50), (.050, .30)]; g = lambda i, j: (x0 + (x1 - x0) * i / n, rows[j][0] + .010 * math.sin(i * 2.1 + j * .6), rows[j][1] + .012 * math.sin(i * 1.7)); sid = b._sid()
    for j in range(len(rows) - 1):
        for i in range(n): q = (g(i + 1, j), g(i, j), g(i, j + 1), g(i + 1, j + 1)); uv = [((i + 1) / n, 1 - j / 8), (i / n, 1 - j / 8), (i / n, 1 - (j + 1) / 8), ((i + 1) / n, 1 - (j + 1) / 8)]; [(b.face([tuple(np.add(v, (0, -.004 * z_, .0))) for v in (q[a], q[c], q[d])][::1 if z_ else -1], kl, [uv[a], uv[c], uv[d]][::1 if z_ else -1], .5, smooth=sid + z_)) for z_ in (0, 1) for a, c, d in ((0, 1, 2), (0, 2, 3))]
    [b.face([(x0 + (x1 - x0) * (i + a) / 14, .052, .300 if a < 1.1 else .24) for a in (.1, .9)] + [(x0 + (x1 - x0) * (i + .5) / 14, .055, .235)], k.cream, flip=True) for i in range(14)]          # fringes
    pot(b, 3.45, -.02, 0, k, s=1.05, flower=0, h=.34); pot(b, 3.02, .0, 0, k, S.flat('edge_tin', '#c9a233', .4, vary=.1), 1.0, 'tin', h=.40); lf, bk = KB.IVY; cushion(b, [(2.32, -.12, .18, .24, .14, .24), (2.62, -.18, .06, .30, .16, .16), (2.36, -.05, .55, .10, .09, .22), (2.34, -.04, .84, .12, .10, .10)], k, lf, bk, n=40, size=.105, seed=5)
    for x in np.arange(.2, 3.9, .3): grass(b, x, .06, 1, lf, .11) if r.random() < .5 else None
    return finish(b, w)


def edge_box():
    """Railing with flower boxes that hang on its outer side, and somebody's birdcage hook with a lantern."""
    w = 4.0; b, k = start('edge_box', 502); m = oldpaint('edge_blue', '#33566b', 5); posts(b, (.30, 2.30), m); rails(b, w, m); wood = S.wood('edge_wood', '#8a6a48', 'u', 0, .7, 4); lf = S.leaf('edge_l', '#4f7f35', '#93b350', 3); bk = KB.hedge('edge_b', '#46702d', '#86a848', 4, .10); fl = (S.leaf('edge_f1', '#c22f52', '#ef7d92', 5), S.leaf('edge_f2', '#d8572c', '#f3a24f', 6))
    for i, (x0, x1) in enumerate(((.62, 1.92), (2.62, 3.72))):
        b.box(x0, x1, -.27, -.05, .60, .78, wood, ''); [b.tube([(x, .0, .885), (x, -.05, .84), (x, -.05, .60), (x, -.27, .585)], .009, k.iron, 4) for x in (x0 + .15, x1 - .15)]; n = 3; L = x1 - x0
        cushion(b, [(x0 + L * (j + .5) / n, -.16 + .02 * (j % 2), .86 + .03 * (j % 2), .25, .15, .14) for j in range(n)] + [(x0 + L * (j + .5) / 2, -.29, .66, .22, .10, .17) for j in range(2)], k, lf, bk, fl[i], .48, 62, .098, 11 + i)
    KB.cat(b, 2.02, -.12, 0, KB.fur('edge_cat', '#d58a45', '#a9602a', bib=.22), 205, 'sit', 1.15); pot(b, 3.90, -.03, 0, k, s=.95, flower=2, h=.30); [grass(b, x, .06, 1, lf, .12) for x in (.5, 1.2, 2.7, 3.3)]
    return finish(b, w)


def edge_wall():
    """Low parapet of rubble under old coping stones; at one end two of them have fallen, weeds grow in the gap. Pots and oil tins stand on it."""
    w = 4.4; b, k = start('edge_wall', 503); r = b.r; ru = S.stone('edge_rubble', 'rubble', ('#b3a68f', '#978b76', '#c6baa2', '#857a69'), '#8f836d', .24, dirt=.55, moss=.35, seed=11); cp = S.stone('edge_cope', 'smooth', ('#b9ae99', '#d0c5af'), seed=5, dirt=.6, chip=1.); y0, y1, h = -.30, .045, .40
    xs = [0, .72, 1.38, 2.14, 2.80, 3.42]; b.box(0, 3.42, y0, y1, -.6, h, ru, 'tu'); [b.box(a, c, y0, y1, -.6, z, ru, 'ul') for a, c, z in ((3.42, 3.78, .27), (3.78, 4.08, .13))]; [b.blob(x, y, z, a, c, d, ru, i, .5, 7, 5) for i, (x, y, z, a, c, d) in enumerate(((3.55, -.10, .30, .15, .13, .08), (3.95, -.16, .17, .13, .12, .08), (4.17, -.02, .05, .12, .085, .08), (4.27, -.22, .05, .09, .10, .07)))]
    for a, c in zip(xs, xs[1:]):
        dz, t, o = .012 * r.normal(), 1.6 * r.normal(), .012 * r.normal()
        with b.at(x=c, y=o, z=h + dz, ry=t * .5, rx=t, rot=180): b.bevbox(.008, c - a - .008, -y1 - .040, -y0 + .045, -.01, .090, cp, .020, '')
    lf, bk = S.leaf('edge_l', '#4f7f35', '#93b350', 3), KB.hedge('edge_b', '#46702d', '#86a848', 4, .10); pot(b, .42, -.12, .505, k, s=1.15, flower=0, h=.36); pot(b, .98, -.14, .50, k, S.flat('edge_tin', '#c9a233', .4, vary=.1), 1.05, 'tin', h=.42); pot(b, 2.42, -.13, .50, k, s=.95, flower=1, h=.30); pot(b, 2.02, -.15, .50, k, S.flat('edge_tin2', '#a8443a', .4, vary=.1), .95, 'tin', flower=3, h=.34)
    cushion(b, [(3.62, -.14, .40, .16, .12, .14), (3.9, -.2, .26, .16, .12, .14), (3.30, -.36, .34, .34, .10, .22), (2.9, -.38, .20, .30, .08, .24)], k, lf, bk, S.leaf('edge_f3', '#d9566f', '#f2a5b0', 8), .20, 40, .10, 21)
    [grass(b, x, y1 + .005, 2, lf, .15) for x in (.2, .9, 1.7, 2.3, 3.1, 3.6, 4.0)]; return finish(b, w)


def edge_green():
    """Bougainvillea and ivy that come up from the gardens below and pour over the edge around an old pipe rail."""
    w = 3.6; b, k = start('edge_green', 504); m = oldpaint('edge_green', '#2f5a4c', 3); posts(b, (.30, 2.9), m); rails(b, w, m); lf, bk = S.leaf('edge_l', '#4f7f35', '#93b350', 3), KB.hedge('edge_b', '#46702d', '#86a848', 4, .10); f = S.leaf('edge_f4', '#a92a78', '#e564ab', 9); fb = KB.hedge('edge_fb', '#5b6f34', '#96a34c', 6, .10, ('#c23a8c', '#dd62a6', '#a42f7a'), .55)
    cushion(b, [(.55, -.16, .50, .34, .17, .34), (1.05, -.20, .62, .42, .18, .40), (1.6, -.18, .50, .40, .18, .36), (1.2, -.42, .22, .55, .18, .34), (1.95, -.20, .26, .30, .15, .24)], k, lf, fb, f, .62, 96, .115, 31); cushion(b, [(2.45, -.16, .20, .34, .13, .22), (2.95, -.12, .42, .20, .12, .30), (3.25, -.16, .16, .30, .13, .18), (2.92, -.05, .80, .13, .09, .12)], k, KB.IVY[0], KB.IVY[1], n=48, size=.112, seed=33)
    [b.tube(p, .012, k.bark, 4) for p in ([(1.0, -.2, .9), (.75, -.05, 1.18), (.55, .0, 1.22)], [(1.5, -.2, .8), (1.75, -.1, 1.10), (2.0, -.05, 1.08)])]; cushion(b, [(.58, -.0, 1.20, .15, .10, .09), (1.98, -.05, 1.07, .16, .10, .09)], k, lf, fb, f, .75, 20, .10, 35); return finish(b, w)


# ==================================================================================================== baking
def eyes():
    """Behind and above the rider, on the lane; a few looks back (mirror)."""
    P = [(-x, y, z + .10 * x) for x in (5, 7, 10, 14, 20, 30, 45) for y, z in ((.9, 3.0), (2.0, 3.4), (3.4, 3.8), (5.0, 3.4))] + [(-x, 1.2, 1.9 + .1 * x) for x in (4, 8, 16)] + [(4 + x, y, 2.6 - .05 * x) for x in (4, 9, 18) for y in (1.2, 3.6)]; return np.array(P, np.float32)


def weight(d):
    c = d.V[d.tri].mean(1); n = d.fn; w = np.array([min(1.6, getattr(m, 'w', 1.0)) for m in d.mats])[d.mat]; w = np.where(n[:, 1] < -.5, w * .30, w); w = np.where(c[:, 2] < .0, w * .3, w); return np.where(n[:, 0] > .7, w * .5, w)


def bake_set(look, draft=False, names=NAMES, size=None):
    from bake import bake_many
    f = globals(); ms = [f[n]().mesh() for n in names]; print('edges', {m.name: len(m.tri) for m in ms}, flush=True); W, H_ = size or SIZE; k = 2 if draft else 1
    r = bake_many(ms, look, W // k, H_ // k, n_sun=6 if draft else 14, n_sky=8 if draft else 32, cams=eyes(), eye=np.array([(-8, 2.5, 3.8)], np.float32), weight=weight, low=1.0, min_vis=0.0, rounded=True, rear=True, gloss=4 if draft else 8)
    for m in r: m.atlas = 'edges'
    return r
