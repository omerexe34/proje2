"""What stands on the edge of the street in Balat and Fener, above the lower quarter: pipe railings with rugs and flower boxes, a low parapet of old stones, plants that climb over the edge.
Pieces of 3 to 4.4 m that are set in runs (city.js, brink). x along the street, the lane lies at y > 0, the valley at y < 0; nothing reaches further into the lane than y = .11. One picture for all.

    python tools/bake/kit_balat.py edge_rail --draft --sheet folder --out file.glb          (always all of them)
"""
import math
import numpy as np
import houses as H
import kit_balat as KB
import kit_pots as KP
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


LOOK = (-.55, .62, .50)                                                          # where the plants are seen from: the rider comes from the left, on the lane, the camera above


def grass(b, x, y, k_, m, h):
    with b.at(x=x, y=y, rot=180): KB.grass(b, -.12, .12, 0, 0, m, k_, h)


def posts(b, xs, m, z=.94):
    """Cast iron posts with a ball, let into the kerb with lead."""
    for x in xs: b.lathe([(.075, 0), (.068, .055), (.040, .085), (.037, .42), (.050, .45), (.050, .51), (.036, .54), (.034, z - .12), (.048, z - .09), (.048, z - .03), (.030, z), (.047, z + .05), (0, z + .11)], m, 10, x, 0, 0)


EDGE_ = .125                                                                     # so far does the kerb reach behind the rail; what stands farther out needs a stone of its own


def ledge(b, x, y, w=.17):
    """Slab that juts out of the wall under the kerb, for pots on the outer side of the railing."""
    st = S.stone('edge_ledge', 'smooth', ('#a79c88', '#c2b7a2'), seed=6, dirt=.6); b.box(x - w, x + w, y - .15, -EDGE_ + .02, -.075, 0, st, 'f'); [b.prism([(-EDGE_, -.30), (-EDGE_, -.075), (y - .08, -.075), (y - .02, -.14)], u - .04, u + .04, st, axis='x') for u in ((x - w + .08, x + w - .08) if w > .3 else (x,))]


END = .075                                                                       # a piece begins and ends with a post: no pipe ever ends in the air, and where two pieces meet two posts stand side by side


RUG = [(-.10, .22), (-.068, .447), (-.054, .697), (-.022, .888), (.0, .902), (.026, .888), (.044, .72), (.055, .50), (.050, .30)]          # (y, z) of its rows: hem over the valley … top … hem towards the lane; the two halves are divided alike, see rug()


def rails(b, w, m, bend=.0, zs=(.48, .86)):
    for i, z in enumerate(zs): b.tube([(END, 0, z), (w * .28, 0, z - bend * .2), (w * .41, -bend * (1 - .5 * i), z - bend * .55), (w * .52, 0, z - bend * .2), (w * .58, 0, z), (w - END, 0, z)] if bend else [(END, 0, z), (w - END, 0, z)], .024, m, 7, caps=False)


def edge_rail():
    """Railing of two pipes, one of them bent by a car long ago; a rug is hung out to air on it."""
    w = 4.0; b, k = start('edge_rail', 501); m = oldpaint('edge_green', '#2f5a4c', 3); posts(b, (END, 2.3, w - END), m); rails(b, w, m, .10); r = b.r
    kl = S.printed('edge_kilim', art(KB.kilim(7)), .22, .9); x0, x1 = 1.02, 1.86; n = 5; rows = RUG; sid = b._sid()
    # it lies over the bent pipes: `give` = how far each row is pushed towards the street where the bend is deepest, and how far it sinks there; the lining lies inside, 4 mm away, on both halves (under the top on the pipe)
    dent = lambda x: min(max((x - w * .28) / (w * .13), 0.), max(1 - (x - w * .41) / (w * .11), 0.), 1.); give = [(.050, 0.), (.072, 0.), (.060, .02), (.050, .040), (.050, .040), (.050, .040), (.030, .02), (.0, 0.), (.0, 0.)]; lining = lambda j: (0, .004 if j < 3 else -.004 if j > 5 else 0, -.004 if 3 <= j <= 5 else 0)
    g = lambda i, j: (x0 + (x1 - x0) * i / n, rows[j][0] + .010 * math.sin(i * 2.1 + j * .6) - give[j][0] * dent(x0 + (x1 - x0) * i / n), rows[j][1] + .012 * math.sin(i * 1.7) - give[j][1] * dent(x0 + (x1 - x0) * i / n))
    for j in range(len(rows) - 1):
        for i in range(n): q = (g(i + 1, j), g(i, j), g(i, j + 1), g(i + 1, j + 1)); uv = [((i + 1) / n, 1 - j / 8), (i / n, 1 - j / 8), (i / n, 1 - (j + 1) / 8), ((i + 1) / n, 1 - (j + 1) / 8)]; at = (j, j, j + 1, j + 1); [(b.face([tuple(np.add(q[e], lining(at[e]) if z_ else (0, 0, 0))) for e in (a, c, d)][::1 if z_ else -1], kl, [uv[a], uv[c], uv[d]][::1 if z_ else -1], .5, smooth=sid + z_)) for z_ in (0, 1) for a, c, d in ((0, 1, 2), (0, 2, 3))]
    [b.face([(x0 + (x1 - x0) * (i + a) / 14, .052, .300 if a < 1.1 else .24) for a in (.1, .9)] + [(x0 + (x1 - x0) * (i + .5) / 14, .055, .235)], k.cream, flip=True) for i in range(14)]          # fringes
    ledge(b, 3.28, -.18, .46); KP.potted(b, 3.00, -.17, 0, 'oleander', 'bucket:blue', .95, LOOK, n=8); KP.potted(b, 3.56, -.18, 0, 'lemon', 'clay2', .98, LOOK, n=9); lf = S.leaf('edge_l', '#4f7f35', '#93b350', 3); iv, sh = KP.leaf('ivy'), KP.leaf('strand')
    KP.bush(b, (2.32, -.05, .42), (.12, .08, .42), iv, 7, .78, LOOK, dark=KP.core(), low=-1, heart=.8); KP.bush(b, (2.58, -.12, .05), (.30, .13, .09), iv, 3, .82, LOOK, dark=KP.core())          # ivy climbs the post and runs along the pipe
    [KP.shoot(b, p, (-.12, .9, .35), sh, .9) for p in ([(2.24, .02, .86), (2.02, .035, .92), (1.94, .045, .74), (1.95, .045, .50)], [(2.36, .03, .88), (2.62, .035, .91), (2.74, .04, .72), (2.73, .04, .46)])]
    for x in np.arange(.2, 3.9, .3): grass(b, x, .06, 1, lf, .11) if r.random() < .5 else None
    return finish(b, w)


def edge_box():
    """Railing with flower boxes that hang on its outer side, and somebody's birdcage hook with a lantern."""
    w = 4.0; b, k = start('edge_box', 502); m = oldpaint('edge_blue', '#33566b', 5); posts(b, (END, 2.27, w - END), m); rails(b, w, m); wood = S.wood('edge_wood', '#8a6a48', 'u', 0, .7, 4); lf = S.leaf('edge_l', '#4f7f35', '#93b350', 3); sh = KP.leaf('strand')
    for i, (x0, x1) in enumerate(((.62, 1.92), (2.62, 3.72))):
        b.box(x0, x1, -.27, -.05, .60, .78, wood, ''); [b.tube([(x, .0, .885), (x, -.05, .84), (x, -.05, .60), (x, -.27, .585)], .009, k.iron, 4) for x in (x0 + .15, x1 - .15)]; L = x1 - x0; m = (x0 + x1) / 2; q = np.array((L * .47, .150, .125))
        KP.bush(b, (m, -.16, .845), q, KP.leaf('geranium'), 11 - i, .96, LOOK, dark=KP.core(), heart=.74); [KP.heads(b, (m, -.15, .885), q * (.98, 1., 1.), KP.leaf(c), 5, 1., LOOK, .10) for c in (('red', 'salmon'), ('pink', 'white'))[i]]
        [KP.shoot(b, [(x, -.10, .80), (x + .01, -.030, .82), (x + .03, -.022, .64), (x + .02 + .03 * j, -.024, .36 + .05 * j)], (-.12, .9, .3), sh, .86) for j, x in enumerate((x0 + .20, m + .04, x1 - .16)[:3 - i])]          # ivy in front of the box
    KB.cat(b, 1.98, -.005, 0, KB.fur('edge_cat', '#d58a45', '#a9602a'), 180, 'sit', .92, -1); ledge(b, 3.62, -.24); KP.potted(b, 3.62, -.24, 0, 'olive', 'tin:green', .84, LOOK, n=8); [grass(b, x, .06, 1, lf, .12) for x in (.5, 1.2, 2.7, 3.3)]
    return finish(b, w)


def edge_wall():
    """Low parapet of rubble under old coping stones; at one end two of them have fallen, weeds grow in the gap. Pots and oil tins stand on it."""
    w = 4.4; b, k = start('edge_wall', 503); r = b.r; ru = S.stone('edge_rubble', 'rubble', ('#b3a68f', '#978b76', '#c6baa2', '#857a69'), '#8f836d', .24, dirt=.55, moss=.35, seed=11); cp = S.stone('edge_cope', 'smooth', ('#b9ae99', '#d0c5af'), seed=5, dirt=.6, chip=1.); y0, y1, h = -.30, .045, .40
    xs = [0, .72, 1.38, 2.14, 2.80, 3.42]; b.box(0, 3.42, y0, y1, -.6, h, ru, 'tu'); [b.box(a, c, y0, y1, -.6, z, ru, 'ul') for a, c, z in ((3.42, 3.78, .27), (3.78, 4.08, .13))]; [b.blob(x, y, z, a, c, d, ru, i, .5, 7, 5) for i, (x, y, z, a, c, d) in enumerate(((3.55, -.10, .30, .15, .13, .08), (3.95, -.16, .17, .13, .12, .08), (4.17, -.02, .05, .12, .085, .08), (4.27, -.22, .05, .09, .10, .07)))]
    for a, c in zip(xs, xs[1:]):
        dz, t, o = .012 * r.normal(), 1.6 * r.normal(), .012 * r.normal()
        with b.at(x=c, y=o, z=h + dz, ry=t * .5, rx=t, rot=180): b.bevbox(.008, c - a - .008, -y1 - .040, -y0 + .045, -.01, .090, cp, .020, '')
    lf = S.leaf('edge_l', '#4f7f35', '#93b350', 3); sh = KP.leaf('strand'); KP.potted(b, .40, -.13, .495, 'geranium', 'clay', 1.08, LOOK, n=8, h=6); KP.potted(b, .93, -.14, .495, 'basil', 'tin:gold', .92, LOOK, size=1.06, n=9); KP.potted(b, 1.47, -.02, .495, 'ivy', 'clay2', .84, LOOK, n=8, tails=3, L=.60, top=5); KP.potted(b, 1.98, -.14, .495, 'hydrangea', 'bucket:white', .95, LOOK, n=7, h=5); KP.potted(b, 2.50, -.13, .495, 'geranium', 'clay1', .86, LOOK, col='pink', n=7, h=5)
    KP.bush(b, (3.74, -.15, .27), (.44, .13, .15), KP.leaf('ivy'), 7, .84, LOOK, dark=KP.core(), heart=.7); KP.heads(b, (3.72, -.13, .32), (.42, .13, .14), KP.leaf('pink'), 5, .72, LOOK)          # ivy and red valerian in the gap
    KP.shoot(b, [(3.52, -.04, .40), (3.40, .085, .42), (3.37, .100, .30), (3.42, .096, .06)], (-.12, .9, .3), sh, .9)
    [grass(b, x, y1 + .005, 2, lf, .15) for x in (.2, .9, 1.7, 2.3, 3.1, 3.6, 4.0)]; return finish(b, w)


def edge_green():
    """Bougainvillea and ivy that come up from the gardens below and pour over the edge around an old pipe rail."""
    w = 3.6; b, k = start('edge_green', 504); m = oldpaint('edge_green', '#2f5a4c', 3); posts(b, (END, 1.5, 2.9, w - END), m); rails(b, w, m); bo, bl, iv, sh = (KP.leaf(n) for n in ('bougain', 'bougain_leaf', 'ivy', 'strand'))
    for c, q, n in (((.50, -.13, .56), (.32, .13, .36), 7), ((1.12, -.15, .68), (.40, .15, .40), 11), ((1.74, -.14, .48), (.36, .13, .34), 8)): KP.bush(b, c, q, bo, n, 1.24, LOOK, dark=KP.core(), low=-.6, up=.3, heart=.56)
    KP.bush(b, (1.10, -.14, .10), (.96, .15, .16), bl, 8, 1.06, LOOK, dark=KP.core(), up=-.2, heart=.66); KP.bush(b, (2.92, -.07, .46), (.13, .09, .44), iv, 7, .86, LOOK, dark=KP.core(), low=-1, heart=.8); KP.bush(b, (2.80, -.13, .12), (.62, .13, .15), iv, 7, .92, LOOK, dark=KP.core(), heart=.8)
    [KP.shoot(b, p, (-.12, .9, .35), sh, .95) for p in ([(2.86, .02, .88), (2.62, .035, .92), (2.52, .045, .72), (2.53, .045, .46)], [(2.98, .03, .88), (3.22, .035, .91), (3.35, .04, .72), (3.34, .04, .44)])]
    [b.tube(p, .012, k.bark, 4) for p in ([(1.0, -.2, .9), (.75, -.05, 1.18), (.55, .0, 1.22)], [(1.5, -.2, .8), (1.75, -.1, 1.10), (2.0, -.05, 1.08)])]
    for x, y, z in ((.56, -.0, 1.18), (.80, -.05, 1.08), (1.98, -.05, 1.05)): KP.card(b, (x, y, z), (-.3, .1, .9), LOOK, bo, .74, (-.2, .3, .9))          # shoots that stand out
    return finish(b, w)


# ==================================================================================================== baking
def eyes():
    """Behind and above the rider, on the lane; a few looks back (mirror)."""
    P = [(-x, y, z + .10 * x) for x in (5, 7, 10, 14, 20, 30, 45) for y, z in ((.9, 3.0), (2.0, 3.4), (3.4, 3.8), (5.0, 3.4))] + [(-x, 1.2, 1.9 + .1 * x) for x in (4, 8, 16)] + [(4 + x, y, 2.6 - .05 * x) for x in (4, 9, 18) for y in (1.2, 3.6)]; return np.array(P, np.float32)


def weight(d):
    c = d.V[d.tri].mean(1); n = d.fn; w = np.array([min(1.6, getattr(m, 'w', 1.0)) for m in d.mats])[d.mat]; w = np.where(n[:, 1] < -.5, w * .30, w); w = np.where(c[:, 2] < .0, w * .3, w); return np.where(n[:, 0] > .35, w * .4, w)          # (what looks to the right is seen in the mirror only)


def rug(m):
    """The half of the rug that hangs over the valley is hardly ever seen (the camera that turns round the rider), so the bakery gives it a few points of the picture, and it was a field of coloured blocks.
    It is woven, both halves show the same: every triangle gets the picture of its counterpart towards the lane (left and right change places, so that the diagonals of the two grids fall together)."""
    T = m.V[m.tri]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]; name = np.array([x.name for x in m.mats])[m.mat]; k = np.array(['kilim' in q for q in name]); c = T.mean(1); done = 0
    col = np.round((T[..., 0] - 1.02) / .84 * 5).astype(int); near = np.nonzero(k & (n[:, 1] > .6) & (c[:, 1] > -.03))[0]; level = lambda t, z: np.abs(t[..., None] - np.array(z)).argmin(-1); hem = level(T[..., 2], [z for _, z in RUG[:4]]), level(T[..., 2], [z for _, z in RUG[:4:-1]])
    there = {frozenset(zip(col[t], hem[1][t])): t for t in near}
    far = np.nonzero(k & (n[:, 1] < -.6) & (c[:, 1] < -.03))[0]
    for t in far:
        at = [(5 - i, j) for i, j in zip(col[t], hem[0][t])]; o = there.get(frozenset(at))
        if o is not None: q = list(zip(col[o], hem[1][o])); f = [q.index(e) for e in at]; m.at[t] = m.at[o][f]; m.uvt[t] = m.uvt[o][f]; done += 1
    print(f'  rug: {done} triangles of the valley half have the picture of the other half, {len(far)} look that way'); assert done >= 30, done


def bake_set(look, draft=False, names=NAMES, size=None):
    from bake import bake_many
    KP.light(look); f = globals(); ms = [KP.closed(f[n]().mesh()) for n in names]; print('edges', {m.name: len(m.tri) for m in ms}, flush=True); W, H_ = size or SIZE; k = 2 if draft else 1
    with KP.no_backs(): r = bake_many(ms, look, W // k, H_ // k, n_sun=6 if draft else 14, n_sky=8 if draft else 32, cams=eyes(), eye=np.array([(-8, 2.5, 3.8)], np.float32), weight=weight, low=.6, min_vis=0.0, rounded=True, rear=True, gloss=4 if draft else 8)
    for m in r: m.atlas = 'edges'
    [rug(m) for m in r if m.name == 'edge_rail' and not draft]
    return r
