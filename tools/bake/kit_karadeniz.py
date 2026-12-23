"""Black Sea kit "karadeniz": houses of stone and chestnut wood, huts, granary, tea station, tea house, water mill, waterfall, tea cable, rope bridge,
stone bridge, tin and tile roofs to ride on, a far hill with tea and houses → assets/models/kit_karadeniz.glb

    python tools/bake/kit_karadeniz.py                        # bakes every set and writes the kit
    python tools/bake/kit_karadeniz.py --sets konak_a,mill    # only some sets; finished ones wait in the cache
    python tools/bake/kit_karadeniz.py --export               # writes the kit from the cache          (then: node tools/kits.mjs)
    python tools/bake/kit_karadeniz.py --view out             # test pictures of every model from the cache
Models: kit_karadeniz_houses.py, kit_karadeniz_ride.py (rideable things, cable), kit_karadeniz_land.py (waterfall, far hill); materials: kit_karadeniz_mats.py.
Plants of this map: kit_karadeniz_green.py (its own kit)."""
import argparse, math, os, pickle, sys, tempfile, time, traceback
import numpy as np
import bake as K
import kit_karadeniz_houses as H
import kit_karadeniz_land as LAND
import kit_karadeniz_ride as RD
import kit_karadeniz_round as RND
import kit_uludag_green as G
from bake import bake, bake_many, save_kit, show
from kit_street import slim
from look import ROOT, Look, tone, untone
from shape import B

_mirror = K.reflect


def _soft(sc, look, P, N, NG, eye, rough, *a, **kw):
    """Reflections that fade in with the wetness; without this every damp spot has a hard edge where the baker starts to trace them (roughness .62)."""
    return _mirror(sc, look, P, N, NG, eye, rough, *a, **kw) * np.clip((.62 - rough) / .12, 0, 1)[:, None]


K.reflect = _soft                                                               # only in this process

EYES = np.array([(-14., -5., 3.6)], np.float32)                                 # reflections as seen from behind the rider
MODELS = {**H.PROPS, **RD.PROPS, **LAND.PROPS}
WEIGHT, LOW, CAMS = {**getattr(H, 'WEIGHT', {}), **RD.WEIGHT, **LAND.WEIGHT}, {**getattr(H, 'LOW', {}), **RD.LOW, **LAND.LOW}, {**RD.CAMS, **LAND.CAMS}

# set: (width, height of the picture, models, WebP quality)
SETS = {
    'konak_a': (1536, 1536, ['konak_a'], 76), 'konak_b': (1536, 1536, ['konak_b'], 76), 'konak_c': (1536, 1536, ['konak_c'], 76), 'konak_d': (1536, 1536, ['konak_d'], 76),
    'huts': (1536, 1536, ['hut_yayla_a', 'hut_yayla_b'], 76), 'serender': (1536, 1024, ['serender'], 76), 'tea_station': (1536, 1024, ['tea_station'], 76), 'tea_house': (1536, 1024, ['tea_house'], 76), 'mill': (1536, 1536, ['mill', 'mill_channel'], 76), 'wheel': (768, 768, ['mill_wheel'], 78),
    'rope': (1536, 1280, ['rope_bridge_16'], 78), 'arch': (1536, 1024, ['arch_bridge_12'], 78), 'tin': (1536, 1024, ['tin_roof_10'], 78), 'side': (1024, 1536, ['side_roof_12'], 76), 'dock': (1024, 1024, ['loading_dock_9'], 78), 'cable': (1024, 768, ['cable_post', 'cable_basket'], 78),
    'fall': (1536, 1536, ['waterfall'], 74), 'hill': (1024, 1024, ['hill_village_far'], 78),
}
ALL_ROUND = ('rope', 'arch', 'cable', 'serender', 'dock')                       # seen from both sides
ROOFED = ('konak_a', 'konak_b', 'konak_c', 'konak_d', 'hut_yayla_a', 'hut_yayla_b', 'tea_station', 'tea_house', 'mill')      # get their back slope at the export
FROM_ABOVE = ('konak_b', 'konak_d')                                               # the tops of their chimneys stand higher than the usual cameras
PASSED = ('side_roof_12', 'tin_roof_10')                                        # stand beside or across the trail and are only passed from the left


def build(name):
    """Mesh of a model. Boards and posts stay plain boxes (their worn edges are in the picture). The trail passes houses from left to right: small faces
    that look to the right are never seen, they are left out. (Only as long as nobody knows better: where tools/bake/seen.json has the real places of the camera, the baker decides.)"""
    B.lite = True; b = MODELS[name](); b.extras.update({'smoke': [[round(float(v), 2) for v in p] for p in b.smoke]} if hasattr(b, 'smoke') else {}); m = b.mesh()      # smoke: mouths of the chimneys
    from bake import real
    if name not in real() and (m.extras.get('kind') == 'house' or name in PASSED): pa = np.bincount(m.poly, m.area)[m.poly]; m.keep(~((m.fn[:, 0] > .75) & (pa < .40)))
    m.lids = lids(m); return m


def lids(m):
    """What the export adds to a house (its right gable, the dark sheets behind the front): with that in place the baker knows where one can really look into it."""
    L = [t for y, x0, x1, z0, z1 in SHEETS.get(m.name, ()) for t in (((x0, y, z0), (x1, y, z0), (x1, y, z1)), ((x0, y, z0), (x1, y, z1), (x0, y, z1)))]
    if m.name in GABLES:
        T = m.V[m.tri]; c = T.mean(1)[:, 0]; k = (m.fn[:, 0] < -.95) & (c < 4); h, e = np.histogram(c[k], np.arange(-4, 20, .04), weights=m.area[k]); x = e[np.argmax(h)] + .02; r = (m.fn[:, 0] > .95) & (c > x + 3); W = T[k & (np.abs(c - x) < .06)].copy()
        if m.area[r].sum() > 20: h, e = np.histogram(c[r], np.arange(-4, 20, .04), weights=m.area[r]); xr = e[np.argmax(h)] + .02
        else: xr = float(m.extras['wall'])
        W[..., 0] = xr + .01; L += W.tolist()
    return np.asarray(L, float).reshape(-1, 3, 3)


def cams(key, ms):
    """From where the models of a set are seen."""
    lo, hi = np.min([m.V.min(0) for m in ms], 0), np.max([m.V.max(0) for m in ms], 0); box = object.__new__(K.Mesh); box.V = np.array([lo, hi]); n = SETS[key][2][0]; c = CAMS[n](box) if n in CAMS else K.eyes(box); c = np.concatenate([c, [(lo[0] - 12., lo[1] - 12., hi[2] + 5.), ((lo[0] + hi[0]) / 2, lo[1] - 14., hi[2] + 5.)]]).astype(np.float32) if key in FROM_ABOVE else c; return np.concatenate([c, G.allround(box)]) if key in ALL_ROUND else c


def bake_wheel(look, w, h, sun, sky, turns=6):
    """The mill wheel turns about x, so no face may be missing and its light has to be right in every position: it is baked lying on its side, with the side that
    the rider sees (-x) up, once for each of several suns around its axle; the picture is the mean of them."""
    import copy
    B.lite = True; b = MODELS['mill_wheel'](); b.v = [(z, y, -x) for x, y, z in b.v]; m = b.mesh(); a = np.arange(16) * 2 * np.pi / 16; cs = np.concatenate([np.column_stack([r * np.cos(a), r * np.sin(a), np.full(16, z)]) for r, z in ((9., .3), (8., 4.), (5., 9.))]).astype(np.float32); out = None; pic = 0
    for i in range(turns):
        l = copy.copy(look); t = 2 * np.pi * i / turns; e = np.radians(42); l.dir = np.array((math.cos(t) * math.cos(e), math.sin(t) * math.cos(e), math.sin(e))); d = bake(m, l, w, h, n_sun=sun, n_sky=sky, gloss=6, rounded=True, eye=EYES, cams=cs, low=1.0, verbose=not i); pic = pic + d.rgba.astype(np.float32) / turns
        if out is None: out = d
        else: assert np.array_equal(out.at, d.at)
    n = np.random.default_rng(1).normal(0, 1, (4000, 3)); n = (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32); E = lambda N, S: (look.env(n) * np.clip(n @ N, 0, 1)[:, None]).mean() * 4 + look.sun.mean() / math.pi * S
    k = E(np.array((-1., 0, 0)), max(0., -look.dir[0])) / E(np.array((0., 0, 1)), math.sin(math.radians(42))); print('brightness of the upright wheel', round(float(k), 2)); pic[..., :3] = tone(untone(np.clip(pic[..., :3], 0, 1), look.exposure) * k, look.exposure)      # it stands upright in the game: less sky, less sun
    out.rgba = pic.astype(out.rgba.dtype); X, Y, Z = out.V.T; out.V = np.column_stack([-Z, Y, X]); out.box = out.V.min(0), out.V.max(0); return [out]


def bake_set(key, look, scale=1.0, sun=9, sky=18):
    w, h, names, _ = SETS[key]; w, h = int(w * scale), int(h * scale); ms = [build(n) for n in names]; print(key, {m.name: len(m.tri) for m in ms}, flush=True)
    if key == 'wheel': return bake_wheel(look, w, h, sun, sky)
    kw = dict(n_sun=sun, n_sky=sky, gloss=6, rounded=True, eye=EYES, cams=cams(key, ms), low=LOW.get(names[0], .45), weight=WEIGHT.get(names[0])); kw = {**kw, **{**RD.KW, **LAND.KW}.get(names[0], {})}
    if key == 'cable': return RND.bake_many(ms, look, w, h, **kw)                 # the baskets run both ways
    return [bake(ms[0], look, w, h, **kw)] if len(ms) == 1 else bake_many(ms, look, w, h, **kw)


def back_slope(m):
    """The slope behind the ridge is not in the bake, the cameras beside the trail never see it. On this map the rider also looks down on the houses from higher
    up the hill: there the slope gets the picture of the front slope, mirrored at the ridge (few triangles, no extra picture). Returns their number."""
    T = m.V[m.tri]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(n, axis=1) / 2; n = n / (A[:, None] * 2 + 1e-12); f = (n[:, 2] > .55) & (np.abs(n[:, 0]) < .16) & (A > .05); k = np.nonzero(f & (n[:, 1] < -.25))[0]
    if not len(k): return 0
    nm = (n[k] * A[k][:, None]).sum(0); nm /= np.linalg.norm(nm); d = T[k].mean(1) @ nm; h, e = np.histogram(d, np.arange(d.min() - .1, d.max() + .3, .10), weights=A[k]); d0 = e[np.argmax(h[:-1] + h[1:])] + .10; k = k[(np.abs(d - d0) < .16) & (n[k] @ nm > .97)]; ym = m.V[m.tri[k]][..., 1].max(); bk = np.nonzero(f & (n[:, 1] > .25) & (T.mean(1)[:, 1] > ym))[0]
    if A[bk].sum() > .5 * A[k].sum(): return 0                                 # it is there
    v, i = np.unique(m.tri[k], return_inverse=True); V = m.V[v].copy(); V[:, 1] = 2 * ym - V[:, 1]; t = i.reshape(-1, 3)[:, ::-1] + len(m.V); m.V = np.concatenate([m.V, V]); m.tri = np.concatenate([m.tri, t]); m.at, m.uvt = (np.concatenate([q, q[k][:, ::-1]]) for q in (m.at, m.uvt))
    if getattr(m, 'anim', None) is not None: m.anim = np.concatenate([m.anim, m.anim[v]])
    return len(k)


def dark(m, P):
    """Adds faces (n, 4 corners, 3) in the colour of one dark, even place of the picture."""
    from scipy import ndimage as nd
    lum = m.rgba[..., :3].mean(-1); H, W = lum.shape; d = nd.maximum_filter(lum, 25) - nd.minimum_filter(lum, 25) + 1.5 * np.abs(nd.uniform_filter(lum, 25) - .10); d[:16] = d[-16:] = 9; d[:, :16] = d[:, -16:] = 9; v, u = np.unravel_index(np.argmin(d), d.shape); at = np.array([u + .5, v + .5]); P = np.asarray(P, float).reshape(-1, 4, 3); n = len(P); f = (np.arange(n)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])).reshape(-1, 3) + len(m.V)
    m.V = np.concatenate([m.V, P.reshape(-1, 3)]); m.tri = np.concatenate([m.tri, f]); m.at = np.concatenate([m.at, np.tile(at, (2 * n, 3, 1))]); m.uvt = np.concatenate([m.uvt, np.tile(at / np.array([W, H]), (2 * n, 3, 1))])
    if getattr(m, 'anim', None) is not None: m.anim = np.concatenate([m.anim, np.zeros((4 * n, 3), m.anim.dtype)])
    return np.round(m.rgba[v, u, :3], 2).tolist()


def flues(m):
    """A sooty flue between the head of a chimney and its cap. The thin stones there vanish in the simpler version that the game shows in the distance
    (Kits.load), and the cap would float in the air; the flue is wide enough to stay."""
    T = m.V[m.tri]; c = T.mean(1); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(n, axis=1) / 2; n = n[:, 2] / (2 * A + 1e-12); out = []
    for x, y, z in m.extras.get('smoke') or ():
        k = (np.abs(c[:, 0] - x) < .6) & (np.abs(c[:, 1] - y) < .6) & (c[:, 2] > z - .9) & (A > .1); lo = c[k & (n < -.95)][:, 2]
        if not len(lo): continue
        top = lo.max(); hi = c[k & (n > .95) & (c[:, 2] < top - .05)][:, 2]
        if not len(hi): continue
        s = T[k & (n > .95) & (np.abs(c[:, 2] - hi.max()) < .01)].reshape(-1, 3); p0, p1 = s.min(0), s.max(0); q, r = (p0 + p1) / 2, (p1 - p0) * .5 * .68; z0, z1 = hi.max() - .45, top + .02; R = [(q[0] + a * r[0], q[1] + b * r[1]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; out += [[(*R[i], z0), (*R[(i + 1) % 4], z0), (*R[(i + 1) % 4], z1), (*R[i], z1)] for i in range(4)]
    return (len(out) // 4, dark(m, out)) if out else 0


# Dark sheets right behind the glass and the doors of the front walls (y, x0, x1, z0, z1). The reveals on the left of an opening are never seen from the left and are not in the
# bake; a house that is turned round for the other side of the trail would be open there.
SHEETS = dict(konak_a=[(.27, .05, 9.55, .1, 5.4)], konak_b=[(.27, .05, 8.75, .1, 6.1), (-.93, 3.26, 5.56, 3.2, 6.0)], konak_c=[(.27, 2.2, 12.7, .05, 4.75)], konak_d=[(.27, 2.55, 8.95, .05, 5.1), (-.28, 2.1, 8.95, 5.2, 7.6)], hut_yayla_a=[(.19, .05, 7.35, .1, 2.55)], hut_yayla_b=[(.23, .05, 5.75, .05, 2.05)], mill=[(.27, .05, 6.35, .1, 2.85)], tea_house=[(.15, 3.65, 9.35, .55, 3.2)])
GABLES = dict(konak_a=.62, konak_b=.48, konak_c=.62, hut_yayla_a=.62, hut_yayla_b=.52, mill=.16)          # house: how far things stand out of its left wall


def right_side(m, reach):
    """The right gable is missing or a plain wall, on the left of the trail nobody sees it. Turned round for the other side of the trail a house shows the rider
    exactly that side: it gets the left gable with its windows, mirrored (no extra picture; the light is then the same as on the houses beside it)."""
    T = m.V[m.tri]; c = T.mean(1); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(n, axis=1) / 2; n = n / (A[:, None] * 2 + 1e-12)
    def plane(k): h, e = np.histogram(c[k][:, 0], np.arange(-4, 20, .04), weights=A[k]); i = np.argmax(h); q = k & (np.abs(c[:, 0] - e[i] - .02) < .05); return float((c[q][:, 0] * A[q]).sum() / A[q].sum()), q
    from scipy.spatial import Delaunay
    xl, W = plane((n[:, 0] < -.95) & (c[:, 0] < 4)); r = (n[:, 0] > .95) & (c[:, 0] > xl + 3); xr, old = plane(r) if A[r].sum() > 20 else (float(m.extras['wall']), np.zeros(len(T), bool))
    k = np.nonzero((T[..., 0].min(1) > xl - reach) & (T[..., 0].max(1) < xl + .7) & (n[:, 0] < .3) & (Delaunay(T[W].reshape(-1, 3)[:, 1:]).find_simplex(c[:, 1:]) >= 0))[0]
    v, i = np.unique(m.tri[k], return_inverse=True); V = m.V[v].copy(); V[:, 0] = xl + xr - V[:, 0]; t = i.reshape(-1, 3)[:, ::-1] + len(m.V); q = ~old; m.V = np.concatenate([m.V, V]); m.tri = np.concatenate([m.tri[q], t]); m.at, m.uvt = (np.concatenate([a[q], a[k][:, ::-1]]) for a in (m.at, m.uvt))
    if getattr(m, 'anim', None) is not None: m.anim = np.concatenate([m.anim, m.anim[v]])
    return len(k), int(old.sum()), round(xl, 2), round(xr, 2)


def folder(q): d = os.path.join(q.cache, 'draft' if q.draft else 'full'); os.makedirs(d, exist_ok=True); return d


def load(q, sets=None):
    """Baked sets from the cache (while working: a draft where the full picture is missing)."""
    done = []
    for key in sets or SETS:
        ps = [os.path.join(q.cache, d, key + '.pkl') for d in (('draft',) if q.draft else ('full', 'draft'))]; ps = [p for p in ps if os.path.exists(p)]
        if q.newest: ps.sort(key=os.path.getmtime, reverse=True)
        if not ps: print('missing', key); continue
        l = pickle.load(open(ps[0], 'rb')); pic = l[0].rgba
        for m in l: m.rgba = pic; m.atlas = f'karadeniz_{key}'; m.q = SETS[key][3]
        done += l
    return done


def export(q):
    done = load(q)
    for m in done: m.extras = {**m.extras, **(dict(kind='large') if m.extras.get('kind') == 'house' else {})}                  # a 'house' becomes a box with four pictures from 60 m on (Kits.boxes); that only fits flat roofs, here roof sheets would stand upright in the air
    print('flues', {m.name: r for m in done if (r := flues(m))}); print('sheets', {m.name: dark(m, [[(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)] for y, x0, x1, z0, z1 in SHEETS[m.name]]) for m in done if m.name in SHEETS})
    print('right sides', {m.name: right_side(m, GABLES[m.name]) for m in done if m.name in GABLES})
    print('back slopes', {m.name: back_slope(m) for m in done if m.name in ROOFED}); import glb; old = glb.Glb.picture; ql = {m.atlas: m.q for m in done}; glb.Glb.picture = lambda s, k, a, quality=88: old(s, k, a, min(quality, ql.get(k, quality)))
    out = q.out or os.path.join(ROOT, 'assets', 'models', 'kit_karadeniz.glb'); tmp = os.path.join(folder(q), 'kit.glb')
    try: save_kit(tmp, done, q.quality)
    finally: glb.Glb.picture = old
    import shutil; shutil.copyfile(tmp, out + '.part'); os.replace(out + '.part', out); print('megapixels', round(sum(a[0] * a[1] for a in {m.atlas: m.rgba.shape for m in done}.values()) / 1e6, 1), 'triangles', sum(len(m.tri) for m in done), 'MB', round(os.path.getsize(out) / 1e6, 2), flush=True)


def view(q):
    """Every model from behind-left and from the front (the pictures of the game, nothing else)."""
    done = load(q, [s for s in q.sets.split(',') if s] or None); os.makedirs(q.view, exist_ok=True); V = {**RD.VIEWS, **LAND.VIEWS, **H.VIEWS}
    for m in done:
        lo, hi = np.maximum(m.box[0], (-99, -99, -.5)), m.box[1]; c = (lo + hi) / 2; d = max(hi[0] - lo[0], hi[2] - lo[2]); vs = V.get(m.name) or [((-14, -5, 3.6), (c[0] * .6, c[1], c[2]), 46), ((c[0] - d * .15, lo[1] - d * 1.05, c[2] * .9), (c[0], 0, c[2]), 52)]
        for i, (e, a, f) in enumerate(vs): show([m], os.path.join(q.view, f'{m.name}_{i}.png'), e, a, f, (900, 800), '#b9cdd2', aa=2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', default=''); ap.add_argument('--export', action='store_true'); ap.add_argument('--draft', action='store_true'); ap.add_argument('--newest', action='store_true', help='drafts may replace older full pictures'); ap.add_argument('--view', default=''); ap.add_argument('--quality', type=int, default=88); ap.add_argument('--cache', default=os.path.join(tempfile.gettempdir(), 'kit_karadeniz')); ap.add_argument('--out', default=''); q = ap.parse_args(); look = Look('karadeniz'); import kit_street_parts as P; P.Now.look = look; P.Now.lit = 0.0
    if q.view: return view(q)
    for key in ([] if q.export else q.sets.split(',') if q.sets else SETS):
        t = time.time()
        try: r = bake_set(key, look, .5 if q.draft else 1.0, *((4, 7) if q.draft else (9, 18)))
        except Exception: traceback.print_exc(); print(f'set {key} FAILED', flush=True); continue
        p = os.path.join(folder(q), key); pickle.dump([slim(m) for m in r], open(p + '.tmp', 'wb'), protocol=4); os.replace(p + '.tmp', p + '.pkl'); print(f'set {key}: {time.time() - t:.0f} s, density {[round(float(np.mean(m.dens))) for m in r]}', flush=True)
    if q.export or not q.sets: export(q)


if __name__ == '__main__': main()
