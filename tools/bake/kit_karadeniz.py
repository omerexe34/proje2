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
    that look to the right are never seen, they are left out."""
    B.lite = True; b = MODELS[name](); b.extras.update({'smoke': [[round(float(v), 2) for v in p] for p in b.smoke]} if hasattr(b, 'smoke') else {}); m = b.mesh()      # smoke: mouths of the chimneys
    if m.extras.get('kind') == 'house' or name in PASSED: pa = np.bincount(m.poly, m.area)[m.poly]; m.keep(~((m.fn[:, 0] > .75) & (pa < .40)))
    return m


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
