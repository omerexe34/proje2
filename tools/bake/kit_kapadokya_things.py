"""Kit "kapadokya_things": the balloons of Cappadocia, the stage that hangs under one, pottery, dry trees full of pots and glass eyes, vines, apricot
trees, poplars, thistles, grass and stones → assets/models/kit_kapadokya_things.glb

    python tools/bake/kit_kapadokya_things.py                      # bakes every set and writes the kit
    python tools/bake/kit_kapadokya_things.py --sets bal_a,pots    # only some sets; finished ones wait in the cache (--draft: half size, few rays)
    python tools/bake/kit_kapadokya_things.py --export             # writes the kit from the cache              (then: node tools/kits.mjs)
Models: kit_kapadokya_things_balloon.py (balloons, basket, stage), _pots.py (pottery, trees with pots), _props.py (furniture, tools, stones, people),
_green.py (plants)."""
import argparse, importlib, io, math, os, pickle, shutil, sys, time, traceback
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake as K
import surf as S
from bake import bake, bake_many, save_kit
from kit_street import slim
from look import ROOT, Look
from shape import B, Mesh

EYES = np.array([(-14., -4., 4.)], np.float32)                                  # reflections as seen from behind the rider
CACHE = os.path.join(ROOT, 'tmp', 'harita', 'k2', 'cache')

# set: (width, height of the picture, models, WebP quality, share of the height for the strips of an envelope)
SETS = {
    'bal_a': (2048, 1280, ['balloon_a', 'balloon_a_low'], 52, .72),
    'bal_b': (2048, 1280, ['balloon_b', 'balloon_b_low'], 52, .72),
    'bal_c': (2048, 1280, ['balloon_c', 'balloon_c_low'], 48, .72),
    'bal_d': (2048, 1280, ['balloon_d', 'balloon_d_low'], 52, .72),
    'stage': (2048, 1536, ['balloon_stage_10'], 68, .56),
    'lying': (2048, 1536, ['balloon_lying'], 52, .62),
    'pots': (1536, 1536, ['pottery_stand', 'big_jars', 'pot_row', 'pot_a', 'pot_b', 'pot_c', 'pot_d', 'pumpkins', 'grape_crates'], 64),
    'dead': (1536, 1024, ['pot_tree', 'eye_tree'], 52),
    'props': (2048, 1536, ['carpet_rack', 'floor_table', 'ox_cart', 'rock_oven', 'balloon_basket'], 60),
    'small': (1024, 1024, ['lantern_post', 'ladder_wood', 'signpost_tuff', 'rope_fence', 'tuff_stones_a', 'tuff_stones_b', 'basalt_block'], 56),
    'people': (768, 768, ['sightseer_group'], 72),
    'trees': (1280, 1280, ['apricot_tree', 'poplar', 'wild_pear', 'vine_row'], 50),
    'under': (768, 768, ['dry_bush_a', 'dry_bush_b', 'thistle', 'grass_dry_a', 'grass_dry_b'], 52),
}


def models():
    o = {}
    for n in ('balloon', 'stage', 'pots', 'props', 'green', 'folk'):
        if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'kit_kapadokya_things_{n}.py')): m = importlib.import_module('kit_kapadokya_things_' + n); o.update(getattr(m, 'MODELS', {}))
    return o


# ==================================================================================================== layout: gores as strips
_unwrap = K.unwrap


def strips(w, hs, mg=2):
    """Places of the 24 gores in the upper part of a picture: wide strips where the player looks at the balloon, narrow ones on its far side, fewer lines for
    the crown. → function (gore, u 0..1, t 0..1) → picture points"""
    a = (np.arange(24) + .5) * 2 * math.pi / 24; see = np.clip(-np.cos(a) * .86, -1, 1); wd = .55 + .75 * np.clip(see * .5 + .72, 0, 1); wd = wd / wd.sum() * w; x0 = np.round(np.r_[0, np.cumsum(wd)]).astype(int); warp = lambda t: np.interp(t, [0, .10, .66, .84, 1], [0, .125, .76, .925, 1])
    return lambda g, u, t: np.stack([x0[g] + mg + np.asarray(u) * (x0[np.asarray(g) + 1] - x0[g] - 2 * mg), mg + (1 - warp(np.asarray(t))) * (hs - 2 * mg)], -1)


def unwrap(m, w, h, vis=None, weight=None, low=.5, **k):
    """Like atlas.unwrap; faces of a material with .strip (cloth of an envelope: rnd = (gore + .5) / 24, uv 0..1) become 24 upright strips in the upper part of
    the picture, faces of one with .disc (the inside of an envelope, uv on a disc) a square in the lower left corner."""
    st = np.array([getattr(x, 'strip', False) for x in m.mats])[m.mat]
    if not st.any(): return _unwrap(m, w, h, vis, weight=weight, low=low, **k)
    di = np.array([getattr(x, 'disc', False) for x in m.mats])[m.mat]; hs = int(h * unwrap.share) // 2 * 2; at = np.zeros((len(m.tri), 3, 2)); isl = np.zeros(len(m.tri), int); g = np.clip((m.rnd * 24).astype(int), 0, 23); i = np.nonzero(st)[0]; f = strips(w, hs); isl[i] = g[i]; side = 0
    for c in range(3): at[i, c] = f(g[i], m.uv[i, c, 0], m.uv[i, c, 1])
    if di.any(): i = np.nonzero(di)[0]; side = min(h - hs, int(w * .16)) // 2 * 2; at[i] = m.uv[i] * (side - 6) + (3, hs + 3); isl[i] = 24
    o = np.nonzero(~st & ~di)[0]
    if len(o):
        s = object.__new__(Mesh); s.__dict__.update(m.__dict__); s.keep(~st & ~di); W8 = None if weight is None else weight[o]; d = _unwrap(s, w - side, h - hs, None if vis is None else vis[o], weight=W8, low=low, **k); at[o] = s.at + (side, hs); isl[o] = s.isl + 25
    else: d = 30.0
    m.at = at; m.isl = isl; m.dens = d; m.size = (w, h); return d


unwrap.share = .74
K.unwrap = unwrap


# more places from which a set is looked at
MORE = {'lying': [(x, y, z) for x in (-13, -17, -24, -36) for y in (-9, -4, -1, 2, 6, 12) for z in (1.2, 2.6, 5)], 'stage': [(x, y, z) for x in (-24, -9, -2, 3, 8) for y in (-1, 2, 5) for z in (1.6, 3.4, 5.4)]}


def far_model(low, key, w, h):
    """balloon_<key>_far: the cloth in few faces out of the same strips of the picture, with the simple lower part that was baked beside the full model."""
    BL = sys.modules['kit_kapadokya_things_balloon']; sh = BL.shape(key); T = np.r_[sh.T[[0, 2, 4, 6, 7, 8, 9, 10, 11, 13]], sh.T[-1]] if len(sh.T) > 14 else sh.T; f = strips(w, int(h * unwrap.share) // 2 * 2); V, A = [], []
    pt = lambda g, u, t: (lambda a, r: (r * math.cos(a), r * math.sin(a), float(sh.z(t))))((g + .5 + u / 2) * math.pi / 12, float(sh.r(t)) * (1 + .5 * float(sh.bu(t)) * math.pi / 12))          # half as far out as the round backs of the gores
    for g in range(24):
        for t0, t1 in zip(T[:-1], T[1:]):
            q = [(-1, t0), (1, t0), (1, t1), (-1, t1)]; p = [pt(g, u, t) for u, t in q]; a = [f(g, (u + 1) / 2, t) for u, t in q]
            for i in ((0, 1, 2), (0, 2, 3)): V += [p[j] for j in i]; A += [a[j] for j in i]
    n = len(low.V); o = slim(low); o.name = f'balloon_{key}_far'; o.V = np.concatenate([low.V, np.array(V)]); o.tri = np.concatenate([low.tri, np.arange(len(V)).reshape(-1, 3) + n]); o.at = np.concatenate([low.at, np.array(A).reshape(-1, 3, 2)]); o.uvt = o.at / np.array([w, h]); o.anim = None; o.extras = dict(kind='far'); W = o.V[o.tri].reshape(-1, 3); o.box = W.min(0), W.max(0); return o


def around(lo, hi, near=(9, 24), below=True):
    """Eyes all round a thing, level, from above and (balloons, stage) from below."""
    c = (np.asarray(lo) + hi) / 2; r = np.linalg.norm(np.asarray(hi) - lo) / 2; o = []
    for el in ((-55, -28, -8, 12, 38, 75) if below else (4, 18, 42, 75)):
        for az in range(0, 360, 30): a, e = math.radians(az + el), math.radians(el); o.append(c + (r + near[0]) * np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]))
    return np.array(o, np.float32)


def bake_set(key, look, scale=1.0, sun=9, sky=18):
    w, h, names, _, *x = SETS[key]; w, h = int(w * scale) // 4 * 4, int(h * scale) // 4 * 4; M = models(); mod = {k: f for n in ('green', 'folk', 'pots') for k, f in getattr(sys.modules.get('kit_kapadokya_things_' + n), 'SETS', {}).items()}
    if key in mod: return mod[key](names, look, w, h, sun, sky)
    ms = [M[n]().mesh() for n in names]; print(key, {m.name: len(m.tri) for m in ms}, flush=True); lo, hi = np.min([m.V.min(0) for m in ms], 0), np.max([m.V.max(0) for m in ms], 0); kw = dict(n_sun=sun, n_sky=sky, gloss=6, rounded=True, eye=EYES)
    if x:                                                                      # an envelope: its gores are strips of the picture
        kw['gloss'] = 6 if key == 'lying' else 0                                # a balloon turns in the wind: no reflection that is right from one side only
        BL = sys.modules['kit_kapadokya_things_balloon']; BL.FOOT[:] = [24 / w, 1 / (h * x[0])]; unwrap.share = x[0]; wg = lambda d: np.array([.42 if q.name.endswith('_sk') else .30 if q.name.endswith('alu') else getattr(q, 'dens', 1.0) for q in d.mats])[d.mat] * (np.where(d.part == 1, .30, 1.0) if len(ms) > 1 else 1.0); cams = around(lo, hi); cams = np.concatenate([cams, np.array(MORE[key], np.float32)]) if key in MORE else cams
        if len(ms) == 1: return [bake(ms[0], look, w, h, cams=cams, low=1.0, weight=wg, **kw)]
        r = bake_many(ms, look, w, h, gap=70, cams=cams, low=1.0, weight=wg, **kw); return [r[0], far_model(r[1], key[-1], w, h)]
    dens = lambda d: np.array([getattr(q, 'dens', 1.0) for q in d.mats])[d.mat]; cams = np.concatenate([K.eyes(_box(lo, hi)), around(lo, hi, (7, 7), False)]); kw['weight'] = dens
    return [bake(ms[0], look, w, h, cams=cams, **kw)] if len(ms) == 1 else bake_many(ms, look, w, h, cams=cams, **kw)


def _box(lo, hi): b = object.__new__(Mesh); b.V = np.array([lo, hi]); return b


# ==================================================================================================== files
def folder(q): d = os.path.join(q.cache, 'draft' if q.draft else 'full'); os.makedirs(d, exist_ok=True); return d


def load(q, sets=None):
    """Baked sets; a set that is not there in full size yet is taken from the drafts."""
    done = []
    for key in sets or SETS:
        p = next((p for p in (os.path.join(q.cache, 'full', key + '.pkl'), os.path.join(q.cache, 'draft', key + '.pkl')) if os.path.exists(p) and not (q.draft and 'full' in p[len(q.cache):])), None)
        if p is None: print('missing', key); continue
        l = pickle.load(open(p, 'rb')); pic = l[0].rgba
        for m in l: m.rgba = pic; m.atlas = f'kap_{key}'; m.q = SETS[key][3]
        done += l
    return done


def steps(a, n=16):
    """The cut-out channel in a few steps: WebP then keeps it without loss in less space (the game only asks whether it is more than one half)."""
    a = (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8) if a.dtype != np.uint8 else a.copy(); x = a[..., 3] / 255.; a[..., 3] = np.round(255 * np.where(x < .04, 0, np.where(x > .96, 1, (np.floor(np.clip(x, 0, .9999) * n) + .5) / n))); return a


def webp(rgba, quality=88, lossless=False):
    """Like glb.webp with the slowest, smallest setting."""
    from PIL import Image
    a = np.asarray(rgba); cut = a.shape[-1] == 4 and float(a[..., 3].min()) < (250 if a.dtype == np.uint8 else .98); a = steps(a) if cut else (a if a.dtype == np.uint8 else (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))[..., :3]; f = io.BytesIO(); Image.fromarray(a).save(f, 'WEBP', quality=quality, method=6, alpha_quality=100, exact=True); return f.getvalue()


def export(q):
    done = load(q); import glb; old = glb.Glb.picture, glb.webp; ql = {m.atlas: m.q for m in done}; glb.Glb.picture = lambda s, k, a, quality=88: old[0](s, k, a, min(quality, ql.get(k, quality))); glb.webp = webp
    out = q.out or os.path.join(ROOT, 'assets', 'models', 'kit_kapadokya_things.glb'); tmp = os.path.join(q.cache, 'kit.glb')
    try: save_kit(tmp, done, q.quality)
    finally: glb.Glb.picture, glb.webp = old
    shutil.copyfile(tmp, out + '.part'); os.replace(out + '.part', out); print('megapixels', sum(a[0] * a[1] for a in {m.atlas: m.rgba.shape for m in done}.values()) / 1e6)


def args(a=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', default=''); ap.add_argument('--export', action='store_true'); ap.add_argument('--draft', action='store_true'); ap.add_argument('--quality', type=int, default=88); ap.add_argument('--cache', default=CACHE); ap.add_argument('--out', default=''); ap.add_argument('--scale', type=float, default=0); ap.add_argument('--rays', default=''); return ap.parse_args(a)


def main():
    q = args(); look = Look('kapadokya'); import kit_street_parts as P; P.Now.look = look; P.Now.lit = 0.0
    for key in ([] if q.export else q.sets.split(',') if q.sets else SETS):
        t = time.time()
        try: r = bake_set(key, look, q.scale or (.5 if q.draft else 1.0), *(map(int, q.rays.split(',')) if q.rays else (4, 7) if q.draft else (9, 18)))
        except Exception: traceback.print_exc(); print(f'set {key} FAILED', flush=True); continue
        p = os.path.join(folder(q), key); pickle.dump([slim(m) for m in r], open(p + '.tmp', 'wb'), protocol=4); os.replace(p + '.tmp', p + '.pkl'); print(f'set {key}: {time.time() - t:.0f} s', flush=True)
    if q.export or not q.sets: export(q)


if __name__ == '__main__': sys.modules['kit_kapadokya_things'] = sys.modules['__main__']; main()
