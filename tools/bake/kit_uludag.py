"""Mountain kit "uludag": fir forest, undergrowth, granite, rideable timber and stone, mountain huts, cable car, race dressing in timber
→ assets/models/kit_uludag.glb

    python tools/bake/kit_uludag.py                         # bakes every set (about 20 minutes) and writes the kit
    python tools/bake/kit_uludag.py --sets firs,rocks       # only some sets; finished ones wait in the cache
    python tools/bake/kit_uludag.py --export                # writes the kit from the cache          (then: node tools/kits.mjs)
    python tools/bake/kit_uludag.py --view out.png          # the forest as the player sees it, from the cache
Models: kit_uludag_green.py (plants), kit_uludag_rocks.py (stone), kit_uludag_wood.py (rideable things, race), kit_uludag_houses.py (huts, cable car)."""
import argparse, os, pickle, sys, tempfile, time, traceback
import numpy as np
import bake as K
import kit_uludag_green as G
import kit_uludag_trees as T
import kit_uludag_brush as U
import surf as S
from bake import bake, bake_many, save_kit, show
from kit_street import Baked, slim
from look import ROOT, Look
from shape import B

EYES = np.array([(-14., -4., 4.)], np.float32)                                  # reflections as seen from behind the rider


def models():
    import importlib
    o = {**T.TREES, **T.LEAVES, **U.UNDER}
    for n in ('rocks', 'wood', 'houses'):
        if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'kit_uludag_{n}.py')): o.update(importlib.import_module('kit_uludag_' + n).PROPS)
    return o


# set: (width, height of the picture, models, WebP quality)
SETS = {
    'firs': (2048, 2048, list(T.TREES), 70),
    'leaves': (1536, 1536, list(T.LEAVES), 70),
    'under': (1536, 1536, [n for n in U.UNDER if n != 'shrub_b'], 72),          # (the juniper has a picture of its own)
    'juniper': (512, 512, ['shrub_b'], 74),
    'rocks': (2048, 2048, ['rock_a', 'rock_b', 'rock_c', 'boulder_a', 'boulder_b', 'log_a', 'stump'], 72),
    'cliff': (1536, 1024, ['cliff_a'], 72),
    'slab': (2048, 1024, ['rock_slab'], 74),
    'log': (1536, 1024, ['log_ride'], 74),
    'barn': (1536, 1536, ['barn_roof'], 74),
    'bridge': (1024, 1024, ['bridge_log'], 74),
    'kickers': (1024, 2048, ['kicker_log_m', 'kicker_log_l'], 74),
    'gates': (2048, 1536, ['start_gate', 'checkpoint_gate', 'finish_arch', 'tape_post', 'hay_bale'], 66),
    'hut_a': (1536, 1536, ['hut_a'], 74),
    'hut_b': (1024, 1024, ['hut_b'], 74),
    'hut_c': (2048, 2048, ['hut_c'], 74),
    'cable': (2048, 1536, ['cable_pylon', 'cable_cabin', 'cable_station'], 74),
    'props': (1536, 1536, ['woodpile', 'beehives', 'fence_wood', 'signpost_trail', 'picnic_table', 'tent_a', 'campfire', 'spring_fountain'], 74),
}


def ground(kind='grass', z=-.02):
    """Sunny grass (or forest floor) under the plants: it shades and brightens them from below."""
    g = B('gr'); g.quad((-9, -9, z), (9, -9, z), (9, 9, z), (-9, 9, z), S.flat('gr_' + kind, '#6f8a42' if kind == 'grass' else '#7a6a48'), .5); return g.mesh()


def twins(bs, ms, run):
    """Bakes models with parts that come back (builder.twin: {face: key}; the same key: the same shape): only the first of each key gets a place in the picture, the others stand there for light and shadow only and get its picture afterwards."""
    if not any(getattr(b, 'twin', None) for b in bs): return run()
    first, later = {}, []; po = np.cumsum([0] + [int(m.poly.max()) + 1 for m in ms]); vo = np.cumsum([0] + [len(m.V) for m in ms])
    for i, b in enumerate(bs):
        for f, k in sorted(getattr(b, 'twin', {}).items()): later.append((i, f, k)) if k in first else first.__setitem__(k, (i, f))
    gone = np.array([po[i] + f for i, f, _ in later]); old = K.really_seen

    def seen(m, vis, *a): v = old(m, vis, *a); v[np.isin(m.poly, gone)] = 0; return v
    K.really_seen = seen
    try: out = run()
    finally: K.really_seen = old
    if len(ms) == 1: raise NotImplementedError('twins in a set with one model')
    find = {tuple(t): (i, n) for i, d in enumerate(out) for n, t in enumerate(d.tri)}; add = {i: ([], []) for i in range(len(ms))}; lost = 0
    for i, f, k in later:
        a, g = first[k]; T0, T1 = ms[a].tri[ms[a].poly == g] + vo[a], ms[i].tri[ms[i].poly == f] + vo[i]
        for t0, t1 in zip(T0, T1):
            h = find.get(tuple(t0))
            if h is None: lost += 1; continue
            add[i][0].append(t1); add[i][1].append(out[h[0]].at[h[1]])
    for i, d in enumerate(out):
        if not add[i][0]: continue
        k = len(d.tri); d.tri = np.concatenate([d.tri, np.array(add[i][0])]); d.at = np.concatenate([d.at, np.array(add[i][1])]); d.uvt = np.concatenate([d.uvt, d.at[k:] * (d.uvt[0, 0] / d.at[0, 0])])
        for x in ('uv', 'poly', 'mat', 'rnd', 'smooth', 'area', 'fn', 'w', 'cn', 'part', 'off', 'isl'):
            if hasattr(d, x): delattr(d, x)
    print(f'{len(first)} parts baked for {len(first) + len(later)}; {lost} triangles have no picture; ' + ', '.join(f'{d.name} {len(d.tri)}' for d in out), flush=True); return out


def bake_set(key, look, scale=1.0, sun=9, sky=18):
    w, h, names, _ = SETS[key]; w, h = int(w * scale), int(h * scale); M = models() if key not in ('firs', 'leaves', 'under', 'juniper') else {**T.TREES, **T.LEAVES, **U.UNDER}
    if key in ('firs', 'leaves'): return G.bake_cards([M[n]() for n in names], look, w, h, {**G.G_TREES, **T.GROUPS}, ground('floor', -.28), sun, sky, wood=.5)
    if key in ('under', 'juniper'): return G.bake_cards([M[n]() for n in names], look, w, h, U.GROUPS, ground('grass'), sun, sky, wood=.8)
    bs = [M[n]() for n in names]; ms = [b.mesh() for b in bs]; print(key, {m.name: len(m.tri) for m in ms}, flush=True)
    if key == 'gates': __import__('kit_street_event').passage(names[:3])
    kw = dict(n_sun=sun, n_sky=sky, gloss=6, rounded=True, eye=EYES, weight=lambda d: np.array([getattr(x, 'dens', 1.0) for x in d.mats])[d.mat] * (__import__('kit_street_event').closeness(d, tape_post=1.45, hay_bale=1.35) if key == 'gates' else 1)); lo, hi = np.min([m.V.min(0) for m in ms], 0), np.max([m.V.max(0) for m in ms], 0); box = object.__new__(K.Mesh); box.V = np.array([lo, hi]); cams = K.eyes(box)
    if key in ('rocks', 'props', 'kickers', 'gates', 'slab', 'log', 'bridge', 'cable'): cams = np.concatenate([cams, G.allround(box)])
    gr = getattr(sys.modules.get('kit_uludag_wood'), 'GROUND', {}).get(key); return twins(bs, ms, lambda: [bake(ms[0], look, w, h, cams=cams, **kw)] if len(ms) == 1 else bake_many(ms, look, w, h, cams=cams, **kw))


def folder(q): d = os.path.join(q.cache, 'draft' if q.draft else 'full'); os.makedirs(d, exist_ok=True); return d


def load(q, sets=None):
    done = []
    for key in sets or SETS:
        p = os.path.join(folder(q), key + '.pkl')
        if not os.path.exists(p): continue
        l = pickle.load(open(p, 'rb')); pic = l[0].rgba
        for m in l: m.rgba = pic; m.atlas = f'uludag_{key}'; m.q = SETS[key][3]
        done += l
    return done


def export(q):
    done = load(q); import glb; old = glb.Glb.picture; ql = {m.atlas: m.q for m in done}; glb.Glb.picture = lambda s, k, a, quality=88: old(s, k, a, min(quality, ql.get(k, quality)), 60 if k in ('uludag_firs', 'uludag_leaves', 'uludag_under') else 80)      # (the cut-out of the plants is two thirds of their bytes, and the game only asks it "more than half?")
    out = q.out or os.path.join(ROOT, 'assets', 'models', 'kit_uludag.glb'); tmp = os.path.join(folder(q), 'kit.glb')
    try: save_kit(tmp, done, q.quality)
    finally: glb.Glb.picture = old
    import shutil; shutil.copyfile(tmp, out + '.part'); os.replace(out + '.part', out); q.out and __import__('kit_uludag_view').sheet(out, os.path.splitext(out)[0] + '.jpg'); print('megapixels', sum(a[0] * a[1] for a in {m.atlas: m.rgba.shape for m in done}.values()) / 1e6)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', default=''); ap.add_argument('--export', action='store_true'); ap.add_argument('--draft', action='store_true'); ap.add_argument('--view', default=''); ap.add_argument('--quality', type=int, default=88); ap.add_argument('--cache', default=os.path.join(tempfile.gettempdir(), 'kit_uludag')); ap.add_argument('--out', default=''); q = ap.parse_args(); look = Look('uludag'); import kit_street_parts as P; P.Now.look = look; P.Now.lit = 0.0
    if q.view: import kit_uludag_view as V; return V.main(load(q), q.view, look)
    bad = []
    for key in ([] if q.export else q.sets.split(',') if q.sets else SETS):
        t = time.time()
        try: r = bake_set(key, look, .5 if q.draft else 1.0, *((4, 7) if q.draft else (9, 18)))
        except Exception: traceback.print_exc(); print(f'set {key} FAILED', flush=True); bad.append(key); continue
        p = os.path.join(folder(q), key); pickle.dump([slim(m) for m in r], open(p + '.tmp', 'wb'), protocol=4); os.replace(p + '.tmp', p + '.pkl'); print(f'set {key}: {time.time() - t:.0f} s', flush=True)
    if q.export or not q.sets: export(q)
    if bad: sys.exit('failed: ' + ' '.join(bad))


if __name__ == '__main__': sys.modules['kit_uludag'] = sys.modules['__main__']; main()
