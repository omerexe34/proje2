"""Karadeniz kit "karadeniz_green": tea hedges, plants, stones, things, animals and people → assets/models/kit_karadeniz_green.glb

    python tools/bake/kit_karadeniz_green.py --draft              # everything small and quick
    python tools/bake/kit_karadeniz_green.py --sets tea,bushes    # only some sets; finished ones wait in the cache
    python tools/bake/kit_karadeniz_green.py --export             # writes the kit from the cache          (then: node tools/kits.mjs)
    python tools/bake/kit_karadeniz_green.py --view folder        # test pictures from the finished GLB (kit_karadeniz_green_view.py)
Models: kit_karadeniz_green_tea.py (hedges), _plants.py (plants, stones), _things.py (sacks, tools, pickup), _life.py (people, cow, sheep)."""
import argparse, importlib, os, pickle, sys, time, traceback
import numpy as np
import bake as K
import kit_uludag_green as G
import surf as S
from bake import save_kit
from kit_karadeniz_round import bake as round_bake, bake_many as round_many
from kit_street import slim
from look import ROOT, Look
from shape import B

EYES = np.array([(-14., -4., 4.)], np.float32)                                  # reflections as seen from behind the rider
CACHE = os.path.join(ROOT, 'tmp', 'harita', 'B2', 'cache')


def part(n):
    try: return importlib.import_module('kit_karadeniz_green_' + n)
    except ModuleNotFoundError: return None


# set: (width, height of the picture, models, WebP quality)
SETS = {
    'tea': (2048, 1024, ['tea_row_a', 'tea_row_b', 'tea_row_curve'], 80),
    'bushes': (1536, 1024, ['rhododendron_a', 'rhododendron_b', 'hazel_bush'], 76),
    'trees': (1024, 1024, ['alder', 'chestnut'], 74),
    'herbs': (1536, 1024, ['fern_big', 'butterbur', 'corn_patch', 'kale_bed'], 76),
    'stones': (1536, 1024, ['tea_wall', 'moss_boulder_a', 'moss_boulder_b', 'ivy_rocks'], 75),
    'wet': (512, 512, ['wet_rocks'], 80),
    'sacks': (1536, 1024, ['tea_sacks', 'tea_sack', 'tea_basket'], 77),
    'yard': (1536, 1536, ['milk_churns', 'fish_crates', 'corn_rack', 'woodpile_long', 'stool_table_tea', 'umbrella_stand', 'beehive_logs', 'lantern_wood', 'fence_split'], 77),
    'pickup': (1024, 1024, ['pickup_tea'], 82),
    'people': (1536, 1536, ['tea_picker_a', 'tea_picker_b', 'horon_row', 'kemence_player'], 80),
    'animals': (1024, 768, ['cow', 'sheep', 'sheep_b'], 80),
}


def ground(kind='grass', z=-.02):
    """Wet meadow (or the floor of the wood) under the plants: it shades and brightens them from below."""
    g = B('gr'); g.quad((-9, -9, z), (9, -9, z), (9, 9, z), (-9, 9, z), S.flat('gr_' + kind, '#5f7c38' if kind == 'grass' else '#5e5238'), .5); return g.mesh()


def leafy(f, *a, **k):
    """f with a search for hidden faces that looks through the leaves: their cards are mostly empty, the stone behind ivy and grass has to stay."""
    old = K.visibility

    def see(m, *a, **k):
        q = object.__new__(K.Mesh); q.__dict__.update(m.__dict__); hard = np.array([not x.cut for x in m.mats])[m.mat]; q.keep(hard); v = np.ones(len(m.tri), np.float32); v[hard] = old(q, *a, **k); return v
    K.visibility = see
    try: return f(*a, **k)
    finally: K.visibility = old


def bake_set(key, look, scale=1.0, sun=9, sky=18):
    w, h, names, _ = SETS[key]; w, h = int(w * scale), int(h * scale); draft = scale < 1
    if key == 'tea': return part('tea').bake_tea(look, w, h, 4, 1.0, 16 if draft else 48)
    if key in ('people', 'animals'): return part('life').bake_life(key, names, look, w, h, sun, sky, draft)
    P = part('plants')
    if key in ('bushes', 'trees', 'herbs', 'stones'): M = {**P.PLANTS, **P.TREES, **P.STONES}; return (leafy if key == 'stones' else (lambda f, *a, **k: f(*a, **k)))(G.bake_cards, [M[n]() for n in names], look, w, h, P.GROUPS, ground('floor' if key == 'trees' else 'grass', -.28 if key == 'trees' else -.02), sun, sky, wood=dict(trees=.45, stones=.62).get(key, .7))
    M = dict(wet_rocks=P.wet_rocks); T = part('things'); M.update(T.PROPS if T else {}); ms = [M[n]().mesh() for n in names if n in M]; print(key, {m.name: len(m.tri) for m in ms}, flush=True); kw = dict(n_sun=sun, n_sky=sky, gloss=6, rounded=True, eye=EYES); lo, hi = np.min([m.V.min(0) for m in ms], 0), np.max([m.V.max(0) for m in ms], 0); box = object.__new__(K.Mesh); box.V = np.array([lo, hi]); cams = np.concatenate([K.eyes(box), G.allround(box)]); return [round_bake(ms[0], look, w, h, cams=cams, **{**kw, **(dict(rear=True, gloss=16) if key == 'pickup' else {})})] if len(ms) == 1 else round_many(ms, look, w, h, cams=cams, **kw)


def folder(q): d = os.path.join(q.cache, 'draft' if q.draft else 'full'); os.makedirs(d, exist_ok=True); return d


def load(q, sets=None):
    """Baked sets from the cache; what is not finished in full size comes as a draft."""
    done = []
    for key in sets or SETS:
        p = os.path.join(folder(q), key + '.pkl'); p = p if os.path.exists(p) or q.draft else os.path.join(q.cache, 'draft', key + '.pkl')
        if not os.path.exists(p): continue
        l = pickle.load(open(p, 'rb')); l = [part('tea').finer(m) if m.name.endswith('_far') else m for m in l]; pic = l[0].rgba
        if not any(m.cut for m in l): pic = pic.copy(); pic[..., 3] = 1                    # nothing is cut out: no alpha in the file
        for m in l: m.rgba = pic; m.atlas = f'karadeniz_green_{key}'; m.q = SETS[key][3]
        done += l
    return done


def export(q):
    done = load(q); import glb; old = glb.Glb.picture; ql = {m.atlas: m.q for m in done}; glb.Glb.picture = lambda s, k, a, quality=88: old(s, k, a, min(quality, ql.get(k, quality)))
    out = q.out or os.path.join(ROOT, 'assets', 'models', 'kit_karadeniz_green.glb'); tmp = os.path.join(folder(q), 'kit.glb')
    try: save_kit(tmp, done, q.quality)
    finally: glb.Glb.picture = old
    import shutil; shutil.copyfile(tmp, out + '.part'); os.replace(out + '.part', out); print('megapixels', sum(a[0] * a[1] for a in {m.atlas: m.rgba.shape for m in done}.values()) / 1e6, os.path.getsize(out) // 1024, 'KB')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', default=''); ap.add_argument('--export', action='store_true'); ap.add_argument('--draft', action='store_true'); ap.add_argument('--view', default=''); ap.add_argument('--quality', type=int, default=88); ap.add_argument('--cache', default=CACHE); ap.add_argument('--out', default=''); q = ap.parse_args(); look = Look('karadeniz'); import kit_street_parts as P; P.Now.look = look; P.Now.lit = 0.0
    if q.view: return part('view').main(q.view, ['tea', 'close', 'people', 'things', 'plants'])
    for key in ([] if q.export else q.sets.split(',') if q.sets else SETS):
        t = time.time()
        try: r = bake_set(key, look, .5 if q.draft else 1.0, *((4, 7) if q.draft else (9, 18)))
        except Exception: traceback.print_exc(); print(f'set {key} FAILED', flush=True); continue
        p = os.path.join(folder(q), key); pickle.dump([slim(m) for m in r], open(p + '.tmp', 'wb'), protocol=4); os.replace(p + '.tmp', p + '.pkl'); print(f'set {key}: {time.time() - t:.0f} s', flush=True)
    if q.export or not q.sets: export(q)


if __name__ == '__main__': sys.modules['kit_karadeniz_green'] = sys.modules['__main__']; main()
