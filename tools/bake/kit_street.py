"""Street kit: furniture, plants, vehicles and race dressing → assets/models/kit_street_<look>.glb, the same models baked in every light.

    python tools/bake/kit_street.py --look balat                    # bakes all sets one after the other and writes the kit
    python tools/bake/kit_street.py --look balat --sets kickers     # only some sets; the others come from the cache
    python tools/bake/kit_street.py --look balat --export           # writes the kit from the cache  (--sheet DIR: pictures of what belongs to the race)
Finished sets are kept in a cache folder (--cache, default: <temp>/kit_street), so every export is complete as far as the cache is."""
import argparse, os, pickle, sys, tempfile, time, traceback
import numpy as np
import kit_street_autos as A
import kit_street_event as E
import kit_street_green as G
import kit_street_more as X
import kit_street_parts as P
import kit_street_race as R
import kit_street_things as T
import kit_street_walls as W
import surf as S
from bake import bake, bake_many, save_kit
from look import ROOT, Look
from shape import B

PROPS = {'car_saloon': A.saloon, 'car_taxi': A.taxi, 'car_city': A.citycar, 'van_delivery': A.van, 'minibus': A.minibus, 'tram_old': A.tram,
         'lamp_double': T.lamp_double, 'lamp_wall': T.lamp_wall, 'lamp_modern': T.lamp_modern, 'bench_iron': T.bench_iron, 'bench_blue': T.bench_blue, 'cafe_set': T.cafe_set, 'stools_tavla': T.stools_tavla, 'simit_cart': T.simit_cart,
         'chestnut_cart': T.chestnut_cart, 'flower_stand': T.flower_stand, 'crate_orange': T.crate_orange, 'crate_tomato': T.crate_tomato, 'crate_lemon': T.crate_lemon, 'veg_stack': T.veg_stack, 'book_boxes': T.book_boxes, 'sign_direction': T.sign_direction, 'sign_stop': T.sign_stop, 'street_plate': T.street_plate, 'notice_board': T.notice_board,
         'container': T.container, 'trash_bags': T.trash_bags, 'letter_box': T.letter_box, 'hydrant': T.hydrant, 'cat_house': T.cat_house, 'cobbler_box': T.cobbler_box, 'broom_bucket': T.broom_bucket, 'gas_bottles': T.gas_bottles, 'ladder': T.ladder, 'parasol': T.parasol,
         'bicycle_city': T.bicycle_city, 'bicycle_old': T.bicycle_old, 'hand_cart': T.hand_cart, 'laundry_6': T.laundry_6, 'laundry_9': T.laundry_9, 'bunting_race': T.bunting_race, 'garland_flags': T.garland_flags, 'cables_street': T.cables_street, **R.PROPS, **X.PROPS, **W.PROPS}
PROPS.update(E.PROPS)          # race things of the second generation
EYES = np.array([(-14.0, -7.0, 4.0)], np.float32)                                # reflections as the upright view sees them: from behind the rider
HALF = dict(van_delivery=0.5, minibus=0.5, tram_old=0.45, refuse_lorry=0.85)    # half the width of the flat strip on a rounded roof
GREEN = {'tree_plane': G.tree_plane, 'tree_fig': G.tree_fig, 'planter_geranium': G.planter_geranium, 'planter_lavender': G.planter_lavender, 'planter_olive': G.planter_olive}

# set: (width, height of the picture, models). Order = order of baking: what the trails need comes first.
SETS = {
    'kickers': (2048, 1536, ['kicker_wood_s', 'kicker_wood_m', 'kicker_wood_l']),
    'garage': (1024, 1536, ['garage_roof']),
    'gates': (2048, 1536, ['finish_arch', 'checkpoint_gate', 'start_gate']),        # their lettering passes close to the lens: most of the picture is for the banners (dens)
    'race': (1536, 1024, ['crowd_barrier', 'crowd_barrier_b', 'board_jump', 'gate_pole_red', 'tyre_wall', 'crash_mat']),
    'straw': (1024, 512, ['hay_bale', 'hay_stack']),          # with cut-out wisps
    'lights': (1024, 1024, ['lamp_double', 'lamp_wall', 'lamp_modern', 'bench_iron', 'bench_blue', 'cafe_set', 'stools_tavla', 'street_plate', 'letter_box', 'hydrant']),
    'plants': (1024, 2048, list(GREEN)),
    'market': (1024, 1536, ['simit_cart', 'chestnut_cart', 'flower_stand', 'crate_orange', 'crate_tomato', 'crate_lemon', 'veg_stack', 'book_boxes', 'hand_cart']),
    'corner': (1024, 1536, ['sign_direction', 'sign_stop', 'notice_board', 'container', 'trash_bags', 'cat_house', 'cobbler_box', 'broom_bucket', 'gas_bottles', 'ladder', 'parasol']),
    'cycles': (1024, 1024, ['bicycle_city', 'bicycle_old', 'scooter', 'moped_crate']),
    'cross': (1024, 1536, ['bunting_cross', 'garland_cross', 'laundry_cross', 'bulbs_cross']),
    'cars': (1024, 1536, ['car_saloon', 'car_taxi']),
    'vans': (1024, 1536, ['van_delivery', 'car_city']),
    'trucks': (1024, 1536, ['pickup_loaded', 'refuse_lorry']),
    'minibus': (1024, 1024, ['minibus']),
    'tram': (1024, 1536, ['tram_old']),
    'walls': (1024, 1280, ['side_wall_9', 'side_wall_6']),
}
# what a look does not need: names of sets or models
SIZE = {('uludag', 'kickers'): (1024, 1536), ('uludag', 'race'): (1024, 1024), ('uludag', 'straw'): (512, 512)}          # fewer models of a set: a smaller picture
LESS = {'balat': ('gate_pole_red', 'crash_mat'), 'mardin': ('crash_mat', 'garage'), 'istanbul': ('gate_pole_red', 'crash_mat', 'garage'), 'liman': ('kickers', 'garage', 'gate_pole_red', 'board_jump'), 'uludag': ('kicker_wood_s', 'kicker_wood_l', 'gate_pole_red', 'crash_mat', 'board_jump', 'hay_stack', 'tyre_wall')}
SKIP = {'mardin': ('tram', 'letter_box', 'hydrant', 'tree_plane', 'planter_lavender'), 'liman': ('tram', 'chestnut_cart', 'book_boxes', 'plants', 'cross'), 'istanbul': ('refuse_lorry', 'planter_geranium', 'planter_lavender', 'planter_olive', 'bunting_cross'),
        'uludag': ('garage', 'market', 'tram', 'minibus', 'cars', 'vans', 'cycles', 'refuse_lorry', 'laundry_cross', 'bunting_cross', 'bulbs_cross', 'tree_plane', 'tree_fig', 'planter_olive', 'planter_lavender', 'cafe_set', 'stools_tavla', 'letter_box', 'cobbler_box', 'cat_house', 'parasol', 'street_plate')}

for _k, _v in LESS.items(): SKIP[_k] = (*SKIP.get(_k, ()), *_v)


def ground(look, wall):
    """Street (and house wall) around the plants: they shade and brighten the leaves."""
    g = B('gr')
    if wall: g.quad((-9, .003, -1), (9, .003, -1), (9, .003, 9), (-9, .003, 9), S.plaster('wa', '#d9b98c', 0.4), 0.5)
    else: g.quad((-9, -8, -.004), (9, -8, -.004), (9, 9, -.004), (-9, 9, -.004), S.asphalt('gr', look.d['street'], cracks=0.2), 0.5)
    return g.mesh()


def bake_set(key, look, scale=1.0, sun=9, sky=18):
    w, h, names = SETS[key]; w, h = SIZE.get((look.name, key), (w, h)); w, h = int(w * scale), int(h * scale); names = [n for n in names if n not in SKIP.get(look.name, ())]
    if key == 'plants':
        bs = [GREEN[n]() for n in names]; gr, wl = [], []
        for i, b in enumerate(bs):
            for kind, l in ((False, gr), (True, wl)):
                if kind and b.extras.get('kind') != 'wall': continue
                m = ground(look, kind); m.V = m.V + np.array([44.0 * i, 0, 0]); l.append(m)
        return G.bake_green(bs, look, w, h, G.GROUPS, ground=gr, wall=wl, n_sun=sun, n_sky=sky, gloss=0)
    ms = [PROPS[n]().mesh() for n in names]; kw = dict(n_sun=sun, n_sky=sky, gloss=6, rounded=True, relief=P.night(), eye=EYES, rear=True)
    if key in ('race', 'gates', 'kickers', 'straw'): kw.update(weight=lambda d: np.array([getattr(x, 'dens', 1.0) for x in d.mats])[d.mat])
    if key == 'walls': kw.update(cams=W.eyes(), weight=W.weight, low=1.0, min_vis=0.0)      # they lie below the riding line and are seen from the right and from behind
    return [bake(ms[0], look, w, h, **kw)] if len(ms) == 1 else bake_many(ms, look, w, h, **kw)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--look', default='balat'); ap.add_argument('--sets', default=''); ap.add_argument('--export', action='store_true'); ap.add_argument('--bake', action='store_true', help='only bake, write no kit'); ap.add_argument('--draft', action='store_true'); ap.add_argument('--cache', default=os.path.join(tempfile.gettempdir(), 'kit_street')); ap.add_argument('--out', default=''); ap.add_argument('--sheet', default='')
    q = ap.parse_args(); look = Look(q.look); P.Now.look = look; P.Now.lit = look.lit; d = os.path.join(q.cache, q.look + ('_draft' if q.draft else '')); os.makedirs(d, exist_ok=True); bad = []
    for key in ([] if q.export else q.sets.split(',') if q.sets else [k for k in SETS if k not in SKIP.get(q.look, ())]):
        if key in SKIP.get(q.look, ()): continue
        t = time.time()
        try: r = bake_set(key, look, 0.5 if q.draft else 1.0, *((5, 8) if q.draft else (9, 18)))
        except Exception: traceback.print_exc(); print(f'set {key} FAILED', flush=True); bad.append(key); continue
        with open(os.path.join(d, key + '.tmp'), 'wb') as f: pickle.dump([slim(m) for m in r], f, protocol=4)
        os.replace(os.path.join(d, key + '.tmp'), os.path.join(d, key + '.pkl')); print(f'set {key}: {time.time() - t:.0f} s', flush=True)
    if q.bake: return sys.exit('failed: ' + ' '.join(bad) if bad else 0)
    done = []
    for key in SETS:
        p = os.path.join(d, key + '.pkl')
        if os.path.exists(p):
            with open(p, 'rb') as f: l = pickle.load(f)
            pic = l[0].rgba
            for m in l: m.rgba = pic; m.atlas = f'street_{key}'
            done += l
    for m in done: m.name in HALF and m.extras.update(half=HALF[m.name])
    if done: out = q.out or os.path.join(ROOT, 'assets', 'models', f'kit_street_{q.look}.glb'); save_kit(out + '.tmp', done); os.replace(out + '.tmp', out)
    if q.sheet:
        import kit_views; [kit_views.views([m for m in done if m.atlas == 'street_' + k], os.path.join(q.sheet, f'{q.look}_{k}.jpg'), E.CAMS) for k in SETS if k in ('kickers', 'gates', 'race', 'straw', 'plants', 'market', 'cross') and any(m.atlas == 'street_' + k for m in done)]; done = [m for m in done if m.atlas[7:] in ('garage',)]
        from bake import show
        for m in done:
            if m.atlas[7:] not in ('kickers', 'garage', 'gates', 'hut', 'race', 'cross', 'hang') and m.name != 'lamp_modern': continue
            lo, hi = (np.asarray(v, float) for v in m.box); c = (lo + hi) / 2; e = np.array((-0.9, -0.75, 0.42)); show([m], os.path.join(q.sheet, f'{q.look}_{m.name}.png'), eye=tuple(c + e / np.linalg.norm(e) * (np.linalg.norm(hi - lo) * 1.12 + 0.3)), at=tuple(c), fov=44, size=(480, 400), bg='#8f959b')


class Baked:
    """What save_kit() and show() need of a baked model."""


def slim(m):
    o = Baked(); o.mats = []
    for k in ('V', 'tri', 'at', 'uvt', 'name', 'extras', 'anim', 'rgba', 'cut', 'dens', 'box', 'size'):
        if hasattr(m, k): setattr(o, k, getattr(m, k))
    if not hasattr(o, 'box'): o.box = m.V.min(0), m.V.max(0)
    return o


if __name__ == '__main__': sys.modules['kit_street'] = sys.modules['__main__']; main()
