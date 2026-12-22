"""Generates assets/models/gear_head.glb: helmets, goggles, goggle straps and the neck gaiter (docs/CONTRACT.md, section 7).

  PY=<python with bpy, numpy, scipy, pillow>
  $PY tools/blender/gear_head.py all                    everything (about 4 minutes), then packs the GLB
  $PY tools/blender/gear_head.py helmet_yaris [...]     rebuilds single items (a helmet includes its strap), then packs
  $PY tools/blender/gear_head.py pack                   packs what is in the cache and prints the item table
  $PY tools/blender/gear_head.py --only helmet_yaris    writes tmp/gear_head/<item>.glb instead of the kit (--quick: also without AO)

Modules: gear_head_geo (surfaces, trimming, meshing, AO), _parts (vents, plates, pads, bolts, straps), _tex (masks, lettering, tileable
sheets), _base (what all helmets share), _helmets, _helmets2, _keci (the six helmets), _soft (goggles, straps, gaiter), _glb (writer).
Built items are cached (environment variable GEAR_CACHE, default: the scratch folder). Deterministic: fixed seeds only.
"""
import os, pickle, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gear_head_base import *
from gear_head_glb import Tex, write_glb
import gear_head_tex as tx
import gear_head_helmets as helmets
import gear_head_soft as soft

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
CACHE = os.environ.get('GEAR_CACHE', '/tmp/claude-0/s/937855865124/scratchpad/gear_head/cache')
OUT, TMP = os.path.join(ROOT, 'assets/models/gear_head.glb'), os.path.join(ROOT, 'tmp/gear_head')
NAMES = list(helmets.ALL) + list(soft.GOG) + ['gaiter']
STRAP = lambda n: n.replace('helmet_', 'strap_')
EXTRA = {'gaiter': {'_NECK': soft.NECK}}                    # custom vertex attributes
ORDER = list(helmets.ALL) + list(soft.GOG) + [STRAP(n) for n in helmets.ALL] + ['gaiter']


def cached(name, module, make):
    """Texture sheets that depend on one module only."""
    f = os.path.join(CACHE, name + '.pkl')
    if not os.path.exists(f) or os.path.getmtime(f) < os.path.getmtime(module.__file__): pickle.dump(make(), open(f, 'wb'))
    return pickle.load(open(f, 'rb'))


def shared():
    """Materials used by several items: the black trim sheet, padding, foam, all goggles and straps, all lenses."""
    s = cached('sheets', tx, lambda: dict(black=tx.black_sheet(), pad=tx.pad_sheet(), foam=tx.foam_sheet())); q = lambda im, **k: Tex(im, lossless=False, repeat=True, **k); f3 = lambda v: np.repeat(v[..., None], 3, -1)
    g = cached('sheets_soft', soft, lambda: (soft.paint_goggles(), soft.lens_sheet()))
    return dict(BLACK=dict(name='M_Black', map=q(s['black'][0], name='black_color', quality=88), normal=q(s['black'][1], name='black_normal', quality=90), orm=q(s['black'][2], name='black_orm', quality=88), rough=1.0, metal=1.0),
                PAD=dict(name='M_Pad', map=q(s['pad'][0], name='pad_color', quality=82), normal=q(s['pad'][1], name='pad_normal', quality=84), orm=q(s['pad'][2], name='pad_orm', quality=80), rough=1.0, metal=1.0, nscale=0.8),
                FOAM=dict(name='M_Foam', color=(0.045, 0.046, 0.05), map=q(f3(s['foam'][0]), name='foam_color', quality=80), normal=q(s['foam'][1], name='foam_normal', quality=84), orm=q(s['foam'][2], name='foam_orm', quality=80), rough=1.0, metal=1.0),
                GOG=paint_mat('Goggles', g[0]), LENS=dict(name='M_Lens', map=Tex(g[1], lossless=False, quality=93, name='lens'), rough=0.05, metal=1.0))


def paint_mat(slot, P, ao=None):
    mk = P.mask(); o = P.orm(ao); d = dict(name='PAINT_' + slot, map=Tex(mk, name=slot.lower() + '_mask'), orm=Tex(o, lossless=False, quality=90, name=slot.lower() + '_orm'), rough=1.0, metal=1.0, ao=ao is not None)
    if np.abs(P.h).max() > 0: d['normal'] = Tex(P.normal(P.mm), lossless=float(np.mean(P.h == 0)) > 0.6, quality=93, name=slot.lower() + '_normal')
    return d


def build(name, quick):
    """-> [(item, mesh, own materials)]"""
    t = time.time()
    if name in helmets.ALL:
        h = helmets.ALL[name](quick); s = soft.strap(h, name)
        if not quick: a = vertex_ao(s, (h.mesh,), 48, 30.0); s.C = s.C * (0.35 + 0.65 * a)[:, None]
        r = [(name, h.mesh, {'PAINT': paint_mat('Helmet', h.paint, h.ao)}), (STRAP(name), s, {})]
    elif name in soft.GOG: r = [(name, soft.GOG[name]().done(not quick), {})]
    elif name == 'gaiter': m, P = soft.gaiter(quick); r = [(name, m, {'GAI': paint_mat('Gaiter', P)})]
    else: raise SystemExit(f'unknown item {name}; known: {" ".join(NAMES)}')
    print(', '.join(f'{n} {m.tris} tris' for n, m, _ in r), f'({time.time() - t:.1f} s)')
    return r


def load(names):
    items, mats = {}, dict(shared())
    for n in names:
        P, N, U, C, F, M, T, m = pickle.load(open(os.path.join(CACHE, n + '.pkl'), 'rb')); me = Mesh(); me.P, me.N, me.UV, me.C, me.F, me.M, me.T = P, N, U, C, F, M, T; items[n] = me; mats.update(m)
    return items, mats


def pack():
    miss = [n for n in ORDER if not os.path.exists(os.path.join(CACHE, n + '.pkl'))]
    if miss: raise SystemExit('not built yet: ' + ' '.join(miss))
    items, mats = load(ORDER); f = tempfile.mktemp(suffix='.glb', dir=os.path.dirname(OUT)); r = write_glb(f, items, mats, extra=EXTRA); os.replace(f, OUT)
    print(f'\n{"node":16s} {"tris":>5s} {"draws":>5s}  {"size x y z (mm)":17s} materials')
    for n, x in r.items(): print(f'{n:16s} {x["tris"]:5d} {x["draws"]:5d}  {" x ".join(map(str, x["size"])):17s} ' + ', '.join(f'{k} {v}' for k, v in x['mats'].items()))
    print(f'{OUT}: {os.path.getsize(OUT) / 1e6:.2f} MB, {len(r)} items, {sum(x["tris"] for x in r.values())} triangles')


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; quick = '--quick' in sys.argv; only = quick or '--only' in sys.argv; os.makedirs(CACHE, exist_ok=True)
    if not a: raise SystemExit(__doc__)
    for n in (NAMES if a == ['all'] else [] if a == ['pack'] else a):
        for item, me, mats in build(n, quick):
            me.M = [f'{x}:{n}' if x in mats else x for x in me.M]; mats = {f'{k}:{n}': v for k, v in mats.items()}
            pickle.dump((me.P, me.N, me.UV, me.C, me.F, me.M, me.T, mats), open(os.path.join(CACHE, item + '.pkl'), 'wb'))
            if only: os.makedirs(TMP, exist_ok=True); print(' ', write_glb(os.path.join(TMP, item + '.glb'), {item: me}, {**shared(), **mats}, extra=EXTRA)[item])
    if not only: pack()


if __name__ == '__main__': main()
