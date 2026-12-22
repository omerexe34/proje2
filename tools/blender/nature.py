"""Nature kit of all biomes: assets/models/kit_trees.glb, kit_plants.glb, kit_rocks.glb.

    python tools/blender/nature.py                     everything that is missing in the cache, then the three GLBs
    python tools/blender/nature.py --budget 45         stops after about 45 s (exit code 3); call it again until it says "done"
    python tools/blender/nature.py plants              one kit only (trees | plants | rocks)
    python tools/blender/nature.py --redo props:fir_a,impostors:fir_a,sprites:fern_a      forget these cached results first
    python tools/blender/nature.py --redo log_a        the same for all three steps of one name
    python tools/blender/nature.py --fresh             forget the whole cache first

Steps, each cached in tmp/nature_cache (git-ignored, or $NATURE_WORK):
  1. sprites    leaf cards rendered from real geometry in Blender (nature_tex.py), about 15 s each
  2. props      meshes (nature_trees.py, nature_plants.py, nature_rocks.py), 0.1 to 30 s each
  3. impostors  two pictures of every tree for its _lod2, about 10 s each
  4. atlases    LEAF_* WebPs, impostor atlas and the GLBs
All random numbers come from fixed seeds: the same source gives the same kit. Needs bpy, numpy, scipy, scikit-image, Pillow."""
import os, sys, time, shutil, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nature_common as nc, nature_tex as tex, nature_trees as trees, nature_plants as plants, nature_rocks as rocks

KITS = {'trees': trees.ALL, 'plants': plants.ALL, 'rocks': rocks.ALL}
T0 = time.time(); PROPS = os.path.join(nc.WORK, 'props')


def option(name, default=None): return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def left(n, what):
    """Stops when the time budget is used up."""
    if BUDGET and time.time() - T0 > BUDGET: print(f'time budget used up; {n} {what} and what follows still to do: call me again'); sys.exit(3)


def sprites(kits):
    need = [k for a in ATLASES for k in tex.ATLAS[a][1] if a in {x for q in kits for x in USES[q]}]; todo = [k for k in dict.fromkeys(need) if not os.path.exists(os.path.join(tex.SPR, k + '.npy'))]
    for i, k in enumerate(todo): left(len(todo) - i, 'sprites'); tex.make(k)


def props(kit):
    os.makedirs(PROPS, exist_ok=True); out = []; at = {}; atlas = lambda k: at.setdefault(k, None) or at.__setitem__(k, trees.Atlas(k)) or at[k]
    for i, n in enumerate(KITS[kit]):
        f = os.path.join(PROPS, n + '.pkl')
        if not os.path.exists(f):
            left(len(KITS[kit]) - i, kit); t = time.time(); ps = trees.make(n, atlas) if kit == 'trees' else plants.props_of(n, atlas) if kit == 'plants' else rocks.MAKE[n](); pickle.dump(ps, open(f, 'wb')); print(f"{n}: {' / '.join(str(p.tris) for p in ps)} tris, {time.time() - t:.1f} s", flush=True)
        out += pickle.load(open(f, 'rb'))
    return out


def impostors(ps):
    todo = [b for b in ps[::2] if not os.path.exists(os.path.join(trees.IMP, b.name + '.json'))]
    for i, b in enumerate(todo): left(len(todo) - i, 'impostors'); t = time.time(); trees.shoot(b, b.name, trees.pngs()); print(f'{b.name}: impostor, {time.time() - t:.1f} s', flush=True)


def forget(names):
    files = {'sprites': (tex.SPR, '.npy'), 'props': (PROPS, '.pkl'), 'impostors': (trees.IMP, '.json')}
    for n in filter(None, names):
        step, _, name = n.rpartition(':')
        for d, ext in [files[step]] if step else files.values():
            if os.path.exists(os.path.join(d, name + ext)): os.remove(os.path.join(d, name + ext))


ATLASES = list(tex.ATLAS); USES = {'trees': ['LEAF_fir', 'LEAF_firsnow', 'LEAF_broad'], 'plants': ['LEAF_grass', 'LEAF_flower', 'LEAF_shrub'], 'rocks': []}
BUDGET = float(option('--budget', 0))


if __name__ == '__main__':
    kits = [k for k in KITS if k in sys.argv[1:]] or list(KITS)
    if '--fresh' in sys.argv: shutil.rmtree(nc.WORK, ignore_errors=True)
    forget((option('--redo') or '').split(','))
    sprites(kits)
    for kit in kits:
        ps = props(kit); img = tex.images({m for p in ps for m in p.parts})
        if kit == 'trees': impostors(ps); ps, img['LEAF_impostor'] = trees.finish(ps)
        nc.write_glb(os.path.join(nc.MODELS, f'kit_{kit}.glb'), ps, img)
    print(f'done, {time.time() - T0:.0f} s')
