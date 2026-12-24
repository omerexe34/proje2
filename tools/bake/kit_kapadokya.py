"""Cappadocia kit "kapadokya": fairy chimneys, inhabited cones, cave houses, the cave hotel, cliffs, terraces and ledges to ride on, the tunnel, far rocks
→ assets/models/kit_kapadokya.glb

    python tools/bake/kit_kapadokya.py                      # bakes every set (about 30 minutes) and writes the kit
    python tools/bake/kit_kapadokya.py --sets cones,far     # only some sets; finished ones wait in the cache (--cache folder)
    python tools/bake/kit_kapadokya.py --export             # writes the kit from the cache          (then: node tools/kits.mjs)
Models: kit_kapadokya_cones.py, _houses.py, _cliffs.py, _rides.py, _tunnel.py; the rock itself: kit_kapadokya_rock.py; shared parts: kit_kapadokya_parts.py."""
import argparse, importlib, os, tempfile, time, traceback
import numpy as np
import atlas as AT
import bake as BK
import kit_kapadokya_parts as P
from bake import bake, save_kit
from kit_kapadokya_rain import true_rock
from kit_mardin import calm
from look import ROOT

LOOK = P.LOOK; EYES = np.array([(-14., -4., 4.)], np.float32)                    # reflections as seen from behind the rider
FAR = ('castle_rock', 'ridge_far')
FAR_CAMS = np.array([(x, y, z) for x in (-130, -70, -20, 20, 45, 90, 160) for y in (-60, -130, -260) for z in (-10, 6, 30)], np.float32)
FREE = ('cone_a', 'cone_b', 'cone_c', 'cone_small', 'cone_group_a', 'cone_group_b')                     # may be turned round or stand below the road: also seen from behind


def models():
    o = {}
    for n in ('cones', 'houses', 'cliffs', 'rides'):
        if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'kit_kapadokya_{n}.py')): o.update(importlib.import_module('kit_kapadokya_' + n).PROPS)
    return o


# model: (width, height of its picture)
SIZE = {'tuff_rubble': (512, 256), 'cone_a': (1536, 1024), 'cone_b': (1536, 1024), 'cone_c': (1536, 1024), 'cone_small': (512, 512), 'cone_group_a': (1536, 1024), 'cone_group_b': (1536, 1024), 'cone_house_a': (1024, 1024), 'cone_house_b': (1024, 1024),
        'cave_house_a': (1024, 1024), 'cave_house_b': (1024, 1024), 'cave_house_c': (1024, 1024), 'cave_house_d': (1024, 1024), 'cave_house_e': (1024, 1024), 'cave_hotel': (1536, 1024),
        'pigeon_cliff': (1536, 1024), 'rock_wall_a': (1024, 1024), 'rock_wall_b': (1024, 768), 'castle_rock': (768, 768), 'ridge_far': (1024, 512),
        'tuff_terrace_12': (1536, 1024), 'tuff_terrace_8': (1024, 1024), 'side_rock_9': (1024, 768), 'tuff_tunnel_14': (1536, 1024), 'tuff_tunnel_14_r': (1024, 1024)}


def around(m, d=12.0):
    """Eyes on the road and, for cones that stand below it, on the far side."""
    lo, hi = m.V.min(0), m.V.max(0); c = (lo + hi) / 2; e = BK.eyes(m); r = max(hi[0] - lo[0], hi[1] - lo[1]) / 2; return np.concatenate([e, np.array([(c[0] + math_cos(a) * (r + d), c[1] + math_sin(a) * (r + d), z) for a in range(0, 360, 30) for z in (1.5, 7.0)], np.float32)])
def math_cos(a): return float(np.cos(np.radians(a)))
def math_sin(a): return float(np.sin(np.radians(a)))


def turned(d):
    """Cones stand on both sides of the road, hardly turned: what looks back along it is seen from near on either side, what looks ahead only in the mirror."""
    k = np.array([getattr(x, 'dens', 1.0) for x in d.mats])[d.mat]; Z = d.V[d.tri][:, :, 2].mean(1); n = d.fn; k = k * np.interp(n[:, 0], (-1, -.45, .15, .6), (1.6, 1.35, .95, .42)); k = np.where(Z < -.35, k * .40, k); return np.where((n[:, 2] > .8) & (Z > 3.5), k * .7, k)


def weight(d):
    """Detail per triangle: the left side, which the player rides towards, as sharp as the front; right walls, roofs and what lies under the road less."""
    k = np.array([getattr(x, 'dens', 1.0) for x in d.mats])[d.mat]; T = d.V[d.tri]; Z = T[:, :, 2].mean(1); n = d.fn; far = d.name in FAR; k = np.where(n[:, 0] < -.55, k * 1.55, k); k = np.where((n[:, 0] > .75), k * .8, k); k = np.where((n[:, 1] > .35), k * .55, k); k = np.where(Z < -.35, k * .40, k); return k if far else np.where((n[:, 2] > .8) & (Z > 3.5), k * .7, k)


NEAR = FREE + ('cone_house_a', 'cone_house_b', 'rock_wall_a', 'rock_wall_b', 'pigeon_cliff')            # rock that the player rides past: cut into storeys, sharpest where the riders are
STOREYS = (-1.3, -.40, .95, 2.3, 4.0, 6.2, 9.0)
BARE = dict(cone_house_a=1.7, cone_house_b=2.2)          # these stand level while the lane beside them falls: so many metres of what lies under the ground are seen at their right end
def height(d):
    """Detail by height: most at the foot and up to a few metres above the riders, little up at the hats, next to none under the ground."""
    z = d.V[d.tri][:, :, 2].mean(1); b = BARE.get(d.name, .55) - .55; return np.interp(z, (-1.5 - b, -1.2 - b, -.5 - b, -.3 - b, 3.5, 6.5, 9.5, 14), (.22, .30, .55, 1.30, 1.25, .95, .72, .60)) / np.where(z < -.35, .40, 1)


def storeys(f):
    """Rock in tall tapering pieces wastes half of its picture: they are cut into storeys that lie close together there."""
    def g(m, angle=48.0): i = f(m, angle); z = m.V[m.tri][:, :, 2].mean(1); big = np.bincount(i, m.area)[i] > 2.5; return np.unique(i * 16 + np.where(big, np.searchsorted(STOREYS, z), 15), return_inverse=True)[1]
    return g


def extra(m): return () if m.name in FAR else (P.ground_plate(-.004 if m.name == 'tuff_rubble' else -BARE.get(m.name, .55)),)


def bake_one(m, w, h, sun=8, sky=16):
    rides = importlib.import_module('kit_kapadokya_rides') if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kit_kapadokya_rides.py')) else None; own = rides and getattr(rides, 'BAKE', {}).get(m.name); kw = dict(n_sun=sun, n_sky=sky, gloss=6, rounded=True, eye=EYES, low=.8, weight=weight, extra=extra(m))
    if m.name in FAR: kw['cams'] = FAR_CAMS
    elif m.name in FREE: kw['cams'] = around(m)
    if own: kw.update(own(m))
    I0 = AT.islands
    if m.name in NEAR: AT.islands = storeys(I0); kw['weight'] = lambda d: (turned if d.name in FREE else weight)(d) * height(d)
    L0 = BK.light; BK.light = kw.pop('shine', lambda f: f)(L0)
    if len(kw.get('extra', ())): kw['cams'] = kw.get('cams', BK.eyes(m)); e = kw['extra']; vis = BK.visibility; BK.visibility = lambda q, c, sc=None, *a, **k: vis(q, c, None, *a, **k)      # the ground lights the model but must not hide its foot
    try:
        with true_rock(BK, m): d = bake(m, LOOK, w, h, **kw)
    finally:
        BK.light = L0; AT.islands = I0
        if len(kw.get('extra', ())): BK.visibility = vis
    d.atlas = 'kapadokya_' + m.name; return d


def write(out, folder, quality):
    """Kit from the finished bakes in the cache, first under another name so that nobody ever reads half a file."""
    from kit_mardin import load_cache
    names = [n for n in SIZE if os.path.exists(os.path.join(folder, n + '.pkl'))]; ms = load_cache(folder, names)
    for m in ms:
        m.rgba = calm(m.rgba)
        if m.anim is not None and m.anim[:, 0].max() < .09 and m.anim[:, 1:].max() <= 0: m.anim = None      # what the wind would move by less than a finger's breadth stands still: four bytes less for every point of a house
    save_kit(out + '.part', ms, quality); os.replace(out + '.part', out); miss = [n for n in SIZE if n not in names]
    print(f'{out}: {len(ms)} models, {os.path.getsize(out) / 1e6:.2f} MB, {sum(len(m.tri) for m in ms)} triangles, {sum(m.rgba.shape[0] * m.rgba.shape[1] for m in ms) / 1e6:.1f} megapixels' + (f'; MISSING {miss}' if miss else ''), flush=True)


def main():
    from kit_mardin import save_cache
    a = argparse.ArgumentParser(); a.add_argument('names', nargs='*'); a.add_argument('--sets', help='cones,houses,cliffs,rides'); a.add_argument('--draft', action='store_true', help='half the size, few rays'); a.add_argument('--cache', default=os.path.join(tempfile.gettempdir(), 'kit_kapadokya')); a.add_argument('--export', action='store_true'); a.add_argument('--quality', type=int, default=80); a.add_argument('--sun', type=int, default=9); a.add_argument('--sky', type=int, default=18); a.add_argument('--out', default=os.path.join(ROOT, 'assets/models/kit_kapadokya.glb')); q = a.parse_args(); M = models(); bad = []
    names = q.names or [n for n in SIZE if not q.sets or any(n in importlib.import_module('kit_kapadokya_' + s).PROPS for s in q.sets.split(','))]
    for n in names if q.names or q.sets or not q.export else ():
        t = time.time(); w, h = SIZE[n]
        try: m = M[n]().mesh(); d = bake_one(m, *((w // 2, h // 2, 3, 6) if q.draft else (w, h, q.sun, q.sky))); save_cache(q.cache, [d]); print(f'{n}: {len(d.tri)} triangles, {d.dens:.0f} px/m, {time.time() - t:.0f} s', flush=True)
        except Exception: bad.append(n); traceback.print_exc(limit=-4)
    if bad: print('FAILED', bad)
    write(q.out, q.cache, q.quality)


if __name__ == '__main__': main()
