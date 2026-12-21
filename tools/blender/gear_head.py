"""Generates assets/models/gear_head.glb: helmets, goggles, goggle straps and the neck gaiter (docs/CONTRACT.md, section 7).

  PY=/tmp/claude-0/s/937855865124/scratchpad/venv/bin/python
  $PY tools/blender/gear_head.py all                    everything (about 2 minutes), then packs the GLB
  $PY tools/blender/gear_head.py helmet_yaris [...]     rebuild single items into the cache, then pack
  $PY tools/blender/gear_head.py --quick helmet_yaris   no AO, writes tmp/gear_head/<item>.glb only

Items are cached in the scratch folder, so single items can be rebuilt in a few seconds. Deterministic (fixed seeds).
"""
import os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gear_head_base import *
from gear_head_glb import Tex, write_glb
import gear_head_tex as tx
import gear_head_helmets as helmets

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
CACHE = os.environ.get('GEAR_CACHE', '/tmp/claude-0/s/937855865124/scratchpad/gear_head/cache'); os.makedirs(CACHE, exist_ok=True)
OUT, TMP = os.path.join(ROOT, 'assets/models/gear_head.glb'), os.path.join(ROOT, 'tmp/gear_head')


def shared():
    f = os.path.join(CACHE, 'sheets.pkl')
    src = os.path.getmtime(tx.__file__)
    if not os.path.exists(f) or os.path.getmtime(f) < src: pickle.dump(dict(black=tx.black_sheet(), pad=tx.pad_sheet(), foam=tx.foam_sheet(), carbon=tx.carbon_sheet()), open(f, 'wb'))
    s = pickle.load(open(f, 'rb')); q = lambda im, **k: Tex(im, lossless=False, repeat=True, **k); f3 = lambda v: np.repeat(v[..., None], 3, -1)
    return dict(BLACK=dict(name='M_Black', map=q(s['black'][0], quality=88), normal=q(s['black'][1], quality=90), orm=q(s['black'][2], quality=88), rough=1.0, metal=1.0),
                PAD=dict(name='M_Pad', map=q(s['pad'][0], quality=82), normal=q(s['pad'][1], quality=84), orm=q(s['pad'][2], quality=80), rough=1.0, metal=1.0, nscale=0.8),
                FOAM=dict(name='M_Foam', color=(0.045, 0.046, 0.05), map=q(f3(s['foam'][0]), quality=80), normal=q(s['foam'][1], quality=84), orm=q(s['foam'][2], quality=80), rough=1.0, metal=1.0),
                CARBON=dict(name='M_Carbon', map=q(s['carbon'][0], quality=85), normal=q(s['carbon'][1], quality=88), orm=q(s['carbon'][2], quality=85), rough=1.0, metal=1.0, coat=1.0, coat_rough=0.06, nscale=0.6))


def paint_mat(slot, P, ao=None):
    mk = P.mask(); o = P.orm(ao); d = dict(name='PAINT_' + slot, map=Tex(mk, name=slot.lower() + '_mask'), orm=Tex(o, lossless=False, quality=90, name=slot.lower() + '_orm'), rough=1.0, metal=1.0, ao=ao is not None)
    if np.abs(P.h).max() > 0: d['normal'] = Tex(P.normal(P.mm), lossless=False, quality=93, name=slot.lower() + '_normal')
    return d


def build(name, quick):
    t = time.time()
    if name in helmets.ALL:
        h = helmets.ALL[name](quick); me = h.mesh; mats = {'PAINT': paint_mat('Helmet', h.paint, h.ao)}
    print(f'{name}: {me.tris} tris, {time.time() - t:.1f} s')
    return me, mats


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; quick = '--quick' in sys.argv
    names = list(helmets.ALL) if a == ['all'] else a
    for n in names:
        me, mats = build(n, quick); me.M = [f'{x}:{n}' if x in mats else x for x in me.M]; mats = {f'{k}:{n}': v for k, v in mats.items()}
        pickle.dump((me.P, me.N, me.UV, me.C, me.F, me.M, me.T, mats), open(os.path.join(CACHE, n + '.pkl'), 'wb'))
        if quick or '--only' in sys.argv:
            r = write_glb(os.path.join(TMP, n + '.glb'), {n: me}, {**shared(), **mats}); print(r)


if __name__ == '__main__': main()
