"""Generates assets/models/gear_body.glb: chest protectors, neck brace, knee and elbow guards, hip pack, fitted to all four riders.

  PY=<python with bpy, numpy, scipy, pillow, numba>
  $PY tools/blender/gear_body.py all                     everything, then packs the GLB (about 3 minutes; or one group per call: small, chest_yaris ...)
  $PY tools/blender/gear_body.py chest_yaris small       rebuilds single groups, then packs what is in the cache
  options: --quick (no ambient occlusion), --atlas (also writes a colour preview of the atlas next to the cache)
Run it again whenever a rider model changes: the items are fitted to the riders' clothes.

Modules: gear_body_base (riders, shells, modelling in shell space), _tex (atlas painter), _parts (panels, plates, straps), _sculpt (relief -> mesh and maps), _chest (four chest protectors),
_small (neck, knees, elbows, pack), _glb (writer). Helpers for lettering, trim sheet and occlusion come from gear_head_*. Built groups are cached (GEAR_CACHE).
Nodes: <item>[_R|_L]__<rider>, geometry in place on that rider's rest pose, skinned to scene.extras.bones (names; knee*/elbow* are half-way joints that
src/render/bodygear.js provides). neck_karbon_over = the brace for wearing on top of a chest protector.
Paint: mask as usual (colour 1, 2, 3 in r, g, b); alpha 0 = dark fabric or black plastic, metal channel = steel (both keep their colour, see bodygear.js).
"""
import os, pickle, shutil, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gear_body_base import *
from gear_body_glb import write_glb
from gear_body_tex import Tex, TexA
from gear_head_tex import black_sheet
import gear_body_chest as chest
import gear_body_small as small

CACHE = os.environ.get('GEAR_CACHE', os.path.join(tempfile.gettempdir(), 'gear_body_cache')); OUT = os.environ.get('GEAR_BODY_OUT', os.path.join(ROOT, 'assets/models/gear_body.glb'))
GROUPS = [*chest.ALL, 'small']; ORDER = ['chest_hafif', 'chest_yaris', 'chest_zirh', 'chest_retro', 'neck_karbon', 'neck_karbon_over'] + [f'{n}_{s}' for n in small.PAIRS for s in 'RL'] + ['pack_kucuk']


def four(W):
    """The four strongest bones of every vertex, weights as bytes."""
    J = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, J, 1); w /= w.sum(1, keepdims=True); w8 = np.round(w * 255).astype(int); w8[:, 0] += 255 - w8.sum(1); return np.where(w8 > 0, J, 0), w8


def solve(item, slot, quick):
    """Item -> groups per material with positions for all riders, skin weights and baked occlusion."""
    out = []
    for mat in ('PAINT', 'BLACK'):
        ps = [p for p in item.parts if p.mat == mat and len(p.F)]
        if not ps: continue
        o, F = 0, []
        for p in ps: F.append(p.F + o); o += len(p.Q)
        J, w8 = four(np.vstack([p.skin() for p in ps])); S = {r: [p.solve(r) for p in ps] for r in RIDERS}
        for r in RIDERS:                                   # sleeves are closed behind: same normals on both sides of the seam
            for p, (P, N) in zip(ps, S[r]):
                if getattr(p, 'wrap', False) or p.side == 'ang': i, j = np.where(p.Q[:, 0] < -179.9)[0], np.where(p.Q[:, 0] > 179.9)[0]; (N.__setitem__(i, unit(N[i] + N[j])), N.__setitem__(j, N[i])) if len(i) == len(j) and len(i) else None
        own = {}
        if slot.startswith('Chest'):                       # straps and panels lie on the shirt: every rider's own cloth weights
            for r in RIDERS: WEAR[0] = r; own[r] = four(np.vstack([p.skin() for p in ps]))
            WEAR[0] = 'kaan'
        out.append(dict(own=own, mat=mat if mat == 'BLACK' else slot, F=np.vstack(F), U=np.vstack([p.U for p in ps]), K=np.concatenate([p.K for p in ps]), B=np.concatenate([np.full(len(p.Q), getattr(p, 'baked', False)) for p in ps]), J=J, W=w8, P={r: np.vstack([x[0] for x in S[r]]) / 1000 for r in RIDERS}, N={r: np.vstack([x[1] for x in S[r]]) for r in RIDERS}))
    ms = []
    for g in out: m = Mesh(); m.P, m.N, m.F = g['P']['kaan'] * 1000, g['N']['kaan'], g['F']; ms.append(m)
    body = Mesh(); R = rider('kaan'); [body.add(R.parts[n]['P'], np.zeros_like(R.parts[n]['P']), R.parts[n]['F'], 'x') for n in ('Jersey', 'Pants')] if not quick else None
    for g, m in zip(out, ms): a = 1 if quick else np.where(g['B'], 1, vertex_ao(m, [x for x in ms if x is not m] + [body], 40, 60.0)); g['C'] = g['K'] * (0.42 + 0.58 * np.clip(np.asarray(a) * 1.12, 0, 1)) * np.ones(len(g['K']))
    return out


def textures(A, name):
    m, n, o = A.maps(); return dict(map=TexA(m, name=name + '_mask'), normal=Tex(n, lossless=False, quality=86, name=name + '_normal'), orm=Tex(o, lossless=False, quality=76, name=name + '_orm'))


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; quick = '--quick' in sys.argv; os.makedirs(CACHE, exist_ok=True)
    if not a: raise SystemExit(__doc__)
    for g in (GROUPS if a == ['all'] else [] if a == ['pack'] else a):
        t = time.time()
        if g == 'small': A, its = small.build()
        else: A, I = chest.ALL[g](); its = {g: (I, 'Chest')}
        if '--atlas' in sys.argv: A.preview().save(os.path.join(CACHE, g + '.png'))
        T = textures(A, g); [T[k].bytes() for k in T]; items = {n: solve(I, f'{slot}:{g}', quick) for n, (I, slot) in its.items()}; mats = {f'{s}:{g}': dict(name='PAINT_' + s, **T) for s in {s for _, s in its.values()}}; pickle.dump((items, mats), open(os.path.join(CACHE, g + '.pkl'), 'wb'))
        print(g, f'{time.time() - t:.1f} s', {k: round(len(v.bytes()) / 1e3) for k, v in T.items()}, 'kB', {n: sum(len(x['F']) for x in gs) for n, gs in items.items()}, flush=True)
    f = os.path.join(CACHE, 'black.pkl')
    if not os.path.exists(f): s = black_sheet(); B = dict(name='M_Black', map=Tex(s[0], lossless=False, quality=86, repeat=True, name='black_color'), normal=Tex(s[1], lossless=False, quality=88, repeat=True, name='black_normal'), orm=Tex(s[2], lossless=False, quality=84, repeat=True, name='black_orm')); [B[k].bytes() for k in ('map', 'normal', 'orm')]; pickle.dump(B, open(f, 'wb'))
    gone = [g for g in GROUPS if not os.path.exists(os.path.join(CACHE, g + '.pkl'))]
    if gone: raise SystemExit(f'not packed, these groups are not in the cache yet: {gone}; run "all" once')
    items, mats = {}, dict(BLACK=pickle.load(open(f, 'rb')))
    for g in GROUPS:
        p = os.path.join(CACHE, g + '.pkl')
        if os.path.exists(p): i, m = pickle.load(open(p, 'rb')); items.update(i); mats.update(m)
    items = {n: items[n] for n in ORDER if n in items}; f = tempfile.mktemp(suffix='.glb', dir=CACHE); write_glb(f, items, mats); shutil.copyfile(f, OUT + '.part'); os.replace(OUT + '.part', OUT); os.remove(f)
    for n, gs in items.items(): P = np.vstack([g['P']['kaan'] for g in gs]); print(f'{n:18s} {sum(len(g["F"]) for g in gs):5d} tris {sum(len(g["J"]) for g in gs):5d} verts  size {np.round(np.ptp(P, 0) * 1000).astype(int)}  bones', ' '.join(sorted({BONES[j] for g in gs for j in np.unique(g['J'][g['W'] > 25])})))
    print(OUT, round(os.path.getsize(OUT) / 1e6, 2), 'MB')


if __name__ == '__main__': main()
