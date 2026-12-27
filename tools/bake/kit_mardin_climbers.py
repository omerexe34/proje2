"""Lighter versions of the climbing plants (<house>_leaf, kit_mardin_green.climbing) for the houses from 34 m on: fewer sprays, each that much larger, chosen so that the plant stays covered as seen from the street. From the
main folder, after every new bake of the set `garden`: python tools/bake/kit_mardin_climbers.py [kit_mardin | file.glb] [share=.26]"""
import os, sys
import numpy as np
import fartree as F_
from fartree import BAKERY, ROOT, File, graft, parts, picture, put

NAMES = [n + '_leaf' for n in ('house_round', 'house_stair', 'house_iwan', 'house_blue', 'garden_wall')]
F_.ELEV = (.05, .20, .45, .8)


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); kit = ([a for a in sys.argv[1:] if '=' not in a] or ['kit_mardin'])[0]; path = kit if kit.endswith('.glb') else os.path.join(ROOT, 'assets/models', kit + '.glb'); F = File(path); N = F.J['nodes']; top = F.J['scenes'][0]['nodes']
    for n in NAMES:
        i = next((i for i in top if N[i]['name'] == n), None)
        if i is None: print(n, 'is not there'); continue
        L = parts(F, i); assert len(L) == 1, 'one picture only'; p, M = L[0]; pic = picture(F, F.J['materials'][p['material']]); X, k = F.raw(p['attributes']['POSITION']); V = ((X.astype(float) * k) @ M[:3, :3].T + M[:3, 3]) @ BAKERY.T; R, one = F.raw(p['attributes']['TEXCOORD_0']); uv = R.astype(float) * one * pic[2] + pic[1]; I = F.raw(p['indices'])[0].ravel().reshape(-1, 3).astype(np.int64)
        P, S, J = F_.lighter(V, uv, I, pic, max(60, int(len(I) * float(o.get('share', .26)))), float(o.get('grow', 1.5)), .05, .05, True); print(f'  {n}: {len(I)} → {len(J)} triangles', flush=True); W = P @ BAKERY; c, z = (W.min(0) + W.max(0)) / 2, float((W.max(0) - W.min(0)).max()) / 2; pos, node = (W.astype(X.dtype), {}) if X.dtype.kind == 'f' else (np.round((W - c) / z / k).astype(X.dtype), dict(translation=c.tolist(), scale=[z] * 3))
        A = {a: put(F, pos if a == 'POSITION' else F.raw(j)[0][S], F.J['accessors'][j]) for a, j in p['attributes'].items()}; F.J['meshes'].append(dict(name=n + '_far', primitives=[dict(attributes=A, indices=put(F, J.ravel().astype('<u2'), F.J['accessors'][p['indices']], index=True), material=p['material'])])); old = [j for j in top if N[j]['name'] == n + '_far']; top[:] = [j for j in top if j not in old] + [len(N)]; N.append(dict(name=n + '_far', mesh=len(F.J['meshes']) - 1, **node, extras={**N[i].get('extras', {}), 'kind': 'far'}))
    t = path + '.tree'; F.save(t); graft(t, [], o.get('out', path)); os.remove(t); print(o.get('out', path), os.path.getsize(o.get('out', path)), 'bytes')


if __name__ == '__main__': main()
