"""Takes the old beard (Baran) and the old braid (Defne) out of the finished rider files: both belong to the head now (assets/models/face_<rider>.glb). Everything else keeps its bytes, a second run finds nothing.
    $BAKE_PY tools/human/rider_face_body.py [defne,baran]"""
import os, sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'blender')]
from rider_a_round import File


def strip(who):
    path = f'assets/models/rider_{who}.glb'; f = File(path); names = [f.j['nodes'][k]['name'] for k in f.j['skins'][0]['joints']]; gone = 0
    for n in f.j['nodes']:
        if n.get('name') != 'Body' or 'mesh' not in n: continue
        for p in f.j['meshes'][n['mesh']]['primitives']:
            A = p['attributes']; X, J, W, T = f.get(A['POSITION']), f.get(A['JOINTS_0']), f.get(A['WEIGHTS_0']).astype(float), f.get(p['indices']).reshape(-1, 3).astype(np.int64); main = np.array(names)[J[np.arange(len(J)), W.argmax(1)]]
            _, w = np.unique(np.round(X * 2e4).astype(int), axis=0, return_inverse=True); w = w.ravel(); E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]]]); c = connected_components(coo_matrix((np.ones(len(E)), (w[E[:, 0]], w[E[:, 1]])), shape=(w.max() + 1,) * 2), False)[1][w]; out = np.zeros(c.max() + 1, bool)
            for k in np.unique(c): q = c == k; share = np.isin(main[q], ['head', 'tail1', 'tail2', 'tail3', 'tail4']).mean(); out[k] = (who == 'defne' and np.char.startswith(main[q].astype(str), 'tail').any() and share > .5) or (who == 'baran' and share > .8 and X[q, 0].max() > .06)
            cut = out[c][T].all(1)
            if not cut.any(): continue
            v = np.unique(T[~cut]); new = np.full(len(X), -1); new[v] = np.arange(len(v)); q = X[np.unique(T[cut])]; print(who, p.get('material'), 'triangles out', int(cut.sum()), 'of', len(T), 'box', q.min(0).round(3), q.max(0).round(3)); gone += int(cut.sum())
            for a in A.values(): f.put(a, f.get(a)[v])
            for t in p.get('targets', []): [f.put(a, f.get(a)[v]) for a in t.values()]
            f.put(p['indices'], new[T[~cut]].ravel())
    if gone: print(path, f.save(path) // 1024, 'KB')
    else: print(who, 'nothing left to take out')


if __name__ == '__main__': [strip(w) for w in (sys.argv[1] if len(sys.argv) > 1 else 'defne,baran').split(',')]
