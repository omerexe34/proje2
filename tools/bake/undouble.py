"""Faces that lie in each other: shut.py and leafbacks.py give backs to what a camera sees from behind, and a finished kit that went through both has the back of a back in the very place of the front. Two
pictures in one place flicker, and where a coarse one (a back of ten points of the picture) lies a few millimetres in front of a fine one, the rider sees blocks of colour: the rug on the railing of Balat.
Of all faces with the same corners that look the same way this keeps one and takes the others out of the lists. Everything else stays byte for byte as it is.
  python tools/bake/undouble.py kit_balat [kit_…] [models=a,b] [gap=8: mm that a coarse picture may lie in front of a fine one] [fine=8: how many times finer that one has to be] [show=6] [out=folder] [dry=1]
In one place (up to half a millimetre): the first in the list stays, the bakery's own; a later one only if its picture is finer AND about as bright (the inside of a wall is dark: laid over the light outside of it, it was a
black wall below the pots of Balat). Further apart: only what is `fine` times coarser and lies in front goes, and only if the finer one is not much darker (covered by it while baking).
Call it after leafbacks.py: that gives a card its back as a whole, also where the bakery had already given one.
trim.bin, skin.bin and simple.bin have to be made anew for these models."""
import json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from leafbacks import matrix
from through import ROOT
from unfight import File

BAKERY = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)                      # axes of the file → axes of the bakery (z up)


def lists(F):
    """[(name of the model, matrix, primitive, picture)] of everything solid with a picture"""
    out = []

    def walk(i, M, top):
        d = F.J['nodes'][i]; M = M @ matrix(d); top = top or d.get('name')
        for p in F.J['meshes'][d['mesh']]['primitives'] if 'mesh' in d else ():
            m = F.J['materials'][p['material']] if 'material' in p else {}; g = F.pic(m)
            if g is not None and not m.get('doubleSided') and m.get('alphaMode', 'OPAQUE') == 'OPAQUE' and 'TEXCOORD_0' in p['attributes'] and 'indices' in p: out.append((top, M, p, g))
        for c in d.get('children', ()): walk(c, M, top)
    for i in F.J['scenes'][F.J.get('scene', 0)]['nodes']: walk(i, np.eye(4), None)
    return out


def work(F, name, L, gap, fine):
    """→ {number of the list: triangles that go}, what to say about them"""
    T, U, W, K, px, lum = [], [], [], [], [], []
    for k, (_, M, p, g) in enumerate(L):
        r, f = F.raw(p['attributes']['POSITION']); V = ((r.astype(np.float64) * f) @ M[:3, :3].T + M[:3, 3]) @ BAKERY.T; I = F.raw(p['indices'])[0].ravel().reshape(-1, 3).astype(np.int64); u, f = F.raw(p['attributes']['TEXCOORD_0']); u = u[I].astype(np.float64) * f * g[2] + g[1]; h, w = g[0].shape[:2]
        e, q = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]; T.append(V[I]); U.append(u); W.append(np.full(len(I), k)); K.append(np.arange(len(I))); px.append(np.abs(e[:, 0] * q[:, 1] - e[:, 1] * q[:, 0]) / 2 * h * w * 4)          # (the pictures are read at half size)
        lum.append(np.mean([g[0][np.clip((s[:, 1] * h).astype(int), 0, h - 1), np.clip((s[:, 0] * w).astype(int), 0, w - 1)].mean(1) for s in (u.mean(1), (u[:, 0] * 2 + u[:, 1] + u[:, 2]) / 4, (u[:, 1] * 2 + u[:, 2] + u[:, 0]) / 4, (u[:, 2] * 2 + u[:, 0] + u[:, 1]) / 4)], 0))
    T, W, K, px, lum = (np.concatenate(q) for q in (T, W, K, px, lum)); c = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(c, axis=1) / 2; ok = np.nonzero(a > 2e-5)[0]
    if len(ok) < 2: return {}, []
    N = c / np.maximum(2 * a, 1e-12)[:, None]; m = T.mean(1); P = cKDTree(m[ok]).query_pairs(gap + .001, output_type='ndarray')
    if not len(P): return {}, []
    i, j = ok[P[:, 0]], ok[P[:, 1]]; q = (N[i] * N[j]).sum(1) > .99; i, j = i[q], j[q]; d = T[j] - T[i][:, [0, 1, 2]]; best = np.full(len(i), 1e9); away = np.zeros(len(i)); n = N[i]
    for o in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)):          # the same three corners, wherever the list begins
        d = T[j][:, o] - T[i]; h = (d * n[:, None]).sum(2); s = np.linalg.norm(d - h[..., None] * n[:, None], axis=2).max(1); z = s < best; best[z] = s[z]; away[z] = h[z].mean(1)
    q = best < .0015; i, j, away = i[q], j[q], away[q]; gone = np.zeros(len(T), bool); tell = []; fineness = px / np.maximum(a, 1e-9)          # (away: so far lies j in front of i)
    for one in np.argsort(np.abs(away)):
        x, y, h = i[one], j[one], away[one]
        if gone[x] or gone[y]: continue
        if abs(h) <= .0005:          # the first in the list is the bakery's own face, the later one was put there as the back of something; if that one is finer and about as bright, it may stay
            win, lose = (x, y) if (W[x], K[x]) < (W[y], K[y]) else (y, x)
            if fineness[lose] > 1.5 * fineness[win] and .6 < lum[lose] / max(lum[win], 1e-6) < 1 / .6: win, lose = lose, win
        else:
            win, lose = (x, y) if h > 0 else (y, x)          # (the front one goes, if the one behind is much finer)
            if fineness[win] < fine * fineness[lose] or lum[win] < .6 * lum[lose]: continue
        gone[lose] = True; tell.append((a[lose], m[lose], N[lose], px[lose], px[win], lum[lose], lum[win], h))
    return {k: K[(W == k) & gone] for k in range(len(L)) if ((W == k) & gone).any()}, sorted(tell, key=lambda t: -t[0])


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); names = [a for a in sys.argv[1:] if '=' not in a]; only = set(filter(None, o.get('models', '').split(','))); gap, fine, show = float(o.get('gap', 8)) / 1000, float(o.get('fine', 8)), int(o.get('show', 6))
    for k in names:
        path = os.path.join(ROOT, 'assets/models', k + '.glb'); F = File(path); t0 = time.time(); by, sum_ = {}, 0; [by.setdefault(e[0], []).append(e) for e in lists(F)]; used = [p['indices'] for m in F.J['meshes'] for p in m['primitives'] if 'indices' in p]
        for name, L in by.items():
            if only and name not in only: continue
            out, tell = work(F, name, L, gap, fine)
            if not tell: continue
            print(f'  {name}: {len(tell)} of {sum(F.J["accessors"][p["indices"]]["count"] // 3 for _, _, p, _ in L)} triangles taken out, {sum(t[0] for t in tell):.2f} m²'); sum_ += len(tell)
            for t in tell[:show]: print(f'      {t[0]:7.4f} m² at {np.round(t[1], 2).tolist()} looks {np.round(t[2], 1).tolist()}: {t[3]:.0f} points of the picture, brightness {t[5]:.2f}; stays: {t[4]:.0f}, {t[6]:.2f}; {abs(t[7]) * 1000:.1f} mm apart')
            for n, cut in out.items():
                i = L[n][2]['indices']; assert used.count(i) == 1, 'a list used twice'; r = F.raw(i)[0].ravel(); I = r.copy().reshape(-1, 3); keep = np.ones(len(I), bool); keep[cut] = False; I = I[keep]; r[:I.size] = I.ravel(); F.J['accessors'][i]['count'] = int(I.size); [F.J['accessors'][i].pop(b, None) for b in ('min', 'max')]
        if sum_ and not o.get('dry'): F.save(os.path.join(o.get('out', os.path.dirname(path)), k + '.glb'))
        print(f'{k}: {sum_} triangles taken out, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__': main()
