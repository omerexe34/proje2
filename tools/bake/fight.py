"""Faces of a finished kit that lie in one plane and overlap: the graphics chip cannot tell which one is in front, the line or patch flickers while riding.
fight.py kit_uludag [kit_…] [models=a,b] [near=0.4] [min=20]      near: distance of the planes in mm; min: smallest overlap in cm². Only what can be seen from the real camera places (seen.json) counts."""
import glob, json, os, sys, time
import numpy as np
from through import ROOT, read


def overlaps(T, near=.0004, n=24000, seed=1):
    """Corners (n, 3, 3) → points that lie on two faces of the same plane, which look the same way: (places, area of each, normals, triangle a, triangle b)"""
    r = np.random.default_rng(seed); c = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(c, axis=1) / 2; ok = a > 1e-7; T, c, a = T[ok], c[ok], a[ok]; N = c / (2 * a[:, None]); d = (N * T[:, 0]).sum(1)
    k = r.choice(len(T), n, p=a / a.sum()); u, v = r.random((2, n)); f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]; P = T[k, 0] + u[:, None] * (T[k, 1] - T[k, 0]) + v[:, None] * (T[k, 2] - T[k, 0]); w = a.sum() / n; at, na, nb = [], [], []
    for s in range(0, n, 1500):
        p, q = P[s:s + 1500], k[s:s + 1500]; i, j = np.nonzero((np.abs(p @ N.T - d) < near) & (N[q] @ N.T > .9995) & (q[:, None] != np.arange(len(T)))); A, B, C, x = T[j, 0], T[j, 1], T[j, 2], p[i]
        side = np.stack([(np.cross(B - A, x - A) * N[j]).sum(1) / np.linalg.norm(B - A, axis=1), (np.cross(C - B, x - B) * N[j]).sum(1) / np.linalg.norm(C - B, axis=1), (np.cross(A - C, x - C) * N[j]).sum(1) / np.linalg.norm(A - C, axis=1)], 1); g = side.min(1) > .0015          # (a hair inside: faces that only touch do not count)
        at.append(x[g]); na.append(q[i[g]]); nb.append(j[g])
    return np.concatenate(at), w, N, np.concatenate(na), np.concatenate(nb)


def eyes(seen, m, T):
    """The real places of the camera round a model, in its own axes (seen.json). A model that is not in the file (new, or it only turns up in one of the games): places all round it, at the height of the eyes"""
    if m in seen: return np.asarray(seen[m], float)
    lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0); c, r = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2; return np.array([[c[0] + (r + d) * np.cos(a), c[1] + (r + d) * np.sin(a), z] for a in np.arange(0, 6.28, .39) for d in (3, 8) for z in (lo[2] + 2.6, hi[2] + 3.5)])


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); names = [a for a in sys.argv[1:] if '=' not in a]; seen = json.load(open(os.path.join(ROOT, 'tools/bake/seen.json')))['models']; only = set(filter(None, o.get('models', '').split(','))); near, least = float(o.get('near', .4)) / 1000, float(o.get('min', 20))
    for p in sorted(glob.glob(os.path.join(ROOT, 'assets/models/kit_*.glb'))):
        k = os.path.basename(p)[:-4]
        if names and k not in names: continue
        t = time.time(); L = []; m_ = 0
        for m, parts in read(p).items():
            if only and m not in only: continue
            T = np.concatenate([q[0] for q in parts if not q[1]] or [np.zeros((0, 3, 3))]); m_ += 1                 # (leaves that are cut out are left alone)
            if not len(T): continue
            x, w, N, a, b = overlaps(T, near)
            if not len(x): continue
            E = eyes(seen, m, T); eye = E[np.linalg.norm(E - x.mean(0), axis=1).argsort()[:24]]; vis = ((eye[:, None] - x[None]) * N[a][None]).sum(2).max(0) > .05; x, a = x[vis], a[vis]; cm = len(x) * w * 1e4 / 2
            if cm >= least: h = np.unique(np.round(N[a] * 2) / 2, axis=0, return_counts=True); n = h[0][h[1].argmax()]; q = x[(np.round(N[a] * 2) / 2 == n).all(1)]; L.append((cm, m, n, np.median(q, 0), np.ptp(q, 0)))
        L.sort(key=lambda e: -e[0]); print(f'{k}: {len(L)} of {m_} models with faces in one plane, {time.time() - t:.0f} s', flush=True)
        for cm, m, n, at, size in L[:int(o.get('top', 12))]: print(f'   {m}: {cm:.0f} cm², most looks {n.tolist()}, around {np.round(at, 2).tolist()}, spread {np.round(size, 2).tolist()}', flush=True)


if __name__ == '__main__': main()
