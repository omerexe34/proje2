"""Dark faces that lie a little above a lit one: what is covered while the light is computed comes out black, and when something lifts it afterwards (unfight.py, a changed joint) a roof is full of black patches.
blackover.py kit_karadeniz [kit_…] [models=a,b] [near=30: mm between the two] [dark=0.07] [min=60: cm² that are told] [n=24000]      seen from the real places of the camera only (seen.json)"""
import json, os, sys, time
import numpy as np
import embreex.mesh_construction as mc, embreex.rtcore_scene as rs
from fight import eyes, overlaps
from flicker import colour, load
from through import ROOT


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); names = [a for a in sys.argv[1:] if '=' not in a]; seen = json.load(open(os.path.join(ROOT, 'tools/bake/seen.json')))['models']; only = set(filter(None, o.get('models', '').split(','))); near, dark, least, n = float(o.get('near', 30)) / 1000, float(o.get('dark', .07)), float(o.get('min', 60)), int(o.get('n', 24000)); G = np.array([.30, .55, .15])
    for k in names:
        t0 = time.time(); L = []; R = load(os.path.join(ROOT, 'assets/models', k + '.glb'))
        for m, parts in R.items():
            if only and m not in only: continue
            T = np.concatenate([p[0] for p in parts]); U = np.concatenate([p[1] for p in parts]); W = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts)]); ok = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2 > 1e-7; T, U, W = T[ok], U[ok], W[ok]
            if not len(T): continue
            x, w, N, a, b = overlaps(T, near, n)
            if not len(x): continue
            up = (N[a] * (T[b, 0] - x)).sum(1) < -2e-5; x, a, b = x[up], a[up], b[up]          # (a: the face on top, b: the one below it)
            if not len(x): continue
            E = eyes(seen, m, T); eye = E[np.linalg.norm(E - x.mean(0), axis=1).argsort()[:24]]; v = ((eye[:, None] - x[None]) * N[a][None]).sum(2).max(0) > .05; x, a, b = x[v], a[v], b[v]; g = [p[2] for p in parts]; ca, cb = colour(x, T[a], U[a], g, W[a]) @ G, colour(x, T[b], U[b], g, W[b]) @ G; f = (ca < dark) & (cb > 3 * np.maximum(ca, .03)); x, a, ca, cb = x[f], a[f], ca[f], cb[f]
            if len(x) * w * 1e4 < least: continue
            sc = rs.EmbreeScene(); mc.TriangleMesh(sc, T.reshape(-1, 3).astype(np.float32), np.arange(len(T) * 3).reshape(-1, 3)); free = np.zeros(len(x), bool)          # (is there a free line of sight from one of the camera places?)
            for e in eye: d = e - x; h = sc.run((x + N[a] * 6e-4).astype(np.float32), d.astype(np.float32), output=1); free |= (h['primID'] < 0) | (h['tfar'] > .999)
            x, a, ca, cb = x[free], a[free], ca[free], cb[free]; cm = len(x) * w * 1e4
            if cm < least: continue
            h = np.unique(np.round(N[a] * 2) / 2, axis=0, return_counts=True); L.append((cm, m, h[0][h[1].argmax()], np.median(x, 0), np.ptp(x, 0), ca.mean(), cb.mean()))
        L.sort(key=lambda e: -e[0]); print(f'{k}: {len(L)} of {len(R)} models with dark faces above lit ones, {time.time() - t0:.0f} s', flush=True)
        for cm, m, q, at, size, p, r in L[:int(o.get('top', 14))]: print(f'   {m}: {cm:.0f} cm², most look {q.tolist()}, around {np.round(at, 2).tolist()}, spread {np.round(size, 2).tolist()}, {p:.2f} over {r:.2f}', flush=True)


if __name__ == '__main__': main()
