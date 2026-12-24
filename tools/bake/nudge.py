"""Small repairs of a finished kit without a new bake: puts some points of a model somewhere else, in place (lists, pictures and the numbers of all points stay, so skin.bin and trim.bin still fit; simple.bin has to be made again).
  python tools/bake/nudge.py kit_port gantry "x=-2.99:-2.90 z=9.86:9.88 > z=9.80" ["…" …]      metres, axes of the bakery (x along the street, -y towards the street, z up): all points in this box → this value (x+=0.37: so much further)"""
import os, sys
import numpy as np
from through import ROOT
from unfight import File


def main():
    kit, model, *rules = sys.argv[1:]; path = os.path.join(ROOT, 'assets/models', kit + '.glb'); F = File(path); parts = F.models()[model]
    for rule in rules:
        where, to = rule.split('>'); box = {q[0]: tuple(map(float, q[2:].split(':'))) for q in where.split()}; to = {q[0]: (float(q[q.index('=') + 1:]), '+=' in q) for q in to.split()}; moved = 0
        for M, pa, *_ in parts:
            r, f = F.raw(pa); P = (r.astype(np.float64) * f) @ M[:3, :3].T + M[:3, 3]; P = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1); on = np.ones(len(P), bool)
            for a, (lo, hi) in box.items(): c = P[:, 'xyz'.index(a)]; on &= (c >= lo) & (c <= hi)
            for a, (v, more) in to.items(): P[on, 'xyz'.index(a)] = P[on, 'xyz'.index(a)] + v if more else v
            q = np.stack([P[on, 0], P[on, 2], -P[on, 1]], 1); q = (q - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T / f; r[on] = np.round(q).astype(r.dtype) if np.dtype(r.dtype).kind != 'f' else q.astype(r.dtype); moved += int(on.sum())
        print(f'{model}: {moved} points: {rule}')
    F.save(path)


if __name__ == '__main__': main()
