"""Corrugated steel sheets of finished models as one flat rectangle each: the ribs are in the picture anyway (light, shade, rust), and the sheet lies between a rail above, a rail below and two posts that stand further out,
so nobody sees its outline. Only sheets whose picture was laid on straight (place in the picture = straight line of x and z, to 1.5 mm) and that are longer than `long` metres; door leaves keep their relief.
  python tools/bake/ribs.py assets/models/kit_liman.glb [out=other.glb] [models=container_40,container_20] [long=3] [deep=0.06]"""
import sys, os
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lighter import metres, raw, read, write


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); path = next(a for a in sys.argv[1:] if '=' not in a); only = [v for v in o.get('models', '').split(',') if v]; long, deep = float(o.get('long', 3)), float(o.get('deep', .06)); J, D = read(path); new = {}
    for i in J['scenes'][0]['nodes']:
        d = J['nodes'][i]
        if 'mesh' not in d or (only and d['name'] not in only): continue
        for p in J['meshes'][d['mesh']]['primitives']:
            V, I, uv = metres(J, D, d, p), raw(J, D, p['indices']).reshape(-1, 3).astype(np.int64), raw(J, D, p['attributes']['TEXCOORD_0']).astype(float) / 65535; T = V[I]; tall = np.nonzero(np.ptp(T[:, :, 2], axis=1) > 1.2)[0]; Q = I[tall]
            if not len(Q): continue
            _, c = connected_components(coo_matrix((np.ones(len(Q) * 2), (np.r_[Q[:, 0], Q[:, 1]], np.r_[Q[:, 1], Q[:, 2]])), (len(V), len(V))), False); c = c[Q[:, 0]]; keep = np.ones(len(I), bool); more = []
            for k in np.unique(c):
                t = Q[c == k]; a = np.unique(t); P = V[a]; e = np.ptp(P, axis=0); ax = 0 if e[0] > e[1] else 1
                if len(t) < 24 or e[ax] < long or e[1 - ax] > deep: continue
                M = np.c_[P[:, ax], P[:, 2], np.ones(len(a))]; F = np.linalg.lstsq(M, uv[a], rcond=None)[0]; err = np.abs(M @ F - uv[a]).max() / np.abs(F[:2]).max()
                if err > .0015: continue
                n = np.cross(V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]]).sum(0); s = np.sign(n[1 - ax]); out = (P[:, 1 - ax] * s).max(); lo, hi = P.min(0), P.max(0); q = []
                for x, z in ((lo[ax], lo[2]), (hi[ax], lo[2]), (hi[ax], hi[2]), (lo[ax], hi[2])):       # its corners are points of the outer flats: they are there already
                    w = np.hypot(P[:, ax] - x, P[:, 2] - z) + 9 * (out - P[:, 1 - ax] * s); j = w.argmin(); assert w[j] < .004, (d['name'], w[j]); q.append(a[j])
                f = np.array([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]); m = np.cross(V[q[1]] - V[q[0]], V[q[2]] - V[q[0]])
                if m @ n < 0: f = f[:, ::-1]
                keep[tall[c == k]] = False; more.append(f); print(f"  {d['name']}: sheet of {e[ax]:.2f} × {e[2]:.2f} m, {len(t)} → 2 triangles, picture off by {err * 1000:.1f} mm")
            if more: new[id(p)] = np.concatenate([I[keep], *more]); print(f"{d['name']}: {len(I)} → {len(new[id(p)])} triangles")
    write(J, D, new, o.get('out', path))


if __name__ == '__main__': main()
