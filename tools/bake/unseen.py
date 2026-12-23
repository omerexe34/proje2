"""Takes the triangles out of finished models that no camera of the ride can see: backs of bars that lie on a door, inner sides of wheels, beams under a deck. Points, pictures and everything visible stay as they are.
  python tools/bake/unseen.py assets/models/kit_liman.glb [out=other.glb] models=container_40,flatbed_truck [from=around] [as=flatbed_low] [px=0.7] [pins=0.03,0.04,0.13] [dry=1]
from: around = from all sides, 2.5 to 30 m away, 0.5 to 11 m above the foot of the model (for boxes that are stacked: from 6 m below as well, `around=-6`); low = things on the lower yard, which the rider passes above
and to the left (their back, looking ahead and in the mirror). A triangle stays when a ray from any of those eyes reaches it where it is at least `px` points large.  as: the result is added as another model with the same picture.
pins: loose pieces up to that size (smallest, middle, longest side) go as well.
twice=1: instead of all that, takes out faces that lie wholly on other faces of the same plane (posts of a container were there twice): the graphics chip cannot tell which one is in front, the strip flickers (job flicker)."""
import copy, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lighter import PX, bars, metres, raw, read, write


def eyes(kind, lo, hi, down):
    c, out = (lo + hi) / 2, []; hx, hy = (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2
    if kind == 'low':      # the road lies 4.4 m higher, 3.6 m and more beside it (three.js z = -y); ahead of the camera and behind it
        return np.array([(x, y, z) for x in np.r_[np.arange(lo[0] - 34, lo[0] - 1, 3.0), np.arange(c[0], hi[0] + 24, 4.0)] for y in (3.9, 5.2, 6.8) for z in (6.4, 7.6, 9.4, 12.0)])
    for a in np.radians(np.arange(0, 360, 12.0)):
        for d in (2.5, 6, 13, 30):
            for z in (*(down if down else ()), .5, 1.6, 3.2, 5.5, 8, 11): out.append((c[0] + math_edge(a, hx, hy, d)[0], c[1] + math_edge(a, hx, hy, d)[1], lo[2] + z))
    return np.array(out)


def math_edge(a, hx, hy, d):
    x, y = np.cos(a), np.sin(a); k = min(hx / max(abs(x), 1e-6), hy / max(abs(y), 1e-6)); return x * (k + d), y * (k + d)


def seen(P, T, E, px, per=.02):
    import embreex.mesh_construction as mc, embreex.rtcore_scene as rs
    Q = P[T]; n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]); A = np.linalg.norm(n, axis=1) / 2; n /= 2 * A[:, None] + 1e-15; sc = rs.EmbreeScene(); mc.TriangleMesh(sc, Q.astype(np.float32)); r = np.random.default_rng(4); L = np.max([np.linalg.norm(Q[:, i] - Q[:, (i + 1) % 3], axis=1) for i in range(3)], 0)
    k = np.clip(np.ceil(np.maximum(A / per, L / .25)), 1, 30).astype(int) + 4; t = np.repeat(np.arange(len(T)), k); u = r.random((len(t), 2)); f = u.sum(1) > 1; u[f] = 1 - u[f]; first = np.r_[0, np.cumsum(k)[:-1]]
    for j, w in enumerate(((.92, .04), (.04, .92), (.04, .04), (1 / 3, 1 / 3))): u[first + j] = w
    S = Q[t, 0] * (1 - u.sum(1))[:, None] + Q[t, 1] * u[:, :1] + Q[t, 2] * u[:, 1:] + n[t] * .002; ok = np.zeros(len(T), bool)
    for e in E:
        d = S - e; l = np.linalg.norm(d, axis=1); face = -(n[t] * d).sum(1) / l; big = np.sqrt(np.maximum(A[t] * face, 0)) * PX / l; q = np.nonzero((face > .02) & (big > px) & ~ok[t])[0]
        if len(q): h = sc.run(S[q].astype(np.float32), (-d[q] / l[q, None]).astype(np.float32), output=1); ok[t[q[(h['primID'] < 0) | (h['tfar'] > l[q])]]] = True
    return ok


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); path = next(a for a in sys.argv[1:] if '=' not in a); only = o['models'].split(','); J, D = read(path); new = {}; name = o.get('as'); down = [float(v) for v in o['around'].split(',')] if o.get('around') else None
    for i in list(J['scenes'][0]['nodes']):
        d = J['nodes'][i]
        if 'mesh' not in d or d['name'] not in only: continue
        M = J['meshes'][d['mesh']]; V = [metres(J, D, d, p) for p in M['primitives']]; I = [raw(J, D, p['indices']).reshape(-1, 3).astype(np.int64) for p in M['primitives']]; off = np.r_[0, np.cumsum([len(v) for v in V])]; P = np.concatenate(V); T = np.concatenate([q + w for q, w in zip(I, off)])
        ok = single(P, T) if o.get('twice') else seen(P, T, eyes(o.get('from', 'around'), P.min(0), P.max(0), down), float(o.get('px', .7)))
        if o.get('pins'): ok &= ~tiny(P, T, [float(v) for v in o['pins'].split(',')])
        print(f"{d['name']}{' → ' + name if name else ''}: {len(T)} → {ok.sum()} triangles")
        if o.get('dry'): continue
        if name: d = copy.deepcopy(d); d['name'] = name; M = copy.deepcopy(M); J['meshes'].append(M); d['mesh'] = len(J['meshes']) - 1; J['nodes'].append(d); J['scenes'][0]['nodes'].append(len(J['nodes']) - 1); own(J, M)
        w = 0
        for p, v, q in zip(M['primitives'], V, I):
            t = q[ok[w:w + len(q)]]; w += len(q)
            if len(M['primitives']) == 1: m = bars(v, t); t = np.concatenate([t[~m], t[m]]); d.setdefault('extras', {})['bars'] = int(m.sum())
            new[id(p)] = t
    if not o.get('dry'): write(J, D, new, o.get('out', path))


def single(P, T, near=.0004, slack=.001):
    """False for faces that are covered altogether by other faces of the same plane which look the same way; the larger ones stay."""
    Q = P[T]; n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]); A = np.linalg.norm(n, axis=1) / 2; N = n / (2 * A[:, None] + 1e-15); D = (N * Q[:, 0]).sum(1); ok = A > 1e-8; g = np.array([(i, j) for i in range(13) for j in range(13 - i)]) / 12
    for i in np.argsort(A):
        if not ok[i]: continue
        x = Q[i, 0] + g[:, :1] * (Q[i, 1] - Q[i, 0]) + g[:, 1:] * (Q[i, 2] - Q[i, 0]); j = np.nonzero(ok & (np.abs(N @ x[len(x) // 2] - D) < near * 4) & (N @ N[i] > .9995))[0]; j = j[j != i]
        if not len(j): continue
        inside = np.abs(x @ N[j].T - D[j]) < near
        for k in range(3): e = Q[j, (k + 1) % 3] - Q[j, k]; w = np.cross(N[j], e / (np.linalg.norm(e, axis=1)[:, None] + 1e-12)); inside &= x @ w.T - (w * Q[j, k]).sum(1) > -slack
        ok[i] = not inside.any(1).all()
    return ok | (A <= 1e-8)


def tiny(P, T, most):
    """Loose pieces not larger than most = [smallest, middle, longest side] in metres: hinge pins and the like, whose shadow is in the picture."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, s = np.unique(np.round(P * 2000).astype(np.int64), axis=0, return_inverse=True); t = s.ravel()[T]; n = t.max() + 1; c = connected_components(coo_matrix((np.ones(len(t) * 2), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), (n, n)), False)[1][t[:, 0]]; lo = np.full((c.max() + 1, 3), 1e9); hi = -lo
    for i in range(3): np.minimum.at(lo, c, P[T[:, i]]); np.maximum.at(hi, c, P[T[:, i]])
    return (np.sort(hi - lo, 1) <= np.array(most)).all(1)[c]


def own(J, M):
    """A copy with accessors of its own: write() leaves shared ones alone."""
    for p in M['primitives']:
        J['accessors'].append(dict(J['accessors'][p['indices']])); p['indices'] = len(J['accessors']) - 1
        for k, a in list(p['attributes'].items()): J['accessors'].append(dict(J['accessors'][a])); p['attributes'][k] = len(J['accessors']) - 1


if __name__ == '__main__': main()
