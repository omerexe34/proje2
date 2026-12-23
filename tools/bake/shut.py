"""No holes: the game draws no back of a face, so wherever a camera looks at a face from behind, one sees through the model. tools/bake/seen.json says from where every model is really seen;
the baker (bake.bake) gives exactly those faces a back, 2 mm behind them, and nothing else: the front keeps its shape, its light and its picture. Not for the inside of tunnels (there the
camera is meant to look through the rock), and never between a camera and the rider. m.lids: triangles that a kit adds only after baking (a gable, dark sheets behind windows). BAKE_SHUT=0: without."""
import os

import numpy as np

from through import PX

HANGS = {'hang', 'hanging', 'cross', 'gate', 'far', 'tunnel', 'boat', None}               # what one may look at from below. Everything else stands on the ground, and that hides its underside;
RIDDEN = {'roof', 'bridge', 'ramp', 'ride', 'wallride', 'wall', 'quay'}                    # only the foot of what one rides on, if it reaches far down
SIDE = 240                                                                       # rays across the picture of a model
RIDER = np.array([(x, y, z) for x in (7.5, 9.5) for y in (-.6, 0, .6) for z in (-4.4, -3.4, -2.4, -1.4)], float)          # where he is, seen from the camera that follows him


def _scene(T):
    import embreex.mesh_construction as mc, embreex.rtcore_scene as rs
    sc = rs.EmbreeScene(); mc.TriangleMesh(sc, T.reshape(-1, 3).astype(np.float32), np.arange(len(T) * 3).reshape(-1, 3)); return sc


def _rays(e, lo, hi):
    """Directions from the place e over the whole box, and how many points of the screen one of them stands for. From inside of the box: all around."""
    if ((e > lo - .05) & (e < hi + .05)).all():
        n = SIDE * SIDE; i = np.arange(n) + .5; z = 1 - 2 * i / n; a = i * np.pi * (1 + 5 ** .5); r = np.sqrt(1 - z * z); return np.column_stack([r * np.cos(a), r * np.sin(a), z]), 4 * np.pi / n * PX ** 2, True
    f = (lo + hi) / 2 - e; f /= np.linalg.norm(f); r = np.cross(f, (0, 0, 1.0)); r = np.array((1.0, 0, 0)) if np.linalg.norm(r) < 1e-6 else r / np.linalg.norm(r); u = np.cross(r, f); q = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) - e; z = q @ f; k = z > .2
    if not k.any(): return None, 0, False
    x, y = (q @ r)[k] / z[k], (q @ u)[k] / z[k]; x0, x1, y0, y1 = (max(x.min(), -1.2), min(x.max(), 1.2), max(y.min(), -1.2), min(y.max(), 1.2)) if k.all() else (-1.2, 1.2, -1.2, 1.2)
    if x1 <= x0 or y1 <= y0: return None, 0, False
    s = (np.arange(SIDE) + .5) / SIDE; gx, gy = np.meshgrid(x0 + s * (x1 - x0), y0 + s * (y1 - y0)); d = f + gx.reshape(-1, 1) * r + gy.reshape(-1, 1) * u; return d / np.linalg.norm(d, axis=1, keepdims=True), (x1 - x0) * (y1 - y0) / SIDE ** 2 * PX ** 2, False


def behind(m, real, parts=None, least=4.0, hole=12.0):
    """The triangles whose back shows from a real place of the camera: whole polygons with at least `least` points of the screen, where the hole they belong to has at least `hole`.
    Second: how much detail the back of every polygon needs (1 = as much as the front), after the shortest distance from which it is seen and how much of it shows."""
    fine = np.full(int(m.poly.max()) + 1, .3); kinds = getattr(m, 'kinds', None) or [m.extras.get('kind')]
    names = getattr(m, 'names', None); part = m.part if names else np.zeros(len(m.tri), int); cut = np.array([bool(x.cut) for x in m.mats])[m.mat]; pick = np.zeros(len(m.tri), bool)
    for i, n in enumerate(names or [m.name]):
        ids = np.nonzero((part == i) & ~cut)[0]
        if n not in real or not len(ids) or kinds[i] == 'gate': continue          # (the camera flies through a gate; the game lets it fade then)
        T = m.V[m.tri[ids]] - (0 if parts is None else np.asarray(parts[ids[0]], float)); fn = m.fn[ids]; lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0); N = len(T); ground = [[(lo[0] - .1, lo[1] - .1, z), (hi[0] + .1, lo[1] - .1, z), (hi[0] + .1, hi[1] + .1, z), (lo[0] - .1, hi[1] + .1, z)] if z != -.02 else [(lo[0], lo[1], z), (hi[0], lo[1], z), (hi[0], hi[1], z), (lo[0], hi[1], z)] for z in (() if kinds[i] in HANGS or kinds[i] in RIDDEN and lo[2] > -1.5 else (lo[2] - .004, lo[2] + .05) if kinds[i] in RIDDEN else (lo[2] - .004, lo[2] + .05, -.02) if lo[2] < -.1 else (lo[2] - .002,))]; lids = np.asarray(getattr(m, 'lids', ()), float).reshape(-1, 3, 3); sc = _scene(np.concatenate([T, lids, *[[np.array(q)[[0, 1, 2]], np.array(q)[[0, 2, 3]]] for q in ground]])); P, own = np.unique(m.poly[ids], return_inverse=True); most = np.zeros(len(P)); dist = np.full(len(P), 1e9); poly = np.bincount(own, m.area[ids]); free = np.zeros(len(P), bool); E = np.asarray(real[n], float)
        for e in E:
            d, one, inside = _rays(e, lo, hi)
            if d is None: continue
            t = sc.run(np.broadcast_to(e, d.shape).astype(np.float32).copy(), d.astype(np.float32), output=1); f_ = t['tfar']; t = t['primID']; hit = (t >= 0) & (t < N); t = np.where(hit, t, 0); back = hit & ((fn[t] * d).sum(1) > 0)
            if not back.any() or inside and back.sum() > .5 * hit.sum() or back.sum() * one < hole: continue          # (in the middle of a body: the camera looks through it on purpose)
            most = np.maximum(most, np.bincount(own[t[back]], minlength=len(P)) * one); np.minimum.at(dist, own[t[back]], f_[back])
        # nothing new between a camera and the rider: the street runs along x, either way
        o = np.repeat(np.concatenate([E, E]), len(RIDER), 0); d = np.concatenate([np.tile(RIDER * (s, 1, 1), (len(E), 1)) for s in (1, -1)]); L = np.linalg.norm(d, axis=1); q = o + d; k = ~((kinds[i] in RIDDEN) & (q > lo).all(1) & (q[:, :2] < hi[:2]).all(1) & (q[:, 2] < -.3)); o, d, L = o[k], d[k] / L[k][:, None], L[k]          # (nobody rides inside of a bridge or under a roof)
        for _ in range(8):
            r = sc.run(o.astype(np.float32), d.astype(np.float32), output=1); t = r['primID']; k = (t >= 0) & (t < N) & (r['tfar'] < L); k[k] = (fn[t[k]] * d[k]).sum(1) > 0          # (behind a front nothing matters any more)
            if not k.any(): break
            o, d, L, t, f = o[k], d[k], L[k], t[k], r['tfar'][k]; free[own[t]] = True; o = o + d * (f[:, None] + .003); L = L - f - .003
        w = (most >= least) & ~free; pick[ids] = w[own]; share = most / np.maximum(poly * (PX / np.minimum(dist, 1e6)) ** 2, 1e-6); fine[P] = np.clip(14 / dist, .3, 1) * np.clip(2 * np.sqrt(share), .35, 1)
    return pick, fine


def twins(m, k, t=.002):
    """The triangles k of the mesh once more, turned round, t metres behind (along the mean normal of their corners, so that neighbours stay joined). → mesh of its own"""
    from shape import Mesh
    q = object.__new__(Mesh); q.__dict__.update({a: v for a, v in m.__dict__.items() if a != 'lights'}); tri, w = m.tri[k], m.w[k]; u, i = np.unique(w, return_inverse=True); i = i.reshape(-1, 3); N = np.zeros((len(u), 3)); [np.add.at(N, i[:, c], m.fn[k] * m.area[k][:, None]) for c in range(3)]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    q.V = (m.V[tri] - N[i] * t)[:, [0, 2, 1]].reshape(-1, 3); q.tri = np.arange(len(tri) * 3).reshape(-1, 3); q.w = i[:, [0, 2, 1]]; q.uv = m.uv[k][:, [0, 2, 1]]; q.cn = -m.cn[k][:, [0, 2, 1]]; q.fn = -m.fn[k]; q.poly = np.unique(m.poly[k], return_inverse=True)[1]
    for a in ('mat', 'rnd', 'smooth', 'area', 'part', 'off'):
        if hasattr(m, a): setattr(q, a, getattr(m, a)[k])
    q.anim = None if m.anim is None else m.anim[tri][:, [0, 2, 1]].reshape(-1, 3); return q


def shut(m, real, parts=None):
    """→ the mesh with the backs that are missing, the number of the first polygon of these backs (None: nothing was open), the detail each of them needs, and the backs of all other faces, which only darken the inside of houses."""
    if os.environ.get('BAKE_SHUT') == '0' or not hasattr(m, 'w'): return m, None, None, None
    k, fine = behind(m, real, parts)
    if not k.any(): return m, None, None, None
    q = twins(m, k); o = object.__new__(type(m)); o.__dict__.update(m.__dict__); n, first, wo = len(m.V), int(m.poly.max()) + 1, int(m.w.max()) + 1; o.V = np.concatenate([m.V, q.V]); add = dict(tri=q.tri + n, poly=q.poly + first, w=q.w + wo)
    for a in ('tri', 'uv', 'poly', 'mat', 'rnd', 'smooth', 'area', 'fn', 'cn', 'w', 'part', 'off'):
        if hasattr(m, a): setattr(o, a, np.concatenate([getattr(m, a), add.get(a, getattr(q, a))]))
    if m.anim is not None: o.anim = np.concatenate([m.anim, q.anim])
    area = np.bincount(m.mat[k], m.area[k], len(m.mats)); top = [f'{m.mats[i].name} {area[i]:.1f}' for i in np.argsort(-area)[:6] if area[i] > .05]
    print(f'  {m.name}: {int(k.sum())} triangles of {len(k)} get a back, {m.area[k].sum():.1f} m² ({", ".join(top)})', flush=True); cut = np.array([bool(x.cut) for x in m.mats])[m.mat]; return o, first, fine[np.unique(m.poly[k])], twins(m, ~k & ~cut)
