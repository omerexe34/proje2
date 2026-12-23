"""Where do the pixels of a baked picture belong? For every face of a model: how large does the game's camera really show it (pixels of the screen per metre)?
The places of the camera come from seen.json (tools/seen.mjs); on an upright phone it looks along the street and sees only about 20 degrees to each side of that.
Used by kit_mardin.py as the detail weight of the texture layout: what is passed at arm's length gets sharp stones, walls nobody ever looks at get next to nothing.

    k = need(mesh)                 → per triangle, 1 = 100 pixels per metre wanted
"""
import json, math, os
import numpy as np
from atlas import EPS, Scene

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
F = 2300.0                                                             # pixels of the screen per metre at a distance of one metre (upright phone, 1080 x 2400)
SIDE = math.cos(math.radians(22.0))                                    # half angle of the picture to the side, with the swing of the camera in curves
WIDE = 0.42                                                            # phone held across, menu, slow motion: the same places without that limit count this much
NEAR, FAR = 2.4, 60.0
SAME = {'jar_tall': 'clay_jars', 'jar_jug': 'clay_jars', 'jar_wide': 'clay_jars', 'jar_lying': 'clay_jars', 'jar_pair': 'clay_jars'}      # newer than seen.json: they stand where those stand (on the road as well)
_eyes = None


def eyes_of(name):
    global _eyes
    if _eyes is None: _eyes = json.load(open(os.path.join(ROOT, 'tools', 'bake', 'seen.json')))['models']
    return np.array(_eyes.get(SAME.get(name, name), []), np.float32).reshape(-1, 3)


def points(T, area, step=0.35, most=7):
    """Points spread over triangles → points, number of their triangle."""
    n = np.clip(np.ceil(np.sqrt(area) / step).astype(int), 1, most); P, own = [], []
    for k in np.unique(n):
        j = np.nonzero(n == k)[0]
        for a, b in [((i + 1 / 3) / k, (q + 1 / 3) / k) for i in range(k) for q in range(k - i)] + [((i + 2 / 3) / k, (q + 2 / 3) / k) for i in range(k) for q in range(k - i - 1)]: P.append(T[j, 0] * (1 - a - b) + T[j, 1] * a + T[j, 2] * b); own.append(j)
    return np.concatenate(P), np.concatenate(own)


def need(d, F=F):
    """Pixels of the screen per metre / 100 for every triangle of a mesh (or of several that lie side by side in one picture: d.names, d.part, d.off). Faces of one flat piece share the largest value."""
    names = getattr(d, 'names', None) or [d.name]; part = d.part if len(names) > 1 or getattr(d, 'names', None) else np.zeros(len(d.tri), int); T = d.V[d.tri].astype(np.float32); sc = Scene(d.V, d.tri, np.zeros((len(d.tri), 3))); out = np.zeros(len(d.tri), np.float32)
    for i, n in enumerate(names):
        ids = np.nonzero(part == i)[0]
        if not len(ids): continue
        E = eyes_of(n); off = np.asarray(d.off[ids[0]], np.float32) if getattr(d, 'off', None) is not None else np.zeros(3, np.float32); P, own = points(T[ids], d.area[ids]); own = ids[own]; nn = d.fn[own].astype(np.float32); P = P + nn * EPS * 2; best = np.zeros(len(P), np.float32); kind = d.extras.get('kind') if len(names) == 1 else None
        if not len(E): out[ids] = 0.7; continue
        top = float(T[ids][:, :, 2].max()); one_way = kind in ('roof', 'bridge', 'ramp')
        for e in E:
            v = e + off - P; L = np.linalg.norm(v, axis=1); u = v / np.maximum(L, 1e-3)[:, None]; cs = (u * nn).sum(1); f = np.nonzero((cs > 0.03) & (L < FAR))[0]
            if not len(f): continue
            free = sc.hit(P[f], u[f])[1] > np.minimum(L[f], 24.0) - 0.05; f = f[free]
            if not len(f): continue
            flat = np.maximum(np.hypot(u[f, 0], u[f, 1]), 1e-3); ahead = -u[f, 0] / flat; both = not one_way and (kind not in ('house', 'large', 'shops') or e[2] > top + 1.5); inside = (np.abs(ahead) if both else ahead) > SIDE; g = F / np.maximum(L[f], NEAR) * np.sqrt(np.clip(cs[f], 0.05, 1)) * np.where(inside, 1.0, WIDE); best[f] = np.maximum(best[f], g)
        np.maximum.at(out, own, best / 100.0)
    big = np.zeros(int(d.poly.max()) + 1, np.float32); np.maximum.at(big, d.poly, out); return big[d.poly]
