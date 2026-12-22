"""Spectators, tool: quick pictures of raw meshes (clay light) while modelling."""
import numpy as np
from trace import Scene, cosine
from bake import View


def clay(parts, path, views=((3.2, 1.6, 1.5),), at=(0, 0, 1.0), fov=36, size=(420, 720), aa=2, smooth=True):
    """parts: [(V, T, colour)] in body axes (X forward). views: eye positions."""
    from PIL import Image
    from rider_a_sdf import vnormals
    Vs, Ts, Cs, Ns, o = [], [], [], [], 0
    for V, T, c in parts: Vs.append(V); Ts.append(T + o); o += len(V); Cs.append(np.broadcast_to(np.asarray(c, float), (len(V), 3)) if np.ndim(c) < 2 else c); Ns.append(vnormals(V, T))
    V, T, C, N = (np.concatenate(a) for a in (Vs, Ts, Cs, Ns)); sc = Scene(V, T, np.zeros((len(T), 3))); L = np.array((.55, .5, .75)); L /= np.linalg.norm(L); ims = []; w, h = size; r = np.random.default_rng(1)
    for e in views:
        v = View(e, at, fov, size); yy, xx = np.mgrid[0:h, 0:w]; im = np.zeros((h * w, 3))
        for k in range(aa * aa):
            d = v.rays(xx.ravel() + ((k % aa) + .5) / aa, yy.ravel() + ((k // aa) + .5) / aa); org = np.broadcast_to(np.asarray(e, np.float32), d.shape).copy(); q = sc.sc.run(org, d, output=1); hit = np.nonzero(q['primID'] >= 0)[0]; t = q['primID'][hit]; u, b = q['u'][hit][:, None], q['v'][hit][:, None]; P = org[hit] + d[hit] * q['tfar'][hit][:, None]; n = N[T[t, 0]] * (1 - u - b) + N[T[t, 1]] * u + N[T[t, 2]] * b if smooth else sc.N[t]; n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9); back = (sc.N[t] * d[hit]).sum(1) > 0; c = C[T[t, 0]] * (1 - u - b) + C[T[t, 1]] * u + C[T[t, 2]] * b; g = sc.N[t].astype(np.float32); O = (P + g * .002).astype(np.float32); sh = sc.shade(O, np.broadcast_to(L.astype(np.float32), O.shape)); ao = np.zeros(len(P))
            for j in range(4): dd = cosine(g, (r.random(len(P)) + j) / 4, r.random(len(P))); z, tf = sc.hit(O, dd); ao += np.where(z < 0, .5 + .5 * dd[:, 2], .12)
            c = c * (np.clip(n @ L, 0, 1) * sh * 1.7 + ao / 4 * 1.0 * (.75 + .25 * n[:, 2]))[:, None]; c[back] = (.6, 0, .5); z = np.full((h * w, 3), (.52, .58, .64)); z[hit] = c; im += z
        ims.append(np.clip(im / aa / aa, 0, 1).reshape(h, w, 3) ** (1 / 2.0))
    Image.fromarray((np.concatenate(ims, 1) * 255).astype(np.uint8)).save(path); print('picture', path, flush=True)
