"""Spectators, tool: photographs of the FINE surfaces of people (before they get light), with their colours, relief and the light of a map. For judging faces, hair and cloth
in seconds, without layout, reduction and baking.

    photo([Person(CAST['a']).parts, …], 'tmp/x.jpg', views=[dict(eye=(-2, -3, 1.6), at=(0, 0, 1), fov=36)], look='uludag')      # builder axes: the person looks towards −y"""
import math
import numpy as np
from bake import View, tone, step01
from look import Look
from trace import Scene, light


def vn(V, T): from rider_a_sdf import vnormals; return vnormals(V, T)


def _paint(p, b, tt, X, N, px=None):
    at = (lambda a: np.einsum('ij,ij...->i...', b, a[tt])); Q = at(p.Q) if not isinstance(p.Q, dict) else {n: at(a) for n, a in p.Q.items()}; r = p.colour(Q, X, N); return r


def photo(people, path, views, look='uludag', size=(420, 720), aa=2, n_sun=6, n_sky=20, turned=False, quality=92, ground=True):
    """One row of pictures: every person (a list of Parts) from every view."""
    from PIL import Image
    lk = look if isinstance(look, Look) else Look(look); ims = []; w, h = size; tu = np.array([-1, -1, 1.0]) if turned else np.ones(3)
    for parts in people:
        V, T, own, A, N, S, o = [], [], [], [], [], [], 0
        for i, p in enumerate(parts):
            n = vn(p.V, p.T); V.append(p.V); T.append(p.T + o); own.append(np.full(len(p.T), i)); N.append(n); o += len(p.V); S.append(np.full(len(p.T), p.soft, np.float32))
            A.append(p.colour(p.Q[p.T].mean(1) if not isinstance(p.Q, dict) else {q: a[p.T].mean(1) for q, a in p.Q.items()}, p.V[p.T].mean(1), n[p.T].mean(1))[0])
        base = np.cumsum([0] + [len(p.V) for p in parts]); V = np.concatenate(V) * tu; T = np.concatenate(T); own = np.concatenate(own); N = np.concatenate(N) * tu; A = np.concatenate(A); S = np.concatenate(S); g = np.array([(-30, -30, -.004), (30, -30, -.004), (30, 30, -.004), (-30, 30, -.004)], float); gt = np.array([(0, 1, 2), (0, 2, 3)])
        sc = Scene(np.concatenate([V, g]), np.concatenate([T, gt + len(V)]), np.concatenate([A, np.tile(lk.street, (2, 1))]).astype(np.float32), np.concatenate([S, np.zeros(2, np.float32)])); sc.relief = False
        for v in views:
            e = np.array(v['eye'], float); a = np.array(v.get('at', (0, 0, 1.0)), float); vw = View(e, a, v.get('fov', 36), size); yy, xx = np.mgrid[0:h, 0:w]; acc = np.zeros((h * w, 3)); lam = lk.lamps; lk.lamps = None
            for k in range(aa * aa):
                d = vw.rays(xx.ravel() + ((k % aa) + .5) / aa, yy.ravel() + ((k // aa) + .5) / aa).astype(np.float32); org = np.broadcast_to(np.asarray(e, np.float32), d.shape).copy(); q = sc.sc.run(org, d, output=1); t = q['primID']; hit = np.nonzero((t >= 0) & (t < len(T)))[0]; im = np.tile(np.array((.42, .50, .56)), (h * w, 1)); gr = np.nonzero(t >= len(T))[0]
                tt = t[hit]; u, z = q['u'][hit], q['v'][hit]; b = np.stack([1 - u - z, u, z], 1); X = org[hit] + d[hit] * q['tfar'][hit][:, None]; n = np.einsum('ij,ijk->ik', b, N[T[tt]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; G = sc.N[tt]; back = (G * d[hit]).sum(1) > 0; c = np.zeros((len(hit), 3)); hh = np.zeros(len(hit)); ro = np.zeros(len(hit)); em = np.zeros(len(hit))
                for i, p in enumerate(parts):
                    j = np.nonzero(own[tt] == i)[0]
                    if len(j): r = _paint(p, b[j], p.T[tt[j] - np.searchsorted(own, i)], X[j] * tu, n[j] * tu); c[j], hh[j], ro[j] = r[0], r[1], r[2]; em[j] = np.maximum(r[3], 0) if len(r) > 3 else 0
                # relief from the height at the neighbouring picture points
                H_ = np.full(h * w, np.nan); H_[hit] = hh; O_ = np.full(h * w, -1); O_[hit] = own[tt]; P_ = np.zeros((h * w, 3)); P_[hit] = X; gx = np.zeros((len(hit), 3))
                for off in (1, w):
                    f = np.minimum(hit + off, h * w - 1); ok = (O_[f] == O_[hit]); e1 = P_[f] - X; dh = np.where(ok, np.nan_to_num(H_[f] - hh), 0); l2 = (e1 * e1).sum(1) + 1e-12; ok &= l2 < .02 ** 2; gx += (np.clip(dh / l2 * ok, -600, 600))[:, None] * e1
                n2 = n - (gx - n * (gx * n).sum(1)[:, None]); n2 /= np.linalg.norm(n2, axis=1, keepdims=True) + 1e-9
                sun, amb, ao, bk = light(sc, lk, (X + G * .0008).astype(np.float32), n.astype(np.float32), G.astype(np.float32), n_sun, n_sky, np.full(len(X), .002, np.float32), .30); L = lk.dir; cs = np.clip(n2 @ L, 0, None) * step01(n @ L, -.02, .10); rgb = c * (lk.sun / math.pi * (cs * sun)[:, None] + amb * np.clip(1 + .5 * (n2[:, 2] - n[:, 2]), .5, 1.4)[:, None])
                skin = np.array([p.name in ('head', 'hand', 'leg') for p in parts])[own[tt]]; wrap = np.clip(n2 @ L + .25, 0, 1) - np.clip(n2 @ L, 0, 1); rgb += (skin * wrap)[:, None] * c * np.array((1.0, .45, .32)) * lk.sun / math.pi * .16 * sun[:, None]
                hv = L - d[hit]; hv /= np.linalg.norm(hv, axis=1, keepdims=True); sp = np.clip((n2 * hv).sum(1), 0, 1) ** (2 / np.maximum(ro, .1) ** 4 - 2 + 1) / np.maximum(ro, .1) ** 2 * .02; rgb += sp[:, None] * lk.sun / math.pi * (sun * (cs > 0))[:, None]; rgb += c * em[:, None]
                if back.sum() > 20: ob = own[tt[back]]; print('  seen from behind (nothing would be drawn there):', ', '.join(f'{parts[i].name} {k}' for i, k in zip(*np.unique(ob, return_counts=True))))
                rgb[back] = (.5, 0, .4); im[hit] = tone(rgb, lk.exposure)
                if len(gr) and ground: X = org[gr] + d[gr] * q['tfar'][gr][:, None]; up = np.tile(np.array([[0, 0, 1.0]], np.float32), (len(gr), 1)); s_, a_, *_ = light(sc, lk, X.astype(np.float32), up, up, 4, 8, np.full(len(gr), .01, np.float32), .3); im[gr] = tone(np.array((.30, .33, .24)) * (lk.sun / math.pi * (s_ * lk.dir[2])[:, None] + a_), lk.exposure)
                acc += im
            lk.lamps = lam; ims.append((acc / aa / aa).clip(0, 1).reshape(h, w, 3))
    Image.fromarray((np.concatenate(ims, 1) * 255 + .5).astype(np.uint8)).save(path, quality=quality); print('photo', path, flush=True)


if __name__ == '__main__':
    # python tools/bake/kit_crowd_photo.py tmp/made/people a,b,crowd_c      → one picture each: the whole person and the face
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'blender'))
    from kit_crowd_cast import CAST, GROUPS
    from kit_crowd_people import Spectator
    for c in sys.argv[2].split(','):
        who = GROUPS.get(c) or ((c, 0, 0, 0),); P = [Spectator(CAST[n], seed=5 if c in GROUPS else 3, at=(x, y, *z), yaw=a) for n, x, y, a, *z in who]; parts = [q for p in P for q in p.parts]; w = P[-1].world(P[-1].R.fig.J1['head'][None])[0]; h = max(p.fig.r.height + p.at_[2] for p in P); g = len(P) > 1
        photo([parts], f'{sys.argv[1]}_{c}.jpg', [dict(eye=(-2.4, -6.6 if g else -4.8, 2.0), at=(0, 0, h * .56), fov=33 if g else 30), dict(eye=(w[0] - (2.2 if g else .95), w[1] - (3.6 if g else 1.35), w[2] + .22), at=(w[0] if not g else 0, w[1], w[2] + (.02 if not g else -.12)), fov=30 if g else 21)], size=(420 if g else 260, 460), aa=1, n_sun=4, n_sky=8); print(c, len(parts), 'parts', sum(len(q.T) for q in parts), 'fine triangles', flush=True)
