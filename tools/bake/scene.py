"""Finished pictures of whole scenes built from kit models: far scenery of the maps (strips with a transparent sky), store pictures.
Same materials and light as bake.py, but every pixel is traced directly, so hundreds of houses cost no more than one.

    things = [Thing(mesh, x, y, z, rot=0, scale=1, tint=(…)), …]                         # mesh = B.mesh(); builder axes: x right, y into the picture, z up
    img = render(things, look, Strip(width=360, height=60, z0=-6, depth=95), size=(4096, 683))   # (h, w, 4) display colours, alpha 0 = sky
    save(img, 'assets/levels/balat/town.webp')
"""
import math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from look import ROOT, Look, lin, tone, untone  # noqa: E402,F401
from surf import Q  # noqa: E402
from trace import Scene, _light, fork, lamp_arrays  # noqa: E402


class Thing:
    def __init__(s, mesh, x=0., y=0., z=0., rot=0., scale=1., tint=None, sz=1.): s.mesh, s.at, s.rot, s.scale, s.tint, s.sz = mesh, (x, y, z), rot, scale, tint, sz
    def matrix(s): c, n = math.cos(s.rot) * s.scale, math.sin(s.rot) * s.scale; return np.array([[c, -n, 0], [n, c, 0], [0, 0, s.scale * s.sz]], np.float64)


class Strip:
    """A picture that stands `depth` metres behind the riding line and slides along with the game's camera: seen straight on in x (so it can
    be repeated), with perspective in height, slightly from the left. width × height in metres, z0 = lower edge above the street."""
    def __init__(s, width, height, z0=0., depth=95., eye=3.0, back=11.0, skew=.30, x0=0.): s.w, s.h, s.z0, s.d, s.eye, s.b, s.skew, s.x0 = width, height, z0, depth, eye, back, skew, x0
    def rays(s, u, v):
        X = s.x0 + u * s.w; Z = s.z0 + (1 - v) * s.h; D = s.d + s.b; o = np.column_stack([X - s.skew * D, np.full(len(u), -s.b), np.full(len(u), s.eye)]); d = np.column_stack([np.full(len(u), s.skew * D), np.full(len(u), D), Z - s.eye]); d /= np.linalg.norm(d, axis=1, keepdims=True); return o.astype(np.float32), d.astype(np.float32)


class Cam:
    """An ordinary camera. eye, at: builder axes; fov: vertical degrees."""
    def __init__(s, eye, at, fov=40, aspect=16 / 9): s.e = np.asarray(eye, float); f = np.asarray(at, float) - s.e; s.f = f / np.linalg.norm(f); r = np.cross(s.f, (0, 0, 1.)); s.r = r / np.linalg.norm(r); s.up = np.cross(s.r, s.f); s.k = math.tan(math.radians(fov) / 2); s.a = aspect
    def rays(s, u, v): d = s.f + ((u * 2 - 1) * s.k * s.a)[:, None] * s.r + ((1 - v * 2) * s.k)[:, None] * s.up; d /= np.linalg.norm(d, axis=1, keepdims=True); return np.broadcast_to(s.e.astype(np.float32), d.shape).copy(), d.astype(np.float32)


class World:
    """All things in one ray tracing scene."""
    def __init__(s, things, look):
        s.look = look; V, L, N, NG, UV, M, R, T, A, S, G, s.mats, lamps, n0 = [], [], [], [], [], [], [], [], [], [], [], [], [], {}
        for t in things:
            m = t.mesh; a = t.matrix(); it = np.linalg.inv(a).T; tri = m.V[m.tri]; V.append(tri @ a.T + np.array(t.at)); L.append(tri); q = m.cn @ it.T; N.append(q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)); q = m.fn @ it.T; NG.append(q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)); UV.append(m.uv)
            if id(m) not in n0: n0[id(m)] = len(s.mats); s.mats += list(m.mats)
            o = n0[id(m)]; M.append(m.mat + o); R.append(m.rnd); tint = np.ones(3) if t.tint is None else (lin(t.tint) if isinstance(t.tint, str) else np.asarray(t.tint, float)); T.append(np.tile(tint, (len(tri), 1))); av = np.array([x.avg for x in m.mats], np.float32)[m.mat]; tn = np.array([getattr(x, 'tinted', 0) for x in m.mats], np.float32)[m.mat]; A.append(av * (1 + (tint - 1) * tn[:, None])); S.append(np.array([x.soft for x in m.mats], np.float32)[m.mat]); g = np.zeros((len(tri), 3), np.float32)
            for i, x in enumerate(m.mats):
                w = getattr(x, 'glow', None)
                if w is not None: k = np.nonzero(m.mat == i)[0]; g[k] = w(m.rnd[k]) if callable(w) else w
            G.append(g); lamps += [(tuple(a @ np.array(l[0]) + t.at), tuple(a @ np.array(l[1]) + t.at), *l[2:]) for l in getattr(m, 'lights', ())]
        c = lambda a, t=np.float32: np.concatenate(a).astype(t); s.V, s.L, s.N, s.NG, s.UV, s.M, s.R, s.T = c(V), c(L), c(N), c(NG), c(UV), c(M, np.int32), c(R), c(T); s.sc = Scene(s.V.reshape(-1, 3), np.arange(len(s.V) * 3).reshape(-1, 3), c(A), c(S)); g = c(G)
        if g.any(): s.sc.emi = g
        if lamps: s.sc.lights = lamp_arrays(lamps)
        s.cut = np.array([bool(x.cut) for x in s.mats]); s.soft = np.array([x.soft for x in s.mats], np.float32); s.spec = np.array([x.spec for x in s.mats], np.float32)

    def colour(s, o, d, seed, n_sun, n_sky):
        """Radiance along rays → (n, 3), hit (n,), distance (n,)."""
        n = len(o); out = np.zeros((n, 3), np.float32); hit = np.zeros(n, bool); dist = np.full(n, 1e9, np.float32); live = np.arange(n); org = o.copy(); acc = np.zeros(n, np.float32)
        for _ in range(4):
            r = s.sc.sc.run(org, d[live], output=1); t = r['primID']; h = np.nonzero(t >= 0)[0]
            if not len(h): break
            t = t[h]; k = live[h]; u, v = r['u'][h], r['v'][h]; b = np.column_stack([1 - u - v, u, v]).astype(np.float32); L3 = lambda a: np.einsum('ij,ij...->i...', b, a[t]); far = r['tfar'][h]; acc[k] += far; P = org[h] + d[k] * far[:, None]; NG = s.NG[t].copy(); N = L3(s.N); flip = (NG * d[k]).sum(1) > 0; NG[flip] *= -1; N[flip] *= -1; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9; m = s.M[t]
            sun, amb, ao, _ = _light(s.sc, s.look, P, N, NG, n_sun, n_sky, seed, np.full(len(P), .02, np.float32), .8); col = np.zeros((len(h), 3), np.float32); a = np.ones(len(h), np.float32); em = np.zeros((len(h), 3), np.float32); pl, uv, rn, tn = L3(s.L), L3(s.UV), s.R[t], s.T[t]; ro = np.full(len(h), .8, np.float32)
            for i in np.unique(m):
                j = np.nonzero(m == i)[0]; q = s.mats[i].f(Q(pl[j], N[j], NG[j], uv[j], rn[j], ao[j], np.zeros(len(j), np.float32), np.full(len(j), 99, np.float32))); c = np.asarray(q['c'], np.float32); c = np.where(c > .55, .55 + (c - .55) * .55, np.maximum(c, .004)); p = np.broadcast_to(np.asarray(q.get('paint', 0), np.float32), (len(j),)); col[j] = c * (1 + (tn[j] - 1) * p[:, None])
                if q.get('a') is not None and s.cut[i]: a[j] = q['a']
                if q.get('emit') is not None: em[j] = q['emit']
                if q.get('rough') is not None: ro[j] = q['rough']
            LD = s.look.dir.astype(np.float32); cs = np.clip((N * LD).sum(1), 0, None); rgb = col * (s.look.sun / math.pi * (cs * sun)[:, None] + amb) + em
            sf = s.soft[m]
            if sf.any(): w = np.nonzero(sf > 0)[0]; rgb[w] += col[w] * s.look.sun / math.pi * (np.clip(-(NG[w] @ LD), 0, 1) * sf[w] * 1.1)[:, None]
            g = np.nonzero(ro < .5)[0]                                          # smooth things mirror the sky
            if len(g): e = d[k[g]]; rf = e - 2 * (e * N[g]).sum(1)[:, None] * N[g]; f0 = .08 * s.spec[m[g]]; fr = f0 + (1 - f0) * (1 - np.clip(-(e * N[g]).sum(1), 0, 1)) ** 5 * (1 - ro[g]); q, _t = s.sc.hit(P[g] + NG[g] * 2e-3, rf); rgb[g] += np.where((q < 0)[:, None], s.look.env(rf), s.sc.alb[np.maximum(q, 0)] * .35 * s.look.power) * fr[:, None]
            solid = a > .5; w = k[solid]; out[w] = rgb[solid]; hit[w] = True; dist[w] = acc[w]; z = np.nonzero(~solid)[0]
            if not len(z): break
            live = k[z]; org = P[z] + d[live] * 4e-3
        return out, hit, dist


def render(things, look, view, size=(1024, 576), aa=2, n_sun=3, n_sky=6, haze=None, gain=1.0, verbose=True):
    """haze: None or (colour '#rrggbb' or triple in display colours, distance in metres at which 63 % is haze, most (0..1)). Every pixel gets
    aa × aa rays with n_sun + n_sky light rays each. → (h, w, 4) display colours and alpha."""
    t0 = time.time(); W = things if isinstance(things, World) else World(things, look); w, h = size; hz = None if haze is None else (np.array([int(haze[0][i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32) if isinstance(haze[0], str) else np.asarray(haze[0], np.float32), *haze[1:])
    if verbose: print(f'{len(W.V)} triangles', flush=True)
    block = 32; cells = [(x, y) for y in range(0, h, block) for x in range(0, w, block)]; idx = np.concatenate([(np.arange(y, min(y + block, h))[:, None] * w + np.arange(x, min(x + block, w))[None]).ravel() for x, y in cells])

    def f(c, i):
        p = idx[c]; X, Y = p % w, p // w; r = np.random.default_rng(1000 + i); o = np.zeros((len(p), 4), np.float32)
        for k in range(aa * aa):
            a, b = W_rays(view, (X + ((k % aa) + r.random(len(p))) / aa) / w, (Y + ((k // aa) + r.random(len(p))) / aa) / h); q, hit, dist = W.colour(a, b, 77 * i + k, n_sun, n_sky); q = tone(np.minimum(q, 12) * gain, look.exposure)
            if hz: m = ((1 - np.exp(-dist / hz[1])) * hz[2])[:, None]; q = q * (1 - m) + hz[0] * m
            o[hit, :3] += q[hit]; o[hit, 3] += 1
        o[:, :3] /= np.maximum(o[:, 3:4], 1); o[:, 3] /= aa * aa; return (o,)
    o = fork(f, len(idx), 24000)[0]; img = np.zeros((h * w, 4), np.float32); img[idx] = o
    if verbose: print(f'picture {w} × {h}: {time.time() - t0:.0f} s', flush=True)
    return bleed(img.reshape(h, w, 4))


def W_rays(view, u, v): return view.rays(u, v)


def bleed(img):
    """Gives transparent pixels the colour of their neighbours, so that no dark edges appear when the picture is made smaller."""
    from scipy import ndimage as nd
    a = img[..., 3] > .02
    if a.all() or not a.any(): return img
    i = nd.distance_transform_edt(~a, return_distances=False, return_indices=True); img[..., :3] = img[i[0], i[1], :3]; return img


def save(img, path, quality=84):
    from PIL import Image
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); a = (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8); im = Image.fromarray(a if a[..., 3].min() < 255 else a[..., :3]); im.save(path, **(dict(quality=quality, method=5, alpha_quality=80, exact=True) if path.endswith('.webp') else {})); print(f'{path}: {os.path.getsize(path) // 1024} KB', flush=True)
