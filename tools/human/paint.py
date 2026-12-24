"""Paints skin, eyes, lashes, teeth and the inside of the mouth. All patterns are measured on the average person in millimetres, so there are no seams and a pore is a pore on everybody.

    s = paint.skin(h, 'head', 2048, tone='#d0a083', hair='#2b1d14', beard=.15)      # s['color'] (S, S, 3) sRGB 0 … 1, s['height'] millimetres, s['rough'] 0 … 1
    n = paint.normal_map('head', s['height'])                                         # tangent space normal map for a .glb (S, S, 3) 0 … 1, green = up
    e = paint.eye(512, iris='#6a4a2c')                                                # one picture for both eyes (UV of the parts eyes, eye_l, eye_r)
    l = paint.lash(256, hair='#1c1410'); t = paint.teeth(512); f = paint.flesh(h, 'mouth', 512)
Hands: paint.skin(h, 'hand_l', 1024, veins=.5) fits both hands (the right one is the mirror image of the left one, also in the UV map)."""
import functools, math, os, sys
import numpy as np
sys.path[:0] = [p for p in (os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bake')) if p not in sys.path]
import human as H
import marks as K
from human import nrm, step
from noise import cells, fbm
import numba as nb
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

F32 = np.float32


def lin(c):
    if isinstance(c, str): c = [int(c.lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = np.asarray(c, np.float32); c = c / 255 if c.max() > 1.5 else c; return np.where(c < .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).astype(F32)
def srgb(c): c = np.clip(c, 0, 1); return np.where(c < .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055).astype(F32)


# ==================================================================================================== picture points of a UV map
@nb.njit(cache=True)
def _fill(uv, T, S, tid, bc):
    for t in range(len(T)):
        ax, ay, bx, by, cx, cy = uv[T[t, 0], 0] * S, (1 - uv[T[t, 0], 1]) * S, uv[T[t, 1], 0] * S, (1 - uv[T[t, 1], 1]) * S, uv[T[t, 2], 0] * S, (1 - uv[T[t, 2], 1]) * S; D = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(D) < 1e-12: continue
        x0, x1, y0, y1 = max(int(min(ax, bx, cx) - .5), 0), min(int(max(ax, bx, cx) + 1.5), S), max(int(min(ay, by, cy) - .5), 0), min(int(max(ay, by, cy) + 1.5), S)
        for y in range(y0, y1):
            for x in range(x0, x1):
                px, py = x + .5, y + .5; v = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / D; w = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / D; u = 1 - v - w
                if u >= -1e-4 and v >= -1e-4 and w >= -1e-4: tid[y, x] = t; bc[y, x, 0] = u; bc[y, x, 1] = v; bc[y, x, 2] = w


class Raster:
    """Every picture point of the UV map of a part: r.P place on the average person in mm, r.at(values per point), r.image(values) → picture with a margin round the pieces."""
    def __init__(r, k, S, sub=2):
        m = r.m = H.part(k, sub); r.k, r.S = k, S; F, T, _ = m.tri2(); r.F = F; tid = np.full((S, S), -1, np.int32); bc = np.zeros((S, S, 3), F32); _fill(m.uv, T, S, tid, bc); r.cover = tid >= 0; r.i = np.nonzero(r.cover.ravel())[0]; r.t = tid.ravel()[r.i]; r.w = bc.reshape(-1, 3)[r.i]; r.canon = m.canon * 1000; r.P = r.at(r.canon).astype(F32)
        a, b = r.canon[F[:, 1]] - r.canon[F[:, 0]], r.canon[F[:, 2]] - r.canon[F[:, 0]]; u, v = m.uv[T[:, 1]] - m.uv[T[:, 0]], m.uv[T[:, 2]] - m.uv[T[:, 0]]; d = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]; d = np.where(np.abs(d) < 1e-14, 1e-14, d)[:, None]; r.du, r.dv = (a * v[:, 1:] - b * u[:, 1:]) / d, (b * u[:, :1] - a * v[:, :1]) / d; r.mm = np.sqrt(np.maximum(np.linalg.norm(np.cross(a, b), axis=1) / np.abs(d[:, 0]), 1e-9)) / S          # millimetres per picture point
        r.near = distance_transform_edt(~r.cover, return_distances=False, return_indices=True) if not r.cover.all() else None
        r.N = r.at(H.normals(r.canon, m.f))
    def at(r, x): x = np.asarray(x); f = r.F[r.t]; w = r.w if x.ndim == 1 else r.w[:, :, None]; return (x[f] * w).sum(1)
    def image(r, x): x = np.asarray(x, F32); a = np.zeros((r.S * r.S,) + x.shape[1:], F32); a[r.i] = x; a = a.reshape((r.S, r.S) + x.shape[1:]); return a if r.near is None else a[r.near[0], r.near[1]]
    def metric(r):
        if not hasattr(r, '_m'): S = r.S; r._m = tuple(r.image(q[r.t].astype(F32)).astype(np.float64) for q in ((r.du ** 2).sum(1) / S ** 2, -(r.du * r.dv).sum(1) / S ** 2, (r.dv ** 2).sum(1) / S ** 2))
        return r._m
    def pick(r, im): return im.reshape((r.S * r.S,) + im.shape[2:])[r.i]
    def masks(r): f = K.fields(); return {k: v.astype(F32) for k, v in K.masks_at(r.P, {k: r.at(r.m.at(v)) for k, v in f.items()}).items()}, {k: r.at(r.m.at(f[k])).astype(F32) for k in ('ring_mouth', 'ring_eye')}


@functools.lru_cache(4)
def raster(k, S): return Raster(k, S)


@nb.njit(parallel=True, cache=True)
def _nearest(p, I, A, B, C, tri, w):
    """Nearest point of the triangles I[i] to each p[i] (Ericson, Real-Time Collision Detection 5.1.5)."""
    for i in nb.prange(len(p)):
        best = 1e30; x, y, z = p[i, 0], p[i, 1], p[i, 2]
        for k in range(I.shape[1]):
            j = I[i, k]; ax, ay, az = A[j, 0], A[j, 1], A[j, 2]; e0, e1, e2 = B[j, 0] - ax, B[j, 1] - ay, B[j, 2] - az; f0, f1, f2 = C[j, 0] - ax, C[j, 1] - ay, C[j, 2] - az; g0, g1, g2 = x - ax, y - ay, z - az
            d1 = e0 * g0 + e1 * g1 + e2 * g2; d2 = f0 * g0 + f1 * g1 + f2 * g2; g0, g1, g2 = x - B[j, 0], y - B[j, 1], z - B[j, 2]; d3 = e0 * g0 + e1 * g1 + e2 * g2; d4 = f0 * g0 + f1 * g1 + f2 * g2; g0, g1, g2 = x - C[j, 0], y - C[j, 1], z - C[j, 2]; d5 = e0 * g0 + e1 * g1 + e2 * g2; d6 = f0 * g0 + f1 * g1 + f2 * g2
            vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
            if d1 <= 0 and d2 <= 0: v = 0.; u = 0.
            elif d3 >= 0 and d4 <= d3: v = 1.; u = 0.
            elif d6 >= 0 and d5 <= d6: v = 0.; u = 1.
            elif vc <= 0 and d1 >= 0 and d3 <= 0: v = d1 / (d1 - d3 + 1e-30); u = 0.
            elif vb <= 0 and d2 >= 0 and d6 <= 0: v = 0.; u = d2 / (d2 - d6 + 1e-30)
            elif va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0: u = (d4 - d3) / (d4 - d3 + d5 - d6 + 1e-30); v = 1 - u
            else: q = va + vb + vc + 1e-30; v = vb / q; u = vc / q
            d = (ax + e0 * v + f0 * u - x) ** 2 + (ay + e1 * v + f1 * u - y) ** 2 + (az + e2 * v + f2 * u - z) ** 2
            if d < best: best = d; tri[i] = j; w[i, 0] = 1 - v - u; w[i, 1] = v; w[i, 2] = u


class Locate:
    """Points near the average person (mm) → place on the skin, normal, UV."""
    def __init__(s, k): m = H.part(k, 1); s.m = m; s.F, s.T, _ = m.tri2(); s.V = m.canon * 1000; s.N = H.normals(s.V, m.f); s.A, s.B, s.C = (np.ascontiguousarray(s.V[s.F[:, i]]) for i in range(3)); s.tree = cKDTree(s.V[s.F].mean(1))
    def __call__(s, p, n=8):
        p = np.ascontiguousarray(p, float); _, i = s.tree.query(p, k=n, workers=2); t = np.zeros(len(p), np.int64); w = np.zeros((len(p), 3)); _nearest(p, i.astype(np.int64), s.A, s.B, s.C, t, w); w = w[..., None]; return (s.V[s.F[t]] * w).sum(1), nrm((s.N[s.F[t]] * w).sum(1)), (s.m.uv[s.T[t]] * w).sum(1)


@functools.lru_cache(None)
def locate(k): return Locate(k)


@nb.njit(cache=True)
def _strokes(U, W, A, B, S, E, F, G, cov, col, hgt):
    """U (n, k, 2) UV, W width in mm at the root, A opacity, B brightness; E, F, G (S, S): what a step of one picture point means in mm² (metric of the UV map), so a hair is as wide as it should be however the map is stretched."""
    n, k = U.shape[0], U.shape[1]; qx, qy = np.zeros(k), np.zeros(k)
    for i in range(n):
        jump = False
        for j in range(k - 1):
            if abs(U[i, j, 0] - U[i, j + 1, 0]) + abs(U[i, j, 1] - U[i, j + 1, 1]) > .06: jump = True
        if jump: continue
        x0 = y0 = 1e9; x1 = y1 = -1e9
        for j in range(k): x, y = U[i, j, 0] * S, (1 - U[i, j, 1]) * S; x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
        cx, cy = min(max(int((x0 + x1) / 2), 0), S - 1), min(max(int((y0 + y1) / 2), 0), S - 1); e, f, g = E[cy, cx], F[cy, cx], G[cy, cx]; det = e * g - f * f
        if e <= 0 or det <= 1e-12: continue
        a = np.sqrt(e); b = f / a; c = np.sqrt(det / e); q = np.sqrt(a * c); R = max(W[i] / 2, q) + q; rx, ry = R * np.sqrt(g / det), R * np.sqrt(e / det)                  # a, b, c: picture → millimetres
        for j in range(k): x, y = U[i, j, 0] * S, (1 - U[i, j, 1]) * S; qx[j] = a * x + b * y; qy[j] = c * y
        for y in range(max(int(y0 - ry - 1), 0), min(int(y1 + ry + 2), S)):
            for x in range(max(int(x0 - rx - 1), 0), min(int(x1 + rx + 2), S)):
                px, py = a * (x + .5) + b * (y + .5), c * (y + .5); best = 1e9; at = 0.; fx = 1.; fy = 0.
                for j in range(k - 1):
                    dx, dy = qx[j + 1] - qx[j], qy[j + 1] - qy[j]; L = dx * dx + dy * dy + 1e-9; t = ((px - qx[j]) * dx + (py - qy[j]) * dy) / L; t = min(max(t, 0.), 1.); d = (px - qx[j] - dx * t) ** 2 + (py - qy[j] - dy * t) ** 2
                    if d < best: best = d; at = (j + t) / (k - 1); L = np.sqrt(L); fx = -dy / L; fy = dx / L
                d = np.sqrt(best); foot = max(np.sqrt((a * fx) ** 2 + (b * fx + c * fy) ** 2), .25 * q); w = W[i] * (1 - .75 * at * at); r = max(w, foot) / 2; o = min(max((r - d) / foot + .5, 0.), 1.) * A[i] * min(w / foot, 1.) * min((1 - at) * 5, 1.)
                if o > .003: cov[y, x] = 1 - (1 - cov[y, x]) * (1 - o); col[y, x] = col[y, x] * (1 - o) + B[i] * o; hgt[y, x] = max(hgt[y, x], o * W[i])


def strokes(r, p, direction, length, width, opacity=.8, bright=None, steps=6, stiff=.5):
    """Hairs that lie on the skin: roots p (n, 3) mm on the average person, direction(points, normals) → (n, 3), length and width in mm → cover, brightness, height (per picture point)."""
    L = locate(r.k); n = len(p); z = np.zeros(len(r.i), F32)
    if not n: return z, z, z
    length, width, opacity = (np.broadcast_to(np.asarray(q, float), (n,)).copy() for q in (length, width, opacity)); q, N, uv = L(p); U = [uv]; last = None
    for _ in range(steps):
        d = direction(q, N); d = nrm(d - (d * N).sum(1, keepdims=True) * N); d = d if last is None else nrm(d * (1 - stiff) + last * stiff); last = d; q, N, uv = L(q + d * (length / steps)[:, None]); U.append(uv)
    S = r.S; E, F, G = r.metric(); cov, col, hg = np.zeros((S, S)), np.zeros((S, S)), np.zeros((S, S)); b = np.ones(n) if bright is None else np.asarray(bright, float); _strokes(np.stack(U, 1), width, opacity, b, S, E, F, G, cov, col, hg); return r.pick(cov).astype(F32), (r.pick(col) / np.maximum(r.pick(cov), 1e-3)).astype(F32), r.pick(hg).astype(F32)


def scatter(r, w, per_cm2, rng):
    """Random roots on the skin where the mask w (0 … 1 per picture point) allows it, so many per square centimetre."""
    a = w * r.mm[r.t] ** 2; n = rng.poisson(a.sum() / 100 * per_cm2); c = np.cumsum(a); i = np.searchsorted(c, rng.random(n) * c[-1]); i = np.minimum(i, len(a) - 1); return r.P[i].astype(float) + rng.normal(0, .12, (n, 3)), i


# ==================================================================================================== lines of the face
def _surf(L): """Lines given as (x, y) of the front of the face → points on the skin."""; return np.array([(x, y, K.surface_z(x, y)) for x, y in L])


def _dense(q, d=.5): s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); t = np.linspace(0, s[-1], max(int(s[-1] / d), 4)); return np.stack([np.interp(t, s, q[:, i]) for i in range(q.shape[1])], 1), t / s[-1]


def _curve(pts, n=24):
    from scipy.interpolate import CubicSpline
    p = np.array(pts, float); return CubicSpline(np.linspace(0, 1, len(p)), p)(np.linspace(0, 1, n))


@functools.lru_cache(None)
def face_lines():
    """[(name, points on the right half as (x, y), width mm, depth mm at full age, from age, to age)]"""
    A = [('forehead', [(-46, 767), (-25, 772), (0, 768.5), (25, 772), (46, 767)], .8, .20, 27, 62), ('forehead', [(-44, 777), (-22, 781), (0, 778), (22, 781.5), (44, 776)], .85, .24, 30, 62), ('forehead', [(-38, 787), (-18, 790.5), (0, 788), (20, 790.5), (39, 786)], .8, .18, 36, 66), ('forehead', [(-28, 796), (0, 797.5), (28, 795)], .7, .10, 45, 70)]
    B = [('frown', [(6.5, 741), (7.4, 748), (7.0, 757)], .8, .22, 34, 64), ('frown', [(3.0, 745), (2.6, 752)], .6, .08, 45, 70),
         ('corner', [(47.5, 728.5), (53, 732), (59, 737.5)], .6, .16, 27, 60), ('corner', [(48.5, 726), (55, 726.8), (62, 729)], .65, .19, 27, 58), ('corner', [(47.5, 723.5), (53.5, 720.5), (59.5, 716.5)], .6, .16, 30, 60), ('corner', [(46, 721.5), (50.5, 717), (54, 711.5)], .5, .10, 38, 68),
         ('bag', [(17, 722), (22, 716.5), (30, 713), (38, 714.5), (45, 719.5)], .9, .16, 26, 62), ('bag', [(20, 719), (27, 710), (35, 707.5), (43, 711)], .9, .10, 45, 72), ('bag', [(24, 720.6), (31, 718), (39, 720)], .45, .07, 24, 55),
         ('fold', [(20.5, 689.5), (25, 681), (29, 671), (32, 660.5), (33, 651)], 2.8, .26, 30, 66), ('mouth', [(27.5, 658.5), (30.2, 651), (31, 641)], 1.7, .14, 40, 70), ('neck', [], 1, .2, 20, 60)]
    out = []
    for nm, p, w, d, a, b in A: q = _surf(_curve(p, 40)); out.append((nm, *_dense(q), w, d, a, b))
    for nm, p, w, d, a, b in B:
        if not p: continue
        q = _curve(p, 20)
        for s in (1, -1): out.append((nm, *_dense(_surf(q * (s, 1))), w, d, a, b))
    for k in range(-7, 8):
        if k: x = 3.1 * k; out.append(('lip', *_dense(_surf(_curve([(x * .96, 670.8 - abs(x) * .06), (x * 1.0, 674), (x * 1.06, 677.5)], 8))), .38, .10, 44, 72))
    for y, d in ((602, .16), (586, .19), (571, .12)):
        t = np.linspace(-58, 58, 60); q = np.array([K.ray(a, y + 4 * math.cos(math.radians(a * 1.5)) + (.0 if abs(a) < 20 else (abs(a) - 20) * .18)) for a in t]); out.append(('neck', *_dense(q), 1.3, d, 18, 62))
    return out


def lines(P, age, k=1., seed=0, only=None):
    """Height of the wrinkles (mm, negative = in) for an age; k = more or less of them."""
    h = np.zeros(len(P), F32); rg = np.random.default_rng(seed + 5); wob = np.stack([(fbm(P, .045, 2, seed=seed + 40 + i) - .5) * 6 + (fbm(P, .2, 2, seed=seed + 44 + i) - .5) * .9 for i in range(3)], 1); Q = P + wob
    for nm, q, t, w, d, a, b in face_lines():
        s = float(np.clip((age - a) / (b - a), 0, 1.25)) ** .9 * k * rg.uniform(.75, 1.2)
        if s <= .02 or (only and nm not in only): continue
        lo, hi = q.min(0) - 6, q.max(0) + 6; i = np.nonzero(((Q > lo) & (Q < hi)).all(1))[0]
        if not len(i): continue
        D, j = cKDTree(q).query(Q[i], distance_upper_bound=6); f = np.isfinite(D); i, D, j = i[f], D[f], j[f]; tt = t[j]; end = step(0, .22, tt) * step(1, .75, tt) if nm != 'corner' else step(0, .12, tt) * step(1.02, .55, tt); br = 1.25 * step(.28, .66, fbm(P[i], .055, 3, seed=seed + 60)) if nm in ('forehead', 'neck', 'bag', 'corner') else .6 + .8 * fbm(P[i], .10, 2, seed=seed + 60); W = w * (.8 + .5 * s); h[i] += (-np.exp(-(D / W) ** 2) + .30 * np.exp(-((D - 2.1 * W) / (1.2 * W)) ** 2)) * d * s * end * br
    return h


# ==================================================================================================== skin
KM, KR = np.array([.34, .62, 1.0], F32), np.array([-.03, .46, .40], F32)                # what more brown and more blood take away from red, green, blue
TONES = dict(fair='#e2b99c', light='#d9ab8c', olive='#cb9c7a', tan='#b98663', brown='#8f6143', dark='#5f3f2c')


def occlusion(h, k, S=256, rays=28, dist=.045, mood=None):
    """How much sky every point of the skin sees (0 … 1), from the calm face with eyes and closed mouth, softened."""
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh
    p = h.shapes(**(mood or {})); r = raster(k, S); w = [H.part(k, 1).shaped(p)] + ([H.part(q, 1).shaped(p) for q in ('eyes', 'sockets', 'mouth')] if k in ('head', 'bust', 'face') else []); sc = rtcore_scene.EmbreeScene(); keep = TriangleMesh(sc, np.concatenate([m.v[m.tri()[0]] for m in w]).astype(F32)); m = r.m.shaped(p); q, n = r.at(m.v), nrm(r.at(m.normals())); o = (q + n * 3e-4).astype(F32); f = nrm(np.where(np.abs(n[:, :1]) < .7, np.cross(n, (1., 0, 0)), np.cross(n, (0, 1., 0)))); g = np.cross(n, f); s = np.zeros(len(q), F32); rng = np.random.default_rng(3)
    for i in range(rays): a, z = rng.random(len(q)) * 6.2832, (i + rng.random(len(q))) / rays; c = np.sqrt(z); d = f * (c * np.cos(a))[:, None] + g * (c * np.sin(a))[:, None] + n * np.sqrt(1 - z)[:, None]; t = sc.run(o, d.astype(F32), output=1); s += np.where(t['primID'] < 0, 1, np.minimum(t['tfar'] / dist, 1) ** .7) / rays
    return gaussian_filter(r.image(s), .8)


def grow(im, S): """Smooth enlargement of a small picture."""; k = im.shape[0]; y, x = np.meshgrid((np.arange(S) + .5) * k / S - .5, (np.arange(S) + .5) * k / S - .5, indexing='ij'); return map_coordinates(im, [y, x], order=1, mode='nearest').astype(F32)


def brow_line(t, height=0., arch=1.):
    """Middle line of the left brow at t 0 … 1 (nose → temple), x and y in mm: low and rather straight (arch 1), every further 1 lifts the outer third by 1 mm."""
    q = K._brow()(np.clip(t, 0, 1)); q[:, 1] += (arch - 1) * (1.25 * np.exp(-((np.asarray(t) - .66) / .24) ** 2) - .25) + height; return q


def brow_width(t): """Half of the width in mm."""; return np.interp(t, [0, .12, .35, .65, .85, 1], [2.7, 3.9, 4.2, 3.6, 2.4, 1.0])


def brow_roots(n, rng, thick=1., arch=1., length=1., height=0.):
    """Roots and directions of the hairs of the left brow: thin and combed up at the nose, along the brow in the middle, from both sides towards the middle line, a fine tail."""
    t = rng.beta(1.02, 1.12, int(n * 1.25)) * length; t = t[rng.random(len(t)) < .22 + .78 * step(-.02, .17, t)][:n]; m = len(t); o = np.clip(rng.normal(0, .50, m), -1.25, 1.25); c = brow_line(t, height, arch); g = nrm(brow_line(t + .01, height, arch) - brow_line(t - .01, height, arch)); nn = np.stack([-g[:, 1], g[:, 0]], 1); q = c + nn * (o * brow_width(t) * thick)[:, None]
    a = np.interp(t, [0, .10, .26, .5, 1], [76, 60, 34, 14, 0]) - o * np.interp(t, [0, .3, 1], [4, 20, 24]) + rng.normal(0, 7, m); ang = np.radians(a); d = g * np.cos(ang)[:, None] + nn * np.sin(ang)[:, None]; return q, d, t, o


def skin(h, k='head', S=2048, tone='olive', seed=0, red=1., lips=1., lip_color=None, hair='#2b1d14', brows=True, beard=None, beard_color=None, scalp=0., hair_line=0., temples=None, freckles=0., spots=None, veins=None, wrinkles=1., pores=1., blotch=1., shade=.75, arm_hair=None, moles=2, makeup=0., lip_soft=0.):
    """The skin of person h for the UV map of part k: head, face, neck, bust, ears, hand_l, forearm_l, arm_l, leg_l, foot_l. → dict(color, height, rough, mask = {name: picture})

    tone      '#rrggbb' or a name of TONES (fair, light, olive, tan, brown, dark)           red    how rosy cheeks, nose, ears, knuckles are (1 = healthy, 1.4 = just rode down a mountain)
    lips      how much redder and darker than the skin: 1 = natural (women by themselves a little more), 0 = like the skin, 1.6 = lipstick;  lip_color  a colour of your own;  lip_soft 1 = without any border
    hair      colour of brows (and of beard, scalp and arm hair);  beard_color  another one for the beard (grey comes by itself with age)
    brows     True, False or dict(thick=1, height=0, arch=1, density=1, length=1): thick 1 = a man's 8 mm (women .74 by themselves), height mm higher or lower, arch mm the outer third rises above a straight line (0 straight, 1 calm and friendly, 2.4 plucked in a high arch)
    beard     0 = woman or boy, .15 = shaved this morning, .4 = three days, .7 = short beard, 1 = full beard; None = by sex and age. It thins out towards cheek and throat
    scalp     0 … 1: short hair painted on the head (under real hair: 1), thinning out towards an irregular hair line;  hair_line  mm further up;  temples  mm receding at the sides of the forehead (None = by sex and age)
    freckles, spots, veins, wrinkles, pores, blotch, arm_hair, moles, makeup: how much of it"""
    r = raster(k, S); P = r.P; age, man = h.age, h.sex; rng = np.random.default_rng(seed + 11); w, ring = r.masks(); n = len(P); tone = lin(TONES.get(tone, tone) if isinstance(tone, str) else tone); hc = lin(hair); bc = lin(beard_color or hair); face = k in ('head', 'bust', 'face', 'neck', 'ears', 'ear_l', 'ear_r'); limb = not face
    beard = (0. if man < .5 or age < 17 else .15) if beard is None else beard; spots = float(np.interp(age, [45, 75], [0, .8])) if spots is None else spots; veins = (.25 + .55 * man * h.muscle + .35 * step(45, 75, age)) if veins is None else veins; old = float(np.interp(age, [30, 70], [0, 1]))
    big, mid, small = fbm(P, .035, 3, seed=seed + 1) - .5, fbm(P, .13, 4, seed=seed + 2) - .5, fbm(P, .7, 3, seed=seed + 3) - .5
    R = np.zeros(n, F32); M = np.zeros(n, F32); hg = np.zeros(n, F32); ro = np.full(n, .50, F32); cool = np.zeros(n, F32)
    if face:
        R += red * (.38 * w['cheeks'] + .36 * w['nose'] + .42 * w['ears'] + .22 * w['chin'] + .16 * w['lids'] * (1 - w['lid_edge']) + .26 * w['lid_edge'] + .10 * w['forehead'] - .10 * w['neck'] + .10 * w['nose_bridge'] + .30 * w['folds'] * step(690, 676, P[:, 1]) * .5); M += .10 * w['forehead'] + .16 * w['lid_up'] * (1 - w['lid_edge']) + (.10 + .16 * old) * w['under_eye'] + .06 * w['neck']; cool += (.16 + .20 * old) * w['under_eye'] * step(.52, .2, np.abs(P[:, 0]) / 90)
        ro += -.07 * w['forehead'] - .10 * w['nose'] - .06 * w['cheeks'] + .05 * w['neck'] - .10 * w['lid_edge'] - .05 * w['nose_bridge']; oil = np.clip(.8 * w['nose'] + .6 * w['cheeks'] + .4 * w['chin'] + .45 * w['forehead'] + .25, 0, 1)
    else: oil = np.full(n, .25, F32)
    R += blotch * (.34 * big + .26 * mid + .10 * small) * (1 + .5 * old); M += blotch * (.16 * big + .14 * mid + .08 * small)
    # fine relief: pores and the net of tiny lines
    near = np.ones(n, F32) if not face else (1 - w['lips']) * (1 - .8 * w['lid_edge']); d, e, idn, _ = cells(P, 1.25, .9, seed + 7); size = .16 + .13 * idn + .05 * old; pit = np.exp(-(d / size) ** 2) * (idn > .25) * oil * near * pores; hg -= pit * (.05 + .03 * old); R += pit * .10; M += pit * .16
    _, e2, _, _ = cells(P + np.stack([mid, small, big], 1) * 2, .78, .9, seed + 8); net = np.exp(-(e2 / .10) ** 2) * near; hg -= net * (.010 + .012 * old) * pores; hg += small * .035 + mid * .06 * (1 + old)
    C = None
    if face:
        ln = lines(P, age, wrinkles, seed); hg += ln * (1 - .7 * w['lips']); deep = np.clip(-ln / .25, 0, 1); R += .13 * deep; M += .17 * deep
        # lips: only a little redder and darker than the skin, with a soft border, own fine folds from the line of the mouth outwards, moist
        x = P[:, 0]; rm = ring['ring_mouth'] + (fbm(P, .30, 3, seed=seed + 22) - .5) * .9; L = step(8.3 + .7 * lip_soft, 6.2 - 2.4 * lip_soft, rm) * step(3, 6, P[:, 2] - 128); wa = x * 1.0 + (P[:, 1] - 661.5) * x * .020 + (fbm(P, .35, 2, seed=seed + 20) - .5) * 1.6; f = .5 + .5 * np.sin(wa * 2 * np.pi / 1.45); g = .5 + .5 * np.sin(wa * 2 * np.pi / .83 + 1.3); fold = (f ** 2 * .6 + g ** 2 * .4) * (.55 + .9 * fbm(P, .4, 2, seed=seed + 21)); hg += L * (-.075 * fold + .02) * (1 + .5 * old)
        edge = np.exp(-((rm - 7.6) / .55) ** 2) * (P[:, 2] > 128); gap = step(2.4, .3, ring['ring_mouth']); q = (.66 if man > .5 else .92) * lips; LIP = q * L * (.86 + .20 * w['lip_upper'] + .16 * fold + .35 * big + .25 * step(5.5, 1.5, rm)); R = R * (1 - L * .6); M = M * (1 - L * .7); ro = ro * (1 - L) + L * (.40 + .08 * fold); hg += .04 * edge
        if makeup: R += makeup * .30 * w['cheeks']; LIP = LIP + makeup * .55 * L; M += makeup * .25 * w['lid_up'] * (1 - w['lid_edge'])
        # line of the lashes and the wet edge of the lids
        rim = w['lash_line'] * (.62 if man < .5 else .42) * np.where(w['lid_up'] > .5, 1., .40); ro -= .22 * w['lid_edge'] * step(3.2, 2, ring['ring_eye'])
    if freckles or spots or moles:
        for amt, sz, lo, hi, mel, sd in ((freckles, 2.6, .28, .75, .55, 30), (spots, 9., .7, 2.3, .55, 31)):
            if amt <= 0: continue
            q = P + np.stack([small, mid, small], 1) * (1.2 if sz < 5 else 3); d, _, i1, _ = cells(q, sz, .95, seed + sd); reg = (.9 * w['cheeks'] + .8 * w['nose_bridge'] + .5 * w['nose'] + .25 * w['forehead'] + .12) if sz < 5 and face else (.5 * w['forehead'] + .9 * w['temples'] + .5 * w['cheeks'] + .15 if face else 1 - .95 * w['palm']); rad = lo + (hi - lo) * ((i1 * 7.3) % 1); on = (i1 < amt * np.clip(reg, 0, 1) * (.95 if sz < 5 else .5)); M += on * step(rad * 1.15, rad * .55, d) * mel * (.45 + .75 * ((i1 * 13.7) % 1)) * near
        if moles and face:
            q, i = scatter(r, (1 - w['lips']) * (1 - w['scalp']) * (1 - w['lids']) * (1 - w['nose']) * (P[:, 2] > 40) * (1 - .8 * w['brows']), .02 * moles, rng)
            for c in q[:moles]: d = np.linalg.norm(P - c, axis=1); s = rng.uniform(.45, .85); M += 1.5 * step(s * 1.2, s * .7, d); hg += .18 * step(s * 1.3, 0, d)
    if limb: C, R, M, hg, ro, cool = _limb(h, r, w, R, M, hg, ro, cool, red, veins, old, wrinkles, seed, rng, k)
    # the colour of living skin: more brown and more blood each take their share of the light away
    c = tone * np.exp(-(M[:, None] * KM + R[:, None] * KR)); c = c * (1 + .05 * big[:, None]) * (1 - np.clip(cool, 0, .6)[:, None] * np.array([.30, .20, .10], F32))
    if face: c = c * (1 - rim[:, None] * np.array([.94, 1., 1.02], F32)); c = c * np.exp(-(LIP[:, None] * np.array([.27, .62, .44], F32) + (gap * L)[:, None] * np.array([.8, 1.0, .95], F32)))
    if lip_color is not None and face: c = c * (1 - .8 * L[:, None]) + lin(lip_color) * (.8 * L * (1 - .22 * fold) * (1 - .5 * gap))[:, None]
    if C is not None: c = c * (1 - C[1][:, None]) + C[0] * C[1][:, None]
    out = {}
    if face:
        if shade: ao = r.pick(grow(occlusion(h, k), S)); q = np.clip(ao, .02, 1) ** (shade * .85); c = c * np.stack([q ** .72, q ** 1.05, q ** 1.12], 1); out['occlusion'] = r.image(ao)
        c = c * (1 - .80 * w['nostrils'])[:, None]
        if brows and k in ('head', 'bust', 'face'): c, hg, ro = _brows(r, c, hg, ro, w, hc, man, age, brows if isinstance(brows, dict) else {}, rng, seed)
        if beard: c, hg, ro = _beard(r, c, hg, ro, w, bc, beard, rng, seed, age)
        if scalp: c, hg, ro = _scalp(r, c, hg, ro, w, hc, scalp, rng, seed, hair_line, float(np.interp(age, [26, 45, 65], [0, 5, 15])) * man if temples is None else temples, age)
    else:
        ah = (.55 * man * step(15, 22, age) if arm_hair is None else arm_hair)
        if ah and k[:-2] in ('forearm', 'arm', 'hand', 'leg'): c, hg = _arm_hair(r, c, hg, w, hc, ah, rng, k)
    out.update(color=srgb(r.image(np.clip(c, 0, 1))), height=r.image(hg), rough=np.clip(r.image(ro + .05 * mid), .15, .95)); out['mask'] = lambda name: r.image(w[name]); return out


GREY = '#aba59c'


def _hairs(r, c, hg, p, way, length, width, opacity, bright, col, grey, rng, steps=5, stiff=.25):
    """Draws hairs, a share `grey` of them grey. way(select) gives the direction function for the chosen hairs. → colour, height (relief of the hairs), cover"""
    g = rng.random(len(p)) < grey; n = len(p); cov = np.zeros(len(c), F32); top = np.zeros(len(c), F32); length, width, opacity, bright = (np.broadcast_to(np.asarray(q, float), (n,)) for q in (length, width, opacity, bright))
    for q, k in ((~g, col), (g, lin(GREY))):
        if q.any(): a, v, h = strokes(r, p[q], way(q), length[q], width[q], opacity[q], bright[q], steps, stiff); c = _over(c, a, np.clip(k * v[:, None], 0, .75)); cov = 1 - (1 - cov) * (1 - a); top = np.maximum(top, h)
    return c, top, cov


def _over(c, cov, col): return c * (1 - cov[:, None]) + col * cov[:, None]


def _brows(r, c, hg, ro, w, hc, man, age, o, rng, seed):
    th, ar, up, ln = o.get('thick', 1.0 if man > .5 else .74), o.get('arch', 1. if man > .5 else .8), o.get('height', 0. if man > .5 else .3), o.get('length', 1.); n = int(520 * o.get('density', 1.) * (.45 + .55 * th)); P = r.P; q = np.stack([np.abs(P[:, 0]), P[:, 1]], 1); t = np.linspace(0, 1, 120); cu = brow_line(t, up, ar); i = np.nonzero((P[:, 2] > 88) & (P[:, 1] > 722) & (P[:, 1] < 775) & (q[:, 0] < 76))[0]
    if len(i):                                                                      # a soft shade under the hairs, so the brow still reads from far away
        d, j = cKDTree(cu).query(q[i]); a = np.exp(-(d / (brow_width(t[j]) * th * .78)) ** 2) * step(-.01, .20, t[j]) * step(1.02, .80, t[j]) * .50 * min(o.get('density', 1.), 1.2); c[i] = c[i] * (1 - a[:, None]) + (c[i] * .22 + hc * .62) * a[:, None]
    grey = float(np.interp(age, [52, 78], [0, .5]))
    for s in (1, -1):
        q, d, t, u = brow_roots(n, rng, th, ar, ln, up); m = len(q); p = K.front(s * q[:, 0], q[:, 1]); dd = np.stack([s * d[:, 0], d[:, 1], np.zeros(m)], 1); L = rng.uniform(4.6, 7.8, m) * np.interp(t, [0, .15, .7, 1], [.70, 1, .95, .65]) * (.55 + .45 * th) * (.92 + .10 * age / 40)
        def way(k, s=s, dd=dd):
            e = [dd[k]]
            def go(x, N): f = e[0]; e[0] = nrm(f * .84 + np.array([s * .97, -.10, 0]) * .16); return f
            return go
        c, hh, a = _hairs(r, c, hg, p, way, L, rng.uniform(.15, .25, m), .82 * (.45 + .55 * step(0, .22, t)) * (1 - .35 * np.abs(u) / 1.25), rng.uniform(.65, 1.35, m), hc, grey, rng); hg = hg + hh * .30; ro = ro * (1 - .3 * a) + .55 * .3 * a
    return c, hg, ro


def _flow(p, N):
    """How a beard lies: down over cheeks and chin, outwards from the middle over the lip, forwards and down under the jaw."""
    s = np.sign(p[:, 0]) + (p[:, 0] == 0); X, Y, Z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; m = step(662, 666, Y) * step(34, 24, X); d = np.stack([s * (.10 - .28 * step(20, 60, X)), np.full(len(p), -1.), .25 * step(100, 50, Z)], 1); u = np.stack([s * (.45 + .055 * X), np.full(len(p), -.62), np.zeros(len(p))], 1); d = d * (1 - m)[:, None] + u * m[:, None]; q = step(624, 606, Y); return nrm(d + q[:, None] * np.array([0, .35, .55]))


def _beard(r, c, hg, ro, w, bc, k, rng, seed, age):
    """Density w['beard'] falls off towards cheek and throat; noise breaks it up; hairs at the edge are shorter and finer."""
    P = r.P; X, Y = np.abs(P[:, 0]), P[:, 1]; B = w['beard'] * (.55 + .90 * fbm(P, .075, 3, seed=seed + 70)); B = B * np.maximum(1 - .60 * np.exp(-(((X - 15.5) / 5.5) ** 2 + ((Y - 647) / 5.5) ** 2)), 0) * (1 - .35 * np.exp(-(X / 2.6) ** 2) * step(664, 667, Y)); B = np.clip(B, 0, 1); grey = float(np.interp(age, [42, 72], [0, .85]))
    s = B * (.17 + .30 * min(k / .4, 1)) * (1 if k > .02 else 0); c = c * (1 - s[:, None] * np.array([.58, .51, .45], F32)); hg = hg + small_(P, seed) * B * .02                                       # the roots shine through the skin: darker and cooler
    if k <= .02: return c, hg, ro
    if k < .55:
        L = .35 + 2.6 * k; p, i = scatter(r, B ** 1.2 * (.35 + .65 * np.clip(k * 2.5, 0, 1)), 60 + 95 * k, rng); n = len(p); e = B[i]
        if n: c, hh, a = _hairs(r, c, hg, p, lambda q: _flow, L * rng.uniform(.6, 1.3, n) * (.6 + .4 * e), rng.uniform(.11, .18, n), (.08 + 1.15 * k) * (.5 + .5 * e), rng.uniform(.6, 1.45, n) * (1 - .25 * grey), bc, grey * .8, rng, 2, .5); hg = hg + hh * .5
        return c, hg, ro + .05 * B
    f = (k - .55) / .45; und = np.clip(B * 1.1, 0, 1) ** 1.6 * (.55 + .33 * f); mean = bc * (1 - .6 * grey) + lin(GREY) * .6 * grey; c = c * (1 - und[:, None]) + (mean * .85) * und[:, None]
    for q, (dens, LL, wd) in enumerate(((95, 4.5 + 5 * f, .28), (70, 5.5 + 7 * f, .25), (50, 6 + 8 * f, .21))):                             # three layers, the upper ones lighter and longer
        p, i = scatter(r, step(.02, .95, B), dens, rng); n = len(p); e = B[i]; cl = fbm(p, .22, 2, seed=seed + 80 + q); j = np.stack([fbm(p, .16, 2, seed=seed + 90 + q + z) - .5 for z in range(3)], 1) * 1.6
        if not n: continue
        c, hh, a = _hairs(r, c, hg, p, lambda g, j=j: lambda x, N: nrm(_flow(x, N) + j[g]), LL * rng.uniform(.65, 1.25, n) * (.28 + .72 * step(.05, .8, e)), wd * rng.uniform(.7, 1.2, n) * (.7 + .3 * e), .78 * (.35 + .65 * step(.03, .6, e)), rng.uniform(.6, 1.5, n) * (.72 + .55 * q) * (.5 + 1.0 * cl), bc, grey, rng, 6); hg = hg + hh * (.7 + .3 * f); ro = ro * (1 - a) + .58 * a
    return c, hg, ro


def small_(P, seed): return fbm(P, 1.6, 2, seed=seed + 77) - .5


def _whorl(p, N):
    """Hair starts at the crown: forwards over the front, down at the sides and the back."""
    d = p - np.array([6., 832., 22.]); d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6); s = step(70, 20, p[:, 2]); return nrm(d + np.stack([np.zeros(len(p)), -.65 * np.ones(len(p)) * (.4 + .6 * step(815, 780, p[:, 1])), .35 * step(20, 80, p[:, 2])], 1))


def _scalp(r, c, hg, ro, w, hc, k, rng, seed, up=0., temples=0., age=25):
    """Short hair painted on the head. The density grows over about 2 cm behind an irregular hair line, so there is no edge like that of a cap; the mean colour is the same everywhere."""
    P = r.P; ang = np.degrees(np.arctan2(np.abs(P[:, 0]), P[:, 2] - 45)); e = w['hair_edge'] - up * step(745, 775, P[:, 1]) - temples * np.exp(-((ang - 36) / 13) ** 2) * step(752, 780, P[:, 1]); e = e + (fbm(P, .040, 2, seed=seed + 95) - .5) * 13 + (fbm(P, .17, 3, seed=seed + 94) - .5) * 8
    free = (1 - step(.30, .75, w['ears'])) * step(540, 541, P[:, 1]); D = step(-5, 17, e) * free; s = D ** 1.35 * (.50 + .42 * k); c = c * (1 - s[:, None]) + hc * .92 * s[:, None]; hg = hg + .04 * D; q = .82 + .36 * fbm(P, .06, 2, seed=seed + 93)
    for dens, w0, op, lg in ((75 + 55 * k, .22, .80, 1.), (14, .12, .45, .75)):                 # the hair; fine down in front of the line
        m = D ** .85 if lg == 1 else step(-9, 0, e) * step(12, 2, e) * free; p, i = scatter(r, m, dens, rng); n = len(p)
        if not n: continue
        j = np.stack([fbm(p, .08, 2, seed=seed + 96 + z) - .5 for z in range(3)], 1) * (.9 if lg == 1 else 1.6); a, v, hh = strokes(r, p, lambda x, N: nrm(_whorl(x, N) + j), rng.uniform(3, 7, n) * (.45 + .6 * k) * lg * (.55 + .45 * D[i]), w0 * rng.uniform(.7, 1.25, n), op * (.55 + .45 * D[i] if lg == 1 else 1.), rng.uniform(.68, 1.32, n) * q[i], 5); c = _over(c, a, np.clip(hc * v[:, None], 0, .8)); hg = hg + hh * .22
    return c, hg, ro * (1 - .6 * D) + .52 * .6 * D


# ---------------------------------------------------------------------------------------------------- hands, arms, feet
class _Base:                                                                        # the average person as if it were somebody (left side)
    points = None
    def joint(s, k, p=None): d = H.data(); return (d['P'] * .1 if p is None else p)[d['joint'][k]]


def _limb(h, r, w, R, M, hg, ro, cool, red, veins, old, wr, seed, rng, k):
    P = r.P; N = r.N; n = len(P); d = H.data(); A = _Base(); A.points = d['P'] * .1; palm = w['palm']; back = 1 - palm; C = [np.zeros((n, 3), F32), np.zeros(n, F32)]; J = lambda q: A.joint(q) * 1000; foot = k[:-2] in ('foot', 'leg'); j5 = [[J(f'l-{"toe" if foot else "finger"}-{f}-{i}') for i in range(1, 4 if foot and f == 1 else 5)] for f in range(1, 6)]
    M += -.22 * palm; R += .34 * palm * red; ro += .04 * palm
    for f, q in enumerate(j5):                                                      # knuckles: rosy, with wrinkles across; tips rosy too
        for i, a in enumerate(q):
            nx = q[min(i + 1, len(q) - 1)]; pv = q[max(i - 1, 0)]; ax = nrm(nx - pv); v = P - a; s = v @ ax; g = np.exp(-(np.linalg.norm(v, axis=1) / (14 if i == 0 else 9.5)) ** 2); last = i == len(q) - 1; R += red * g * (.55 if i in (1, 2) or last else .38) * (.35 + .65 * back) ; M += .10 * g * back * (0 if last else 1)
            if last or (foot and i == 0): continue
            wob = (fbm(P, .22, 3, seed=seed + 100 + f) - .5) * 3.2; per, amp, wide = ((1.7, .10, 5.5), (2.1, .085, 6.0), (1.5, .06, 3.4))[min(i, 2)]; per, amp = (per, amp) if i else (3.0, .05); ss = s + wob; near = np.exp(-(s / wide) ** 2) * step(16, 9, np.linalg.norm(v - s[:, None] * ax, axis=1)); hg += -amp * (.55 + .9 * old) * (.5 + .5 * np.cos(ss * 2 * np.pi / per)) ** 2.2 * near * back * wr
            if i: crease = np.exp(-((s + wob * .25) / .55) ** 2) + (.6 * np.exp(-((s + 3 + wob * .3) / .5) ** 2) if i == 1 else 0); ck = crease * palm * step(16, 9, np.linalg.norm(v - s[:, None] * ax, axis=1)); hg -= .16 * ck; R += .26 * ck; M += .12 * ck
    if not foot:
        x = nrm((j5[2][0] + j5[3][0]) / 2 - J('l-hand')); y = nrm(j5[4][0] - j5[1][0]); y = nrm(y - (y @ x) * x); W0 = J('l-hand'); u, v = (P - W0) @ x, (P - W0) @ y; hand_len = (j5[2][0] - W0) @ x
        for pts, dp in (([(1.02, -40), (.88, -20), (.78, 4), (.84, 30), (.80, 46)], .20), ([(.86, -42), (.72, -20), (.60, 6), (.44, 30)], .22), ([(.86, -40), (.66, -20), (.46, -10), (.22, -7), (.06, -9)], .26), ([(.10, -26), (.06, 0), (.09, 24)], .15)):          # the lines of the palm
            q, t = _dense(_curve([(a * hand_len, b) for a, b in pts], 30), .5); D, jn = cKDTree(q).query(np.stack([u, v], 1) + (np.stack([fbm(P, .045, 2, seed=seed + 120 + i) for i in range(2)], 1) - .5) * 6, distance_upper_bound=5); ok = np.isfinite(D) & (palm > .3); a = np.zeros(n, F32); a[ok] = np.exp(-(D[ok] / .75) ** 2) * step(0, .12, t[jn[ok]]) * step(1, .8, t[jn[ok]]); a *= palm; hg -= dp * a; R += .26 * a; M += .13 * a
        if veins > 0:                                                               # veins on the back of the hand and up the arm
            E = J('l-elbow'); zz = np.cross(x, y); zz *= np.sign((N[back > .9].mean(0) @ zz)) if (back > .9).any() else 1; gaps = [(j5[i][0] + j5[i + 1][0]) / 2 for i in range(1, 4)]; ways = []
            for i, g in enumerate(gaps): b = W0 + x * (6 - 5 * i) + y * (-7 + 9 * i); ways.append(_curve([g - x * 3, g * .55 + b * .45 + y * (2.5 - 2.5 * i) , b + x * 12, b - x * 14, W0 * .75 + E * .25 + y * (-9 + 9 * i), W0 * .5 + E * .5 + y * (-14 + 12 * i), W0 * .2 + E * .8 + y * (-16 + 16 * i)], 60))
            ways.append(_curve([gaps[0] * .5 + (W0 + x * 6) * .5, gaps[1] * .55 + (W0 + x * 4) * .45, gaps[2] * .5 + W0 * .5], 24)); wb = np.stack([fbm(P, .035, 3, seed=seed + 130 + i) - .5 for i in range(3)], 1) * 16; va = np.zeros(n, F32)
            for q in ways:
                ax = nrm(np.gradient(q, axis=0)); qq, t = _dense(q, 1.); ax = nrm(np.gradient(qq, axis=0)); D, jn = cKDTree(qq - zz * ((qq - W0) @ zz)[:, None]).query((P + wb) - zz * (((P + wb) - W0) @ zz)[:, None], distance_upper_bound=9); ok = np.isfinite(D); a = np.zeros(n, F32); a[ok] = np.exp(-(D[ok] / 1.7) ** 2) * step(0, .10, t[jn[ok]]) * step(1, .8, t[jn[ok]]); va = np.maximum(va, a)
            va *= step(.25, .8, N @ zz) * back; hg += .42 * veins * va; cool += .32 * veins * va; R -= .35 * veins * va
        hair_u = u
    # nails: rosy plate, pale moon, white free edge, a small groove round it
    for q in K.nails(A, 'l', A.points, foot):
        c, nn, x, y = q['at'] * 1000, q['normal'], q['along'], q['across']; e = P - c; up = e @ nn; a, b = e @ x, e @ y; ln, wd = (max(q['length'], .0085) * 1000 * .54, max(q['width'], .0082) * 1000 * .50); near = (np.abs(up) < 5) & (np.abs(a) < ln * 1.6) & (np.abs(b) < wd * 1.7) & (N @ nn > .2)
        if not near.any(): continue
        a, b = a / ln, b / wd; s = np.abs(b) ** 2.6 + np.abs(np.where(a < 0, a / 1.0, a / 1.02)) ** 3.2; s = s ** (1 / 2.9); pl = step(1.02, .95, s) * near; gr = np.exp(-((s - 1.03) / .055) ** 2) * near; moon = step(.32, .20, np.hypot(b * .95, (a + 1.02) / .95)) * pl * (1 if not foot else .3); free = step(.80, .87, a + .10 * b * b) * pl
        base = lin('#e2ad98') * (.93 + .12 * (.5 - np.abs(b))[:, None]) * (1 - .06 * np.sin(b * 40)[:, None] * (1 + 2 * old) * .3); base = base * (1 - .5 * moon[:, None]) + lin('#f0d6c8') * .5 * moon[:, None]; base = base * (1 - free[:, None]) + lin('#eee4d6') * free[:, None]; C[0] = C[0] * (1 - pl[:, None]) + base * pl[:, None]; C[1] = np.maximum(C[1], pl * .92); hg = hg * (1 - pl) + pl * (.10 + .05 * (1 - b * b)); hg -= .22 * gr; R += .55 * gr; M += .25 * gr; ro = ro * (1 - pl) + .27 * pl
    return C, R, M, hg, ro, cool


def _arm_hair(r, c, hg, w, hc, k, rng, part):
    P, d = r.P, H.data(); J = lambda q: d['P'][d['joint'][q]] * 100; leg = part[:-2] == 'leg'; a, b = (J('l-knee'), J('l-ankle')) if leg else (J('l-elbow'), J('l-hand')); ax = nrm(b - a); s = (P - a) @ ax / np.linalg.norm(b - a); y = nrm(J('l-finger-5-1') - J('l-finger-2-1')) if not leg else np.array([1., 0, 0]); m = (1 - w['palm']) * step(1.10, .98, s) * (.35 + .65 * step(-.4, .5, r.N @ np.array([.4, .1, -.4]) if not leg else r.N[:, 2])); p, _ = scatter(r, m, 9 * k, rng); n = len(p)
    if not n: return c, hg
    j = rng.normal(0, .22, (n, 3)); t, v, hh = strokes(r, p, lambda x, N: nrm(ax + y * .55 + j), rng.uniform(5, 11, n), rng.uniform(.10, .16, n), .42 * min(k * 1.3, 1), rng.uniform(.7, 1.6, n), 5); return _over(c, t, np.clip(hc * v[:, None], 0, .8)), hg + hh * .25


# ==================================================================================================== relief, eyes, lashes, teeth, mouth
def normal_map(k, height, strength=1., scale=1.):
    """height in mm on the UV map of part k → tangent space normal map 0 … 1 (red = +u, green = up in the picture, as glTF wants it). scale: size of the person against the average one."""
    r = raster(k, height.shape[0]); S = r.S; g = lambda x: r.image(np.linalg.norm(x, axis=1)[r.t].astype(F32)) * scale / S; hu = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2 / np.maximum(g(r.du), 1e-6); hv = -(np.roll(height, -1, 0) - np.roll(height, 1, 0)) / 2 / np.maximum(g(r.dv), 1e-6); n = np.stack([-hu * strength, -hv * strength, np.ones_like(hu)], 2); n /= np.linalg.norm(n, axis=2, keepdims=True); return (n * .5 + .5).astype(F32)


def eye(S=512, iris='#4b3120', seed=0, red=.30, age=25, pupil=.40, shade=1., ring=1., glint=0., white='#d9d0c5'):
    """One picture for both eyes: iris with fibres and a dark outer ring, white slightly grey and warm with a little red in the corners, shadow of the upper lid on the ball (shade), a painted reflection for flat light (glint 0 … 1). → (S, S, 3)
    iris: '#4b3120' dark brown (default), '#33211a' nearly black, '#6b4a2b' hazel, '#5d6240' green, '#5f7486' blue, '#6d7275' grey."""
    q = 2; n = S * q; y, x = np.mgrid[0:n, 0:n].astype(F32); x, y = (x + .5) / n - .5, .5 - (y + .5) / n; r, a = np.hypot(x, y), np.arctan2(y, x); ri = float(H.eye_uv(H.EYE['iris'])); t = r / ri; ps = lambda A, B, s, o=3: fbm(np.stack([np.cos(A) * B, np.sin(A) * B, s], 2).reshape(-1, 3), 1., o, seed=seed + 7).reshape(n, n)
    base = lin(iris); fib = ps(a, 11., t * 1.1) - .5; fine = ps(a, 30., t * 1.6, 2) - .5; crypt = ps(a, 5., t * 5., 3) - .5; warm = np.exp(-((t - .56 - .10 * crypt) / .12) ** 2); col = base * (1. + 1.25 * fib + .95 * fine)[..., None] * (1 + warm[..., None] * np.array([.34, .24, .10])); col = col * (1 - .45 * np.clip(-crypt * 2.4, 0, 1))[..., None]; low = np.clip(-(y / ri) * .8 + .05, -.5, 1); col = np.clip(col, 0, 1) * (1. + .38 * low)[..., None]; col = col * (1 - np.clip(.86 * ring, 0, 1) * step(.70, 1.0, t + .05 * fib))[..., None]
    pu = step(pupil + .05, pupil - .02, t + .015 * fib); col = col * (1 - pu[..., None]) + np.array([.006, .005, .005]) * pu[..., None]
    w = np.broadcast_to(lin(white), (n, n, 3)) * (1 + .05 * (ps(a, 2., r * 6) - .5))[..., None]; yel = float(np.interp(age, [35, 75], [0, .5])); w = w * (1 - yel * np.array([.03, .08, .20])); out = step(.15, .36, np.abs(x) + .25 * np.abs(y)); w = w * (1 - out[..., None] * np.array([.08, .24, .25]) * (.6 + red)); rng = np.random.default_rng(seed + 3); vn = np.zeros((n, n), F32)
    for _ in range(int(10 + 26 * red)):                                             # small vessels from the corners
        s = rng.choice([0, np.pi]) + rng.normal(0, .42); rr = rng.uniform(.33, .47); p = [(rr, s)]
        for _ in range(26): rr -= rng.uniform(.002, .011); s += rng.normal(0, .035); p.append((max(rr, ri * 1.10), s))
        p = np.array(p); X, Y = (.5 + p[:, 0] * np.cos(p[:, 1])) * n, (.5 - p[:, 0] * np.sin(p[:, 1])) * n; wd = rng.uniform(.5, 1.1) * n / 1024
        for i in range(len(p) - 1):
            x0, x1, y0, y1 = int(min(X[i], X[i + 1]) - 3), int(max(X[i], X[i + 1]) + 4), int(min(Y[i], Y[i + 1]) - 3), int(max(Y[i], Y[i + 1]) + 4)
            if x0 < 0 or y0 < 0 or x1 > n or y1 > n: continue
            gx, gy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5); dx, dy = X[i + 1] - X[i], Y[i + 1] - Y[i]; tt = np.clip(((gx - X[i]) * dx + (gy - Y[i]) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1); d = np.hypot(gx - X[i] - dx * tt, gy - Y[i] - dy * tt); vn[y0:y1, x0:x1] = np.maximum(vn[y0:y1, x0:x1], np.exp(-(d / wd) ** 2) * (1 - .8 * i / len(p)))
    w = w * (1 - (vn * (.18 + .5 * red))[..., None] * np.array([.10, .50, .48])); k = step(1.07, .93, t)[..., None]; c = w * (1 - k) + col * k; c = c * (1 - .38 * np.exp(-((t - 1.02) / .085) ** 2))[..., None]
    v = y / ri + .10 * (x / ri) ** 2; lid = .60 * step(.10, 1.05, v) ** .8 + .10 * step(-.6, .4, v); side = step(.12, .34, np.abs(x)); c = c * (1 - shade * lid[..., None] * np.array([.94, 1., 1.])) * (1 - shade * .34 * side)[..., None] * (1 - shade * .20 * step(.75, 1.35, -v))[..., None]           # the lid and its lashes darken the top of the ball, the ball turns away at the corners
    if glint: g = np.exp(-(((x + .36 * ri) / (.17 * ri)) ** 2 + ((y - .36 * ri) / (.15 * ri)) ** 2) ** 2); c = c + glint * (g * .90 + .10 * np.exp(-(((x - .40 * ri) / (.28 * ri)) ** 2 + ((y + .45 * ri) / (.13 * ri)) ** 2)))[..., None]
    c = np.clip(c, 0, 1).reshape(S, q, S, q, 3).mean((1, 3)); return srgb(c)


def lash(S=256, up=True, hair='#17110d', seed=0, density=1., length=1.):
    """Lashes for the strips lash_up_* and lash_low_* (u from the nose outwards, v from root to tip) → (S / 2, S, 4) colour and opacity."""
    q = 3; W, Hh = S * q, S * q // 2; rng = np.random.default_rng(seed + (1 if up else 2)); A = np.zeros((Hh, W), F32); n = int((82 if up else 44) * density)
    for i in range(n):
        u = (i + rng.uniform(.1, .9)) / n; cl = round(u * n / 3) / (n / 3); lean = (.16 if up else .12) * (u - .25) + rng.normal(0, .02) + (cl - u) * .8; L = (np.interp(u, [0, .15, .55, .82, .94, 1], [.45, .72, .95, 1, .72, .40]) if up else np.interp(u, [0, .2, .7, 1], [.35, .55, .75, .6])) * rng.uniform(.72, 1.0) * length; t = np.linspace(0, 1, 26); X = (u + lean * t ** 1.6 * .9) * W; Y = t * min(L, .98) * Hh; wd = rng.uniform(1.0, 1.5) * W / 520 * (1.2 if up else .75)
        for j in range(25):
            r = wd * (1 - .82 * t[j]); x0, x1, y0, y1 = int(max(min(X[j], X[j + 1]) - r - 1, 0)), int(min(max(X[j], X[j + 1]) + r + 2, W)), int(max(Y[j] - r - 1, 0)), int(min(Y[j + 1] + r + 2, Hh))
            if x1 <= x0 or y1 <= y0: continue
            gx, gy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5); dx, dy = X[j + 1] - X[j], Y[j + 1] - Y[j]; tt = np.clip(((gx - X[j]) * dx + (gy - Y[j]) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1); d = np.hypot(gx - X[j] - dx * tt, gy - Y[j] - dy * tt); A[y0:y1, x0:x1] = np.maximum(A[y0:y1, x0:x1], np.clip(r + .5 - d, 0, 1))
    x = np.linspace(0, 1, W); v = np.linspace(0, 1, Hh)[:, None]; A = np.maximum(A, step(.10 if up else .05, .02, v) * np.interp(x, [0, .12, .5, .92, 1], [.2, .75, .95, .9, .3]) * (.9 if up else .45))                 # the roots together are a dark line
    A = A.reshape(S // 2, q, S, q).mean((1, 3)); A = np.clip(A * 1.25, 0, 1)[::-1]; im = np.zeros((S // 2, S, 4), F32); im[..., :3] = srgb(lin(hair)); im[..., 3] = A; return im


TEETH = [4.3, 3.4, 3.9, 3.6, 3.5, 5.0, 4.8, 5.0], [2.7, 3.0, 3.5, 3.6, 3.7, 5.4, 5.3, 5.4]                       # half widths in order, upper and lower row: middle, side, corner tooth, …


def teeth(S=512, seed=0, white='#ece3d3', gum='#b8625c'):
    """Teeth for the parts teeth, teeth_up, teeth_low (u across, v from the gum to the edge; upper row in the upper half of the picture) → dict(color, height, rough)"""
    y, x = np.mgrid[0:S, 0:S].astype(F32); x = (x + .5) / S; v = (y + .5) / S; low = v > .5; t = np.clip(np.where(low, 1 - v, v) / .49, 0, 1); X = np.abs(x - .5); f, g, i = np.zeros((S, S), F32), np.zeros((S, S), F32), np.zeros((S, S), int)
    for q, w in ((~low, TEETH[0]), (low, TEETH[1])): w = np.array(w); w = w / w.sum() / 2; e = np.concatenate([[0], np.cumsum(w)]); k = np.clip(np.searchsorted(e, X[q]) - 1, 0, len(w) - 1); i[q] = k; f[q] = (X[q] - e[k]) / w[k]; g[q] = np.minimum(f[q], 1 - f[q]) * w[k]
    gl = .36 + .09 * (2 * f - 1) ** 2 + .02 * (i % 2); tooth = step(gl - .02, gl + .03, t); gap = np.exp(-(g / .0026) ** 2) * (1 - .5 * step(.85, 1, t)); c = lin(white) * (1 - .07 * (i >= 2)[..., None] * np.array([.5, 1, 2.0])); c = c * (1 - .07 * step(.8, 1, t)[..., None] * np.array([1.6, 1.1, .4])) * (1 - .30 * gap[..., None] * np.array([.8, 1, 1.05])) * (1 - .25 * step(.55, .36, t)[..., None] * np.array([.2, .5, 1])); G = lin(gum) * (1 - .25 * (1 - t / .4).clip(0, 1))[..., None]; c = c * tooth[..., None] + G * (1 - tooth)[..., None]
    c = c * (1 - .72 * step(.20, .46, X)[..., None] * np.array([.92, 1., 1.02])) * np.where(low, .70, 1.)[..., None]          # the back teeth lie in the shade of the cheeks, the lower row in that of the upper one (it looks up into the light and would be the brighter one)
    return dict(color=srgb(c), height=(.16 * tooth * (1 - .4 * gap) * (1 - (2 * f - 1) ** 4 * .4)).astype(F32), rough=np.where(tooth > .5, .24, .35).astype(F32))


def flesh(h, k='mouth', S=512, seed=0):
    """Inside of the mouth, tongue and the pockets behind the lids → dict(color, height, rough)."""
    r = raster(k, S); P = r.P; b = lin(dict(mouth='#a8504c', tongue='#c07070', sockets='#c98a7c').get(k, '#a8504c')); n1 = fbm(P, .3, 4, seed=seed) - .5; d, _, _, _ = cells(P, .9, .8, seed + 1); c = np.tile(b, (len(P), 1)) * (1 + .5 * n1)[:, None]; hg = n1 * .2
    if k == 'tongue': top = step(-.2, .5, r.N[:, 1]); c *= (1 + .22 * np.exp(-(d / .3) ** 2) * top)[:, None]; hg = hg + .10 * np.exp(-(d / .3) ** 2) * top; mid = np.exp(-(P[:, 0] / 1.1) ** 2) * top; c *= (1 - .3 * mid)[:, None]; hg -= .5 * mid
    if k == 'mouth': c *= (.10 + .90 * step(70, 142, P[:, 2]))[:, None]
    if k == 'sockets': c *= (.35 + .65 * step(118, 137, P[:, 2]))[:, None]
    return dict(color=srgb(r.image(c)), height=r.image(hg), rough=np.full((S, S), .28, F32))
