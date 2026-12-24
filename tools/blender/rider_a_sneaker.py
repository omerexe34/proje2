"""Rider generator A, part 21: flat-pedal shoes and socks (PAINT_Shoes, one draw call per rider: upper, tongue, laces, heel loop, sole, sock).

The upper is one surface S(u, t): u runs round the shoe (0 = back of the heel, first along the outer side to the toe), t from the feather line at the sole to the edge of the opening, which
reaches down to the vamp between the two eyestays. On a fine grid of this surface every panel is a region with a border line; distance to that border and length along it give the
thickness of the panel, its rounded edge and the stitches. Sole, tongue, laces and loop are grids of their own. All in shoe space: left shoe, x = 0 at the heel, y outwards, z = 0 ground.

Mask: the four paints as everywhere; red, green and blue together = the material's own colour, which stands in the vertex colour (soles and socks; paint.js).
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
import rider_a_bake as BK, rider_a_native as NV
from rider_a_sdf import step, vnormals

BALL, LEN = .202, .300
mm = .001
# outline of the sole x y | edge of the opening x y z | first handle: up, out | second handle: out, down        (mm)
KEYS = np.array([
    (0, 0, 9.5, 0, 104, 30, 8, 1, 28), (3.5, 16.5, 14.5, 13, 102.5, 29, 7.5, 1, 27), (14, 29, 25, 24.8, 96, 25, 7, 1.5, 24), (34, 36.5, 43, 33.2, 86.5, 21, 6, 2, 19), (60, 38, 66, 36.6, 81.5, 19, 5.5, 2.5, 17), (90, 38, 90, 35, 85, 22, 5, 2, 19),
    (113, 39.7, 108.5, 29.6, 95.5, 28, 4.5, 2, 24), (131, 42, 121.5, 21.6, 104, 33, 4, 4, 26), (148, 45, 135, 18.4, 102, 34, 3.5, 8, 20), (166, 48.8, 150, 16.8, 96.5, 33, 3, 13, 13), (184, 52.2, 164.5, 15.6, 90, 31, 3, 18, 8), (205, 54.5, 178, 14.2, 84, 28, 3, 22, 5),
    (230, 53.5, 190.5, 12, 78.7, 25, 3, 28, 3), (254, 48, 199.5, 8.7, 75, 22, 2.5, 34, 2), (275, 37.5, 204.8, 4.8, 73, 20, 2, 39, 2), (290, 22.5, 207, 2, 72.3, 19, 2, 42, 2), (298.5, 4, 207.6, -.5, 72, 19, 2, 43, 2), (299.5, -15, 207, -3, 72.2, 19, 2, 42, 2),
    (290, -32, 205, -6.5, 72.8, 20, 2, 39, 2), (273, -44, 200, -11, 74.8, 22, 2.5, 34, 2), (250, -50, 191, -14.8, 78.6, 25, 3, 28, 3), (225, -51, 179, -17.2, 84, 29, 3, 22, 5), (200, -48, 165.5, -18.6, 90, 32, 3, 17, 8), (175, -42, 150.5, -19.8, 96.5, 35, 3, 12, 13),
    (152, -37, 135.5, -21, 102.4, 37, 3.5, 7, 20), (131, -33.6, 121.5, -24, 104.6, 36, 4, 3.5, 27), (110, -32.6, 108, -30.8, 96.5, 30, 4.5, 2, 24), (88, -33.2, 89, -34.4, 87.5, 23, 5, 2, 20), (60, -35, 65, -35.4, 84, 20, 5.5, 2.5, 18), (34, -34.5, 42, -32.2, 88, 22, 6, 2, 20),
    (14, -28, 24.5, -24, 96.5, 25, 7, 1.5, 24), (3.5, -16, 14.3, -12.5, 102.5, 29, 7.5, 1, 27)], float)
NU, NT = 1440, 300
srgb = lambda *c: np.where((q := np.array(c) / 255) < .04045, q / 12.92, ((q + .055) / 1.055) ** 2.4)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
sm = lambda a, b, x: step(a, b, np.asarray(x, float))
smin = lambda a, b, k: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)
smax = lambda a, b, k: -smin(-a, -b, k)


def lift(x): return .012 * np.clip((x - .205) / .095, 0, 1.2) ** 2 + .0035 * np.clip((.022 - x) / .022, 0, 1) ** 2


def quads(nu, nv, flip=False, wrap=False):
    I = np.arange(nu * nv).reshape(nu, nv); I = np.vstack([I, I[:1]]) if wrap else I; Q = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4); return Q[:, ::-1] if flip else Q


def gridn(P, wrap=False, flip=False):
    """Normals of a grid (nu, nv, 3) that face the same way as its quads."""
    d = lambda a, ax: np.concatenate([a.take([1], ax) - a.take([0], ax), a.take(range(2, a.shape[ax]), ax) - a.take(range(0, a.shape[ax] - 2), ax), a.take([-1], ax) - a.take([-2], ax)], ax)
    du = np.roll(P, -1, 0) - np.roll(P, 1, 0) if wrap else d(P, 0); n = unit(np.cross(d(P, 1), du)); return -n if flip else n


def along(P): return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def noise(P, f, seed=0):
    """Smooth value noise, about -1..1, f waves per metre."""
    q = np.asarray(P, float) * f; i = np.floor(q).astype(np.int64); u = q - i; u = u * u * (3 - 2 * u); o = 0
    for c in np.ndindex(*(2,) * q.shape[1]):
        j = i + np.array(c); h = seed * 1013 + 7
        for k in range(q.shape[1]): h = (h ^ (j[:, k] * (374761393, 668265263, 2147483647 // 3)[k])) * 1274126177 & 0x7fffffff
        o = o + np.prod(np.where(np.array(c), u, 1 - u), 1) * ((h >> 7) % 4096 / 2047.5 - 1)
    return o


class Upper:
    def __init__(s, o):
        K = KEYS * mm; K[:, 1] *= o.get('width', 1); K[:, 3] *= o.get('width', 1); up = o.get('mid', 0.0)
        if up: a = np.exp(-((K[:, 2] - .055) / .050) ** 4) * (K[:, 2] < .1205); K[:, 4] += up * a; K[:, 8] += up * .25 * a
        s.o = o; s.wall = o.get('wall', .029); cl = np.vstack([K, K[:1]]); d = along(cl[:, :2]); s.L = d[-1]; s.k = d / d[-1]; s.sp = CubicSpline(s.k, cl, bc_type='periodic'); u = np.arange(NU + 1) / NU
        A, M1, M2, C = s.nets(u); t = np.linspace(0, 1, NT)[None, :, None]; S = (1 - t) ** 3 * A[:, None] + 3 * (1 - t) ** 2 * t * M1[:, None] + 3 * (1 - t) * t ** 2 * M2[:, None] + t ** 3 * C[:, None]; w = np.concatenate([np.zeros((NU + 1, 1)), np.cumsum(np.linalg.norm(np.diff(S, axis=1), axis=2), 1)], 1); s.W = w[:, -1]
        s.w, s.c = w, w[:, -1:] - w; pad = s.pad(u)[:, None]; N = gridn(S); soft = pad * .0030 * np.sin(np.pi * np.clip((s.c - .0005) / .0185, 0, 1)) ** 1.4; S = S + N * soft[..., None]
        x = S[..., 0]; S[..., 2] += lift(x); s.S = S; s.x, s.y, s.z = (S[..., i] for i in range(3)); N = gridn(S); N[0] = N[-1] = unit(N[0] + N[-1]); s.N = N; s.u = np.broadcast_to(u[:, None], s.x.shape); s.out = np.sign(s.y + .002); s.C = S[:, -1]; m = np.linalg.norm(np.diff(S[:, 110], axis=0), axis=1); s.a = np.broadcast_to(np.concatenate([[0], np.cumsum(m)])[:, None], s.x.shape); s.kd = {}
        s.x0 = K[:, 0].max()

    def outline(s, u):
        q = s.sp(u % 1); d = s.sp(u % 1, 1)[:, :2]; n = unit(np.stack([-d[:, 1], d[:, 0]], 1)); return q, n

    def nets(s, u):
        q, n = s.outline(u); n3 = np.column_stack([n, 0 * u]); z = np.array([0, 0, 1.]); A = np.column_stack([q[:, :2], 0 * u + s.wall - .003]) - n3 * .0040; C = q[:, 2:5]; return A, A + z * q[:, 5:6] + n3 * q[:, 6:7], C + n3 * q[:, 7:8] - z * q[:, 8:9], C

    def pad(s, u):
        """1 round the ankle, 0 at the throat."""
        k = s.k; u = u % 1; return np.clip(sm(k[7] + .004, k[6] + .006, u) + sm(k[25] - .004, k[26] - .006, u), 0, 1)

    def at(s, f, u, t):
        """Values of a fine grid at u, t."""
        q = np.stack([np.clip(u, 0, 1) * NU, np.clip(t, 0, 1) * (NT - 1)]); return map_coordinates(f, q, order=1, mode='nearest') if f.ndim == 2 else np.stack([map_coordinates(f[..., i], q, order=1, mode='nearest') for i in range(f.shape[2])], -1)

    def edge(s, F, reach=.016):
        """Signed distance on the surface to the line F = 0 (inside positive) and the length along it."""
        from skimage.measure import find_contours
        G = s.S.reshape(-1, 3); pts, al, off = [], [], 0
        for c in find_contours(F, 0.0):
            if len(c) < 10: continue
            P = s.at(s.S, c[:, 0] / NU, c[:, 1] / (NT - 1)); L = along(P); q = np.arange(0, L[-1], .00025); pts.append(np.stack([np.interp(q, L, P[:, k]) for k in range(3)], 1)); al.append(q + off); off += L[-1] + .01
        if not pts: return np.where(F > 0, reach, -reach), 0 * F
        kd = cKDTree(np.concatenate(pts)); al = np.concatenate(al); d, i = kd.query(G, distance_upper_bound=reach, workers=2); ok = np.isfinite(d); d = np.where(ok, d, reach); a = np.zeros(len(G)); a[ok] = al[i[ok]]; return np.where(F > 0, 1, -1) * d.reshape(F.shape), a.reshape(F.shape)


# ---- grids ------------------------------------------------------------------------------------------------------------------------
class Part:
    """One grid (nu, nv) of vertices: uv in metres (or None: Blender unfolds it), par: two numbers per vertex for the drawing, scale: density of the picture, own: colour for areas in the material's own colour."""
    def __init__(s, name, P, uv=None, par=None, N=None, flip=False, wrap=False, scale=1.0, own=(1, 1, 1), like=None, solid=True):
        s.name = name; nu, nv = P.shape[:2]; s.V = P.reshape(-1, 3); s.F = quads(nu, nv, flip, wrap); s.N = (gridn(P, wrap, flip) if N is None else N).reshape(-1, 3); s.scale, s.like, s.solid = scale, like, solid
        s.uv = None if uv is None else uv.reshape(-1, 2) * scale; s.par = (np.stack(np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing='ij'), -1) if par is None else par).reshape(-1, 2).astype(float); own = np.asarray(own, float); s.own = np.broadcast_to(own, (nu, nv, 3)).reshape(-1, 3) if own.ndim < 3 else own.reshape(-1, 3)


def ribbon(name, path, up, width, thick, closed=False, n=None, **kw):
    """Flat band along a path (n, 3); up: direction of its face per point. The band has a face with a crown and two edges, closed: also a back."""
    path = np.asarray(path, float); L = along(path); m = n or max(3, int(L[-1] / .007) + 1); q = np.linspace(0, L[-1], m); f = (PchipInterpolator(L, path, axis=0)); P = f(q); T = unit(gridt(P)); U = np.stack([np.interp(q, L, np.asarray(up, float)[:, k]) for k in range(3)], 1); U = unit(U - T * (U * T).sum(1, keepdims=True)); B = np.cross(T, U); w = np.interp(q / L[-1], np.linspace(0, 1, len(np.atleast_1d(width))), np.atleast_1d(width)) if np.ndim(width) else np.full(m, width)
    cs = [(-.5, -.5), (-.46, .30), (-.22, .5), (.22, .5), (.46, .30), (.5, -.5)] + ([(-.5, -.5)] if closed else []); G = np.stack([P + B * (a * w)[:, None] + U * (b * thick) for a, b in cs], 1); v = along(np.array([(a * float(np.mean(w)), b * thick) for a, b in cs])); uv = np.stack(np.meshgrid(q, v, indexing='ij'), -1)
    nr = np.stack([unit(B * a * .9 + U * b) for a, b in [(-1, -.1), (-.8, .7), (-.15, 1), (.15, 1), (.8, .7), (1, -.1)] + ([(-.2, -1)] if closed else [])], 1); par = np.stack(np.meshgrid(q, v - v[len(cs) // 2 if not closed else 3] + (v[3] - v[2]) / 2, indexing='ij'), -1); return Part(name, G, uv, par, nr, flip=False, **kw)


def gridt(P): return np.vstack([P[1:2] - P[:1], P[2:] - P[:-2], P[-1:] - P[-2:-1]])


def columns(U, n):
    q = np.arange(4000) / 4000; k = U.k; g = lambda c, w: np.exp(-(((q - c + .5) % 1 - .5) / w) ** 2); d = 1 + .9 * g(0, .055) + .7 * g(k[16], .085) + .8 * g(k[7], .02) + .8 * g(k[25], .02); c = np.concatenate([[0], np.cumsum(d)]); return np.interp(np.arange(n + 1) / n * c[-1], c, np.arange(4001) / 4000)


def upper_parts(U, n=60, rows=(0, .09, .22, .36, .50, .63, .75, .86, .94, 1.0)):
    c = columns(U, n); uu, tt = np.meshgrid(c, rows, indexing='ij'); P = U.at(U.S, uu.ravel(), tt.ravel()).reshape(len(c), -1, 3); N = unit(U.at(U.N, uu.ravel(), tt.ravel())).reshape(P.shape); out = [Part('upper', P, None, np.stack([uu, tt], -1), N)]
    # the rolled edge of the opening and the lining behind it
    q, nr = U.outline(c); n3 = np.column_stack([nr, 0 * c]); n3 = unit(gaussian_filter1d(n3[:-1], .8, axis=0, mode='wrap')); n3 = np.vstack([n3, n3[:1]]); pad = U.pad(c)[:, None]; C = P[:, -1]; z = np.array([0, 0, 1.]); inw = -n3
    wide = [(.0018, .0020), (.0052, .0031), (.0086, .0014), (.0103, -.0050), (.0102, -.0150), (.0090, -.0270)]; slim = [(.0007, .0004), (.0015, -.0004), (.0016, -.0020), (.0004, -.0034), (-.0030, -.0040), (-.0080, -.0043)]; R = [C] + [C + inw * (a * pad + a2 * (1 - pad)) + z * (b * pad + b2 * (1 - pad)) for (a, b), (a2, b2) in zip(wide, slim)]; R = np.stack(R, 1); s = along(C); v = np.concatenate([np.zeros((len(c), 1)), np.cumsum(np.linalg.norm(np.diff(R, axis=1), axis=2), 1)], 1); Nr = gridn(R); Nr[:, 0] = unit(Nr[:, 0] + N[:, -1]); e = Nr[0] + Nr[-1]; Nr[0] = Nr[-1] = unit(e); out[0].N = out[0].N.reshape(P.shape); out[0].N[:, -1] = Nr[:, 0]; out[0].N = out[0].N.reshape(-1, 3)
    cut = [0, len(c) // 5, len(c) // 2, 4 * len(c) // 5, len(c) - 1]
    for a, b in zip(cut[:-1], cut[1:]): r = slice(a, b + 1); out.append(Part('rim', R[r], np.stack([np.broadcast_to(s[r, None], v[r].shape), v[r]], -1), np.stack([np.broadcast_to(s[r, None], v[r].shape), v[r] * 1.0], -1), Nr[r], scale=.62))
    return out, c


def sole_parts(U, c, col_mid, col_out, line=.0096, lugs=True):
    """Side wall (upper band and tread band, each in its own colour), lugs round the edge, the plate between them."""
    q, nr = U.outline(c); O = q[:, :2]; H = U.wall; s = along(np.column_stack([O, 0 * c])); toe = sm(.235, .285, O[:, 0]); heel = sm(.040, .008, O[:, 0]); out = []; ring = lambda z, o: np.column_stack([O + nr * np.broadcast_to(o, c.shape)[:, None], np.broadcast_to(z, c.shape) + lift(O[:, 0])])
    def band(name, prof, own, **kw):
        G = np.stack([ring(z, o) for z, o in prof], 1); v = np.concatenate([np.zeros((len(c), 1)), np.cumsum(np.linalg.norm(np.diff(G, axis=1), axis=2), 1)], 1).mean(0); N = gridn(G, flip=True); N[0] = N[-1] = unit(N[0] + N[-1]); z_ = np.array([z for z, _ in prof], float); cut = [0, len(c) // 4, len(c) // 2, 3 * len(c) // 4, len(c) - 1]
        for a, b in zip(cut[:-1], cut[1:]): r = slice(a, b + 1); X = np.broadcast_to(s[r, None], (b + 1 - a, len(prof))); out.append(Part(name, G[r], np.stack([X, np.broadcast_to(v, X.shape)], -1), np.stack([X, np.broadcast_to(z_, X.shape)], -1), N[r], flip=True, own=own, **kw))
    fl = .0016; band('wall', [(H - .0040, -.0062), (H - .0006, -.0046), (H, -.0030), (H - .0008, -.0010), (H - .0034, 0.0), (.5 * (H + line), .0007), (line, .0010)], col_mid); band('tread', [(line, .0006), (line - .0012, .0015), (.0060, fl), (.0042, fl)], col_out)
    # lugs: one block per column, 14 mm deep; between them one looks at the plate
    if lugs:
        first = None
        for i in range(len(c) - 1):
            a, b = c[i] + (c[i + 1] - c[i]) * .13, c[i] + (c[i + 1] - c[i]) * .87; uu = np.array([a, a, b, b]); q2, n2 = U.outline(uu); o = [-.013, fl, fl, -.013]; XY = q2[:, :2] + n2 * np.array(o)[:, None]; z = lift(XY[:, 0]); T_ = np.column_stack([XY, z + .0043]); B_ = np.column_stack([XY + n2 * np.array([.0008, -.0006, -.0006, .0008])[:, None], z]); X = np.concatenate([T_, B_]); F = np.array([[1, 2, 6, 5], [0, 1, 5, 4], [2, 3, 7, 6], [4, 5, 6, 7]]); cen = X.mean(0)
            V = X[F].reshape(-1, 3); fn = unit(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])); sg = np.sign(((X[F].mean(1) - cen) * fn).sum(1)); p = Part.__new__(Part); p.name = 'lug'; p.F = np.arange(16).reshape(4, 4); p.F[sg < 0] = p.F[sg < 0][:, ::-1]; p.V = V; p.N = np.repeat(fn * sg[:, None], 4, 0); p.scale = .6; p.solid = True; p.own = np.broadcast_to(np.asarray(col_out, float), (16, 3)); w_, d_, h_ = .0095, .014, .0043
            p.uv = np.array([[0, h_], [w_, h_], [w_, 0], [0, 0], [-d_, h_], [0, h_], [0, 0], [-d_, 0], [w_, h_], [w_ + d_, h_], [w_ + d_, 0], [w_, 0], [0, -d_], [0, 0], [w_, 0], [w_, -d_]]) * .6; p.par = np.tile([[0, 0], [0, 1], [1, 1], [1, 0]], (4, 1)).astype(float); p.like = first; first = p if first is None else first; out.append(p)
    # the plate: rings towards the middle line
    k = np.array([1, .97, .72, .40, .06]); m = np.array([np.interp(O[:, 0], [0, .30], [.022, .276]), np.interp(O[:, 0], [0, .1, .2, .3], [0, .003, .003, -.006])]).T; G = np.stack([np.column_stack([m + (O - m) * a - nr * (.0035 if i else -.0006), .0040 + lift((m + (O - m) * a)[:, 0])]) for i, a in enumerate(k)], 1); N = np.broadcast_to([0, 0, -1.], G.shape); out.append(Part('plate', G, G[..., :2] * [1, -1], G[..., :2], N, scale=.50, own=np.asarray(col_out) * .8, flip=True)); return out


def tongue_part(U, more=0.0):
    c = np.array([(216, 63), (203, 68.3), (190, 72.8), (176, 78.6), (161, 85.6), (146, 93.4), (132, 102), (120.5, 111.5), (112, 121), (106.5, 129), (103.5, 132), (99.5, 131), (100.5, 123), (107, 111), (116, 101)]) * mm; hw = np.array([16, 19.5, 22.5, 25, 26.5, 28, 29.5, 31, 31.5, 29.5, 28.5, 28, 28.5, 27.5, 26.5]) * mm; dr = np.array([4, 5, 6, 7.5, 8.5, 9.5, 10.5, 11, 11, 10.5, 10.5, 10.5, 10.5, 10, 9]) * mm; k = np.clip((np.arange(15) - 6) / 3, 0, 1); k[12:] = [1, .7, .3]; c = c + np.outer(k, [-.35 * more, more])
    f = CubicSpline(np.arange(15), np.column_stack([c, hw, dr])); r = np.concatenate([np.linspace(0, 8, 13), [8.6, 9.1, 9.6, 10, 10.5, 11, 12, 13, 14]]); q = f(r); d = f(r, 1)[:, :2]; n = unit(np.stack([d[:, 1], -d[:, 0]], 1)); v = np.array([-1.0, -.99, -.86, -.58, -.28, 0, .28, .58, .86, .99, 1.0]); dn = np.array([-.0042, -.0008, 0, 0, 0, 0, 0, 0, 0, -.0008, -.0042]); G = np.stack([np.column_stack([q[:, 0] + n[:, 0] * (dn[j] * (r < 9.2) - q[:, 3] * a * a), np.interp(q[:, 0], [.10, .216], [-.0015, -.002]) + a * q[:, 2], q[:, 1] + n[:, 1] * (dn[j] * (r < 9.2) - q[:, 3] * a * a)]) for j, a in enumerate(v)], 1)
    L = along(q[:, :2]); W = np.concatenate([np.zeros((len(r), 1)), np.cumsum(np.linalg.norm(np.diff(G, axis=1), axis=2), 1)], 1); W -= W[:, 5:6]; uv = np.stack([np.broadcast_to(L[:, None], W.shape), W], -1); return Part('tongue', G, uv, uv, flip=False, scale=.9), f


def lace_parts(U, tf, o):
    """Eyelets, crossing laces that come up through them, a bow whose ends are tucked in."""
    C = U.C; n = o.get('eyelets', 6); k = U.k; ue = np.linspace(0, 1, NU + 1); xs = np.linspace(.1945, .1275, n); E = []; w, th = o.get('lace', (.0072, .0014))
    for lo, hi in ((k[7], k[14]), (k[18], k[25])):
        m = np.flatnonzero((ue > lo) & (ue < hi)); row = []
        for x in xs: i = m[np.argmin(np.abs(C[m, 0] - x))]; j = int(np.argmin(np.abs(U.c[i] - .0088))); row.append((U.S[i, j], U.N[i, j], C[i], i / NU, j / (NT - 1)))
        E.append(row)
    tt = np.linspace(2, 9, 200); cl = tf(tt)
    def mid(x, up): i = np.argmin(np.abs(cl[:, 0] - x)); d = tf(tt[i], 1)[:2]; nn = unit(np.array([d[1], -d[0]])[None])[0]; return np.array([cl[i, 0], -.0018, cl[i, 1]]) + np.array([nn[0], 0, nn[1]]) * up, np.array([nn[0], 0, nn[1]])
    out = []; kw = dict(own=(1, 1, 1)); z = np.array([0, 0, 1.])
    def lace(a, b, up, under=True):
        (Pa, Na, Ca, *_), (Pb, Nb, Cb, *_) = a, b; m, nm = mid((Ca[0] + Cb[0]) / 2, up); e = unit((Cb - Ca)[None])[0]; end = [Cb - e * .0030 + nm * -.0010, Cb + e * .0050 - nm * .0052] if under else [Cb + Nb * .0034, Pb + Nb * .0024, Pb - Nb * .0020 + e * .0012]
        q1, q2 = Ca + (m - Ca) * .5 + nm * .0010, m + (end[0] - m) * .5 + nm * .0006; pts = [Pa - Na * .0020 - e * .0012, Pa + Na * .0024, Ca + Na * .0034, q1, m, q2, *end]; ups = [Na, Na, unit((Na + nm)[None])[0], nm, nm, nm] + ([nm, nm] if under else [unit((Nb + nm)[None])[0], Nb, Nb]); out.append(ribbon('lace', pts, ups, w, th, n=9, **kw))
    lace(E[0][0], E[1][0], .0018, False)
    for i in range(n - 1): lace(E[0][i], E[1][i + 1], .0016); lace(E[1][i], E[0][i + 1], .0032)
    # bow: knot over the last eyelets, two loops that lie down beside the tongue, two ends under the lowest crossing
    K, nk = mid(xs[-1] - .0065, .0040); f = np.array([-nk[2], 0, nk[0]])                                       # f: up the tongue
    for sg, i in ((1, 0), (-1, 1)):
        y = np.array([0, sg, 0.]); Pe, Ne = E[i][-1][0], E[i][-1][1]; out.append(ribbon('lace', [Pe - Ne * .0020, Pe + Ne * .0024, E[i][-1][2] + Ne * .0034, K - y * .001 + nk * .0002], [Ne, Ne, unit((Ne + nk)[None])[0], nk], w, th, n=6, **kw))
        fw = -f; loop = [K, K + y * .013 + nk * .0035 + fw * .001, K + y * .027 - nk * .0010 + fw * .007, K + y * .0375 - nk * .0100 + fw * .0170, K + y * .0400 - nk * .0145 + fw * .0240, K + y * .0360 - nk * .0135 + fw * .0225, K + y * .025 - nk * .0040 + fw * .0130, K + y * .012 + nk * .0002 + fw * .005, K - nk * .001]; e1 = unit((nk + y * .45)[None])[0]; out.append(ribbon('lace', loop, [nk, nk, e1, e1, unit((y + nk * .2)[None])[0], -e1, -e1, -nk, -nk], w, th, closed=True, n=17, **kw))
        end = [K - nk * .0005, K + y * .008 + nk * .0012 - fw * -.004, K + y * .0165 + fw * .015 - nk * .0008, K + y * .0205 + fw * .030 - nk * .0025, K + y * .0215 + fw * .043 - nk * .0040]; out.append(ribbon('lace', end, [nk, nk, e1, e1, e1], np.r_[np.full(8, w), .0035, .0032], th, n=9, **kw))
    out.append(ribbon('lace', [K - f * .0052 - nk * .003, K - f * .0050 + nk * .0010, K + nk * .0030, K + f * .0050 + nk * .0010, K + f * .0052 - nk * .003], [-f, unit((nk - f)[None])[0], nk, unit((nk + f)[None])[0], f], .0095, .002, n=7, **kw)); return out, E


def loop_part(U, w=.0125, h=.0095, out=.0):
    """Pull loop at the heel; out: how far the panels stand out there."""
    i = 0; Pt = U.C[0]; z0 = Pt[2]; j = int(np.argmin(np.abs(U.z[0] - (z0 - .034)))); a = U.S[0, j] + U.N[0, j] * (out + .0006); j2 = int(np.argmin(np.abs(U.z[0] - (z0 - .012)))); b = U.S[0, j2] + U.N[0, j2] * (out + .0009); p = np.array([a - U.N[0, j] * .0035, a, (a + b) / 2 + [-.0004, 0, 0], b, Pt + [-.0030, 0, .004], Pt + [-.0010, 0, h * .85], Pt + [.0042, 0, h * 1.12], Pt + [.0092, 0, h * .80], Pt + [.0112, 0, .001], Pt + [.0110, 0, -.014]]); up = np.array([[-1, 0, -.3], [-1, 0, 0], [-1, 0, 0], [-1, 0, 0], [-1, 0, .1], [-.9, 0, .5], [0, 0, 1], [.9, 0, .4], [1, 0, 0], [1, 0, 0]], float); return ribbon('loop', p, up, w, .0017, closed=True, n=22)


# ---- drawing ------------------------------------------------------------------------------------------------------------------------
PAINT = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float); OWN = 4
col_ = lambda c: PAINT[c] if np.ndim(c) == 0 else np.asarray(c, float)


class Coat:
    """What lies on the texels of one part: height of the panels, relief of the material, paint, roughness, metal, shade."""
    def __init__(s, n, col, rough, px, tex=0.0): s.lvl = np.zeros(n); s.tx = np.zeros(n) + tex; s.m = np.tile(col_(col), (n, 1)).astype(float); s.r = np.full(n, float(rough)); s.me = np.zeros(n); s.ao = np.ones(n); s.px = px

    def tint(s, a, col, rough=None, metal=None):
        a = np.clip(a, 0, 1); s.m = s.m * (1 - a[:, None]) + col_(col) * a[:, None]
        if rough is not None: s.r = s.r * (1 - a) + rough * a
        if metal is not None: s.me = s.me * (1 - a) + metal * a

    def cover(s, sd): return np.clip(sd / s.px + .5, 0, 1)

    def lay(s, sd, al=None, thick=.0012, bevel=.0010, col=None, rough=None, tex=0.0, puff=0.0, stitch=(), thread=3, shade=.55, pitch=.0034):
        """A panel on top of everything so far. sd: signed distance to its border; stitch: rows of stitches at these distances from the border."""
        a = s.cover(sd); b = np.clip(sd / bevel, 0, 1); s.ao *= 1 - shade * np.exp(np.minimum(sd, 0) / .0011) * (sd <= 0) - .25 * shade * np.exp(-np.maximum(sd, 0) / .0005) * (sd > 0); s.tx = s.tx * (1 - a) + a * tex; s.lvl = s.lvl + thick * np.sqrt(1 - (1 - b) ** 2)
        if puff: s.lvl = s.lvl + puff * (1 - np.exp(-np.maximum(sd - (max(stitch) if len(stitch) else 0), 0) / .0035))
        if col is not None: s.tint(a, col, rough)
        elif rough is not None: s.r = s.r * (1 - a) + rough * a
        for o in stitch: s.sew(sd - o, al, thread, pitch)

    def sew(s, d, al, thread=3, pitch=.0034, wide=.00052, gate=None):
        """One row of stitches along the line d = 0."""
        near = np.abs(d) < .003; near = near if gate is None else near & gate
        if not near.any(): return
        i = np.flatnonzero(near); d, f = d[i], (al[i] / pitch) % 1 - .5; q = (d / wide) ** 2 + (f / .40) ** 2; s.tx[i] = s.tx[i] * (1 - np.exp(-(d / .0011) ** 2)) - .00040 * np.exp(-(d / .0010) ** 2) + .00062 * np.sqrt(np.clip(1 - q, 0, 1)); s.ao[i] *= 1 - .35 * np.exp(-(d / .0010) ** 2) * (q > 1); a = np.clip((1 - q) * 2.2, 0, 1); s.m[i] = s.m[i] * (1 - a[:, None]) + col_(thread) * a[:, None]; s.r[i] = s.r[i] * (1 - a) + .72 * a

    def holes(s, a, b, inside, r=.0011, pitch=.0052, deep=.0009, col=None, hexa=True):
        """A field of punched holes where `inside` (distance to the edge of the field) is positive."""
        ph = pitch * (.866 if hexa else 1); k = np.round(b / ph); aa = a + (pitch / 2) * (k % 2) * hexa; i = np.round(aa / pitch); d = np.hypot(aa - i * pitch, b - k * ph); ok = inside > r * 1.6; c = np.clip((r - d) / .00035 + .5, 0, 1) * ok; s.tx = s.tx - deep * np.clip((r + .0002 - d) / .0005, 0, 1) * ok + .00016 * np.exp(-((d - r - .0004) / .0004) ** 2) * ok; s.ao *= 1 - .82 * c; s.r = np.maximum(s.r, c); return c


def knit(a, b, p=.0024, h=.00030):
    """Engineered mesh: rows of small openings, every second one set off."""
    k = np.round(b / p); u = a / p + .5 * (k % 2); return h * (np.minimum(np.abs(u - np.round(u)) * 2, 1) ** .8 * .6 + .4 * np.abs(b / p - k) * 2) , np.hypot((u - np.round(u)) * 1.0, (b / p - k) * 1.3) < .30


def line_d(x, w, x0, x1, W): return x - (x0 + (x1 - x0) * w / W)


# riders: paint numbers 0 main, 1 second, 2 accent, 3 detail
STYLES = dict(
    kaan=dict(shape=dict(width=1.0, eyelets=6, wall=.030), upper='race', sole='cup', mid=srgb(232, 231, 226), out=srgb(34, 36, 39), sock=('own', srgb(236, 236, 232), [(.1135, .1185, 1), (.1208, .1258, 0)]), loop=2, lining=1),
    defne=dict(shape=dict(width=.955, eyelets=6, wall=.0275, lace=(.0064, .0013)), upper='cage', sole='eva', mid=srgb(233, 232, 228), out=srgb(186, 133, 82), sock=('own', srgb(30, 32, 36), [(.1130, .1175, 2), (.1196, .1211, 0)]), loop=2, lining=1),
    baran=dict(shape=dict(width=1.05, eyelets=6, wall=.0320, mid=.015, lace=(.0082, .0017)), upper='trail', sole='lug', mid=srgb(190, 142, 92), out=srgb(112, 74, 45), sock=('own', srgb(224, 214, 192), [(.1190, .1250, 1), (.1285, .1345, 2), (.1380, .1395, 1)]), loop=3, lining=1),
    deniz=dict(shape=dict(width=1.0, eyelets=6, wall=.0300, lace=(.0080, .0015)), upper='skate', sole='vulc', mid=srgb(236, 234, 226), out=srgb(178, 122, 72), sock=('own', srgb(238, 238, 234), [(.1135, .1165, 2), (.1195, .1225, 2)]), loop=2, lining=0))


def draw_upper(U, st, u, t, P, px):
    """Panels of the upper on the texels (u, t)."""
    g = lambda f: U.at(f, u, t); x, y, w, c, a = (g(f) for f in (U.x, U.y, U.w, U.c, U.a)); X, Y, W_, C_, T = U.x / mm, U.y / mm, U.w / mm, U.c / mm, U.w / np.maximum(U.W[:, None], 1e-6); kind = st['upper']; full = np.broadcast_to(U.W[:, None], U.x.shape) / mm; lat = U.out
    def field(F): sd, al = U.edge(F); return g(sd), g(al)
    toe = lambda h0, h1, x0=196, x1=224: h0 + (h1[0] - h0) * sm(x0, x1, X) + (h1[1] - h1[0]) * sm(234, 290, X)
    throat = np.where((U.u > U.k[7] - .004) & (U.u < U.k[25] + .004), 1., 0.)
    # creases where the ball of the foot bends
    crease = sum(-.00075 * k_ * np.exp(-((x - (.2065 + .0095 * i) - .16 * np.abs(y + .002) ** 1.25 - .0012 * np.sin(y * 210 + i * 2.1)) / .0019) ** 2) * np.exp(-((y + .002) / .040) ** 4) * sm(.016, .030, w) for i, k_ in enumerate((.7, 1.0, .8, .45)))
    gr = noise(P, 420, 3) * .5 + noise(P, 900, 5) * .35                                               # fine nap of suede
    if kind == 'race':                                                                              # low race shoe: perforated synthetic, a welded frame, slash on the side
        q = Coat(len(u), 0, .66, px); q.lvl += crease
        side = field(np.minimum(np.minimum(17 + .02 * full - np.abs(W_ - (.50 * full - 1)), X - 84), 236 - X)); q.holes(a, w, side[0], .00115, .0050)
        sl = X - (118 + .62 * W_); fr = field(np.minimum(np.minimum(sl, (25 - .13 * W_) - sl), 62 - W_)); q.lay(*fr, thick=.0009, col=2, rough=.52, stitch=(.0021,), thread=1, shade=.5); sl2 = X - (150 + .62 * W_); f2 = field(np.minimum(np.minimum(sl2, (9 - .06 * W_) - sl2), 60 - W_)); q.lay(*f2, thick=.0007, col=1, rough=.5, shade=.45)
        eye = np.minimum(19 - C_, X - 113 + .25 * np.maximum(C_ - 10, 0)); arm = 9 - np.abs(X - (178 + 26 * (1 - T))) ; q.lay(*field(np.where(throat > 0, smax(eye, np.minimum(arm, 50 * T), 7), -9)), thick=.0015, col=1, rough=.60, stitch=(.0022, .0046), thread=3, puff=.0002)
        q.lay(*field(toe(-7, (8, 25)) - W_), thick=.0021, bevel=.0016, col=1, rough=.48, stitch=(), shade=.75); b = field(toe(-9, (3, 17)) - W_)[0]; q.tx += .0005 * np.clip(b / .0006, 0, 1) - .0005 * np.exp(-(b / .0007) ** 2) - .00045 * (np.exp(-((w - .0055) / .0006) ** 2) + np.exp(-((w - .0095) / .0006) ** 2)) * np.clip(b / .002, 0, 1)
        q.lay(*field(np.minimum(70 - .55 * W_ + 7 * np.sin(W_ / 13.) - X, 200 - W_)), thick=.0016, bevel=.0013, col=1, rough=.54, stitch=(.0022,), thread=3, puff=.0003)
        ins = field(np.minimum(49 - .52 * W_ + 5 * np.sin(W_ / 13.) - X, np.minimum(W_ - 9, 47 - W_)))[0]; q.tx += .0007 * np.clip(ins / .0009, 0, 1); q.tint(q.cover(ins), 2, .5); k = np.sin((w - .55 * a * np.sign(y)) * 6283 / 4.4); q.tx -= .0004 * (k > .55) * q.cover(ins - .0015)
        q.lay(*field(np.where(throat > 0, -9, np.minimum(13.5 - C_, 109 - X))), thick=.0004, col=1, rough=.92, tex=.00010 * gr, stitch=(), shade=.6); strip = 8.2
    elif kind == 'cage':                                                                              # light shoe: knitted mesh, thin welded cage from the eyelets to the sole, moulded heel cup
        kn, op = knit(a, w); q = Coat(len(u), 0, .93, px, kn); q.ao *= np.where(op, .62, 1); q.lvl += crease; q.tint(.55 * op, 1)
        F = np.full(U.x.shape, -9.)
        for i, (x0, x1) in enumerate(((112, 121.5), (131, 134), (150, 147), (169, 160), (188, 172))): F = np.maximum(F, 2.3 + 1.6 * (1 - T) - np.abs(line_d(X, W_, x0, x1, full)) * .92)
        F = np.maximum(F, np.minimum(9.5 - np.abs(W_ - (3 + 2.5 * np.sin(X / 19.))), 206 - X)); F = np.where((X < 104) | (X > 212), -9, F); q.lay(*field(F), thick=.0009, bevel=.0008, col=1, rough=.46, shade=.6)
        q.lay(*field(np.where(throat > 0, np.minimum(15.5 - C_, X - 115), -9)), thick=.0013, col=1, rough=.58, stitch=(.0020,), thread=2)
        q.lay(*field(toe(-8, (6, 21)) - W_), thick=.0020, bevel=.0018, col=1, rough=.50, shade=.75); q.tx -= .00045 * np.exp(-((w - .0125) / .0006) ** 2) * sm(.250, .262, x)
        hc = field(np.minimum(64 - .42 * W_ + 9 * np.sin(W_ / 17. + .4) - X, 58 - .10 * X - W_)); q.lay(*hc, thick=.0020, bevel=.0017, col=1, rough=.46, shade=.7)
        for i in range(4): k = w - (.010 + .0095 * i) - .16 * x; q.tint(q.cover(.0011 - np.abs(k)) * q.cover(hc[0] - .005 - .002 * i), 2, .5); q.tx -= .0004 * np.exp(-(k / .0013) ** 2) * q.cover(hc[0] - .004 - .002 * i)
        q.lay(*field(np.where(throat > 0, -9, np.minimum(12.5 - C_, 108 - X))), thick=.0004, col=0, rough=.94, tex=kn * .6, shade=.6); strip = 6.5
    elif kind == 'trail':                                                                             # sturdy suede shoe, higher at the ankle: heavy panels, double seams, rubber rand
        q = Coat(len(u), 0, .93, px, .00005 * gr); q.lvl += crease; q.holes(a, w, field(np.minimum(np.minimum(X - 214, 246 - X), 13 - np.abs(W_ - .66 * full)))[0], .0012, .0062)
        qu = field(np.minimum(206 - .95 * np.maximum(full - W_ - 12, 0) * .75 - X, 400 - X)); q.lay(*qu, thick=.0013, col=0, rough=.93, tex=.00005 * gr, stitch=(.0024, .0052), thread=2, puff=.0004, pitch=.0040)
        q.lay(*field(np.where(throat > 0, np.minimum(21 - C_ + 6 * np.sin(X / 9.), X - 111), -9)), thick=.0016, col=1, rough=.86, tex=.00005 * gr, stitch=(.0024, .0052), thread=2, puff=.0003, pitch=.0040)
        q.lay(*field(X - (249 - (np.abs(Y + 4) / 6.6) ** 2 * .82)), thick=.0017, bevel=.0013, col=1, rough=.86, tex=.00005 * gr, stitch=(.0026, .0056), thread=2, puff=.0004, pitch=.0040)
        q.lay(*field(np.minimum(78 - .62 * W_ + 8 * np.sin(W_ / 16.) - X, 90 - W_)), thick=.0017, bevel=.0013, col=1, rough=.86, tex=.00005 * gr, stitch=(.0024, .0052), thread=2, puff=.0005, pitch=.0040)
        q.lay(*field(np.where(throat > 0, -9, np.minimum(15.5 - C_, 110 - X))), thick=.0006, col=1, rough=.95, tex=.00005 * gr, stitch=(.0022,), thread=2, shade=.6)
        ra = field(9.5 + 3 * sm(236, 285, X) + 1.2 * np.sin(X / 5.2) * (X < 230) - W_); q.lay(*ra, thick=.0020, bevel=.0017, col=(.8, 0, 0), rough=.70, shade=.75); q.tx -= .0006 * np.exp(-((w - .0052) / .0007) ** 2); strip = 9
    else:                                                                                             # skate cut: stitched toe cap, two stripes, padded collar, rubber foxing
        q = Coat(len(u), 0, .92, px, .00005 * gr); q.lvl += crease; q.holes(a, w, field(np.minimum(np.minimum(X - 212, 240 - X), 15 - np.abs(W_ - .70 * full)))[0], .0011, .0058)
        qu = field(198 - 1.05 * (W_ / full) * 0 - 44 * np.maximum(T - .05, 0) ** 1.6 - X); q.lay(*qu, thick=.0012, col=(.25, 0, 0), rough=.92, tex=.00005 * gr, stitch=(.0022, .0046), thread=3, puff=.0004)
        for i in range(2): s_ = X - (112 + 17 * i + 30 * T ** 1.5 + 5 * np.sin(np.pi * T)); f = field(np.minimum(np.minimum(5.2 - np.abs(s_), W_ - 1), full - 15 - W_)); q.lay(*f, thick=.0011, col=2, rough=.62, stitch=(.0017,), thread=3, shade=.55)
        q.lay(*field(np.where(throat > 0, np.minimum(18.5 - C_, X - 113), -9)), thick=.0014, col=1, rough=.80, tex=.00005 * gr, stitch=(.0021, .0045), thread=3, puff=.0002)
        q.lay(*field(X - (246 - (np.abs(Y + 4) / 6.9) ** 2 * .80)), thick=.0014, col=(.25, 0, 0), rough=.90, tex=.00005 * gr, stitch=(.0024, .0050), thread=3, puff=.0004)
        q.lay(*field(np.minimum(64 - .46 * W_ + 6 * np.sin(W_ / 15.) - X, 90 - W_)), thick=.0014, col=1, rough=.80, tex=.00005 * gr, stitch=(.0022, .0046), thread=3, puff=.0004)
        q.lay(*field(np.where(throat > 0, -9, np.minimum(14.5 - C_, 109 - X))), thick=.0005, col=1, rough=.95, tex=.00005 * gr, stitch=(.0020,), thread=3, shade=.6); strip = 8
    # strip over the seam at the back of the heel, eyelets
    d = strip * mm - np.minimum(np.hypot(x - .0, y) * 0 + np.abs(y), 1) - 9 * (x > .06); q.lay(np.minimum(d, w - .0015), w, thick=.0013, bevel=.0010, col=2 if kind in ('race', 'cage') else 1, rough=.72, stitch=(.0019,), thread=3, shade=.55)
    for row in st['_eyes']:
        for Pq, *_ in row:
            d = np.linalg.norm(P - Pq, axis=1); q.lay(.0041 - d, None, thick=.0007, bevel=.0009, col=3, rough=.36, shade=.6); a_ = q.cover(.0041 - d); q.me = q.me * (1 - a_) + .85 * a_; k = q.cover(.0021 - d); q.ao *= 1 - .9 * k; q.tx -= .0010 * k; q.me *= 1 - k
    return q


def draw(U, st, name, pr, P, px):
    """Everything else. pr: the two numbers of Part.par."""
    a, b = pr.T; n = len(a)
    if name == 'rim':
        q = Coat(n, st['lining'], .95, px, .00016 * np.sin(a * 6283 / 1.9) * np.sin(b * 6283 / 1.9)); e = b < .0042; q.tint(e * .0 + 0, 0); q.ao *= .45 + .55 * sm(.036, .010, b); thr = P[:, 0] > .1215; q.tint(thr * 1.0, st.get('eye', 1), .7); return q
    if name == 'tongue':
        L = .163; kn, op = knit(a, b, .0026, .00026); q = Coat(n, 0 if st['upper'] != 'cage' else 1, .93, px, kn); q.ao *= np.where(op, .7, 1); s_ = np.arange(6); ch = sum(np.exp(-((a - (.052 + .0135 * i) - .8 * np.abs(b) ** 1.6 * 10 * mm * 10) / .0012) ** 2) for i in s_); q.lvl -= .0011 * ch * (np.abs(b) < .026); q.ao *= 1 - .35 * np.clip(ch, 0, 1)
        e = .0275 - np.abs(b); top = .1395; q.lay(np.minimum(np.maximum(.0034 - e, a - (top - .010)), .02) * 1.0, a, thick=.0005, col=1 if st['upper'] != 'cage' else 0, rough=.9, shade=.4); lab = np.minimum(.0125 - np.abs(b), .0085 - np.abs(a - .1195)); q.lay(lab, a + b, thick=.0008, col=2, rough=.55, stitch=(.0016,), thread=3, shade=.5)
        m = np.minimum(.0016 - np.abs((b + .55 * (a - .1195)) - .0024), .0045 - np.abs(a - .1195)); m2 = np.minimum(.0016 - np.abs((b + .55 * (a - .1195)) + .0024), .0045 - np.abs(a - .1195)); q.tint(q.cover(np.maximum(m, m2)), 3); q.ao *= .55 + .45 * sm(.012, .05, a); return q
    if name == 'lace':
        k = np.abs(((a / .0026 + np.abs(b) / .0034) % 1) - .5) * 2; k2 = np.abs((b / .0017) % 1 - .5) * 2; q = Coat(n, 3, .90, px, .00026 * np.sqrt(np.clip(1 - k ** 2, 0, 1)) + .00010 * k2); q.ao *= .62 + .38 * np.clip(1.4 - k, 0, 1); f = (np.floor(a / .0052) % 2 == 0) & (np.abs(b) < .0011); q.tint(f * .9, 2 if st['upper'] != 'cage' else 1); return q
    if name == 'loop':
        k = np.abs((b / .0021) % 1 - .5) * 2; q = Coat(n, st['loop'], .82, px, .00026 * k + .00012 * np.sin(a * 6283 / 1.5)); q.ao *= .75 + .25 * k; q.tint((np.abs(b) < .0016) * 1.0, 3); return q
    H = U.wall
    if name == 'wall':
        # a: along the outline, b: height
        q = Coat(n, OWN, .74, px); x = P[:, 0]; toe = sm(.236, .243, x); heel = sm(.034, .028, x); z = b; kind = st['sole']; g_ = lambda z0, w_=.0007, d=.0007: d * np.exp(-((z - z0) / w_) ** 2)
        def groove(z0, w_=.0007, d=.0007): e = np.exp(-((z - z0) / w_) ** 2); q.tx[:] -= d * e; q.ao[:] *= 1 - .45 * e
        if kind == 'cup':
            q.sew(z - (H - .0050), a, thread=(.86, .86, .86), pitch=.0044, wide=.00062); groove(.0205); groove(.0165); s_ = q.cover(np.minimum(z - .0168, .0202 - z)); q.tint(s_, 2, .6); d_ = np.minimum(np.abs(((a + z) / .0042) % 1 - .5), np.abs(((a - z) / .0042) % 1 - .5)); f = q.cover(np.minimum(np.minimum(z - .0103, .0158 - z), .02)) * np.maximum(toe, heel); q.tx += .0006 * np.clip(d_ * 5 - .6, 0, 1) * f; q.ao *= 1 - .4 * f * (d_ < .13); q.tx += (1 - np.maximum(toe, heel)) * .0004 * (np.sin(a * 6283 / 13.) > .72) * q.cover(np.minimum(z - .0108, .0154 - z))
        elif kind == 'vulc':
            groove(H - .0042, .0006, .0008); s_ = q.cover(np.minimum(z - .0192, .0216 - z)); q.tint(s_, 2, .7); groove(.0186); groove(.0222); d_ = np.minimum(np.abs(((a + 1.0 * z) / .0046) % 1 - .5), np.abs(((a - 1.0 * z) / .0046) % 1 - .5)); f = q.cover(np.minimum(z - .0106, .0180 - z)) * np.maximum(toe, heel); q.tx += .0007 * np.clip(d_ * 5 - .5, 0, 1) * f; q.ao *= 1 - .4 * f * (d_ < .12); q.tx += .00005 * noise(P, 700, 2)
        elif kind == 'eva':
            c_ = .0178 + .0040 * np.sin((x - .06) * 24); e = np.exp(-((z - c_) / .0011) ** 2); q.tx -= .0014 * e; q.ao *= 1 - .5 * e; q.lvl += .0010 * np.clip((z - c_) / .003, 0, 1); c2 = c_ - .0045; s_ = q.cover(.0008 - np.abs(z - c2)) * sm(.16, .12, x); q.tint(s_, 2, .6); sp = noise(P, 520, 8) > .52; q.tint(sp * .8 * (z > c_ + .0012), 1); r_ = np.sin(a * 6283 / 6.5) > .3; q.tx -= .0006 * r_ * q.cover(np.minimum(z - .0102, c2 - .0018 - z)) * sm(.13, .20, x)
        else:
            groove(H - .0044, .0007, .0009); q.sew(z - (H - .0075), a, thread=(.75, .75, .75), pitch=.0052, wide=.0007); r_ = np.clip(np.sin(a * 6283 / 9.5) * 2.2, -1, 1); f = q.cover(np.minimum(z - .0105, .0205 - z)); q.tx += .0009 * r_ * f; q.ao *= 1 - .35 * f * (r_ < 0); groove(.0210, .0006, .0007)
        q.ao *= .62 + .38 * sm(H + .0004, H - .0030, z); return q
    if name == 'tread': q = Coat(n, OWN, .82, px); q.ao *= .55 + .45 * sm(.0040, .0062, b); return q
    if name == 'lug': return Coat(n, OWN, .84, px, .00006 * noise(P, 800, 4))
    if name == 'plate':
        x, y = P[:, 0], P[:, 1]; q = Coat(n, OWN, .86, px); p = .0118; ph = p * .866; k = np.round(y / ph); aa = x + p / 2 * (k % 2); i = np.round(aa / p); dx, dy = np.abs(aa - i * p), np.abs(y - k * ph); d = np.maximum(dx, .5 * dx + .866 * dy); arch = np.exp(-((x - .118) / .022) ** 4); d2 = np.abs((x / .0105) % 1 - .5) * .0105 * 2; sd = np.where(arch > .5, .0034 - d2 * .5 * 1.3, .0043 - d); q.lvl += .0030 * np.sqrt(np.clip(sd / .0016, 0, 1)); q.ao *= .38 + .62 * np.clip(sd / .0009 + .3, 0, 1); q.tx -= .0006 * q.cover(.0010 - np.abs(d - .0016)); return q
    raise KeyError(name)


# ---- sock ---------------------------------------------------------------------------------------------------------------------------
def sock_part(M, J, b, k, f, st, A=28, zs=(.070, .082, .092, .101, .109, .117, .125, .134, .145, .160, .180)):
    """Rib-knit sock in rider space: an ankle that fits into the opening of the shoe, above it the leg. par: angle, height."""
    from rider_a_garment import ray_hit
    zs = np.array(zs + ((.205, .235, .270, .300) if st['upper'] == 'trail' else ())); t = np.arange(A + 1) / A * 2 * np.pi; d = np.stack([np.cos(t), np.sin(t), 0 * t], 1); a_ = M.nrm(J['shinL'] - J['footL']); R = []; mid = st['shape'].get('mid', 0); wd = st['shape'].get('width', 1)
    for z in zs:
        h = z - mid * sm(.075, .11, z); cx, lx, ly = (np.interp(h, [.070, .085, .100, .115, .130, .150], v) for v in ([.066, .064, .063, .064, .068, .074], [.060, .056, .0512, .0462, .0410, .0375], [.0250, .0246, .0252, .0268, .0268, .0258])); q = sm(.118, .150, h); e = 2.3; r1 = (np.abs(np.cos(t) / lx) ** e + np.abs(np.sin(t) / (ly * wd)) ** e) ** (-1 / e); c1 = f(np.array([[cx, .0008, z]]))[0]; c2 = J['footL'] + a_ * (z * k - .101) / a_[2]; c = c1 * (1 - q) + c2 * q
        r2 = np.linalg.norm(ray_hit(lambda P: b.legs(P.astype(np.float32)), c2[None].repeat(A + 1, 0), d, .10) - c2, axis=1) - (.0072 if st['upper'] != 'trail' else .0040) * k if q > 0 else r1 * k; R.append(c + d * (r1 * k * (1 - q) + r2 * q)[:, None])
    G = np.stack(R, 1); s = np.arange(A + 1) / A * .235; v = along(G.mean(0)); uv = np.stack(np.meshgrid(s, v, indexing='ij'), -1); par = np.stack([np.broadcast_to(t[:, None] / (2 * np.pi), G.shape[:2]), np.broadcast_to(zs, G.shape[:2])], -1); N = gridn(G, flip=True); N[0] = N[-1] = unit(N[0] + N[-1])
    if ((G - G.mean(0)) * N).sum() < 0: N = -N; flip = False
    else: flip = True
    return Part('sock', G, uv, par, N, flip=flip, own=st['sock'][1], scale=.50)


def draw_sock(st, pr, P, px):
    a, z = pr.T; q = Coat(len(a), OWN, .95, px); n = 64; k = np.cos(a * n * 2 * np.pi); z = z - st['shape'].get('mid', 0); q.tx += .00046 * np.sign(k) * np.abs(k) ** .6; q.ao *= .74 + .26 * sm(-.7, .5, k); q.ao *= .45 + .55 * sm(.084, .106, z)
    for lo, hi, c in st['sock'][2]: q.tint(q.cover(np.minimum(z - lo, hi - z)), c, .93)
    return q


# ---- all together --------------------------------------------------------------------------------------------------------------------
def build(M, who, size=2048, log=print):
    st = STYLES[who]; J, E, F, b = M.base(); k = b.s * M.R_.foot; f = M.shoe_place(J, 'L', k); U = Upper(st['shape']); log('last', 'length', round(float(U.S[..., 0].max() - U.S[..., 0].min()), 4)); P, c = upper_parts(U); P += sole_parts(U, c, st['mid'], st['out']); tg, tf = tongue_part(U, st['shape'].get('mid', 0) * .5); laces, st['_eyes'] = lace_parts(U, tf, st['shape']); P += [tg, *laces]
    # low poly swells with the panels, smoothed
    up = P[0]; rng = np.random.default_rng(2); lv = np.zeros(len(up.V)); K = 6
    for i in range(K): u_, t_ = (up.par + rng.uniform(-1, 1, up.par.shape) * [.004, .03]).T; lv += draw_upper(U, st, u_ % 1, np.clip(t_, 0, 1), up.V, .004).lvl / K
    lv = lv * np.clip((1 - up.par[:, 1]) * 40, 0, 1); lv = lv.reshape(-1, 10); lv[0] = lv[-1] = (lv[0] + lv[-1]) / 2; up.V = up.V + up.N * (lv.reshape(-1) - .0004)[:, None]; P.append(loop_part(U, out=float(lv[0, 5:9].max()) - .0004))
    for p in P: p.V = f(p.V); p.bone = 'shoe'
    so = sock_part(M, J, b, k, f, st); so.bone = 'sock'; P.append(so); log('parts', len(P), 'triangles', sum(2 * len(p.F) for p in P))
    # unfold, pack
    for p in P:
        if p.uv is None: uvc = BK.unwrap(p.V, p.F, None, 1024, method='MINIMUM_STRETCH', pack=False); uv = np.zeros((len(p.V), 2)); uv[p.F] = uvc; e = lambda X: np.linalg.norm(np.cross(np.pad(X[p.F[:, 1]] - X[p.F[:, 0]], ((0, 0), (0, 3 - X.shape[1]))), np.pad(X[p.F[:, 3]] - X[p.F[:, 0]], ((0, 0), (0, 3 - X.shape[1])))), axis=1).sum(); p.uv = uv * np.sqrt(e(p.V) / e(uv)) * p.scale
    m = [p for p in P if p.name == 'lace']; big = max(m, key=lambda p: p.uv[:, 1].max() * 9 + p.uv[:, 0].max())
    for p in m: p.like = None if p is big else big
    ms = [p for p in P if p.like is None]; off = np.cumsum([0] + [len(p.V) for p in ms]); F = np.concatenate([p.F + o for p, o in zip(ms, off)]); V = np.concatenate([p.V for p in ms]); uv = np.concatenate([p.uv for p in ms]); q = BK.pack(V, F, uv[F], size, 5); pu = np.zeros_like(uv); pu[F] = q
    for p, o in zip(ms, off): p.puv = pu[o:o + len(p.V)]
    for p in P:
        if p.name == 'lug' and p.like is not None: p.puv = p.like.puv
        elif p.like is not None: a, z = p.like.uv, p.like.puv; A = np.zeros((2 * len(a), 4)); A[0::2] = np.column_stack([a[:, 0], -a[:, 1], np.ones(len(a)), 0 * a[:, 0]]); A[1::2] = np.column_stack([a[:, 1], a[:, 0], 0 * a[:, 0], np.ones(len(a))]); h = np.linalg.lstsq(A, z.reshape(-1), rcond=None)[0]; r = np.abs(A @ h - z.reshape(-1)).max(); assert r < 1e-3, r; p.puv = np.column_stack([p.uv[:, 0] * h[0] - p.uv[:, 1] * h[1] + h[2], p.uv[:, 1] * h[0] + p.uv[:, 0] * h[1] + h[3]])
    log('packed, filled', round(float(0.5 * np.abs(np.cross(np.pad(q[:, 1] - q[:, 0], ((0, 0), (0, 1))), np.pad(q[:, 3] - q[:, 0], ((0, 0), (0, 1)))))[:, 2].sum() * 2), 2))
    # triangles: the shorter diagonal
    P.sort(key=lambda p: p.like is not None); off = np.cumsum([0] + [len(p.V) for p in P]); T, pid = [], []
    for i, (p, o) in enumerate(zip(P, off)):
        Q = p.F; d = np.linalg.norm(p.V[Q[:, 0]] - p.V[Q[:, 2]], axis=1) <= np.linalg.norm(p.V[Q[:, 1]] - p.V[Q[:, 3]], axis=1) + 1e-6; t = np.where(d[:, None], Q[:, [0, 1, 2, 0, 2, 3]], Q[:, [0, 1, 3, 1, 2, 3]]).reshape(-1, 3); T.append(t + o); pid += [i] * len(t)
    T, pid = np.concatenate(T), np.array(pid); V, N, uv, par, own = (np.concatenate([getattr(p, a) for p in P]) for a in ('V', 'N', 'puv', 'par', 'own')); N = unit(N); gm = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); log('faces that look the wrong way', {n: int(((gm * N[T].sum(1)).sum(1) < 0)[[P[i].name == n for i in pid]].sum()) for n in dict.fromkeys(p.name for p in P)}); live = np.array([p.like is None for p in P])[pid]
    at = BK.Atlas(size, V, T[live], N, uv[T[live]]); log('texels', len(at.t), 'mm each', round(at.px * 1000 / k, 3)); pr = at.corner(par[T[live]]); nm = np.array([P[i].name for i in pid[live]])[at.t]; n = len(nm); h, ro, me, ao = (np.zeros(n) for _ in range(4)); mask = np.zeros((n, 3)); Nh = at.N.copy(); X = at.P.copy(); inv = lambda Y: (Y - f(np.zeros((1, 3)))) / k
    for name in dict.fromkeys(nm):
        i = np.flatnonzero(nm == name); px = at.px / k
        if name == 'upper': u, t = pr[i].T; S_ = U.at(U.S, u, t); Nh[i] = unit(U.at(U.N, u, t)); q = draw_upper(U, st, u, t, S_, px * 1.1); X[i] = f(S_ + Nh[i] * q.lvl[:, None])
        elif name == 'sock': q = draw_sock(st, pr[i], X[i], px * 2)
        else: q = draw(U, st, name, pr[i], inv(X[i]), px * 1.3)
        h[i] = (q.lvl + q.tx) * k; ro[i], me[i], ao[i], mask[i] = q.r, q.me, np.clip(q.ao, 0, 1), q.m
    log('drawn'); bvh = NV.BVH(V, T); sh = BK.low_ao(at, bvh, size // 4, 40, .035, .0014, X + Nh * .0008, Nh); ao = ao * (.18 + .82 * sh); nh = at.bump(Nh, h); half = size // 2
    img = dict(mask=at.texture(mask), normal=at.normal_texture(nh), orm=at.texture(np.stack([ao, ro, me], 1), half)); va = bvh.ao(V + N * .001, N, 48, .035, .0012); tone = np.array([1. if p.name not in ('plate', 'lug') else .9 for p in P]).repeat([len(p.V) for p in P]); col = own * (tone * (.62 + .38 * va))[:, None]; log('baked')
    # skin, both feet
    Vs = inv(V); tw = sm(BALL - .004, BALL + .040, Vs[:, 0]); sock = np.array([p.bone == 'sock' for p in P]).repeat([len(p.V) for p in P]); sw = sm(.104, .140, Vs[:, 2]); out = {a: [] for a in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W')}; o = 0
    for s_ in 'RL': m = -1 if s_ == 'R' else 1; g = M.shoe_place(J, s_, k); Y = np.where(sock[:, None], V * [1, m, 1], g(Vs)); r = M.rigid(dict(V=Y, N=N * [1, m, 1], T=(T if m > 0 else T[:, ::-1]) + o, UV=uv, COL=np.column_stack([col, np.zeros(len(V))])), {'foot' + s_: np.where(sock, 1 - sw, 1 - tw), 'toe' + s_: np.where(sock, 0, tw), 'shin' + s_: np.where(sock, sw, 0)}); o += len(V); [out[a].append(r[a]) for a in out]
    q = {a: np.concatenate(v) for a, v in out.items()}; q['mat'] = 'PAINT_Shoes'; log('triangles', len(q['T']), 'vertices', len(q['V'])); return dict(name='PAINT_Shoes', node='Shoes', prims=[q], img=img, nq=66)


def clean(g):
    """Soles and socks now belong to the shoes: takes the old ones out of a finished file (node Soles; whatever hangs on foot, toe or shin in Body)."""
    j = g.j; gone = [i for i, n in enumerate(j['nodes']) if n['name'] == 'Soles']
    for i in gone:
        assert not any(c > i for n in j['nodes'] for c in n.get('children', [])) or True; me = j['nodes'][i]['mesh']; ren = lambda k: k - (k > i)
        for n in j['nodes']:
            if 'children' in n: n['children'] = [ren(c) for c in n['children'] if c != i]
        j['nodes'].pop(i); j['meshes'].pop(me); [n.update(mesh=n['mesh'] - 1) for n in j['nodes'] if n.get('mesh', -1) > me]; s = j['skins'][0]; s['joints'] = [ren(c) for c in s['joints']]; s['skeleton'] = ren(s['skeleton']); j['scenes'][0]['nodes'] = [ren(c) for c in j['scenes'][0]['nodes']]; g.root = ren(g.root)
    names = [j['nodes'][i]['name'] for i in j['skins'][0]['joints']]; low = [names.index(a + s) for a in ('foot', 'toe', 'shin') for s in 'RL']; ty = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; nc = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)
    def get(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); t = ty[a['componentType']]; n = nc[a['type']]; return np.frombuffer(bytes(g.bin[o:o + a['count'] * n * np.dtype(t).itemsize]), t).reshape(-1, n)
    for m in j['meshes']:
        if m['name'] != 'Body': continue
        for p in m['primitives']:
            A = p['attributes']; Jn, W = get(A['JOINTS_0']), get(A['WEIGHTS_0']); T = get(p['indices']).reshape(-1, 3).astype(int); lw = (W * np.isin(Jn, low)).sum(1); drop = lw[T].min(1) > .5
            if not drop.any(): continue
            T = T[~drop]; u, inv = np.unique(T, return_inverse=True); T = inv.reshape(-1, 3); print('Body: old socks and soles out,', int(drop.sum()), 'triangles')
            for o in (A, *p.get('targets', [])):
                for kk in list(o): a = get(o[kk])[u]; ac = j['accessors'][o[kk]]; o[kk] = g.acc(a.copy(), ac['type'], norm=ac.get('normalized', False), minmax='min' in ac)
            p['indices'] = g.acc(T.reshape(-1).astype(np.uint16 if len(u) < 65535 else np.uint32), 'SCALAR', 34963)
    mats = sorted({p['material'] for m in j['meshes'] for p in m['primitives']}); j['materials'] = [j['materials'][i] for i in mats]
    for m in j['meshes']:
        for p in m['primitives']: p['material'] = mats.index(p['material'])


def tuck(g, gap=.0045, nu=29, fade=.58, deep_=.0110):
    """The sock stays inside the trousers that are in the file. Measured every 2 mm from the hem to the end of the sock; only what is nearer to the cloth than `gap` moves inwards (3 cm above the hem, where nobody sees the sock any more, `deep_` more: in the lighter version for the ride both may stray some millimetres, and a white piece of the sock stood on Baran's calf), and the move fades out ring by ring down to the heel, so that the ankle stays a round curve. Moves only points of the socks, in place; a sock that fits stays as it is. To be repeated when the trousers change. Returns how deep each sock was outside, in mm."""
    j = g.j; ty = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; nc = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4); prim = lambda n: next(m for m in j['meshes'] if m['name'] == n)['primitives'][0]
    def get(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; assert 'byteStride' not in v; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); t = ty[a['componentType']]; n = nc[a['type']]; return np.frombuffer(bytes(g.bin[o:o + a['count'] * n * np.dtype(t).itemsize]), t).reshape(-1, n).copy()
    def put(i, x): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); d = x.astype(ty[a['componentType']]).tobytes(); g.bin[o:o + len(d)] = d; 'min' in a and a.update(min=x.min(0).astype(float).tolist(), max=x.max(0).astype(float).tolist())
    s, t = prim('Shoes'), prim('Pants'); iV, iN = s['attributes']['POSITION'], s['attributes']['NORMAL']; assert j['accessors'][iV]['componentType'] == j['accessors'][iN]['componentType'] == 5126; V, N = get(iV), get(iN); F = get(s['indices']).reshape(-1, 3).astype(int); X = get(t['attributes']['POSITION']).astype(float); T = get(t['indices']).reshape(-1, 3).astype(int); deep = []
    lab = np.arange(len(V))                                   # connected pieces: the sock is the one that reaches highest on each side
    while True:
        m = lab[F].min(1); new = lab.copy(); np.minimum.at(new, F.reshape(-1), m.repeat(3)); new = new[new]
        if (new == lab).all(): break
        lab = new
    flat = lambda P: np.where([True, False, True], P, 0.)
    for sg in (-1, 1):
        on = np.flatnonzero(V[:, 2] * sg > .02); own = lab[on[V[on, 1].argmax()]]; I = np.flatnonzero(lab == own); assert len(I) % nu == 0 and (np.diff(I) == 1).all(), 'the sock is not a grid'; G = V[I].reshape(nu, -1, 3).astype(float); n0 = N[I].reshape(G.shape); nz = G.shape[1]; Y = G[:, :, 1].mean(0); assert (np.diff(Y) > 0).all()
        K = X[T]; K = K[((K[..., 2] * sg).min(1) > .02) & (K[..., 1].min(1) < Y[-1] + .01)]; a, e1, e2 = K[:, 0], K[:, 1] - K[:, 0], K[:, 2] - K[:, 0]; worst = 0.; moved = False
        more = lambda y: deep_ * step(low + .008, low + .038, y); low = float(K[..., 1].min())
        def need():
            """Rows (ring below, share of the ring above, how far every direction has to go in)."""
            out = []; C = (G[:-1].min(0) + G[:-1].max(0)) / 2
            for y in np.arange(max(K[..., 1].min(), Y[0]) - .003, Y[-1], .002):
                k = int(np.clip(np.searchsorted(Y, y) - 1, 0, nz - 2)); u = float(np.clip((y - Y[k]) / (Y[k + 1] - Y[k]), 0, 1)); P = G[:, k] * (1 - u) + G[:, k + 1] * u; c = C[k] * (1 - u) + C[k + 1] * u; d = flat(P - c); r = np.linalg.norm(d, axis=1); d /= r[:, None]; o = c * [1, 0, 1] + [0, max(y, K[..., 1].min() + .0004), 0]
                q = np.cross(d[:, None], e2[None]); det = (q * e1).sum(-1); ok = np.abs(det) > 1e-13; w = np.where(ok, 1 / np.where(ok, det, 1), 0); z = o - a; b = (q * z).sum(-1) * w; x = np.cross(z, e1); v = (d @ x.T) * w; l = (x * e2).sum(-1)[None] * w; l = np.where(ok & (b >= -1e-6) & (v >= -1e-6) & (b + v <= 1 + 1e-6) & (l > .012), l, -np.inf).max(1); e = np.where(l > 0, r + gap + more(y) - l, 0.); e[0] = e[-1] = max(e[0], e[-1]); out.append((k, u, e))
            return out
        for turn in range(4):
            R = need(); top = max(float(e.max()) for _, _, e in R); worst = max(worst, max(float(e.max()) - more(Y[k] * (1 - u) + Y[k + 1] * u) for k, u, e in R) - gap) if turn == 0 else worst; moved = moved or top >= .0004
            if top < .0004: break
            M = np.zeros((nu, nz))
            for _ in range(40):
                for k, u, e in R: miss = np.maximum(e - M[:, k] * (1 - u) - M[:, k + 1] * u, 0); q = (1 - u) ** 2 + u * u; M[:, k] += miss * (1 - u) / q; M[:, k + 1] += miss * u / q
            ring = lambda f, A: f(np.stack([np.roll(A[:-1], i, 0) for i in (-2, -1, 0, 1, 2)]), 0); w = ring(np.max, M); w = np.concatenate([w, w[:1]]); w = np.maximum(ring(np.mean, w), M[:-1]); M = np.concatenate([w, w[:1]])
            for k in range(nz - 2, -1, -1): M[:, k] = np.maximum(M[:, k], M[:, k + 1] * fade)
            C = (G[:-1].min(0) + G[:-1].max(0)) / 2; d = flat(G - C); r = np.linalg.norm(d, axis=2, keepdims=True); G = G - d / r * np.minimum(M[..., None], np.maximum(r - .014, 0))
        n = gridn(G); n[0] = n[-1] = unit(n[0] + n[-1]); n = n if (n * n0).sum() > 0 else -n
        if moved: V[I] = G.reshape(-1, 3); N[I] = n.reshape(-1, 3)
        deep.append(round(max(worst, 0) * 1e3, 1))
    put(iV, V); put(iN, N); return deep


def pack(g, name='Shoes'):
    """Half the bytes for the points of one mesh without a visible difference: bone weights as 8 bit (sum exactly 255), texture places as 16 bit. Both are plain glTF, no extension."""
    j = g.j; p = next(m for m in j['meshes'] if m['name'] == name)['primitives'][0]; A = p['attributes']
    def get(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; n = dict(VEC2=2, VEC4=4)[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); return np.frombuffer(bytes(g.bin[o:o + a['count'] * n * 4]), np.float32).reshape(-1, n)
    if j['accessors'][A['WEIGHTS_0']]['componentType'] == 5126:
        w = get(A['WEIGHTS_0']).astype(float); w = w / w.sum(1, keepdims=True) * 255; r = np.floor(w + 1e-6); miss = (255 - r.sum(1)).round().astype(int); order = np.argsort(r - w, axis=1)
        for k in range(4): r[np.arange(len(r)), order[:, k]] += miss > k
        assert (r.sum(1) == 255).all() and np.abs(r - w).max() <= 1; A['WEIGHTS_0'] = g.acc(r.astype('B'), 'VEC4', norm=True)
    if j['accessors'][A['TEXCOORD_0']]['componentType'] == 5126:
        u = get(A['TEXCOORD_0']); assert u.min() >= 0 and u.max() <= 1, 'texture places outside 0..1'; A['TEXCOORD_0'] = g.acc(np.round(u.astype(float) * 65535).astype('<u2'), 'VEC2', norm=True)


def lining(g, deep=.11, inset=.0012):
    """The inside of the lower trouser legs: who looks up into a leg (in a flip, from below) sees cloth in shadow, not the bike behind it. The outer faces of the last 11 cm once more, turned inwards, darker the deeper they lie, closed at the upper end. A lined mesh is marked and stays as it is. Returns the number of new triangles."""
    j = g.j; mesh = next(m for m in j['meshes'] if m['name'] == 'Pants')
    if (mesh.get('extras') or {}).get('lined'): return 0
    p = mesh['primitives'][0]; A = p['attributes']; assert not p.get('targets'); ty = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; nc = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)
    def get(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); t = ty[a['componentType']]; n = nc[a['type']]; return np.frombuffer(bytes(g.bin[o:o + a['count'] * n * np.dtype(t).itemsize]), t).reshape(-1, n).copy()
    D = {k: get(i) for k, i in A.items()}; P, N = D['POSITION'].astype(float), D['NORMAL'].astype(float); T = get(p['indices']).reshape(-1, 3).astype(int); fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); src, pos, nor, dark, tri = [], [], [], [], []; n = len(P)
    for sg in (-1, 1):
        s = P[:, 2] * sg > .02; y0 = P[s, 1].min(); b = np.arange(0, deep + .03, .010); c = np.array([(P[q].min(0) + P[q].max(0)) / 2 for q in (s & (np.abs(P[:, 1] - y0 - h - .005) < .009) for h in b)]); mid = np.stack([np.interp(P[:, 1], c[:, 1], c[:, k]) for k in range(3)], 1); d = (P - mid) * [1, 0, 1]
        t = T[(s & (P[:, 1] < y0 + deep))[T].all(1) & ((fn * d[T].mean(1)).sum(1) > 0)]; u, inv = np.unique(t, return_inverse=True); t = inv.reshape(-1, 3); h = P[u, 1] - y0; src.append(u); pos.append(P[u] - N[u] * inset); nor.append(-N[u]); dark.append(np.interp(h, [0, .03, deep], [.60, .34, .10])); tri.append(t[:, ::-1] + n)
        E = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); have = {tuple(e) for e in E.tolist()}; rim = np.array([e for e in have if (e[1], e[0]) not in have and h[list(e)].min() > deep * .55]); ce = len(u); q = pos[-1][np.unique(rim)]     # closed above
        src.append(u[rim[:1, 0]]); pos.append(q.mean(0)[None]); nor.append(np.array([[0., -1., 0.]])); dark.append(np.array([.06])); cap = np.column_stack([rim, np.full(len(rim), ce)]); X = np.concatenate(pos[-2:]); down = np.cross(X[cap[:, 1]] - X[cap[:, 0]], X[cap[:, 2]] - X[cap[:, 0]])[:, 1] < 0; cap[~down] = cap[~down][:, [1, 0, 2]]; tri.append(cap + n); n += ce + 1
    S = np.concatenate(src); new = {k: v[S].copy() for k, v in D.items()}; new['POSITION'] = np.concatenate(pos).astype(np.float32); new['NORMAL'] = np.concatenate(nor).astype(np.float32); w = np.concatenate(dark)[:, None]; new['COLOR_0'][:, :3] = np.round(new['COLOR_0'][:, :3] * w) if new['COLOR_0'].dtype == np.uint8 else new['COLOR_0'][:, :3] * w
    for k, i in list(A.items()): a = j['accessors'][i]; A[k] = g.acc(np.concatenate([D[k], new[k]]), a['type'], norm=a.get('normalized', False), minmax='min' in a)
    F = np.concatenate([T, *tri]); p['indices'] = g.acc(F.reshape(-1).astype(np.uint16 if n < 65535 else np.uint32), 'SCALAR', 34963); mesh['extras'] = {**(mesh.get('extras') or {}), 'lined': True}; return len(F) - len(T)


def yoke(g, above=.185, inset=.007, press=0., bulge=0.):
    """The trousers up to a straight waistband inside the jersey: a lifted hem shows cloth, not the sky behind the rider. Grows out of the upper open edge of the finished trousers, follows the inside of the jersey (and its bones), ends in one level line `above` over the highest point of the hem.
    `press`: the seat goes in by this much where the saddle lies; `bulge`: its back goes out by this much behind the tail of the saddle, so that no edge of it stands out of the cloth. A mesh that has its yoke stays as it is. Returns the number of new triangles."""
    import io; from PIL import Image, ImageDraw
    j = g.j; mesh = next(m for m in j['meshes'] if m['name'] == 'Pants'); top = next(m for m in j['meshes'] if m['name'] == 'Jersey')
    if (mesh.get('extras') or {}).get('yoke'): return 0
    ty = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; nc = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4); st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    def get(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); t = ty[a['componentType']]; n = nc[a['type']]; return np.frombuffer(bytes(g.bin[o:o + a['count'] * n * np.dtype(t).itemsize]), t).reshape(-1, n).copy()
    p = mesh['primitives'][0]; A = p['attributes']; D = {k: get(i) for k, i in A.items()}; P, N, T = D['POSITION'].astype(float), D['NORMAL'].astype(float), get(p['indices']).reshape(-1, 3).astype(int); q = top['primitives'][0]; Y, TY, JY, WY = get(q['attributes']['POSITION']).astype(float), get(q['indices']).reshape(-1, 3).astype(int), get(q['attributes']['JOINTS_0']).astype(int), get(q['attributes']['WEIGHTS_0']).astype(float); WY /= WY.sum(1, keepdims=True)
    names = [j['nodes'][i]['name'] for i in j['skins'][0]['joints']]; trunk = [names.index(n) for n in ('hips', 'spine1', 'spine2', 'chest')]; dense = lambda J_, W_: np.stack([(W_ * (J_ == b)).sum(1) for b in range(len(names))], 1); DY = dense(JY, WY); arm = DY[:, [k for k, n in enumerate(names) if 'rm' in n or 'hand' in n or 'clav' in n]].sum(1); TY = TY[(arm[TY] < .3).all(1)]
    key, first, inv = np.unique(np.round(P * 2e4).astype(np.int64), axis=0, return_index=True, return_inverse=True); inv = inv.reshape(-1)
    if press or bulge:
        n = np.zeros((len(key), 3)); np.add.at(n, inv, N); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]; n = n[inv]; y0 = P[(np.abs(P[:, 2]) < .012) & (P[:, 1] > .45), 1].min(); w = st(.125, .075, np.abs(P[:, 2])) * st(y0 + .17, y0 + .08, P[:, 1]) * st(.09, .02, P[:, 0]) * st(y0 - .05, y0, P[:, 1]) * (1 - .8 * np.abs(n[:, 2])); w2 = st(.120, .070, np.abs(P[:, 2])) * st(.15, .55, -n[:, 0]) * st(y0 - .03, y0 + .02, P[:, 1]) * st(y0 + .150, y0 + .075, P[:, 1]); P += n * (bulge * w2 - press * w)[:, None]; D['POSITION'] = P.astype(np.float32)
    F = inv[T]; E = np.concatenate([np.stack([F[:, a], F[:, b], T[:, a], T[:, b]], 1) for a, b in ((0, 1), (1, 2), (2, 0))]); E = E[E[:, 0] != E[:, 1]]; have = set(map(tuple, E[:, :2].tolist())); E = np.array([e for e in E.tolist() if (e[1], e[0]) not in have]); E = E[P[E[:, 2:]][:, :, 1].min(1) > .6]
    hem = Y[np.unique(TY)]; ph = np.arctan2(hem[:, 2], hem[:, 0]); b = np.floor((ph + np.pi) / (2 * np.pi) * 24).astype(int) % 24; low = np.array([hem[b == k, 1].min() if (b == k).any() else np.nan for k in range(24)]); Yt = max(np.nanmax(low) + above, P[E[:, 2:]][:, :, 1].max() + .03)
    # inside of the jersey as a table over angle and height
    hy = np.arange(P[E[:, 2:]][:, :, 1].min() - .01, Yt + .011, .010); cx = np.array([(lambda s: (s[:, [0, 2]].min(0) + s[:, [0, 2]].max(0)) / 2)(hem[np.abs(hem[:, 1] - h) < .02]) for h in hy]); cx[:, 1] = 0; cx[:, 0] = np.polyval(np.polyfit(hy, cx[:, 0], 2), hy); K = 72; fi = np.arange(K) / K * 2 * np.pi - np.pi; a = Y[TY[:, 0]]; e1, e2 = Y[TY[:, 1]] - a, Y[TY[:, 2]] - a; R = np.full((len(hy), K), np.nan); G = np.zeros((len(hy), K, len(names)))
    for r, h in enumerate(hy):
        near = np.flatnonzero((Y[TY][..., 1].min(1) <= h) & (Y[TY][..., 1].max(1) >= h)); o = np.array([cx[r, 0], h, 0.])
        for k in range(K):
            d = np.array([np.cos(fi[k]), 0, np.sin(fi[k])]); c = np.cross(d, e2[near]); det = (e1[near] * c).sum(1); ok = np.abs(det) > 1e-13; i_ = np.where(ok, 1 / np.where(ok, det, 1), 0); z = o - a[near]; u = (z * c).sum(1) * i_; x = np.cross(z, e1[near]); v = (x @ d) * i_; l = (e2[near] * x).sum(1) * i_; hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (l > .03)
            if hit.any(): m = np.flatnonzero(hit)[np.argmin(l[hit])]; R[r, k] = l[m]; t = TY[near[m]]; G[r, k] = (1 - u[m] - v[m]) * DY[t[0]] + u[m] * DY[t[1]] + v[m] * DY[t[2]]
    for _ in range(40):                                  # where no ray meets the jersey: from the neighbours
        bad = np.isnan(R)
        if not bad.any(): break
        n4 = np.stack([np.roll(R, 1, 1), np.roll(R, -1, 1), np.vstack([R[1:], R[-1:]]), np.vstack([R[:1], R[:-1]])]); g4 = np.stack([np.roll(G, 1, 1), np.roll(G, -1, 1), np.concatenate([G[1:], G[-1:]]), np.concatenate([G[:1], G[:-1]])]); wt = ~np.isnan(n4); s = wt.sum(0); f = bad & (s > 0); R[f] = (np.where(wt, n4, 0).sum(0)[f] / s[f]); G[f] = ((g4 * wt[..., None]).sum(0)[f] / s[f][:, None])
    raw = np.minimum.reduce([np.roll(R, s, 1) for s in (-1, 0, 1)])
    for _ in range(3): e = np.concatenate([raw[:1], raw[:1], raw, raw[-1:], raw[-1:]]); med = np.median(np.stack([np.roll(e[2 + dr:len(e) - 2 + dr], s, 1) for dr in (-2, 0, 2) for s in range(-6, 7, 2)]), 0); raw = np.minimum(raw, med * 1.03)          # a ray through a fold or an armhole must not pull the cloth out
    S = np.maximum(raw, med * .90)
    for _ in range(12): S = (S + np.roll(S, 1, 1) + np.roll(S, -1, 1)) / 3; S = np.vstack([S[:1], S, S[-1:]]); S = (S[:-2] + S[1:-1] * 2 + S[2:]) / 4
    S = np.minimum(S, np.maximum(raw, S * .93)) - inset; G2 = np.zeros_like(G); G2[..., trunk] = G[..., trunk]; G = G2 / np.maximum(G2.sum(-1, keepdims=True), 1e-9)
    for _ in range(4): G = (G + np.roll(G, 1, 1) + np.roll(G, -1, 1)) / 3; G = np.concatenate([G[:1], G, G[-1:]]); G = (G[:-2] + 2 * G[1:-1] + G[2:]) / 4
    def tab(M, f_, h_): x = (f_ + np.pi) / (2 * np.pi) * K; x0 = np.floor(x).astype(int); tx = x - x0; y_ = np.clip((h_ - hy[0]) / .010, 0, len(hy) - 1.001); r0 = y_.astype(int); t_ = y_ - r0; e = (lambda v: v[:, None]) if M.ndim == 3 else (lambda v: v); return e((1 - tx) * (1 - t_)) * M[r0, x0 % K] + e(tx * (1 - t_)) * M[r0, (x0 + 1) % K] + e((1 - tx) * t_) * M[r0 + 1, x0 % K] + e(tx * t_) * M[r0 + 1, (x0 + 1) % K]
    ax = lambda h_: np.interp(h_, hy, cx[:, 0])
    # a calm piece of the cloth for the texture, in the colour of the edge
    M = j['materials'][p['material']]
    def tex(t): q_ = j['textures'][t['index']]; im = j['images'][q_.get('source', q_.get('extensions', {}).get('EXT_texture_webp', {}).get('source'))]; v = j['bufferViews'][im['bufferView']]; o = v.get('byteOffset', 0); return np.asarray(Image.open(io.BytesIO(bytes(g.bin[o:o + v['byteLength']]))).convert('RGB').resize((512, 512), Image.BOX), float) / 255
    base, nm, orm = tex(M['pbrMetallicRoughness']['baseColorTexture']), tex(M['normalTexture']), tex(M['pbrMetallicRoughness']['metallicRoughnessTexture']); uv = D['TEXCOORD_0'].astype(float) / (65535 if D['TEXCOORD_0'].dtype == np.uint16 else 1); I = Image.new('L', (512, 512)); d = ImageDraw.Draw(I)
    for t in uv[T] * 512: d.polygon([tuple(x) for x in t], fill=1)
    cov = np.asarray(I, float); vi = np.unique(E[:, 2:]); px = np.clip((uv[vi] * 512).astype(int), 0, 511); want = np.median(base[px[:, 1], px[:, 0]], 0); aoe = float(np.median(orm[px[:, 1], px[:, 0], 0])); w = 38
    box = lambda m_: (lambda c: c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w])(np.pad(np.cumsum(np.cumsum(m_, 0), 1), ((1, 0), (1, 0)))) / w ** 2
    var = sum(box(m_[..., k] ** 2) - box(m_[..., k]) ** 2 for m_ in (base, nm, orm) for k in range(3)) + 9. * (box(cov) < .999) + 4 * sum(np.abs(box(base[..., k]) - want[k]) for k in range(3)); r0, c0 = np.unravel_index(np.argmin(var), var.shape); mid = uv[T].mean(1) * 512; s = (mid[:, 0] > c0) & (mid[:, 0] < c0 + w) & (mid[:, 1] > r0) & (mid[:, 1] < r0 + w); s = s if s.any() else np.ones(len(T), bool); a3 = np.linalg.norm(np.cross(P[T[s, 1]] - P[T[s, 0]], P[T[s, 2]] - P[T[s, 0]]), axis=1).sum(); d2 = uv[T[s]]; da, db = d2[:, 1] - d2[:, 0], d2[:, 2] - d2[:, 0]; a2 = np.abs(da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0]).sum(); size = np.sqrt(a3 / a2) * w / 512; pat = lambda x: np.abs((x / size) % 2 - 1) * .92 + .04
    # columns over every vertex of the edge
    v0 = np.unique(E[:, :2]); col = {int(v): k for k, v in enumerate(v0)}; B = P[first[v0]]; fb = np.arctan2(B[:, 2], B[:, 0] - ax(B[:, 1])); rb = np.hypot(B[:, 2], B[:, 0] - ax(B[:, 1])); off = np.clip(rb - tab(S, fb, B[:, 1]), -.03, .03); W0 = dense(D['JOINTS_0'][first[v0]].astype(int), D['WEIGHTS_0'][first[v0]].astype(float)); W0 /= W0.sum(1, keepdims=True); n0 = np.zeros((len(key), 3)); np.add.at(n0, inv, N); n0 = n0[v0]; dark0 = np.clip(aoe, .45, .9)
    rows = [(t, 0., 0) for t in np.linspace(0, 1, 7)[:-1]] + [(1., 0., 0), (1., .0014, 0), (1., .0014, 1), (1., -.004, 1)]; X, WW, UVN, CC = [], [], [], []; band = .036
    for t, out, upper in rows:
        y = B[:, 1] + (Yt - band - B[:, 1]) * t if not upper else np.full(len(B), Yt); far = .030 * st(.005, .070, y - B[:, 1]); r = tab(S, fb, y) - far + off * st(.065, 0, y - B[:, 1]) + out; r = np.where(t == 0, rb, np.minimum(r, np.maximum(rb + .002 - far, tab(S, fb, y) - far + out))); X.append(np.stack([ax(y) + r * np.cos(fb), y, r * np.sin(fb)], 1)); m = st(0, .09, y - B[:, 1])[:, None]; WW.append(W0 * (1 - m) + tab(G, fb, y) * m); UVN.append(np.stack([(c0 + w * pat(fb * .16)) / 512, (r0 + w * pat(y + (.03 if out else 0))) / 512], 1)); CC.append(np.full(len(B), dark0 + (.42 - dark0) * min(1, t * 1.6)) * (.72 if out else 1))
    X[0] = B.copy(); nb = len(B); tri = []
    for r in range(len(rows) - 1):
        for a_, b_, *_ in E.tolist(): i, k = col[a_] + r * nb, col[b_] + r * nb; tri += [(k, i, i + nb), (k, i + nb, k + nb)]
    X, WW, UVN, CC = map(np.concatenate, (X, WW, UVN, CC)); tri = np.array(tri); fn = np.cross(X[tri[:, 1]] - X[tri[:, 0]], X[tri[:, 2]] - X[tri[:, 0]]); tri, fn = tri[np.linalg.norm(fn, axis=1) > 1e-9], fn[np.linalg.norm(fn, axis=1) > 1e-9]; NN = np.zeros_like(X); [np.add.at(NN, tri[:, k], fn) for k in range(3)]; NN[:nb] = n0; bad = np.linalg.norm(NN, axis=1) < 1e-12; NN[bad] = [1, 0, 0]; NN /= np.linalg.norm(NN, axis=1)[:, None]
    o = np.argsort(-WW, axis=1)[:, :4]; w4 = np.take_along_axis(WW, o, 1); w4 /= w4.sum(1, keepdims=True); new = {}; dt = D['WEIGHTS_0'].dtype
    if dt == np.float32: new['WEIGHTS_0'] = w4.astype(dt)
    else: mx = np.iinfo(dt).max; q4 = np.floor(w4 * mx).astype(int); q4[:, 0] += mx - q4.sum(1); new['WEIGHTS_0'] = q4.astype(dt)
    new['JOINTS_0'] = np.where(w4 > 0, o, 0).astype(D['JOINTS_0'].dtype); new['POSITION'] = X.astype(np.float32); new['NORMAL'] = NN.astype(np.float32); new['TEXCOORD_0'] = np.round(UVN * 65535).astype(np.uint16) if D['TEXCOORD_0'].dtype == np.uint16 else UVN.astype(np.float32); c = np.tile(np.median(D['COLOR_0'][vi], 0), (len(X), 1)); c[:, :3] *= CC[:, None]; new['COLOR_0'] = np.round(c).astype(D['COLOR_0'].dtype) if D['COLOR_0'].dtype != np.float32 else c.astype(np.float32); n = len(P)
    for k, i in list(A.items()): a_ = j['accessors'][i]; A[k] = g.acc(np.concatenate([D[k], new[k]]), a_['type'], norm=a_.get('normalized', False), minmax='min' in a_)
    T = np.concatenate([T, tri + n]); p['indices'] = g.acc(T.reshape(-1).astype(np.uint16 if n + len(X) < 65535 else np.uint32), 'SCALAR', 34963); mesh['extras'] = {**(mesh.get('extras') or {}), 'yoke': True}; print('yoke: edge', len(E), 'edges, hem %.0f..%.0f mm, waistband at %.0f mm, cloth cell %.0f mm, edge light %.2f' % (np.nanmin(low) * 1e3, np.nanmax(low) * 1e3, Yt * 1e3, size * 1e3, aoe)); return len(tri)
