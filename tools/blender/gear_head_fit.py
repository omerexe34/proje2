"""The open helmet drawn onto real heads. Its form (gear_head_forms.py) was made round one roomy hull: 246 mm wide with walls of 32 to 45 mm, a hollow beside the temples and a rim that hung down to the neck. This last step of
the build bends the finished mesh: every point knows how deep it lies in the wall (0 = outside, 1 = lining) and moves with its share of two scalings, one for the outer side and one for the lining. Paint, pictures and triangles
stay as they are. The strap of the goggles goes the same way and keeps its end at the goggles; of the chin strap only the upper ends follow (its lower part is laid on each jaw by headgear.js). Millimetres, axes of the helmet.
The back fits the longest head (Baran); headgear.js (SIZE) shortens it for the others."""
import numpy as np
from gear_head_field import many
OUT, IN = dict(z=.825, back=.872, front=.955), dict(z=.872, back=.945, front=1.0)          # shares of the old size: width, from the ears to the back, from the ears to the front
RIM, TUCK, TOP, EAR, LIFT = .70, .055, .965, .065, .8                                                   # height that is left to the lower back, how much its rim is drawn in, height that is left above the brow, extra room round the ears
sstep = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))


def bend(H, P, keep=None):
    """Points of the roomy helmet H -> places on the head. keep: share (0 … 1) of a point that stays where it is."""
    P = np.asarray(P, float); x, y, z = P.T; a = np.abs(z); q = np.stack([x, y, a], 1); o, c = -many(H.smooth)(q), many(H.room)(q); t = np.clip(o / np.maximum(o + c, 4.0), -.25, 1.0); t = np.where(c <= 0, 1.0, t); mix = lambda k: OUT[k] + (IN[k] - OUT[k]) * t
    low = np.maximum(0.0, 5 - y); drop = low * low / (low + 12); back = sstep(5, -75, x); ear = EAR * t.clip(0) * sstep(26, 4, y) * sstep(-62, -38, x) * sstep(22, 2, x)
    kz = mix('z') + ear - TUCK * back * sstep(0, -80, y); s = sstep(20, -45, x); kx = mix('front') * (1 - s) + mix('back') * s - TUCK * back * sstep(0, -80, y)
    R = np.stack([-12 + (x + 12) * kx, np.where(y > 45, 45 + (y - 45) * TOP, y) + (1 - RIM) * drop * (.12 + .88 * sstep(2, -70, x)), z * kz], 1)
    return R if keep is None else R + (P - R) * np.asarray(keep)[:, None]


def turn(f, P, N, h=.05):
    """Normals of a bent surface: two directions in the surface go through the same bend."""
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); a = np.cross(N, np.where(np.abs(N[:, :1]) < .7, [[1.0, 0, 0]], [[0, 1.0, 0]])); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(N, a); M = np.cross(f(P + a * h) - f(P - a * h), f(P + b * h) - f(P - b * h)); return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def pieces(P, F):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    q = np.unique(np.round(P, 2), axis=0, return_inverse=True)[1].ravel(); G = q[F]; n = q.max() + 1; return connected_components(coo_matrix((np.ones(len(G) * 2), (np.r_[G[:, 0], G[:, 1]], np.r_[G[:, 1], G[:, 2]])), (n, n)))[1][q]


def webbing(P, F):
    """Corners of the chin strap: its pieces hang from the rim to the divider below the ear or lie under the chin."""
    c = pieces(P, F); k = np.zeros(len(P), bool)
    for i in np.unique(c[F[:, 0]]):
        j = c == i; lo, hi = P[j].min(0), P[j].max(0)
        if lo[1] < -47 and lo[0] > -76 and hi[0] < 62 and hi[1] < 62: k |= j
    assert k.any() and len(np.unique(c[k])) == 8, 'chin strap: 8 pieces expected, found %d' % len(np.unique(c[k])); return k


def narrow(P):
    """The goggles were made for the wide opening of a full-face helmet: on the open one their ends come in behind the shell. headgear.js does the same with the goggles themselves (slim)."""
    a = np.abs(P[:, 2]); d = np.maximum(0.0, a - 66); return np.c_[P[:, :2], np.sign(P[:, 2]) * (a - .42 * d * d / (d + 14))]


def helmet(H, m):
    """The chin strap stays; its rear legs go half the way with the shell, the front ones lean out a little above the temple, or a broad head swallows their ends."""
    w = webbing(m.P, m.F); y, front = m.P[:, 1], m.P[:, 0] > -8; keep = np.where(w, 1 - .5 * sstep(-47, 0, y) * sstep(-8, -40, m.P[:, 0]), 0.0); lean = np.where(w & front, 8 * sstep(4, 40, y), 0.0) * np.sign(m.P[:, 2]); g = lambda p: bend(H, p, keep) + lean[:, None] * [0, 0, 1.0]
    N = turn(g, m.P, m.N); m.P, m.N = g(m.P), N; return m


def strap(H, m):
    """The band and its sliders: with the shell behind, with the goggles in front. The thinner wall would press it into the paint, so it is lifted by LIFT again."""
    F = many(H.smooth); a = np.c_[m.P[:, :2], np.abs(m.P[:, 2])]; n = F.slope(a, 2.0); n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); n[:, 2] *= np.where(m.P[:, 2] < 0, -1, 1); up = turn(lambda p: bend(H, p), m.P, n); up[np.abs(m.P[:, 2]) < 1e-6, 2] = 0
    def f(p): k = sstep(28, 57, p[:, 0])[:, None]; return (bend(H, p) + LIFT * up) * (1 - k) + narrow(p) * k
    N = turn(f, m.P, m.N); m.P, m.N = f(m.P), N; return m
