"""Moulding for the body gear: a plate, a vest or a sleeve is built up in layers on the flat shell space of a body part (gear_body_base.py) as a fine height field (8 samples per mm)
with signed distances; from it come
  - triangles that follow every edge: a chamfer has its own strip of triangles and its own normals (no smooth shading across a crisp edge), openings have real walls and a real floor,
    the outer rim is a round roll that turns under the edge. More points only where the finished shape, bent round the rider, would leave the triangles;
  - normal, occlusion, roughness and paint maps, baked against exactly these triangles and normals.

  S = Sheet(w, h); r = Relief(S, 'back', (u0, u1, v0, v1), (x, y), k=4)       half a side (u >= 0), the other half is its mirror image
  r.body(outline); r.plate(outline, top); r.openings([...]); r.webbing(path)   layers from the skin outwards, each leaves its loops for the triangles
  r.mesh(); r.bake(item)
Codes: 0 .. 3 colours of the paint; 'k' fabric or plastic that is always near black (alpha 0); 's' the same with a breath of colour 1; 'm' steel; (code, a) = colour mixed with black.
"""
from gear_body_base import *
from numba import njit, prange
from PIL import Image


# ------------------------------------------------------------------------------------------------------------------ kernels
@njit(parallel=True, fastmath=True, cache=True)
def _sd(U, V, P):
    """Signed distance (negative inside) of a grid of points U[i], V[j] to a closed polygon."""
    n = len(P); out = np.empty((len(U), len(V)), np.float32)
    for i in prange(len(U)):
        for j in range(len(V)):
            x, y = U[i], V[j]; m = 1e18; ins = False
            for a in range(n):
                b = a + 1 if a + 1 < n else 0; ax, ay, bx, by = P[a, 0], P[a, 1], P[b, 0], P[b, 1]; ex, ey, wx, wy = bx - ax, by - ay, x - ax, y - ay; t = (wx * ex + wy * ey) / (ex * ex + ey * ey + 1e-12); t = 0.0 if t < 0 else 1.0 if t > 1 else t; dx, dy = wx - t * ex, wy - t * ey; d = dx * dx + dy * dy
                if d < m: m = d
                if (ay > y) != (by > y) and x < ex * (y - ay) / (by - ay) + ax: ins = not ins
            out[i, j] = -math.sqrt(m) if ins else math.sqrt(m)
    return out


@njit(parallel=True, fastmath=True, cache=True)
def _line(U, V, P, M):
    """Distance to an open polyline, arc length of the nearest point and signed offset from it (+ = to the left of the way), only where M."""
    n = len(P); L = np.zeros(n)
    for a in range(1, n): L[a] = L[a - 1] + math.hypot(P[a, 0] - P[a - 1, 0], P[a, 1] - P[a - 1, 1])
    D, T, S = np.empty((len(U), len(V)), np.float32), np.empty((len(U), len(V)), np.float32), np.empty((len(U), len(V)), np.float32)
    for i in prange(len(U)):
        for j in range(len(V)):
            x, y = U[i], V[j]; m = 1e18; at = 0.0; sg = 1.0
            if not M[i, j]: D[i, j] = 1e3; T[i, j] = 0; S[i, j] = 1e3; continue
            for a in range(n - 1):
                ex, ey, wx, wy = P[a + 1, 0] - P[a, 0], P[a + 1, 1] - P[a, 1], x - P[a, 0], y - P[a, 1]; l = ex * ex + ey * ey + 1e-12; t = (wx * ex + wy * ey) / l; t = 0.0 if t < 0 else 1.0 if t > 1 else t; dx, dy = wx - t * ex, wy - t * ey; d = dx * dx + dy * dy
                if d < m: m = d; at = L[a] + t * math.sqrt(l); sg = 1.0 if ex * wy - ey * wx > 0 else -1.0
            D[i, j] = math.sqrt(m); T[i, j] = at; S[i, j] = sg * math.sqrt(m)
    return D, T, S


@njit(cache=True)
def _raster(P, F, h, w):
    """Triangles (pixel coordinates x, y) -> triangle number and two barycentric coordinates per pixel."""
    I = np.full((h, w), -1, np.int32); A = np.zeros((h, w), np.float32); B = np.zeros((h, w), np.float32)
    for k in range(len(F)):
        a, b, c = P[F[k, 0]], P[F[k, 1]], P[F[k, 2]]; D = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(D) < 1e-9: continue
        for y in range(max(0, int(min(a[1], b[1], c[1]) - .5)), min(h, int(max(a[1], b[1], c[1]) + 1.5))):
            for x in range(max(0, int(min(a[0], b[0], c[0]) - .5)), min(w, int(max(a[0], b[0], c[0]) + 1.5))):
                px, py = x + .5 - a[0], y + .5 - a[1]; s = (px * (c[1] - a[1]) - py * (c[0] - a[0])) / D; t = ((b[0] - a[0]) * py - (b[1] - a[1]) * px) / D
                if s >= -1e-4 and t >= -1e-4 and s + t <= 1.0002: I[y, x] = k; A[y, x] = s; B[y, x] = t
    return I, A, B


@njit(parallel=True, fastmath=True, cache=True)
def _tangent(I, A, B, N, E1, E2, S1, S2, gu, gv, kind, su, sv, swap):
    """Slopes of the height field -> normal map for triangles with these corner normals, in the tangent frame that three.js derives from the texture coordinates."""
    h, w = I.shape; out = np.empty((h, w, 3), np.float32)
    for y in prange(h):
        for x in range(w):
            k = I[y, x]; a, b = A[y, x], B[y, x]; c = 1 - a - b; hx, hy, hz = -gu[y, x], -gv[y, x], 1.0
            if kind[k] > 0: tx, ty = (-su * gu[y, x], sv * gv[y, x]) if swap else (-sv * gv[y, x], su * gu[y, x]); tz = 1.0
            else:
                lx, ly, lz = (N[k, 0, 0] * c + N[k, 1, 0] * a + N[k, 2, 0] * b), (N[k, 0, 1] * c + N[k, 1, 1] * a + N[k, 2, 1] * b), (N[k, 0, 2] * c + N[k, 1, 2] * a + N[k, 2, 2] * b); l = 1 / math.sqrt(lx * lx + ly * ly + lz * lz + 1e-20); lx *= l; ly *= l; lz *= l
                p, q = E1[k], E2[k]; ax, ay, az = q[1] * lz - q[2] * ly, q[2] * lx - q[0] * lz, q[0] * ly - q[1] * lx; bx, by, bz = ly * p[2] - lz * p[1], lz * p[0] - lx * p[2], lx * p[1] - ly * p[0]
                Tx, Ty, Tz = ax * S1[k, 0] + bx * S2[k, 0], ay * S1[k, 0] + by * S2[k, 0], az * S1[k, 0] + bz * S2[k, 0]; Bx, By, Bz = -(ax * S1[k, 1] + bx * S2[k, 1]), -(ay * S1[k, 1] + by * S2[k, 1]), -(az * S1[k, 1] + bz * S2[k, 1])
                m = max(Tx * Tx + Ty * Ty + Tz * Tz, Bx * Bx + By * By + Bz * Bz, 1e-20); m = 1 / math.sqrt(m); Tx *= m; Ty *= m; Tz *= m; Bx *= m; By *= m; Bz *= m; l = 1 / math.sqrt(hx * hx + hy * hy + 1); hx *= l; hy *= l; hz = l
                X1, Y1, Z1 = By * lz - Bz * ly, Bz * lx - Bx * lz, Bx * ly - By * lx; det = Tx * X1 + Ty * Y1 + Tz * Z1
                if abs(det) < 1e-6: tx, ty, tz = 0.0, 0.0, 1.0
                else: tx = (hx * X1 + hy * Y1 + hz * Z1) / det; ty = (hx * (ly * Tz - lz * Ty) + hy * (lz * Tx - lx * Tz) + hz * (lx * Ty - ly * Tx)) / det; tz = max((hx * (Ty * Bz - Tz * By) + hy * (Tz * Bx - Tx * Bz) + hz * (Tx * By - Ty * Bx)) / det, .08)
            l = 1 / math.sqrt(tx * tx + ty * ty + tz * tz + 1e-20); out[y, x, 0] = tx * l; out[y, x, 1] = ty * l; out[y, x, 2] = tz * l
    return out


def horizon(H, k, reach=26.0):
    """Ambient occlusion of a height field with k samples per mm."""
    acc = np.zeros_like(H); n = 16; st = np.array([.5, 1.0, 1.8, 2.8, 4.5, 7, 11, 17, 26]); st = st[st <= reach]; p = int(reach * k) + 2; G = np.pad(H, p, mode='edge'); h, w = H.shape
    for a in (np.arange(n) + .5) * 2 * math.pi / n:
        t = np.zeros_like(H)
        for s in st: dy, dx = int(round(math.sin(a) * s * k)), int(round(math.cos(a) * s * k)); t = np.maximum(t, (G[p + dy:p + dy + h, p + dx:p + dx + w] - H) / s)
        acc += t / np.sqrt(1 + t * t)
    return 1 - acc / n


# -------------------------------------------------------------------------------------------------------------- outlines
def quarter_back(v):
    """Like quarter(), but measured from the middle of the back."""
    quarter(v); T, vs = Shell.table['torso']; us = np.arange(-620, 621, 4.0); return float(np.interp(v, vs, [np.interp(.75 * Shell.NB, T['back'][:, j], us) for j in range(len(vs))]))


def poly(p, r=4.0, hmax=30, turn=7):
    """Closed outline from corners (u, v[, radius])."""
    return thin(ccw(round_poly(p, r)), hmax, turn)


def sym(p, r=4.0):
    """Closed outline from its right half (top centre ... bottom centre), corners rounded: points (u, v) or (u, v, radius)."""
    h = [tuple(q) if len(q) > 2 else (*q, r) for q in p]; return ccw(round_poly(h + [(-a, b, c) for a, b, c in h[::-1] if abs(a) > 1e-6], r))


def half(p, r=4.0): return thin(sym(p, r), 30, 7)


def off(P, d): return inset(thin(ccw(P), 8, 7), -d)                          # outline moved outwards by d


def shrink(C, d):
    """Convex corner polygon (CCW) with every edge moved inwards by d (a number or one per edge)."""
    C = ccw(C); n = len(C); e = np.roll(C, -1, 0) - C; e = unit(e); N = np.c_[-e[:, 1], e[:, 0]]; K = (N * C).sum(1) + d; return np.array([np.linalg.solve(np.stack([N[i - 1], N[i]]), [K[i - 1], K[i]]) for i in range(n)])


def clip_half(C, n, k):
    """Part of a polygon where n . p >= k."""
    out = []; m = len(C)
    for i in range(m):
        a, b = C[i], C[(i + 1) % m]; da, db = a @ n - k, b @ n - k
        if da >= 0: out.append(a)
        if (da >= 0) != (db >= 0): out.append(a + (b - a) * da / (da - db))
    return np.array(out) if len(out) > 2 else np.zeros((0, 2))


def tidy(C, eps=1.2):
    """Corners closer together than eps, or on a straight line, become one."""
    C = [np.asarray(c, float) for c in C]; go = True
    while go and len(C) > 3:
        go = False
        for i in range(len(C)):
            a, b, c = C[i - 1], C[i], C[(i + 1) % len(C)]
            if np.linalg.norm(b - c) < eps: C[i] = (b + c) / 2; del C[(i + 1) % len(C)]; go = True; break
            if abs(np.cross(np.r_[b - a, 0], np.r_[c - b, 0])[2]) < .035 * np.linalg.norm(b - a) * np.linalg.norm(c - b): del C[i]; go = True; break
    return np.array(C)


def gills(zone, pitch, open_, slope, v0, v1=None, least=9.0, tip=0.0):
    """Evenly spaced slanted openings that fill a zone: the zone is cut into bands v = v0 + n * pitch + slope * u, each open_ mm high (measured along v). zone: corner polygon (few points, nearly
    convex). least: shorter ones are left out. -> corner polygons"""
    Z = ccw(zone); n = np.array([-slope, 1.0]); s = Z @ n; out = []
    for i in range(-60, 61):
        a = v0 + i * pitch
        if a < s.min() - open_ or a > s.max() or (v1 is not None and a > v1): continue
        q = clip_half(clip_half(Z, n, a), -n, -(a + open_))
        if len(q) < 3: continue
        q = tidy(q); h = np.ptp(q @ n)
        if len(q) < 4 or np.ptp(q[:, 0]) < least or h < open_ * .80 or abs(area(q)) < .60 * open_ * np.ptp(q[:, 0]): continue          # no triangles in the corners
        out.append(ccw(q))
    return out


def clip0(P, closed=True):
    """The parts of a line with u >= 0."""
    P = np.vstack([P, P[:1]]) if closed else np.asarray(P, float); out, cur = [], []
    for a, b in zip(P[:-1], P[1:]):
        if a[0] >= 0 and not cur: cur = [a]
        if (a[0] >= 0) != (b[0] >= 0):
            c = a + (b - a) * a[0] / (a[0] - b[0]); c = np.array([0.0, c[1]])
            if a[0] >= 0: cur.append(c); out.append(cur); cur = []
            else: cur = [c, b]
        elif b[0] >= 0: cur.append(b)
    if cur: out.append(cur)
    if closed and len(out) > 1 and np.allclose(out[0][0], out[-1][-1]): out[0] = out.pop() + out[0][1:]
    return [np.array(x) for x in out if len(x) > 1]


# -------------------------------------------------------------------------------------------------------------------- maps
class Sheet:
    """The finished maps of one item (or of all small ones); charts are written into it by Relief.bake."""
    def __init__(self, w=2048, h=2048):
        self.W, self.H = w, h; self.mask = np.zeros((h, w, 4), np.float32); self.n = np.zeros((h, w, 3), np.float32) + [.5, .5, 1]; self.o = np.zeros((h, w, 3), np.float32) + [1, .7, 0]; self.used = np.zeros((h, w), bool)
        [self.patch(i, c, r) for i, (c, r) in enumerate((([0, 0, 1, 1], .30), ([0, 0, 0, 1], .30)))]          # two plain patches for emblems: colour 3 and colour 0

    def patch(self, i, c, rough): w = self.W; self.mask[16 * i:16 * i + 14, w - 14:] = c; self.o[16 * i:16 * i + 14, w - 14:] = [1, rough, 0]

    def maps(self): q = np.array([31, 31, 31, 47.0]); return np.round(np.clip(self.mask, 0, 1) * q) / q, self.n, self.o          # few steps: half the file

    def preview(self, cols=('474748', '5f5f60', 'e0381c', 'f4f4f0')):
        m, n, o = self.maps(); c = [np.array([int(x[i:i + 2], 16) / 255 for i in (0, 2, 4)]) for x in cols]; a = np.broadcast_to(c[0], (*m.shape[:2], 3)).copy()
        for i in range(3): a += (c[i + 1] - a) * m[..., i:i + 1]
        a = a * m[..., 3:] + 0.12 * (1 - m[..., 3:]); a += (0.72 - a) * o[..., 2:]; l = np.clip((n * 2 - 1) @ np.array([-.45, .55, .70]), 0, 1); return Image.fromarray((np.clip(a * (0.35 + 1.3 * l[..., None]) * o[..., :1], 0, 1) * 255).astype(np.uint8))


_noise = {}


def grain(shape, sig, seed=3):
    """Repeating noise, spread 1."""
    k = (round(sig, 3), seed)
    if k not in _noise: z = ndi.gaussian_filter(np.random.default_rng(seed).normal(size=(1024, 1024)).astype(np.float32), sig, mode='wrap'); _noise[k] = z / z.std()
    z = _noise[k]; return np.tile(z, (1 + shape[0] // 1024, 1 + shape[1] // 1024))[:shape[0], :shape[1]]


# ------------------------------------------------------------------------------------------------------------------ relief
class Relief:
    SS = int(os.environ.get('GEAR_SS', 2))                                     # samples per pixel; 1 for a quick look

    def __init__(self, sheet, side, box, at, k=4.0, su=1, sv=1, sh='torso', mirror=True, swap=False):
        """box: (u0, u1, v0, v1) in mm; at: pixel of the corner (u0, v0); u runs down the sheet (su = 1) or up (-1), v to the right (sv = 1) or left; swap: u to the right, v down."""
        self.swap = swap; self.S, self.side, self.box, self.at, self.k, self.su, self.sv, self.sh, self.mirror = sheet, side, box, at, k, su, sv, sh, mirror; u0, u1, v0, v1 = box; h, w = int(round((u1 - u0) * k)), int(round((v1 - v0) * k)); n = self.SS; self.h, self.w = h, w; f = np.float32
        self.u, self.v = (u0 + (np.arange(h * n) + .5) / k / n).astype(f), (v0 + (np.arange(w * n) + .5) / k / n).astype(f); self.U, self.V = np.meshgrid(self.u, self.v, indexing='ij'); z = self.U.shape; self.px = 1 / k / n
        self.H = np.zeros(z, f); self.C = np.zeros((*z, 3), f); self.A = np.ones(z, f); self.R = np.full(z, .6, f); self.M = np.zeros(z, f); self.O = np.ones(z, f); self.E = np.zeros(z, f); self.tint = (1, 0, 0); self.lines, self.pits, self.soft, self.marks = [], [], [], []; self.out = None; self.rim = None; self.wearable = np.zeros(z, f)

    def uv(self, q):
        q = np.asarray(q, float); u = np.abs(q[:, 0]) if self.mirror else q[:, 0]; a, b = self.sv * (q[:, 1] - self.box[2]) * self.k, self.su * (u - self.box[0]) * self.k; a, b = (b, a) if self.swap else (a, b); return np.stack([(self.at[0] + a) / self.S.W, (self.at[1] + b) / self.S.H], 1)

    # ---- places
    def win(self, P, pad=14.0):
        """Window of the grid around some points."""
        P = np.asarray(P, float); lo, hi = P.min(0) - pad, P.max(0) + pad; i0, i1 = np.searchsorted(self.u, [lo[0], hi[0]]); j0, j1 = np.searchsorted(self.v, [lo[1], hi[1]]); return slice(i0, i1), slice(j0, j1)

    def sd(self, P, pad=14.0, q=None):
        """Signed distance inside a window q (without q: on the whole grid; further than pad mm outside: just far)."""
        P = np.asarray(P, np.float64)
        if q is not None: return _sd(self.u[q[0]].astype(float), self.v[q[1]].astype(float), P)
        q = self.win(P, pad); d = np.full(self.H.shape, 99, np.float32); d[q] = _sd(self.u[q[0]].astype(float), self.v[q[1]].astype(float), P); return d

    def along(self, P, pad, q=None):
        q = q or self.win(P, pad); U, V = self.u[q[0]].astype(float), self.v[q[1]].astype(float); return (q, *_line(U, V, np.asarray(P, np.float64), np.ones((len(U), len(V)), bool)))

    lean = False                                                               # one ring less under the rim, where only the shirt sees it
    strap = None                                                               # Strap of gear_body_strap.py: the way of the shoulder strap on this half

    def cov(self, d): return np.clip(.5 - d / self.px, 0, 1)

    # ---- paint
    def paint(self, c, code=None, rough=None, q=Ellipsis):
        """Coverage 0 .. 1 -> colour, share of black, roughness, steel."""
        if code is not None:
            a = 1.0
            if isinstance(code, tuple): code, a = code
            col = {1: (1, 0, 0), 2: (0, 1, 0), 3: (0, 0, 1), 's': self.tint, 'k': self.tint}.get(code, (0, 0, 0)); a = {'k': 0.0, 's': .10}.get(code, 1.0) * a; C, A, M = self.C[q], self.A[q], self.M[q]
            for i in range(3): C[..., i] += (col[i] - C[..., i]) * c
            A += (a - A) * c; M += ((code == 'm') - M) * c
        if rough is not None: R = self.R[q]; R += (rough - R) * c

    # ---- loops for the triangles
    def loop(self, P, hmax=26, turn=20, soft=False): P = (self.strap.thin if self.strap else thin)(ccw(P), hmax, turn); self.lines.append(np.vstack([P, P[:1]])); self.soft.append(soft)

    def hide(self, P):
        """Loops and openings below a new layer are no longer needed."""
        P = ccw(P); o, s = [], []; w = lambda q: inside(P, q) & (poly_dist(P, q) > .5)
        for L, sf in zip(self.lines, self.soft):
            cur = []
            for p, k in zip(L, w(L)):
                if not k: cur.append(p)
                elif cur: o.append(np.array(cur)); s.append(sf); cur = []
            if cur: o.append(np.array(cur)); s.append(sf)
        self.lines = [x for x in o if len(x) > 1]; self.soft = [y for x, y in zip(o, s) if len(x) > 1]; self.pits = [x for x in self.pits if not w(x[0].mean(0)[None])[0]]

    # ---- layers
    def body(self, out, dom=None, h=9.0, r=4.5, rough=.86, code='s', under=(-6.0, 10.0), thin_=0.0):
        """The soft foam of a vest: flat, with a round roll along its edge that turns under. dom: where the triangles end when the foam runs on (over the shoulder). thin_: a strap of this thickness instead, open below."""
        self.out = out if dom is None else dom; self.full = out; q = self.win(out, 24); d = self.sd(out, q=q); d = self.strap.edge(q, d) if self.strap else d; s = np.clip(-d, 0, r); top = h(self.U[q], self.V[q]) if callable(h) else h; top = top + self.strap.dome(q) if self.strap else top; self.H[q] = top - (r - np.sqrt(np.maximum(r * r - (r - s) ** 2, 0))); self.dist = np.full(self.H.shape, 99, np.float32); self.dist[q] = d; self.R[:] = rough; self.paint(np.ones_like(self.H), code)
        for x in (1.0,) if thin_ else (1.0, .30): self.loop(off(out, -r * x), 30, 16, soft=True)
        self.rim = dict(r=r, base=under[0], unfold=under[1], thin=thin_); return self

    def tape(self, w=7.0, code='k', rough=.82, mm=.55, thread=2, step=4.4, rib=1.5, a=0.0):
        """Binding tape sewn round the edge: fine cross ribs, a seam near its inner border. It goes on over the unfolded underside of the rim."""
        o = thin(ccw(self.full), 3, 5); q = self.win(o, 12); D, T, _ = _line(self.u[q[0]].astype(float), self.v[q[1]].astype(float), np.vstack([o, o[:1]]).astype(np.float64), np.abs(self.dist[q] + w * .5) < w * .5 + 11.6); T = np.where(sstep(*self.strap.blend, self.strap.T[q]) * (np.abs(self.strap.S[q]) < 50) > .5, self.strap.T[q], T) if self.strap else T; d = self.dist[q]; e = -d - w; m = np.clip(-e / .5, 0, 1) * (d < 11); c = self.cov(e + .1) * (d < 11.5); H = self.H[q]
        rb = .5 + .5 * np.cos(2 * math.pi * T / rib); z = mm * m + .10 * m * rb; H += z; self.E[q] -= z; self.paint(c, code, rough, q); self.O[q] *= 1 - .22 * c * (1 - rb); O = self.O[q]; O *= 1 - .35 * np.clip(1 - np.abs(e) / .8, 0, 1); self.A[q] += a * c * rb; self.seam(q, np.abs(-d - w + 1.7), T, m, step, thread)

    def seam(self, q, d, t, m, step=4.4, code=2, w=.62, deep=.28):
        """Dashes of thread that sink into the cloth: d = distance to the seam, t = length along it."""
        f = np.clip(1.5 - d, 0, 1) * m; x = ((t / step) % 1 - .5) * step; on = np.clip(1 - np.maximum(np.abs(x) - step * .30, d - w * .5) / .22, 0, 1) * m; z = -deep * f * (1 - on) + on * (.30 - .30 * np.clip((d / w) ** 2, 0, 1) - .25 * (np.abs(x) / step / .33) ** 4); self.H[q] += z; self.E[q] -= z; self.O[q] *= 1 - .45 * f * (1 - on)
        if code is not None: self.paint(on * .9, code, .75, q)

    def stitch(self, P, closed=True, **k): P = np.vstack([P, P[:1]]) if closed else np.asarray(P, float); q, d, t, _ = self.along(P, 4); self.seam(q, d, t, np.ones_like(d), **k)

    def plate(self, P, top, c=1.6, drop=None, wall=8.0, code=0, rough=.58, round_=False, hmax=24, turn=18, d=None, hide=True, inner=None, wear=1.0, loops=True):
        """Hard plate: flat top(u, v) with a chamfer c mm wide that drops `drop` mm (round_: a quarter circle instead), then a steep wall. loops = 2: the chamfer only in the normal map (small parts). inner: keep the triangles' loops this far from the rim only."""
        P = np.asarray(P, float); q = self.win(P, 8); d = self.sd(P, q=q); s = -d; drop = c if drop is None else drop; t = top(self.U[q], self.V[q]) if callable(top) else top; H = self.H[q]
        e = (drop - np.sqrt(np.maximum(drop * drop - (drop * np.clip(1 - s / c, 0, 1)) ** 2, 0))) if round_ else drop * np.clip(1 - s / c, 0, 1); Z = (t - e - np.maximum(-s, 0) * wall).astype(np.float32); m = (Z > H) & (d < 5); o = off(P, .8); f = self.look(o); b = self.look(off(P, -c * .02), Z=(q, np.where(m, Z, H))); foot = float(np.clip(np.median(b - f) / wall, .35, 2.4))
        self.H[q] = np.where(m, Z, H); self.E[q] = np.where(m, 0, self.E[q]); a = self.cov(d - foot * .7) * m; self.paint(a, code, rough, q); O = self.O[q]; O += (1 - O) * a; W = self.wearable[q]; W += (wear - W) * a
        if loops:
            if hide: self.hide(off(P, foot))
            if loops != 2: self.loop(off(P, -c), hmax, turn, round_)
            if round_: self.loop(off(P, -c * .30), hmax, turn, True)
            self.loop(P, hmax, turn, False); self.loop(off(P, foot), hmax, turn, False)
        return d, q

    def look(self, P, Z=None):
        """Height at points."""
        q, H = Z if Z else ((slice(0, None), slice(0, None)), self.H); i, j = (np.asarray(P)[:, 0] - self.u[q[0]][0]) / self.px, (np.asarray(P)[:, 1] - self.v[q[1]][0]) / self.px; k = (np.asarray(P)[:, 0] >= 0) | (not self.mirror); return ndi.map_coordinates(H, [i[k], j[k]], order=1, mode='nearest')

    def step(self, P, mm, c=1.0, code=None, rough=None, real=False, hmax=26, turn=20, shade=0.0):
        """Field raised or sunk by mm with a crisp chamfer inside its outline; real: also in the triangles."""
        P = np.asarray(P, float); q = self.win(P, 3); d = self.sd(P, q=q); z = mm * np.clip(-d / c, 0, 1); self.H[q] += z
        if not real: self.E[q] -= z
        else: self.loop(P, hmax, turn); self.loop(off(P, -c), hmax, turn)
        if code is not None or rough is not None: self.paint(self.cov(d + c * .25), code, rough, q)
        if shade: self.O[q] *= 1 - shade * np.clip(-d / c, 0, 1)
        return d, q

    def groove(self, P, w=1.0, mm=-.6, closed=False, edge=.35, clip=None, code=None, rough=None):
        """Line drawn into the relief (maps only)."""
        P = np.vstack([P, P[:1]]) if closed else np.asarray(P, float); q, d, t, _ = self.along(P, w + 2); f = np.clip((w / 2 + edge - d) / edge, 0, 1)
        if clip is not None: f = f * np.clip(-clip[q] / 1.0, 0, 1)
        z = mm * f * f * (3 - 2 * f); self.H[q] += z; self.E[q] -= z; self.O[q] *= 1 - (.35 * f if mm < 0 else 0)
        if code is not None: self.paint(np.clip((w / 2 - d) / self.px + .5, 0, 1) * (1 if clip is None else clip[q] < 0), code, rough, q)

    def opening(self, C, floor, r=2.2, c=.9, wall=5.0, net='net', code=1, shade=.5, real=True, rough=.9, hmax=40, turn=46, lip=0.0):
        """One opening from its corners (CCW, nearly convex): chamfer, steep wall, floor. net: what lies behind it, see net()."""
        C = ccw(C); P = thin(ccw(round_poly([(*p, r) for p in C], r)), 6, 14); q = self.win(P, 3); d = self.sd(P, q=q); s = np.maximum(-d, 0); H = self.H[q]; f = floor(self.U[q], self.V[q]) if callable(floor) else floor; Z = np.maximum(H - np.minimum(s, c) - np.maximum(s - c, 0) * wall, np.minimum(f, H)).astype(np.float32); deep = float(np.median(H[d < 0]) - np.median(np.broadcast_to(f, H.shape)[d < 0])); w = c + max(0.0, deep - c) / wall
        self.H[q] = np.where(d < 0, Z, H); a = self.cov(d + w); self.wearable[q] *= 1 - self.cov(d + c)
        if lip: self.H[q] += lip * np.clip(1 - np.abs(d) / 1.4, 0, 1)
        if net: getattr(self, net)(q, a, code, shade, rough)
        else: self.paint(a, code, rough, q)
        if real: self.pits.append((thin(ccw(round_poly([(*p, r) for p in C], r)), hmax, turn), thin(ccw(round_poly([(*p, max(r - w, .4)) for p in shrink(C, w)], .4)), 60, 95, 4))); self.E[q] = np.where(d < 0, 0, self.E[q])
        else: self.E[q] += np.where(d < 0, H - Z, 0)

    # ---- cloths and foams, painted into a coverage a (0 .. 1) of a window q
    def net(self, q, a, code=1, shade=.5, rough=.9, pitch=3.3):
        """Spacer mesh: round eyelets in staggered rows, threads between them."""
        r = np.array([1.0, math.sqrt(3)]) * pitch; Q = np.stack([self.U[q], self.V[q]], -1); x = Q % r - r / 2; y = (Q - r / 2) % r - r / 2; d = np.sqrt(np.minimum((x * x).sum(-1), (y * y).sum(-1))); hole = 1 - sstep(pitch * .22, pitch * .36, d); th = np.clip(1 - np.abs(d - pitch * .43) / (pitch * .16), 0, 1); z = a * (-.75 * hole + .18 * th); self.H[q] += z; self.E[q] -= z
        self.paint(a, code, rough, q); A = self.A[q]; A *= 1 - a * (1 - shade * (1 - .80 * hole)); self.O[q] *= 1 - a * .45 * hole

    def knit(self, q, a, pitch=1.7, mm=.20, rough=.9, row=1.25):
        """Knitted loops: little V along v."""
        x, y = self.U[q] / pitch, self.V[q] / (pitch * row); f = np.abs((x % 1) - .5) * 2; w = (y + .42 * f) % 1; z = (.5 - .5 * np.cos(2 * math.pi * w)) ** .7 * (1 - .75 * f ** 3); z = a * mm * (z * 1.4 - .4); self.H[q] += z; self.E[q] -= z; self.O[q] *= 1 - a * .30 * np.clip(1 - (z / mm + .4), 0, 1); self.R[q] += (rough - self.R[q]) * a; return w, f

    def ribs(self, q, a, x, pitch=3.0, mm=.6, sharp=.8):
        """Elastic ribbing across the field x (mm)."""
        t = (.5 + .5 * np.cos(2 * math.pi * x / pitch)) ** sharp; z = a * mm * (t - .5); self.H[q] += z; self.E[q] -= z; self.O[q] *= 1 - a * .45 * (1 - t) ** 1.5

    def foam(self, zone, pitch=11.0, r=2.7, deep=3.2, clear=3.0, keep=(), rows=None, code='k', soft=.7, slot=1.0):
        """Evenly spaced round (slot > 1: long) holes punched through soft foam: all of one size, as many as fit with a clear border."""
        Z = ccw(zone); lo, hi = Z.min(0), Z.max(0); n = 0; vm = (lo[1] + hi[1]) / 2 if rows is None else rows; dv = pitch * .866
        for j in range(-60, 61):
            for i in range(-1 if self.mirror else -40, 41):
                c = np.array([(i + .5 * (j % 2)) * pitch, vm + j * dv])
                if (self.mirror and c[0] < -1e-6) or not inside(Z, c[None])[0] or poly_dist(Z, c[None])[0] < r * slot + clear or any((-1 if inside(k, c[None])[0] else 1) * poly_dist(k, c[None])[0] < r + clear for k in keep): continue
                q = self.win(c[None], r * slot + soft + 1); x, y = self.U[q] - c[0], self.V[q] - c[1]; y = np.sign(y) * np.maximum(np.abs(y) - r * (slot - 1), 0); d = np.hypot(x, y) - r; f = np.clip(-d / .9 + .1, 0, 1); z = -deep * f - .55 * np.clip(1 - np.maximum(d, 0) / soft, 0, 1) ** 2; self.H[q] += z; self.E[q] -= z; self.paint(self.cov(d + .5), code, .95, q); self.O[q] *= 1 - .72 * f; n += 1
        return n

    # ---- straps
    def webbing(self, path, w, mm=1.6, t0=-99.0, t1=1e4, code='k', rough=.80, soft=6.0, top=None, edge=.9, pitch=2.3, stripe=None, tint=.05, seam=True, sag=0.0, hmax=22, turn=16, loops=True):
        """Woven strap that lies on the relief along a path; soft: how far it bridges what is below; t0, t1: from where to where. -> distance, length along, offset, whole length, window, coverage"""
        c = spline(path).astype(float); q, d, t, s = self.along(c, w / 2 + 8); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; t1 = min(t1, l[-1]) if t1 < 1e4 else t1; e = np.maximum(np.maximum(d - w / 2, t0 - t), t - t1); G = (self.H + self.E)[q]
        Z = np.maximum(ndi.gaussian_filter(G, soft / self.px) + mm, G + .5) if soft else G + mm; Z = Z if top is None else top(self.U[q], self.V[q], t, Z); Z = Z - edge * np.clip(1 + e / edge, 0, 1) ** 2 - np.maximum(e, 0) * 6; H = self.H[q]; m = (Z > H) & (e < 3); self.H[q] = np.where(m, Z, H); self.E[q] = np.where(m, 0, self.E[q]); a = self.cov(e) * m; self.paint(a, code, rough, q); self.O[q] += (1 - self.O[q]) * a; self.wearable[q] *= 1 - a
        self.weave(q, a, t, s, w, pitch, tint, stripe, seam)
        if loops:
            T = unit(np.gradient(c, axis=0)); n = np.c_[-T[:, 1], T[:, 0]]; x = np.linspace(max(0, t0), min(l[-1], t1), 60); P, N = (np.stack([np.interp(x, l, a_[:, i]) for i in (0, 1)], 1) for a_ in (c, n)); o = np.vstack([P + N * w / 2, (P - N * w / 2)[::-1]]); o = ccw(o); self.hide(off(o, .8)); self.loop(off(o, -edge), hmax, turn); self.loop(off(o, .3), hmax, turn)
        return d, t, s, l[-1], q, a

    def weave(self, q, a, t, s, w, pitch=2.3, tint=.05, stripe=None, seam=True):
        """Woven threads of a strap (t along it, s across), coloured stripes, a seam along both edges."""
        x = s / (pitch * .5); k = np.floor(x); f = np.clip(1 - np.abs((x - k) - .5) * 1.7, 0, 1) ** .6; y = np.cos(2 * math.pi * (t / pitch + .5 * (k % 2))); z = a * .20 * y * f; self.H[q] += z; self.E[q] -= z; self.O[q] *= 1 - a * .30 * np.clip(.4 - y * f, 0, 1); self.A[q] += a * tint * np.clip(.5 + .5 * y * f, 0, 1)
        if stripe is not None: b = np.clip((stripe[1] / 2 - np.abs(np.abs(s) - stripe[0])) / .3 + .5, 0, 1) * a; self.paint(b * .92, stripe[2], .7, q)
        if seam: self.seam(q, np.abs(np.abs(s) - w / 2 + 2.6), t, a, 3.6, None, .5, .22)

    def screw(self, c, r=3.6, code='m', real=True):
        """Socket head screw in a round seat."""
        c = np.asarray(c, float); q = self.win(c[None], r * 1.6 + 1); x, y = self.U[q] - c[0], self.V[q] - c[1]; d = np.hypot(x, y); z = -1.3 * np.clip((r * 1.28 - d) / .5, 0, 1); z += 1.75 * np.clip((r - d) / .55, 0, 1); a = np.arctan2(y, x); hx = np.cos((a + .3) % (math.pi / 3) - math.pi / 6) * d; z -= 1.6 * np.clip((r * .50 - hx) / .25, 0, 1); self.H[q] += z; self.E[q] -= z
        self.paint(self.cov(d - r * 1.28), 'k', .6, q); self.paint(self.cov(d - r + .1), code, .34, q); self.paint(self.cov(hx - r * .50), 'k', .7, q); self.O[q] *= 1 - .55 * np.clip((r * 1.3 - d) / .5, 0, 1) * np.clip((d - r + .5) / .5, 0, 1) - .5 * np.clip((r * .5 - hx) / .3, 0, 1); self.wearable[q] *= 1 - self.cov(d - r * 1.28)

    def mark(self, M, c, size, mm=.8, code=3, rough=.30, bed=None):
        """The small bolt, raised; bed: (outline, code, rough) of a glossy field below it."""
        P = thin(ccw(round_poly(np.asarray(M) * size + np.asarray(c, float), .35)), 8, 20)
        if bed: self.step(bed[0], -.7, .7, bed[1], bed[2])
        q = self.win(P, 2); d = self.sd(P, q=q); z = mm * np.clip(-d / .45 + .3, 0, 1); self.H[q] += z; self.E[q] -= z; self.paint(self.cov(d), code, rough, q)

    def emblem(self, M, c, size, mm=.8, code=3):
        """The small bolt as a raised part of its own: it is the same way round on both halves."""
        P = thin(ccw(round_poly(np.asarray(M) * size + np.asarray(c, float), .5)), 60, 60); top = float(np.median(self.look(np.abs(P))))
        n = [max(1, int(np.ceil(np.linalg.norm(b - a) / 4.5))) for a, b in zip(P, np.roll(P, -1, 0))]; P = np.vstack([a + (b - a) * (np.arange(k) / k)[:, None] for a, b, k in zip(P, np.roll(P, -1, 0), n)])        # short edges: it follows the bend of every rider, otherwise the ground comes through it
        self.marks.append((P, top, mm, code))

    def use(self, amount=.22, seed=5):
        """Small traces of use on hard plates: worn edges and a few scuffs, brighter and duller."""
        s = 1 / self.px; H = ndi.gaussian_filter(self.H + 0, .30 * s); edge = np.clip((H - ndi.gaussian_filter(H, .75 * s)) * 7.0 - .75, 0, 1); z = self.H.shape; n = .30 * grain(z, 4.0 * s, seed) + .40 * grain(z, .8 * s, seed + 1) + .45 * grain(z, .3 * s, seed + 2); w = np.clip(edge * np.clip(n * 1.1 + .10, 0, 1.2), 0, 1) * self.wearable; self.M += (1 - self.M) * w * amount; self.R += (.75 - self.R) * np.clip(edge * self.wearable * .25 + w * .5, 0, 1) * .5; g = grain(z, .24 * s, seed + 3) * self.wearable * (self.R > .40); self.R += .02 * g; self.H += .010 * g; self.E -= .010 * g          # fine grain of moulded plastic

    # ---- triangles
    def deep3(self, q, h): X, _ = shell(self.sh, 'kaan').at(q, h, self.side); return X

    def mesh(self, tol=.60, size=34.0, rounds=16, gap=4.5, edge=(24, 17), wall=None, trace=False):
        """Triangles along the loops, closer where the shape bent round the rider leaves them. wall(p): no rim there (inner ends)."""
        st_ = self.strap; O = (st_.thin if st_ else thin)(ccw(self.out), *edge) if edge else ccw(self.out); Q = clip0(O)[0] if self.mirror and O[:, 0].min() < 0 else O; Q, row = st_.close(Q) if st_ else (Q, None); self.Q0 = Q; ln, sf = [], []
        for P, s in zip(self.lines, self.soft):
            for x in (clip0(P, False) if self.mirror else [P]):
                for y in self.cut(x, Q): ln.append(y); sf.append(s)
        pit = [x for a, b in self.pits for p in (a, b) for x in (clip0(p) if self.mirror and p[:, 0].min() < 0 else [np.vstack([p, p[:1]])])]; lo, hi = Q.min(0), Q.max(0); X = np.array([(lo[0] + (i + .5 * (j % 2)) * size, lo[1] + (j + .5) * size * .866) for j in range(int((hi[1] - lo[1]) / size / .866) + 1) for i in range(int((hi[0] - lo[0]) / size) + 1)]); fix = np.vstack([Q, *ln, *pit]); X = X[inside(Q, X) & (poly_dist(Q, X) > 7) & (cKDTree(fix).query(X)[0] > size * .36)]; X = np.vstack([X[st_.of(X)[:, 0] < st_.sewn - 8], st_.inner()]) if st_ else X
        st = 6; G = ndi.uniform_filter(self.H + self.E, 3); gu, gv = self.u[st // 2::st].astype(float), self.v[st // 2::st].astype(float); G = G[st // 2::st, st // 2::st]; gg = np.stack(np.meshgrid(gu, gv, indexing='ij'), -1).reshape(-1, 2); ok = inside(Q, gg); X3 = np.zeros((len(gg), 3)); N3 = np.zeros((len(gg), 3)); sh = shell(self.sh, 'kaan'); X3[ok], N3[ok] = sh.at(gg[ok], G.reshape(-1)[ok], self.side)
        for it in range(rounds):
            P, F = self.cdt(Q, [*ln, *pit], X); h = self.high(P)
            if it == rounds - 1: break
            p3 = self.deep3(P, h); px = np.stack([(P[:, 1] - gv[0]) / (gv[1] - gv[0]) + .5, (P[:, 0] - gu[0]) / (gu[1] - gu[0]) + .5], 1); I, a, b = (x.reshape(-1) for x in _raster(px, F, len(gu), len(gv))); k = np.nonzero((I >= 0) & ok)[0]; f = F[I[k]]; w = np.stack([1 - a[k] - b[k], a[k], b[k]], 1); e = np.zeros(len(gg)); e[k] = np.abs((((p3[f] * w[..., None]).sum(1) - X3[k]) * N3[k]).sum(1)); e = e.reshape(len(gu), len(gv)); pk = (e > tol) & (e >= ndi.maximum_filter(e, 5)); i, j = np.nonzero(pk)
            if not len(i): break
            c = np.stack([gu[i], gv[j]], 1); o = np.argsort(-e[i, j]); c = c[o]; c[:, 0] = np.where(c[:, 0] < gap * .6, 0, c[:, 0]) if self.mirror else c[:, 0]; c = c[cKDTree(np.vstack([P, Q])).query(c)[0] > gap]; add = []          # close to the middle: a point on the middle line
            if len(c):
                T = cKDTree(c); dead = np.zeros(len(c), bool)
                for n in range(len(c)):
                    if dead[n]: continue
                    add.append(c[n]); dead[T.query_ball_point(c[n], gap * 1.7)] = True
            if trace: print('   round', it, len(F), 'worst', round(float(e.max()), 2), 'new', len(add), flush=True)
            if not add: break
            X = np.vstack([X, add])
        if os.environ.get('GEAR_TRACE'): print('   points: outline', len(Q), 'loops', sum(len(x) for x in ln), 'in', len(ln), 'openings', sum(len(x) for x in pit), 'in', len(pit), 'free', len(X), 'all', len(P), 'triangles', len(F), 'rounds', it, flush=True)
        # flat triangles with the rim that turns under; chart: places in the picture
        T3 = np.c_[P, h]; ch = P.copy(); F = F.copy(); soft = np.zeros(len(P), bool)
        if any(sf): soft |= cKDTree(np.vstack([x for x, s in zip(ln, sf) if s])).query(P)[0] < .01
        self.kind = np.zeros(len(F), int)
        if self.rim:
            q = ccw(self.Q0); n = len(q); e = [i for i in range(n) if not (self.mirror and q[i][0] < 1e-6 and q[(i + 1) % n][0] < 1e-6) and not (wall and wall(q[i]) and wall(q[(i + 1) % n])) and not (row is not None and row[0] <= i < row[-1])]; top = self.high(q); r, base, un = self.rim['r'], self.rim['base'], self.rim['unfold']; idx = cKDTree(P).query(q)[1]; soft[idx] = True; nx = inset(q, 1.0) - q; nx[:, 0] = np.where(np.abs(q[:, 0]) < 1e-6, 0, nx[:, 0]); nx = nx if row is None else np.vstack([nx[:row[0]], unit(q[row[1]] - q[row[0]]), nx[row[1:-1]], unit(q[row[-2]] - q[row[-1]]), nx[row[-1] + 1:]]); R = [idx]; add3, addc = [], []
            th = self.rim['thin']
            rings = ((.1, top - th * .45, .9), (.5, top - th, 1.8), (3.0, top - th, 4.0)) if th else ((r * .22, top - r * .75, r * .9), (r * .9, np.minimum(top - r * 1.6, 1.0), r * 1.9), (r * 1.3, np.full(n, base), un)); rings = rings if not self.lean else rings[:2] if th else (rings[0], (r * 1.15, np.full(n, base), un))
            for i_, h_, u_ in rings: R.append(len(T3) + sum(len(x) for x in add3) + np.arange(n)); add3.append(np.c_[q + nx * i_, h_]); addc.append(q - nx * u_)
            T3 = np.vstack([T3, *add3]); ch = np.vstack([ch, *addc]); soft = np.r_[soft, np.ones(len(rings) * n, bool)]; f = []
            for a_, b_ in zip(R[:-1], R[1:]):
                for i in e: j = (i + 1) % n; f += [(a_[i], b_[i], a_[j]), (a_[j], b_[i], b_[j])]
            F = np.vstack([F, f]); self.kind = np.r_[self.kind, np.ones(len(f), int)]; u, k = np.unique(F, return_inverse=True); T3, ch, soft, F = T3[u], ch[u], soft[u], k.reshape(-1, 3)
        self.T3, self.ch, self.F3, self.ids = self.split(T3, ch, F, soft); self.tris = len(self.F3) * (1 + self.mirror); return self

    def split(self, P, ch, F, soft, hard=38.0, softer=80.0):
        """A point gets one normal per group of triangles that meet smoothly; across a crisp edge it is doubled."""
        fn = unit(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])); ed = {}
        for k, f in enumerate(F):
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])): ed.setdefault((min(a, b), max(a, b)), []).append(k)
        par = {}

        def find(x):
            while par.setdefault(x, x) != x: par[x] = par[par[x]]; x = par[x]
            return x
        c1, c2 = math.cos(hard * RAD), math.cos(softer * RAD)
        for (a, b), k in ed.items():
            if len(k) == 2 and fn[k[0]] @ fn[k[1]] > (c2 if soft[a] and soft[b] else c1):
                for v in (a, b): par[find((v, k[0]))] = find((v, k[1]))
        new, src, Fn = {}, [], np.zeros_like(F)
        for k, f in enumerate(F):
            for i, v in enumerate(f):
                r = find((v, k))
                if r not in new: new[r] = len(src); src.append(v)
                Fn[k, i] = new[r]
        src = np.array(src); cnt = {}; ids = np.array([cnt.__setitem__(s, cnt.get(s, -1) + 1) or cnt[s] for s in src]); return P[src], ch[src], Fn, ids

    @staticmethod
    def cut(L, Q):
        """Pieces of a line inside the outline, 1 mm away from it."""
        d = inside(Q, L) & ((poly_dist(Q, L) > 1.0) | (L[:, 0] < 1e-6)); out, cur = [], []
        for p, k in zip(L, d):
            if k: cur.append(p)
            elif cur: out.append(np.array(cur)); cur = []
        if cur: out.append(np.array(cur))
        return [x for x in out if len(x) > 1]

    @staticmethod
    def cdt(Q, L, X):
        V, E, o = [Q], [(i, (i + 1) % len(Q)) for i in range(len(Q))], len(Q)
        for l in L: V.append(l); E += [(o + i, o + i + 1) for i in range(len(l) - 1)]; o += len(l)
        V.append(X); P = np.vstack(V); c, sc = P.min(0), np.ptp(P, axis=0).max(); v, _, f, _, _, _ = delaunay_2d_cdt([Vector(p) for p in (P - c) / sc], E, [], 0, 1e-5, True); v = np.array([list(x) for x in v]) * sc + c; v[np.abs(v[:, 0]) < .02, 0] = 0; f = np.array([t for t in f if len(t) == 3], int); m = v[f].mean(1); f = f[inside(Q, m)]
        d1, d2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]; a = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; f[a < 0] = f[a < 0][:, ::-1]; f = f[np.abs(a) > .004]; u, k = np.unique(f, return_inverse=True); return v[u], k.reshape(-1, 3)

    def high(self, P):
        if not hasattr(self, '_G') or self._G[0] is not self.H: self._G = (self.H, self.H + self.E)
        i, j = (np.abs(P[:, 0]) - self.u[0] if self.mirror else P[:, 0] - self.u[0]) / self.px, (P[:, 1] - self.v[0]) / self.px; return ndi.map_coordinates(self._G[1], [i, j], order=1, mode='nearest')

    # ---- maps
    def bake(self, item, weights=None, rigid=0.0, places=None, soften=.16, ao_reach=26.0, name=''):
        """Mesh into the item, maps into the sheet. places: [(shell, side, sign, du, dv, weights)] = copies on other body parts (sign -1 = mirror image). -> parts"""
        P, ch, F = self.T3, self.ch, self.F3; fc = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N = np.zeros_like(P); [np.add.at(N, F[:, k], fc) for k in range(3)]
        if self.mirror: N[np.abs(P[:, 0]) < 1e-6, 0] = 0
        N = unit(N); n = self.SS; hh, ww = self.h * n, self.w * n; px = np.stack([(ch[:, 1] - self.box[2]) * self.k * n, (ch[:, 0] - self.box[0]) * self.k * n], 1); I, a, b = _raster(px, F, hh, ww); ok = I >= 0; i = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True); I, a, b = I[tuple(i)], a[tuple(i)], b[tuple(i)]; i = None
        H = ndi.gaussian_filter(self.H, soften / self.px); gu, gv = np.gradient(H, self.px); e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]; c0 = lambda q: np.stack([self.su * q[:, 0], self.sv * q[:, 1]] if self.swap else [self.sv * q[:, 1], self.su * q[:, 0]], 1); s1, s2 = c0(ch[F[:, 1]] - ch[F[:, 0]]), c0(ch[F[:, 2]] - ch[F[:, 0]])          # texture axes: x to the right, y down
        out = _tangent(I.astype(np.int32), a, b, N[F].astype(np.float64), e1.astype(np.float64), e2.astype(np.float64), s1.astype(np.float64), s2.astype(np.float64), gu, gv, self.kind.astype(np.int32), float(self.su), float(self.sv), self.swap)
        box = lambda x: x.reshape(self.h, n, self.w, n, -1).mean((1, 3)); t = unit(box(out)); z = box(ndi.gaussian_filter(self.H, .5))[..., 0]; ao = np.clip(horizon(z, self.k, ao_reach) * 1.10, 0, 1) * box(self.O)[..., 0]; D = getattr(self, 'dist', None); used = box(ok.astype(np.float32))[..., 0] > 0; near = ndi.binary_dilation(used, iterations=3)
        if self.rim is not None: d = box(D)[..., 0]; ao = np.where(d > 0, np.clip(1 - .55 * np.clip(d / 9, 0, 1), 0, 1) * box(self.O)[..., 0], ao)
        A = box(self.A)[..., 0] * (.40 + .60 * np.clip(ao * 1.25 - .10, 0, 1)); C = box(self.C); R = np.clip(box(self.R)[..., 0], .05, 1); Mt = np.clip(box(self.M)[..., 0], 0, 1); ys, xs = np.nonzero(near); a_, b_ = (self.su * (ys + .5), self.sv * (xs + .5)) if self.swap else (self.sv * (xs + .5), self.su * (ys + .5)); X_ = np.floor(self.at[0] + a_).astype(int); Y_ = np.floor(self.at[1] + b_).astype(int); q = (X_ >= 0) & (Y_ >= 0) & (X_ < self.S.W) & (Y_ < self.S.H)
        if (~q).any() and used[ys[~q], xs[~q]].any(): print('  chart over the edge of the sheet:', name or self.side)
        X_, Y_, ys, xs = X_[q], Y_[q], ys[q], xs[q]; cl = self.S.used[Y_, X_] & used[ys, xs]
        if cl.any(): print('  charts overlap:', name or self.side, int(cl.sum()), 'px')
        q = ~self.S.used[Y_, X_] | used[ys, xs]; X_, Y_, ys, xs = X_[q], Y_[q], ys[q], xs[q]; self.S.used[Y_, X_] |= used[ys, xs]; self.S.mask[Y_, X_] = np.c_[C[ys, xs], A[ys, xs]]; self.S.n[Y_, X_] = t[ys, xs] * .5 + .5; self.S.o[Y_, X_] = np.stack([np.clip(ao, .08, 1), R, Mt], -1)[ys, xs]
        return self.place(item, weights, rigid, places) if item is not None else None

    def place(self, item, weights=None, rigid=0.0, places=None):
        """Puts the triangles (once more) into an item."""
        P, ch, F, G = self.T3, self.ch, self.F3, self.ids; out = []; U = self.uv(ch)
        if self.mirror: c = np.abs(P[:, 0]) > 1e-6; m = np.arange(len(P)); m[c] = len(P) + np.arange(c.sum()); P, U, G, F = np.vstack([P, P[c] * [-1, 1, 1]]), np.vstack([U, U[c]]), np.r_[G, G[c]], np.vstack([F, m[F][:, ::-1]])
        G = G if not getattr(self, 'seam_u', 0) else np.where(np.abs(P[:, 0]) > self.seam_u - .05, 0, G)
        for sh, side, sg, du, dv, w in places or [(self.sh, self.side, 1, 0, 0, weights)]:
            p = item.part(sh, side, rigid=rigid, weights=w); p.baked = True; p.wrap = getattr(self, 'seam_u', None); p.meet = self.strap.meets(P) if self.strap else None; o = p.add(P[:, :2] * [sg, 1] + [du, dv], P[:, 2], U, F if sg > 0 else F[:, ::-1], 0); p.G[o:] = G; out.append(p)
            for M, h, mm, code in self.marks: m = item.part(sh, side, rigid=rigid, weights=w); m.baked = True; plate(m, M + [du, dv], h + mm + .4, h - 1.2, .45, size=6.5, raw=True, uv=lambda q, code=code: np.tile([1 - 7 / self.S.W, (7 if code == 3 else 23) / self.S.H], (len(q), 1))); out.append(m)
        return out
