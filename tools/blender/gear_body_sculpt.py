"""Relief sculpting for the chest protectors: a shell is modelled as a fine height field over the flat shell space (5 samples per mm) with signed distances
(sharp creases, rounded edges, slanted openings of real depth); from it come a light mesh whose edges follow the creases, and the normal, occlusion and
paint maps, baked exactly against the smooth normals of that mesh.

  S = Sheet(w, h); s = Sculpt(S, 'front', (u0, u1, v0, v1), (x, y), k=3.2)     half a side (u >= 0), the other half is its mirror image
  s.body(outline, ...); s.plate(...); s.frame(...); s.grid(...); s.band(...)   layers from the skin outwards, each leaves its crease loops
  s.relief(mm)                                                                 fine relief for the maps only
  s.low(tol); s.bake(item)                                                     light mesh, then the maps
Codes: 0 .. 3 = colours of the paint; 'k' = fixed near black (alpha 0); 's' = soft foam: near black with a breath of colour 1; 'm' = metal; (code, alpha) = darkened colour.
"""
from gear_body_parts import *
from numba import njit, prange
from PIL import Image
from gear_head_tex import noise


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
def _line(U, V, P):
    """Distance to an open polyline, arc length of the nearest point and signed offset from it."""
    n = len(P); L = np.zeros(n)
    for a in range(1, n): L[a] = L[a - 1] + math.hypot(P[a, 0] - P[a - 1, 0], P[a, 1] - P[a - 1, 1])
    D, T, S = np.empty((len(U), len(V)), np.float32), np.empty((len(U), len(V)), np.float32), np.empty((len(U), len(V)), np.float32)
    for i in prange(len(U)):
        for j in range(len(V)):
            x, y = U[i], V[j]; m = 1e18; at = 0.0; sg = 1.0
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


def quarter_back(v):
    """Like quarter(), but measured from the middle of the back."""
    quarter(v); T, vs = Shell.table['torso']; us = np.arange(-620, 621, 4.0); return float(np.interp(v, vs, [np.interp(.75 * Shell.NB, T['back'][:, j], us) for j in range(len(vs))]))


def poly(p, r=4.0):
    """Closed outline from corners (u, v[, radius])."""
    return thin(ccw(round_poly(p, r)), 30, 7)


def half(p, r=4.0):
    """Symmetric outline from its right half, top centre ... bottom centre."""
    return thin(sym(p, r), 30, 7)


def off(P, d): return inset(thin(ccw(P), 10, 7), -d)                         # outline moved outwards by d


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
    """The finished maps of one item; charts are written into it by Sculpt.build."""
    def __init__(self, w=2048, h=1024):
        self.W, self.H = w, h; self.mask = np.zeros((h, w, 4), np.float32); self.n = np.zeros((h, w, 3), np.float32) + [.5, .5, 1]; self.o = np.zeros((h, w, 3), np.float32) + [1, .6, 0]; self.used = np.zeros((h, w), bool)

    def maps(self): q = np.array([31, 31, 31, 47.0]); return np.round(np.clip(self.mask, 0, 1) * q) / q, self.n, self.o          # few steps: half the file

    def preview(self, cols=('23272c', '3a4148', 'e0381c', 'f4f4f0')):
        m, n, o = self.maps(); c = [np.array([int(x[i:i + 2], 16) / 255 for i in (0, 2, 4)]) for x in cols]; a = np.broadcast_to(c[0], (*m.shape[:2], 3)).copy()
        for i in range(3): a += (c[i + 1] - a) * m[..., i:i + 1]
        a = a * m[..., 3:] + 0.10 * (1 - m[..., 3:]); a += (0.72 - a) * o[..., 2:]; l = np.clip((n * 2 - 1) @ np.array([-.45, .55, .70]), 0, 1); return Image.fromarray((np.clip(a * (0.35 + 1.3 * l[..., None]) * o[..., :1], 0, 1) * 255).astype(np.uint8))


def horizon(H, k, reach=26.0):
    """Ambient occlusion of a height field with k samples per mm."""
    acc = np.zeros_like(H); n = 14; st = np.array([.8, 1.6, 2.8, 4.5, 7, 11, 17, 26]); st = st[st <= reach]; p = int(reach * k) + 2; G = np.pad(H, p, mode='edge'); h, w = H.shape
    for a in np.arange(n) * 2 * math.pi / n:
        t = np.zeros_like(H)
        for s in st: dy, dx = int(round(math.sin(a) * s * k)), int(round(math.cos(a) * s * k)); t = np.maximum(t, (G[p + dy:p + dy + h, p + dx:p + dx + w] - H) / s)
        acc += t / np.sqrt(1 + t * t)
    return 1 - acc / n


# ------------------------------------------------------------------------------------------------------------------ sculpt
class Sculpt:
    SS = 2

    def __init__(self, sheet, side, box, at, k=2.47, su=1, sv=1, sh='torso', mirror=True, soft=.42):
        """box: (u0, u1, v0, v1) in mm; at: pixel of the corner (u0, v0); u runs down the sheet (su = 1) or up (-1), v to the right (sv = 1) or left."""
        self.S, self.side, self.box, self.at, self.k, self.su, self.sv, self.sh, self.mirror = sheet, side, box, at, k, su, sv, sh, mirror; u0, u1, v0, v1 = box; h, w = int(round((u1 - u0) * k)), int(round((v1 - v0) * k)); n = self.SS; self.h, self.w = h, w
        self.u, self.v = u0 + (np.arange(h * n) + .5) / k / n, v0 + (np.arange(w * n) + .5) / k / n; self.U, self.V = np.meshgrid(self.u.astype(np.float32), self.v.astype(np.float32), indexing='ij'); z = self.U.shape; self.px = 1 / k / n
        self.H = np.zeros(z, np.float32); self.C = np.zeros((*z, 3), np.float32); self.A = np.ones(z, np.float32); self.R = np.full(z, .5, np.float32); self.M = np.zeros(z, np.float32); self.O = np.ones(z, np.float32); self.E = np.zeros(z, np.float32); self.soft = soft; self.tint = (1, 0, 0); self.lines, self.pits = [], []; self.out = None

    def uv(self, q):
        q = np.asarray(q, float); u = np.abs(q[:, 0]) if self.mirror else q[:, 0]; return np.stack([(self.at[0] + self.sv * (q[:, 1] - self.box[2]) * self.k) / self.S.W, (self.at[1] + self.su * (u - self.box[0]) * self.k) / self.S.H], 1)

    def sd(self, P, pad=16.0):
        """Signed distance on the whole grid; further than pad mm outside: just far."""
        P = np.asarray(P, float); lo, hi = P.min(0) - pad, P.max(0) + pad; i0, i1 = np.searchsorted(self.u, [lo[0], hi[0]]); j0, j1 = np.searchsorted(self.v, [lo[1], hi[1]]); d = np.full(self.H.shape, 99, np.float32); d[i0:i1, j0:j1] = _sd(self.u[i0:i1], self.v[j0:j1], P); return d

    def cov(self, d): return np.clip(.5 - d / self.px, 0, 1)

    def paint(self, c, code, rough=None):
        """Coverage 0 .. 1 -> colour, darkening, roughness, metal."""
        al = 1.0
        if isinstance(code, tuple): code, al = code
        col = {1: (1, 0, 0), 2: (0, 1, 0), 3: (0, 0, 1), 's': self.tint, 'k': self.tint}.get(code, (0, 0, 0)); al = {'k': 0.0, 's': self.soft}.get(code, 1.0) * al
        for i in range(3): self.C[..., i] += (col[i] - self.C[..., i]) * c
        self.A += (al - self.A) * c; self.M += ((code == 'm') - self.M) * c
        if rough is not None: self.R += (rough - self.R) * c

    def loop(self, P, hmax=42, turn=32): P = thin(ccw(P), hmax, turn); self.lines.append(np.vstack([P, P[:1]]))

    def hide(self, P):
        """Crease lines and openings below a new layer are no longer needed."""
        P = ccw(P); o = []; w = lambda q: inside(P, q) & (poly_dist(P, q) > .8)
        for L in self.lines:
            cur = []
            for p, k in zip(L, w(L)):
                if not k: cur.append(p)
                elif cur: o.append(np.array(cur)); cur = []
            if cur: o.append(np.array(cur))
        self.lines = [x for x in o if len(x) > 1]; self.pits = [x for x in self.pits if not w(x[0].mean(0)[None])[0]]

    # ---- layers
    def body(self, out, dom=None, lining=5.5, h0=2.6, h=8.0, r=3.6, code='s', rough=.80, line=2):
        """Soft foam with rounded edges on a coloured lining that peeks out all around. dom: where the mesh ends (open ends over the shoulder)."""
        self.out = out if dom is None else dom; d = self.sd(out, 60); self.H[:] = h0 - .9 * np.clip(1 + d / 1.2, 0, 1) ** 2; self.paint(np.ones_like(d), line, .9); y, x = np.mgrid[0:self.H.shape[0], 0:self.H.shape[1]] * self.px
        wv = np.cos(2 * math.pi * (x + 2.2 * np.abs((y / 7.0) % 2 - 1)) / 2.6); self.H += .22 * wv; self.O *= .80 + .20 * wv; self.skin(off(out, -lining), h, r, code, rough); return self

    def skin(self, P, top, r=1.8, code=0, rough=.4, slope=5.0, foot=1.6, loops=(1, 1), hmax=42, turn=32, d=None):
        """One layer with a rounded rim: top(u, v) = height. d: distance field instead of an outline (then without loops)."""
        given = d is not None; d = d if given else self.sd(P); t = top(self.U, self.V) if callable(top) else top if np.ndim(top) else np.full_like(d, top); e = np.clip(d + r, 0, r); Z = t - (r - np.sqrt(np.maximum(r * r - e * e, 0))) - np.maximum(d, 0) * slope; m = (Z > self.H) & (d < 6)
        self.H = np.where(m, Z, self.H).astype(np.float32); self.E *= ~m; c = self.cov(d - .6) * m; self.paint(c, code, rough); self.O += (1 - self.O) * c
        if not given: self.hide(P)
        if not given and loops[0]: self.loop(off(P, -r * .62), hmax=hmax, turn=turn)
        if not given and loops[1]: self.loop(off(P, foot), hmax=hmax, turn=turn)
        return d

    plate = skin

    def frame(self, out, inn, edge, crest, field, wall=3.2, code=0, rough=.28, fcode=(0, .60), frough=.32, flat=.86, hmax=42, turn=32):
        """Shell with a broad bevel that climbs from the outer edge to a crest around a deep field. edge, crest: heights; field(u, v) = height inside."""
        a, b = self.sd(out), self.sd(inn); t = np.clip(-a / np.maximum(-a + np.maximum(b, 0), .01) / flat, 0, 1); f = field(self.U, self.V) if callable(field) else field; Z = edge + (crest - edge) * t; Z = Z + (np.minimum(f, Z) - Z) * sstep(0, 1, np.clip(-b / wall, 0, 1)); Z = ndi.gaussian_filter(Z, .35 / self.px)
        self.skin(out, Z, 1.6, code, rough, hmax=hmax, turn=turn); self.paint(self.cov(b + wall * .75), fcode, frough); self.loop(off(inn, .5), hmax=hmax, turn=turn); self.loop(off(inn, -wall), hmax=hmax, turn=turn); return a, b

    def rib(self, out, inn, mm, c1=1.6, c2=3.0, code=0, rough=.3, hmax=42, turn=32, clip=None, loops=True):
        """Raised frame between two outlines, chamfered on both sides."""
        a, b = self.sd(out), self.sd(inn); t = np.clip(np.minimum(-a / c1, b / c2), 0, 1); t = t if clip is None else t * np.clip(-self.sd(clip) / 2, 0, 1); self.H += mm * t; self.paint(self.cov(np.maximum(a, -b)), code, rough)
        if loops: self.loop(off(out, -c1), hmax=hmax, turn=turn); self.loop(off(inn, c2), hmax=hmax, turn=turn); self.loop(off(inn, -.2), hmax=hmax, turn=turn)

    def field(self, P, mm, c=2.0, code=None, rough=None, shade=0.0, loops=False, clip=None):
        """Raised or sunk area with a straight chamfer inside its outline."""
        d = self.sd(P); d = d if clip is None else np.maximum(d, clip); self.H += mm * np.clip(-d / c, 0, 1)
        if code is not None: self.paint(self.cov(d), code, rough)
        if shade: self.O *= 1 - shade * np.clip(-d / c, 0, 1)
        if loops: self.loop(off(P, .2)); self.loop(off(P, -c))
        return d

    def groove(self, P, w=1.0, mm=-.6, closed=False, soft=.5, clip=None):
        P = np.vstack([P, P[:1]]) if closed else np.asarray(P, float); d = _line(self.u, self.v, P)[0]; t = np.clip((w / 2 + soft - d) / soft, 0, 1)
        if clip is not None: t = t * np.clip(-clip / 2, 0, 1)
        z = mm * t * t * (3 - 2 * t); self.H += z; self.E -= z; return d

    def slot(self, P, deep, wall=1.6, code='k', rough=.9, real=True):
        """Opening right down into the dark."""
        d = self.sd(P); t = np.clip(-d / wall, 0, 1); f = t > 0; z = np.where(f, (self.H - deep) * t, 0); self.H -= z.astype(np.float32); self.E += (not real) * z; self.paint(self.cov(d + .4), code, rough); self.O *= 1 - .45 * t
        if real: self.pits.append((thin(ccw(off(P, .25)), 40, 58), thin(ccw(off(P, -wall - .1)), 40, 58)))

    def grid(self, zone, pu, pv, a, b, floor, keep=(), warp=None, slant=.35, code=2, wall=(1.6, 1.6, 5.0), fade=24.0, small=.34, real=0.0, deep=1.0, rim=1.0, dv=0.0, lean=0.0, shade=.62):
        """Moulded lattice: staggered long six-sided openings (half width a, half height b), sheared by slant into a shallow chevron, that shrink towards the rim of the zone. wall: width of the side walls, the
        upper and the lower wall (wide = slanted, catches the light); floor: height of the lining; real: from this size on the openings are cut into the mesh too."""
        zone = ccw(zone); lo, hi = zone.min(0), zone.max(0); vm = (lo[1] + hi[1]) / 2; n = 0; warp = warp or (lambda v: 1.0); D = self.sd(zone); Z = [ccw(z) for z in keep]
        for j in range(-40, 41):
            v = vm + dv + j * pv / 2
            for i in range(-1, 41):
                if (i + j) % 2: continue
                w = warp(v); c = np.array([i * pu * w, v - slant * i * pu * w])
                if c[0] < -1e-6 or not inside(zone, c[None])[0]: continue
                e = poly_dist(zone, c[None])[0]
                for z in Z: e = min(e, -poly_dist(z, c[None])[0] if inside(z, c[None])[0] else poly_dist(z, c[None])[0])
                f = small + (1 - small) * float(sstep(0, fade, e - 2)); aa, bb = a * f * min(w, 1.12), b * (.25 + .75 * f)
                if e < aa * .75 + 2.0: continue
                self.hole(c, aa, bb, floor, slant, code, [x * (.5 + .5 * f) for x in wall], f >= real, .45 + .55 * f if f < .99 else 1.0, rim, lean * (c[0] / max(1, hi[0])), shade); n += 1
        self.nh = getattr(self, 'nh', 0) + n

    def hole(self, c, a, b, floor, slant, code, wall, real, deep, rim, lean=0.0, shade=.62):
        """One six-sided opening; its walls slope at different angles, so it looks moulded at a slant."""
        P = np.array([(a, -b * .52 - slant * a), (a, b * .52 - slant * a + slant * 0), (a * .18, b), (-a, b * .52 + slant * a), (-a, -b * .52 + slant * a), (-a * .18, -b)]); P[:, 0] += lean * P[:, 1]; e = np.roll(P, -1, 0) - P; N = np.c_[e[:, 1], -e[:, 0]]; N /= np.linalg.norm(N, axis=1, keepdims=True); K = (N * P).sum(1); W = np.array([wall[0], wall[1], wall[1], wall[0], wall[2], wall[2]])
        r = max(a, b) + 4; i0, i1 = np.searchsorted(self.u, [c[0] - r, c[0] + r]); j0, j1 = np.searchsorted(self.v, [c[1] - r, c[1] + r]); q = (slice(i0, i1), slice(j0, j1)); x, y = self.U[q] - c[0], self.V[q] - c[1]
        E = np.stack([x * n[0] + y * n[1] - k for n, k in zip(N, K)]); d = E.max(0); rr = min(a * .7, 2.4); er = np.maximum(E + rr, 0); d = np.where((er > 0).sum(0) > 1, np.sqrt((er ** 2).sum(0)) - rr, d)      # rounded corners
        t = np.minimum(np.clip(-E / W[:, None, None], 0, 1).min(0), np.clip(-d / min(W), 0, 1)); H = self.H[q]; z = floor + (H.mean() - floor) * (1 - deep); H = H - rim * .55 * np.clip(1 - np.maximum(d, 0) / 1.8, 0, 1) ** 2; G = np.where(d < 0, H - (H - z) * t, H); self.E[q] += (not real) * (H - G); self.H[q] = G
        cv = np.clip(.5 - (d + .25) / self.px, 0, 1); fl = cv * sstep(.80, .97, t)
        for i, k in enumerate({1: (1, 0, 0), 2: (0, 1, 0), 3: (0, 0, 1)}.get(code, (1, 0, 0))): self.C[(*q, i)] += (k - self.C[(*q, i)]) * fl
        dark = 1 - cv * (.25 + .5 * t); self.A[q] = self.A[q] * (1 - fl) * dark + fl * (shade * (.25 + .75 * sstep(b * .75, -b * .45, y)) if code in (0, 1, 2, 3) else 0); self.R[q] += (.9 - self.R[q]) * fl
        if real:
            V = lambda o: np.array([np.linalg.solve(np.stack([N[i - 1], N[i]]), [K[i - 1] + o[i - 1], K[i] + o[i]]) for i in range(6)]) + c
            self.pits.append((V(np.full(6, .15)), V(-W * .98 - .05)[[0, 1, 3, 4]]))

    def band(self, path, w, mm, edge=1.4, code='k', rough=.88, weave=True, t0=-99, t1=1e4, stitch=True, loops=True, pitch=2.4, soft=7.0, top=None):
        """Webbing that lies on the relief along a path, mm thick, from t0 to t1 along it; soft: how far it bridges what is below."""
        c = spline(path).astype(float); d, t, s = _line(self.u, self.v, c); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; t1 = min(t1, l[-1]) if t1 < 1e4 else t1; e = np.maximum(np.maximum(d - w / 2, t0 - t), t - t1)
        G = self.H + self.E; Z = np.maximum(ndi.gaussian_filter(G, soft / self.px) + mm, G + .6) if soft else G + mm; Z = Z if top is None else top(self.U, self.V, Z); self.skin(None, Z, edge, code, rough, slope=4.0, d=e); m = np.clip(-e / edge, 0, 1)
        if weave: k = 2 * math.pi / pitch; q = pitch * .75; f = np.cos(k * t + math.pi * (np.floor(s / q) % 2)) * np.abs(np.sin(math.pi * s / q)); self.H += .20 * f * m; self.O *= 1 - .30 * m * (.5 - .5 * f); self.A += m * .20 * np.clip(f, 0, 1)
        if stitch: self.groove_(np.abs(np.abs(s) - w / 2 + 3.4), t, m)
        if loops:
            T = unit(np.gradient(c, axis=0)); n = np.c_[-T[:, 1], T[:, 0]]; x = np.linspace(max(0, t0), min(l[-1], t1), 40); P, N = (np.stack([np.interp(x, l, a[:, i]) for i in (0, 1)], 1) for a in (c, n)); o = np.vstack([P + N * w / 2, (P - N * w / 2)[::-1]]); self.hide(o); self.loop(off(o, -edge * .7), hmax=40, turn=30); self.loop(off(o, 1.6), hmax=40, turn=30)
        return d, t, s, l[-1]

    def groove_(self, d, t, m, step=4.4):
        a = np.clip(1.6 - d, 0, 1) * m; self.H -= .22 * a; on = np.clip(.75 - d, 0, 1) * 2 * (((t / step) % 1) < .62) * m; on = np.clip(on, 0, 1); self.H += .35 * on; self.A += on * (.55 - self.A) * .7; self.R += on * (.6 - self.R)

    def grain(self, c, mm=.02, seed=8, sig=1.0): z = np.tile(noise((512, 512), sig, seed), (1 + self.H.shape[0] // 512, 1 + self.H.shape[1] // 512))[:self.H.shape[0], :self.H.shape[1]]; self.H += (mm * z * c).astype(np.float32)

    # ---- mesh
    def low(self, tol=.7, size=40.0, more=60, gap=7.0, fine=None):
        """Triangles that follow the crease loops; further points where the relief leaves the triangles. fine: (v, mm) = closer points above v, where the body itself is round."""
        n = self.SS * self.k; O = off(self.out, -.5); O = thin(O, 40, 24); Q = clip0(O)[0] if self.mirror and O[:, 0].min() < 0 else O; self.Q0 = Q; ln = []
        ln += [x for P in self.lines for x in (clip0(P, False) if self.mirror else [P])]; pit = []
        for a, b in self.pits: pit += [x for p in (a, b) for x in (clip0(p) if self.mirror else [np.vstack([p, p[:1]])])]
        ins = lambda q: inside(Q, q); ln = [y for x in ln for y in self.cut(x, Q)]; lo, hi = Q.min(0), Q.max(0); X = np.array([(lo[0] + (i + .5 * (j % 2)) * size, lo[1] + (j + .5) * size * .866) for j in range(int((hi[1] - lo[1]) / size / .866) + 1) for i in range(int((hi[0] - lo[0]) / size) + 1)]); near = np.full(len(X), size)
        if fine: a = fine[1]; Y = np.array([(lo[0] + (i + .5 * (j % 2)) * a, fine[0] + (j + .5) * a * .866) for j in range(int((hi[1] - fine[0]) / a / .866) + 1) for i in range(int((hi[0] - lo[0]) / a) + 1)]); X = np.vstack([X[X[:, 1] < fine[0] - a * .4], Y]); near = np.where(X[:, 1] < fine[0], size, a)
        fix = np.vstack([Q, *ln, *pit]) if ln or pit else Q; X = X[ins(X) & (poly_dist(Q, X) > 9) & (cKDTree(fix).query(X)[0] > near * .36)]
        G = ndi.gaussian_filter(self.H + self.E, .5 * n)[::int(n) or 1, ::int(n) or 1]; gu, gv = self.u[::int(n)], self.v[::int(n)]
        for it in range(more):
            P, F = self.cdt(Q, [*ln, *pit], X); h = self.high(P)
            if it == more - 1: break
            px = np.stack([(P[:, 1] - gv[0]) / (gv[1] - gv[0]) + .5, (P[:, 0] - gu[0]) / (gu[1] - gu[0]) + .5], 1); I, a, b = _raster(px, F, len(gu), len(gv)); z = h[F[I, 0]] * (1 - a - b) + h[F[I, 1]] * a + h[F[I, 2]] * b; e = np.where(I >= 0, np.abs(z - G), 0); e = ndi.gaussian_filter(e, 1.4); add = []
            T = cKDTree(np.vstack([P, Q]))
            for k in np.argsort(-e, axis=None)[:4000:3]:
                i, j = np.unravel_index(k, e.shape)
                if e[i, j] < tol or len(add) >= 5: break
                x = np.array([gu[i], gv[j]])
                if self.mirror and x[0] < 0: continue
                if T.query(x)[0] > gap and all(np.hypot(*(x - y)) > gap * 2.5 for y in add) and x[0] > gap * .7: add.append(x)
            if not add: break
            X = np.vstack([X, add])
        self.P, self.Fc, self.hh = P, F, h; return P, F, h

    def relief(self, mm):
        """Fine relief that only goes into the maps, not into the triangles."""
        mm = np.asarray(mm, np.float32); self.H += mm; self.E -= mm

    @staticmethod
    def cut(L, Q):
        """Pieces of a line inside the outline, 1.2 mm away from it."""
        d = inside(Q, L) & ((poly_dist(Q, L) > 1.2) | (L[:, 0] < 1e-6)); out, cur = [], []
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
        d1, d2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]; a = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; f[a < 0] = f[a < 0][:, ::-1]; f = f[np.abs(a) > .02]; u, k = np.unique(f, return_inverse=True); return v[u], k.reshape(-1, 3)

    def high(self, P):
        i, j = (np.abs(P[:, 0]) - self.u[0] if self.mirror else P[:, 0] - self.u[0]) / self.px, (P[:, 1] - self.v[0]) / self.px; return ndi.map_coordinates(self.H + self.E, [i, j], order=1, mode='nearest')

    def bake(self, item, base=-6.0, weights=None, rigid=0.0, wall=True, places=None):
        """Mesh into the item, maps into the sheet. places: [(shell, side, sign, du, dv, weights)] = copies on other body parts (sign -1 = mirror image)."""
        P, F, h = self.P, self.Fc, self.hh; X = np.c_[P, h]; fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); N = np.zeros((len(P), 3))
        for k in range(3): np.add.at(N, F[:, k], fn)
        if self.mirror: N[P[:, 0] < 1e-6, 0] = 0
        N = unit(N); g = unit(fn); n = self.SS; hh, ww = self.h * n, self.w * n; px = np.stack([(P[:, 1] - self.box[2]) * self.k * n, (P[:, 0] - self.box[0]) * self.k * n], 1); I, a, b = _raster(px, F, hh, ww); ok = I >= 0; i = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True); I, a, b = I[tuple(i)], a[tuple(i)], b[tuple(i)]
        L = unit(N[F[I, 0]] * (1 - a - b)[..., None] + N[F[I, 1]] * a[..., None] + N[F[I, 2]] * b[..., None]); fg = g[I]; gu, gv = np.gradient(self.H, self.px); hi = unit(np.stack([-gu, -gv, np.ones_like(gu)], -1)); dot = lambda x, y: (x * y).sum(-1)
        def axis(e): e = np.asarray(e, float); lam = -(L @ e) / np.maximum(dot(fg, L), .05); return e + lam[..., None] * fg
        T, B = axis([0, self.sv, 0]), axis([-self.su, 0, 0]); s = 1 / np.sqrt(np.maximum(dot(T, T), dot(B, B))); T, B = T * s[..., None], B * s[..., None]; M = np.stack([T, B, L], -1); t = np.linalg.solve(M, hi[..., None])[..., 0]; t[..., 2] = np.maximum(t[..., 2], .08); t = unit(t); t[~np.isfinite(t).all(-1)] = [0, 0, 1]
        box = lambda x: x.reshape(self.h, n, self.w, n, -1).mean((1, 3)); t = unit(box(t)); r = 2; z = box(ndi.gaussian_filter(self.H, .6))[..., 0]; kk = self.k; ao = horizon(z[::1, ::1], kk); ao = np.clip(ao * 1.10, 0, 1) * box(self.O)[..., 0]; A = box(self.A)[..., 0] * (.38 + .62 * np.clip(ao * 1.25 - .12, 0, 1)); C = box(self.C); R = np.clip(box(self.R)[..., 0], .05, 1); Mt = box(self.M)[..., 0]; D = box(_sd(self.u, self.v, self.out))[..., 0]
        keep = D < 2.6; ys, xs = np.nonzero(keep); X_ = (self.at[0] + self.sv * (xs + .5)).astype(int) - (self.sv < 0) * 0; Y_ = (self.at[1] + self.su * (ys + .5)).astype(int); q = (X_ >= 0) & (Y_ >= 0) & (X_ < self.S.W) & (Y_ < self.S.H); X_, Y_, ys, xs = X_[q], Y_[q], ys[q], xs[q]
        if self.S.used[Y_, X_].any(): print('  charts overlap:', self.side, int(self.S.used[Y_, X_].sum()), 'px')
        self.S.used[Y_, X_] = True; self.S.mask[Y_, X_] = np.c_[C[ys, xs], A[ys, xs]]; self.S.n[Y_, X_] = t[ys, xs] * .5 + .5; self.S.o[Y_, X_] = np.stack([np.clip(ao, .1, 1), R, Mt], -1)[ys, xs]
        if item is None: return
        if self.mirror: c = P[:, 0] > 1e-6; m = np.arange(len(P)); m[c] = len(P) + np.arange(c.sum()); Q = np.vstack([P, P[c] * [-1, 1]]); hz = np.r_[h, h[c]]; F = np.vstack([F, m[F][:, ::-1]])
        else: Q, hz = P, h
        o = ccw(self.Q0); e = [(a_, b_) for a_, b_ in zip(o, np.roll(o, -1, 0)) if not (self.mirror and a_[0] < 1e-6 and b_[0] < 1e-6) and not (callable(wall) and wall(a_) and wall(b_))] if wall else []; self.tris = len(F) + 2 * len(e) * (1 + self.mirror)
        for sh, side, sg, du, dv, w in places or [(self.sh, self.side, 1, 0, 0, weights)]:
            p = item.part(sh, side, rigid=rigid, weights=w); p.baked = True; at = lambda q: np.asarray(q, float) * [sg, 1] + [du, dv]; p.add(at(Q), hz, self.uv(Q), F if sg > 0 else F[:, ::-1], 0)
            for a_, b_ in e:                                               # the thick rim down to the shirt, on a second smoothing group
                for t in ((1, -1) if self.mirror else (1,)): q4 = np.array([a_, b_, b_, a_]); z2 = self.high(q4[:2]); f = [(0, 3, 1), (1, 3, 2)]; p.add(at(q4 * [t, 1]), [z2[0], z2[1], base, base], self.uv(q4), f if sg * t > 0 else [x[::-1] for x in f], 1, [1, 1, .6, .6])
        return p
