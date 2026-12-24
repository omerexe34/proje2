"""Texture layout: which faces the game camera can see, cutting the model into flat pieces, packing them, and finding the point on the
model that belongs to each texel."""
import math
import numpy as np
import noise  # noqa: F401  (sets numba up for forking)
import numba as nb
from trace import Scene, EPS  # noqa: E402


# ---------------------------------------------------------------------------------------------------- what the camera sees
def eyes(m, near=9.0, far=22.0, low=1.2, high=9.0, side=26.0):
    """Camera positions of the game relative to a building or prop: in front of it (y < 0), left and right, low and high."""
    lo, hi = m.V.min(0), m.V.max(0); x0, x1 = lo[0], hi[0]; out = []
    for d in (near, (near + far) / 2, far):
        for z in (low, (low + high) / 2, high): out += [(x, lo[1] - d, z) for x in np.linspace(x0 - side * 0.75, x1 + side * 0.35, 9)]
    # upright phones: the camera follows behind the rider and looks along the street, so it sees left sides and shallow fronts from far away
    for d in (4.5, 8.0):
        for z in (2.5, 5.5): out += [(x, lo[1] - d, z) for x in (x0 - 52, x0 - 32, x0 - 16, x0 - 7, x0 - 2, (x0 + x1) / 2)]
    return np.array(out, np.float32)


def visibility(m, cams, sc=None, step=0.45, parts=None, indoor=False):
    """Share of the camera positions that see at least one point of each polygon (0..1), per triangle. parts: offset (n, 3) of each
    triangle's prop when several props lie side by side in one scene. indoor: cameras inside a closed room (only what stands before the camera hides anything)."""
    sc = sc or Scene(m.V, m.tri, np.zeros((len(m.tri), 3))); T = m.V[m.tri].astype(np.float32); pts, own = [], []
    n = np.clip(np.ceil(np.sqrt(m.area) / step).astype(int), 1, 9)
    if step < 0.45: n = np.maximum(n, np.clip(np.ceil(np.linalg.norm(T - T[:, [1, 2, 0]], axis=2).max(1) / (3 * step)).astype(int), 1, 16))      # finer test asked for: long thin triangles get points by their length
    for k in np.unique(n):
        ids = np.nonzero(n == k)[0]; g = [((i + 1 / 3) / k, (j + 1 / 3) / k) for i in range(k) for j in range(k - i)] + [((i + 2 / 3) / k, (j + 2 / 3) / k) for i in range(k) for j in range(k - i - 1)] + [(.03, .03), (.94, .03), (.03, .94), (.48, .48), (.04, .48), (.48, .04)]
        for a, b in g: pts.append(T[ids, 0] * (1 - a - b) + T[ids, 1] * a + T[ids, 2] * b); own.append(ids)
    pts = np.concatenate(pts); own = np.concatenate(own); nn = m.fn[own].astype(np.float32); pts = pts + nn * EPS * 2; np_ = m.poly.max() + 1; vis = np.zeros(np_, np.float32); pid = m.poly[own]; off = 0 if parts is None else parts[own].astype(np.float32)
    for e in cams:
        d = e + off - pts; L = np.linalg.norm(d, axis=1); d /= L[:, None]; f = np.nonzero((d * nn).sum(1) > 0.01)[0]
        if not len(f): continue
        free = sc.hit(pts[f], d[f])[1] > L[f] - 0.02 if indoor else sc.shade(pts[f], d[f]) > 0; s = np.zeros(np_, bool); s[pid[f[free]]] = True; vis += s
    return (vis / len(cams))[m.poly]


def seen_from(m, ids, cams, sc, near=25.0, reach=1e9, step=0.6):
    """Which of the triangles `ids` can be seen from the places `cams` where the game's camera really was (tools/seen.mjs). → for every one of them: seen at all?, share of the places within `near`
    metres that see it (0..1). reach: how far something may stand in the way (props that lie side by side in one scene must not hide each other)."""
    T = m.V[m.tri[ids]].astype(np.float32); fn = m.fn[ids].astype(np.float32); poly = np.unique(m.poly[ids], return_inverse=True)[1]; n = np.clip(np.ceil(np.sqrt(m.area[ids]) / step).astype(int), 1, 6); pts, own = [], []
    for k in np.unique(n):
        j = np.nonzero(n == k)[0]
        for a, b in [((i + 1 / 3) / k, (q + 1 / 3) / k) for i in range(k) for q in range(k - i)] + [(.05, .05), (.90, .05), (.05, .90), (.48, .48), (.05, .48), (.48, .05)]: pts.append(T[j, 0] * (1 - a - b) + T[j, 1] * a + T[j, 2] * b); own.append(j)
    pts = np.concatenate(pts); own = np.concatenate(own); nn = fn[own]; pts = pts + nn * EPS * 2; N = poly.max() + 1; pid = poly[own]; seen = np.zeros(N, bool); close = np.zeros(N); of = np.zeros(N); mid = np.zeros((N, 3)); cnt = np.bincount(pid, minlength=N); [np.add.at(mid[:, c], pid, pts[:, c]) for c in range(3)]; mid /= np.maximum(cnt, 1)[:, None]
    for e in np.asarray(cams, np.float32):
        d = e - pts; L = np.linalg.norm(d, axis=1); d /= np.maximum(L, 1e-6)[:, None]; f = np.nonzero((d * nn).sum(1) > 0.04)[0]; s = np.zeros(N, bool)
        if len(f): s[pid[f[sc.hit(pts[f], d[f])[1] > np.minimum(L[f], reach) - 0.02]]] = True
        q = np.linalg.norm(mid - e, axis=1) < near; seen |= s; close += s & q; of += q
    return seen[poly], (close / np.maximum(of, 1))[poly]


# ---------------------------------------------------------------------------------------------------- pieces
def islands(m, angle=48.0):
    """Connected faces whose normals stay near that of the largest one → island number per triangle."""
    n = len(m.tri); edge = {}
    for t in range(n):
        for k in range(3):
            a, b = int(m.w[t, k]), int(m.w[t, (k + 1) % 3]); edge.setdefault((a, b) if a < b else (b, a), []).append(t)
    nb_ = [[] for _ in range(n)]
    for l in edge.values():
        if 1 < len(l) <= 4:
            for a in l:
                for b in l:
                    if a != b: nb_[a].append(b)
    isl = np.full(n, -1); order = np.argsort(-m.area); ca = math.cos(math.radians(angle)); k = 0; fn = m.fn
    pa = np.bincount(m.poly, m.area); order = np.lexsort((-m.area, -pa[m.poly]))
    for s in order:
        if isl[s] >= 0: continue
        isl[s] = k; st = [s]; n0 = fn[s]
        while st:
            t = st.pop()
            for q in nb_[t]:
                if isl[q] < 0 and fn[q] @ n0 > ca and (m.poly[q] == m.poly[t] or fn[q] @ fn[t] > 0.5): isl[q] = k; st.append(q)
        k += 1
    return isl


def join(m, isl, least, limit):
    """Islands of fewer than `least` triangles go to the neighbour whose direction suits them best (no triangle more than `limit` degrees away from it): fewer borders, fewer points, less room lost."""
    E = {}; cl = math.cos(math.radians(limit)); n = int(isl.max()) + 1; isl = isl.copy()
    for t in range(len(m.tri)):
        for k in range(3): a, b = int(m.w[t, k]), int(m.w[t, (k + 1) % 3]); E.setdefault((a, b) if a < b else (b, a), []).append(t)
    pr = [(l[x], l[y], float(np.linalg.norm(m.V[m.tri[l[0]]].mean(0) - m.V[m.tri[l[1]]].mean(0)))) for l in E.values() if 1 < len(l) <= 4 for x in range(len(l)) for y in range(x)]
    for _ in range(8):
        c = np.bincount(isl, minlength=n); N = np.stack([np.bincount(isl, m.fn[:, k] * m.area, n) for k in range(3)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-20; W = {}; o = np.argsort(isl, kind='stable'); at = np.concatenate([[0], np.cumsum(c)]); done = set(); to = np.arange(n)
        for a, b, L in pr:
            i, k = int(isl[a]), int(isl[b])
            if i != k: q = W.setdefault(i, {}); q[k] = q.get(k, 0) + L; q = W.setdefault(k, {}); q[i] = q.get(i, 0) + L
        for i in np.argsort(c, kind='stable'):
            i = int(i)
            if not 0 < c[i] < least or i not in W or i in done: continue
            f = m.fn[o[at[i]:at[i + 1]]]; best = None
            for k, L in W[i].items():
                if k in done or c[k] < c[i]: continue
                q = float((f @ N[k]).min())
                if q > cl and (best is None or L * q > best[0]): best = (L * q, k)
            if best: to[i] = best[1]; done.add(i); done.add(best[1])
        if not done: break
        isl = to[isl]
    return np.unique(isl, return_inverse=True)[1].reshape(-1)


def unwrap(m, w, h, vis=None, margin=2, low=0.5, weight=None, side=0.62, angle=48.0, max_density=400.0, crumbs=None):
    """Lays the islands out in a w × h picture: size in proportion to their real size and to how well the camera sees them.
    Sets m.at (n, 3, 2) in pixels, m.isl, m.dens (pixels per metre at weight 1)."""
    isl = islands(m, angle); isl = m.isl = join(m, isl, *crumbs) if crumbs else isl; T = m.V[m.tri]; k = np.ones(len(m.tri))
    if vis is not None: k = 0.35 + 0.65 * np.clip(vis * 1.8, 0, 1)
    if weight is not None: k = k * weight
    pa = np.bincount(m.poly, m.area)[m.poly]; k = np.where((np.abs(m.fn[:, 0]) > 0.8) & (pa > 0.8), k * side, k); k = np.where(T[:, :, 2].mean(1) < -0.15, k * low, k); uv = np.zeros((len(m.tri), 3, 2)); rects = []; parts = []
    order = np.argsort(isl, kind='stable'); cuts = np.nonzero(np.diff(isl[order]))[0] + 1
    for ids in np.split(order, cuts):
        A = m.area[ids]; nn = (m.fn[ids] * A[:, None]).sum(0); nn /= np.linalg.norm(nn) + 1e-20; t = np.cross((0, 0, 1.0), nn) if abs(nn[2]) < 0.9 else np.array((1.0, 0, 0)); t = t - nn * (t @ nn); t /= np.linalg.norm(t); b = np.cross(nn, t); p = T[ids].reshape(-1, 3); q = np.stack([p @ t, p @ b], 1); s = float((k[ids] * A).sum() / A.sum()); c = q.mean(0); q = (q - c) * s; best = None
        for a in ((0,) if len(ids) == 2 and _isrect(q) else np.radians(np.arange(0, 90, 5))):
            c_, s_ = math.cos(a), math.sin(a); r = q @ np.array([[c_, -s_], [s_, c_]]); e = np.ptp(r, 0)
            if best is None or e[0] * e[1] < best[0] - 1e-12: best = (e[0] * e[1], r - r.min(0), e)
        _, r, e = best; e = e.copy()
        if e[1] > e[0]: r = np.stack([r[:, 1], e[0] - r[:, 0]], 1); e = e[::-1].copy()
        lg = getattr(m.mats[m.mat[ids[0]]], 'less_along', 1.0)
        if lg != 1.0 and e[0] > 3 * e[1]: r[:, 0] *= lg; e = e * np.array([lg, 1])          # grain of wood, plates of bark: they need fewer points along than across
        if e[0] > 26 * e[1] and e[0] > 1.0: f = max(0.35, 26 * e[1] / e[0]); r[:, 0] *= f; e = e * np.array([f, 1])          # pipes and mouldings may be squeezed lengthwise
        rects.append(e); parts.append((ids, r))
    rects = np.array(rects); lo, hi, good = 0.5, max_density, None
    for _ in range(14):
        s = math.sqrt(lo * hi) if good is None else (lo + hi) / 2; pos = pack(np.maximum(rects * s, 1.0) + 2 * margin, w, h)
        if pos is None: hi = s
        else: lo, good = s, (s, pos)
    if good is None: raise RuntimeError(f'{m.name}: does not fit into {w} x {h}')
    s, pos = good
    for (ids, r), (x, y, rot), e in zip(parts, pos, rects):
        q = r * s
        if rot: q = np.stack([e[1] * s - q[:, 1], q[:, 0]], 1)
        uv[ids] = (q + (x + margin, y + margin)).reshape(-1, 3, 2)
    m.at = uv; m.dens = s; m.size = (w, h); return s


def _isrect(q): return np.ptp(q, 0).prod() * 1.001 > 0 and all((abs(q[:, i] - q[:, i].min()) < 1e-6).sum() + (abs(q[:, i] - q[:, i].max()) < 1e-6).sum() == len(q) for i in (0, 1))


def pack(sz, W, H):
    """Skyline packing → list of (x, y, rotated) or None."""
    if (sz[:, 0] * sz[:, 1]).sum() > W * H or sz.min(1).max() > min(W, H) or sz.max() > max(W, H): return None
    order = np.lexsort((-sz.min(1), -sz.max(1))); ok, out = _pack(sz.astype(np.float64), order, float(W), float(H)); return [(a[0], a[1], a[2] > 0) for a in out] if ok else None


@nb.njit(cache=True)
def _pack(sz, order, W, H):
    n = len(sz); X = np.zeros(4 * n + 8); Y = np.zeros(4 * n + 8); D = np.zeros(4 * n + 8); X2 = X.copy(); Y2 = Y.copy(); D2 = D.copy(); m = 1; D[0] = W; out = np.zeros((n, 3))
    for i in order:
        bk = 1e18; bx = by = bw = bh = 0.0; br = 0
        for rot in range(2):
            w, h = (sz[i, 1], sz[i, 0]) if rot else (sz[i, 0], sz[i, 1])
            for a in range(m):
                x = X[a]
                if x + w > W + 1e-6: break
                y = 0.0; left = w; b = a
                while left > 1e-6 and b < m:
                    if Y[b] > y: y = Y[b]
                    left -= D[b]; b += 1
                if y + h > H + 1e-6: continue
                key = (y + h) * 1e5 + x
                if key < bk: bk = key; bx = x; by = y; bw = w; bh = h; br = rot
        if bk > 1e17: return False, out
        out[i, 0] = bx; out[i, 1] = by; out[i, 2] = br; k = 0; put = False
        for a in range(m):
            x, y, d = X[a], Y[a], D[a]
            if not put and x + d > bx + 1e-9:
                if x < bx: X2[k] = x; Y2[k] = y; D2[k] = bx - x; k += 1
                X2[k] = bx; Y2[k] = by + bh; D2[k] = bw; k += 1; put = True
            if x + d <= bx + 1e-9: X2[k] = x; Y2[k] = y; D2[k] = d; k += 1; continue
            if x >= bx + bw - 1e-9: X2[k] = x; Y2[k] = y; D2[k] = d; k += 1; continue
            if x + d > bx + bw + 1e-9: X2[k] = bx + bw; Y2[k] = y; D2[k] = x + d - bx - bw; k += 1
        q = 0
        for a in range(k):
            if q and abs(Y[q - 1] - Y2[a]) < 1e-6: D[q - 1] += D2[a]
            else: X[q] = X2[a]; Y[q] = Y2[a]; D[q] = D2[a]; q += 1
        m = q
    return True, out


# ---------------------------------------------------------------------------------------------------- texels
@nb.njit(cache=True)
def _raster(uv, w, h, reach):
    tri = np.full((h, w), -1, np.int32); ba = np.zeros((h, w, 2), np.float32); dist = np.full((h, w), 1e9, np.float32)
    for t in range(len(uv)):
        x0, y0 = uv[t, 0]; x1, y1 = uv[t, 1]; x2, y2 = uv[t, 2]; det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(det) < 1e-12: continue
        for y in range(max(0, int(min(y0, y1, y2) - reach)), min(h - 1, int(max(y0, y1, y2) + reach)) + 1):
            for x in range(max(0, int(min(x0, x1, x2) - reach)), min(w - 1, int(max(x0, x1, x2) + reach)) + 1):
                px, py = x + 0.5, y + 0.5; a = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / det; b = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / det
                if a >= 0 and b >= 0 and a + b <= 1: d = 0.0
                else:                                                         # nearest point on the outline
                    d = 1e9; A = B = 0.0
                    for e in range(3):
                        ax, ay, bx, by = (x0, y0, x1, y1) if e == 0 else ((x1, y1, x2, y2) if e == 1 else (x2, y2, x0, y0)); ex, ey = bx - ax, by - ay; q = max(0.0, min(1.0, ((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey + 1e-20))); dd = (ax + ex * q - px) ** 2 + (ay + ey * q - py) ** 2
                        if dd < d: d = dd; A, B = (q, 0.0) if e == 0 else ((1 - q, q) if e == 1 else (0.0, 1 - q))
                    if d > reach * reach: continue
                    a, b = A, B
                if d < dist[y, x]: dist[y, x] = d; tri[y, x] = t; ba[y, x, 0] = a; ba[y, x, 1] = b
    return tri, ba, dist


class Texels:
    """Everything known about the texels of an unwrapped mesh. Arrays are flat over the covered texels; ix = their place in the picture."""
    def __init__(s, m, reach=1.05):
        w, h = m.size; tri, ba, dist = _raster(m.at.astype(np.float64), w, h, reach); s.m = m; s.w, s.h = w, h; s.ix = np.nonzero(tri.ravel() >= 0)[0]; s.t = tri.ravel()[s.ix]; b = ba.reshape(-1, 2)[s.ix]; s.b = np.column_stack([1 - b[:, 0] - b[:, 1], b]).astype(np.float32); s.inside = (dist.ravel()[s.ix] == 0)
        s.P = s.lerp(m.V[m.tri]); s.N = s.lerp(m.cn); s.N /= np.linalg.norm(s.N, axis=1, keepdims=True) + 1e-20; s.NG = m.fn[s.t].astype(np.float32); s.uv = s.lerp(m.uv); s.rnd = m.rnd[s.t].astype(np.float32); s.mat = m.mat[s.t]; s.isl = m.isl[s.t]
        E1, E2 = m.at[:, 1] - m.at[:, 0], m.at[:, 2] - m.at[:, 0]; det = E1[:, 0] * E2[:, 1] - E1[:, 1] * E2[:, 0]; det = np.where(np.abs(det) < 1e-12, 1e-12, det); g = lambda a: ((a[:, 1] - a[:, 0]) * E2[:, 1:2] - (a[:, 2] - a[:, 0]) * E1[:, 1:2]) / det[:, None], lambda a: ((a[:, 2] - a[:, 0]) * E1[:, 0:1] - (a[:, 1] - a[:, 0]) * E2[:, 0:1]) / det[:, None]
        T = m.V[m.tri]; s.dPx, s.dPy = (np.clip(f(T), -2, 2)[s.t].astype(np.float32) for f in g); s.dux, s.duy = (np.clip(f(m.uv), -2, 2)[s.t].astype(np.float32) for f in g); s.px = (np.linalg.norm(s.dPx, axis=1) + np.linalg.norm(s.dPy, axis=1)) / 2      # metres per texel

    def lerp(s, a): return np.einsum('ij,ij...->i...', s.b, a[s.t].astype(np.float32)).astype(np.float32)

    def image(s, a, fill=0.0):
        a = np.asarray(a, np.float32); o = np.full((s.h * s.w,) + a.shape[1:], fill, np.float32); o[s.ix] = a; return o.reshape((s.h, s.w) + a.shape[1:])

    def bump(s, h, strength=1.0):
        """Normals disturbed by a height in metres per texel (finite differences inside each island)."""
        H, I = s.image(h), s.image(s.isl.astype(np.float32), -1); out = []
        for ax in (1, 0):
            f, b = np.roll(H, -1, ax), np.roll(H, 1, ax); okf, okb = np.roll(I, -1, ax) == I, np.roll(I, 1, ax) == I; f = np.where(okf, f, H); b = np.where(okb, b, H); out.append(((f - b) / np.maximum(okf.astype(np.float32) + okb, 1)).ravel()[s.ix])
        gx, gy = out; lx = (s.dPx ** 2).sum(1) + 1e-12; ly = (s.dPy ** 2).sum(1) + 1e-12; n = s.N - s.dPx * (gx / lx * strength)[:, None] - s.dPy * (gy / ly * strength)[:, None]; return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


def spread(img, mask, reach=8):
    """Fills the empty texels around the pieces with the colour of the nearest covered one."""
    from scipy import ndimage as nd
    d, (iy, ix) = nd.distance_transform_edt(~mask, return_indices=True); o = img[iy, ix]; far = d > reach
    if far.any(): o[far] = img[mask].mean(0)
    return o
