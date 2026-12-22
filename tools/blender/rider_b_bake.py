"""rider_b: texture atlases. Packs UV islands, rasterises them and evaluates high-poly normals, paint masks, roughness and AO per texel.

Normal maps are the exact inverse of the engine's shading: three.js builds its tangent frame from screen-space derivatives (surface
gradients of u and v against the interpolated vertex normal), so the same frame is rebuilt here for every texel and the high-poly
normal is expressed in it. No ray-cast baking, no cage artefacts, no seams.
"""
import math, os
from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw
import rider_b_native as nv
from rider_b_mesh import vertex_normals, islands

HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Part:
    """A piece of the game mesh. uv: per corner, in metres; every island may sit anywhere, `isl` tells them apart."""
    name: str
    slot: str
    V: np.ndarray
    F: np.ndarray                                     # (m, 3) or (m, 4)
    uv: Optional[np.ndarray] = None                   # (m, k, 2)
    isl: Optional[np.ndarray] = None
    W: Optional[np.ndarray] = None                    # skin weights; None = rigid to `bone`
    bone: str = 'head'
    N: Optional[np.ndarray] = None                    # vertex normals of the rest mesh (as exported)
    BV: Optional[np.ndarray] = None                   # positions / normals in the bake pose (default: rest)
    BN: Optional[np.ndarray] = None
    shade: Optional[Callable] = None                  # texels → dict(n, h, mask, rough, metal, ao)
    density: object = 1.0                             # texel density factor (number or per island)
    morphs: dict = field(default_factory=dict)
    col: Optional[np.ndarray] = None                  # vertex colours (n, 4)
    ao_hide: bool = False                             # does not cast AO on others

    def __post_init__(self):
        self.V, self.F = np.asarray(self.V, float), np.asarray(self.F)
        if self.N is None: self.N = vertex_normals(self.V, self.F)
        if self.BV is None: self.BV, self.BN = self.V, self.N
        if self.uv is not None and self.isl is None: self.isl = np.zeros(len(self.F), int)

    def tri(self):
        """Triangle index, parent face and corner picks exactly as the glTF exporter splits quads."""
        F = self.F; m = len(F)
        if F.shape[1] == 3: return F, np.arange(m), np.broadcast_to([0, 1, 2], (m, 3))
        a, b = np.array([0, 1, 2]), np.array([0, 2, 3])
        return np.concatenate([F[:, a], F[:, b]]), np.r_[np.arange(m), np.arange(m)], np.concatenate([np.broadcast_to(a, (m, 3)), np.broadcast_to(b, (m, 3))])


def pack_rects(sizes, W=1.0, H=1.0, pad=0.004, allow_rot=True):
    """Largest common scale at which all rectangles fit into W × H (skyline packing). → scale, [(x, y, rotated)]"""
    n = len(sizes); S = np.asarray(sizes, float)
    def fit(s):
        best = None
        for order in (np.argsort(-S.max(1)), np.argsort(-S[:, 1]), np.argsort(-S.prod(1)), np.argsort(-S[:, 0])):
            sky = [(0.0, 0.0, W)]; out = [None] * n; ok = True                               # segments (x, y, width)
            for i in order:
                cand = None
                for rot in ((False, True) if allow_rot else (False,)):
                    w, h = S[i][::-1] * s + pad if rot else S[i] * s + pad
                    for k in range(len(sky)):
                        x = sky[k][0]
                        if x + w > W + 1e-9: continue
                        y, rem, q = 0.0, w, k
                        while rem > 1e-9 and q < len(sky): y = max(y, sky[q][1]); rem -= sky[q][2]; q += 1
                        if y + h > H + 1e-9: continue
                        if cand is None or (y + h, x) < cand[0]: cand = ((y + h, x), x, y, w, h, rot)
                if cand is None: ok = False; break
                _, x, y, w, h, rot = cand; out[i] = (x, y, rot); ns = []
                for sx, sy, sw in sky:
                    if sx + sw <= x + 1e-12 or sx >= x + w - 1e-12: ns.append((sx, sy, sw)); continue
                    if sx < x: ns.append((sx, sy, x - sx))
                    if sx + sw > x + w: ns.append((x + w, sy, sx + sw - x - w))
                ns.append((x, y + h, w)); ns.sort(); m = [ns[0]]
                for sg in ns[1:]:
                    if abs(sg[1] - m[-1][1]) < 1e-9: m[-1] = (m[-1][0], m[-1][1], m[-1][2] + sg[2])
                    else: m.append(sg)
                sky = m
            if ok: best = out; break
        return best
    lo, hi = 0.0, min(W, H) / S.max() * 1.0001 if n == 1 else 60.0 / max(S.max(), 1e-6); res = None
    hi = min(hi, math.sqrt(W * H / S.prod(1).sum()) * 1.05)
    for _ in range(26):
        mid = (lo + hi) / 2; r = fit(mid)
        if r: lo, res = mid, r
        else: hi = mid
    return lo, res


class Texels:
    """All texels of one part: positions, normals, UVs in metres and the original faces."""

    def __init__(self, part, idx, tri, ba, scale, res):
        self.part, self.idx, self.scale, self.res = part, idx, scale, res
        T, face, corner = part.tri(); self.tri, self.ba, self.face, self.T = tri, ba.astype(np.float64), face[tri], T
        self.P = self.interp(part.BV); n = self.interp(part.BN); self.N = n / np.linalg.norm(n, axis=1, keepdims=True); self.R = self.interp(part.V)
        U = part.uv[face[:, None], corner]; self.U = U; self.uv = (U[tri] * self.ba[..., None]).sum(1)          # metres
        self.isl = part.isl[self.face]; self.texel = 1.0 / (res * scale[self.isl])                                 # metres per texel

    def interp(self, A):
        A = np.asarray(A, float); return (A[self.T[self.tri]] * self.ba.reshape(self.ba.shape + (1,) * (A.ndim - 1))).sum(1)

    def corner_interp(self, A):
        """A: per-corner values (faces, k, c)."""
        _, face, corner = self.part.tri(); return (A[face[:, None], corner][self.tri] * self.ba[..., None]).sum(1)

    def aa(self, d, on=None, soft=0.75):
        """Antialiased coverage of a signed distance (metres, negative inside), for all texels or for the selected ones."""
        t = self.texel if on is None or np.ndim(self.texel) == 0 else self.texel[on]; return np.clip(0.5 - d / (t * 2 * soft), 0, 1)


class Atlas:
    """One texture set for all parts of a material slot."""

    def __init__(self, slot, parts, res, pad_px=8, W=1.0, H=1.0):
        self.slot, self.parts, self.res = slot, parts, res; rects, ref = [], []
        for p in parts:
            for i in np.unique(p.isl):
                sel = p.isl == i; u = p.uv[sel].reshape(-1, 2); lo, hi = u.min(0), u.max(0); d = p.density if np.isscalar(p.density) else p.density[i]; rects.append((hi - lo) * d); ref.append((p, i, sel, lo, hi, d))
        s, pos = pack_rects(rects, W, H, pad_px / res); self.scale = s
        for p in parts: p.UV = np.zeros_like(p.uv); p.uvs = np.zeros(int(p.isl.max()) + 1)
        for (p, i, sel, lo, hi, d), (x, y, rot) in zip(ref, pos):
            u = (p.uv[sel] - lo) * d * s
            if rot: u = np.stack([(hi - lo)[1] * d * s - u[..., 1], u[..., 0]], -1)
            p.UV[sel] = u + [x + pad_px / res / 2, y + pad_px / res / 2]; p.uvs[i] = d * s
        used = sum(np.prod(r) for r in rects) * s * s; print(f'atlas {slot}: {len(rects)} islands, {s * res / 1000:.2f} px/mm, boxes fill {used * 100:.0f} %')

    def texels(self, grow=3.0):
        res = self.res; T, owner = [], []
        for k, p in enumerate(self.parts):
            t, face, corner = p.tri(); T.append(p.UV[face[:, None], corner]); owner.append(np.full(len(t), k))
        off = np.cumsum([0] + [len(t) for t in T]); idx, ba = nv.raster(np.concatenate(T), res, res, grow); own = np.concatenate(owner)
        out = []; flat = idx.ravel(); B = ba.reshape(-1, 3)
        for k, p in enumerate(self.parts):
            sel = np.nonzero((flat >= off[k]) & (flat < off[k + 1]))[0]; out.append(Texels(p, sel, flat[sel] - off[k], B[sel], p.uvs, res))
        self.cover = flat >= 0
        return out

    def bake(self, ao=None, grow=3.0, normal_strength=1.0):
        """→ mask, normal, orm images (uint8, top row first). ao(points, normals): ambient occlusion in the rest pose, used for parts whose
        design does not bring its own; it is sampled on every fourth texel and smoothed."""
        res = self.res; N = res * res
        mask = np.zeros((N, 3), np.float32); nrm = np.zeros((N, 3), np.float32); nrm[:, 2] = 1; orm = np.ones((N, 3), np.float32); orm[:, 1] = 0.8; orm[:, 2] = 0
        for tx in self.texels(grow):
            d = tx.part.shade(tx) if tx.part.shade else {}
            if d.get('mask') is not None: mask[tx.idx] = d['mask']
            orm[tx.idx, 1] = d.get('rough', 0.8); orm[tx.idx, 2] = d.get('metal', 0.0)
            a = d.get('ao')
            if ao is not None and (a is None or np.ndim(a) and d.get('ao_mul')):
                r, c = np.divmod(tx.idx, res); sel = (r % 4 == 0) & (c % 4 == 0); nr = tx.interp(tx.part.N); A = np.zeros((res, res)); K = np.zeros((res, res)); A.ravel()[tx.idx[sel]] = ao(tx.R[sel], nr[sel] / np.linalg.norm(nr[sel], axis=1, keepdims=True)); K.ravel()[tx.idx[sel]] = 1
                g = lambda X: ndimage.gaussian_filter(X, 2.6, mode='constant'); f = np.where(g(K) > 1e-5, g(A) / np.maximum(g(K), 1e-5), 1.0).ravel()[tx.idx]; a = f if a is None else f * a
            orm[tx.idx, 0] = 1.0 if a is None else a
            m = tangent_normals(tx, d.get('n'))
            h = d.get('h')
            if h is not None:
                H = np.zeros(N); H[tx.idx] = h; ok = np.zeros(N, bool); ok[tx.idx] = True; H, ok = H.reshape(res, res), ok.reshape(res, res)
                gx, gy = grad(H, ok, 1), grad(H, ok, 0); m[:, 0] -= gx.ravel()[tx.idx] / tx.texel * m[:, 2]; m[:, 1] -= gy.ravel()[tx.idx] / tx.texel * m[:, 2]
            m[:, :2] *= normal_strength; m[:, 2] = np.maximum(m[:, 2], 0.08); nrm[tx.idx] = m / np.linalg.norm(m, axis=1, keepdims=True)
        ij = ndimage.distance_transform_edt(~self.cover.reshape(res, res), return_distances=False, return_indices=True)
        fill = lambda A: A.reshape(res, res, 3)[ij[0], ij[1]][::-1]
        mask = layered(np.clip(mask, 0, 1), self.cover, res)
        to8 = lambda A: np.clip(np.round(A * 255), 0, 255).astype(np.uint8)
        return to8(fill(mask)), to8(fill(nrm) * 0.5 + 0.5), to8(fill(orm))


def layered(w, cover, res):
    """Coverage weights of colours 1-3 → the engine's mask. paint.js mixes the colours one after the other, so a colour's channel is free
    wherever a later one covers it completely: filling those texels from their surroundings keeps every edge free of colour fringes."""
    a3 = 1 - w[:, 2]; a2 = a3 - w[:, 1]; out = w.copy()
    for ch, a in ((1, a3), (0, a2)):
        ok = cover & (a > .02); v = np.where(ok, w[:, ch] / np.maximum(a, 1e-6), 0)
        if ok.any() and not ok.all(): ij = ndimage.distance_transform_edt(~ok.reshape(res, res), return_distances=False, return_indices=True); v = v.reshape(res, res)[ij[0], ij[1]].ravel()
        out[:, ch] = np.clip(v, 0, 1)
    return out


def grad(H, ok, ax):
    """Central differences that do not look outside the covered area."""
    f, b = np.roll(H, -1, ax), np.roll(H, 1, ax); kf, kb = np.roll(ok, -1, ax) & ok, np.roll(ok, 1, ax) & ok
    return np.where(kf & kb, (f - b) / 2, np.where(kf, f - H, np.where(kb, H - b, 0)))


def tangent_normals(tx, n=None):
    """World-space high-poly normals → the engine's derivative tangent space."""
    p = tx.part; m = np.zeros((len(tx.idx), 3)); m[:, 2] = 1
    if n is None: return m
    T = tx.T; V = p.BV; e1, e2 = (V[T[:, 1]] - V[T[:, 0]])[tx.tri], (V[T[:, 2]] - V[T[:, 0]])[tx.tri]
    face, corner = p.tri()[1:]; U = p.UV[face[:, None], corner]; d1, d2 = (U[:, 1] - U[:, 0])[tx.tri], (U[:, 2] - U[:, 0])[tx.tri]
    N = tx.N; a, b = np.cross(e2, N), np.cross(N, e1)
    Tn = a * d1[:, :1] + b * d2[:, :1]; Bn = a * d1[:, 1:] + b * d2[:, 1:]
    # triangles mirrored in UV space would flip the frame; islands are never mirrored here, but keep the sign of the geometric area
    g = (np.cross(e1, e2) * N).sum(1); sg = np.where(g < 0, -1.0, 1.0)[:, None]; Tn, Bn = Tn * sg, Bn * sg
    s = 1 / np.sqrt(np.maximum(np.maximum((Tn ** 2).sum(1), (Bn ** 2).sum(1)), 1e-30)); Tn *= s[:, None]; Bn *= s[:, None]
    z = (n * N).sum(1); t = n - N * z[:, None]; tt, bb, tb = (Tn ** 2).sum(1), (Bn ** 2).sum(1), (Tn * Bn).sum(1); x, y = (t * Tn).sum(1), (t * Bn).sum(1); det = np.maximum(tt * bb - tb ** 2, 1e-6)
    m[:, 0] = (x * bb - y * tb) / det; m[:, 1] = (y * tt - x * tb) / det; m[:, 2] = z
    return m


# ---- lettering and logos: our own polygon alphabet --------------------------------------------------------------------

_W, _T, _C = 0.70, 0.25, 0.15                          # letter width, stroke, corner cut (units of the cap height)


def _bars(*b): return [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] for x0, y0, x1, y1 in b]


def _glyphs():
    w, t, c = _W, _T, _C; h = t / 2; ced = [(.24, .03), (.48, .03), (.48, -.13), (.34, -.25), (.20, -.22), (.32, -.10), (.24, -.08)]; dot = [(0, 1.09), (t, 1.09), (t, 1.09 + t * .9), (0, 1.09 + t * .9)]
    box = [(c, 0), (w - c, 0), (w, c), (w, 1 - c), (w - c, 1), (c, 1), (0, 1 - c), (0, c)]; q = .06; hole = [(t + q, t), (w - t - q, t), (w - t, t + q), (w - t, 1 - t - q), (w - t - q, 1 - t), (t + q, 1 - t), (t, 1 - t - q), (t, t + q)]
    cut = lambda x, y, sx, sy: [(x, y), (x + sx * c, y), (x, y + sy * c)]                    # triangle removed from an outer corner
    S = lambda x0, y0, x1, y1: (x0, y0, x1, y1)
    G = {
        '0': ([box], [hole]), 'O': ([box], [hole]),
        'D': ([[(0, 0), (w - c, 0), (w, c), (w, 1 - c), (w - c, 1), (0, 1)]], [[(t, t), (w - t - q, t), (w - t, t + q), (w - t, 1 - t - q), (w - t - q, 1 - t), (t, 1 - t)]]),
        'I': (_bars((0, 0, t, 1)), []), 'İ': (_bars((0, 0, t, 1)) + [dot], []),
        'K': ([[(0, 0), (t, 0), (t, .34), (w - .30, 0), (w + .06, 0), (.40, .51), (w + .04, 1), (w - .30, 1), (t, .66), (t, 1), (0, 1)]], []),
        'N': ([[(0, 0), (t, 0), (t, .56), (w - t, 0), (w, 0), (w, 1), (w - t, 1), (w - t, .44), (t, 1), (0, 1)]], []),
        'E': (_bars((0, 0, t, 1), (0, 0, .62, t * .92), (0, 1 - t * .92, .62, 1), (0, .5 - h * .92, .56, .5 + h * .92)), []),
        'C': (_bars((0, 0, t, 1), (0, 0, w, t), (0, 1 - t, w, 1), (w - t, 0, w, .34), (w - t, .66, w, 1)), [cut(0, 0, 1, 1), cut(w, 0, -1, 1), cut(0, 1, 1, -1), cut(w, 1, -1, -1)]),
        'S': (_bars((0, 0, w, t), (w - t, 0, w, .5 + h), (0, .5 - h, w, .5 + h), (0, .5 - h, t, 1), (0, 1 - t, w, 1), (0, 0, t, .30), (w - t, .70, w, 1)), [cut(0, 0, 1, 1), cut(w, 0, -1, 1), cut(0, 1, 1, -1), cut(w, 1, -1, -1), cut(w, .5 + h, -1, -1), cut(0, .5 - h, 1, 1)]),
        '7': ([[(0, 1), (w, 1), (w, 1 - t * 1.15), (.44, 0), (.13, 0), (w - t - .10, 1 - t), (0, 1 - t)]], []),
        '1': ([[(.10, 1), (.10 + t + .02, 1), (.10 + t + .02, 0), (.12, 0), (.12, 1 - t), (-.04, 1 - t), (-.04, .86)]], []),
        '2': (_bars((0, 0, w, t), (0, 0, t, .5 + h), (0, .5 - h, w, .5 + h), (w - t, .5 - h, w, 1), (0, 1 - t, w, 1), (0, .70, t, 1)), [cut(w, 1, -1, -1), cut(0, 1, 1, -1), cut(0, .5 + h, 1, -1), cut(w, .5 - h, -1, 1)]),
        '3': (_bars((0, 0, w, t), (w - t, 0, w, 1), (.14, .5 - h, w, .5 + h), (0, 1 - t, w, 1), (0, 0, t, .30), (0, .70, t, 1)), [cut(0, 0, 1, 1), cut(w, 0, -1, 1), cut(0, 1, 1, -1), cut(w, 1, -1, -1)]),
        '4': (_bars((w - t - .06, 0, w - .06, 1), (0, .20, w + .04, .20 + t), (0, .20, t, 1)), []),
        '5': (_bars((0, 0, w, t), (w - t, 0, w, .5 + h), (0, .5 - h, w, .5 + h), (0, .5 - h, t, 1), (0, 1 - t, w, 1), (0, 0, t, .30)), [cut(0, 0, 1, 1), cut(w, 0, -1, 1), cut(w, .5 + h, -1, -1)]),
        '6': (_bars((0, 0, w, t), (0, 0, t, 1), (w - t, 0, w, .5 + h), (0, .5 - h, w, .5 + h), (0, 1 - t, w, 1)), [cut(0, 0, 1, 1), cut(w, 0, -1, 1), cut(0, 1, 1, -1), cut(w, .5 + h, -1, -1)]),
        '8': (_bars((0, 0, w, t), (0, 0, t, 1), (w - t, 0, w, 1), (0, .5 - h, w, .5 + h), (0, 1 - t, w, 1)), [cut(0, 0, 1, 1), cut(w, 0, -1, 1), cut(0, 1, 1, -1), cut(w, 1, -1, -1)]),
        '9': (_bars((0, 0, w, t), (w - t, 0, w, 1), (0, .5 - h, w, .5 + h), (0, .5 - h, t, 1), (0, 1 - t, w, 1)), [cut(w, 0, -1, 1), cut(0, 1, 1, -1), cut(w, 1, -1, -1), cut(0, .5 - h, 1, 1)]),
        'A': ([[(0, 0), (t, 0), (t, .22), (w - t, .22), (w - t, 0), (w, 0), (w, 1 - c * 1.6), (w - c * 1.6, 1), (c * 1.6, 1), (0, 1 - c * 1.6)]], [[(t, .44), (w - t, .44), (w - t, 1 - t), (t, 1 - t)]]),
        'R': ([[(0, 0), (t, 0), (t, .32), (.30, .32), (w - .28, 0), (w + .04, 0), (.56, .34), (w, .48), (w, 1 - c), (w - c, 1), (0, 1)]], [[(t, .54), (w - t - .03, .54), (w - t, .58), (w - t, 1 - t - .03), (w - t - .03, 1 - t), (t, 1 - t)]]),
        'T': (_bars((0, 1 - t, w, 1), (w / 2 - h, 0, w / 2 + h, 1)), []), 'L': (_bars((0, 0, t, 1), (0, 0, .62, t)), []),
        'M': ([[(0, 0), (t, 0), (t, .52), (.42, .22), (.84 - t, .52), (.84 - t, 0), (.84, 0), (.84, 1), (.84 - t, 1), (.42, .60), (t, 1), (0, 1)]], []),
        'H': (_bars((0, 0, t, 1), (w - t, 0, w, 1), (0, .5 - h, w, .5 + h)), []), 'U': (_bars((0, 0, t, 1), (w - t, 0, w, 1), (0, 0, w, t)), [cut(0, 0, 1, 1), cut(w, 0, -1, 1)]),
        '-': (_bars((0, .38, .42, .62)), []), '.': (_bars((0, 0, t, t)), []), ' ': ([], []),
    }
    G['Ç'] = (G['C'][0], G['C'][1], [ced]); G['Ş'] = (G['S'][0], G['S'][1], [ced])
    return G


GLYPHS = _glyphs()


class Stamp:
    """A drawing used as a decal: signed distance (units of the cap height, negative inside) sampled at any (u, v); u right and centred,
    v up with 0 = baseline and 1 = cap height."""

    def __init__(self, polys, u0, u1, v0=-0.35, v1=1.4, px=320, shear=0.0):
        """polys: [(points, 255 | 0), …] drawn in order."""
        ss = 2; w, h = int((u1 - u0 + .4) * px), int((v1 - v0) * px); im = Image.new('L', (w * ss, h * ss), 0); dr = ImageDraw.Draw(im); self.u0, self.v0, self.px = u0 - .2, v0, px
        for pts, val in polys: dr.polygon([((x + shear * y - self.u0) * px * ss, (v1 - y) * px * ss) for x, y in pts], fill=val)
        A = np.asarray(im.resize((w, h), Image.BOX), float)[::-1] / 255; ins = A > 0.5
        d = np.where(ins, 0.5 - ndimage.distance_transform_edt(ins), ndimage.distance_transform_edt(~ins) - 0.5); self.d = ndimage.gaussian_filter(d, 0.7) / px; self.aspect = u1 - u0; self.mid = (u0 + u1) / 2

    def __call__(self, u, v):
        x = (np.asarray(u) + self.mid - self.u0) * self.px - 0.5; y = (np.asarray(v) - self.v0) * self.px - 0.5
        return ndimage.map_coordinates(self.d, [y, x], order=1, mode='nearest')


def text_stamp(text, track=0.13, shear=0.18, px=320, wide=1.0):
    P, x = [], 0.0
    for ch in text:
        g = GLYPHS[ch]; pts = [p for poly in g[0] for p in poly]; adv = max((p[0] for p in pts), default=0.30)
        for poly in g[0]: P.append(([(x + a * wide, b) for a, b in poly], 255))
        for poly in g[1]: P.append(([(x + a * wide, b) for a, b in poly], 0))
        for poly in (g[2] if len(g) > 2 else []): P.append(([(x + a * wide, b) for a, b in poly], 255))
        x += adv * wide + track
    return Stamp(P, 0 - .30 * abs(shear), x - track + shear * 1.0, px=px, shear=shear)


def goat_stamp(px=320):
    """The team badge: a front-facing mountain goat (keçi) with swept-back curled horns."""
    P = []; face = [(-.115, .56), (.115, .56), (.150, .44), (.085, .14), (.050, .02), (-.050, .02), (-.085, .14), (-.150, .44)]
    for s in (-1, 1):
        c = np.array([(.055, .52), (.085, .70), (.165, .86), (.290, .955), (.430, .955), (.540, .865), (.575, .730), (.520, .610), (.410, .585)]); from scipy.interpolate import CubicSpline
        t = np.linspace(0, 1, len(c)); f = CubicSpline(t, c); q = np.linspace(0, 1, 60); C = f(q); D = f(q, 1); D /= np.linalg.norm(D, axis=1, keepdims=True); n = np.stack([-D[:, 1], D[:, 0]], 1); w = (.062 * (1 - q) ** .8 + .006)[:, None]
        P.append(([(s * a, b) for a, b in np.vstack([C + n * w, (C - n * w)[::-1]])], 255))
        for k in (.18, .32, .46, .60):                                                       # growth rings of the horn
            i = int(k * 59); a, b = C[i] + n[i] * .07, C[i] - n[i] * .022; d = D[i] * .008; P.append(([(s * v[0], v[1]) for v in (a - d, a + d, b + d, b - d)], 0))
        P.append(([(s * .150, .500), (s * .345, .455), (s * .300, .375), (s * .150, .415)], 255))
    P.append((face, 255))
    for s in (-1, 1): P.append(([(s * .040, .375), (s * .108, .425), (s * .100, .365), (s * .055, .335)], 0))
    P += [([(-.028, .10), (.028, .10), (.012, .065), (-.012, .065)], 0), ([(-.03, .56), (.03, .56), (0, .47)], 0)]
    return Stamp(P, -.60, .60, v0=-.1, v1=1.15, px=px)


def half(img):
    """Box-filtered to half size."""
    h, w, c = img.shape; return img.reshape(h // 2, 2, w // 2, 2, c).mean((1, 3)).round().astype(np.uint8)


def save_tex(img, path, kind):
    """WebP files that the glTF exporter copies unchanged: masks lossless (no colour bleeding at the edges, flat areas cost nothing),
    normal and ORM maps lossy."""
    im = Image.fromarray(img); opt = dict(mask=dict(lossless=True, quality=90), normal=dict(quality=91), orm=dict(quality=80))[kind]; im.save(path, 'WEBP', method=5, **opt); return os.path.getsize(path)
