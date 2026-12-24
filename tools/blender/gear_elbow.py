"""Elbow guards of assets/models/gear_body.glb, drawn new. `hafif`: knitted sleeve with a moulded foam cap in segments; `sert`: neoprene sleeve, spacer pad, a hard cup with a plate above and below it, two straps.

    PY=<python with numpy, scipy, PIL, numba>
    $PY tools/blender/gear_elbow.py rider kaan      # (each rider once, needs the caches of rider_a.py) the pads on this rider's arm → cache part_elbow
    $PY tools/blender/gear_elbow.py hug [in.glb] [out.glb]   # after `join`, and whenever arms or sleeves of a rider have changed: both ends of every pad close round the arm
    $PY tools/blender/gear_elbow.py join [out.glb]  # puts the 16 nodes elbow_<kind>_<R|L>__<rider> and their picture into the kit; everything else in the file stays as it is

Drawn in the coordinates of the arm: u = millimetres round it (0 = the point of the elbow, seen from behind), v = millimetres along it (0 = elbow, towards the hand positive). One height map for shape, relief and shade, so
edges, ribs and stitches are as sharp as the picture (0.31 x 0.37 mm per point). The hard cup turns with the half-way joint of the elbow (bodygear.js), plates with their bone, cloth with the skin below it.
"""
import io, json, os, struct, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
W, H, R0, V0, V1 = 1024, 512, 50.0, -92.0, 96.0; TAU = 2 * np.pi; KINDS = ('hafif', 'sert'); RIDERS = ('kaan', 'defne', 'baran', 'deniz')
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
PX = (TAU * R0 / W, (V1 - V0) / H); AA = max(PX) * .75


def poly(half, r=0):
    """Closed outline from its right half (from top to bottom, u >= 0), corners rounded."""
    q = np.array(half, float); m = q[::-1] * [-1, 1]; m = m[np.abs(m[:, 0]) > 1e-6]; q = np.vstack([q, m])
    for _ in range(r): n = np.roll(q, -1, 0); q = np.stack([.75 * q + .25 * n, .25 * q + .75 * n], 1).reshape(-1, 2)
    return q


CUP = poly([(0, -43), (18, -40), (33, -22), (38, 4), (31, 28), (15, 44), (0, 47)], 1)


def sdf(u, v, q):
    """Signed distance to a closed outline (inside negative) and the way along it."""
    d2 = np.full(u.shape, 1e9); s = np.zeros(u.shape); ins = np.zeros(u.shape, bool); at = 0.
    for a, b in zip(q, np.roll(q, -1, 0)):
        e = b - a; L = np.hypot(*e) + 1e-9; x, y = u - a[0], v - a[1]; t = np.clip((x * e[0] + y * e[1]) / L ** 2, 0, 1); d = (x - t * e[0]) ** 2 + (y - t * e[1]) ** 2; k = d < d2; d2 = np.where(k, d, d2); s = np.where(k, at + t * L, s); at += L
        if abs(e[1]) > 1e-9: ins ^= ((a[1] > v) != (b[1] > v)) & (u < e[0] * (v - a[1]) / e[1] + a[0])
    return np.where(ins, -1, 1) * np.sqrt(d2), s


class Draw:
    """h: height (mm), m: shares of the four paints and of the dark cloth, rough, metal."""
    def __init__(s, base):
        s.u, s.v = np.meshgrid(((np.arange(W) + .5) / W - .5) * TAU * R0, V0 + (np.arange(H) + .5) / H * (V1 - V0)); s.h = np.full((H, W), float(base)); s.c = np.zeros((H, W, 4)); s.dark = np.ones((H, W)); s.ro = np.full((H, W), .88); s.me = np.zeros((H, W))
    def paint(s, k, code, rough=None, metal=False):
        k = np.clip(k, 0, 1); K = k[..., None]; e = np.zeros(4)
        if code != 'k': e[code if code != 'm' else 0] = 1
        s.c = s.c * (1 - K) + e * K; s.dark = s.dark * (1 - k) + (code == 'k') * k; s.me = s.me * (1 - k) + (code == 'm') * k
        if rough is not None: s.ro = s.ro * (1 - k) + rough * k
    def stitch(s, d, w, at, pitch=2.6, long=1.7, z=.34):
        """A row of stitches along d = 0; at: way along the row."""
        t = (at % pitch) / pitch; q = np.minimum(t, 1 - t) * pitch; l = long / 2; e = np.hypot(d / (w / 2), np.maximum(np.abs((at % pitch) - pitch / 2) - l + w / 2, 0) / (w / 2)); s.h -= .22 * np.exp(-(d / (w * .9)) ** 2); b = np.sqrt(np.clip(1 - e * e, 0, 1)); s.h += z * b; return b
    def knit(s, k, a=.15, pu=1.75, pv=1.30):
        """Stockinette: rows of small v."""
        x = s.u / pu; f = np.abs(x % 1 - .5) * 2; y = (s.v + 1.0 * f * pv) / pv; s.h += k * a * (np.cos(TAU * y) * .6 + .55 * np.sin(np.pi * f) - .3)
    def rib(s, k, p=3.0, a=.34): s.h += k * a * np.cos(TAU * s.u / p)
    def eyelets(s, k, p=3.7, r=1.02, deep=.75):
        y = s.v / (p * .866); x = s.u / p + .5 * (np.floor(y) % 2); d = np.hypot((x % 1 - .5) * p, (y % 1 - .5) * p * .866); o = step(r + .25, r - .25, d) * k; s.h -= deep * o; return o


def cloth_sleeve(d, kind):
    u, v = d.u, d.v; hard = kind == 'sert'; a, b = V0 + 4, V1 - 4; end = np.minimum(v - a, b - v); cuff = step(17.6, 16.6, end); crook = step(4, -4, sdf(((np.abs(u) + 0) - np.pi * R0) * -1, v, poly([(0, -40), (30, -40), (46, -26), (46, 26), (30, 44), (0, 44)], 2))[0])
    if hard: d.h += .05 * np.sin(u * 5.1 + 2 * np.sin(v * 1.9)) * np.sin(v * 4.7 + 2 * np.sin(u * 2.3)) * (1 - cuff)
    else: d.knit((1 - cuff) * (1 - crook))
    o = d.eyelets(crook); d.ro = d.ro + .06 * o; d.stitch(sdf((np.pi * R0 - np.abs(u)), v, poly([(0, -43), (31, -43), (49, -28), (49, 28), (31, 47), (0, 47)], 2))[0], .75, v * 1.0 + np.abs(u))
    d.h += cuff * .7 * step(0, 2.0, end) - 2.6 * step(1.6, 0, end) ** 2; d.rib(cuff * step(1.5, 3.5, end) * step(17, 15.4, end)); d.paint(cuff, 1, .82); d.stitch(end - 17.9, .8, u)
    d.paint(np.clip(.5 - (np.abs(end - 9) - 1.15) / AA, 0, 1), 2, .8)
    return end


def shell(d, q, top, dome, code, rough, bevel=2.4, groove=3.4, grain=.03):
    """Moulded plate: straight wall, rounded edge, a fine groove along the rim."""
    e, s = sdf(d.u, d.v, q); k = np.clip(.5 - e / AA, 0, 1); x = np.clip(-e / bevel, 0, 1); f = np.sqrt(np.clip(1 - (1 - x) ** 2, 0, 1)); r = np.max(-e); z = top - bevel * (1 - f) + dome * (1 - (1 - np.clip(-e / r, 0, 1)) ** 2); d.h = d.h * (1 - k) + np.maximum(z, d.h) * k; d.paint(k, code, rough); d.h -= .55 * np.exp(-((e + groove) / .55) ** 2); d.ro += .10 * np.exp(-((e + groove) / .7) ** 2)
    d.h += grain * k * np.sin(d.u * 7.3 + 1.7 * np.sin(d.v * 3.1)) * np.sin(d.v * 6.9 + 1.7 * np.sin(d.u * 2.7)); return e, k


def hafif():
    d = Draw(1.9); cloth_sleeve(d, 'hafif'); u, v = d.u, d.v; P = poly([(0, -60), (22, -58), (39, -42), (46, -12), (44, 18), (36, 48), (21, 67), (0, 71)], 2); e, s = sdf(u, v, P); x = np.clip(-e / 11, 0, 1); d.h = d.h * step(-1, .6, e) + (1.9 + 5.6 * np.sqrt(np.clip(1 - (1 - x) ** 2, 0, 1))) * step(.6, -1, e); inn = step(.3, -.6, e); d.h += inn * .07 * np.sin(TAU * (u + v) / 1.5) * np.sin(TAU * (u - v) / 1.5); d.stitch(e - 1.5, .8, s); d.h -= .5 * np.exp(-((e - .2) / .5) ** 2)
    # segments of the foam: the shield on the point of the elbow, two bars above, three below, wings at the sides; between them it bends
    bars = [(poly([(0, -30), (15, -27), (25, -12), (26, 9), (15, 25), (0, 30)], 1), 3.4, 0), (poly([(0, -40.5), (16, -38), (29, -28), (32, -33), (19, -45), (0, -48)], 1), 2.2, 1), (poly([(0, -51), (17, -48.5), (24, -44.5), (22, -50), (12, -54.5), (0, -56)], 1), 1.5, 1)] + [(poly([(0, y), (w - 6, y - 4.5), (w, y - 8), (w - .5, y - 2), (w - 7, y + 3), (0, y + 7.5)], 1), z, 1) for y, w, z in ((33.5, 30, 2.4), (44.5, 28, 2.0), (55, 23, 1.5))]
    for q, z, c in bars:
        k = np.zeros_like(u); f, _ = sdf(u, v, q); d.h -= .5 * np.exp(-((f - .8) / .8) ** 2) * inn; x = np.clip(-f / 1.7, 0, 1); d.h += z * np.sqrt(np.clip(1 - (1 - x) ** 2, 0, 1)); k = np.clip(.5 - f / AA, 0, 1); d.paint(k, c, .56 if c == 0 else .62)
        if c == 0: d.h -= .5 * np.exp(-((f + 5.2) / .6) ** 2); d.paint(np.exp(-((f + 5.2) / .75) ** 2), 2, .6); d.h += .55 * np.clip(-f / 26, 0, 1) * k; y = v / 2.6; g = np.hypot(((u / 3 + .5 * (np.floor(y) % 2)) % 1 - .5) * 3, (y % 1 - .5) * 2.6); d.h -= .20 * step(.75, .35, g) * step(-7, -8, f)
    for sg in (1, -1):
        for y in (-14, -2.5, 9): q = np.array([(31, y + 3), (40.5, y - 1), (40.5, y + 5.5), (31, y + 10)]) * [sg, 1]; f, _ = sdf(u, v, q if sg > 0 else q[::-1]); x = np.clip(-f / 1.4, 0, 1); d.h += 1.5 * np.sqrt(np.clip(1 - (1 - x) ** 2, 0, 1)); d.paint(np.clip(.5 - f / AA, 0, 1), 1, .62)
    return d


def sert():
    d = Draw(2.3); cloth_sleeve(d, 'sert'); u, v = d.u, d.v; e, s = sdf(u, v, poly([(0, -73), (26, -71), (44, -52), (50, -14), (49, 22), (42, 56), (26, 79), (0, 82)], 2)); x = np.clip(-e / 7, 0, 1); d.h = d.h * step(-1, .6, e) + (2.3 + 4.2 * np.sqrt(np.clip(1 - (1 - x) ** 2, 0, 1))) * step(.6, -1, e); inn = step(-1.5, -3, e); d.eyelets(inn, 3.4, .95, .6); d.stitch(e + 3.2, .8, s); d.paint(np.clip(.5 - (np.abs(e + .2) - 1.7) / AA, 0, 1), 1, .8)
    for y, w in ((-59, 21), (69, 21)):                                                                        # straps: woven elastic, edges, a tab with a grip on the outside
        k = np.clip(.5 - (np.abs(v - y) - w / 2) / AA, 0, 1) * step(31, 33, np.abs(u)); d.h = np.maximum(d.h, 0) + 0; z = np.maximum(d.h, 3.0) + 1.5 + .16 * np.cos(TAU * v / 1.5) + .10 * np.cos(TAU * u / 2.1); d.h = d.h * (1 - k) + z * k; d.paint(k, 'k', .8); d.paint(k * np.clip(.5 - (np.abs(np.abs(v - y) - w / 2 + 2.4) - .8) / AA, 0, 1), 2, .7)
        f, sf = sdf(np.abs(u), v, np.array([(66, y - 9.5), (98, y - 9.5), (104, y - 4), (104, y + 4), (98, y + 9.5), (66, y + 9.5)], float)); k = np.clip(.5 - f / AA, 0, 1); d.h += 1.3 * step(.2, -1.1, f); d.paint(k, 1, .6); d.stitch(f + 2.0, .7, sf); g = k * step(92, 93.5, np.abs(u)); d.h += g * .5 * np.cos(TAU * u / 2.6)
    shell(d, poly([(0, 30), (23, 27), (31, 42), (27, 66), (15, 76), (0, 78)], 2), 8.6, 1.4, 1, .40); shell(d, poly([(0, -68), (17, -66), (28, -54), (31, -38), (22, -26), (0, -24)], 2), 8.2, 1.2, 1, .40)
    e, k = shell(d, CUP, 11.6, 4.2, 0, .33, 2.8, 4.2)
    f, _ = sdf(u, v, poly([(0, -31), (6.5, -28), (8.5, 0), (6, 30), (0, 35)], 1)); x = np.clip(-f / 1.8, 0, 1); d.h += 1.5 * np.sqrt(np.clip(1 - (1 - x) ** 2, 0, 1)); d.paint(np.clip(.5 - (np.abs(f + 2.4) - .7) / AA, 0, 1) * k, 2, .4)
    for sg in (1, -1):
        for y in (-17, -4, 9):                                                                                # slots for air
            a, b = np.array([sg * 14.5, y + 3]), np.array([sg * 25, y - 3]); t = np.clip(((u - a[0]) * (b - a)[0] + (v - a[1]) * (b - a)[1]) / ((b - a) @ (b - a)), 0, 1); f = np.hypot(u - a[0] - t * (b - a)[0], v - a[1] - t * (b - a)[1]) - 1.9; q = step(.5, -.6, f); d.h -= 4.0 * q; d.paint(q, 'k', .9)
        for x_, y in ((23, -29), (24.5, 27)): f = np.hypot(u - sg * x_, v - y); d.h -= .5 * np.exp(-((f - 3.3) / .45) ** 2); q = np.clip(.5 - (f - 2.7) / AA, 0, 1); d.h += .9 * np.sqrt(np.clip(1 - (f / 2.7) ** 2, 0, 1)); d.paint(q, 'm', .30); d.h -= .6 * np.clip(.5 - (np.maximum(np.abs(u - sg * x_) * .866 + np.abs(v - y) * .5, np.abs(v - y)) - 1.15) / AA, 0, 1)
    return d


def finish(d):
    """→ mask with alpha, normals, occlusion / roughness / metal, height."""
    h = d.h; pu, pv = PX; w = lambda x, m: gaussian_filter(x, (m / pv, m / pu), mode=('nearest', 'wrap')); du = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * pu); dv = np.gradient(h, pv, axis=0); s = np.hypot(du, dv) + 1e-9; k = np.minimum(s, 2.2) / s; n = np.stack([-du * k, -dv * k, np.ones_like(h)], 2); n /= np.linalg.norm(n, axis=2, keepdims=True)
    ao = np.clip(1 - .50 * np.clip((w(h, .7) - h) / .55, 0, 1) - .34 * np.clip((w(h, 3) - h) / 2.6, 0, 1) - .22 * np.clip((w(h, 8) - h) / 5, 0, 1), .25, 1); m = np.dstack([np.clip(d.c[..., 1], 0, 1), np.clip(d.c[..., 2], 0, 1), np.clip(d.c[..., 3], 0, 1), 1 - np.clip(d.dark, 0, 1)]); return m, n * .5 + .5, np.dstack([ao, np.clip(d.ro, .05, 1), d.me]), h


def picture(): return {k: finish(f()) for k, f in (('hafif', hafif), ('sert', sert))}


# ---- the pads on one rider's arm -------------------------------------------------------------------------------------------------------
def on_rider(who):
    sys.argv = ['rider_a.py', who]; import importlib.util; sp = importlib.util.spec_from_file_location('rider_a', os.path.join(HERE, 'rider_a.py')); g = importlib.util.module_from_spec(sp); sys.modules['rider_a'] = g; sp.loader.exec_module(g)
    import rider_a_arm as A, rider_a_native as NV; from rider_a_top import simplify; from rider_a_bake import split; J, _, F, b = g.base(); L1 = np.linalg.norm(J['foreArmL'] - J['upperArmL']); E = float((J['upperArmL'] - b.arm.C[0]) @ b.arm.T[0]) + L1; sc = b.s; pic = picture(); X, Q, f = A.person(who, J, 1); T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]); over = dict(kaan=.0040, baran=.0048, defne=.0024, deniz=.0009)[who]
    nu, nv = 160, 112; ph = (np.arange(nu) + .5) / nu * TAU; v = np.linspace(V0 + 4.2, V1 - 4.2, nv); a = E + np.interp(v, [V0 + 4.2, -20, V1], [dict(defne=-74.).get(who, V0 + 4.2), -20, V1]) / 1000 * sc;          # Defne: the pad ends where her short sleeve begins
    x = np.clip(a / (b.arm.s[1] - b.arm.s[0]), 0, len(b.arm.C) - 1.001); i = x.astype(int); t = (x - i)[:, None]; mix = lambda M: M[i] * (1 - t) + M[i + 1] * t; C, U, Z = mix(b.arm.C), A.unit(mix(b.arm.U)), A.unit(mix(b.arm.W)); D = np.cos(ph)[None, :, None] * U[:, None] + np.sin(ph)[None, :, None] * Z[:, None]; O = np.repeat(C[:, None], nu, 1); bv = NV.BVH(X, T); hit, r, w_ = bv.cast(O.reshape(-1, 3), D.reshape(-1, 3), .12); r = np.where(hit >= 0, r, .045).reshape(nv, nu); r = gaussian_filter(r, (2, 2), mode=('nearest', 'wrap')) + over; from scipy.spatial import cKDTree
    fa = f[cKDTree(X).query((O + D * r[..., None]).reshape(-1, 3))[1]].reshape(nv, nu); fa = gaussian_filter(fa, (3, 2), mode=('nearest', 'wrap')); out = {}; uu = (ph - np.pi) * R0; UU, VV = np.meshgrid(uu, v); g.log(who, 'elbow at', round(E, 3), 'radius', np.round(r.mean(1)[[0, nv // 2, -1]] * 1000, 1))
    for kind in KINDS:
        h = gaussian_filter(pic[kind][3], (.35 / PX[1], .35 / PX[0]), mode=('nearest', 'wrap')); hh = h[np.clip(((v - V0) / (V1 - V0) * H).astype(int), 0, H - 1)][:, (ph / TAU * W).astype(int)] / 1000; P = O + D * (r + hh)[..., None]; N0 = O + D * r[..., None]; du = np.roll(N0, -1, 1) - np.roll(N0, 1, 1); dv = np.gradient(N0, axis=0); N = A.unit(np.cross(du, dv)); N *= np.sign((N * D).sum(2).mean()); G = np.cross(np.roll(P, -1, 1) - np.roll(P, 1, 1), np.gradient(P, axis=0)); G = A.unit(G) * np.sign((G * D).sum(2).mean())
        if kind == 'hafif': K = .82 * np.exp(-(VV / 40) ** 2) * step(92, 44, np.abs(UU)); fr = fa
        else: e = sdf(UU, VV, CUP)[0]; K = np.maximum(step(16, 1.5, e), .7 * np.exp(-(VV / 40) ** 2) * step(92, 44, np.abs(UU))); q = step(40, 30, np.abs(UU)); fr = fa * (1 - q) + q * np.where(VV > 0, 1, 0); K = K * np.where(e < 1.5, 1, 1 - q * (np.abs(VV) > 40))
        K = gaussian_filter(K, (.8, .8), mode=('nearest', 'wrap')); inner = lambda k: (O[k] + D[k] * (r[k] - .0030)[:, None])[None]; P2 = np.concatenate([inner(0), P, inner(-1)]).reshape(-1, 3); pad = lambda M: np.concatenate([M[:1], M, M[-1:]]); N2, G2 = pad(N).reshape(-1, 3), pad(G).reshape(-1, 3); K2, F2 = pad(K).ravel(), pad(fr).ravel(); m = nv + 2; I, J_ = np.meshgrid(np.arange(m - 1), np.arange(nu), indexing='ij'); q = np.stack([I * nu + J_, I * nu + (J_ + 1) % nu, (I + 1) * nu + (J_ + 1) % nu, (I + 1) * nu + J_], 2).reshape(-1, 4); tr = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); nn = np.cross(P2[tr[:, 1]] - P2[tr[:, 0]], P2[tr[:, 2]] - P2[tr[:, 0]]); tr = tr if (nn * N2[tr[:, 0]]).sum() > 0 else tr[:, ::-1]
        inn = np.zeros((m, nu)); inn[[0, -1]] = 1; Ts, note = simplify(P2, np.column_stack([G2 * .0022, K2[:, None] * .006, inn.ravel()[:, None] * .01]), tr, 1150 if kind == 'hafif' else 1500, .003); us = np.unique(Ts); new = np.full(len(P2), -1); new[us] = np.arange(len(us)); Ts = new[Ts]; Uv = np.tile(ph / TAU, m)[us]; Vv = pad(np.repeat(((v - V0) / (V1 - V0))[:, None], nu, 1)).ravel()[us]; Uc = Uv[Ts]; Uc = Uc - np.round(Uc - Uc[:, :1]); Uc -= np.floor(Uc.mean(1, keepdims=True)); row = KINDS.index(kind); vi, uv, Ti = split(P2[us], Ts, np.stack([Uc, (Vv[Ts] * (H - 4) / H + 2 / H + 1 - row) / 2], 2)); ix = us[vi]; k, fo = K2[ix], F2[ix]
        out[kind] = dict(V=P2[ix], N=N2[ix], T=Ti, UV=uv, W=np.column_stack([(1 - k) * (1 - fo), (1 - k) * fo, k]), dim=1 - .55 * inn.ravel()[ix], wall=inn.ravel()[ix]); g.log(who, kind, note, len(ix), 'points')
    g.put('part_elbow', out)


# ---- the file --------------------------------------------------------------------------------------------------------------------------
def join(path):
    import pickle; from rider_a_cast import CAST; src = os.path.join(ROOT, 'assets', 'models', 'gear_body.glb'); b = open(src, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); old = b[28 + n:]; blob = bytearray(); bones = j['scenes'][0]['extras']['bones'] if 'extras' in j['scenes'][0] else j['scenes'][0]['bones']; cache = os.environ['RIDER_A_CACHE']; pic = picture(); put = lambda im, **k: (lambda o: (Image.fromarray(im).save(o, 'WEBP', method=6, **k), o.getvalue())[1])(io.BytesIO())
    stack = lambda i: (np.clip(np.concatenate([pic['hafif'][i], pic['sert'][i]])[..., :], 0, 1) * 255 + .5).astype(np.uint8)            # row 0 of the drawing = small v: the picture is turned over below, so `hafif` lies in the upper half of the UVs
    img = {}
    for name, i, k in (('mask', 0, dict(lossless=True, exact=True)), ('normal', 1, dict(quality=86)), ('orm', 2, dict(quality=82))): a = np.concatenate([(np.clip(pic[t][i], 0, 1) * 255 + .5).astype(np.uint8)[::-1] for t in KINDS]); im = Image.fromarray(a); im = im.resize((W // 1, H * 2)) if name != 'orm' else im.resize((W // 2, H), Image.BOX); img[name] = put(np.asarray(im), **k)
    views = []
    def view(d, target=None):
        while len(blob) % 4: blob.append(0)
        v = dict(buffer=0, byteOffset=len(blob), byteLength=len(d)); v.update(dict(target=target) if target else {}); blob.extend(d); views.append(v); return len(views) - 1
    keepv = {}
    def moved(i):
        if i not in keepv: v = j['bufferViews'][i]; o = v.get('byteOffset', 0); keepv[i] = view(old[o:o + v['byteLength']], v.get('target')); [views[keepv[i]].update({k: v[k]}) for k in ('byteStride',) if k in v]
        return keepv[i]
    ours = lambda n_: n_.startswith('elbow_'); keep = [m for m in j['meshes'] if not ours(m['name'])]; acc, seen = [], {}
    def ac(i):
        if i not in seen: a = dict(j['accessors'][i]); a['bufferView'] = moved(a['bufferView']); acc.append(a); seen[i] = len(acc) - 1
        return seen[i]
    for m in keep:
        for p in m['primitives']: p['attributes'] = {k: ac(i) for k, i in p['attributes'].items()}; p['indices'] = ac(p['indices'])
    old_mat = next((i for i, m in enumerate(j['materials']) if m['name'] == 'PAINT_Elbow'), None); used_t = []
    if old_mat is not None: assert old_mat == len(j['materials']) - 1; j['materials'].pop()
    tex_of = lambda m: [o for o in (m['pbrMetallicRoughness'].get('baseColorTexture'), m['pbrMetallicRoughness'].get('metallicRoughnessTexture'), m.get('normalTexture'), m.get('occlusionTexture')) if o]
    T_, I_ = [], []
    for m in j['materials']:
        for o in tex_of(m):
            t = j['textures'][o['index']]; key = o['index']
            if key not in used_t: used_t.append(key); q = json.loads(json.dumps(t)); s = q['extensions']['EXT_texture_webp']['source']; im = dict(j['images'][s]); im['bufferView'] = moved(im['bufferView']); I_.append(im); q['extensions']['EXT_texture_webp']['source'] = len(I_) - 1; T_.append(q)
            o['index'] = used_t.index(key)
    smp = dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=33071)
    if smp not in j['samplers']: j['samplers'].append(smp)
    at = {}
    for name in ('mask', 'normal', 'orm'): I_.append(dict(bufferView=view(img[name]), mimeType='image/webp', name='elbow_' + name)); T_.append(dict(sampler=j['samplers'].index(smp), extensions=dict(EXT_texture_webp=dict(source=len(I_) - 1)))); at[name] = len(T_) - 1
    j['materials'].append(dict(name='PAINT_Elbow', pbrMetallicRoughness=dict(baseColorTexture=dict(index=at['mask']), metallicRoughnessTexture=dict(index=at['orm']), roughnessFactor=1.0, metallicFactor=1.0), normalTexture=dict(index=at['normal'], scale=1.0), occlusionTexture=dict(index=at['orm']))); mat = len(j['materials']) - 1
    def add(a, ct, typ, target=34962, norm=False, mm=False):
        k = (a.tobytes(), typ, ct)
        if k in seen: return seen[k]
        d = dict(bufferView=view(k[0], target), componentType=ct, count=len(a), type=typ); d.update(dict(normalized=True) if norm else {}); d.update(dict(min=[float(x) for x in a.min(0)], max=[float(x) for x in a.max(0)]) if mm else {}); acc.append(d); seen[k] = len(acc) - 1; return seen[k]
    from rider_a_glb import G as AX; new = []
    for who in RIDERS:
        part = pickle.load(open(os.path.join(cache, f'{CAST[who].name}_part_elbow.pkl'), 'rb'))
        for kind in KINDS:
            q = part[kind]
            for sd in 'RL':
                m = 1 if sd == 'L' else -1; V, N = (q['V'] * [1, m, 1] @ AX.T).astype('<f4'), q['N'] * [1, m, 1] @ AX.T; T = q['T'] if m > 0 else q['T'][:, ::-1]; jn = np.tile([bones.index('upperArm' + sd), bones.index('foreArm' + sd), bones.index('elbow' + sd), 0], (len(V), 1)); w = np.round(q['W'] * 255).astype(int); w[np.arange(len(w)), w.argmax(1)] += 255 - w.sum(1); w = np.column_stack([w, 0 * w[:, 0]]); jn = np.where(w > 0, jn, 0); uv = q['UV'].copy(); uv[:, 1] = 1 - uv[:, 1]; c = np.round(np.column_stack([q['dim']] * 3 + [1 - q['wall']]) * 255)          # alpha 0: the turned edge does not press the clothes (bodygear.js)
                at_ = dict(POSITION=add(V, 5126, 'VEC3', mm=True), NORMAL=add(N.astype('<f4'), 5126, 'VEC3'), TEXCOORD_0=add(uv.astype('<f4'), 5126, 'VEC2'), COLOR_0=add(c.astype('u1'), 5121, 'VEC4', norm=True), JOINTS_0=add(jn.astype('u1'), 5121, 'VEC4'), WEIGHTS_0=add(w.astype('u1'), 5121, 'VEC4', norm=True)); new.append(dict(name=f'elbow_{kind}_{sd}__{who}', primitives=[dict(attributes=at_, indices=add(T.reshape(-1).astype('<u2'), 5123, 'SCALAR', 34963), material=mat)]))
    j['meshes'] = keep + new; j['nodes'] = [dict(name=m['name'], mesh=i) for i, m in enumerate(j['meshes'])] if all('children' not in n_ and 'translation' not in n_ for n_ in j['nodes']) else sys.exit('nodes of the kit are not flat'); j['scenes'][0]['nodes'] = list(range(len(j['nodes']))); j.update(accessors=acc, bufferViews=views, textures=T_, images=I_)
    while len(blob) % 4: blob.append(0)
    j['buffers'] = [dict(byteLength=len(blob))]; js = json.dumps(j, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4)
    with open(path, 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(blob)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
    print(path, len(b) // 1024, '->', (28 + len(js) + len(blob)) // 1024, 'KB', {k: len(v) // 1024 for k, v in img.items()}, 'triangles', {k: len(part[k]['T']) for k in KINDS})


# ------------------------------------------------------------------------------------------------------------------- hug
SKIN, SLEEVE, NARROW = 0.8, dict(baran=4.5), dict(kaan=1.2)                     # mm between arm and outer edge of a rim; a loose sleeve below the upper rim needs more; Kaan's sleeve is drawn in by the game


LONGER = dict(defne=93.0)          # mm from the elbow to the lower rim: just past the wide orange band of her under-sleeve (64 to 91), before the thin ring (96)


def hug(inp, out):
    """Both ends of every pad lie close round the arm (they stood off like the rim of a bucket). Places and normals are changed in the file itself, everything else stays as it is."""
    from gear_body_base import rider, unit
    b = bytearray(open(inp, 'rb').read()); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(bytes(b[20:20 + n])); o0 = 28 + n
    def arr(i, c): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; t, m = {5126: ('<f4', 4), 5121: ('u1', 1), 5123: ('<u2', 2), 5125: ('<u4', 4)}[a['componentType']]; return np.ndarray((a['count'], c), t, b, o0 + v.get('byteOffset', 0) + a.get('byteOffset', 0), (v.get('byteStride') or m * c, m))
    A = np.arange(0, 360, 5.0)
    for m in j['meshes']:
        if not m['name'].startswith('elbow_'): continue
        item, who = m['name'].split('__'); sd = item[-1]; R = rider(who); J = {k: v / 1000 for k, v in R.J.items()}; p = m['primitives'][0]; at = p['attributes']; P, N = arr(at['POSITION'], 3), arr(at['NORMAL'], 3); top = arr(at['COLOR_0'], 4)[:, 3] > 127; F = arr(p['indices'], 1).reshape(-1, 3).astype(int); X = P.astype(float).copy(); note = []
        for end, bone in (('top', 'upperArm'), ('low', 'hand')):
            B = J['foreArm' + sd]; u = unit(J[bone + sd] - B); e = np.array([1.0, 0, 0]); e = unit(e - u * (e @ u)); w = np.cross(u, e)
            def cyl(Q): q = Q - B; v = q @ u; d = q - v[:, None] * u; r = np.linalg.norm(d, axis=1); return v, np.degrees(np.arctan2(d @ w, d @ e)) % 360, r, d / np.maximum(r, 1e-9)[:, None]
            near = lambda a, x, half: np.abs((a - x + 180) % 360 - 180) < half; ring = lambda f, half: np.array([f(x, half) for x in A])
            def full(y): k = np.isfinite(y); return np.interp(A, np.r_[A[k] - 360, A[k], A[k] + 360], np.r_[y[k], y[k], y[k]])
            v, a, r, d = cyl(X); vm = v[top].max(); k = top & (v > vm - .008); now = full(ring(lambda x, h: r[k & near(a, x, h)].max() if (k & near(a, x, h)).any() else np.nan, 8.0)); want = np.full(len(A), np.nan)
            for part, add in (('Arms', SKIN), ('Jersey', 1.0)):
                if part not in R.parts: continue
                g = R.parts[part]; W = sum(g['W'].get(x + sd, np.zeros(len(g['P']))) for x in ('upperArm', 'foreArm', 'hand')); T = (g['P'] / 1000)[g['F'][(W > .4)[g['F']].all(1)]]; Q = np.vstack([(T[:, 0] * i + T[:, 1] * l + T[:, 2] * (4 - i - l)) / 4 for i in range(5) for l in range(5 - i)]); sv, sa, sr, _ = cyl(Q); q = (sv > vm - .008) & (sv < vm + .004)
                got = ring(lambda x, h: np.percentile(sr[q & near(sa, x, h)], 70) if (q & near(sa, x, h)).sum() > 2 else np.nan, 7.0) + add / 1000
                if part == 'Arms': want = got + (SLEEVE.get(who, 0) / 1000 if end == 'top' else 0)
                elif who in ('defne', 'deniz'): want = np.fmax(want, np.where(got < want + .006, got, np.nan))          # a short sleeve that reaches the rim lies below it
            want = now - NARROW.get(who, 0) / 1000 if not np.isfinite(want).any() else np.minimum(now, full(want)); c = np.exp(-.5 * (np.arange(-6, 7) * 5 / 11.0) ** 2); want = np.convolve(np.r_[want[-6:], want, want[:6]], c / c.sum(), 'valid')
            less = np.interp(a, np.r_[A, 360], np.r_[now - want, (now - want)[0]]); rim = np.interp(a, np.r_[A, 360], np.r_[now, now[0]]); f = step(vm - .044, vm - .007, v); deep = np.where(~top & (r < rim - .0022), .0035, 0) * step(vm - .016, vm - .006, v); X -= d * np.maximum(less * f + deep, 0)[:, None] * (v > 0)[:, None]; note.append(f'{end} {now.mean() * 1000:.1f} -> {want.mean() * 1000:.1f}')
            if end == 'low' and who in LONGER:                                      # the rim lies on a coloured band of the sleeve and left a frayed remainder of it to be seen
                edge = full(ring(lambda x, h: v[top & near(a, x, h)].max(), 12.0)); more = np.interp(a, np.r_[A, 360], np.r_[LONGER[who] / 1000 - edge, LONGER[who] / 1000 - edge[0]]); X += u * (np.maximum(more, 0) * step(vm - .055, vm - .020, v) * (v > 0))[:, None]; note.append(f'longer {np.maximum(LONGER[who] - edge * 1000, 0).mean():.1f}')
        key = np.unique(np.round(np.c_[P * 2e4, N * 40]).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); G = []
        for Q in (P.astype(float), X):                                          # the light follows: every normal turns as far as the surface round its point has turned
            fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); g = np.zeros((key.max() + 1, 3)); [np.add.at(g, key[F[:, i]], fn) for i in range(3)]; G.append(unit(g)[key])
        x, y = G; c = np.sum(x * y, 1, keepdims=True); h = np.cross(x, y); n1 = N + np.cross(h, N) + np.cross(h, np.cross(h, N)) / np.maximum(1 + c, .2); N[:] = np.where(c > .2, unit(n1), N); P[:] = X; q = j['accessors'][at['POSITION']]; q['min'], q['max'] = [float(x) for x in P.min(0)], [float(x) for x in P.max(0)]; print(m['name'], '  '.join(note), flush=True)
    js = json.dumps(j, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4); body = bytes(b[o0:])
    with open(out + '.part', 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(body)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(body), b'BIN\0') + body)
    os.replace(out + '.part', out); print(out, os.path.getsize(out))


if __name__ == '__main__':
    if sys.argv[1] == 'rider': on_rider(sys.argv[2])
    elif sys.argv[1] == 'hug': K_ = os.path.join(ROOT, 'assets', 'models', 'gear_body.glb'); hug(sys.argv[2] if len(sys.argv) > 2 else K_, sys.argv[3] if len(sys.argv) > 3 else K_)
    elif sys.argv[1] == 'join': join(sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'assets', 'models', 'gear_body.glb'))
    else: p = picture(); Image.fromarray(np.vstack([np.hstack([(p[k][1] * 255).astype(np.uint8), (np.dstack([p[k][2][..., 0]] * 3) * 255).astype(np.uint8)]) for k in KINDS])).save(sys.argv[2])
