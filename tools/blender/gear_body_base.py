"""Body shells of the four riders and the modelling kit of the body gear (used by gear_body.py; see there for how to run).

Idea: every item is modelled once, "flat", in the shell space (u, v, h) of a body part: u = millimetres around the body, v = millimetres along it,
h = height above the clothes. A shell knows, for every rider, where a point (u, v, h) lies on that rider's own clothes in rest pose. So one design with
one set of triangles, texture coordinates, skin weights and occlusion fits all bodies; only positions and normals differ from rider to rider.
On Kaan the shell space is true to scale (1 unit = 1 mm); the other riders get the same item in their size.
"""
import json, math, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from gear_head_geo import BVHTree, Mesh, RAD, Vector, delaunay_2d_cdt, inside, point_ao, poly_dist, round_poly, spline, sstep, unit, vertex_ao  # noqa: F401
from gear_head_parts import bk  # noqa: F401

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
RIDERS = ['kaan', 'defne', 'baran', 'deniz']
# kneeR ... elbowL: half-way joints made by bodygear.js (they turn half as far as the joint bends)
BONES = ['hips', 'spine1', 'spine2', 'chest', 'neck', 'clavR', 'clavL', 'upperArmR', 'upperArmL', 'foreArmR', 'foreArmL', 'thighR', 'thighL', 'shinR', 'shinL', 'kneeR', 'kneeL', 'elbowR', 'elbowL']
BI = {b: i for i, b in enumerate(BONES)}


# ---------------------------------------------------------------------------------------------------------------- riders
class Rider:
    """Clothes and joints of a rider in rest pose, millimetres."""
    def __init__(self, name):
        self.name = name; b = open(os.path.join(os.environ.get('RIDER_A_OUT', os.path.join(ROOT, 'assets/models')), f'rider_{name}.glb'), 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; G = json.loads(b[20:20 + n]); bl = b[28 + n:]
        CT = {5120: 'i1', 5121: 'u1', 5122: 'i2', 5123: 'u2', 5125: 'u4', 5126: 'f4'}; NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}

        def acc(i):
            a = G['accessors'][i]; v = G['bufferViews'][a['bufferView']]; d = np.dtype('<' + CT[a['componentType']]); c = NC[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); s = v.get('byteStride') or d.itemsize * c
            x = np.lib.stride_tricks.as_strided(np.frombuffer(bl, 'u1', offset=o)[:], (a['count'], c * d.itemsize), (s, 1)).copy().view(d).reshape(-1, c); return x / np.iinfo(d).max if a.get('normalized') else x
        M = {}

        def walk(i, T):
            nd = G['nodes'][i]; m = np.eye(4); x, y, z, w = nd.get('rotation', [0, 0, 0, 1]); m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.asarray(nd.get('scale', [1, 1, 1])); m[:3, 3] = nd.get('translation', [0, 0, 0]); M[i] = T @ m
            for c in nd.get('children', []): walk(c, M[i])
        for r in G['scenes'][0]['nodes']: walk(r, np.eye(4))
        self.J = {nd['name']: M[i][:3, 3] * 1000 for i, nd in enumerate(G['nodes']) if i in M and 'mesh' not in nd}; self.parts = {}
        for i, nd in enumerate(G['nodes']):
            if 'mesh' not in nd: continue
            jn = [G['nodes'][j]['name'] for j in G['skins'][nd['skin']]['joints']]
            for p in G['meshes'][nd['mesh']]['primitives']:
                P = acc(p['attributes']['POSITION']) * 1000.0; J, W = acc(p['attributes']['JOINTS_0']).astype(int), acc(p['attributes']['WEIGHTS_0']).astype(float); w = np.zeros((len(P), len(jn))); np.add.at(w, (np.arange(len(P))[:, None], J), W)
                self.parts[nd['name']] = dict(P=P, F=acc(p['indices']).reshape(-1, 3).astype(int), W={b: w[:, k] for k, b in enumerate(jn)})

    def bvh(self, names, keep):
        """Search tree of the triangles of some meshes for which keep(weights) holds."""
        V, F, o = [], [], 0
        for n in names:
            if n not in self.parts: continue
            p = self.parts[n]; k = keep(p['W']); f = p['F'][k[p['F']].all(1)]; V.append(p['P']); F.append(f + o); o += len(p['P'])
        V, F = np.concatenate(V), np.concatenate(F); return BVHTree.FromPolygons([Vector(x) for x in V], [tuple(map(int, f)) for f in F])


def cast(tree, O, D, far=420.0):
    """Outermost hit along O + D r, seen from outside (0 = none)."""
    out = np.zeros(len(O))
    for i, (o, d) in enumerate(zip(O, D)):
        h = tree.ray_cast(Vector(o + d * far), Vector(-d), far)
        if h[0] is not None: out[i] = far - h[3]
    return out


def fill_holes(r):
    """Closes gaps (0) in a wrapped (angle, height) map smoothly."""
    m = r > 0
    if m.all(): return r
    big = np.concatenate([r, r, r]); bm = np.concatenate([m, m, m]); i = ndi.distance_transform_edt(~bm, return_distances=False, return_indices=True); f = big[tuple(i)]
    for _ in range(60): f = np.where(bm, big, ndi.gaussian_filter(f, 1.5, mode='nearest'))
    return f[len(r):2 * len(r)]


# ---------------------------------------------------------------------------------------------------------------- shells
class Shell:
    """(u, v) -> rider's clothes. Subclasses give axis(v) -> (origins, frames) and the ray map; table: arc lengths measured on Kaan."""
    NB = 180
    loose = 9.0                                                              # radius limit relative to the median (baggy trousers are strapped down)
    table = {}

    def build(self, r, vs, open_mm, soft_mm, lift=0.0):
        """r: raw radii (NB, len(vs)). Envelope: fills creases narrower than open_mm, then rounds with soft_mm and stays outside of the cloth."""
        self.vs = vs; dv = vs[1] - vs[0]; mm = max(1e-3, float(np.median(r)) * 2 * math.pi / self.NB); r = fill_holes(r); r = np.minimum(r, np.median(r, 0) * self.loose + 4); self.raw = r; md = ('wrap', 'nearest')
        size = [max(1, int(round(open_mm / s)) | 1) for s in (mm, dv)]; e = ndi.grey_closing(r, size, mode='wrap'); e = ndi.gaussian_filter(e, [soft_mm / mm, soft_mm / dv], mode=md)
        for _ in range(3): e = e + ndi.gaussian_filter(np.maximum(r - e, 0), [soft_mm * .6 / mm, soft_mm * .6 / dv], mode=md) * 1.2          # only bumps that stick out push the envelope outwards
        self.r = e + lift; O, D = self.rays(); self.X = O + D * self.r[..., None]
        N = np.cross(np.roll(self.X, -1, 0) - np.roll(self.X, 1, 0), np.gradient(self.X, axis=1)); N = unit(N); N *= np.sign(np.sum(N * D, -1, keepdims=True)); self.Nr = unit(np.stack([ndi.gaussian_filter(N[..., i], [6 / mm, 6 / dv], mode=md) for i in range(3)], -1))
        if self.rider == 'kaan' and self.key not in Shell.table:                         # arc length around Kaan, inverted: angle as a function of (u, v)
            seg = np.linalg.norm(np.roll(self.X, -1, 0) - self.X, axis=2); seg = np.concatenate([seg, seg, seg]); L = np.concatenate([np.zeros((1, len(vs))), np.cumsum(seg, 0)]); T = {}
            T['quarter'] = L[self.NB + self.NB // 4] - L[self.NB]
            for nm, c in (('front', self.NB), ('back', self.NB + self.NB // 2)):
                us = np.arange(-620, 621, 4.0); T[nm] = np.stack([np.interp(us, L[:, j] - L[c, j], np.arange(len(L)) - self.NB) for j in range(len(vs))], 1)
            Shell.table[self.key] = (T, vs)
        return self

    def grid(self, q, side):
        """Grid coordinates (angle index, height index) of design points."""
        T, vs = Shell.table[self.key]; q = np.asarray(q, float); j = (q[:, 1] - vs[0]) / (vs[1] - vs[0])
        if side == 'ang': return q[:, 0] / 360 * self.NB, j                           # u in degrees from the front
        if isinstance(side, tuple): return q[:, 0] / side[1] / 360 * self.NB, j        # ('turn', mm per degree): u in mm on a sleeve of the same width everywhere, so that both ends meet behind
        i = ndi.map_coordinates(T[side], [(q[:, 0] + 620) / 4.0, j], order=1, mode='nearest'); return i, j

    def at(self, q, h=0.0, side='front'):
        """Rider-space points (mm) and shell normals."""
        i, j = self.grid(q, side); g = lambda A: np.stack([ndi.map_coordinates(np.pad(A[..., k], ((8, 8), (0, 0)), mode='wrap'), [i % self.NB + 8, j], order=3, mode='nearest') for k in range(3)], -1)
        N = unit(g(self.Nr)); return g(self.X) + N * np.broadcast_to(np.asarray(h, float), (len(i),))[:, None], N


    def cloth(self, meshes, bones, reach, mirror=False):
        """Weights of the clothes at the grid points of this shell: (angles, heights, bones)."""
        ps = [self.R.parts[m] for m in meshes if m in self.R.parts]; P = np.vstack([p['P'] for p in ps]); names = list(bones); w = np.vstack([np.stack([p['W'].get(b, np.zeros(len(p['P']))) * bones[b] for b in names], 1) for p in ps]); ok = w.sum(1) > 0.35
        d, i = cKDTree(P[ok]).query(self.X.reshape(-1, 3), k=12); g = np.exp(-(d / reach) ** 2) + 1e-6; m = (w[ok][i] * g[..., None]).sum(1).reshape(*self.X.shape[:2], -1); m = np.stack([ndi.gaussian_filter(m[..., k], [3, 3], mode=('wrap', 'nearest')) for k in range(m.shape[2])], -1)
        if mirror: sw = [names.index(b[:-1] + {'R': 'L', 'L': 'R'}[b[-1]]) if b[-1] in 'RL' else k for k, b in enumerate(names)]; m = (m + m[(-np.arange(self.NB)) % self.NB][:, :, sw]) / 2
        W = np.zeros((*m.shape[:2], len(BONES))); W[..., [BI[b] for b in names]] = m / m.sum(-1, keepdims=True); return W

    def look(self, W, q, side):
        i, j = self.grid(q, side); return np.stack([ndi.map_coordinates(np.pad(W[..., k], ((8, 8), (0, 0)), mode='wrap'), [i % self.NB + 8, j], order=1, mode='nearest') if W[..., k].any() else np.zeros(len(i)) for k in range(len(BONES))], -1)


class Torso(Shell):
    """v = 0 at the hip joints, 529 at the neck joint (Kaan); above V0 the rays fan out upwards, so that shoulders and neck are covered too. u from the front or the back centre line."""
    V0, RV, key, bones = 340.0, 170.0, 'torso', None

    def __init__(self, R, open_mm=70, soft_mm=16):
        self.rider = R.name; self.R = R; J = R.J; self.k = (J['neck'][1] - J['hips'][1]) / 529.0; vs = np.arange(-90, 596, 6.0); self.vs = vs
        arm = lambda W: sum(W.get(b, 0) for b in ('upperArmR', 'upperArmL', 'foreArmR', 'foreArmL', 'handR', 'handL')) < 0.55
        tree = R.bvh(['Jersey', 'Pants', 'Body'], lambda W: arm(W) & (W.get('head', 0) + sum(W[t] for t in W if t.startswith('tail')) < 0.6) & (W['thighR'] + W['thighL'] < 0.9)); O, D = self.rays(); s = O.shape; r = cast(tree, O.reshape(-1, 3), D.reshape(-1, 3), 420).reshape(s[:2])
        r = np.maximum(r, r[(-np.arange(self.NB)) % self.NB])                             # protectors are symmetric: the larger half counts
        if R.name != 'kaan':                                                             # a wide shirt is strapped down: the shell stays close to Kaan's trunk, scaled to this rider (the game presses the cloth in)
            K = shell('torso', 'kaan').raw; k = ndi.gaussian_filter1d(np.percentile(fill_holes(r) / K, 35, axis=0), 6, mode='nearest'); top = K * k + 12.0 + 60 * sstep(400, 460, vs)[None]; r = np.minimum(r, top)
        up = sstep(440, 500, vs)[None]; wide = ndi.gaussian_filter(ndi.grey_closing(fill_holes(r), (15, 7), mode='wrap'), [7, 5], mode=('wrap', 'nearest')); wide = wide + ndi.gaussian_filter(np.maximum(r - wide, 0), [5, 4], mode=('wrap', 'nearest'))          # shoulder straps run in one wide bow over the collar bone
        self.build(r * (1 - up) + np.maximum(wide, r * .96) * up, vs, open_mm, soft_mm); self.W = None

    def rays(self):
        a = -np.arange(self.NB) * 2 * math.pi / self.NB; v = self.vs; ph = np.maximum(v - self.V0, 0) / self.RV; y = self.R.J['hips'][1] + np.minimum(v, self.V0) * self.k
        D = np.stack([np.cos(a)[:, None] * np.cos(ph), np.broadcast_to(np.sin(ph), (len(a), len(v))), np.sin(a)[:, None] * np.cos(ph)], -1); O = np.zeros_like(D); O[..., 1] = y; O[..., 0] = self.R.J['chest'][0] * 0; return O, D

    def weights(self, q, side, arms=False):
        if arms is False: k = (.95 * sstep(375, 445, np.asarray(q, float)[:, 1]))[:, None]; return self.weights(q, side, 0) * (1 - k) + self.weights(q, side, True) * k          # the shoulder straps go along with the shoulders
        arms = bool(arms)
        """Skin weights of the shirt under the design points, smoothed (measured on Kaan); normally without the arms, arms=True: exactly like the cloth."""
        if self.W is None: self.W = {}
        if arms not in self.W:
            a = 1.0 if arms else 0.0; self.W[arms] = self.cloth(['Jersey'], dict(hips=1, spine1=1, spine2=1, chest=1, neck=1, clavR=.5 + a / 2, clavL=.5 + a / 2, upperArmR=a, upperArmL=a), 30.0 - 12 * a, True)
        return self.look(self.W[arms], q, side)


class Limb(Shell):
    """Leg (v = 0 at the knee, + towards the hip, - towards the ankle; u = 0 in front) or arm (v = 0 at the elbow, + towards the shoulder; u = 0 at the tip of the elbow)."""
    loose = 1.28

    def __init__(self, R, kind, side, ref=None, open_mm=26, soft_mm=7):
        self.rider = R.name; self.R = R; self.key = kind; self.side = side; b = {'leg': ('thigh', 'shin', 'foot'), 'arm': ('upperArm', 'foreArm', 'hand')}[kind]; A, B, C = (R.J[x + side] for x in b); ref = ref or R
        A0, B0, C0 = (ref.J[x + side] for x in b); self.ku = np.linalg.norm(A - B) / np.linalg.norm(A0 - B0); self.kd = np.linalg.norm(C - B) / np.linalg.norm(C0 - B0); vs = {'leg': np.arange(-400, 261, 5.0), 'arm': np.arange(-190, 372, 5.0)}[kind]; self.vs = vs; self.b = b; self.BP = B
        up, dn = unit(A - B), unit(C - B); f = np.arange(-700, 701, 5.0); L = np.where(f[:, None] > 0, B + up * (f * self.ku)[:, None], B - dn * (f * self.kd)[:, None]); L = ndi.gaussian_filter1d(L, 7, axis=0, mode='nearest'); self.c = np.stack([np.interp(vs, f, L[:, k]) for k in range(3)], 1)
        T = unit(np.gradient(L, axis=0)); self.t = unit(np.stack([np.interp(vs, f, T[:, k]) for k in range(3)], 1)); m = B - (A + C) / 2; self.f = unit(m - self.t * (self.t @ m)[:, None]); self.s = np.cross(self.t, self.f); self.lat = float(np.sign((self.s @ [0, 0, 1.0]).mean() * (1 if side == 'R' else -1)))
        up_ = {'leg': ('thigh', 'shin', 'foot'), 'arm': ('upperArm', 'foreArm', 'hand')}[kind]; tree = R.bvh(['Pants', 'Body', 'Pads'] if kind == 'leg' else ['Jersey', 'Body', 'Gloves'], lambda W: sum(W[x + side] for x in up_) > (0.5 if kind == 'leg' else 0.30)); O, D = self.rays(); r = cast(tree, O.reshape(-1, 3), D.reshape(-1, 3), 170).reshape(O.shape[:2])
        if kind == 'leg' and 'Pads' in R.parts: c = np.cos(np.arange(self.NB) * 2 * math.pi / self.NB)[:, None]; r = r - 13.0 * sstep(-.1, .7, c) * sstep(-125, -70, vs) * sstep(100, 60, vs)          # her own guards are pressed flat under the new ones
        if kind == 'leg': r = np.minimum(fill_holes(r), self.lean())
        self.build(r, vs, open_mm, soft_mm)

    BUILD = dict(kaan=1.0, baran=1.09, defne=.95, deniz=.97)

    def lean(self):
        """A knee guard is strapped to the leg, not to the trousers: radii (mm) of a leg in cloth, in front, at the sides and behind, by height. Wide trousers do not blow the guard up any more (it was
        as big as the helmet); the game draws the cloth in to both rims (src/render/bodygear.js, tuck)."""
        v = [-400, -340, -290, -240, -195, -150, -110, -70, -40, -10, 20, 60, 110, 150, 260]; c = np.cos(np.arange(self.NB) * 2 * math.pi / self.NB)[:, None]
        f, s, b = (np.interp(self.vs, v, x)[None] for x in ([41, 43, 46, 49, 53, 57, 60, 63, 65.5, 67, 67, 67, 69, 72, 80], [37, 39, 42, 47, 52, 54, 55, 54.5, 55, 56, 57, 59, 62, 65, 74], [39, 41, 45, 53, 61, 64, 63, 60, 57, 55, 55, 57.5, 62, 66, 76]))
        return (s + (f - s) * np.maximum(c, 0) ** 2 + (b - s) * np.maximum(-c, 0) ** 2) * self.BUILD[self.rider]

    def rays(self):
        a = np.arange(self.NB) * 2 * math.pi / self.NB; D = np.cos(a)[:, None, None] * self.f[None] + np.sin(a)[:, None, None] * self.s[None]; return np.broadcast_to(self.c[None], D.shape).copy(), D

    def weights(self, q, side, span=62.0, rear=None):
        """Three joints: upper bone, half-way joint, lower bone. rear: 'sleeve' = in the hollow of the joint like the cloth, 'cloth' = like the cloth everywhere."""
        if rear:
            if not hasattr(self, 'Wc'): s = self.side; self.Wc = self.cloth(['Pants', 'Body'] if self.key == 'leg' else ['Jersey', 'Body'], {self.b[0] + s: 1, self.b[1] + s: 1}, 14.0)
            C = self.look(self.Wc, q, side); k = 1.0 if rear == 'cloth' else sstep(55, 110, np.abs(np.asarray(q)[:, 0]))[:, None]; return C * k + self.weights(q, side, span) * (1 - k)
        v = np.asarray(q, float)[:, 1]; t = np.clip(v / span, -1, 1); t = np.sign(t) * sstep(0, 1, np.abs(t)); W = np.zeros((len(v), len(BONES))); s = self.side; W[:, BI[self.b[0] + s]] = np.maximum(t, 0); W[:, BI[self.b[1] + s]] = np.maximum(-t, 0); W[:, BI[('knee' if self.key == 'leg' else 'elbow') + s]] = 1 - np.abs(t); return W


_riders, _shells = {}, {}


def rider(n):
    if n not in _riders: _riders[n] = Rider(n)
    return _riders[n]


def shell(name, r):
    """name: torso, legR, legL, armR, armL."""
    if (name, r) not in _shells:
        if r != 'kaan': shell(name if name == 'torso' else name[:3] + 'R', 'kaan')
        elif name[-1] == 'L': shell(name[:3] + 'R', 'kaan')
        _shells[name, r] = Torso(rider(r)) if name == 'torso' else Limb(rider(r), name[:3], name[3], rider('kaan'))
    return _shells[name, r]


# ------------------------------------------------------------------------------------------------------- modelling in shell space
def area(Q):
    x, y = Q[:, 0], Q[:, 1]; return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def ccw(Q):
    Q = np.asarray(Q, float); return Q if area(Q) > 0 else Q[::-1]


def thin(Q, hmax=24.0, turn=26.0, nmin=6):
    """Few points on a dense closed outline: at most hmax mm apart and `turn` degrees per step."""
    Q = np.asarray(Q, float); d = np.roll(Q, -1, 0) - Q; l = np.linalg.norm(d, axis=1); k = l > 1e-6; Q, d, l = Q[k], d[k], l[k]; a = np.arctan2(d[:, 1], d[:, 0]); t = np.abs((a - np.roll(a, 1) + math.pi) % (2 * math.pi) - math.pi) / RAD
    c = np.concatenate([[0], np.cumsum(l / hmax + np.roll(t, -1) / turn)]); n = max(nmin, int(math.ceil(c[-1]))); s = np.linspace(0, c[-1], n + 1)[:-1]; P = np.vstack([Q, Q[:1]]); return np.stack([np.interp(s, c, P[:, i]) for i in (0, 1)], 1)


def inset(Q, s):
    """Closed CCW outline moved s mm inwards (negative: outwards)."""
    a, b = Q - np.roll(Q, 1, 0), np.roll(Q, -1, 0) - Q; na, nb = unit(np.c_[-a[:, 1], a[:, 0]]), unit(np.c_[-b[:, 1], b[:, 0]]); m = na + nb; m = m / np.maximum(np.sum(m * m, 1, keepdims=True) / 2, 0.55); return Q + m * s


WEAR = ["kaan"]                                                              # rider whose clothes give the weights of the webbing


def on_shirt(q, side):
    """Skin weights for webbing: exactly those of the shirt triangle below every point, on the rider named by WEAR (wide shirts follow the arm below the armpit)."""
    r = WEAR[0]; R = rider(r); p = R.parts['Jersey']
    if r not in SHIRT: arm = sum(p['W'].get(b, 0) for b in ('foreArmR', 'foreArmL', 'handR', 'handL')); F = p['F'][(arm[p['F']] < .05).all(1)] if np.ndim(arm) else p['F']; SHIRT[r] = F, BVHTree.FromPolygons([Vector(x) for x in p['P']], [tuple(map(int, f)) for f in F])
    F, tree = SHIRT[r]; X, _ = shell('torso', r).at(q, 4.0, side); W = np.zeros((len(X), len(BONES)))
    for i, x in enumerate(X):
        c, _, k, _ = tree.find_nearest(Vector(x)); f = F[k]; A = p['P'][f]; b = np.clip(np.linalg.lstsq(np.vstack([A.T, np.full(3, 1e3)]), np.r_[np.array(c), 1e3], rcond=None)[0], 0, 1); b /= b.sum()
        for n, w in p['W'].items():
            if n in BI: W[i, BI[n]] = w[f] @ b
    return W / np.maximum(W.sum(1, keepdims=True), 1e-6)


SHIRT = {}


def as_on_kaan(K, P, name='', keep=65):
    """Hard shell: the shape it has on Kaan, moved, turned and scaled to where the rider's own body puts most of its points (on top of the shoulder the rays of a thin arm cross each other)."""
    w = np.ones(len(K), bool)
    for _ in range(25):
        a, b = K[w].mean(0), P[w].mean(0); A, B = K[w] - a, P[w] - b; U, S, V = np.linalg.svd(B.T @ A); d = np.array([1, 1, np.sign(np.linalg.det(U @ V))]); s = (S * d).sum() / (A * A).sum(); Q = (K - a) @ (U * d @ V).T * s + b; e = np.linalg.norm(Q - P, axis=1); w = e <= np.percentile(e, keep)
    print('   cast', name, 'size %.3f' % s, 'away from the own shell: half of it %.1f, 65 %% %.1f, worst %.1f mm' % (np.median(e), np.percentile(e, 65), e.max()), flush=True); return Q


class Part:
    """Triangles in the shell space of one body part. rigid: 0 = bends like the cloth ... 1 = the whole part moves with the weights of its centre."""
    def __init__(self, sh, side='front', mat='PAINT', rigid=0.0, weights=None, ao=1.0, centre=None):
        self.centre = centre; self.sh, self.side, self.mat, self.rigid, self.w, self.ao = sh, side, mat, rigid, weights, ao; self.Q, self.H, self.U, self.G, self.F, self.K = np.zeros((0, 2)), np.zeros(0), np.zeros((0, 2)), np.zeros(0, int), np.zeros((0, 3), int), np.zeros(0)

    def add(self, Q, H, U, F, g=0, k=1.0):
        """g: smoothing group; k: brightness of the vertices (extra occlusion)."""
        o = len(self.Q); Q = np.asarray(Q, float); n = len(Q); self.Q = np.vstack([self.Q, Q]); self.H = np.r_[self.H, np.broadcast_to(np.asarray(H, float), (n,))]; self.U = np.vstack([self.U, U]); self.G = np.r_[self.G, np.full(n, g)]; self.F = np.vstack([self.F, np.asarray(F, int).reshape(-1, 3) + o]); self.K = np.r_[self.K, np.broadcast_to(np.asarray(k, float), (n,))]; return o

    def merge(self, *ps):
        for p in ps: g = (self.G.max() + 1) if len(self.G) else 0; self.add(p.Q, p.H, p.U, p.F, 0, p.K); self.G[-len(p.Q):] = p.G + g
        return self

    def solve(self, rider_name):
        """Positions and face-weighted normals on a rider."""
        s = shell(self.sh, rider_name); fit = getattr(self, 'fit', None); P, _ = s.at(self.Q, self.H + (fit(rider_name, self.Q) if fit else 0), self.side); P = as_on_kaan(shell(self.sh, 'kaan').at(self.Q, self.H, self.side)[0], P, rider_name) if getattr(self, 'cast', False) and rider_name != 'kaan' else P; f = self.F; fn = np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]); Q = self.Q.copy(); w = getattr(self, 'wrap', None); Q[:, 0] = np.where(np.abs(Q[:, 0]) > w - .05, w, Q[:, 0]) if w and w is not True else Q[:, 0]; key = np.round(np.c_[Q * 50, self.H * 50, self.G]).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
        N = np.zeros((inv.max() + 1, 3))
        for k in range(3): np.add.at(N, inv[f[:, k]], fn)
        return P, unit(N)[inv]

    def skin(self):
        s = shell(self.sh, WEAR[0] if self.sh == 'torso' else 'kaan')
        if isinstance(self.w, str): W = np.zeros((len(self.Q), len(BONES))); W[:, BI[self.w]] = 1; return W
        W = self.w(self.Q) if self.w else s.weights(self.Q, self.side)
        if self.rigid: c = (self.Q.min(0) + self.Q.max(0)) / 2 if self.centre is None else np.asarray(self.centre, float); W0 = (self.w(c[None]) if self.w else s.weights(c[None], self.side)); W = W * (1 - self.rigid) + W0 * self.rigid
        return W


def tri(Q, holes=(), lines=(), size=28.0, pts=None):
    """Constrained triangulation of an outline with holes: -> points (outline first, then holes, lines, inner points), faces."""
    V, E, o = [], [], 0
    for L, cl in [(Q, True)] + [(h, True) for h in holes] + [(np.asarray(l, float), False) for l in lines]:
        n = len(L); V.append(L); E += [(o + i, o + (i + 1) % n) for i in range(n if cl else n - 1)]; o += n
    B = np.vstack(V)
    if size:
        lo, hi = B.min(0), B.max(0); dy = size * 0.866; ny = max(1, int((hi[1] - lo[1]) / dy)); G = np.array([(lo[0] + (i + 0.5 * (j % 2)) * size + ((hi[0] - lo[0]) % size) / 2 - size * .25, lo[1] + (j + 0.5) * (hi[1] - lo[1]) / ny) for j in range(ny) for i in range(-1, int((hi[0] - lo[0]) / size) + 2)])
        k = inside(Q, G) & (cKDTree(B).query(G)[0] > size * 0.55)
        for L in [Q, *holes]: k &= poly_dist(L, G) > size * 0.45
        for L in lines: k &= poly_dist(np.asarray(L, float), G, False) > size * 0.45
        for h in holes: k &= ~inside(h, G)
        V.append(G[k])
    if pts is not None: X = np.asarray(pts, float).reshape(-1, 2); X = X[inside(Q, X) & (cKDTree(np.vstack(V)).query(X)[0] > 7) & (poly_dist(Q, X) > 6)]; V.append(X)
    P = np.vstack(V); c, sc = P.min(0), np.ptp(P, axis=0).max(); v, _, f, orig, _, _ = delaunay_2d_cdt([Vector(p) for p in (P - c) / sc], E, [], 0, 1e-7, True); v = np.array([list(x) for x in v]) * sc + c; mp = np.array([orig[i][0] if orig[i] else -1 for i in range(len(v))]); f = np.array([t for t in f if len(t) == 3], int)
    if (mp < 0).any(): P = np.vstack([P, v[mp < 0]]); mp[mp < 0] = np.arange(len(P) - (mp < 0).sum(), len(P))
    f = mp[f]; m = P[f].mean(1); k = inside(Q, m)
    for h in holes: k &= ~inside(h, m)
    f = f[k]; d1, d2 = P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]; a = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; f[a < 0] = f[a < 0][:, ::-1]; return P, f[np.abs(a) > 1e-4]


def crossings(Q, L):
    """Closed outline Q -> [(edge, place on it)] where the lines L cross it."""
    A, B = Q, np.roll(Q, -1, 0); o = set()
    for l in L:
        l = np.asarray(l, float)
        for c, d in zip(l[:-1], l[1:]):
            r, s = B - A, d - c; k = r[:, 0] * s[1] - r[:, 1] * s[0]; k = np.where(np.abs(k) < 1e-9, 1e-9, k); w = c - A; t, u = (w[:, 0] * s[1] - w[:, 1] * s[0]) / k, (w[:, 0] * r[:, 1] - w[:, 1] * r[:, 0]) / k
            o |= {(int(i), round(float(t[i]), 4)) for i in np.where((t > .02) & (t < .98) & (u >= 0) & (u <= 1))[0]}
    return sorted(o)


def bossed(h, fields):
    """Height function with raised (or sunk) fields [(closed outline, millimetres, chamfer width)] -> (function, crease lines)."""
    F = [(ccw(o), mm, w) for o, mm, w in fields]; g = h if callable(h) else (lambda q: np.full(len(q), float(h)))
    def f(q):
        z = np.array(g(q), float)
        for o, mm, w in F: z = z + mm * np.where(inside(o, q), np.clip(poly_dist(o, q) / w, 0, 1), 0)
        return z
    return f, [np.vstack([x, x[:1]]) for o, _, w in F for x in (o, inset(o, w))]


def plate(p, out, h, base=0.0, bevel=2.0, holes=(), lines=(), size=28.0, hmax=24.0, turn=26.0, uv=None, prof=None, hole_prof=None, wall_k=0.75, pts=None, raw=False, unfold=0.0, fields=()):
    """unfold: how far the walls spread outwards in the texture (1 = true to scale). Plate with rounded rim and walls down to `base`, optionally with holes. h: height or function(q). prof: [(inset, drop below the top)] from the top rim to the edge.
    fields: moulded steps of the surface, see bossed(); they may run out over the rim."""
    out = ccw(out) if raw else thin(ccw(out), hmax, turn)
    if len(fields):
        h, L = bossed(h, fields); lines = [*lines, *L]; X = crossings(inset(out, (prof or [(bevel, 0)])[0][0]), L); o = []
        for i in range(len(out)): o.append(out[i]); o += [out[i] + (out[(i + 1) % len(out)] - out[i]) * t for j, t in X if j == i]
        out = np.array(o)
    hl = [(ccw(x) if len(x) < 8 else thin(ccw(x), 60, 80, 4))[::-1] for x in holes]; hf = h if callable(h) else (lambda q: np.full(len(q), float(h))); prof = prof or [(bevel, 0.0), (0.0, bevel)]; hp = hole_prof or prof
    top = inset(out, prof[0][0]); ht = [inset(x, hp[0][0]) for x in hl]; P, F = tri(top, [x[::-1] for x in ht], lines, size, pts); g = (p.G.max() + 1) if len(p.G) else 0; p.add(P, hf(P), uv(P), F, g)
    for L, pr in [(out, prof)] + [(x, hp) for x in hl]:
        n = len(L); R = [(inset(L, a), d) for a, d in pr]; hs = [hf(R[0][0]) - d for _, d in R] + [np.full(n, float(base))]; qs = [r[0] for r in R] + [L - (inset(L, 1.0) - L) * 0.6]; Q = np.vstack(qs); H = np.concatenate(hs); m = len(qs); f = []
        for i in range(m - 1):
            for j in range(n): a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j; f += [(a, d, b), (b, d, c)]
        k = np.r_[np.ones(n * (m - 1)), np.full(n, wall_k)]; top0 = R[0][1]; qu = [inset(L, a - unfold * (d - top0)) for a, d in pr]; qu.append(inset(L, R[-1][1] * 0 - unfold * float(np.max(hs[0]) - base)) if unfold else qu[-1]); p.add(Q, H, uv(np.vstack(qu)), f, g, k)
    return p


def quarter(v, key='torso'):
    """u of the side line (half way between front and back centre) at height v."""
    if key not in Shell.table: shell('torso' if key == 'torso' else key + 'R', 'kaan')
    T, vs = Shell.table[key]; return np.interp(v, vs, T['quarter'])


def ribbon(p, path, w, h, t=1.8, n=8, strip='web', v=(0.6, 19.4), u0=0.0, ends=True, dense=False, uv=None):
    """Webbing along a path [(u, v)] in shell space; h: height of its underside (number or list along the path)."""
    c = np.asarray(path, float) if dense else spline(path); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; s = np.linspace(0, l[-1], n + 1); C = np.stack([np.interp(s, l, c[:, i]) for i in (0, 1)], 1); T = unit(np.gradient(C, axis=0)); W = np.c_[-T[:, 1], T[:, 0]]; hh = np.interp(s / l[-1], np.linspace(0, 1, len(np.atleast_1d(h))), np.atleast_1d(h)); ww = np.interp(s / l[-1], np.linspace(0, 1, len(np.atleast_1d(w))), np.atleast_1d(w))[:, None] / 2
    g = (p.G.max() + 1) if len(p.G) else 0; a, b = C + W * ww, C - W * ww; m = n + 1; v = v if uv is None else (0.0, 1.0); U = (lambda x: bk(strip, s + u0, np.full(m, x))) if uv is None else (lambda x: uv(s + u0, np.full(m, np.clip(x, 0, 1))))
    for k, (A, HA, ua, B, HB, ub) in enumerate(((a, hh + t, v[0], b, hh + t, v[1]), (a + W * .3, hh - 1.0, v[0], a, hh + t, v[0] + 0.8), (b, hh + t, v[1] - 0.8, b - W * .3, hh - 1.0, v[1]))):
        f = []
        for i in range(n): f += [(i, m + i, i + 1), (i + 1, m + i, m + i + 1)]
        p.add(np.vstack([A, B]), np.r_[HA, HB], np.vstack([U(ua), U(ub)]), f, g + k, 1.0 if k == 0 else np.r_[np.full(m, .7 if k == 1 else 1), np.full(m, 1 if k == 1 else .7)])
    if ends:
        for i, sgn in ((0, 1), (n, -1)): q = np.array([a[i], b[i], b[i] - T[i] * sgn * .3, a[i] - T[i] * sgn * .3]); p.add(q, [hh[i] + t, hh[i] + t, hh[i] - 1, hh[i] - 1], np.array([U(v[0])[i], U(v[1])[i], U(v[1])[i], U(v[0])[i]]), [(0, 1, 2), (0, 2, 3)] if sgn < 0 else [(0, 2, 1), (0, 3, 2)], g + 4 + (i > 0))
    return p


def local(c, ang=0.0):
    """Local drawing frame: points (x, y) in mm around c, turned by ang degrees."""
    a = ang * RAD; R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); return lambda q: np.asarray(q, float).reshape(-1, 2) @ R.T + np.asarray(c, float)


def black(strip='grain', k=1.0, c=(0, 0)):
    """uv on the shared trim sheet for flat parts."""
    a, b = {'grain': (0, 20), 'rubber': (20, 30), 'web': (66, 86), 'metal': (86, 94), 'dark': (94, 100)}[strip]
    return lambda q: bk(strip, (q[:, 0] - c[0]) * k, np.abs(((q[:, 1] - c[1]) * k + (b - a) * 50) % (2 * (b - a)) - (b - a)))


def buckle(p, c, ang, w=25.0, l=40.0, h=6.0, base=-1.0):
    """Side-release buckle: female half with two side windows, the prongs, the ladder end."""
    f = local(c, ang); u = black('grain', 1.0, c); b = w / 2 + 3
    plate(p, f(round_poly([(-2, -b), (l * .42, -b + 1.0), (l * .5, -b * .62), (l * .5, b * .62), (l * .42, b - 1.0), (-2, b)], 3)), h, base, 1.4, size=0, hmax=30, turn=48, uv=u)
    plate(p, f(round_poly([(-l * .5, -b * .8), (-4, -b * .8), (-4, -b * .98), (0.5, -b * .98), (0.5, b * .98), (-4, b * .98), (-4, b * .8), (-l * .5, b * .8)], 1.4)), h * .8, base, 1.2, size=0, hmax=30, turn=60, uv=u, holes=[f(round_poly([(-l * .38, -b * .58), (-l * .28, -b * .58), (-l * .28, b * .58), (-l * .38, b * .58)], 1))])
    return p


def clip(p, c, ang, w=25.0, l=38.0, h=6.0, base=-1.0):
    """Small buckle of the side straps: two bevelled halves with a step between them."""
    f = local(c, ang); u = black('grain', 1.0, c); b = w / 2 + 2.6
    plate(p, f(np.array([(-2, -b), (l * .40, -b), (l * .5, -b * .6), (l * .5, b * .6), (l * .40, b), (-2, b)])), h, base, 1.6, size=0, raw=True, uv=u)
    plate(p, f(np.array([(-l * .5, -b * .82), (-2, -b * .82), (-2, b * .82), (-l * .5, b * .82)])), h * .72, base, 1.4, size=0, raw=True, uv=u); return p


def bolt(p, c, r=4.5, h=8.0, base=0.0, strip='metal', n=8, deep=True):
    """Flat screw head with a socket."""
    a = np.arange(n) * 2 * math.pi / n; R = lambda k: np.asarray(c, float) + np.stack([np.cos(a), np.sin(a)], 1) * r * k; g = (p.G.max() + 1) if len(p.G) else 0; o = []
    for k, z, st, v, sh in ((1.0, base, strip, 1, .7), (1.0, h - .8, strip, 2, 1), (0.82, h, strip, 3.4, 1), (0.50, h, strip, 5, 1)): o.append((R(k), np.full(n, float(z)), bk(st, a * 5, np.full(n, v)), sh))
    f = [t for i in range(3) for j in range(n) for t in ((i * n + j, i * n + (j + 1) % n, (i + 1) * n + j), (i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j))]; p.add(np.vstack([x[0] for x in o]), np.concatenate([x[1] for x in o]), np.vstack([x[2] for x in o]), f, g, np.concatenate([np.full(n, x[3]) for x in o]))
    if not deep: p.add(R(.5), h, bk('dark', a, np.full(n, 3.)), [(0, j, j + 1) for j in range(1, n - 1)], g + 1); return p
    q = R(.5); p.add(np.vstack([q, R(.42)]), np.r_[np.full(n, float(h)), np.full(n, h - 1.4)], np.vstack([bk('dark', a, np.full(n, 1.)), bk('dark', a, np.full(n, 3.))]), [t for j in range(n) for t in ((j, (j + 1) % n, n + j), ((j + 1) % n, n + (j + 1) % n, n + j))], g + 1); p.add(R(.42), h - 1.4, bk('dark', a, np.full(n, 3.)), [(0, j, j + 1) for j in range(1, n - 1)], g + 2); return p
