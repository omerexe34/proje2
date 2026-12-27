"""The chin strap of the open helmet on the head of each rider, as if pulled tight: writes the table JAW into src/render/headgear.js, whose fitted() bends the strap when the helmet is put on.
    $BAKE_PY tools/blender/gear_head_jaw.py        (from the folder of the game; again when the jaw, the ears or the beard of a head (face_<rider>.glb) or the strap of `pist` changes)
Nine cuts of the strap run from the divider below the ear to the middle under the chin. Each head pulls a string from the divider to the middle tight; it is held off by the skin and by a beard, and the band with its real
width is then lifted until it lies free of the skin. Millimetres, right half, axes of the helmet. NAPE: how far the adjusting wheel stands back, so that it lies on the nape of each head and does not sink into it."""
import json, math, os, re, struct, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
from gear_head_base import F_strap, hug_strap
RIDERS = ('kaan', 'defne', 'baran', 'deniz'); JS = 'src/render/headgear.js'
DIVIDER = dict(kaan=(-52, 3.4), defne=(-46, 4.6), baran=(-54, 6.4), deniz=(-50, 6.0))          # height of the divider (just below the ear) and how far it stands off, so that the two legs pass the ear


def prims(f, node):
    b = open(f, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J, B = json.loads(b[20:20 + n]), b[28 + n:]; nd = next(q for q in J['nodes'] if q.get('name') == node); R = {}
    def acc(i):
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; assert not v.get('extensions'), 'compressed'; t = {5126: '<f4', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5120: '<i1', 5121: '<u1'}[a['componentType']]; c = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]; k = np.dtype(t).itemsize; st = v.get('byteStride', 0) or c * k; o = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        P = np.frombuffer(np.frombuffer(B[o:o + st * (a['count'] - 1) + c * k] + b'\0' * (st - c * k), np.uint8).reshape(-1, st)[:, :c * k].tobytes(), t).reshape(-1, c).astype(float); return np.maximum(P / np.iinfo(np.dtype(t)).max, -1) if a.get('normalized') else P
    for p in J['meshes'][nd['mesh']]['primitives']:
        P = acc(p['attributes']['POSITION']) * np.array(nd.get('scale', [1, 1, 1])) + np.array(nd.get('translation', [0, 0, 0])); R[J['materials'][p['material']].get('name', '?')] = (P * (1000 if np.abs(P).max() < 2 else 1), acc(p['indices']).astype(int).reshape(-1, 3), acc(p['attributes']['NORMAL']))
    return R
def parts(P, F):
    q = np.unique(np.round(P, 2), axis=0, return_inverse=True)[1].ravel(); G = q[F]; n = q.max() + 1; c = connected_components(coo_matrix((np.ones(len(G) * 2), (np.r_[G[:, 0], G[:, 1]], np.r_[G[:, 1], G[:, 2]])), (n, n)), False)[1]; return c[q]
class Skin:
    def __init__(s, w):
        P, F, N = next(iter(prims('assets/models/face_%s.glb' % w, 'Skin').values())); a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]; k = 6; W = [(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]; s.X = np.concatenate([a + (b - a) * u + (c - a) * v for u, v in W]); n = np.cross(b - a, c - a); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9; s.N = np.tile(n, (len(W), 1)); s.t = cKDTree(s.X); s.P = P
    def d(s, Q): e, i = s.t.query(Q, k=4); v = Q - s.X[i[:, 0]]; g = np.sign(np.einsum('ij,ij->i', v, s.N[i[:, 0]])); return e[:, 0] * g


class Nothing:                                                       # takes the triangles of the strap and throws them away: only its middle line is wanted
    def __getattr__(s, n): return lambda *a, **k: 0


def old_line():
    z = lambda x, y: math.sqrt(max(0.0, 1 - ((x + 10) / 100) ** 2 - ((y + 10) / 117.5) ** 2)) * 77.5 + 5; d = (-2, -60)                      # as in gear_head_base.y_straps, called with this divider by gear_head_make.py
    return hug_strap(Nothing(), F_strap, [(*d, z(*d)), (d[0] + 8, -86, 66), (d[0] + 17, -110, 52), (d[0] + 29, -127, 27), (d[0] + 36, -133, 0)], 1.2, 15.0, 1.4, 9, mid_end=True)


unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
G = 2.2                                                              # the middle line of the band stays this far from the skin
def frames(C, N): T = np.gradient(C, axis=0); T[-1] = [0, 0, -1]; T = unit(T); N = unit(N - T * np.sum(N * T, 1)[:, None]); return np.stack([T, np.cross(N, T), N], 2)


def push(s, X, hair):
    d = s.d(X); e, i = s.t.query(X); v = X - s.X[i]; n = np.where((e > .3)[:, None], v / np.maximum(e, 1e-6)[:, None] * np.sign(d)[:, None], s.N[i]); k = d < G; X[k] += n[k] * (G - d[k])[:, None]
    if hair is not None: e, i = hair.query(X); k = e < 1.5; X[k] += np.array([.35, -.9, 0]) * (1.5 - e[k])[:, None]
    return X


def nape(who):
    """The wheel at the back with its plate and its band, in the length of each rider (SIZE in headgear.js): moved back until wheel and plate are free of the skin."""
    P, F = prims('assets/models/gear_head.glb', 'helmet_pist')['M_Black'][:2]; c = parts(P, F); own, big = np.zeros(len(P), bool), np.zeros(len(P), bool); size = {k: float(v) for k, v in re.findall(r'(\w+): ([\d.]+)', re.search(r'const SIZE = \{(.*?)\}', open(JS).read())[1])}
    for i in np.unique(c):
        j = c == i; lo, hi = P[j].min(0), P[j].max(0)
        if hi[1] < 12 and lo[1] < -54 and hi[0] < -55 and hi[2] < 66 and hi[0] - lo[0] < 40: own |= j; big |= j & (hi[2] < 30)
    assert len(np.unique(c[own])) == 3, 'wheel, plate and band expected'; t = F[big[F[:, 0]]]; R = {}
    for w in who:
        s = Skin(w); X = P.copy(); b = X[:, 0] < -12; X[b, 0] = -12 + (X[b, 0] + 12) * size[w]
        for dx in np.arange(-3, 25, .5):
            Y = X - np.outer(dx * np.clip(-P[:, 1] / 50, 0, 1), [1, 0, 0]); d = s.d(np.concatenate([Y[t].mean(1), Y[big]])).min()
            if d >= .4: break
        R[w] = round(float(dx), 1); print('%-6s wheel back by %.1f, %.1f from the skin' % (w, dx, d))
    return R


def main():
    C0, N0 = old_line(); OUT = {}
    F0 = frames(C0, N0); L0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C0, axis=0), axis=1))]; L0 /= L0[-1]
    Af, Ar = np.array([40, 56, 62.0]), np.array([-64, -4, 78.0])
    for w in RIDERS:
        s = Skin(w); hair = None
        if w == 'baran': h = next(iter(prims('assets/models/face_baran.glb', 'HairWorn').values()))[0]; hair = cKDTree(h[(h[:, 1] < -60) & (np.abs(h[:, 2]) < 80)])
        n = 41; D = np.array([-3.0, DIVIDER[w][0], 74]); M = np.array([36.0, -140, 0]); X = D + (M - D) * np.linspace(0, 1, n)[:, None] + np.array([0, -1, 1.0]) * 14 * np.sin(np.linspace(0, np.pi, n))[:, None]
        for it in range(5000):
            X[1:-1] += .5 * ((X[:-2] + X[2:]) / 2 - X[1:-1]); a = X[-2] * [1, 1, -1]; X[-1] += .5 * ((X[-2] + a) / 2 - X[-1])
            X[0, 2] += .3 * (((Af[2] * .3 + Ar[2] * .3 + X[1, 2] * .4) - X[0, 2])); X = push(s, X, hair); X[-1, 2] = 0; X[0, :2] = D[:2]
        e, i = s.t.query(X, k=60); nn = unit(s.N[i].mean(1)); nn = np.stack([np.convolve(np.r_[nn[6:0:-1, j], nn[:, j], (nn[-2:-8:-1, j] * (-1 if j == 2 else 1))], np.ones(13) / 13, 'valid') for j in range(3)], 1); nn[-1, 2] = 0; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; L /= L[-1]; at = lambda Y: np.stack([np.interp(L0, L, Y[:, j]) for j in range(3)], 1); C, Nn = at(X), unit(at(nn)); Fr = frames(C, Nn)
        for it in range(40):                                                          # the band with its real width and thickness stays outside the skin
            q = C[:, None] + Fr[:, :, 1][:, None] * np.linspace(-7.5, 7.5, 7)[None, :, None] - Fr[:, :, 2][:, None] * .7; d = s.d(q.reshape(-1, 3)).reshape(9, 7).min(1); bad = d < .7
            if not bad.any(): break
            C[bad] += Fr[bad][:, :, 2] * .4
            C[-1, 2] = 0
        C = C + Fr[:, :, 2] * np.array([0, .6, 1, 1, 1, 1, 1, 1, 1])[:, None]; C[-1, 2] = 0; C[0, 2] += DIVIDER[w][1]
        q = C[:, None] + Fr[:, :, 1][:, None] * np.linspace(-7.5, 7.5, 7)[None, :, None] - Fr[:, :, 2][:, None] * .7; d = s.d(q.reshape(-1, 3)).reshape(9, 7); R = Ro.from_matrix(np.einsum('nij,nkj->nik', Fr, F0)).as_rotvec(degrees=True); OUT[w] = np.c_[C, R].round(1).tolist(); print('%-6s nearest %s farthest %s' % (w, d.min(1).round(1).tolist(), d.max(1).round(1).tolist()))
    r10 = lambda v: int(round(v * 10)); t = open(JS).read(); i, j = t.index('const LOOP = '), t.index('};\nfunction fitted'); T = {w: [[r10(v) for v in r[:3]] + [int(round(v)) for v in r[3:]] for r in R] for w, R in OUT.items()}
    t = re.sub(r'const NAPE = \{.*?\}', 'const NAPE = { ' + ', '.join('%s: %g' % q for q in nape(RIDERS).items()) + ' }', t); i, j = t.index('const LOOP = '), t.index('};\nfunction fitted')
    open(JS, 'w').write(t[:i] + 'const LOOP = ' + json.dumps([[r10(v) for v in c] for c in C0]) + ', JAW = {\n' + ''.join('  %s: %s,\n' % (w, json.dumps(R)) for w, R in T.items()) + t[j:]); print('written into', JS)


if __name__ == '__main__': main()
