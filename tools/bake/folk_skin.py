"""Skin of the folk: how the cloth is shared between the bones where an arm or a leg leaves the body. Painted on a cutting pattern the share jumps from one point to
the next at the armpit and between the thighs, and a raised arm pulls single threads out of the cloth. soften() lets it flow over a hand's breadth. folk_kit.finish() uses it;

  python tools/bake/folk_skin.py assets/models/folk_teyze.glb …        does the same to finished files (colours, normals and points stay as they are)"""
import ctypes, json, os, struct, sys
import numpy as np

BODY = ('hips', 'belly', 'spine1', 'spine2', 'spine', 'chest', 'clavL', 'clavR'); LIMBS = [tuple(q + s for q in l) for s in 'LR' for l in (('upperArm', 'foreArm', 'shol', 'arm', 'turn'), ('thigh', 'shin', 'flap'))]


def weld(P, tol=2e-4):
    _, w = np.unique(np.round(np.asarray(P, float) / tol).astype(np.int64), axis=0, return_inverse=True); return w.ravel()


def soften(P, T, W, names, reach=.12, steep=8.0, rounds=70):
    """P: points in metres, T: triangles, W: weights, one column per bone → new weights. Only cloth, only around places where the share of a limb changes faster than `steep` per metre."""
    from scipy.sparse import coo_matrix, diags; from scipy.sparse.csgraph import dijkstra
    ix = {n: i for i, n in enumerate(names)}; w = weld(P); m = w.max() + 1; c = np.bincount(w, minlength=m); A = np.stack([np.bincount(w, W[:, k], m) / c for k in range(W.shape[1])], 1); X = np.stack([np.bincount(w, P[:, k], m) / c for k in range(3)], 1)
    own = [ix[n] for n in BODY if n in ix] + [ix[n] for l in LIMBS for n in l if n in ix]; cloth = A[:, own].sum(1) > .985; t = w[T]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); e = np.unique(np.sort(e, 1), axis=0); e = e[(e[:, 0] != e[:, 1]) & cloth[e].all(1)]; L = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1) + 1e-6
    hot = np.zeros(m, bool)
    for l in LIMBS:
        k = [ix[n] for n in l if n in ix]
        if l[0][:-1] == 'upperArm' and l[2] in ix: continue                                # these shoulders have bones of their own and are painted softly
        if k: a = A[:, k].sum(1); d = np.abs(a[e[:, 0]] - a[e[:, 1]]); h = (d > .12) & (d / np.maximum(L, .006) > steep); hot[e[h].ravel()] = True
    if not hot.any(): return W
    q = coo_matrix((np.r_[L, L], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (m, m)).tocsr(); far = dijkstra(q, indices=np.nonzero(hot)[0], limit=reach, min_only=True); f = np.where(np.isfinite(far), np.clip((reach - far) / (reach * .75), 0, 1), 0); f = f * f * (3 - 2 * f)
    g = coo_matrix((np.r_[1 / L, 1 / L], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (m, m)).tocsr(); s = np.asarray(g.sum(1)).ravel(); M = diags(1 / np.maximum(s, 1e-9)) @ g; f = np.where(s > 0, f, 0)[:, None] * .6; B = A.copy()
    for _ in range(rounds): B = B + f * (M @ B - B)
    B = np.maximum(B, 0); B /= np.maximum(B.sum(1, keepdims=True), 1e-9); return np.where((f > 0)[w], B[w], W)


def follow(P, T, W, names, deep):
    """What lies under other cloth goes where that cloth goes: trousers under the hem of a cardigan, the neck under a collar. deep: 0..1, how far a point lies below (written by the baker)."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree
    ix = {n: i for i, n in enumerate(names)}; w = weld(P); m = w.max() + 1; t = w[T]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]]]); _, c = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (m, m)), False); c = c[w]; has = lambda *b: np.isin(c, np.unique(c[W[:, [ix[n] for n in b if n in ix]].sum(1) > .5]))
    foot, skin, scarf = has('footL', 'footR'), has('jaw'), has('cap'); body = W[:, [ix[n] for n in BODY if n in ix] + [ix[n] for l in LIMBS for n in l if n in ix]].sum(1) > .97; cloth = body & ~foot & ~skin & ~scarf; W = W.copy(); st = lambda a, b, x: (lambda q: q * q * (3 - 2 * q))(np.clip((x - a) / (b - a), 0, 1))
    def take(z, top, near, far, k=1.0):
        d, i = cKDTree(P[top]).query(P[z], k=5); g = 1 / (d + 2e-3) ** 2; g /= g.sum(1, keepdims=True); N = np.einsum('nk,nkb->nb', g, W[top][i]); q = (k * st(far, near, d[:, 0]))[:, None]; W[z] = W[z] * (1 - q) + N * q
    for lo, hi in ((.10, .28), (.28, .5), (.5, .95)):                                      # first the shirt (12 mm deep), then the trousers (24 mm, the aunt's 50)
        z = np.nonzero(cloth & (deep > .02) & (deep <= hi) & (deep > (0 if lo == .10 else lo)))[0]; top = np.nonzero(cloth & (deep <= .001))[0]
        if len(z) and len(top): take(z, top, .045, .075, st(.0, .6 * hi, deep[z]))
    z = np.nonzero(skin & (W[:, ix['head']] < .35) & (W[:, ix['jaw']] < .01))[0]; top = np.nonzero(cloth)[0]
    if len(z) and len(top): take(z, top, .014, .040)
    return W


# ---------------------------------------------------------------------------------------------------- finished files
class File:
    """A folk_*.glb: reads the packed lists and puts new ones in their place."""
    KIND = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5126: np.float32}
    def __init__(s, path):
        import bpy; s.path = path; b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; s.js = json.loads(b[20:20 + n]); s.bin = b[28 + n:]; s.l = ctypes.CDLL(os.path.join(bpy.__file__.split('site-packages')[0], 'site-packages', 'bpy', 'lib', 'libmeshoptimizer.so')); s.new = {}
        for f in ('meshopt_encodeVertexBufferBound', 'meshopt_encodeVertexBuffer'): getattr(s.l, f).restype = ctypes.c_size_t
        s.l.meshopt_encodeVertexVersion(0)
    def raw(s, v): v = s.js['bufferViews'][v]; x = v.get('extensions', {}).get('EXT_meshopt_compression', v); return s.bin[x.get('byteOffset', 0):x.get('byteOffset', 0) + x['byteLength']], v.get('extensions', {}).get('EXT_meshopt_compression')
    def read(s, i):
        a = s.js['accessors'][i]; b, x = s.raw(a['bufferView']); k = s.KIND[a['componentType']]; z = ctypes.c_size_t; w = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)[a['type']]
        if not x: return np.frombuffer(b, k).reshape(a['count'], w).copy()
        o = np.zeros(x['count'] * x['byteStride'], np.uint8); r = (s.l.meshopt_decodeVertexBuffer if x['mode'] == 'ATTRIBUTES' else s.l.meshopt_decodeIndexBuffer)(o.ctypes.data_as(ctypes.c_void_p), z(x['count']), z(x['byteStride']), b, z(len(b))); assert r == 0, r
        return o.view(k).reshape(x['count'], -1).copy()
    def put(s, i, a):
        a = np.ascontiguousarray(a); z = ctypes.c_size_t; n, k = len(a), a.nbytes // len(a); c = s.l.meshopt_encodeVertexBufferBound(z(n), z(k)); b = ctypes.create_string_buffer(c); m = s.l.meshopt_encodeVertexBuffer(b, z(c), a.ctypes.data_as(ctypes.c_void_p), z(n), z(k)); s.new[s.js['accessors'][i]['bufferView']] = b.raw[:m]
    def save(s, path=None):
        B = bytearray()
        for i, v in enumerate(s.js['bufferViews']):
            b, x = s.raw(i); b = s.new.get(i, b)
            while len(B) % 4: B.append(0)
            (x if x else v).update(byteOffset=len(B), byteLength=len(b)); B.extend(b)
        while len(B) % 4: B.append(0)
        s.js['buffers'][0]['byteLength'] = len(B); t = json.dumps(s.js, separators=(',', ':')).encode(); t += b' ' * (-len(t) % 4); path = path or s.path
        with open(path + '.tmp', 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(t) + len(B)) + struct.pack('<I4s', len(t), b'JSON') + t + struct.pack('<I4s', len(B), b'BIN\0') + bytes(B))
        os.replace(path + '.tmp', path); return os.path.getsize(path)


def pack(W):
    """Four bones per point, whole numbers that add up to 255."""
    j = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, j, 1); w[w < .012] = 0; w /= w.sum(1, keepdims=True); w8 = np.floor(w * 255 + .5).astype(int); w8[:, 0] += 255 - w8.sum(1); return np.where(w8 > 0, j, 0).astype(np.uint8), w8.astype(np.uint8)


def run(path, out=None):
    f = File(path); js = f.js; at = js['meshes'][0]['primitives'][0]; a = at['attributes']; sk = js['skins'][0]; names = [js['nodes'][i]['name'] for i in sk['joints']]; ib = f.read(sk['inverseBindMatrices']).reshape(-1, 4, 4); s = ib[0][0, 0]; q = f.read(a['POSITION'])[:, :3] / 32767; T = f.read(at['indices']).reshape(-1, 3).astype(int); J, W8 = f.read(a['JOINTS_0']), f.read(a['WEIGHTS_0'])
    W = np.zeros((len(q), len(names))); np.add.at(W, (np.arange(len(q))[:, None], J), W8 / 255.0); P = q * s; deep = f.read(a['_ROUGH'])[:, 1] / 255; N = follow(P, T, soften(P, T, W, names), names, deep); n = int((np.abs(N - W).max(1) > .02).sum()); j, w = pack(N); f.put(a['JOINTS_0'], j); f.put(a['WEIGHTS_0'], w); z = f.save(out); print(f'{os.path.basename(path)}: {n} of {len(q)} points changed, {z // 1024} KB')


if __name__ == '__main__':
    o = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    for p in [x for x in sys.argv[1:] if x.endswith('.glb') and x != o]: run(p, o)
