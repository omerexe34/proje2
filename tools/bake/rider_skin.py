"""Skin of the finished riders: cloth that lies under other cloth goes where that cloth goes. The trousers end under the jersey; painted by themselves their edge leaves the hem as soon as
the hips bend and comes through it as black splinters. Only the shares of the bones change, and the edge of the trousers is put below the hem where it stood in front of it.

  python tools/bake/rider_skin.py original.glb --out assets/models/rider_deniz.glb --share .35,.75,.10,.05         (kaan, defne, deniz)
  python tools/bake/rider_skin.py original.glb --out assets/models/rider_baran.glb --share .8,1,.08,.05,.06,1       (wide shirt: all of the trousers above its hem goes below it)
  python tools/bake/rider_skin.py --gear original.glb --riders folder-with-the-riders --out assets/models/gear_body.glb
Always from the files as they came out of Blender: a second pass over its own result moves the edge again."""
import json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from folk_skin import soften, weld

KIND = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; WIDE = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)
st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


class File:
    def __init__(s, path):
        s.path = path; b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; s.js = json.loads(b[20:20 + n]); s.head = b[:28 + n]; s.bin = bytearray(b[28 + n:]); s.names = [s.js['nodes'][i]['name'] for i in s.js['skins'][0]['joints']]; s.mesh = {m['name']: m['primitives'][0] for m in s.js['meshes']}
    def at(s, i): a = s.js['accessors'][i]; v = s.js['bufferViews'][a['bufferView']]; assert 'byteStride' not in v; return a, v.get('byteOffset', 0) + a.get('byteOffset', 0), KIND[a['componentType']], WIDE[a['type']]
    def read(s, i): a, o, k, w = s.at(i); return np.frombuffer(s.bin, k, a['count'] * w, o).reshape(a['count'], w).copy()
    def write(s, i, x): a, o, k, w = s.at(i); b = np.ascontiguousarray(x, k).tobytes(); assert len(b) == a['count'] * w * np.dtype(k).itemsize; s.bin[o:o + len(b)] = b
    def load(s, name):
        p = s.mesh[name]; A = p['attributes']; J, V = s.read(A['JOINTS_0']), s.read(A['WEIGHTS_0']); W = np.zeros((len(J), len(s.names))); np.add.at(W, (np.arange(len(J))[:, None], J), V); return dict(P=s.read(A['POSITION']).astype(float), N=s.read(A['NORMAL']).astype(float), T=s.read(p['indices']).reshape(-1, 3).astype(int), W=W / np.maximum(W.sum(1, keepdims=True), 1e-9))
    def store(s, name, W):
        A = s.mesh[name]['attributes']; j = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, j, 1); w[w < .004] = 0; w /= w.sum(1, keepdims=True); s.write(A['JOINTS_0'], np.where(w > 0, j, 0)); s.write(A['WEIGHTS_0'], w)
    def save(s, path=None):
        path = path or s.path
        with open(path + '.tmp', 'wb') as f: f.write(s.head + bytes(s.bin))
        os.replace(path + '.tmp', path)


def cover(m, step=.006):
    """Points all over a cloth, close together: place, normal, shares of the bones, on the hem or not."""
    P, N, W, T = m['P'], m['N'], m['W'], m['T']; L = np.max([np.linalg.norm(P[T[:, a]] - P[T[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 0); n = np.clip(np.ceil(L / step), 1, 14).astype(int); X, Y, Z = [], [], []
    for k in np.unique(n):
        t = T[n == k]; g = np.array([(i / k, j / k, (k - i - j) / k) for i in range(k + 1) for j in range(k + 1 - i)]); X.append(np.einsum('gc,tcx->tgx', g, P[t]).reshape(-1, 3)); Y.append(np.einsum('gc,tcx->tgx', g, N[t]).reshape(-1, 3)); Z.append(np.einsum('gc,tcx->tgx', g, W[t]).reshape(-1, W.shape[1]))
    Y = np.concatenate(Y); return np.concatenate(X), Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-9), np.concatenate(Z)


def hem(over, P, parts=36):
    """Height of the lower edge of a jersey in the direction in which each point of P lies."""
    top = P[:, 1].max(); q = over[(np.abs(over[:, 2]) < .3) & (over[:, 1] < top + .05)]; o = np.array([np.median(P[P[:, 1] > top - .1, 0]), 0]); at = lambda v: (np.round(np.arctan2(v[:, 2] - o[1], v[:, 0] - o[0]) / (2 * np.pi) * parts).astype(int) + parts) % parts; y = np.full(parts, np.inf); np.minimum.at(y, at(q), q[:, 1]); y = np.where(np.isfinite(y), y, y[np.isfinite(y)].mean()); y = np.maximum.reduce([np.roll(y, k) for k in (-1, 0, 1)]); return y[at(P)]


def follow(under, over, near=.05, fade=.05, low=.007, edge=.05, most=.06, whole=False):
    """Cloth `under` where `over` lies on it: shares of the bones like those of `over`, from its hem on flowing back to its own over `fade` metres, and its upper edge (as far as `edge`; whole: all that is above the hem) nowhere less than `low` below it. → shares, places, below the hem or not"""
    from scipy.spatial import cKDTree
    X, Y, Z = cover(over); P = under['P']; d, i = cKDTree(X).query(P, k=6); g = 1 / (d + 1e-3) ** 2; g /= g.sum(1, keepdims=True); R = np.einsum('nk,nkb->nb', g, Z[i]); n = Y[i[:, 0]]; v = P - X[i[:, 0]]; h = np.einsum('nx,nx->n', v, n); side = np.sqrt(np.maximum(d[:, 0] ** 2 - h ** 2, 0))
    w = weld(P); t = w[under['T']]; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); e, c = np.unique(e, axis=0, return_counts=True); rim = np.isin(w, e[c == 1]) & (P[:, 1] > P[:, 1].max() - .16); top = cKDTree(P[rim]).query(P)[0]
    lift = st(.0, .012, P[:, 1] - hem(over['P'], P)) if whole else np.zeros(len(P))
    in_ = (d[:, 0] < near) & (side < .009) & ((h < .004) | (top < edge * .6) | (lift > .5))
    if not in_.any(): return under['W'], P, in_
    far = cKDTree(P[in_]).query(P)[0]; q = np.where(in_, 1, 1 - st(.0, fade, far))[:, None]
    r = np.maximum(1 - st(.008, edge, top), lift); push = np.where((d[:, 0] < near) & (side < .012), np.clip(h + low, 0, most), 0) * r; on = push > 0; push = push[:, None] * n
    if on.any(): z = np.nonzero(~on & (r > 0))[0]; a, k = cKDTree(P[on]).query(P[z]); push[z] = push[on][k] * (1 - st(.0, .03, a))[:, None]
    P = P - push; T = cKDTree(X)
    for _ in range(4 if whole else 0):                                    # hidden cloth lies below all that is above it near by, so no fold of the jersey reaches down to it
        z = np.nonzero(lift > 0)[0]; d, i = T.query(P[z], k=48); v = P[z][:, None] - X[i]; n = Y[i]; h = np.einsum('nkx,nkx->nk', v, n); a = np.sqrt(np.maximum(d * d - h * h, 0)); g = np.where((a < .014) & (d < most + .02) & (np.einsum('nkx,nx->nk', n, n[:, 0]) > .2), h + low * 1.7 * (1 - a / .02), -1); k = g.argmax(1); b = np.arange(len(z)); P[z] -= (np.clip(g[b, k], 0, .03) * lift[z] * .8)[:, None] * n[b, k]
    return under['W'] * (1 - q) + R * q, P, in_


def calm(m, names, joint, front, back):
    """The hem of a jersey does not go all the way with the thigh: in front and at the side it would be rolled into the fold of the hip. front, back: largest share of the thigh there."""
    W = m['W'].copy(); h = names.index('hips')
    for s in 'LR': k = names.index('thigh' + s); c = front + (back - front) * st(.01, -.11, m['P'][:, 0] - joint['thigh' + s][0]); n = np.minimum(W[:, k], c * (1 - np.exp(-W[:, k] / c)) / (1 - np.exp(-1 / c))); W[:, h] += W[:, k] - n; W[:, k] = n
    return W


def ribs(m, names, joint, most=.0, near=(.055, .12), flank=(.45, .80), low=(-.03, -.10)):
    """In the drawing the arms hang beside the ribs, so the flanks were given to them and flew out like wings with every raised elbow. Below the shoulder an upper arm keeps only what lies along its
    axis; the rest goes back to the back bones in the shares they have there. most: what the flank may keep. The clothing of a vest is treated alike, so that it stays on the vest."""
    W = m['W'].copy(); back = [names.index(n) for n in ('spine1', 'spine2', 'chest') if n in names]; y = m['P'][:, 1]; J = np.array([joint[n] for n in ('spine1', 'spine2', 'chest') if n in names]); span = np.abs(y[:, None] - (J[:, 1] + np.append(J[1:, 1], J[-1, 1] + .16)) / 2); base = np.exp(-(span / .07) ** 2) + 1e-6; base /= base.sum(1, keepdims=True)
    for s in 'LR':
        k = names.index('upperArm' + s); o = joint['upperArm' + s]; ax = joint['foreArm' + s] - o; ax = ax / np.linalg.norm(ax); v = m['P'] - o; r = np.linalg.norm(v, axis=1); c = v @ ax / np.maximum(r, 1e-6)
        let = np.maximum(np.maximum(st(*flank, c), 1 - st(*near, r)), 1 - st(low[0], low[1], v[:, 1])); inner = st(.02, -.03, np.sign(o[2]) * v[:, 2]); let = np.maximum(let, 1 - inner); n = W[:, k] * (most + (1 - most) * let); d = W[:, k] - n; own = W[:, back]; t = own.sum(1, keepdims=True); own = np.where(t > .15, own / np.maximum(t, 1e-9), base); W[:, back] += d[:, None] * own; W[:, k] = n
    return W


def even(m, W, names, hard=.05, rounds=6):
    """Single points and rows whose shares jump against all their neighbours (the middle of the back) take those of the neighbours."""
    w = weld(m['P']); n = int(w.max()) + 1; Q = np.zeros((n, W.shape[1])); Q[w] = W; t = w[m['T']]; e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); e = e[e[:, 0] != e[:, 1]]; free = np.isin(np.arange(n), w); body = [names.index(q) for q in ('spine1', 'spine2', 'chest', 'hips') if q in names]
    for _ in range(rounds):
        S = np.zeros_like(Q); c = np.zeros(n)
        for a, b in ((0, 1), (1, 0)): np.add.at(S, e[:, a], Q[e[:, b]]); np.add.at(c, e[:, a], 1)
        S /= np.maximum(c, 1)[:, None]; g = st(hard, hard * 3, np.abs(Q - S).max(1)) * (Q[:, body].sum(1) > .9) * (c > 3) * free; Q += (S - Q) * g[:, None] * .7
    return Q[w]


def braid(m, names):
    """A braid is a piece of its own and turns at its first joint as a whole: with its beginning held by the head it was wrung to a thread there, now that end lies hidden in the helmet."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    tail = [i for i, n in enumerate(names) if n.startswith('tail')]; W = m['W'].copy()
    if not tail: return W
    w = weld(m['P']); t = w[m['T']]; n = int(w.max()) + 1; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]]]); lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1][w]; s = W[:, tail].sum(1)
    for k in np.unique(lab[s > .9]): q = lab == k; W[q, tail[0]] += 1 - s[q]; W[np.ix_(q, [i for i in range(len(names)) if i not in tail])] = 0
    return W


def gear(path, riders, out=None, only=('chest',)):
    """The same for the vests of the kit: gear_body.glb holds each of them once per rider, bones by name in scenes[0].extras."""
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; js = json.loads(b[20:20 + n]); f = File.__new__(File); f.js = js; f.head = b[:28 + n]; f.bin = bytearray(b[28 + n:]); names = (js.get('extras') or js['scenes'][0]['extras'])['bones']; joints = {}
    for r, p in riders.items(): g = File(p); ib = g.read(g.js['skins'][0]['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1); joints[r] = {q: np.linalg.inv(ib[i])[:3, 3] for i, q in enumerate(g.names)}
    for nd in js['nodes']:
        item, _, r = nd['name'].partition('__')
        if r not in joints or not item.startswith(only): continue
        for p in js['meshes'][nd['mesh']]['primitives']:
            A = p['attributes']; J, V = f.read(A['JOINTS_0']), f.read(A['WEIGHTS_0']).astype(float) / 255; W = np.zeros((len(J), len(names))); np.add.at(W, (np.arange(len(J))[:, None], J), V); W /= np.maximum(W.sum(1, keepdims=True), 1e-9); m = dict(P=f.read(A['POSITION']).astype(float), T=f.read(p['indices']).reshape(-1, 3).astype(int), W=W); Q = even(m, ribs(m, names, joints[r]), names); j = np.argsort(-Q, 1)[:, :4]; w = np.take_along_axis(Q, j, 1); w /= w.sum(1, keepdims=True); q = np.round(w * 255).astype(int); q[:, 0] += 255 - q.sum(1); f.write(A['JOINTS_0'], np.where(q > 0, j, 0)); f.write(A['WEIGHTS_0'], q)
            print(f"{nd['name']}: {int((np.abs(Q - W).max(1) > .02).sum())} of {len(W)} points, most {np.abs(Q - W).max():.2f}")
    f.path = path; f.save(out)


def run(path, out=None, front=.35, back=.75, fade=.05, edge=.05, most=.06, whole=0):
    f = File(path); J, B = f.load('Jersey'), f.load('Pants'); w0 = J['W'].copy(); ib = f.read(f.js['skins'][0]['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1); joint = {n: np.linalg.inv(ib[i])[:3, 3] for i, n in enumerate(f.names)}; J['W'] = even(J, ribs(J, f.names, joint, most=.12), f.names); J['W'] = calm(J, f.names, joint, front, back); W, P, in_ = follow(B, J, fade=fade, edge=edge, most=most, whole=whole); n = int((np.abs(W - B['W']).max(1) > .02).sum()); f.store('Pants', W); f.write(f.mesh['Pants']['attributes']['POSITION'], P); f.store('Jersey', J['W']); H = f.load('Body') if any(n.startswith('tail') for n in f.names) else None; H and f.store('Body', braid(H, f.names)); f.save(out); print(f"{os.path.basename(path)}: jersey {int((np.abs(J['W'] - w0).max(1) > .02).sum())} of {len(w0)} points, trousers {n} of {len(W)} (under the hem {int(in_.sum())}, moved up to {np.linalg.norm(P - B['P'], axis=1).max() * 1000:.0f} mm)")


if __name__ == '__main__':
    o = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    v = [float(q) for q in sys.argv[sys.argv.index('--share') + 1].split(',')] if '--share' in sys.argv else []
    if '--gear' in sys.argv: k = os.path.dirname(sys.argv[sys.argv.index('--gear') + 1]); gear(sys.argv[sys.argv.index('--gear') + 1], {r: os.path.join(sys.argv[sys.argv.index('--riders') + 1] if '--riders' in sys.argv else k, f'rider_{r}.glb') for r in ('kaan', 'defne', 'baran', 'deniz')}, o)
    else:
        for p in [x for x in sys.argv[1:] if x.endswith('.glb') and x != o]: run(p, o, *v)
