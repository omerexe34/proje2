#!/usr/bin/env python
"""Last touch on the finished riders: a round neck opening. Works on assets/models/rider_<name>.glb itself, needs no cache and takes a second.

    $PY tools/blender/rider_a_round.py [kaan defne baran deniz]

The collar of the shirt and the undershirt (or scarf) inside it are rings of 24 to 44 straight pieces: near by one sees the corners. Every piece along the ring gets a point in the
middle that lies on the curve given by the normals at its ends (as in PN triangles), so the ring has twice as many corners, each half as sharp. Little dents that the wrapping
round the neck left in the rings are taken out first. Collar and undershirt also get the head as first bone with weight 0: bodygear.js presses the clothes flat under
shoulder straps, but leaves alone whatever has the head first: a collar stands above the strap and is not dented by it. A file that is done already stays as it is.
"""
import json, os, struct, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); TY = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


class File:
    """A GLB whose lists of numbers can be exchanged; everything else keeps its bytes."""
    def __init__(self, path):
        b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; self.j = json.loads(b[20:20 + n]); B = b[28 + n:]; self.bin = [B[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']] for v in self.j['bufferViews']]

    def get(self, i):
        a = self.j['accessors'][i]; t = TY[a['componentType']]; k = NC[a['type']]; assert not self.j['bufferViews'][a['bufferView']].get('byteStride'); o = np.frombuffer(self.bin[a['bufferView']], t, a['count'] * k, a.get('byteOffset', 0)).copy(); return o.reshape(-1, k) if k > 1 else o

    def put(self, i, x):
        a = self.j['accessors'][i]; v = a['bufferView']; assert sum(q.get('bufferView') == v for q in self.j['accessors']) == 1, 'a shared list'; t = TY[a['componentType']]; x = np.asarray(x, t); self.bin[v] = x.tobytes(); a['count'] = len(x); a.pop('byteOffset', None)
        if 'min' in a: q = x.reshape(len(x), -1); a['min'], a['max'] = q.min(0).tolist(), q.max(0).tolist()

    def save(self, path):
        o, out = 0, []
        for v, b in zip(self.j['bufferViews'], self.bin): v['byteOffset'] = o; v['byteLength'] = len(b); p = b + b'\0' * (-len(b) % 4); out.append(p); o += len(p)
        self.j['buffers'][0]['byteLength'] = o; h = json.dumps(self.j, separators=(',', ':'), ensure_ascii=False).encode(); h += b' ' * (-len(h) % 4); B = b''.join(out); open(path, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(h) + len(B)) + struct.pack('<I4s', len(h), b'JSON') + h + struct.pack('<I4s', len(B), b'BIN\0') + B); return 28 + len(h) + len(B)


def joints(j):
    par = {c: i for i, n in enumerate(j['nodes']) for c in n.get('children', [])}; names = [j['nodes'][k]['name'] for k in j['skins'][0]['joints']]; P = {}
    for k, n in zip(j['skins'][0]['joints'], names):
        p = np.zeros(3)
        while k is not None: p = p + np.array(j['nodes'][k].get('translation', [0, 0, 0])); k = par.get(k)
        P[n] = p
    return names, P


def weld(P):
    """Points in the same place are one point (the picture on the cloth has seams)."""
    return np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1)


def pieces(T, n):
    up = np.arange(n)
    def root(a):
        while up[a] != a: up[a] = up[up[a]]; a = up[a]
        return a
    for a, b, c in T: up[root(a)] = root(b); up[root(b)] = root(c)
    return np.array([root(i) for i in range(n)])


def collar(name, P, T, w, neck, head, marked):
    """Which points belong to the neck opening."""
    if name == 'Body' and marked.any(): return marked
    n = w.max() + 1; Q = np.zeros((n, 3)); Q[w] = P; r = np.hypot(Q[:, 0] - neck[0], Q[:, 2]); s = (head[1] - neck[1]) / .107
    if name == 'Body':                                   # undershirt or scarf: a piece of its own that goes round the neck
        k = pieces(w[T], n); ok = np.zeros(n, bool)
        for g in np.unique(k):
            m = k == g; q = Q[m]
            if m.sum() > 60 and np.ptp(q[:, 2]) > .10 * s and np.ptp(q[:, 2]) < .20 * s and q[:, 1].min() > neck[1] - .06 * s and abs(q[:, 2].mean()) < .01: ok |= m
        return ok[w]
    # shirt: from the edge of the opening down to the seam under the band. The edge is where the cloth turns inwards; from there on the band is a finger's breadth high
    a = np.arctan2(Q[:, 2], Q[:, 0] - neck[0]); near = (r < .105 * s) & (Q[:, 1] > neck[1] - .035 * s); B = 48; k = ((a / (2 * np.pi) + 1) * B).astype(int) % B; top = np.full(B, -9.); np.maximum.at(top, k[near], Q[near, 1])
    t = np.maximum.reduce([np.roll(top, d) for d in (-1, 0, 1)]); return (near & (Q[:, 1] > t[k] - .0215 * s) & (r < .092 * s))[w]


def rings(Q, E, on, c, ax):
    """The edges that run along the rings. In the mesh every square has a diagonal too: at both ends of an edge of a ring it is the shortest one that leads round the neck on its side."""
    d = Q[E[:, 1]] - Q[E[:, 0]]; m = (Q[E[:, 0]] + Q[E[:, 1]]) / 2 - c; ro = np.cross(np.broadcast_to(ax, m.shape), m); ro /= np.linalg.norm(ro, axis=1, keepdims=True) + 1e-9; l = np.linalg.norm(d, axis=1); t = (d * ro).sum(1); ok = on[E].all(1) & (np.abs(t) > .75 * l) & (l > 1e-5); best = {}
    for i in np.nonzero(ok)[0]:
        for v, g in ((E[i, 0], t[i] > 0), (E[i, 1], t[i] < 0)):
            if (v, g) not in best or l[i] < l[best[(v, g)]]: best[(v, g)] = i
    n = np.zeros(len(E), int); np.add.at(n, list(best.values()), 1); return E[n == 2]


def loops(k):
    """The undershirt comes ring after ring, 24 points each (25 where the picture has its seam: the first one twice)."""
    n = 24 if len(k) % 24 == 0 else 25; assert len(k) % n == 0; o = []
    for r in k.reshape(-1, n): u = list(dict.fromkeys(r.tolist())); assert len(u) == 24; o += [tuple(sorted((a, b))) for a, b in zip(u, u[1:] + u[:1])]
    return np.unique(np.array(o), axis=0)


def smooth(Q, E, on, times):
    """Rounds the way along the rings: every point goes a little to the middle of its two neighbours on the ring and back out again (Taubin), so nothing shrinks."""
    n = len(Q); nb = [[] for _ in range(n)]
    for a, b in E: nb[a].append(b); nb[b].append(a)
    two = np.array([on[i] and len(nb[i]) == 2 for i in range(n)]); I = np.nonzero(two)[0]; A = np.array([nb[i] for i in I]) if len(I) else np.zeros((0, 2), int); P = Q.copy()
    for _ in range(times):
        for f in (.50, -.52): d = P[A].mean(1) - P[I]; P[I] += f * d
    d = P - Q; l = np.linalg.norm(d, axis=1); return Q + d * np.minimum(1, .002 / np.maximum(l, 1e-9))[:, None]


def refine(f, m, names, J):
    """One mesh: marks, smooths and divides its neck opening. → number of points before and after, or None"""
    p = m['primitives'][0]; at = p['attributes']; A = {k: f.get(v) for k, v in at.items()}; T = f.get(p['indices']).reshape(-1, 3).astype(int); P, N = A['POSITION'].astype(float), A['NORMAL'].astype(float); n0 = len(P); neck, head = J['neck'], J['head']; H = names.index('head'); w = weld(P)
    JO, WE = A['JOINTS_0'], A['WEIGHTS_0']; on = collar(m['name'], P, T, w, neck, head, (JO[:, 0] == H) & (WE[:, 0] == 0))
    if not on.any(): return None
    # marks
    new = on & ~((JO[:, 0] == H) & (WE[:, 0] == 0)); w3 = WE[new, :3]; JO[new] = np.column_stack([np.full(new.sum(), H), JO[new, :3]]); WE[new] = np.column_stack([np.zeros(new.sum()), w3 / w3.sum(1, keepdims=True)])
    # edges along the ring, longer than 5 mm
    ax = (head - neck) / np.linalg.norm(head - neck); e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); n = w.max() + 1; Q = np.zeros((n, 3)); Q[w] = P; NN = np.zeros((n, 3)); np.add.at(NN, w, N); ow = np.zeros(n, bool); ow[w[on]] = True
    W = np.unique(np.sort(w[e], 1), axis=0); W = W[W[:, 0] != W[:, 1]]; W = loops(w[np.nonzero(on)[0]]) if m['name'] == 'Body' else rings(Q, W, ow, neck, ax); wide = ow & (np.hypot(Q[:, 0] - neck[0], Q[:, 2]) > .035); Q = smooth(Q, W, wide, 3); P2 = Q[w]; moved = np.linalg.norm(P2 - P, axis=1).max(); P = P2; key = set(map(tuple, W[np.linalg.norm(Q[W[:, 0]] - Q[W[:, 1]], axis=1) > .005].tolist())); cut = np.array([tuple(sorted((w[a], w[b]))) in key for a, b in e])
    if not cut.any(): return None
    add = {k: [] for k in A}; made = {}; C = {}; nxt = len(P)
    # the middle of every edge, the same for all copies of it
    for a, b in e[cut]:
        k = tuple(sorted((w[a], w[b]))); na, nb = N[a], N[b]
        if k not in made:
            na, nb = (na if np.dot(na, NN[w[a]]) < .8 * np.linalg.norm(NN[w[a]]) else NN[w[a]] / np.linalg.norm(NN[w[a]])), (nb if np.dot(nb, NN[w[b]]) < .8 * np.linalg.norm(NN[w[b]]) else NN[w[b]] / np.linalg.norm(NN[w[b]])); v = P[b] - P[a]; made[k] = (P[a] + P[b]) / 2 - (np.dot(v, na) * na - np.dot(v, nb) * nb) / 8
        C[(a, b)] = C[(b, a)] = nxt; nxt += 1; nn = N[a] + N[b]
        for q in A:
            x = A[q]
            if q == 'POSITION': add[q].append(made[k])
            elif q == 'NORMAL': add[q].append(nn / np.linalg.norm(nn))
            elif q in ('JOINTS_0', 'WEIGHTS_0'): continue
            else: add[q].append((x[a].astype(float) + x[b]) / 2)
        s = {}                                                # weights: of both ends together, the four strongest (and the head stays in front)
        for i in (a, b):
            for u, g in zip(JO[i][1:], WE[i][1:]): s[int(u)] = s.get(int(u), 0) + float(g) / 2
        o = sorted(s.items(), key=lambda t: -t[1])[:3]; o += [(o[0][0], 0.)] * (3 - len(o)); t = sum(g for _, g in o); add['JOINTS_0'].append([H] + [u for u, _ in o]); add['WEIGHTS_0'].append([0.] + [g / t for _, g in o])
    out = []
    for t in T:
        a, b, c = t; x, y, z = C.get((a, b)), C.get((b, c)), C.get((c, a)); k = sum(q is not None for q in (x, y, z))
        if k == 0: out.append((a, b, c)); continue
        while k == 1 and x is None or k == 2 and z is not None: a, b, c = b, c, a; x, y, z = y, z, x
        if k == 1: out += [(a, x, c), (x, b, c)]
        elif k == 2: out += [(x, b, y), (a, x, y), (a, y, c)] if np.linalg.norm(np.subtract(add['POSITION'][y - len(P)], P[a])) < np.linalg.norm(np.subtract(add['POSITION'][x - len(P)], P[c])) else [(x, b, y), (a, x, c), (x, y, c)]
        else: out += [(a, x, z), (x, b, y), (z, y, c), (x, y, z)]
    for q, i in at.items():
        x = P if q == 'POSITION' else A[q]; f.put(i, np.vstack([x, np.array(add[q])]) if q not in ('COLOR_0',) else np.vstack([x, np.round(np.array(add[q]))]))
    assert nxt < 65536; f.put(p['indices'], np.array(out).reshape(-1)); return n0, nxt, len(T), len(out), int(on.sum()), round(moved * 1000, 1)


if __name__ == '__main__':
    for who in sys.argv[1:] or ['kaan', 'defne', 'baran', 'deniz']:
        path = os.path.join(ROOT, 'assets', 'models', f'rider_{who}.glb'); f = File(path); names, J = joints(f.j)
        if f.j['scenes'][0].get('extras', {}).get('round'): print(who, 'is round already'); continue
        for m in f.j['meshes']:
            if m['name'] in ('Jersey', 'Body'): print(who, m['name'], 'points before / after, triangles before / after, points of the opening, moved mm:', refine(f, m, names, J))
        f.j['scenes'][0].setdefault('extras', {})['round'] = 1; print(who, f.save(os.environ.get('OUT', path)), 'bytes')
