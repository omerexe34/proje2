"""The stage under the balloon, from meshes that are baked already: the stage keeps its deck, ribs, ropes and lamps, and the cloth with the red chevrons becomes a balloon of its own ("balloon_s") with
the basket, the crew and the burner of balloon_c under it. So every stage of a trail can hang under another balloon, each with a basket, and no picture is baked or stored twice.

    python tools/bake/kit_kapadokya_stage_split.py assets/models/kit_kapadokya_things.glb          # once after balloon_stage_10 or balloon_c was baked; then node tools/kits.mjs"""
import json, os, struct, sys
import numpy as np
from graft import read
from kit_kapadokya_things_balloon import Shape, shape

KIND = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; WIDE = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)


def pull(J, B, i):
    a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = KIND[a['componentType']]; k = WIDE[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); st = v.get('byteStride', 0) or np.dtype(t).itemsize * k
    return np.lib.stride_tricks.as_strided(np.frombuffer(B, np.uint8, offset=o, count=st * (a['count'] - 1) + np.dtype(t).itemsize * k), (a['count'], np.dtype(t).itemsize * k), (st, 1)).copy().view(t).reshape(a['count'], k)


def bodies(P, T):
    """Number of the connected piece for every triangle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, w = np.unique(np.round(P * 400).astype(np.int64), axis=0, return_inverse=True); w = w.ravel(); t = w[T]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]]]); n = w.max() + 1; return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1][t[:, 0]]


def main(path):
    J, B = read(path); B = bytearray(B); node = {J['nodes'][i]['name']: i for i in J['scenes'][0]['nodes']}
    def mesh(n): q = J['nodes'][node[n]]; p = J['meshes'][q['mesh']]['primitives'][0]; at = {k: pull(J, B, a) for k, a in p['attributes'].items()}; P = at.pop('POSITION') / 32767 * q['scale'][0] + q['translation']; return P, at, pull(J, B, p['indices']).reshape(-1, 3).astype(int), p['material'], q
    def add(a, target, ctype, kind, stride=None, **kw):
        while len(B) % 4: B.append(0)
        v = dict(buffer=0, byteOffset=len(B), byteLength=a.nbytes, target=target); v.update(byteStride=stride) if stride else None; B.extend(a.tobytes()); J['bufferViews'].append(v); J['accessors'].append(dict(bufferView=len(J['bufferViews']) - 1, componentType=ctype, count=len(a), type=kind, **kw)); return len(J['accessors']) - 1
    def store(q, parts, like=None):
        """parts: (points, attributes, triangles, material) → mesh of the node q. like: a node with the same frame, whose points can be used where `attributes` are numbers of accessors"""
        A = np.concatenate([p[0][np.unique(p[2])] for p in parts]); lo, hi = A.min(0), A.max(0); c, r = ((lo + hi) / 2, float((hi - lo).max()) / 2) if like is None else (np.array(like['translation']), like['scale'][0]); L = []
        for P, at, T, m in parts:
            if isinstance(at, dict) and all(isinstance(a, int) for a in at.values()): L.append(dict(attributes=dict(at), indices=add(T.astype(np.uint16).reshape(-1), 34963, 5123, 'SCALAR'), material=m)); continue
            u, T = np.unique(T, return_inverse=True); T = T.reshape(-1, 3); X = np.round((P[u] - c) / r * 32767).astype(np.int16); X4 = np.column_stack([X, np.zeros(len(X), np.int16)]); o = dict(POSITION=add(X4, 34962, 5122, 'VEC3', 8, normalized=True, min=X.min(0).tolist(), max=X.max(0).tolist()))
            for k, a in at.items(): v = a[u]; o[k] = add(v, 34962, {np.dtype(np.uint16): 5123, np.dtype(np.uint8): 5121}[v.dtype], {2: 'VEC2', 4: 'VEC4'}[v.shape[1]], v.dtype.itemsize * v.shape[1], normalized=True)
            L.append(dict(attributes=o, indices=add(T.astype(np.uint16).reshape(-1), 34963, 5123, 'SCALAR'), material=m))
        J['meshes'].append(dict(name=q['name'], primitives=L)); q.update(mesh=len(J['meshes']) - 1, translation=[float(v) for v in c], scale=[r] * 3); e = q['extras']; e.update(w=round(float(hi[0] - lo[0]), 2), h=round(float(hi[1]), 2), d=round(float(hi[2] - lo[2]), 2), x0=round(float(lo[0]), 2)); return sum(len(p[2]) for p in parts)
    P, at, T, m, q = mesh('balloon_stage_10'); g = bodies(P, T); up = np.full(g.max() + 1, -1e9); lo, hi = np.full((len(up), 3), 1e9), np.full((len(up), 3), -1e9); [(np.minimum.at(lo, g, P[T[:, i]]), np.maximum.at(hi, g, P[T[:, i]])) for i in range(3)]; ext = hi - lo
    if hi[:, 1].max() < 12: print('the stage has no cloth any more: nothing to do'); return
    cloth = (hi[:, 1] > 8.0) & (np.maximum(ext[:, 0], ext[:, 2]) > 2.6); keep = hi[:, 1] < 7.95; print('pieces of the stage:', len(up), 'cloth', int(cloth.sum()), 'kept', int(keep.sum())); S = Shape(9.0, 8.95, rows=15, crown=.78); W = shape('c'); k = float(W.r(0) / S.r(0)); E = (P - (5.0, S.z0, 0)) * k + (0, W.z0, 0)
    P2, at2, T2, m2, q2 = mesh('balloon_c'); g2 = bodies(P2, T2); lo2, hi2 = np.full((g2.max() + 1, 3), 1e9), np.full((g2.max() + 1, 3), -1e9); [(np.minimum.at(lo2, g2, P2[T2[:, i]]), np.maximum.at(hi2, g2, P2[T2[:, i]])) for i in range(3)]; c2 = (hi2[:, 1] > 3.6) & (np.maximum((hi2 - lo2)[:, 0], (hi2 - lo2)[:, 2]) > 2.6); under = T2[~c2[g2]]; E[:, 1] = np.where(E[:, 1] > W.z0, W.z0 + (E[:, 1] - W.z0) * min(1.0, (P2[:, 1].max() - W.z0) / (E[T[cloth[g]].ravel(), 1].max() - W.z0)), E[:, 1]); R2 = np.hypot(P2[:, 0], P2[:, 2]).max() / np.hypot(E[T[cloth[g]].ravel(), 0], E[T[cloth[g]].ravel(), 2]).max(); E[:, [0, 2]] *= min(1.0, R2)      # it fits into the frame of balloon_c, whose points it shares
    new = dict(name='balloon_s', extras=dict(q2['extras'])); a = store(new, [(P2, dict(J['meshes'][q2['mesh']]['primitives'][0]['attributes']), under, m2), (E, {'TEXCOORD_0': at['TEXCOORD_0']}, T[cloth[g]], m)], q2); b = store(q, [(P, at, T[keep[g]], m)]); J['nodes'].append(new); J['scenes'][0]['nodes'].append(len(J['nodes']) - 1); print(f"balloon_s: {a} triangles, {new['extras']}; stage: {len(T)} → {b} triangles, {q['extras']}")
    # out with what nobody points at any more
    used = {a for n in J['nodes'] for p in J['meshes'][n['mesh']]['primitives'] for a in (*p['attributes'].values(), p['indices'])}; ms = sorted({n['mesh'] for n in J['nodes']}); im = {i['bufferView'] for i in J['images']}; am = {a: i for i, a in enumerate(sorted(used))}; mm = {a: i for i, a in enumerate(ms)}; vs = sorted({J['accessors'][a]['bufferView'] for a in used} | im); vm = {v: i for i, v in enumerate(vs)}; O = bytearray(); V = []
    for v in vs:
        d = dict(J['bufferViews'][v]); o = d.get('byteOffset', 0)
        while len(O) % 4: O.append(0)
        d['byteOffset'] = len(O); O.extend(B[o:o + d['byteLength']]); V.append(d)
    J['accessors'] = [{**J['accessors'][a], 'bufferView': vm[J['accessors'][a]['bufferView']]} for a in sorted(used)]; J['meshes'] = [J['meshes'][i] for i in ms]; J['bufferViews'] = V; [i.update(bufferView=vm[i['bufferView']]) for i in J['images']]; [n.update(mesh=mm[n['mesh']]) for n in J['nodes']]
    for x in J['meshes']:
        for p in x['primitives']: p['attributes'] = {k: am[a] for k, a in p['attributes'].items()}; p['indices'] = am[p['indices']]
    while len(O) % 4: O.append(0)
    J['buffers'] = [dict(byteLength=len(O))]; js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); n0 = os.path.getsize(path)
    with open(path + '.tmp', 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(O)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(O), b'BIN\0') + bytes(O))
    os.replace(path + '.tmp', path); print(f'{path}: {n0} → {os.path.getsize(path)} bytes')


if __name__ == '__main__': main(sys.argv[1])
