"""Leaves have two sides. A cluster of leaves is one flat card that looks at the rider; the bakery gives it no back (shut.py would lay a second picture for each). From the other side of a railing, from a roof
or in the mirror one looks through such cards. This puts the back of exactly those cards that a real camera (seen.json) looks at from behind into the FINISHED kit: the same card turned round, 2 mm behind,
with the same piece of the picture. Nothing is baked, no picture grows, every other model stays byte for byte as it is.
  python tools/bake/leafbacks.py kit_balat [models=edge_green,edge_box] [goal=300: points of the phone's screen that may stay open] [least=25: smallest card worth a back] [quality=BK_edges:70] [out=file.glb] [dry=1]
trim.bin, skin.bin and simple.bin have to be made anew for these models."""
import io, json, os, sys
import numpy as np
from PIL import Image
from graft import graft
from through import PX, ROOT, holes
from unfight import File

NAMES = {'i1': 5120, 'u1': 5121, '<i2': 5122, '<u2': 5123, '<u4': 5125, '<f4': 5126}
BAKERY = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)                      # axes of the file → axes of the bakery (z up)


def matrix(d):
    if 'matrix' in d: return np.array(d['matrix'], float).reshape(4, 4).T
    x, y, z, w = d.get('rotation', (0, 0, 0, 1)); M = np.eye(4); M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(d.get('scale', (1, 1, 1)), float); M[:3, 3] = d.get('translation', (0, 0, 0)); return M


def parts(F, i, M=np.eye(4)):
    """All drawn lists below the node i: [(list, matrix)]"""
    d = F.J['nodes'][i]; M = M @ matrix(d); r = [(p, M) for p in F.J['meshes'][d['mesh']]['primitives']] if 'mesh' in d else []
    for c in d.get('children', ()): r += parts(F, c, M)
    return r


def cards(I, n):
    """Number of the piece (corners that hang together) for every triangle"""
    p = np.arange(n)
    while True:
        m = p[I].min(1); q = p.copy(); [np.minimum.at(q, I[:, c], m) for c in range(3)]; q = q[q]
        if (q == p).all(): return p[I[:, 0]]
        p = q


def open_backs(T, eyes, side=150):
    """Points of the screen for every triangle that one looks at from behind with nothing else within 10 cm: the most of all places."""
    import embreex.mesh_construction as mc, embreex.rtcore_scene as rs
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); sc = rs.EmbreeScene(); mc.TriangleMesh(sc, T.reshape(-1, 3).astype(np.float32), np.arange(len(T) * 3).reshape(-1, 3)); lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0); cor = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]); most = np.zeros(len(T))
    for e in np.asarray(eyes, float):
        if ((e > lo - .05) & (e < hi + .05)).all(): continue
        f = (lo + hi) / 2 - e; f /= np.linalg.norm(f); r = np.cross(f, (0, 0, 1.)); r = np.array((1., 0, 0)) if np.linalg.norm(r) < 1e-6 else r / np.linalg.norm(r); u = np.cross(r, f); q = cor - e; z = q @ f; k = z > .2; x, y = (q @ r)[k] / z[k], (q @ u)[k] / z[k]
        if not len(x): continue
        x0, x1, y0, y1 = (max(x.min(), -1.2), min(x.max(), 1.2), max(y.min(), -1.2), min(y.max(), 1.2)) if k.all() else (-1.2, 1.2, -1.2, 1.2)
        if x1 <= x0 or y1 <= y0: continue
        s = (np.arange(side) + .5) / side; gx, gy = np.meshgrid(x0 + s * (x1 - x0), y0 + s * (y1 - y0)); d = f + gx.reshape(-1, 1) * r + gy.reshape(-1, 1) * u; d /= np.linalg.norm(d, axis=1, keepdims=True); one = (x1 - x0) * (y1 - y0) / side ** 2 * PX ** 2
        h = sc.run(np.broadcast_to(e, d.shape).astype(np.float32).copy(), d.astype(np.float32), output=1); t = h['primID']; hit = t >= 0; k = np.nonzero(hit & ((fn[np.maximum(t, 0)] * d).sum(1) > 0))[0]
        if not len(k): continue
        first = t[k]; pos = e + d[k] * h['tfar'][k][:, None]; left = np.full(len(k), .10); wide = np.ones(len(k), bool); live = np.arange(len(k)); more = [(first, np.arange(len(k)))]
        for _ in range(6):
            if not len(live): break
            h2 = sc.run((pos[live] + d[k[live]] * 2e-5).astype(np.float32), d[k[live]].astype(np.float32), output=1); t2, l2 = h2['primID'], h2['tfar'] + 2e-5; near = (t2 >= 0) & (l2 <= left[live]); front = near & ((fn[np.maximum(t2, 0)] * d[k[live]]).sum(1) < 0); wide[live[front]] = False; go = near & ~front; more.append((t2[go], live[go])); pos[live[go]] += d[k[live[go]]] * l2[go][:, None]; left[live[go]] -= l2[go]; live = live[go]
        most = np.maximum(most, np.bincount(first[wide], minlength=len(T)) * one)
    return most


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); names = [a for a in sys.argv[1:] if '=' not in a]; seen = json.load(open(os.path.join(ROOT, 'tools/bake/seen.json')))['models']; only = set(filter(None, o.get('models', '').split(','))); goal, least = float(o.get('goal', 300)), float(o.get('least', 25))
    for kit in names:
        path = kit if kit.endswith('.glb') else os.path.join(ROOT, 'assets/models', kit + '.glb'); F = File(path); changed = False
        for i in F.J['scenes'][0]['nodes']:
            n = F.J['nodes'][i]['name']
            if n not in seen or only and n not in only: continue
            L = []                                                               # [list, matrix, corners in the bakery's axes, triangles, piece of every triangle, may get backs]
            for p, M in parts(F, i):
                m = F.J['materials'][p['material']]; V, k = F.raw(p['attributes']['POSITION']); P = (V.astype(float) * k) @ M[:3, :3].T + M[:3, 3]; I = F.raw(p['indices'])[0].ravel().reshape(-1, 3).astype(np.int64); solid = not m.get('doubleSided') and m.get('alphaMode', 'OPAQUE') == 'OPAQUE'; L.append([p, M, P @ BAKERY.T, I, cards(I, len(P)), solid])
            S = [l for l in L if l[5]]
            if not S: continue
            see = lambda extra: np.concatenate([l[2][l[3]] for l in S] + extra); was = holes([(see([]), False)], seen[n]); add = {}
            if not was or was[5] < goal: print(f'  {n}: {was[5] if was else 0:.0f} points open, nothing to do'); continue
            more = []
            for _ in range(5):
                T = see(more); most = open_backs(T, seen[n]); at = 0; new = 0
                for j, l in enumerate(S):
                    w = most[at:at + len(l[3])]; at += len(l[3]); a = np.zeros(len(l[2])); np.add.at(a, l[4], w); k = (a[l[4]] >= least) & ~add.get(j, np.zeros(len(l[3]), bool))
                    if not k.any(): continue
                    add[j] = add.get(j, np.zeros(len(l[3]), bool)) | k; new += int(k.sum())
                    t = l[2][l[3][k]]; nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12; more.append((t - nn[:, None] * .002)[:, [0, 2, 1]])
                left = holes([(see(more), False)], seen[n]); left = left[5] if left else 0
                if not new or left < goal: break
            print(f'  {n}: {was[5]:.0f} → {left:.0f} points open, {sum(len(l[3]) for l in L)} + {sum(int(k.sum()) for k in add.values())} triangles', flush=True); changed = True
            for j, k in add.items():
                p, M, P, I = S[j][:4]; t = I[k]; u, q = np.unique(t, return_inverse=True); q = q.reshape(-1, 3); c = P[t]; f = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]); N = np.zeros((len(u), 3)); [np.add.at(N, q[:, x], f) for x in range(3)]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; moved = np.linalg.solve(M[:3, :3], ((P[u] - N * .002) @ BAKERY - M[:3, 3]).T).T
                for a, idx in list(p['attributes'].items()):
                    R, one = F.raw(idx); y = R[u].copy()
                    if a == 'POSITION': y = np.round(moved / one).astype(R.dtype) if R.dtype.kind != 'f' else moved.astype(R.dtype)
                    if a == 'NORMAL': y = -y
                    p['attributes'][a] = put(F, np.concatenate([R, y]), F.J['accessors'][idx])
                I2 = np.concatenate([I, (q + len(P))[:, [0, 2, 1]]]).ravel(); p['indices'] = put(F, I2.astype('<u2' if I2.max() < 65535 else '<u4'), F.J['accessors'][p['indices']], index=True)
        for w in filter(None, o.get('quality', '').split(',')):                      # save a picture smaller: leaves hide it
            m, ql = w.split(':'); g = next(x for x in F.J['materials'] if x['name'] == m)['pbrMetallicRoughness']['baseColorTexture']['index']; T = F.J['textures'][g]; g = F.J['images'][T['extensions']['EXT_texture_webp']['source']]; v = F.J['bufferViews'][g['bufferView']]; b = v.get('byteOffset', 0); im = Image.open(io.BytesIO(bytes(F.D[b:b + v['byteLength']]))); f = io.BytesIO(); im.save(f, 'WEBP', quality=int(ql), method=6); print(f'  picture {m}: {v["byteLength"] // 1024} → {len(f.getvalue()) // 1024} KB'); g['bufferView'] = view(F, f.getvalue()); changed = True
        if not changed or 'dry' in o: continue
        t = path + '.leaf'; F.save(t); graft(t, [], o.get('out', path)); os.remove(t)          # (graft leaves out what nobody points to any more)


def view(F, data, stride=None):
    F.D += b'\0' * (-len(F.D) % 4); F.J['bufferViews'].append({**dict(buffer=0, byteOffset=len(F.D), byteLength=len(data)), **({'byteStride': stride} if stride else {})}); F.D += data; return len(F.J['bufferViews']) - 1


def put(F, A, like, index=False):
    """A list of numbers at the end of the file, of the same kind as `like` → its number"""
    t = A.dtype.str if A.dtype.str in NAMES else A.dtype.newbyteorder('<').str; t = {'|i1': 'i1', '|u1': 'u1'}.get(t, t); size = A.dtype.itemsize * (1 if A.ndim == 1 else A.shape[1]); st = size + (-size % 4)
    if index: d = A.tobytes(); v = view(F, d)
    else: r = np.zeros((len(A), st), np.uint8); r[:, :size] = np.ascontiguousarray(A).view(np.uint8).reshape(len(A), size); v = view(F, r.tobytes(), st if st != size else None)
    a = {k: x for k, x in like.items() if k not in ('bufferView', 'byteOffset', 'min', 'max')}; a.update(bufferView=v, componentType=NAMES[t], count=len(A)); F.J['accessors'].append(a)
    if not index and 'min' in like: a['min'], a['max'] = A.min(0).tolist(), A.max(0).tolist()
    return len(F.J['accessors']) - 1


if __name__ == '__main__': main()
