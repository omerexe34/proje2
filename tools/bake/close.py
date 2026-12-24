"""Closes what tools/bake/through.py finds in finished kits, without a new bake: close.py kit_karadeniz [kit_…] [models=a,b] [skip=c,d] [min=100] [each=8: points of the screen from which on a face gets its back]
Every face whose back a real camera (seen.json) sees gets a back of its own: the same corners in the other direction, with the same picture, 6 bytes each. For what lies under the ground or behind another wall
(foundations, the block a bridge rests on), which the bakery takes for hidden. Pictures, light and everything that is there stay byte for byte as they are."""
import json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from through import read as models, twins, PX, ROOT


def seen_backs(T, eyes, side=150):
    """→ points of the screen of every triangle's back, the most of all eyes; points of the largest hole of one eye"""
    import embreex.mesh_construction as mc, embreex.rtcore_scene as rs
    two = twins(T); fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); sc = rs.EmbreeScene(); mc.TriangleMesh(sc, T.reshape(-1, 3).astype(np.float32), np.arange(len(T) * 3).reshape(-1, 3)); lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0); cor = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]); most = np.zeros(len(T)); hole = 0.
    for e in np.asarray(eyes, float):
        if ((e > lo - .05) & (e < hi + .05)).all(): continue
        f = (lo + hi) / 2 - e; f /= np.linalg.norm(f); r = np.cross(f, (0, 0, 1.0)); r = np.array((1.0, 0, 0)) if np.linalg.norm(r) < 1e-6 else r / np.linalg.norm(r); u = np.cross(r, f); q = cor - e; z = q @ f; near = z > .2
        if not near.any(): continue
        x, y = (q @ r)[near] / z[near], (q @ u)[near] / z[near]; x0, x1, y0, y1 = (max(x.min(), -1.2), min(x.max(), 1.2), max(y.min(), -1.2), min(y.max(), 1.2)) if near.all() else (-1.2, 1.2, -1.2, 1.2)
        if x1 <= x0 or y1 <= y0: continue
        gx, gy = np.meshgrid(x0 + (np.arange(side) + .5) / side * (x1 - x0), y0 + (np.arange(side) + .5) / side * (y1 - y0)); d = f + gx.reshape(-1, 1) * r + gy.reshape(-1, 1) * u; d /= np.linalg.norm(d, axis=1, keepdims=True); one = (x1 - x0) * (y1 - y0) / side ** 2 * PX ** 2
        o = np.broadcast_to(e, d.shape).astype(np.float32).copy(); h = sc.run(o, d.astype(np.float32), output=1); t = h['primID']; b = np.nonzero((t >= 0) & ~two[np.maximum(t, 0)] & ((fn[np.maximum(t, 0)] * d).sum(1) > 0))[0]
        if not len(b): continue
        # (where a front follows within 10 cm behind the back, the player sees that front: no hole)
        p = e + d[b] * (h['tfar'][b][:, None] + 2e-5); h2 = sc.run(p.astype(np.float32), d[b].astype(np.float32), output=1); t2 = h2['primID']; b = b[~((t2 >= 0) & (h2['tfar'] < .10) & (two[np.maximum(t2, 0)] | ((fn[np.maximum(t2, 0)] * d[b]).sum(1) < 0)))]
        n = np.bincount(t[b], minlength=len(T)) * one; most = np.maximum(most, n); hole = max(hole, n.sum())
    return most, hole


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); seen = json.load(open(os.path.join(ROOT, 'tools/bake/seen.json')))['models']; least = float(o.get('min', 100)); only, skip = (set(filter(None, o.get(k, '').split(','))) for k in ('models', 'skip'))
    for kit in [a for a in sys.argv[1:] if '=' not in a]:
        path = os.path.join(ROOT, 'assets/models', kit + '.glb'); b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); D = b[28 + n:]; A, BV = J['accessors'], J['bufferViews']; new = {}; raw = lambda i: new.get(i) or D[BV[i].get('byteOffset', 0):BV[i].get('byteOffset', 0) + BV[i]['byteLength']]; M = models(path)
        for i in J['scenes'][0]['nodes']:
            nd = J['nodes'][i]; name = nd['name']; P = J['meshes'][nd['mesh']]['primitives'] if 'mesh' in nd else []
            if (only and name not in only) or name in skip or name not in seen or not P: continue
            solid = [k for k, p in enumerate(P) if J['materials'][p['material']].get('alphaMode', 'OPAQUE') == 'OPAQUE']
            if not solid: continue
            T = np.concatenate([M[name][k][0] for k in solid]); most, was = seen_backs(T, seen[name])
            if was < least: continue
            back = np.nonzero(most > float(o.get('each', 8)))[0]
            # which triangle of which part
            at = np.cumsum([0] + [len(M[name][k][0]) for k in solid]); add = 0
            for q, k in enumerate(solid):
                p = P[k]; ia = A[p['indices']]; I = np.frombuffer(raw(ia['bufferView']), {5123: '<u2', 5125: '<u4', 5121: 'u1'}[ia['componentType']])[:ia['count']].reshape(-1, 3); s = back[(back >= at[q]) & (back < at[q + 1])] - at[q]; I2 = np.concatenate([I, I[s][:, ::-1]]); add += len(s)
                if len(P) == 1: nd.setdefault('extras', {})['bars'] = nd.get('extras', {}).get('bars', 0) + len(s)      # the page leaves the last `bars` of the list as they are when it makes the simpler shapes for afar (kits.js), so the body before them stays the same list and simple.bin still fits. The coarse version of kinds house and large is made of everything, though: there backs tear roofs and walls (check with the job lods)
                assert sum(q_.get('bufferView') == ia['bufferView'] for q_ in A) == 1
                new[ia['bufferView']] = I2.astype({5123: '<u2', 5125: '<u4', 5121: 'u1'}[ia['componentType']]).tobytes(); ia['count'] = I2.size
            print(f'   {name}: open {was:.0f} → {seen_backs(np.concatenate([T, T[back][:, ::-1]]), seen[name])[1]:.0f} points, {add} backs, {len(T)} triangles before', flush=True)
        if not new: print(kit, 'nothing to do'); continue
        out = b''
        for i, v in enumerate(BV): r = raw(i); out += b'\0' * (-len(out) % 4); v['byteOffset'] = len(out); v['byteLength'] = len(r); out += r
        out += b'\0' * (-len(out) % 4); J['buffers'][0]['byteLength'] = len(out); js = json.dumps(J, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4); f = struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(out), 0x004E4942) + out; open(path, 'wb').write(f); print(f'{kit}: {len(b)} → {len(f)} bytes')


if __name__ == '__main__': main()
